import os, sys, re, time, copy, requests
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import config as cfg
from config import (
    SHORT_STATE_FILE,
    LONGTERM_STATE_FILE,
    STATE_FILE,
    KST,
    SCORE_THRESHOLD,
    REENTRY_SCORE_THRESHOLD,
    FIXED_SL_PCT,
    LONGTERM_SL_PCT,
    ROUNDTRIP_FEE_SLIPPAGE_PCT,
    BTC_DUMP_DROP_15M_PCT,
    BTC_DUMP_DROP_1H_PCT,
    BTC_CRASH_15M_PCT,
    BTC_CRASH_1H_PCT,
    POSTMORTEM_DB_FILE,
    to_float,
)
from api import (
    get_scanner_candidates,
    fetch_klines,
    get_valid_bybit_linear_symbols,
    is_stock_or_tradfi_symbol,
    clean_url,
)
from analyzer import analyze_symbol, get_dynamic_tp_params
from notifier import (
    build_briefing_message,
    build_x_post_message,
    build_x_intent_reply_markup,
    build_x_hook_line,
    send_telegram_single,
    fmt_price,
    generate_signal_chart_bytes,
    send_telegram_photo_with_caption,
)

# 2단계 분할 모듈 연동 (외부 참조 호환성 100% 유지)
from state_manager import (  # noqa: F401
    HISTORY_RETENTION_SEC,
    EPISODE_RETENTION_SEC,
    LONGTERM_EPISODE_RETENTION_SEC,
    SHORT_TRACK_MAX_AGE_SEC,
    LONGTERM_TRACK_MAX_AGE_SEC,
    LOCAL_RUNTIME_CACHE,
    GIT_STATE_STAGE_TMP,
    GIT_SHORT_STAGE_TMP,
    GIT_LONG_STAGE_TMP,
    GIT_PM_STAGE_TMP,
    LEGACY_DUPLICATE_STATE_FILE,
    READ_STATE_FILES,
    ALL_LOCK_FLAGS,
    _read_json,
    _write_json_atomic,
    sanitize_flags_by_mfe,
    _record_pruned_tracked,
    _apply_state_cleanup,
    _merge_state_dicts,
    _sync_memory_state_in_place,
    _build_git_clean_state,
    load_state,
    save_state,
    sync_episode_ledger,
    _git_sync_state,
    _ensure_synced_before_alert,
)
from position_tracker import (  # noqa: F401
    _build_pm_win_payload,
    _record_pm_win,
    _filter_valid_price_df,
    _fetch_post_candles_no_gap,
    evaluate_single_tracked_1m,
)

try:
    from notifier import build_x_hook_triplet
except Exception:
    try:
        from notifier import build_x_hook_pair

        def build_x_hook_triplet(res):
            ko, jp = build_x_hook_pair(res)
            return ko, jp, ""
    except Exception:
        def build_x_hook_triplet(res):
            return build_x_hook_line(res), "", ""

try:
    from notifier import (
        generate_profit_replay_video_bytes,
        send_telegram_video_with_caption,
        get_last_video_error,
    )
except Exception as _imp_e:
    print(f"[경고] notifier 영상 함수 import 실패: {_imp_e}")
    generate_profit_replay_video_bytes = None
    send_telegram_video_with_caption = None
    get_last_video_error = lambda: f"notifier 영상 함수 import 실패: {_imp_e}"

try:
    from notifier import generate_profit_replay_videos_bundle
except Exception:
    generate_profit_replay_videos_bundle = None

try:
    from notifier import generate_signal_chart_video_bytes
except Exception:
    generate_signal_chart_video_bytes = None

try:
    from notifier import (
        build_rumble_signal_post_message,
        build_rumble_profit_post_message,
    )
except Exception:
    build_rumble_signal_post_message = None
    build_rumble_profit_post_message = None

try:
    import postmortem
except Exception:
    postmortem = None

SCHEME = "ht" + "tps://"
RE_ALERT_COOLDOWN_SEC = 86400
SL_RECOVERY_COOLDOWN_SEC = 14400
TP_CLOSE_REENTRY_COOLDOWN_SEC = 21600
MAX_NEW_ALERTS_PER_SCAN = 2

# config.py 단일 원천 기준 (신규 88점 / 손절 후 재진입 90점 · 소프트 캡 없음)
ELITE_SCORE_THRESHOLD = int(SCORE_THRESHOLD)
REENTRY_CUT_SCORE = int(REENTRY_SCORE_THRESHOLD)
DEFAULT_FIXED_SL_PCT = int(FIXED_SL_PCT)
DEFAULT_LONGTERM_SL_PCT = int(LONGTERM_SL_PCT)
FEE_SLIPPAGE_PCT = float(ROUNDTRIP_FEE_SLIPPAGE_PCT)


def send_telegram_reliable(text, reply_markup=None, parse_mode=None):
    """텔레그램 메시지 재시도 전송 (429 레이트 리밋 대기 + HTML 1탭 복사 지원 + 오류 시 평문 폴백)"""
    if not text:
        return False
    token = (getattr(cfg, "TELEGRAM_BOT_TOKEN", "") or os.getenv("TELEGRAM_TOKEN", "") or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    chat_id = (getattr(cfg, "TELEGRAM_CHAT_ID", "") or os.getenv("TELEGRAM_CHAT_ID", "") or os.getenv("CHAT_ID", "")).strip()
    if not token or not chat_id:
        return send_telegram_single(text, reply_markup=reply_markup)

    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendMessage")
    cur_text = str(text)
    cur_pm = parse_mode

    for attempt in range(3):
        payload = {"chat_id": chat_id, "text": cur_text, "disable_web_page_preview": True}
        if reply_markup:
            payload["reply_markup"] = reply_markup
        if cur_pm:
            payload["parse_mode"] = cur_pm
        try:
            r = requests.post(url, json=payload, timeout=12)
            if r.status_code == 200:
                time.sleep(0.6)
                return True
            if r.status_code == 429:
                try:
                    wait_s = max(1, int(to_float((r.json().get("parameters") or {}).get("retry_after"), 3)))
                except Exception:
                    wait_s = 3
                time.sleep(wait_s + 0.5)
                continue
            print(f"[Telegram sendMessage 오류 {attempt + 1}/3] HTTP {r.status_code}: {r.text[:160]}")
            if r.status_code == 400 and cur_pm:
                cur_pm = None
                cur_text = re.sub(r"</?(?:b|i|code|pre)>", "", cur_text)
        except Exception as e:
            print(f"[Telegram sendMessage 예외 {attempt + 1}/3] {e}")
        time.sleep(1.0)
    return False


def check_btc_market_regime():
    """BTC 3단계 마켓 레짐 게이트 (BTCUSDT 1H limit=24 정상 수집 + 일시 장애 1회 재시도)"""
    regime = {
        "gate_mode": "OPEN",
        "gate_locked": False,
        "btc_15m_pct": 0.0,
        "btc_1h_pct": 0.0,
        "btc_4h_pct": 0.0,
        "btc_data_ok": False,
        "reason": "정상",
    }
    try:
        df15 = fetch_klines("BTCUSDT", interval="15", limit=24)
        if df15 is None or df15.empty or len(df15) < 2:
            time.sleep(0.5)
            df15 = fetch_klines("BTCUSDT", interval="15", limit=24)
        df1h = fetch_klines("BTCUSDT", interval="60", limit=24)
        if df1h is None or df1h.empty or len(df1h) < 2:
            time.sleep(0.5)
            df1h = fetch_klines("BTCUSDT", interval="60", limit=24)

        ok_15, ok_1h = False, False
        if df15 is not None and not df15.empty and len(df15) >= 2:
            c_now = to_float(df15["close"].iloc[-1])
            o_now = to_float(df15["open"].iloc[-1], c_now)
            c_prev = to_float(df15["close"].iloc[-2], c_now)
            if o_now > 0 and c_prev > 0:
                regime["btc_15m_pct"] = round(min((c_now - o_now) / o_now * 100.0, (c_now - c_prev) / c_prev * 100.0), 2)
                ok_15 = True

        if df1h is not None and not df1h.empty and len(df1h) >= 2:
            c_now_h = to_float(df1h["close"].iloc[-1])
            o_now_h = to_float(df1h["open"].iloc[-1], c_now_h)
            c_prev_h = to_float(df1h["close"].iloc[-2], c_now_h)
            if o_now_h > 0 and c_prev_h > 0:
                regime["btc_1h_pct"] = round(min((c_now_h - o_now_h) / o_now_h * 100.0, (c_now_h - c_prev_h) / c_prev_h * 100.0), 2)
                ok_1h = True
            if len(df1h) >= 5:
                c_4h_ago = to_float(df1h["close"].iloc[-5], c_now_h)
                if c_4h_ago > 0:
                    regime["btc_4h_pct"] = round(((c_now_h - c_4h_ago) / c_4h_ago) * 100.0, 2)

        regime["btc_data_ok"] = bool(ok_15 and ok_1h)
        if not regime["btc_data_ok"]:
            print(f"[경고] BTC 레짐 캔들 부분 수신 (15m={ok_15}, 1H={ok_1h})")

        if regime["btc_1h_pct"] <= BTC_CRASH_1H_PCT or regime["btc_15m_pct"] <= BTC_CRASH_15M_PCT:
            regime["gate_mode"] = "FULL_LOCK"
            regime["gate_locked"] = True
            regime["reason"] = f"BTC 폭락 전면 차단 (15m {regime['btc_15m_pct']:+.2f}%, 1H {regime['btc_1h_pct']:+.2f}%)"
        elif regime["btc_15m_pct"] <= BTC_DUMP_DROP_15M_PCT or regime["btc_1h_pct"] <= BTC_DUMP_DROP_1H_PCT:
            regime["gate_mode"] = "COUNTER_TREND_ONLY"
            regime["gate_locked"] = False
            regime["reason"] = f"BTC 완만 조정 · 역추세(Track E·F) + 장기(Track D) 전용 모드 (15m {regime['btc_15m_pct']:+.2f}%, 1H {regime['btc_1h_pct']:+.2f}%)"
    except Exception as e:
        print(f"[BTC 레짐 조회 예외] {e}")
    return regime


def _get_oi_ref_and_update_snapshot(oi_snapshot, candidates, now_ts):
    """종목별 OI 스냅샷 8개 보관 (임시 캐시 전용, 4시간 30분 연속 유지)"""
    ref_map = {}
    for sym in list(oi_snapshot.keys()):
        if is_stock_or_tradfi_symbol(sym):
            del oi_snapshot[sym]
            continue
        hist = oi_snapshot.get(sym)
        if not isinstance(hist, list):
            del oi_snapshot[sym]
            continue
        hist = [h for h in hist if isinstance(h, list) and len(h) == 3 and (now_ts - int(h[0])) <= 7200]
        if hist:
            oi_snapshot[sym] = hist[-8:]
        else:
            del oi_snapshot[sym]

    for c in candidates:
        sym = c.get("symbol", "")
        p = to_float(c.get("price"))
        oi = to_float(c.get("oi_m"))
        if not sym or p <= 0 or oi <= 0:
            continue

        hist = oi_snapshot.get(sym, [])
        ideal_pool = []
        fallback_pool = []
        for h in hist:
            age = now_ts - int(h[0])
            if 900 <= age <= 2700:
                ideal_pool.append((abs(age - 1800), h))
            elif 600 <= age <= 5400:
                fallback_pool.append((abs(age - 1800), h))

        chosen = None
        if ideal_pool:
            ideal_pool.sort(key=lambda x: x[0])
            chosen = ideal_pool[0][1]
        elif fallback_pool:
            fallback_pool.sort(key=lambda x: x[0])
            chosen = fallback_pool[0][1]

        if chosen is not None:
            ref_map[sym] = {"ts": int(chosen[0]), "price": to_float(chosen[1]), "oi_m": to_float(chosen[2])}

        if not hist or (now_ts - int(hist[-1][0])) >= 240:
            hist.append([now_ts, round(p, 6), round(oi, 3)])
            oi_snapshot[sym] = hist[-8:]

    return ref_map


def _send_video_compat(video_bytes, caption_text, filename, width=1080, height=1440, duration=30, reply_markup=None):
    """구/신 notifier.py send_telegram_video_with_caption 시그니처 모두 안전 호환"""
    if not callable(send_telegram_video_with_caption):
        return False
    try:
        return send_telegram_video_with_caption(
            video_bytes,
            caption_text=caption_text,
            reply_markup=reply_markup,
            filename=filename,
            width=width,
            height=height,
            duration=duration,
        )
    except TypeError:
        return send_telegram_video_with_caption(
            video_bytes,
            caption_text=caption_text,
            reply_markup=reply_markup,
            filename=filename,
        )


def _render_signal_lang(res_payload, lang_code):
    try:
        return generate_signal_chart_video_bytes(dict(res_payload), lang=lang_code), ""
    except TypeError:
        if lang_code == "kr_jp":
            try:
                return generate_signal_chart_video_bytes(dict(res_payload)), ""
            except Exception as ex:
                return None, str(ex)
        return None, ""
    except Exception as ex:
        return None, str(ex)


def _send_signal_media_and_forms(res, is_test=False):
    """
    B.C.S 포착 영상 & 양식 통합 발송 (실전 포착 / --test-chart 공용, 한/일·영문 2종 병렬 렌더링):
    1) X용 포착 영상 (한/일 자막 · 일본어 음성) + X 자동 입력 버튼
    2) 럼블 전용 포착 영상 (100% 영문 자막 · 영어 음성)
    3) 럼블 업로드 1탭 복사 양식 알림 (Title · Description[해시태그 포함])
    """
    x_msg = build_x_post_message(res)
    markup = build_x_intent_reply_markup(x_msg)
    base = res.get("base_coin") or res.get("base") or ""
    sym = res.get("symbol", "")

    vid_res, krjp_err = None, ""
    en_res, en_err = None, ""
    if callable(generate_signal_chart_video_bytes) and callable(send_telegram_video_with_caption):
        with ThreadPoolExecutor(max_workers=2) as vid_ex:
            fut_kr = vid_ex.submit(_render_signal_lang, res, "kr_jp")
            fut_en = vid_ex.submit(_render_signal_lang, res, "en")
            vid_res, krjp_err = fut_kr.result()
            en_res, en_err = fut_en.result()

    x_sent = False
    if krjp_err:
        print(f"[X 포착 차트 영상 예외 → PNG 폴백] {sym}: {krjp_err}")
    elif vid_res is not None:
        v_bytes = vid_res.get("video") if isinstance(vid_res, dict) else vid_res
        if v_bytes:
            w_px = int(to_float(vid_res.get("width"), 1080)) if isinstance(vid_res, dict) else 1080
            h_px = int(to_float(vid_res.get("height"), 1440)) if isinstance(vid_res, dict) else 1440
            dur_s = int(round(to_float(vid_res.get("duration"), 24))) if isinstance(vid_res, dict) else 24
            cap_x = f"🧪 [B.C.S X용 포착 영상 테스트] ${base} ({sym})" if is_test else ""
            x_sent = _send_video_compat(
                v_bytes,
                caption_text=cap_x,
                filename=f"{base.lower()}_bcs_signal_x_krjp.mp4",
                width=w_px,
                height=h_px,
                duration=dur_s,
                reply_markup=markup,
            )

    if not x_sent:
        chart_bytes = generate_signal_chart_bytes(res)
        cap_fb = f"🧪 [B.C.S 세로형 포착 차트 테스트] ${base} ({sym})" if is_test else ""
        if not (chart_bytes and send_telegram_photo_with_caption(chart_bytes, caption_text=cap_fb, reply_markup=markup)):
            send_telegram_reliable(f"📲 ${base} ({sym}) X 포스팅 바로가기", reply_markup=markup)

    if en_err:
        print(f"[Rumble 영문 포착 영상 예외] {sym}: {en_err}")
    elif isinstance(en_res, dict) and en_res.get("video"):
        en_bytes = en_res["video"]
        w_en = int(to_float(en_res.get("width"), 1080))
        h_en = int(to_float(en_res.get("height"), 1440))
        dur_en = int(round(to_float(en_res.get("duration"), 26)))
        cap_en = (
            f"🇺🇸 [B.C.S Rumble 영문 포착 영상 테스트] ${base} ({sym})"
            if is_test
            else f"🇺🇸 [B.C.S Rumble 영문 포착 영상] ${base} ({sym})"
        )
        _send_video_compat(
            en_bytes,
            caption_text=cap_en,
            filename=f"{base.lower()}_bcs_signal_rumble_en.mp4",
            width=w_en,
            height=h_en,
            duration=dur_en,
            reply_markup=None,
        )
        if callable(build_rumble_signal_post_message):
            send_telegram_reliable(build_rumble_signal_post_message(res), parse_mode="HTML")


def _send_signal_notifications(res, now_str):
    send_telegram_reliable(build_briefing_message(res, now_str))
    _send_signal_media_and_forms(res, is_test=False)


def _render_replay_lang(vp_payload, lang_code):
    try:
        bundle = generate_profit_replay_videos_bundle(dict(vp_payload), include_clean=False, lang=lang_code)
    except TypeError:
        if lang_code != "kr_jp":
            return None, ""
        try:
            bundle = generate_profit_replay_videos_bundle(dict(vp_payload), include_clean=False)
        except TypeError:
            try:
                bundle = generate_profit_replay_videos_bundle(dict(vp_payload))
            except Exception as ex:
                return None, str(ex)
        except Exception as ex:
            return None, str(ex)
    except Exception as ex:
        return None, str(ex)

    if not bundle:
        err_msg = get_last_video_error() if callable(get_last_video_error) else ""
        return None, err_msg
    return bundle, ""


def _send_profit_replay_video(vp, notify_error=True):
    """
    전량 수익 마감 완료 시 (한/일·영문 2종 병렬 렌더링):
    1) B.C.S X용 익절 리플레이 영상 (한/일 자막 · 일본어 음성)
    2) B.C.S 럼블 전용 영문 익절 리플레이 영상 (100% 영문) + 럼블 1탭 복사 양식
    """
    if not vp:
        return False
    sym = str(vp.get("symbol", "")).upper()
    base = vp.get("base_coin") or sym.replace("USDT", "")
    tot_pct = to_float(vp.get("realized_weighted_pct"))
    max_fav = to_float(vp.get("max_favorable_pct"))

    if not callable(send_telegram_video_with_caption):
        err_msg = get_last_video_error() if callable(get_last_video_error) else "notifier 영상 모듈 미로드"
        print(f"[리플레이 영상 불가] {sym}: {err_msg}")
        if notify_error:
            send_telegram_reliable(f"⚠️ [${base} 리플레이 영상 제작 실패 진단]: {err_msg}")
        return False

    sent_any = False
    try:
        if callable(generate_profit_replay_videos_bundle):
            with ThreadPoolExecutor(max_workers=2) as rep_ex:
                fut_kr = rep_ex.submit(_render_replay_lang, vp, "kr_jp")
                fut_en = rep_ex.submit(_render_replay_lang, vp, "en")
                bundle, kr_err = fut_kr.result()
                en_bundle, en_err = fut_en.result()

            if isinstance(bundle, dict) and (bundle.get("voiced") or bundle.get("clean")):
                w_px = int(to_float(bundle.get("width"), 1080))
                h_px = int(to_float(bundle.get("height"), 1440))
                if bundle.get("voiced"):
                    dur_v = int(round(to_float(bundle.get("voiced_duration"), 34)))
                    cap_v = f"🎬 [B.C.S] ${base} 최종 익절 리플레이 [X용 · 한/일] | 합산 +{tot_pct:.2f}% (최고 +{max_fav:.1f}%)"
                    ok_v = _send_video_compat(
                        bundle["voiced"],
                        caption_text=cap_v,
                        filename=f"{base.lower()}_bcs_replay_x_krjp.mp4",
                        width=w_px,
                        height=h_px,
                        duration=dur_v,
                    )
                    if ok_v:
                        sent_any = True
                    elif notify_error:
                        err_msg = get_last_video_error() if callable(get_last_video_error) else "X 리플레이 영상 전송 실패"
                        send_telegram_reliable(f"⚠️ [${base} X 리플레이 영상 전송 실패]: {err_msg}")
                elif bundle.get("clean"):
                    dur_c = int(round(to_float(bundle.get("clean_duration"), 34)))
                    cap_c = f"🎬 [B.C.S] ${base} 최종 익절 리플레이 | 합산 +{tot_pct:.2f}% (최고 +{max_fav:.1f}%)"
                    if _send_video_compat(
                        bundle["clean"],
                        caption_text=cap_c,
                        filename=f"{base.lower()}_bcs_replay_clean.mp4",
                        width=w_px,
                        height=h_px,
                        duration=dur_c,
                    ):
                        sent_any = True
            elif notify_error:
                err_msg = kr_err or (get_last_video_error() if callable(get_last_video_error) else "X 리플레이 영상 생성 실패")
                send_telegram_reliable(f"⚠️ [${base} 리플레이 영상 제작 실패 진단]: {err_msg}")

            if isinstance(en_bundle, dict) and (en_bundle.get("voiced") or en_bundle.get("clean")):
                w_en = int(to_float(en_bundle.get("width"), 1080))
                h_en = int(to_float(en_bundle.get("height"), 1440))
                en_bytes = en_bundle.get("voiced") or en_bundle.get("clean")
                dur_en = int(round(to_float(en_bundle.get("voiced_duration") or en_bundle.get("clean_duration"), 36)))
                cap_en = f"🇺🇸 [B.C.S Rumble 영문 익절 리플레이] ${base} | +{tot_pct:.2f}% (Peak +{max_fav:.1f}%)"
                if _send_video_compat(
                    en_bytes,
                    caption_text=cap_en,
                    filename=f"{base.lower()}_bcs_replay_rumble_en.mp4",
                    width=w_en,
                    height=h_en,
                    duration=dur_en,
                ):
                    sent_any = True
                    if callable(build_rumble_profit_post_message):
                        send_telegram_reliable(build_rumble_profit_post_message(vp), parse_mode="HTML")
            elif en_err:
                print(f"[Rumble 영문 익절 리플레이 예외] {sym}: {en_err}")
        elif callable(generate_profit_replay_video_bytes):
            video_bytes = generate_profit_replay_video_bytes(vp)
            if video_bytes:
                cap = f"🎬 [B.C.S] ${base} 최종 익절 리플레이 | 합산 +{tot_pct:.2f}% (최고 +{max_fav:.1f}%)"
                if _send_video_compat(video_bytes, caption_text=cap, filename=f"{base.lower()}_bcs_profit_replay.mp4", width=1080, height=1440, duration=34):
                    sent_any = True

        return sent_any
    except Exception as e:
        print(f"[리플레이 영상 발송 예외] {sym}: {e}")
        if notify_error:
            send_telegram_reliable(f"⚠️ [${base} 리플레이 영상 예외 진단]: {str(e)[:160]}")
        return False


def run_latest_profit_video_test():
    """[--test-video] 최근 수익 마감 종목으로 B.C.S 3D 황소 익절 리플레이(X용 + 럼블 영문) 테스트 발송"""
    state = load_state()
    episodes = state.get("signal_episodes") or {}
    tracked = state.get("tracked") or {}
    now_ts = int(time.time())

    pool = []
    for ep in episodes.values():
        if isinstance(ep, dict) and ep.get("symbol") and not is_stock_or_tradfi_symbol(ep.get("symbol")):
            pool.append(ep)
    for sym, tv in tracked.items():
        if isinstance(tv, dict) and not is_stock_or_tradfi_symbol(sym):
            item = dict(tv)
            item["symbol"] = sym
            pool.append(item)

    profit_closed = [
        x for x in pool
        if (x.get("tp3_completed") or x.get("trailing_closed") or x.get("closed_alerted"))
        and not x.get("sl_alerted")
        and not x.get("expired_closed")
        and to_float(x.get("entry_price")) > 0
    ]

    if profit_closed:
        profit_closed.sort(key=lambda x: int(to_float(x.get("tp3_at") or x.get("created_at"), 0)), reverse=True)
        target = profit_closed[0]
    else:
        positive = [x for x in pool if to_float(x.get("entry_price")) > 0 and to_float(x.get("max_favorable_pct")) > 0]
        if not positive:
            send_telegram_reliable("⚠️ [리플레이 영상 테스트] 저장된 익절/수익 종목 기록이 없습니다.")
            return
        positive.sort(key=lambda x: int(to_float(x.get("created_at"), 0)), reverse=True)
        target = positive[0]

    sym = str(target.get("symbol", "")).upper()
    base = sym.replace("USDT", "")
    entry_p = to_float(target.get("entry_price"))
    tps = target.get("tps") or [entry_p * 1.08, entry_p * 1.15, entry_p * 1.22]
    created_at = int(to_float(target.get("created_at"), now_ts - 7200))
    closed_at = int(to_float(target.get("tp3_at"), 0))
    if closed_at <= created_at:
        closed_at = min(now_ts, created_at + max(1800, int(to_float(target.get("hold_minutes"), 120)) * 60))

    close_type = "TP3_TRAILING" if target.get("tp3_hit") else "TP1_DEFENSE"
    saved_exit_p = to_float(target.get("exit_price"), 0.0)
    exit_p = saved_exit_p if saved_exit_p > 0 else to_float(target.get("stop_price"), to_float(tps[0], entry_p * 1.08))
    realized_pct = to_float(target.get("realized_weighted_pct"), round((exit_p - entry_p) / entry_p * 100.0, 2))
    is_long_t = bool(target.get("is_long_term") or target.get("track_type") == "TRACK_D")
    sl_pct_t = int(round(to_float(target.get("sl_pct"), DEFAULT_LONGTERM_SL_PCT if is_long_t else DEFAULT_FIXED_SL_PCT)))
    vp = {
        "symbol": sym,
        "base_coin": base,
        "track_type": target.get("track_type", "TRACK_A"),
        "is_long_term": is_long_t,
        "sub_strategy": str(target.get("sub_strategy") or ""),
        "score": int(to_float(target.get("score"), ELITE_SCORE_THRESHOLD)),
        "oi_m": to_float(target.get("oi_m"), 0.0),
        "oi_ratio": to_float(target.get("oi_ratio"), 0.0),
        "turnover_m": to_float(target.get("turnover_m"), 0.0),
        "funding_pct": to_float(target.get("funding_pct"), 0.0),
        "rsi6_15m": to_float(target.get("rsi6_15m"), 54.0),
        "vol_mult": to_float(target.get("vol_mult"), 2.4),
        "change_24h": to_float(target.get("change_24h"), 0.0),
        "btc_1h_pct": to_float(target.get("btc_1h_pct"), 0.0),
        "x_hook_ko": str(target.get("x_hook_ko") or ""),
        "x_hook_jp": str(target.get("x_hook_jp") or ""),
        "x_hook_en": str(target.get("x_hook_en") or ""),
        "reasons": target.get("reasons") or [],
        "close_type": close_type,
        "entry_price": entry_p,
        "initial_stop_price": to_float(target.get("initial_stop_price"), entry_p * (1.0 - sl_pct_t / 100.0)),
        "sl_pct": sl_pct_t,
        "tps": tps,
        "max_high_price": max(to_float(target.get("max_high_price"), entry_p), exit_p),
        "max_favorable_pct": to_float(target.get("max_favorable_pct"), realized_pct),
        "exit_price": exit_p,
        "realized_weighted_pct": realized_pct,
        "created_at": created_at,
        "closed_at": closed_at,
        "hold_minutes": max(1, int((closed_at - created_at) // 60)),
    }
    print(f"[B.C.S 익절 리플레이 수동 테스트 시작] 대상: {sym} (진입 {entry_p} → 마감 {exit_p}, +{realized_pct:.2f}%)")
    ok = _send_profit_replay_video(vp, notify_error=True)
    print(f"[B.C.S 익절 리플레이 수동 테스트 결과] {'성공' if ok else '실패'}")


def run_latest_signal_chart_test():
    """[--test-chart] 최근 포착 종목으로 B.C.S 3D 황소 포착 영상(X용 버튼 + 럼블 영문) 테스트 발송"""
    state = load_state()
    episodes = state.get("signal_episodes") or {}
    tracked = state.get("tracked") or {}

    pool = []
    for ep in episodes.values():
        if isinstance(ep, dict) and ep.get("symbol") and not is_stock_or_tradfi_symbol(ep.get("symbol")):
            if to_float(ep.get("entry_price")) > 0:
                pool.append(ep)
    for sym, tv in tracked.items():
        if isinstance(tv, dict) and not is_stock_or_tradfi_symbol(sym):
            if to_float(tv.get("entry_price")) > 0:
                item = dict(tv)
                item["symbol"] = sym
                pool.append(item)

    if not pool:
        send_telegram_reliable("⚠️ [포착 차트 영상 테스트] 저장된 포착 종목 기록이 없습니다.")
        return

    pool.sort(key=lambda x: int(to_float(x.get("created_at"), 0)), reverse=True)
    target = pool[0]

    sym = str(target.get("symbol", "")).upper()
    base = sym.replace("USDT", "")
    entry_p = to_float(target.get("entry_price"))
    is_long = bool(target.get("is_long_term") or target.get("track_type") == "TRACK_D")
    sl_pct = int(round(to_float(target.get("sl_pct"), DEFAULT_LONGTERM_SL_PCT if is_long else DEFAULT_FIXED_SL_PCT)))
    stop_p = to_float(target.get("initial_stop_price") or target.get("stop_price"), entry_p * (1.0 - sl_pct / 100.0))
    tps = target.get("tps") or [entry_p * 1.08, entry_p * 1.15, entry_p * 1.22]
    tp_pcts = target.get("tp_pcts")
    if not isinstance(tp_pcts, list) or len(tp_pcts) < 3:
        tp_pcts = [round((to_float(p, entry_p) - entry_p) / entry_p * 100.0, 1) for p in tps[:3]]

    res_mock = {
        "symbol": sym,
        "base_coin": base,
        "track_type": target.get("track_type", "TRACK_A"),
        "is_long_term": is_long,
        "sub_strategy": str(target.get("sub_strategy") or ""),
        "x_hook_ko": str(target.get("x_hook_ko") or ""),
        "x_hook_jp": str(target.get("x_hook_jp") or ""),
        "x_hook_en": str(target.get("x_hook_en") or ""),
        "score": int(to_float(target.get("score"), ELITE_SCORE_THRESHOLD)),
        "oi_m": to_float(target.get("oi_m"), 0.0),
        "oi_ratio": to_float(target.get("oi_ratio"), 0.0),
        "turnover_m": to_float(target.get("turnover_m"), 0.0),
        "funding_pct": to_float(target.get("funding_pct"), 0.0),
        "rsi6_15m": to_float(target.get("rsi6_15m"), 54.0),
        "vol_mult": to_float(target.get("vol_mult"), 2.4),
        "change_24h": to_float(target.get("change_24h"), 0.0),
        "btc_1h_pct": to_float(target.get("btc_1h_pct"), 0.0),
        "price": entry_p,
        "entry_low": to_float(target.get("entry_low"), entry_p * (0.9920 if is_long else 0.9970)),
        "entry_high": to_float(target.get("entry_high"), entry_p * (1.0050 if is_long else 1.0015)),
        "stop_price": stop_p,
        "sl_pct": sl_pct,
        "tps": tps,
        "tp_pcts": tp_pcts,
        "reasons": target.get("reasons") or [],
    }
    print(f"[B.C.S 포착 차트 영상 수동 테스트 시작] 대상: {sym} (점수 {res_mock['score']} · {'장기' if is_long else '단기'})")
    _send_signal_media_and_forms(res_mock, is_test=True)
    print(f"[B.C.S 포착 차트 영상 수동 테스트 완료] {sym}")


def main(scan_long_term=True):
    start_t = time.time()
    state = load_state()
    tracked, alert_history = state["tracked"], state["alert_history"]
    sl_history, signal_episodes = state["sl_history"], state["signal_episodes"]
    oi_snapshot = state.setdefault("oi_snapshot", {})
    now_ts = int(time.time())
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")

    tp_params = get_dynamic_tp_params()
    valid_syms, _ = get_valid_bybit_linear_symbols()
    candidates, _, rwa_blocked = get_scanner_candidates()
    sent_count = 0

    _apply_state_cleanup(state, now_ts, rwa_blocked=rwa_blocked)

    # [1단계] 기존 보유 포지션 감시
    active_syms = []
    for sym in list(tracked.keys()):
        t_item = tracked[sym]
        c_at = int(t_item.get("created_at", 0))
        sync_episode_ledger(signal_episodes, sym, t_item, sl_history)
        if c_at > int(alert_history.get(sym, 0)) and (now_ts - c_at) <= 172800:
            alert_history[sym] = c_at
        is_done = bool(t_item.get("sl_alerted") or t_item.get("tp3_completed") or t_item.get("expired_closed") or t_item.get("closed_alerted"))
        if not is_done:
            active_syms.append(sym)

    if active_syms:
        pre_eval_tracked = {s: copy.deepcopy(tracked[s]) for s in active_syms}
        pre_eval_episodes = {}
        for s in active_syms:
            ek_s = f"{s}_{int(to_float(tracked[s].get('created_at'), 0))}"
            if ek_s in signal_episodes:
                pre_eval_episodes[ek_s] = copy.deepcopy(signal_episodes[ek_s])

        pending_msgs = []
        pending_videos = []
        pending_pm_wins = []
        pending_pm_sls = []
        emitted_syms = []
        added_sl_keys = []
        pre_pm_snapshot = _read_json(POSTMORTEM_DB_FILE)

        with ThreadPoolExecutor(max_workers=8) as ex:
            f_map = {
                ex.submit(evaluate_single_tracked_1m, s, tracked[s], now_ts, tp_params, valid_syms): s
                for s in active_syms
            }
            for fut in as_completed(f_map):
                s = f_map[fut]
                try:
                    out = fut.result()
                    if out and out.get("sl_record"):
                        k, v = out["sl_record"]
                        sl_history[k] = v
                        added_sl_keys.append(k)
                    if out and out.get("pm_win_payload"):
                        pending_pm_wins.append(out["pm_win_payload"])
                    if out and out.get("pm_sl_payload"):
                        pending_pm_sls.append(out["pm_sl_payload"])
                    sync_episode_ledger(signal_episodes, s, tracked[s], sl_history)
                    out_msgs = (out or {}).get("messages", [])
                    if out_msgs:
                        emitted_syms.append(s)
                        pending_msgs.extend(out_msgs)
                    if out and out.get("video_payload"):
                        pending_videos.append(out["video_payload"])
                except Exception as e:
                    print(f"[1분봉 감시 예외] {s}: {e}")

        # 메인 스레드에서 순차 기록하여 postmortem_db.json 동시 쓰기 경합 원천 차단
        if postmortem is not None:
            for pw in pending_pm_wins:
                if hasattr(postmortem, "record_win_postmortem"):
                    try:
                        postmortem.record_win_postmortem(pw)
                    except Exception as pe:
                        print(f"[postmortem 승리 기록 예외] {pe}")
            for ps in pending_pm_sls:
                if hasattr(postmortem, "record_sl_postmortem"):
                    try:
                        postmortem.record_sl_postmortem(ps)
                    except Exception as pe:
                        print(f"[postmortem 손절 기록 예외] {pe}")

        save_state(state)
        if pending_msgs:
            if _ensure_synced_before_alert(state_ref=state):
                for m in pending_msgs:
                    send_telegram_reliable(m)
                    sent_count += 1
                for vp in pending_videos:
                    if _send_profit_replay_video(vp, notify_error=True):
                        sent_count += 1
            else:
                for s_rb in emitted_syms:
                    if s_rb in pre_eval_tracked:
                        tracked[s_rb] = pre_eval_tracked[s_rb]
                        ek_rb = f"{s_rb}_{int(to_float(tracked[s_rb].get('created_at'), 0))}"
                        if ek_rb in pre_eval_episodes:
                            signal_episodes[ek_rb] = pre_eval_episodes[ek_rb]
                        else:
                            signal_episodes.pop(ek_rb, None)
                for sl_k_rb in added_sl_keys:
                    sl_history.pop(sl_k_rb, None)
                if (pending_pm_wins or pending_pm_sls) and pre_pm_snapshot:
                    _write_json_atomic(POSTMORTEM_DB_FILE, pre_pm_snapshot)
                    if postmortem is not None and hasattr(postmortem, "invalidate_cache"):
                        postmortem.invalidate_cache()
                save_state(state)
                print(f"[중복방지 보류·롤백완료] Git 동기화 실패로 추적 알림 {len(pending_msgs)}건 원복 (다음 회차 자동 재시도)")

    # [오답노트 v3] 손절 후 2시간+ 경과 종목 자동 사후 부검 (72시간 백로그 소급 포함)
    if postmortem is not None and hasattr(postmortem, "run_post_sl_autopsy"):
        try:
            autopsied = postmortem.run_post_sl_autopsy(fetch_klines, max_checks=4)
            if autopsied:
                print(f"[사후 부검 완료] {autopsied}건 분석 반영")
        except Exception:
            pass

    if not candidates:
        save_state(state)
        print(f"[{now_str}] ⚠️ [경고] 후보군 수집 0건 (API 제한/네트워크 확인 필요 | 기존 감시 {sent_count}건 완료)")
        return

    oi_ref_map = _get_oi_ref_and_update_snapshot(oi_snapshot, candidates, now_ts)

    # [2단계] BTC 3단계 레짐 체크
    market_regime = check_btc_market_regime()
    if market_regime["gate_mode"] == "FULL_LOCK":
        save_state(state)
        print(f"[{now_str}] 🛑 [BTC 폭락 전면 차단] {market_regime['reason']} (기존 감시 {sent_count}건 완료)")
        return
    if market_regime["gate_mode"] == "COUNTER_TREND_ONLY":
        print(f"[{now_str}] ⚠️ {market_regime['reason']}")

    active_short_cnt = 0
    active_long_cnt = 0
    for s_k, t_v in tracked.items():
        if not isinstance(t_v, dict) or is_stock_or_tradfi_symbol(s_k):
            continue
        if t_v.get("sl_alerted") or t_v.get("tp3_completed") or t_v.get("expired_closed") or t_v.get("closed_alerted"):
            continue
        if t_v.get("is_long_term") or t_v.get("track_type") == "TRACK_D":
            active_long_cnt += 1
        else:
            active_short_cnt += 1

    min_score_short = ELITE_SCORE_THRESHOLD
    min_score_long = ELITE_SCORE_THRESHOLD

    def _recent_sl_count(sym_check):
        return sum(
            1 for v in sl_history.values()
            if isinstance(v, dict) and str(v.get("symbol", "")).upper() == sym_check and (now_ts - int(to_float(v.get("sl_at"), 0))) < RE_ALERT_COOLDOWN_SEC
        )

    def _latest_sl_at(sym_check):
        latest_ts = 0
        pt = tracked.get(sym_check)
        if isinstance(pt, dict) and pt.get("sl_alerted"):
            ts_pt = int(to_float(pt.get("sl_at") or pt.get("created_at"), 0))
            if ts_pt > latest_ts:
                latest_ts = ts_pt
        for v in sl_history.values():
            if isinstance(v, dict) and str(v.get("symbol", "")).upper() == sym_check:
                ts_v = int(to_float(v.get("sl_at"), 0))
                if ts_v > latest_ts:
                    latest_ts = ts_v
        return latest_ts

    def _closed_profit_recently(sym_check):
        pt = tracked.get(sym_check)
        if pt and (pt.get("tp3_completed") or pt.get("trailing_closed") or pt.get("closed_alerted")) and not pt.get("sl_alerted") and not pt.get("expired_closed"):
            close_ts = int(to_float(pt.get("tp3_at"), 0))
            if close_ts > 0 and (now_ts - close_ts) < TP_CLOSE_REENTRY_COOLDOWN_SEC:
                return True
        for ep in signal_episodes.values():
            if isinstance(ep, dict) and str(ep.get("symbol", "")).upper() == sym_check:
                if (ep.get("tp3_completed") or ep.get("trailing_closed") or ep.get("closed_alerted")) and not ep.get("sl_alerted") and not ep.get("expired_closed"):
                    close_ts = int(to_float(ep.get("tp3_at"), 0))
                    if close_ts > 0 and (now_ts - close_ts) < TP_CLOSE_REENTRY_COOLDOWN_SEC:
                        return True
        return False

    to_analyze = []
    for c in candidates:
        sym = c["symbol"]
        if (valid_syms and sym not in valid_syms) or is_stock_or_tradfi_symbol(sym):
            continue
        prev_t = tracked.get(sym)
        if prev_t and not prev_t.get("sl_alerted") and not prev_t.get("tp3_completed") and not prev_t.get("expired_closed") and not prev_t.get("closed_alerted"):
            continue
        if _closed_profit_recently(sym):
            continue

        latest_sl_ts = _latest_sl_at(sym)
        was_sl_24h = latest_sl_ts > 0 and (now_ts - latest_sl_ts) < RE_ALERT_COOLDOWN_SEC
        sl_cnt = _recent_sl_count(sym)
        if was_sl_24h:
            if sl_cnt >= 2 or (now_ts - latest_sl_ts) < SL_RECOVERY_COOLDOWN_SEC:
                continue
        else:
            if (now_ts - int(to_float(alert_history.get(sym), 0))) < RE_ALERT_COOLDOWN_SEC:
                continue
        to_analyze.append(c)

    results = []
    analyze_err_cnt = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        f_map = {
            ex.submit(
                analyze_symbol,
                c,
                oi_ref_map.get(c["symbol"]),
                market_regime,
                scan_long_term,
                min_score_short,
                min_score_long,
            ): c["symbol"]
            for c in to_analyze
        }
        for fut in as_completed(f_map):
            sym_a = f_map[fut]
            try:
                r = fut.result()
                if r:
                    results.append(r)
            except Exception as e:
                analyze_err_cnt += 1
                if analyze_err_cnt <= 3:
                    print(f"[분석 예외] {sym_a}: {e}")

    results.sort(key=lambda x: x["score"], reverse=True)
    new_sent = 0
    for res in results:
        if new_sent >= MAX_NEW_ALERTS_PER_SCAN:
            break
        sym = res["symbol"]
        if is_stock_or_tradfi_symbol(sym):
            continue
        prev_t = tracked.get(sym)
        if prev_t and not prev_t.get("sl_alerted") and not prev_t.get("tp3_completed") and not prev_t.get("expired_closed") and not prev_t.get("closed_alerted"):
            continue
        if _closed_profit_recently(sym):
            continue

        is_res_long = bool(res.get("is_long_term") or res.get("track_type") == "TRACK_D")
        if int(res.get("score", 0)) < ELITE_SCORE_THRESHOLD:
            continue

        latest_sl_ts = _latest_sl_at(sym)
        elapsed_since_sl = (now_ts - latest_sl_ts) if latest_sl_ts > 0 else (RE_ALERT_COOLDOWN_SEC + 1)
        was_sl_24h = latest_sl_ts > 0 and elapsed_since_sl < RE_ALERT_COOLDOWN_SEC
        elapsed_alert = now_ts - int(to_float(alert_history.get(sym), 0))
        sl_cnt = _recent_sl_count(sym)

        if was_sl_24h:
            if (
                sl_cnt >= 2
                or elapsed_since_sl < SL_RECOVERY_COOLDOWN_SEC
                or res["score"] < REENTRY_CUT_SCORE
                or to_float(res.get("rsi6_15m"), 50.0) >= 68.0
            ):
                continue
            orig_title = str(res.get("track_title", "🚀 [타점 포착]"))
            if "재진입" not in orig_title:
                res["track_title"] = f"{orig_title} (🔄재진입)"
            if "스탑헌팅 바닥 확인 후 비과열 V자 재탈환" not in res["reasons"]:
                res["reasons"].insert(0, "스탑헌팅 바닥 확인 후 비과열 V자 재탈환")
            res["reason_str"] = " / ".join(res["reasons"])
        elif elapsed_alert < RE_ALERT_COOLDOWN_SEC:
            continue

        prev_tracked_snap = copy.deepcopy(tracked.get(sym))
        prev_alert_ts = alert_history.get(sym)
        new_ep_key = f"{sym}_{now_ts}"
        prev_ep_snap = copy.deepcopy(signal_episodes.get(new_ep_key))

        # 한/일/영 포착근거 3종을 bot_state.json에 영구 보관 → B.C.S X·럼블 포착/익절 영상 100% 일치
        hook_ko, hook_jp, hook_en = build_x_hook_triplet(res)
        res["x_hook_ko"] = hook_ko
        res["x_hook_jp"] = hook_jp
        res["x_hook_en"] = hook_en

        tracked[sym] = {
            "created_at": now_ts, "last_checked_ts": now_ts, "track_type": res["track_type"],
            "is_long_term": is_res_long,
            "sub_strategy": str(res.get("sub_strategy") or ""),
            "x_hook_ko": hook_ko,
            "x_hook_jp": hook_jp,
            "x_hook_en": hook_en,
            "score": res["score"], "entry_price": res["price"], "swing_high_line": res["swing_high_line"],
            "entry_low": res["entry_low"], "entry_high": res["entry_high"],
            "initial_stop_price": res["stop_price"], "stop_price": res["stop_price"],
            "sl_pct": res["sl_pct"], "tps": res["tps"], "tp_pcts": res["tp_pcts"],
            "vol_mult": res.get("vol_mult", 1.0), "rsi6_15m": res.get("rsi6_15m", 50.0),
            "oi_m": res.get("oi_m", 0.0), "oi_ratio": res.get("oi_ratio", 0.0),
            "turnover_m": res.get("turnover_m", 0.0), "change_24h": res.get("change_24h", 0.0),
            "funding_pct": res.get("funding_pct", 0.0), "btc_1h_pct": res.get("btc_1h_pct", 0.0),
            "reasons": res.get("reasons", []),
            "max_high_price": res["price"], "peak_ts_ms": now_ts * 1000, "max_favorable_pct": 0.0,
        }
        alert_history[sym] = now_ts
        sync_episode_ledger(signal_episodes, sym, tracked[sym], sl_history)
        save_state(state)

        if _ensure_synced_before_alert(state_ref=state):
            _send_signal_notifications(res, now_str)
            new_sent += 1
            sent_count += 1
            if is_res_long:
                active_long_cnt += 1
            else:
                active_short_cnt += 1
        else:
            if prev_tracked_snap is None:
                tracked.pop(sym, None)
            else:
                tracked[sym] = prev_tracked_snap
            if prev_alert_ts is None:
                alert_history.pop(sym, None)
            else:
                alert_history[sym] = prev_alert_ts
            if prev_ep_snap is None:
                signal_episodes.pop(new_ep_key, None)
            else:
                signal_episodes[new_ep_key] = prev_ep_snap
            save_state(state)
            print(f"[중복방지 보류·롤백완료] Git 동기화 실패로 {sym} 신규 알림 원복 (다음 회차 재평가)")

    save_state(state)
    lt_lbl = "장기ON" if scan_long_term else "단기전용"
    top_info = f"최고 ${results[0].get('base_coin', results[0]['symbol'])} {results[0]['score']}점({results[0]['track_type']})" if results else "통과없음"
    err_info = f" · 예외{analyze_err_cnt}" if analyze_err_cnt > 0 else ""
    print(
        f"[{now_str}] 스캔 완료 ({time.time() - start_t:.1f}초 | {lt_lbl} | 게이트:{market_regime['gate_mode']} | "
        f"퍼널: 후보{len(candidates)}→분석{len(to_analyze)}→통과{len(results)}({top_info}{err_info}) | "
        f"보유 단기{active_short_cnt}·장기{active_long_cnt} · 컷{ELITE_SCORE_THRESHOLD}/{REENTRY_CUT_SCORE} | "
        f"BTC 15m {market_regime['btc_15m_pct']:+.2f}% / 1H {market_regime['btc_1h_pct']:+.2f}% / 4H {market_regime['btc_4h_pct']:+.2f}%) - 전송 {sent_count}건"
    )


def run_loop_mode(max_iterations=70, sleep_sec=285, max_budget_sec=16200):
    """4시간 30분(270분) 무공백 릴레이 루프"""
    loop_start = time.time()
    budget_min = max_budget_sec / 60.0

    for i in range(1, max_iterations + 1):
        elapsed = time.time() - loop_start
        if i > 1 and elapsed >= max_budget_sec:
            print(f"[릴레이 예산 도달] {elapsed / 60.0:.1f}분 / {budget_min:.0f}분 경과 — 대기 중인 다음 슬롯으로 바통 터치합니다.")
            break

        scan_lt = (i % 3 == 1)
        print(
            f"=== [회차 {i}/{max_iterations} | 경과 {elapsed / 60.0:.1f}분 / {budget_min:.0f}분] "
            f"5분 주기 스캔 시작 ({'단기+장기' if scan_lt else '단기전용'}) ==="
        )
        _git_sync_state()
        try:
            main(scan_long_term=scan_lt)
        except Exception as e:
            print(f"[스캔 루프 예외] {e}")
        _git_sync_state()

        if i < max_iterations:
            rem_budget = max_budget_sec - (time.time() - loop_start)
            max_wait_allowed = rem_budget - 45.0
            if max_wait_allowed < 60.0:
                print(f"[릴레이 정상 마무리] 잔여 시간 {rem_budget:.0f}초 — 대기 중인 다음 슬롯으로 바통 터치합니다.")
                break
            time.sleep(min(sleep_sec, max_wait_allowed))


if __name__ == "__main__":
    if "--test-chart" in sys.argv:
        run_latest_signal_chart_test()
    elif "--test-video" in sys.argv:
        run_latest_profit_video_test()
    elif "--loop" in sys.argv:
        run_loop_mode()
    else:
        main(scan_long_term=True)
        _git_sync_state()
# === END OF FILE ===
