import os, sys, re, time, copy, signal, threading, tempfile, traceback, requests
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import config as cfg
import api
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
    LONGTERM_AFTER_SL_COOLDOWN_SEC,
    LONGTERM_AFTER_TP_COOLDOWN_SEC,
    LONGTERM_SAME_SYMBOL_COOLDOWN_SEC,
    REGIME_POLICY,
    MAX_ACTIVE_LONGTERM,
    BEAR_SHORT_SCORE_THRESHOLD,
    ALT_BLEED_BREADTH_PCT,
    ALT_BULL_BREADTH_PCT,
    POSTMORTEM_DB_FILE,
    to_float,
)
from api import (
    get_scanner_candidates,
    fetch_klines,
    fetch_btc_reference_klines,
    get_valid_bybit_linear_symbols,
    is_stock_or_tradfi_symbol,
    clean_url,
)
from analyzer import analyze_symbol, get_dynamic_tp_params
from track_longterm import _calc_ppo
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
    _imp_err_msg = f"notifier 영상 함수 import 실패: {cfg.sanitize_public_log(_imp_e)}"
    print(f"[경고] {_imp_err_msg}")
    generate_profit_replay_video_bytes = None
    send_telegram_video_with_caption = None
    get_last_video_error = lambda msg=_imp_err_msg: msg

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
    from notifier import send_telegram_document
except Exception:
    send_telegram_document = None

try:
    from video_signal_v2 import (
        generate_signal_chart_video_bytes_v2,
        render_v2_signal_thumbnail_png,
        _dispatch_v2_signal_to_telegram,
    )
except Exception as _v2_imp_e:
    print(f"[경고] video_signal_v2 import 실패(V1 폴백 대기): {cfg.sanitize_public_log(_v2_imp_e)}")
    generate_signal_chart_video_bytes_v2 = None
    render_v2_signal_thumbnail_png = None
    _dispatch_v2_signal_to_telegram = None

try:
    from weekly_report_builder import (
        find_pending_top3_win_batch,
        generate_weekly_report,
    )
except Exception as _top3_imp_e:
    print(f"[경고] weekly_report_builder import 실패(3종 익절 자동발송 대기): {cfg.sanitize_public_log(_top3_imp_e)}")
    find_pending_top3_win_batch = None
    generate_weekly_report = None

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
_BTC_MACRO_CACHE = {"ts": 0.0, "df4h": None, "df1d": None}
_BTC_MACRO_HYST = {"regime": ""}
BTC_MACRO_CACHE_TTL_SEC = 900.0
_STOP_EVENT = threading.Event()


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
    cur_markup = reply_markup

    for attempt in range(3):
        payload = {"chat_id": chat_id, "text": cur_text, "disable_web_page_preview": True}
        if cur_markup:
            payload["reply_markup"] = cur_markup
        if cur_pm:
            payload["parse_mode"] = cur_pm
        try:
            r = requests.post(url, json=payload, timeout=12)
            if r.status_code == 200:
                time.sleep(0.6)
                return True
            if r.status_code == 429:
                try:
                    wait_s = min(30, max(1, int(to_float((r.json().get("parameters") or {}).get("retry_after"), 3))))
                except Exception:
                    wait_s = 3
                time.sleep(wait_s + 0.5)
                continue
            print(f"[Telegram sendMessage 오류 {attempt + 1}/3] HTTP {r.status_code}: {cfg.sanitize_public_log(r.text)[:160]}")
            if r.status_code == 400 and cur_pm:
                cur_pm = None
                cur_text = re.sub(r"</?(?:b|i|code|pre)>", "", cur_text)
                continue
            if r.status_code == 400 and cur_markup is not None:
                cur_markup = None
                continue
            if r.status_code in (400, 401, 403, 413):
                break
        except Exception as e:
            print(f"[Telegram sendMessage 예외 {attempt + 1}/3] {cfg.sanitize_public_log(e)[:180]}")
        time.sleep(1.0)
    return False


def check_btc_market_regime(candidates=None, use_macro_cache=True):
    """BTC 3단계 단기 레짐 + 4H/1D 매크로 추세(BULL/NEUTRAL/BEAR) + 알트 시장 폭 통합 판정"""
    cands_list = [c for c in (candidates or []) if isinstance(c, dict)]
    if cands_list:
        up_cnt = sum(1 for c in cands_list if to_float(c.get("change_24h"), 0.0) > 0.0)
        alt_breadth_pct = round((up_cnt / len(cands_list)) * 100.0, 1)
        alt_bleed = bool(alt_breadth_pct < float(ALT_BLEED_BREADTH_PCT))
    else:
        alt_breadth_pct = 50.0
        alt_bleed = False

    regime = {
        "gate_mode": "OPEN",
        "gate_locked": False,
        "macro_regime": "BTC_NEUTRAL_MACRO",
        "policy": dict(REGIME_POLICY["BTC_NEUTRAL_MACRO"]),
        "alt_breadth_pct": alt_breadth_pct,
        "alt_bleed": alt_bleed,
        "btc_15m_pct": 0.0,
        "btc_1h_pct": 0.0,
        "btc_4h_pct": 0.0,
        "btc_df_1h": None,
        "btc_data_ok": False,
        "reason": "정상",
    }
    try:
        if fetch_klines is not api.fetch_klines:
            df15 = fetch_klines("BTCUSDT", interval="15", limit=24)
            if df15 is None or df15.empty or len(df15) < 2:
                time.sleep(0.3)
                df15 = fetch_klines("BTCUSDT", interval="15", limit=24)
            df1h = fetch_klines("BTCUSDT", interval="60", limit=80)
            if df1h is None or df1h.empty or len(df1h) < 2:
                time.sleep(0.3)
                df1h = fetch_klines("BTCUSDT", interval="60", limit=80)
            now_m = time.time()
            if (
                use_macro_cache
                and (now_m - _BTC_MACRO_CACHE["ts"]) < BTC_MACRO_CACHE_TTL_SEC
                and _BTC_MACRO_CACHE["df4h"] is not None
                and _BTC_MACRO_CACHE["df1d"] is not None
            ):
                df4h = _BTC_MACRO_CACHE["df4h"]
                df1d = _BTC_MACRO_CACHE["df1d"]
            else:
                df4h = fetch_klines("BTCUSDT", interval="240", limit=60)
                df1d = fetch_klines("BTCUSDT", interval="D", limit=35)
                if (
                    df4h is not None and not df4h.empty and len(df4h) >= 20
                    and df1d is not None and not df1d.empty and len(df1d) >= 20
                ):
                    _BTC_MACRO_CACHE.update({"ts": now_m, "df4h": df4h, "df1d": df1d})
        else:
            ref_k = fetch_btc_reference_klines(use_cache=use_macro_cache)
            df15 = ref_k.get("15m")
            df1h = ref_k.get("1h")
            df4h = ref_k.get("4h")
            df1d = ref_k.get("1d")

        if df1h is not None and not df1h.empty:
            regime["btc_df_1h"] = df1h

        ok_15, ok_1h = False, False
        rolling_1h_from_15m = None
        if df15 is not None and not df15.empty and len(df15) >= 2:
            c_now = to_float(df15["close"].iloc[-1])
            o_now = to_float(df15["open"].iloc[-1], c_now)
            c_prev = to_float(df15["close"].iloc[-2], c_now)
            o_prev = to_float(df15["open"].iloc[-2], c_prev)
            if o_now > 0 and c_prev > 0:
                cands_15 = [(c_now - o_now) / o_now * 100.0, (c_now - c_prev) / c_prev * 100.0]
                if o_prev > 0 and "timestamp" in df15.columns:
                    # 15m 정시 직후(3분 이내) 직전 봉 급락 리셋 방지
                    ts_last_15 = int(to_float(df15["timestamp"].iloc[-1], 0.0))
                    if ts_last_15 > 0 and 0 <= (int(time.time() * 1000) - ts_last_15) < 180_000:
                        cands_15.append((c_now - o_prev) / o_prev * 100.0)
                regime["btc_15m_pct"] = round(min(cands_15), 2)
                ok_15 = True
            if len(df15) >= 5 and c_now > 0:
                c_4ago = to_float(df15["close"].iloc[-5], c_now)
                hi_4 = to_float(df15["high"].iloc[-4:].max(), c_now) if "high" in df15.columns else c_now
                if c_4ago > 0:
                    r60 = (c_now - c_4ago) / c_4ago * 100.0
                    dd60 = ((c_now - hi_4) / hi_4 * 100.0) if hi_4 > 0 else r60
                    rolling_1h_from_15m = min(r60, dd60)

        if df1h is not None and not df1h.empty and len(df1h) >= 2:
            c_now_h = to_float(df1h["close"].iloc[-1])
            o_now_h = to_float(df1h["open"].iloc[-1], c_now_h)
            c_prev_h = to_float(df1h["close"].iloc[-2], c_now_h)
            if o_now_h > 0 and c_prev_h > 0:
                cands_1h = [(c_now_h - o_now_h) / o_now_h * 100.0, (c_now_h - c_prev_h) / c_prev_h * 100.0]
                if rolling_1h_from_15m is not None:
                    cands_1h.append(rolling_1h_from_15m)
                regime["btc_1h_pct"] = round(min(cands_1h), 2)
                ok_1h = True
            if len(df1h) >= 5:
                c_4h_ago = to_float(df1h["close"].iloc[-5], c_now_h)
                if c_4h_ago > 0:
                    regime["btc_4h_pct"] = round(((c_now_h - c_4h_ago) / c_4h_ago) * 100.0, 2)

        bear_4h = False
        bull_4h = False
        hyst_buf = 0.0
        if df4h is not None and not df4h.empty and len(df4h) >= 20:
            c4h = df4h["close"].astype(float)
            btc_4h_close = to_float(c4h.iloc[-1])
            btc_4h_ema20 = to_float(c4h.ewm(span=20, adjust=False, min_periods=10).mean().iloc[-1])
            btc_4h_ema50 = to_float(c4h.ewm(span=50, adjust=False, min_periods=20).mean().iloc[-1])
            if btc_4h_close > 0 and btc_4h_ema20 > 0 and btc_4h_ema50 > 0:
                bear_4h = (btc_4h_close < btc_4h_ema20 < btc_4h_ema50)
                bull_4h = (btc_4h_close > btc_4h_ema20 > btc_4h_ema50)
                regime["btc_4h_ema20"] = round(btc_4h_ema20, 2)
                regime["btc_4h_ema50"] = round(btc_4h_ema50, 2)

        bear_1d = False
        bull_1d = False
        if df1d is not None and not df1d.empty and len(df1d) >= 20:
            c1d = df1d["close"].astype(float)
            btc_1d_close = to_float(c1d.iloc[-1])
            btc_1d_ma20 = to_float(c1d.rolling(20, min_periods=10).mean().iloc[-1])
            _, _, ppo1d_hist_s = _calc_ppo(c1d, 12, 26, 9)
            btc_1d_ppo_hist = to_float(ppo1d_hist_s.iloc[-1], 0.0)
            if btc_1d_close > 0 and btc_1d_ma20 > 0:
                bear_1d = (btc_1d_close < btc_1d_ma20 and btc_1d_ppo_hist < 0.0)
                bull_1d = (btc_1d_close >= btc_1d_ma20)
                regime["btc_1d_ma20"] = round(btc_1d_ma20, 2)
                regime["btc_1d_ppo_hist"] = round(btc_1d_ppo_hist, 4)

        if bear_4h and bear_1d:
            regime["macro_regime"] = "BTC_BEAR_MACRO"
        elif bull_4h and bull_1d and (alt_breadth_pct >= float(ALT_BULL_BREADTH_PCT)):
            regime["macro_regime"] = "BTC_BULL_MACRO"
        else:
            regime["macro_regime"] = "BTC_NEUTRAL_MACRO"
        if use_macro_cache:
            _BTC_MACRO_HYST["regime"] = regime["macro_regime"]

        regime["policy"] = dict(REGIME_POLICY.get(regime["macro_regime"], REGIME_POLICY["BTC_NEUTRAL_MACRO"]))

        regime["btc_data_ok"] = bool(ok_15 and ok_1h)
        if not regime["btc_data_ok"]:
            print(f"[경고] BTC 레짐 캔들 부분 수신 (15m={ok_15}, 1H={ok_1h})")

        if regime["btc_1h_pct"] <= float(cfg.BTC_CRASH_1H_PCT) or regime["btc_15m_pct"] <= float(cfg.BTC_CRASH_15M_PCT):
            regime["gate_mode"] = "FULL_LOCK"
            regime["gate_locked"] = True
            regime["reason"] = f"BTC 폭락 전면 차단 (15m {regime['btc_15m_pct']:+.2f}%, 1H {regime['btc_1h_pct']:+.2f}%)"
        elif regime["btc_15m_pct"] <= float(cfg.BTC_DUMP_DROP_15M_PCT) or regime["btc_1h_pct"] <= float(cfg.BTC_DUMP_DROP_1H_PCT):
            regime["gate_mode"] = "COUNTER_TREND_ONLY"
            regime["gate_locked"] = False
            regime["reason"] = f"BTC 완만 조정 · 역추세(Track E·F) + 숏스퀴즈(Track G) 전용 모드 (15m {regime['btc_15m_pct']:+.2f}%, 1H {regime['btc_1h_pct']:+.2f}%)"
        else:
            pol_now = regime["policy"]
            regime["reason"] = (
                f"{regime['macro_regime']} · 알트폭 {alt_breadth_pct:.0f}% · "
                f"단기컷 {pol_now['short_cut']}(FG {pol_now['short_fg_cut']}) · 장기허용 {','.join(pol_now['allowed_d_subs'])}"
            )
    except Exception as e:
        print(f"[BTC 레짐 조회 예외] {cfg.sanitize_public_log(e)[:180]}")
    return regime


def get_latest_symbol_close_info(sym_check, tracked, sl_history, signal_episodes):
    """tracked · sl_history · signal_episodes 전체에서 최근 SL / TP 마감 / Track D 마감 시각을 통합 조회한다."""
    sym_u = str(sym_check or "").upper()
    info = {
        "latest_sl_ts": 0,
        "latest_tp_ts": 0,
        "latest_profit_tp_ts": 0,
        "latest_long_close_ts": 0,
    }
    if not sym_u:
        return info

    def _inspect_rec(rec):
        if not isinstance(rec, dict):
            return
        is_lt = bool(rec.get("is_long_term") or rec.get("track_type") == "TRACK_D")
        sl_ts = max(
            int(to_float(rec.get("sl_at"), 0)),
            int(to_float(rec.get("closed_at"), 0)),
            int(to_float(rec.get("last_checked_ts"), 0)),
            int(to_float(rec.get("created_at"), 0)),
        )
        tp_ts = max(
            int(to_float(rec.get("closed_at"), 0)),
            int(to_float(rec.get("tp3_at"), 0)),
            int(to_float(rec.get("be_at"), 0)),
            int(to_float(rec.get("last_checked_ts"), 0)),
            int(to_float(rec.get("created_at"), 0)),
        )

        if rec.get("sl_alerted") and sl_ts > info["latest_sl_ts"]:
            info["latest_sl_ts"] = sl_ts

        is_any_non_sl_close = bool(
            rec.get("tp3_completed")
            or rec.get("trailing_closed")
            or rec.get("be_closed")
            or rec.get("be_protected")
            or rec.get("closed_alerted")
        )
        if is_any_non_sl_close and not rec.get("sl_alerted") and not rec.get("expired_closed"):
            if tp_ts > info["latest_tp_ts"]:
                info["latest_tp_ts"] = tp_ts
            p_ts = max(
                int(to_float(rec.get("tp3_at"), 0)),
                int(to_float(rec.get("closed_at"), 0)),
                int(to_float(rec.get("be_at"), 0)),
            ) or tp_ts
            if p_ts > info["latest_profit_tp_ts"]:
                info["latest_profit_tp_ts"] = p_ts

        if is_lt and (
            rec.get("sl_alerted")
            or rec.get("tp3_completed")
            or rec.get("trailing_closed")
            or rec.get("closed_alerted")
            or rec.get("expired_closed")
            or rec.get("be_closed")
            or rec.get("be_protected")
        ):
            c_ts = max(
                int(to_float(rec.get("sl_at"), 0)),
                int(to_float(rec.get("tp3_at"), 0)),
                int(to_float(rec.get("be_at"), 0)),
                int(to_float(rec.get("closed_at"), 0)),
                int(to_float(rec.get("expired_at"), 0)),
                int(to_float(rec.get("last_checked_ts"), 0)),
            )
            if c_ts > info["latest_long_close_ts"]:
                info["latest_long_close_ts"] = c_ts

    _inspect_rec(tracked.get(sym_u) if isinstance(tracked, dict) else None)
    if isinstance(sl_history, dict):
        for v in sl_history.values():
            if isinstance(v, dict) and str(v.get("symbol", "")).upper() == sym_u:
                ts_v = int(to_float(v.get("sl_at"), 0))
                if ts_v > info["latest_sl_ts"]:
                    info["latest_sl_ts"] = ts_v
                if (v.get("is_long_term") or v.get("track_type") == "TRACK_D") and ts_v > info["latest_long_close_ts"]:
                    info["latest_long_close_ts"] = ts_v
    if isinstance(signal_episodes, dict):
        for ep in signal_episodes.values():
            if isinstance(ep, dict) and str(ep.get("symbol", "")).upper() == sym_u:
                _inspect_rec(ep)
    return info


def _get_symbol_close_history(sym, tracked, sl_history, signal_episodes):
    return get_latest_symbol_close_info(sym, tracked, sl_history, signal_episodes)


def is_closed_profit_recently(close_info, now_ts, cooldown_sec=TP_CLOSE_REENTRY_COOLDOWN_SEC):
    """비-SL(익절·트레일링·본절보호) 마감 후 재진입 쿨다운 이내 여부"""
    p_ts = max(
        int(to_float((close_info or {}).get("latest_profit_tp_ts"), 0)),
        int(to_float((close_info or {}).get("latest_tp_ts"), 0)),
    )
    return bool(p_ts > 0 and (int(now_ts) - p_ts) < int(cooldown_sec))


def compute_allow_longterm_for_symbol(
    close_info,
    now_ts,
    scan_long_term,
    active_long_cnt,
    is_bear_macro=False,
    was_sl_24h=False,
    allow_longterm_in_bear=True,
    max_active_longterm=MAX_ACTIVE_LONGTERM,
    gate_mode="OPEN",
):
    """손절·익절 후 재진입 시 장기(Track D) 오포착을 교차 쿨다운 · 레짐별 보유 상한 · 단기 급락 게이트로 격리한다."""
    if not scan_long_term:
        return False
    if str(gate_mode or "OPEN").upper() != "OPEN":
        return False
    if is_bear_macro and (not allow_longterm_in_bear):
        return False
    if active_long_cnt >= int(max_active_longterm):
        return False
    if was_sl_24h:
        return False

    info = close_info if isinstance(close_info, dict) else {}
    latest_sl_ts = int(to_float(info.get("latest_sl_ts"), 0))
    latest_tp_ts = int(to_float(info.get("latest_tp_ts"), 0))
    latest_long_close_ts = int(to_float(info.get("latest_long_close_ts") or info.get("latest_longterm_close_ts"), 0))

    if latest_sl_ts > 0 and (now_ts - latest_sl_ts) < LONGTERM_AFTER_SL_COOLDOWN_SEC:
        return False
    if latest_tp_ts > 0 and (now_ts - latest_tp_ts) < LONGTERM_AFTER_TP_COOLDOWN_SEC:
        return False
    if latest_long_close_ts > 0 and (now_ts - latest_long_close_ts) < LONGTERM_SAME_SYMBOL_COOLDOWN_SEC:
        return False
    return True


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
            hist.append([now_ts, p if p < 0.001 else round(p, 8), round(oi, 4)])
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


class _ScannerV2NotifAdapter:
    """video_signal_v2 텔레그램 디스패처를 scanner 신뢰 전송 함수에 안전하게 연결"""

    @staticmethod
    def send_telegram_photo_with_caption(img_bytes, caption_text="", reply_markup=None):
        return send_telegram_photo_with_caption(img_bytes, caption_text=caption_text, reply_markup=reply_markup)

    @staticmethod
    def send_telegram_video_with_caption(video_bytes, caption_text="", reply_markup=None, filename="signal_v2_en.mp4", width=1920, height=1080, duration=102):
        return _send_video_compat(
            video_bytes,
            caption_text=caption_text,
            reply_markup=reply_markup,
            filename=filename,
            width=width,
            height=height,
            duration=duration,
        )

    @staticmethod
    def send_telegram_single(text, reply_markup=None, parse_mode=None):
        return send_telegram_reliable(text, reply_markup=reply_markup, parse_mode=parse_mode)

    @staticmethod
    def send_telegram_document(file_bytes, filename="bcs_mla_pack.zip", caption_text="", mime_type="application/zip", reply_markup=None):
        if callable(send_telegram_document):
            return send_telegram_document(
                file_bytes,
                filename=filename,
                caption_text=caption_text,
                mime_type=mime_type,
                reply_markup=reply_markup,
            )
        return False


def _normalize_repo_rel_path(path_str):
    if not path_str:
        return ""
    try:
        rel = os.path.relpath(path_str, ".").replace("\\", "/")
        if rel.startswith("./"):
            rel = rel[2:]
        return "" if rel.startswith("..") else rel
    except Exception:
        return str(path_str).replace("\\", "/")


def _send_signal_media_and_forms(res, is_test=False):
    """
    B.C.S 포착 영상 & 양식 통합 발송 (실전 포착 / --test-chart 공용):
    - USE_SIGNAL_VIDEO_V2=True (기본): V2 16:9 공용 영문차트 마스터 + 공용 영문 하트황소 썸네일 +
      X(인라인 원문입력 버튼 전용) + Rumble 1탭 복사 + YouTube 1탭 복사 발송.
      (실전 포착 시 snapshots/·audio_recipes/ 자동 보존, V2 예외 시 V1 안전 폴백)
    - USE_SIGNAL_VIDEO_V2=False 또는 V2 폴백 시: 기존 V1 한/일·영문 2종 병렬 렌더링 → PNG 폴백.
    """
    base = res.get("base_coin") or res.get("base") or ""
    sym = res.get("symbol", "")

    use_v2 = bool(getattr(cfg, "USE_SIGNAL_VIDEO_V2", False))
    if (
        use_v2
        and callable(generate_signal_chart_video_bytes_v2)
        and callable(_dispatch_v2_signal_to_telegram)
        and callable(send_telegram_video_with_caption)
    ):
        try:
            with tempfile.TemporaryDirectory() as tmp_v2_dir:
                # 미디어 파일 Git 커밋 0% 원칙: 실전/테스트 모두 임시 폴더에서 렌더링·전송 후 즉시 삭제
                v2_out = generate_signal_chart_video_bytes_v2(
                    dict(res),
                    lang="en",
                    out_root=tmp_v2_dir,
                    allow_synthetic_candles=bool(is_test),
                )
                if isinstance(v2_out, dict) and v2_out.get("video"):
                    eff_res = v2_out.get("res_effective") or res
                    base_lbl = str(eff_res.get("base_coin") or base or sym.replace("USDT", "")).upper()
                    rec_meta = {}
                    rec_path_raw = v2_out.get("recipe_path") or ""
                    if rec_path_raw and os.path.exists(rec_path_raw):
                        try:
                            import json as _json_v2
                            with open(rec_path_raw, "r", encoding="utf-8") as rf:
                                rec_meta = _json_v2.load(rf)
                        except Exception:
                            rec_meta = {}

                    thumb_png = ""
                    if (not v2_out.get("thumb_bytes")) and callable(render_v2_signal_thumbnail_png):
                        cand_thumb = os.path.join(tmp_v2_dir, f"{base_lbl.lower()}_thumb_en.png")
                        if render_v2_signal_thumbnail_png(eff_res, v2_out, cand_thumb, rec_meta=rec_meta):
                            thumb_png = cand_thumb

                    tg_bundle = _dispatch_v2_signal_to_telegram(
                        v2_out,
                        eff_res,
                        base_lbl,
                        lg="en",
                        thumb_png=thumb_png,
                        rec_meta=rec_meta,
                        notif_mod=_ScannerV2NotifAdapter(),
                        is_test=bool(is_test),
                    )
                    if bool((tg_bundle or {}).get("_video_sent", True)):
                        disp_tps = [
                            {k: v for k, v in lv.items() if k != "yScaled"}
                            for lv in (v2_out.get("display_tps") or [])
                            if isinstance(lv, dict)
                        ]
                        return {
                            "mode": "v2",
                            "snapshot_path": "",
                            "recipe_path": "",
                            "display_tps": disp_tps,
                            "video_duration_sec": round(to_float(v2_out.get("duration"), 0.0), 3),
                            "video_measured_durs": dict(v2_out.get("measured_durs") or {}),
                        }
                    print(f"[V2 포착 영상 전송 실패 → V1 안전 폴백] {sym}")
                else:
                    print(f"[V2 포착 영상 미생성 → V1 안전 폴백] {sym}")
        except Exception as v2_ex:
            print(f"[V2 포착 영상 예외 → V1 안전 폴백] {sym}: {cfg.sanitize_public_log(v2_ex)}")

    x_msg = build_x_post_message(res)
    markup = build_x_intent_reply_markup(x_msg)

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
    return {"mode": "v1", "snapshot_path": "", "recipe_path": "", "display_tps": []}


def _send_signal_notifications(res, now_str):
    send_telegram_reliable(build_briefing_message(res, now_str))
    return _send_signal_media_and_forms(res, is_test=False)


def _maybe_auto_send_top3_video(state, now_ts):
    """
    [4종 익절 누적 시 자동 발송]
    - 비손절 익절 마감 완료(최종 수익률 >= 3.0%) 종목이 이전 발송 이후 4개 이상 누적되면
      16:9 272초 TOP 4 공용 영문 영상 + 다국어 SRT 자막·메타 및 YouTube 자동 업로드를
      임시 폴더에서 렌더링해 전송 후 즉시 삭제 (중복 발송 방지).
    """
    if not bool(getattr(cfg, "AUTO_SEND_TOP3_ON_3_WINS", True)):
        return False
    if not (callable(find_pending_top3_win_batch) and callable(generate_weekly_report)):
        return False
    try:
        batch_picks, batch_keys = find_pending_top3_win_batch(state, now_ts=now_ts, min_count=4)
    except Exception as ex:
        print(f"[4종 익절 선별 예외] {cfg.sanitize_public_log(ex)}")
        return False
    if len(batch_picks) < 4 or len(batch_keys) < 4:
        return False

    wm = state.setdefault("weekly_meta", {})
    min_gap_sec = int(getattr(cfg, "AUTO_TOP3_MIN_COOLDOWN_SEC", 3600))
    last_sent_at = int(to_float(wm.get("top3_last_sent_at"), 0))
    last_attempt_at = int(to_float(wm.get("top3_last_attempt_at"), 0))
    if last_sent_at > 0 and (int(now_ts) - last_sent_at) < min_gap_sec:
        return False
    if last_attempt_at > 0 and (int(now_ts) - last_attempt_at) < 1800:
        return False

    prev_keys = list(wm.get("top3_published_keys") or [])
    merged_keys = list(dict.fromkeys(prev_keys + list(batch_keys)))[-300:]

    syms_str = ", ".join(p["symbol"] for p in batch_picks)
    print(f"[4종 익절 누적 자동발송 시작] 대상: {syms_str}")
    try:
        with tempfile.TemporaryDirectory() as tmp_top3_dir:
            res_top3 = generate_weekly_report(
                mode="top3",
                state=state,
                manual_picks=[p["symbol"] for p in batch_picks],
                out_root=tmp_top3_dir,
                render_video=True,
                render_mla=True,
                send_telegram=True,
                now_ts=now_ts,
                lang="en",
            )
            if isinstance(res_top3, dict):
                disp_info = res_top3.get("dispatch_ok")
                if isinstance(disp_info, dict):
                    ok_v = bool(disp_info.get("video_sent") or disp_info.get("zip_sent"))
                else:
                    ok_v = bool(res_top3.get("video_path") or res_top3.get("videos"))
            else:
                ok_v = False
            if ok_v:
                wm["top3_published_keys"] = merged_keys
                wm["top3_last_sent_at"] = int(now_ts)
                wm.pop("top3_last_attempt_at", None)
                save_state(state)
                _ensure_synced_before_alert(state_ref=state)
                print(f"[4종 익절 누적 자동발송 완료] {syms_str}")
                return True
            wm["top3_last_attempt_at"] = int(now_ts)
            save_state(state)
            print(f"[4종 익절 자동발송 미완료] 렌더링/텔레그램 전송 미확인 -> 30분 후 재시도 ({syms_str})")
    except Exception as top3_ex:
        wm["top3_last_attempt_at"] = int(now_ts)
        save_state(state)
        print(f"[4종 익절 자동발송 예외] {cfg.sanitize_public_log(top3_ex)}")
    return False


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
    closed_at = int(to_float(target.get("closed_at") or target.get("tp3_at"), 0))
    if closed_at <= created_at:
        closed_at = min(now_ts, created_at + max(1800, int(to_float(target.get("hold_minutes"), 120)) * 60))

    saved_ct = str(target.get("close_type") or "").upper()
    if saved_ct == "TRAILING_100_PROFIT" or str(target.get("trailing_mode") or "").upper() == "SIMPLE_100":
        close_type = "TRAILING_100_PROFIT"
    else:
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
        "trailing_callback_pct": to_float(
            target.get("trailing_callback_pct"),
            float(
                getattr(cfg, "LONG_TRAILING_CALLBACK_PCT", 15.0)
                if is_long
                else getattr(cfg, "SHORT_TRAILING_CALLBACK_PCT", 10.0)
            ),
        ),
        "trailing_callback_basis": str(target.get("trailing_callback_basis") or ""),
        "tps": tps,
        "tp_pcts": tp_pcts,
        "reasons": target.get("reasons") or [],
        "created_at": int(to_float(target.get("created_at"), time.time())),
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

    valid_syms, _ = get_valid_bybit_linear_symbols()
    candidates, _, rwa_blocked = get_scanner_candidates()
    sent_count = 0

    # [선행 레짐 판정] 보유 포지션(TP3 트레일링 폭)과 신규 스캔 양쪽에 3단계 레짐·알트폭 전달
    market_regime = check_btc_market_regime(candidates=candidates)
    macro_regime = str(market_regime.get("macro_regime") or "BTC_NEUTRAL_MACRO").upper()
    policy = market_regime.get("policy") or REGIME_POLICY.get(macro_regime, REGIME_POLICY["BTC_NEUTRAL_MACRO"])
    tp_params = get_dynamic_tp_params(macro_regime)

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
            work_copies = {s: copy.deepcopy(tracked[s]) for s in active_syms}
            f_map = {
                ex.submit(evaluate_single_tracked_1m, s, work_copies[s], now_ts, tp_params, valid_syms, market_regime): s
                for s in active_syms
            }
            for fut in as_completed(f_map):
                s = f_map[fut]
                try:
                    out = fut.result()
                    tracked[s] = work_copies[s]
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
                    out_markups = (out or {}).get("message_markups") or []
                    if out_msgs:
                        emitted_syms.append(s)
                        for m_idx, m_txt in enumerate(out_msgs):
                            m_mk = out_markups[m_idx] if m_idx < len(out_markups) else None
                            pending_msgs.append((m_txt, m_mk))
                    if out and out.get("video_payload"):
                        pending_videos.append(out["video_payload"])
                except Exception as e:
                    print(f"[1분봉 감시 예외] {s}: {cfg.sanitize_public_log(e)[:160]}")

        # 메인 스레드에서 순차 기록하여 postmortem_db.json 동시 쓰기 경합 원천 차단 (1/1 동결 시 스냅샷 1회 봉인 후 기록 스킵)
        if postmortem is not None:
            if cfg.is_auto_learning_frozen(now_ts):
                if hasattr(postmortem, "freeze_postmortem_snapshot"):
                    try:
                        postmortem.freeze_postmortem_snapshot(now_ts=now_ts)
                    except Exception as pe:
                        print(f"[postmortem 동결 봉인 예외] {pe}")
            else:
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
                for m_item in pending_msgs:
                    if isinstance(m_item, tuple):
                        m_txt, m_mk = m_item
                        if m_mk:
                            send_telegram_reliable(m_txt, reply_markup=m_mk)
                        else:
                            send_telegram_reliable(m_txt)
                    else:
                        send_telegram_reliable(m_item)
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
                if (pending_pm_wins or pending_pm_sls) and pre_pm_snapshot is not None:
                    _write_json_atomic(POSTMORTEM_DB_FILE, pre_pm_snapshot)
                    if postmortem is not None and hasattr(postmortem, "invalidate_cache"):
                        postmortem.invalidate_cache()
                save_state(state)
                print(f"[중복방지 보류·롤백완료] Git 동기화 실패로 추적 알림 {len(pending_msgs)}건 원복 (다음 회차 자동 재시도)")

    # [3종 익절 누적 자동발송] 신규 비손절 익절 3종목 누적 시 210초 TOP 3 영상 + 다국어 자막·더빙 ZIP 자동 발송
    if _maybe_auto_send_top3_video(state, now_ts):
        sent_count += 1

    # [오답노트 v4] 손절 후 2시간+ 경과 종목 자동 사후 부검 (동결 모드 시 스냅샷 1회 봉인 후 생략)
    if postmortem is not None:
        if cfg.is_auto_learning_frozen(now_ts):
            if hasattr(postmortem, "freeze_postmortem_snapshot"):
                try:
                    postmortem.freeze_postmortem_snapshot(now_ts=now_ts)
                except Exception:
                    pass
        elif hasattr(postmortem, "run_post_sl_autopsy"):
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

    # [2단계] BTC 3단계 레짐 게이트(신규 진입 제어 — 공개 Actions 로그에 내부 임계치 비노출)
    is_bear_macro = (macro_regime == "BTC_BEAR_MACRO")
    if market_regime["gate_mode"] == "FULL_LOCK":
        save_state(state)
        print(f"[{now_str}] 🛑 [신규 진입 전면 보류] 마켓 변동성 보호 모드 (기존 감시 {sent_count}건 완료)")
        return
    if market_regime["gate_mode"] == "COUNTER_TREND_ONLY":
        print(f"[{now_str}] ⚠️ [마켓 방어 모드] 선별 트랙 스캔 진행")
    else:
        print(f"[{now_str}] 🧭 [마켓 정상 모드] 스캔 진행")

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

    min_score_short = int(policy.get("short_cut", ELITE_SCORE_THRESHOLD))
    min_score_fg = int(policy.get("short_fg_cut", min_score_short))
    min_score_long = int(policy.get("long_cut", ELITE_SCORE_THRESHOLD))
    max_active_short_now = int(policy.get("max_active_short", getattr(cfg, "MAX_ACTIVE_SHORTTERM", 4)))
    max_active_long_now = int(policy.get("max_active_long", MAX_ACTIVE_LONGTERM))

    def _recent_sl_count(sym_check):
        return sum(
            1 for v in sl_history.values()
            if isinstance(v, dict) and str(v.get("symbol", "")).upper() == sym_check and (now_ts - int(to_float(v.get("sl_at"), 0))) < RE_ALERT_COOLDOWN_SEC
        )

    close_info_cache = {}

    def _close_info(sym_check):
        sym_u = str(sym_check or "").upper()
        if sym_u not in close_info_cache:
            close_info_cache[sym_u] = _get_symbol_close_history(sym_u, tracked, sl_history, signal_episodes)
        return close_info_cache[sym_u]

    def _latest_sl_at(sym_check):
        return _close_info(sym_check)["latest_sl_ts"]

    def _closed_profit_recently(sym_check):
        return is_closed_profit_recently(_close_info(sym_check), now_ts)

    to_analyze = []
    allow_long_map = {}
    for c in candidates:
        sym = c["symbol"]
        if (valid_syms and sym not in valid_syms) or is_stock_or_tradfi_symbol(sym):
            continue
        prev_t = tracked.get(sym)
        if prev_t and not prev_t.get("sl_alerted") and not prev_t.get("tp3_completed") and not prev_t.get("expired_closed") and not prev_t.get("closed_alerted"):
            continue
        if _closed_profit_recently(sym):
            continue

        c_info = _close_info(sym)
        latest_sl_ts = c_info["latest_sl_ts"]
        was_sl_24h = latest_sl_ts > 0 and (now_ts - latest_sl_ts) < RE_ALERT_COOLDOWN_SEC
        sl_cnt = _recent_sl_count(sym)
        if was_sl_24h:
            if sl_cnt >= 2 or (now_ts - latest_sl_ts) < SL_RECOVERY_COOLDOWN_SEC:
                continue
        else:
            if (now_ts - int(to_float(alert_history.get(sym), 0))) < RE_ALERT_COOLDOWN_SEC:
                continue
        allow_long_map[sym] = compute_allow_longterm_for_symbol(
            close_info=c_info,
            now_ts=now_ts,
            scan_long_term=scan_long_term,
            active_long_cnt=active_long_cnt,
            is_bear_macro=is_bear_macro,
            was_sl_24h=was_sl_24h,
            max_active_longterm=max_active_long_now,
            gate_mode=market_regime["gate_mode"],
        )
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
                bool(scan_long_term and allow_long_map.get(c["symbol"], False)),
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
        # 하락장 Track G 89점 예외 할인 제거: TRACK_F만 min_score_fg 적용, TRACK_G는 일반 단기 컷(min_score_short) 적용
        req_score_cut = (
            min_score_long
            if is_res_long
            else (min_score_fg if res.get("track_type") == "TRACK_F" else min_score_short)
        )
        if int(res.get("score", 0)) < req_score_cut:
            continue

        c_info = _close_info(sym)
        latest_sl_ts = c_info["latest_sl_ts"]
        elapsed_since_sl = (now_ts - latest_sl_ts) if latest_sl_ts > 0 else (RE_ALERT_COOLDOWN_SEC + 1)
        was_sl_24h = latest_sl_ts > 0 and elapsed_since_sl < RE_ALERT_COOLDOWN_SEC
        if is_res_long and (
            was_sl_24h
            or (not allow_long_map.get(sym, False))
            or active_long_cnt >= max_active_long_now
        ):
            continue
        if (not is_res_long) and active_short_cnt >= max_active_short_now:
            continue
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
            "macro_regime": str(res.get("macro_regime") or macro_regime),
            "bear_bounce_entry": bool(res.get("bear_bounce_entry", (not is_res_long) and (str(res.get("macro_regime") or macro_regime).upper() == "BTC_BEAR_MACRO"))),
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
            "funding_pct": res.get("funding_pct", 0.0),
            "funding_interval_h": to_float(res.get("funding_interval_h"), 8.0),
            "funding_8h_pct": to_float(res.get("funding_8h_pct"), to_float(res.get("funding_pct"), 0.0)),
            "orderflow": copy.deepcopy(res.get("orderflow") or {}),
            "trailing_mode": "SIMPLE_100" if bool(getattr(cfg, "USE_SIMPLE_TRAILING_100", True)) else "LEGACY",
            "trailing_callback_pct": (
                to_float(res.get("trailing_callback_pct"), 0.0)
                if to_float(res.get("trailing_callback_pct"), 0.0) > 0.0
                else float(
                    getattr(cfg, "LONG_TRAILING_CALLBACK_PCT", 15.0)
                    if is_res_long
                    else getattr(cfg, "SHORT_TRAILING_CALLBACK_PCT", 10.0)
                )
            ),
            "trailing_callback_basis": str(res.get("trailing_callback_basis") or ""),
            "btc_1h_pct": res.get("btc_1h_pct", 0.0),
            "reasons": res.get("reasons", []),
            "max_high_price": res["price"], "peak_ts_ms": now_ts * 1000, "max_favorable_pct": 0.0,
        }
        alert_history[sym] = now_ts
        sync_episode_ledger(signal_episodes, sym, tracked[sym], sl_history)
        save_state(state)

        res["created_at"] = now_ts
        if _ensure_synced_before_alert(state_ref=state):
            media_meta = _send_signal_notifications(res, now_str)
            if isinstance(media_meta, dict):
                snap_p = str(media_meta.get("snapshot_path") or "").strip()
                rec_p = str(media_meta.get("recipe_path") or "").strip()
                disp_tps = media_meta.get("display_tps") or []
                vid_dur = to_float(media_meta.get("video_duration_sec"), 0.0)
                vid_mdurs = media_meta.get("video_measured_durs") or {}
                if snap_p or rec_p or disp_tps or vid_dur > 0:
                    if snap_p:
                        tracked[sym]["snapshot_path"] = snap_p
                    if rec_p:
                        tracked[sym]["recipe_path"] = rec_p
                    if disp_tps:
                        tracked[sym]["display_tps"] = disp_tps
                    if vid_dur > 0:
                        tracked[sym]["video_duration_sec"] = round(vid_dur, 3)
                    if isinstance(vid_mdurs, dict) and vid_mdurs:
                        tracked[sym]["video_measured_durs"] = vid_mdurs
                    sync_episode_ledger(signal_episodes, sym, tracked[sym], sl_history)
                    save_state(state)
            # YouTube 포착 영상 전용 6시간 합본 FIFO 큐 등록 (민감 전략 수치 제외, 1종목 단편은 X·럼블·텔레그램 전용)
            try:
                import youtube_capture_batch
                youtube_capture_batch.enqueue_capture_item(
                    symbol=sym,
                    created_at_ts=now_ts,
                    video_payload_ref={
                        "episode_key": f"{sym}_{now_ts}",
                        "created_at": now_ts,
                        "is_long_term": bool(is_res_long),
                        "entry_price": tracked[sym].get("entry_price"),
                        "entry_low": tracked[sym].get("entry_low"),
                        "entry_high": tracked[sym].get("entry_high"),
                        "stop_price": tracked[sym].get("stop_price"),
                        "sl_pct": tracked[sym].get("sl_pct"),
                        "tps": tracked[sym].get("tps"),
                        "tp_pcts": tracked[sym].get("tp_pcts"),
                        "display_tps": tracked[sym].get("display_tps") or [],
                        "video_duration_sec": tracked[sym].get("video_duration_sec"),
                        "video_measured_durs": tracked[sym].get("video_measured_durs") or {},
                    },
                )
            except Exception as ytq_ex:
                print(f"[YT 포착 큐 등록 경고] {sym}: {cfg.sanitize_public_log(ytq_ex)}")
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
    err_info = f" · 예외{analyze_err_cnt}" if analyze_err_cnt > 0 else ""
    # 공개 Actions 로그 보안: 내부 점수컷·가중치·레짐 세부 수치 출력 차단
    print(
        f"[{now_str}] 스캔 완료 ({time.time() - start_t:.1f}초 | {lt_lbl} | "
        f"퍼널: 후보{len(candidates)}→분석{len(to_analyze)}→통과{len(results)}{err_info} | "
        f"보유 단기{active_short_cnt}·장기{active_long_cnt} | 전송 {sent_count}건)"
    )


def run_loop_mode(max_iterations=55, sleep_sec=285, max_budget_sec=13800):
    """3시간 50분(230분) 6교대 무겹침 릴레이 루프 (SIGTERM 안전 종료 + 종료 직전 최종 강제 동기화)"""
    loop_start = time.time()
    budget_min = max_budget_sec / 60.0
    consec_main_err = 0
    consec_sync_err = 0
    diag_alert_sent = False
    _STOP_EVENT.clear()

    def _handle_stop_sig(signum, _frame):
        print(f"[릴레이 종료 시그널 수신] signal={signum} -> 안전 상태 동기화 후 종료합니다.")
        _STOP_EVENT.set()

    for _sig_name in ("SIGTERM", "SIGINT"):
        _sig = getattr(signal, _sig_name, None)
        if _sig is not None:
            try:
                signal.signal(_sig, _handle_stop_sig)
            except Exception:
                pass

    try:
        for i in range(1, max_iterations + 1):
            if _STOP_EVENT.is_set():
                break
            elapsed = time.time() - loop_start
            if i > 1 and elapsed >= max_budget_sec:
                print(f"[릴레이 예산 도달] {elapsed / 60.0:.1f}분 / {budget_min:.0f}분 경과 — 대기 중인 다음 슬롯으로 바통 터치합니다.")
                break

            scan_lt = (i % 3 == 1)
            print(
                f"=== [회차 {i}/{max_iterations} | 경과 {elapsed / 60.0:.1f}분 / {budget_min:.0f}분] "
                f"5분 주기 스캔 시작 ({'단기+장기' if scan_lt else '단기전용'}) ==="
            )
            if i == 1 and not _git_sync_state():
                print(f"[상태 Git 동기화 경고] 회차 {i} 초기 동기화 실패")

            last_err_str = ""
            try:
                main(scan_long_term=scan_lt)
                consec_main_err = 0
            except Exception as e:
                consec_main_err += 1
                last_err_str = cfg.sanitize_public_log(str(e))
                print(f"[스캔 루프 예외 #{consec_main_err}] {last_err_str}")

            if _git_sync_state():
                consec_sync_err = 0
            else:
                consec_sync_err += 1
                print(f"[상태 Git 동기화 경고] 회차 {i} 스캔 후 상태 커밋/푸시 실패 (연속 {consec_sync_err}회)")

            if (consec_main_err >= 3 or consec_sync_err >= 3) and not diag_alert_sent:
                diag_alert_sent = True
                try:
                    send_telegram_reliable(
                        f"⚠️ [스캐너 루프 연속 오류 경보]\n"
                        f"• 회차 {i}: 스캔 예외 연속 {consec_main_err}회 / Git 상태 푸시 실패 연속 {consec_sync_err}회\n"
                        f"• 마지막 예외: {last_err_str[:200] if last_err_str else 'Git sync failed'}"
                    )
                except Exception:
                    pass

            if i < max_iterations and not _STOP_EVENT.is_set():
                rem_budget = max_budget_sec - (time.time() - loop_start)
                max_wait_allowed = rem_budget - 45.0
                if max_wait_allowed < 60.0:
                    print(f"[릴레이 정상 마무리] 잔여 시간 {rem_budget:.0f}초 — 대기 중인 다음 슬롯으로 바통 터치합니다.")
                    break
                _STOP_EVENT.wait(timeout=min(sleep_sec, max_wait_allowed))
    finally:
        # 60분 하트비트 절감 구간 / SIGTERM 종료 시점의 최종 상태 손실 방지용 강제 동기화
        _git_sync_state(force_short_sync=True)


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
