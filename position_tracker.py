import time

import config as cfg
from config import (
    SCORE_THRESHOLD,
    FIXED_SL_PCT,
    LONGTERM_SL_PCT,
    ROUNDTRIP_FEE_SLIPPAGE_PCT,
    REGIME_POLICY,
    SHORT_TP1_BUFFER_SL_PCT,
    SHORT_TP1_BE_PCT,
    SHORT_TP1_BE_MFE_TRIGGER,
    SHORT_TP3_PARTIAL_WEIGHT,
    SHORT_TP3_MEGA_MFE_PCT,
    SHORT_TP3_MEGA_TRAIL_DROP_PCT,
    LONG_HARD_SL_PCT,
    LONG_STAGE1A_MFE,
    LONG_STAGE1A_SL_PCT,
    LONG_STAGE1B_MFE,
    LONG_STAGE1B_BE_PCT,
    LONG_STAGE2_MFE,
    LONG_STAGE2_LOCK_PCT,
    LONG_TP3_PARTIAL_WEIGHT,
    to_float,
    round_price_sig,
)
from api import (
    fetch_verified_1m_klines,
    fetch_klines,
    fetch_klines_window,
)
from notifier import fmt_price

try:
    import postmortem
except Exception:
    postmortem = None

try:
    import orderflow_shield
except Exception:
    orderflow_shield = None

ELITE_SCORE_THRESHOLD = int(SCORE_THRESHOLD)
DEFAULT_FIXED_SL_PCT = int(FIXED_SL_PCT)
DEFAULT_LONGTERM_SL_PCT = int(LONGTERM_SL_PCT)
FEE_SLIPPAGE_PCT = float(ROUNDTRIP_FEE_SLIPPAGE_PCT)


def _build_pm_win_payload(symbol, t_item, now_ts, max_fav):
    return {
        "symbol": symbol,
        "track_type": t_item.get("track_type", "TRACK_A"),
        "score": int(t_item.get("score", ELITE_SCORE_THRESHOLD)),
        "created_at": int(t_item.get("created_at", now_ts)),
        "win_at": now_ts,
        "max_favorable_pct": max_fav,
        "vol_mult": to_float(t_item.get("vol_mult", 1.0)),
        "rsi6_15m": to_float(t_item.get("rsi6_15m", 50.0)),
        "oi_ratio": to_float(t_item.get("oi_ratio", 0.0)),
        "funding_pct": to_float(t_item.get("funding_pct", 0.0)),
        "change_24h": to_float(t_item.get("change_24h", 0.0)),
        "btc_1h_pct": to_float(t_item.get("btc_1h_pct", 0.0)),
    }


def _record_pm_win(symbol, t_item, now_ts, max_fav):
    if postmortem is not None and hasattr(postmortem, "record_win_postmortem"):
        try:
            postmortem.record_win_postmortem(_build_pm_win_payload(symbol, t_item, now_ts, max_fav))
        except Exception:
            pass


def _filter_valid_price_df(df_in, entry_ref_val):
    """[가격 교차검증] 거래소 간 액면 단위(1000X 등) 극단 불일치만 제거 (실제 -60% 폭락 SL 차단 방지)"""
    if df_in is None or df_in.empty or entry_ref_val <= 0:
        return df_in
    try:
        c_s = df_in["close"].astype(float)
        h_s = df_in["high"].astype(float)
        l_s = df_in["low"].astype(float)
        ratio_c = c_s / entry_ref_val
        ratio_l = l_s / entry_ref_val
        ratio_h = h_s / entry_ref_val
        mask = (
            (ratio_c >= 0.05) & (ratio_c <= 25.0)
            & (ratio_l >= 0.04) & (ratio_h <= 30.0)
        )
        return df_in[mask].copy()
    except Exception:
        return df_in


def _fetch_post_candles_no_gap(symbol, interval, created_ms, last_checked_ts, now_ms, fast_limit_sec, max_bars):
    """보유 시간이 150봉 창구를 넘어도 fetch_klines_window 페이지네이션으로 누락 없이 추적"""
    age_sec = max(0.0, (now_ms - created_ms) / 1000.0)
    since_last_sec = max(0.0, (now_ms / 1000.0) - last_checked_ts) if last_checked_ts > 0 else age_sec
    if age_sec <= fast_limit_sec:
        return fetch_klines(symbol, interval, limit=150)

    if last_checked_ts > 0 and since_last_sec <= fast_limit_sec:
        return fetch_klines(symbol, interval, limit=150)

    start_ms = created_ms if last_checked_ts <= 0 else max(created_ms, (last_checked_ts - 7200) * 1000)
    df_win = fetch_klines_window(symbol, interval=interval, start_ms=start_ms, end_ms=now_ms, max_bars=max_bars)
    if df_win is not None and not df_win.empty:
        return df_win
    return fetch_klines(symbol, interval, limit=150)


def build_en_copy_reply_markup(en_text, button_label="📋 영문 원터치 복사 (Copy EN)"):
    """텔레그램 네이티브 원터치 복사 버튼(copy_text · 256자 제한 준수) 생성."""
    clean = str(en_text or "").strip()
    if not clean:
        return None
    if len(clean) > 256:
        clean = clean[:253].rstrip() + "..."
    return {"inline_keyboard": [[{"text": button_label, "copy_text": {"text": clean}}]]}


def evaluate_single_tracked_1m(symbol, t_item, now_ts, tp_params, valid_syms=None, market_regime=None):
    """
    [3파동 4단계 방어선 + 레짐 연동 계단식 트레일링 + 장기 -23% 비상 하드스탑 + 48h 시간손절 배제]
    """
    if t_item.get("tp3_completed") or t_item.get("sl_alerted") or t_item.get("expired_closed") or t_item.get("closed_alerted"):
        return None
    entry_ref = to_float(t_item.get("entry_price"))
    if entry_ref <= 0:
        return None

    regime_dict = market_regime if isinstance(market_regime, dict) else {}
    macro_regime = str(regime_dict.get("macro_regime") or t_item.get("macro_regime") or "BTC_NEUTRAL_MACRO").upper()
    policy = regime_dict.get("policy") if isinstance(regime_dict.get("policy"), dict) else REGIME_POLICY.get(macro_regime, REGIME_POLICY["BTC_NEUTRAL_MACRO"])

    is_long = bool(t_item.get("is_long_term") or t_item.get("track_type") == "TRACK_D")
    sl_pct_use = int(round(to_float(t_item.get("sl_pct"), DEFAULT_LONGTERM_SL_PCT if is_long else DEFAULT_FIXED_SL_PCT)))
    horizon_tag = "[장기 포지션] " if is_long else ""
    horizon_en = "[Long-Term] " if is_long else ""
    base = symbol.replace("USDT", "")

    # 상장폐지·거래중단 심볼 자동 만료 마감 (일시적 목록 누락 오탐 방지 위해 3회 연속 미검출 시 확정 + 최종가 시가평가)
    if valid_syms and symbol not in valid_syms:
        miss_cnt = int(to_float(t_item.get("_delist_miss_cnt"), 0)) + 1
        t_item["_delist_miss_cnt"] = miss_cnt
        if miss_cnt < 3:
            t_item["last_checked_ts"] = now_ts
            return None
        last_known_p = to_float(t_item.get("last_price") or t_item.get("exit_price"), 0.0)
        if last_known_p <= 0:
            try:
                df_last = fetch_klines(symbol, "60", limit=5)
                if df_last is not None and not df_last.empty:
                    last_known_p = to_float(df_last["close"].iloc[-1], 0.0)
            except Exception:
                last_known_p = 0.0
        t_item["expired_closed"] = True
        t_item["closed_alerted"] = True
        t_item["expired_at"] = now_ts
        t_item["closed_at"] = now_ts
        t_item["last_checked_ts"] = now_ts
        if last_known_p > 0 and entry_ref > 0:
            t_item["exit_price"] = round_price_sig(last_known_p)
            t_item["realized_weighted_pct"] = round(((last_known_p - entry_ref) / entry_ref * 100.0) - FEE_SLIPPAGE_PCT, 2)
        delist_en = (
            f"ℹ️ {horizon_en}[Auto-Closed · Delisted] ${base} ({symbol})\n"
            f"• Unavailable on Bybit Futures for 3 consecutive scans. Tracking closed."
        )
        return {
            "messages": [
                f"ℹ️ {horizon_tag}[상장폐지·거래종료 자동 마감] ${base} ({symbol})\n"
                f"• 바이비트 선물 목록에서 3회 연속 미검출되어 추적을 만료 마감합니다."
            ],
            "message_markups": [build_en_copy_reply_markup(delist_en)],
            "sl_record": None,
            "video_payload": None,
            "pm_win_payload": None,
            "pm_sl_payload": None,
        }
    if valid_syms and t_item.get("_delist_miss_cnt"):
        t_item["_delist_miss_cnt"] = 0

    confirm_tf_ms = 3600000 if is_long else 900000
    confirm_tf_lbl = "1H" if is_long else "15m"

    stop_p = to_float(t_item.get("stop_price"))
    init_stop_p = to_float(t_item.get("initial_stop_price"), default=entry_ref * (1.0 - sl_pct_use / 100.0))
    created_at = int(t_item.get("created_at", now_ts))
    last_checked_ts = int(to_float(t_item.get("last_checked_ts"), 0))
    created_ms = created_at * 1000
    now_ms = now_ts * 1000
    prev_max_h = to_float(t_item.get("max_high_price"), default=entry_ref)
    prev_peak_ms = int(to_float(t_item.get("peak_ts_ms"), default=created_ms))
    use_simple_100 = bool(getattr(cfg, "USE_SIMPLE_TRAILING_100", True))
    # [PART E · 0단계] 캔들 fetch 갱신 직전 상태 백업 & sanitize 충돌 차단 (raw tp1_hit 단독 사용 금지!)
    prev_saved_max_h = max(to_float(t_item.get("max_high_price"), entry_ref), entry_ref)
    prev_saved_stop_p = to_float(t_item.get("stop_price"), init_stop_p)
    if prev_saved_stop_p <= 0.0:
        prev_saved_stop_p = init_stop_p
    prev_confirmed_high = to_float(t_item.get("trail_confirmed_high"), 0.0)
    prev_confirmed_stop = to_float(t_item.get("trail_confirmed_stop"), 0.0)
    prev_last_closed_ms = int(to_float(t_item.get("last_closed_bar_ts_ms"), 0))
    was_already_armed = bool(t_item.get("trailing_armed") or t_item.get("tp1_alerted"))
    long_em_sl_pct = float(getattr(cfg, "LONGTERM_EMERGENCY_SL_PCT", 23.0))
    hard_stop_long_p_100 = round_price_sig(entry_ref * (1.0 - long_em_sl_pct / 100.0))
    hard_stop_long_p = round(entry_ref * (1.0 - float(LONG_HARD_SL_PCT) / 100.0), 6)
    be_or_tp2_locked = bool(
        t_item.get("tp2_alerted")
        or t_item.get("tp3_alerted")
        or t_item.get("tp1_be_armed")
        or t_item.get("long_be_armed")
        or t_item.get("long_lock15_armed")
        or t_item.get("ratchet60_alerted")
        or t_item.get("ratchet100_alerted")
    )

    hist_min_low, hist_min_close = None, None
    hist_last_close, hist_last_ts_ms = 0.0, 0
    post_confirm = None

    if is_long:
        df_confirm = _fetch_post_candles_no_gap(
            symbol, "60", created_ms, last_checked_ts, now_ms,
            fast_limit_sec=5 * 86400, max_bars=750,
        )
        df_confirm = _filter_valid_price_df(df_confirm, entry_ref)
        if df_confirm is not None and not df_confirm.empty and "timestamp" in df_confirm.columns:
            post_1h = df_confirm[(df_confirm["timestamp"].astype("int64") + confirm_tf_ms) > created_ms]
            post_confirm = post_1h
            if not post_1h.empty:
                p_idx_h = post_1h["high"].idxmax()
                h_1h = to_float(post_1h.loc[p_idx_h, "high"], default=entry_ref)
                if 0.05 <= (h_1h / entry_ref) <= 25.0 and h_1h >= prev_max_h:
                    prev_max_h = h_1h
                    prev_peak_ms = int(to_float(post_1h.loc[p_idx_h, "timestamp"], default=created_ms))
                hist_min_low = to_float(post_1h["low"].min(), default=0.0)
                hist_min_close = to_float(post_1h["close"].min(), default=0.0)
                hist_last_close = to_float(post_1h["close"].iloc[-1], default=0.0)
                hist_last_ts_ms = int(to_float(post_1h["timestamp"].iloc[-1], default=0))
    else:
        df_15m = None
        if (now_ts - created_at) >= 180:
            df_15m = _fetch_post_candles_no_gap(
                symbol, "15", created_ms, last_checked_ts, now_ms,
                fast_limit_sec=30 * 3600, max_bars=500,
            )
            df_15m = _filter_valid_price_df(df_15m, entry_ref)
        if df_15m is not None and not df_15m.empty and "timestamp" in df_15m.columns:
            post_15m = df_15m[(df_15m["timestamp"].astype("int64") + confirm_tf_ms) > created_ms]
            post_confirm = post_15m
            if not post_15m.empty:
                p_idx = post_15m["high"].idxmax()
                h_15m = to_float(post_15m.loc[p_idx, "high"], default=entry_ref)
                if 0.05 <= (h_15m / entry_ref) <= 25.0 and h_15m >= prev_max_h:
                    prev_max_h = h_15m
                    prev_peak_ms = int(to_float(post_15m.loc[p_idx, "timestamp"], default=created_ms))
                hist_min_low = to_float(post_15m["low"].min(), default=0.0)
                hist_min_close = to_float(post_15m["close"].min(), default=0.0)
                hist_last_close = to_float(post_15m["close"].iloc[-1], default=0.0)
                hist_last_ts_ms = int(to_float(post_15m["timestamp"].iloc[-1], default=0))
        df_confirm = df_15m

    closed_post_tf = None
    if df_confirm is not None and not df_confirm.empty and "timestamp" in df_confirm.columns:
        close_ts_series = df_confirm["timestamp"].astype("int64") + confirm_tf_ms
        mask_closed = (close_ts_series >= (created_ms + 60000)) & (close_ts_series <= now_ms)
        closed_post_tf = df_confirm[mask_closed].copy()
        if not closed_post_tf.empty:
            closed_post_tf["close_ts_ms"] = close_ts_series[mask_closed].values

    # 장기(TRACK_D)는 1H 확정 봉 기준 판정이므로 안전권이면 불필요한 1m API 폴링 생략 (방어선·1-A 비상·100% 트레일링 활성 구간 근접 시 1m 실측 활성)
    tps_early = t_item.get("tps") or []
    tp1_p_early = to_float(tps_early[0]) if len(tps_early) > 0 and to_float(tps_early[0]) > 0 else entry_ref * (1.0 + tp_params["tp1_min_pct"] / 100.0)
    if use_simple_100 and is_long:
        near_long_emergency = bool(
            hist_min_low is not None
            and hist_min_low > 0
            and hist_min_low <= entry_ref * (1.0 - (long_em_sl_pct - 1.5) / 100.0)
        )
        near_def_emergency = bool(was_already_armed or prev_max_h >= tp1_p_early)
        skip_1m_poll = bool(
            hist_last_close > 0
            and hist_last_ts_ms > 0
            and (now_ms - hist_last_ts_ms) <= 3900000
            and (not near_long_emergency)
            and (not near_def_emergency)
        )
    else:
        near_long_emergency = (
            hist_min_low is not None
            and hist_min_low > 0
            and hist_min_low <= entry_ref * (1.0 - (float(LONG_HARD_SL_PCT) - 1.5) / 100.0)
        )
        near_def_emergency = False
        if is_long and (be_or_tp2_locked or t_item.get("long_stage1a_armed") or t_item.get("tp1_hit")):
            if stop_p >= entry_ref * 1.01:
                def_trig = stop_p * 1.02
            else:
                def_trig = entry_ref * 0.935
            near_def_emergency = bool(
                (hist_min_low is not None and hist_min_low > 0 and hist_min_low <= def_trig)
                or (hist_last_close > 0 and hist_last_close <= def_trig)
            )
        skip_1m_poll = bool(
            is_long
            and hist_last_close > 0
            and hist_last_ts_ms > 0
            and (now_ms - hist_last_ts_ms) <= 3900000
            and (be_or_tp2_locked or not near_long_emergency)
            and not near_def_emergency
        )
    if skip_1m_poll:
        df_1m = df_confirm.iloc[0:0].copy() if df_confirm is not None else None
        post_1m = df_1m
    else:
        df_1m = fetch_verified_1m_klines(symbol, entry_ref=entry_ref, limit=60)
        if df_1m.empty:
            time.sleep(0.4)
            df_1m = fetch_verified_1m_klines(symbol, entry_ref=entry_ref, limit=30)
        post_1m = df_1m[df_1m["timestamp"] >= created_ms].copy() if not df_1m.empty else df_1m

    has_live_price = False
    last_close, last_ts_ms = 0.0, 0
    min_1m_low, min_1m_close = None, None

    if post_1m is not None and not post_1m.empty:
        w_idx = post_1m["high"].idxmax()
        w_high = to_float(post_1m.loc[w_idx, "high"], default=entry_ref)
        w_ts = int(to_float(post_1m.loc[w_idx, "timestamp"], default=created_ms))
        max_high = max(w_high, prev_max_h, entry_ref)
        peak_ts_ms = w_ts if w_high >= prev_max_h else prev_peak_ms
        last_close = to_float(post_1m["close"].iloc[-1], default=0.0)
        last_ts_ms = int(to_float(post_1m["timestamp"].iloc[-1], default=0))
        min_1m_low = to_float(post_1m["low"].min(), default=0.0)
        min_1m_close = to_float(post_1m["close"].min(), default=0.0)
        if last_close > 0 and last_ts_ms > 0:
            has_live_price = True
    else:
        max_high, peak_ts_ms = max(prev_max_h, entry_ref), prev_peak_ms
        if hist_last_close > 0 and hist_last_ts_ms > 0:
            has_live_price = True
            last_close, last_ts_ms = hist_last_close, hist_last_ts_ms

    max_fav = round((max_high - entry_ref) / entry_ref * 100.0, 2)
    t_item["max_high_price"] = max_high
    t_item["peak_ts_ms"] = peak_ts_ms
    t_item["max_favorable_pct"] = max_fav
    hold_min = max(1, int((now_ts - created_at) // 60))
    t_item["hold_minutes"] = hold_min
    t_item["last_checked_ts"] = now_ts

    tps = t_item.get("tps") or []
    tp1_p = to_float(tps[0]) if len(tps) > 0 and to_float(tps[0]) > 0 else entry_ref * (1.0 + tp_params["tp1_min_pct"] / 100.0)
    tp2_p = to_float(tps[1]) if len(tps) > 1 and to_float(tps[1]) > 0 else entry_ref * (1.0 + tp_params["tp2_min_pct"] / 100.0)
    tp3_p = to_float(tps[2]) if len(tps) > 2 and to_float(tps[2]) > 0 else entry_ref * (1.0 + tp_params["tp3_min_pct"] / 100.0)

    g1 = round(max(4.5, (tp1_p - entry_ref) / entry_ref * 100.0), 1)
    g2 = round(max(8.5, (tp2_p - entry_ref) / entry_ref * 100.0), 1)
    g3 = round(max(13.5, (tp3_p - entry_ref) / entry_ref * 100.0), 1)
    msgs = []
    msg_markups = []

    def _push_alert(ko_text, en_text):
        msgs.append(ko_text)
        msg_markups.append(build_en_copy_reply_markup(en_text))

    has_closed_bar = closed_post_tf is not None and not closed_post_tf.empty
    last_closed_c = to_float(closed_post_tf["close"].iloc[-1], 0.0) if has_closed_bar else 0.0

    def _make_video_payload(close_type_str, exit_price_val, total_cum_val):
        return {
            "symbol": symbol,
            "base_coin": base,
            "track_type": t_item.get("track_type", "TRACK_A"),
            "is_long_term": is_long,
            "sub_strategy": str(t_item.get("sub_strategy") or ""),
            "score": int(to_float(t_item.get("score"), ELITE_SCORE_THRESHOLD)),
            "oi_m": to_float(t_item.get("oi_m"), 0.0),
            "oi_ratio": to_float(t_item.get("oi_ratio"), 0.0),
            "turnover_m": to_float(t_item.get("turnover_m"), 0.0),
            "funding_pct": to_float(t_item.get("funding_pct"), 0.0),
            "rsi6_15m": to_float(t_item.get("rsi6_15m"), 54.0),
            "vol_mult": to_float(t_item.get("vol_mult"), 2.4),
            "change_24h": to_float(t_item.get("change_24h"), 0.0),
            "btc_1h_pct": to_float(t_item.get("btc_1h_pct"), 0.0),
            "x_hook_ko": str(t_item.get("x_hook_ko") or ""),
            "x_hook_jp": str(t_item.get("x_hook_jp") or ""),
            "x_hook_en": str(t_item.get("x_hook_en") or ""),
            "reasons": t_item.get("reasons") or [],
            "close_type": close_type_str,
            "entry_price": entry_ref,
            "initial_stop_price": init_stop_p,
            "sl_pct": sl_pct_use,
            "tps": [tp1_p, tp2_p, tp3_p],
            "max_high_price": max_high,
            "max_favorable_pct": max_fav,
            "exit_price": exit_price_val,
            "realized_weighted_pct": total_cum_val,
            "created_at": created_at,
            "closed_at": now_ts,
            "hold_minutes": hold_min,
        }

    def _build_sl_result(trig_price, sl_basis_override="", active_stop_p=None, is_defense_gap=False, realized_override=None):
        actual_sl_pct = (
            float(realized_override)
            if realized_override is not None
            else round(((trig_price - entry_ref) / entry_ref * 100.0) - FEE_SLIPPAGE_PCT, 2)
        )
        t_item["sl_alerted"] = True
        t_item["closed_alerted"] = True
        t_item["trailing_closed"] = False
        t_item["be_closed"] = False
        t_item["sl_at"] = now_ts
        t_item["closed_at"] = now_ts
        t_item["exit_price"] = trig_price
        t_item["realized_weighted_pct"] = actual_sl_pct
        if is_defense_gap:
            t_item["defense_gap_sl"] = True
            t_item["close_type"] = "DEFENSE_GAP_SL"
        elif active_stop_p is not None and active_stop_p > 0 and abs(active_stop_p - init_stop_p) > 1e-9:
            t_item["close_type"] = "BUFFER_SL"
        else:
            t_item["close_type"] = "EMERGENCY_SL" if sl_is_emergency else "SL"

        ref_stop = active_stop_p if (active_stop_p is not None and active_stop_p > 0) else init_stop_p
        oi_r_val = to_float(t_item.get("oi_ratio"), 0.0)
        if oi_r_val <= 0 and to_float(t_item.get("turnover_m"), 0.0) > 0:
            oi_r_val = round(to_float(t_item.get("oi_m"), 0.0) / to_float(t_item.get("turnover_m"), 1.0) * 100.0, 1)
        sl_payload = {
            "symbol": symbol, "track_type": t_item.get("track_type", "TRACK_A"),
            "score": int(t_item.get("score", ELITE_SCORE_THRESHOLD)), "entry_price": entry_ref,
            "stop_price": ref_stop, "initial_stop_price": init_stop_p, "sl_trigger_price": trig_price,
            "sl_pct": sl_pct_use, "actual_sl_pct": actual_sl_pct,
            "created_at": created_at, "sl_at": now_ts, "closed_at": now_ts,
            "close_type": t_item["close_type"],
            "hold_minutes": hold_min, "max_high_price": max_high, "max_favorable_pct": max_fav,
            "vol_mult": to_float(t_item.get("vol_mult", 1.0)), "rsi6_15m": to_float(t_item.get("rsi6_15m", 50.0)),
            "oi_m": to_float(t_item.get("oi_m", 0.0)), "oi_ratio": oi_r_val,
            "funding_pct": to_float(t_item.get("funding_pct", 0.0)),
            "change_24h": to_float(t_item.get("change_24h", 0.0)),
            "btc_1h_pct": to_float(t_item.get("btc_1h_pct", 0.0)),
            "reasons": t_item.get("reasons", []),
        }
        sl_basis_txt = sl_basis_override or ("1H 종가 이탈" if is_long else "이탈 확인가")
        has_distinct_active = bool(active_stop_p is not None and active_stop_p > 0 and abs(active_stop_p - init_stop_p) > 1e-9)
        if is_defense_gap:
            _push_alert(
                (
                    f"⚠️ {horizon_tag}[방어선 갭 이탈 손실 마감] ${base} ({symbol})\n"
                    f"• {sl_basis_txt}: {fmt_price(trig_price)} USDT (방어선 {fmt_price(ref_stop)}, 초기SL {fmt_price(init_stop_p)}, 실정산 {actual_sl_pct:+.2f}%)\n"
                    f"• 진입 후 최고 상승폭: +{max_fav:.1f}% (보유 {hold_min}분)"
                ),
                (
                    f"⚠️ {horizon_en}[Defense Gap Stop-Loss] ${base} ({symbol})\n"
                    f"• Exit: {fmt_price(trig_price)} USDT (Stop {fmt_price(ref_stop)} | Init SL {fmt_price(init_stop_p)} | Net {actual_sl_pct:+.2f}%)\n"
                    f"• Peak: +{max_fav:.1f}% ({hold_min}m held)"
                ),
            )
        elif has_distinct_active:
            _push_alert(
                (
                    f"⚠️ {horizon_tag}[손절 기준가 이탈] ${base} ({symbol})\n"
                    f"• {sl_basis_txt}: {fmt_price(trig_price)} USDT (완충방어선 {fmt_price(active_stop_p)}, 초기SL {fmt_price(init_stop_p)}, 실정산 {actual_sl_pct:+.2f}%)\n"
                    f"• 진입 후 최고 상승폭: +{max_fav:.1f}% (보유 {hold_min}분)"
                ),
                (
                    f"⚠️ {horizon_en}[Stop-Loss Triggered] ${base} ({symbol})\n"
                    f"• Exit: {fmt_price(trig_price)} USDT (Buffer {fmt_price(active_stop_p)} | Init SL {fmt_price(init_stop_p)} | Net {actual_sl_pct:+.2f}%)\n"
                    f"• Peak: +{max_fav:.1f}% ({hold_min}m held)"
                ),
            )
        else:
            _push_alert(
                (
                    f"⚠️ {horizon_tag}[손절 기준가 이탈] ${base} ({symbol})\n"
                    f"• {sl_basis_txt}: {fmt_price(trig_price)} USDT (손절선 {fmt_price(init_stop_p)}, 실정산 {actual_sl_pct:+.2f}%)\n"
                    f"• 진입 후 최고 상승폭: +{max_fav:.1f}% (보유 {hold_min}분)"
                ),
                (
                    f"⚠️ {horizon_en}[Stop-Loss Triggered] ${base} ({symbol})\n"
                    f"• Exit: {fmt_price(trig_price)} USDT (SL {fmt_price(init_stop_p)} | Net {actual_sl_pct:+.2f}%)\n"
                    f"• Peak: +{max_fav:.1f}% ({hold_min}m held)"
                ),
            )
        # 테일 갭 SL도 postmortem DB에 정직하게 기록 (은폐 금지)
        return {
            "messages": msgs,
            "message_markups": msg_markups,
            "sl_record": (f"{symbol}_{created_at}", sl_payload),
            "video_payload": None,
            "pm_win_payload": None,
            "pm_sl_payload": sl_payload,
        }

    def _close_by_defense(
        breach_c,
        win_title,
        win_close_type,
        win_body_line=None,
        win_video_type=None,
        active_stop=None,
        breach_tf_lbl=confirm_tf_lbl,
        basis_override=None,
        realized_override=None,
        pm_win_extra=None,
        en_title=None,
        en_body_line=None,
    ):
        eff_stop = active_stop if (active_stop is not None and active_stop > 0) else stop_p
        tf_en = "1m live" if "1m" in str(breach_tf_lbl or "") else f"{breach_tf_lbl} close"
        exit_g = (
            float(realized_override)
            if realized_override is not None
            else round(((breach_c - entry_ref) / entry_ref * 100.0) - FEE_SLIPPAGE_PCT, 2)
        )
        if exit_g > 0.0:
            t_item["trailing_closed"] = True
            t_item["tp3_completed"] = True
            t_item["closed_alerted"] = True
            t_item["sl_alerted"] = False
            t_item["be_closed"] = False
            t_item["tp3_at"] = now_ts
            t_item["closed_at"] = now_ts
            t_item["close_type"] = win_close_type
            t_item["exit_price"] = breach_c
            t_item["realized_weighted_pct"] = exit_g
            body = win_body_line or (
                f"• 포착 후 최고 +{max_fav:.1f}% 도달 후 방어선({fmt_price(eff_stop)})을 {breach_tf_lbl} 기준({fmt_price(breach_c)})으로 이탈하여 마감합니다.\n"
                f"• 💰 [최종 수익률(결과값)]: {exit_g:+.2f}% 달성 (비용반영)"
            )
            e_title = en_title or f"🎯 {horizon_en}[Take-Profit Closed]"
            e_body = en_body_line or (
                f"• Peak +{max_fav:.1f}% -> Closed at {fmt_price(breach_c)} ({tf_en}, Stop {fmt_price(eff_stop)})\n"
                f"• 💰 Net Result: {exit_g:+.2f}% (incl. fees)"
            )
            _push_alert(
                f"{win_title} ${base} ({symbol})\n{body}",
                f"{e_title} ${base} ({symbol})\n{e_body}",
            )
            allow_vid = bool(getattr(cfg, "AUTO_SEND_SINGLE_PROFIT_VIDEO", False))
            vid = _make_video_payload(win_video_type or win_close_type, breach_c, exit_g) if (allow_vid and win_video_type) else None
            pm_win_final = pm_win_extra if pm_win_extra is not None else _build_pm_win_payload(symbol, t_item, now_ts, max_fav)
            return {
                "messages": msgs,
                "message_markups": msg_markups,
                "sl_record": None,
                "video_payload": vid,
                "pm_win_payload": pm_win_final,
                "pm_sl_payload": None,
            }
        if -0.5 <= exit_g <= 0.0:
            t_item["be_closed"] = True
            t_item["be_protected"] = True
            t_item["closed_alerted"] = True
            t_item["trailing_closed"] = False
            t_item["sl_alerted"] = False
            t_item["be_at"] = now_ts
            t_item["tp3_at"] = now_ts
            t_item["closed_at"] = now_ts
            t_item["close_type"] = "BE_PROTECTED"
            t_item["exit_price"] = breach_c
            t_item["realized_weighted_pct"] = exit_g
            _push_alert(
                (
                    f"⚖️ {horizon_tag}[본절 부근 보호 마감] ${base} ({symbol})\n"
                    f"• 포착 후 최고 +{max_fav:.1f}% 도달 후 방어선({fmt_price(eff_stop)})을 {breach_tf_lbl} 기준({fmt_price(breach_c)})으로 이탈하여 본절권 보호 마감합니다.\n"
                    f"• 💰 [최종 수익률(결과값)]: {exit_g:+.2f}% (본절 보호 · 손절 미집계)"
                ),
                (
                    f"⚖️ {horizon_en}[Breakeven Protection Closed] ${base} ({symbol})\n"
                    f"• Peak +{max_fav:.1f}% -> Closed at {fmt_price(breach_c)} ({tf_en}, Stop {fmt_price(eff_stop)})\n"
                    f"• 💰 Net: {exit_g:+.2f}% (Breakeven Protected)"
                ),
            )
            return {
                "messages": msgs,
                "message_markups": msg_markups,
                "sl_record": None,
                "video_payload": None,
                "pm_win_payload": pm_win_extra,
                "pm_sl_payload": None,
            }
        gap_basis = basis_override or f"{breach_tf_lbl} 방어선 갭 이탈"
        return _build_sl_result(
            breach_c,
            sl_basis_override=gap_basis,
            active_stop_p=eff_stop,
            is_defense_gap=True,
            realized_override=exit_g if realized_override is not None else None,
        )

    def _check_defense_live_emergency(active_stop=None):
        if not (has_live_price and last_close > 0 and not t_item.get("closed_alerted")):
            return None
        eff_stop = active_stop if (active_stop is not None and active_stop > 0) else stop_p
        if is_long:
            if eff_stop >= entry_ref * 1.15:
                floor_p = eff_stop * 0.94
                if last_close <= floor_p:
                    return last_close, f"장기 고수익 방어선 6% 갭하락 비상 하드스탑({fmt_price(floor_p)})"
            elif eff_stop >= entry_ref * 1.01:
                floor_p = entry_ref * 0.995
                if last_close <= floor_p:
                    return last_close, f"장기 본절 갭하락 비상 하드스탑({fmt_price(floor_p)})"
        else:
            if eff_stop > entry_ref:
                floor_p = eff_stop * 0.975
                if last_close <= floor_p:
                    return last_close, f"단기 방어선 2.5% 갭하락 비상 하드스탑({fmt_price(floor_p)})"
        return None

    # =========================================================================
    # [PART E · USE_SIMPLE_TRAILING_100 == True]: 100% 전량 트레일링 스탑 메인 엔진
    # (확정봉 워터마크 Zero-Lookahead + 비겹침 OHLC 경로 + SL vs TP1 선후 + 레거시 무사고 마이그레이션)
    # =========================================================================
    if use_simple_100:
        callback_pct = float(
            getattr(cfg, "LONG_TRAILING_CALLBACK_PCT", 15.0)
            if is_long
            else getattr(cfg, "SHORT_TRAILING_CALLBACK_PCT", 10.0)
        )
        trail_mult = 1.0 - (callback_pct / 100.0)
        t_item["trailing_mode"] = "SIMPLE_100"
        t_item["trailing_callback_pct"] = callback_pct

        # 2. 비겹침(Non-Overlapping) 캔들 타임라인 & SL vs TP1 정밀 선후 판정
        p1m_min_ts = (
            int(to_float(post_1m["timestamp"].min(), now_ms + 1))
            if (post_1m is not None and not post_1m.empty)
            else (now_ms + 1)
        )
        prior_confirm = None
        if post_confirm is not None and not post_confirm.empty and "timestamp" in post_confirm.columns:
            pc_ts = post_confirm["timestamp"].astype("int64")
            prior_confirm = post_confirm[(pc_ts + confirm_tf_ms) <= p1m_min_ts].copy()

        tp1_first_ts_ms = 0
        if (not was_already_armed) and max_high >= tp1_p:
            if prior_confirm is not None and not prior_confirm.empty:
                pc_tp1 = prior_confirm[prior_confirm["high"].astype(float) >= tp1_p]
                if not pc_tp1.empty:
                    tp1_first_ts_ms = int(to_float(pc_tp1["timestamp"].iloc[0], now_ms))
            if tp1_first_ts_ms <= 0 and post_1m is not None and not post_1m.empty:
                p1m_tp1 = post_1m[post_1m["high"].astype(float) >= tp1_p]
                if not p1m_tp1.empty:
                    tp1_first_ts_ms = int(to_float(p1m_tp1["timestamp"].iloc[0], now_ms))
            if tp1_first_ts_ms <= 0 and post_confirm is not None and not post_confirm.empty:
                all_pc_tp1 = post_confirm[post_confirm["high"].astype(float) >= tp1_p]
                if not all_pc_tp1.empty:
                    tp1_first_ts_ms = int(to_float(all_pc_tp1["timestamp"].iloc[0], now_ms))
            if tp1_first_ts_ms <= 0:
                tp1_first_ts_ms = now_ms

        sl_triggered = False
        sl_trig_price = 0.0
        sl_first_ts_ms = 0
        sl_is_emergency = False
        same_bar_bearish_or_gap_sl = False

        if not was_already_armed:
            sl_cands = []  # (ts_ms, trig_price, is_emergency, bar_o, bar_h, bar_l, bar_c, sl_lvl)
            if is_long:
                if has_closed_bar:
                    sl_1h_bars = closed_post_tf[closed_post_tf["close"].astype(float) <= init_stop_p]
                    if not sl_1h_bars.empty:
                        row0 = sl_1h_bars.iloc[0]
                        sl_cands.append((
                            int(to_float(row0["timestamp"], now_ms)),
                            to_float(row0["close"], last_closed_c),
                            False,
                            to_float(row0["open"], 0.0),
                            to_float(row0["high"], 0.0),
                            to_float(row0["low"], 0.0),
                            to_float(row0["close"], 0.0),
                            init_stop_p,
                        ))
                if post_1m is not None and not post_1m.empty:
                    em_1m = post_1m[post_1m["low"].astype(float) <= hard_stop_long_p_100]
                    if not em_1m.empty:
                        row0 = em_1m.iloc[0]
                        em_o = to_float(row0["open"], hard_stop_long_p_100)
                        em_c = to_float(row0["close"], hard_stop_long_p_100)
                        trig_em = em_o if (0 < em_o <= hard_stop_long_p_100) else (min(em_c, hard_stop_long_p_100) if em_c > 0 else hard_stop_long_p_100)
                        sl_cands.append((
                            int(to_float(row0["timestamp"], now_ms)),
                            max(trig_em, entry_ref * 0.40),
                            True,
                            em_o,
                            to_float(row0["high"], 0.0),
                            to_float(row0["low"], 0.0),
                            em_c,
                            hard_stop_long_p_100,
                        ))
                if post_confirm is not None and not post_confirm.empty:
                    em_1h = post_confirm[post_confirm["low"].astype(float) <= hard_stop_long_p_100]
                    if not em_1h.empty:
                        row0 = em_1h.iloc[0]
                        em_o_h = to_float(row0["open"], hard_stop_long_p_100)
                        em_c_h = to_float(row0["close"], hard_stop_long_p_100)
                        trig_em_h = min(em_c_h, hard_stop_long_p_100) if (0 < em_c_h <= hard_stop_long_p_100) else hard_stop_long_p_100
                        sl_cands.append((
                            int(to_float(row0["timestamp"], now_ms)),
                            max(trig_em_h, entry_ref * 0.40),
                            True,
                            em_o_h,
                            to_float(row0["high"], 0.0),
                            to_float(row0["low"], 0.0),
                            em_c_h,
                            hard_stop_long_p_100,
                        ))
                if has_live_price and last_close > 0.0 and last_close <= hard_stop_long_p_100:
                    sl_cands.append((
                        last_ts_ms if last_ts_ms > 0 else now_ms,
                        max(last_close, entry_ref * 0.40),
                        True,
                        last_close,
                        last_close,
                        last_close,
                        last_close,
                        hard_stop_long_p_100,
                    ))
            else:
                if prior_confirm is not None and not prior_confirm.empty:
                    pc_closed = prior_confirm[(prior_confirm["timestamp"].astype("int64") + confirm_tf_ms) <= now_ms]
                    sl_pc = pc_closed[
                        (pc_closed["low"].astype(float) <= init_stop_p)
                        & (pc_closed["close"].astype(float) <= init_stop_p)
                    ]
                    if not sl_pc.empty:
                        row0 = sl_pc.iloc[0]
                        sl_cands.append((
                            int(to_float(row0["timestamp"], now_ms)),
                            to_float(row0["close"], last_closed_c),
                            False,
                            to_float(row0["open"], 0.0),
                            to_float(row0["high"], 0.0),
                            to_float(row0["low"], 0.0),
                            to_float(row0["close"], 0.0),
                            init_stop_p,
                        ))
                if post_1m is not None and not post_1m.empty:
                    sl_1m = post_1m[post_1m["low"].astype(float) <= init_stop_p]
                    if not sl_1m.empty:
                        row0 = sl_1m.iloc[0]
                        b_o = to_float(row0["open"], init_stop_p)
                        b_c = to_float(row0["close"], init_stop_p)
                        trig_1m = b_o if (0 < b_o <= init_stop_p) else (b_c if (0 < b_c <= init_stop_p) else init_stop_p)
                        sl_cands.append((
                            int(to_float(row0["timestamp"], now_ms)),
                            trig_1m,
                            False,
                            b_o,
                            to_float(row0["high"], 0.0),
                            to_float(row0["low"], 0.0),
                            b_c,
                            init_stop_p,
                        ))
                elif has_closed_bar:
                    sl_15m_fb = closed_post_tf[
                        (closed_post_tf["low"].astype(float) <= init_stop_p)
                        & (closed_post_tf["close"].astype(float) <= init_stop_p)
                    ]
                    if not sl_15m_fb.empty:
                        row0 = sl_15m_fb.iloc[0]
                        sl_cands.append((
                            int(to_float(row0["timestamp"], now_ms)),
                            to_float(row0["close"], last_closed_c),
                            False,
                            to_float(row0["open"], 0.0),
                            to_float(row0["high"], 0.0),
                            to_float(row0["low"], 0.0),
                            to_float(row0["close"], 0.0),
                            init_stop_p,
                        ))
                if (not sl_cands) and has_live_price and last_close > 0.0 and last_close <= init_stop_p:
                    sl_cands.append((
                        last_ts_ms if last_ts_ms > 0 else now_ms,
                        last_close,
                        False,
                        last_close,
                        last_close,
                        last_close,
                        last_close,
                        init_stop_p,
                    ))

            if sl_cands:
                sl_cands.sort(key=lambda x: x[0])
                sl_first_ts_ms, sl_trig_price, sl_is_emergency, sb_o, sb_h, sb_l, sb_c, sb_lvl = sl_cands[0]
                if sl_trig_price > 0.0:
                    sl_triggered = True
                    same_bar_bearish_or_gap_sl = bool(
                        (sb_o > 0.0 and sb_o <= sb_lvl)
                        or (sb_c < sb_o)
                        or (sb_l <= sb_lvl and sb_c <= sb_lvl)
                    )

        if (not was_already_armed) and sl_triggered and sl_trig_price > 0.0:
            if (
                (tp1_first_ts_ms <= 0)
                or (sl_first_ts_ms < tp1_first_ts_ms)
                or (sl_first_ts_ms == tp1_first_ts_ms and same_bar_bearish_or_gap_sl)
            ):
                em_lbl = f"비상 하드스탑(-{int(round(long_em_sl_pct))}%) 즉시 손절" if sl_is_emergency else ""
                return _build_sl_result(sl_trig_price, sl_basis_override=em_lbl)

        # 3. TP1 도달 & 100% 전량 트레일링 스탑 가동 (및 레거시 무사고 마이그레이션)
        just_migrated = False
        if max_high >= tp1_p or was_already_armed:
            if not t_item.get("tp1_alerted"):
                armed_ts_ms = tp1_first_ts_ms if tp1_first_ts_ms > 0 else now_ms
                t_item["tp1_hit"] = True
                t_item["tp1_alerted"] = True
                t_item["trailing_armed"] = True
                t_item["trailing_armed_ts_ms"] = armed_ts_ms
                prev_confirmed_high = tp1_p
                prev_confirmed_stop = max(init_stop_p, prev_saved_stop_p, tp1_p * trail_mult)
                prev_last_closed_ms = armed_ts_ms - 1
                _push_alert(
                    (
                        f"✅ {horizon_tag}[1차 저항(TP1) 도달 · 100% 트레일링 가동!] ${base} ({symbol})\n"
                        f"• 포착가 {fmt_price(entry_ref)} -> 현재 최고 {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                        f"• 🛡️ 100% 전량 홀딩 · 고점 대비 -{callback_pct:g}% 트레일링 스탑 자동 가동"
                    ),
                    (
                        f"✅ {horizon_en}[TP1 Reached · 100% Trailing Active!] ${base} ({symbol})\n"
                        f"• Entry {fmt_price(entry_ref)} -> Peak {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                        f"• 🛡️ Holding 100% with -{callback_pct:g}% trailing stop"
                    ),
                )
            elif was_already_armed and not t_item.get("trailing_armed_ts_ms"):
                t_item["trailing_armed"] = True
                t_item["trailing_armed_ts_ms"] = now_ms
                t_item["last_closed_bar_ts_ms"] = ((now_ms // 60000) - 1) * 60000
                stop_p = max(prev_saved_stop_p, max_high * trail_mult)
                t_item["stop_price"] = stop_p
                t_item["trail_confirmed_high"] = max_high
                t_item["trail_confirmed_stop"] = stop_p
                just_migrated = True

        # 4. 확정봉 워터마크 기반 Zero-Lookahead + 비겹침 OHLC 경로 시뮬레이션
        if t_item.get("trailing_armed") and (not just_migrated) and (not t_item.get("closed_alerted")):
            armed_ts_ms = int(to_float(t_item.get("trailing_armed_ts_ms"), now_ms))
            watermark_ms = prev_last_closed_ms if prev_last_closed_ms > 0 else (armed_ts_ms - 1)

            sim_closed_map = {}
            cut_confirm_end = min(p1m_min_ts, now_ms)
            if post_confirm is not None and not post_confirm.empty and "timestamp" in post_confirm.columns:
                pc_ts = post_confirm["timestamp"].astype("int64")
                pc_sub = post_confirm[(pc_ts > watermark_ms) & ((pc_ts + confirm_tf_ms) <= cut_confirm_end)]
                for _, rw in pc_sub.iterrows():
                    b_ts = int(to_float(rw["timestamp"], 0.0))
                    if b_ts > 0:
                        sim_closed_map[b_ts] = (
                            b_ts,
                            to_float(rw["open"], 0.0),
                            to_float(rw["high"], 0.0),
                            to_float(rw["low"], 0.0),
                            to_float(rw["close"], 0.0),
                        )

            live_bar = None
            if post_1m is not None and not post_1m.empty and "timestamp" in post_1m.columns:
                p1_ts = post_1m["timestamp"].astype("int64")
                p1_closed = post_1m[(p1_ts > watermark_ms) & ((p1_ts + 60000) <= now_ms)]
                for _, rw in p1_closed.iterrows():
                    b_ts = int(to_float(rw["timestamp"], 0.0))
                    if b_ts > 0:
                        sim_closed_map[b_ts] = (
                            b_ts,
                            to_float(rw["open"], 0.0),
                            to_float(rw["high"], 0.0),
                            to_float(rw["low"], 0.0),
                            to_float(rw["close"], 0.0),
                        )
                p1_live = post_1m[((p1_ts + 60000) > now_ms) & (p1_ts >= armed_ts_ms)]
                if not p1_live.empty:
                    live_bar = p1_live.iloc[-1]

            sim_closed_bars = [sim_closed_map[k] for k in sorted(sim_closed_map.keys())]

            # 반드시 확정봉 워터마크 기준만 초기 투입 (미래 라이브 고점 선투입 금지!)
            sim_max_h = max(prev_confirmed_high, tp1_p) if prev_confirmed_high > 0.0 else max(prev_saved_max_h, tp1_p)
            sim_stop = max(
                init_stop_p,
                prev_confirmed_stop if prev_confirmed_stop > 0.0 else prev_saved_stop_p,
                sim_max_h * trail_mult,
            )
            fill_p = 0.0
            new_last_closed_ms = watermark_ms

            # (1) 마감봉 순차 시뮬레이션 (각 봉 딱 1번만 평가)
            for b_ts, b_o, b_h, b_l, b_c in sim_closed_bars:
                if b_ts == armed_ts_ms:
                    if b_h > sim_max_h:
                        sim_max_h = b_h
                        sim_stop = max(sim_stop, sim_max_h * trail_mult)
                    if b_c > 0.0 and b_c <= sim_stop:
                        fill_p = min(b_c, sim_stop)
                        new_last_closed_ms = max(new_last_closed_ms, b_ts)
                        break
                else:
                    if b_o > 0.0 and b_o <= sim_stop:
                        fill_p = b_o
                        new_last_closed_ms = max(new_last_closed_ms, b_ts)
                        break
                    if b_c >= b_o:  # 양봉 경로: O -> L -> H -> C
                        if b_l > 0.0 and b_l <= sim_stop:
                            fill_p = sim_stop
                            new_last_closed_ms = max(new_last_closed_ms, b_ts)
                            break
                        if b_h > sim_max_h:
                            sim_max_h = b_h
                            sim_stop = max(sim_stop, sim_max_h * trail_mult)
                        if b_c > 0.0 and b_c <= sim_stop:
                            fill_p = min(b_c, sim_stop)
                            new_last_closed_ms = max(new_last_closed_ms, b_ts)
                            break
                    else:  # 음봉 경로: O -> H -> L -> C
                        if b_h > sim_max_h:
                            sim_max_h = b_h
                            sim_stop = max(sim_stop, sim_max_h * trail_mult)
                        if b_l > 0.0 and b_l <= sim_stop:
                            fill_p = sim_stop
                            new_last_closed_ms = max(new_last_closed_ms, b_ts)
                            break
                new_last_closed_ms = max(new_last_closed_ms, b_ts)

            # (2) 마감봉 미체결 시 현재 진행 중인 라이브 봉 / last_close 실시간 체크
            if fill_p <= 0.0:
                live_h = to_float(live_bar["high"], 0.0) if live_bar is not None else 0.0
                live_c = to_float(live_bar["close"], last_close) if live_bar is not None else last_close
                live_max_h = max(sim_max_h, live_h)
                live_stop = max(sim_stop, live_max_h * trail_mult)
                if has_live_price and live_c > 0.0 and live_c <= live_stop:
                    fill_p = min(live_c, live_stop)
                    sim_max_h = live_max_h
                    sim_stop = live_stop

            # (3) 체결 결과 처리
            if fill_p > 0.0:
                t_item["max_high_price"] = max(prev_saved_max_h, sim_max_h)
                t_item["max_favorable_pct"] = round((t_item["max_high_price"] - entry_ref) / entry_ref * 100.0, 2)
                t_item["stop_price"] = sim_stop
                t_item["trail_confirmed_high"] = sim_max_h
                t_item["trail_confirmed_stop"] = sim_stop
                t_item["last_closed_bar_ts_ms"] = new_last_closed_ms
                if t_item["max_high_price"] >= tp2_p:
                    t_item["tp2_hit"] = True
                if t_item["max_high_price"] >= tp3_p:
                    t_item["tp3_hit"] = True

                # 5. 최종 트레일링 체결 시 3갈래 실정산 분류 & postmortem 승리 누락 수정
                exit_g = round(((fill_p - entry_ref) / entry_ref * 100.0) - FEE_SLIPPAGE_PCT, 2)
                if exit_g > 0.0:
                    t_item["trailing_closed"] = True
                    t_item["tp3_completed"] = True
                    t_item["closed_alerted"] = True
                    t_item["sl_alerted"] = False
                    t_item["be_closed"] = False
                    t_item["tp3_at"] = now_ts
                    t_item["closed_at"] = now_ts
                    t_item["exit_price"] = fill_p
                    t_item["realized_weighted_pct"] = exit_g
                    t_item["close_type"] = "TRAILING_100_PROFIT"
                    pm_win_out = _build_pm_win_payload(symbol, t_item, now_ts, t_item["max_favorable_pct"])
                    _push_alert(
                        (
                            f"🎯 {horizon_tag}[100% 트레일링 스탑(-{callback_pct:g}%) 수익 마감] ${base} ({symbol})\n"
                            f"• 포착 {fmt_price(entry_ref)} -> 최고 {fmt_price(t_item['max_high_price'])} (+{t_item['max_favorable_pct']:.1f}%) -> 체결 {fmt_price(fill_p)}\n"
                            f"• 💰 [최종 확정 수익률]: {exit_g:+.2f}% (100% 전량 · 비용반영 · 보유 {hold_min}분)"
                        ),
                        (
                            f"🎯 {horizon_en}[100% Trailing Stop (-{callback_pct:g}%) Profit Closed] ${base} ({symbol})\n"
                            f"• Entry {fmt_price(entry_ref)} -> Peak {fmt_price(t_item['max_high_price'])} (+{t_item['max_favorable_pct']:.1f}%) -> Fill {fmt_price(fill_p)}\n"
                            f"• 💰 Net: {exit_g:+.2f}% (100% full · {hold_min}m held)"
                        ),
                    )
                    allow_vid = bool(getattr(cfg, "AUTO_SEND_SINGLE_PROFIT_VIDEO", False))
                    vid = _make_video_payload("TRAILING_100_PROFIT", fill_p, exit_g) if allow_vid else None
                    return {
                        "messages": msgs,
                        "message_markups": msg_markups,
                        "sl_record": None,
                        "video_payload": vid,
                        "pm_win_payload": pm_win_out,
                        "pm_sl_payload": None,
                    }
                if -0.5 <= exit_g <= 0.0:
                    t_item["be_closed"] = True
                    t_item["be_protected"] = True
                    t_item["closed_alerted"] = True
                    t_item["trailing_closed"] = False
                    t_item["sl_alerted"] = False
                    t_item["be_at"] = now_ts
                    t_item["tp3_at"] = now_ts
                    t_item["closed_at"] = now_ts
                    t_item["exit_price"] = fill_p
                    t_item["realized_weighted_pct"] = exit_g
                    t_item["close_type"] = "TRAILING_100_BE"
                    _push_alert(
                        (
                            f"⚖️ {horizon_tag}[100% 트레일링 본절 부근 마감] ${base} ({symbol})\n"
                            f"• 최고 +{t_item['max_favorable_pct']:.1f}% -> 체결 {fmt_price(fill_p)} (실정산 {exit_g:+.2f}% · 무손실 방어)"
                        ),
                        (
                            f"⚖️ {horizon_en}[100% Trailing Breakeven Closed] ${base} ({symbol})\n"
                            f"• Peak +{t_item['max_favorable_pct']:.1f}% -> Fill {fmt_price(fill_p)} (Net {exit_g:+.2f}% · Breakeven)"
                        ),
                    )
                    return {
                        "messages": msgs,
                        "message_markups": msg_markups,
                        "sl_record": None,
                        "video_payload": None,
                        "pm_win_payload": None,
                        "pm_sl_payload": None,
                    }
                # Case C (exit_g < -0.5): TP1 직후 반락 손실 축소 마감
                t_item["sl_alerted"] = True
                t_item["closed_alerted"] = True
                t_item["trailing_closed"] = False
                t_item["be_closed"] = False
                t_item["trailing_reduced_sl"] = True
                t_item["sl_at"] = now_ts
                t_item["closed_at"] = now_ts
                t_item["exit_price"] = fill_p
                t_item["realized_weighted_pct"] = exit_g
                t_item["close_type"] = "TRAILING_100_REDUCED_SL"
                oi_r_val = to_float(t_item.get("oi_ratio"), 0.0)
                if oi_r_val <= 0 and to_float(t_item.get("turnover_m"), 0.0) > 0:
                    oi_r_val = round(to_float(t_item.get("oi_m"), 0.0) / to_float(t_item.get("turnover_m"), 1.0) * 100.0, 1)
                sl_payload_100 = {
                    "symbol": symbol, "track_type": t_item.get("track_type", "TRACK_A"),
                    "score": int(t_item.get("score", ELITE_SCORE_THRESHOLD)), "entry_price": entry_ref,
                    "stop_price": sim_stop, "initial_stop_price": init_stop_p, "sl_trigger_price": fill_p,
                    "sl_pct": sl_pct_use, "actual_sl_pct": exit_g,
                    "created_at": created_at, "sl_at": now_ts, "closed_at": now_ts,
                    "close_type": "TRAILING_100_REDUCED_SL",
                    "hold_minutes": hold_min, "max_high_price": t_item["max_high_price"],
                    "max_favorable_pct": t_item["max_favorable_pct"],
                    "vol_mult": to_float(t_item.get("vol_mult", 1.0)), "rsi6_15m": to_float(t_item.get("rsi6_15m", 50.0)),
                    "oi_m": to_float(t_item.get("oi_m", 0.0)), "oi_ratio": oi_r_val,
                    "funding_pct": to_float(t_item.get("funding_pct", 0.0)),
                    "change_24h": to_float(t_item.get("change_24h", 0.0)),
                    "btc_1h_pct": to_float(t_item.get("btc_1h_pct", 0.0)),
                    "reasons": t_item.get("reasons", []),
                }
                _push_alert(
                    (
                        f"🛡️ {horizon_tag}[TP1 발동 100% 트레일링 방어 마감 (손실 축소)] ${base} ({symbol})\n"
                        f"• 최고 +{t_item['max_favorable_pct']:.1f}% 도달 후 -{callback_pct:g}% 트레일링({fmt_price(fill_p)}) 체결 (초기SL -{sl_pct_use}% 대비 손실 축소 · 실정산 {exit_g:+.2f}%)"
                    ),
                    (
                        f"🛡️ {horizon_en}[100% Trailing Reduced-Loss Exit] ${base} ({symbol})\n"
                        f"• Peak +{t_item['max_favorable_pct']:.1f}% -> -{callback_pct:g}% trail fill {fmt_price(fill_p)} (Net {exit_g:+.2f}% vs init SL -{sl_pct_use}%)"
                    ),
                )
                return {
                    "messages": msgs,
                    "message_markups": msg_markups,
                    "sl_record": (f"{symbol}_{created_at}", sl_payload_100),
                    "video_payload": None,
                    "pm_win_payload": None,
                    "pm_sl_payload": sl_payload_100,
                }
            else:
                # 미체결 · 정상 홀딩 유지: 워터마크에는 마감봉 기준만, 표시용 stop_price는 라이브 포함 최신치!
                t_item["trail_confirmed_high"] = sim_max_h
                t_item["trail_confirmed_stop"] = sim_stop
                t_item["last_closed_bar_ts_ms"] = new_last_closed_ms
                disp_stop = max(sim_stop, max_high * trail_mult, prev_saved_stop_p)
                t_item["stop_price"] = disp_stop
                if max_high >= tp2_p and not t_item.get("tp2_alerted"):
                    t_item["tp2_hit"] = True
                    t_item["tp2_alerted"] = True
                    _push_alert(
                        (
                            f"🔥 {horizon_tag}[2차 저항(TP2) 돌파 · 100% 대시세 추격 중] ${base} ({symbol})\n"
                            f"• 최고 {fmt_price(max_high)} (+{max_fav:.1f}%) | 현재 -{callback_pct:g}% 트레일링 방어선 {fmt_price(disp_stop)}"
                        ),
                        (
                            f"🔥 {horizon_en}[TP2 Reached · 100% Trailing Active] ${base} ({symbol})\n"
                            f"• Peak {fmt_price(max_high)} (+{max_fav:.1f}%) | -{callback_pct:g}% stop {fmt_price(disp_stop)}"
                        ),
                    )
                if max_high >= tp3_p and not t_item.get("tp3_alerted"):
                    t_item["tp3_hit"] = True
                    t_item["tp3_alerted"] = True
                    _push_alert(
                        (
                            f"🚀 {horizon_tag}[3차 저항(TP3) 돌파 · 100% 대시세 추격 중!] ${base} ({symbol})\n"
                            f"• 최고 {fmt_price(max_high)} (+{max_fav:.1f}%) | 현재 -{callback_pct:g}% 트레일링 방어선 {fmt_price(disp_stop)}"
                        ),
                        (
                            f"🚀 {horizon_en}[TP3 Reached · 100% Trailing Active!] ${base} ({symbol})\n"
                            f"• Peak {fmt_price(max_high)} (+{max_fav:.1f}%) | -{callback_pct:g}% stop {fmt_price(disp_stop)}"
                        ),
                    )

        # 6. 보유 고수익권 오더플로우 숏 공격 참고 경보 (ALERT_ONLY 모드 — 트레일링 방어선 무간섭!)
        if (
            bool(getattr(cfg, "ENABLE_ORDERFLOW_PROFIT_SHIELD", True))
            and orderflow_shield is not None
            and (not t_item.get("closed_alerted"))
            and (not t_item.get("of_warn_alerted"))
        ):
            high_p_thr = float(
                getattr(cfg, "ORDERFLOW_HIGH_PROFIT_LONG_PCT", 50.0)
                if is_long
                else getattr(cfg, "ORDERFLOW_HIGH_PROFIT_SHORT_PCT", 25.0)
            )
            if max_fav >= high_p_thr:
                try:
                    of_exit_res = orderflow_shield.evaluate_orderflow_shield(
                        symbol,
                        funding_8h_pct=to_float(t_item.get("funding_8h_pct"), to_float(t_item.get("funding_pct"), 0.0)),
                        macro_regime=macro_regime,
                    )
                except Exception:
                    of_exit_res = {}
                if isinstance(of_exit_res, dict) and of_exit_res.get("alert_short_attack"):
                    shield_mode = str(getattr(cfg, "ORDERFLOW_PROFIT_SHIELD_MODE", "ALERT_ONLY") or "ALERT_ONLY").upper()
                    manual_cb = "6%" if is_long else "4%"
                    if shield_mode == "ALERT_ONLY":
                        t_item["of_warn_alerted"] = True
                        _push_alert(
                            (
                                f"⚠️ {horizon_tag}[고수익권 숏 공격 감지 참고] ${base} ({symbol})\n"
                                f"• 최고 +{max_fav:.1f}% 구간에서 세력 신규 숏 압력 포착({of_exit_res.get('reason', '')})\n"
                                f"• 현재 100% 트레일링 방어선({fmt_price(t_item.get('stop_price'))}) 유지 중 · 차트 고점 징후(긴 윗꼬리) 확인 시 Bybit 수동 콜백 {manual_cb} 축소를 검토하세요."
                            ),
                            (
                                f"⚠️ {horizon_en}[High-Profit Short Attack Alert] ${base} ({symbol})\n"
                                f"• Peak +{max_fav:.1f}%: short attack detected | 100% stop ({fmt_price(t_item.get('stop_price'))}) kept\n"
                                f"• Consider manual Bybit callback {manual_cb} on top reversal wicks."
                            ),
                        )
                    elif shield_mode == "TIGHTEN":
                        tight_cb = 6.0 if is_long else 4.0
                        tight_stop = round_price_sig(max_high * (1.0 - tight_cb / 100.0))
                        t_item["stop_price"] = max(to_float(t_item.get("stop_price"), 0.0), tight_stop)
                        t_item["of_warn_alerted"] = True
                        _push_alert(
                            (
                                f"🛡️ {horizon_tag}[고수익권 숏 공격 감지 · 방어선 축소] ${base} ({symbol})\n"
                                f"• 최고 +{max_fav:.1f}% 구간에서 세력 신규 숏 압력 포착({of_exit_res.get('reason', '')})\n"
                                f"• 트레일링 방어선을 -{tight_cb:g}% 기준 {fmt_price(t_item['stop_price'])}로 축소합니다."
                            ),
                            (
                                f"🛡️ {horizon_en}[High-Profit Short Attack · Stop Tightened] ${base} ({symbol})\n"
                                f"• Peak +{max_fav:.1f}%: trailing stop tightened to -{tight_cb:g}% ({fmt_price(t_item['stop_price'])})"
                            ),
                        )

        # TP1 미도달 구간에서 기존 BTC 하락장 약반등 타이트 익절 보호 유지
        if (not t_item.get("trailing_armed")) and (not t_item.get("closed_alerted")):
            is_bear_bounce_pos = (not is_long) and (
                bool(t_item.get("bear_bounce_entry"))
                or str(t_item.get("macro_regime") or "").upper() == "BTC_BEAR_MACRO"
            )
            live_macro_now = str(regime_dict.get("macro_regime") or "").upper()
            if is_bear_bounce_pos and (live_macro_now == "BTC_BEAR_MACRO"):
                btc_15m_now = to_float(regime_dict.get("btc_15m_pct"), 0.0)
                btc_1h_now = to_float(regime_dict.get("btc_1h_pct"), 0.0)
                gate_mode_now = str(regime_dict.get("gate_mode") or "OPEN").upper()
                btc_weakening_now = (btc_15m_now <= -0.60) or (btc_1h_now <= -1.00) or (gate_mode_now != "OPEN")
                live_gain_now = ((last_close - entry_ref) / entry_ref * 100.0) if (has_live_price and last_close > 0) else 0.0
                just_armed_bear_trail = False
                if (not t_item.get("bear_weak_trail_armed")) and btc_weakening_now and live_gain_now >= 3.0:
                    tight_stop = round_price_sig(max(entry_ref * 1.015, max_high * 0.980))
                    t_item["bear_weak_trail_armed"] = True
                    t_item["bear_weak_trail_armed_ts_ms"] = max(now_ms, peak_ts_ms)
                    t_item["bear_weak_trail_stop"] = max(to_float(t_item.get("bear_weak_trail_stop"), 0.0), tight_stop)
                    just_armed_bear_trail = True
                    t_pct = round((t_item["bear_weak_trail_stop"] - entry_ref) / entry_ref * 100.0, 1)
                    _push_alert(
                        (
                            f"🛡️ [BTC 약반등 약화 → 타이트 익절 보호 전환] ${base} ({symbol})\n"
                            f"• 포착금액 {fmt_price(entry_ref)} → 현재 +{live_gain_now:.1f}% (최고 +{max_fav:.1f}%)\n"
                            f"• BTC 하락장 내 재약화(15m {btc_15m_now:+.2f}% / 1H {btc_1h_now:+.2f}%) 감지: 고점 -2.0% · 최소 +1.5% 익절 방어선({fmt_price(t_item['bear_weak_trail_stop'])}, +{t_pct:.1f}%)을 가동합니다. (상승장 전환 시 자동 해제)"
                        ),
                        (
                            f"🛡️ [BTC Bounce Weakening -> Tight Profit Lock] ${base} ({symbol})\n"
                            f"• Entry {fmt_price(entry_ref)} -> Now +{live_gain_now:.1f}% (Peak +{max_fav:.1f}%)\n"
                            f"• Tight stop active: {fmt_price(t_item['bear_weak_trail_stop'])} (+{t_pct:.1f}%, -2% trail / min +1.5%)"
                        ),
                    )
                if t_item.get("bear_weak_trail_armed") and not just_armed_bear_trail:
                    prev_bt_stop = to_float(t_item.get("bear_weak_trail_stop"), 0.0)
                    new_bt_stop = round_price_sig(max(prev_bt_stop, entry_ref * 1.015, max_high * 0.980))
                    if new_bt_stop > prev_bt_stop and peak_ts_ms > 0:
                        t_item["bear_weak_trail_armed_ts_ms"] = max(
                            int(to_float(t_item.get("bear_weak_trail_armed_ts_ms"), 0)),
                            peak_ts_ms,
                        )
                    t_item["bear_weak_trail_stop"] = new_bt_stop
                    bt_arm_ms = int(to_float(t_item.get("bear_weak_trail_armed_ts_ms"), 0))
                    bt_breach_c = 0.0
                    bt_tf_lbl = confirm_tf_lbl
                    if has_closed_bar and bt_arm_ms > 0:
                        bt_after = closed_post_tf[closed_post_tf["close_ts_ms"] > bt_arm_ms]
                        bt_hit = bt_after[(bt_after["close"].astype(float) > 0) & (bt_after["close"].astype(float) <= new_bt_stop)]
                        if not bt_hit.empty:
                            bt_breach_c = to_float(bt_hit["close"].iloc[0], last_closed_c)
                    if bt_breach_c <= 0 and has_live_price and last_close > 0 and last_ts_ms > bt_arm_ms and last_close <= new_bt_stop:
                        bt_breach_c = last_close
                        bt_tf_lbl = "장중 1m"
                    if bt_breach_c > 0:
                        return _close_by_defense(
                            bt_breach_c,
                            win_title=f"🛡️ {horizon_tag}[BTC 약반등 약화 타이트 익절 완료]",
                            win_close_type="PROFIT_LOCK",
                            active_stop=new_bt_stop,
                            breach_tf_lbl=bt_tf_lbl,
                            en_title=f"🛡️ {horizon_en}[BTC Weak-Bounce Tight Take-Profit]",
                        )

        return {
            "messages": msgs,
            "message_markups": msg_markups,
            "sl_record": None,
            "video_payload": None,
            "pm_win_payload": None,
            "pm_sl_payload": None,
        }

    # [시계열 선후 정밀 판정] 각 방어 단계 진입 전에 SL(또는 장기 -23% 비상 스탑)이 선행했는지 산출
    sl_triggered = False
    sl_trig_price = 0.0
    sl_first_ts_ms = 0
    sl_is_emergency = False
    prior_stage_locked = bool(
        be_or_tp2_locked
        or t_item.get("tp1_hit")
        or t_item.get("long_stage1a_armed")
    )
    if not prior_stage_locked:
        if is_long:
            long_sl_cands = []
            if has_closed_bar:
                sl_1h_bars = closed_post_tf[closed_post_tf["close"].astype(float) <= init_stop_p]
                if not sl_1h_bars.empty:
                    long_sl_cands.append((
                        int(to_float(sl_1h_bars["close_ts_ms"].iloc[0], now_ms)),
                        to_float(sl_1h_bars["close"].iloc[0], last_closed_c),
                        False,
                    ))
            if post_1m is not None and not post_1m.empty:
                em_1m = post_1m[post_1m["low"].astype(float) <= hard_stop_long_p]
                if not em_1m.empty:
                    em_c = to_float(em_1m["close"].iloc[0], hard_stop_long_p)
                    trig_em = min(em_c, hard_stop_long_p) if em_c > 0 else hard_stop_long_p
                    long_sl_cands.append((
                        int(to_float(em_1m["timestamp"].iloc[0], now_ms)) + 60000,
                        max(trig_em, entry_ref * 0.40),
                        True,
                    ))
            if post_confirm is not None and not post_confirm.empty:
                em_1h = post_confirm[post_confirm["low"].astype(float) <= hard_stop_long_p]
                if not em_1h.empty:
                    em_c_h = to_float(em_1h["close"].iloc[0], hard_stop_long_p)
                    trig_em_h = min(em_c_h, hard_stop_long_p) if (0 < em_c_h <= hard_stop_long_p) else hard_stop_long_p
                    long_sl_cands.append((
                        int(to_float(em_1h["timestamp"].iloc[0], now_ms)) + 60000,
                        max(trig_em_h, entry_ref * 0.40),
                        True,
                    ))
            if long_sl_cands:
                long_sl_cands.sort(key=lambda x: x[0])
                sl_first_ts_ms, sl_trig_price, sl_is_emergency = long_sl_cands[0]
                if sl_trig_price > 0:
                    sl_triggered = True
        else:
            sl_candidates = []
            if has_closed_bar:
                sl_15m_bars = closed_post_tf[
                    (closed_post_tf["low"].astype(float) <= init_stop_p)
                    & (closed_post_tf["close"].astype(float) <= init_stop_p)
                ]
                if not sl_15m_bars.empty:
                    sl_candidates.append((
                        int(to_float(sl_15m_bars["close_ts_ms"].iloc[0], now_ms)),
                        to_float(sl_15m_bars["close"].iloc[0], last_closed_c),
                    ))
            if post_1m is not None and not post_1m.empty:
                sl_1m_bars = post_1m[
                    (post_1m["low"].astype(float) <= init_stop_p)
                    & (post_1m["close"].astype(float) <= init_stop_p)
                ]
                if not sl_1m_bars.empty:
                    sl_candidates.append((
                        int(to_float(sl_1m_bars["timestamp"].iloc[0], now_ms)) + 60000,
                        to_float(sl_1m_bars["close"].iloc[0], last_close),
                    ))
            if sl_candidates:
                sl_candidates.sort(key=lambda x: x[0])
                sl_first_ts_ms, sl_trig_price = sl_candidates[0]
                if sl_trig_price > 0:
                    sl_triggered = True
            else:
                valid_lows = [v for v in (hist_min_low, min_1m_low) if v is not None and v > 0]
                if has_live_price and valid_lows and min(valid_lows) <= init_stop_p and last_close > 0 and last_close <= init_stop_p:
                    sl_triggered = True
                    sl_trig_price = last_close
                    sl_first_ts_ms = now_ms

    # 장기 Stage 1-A가 이미 가동된 뒤(-5% 1H 종가 대기)라도 -23% 비상 하드스탑은 별도 감시
    if is_long and not sl_triggered and not be_or_tp2_locked:
        em_cands_active = []
        if post_1m is not None and not post_1m.empty:
            em_1m_a = post_1m[post_1m["low"].astype(float) <= hard_stop_long_p]
            if not em_1m_a.empty:
                em_ca = to_float(em_1m_a["close"].iloc[0], hard_stop_long_p)
                em_cands_active.append((
                    int(to_float(em_1m_a["timestamp"].iloc[0], now_ms)) + 60000,
                    max(min(em_ca, hard_stop_long_p) if em_ca > 0 else hard_stop_long_p, entry_ref * 0.40),
                ))
        if post_confirm is not None and not post_confirm.empty:
            em_1h_a = post_confirm[post_confirm["low"].astype(float) <= hard_stop_long_p]
            if not em_1h_a.empty:
                em_cha = to_float(em_1h_a["close"].iloc[0], hard_stop_long_p)
                em_cands_active.append((
                    int(to_float(em_1h_a["timestamp"].iloc[0], now_ms)) + 60000,
                    max(min(em_cha, hard_stop_long_p) if (0 < em_cha <= hard_stop_long_p) else hard_stop_long_p, entry_ref * 0.40),
                ))
        if em_cands_active:
            em_cands_active.sort(key=lambda x: x[0])
            sl_first_ts_ms, sl_trig_price = em_cands_active[0]
            sl_is_emergency = True
            sl_triggered = True

    # 단계별 방어선·TP 최초 트리거 시점 산출 (SL과 동일한 봉 마감 시각 기준으로 통일하여 동일 봉 내 보수적 SL 우선 보장)
    short_1a_first_ts_ms = int(to_float(t_item.get("tp1_armed_ts_ms"), 0))
    if (not is_long) and short_1a_first_ts_ms <= 0 and (max_high >= tp1_p or t_item.get("tp1_hit")):
        s1a_cands = []
        if post_confirm is not None and not post_confirm.empty:
            b15 = post_confirm[post_confirm["high"].astype(float) >= tp1_p]
            if not b15.empty:
                s1a_cands.append(int(to_float(b15["timestamp"].iloc[0], now_ms)) + confirm_tf_ms)
        if post_1m is not None and not post_1m.empty:
            b1m = post_1m[post_1m["high"].astype(float) >= tp1_p]
            if not b1m.empty:
                s1a_cands.append(int(to_float(b1m["timestamp"].iloc[0], now_ms)) + 60000)
        short_1a_first_ts_ms = min(s1a_cands) if s1a_cands else peak_ts_ms

    short_be_confirm_ts = int(to_float(t_item.get("tp1_be_armed_ts_ms"), 0))
    if (not is_long) and (not t_item.get("tp1_be_armed")):
        s1b_cands = []
        if has_closed_bar:
            be_15m_bars = closed_post_tf[closed_post_tf["close"].astype(float) >= tp1_p]
            if not be_15m_bars.empty:
                s1b_cands.append(int(to_float(be_15m_bars["close_ts_ms"].iloc[0], now_ms)))
        mfe_be_p = entry_ref * (1.0 + float(SHORT_TP1_BE_MFE_TRIGGER) / 100.0)
        if max_high >= mfe_be_p or max_fav >= float(SHORT_TP1_BE_MFE_TRIGGER):
            if post_confirm is not None and not post_confirm.empty:
                b15_mfe = post_confirm[post_confirm["high"].astype(float) >= mfe_be_p]
                if not b15_mfe.empty:
                    s1b_cands.append(int(to_float(b15_mfe["timestamp"].iloc[0], now_ms)) + confirm_tf_ms)
            if post_1m is not None and not post_1m.empty:
                b1m_mfe = post_1m[post_1m["high"].astype(float) >= mfe_be_p]
                if not b1m_mfe.empty:
                    s1b_cands.append(int(to_float(b1m_mfe["timestamp"].iloc[0], now_ms)) + 60000)
            if not s1b_cands:
                s1b_cands.append(peak_ts_ms if peak_ts_ms > 0 else now_ms)
        if s1b_cands:
            short_be_confirm_ts = min(s1b_cands)

    long_1a_trigger_p = round_price_sig(entry_ref * (1.0 + float(LONG_STAGE1A_MFE) / 100.0))
    long_1a_first_ts_ms = int(to_float(t_item.get("tp1_armed_ts_ms"), 0)) if is_long else 0
    if is_long and long_1a_first_ts_ms <= 0 and (max_high >= long_1a_trigger_p or max_fav >= float(LONG_STAGE1A_MFE)):
        l1a_cands = []
        if post_confirm is not None and not post_confirm.empty:
            l1a_b = post_confirm[post_confirm["high"].astype(float) >= long_1a_trigger_p]
            if not l1a_b.empty:
                l1a_cands.append(int(to_float(l1a_b["timestamp"].iloc[0], now_ms)) + confirm_tf_ms)
        long_1a_first_ts_ms = min(l1a_cands) if l1a_cands else peak_ts_ms

    long_be_trigger_p = round_price_sig(entry_ref * (1.0 + float(LONG_STAGE1B_MFE) / 100.0))
    long_be_first_ts_ms = int(to_float(t_item.get("long_be_armed_ts_ms") or t_item.get("tp1_be_armed_ts_ms"), 0))
    if is_long and (not t_item.get("long_be_armed")):
        lbe_cands = []
        if has_closed_bar:
            tp1_1h_bars = closed_post_tf[closed_post_tf["close"].astype(float) >= tp1_p]
            if not tp1_1h_bars.empty:
                lbe_cands.append(int(to_float(tp1_1h_bars["close_ts_ms"].iloc[0], now_ms)))
        if max_high >= long_be_trigger_p or max_fav >= float(LONG_STAGE1B_MFE):
            if post_confirm is not None and not post_confirm.empty:
                lb_bars = post_confirm[post_confirm["high"].astype(float) >= long_be_trigger_p]
                if not lb_bars.empty:
                    lbe_cands.append(int(to_float(lb_bars["timestamp"].iloc[0], now_ms)) + confirm_tf_ms)
            if post_1m is not None and not post_1m.empty:
                lb_1m = post_1m[post_1m["high"].astype(float) >= long_be_trigger_p]
                if not lb_1m.empty:
                    lbe_cands.append(int(to_float(lb_1m["timestamp"].iloc[0], now_ms)) + 60000)
            if not lbe_cands:
                lbe_cands.append(peak_ts_ms)
        if lbe_cands:
            long_be_first_ts_ms = min(lbe_cands)

    tp2_confirmed = bool(t_item.get("tp2_hit") or t_item.get("tp2_alerted"))
    tp2_confirm_close_ts = int(to_float(t_item.get("tp2_armed_ts_ms"), 0))
    if not tp2_confirmed:
        tp2_cands = []
        if has_closed_bar:
            tp2_bars = closed_post_tf[closed_post_tf["close"].astype(float) >= tp2_p]
            if not tp2_bars.empty:
                tp2_cands.append(int(to_float(tp2_bars["close_ts_ms"].iloc[0], now_ms)))
        if (not is_long) and max_high >= tp2_p * 1.015:
            if post_confirm is not None and not post_confirm.empty:
                tp2_ex = post_confirm[post_confirm["high"].astype(float) >= tp2_p * 1.015]
                if not tp2_ex.empty:
                    tp2_cands.append(int(to_float(tp2_ex["timestamp"].iloc[0], now_ms)) + confirm_tf_ms)
            if post_1m is not None and not post_1m.empty:
                tp2_1m = post_1m[post_1m["high"].astype(float) >= tp2_p * 1.015]
                if not tp2_1m.empty:
                    tp2_cands.append(int(to_float(tp2_1m["timestamp"].iloc[0], now_ms)) + 60000)
            if not tp2_cands:
                tp2_cands.append(peak_ts_ms if peak_ts_ms > 0 else now_ms)
        if tp2_cands:
            tp2_confirmed = True
            tp2_confirm_close_ts = min(tp2_cands)

    tp3_first_ts_ms = 0
    if max_high >= tp3_p and not t_item.get("tp3_hit"):
        tp3_ts_cands = []
        if post_confirm is not None and not post_confirm.empty:
            tp3_c_bars = post_confirm[post_confirm["high"].astype(float) >= tp3_p]
            if not tp3_c_bars.empty:
                tp3_ts_cands.append(int(to_float(tp3_c_bars["timestamp"].iloc[0], now_ms)) + confirm_tf_ms)
        if post_1m is not None and not post_1m.empty:
            tp3_1m_bars = post_1m[post_1m["high"].astype(float) >= tp3_p]
            if not tp3_1m_bars.empty:
                tp3_ts_cands.append(int(to_float(tp3_1m_bars["timestamp"].iloc[0], now_ms)) + 60000)
        if tp3_ts_cands:
            tp3_first_ts_ms = min(tp3_ts_cands)

    # 상위 방어단계 확정 전(또는 동일 봉 모호성)에 SL/비상스탑이 발생했다면 보수적 손절 최우선 확정
    if sl_triggered and sl_trig_price > 0 and not be_or_tp2_locked:
        sl_before_tp2 = (tp2_confirm_close_ts <= 0) or (sl_first_ts_ms <= tp2_confirm_close_ts)
        sl_before_tp3 = (tp3_first_ts_ms <= 0) or (sl_first_ts_ms <= tp3_first_ts_ms)
        sl_before_short_1a = is_long or sl_is_emergency or (short_1a_first_ts_ms <= 0) or (sl_first_ts_ms <= short_1a_first_ts_ms)
        sl_before_short_be = is_long or (short_be_confirm_ts <= 0) or (sl_first_ts_ms <= short_be_confirm_ts)
        sl_before_long_1a = (not is_long) or sl_is_emergency or (long_1a_first_ts_ms <= 0) or (sl_first_ts_ms <= long_1a_first_ts_ms)
        sl_before_long_be = (not is_long) or (long_be_first_ts_ms <= 0) or (sl_first_ts_ms <= long_be_first_ts_ms)
        if sl_before_tp2 and sl_before_tp3 and sl_before_short_1a and sl_before_short_be and sl_before_long_1a and sl_before_long_be:
            em_lbl = f"비상 하드스탑(-{int(round(LONG_HARD_SL_PCT))}%) 즉시 손절" if sl_is_emergency else ""
            return _build_sl_result(sl_trig_price, sl_basis_override=em_lbl)

    pm_win_payload = None

    # [3단계 · TP3 돌파]: 35% 부분 익절 확정 + 잔여 65% 레짐 연동 계단식 트레일링 (단기 15m / 장기 4H 종가)
    if max_high >= tp3_p or t_item.get("tp3_hit"):
        for fg in ("tp1_hit", "tp2_hit", "tp3_hit", "tp1_alerted", "tp2_alerted"):
            t_item[fg] = True

        if is_long:
            trail_drop_pct = float(policy.get("long_tp3_trail_drop", 12.0))
            tp3_w = float(LONG_TP3_PARTIAL_WEIGHT)
            tp3_tf_lbl = "4H"
            df_4h_trail = _filter_valid_price_df(
                _fetch_post_candles_no_gap(
                    symbol, "240", created_ms, last_checked_ts, now_ms,
                    fast_limit_sec=10 * 86400, max_bars=400,
                ),
                entry_ref,
            )
            closed_tp3_tf = None
            if df_4h_trail is not None and not df_4h_trail.empty and "timestamp" in df_4h_trail.columns:
                c4h_ts = df_4h_trail["timestamp"].astype("int64") + (4 * 3600000)
                mask_4h = (c4h_ts >= (created_ms + 60000)) & (c4h_ts <= now_ms)
                closed_tp3_tf = df_4h_trail[mask_4h].copy()
                if not closed_tp3_tf.empty:
                    closed_tp3_tf["close_ts_ms"] = c4h_ts[mask_4h].values
        else:
            trail_drop_pct = float(policy.get("short_tp3_trail_drop", 5.5))
            if max_fav >= float(SHORT_TP3_MEGA_MFE_PCT):
                trail_drop_pct = max(trail_drop_pct, float(SHORT_TP3_MEGA_TRAIL_DROP_PCT))
            tp3_w = float(SHORT_TP3_PARTIAL_WEIGHT)
            tp3_tf_lbl = confirm_tf_lbl
            closed_tp3_tf = closed_post_tf

        rem_w = round(1.0 - tp3_w, 4)
        tp3_w_pct = int(round(tp3_w * 100))
        rem_w_pct = int(round(rem_w * 100))
        trail_mult = 1.0 - (trail_drop_pct / 100.0)
        trail3_p = max(tp2_p, max_high * trail_mult)
        stop_p = max(stop_p, trail3_p)
        t_item["stop_price"] = stop_p

        just_armed_tp3 = False
        if not t_item.get("tp3_alerted"):
            t_item["tp3_alerted"] = True
            t_item["tp3_armed_ts_ms"] = max(peak_ts_ms, now_ms)
            just_armed_tp3 = True
            pm_win_payload = _build_pm_win_payload(symbol, t_item, now_ts, max_fav)
            w3 = round(g3 * tp3_w, 2)
            tr_pct = round((stop_p - entry_ref) / entry_ref * 100.0, 1)
            _push_alert(
                (
                    f"🚀 {horizon_tag}[3차 저항선(TP3) 도달!] ${base} ({symbol})\n"
                    f"• 포착금액 {fmt_price(entry_ref)} → 현재 최고 {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                    f"• 📊 [3차 익절(비중 {tp3_w_pct}%)]: +{g3:.1f}% 확정 (기여 +{w3:.2f}%)\n"
                    f"• 🎯 남은 {rem_w_pct}% 물량은 바닥 방어선 TP2({fmt_price(tp2_p)}, +{g2:.1f}%) + 고점 대비 -{trail_drop_pct:.1f}% 자동 트레일링({fmt_price(stop_p)}, +{tr_pct:.1f}% · {tp3_tf_lbl} 종가 이탈 시 마감)으로 추적합니다!"
                ),
                (
                    f"🚀 {horizon_en}[TP3 Target Reached!] ${base} ({symbol})\n"
                    f"• Entry {fmt_price(entry_ref)} -> Peak {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                    f"• TP3 ({tp3_w_pct}%) +{g3:.1f}% locked | Rem {rem_w_pct}% trailing -{trail_drop_pct:.1f}% ({fmt_price(stop_p)})"
                ),
            )

        tp3_armed_ms = int(to_float(t_item.get("tp3_armed_ts_ms"), default=peak_ts_ms))
        has_closed_tp3_bar = closed_tp3_tf is not None and not closed_tp3_tf.empty
        if (not just_armed_tp3) and has_closed_tp3_bar and not t_item.get("closed_alerted"):
            tp3_after = closed_tp3_tf[closed_tp3_tf["close_ts_ms"] > max(peak_ts_ms, tp3_armed_ms)]
            tp3_breach = tp3_after[
                (tp3_after["close"].astype(float) > 0)
                & (tp3_after["close"].astype(float) <= stop_p)
            ]
            if not tp3_breach.empty:
                breach_c = to_float(tp3_breach["close"].iloc[0], to_float(closed_tp3_tf["close"].iloc[-1], last_closed_c))
                exit_raw = round((breach_c - entry_ref) / entry_ref * 100.0, 2)
                w3 = round(g3 * tp3_w, 2)
                w_rem = round(exit_raw * rem_w, 2)
                total_cum = round((w3 + w_rem) - FEE_SLIPPAGE_PCT, 2)
                tp3_body = (
                    f"• 포착금액 {fmt_price(entry_ref)} → 최고가 {fmt_price(max_high)} (+{max_fav:.1f}%) → {tp3_tf_lbl} 종가 마감 {fmt_price(breach_c)} (트레일링선 {fmt_price(stop_p)})\n"
                    f"• 📊 [최종 익절 내역]: 3차({tp3_w_pct}%) +{g3:.1f}%(+{w3:.2f}%) + 잔여({rem_w_pct}%) {exit_raw:+.1f}%({w_rem:+.2f}%)\n"
                    f"• 💰 [최종 수익률(결과값)]: {total_cum:+.2f}% 달성 (비중 100% 합산 · 비용반영)"
                )
                tp3_body_en = (
                    f"• Entry {fmt_price(entry_ref)} -> Peak {fmt_price(max_high)} (+{max_fav:.1f}%) -> Close {fmt_price(breach_c)} ({tp3_tf_lbl})\n"
                    f"• TP3({tp3_w_pct}%) +{g3:.1f}% + Rem({rem_w_pct}%) {exit_raw:+.1f}%\n"
                    f"• 💰 Net: {total_cum:+.2f}% (incl. fees)"
                )
                return _close_by_defense(
                    breach_c,
                    win_title=f"🎯 {horizon_tag}[3차 저항선 도달 후 잔여 {rem_w_pct}% 트레일링 스탑({tp3_tf_lbl} 종가) 최종 익절 완료]",
                    win_close_type="TP3_TRAILING",
                    win_body_line=tp3_body,
                    win_video_type="TP3_TRAILING",
                    active_stop=stop_p,
                    breach_tf_lbl=tp3_tf_lbl,
                    realized_override=total_cum,
                    pm_win_extra=pm_win_payload,
                    en_title=f"🎯 {horizon_en}[TP3 Trailing Stop Final Take-Profit]",
                    en_body_line=tp3_body_en,
                )
        if not t_item.get("closed_alerted"):
            em_tp3 = _check_defense_live_emergency(stop_p)
            if em_tp3 and ((not just_armed_tp3) or last_ts_ms > max(peak_ts_ms, tp3_armed_ms)):
                breach_c, em_tp3_lbl = em_tp3
                exit_raw = round((breach_c - entry_ref) / entry_ref * 100.0, 2)
                w3 = round(g3 * tp3_w, 2)
                w_rem = round(exit_raw * rem_w, 2)
                total_cum = round((w3 + w_rem) - FEE_SLIPPAGE_PCT, 2)
                tp3_body = (
                    f"• 포착금액 {fmt_price(entry_ref)} → 최고가 {fmt_price(max_high)} (+{max_fav:.1f}%) → 장중 비상 마감 {fmt_price(breach_c)} ({em_tp3_lbl})\n"
                    f"• 📊 [최종 익절 내역]: 3차({tp3_w_pct}%) +{g3:.1f}%(+{w3:.2f}%) + 잔여({rem_w_pct}%) {exit_raw:+.1f}%({w_rem:+.2f}%)\n"
                    f"• 💰 [최종 수익률(결과값)]: {total_cum:+.2f}% 달성 (비중 100% 합산 · 비용반영)"
                )
                tp3_body_en = (
                    f"• Entry {fmt_price(entry_ref)} -> Peak {fmt_price(max_high)} (+{max_fav:.1f}%) -> Exit {fmt_price(breach_c)} (1m Gap)\n"
                    f"• TP3({tp3_w_pct}%) +{g3:.1f}% + Rem({rem_w_pct}%) {exit_raw:+.1f}%\n"
                    f"• 💰 Net: {total_cum:+.2f}% (incl. fees)"
                )
                return _close_by_defense(
                    breach_c,
                    win_title=f"⚡ {horizon_tag}[TP3 트레일링 장중 갭 이탈 비상 마감]",
                    win_close_type="TP3_TRAILING",
                    win_body_line=tp3_body,
                    win_video_type="TP3_TRAILING",
                    active_stop=stop_p,
                    breach_tf_lbl="장중 1m",
                    basis_override=em_tp3_lbl,
                    realized_override=total_cum,
                    pm_win_extra=pm_win_payload,
                    en_title=f"⚡ {horizon_en}[TP3 Trailing Emergency Exit]",
                    en_body_line=tp3_body_en,
                )
        return {
            "messages": msgs, "message_markups": msg_markups, "sl_record": None, "video_payload": None,
            "pm_win_payload": pm_win_payload, "pm_sl_payload": None,
        }

    # [2단계 · TP2 안착 / 장기 +40% 잠금 / Pre-TP3 고수익 래칫]: 단기 TP1 방어 / 장기 계단식 잠금+래칫
    if tp2_confirmed or (is_long and (max_fav >= float(LONG_STAGE2_MFE) or t_item.get("long_lock15_armed") or t_item.get("ratchet60_alerted") or t_item.get("ratchet100_alerted"))):
        if is_long and (max_fav >= float(LONG_STAGE2_MFE) or tp2_confirmed or t_item.get("long_lock15_armed") or t_item.get("ratchet60_alerted") or t_item.get("ratchet100_alerted")):
            t_item["long_lock15_armed"] = True
            t_item["long_be_armed"] = True
            t_item["tp1_be_armed"] = True
            long_stage2_p = round(entry_ref * (1.0 + float(LONG_STAGE2_LOCK_PCT) / 100.0), 6)
            floor_p = max(long_stage2_p, tp1_p) if tp2_confirmed else long_stage2_p
            stop_p = max(stop_p, floor_p)
            t_item["stop_price"] = stop_p
            if not t_item.get("long_lock15_armed_ts_ms"):
                t_item["long_lock15_armed_ts_ms"] = max(tp2_confirm_close_ts, peak_ts_ms, now_ms)

        just_armed_tp2 = False
        if tp2_confirmed:
            for fg in ("tp1_hit", "tp2_hit", "tp1_alerted"):
                t_item[fg] = True
            if not is_long:
                stop_p = max(stop_p, tp1_p)
                t_item["stop_price"] = stop_p
            else:
                t_item["tp1_be_armed"] = True
                t_item["long_be_armed"] = True

            if not t_item.get("tp2_alerted"):
                t_item["tp2_alerted"] = True
                t_item["tp2_armed_ts_ms"] = tp2_confirm_close_ts if tp2_confirm_close_ts > 0 else now_ms
                just_armed_tp2 = True
                pm_win_payload = _build_pm_win_payload(symbol, t_item, now_ts, max_fav)
                def_pct = round((stop_p - entry_ref) / entry_ref * 100.0, 1)
                _push_alert(
                    (
                        f"✅ {horizon_tag}[2차 저항선(TP2) 도달!]\n"
                        f"${base} ({symbol})\n"
                        f"• 포착금액 {fmt_price(entry_ref)} → 현재 최고 {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                        f"• 🛡️ [방어선 상향]: {confirm_tf_lbl} 종가 돌파 확인 완료! 100% 전량 홀딩하며 방어선을 {fmt_price(stop_p)}(+{def_pct:.1f}%)로 상향합니다. (이탈 판정: 이후 {confirm_tf_lbl} 종가 기준)"
                    ),
                    (
                        f"✅ {horizon_en}[TP2 Target Reached!] ${base} ({symbol})\n"
                        f"• Entry {fmt_price(entry_ref)} -> Peak {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                        f"• 🛡️ Stop raised to {fmt_price(stop_p)} (+{def_pct:.1f}%, {confirm_tf_lbl} close)"
                    ),
                )

        # Pre-TP3 고수익 래칫 (신고점 갱신 시 소급 손절 lookahead 차단: armed_ts_ms를 peak_ts_ms로 전진)
        just_armed_ratchet = False
        prev_stop_before_ratchet = stop_p
        if is_long:
            if max_fav >= 100.0 or t_item.get("ratchet100_alerted"):
                ratchet_p = round_price_sig(max(entry_ref * 1.65, max_high * 0.88))
                stop_p = max(stop_p, ratchet_p)
                t_item["stop_price"] = stop_p
                t_item["ratchet60_alerted"] = True
                if stop_p > prev_stop_before_ratchet and peak_ts_ms > 0:
                    t_item["long_ratchet_armed_ts_ms"] = max(int(to_float(t_item.get("long_ratchet_armed_ts_ms"), 0)), peak_ts_ms)
                if not t_item.get("ratchet100_alerted"):
                    t_item["ratchet100_alerted"] = True
                    t_item["long_ratchet_armed_ts_ms"] = max(int(to_float(t_item.get("long_ratchet_armed_ts_ms"), 0)), peak_ts_ms if peak_ts_ms > 0 else now_ms)
                    just_armed_ratchet = True
                    r_pct = round((stop_p - entry_ref) / entry_ref * 100.0, 1)
                    _push_alert(
                        (
                            f"🔥 {horizon_tag}[고수익 래칫(+100%+) 방어선 상향] ${base} ({symbol})\n"
                            f"• 포착금액 {fmt_price(entry_ref)} → 현재 최고 {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                            f"• 🛡️ 방어선을 최소 +65% / 고점 -12% 기준 {fmt_price(stop_p)}(+{r_pct:.1f}%)로 자동 승격 잠금합니다. (1H 종가 이탈 시 마감)"
                        ),
                        (
                            f"🔥 {horizon_en}[+100% Profit Ratchet Stop Raised] ${base} ({symbol})\n"
                            f"• Entry {fmt_price(entry_ref)} -> Peak {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                            f"• 🛡️ Stop locked at {fmt_price(stop_p)} (+{r_pct:.1f}%, min +65% / -12% trail)"
                        ),
                    )
            elif max_fav >= 60.0 or t_item.get("ratchet60_alerted"):
                ratchet_p = round_price_sig(max(entry_ref * 1.35, max_high * 0.85))
                stop_p = max(stop_p, ratchet_p)
                t_item["stop_price"] = stop_p
                if stop_p > prev_stop_before_ratchet and peak_ts_ms > 0:
                    t_item["long_ratchet_armed_ts_ms"] = max(int(to_float(t_item.get("long_ratchet_armed_ts_ms"), 0)), peak_ts_ms)
                if not t_item.get("ratchet60_alerted"):
                    t_item["ratchet60_alerted"] = True
                    t_item["long_ratchet_armed_ts_ms"] = max(int(to_float(t_item.get("long_ratchet_armed_ts_ms"), 0)), peak_ts_ms if peak_ts_ms > 0 else now_ms)
                    just_armed_ratchet = True
                    r_pct = round((stop_p - entry_ref) / entry_ref * 100.0, 1)
                    _push_alert(
                        (
                            f"🛡️ {horizon_tag}[고수익 래칫(+60%+) 방어선 상향] ${base} ({symbol})\n"
                            f"• 포착금액 {fmt_price(entry_ref)} → 현재 최고 {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                            f"• 🛡️ 방어선을 최소 +35% / 고점 -15% 기준 {fmt_price(stop_p)}(+{r_pct:.1f}%)로 자동 승격 잠금합니다. (1H 종가 이탈 시 마감)"
                        ),
                        (
                            f"🛡️ {horizon_en}[+60% Profit Ratchet Stop Raised] ${base} ({symbol})\n"
                            f"• Entry {fmt_price(entry_ref)} -> Peak {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                            f"• 🛡️ Stop locked at {fmt_price(stop_p)} (+{r_pct:.1f}%, min +35% / -15% trail)"
                        ),
                    )
        else:
            if (tp2_confirmed or t_item.get("tp2_hit")) and max_fav >= 25.0:
                short_ratchet_p = round_price_sig(max(entry_ref * 1.12, max_high * 0.92))
                stop_p = max(stop_p, short_ratchet_p)
                t_item["stop_price"] = stop_p
                if stop_p > prev_stop_before_ratchet and peak_ts_ms > 0:
                    t_item["long_ratchet_armed_ts_ms"] = max(int(to_float(t_item.get("long_ratchet_armed_ts_ms"), 0)), peak_ts_ms)
                if not t_item.get("ratchet60_alerted"):
                    t_item["ratchet60_alerted"] = True
                    t_item["long_ratchet_armed_ts_ms"] = max(int(to_float(t_item.get("long_ratchet_armed_ts_ms"), 0)), peak_ts_ms if peak_ts_ms > 0 else now_ms)
                    just_armed_ratchet = True

        has_ratchet = bool(t_item.get("ratchet60_alerted") or t_item.get("ratchet100_alerted"))
        win_ct_2 = "PROFIT_LOCK" if (has_ratchet or not tp2_confirmed) else "TP1_DEFENSE"
        arm_ts_2 = max(
            int(to_float(t_item.get("tp2_armed_ts_ms"), 0)) if tp2_confirmed else 0,
            int(to_float(t_item.get("long_lock15_armed_ts_ms"), 0)),
            int(to_float(t_item.get("long_ratchet_armed_ts_ms"), 0)),
            peak_ts_ms if has_ratchet else 0,
        )
        if arm_ts_2 <= 0:
            arm_ts_2 = peak_ts_ms if peak_ts_ms > 0 else now_ms

        if (not just_armed_tp2) and (not just_armed_ratchet) and has_closed_bar and arm_ts_2 > 0 and not t_item.get("closed_alerted"):
            after_2 = closed_post_tf[closed_post_tf["close_ts_ms"] > arm_ts_2]
            breach_2 = after_2[(after_2["close"].astype(float) > 0) & (after_2["close"].astype(float) <= stop_p)]
            if not breach_2.empty:
                breach_c = to_float(breach_2["close"].iloc[0], last_closed_c)
                if has_ratchet:
                    w_title = f"🔥 {horizon_tag}[고수익 래칫 방어선 최종 익절 완료]"
                    e_title_2 = f"🔥 {horizon_en}[High-Profit Ratchet Final Take-Profit]"
                    w_body = None
                elif tp2_confirmed:
                    w_title = f"🔒 {horizon_tag}[100% 최종 익절 완료]"
                    e_title_2 = f"🔒 {horizon_en}[100% Final Take-Profit Complete]"
                    est_g = round(((breach_c - entry_ref) / entry_ref * 100.0) - FEE_SLIPPAGE_PCT, 2)
                    w_body = (
                        f"• 포착 후 최고 +{max_fav:.1f}% 도달 후 방어선({fmt_price(stop_p)})을 {confirm_tf_lbl} 종가({fmt_price(breach_c)})로 이탈하여 익절 마감합니다.\n"
                        f"• 💰 [최종 수익률(결과값)]: {est_g:+.2f}% 달성 (100% 전량 익절 · 비용반영)"
                    )
                else:
                    w_title = f"🛡️ {horizon_tag}[수익 잠금(+{LONG_STAGE2_LOCK_PCT:.0f}% 방어) 마감]"
                    e_title_2 = f"🛡️ {horizon_en}[Profit Lock (+{LONG_STAGE2_LOCK_PCT:.0f}%) Closed]"
                    w_body = None
                return _close_by_defense(
                    breach_c,
                    win_title=w_title,
                    win_close_type=win_ct_2,
                    win_body_line=w_body,
                    win_video_type="TP1_DEFENSE" if tp2_confirmed else None,
                    active_stop=stop_p,
                    breach_tf_lbl=confirm_tf_lbl,
                    pm_win_extra=pm_win_payload,
                    en_title=e_title_2,
                )

        if not t_item.get("closed_alerted"):
            em_2 = _check_defense_live_emergency(stop_p)
            if em_2 and ((not just_armed_ratchet and not just_armed_tp2) or last_ts_ms > arm_ts_2):
                breach_c, em_2_lbl = em_2
                return _close_by_defense(
                    breach_c,
                    win_title=f"⚡ {horizon_tag}[비상 수익 잠금 방어 마감]",
                    win_close_type="PROFIT_LOCK" if is_long else win_ct_2,
                    win_video_type="TP1_DEFENSE" if tp2_confirmed else None,
                    active_stop=stop_p,
                    breach_tf_lbl="장중 1m",
                    basis_override=em_2_lbl,
                    pm_win_extra=pm_win_payload,
                    en_title=f"⚡ {horizon_en}[Emergency Profit-Lock Exit]",
                )

        return {
            "messages": msgs, "message_markups": msg_markups, "sl_record": None, "video_payload": None,
            "pm_win_payload": pm_win_payload, "pm_sl_payload": None,
        }

    # [1-A · 1-B단계 방어선]: 단기(-2% 완충 / +0.5% 본절) · 장기(-5% 완충 / +1.5% 본절)
    if is_long:
        long_be_on = bool(t_item.get("long_be_armed") or t_item.get("tp1_be_armed") or long_be_first_ts_ms > 0)
        long_1a_on = bool(t_item.get("long_stage1a_armed") or max_fav >= float(LONG_STAGE1A_MFE) or long_be_on)
        if long_1a_on:
            if max_high >= tp1_p or max_fav >= float(LONG_STAGE1B_MFE) or long_be_on:
                if max_high >= tp1_p or t_item.get("tp1_hit"):
                    t_item["tp1_hit"] = True
                    if not t_item.get("tp1_alerted"):
                        t_item["tp1_alerted"] = True
                        _push_alert(
                            (
                                f"✅ {horizon_tag}[1차 저항선(TP1) 도달!] ${base} ({symbol})\n"
                                f"• 포착금액 {fmt_price(entry_ref)} → 현재 최고 {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                                f"• 🛡️ 방어선 본절(+{LONG_STAGE1B_BE_PCT:.1f}%) 상향 · 2차 목표가({fmt_price(tp2_p)}) 돌파를 추적합니다."
                            ),
                            (
                                f"✅ {horizon_en}[TP1 Target Reached!] ${base} ({symbol})\n"
                                f"• Entry {fmt_price(entry_ref)} -> Peak {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                                f"• 🛡️ Stop raised to BE (+{LONG_STAGE1B_BE_PCT:.1f}%) | Tracking TP2 ({fmt_price(tp2_p)})"
                            ),
                        )

            l1a_stop_p = round(entry_ref * (1.0 + float(LONG_STAGE1A_SL_PCT) / 100.0), 6)
            if not t_item.get("long_stage1a_armed"):
                t_item["long_stage1a_armed"] = True
                if not t_item.get("tp1_armed_ts_ms"):
                    t_item["tp1_armed_ts_ms"] = max(long_1a_first_ts_ms, now_ms)
            stop_p = max(stop_p, l1a_stop_p)
            t_item["stop_price"] = stop_p

            if long_be_on:
                l1b_stop_p = round(entry_ref * (1.0 + float(LONG_STAGE1B_BE_PCT) / 100.0), 6)
                if not t_item.get("long_be_armed"):
                    t_item["long_be_armed"] = True
                    t_item["tp1_be_armed"] = True
                    t_item["long_be_armed_ts_ms"] = max(long_be_first_ts_ms, now_ms)
                    t_item["tp1_be_armed_ts_ms"] = t_item["long_be_armed_ts_ms"]
                stop_p = max(stop_p, l1b_stop_p)
                t_item["stop_price"] = stop_p

            arm_ts_long = (
                int(to_float(t_item.get("long_be_armed_ts_ms") or t_item.get("tp1_be_armed_ts_ms"), 0))
                if t_item.get("long_be_armed")
                else int(to_float(t_item.get("tp1_armed_ts_ms"), 0))
            )
            if has_closed_bar and arm_ts_long > 0 and not t_item.get("closed_alerted"):
                long_def_after = closed_post_tf[closed_post_tf["close_ts_ms"] > arm_ts_long]
                long_def_breach = long_def_after[
                    (long_def_after["close"].astype(float) > 0)
                    & (long_def_after["close"].astype(float) <= stop_p)
                ]
                if not long_def_breach.empty:
                    breach_c = to_float(long_def_breach["close"].iloc[0], last_closed_c)
                    if t_item.get("long_be_armed"):
                        return _close_by_defense(
                            breach_c,
                            win_title=f"🛡️ {horizon_tag}[본절 보호(+{LONG_STAGE1B_BE_PCT:.1f}% 방어) 마감]",
                            win_close_type="BE_PROFIT",
                            active_stop=stop_p,
                            breach_tf_lbl="1H",
                            en_title=f"🛡️ {horizon_en}[Breakeven Protection (+{LONG_STAGE1B_BE_PCT:.1f}%) Closed]",
                        )
                    return _build_sl_result(
                        breach_c,
                        sl_basis_override=f"1H 종가 1차 완충방어({LONG_STAGE1A_SL_PCT:+.1f}%) 이탈",
                        active_stop_p=l1a_stop_p,
                    )
            if not t_item.get("closed_alerted"):
                if t_item.get("long_be_armed"):
                    em_l1b = _check_defense_live_emergency(stop_p)
                    if em_l1b:
                        return _close_by_defense(
                            em_l1b[0],
                            win_title=f"🛡️ {horizon_tag}[본절 보호(+{LONG_STAGE1B_BE_PCT:.1f}% 방어) 마감]",
                            win_close_type="BE_PROFIT",
                            active_stop=stop_p,
                            breach_tf_lbl="장중 1m",
                            basis_override=em_l1b[1],
                            en_title=f"🛡️ {horizon_en}[Breakeven Protection (+{LONG_STAGE1B_BE_PCT:.1f}%) Closed]",
                        )
                elif has_live_price and last_close > 0 and last_close <= round(entry_ref * 0.910, 6):
                    return _build_sl_result(
                        last_close,
                        sl_basis_override=f"장기 장중 1-A 완충({LONG_STAGE1A_SL_PCT:+.1f}%) 비상(-9.0%) 하드스탑 이탈",
                        active_stop_p=l1a_stop_p,
                    )
    else:
        if max_high >= tp1_p or t_item.get("tp1_hit") or t_item.get("tp1_be_armed") or short_be_confirm_ts > 0:
            t_item["tp1_hit"] = True
            if not t_item.get("tp1_armed_ts_ms"):
                t_item["tp1_armed_ts_ms"] = max(short_1a_first_ts_ms, created_ms + 60000)

            buf_stop_p = round(entry_ref * (1.0 + float(SHORT_TP1_BUFFER_SL_PCT) / 100.0), 6)
            stop_p = max(stop_p, buf_stop_p)
            t_item["stop_price"] = stop_p

            if (not t_item.get("tp1_be_armed")) and short_be_confirm_ts > 0:
                t_item["tp1_be_armed"] = True
                t_item["tp1_be_armed_ts_ms"] = short_be_confirm_ts
            if t_item.get("tp1_be_armed"):
                be_stop_p = round(entry_ref * (1.0 + float(SHORT_TP1_BE_PCT) / 100.0), 6)
                stop_p = max(stop_p, be_stop_p)
                t_item["stop_price"] = stop_p

            if not t_item.get("tp1_alerted"):
                t_item["tp1_alerted"] = True
                be_note = (
                    f" · 본절(+{SHORT_TP1_BE_PCT:.1f}%) 보호 활성화"
                    if t_item.get("tp1_be_armed")
                    else f" · 15m 종가 완충({SHORT_TP1_BUFFER_SL_PCT:+.1f}%) 방어 가동"
                )
                be_note_en = (
                    f"BE (+{SHORT_TP1_BE_PCT:.1f}%) active"
                    if t_item.get("tp1_be_armed")
                    else f"Buffer ({SHORT_TP1_BUFFER_SL_PCT:+.1f}%) active"
                )
                _push_alert(
                    (
                        f"✅ {horizon_tag}[1차 저항선(TP1) 도달!] ${base} ({symbol})\n"
                        f"• 포착금액 {fmt_price(entry_ref)} → 현재 최고 {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                        f"• 📈 100% 전량 홀딩하며 2차 목표가({fmt_price(tp2_p)}) 돌파를 기대합니다.{be_note}"
                    ),
                    (
                        f"✅ {horizon_en}[TP1 Target Reached!] ${base} ({symbol})\n"
                        f"• Entry {fmt_price(entry_ref)} -> Peak {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                        f"• 📈 Holding 100% for TP2 ({fmt_price(tp2_p)}) | {be_note_en}"
                    ),
                )

            if has_closed_bar and not t_item.get("closed_alerted"):
                if t_item.get("tp1_be_armed"):
                    be_armed_ms = int(to_float(t_item.get("tp1_be_armed_ts_ms"), 0))
                    if be_armed_ms > 0:
                        be_after = closed_post_tf[closed_post_tf["close_ts_ms"] > be_armed_ms]
                        be_breach = be_after[
                            (be_after["close"].astype(float) > 0)
                            & (be_after["close"].astype(float) <= stop_p)
                        ]
                        if not be_breach.empty:
                            breach_c = to_float(be_breach["close"].iloc[0], last_closed_c)
                            return _close_by_defense(
                                breach_c,
                                win_title=f"🛡️ {horizon_tag}[TP1 본절 보호(BE +{SHORT_TP1_BE_PCT:.1f}%) 마감]",
                                win_close_type="BE_PROFIT",
                                active_stop=stop_p,
                                breach_tf_lbl=confirm_tf_lbl,
                                en_title=f"🛡️ {horizon_en}[TP1 Breakeven (+{SHORT_TP1_BE_PCT:.1f}%) Closed]",
                            )
                elif t_item.get("tp1_hit"):
                    buf_armed_ms = int(to_float(t_item.get("tp1_armed_ts_ms"), 0))
                    if buf_armed_ms > 0:
                        buf_after = closed_post_tf[closed_post_tf["close_ts_ms"] > buf_armed_ms]
                        buf_breach = buf_after[
                            (buf_after["close"].astype(float) > 0)
                            & (buf_after["close"].astype(float) <= stop_p)
                        ]
                        if not buf_breach.empty:
                            breach_c = to_float(buf_breach["close"].iloc[0], last_closed_c)
                            return _build_sl_result(
                                breach_c,
                                sl_basis_override=f"TP1 터치 후 15m 종가 완충({SHORT_TP1_BUFFER_SL_PCT:+.1f}%) 이탈",
                                active_stop_p=buf_stop_p,
                            )

            if not t_item.get("closed_alerted"):
                if t_item.get("tp1_be_armed"):
                    em_s1b = _check_defense_live_emergency(stop_p)
                    if em_s1b:
                        return _close_by_defense(
                            em_s1b[0],
                            win_title=f"🛡️ {horizon_tag}[TP1 본절 보호(BE +{SHORT_TP1_BE_PCT:.1f}%) 마감]",
                            win_close_type="BE_PROFIT",
                            active_stop=stop_p,
                            breach_tf_lbl="장중 1m",
                            basis_override=em_s1b[1],
                            en_title=f"🛡️ {horizon_en}[TP1 Breakeven (+{SHORT_TP1_BE_PCT:.1f}%) Closed]",
                        )
                elif t_item.get("tp1_hit") and has_live_price and last_close > 0 and last_close <= round(entry_ref * 0.965, 6):
                    return _build_sl_result(
                        last_close,
                        sl_basis_override=f"TP1 터치 후 장중 1-A 완충({SHORT_TP1_BUFFER_SL_PCT:+.1f}%) 비상(-3.5%) 하드스탑 이탈",
                        active_stop_p=buf_stop_p,
                    )

    # [BTC 큰 하락(BTC_BEAR_MACRO) 약반등 전용 타이트 익절 보호]:
    # 포착 당시 BTC_BEAR_MACRO였고 현재도 여전히 BTC_BEAR_MACRO 유지 중일 때만 발동 (중립/상승장 전환 시 자동 해제)
    is_bear_bounce_pos = (not is_long) and (
        bool(t_item.get("bear_bounce_entry"))
        or str(t_item.get("macro_regime") or "").upper() == "BTC_BEAR_MACRO"
    )
    live_macro_now = str(regime_dict.get("macro_regime") or "").upper()
    is_live_bear_now = (live_macro_now == "BTC_BEAR_MACRO")
    if is_bear_bounce_pos and is_live_bear_now and not t_item.get("closed_alerted"):
        btc_15m_now = to_float(regime_dict.get("btc_15m_pct"), 0.0)
        btc_1h_now = to_float(regime_dict.get("btc_1h_pct"), 0.0)
        gate_mode_now = str(regime_dict.get("gate_mode") or "OPEN").upper()
        btc_weakening_now = (btc_15m_now <= -0.60) or (btc_1h_now <= -1.00) or (gate_mode_now != "OPEN")
        live_gain_now = ((last_close - entry_ref) / entry_ref * 100.0) if (has_live_price and last_close > 0) else 0.0

        just_armed_bear_trail = False
        if (not t_item.get("bear_weak_trail_armed")) and btc_weakening_now and live_gain_now >= 3.0:
            tight_stop = round_price_sig(max(entry_ref * 1.015, max_high * 0.980))
            t_item["bear_weak_trail_armed"] = True
            t_item["bear_weak_trail_armed_ts_ms"] = max(now_ms, peak_ts_ms)
            t_item["bear_weak_trail_stop"] = max(to_float(t_item.get("bear_weak_trail_stop"), 0.0), tight_stop)
            just_armed_bear_trail = True
            t_pct = round((t_item["bear_weak_trail_stop"] - entry_ref) / entry_ref * 100.0, 1)
            _push_alert(
                (
                    f"🛡️ [BTC 약반등 약화 → 타이트 익절 보호 전환] ${base} ({symbol})\n"
                    f"• 포착금액 {fmt_price(entry_ref)} → 현재 +{live_gain_now:.1f}% (최고 +{max_fav:.1f}%)\n"
                    f"• BTC 하락장 내 재약화(15m {btc_15m_now:+.2f}% / 1H {btc_1h_now:+.2f}%) 감지: 고점 -2.0% · 최소 +1.5% 익절 방어선({fmt_price(t_item['bear_weak_trail_stop'])}, +{t_pct:.1f}%)을 가동합니다. (상승장 전환 시 자동 해제)"
                ),
                (
                    f"🛡️ [BTC Bounce Weakening -> Tight Profit Lock] ${base} ({symbol})\n"
                    f"• Entry {fmt_price(entry_ref)} -> Now +{live_gain_now:.1f}% (Peak +{max_fav:.1f}%)\n"
                    f"• Tight stop active: {fmt_price(t_item['bear_weak_trail_stop'])} (+{t_pct:.1f}%, -2% trail / min +1.5%)"
                ),
            )

        if t_item.get("bear_weak_trail_armed") and not just_armed_bear_trail:
            prev_bt_stop = to_float(t_item.get("bear_weak_trail_stop"), 0.0)
            new_bt_stop = round_price_sig(max(prev_bt_stop, entry_ref * 1.015, max_high * 0.980))
            if new_bt_stop > prev_bt_stop and peak_ts_ms > 0:
                t_item["bear_weak_trail_armed_ts_ms"] = max(
                    int(to_float(t_item.get("bear_weak_trail_armed_ts_ms"), 0)),
                    peak_ts_ms,
                )
            t_item["bear_weak_trail_stop"] = new_bt_stop
            bt_arm_ms = int(to_float(t_item.get("bear_weak_trail_armed_ts_ms"), 0))
            bt_breach_c = 0.0
            bt_tf_lbl = confirm_tf_lbl
            if has_closed_bar and bt_arm_ms > 0:
                bt_after = closed_post_tf[closed_post_tf["close_ts_ms"] > bt_arm_ms]
                bt_hit = bt_after[(bt_after["close"].astype(float) > 0) & (bt_after["close"].astype(float) <= new_bt_stop)]
                if not bt_hit.empty:
                    bt_breach_c = to_float(bt_hit["close"].iloc[0], last_closed_c)
            if bt_breach_c <= 0 and has_live_price and last_close > 0 and last_ts_ms > bt_arm_ms and last_close <= new_bt_stop:
                bt_breach_c = last_close
                bt_tf_lbl = "장중 1m"
            if bt_breach_c > 0:
                return _close_by_defense(
                    bt_breach_c,
                    win_title=f"🛡️ {horizon_tag}[BTC 약반등 약화 타이트 익절 완료]",
                    win_close_type="PROFIT_LOCK",
                    active_stop=new_bt_stop,
                    breach_tf_lbl=bt_tf_lbl,
                    pm_win_extra=pm_win_payload,
                    en_title=f"🛡️ {horizon_en}[BTC Weak-Bounce Tight Take-Profit]",
                )

    # [0단계]: 상위 방어단계 미진입 시 초기 고정 손절선 이탈 감시
    if sl_triggered and sl_trig_price > 0 and not (
        t_item.get("tp1_hit")
        or t_item.get("tp1_be_armed")
        or t_item.get("long_stage1a_armed")
        or t_item.get("long_be_armed")
        or t_item.get("long_lock15_armed")
    ):
        em_lbl = f"비상 하드스탑(-{int(round(LONG_HARD_SL_PCT))}%) 즉시 손절" if sl_is_emergency else ""
        return _build_sl_result(sl_trig_price, sl_basis_override=em_lbl)
    if sl_triggered and sl_trig_price > 0 and sl_is_emergency and not (t_item.get("long_be_armed") or t_item.get("long_lock15_armed")):
        return _build_sl_result(sl_trig_price, sl_basis_override=f"비상 하드스탑(-{int(round(LONG_HARD_SL_PCT))}%) 즉시 손절")

    return {
        "messages": msgs, "message_markups": msg_markups, "sl_record": None, "video_payload": None,
        "pm_win_payload": None, "pm_sl_payload": None,
    }
# === END OF FILE ===
