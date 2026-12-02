import time

from config import (
    SCORE_THRESHOLD,
    FIXED_SL_PCT,
    LONGTERM_SL_PCT,
    ROUNDTRIP_FEE_SLIPPAGE_PCT,
    to_float,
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
    """[가격 교차검증] 거래소 간 티커·액면 단위(1000X 등) 불일치 캔들 원천 제거"""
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
            (ratio_c >= 0.40) & (ratio_c <= 15.0)
            & (ratio_l >= 0.30) & (ratio_h <= 18.0)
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


def evaluate_single_tracked_1m(symbol, t_item, now_ts, tp_params, valid_syms=None):
    """
    [전량 홀딩·고정 손절 철학 + 15m/1H 가격 교차검증 + 시계열 SL/TP 선후 판정 + 스레드 안전 사후기록]
    """
    if t_item.get("tp3_completed") or t_item.get("sl_alerted") or t_item.get("expired_closed") or t_item.get("closed_alerted"):
        return None
    entry_ref = to_float(t_item.get("entry_price"))
    if entry_ref <= 0:
        return None

    is_long = bool(t_item.get("is_long_term") or t_item.get("track_type") == "TRACK_D")
    sl_pct_use = int(round(to_float(t_item.get("sl_pct"), DEFAULT_LONGTERM_SL_PCT if is_long else DEFAULT_FIXED_SL_PCT)))
    trail_drop_pct = 10 if is_long else 4
    trail_mult = 1.0 - (trail_drop_pct / 100.0)
    horizon_tag = "[장기 포지션] " if is_long else ""
    base = symbol.replace("USDT", "")

    # 상장폐지·거래중단 심볼 자동 만료 마감 (무한 API 폴링 및 고스트 활성 포지션 방지)
    if valid_syms and symbol not in valid_syms:
        t_item["expired_closed"] = True
        t_item["closed_alerted"] = True
        t_item["expired_at"] = now_ts
        t_item["last_checked_ts"] = now_ts
        return {
            "messages": [
                f"ℹ️ {horizon_tag}[상장폐지·거래종료 자동 마감] ${base} ({symbol})\n"
                f"• 바이비트 선물 목록에서 제외되어 추적을 만료 마감합니다."
            ],
            "sl_record": None,
            "video_payload": None,
            "pm_win_payload": None,
            "pm_sl_payload": None,
        }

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
            post_1h = df_confirm[df_confirm["timestamp"] >= created_ms]
            post_confirm = post_1h
            if not post_1h.empty:
                p_idx_h = post_1h["high"].idxmax()
                h_1h = to_float(post_1h.loc[p_idx_h, "high"], default=entry_ref)
                if 0.40 <= (h_1h / entry_ref) <= 15.0 and h_1h >= prev_max_h:
                    prev_max_h = h_1h
                    prev_peak_ms = int(to_float(post_1h.loc[p_idx_h, "timestamp"], default=created_ms))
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
            post_15m = df_15m[df_15m["timestamp"] >= created_ms]
            post_confirm = post_15m
            if not post_15m.empty:
                p_idx = post_15m["high"].idxmax()
                h_15m = to_float(post_15m.loc[p_idx, "high"], default=entry_ref)
                if 0.40 <= (h_15m / entry_ref) <= 15.0 and h_15m >= prev_max_h:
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

    # 장기(TRACK_D)는 1H 확정 봉 기준 판정이므로 진입 이후 최신 1H 봉이 유효하면 불필요한 1m API 폴링 생략
    skip_1m_poll = bool(
        is_long
        and hist_last_close > 0
        and hist_last_ts_ms > 0
        and (now_ms - hist_last_ts_ms) <= 3900000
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

    g1 = round(max(6.5, (tp1_p - entry_ref) / entry_ref * 100.0), 1)
    g2 = round(max(12.0, (tp2_p - entry_ref) / entry_ref * 100.0), 1)
    g3 = round(max(19.5, (tp3_p - entry_ref) / entry_ref * 100.0), 1)
    msgs = []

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

    def _build_sl_result(trig_price):
        actual_sl_pct = round(((trig_price - entry_ref) / entry_ref * 100.0) - FEE_SLIPPAGE_PCT, 2)
        t_item["sl_alerted"] = True
        t_item["closed_alerted"] = True
        t_item["sl_at"] = now_ts
        t_item["exit_price"] = trig_price
        t_item["realized_weighted_pct"] = actual_sl_pct
        oi_r_val = to_float(t_item.get("oi_ratio"), 0.0)
        if oi_r_val <= 0 and to_float(t_item.get("turnover_m"), 0.0) > 0:
            oi_r_val = round(to_float(t_item.get("oi_m"), 0.0) / to_float(t_item.get("turnover_m"), 1.0) * 100.0, 1)
        sl_payload = {
            "symbol": symbol, "track_type": t_item.get("track_type", "TRACK_A"),
            "score": int(t_item.get("score", ELITE_SCORE_THRESHOLD)), "entry_price": entry_ref,
            "stop_price": init_stop_p, "sl_trigger_price": trig_price,
            "sl_pct": sl_pct_use, "actual_sl_pct": actual_sl_pct,
            "created_at": created_at, "sl_at": now_ts,
            "hold_minutes": hold_min, "max_high_price": max_high, "max_favorable_pct": max_fav,
            "vol_mult": to_float(t_item.get("vol_mult", 1.0)), "rsi6_15m": to_float(t_item.get("rsi6_15m", 50.0)),
            "oi_m": to_float(t_item.get("oi_m", 0.0)), "oi_ratio": oi_r_val,
            "funding_pct": to_float(t_item.get("funding_pct", 0.0)),
            "change_24h": to_float(t_item.get("change_24h", 0.0)),
            "btc_1h_pct": to_float(t_item.get("btc_1h_pct", 0.0)),
            "reasons": t_item.get("reasons", []),
        }
        sl_basis_txt = "1H 종가 이탈" if is_long else "이탈 확인가"
        msgs.append(
            f"⚠️ {horizon_tag}[손절 기준가 이탈] ${base} ({symbol})\n"
            f"• {sl_basis_txt}: {fmt_price(trig_price)} USDT (손절선 {fmt_price(init_stop_p)}, 실정산 {actual_sl_pct:+.2f}%)\n"
            f"• 진입 후 최고 상승폭: +{max_fav:.1f}% (보유 {hold_min}분)"
        )
        return {
            "messages": msgs,
            "sl_record": (f"{symbol}_{created_at}", sl_payload),
            "video_payload": None,
            "pm_win_payload": None,
            "pm_sl_payload": sl_payload,
        }

    # [시계열 선후 정밀 판정] TP2/TP3 미확정 상태에서 SL 최초 이탈 시점과 이탈가 산출
    sl_triggered = False
    sl_trig_price = 0.0
    sl_first_ts_ms = 0
    if not (t_item.get("tp2_alerted") or t_item.get("tp3_alerted")):
        if is_long:
            if has_closed_bar:
                sl_1h_bars = closed_post_tf[closed_post_tf["close"].astype(float) <= init_stop_p]
                if not sl_1h_bars.empty:
                    sl_triggered = True
                    sl_trig_price = to_float(sl_1h_bars["close"].iloc[0], last_closed_c)
                    sl_first_ts_ms = int(to_float(sl_1h_bars["close_ts_ms"].iloc[0], now_ms))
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

    # TP2 최초 종가 확정 시점 & TP3 최초 터치 시점 계산
    tp2_confirmed = bool(t_item.get("tp2_hit") or t_item.get("tp2_alerted"))
    tp2_confirm_close_ts = int(to_float(t_item.get("tp2_armed_ts_ms"), 0))
    if (not tp2_confirmed) and has_closed_bar:
        tp2_bars = closed_post_tf[closed_post_tf["close"].astype(float) >= tp2_p]
        if not tp2_bars.empty:
            tp2_confirmed = True
            tp2_confirm_close_ts = int(to_float(tp2_bars["close_ts_ms"].iloc[0], now_ms))

    tp3_first_ts_ms = 0
    if max_high >= tp3_p and not t_item.get("tp3_hit"):
        tp3_ts_cands = []
        if post_confirm is not None and not post_confirm.empty:
            tp3_c_bars = post_confirm[post_confirm["high"].astype(float) >= tp3_p]
            if not tp3_c_bars.empty:
                tp3_ts_cands.append(int(to_float(tp3_c_bars["timestamp"].iloc[0], now_ms)))
        if post_1m is not None and not post_1m.empty:
            tp3_1m_bars = post_1m[post_1m["high"].astype(float) >= tp3_p]
            if not tp3_1m_bars.empty:
                tp3_ts_cands.append(int(to_float(tp3_1m_bars["timestamp"].iloc[0], now_ms)))
        if tp3_ts_cands:
            tp3_first_ts_ms = min(tp3_ts_cands)

    # TP2/TP3 미확정 상태에서 SL이 TP2·TP3보다 시간상 먼저 발생했다면 손절 최우선 확정
    if sl_triggered and sl_trig_price > 0 and not (t_item.get("tp2_alerted") or t_item.get("tp3_alerted")):
        sl_before_tp2 = (tp2_confirm_close_ts <= 0) or (sl_first_ts_ms < tp2_confirm_close_ts)
        sl_before_tp3 = (tp3_first_ts_ms <= 0) or (sl_first_ts_ms < tp3_first_ts_ms)
        if sl_before_tp2 and sl_before_tp3:
            return _build_sl_result(sl_trig_price)

    pm_win_payload = None

    # [3차 달성]: 50% 익절 확정 + 잔여 50% 트레일링 최종 익절 완료 시에만 영상 제작
    if max_high >= tp3_p or t_item.get("tp3_hit"):
        for fg in ("tp1_hit", "tp2_hit", "tp3_hit", "tp1_alerted", "tp2_alerted"):
            t_item[fg] = True
        trail3_p = max(tp2_p, max_high * trail_mult)
        stop_p = max(stop_p, trail3_p)
        t_item["stop_price"] = stop_p

        just_armed_tp3 = False
        if not t_item.get("tp3_alerted"):
            t_item["tp3_alerted"] = True
            t_item["tp3_armed_ts_ms"] = max(peak_ts_ms, now_ms)
            just_armed_tp3 = True
            pm_win_payload = _build_pm_win_payload(symbol, t_item, now_ts, max_fav)
            w3 = round(g3 * 0.50, 2)
            tr_pct = round((stop_p - entry_ref) / entry_ref * 100.0, 1)
            msgs.append(
                f"🚀 {horizon_tag}[3차 저항선(TP3) 도달!] ${base} ({symbol})\n"
                f"• 포착금액 {fmt_price(entry_ref)} → 현재 최고 {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                f"• 📊 [3차 익절(비중 50%)]: +{g3:.1f}% 확정 (기여 +{w3:.2f}%)\n"
                f"• 🎯 남은 50% 물량은 바닥 방어선 TP2({fmt_price(tp2_p)}, +{g2:.1f}%) + 고점 대비 -{trail_drop_pct}% 자동 트레일링({fmt_price(stop_p)}, +{tr_pct:.1f}% · {confirm_tf_lbl} 종가 이탈 시 마감)으로 추적합니다!"
            )

        video_payload = None
        tp3_armed_ms = int(to_float(t_item.get("tp3_armed_ts_ms"), default=peak_ts_ms))
        if (not just_armed_tp3) and has_closed_bar and not t_item.get("closed_alerted"):
            tp3_after = closed_post_tf[closed_post_tf["close_ts_ms"] > max(peak_ts_ms, tp3_armed_ms)]
            tp3_breach = tp3_after[
                (tp3_after["close"].astype(float) > 0)
                & (tp3_after["close"].astype(float) <= stop_p)
            ]
            if not tp3_breach.empty:
                breach_c = to_float(tp3_breach["close"].iloc[0], last_closed_c)
                t_item["tp3_completed"] = True
                t_item["trailing_closed"] = True
                t_item["closed_alerted"] = True
                t_item["tp3_at"] = now_ts
                t_item["exit_price"] = breach_c
                exit_g = round((breach_c - entry_ref) / entry_ref * 100.0, 2)
                w3 = round(g3 * 0.50, 2)
                w_rem = round(exit_g * 0.50, 2)
                total_cum = round((w3 + w_rem) - FEE_SLIPPAGE_PCT, 2)
                t_item["realized_weighted_pct"] = total_cum
                msgs.append(
                    f"🎯 {horizon_tag}[3차 저항선 도달 후 잔여 50% 트레일링 스탑({confirm_tf_lbl} 종가) 최종 익절 완료] ${base} ({symbol})\n"
                    f"• 포착금액 {fmt_price(entry_ref)} → 최고가 {fmt_price(max_high)} (+{max_fav:.1f}%) → {confirm_tf_lbl} 종가 마감 {fmt_price(breach_c)} (트레일링선 {fmt_price(stop_p)})\n"
                    f"• 📊 [최종 익절 내역]: 3차(50%) +{g3:.1f}%(+{w3:.2f}%) + 잔여(50%) {exit_g:+.1f}%({w_rem:+.2f}%)\n"
                    f"• 💰 [최종 수익률(결과값)]: {total_cum:+.2f}% 달성 (비중 100% 합산 · 비용반영)"
                )
                if total_cum > 0:
                    video_payload = _make_video_payload("TP3_TRAILING", breach_c, total_cum)
        return {
            "messages": msgs, "sl_record": None, "video_payload": video_payload,
            "pm_win_payload": pm_win_payload, "pm_sl_payload": None,
        }

    # [2차 달성]: TP1 방어선 100% 전량 수익 익절 완료 시에만 영상 제작
    if tp2_confirmed:
        for fg in ("tp1_hit", "tp2_hit", "tp1_alerted"):
            t_item[fg] = True
        stop_p = max(stop_p, tp1_p)
        t_item["stop_price"] = stop_p

        just_armed_tp2 = False
        if not t_item.get("tp2_alerted"):
            t_item["tp2_alerted"] = True
            t_item["tp2_armed_ts_ms"] = tp2_confirm_close_ts if tp2_confirm_close_ts > 0 else now_ms
            just_armed_tp2 = True
            pm_win_payload = _build_pm_win_payload(symbol, t_item, now_ts, max_fav)
            msgs.append(
                f"✅ {horizon_tag}[2차 저항선(TP2) 도달!]\n"
                f"${base} ({symbol})\n"
                f"• 포착금액 {fmt_price(entry_ref)} → 현재 최고 {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                f"• 🛡️ [방어선 상향]: {confirm_tf_lbl} 종가 돌파 확인 완료! 100% 전량 홀딩하며 방어선을 TP1({fmt_price(tp1_p)}, +{g1:.1f}%)로 상향합니다. (이탈 판정: 이후 {confirm_tf_lbl} 종가 기준)"
            )

        video_payload = None
        tp2_armed_ms = int(to_float(t_item.get("tp2_armed_ts_ms"), default=peak_ts_ms))
        if (not just_armed_tp2) and has_closed_bar and not t_item.get("closed_alerted"):
            tp2_after = closed_post_tf[closed_post_tf["close_ts_ms"] > tp2_armed_ms]
            tp2_breach = tp2_after[
                (tp2_after["close"].astype(float) > 0)
                & (tp2_after["close"].astype(float) <= stop_p)
            ]
            if not tp2_breach.empty:
                breach_c = to_float(tp2_breach["close"].iloc[0], last_closed_c)
                t_item["tp3_completed"] = True
                t_item["trailing_closed"] = True
                t_item["closed_alerted"] = True
                t_item["tp3_at"] = now_ts
                t_item["exit_price"] = breach_c
                exit_g = round(((breach_c - entry_ref) / entry_ref * 100.0) - FEE_SLIPPAGE_PCT, 2)
                t_item["realized_weighted_pct"] = exit_g
                msgs.append(
                    f"🔒 {horizon_tag}[100% 전량 수익 익절 완료] ${base} ({symbol})\n"
                    f"• 포착 후 최고 +{max_fav:.1f}% 도달 후 방어선 TP1({fmt_price(stop_p)})을 {confirm_tf_lbl} 종가({fmt_price(breach_c)})로 이탈하여 익절 마감합니다.\n"
                    f"• 💰 [최종 수익률(결과값)]: {exit_g:+.2f}% 달성 (100% 전량 익절 · 비용반영)"
                )
                if exit_g > 0:
                    video_payload = _make_video_payload("TP1_DEFENSE", breach_c, exit_g)
        return {
            "messages": msgs, "sl_record": None, "video_payload": video_payload,
            "pm_win_payload": pm_win_payload, "pm_sl_payload": None,
        }

    # [1차 달성]: 익절·방어선 이동 없이 100% 홀딩 유지 (영상 제작 안 함)
    if max_high >= tp1_p or t_item.get("tp1_hit"):
        t_item["tp1_hit"] = True
        if not t_item.get("tp1_alerted"):
            t_item["tp1_alerted"] = True
            msgs.append(
                f"✅ {horizon_tag}[1차 저항선(TP1) 도달!] ${base} ({symbol})\n"
                f"• 포착금액 {fmt_price(entry_ref)} → 현재 최고 {fmt_price(max_high)} (+{max_fav:.1f}%)\n"
                f"• 📈 100% 전량 홀딩하며 2차 목표가({fmt_price(tp2_p)}) 돌파를 기대합니다."
            )

    # [2차 확정 전]: 고정 손절선 이탈 감시
    if sl_triggered and sl_trig_price > 0:
        return _build_sl_result(sl_trig_price)

    return {
        "messages": msgs, "sl_record": None, "video_payload": None,
        "pm_win_payload": None, "pm_sl_payload": None,
    }
# === END OF FILE ===
