import os, re, json, time, threading
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

import config as cfg
from config import (
    KST,
    ANALYZER_HISTORY_FILE,
    DNA_PROFILE_FILE,
    SCORE_THRESHOLD,
    FIXED_SL_PCT,
    LONGTERM_SL_PCT,
    to_float,
    round_price_sig,
    trim_unclosed_candle,
    normalize_funding_pct,
)
from api import (
    fetch_klines,
    is_stock_or_tradfi_symbol,
    get_market_cap_m,
    fetch_smart_money_ls_ratio,
)

# 3단계 분할 모듈 연동 (외부 참조 호환성 100% 유지)
from track_longterm import (  # noqa: F401
    _calc_rsi,
    _calc_kdj_j,
    _calc_ppo,
    _calc_shifted_vol_ratios,
    _is_healthy_bull_candle,
    _max_healthy_bull_vol_ratio,
    _resample_1d_to_1w,
    _fetch_1d_and_1w,
    _evaluate_weekly_daily_pro_filter,
    _calculate_macro_longterm_tps,
    _evaluate_macro_track_d,
)

try:
    import wave_engine
except Exception:
    wave_engine = None

try:
    import postmortem
except Exception:
    postmortem = None

try:
    import orderflow_shield
except Exception:
    orderflow_shield = None

HISTORY_FILE = ANALYZER_HISTORY_FILE
ELITE_SCORE_THRESHOLD = int(SCORE_THRESHOLD)
REQUIRED_DNA_VERSION = "v4_clean_launchpad"

_ANALYZER_CACHE_LOCK = threading.RLock()
_DNA_FORMULA_CACHE = {"ts": 0.0, "formula": None}
_DYNAMIC_TP_CACHE = {"ts": 0.0, "params": None}


def _calc_robust_atr_pct(df, period=14):
    """
    이상치 1봉 스파이크(상장 첫날 급등 꼬리 등) 오염을 방어하는 Robust ATR(%).
    - True Range(%) 최근 period봉에서 중앙값 기준 cap = max(med * 2.0, med + 1.5)로 클리핑 후 평균 산출.
    - df가 None/빈 상태이거나 len(df) < 5이면 None 반환.
    """
    if df is None or getattr(df, "empty", True) or len(df) < 5:
        return None
    try:
        highs = df["high"].astype(float)
        lows = df["low"].astype(float)
        closes = df["close"].astype(float)
        prev_c = closes.shift(1).fillna(closes)
        tr = pd.concat(
            [highs - lows, (highs - prev_c).abs(), (lows - prev_c).abs()],
            axis=1,
        ).max(axis=1)
        denom = prev_c.where(prev_c > 0.0, closes).replace(0.0, np.nan)
        tr_pct = ((tr / denom) * 100.0).replace([np.inf, -np.inf], np.nan).dropna()
        win = tr_pct.tail(max(4, int(period)))
        if len(win) < 4:
            return None
        med = float(win.median())
        if not np.isfinite(med):
            return None
        if med > 0.0:
            cap = max(med * 2.0, med + 1.5)
            clipped = win.clip(upper=cap)
        else:
            clipped = win
        val = float(clipped.mean())
        if not np.isfinite(val) or val <= 0.0:
            return None
        return round(val, 2)
    except Exception:
        return None


def _calc_p75_tr_pct(df, lookback=72):
    """신규 상장 코인(df_1d < 5봉) 전용 대체 바닥선: 최근 lookback봉 True Range(%) 75 백분위수."""
    if df is None or getattr(df, "empty", True) or len(df) < 12:
        return None
    try:
        highs = df["high"].astype(float)
        lows = df["low"].astype(float)
        closes = df["close"].astype(float)
        prev_c = closes.shift(1).fillna(closes)
        tr = pd.concat(
            [highs - lows, (highs - prev_c).abs(), (lows - prev_c).abs()],
            axis=1,
        ).max(axis=1)
        denom = prev_c.where(prev_c > 0.0, closes).replace(0.0, np.nan)
        tr_pct = ((tr / denom) * 100.0).replace([np.inf, -np.inf], np.nan).dropna()
        win = tr_pct.tail(max(12, int(lookback)))
        if len(win) < 12:
            return None
        q75 = float(win.quantile(0.75))
        if not np.isfinite(q75) or q75 <= 0.0:
            return None
        return round(q75, 2)
    except Exception:
        return None


def _compute_adaptive_trailing_callback(is_long, df_1h, df_1d=None, df_4h=None, market_cap_m=0.0):
    """
    트레일링 콜백 산출 (추가 API 호출 0회 · 3모드 우선순위):
    1) ENABLE_ADAPTIVE_TRAILING_CALLBACK == True:
       - 종목별 연속 동적 콜백 (단기 7.0~11.5% / 장기 12.0~18.0%, 0.5% 단위)
    2) ENABLE_3TIER_FIXED_CALLBACK == True (현재 12월 말까지 기본 운용):
       - 장기(Track D): 18.5% 고정
       - 단기 저변동 대형주(시총 >= 500M USDT AND 실효 1H ATR <= 2.5%): 8.5% 고정
       - 그 외 일반 단기: 11.5% 고정
    3) 둘 다 False: 레거시 2단 고정 (단기 10.0% / 장기 15.0%)
    """
    step = max(0.1, float(getattr(cfg, "ADAPTIVE_CB_STEP_PCT", 0.5)))

    def _round_step(val, lo, hi):
        clamped = float(np.clip(val, lo, hi))
        snapped = round(clamped / step) * step
        return round(float(np.clip(snapped, lo, hi)), 1)

    def _calc_eff_1h_vol():
        atr_1h = _calc_robust_atr_pct(df_1h, 14)
        atr_1d = _calc_robust_atr_pct(df_1d, 14)
        div_1d = max(0.5, float(getattr(cfg, "ADAPTIVE_SHORT_1D_DIVISOR", 3.0)))
        if atr_1d is not None and atr_1d > 0.0:
            floor_1h = atr_1d / div_1d
            return max(atr_1h or 0.0, floor_1h), atr_1h, atr_1d, floor_1h, None
        p75_1h = _calc_p75_tr_pct(df_1h, 72)
        if atr_1h is None and p75_1h is None:
            return None, None, None, None, None
        return max(atr_1h or 0.0, p75_1h or 0.0), atr_1h, None, None, p75_1h

    enable_adaptive = bool(getattr(cfg, "ENABLE_ADAPTIVE_TRAILING_CALLBACK", False))
    enable_3tier = bool(getattr(cfg, "ENABLE_3TIER_FIXED_CALLBACK", True))

    if is_long:
        long_def = float(getattr(cfg, "LONG_TRAILING_CALLBACK_PCT", 15.0))
        enable_long = bool(getattr(cfg, "ENABLE_ADAPTIVE_LONG_CALLBACK", True))
        if enable_adaptive and enable_long:
            atr_1d = _calc_robust_atr_pct(df_1d, 14)
            atr_4h = _calc_robust_atr_pct(df_4h, 14)
            if atr_1d is None and atr_4h is None:
                return (long_def, f"기본폴백 {long_def:g}%")
            mult_4h = float(getattr(cfg, "ADAPTIVE_LONG_4H_MULT", 2.0))
            mult_long = float(getattr(cfg, "ADAPTIVE_LONG_ATR_MULT", 1.8))
            lo_long = float(getattr(cfg, "ADAPTIVE_LONG_CB_MIN_PCT", 12.0))
            hi_long = float(getattr(cfg, "ADAPTIVE_LONG_CB_MAX_PCT", 18.0))
            eff_1d = max(atr_1d or 0.0, (atr_4h or 0.0) * mult_4h)
            cb = _round_step(eff_1d * mult_long, lo_long, hi_long)
            d_s = f"{atr_1d:.1f}%" if atr_1d is not None else "-"
            h4_s = f"{atr_4h:.1f}%" if atr_4h is not None else "-"
            return (cb, f"1D ATR {d_s} · 4H {h4_s} -> {cb:g}%")
        if enable_3tier:
            long_3t = round(float(getattr(cfg, "FIXED_LONG_CB_PCT", 18.5)), 1)
            return (long_3t, f"3단 고정 장기 -> {long_3t:g}%")
        return (long_def, f"고정 {long_def:g}%")

    short_def = float(getattr(cfg, "SHORT_TRAILING_CALLBACK_PCT", 10.0))
    eff_1h, atr_1h, atr_1d, floor_1h, p75_1h = _calc_eff_1h_vol()
    div_1d = max(0.5, float(getattr(cfg, "ADAPTIVE_SHORT_1D_DIVISOR", 3.0)))

    if enable_adaptive:
        mult_short = float(getattr(cfg, "ADAPTIVE_SHORT_ATR_MULT", 3.0))
        lo_short = float(getattr(cfg, "ADAPTIVE_SHORT_CB_MIN_PCT", 7.0))
        hi_short = float(getattr(cfg, "ADAPTIVE_SHORT_CB_MAX_PCT", 11.5))
        if eff_1h is None:
            return (short_def, f"기본폴백 {short_def:g}%")
        cb = _round_step(eff_1h * mult_short, lo_short, hi_short)
        if atr_1d is not None and floor_1h is not None:
            h1_val = atr_1h if atr_1h is not None else 0.0
            return (cb, f"1H {h1_val:.1f}% · 1D체급 {atr_1d:.1f}%(÷{div_1d:g}={floor_1h:.1f}%) -> {cb:g}%")
        return (cb, f"신규상장 1H {atr_1h or 0.0:.1f}% · 72h-p75 {p75_1h or 0.0:.1f}% -> {cb:g}%")

    if enable_3tier:
        low_cb = round(float(getattr(cfg, "FIXED_SHORT_LOW_VOL_LARGE_CAP_CB_PCT", 8.5)), 1)
        norm_cb = round(float(getattr(cfg, "FIXED_SHORT_NORMAL_CB_PCT", 11.5)), 1)
        min_mc = float(getattr(cfg, "LARGE_CAP_MIN_MC_M", 500.0))
        max_vol = float(getattr(cfg, "LOW_VOL_MAX_EFF_1H_ATR_PCT", 2.5))
        mc_val = to_float(market_cap_m, 0.0)
        eff_1h_cmp = round(eff_1h, 4) if eff_1h is not None else None
        vol_s = f"{round(eff_1h, 2):g}%" if eff_1h is not None else "미확인"
        mc_s = f"{mc_val:.0f}M" if mc_val > 0.0 else "미확인"
        if mc_val >= min_mc and (eff_1h_cmp is not None) and (eff_1h_cmp <= max_vol):
            return (
                low_cb,
                f"저변동 대형주(시총 {mc_s}≥{min_mc:g}M · 변동 {vol_s}≤{max_vol:g}%) -> {low_cb:g}%",
            )
        if mc_val >= min_mc and (eff_1h_cmp is not None) and (eff_1h_cmp > max_vol):
            return (
                norm_cb,
                f"대형주 고변동(시총 {mc_s} · 변동 {vol_s}>{max_vol:g}%) -> 일반 단기 {norm_cb:g}%",
            )
        return (
            norm_cb,
            f"일반 단기(시총 {mc_s} · 변동 {vol_s}) -> {norm_cb:g}%",
        )

    return (short_def, f"고정 {short_def:g}%")


def _safe_get_market_cap_m(symbol_or_base, allow_on_demand=False, turnover_m=0.0):
    """api.get_market_cap_m 안전 래퍼 (온디맨드 조회 및 중복 티커 중립화 연동)"""
    try:
        return to_float(
            get_market_cap_m(symbol_or_base, allow_on_demand=allow_on_demand, turnover_m=turnover_m),
            0.0,
        )
    except TypeError:
        try:
            return to_float(get_market_cap_m(symbol_or_base, allow_on_demand=allow_on_demand), 0.0)
        except Exception:
            return 0.0
    except Exception:
        return 0.0


def _load_active_top5_dna_formula(macro_regime="BTC_NEUTRAL_MACRO"):
    """스레드 안전 top5_dna_profile.json 로더 (레짐별 BEAR_DNA/BULL_DNA 우선 로드 + LEGACY_CLEAN 폴백 · >=5건 표본 시 활성)"""
    regime_u = str(macro_regime or "BTC_NEUTRAL_MACRO").upper()
    reg_key = "BEAR" if regime_u == "BTC_BEAR_MACRO" else "BULL"
    now = time.time()
    with _ANALYZER_CACHE_LOCK:
        cached = _DNA_FORMULA_CACHE.get(reg_key)
        if isinstance(cached, dict) and (now - to_float(cached.get("ts"), 0.0)) < 600:
            return cached.get("formula")

    def _is_valid_formula(cand_obj):
        return bool(
            isinstance(cand_obj, dict)
            and cand_obj.get("enabled")
            and str(cand_obj.get("dna_version") or "") == REQUIRED_DNA_VERSION
            and int(to_float(cand_obj.get("sample_count"), 0)) >= 5
        )

    formula = None
    if os.path.exists(DNA_PROFILE_FILE):
        try:
            with open(DNA_PROFILE_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                reg_formulas = raw.get("regime_formulas")
                cand = None
                if isinstance(reg_formulas, dict):
                    primary = reg_formulas.get(f"{reg_key}_DNA") or reg_formulas.get(reg_key)
                    if _is_valid_formula(primary):
                        cand = primary
                    else:
                        # 하락장에서 BULL_DNA 교차 폴백 차단 (TRACK_H 자체는 활성 유지)
                        fb_order = ("NEUTRAL_DNA", "LEGACY_CLEAN") if reg_key == "BEAR" else ("NEUTRAL_DNA", "LEGACY_CLEAN", "BEAR_DNA")
                        for fb_key in fb_order:
                            fb = reg_formulas.get(fb_key)
                            if _is_valid_formula(fb):
                                cand = fb
                                break
                if not _is_valid_formula(cand):
                    af = raw.get("active_dna_formula")
                    if _is_valid_formula(af):
                        af_reg = str(af.get("btc_regime") or "").upper()
                        if af_reg in ("", reg_key, "LEGACY_CLEAN", "NEUTRAL", "BTC_NEUTRAL_MACRO"):
                            cand = af
                if _is_valid_formula(cand):
                    formula = cand
        except Exception:
            pass

    with _ANALYZER_CACHE_LOCK:
        _DNA_FORMULA_CACHE[reg_key] = {"ts": now, "formula": formula}
    return formula


def get_dynamic_tp_params(macro_regime=None):
    """스레드 안전 자체 포착 MFE 기반 백업 TP 파라미터 로드 (TP1 >= 7.5% 손익비 하한 · 레짐 분리 우선 지원)"""
    reg_key = "ALL"
    if macro_regime:
        reg_u = str(macro_regime).upper()
        reg_key = "BEAR" if "BEAR" in reg_u else "BULL"

    now = time.time()
    file_mtime = os.path.getmtime(HISTORY_FILE) if os.path.exists(HISTORY_FILE) else -1.0
    cache_key = f"{reg_key}:{HISTORY_FILE}"
    with _ANALYZER_CACHE_LOCK:
        cached = _DYNAMIC_TP_CACHE.get(cache_key)
        if (
            isinstance(cached, dict)
            and cached.get("params") is not None
            and cached.get("mtime") == file_mtime
            and (now - to_float(cached.get("ts"), 0.0)) < 600
        ):
            return dict(cached["params"])

    tp1_floor = float(getattr(cfg, "TP1_LEARNED_MIN_PCT", 7.5))
    default_params = {"tp1_min_pct": max(7.8, tp1_floor), "tp2_min_pct": 14.0, "tp3_min_pct": 21.5}
    res_params = default_params
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                learned = raw.get("dynamic_tp_tuning") or raw.get("learned_tp_params") or {}
                if isinstance(learned, dict):
                    src_tp = learned
                    by_reg = learned.get("by_regime")
                    if reg_key in ("BEAR", "BULL") and isinstance(by_reg, dict):
                        reg_obj = by_reg.get(reg_key)
                        if isinstance(reg_obj, dict) and int(to_float(reg_obj.get("sample_count"), 0)) >= 15:
                            src_tp = reg_obj
                    p1 = float(np.clip(to_float(src_tp.get("tp1_min_pct"), 7.8), tp1_floor, 9.8))
                    p2 = float(np.clip(to_float(src_tp.get("tp2_min_pct"), 14.0), max(p1 + 4.5, 12.0), 17.0))
                    p3 = float(np.clip(to_float(src_tp.get("tp3_min_pct"), 21.5), max(p2 + 5.5, 19.0), 28.0))
                    res_params = {"tp1_min_pct": round(p1, 1), "tp2_min_pct": round(p2, 1), "tp3_min_pct": round(p3, 1)}
        except Exception:
            pass

    with _ANALYZER_CACHE_LOCK:
        _DYNAMIC_TP_CACHE[cache_key] = {"ts": now, "mtime": file_mtime, "params": dict(res_params)}
    return res_params


def _get_session_adjustment():
    """시간대별 감점 비활성화 — 전 시간대 동일 기준 선행 포착."""
    return 0, ""


def _evaluate_oi_quadrant(price, oi_m, oi_snapshot_prev):
    """코인 수량 정규화 OI × 가격 델타 4분면 (Q1 +2~+4점 / Q2 보수적 TP / Q3 진입 차단)"""
    res = {"quadrant": "NEUTRAL", "bonus": 0, "block": False, "squeeze_warn": False, "note": "", "doi_qty_pct": 0.0}
    if not isinstance(oi_snapshot_prev, dict):
        return res
    p_prev = to_float(oi_snapshot_prev.get("price"), 0.0)
    oi_prev = to_float(oi_snapshot_prev.get("oi_m"), 0.0)
    if p_prev <= 0 or oi_prev <= 0 or price <= 0 or oi_m <= 0:
        return res

    dp_pct = ((price - p_prev) / p_prev) * 100.0
    oi_qty_now = oi_m / max(price, 1e-12)
    oi_qty_prev = oi_prev / max(p_prev, 1e-12)
    doi_pct = ((oi_qty_now - oi_qty_prev) / oi_qty_prev) * 100.0
    res["doi_qty_pct"] = round(doi_pct, 2)

    if dp_pct <= -0.5 and doi_pct >= 2.5:
        res.update({"quadrant": "Q3", "block": True, "note": f"숏세력 유입 차단(가격 {dp_pct:+.1f}%, OI수량 {doi_pct:+.1f}%)"})
        return res

    if dp_pct >= 0.4 and doi_pct >= 2.0:
        bonus = 4 if doi_pct >= 5.0 else 2
        res.update({
            "quadrant": "Q1",
            "bonus": bonus,
            "note": f"[건전한 롱 매집] OI수량 {doi_pct:+.1f}% 동반 상승(+{bonus}점)",
        })
        return res

    if dp_pct >= 1.0 and doi_pct <= -2.5:
        res.update({
            "quadrant": "Q2",
            "squeeze_warn": True,
            "note": f"[숏스퀴즈 주의] OI수량 {doi_pct:+.1f}% 감소 반등(TP1·2 보수적 하향)",
        })
        return res

    if dp_pct <= -0.5 and doi_pct <= -2.0:
        res.update({"quadrant": "Q4", "note": f"롱 청산 매물 소화(OI수량 {doi_pct:+.1f}%)"})
        return res

    return res


def _check_true_box_breakout(df_15m, atr14_15m, bb_width_pct):
    """
    [Tier 2-3] 최장 진성 박스 다중 검증 가점 (60/48/36/24봉 최장 유효 박스 탐색):
    - 박스 높이 <= 6.0 * ATR(14)
    - 고가가 박스 상단(box_hi - 0.3 * ATR) 터치 >= 3회 (연속봉 1회 병합)
    - 종가가 상단 1/3 <-> 하단 1/3 사이를 >= 3회 왕복(swings >= 3)
    - 최근 BB(20) 폭 하위 15% 이내 OR 현재 돌파봉 거래량 >= 박스 평균 1.5배
    """
    if df_15m is None or getattr(df_15m, "empty", True) or atr14_15m <= 0.0 or len(df_15m) < 25:
        return False, ""
    try:
        if bb_width_pct is not None and len(bb_width_pct) >= 10:
            bbw_ref = bb_width_pct.iloc[-min(len(bb_width_pct), 120):].astype(float)
            bbw_p15 = float(np.percentile(bbw_ref.values, 15))
            bbw_rec_min = to_float(bb_width_pct.iloc[-5:-1].min(), 999.0) if len(bb_width_pct) >= 6 else to_float(bb_width_pct.iloc[-1], 999.0)
            bbw_squeeze_ok = bool(bbw_rec_min <= bbw_p15)
        else:
            bbw_squeeze_ok = False

        curr_vol = to_float(df_15m["volume"].iloc[-1], 0.0)
        for win in (60, 48, 36, 24):
            if len(df_15m) < win + 1:
                continue
            box_df = df_15m.iloc[-win - 1 : -1]
            b_h = box_df["high"].astype(float).values
            b_l = box_df["low"].astype(float).values
            b_c = box_df["close"].astype(float).values
            b_v = box_df["volume"].astype(float).fillna(0.0).values
            box_hi = float(np.max(b_h))
            box_lo = float(np.min(b_l))
            span = box_hi - box_lo
            if span <= 0.0 or span > 6.0 * atr14_15m:
                continue

            top_thresh = box_hi - 0.3 * atr14_15m
            top_touches = 0
            in_touch = False
            for hv in b_h:
                if hv >= top_thresh:
                    if not in_touch:
                        top_touches += 1
                        in_touch = True
                else:
                    in_touch = False
            if top_touches < 3:
                continue

            up_third = box_lo + span * (2.0 / 3.0)
            lo_third = box_lo + span * (1.0 / 3.0)
            last_zone = 0
            swings = 0
            for cv in b_c:
                if cv >= up_third:
                    if last_zone == -1:
                        swings += 1
                    last_zone = 1
                elif cv <= lo_third:
                    if last_zone == 1:
                        swings += 1
                    last_zone = -1
            if swings < 3:
                continue

            box_avg_vol = float(np.mean(b_v)) if len(b_v) > 0 else 0.0
            vol_break_ok = bool(box_avg_vol > 0.0 and curr_vol >= box_avg_vol * 1.5)
            if bbw_squeeze_ok or vol_break_ok:
                return True, f"진성 박스({win}봉·{top_touches}터치·{swings}왕복)"
    except Exception:
        return False, ""
    return False, ""


def _check_stealth_accum(df_15m, atr14_15m, oi_q, vol_ratios):
    """
    [Tier 2-4] 0-API 사전 횡보 스텔스 매집 가점:
    - 돌파 봉(iloc[-1])을 제외한 직전 2시간(iloc[-9:-1]) 횡보(순변동 <= 1.5%, 폭 <= 2.2 ATR)
    - AND (OI Q1 코인수량 +3.0%+ OR 직전 횡보 거래량 배수 >= 2.5배)
    """
    if df_15m is None or getattr(df_15m, "empty", True) or len(df_15m) < 10 or atr14_15m <= 0.0:
        return False, ""
    try:
        pre_win = df_15m.iloc[-9:-1]
        if len(pre_win) < 6:
            return False, ""
        pre_open0 = to_float(pre_win["open"].iloc[0], 0.0)
        pre_close_last = to_float(pre_win["close"].iloc[-1], 0.0)
        if pre_open0 <= 0.0:
            return False, ""
        pre_net_chg_pct = abs(pre_close_last - pre_open0) / max(pre_open0, 1e-8) * 100.0
        pre_span_atr = (to_float(pre_win["high"].max(), 0.0) - to_float(pre_win["low"].min(), 0.0)) / max(atr14_15m, 1e-12)
        if pre_net_chg_pct > 1.5 or pre_span_atr > 2.2:
            return False, ""

        oi_stealth = bool(
            isinstance(oi_q, dict)
            and oi_q.get("quadrant") == "Q1"
            and to_float(oi_q.get("doi_qty_pct"), 0.0) >= 3.0
        )
        vr_pre_max = to_float(vol_ratios.iloc[-9:-1].max(), 0.0) if (vol_ratios is not None and len(vol_ratios) >= 9) else 0.0
        vol_stealth = bool(vr_pre_max >= 2.5)
        if oi_stealth or vol_stealth:
            return True, "횡보 속 스텔스 OI/거래 선행 매집"
    except Exception:
        return False, ""
    return False, ""


def _evaluate_supply_overlay(symbol, oi_m, turnover_m, market_cap_m, ls_info=None):
    """
    [전 전략 공통 수급 오버레이 (-6 ~ +5점 캡)]
    1) Bybit 단일 스케일 보정 OI/시총(화약고 압축도) & 거래대금/시총(회전율) 가산
    2) Binance · Gate.io · Bitget 통합 스마트머니(고래 S) vs 개미(T) 롱숏 괴리 가감점
    """
    out = {
        "score_adj": 0,
        "market_cap_m": round(to_float(market_cap_m, 0.0), 2),
        "oi_mc_pct": 0.0,
        "turn_mc_pct": 0.0,
        "ls_source": "NONE",
        "top_ls": 0.0,
        "retail_ls": 0.0,
        "ls_divergence": 0.0,
        "reasons": [],
    }

    adj = 0
    mc_m = to_float(market_cap_m, 0.0)

    if mc_m >= 1.0:
        oi_mc_pct = round((to_float(oi_m, 0.0) / mc_m) * 100.0, 1)
        turn_mc_pct = round((to_float(turnover_m, 0.0) / mc_m) * 100.0, 1)
        out["oi_mc_pct"] = oi_mc_pct
        out["turn_mc_pct"] = turn_mc_pct

        if oi_mc_pct >= 15.0:
            adj += 3
            out["reasons"].append(f"Bybit OI/시총 {oi_mc_pct:.1f}% 고압 화약고 압축(+3점)")
        elif oi_mc_pct >= 8.0:
            adj += 2
            out["reasons"].append(f"Bybit OI/시총 {oi_mc_pct:.1f}% 레버리지 축적(+2점)")

        if turn_mc_pct >= 25.0 and oi_mc_pct >= 6.0:
            adj += 1

    ls = ls_info if isinstance(ls_info, dict) else {}
    src = str(ls.get("source") or "NONE").upper()
    s_val = to_float(ls.get("top_ls"), 0.0)
    t_val = to_float(ls.get("retail_ls"), 0.0)
    div = to_float(ls.get("divergence"), 0.0)
    if div <= 0 and s_val > 0 and t_val > 0:
        div = round(s_val / max(t_val, 0.05), 2)

    out["ls_source"] = src
    out["top_ls"] = round(s_val, 2)
    out["retail_ls"] = round(t_val, 2)
    out["ls_divergence"] = round(div, 2)

    src_lbl = {"BINANCE": "BN", "GATE": "GATE", "BITGET": "BG", "BYBIT": "BYBIT", "OKX": "OKX"}.get(src, src)

    if src in ("BINANCE", "GATE", "BITGET") and s_val > 0 and t_val > 0:
        if s_val >= 1.50 and t_val <= 1.05 and div >= 1.60:
            adj += 3
            out["reasons"].append(f"[{src_lbl}] 고래 롱({s_val:.2f}) vs 개미 숏({t_val:.2f}) 괴리 {div:.2f}배(+3점)")
        elif s_val >= 1.30 and div >= 1.35:
            adj += 2
            out["reasons"].append(f"[{src_lbl}] 스마트머니 롱 우위(고래 {s_val:.2f} / 개미 {t_val:.2f}, +2점)")
        elif (s_val <= 1.05 and t_val >= 2.20) or (s_val < 0.90 and t_val >= 1.80) or (t_val >= 3.00 and div <= 0.65):
            adj -= 5
            out["reasons"].append(f"⚠️ [{src_lbl}] 개미 롱 쏠림 함정 경계(고래 {s_val:.2f} vs 개미 {t_val:.2f}, -5점)")
        elif s_val <= 1.10 and t_val >= 2.10 and div <= 0.60:
            adj -= 3
            out["reasons"].append(f"⚠️ [{src_lbl}] 고래 관망·개미 롱 편중(고래 {s_val:.2f} vs 개미 {t_val:.2f}, -3점)")
    elif src in ("BINANCE", "GATE", "BITGET", "BYBIT", "OKX") and t_val > 0:
        if t_val <= 0.75:
            adj += 2
            out["reasons"].append(f"[{src_lbl}] 리테일 숏 쏠림(L/S {t_val:.2f}, +2점)")
        elif t_val >= 3.30:
            adj -= 4
            out["reasons"].append(f"⚠️ [{src_lbl}] 리테일 극단 롱 쏠림(L/S {t_val:.2f}, -4점)")
        elif t_val >= 2.50:
            adj -= 2
            out["reasons"].append(f"⚠️ [{src_lbl}] 리테일 롱 과밀 경계(L/S {t_val:.2f}, -2점)")

    out["score_adj"] = int(np.clip(adj, -6, 5))
    return out


def _calc_ttm_squeeze_and_cvd(df_15m):
    closes = df_15m["close"].astype(float)
    highs = df_15m["high"].astype(float)
    lows = df_15m["low"].astype(float)
    vols = df_15m["volume"].astype(float).fillna(0.0)

    ma20 = closes.rolling(20, min_periods=5).mean()
    std20 = closes.rolling(20, min_periods=5).std().fillna(0.0)
    bb_upper = ma20 + (2.0 * std20)
    bb_lower = ma20 - (2.0 * std20)

    tr = pd.concat([
        highs - lows,
        (highs - closes.shift(1)).abs(),
        (lows - closes.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=5).mean().fillna(0.0)
    kc_upper = ma20 + (1.5 * atr20)
    kc_lower = ma20 - (1.5 * atr20)

    squeeze_on = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    squeeze_bars = int(squeeze_on.iloc[-9:-1].sum()) if len(squeeze_on) >= 10 else 0
    was_squeezed = bool(squeeze_bars > 0)
    curr_squeezed = bool(squeeze_on.iloc[-1]) if len(squeeze_on) >= 1 else False
    mom_up = to_float(closes.iloc[-1]) > to_float(ma20.iloc[-1]) and to_float(closes.iloc[-1]) > to_float(closes.iloc[-3])
    ttm_fired = bool(was_squeezed and (not curr_squeezed) and mom_up)

    bar_range = (highs - lows).replace(0, np.nan)
    clv = (((closes - lows) - (highs - closes)) / bar_range).clip(-1.0, 1.0).fillna(0.0)
    bar_delta = clv * vols
    cvd = bar_delta.cumsum()
    cvd_ma10 = cvd.rolling(10, min_periods=3).mean()

    recent_delta_sum = to_float(bar_delta.iloc[-3:].sum(), 0.0)
    curr_bar_delta = to_float(bar_delta.iloc[-1], 0.0)
    cvd_breakout = to_float(cvd.iloc[-1]) >= to_float(cvd.iloc[-12:-1].max(), -1e18)
    cvd_absorption = bool((to_float(cvd.iloc[-1]) > to_float(cvd_ma10.iloc[-1])) and (recent_delta_sum > 0) and cvd_breakout)

    return ttm_fired, was_squeezed, cvd_absorption, recent_delta_sum, curr_bar_delta, squeeze_bars


def _calc_adx14(df_15m):
    """15m ADX(14) + DI+ / DI- 추세 점화 여부 산출 (횡보 휩쏘 제거용)"""
    if df_15m is None or df_15m.empty or len(df_15m) < 20:
        return 0.0, 0.0, 0.0
    h = df_15m["high"].astype(float)
    l = df_15m["low"].astype(float)
    c = df_15m["close"].astype(float)
    up_move = h.diff()
    down_move = -l.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    tr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().replace(0, np.nan)
    di_plus = ((plus_dm.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean() / tr14) * 100.0).fillna(0.0)
    di_minus = ((minus_dm.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean() / tr14) * 100.0).fillna(0.0)
    di_sum = (di_plus + di_minus).replace(0, np.nan)
    dx = (((di_plus - di_minus).abs() / di_sum) * 100.0).fillna(0.0)
    adx = dx.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().fillna(0.0)
    return to_float(adx.iloc[-1], 0.0), to_float(di_plus.iloc[-1], 0.0), to_float(di_minus.iloc[-1], 0.0)


def _calc_1h_air_pocket_ok(df_1h, price, lookback=168, upper_pct=6.0, max_overhead_share=0.25):
    """Track B 상방 매물대 공백(Air Pocket): 직전 1H 매물대 중 price~+6% 구간 거래량 비중 25% 이하 검증"""
    if df_1h is None or df_1h.empty or len(df_1h) < 30 or price <= 0:
        return True
    win = df_1h.iloc[-min(len(df_1h), int(lookback)):]
    h = win["high"].astype(float)
    l = win["low"].astype(float)
    c = win["close"].astype(float)
    v = win["volume"].astype(float).fillna(0.0)
    lo_p = to_float(l.min(), price * 0.8)
    hi_p = to_float(h.max(), price * 1.2)
    tot_v = float(v.sum())
    if tot_v <= 0 or hi_p <= lo_p:
        return True
    tp = ((h + l + c) / 3.0).values
    hist_v, bin_edges = np.histogram(tp, bins=40, range=(lo_p, hi_p), weights=v.values)
    upper_bound = price * (1.0 + upper_pct / 100.0)
    overhead_v = 0.0
    for b_idx, bv in enumerate(hist_v):
        b_lo = float(bin_edges[b_idx])
        b_hi = float(bin_edges[b_idx + 1])
        width = max(b_hi - b_lo, 1e-12)
        overlap = max(0.0, min(b_hi, upper_bound) - max(b_lo, price))
        if overlap > 0.0:
            overhead_v += float(bv) * (overlap / width)
    return (overhead_v / tot_v) <= max_overhead_share


def _calc_alt_btc_rs_and_beta(df_1h, btc_df_1h):
    """Track F ALT/BTC 합성 비율 차트 돌파 및 하방 베타(<0.55) 산출 (길이 불일치·0나눗셈·누락 안전 폴백)"""
    out = {"has_btc_ref": False, "ratio_break_ok": True, "downside_beta_ok": True, "downside_beta": 0.0}
    if df_1h is None or not isinstance(df_1h, pd.DataFrame) or df_1h.empty or len(df_1h) < 20:
        return out
    if btc_df_1h is None or not isinstance(btc_df_1h, pd.DataFrame) or btc_df_1h.empty or len(btc_df_1h) < 20:
        return out

    try:
        alt_sub = df_1h[["close"]].copy()
        btc_sub = btc_df_1h[["close"]].copy()
        if "timestamp" in df_1h.columns and "timestamp" in btc_df_1h.columns:
            m = pd.merge(
                df_1h[["timestamp", "close"]].rename(columns={"close": "alt_c"}),
                btc_df_1h[["timestamp", "close"]].rename(columns={"close": "btc_c"}),
                on="timestamp",
                how="inner",
            ).sort_values("timestamp")
            if len(m) >= 20:
                alt_c = m["alt_c"].astype(float).reset_index(drop=True)
                btc_c = m["btc_c"].astype(float).reset_index(drop=True)
            else:
                n_c = min(len(alt_sub), len(btc_sub))
                alt_c = alt_sub["close"].astype(float).iloc[-n_c:].reset_index(drop=True)
                btc_c = btc_sub["close"].astype(float).iloc[-n_c:].reset_index(drop=True)
        else:
            n_c = min(len(alt_sub), len(btc_sub))
            alt_c = alt_sub["close"].astype(float).iloc[-n_c:].reset_index(drop=True)
            btc_c = btc_sub["close"].astype(float).iloc[-n_c:].reset_index(drop=True)

        valid = (alt_c > 0.0) & (btc_c > 0.0) & np.isfinite(alt_c) & np.isfinite(btc_c)
        alt_c = alt_c[valid].reset_index(drop=True)
        btc_c = btc_c[valid].reset_index(drop=True)
        if len(alt_c) < 20:
            return out

        out["has_btc_ref"] = True
        rs_line = (alt_c / btc_c).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
        if len(rs_line) < 20:
            return out
        rs_ma20 = rs_line.rolling(20, min_periods=5).mean()
        hi_look = min(len(rs_line), 25)
        prior_rs_hi = to_float(rs_line.iloc[-hi_look:-1].max(), 0.0) if hi_look >= 2 else to_float(rs_line.iloc[-1], 0.0)
        ratio_break_ok = bool(
            to_float(rs_line.iloc[-1], 0.0) > to_float(rs_ma20.iloc[-1], 0.0)
            and to_float(rs_line.iloc[-1], 0.0) >= prior_rs_hi * 0.995
        )

        alt_ret = alt_c.pct_change().replace([np.inf, -np.inf], np.nan).iloc[-min(len(alt_c) - 1, 48):]
        btc_ret = btc_c.pct_change().replace([np.inf, -np.inf], np.nan).iloc[-min(len(btc_c) - 1, 48):]
        ret_df = pd.DataFrame({"alt": alt_ret.values, "btc": btc_ret.values}).dropna()
        down_df = ret_df[ret_df["btc"] < -0.0015]
        downside_beta = 0.0
        downside_beta_ok = True
        if len(down_df) >= 3:
            b_arr = down_df["btc"].values.astype(float)
            a_arr = down_df["alt"].values.astype(float)
            denom = float(np.sum(b_arr * b_arr))
            if denom > 1e-10:
                downside_beta = float(np.sum(a_arr * b_arr)) / denom
                downside_beta_ok = bool(downside_beta < 0.55)
        elif len(down_df) == 2:
            m_btc = float(down_df["btc"].mean())
            if abs(m_btc) > 1e-8:
                downside_beta = float(down_df["alt"].mean()) / m_btc
                downside_beta_ok = bool(downside_beta < 0.55)

        out["ratio_break_ok"] = ratio_break_ok
        out["downside_beta_ok"] = downside_beta_ok
        out["downside_beta"] = round(downside_beta, 3)
        return out
    except Exception:
        return out


def _check_5m_mss_trigger(symbol):
    df_5m = fetch_klines(symbol, interval="5", limit=36)
    df_5m = trim_unclosed_candle(df_5m, 300_000)
    if df_5m is None or df_5m.empty or len(df_5m) < 12:
        return None

    o5 = df_5m["open"].astype(float)
    h5 = df_5m["high"].astype(float)
    l5 = df_5m["low"].astype(float)
    c5 = df_5m["close"].astype(float)

    recent_low = to_float(l5.iloc[-4:].min())
    prior_low = to_float(l5.iloc[-12:-4].min())
    higher_low = recent_low >= prior_low * 0.996

    prev_swing_h = to_float(h5.iloc[-7:-2].max())
    c_last, o_last, h_last, l_last = to_float(c5.iloc[-1]), to_float(o5.iloc[-1]), to_float(h5.iloc[-1]), to_float(l5.iloc[-1])
    healthy_5m = _is_healthy_bull_candle(o_last, h_last, l_last, c_last, max_uwick=0.45, min_clv=0.0, min_body_pct=0.10)
    mss_break = c_last > prev_swing_h and healthy_5m

    bull_engulf = (
        healthy_5m
        and to_float(c5.iloc[-2]) < to_float(o5.iloc[-2])
        and c_last >= to_float(o5.iloc[-2])
        and o_last <= to_float(c5.iloc[-2]) * 1.003
    )

    return bool((higher_low and mss_break) or bull_engulf)


def _calculate_resistance_based_tps(price, df_15m, df_1h, conservative_scale=1.0):
    """순수 차트 실제 저항선 + 1H ATR 기반 현실적 TP 산출"""
    highs_15 = df_15m["high"].astype(float)
    lows_15 = df_15m["low"].astype(float)
    highs_1h = df_1h["high"].astype(float)
    lows_1h = df_1h["low"].astype(float)

    atr_1h_pct = to_float(((highs_1h - lows_1h) / df_1h["close"].replace(0, np.nan)).tail(24).mean(), 0.024) * 100.0
    vol_scale = float(np.clip(atr_1h_pct / 2.4, 0.85, 1.32))

    swing_h_24 = to_float(highs_15.iloc[-96:].max(), price * 1.08)
    swing_l_24 = to_float(lows_15.iloc[-96:].min(), price * 0.94)
    swing_h_1h = to_float(highs_1h.iloc[-72:].max(), price * 1.14)
    wave_span = max(swing_h_24 - swing_l_24, price * 0.04)

    res_candidates = []
    for i in range(3, len(highs_15) - 2):
        h_v = float(highs_15.iloc[i])
        if h_v > price * 1.055 and h_v >= float(highs_15.iloc[i - 2 : i + 3].max()):
            res_candidates.append(((h_v - price) / price * 100.0, "15m 전고점 매물대"))

    for i in range(2, len(highs_1h) - 1):
        h_v = float(highs_1h.iloc[i])
        if h_v > price * 1.06 and h_v >= float(highs_1h.iloc[i - 2 : i + 2].max()):
            res_candidates.append(((h_v - price) / price * 100.0, "1H 스윙 저항선"))

    res_candidates.extend([
        (((swing_h_24 - price) / price * 100.0), "24H 전고점 저항"),
        ((((max(swing_h_24, price) + wave_span * 0.272) - price) / price * 100.0), "Fib 1.272 저항대"),
        ((((max(swing_h_24, price) + wave_span * 0.618) - price) / price * 100.0), "Fib 1.618 확장저항"),
        ((((max(swing_h_1h, price) + wave_span * 1.272) - price) / price * 100.0), "Fib 2.272 상단채널"),
    ])

    tp1_min_floor = float(getattr(cfg, "TP1_LEARNED_MIN_PCT", 7.5))
    tp1_bear_floor = float(getattr(cfg, "TP1_BEAR_SCALED_FLOOR_PCT", 6.5))

    tp1_pool = sorted([(pct, lbl) for pct, lbl in res_candidates if tp1_min_floor <= pct <= 10.5], key=lambda x: x[0])
    p1_pct, lbl1 = tp1_pool[len(tp1_pool) // 2] if tp1_pool else (float(np.clip(7.0 * vol_scale + (wave_span / price * 14.0), tp1_min_floor, 10.2)), "단기 매물대 저항")

    tp2_min = max(p1_pct + 4.8, 12.5)
    tp2_pool = sorted([(pct, lbl) for pct, lbl in res_candidates if tp2_min <= pct <= 18.5], key=lambda x: x[0])
    p2_pct, lbl2 = tp2_pool[len(tp2_pool) // 2] if tp2_pool else (float(np.clip(p1_pct * 1.72 + 1.0, tp2_min, 18.0)), "1H 주요 저항구간")

    tp3_min = max(p2_pct + 6.0, 19.5)
    tp3_pool = sorted([(pct, lbl) for pct, lbl in res_candidates if tp3_min <= pct <= 31.0], key=lambda x: x[0])
    p3_pct, lbl3 = tp3_pool[len(tp3_pool) // 2] if tp3_pool else (float(np.clip(p2_pct * 1.45 + 1.2, tp3_min, 30.0)), "Fib 1.618 클라이맥스")

    if conservative_scale < 0.99:
        is_bear_cons = conservative_scale <= 0.82
        p1_floor = tp1_bear_floor if is_bear_cons else tp1_min_floor
        p1_pct = max(p1_floor, p1_pct * conservative_scale)
        p2_pct = max(p1_pct + (4.0 if is_bear_cons else 4.5), p2_pct * conservative_scale)
        tag_c = "약반등보수" if is_bear_cons else "보수적"
        lbl1 = f"{lbl1}·{tag_c}"
        lbl2 = f"{lbl2}·{tag_c}"
        if is_bear_cons:
            p3_pct = max(p2_pct + 5.0, p3_pct * conservative_scale)
            lbl3 = f"{lbl3}·{tag_c}"

    p1_pct, p2_pct, p3_pct = round(float(p1_pct), 1), round(float(p2_pct), 1), round(float(p3_pct), 1)
    tps = [
        round_price_sig(price * (1.0 + p1_pct / 100.0)),
        round_price_sig(price * (1.0 + p2_pct / 100.0)),
        round_price_sig(price * (1.0 + p3_pct / 100.0)),
    ]
    return tps, [p1_pct, p2_pct, p3_pct], [lbl1, lbl2, lbl3]


def analyze_symbol(
    coin,
    oi_snapshot_prev=None,
    market_regime=None,
    scan_long_term=True,
    min_score_short=None,
    min_score_long=None,
):
    symbol = str(coin.get("symbol", "")).upper().strip()
    base_coin = coin.get("base_coin") or symbol.replace("USDT", "")
    if is_stock_or_tradfi_symbol(symbol):
        return None

    regime = market_regime if isinstance(market_regime, dict) else {}
    gate_mode = str(regime.get("gate_mode") or ("FULL_LOCK" if regime.get("gate_locked") else "OPEN"))
    if gate_mode == "FULL_LOCK":
        return None
    counter_trend_only = (gate_mode == "COUNTER_TREND_ONLY")
    macro_regime = str(regime.get("macro_regime") or "BTC_NEUTRAL_MACRO").upper()
    is_bear_macro = (macro_regime == "BTC_BEAR_MACRO")
    regime_policy_map = getattr(cfg, "REGIME_POLICY", {})
    policy = regime.get("policy") if isinstance(regime.get("policy"), dict) else regime_policy_map.get(macro_regime, regime_policy_map.get("BTC_NEUTRAL_MACRO", {}))
    alt_bleed = bool(regime.get("alt_bleed", False))
    btc_df_1h = regime.get("btc_df_1h")
    btc_1h_pct = to_float(regime.get("btc_1h_pct"), 0.0)
    btc_4h_pct = to_float(regime.get("btc_4h_pct"), 0.0)

    short_cut = int(min_score_short) if min_score_short is not None else int(policy.get("short_cut", ELITE_SCORE_THRESHOLD))
    short_fg_cut = int(policy.get("short_fg_cut", short_cut))
    long_cut = int(min_score_long) if min_score_long is not None else int(policy.get("long_cut", ELITE_SCORE_THRESHOLD))
    allowed_d_subs = policy.get("allowed_d_subs")
    allow_b_first_break = bool(policy.get("allow_track_b_first_break", not is_bear_macro))

    price = to_float(coin.get("price"))
    change_24h = to_float(coin.get("change_24h"))
    turnover_m = to_float(coin.get("turnover_m"))
    oi_m = to_float(coin.get("oi_m"))
    funding_pct = normalize_funding_pct(to_float(coin.get("funding_pct")))
    basis_pct = to_float(coin.get("basis_pct"), 0.0)
    spread_pct = to_float(coin.get("spread_pct"), 0.0)
    has_index_ref = to_float(coin.get("index_price"), 0.0) > 0.0
    next_funding_ts_ms = int(to_float(coin.get("next_funding_ts_ms"), 0))
    funding_interval_h = to_float(coin.get("funding_interval_h"), 8.0)
    if not (1.0 <= funding_interval_h <= 24.0):
        funding_interval_h = 8.0
    if coin.get("funding_8h_pct") is not None:
        funding_8h_pct = round(to_float(coin.get("funding_8h_pct"), funding_pct * (8.0 / max(funding_interval_h, 1.0))), 4)
    else:
        funding_8h_pct = round(funding_pct * (8.0 / max(funding_interval_h, 1.0)), 4)

    if price <= 0 or turnover_m < 2.5:
        return None

    df_15m = fetch_klines(symbol, interval="15", limit=120)
    df_1h = fetch_klines(symbol, interval="60", limit=80)
    if df_15m.empty or len(df_15m) < 35 or df_1h.empty or len(df_1h) < 20:
        return None

    live_price_tick = to_float(df_15m["close"].iloc[-1], price)
    # 5분·15분봉은 확정 마감봉 유지 (피뢰침 가짜돌파 차단), 1H는 실시간 형성 봉 유지 (59분 지연 제거)
    df_15m = trim_unclosed_candle(df_15m, 900_000)
    if df_15m.empty or len(df_15m) < 35:
        return None

    # 평탄(좀비) 차트 차단: 최근 50봉 중 high == low (또는 (high - low)/close < 1e-6) 비율 > MAX_FLAT_BAR_PCT(10%)
    max_flat_pct = to_float(getattr(cfg, "MAX_FLAT_BAR_PCT", 10.0), 10.0)
    tail50 = df_15m.tail(50)
    if not tail50.empty:
        t50_h = tail50["high"].astype(float)
        t50_l = tail50["low"].astype(float)
        t50_c = tail50["close"].astype(float).replace(0, np.nan)
        flat_mask = (t50_h == t50_l) | (((t50_h - t50_l) / t50_c).fillna(0.0) < 1e-6)
        flat_pct = (float(flat_mask.sum()) / float(len(tail50))) * 100.0
        if flat_pct > max_flat_pct:
            return None

    closes = df_15m["close"].astype(float)
    highs = df_15m["high"].astype(float)
    lows = df_15m["low"].astype(float)
    opens = df_15m["open"].astype(float)
    vols = df_15m["volume"].astype(float).fillna(0.0)

    price = live_price_tick if live_price_tick > 0 else to_float(closes.iloc[-1], price)

    hi_24_chk = to_float(highs.iloc[-96:].max(), price)
    lo_24_chk = to_float(lows.iloc[-96:].min(), price)
    if lo_24_chk <= 0 or ((hi_24_chk - lo_24_chk) / lo_24_chk * 100.0) < 0.8:
        return None

    if abs(change_24h) < 0.05 and len(df_15m) >= 90:
        p_24h = to_float(opens.iloc[-min(len(df_15m), 96)], price)
        if p_24h > 0:
            change_24h = round((price - p_24h) / p_24h * 100.0, 2)

    oi_q = _evaluate_oi_quadrant(price, oi_m, oi_snapshot_prev)
    if oi_q["block"]:
        return None

    market_cap_m = _safe_get_market_cap_m(symbol, allow_on_demand=False, turnover_m=turnover_m)

    cached_overlay = {"fetched": False, "data": None}

    def _get_supply_overlay():
        if not cached_overlay["fetched"]:
            mc_val = market_cap_m
            if mc_val <= 0:
                mc_val = _safe_get_market_cap_m(symbol, allow_on_demand=True, turnover_m=turnover_m)
            ls_info = fetch_smart_money_ls_ratio(symbol)
            cached_overlay["data"] = _evaluate_supply_overlay(symbol, oi_m, turnover_m, mc_val, ls_info=ls_info)
            cached_overlay["fetched"] = True
        return cached_overlay["data"]

    sess_adj, sess_note = _get_session_adjustment()
    now_kst = datetime.now(KST)
    kst_blk = f"{(now_kst.hour // 3) * 3:02d}-{(now_kst.hour // 3) * 3 + 3:02d}"

    ma7 = closes.rolling(7, min_periods=3).mean()
    ma20 = closes.rolling(20, min_periods=5).mean()
    std20 = closes.rolling(20, min_periods=5).std().fillna(0.0)
    bb_width_pct = ((std20 * 4.0) / ma20.replace(0, np.nan) * 100.0).fillna(5.0)

    ma20_15m_val = to_float(ma20.iloc[-1], price)
    ma20_disp_pct = ((price - ma20_15m_val) / max(ma20_15m_val, 1e-8)) * 100.0

    rsi6_s = _calc_rsi(closes, 6)
    rsi6_15m = round(to_float(rsi6_s.iloc[-1], 50.0), 1)
    rsi6_prev = to_float(rsi6_s.iloc[-2], 50.0)
    min_rsi6_6 = round(to_float(rsi6_s.iloc[-6:].min(), 50.0), 1)

    kdj_j_s = _calc_kdj_j(df_15m, 9)
    kdj_j_15m = round(to_float(kdj_j_s.iloc[-1], 50.0), 1)
    kdj_j_prev = to_float(kdj_j_s.iloc[-2], 50.0)
    min_kdj_j_6 = round(to_float(kdj_j_s.iloc[-6:].min(), 50.0), 1)

    ppo15_s, ppo15_sig_s, ppo15_hist_s = _calc_ppo(closes, 12, 26, 9)
    ppo15_now = round(to_float(ppo15_s.iloc[-1], 0.0), 2)
    ppo15_sig_now = to_float(ppo15_sig_s.iloc[-1], 0.0)
    ppo15_hist_now = to_float(ppo15_hist_s.iloc[-1], 0.0)
    ppo15_hist_prev = to_float(ppo15_hist_s.iloc[-2], 0.0)
    min_ppo15_6 = to_float(ppo15_s.iloc[-6:].min(), 0.0)
    ppo15_turn_up = ppo15_hist_now > ppo15_hist_prev
    ppo15_bull = (ppo15_now > ppo15_sig_now) and (ppo15_hist_now > 0.0)

    curr_o, curr_c = to_float(opens.iloc[-1], price), to_float(closes.iloc[-1], price)
    curr_h, curr_l = to_float(highs.iloc[-1], price), to_float(lows.iloc[-1], price)
    prev_o, prev_c = to_float(opens.iloc[-2], price), to_float(closes.iloc[-2], price)
    prev_h, prev_l = to_float(highs.iloc[-2], price), to_float(lows.iloc[-2], price)

    is_curr_healthy_bull = _is_healthy_bull_candle(curr_o, curr_h, curr_l, curr_c, max_uwick=0.45, min_clv=0.0, min_body_pct=0.15)
    is_prev_healthy_bull = _is_healthy_bull_candle(prev_o, prev_h, prev_l, prev_c, max_uwick=0.45, min_clv=0.0, min_body_pct=0.20)
    curr_uwick_ratio = (curr_h - max(curr_o, curr_c)) / max(curr_h - curr_l, 1e-12)
    bull_trigger_ok = is_curr_healthy_bull or (is_prev_healthy_bull and curr_c >= curr_o and curr_uwick_ratio <= 0.45 and curr_c >= prev_c * 0.997)

    vol_ratios = _calc_shifted_vol_ratios(vols, window=20)
    bull_vol_2 = _max_healthy_bull_vol_ratio(opens, highs, lows, closes, vol_ratios, lookback=2, strict_gt=True, max_uwick=0.45, min_clv=0.0)
    bull_vol_5 = _max_healthy_bull_vol_ratio(opens, highs, lows, closes, vol_ratios, lookback=5, strict_gt=True, max_uwick=0.45, min_clv=0.0)
    curr_bull_vol = round(to_float(vol_ratios.iloc[-1], 0.0), 2) if is_curr_healthy_bull else 0.0

    v16 = vols.iloc[-16:]
    buy_v16 = float(v16[closes.iloc[-16:] >= opens.iloc[-16:]].sum())
    sell_v16 = float(v16[closes.iloc[-16:] < opens.iloc[-16:]].sum())
    buy_dom_4h = buy_v16 / max(sell_v16, 1e-8)

    c_1h = df_1h["close"].astype(float)
    ppo1h_s, ppo1h_sig_s, ppo1h_hist_s = _calc_ppo(c_1h, 12, 26, 9)
    ppo1h_now = to_float(ppo1h_s.iloc[-1], 0.0)
    ppo1h_sig_now = to_float(ppo1h_sig_s.iloc[-1], 0.0)
    ppo1h_hist_now = to_float(ppo1h_hist_s.iloc[-1], 0.0)
    ppo1h_hist_prev = to_float(ppo1h_hist_s.iloc[-2], 0.0)
    ppo1h_bull = (ppo1h_now > ppo1h_sig_now) or (ppo1h_now > 0.0 and ppo1h_hist_now >= ppo1h_hist_prev)

    ma20_1h = to_float(c_1h.rolling(20, min_periods=5).mean().iloc[-1], price)
    ma50_1h = to_float(c_1h.rolling(50, min_periods=10).mean().iloc[-1], price)
    dist_1h_ma20 = round(((price - ma20_1h) / max(ma20_1h, 1e-8)) * 100.0, 2)
    htf_bull = price >= ma20_1h * 0.995
    htf_aligned = price >= ma20_1h >= ma50_1h * 0.992
    htf_status = "1H 정배열지지" if htf_aligned else ("1H 중심선지지" if htf_bull else "1H 눌림목지지")
    oi_ratio = round((oi_m / max(turnover_m, 0.1)) * 100.0, 1)

    p_1h_ago = to_float(closes.iloc[-5], price) if len(closes) >= 5 else (to_float(c_1h.iloc[-2], price) if len(c_1h) >= 2 else price)
    coin_1h_pct = ((price - p_1h_ago) / max(p_1h_ago, 1e-8)) * 100.0
    ema20_1h_s = c_1h.ewm(span=20, adjust=False, min_periods=5).mean()
    ema20_1h = to_float(ema20_1h_s.iloc[-1], price)
    ema20_1h_up = bool(len(ema20_1h_s) >= 6 and to_float(ema20_1h_s.iloc[-1], 0.0) > to_float(ema20_1h_s.iloc[-6], 0.0))
    hi_48h_1h = to_float(df_1h["high"].astype(float).iloc[-min(len(df_1h), 48):-1].max(), price) if len(df_1h) >= 2 else price
    p_4h_ago = to_float(closes.iloc[-17], price) if len(closes) >= 17 else price
    coin_4h_pct = ((price - p_4h_ago) / max(p_4h_ago, 1e-8)) * 100.0
    rs_vs_btc = coin_4h_pct - btc_4h_pct

    tr_15m_s = pd.concat([
        highs - lows,
        (highs - closes.shift(1)).abs(),
        (lows - closes.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr14_15m = to_float(tr_15m_s.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().iloc[-1], 0.0)
    ema20_15m = to_float(closes.ewm(span=20, adjust=False, min_periods=5).mean().iloc[-1], price)

    def _eval_entry_orderflow(ov_data=None):
        neutral_of = {
            "data_ok": False, "state": "NEUTRAL", "veto_long_entry": False,
            "alert_short_attack": False, "score_adj": 0,
            "fut_taker_buy_pct": None, "spot_taker_buy_pct": None,
            "oi_15m_qty_chg_pct": None, "account_long_pct": None,
            "oi_ts_kst": "", "summary_badge": "⚪중립", "reason": "",
        }
        if not bool(getattr(cfg, "ENABLE_ORDERFLOW_SHIELD", True)) or orderflow_shield is None:
            return neutral_of
        try:
            ls_arg = None
            if isinstance(ov_data, dict) and to_float(ov_data.get("retail_ls"), 0.0) > 0.0:
                ls_arg = {"retail_ls": to_float(ov_data.get("retail_ls"), 0.0)}
            return orderflow_shield.evaluate_orderflow_shield(
                symbol,
                funding_8h_pct=funding_8h_pct,
                macro_regime=macro_regime,
                ls_info=ls_arg,
            )
        except Exception:
            return neutral_of

    extra_meta = {
        "funding_pct": funding_pct,
        "funding_8h_pct": funding_8h_pct,
        "change_24h": round(change_24h, 2),
        "oi_ratio": oi_ratio,
        "btc_1h_pct": btc_1h_pct,
        "macro_regime": macro_regime,
        "kst_block": kst_blk,
    }

    def _get_pm_penalty(tk_name, vol_val):
        if postmortem is not None and hasattr(postmortem, "get_setup_penalty"):
            try:
                return int(postmortem.get_setup_penalty(symbol, tk_name, rsi6_15m, vol_val, extra_meta=extra_meta))
            except TypeError:
                try:
                    return int(postmortem.get_setup_penalty(symbol, tk_name, rsi6_15m, vol_val))
                except Exception:
                    return 0
            except Exception:
                return 0
        return 0

    cached_1d_1w = {"fetched": False, "df_1d": None, "df_1w": None}

    def _get_1d_1w():
        if not cached_1d_1w["fetched"]:
            d1, w1 = _fetch_1d_and_1w(symbol, limit_1d=180, limit_1w=60)
            cached_1d_1w.update({"fetched": True, "df_1d": d1, "df_1w": w1})
        return cached_1d_1w["df_1d"], cached_1d_1w["df_1w"]

    # [1순위] 장기 포지션 (Track D · 3단계 레짐 정책 allowed_d_subs 자동 개방 · 급락 중 차단)
    if (
        scan_long_term
        and (not counter_trend_only)
        and oi_m >= 1.0
        and turnover_m >= 5.0
        and change_24h < 22.0
        and rsi6_15m < 75.0
        and kdj_j_15m < 92.0
        and ma20_disp_pct < 7.0
    ):
        df_4h = fetch_klines(symbol, interval="240", limit=180)
        df_1d, df_1w = _get_1d_1w()
        macro_d = _evaluate_macro_track_d(
            price, change_24h, turnover_m, oi_m, oi_ratio, funding_pct, df_4h,
            df_1d=df_1d, df_1w=df_1w, allowed_subs=allowed_d_subs, basis_pct=basis_pct,
        )
        if macro_d is not None:
            mtf_long = _evaluate_weekly_daily_pro_filter(
                price,
                df_1d,
                df_1w,
                mode="LONG",
                track_type="TRACK_D",
                sub_strategy=macro_d.get("sub_strategy", ""),
                funding_pct=funding_pct,
            )
            if mtf_long["allow"]:
                ov = _get_supply_overlay()
                of_d = _eval_entry_orderflow(ov)
                if of_d.get("veto_long_entry"):
                    return None
                d_vol_m = to_float(macro_d.get("vol_metric"), max(bull_vol_2, 1.0))
                ov_long_adj = int(np.clip(ov["score_adj"], -5, 4))
                of_d_pos = max(0, int(of_d.get("score_adj", 0)))
                of_d_neg = min(0, int(of_d.get("score_adj", 0)))
                d_pos_alpha = min(5, (2 if oi_q["quadrant"] == "Q1" else 0) + (1 if sess_adj > 0 else 0) + of_d_pos)
                raw_d = (
                    macro_d["score"]
                    + mtf_long["score_adj"]
                    + ov_long_adj
                    + d_pos_alpha
                    + of_d_neg
                )
                d_score = int(np.clip(raw_d - _get_pm_penalty("TRACK_D", d_vol_m), 0, 99))
                if d_score >= long_cut:
                    tps, tp_pcts, tp_labels = _calculate_macro_longterm_tps(
                        price, turnover_m, oi_m, df_4h, df_1d, df_1w=df_1w,
                        market_cap_m=ov["market_cap_m"], macro_regime=macro_regime,
                    )
                    stop_price = round(price * (1.0 - LONGTERM_SL_PCT / 100.0), 6)
                    reasons = (
                        [f"장기 전략: {macro_d['sub_strategy']}"]
                        + macro_d["reasons"][:2]
                        + ov["reasons"][:1]
                        + mtf_long["reasons"][:1]
                    )
                    if of_d.get("reason"):
                        reasons.append(of_d["reason"])
                    if oi_q["note"]:
                        reasons.append(oi_q["note"])
                    htf_long_str = f"{mtf_long['htf_tag']} ({htf_status})" if mtf_long["htf_tag"] else f"4H·1D 매집구조 ({htf_status})"
                    is_d6 = "D6" in str(macro_d.get("sub_strategy", "")).upper()
                    d_title = (
                        "🌀 [장기 포지션 · 와이코프 스프링 50배 역발상 초입]"
                        if is_d6
                        else "🐋 [장기 포지션 · 세력 대시세 매집 초입]"
                    )
                    cb_long, cb_basis_long = _compute_adaptive_trailing_callback(
                        True, df_1h, df_1d=df_1d, df_4h=df_4h, market_cap_m=ov.get("market_cap_m", 0.0)
                    )
                    return {
                        "symbol": symbol,
                        "base_coin": base_coin,
                        "track_type": "TRACK_D",
                        "is_long_term": True,
                        "macro_regime": macro_regime,
                        "position_horizon": "장기 포지션 (1개월 이상 홀딩 예상)",
                        "sub_strategy": macro_d["sub_strategy"],
                        "track_title": d_title,
                        "score": d_score,
                        "price": price,
                        "change_24h": round(change_24h, 2),
                        "turnover_m": round(turnover_m, 1),
                        "oi_m": round(oi_m, 1),
                        "oi_ratio": oi_ratio,
                        "market_cap_m": ov["market_cap_m"],
                        "oi_mc_pct": ov["oi_mc_pct"],
                        "turn_mc_pct": ov["turn_mc_pct"],
                        "ls_source": ov["ls_source"],
                        "top_ls": ov["top_ls"],
                        "retail_ls": ov["retail_ls"],
                        "ls_divergence": ov["ls_divergence"],
                        "funding_pct": funding_pct,
                        "funding_interval_h": round(funding_interval_h, 2),
                        "funding_8h_pct": funding_8h_pct,
                        "orderflow": of_d,
                        "btc_1h_pct": btc_1h_pct,
                        "htf_status": htf_long_str,
                        "rsi6_15m": rsi6_15m,
                        "kdj_j_15m": kdj_j_15m,
                        "ppo_15m": ppo15_now,
                        "vol_mult": d_vol_m,
                        "swing_high_line": to_float(df_4h["high"].max(), price * 1.1),
                        "entry_low": round(price * 0.9920, 6),
                        "entry_high": round(price * 1.0050, 6),
                        "stop_price": stop_price,
                        "sl_pct": LONGTERM_SL_PCT,
                        "sl_note": f"장기 고정손절(-{LONGTERM_SL_PCT}%)",
                        "tp3_partial_pct": int(round(float(getattr(cfg, "LONG_TP3_PARTIAL_WEIGHT", 0.35)) * 100)),
                        "trail_drop_pct": float(policy.get("long_tp3_trail_drop", 12.0)),
                        "trailing_callback_pct": cb_long,
                        "trailing_callback_basis": cb_basis_long,
                        "tps": tps,
                        "tp_pcts": tp_pcts,
                        "tp_labels": tp_labels,
                        "reasons": reasons[:4],
                        "reason_str": " / ".join(reasons[:4]),
                    }

    # 단기·스윙 과열 추격 · 저OI 비중 · 과다 스프레드 차단
    if rsi6_15m >= 76.0 or ma20_disp_pct >= 5.8:
        return None
    min_short_oi_ratio = to_float(getattr(cfg, "MIN_SHORT_OI_RATIO_PCT", 8.0), 8.0)
    if oi_ratio < min_short_oi_ratio:
        return None
    max_spread_pct = to_float(getattr(cfg, "MAX_SPREAD_PCT", 0.15), 0.15)
    if spread_pct > max_spread_pct:
        return None

    obv = (np.sign(closes.diff().fillna(0.0)) * vols).cumsum()
    obv_strong = bool(to_float(obv.iloc[-1]) >= to_float(obv.rolling(10, min_periods=3).mean().iloc[-1]))
    ttm_fired, was_squeezed, cvd_absorption, recent_delta_sum, curr_bar_delta, squeeze_bars = _calc_ttm_squeeze_and_cvd(df_15m)

    swing_high_ref = to_float(highs.iloc[-min(len(highs) - 1, 48):-1].max(), price * 1.03)

    supply_score = (6 if oi_ratio >= 20.0 else (5 if oi_ratio >= 9.0 else 3)) + (5 if funding_8h_pct < -0.008 else (4 if funding_8h_pct <= 0.012 else 2))
    rsi_chase_pen = -4 if (change_24h >= 22.0 and rsi6_15m >= 70.0) else (-2 if rsi6_15m >= 74.0 else 0)
    btc_tail_bonus = 1 if btc_1h_pct >= 0.30 else (-2 if (btc_1h_pct <= -1.20 and rs_vs_btc < 2.0) else 0)
    basis_adj = -4 if basis_pct > 0.40 else (2 if (has_index_ref and basis_pct <= 0.10) else 0)

    base_supply_reasons = []
    if oi_ratio >= 20.0:
        base_supply_reasons.append(f"OI 집중도 최상({oi_ratio:.0f}%)")
    if funding_8h_pct < -0.008:
        base_supply_reasons.append(f"음수 펀딩 숏스퀴즈(8H {funding_8h_pct:+.4f}%)")
    if basis_adj >= 2:
        base_supply_reasons.append(f"현물 주도 건강 베이시스({basis_pct:+.2f}%)")

    true_box_ok, true_box_note = (
        _check_true_box_breakout(df_15m, atr14_15m, bb_width_pct)
        if bool(getattr(cfg, "ENABLE_TRUE_BOX_BONUS", True))
        else (False, "")
    )
    stealth_ok, stealth_note = (
        _check_stealth_accum(df_15m, atr14_15m, oi_q, vol_ratios)
        if bool(getattr(cfg, "ENABLE_STEALTH_ACCUM_BONUS", True))
        else (False, "")
    )

    wave_bonus, wave_note = 0, ""
    if wave_engine is not None and hasattr(wave_engine, "evaluate_wave_bonus"):
        try:
            wb, wn = wave_engine.evaluate_wave_bonus(df_15m, df_1h)
            wave_bonus, wave_note = int(np.clip(int(wb), -3, 5)), str(wn or "")
        except Exception:
            pass

    short_candidates = []

    def _register_candidate(tk, title, tech_sc, tk_reasons, vol_metric, extra_bonus=0, sub_strategy="", extra_alpha_bonus=0):
        sub_s = str(sub_strategy or "")
        tech_cap = 82 if sub_s in ("B_HTF", "C_ATR") else 83
        capped_tech = min(tech_cap, int(tech_sc))
        btc_adj = 0 if tk in ("TRACK_E", "TRACK_F") else btc_tail_bonus
        # 약세장 알트 전반 약세(alt_bleed) 일괄 감점 제거 + BTC 약세·약반등 구간 상대강도 탄력 대장주 가점(+2~+3)
        rs_1h_gap = coin_1h_pct - btc_1h_pct
        bear_elastic_bonus = 0
        if is_bear_macro or btc_4h_pct <= 0.8:
            if rs_vs_btc >= 3.0 and rs_1h_gap >= 1.0:
                bear_elastic_bonus = 3
            elif rs_vs_btc >= 2.0 and rs_1h_gap >= 0.5:
                bear_elastic_bonus = 2
        tier2_alpha = int(extra_alpha_bonus)
        tier2_notes = []
        if true_box_ok and tk in ("TRACK_A", "TRACK_B"):
            tier2_alpha += 3
            if true_box_note:
                tier2_notes.append(true_box_note)
        if stealth_ok and tk in ("TRACK_A", "TRACK_B", "TRACK_G"):
            tier2_alpha += 3
            if stealth_note:
                tier2_notes.append(stealth_note)
        struct_parts = (int(oi_q["bonus"]), int(btc_adj), int(basis_adj), int(extra_bonus), int(tier2_alpha))
        pos_alpha_raw = sum(max(0, x) for x in struct_parts)
        capped_pos_alpha = min(5, pos_alpha_raw)
        neg_alpha = sum(min(0, x) for x in struct_parts)
        raw_sc = (
            capped_tech
            + supply_score
            + capped_pos_alpha
            + bear_elastic_bonus
            + neg_alpha
            + sess_adj
            + wave_bonus
            + rsi_chase_pen
            - _get_pm_penalty(tk, vol_metric)
        )
        # 하락장 Track G 89점 예외 할인 제거: TRACK_G는 일반 단기 컷(short_cut) 그대로 적용
        tk_cut = short_fg_cut if tk == "TRACK_F" else short_cut
        if raw_sc >= (tk_cut - 10):
            r_list = list(tk_reasons) + list(tier2_notes) + list(base_supply_reasons)
            if bear_elastic_bonus > 0:
                r_list.append(f"BTC 약반등 구간 상대강도 탄력 리더(RS +{rs_vs_btc:.1f}%, +{bear_elastic_bonus})")
            if oi_q["note"]:
                r_list.append(oi_q["note"])
            if sess_note:
                r_list.append(sess_note)
            if wave_note:
                r_list.append(wave_note)
            short_candidates.append({
                "track_type": tk,
                "sub_strategy": sub_s,
                "extra_alpha_bonus": int(tier2_alpha),
                "pos_alpha_raw": int(pos_alpha_raw),
                "capped_pos_alpha": int(capped_pos_alpha),
                "track_title": title,
                "raw_score": int(raw_sc),
                "reasons": r_list,
                "vol_metric": round(to_float(vol_metric, bull_vol_2), 2),
            })

    # [Track E] 🧲 유동성 스윕(SFP) 바닥 반전 (EQL · Q3 차단 · Q4 +3 · 5m MSS · 다이버전스 필수)
    if len(lows) >= 40 and change_24h > -12.0 and oi_q["quadrant"] != "Q3":
        span_sfp = min(len(lows) - 3, 96)
        prior_low_slice = lows.iloc[-span_sfp - 3 : -3]
        prior_low_24h = to_float(prior_low_slice.min(), price)
        sweep_win = df_15m.iloc[-3:]
        sweep_min_l = to_float(sweep_win["low"].min(), price)
        sweep_depth_pct = ((prior_low_24h - sweep_min_l) / max(prior_low_24h, 1e-8)) * 100.0

        # 다중 저점 유동성 풀(Equal Lows, EQL): 최소 4봉 간격으로 prior_low_24h * 1.008 이내 2회 이상 터치
        eql_vals = prior_low_slice.values
        eql_indices = [idx for idx, lv in enumerate(eql_vals) if lv <= prior_low_24h * 1.008]
        eql_ok = len(eql_indices) >= 2 and (eql_indices[-1] - eql_indices[0]) >= 4

        max_wick_3 = 0.0
        for _, rw in sweep_win.iterrows():
            r_o, r_c, r_h, r_l = to_float(rw["open"]), to_float(rw["close"]), to_float(rw["high"]), to_float(rw["low"])
            w_ratio = (min(r_o, r_c) - r_l) / max(r_h - r_l, 1e-10)
            if w_ratio > max_wick_3:
                max_wick_3 = w_ratio

        swept_support = (0.5 <= sweep_depth_pct <= 3.5)
        reclaimed_support = (
            (prior_low_24h * 1.001 <= curr_c <= prior_low_24h * 1.035)
            and (prev_c >= prior_low_24h * 1.0005)
            and (curr_c > prev_h)
            and (curr_c <= sweep_min_l * 1.055)
            and bull_trigger_ok
        )

        prior_low_idx = int(np.argmin(prior_low_slice.values))
        prior_abs_idx = len(lows) - span_sfp - 3 + prior_low_idx
        has_div_gap = (len(lows) - 1 - prior_abs_idx) >= 8
        prior_low_rsi6 = to_float(rsi6_s.iloc[prior_abs_idx], 50.0)
        prior_low_ppo15 = to_float(ppo15_s.iloc[prior_abs_idx], 0.0)
        rsi_bull_div = has_div_gap and (min_rsi6_6 >= prior_low_rsi6 + 3.0)
        ppo_bull_div = has_div_gap and (min_ppo15_6 >= prior_low_ppo15 + 0.15) and ppo15_turn_up
        kdj_sharp_turn = min_kdj_j_6 <= 20.0 and kdj_j_15m > kdj_j_prev and rsi6_15m > rsi6_prev

        if eql_ok and swept_support and reclaimed_support and max_wick_3 >= 0.42 and bull_vol_2 >= 3.0 and (ppo_bull_div or rsi_bull_div):
            mss_e = _check_5m_mss_trigger(symbol)
            if mss_e is True:
                e_flush_bonus = 3 if oi_q["quadrant"] == "Q4" else 0
                sc_e = (
                    37
                    + (13 if max_wick_3 >= 0.52 else 10)
                    + (13 if bull_vol_2 >= 3.5 else 10)
                    + (11 if (ppo_bull_div and (rsi_bull_div or kdj_sharp_turn)) else 8)
                    + (6 if (recent_delta_sum > 0 or obv_strong) else 3)
                    + (2 if counter_trend_only else 0)
                )
                div_lbl = "PPO·RSI 강세 다이버전스" if ppo_bull_div else "RSI 강세 다이버전스"
                r_e = [
                    f"EQL 다중 저점 -{sweep_depth_pct:.1f}% 스윕 후 5m MSS 전환(아래꼬리 {max_wick_3 * 100:.0f}%)",
                    f"최근 2봉 건전 양봉 거래량 {bull_vol_2:.1f}배 폭발 + {div_lbl}",
                ]
                if e_flush_bonus > 0:
                    r_e.append("롱 청산 플러시(OI Q4) 동반 바닥 흡수(+3)")
                _register_candidate(
                    "TRACK_E",
                    "🧲 [Track E · 유동성 스윕(SFP) 바닥 반전 타점]",
                    sc_e,
                    r_e,
                    vol_metric=bull_vol_2,
                    extra_bonus=e_flush_bonus,
                )

    # [Track F] ⚡ BTC 역행·약반등 상대강도 대장주 (ALT/BTC 비율 돌파 · 하방 베타 <0.55 · 대금 >= 10M)
    btc_weak_for_f = (-4.0 <= btc_4h_pct <= 1.2) or (btc_1h_pct <= -0.3) or is_bear_macro
    if len(closes) >= 20 and turnover_m >= 10.0 and btc_weak_for_f and ppo1h_bull and change_24h <= 28.0:
        hi_4h_f = to_float(highs.iloc[-16:].max(), price)
        holding_high_f = (hi_4h_f * 0.945 <= price <= hi_4h_f * 0.995)
        obv_24h_hi = to_float(obv.iloc[-min(len(obv) - 1, 48):-1].max(), -1e18)
        obv_break_f = to_float(obv.iloc[-1]) >= obv_24h_hi * 0.995 and obv_strong
        dual_rs_1h = (coin_1h_pct - btc_1h_pct) >= 1.0

        if (
            rs_vs_btc >= 3.5
            and (2.5 <= coin_4h_pct <= 16.0)
            and dual_rs_1h
            and holding_high_f
            and htf_bull
            and obv_break_f
            and oi_ratio >= 10.0
            and rsi6_15m < 72.0
            and ma20_disp_pct <= 4.2
            and bull_trigger_ok
            and buy_dom_4h >= 1.12
            and bull_vol_2 >= 1.5
        ):
            rs_btc_info = _calc_alt_btc_rs_and_beta(df_1h, btc_df_1h)
            if rs_btc_info["ratio_break_ok"] and rs_btc_info["downside_beta_ok"]:
                f_bear_bonus = 0
                if is_bear_macro:
                    df_1d_f, _ = _get_1d_1w()
                    if df_1d_f is not None and not df_1d_f.empty and len(df_1d_f) >= 20:
                        ma20_1d_f = to_float(df_1d_f["close"].astype(float).rolling(20, min_periods=10).mean().iloc[-1], 0.0)
                        if ma20_1d_f > 0 and price >= ma20_1d_f * 0.99:
                            f_bear_bonus = 3
                sc_f = (
                    (36 if rs_vs_btc >= 7.0 else 32)
                    + 16
                    + (13 if obv_break_f else 8)
                    + (12 if bull_vol_2 >= 2.2 else 9)
                    + (6 if recent_delta_sum > 0 else 3)
                    + (2 if counter_trend_only else 0)
                )
                beta_tag = f" · ALT/BTC 돌파·β={rs_btc_info['downside_beta']:.2f}" if rs_btc_info["has_btc_ref"] else ""
                r_f = [
                    f"BTC 4H({btc_4h_pct:+.1f}%) 대비 상대강도 +{rs_vs_btc:.1f}% 독주{beta_tag}",
                    f"1H 정배열·PPO({ppo1h_now:+.2f}%) + 매수우위 {buy_dom_4h:.1f}x · 양봉 {bull_vol_2:.1f}배",
                ]
                if f_bear_bonus > 0:
                    r_f.append("하락장 일봉(1D 20MA) 상단 지지 가점(+3)")
                _register_candidate(
                    "TRACK_F",
                    "⚡ [Track F · BTC 역행 상대강도(RS) 대장주 타점]",
                    sc_f,
                    r_f,
                    vol_metric=bull_vol_2,
                    extra_bonus=f_bear_bonus,
                )

    # [Track G] 💥 숏스퀴즈 강제청산 초입 (8H 환산 펀딩비 표준화 + 과열 차단 + 하락장 89점 할인 제거)
    g_f8h_max = to_float(getattr(cfg, "TRACK_G_FUNDING_8H_MAX_PCT", -0.035), -0.035)
    g_raw_f_max = to_float(getattr(cfg, "TRACK_G_RAW_FUNDING_MAX_PCT", -0.008), -0.008)
    g_max_rsi6 = to_float(getattr(cfg, "TRACK_G_MAX_RSI6", 68.0), 68.0)
    g_max_disp = to_float(getattr(cfg, "TRACK_G_MAX_MA20_DISP_PCT", 4.2), 4.2)
    if (
        (-6.0 <= change_24h <= 18.0)
        and price >= ma20_1h * 0.985
        and funding_8h_pct <= g_f8h_max
        and funding_pct <= g_raw_f_max
        and rsi6_15m <= g_max_rsi6
        and ma20_disp_pct <= g_max_disp
        and oi_ratio >= 12.0
        and oi_q["quadrant"] != "Q3"
        and (ppo15_turn_up or ppo15_bull)
    ):
        higher_low_g = to_float(lows.iloc[-6:].min(), price) >= to_float(lows.iloc[-18:-6].min(), price) * 0.998
        short_res_g = to_float(highs.iloc[-25:-1].max(), price)
        break_res_g = (
            bull_trigger_ok
            and curr_c > ma20_15m_val
            and (short_res_g * 1.000 <= curr_c <= short_res_g * 1.035)
        )
        if higher_low_g and break_res_g and recent_delta_sum > 0 and curr_bar_delta > 0 and bull_vol_2 >= 1.6:
            ov_g = _get_supply_overlay()
            oi_mc_g = to_float(ov_g.get("oi_mc_pct"), 0.0)
            if oi_ratio >= 20.0 or oi_mc_g >= 8.0:
                retail_ls_g = to_float(ov_g.get("retail_ls"), 0.0)
                top_ls_g = to_float(ov_g.get("top_ls"), 0.0)
                now_ms_g = int(time.time() * 1000)
                rem_min_g = ((next_funding_ts_ms - now_ms_g) / 60000.0) if next_funding_ts_ms > now_ms_g else 9999.0
                g_interval_bonus = 3 if ((0 < funding_interval_h <= 4) or (0.0 <= rem_min_g <= 90.0)) else 0
                g_backw_bonus = 2 if basis_pct <= -0.15 else 0
                g_ls_bonus = 3 if ((0 < retail_ls_g <= 0.90) or (top_ls_g >= 1.30)) else 0
                g_extra = g_interval_bonus + g_backw_bonus + g_ls_bonus
                sc_g = (
                    (36 if funding_8h_pct <= -0.040 else 33)
                    + (16 if oi_ratio >= 25.0 else 13)
                    + (14 if htf_aligned else 11)
                    + (12 if bull_vol_2 >= 2.2 else 9)
                    + (7 if obv_strong else 4)
                )
                r_g = [
                    f"극단 음수 펀딩(8H 환산 {funding_8h_pct:+.3f}% · 주기 {funding_interval_h:g}h) + 고OI({oi_ratio:.0f}% · OI/시총 {oi_mc_g:.1f}%)",
                    f"6H 저항 실제 돌파 건전 양봉 {bull_vol_2:.1f}배 + PPO({ppo15_now:+.2f}%)·CVD 폭발",
                ]
                if g_interval_bonus > 0:
                    r_g.append(f"펀딩 단축({funding_interval_h:g}H)/정산 임박 압박(+3)")
                if g_backw_bonus > 0:
                    r_g.append(f"백워데이션(베이시스 {basis_pct:+.2f}%) 현물강세(+2)")
                if g_ls_bonus > 0:
                    r_g.append(f"개인 숏쏠림·고래 롱우위(개인LS {retail_ls_g:.2f}/고래 {top_ls_g:.2f})(+3)")
                _register_candidate(
                    "TRACK_G",
                    "💥 [Track G · 숏스퀴즈 강제청산 초입 타점]",
                    sc_g,
                    r_g,
                    vol_metric=bull_vol_2,
                    extra_bonus=g_extra,
                )

    # [Track A·B·C + Track H] — BTC 정상 구간(OPEN)에서만 탐색
    if not counter_trend_only:

        # [Track B] 🔥 24H 구조 돌파 / S-R Flip (레짐별 1차돌파 자동개폐 · 1H Air Pocket · 점진수축 VCP · 흡수)
        span_24h = min(len(highs) - 2, 96)
        high_24h = to_float(highs.iloc[-span_24h - 2 : -2].max(), price * 1.05)
        span_24h_flip = min(len(highs) - 10, 96)
        high_24h_flip = to_float(highs.iloc[-span_24h_flip - 10 : -10].max(), high_24h) if len(highs) >= 20 and span_24h_flip >= 10 else high_24h
        b_candle_healthy = _is_healthy_bull_candle(curr_o, curr_h, curr_l, curr_c, max_uwick=0.40, min_clv=0.05, min_body_pct=0.15)

        close_confirmed_b = (
            allow_b_first_break
            and (prev_c >= high_24h * 1.000)
            and (high_24h * 1.001 <= curr_c <= high_24h * 1.032)
            and b_candle_healthy
            and (bull_vol_2 >= 2.0)
        )

        had_break_recent = to_float(highs.iloc[-10:-1].max(), 0.0) >= high_24h_flip * 1.002
        retest_red_vr = to_float(vol_ratios.iloc[-2], 0.0) if (prev_c < prev_o) else 0.0
        retest_dry_ok = (retest_red_vr <= bull_vol_5 * 0.85) or (retest_red_vr <= 1.6 and curr_bull_vol >= 1.5)
        sr_red_vol = to_float(vols.iloc[-2], 0.0) if (prev_c < prev_o) else 0.0
        sr_bull_ref_vol = max(to_float(vols.iloc[-1], 0.0), to_float(vols.iloc[-10:-2].max(), 0.0))
        sr_absorb_ok = (curr_bar_delta > 0) and (sr_red_vol <= sr_bull_ref_vol * 0.65 if sr_red_vol > 0 else True)
        sr_flip_retest_b = (
            had_break_recent
            and (high_24h_flip * 0.985 <= min(curr_l, prev_l) <= high_24h_flip * 1.012)
            and (high_24h_flip * 1.001 <= curr_c <= high_24h_flip * 1.032)
            and b_candle_healthy
            and (bull_vol_5 >= 2.0)
            and retest_dry_ok
            and sr_absorb_ok
            and (bull_vol_2 >= 1.2)
        )

        vcp_win = df_15m.iloc[-8:-2]
        vcp_lo = to_float(vcp_win["low"].min(), price) if not vcp_win.empty else price
        vcp_hi = to_float(vcp_win["high"].max(), price) if not vcp_win.empty else price
        vcp_tight_b = vcp_lo > 0 and ((vcp_hi - vcp_lo) / vcp_lo * 100.0) <= 7.0
        vcp_contracting_b = True
        if len(df_15m) >= 16:
            rec4 = df_15m.iloc[-6:-2]
            prev4 = df_15m.iloc[-10:-6]
            r4_l, r4_h = to_float(rec4["low"].min(), price), to_float(rec4["high"].max(), price)
            p4_l, p4_h = to_float(prev4["low"].min(), price), to_float(prev4["high"].max(), price)
            if r4_l > 0 and p4_l > 0:
                vcp_contracting_b = ((r4_h - r4_l) / r4_l) <= ((p4_h - p4_l) / p4_l) * 1.05

        ab_max_rsi6 = to_float(getattr(cfg, "TRACK_AB_MAX_OVERHEAT_RSI6", 73.0), 73.0)
        ab_max_disp = to_float(getattr(cfg, "TRACK_AB_MAX_OVERHEAT_DISP_PCT", 4.5), 4.5)
        ab_overheat_blocked = (rsi6_15m >= ab_max_rsi6) and (ma20_disp_pct >= ab_max_disp)

        is_breakout_b = (
            (close_confirmed_b or sr_flip_retest_b)
            and (not ab_overheat_blocked)
            and vcp_tight_b
            and vcp_contracting_b
            and (funding_8h_pct <= 0.015)
            and (oi_ratio >= 10.0)
            and (3.0 <= change_24h <= 28.0)
            and (ppo15_bull or ppo15_turn_up)
            and _calc_1h_air_pocket_ok(df_1h, price)
        )

        if is_breakout_b:
            b_vol_show = bull_vol_2 if close_confirmed_b else max(bull_vol_2, bull_vol_5)
            flip_lbl = "S-R Flip 리테스트 지지(델타흡수·반등양봉)" if sr_flip_retest_b else "24H 전고점 종가 안착 돌파"
            sc_b = (
                (35 if b_vol_show >= 2.8 else 32)
                + (16 if htf_aligned else (13 if htf_bull else 5))
                + (13 if obv_strong else 6)
                + (10 if (curr_c > ma20_15m_val and to_float(ma7.iloc[-1]) >= ma20_15m_val) else 5)
                + (7 if 48.0 <= rsi6_15m <= 74.0 else 4)
                + (3 if sr_flip_retest_b else 1)
            )
            _register_candidate(
                "TRACK_B",
                f"🔥 [Track B · 24H 구조 돌파 ({'S-R Flip' if sr_flip_retest_b else '종가 안착'})]",
                sc_b,
                [f"{flip_lbl} + 상방 Air Pocket·VCP 수축 · 양봉 {b_vol_show:.1f}배"],
                vol_metric=b_vol_show,
            )

        # [Tier 2-1: Track B · B_HTF] 24H 전고점 압착 선취매 (직전 95봉 고점 기준 · 3.0M / 0.8M / OI비중 12%+)
        b_htf_registered = False
        if not is_breakout_b and bool(getattr(cfg, "ENABLE_TRACK_B_HTF", True)):
            b_htf_min_turn = to_float(getattr(cfg, "B_HTF_MIN_TURNOVER_M", 3.0), 3.0)
            b_htf_min_oi = to_float(getattr(cfg, "B_HTF_MIN_OI_M", 0.8), 0.8)
            b_htf_min_oi_r = to_float(getattr(cfg, "B_HTF_MIN_OI_RATIO_PCT", 12.0), 12.0)
            high_24h_prev = to_float(highs.iloc[-min(len(highs), 96):-1].max(), price) if len(highs) >= 2 else price
            low_8_htf = to_float(lows.iloc[-8:].min(), price) if len(lows) >= 8 else to_float(lows.min(), price)
            low_4_rec = to_float(lows.iloc[-4:].min(), price) if len(lows) >= 8 else low_8_htf
            low_4_prev = to_float(lows.iloc[-8:-4].min(), price) if len(lows) >= 8 else low_8_htf
            bear_htf_ok = (not is_bear_macro) or (rs_vs_btc >= 5.0 and coin_4h_pct >= 2.0)
            if (
                bear_htf_ok
                and coin_4h_pct >= 2.0
                and turnover_m >= b_htf_min_turn
                and oi_m >= b_htf_min_oi
                and oi_ratio >= b_htf_min_oi_r
                and funding_8h_pct <= 0.015
                and (8.0 <= change_24h <= 18.0)
                and rsi6_15m < 74.0
                and ma20_disp_pct < 4.5
                and (high_24h_prev * 0.955 <= curr_c <= high_24h_prev * 0.996)
                and (low_8_htf >= high_24h_prev * 0.935)
                and (low_4_rec >= low_4_prev * 0.997)
                and htf_aligned
                and b_candle_healthy
                and (bull_vol_2 >= 1.8)
                and (ppo15_turn_up or ppo15_bull)
                and obv_strong
            ):
                sc_htf = (
                    76
                    + (2 if bull_vol_2 >= 2.5 else 0)
                    + (2 if curr_c >= high_24h_prev * 0.975 else 0)
                    + (2 if (oi_ratio >= 20.0 or rs_vs_btc >= 4.0) else 0)
                )
                sc_htf = min(82, sc_htf)
                dist_hi_pct = round(((curr_c - high_24h_prev) / max(high_24h_prev, 1e-8)) * 100.0, 1)
                _register_candidate(
                    "TRACK_B",
                    "🔥 [Track B · 24H 전고점 압착 선취매 (HTF)]",
                    sc_htf,
                    [
                        f"24H 전고점({dist_hi_pct:+.1f}%) 직하 압착 · Higher Low + 4H {coin_4h_pct:+.1f}% 강세",
                        f"1H 정배열·OBV 강세 + 건전 양봉 {bull_vol_2:.1f}배 · OI 비중 {oi_ratio:.0f}%",
                    ],
                    vol_metric=bull_vol_2,
                    sub_strategy="B_HTF",
                )
                b_htf_registered = True

        # [Track C] 🚀 대장주 심층 눌림목 + 1파 AVWAP 지지 + OBV 바닥 방어 + 5m MSS + 1H EMA20
        orig_c_registered = False
        if (not is_bear_macro or rs_vs_btc >= 2.0) and change_24h >= 10.0 and not is_breakout_b and price >= ma50_1h * 0.985:
            win_len_c = min(len(df_15m) - 2, 48)
            win_h_c = highs.iloc[-win_len_c - 1 : -1]
            peak_rel_c = int(np.argmax(win_h_c.values))
            peak_abs_c = len(df_15m) - win_len_c - 1 + peak_rel_c
            bars_since_peak = (len(df_15m) - 1) - peak_abs_c

            if bars_since_peak >= 4 and peak_abs_c >= 6:
                pre_start_c = max(0, peak_abs_c - 36)
                pre_low_slice = lows.iloc[pre_start_c:peak_abs_c]
                if not pre_low_slice.empty:
                    c_swing_high = to_float(highs.iloc[peak_abs_c], price * 1.05)
                    c_swing_low = to_float(pre_low_slice.min(), price * 0.90)
                    c_swing_low_abs_idx = pre_start_c + int(np.argmin(pre_low_slice.values))
                    wave1_gain_pct = ((c_swing_high - c_swing_low) / max(c_swing_low, 1e-8)) * 100.0
                    fib_ret_c = (c_swing_high - price) / max(c_swing_high - c_swing_low, price * 0.01)
                    pb_from_high_c = ((c_swing_high - price) / max(c_swing_high, 1e-8)) * 100.0

                    if wave1_gain_pct >= 12.0 and 0.382 <= fib_ret_c <= 0.70 and pb_from_high_c >= 6.5 and price >= c_swing_low * 1.015:
                        touched_ma20_flush = to_float(lows.iloc[-6:].min(), price) <= ma20_15m_val * 0.995
                        had_flush = (min_rsi6_6 <= 38.0) or (min_kdj_j_6 <= 22.0) or touched_ma20_flush

                        if had_flush and ppo15_turn_up:
                            wave1_vols = vols.iloc[max(0, peak_abs_c - 8) : peak_abs_c + 1]
                            avg_v_wave1 = max(to_float(wave1_vols.mean(), 1.0), to_float(vols.iloc[max(0, peak_abs_c - 20) : peak_abs_c + 1].nlargest(4).mean(), 1.0) * 0.72)
                            wave2_vols = vols.iloc[peak_abs_c + 1 : -1]
                            avg_v_wave2 = to_float(wave2_vols.mean(), avg_v_wave1)
                            vol_dry_ratio = avg_v_wave2 / max(avg_v_wave1, 1e-8)

                            curr_vol_v = to_float(vols.iloc[-1], 0.0)
                            curr_lwick = (min(curr_o, curr_c) - curr_l) / max(curr_h - curr_l, 1e-10)
                            prev_lwick = (min(prev_o, prev_c) - prev_l) / max(prev_h - prev_l, 1e-10)
                            max_lwick = max(curr_lwick, prev_lwick)

                            recent_low_4 = to_float(lows.iloc[-4:].min(), curr_l)
                            ema20_1h_support_ok = (recent_low_4 >= ema20_1h * 0.985)
                            obv_hold_c = to_float(obv.iloc[-4:].min(), 0.0) >= to_float(obv.iloc[c_swing_low_abs_idx], -1e18)

                            # 1파 저점 기점 Anchored VWAP (AVWAP)
                            avwap_df = df_15m.iloc[c_swing_low_abs_idx:]
                            avwap_v = avwap_df["volume"].astype(float).fillna(0.0)
                            avwap_tp = (avwap_df["high"].astype(float) + avwap_df["low"].astype(float) + avwap_df["close"].astype(float)) / 3.0
                            avwap_den = avwap_v.cumsum().replace(0, np.nan)
                            avwap_s = ((avwap_tp * avwap_v).cumsum() / avwap_den).fillna(curr_c)
                            avwap_now = to_float(avwap_s.iloc[-1], curr_c)
                            avwap_pb_min = to_float(avwap_s.iloc[-min(len(avwap_s), 4):].min(), avwap_now)
                            avwap_support_ok = (recent_low_4 >= avwap_pb_min * 0.985) and (curr_c >= avwap_now)

                            rebound_vol_wake = (curr_c > curr_o) and (curr_uwick_ratio <= 0.45) and (curr_vol_v >= avg_v_wave2 * 1.15 or bull_vol_2 >= 1.0)
                            is_bullish_turn = bull_trigger_ok or (curr_lwick >= 0.45 and curr_c >= prev_l and curr_uwick_ratio <= 0.35)
                            is_momentum_turn = (kdj_j_15m > kdj_j_prev) and (rsi6_15m > rsi6_prev) and (rsi6_15m <= 60.0)
                            is_holding_low = (recent_low_4 * 1.003 <= curr_c <= recent_low_4 * 1.052)

                            if obv_hold_c and vol_dry_ratio <= 0.55 and ema20_1h_support_ok and rebound_vol_wake and is_bullish_turn and is_momentum_turn and is_holding_low:
                                mss_ok = _check_5m_mss_trigger(symbol)
                                if mss_ok is True or (mss_ok is None and is_curr_healthy_bull and curr_c > prev_o):
                                    c_avwap_bonus = 3 if avwap_support_ok else 0
                                    sc_c = (
                                        (34 if 0.52 <= fib_ret_c <= 0.72 else 30)
                                        + (16 if price >= ma20_1h * 0.985 else 12)
                                        + (13 if obv_strong else 9)
                                        + (12 if (min_rsi6_6 <= 30.0 or max_lwick >= 0.35) else 9)
                                        + (9 if mss_ok else 6)
                                        + (2 if oi_q["quadrant"] == "Q4" else 0)
                                    )
                                    r_c = [
                                        f"대장주 1파(+{wave1_gain_pct:.0f}%) 후 Fib {fib_ret_c:.2f} · 1H EMA20 지지",
                                        f"5m MSS 반등 + 거래량 건조({vol_dry_ratio * 100:.0f}%) 후 양봉 회복 + PPO 턴",
                                    ]
                                    if c_avwap_bonus > 0:
                                        r_c.append("1파 저점 Anchored VWAP 지지 안착(+3)")
                                    _register_candidate(
                                        "TRACK_C",
                                        "🚀 [Track C · 대장주 심층 눌림목(5m MSS 전환) 반등 타점]",
                                        sc_c,
                                        r_c,
                                        vol_metric=max(bull_vol_2, 1.0),
                                        extra_bonus=c_avwap_bonus,
                                    )
                                    orig_c_registered = True

        # [Tier 2-2: Track C · C_ATR] ATR 정규화 정석 추세 눌림목 (저점->고점 시간순서 강제 · B_HTF 비충돌)
        if (
            (not orig_c_registered)
            and (not b_htf_registered)
            and (not is_breakout_b)
            and bool(getattr(cfg, "ENABLE_TRACK_C_ATR", True))
            and len(df_15m) >= 35
        ):
            c_atr_bear_rs = to_float(getattr(cfg, "C_ATR_BEAR_MIN_RS_PCT", 3.0), 3.0)
            c_atr_bear_ok = (not is_bear_macro) or (rs_vs_btc >= c_atr_bear_rs)
            if (
                c_atr_bear_ok
                and price > ema20_1h * 0.995
                and ema20_1h_up
                and (2.0 <= change_24h <= 18.0)
                and atr14_15m > 0.0
            ):
                peak_slice = highs.iloc[-30:-3]
                if not peak_slice.empty:
                    peak_rel = int(np.argmax(peak_slice.values))
                    peak_abs = len(df_15m) - 30 + peak_rel
                    peak_high = to_float(highs.iloc[peak_abs], price)
                    pre_low_slice = lows.iloc[max(0, peak_abs - 27) : peak_abs]
                    if not pre_low_slice.empty:
                        pre_low = to_float(pre_low_slice.min(), price)
                        wave1_gain = peak_high - pre_low
                        wave1_atr = wave1_gain / atr14_15m
                        pb_slice = df_15m.iloc[peak_abs + 1 :]
                        if wave1_gain > 0.0 and wave1_atr >= 3.0 and (not pb_slice.empty):
                            pb_low = to_float(pb_slice["low"].min(), curr_l)
                            pb_atr = (peak_high - pb_low) / atr14_15m
                            fib_ret = (peak_high - pb_low) / max(wave1_gain, 1e-12)
                            ema_touch_ok = (
                                (pb_low <= ema20_15m + 0.5 * atr14_15m)
                                and (pb_low >= ema20_15m - 1.0 * atr14_15m)
                            )
                            curr_zone_ok = (
                                ema20_15m <= curr_c <= min(ema20_15m + 1.2 * atr14_15m, peak_high * 0.995)
                            )
                            if (
                                pb_atr >= 1.0
                                and fib_ret <= 0.62
                                and ema_touch_ok
                                and curr_zone_ok
                                and is_curr_healthy_bull
                                and (curr_c > prev_h)
                                and (recent_delta_sum > 0.0)
                                and (rsi6_15m <= 66.0)
                            ):
                                w1_vols = vols.iloc[max(0, peak_abs - 27) : peak_abs + 1]
                                pb_vols = vols.iloc[peak_abs + 1 : -1] if len(df_15m) > (peak_abs + 2) else vols.iloc[peak_abs + 1 :]
                                avg_w1_v = to_float(w1_vols.mean(), 1.0)
                                avg_pb_v = to_float(pb_vols.mean(), avg_w1_v)
                                pb_vol_dry_30pct = bool(avg_w1_v > 0.0 and avg_pb_v <= avg_w1_v * 0.70)
                                sc_c_atr = (
                                    74
                                    + (2 if wave1_atr >= 4.0 else 0)
                                    + (2 if pb_vol_dry_30pct else 0)
                                    + (2 if htf_aligned else 0)
                                    + (2 if obv_strong else 0)
                                )
                                sc_c_atr = min(82, sc_c_atr)
                                _register_candidate(
                                    "TRACK_C",
                                    "🚀 [Track C · ATR 정석 추세 눌림목 반등 (C-ATR)]",
                                    sc_c_atr,
                                    [
                                        f"1파 +{wave1_atr:.1f} ATR 상승 후 {fib_ret * 100:.0f}%({pb_atr:.1f} ATR) 20EMA 정석 눌림",
                                        f"1H EMA20 상승추세 지지 + 건전 반등 양봉(전봉 고점 돌파 · RSI6 {rsi6_15m:.1f})",
                                    ],
                                    vol_metric=max(bull_vol_2, 1.0),
                                    sub_strategy="C_ATR",
                                )

        # [Track A] 💎 TTM 스퀴즈 발사 & 델타 흡수 (BBW 하위20% · 24H VWAP · ADX14 · 약세장 완화)
        htf_ok_a = htf_bull
        rs_1h_ok_a = True
        if (
            (-5.0 <= change_24h < 12.0)
            and (not ab_overheat_blocked)
            and htf_ok_a
            and rs_1h_ok_a
            and (ppo15_turn_up or ppo15_bull)
            and bull_trigger_ok
            and bull_vol_2 >= 2.2
        ):
            min_bw = to_float(bb_width_pct.iloc[-10:-1].min(), 5.0)
            bbw_win96 = bb_width_pct.iloc[-min(len(bb_width_pct), 96):]
            bbw_p20 = float(np.percentile(bbw_win96.values, 20)) if not bbw_win96.empty else min_bw
            bbw_rel_ok_a = (min_bw <= bbw_p20) and (squeeze_bars >= 3)

            tp_15m = (highs + lows + closes) / 3.0
            vwap_num = (tp_15m * vols).rolling(96, min_periods=10).sum()
            vwap_den = vols.rolling(96, min_periods=10).sum().replace(0, np.nan)
            vwap_24h = (vwap_num / vwap_den).fillna(closes)
            vwap_prev_idx = -min(len(vwap_24h), 4)
            vwap_ok_a = (curr_c > to_float(vwap_24h.iloc[-1], curr_c)) and (to_float(vwap_24h.iloc[-1], 0.0) >= to_float(vwap_24h.iloc[vwap_prev_idx], 0.0))

            adx14, dip14, dim14 = _calc_adx14(df_15m)
            adx_ok_a = (adx14 >= 18.0) and (dip14 > dim14)

            box_hi_10 = to_float(highs.iloc[-10:-1].max(), price)
            breaking_squeeze_box = curr_c > box_hi_10 * 1.002
            headroom_ok_a = (curr_c > hi_48h_1h) or (((hi_48h_1h - price) / max(price, 1e-8)) * 100.0 >= 6.0)

            if (
                breaking_squeeze_box
                and bbw_rel_ok_a
                and vwap_ok_a
                and adx_ok_a
                and headroom_ok_a
                and (ttm_fired or (was_squeezed and cvd_absorption) or (min_bw <= 4.5 and cvd_absorption))
            ):
                sc_a = max(
                    15,
                    (
                        (33 if ttm_fired else (29 if was_squeezed else 26))
                        + (16 if bull_vol_2 >= 2.3 else 13)
                        + (15 if htf_aligned else 12)
                        + (14 if (cvd_absorption and obv_strong) else (9 if obv_strong else 5))
                        + (7 if (kdj_j_15m > kdj_j_prev and 35.0 <= rsi6_15m <= 70.0) else 4)
                    ),
                )
                r_a = [
                    f"TTM Squeeze({squeeze_bars}봉·BBW 하위20% {min_bw:.1f}%) + 24H VWAP 상향 돌파(ADX {adx14:.0f})",
                    f"건전 양봉 {bull_vol_2:.1f}배 + 15m CVD·OBV 매집 흡수 + 1H RS +{(coin_1h_pct - btc_1h_pct):.1f}%",
                ]
                _register_candidate(
                    "TRACK_A",
                    "💎 [Track A · TTM 스퀴즈 발사 & 델타 흡수 초입]" if ttm_fired else "💎 [Track A · 박스권 초응축 & 델타 매집 초입]",
                    sc_a,
                    r_a,
                    vol_metric=bull_vol_2,
                )

        # [Track H] 🧬 Top 5 급등 DNA 자동 적응 트랙 (서킷브레이커 삭제 · 전 구간 상시 탐색)
        if (
            htf_bull
            and curr_c >= ma20_15m_val
            and (-5.0 <= change_24h < 12.0)
            and oi_ratio >= 15.0
            and funding_8h_pct <= 0.010
            and rsi6_15m < 72.0
            and kdj_j_15m < 82.0
            and ma20_disp_pct < 5.0
            and (ppo15_turn_up or ppo15_bull)
        ):
            dna_f = _load_active_top5_dna_formula(macro_regime=macro_regime)
            if dna_f:
                min_bw_h = to_float(bb_width_pct.iloc[-10:-1].min(), 8.0)
                v_pre_rec = to_float(vols.iloc[-7:-1].mean(), 1.0)
                v_pre_old = to_float(vols.iloc[-25:-7].mean(), v_pre_rec)
                pre_dry_h = v_pre_rec / max(v_pre_old, 1e-8)

                short_hi_12 = to_float(highs.iloc[-13:-1].max(), price)
                req_lvol = max(1.8, to_float(dna_f.get("launch_vol_min"), 2.0))
                has_launch_trigger = (
                    bull_trigger_ok
                    and (curr_c > prev_c)
                    and (curr_c >= short_hi_12 * 0.990)
                    and (bull_vol_2 >= req_lvol)
                    and (recent_delta_sum > 0)
                )

                if has_launch_trigger:
                    chart_checks = [
                        ("응축", min_bw_h <= min(9.0, to_float(dna_f.get("bb_width_max"), 9.0))),
                        ("거래량건조", pre_dry_h <= min(0.90, to_float(dna_f.get("vol_dry_max"), 0.90))),
                        ("직전RSI", to_float(dna_f.get("pre_rsi_min"), 25.0) <= rsi6_prev <= min(65.0, to_float(dna_f.get("pre_rsi_max"), 65.0))),
                        ("1H이격", to_float(dna_f.get("ma20_1h_dist_min"), -4.0) <= dist_1h_ma20 <= to_float(dna_f.get("ma20_1h_dist_max"), 5.5)),
                    ]
                    matched_names = [nm for nm, ok in chart_checks if ok]
                    match_cnt = len(matched_names)

                    if match_cnt == 4:
                        ov_h = _get_supply_overlay()
                        h_supply_ok = (
                            (oi_q["quadrant"] == "Q1")
                            or (has_index_ref and basis_pct <= 0.10)
                            or (to_float(ov_h.get("ls_divergence"), 0.0) >= 1.25)
                        )
                        if h_supply_ok:
                            sc_h = (
                                34
                                + (16 if bull_vol_2 >= req_lvol * 1.25 else 12)
                                + (13 if obv_strong else 8)
                                + (13 if htf_aligned else 10)
                                + (7 if (kdj_j_15m > kdj_j_prev and rsi6_15m > rsi6_prev) else 4)
                            )
                            dom_tag = str(dna_f.get("dominant_tag") or "Top 5 급등 DNA")
                            _register_candidate(
                                "TRACK_H",
                                f"🧬 [Track H · Top 5 급등 DNA 자동학습 포착 ({dom_tag})]",
                                sc_h,
                                [
                                    f"최근 14일 {macro_regime} 정제 DNA 5/5 일치 ({', '.join(matched_names)}·발사양봉)",
                                    f"수급 정밀({oi_q['quadrant']}/베이시스 {basis_pct:+.2f}%/이격도 {to_float(ov_h.get('ls_divergence'), 0.0):.2f}) + 양봉 {bull_vol_2:.1f}x",
                                ],
                                vol_metric=bull_vol_2,
                            )

    if not short_candidates:
        return None

    # [최종 정예 관문] 1W(주봉) · 1D(일봉) PPO + 공통 수급 오버레이 + 오더플로우 방패 결합
    df_1d, df_1w = _get_1d_1w()
    ov_short = _get_supply_overlay()
    of_res = _eval_entry_orderflow(ov_short)
    if of_res.get("veto_long_entry"):
        return None
    of_pos_adj = max(0, int(of_res.get("score_adj", 0)))
    of_neg_adj = min(0, int(of_res.get("score_adj", 0)))
    # 단기 과열/현물이탈 중복 감점 -5점 캡 (postmortem / supply_overlay / 1W·1D 감점은 독립 유지!)
    combined_ovh_pen = max(-5, int(rsi_chase_pen) + of_neg_adj)
    ovh_delta = combined_ovh_pen - int(rsi_chase_pen)

    verified_candidates = []
    for cand in short_candidates:
        mtf_s = _evaluate_weekly_daily_pro_filter(
            price,
            df_1d,
            df_1w,
            mode="SHORT",
            track_type=cand["track_type"],
            funding_pct=funding_pct,
        )
        if not mtf_s["allow"]:
            continue
        # 통합 양수 알파 단일 +5점 캡 (기존 구조알파 + 현물주도 +3 + 진성박스 +3 + 스텔스매집 +3)
        final_pos_alpha = min(5, int(cand.get("pos_alpha_raw", 0)) + of_pos_adj)
        alpha_delta = final_pos_alpha - int(cand.get("capped_pos_alpha", 0))
        final_sc = int(np.clip(cand["raw_score"] + alpha_delta + ovh_delta + mtf_s["score_adj"] + ov_short["score_adj"], 0, 99))
        cand_sub = str(cand.get("sub_strategy") or "")
        if cand_sub == "B_HTF" and is_bear_macro:
            req_cut = max(short_cut, int(getattr(cfg, "B_HTF_BEAR_SCORE_CUT", 92)))
            b_htf_of_ok = (
                (of_res.get("state") == "SPOT_LED_BULL")
                or (to_float(of_res.get("fut_taker_buy_pct"), 0.0) >= 54.0)
                or ((not of_res.get("data_ok")) and rs_vs_btc >= 7.0)
            )
            if not b_htf_of_ok:
                continue
        else:
            # 하락장 Track G 89점 예외 할인 제거 -> TRACK_F만 short_fg_cut 적용
            req_cut = short_fg_cut if cand["track_type"] == "TRACK_F" else short_cut
        if final_sc < req_cut:
            continue
        of_notes = [of_res["reason"]] if of_res.get("reason") else []
        merged_reasons = list(cand["reasons"][:2]) + of_notes + list(ov_short["reasons"][:1]) + list(mtf_s["reasons"]) + list(cand["reasons"][2:])
        cand["score"] = final_sc
        cand["reasons"] = merged_reasons[:4]
        cand["htf_tag"] = mtf_s["htf_tag"]
        verified_candidates.append(cand)

    if not verified_candidates:
        return None

    # 본선 트랙(Track A~G) 통과 시 우선 채택, 본선 탈락 시 Track H 안전망 채택
    verified_candidates.sort(
        key=lambda x: (0 if x.get("track_type") == "TRACK_H" else 1, x["score"]),
        reverse=True,
    )
    best = verified_candidates[0]

    # BTC 큰 하락(BTC_BEAR_MACRO) 약반등 포착 단기 종목은 TP 0.78배 보수적 산출
    is_bear_bounce_entry = bool(is_bear_macro)
    tp_scale = 0.78 if is_bear_bounce_entry else (0.88 if oi_q["squeeze_warn"] else 1.0)
    tps, tp_pcts, tp_labels = _calculate_resistance_based_tps(price, df_15m, df_1h, conservative_scale=tp_scale)
    stop_price = round_price_sig(price * (1.0 - FIXED_SL_PCT / 100.0))
    final_htf_status = f"{best['htf_tag']} · {htf_status}" if best.get("htf_tag") else htf_status
    cb_short, cb_basis_short = _compute_adaptive_trailing_callback(
        False, df_1h, df_1d=df_1d, df_4h=None, market_cap_m=ov_short.get("market_cap_m", 0.0)
    )

    return {
        "symbol": symbol,
        "base_coin": base_coin,
        "track_type": best["track_type"],
        "sub_strategy": str(best.get("sub_strategy") or ""),
        "is_long_term": False,
        "macro_regime": macro_regime,
        "bear_bounce_entry": is_bear_bounce_entry,
        "position_horizon": "단기·스윙 포지션",
        "track_title": best["track_title"],
        "score": best["score"],
        "price": price,
        "change_24h": round(change_24h, 2),
        "turnover_m": round(turnover_m, 1),
        "oi_m": round(oi_m, 1),
        "oi_ratio": oi_ratio,
        "market_cap_m": ov_short["market_cap_m"],
        "oi_mc_pct": ov_short["oi_mc_pct"],
        "turn_mc_pct": ov_short["turn_mc_pct"],
        "ls_source": ov_short["ls_source"],
        "top_ls": ov_short["top_ls"],
        "retail_ls": ov_short["retail_ls"],
        "ls_divergence": ov_short["ls_divergence"],
        "funding_pct": funding_pct,
        "funding_interval_h": round(funding_interval_h, 2),
        "funding_8h_pct": funding_8h_pct,
        "orderflow": of_res,
        "btc_1h_pct": btc_1h_pct,
        "htf_status": final_htf_status,
        "rsi6_15m": rsi6_15m,
        "kdj_j_15m": kdj_j_15m,
        "ppo_15m": ppo15_now,
        "vol_mult": best.get("vol_metric", bull_vol_2),
        "swing_high_line": swing_high_ref,
        "entry_low": round_price_sig(price * 0.9970),
        "entry_high": round_price_sig(price * 1.0015),
        "stop_price": stop_price,
        "sl_pct": FIXED_SL_PCT,
        "sl_note": f"고정손절(-{FIXED_SL_PCT}%)",
        "tp3_partial_pct": int(round(float(getattr(cfg, "SHORT_TP3_PARTIAL_WEIGHT", 0.35)) * 100)),
        "trail_drop_pct": float(policy.get("short_tp3_trail_drop", 5.5)),
        "trailing_callback_pct": cb_short,
        "trailing_callback_basis": cb_basis_short,
        "tps": tps,
        "tp_pcts": tp_pcts,
        "tp_labels": tp_labels,
        "reasons": best["reasons"][:4],
        "reason_str": " / ".join(best["reasons"][:4]),
    }
# === END OF FILE ===
