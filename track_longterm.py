import numpy as np
import pandas as pd

from config import to_float, round_price_sig, trim_unclosed_candle
from api import fetch_klines


# =============================================================================
# 1. 공용 기술적 지표 & 건전 양봉 필터 (단기·장기 전 트랙 공용)
# =============================================================================
def _calc_rsi(series, period=6):
    """[치명 버그 수정] 연속 상승으로 down==0(up>0)일 때 50.0이 아닌 100.0 반환 (Wilder adjust=False)"""
    s = pd.to_numeric(series, errors="coerce").astype(float)
    delta = s.diff()
    up = delta.clip(lower=0.0).ewm(com=period - 1, adjust=False, min_periods=period).mean()
    down = (-1.0 * delta.clip(upper=0.0)).ewm(com=period - 1, adjust=False, min_periods=period).mean()
    rs = up / down.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~((down == 0.0) & (up > 0.0)), 100.0)
    rsi = rsi.where(~((down == 0.0) & (up == 0.0)), 50.0)
    return rsi.fillna(50.0).clip(0.0, 100.0)


def _calc_kdj_j(df, n=9):
    low_n = df["low"].rolling(n, min_periods=3).min()
    high_n = df["high"].rolling(n, min_periods=3).max()
    denom = (high_n - low_n).replace(0, np.nan)
    rsv = ((df["close"] - low_n) / denom * 100.0).fillna(50.0)
    k = rsv.ewm(com=2, adjust=False).mean()
    d = k.ewm(com=2, adjust=False).mean()
    return (3.0 * k - 2.0 * d).fillna(50.0)


def _calc_ppo(series, fast=12, slow=26, signal=9):
    """비율 오실레이터 PPO (12, 26, 9 EMA) — 비숫자·0 이하 나눗셈 안전 방어"""
    s = pd.to_numeric(series, errors="coerce").astype(float)
    ema_fast = s.ewm(span=fast, adjust=False, min_periods=min(fast, 4)).mean()
    ema_slow = s.ewm(span=slow, adjust=False, min_periods=min(slow, 6)).mean()
    denom = ema_slow.where(ema_slow > 0.0, np.nan)
    ppo = ((ema_fast - ema_slow) / denom) * 100.0
    ppo = ppo.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    sig = ppo.ewm(span=signal, adjust=False, min_periods=min(signal, 3)).mean().fillna(0.0)
    hist = (ppo - sig).fillna(0.0)
    return ppo, sig, hist


def _calc_shifted_vol_ratios(vols, window=20):
    """직전 N봉 평균(shift 1) 대비 거래량 배수 산출 (현재 폭발 봉의 자기 평균 왜곡 제거)"""
    raw_ma = vols.rolling(window, min_periods=5).mean()
    prev_ma = raw_ma.shift(1).fillna(raw_ma).replace(0, np.nan)
    return (vols / prev_ma).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _is_healthy_bull_candle(o, h, l, c, max_uwick=0.45, min_clv=0.0, min_body_pct=0.15):
    """윗꼬리 피뢰침(Shooting Star) 및 1틱 초반 노이즈 양봉 원천 차단"""
    if o <= 0 or c <= o:
        return False
    body_pct = ((c - o) / o) * 100.0
    if body_pct < min_body_pct:
        return False
    rng = max(h - l, 1e-12)
    uwick = (h - max(o, c)) / rng
    clv = ((c - l) - (h - c)) / rng
    return (uwick <= max_uwick) and (clv >= min_clv)


def _max_healthy_bull_vol_ratio(
    opens,
    highs,
    lows,
    closes,
    vol_ratios,
    lookback=2,
    strict_gt=True,
    max_uwick=0.45,
    min_clv=0.0,
):
    """최근 lookback 봉 중 '피뢰침이 아닌 건전한 양봉'의 거래량 배수 최대값만 인정"""
    if len(vol_ratios) == 0:
        return 0.0
    o_s = opens.iloc[-lookback:].astype(float)
    h_s = highs.iloc[-lookback:].astype(float)
    l_s = lows.iloc[-lookback:].astype(float)
    c_s = closes.iloc[-lookback:].astype(float)
    vr_s = vol_ratios.iloc[-lookback:].astype(float)

    rng = (h_s - l_s).replace(0, np.nan)
    uwick = ((h_s - np.maximum(o_s, c_s)) / rng).fillna(0.0)
    clv = (((c_s - l_s) - (h_s - c_s)) / rng).fillna(0.0)
    dir_ok = (c_s > o_s) if strict_gt else (c_s >= o_s)
    mask = dir_ok & (uwick <= max_uwick) & (clv >= min_clv)

    bull_vals = vr_s[mask]
    if bull_vals.empty:
        return 0.0
    return round(float(bull_vals.max()), 2)


# =============================================================================
# 2. 주봉(1W) · 일봉(1D) 로더 및 탑다운 프로 필터
# =============================================================================
def _resample_1d_to_1w(df_1d):
    if df_1d is None or df_1d.empty or len(df_1d) < 14:
        return pd.DataFrame()
    try:
        tmp = df_1d.copy()
        dt_utc = pd.to_datetime(tmp["timestamp"], unit="ms", utc=True)
        tmp["week_start"] = dt_utc.dt.floor("D") - pd.to_timedelta(dt_utc.dt.weekday, unit="D")
        grouped = tmp.groupby("week_start", as_index=False).agg({
            "timestamp": "first",
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        return grouped.sort_values("timestamp", ascending=True).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def _fetch_1d_and_1w(symbol, limit_1d=180, limit_1w=60):
    df_1d = fetch_klines(symbol, interval="D", limit=limit_1d)
    df_1w = fetch_klines(symbol, interval="W", limit=limit_1w)
    if (df_1w is None or df_1w.empty or len(df_1w) < 4) and (df_1d is not None and len(df_1d) >= 21):
        df_1w = _resample_1d_to_1w(df_1d)
    return df_1d, df_1w


def _evaluate_weekly_daily_pro_filter(
    price,
    df_1d,
    df_1w,
    mode="LONG",
    track_type="TRACK_D",
    sub_strategy="",
    funding_pct=0.0,
):
    """
    [전문 트레이더 주봉(1W) · 일봉(1D) 탑다운 + PPO + 상단 일봉 20MA 저항벽 검증]
    - 바닥 반전 장기 전략(D4·D5·D6)은 자체 4H OBV 돌파·다이버전스 검증을 신뢰하여 obv1d_dead 예외 허용
    - 신규 상장 코인(1W < 4주)에 1D PPO·OBV 강세 최대 +2점 대체 인정
    """
    out = {"allow": True, "score_adj": 0, "htf_tag": "", "reasons": [], "block_reason": ""}
    sub_upper = str(sub_strategy or "").upper()
    is_spring_d6 = "D6" in sub_upper
    is_bottom_reversal_d = any(k in sub_upper for k in ("D4", "D5", "D6"))

    has_1d = df_1d is not None and not df_1d.empty and len(df_1d) >= 14
    dist_1d_ma20 = 0.0
    ma20_1d_falling = False
    dd_30d_pct = 0.0
    dd_macro_pct = 0.0
    made_new_30d_low_recently = False
    has_floor_base = False
    obv1d_alive = True
    obv1d_dead = False
    obv1d_rising_5d = True
    daily_bull = False
    daily_close_above_ma20 = True
    ppo1d_zero_up = False
    ppo1d_turn_up = False
    ppo1d_bear_accel = False

    if has_1d:
        c1d = df_1d["close"].astype(float)
        h1d = df_1d["high"].astype(float)
        l1d = df_1d["low"].astype(float)
        v1d = df_1d["volume"].astype(float).fillna(0.0)

        ma20_1d_s = c1d.rolling(20, min_periods=7).mean()
        ma20_1d = to_float(ma20_1d_s.iloc[-1], price)
        ma20_1d_prev3 = to_float(ma20_1d_s.iloc[-min(len(ma20_1d_s), 4)], ma20_1d)
        ma20_1d_falling = ma20_1d < ma20_1d_prev3 * 0.998
        dist_1d_ma20 = ((price - ma20_1d) / max(ma20_1d, 1e-8)) * 100.0
        daily_bull = price >= ma20_1d * 0.99
        daily_close_above_ma20 = to_float(c1d.iloc[-1], price) > ma20_1d

        win_30 = min(len(df_1d), 30)
        hi_30d = to_float(h1d.iloc[-win_30:].max(), price)
        lo_30d = to_float(l1d.iloc[-win_30:].min(), price)
        dd_30d_pct = ((hi_30d - price) / max(hi_30d, 1e-8)) * 100.0
        lo_recent_4d = to_float(l1d.iloc[-4:].min(), price)
        made_new_30d_low_recently = lo_recent_4d <= lo_30d * 1.005

        macro_hi_1d = to_float(h1d.max(), price)
        dd_macro_pct = ((macro_hi_1d - price) / max(macro_hi_1d, 1e-8)) * 100.0

        if len(df_1d) >= 14:
            base_hi = to_float(h1d.iloc[-14:-2].max(), price)
            base_lo = to_float(l1d.iloc[-14:-2].min(), price)
            base_range_pct = ((base_hi - base_lo) / max(base_lo, 1e-8)) * 100.0
            has_floor_base = (not made_new_30d_low_recently) or (base_range_pct <= 30.0)
        else:
            has_floor_base = not made_new_30d_low_recently

        obv1d = (np.sign(c1d.diff().fillna(0.0)) * v1d).cumsum()
        obv1d_ma20 = obv1d.rolling(20, min_periods=7).mean()
        obv1d_alive = to_float(obv1d.iloc[-1]) >= to_float(obv1d_ma20.iloc[-1])
        obv1d_rising_5d = to_float(obv1d.iloc[-1]) > to_float(obv1d.iloc[-min(len(obv1d), 5)])
        obv1d_rising_7d = to_float(obv1d.iloc[-1]) >= to_float(obv1d.iloc[-min(len(obv1d), 7)])
        obv1d_dead = (not obv1d_alive) and (not obv1d_rising_7d)

        if len(df_1d) >= 30:
            p1d, s1d, h1d_ppo = _calc_ppo(c1d, 12, 26, 9)
            p1d_now, s1d_now = to_float(p1d.iloc[-1]), to_float(s1d.iloc[-1])
            h1d_now, h1d_prev = to_float(h1d_ppo.iloc[-1]), to_float(h1d_ppo.iloc[-2])
            ppo1d_zero_up = (p1d_now > 0.0) and (p1d_now >= s1d_now)
            ppo1d_turn_up = (h1d_now > h1d_prev) and (p1d_now >= to_float(p1d.iloc[-2]))
            ppo1d_bear_accel = (p1d_now < 0.0) and (p1d_now < s1d_now) and (h1d_now < h1d_prev)

    has_1w = df_1w is not None and not df_1w.empty and len(df_1w) >= 4
    dist_1w_ma10 = 0.0
    dd_3w_pct = 0.0
    dd_12w_pct = 0.0
    making_weekly_ll = False
    weekly_red_body = False
    consec_red_3w = False
    weekly_blowoff_top = False
    weekly_floor_hold = False
    weekly_spring_hammer = False
    weekly_ma10_reclaim = False
    weekly_bull_trend = False
    obv1w_rising = True
    ppo1w_zero_up = False
    ppo1w_turn_up = False
    ppo1w_bear_accel = False

    if has_1w:
        o1w = df_1w["open"].astype(float)
        h1w = df_1w["high"].astype(float)
        l1w = df_1w["low"].astype(float)
        c1w = df_1w["close"].astype(float)
        v1w = df_1w["volume"].astype(float).fillna(0.0)

        w_open, w_close = to_float(o1w.iloc[-1], price), to_float(c1w.iloc[-1], price)
        w_high, w_low = to_float(h1w.iloc[-1], price), to_float(l1w.iloc[-1], price)
        w_range = max(w_high - w_low, 1e-10)
        w_lwick = (min(w_open, w_close) - w_low) / w_range

        ma10_1w = to_float(c1w.rolling(10, min_periods=4).mean().iloc[-1], price)
        dist_1w_ma10 = ((price - ma10_1w) / max(ma10_1w, 1e-8)) * 100.0

        obv1w = (np.sign(c1w.diff().fillna(0.0)) * v1w).cumsum()
        obv1w_rising = to_float(obv1w.iloc[-1]) >= to_float(obv1w.iloc[-min(len(obv1w), 4)])

        hi_3w = to_float(h1w.iloc[-min(len(h1w), 3):].max(), price)
        dd_3w_pct = ((hi_3w - price) / max(hi_3w, 1e-8)) * 100.0
        hi_12w = to_float(h1w.iloc[-min(len(h1w), 12):].max(), price)
        dd_12w_pct = ((hi_12w - price) / max(hi_12w, 1e-8)) * 100.0
        prev_w_low = to_float(l1w.iloc[-2], price)
        making_weekly_ll = w_low < prev_w_low * 0.995
        weekly_red_body = (w_close < w_open) and (w_lwick < 0.35)
        consec_red_3w = len(df_1w) >= 4 and all(to_float(c1w.iloc[-i]) < to_float(o1w.iloc[-i]) for i in (2, 3, 4))

        weekly_spring_hammer = making_weekly_ll and (w_lwick >= 0.42) and (w_close >= prev_w_low * 1.002) and (w_close >= w_open * 0.995)

        v1w_ma = to_float(v1w.iloc[-min(len(v1w), 12):-1].mean(), 0.0)
        if v1w_ma > 0:
            for idx in (-1, -2):
                if abs(idx) <= len(df_1w):
                    bo_o, bo_h, bo_l, bo_c, bo_v = (
                        to_float(o1w.iloc[idx]), to_float(h1w.iloc[idx]),
                        to_float(l1w.iloc[idx]), to_float(c1w.iloc[idx]), to_float(v1w.iloc[idx]),
                    )
                    uwick = (bo_h - max(bo_o, bo_c)) / max(bo_h - bo_l, 1e-10)
                    if uwick >= 0.62 and bo_c < bo_o and bo_v >= v1w_ma * 2.2 and bo_h >= ma10_1w * 1.15:
                        weekly_blowoff_top = True
                        break

        if len(df_1w) >= 6:
            recent_2w_l = to_float(l1w.iloc[-2:].min(), w_low)
            prior_6w_l = to_float(l1w.iloc[-min(len(df_1w), 8):-2].min(), w_low)
            weekly_floor_hold = (recent_2w_l >= prior_6w_l * 0.985) and (w_close >= w_open or w_lwick >= 0.45)

        weekly_ma10_reclaim = (price >= ma10_1w * 0.99) and (to_float(c1w.iloc[-2], price) <= ma10_1w * 1.03) and (w_close >= w_open)
        weekly_bull_trend = (price >= ma10_1w * 0.99) and (w_close >= w_open or w_lwick >= 0.40)

        if len(df_1w) >= 14:
            p1w, s1w, h1w_ppo = _calc_ppo(c1w, 12, 26, 9)
            p1w_now, s1w_now = to_float(p1w.iloc[-1]), to_float(s1w.iloc[-1])
            h1w_now, h1w_prev = to_float(h1w_ppo.iloc[-1]), to_float(h1w_ppo.iloc[-2])
            ppo1w_zero_up = (p1w_now > 0.0) and (p1w_now >= s1w_now)
            ppo1w_turn_up = (h1w_now > h1w_prev) and (p1w_now >= to_float(p1w.iloc[-2]))
            ppo1w_bear_accel = (p1w_now < 0.0) and (p1w_now < s1w_now) and (h1w_now < h1w_prev)

    if mode == "LONG":
        if has_1d:
            if (not is_spring_d6) and made_new_30d_low_recently and dd_30d_pct >= 45.0:
                out.update({"allow": False, "block_reason": f"1D 신저가 폭락 진행형(-{dd_30d_pct:.0f}%)"})
                return out
            if "D1" in sub_upper and ((not obv1d_alive) or (not daily_close_above_ma20)):
                out.update({"allow": False, "block_reason": "D1 1D 종가>MA20 또는 OBV 생환 미달"})
                return out
            if ("D4" in sub_upper or "D5" in sub_upper) and (not obv1d_rising_5d):
                out.update({"allow": False, "block_reason": "1D OBV 5일 상승 전환(obv1d[-1] > obv1d[-5]) 미달"})
                return out
            if obv1d_dead and (not is_bottom_reversal_d):
                out.update({"allow": False, "block_reason": "1D OBV 하락 이탈(물량 떠넘기기 의심)"})
                return out
            ma20_cut = -15.0 if is_bottom_reversal_d else -12.0
            if dist_1d_ma20 <= ma20_cut:
                out.update({"allow": False, "block_reason": f"1D 20MA 극단 역배열({dist_1d_ma20:+.1f}%)"})
                return out

        if has_1w:
            if dd_12w_pct >= 80.0:
                out.update({"allow": False, "block_reason": f"1W 12주 고점 대비 -{dd_12w_pct:.0f}% 붕괴(상폐·좀비 리스크)"})
                return out
            if is_spring_d6:
                if weekly_red_body and (dd_3w_pct >= 45.0 or consec_red_3w):
                    out.update({"allow": False, "block_reason": f"1W 주봉 음봉 붕괴 미해소(-{dd_3w_pct:.0f}%)"})
                    return out
            else:
                if (dd_3w_pct >= 45.0 and making_weekly_ll) or (consec_red_3w and weekly_red_body and making_weekly_ll):
                    out.update({"allow": False, "block_reason": f"1W 주봉 수직 붕괴 진행형(-{dd_3w_pct:.0f}%)"})
                    return out
                if ppo1w_bear_accel and dd_3w_pct >= 35.0 and making_weekly_ll:
                    out.update({"allow": False, "block_reason": "1W 주봉 PPO 하락 가속 붕괴"})
                    return out
            if weekly_blowoff_top:
                out.update({"allow": False, "block_reason": "1W 주봉 고점 피뢰침 설거지 직후"})
                return out
            if (not is_spring_d6) and dist_1w_ma10 <= -35.0 and not has_floor_base:
                out.update({"allow": False, "block_reason": f"1W 10MA 극단 괴리({dist_1w_ma10:+.1f}%)"})
                return out

            if ppo1w_zero_up:
                out["score_adj"] += 4
                out["reasons"].append("1W 주봉 PPO 0선 위 상승체제 안착")
            elif weekly_spring_hammer:
                out["score_adj"] += 4
                out["reasons"].append("1W 주봉 신저가 스윕 후 긴 아래꼬리 스프링 복귀")
            elif weekly_ma10_reclaim:
                out["score_adj"] += 4
                out["reasons"].append("1W 주봉 10MA 추세 전환 초입 확인")
            elif weekly_floor_hold and (obv1w_rising or ppo1w_turn_up):
                out["score_adj"] += 3
                out["reasons"].append("1W 주봉 바닥 방어 + PPO·OBV 상방 전환")
            elif ppo1w_turn_up:
                out["score_adj"] += 2
                out["reasons"].append("1W 주봉 PPO 바닥 히스토그램 상방 턴")
            elif weekly_bull_trend:
                out["score_adj"] += 2
                out["reasons"].append("1W 주봉 상승 추세 안착")

            if is_spring_d6 or weekly_spring_hammer:
                out["htf_tag"] = "1W스프링·1D탈환"
            elif ppo1w_zero_up and (daily_bull or ppo1d_zero_up):
                out["htf_tag"] = "1W·1D PPO 0선강세"
            elif weekly_bull_trend and daily_bull:
                out["htf_tag"] = "1W상승·1D정배열"
            elif weekly_floor_hold or obv1w_rising or ppo1w_turn_up:
                out["htf_tag"] = "1W바닥숙성·PPO반전"
            else:
                out["htf_tag"] = "1W·1D바닥전환"

            if has_1d and ppo1d_zero_up and not ppo1w_zero_up:
                out["score_adj"] += 1
                if len(out["reasons"]) < 2:
                    out["reasons"].append("1D 일봉 PPO 0선 돌파 모멘텀 정렬")
        else:
            out["htf_tag"] = "1D스프링탈환" if is_spring_d6 else ("1D PPO강세" if ppo1d_zero_up else "4H·1D매집")
            if has_1d:
                if ppo1d_zero_up and obv1d_alive:
                    out["score_adj"] += 2
                    out["reasons"].append("신규상장 1D 일봉 PPO 0선 돌파·OBV 매집 정렬")
                elif (ppo1d_turn_up or daily_bull) and obv1d_alive:
                    out["score_adj"] += 1
                    out["reasons"].append("신규상장 1D 일봉 추세 반전·OBV 생존 확인")

        if has_1d and dd_macro_pct >= 60.0 and funding_pct <= -0.005:
            out["score_adj"] += 1
            out["reasons"].append(f"심층 낙폭(-{dd_macro_pct:.0f}%) + 음수펀딩 숏함정 역발상 연료")
        elif has_1d and obv1d_alive and not out["reasons"]:
            out["reasons"].append("1D 일봉 OBV 매집 생존 확인")

        out["score_adj"] = int(min(5, out["score_adj"]))
        return out

    tk = str(track_type or "TRACK_A").upper()
    if has_1w:
        crash_cut = 65.0 if tk == "TRACK_E" else 50.0
        if dd_3w_pct >= crash_cut and making_weekly_ll and weekly_red_body:
            out.update({"allow": False, "block_reason": f"1W 주봉 수직 폭락 차단(-{dd_3w_pct:.0f}%)"})
            return out
        if weekly_blowoff_top:
            out.update({"allow": False, "block_reason": "1W 주봉 고점 피뢰침 설거지 차단"})
            return out

    if has_1d and tk in ("TRACK_A", "TRACK_B", "TRACK_G", "TRACK_H"):
        if made_new_30d_low_recently and dd_30d_pct >= 45.0 and dist_1d_ma20 <= -10.0:
            out.update({"allow": False, "block_reason": f"1D 신저가 폭락 역배열 차단(-{dd_30d_pct:.0f}%)"})
            return out

    if has_1w and has_1d:
        if (weekly_bull_trend or ppo1w_zero_up) and (daily_bull or ppo1d_zero_up):
            out["score_adj"] = 3
            out["htf_tag"] = "1W·1D PPO강세" if (ppo1w_zero_up or ppo1d_zero_up) else "1W상승·1D강세"
            out["reasons"].append("1W 주봉·1D 일봉 PPO 상위 추세 정렬 우위")
        elif (weekly_ma10_reclaim or weekly_floor_hold or weekly_spring_hammer or ppo1w_turn_up) and (dist_1d_ma20 >= -3.0 or ppo1d_turn_up):
            out["score_adj"] = 2
            out["htf_tag"] = "1W바닥지지·1D PPO회복"
        elif dist_1w_ma10 <= -8.0 and dist_1d_ma20 <= -4.0:
            out["score_adj"] = -2 if tk == "TRACK_E" else -4
            out["htf_tag"] = "1W·1D역배열(단기반등)"
            out["reasons"].append("⚠️ 1W·1D 상위 역배열 구간(단기 저항 주의)")
        else:
            out["htf_tag"] = "1W중립·1D강세" if daily_bull else "1W횡보·1D중립"
    elif has_1d:
        out["htf_tag"] = "1D PPO강세" if ppo1d_zero_up else ("1D강세" if daily_bull else "1D조정")

    if has_1d and tk in ("TRACK_A", "TRACK_B", "TRACK_F", "TRACK_G", "TRACK_H"):
        if (-9.5 <= dist_1d_ma20 <= -2.0) and ma20_1d_falling:
            out["score_adj"] -= 3
            if "역배열" not in out["htf_tag"]:
                out["reasons"].append(f"⚠️ 상단 1D 20MA 저항벽({abs(dist_1d_ma20):.1f}% 위) 근접 경계")

    if has_1d and ppo1d_bear_accel and tk in ("TRACK_A", "TRACK_B", "TRACK_G", "TRACK_H") and dist_1d_ma20 <= -6.0:
        out["score_adj"] -= 2

    return out


# =============================================================================
# 3. 장기 매크로 TP 산출 & 장기 포지션 Track D1~D6 엔진
# =============================================================================
def _calculate_macro_longterm_tps(
    price,
    turnover_m,
    oi_m,
    df_4h,
    df_1d,
    df_1w=None,
    market_cap_m=0.0,
    macro_regime="BTC_NEUTRAL_MACRO",
):
    """실제 시가총액(market_cap_m) 우선 Tier 분류 + 상승장 TP3 자동 확장(최대 140%)"""
    h4 = df_4h["high"].astype(float)
    l4 = df_4h["low"].astype(float)
    box_h_30d = to_float(h4.max(), price * 1.15)
    box_l_30d = to_float(l4.min(), price * 0.85)
    box_span = max(box_h_30d - box_l_30d, price * 0.12)

    if df_1d is not None and not df_1d.empty and len(df_1d) >= 15:
        h1d = df_1d["high"].astype(float)
        l1d = df_1d["low"].astype(float)
        c1d = df_1d["close"].astype(float)
        macro_h_120d = to_float(h1d.max(), box_h_30d * 1.6)
        atr_1d_pct = to_float(((h1d - l1d) / c1d.replace(0, np.nan)).tail(20).mean(), 0.065) * 100.0
    else:
        macro_h_120d = box_h_30d * 1.75
        atr_1d_pct = 6.5

    weekly_res_pct = 0.0
    if df_1w is not None and not df_1w.empty and len(df_1w) >= 6:
        h1w = df_1w["high"].astype(float)
        w_peaks = [
            ((float(h1w.iloc[i]) - price) / price * 100.0)
            for i in range(1, len(h1w) - 1)
            if float(h1w.iloc[i]) > price * 1.45 and float(h1w.iloc[i]) >= float(h1w.iloc[i - 1 : i + 2].max())
        ]
        if w_peaks:
            weekly_res_pct = sorted(w_peaks)[0]

    mc_m = to_float(market_cap_m, 0.0)
    if mc_m >= 1.0:
        if mc_m < 35.0:
            tier_lbl, tier_mult, tp3_min_cap, tp3_max_cap = "Tier1 초소형확장", 1.18, 78.0, 110.0
        elif mc_m < 180.0:
            tier_lbl, tier_mult, tp3_min_cap, tp3_max_cap = "Tier2 계단식확장", 1.04, 70.0, 96.0
        else:
            tier_lbl, tier_mult, tp3_min_cap, tp3_max_cap = "Tier3 중대형추세확장", 0.92, 65.0, 86.0
    else:
        size_proxy = max(to_float(turnover_m, 0.0), to_float(oi_m, 0.0) * 4.5)
        if size_proxy < 12.0:
            tier_lbl, tier_mult, tp3_min_cap, tp3_max_cap = "Tier1 초대형확장", 1.18, 78.0, 110.0
        elif size_proxy < 45.0:
            tier_lbl, tier_mult, tp3_min_cap, tp3_max_cap = "Tier2 계단식확장", 1.04, 70.0, 96.0
        else:
            tier_lbl, tier_mult, tp3_min_cap, tp3_max_cap = "Tier3 중형추세확장", 0.92, 65.0, 86.0

    is_bull_macro = str(macro_regime or "").upper() == "BTC_BULL_MACRO"
    tp3_hard_cap = 140.0 if is_bull_macro else 110.0
    if is_bull_macro:
        tp3_max_cap = min(140.0, tp3_max_cap + 30.0)

    macro_scale = float(np.clip((atr_1d_pct / 5.8) * tier_mult, 0.85, 1.35))

    fib1618_pct = ((box_h_30d + box_span * 0.618) - price) / price * 100.0
    p1_pct = round(float(np.clip(max(18.0, fib1618_pct * 0.65, 19.0 * macro_scale), 18.0, 25.0)), 1)

    fib2618_pct = ((box_h_30d + box_span * 1.618) - price) / price * 100.0
    macro_mid_pct = ((macro_h_120d - price) / price * 100.0) * 0.45
    p2_base = max(p1_pct + 15.0, fib2618_pct * 0.52, macro_mid_pct, 37.0 * macro_scale)
    if 35.0 <= weekly_res_pct <= 55.0:
        p2_base = (p2_base * 0.5) + (weekly_res_pct * 0.5)
    p2_pct = round(float(np.clip(p2_base, 35.0, 55.0)), 1)

    fib4236_pct = ((box_h_30d + box_span * 3.236) - price) / price * 100.0
    macro_top_pct = ((macro_h_120d - price) / price * 100.0) * 0.72
    p3_base = max(p2_pct + 24.0, fib4236_pct * 0.52, macro_top_pct, 70.0 * macro_scale)
    if tp3_min_cap <= weekly_res_pct <= tp3_max_cap:
        p3_base = max(p3_base * 0.7, weekly_res_pct)
    p3_pct = round(float(np.clip(p3_base, 65.0, min(tp3_hard_cap, tp3_max_cap))), 1)

    tps = [
        round(price * (1.0 + p1_pct / 100.0), 6),
        round(price * (1.0 + p2_pct / 100.0), 6),
        round(price * (1.0 + p3_pct / 100.0), 6),
    ]
    return tps, [p1_pct, p2_pct, p3_pct], ["4H/1D 1차 저항대", "1D·1W 주요 전고점 저항", f"1W·1D 대시세목표({tier_lbl})"]


def _evaluate_macro_track_d(
    price,
    change_24h,
    turnover_m,
    oi_m,
    oi_ratio,
    funding_pct,
    df_4h,
    df_1d=None,
    df_1w=None,
    allowed_subs=None,
    basis_pct=0.0,
):
    """[장기 포지션 Track D1~D6 (3단계 레짐 개방 · 90일 1D POC · 1D BOS · 현물주도 베이시스 · 신규/좀비 차단)]"""
    df_4h = trim_unclosed_candle(df_4h, 14_400_000)
    if df_4h is None or df_4h.empty or len(df_4h) < 55:
        return None
    if df_1d is not None and not df_1d.empty:
        df_1d = trim_unclosed_candle(df_1d, 86_400_000)
    if to_float(turnover_m, 0.0) < 5.0 or to_float(oi_m, 0.0) < 1.0 or change_24h >= 22.0:
        return None

    basis_v = to_float(basis_pct, 0.0)
    if basis_v > 0.35:
        return None
    spot_led_bonus = 1 if basis_v <= 0.15 else 0

    allowed_set = {str(x).upper().strip() for x in allowed_subs} if allowed_subs is not None else None
    if allowed_set is not None and not allowed_set:
        return None

    def _sub_allowed(tag):
        return (allowed_set is None) or (tag in allowed_set)

    c4 = df_4h["close"].astype(float)
    h4 = df_4h["high"].astype(float)
    l4 = df_4h["low"].astype(float)
    o4 = df_4h["open"].astype(float)
    v4 = df_4h["volume"].astype(float).fillna(0.0)

    hi_all_4h = to_float(h4.max(), price)
    lo_all_4h = to_float(l4.min(), price)
    if lo_all_4h <= 0 or ((hi_all_4h - lo_all_4h) / lo_all_4h * 100.0) < 5.0:
        return None

    obv4 = (np.sign(c4.diff().fillna(0.0)) * v4).cumsum()
    rsi14_4h = _calc_rsi(c4, 14)
    ppo4, ppo4_sig, ppo4_hist = _calc_ppo(c4, 12, 26, 9)
    ppo4_now, ppo4_sig_now = to_float(ppo4.iloc[-1]), to_float(ppo4_sig.iloc[-1])
    ppo4_hist_now, ppo4_hist_prev = to_float(ppo4_hist.iloc[-1]), to_float(ppo4_hist.iloc[-2])
    ppo4_turn_up = ppo4_hist_now > ppo4_hist_prev
    ppo4_bull = (ppo4_now > ppo4_sig_now) and (ppo4_hist_now >= 0.0)
    ppo4_zero_up = (ppo4_now > 0.0) and (ppo4_now > ppo4_sig_now)

    v4_ratio = _calc_shifted_vol_ratios(v4, window=20)
    bull_v4_2 = _max_healthy_bull_vol_ratio(o4, h4, l4, c4, v4_ratio, lookback=2, strict_gt=True, max_uwick=0.45, min_clv=0.0)
    bull_v4_3 = _max_healthy_bull_vol_ratio(o4, h4, l4, c4, v4_ratio, lookback=3, strict_gt=False, max_uwick=0.48, min_clv=-0.05)

    curr_o4, curr_h4, curr_l4, curr_c4 = to_float(o4.iloc[-1]), to_float(h4.iloc[-1]), to_float(l4.iloc[-1]), to_float(c4.iloc[-1])
    prev_o4, prev_h4, prev_l4, prev_c4 = to_float(o4.iloc[-2]), to_float(h4.iloc[-2]), to_float(l4.iloc[-2]), to_float(c4.iloc[-2])
    curr_4h_healthy_bull = _is_healthy_bull_candle(curr_o4, curr_h4, curr_l4, curr_c4, max_uwick=0.45, min_clv=0.0, min_body_pct=0.20)
    prev_4h_healthy_bull = _is_healthy_bull_candle(prev_o4, prev_h4, prev_l4, prev_c4, max_uwick=0.45, min_clv=0.0, min_body_pct=0.25)
    turn_4h_ok = curr_4h_healthy_bull or (prev_4h_healthy_bull and curr_c4 >= curr_o4 * 0.996 and curr_c4 >= prev_c4 * 0.992)

    ma20_4h_s = c4.rolling(20, min_periods=5).mean()
    ma50_4h_s = c4.rolling(50, min_periods=10).mean()
    ma20_4h = to_float(ma20_4h_s.iloc[-1], price)
    ma20_4h_prev3 = to_float(ma20_4h_s.iloc[-4], ma20_4h)
    ma50_4h = to_float(ma50_4h_s.iloc[-1], price)

    has_1d = df_1d is not None and not df_1d.empty
    if has_1d:
        if len(df_1d) < 30:
            return None
        o1d = df_1d["open"].astype(float)
        h1d = df_1d["high"].astype(float)
        l1d = df_1d["low"].astype(float)
        c1d = df_1d["close"].astype(float)
        v1d = df_1d["volume"].astype(float).fillna(0.0)

        hi_90d = to_float(h1d.iloc[-min(len(h1d), 90):].max(), price)
        dd_90d = ((hi_90d - price) / max(hi_90d, 1e-8)) * 100.0
        if dd_90d > 85.0:
            return None

        ma20_1d_v = to_float(c1d.rolling(20, min_periods=7).mean().iloc[-1], price)
        d1_close_above_ma20 = to_float(c1d.iloc[-1], price) > ma20_1d_v
        obv1d_s = (np.sign(c1d.diff().fillna(0.0)) * v1d).cumsum()
        d1_obv_alive = to_float(obv1d_s.iloc[-1]) >= to_float(obv1d_s.rolling(20, min_periods=7).mean().iloc[-1])
        prior_30_c_hi = to_float(c1d.iloc[-min(len(c1d), 30):-1].max(), price)
        d1_box_close_ok = to_float(c1d.iloc[-1], price) > prior_30_c_hi * 1.001
        o1_now, h1_now, l1_now, c1_now = to_float(o1d.iloc[-1]), to_float(h1d.iloc[-1]), to_float(l1d.iloc[-1]), to_float(c1d.iloc[-1])
        lw1_now = (min(o1_now, c1_now) - l1_now) / max(h1_now - l1_now, 1e-10)
        d1_spring_candle_ok = (c1_now >= o1_now) or (lw1_now >= 0.40)

        # 90일 일봉 볼륨 프로파일 POC(Point of Control)
        vp_win = df_1d.iloc[-min(len(df_1d), 90):]
        vp_lo = to_float(vp_win["low"].astype(float).min(), price * 0.8)
        vp_hi = to_float(vp_win["high"].astype(float).max(), price * 1.2)
        poc_price = price
        if vp_hi > vp_lo > 0:
            tp_1d = ((vp_win["high"].astype(float) + vp_win["low"].astype(float) + vp_win["close"].astype(float)) / 3.0).values
            hist_v, bin_edges = np.histogram(
                tp_1d,
                bins=50,
                range=(vp_lo, vp_hi),
                weights=vp_win["volume"].astype(float).fillna(0.0).values,
            )
            if hist_v.sum() > 0:
                max_b = int(np.argmax(hist_v))
                poc_price = float((bin_edges[max_b] + bin_edges[max_b + 1]) * 0.5)
        poc_general_ok = price >= poc_price * 0.97
        poc_spring_ok = (price >= poc_price * 0.92) or (c1_now >= poc_price * 0.96 and c1_now >= o1_now)

        # 1D 구조 전환(BOS): 직전 20일 내 5봉 프랙탈 스윙 고점 종가 돌파
        bos_win = df_1d.iloc[-min(len(df_1d), 22):-1]
        swing_hi_1d = to_float(bos_win["high"].astype(float).iloc[:-2].max(), price) if len(bos_win) >= 5 else prior_30_c_hi
        if len(bos_win) >= 8:
            bw_h = bos_win["high"].astype(float).values
            swing_pts = [
                bw_h[idx]
                for idx in range(2, len(bw_h) - 2)
                if bw_h[idx] >= bw_h[idx - 2] and bw_h[idx] >= bw_h[idx - 1]
                and bw_h[idx] >= bw_h[idx + 1] and bw_h[idx] >= bw_h[idx + 2]
            ]
            if not swing_pts:
                swing_pts = [bw_h[idx] for idx in range(1, len(bw_h) - 2) if bw_h[idx] >= bw_h[idx - 1] and bw_h[idx] >= bw_h[idx + 1]]
            if swing_pts:
                swing_hi_1d = float(swing_pts[-1])
        d1_bos_ok = (c1_now > swing_hi_1d * 1.001) or (price > swing_hi_1d * 1.002)
    else:
        # 일봉 데이터 누락 시 맹목 통과(fail-open) 원천 차단
        return None

    candidates_d = []

    # D1: 스텔스 OI·OBV 선행 매집 (1D > 1D MA20 + 1D OBV 생환 + POC 지지 필수)
    hi_10d = to_float(h4.iloc[-60:-1].max(), price * 1.05)
    obv_hi_10d = to_float(obv4.iloc[-60:-1].max(), 0.0)
    v4_win12 = v4.iloc[-12:]
    buy_v4_12 = float(v4_win12[c4.iloc[-12:] >= o4.iloc[-12:]].sum())
    sell_v4_12 = float(v4_win12[c4.iloc[-12:] < o4.iloc[-12:]].sum())
    if _sub_allowed("D1") and poc_general_ok and d1_obv_alive and d1_close_above_ma20 and -3.0 <= change_24h <= 11.0 and oi_m >= 1.2 and oi_ratio >= 28.0 and funding_pct <= 0.008 and buy_v4_12 >= sell_v4_12:
        if (hi_10d * 0.86 <= price < hi_10d * 0.995) and to_float(obv4.iloc[-1]) > obv_hi_10d and price >= ma20_4h * 0.985 and (ppo4_bull or ppo4_turn_up):
            score_d1 = int(np.clip(84 + min(2, int((oi_ratio - 28) / 8)) + (1 if funding_pct < 0 else 0) + (1 if ppo4_zero_up else 0) + spot_led_bonus, 84, 88))
            candidates_d.append({
                "sub_strategy": "D1 · 스텔스 OI·OBV 선행 매집",
                "score": score_d1,
                "vol_metric": max(bull_v4_2, 1.0),
                "reasons": [
                    f"10일 저항선 압착 중 4H OBV 최고치 선행 돌파 + PPO({ppo4_now:+.2f}%) 상방",
                    f"스텔스 OI {oi_m:.1f}M(비중 {oi_ratio:.0f}%) · 90D POC 매물 지지",
                    f"펀딩비 {funding_pct:+.4f}% · 베이시스 {basis_v:+.2f}% 저과열 매집 구조",
                ],
            })

    # D2: 양봉/흡수형 매집봉(최소 6봉=1일 이상 전) + 6봉 4H 20MA 안착 + 거래량 건조 눌림
    recent_30 = df_4h.iloc[-32:-6]
    vr_30 = v4_ratio.iloc[-32:-6]
    if _sub_allowed("D2") and poc_general_ok and not vr_30.empty:
        r30_o = recent_30["open"].astype(float)
        r30_h = recent_30["high"].astype(float)
        r30_l = recent_30["low"].astype(float)
        r30_c = recent_30["close"].astype(float)
        r30_rng = (r30_h - r30_l).replace(0, np.nan)
        r30_lwick = ((np.minimum(r30_o, r30_c) - r30_l) / r30_rng).fillna(0.0)
        r30_uwick = ((r30_h - np.maximum(r30_o, r30_c)) / r30_rng).fillna(0.0)
        valid_pump_mask = (((r30_c >= r30_o) & (r30_uwick <= 0.68)) | (r30_lwick >= 0.45)) & (vr_30 >= 3.8)

        if valid_pump_mask.any():
            valid_vr = vr_30[valid_pump_mask]
            pump_idx_label = valid_vr.idxmax()
            pump_pos_abs = df_4h.index.get_loc(pump_idx_label)
            pump_vr_val = float(valid_vr.loc[pump_idx_label])
            pump_row = df_4h.iloc[pump_pos_abs]
            pump_vol = to_float(pump_row["volume"], 1.0)
            pump_open = to_float(pump_row["open"], price)
            pump_high = to_float(pump_row["high"], price)
            pump_mid = (pump_open + pump_high) * 0.5
            pump_span_pct = ((pump_high - pump_open) / max(pump_open, 1e-8)) * 100.0

            after_df = df_4h.iloc[pump_pos_abs + 1 : -1]
            if (len(df_4h) - 1 - pump_pos_abs) >= 6 and len(after_df) >= 5:
                after_red = after_df[after_df["close"].astype(float) < after_df["open"].astype(float)]
                max_red_vol = to_float(after_red["volume"].max(), 0.0) if not after_red.empty else 0.0
                no_heavy_dump = (pump_vol > 0) and (max_red_vol / pump_vol <= 0.65)
                held_pump_base = to_float(after_df["close"].min(), price) >= pump_open * 0.96
                ma20_hold_6 = int((c4.iloc[-7:-1] >= ma20_4h_s.iloc[-7:-1] * 0.992).sum()) >= 5
                dry_vol_4h = to_float(v4.iloc[-3:-1].mean(), pump_vol)
                is_dry_up = (pump_vol > 0) and (dry_vol_4h / pump_vol <= 0.32)
                is_turn_up = turn_4h_ok and price >= max(pump_open * 0.99, ma20_4h * 0.985) and price <= pump_high * 1.02

                if pump_span_pct >= 4.0 and no_heavy_dump and held_pump_base and ma20_hold_6 and is_dry_up and is_turn_up and (ppo4_turn_up or ppo4_zero_up):
                    score_d2 = int(np.clip(84 + (2 if price >= pump_mid else 1) + (1 if oi_ratio >= 15.0 else 0) + (1 if ppo4_zero_up else 0) + spot_led_bonus, 84, 88))
                    candidates_d.append({
                        "sub_strategy": "D2 · 매집봉 출현 후 거래량 건조 눌림",
                        "score": score_d2,
                        "vol_metric": round(pump_vr_val, 2),
                        "reasons": [
                            f"최근 5일 내 4H 양봉 매집봉(거래량 {pump_vr_val:.1f}배·+{pump_span_pct:.1f}%) 출현·시가 방어",
                            "매집봉 후 6봉(1일)+ 4H 20MA 안착 · 90D POC 지지",
                            f"4H 20MA 위 건전 양봉 반등 + PPO({ppo4_now:+.2f}%) 상방 턴",
                        ],
                    })

    # D3: 4H 30일 장기 박스권 실제 첫 돌파 (+ 1D 종가 돌파 + 1D BOS + POC)
    if _sub_allowed("D3") and poc_general_ok and d1_bos_ok and len(df_4h) >= 120:
        hi_30d = to_float(h4.iloc[:-2].max(), price)
        lo_30d = to_float(l4.iloc[:-2].min(), price * 0.8)
        range_30d_pct = (hi_30d - lo_30d) / max(lo_30d, 1e-8) * 100.0
        was_inside_box = to_float(c4.iloc[-8:-2].max(), hi_30d) < hi_30d * 0.999
        if (
            was_inside_box
            and d1_box_close_ok
            and hi_30d * 1.001 <= price <= hi_30d * 1.055
            and price <= ma20_4h * 1.15
            and turn_4h_ok
            and bull_v4_2 >= 2.4
            and 5.0 <= range_30d_pct <= 55.0
            and ppo4_bull
        ):
            score_d3 = int(np.clip(84 + min(2, int(bull_v4_2 - 1.8)) + (1 if price >= ma50_4h else 0) + (1 if ppo4_zero_up else 0) + spot_led_bonus, 84, 88))
            candidates_d.append({
                "sub_strategy": "D3 · 4H 30일 장기 박스권 첫 돌파",
                "score": score_d3,
                "vol_metric": bull_v4_2,
                "reasons": [
                    f"4H 30일 박스권·1D BOS 상향 돌파 + PPO({ppo4_now:+.2f}%) 확장",
                    f"4H 돌파 건전 양봉 거래량 평균 대비 {bull_v4_2:.1f}배 폭발",
                    f"장기 박스권 응축폭 {range_30d_pct:.1f}% 소화 + 90D POC 상단 안착",
                ],
            })

    # D4: 4H 장기 하락추세 탈출 & 50MA 첫 돌파 (+ 1D BOS + POC)
    if _sub_allowed("D4") and poc_general_ok and d1_bos_ok and len(df_4h) >= 85:
        hi_30d_d4 = to_float(h4.iloc[:-1].max(), price)
        lo_recent_30 = to_float(l4.iloc[-30:].min(), price)
        dd_30d_pct = ((hi_30d_d4 - lo_recent_30) / max(hi_30d_d4, 1e-8)) * 100.0
        higher_low_4h = to_float(l4.iloc[-12:].min(), price) >= to_float(l4.iloc[-36:-12].min(), price) * 0.995
        prior_18_c = c4.iloc[-20:-2]
        prior_18_ma50 = ma50_4h_s.iloc[-20:-2]
        below_ma50_ratio = float((prior_18_c < prior_18_ma50).mean()) if len(prior_18_c) >= 10 else 0.0
        fresh_ma50_break = (
            ma50_4h > 0
            and below_ma50_ratio >= 0.70
            and price > ma50_4h * 1.002
            and price <= ma50_4h * 1.08
            and turn_4h_ok
        )
        ma20_turning = ma20_4h > ma20_4h_prev3 and ma20_4h >= ma50_4h * 0.94
        obv_14d_hi = to_float(obv4.iloc[-84:-1].max(), -1e18)
        obv_14d_break = to_float(obv4.iloc[-1]) >= obv_14d_hi

        if dd_30d_pct >= 25.0 and higher_low_4h and fresh_ma50_break and bull_v4_2 >= 2.2 and ma20_turning and obv_14d_break and ppo4_bull:
            score_d4 = int(np.clip(84 + min(2, int(bull_v4_2 - 1.5)) + (1 if ma20_4h >= ma50_4h else 0) + (1 if ppo4_zero_up else 0) + spot_led_bonus, 84, 88))
            candidates_d.append({
                "sub_strategy": "D4 · 4H 장기 하락추세 탈출 & 50MA 돌파",
                "score": score_d4,
                "vol_metric": bull_v4_2,
                "reasons": [
                    f"30일 고점 -{dd_30d_pct:.0f}% 조정 후 50MA·1D BOS 동반 돌파",
                    f"4H 50MA 건전 양봉 거래량 {bull_v4_2:.1f}배 돌파 + PPO({ppo4_now:+.2f}%) 확장",
                    "4H OBV 14일 최고치 선행 돌파 + 90D POC 지지 확인",
                ],
            })

    # D5: 4H 매크로 PPO·RSI14·OBV 3중 강세 다이버전스
    if _sub_allowed("D5") and poc_general_ok and len(df_4h) >= 65:
        lo_14d = to_float(l4.iloc[-min(len(l4), 84):].min(), price)
        in_bottom_zone = price <= lo_14d * 1.12
        prev_win = l4.iloc[-42:-12]
        rec_win = l4.iloc[-12:]
        p_idx = int(np.argmin(prev_win.values))
        r_idx = int(np.argmin(rec_win.values))
        p_abs = len(df_4h) - 42 + p_idx
        r_abs = len(df_4h) - 12 + r_idx

        if (r_abs - p_abs) >= 6:
            l_prev_v = to_float(l4.iloc[p_abs])
            l_rec_v = to_float(l4.iloc[r_abs])
            mid_high_v = to_float(h4.iloc[p_abs + 1 : r_abs].max(), 0.0)
            has_two_swings = mid_high_v >= max(l_prev_v, l_rec_v) * 1.05

            rsi_prev_v = to_float(rsi14_4h.iloc[p_abs], 50.0)
            rsi_rec_v = to_float(rsi14_4h.iloc[r_abs], 50.0)
            ppo_prev_v = to_float(ppo4.iloc[p_abs], 0.0)
            ppo_rec_v = to_float(ppo4.iloc[r_abs], 0.0)
            obv_prev_v = to_float(obv4.iloc[p_abs], 0.0)
            obv_curr_v = to_float(obv4.iloc[r_abs], 0.0)

            ppo_bull_div_4h = (ppo_rec_v >= ppo_prev_v + 0.35) and ppo4_turn_up
            bull_div_4h = has_two_swings and (l_rec_v <= l_prev_v * 1.03) and (rsi_rec_v >= rsi_prev_v + 4.0) and ppo_bull_div_4h and (obv_curr_v > obv_prev_v)
            body_4h_pct = ((curr_c4 - curr_o4) / max(curr_o4, 1e-8)) * 100.0
            curr_v4_r = to_float(v4_ratio.iloc[-1], 0.0)
            strong_bull_4h = _is_healthy_bull_candle(curr_o4, curr_h4, curr_l4, curr_c4, max_uwick=0.35, min_clv=0.25, min_body_pct=1.5) and curr_v4_r >= 1.2

            if in_bottom_zone and bull_div_4h and strong_bull_4h and oi_ratio >= 20.0 and funding_pct <= 0.005:
                score_d5 = int(np.clip(84 + min(2, int((rsi_rec_v - rsi_prev_v) / 4.0)) + (2 if funding_pct < 0 else 1) + spot_led_bonus, 84, 88))
                candidates_d.append({
                    "sub_strategy": "D5 · 4H 매크로 PPO·RSI 강세 다이버전스 바닥 매집",
                    "score": score_d5,
                    "vol_metric": round(curr_v4_r, 2),
                    "reasons": [
                        f"14일 이중바닥 4H PPO({ppo_prev_v:+.1f}%→{ppo_rec_v:+.1f}%)·RSI14·OBV 3중 강세 다이버전스",
                        f"고OI 집중도({oi_ratio:.0f}%) + 90D POC 바닥 흡수",
                        f"4H 건전 장대양봉(+{body_4h_pct:.1f}% · 거래량 {curr_v4_r:.1f}배) 턴어라운드 개시",
                    ],
                })

    # D6: 와이코프 스프링 (음수/중립 펀딩 <= 0% + 1D 양봉/아래꼬리 >= 40% + POC 탈환권)
    if _sub_allowed("D6") and poc_spring_ok and len(df_4h) >= 100 and turnover_m >= 5.0 and oi_m >= 1.0 and oi_ratio >= 15.0 and funding_pct <= 0.0 and d1_spring_candle_ok:
        prior_floor = to_float(l4.iloc[:-24].min(), price)
        prior_high_30 = to_float(h4.iloc[:-12].max(), price)
        spring_low = to_float(l4.iloc[-24:].min(), price)
        sweep_depth_pct = ((prior_floor - spring_low) / max(prior_floor, 1e-8)) * 100.0

        had_spring_sweep = (2.5 <= sweep_depth_pct <= 35.0) and (prior_high_30 >= prior_floor * 1.15)
        reclaimed_floor = (prior_floor * 1.003 <= price <= prior_floor * 1.10) and (price >= ma20_4h * 0.98)
        fresh_reclaim_6 = (to_float(l4.iloc[-6:].min(), price) <= prior_floor * 1.02) or (to_float(c4.iloc[-6:-1].min(), price) <= prior_floor * 1.01)
        obv4_reclaim = to_float(obv4.iloc[-1]) > to_float(obv4.iloc[-12:-2].mean())

        if had_spring_sweep and reclaimed_floor and fresh_reclaim_6 and turn_4h_ok and bull_v4_3 >= 2.2 and obv4_reclaim and (ppo4_turn_up or ppo4_bull):
            score_d6 = int(np.clip(
                84
                + (2 if funding_pct <= -0.002 else 0)
                + (1 if bull_v4_3 >= 3.0 else 0)
                + (1 if oi_ratio >= 25.0 else 0)
                + spot_led_bonus,
                84, 88,
            ))
            candidates_d.append({
                "sub_strategy": "D6 · 와이코프 스프링(신저가 개미털기 후 바닥 재탈환)",
                "score": score_d6,
                "vol_metric": bull_v4_3,
                "reasons": [
                    f"직전 바닥({prior_floor:.5g}) -{sweep_depth_pct:.1f}% 개미털기 후 건전 양봉 {bull_v4_3:.1f}배 재탈환",
                    f"OI 집중도 {oi_ratio:.0f}% + 펀딩 {funding_pct:+.4f}% · 90D POC 회복구간",
                    f"4H 20MA·OBV 반전 + 4H PPO({ppo4_now:+.2f}%) 상방 턴 확인",
                ],
            })

    if not candidates_d:
        return None
    candidates_d.sort(key=lambda x: x["score"], reverse=True)
    return candidates_d[0]
# === END OF FILE ===
