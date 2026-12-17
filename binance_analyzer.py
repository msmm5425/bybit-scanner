import os, sys, json, time, requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import config as cfg
from config import (
    SHORT_STATE_FILE,
    LONGTERM_STATE_FILE,
    STATE_FILE,
    LEGACY_DUPLICATE_STATE_FILE,
    ANALYZER_HISTORY_FILE,
    DNA_PROFILE_FILE,
    MARKET_CAP_CACHE_FILE,
    KST,
    FIXED_SL_PCT,
    BROWSER_HEADERS,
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
from state_manager import _merge_position_record
from track_longterm import _calc_ppo

try:
    import postmortem
except Exception:
    postmortem = None

AMBIGUOUS_MC_TICKERS = set(
    getattr(
        cfg,
        "AMBIGUOUS_MC_TICKERS",
        {"H", "B", "M", "S", "Q", "W", "G", "T", "F", "C", "V", "K", "LIT", "RAIN"},
    )
)

SCHEME = "ht" + "tps://"
HISTORY_FILE = ANALYZER_HISTORY_FILE
DNA_RETENTION_SEC = 135 * 86400  # 135일 정제 표본 유지 (실데이터 백필 + 12월 누적 -> 1/1 동결까지 만료 방지)
DNA_VERSION = "v4_clean_launchpad"
STATE_CANDIDATE_FILES = list(dict.fromkeys([
    SHORT_STATE_FILE, LONGTERM_STATE_FILE, STATE_FILE, LEGACY_DUPLICATE_STATE_FILE,
]))

# [백그라운드 자동 학습 전용 모드] 일간 텔레그램 알림 OFF
SEND_DAILY_TELEGRAM = False


def fmt_price(price):
    p = to_float(price, 0.0)
    if p <= 0:
        return "0.0000"
    return f"{p:,.2f}" if p >= 1000 else (f"{p:.3f}" if p >= 10 else (f"{p:.4f}" if p >= 1 else (f"{p:.5f}" if p >= 0.01 else f"{p:.6f}")))


def _split_telegram_chunks(text, max_len=3800):
    """줄바꿈(\\n) 경계를 존중하여 안전하게 분할"""
    if len(text) <= max_len:
        return [text]
    chunks, cur, cur_len = [], [], 0
    for line in text.splitlines():
        add_len = len(line) + (1 if cur else 0)
        if cur and (cur_len + add_len) > max_len:
            chunks.append("\n".join(cur))
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += add_len
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def send_telegram_report(text):
    """429 retry_after 자동 대기 · 줄바꿈 경계 안전 분할 · 전 청크 성공 시에만 True 반환"""
    if not SEND_DAILY_TELEGRAM:
        print("[일간 백그라운드 모드] 텔레그램 발송 생략 (자체 MFE TP · 정제 DNA · 시총 캐시 학습 완료)")
        return False
    token = (os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or getattr(cfg, "TELEGRAM_BOT_TOKEN", "") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or getattr(cfg, "TELEGRAM_CHAT_ID", "") or "").strip()
    if not text or not token or not chat_id:
        return False
    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendMessage")
    all_ok = True
    for chunk in _split_telegram_chunks(text, max_len=3800):
        chunk_ok = False
        for attempt in range(3):
            try:
                r = requests.post(url, json={"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True}, timeout=12)
                if r.status_code == 200:
                    chunk_ok = True
                    time.sleep(0.6)
                    break
                if r.status_code == 429:
                    wait_s = int(to_float((r.json().get("parameters") or {}).get("retry_after"), 3))
                    time.sleep(wait_s + 0.5)
                    continue
                print(f"[daily sendMessage 오류 {attempt + 1}/3] HTTP {r.status_code}: {r.text[:160]}")
            except Exception as e:
                print(f"[daily sendMessage 예외 {attempt + 1}/3] {e}")
            time.sleep(1.0)
        if not chunk_ok:
            all_ok = False
    return all_ok


def load_json_safe(path, default_val):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
                if isinstance(d, type(default_val)):
                    return d
        except Exception:
            pass
    return default_val


def load_history_safe():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                d = json.load(f)
                if isinstance(d, list):
                    return {"records": d, "learned_tp_params": {}, "dynamic_tp_tuning": {}}
                if isinstance(d, dict):
                    recs = d.get("records") or d.get("history") or d.get("items") or []
                    d["records"] = recs if isinstance(recs, list) else []
                    return d
        except Exception:
            pass
    return {"records": [], "learned_tp_params": {}, "dynamic_tp_tuning": {}}


def save_json_safe(path, data):
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        pass


def _is_valid_mc_ticker(sym_b):
    b = str(sym_b or "").upper().strip()
    if not b or not b.isascii():
        return False
    if len(b) <= 1 or b in AMBIGUOUS_MC_TICKERS:
        return False
    if is_stock_or_tradfi_symbol(b):
        return False
    return True


def update_market_cap_cache(now_ts):
    """
    - 1글자 티커 및 AMBIGUOUS_MC_TICKERS 수집 원천 배제
    - 기존 market_cap_cache.json 내 충돌·비대상 티커 자동 삭제(purge)
    - CoinPaprika 상위 2,000개 + CoinGecko 상위 750개 병합
    """
    existing = load_json_safe(MARKET_CAP_CACHE_FILE, {"updated_at": 0, "count": 0, "caps": {}})
    caps = {
        str(k).upper().strip(): round(to_float(v, 0.0), 3)
        for k, v in (existing.get("caps") or {}).items()
        if _is_valid_mc_ticker(k) and to_float(v, 0.0) >= 0.5
    }
    fresh_caps = {}

    try:
        cp_url = clean_url(f"{SCHEME}api.coinpaprika.com/v1/tickers")
        cp_resp = requests.get(cp_url, headers=BROWSER_HEADERS, timeout=15)
        if cp_resp.status_code == 200:
            cp_rows = cp_resp.json()
            if isinstance(cp_rows, list):
                for it in cp_rows:
                    sym_b = str(it.get("symbol") or "").upper().strip()
                    usd_q = (it.get("quotes") or {}).get("USD") or {}
                    mc_usd = to_float(usd_q.get("market_cap"), 0.0)
                    if not _is_valid_mc_ticker(sym_b) or mc_usd <= 0:
                        continue
                    mc_m = round(mc_usd / 1e6, 3)
                    if mc_m >= 0.5 and (sym_b not in fresh_caps or mc_m > fresh_caps[sym_b]):
                        fresh_caps[sym_b] = mc_m
    except Exception as e:
        print(f"[CoinPaprika 시총 수집 예외] {e}")

    for page in range(1, 4):
        try:
            url = clean_url(f"{SCHEME}api.coingecko.com/api/v3/coins/markets")
            params = {
                "vs_currency": "usd",
                "order": "market_cap_desc",
                "per_page": 250,
                "page": page,
                "sparkline": "false",
            }
            resp = requests.get(url, params=params, headers=BROWSER_HEADERS, timeout=10)
            if resp.status_code != 200:
                break
            rows = resp.json()
            if not isinstance(rows, list) or not rows:
                break
            for it in rows:
                sym_b = str(it.get("symbol") or "").upper().strip()
                mc_usd = to_float(it.get("market_cap"), 0.0)
                if not _is_valid_mc_ticker(sym_b) or mc_usd <= 0:
                    continue
                mc_m = round(mc_usd / 1e6, 3)
                if mc_m >= 0.5 and (sym_b not in fresh_caps or mc_m > fresh_caps[sym_b]):
                    fresh_caps[sym_b] = mc_m
            if page < 3:
                time.sleep(1.5)
        except Exception:
            break

    if fresh_caps:
        caps.update(fresh_caps)

    if fresh_caps or len(caps) != len(existing.get("caps") or {}):
        save_json_safe(
            MARKET_CAP_CACHE_FILE,
            {
                "updated_at": now_ts,
                "count": len(caps),
                "caps": caps,
            },
        )
    return len(caps), len(fresh_caps)


def load_merged_state():
    merged = {"tracked": {}, "alert_history": {}, "sl_history": {}, "signal_episodes": {}}
    for path in STATE_CANDIDATE_FILES:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict):
                continue
            for k in ("tracked", "alert_history", "sl_history", "signal_episodes"):
                sub = d.get(k)
                if isinstance(sub, dict):
                    for sk, sv in sub.items():
                        sym_chk = sv.get("symbol", sk) if isinstance(sv, dict) else sk
                        if is_stock_or_tradfi_symbol(sym_chk):
                            continue
                        prev_sv = merged[k].get(sk)
                        if prev_sv is None:
                            merged[k][sk] = dict(sv) if isinstance(sv, dict) else sv
                        elif isinstance(sv, dict) and isinstance(prev_sv, dict):
                            if k in ("tracked", "signal_episodes"):
                                merged[k][sk] = _merge_position_record(prev_sv, sv)
                            elif sv.get("closed_alerted") and not prev_sv.get("closed_alerted"):
                                merged[k][sk] = dict(sv)
                            elif to_float(sv.get("max_favorable_pct")) > to_float(prev_sv.get("max_favorable_pct")):
                                merged[k][sk] = dict(sv)
                        elif isinstance(sv, (int, float)) and isinstance(prev_sv, (int, float)):
                            merged[k][sk] = max(prev_sv, sv)
        except Exception:
            pass
    return merged


def get_recent_scanner_caught_map(state, now_ts, lookback_sec=172800):
    caught = {}
    for ep in (state.get("signal_episodes") or {}).values():
        if not isinstance(ep, dict):
            continue
        sym = str(ep.get("symbol", "")).upper()
        c_at = int(ep.get("created_at", 0))
        if sym and c_at > 0 and (now_ts - c_at) <= lookback_sec:
            if sym not in caught or c_at > caught[sym]["created_at"]:
                caught[sym] = {"track_type": str(ep.get("track_type", "TRACK_A")), "created_at": c_at}
    for sym, tv in (state.get("tracked") or {}).items():
        if not isinstance(tv, dict):
            continue
        s_up = str(sym).upper()
        c_at = int(tv.get("created_at", 0))
        if s_up and c_at > 0 and (now_ts - c_at) <= lookback_sec:
            if s_up not in caught or c_at > caught[s_up]["created_at"]:
                caught[s_up] = {"track_type": str(tv.get("track_type", "TRACK_A")), "created_at": c_at}
    return caught


def calc_rsi(series, period=6):
    """[치명 버그 수정] 연속 상승으로 down==0(up>0)일 때 50.0이 아닌 100.0 반환"""
    s = pd.to_numeric(series, errors="coerce").astype(float)
    delta = s.diff()
    up = delta.clip(lower=0.0).ewm(com=period - 1, adjust=True, min_periods=period).mean()
    down = (-1.0 * delta.clip(upper=0.0)).ewm(com=period - 1, adjust=True, min_periods=period).mean()
    rs = up / down.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~((down == 0.0) & (up > 0.0)), 100.0)
    rsi = rsi.where(~((down == 0.0) & (up == 0.0)), 50.0)
    return rsi.fillna(50.0).clip(0.0, 100.0)


def _is_clean_dna_sample(dna):
    """과열·극단치 오염 표본 및 단발성 윗꼬리(저조 지속) 표본 차단 정제 게이트 (대시세 15x+ 거래량 폭발 표본 보존)."""
    if not isinstance(dna, dict):
        return False
    pre_rsi6 = to_float(dna.get("pre_rsi6"), 99.0)
    pre_vol_dry = to_float(dna.get("pre_vol_dry_ratio"), 9.9)
    launch_vol = to_float(dna.get("launch_vol_mult"), 0.0)
    pre_bb = to_float(dna.get("pre_bb_width"), 99.0)
    dist_1h = to_float(dna.get("pre_1h_ma20_dist"), 99.0)
    chg_24h = to_float(dna.get("change_24h"), 0.0)
    sustain_pct = to_float(dna.get("post_sustain_pct"), 0.0)
    return (
        (chg_24h >= 20.0)
        and (sustain_pct >= 12.0)
        and (pre_rsi6 < 65.0)
        and (0.05 <= pre_vol_dry <= 1.60)
        and (1.6 <= launch_vol <= 50.0)
        and (0.5 <= pre_bb <= 12.0)
        and (-8.0 <= dist_1h <= 8.0)
    )


def _find_launchpad_index(df_15m):
    """급등 직전 진짜 발사 양봉 역산 (1차 정석 발사 -> 2차 완화 양봉 -> 3차 구간 최대 양봉 거래량 폴백)."""
    n = len(df_15m)
    if n < 35:
        return max(20, n - 4)

    closes = df_15m["close"].astype(float).values
    opens = df_15m["open"].astype(float).values
    highs = df_15m["high"].astype(float).values
    lows = df_15m["low"].astype(float).values
    vols = df_15m["volume"].astype(float).fillna(0.0).values

    vol_ma20 = pd.Series(vols).rolling(20, min_periods=5).mean().shift(1).replace(0, np.nan).values
    rsi6_arr = calc_rsi(pd.Series(closes), 6).values

    search_start = max(22, n - 108)
    peak_idx = search_start + int(np.argmax(highs[search_start:]))
    pre_peak_start = max(22, peak_idx - 72)
    if peak_idx <= pre_peak_start + 3:
        pre_peak_start = max(22, n - 96)
        peak_idx = n - 1

    trough_idx = pre_peak_start + int(np.argmin(lows[pre_peak_start : peak_idx + 1]))
    scan_lo = max(22, trough_idx)
    scan_hi = min(peak_idx + 1, n - 1)

    # 1차: 정석 발사 양봉
    for i in range(scan_lo, scan_hi):
        v_ma = vol_ma20[i] if not np.isnan(vol_ma20[i]) else np.nanmean(vols[max(0, i - 20) : i])
        v_ratio = vols[i] / max(v_ma, 1e-8) if v_ma and v_ma > 0 else 1.0
        bar_gain = ((closes[i] - opens[i]) / max(opens[i], 1e-8)) * 100.0
        prev_open = opens[max(0, i - 1)]
        gain_2bar_causal = ((closes[i] - prev_open) / max(prev_open, 1e-8)) * 100.0
        rng = max(highs[i] - lows[i], 1e-12)
        uwick = (highs[i] - max(opens[i], closes[i])) / rng
        pre_rsi_val = float(rsi6_arr[i - 1]) if i > 0 else 50.0
        if pre_rsi_val < 65.0 and v_ratio >= 1.8 and bar_gain >= 1.0 and gain_2bar_causal >= 2.0 and uwick <= 0.45:
            return i

    # 2차: 점진 돌파 양봉 (저거래량 0.5x 폴백 오측정 방지)
    best_bull_idx = -1
    best_bull_vr = 0.0
    for i in range(scan_lo, scan_hi):
        v_ma = vol_ma20[i] if not np.isnan(vol_ma20[i]) else np.nanmean(vols[max(0, i - 20) : i])
        v_ratio = vols[i] / max(v_ma, 1e-8) if v_ma and v_ma > 0 else 1.0
        bar_gain = ((closes[i] - opens[i]) / max(opens[i], 1e-8)) * 100.0
        rng = max(highs[i] - lows[i], 1e-12)
        uwick = (highs[i] - max(opens[i], closes[i])) / rng
        pre_rsi_val = float(rsi6_arr[i - 1]) if i > 0 else 50.0
        if closes[i] > opens[i] and pre_rsi_val < 68.0 and v_ratio >= 1.5 and bar_gain >= 0.6 and uwick <= 0.55:
            return i
        if closes[i] > opens[i] and uwick <= 0.55 and v_ratio > best_bull_vr:
            best_bull_vr = v_ratio
            best_bull_idx = i

    if best_bull_idx >= 22 and best_bull_vr >= 1.3:
        return best_bull_idx
    return min(max(22, trough_idx + 1), n - 2)


def _detect_btc_dna_regime():
    """BTCUSDT 4H EMA20/50 + 1D MA20/PPO 기준 DNA 학습 레짐('BEAR' vs 'BULL') 판별"""
    try:
        ref = fetch_btc_reference_klines(use_cache=True)
        df4h = ref.get("4h")
        df1d = ref.get("1d")
        bear_4h, bear_1d = False, False
        if df4h is not None and not df4h.empty and len(df4h) >= 20:
            c4 = df4h["close"].astype(float)
            c4_now = to_float(c4.iloc[-1])
            ema20 = to_float(c4.ewm(span=20, adjust=False, min_periods=10).mean().iloc[-1])
            ema50 = to_float(c4.ewm(span=50, adjust=False, min_periods=20).mean().iloc[-1])
            bear_4h = (c4_now > 0 and ema20 > 0 and ema50 > 0 and c4_now < ema20 < ema50)
        if df1d is not None and not df1d.empty and len(df1d) >= 20:
            c1 = df1d["close"].astype(float)
            c1_now = to_float(c1.iloc[-1])
            ma20_1 = to_float(c1.rolling(20, min_periods=10).mean().iloc[-1])
            _, _, ppo_h = _calc_ppo(c1, 12, 26, 9)
            bear_1d = (c1_now > 0 and ma20_1 > 0 and c1_now < ma20_1 and to_float(ppo_h.iloc[-1], 0.0) < 0.0)
        return "BEAR" if (bear_4h or bear_1d) else "BULL"
    except Exception:
        return "BULL"


def analyze_top_gainer_with_dna(coin, caught_map, btc_regime=None):
    sym = coin["symbol"]
    base = coin.get("base_coin") or sym.replace("USDT", "")
    price = to_float(coin.get("price"))
    chg_24h = to_float(coin.get("change_24h"))
    turn_m = to_float(coin.get("turnover_m"))
    oi_m = to_float(coin.get("oi_m"))
    oi_ratio = round((oi_m / max(turn_m, 0.1)) * 100.0, 1)
    fund_pct = to_float(coin.get("funding_pct"))
    reg_tag = str(btc_regime).upper() if btc_regime else "BULL"
    if reg_tag not in ("BEAR", "BULL"):
        reg_tag = "BEAR" if "BEAR" in reg_tag else "BULL"

    df_15m = fetch_klines(sym, interval="15", limit=200)
    df_1h = fetch_klines(sym, interval="60", limit=72)

    vol_spike, rsi15, squeeze_pct = 1.5, 55.0, 4.5
    pattern_note = "수급 집중 돌파"
    htf_trend = "1H 정배열 확산"
    dna = None
    dna_cand = None

    if not df_15m.empty and len(df_15m) >= 35:
        closes = df_15m["close"].astype(float)
        opens = df_15m["open"].astype(float)
        vols = df_15m["volume"].astype(float).fillna(0.0)

        live_p = to_float(closes.iloc[-1], 0.0)
        if live_p > 0 and (price <= 0 or 0.50 <= (live_p / price) <= 2.00):
            price = live_p

        rsi6_s = calc_rsi(closes, 6)
        rsi15 = round(to_float(rsi6_s.iloc[-1], 55.0), 1)

        ma20_s = closes.rolling(20, min_periods=5).mean()
        std20_s = closes.rolling(20, min_periods=5).std().fillna(0.0)
        bb_width_s = ((std20_s * 4.0) / ma20_s.replace(0, np.nan) * 100.0).fillna(6.0)

        l_idx = _find_launchpad_index(df_15m)
        pre_idx = max(20, l_idx - 1)
        l_ts = to_float(df_15m["timestamp"].iloc[l_idx], 0.0)
        l_price = to_float(opens.iloc[l_idx], price)

        pre_bb_width = round(to_float(bb_width_s.iloc[max(0, pre_idx - 8) : pre_idx + 1].min(), 6.0), 2)
        pre_rsi6 = round(to_float(rsi6_s.iloc[pre_idx], 50.0), 1)

        v_pre_recent = to_float(vols.iloc[max(0, pre_idx - 5) : pre_idx + 1].mean(), 1.0)
        v_pre_base = to_float(vols.iloc[max(0, pre_idx - 23) : max(1, pre_idx - 5)].mean(), v_pre_recent)
        pre_vol_dry_ratio = round(float(np.clip(v_pre_recent / max(v_pre_base, 1e-8), 0.05, 3.0)), 2)

        v_base_20 = to_float(vols.iloc[max(0, l_idx - 20) : l_idx].mean(), 1.0)
        l_win = df_15m.iloc[l_idx : min(len(df_15m), l_idx + 2)]
        l_bull_vols = []
        for _, rw in l_win.iterrows():
            ro, rh, rl, rc, rv = (
                to_float(rw["open"]), to_float(rw["high"]),
                to_float(rw["low"]), to_float(rw["close"]), to_float(rw["volume"]),
            )
            uwick = (rh - max(ro, rc)) / max(rh - rl, 1e-12)
            if rc > ro and uwick <= 0.45:
                l_bull_vols.append(rv)
        v_launch_max = max(l_bull_vols) if l_bull_vols else to_float(vols.iloc[l_idx], v_base_20)
        launch_vol_mult = round(float(np.clip(v_launch_max / max(v_base_20, 1e-8), 0.5, 25.0)), 2)

        pre_1h_ma20_dist = 0.0
        if not df_1h.empty and len(df_1h) >= 20:
            c1h = df_1h["close"].astype(float)
            ma20_1h_s = c1h.rolling(20, min_periods=5).mean()
            ma20_1h_now = to_float(ma20_1h_s.iloc[-1], price)
            htf_trend = "1H 정배열 돌파·확산" if price >= ma20_1h_now else "1H 급등 후 중심선 눌림"

            if "timestamp" in df_1h.columns and l_ts > 0:
                before_1h = df_1h[df_1h["timestamp"] <= l_ts]
                if len(before_1h) >= 20:
                    ma20_at_launch = to_float(before_1h["close"].astype(float).rolling(20, min_periods=5).mean().iloc[-1], l_price)
                    if ma20_at_launch > 0:
                        pre_1h_ma20_dist = round(((l_price - ma20_at_launch) / ma20_at_launch) * 100.0, 2)

        squeeze_pct = pre_bb_width
        vol_spike = launch_vol_mult

        if pre_bb_width <= 5.5 and launch_vol_mult >= 2.2:
            pattern_tag = "초응축 돌파 폭발"
            pattern_note = f"발사직전 초응축({pre_bb_width:.1f}%) 후 양봉 거래량 {launch_vol_mult:.1f}배 폭발"
        elif pre_rsi6 <= 38.0 or pre_1h_ma20_dist <= -2.0:
            pattern_tag = "과매도 바닥 급반전"
            pattern_note = f"과매도 바닥(RSI {pre_rsi6:.1f}·1H이격 {pre_1h_ma20_dist:+.1f}%) 후 거래량 {launch_vol_mult:.1f}배 반전"
        elif pre_vol_dry_ratio <= 0.65:
            pattern_tag = "거래량 건조 후 발사"
            pattern_note = f"발사직전 거래량 건조({pre_vol_dry_ratio * 100:.0f}%) 후 {launch_vol_mult:.1f}배 폭발"
        else:
            pattern_tag = "1H 지지 추세가속"
            pattern_note = f"1H 추세선(이격 {pre_1h_ma20_dist:+.1f}%) 지지 + 발사 거래량 {launch_vol_mult:.1f}배 가속"

        post_hold_p = to_float(closes.iloc[-1], l_price)
        recent_tail_p = to_float(closes.iloc[-min(len(closes), 3):].mean(), l_price)
        post_sustain_pct = round(((min(post_hold_p, recent_tail_p) - l_price) / max(l_price, 1e-8)) * 100.0, 2) if l_price > 0 else 0.0

        caught_info = caught_map.get(sym)
        dna_cand = {
            "dna_version": DNA_VERSION,
            "btc_regime": reg_tag,
            "symbol": sym,
            "timestamp": int(time.time()),
            "change_24h": round(chg_24h, 2),
            "post_sustain_pct": post_sustain_pct,
            "caught_by_scanner": bool(caught_info is not None),
            "caught_track": caught_info["track_type"] if caught_info else "MISSED",
            "pre_bb_width": pre_bb_width,
            "pre_vol_dry_ratio": pre_vol_dry_ratio,
            "launch_vol_mult": launch_vol_mult,
            "pre_rsi6": pre_rsi6,
            "pre_1h_ma20_dist": pre_1h_ma20_dist,
            "pattern_tag": pattern_tag,
        }
        if _is_clean_dna_sample(dna_cand):
            dna = dna_cand

    return {
        "symbol": sym, "base": base, "price": price, "change_24h": chg_24h,
        "turnover_m": turn_m, "oi_m": oi_m, "oi_ratio": oi_ratio, "funding_pct": fund_pct,
        "vol_spike": vol_spike, "rsi15": rsi15, "squeeze_pct": squeeze_pct,
        "pattern_note": pattern_note, "htf_trend": htf_trend, "dna": dna, "dna_candidate": dna_cand,
    }


def _build_regime_dna_formula(pool_samples, reg_tag, now_ts):
    raw_cnt = len(pool_samples)
    weighted_pool = []
    missed_cnt = 0
    for s in pool_samples:
        weighted_pool.append(s)
        if not s.get("caught_by_scanner"):
            weighted_pool.append(s)
            missed_cnt += 1

    formula = {
        "enabled": False,
        "dna_version": DNA_VERSION,
        "btc_regime": reg_tag,
        "sample_count": raw_cnt,
        "missed_count": missed_cnt,
        "updated_at": now_ts,
    }
    if raw_cnt >= 5 and weighted_pool:
        bb_vals = [to_float(x.get("pre_bb_width"), 6.0) for x in weighted_pool]
        # 스텔스 매집(1.0~1.6) 및 폭발 거래량(15x+)은 폐기하지 않고 윈저라이징해 분포 안정화
        dry_vals = [min(1.0, to_float(x.get("pre_vol_dry_ratio"), 0.75)) for x in weighted_pool]
        lvol_vals = [min(15.0, to_float(x.get("launch_vol_mult"), 2.0)) for x in weighted_pool]
        rsi_vals = [to_float(x.get("pre_rsi6"), 48.0) for x in weighted_pool]
        dist_vals = [to_float(x.get("pre_1h_ma20_dist"), 0.0) for x in weighted_pool]
        tags = [str(x.get("pattern_tag") or "초응축 돌파 폭발") for x in weighted_pool]
        dominant_tag = max(set(tags), key=tags.count)

        formula.update({
            "enabled": True,
            "dominant_tag": dominant_tag,
            "bb_width_max": round(float(np.clip(np.percentile(bb_vals, 70), 4.0, 9.0)), 2),
            "vol_dry_max": round(float(np.clip(np.percentile(dry_vals, 70), 0.45, 0.90)), 2),
            "launch_vol_min": round(float(np.clip(np.percentile(lvol_vals, 35), 1.8, 3.2)), 2),
            "pre_rsi_min": round(float(np.clip(np.percentile(rsi_vals, 15), 22.0, 45.0)), 1),
            "pre_rsi_max": round(float(np.clip(np.percentile(rsi_vals, 80), 52.0, 65.0)), 1),
            "ma20_1h_dist_min": round(float(np.clip(np.percentile(dist_vals, 15), -4.0, 0.5)), 2),
            "ma20_1h_dist_max": round(float(np.clip(np.percentile(dist_vals, 80), 2.0, 5.5)), 2),
        })
    return formula


def _is_valid_legacy_migrated_dna(dna):
    """구 스키마(post_sustain_pct / regime 미기재) 정상 정제 표본 보존 검증"""
    if not isinstance(dna, dict):
        return False
    pre_rsi6 = to_float(dna.get("pre_rsi6"), 99.0)
    pre_vol_dry = to_float(dna.get("pre_vol_dry_ratio"), 9.9)
    launch_vol = to_float(dna.get("launch_vol_mult"), 0.0)
    pre_bb = to_float(dna.get("pre_bb_width"), 99.0)
    dist_1h = to_float(dna.get("pre_1h_ma20_dist"), 99.0)
    return (
        (pre_rsi6 < 68.0)
        and (0.05 <= pre_vol_dry <= 1.0)
        and (1.5 <= launch_vol <= 15.0)
        and (0.5 <= pre_bb <= 12.0)
        and (-8.0 <= dist_1h <= 8.0)
    )


def update_top5_dna_profile(promoted_or_analyzed, now_ts, active_btc_regime="BULL", respect_file_freeze=True):
    """24h 사후 생존 검증을 통과한 v4_clean_launchpad 표본만 레짐(BEAR/BULL/LEGACY_CLEAN)별로 분리 학습한다."""
    active_reg = "BEAR" if "BEAR" in str(active_btc_regime or "BULL").upper() else "BULL"
    profile = load_json_safe(DNA_PROFILE_FILE, {"samples": [], "active_dna_formula": {}, "regime_formulas": {}, "updated_at": 0})
    if respect_file_freeze and bool(profile.get("frozen")):
        af = dict(profile.get("active_dna_formula") or {})
        af["frozen"] = True
        return af
    samples = []
    for s in (profile.get("samples") or []):
        if (
            not isinstance(s, dict)
            or str(s.get("dna_version") or "") != DNA_VERSION
            or (now_ts - int(to_float(s.get("timestamp"), 0))) > DNA_RETENTION_SEC
            or is_stock_or_tradfi_symbol(s.get("symbol", ""))
        ):
            continue
        has_sustain = "post_sustain_pct" in s and not s.get("legacy_migrated")
        is_valid = _is_clean_dna_sample(s) if has_sustain else _is_valid_legacy_migrated_dna(s)
        if not is_valid:
            continue
        s_copy = dict(s)
        raw_reg = str(s_copy.get("btc_regime") or "").upper()
        if raw_reg in ("BEAR", "BULL"):
            s_copy["btc_regime"] = raw_reg
        elif raw_reg in ("LEGACY_CLEAN", "NEUTRAL", "BTC_NEUTRAL_MACRO"):
            s_copy["btc_regime"] = "LEGACY_CLEAN"
            s_copy.setdefault("regime", "BTC_NEUTRAL_MACRO")
            s_copy["legacy_migrated"] = True
        else:
            s_copy["btc_regime"] = "LEGACY_CLEAN"
            s_copy.setdefault("regime", "BTC_NEUTRAL_MACRO")
            s_copy["legacy_migrated"] = True
        samples.append(s_copy)

    for item in (promoted_or_analyzed or []):
        if not isinstance(item, dict):
            continue
        dna = item.get("dna") if ("dna" in item and isinstance(item.get("dna"), dict)) else (item if "pre_bb_width" in item else None)
        if not _is_clean_dna_sample(dna):
            continue
        dna_copy = dict(dna)
        dna_copy["btc_regime"] = "BEAR" if "BEAR" in str(dna_copy.get("btc_regime") or active_reg).upper() else "BULL"
        sym = str(dna_copy.get("symbol", "")).upper()
        new_ts = int(to_float(dna_copy.get("timestamp"), now_ts))
        dup_recent = any(
            str(s.get("symbol", "")).upper() == sym
            and abs(new_ts - int(to_float(s.get("timestamp"), 0))) < 21600
            for s in samples
        )
        if not dup_recent:
            samples.insert(0, dna_copy)

    samples.sort(key=lambda x: int(to_float(x.get("timestamp"), 0)), reverse=True)
    samples = samples[:160]
    bear_samples = [s for s in samples if s.get("btc_regime") == "BEAR"]
    bull_samples = [s for s in samples if s.get("btc_regime") == "BULL"]
    leg_samples = [s for s in samples if s.get("btc_regime") == "LEGACY_CLEAN"]
    bear_formula = _build_regime_dna_formula(bear_samples, "BEAR", now_ts)
    bull_formula = _build_regime_dna_formula(bull_samples, "BULL", now_ts)
    leg_formula = _build_regime_dna_formula(leg_samples, "LEGACY_CLEAN", now_ts)

    active_formula = dict(bear_formula if active_reg == "BEAR" else bull_formula)
    active_formula["total_sample_count"] = len(samples)
    profile["samples"] = samples
    profile["regime_formulas"] = {
        "BEAR_DNA": bear_formula,
        "BULL_DNA": bull_formula,
        "LEGACY_CLEAN": leg_formula,
    }
    profile["active_dna_formula"] = active_formula
    profile["updated_at"] = now_ts
    save_json_safe(DNA_PROFILE_FILE, profile)
    return active_formula


def compute_realistic_tp_from_own_episodes(state, now_ts, return_by_regime=False):
    """
    [MFE 생존자 편향 제거 + 3단 콜백 정합 TP1 하한(7.5%) + 레짐별 분리 학습]
    - 최근 21일 내 이미 마감된 모든 단기 에피소드 + 6시간 이상 경과 단기 에피소드 전체(fav >= 0 포함)로
      65 / 82 / 92 분위수 백업 TP 산출 (TP1 최소 하한 7.5% 보장)
    """
    tp1_floor = float(getattr(cfg, "TP1_LEARNED_MIN_PCT", 7.5))
    eps = (state.get("signal_episodes") or {}).values()
    short_mfes = []
    regime_mfes = {"BEAR": [], "BULL": []}
    for ep in eps:
        if not isinstance(ep, dict):
            continue
        if ep.get("is_long_term") or ep.get("track_type") == "TRACK_D":
            continue
        c_at = int(to_float(ep.get("created_at"), 0))
        if c_at <= 0 or (now_ts - c_at) > (21 * 86400):
            continue
        is_closed = bool(
            ep.get("sl_alerted")
            or ep.get("tp3_completed")
            or ep.get("trailing_closed")
            or ep.get("expired_closed")
            or ep.get("closed_alerted")
        )
        age_sec = now_ts - c_at
        if not is_closed and age_sec < 21600:
            continue
        fav = max(0.0, to_float(ep.get("max_favorable_pct"), 0.0))
        short_mfes.append(fav)
        reg_u = str(ep.get("macro_regime") or "").upper()
        if "BEAR" in reg_u:
            regime_mfes["BEAR"].append(fav)
        elif reg_u:
            regime_mfes["BULL"].append(fav)

    def _calc_triplet(vals):
        p1 = float(np.clip(np.percentile(vals, 65), tp1_floor, 9.5))
        p2 = float(np.clip(np.percentile(vals, 82), max(p1 + 4.5, 12.5), 16.5))
        p3 = float(np.clip(np.percentile(vals, 92), max(p2 + 6.0, 19.5), 26.0))
        return round(p1, 1), round(p2, 1), round(p3, 1)

    if len(short_mfes) >= 20:
        p1, p2, p3 = _calc_triplet(short_mfes)
    else:
        p1, p2, p3 = max(tp1_floor, 7.8), 14.0, 21.5

    if not return_by_regime:
        return p1, p2, p3, len(short_mfes)

    by_reg = {}
    for rk, rvals in regime_mfes.items():
        if len(rvals) >= 15:
            rp1, rp2, rp3 = _calc_triplet(rvals)
            by_reg[rk] = {
                "sample_count": len(rvals),
                "tp1_min_pct": rp1,
                "tp2_min_pct": rp2,
                "tp3_min_pct": rp3,
            }
    return p1, p2, p3, len(short_mfes), by_reg


def verify_48h_history(history_data, current_map, now_ts):
    records = history_data.get("records", [])
    valid_recs = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rec_ts = int(rec.get("timestamp", 0))
        age_h = (now_ts - rec_ts) / 3600.0
        sym = str(rec.get("symbol", "")).upper()
        entry_p = to_float(rec.get("price"), 0.0)
        if 0 <= age_h <= 96 and sym and entry_p > 0 and not is_stock_or_tradfi_symbol(sym):
            valid_recs.append(rec)

    def _display_priority(rec):
        age_h = (now_ts - int(rec.get("timestamp", 0))) / 3600.0
        if 6.0 <= age_h <= 54.0:
            return (0, -int(rec.get("timestamp", 0)))
        if 0.2 <= age_h < 6.0:
            return (1, -int(rec.get("timestamp", 0)))
        return (2, -int(rec.get("timestamp", 0)))

    valid_recs.sort(key=_display_priority)
    verified_lines, seen_syms = [], set()
    for rec in valid_recs:
        rec_ts = int(rec.get("timestamp", 0))
        age_h = (now_ts - rec_ts) / 3600.0
        sym = str(rec.get("symbol", "")).upper()
        entry_p = to_float(rec.get("price"), 0.0)

        curr_p = to_float(current_map.get(sym, {}).get("price"), entry_p)
        if not (0.25 <= (curr_p / entry_p) <= 15.0):
            curr_p = entry_p
        prev_max_h = to_float(rec.get("max_high_48h"), entry_p)
        if not (0.25 <= (prev_max_h / entry_p) <= 15.0):
            prev_max_h = entry_p
        max_h = max(prev_max_h, curr_p)

        if 0.2 <= age_h <= 54.0 and sym not in seen_syms and len(seen_syms) < 20:
            df_1h = fetch_klines(sym, interval="60", limit=48)
            if not df_1h.empty and "timestamp" in df_1h.columns:
                live_1h_c = to_float(df_1h["close"].iloc[-1], 0.0)
                if live_1h_c > 0 and 0.25 <= (live_1h_c / entry_p) <= 15.0:
                    curr_p = live_1h_c
                post_df = df_1h[df_1h["timestamp"] >= rec_ts * 1000]
                if not post_df.empty:
                    valid_highs = [
                        to_float(hv, 0.0)
                        for hv in post_df["high"].tolist()
                        if 0.25 <= (to_float(hv, 0.0) / entry_p) <= 15.0
                    ]
                    if valid_highs:
                        max_h = max(max_h, max(valid_highs), curr_p)

        rec["max_high_48h"] = max_h
        max_gain = round((max_h - entry_p) / entry_p * 100.0, 1)
        curr_gain = round((curr_p - entry_p) / entry_p * 100.0, 1)
        rec["max_gain_pct"] = max_gain

        # 24h 사후 생존 검증: 이미 급등한 Top5 기준선에서 급락 없이 추세 유지(>= -2% 또는 추가 MFE +8% & 현가 >= -4%) 시 정제 DNA 승격
        sustain_ok = (curr_gain >= -2.0 and max_gain >= 3.0) or (max_gain >= 8.0 and curr_gain >= -4.0) or (curr_gain >= 10.0)
        if age_h >= 24.0 and sustain_ok and not rec.get("dna_promoted"):
            snap = rec.get("dna_snapshot")
            if isinstance(snap, dict):
                promoted_snap = dict(snap)
                # 하락장 초입 +12~19% -> 24~48h 추가 +20~58% 폭발한 종목의 실제 누적 상승률 반영 + sustain 하한(12.0) 정합
                orig_chg = to_float(promoted_snap.get("change_24h"), to_float(rec.get("change_24h"), 0.0))
                eff_rally = round(max(orig_chg, orig_chg + max(0.0, max_gain)), 2)
                promoted_snap["change_24h"] = eff_rally
                promoted_snap["post_sustain_pct"] = max(
                    to_float(promoted_snap.get("post_sustain_pct"), 0.0),
                    max(curr_gain, 12.0),
                )
                promoted_snap["timestamp"] = now_ts
                if _is_clean_dna_sample(promoted_snap):
                    history_data.setdefault("promoted_dna_samples", []).append(promoted_snap)
                    rec["dna_promoted"] = True

        if age_h >= 0.2 and sym not in seen_syms and len(verified_lines) < 6:
            seen_syms.add(sym)
            base = sym.replace("USDT", "")
            status = "🚀추가급등" if max_gain >= 12.0 else ("✅상승유지" if curr_gain >= 0 else "📉차익조정")
            verified_lines.append(
                f"• ${base} ({age_h:.1f}h 경과 | {status}): 기준 {fmt_price(entry_p)} → 최고 {fmt_price(max_h)} (+{max_gain:.1f}%) | 현재 {curr_gain:+.1f}%"
            )

    valid_recs.sort(key=lambda x: int(x.get("timestamp", 0)), reverse=True)
    history_data["records"] = valid_recs[:50]
    return verified_lines


def _extract_dna_from_window(sym, df_15m, df_1h, btc_regime, chg_24h, sustain_pct, sample_ts, caught_info=None):
    """특정 시점의 15m/1H 캔들 창에서 실전 Track H와 동일한 발사대 DNA 피처를 추출한다."""
    if df_15m is None or df_15m.empty or len(df_15m) < 35:
        return None
    closes = df_15m["close"].astype(float)
    opens = df_15m["open"].astype(float)
    vols = df_15m["volume"].astype(float).fillna(0.0)
    price = to_float(closes.iloc[-1], 0.0)
    if price <= 0:
        return None

    rsi6_s = calc_rsi(closes, 6)
    ma20_s = closes.rolling(20, min_periods=5).mean()
    std20_s = closes.rolling(20, min_periods=5).std().fillna(0.0)
    bb_width_s = ((std20_s * 4.0) / ma20_s.replace(0, np.nan) * 100.0).fillna(6.0)

    l_idx = _find_launchpad_index(df_15m)
    pre_idx = max(20, l_idx - 1)
    l_ts = to_float(df_15m["timestamp"].iloc[l_idx], 0.0)
    l_price = to_float(opens.iloc[l_idx], price)
    if l_price <= 0:
        return None

    pre_bb_width = round(to_float(bb_width_s.iloc[max(0, pre_idx - 8) : pre_idx + 1].min(), 6.0), 2)
    pre_rsi6 = round(to_float(rsi6_s.iloc[pre_idx], 50.0), 1)
    v_pre_recent = to_float(vols.iloc[max(0, pre_idx - 5) : pre_idx + 1].mean(), 1.0)
    v_pre_base = to_float(vols.iloc[max(0, pre_idx - 23) : max(1, pre_idx - 5)].mean(), v_pre_recent)
    pre_vol_dry_ratio = round(float(np.clip(v_pre_recent / max(v_pre_base, 1e-8), 0.05, 3.0)), 2)

    v_base_20 = to_float(vols.iloc[max(0, l_idx - 20) : l_idx].mean(), 1.0)
    l_win = df_15m.iloc[l_idx : min(len(df_15m), l_idx + 2)]
    l_bull_vols = []
    for _, rw in l_win.iterrows():
        ro, rh, rl, rc, rv = (
            to_float(rw["open"]), to_float(rw["high"]),
            to_float(rw["low"]), to_float(rw["close"]), to_float(rw["volume"]),
        )
        uwick = (rh - max(ro, rc)) / max(rh - rl, 1e-12)
        if rc > ro and uwick <= 0.45:
            l_bull_vols.append(rv)
    v_launch_max = max(l_bull_vols) if l_bull_vols else to_float(vols.iloc[l_idx], v_base_20)
    launch_vol_mult = round(float(np.clip(v_launch_max / max(v_base_20, 1e-8), 0.5, 50.0)), 2)

    pre_1h_ma20_dist = 0.0
    if df_1h is not None and not df_1h.empty and len(df_1h) >= 20 and "timestamp" in df_1h.columns and l_ts > 0:
        before_1h = df_1h[df_1h["timestamp"] <= l_ts]
        if len(before_1h) >= 20:
            ma20_at_launch = to_float(before_1h["close"].astype(float).rolling(20, min_periods=5).mean().iloc[-1], l_price)
            if ma20_at_launch > 0:
                pre_1h_ma20_dist = round(((l_price - ma20_at_launch) / ma20_at_launch) * 100.0, 2)

    if pre_bb_width <= 5.5 and launch_vol_mult >= 2.2:
        pattern_tag = "초응축 돌파 폭발"
    elif pre_rsi6 <= 38.0 or pre_1h_ma20_dist <= -2.0:
        pattern_tag = "과매도 바닥 급반전"
    elif pre_vol_dry_ratio <= 0.65:
        pattern_tag = "거래량 건조 후 발사"
    else:
        pattern_tag = "1H 지지 추세가속"

    reg_tag = "BEAR" if "BEAR" in str(btc_regime or "BULL").upper() else "BULL"
    cand = {
        "dna_version": DNA_VERSION,
        "btc_regime": reg_tag,
        "symbol": str(sym).upper(),
        "timestamp": int(sample_ts),
        "change_24h": round(to_float(chg_24h, 0.0), 2),
        "post_sustain_pct": round(to_float(sustain_pct, 0.0), 2),
        "caught_by_scanner": bool(caught_info is not None),
        "caught_track": caught_info["track_type"] if isinstance(caught_info, dict) else "MISSED",
        "pre_bb_width": pre_bb_width,
        "pre_vol_dry_ratio": pre_vol_dry_ratio,
        "launch_vol_mult": launch_vol_mult,
        "pre_rsi6": pre_rsi6,
        "pre_1h_ma20_dist": pre_1h_ma20_dist,
        "pattern_tag": pattern_tag,
        "backfilled_45d": True,
    }
    return cand if _is_clean_dna_sample(cand) else None


def _build_btc_historical_regime_series():
    """BTCUSDT 과거 ~115일 1D + 4H 캔들로 시점별 BEAR/BULL 레짐 판별 함수를 생성한다."""
    df4h = fetch_klines("BTCUSDT", interval="240", limit=700, allow_historical=True)
    df1d = fetch_klines("BTCUSDT", interval="D", limit=160, allow_historical=True)

    bear_4h_map = []
    if df4h is not None and not df4h.empty and len(df4h) >= 50:
        c4 = df4h["close"].astype(float)
        ema20 = c4.ewm(span=20, adjust=False, min_periods=10).mean()
        ema50 = c4.ewm(span=50, adjust=False, min_periods=20).mean()
        ts4 = df4h["timestamp"].astype("int64").values
        for i in range(len(df4h)):
            c_v, e20, e50 = float(c4.iloc[i]), float(ema20.iloc[i]), float(ema50.iloc[i])
            bear_4h_map.append((int(ts4[i]), bool(c_v > 0 and e20 > 0 and e50 > 0 and c_v < e20 < e50)))

    bear_1d_map = []
    if df1d is not None and not df1d.empty and len(df1d) >= 26:
        c1 = df1d["close"].astype(float)
        ma20 = c1.rolling(20, min_periods=10).mean()
        _, _, ppo_h = _calc_ppo(c1, 12, 26, 9)
        ts1 = df1d["timestamp"].astype("int64").values
        for i in range(len(df1d)):
            c_v, m20, ph = float(c1.iloc[i]), to_float(ma20.iloc[i], 0.0), to_float(ppo_h.iloc[i], 0.0)
            bear_1d_map.append((int(ts1[i]), bool(c_v > 0 and m20 > 0 and c_v < m20 and ph < 0.0)))

    def _lookup_regime(ts_ms):
        b4 = False
        for t, flg in bear_4h_map:
            if t <= ts_ms:
                b4 = flg
            else:
                break
        b1 = False
        for t, flg in bear_1d_map:
            if t <= ts_ms:
                b1 = flg
            else:
                break
        return "BEAR" if (b4 or b1) else "BULL"

    return _lookup_regime


def backfill_historical_regime_dna(now_ts=None, max_symbols=140, target_per_regime=24):
    """
    [1회성 실데이터 41~112일 Bybit OHLCV 백필 — AI API 0%]
    - Bybit 상위 유동성 암호화폐 1H 1,000봉(~41일, 부족 레짐은 83일/112일까지 자동 확장)에서 24h +20% 이상 급등 + 사후 24h 생존 검증 통과 이벤트 탐색
    - 검증된 BEAR/BULL 이벤트 시점의 실제 15m 200봉 + 1H 72봉을 조회해 Track H와 100% 동일 스케일로 정제 DNA 추출
    """
    cur_ts = int(now_ts if now_ts is not None else time.time())
    if cfg.is_auto_learning_frozen(cur_ts):
        print("[DNA 백필 스킵] AUTO_LEARNING_FROZEN 상태입니다.")
        return {"bear_added": 0, "bull_added": 0, "total_added": 0}

    candidates, _, _ = get_scanner_candidates()
    valid_syms, _ = get_valid_bybit_linear_symbols()
    pool = [
        c for c in candidates
        if (not valid_syms or c.get("symbol") in valid_syms)
        and not is_stock_or_tradfi_symbol(c.get("symbol", ""))
        and str(c.get("symbol", "")).upper() not in ("BTCUSDT", "ETHUSDT")
        and to_float(c.get("turnover_m"), 0.0) >= 2.0
    ]
    pool.sort(key=lambda x: to_float(x.get("turnover_m"), 0.0), reverse=True)
    scan_syms = [c["symbol"] for c in pool[: int(max_symbols)]]
    if not scan_syms:
        return {"bear_added": 0, "bull_added": 0, "total_added": 0}

    lookup_regime = _build_btc_historical_regime_series()
    events_by_reg = {"BEAR": [], "BULL": []}

    def _scan_1h_surges(sym, end_ms_scan=None, limit_bars=1000):
        found = []
        try:
            df1h = fetch_klines(sym, interval="60", limit=limit_bars, end_ms=end_ms_scan, allow_historical=True)
            if df1h is None or df1h.empty or len(df1h) < 96:
                return found
            closes = df1h["close"].astype(float).values
            highs = df1h["high"].astype(float).values
            ts_arr = df1h["timestamp"].astype("int64").values
            i = 48
            end_lim = len(df1h) - 25
            while i < end_lim:
                base_p = closes[i - 24]
                if base_p <= 0:
                    i += 1
                    continue
                chg_24 = ((closes[i] - base_p) / base_p) * 100.0
                if chg_24 >= 20.0:
                    # 사후 24h 생존 검증 (Zero-Lookahead: 실제 이후 24시간 캔들 기준)
                    post_c = closes[i + 24]
                    post_h = float(np.max(highs[i + 1 : i + 25]))
                    curr_g = ((post_c - closes[i]) / max(closes[i], 1e-8)) * 100.0
                    max_g = ((post_h - closes[i]) / max(closes[i], 1e-8)) * 100.0
                    sustain_ok = (curr_g >= -2.0 and max_g >= 3.0) or (max_g >= 8.0 and curr_g >= -4.0) or (curr_g >= 10.0)
                    if sustain_ok:
                        sustain_from_base = ((min(post_c, closes[i]) - base_p) / base_p) * 100.0
                        reg = lookup_regime(int(ts_arr[i]))
                        found.append({
                            "symbol": sym,
                            "surge_ts_ms": int(ts_arr[i]),
                            "btc_regime": reg,
                            "change_24h": round(max(chg_24, chg_24 + max(0.0, max_g)), 2),
                            "sustain_pct": round(max(sustain_from_base, 12.0), 2),
                        })
                        i += 48  # 동일 급등 파동 중복 집계 차단
                        continue
                i += 1
        except Exception:
            pass
        return found

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_scan_1h_surges, s) for s in scan_syms]
        for fut in as_completed(futs):
            for ev in (fut.result() or []):
                events_by_reg[ev["btc_regime"]].append(ev)

    # 최근 41일 중 한쪽 레짐(BEAR 또는 BULL) 표본이 부족하면 41~83일 / 82~112일 구간 자동 확장 탐색
    seen_ev_keys = {(ev["symbol"], int(ev["surge_ts_ms"]) // 86400000) for rk in ("BEAR", "BULL") for ev in events_by_reg[rk]}
    if len(events_by_reg["BEAR"]) < int(target_per_regime) or len(events_by_reg["BULL"]) < int(target_per_regime):
        pass2_end_ms = (cur_ts - (41 * 86400)) * 1000
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs2 = [ex.submit(_scan_1h_surges, s, pass2_end_ms, 1000) for s in scan_syms[:110]]
            for fut in as_completed(futs2):
                for ev in (fut.result() or []):
                    ek = (ev["symbol"], int(ev["surge_ts_ms"]) // 86400000)
                    if ek not in seen_ev_keys:
                        seen_ev_keys.add(ek)
                        events_by_reg[ev["btc_regime"]].append(ev)

    if len(events_by_reg["BEAR"]) < 14 or len(events_by_reg["BULL"]) < 14:
        pass3_end_ms = (cur_ts - (82 * 86400)) * 1000
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs3 = [ex.submit(_scan_1h_surges, s, pass3_end_ms, 720) for s in scan_syms[:90]]
            for fut in as_completed(futs3):
                for ev in (fut.result() or []):
                    ek = (ev["symbol"], int(ev["surge_ts_ms"]) // 86400000)
                    if ek not in seen_ev_keys:
                        seen_ev_keys.add(ek)
                        events_by_reg[ev["btc_regime"]].append(ev)

    selected_events = []
    for rk in ("BEAR", "BULL"):
        evs = sorted(events_by_reg[rk], key=lambda x: x["change_24h"], reverse=True)
        # 심볼 편중 방지: 레짐당 동일 심볼 최대 2회
        sym_cnt = {}
        picked = []
        for ev in evs:
            s = ev["symbol"]
            if sym_cnt.get(s, 0) >= 2:
                continue
            sym_cnt[s] = sym_cnt.get(s, 0) + 1
            picked.append(ev)
            if len(picked) >= int(target_per_regime) + 20:
                break
        selected_events.extend(picked)

    extracted = []
    def _extract_ev(ev):
        try:
            end_ms = int(ev["surge_ts_ms"])
            df_15m = fetch_klines(ev["symbol"], interval="15", limit=200, end_ms=end_ms, allow_historical=True)
            df_1h = fetch_klines(ev["symbol"], interval="60", limit=72, end_ms=end_ms, allow_historical=True)
            return _extract_dna_from_window(
                ev["symbol"],
                df_15m,
                df_1h,
                ev["btc_regime"],
                ev["change_24h"],
                ev["sustain_pct"],
                sample_ts=int(end_ms // 1000),
            )
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_extract_ev, ev) for ev in selected_events]
        for fut in as_completed(futs):
            res_dna = fut.result()
            if res_dna:
                extracted.append(res_dna)

    bear_dnas = [d for d in extracted if d["btc_regime"] == "BEAR"][: int(target_per_regime)]
    bull_dnas = [d for d in extracted if d["btc_regime"] == "BULL"][: int(target_per_regime)]
    all_dnas = bear_dnas + bull_dnas
    btc_reg_now = _detect_btc_dna_regime()
    if all_dnas:
        update_top5_dna_profile(all_dnas, cur_ts, active_btc_regime=btc_reg_now, respect_file_freeze=False)

    print(
        f"[45일 실데이터 DNA 백필 완료] 후보 {len(scan_syms)}종목 스캔 -> "
        f"BEAR {len(bear_dnas)}건 / BULL {len(bull_dnas)}건 정제 채택 (총 {len(all_dnas)}건)"
    )
    return {"bear_added": len(bear_dnas), "bull_added": len(bull_dnas), "total_added": len(all_dnas)}


def freeze_all_learning_artifacts(now_ts=None):
    """
    [2027-01-01 원클릭 동결 스냅샷 잠금]
    - top5_dna_profile.json / analyzer_history.json(TP) / postmortem_db.json에 frozen=True 영구 봉인
    - 이후 시간 경과로 인한 7일/14일/45일 만료·변동 0%, 시총 캐시만 단독 일일 갱신 유지
    """
    cur_ts = int(now_ts if now_ts is not None else time.time())
    sealed = []

    dna_prof = load_json_safe(DNA_PROFILE_FILE, {})
    if isinstance(dna_prof, dict) and dna_prof and not dna_prof.get("frozen"):
        dna_prof["frozen"] = True
        dna_prof["frozen_at"] = cur_ts
        save_json_safe(DNA_PROFILE_FILE, dna_prof)
        sealed.append("top5_dna_profile.json")

    hist = load_history_safe()
    if isinstance(hist, dict) and not hist.get("frozen"):
        hist["frozen"] = True
        hist["frozen_at"] = cur_ts
        save_json_safe(HISTORY_FILE, hist)
        sealed.append("analyzer_history.json")

    if postmortem is not None and hasattr(postmortem, "freeze_postmortem_snapshot"):
        try:
            if postmortem.freeze_postmortem_snapshot(now_ts=cur_ts):
                sealed.append("postmortem_db.json")
        except Exception as exc:
            print(f"[postmortem 동결 예외] {exc}")
    return sealed


def main():
    now_ts = int(time.time())
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")

    # 시가총액 캐시는 자동학습 동결 후에도 3단 고정 콜백(시총>=500M) 판별을 위해 매일 정상 갱신 유지
    mc_total, mc_fresh = update_market_cap_cache(now_ts)

    if cfg.is_auto_learning_frozen(now_ts):
        sealed = freeze_all_learning_artifacts(now_ts=now_ts)
        print(
            f"🔒 [Bybit 자동학습 동결 모드(FREEZE)] ({now_str}) | "
            f"시총 캐시 단독 갱신: 총 {mc_total}종목 (금회 {mc_fresh}종목) | "
            f"동결 봉인: {sealed if sealed else '이미 동결 완료 (DNA·TP·오답 스냅샷 영구 유지)'}"
        )
        return

    if "--backfill-dna" in sys.argv:
        backfill_historical_regime_dna(now_ts=now_ts)

    state = load_merged_state()
    caught_map = get_recent_scanner_caught_map(state, now_ts)
    btc_reg_now = _detect_btc_dna_regime()

    candidates, _, _ = get_scanner_candidates()
    valid_syms, _ = get_valid_bybit_linear_symbols()
    if valid_syms:
        candidates = [c for c in candidates if c.get("symbol") in valid_syms and not is_stock_or_tradfi_symbol(c.get("symbol", ""))]

    history_data = load_history_safe()
    history_data["promoted_dna_samples"] = []
    current_map = {c["symbol"]: c for c in candidates}
    verified_48h_lines = verify_48h_history(history_data, current_map, now_ts)
    promoted_dna = list(history_data.pop("promoted_dna_samples", []) or [])

    top5 = sorted(candidates, key=lambda x: to_float(x.get("change_24h")), reverse=True)[:5]
    analyzed_top5 = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        f_map = {ex.submit(analyze_top_gainer_with_dna, c, caught_map, btc_reg_now): idx for idx, c in enumerate(top5)}
        temp_list = [None] * len(top5)
        for fut in as_completed(f_map):
            idx = f_map[fut]
            try:
                temp_list[idx] = fut.result()
            except Exception as e:
                print(f"[Top5 DNA 분석 예외] idx={idx}: {e}")
        analyzed_top5 = [x for x in temp_list if x is not None]

    # 당일 Top 5는 바로 편입하지 않고 24h 사후검증 통과 표본만 정제 DNA로 승격
    dna_formula = update_top5_dna_profile(promoted_dna, now_ts, active_btc_regime=btc_reg_now)

    for info in analyzed_top5:
        already_recent = any(
            isinstance(r, dict)
            and str(r.get("symbol", "")).upper() == info["symbol"]
            and (now_ts - int(r.get("timestamp", 0))) < 21600
            for r in history_data["records"]
        )
        if not already_recent:
            history_data["records"].insert(0, {
                "symbol": info["symbol"], "price": info["price"], "change_24h": info["change_24h"],
                "max_high_48h": info["price"], "max_gain_pct": 0.0, "timestamp": now_ts,
                "btc_regime": btc_reg_now, "dna_snapshot": info.get("dna_candidate"), "dna_promoted": False,
            })

    p1_l, p2_l, p3_l, ep_n, tp_by_reg = compute_realistic_tp_from_own_episodes(state, now_ts, return_by_regime=True)
    tp_obj = {
        "source": "own_episodes_mfe_unbiased",
        "sample_count": ep_n,
        "tp1_min_pct": p1_l,
        "tp2_min_pct": p2_l,
        "tp3_min_pct": p3_l,
        "by_regime": tp_by_reg,
        "updated_at": now_ts,
    }
    history_data["learned_tp_params"] = tp_obj
    history_data["dynamic_tp_tuning"] = tp_obj
    save_json_safe(HISTORY_FILE, history_data)

    log_lines = [
        f"🧬 [Bybit 백그라운드 학습 완료 ({DNA_VERSION})] ({now_str})",
        f"• 시가총액 캐시(충돌티커 배제): 총 {mc_total}종목 (금회 {mc_fresh}종목) | 자체 MFE({ep_n}건·무편향) 백업 TP: +{p1_l:.1f}% / +{p2_l:.1f}% / +{p3_l:.1f}%",
        f"• 48h 검증 {len(verified_48h_lines)}건 | 현재레짐 DNA 표본: {dna_formula.get('sample_count', 0)}건 (활성={dna_formula.get('enabled')} | 전체누적 {dna_formula.get('total_sample_count', dna_formula.get('sample_count', 0))}건)",
    ]
    for idx, it in enumerate(analyzed_top5, 1):
        dna = it.get("dna")
        if dna:
            c_tag = f"✅포착({dna.get('caught_track')})" if dna.get("caught_by_scanner") else "❌미포착"
            log_lines.append(
                f"  {idx}. ${it['base']} ({it['change_24h']:+.1f}%) [{c_tag} · 정제표본채택] | "
                f"응축 {dna.get('pre_bb_width', 0)}% · 건조 {dna.get('pre_vol_dry_ratio', 0)} · "
                f"발사양봉 {dna.get('launch_vol_mult', 0)}x · 직전RSI {dna.get('pre_rsi6', 0)}"
            )
        else:
            log_lines.append(f"  {idx}. ${it['base']} ({it['change_24h']:+.1f}%) [과열/비정형 표본 제외]")

    full_log = "\n".join(log_lines)
    print(full_log)
    send_telegram_report(full_log)


if __name__ == "__main__":
    main()
# === END OF FILE ===
