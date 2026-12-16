import time
import threading
from datetime import datetime

import config as cfg
from config import KST, BROWSER_HEADERS, to_float
import api

# 순환 참조 금지: orderflow_shield.py -> api.py 단방향 의존만 허용

_OF_LOCK = threading.RLock()
_OF_SNAPSHOT_CACHE = {}
_SPOT_UNLISTED_NEG_CACHE = {}
_BINANCE_SPOT_DIRECT_BLOCKED = False

_SPOT_NEG_CACHE_TTL_SEC = 6 * 3600
_MAX_CACHE_ENTRIES = 500
_LIVE_BAR_GUARD_MS = 180_000
_RECENT_TRADE_WINDOW_MS = 900_000
_RECENT_TRADE_MIN_COUNT = 30
_RECENT_TRADE_MIN_USDT = 5000.0


def _is_spot_direct_blocked():
    with _OF_LOCK:
        return bool(_BINANCE_SPOT_DIRECT_BLOCKED)


def _set_spot_direct_blocked(val=True):
    global _BINANCE_SPOT_DIRECT_BLOCKED
    with _OF_LOCK:
        _BINANCE_SPOT_DIRECT_BLOCKED = bool(val)


def clear_orderflow_caches():
    """테스트 및 수동 리셋용 메모리 캐시 초기화"""
    global _BINANCE_SPOT_DIRECT_BLOCKED
    with _OF_LOCK:
        _OF_SNAPSHOT_CACHE.clear()
        _SPOT_UNLISTED_NEG_CACHE.clear()
        _BINANCE_SPOT_DIRECT_BLOCKED = False


def _calc_kline_taker_and_structure(rows, now_ms):
    """
    Binance /fapi/v1/klines 또는 /api/v3/klines 15m 배열 파싱.
    - 3분 미만 진행봉 가드: elapsed_ms < 180000 시 [-2] + [-1] 합산 & 직전 확정 2봉 기준 Lower High 판정.
    """
    if not isinstance(rows, list) or len(rows) < 2:
        return None, 0.0, False, False

    last = rows[-1]
    prev = rows[-2]
    if not (isinstance(last, (list, tuple)) and len(last) >= 11 and isinstance(prev, (list, tuple)) and len(prev) >= 11):
        return None, 0.0, False, False

    last_open_ms = int(to_float(last[0], 0.0))
    elapsed_ms = now_ms - last_open_ms

    o_last = to_float(last[1], 0.0)
    h_last = to_float(last[2], 0.0)
    l_last = to_float(last[3], 0.0)
    c_last = to_float(last[4], 0.0)
    qv_last = to_float(last[7], 0.0)
    tb_qv_last = to_float(last[10], 0.0)

    o_prev = to_float(prev[1], 0.0)
    h_prev = to_float(prev[2], 0.0)
    l_prev = to_float(prev[3], 0.0)
    c_prev = to_float(prev[4], 0.0)
    qv_prev = to_float(prev[7], 0.0)
    tb_qv_prev = to_float(prev[10], 0.0)

    if elapsed_ms < _LIVE_BAR_GUARD_MS:
        qv_sum = qv_prev + qv_last
        tb_sum = tb_qv_prev + tb_qv_last
        taker_buy_pct = round((tb_sum / qv_sum) * 100.0, 1) if qv_sum > 0.0 else None
        chg_15m_pct = round(((c_last - o_prev) / o_prev) * 100.0, 2) if o_prev > 0.0 else 0.0
        if len(rows) >= 3 and isinstance(rows[-3], (list, tuple)) and len(rows[-3]) >= 5:
            h_prev2 = to_float(rows[-3][2], 0.0)
            l_prev2 = to_float(rows[-3][3], 0.0)
            c_prev2 = to_float(rows[-3][4], 0.0)
            is_lh = bool((h_prev < h_prev2) and (c_prev < c_prev2) and (c_last <= c_prev * 1.001))
            is_hl = bool((l_prev > l_prev2) and (c_prev > c_prev2) and (c_last >= c_prev * 0.999))
        else:
            is_lh = False
            is_hl = False
        return taker_buy_pct, chg_15m_pct, is_lh, is_hl

    taker_buy_pct = round((tb_qv_last / qv_last) * 100.0, 1) if qv_last > 0.0 else None
    chg_15m_pct = round(((c_last - o_last) / o_last) * 100.0, 2) if o_last > 0.0 else 0.0
    is_lh = bool((h_last < h_prev) and (c_last < c_prev))
    is_hl = bool((l_last > l_prev) and (c_last > c_prev))
    return taker_buy_pct, chg_15m_pct, is_lh, is_hl


def _calc_df_price_structure(df_15m, now_ms):
    """Bybit fetch_klines DataFrame 기반 15m 가격 구조 (동일 3분 미만 진행봉 가드 적용)"""
    if df_15m is None or getattr(df_15m, "empty", True) or len(df_15m) < 2:
        return 0.0, False, False

    last = df_15m.iloc[-1]
    prev = df_15m.iloc[-2]
    last_open_ms = int(to_float(last.get("timestamp") if hasattr(last, "get") else last["timestamp"], 0.0))
    elapsed_ms = now_ms - last_open_ms

    o_last, h_last, l_last, c_last = (
        to_float(last["open"], 0.0),
        to_float(last["high"], 0.0),
        to_float(last["low"], 0.0),
        to_float(last["close"], 0.0),
    )
    o_prev, h_prev, l_prev, c_prev = (
        to_float(prev["open"], 0.0),
        to_float(prev["high"], 0.0),
        to_float(prev["low"], 0.0),
        to_float(prev["close"], 0.0),
    )

    if elapsed_ms < _LIVE_BAR_GUARD_MS:
        chg_15m_pct = round(((c_last - o_prev) / o_prev) * 100.0, 2) if o_prev > 0.0 else 0.0
        if len(df_15m) >= 3:
            prev2 = df_15m.iloc[-3]
            h_prev2 = to_float(prev2["high"], 0.0)
            l_prev2 = to_float(prev2["low"], 0.0)
            c_prev2 = to_float(prev2["close"], 0.0)
            is_lh = bool((h_prev < h_prev2) and (c_prev < c_prev2) and (c_last <= c_prev * 1.001))
            is_hl = bool((l_prev > l_prev2) and (c_prev > c_prev2) and (c_last >= c_prev * 0.999))
        else:
            is_lh, is_hl = False, False
        return chg_15m_pct, is_lh, is_hl

    chg_15m_pct = round(((c_last - o_last) / o_last) * 100.0, 2) if o_last > 0.0 else 0.0
    is_lh = bool((h_last < h_prev) and (c_last < c_prev))
    is_hl = bool((l_last > l_prev) and (c_last > c_prev))
    return chg_15m_pct, is_lh, is_hl


def _fetch_bybit_json_direct_or_proxy(path_and_query, timeout=3.0):
    """Bybit 직통 우선 (403/451 시 프록시 폴백)"""
    if not api._is_bybit_direct_blocked():
        for host in api.BYBIT_HOST_NAMES:
            try:
                url = api.clean_url(f"{api.SCHEME}{host}{path_and_query}")
                resp = api._http_get(url, headers=BROWSER_HEADERS, timeout=timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict) and int(to_float(data.get("retCode"), -1)) == 0:
                        return data
                elif resp.status_code in (403, 451):
                    break
            except Exception:
                continue
    return api._fetch_bybit_json_via_proxy(path_and_query, timeout=max(3.5, timeout))


def _fetch_bybit_recent_trade_buy_pct(sym, now_ms):
    """
    Bybit 단독 상장 코인 2순위 폴백:
    - /v5/market/recent-trade?category=linear&symbol={sym}&limit=500
    - 최근 15분(now_ms - 900000 <= time) 체결만 엄격 필터링
    - 필터링 체결 건수 >= 30 AND 총 체결 거래대금 >= 5,000 USDT일 때만 side=='Buy' 비중 반환 (미달 시 None 중립)
    """
    try:
        q = f"/v5/market/recent-trade?category=linear&symbol={sym}&limit=500"
        data = _fetch_bybit_json_direct_or_proxy(q, timeout=3.0)
        if not isinstance(data, dict):
            return None
        trades = (data.get("result") or {}).get("list") or []
        if not isinstance(trades, list) or not trades:
            return None

        cutoff_ms = now_ms - _RECENT_TRADE_WINDOW_MS
        cnt = 0
        total_usdt = 0.0
        buy_usdt = 0.0
        for t in trades:
            if not isinstance(t, dict):
                continue
            t_ms = int(to_float(t.get("time"), 0.0))
            if t_ms < cutoff_ms:
                continue
            px = to_float(t.get("price"), 0.0)
            sz = to_float(t.get("size"), 0.0)
            if px <= 0.0 or sz <= 0.0:
                continue
            val = px * sz
            cnt += 1
            total_usdt += val
            if str(t.get("side") or "").strip().lower() == "buy":
                buy_usdt += val

        if cnt < _RECENT_TRADE_MIN_COUNT or total_usdt < _RECENT_TRADE_MIN_USDT:
            return None
        return round((buy_usdt / total_usdt) * 100.0, 1)
    except Exception:
        return None


def _fetch_binance_spot_klines(spot_sym, now_sec):
    """
    바이낸스 현물 15m 캔들 조회:
    - 현물 미상장(HTTP 400 / -1121) 6시간 네거티브 캐시
    - api.binance.com 직통 403/451 1회 감지 시 _BINANCE_SPOT_DIRECT_BLOCKED 활성화 -> 이후 프록시 직행
    """
    with _OF_LOCK:
        neg = _SPOT_UNLISTED_NEG_CACHE.get(spot_sym)
        if neg and (now_sec - to_float(neg.get("ts"), 0.0)) < _SPOT_NEG_CACHE_TTL_SEC:
            return None

    spot_url = api.clean_url(f"{api.SCHEME}api.binance.com/api/v3/klines?symbol={spot_sym}&interval=15m&limit=3")
    if not _is_spot_direct_blocked():
        try:
            resp = api._http_get(spot_url, headers=BROWSER_HEADERS, timeout=2.5)
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, list) else None
            if resp.status_code == 400:
                with _OF_LOCK:
                    _SPOT_UNLISTED_NEG_CACHE[spot_sym] = {"ts": now_sec}
                    api._prune_mem_cache(_SPOT_UNLISTED_NEG_CACHE, max_size=_MAX_CACHE_ENTRIES)
                return None
            if resp.status_code in (403, 451):
                _set_spot_direct_blocked(True)
        except Exception:
            pass

    proxy_data = api._fetch_json_via_proxy(spot_url, timeout=3.5)
    if isinstance(proxy_data, list):
        return proxy_data
    if isinstance(proxy_data, dict) and str(proxy_data.get("code", "")) in ("-1121", "-1100"):
        with _OF_LOCK:
            _SPOT_UNLISTED_NEG_CACHE[spot_sym] = {"ts": now_sec}
            api._prune_mem_cache(_SPOT_UNLISTED_NEG_CACHE, max_size=_MAX_CACHE_ENTRIES)
    return None


def _fetch_oi_15m_qty_change(sym, bn_fut_cands, now_ms):
    """
    정밀 15분 코인 수량 OI 증감률(%) 및 지연 시각(oi_ts_kst) 산출.
    - 반드시 USD 금액이 아닌 코인 수량 기준 (Binance sumOpenInterest / Bybit openInterest)
    - 타임스탬프 오름차순 정렬 강제 (Bybit 역순 응답 부호 반전 차단)
    - ORDERFLOW_OI_MAX_STALE_SEC(1800초 = 30분) 초과 지연 시 None 무효화
    """
    max_stale_sec = float(getattr(cfg, "ORDERFLOW_OI_MAX_STALE_SEC", 1800))

    # 1순위: 바이낸스 openInterestHist (5m x 4)
    for bn_sym in bn_fut_cands:
        try:
            raw_oi = api._fetch_binance_fapi_json(
                f"/futures/data/openInterestHist?symbol={bn_sym}&period=5m&limit=4",
                timeout=2.8,
            )
            if not isinstance(raw_oi, list) or len(raw_oi) < 2:
                continue
            rows = [
                r for r in raw_oi
                if isinstance(r, dict) and to_float(r.get("timestamp"), 0.0) > 0.0 and to_float(r.get("sumOpenInterest"), 0.0) > 0.0
            ]
            if len(rows) < 2:
                continue
            rows.sort(key=lambda r: int(to_float(r.get("timestamp"), 0.0)))
            latest = rows[-1]
            latest_ts_ms = int(to_float(latest.get("timestamp"), 0.0))
            stale_sec = (now_ms - latest_ts_ms) / 1000.0
            if stale_sec > max_stale_sec:
                return None, ""

            target_prev_ms = latest_ts_ms - 900_000
            prev_row = min(rows[:-1], key=lambda r: abs(int(to_float(r.get("timestamp"), 0.0)) - target_prev_ms))
            qty_now = to_float(latest.get("sumOpenInterest"), 0.0)
            qty_prev = to_float(prev_row.get("sumOpenInterest"), 0.0)
            if qty_prev <= 0.0:
                return None, ""
            chg_pct = round(((qty_now - qty_prev) / qty_prev) * 100.0, 2)
            oi_ts_kst = datetime.fromtimestamp(latest_ts_ms / 1000.0, tz=KST).strftime("%H:%M") if stale_sec >= 180.0 else ""
            return chg_pct, oi_ts_kst
        except Exception:
            continue

    # 2순위 폴백: Bybit open-interest (5min x 4 — Bybit 응답은 최신이 list[0] 내림차순이므로 오름차순 정렬 강제!)
    try:
        q = f"/v5/market/open-interest?category=linear&symbol={sym}&intervalTime=5min&limit=4"
        bybit_oi = _fetch_bybit_json_direct_or_proxy(q, timeout=3.0)
        if isinstance(bybit_oi, dict):
            raw_list = (bybit_oi.get("result") or {}).get("list") or []
            rows = [
                r for r in raw_list
                if isinstance(r, dict) and to_float(r.get("timestamp"), 0.0) > 0.0 and to_float(r.get("openInterest"), 0.0) > 0.0
            ]
            if len(rows) >= 2:
                rows.sort(key=lambda r: int(to_float(r.get("timestamp"), 0.0)))
                latest = rows[-1]
                oldest = rows[0]
                latest_ts_ms = int(to_float(latest.get("timestamp"), 0.0))
                stale_sec = (now_ms - latest_ts_ms) / 1000.0
                if stale_sec > max_stale_sec:
                    return None, ""
                qty_now = to_float(latest.get("openInterest"), 0.0)
                qty_prev = to_float(oldest.get("openInterest"), 0.0)
                if qty_prev > 0.0:
                    chg_pct = round(((qty_now - qty_prev) / qty_prev) * 100.0, 2)
                    oi_ts_kst = datetime.fromtimestamp(latest_ts_ms / 1000.0, tz=KST).strftime("%H:%M") if stale_sec >= 180.0 else ""
                    return chg_pct, oi_ts_kst
    except Exception:
        pass

    return None, ""


def fetch_orderflow_snapshot(symbol, ls_info=None):
    """
    [C-1] 선물/현물 테이커 매수 비중 · 15m 코인수량 OI 증감률 · 개미 계정 롱 비중 스냅샷 수집.
    - 3분 TTL 메모리 캐시(최대 500건 정리) + 현물 6시간 네거티브 캐시 + 451 프록시 직행 플래그
    - 어떤 네트워크/API 장애에서도 예외를 외부로 전파하지 않고 중립(data_ok=False) 안전 반환
    """
    neutral = {
        "symbol": str(symbol or "").upper().strip(),
        "data_ok": False,
        "fut_taker_buy_pct": None,
        "spot_taker_buy_pct": None,
        "oi_15m_qty_chg_pct": None,
        "oi_ts_kst": "",
        "account_long_pct": None,
        "chg_15m_pct": 0.0,
        "is_30m_lower_high": False,
        "is_30m_higher_low": False,
    }
    try:
        sym = neutral["symbol"]
        if not sym or not sym.endswith("USDT"):
            return neutral

        now_sec = time.time()
        now_ms = int(now_sec * 1000)
        ttl_sec = float(getattr(cfg, "ORDERFLOW_CACHE_TTL_SEC", 180))

        with _OF_LOCK:
            cached = _OF_SNAPSHOT_CACHE.get(sym)
            if cached and (now_sec - to_float(cached.get("ts"), 0.0)) < ttl_sec:
                snap_c = dict(cached["data"])
                if snap_c.get("account_long_pct") is None and isinstance(ls_info, dict):
                    r_ls = to_float(ls_info.get("retail_ls"), 0.0)
                    if r_ls > 0.0:
                        snap_c["account_long_pct"] = round((r_ls / (1.0 + r_ls)) * 100.0, 1)
                        snap_c["data_ok"] = True
                return snap_c

        base = sym[:-4]
        base_clean = api._MULTIPLIER_PREFIX_RE.sub("", base)
        bn_fut_cands = [sym]
        if base_clean and f"{base_clean}USDT" != sym:
            bn_fut_cands.append(f"{base_clean}USDT")
        spot_sym = f"{base_clean}USDT" if base_clean else sym

        # 1) 선물 시장가 매수 비중 & 단기 가격 구조
        fut_taker_buy_pct = None
        chg_15m_pct = 0.0
        is_30m_lower_high = False
        is_30m_higher_low = False
        resolved_bn_sym = None
        fut_kline_ok = False

        for bn_sym in bn_fut_cands:
            try:
                rows = api._fetch_binance_fapi_json(
                    f"/fapi/v1/klines?symbol={bn_sym}&interval=15m&limit=4",
                    timeout=2.8,
                )
                if isinstance(rows, list) and len(rows) >= 2:
                    t_pct, c15, lh, hl = _calc_kline_taker_and_structure(rows, now_ms)
                    fut_taker_buy_pct = t_pct
                    chg_15m_pct = c15
                    is_30m_lower_high = lh
                    is_30m_higher_low = hl
                    resolved_bn_sym = bn_sym
                    fut_kline_ok = True
                    break
            except Exception:
                continue

        if not fut_kline_ok:
            try:
                df_15 = api.fetch_klines(sym, "15", limit=4)
                chg_15m_pct, is_30m_lower_high, is_30m_higher_low = _calc_df_price_structure(df_15, now_ms)
            except Exception:
                pass
            fut_taker_buy_pct = _fetch_bybit_recent_trade_buy_pct(sym, now_ms)

        # 2) 현물 시장가 매수 비중
        spot_taker_buy_pct = None
        try:
            spot_rows = _fetch_binance_spot_klines(spot_sym, now_sec)
            if isinstance(spot_rows, list) and len(spot_rows) >= 2:
                spot_taker_buy_pct, _, _, _ = _calc_kline_taker_and_structure(spot_rows, now_ms)
        except Exception:
            spot_taker_buy_pct = None

        # 3) 정밀 15분 코인 수량 OI 증감률 & 지연 시각
        oi_cands = [resolved_bn_sym] if resolved_bn_sym else bn_fut_cands
        oi_15m_qty_chg_pct, oi_ts_kst = _fetch_oi_15m_qty_change(sym, oi_cands, now_ms)

        # 4) 전체 계정 롱 비중
        account_long_pct = None
        try:
            r_ls = to_float((ls_info or {}).get("retail_ls"), 0.0) if isinstance(ls_info, dict) else 0.0
            if r_ls <= 0.0:
                fetched_ls = api.fetch_smart_money_ls_ratio(sym)
                if isinstance(fetched_ls, dict):
                    r_ls = to_float(fetched_ls.get("retail_ls"), 0.0)
            if r_ls > 0.0:
                account_long_pct = round((r_ls / (1.0 + r_ls)) * 100.0, 1)
        except Exception:
            account_long_pct = None

        data_ok = bool(
            (fut_taker_buy_pct is not None)
            or (spot_taker_buy_pct is not None)
            or (oi_15m_qty_chg_pct is not None)
            or (account_long_pct is not None)
        )
        snap = {
            "symbol": sym,
            "data_ok": data_ok,
            "fut_taker_buy_pct": fut_taker_buy_pct,
            "spot_taker_buy_pct": spot_taker_buy_pct,
            "oi_15m_qty_chg_pct": oi_15m_qty_chg_pct,
            "oi_ts_kst": oi_ts_kst,
            "account_long_pct": account_long_pct,
            "chg_15m_pct": chg_15m_pct,
            "is_30m_lower_high": bool(is_30m_lower_high),
            "is_30m_higher_low": bool(is_30m_higher_low),
        }
        with _OF_LOCK:
            _OF_SNAPSHOT_CACHE[sym] = {"ts": now_sec, "data": dict(snap)}
            api._prune_mem_cache(_OF_SNAPSHOT_CACHE, max_size=_MAX_CACHE_ENTRIES)
        return snap
    except Exception:
        return neutral


def evaluate_orderflow_shield(
    symbol,
    of_snap=None,
    funding_8h_pct=0.0,
    macro_regime="BTC_NEUTRAL_MACRO",
    ls_info=None,
):
    """
    [C-2] Long-Only 오더플로우 방패 판정:
    1) STRONG_SHORT_ATTACK  -> veto=True,  alert_short_attack=True,  score_adj=-6
    2) CROWDED_LONG_TRAP    -> veto=True,  alert_short_attack=False, score_adj=-5
    3) SPOT_DISTRIBUTION    -> veto=(BEAR), alert_short_attack=False, score_adj=-5
    4) LONG_FLUSH_SHAKEOUT  -> veto=False, alert_short_attack=False, score_adj=0
    5) SPOT_LED_BULL        -> veto=False, alert_short_attack=False, score_adj=+3
    6) NEUTRAL              -> veto=False, alert_short_attack=False, score_adj=0
    """
    try:
        snap = of_snap if isinstance(of_snap, dict) else fetch_orderflow_snapshot(symbol, ls_info=ls_info)
    except Exception:
        snap = {}

    fut_buy = snap.get("fut_taker_buy_pct")
    spot_buy = snap.get("spot_taker_buy_pct")
    oi_chg = snap.get("oi_15m_qty_chg_pct")
    acc_long = snap.get("account_long_pct")
    if "data_ok" in snap:
        data_ok = bool(snap.get("data_ok"))
    else:
        data_ok = bool(
            (fut_buy is not None)
            or (spot_buy is not None)
            or (oi_chg is not None)
            or (acc_long is not None)
        )
    oi_ts_kst = str(snap.get("oi_ts_kst") or "")
    chg_15m = to_float(snap.get("chg_15m_pct"), 0.0)
    is_lh = bool(snap.get("is_30m_lower_high", False))
    f8h = to_float(funding_8h_pct, 0.0)
    reg_u = str(macro_regime or "BTC_NEUTRAL_MACRO").upper()

    base_res = {
        "data_ok": data_ok,
        "state": "NEUTRAL",
        "veto_long_entry": False,
        "alert_short_attack": False,
        "score_adj": 0,
        "fut_taker_buy_pct": fut_buy,
        "spot_taker_buy_pct": spot_buy,
        "oi_15m_qty_chg_pct": oi_chg,
        "account_long_pct": acc_long,
        "oi_ts_kst": oi_ts_kst,
        "summary_badge": "⚪중립",
        "reason": "",
    }
    if not data_ok:
        return base_res

    short_oi_min = float(getattr(cfg, "ORDERFLOW_SHORT_OI_MIN_PCT", 0.8))
    fut_sell_max = float(getattr(cfg, "ORDERFLOW_FUT_SELL_MAX_BUY_PCT", 43.0))
    spot_sell_max = float(getattr(cfg, "ORDERFLOW_SPOT_SELL_MAX_BUY_PCT", 44.0))
    crowded_long_min = float(getattr(cfg, "ORDERFLOW_CROWDED_LONG_PCT", 70.0))
    spot_bull_min = float(getattr(cfg, "ORDERFLOW_SPOT_BULL_MIN_PCT", 60.0))

    # 1) STRONG_SHORT_ATTACK
    if (
        chg_15m <= -0.5
        and is_lh
        and (oi_chg is not None and to_float(oi_chg) >= short_oi_min)
        and (fut_buy is not None and to_float(fut_buy) <= fut_sell_max)
        and (spot_buy is None or to_float(spot_buy) <= spot_sell_max)
    ):
        base_res.update({
            "state": "STRONG_SHORT_ATTACK",
            "veto_long_entry": True,
            "alert_short_attack": True,
            "score_adj": -6,
            "summary_badge": "🔴강한 숏압력",
            "reason": f"세력 신규 숏 유입(15m OI수량 {to_float(oi_chg):+.1f}% · 매수 {to_float(fut_buy):.0f}%)",
        })
        return base_res

    # 2) CROWDED_LONG_TRAP
    if (
        (acc_long is not None and to_float(acc_long) >= crowded_long_min)
        and (fut_buy is not None and to_float(fut_buy) < 50.0)
        and (f8h >= 0.005 or chg_15m <= 0.0)
    ):
        base_res.update({
            "state": "CROWDED_LONG_TRAP",
            "veto_long_entry": True,
            "alert_short_attack": False,
            "score_adj": -5,
            "summary_badge": "🔴롱과밀 함정",
            "reason": f"개미 롱 과밀({to_float(acc_long):.1f}%) + 매수세 소진",
        })
        return base_res

    # 3) SPOT_DISTRIBUTION
    if (
        chg_15m >= 1.5
        and spot_buy is not None
        and fut_buy is not None
        and to_float(spot_buy) <= 42.0
        and (to_float(fut_buy) - to_float(spot_buy)) >= 13.0
    ):
        base_res.update({
            "state": "SPOT_DISTRIBUTION",
            "veto_long_entry": (reg_u == "BTC_BEAR_MACRO"),
            "alert_short_attack": False,
            "score_adj": -5,
            "summary_badge": "🟠현물 이탈",
            "reason": f"현물 매도 이탈(현물 {to_float(spot_buy):.0f}% vs 선물 {to_float(fut_buy):.0f}%)",
        })
        return base_res

    # 4) LONG_FLUSH_SHAKEOUT
    if (
        chg_15m <= -0.5
        and (oi_chg is not None and to_float(oi_chg) <= -1.0)
        and (spot_buy is None or to_float(spot_buy) >= 48.0)
    ):
        base_res.update({
            "state": "LONG_FLUSH_SHAKEOUT",
            "veto_long_entry": False,
            "alert_short_attack": False,
            "score_adj": 0,
            "summary_badge": "🟡포지션 정리",
            "reason": "",
        })
        return base_res

    # 5) SPOT_LED_BULL
    if (
        (fut_buy is not None and to_float(fut_buy) >= 55.0)
        and (spot_buy is not None and to_float(spot_buy) >= spot_bull_min)
        and (oi_chg is None or to_float(oi_chg) >= 0.5)
    ):
        base_res.update({
            "state": "SPOT_LED_BULL",
            "veto_long_entry": False,
            "alert_short_attack": False,
            "score_adj": 3,
            "summary_badge": "🟢현물주도",
            "reason": f"현물 주도 매수(현물 {to_float(spot_buy):.0f}% · 선물 {to_float(fut_buy):.0f}%)",
        })
        return base_res

    # 6) NEUTRAL
    return base_res
# === END OF FILE ===
