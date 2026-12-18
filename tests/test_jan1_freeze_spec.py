import copy
import os
import py_compile
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent

NEUTRAL_OF = {
    "data_ok": False,
    "state": "NEUTRAL",
    "veto_long_entry": False,
    "alert_short_attack": False,
    "score_adj": 0,
    "fut_taker_buy_pct": None,
    "spot_taker_buy_pct": None,
    "oi_15m_qty_chg_pct": None,
    "account_long_pct": None,
    "oi_ts_kst": "",
    "summary_badge": "⚪중립",
    "reason": "",
}


def _make_resp(status_code=200, payload=None):
    r = mock.MagicMock()
    r.status_code = status_code
    r.json.return_value = payload if payload is not None else {}
    r.text = str(payload)
    return r


def _make_simple_df(n, base=1.0, step=0.0005, interval_ms=900_000, start_ms=1_798_000_000_000):
    o = [base + i * step for i in range(n)]
    h = [x * 1.003 for x in o]
    l = [x * 0.997 for x in o]
    c = [x * 1.001 for x in o]
    v = [1000.0] * n
    return pd.DataFrame({
        "timestamp": [start_ms + i * interval_ms for i in range(n)],
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": v,
    })


def _make_track_g_df15():
    n_g = 100
    g_o, g_h, g_l, g_c, g_v = [], [], [], [], []
    for idx in range(n_g - 3):
        base_px = 1.000 + (0.0015 if idx % 2 == 0 else -0.0015)
        prev_px = 1.000 + (-0.0015 if idx % 2 == 0 else 0.0015)
        g_o.append(prev_px)
        g_c.append(base_px)
        g_h.append(max(prev_px, base_px) + 0.0015)
        g_l.append(min(prev_px, base_px) - 0.0015)
        g_v.append(1000.0)
    g_o += [1.0015, 0.9985, 1.0010]
    g_c += [0.9985, 1.0010, 1.0060]
    g_h += [1.0020, 1.0020, 1.0070]
    g_l += [0.9975, 0.9980, 1.0005]
    g_v += [800.0, 1100.0, 3000.0]
    return pd.DataFrame({
        "timestamp": [1_798_000_000_000 + i * 900_000 for i in range(n_g)],
        "open": g_o,
        "high": g_h,
        "low": g_l,
        "close": g_c,
        "volume": g_v,
    })


def _make_track_b_df15():
    n_ov = 100
    g_o, g_h, g_l, g_c, g_v = [], [], [], [], []
    for idx in range(n_ov):
        if idx < n_ov - 14:
            g_o.append(1.000); g_h.append(1.005); g_l.append(0.990); g_c.append(1.000); g_v.append(1000.0)
        elif idx < n_ov - 6:
            g_o.append(1.000); g_h.append(1.004); g_l.append(0.992); g_c.append(1.000); g_v.append(1000.0)
        elif idx < n_ov - 2:
            g_o.append(1.000); g_h.append(1.002); g_l.append(0.998); g_c.append(1.000); g_v.append(1000.0)
        elif idx == n_ov - 2:
            g_o.append(1.000); g_h.append(1.007); g_l.append(0.999); g_c.append(1.006); g_v.append(1500.0)
        else:
            g_o.append(1.005); g_h.append(1.017); g_l.append(1.004); g_c.append(1.016); g_v.append(3000.0)
    return pd.DataFrame({
        "timestamp": [1_798_000_000_000 + i * 900_000 for i in range(n_ov)],
        "open": g_o,
        "high": g_h,
        "low": g_l,
        "close": g_c,
        "volume": g_v,
    })


class TestJan1FreezeMasterSpec(unittest.TestCase):
    """[PART G] 2027-01-01 동결 릴리스 필수 단위·통합 검증 테스트 27종"""

    def setUp(self):
        import orderflow_shield
        orderflow_shield.clear_orderflow_caches()

    # =========================================================================
    # 1. [F-1] Bybit fundingInterval=60(분) -> 1.0h 정규화 + Track G 수술 + 하락장 89점 할인 제거
    # =========================================================================
    def test_01_funding_interval_normalization_and_track_g_surgery(self):
        import api
        import analyzer

        # 1a) Bybit instruments-info fundingInterval=60(분) -> 1.0h 정규화 & 8H 환산
        inst_items = [
            {"symbol": f"ALTX{i}USDT", "quoteCoin": "USDT", "status": "Trading", "contractType": "LinearPerpetual", "fundingInterval": 480}
            for i in range(90)
        ] + [
            {"symbol": "ONEHRUSDT", "quoteCoin": "USDT", "status": "Trading", "contractType": "LinearPerpetual", "fundingInterval": 60},
        ]
        ticker_items = [
            {
                "symbol": "ONEHRUSDT", "lastPrice": "1.006", "prevPrice24h": "0.97",
                "turnover24h": "15000000", "openInterestValue": "4000000",
                "price24hPcnt": "0.037", "fundingRate": "-0.00012", "indexPrice": "1.008",
                "bid1Price": "1.0059", "ask1Price": "1.0061", "nextFundingTime": "0",
            }
        ]
        with (
            mock.patch.dict(api._VALID_BYBIT_SYMBOLS_CACHE, {"ts": 0, "symbols": set(), "bases": set()}),
            mock.patch.dict(api._FUNDING_INTERVAL_H_MAP, {}, clear=True),
            mock.patch.object(api, "_is_bybit_direct_blocked", return_value=False),
            mock.patch.object(api, "_save_valid_syms_backup"),
            mock.patch.object(
                api,
                "_http_get",
                side_effect=[
                    _make_resp(200, {"retCode": 0, "result": {"list": inst_items, "nextPageCursor": ""}}),
                    _make_resp(200, {"retCode": 0, "result": {"list": ticker_items}}),
                ],
            ),
        ):
            cands, _, _ = api.get_scanner_candidates()
            self.assertEqual(api._FUNDING_INTERVAL_H_MAP.get("ONEHRUSDT"), 1.0)
            self.assertEqual(len(cands), 1)
            self.assertEqual(cands[0]["funding_interval_h"], 1.0)
            self.assertAlmostEqual(cands[0]["funding_8h_pct"], -0.096, places=4)

        # 1b) Track G: -0.012%/1h(8H -0.096%) 통과, -0.004%/1h 차단, RSI6 74 차단, 하락장 90점(<91컷) 차단
        df15_g = _make_track_g_df15()
        df1h_g = _make_simple_df(80, base=0.95, step=0.0006, interval_ms=3_600_000)
        df1h_g.loc[df1h_g.index[-1], "close"] = 1.006
        df1d_g = _make_simple_df(60, base=0.80, step=0.004, interval_ms=86_400_000)
        df1w_g = _make_simple_df(30, base=0.70, step=0.01, interval_ms=7 * 86_400_000)
        ov_mock = {"score_adj": 0, "market_cap_m": 20.0, "oi_mc_pct": 12.0, "turn_mc_pct": 50.0, "ls_source": "OKX", "top_ls": 1.4, "retail_ls": 0.85, "ls_divergence": 1.65, "reasons": []}

        def _run_g(funding_pct, iv_h, rsi_override=None, bear_score_target_90=False):
            coin = {
                "symbol": "ONEHRUSDT", "price": 1.006, "change_24h": 4.0,
                "turnover_m": 10.0, "oi_m": 2.6, "funding_pct": funding_pct,
                "funding_interval_h": iv_h,
                "funding_8h_pct": round(funding_pct * (8.0 / iv_h), 4),
                "index_price": 1.009, "basis_pct": -0.30, "spread_pct": 0.05,
            }
            reg = {
                "gate_mode": "COUNTER_TREND_ONLY", "macro_regime": "BTC_BEAR_MACRO",
                "btc_15m_pct": -0.9, "btc_1h_pct": -1.6, "btc_4h_pct": -1.5,
                "policy": {"short_cut": 91, "short_fg_cut": 89, "long_cut": 92},
            }
            mtf_adj = -11 if bear_score_target_90 else 0
            patches = [
                mock.patch.object(analyzer, "fetch_klines", side_effect=lambda s, interval="15", limit=120: df15_g.copy() if interval == "15" else df1h_g.copy()),
                mock.patch.object(analyzer, "_fetch_1d_and_1w", return_value=(df1d_g.copy(), df1w_g.copy())),
                mock.patch.object(analyzer, "_evaluate_supply_overlay", return_value=ov_mock),
                mock.patch.object(analyzer, "_evaluate_weekly_daily_pro_filter", return_value={"allow": True, "score_adj": mtf_adj, "reasons": [], "htf_tag": "1D강세"}),
                mock.patch.object(analyzer, "fetch_smart_money_ls_ratio", return_value=None),
                mock.patch.object(analyzer.postmortem, "get_setup_penalty", return_value=0),
                mock.patch.object(analyzer.wave_engine, "evaluate_wave_bonus", return_value=(0, "")),
                mock.patch.object(analyzer.orderflow_shield, "evaluate_orderflow_shield", return_value=dict(NEUTRAL_OF)),
            ]
            if rsi_override is not None:
                patches.append(mock.patch.object(analyzer, "_calc_rsi", return_value=pd.Series([50.0] * 98 + [60.0, rsi_override])))
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7]:
                if len(patches) == 9:
                    with patches[8]:
                        return analyzer.analyze_symbol(coin, market_regime=reg, scan_long_term=False, min_score_short=91)
                return analyzer.analyze_symbol(coin, market_regime=reg, scan_long_term=False, min_score_short=91)

        r_pass = _run_g(-0.012, 1.0)
        self.assertIsNotNone(r_pass)
        self.assertEqual(r_pass["track_type"], "TRACK_G")
        self.assertAlmostEqual(r_pass["funding_8h_pct"], -0.096, places=4)
        self.assertTrue(any("8H 환산" in x for x in r_pass["reasons"]))

        # -0.004%/1h 미세 노이즈 차단 & -0.005%/1h 원시 하한 차단
        self.assertIsNone(_run_g(-0.004, 1.0))
        self.assertIsNone(_run_g(-0.005, 1.0))

        # RSI6 74 과열 추격 차단
        self.assertIsNone(_run_g(-0.012, 1.0, rsi_override=74.0))

        # 하락장 90점(91점 컷 미달 — 89점 예외 할인 제거 검증)
        # 기본 raw_sc = 83(tech) + 11(supply) + 5(alpha) + 2(bear_elastic) = 101 -> mtf_adj=-11 => 90점 < 91컷!
        self.assertIsNone(_run_g(-0.012, 1.0, bear_score_target_90=True))

    # =========================================================================
    # 2. [F-1] CoinGecko/Bitget 폴백 시 _FUNDING_INTERVAL_H_MAP 캐시된 주기 우선 참조
    # =========================================================================
    def test_02_coingecko_bitget_fallback_uses_cached_funding_interval(self):
        import api

        valid_set = {"FASTFUSDT"}
        with (
            mock.patch.object(api, "get_valid_bybit_linear_symbols", return_value=(valid_set, {"FASTF"})),
            mock.patch.dict(api._FUNDING_INTERVAL_H_MAP, {"FASTFUSDT": 2.0}, clear=True),
            mock.patch.object(api, "_is_bybit_direct_blocked", return_value=True),
            mock.patch.object(api, "_fetch_bybit_json_via_proxy", return_value=None),
            mock.patch.object(api, "_fetch_24h_change_and_funding_backup_map", return_value=({}, {})),
            mock.patch.object(
                api,
                "_http_get",
                return_value=_make_resp(200, {
                    "tickers": [{
                        "symbol": "FASTFUSDT", "contract_type": "perpetual", "last": 2.5,
                        "converted_volume": {"usd": 8_000_000}, "open_interest_usd": 2_000_000,
                        "h24_percentage_change": 5.5, "funding_rate": -0.01,
                    }]
                }),
            ),
        ):
            cg_cands, _, _ = api.get_scanner_candidates()
        self.assertEqual(len(cg_cands), 1)
        self.assertEqual(cg_cands[0]["funding_interval_h"], 2.0)
        self.assertAlmostEqual(cg_cands[0]["funding_8h_pct"], -0.04, places=4)

        with (
            mock.patch.object(api, "get_valid_bybit_linear_symbols", return_value=(valid_set, {"FASTF"})),
            mock.patch.dict(api._FUNDING_INTERVAL_H_MAP, {"FASTFUSDT": 2.0}, clear=True),
            mock.patch.object(api, "_is_bybit_direct_blocked", return_value=True),
            mock.patch.object(api, "_fetch_bybit_json_via_proxy", return_value=None),
            mock.patch.object(api, "_fetch_24h_change_and_funding_backup_map", return_value=({}, {})),
            mock.patch.object(
                api,
                "_http_get",
                side_effect=[
                    _make_resp(429, {}),
                    _make_resp(200, {
                        "data": [{
                            "symbol": "FASTFUSDT", "lastPr": "2.5", "usdtVolume": "8000000",
                            "holdingAmount": "800000", "change24h": "0.055", "fundingRate": "-0.0001",
                            "indexPrice": "2.5", "bidPr": "2.499", "askPr": "2.501",
                        }]
                    }),
                ],
            ),
        ):
            bg_cands, _, _ = api.get_scanner_candidates()
        self.assertEqual(len(bg_cands), 1)
        self.assertEqual(bg_cands[0]["funding_interval_h"], 2.0)
        self.assertAlmostEqual(bg_cands[0]["funding_8h_pct"], -0.04, places=4)

    # =========================================================================
    # 3. [F-2] _evaluate_oi_quadrant 코인수량 정규화 (허위 Q1 차단)
    # =========================================================================
    def test_03_oi_quadrant_coin_qty_normalization_blocks_fake_q1(self):
        import analyzer

        # 가격 +3% & USD OI +3% => 코인수량 변화 0% => 허위 Q1(+2점) 미부여!
        res_fake = analyzer._evaluate_oi_quadrant(1.03, 10.3, {"price": 1.00, "oi_m": 10.0})
        self.assertEqual(res_fake["quadrant"], "NEUTRAL")
        self.assertEqual(res_fake["bonus"], 0)
        self.assertAlmostEqual(res_fake["doi_qty_pct"], 0.0, places=2)

        # 진짜 코인수량 +6.8% 증가 => 정상 Q1(+4점)
        res_real = analyzer._evaluate_oi_quadrant(1.03, 11.0, {"price": 1.00, "oi_m": 10.0})
        self.assertEqual(res_real["quadrant"], "Q1")
        self.assertEqual(res_real["bonus"], 4)
        self.assertGreater(res_real["doi_qty_pct"], 5.0)

    # =========================================================================
    # 4. [F-2] scanner.py _get_oi_ref_and_update_snapshot 초저가 코인($0.00012345) 정밀도
    # =========================================================================
    def test_04_scanner_oi_snapshot_high_precision_micro_price(self):
        import analyzer
        import scanner

        oi_snap = {}
        t0 = 1_798_000_000
        cand = [{"symbol": "MICROUSDT", "price": 0.00012345, "oi_m": 1.23456}]
        scanner._get_oi_ref_and_update_snapshot(oi_snap, cand, t0)
        self.assertEqual(oi_snap["MICROUSDT"][0][1], 0.00012345)
        self.assertAlmostEqual(oi_snap["MICROUSDT"][0][2], 1.2346, places=4)

        ref_map = scanner._get_oi_ref_and_update_snapshot(oi_snap, cand, t0 + 1800)
        q = analyzer._evaluate_oi_quadrant(0.00012345, 1.23456, ref_map["MICROUSDT"])
        self.assertAlmostEqual(q["doi_qty_pct"], 0.0, places=1)
        self.assertEqual(q["quadrant"], "NEUTRAL")

    # =========================================================================
    # 5. [F-2] orderflow_shield sumOpenInterest 코인수량 기반 STRONG_SHORT_ATTACK + 30분 지연 가드
    # =========================================================================
    def test_05_orderflow_coin_qty_oi_short_attack_and_30m_stale_guard(self):
        import orderflow_shield
        import api

        now_sec = 1_798_100_000.0
        now_ms = int(now_sec * 1000)
        # 15m 봉 (4분 경과 >= 3분): 가격 -1.5%, Lower High, 선물 매수 38%
        klines_15m = [
            [now_ms - 3 * 900_000, "1.03", "1.04", "1.02", "1.03", "100", 0, "10000", 10, "50", "5000", "0"],
            [now_ms - 2 * 900_000, "1.03", "1.035", "1.01", "1.02", "100", 0, "10000", 10, "45", "4500", "0"],
            [now_ms - 900_000, "1.02", "1.025", "1.00", "1.015", "100", 0, "10000", 10, "42", "4200", "0"],
            [now_ms - 240_000, "1.015", "1.016", "0.995", "0.9998", "100", 0, "10000", 10, "38", "3800", "0"],
        ]
        # 가격 -1.5%인데 코인수량(sumOpenInterest) +1.2% 증가 (USD OI sumOpenInterestValue는 -0.32% 감소!)
        oi_fresh = [
            {"timestamp": now_ms - 900_000, "sumOpenInterest": "100000", "sumOpenInterestValue": "100000"},
            {"timestamp": now_ms - 600_000, "sumOpenInterest": "100400", "sumOpenInterestValue": "99900"},
            {"timestamp": now_ms - 300_000, "sumOpenInterest": "100800", "sumOpenInterestValue": "99800"},
            {"timestamp": now_ms - 60_000, "sumOpenInterest": "101200", "sumOpenInterestValue": "99680"},
        ]
        spot_klines = [
            [now_ms - 2 * 900_000, "1.02", "1.03", "1.01", "1.02", "100", 0, "10000", 10, "45", "4500", "0"],
            [now_ms - 900_000, "1.02", "1.02", "1.00", "1.01", "100", 0, "10000", 10, "40", "4000", "0"],
            [now_ms - 240_000, "1.01", "1.01", "0.99", "0.995", "100", 0, "10000", 10, "39", "3900", "0"],
        ]
        with (
            mock.patch.object(orderflow_shield.time, "time", return_value=now_sec),
            mock.patch.object(api, "_fetch_binance_fapi_json", side_effect=lambda q, timeout=2.8: klines_15m if "klines" in q else oi_fresh),
            mock.patch.object(orderflow_shield, "_fetch_binance_spot_klines", return_value=spot_klines),
            mock.patch.object(api, "fetch_smart_money_ls_ratio", return_value={"retail_ls": 1.2}),
        ):
            snap = orderflow_shield.fetch_orderflow_snapshot("SHORTATKUSDT")
            res = orderflow_shield.evaluate_orderflow_shield("SHORTATKUSDT", of_snap=snap)
        self.assertAlmostEqual(snap["oi_15m_qty_chg_pct"], 1.2, places=2)
        self.assertEqual(res["state"], "STRONG_SHORT_ATTACK")
        self.assertTrue(res["veto_long_entry"])
        self.assertTrue(res["alert_short_attack"])
        self.assertEqual(res["score_adj"], -6)

        # 30분 초과 지연 OI (35분 전) -> None 무효화
        orderflow_shield.clear_orderflow_caches()
        oi_stale = [
            {"timestamp": now_ms - 3000_000, "sumOpenInterest": "100000", "sumOpenInterestValue": "100000"},
            {"timestamp": now_ms - 2100_000, "sumOpenInterest": "105000", "sumOpenInterestValue": "105000"},
        ]
        with (
            mock.patch.object(orderflow_shield.time, "time", return_value=now_sec),
            mock.patch.object(api, "_fetch_binance_fapi_json", side_effect=lambda q, timeout=2.8: klines_15m if "klines" in q else oi_stale),
            mock.patch.object(orderflow_shield, "_fetch_binance_spot_klines", return_value=spot_klines),
            mock.patch.object(api, "fetch_smart_money_ls_ratio", return_value={"retail_ls": 1.2}),
        ):
            snap_stale = orderflow_shield.fetch_orderflow_snapshot("STALEOIUSDT")
        self.assertIsNone(snap_stale["oi_15m_qty_chg_pct"])

    # =========================================================================
    # 6. [F-2] Bybit /v5/market/open-interest 역순 응답 오름차순 정렬 부호 정합성
    # =========================================================================
    def test_06_bybit_oi_descending_response_sorted_ascending(self):
        import orderflow_shield
        import api

        now_ms = 1_798_100_000_000
        # Bybit는 최신이 list[0](내림차순) -> 정렬 후 1000 -> 1030 (+3.0%) 이어야 함!
        bybit_desc = {
            "retCode": 0,
            "result": {
                "list": [
                    {"timestamp": str(now_ms - 60_000), "openInterest": "1030"},
                    {"timestamp": str(now_ms - 360_000), "openInterest": "1020"},
                    {"timestamp": str(now_ms - 660_000), "openInterest": "1010"},
                    {"timestamp": str(now_ms - 960_000), "openInterest": "1000"},
                ]
            },
        }
        with (
            mock.patch.object(api, "_fetch_binance_fapi_json", return_value=None),
            mock.patch.object(orderflow_shield, "_fetch_bybit_json_direct_or_proxy", return_value=bybit_desc),
        ):
            oi_pct, _ = orderflow_shield._fetch_oi_15m_qty_change("BYBITONLYUSDT", ["BYBITONLYUSDT"], now_ms)
        self.assertAlmostEqual(oi_pct, 3.0, places=2)

    # =========================================================================
    # 7. [F-3] Bybit stTag="1" 유의종목 제외 + 50봉 평탄봉 12% 좀비 차트 차단
    # =========================================================================
    def test_07_bybit_st_tag_exclusion_and_flat_zombie_chart_block(self):
        import api
        import analyzer

        inst_items = [
            {"symbol": f"NORM{i}USDT", "quoteCoin": "USDT", "status": "Trading", "contractType": "LinearPerpetual", "stTag": "0", "isPreListing": False}
            for i in range(85)
        ] + [
            {"symbol": "GOODUSDT", "quoteCoin": "USDT", "status": "Trading", "contractType": "LinearPerpetual"},
            {"symbol": "STWARN1USDT", "quoteCoin": "USDT", "status": "Trading", "contractType": "LinearPerpetual", "stTag": "1"},
            {"symbol": "STWARN2USDT", "quoteCoin": "USDT", "status": "Trading", "contractType": "LinearPerpetual", "stTag": True},
            {"symbol": "PRELISTUSDT", "quoteCoin": "USDT", "status": "Trading", "contractType": "LinearPerpetual", "isPreListing": True},
            {"symbol": "CLOSEDUSDT", "quoteCoin": "USDT", "status": "Closed", "contractType": "LinearPerpetual"},
        ]
        with (
            mock.patch.dict(api._VALID_BYBIT_SYMBOLS_CACHE, {"ts": 0, "symbols": set(), "bases": set()}),
            mock.patch.object(api, "_is_bybit_direct_blocked", return_value=False),
            mock.patch.object(api, "_save_valid_syms_backup"),
            mock.patch.object(api, "_http_get", return_value=_make_resp(200, {"retCode": 0, "result": {"list": inst_items, "nextPageCursor": ""}})),
        ):
            valid_syms, _ = api.get_valid_bybit_linear_symbols()
        self.assertIn("GOODUSDT", valid_syms)
        self.assertNotIn("STWARN1USDT", valid_syms)
        self.assertNotIn("STWARN2USDT", valid_syms)
        self.assertNotIn("PRELISTUSDT", valid_syms)
        self.assertNotIn("CLOSEDUSDT", valid_syms)

        # 50봉 중 6봉 평탄(high == low) => 12% > 10% => 차단!
        df_zombie = _make_simple_df(60, base=1.0, step=0.001)
        for idx in range(50, 56):
            df_zombie.loc[idx, "high"] = df_zombie.loc[idx, "close"]
            df_zombie.loc[idx, "low"] = df_zombie.loc[idx, "close"]
        df_1h = _make_simple_df(40, base=0.95, step=0.001, interval_ms=3_600_000)
        with mock.patch.object(analyzer, "fetch_klines", side_effect=lambda s, interval="15", limit=120: df_zombie.copy() if interval == "15" else df_1h.copy()):
            res_z = analyzer.analyze_symbol(
                {"symbol": "ZOMBIEUSDT", "price": 1.06, "change_24h": 5.0, "turnover_m": 10.0, "oi_m": 2.0, "funding_pct": 0.0},
                market_regime={"gate_mode": "OPEN", "macro_regime": "BTC_BULL_MACRO"},
                scan_long_term=False,
            )
        self.assertIsNone(res_z)

    # =========================================================================
    # 8. [F-4] 입구 Veto 3종 + SPOT_LED_BULL(+3, +5캡) + -5 과열캡이 독립 방패 비침범 검증
    # =========================================================================
    def test_08_orderflow_entry_veto_3types_spot_bull_and_separate_caps(self):
        import analyzer
        import orderflow_shield

        # 단위 판정 3종 + SPOT_LED_BULL
        r_sa = orderflow_shield.evaluate_orderflow_shield(
            "XUSDT", of_snap={"data_ok": True, "chg_15m_pct": -1.2, "is_30m_lower_high": True, "oi_15m_qty_chg_pct": 1.5, "fut_taker_buy_pct": 38.0, "spot_taker_buy_pct": 40.0}
        )
        self.assertEqual(r_sa["state"], "STRONG_SHORT_ATTACK")
        self.assertTrue(r_sa["veto_long_entry"])

        r_cl = orderflow_shield.evaluate_orderflow_shield(
            "XUSDT", of_snap={"data_ok": True, "chg_15m_pct": -0.1, "account_long_pct": 74.0, "fut_taker_buy_pct": 46.0}, funding_8h_pct=0.01
        )
        self.assertEqual(r_cl["state"], "CROWDED_LONG_TRAP")
        self.assertTrue(r_cl["veto_long_entry"])

        r_sd_bear = orderflow_shield.evaluate_orderflow_shield(
            "XUSDT", of_snap={"data_ok": True, "chg_15m_pct": 2.1, "fut_taker_buy_pct": 58.0, "spot_taker_buy_pct": 39.0}, macro_regime="BTC_BEAR_MACRO"
        )
        self.assertEqual(r_sd_bear["state"], "SPOT_DISTRIBUTION")
        self.assertTrue(r_sd_bear["veto_long_entry"])
        self.assertEqual(r_sd_bear["score_adj"], -5)

        r_sd_bull = orderflow_shield.evaluate_orderflow_shield(
            "XUSDT", of_snap={"data_ok": True, "chg_15m_pct": 2.1, "fut_taker_buy_pct": 58.0, "spot_taker_buy_pct": 39.0}, macro_regime="BTC_BULL_MACRO"
        )
        self.assertEqual(r_sd_bull["state"], "SPOT_DISTRIBUTION")
        self.assertFalse(r_sd_bull["veto_long_entry"])
        self.assertEqual(r_sd_bull["score_adj"], -5)

        r_sb = orderflow_shield.evaluate_orderflow_shield(
            "XUSDT", of_snap={"data_ok": True, "chg_15m_pct": 1.0, "fut_taker_buy_pct": 61.0, "spot_taker_buy_pct": 72.0, "oi_15m_qty_chg_pct": 1.2}
        )
        self.assertEqual(r_sb["state"], "SPOT_LED_BULL")
        self.assertEqual(r_sb["score_adj"], 3)

        # 통합 analyze_symbol 점수 캡 검증
        df15_b = _make_track_b_df15()
        df1h_b = _make_simple_df(80, base=0.95, step=0.0006, interval_ms=3_600_000)
        df1d_b = df1h_b.iloc[:40].copy()

        def _run_b(of_mock, chg24=15.0, rsi_v=60.0, pm_pen=0, ov_adj=0, mtf_adj=0, oi_prev=None):
            coin = {
                "symbol": "CAPTESTUSDT", "price": 1.016, "change_24h": chg24,
                "turnover_m": 10.0, "oi_m": 2.6, "funding_pct": -0.010,
                "index_price": 1.019, "basis_pct": -0.30, "spread_pct": 0.05, "funding_interval_h": 8,
            }
            ov_m = {"score_adj": ov_adj, "market_cap_m": 25.0, "oi_mc_pct": 12.0, "turn_mc_pct": 50.0, "ls_source": "OKX", "top_ls": 1.4, "retail_ls": 0.85, "ls_divergence": 1.65, "reasons": []}
            with (
                mock.patch.object(analyzer, "fetch_klines", side_effect=lambda s, interval="15", limit=120: df15_b.copy() if interval == "15" else df1h_b.copy()),
                mock.patch.object(analyzer, "_fetch_1d_and_1w", return_value=(df1d_b.copy(), df1d_b.copy())),
                mock.patch.object(analyzer, "_evaluate_supply_overlay", return_value=ov_m),
                mock.patch.object(analyzer, "_evaluate_weekly_daily_pro_filter", return_value={"allow": True, "score_adj": mtf_adj, "reasons": [], "htf_tag": "1D"}),
                mock.patch.object(analyzer, "_calc_1h_air_pocket_ok", return_value=True),
                mock.patch.object(analyzer, "_calc_rsi", return_value=pd.Series([52.0] * 98 + [58.0, rsi_v])),
                mock.patch.object(analyzer.wave_engine, "evaluate_wave_bonus", return_value=(0, "")),
                mock.patch.object(analyzer, "fetch_smart_money_ls_ratio", return_value=None),
                mock.patch.object(analyzer.postmortem, "get_setup_penalty", return_value=pm_pen),
                mock.patch.object(analyzer.orderflow_shield, "evaluate_orderflow_shield", return_value=of_mock),
            ):
                return analyzer.analyze_symbol(
                    coin, oi_snapshot_prev=oi_prev,
                    market_regime={"gate_mode": "OPEN", "macro_regime": "BTC_BULL_MACRO", "btc_1h_pct": 0.5, "btc_4h_pct": 1.0},
                    scan_long_term=False, min_score_short=50,
                )

        # Veto 차단
        self.assertIsNone(_run_b(r_sa))
        self.assertIsNone(_run_b(r_cl))

        # 양수 알파 +5 캡: oi_q(+4) + btc(+1) + basis(+2) + SPOT_LED_BULL(+3) -> raw +10이지만 cap +5!
        r_no_of = _run_b(NEUTRAL_OF, oi_prev={"price": 1.00, "oi_m": 2.0})
        r_with_sb = _run_b(r_sb, oi_prev={"price": 1.00, "oi_m": 2.0})
        self.assertEqual(r_no_of["score"], r_with_sb["score"])  # 이미 +5 캡 포화

        # 중복 과열(-4) + SPOT_DISTRIBUTION(-5) => 합산 하한 -5 캡 (not -9!), 독립 방패(pm=-10, ov=-6, mtf=-4 => -20) 비침범!
        r_base = _run_b(NEUTRAL_OF, chg24=15.0, rsi_v=60.0)
        r_ovh_sd = _run_b(r_sd_bull, chg24=25.0, rsi_v=72.0)
        self.assertEqual(r_base["score"] - r_ovh_sd["score"], 5)

        r_indep = _run_b(r_sd_bull, chg24=25.0, rsi_v=72.0, pm_pen=10, ov_adj=-6, mtf_adj=-4)
        self.assertEqual(r_ovh_sd["score"] - r_indep["score"], 20)

    # =========================================================================
    # 9. [F-4] 배수 티커 1000PEPEUSDT -> PEPEUSDT + 3분 미만 진행봉 가드 + 451 프록시 직행 + Bybit recent-trade 폴백
    # =========================================================================
    def test_09_multiplier_ticker_3min_live_guard_451_proxy_and_bybit_recent_trade(self):
        import api
        import orderflow_shield

        now_sec = 1_798_200_000.0
        now_ms = int(now_sec * 1000)

        # 3분 미만(60초 경과) 진행봉: [-2].high(1.05) > [-3].high(1.03) 상승추세인데 [-1]만 일시적으로 1.045 -> 가짜 Lower High 차단!
        live_rows = [
            [now_ms - 2 * 900_000 - 60_000, "1.00", "1.03", "0.99", "1.02", "100", 0, "10000", 10, "50", "5000", "0"],
            [now_ms - 900_000 - 60_000, "1.02", "1.05", "1.01", "1.04", "100", 0, "10000", 10, "60", "6000", "0"],
            [now_ms - 60_000, "1.04", "1.045", "1.035", "1.041", "10", 0, "2000", 2, "10", "1200", "0"],
        ]
        spot_seen_urls = []

        def _fake_http_get(url, **kwargs):
            spot_seen_urls.append(url)
            return _make_resp(451, {})

        with (
            mock.patch.object(orderflow_shield.time, "time", return_value=now_sec),
            mock.patch.object(api, "_fetch_binance_fapi_json", side_effect=lambda q, timeout=2.8: live_rows if "klines" in q else None),
            mock.patch.object(api, "_http_get", side_effect=_fake_http_get),
            mock.patch.object(api, "_fetch_json_via_proxy", return_value=live_rows) as m_proxy,
            mock.patch.object(orderflow_shield, "_fetch_bybit_json_direct_or_proxy", return_value=None),
            mock.patch.object(api, "fetch_smart_money_ls_ratio", return_value={}),
        ):
            snap1 = orderflow_shield.fetch_orderflow_snapshot("1000PEPEUSDT")
            self.assertTrue(any("symbol=PEPEUSDT" in u for u in spot_seen_urls))
            self.assertFalse(snap1["is_30m_lower_high"])
            self.assertAlmostEqual(snap1["fut_taker_buy_pct"], round((6000 + 1200) / (10000 + 2000) * 100.0, 1), places=1)
            self.assertTrue(orderflow_shield._is_spot_direct_blocked())
            self.assertGreaterEqual(m_proxy.call_count, 1)

            # 2회차 호출: 451 플래그로 직통 _http_get 완전 생략, 즉시 프록시 직행
            calls_before = len(spot_seen_urls)
            orderflow_shield.fetch_orderflow_snapshot("1000BONKUSDT")
            self.assertEqual(len(spot_seen_urls), calls_before)

        # Bybit 단독 상장 recent-trade 2순위 폴백: 표본/금액 미달 -> None, 충분 -> 정확한 Buy 비중
        orderflow_shield.clear_orderflow_caches()
        small_trades = {
            "retCode": 0,
            "result": {"list": [{"time": str(now_ms - 10_000), "price": "1.0", "size": "10", "side": "Buy"} for _ in range(25)]},
        }
        good_trades_list = (
            [{"time": str(now_ms - 60_000), "price": "10.0", "size": "30", "side": "Buy"} for _ in range(30)]     # $9,000 Buy
            + [{"time": str(now_ms - 60_000), "price": "10.0", "size": "30", "side": "Sell"} for _ in range(10)]  # $3,000 Sell
            + [{"time": str(now_ms - 1_500_000), "price": "10.0", "size": "9999", "side": "Sell"}]                # >15m 제외!
        )
        with mock.patch.object(orderflow_shield, "_fetch_bybit_json_direct_or_proxy", return_value=small_trades):
            self.assertIsNone(orderflow_shield._fetch_bybit_recent_trade_buy_pct("ONLYBYBITUSDT", now_ms))
        with mock.patch.object(orderflow_shield, "_fetch_bybit_json_direct_or_proxy", return_value={"retCode": 0, "result": {"list": good_trades_list}}):
            self.assertAlmostEqual(orderflow_shield._fetch_bybit_recent_trade_buy_pct("ONLYBYBITUSDT", now_ms), 75.0, places=1)

    # =========================================================================
    # 10. [F-5] postmortem 승리 누락 수정 (TP1~TP2 구간 수익 마감 시 pm_win_payload 생성)
    # =========================================================================
    def test_10_postmortem_win_payload_on_tp1_to_tp2_trailing_profit(self):
        import position_tracker

        t0 = 1_798_000_000
        t0_ms = t0 * 1000
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 16.0, "tp3_min_pct": 25.0}
        item = {
            "symbol": "PMWINUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.94, "stop_price": 0.94,
            "sl_pct": 6, "tps": [1.08, 1.16, 1.25], "tp_pcts": [8.0, 16.0, 25.0],
        }
        df_1m = pd.DataFrame({
            "timestamp": [t0_ms + 60_000, t0_ms + 120_000, t0_ms + 180_000],
            "open": [1.01, 1.09, 1.14],
            "high": [1.09, 1.15, 1.14],
            "low": [1.00, 1.08, 1.02],
            "close": [1.085, 1.14, 1.03],
            "volume": [100.0, 150.0, 120.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m),
        ):
            out = position_tracker.evaluate_single_tracked_1m("PMWINUSDT", item, t0 + 300, tp_params)
        self.assertEqual(item.get("close_type"), "TRAILING_100_PROFIT")
        self.assertFalse(bool(item.get("tp2_hit")))
        self.assertAlmostEqual(item.get("realized_weighted_pct"), 3.50, places=2)  # 1.15*0.9=1.035 => +3.50% (비용차감 0)
        self.assertIsNotNone(out["pm_win_payload"])
        self.assertEqual(out["pm_win_payload"]["symbol"], "PMWINUSDT")

    # =========================================================================
    # 11. [E-1] Track B · B_HTF 정상 포착 + 저유동성(1.3M) & 4H 마이너스 차단
    # =========================================================================
    def test_11_track_b_htf_capture_and_liquidity_4h_guards(self):
        import analyzer

        # 100봉 15m: 직전 95봉 고점 1.06, 최근 4H 상승 +4.2%, 현재 종가 1.038(-2.1% 압착), Higher Low, OBV 강세
        n = 100
        o, h, l, c, v = [], [], [], [], []
        for i in range(n):
            if i < 60:
                px = 0.94 + i * 0.001
                o.append(px); h.append(px + 0.004); l.append(px - 0.004); c.append(px + 0.001); v.append(900.0)
            elif i == 60:
                # 24H 고점 1.06
                o.append(1.00); h.append(1.060); l.append(0.995); c.append(1.020); v.append(1500.0)
            elif i < 84:
                px = 0.995 + (i - 61) * 0.0001
                o.append(px); h.append(px + 0.005); l.append(px - 0.003); c.append(px); v.append(800.0)
            elif i < 92:
                # 직전 4H 상승 구간 (+4.2% 확보)
                px = 0.996 + (i - 84) * 0.004
                o.append(px); h.append(px + 0.005); l.append(px - 0.002); c.append(px + 0.003); v.append(1200.0)
            elif i < 96:
                # 직전 4봉 눌림·횡보 압착 (low >= 1.010, 음봉 섞어 RSI 과열 해소)
                if i % 2 == 0:
                    o.append(1.032); h.append(1.035); l.append(1.012); c.append(1.016); v.append(850.0)
                else:
                    o.append(1.016); h.append(1.034); l.append(1.014); c.append(1.030); v.append(1050.0)
            elif i < 99:
                # 최근 4봉 Higher Low >= 1.020 (소폭 등락으로 RSI6 ~ 55 유지)
                if i == 96:
                    o.append(1.030); h.append(1.033); l.append(1.021); c.append(1.024); v.append(850.0)
                elif i == 97:
                    o.append(1.024); h.append(1.032); l.append(1.022); c.append(1.030); v.append(1000.0)
                else:
                    o.append(1.030); h.append(1.031); l.append(1.023); c.append(1.026); v.append(850.0)
            else:
                # 현재봉: 1.038 (1.06 * 0.9792 => -2.08% 압착!), 건전 양봉 + 거래량 2.6x
                o.append(1.026); h.append(1.040); l.append(1.025); c.append(1.038); v.append(2800.0)
        df15_htf = pd.DataFrame({"timestamp": [1_798_000_000_000 + i * 900_000 for i in range(n)], "open": o, "high": h, "low": l, "close": c, "volume": v})
        df1h_htf = _make_simple_df(80, base=0.88, step=0.0018, interval_ms=3_600_000)
        df1h_htf.loc[df1h_htf.index[-1], "close"] = 1.038
        df1d_htf = _make_simple_df(40, base=0.80, step=0.005, interval_ms=86_400_000)
        ov_m = {"score_adj": 2, "market_cap_m": 25.0, "oi_mc_pct": 10.0, "turn_mc_pct": 40.0, "ls_source": "OKX", "top_ls": 1.4, "retail_ls": 0.9, "ls_divergence": 1.55, "reasons": []}

        def _call_htf(turnover_m=3.5, oi_m=0.9, df15_use=None):
            d15 = df15_use if df15_use is not None else df15_htf
            coin = {
                "symbol": "BHTFUSDT", "price": float(d15["close"].iloc[-1]), "change_24h": 12.5,
                "turnover_m": turnover_m, "oi_m": oi_m, "funding_pct": 0.005, "funding_interval_h": 8.0,
                "index_price": float(d15["close"].iloc[-1]), "basis_pct": 0.02, "spread_pct": 0.04,
            }
            with (
                mock.patch.object(analyzer, "fetch_klines", side_effect=lambda s, interval="15", limit=120: d15.copy() if interval == "15" else df1h_htf.copy()),
                mock.patch.object(analyzer, "_fetch_1d_and_1w", return_value=(df1d_htf.copy(), df1d_htf.copy())),
                mock.patch.object(analyzer, "_evaluate_supply_overlay", return_value=ov_m),
                mock.patch.object(analyzer, "_evaluate_weekly_daily_pro_filter", return_value={"allow": True, "score_adj": 2, "reasons": [], "htf_tag": "1D강세"}),
                mock.patch.object(analyzer, "fetch_smart_money_ls_ratio", return_value=None),
                mock.patch.object(analyzer.postmortem, "get_setup_penalty", return_value=0),
                mock.patch.object(analyzer.wave_engine, "evaluate_wave_bonus", return_value=(0, "")),
                mock.patch.object(analyzer.orderflow_shield, "evaluate_orderflow_shield", return_value=dict(NEUTRAL_OF)),
            ):
                return analyzer.analyze_symbol(
                    coin,
                    market_regime={"gate_mode": "OPEN", "macro_regime": "BTC_BULL_MACRO", "btc_1h_pct": 0.3, "btc_4h_pct": 0.5},
                    scan_long_term=False, min_score_short=85,
                )

        res_ok = _call_htf(turnover_m=3.5, oi_m=0.9)
        self.assertIsNotNone(res_ok)
        self.assertEqual(res_ok["track_type"], "TRACK_B")
        self.assertEqual(res_ok["sub_strategy"], "B_HTF")

        # 저유동성 1.3M 차단
        self.assertIsNone(_call_htf(turnover_m=1.3, oi_m=0.4))

        # 4H 마이너스 하락주 차단
        df15_neg4h = df15_htf.copy()
        df15_neg4h.loc[df15_neg4h.index[-17], "close"] = 1.070  # coin_4h_pct < 0
        self.assertIsNone(_call_htf(turnover_m=3.5, oi_m=0.9, df15_use=df15_neg4h))

    # =========================================================================
    # 12. [E-2 · 8차 검수] Track C · C_ATR 정상 포착 + 하락파 오탐 차단 + 하락장 RS<3 차단
    # =========================================================================
    def test_12_track_c_atr_chronological_wave1_and_bear_rs_guard(self):
        import analyzer

        # 60봉 15m: [0..40] 안정(1.00, ATR ~0.01) -> [41..47] 상승 1파(1.00 -> 1.055, ~+4.2 ATR) -> [48..58] 45% 눌림 20EMA 터치 -> [59] 반등 양봉
        n = 60
        o, h, l, c, v = [], [], [], [], []
        for i in range(n):
            if i < 40:
                o.append(1.000); h.append(1.005); l.append(0.995); c.append(1.000); v.append(1000.0)
            elif i < 48:
                step = (i - 39) * 0.0068
                p0 = 1.000 + max(0.0, (i - 40) * 0.0068)
                p1 = 1.000 + step
                o.append(p0); h.append(p1 + 0.002); l.append(p0 - 0.001); c.append(p1); v.append(2200.0)
            elif i < 59:
                # 1.0564 -> 1.031 부근으로 ~45% 건강한 저거래량 조정
                p_prev = c[-1]
                p_next = max(1.030, p_prev - 0.0023)
                o.append(p_prev); h.append(p_prev + 0.001); l.append(p_next - 0.001); c.append(p_next); v.append(800.0)
            else:
                # 반등 확정 양봉: prev_h 돌파 + 20EMA 위 + 건전 양봉
                o.append(1.031); h.append(1.041); l.append(1.030); c.append(1.040); v.append(2400.0)
        df15_c = pd.DataFrame({"timestamp": [1_798_000_000_000 + i * 900_000 for i in range(n)], "open": o, "high": h, "low": l, "close": c, "volume": v})
        df1h_c = _make_simple_df(80, base=0.92, step=0.0015, interval_ms=3_600_000)
        df1h_c.loc[df1h_c.index[-1], "close"] = 1.040
        df1d_c = _make_simple_df(40, base=0.80, step=0.005, interval_ms=86_400_000)
        ov_m = {"score_adj": 3, "market_cap_m": 25.0, "oi_mc_pct": 12.0, "turn_mc_pct": 40.0, "ls_source": "OKX", "top_ls": 1.4, "retail_ls": 0.9, "ls_divergence": 1.55, "reasons": []}

        def _call_c(df15_in, macro_regime="BTC_BULL_MACRO", btc_4h=0.5):
            coin = {
                "symbol": "CATRUSDT", "price": float(df15_in["close"].iloc[-1]), "change_24h": 6.5,
                "turnover_m": 12.0, "oi_m": 2.5, "funding_pct": 0.002, "funding_interval_h": 8.0,
                "index_price": float(df15_in["close"].iloc[-1]), "basis_pct": 0.02, "spread_pct": 0.04,
            }
            with (
                mock.patch.object(analyzer, "fetch_klines", side_effect=lambda s, interval="15", limit=120: df15_in.copy() if interval == "15" else df1h_c.copy()),
                mock.patch.object(analyzer, "_fetch_1d_and_1w", return_value=(df1d_c.copy(), df1d_c.copy())),
                mock.patch.object(analyzer, "_evaluate_supply_overlay", return_value=ov_m),
                mock.patch.object(analyzer, "_evaluate_weekly_daily_pro_filter", return_value={"allow": True, "score_adj": 2, "reasons": [], "htf_tag": "1D"}),
                mock.patch.object(analyzer, "_calc_rsi", return_value=pd.Series([48.0] * (len(df15_in) - 2) + [45.0, 56.0])),
                mock.patch.object(analyzer, "fetch_smart_money_ls_ratio", return_value=None),
                mock.patch.object(analyzer.postmortem, "get_setup_penalty", return_value=0),
                mock.patch.object(analyzer.wave_engine, "evaluate_wave_bonus", return_value=(0, "")),
                mock.patch.object(analyzer.orderflow_shield, "evaluate_orderflow_shield", return_value=dict(NEUTRAL_OF)),
            ):
                return analyzer.analyze_symbol(
                    coin,
                    market_regime={"gate_mode": "OPEN", "macro_regime": macro_regime, "btc_1h_pct": 0.2, "btc_4h_pct": btc_4h},
                    scan_long_term=False, min_score_short=85,
                )

        res_c = _call_c(df15_c, macro_regime="BTC_BULL_MACRO", btc_4h=0.5)
        self.assertIsNotNone(res_c)
        self.assertEqual(res_c["track_type"], "TRACK_C")
        self.assertEqual(res_c["sub_strategy"], "C_ATR")

        # 하락파(고점이 먼저, 저점이 나중) 오탐 완벽 차단!
        o_dn, h_dn, l_dn, c_dn, v_dn = [], [], [], [], []
        for i in range(n):
            if i < 32:
                px = 1.25 - i * 0.002  # peak_abs 이전이 계속 더 높음!
                o_dn.append(px); h_dn.append(px + 0.003); l_dn.append(px - 0.003); c_dn.append(px - 0.001); v_dn.append(1000.0)
            elif i < 59:
                px = max(1.03, 1.18 - (i - 32) * 0.006)
                o_dn.append(px); h_dn.append(px + 0.002); l_dn.append(px - 0.002); c_dn.append(px - 0.001); v_dn.append(800.0)
            else:
                o_dn.append(1.031); h_dn.append(1.041); l_dn.append(1.030); c_dn.append(1.040); v_dn.append(2200.0)
        df15_dn = pd.DataFrame({"timestamp": df15_c["timestamp"], "open": o_dn, "high": h_dn, "low": l_dn, "close": c_dn, "volume": v_dn})
        self.assertIsNone(_call_c(df15_dn, macro_regime="BTC_BULL_MACRO"))

        # 하락장 rs_vs_btc < 3.0 차단 (coin_4h_pct ~ +2.0%, btc_4h=+1.0% => rs=+1.0% < 3.0%)
        self.assertIsNone(_call_c(df15_c, macro_regime="BTC_BEAR_MACRO", btc_4h=1.0))

    # =========================================================================
    # 13. [E-3 · 8차 검수] 최장 진성 박스 다중 창(60/48/36/24봉) + 1회성 V자 반등 미가산
    # =========================================================================
    def test_13_true_box_multi_window_and_v_bounce_rejection(self):
        import analyzer

        # 100봉: 55봉 전(idx=45) 대형 급등 스파이크(1.40) -> 최근 24봉(75..98) 진성 박스(1.00~1.04, 3터치+3왕복) -> 돌파봉(99) 거래량 2.5x
        n = 100
        o, h, l, c, v = [], [], [], [], []
        for i in range(n):
            if i < 75:
                px = 1.40 if i == 45 else 1.02
                o.append(px); h.append(px + 0.01); l.append(px - 0.01); c.append(px); v.append(1000.0)
            elif i < 99:
                # 24봉 진성 박스: 상단 1.04 / 하단 1.00 주기적 왕복 (4봉 주기)
                phase = (i - 75) % 4
                if phase == 0:
                    o.append(1.005); h.append(1.015); l.append(1.000); c.append(1.004)
                elif phase == 1:
                    o.append(1.005); h.append(1.040); l.append(1.005); c.append(1.036)
                elif phase == 2:
                    o.append(1.035); h.append(1.035); l.append(1.005); c.append(1.008)
                else:
                    o.append(1.008); h.append(1.039); l.append(1.008); c.append(1.035)
                v.append(1000.0)
            else:
                o.append(1.035); h.append(1.060); l.append(1.034); c.append(1.058); v.append(2500.0)
        df_box = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v})
        bbw = pd.Series([6.0] * 75 + [2.0] * 25)
        ok_box, note_box = analyzer._check_true_box_breakout(df_box, atr14_15m=0.015, bb_width_pct=bbw)
        self.assertTrue(ok_box)
        self.assertIn("48봉", note_box)

        # 28봉 전(idx=71)까지 급등 후 최근 24봉 진성 박스 -> 60/48/36봉 스킵하고 24봉 정확히 탐색!
        df_box_24 = df_box.copy()
        df_box_24.loc[71, "high"] = 1.35
        df_box_24.loc[71, "close"] = 1.30
        ok_box_24, note_box_24 = analyzer._check_true_box_breakout(df_box_24, atr14_15m=0.015, bb_width_pct=bbw)
        self.assertTrue(ok_box_24)
        self.assertIn("24봉", note_box_24)

        # 1회성 V자 반등 (상단 터치 1회, 왕복 1회) -> 미가산!
        v_c = [1.04 - i * 0.003 for i in range(12)] + [1.004 + i * 0.003 for i in range(12)] + [1.055]
        df_v = pd.DataFrame({
            "open": v_c, "high": [x + 0.002 for x in v_c], "low": [x - 0.002 for x in v_c],
            "close": v_c, "volume": [1000.0] * 24 + [2500.0],
        })
        ok_v, _ = analyzer._check_true_box_breakout(df_v, atr14_15m=0.015, bb_width_pct=pd.Series([2.0] * 25))
        self.assertFalse(ok_v)

    # =========================================================================
    # 14. [E-4 · 8차 검수] 0-API 스텔스 매집 (직전 2시간 iloc[-9:-1] 횡보 + OI +3.5%) + 통합 +5 캡
    # =========================================================================
    def test_14_stealth_accum_pre_window_and_5pt_alpha_cap(self):
        import analyzer

        # 돌파봉(iloc[-1])이 +3.2% 급등했어도 직전 2시간(iloc[-9:-1]) 횡보 + Q1 OI +3.5% => 스텔스 매집 인정!
        n = 20
        o = [1.000] * (n - 1) + [1.002]
        h = [1.004] * (n - 1) + [1.036]
        l = [0.996] * (n - 1) + [1.001]
        c = [1.001] * (n - 1) + [1.034]
        v = [1000.0] * (n - 1) + [3000.0]
        df_st = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v})
        vr = pd.Series([1.0] * (n - 1) + [3.0])
        oi_q = {"quadrant": "Q1", "doi_qty_pct": 3.5, "bonus": 2}
        ok_st, note_st = analyzer._check_stealth_accum(df_st, atr14_15m=0.01, oi_q=oi_q, vol_ratios=vr)
        self.assertTrue(ok_st)
        self.assertIn("스텔스", note_st)

        # 통합 알파 +5점 캡 초과 불가 검증 (oi_q +4 + true_box +3 + stealth +3 + SPOT_LED_BULL +3 => max +5)
        df15_b = _make_track_b_df15()
        df1h_b = _make_simple_df(80, base=0.95, step=0.0006, interval_ms=3_600_000)
        df1d_b = df1h_b.iloc[:40].copy()
        ov_m = {"score_adj": 0, "market_cap_m": 25.0, "oi_mc_pct": 12.0, "turn_mc_pct": 50.0, "ls_source": "OKX", "top_ls": 1.4, "retail_ls": 0.85, "ls_divergence": 1.65, "reasons": []}
        sb_of = {"data_ok": True, "state": "SPOT_LED_BULL", "veto_long_entry": False, "alert_short_attack": False, "score_adj": 3, "summary_badge": "🟢현물주도", "reason": "현물주도"}
        coin = {"symbol": "STEALTHUSDT", "price": 1.016, "change_24h": 12.0, "turnover_m": 10.0, "oi_m": 2.6, "funding_pct": -0.010, "index_price": 1.019, "basis_pct": -0.30, "spread_pct": 0.05, "funding_interval_h": 8}
        with (
            mock.patch.object(analyzer, "fetch_klines", side_effect=lambda s, interval="15", limit=120: df15_b.copy() if interval == "15" else df1h_b.copy()),
            mock.patch.object(analyzer, "_fetch_1d_and_1w", return_value=(df1d_b.copy(), df1d_b.copy())),
            mock.patch.object(analyzer, "_evaluate_supply_overlay", return_value=ov_m),
            mock.patch.object(analyzer, "_evaluate_weekly_daily_pro_filter", return_value={"allow": True, "score_adj": 0, "reasons": [], "htf_tag": "1D"}),
            mock.patch.object(analyzer, "_calc_1h_air_pocket_ok", return_value=True),
            mock.patch.object(analyzer, "_calc_rsi", return_value=pd.Series([52.0] * 98 + [58.0, 62.0])),
            mock.patch.object(analyzer, "_check_true_box_breakout", return_value=(True, "진성 박스")),
            mock.patch.object(analyzer, "_check_stealth_accum", return_value=(True, "스텔스 매집")),
            mock.patch.object(analyzer.wave_engine, "evaluate_wave_bonus", return_value=(0, "")),
            mock.patch.object(analyzer, "fetch_smart_money_ls_ratio", return_value=None),
            mock.patch.object(analyzer.postmortem, "get_setup_penalty", return_value=0),
            mock.patch.object(analyzer.orderflow_shield, "evaluate_orderflow_shield", return_value=sb_of),
        ):
            r_all_alpha = analyzer.analyze_symbol(
                coin, oi_snapshot_prev={"price": 1.00, "oi_m": 2.0},
                market_regime={"gate_mode": "OPEN", "macro_regime": "BTC_BULL_MACRO", "btc_1h_pct": 0.5, "btc_4h_pct": 1.0},
                scan_long_term=False, min_score_short=80,
            )
        # capped_tech(82) + supply(11) + min(5, 4+1+2+3+3+3) = 98 (캡 5점 초과 불가!)
        self.assertEqual(r_all_alpha["score"], 98)

    # =========================================================================
    # 15. [C · 단기 10% 트레일링 대시세] $INIT +46.7% -> -10% 반락 => +31.88% 전량 마감 (부분익절 0%)
    # =========================================================================
    def test_15_short_10pct_trailing_init_big_rally(self):
        import position_tracker

        t0 = 1_798_000_000
        t0_ms = t0 * 1000
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 15.0, "tp3_min_pct": 22.0}
        item = {
            "symbol": "INITUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.94, "stop_price": 0.94,
            "sl_pct": 6, "tps": [1.08, 1.15, 1.22], "tp_pcts": [8.0, 15.0, 22.0],
        }
        df_1m = pd.DataFrame({
            "timestamp": [t0_ms + 60_000, t0_ms + 120_000, t0_ms + 180_000],
            "open": [1.02, 1.10, 1.45],
            "high": [1.10, 1.467, 1.45],
            "low": [1.01, 1.10, 1.31],
            "close": [1.09, 1.45, 1.315],
            "volume": [100.0, 400.0, 300.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m),
        ):
            out = position_tracker.evaluate_single_tracked_1m("INITUSDT", item, t0 + 300, tp_params)
        self.assertEqual(item["close_type"], "TRAILING_100_PROFIT")
        self.assertAlmostEqual(item["exit_price"], 1.467 * 0.90, places=4)
        self.assertAlmostEqual(item["realized_weighted_pct"], 32.03, places=2)
        self.assertTrue(any("100% 전량" in m for m in out["messages"]))

    # =========================================================================
    # 16. [C · 장기 15% 트레일링 대시세] $CKB TP1(+20% -> +2.0% 즉시잠금) -> +128% -> +93.65% 전량 마감
    # =========================================================================
    def test_16_long_15pct_trailing_ckb_big_rally(self):
        import position_tracker

        t0 = 1_798_000_000
        t0_ms = t0 * 1000
        tp_params = {"tp1_min_pct": 20.0, "tp2_min_pct": 45.0, "tp3_min_pct": 90.0}
        item = {
            "symbol": "CKBUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.80, "stop_price": 0.80,
            "sl_pct": 20, "tps": [1.20, 1.45, 1.90], "tp_pcts": [20.0, 45.0, 90.0],
        }
        # Step 1: TP1(+20%) 도달 순간 방어선 +2.0% (1.20 * 0.85 = 1.02) 즉시 잠금
        df_1h_1 = pd.DataFrame({
            "timestamp": [t0_ms], "open": [1.00], "high": [1.20], "low": [0.99], "close": [1.18], "volume": [200.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df_1h_1),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=pd.DataFrame()),
        ):
            position_tracker.evaluate_single_tracked_1m("CKBUSDT", item, t0 + 3700, tp_params)
        self.assertTrue(item["trailing_armed"])
        self.assertAlmostEqual(item["stop_price"], 1.02, places=4)

        # Step 2: +128%(2.28) -> -15% 반락(1.938 체결) => +93.80% (비용차감 0)
        df_1h_2 = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000, t0_ms + 7_200_000],
            "open": [1.00, 1.18, 2.25],
            "high": [1.20, 2.28, 2.25],
            "low": [0.99, 1.18, 1.90],
            "close": [1.18, 2.25, 1.92],
            "volume": [200.0, 600.0, 500.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df_1h_2),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=pd.DataFrame()),
        ):
            out2 = position_tracker.evaluate_single_tracked_1m("CKBUSDT", item, t0 + 10_900, tp_params)
        self.assertEqual(item["close_type"], "TRAILING_100_PROFIT")
        self.assertAlmostEqual(item["exit_price"], 1.938, places=4)
        self.assertAlmostEqual(item["realized_weighted_pct"], 93.80, places=2)
        self.assertIsNotNone(out2["pm_win_payload"])

    # =========================================================================
    # 17. [C · 단기 TP1 직후 반락 손실 축소 & 장기 -23% 비상 SL]
    # =========================================================================
    def test_17_short_reduced_sl_and_long_23pct_emergency_sl(self):
        import position_tracker

        t0 = 1_798_000_000
        t0_ms = t0 * 1000
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 15.0, "tp3_min_pct": 22.0}

        # 17a) 단기 TP1(+8%) 후 10% 반락(0.972 체결 => -2.80%) -> sl_alerted=True, trailing_reduced_sl=True
        s_item = {
            "symbol": "REDSLUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.94, "stop_price": 0.94,
            "sl_pct": 6, "tps": [1.08, 1.15, 1.22],
        }
        df_1m_red = pd.DataFrame({
            "timestamp": [t0_ms + 60_000, t0_ms + 120_000],
            "open": [1.02, 1.07],
            "high": [1.08, 1.07],
            "low": [1.01, 0.96],
            "close": [1.07, 0.965],
            "volume": [100.0, 200.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_red),
        ):
            out_red = position_tracker.evaluate_single_tracked_1m("REDSLUSDT", s_item, t0 + 240, tp_params)
        self.assertTrue(s_item["sl_alerted"])
        self.assertTrue(s_item["trailing_reduced_sl"])
        self.assertEqual(s_item["close_type"], "TRAILING_100_REDUCED_SL")
        self.assertAlmostEqual(s_item["realized_weighted_pct"], -2.80, places=2)
        self.assertIsNotNone(out_red["sl_record"])
        self.assertIsNotNone(out_red["pm_sl_payload"])

        # 17b) 장기 TP1 미도달 중 -23.5% 급락 -> -23% 비상 하드스탑 작동
        l_item = {
            "symbol": "EM23USDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.80, "stop_price": 0.80,
            "sl_pct": 20, "tps": [1.20, 1.45, 1.90],
        }
        df_1h_em = pd.DataFrame({
            "timestamp": [t0_ms], "open": [1.00], "high": [1.02], "low": [0.765], "close": [0.77], "volume": [500.0],
        })
        df_1m_em = pd.DataFrame({
            "timestamp": [t0_ms + 600_000], "open": [0.79], "high": [0.79], "low": [0.765], "close": [0.765], "volume": [300.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df_1h_em),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_em),
        ):
            out_em = position_tracker.evaluate_single_tracked_1m("EM23USDT", l_item, t0 + 700, tp_params)
        self.assertTrue(l_item["sl_alerted"])
        self.assertEqual(l_item["close_type"], "EMERGENCY_SL")
        self.assertTrue(any("-23%" in m for m in out_em["messages"]))

    # =========================================================================
    # 18. [C · 8차 검수 핵심] 확정봉 워터마크 Zero-Lookahead 검증
    # =========================================================================
    def test_18_confirmed_bar_watermark_zero_lookahead(self):
        import position_tracker

        t_base = 1_798_000_200  # 10:00:00 (align to minute)
        t_base = (t_base // 60) * 60
        t_1000_ms = t_base * 1000
        t_1004_ms = (t_base + 240) * 1000
        t_1005_ms = (t_base + 300) * 1000
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 15.0, "tp3_min_pct": 22.0}

        # 10:04 확정봉까지 완료: 확정 고점 1.111111 -> 확정 방어선 1.00
        item = {
            "symbol": "ZLOOKUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t_base - 60, "entry_price": 1.0, "initial_stop_price": 0.94,
            "stop_price": 1.00, "sl_pct": 6, "tps": [1.08, 1.15, 1.25],
            "tp1_hit": True, "tp1_alerted": True, "trailing_armed": True,
            "trailing_armed_ts_ms": t_1000_ms, "last_closed_bar_ts_ms": t_1004_ms,
            "max_high_price": 1.111111, "trail_confirmed_high": 1.111111, "trail_confirmed_stop": 1.00,
        }

        # Scan 1 (10:05:15): 진행 중인 10:05 봉 L=1.07 -> H=1.20 -> C=1.18 (미체결!)
        df_scan1 = pd.DataFrame({
            "timestamp": [t_1004_ms, t_1005_ms],
            "open": [1.08, 1.08], "high": [1.111111, 1.20], "low": [1.07, 1.07], "close": [1.08, 1.18], "volume": [100.0, 200.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_scan1),
        ):
            position_tracker.evaluate_single_tracked_1m("ZLOOKUSDT", item, t_base + 315, tp_params)
        self.assertFalse(bool(item.get("closed_alerted")))
        self.assertAlmostEqual(item["stop_price"], 1.08, places=4)            # 표시용 라이브 반영
        self.assertAlmostEqual(item["trail_confirmed_stop"], 1.00, places=4)  # 확정봉 워터마크는 1.00 보존!
        self.assertEqual(item["last_closed_bar_ts_ms"], t_1004_ms)

        # Scan 2 (10:10:15): 10:05 봉 마감 -> 10:04 워터마크(1.00)로 시작해 L=1.07에서 오인 청산 금지!
        df_scan2 = pd.DataFrame({
            "timestamp": [t_1004_ms, t_1005_ms],
            "open": [1.08, 1.08], "high": [1.111111, 1.20], "low": [1.07, 1.07], "close": [1.08, 1.18], "volume": [100.0, 200.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_scan2),
        ):
            position_tracker.evaluate_single_tracked_1m("ZLOOKUSDT", item, t_base + 615, tp_params)
        self.assertFalse(bool(item.get("closed_alerted")))
        self.assertAlmostEqual(item["trail_confirmed_high"], 1.20, places=4)
        self.assertAlmostEqual(item["trail_confirmed_stop"], 1.08, places=4)
        self.assertEqual(item["last_closed_bar_ts_ms"], t_1005_ms)

    # =========================================================================
    # 19. [C · 비겹침 연결 & 양봉/음봉 OHLC 경로 검증]
    # =========================================================================
    def test_19_non_overlapping_bars_and_bull_bear_ohlc_paths(self):
        import position_tracker

        t_base = (1_798_000_200 // 900) * 900
        t_ms = t_base * 1000
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 15.0, "tp3_min_pct": 22.0}

        # 19a) 비겹침: post_confirm(15m)과 post_1m이 겹치는 구간은 중복 시뮬레이션 금지
        base_item_19 = {
            "symbol": "NOOVUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t_base - 60, "entry_price": 1.0, "initial_stop_price": 0.94,
            "stop_price": 1.00, "sl_pct": 6, "tps": [1.08, 1.15, 1.25],
            "tp1_hit": True, "tp1_alerted": True, "trailing_armed": True,
            "trailing_armed_ts_ms": t_ms, "last_closed_bar_ts_ms": t_ms,
            "max_high_price": 1.111111, "trail_confirmed_high": 1.111111, "trail_confirmed_stop": 1.00,
        }
        item_ov = copy.deepcopy(base_item_19)
        # 15m 봉이 t_ms+60s~t_ms+960s와 겹치며 가짜 저가 0.80 보유 (포함되면 청산되지만 비겹침 규칙으로 배제되어야 함!)
        df_15m_ov = pd.DataFrame({
            "timestamp": [t_ms + 60_000], "open": [1.05], "high": [1.10], "low": [0.80], "close": [1.06], "volume": [500.0],
        })
        df_1m_safe = pd.DataFrame({
            "timestamp": [t_ms + 60_000, t_ms + 120_000],
            "open": [1.05, 1.06], "high": [1.07, 1.08], "low": [1.04, 1.05], "close": [1.06, 1.07], "volume": [100.0, 100.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df_15m_ov),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_safe),
        ):
            position_tracker.evaluate_single_tracked_1m("NOOVUSDT", item_ov, t_base + 1200, tp_params)
        self.assertFalse(bool(item_ov.get("closed_alerted")))

        # 19b) 양봉 경로 (O=1.02, L=0.98, H=1.15, C=1.12, 기존 방어선 1.00) -> L 먼저 체크되어 1.00 체결!
        item_bull = copy.deepcopy(base_item_19)
        df_1m_bull = pd.DataFrame({
            "timestamp": [t_ms + 60_000], "open": [1.02], "high": [1.15], "low": [0.98], "close": [1.12], "volume": [200.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_bull),
        ):
            position_tracker.evaluate_single_tracked_1m("BULLPATHUSDT", item_bull, t_base + 240, tp_params)
        self.assertTrue(item_bull.get("closed_alerted"))
        self.assertAlmostEqual(item_bull.get("exit_price"), 1.00, places=4)

        # 19c) 음봉 경로 (O=1.10, H=1.20, L=1.06, C=1.07, 10% 콜백 -> 갱신 방어선 1.08) -> H 갱신 후 L<=1.08 체결!
        item_bear = copy.deepcopy(base_item_19)
        df_1m_bear = pd.DataFrame({
            "timestamp": [t_ms + 60_000], "open": [1.10], "high": [1.20], "low": [1.06], "close": [1.07], "volume": [200.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_bear),
        ):
            position_tracker.evaluate_single_tracked_1m("BEARPATHUSDT", item_bear, t_base + 240, tp_params)
        self.assertTrue(item_bear.get("closed_alerted"))
        self.assertAlmostEqual(item_bear.get("exit_price"), 1.08, places=4)

    # =========================================================================
    # 20. [C · 8차 검수] SL vs TP1 동일 1m 타임라인 선후 판정 & sim_bars 빈 상태 라이브 폴백
    # =========================================================================
    def test_20_sl_vs_tp1_same_1m_timeline_order_and_live_fallback(self):
        import position_tracker

        t_1000 = (1_798_000_200 // 900) * 900
        t_1000_ms = t_1000 * 1000
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 15.0, "tp3_min_pct": 22.0}

        # 20a) 같은 15m 봉(10:00~10:15) 내 10:01 SL(-6%) 이탈 후 10:12 TP1(+8%) 반등 => 손절 최우선 확정!
        item_ord = {
            "symbol": "ORDERUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t_1000, "entry_price": 1.0, "initial_stop_price": 0.94, "stop_price": 0.94,
            "sl_pct": 6, "tps": [1.08, 1.15, 1.25],
        }
        df_15m_same = pd.DataFrame({
            "timestamp": [t_1000_ms], "open": [1.00], "high": [1.09], "low": [0.93], "close": [1.08], "volume": [500.0],
        })
        df_1m_ord = pd.DataFrame({
            "timestamp": [t_1000_ms + 60_000, t_1000_ms + 720_000],  # 10:01 SL, 10:12 TP1
            "open": [0.96, 1.05], "high": [0.96, 1.09], "low": [0.93, 1.05], "close": [0.935, 1.08], "volume": [200.0, 200.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df_15m_same),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_ord),
        ):
            out_ord = position_tracker.evaluate_single_tracked_1m("ORDERUSDT", item_ord, t_1000 + 960, tp_params)
        self.assertTrue(item_ord["sl_alerted"])
        self.assertFalse(bool(item_ord.get("trailing_armed")))
        self.assertIsNotNone(out_ord["sl_record"])

        # 20b) sim_closed_bars 빈 상태에서 live_c <= live_stop 폴백 체결
        item_live = {
            "symbol": "LIVEFBUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t_1000 - 120, "entry_price": 1.0, "initial_stop_price": 0.94,
            "stop_price": 1.08, "sl_pct": 6, "tps": [1.08, 1.15, 1.25],
            "tp1_hit": True, "tp1_alerted": True, "trailing_armed": True,
            "trailing_armed_ts_ms": t_1000_ms, "last_closed_bar_ts_ms": t_1000_ms + 60_000,
            "max_high_price": 1.20, "trail_confirmed_high": 1.20, "trail_confirmed_stop": 1.08,
        }
        # 진행 중인 10:02 봉만 존재 (now = 10:02:20 -> sim_closed_bars == [])
        df_1m_live_only = pd.DataFrame({
            "timestamp": [t_1000_ms + 120_000], "open": [1.10], "high": [1.10], "low": [1.05], "close": [1.06], "volume": [100.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_live_only),
        ):
            position_tracker.evaluate_single_tracked_1m("LIVEFBUSDT", item_live, t_1000 + 140, tp_params)
        self.assertTrue(item_live["closed_alerted"])
        self.assertEqual(item_live["close_type"], "TRAILING_100_PROFIT")
        self.assertAlmostEqual(item_live["exit_price"], 1.06, places=4)

    # =========================================================================
    # 21. [C · sanitize 충돌 차단 & 레거시 무사고 마이그레이션]
    # =========================================================================
    def test_21_sanitize_collision_guard_and_legacy_safe_migration(self):
        import position_tracker
        import state_manager

        t0 = 1_798_000_000
        t0_ms = t0 * 1000
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 15.0, "tp3_min_pct": 22.0}

        # 21a) sanitize_flags_by_mfe로 tp1_hit=True 됐으나 tp1_alerted=False인 신규 포지션 -> TP1 최초 알림 정상 발송!
        san_item = {
            "symbol": "SANUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.94, "stop_price": 0.94,
            "sl_pct": 6, "tps": [1.08, 1.15, 1.25], "max_high_price": 1.09, "max_favorable_pct": 9.0,
        }
        state_manager.sanitize_flags_by_mfe(san_item)
        self.assertTrue(san_item["tp1_hit"])
        self.assertFalse(bool(san_item.get("tp1_alerted")))

        df_1m_san = pd.DataFrame({
            "timestamp": [t0_ms + 60_000], "open": [1.07], "high": [1.09], "low": [1.06], "close": [1.085], "volume": [100.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_san),
        ):
            out_san = position_tracker.evaluate_single_tracked_1m("SANUSDT", san_item, t0 + 180, tp_params)
        self.assertTrue(san_item["tp1_alerted"])
        self.assertTrue(san_item["trailing_armed"])
        self.assertTrue(any("100% 트레일링 가동" in m for m in out_san["messages"]))

        # 21b) 레거시 $INIT (tp1_alerted=True, 기존 stop_price +38%, trailing_armed_ts_ms 없음) -> 소급 청산 0건!
        leg_init = {
            "symbol": "INITUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0 - 7200, "entry_price": 1.0, "initial_stop_price": 0.94,
            "stop_price": 1.38, "sl_pct": 6, "tps": [1.08, 1.15, 1.25],
            "tp1_hit": True, "tp1_alerted": True, "tp2_hit": True, "tp2_alerted": True,
            "max_high_price": 1.467, "max_favorable_pct": 46.7,
        }
        # 배포 직전 과거 1m 꼬리가 1.25까지 내려왔더라도 just_migrated=True로 소급 청산 0건 & stop 1.38 유지!
        df_1m_wick = pd.DataFrame({
            "timestamp": [(t0 - 120) * 1000, (t0 - 60) * 1000],
            "open": [1.42, 1.40], "high": [1.43, 1.42], "low": [1.25, 1.39], "close": [1.40, 1.41], "volume": [200.0, 200.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_wick),
        ):
            position_tracker.evaluate_single_tracked_1m("INITUSDT", leg_init, t0, tp_params)
        self.assertFalse(bool(leg_init.get("closed_alerted")))
        self.assertEqual(leg_init["trailing_armed_ts_ms"], t0 * 1000)
        self.assertAlmostEqual(leg_init["stop_price"], 1.38, places=4)  # 기존 잠긴 방어선 절대 낮추지 않음!

    # =========================================================================
    # 22. [C · 출구 오더플로우 ALERT_ONLY 비간섭 + 4%/6% 수동 가이드]
    # =========================================================================
    def test_22_exit_orderflow_alert_only_non_interference_and_manual_guide(self):
        import position_tracker

        t0 = 1_798_000_000
        t0_ms = t0 * 1000
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 15.0, "tp3_min_pct": 22.0}
        short_atk = {
            "data_ok": True, "state": "STRONG_SHORT_ATTACK", "veto_long_entry": True,
            "alert_short_attack": True, "score_adj": -6,
            "summary_badge": "🔴강한 숏압력", "reason": "세력 신규 숏 유입(15m OI수량 +1.5% · 매수 38%)",
        }

        # 단기 +30%: 방어선(1.30 * 0.90 = 1.17) 유지 + 수동 콜백 4% 참고 경보 1회만!
        s_hi = {
            "symbol": "SHIUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0 - 3600, "entry_price": 1.0, "initial_stop_price": 0.94,
            "stop_price": 1.17, "sl_pct": 6, "tps": [1.08, 1.15, 1.25],
            "tp1_hit": True, "tp1_alerted": True, "trailing_armed": True,
            "trailing_armed_ts_ms": t0_ms - 1800_000, "last_closed_bar_ts_ms": t0_ms - 60_000,
            "max_high_price": 1.30, "trail_confirmed_high": 1.30, "trail_confirmed_stop": 1.17,
        }
        df_1m_s = pd.DataFrame({
            "timestamp": [t0_ms - 30_000], "open": [1.26], "high": [1.30], "low": [1.24], "close": [1.25], "volume": [100.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_s),
            mock.patch.object(position_tracker.orderflow_shield, "evaluate_orderflow_shield", return_value=short_atk),
        ):
            out_s1 = position_tracker.evaluate_single_tracked_1m("SHIUSDT", s_hi, t0, tp_params)
            out_s2 = position_tracker.evaluate_single_tracked_1m("SHIUSDT", s_hi, t0 + 10, tp_params)
        self.assertAlmostEqual(s_hi["stop_price"], 1.17, places=4)
        self.assertTrue(s_hi["of_warn_alerted"])
        self.assertTrue(any("수동 콜백 4%" in m for m in out_s1["messages"]))
        self.assertFalse(any("숏 공격 감지 참고" in m for m in out_s2["messages"]))

        # 장기 +60%: 방어선(1.60 * 0.85 = 1.36) 유지 + 수동 콜백 6% 참고 경보!
        l_hi = {
            "symbol": "LHIUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0 - 7200, "entry_price": 1.0, "initial_stop_price": 0.80,
            "stop_price": 1.36, "sl_pct": 20, "tps": [1.20, 1.45, 1.90],
            "tp1_hit": True, "tp1_alerted": True, "trailing_armed": True,
            "trailing_armed_ts_ms": t0_ms - 3600_000, "last_closed_bar_ts_ms": t0_ms - 60_000,
            "max_high_price": 1.60, "trail_confirmed_high": 1.60, "trail_confirmed_stop": 1.36,
        }
        df_1m_l = pd.DataFrame({
            "timestamp": [t0_ms - 30_000], "open": [1.55], "high": [1.60], "low": [1.50], "close": [1.52], "volume": [100.0],
        })
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_l),
            mock.patch.object(position_tracker.orderflow_shield, "evaluate_orderflow_shield", return_value=short_atk),
        ):
            out_l = position_tracker.evaluate_single_tracked_1m("LHIUSDT", l_hi, t0, tp_params)
        self.assertAlmostEqual(l_hi["stop_price"], 1.36, places=4)
        self.assertTrue(any("수동 콜백 6%" in m for m in out_l["messages"]))

    # =========================================================================
    # 23. [F · weekly_report tp2=False 승률 & 라벨 정합성]
    # =========================================================================
    def test_23_weekly_report_tp2_false_win_rate_and_labels(self):
        import weekly_report

        wk_now = 1_798_000_000
        ep_tp1_only = {
            "symbol": "T1WINUSDT", "created_at": wk_now - 3600, "track_type": "TRACK_B",
            "entry_price": 1.0, "max_high_price": 1.14, "max_favorable_pct": 14.0,
            "tp1_hit": True, "tp2_hit": False, "trailing_closed": True, "closed_alerted": True,
            "trailing_mode": "SIMPLE_100", "close_type": "TRAILING_100_PROFIT",
            "exit_price": 1.0265, "realized_weighted_pct": 2.50, "closed_at": wk_now - 600,
        }
        cls = weekly_report.classify_episode_by_actual_flags(ep_tp1_only)
        self.assertTrue(cls["is_profit_closed"])
        self.assertTrue(cls["trailing_closed"])
        self.assertFalse(cls["tp2"])
        self.assertAlmostEqual(weekly_report.calc_weighted_realized_pct(ep_tp1_only, cls), 2.50, places=2)

        wk_state = {
            "tracked": {}, "sl_history": {},
            "signal_episodes": {
                f"T1WINUSDT_{wk_now - 3600}": ep_tp1_only,
                f"SL1USDT_{wk_now - 3600}": {
                    "symbol": "SL1USDT", "created_at": wk_now - 3600, "track_type": "TRACK_B",
                    "entry_price": 1.0, "sl_alerted": True, "closed_alerted": True,
                    "trailing_reduced_sl": True, "close_type": "TRAILING_100_REDUCED_SL",
                    "realized_weighted_pct": -2.95, "sl_at": wk_now - 500,
                },
                f"HOLD1USDT_{wk_now - 1800}": {
                    "symbol": "HOLD1USDT", "created_at": wk_now - 1800, "track_type": "TRACK_A",
                    "entry_price": 1.0, "max_high_price": 1.18, "max_favorable_pct": 18.0,
                    "tp1_hit": True, "tp2_hit": True, "trailing_mode": "SIMPLE_100",
                },
            },
        }
        sent = []
        with (
            mock.patch.object(weekly_report.time, "time", return_value=wk_now),
            mock.patch.object(weekly_report, "load_merged_state_readonly", return_value=wk_state),
            mock.patch.object(weekly_report, "backfill_in_memory_only"),
            mock.patch.object(weekly_report, "get_scanner_candidates", return_value=([], 0.0, {})),
            mock.patch.object(weekly_report, "send_telegram_weekly", side_effect=lambda txt: sent.append(txt) or True),
        ):
            weekly_report.main()
        self.assertEqual(len(sent), 1)
        rep = sent[0]
        self.assertIn("확정 마감 승률(수익마감 / 전체 마감): 50.0%", rep)
        self.assertIn("Track B (24H 돌파·S-R Flip): 총 2건 (수익마감 1건 vs 손절 1건 | 확정승률 50.0%", rep)
        self.assertIn("100%트레일링마감", rep)
        self.assertIn("TP2돌파·100%트레일링중", rep)
        self.assertIn("단기(-6% SL · TP1 발동 100% 트레일링 저변동 대형주 8.5% / 일반 11.5%)", rep)

    # =========================================================================
    # 24. [F · state_manager 16종 필드 보존]
    # =========================================================================
    def test_24_state_manager_preserves_all_16_new_fields(self):
        import state_manager

        t0 = 1_798_000_000
        item = {
            "symbol": "FIELD16USDT", "created_at": t0, "last_checked_ts": t0 + 600,
            "track_type": "TRACK_B", "sub_strategy": "B_HTF",
            "entry_price": 1.0, "stop_price": 1.17, "initial_stop_price": 0.94, "sl_pct": 6,
            "max_high_price": 1.30, "max_favorable_pct": 30.0,
            "trailing_mode": "SIMPLE_100", "trailing_callback_pct": 10.0,
            "trailing_armed": True, "trailing_reduced_sl": True, "of_warn_alerted": True,
            "be_closed": True, "defense_gap_sl": True,
            "trailing_armed_ts_ms": (t0 + 120) * 1000, "last_closed_bar_ts_ms": (t0 + 540) * 1000,
            "trail_confirmed_high": 1.30, "trail_confirmed_stop": 1.17,
            "close_type": "TRAILING_100_PROFIT", "closed_at": t0 + 600,
            "funding_pct": -0.012, "funding_interval_h": 1.0, "funding_8h_pct": -0.096,
            "orderflow": {"data_ok": True, "state": "SPOT_LED_BULL", "fut_taker_buy_pct": 61.0},
        }
        eps = {}
        state_manager.sync_episode_ledger(eps, "FIELD16USDT", item)
        ep = eps[f"FIELD16USDT_{t0}"]

        base_state = {"tracked": {}, "alert_history": {}, "sl_history": {}, "signal_episodes": {}}
        incoming = {"tracked": {"FIELD16USDT": dict(item)}, "alert_history": {}, "sl_history": {}, "signal_episodes": {f"FIELD16USDT_{t0}": dict(ep)}}
        merged = state_manager._merge_state_dicts(base_state, incoming)
        short_c, _ = state_manager.split_and_compact_state(merged, now_ts=t0 + 700)

        for target in (ep, merged["tracked"]["FIELD16USDT"], merged["signal_episodes"][f"FIELD16USDT_{t0}"], short_c["tracked"]["FIELD16USDT"]):
            self.assertEqual(target["trailing_mode"], "SIMPLE_100")
            self.assertAlmostEqual(target["trailing_callback_pct"], 10.0, places=2)
            self.assertTrue(target["trailing_armed"])
            self.assertTrue(target["trailing_reduced_sl"])
            self.assertTrue(target["of_warn_alerted"])
            self.assertTrue(target["be_closed"])
            self.assertTrue(target["defense_gap_sl"])
            self.assertEqual(target["trailing_armed_ts_ms"], (t0 + 120) * 1000)
            self.assertEqual(target["last_closed_bar_ts_ms"], (t0 + 540) * 1000)
            self.assertAlmostEqual(target["trail_confirmed_high"], 1.30, places=4)
            self.assertAlmostEqual(target["trail_confirmed_stop"], 1.17, places=4)
            self.assertEqual(target["close_type"], "TRAILING_100_PROFIT")
            self.assertEqual(target["closed_at"], t0 + 600)
            self.assertEqual(target["sub_strategy"], "B_HTF")
            self.assertAlmostEqual(target["funding_8h_pct"], -0.096, places=4)
            self.assertAlmostEqual(target["funding_interval_h"], 1.0, places=2)
            self.assertEqual(target["orderflow"]["state"], "SPOT_LED_BULL")

    # =========================================================================
    # 25. [F · 브리핑 동기화 & 외부 비노출]
    # =========================================================================
    def test_25_briefing_sync_and_external_non_exposure(self):
        import copy_master
        import post_templates

        sample_res = {
            "symbol": "BRFUSDT", "base_coin": "BRF", "track_type": "TRACK_B", "sub_strategy": "B_HTF",
            "is_long_term": False, "macro_regime": "BTC_BULL_MACRO",
            "track_title": "🔥 [Track B · 24H 전고점 압착 선취매 (HTF)]", "score": 93,
            "price": 1.0, "change_24h": 12.5, "turnover_m": 15.0, "oi_m": 4.0, "oi_ratio": 26.7,
            "market_cap_m": 40.0, "oi_mc_pct": 10.0, "turn_mc_pct": 37.5,
            "funding_pct": -0.012, "funding_interval_h": 1.0, "funding_8h_pct": -0.096,
            "orderflow": {
                "data_ok": True, "state": "SPOT_LED_BULL", "summary_badge": "🟢현물주도",
                "fut_taker_buy_pct": 61.0, "spot_taker_buy_pct": 74.0,
                "oi_15m_qty_chg_pct": 2.8, "oi_ts_kst": "21:10",
            },
            "htf_status": "1H 정배열지지", "rsi6_15m": 58.0, "kdj_j_15m": 62.0,
            "entry_low": 0.997, "entry_high": 1.0015, "stop_price": 0.94, "sl_pct": 6,
            "tps": [1.08, 1.15, 1.24], "tp_pcts": [8.0, 15.0, 24.0],
            "tp_labels": ["1차", "2차", "3차"], "reasons": ["근거1"],
        }
        brief = post_templates.build_briefing_message(sample_res, "2026-12-31 23:00 KST")
        self.assertIn("1h·8H -0.096%", brief)
        self.assertIn("• 오더플로우: 선물 매수 61% / 현물 매수 74%(🟢현물주도) | 15m OI수량 +2.8%(21:10) | 숏압력 🟢낮음", brief)
        self.assertIn("Bybit SL 예약", brief)
        self.assertIn("100% 트레일링 스탑 (Bybit 예약)", brief)
        self.assertIn("콜백 10%", brief)

        # 외부 X / V2 X / V2 YouTube / video_signal_v2에 오더플로우·Bybit 예약·내부 전략 조건 절대 미노출!
        x_v1 = post_templates.build_x_post_message(sample_res)
        x_v2 = copy_master.build_v2_x_post_message(sample_res)
        yt_v2 = copy_master.build_v2_youtube_signal_post_message(sample_res)
        v2_src = (REPO_ROOT / "video_signal_v2.py").read_text(encoding="utf-8")
        for ext_txt in (x_v1, x_v2, yt_v2, v2_src):
            for forbidden in ("오더플로우", "Bybit SL 예약", "선물 매수 61%", "현물 매수 74%", "숏압력", "B_HTF", "C_ATR", "funding_8h_pct"):
                self.assertNotIn(forbidden, ext_txt)

        # B_HTF / C_ATR 전용 훅 3개국어 검증
        hk_b = post_templates.build_x_hook_triplet({"symbol": "BHTFUSDT", "track_type": "TRACK_B", "sub_strategy": "B_HTF"})
        hk_c = post_templates.build_x_hook_triplet({"symbol": "CATRUSDT", "track_type": "TRACK_C", "sub_strategy": "C_ATR"})
        self.assertTrue(all(len(x) > 10 for x in hk_b))
        self.assertTrue(all(len(x) > 10 for x in hk_c))

    # =========================================================================
    # 26. [F · 영상 호환] video_replay.py & weekly_report_builder.py TRAILING_100_PROFIT 호환
    # =========================================================================
    def test_26_video_replay_and_weekly_report_builder_trailing_100_compat(self):
        import video_replay
        import weekly_report_builder

        t0 = 1_798_000_000
        win_rec = {
            "symbol": "T100AUSDT", "created_at": t0 - 7200, "closed_at": t0 - 600,
            "track_type": "TRACK_B", "score": 92, "entry_price": 1.0,
            "initial_stop_price": 0.94, "sl_pct": 6, "tps": [1.08, 1.15, 1.25],
            "max_high_price": 1.14, "max_favorable_pct": 14.0,
            "exit_price": 1.03, "realized_weighted_pct": 3.0,
            "tp1_hit": True, "tp2_hit": False, "trailing_closed": True, "closed_alerted": True,
            "trailing_mode": "SIMPLE_100", "close_type": "TRAILING_100_PROFIT",
        }
        red_sl_rec = {
            "symbol": "T100RSLUSDT", "created_at": t0 - 7200, "closed_at": t0 - 600,
            "track_type": "TRACK_A", "entry_price": 1.0, "max_favorable_pct": 8.2,
            "tp1_hit": True, "sl_alerted": True, "trailing_reduced_sl": True,
            "closed_alerted": True,
            "close_type": "TRAILING_100_REDUCED_SL", "realized_weighted_pct": -2.95,
        }
        init_sl_rec = {
            "symbol": "T100SLUSDT", "created_at": t0 - 7200, "closed_at": t0 - 600,
            "track_type": "TRACK_A", "entry_price": 1.0, "max_favorable_pct": 15.0,
            "sl_alerted": True, "closed_alerted": True,
            "close_type": "SL", "realized_weighted_pct": -6.0,
        }
        self.assertTrue(weekly_report_builder._is_profitable_non_sl_record(win_rec))
        self.assertTrue(weekly_report_builder._is_profitable_non_sl_record(red_sl_rec))
        self.assertFalse(weekly_report_builder._is_profitable_non_sl_record(init_sl_rec))

        st = {
            "tracked": {},
            "weekly_meta": {},
            "signal_episodes": {
                f"T100AUSDT_{t0 - 7200}": win_rec,
                f"T100BUSDT_{t0 - 7100}": dict(win_rec, symbol="T100BUSDT", created_at=t0 - 7100, max_favorable_pct=22.0, realized_weighted_pct=11.0),
                f"T100RSLUSDT_{t0 - 7050}": red_sl_rec,
                f"T100SLUSDT_{t0 - 7200}": init_sl_rec,
            },
        }
        picks, keys = weekly_report_builder.find_pending_top3_win_batch(st, now_ts=t0, min_count=3)
        self.assertEqual(len(picks), 3)
        self.assertIn("T100RSLUSDT", [p["symbol"] for p in picks])
        self.assertNotIn("T100SLUSDT", [p["symbol"] for p in picks])

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(video_replay, "synth_voice_segment", return_value=(False, "skip")):
                plan = video_replay._build_profit_narration_plan(win_rec, 1.0, 2.85, t0 - 7200, td, lang="en")[0]
        self.assertIn("segments", plan)
        self.assertGreater(len(plan["segments"]), 0)

    # =========================================================================
    # 27. [전체 무결성 & 연도전환] py_compile 통과 + 순환참조 없음 + 2026-12-31 -> 2027-01-01 경계
    # =========================================================================
    def test_27_full_integrity_circular_import_and_2026_to_2027_epoch_boundary(self):
        import orderflow_shield
        import position_tracker
        import state_manager
        import weekly_report

        # 27a) 전 모듈 py_compile 통과
        py_files = list(REPO_ROOT.glob("*.py")) + list((REPO_ROOT / "tests").glob("*.py"))
        self.assertGreater(len(py_files), 15)
        for pf in py_files:
            py_compile.compile(str(pf), doraise=True)

        # 27b) 순환 참조 금지: api.py는 orderflow_shield를 절대 import 금지
        api_src = (REPO_ROOT / "api.py").read_text(encoding="utf-8")
        self.assertNotIn("orderflow_shield", api_src)

        # 27c) 2026-12-31 23:59:00 UTC (1798761540) -> 2027-01-01 00:05:00 UTC (1798761900) 연도 경계 점검
        ts_2026_end = 1_798_761_540  # 2026-12-31T23:59:00Z
        ts_2027_beg = 1_798_761_900  # 2027-01-01T00:05:00Z
        item_ny = {
            "symbol": "NEWYEARUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": ts_2026_end, "entry_price": 1.0, "initial_stop_price": 0.94,
            "stop_price": 0.94, "sl_pct": 6, "tps": [1.08, 1.15, 1.25],
        }
        df_1m_ny = pd.DataFrame({
            "timestamp": [ts_2026_end * 1000 + 60_000, ts_2027_beg * 1000 - 120_000, ts_2027_beg * 1000 - 60_000],
            "open": [1.02, 1.10, 1.18], "high": [1.10, 1.20, 1.18],
            "low": [1.01, 1.09, 1.05], "close": [1.09, 1.18, 1.06], "volume": [100.0, 200.0, 150.0],
        })
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 15.0, "tp3_min_pct": 22.0}
        with (
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=pd.DataFrame()),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_ny),
        ):
            out_ny = position_tracker.evaluate_single_tracked_1m("NEWYEARUSDT", item_ny, ts_2027_beg, tp_params)
        self.assertEqual(item_ny["close_type"], "TRAILING_100_PROFIT")
        self.assertEqual(item_ny["closed_at"], ts_2027_beg)
        self.assertAlmostEqual(item_ny["realized_weighted_pct"], 8.00, places=2)  # 1.20*0.90=1.08 => +8.00% (비용차감 0)
        self.assertIsNotNone(out_ny["pm_win_payload"])

        # state_manager & weekly_report 연도전환 무결성
        st_ny = {"tracked": {"NEWYEARUSDT": dict(item_ny)}, "alert_history": {}, "sl_history": {}, "signal_episodes": {}}
        state_manager.sync_episode_ledger(st_ny["signal_episodes"], "NEWYEARUSDT", st_ny["tracked"]["NEWYEARUSDT"])
        state_manager._apply_state_cleanup(st_ny, ts_2027_beg + 600)
        self.assertIn(f"NEWYEARUSDT_{ts_2026_end}", st_ny["signal_episodes"])
        cls_ny = weekly_report.classify_episode_by_actual_flags(st_ny["signal_episodes"][f"NEWYEARUSDT_{ts_2026_end}"])
        self.assertTrue(cls_ny["is_profit_closed"])
        self.assertEqual(orderflow_shield.evaluate_orderflow_shield("NEWYEARUSDT", of_snap={"data_ok": False})["state"], "NEUTRAL")


if __name__ == "__main__":
    unittest.main()
