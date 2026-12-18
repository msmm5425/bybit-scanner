"""
1안: 종목별 동적 트레일링 콜백 (Adaptive Chandelier · 변동성 팽창 보정)
+ 럼블/유튜브 프로필 링크 + 구버전 익절보호 정리 통합 검증 테스트 12종.
"""

import os
import py_compile
import sys
import unittest
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analyzer
import config as cfg
import copy_master
import position_tracker
import post_templates
import state_manager
import weekly_report
import weekly_report_builder


def _make_tr_df(tr_pcts, base_close=100.0):
    """각 봉의 True Range(%)가 tr_pcts와 정확히 일치하는 합성 OHLC DataFrame 생성."""
    rows = []
    ts0 = 1_797_000_000_000
    for idx, pct in enumerate(tr_pcts):
        rows.append({
            "timestamp": ts0 + idx * 3600_000,
            "open": base_close,
            "high": base_close * (1.0 + float(pct) / 100.0),
            "low": base_close,
            "close": base_close,
            "volume": 1000.0,
        })
    return pd.DataFrame(rows)


class TestAdaptiveTrailingCallback(unittest.TestCase):
    def test_01_algo_low_vol_callback_and_tp1_net_profit(self):
        """[1] 동적 콜백(1월 스위치) 대형 저변동성 $ALGO: 1H 1.9% / 1D 5.1% -> 7.0% 콜백 + TP1(+8.0%) 후 반락 시 +0.44% 수익 마감(비용차감 0)."""
        df_1h = _make_tr_df([1.9] * 20)
        df_1d = _make_tr_df([5.1] * 20)
        with mock.patch.object(cfg, "ENABLE_ADAPTIVE_TRAILING_CALLBACK", True):
            cb, basis = analyzer._compute_adaptive_trailing_callback(False, df_1h, df_1d=df_1d)
        self.assertEqual(cb, 7.0)
        self.assertIn("1H 1.9%", basis)
        self.assertIn("1D체급 5.1%", basis)
        self.assertIn("-> 7%", basis)

        # TP1(+8.0%) 터치 후 반락 시 7.0% 트레일링 체결(100.44) -> 원가 기준 +0.44% 순수익 (비용차감 삭제 검증)
        t_now = 1_800_010_000
        c_ts = t_now - 1800
        tp_p = {"tp1_min_pct": 8.0, "tp2_min_pct": 14.0, "tp3_min_pct": 21.0}
        item = {
            "created_at": c_ts,
            "last_checked_ts": c_ts,
            "track_type": "TRACK_A",
            "is_long_term": False,
            "entry_price": 100.0,
            "stop_price": 94.0,
            "initial_stop_price": 94.0,
            "sl_pct": 6,
            "tps": [108.0, 114.0, 121.0],
            "tp_pcts": [8.0, 14.0, 21.0],
            "max_high_price": 100.0,
            "trailing_callback_pct": cb,
            "trailing_callback_basis": basis,
        }
        df15 = pd.DataFrame({
            "timestamp": [(c_ts + 900) * 1000],
            "open": [100.0], "high": [108.0], "low": [99.5], "close": [107.0],
        })
        df1m = pd.DataFrame({
            "timestamp": [(t_now - 180) * 1000, (t_now - 120) * 1000],
            "open": [105.0, 107.0],
            "high": [108.0, 107.2],
            "low": [104.5, 100.1],
            "close": [107.0, 100.3],
        })
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df15),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df1m),
        ):
            out = position_tracker.evaluate_single_tracked_1m("ALGOUSDT", item, t_now, tp_p)
        self.assertTrue(item.get("closed_alerted"))
        self.assertEqual(item.get("close_type"), "TRAILING_100_PROFIT")
        self.assertEqual(item.get("trailing_callback_pct"), 7.0)
        self.assertAlmostEqual(item.get("realized_weighted_pct"), 0.44, places=2)
        self.assertIsNotNone(out.get("pm_win_payload"))
        self.assertTrue(any("-7%" in m for m in out.get("messages", [])))
        self.assertFalse(any("비용반영" in m for m in out.get("messages", [])))

    def test_02_init_squeeze_volatility_expansion_floor(self):
        """[2] 동적 콜백(1월 스위치) 횡보 스퀴즈 직후 급등주 $INIT: 1H 1.5% / 1D 11.4% -> 1D/3=3.8% 바닥선 작동으로 11.5% 산출."""
        df_1h = _make_tr_df([1.5] * 20)
        df_1d = _make_tr_df([11.4] * 20)
        with mock.patch.object(cfg, "ENABLE_ADAPTIVE_TRAILING_CALLBACK", True):
            cb, basis = analyzer._compute_adaptive_trailing_callback(False, df_1h, df_1d=df_1d)
        self.assertEqual(cb, 11.5)
        self.assertIn("1D체급 11.4%", basis)
        self.assertIn("=3.8%", basis)

    def test_03_outlier_spike_robust_atr_protection(self):
        """[3] 상장 첫날 1봉 스파이크(120%) 오염 방어: 13봉 6% + 1봉 120% -> ~6.43%로 방어."""
        df_spike = _make_tr_df([6.0] * 13 + [120.0])
        atr_val = analyzer._calc_robust_atr_pct(df_spike, period=14)
        self.assertIsNotNone(atr_val)
        self.assertAlmostEqual(atr_val, 6.43, places=1)
        self.assertLess(atr_val, 7.5)

    def test_04_new_listing_p75_and_empty_fallback(self):
        """[4] 동적 콜백(1월 스위치) 신규 상장 df_1d < 5봉: 1H 72봉 p75(3.4%) 바닥선 -> 10.0% + 빈 입력 시 10.0% 폴백."""
        df_1d_short = _make_tr_df([8.0] * 3)
        df_1h_new = _make_tr_df([3.4] * 58 + [1.8] * 14)
        with mock.patch.object(cfg, "ENABLE_ADAPTIVE_TRAILING_CALLBACK", True):
            cb, basis = analyzer._compute_adaptive_trailing_callback(False, df_1h_new, df_1d=df_1d_short)
            cb_empty, basis_empty = analyzer._compute_adaptive_trailing_callback(False, None, df_1d=None)
            cb_long_empty, _ = analyzer._compute_adaptive_trailing_callback(True, None, df_1d=None, df_4h=None)
        self.assertEqual(cb, 10.0)
        self.assertIn("신규상장", basis)
        self.assertIn("72h-p75 3.4%", basis)
        self.assertEqual(cb_empty, float(cfg.SHORT_TRAILING_CALLBACK_PCT))
        self.assertIn("기본폴백", basis_empty)
        self.assertEqual(cb_long_empty, float(cfg.LONG_TRAILING_CALLBACK_PCT))

    def test_05_half_percent_step_snap_validation(self):
        """[5] 동적 콜백(1월 스위치) 0.5% 단위 스냅 및 경계(단기 7.0~11.5 / 장기 12.0~18.0) 전수 검증."""
        with mock.patch.object(cfg, "ENABLE_ADAPTIVE_TRAILING_CALLBACK", True):
            for h1, d1 in [(0.8, 2.0), (2.17, 5.83), (2.53, 7.21), (3.11, 9.47), (4.8, 16.0)]:
                cb_s, _ = analyzer._compute_adaptive_trailing_callback(False, _make_tr_df([h1] * 20), df_1d=_make_tr_df([d1] * 20))
                self.assertGreaterEqual(cb_s, 7.0)
                self.assertLessEqual(cb_s, 11.5)
                self.assertAlmostEqual((cb_s * 2.0) % 1.0, 0.0, places=6)

            for d1, h4 in [(3.5, 1.5), (6.77, 3.12), (8.31, 4.05), (9.63, 4.5), (14.2, 6.8)]:
                cb_l, _ = analyzer._compute_adaptive_trailing_callback(
                    True, _make_tr_df([2.0] * 20), df_1d=_make_tr_df([d1] * 20), df_4h=_make_tr_df([h4] * 20)
                )
                self.assertGreaterEqual(cb_l, 12.0)
                self.assertLessEqual(cb_l, 18.0)
                self.assertAlmostEqual((cb_l * 2.0) % 1.0, 0.0, places=6)

    def test_06_long_track_d_adaptive_callbacks(self):
        """[6] 동적 콜백(1월 스위치) 장기 Track D: 대형(5.0%->12.0%), 중형(8.2%->15.0%), 소형급등(11.0%->18.0%)."""
        with mock.patch.object(cfg, "ENABLE_ADAPTIVE_TRAILING_CALLBACK", True):
            cb1, b1 = analyzer._compute_adaptive_trailing_callback(True, None, df_1d=_make_tr_df([5.0] * 20), df_4h=_make_tr_df([2.0] * 20))
            cb2, b2 = analyzer._compute_adaptive_trailing_callback(True, None, df_1d=_make_tr_df([8.2] * 20), df_4h=_make_tr_df([3.5] * 20))
            cb3, b3 = analyzer._compute_adaptive_trailing_callback(True, None, df_1d=_make_tr_df([11.0] * 20), df_4h=_make_tr_df([4.8] * 20))
        self.assertEqual(cb1, 12.0)
        self.assertEqual(cb2, 15.0)
        self.assertEqual(cb3, 18.0)
        self.assertIn("1D ATR 5.0%", b1)
        self.assertIn("1D ATR 8.2%", b2)
        self.assertIn("1D ATR 11.0%", b3)

    def test_07_position_tracker_no_overwrite_across_multiple_scans(self):
        """[7] 치명 버그 방지: trailing_callback_pct=7.0 포지션이 3회 스캔 후에도 10.0으로 덮어써지지 않음."""
        t0 = 1_800_020_000
        c_ts = t0 - 1800
        tp_p = {"tp1_min_pct": 8.0, "tp2_min_pct": 14.0, "tp3_min_pct": 21.0}
        item = {
            "created_at": c_ts,
            "last_checked_ts": c_ts,
            "track_type": "TRACK_A",
            "is_long_term": False,
            "entry_price": 100.0,
            "stop_price": 94.0,
            "initial_stop_price": 94.0,
            "sl_pct": 6,
            "tps": [108.0, 114.0, 121.0],
            "tp_pcts": [8.0, 14.0, 21.0],
            "max_high_price": 100.0,
            "trailing_callback_pct": 7.0,
            "trailing_callback_basis": "1H 1.9% · 1D체급 5.1%(÷3=1.7%) -> 7%",
        }
        df15 = pd.DataFrame({
            "timestamp": [(c_ts + 900) * 1000],
            "open": [100.0], "high": [109.0], "low": [99.5], "close": [108.5],
        })
        for step_idx in range(3):
            cur_t = t0 + step_idx * 120
            px_h = 109.0 + step_idx * 1.0
            df1m = pd.DataFrame({
                "timestamp": [(cur_t - 120) * 1000, (cur_t - 60) * 1000],
                "open": [px_h - 0.5, px_h - 0.2],
                "high": [px_h, px_h],
                "low": [px_h - 1.0, px_h - 0.6],
                "close": [px_h - 0.2, px_h - 0.1],
            })
            with (
                mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
                mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df15),
                mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df1m),
            ):
                position_tracker.evaluate_single_tracked_1m("ALGOUSDT", item, cur_t, tp_p)
            self.assertEqual(item["trailing_callback_pct"], 7.0)
            self.assertAlmostEqual(item["stop_price"], px_h * 0.93, places=2)

    def test_08_existing_open_positions_keep_saved_10_and_15_callbacks(self):
        """[8] 기존 활성 보유 포지션(10.0% 단기 / 15.0% 장기)이 패치 후에도 기존 콜백을 그대로 유지."""
        t0 = 1_800_030_000
        c_ts = t0 - 3600
        tp_p = {"tp1_min_pct": 8.0, "tp2_min_pct": 14.0, "tp3_min_pct": 21.0}

        short_legacy = {
            "created_at": c_ts, "last_checked_ts": c_ts, "track_type": "TRACK_A", "is_long_term": False,
            "entry_price": 100.0, "stop_price": 99.0, "initial_stop_price": 94.0, "sl_pct": 6,
            "tps": [108.0, 114.0, 121.0], "max_high_price": 110.0,
            "tp1_hit": True, "tp1_alerted": True, "trailing_armed": True,
            "trailing_armed_ts_ms": (c_ts + 900) * 1000, "last_closed_bar_ts_ms": (t0 - 180) * 1000,
            "trail_confirmed_high": 110.0, "trail_confirmed_stop": 99.0,
            "trailing_callback_pct": 10.0,
        }
        long_legacy = {
            "created_at": c_ts, "last_checked_ts": c_ts, "track_type": "TRACK_D", "is_long_term": True,
            "entry_price": 100.0, "stop_price": 106.25, "initial_stop_price": 80.0, "sl_pct": 20,
            "tps": [120.0, 150.0, 200.0], "max_high_price": 125.0,
            "tp1_hit": True, "tp1_alerted": True, "trailing_armed": True,
            "trailing_armed_ts_ms": (c_ts + 900) * 1000, "last_closed_bar_ts_ms": (t0 - 180) * 1000,
            "trail_confirmed_high": 125.0, "trail_confirmed_stop": 106.25,
            "trailing_callback_pct": 15.0,
        }
        df_s_1m = pd.DataFrame({
            "timestamp": [(t0 - 120) * 1000, (t0 - 60) * 1000],
            "open": [109.0, 109.5], "high": [110.0, 110.0], "low": [108.0, 108.5], "close": [109.5, 109.2],
        })
        df_l_1m = pd.DataFrame({
            "timestamp": [(t0 - 120) * 1000, (t0 - 60) * 1000],
            "open": [123.0, 124.0], "high": [125.0, 125.0], "low": [122.0, 123.0], "close": [124.0, 124.2],
        })
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df_s_1m),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_s_1m),
        ):
            position_tracker.evaluate_single_tracked_1m("HOLD1USDT", short_legacy, t0, tp_p)
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df_l_1m),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_l_1m),
        ):
            position_tracker.evaluate_single_tracked_1m("HOLD2USDT", long_legacy, t0, tp_p)

        self.assertEqual(short_legacy["trailing_callback_pct"], 10.0)
        self.assertFalse(short_legacy.get("closed_alerted", False))
        self.assertEqual(long_legacy["trailing_callback_pct"], 15.0)
        self.assertFalse(long_legacy.get("closed_alerted", False))

    def test_09_state_manager_preserves_callback_and_basis(self):
        """[9] state_manager 양방향 보존: sync_episode_ledger & _merge_state_dicts 후 7.5 및 basis 무유실."""
        episodes = {}
        item_in = {
            "created_at": 1_797_100_000, "entry_price": 1.0, "stop_price": 0.94, "max_high_price": 1.05,
            "trailing_mode": "SIMPLE_100",
            "trailing_callback_pct": 7.5,
            "trailing_callback_basis": "1H 2.5% · 1D체급 7.2%(÷3=2.4%) -> 7.5%",
        }
        state_manager.sync_episode_ledger(episodes, "XLMUSDT", item_in)
        ep_k = "XLMUSDT_1797100000"
        self.assertEqual(episodes[ep_k]["trailing_callback_pct"], 7.5)
        self.assertEqual(episodes[ep_k]["trailing_callback_basis"], item_in["trailing_callback_basis"])

        # t_item에 0.0/빈 문자열이 들어와도 prev 값 복원
        item_zero = {
            "created_at": 1_797_100_000, "entry_price": 1.0, "stop_price": 0.94, "max_high_price": 1.06,
            "trailing_callback_pct": 0.0, "trailing_callback_basis": "",
        }
        state_manager.sync_episode_ledger(episodes, "XLMUSDT", item_zero)
        self.assertEqual(item_zero["trailing_callback_pct"], 7.5)
        self.assertEqual(item_zero["trailing_callback_basis"], item_in["trailing_callback_basis"])
        self.assertEqual(episodes[ep_k]["trailing_callback_pct"], 7.5)

        # _merge_state_dicts 원격 병합 시 0.0/빈 문자열이 유효값 덮어쓰기 차단
        base_st = {
            "tracked": {"XLMUSDT": dict(item_in, symbol="XLMUSDT")},
            "alert_history": {}, "sl_history": {}, "signal_episodes": {ep_k: dict(episodes[ep_k])},
        }
        inc_st = {
            "tracked": {"XLMUSDT": {"symbol": "XLMUSDT", "created_at": 1_797_100_000, "entry_price": 1.0, "stop_price": 0.94, "max_high_price": 1.08, "trailing_callback_pct": 0.0, "trailing_callback_basis": ""}},
            "alert_history": {}, "sl_history": {},
            "signal_episodes": {ep_k: {"symbol": "XLMUSDT", "created_at": 1_797_100_000, "entry_price": 1.0, "stop_price": 0.94, "max_high_price": 1.08, "trailing_callback_pct": 0.0, "trailing_callback_basis": ""}},
        }
        merged = state_manager._merge_state_dicts(base_st, inc_st)
        self.assertEqual(merged["tracked"]["XLMUSDT"]["trailing_callback_pct"], 7.5)
        self.assertEqual(merged["tracked"]["XLMUSDT"]["trailing_callback_basis"], item_in["trailing_callback_basis"])
        self.assertEqual(merged["signal_episodes"][ep_k]["trailing_callback_pct"], 7.5)
        self.assertEqual(merged["signal_episodes"][ep_k]["trailing_callback_basis"], item_in["trailing_callback_basis"])

    def test_10_feature_flag_one_line_rollback(self):
        """[10] 3모드 Feature Flag 전환 검증: 기본 3단 고정(8.5/11.5/18.5) + 레거시 2단 롤백(10.0/15.0)."""
        df_1h = _make_tr_df([1.9] * 20)
        df_1d = _make_tr_df([5.1] * 20)

        # (A) 현재 기본값: ENABLE_ADAPTIVE_TRAILING_CALLBACK=False, ENABLE_3TIER_FIXED_CALLBACK=True
        self.assertFalse(cfg.ENABLE_ADAPTIVE_TRAILING_CALLBACK)
        self.assertTrue(cfg.ENABLE_3TIER_FIXED_CALLBACK)
        cb_low, b_low = analyzer._compute_adaptive_trailing_callback(False, df_1h, df_1d=df_1d, market_cap_m=900.0)
        cb_norm, b_norm = analyzer._compute_adaptive_trailing_callback(False, df_1h, df_1d=df_1d, market_cap_m=120.0)
        cb_long, b_long = analyzer._compute_adaptive_trailing_callback(True, df_1h, df_1d=df_1d, df_4h=df_1h, market_cap_m=900.0)
        self.assertEqual(cb_low, 8.5)
        self.assertEqual(cb_norm, 11.5)
        self.assertEqual(cb_long, 18.5)
        self.assertIn("저변동 대형주", b_low)
        self.assertIn("일반 단기", b_norm)
        self.assertIn("3단 고정 장기", b_long)

        # (B) 완전 레거시 2단 롤백: 둘 다 False -> 10.0% / 15.0%
        with (
            mock.patch.object(cfg, "ENABLE_ADAPTIVE_TRAILING_CALLBACK", False),
            mock.patch.object(cfg, "ENABLE_3TIER_FIXED_CALLBACK", False),
        ):
            cb_s, b_s = analyzer._compute_adaptive_trailing_callback(False, df_1h, df_1d=df_1d, market_cap_m=900.0)
            cb_l, b_l = analyzer._compute_adaptive_trailing_callback(True, df_1h, df_1d=df_1d, df_4h=df_1h, market_cap_m=900.0)
        self.assertEqual(cb_s, 10.0)
        self.assertEqual(cb_l, 15.0)
        self.assertIn("고정 10%", b_s)
        self.assertIn("고정 15%", b_l)

    def test_11_briefing_output_external_zero_leak_and_rumble_links(self):
        """[11] 브리핑 동적 콜백/근거 출력 + 외부 X/럼블/유튜브 미노출 + 럼블 X·유튜브 링크(A안) 검증."""
        res = {
            "symbol": "ALGOUSDT",
            "base_coin": "ALGO",
            "track_type": "TRACK_A",
            "is_long_term": False,
            "macro_regime": "BTC_NEUTRAL_MACRO",
            "track_title": "⚡ [Track A · 스퀴즈 돌파]",
            "score": 93,
            "price": 1.0,
            "change_24h": 3.2,
            "turnover_m": 12.0,
            "oi_m": 4.5,
            "oi_ratio": 37.5,
            "funding_pct": -0.01,
            "funding_interval_h": 8.0,
            "funding_8h_pct": -0.01,
            "htf_status": "1H 정배열",
            "rsi6_15m": 58.0,
            "kdj_j_15m": 62.0,
            "ppo_15m": 0.15,
            "entry_low": 0.997,
            "entry_high": 1.0015,
            "stop_price": 0.94,
            "sl_pct": 6,
            "tps": [1.08, 1.15, 1.22],
            "tp_pcts": [8.0, 15.0, 22.0],
            "trailing_callback_pct": 7.0,
            "trailing_callback_basis": "1H 1.9% · 1D체급 5.1%(÷3=1.7%) -> 7%",
            "reasons": ["TTM Squeeze 돌파"],
        }
        brief = post_templates.build_briefing_message(res, "2026-12-16 23:30 KST")
        self.assertIn("콜백 7%", brief)
        self.assertIn("TP1 기준 폭", brief)
        self.assertIn("발동 시 방어선 +0.4%", brief)
        self.assertIn("• 콜백 산출 근거: 1H 1.9% · 1D체급 5.1%(÷3=1.7%) -> 7%", brief)

        # 외부 X 본문 · 럼블/유튜브 설명란에는 콜백/ATR 근거 절대 미노출
        x_msg = post_templates.build_x_post_message(res)
        self.assertNotIn("콜백", x_msg)
        self.assertNotIn("1D체급", x_msg)
        self.assertNotIn("7%", x_msg)

        # 2-A안: 럼블 복붙 본문에는 X + YouTube 프로필 링크 둘 다 포함, YouTube API 메타에는 X 링크만 포함
        rumble_pack = copy_master.build_v2_unified_signal_post_message(res)
        self.assertIn("https://x.com/BCS_scanner", rumble_pack["description_en"])
        self.assertIn("https://www.youtube.com/@BCS_scanner", rumble_pack["description_en"])
        self.assertNotIn("1D체급", rumble_pack["description_en"])
        self.assertNotIn("callback", rumble_pack["description_en"].lower())

        yt_meta = copy_master.build_signal_youtube_meta_dict(res, langs=("en",))["en"]
        self.assertIn("https://x.com/BCS_scanner", yt_meta["description"])
        self.assertNotIn("https://www.youtube.com/@BCS_scanner", yt_meta["description"])

        pack_meta = copy_master.build_capture_pack_youtube_meta_dict(
            [dict(res, display_tps=[])], [{"t": 0.0, "label_en": "$ALGO"}], langs=["en", "ja"]
        )
        self.assertIn("https://x.com/BCS_scanner", pack_meta["en"]["description"])
        self.assertNotIn("https://www.youtube.com/@BCS_scanner", pack_meta["en"]["description"])

    def test_12_legacy_wording_cleanup_and_py_compile_integrity(self):
        """[12] 구버전 완충/본절 문구 정리(weekly_report & weekly_report_builder) + 전체 핵심 모듈 문법 검증."""
        # weekly_report_builder 교훈 문구 (USE_SIMPLE_TRAILING_100=True)
        rec = {
            "symbol": "TESTUSDT", "created_at": 1_797_000_000, "entry_price": 1.0,
            "stop_price": 0.94, "initial_stop_price": 0.94, "sl_alerted": True,
            "max_favorable_pct": 6.5, "realized_weighted_pct": -6.15, "score": 91,
        }
        with mock.patch.object(cfg, "USE_SIMPLE_TRAILING_100", True):
            r_obj = weekly_report_builder._compute_regret_score(rec, {})
        self.assertIn("최고 +6.5%", r_obj["lesson_ko"])
        self.assertNotIn("트레일링", r_obj["lesson_ko"])
        self.assertNotIn("trailing", r_obj["lesson_en"].lower())
        self.assertNotIn("완충·본절", r_obj["lesson_ko"])

        # weekly_report 출력 문구 검증 (동적 콜백 운용 원칙 + 100% 트레일링 단계 라벨)
        sent_reports = []
        now_ts = 1_797_400_000
        st = {
            "tracked": {},
            "signal_episodes": {
                "ALGOUSDT_1797390000": {
                    "symbol": "ALGOUSDT", "created_at": now_ts - 3600, "track_type": "TRACK_A",
                    "entry_price": 1.0, "stop_price": 1.0044, "max_high_price": 1.08,
                    "max_favorable_pct": 8.0, "tp1_hit": True, "tp1_alerted": True,
                    "trailing_closed": True, "tp3_completed": True, "closed_alerted": True,
                    "trailing_mode": "SIMPLE_100", "trailing_callback_pct": 7.0,
                    "close_type": "TRAILING_100_PROFIT", "realized_weighted_pct": 0.29,
                }
            },
            "sl_history": {},
        }
        # (1) 기본값(3단 고정) weekly_report 출력 문구 검증
        sent_3tier = []
        with (
            mock.patch.object(weekly_report.time, "time", return_value=now_ts),
            mock.patch.object(weekly_report, "load_merged_state_readonly", return_value=st),
            mock.patch.object(weekly_report, "backfill_in_memory_only"),
            mock.patch.object(weekly_report, "get_scanner_candidates", return_value=([], 0.0, {})),
            mock.patch.object(weekly_report, "send_telegram_weekly", side_effect=lambda txt: sent_3tier.append(txt) or True),
            mock.patch.object(cfg, "USE_SIMPLE_TRAILING_100", True),
        ):
            weekly_report.main()
        self.assertEqual(len(sent_3tier), 1)
        rep_3t = sent_3tier[0]
        self.assertIn("TP1발동(100%트레일링)", rep_3t)
        self.assertIn("저변동 대형주 8.5% / 일반 11.5%", rep_3t)
        self.assertIn("100% 트레일링 18.5%", rep_3t)
        self.assertNotIn("35%익절+65%트레일링", rep_3t)
        self.assertNotIn("1차돌파(완충/본절)", rep_3t)

        # (2) 1월 동적 콜백 전환 시 weekly_report 출력 문구 검증
        with (
            mock.patch.object(weekly_report.time, "time", return_value=now_ts),
            mock.patch.object(weekly_report, "load_merged_state_readonly", return_value=st),
            mock.patch.object(weekly_report, "backfill_in_memory_only"),
            mock.patch.object(weekly_report, "get_scanner_candidates", return_value=([], 0.0, {})),
            mock.patch.object(weekly_report, "send_telegram_weekly", side_effect=lambda txt: sent_reports.append(txt) or True),
            mock.patch.object(cfg, "USE_SIMPLE_TRAILING_100", True),
            mock.patch.object(cfg, "ENABLE_ADAPTIVE_TRAILING_CALLBACK", True),
        ):
            weekly_report.main()
        self.assertEqual(len(sent_reports), 1)
        rep_txt = sent_reports[0]
        self.assertIn("TP1발동(100%트레일링)", rep_txt)
        self.assertIn("동적 트레일링 7~11.5%", rep_txt)
        self.assertNotIn("35%익절+65%트레일링", rep_txt)
        self.assertNotIn("1차돌파(완충/본절)", rep_txt)

        # 수정 대상 전 모듈 문법 컴파일 무결성 검증
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for mod_file in (
            "config.py",
            "analyzer.py",
            "position_tracker.py",
            "scanner.py",
            "state_manager.py",
            "post_templates.py",
            "copy_master.py",
            "weekly_report.py",
            "weekly_report_builder.py",
        ):
            py_compile.compile(os.path.join(repo_root, mod_file), doraise=True)

    def test_13_three_tier_fixed_dual_filter_and_edge_cases(self):
        """[13] 3단 고정 콜백(8.5/11.5/18.5) 기준 1(시총>=500M AND 변동<=2.5%) 전수 경계·예외 교차검증."""
        # 1) 대형주 + 저변동 ($ALGO · 시총 900M · 1H 1.9% · 1D 5.1% -> eff=1.9% <= 2.5%) -> 8.5%
        cb, basis = analyzer._compute_adaptive_trailing_callback(
            False, _make_tr_df([1.9] * 20), df_1d=_make_tr_df([5.1] * 20), market_cap_m=900.0
        )
        self.assertEqual(cb, 8.5)
        self.assertIn("저변동 대형주", basis)
        self.assertIn("-> 8.5%", basis)

        # 2) 대형주 + 1H 고변동 (시총 2000M · 1H 3.2% · 1D 6.0% -> eff=3.2% > 2.5%) -> 일반 단기 11.5%
        cb, basis = analyzer._compute_adaptive_trailing_callback(
            False, _make_tr_df([3.2] * 20), df_1d=_make_tr_df([6.0] * 20), market_cap_m=2000.0
        )
        self.assertEqual(cb, 11.5)
        self.assertIn("대형주 고변동", basis)
        self.assertIn("-> 일반 단기 11.5%", basis)

        # 3) 대형주 + 횡보 스퀴즈(1H 1.5%이나 1D 9.0% -> floor=3.0% > 2.5%) -> 1D 체급 바닥으로 11.5% 보호!
        cb, basis = analyzer._compute_adaptive_trailing_callback(
            False, _make_tr_df([1.5] * 20), df_1d=_make_tr_df([9.0] * 20), market_cap_m=1500.0
        )
        self.assertEqual(cb, 11.5)
        self.assertIn("대형주 고변동", basis)

        # 4) 소형주 + 저변동 (시총 120M < 500M · 1H 1.5% · 1D 5.1%) -> 일반 단기 11.5% (8.5% 오분류 차단)
        cb, basis = analyzer._compute_adaptive_trailing_callback(
            False, _make_tr_df([1.5] * 20), df_1d=_make_tr_df([5.1] * 20), market_cap_m=120.0
        )
        self.assertEqual(cb, 11.5)
        self.assertIn("일반 단기", basis)

        # 5) 시총 미확인(0.0) + 저변동 -> 안전하게 일반 단기 11.5%
        cb, basis = analyzer._compute_adaptive_trailing_callback(
            False, _make_tr_df([1.5] * 20), df_1d=_make_tr_df([5.1] * 20), market_cap_m=0.0
        )
        self.assertEqual(cb, 11.5)
        self.assertIn("시총 미확인", basis)

        # 6) OHLC 누락(None) + 대형주(2000M) -> 변동 미확인으로 안전하게 11.5%
        cb, basis = analyzer._compute_adaptive_trailing_callback(False, None, df_1d=None, market_cap_m=2000.0)
        self.assertEqual(cb, 11.5)
        self.assertIn("변동 미확인", basis)

        # 7) 대형주 1봉 120% 스파이크 이상치 오염 방어: 13봉 5.1% + 1봉 120% -> Robust ATR ~5.46%(÷3=1.82%<=2.5%) -> 8.5%
        cb, basis = analyzer._compute_adaptive_trailing_callback(
            False, _make_tr_df([1.9] * 20), df_1d=_make_tr_df([5.1] * 13 + [120.0]), market_cap_m=800.0
        )
        self.assertEqual(cb, 8.5)
        self.assertIn("저변동 대형주", basis)

        # 8) 정밀 경계값 검증 (500M / 2.5% 경계 및 2.54% 반올림 표기 무모순)
        cb_eq, _ = analyzer._compute_adaptive_trailing_callback(
            False, _make_tr_df([2.5] * 20), df_1d=_make_tr_df([7.5] * 20), market_cap_m=500.0
        )
        cb_mc_low, _ = analyzer._compute_adaptive_trailing_callback(
            False, _make_tr_df([2.5] * 20), df_1d=_make_tr_df([7.5] * 20), market_cap_m=499.9
        )
        cb_vol_hi, b_vol_hi = analyzer._compute_adaptive_trailing_callback(
            False, _make_tr_df([2.54] * 20), df_1d=_make_tr_df([6.0] * 20), market_cap_m=500.0
        )
        self.assertEqual(cb_eq, 8.5)
        self.assertEqual(cb_mc_low, 11.5)
        self.assertEqual(cb_vol_hi, 11.5)
        self.assertIn("2.54%>2.5%", b_vol_hi)

        # 9) 장기(Track D)는 시총·변동성과 무관하게 항상 18.5%
        for mc_v, d1_v in [(50.0, 12.0), (5000.0, 4.0), (0.0, 8.0)]:
            cb_l, b_l = analyzer._compute_adaptive_trailing_callback(
                True, _make_tr_df([2.0] * 20), df_1d=_make_tr_df([d1_v] * 20), df_4h=_make_tr_df([3.0] * 20), market_cap_m=mc_v
            )
            self.assertEqual(cb_l, 18.5)
            self.assertIn("3단 고정 장기 -> 18.5%", b_l)

    def test_14_three_tier_tracker_and_briefing_e2e(self):
        """[14] 3단 고정 콜백(8.5/11.5/18.5) 실전 종단검증: tracker 비덮어쓰기 + 브리핑 표기 + SL 하한 클램프."""
        t0 = 1_800_050_000
        c_ts = t0 - 1800
        tp_p = {"tp1_min_pct": 8.0, "tp2_min_pct": 14.0, "tp3_min_pct": 21.0}

        # (A) 8.5% 저변동 대형주 & 11.5% 일반 단기 & 18.5% 장기: tracker가 각 콜백을 그대로 보존해 방어선 산출
        cases = [
            ("ALGOUSDT", False, 8.5, 108.0, 112.0, 112.0 * 0.915),
            ("INITUSDT", False, 11.5, 108.0, 115.0, 115.0 * 0.885),
            ("CKBUSDT", True, 18.5, 120.0, 130.0, 130.0 * 0.815),
        ]
        for sym, is_l, cb_val, tp1_v, peak_v, exp_stop in cases:
            item = {
                "created_at": c_ts, "last_checked_ts": c_ts,
                "track_type": "TRACK_D" if is_l else "TRACK_A",
                "is_long_term": is_l,
                "entry_price": 100.0,
                "stop_price": 80.0 if is_l else 94.0,
                "initial_stop_price": 80.0 if is_l else 94.0,
                "sl_pct": 20 if is_l else 6,
                "tps": [tp1_v, tp1_v + 10.0, tp1_v + 20.0],
                "tp_pcts": [tp1_v - 100.0, tp1_v - 90.0, tp1_v - 80.0],
                "max_high_price": 100.0,
                "trailing_callback_pct": cb_val,
            }
            df_post = pd.DataFrame({
                "timestamp": [(c_ts + 900) * 1000],
                "open": [100.0], "high": [peak_v], "low": [99.5], "close": [peak_v - 0.5],
            })
            df_1m = pd.DataFrame({
                "timestamp": [(t0 - 120) * 1000, (t0 - 60) * 1000],
                "open": [peak_v - 0.5, peak_v - 0.3],
                "high": [peak_v, peak_v],
                "low": [peak_v - 1.0, peak_v - 0.8],
                "close": [peak_v - 0.3, peak_v - 0.2],
            })
            with (
                mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
                mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df_post),
                mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m),
            ):
                position_tracker.evaluate_single_tracked_1m(sym, item, t0, tp_p)
            self.assertEqual(item["trailing_callback_pct"], cb_val)
            self.assertAlmostEqual(item["stop_price"], exp_stop, places=2)

        # (B) 하락장 좁은 TP1(+5.5%) + 11.5% 콜백 시 브리핑 발동 방어선이 초기 SL(-6.0%) 아래로 표시되지 않음
        res_tight = {
            "symbol": "BEARUSDT", "base_coin": "BEAR", "track_type": "TRACK_A", "is_long_term": False,
            "macro_regime": "BTC_BEAR_MACRO", "track_title": "⚡ [Track A]", "score": 93,
            "price": 100.0, "change_24h": 4.0, "turnover_m": 10.0, "oi_m": 3.0, "oi_ratio": 30.0,
            "funding_pct": -0.01, "funding_interval_h": 8.0, "funding_8h_pct": -0.01,
            "htf_status": "1H 정배열", "rsi6_15m": 55.0, "kdj_j_15m": 60.0,
            "entry_low": 99.7, "entry_high": 100.15, "stop_price": 94.0, "sl_pct": 6,
            "tps": [105.5, 111.0, 118.0], "tp_pcts": [5.5, 11.0, 18.0],
            "trailing_callback_pct": 11.5,
            "trailing_callback_basis": "일반 단기(시총 120M · 변동 3.1%) -> 11.5%",
            "reasons": ["스퀴즈 돌파"],
        }
        brief_tight = post_templates.build_briefing_message(res_tight, "2026-12-17 00:05 KST")
        self.assertIn("콜백 11.5%", brief_tight)
        self.assertIn("발동 시 방어선 -6.0%", brief_tight)
        self.assertIn("• 콜백 산출 근거: 일반 단기(시총 120M · 변동 3.1%) -> 11.5%", brief_tight)
        self.assertNotIn("11.5%", post_templates.build_x_post_message(res_tight))

    def test_15_top3_win_closed_only_min_3pct_and_zero_fee_deduction(self):
        """[15] 3종 익절 합본 엄격 기준(마감 완료 전용 & 최종 수익률 >= 3.0%) + 0.15% 비용차감 완전 삭제 교차검증."""
        import postmortem

        # (A) 0.15% 비용 차감 삭제 & STRATEGY_PARAMS_JSON 재주입 차단 검증
        self.assertEqual(cfg.ROUNDTRIP_FEE_SLIPPAGE_PCT, 0.0)
        self.assertEqual(position_tracker.FEE_SLIPPAGE_PCT, 0.0)
        self.assertEqual(postmortem.FEE_SLIPPAGE_PCT, 0.0)
        self.assertEqual(weekly_report.FEE_SLIPPAGE_PCT, 0.0)
        cfg.apply_strategy_params_override({"ROUNDTRIP_FEE_SLIPPAGE_PCT": 0.15})
        self.assertEqual(cfg.ROUNDTRIP_FEE_SLIPPAGE_PCT, 0.0)

        # postmortem 손실률 원가 기준 산출 (0.15% 추가 차감 없음)
        self.assertAlmostEqual(
            postmortem._calc_actual_sl_pct({"entry_price": 100.0, "sl_trigger_price": 94.0}),
            -6.0,
            places=2,
        )
        self.assertAlmostEqual(postmortem._calc_actual_sl_pct({"track_type": "TRACK_A", "sl_pct": 6}), -6.0, places=2)

        # weekly_report 실체결가 수익률 산출 (0.15% 차감 없음) + 헤더 '왕복비용 0.15%' 미노출
        ep_raw = {"entry_price": 100.0, "exit_price": 110.0, "trailing_closed": True, "closed_alerted": True, "trailing_mode": "SIMPLE_100"}
        cls_raw = weekly_report.classify_episode_by_actual_flags(ep_raw)
        self.assertAlmostEqual(weekly_report.calc_weighted_realized_pct(ep_raw, cls_raw), 10.0, places=2)

        sent_wk = []
        t_now = 1_800_100_000
        with (
            mock.patch.object(weekly_report.time, "time", return_value=t_now),
            mock.patch.object(weekly_report, "load_merged_state_readonly", return_value={"tracked": {}, "signal_episodes": {}, "sl_history": {}}),
            mock.patch.object(weekly_report, "backfill_in_memory_only"),
            mock.patch.object(weekly_report, "get_scanner_candidates", return_value=([], 0.0, {})),
            mock.patch.object(weekly_report, "send_telegram_weekly", side_effect=lambda txt: sent_wk.append(txt) or True),
        ):
            weekly_report.main()
        self.assertEqual(len(sent_wk), 1)
        self.assertIn("(실체결가 기준)", sent_wk[0])
        self.assertNotIn("0.15%", sent_wk[0])
        self.assertNotIn("왕복비용", sent_wk[0])

        # (B) 익절 4종목 합본 차트 영상 선별: 트레일링 마감 완료 + 진입 후 최고점 PEAK >= 8.0% (초기 SL·미마감·만료·<8% 차단, REDUCED_SL/BE >=8% 허용)
        self.assertEqual(cfg.TOP3_WIN_MIN_PEAK_PCT, 8.0)
        st = {
            "tracked": {},
            "weekly_meta": {},
            "signal_episodes": {
                # 1) 미마감 진행 중(TP2/TP3 돌파 + PEAK +80%여도 미마감이면 절대 제외!)
                f"OPEN1USDT_{t_now - 5000}": {
                    "symbol": "OPEN1USDT", "entry_price": 1.0, "created_at": t_now - 5000,
                    "max_favorable_pct": 80.0, "tp1_hit": True, "tp2_hit": True, "tp3_hit": True, "score": 96,
                },
                # 2) 마감 완료이나 최고점 7.9% (< 8.0% 제외!)
                f"PEAK79USDT_{t_now - 4800}": {
                    "symbol": "PEAK79USDT", "entry_price": 1.0, "exit_price": 1.035,
                    "created_at": t_now - 4800, "closed_at": t_now - 1000,
                    "max_favorable_pct": 7.9, "trailing_closed": True, "closed_alerted": True,
                    "close_type": "PROFIT_LOCK", "realized_weighted_pct": 3.5, "score": 94,
                },
                # 3) 상폐/만료 자동 마감(최고점 12%여도 만료이므로 제외!)
                f"EXP5USDT_{t_now - 4500}": {
                    "symbol": "EXP5USDT", "entry_price": 1.0, "exit_price": 1.05,
                    "created_at": t_now - 4500, "closed_at": t_now - 850,
                    "max_favorable_pct": 12.0, "expired_closed": True, "closed_alerted": True,
                    "realized_weighted_pct": 5.0, "score": 91,
                },
                # 4) 초기 SL 무효화 (최고점 18%여도 초기 SL 무효화이므로 철저 배제!)
                f"INITSLUSDT_{t_now - 4450}": {
                    "symbol": "INITSLUSDT", "entry_price": 1.0, "exit_price": 0.94,
                    "created_at": t_now - 4450, "closed_at": t_now - 820,
                    "max_favorable_pct": 18.0, "sl_alerted": True, "closed_alerted": True,
                    "close_type": "SL", "realized_weighted_pct": -6.0, "score": 92,
                },
                # 5) 트레일링 손실축소이나 최고점 7.5% (< 8.0% 제외!)
                f"RSL75USDT_{t_now - 4420}": {
                    "symbol": "RSL75USDT", "entry_price": 1.0, "exit_price": 0.96,
                    "created_at": t_now - 4420, "closed_at": t_now - 810,
                    "max_favorable_pct": 7.5, "sl_alerted": True, "trailing_reduced_sl": True,
                    "closed_alerted": True, "close_type": "TRAILING_100_REDUCED_SL", "realized_weighted_pct": -4.0, "score": 90,
                },
                # 6) [합격 1] 트레일링 손실축소(약손실 -2.15%)지만 최고점 정확히 +8.0% 경계값 통과!
                f"RSL80USDT_{t_now - 4400}": {
                    "symbol": "RSL80USDT", "entry_price": 1.0, "exit_price": 0.9785,
                    "created_at": t_now - 4400, "closed_at": t_now - 800,
                    "max_favorable_pct": 8.0, "tp1_hit": True, "sl_alerted": True, "trailing_reduced_sl": True,
                    "closed_alerted": True, "close_type": "TRAILING_100_REDUCED_SL", "realized_weighted_pct": -2.15, "score": 92,
                },
                # 7) [합격 2] 본절 마감(BE)이지만 최고점 +11.1% (>= 8.0%) 통과!
                f"BE11USDT_{t_now - 4200}": {
                    "symbol": "BE11USDT", "entry_price": 1.0, "exit_price": 1.0,
                    "created_at": t_now - 4200, "closed_at": t_now - 700,
                    "max_favorable_pct": 11.1, "tp1_hit": True, "be_closed": True, "closed_alerted": True,
                    "close_type": "TRAILING_100_BE", "realized_weighted_pct": 0.0, "score": 91,
                },
            },
        }
        # 합격 종목이 2개뿐이면 3개 미만 -> 빈 리스트 반환 (미마감/<8%/만료/초기SL 절대 채워넣지 않음!)
        p_only2, k_only2 = weekly_report_builder.find_pending_top3_win_batch(st, now_ts=t_now, min_count=3)
        self.assertEqual(p_only2, [])
        self.assertEqual(k_only2, [])

        # 3번째 트레일링 마감(최고점 +24.0%) 추가 시 최고가 순 3종 선정!
        st["signal_episodes"][f"WIN24USDT_{t_now - 3800}"] = {
            "symbol": "WIN24USDT", "entry_price": 1.0, "exit_price": 1.124,
            "created_at": t_now - 3800, "closed_at": t_now - 500,
            "max_favorable_pct": 24.0, "tp1_hit": True, "tp2_hit": True, "trailing_closed": True, "closed_alerted": True,
            "close_type": "TRAILING_100_PROFIT", "realized_weighted_pct": 12.4, "score": 93,
        }
        p_ok3, k_ok3 = weekly_report_builder.find_pending_top3_win_batch(st, now_ts=t_now, min_count=3)
        self.assertEqual([p["symbol"] for p in p_ok3], ["WIN24USDT", "BE11USDT", "RSL80USDT"])
        self.assertEqual(len(k_ok3), 3)
        for bad_sym in ("OPEN1USDT", "PEAK79USDT", "EXP5USDT", "INITSLUSDT", "RSL75USDT"):
            self.assertNotIn(bad_sym, [p["symbol"] for p in p_ok3])


if __name__ == "__main__":
    unittest.main()
