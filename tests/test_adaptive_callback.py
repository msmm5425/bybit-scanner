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
        """[1] 대형 저변동성 $ALGO: 1H 1.9% / 1D 5.1% -> 7.0% 콜백 + TP1(+8.0%) 후 반락 시 +0.29% 순수익 마감."""
        df_1h = _make_tr_df([1.9] * 20)
        df_1d = _make_tr_df([5.1] * 20)
        cb, basis = analyzer._compute_adaptive_trailing_callback(False, df_1h, df_1d=df_1d)
        self.assertEqual(cb, 7.0)
        self.assertIn("1H 1.9%", basis)
        self.assertIn("1D체급 5.1%", basis)
        self.assertIn("-> 7%", basis)

        # TP1(+8.0%) 터치 후 반락 시 7.0% 트레일링 체결(100.44) -> 비용(0.15%) 반영 +0.29% 순수익!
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
        self.assertAlmostEqual(item.get("realized_weighted_pct"), 0.29, places=2)
        self.assertIsNotNone(out.get("pm_win_payload"))
        self.assertTrue(any("-7%" in m for m in out.get("messages", [])))

    def test_02_init_squeeze_volatility_expansion_floor(self):
        """[2] 횡보 스퀴즈 직후 급등주 $INIT: 1H 1.5% / 1D 11.4% -> 1D/3=3.8% 바닥선 작동으로 11.5% 산출."""
        df_1h = _make_tr_df([1.5] * 20)
        df_1d = _make_tr_df([11.4] * 20)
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
        """[4] 신규 상장 df_1d < 5봉: 1H 72봉 p75(3.4%) 바닥선 -> 10.0% + 빈 입력 시 10.0% 폴백."""
        df_1d_short = _make_tr_df([8.0] * 3)
        df_1h_new = _make_tr_df([3.4] * 58 + [1.8] * 14)
        cb, basis = analyzer._compute_adaptive_trailing_callback(False, df_1h_new, df_1d=df_1d_short)
        self.assertEqual(cb, 10.0)
        self.assertIn("신규상장", basis)
        self.assertIn("72h-p75 3.4%", basis)

        cb_empty, basis_empty = analyzer._compute_adaptive_trailing_callback(False, None, df_1d=None)
        self.assertEqual(cb_empty, float(cfg.SHORT_TRAILING_CALLBACK_PCT))
        self.assertIn("기본폴백", basis_empty)

        cb_long_empty, _ = analyzer._compute_adaptive_trailing_callback(True, None, df_1d=None, df_4h=None)
        self.assertEqual(cb_long_empty, float(cfg.LONG_TRAILING_CALLBACK_PCT))

    def test_05_half_percent_step_snap_validation(self):
        """[5] 0.5% 단위 스냅 및 경계(단기 7.0~11.5 / 장기 12.0~18.0) 전수 검증."""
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
        """[6] 장기 Track D 동적 콜백: 대형(5.0%->12.0%), 중형(8.2%->15.0%), 소형급등(11.0%->18.0%)."""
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
        """[10] Feature Flag 1줄 롤백: ENABLE_ADAPTIVE_TRAILING_CALLBACK=False 시 고정 10.0%/15.0% 반환."""
        df_1h = _make_tr_df([1.9] * 20)
        df_1d = _make_tr_df([5.1] * 20)
        with mock.patch.object(cfg, "ENABLE_ADAPTIVE_TRAILING_CALLBACK", False):
            cb_s, b_s = analyzer._compute_adaptive_trailing_callback(False, df_1h, df_1d=df_1d)
            cb_l, b_l = analyzer._compute_adaptive_trailing_callback(True, df_1h, df_1d=df_1d, df_4h=df_1h)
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
        self.assertIn("100% 트레일링 스탑", r_obj["lesson_ko"])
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


if __name__ == "__main__":
    unittest.main()
