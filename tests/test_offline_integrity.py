import importlib
import inspect
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestOfflineIntegrity(unittest.TestCase):
    def test_all_modules_importable(self):
        modules = [
            "config",
            "api",
            "wave_engine",
            "analyzer",
            "position_tracker",
            "state_manager",
            "postmortem",
            "post_templates",
            "video_assets_3d",
            "video_signal",
            "video_replay",
            "notifier",
            "binance_analyzer",
            "weekly_report",
            "track_longterm",
            "copy_master",
            "voice_bull_v2",
            "video_signal_v2",
            "mla_audio_builder",
            "weekly_report_builder",
            "scanner",
        ]
        with mock.patch.dict(os.environ, {"DEMO_OUTPUT_DIR": tempfile.gettempdir()}):
            for mod_name in modules:
                with self.subTest(module=mod_name):
                    mod = importlib.import_module(mod_name)
                    self.assertIsNotNone(mod)

    def test_live_split_state_json_files_consistent(self):
        import config
        import state_manager

        short_path = REPO_ROOT / config.SHORT_STATE_FILE
        long_path = REPO_ROOT / config.LONGTERM_STATE_FILE
        legacy_path = REPO_ROOT / config.STATE_FILE

        self.assertTrue(short_path.exists(), f"{short_path} must exist")
        self.assertTrue(long_path.exists(), f"{long_path} must exist")
        self.assertFalse(legacy_path.exists(), f"legacy {legacy_path} should be retired")

        with short_path.open("r", encoding="utf-8") as f:
            short_data = json.load(f)
        with long_path.open("r", encoding="utf-8") as f:
            long_data = json.load(f)

        expected_sections = ("tracked", "alert_history", "sl_history", "signal_episodes")
        for sec in expected_sections:
            self.assertIsInstance(short_data.get(sec), dict)
            self.assertIsInstance(long_data.get(sec), dict)

        for sec in ("tracked", "signal_episodes", "sl_history"):
            overlap = set(short_data[sec].keys()) & set(long_data[sec].keys())
            self.assertEqual(overlap, set(), f"disjoint keys failed in {sec}: {overlap}")

        for sym, rec in short_data["tracked"].items():
            self.assertFalse(state_manager.is_long_record(rec), f"short tracked leaked long {sym}")
        for sym, rec in long_data["tracked"].items():
            self.assertTrue(state_manager.is_long_record(rec), f"long tracked not long {sym}")

        for ek, rec in short_data["signal_episodes"].items():
            self.assertFalse(state_manager.is_long_record(rec), f"short episode leaked long {ek}")
        for ek, rec in long_data["signal_episodes"].items():
            self.assertTrue(state_manager.is_long_record(rec), f"long episode not long {ek}")

    def test_split_compact_and_roundtrip_readers(self):
        import binance_analyzer
        import state_manager
        import weekly_report

        now_ts = 1_800_000_000
        old_closed_ts = now_ts - (9 * 86400)
        fresh_ts = now_ts - 3600

        raw_state = {
            "tracked": {
                "SHORTACTUSDT": {
                    "symbol": "SHORTACTUSDT",
                    "created_at": fresh_ts,
                    "track_type": "TRACK_A",
                    "is_long_term": False,
                    "score": 91,
                    "entry_price": 1.25,
                    "initial_stop_price": 1.175,
                    "stop_price": 1.175,
                    "sl_pct": 6,
                    "tps": [1.35, 1.44, 1.54],
                    "tp_pcts": [8.0, 15.2, 23.2],
                    "max_high_price": 1.36,
                    "max_favorable_pct": 8.8,
                    "tp1_hit": True,
                    "tp2_hit": False,
                    "x_hook_ko": "단기 활성 훅",
                    "reasons": ["활성 근거 1"],
                    "oi_m": 0.0,
                },
                "LONGACTUSDT": {
                    "symbol": "LONGACTUSDT",
                    "created_at": now_ts - (12 * 86400),
                    "track_type": "TRACK_D",
                    "is_long_term": True,
                    "sub_strategy": "D3",
                    "score": 93,
                    "entry_price": 0.50,
                    "initial_stop_price": 0.40,
                    "stop_price": 0.40,
                    "sl_pct": 20,
                    "tps": [0.65, 0.85, 1.10],
                    "tp_pcts": [30.0, 70.0, 120.0],
                    "max_high_price": 0.66,
                    "max_favorable_pct": 32.0,
                    "tp1_hit": True,
                    "tp2_armed_ts_ms": 0,
                    "x_hook_ko": "장기 활성 훅",
                    "reasons": ["장기 근거"],
                },
            },
            "alert_history": {
                "SHORTACTUSDT": fresh_ts,
                "LONGACTUSDT": now_ts - 1800,
            },
            "sl_history": {
                f"SHORTSL_{old_closed_ts}": {
                    "symbol": "SHORTSL",
                    "track_type": "TRACK_A",
                    "created_at": old_closed_ts,
                    "sl_at": old_closed_ts + 1200,
                },
                f"LONGSL_{old_closed_ts}": {
                    "symbol": "LONGSL",
                    "track_type": "TRACK_D",
                    "is_long_term": True,
                    "created_at": old_closed_ts,
                    "sl_at": old_closed_ts + 3600,
                },
            },
            "signal_episodes": {
                f"SHORTACTUSDT_{fresh_ts}": {
                    "symbol": "SHORTACTUSDT",
                    "created_at": fresh_ts,
                    "track_type": "TRACK_A",
                    "score": 91,
                    "entry_price": 1.25,
                    "initial_stop_price": 1.175,
                    "stop_price": 1.175,
                    "sl_pct": 6,
                    "tps": [1.35, 1.44, 1.54],
                    "max_high_price": 1.36,
                    "max_favorable_pct": 8.8,
                    "tp1_hit": True,
                    "x_hook_ko": "단기 활성 훅",
                    "reasons": ["활성 근거 1"],
                },
                f"LONGACTUSDT_{now_ts - (12 * 86400)}": {
                    "symbol": "LONGACTUSDT",
                    "created_at": now_ts - (12 * 86400),
                    "track_type": "TRACK_D",
                    "is_long_term": True,
                    "score": 93,
                    "entry_price": 0.50,
                    "max_high_price": 0.66,
                    "max_favorable_pct": 32.0,
                    "tp1_hit": True,
                },
                # Closed >7d old short/long episodes (UI trim check)
                f"OLDA_{old_closed_ts}": {
                    "symbol": "OLDA",
                    "created_at": old_closed_ts,
                    "track_type": "TRACK_A",
                    "score": 90,
                    "entry_price": 2.0,
                    "exit_price": 2.4,
                    "max_high_price": 2.45,
                    "max_favorable_pct": 22.5,
                    "realized_weighted_pct": 19.85,
                    "tp3_completed": True,
                    "closed_alerted": True,
                    "tp3_at": old_closed_ts + 7200,
                    "x_hook_ko": "trimmed hook",
                    "x_hook_jp": "trimmed jp",
                    "x_hook_en": "trimmed en",
                    "reasons": ["trimmed reason"],
                    "entry_low": 1.99,
                    "entry_high": 2.01,
                    "swing_high_line": 2.2,
                },
                f"OLDB_{old_closed_ts - 10}": {
                    "symbol": "OLDB",
                    "created_at": old_closed_ts - 10,
                    "track_type": "TRACK_B",
                    "score": 89,
                    "entry_price": 3.0,
                    "max_high_price": 3.1,
                    "max_favorable_pct": 3.3,
                    "sl_alerted": True,
                    "closed_alerted": True,
                    "sl_at": old_closed_ts + 600,
                    "x_hook_ko": "trimmed hook B",
                    "reasons": ["trimmed reason B"],
                },
                f"OLDC_{old_closed_ts - 20}": {
                    "symbol": "OLDC",
                    "created_at": old_closed_ts - 20,
                    "track_type": "TRACK_C",
                    "score": 88,
                    "entry_price": 4.0,
                    "max_high_price": 4.5,
                    "max_favorable_pct": 12.5,
                    "sl_alerted": True,
                    "closed_alerted": True,
                    "sl_at": old_closed_ts + 900,
                    "x_hook_ko": "trimmed hook C",
                    "reasons": ["trimmed reason C"],
                },
                f"OLDD_{old_closed_ts - 30}": {
                    "symbol": "OLDD",
                    "created_at": old_closed_ts - 30,
                    "track_type": "TRACK_D",
                    "is_long_term": True,
                    "score": 92,
                    "entry_price": 5.0,
                    "exit_price": 7.5,
                    "max_high_price": 7.8,
                    "max_favorable_pct": 56.0,
                    "realized_weighted_pct": 49.85,
                    "tp3_completed": True,
                    "closed_alerted": True,
                    "tp3_at": old_closed_ts + 86400,
                    "x_hook_ko": "should trim long >7d closed",
                    "reasons": ["trimmed long reason"],
                },
            },
            "oi_snapshot": {"SHORTACTUSDT": [[now_ts, 1.25, 10.0]]},
            "_pruned_tracked": {},
        }

        short_s, long_s = state_manager.split_and_compact_state(raw_state, now_ts=now_ts)

        self.assertEqual(set(short_s["tracked"].keys()), {"SHORTACTUSDT"})
        self.assertEqual(set(long_s["tracked"].keys()), {"LONGACTUSDT"})
        self.assertIn(f"OLDD_{old_closed_ts - 30}", long_s["signal_episodes"])
        self.assertNotIn("tp2_hit", short_s["tracked"]["SHORTACTUSDT"])
        self.assertNotIn("oi_m", short_s["tracked"]["SHORTACTUSDT"])
        # Active and top-3 newest protected; older closed >7d trimmed cleanly while metrics stay intact
        self.assertIn("x_hook_ko", short_s["signal_episodes"][f"SHORTACTUSDT_{fresh_ts}"])
        old_c = short_s["signal_episodes"][f"OLDC_{old_closed_ts - 20}"]
        self.assertNotIn("x_hook_ko", old_c)
        self.assertNotIn("reasons", old_c)
        self.assertEqual(old_c["entry_price"], 4.0)
        self.assertTrue(old_c["sl_alerted"])
        old_d = long_s["signal_episodes"][f"OLDD_{old_closed_ts - 30}"]
        self.assertNotIn("reasons", old_d)
        self.assertEqual(old_d["realized_weighted_pct"], 49.85)

        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "bot_state_short.json")
            lp = os.path.join(td, "bot_state_long.json")
            cache_p = os.path.join(td, "runtime_cache.json")
            read_list = [sp, lp, cache_p]

            with (
                mock.patch.object(state_manager, "SHORT_STATE_FILE", sp),
                mock.patch.object(state_manager, "LONGTERM_STATE_FILE", lp),
                mock.patch.object(state_manager, "LOCAL_RUNTIME_CACHE", cache_p),
                mock.patch.object(state_manager, "READ_STATE_FILES", read_list),
                mock.patch.object(binance_analyzer, "STATE_CANDIDATE_FILES", [sp, lp]),
                mock.patch.object(weekly_report, "STATE_CANDIDATE_FILES", [sp, lp]),
            ):
                state_manager.save_state(raw_state)
                reloaded = state_manager.load_state()
                anz_loaded = binance_analyzer.load_merged_state()
                wk_loaded = weekly_report.load_merged_state_readonly()

            for loaded in (reloaded, anz_loaded, wk_loaded):
                self.assertEqual(set(loaded["tracked"].keys()), {"SHORTACTUSDT", "LONGACTUSDT"})
                self.assertEqual(len(loaded["signal_episodes"]), 6)
                self.assertEqual(len(loaded["sl_history"]), 2)
                self.assertEqual(loaded["signal_episodes"][f"OLDD_{old_closed_ts - 30}"]["realized_weighted_pct"], 49.85)

    def test_apply_state_cleanup_short_16d_long_365d(self):
        import state_manager

        self.assertEqual(state_manager.EPISODE_RETENTION_SEC, 16 * 86400)
        self.assertEqual(state_manager.SHORT_TRACK_MAX_AGE_SEC, 30 * 86400)

        now_ts = 1_800_000_000
        s = {
            "tracked": {
                "KEEPNEWUSDT": {"symbol": "KEEPNEWUSDT", "created_at": now_ts - 17 * 86400, "track_type": "TRACK_A"},
            },
            "alert_history": {},
            "sl_history": {},
            "signal_episodes": {
                f"KEEPNEWUSDT_{now_ts - 17 * 86400}": {
                    "symbol": "KEEPNEWUSDT", "created_at": now_ts - 17 * 86400, "track_type": "TRACK_A",
                },
                "KEEP15D_1": {
                    "symbol": "KEEP15D", "created_at": now_ts - 15 * 86400, "track_type": "TRACK_A", "sl_alerted": True,
                },
                "DROP17D_1": {
                    "symbol": "DROP17D", "created_at": now_ts - 17 * 86400, "track_type": "TRACK_A", "sl_alerted": True,
                },
                "KEEPLONG200D_1": {
                    "symbol": "KEEPLONG200D", "created_at": now_ts - 200 * 86400, "track_type": "TRACK_D", "is_long_term": True, "tp3_completed": True,
                },
                "DROPLONG370D_1": {
                    "symbol": "DROPLONG370D", "created_at": now_ts - 370 * 86400, "track_type": "TRACK_D", "is_long_term": True, "tp3_completed": True,
                },
            },
            "_pruned_tracked": {},
        }
        state_manager._apply_state_cleanup(s, now_ts)
        eps = s["signal_episodes"]
        self.assertIn(f"KEEPNEWUSDT_{now_ts - 17 * 86400}", eps)
        self.assertIn("KEEP15D_1", eps)
        self.assertNotIn("DROP17D_1", eps)
        self.assertIn("KEEPLONG200D_1", eps)
        self.assertNotIn("DROPLONG370D_1", eps)

    def test_should_sync_long_state_heartbeat_and_real_diff(self):
        import state_manager

        now_ts = 1_800_000_000
        base = {
            "tracked": {
                "ABCUSDT": {
                    "symbol": "ABCUSDT",
                    "created_at": now_ts - 86400,
                    "track_type": "TRACK_D",
                    "is_long_term": True,
                    "max_high_price": 1.2,
                    "hold_minutes": 1440,
                    "last_checked_ts": now_ts - 300,
                }
            },
            "alert_history": {},
            "sl_history": {},
            "signal_episodes": {
                f"ABCUSDT_{now_ts - 86400}": {
                    "symbol": "ABCUSDT",
                    "created_at": now_ts - 86400,
                    "track_type": "TRACK_D",
                    "is_long_term": True,
                    "max_high_price": 1.2,
                    "hold_minutes": 1440,
                    "last_checked_ts": now_ts - 300,
                }
            },
        }
        tick_only = json.loads(json.dumps(base))
        tick_only["tracked"]["ABCUSDT"]["last_checked_ts"] = now_ts
        tick_only["tracked"]["ABCUSDT"]["hold_minutes"] = 1445
        tick_only["signal_episodes"][f"ABCUSDT_{now_ts - 86400}"]["last_checked_ts"] = now_ts
        tick_only["signal_episodes"][f"ABCUSDT_{now_ts - 86400}"]["hold_minutes"] = 1445

        self.assertFalse(state_manager._should_sync_long_state(tick_only, base, now_ts))

        hb_expired = json.loads(json.dumps(tick_only))
        self.assertTrue(
            state_manager._should_sync_long_state(
                hb_expired, base, now_ts + state_manager.LONG_HEARTBEAT_SYNC_SEC
            )
        )

        price_changed = json.loads(json.dumps(tick_only))
        price_changed["tracked"]["ABCUSDT"]["max_high_price"] = 1.35
        self.assertTrue(state_manager._should_sync_long_state(price_changed, base, now_ts))

    def test_wave_engine_max_bonus_and_analyzer_clip_5(self):
        import analyzer
        import wave_engine

        # Construct series with fresh 15m zero/golden cross and bullish 1H alignment
        c15 = [100.0] * 35 + [98.0, 96.0, 95.0, 96.5, 99.0, 102.5, 106.0]
        df_15m = pd.DataFrame({"close": c15})
        c1h = [100.0] * 25 + [101.0 + i * 1.2 for i in range(15)]
        df_1h = pd.DataFrame({"close": c1h})

        wb, _ = wave_engine.evaluate_wave_bonus(df_15m, df_1h)
        self.assertEqual(wb, 5)
        src = inspect.getsource(analyzer.analyze_symbol)
        self.assertIn("np.clip(int(wb), -3, 5)", src)
        self.assertNotIn("np.clip(int(wb), -3, 2)", src)

    def test_binance_fapi_circuit_breaker_tolerates_single_error(self):
        import api

        api._set_binance_fapi_blocked(False)
        try:
            with (
                mock.patch.object(api.requests, "get", side_effect=RuntimeError("timeout")),
                mock.patch.object(api, "_fetch_json_via_proxy", return_value={"ok": "proxy"}),
            ):
                res1 = api._fetch_binance_fapi_json("/fapi/v1/time")
                self.assertEqual(res1, {"ok": "proxy"})
                self.assertFalse(api._is_binance_fapi_blocked())

            resp_451 = mock.Mock(status_code=451)
            with (
                mock.patch.object(api.requests, "get", return_value=resp_451),
                mock.patch.object(api, "_fetch_json_via_proxy", return_value=None),
            ):
                api._fetch_binance_fapi_json("/fapi/v1/time")
                self.assertTrue(api._is_binance_fapi_blocked())

            resp_200 = mock.Mock(status_code=200)
            resp_200.json.return_value = {"serverTime": 1}
            api._set_binance_fapi_blocked(False)
            with mock.patch.object(api.requests, "get", return_value=resp_200):
                self.assertEqual(api._fetch_binance_fapi_json("/fapi/v1/time"), {"serverTime": 1})
                self.assertEqual(api._BINANCE_FAPI_BLOCK_HITS, 0)
        finally:
            api._set_binance_fapi_blocked(False)

    def test_position_tracker_skips_1m_when_long_1h_fresh(self):
        import position_tracker

        now_ts = 1_800_000_000
        now_ms = now_ts * 1000
        df_1h = pd.DataFrame({
            "timestamp": [now_ms - 7200000, now_ms - 3600000, now_ms - 1800000],
            "open": [1.00, 1.01, 1.02],
            "high": [1.03, 1.04, 1.05],
            "low": [0.99, 1.00, 1.01],
            "close": [1.01, 1.02, 1.03],
            "volume": [100.0, 110.0, 120.0],
        })
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 14.0, "tp3_min_pct": 21.0}

        long_item = {
            "symbol": "TESTUSDT",
            "track_type": "TRACK_D",
            "is_long_term": True,
            "entry_price": 1.00,
            "initial_stop_price": 0.80,
            "stop_price": 0.80,
            "sl_pct": 20,
            "tps": [1.15, 1.35, 1.65],
            "created_at": now_ts - 7200,
            "last_checked_ts": now_ts - 300,
            "max_high_price": 1.02,
        }
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_1h),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines") as m_1m,
        ):
            position_tracker.evaluate_single_tracked_1m("TESTUSDT", long_item, now_ts, tp_params)
            self.assertEqual(m_1m.call_count, 0)

        short_item = dict(long_item, track_type="TRACK_A", is_long_term=False, sl_pct=6, initial_stop_price=0.94, stop_price=0.94)
        df_15m = pd.DataFrame({
            "timestamp": [now_ms - 1800000, now_ms - 900000],
            "open": [1.00, 1.01],
            "high": [1.02, 1.03],
            "low": [0.99, 1.00],
            "close": [1.01, 1.02],
            "volume": [100.0, 110.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_15m),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_15m) as m_1m_short,
        ):
            position_tracker.evaluate_single_tracked_1m("TESTUSDT", short_item, now_ts, tp_params)
            self.assertGreaterEqual(m_1m_short.call_count, 1)

    def test_video_error_tls_and_parallel_dispatch(self):
        import notifier
        import scanner
        import video_replay
        import video_signal

        barrier = threading.Barrier(2)
        results = {}

        def _worker(tag):
            video_signal._set_signal_video_error(f"sig_{tag}")
            video_replay._set_replay_video_error(f"rep_{tag}")
            notifier._set_video_error(f"not_{tag}")
            barrier.wait(timeout=3.0)
            results[tag] = (
                video_signal.get_signal_video_error(),
                video_replay.get_replay_video_error(),
                notifier.get_last_video_error(),
            )

        t1 = threading.Thread(target=_worker, args=("kr_jp",))
        t2 = threading.Thread(target=_worker, args=("en",))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        self.assertEqual(results["kr_jp"], ("sig_kr_jp", "rep_kr_jp", "not_kr_jp"))
        self.assertEqual(results["en"], ("sig_en", "rep_en", "not_en"))

        rendered_langs = []
        sent_files = []
        lock = threading.Lock()

        def fake_sig_vid(res_payload, lang="kr_jp"):
            with lock:
                rendered_langs.append(lang)
            return {"video": f"bytes_{lang}".encode(), "width": 1080, "height": 1440, "duration": 24}

        def fake_send_vid(v_bytes, caption_text="", reply_markup=None, filename="", **kwargs):
            with lock:
                sent_files.append(filename)
            return True

        sample_res = {"symbol": "ABCUSDT", "base_coin": "ABC", "price": 1.0, "score": 90}
        with (
            mock.patch.object(scanner.cfg, "USE_SIGNAL_VIDEO_V2", False),
            mock.patch.object(scanner, "generate_signal_chart_video_bytes", side_effect=fake_sig_vid),
            mock.patch.object(scanner, "send_telegram_video_with_caption", side_effect=fake_send_vid),
            mock.patch.object(scanner, "send_telegram_reliable", return_value=True),
            mock.patch.object(scanner, "build_x_post_message", return_value="msg"),
            mock.patch.object(scanner, "build_x_intent_reply_markup", return_value={}),
            mock.patch.object(scanner, "build_rumble_signal_post_message", return_value="<b>en</b>"),
        ):
            scanner._send_signal_media_and_forms(sample_res, is_test=True)

        self.assertEqual(set(rendered_langs), {"kr_jp", "en"})
        self.assertEqual(sent_files, ["abc_bcs_signal_x_krjp.mp4", "abc_bcs_signal_rumble_en.mp4"])

    def test_playwright_pin_and_preview_dynamic_precision(self):
        vs_txt = (REPO_ROOT / "video_signal.py").read_text(encoding="utf-8")
        req_txt = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
        v2_txt = (REPO_ROOT / "video_signal_v2.py").read_text(encoding="utf-8")

        self.assertIn("playwright==1.49.1", vs_txt)
        self.assertIn("playwright==1.49.1", req_txt)
        self.assertIn("round_price_sig", v2_txt)

    def test_updated_subtitles_timeline_and_green_box(self):
        import config
        import position_tracker
        import post_templates
        import video_replay
        import video_signal

        # 1. post_templates copy + JP/EN alignment
        self.assertIn("단순 스캐너 데이터 결과값의 시물레이션", post_templates.VIDEO_FOOTER_NFA_KR)
        self.assertIn("Simulation", post_templates.VIDEO_FOOTER_NFA_EN)

        op_kr = post_templates._unified_opening_spec("kr_jp")
        op_en = post_templates._unified_opening_spec("en")
        self.assertIn("결과값 시물레이션", op_kr["l2"])
        self.assertIn("結果シミュレーション", op_kr["sub"])
        self.assertIn("Output Simulation", op_en["l2"])

        hk_sig_kr = post_templates._unified_hook_spec("BTC", is_profit=False, lang="kr_jp")
        hk_prof_kr = post_templates._unified_hook_spec("BTC", is_profit=True, lang="kr_jp")
        hk_prof_en = post_templates._unified_hook_spec("BTC", is_profit=True, lang="en")
        self.assertEqual(hk_sig_kr["l2"], "$BTC 감지되었습니다!")
        self.assertEqual(hk_prof_kr["l2"], "$BTC 감지 완료!")
        self.assertEqual(hk_prof_en["l2"], "$BTC detection complete!")
        self.assertIn("検出完了", hk_sig_kr["sub"])
        self.assertIn("検出完了", hk_prof_kr["sub"])

        fl_kr = post_templates._unified_follow_spec("kr_jp")
        fl_en = post_templates._unified_follow_spec("en")
        self.assertEqual(fl_kr["l1"], "팔로우 하시면 실시간 알림을 받을 수 있습니다! 🔔")
        self.assertEqual(fl_en["l1"], "Follow to receive real-time alerts! 🔔")

        x_msg = post_templates.build_x_post_message({"symbol": "ABCUSDT", "base_coin": "ABC", "is_long_term": True, "price": 1.0, "stop_price": 0.8})
        self.assertIn("【장기전략포착】", x_msg)

        # 2. video_signal & video_replay narration timeline (2s thumb + 2s pre-detect AI HUD)
        with tempfile.TemporaryDirectory() as td:
            sample = {"symbol": "ABCUSDT", "base_coin": "ABC", "price": 1.0, "x_hook_ko": "테스트 훅", "x_hook_jp": "テストフック", "x_hook_en": "test hook"}
            with (
                mock.patch.object(video_signal, "synth_voice_segment", return_value=(False, "skip")),
                mock.patch.object(video_replay, "synth_voice_segment", return_value=(False, "skip")),
            ):
                sig_kr = video_signal._build_signal_video_narration(sample, 1.08, 1.15, 1.22, 8.0, 15.0, 22.0, td, lang="kr_jp")
                sig_en = video_signal._build_signal_video_narration(sample, 1.08, 1.15, 1.22, 8.0, 15.0, 22.0, td, lang="en")
                rep_kr = video_replay._build_profit_narration_plan(sample, 1.0, 22.5, 1_800_000_000, td, lang="kr_jp")[0]
                rep_en = video_replay._build_profit_narration_plan(sample, 1.0, 22.5, 1_800_000_000, td, lang="en")[0]

            self.assertEqual(sig_kr["candle_start_sec"], 2.0)
            self.assertGreater(sig_kr["ai_start_sec"], sig_kr["candle_start_sec"])
            self.assertLess(sig_kr["ai_end_sec"], sig_kr["arrow_start_sec"])
            self.assertEqual(round(sig_kr["ai_end_sec"] - sig_kr["ai_start_sec"], 3), 2.0)
            self.assertGreater(sig_en["ai_start_sec"], sig_en["candle_start_sec"])
            self.assertLess(sig_en["ai_end_sec"], sig_en["arrow_start_sec"])
            self.assertEqual(round(sig_en["ai_end_sec"] - sig_en["ai_start_sec"], 3), 2.0)
            self.assertEqual(sig_kr["segments"][-1]["l2"], "위 전략사유로 검색기에 감지되었습니다 🎯")
            self.assertIn("strategy reason above", sig_en["segments"][-1]["l2"])

            self.assertEqual(rep_kr["play_start_sec"], 4.0)
            self.assertEqual(rep_kr["ai_start_sec"], 2.0)
            self.assertEqual(rep_kr["ai_end_sec"], 4.0)
            self.assertEqual(rep_kr["segments"][2]["l2"], "차트 확인중❤️")
            self.assertIn("チャート確認中", rep_kr["segments"][2]["sub"])
            self.assertEqual(rep_en["segments"][2]["l2"], "Checking the chart ❤️")

            tts_kr_texts = []
            tts_en_texts = []
            with mock.patch.object(
                video_replay,
                "synth_voice_segment",
                side_effect=lambda txt, *a, **kw: (tts_kr_texts.append(txt) or True, ""),
            ):
                video_replay._build_profit_narration_plan(sample, 1.0, 22.5, 1_800_000_000, td, lang="kr_jp")
            with mock.patch.object(
                video_replay,
                "synth_voice_segment",
                side_effect=lambda txt, *a, **kw: (tts_en_texts.append(txt) or True, ""),
            ):
                video_replay._build_profit_narration_plan(sample, 1.0, 22.5, 1_800_000_000, td, lang="en")
            self.assertIn("チャート確認中", tts_kr_texts[2])
            self.assertIn("Checking the chart", tts_en_texts[2])

        # 3. Visual layout invariants (2s thumb, green % box on signal, no measure box on replay, red zone legend, tracker copy)
        vs_txt = (REPO_ROOT / "video_signal.py").read_text(encoding="utf-8")
        vr_txt = (REPO_ROOT / "video_replay.py").read_text(encoding="utf-8")
        pt_txt = (REPO_ROOT / "position_tracker.py").read_text(encoding="utf-8")
        self.assertIn("const isThumb = (t < 2.0);", vs_txt)
        self.assertIn("const isAIHold = (t >= C.aiStart && t < C.aiEnd);", vs_txt)
        self.assertIn("const isPostAI = (t >= C.aiEnd && t < C.arrowStart);", vs_txt)
        self.assertIn("showIdx = freezeIdx; frac = 1.0; animateTip = false;", vs_txt)
        self.assertIn("const isThumb = (t < 2.0);", vr_txt)
        self.assertIn("renderAIIntroOverlay(t, C.aiStart, C.aiEnd);", vs_txt)
        self.assertIn("renderAIIntroOverlay(t, C.aiStart, C.aiEnd);", vr_txt)
        self.assertIn("rgba(16,185,129,0.92)", vs_txt)
        self.assertIn("elMBox.style.left = pairLeft.toFixed(1) + 'px';", vs_txt)
        self.assertIn("elTag3.style.left = (pairLeft + mBoxW + pairGap).toFixed(1) + 'px';", vs_txt)
        self.assertNotIn('id="measure-box"', vr_txt)
        self.assertNotIn(".tv-measure-box", vr_txt)
        self.assertIn('<span style="color:#ef5350">__ZONE_LBL__</span>', vs_txt)
        self.assertIn('<span style="color:#ef5350">__ZONE_LBL__</span>', vr_txt)
        self.assertNotIn('<span style="color:#10b981">__ZONE_LBL__</span>', vs_txt)
        self.assertNotIn('<span style="color:#10b981">__ZONE_LBL__</span>', vr_txt)
        self.assertIn("[100% 최종 익절 완료]", pt_txt)
        self.assertNotIn("[100% 전량 수익 익절 완료]", pt_txt)
        self.assertIn("[3차 저항선(TP3) 도달!]", pt_txt)
        self.assertIn("[3차 익절(비중 {tp3_w_pct}%)]", pt_txt)
        self.assertEqual(config.SHORT_TP3_PARTIAL_WEIGHT, 0.35)
        self.assertEqual(config.LONG_TP3_PARTIAL_WEIGHT, 0.35)
        self.assertIn("[최종 수익률(결과값)]", pt_txt)
        self.assertIn("포착금액", pt_txt)
        self.assertIn("포착 후 최고", pt_txt)

    def test_bear_defense_config_and_postmortem_circuit_breaker(self):
        import config
        import postmortem

        self.assertEqual(config.LONGTERM_AFTER_SL_COOLDOWN_SEC, 7 * 86400)
        self.assertEqual(config.LONGTERM_AFTER_TP_COOLDOWN_SEC, 72 * 3600)
        self.assertEqual(config.LONGTERM_SAME_SYMBOL_COOLDOWN_SEC, 14 * 86400)
        self.assertGreater(config.MIN_SHORT_OI_RATIO_PCT, 0.0)
        self.assertGreater(config.MAX_SPREAD_PCT, 0.0)
        self.assertLess(config.ALT_BLEED_BREADTH_PCT, config.ALT_BULL_BREADTH_PCT)

        bear_p = config.REGIME_POLICY["BTC_BEAR_MACRO"]
        neu_p = config.REGIME_POLICY["BTC_NEUTRAL_MACRO"]
        bull_p = config.REGIME_POLICY["BTC_BULL_MACRO"]
        self.assertEqual(bear_p["allowed_d_subs"], ("D2", "D4", "D5", "D6"))
        self.assertEqual(bear_p["max_active_short"], 20)
        self.assertEqual(neu_p["max_active_short"], 20)
        self.assertEqual(bull_p["max_active_short"], 20)
        self.assertEqual(bear_p["max_active_long"], 8)
        self.assertEqual(neu_p["max_active_long"], 8)
        self.assertEqual(bull_p["max_active_long"], 8)
        self.assertLessEqual(bear_p["short_cut"], neu_p["short_cut"])
        self.assertGreaterEqual(neu_p["short_cut"], bull_p["short_cut"])
        self.assertTrue(bear_p["allow_track_b_first_break"])
        self.assertEqual(neu_p["allowed_d_subs"], ("D2", "D4", "D5", "D6"))
        self.assertTrue(neu_p["allow_track_b_first_break"])
        self.assertEqual(bull_p["allowed_d_subs"], ("D1", "D2", "D3", "D4", "D5", "D6"))
        self.assertGreater(bull_p["short_tp3_trail_drop"], neu_p["short_tp3_trail_drop"])
        self.assertGreater(bull_p["long_tp3_trail_drop"], neu_p["long_tp3_trail_drop"])

        self.assertEqual(postmortem.MAX_PENALTY_CAP, 12)

        now_ts = 1_800_000_000
        losses_5 = [
            {
                "id": f"H{i}_{now_ts}",
                "symbol": f"H{i}USDT",
                "created_at": now_ts - 7200 - i,
                "track_type": "TRACK_H",
                "engine_ver": "v3",
                "sl_at": now_ts - 3600 * i,
                "kst_block": "18-21",
            }
            for i in range(1, 6)
        ]
        # 서킷브레이커 비활성화 & 취약 시간대(weak_session) 감점 완전 삭제 검증
        with (
            mock.patch.object(postmortem.time, "time", return_value=now_ts),
            mock.patch.object(postmortem, "_load_db_unlocked", return_value={"records": losses_5, "wins": []}),
        ):
            self.assertFalse(postmortem.is_track_circuit_broken("TRACK_H"))
            tox = postmortem._compute_toxic_patterns(losses_5, [], now_ts)
            self.assertNotIn("weak_session", tox)
            pen = postmortem.get_setup_penalty("NEWUSDT", "TRACK_H", 55.0, 2.5, extra_meta={"kst_block": "18-21"})
            self.assertEqual(pen, 0)

        # 주봉·일봉 역배열/30일 신저가 차단·감점 삭제 + 상위 프레임 바닥 반등 가점 검증
        import track_longterm
        import analyzer
        df1d_rebound = pd.DataFrame({
            "open": [10.0 - i * 0.2 for i in range(34)] + [3.0],
            "high": [10.2 - i * 0.2 for i in range(34)] + [3.5],
            "low": [9.8 - i * 0.2 for i in range(34)] + [2.9],
            "close": [9.9 - i * 0.2 for i in range(34)] + [3.45],
            "volume": [1000.0] * 34 + [2500.0],
        })
        df1w_down = pd.DataFrame({
            "open": [12.0, 10.0, 8.0, 5.0, 3.6],
            "high": [12.5, 10.2, 8.2, 5.2, 3.7],
            "low": [9.5, 7.5, 4.8, 3.1, 2.9],
            "close": [10.0, 8.0, 5.0, 3.5, 3.45],
            "volume": [5000.0] * 5,
        })
        mtf_short = track_longterm._evaluate_weekly_daily_pro_filter(3.45, df1d_rebound, df1w_down, mode="SHORT", track_type="TRACK_B")
        self.assertTrue(mtf_short["allow"])
        self.assertGreaterEqual(mtf_short["score_adj"], 2)
        mtf_long = track_longterm._evaluate_weekly_daily_pro_filter(3.45, df1d_rebound, df1w_down, mode="LONG", track_type="TRACK_D", sub_strategy="D2")
        self.assertTrue(mtf_long["allow"])
        self.assertGreaterEqual(mtf_long["score_adj"], 0)
        self.assertEqual(analyzer._get_session_adjustment(), (0, ""))
        self.assertIn("trim_unclosed_candle(df_5m", inspect.getsource(analyzer._check_5m_mss_trigger))
        self.assertIn("trim_unclosed_candle(df_15m", inspect.getsource(analyzer.analyze_symbol))
        self.assertNotIn("trim_unclosed_candle(df_1h", inspect.getsource(analyzer.analyze_symbol))

        # 주봉 설거지(weekly_blowoff_top) 차단 복원 검증
        df1w_blowoff = pd.DataFrame({
            "open": [10.0, 10.2, 10.4, 10.6, 12.8],
            "high": [10.4, 10.6, 10.8, 11.0, 16.0],
            "low": [9.8, 10.0, 10.2, 10.4, 12.0],
            "close": [10.2, 10.4, 10.6, 10.8, 12.2],
            "volume": [1000.0, 1000.0, 1000.0, 1000.0, 5000.0],
        })
        self.assertFalse(track_longterm._evaluate_weekly_daily_pro_filter(12.2, df1d_rebound, df1w_blowoff, mode="SHORT")["allow"])
        self.assertFalse(track_longterm._evaluate_weekly_daily_pro_filter(12.2, df1d_rebound, df1w_blowoff, mode="LONG")["allow"])

        # BTC_BEAR_MACRO 보수적 TP(0.78x) 검증
        df15_tp = pd.DataFrame({
            "high": [101.0] * 100, "low": [99.0] * 100, "close": [100.0] * 100,
        })
        df1h_tp = pd.DataFrame({
            "high": [102.0] * 80, "low": [98.0] * 80, "close": [100.0] * 80,
        })
        _, pcts_norm, _ = analyzer._calculate_resistance_based_tps(100.0, df15_tp, df1h_tp, conservative_scale=1.0)
        _, pcts_bear, _ = analyzer._calculate_resistance_based_tps(100.0, df15_tp, df1h_tp, conservative_scale=0.78)
        self.assertLess(pcts_bear[0], pcts_norm[0])
        self.assertLess(pcts_bear[2], pcts_norm[2])
        self.assertGreaterEqual(pcts_bear[0], 4.8)

        # BTC_BEAR_MACRO 유지 중 재약화 시 타이트 익절 보호 가동 vs 상승장/중립장 전환 시 자동 해제 검증
        import position_tracker
        t_now = 1_800_005_000
        c_ts = t_now - 3600
        df1m_up = pd.DataFrame({
            "timestamp": [(t_now - 120) * 1000, (t_now - 60) * 1000],
            "open": [103.5, 104.0], "high": [104.5, 104.5], "low": [103.2, 103.8], "close": [104.0, 104.0],
        })
        df15_up = pd.DataFrame({
            "timestamp": [(c_ts + 900) * 1000, (c_ts + 1800) * 1000],
            "open": [100.5, 102.0], "high": [103.0, 104.5], "low": [100.2, 101.8], "close": [102.0, 104.0],
        })
        tp_p = {"tp1_min_pct": 6.5, "tp2_min_pct": 12.0, "tp3_min_pct": 19.5}
        base_item = {
            "created_at": c_ts, "last_checked_ts": c_ts, "track_type": "TRACK_B",
            "is_long_term": False, "macro_regime": "BTC_BEAR_MACRO", "bear_bounce_entry": True,
            "entry_price": 100.0, "stop_price": 94.0, "initial_stop_price": 94.0, "sl_pct": 6,
            "tps": [106.0, 111.0, 118.0], "max_high_price": 104.5, "peak_ts_ms": (t_now - 120) * 1000,
        }
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", False),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df15_up),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df1m_up),
        ):
            # 1) 상승장(BTC_BULL_MACRO) 전환 시 BTC 약화가 떠도 약반등 타이트 익절 미발동!
            item_bull = dict(base_item)
            position_tracker.evaluate_single_tracked_1m(
                "TESTUSDT", item_bull, t_now, tp_p,
                market_regime={"macro_regime": "BTC_BULL_MACRO", "gate_mode": "OPEN", "btc_15m_pct": -0.8, "btc_1h_pct": -1.2},
            )
            self.assertFalse(bool(item_bull.get("bear_weak_trail_armed")))

            # 2) 레거시 모드(USE_SIMPLE_TRAILING_100=False)에서만 BTC_BEAR_MACRO 재약화 타이트 트레일링 가동
            item_bear = dict(base_item)
            out_arm = position_tracker.evaluate_single_tracked_1m(
                "TESTUSDT", item_bear, t_now, tp_p,
                market_regime={"macro_regime": "BTC_BEAR_MACRO", "gate_mode": "OPEN", "btc_15m_pct": -0.8, "btc_1h_pct": -1.2},
            )
            self.assertTrue(bool(item_bear.get("bear_weak_trail_armed")))
            self.assertAlmostEqual(item_bear["bear_weak_trail_stop"], round(104.5 * 0.98, 4), places=2)
            self.assertTrue(any("타이트 익절 보호" in m for m in (out_arm or {}).get("messages", [])))

        # 3) 레거시 모드에서 타이트 방어선 이탈 시 수익 잠금 익절 마감
        df1m_drop = pd.DataFrame({
            "timestamp": [(t_now + 60) * 1000, (t_now + 120) * 1000],
            "open": [103.5, 102.5], "high": [103.6, 102.6], "low": [102.0, 101.8], "close": [102.5, 102.0],
        })
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", False),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df15_up),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df1m_drop),
        ):
            out_exit = position_tracker.evaluate_single_tracked_1m(
                "TESTUSDT", item_bear, t_now + 180, tp_p,
                market_regime={"macro_regime": "BTC_BEAR_MACRO", "gate_mode": "OPEN", "btc_15m_pct": -0.9, "btc_1h_pct": -1.3},
            )
            self.assertTrue(bool(item_bear.get("closed_alerted")))
            self.assertEqual(item_bear.get("close_type"), "PROFIT_LOCK")
            self.assertTrue(any("타이트 익절 완료" in m for m in (out_exit or {}).get("messages", [])))

        # 4) 신규 100% 콜백 전용 모드(USE_SIMPLE_TRAILING_100=True)에서는 bear_weak_trail 미작동 (Bybit 1:1 동기화)
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=df15_up),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df1m_up),
        ):
            item_s100 = dict(base_item)
            out_s100 = position_tracker.evaluate_single_tracked_1m(
                "TESTUSDT", item_s100, t_now, tp_p,
                market_regime={"macro_regime": "BTC_BEAR_MACRO", "gate_mode": "OPEN", "btc_15m_pct": -0.8, "btc_1h_pct": -1.2},
            )
            self.assertFalse(bool(item_s100.get("bear_weak_trail_armed")))
            self.assertFalse(bool(item_s100.get("closed_alerted")))
            self.assertFalse(any("타이트 익절" in m for m in (out_s100 or {}).get("messages", [])))
            # 영문 원터치 복사(copy_text) 버튼 검증 (한글 미포함 · 256자 이하)
            mk_arm = (out_arm or {}).get("message_markups") or []
            mk_exit = (out_exit or {}).get("message_markups") or []
            self.assertTrue(len(mk_arm) == len((out_arm or {}).get("messages", [])) and len(mk_arm) >= 1)
            self.assertTrue(len(mk_exit) == len((out_exit or {}).get("messages", [])) and len(mk_exit) >= 1)
            for mk in mk_arm + mk_exit:
                btn = mk["inline_keyboard"][0][0]
                en_copy = btn["copy_text"]["text"]
                self.assertTrue(1 <= len(en_copy) <= 256)
                self.assertFalse(any("\uac00" <= ch <= "\ud7a3" for ch in en_copy))

    def test_position_tracker_wave_defenses_and_trump_simulation(self):
        import config
        import position_tracker
        import weekly_report

        with mock.patch.object(config, "USE_SIMPLE_TRAILING_100", False):
            self._run_legacy_position_tracker_wave_defenses_and_trump_simulation(config, position_tracker, weekly_report)

    def _run_legacy_position_tracker_wave_defenses_and_trump_simulation(self, config, position_tracker, weekly_report):

        tp_params = {
            "tp1_min_pct": 6.5, "tp2_min_pct": 12.0, "tp3_min_pct": 19.5,
            "trail_drop_pct": 5.5, "long_trail_drop_pct": 12.0,
        }
        t0 = 1_800_000_000
        t0_ms = t0 * 1000
        neutral_regime = {"macro_regime": "BTC_NEUTRAL_MACRO", "policy": dict(config.REGIME_POLICY["BTC_NEUTRAL_MACRO"])}
        bull_regime = {"macro_regime": "BTC_BULL_MACRO", "policy": dict(config.REGIME_POLICY["BTC_BULL_MACRO"])}

        # [Test 4-a] 단기 TP1 터치 후 -3% 눌림: 1m 꼬리 헛털림은 방어되고 15m 종가 -2% 완충 이탈로 마감
        buf_item = {
            "symbol": "BUFUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.94, "stop_price": 0.94, "sl_pct": 6,
            "tps": [1.07, 1.15, 1.25], "tp_pcts": [7.0, 15.0, 25.0],
        }
        df_15m_touch = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 900_000],
            "open": [1.00, 1.02], "high": [1.075, 1.03], "low": [0.99, 0.97], "close": [1.04, 1.01], "volume": [100.0, 120.0],
        })
        df_1m_touch_wick = pd.DataFrame({
            "timestamp": [t0_ms + 1_860_000],
            "open": [0.99], "high": [0.99], "low": [0.97], "close": [0.972], "volume": [50.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_15m_touch),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_touch_wick),
        ):
            res_buf_hold = position_tracker.evaluate_single_tracked_1m("BUFUSDT", buf_item, t0 + 1900, tp_params, market_regime=neutral_regime)
        self.assertTrue(buf_item.get("tp1_hit"))
        self.assertFalse(bool(buf_item.get("tp1_be_armed")))
        self.assertFalse(bool(buf_item.get("sl_alerted")))
        self.assertAlmostEqual(buf_item.get("stop_price"), 0.980, places=6)
        self.assertIsNone(res_buf_hold["sl_record"])

        df_15m_buf_close = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 900_000, t0_ms + 1_800_000],
            "open": [1.00, 1.02, 1.01], "high": [1.075, 1.03, 1.01],
            "low": [0.99, 0.97, 0.968], "close": [1.04, 1.01, 0.970], "volume": [100.0, 120.0, 110.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_15m_buf_close),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_touch_wick),
        ):
            res_buf_exit = position_tracker.evaluate_single_tracked_1m("BUFUSDT", buf_item, t0 + 2760, tp_params, market_regime=neutral_regime)
        self.assertTrue(buf_item.get("sl_alerted"))
        self.assertIsNotNone(res_buf_exit["sl_record"])
        self.assertTrue(any("완충(-2.0%)" in m for m in res_buf_exit["messages"]))

        # [Test 4-b] TP1 15m 종가 안착 후 눌림 -> +0.5% be_closed 무손실 마감 (SL 미집계 · 리플레이 영상 없음)
        short_be_item = {
            "symbol": "BESETUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.94, "stop_price": 0.94, "sl_pct": 6,
            "tps": [1.07, 1.15, 1.25], "tp_pcts": [7.0, 15.0, 25.0],
        }
        df_15m_arm = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 900_000],
            "open": [1.00, 1.02], "high": [1.02, 1.08], "low": [0.99, 1.01], "close": [1.01, 1.075], "volume": [100.0, 120.0],
        })
        df_1m_arm = pd.DataFrame({
            "timestamp": [t0_ms + 1_740_000],
            "open": [1.06], "high": [1.08], "low": [1.05], "close": [1.075], "volume": [50.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_15m_arm),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_arm),
        ):
            position_tracker.evaluate_single_tracked_1m("BESETUSDT", short_be_item, t0 + 1860, tp_params, market_regime=neutral_regime)
        self.assertTrue(short_be_item.get("tp1_be_armed"))
        self.assertAlmostEqual(short_be_item.get("stop_price"), 1.005, places=6)

        df_15m_be_exit = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 900_000, t0_ms + 1_800_000],
            "open": [1.00, 1.02, 1.05], "high": [1.02, 1.08, 1.05],
            "low": [0.99, 1.01, 0.99], "close": [1.01, 1.075, 1.002], "volume": [100.0, 120.0, 90.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_15m_be_exit),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_arm),
        ):
            res_be_exit = position_tracker.evaluate_single_tracked_1m("BESETUSDT", short_be_item, t0 + 2760, tp_params, market_regime=neutral_regime)
        self.assertTrue(short_be_item.get("trailing_closed"))
        self.assertFalse(bool(short_be_item.get("be_closed")))
        self.assertEqual(short_be_item.get("close_type"), "BE_PROFIT")
        self.assertTrue(short_be_item.get("closed_alerted"))
        self.assertFalse(bool(short_be_item.get("sl_alerted")))
        self.assertIsNone(res_be_exit["sl_record"])
        self.assertIsNone(res_be_exit["video_payload"])
        cls_be = weekly_report.classify_episode_by_actual_flags(short_be_item)
        self.assertTrue(cls_be["trailing_closed"])
        self.assertFalse(cls_be["sl"])

        # [Test 4-c] $TRUMP(+40.9%) 대시세: 35% 부분익절 + 잔여 65% 계단식 -7.0% 트레일링 & 5.5% vs 6.5% 레짐 비교
        trump_item = {
            "symbol": "TRUMPUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.94, "stop_price": 0.94, "sl_pct": 6,
            "tps": [1.08, 1.15, 1.22], "tp_pcts": [8.0, 15.0, 22.0],
        }
        df_trump_arm = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 900_000],
            "open": [1.00, 1.18], "high": [1.22, 1.409], "low": [0.99, 1.18], "close": [1.18, 1.39], "volume": [100.0, 300.0],
        })
        df_1m_trump = pd.DataFrame({
            "timestamp": [t0_ms + 1_740_000],
            "open": [1.38], "high": [1.409], "low": [1.37], "close": [1.39], "volume": [80.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_trump_arm),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_trump),
        ):
            position_tracker.evaluate_single_tracked_1m("TRUMPUSDT", trump_item, t0 + 1860, tp_params, market_regime=neutral_regime)
        self.assertTrue(trump_item.get("tp3_alerted"))
        exp_mega_stop = round(1.409 * (1.0 - float(config.SHORT_TP3_MEGA_TRAIL_DROP_PCT) / 100.0), 6)
        self.assertAlmostEqual(trump_item.get("stop_price"), exp_mega_stop, places=5)

        df_trump_exit = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 900_000, t0_ms + 1_800_000],
            "open": [1.00, 1.18, 1.38], "high": [1.22, 1.409, 1.38],
            "low": [0.99, 1.18, 1.29], "close": [1.18, 1.39, 1.30], "volume": [100.0, 300.0, 250.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_trump_exit),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_trump),
        ):
            res_trump = position_tracker.evaluate_single_tracked_1m("TRUMPUSDT", trump_item, t0 + 2760, tp_params, market_regime=neutral_regime)
        self.assertTrue(trump_item.get("tp3_completed"))
        self.assertIsNone(res_trump["video_payload"])
        self.assertAlmostEqual(trump_item.get("realized_weighted_pct"), round(22.0 * 0.35 + 30.0 * 0.65, 2), places=2)

        trump_vid_item = {
            "symbol": "TRUMPVIDUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.94, "stop_price": 1.31037,
            "sl_pct": 6, "tps": [1.08, 1.15, 1.22], "tp_pcts": [8.0, 15.0, 22.0],
            "tp1_hit": True, "tp2_hit": True, "tp3_hit": True, "tp1_alerted": True, "tp2_alerted": True, "tp3_alerted": True,
            "tp3_armed_ts_ms": t0_ms + 900_000, "max_high_price": 1.409, "max_favorable_pct": 40.9,
        }
        with (
            mock.patch.object(config, "AUTO_SEND_SINGLE_PROFIT_VIDEO", True),
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_trump_exit),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_trump),
        ):
            res_trump_vid = position_tracker.evaluate_single_tracked_1m("TRUMPVIDUSDT", trump_vid_item, t0 + 2760, tp_params, market_regime=neutral_regime)
        self.assertIsNotNone(res_trump_vid["video_payload"])

        # 상승장(6.5%) vs 중립/하락(5.5%) 일반 TP3(<35% MFE) 트레일링 폭 확장 검증
        mid_bull = {
            "symbol": "MIDBULLUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.94, "stop_price": 0.94,
            "sl_pct": 6, "tps": [1.08, 1.15, 1.22], "tp_pcts": [8.0, 15.0, 22.0],
        }
        df_mid = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 900_000],
            "open": [1.00, 1.20], "high": [1.21, 1.25], "low": [0.99, 1.19], "close": [1.20, 1.24], "volume": [100.0, 150.0],
        })
        df_1m_mid = pd.DataFrame({"timestamp": [t0_ms + 1_740_000], "open": [1.24], "high": [1.25], "low": [1.23], "close": [1.24], "volume": [50.0]})
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_mid),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_mid),
        ):
            position_tracker.evaluate_single_tracked_1m("MIDBULLUSDT", mid_bull, t0 + 1860, tp_params, market_regime=bull_regime)
        self.assertAlmostEqual(
            mid_bull.get("stop_price"),
            round(1.25 * (1.0 - float(bull_regime["policy"]["short_tp3_trail_drop"]) / 100.0), 6),
            places=5,
        )

        # [Test 4-d] 장기(Track D) -5% -> +1.5% -> +18% 계단식 잠금 + 4H TP3 트레일링 & -23% 비상 스탑
        long_lock_item = {
            "symbol": "LONGLOCKUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.80, "stop_price": 0.80, "sl_pct": 20,
            "tps": [1.26, 1.48, 1.90], "tp_pcts": [26.0, 48.0, 90.0],
        }
        df_1h_l1 = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000],
            "open": [1.00, 1.20], "high": [1.26, 1.41], "low": [0.99, 1.18], "close": [1.24, 1.40], "volume": [200.0, 250.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_1h_l1),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines") as m_lock_1m,
        ):
            position_tracker.evaluate_single_tracked_1m("LONGLOCKUSDT", long_lock_item, t0 + 7300, tp_params, market_regime=bull_regime)
        m_lock_1m.assert_not_called()
        self.assertTrue(long_lock_item.get("long_be_armed"))
        self.assertTrue(long_lock_item.get("long_lock15_armed"))
        exp_lock2_stop = round(1.0 + float(config.LONG_STAGE2_LOCK_PCT) / 100.0, 6)
        self.assertAlmostEqual(long_lock_item.get("stop_price"), exp_lock2_stop, places=6)

        breach_lock2_c = round(exp_lock2_stop - 0.01, 4)
        df_1h_l2 = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000, t0_ms + 7_200_000],
            "open": [1.00, 1.20, 1.40], "high": [1.26, 1.41, 1.40],
            "low": [0.99, exp_lock2_stop, breach_lock2_c - 0.02], "close": [1.24, 1.40, breach_lock2_c], "volume": [200.0, 250.0, 300.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_1h_l2),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines"),
        ):
            res_long_be = position_tracker.evaluate_single_tracked_1m("LONGLOCKUSDT", long_lock_item, t0 + 10_900, tp_params, market_regime=bull_regime)
        self.assertTrue(long_lock_item.get("trailing_closed"))
        self.assertFalse(bool(long_lock_item.get("be_closed")))
        self.assertEqual(long_lock_item.get("close_type"), "PROFIT_LOCK")
        self.assertFalse(bool(long_lock_item.get("sl_alerted")))
        self.assertIsNone(res_long_be["sl_record"])
        self.assertIsNone(res_long_be["video_payload"])

        # 장기 Stage 1-B (+25% -> +1.5% 본절) 단독 검증
        long_1b_item = {
            "symbol": "LONG1BUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.80, "stop_price": 0.80, "sl_pct": 20,
            "tps": [1.26, 1.50, 1.90], "tp_pcts": [26.0, 50.0, 90.0],
        }
        df_1h_1b = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000],
            "open": [1.00, 1.15], "high": [1.26, 1.26], "low": [0.99, 1.14], "close": [1.18, 1.20], "volume": [100.0, 120.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_1h_1b),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines"),
        ):
            position_tracker.evaluate_single_tracked_1m("LONG1BUSDT", long_1b_item, t0 + 7300, tp_params, market_regime=neutral_regime)
        self.assertTrue(long_1b_item.get("long_be_armed"))
        self.assertAlmostEqual(long_1b_item.get("stop_price"), round(1.0 + float(config.LONG_STAGE1B_BE_PCT) / 100.0, 6), places=6)

        # 장기 Stage 3 (상승장 -14.0% / 4H 종가 이탈)
        long_tp3_item = {
            "symbol": "LONGTP3USDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.80, "stop_price": 0.80,
            "sl_pct": 20, "tps": [1.22, 1.45, 1.80], "tp_pcts": [22.0, 45.0, 80.0],
        }
        df_1h_lt3 = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000],
            "open": [1.00, 1.75], "high": [1.80, 2.00], "low": [0.99, 1.74], "close": [1.75, 1.95], "volume": [100.0, 200.0],
        })
        df_4h_lt3 = pd.DataFrame({
            "timestamp": [t0_ms], "open": [1.00], "high": [2.00], "low": [0.99], "close": [1.95], "volume": [400.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", side_effect=lambda s, iv, limit=150: df_4h_lt3 if str(iv) == "240" else df_1h_lt3),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines"),
        ):
            position_tracker.evaluate_single_tracked_1m("LONGTP3USDT", long_tp3_item, t0 + 7300, tp_params, market_regime=bull_regime)
        self.assertTrue(long_tp3_item.get("tp3_alerted"))
        self.assertAlmostEqual(
            long_tp3_item.get("stop_price"),
            round(2.00 * (1.0 - float(bull_regime["policy"]["long_tp3_trail_drop"]) / 100.0), 6),
            places=6,
        )

        # 장기 -23% 비상 하드스탑 1H 마감 전 즉시 손절
        long_em_item = {
            "symbol": "LONGEMUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.80, "stop_price": 0.80, "sl_pct": 20,
            "tps": [1.22, 1.45, 1.80], "tp_pcts": [22.0, 45.0, 80.0],
        }
        df_1h_em = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000],
            "open": [1.00, 0.90], "high": [1.01, 0.91], "low": [0.89, 0.78], "close": [0.90, 0.785], "volume": [100.0, 500.0],
        })
        df_1m_em = pd.DataFrame({
            "timestamp": [t0_ms + 4_200_000],
            "open": [0.79], "high": [0.79], "low": [0.765], "close": [0.768], "volume": [300.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_1h_em),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_em) as m_em_1m,
        ):
            res_em = position_tracker.evaluate_single_tracked_1m("LONGEMUSDT", long_em_item, t0 + 4300, tp_params, market_regime=neutral_regime)
        m_em_1m.assert_called_once()
        self.assertTrue(long_em_item.get("sl_alerted"))
        self.assertIsNotNone(res_em["sl_record"])
        self.assertTrue(any(f"하드스탑(-{int(round(config.LONG_HARD_SL_PCT))}%)" in m for m in res_em["messages"]))

    def test_track_longterm_and_binance_dna_quality_gates(self):
        import binance_analyzer
        import track_longterm

        base_dna = {
            "pre_rsi6": 45.0,
            "pre_vol_dry_ratio": 0.55,
            "launch_vol_mult": 2.6,
            "pre_bb_width": 4.2,
            "pre_1h_ma20_dist": 0.5,
        }
        self.assertFalse(binance_analyzer._is_clean_dna_sample({**base_dna, "change_24h": 25.0, "post_sustain_pct": 8.0}))
        self.assertFalse(binance_analyzer._is_clean_dna_sample({**base_dna, "change_24h": 18.0, "post_sustain_pct": 22.0}))
        self.assertTrue(binance_analyzer._is_clean_dna_sample({**base_dna, "change_24h": 25.0, "post_sustain_pct": 14.0}))
        self.assertFalse(binance_analyzer._is_clean_dna_sample({"change_24h": 25.0, "post_sustain_pct": 14.0}))

        # 24h 사후 생존 검증 승격 & BEAR/BULL 레짐 분리 DNA 공식 저장
        now_ts = 1_800_000_000
        hist_data = {
            "records": [{
                "symbol": "SURVUSDT", "price": 1.0, "change_24h": 26.0,
                "max_high_48h": 1.20, "timestamp": now_ts - 25 * 3600,
                "dna_promoted": False,
                "dna_snapshot": {
                    "dna_version": binance_analyzer.DNA_VERSION,
                    "btc_regime": "BEAR",
                    "symbol": "SURVUSDT",
                    "timestamp": now_ts - 25 * 3600,
                    "change_24h": 26.0,
                    "post_sustain_pct": 8.0,
                    "caught_by_scanner": False,
                    "caught_track": "MISSED",
                    "pre_bb_width": 4.2,
                    "pre_vol_dry_ratio": 0.55,
                    "launch_vol_mult": 2.6,
                    "pre_rsi6": 44.0,
                    "pre_1h_ma20_dist": 0.5,
                    "pattern_tag": "초응축 돌파 폭발",
                },
            }]
        }
        df_surv_1h = pd.DataFrame({
            "timestamp": [(now_ts - 2 * 3600) * 1000, (now_ts - 3600) * 1000],
            "open": [1.14, 1.15], "high": [1.18, 1.17], "low": [1.12, 1.13], "close": [1.15, 1.16], "volume": [100.0, 120.0],
        })
        with mock.patch.object(binance_analyzer, "fetch_klines", return_value=df_surv_1h):
            binance_analyzer.verify_48h_history(hist_data, {"SURVUSDT": {"price": 1.16}}, now_ts)
        self.assertTrue(hist_data["records"][0]["dna_promoted"])
        self.assertEqual(len(hist_data.get("promoted_dna_samples", [])), 1)

        with tempfile.TemporaryDirectory() as td:
            dna_f = os.path.join(td, "top5_dna.json")
            bear_samples = [
                dict(hist_data["promoted_dna_samples"][0], symbol=f"B{i}USDT", btc_regime="BEAR", timestamp=now_ts - i * 100)
                for i in range(5)
            ]
            with mock.patch.object(binance_analyzer, "DNA_PROFILE_FILE", dna_f):
                binance_analyzer.update_top5_dna_profile(bear_samples, now_ts, active_btc_regime="BEAR")
                saved_raw = json.loads(Path(dna_f).read_text(encoding="utf-8"))
        self.assertTrue(saved_raw["regime_formulas"]["BEAR_DNA"]["enabled"])
        self.assertFalse(saved_raw["regime_formulas"]["BULL_DNA"]["enabled"])

        # Track D: 유동성($5M/OI $1M), 30일 신규상장, 90일 -85% 좀비, allowed_subs, 상승장 TP3 140% 검증
        bars_4h = pd.DataFrame({
            "timestamp": [1_800_000_000_000 + i * 14_400_000 for i in range(110)],
            "open": [1.0] * 110, "high": [1.05] * 110, "low": [0.95] * 110,
            "close": [1.0 + i * 0.001 for i in range(110)], "volume": [1000.0] * 110,
        })
        self.assertIsNone(track_longterm._evaluate_macro_track_d(1.1, 3.0, 4.0, 2.0, 25.0, 0.0, bars_4h))
        self.assertIsNone(track_longterm._evaluate_macro_track_d(1.1, 3.0, 12.0, 0.7, 25.0, 0.0, bars_4h))
        self.assertIsNone(track_longterm._evaluate_macro_track_d(1.1, 3.0, 12.0, 2.0, 25.0, 0.0, bars_4h, basis_pct=0.50))
        short_1d = pd.DataFrame({"open": [1.0] * 15, "high": [1.05] * 15, "low": [0.95] * 15, "close": [1.02] * 15, "volume": [100.0] * 15})
        self.assertIsNone(track_longterm._evaluate_macro_track_d(1.1, 3.0, 12.0, 2.0, 25.0, 0.0, bars_4h, df_1d=short_1d))

        bars_1d = pd.DataFrame({"open": [1.0] * 40, "high": [1.1] * 40, "low": [0.9] * 40, "close": [1.05] * 40, "volume": [1000.0] * 40})
        _, tp_neu, _ = track_longterm._calculate_macro_longterm_tps(1.0, 8.0, 2.0, bars_4h, bars_1d, market_cap_m=20.0, macro_regime="BTC_NEUTRAL_MACRO")
        self.assertTrue(65.0 <= tp_neu[2] <= 110.0)
        bars_1d_huge = pd.DataFrame({"open": [1.0] * 40, "high": [3.5] * 40, "low": [0.9] * 40, "close": [1.05] * 40, "volume": [1000.0] * 40})
        _, tp_bull, _ = track_longterm._calculate_macro_longterm_tps(1.0, 8.0, 2.0, bars_4h, bars_1d_huge, market_cap_m=20.0, macro_regime="BTC_BULL_MACRO")
        self.assertTrue(110.0 < tp_bull[2] <= 140.0)

    def test_scanner_three_regime_auto_shift_and_cooldowns(self):
        import config
        import scanner

        def _make_btc_df(closes_list):
            n = len(closes_list)
            return pd.DataFrame({
                "timestamp": [1_800_000_000_000 + i * 3_600_000 for i in range(n)],
                "open": closes_list,
                "high": [c * 1.005 for c in closes_list],
                "low": [c * 0.995 for c in closes_list],
                "close": closes_list,
                "volume": [1000.0] * n,
            })

        df15_flat = _make_btc_df([100.0] * 24)
        df1h_flat = _make_btc_df([100.0] * 24)
        df4h_bear = _make_btc_df([120.0 - i * 0.4 for i in range(60)])
        df1d_bear = _make_btc_df([110.0 - i * 0.3 for i in range(35)])
        df4h_bull = _make_btc_df([80.0 + i * 0.4 for i in range(60)])
        df1d_bull = _make_btc_df([90.0 + i * 0.3 for i in range(35)])

        low_breadth_cands = [{"change_24h": 2.0}] * 3 + [{"change_24h": -2.0}] * 7  # 30% < 42%
        high_breadth_cands = [{"change_24h": 2.0}] * 5 + [{"change_24h": -2.0}] * 5  # 50% >= 42%

        # [Test 2-a] 하락장 (BTC_BEAR_MACRO — 완화 정책: D2·D4·D5·D6 개방 & Track B 1차돌파 허용)
        with mock.patch.object(scanner, "fetch_klines", side_effect=[df15_flat, df1h_flat, df4h_bear, df1d_bear]):
            reg_bear = scanner.check_btc_market_regime(candidates=high_breadth_cands, use_macro_cache=False)
        self.assertEqual(reg_bear["macro_regime"], "BTC_BEAR_MACRO")
        self.assertEqual(reg_bear["policy"]["allowed_d_subs"], ("D2", "D4", "D5", "D6"))
        self.assertEqual(reg_bear["policy"]["max_active_long"], config.REGIME_POLICY["BTC_BEAR_MACRO"]["max_active_long"])
        self.assertTrue(reg_bear["policy"]["allow_track_b_first_break"])

        # [Test 2-b] 횡보/전환기 (BTC_NEUTRAL_MACRO — 알트 폭 30% < ALT_BULL_BREADTH_PCT)
        with mock.patch.object(scanner, "fetch_klines", side_effect=[df15_flat, df1h_flat, df4h_bull, df1d_bull]):
            reg_neu = scanner.check_btc_market_regime(candidates=low_breadth_cands, use_macro_cache=False)
        self.assertEqual(reg_neu["macro_regime"], "BTC_NEUTRAL_MACRO")
        self.assertEqual(reg_neu["policy"]["allowed_d_subs"], ("D2", "D4", "D5", "D6"))
        self.assertEqual(reg_neu["policy"]["max_active_long"], config.REGIME_POLICY["BTC_NEUTRAL_MACRO"]["max_active_long"])
        self.assertTrue(reg_neu["policy"]["allow_track_b_first_break"])

        # [Test 2-c] 상승장 (BTC_BULL_MACRO — 4H+1D 강세 + 알트 폭 50% >= ALT_BULL_BREADTH_PCT)
        with mock.patch.object(scanner, "fetch_klines", side_effect=[df15_flat, df1h_flat, df4h_bull, df1d_bull]):
            reg_bull = scanner.check_btc_market_regime(candidates=high_breadth_cands, use_macro_cache=False)
        self.assertEqual(reg_bull["macro_regime"], "BTC_BULL_MACRO")
        self.assertEqual(reg_bull["policy"]["allowed_d_subs"], ("D1", "D2", "D3", "D4", "D5", "D6"))
        self.assertEqual(reg_bull["policy"]["max_active_long"], config.REGIME_POLICY["BTC_BULL_MACRO"]["max_active_long"])
        self.assertEqual(reg_bull["policy"]["short_tp3_trail_drop"], config.REGIME_POLICY["BTC_BULL_MACRO"]["short_tp3_trail_drop"])
        self.assertEqual(reg_bull["policy"]["long_tp3_trail_drop"], config.REGIME_POLICY["BTC_BULL_MACRO"]["long_tp3_trail_drop"])

        # [Test 3] 단기 SL 4시간 뒤 / TP 6시간 뒤 Track D 재포착 차단 및 해제 검증
        now_ts = 1_800_000_000
        tracked = {
            "SL4HUSDT": {"symbol": "SL4HUSDT", "sl_alerted": True, "sl_at": now_ts - 4 * 3600},
            "TP6HUSDT": {"symbol": "TP6HUSDT", "tp3_completed": True, "tp3_at": now_ts - 6 * 3600},
            "DLONGUSDT": {"symbol": "DLONGUSDT", "is_long_term": True, "track_type": "TRACK_D", "tp3_completed": True, "tp3_at": now_ts - 10 * 86400},
        }
        info_sl4h = scanner._get_symbol_close_history("SL4HUSDT", tracked, {}, {})
        self.assertFalse(scanner.compute_allow_longterm_for_symbol(info_sl4h, now_ts, True, 0))
        self.assertTrue(scanner.compute_allow_longterm_for_symbol({"latest_sl_ts": now_ts - 8 * 86400, "latest_tp_ts": 0, "latest_long_close_ts": 0}, now_ts, True, 0))

        info_tp6h = scanner._get_symbol_close_history("TP6HUSDT", tracked, {}, {})
        self.assertFalse(scanner.compute_allow_longterm_for_symbol(info_tp6h, now_ts, True, 0))
        self.assertTrue(scanner.compute_allow_longterm_for_symbol({"latest_sl_ts": 0, "latest_tp_ts": now_ts - 73 * 3600, "latest_long_close_ts": 0}, now_ts, True, 0))

        info_d = scanner._get_symbol_close_history("DLONGUSDT", tracked, {}, {})
        self.assertFalse(scanner.compute_allow_longterm_for_symbol(info_d, now_ts, True, 0))
        clean_info = {"latest_sl_ts": 0, "latest_tp_ts": 0, "latest_long_close_ts": 0}
        self.assertFalse(scanner.compute_allow_longterm_for_symbol(clean_info, now_ts, True, 2, max_active_longterm=2))
        self.assertFalse(scanner.compute_allow_longterm_for_symbol(clean_info, now_ts, True, 0, gate_mode="COUNTER_TREND_ONLY"))
        self.assertTrue(scanner.compute_allow_longterm_for_symbol(clean_info, now_ts, True, 1, max_active_longterm=2, gate_mode="OPEN"))

    def test_analyzer_alphas_hard_gates_and_alt_btc_safety(self):
        import analyzer
        import notifier
        import scanner

        # [Test 5] Track F ALT/BTC 합성 비율 길이 불일치 · 0/NaN 예외 방어 + 하락 베타 검증
        btc_df = pd.DataFrame({
            "timestamp": [i * 3_600_000 for i in range(60)],
            "close": [100.0 - (1.0 if i % 4 == 0 else 0.0) for i in range(58)] + [0.0, float("nan")],
        })
        alt_df = pd.DataFrame({
            "timestamp": [i * 3_600_000 for i in range(10, 45)],  # 길이 불일치
            "close": [1.0 + i * 0.02 for i in range(35)],
        })
        rs_res = analyzer._calc_alt_btc_rs_and_beta(alt_df, btc_df)
        self.assertTrue(rs_res["ratio_break_ok"])
        self.assertTrue(rs_res["downside_beta_ok"])
        self.assertLess(rs_res["downside_beta"], 0.55)
        rs_empty = analyzer._calc_alt_btc_rs_and_beta(alt_df, pd.DataFrame())
        self.assertFalse(rs_empty["has_btc_ref"])
        self.assertTrue(rs_empty["ratio_break_ok"])

        def _make_df(n, base=1.0, step=0.0, last_close=None, last_open=None, last_high=None, last_low=None, last_vol=None):
            o = [base + i * step for i in range(n)]
            h = [x * 1.003 for x in o]
            l = [x * 0.997 for x in o]
            c = [x * 1.001 for x in o]
            v = [1000.0] * n
            if last_open is not None:
                o[-1] = last_open
            if last_close is not None:
                c[-1] = last_close
            if last_high is not None:
                h[-1] = last_high
            if last_low is not None:
                l[-1] = last_low
            if last_vol is not None:
                v[-1] = last_vol
            return pd.DataFrame({"timestamp": [i * 60_000 for i in range(n)], "open": o, "high": h, "low": l, "close": c, "volume": v})

        df15_base = _make_df(100, base=1.0, step=0.0005, last_open=1.045, last_close=1.06, last_high=1.062, last_low=1.044, last_vol=2800.0)
        df1h_base = _make_df(80, base=0.98, step=0.001, last_close=1.06, last_high=1.062)
        df1d_base = _make_df(60, base=0.80, step=0.004, last_close=1.06)
        df1w_base = _make_df(30, base=0.70, step=0.01, last_close=1.06)

        with mock.patch.object(analyzer, "fetch_klines", side_effect=lambda s, interval="15", limit=120: df15_base.copy() if interval == "15" else df1h_base.copy()):
            # 1) oi_ratio < 8.0% 차단
            self.assertIsNone(
                analyzer.analyze_symbol(
                    {"symbol": "LOWOIUSDT", "price": 1.06, "change_24h": 5.0, "turnover_m": 20.0, "oi_m": 1.0, "funding_pct": -0.02},
                    market_regime={"gate_mode": "OPEN", "macro_regime": "BTC_BULL_MACRO", "btc_1h_pct": 0.5, "btc_4h_pct": 1.0},
                    scan_long_term=False,
                )
            )
            # 2) spread_pct > 0.15% 차단
            self.assertIsNone(
                analyzer.analyze_symbol(
                    {"symbol": "SPREADUSDT", "price": 1.06, "change_24h": 5.0, "turnover_m": 20.0, "oi_m": 4.0, "funding_pct": -0.02, "spread_pct": 0.25},
                    market_regime={"gate_mode": "OPEN", "macro_regime": "BTC_BULL_MACRO", "btc_1h_pct": 0.5, "btc_4h_pct": 1.0},
                    scan_long_term=False,
                )
            )

        # 3) COUNTER_TREND_ONLY 시 Track D 미호출 및 Track G 상시 허용 검증
        coin_ct_g = {
            "symbol": "GTRIGGERUSDT", "price": 1.006, "change_24h": 4.0,
            "turnover_m": 10.0, "oi_m": 2.6, "funding_pct": -0.025,
            "index_price": 1.012, "basis_pct": -0.30, "spread_pct": 0.05, "funding_interval_h": 4,
        }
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
        df15_g = pd.DataFrame({"timestamp": [i * 900_000 for i in range(n_g)], "open": g_o, "high": g_h, "low": g_l, "close": g_c, "volume": g_v})
        df1h_g = _make_df(80, base=0.95, step=0.0006, last_close=1.006, last_high=1.010)

        def _g_router(sym, interval="15", limit=120):
            if interval == "15":
                return df15_g.copy()
            if interval == "60":
                return df1h_g.copy()
            if interval == "D":
                return df1d_base.copy()
            return _make_df(60, base=0.90, step=0.002)

        ov_mock = {
            "score_adj": 0, "market_cap_m": 20.0, "oi_mc_pct": 13.0, "turn_mc_pct": 50.0,
            "ls_source": "OKX", "top_ls": 1.4, "retail_ls": 0.85, "ls_divergence": 1.65, "reasons": [],
        }
        neutral_of = {
            "data_ok": False, "state": "NEUTRAL", "veto_long_entry": False,
            "alert_short_attack": False, "score_adj": 0, "summary_badge": "⚪중립", "reason": "",
        }
        with (
            mock.patch.object(analyzer, "fetch_klines", side_effect=_g_router),
            mock.patch.object(analyzer, "_fetch_1d_and_1w", return_value=(df1d_base.copy(), df1w_base.copy())),
            mock.patch.object(analyzer, "_evaluate_macro_track_d") as m_track_d,
            mock.patch.object(analyzer, "_evaluate_supply_overlay", return_value=ov_mock),
            mock.patch.object(analyzer, "_evaluate_weekly_daily_pro_filter", return_value={"allow": True, "score_adj": 0, "reasons": [], "htf_tag": "1D강세"}),
            mock.patch.object(analyzer, "fetch_smart_money_ls_ratio", return_value=None),
            mock.patch.object(analyzer.postmortem, "get_setup_penalty", return_value=0),
            mock.patch.object(analyzer.orderflow_shield, "evaluate_orderflow_shield", return_value=neutral_of),
        ):
            res_g = analyzer.analyze_symbol(
                coin_ct_g,
                market_regime={"gate_mode": "COUNTER_TREND_ONLY", "macro_regime": "BTC_BEAR_MACRO", "btc_15m_pct": -0.9, "btc_1h_pct": -1.6, "btc_4h_pct": -1.5},
                scan_long_term=True,
                min_score_short=91,
                min_score_long=92,
            )
        m_track_d.assert_not_called()
        self.assertIsNotNone(res_g)
        self.assertEqual(res_g["track_type"], "TRACK_G")
        self.assertGreaterEqual(res_g["score"], 89)

        # notifier · --test-chart · --test-video 인터페이스 무손상 검증
        self.assertTrue(callable(notifier.build_briefing_message))
        self.assertTrue(callable(notifier.generate_signal_chart_bytes))
        self.assertTrue(callable(scanner.run_latest_signal_chart_test))
        self.assertTrue(callable(scanner.run_latest_profit_video_test))

    def test_step1_hotfixes_ckb_ratchet_aria_dna_weekly_and_scoring(self):
        import analyzer
        import binance_analyzer
        import config
        import position_tracker
        import post_templates
        import scanner
        import state_manager
        import weekly_report

        with mock.patch.object(config, "USE_SIMPLE_TRAILING_100", False):
            self._run_step1_hotfixes_legacy(
                analyzer, binance_analyzer, config, position_tracker,
                post_templates, scanner, state_manager, weekly_report,
            )

    def _run_step1_hotfixes_legacy(
        self, analyzer, binance_analyzer, config, position_tracker,
        post_templates, scanner, state_manager, weekly_report,
    ):

        tp_params = {
            "tp1_min_pct": 6.5, "tp2_min_pct": 12.0, "tp3_min_pct": 19.5,
            "trail_drop_pct": 5.5, "long_trail_drop_pct": 12.0,
        }
        neutral_regime = {"macro_regime": "BTC_NEUTRAL_MACRO", "policy": dict(config.REGIME_POLICY["BTC_NEUTRAL_MACRO"])}
        t0 = 1_800_000_000
        t0_ms = t0 * 1000

        # 1) 장기 -7.29% 방어선 갭 이탈 -> sl_alerted=True, trailing_closed=False, defense_gap_sl=True, video_payload=None, pm_sl_payload=None(<0.90*stop_p)
        gap_item = {
            "symbol": "GAPUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.80, "stop_price": 1.18, "sl_pct": 20,
            "tps": [1.26, 1.50, 2.10], "tp_pcts": [26.0, 50.0, 110.0],
            "tp1_hit": True, "long_stage1a_armed": True, "long_be_armed": True, "tp1_be_armed": True,
            "long_lock15_armed": True, "long_lock15_armed_ts_ms": t0_ms + 3_600_000,
            "max_high_price": 1.42, "max_favorable_pct": 42.0,
        }
        df_gap_1h = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000, t0_ms + 7_200_000],
            "open": [1.0, 1.38, 1.18], "high": [1.42, 1.42, 1.19], "low": [0.99, 1.19, 0.90],
            "close": [1.38, 1.25, 0.9286], "volume": [100.0, 120.0, 300.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_gap_1h),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=pd.DataFrame()),
        ):
            res_gap = position_tracker.evaluate_single_tracked_1m("GAPUSDT", gap_item, t0 + 10_900, tp_params, market_regime=neutral_regime)
        self.assertTrue(gap_item.get("sl_alerted"))
        self.assertTrue(gap_item.get("defense_gap_sl"))
        self.assertFalse(bool(gap_item.get("trailing_closed")))
        self.assertEqual(gap_item.get("close_type"), "DEFENSE_GAP_SL")
        self.assertIsNone(res_gap["video_payload"])
        self.assertIsNotNone(res_gap["sl_record"])
        self.assertIsNotNone(res_gap["pm_sl_payload"])
        self.assertEqual(res_gap["pm_sl_payload"].get("close_type"), "DEFENSE_GAP_SL")
        gap_txt = "\n".join(res_gap["messages"])
        self.assertIn("방어선 갭 이탈 손실 마감", gap_txt)
        self.assertNotIn("수익 잠금", gap_txt)
        self.assertNotIn("무손실", gap_txt)

        # 2) $CKB Pre-TP3 고점 래칫(+128.0% -> ~+100.64% 잠금, 1H 종가 1.98 이탈 시 +97%대 PROFIT_LOCK)
        ckb_item = {
            "symbol": "CKBUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.80, "stop_price": 0.80, "sl_pct": 20,
            "tps": [1.26, 1.50, 2.52], "tp_pcts": [26.0, 50.0, 152.0],
        }
        df_ckb_climb = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000],
            "open": [1.0, 1.55], "high": [1.55, 2.28], "low": [0.99, 1.52],
            "close": [1.52, 2.20], "volume": [200.0, 500.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_ckb_climb),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines") as m_ckb_1m,
        ):
            res_ckb_arm = position_tracker.evaluate_single_tracked_1m("CKBUSDT", ckb_item, t0 + 7300, tp_params, market_regime=neutral_regime)
        m_ckb_1m.assert_not_called()
        self.assertTrue(ckb_item.get("ratchet100_alerted"))
        self.assertAlmostEqual(ckb_item.get("stop_price"), round(2.28 * 0.88, 6), places=6)
        self.assertTrue(any("고수익 래칫(+100%+)" in m for m in res_ckb_arm["messages"]))

        df_ckb_exit = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000, t0_ms + 7_200_000],
            "open": [1.0, 1.55, 2.20], "high": [1.55, 2.28, 2.20], "low": [0.99, 1.52, 1.96],
            "close": [1.52, 2.20, 1.98], "volume": [200.0, 500.0, 400.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_ckb_exit),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=pd.DataFrame()),
        ):
            res_ckb_exit = position_tracker.evaluate_single_tracked_1m("CKBUSDT", ckb_item, t0 + 10_900, tp_params, market_regime=neutral_regime)
        self.assertTrue(ckb_item.get("trailing_closed"))
        self.assertEqual(ckb_item.get("close_type"), "PROFIT_LOCK")
        self.assertGreater(ckb_item.get("tp3_at", 0), 0)
        self.assertAlmostEqual(ckb_item.get("realized_weighted_pct"), 98.0, places=2)
        self.assertIsNone(res_ckb_exit["video_payload"])

        # 3) $ELSA(+16.97%) 장기 수익 잠금 & 4) 본절(-0.2% BE_PROTECTED vs +0.8% BE_PROFIT) + 6) 장중 +10.5% 급락 비상 마감
        elsa_item = {
            "symbol": "ELSAUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.80, "stop_price": 1.18, "sl_pct": 20,
            "tps": [1.26, 1.50, 2.10], "tp1_hit": True, "long_stage1a_armed": True, "long_be_armed": True,
            "tp1_be_armed": True, "long_lock15_armed": True, "long_lock15_armed_ts_ms": t0_ms + 3_600_000,
            "max_high_price": 1.42, "max_favorable_pct": 42.0,
        }
        df_elsa_exit = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000, t0_ms + 7_200_000],
            "open": [1.0, 1.38, 1.25], "high": [1.42, 1.42, 1.25], "low": [0.99, 1.20, 1.15],
            "close": [1.38, 1.25, 1.1712], "volume": [100.0, 120.0, 140.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_elsa_exit),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=pd.DataFrame()),
        ):
            res_elsa = position_tracker.evaluate_single_tracked_1m("ELSAUSDT", elsa_item, t0 + 10_900, tp_params, market_regime=neutral_regime)
        self.assertTrue(elsa_item.get("trailing_closed"))
        self.assertEqual(elsa_item.get("close_type"), "PROFIT_LOCK")
        self.assertGreater(elsa_item.get("tp3_at", 0), 0)
        self.assertGreater(elsa_item.get("closed_at", 0), 0)
        self.assertAlmostEqual(elsa_item.get("realized_weighted_pct"), 17.12, places=2)
        self.assertIsNone(res_elsa["video_payload"])

        be_prot_item = {
            "symbol": "BEPROTUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.94, "stop_price": 1.005, "sl_pct": 6,
            "tps": [1.07, 1.15, 1.25], "tp1_hit": True, "tp1_alerted": True, "tp1_be_armed": True,
            "tp1_armed_ts_ms": t0_ms + 60_000, "tp1_be_armed_ts_ms": t0_ms + 900_000,
            "max_high_price": 1.11, "max_favorable_pct": 11.0,
        }
        df_be_prot = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 900_000, t0_ms + 1_800_000],
            "open": [1.0, 1.08, 1.05], "high": [1.08, 1.11, 1.05], "low": [0.99, 1.04, 0.997],
            "close": [1.075, 1.06, 0.9995], "volume": [100.0, 110.0, 120.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_be_prot),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=pd.DataFrame()),
        ):
            res_be_prot = position_tracker.evaluate_single_tracked_1m("BEPROTUSDT", be_prot_item, t0 + 2760, tp_params, market_regime=neutral_regime)
        self.assertTrue(be_prot_item.get("be_closed"))
        self.assertEqual(be_prot_item.get("close_type"), "BE_PROTECTED")
        self.assertIsNone(res_be_prot["video_payload"])
        self.assertIsNone(res_be_prot["sl_record"])

        long_em_prof_item = {
            "symbol": "LONGEMPROFUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.80, "stop_price": 1.18, "sl_pct": 20,
            "tps": [1.26, 1.50, 2.10], "tp1_hit": True, "long_stage1a_armed": True, "long_be_armed": True,
            "tp1_be_armed": True, "long_lock15_armed": True, "long_lock15_armed_ts_ms": t0_ms + 3_600_000,
            "max_high_price": 1.42, "max_favorable_pct": 42.0,
        }
        df_1h_open_crash = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000],
            "open": [1.0, 1.25], "high": [1.42, 1.26], "low": [0.99, 1.10],
            "close": [1.38, 1.105], "volume": [100.0, 400.0],
        })
        df_1m_open_crash = pd.DataFrame({
            "timestamp": [t0_ms + 4_500_000], "open": [1.15], "high": [1.15], "low": [1.10], "close": [1.105], "volume": [200.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_1h_open_crash),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_1m_open_crash),
        ):
            res_em_prof = position_tracker.evaluate_single_tracked_1m("LONGEMPROFUSDT", long_em_prof_item, t0 + 4600, tp_params, market_regime=neutral_regime)
        self.assertTrue(long_em_prof_item.get("trailing_closed"))
        self.assertEqual(long_em_prof_item.get("close_type"), "PROFIT_LOCK")
        self.assertAlmostEqual(long_em_prof_item.get("realized_weighted_pct"), 10.5, places=2)
        self.assertIsNone(res_em_prof["video_payload"])

        # 5) 마감 5분 뒤 즉시 재포착 차단(_closed_profit_recently / is_closed_profit_recently) + state_manager 라운드트립
        ci_bless = scanner.get_latest_symbol_close_info("ELSAUSDT", {"ELSAUSDT": elsa_item}, {}, {})
        self.assertTrue(scanner.is_closed_profit_recently(ci_bless, t0 + 10_900 + 300))
        ci_be_prot = scanner.get_latest_symbol_close_info("BEPROTUSDT", {"BEPROTUSDT": be_prot_item}, {}, {})
        self.assertTrue(scanner.is_closed_profit_recently(ci_be_prot, t0 + 2760 + 300))

        # 7) 단기 1-A 완충($ARIA -3.8% 장중 급락 -> -3.5% 비상 하드스탑 + 실제 완충방어선 가격 표기)
        aria_item = {
            "symbol": "ARIAUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.94, "stop_price": 0.98, "sl_pct": 6,
            "tps": [1.07, 1.15, 1.25], "tp1_hit": True, "tp1_alerted": True, "tp1_armed_ts_ms": t0_ms + 60_000,
            "max_high_price": 1.075, "max_favorable_pct": 7.5,
        }
        df_aria_15m = pd.DataFrame({
            "timestamp": [t0_ms], "open": [1.0], "high": [1.075], "low": [0.99], "close": [1.02], "volume": [100.0],
        })
        df_aria_1m = pd.DataFrame({
            "timestamp": [t0_ms + 1_200_000], "open": [0.98], "high": [0.98], "low": [0.96], "close": [0.962], "volume": [200.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_aria_15m),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df_aria_1m),
        ):
            res_aria = position_tracker.evaluate_single_tracked_1m("ARIAUSDT", aria_item, t0 + 1250, tp_params, market_regime=neutral_regime)
        self.assertTrue(aria_item.get("sl_alerted"))
        aria_txt = "\n".join(res_aria["messages"])
        self.assertIn("완충방어선 0.9800", aria_txt)
        self.assertIn("초기SL 0.9400", aria_txt)

        # 8) 장기 1-A 완충($DGAI -5.0% / -9.0% 비상) 실제 완충방어선 표기
        dgai_item = {
            "symbol": "DGAIUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0, "entry_price": 1.0, "initial_stop_price": 0.80, "stop_price": 0.95, "sl_pct": 20,
            "tps": [1.26, 1.50, 2.00], "long_stage1a_armed": True, "tp1_armed_ts_ms": t0_ms + 3_600_000,
            "max_high_price": 1.19, "max_favorable_pct": 19.0,
        }
        df_dgai_1h = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000, t0_ms + 7_200_000],
            "open": [1.0, 1.15, 0.98], "high": [1.19, 1.18, 0.99], "low": [0.99, 0.96, 0.93],
            "close": [1.15, 1.02, 0.942], "volume": [100.0, 120.0, 150.0],
        })
        with (
            mock.patch.object(position_tracker, "fetch_klines", return_value=df_dgai_1h),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=pd.DataFrame()),
        ):
            res_dgai = position_tracker.evaluate_single_tracked_1m("DGAIUSDT", dgai_item, t0 + 10_900, tp_params, market_regime=neutral_regime)
        self.assertTrue(dgai_item.get("sl_alerted"))
        dgai_txt = "\n".join(res_dgai["messages"])
        self.assertIn("완충방어선 0.9500", dgai_txt)
        self.assertIn("초기SL 0.8000", dgai_txt)

        # 9) weekly_report: 과거 장기 음수 BE 레코드 -> SL 교정 & 합계 100% 일치
        ep_bigtime = {
            "symbol": "BIGTIMEUSDT", "track_type": "TRACK_D", "is_long_term": True,
            "created_at": t0 - 15 * 86400, "entry_price": 1.0, "sl_alerted": False,
            "be_closed": True, "closed_alerted": True, "realized_weighted_pct": -7.29, "be_at": t0 - 86400,
        }
        cls_bt = weekly_report.classify_episode_by_actual_flags(ep_bigtime)
        self.assertTrue(cls_bt["sl"])
        self.assertFalse(cls_bt["trailing_closed"])
        ep_bad_win = {
            "symbol": "BADWINUSDT", "track_type": "TRACK_A", "entry_price": 1.0,
            "tp2_hit": True, "tp3_completed": True, "closed_alerted": True, "realized_weighted_pct": -1.5,
        }
        cls_bw = weekly_report.classify_episode_by_actual_flags(ep_bad_win)
        self.assertTrue(cls_bw["sl"])
        self.assertFalse(cls_bw["trailing_closed"])

        wk_now = 1_800_000_000
        wk_state = {
            "tracked": {}, "sl_history": {},
            "signal_episodes": {
                f"W1_{wk_now - 3600}": {"symbol": "W1USDT", "created_at": wk_now - 3600, "track_type": "TRACK_A", "entry_price": 1.0, "tp2_hit": True, "tp3_completed": True, "closed_alerted": True, "realized_weighted_pct": 12.0, "tp3_at": wk_now - 600},
                f"W2_{wk_now - 3600}": {"symbol": "W2USDT", "created_at": wk_now - 3600, "track_type": "TRACK_A", "entry_price": 1.0, "sl_alerted": True, "closed_alerted": True, "realized_weighted_pct": -6.15, "sl_at": wk_now - 600},
                f"W3_{wk_now - 3600}": {"symbol": "W3USDT", "created_at": wk_now - 3600, "track_type": "TRACK_A", "entry_price": 1.0, "be_closed": True, "closed_alerted": True, "realized_weighted_pct": -0.20, "be_at": wk_now - 600},
                f"W4_{wk_now - 3600}": {"symbol": "W4USDT", "created_at": wk_now - 3600, "track_type": "TRACK_D", "is_long_term": True, "entry_price": 1.0, "max_high_price": 1.1},
                f"PLWIN_{wk_now - 10 * 86400}": {"symbol": "PLWINUSDT", "created_at": wk_now - 10 * 86400, "track_type": "TRACK_D", "is_long_term": True, "entry_price": 1.0, "trailing_closed": True, "closed_alerted": True, "realized_weighted_pct": 25.0, "closed_at": wk_now - 3600},
                f"PLBE_{wk_now - 10 * 86400}": {"symbol": "PLBEUSDT", "created_at": wk_now - 10 * 86400, "track_type": "TRACK_D", "is_long_term": True, "entry_price": 1.0, "be_closed": True, "closed_alerted": True, "realized_weighted_pct": -0.20, "be_at": wk_now - 3600},
                f"PLGAP_{wk_now - 10 * 86400}": {"symbol": "PLGAPUSDT", "created_at": wk_now - 10 * 86400, "track_type": "TRACK_D", "is_long_term": True, "entry_price": 1.0, "sl_alerted": False, "be_closed": True, "closed_alerted": True, "realized_weighted_pct": -7.29, "be_at": wk_now - 3600},
            },
        }
        wk_sent = []
        with (
            mock.patch.object(weekly_report.time, "time", return_value=wk_now),
            mock.patch.object(weekly_report, "load_merged_state_readonly", return_value=wk_state),
            mock.patch.object(weekly_report, "backfill_in_memory_only"),
            mock.patch.object(weekly_report, "get_scanner_candidates", return_value=([], 0.0, {})),
            mock.patch.object(weekly_report, "send_telegram_weekly", side_effect=lambda txt: wk_sent.append(txt) or True),
        ):
            weekly_report.main()
        self.assertEqual(len(wk_sent), 1)
        self.assertIn("확정마감 3건 [수익 1 · 손절 1 · 본절/만료 1] / 실시간 홀딩 1건", wk_sent[0])
        self.assertIn("과거 진입 장기 포지션 (3건)]: 익절 1건 · 손절 1건 · 본절 1건", wk_sent[0])

        # state_manager 신규 필드 라운드트립
        ep_ledger = {}
        state_manager.sync_episode_ledger(ep_ledger, "CKBUSDT", ckb_item)
        saved_ep = ep_ledger[f"CKBUSDT_{t0}"]
        self.assertEqual(saved_ep["close_type"], "PROFIT_LOCK")
        self.assertTrue(saved_ep["ratchet100_alerted"])
        self.assertGreater(saved_ep["closed_at"], 0)
        self.assertGreater(saved_ep["long_ratchet_armed_ts_ms"], 0)

        # 10) DNA 레거시 마이그레이션 + BEAR 폴백 + _load_dna_summary_line
        with tempfile.TemporaryDirectory() as td:
            dna_p = os.path.join(td, "dna.json")
            legacy_doc = {
                "samples": [
                    {
                        "dna_version": binance_analyzer.DNA_VERSION,
                        "symbol": f"LEG{i}USDT",
                        "timestamp": t0 - 86400,
                        "change_24h": 12.0 + i,
                        "caught_by_scanner": False,
                        "caught_track": "MISSED",
                        "pre_bb_width": 5.0,
                        "pre_vol_dry_ratio": 0.65,
                        "launch_vol_mult": 3.0,
                        "pre_rsi6": 50.0,
                        "pre_1h_ma20_dist": 0.5,
                        "pattern_tag": "초응축 돌파 폭발",
                    }
                    for i in range(6)
                ]
            }
            Path(dna_p).write_text(json.dumps(legacy_doc), encoding="utf-8")
            with (
                mock.patch.object(binance_analyzer, "DNA_PROFILE_FILE", dna_p),
                mock.patch.object(analyzer, "DNA_PROFILE_FILE", dna_p),
                mock.patch.object(weekly_report, "DNA_PROFILE_FILE", dna_p),
            ):
                af = binance_analyzer.update_top5_dna_profile([], t0, active_btc_regime="BEAR")
                self.assertEqual(af["total_sample_count"], 6)
                analyzer._DNA_FORMULA_CACHE.clear()
                loaded_f = analyzer._load_active_top5_dna_formula("BTC_BEAR_MACRO")
                self.assertIsNotNone(loaded_f)
                self.assertEqual(loaded_f["sample_count"], 6)
                dna_summary = weekly_report._load_dna_summary_line()
                self.assertIn("전체누적 6건", dna_summary)

        # 11) post_templates 상세 브리핑 100% 유지 + 레짐 + TP1 2단계 + TP3 35%
        brief = post_templates.build_briefing_message({
            "symbol": "TSTUSDT", "base_coin": "TST", "track_type": "TRACK_A", "is_long_term": False,
            "macro_regime": "BTC_BEAR_MACRO", "track_title": "🚀 [Track A]", "score": 92,
            "price": 1.0, "change_24h": 6.5, "turnover_m": 25.0, "oi_m": 6.0, "oi_ratio": 24.0,
            "market_cap_m": 30.0, "oi_mc_pct": 20.0, "turn_mc_pct": 83.3, "ls_source": "OKX",
            "top_ls": 1.6, "retail_ls": 0.85, "ls_divergence": 1.88,
            "funding_pct": -0.01, "htf_status": "1H 정배열지지", "rsi6_15m": 58.0, "kdj_j_15m": 65.0,
            "entry_low": 0.997, "entry_high": 1.0015, "stop_price": 0.94, "sl_pct": 6,
            "tps": [1.08, 1.15, 1.24], "tp_pcts": [8.0, 15.0, 24.0],
            "tp_labels": ["1차", "2차", "3차"], "reasons": ["근거1"],
            "tp3_partial_pct": 35, "trail_drop_pct": 5.5,
        }, "2026-12-07 00:00 KST")
        self.assertIn("레짐: 1단 BEAR(방어)", brief)
        self.assertIn("TP1·2단계방어", brief)
        self.assertIn("TP3·35% 익절", brief)
        self.assertIn("잔여 65%", brief)
        self.assertIn("시총 30.0M", brief)

        # 12) +5점 알파 캡핑 & 24h>=22% + RSI6>=70 => -4점 과열 감점 (Track B 실실행)
        an_src = (REPO_ROOT / "analyzer.py").read_text(encoding="utf-8")
        self.assertIn("capped_pos_alpha = min(5,", an_src)
        self.assertIn("change_24h >= 22.0 and rsi6_15m >= 70.0", an_src)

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
        df15_ov = pd.DataFrame({"timestamp": [i * 900_000 for i in range(n_ov)], "open": g_o, "high": g_h, "low": g_l, "close": g_c, "volume": g_v})
        df1h_ov = pd.DataFrame({"timestamp": [i * 3_600_000 for i in range(80)], "open": [0.95 + i * 0.0006 for i in range(80)], "high": [0.96 + i * 0.0006 for i in range(80)], "low": [0.94 + i * 0.0006 for i in range(80)], "close": [0.955 + i * 0.0006 for i in range(80)], "volume": [2000.0] * 80})
        df1d_ov = df1h_ov.iloc[:40].copy()
        ov_mock = {"score_adj": 0, "market_cap_m": 25.0, "oi_mc_pct": 12.0, "turn_mc_pct": 50.0, "ls_source": "OKX", "top_ls": 1.4, "retail_ls": 0.85, "ls_divergence": 1.65, "reasons": []}

        def _ov_coin(chg24):
            return {
                "symbol": "OVHTUSDT", "price": 1.016, "change_24h": chg24,
                "turnover_m": 10.0, "oi_m": 2.6, "funding_pct": -0.010,
                "index_price": 1.019, "basis_pct": -0.30, "spread_pct": 0.05, "funding_interval_h": 8,
            }

        def _ov_router(s, interval="15", limit=120):
            return df15_ov.copy() if interval == "15" else df1h_ov.copy()

        neutral_of_ov = {
            "data_ok": False, "state": "NEUTRAL", "veto_long_entry": False,
            "alert_short_attack": False, "score_adj": 0, "summary_badge": "⚪중립", "reason": "",
        }
        with (
            mock.patch.object(analyzer, "fetch_klines", side_effect=_ov_router),
            mock.patch.object(analyzer, "_fetch_1d_and_1w", return_value=(df1d_ov.copy(), df1d_ov.copy())),
            mock.patch.object(analyzer, "_evaluate_supply_overlay", return_value=ov_mock),
            mock.patch.object(analyzer, "_evaluate_weekly_daily_pro_filter", return_value={"allow": True, "score_adj": -1, "reasons": [], "htf_tag": "1D강세"}),
            mock.patch.object(analyzer, "_calc_1h_air_pocket_ok", return_value=True),
            mock.patch.object(analyzer, "_get_session_adjustment", return_value=(0, "")),
            mock.patch.object(analyzer, "_calc_rsi", return_value=pd.Series([52.0] * (n_ov - 2) + [60.0, 73.2])),
            mock.patch.object(analyzer.wave_engine, "evaluate_wave_bonus", return_value=(0, "")),
            mock.patch.object(analyzer, "fetch_smart_money_ls_ratio", return_value=None),
            mock.patch.object(analyzer.postmortem, "get_setup_penalty", return_value=0),
            mock.patch.object(analyzer.orderflow_shield, "evaluate_orderflow_shield", return_value=neutral_of_ov),
        ):
            r_cool = analyzer.analyze_symbol(_ov_coin(15.0), oi_snapshot_prev={"price": 1.00, "oi_m": 2.0}, market_regime={"gate_mode": "OPEN", "macro_regime": "BTC_BULL_MACRO", "btc_1h_pct": 0.5, "btc_4h_pct": 1.0}, scan_long_term=False, min_score_short=88, min_score_long=88)
            r_hot = analyzer.analyze_symbol(_ov_coin(25.7), oi_snapshot_prev={"price": 1.00, "oi_m": 2.0}, market_regime={"gate_mode": "OPEN", "macro_regime": "BTC_BULL_MACRO", "btc_1h_pct": 0.5, "btc_4h_pct": 1.0}, scan_long_term=False, min_score_short=88, min_score_long=88)
        self.assertIsNotNone(r_cool)
        self.assertIsNotNone(r_hot)
        self.assertEqual(r_cool["track_type"], "TRACK_B")
        self.assertEqual(r_hot["track_type"], "TRACK_B")
        self.assertEqual(r_cool["rsi6_15m"], 73.2)
        self.assertEqual(r_cool["score"], 97)  # 82 + 11 + min(5, 4+1+2) - 1 = 97 (+5 캡 검증)
        self.assertEqual(r_hot["score"], 93)   # 97 - 4 = 93 (24h>=22% & RSI6>=70 => -4 감점 검증)
        self.assertEqual(r_hot["tp3_partial_pct"], 35)
        self.assertEqual(r_hot["macro_regime"], "BTC_BULL_MACRO")

    def test_step2_coin_meta_voice_v2_and_signal_v2_isolated(self):
        import tempfile
        import shutil
        import json
        import coin_meta_fetcher
        import voice_bull_v2
        import video_signal_v2
        import mla_audio_builder

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) coin_meta_fetcher: 정규화 튜플 + CoinGecko 모킹 + 24h 캐시 + Bybit 폴백
            self.assertEqual(coin_meta_fetcher.normalize_base_coin("1000PEPEUSDT"), ("1000PEPE", "PEPE"))
            self.assertEqual(coin_meta_fetcher.normalize_base_coin("SOONUSDT"), ("SOON", "SOON"))

            cache_path = os.path.join(tmpdir, "coin_meta_cache.json")
            mock_cg = {
                "name": "Soon Network",
                "market_cap": 125_000_000.0,
                "volume_24h": 42_500_000.0,
                "sector": "Layer 2",
                "description_en": "<p>High throughput modular SVM rollup network.</p>",
                "icon_url": "https://example.com/soon.png",
            }
            with mock.patch.object(coin_meta_fetcher, "_fetch_coingecko_meta", return_value=mock_cg) as cg_fn:
                meta1 = coin_meta_fetcher.fetch_coin_meta("SOONUSDT", cache_file=cache_path)
                meta2 = coin_meta_fetcher.fetch_coin_meta("SOONUSDT", cache_file=cache_path)
            self.assertEqual(cg_fn.call_count, 1)
            self.assertEqual(meta1["base_coin"], "SOON")
            self.assertEqual(meta1["sector"], "Layer 2")
            self.assertEqual(meta2["market_cap"], 125_000_000.0)
            self.assertNotIn("<p>", meta1["summary_en"])

            with (
                mock.patch.object(coin_meta_fetcher, "_fetch_coingecko_meta", return_value=None),
                mock.patch.object(
                    coin_meta_fetcher,
                    "_fetch_bybit_public_ticker",
                    return_value={"volume_24h": 9_100_000.0, "oi_usd": 3_200_000.0, "funding_pct": 0.01},
                ),
            ):
                fb_meta = coin_meta_fetcher.fetch_coin_meta("NEWCOINUSDT", cache_file=cache_path)
            self.assertEqual(fb_meta["source"], "bybit_fallback")
            self.assertEqual(fb_meta["volume_24h"], 9_100_000.0)

            # 2) voice_bull_v2: 10개 로케일 프로필 + zh-TW 번체 + es-MX / ar-SA + atempo<=1.28 슬롯 압축
            import copy_master
            import post_templates
            import config

            self.assertTrue(bool(getattr(config, "USE_SIGNAL_VIDEO_V2", False)))
            self.assertEqual(
                set(voice_bull_v2.MLA_VOICE_PROFILES.keys()),
                {"en", "ko", "ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"},
            )
            self.assertEqual(
                copy_master.SIGNAL_YOUTUBE_ACTIVE_LANGS,
                ("en", "ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"),
            )
            self.assertEqual(
                copy_master.SIGNAL_MLA_DUB_LANGS,
                ("ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"),
            )
            self.assertNotIn("ko", copy_master.SIGNAL_YOUTUBE_ACTIVE_LANGS)
            self.assertEqual(voice_bull_v2.canonical_lang("ko_jp"), "ja")
            self.assertEqual(voice_bull_v2.canonical_lang("zh-TW"), "zh_tw")
            self.assertEqual(voice_bull_v2.canonical_lang("es-419"), "es")
            self.assertEqual(voice_bull_v2.canonical_lang("ar-XA"), "ar")
            self.assertEqual(voice_bull_v2.canonical_lang("pt-BR"), "pt_br")
            self.assertEqual(voice_bull_v2.get_bull_voice_profile("es")["voice"], "es-MX-DaliaNeural")
            self.assertEqual(voice_bull_v2.get_bull_voice_profile("ar")["voice"], "ar-SA-ZariyahNeural")
            self.assertEqual(voice_bull_v2.get_bull_voice_profile("fr")["voice"], "fr-FR-DeniseNeural")
            self.assertEqual(voice_bull_v2.get_bull_voice_profile("ru")["voice"], "ru-RU-SvetlanaNeural")
            self.assertEqual(voice_bull_v2.get_bull_voice_profile("pt_br")["voice"], "pt-BR-FranciscaNeural")
            zh_prof = voice_bull_v2.get_bull_voice_profile("zh_tw")
            self.assertEqual(zh_prof["voice"], "zh-TW-HsiaoChenNeural")
            self.assertEqual(zh_prof["gtts_lang"], "zh-TW")
            self.assertNotIn("zh-CN", zh_prof["voice"])

            def _fake_tts(clean_text, voice, rate, pitch, out_raw):
                with open(out_raw, "wb") as f:
                    f.write(b"ID3" + b"\x00" * 512)
                return True, ""

            captured_atempo = []

            def _fake_fx(src_path, dst_path, dub_eq="", atempo=None):
                captured_atempo.append(atempo)
                with open(dst_path, "wb") as f:
                    f.write(b"ID3" + b"\x01" * 512)
                return True

            out_slot_mp3 = os.path.join(tmpdir, "slot.mp3")
            with (
                mock.patch.object(voice_bull_v2, "_run_edge_tts_to_file", side_effect=_fake_tts),
                mock.patch.object(voice_bull_v2, "probe_audio_duration_sec", side_effect=[7.2, 3.9]),
                mock.patch.object(voice_bull_v2, "_apply_audio_post_fx", side_effect=_fake_fx),
            ):
                ok_v, dur_v, _ = voice_bull_v2.synth_bull_voice_v2("Testing bull slot", out_slot_mp3, lang="en", max_slot_sec=4.0)
            self.assertTrue(ok_v)
            self.assertLessEqual(captured_atempo[0], 1.28)
            self.assertGreater(captured_atempo[0], 1.0)

            sfx_pack = voice_bull_v2.generate_sfx_pack_v2(os.path.join(tmpdir, "sfx"), total_sec=12.0)
            self.assertTrue(os.path.exists(sfx_pack["bull_snort"]))
            self.assertTrue(os.path.exists(sfx_pack["bgm"]))
            if shutil.which("ffmpeg"):
                bed_wav = os.path.join(tmpdir, "bed.wav")
                ok_b, err_b = voice_bull_v2.render_bgm_sfx_bed(
                    bed_wav, total_sec=6.0, sfx_tracks=[(sfx_pack["bull_snort"], 0.4, 0.7)], bgm_wav=sfx_pack["bgm"], bgm_vol=0.14
                )
                self.assertTrue(ok_b, err_b)
                bed_dur = voice_bull_v2.probe_audio_duration_sec(bed_wav, default_sec=0.0)
                self.assertAlmostEqual(bed_dur, 6.0, delta=0.3)

            # 3) video_signal_v2: 102s>=100s, TP1~TP5, 조건 미노출 오픈루프, 0% 팁, 영어 0 CJK, recipe/snapshot
            self.assertEqual(video_signal_v2.V2_TOTAL_SEC, 102.0)
            self.assertGreaterEqual(video_signal_v2.V2_TOTAL_SEC, 100.0)
            self.assertEqual(video_signal_v2.V2_BULL_SNORT_AT_SEC, 1.05)

            sample_res = {
                "symbol": "SOONUSDT",
                "base_coin": "SOON",
                "price": 1.0,
                "stop_price": 0.94,
                "sl_pct": 6,
                "tps": [1.06, 1.12, 1.20],
                "tp_pcts": [6.0, 12.0, 20.0],
                "track_type": "TRACK_A",
                "score": 93,
                "reasons": ["TTM_SQUEEZE", "OI_RATIO"],
                "created_at": 1796000000,
            }
            tps5 = video_signal_v2.build_display_tp5_levels(sample_res)
            self.assertEqual(len(tps5), 5)
            self.assertEqual(sample_res["tps"], [1.06, 1.12, 1.20])
            # 서로 다른 일봉 저항 구조를 가진 두 종목은 180일 고점이 모두 +200%여도 TP4·TP5가 동일 클램프(65%/126.8%)되지 않고 개별 산출
            df1d_coin_a = pd.DataFrame({
                "high": [3.20] + [1.10] * 10 + [1.41] + [1.12] * 10 + [1.84] + [1.05] * 17,
                "low": [2.80] + [1.00] * 10 + [1.28] + [1.02] * 10 + [1.65] + [0.97] * 17,
                "close": [3.00] + [1.05] * 10 + [1.35] + [1.06] * 10 + [1.75] + [1.00] * 17,
                "volume": [1000.0] * 40,
            })
            df1d_coin_b = pd.DataFrame({
                "high": [3.50] + [1.10] * 10 + [1.58] + [1.12] * 10 + [2.15] + [1.05] * 17,
                "low": [3.00] + [1.00] * 10 + [1.42] + [1.02] * 10 + [1.90] + [0.97] * 17,
                "close": [3.20] + [1.05] * 10 + [1.50] + [1.06] * 10 + [2.05] + [1.00] * 17,
                "volume": [1000.0] * 40,
            })
            tps5_a = video_signal_v2.build_display_tp5_levels(sample_res, df_1d=df1d_coin_a)
            tps5_b = video_signal_v2.build_display_tp5_levels(sample_res, df_1d=df1d_coin_b)
            self.assertNotEqual(tps5_a[3]["pct"], tps5_b[3]["pct"])
            self.assertNotEqual(tps5_a[4]["pct"], tps5_b[4]["pct"])
            self.assertAlmostEqual(tps5_a[3]["pct"], 41.0, delta=6.0)
            self.assertAlmostEqual(tps5_b[3]["pct"], 58.0, delta=6.0)
            for k in range(4):
                self.assertLess(tps5[k]["price"], tps5[k + 1]["price"])

            spec = video_signal_v2._build_v2_signal_narration_spec(sample_res, meta1, tps5)
            self.assertGreaterEqual(spec["total_sec"], 102.0)
            self.assertTrue(any(sg["key"] == "teaser" for sg in spec["segments"]))
            # 요구사항 #6: AI 화면 종료(aiEnd)는 감지(detectAt) 정확히 3.0초 전
            self.assertAlmostEqual(spec["phase_bounds"]["detectAt"] - spec["phase_bounds"]["aiEnd"], 3.0, places=2)
            # 음성 무중첩 + 화살표 도달 후 TP 음성 시작 + 긴 발화 시 동적 길이 확장
            segs = spec["segments"]
            for idx_s in range(len(segs) - 1):
                self.assertLess(segs[idx_s]["t1"], segs[idx_s + 1]["t0"], f"overlap between {segs[idx_s]['key']} and {segs[idx_s+1]['key']}")
            for sg in segs:
                self.assertTrue(sg.get("ko_meaning"))
                for lk in ("tts_en", "tts_ko", "tts_ja", "tts_de", "tts_zh_tw", "tts_es", "tts_ar", "tts_fr", "tts_ru", "tts_pt_br"):
                    self.assertTrue(sg.get(lk), f"missing {lk} on {sg.get('key')}")
                    mla_audio_builder.assert_zero_tip_text(sg[lk])
                self.assertFalse(mla_audio_builder.contains_simplified_cn(sg["tts_zh_tw"]))
                for secret_kw in ("TTM", "Squeeze", "S-R Flip", "OI Ratio", "Funding", "RSI", "PPO"):
                    self.assertNotIn(secret_kw.lower(), sg["tts_en"].lower())
                self.assertFalse(video_signal_v2._contains_non_english_cjk(sg["sub_en"]))
                self.assertFalse(video_signal_v2._contains_non_english_cjk(sg["tts_en"]))
                if str(sg.get("key", "")).startswith("tp"):
                    t_num = int(sg["tier"])
                    self.assertGreaterEqual(sg["t0"], spec["tp_timings"][t_num]["arrivedAt"])

            # V2 X(영어 원문 + 해시태그 <=2 + TP5) · Rumble(영어 원문 + TP5) · 텔레그램 한국어 안내 검증 + V1 스캐너 분리 확인
            for probe_coin in (sample_res, dict(sample_res, symbol="1000BONKUSDT", base_coin="1000BONK", is_long_term=True)):
                x_v2 = post_templates.build_v2_x_post_message(probe_coin)
                self.assertFalse(video_signal_v2._contains_non_english_cjk(x_v2))
                self.assertIn("Detected Price:", x_v2)
                self.assertIn("Max Reference Result (TP5):", x_v2)
                self.assertIn("Check the full details in the video!", x_v2)
                self.assertNotIn("exact detection conditions", x_v2)
                self.assertLessEqual(copy_master.count_hashtags(x_v2), 2)
                self.assertGreaterEqual(copy_master.count_hashtags(x_v2), 1)
                mla_audio_builder.assert_zero_tip_text(x_v2)

                tg_v2 = post_templates.build_v2_telegram_signal_bundle(probe_coin, duration_sec=104.0)
                self.assertIn("공용 영문차트 마스터", tg_v2["video_caption_ko"])
                self.assertIn("최대 2개 제한", tg_v2["x_guide_ko_html"])
                self.assertIn("Rumble · YouTube 공용 영문 업로드 1탭 복사", tg_v2["unified_guide_ko_html"])
                self.assertIn("<code>", tg_v2["unified_guide_ko_html"])
                self.assertIn("<pre>", tg_v2["unified_guide_ko_html"])
                self.assertEqual(tg_v2["rumble_title_en"], tg_v2["youtube_title_en"])
                self.assertEqual(tg_v2["rumble_description_en"], tg_v2["youtube_description_en"])
                self.assertLessEqual(len(tg_v2["unified_title_en"]), 100)
                self.assertIn("TP5", tg_v2["unified_title_en"])
                self.assertIn("Result", tg_v2["unified_title_en"])
                self.assertIn("Detected Price:", tg_v2["unified_description_en"])
                self.assertIn("Check the exact details inside this video!", tg_v2["unified_description_en"])
                self.assertIn("Subscribe and turn on notifications to watch live videos in real time.", tg_v2["unified_description_en"])
                self.assertNotIn("The exact scanner conditions", tg_v2["unified_description_en"])
                self.assertFalse(video_signal_v2._contains_non_english_cjk(tg_v2["unified_title_en"]))
                self.assertFalse(video_signal_v2._contains_non_english_cjk(tg_v2["unified_description_en"]))
                mla_audio_builder.assert_zero_tip_text(tg_v2["unified_title_en"] + "\n" + tg_v2["unified_description_en"])
                ml_kb = (tg_v2.get("multilang_reply_markup") or {}).get("inline_keyboard") or []
                ml_btns = [b for row in ml_kb for b in row]
                self.assertEqual(len(ml_btns), 2)
                self.assertIn("copy.html#", ml_btns[0].get("url", ""))
                self.assertTrue(ml_btns[1].get("url", "").endswith("/yt.html"))

            import inspect
            import notifier

            sg_sig = inspect.signature(notifier.send_telegram_single)
            self.assertIn("parse_mode", sg_sig.parameters)
            posted_payloads = []
            fake_resps = [
                mock.Mock(status_code=400, text="Bad Request: can't parse entities"),
                mock.Mock(status_code=200, text="ok"),
            ]
            with (
                mock.patch.object(notifier, "TELEGRAM_BOT_TOKEN", "tok"),
                mock.patch.object(notifier, "TELEGRAM_CHAT_ID", "123"),
                mock.patch.object(
                    notifier.requests,
                    "post",
                    side_effect=lambda u, json=None, timeout=12: posted_payloads.append(dict(json or {})) or fake_resps.pop(0),
                ),
                mock.patch.object(notifier.time, "sleep", return_value=None),
            ):
                self.assertTrue(notifier.send_telegram_single("<b>hello</b>", parse_mode="HTML"))
            self.assertEqual(posted_payloads[0].get("parse_mode"), "HTML")
            self.assertNotIn("parse_mode", posted_payloads[1])

            long_spec = video_signal_v2._build_v2_signal_narration_spec(
                sample_res, meta1, tps5, measured_durs={"profile": 18.0, "tp1": 16.0, "tp2": 15.0, "tp3": 15.0}
            )
            self.assertGreater(long_spec["total_sec"], 105.0)
            for idx_s in range(len(long_spec["segments"]) - 1):
                self.assertLess(long_spec["segments"][idx_s]["t1"], long_spec["segments"][idx_s + 1]["t0"])

            for lv in tps5:
                lv["yScaled"] = lv["price"]
            cfg_probe = {
                "symbol": "SOONUSDT",
                "base_coin": "SOON",
                "is_long": False,
                "isEn": True,
                "score": 93,
                "tf_name": "15m",
                "decimals": 4,
                "inFps": 8,
                "totalSec": spec["total_sec"],
                "entryPrice": 1.0,
                "entryStr": "1.0000",
                "slPrice": 0.94,
                "slStr": "0.9400",
                "entryY": 1.0,
                "slY": 0.94,
                "lowPiv": 0.9,
                "highPiv": 1.05,
                "upComp": 0.5,
                "downComp": 1.0,
                "candLowBound": 0.88,
                "candHighBound": 1.08,
                "slBound": 0.90,
                "topPad": 0.05,
                "tps": tps5,
                "tpTimings": {str(k): v for k, v in spec["tp_timings"].items()},
                "phaseBounds": spec["phase_bounds"],
                "aiNodes": [{"id": 0, "x": 180, "y": 220, "side": "L", "name": "AI SCORE", "val": "93 / 100", "bar": 93, "col": "#00ff9d", "order": 0, "freq": 5.0, "phase": 0.0, "spd": 1.0, "pOff": 0.0, "dir": 1}],
                "candles": [],
                "wsTail": [],
                "vol": [],
                "ma5": [],
                "ma9": [],
                "ma20": [],
                "tAll": [],
                "segs": [],
                "defaultSub": "$SOON · 15m LIVE SCAN",
            }
            en_html = video_signal_v2._render_v2_html(cfg_probe, tps5, meta1, None, lang="en")
            self.assertIn("$SOONUSDT.P", en_html)
            self.assertIn("15m CANDLES", en_html)
            self.assertIn(f"width:{video_signal_v2.V2_RIGHT_W}px", en_html)
            self.assertLess(video_signal_v2.V2_RIGHT_W, 500)
            # #1/#2/#3: 초기 화면에 스포일러 잠금(🔒 WAIT) + 동적 가로선/감지/SL 제어 + 시네마 자막(거래량 위) + 확대 폰트 검증
            self.assertIn("🔒 ••••", en_html)
            self.assertIn("🔒 WAIT", en_html)
            self.assertIn("syncPriceLine('detect'", en_html)
            self.assertIn("syncPriceLine('sl'", en_html)
            self.assertIn("syncPriceLine('tp'+k", en_html)
            self.assertIn("DISTANCE FROM DETECTION", en_html)
            self.assertIn("cinema-sub-wrap", en_html)
            self.assertIn(".sub-dock", en_html)
            self.assertNotIn('class="chap-bar"', en_html)
            self.assertIn("syncFrameIfNeeded", en_html)
            self.assertIn("placedBoxes", en_html)
            self.assertIn("rocket-arrow-grp", en_html)
            self.assertIn("rocket-flame", en_html)
            self.assertIn("v-shaft-body", en_html)
            self.assertIn("v-milestones", en_html)
            self.assertIn("flame-outer", en_html)
            self.assertIn("v-shaft-grad", en_html)
            self.assertIn("renderVerticalRocketVisual", en_html)
            self.assertIn("boxRightEdge - tagW", en_html)
            self.assertIn("title:''", en_html)
            self.assertNotIn("laneFracs", en_html)
            self.assertNotIn("bottom:128px", en_html)
            self.assertEqual(video_signal_v2.V2_CHAP_H, 0)
            self.assertEqual(video_signal_v2.V2_SUB_DOCK_H, 76)
            self.assertIn("font-size:28px", en_html)
            self.assertIn("font-size:20px", en_html)
            self.assertIn("font-size:16px", en_html)
            self.assertEqual(
                video_signal_v2.V2_TOP_H
                + video_signal_v2.V2_CHAP_H
                + video_signal_v2.V2_STAGE_H
                + video_signal_v2.V2_SUB_DOCK_H
                + video_signal_v2.V2_FOOT_H,
                1080,
            )
            self.assertIn(".tv-tag", en_html)
            self.assertIn("barSpacing: 4", en_html)
            self.assertIn("nCand * 0.62", en_html)
            self.assertEqual(video_signal_v2.V2_CHART_CANDLE_LIMIT, 260)
            self.assertLess(en_html.index('class="topbar"'), en_html.index('class="sub-dock"'))
            self.assertLess(en_html.index('class="sub-dock"'), en_html.index('id="chart-el"'))
            self.assertLess(en_html.index('id="chart-el"'), en_html.index('class="footbar"'))
            ko_html = video_signal_v2._render_v2_html(dict(cfg_probe, isEn=False), tps5, meta1, None, lang="ko_jp")
            self.assertIn("15m 시간봉", ko_html)
            self.assertIn("감지 후 도달 거리", ko_html)

            fake_snap_root = os.path.join(tmpdir, "v2_out")

            class _FakePage:
                def goto(self, *a, **kw):
                    pass

                def wait_for_function(self, *a, **kw):
                    pass

                def wait_for_timeout(self, *a, **kw):
                    pass

                def evaluate(self, *a, **kw):
                    pass

                def screenshot(self, path=None, **kw):
                    if path:
                        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                        with open(path, "wb") as f:
                            f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

            class _FakeBrowser:
                def new_page(self, **kw):
                    return _FakePage()

                def close(self):
                    pass

            class _FakePW:
                def __enter__(self):
                    self.chromium = mock.Mock()
                    self.chromium.launch.return_value = _FakeBrowser()
                    return self

                def __exit__(self, *a):
                    pass

            import sys
            import types

            fake_pw_mod = types.ModuleType("playwright")
            fake_pw_sync = types.ModuleType("playwright.sync_api")
            fake_pw_sync.sync_playwright = lambda: _FakePW()
            fake_pw_mod.sync_api = fake_pw_sync

            captured_synth_calls = []

            def _rec_synth(txt, mp3_p, lang="en", max_slot_sec=None, fixed_atempo=None):
                captured_synth_calls.append((max_slot_sec, fixed_atempo))
                return (True, 8.2, "")

            with (
                mock.patch.dict(sys.modules, {"playwright": fake_pw_mod, "playwright.sync_api": fake_pw_sync}),
                mock.patch.object(video_signal_v2.shutil, "which", return_value="/usr/bin/ffmpeg"),
                mock.patch.object(video_signal_v2, "_ensure_playwright", return_value=True),
                mock.patch.object(video_signal_v2, "fetch_coin_meta", return_value=meta1),
                mock.patch.object(video_signal_v2, "download_coin_icon_b64", return_value=None),
                mock.patch.object(video_signal_v2, "_load_signal_chart_df", return_value=(None, "15")),
                mock.patch.object(video_signal_v2, "fetch_exact_bybit_klines", return_value=None) as kline_mock,
                mock.patch.object(video_signal_v2, "synth_bull_voice_v2", side_effect=_rec_synth),
                mock.patch.object(video_signal_v2, "render_bgm_sfx_bed", return_value=(True, "")),
                mock.patch.object(video_signal_v2, "mix_bed_with_tts_track", return_value=(True, "")),
                mock.patch.object(video_signal_v2, "encode_16x9_mp4_with_audio", return_value=(b"\x00\x00\x00\x18ftypmp42", "")),
            ):
                v2_out = video_signal_v2.generate_signal_chart_video_bytes_v2(
                    sample_res, lang="en", out_root=fake_snap_root, allow_synthetic_candles=True
                )
            self.assertIsNotNone(v2_out)
            self.assertEqual(v2_out["width"], 1920)
            self.assertEqual(v2_out["height"], 1080)
            self.assertGreaterEqual(v2_out["duration"], 102.0)
            self.assertTrue(all(ms is None and fa == 1.10 for ms, fa in captured_synth_calls))  # 균일 1.1배속 검증
            self.assertTrue(any(c.args[1] == "15" and c.kwargs.get("limit") == 260 for c in kline_mock.call_args_list))  # 15분봉 260봉 우선 조회 확인
            with (
                mock.patch.object(video_signal_v2, "fetch_exact_bybit_klines", return_value=None),
                mock.patch.object(video_signal_v2, "_load_signal_chart_df", return_value=(None, "15")),
            ):
                df_syn, tf_syn = video_signal_v2._load_v2_15m_chart_df("SOONUSDT", False, allow_synthetic_candles=True, orig_price=1.0)
                self.assertEqual(tf_syn, "15")
                self.assertEqual(len(df_syn), 260)
            self.assertEqual(v2_out["lang"], "en")
            self.assertEqual(v2_out["unified_platforms"], ["x", "rumble", "youtube"])
            self.assertTrue(os.path.exists(v2_out["snapshot_path"]))
            self.assertTrue(os.path.exists(v2_out["recipe_path"]))
            with open(v2_out["recipe_path"], "r", encoding="utf-8") as rf:
                rec_doc = json.load(rf)
            self.assertGreaterEqual(rec_doc["total_sec"], 102.0)
            self.assertEqual(rec_doc["master_lang"], "en")
            self.assertEqual(
                rec_doc["active_locales"],
                ["en", "ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"],
            )
            self.assertTrue(any(x["key"] == "bull_snort" and abs(x["at"] - rec_doc["bull_snort_at"]) < 0.02 for x in rec_doc["sfx_schedule"]))

            # V2 포착 텔레그램 발송 검증: X는 버튼 전용(별도 X 원문 텍스트 미발송), Rumble·YouTube는 1개 통합 영문 복사 + 8개국 버튼 발송
            sig_vids, sig_texts = [], []
            fake_sig_ntf = mock.Mock()
            fake_sig_ntf.send_telegram_photo_with_caption.return_value = True
            fake_sig_ntf.send_telegram_video_with_caption.side_effect = lambda *a, **kw: sig_vids.append(kw) or True
            fake_sig_ntf.send_telegram_single.side_effect = lambda txt, **kw: sig_texts.append((txt, kw)) or True
            video_signal_v2._dispatch_v2_signal_to_telegram(
                v2_out, sample_res, "SOON", lg="en", rec_meta=rec_doc, notif_mod=fake_sig_ntf
            )
            self.assertEqual(len(sig_vids), 1)
            self.assertIsNotNone(sig_vids[0].get("reply_markup"))
            self.assertEqual(len(sig_texts), 1)
            self.assertIn("Rumble · YouTube 공용 영문 업로드 1탭 복사", sig_texts[0][0])
            self.assertEqual(sig_texts[0][1].get("parse_mode"), "HTML")
            self.assertIsNone(sig_texts[0][1].get("reply_markup"))
            self.assertFalse(any("X 영문 포스팅 원문" in t[0] for t in sig_texts))

    def test_step3_mla_and_weekly_report_builders(self):
        import tempfile
        import json
        import config
        import copy_master
        import mla_audio_builder
        import weekly_report_builder

        self.assertTrue(getattr(config, "USE_SIGNAL_VIDEO_V2", False))

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) mla_audio_builder: _base_coin_str 튜플 언팩 + data URI 이중접두사 없음 + 5국 메타 + 0% 팁 + 번체 zh-TW
            self.assertEqual(mla_audio_builder._base_coin_str("1000PEPEUSDT"), "1000PEPE")
            fake_uri = "data:image/png;base64,AAAA"
            badge_uri_html = mla_audio_builder._coin_badge_html({"base_coin": "SOON"}, fake_uri, size=80)
            self.assertIn(f'src="{fake_uri}"', badge_uri_html)
            self.assertNotIn("data:image/png;base64,data:", badge_uri_html)

            rec_dir = os.path.join(tmpdir, "audio_recipes")
            os.makedirs(rec_dir, exist_ok=True)
            rec_path = os.path.join(rec_dir, "SOONUSDT_1796000000_signal.json")
            sample_recipe = {
                "symbol": "SOONUSDT",
                "base_coin": "SOON",
                "total_sec": 102.0,
                "sfx_schedule": [{"key": "bull_snort", "at": 1.05, "vol": 0.72}],
                "chapters": [
                    {"t": 0.0, "label_en": "Hook"},
                    {"t": 8.0, "label_en": "Overview"},
                    {"t": 24.0, "label_en": "Zone"},
                    {"t": 36.0, "label_en": "TP1-TP5"},
                    {"t": 84.0, "label_en": "Teaser"},
                ],
                "display_tps": [
                    {"tier": 1, "pct": 6.0, "price": 1.06, "price_str": "1.0600"},
                    {"tier": 2, "pct": 12.0, "price": 1.12, "price_str": "1.1200"},
                    {"tier": 3, "pct": 20.0, "price": 1.20, "price_str": "1.2000"},
                    {"tier": 4, "pct": 32.0, "price": 1.32, "price_str": "1.3200"},
                    {"tier": 5, "pct": 50.0, "price": 1.50, "price_str": "1.5000"},
                ],
                "coin_meta": {"symbol": "SOONUSDT", "base_coin": "SOON", "sector": "Layer 2", "icon_url": ""},
                "segments": [
                    {
                        "key": "hook",
                        "t0": 1.2,
                        "t1": 7.6,
                        "tts_en": "Bullish alert on SOON up to plus 50 percent TP5.",
                        "tts_ko": "SOON 종목 실시간 포착, 최대 TP5 플러스 50퍼센트입니다.",
                        "tts_ja": "SOONを検出！最大TP5プラス50パーセントです。",
                        "tts_de": "SOON Signal erkannt bis plus 50 Prozent bei TP5.",
                        "tts_zh_tw": "即時偵測到 SOON，延伸目標高達 TP5 正 50%！",
                        "tts_es": "¡Alerta en SOON hasta más 50 por ciento en TP5!",
                        "tts_ar": "تنبيه صعودي لعملة SOON حتى موجب 50 بالمئة.",
                        "tts_fr": "Alerte SOON jusqu'à plus 50 pour cent sur TP5.",
                        "tts_ru": "Сигнал по SOON до плюс 50 процентов на TP5.",
                        "tts_pt_br": "Alerta SOON até mais 50 por cento no TP5.",
                    }
                ],
            }
            with open(rec_path, "w", encoding="utf-8") as rf:
                json.dump(sample_recipe, rf, ensure_ascii=False)

            found_rec = mla_audio_builder.find_latest_signal_recipe("SOON", recipes_dir=rec_dir)
            self.assertEqual(found_rec, rec_path)

            mla_sig_dir = os.path.join(tmpdir, "mla_sig")

            def _fake_synth_mla(text, out_mp3, lang="en", max_slot_sec=None, fixed_atempo=None):
                os.makedirs(os.path.dirname(os.path.abspath(out_mp3)), exist_ok=True)
                with open(out_mp3, "wb") as f:
                    f.write(b"ID3" + b"\x00" * 512)
                return True, 3.0, ""

            def _fake_mix(bed_wav, tts_tracks, total_sec, out_audio_path, codec="mp3", bitrate="192k"):
                os.makedirs(os.path.dirname(os.path.abspath(out_audio_path)), exist_ok=True)
                with open(out_audio_path, "wb") as f:
                    f.write(b"ID3" + b"\x01" * 1024)
                return True, ""

            def _fake_bed(out_wav, total_sec, sfx_tracks, bgm_wav=None, bgm_vol=0.14):
                os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
                with open(out_wav, "wb") as f:
                    f.write(b"RIFF" + b"\x00" * 256)
                return True, ""

            def _fake_thumb_png(html_doc, out_png_path, width=1920, height=1080):
                mla_audio_builder.assert_zero_tip_text(html_doc)
                os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
                with open(out_png_path, "wb") as f:
                    f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
                return True

            with (
                mock.patch.object(mla_audio_builder, "render_bgm_sfx_bed", side_effect=_fake_bed),
                mock.patch.object(mla_audio_builder, "synth_bull_voice_v2", side_effect=_fake_synth_mla),
                mock.patch.object(mla_audio_builder, "mix_bed_with_tts_track", side_effect=_fake_mix),
                mock.patch.object(mla_audio_builder, "render_thumbnail_png_from_html", side_effect=_fake_thumb_png),
            ):
                sig_pack = mla_audio_builder.build_signal_mla_pack(
                    rec_path, out_dir=mla_sig_dir, synth_audio=True, render_thumbs=True
                )
            self.assertEqual(
                set(sig_pack["audio_files"].keys()),
                {"ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"},
            )
            self.assertEqual(
                set(sig_pack["thumb_files"].keys()),
                {"en"},
            )
            self.assertTrue(os.path.exists(sig_pack["meta_txt_path"]))
            self.assertTrue(os.path.exists(sig_pack["meta_json_path"]))
            with open(sig_pack["meta_json_path"], "r", encoding="utf-8") as mf:
                meta_j = json.load(mf)
            # ZIP 메타 파일(txt/json/html)에는 영문(en) 제외 8개 외국어만 수록, SRT 자막은 영문(sub_en.srt) 포함 9개국 유지!
            self.assertEqual(
                set(meta_j.keys()),
                {"ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"},
            )
            self.assertNotIn("en", meta_j)
            self.assertIn("en", sig_pack["meta_i18n"])
            self.assertIn("en", sig_pack["srt_files"])
            self.assertTrue(Path(sig_pack["meta_txt_path"]).read_bytes().startswith(b"\xef\xbb\xbf"))
            with open(sig_pack["meta_txt_path"], "r", encoding="utf-8-sig") as tf:
                meta_txt_blob = tf.read()
            self.assertNotIn("[EN ·", meta_txt_blob)
            mla_audio_builder.assert_zero_tip_text(meta_txt_blob)
            self.assertFalse(mla_audio_builder.contains_simplified_cn(meta_j["zh_tw"]["title"] + meta_j["zh_tw"]["description"]))
            self.assertIn("00:00", sig_pack["meta_i18n"]["en"]["description"])
            self.assertIn("Detected Price:", sig_pack["meta_i18n"]["en"]["description"])
            self.assertIn("Max Reference Result (TP5):", sig_pack["meta_i18n"]["en"]["description"])
            self.assertNotIn("ttm", sig_pack["meta_i18n"]["en"]["description"].lower())
            for lk_m, blk_m in sig_pack["meta_i18n"].items():
                self.assertLessEqual(len(blk_m["title"]), 100, f"{lk_m} title > 100 chars: {blk_m['title']}")

            for lcode in ("en", "ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"):
                th_html = mla_audio_builder.render_signal_thumbnail_html(
                    "SOONUSDT", "SOON", sample_recipe["display_tps"], sample_recipe["coin_meta"], icon_b64=fake_uri, lang=lcode
                )
                self.assertIn("window.renderCyberBull3D", th_html)
                self.assertIn("'heart'", th_html)
                self.assertIn("BULLISH COIN SCANNER", th_html)
                self.assertIn("MAX RESULT TP5", th_html)
                self.assertNotIn("LIVE DETECTION", th_html)
                self.assertIn("$SOON", th_html)
                self.assertNotIn("('SOON'", th_html)
                self.assertNotIn('dir="rtl"', th_html)
                mla_audio_builder.assert_zero_tip_text(th_html)

            # 2) weekly_report_builder: 명령 파서 + TOP3 SL 배제 + Monday Regret Score TOP 2
            parsed_top3 = weekly_report_builder.parse_manual_picks_cmd("/top3 soon beam link")
            self.assertEqual(parsed_top3["mode"], "top3")
            self.assertEqual(parsed_top3["picks"], ["SOONUSDT", "BEAMUSDT", "LINKUSDT"])

            parsed_mon = weekly_report_builder.parse_manual_picks_cmd("/monday --top2 soon beam --missed aero vvv")
            self.assertEqual(parsed_mon["mode"], "monday")
            self.assertEqual(parsed_mon["top2"], ["SOONUSDT", "BEAMUSDT"])
            self.assertEqual(parsed_mon["missed"], ["AEROUSDT", "VVVUSDT"])

            now_ts = 1796600000.0
            synth_state = {
                "signal_episodes": {
                    "SLBAITUSDT:1": {
                        "symbol": "SLBAITUSDT",
                        "sl_alerted": True,
                        "max_favorable_pct": 55.0,
                        "created_at": now_ts - 2 * 86400,
                        "closed_at": now_ts - 86400,
                    },
                    "GAPSLUSDT:1": {
                        "symbol": "GAPSLUSDT",
                        "defense_gap_sl": True,
                        "max_favorable_pct": 42.0,
                        "created_at": now_ts - 2 * 86400,
                    },
                    "SOONUSDT:1": {
                        "symbol": "SOONUSDT",
                        "price": 1.0,
                        "stop_price": 0.94,
                        "tp1": 1.06,
                        "tp2": 1.12,
                        "tp3": 1.24,
                        "tp1_hit": True,
                        "tp2_hit": True,
                        "tp3_hit": True,
                        "max_favorable_pct": 48.2,
                        "track_type": "TRACK_A",
                        "score": 94,
                        "vol_mult": 2.9,
                        "oi_ratio": 16.5,
                        "funding_pct": -0.015,
                        "created_at": now_ts - 3 * 86400,
                        "closed_at": now_ts - 86400,
                    },
                    "BEAMUSDT:1": {
                        "symbol": "BEAMUSDT",
                        "price": 0.02,
                        "tp1_hit": True,
                        "tp2_hit": True,
                        "tp3_hit": True,
                        "max_favorable_pct": 35.1,
                        "track_type": "TRACK_G",
                        "score": 92,
                        "created_at": now_ts - 2 * 86400,
                        "closed_at": now_ts - 43200,
                    },
                    "LINKUSDT:1": {
                        "symbol": "LINKUSDT",
                        "price": 15.0,
                        "tp1_hit": True,
                        "tp2_hit": True,
                        "tp3_hit": True,
                        "max_favorable_pct": 22.4,
                        "track_type": "TRACK_B",
                        "score": 91,
                        "created_at": now_ts - 4 * 86400,
                        "closed_at": now_ts - 86400,
                    },
                    "EXTRAUSDT:1": {
                        "symbol": "EXTRAUSDT",
                        "price": 2.0,
                        "tp1_hit": True,
                        "max_favorable_pct": 14.0,
                        "created_at": now_ts - 4 * 86400,
                        "closed_at": now_ts - 86400,
                    },
                    "AEROUSDT:1": {
                        "symbol": "AEROUSDT",
                        "price": 1.2,
                        "stop_price": 1.12,
                        "sl_alerted": True,
                        "max_favorable_pct": 9.8,
                        "score": 94,
                        "btc_1h_pct": -1.4,
                        "created_at": now_ts - 3 * 86400,
                        "sl_at": now_ts - 2 * 86400,
                    },
                    "VVVUSDT:1": {
                        "symbol": "VVVUSDT",
                        "price": 4.0,
                        "stop_price": 3.74,
                        "sl_alerted": True,
                        "max_favorable_pct": 6.4,
                        "score": 91,
                        "created_at": now_ts - 3 * 86400,
                        "sl_at": now_ts - 2 * 86400,
                    },
                },
                "tracked": {},
            }
            synth_pm_db = {
                "records": [
                    {
                        "symbol": "AEROUSDT",
                        "autopsy_type": "EARLY_ENTRY",
                        "autopsy_post_high_pct": 26.5,
                        "max_favorable_pct": 9.8,
                        "cause": "STOP_HUNT_SWEEP",
                        "btc_1h_pct": -1.4,
                        "rsi6_15m": 62.0,
                        "funding_pct": -0.02,
                        "oi_ratio": 14.2,
                        "actual_sl_pct": -6.5,
                        "sl_at": now_ts - 2 * 86400,
                    },
                    {
                        "symbol": "VVVUSDT",
                        "autopsy_type": "SIDEWAYS_CHOP",
                        "autopsy_post_high_pct": 14.0,
                        "max_favorable_pct": 12.2,
                        "cause": "PRE_TP2_REVERSAL",
                        "btc_1h_pct": -0.9,
                        "rsi6_15m": 68.4,
                        "funding_pct": 0.01,
                        "oi_ratio": 11.5,
                        "actual_sl_pct": -6.3,
                        "sl_at": now_ts - 2 * 86400,
                    },
                ],
                "wins": [],
            }

            norm_ckb = weekly_report_builder._normalize_peak_pick({
                "symbol": "CKBUSDT",
                "entry_price": 0.00093,
                "initial_stop_price": 0.000744,
                "stop_price": 0.001866,
                "tps": [0.001265, 0.001581, 0.002346],
                "max_high_price": 0.00212,
                "max_favorable_pct": 127.96,
                "sl_pct": 20.0,
                "track_type": "TRACK_D",
                "created_at": now_ts - 4 * 86400,
                "peak_ts_ms": int((now_ts - 86400) * 1000),
            })
            self.assertAlmostEqual(norm_ckb["price"], 0.00093, places=6)
            self.assertAlmostEqual(norm_ckb["stop_price"], 0.000744, places=6)
            self.assertAlmostEqual(norm_ckb["tp1"], 0.001265, places=6)
            self.assertAlmostEqual(norm_ckb["peak_price"], 0.00212, places=6)
            self.assertEqual(norm_ckb["sl_pct"], -20.0)

            # 미마감 활성 포지션(+99% 진행 중)은 익절4/월요 TOP 2에서 철저 배제되고 마감 완료 종목만 선별
            synth_state["tracked"] = {
                "OPEN99USDT": {
                    "symbol": "OPEN99USDT",
                    "entry_price": 1.0,
                    "tp1_hit": True,
                    "tp2_hit": True,
                    "tp3_hit": True,
                    "max_favorable_pct": 99.5,
                    "track_type": "TRACK_A",
                    "score": 96,
                    "created_at": now_ts - 86400,
                }
            }
            top4_picks = weekly_report_builder.select_top3_peak_picks(synth_state, now_ts=now_ts)
            self.assertEqual([x["symbol"] for x in top4_picks], ["SOONUSDT", "BEAMUSDT", "LINKUSDT", "EXTRAUSDT"])
            self.assertNotIn("OPEN99USDT", [x["symbol"] for x in top4_picks])
            self.assertFalse(any(x.get("sl_alerted") for x in top4_picks))

            mon_sel = weekly_report_builder.select_monday_picks(synth_state, synth_pm_db, now_ts=now_ts)
            self.assertEqual([x["symbol"] for x in mon_sel["top2"]], ["SOONUSDT", "BEAMUSDT"])
            self.assertNotIn("OPEN99USDT", [x["symbol"] for x in mon_sel["top2"]])
            self.assertEqual(mon_sel["missed2"][0]["symbol"], "AEROUSDT")
            self.assertEqual(mon_sel["missed2"][0]["autopsy_type"], "EARLY_ENTRY")
            self.assertEqual(mon_sel["missed2"][0]["autopsy_post_high_pct"], 26.5)
            # 월요 아쉬운 손절 교훈에 개인 비공개 트레일링 문구가 노출되지 않음을 검증
            for m_item in mon_sel["missed2"]:
                for lk_msg in ("lesson_en", "lesson_ko", "lesson_ja", "lesson_de", "lesson_zh_tw"):
                    txt_l = str(m_item.get(lk_msg) or "").lower()
                    for banned_tr in ("trailing", "트레일링", "トレーリング", "移動止盈"):
                        self.assertNotIn(banned_tr, txt_l)

            # TP1 미도달(최고가 +8.5% 달성 후 전략 종료) 종목의 영상 대본/자막/챕터 정직 표현 검증
            no_tp1_pick = weekly_report_builder._normalize_peak_pick({
                "symbol": "NOTP1USDT",
                "entry_price": 1.0,
                "tps": [1.10, 1.18, 1.28],
                "max_high_price": 1.085,
                "max_favorable_pct": 8.5,
                "tp1_hit": False,
                "tp2_hit": False,
                "tp3_hit": False,
                "track_type": "TRACK_A",
                "score": 91,
                "created_at": now_ts - 2 * 86400,
                "closed_at": now_ts - 3600,
            })
            self.assertFalse(no_tp1_pick["tp1_hit"])
            self.assertEqual(weekly_report_builder._resolve_pick_tp_stage(no_tp1_pick), 0)
            bnd_notp1 = weekly_report_builder.build_report_script_bundle(
                "top3", {"date_str": "2026-12-18", "picks": [no_tp1_pick]}
            )
            rep_seg0 = next(s for s in bnd_notp1["segments"] if s["key"] == "top3_0_replay")
            rev_seg0 = next(s for s in bnd_notp1["segments"] if s["key"] == "top3_0_reveal")
            self.assertIn("TP1 미도달", rep_seg0["tts_ko"])
            self.assertIn("8.5", rep_seg0["tts_ko"])
            self.assertIn("short of TP1", rep_seg0["tts_en"])
            self.assertNotIn("TP3", rep_seg0["tts_en"])
            self.assertNotIn("TP3", rev_seg0["tts_ko"])
            self.assertIn("Short of TP1", bnd_notp1["chapters"][2]["label_en"])

            # 2-B) 260봉 캔들 Loader V2 호환 검증 (winners & missed2 동일 규격)
            syn_c, syn_ent = weekly_report_builder._make_synthetic_candles(1.0, is_missed=True)
            self.assertEqual(len(syn_c), 260)
            self.assertGreaterEqual(syn_ent, 24)
            self.assertIn("ma20", syn_c[-1])
            self.assertIn("v", syn_c[-1])

            for r_mode, expected_dur in (("top3", 272.0), ("monday", 242.0)):
                rep = weekly_report_builder.generate_weekly_report(
                    mode=r_mode,
                    state=synth_state,
                    pm_db=synth_pm_db,
                    out_root=tmpdir,
                    allow_synthetic_candles=True,
                    render_video=False,
                    render_mla=True,
                    send_telegram=False,
                    now_ts=now_ts,
                )
                self.assertEqual(rep["total_sec"], expected_dur)
                bnd = rep["bundle"]
                self.assertEqual(bnd["intro_sec"], 2.0)
                self.assertEqual(bnd["chapters"][0]["t"], 0.0)
                self.assertEqual(bnd["chapters"][1]["t"], 2.0)
                self.assertEqual(bnd["sfx_schedule"][0]["key"], "bull_snort")
                self.assertEqual(bnd["sfx_schedule"][0]["at"], 2.40)
                self.assertTrue(os.path.exists(rep["upload_texts_path"]))
                with open(rep["upload_texts_path"], "r", encoding="utf-8") as uf:
                    mla_audio_builder.assert_zero_tip_text(uf.read())
                for sg in bnd["segments"]:
                    self.assertTrue(sg.get("sub_en"))
                    self.assertTrue(sg.get("sub_ko_jp"))
                    for lk in ("tts_en", "tts_ko", "tts_ja", "tts_de", "tts_zh_tw", "tts_es", "tts_ar", "tts_fr", "tts_ru", "tts_pt_br", "sub_en", "sub_ko_jp"):
                        self.assertTrue(sg.get(lk), f"missing {lk} on {r_mode}")
                        mla_audio_builder.assert_zero_tip_text(sg[lk])
                    self.assertFalse(mla_audio_builder.contains_simplified_cn(sg["tts_zh_tw"]))

                x_rep_map = weekly_report_builder._build_report_x_copy(r_mode, bnd)
                self.assertEqual(set(x_rep_map.keys()), {"en"})
                self.assertLessEqual(copy_master.count_hashtags(x_rep_map["en"]), 2)
                mla_audio_builder.assert_zero_tip_text(x_rep_map["en"])
                self.assertNotIn("TP3", x_rep_map["en"])
                if r_mode == "top3":
                    self.assertIn("TOP 4 PEAK Runners", x_rep_map["en"])
                    self.assertNotIn("Weekly", x_rep_map["en"])
                    self.assertIn("Exact scanner detection reasons are revealed in the full video!", x_rep_map["en"])
                    self.assertIn("Did you find these scanner outputs helpful?", x_rep_map["en"])
                else:
                    self.assertIn("Monday Review", x_rep_map["en"])
                    self.assertIn("exact scanner detection reasons", x_rep_map["en"])

                # 통일 영문 하트 황소봇 썸네일 HTML 및 bed_wav 재사용 8개국 더빙/9개국 메타 MLA 팩 검증
                for lcode in ("en", "ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"):
                    rth = mla_audio_builder.render_report_thumbnail_html(bnd, mode=r_mode, lang=lcode)
                    self.assertIn("window.renderCyberBull3D", rth)
                    self.assertIn("'heart'", rth)
                    self.assertIn("$SOON", rth)
                    if r_mode == "top3":
                        self.assertIn("TOP 4 PEAK WINNERS", rth)
                        self.assertIn("$EXTRA", rth)
                        self.assertIn("SCANNER DETECTION CONDITIONS REVEALED", rth)
                    else:
                        self.assertIn("MISSED 2 · STOP LOSS", rth)
                        self.assertNotIn("TOP 4 PEAK WINNERS", rth)
                    mla_audio_builder.assert_zero_tip_text(rth)

                rep_bed = os.path.join(rep["out_dir"], "sfx_bgm_bed.wav")
                _fake_bed(rep_bed, expected_dur, [])
                with (
                    mock.patch.object(mla_audio_builder, "synth_bull_voice_v2", side_effect=_fake_synth_mla),
                    mock.patch.object(mla_audio_builder, "mix_bed_with_tts_track", side_effect=_fake_mix),
                    mock.patch.object(mla_audio_builder, "render_thumbnail_png_from_html", side_effect=_fake_thumb_png),
                ):
                    rmla = mla_audio_builder.build_report_mla_pack(
                        bnd, bed_wav_path=rep_bed, total_sec=expected_dur, out_dir=rep["out_dir"], mode=r_mode
                    )
                self.assertEqual(
                    set(rmla["audio_files"].keys()),
                    {"ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"},
                )
                self.assertEqual(set(rmla["thumb_files"].keys()), {"en"})
                self.assertEqual(
                    set(rmla["meta_i18n"].keys()),
                    {"en", "ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"},
                )

                probe_items = [
                    {
                        "symbol": "SOONUSDT",
                        "baseCoin": "SOON",
                        "isMissed": False,
                        "price": 1.0,
                        "stopPrice": 0.94,
                        "tp1": 1.06,
                        "tp2": 1.12,
                        "tp3": 1.24,
                        "peakPct": 48.2,
                        "slPct": -6.0,
                        "maxFavorablePct": 48.2,
                        "postHighPct": 0.0,
                        "btc1hPct": 0.5,
                        "rsi6": 62.0,
                        "fundingPct": -0.015,
                        "oiRatio": 16.5,
                        "autopsyType": "",
                        "cause": "",
                        "lessonEn": "",
                        "lessonKo": "",
                        "trackShort": "Track A · TTM Squeeze Delta",
                        "trackKo": "Track A · TTM 스퀴즈·델타",
                        "score": 94,
                        "volMult": 2.9,
                        "reasons": ["Track A Confirmed"],
                        "iconB64": fake_uri,
                        "snapshotB64": "",
                        "candles": syn_c,
                        "entryBarIdx": syn_ent,
                    },
                    {
                        "symbol": "AEROUSDT",
                        "baseCoin": "AERO",
                        "isMissed": True,
                        "price": 1.2,
                        "stopPrice": 1.12,
                        "tp1": 1.27,
                        "tp2": 1.34,
                        "tp3": 1.42,
                        "peakPct": 9.8,
                        "slPct": -6.5,
                        "maxFavorablePct": 9.8,
                        "postHighPct": 26.5,
                        "btc1hPct": -1.4,
                        "rsi6": 62.0,
                        "fundingPct": -0.02,
                        "oiRatio": 14.2,
                        "autopsyType": "EARLY_ENTRY",
                        "cause": "STOP_HUNT_SWEEP",
                        "lessonEn": "Stop-hunt sweep before rebound.",
                        "lessonKo": "헛털림 이후 반등 유형.",
                        "trackShort": "Track A",
                        "trackKo": "Track A",
                        "score": 94,
                        "volMult": 2.0,
                        "reasons": ["STOP_HUNT_SWEEP"],
                        "iconB64": fake_uri,
                        "snapshotB64": "",
                        "candles": syn_c,
                        "entryBarIdx": syn_ent,
                    },
                ]
                rep_html_en = weekly_report_builder.render_weekly_report_html(bnd, probe_items, lang="en")
                self.assertIn("window.renderCyberBull3D", rep_html_en)
                self.assertIn("LightweightCharts.createChart", rep_html_en)
                self.assertIn("cinema-sub-wrap", rep_html_en)
                self.assertIn(".sub-dock", rep_html_en)
                self.assertNotIn('class="chap-bar"', rep_html_en)
                self.assertIn("top:0px;height:76px", rep_html_en)
                self.assertEqual(weekly_report_builder.V2_SUB_DOCK_H, 76)
                self.assertLess(rep_html_en.index('class="topbar"'), rep_html_en.index('class="sub-dock"'))
                self.assertLess(rep_html_en.index('class="sub-dock"'), rep_html_en.index('id="chart-el"'))
                self.assertIn("placedBoxes", rep_html_en)
                self.assertIn("invScaleRep", rep_html_en)
                self.assertIn("rocket-arrow-grp", rep_html_en)
                self.assertIn("rocket-flame", rep_html_en)
                self.assertIn("renderVerticalRocketVisual", rep_html_en)
                self.assertIn("boxRightEdge - tagW", rep_html_en)
                self.assertIn("title:''", rep_html_en)
                self.assertNotIn("laneFracs", rep_html_en)
                self.assertNotIn("bottom:170px", rep_html_en)
                self.assertIn("barSpacing: 4", rep_html_en)
                self.assertIn("MA(5)", rep_html_en)
                self.assertIn("font-size:28px", rep_html_en)
                self.assertIn("width:480px", rep_html_en)
                mla_audio_builder.assert_zero_tip_text(rep_html_en)

                rep_html_ko = weekly_report_builder.render_weekly_report_html(bnd, probe_items, lang="ko_jp")
                self.assertIn("LightweightCharts.createChart", rep_html_ko)
                self.assertIn("cinema-sub-wrap", rep_html_ko)
                self.assertIn(".sub-dock", rep_html_ko)
                self.assertLess(rep_html_ko.index('class="sub-dock"'), rep_html_ko.index('id="chart-el"'))
                self.assertNotIn("bottom:170px", rep_html_ko)
                self.assertIn("시간봉", rep_html_ko)
                mla_audio_builder.assert_zero_tip_text(rep_html_ko)

            # 2-C) 한·일(ko_jp) + 영문(en) 2버전 영상 렌더링 & 텔레그램 동시 발송 모의 검증
            import sys
            import types

            class _FakeRepPage:
                def goto(self, *a, **kw):
                    pass

                def wait_for_function(self, *a, **kw):
                    pass

                def evaluate(self, *a, **kw):
                    pass

                def screenshot(self, path=None, **kw):
                    if path:
                        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                        with open(path, "wb") as f:
                            f.write(b"\xff\xd8\xff\xe0" + b"\x00" * 16)

            class _FakeRepBrowser:
                def new_page(self, **kw):
                    return _FakeRepPage()

                def close(self):
                    pass

            class _FakeRepPW:
                def __enter__(self):
                    self.chromium = mock.Mock()
                    self.chromium.launch.return_value = _FakeRepBrowser()
                    return self

                def __exit__(self, *a):
                    pass

            fake_pw_r = types.ModuleType("playwright")
            fake_pw_sync_r = types.ModuleType("playwright.sync_api")
            fake_pw_sync_r.sync_playwright = lambda: _FakeRepPW()
            fake_pw_r.sync_api = fake_pw_sync_r

            voice_calls = []
            tg_videos = []
            tg_photos = []
            tg_texts = []
            tg_docs = []
            mail_calls = []

            def _rec_voice(txt, out_mp3, lang="en", max_slot_sec=None, fixed_atempo=None):
                voice_calls.append((lang, fixed_atempo))
                return _fake_synth_mla(txt, out_mp3, lang=lang, max_slot_sec=max_slot_sec, fixed_atempo=fixed_atempo)

            def _rec_enc(img_pattern, out_mp4, total_sec, audio_path=None, **kw):
                os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
                data = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
                with open(out_mp4, "wb") as f:
                    f.write(data)
                return data, ""

            with (
                mock.patch.dict(sys.modules, {"playwright": fake_pw_r, "playwright.sync_api": fake_pw_sync_r}),
                mock.patch.object(weekly_report_builder.shutil, "which", return_value="/usr/bin/ffmpeg"),
                mock.patch.object(weekly_report_builder, "_ensure_playwright", return_value=True),
                mock.patch.object(weekly_report_builder, "generate_sfx_pack_v2", return_value={"bgm": "", "bull_snort": "", "whoosh": "", "lock": "", "tick": "", "tp1": "", "tp2": "", "tp3": ""}),
                mock.patch.object(weekly_report_builder, "render_bgm_sfx_bed", side_effect=_fake_bed),
                mock.patch.object(weekly_report_builder, "synth_bull_voice_v2", side_effect=_rec_voice),
                mock.patch.object(weekly_report_builder, "mix_bed_with_tts_track", side_effect=_fake_mix),
                mock.patch.object(weekly_report_builder, "encode_16x9_mp4_with_audio", side_effect=_rec_enc),
                mock.patch.object(weekly_report_builder, "_create_15s_teaser", return_value=True),
                mock.patch.object(weekly_report_builder, "render_thumbnail_png_from_html", side_effect=lambda h, p, **kw: _fake_thumb_png(h, p)),
                mock.patch.object(mla_audio_builder, "synth_bull_voice_v2", side_effect=_fake_synth_mla),
                mock.patch.object(mla_audio_builder, "mix_bed_with_tts_track", side_effect=_fake_mix),
                mock.patch.object(mla_audio_builder, "render_thumbnail_png_from_html", side_effect=_fake_thumb_png),
                mock.patch.object(weekly_report_builder.notifier, "send_telegram_video_with_caption", side_effect=lambda *a, **kw: tg_videos.append(kw) or True),
                mock.patch.object(weekly_report_builder.notifier, "send_telegram_photo_with_caption", side_effect=lambda *a, **kw: tg_photos.append(kw) or True),
                mock.patch.object(weekly_report_builder.notifier, "send_telegram_single", side_effect=lambda *a, **kw: tg_texts.append((a[0], kw)) or True),
                mock.patch.dict(os.environ, {"GENERATE_MULTILANG_DUB_AUDIO": "true"}, clear=False),
                mock.patch.object(weekly_report_builder.notifier, "send_telegram_document", side_effect=lambda b, **kw: tg_docs.append((b, kw)) or True),
                mock.patch.object(weekly_report_builder.notifier, "send_email_mla_pack", side_effect=lambda *a, **kw: mail_calls.append((a, kw)) or True),
            ):
                unified_rep = weekly_report_builder.generate_weekly_report(
                    mode="monday",
                    state=synth_state,
                    pm_db=synth_pm_db,
                    out_root=tmpdir,
                    allow_synthetic_candles=True,
                    render_video=True,
                    render_mla=True,
                    send_telegram=True,
                    now_ts=now_ts,
                )
            self.assertTrue(os.path.exists(unified_rep["video_path"]))
            self.assertFalse(unified_rep["video_ko_jp_path"] and os.path.exists(unified_rep["video_ko_jp_path"]))
            self.assertEqual(set(unified_rep["videos"].keys()), {"en"})
            self.assertEqual(set(unified_rep["mla"]["thumb_files"].keys()), {"en"})
            self.assertEqual(
                set(unified_rep["mla"]["audio_files"].keys()),
                {"ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"},
            )
            self.assertTrue(any(l == "en" and ft == 1.10 for l, ft in voice_calls))
            self.assertFalse(any(l == "ja" for l, ft in voice_calls))
            self.assertEqual(len(tg_videos), 1)
            self.assertIsNotNone(tg_videos[0].get("reply_markup"))
            self.assertIn("공용 영문차트 마스터", str(tg_videos[0].get("caption_text")))
            self.assertEqual(str(tg_videos[0].get("filename")), "monday_weekly_video.mp4")
            self.assertGreaterEqual(len(tg_photos), 1)
            self.assertIn("공용 영문 썸네일", str(tg_photos[0].get("caption_text")))
            self.assertEqual(len(tg_texts), 1)
            self.assertIn("Rumble · YouTube 공용 영문 업로드 1탭 복사", tg_texts[0][0])
            self.assertIn("<code>", tg_texts[0][0])
            self.assertIn("<pre>", tg_texts[0][0])
            self.assertIsNone(tg_texts[0][1].get("reply_markup"))
            self.assertFalse(any("=== X (" in t[0] for t in tg_texts))
            self.assertEqual(len(tg_docs), 0)
            self.assertEqual(len(mail_calls), 1)
            self.assertEqual(mail_calls[0][1].get("zip_filename"), "monday_youtube_mla_dub_srt_pack.zip")
            self.assertIn("copy.html#", str(mail_calls[0][1].get("copy_page_url") or ""))
            self.assertEqual(
                set(unified_rep["mla"]["srt_files"].keys()),
                {"en", "ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"},
            )

            # 2-b) 포착영상 V2 텔레그램 디스패치: 영문 1탭 복사 유지 + 8개국·스튜디오 버튼 제거 + .zip 텔레그램 미발송(지메일 백업 유지)
            import video_signal_v2 as _v2_chk
            v2_sent_texts = []
            v2_sent_docs = []
            v2_sent_mails = []
            fake_ntf = mock.Mock()
            fake_ntf.send_telegram_photo_with_caption.return_value = True
            fake_ntf.send_telegram_video_with_caption.return_value = True
            fake_ntf.send_telegram_single.side_effect = lambda txt, **kw: v2_sent_texts.append((txt, kw)) or True
            fake_ntf.send_telegram_document.side_effect = lambda b, **kw: v2_sent_docs.append((b, kw)) or True
            fake_ntf.send_email_mla_pack.side_effect = lambda **kw: v2_sent_mails.append(kw) or True
            _v2_chk._dispatch_v2_signal_to_telegram(
                {
                    "video": b"\x00\x00\x00\x18ftypmp42",
                    "thumb_bytes": b"\x89PNG\r\n\x1a\n",
                    "duration": 102.0,
                    "width": 1920,
                    "height": 1080,
                    "lang": "en",
                    "snapshot_path": "",
                    "recipe_path": "",
                    "display_tps": [],
                    "mla_zip_bytes": b"PK\x03\x04dummy",
                    "mla_zip_filename": "btc_signal_mla_dub_srt_pack.zip",
                    "mla_counts": {"audio": 0, "srt": 4},
                    "mla_audio_langs": [],
                },
                {"symbol": "BTCUSDT", "base_coin": "BTC", "price": 90000.0, "stop_price": 84600.0, "sl_pct": 6},
                "BTC",
                notif_mod=fake_ntf,
            )
            self.assertEqual(len(v2_sent_texts), 1)
            self.assertIn("Rumble · YouTube 공용 영문 업로드 1탭 복사", v2_sent_texts[0][0])
            self.assertIsNone(v2_sent_texts[0][1].get("reply_markup"))
            self.assertEqual(len(v2_sent_docs), 0)
            self.assertEqual(len(v2_sent_mails), 1)
            self.assertEqual(v2_sent_mails[0].get("zip_filename"), "btc_signal_mla_dub_srt_pack.zip")
            self.assertIn("copy.html#", str(v2_sent_mails[0].get("copy_page_url") or ""))

            # 3) 워크플로우 YAML 보안·정지방지(upload-artifact 0건, pull_request 0건, 임시파일 정리, STRATEGY_PARAMS_JSON) 검증
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            for wf_name, must_tokens in (
                ("test_v2_media.yml", ("workflow_dispatch", "video_signal_v2.py", "default: 'en'", "rm -rf snapshots audio_recipes", "STRATEGY_PARAMS_JSON")),
                ("weekly_video_report.yml", ("external_cron", "workflow_dispatch", "lightweight-charts.standalone.production.js", "--lang", "default: 'en'", "rm -rf weekly_outputs", "STRATEGY_PARAMS_JSON")),
                ("mla_dub_pack.yml", ("workflow_dispatch", "mla_audio_builder.py", "rm -rf mla_outputs", "ja,de,zh_tw,es,ar,fr,ru,pt_br")),
            ):
                wf_path = os.path.join(repo_root, ".github", "workflows", wf_name)
                self.assertTrue(os.path.exists(wf_path), f"missing workflow {wf_path}")
                with open(wf_path, "r", encoding="utf-8") as wf:
                    wf_txt = wf.read()
                for tok in must_tokens:
                    self.assertIn(tok, wf_txt)
                self.assertNotIn("upload-artifact", wf_txt)
                self.assertNotIn("pull_request:", wf_txt)

    def test_live_state_scanner_main_and_git_sync_roundtrip(self):
        import shutil
        import subprocess
        import inspect
        import scanner
        import state_manager
        import position_tracker
        import postmortem
        import api

        # 1) scan.yml 외부 크론(external_cron) 전담 + 중복 GitHub schedule 제거 + 230분(13800초) 예산 검증
        scan_yml_txt = (REPO_ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
        self.assertIn("external_cron", scan_yml_txt)
        self.assertNotIn("\n  schedule:\n", scan_yml_txt)
        self.assertIn("timeout-minutes: 255", scan_yml_txt)
        sig = inspect.signature(scanner.run_loop_mode)
        self.assertLessEqual(sig.parameters["max_budget_sec"].default, 14100)
        self.assertGreaterEqual(sig.parameters["max_budget_sec"].default, 13200)

        # 2) 실제 커밋된 state JSON + DNA + 포스트모템 기반으로 scanner.main() + _git_sync_state() 실전 왕복 검증
        with tempfile.TemporaryDirectory() as tmpdir:
            bare_dir = os.path.join(tmpdir, "origin.git")
            work_dir = os.path.join(tmpdir, "work")
            stage_dir = os.path.join(tmpdir, "stage")
            os.makedirs(stage_dir, exist_ok=True)
            subprocess.run(["git", "init", "--bare", "-b", "main", bare_dir], check=True, capture_output=True)
            subprocess.run(["git", "clone", bare_dir, work_dir], check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=work_dir, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=work_dir, check=True, capture_output=True)
            subprocess.run(["git", "checkout", "-B", "main"], cwd=work_dir, check=True, capture_output=True)

            for fn in (
                "bot_state_short.json",
                "bot_state_long.json",
                "postmortem_db.json",
                "top5_dna_profile.json",
                "analyzer_history.json",
                "market_cap_cache.json",
            ):
                src_p = REPO_ROOT / fn
                if src_p.exists():
                    shutil.copy2(src_p, os.path.join(work_dir, fn))

            subprocess.run(["git", "add", "."], cwd=work_dir, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=work_dir, check=True, capture_output=True)
            subprocess.run(["git", "push", "-u", "origin", "main"], cwd=work_dir, check=True, capture_output=True)

            orig_short = json.loads((REPO_ROOT / "bot_state_short.json").read_text(encoding="utf-8"))
            tracked_syms = [
                s for s, v in (orig_short.get("tracked") or {}).items()
                if isinstance(v, dict) and not (v.get("sl_alerted") or v.get("closed_alerted") or v.get("tp3_completed") or v.get("expired_closed"))
            ]
            self.assertTrue(len(tracked_syms) >= 1)
            prev_ts = int(orig_short["tracked"][tracked_syms[0]].get("last_checked_ts", 0))

            now_fake_ms = int(time.time() * 1000)

            def _fake_kline(symbol, interval="15", limit=150, **kw):
                base_p = 1.0
                for st_fn in ("bot_state_short.json", "bot_state_long.json"):
                    st_d = json.loads((REPO_ROOT / st_fn).read_text(encoding="utf-8"))
                    if symbol in (st_d.get("tracked") or {}):
                        base_p = float(st_d["tracked"][symbol].get("entry_price") or 1.0)
                        break
                step_ms = 60000 if str(interval) == "1" else (3600000 if str(interval) == "60" else 900000)
                n_b = min(int(limit or 60), 40)
                ts_list = [now_fake_ms - (n_b - idx) * step_ms for idx in range(n_b)]
                return pd.DataFrame({
                    "timestamp": ts_list,
                    "open": [base_p] * n_b,
                    "high": [base_p * 1.002] * n_b,
                    "low": [base_p * 0.998] * n_b,
                    "close": [base_p * 1.001] * n_b,
                    "volume": [1000.0] * n_b,
                })

            all_syms = set((json.loads((REPO_ROOT / "bot_state_short.json").read_text(encoding="utf-8")).get("tracked") or {}).keys()) | set(
                (json.loads((REPO_ROOT / "bot_state_long.json").read_text(encoding="utf-8")).get("tracked") or {}).keys()
            )
            fake_cands = [
                {
                    "symbol": s, "base_coin": s.replace("USDT", ""), "price": 1.0,
                    "turnover_m": 10.0, "oi_m": 2.0, "change_24h": 1.0, "funding_pct": 0.005,
                    "index_price": 1.0, "basis_pct": 0.0, "spread_pct": 0.02,
                    "next_funding_ts_ms": 0, "funding_interval_h": 8,
                }
                for s in sorted(all_syms)
            ]
            btc_df = pd.DataFrame({
                "timestamp": [now_fake_ms - (40 - idx) * 900000 for idx in range(40)],
                "open": [90000.0] * 40, "high": [90500.0] * 40, "low": [89500.0] * 40, "close": [90100.0] * 40, "volume": [1000.0] * 40,
            })

            old_cwd = os.getcwd()
            os.chdir(work_dir)
            postmortem.invalidate_cache()
            try:
                with (
                    mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}),
                    mock.patch.object(state_manager, "LOCAL_RUNTIME_CACHE", os.path.join(stage_dir, "runtime.json")),
                    mock.patch.object(state_manager, "GIT_STATE_STAGE_TMP", os.path.join(stage_dir, "git_clean.json")),
                    mock.patch.object(state_manager, "GIT_SHORT_STAGE_TMP", os.path.join(stage_dir, "short.json")),
                    mock.patch.object(state_manager, "GIT_LONG_STAGE_TMP", os.path.join(stage_dir, "long.json")),
                    mock.patch.object(state_manager, "GIT_PM_STAGE_TMP", os.path.join(stage_dir, "pm.json")),
                    mock.patch.object(state_manager, "READ_STATE_FILES", ["bot_state_short.json", "bot_state_long.json", os.path.join(stage_dir, "runtime.json")]),
                    mock.patch.object(api, "_ensure_dynamic_tradfi_blocklist", return_value=None),
                    mock.patch.object(scanner, "get_valid_bybit_linear_symbols", return_value=(all_syms, {s.replace("USDT", "") for s in all_syms})),
                    mock.patch.object(scanner, "get_scanner_candidates", return_value=(fake_cands, set(), set())),
                    mock.patch.object(scanner, "fetch_btc_reference_klines", return_value={"15m": btc_df, "1h": btc_df, "4h": btc_df, "1d": btc_df}),
                    mock.patch.object(scanner, "fetch_klines", return_value=btc_df),
                    mock.patch.object(scanner, "analyze_symbol", return_value=None),
                    mock.patch.object(scanner, "send_telegram_reliable", return_value=True),
                    mock.patch.object(position_tracker, "fetch_klines", side_effect=_fake_kline),
                    mock.patch.object(position_tracker, "fetch_klines_window", side_effect=_fake_kline),
                    mock.patch.object(position_tracker, "fetch_verified_1m_klines", side_effect=lambda s, **kw: _fake_kline(s, interval="1", limit=30)),
                ):
                    scanner.main(scan_long_term=True)
                    synced = state_manager._git_sync_state(force_short_sync=True)
                    self.assertTrue(synced)

                    after_short = json.loads(Path(work_dir, "bot_state_short.json").read_text(encoding="utf-8"))
                    new_ts = int(after_short["tracked"][tracked_syms[0]].get("last_checked_ts", 0))
                    self.assertGreater(new_ts, prev_ts)

                    log_out = subprocess.run(["git", "log", "main", "-n", "2", "--oneline"], cwd=bare_dir, capture_output=True, text=True, check=True).stdout
                    self.assertIn("chore: update scanner state [skip ci]", log_out)
            finally:
                os.chdir(old_cwd)
                postmortem.invalidate_cache()

    def test_github_actions_auto_recovery_gate_and_minimal_backup_crons(self):
        import importlib.util
        from datetime import datetime, timezone

        gate_path = REPO_ROOT / ".github" / "scripts" / "actions_gate.py"
        self.assertTrue(gate_path.exists())
        spec = importlib.util.spec_from_file_location("actions_gate", str(gate_path))
        gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate)

        # 1) 5개 정기 워크플로우에 외부 크론(external_cron) 전담(중복 GitHub schedule 제거) + permissions: {} 최소권한 + gate 잡 + job concurrency 분리 적용 확인
        for wf_name, must_tokens in (
            ("scan.yml", ("permissions: {}", "actions: read", "external_cron", "actions_gate.py --mode scan --workflow scan.yml --min-start-gap-min 215", "needs: gate", "bybit-scanner-media-test", "bybit-scanner-main", "fetch-depth: 20")),
            ("binance_daily.yml", ("permissions: {}", "actions: read", "external_cron", "actions_gate.py --mode daily", "needs: gate", "fetch-depth: 50")),
            ("weekly_report.yml", ("permissions: {}", "actions: read", "external_cron", "actions_gate.py --mode weekly", "needs: gate")),
            ("weekly_video_report.yml", ("permissions: {}", "actions: read", "external_cron", "actions_gate.py --mode weekly", "needs: gate")),
            ("youtube_capture_batch.yml", ("permissions: {}", "actions: read", "external_cron", "actions_gate.py --mode capture6h --workflow youtube_capture_batch.yml", "needs: gate")),
        ):
            txt = (REPO_ROOT / ".github" / "workflows" / wf_name).read_text(encoding="utf-8")
            self.assertNotIn("\n  schedule:\n", txt, f"{wf_name} should not keep duplicate GitHub schedule")
            for tok in must_tokens:
                self.assertIn(tok, txt, f"{wf_name} missing {tok}")

        now_u = datetime(2026, 12, 9, 1, 47, tzinfo=timezone.utc)

        # 2) scan: active scan 스킵 / media_test 전용은 무시 / 150분 이내 최근 성공 스킵 / 실패 후 즉시 재시도
        ok, _ = gate.evaluate_gate(
            "scan", "schedule", "200",
            [{"id": 150, "event": "schedule", "status": "in_progress", "run_started_at": "2026-12-09T00:17:00Z"}],
            now_utc=now_u,
        )
        self.assertFalse(ok)

        ok, _ = gate.evaluate_gate(
            "scan", "schedule", "200",
            [{"id": 151, "event": "workflow_dispatch", "status": "in_progress", "run_started_at": "2026-12-09T01:40:00Z"}],
            now_utc=now_u,
            jobs_fetcher=lambda _rid: {"jobs": [{"name": "media_test"}]},
        )
        self.assertTrue(ok)

        ok, _ = gate.evaluate_gate(
            "scan", "schedule", "200",
            [{"id": 149, "event": "schedule", "status": "completed", "conclusion": "success", "run_started_at": "2026-12-09T00:17:00Z"}],
            now_utc=now_u,
        )
        self.assertFalse(ok)

        ok, _ = gate.evaluate_gate(
            "scan", "schedule", "200",
            [{"id": 148, "event": "schedule", "status": "completed", "conclusion": "failure", "run_started_at": "2026-12-09T00:17:00Z"}],
            now_utc=now_u,
        )
        self.assertTrue(ok)

        # 동시 경합 시 작은 ID 우선 통과, 큰 ID 양보
        sib = [{"id": 201, "event": "schedule", "status": "in_progress", "run_started_at": "2026-12-09T01:46:50Z"}]
        self.assertTrue(gate.evaluate_gate("scan", "schedule", "200", sib, now_utc=now_u)[0])
        self.assertFalse(gate.evaluate_gate("scan", "schedule", "202", sib, now_utc=now_u)[0])

        # 3) daily: 같은 KST 날짜 성공 시 백업 스킵, 전날 성공 시 금일 실행 허용
        self.assertFalse(
            gate.evaluate_gate(
                "daily", "schedule", "300",
                [{"id": 290, "event": "schedule", "status": "completed", "conclusion": "success", "run_started_at": "2026-12-08T23:45:00Z"}],
                now_utc=datetime(2026, 12, 9, 1, 15, tzinfo=timezone.utc),
            )[0]
        )
        self.assertTrue(
            gate.evaluate_gate(
                "daily", "schedule", "300",
                [{"id": 289, "event": "schedule", "status": "completed", "conclusion": "success", "run_started_at": "2026-12-07T23:45:00Z"}],
                now_utc=datetime(2026, 12, 8, 23, 45, tzinfo=timezone.utc),
            )[0]
        )

        # 4) weekly: 수동 workflow_dispatch(top3 등)는 정기 스케줄을 막지 않음, 정기 schedule 성공은 18h 백업 스킵
        self.assertTrue(
            gate.evaluate_gate(
                "weekly", "schedule", "400",
                [{"id": 390, "event": "workflow_dispatch", "status": "completed", "conclusion": "success", "run_started_at": "2026-12-08T22:00:00Z"}],
                now_utc=datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc),
            )[0]
        )
        self.assertFalse(
            gate.evaluate_gate(
                "weekly", "schedule", "401",
                [{"id": 400, "event": "schedule", "status": "completed", "conclusion": "success", "run_started_at": "2026-12-09T00:05:00Z"}],
                now_utc=datetime(2026, 12, 9, 1, 20, tzinfo=timezone.utc),
            )[0]
        )
        self.assertTrue(gate.evaluate_gate("scan", "workflow_dispatch", "500", sib, now_utc=now_u, trigger_source="manual")[0])
        # 외부 크론(external_cron)은 이미 실행 중인 스캔이 있으면 중복 스킵, 없으면 통과
        self.assertFalse(gate.evaluate_gate("scan", "workflow_dispatch", "500", [{"id": 150, "event": "schedule", "status": "in_progress", "run_started_at": "2026-12-09T00:11:00Z"}], now_utc=now_u, trigger_source="external_cron")[0])
        self.assertTrue(gate.evaluate_gate("scan", "workflow_dispatch", "500", [], now_utc=now_u, trigger_source="external_cron")[0])

    def test_v2_live_scanner_connection_fallback_git_sync_and_optimizations(self):
        import json
        import shutil
        import subprocess
        import tempfile
        import time
        import api
        import config
        import scanner
        import state_manager
        import video_signal_v2
        import weekly_report_builder

        # 1) 실전 V2 기본 스위치 및 산출물 보존 상수 확인
        self.assertTrue(bool(getattr(config, "USE_SIGNAL_VIDEO_V2", False)))
        self.assertEqual(int(getattr(config, "V2_ARTIFACT_RETENTION_SEC", 0)), 16 * 86400)
        self.assertEqual(int(getattr(config, "V2_MAX_TRACKED_ARTIFACTS", 0)), 60)

        # 2) V2 실전 경로: 썸네일 + 16:9 공용 영문 영상(X버튼 전용) + Rumble/YouTube 1탭 HTML 발송 + V1 미호출
        now_ts = int(time.time())
        sample_res = {
            "symbol": "TESTUSDT",
            "base_coin": "TEST",
            "price": 1.25,
            "stop_price": 1.175,
            "sl_pct": 6,
            "tps": [1.35, 1.45, 1.56],
            "tp_pcts": [8.0, 16.0, 24.8],
            "score": 92,
            "created_at": now_ts,
        }
        disp_tps = [
            {"tier": 1, "pct": 8.0, "price": 1.35, "price_str": "1.3500", "yScaled": 1.35},
            {"tier": 2, "pct": 16.0, "price": 1.45, "price_str": "1.4500", "yScaled": 1.45},
            {"tier": 3, "pct": 24.8, "price": 1.56, "price_str": "1.5600", "yScaled": 1.56},
            {"tier": 4, "pct": 40.0, "price": 1.75, "price_str": "1.7500", "yScaled": 1.75},
            {"tier": 5, "pct": 65.0, "price": 2.06, "price_str": "2.0600", "yScaled": 2.06},
        ]

        captured_photos, captured_videos, captured_texts, v2_roots = [], [], [], []
        v1_called = []

        def fake_v2_gen(res_in, lang="en", out_root=".", allow_synthetic_candles=False):
            v2_roots.append((out_root, lang, allow_synthetic_candles))
            snap_p = os.path.join(out_root, "snapshots", f"TESTUSDT_{now_ts}.png")
            rec_p = os.path.join(out_root, "audio_recipes", f"TESTUSDT_{now_ts}_signal.json")
            os.makedirs(os.path.dirname(snap_p), exist_ok=True)
            os.makedirs(os.path.dirname(rec_p), exist_ok=True)
            Path(snap_p).write_bytes(b"\x89PNG\r\n\x1a\nFAKE")
            Path(rec_p).write_text(json.dumps({"symbol": "TESTUSDT", "coin_meta": {"sector": "AI"}}), encoding="utf-8")
            return {
                "video": b"FAKE_V2_MP4",
                "lang": "en",
                "width": 1920,
                "height": 1080,
                "duration": 104.2,
                "snapshot_path": snap_p,
                "recipe_path": rec_p,
                "display_tps": disp_tps,
                "res_effective": dict(res_in),
                "coin_meta": {"sector": "AI"},
                "icon_b64": None,
            }

        def fake_thumb(eff_res, out_res, out_png_path, rec_meta=None):
            Path(out_png_path).write_bytes(b"\x89PNG\r\n\x1a\nTHUMB")
            return True

        with (
            mock.patch.object(scanner.cfg, "USE_SIGNAL_VIDEO_V2", True),
            mock.patch.object(scanner, "generate_signal_chart_video_bytes_v2", side_effect=fake_v2_gen),
            mock.patch.object(scanner, "render_v2_signal_thumbnail_png", side_effect=fake_thumb),
            mock.patch.object(scanner, "generate_signal_chart_video_bytes", side_effect=lambda *a, **k: v1_called.append(1)),
            mock.patch.object(scanner, "send_telegram_photo_with_caption", side_effect=lambda b, caption_text="", **kw: captured_photos.append(caption_text) or True),
            mock.patch.object(scanner, "send_telegram_video_with_caption", side_effect=lambda b, caption_text="", reply_markup=None, **kw: captured_videos.append((caption_text, reply_markup, kw)) or True),
            mock.patch.object(scanner, "send_telegram_reliable", side_effect=lambda t, **kw: captured_texts.append((t, kw)) or True),
        ):
            meta_test = scanner._send_signal_media_and_forms(sample_res, is_test=True)

        self.assertEqual(meta_test["mode"], "v2")
        self.assertEqual(meta_test["snapshot_path"], "")
        self.assertEqual(meta_test["recipe_path"], "")
        self.assertEqual(len(v1_called), 0)
        self.assertNotEqual(v2_roots[0][0], ".")
        self.assertTrue(v2_roots[0][2])
        self.assertEqual(len(captured_photos), 1)
        self.assertIn("🧪 [테스트]", captured_photos[0])
        self.assertEqual(len(captured_videos), 1)
        self.assertIn("🧪 [테스트]", captured_videos[0][0])
        self.assertIsNotNone(captured_videos[0][1])
        self.assertEqual(len(captured_texts), 1)
        self.assertIn("Rumble · YouTube 공용 영문 업로드 1탭 복사", captured_texts[0][0])
        self.assertEqual(captured_texts[0][1].get("parse_mode"), "HTML")
        self.assertIsNone(captured_texts[0][1].get("reply_markup"))

        # 3) V2 예외 발생 시 V1 안전 자동 폴백 검증 (실전 알림 무누락)
        fb_videos = []
        with (
            mock.patch.object(scanner.cfg, "USE_SIGNAL_VIDEO_V2", True),
            mock.patch.object(scanner, "generate_signal_chart_video_bytes_v2", side_effect=RuntimeError("playwright_err")),
            mock.patch.object(scanner, "generate_signal_chart_video_bytes", return_value={"video": b"V1", "width": 1080, "height": 1440, "duration": 24}),
            mock.patch.object(scanner, "send_telegram_video_with_caption", side_effect=lambda b, filename="", **kw: fb_videos.append(filename) or True),
            mock.patch.object(scanner, "send_telegram_reliable", return_value=True),
            mock.patch.object(scanner, "build_x_post_message", return_value="xmsg"),
            mock.patch.object(scanner, "build_x_intent_reply_markup", return_value={}),
            mock.patch.object(scanner, "build_rumble_signal_post_message", return_value="<b>rumble</b>"),
        ):
            meta_fb = scanner._send_signal_media_and_forms(sample_res, is_test=False)
        self.assertEqual(meta_fb["mode"], "v1")
        self.assertEqual(fb_videos, ["test_bcs_signal_x_krjp.mp4", "test_bcs_signal_rumble_en.mp4"])

        # 4) GitHub 정지 방지 검증: 미디어 파일 Git 커밋 0% + 단기 60분 하트비트 커밋 절감
        with tempfile.TemporaryDirectory() as tmpdir:
            bare_dir = os.path.join(tmpdir, "origin.git")
            work_dir = os.path.join(tmpdir, "work")
            stage_dir = os.path.join(tmpdir, "stage")
            os.makedirs(stage_dir, exist_ok=True)
            subprocess.run(["git", "init", "--bare", "-b", "main", bare_dir], check=True, capture_output=True)
            subprocess.run(["git", "clone", bare_dir, work_dir], check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=work_dir, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=work_dir, check=True, capture_output=True)
            subprocess.run(["git", "checkout", "-B", "main"], cwd=work_dir, check=True, capture_output=True)

            base_short = {
                "tracked": {
                    "BTCUSDT": {
                        "created_at": now_ts - 600,
                        "last_checked_ts": now_ts - 300,
                        "entry_price": 100.0,
                        "max_high_price": 101.0,
                        "max_favorable_pct": 1.0,
                    }
                },
                "alert_history": {},
                "sl_history": {},
                "signal_episodes": {},
            }
            Path(work_dir, "bot_state_short.json").write_text(json.dumps(base_short), encoding="utf-8")
            Path(work_dir, "bot_state_long.json").write_text('{"tracked":{},"alert_history":{},"sl_history":{},"signal_episodes":{}}', encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=work_dir, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=work_dir, check=True, capture_output=True)
            subprocess.run(["git", "push", "-u", "origin", "main"], cwd=work_dir, check=True, capture_output=True)

            # 단순 5분 폴링 시각(last_checked_ts)만 변경된 경우 60분 하트비트 내 커밋 생략 검증
            tick_short = json.loads(json.dumps(base_short))
            tick_short["tracked"]["BTCUSDT"]["last_checked_ts"] = now_ts
            self.assertFalse(state_manager._should_sync_short_state(tick_short, base_short, now_ts, heartbeat_sec=3600))
            # 최고가 +0.5% 이상 변동 또는 60분 경과 시 즉시 커밋 허용 검증
            self.assertTrue(state_manager._should_sync_short_state(tick_short, base_short, now_ts + 3700, heartbeat_sec=3600))
            gain_short = json.loads(json.dumps(tick_short))
            gain_short["tracked"]["BTCUSDT"]["max_favorable_pct"] = 2.0
            self.assertTrue(state_manager._should_sync_short_state(gain_short, base_short, now_ts, heartbeat_sec=3600))

            # 로컬에 임시 snapshots/audio_recipes 파일이 존재해도 Git에는 절대 커밋되지 않음
            os.makedirs(os.path.join(work_dir, "snapshots"), exist_ok=True)
            os.makedirs(os.path.join(work_dir, "audio_recipes"), exist_ok=True)
            Path(work_dir, "snapshots", f"NEWUSDT_{now_ts}.png").write_bytes(b"NO_GIT_MEDIA")
            Path(work_dir, "audio_recipes", f"NEWUSDT_{now_ts}_signal.json").write_text('{"symbol":"NEWUSDT"}', encoding="utf-8")

            old_cwd = os.getcwd()
            os.chdir(work_dir)
            try:
                with (
                    mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}),
                    mock.patch.object(state_manager, "LOCAL_RUNTIME_CACHE", os.path.join(stage_dir, "runtime.json")),
                    mock.patch.object(state_manager, "GIT_SHORT_STAGE_TMP", os.path.join(stage_dir, "short.json")),
                    mock.patch.object(state_manager, "GIT_LONG_STAGE_TMP", os.path.join(stage_dir, "long.json")),
                    mock.patch.object(state_manager, "GIT_PM_STAGE_TMP", os.path.join(stage_dir, "pm.json")),
                    mock.patch.object(state_manager, "READ_STATE_FILES", ["bot_state_short.json", "bot_state_long.json", os.path.join(stage_dir, "runtime.json")]),
                ):
                    self.assertTrue(state_manager._git_sync_state(force_short_sync=True))
            finally:
                os.chdir(old_cwd)

            tracked_remote = subprocess.run(
                ["git", "ls-tree", "-r", "--name-only", "main"],
                cwd=bare_dir, capture_output=True, text=True, check=True,
            ).stdout.splitlines()
            self.assertFalse(any(p.startswith("snapshots/") or p.startswith("audio_recipes/") for p in tracked_remote))

        # 5) 4종 익절 누적 자동발송(find_pending_top3_win_batch + _maybe_auto_send_top3_video) + 3종 미달 대기 + 중복방지 + SL 배제 검증
        win_state = {
            "tracked": {},
            "alert_history": {},
            "sl_history": {},
            "weekly_meta": {},
            "signal_episodes": {
                f"AAAUSDT_{now_ts - 5000}": {"symbol": "AAAUSDT", "entry_price": 1.0, "created_at": now_ts - 5000, "closed_at": now_ts - 2000, "max_favorable_pct": 31.0, "tp3_completed": True, "realized_weighted_pct": 22.0, "score": 92},
                f"BBBUSDT_{now_ts - 4000}": {"symbol": "BBBUSDT", "entry_price": 2.0, "created_at": now_ts - 4000, "closed_at": now_ts - 1500, "max_favorable_pct": 24.0, "trailing_closed": True, "realized_weighted_pct": 16.5, "score": 90},
                f"CCCUSDT_{now_ts - 3000}": {"symbol": "CCCUSDT", "entry_price": 3.0, "created_at": now_ts - 3000, "closed_at": now_ts - 1000, "max_favorable_pct": 18.0, "trailing_closed": True, "closed_alerted": True, "realized_weighted_pct": 12.0, "score": 89},
                f"OPENUSDT_{now_ts - 2800}": {"symbol": "OPENUSDT", "entry_price": 1.5, "created_at": now_ts - 2800, "max_favorable_pct": 55.0, "tp2_hit": True, "tp3_hit": True, "score": 95},
                f"TINYUSDT_{now_ts - 2600}": {"symbol": "TINYUSDT", "entry_price": 1.2, "created_at": now_ts - 2600, "closed_at": now_ts - 800, "max_favorable_pct": 7.5, "trailing_closed": True, "closed_alerted": True, "realized_weighted_pct": 3.2, "score": 94},
                f"SLXUSDT_{now_ts - 2500}": {"symbol": "SLXUSDT", "entry_price": 4.0, "created_at": now_ts - 2500, "closed_at": now_ts - 500, "max_favorable_pct": 40.0, "sl_alerted": True, "score": 95},
            },
        }
        # 3종 누적 시에는 4종 기준 미달로 대기(미발송)
        picks_wait, keys_wait = weekly_report_builder.find_pending_top3_win_batch(win_state, now_ts=now_ts)
        self.assertEqual(picks_wait, [])
        self.assertEqual(keys_wait, [])

        # 4번째 최종 익절 완료 종목(DDDUSDT) 추가 시 4종목 자동 선별 & 발송
        win_state["signal_episodes"][f"DDDUSDT_{now_ts - 2900}"] = {
            "symbol": "DDDUSDT", "entry_price": 5.0, "created_at": now_ts - 2900, "closed_at": now_ts - 900,
            "max_favorable_pct": 15.0, "trailing_closed": True, "closed_alerted": True, "realized_weighted_pct": 9.5, "score": 91,
        }
        picks_4, keys_4 = weekly_report_builder.find_pending_top3_win_batch(win_state, now_ts=now_ts)
        self.assertEqual([p["symbol"] for p in picks_4], ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"])
        self.assertNotIn("SLXUSDT", [p["symbol"] for p in picks_4])
        self.assertEqual(len(keys_4), 4)

        top3_calls = []
        with (
            mock.patch.object(scanner.cfg, "AUTO_SEND_TOP3_ON_3_WINS", True),
            mock.patch.object(scanner, "save_state", return_value=None),
            mock.patch.object(scanner, "_ensure_synced_before_alert", return_value=True),
            mock.patch.object(
                scanner,
                "generate_weekly_report",
                side_effect=lambda **kw: top3_calls.append(kw) or {"video_path": "ok.mp4", "videos": {"en": "ok.mp4"}},
            ),
        ):
            self.assertTrue(scanner._maybe_auto_send_top3_video(win_state, now_ts))
            # 직후 동일 상태로 재호출 시 중복 발송 0건 검증
            self.assertFalse(scanner._maybe_auto_send_top3_video(win_state, now_ts + 60))
        self.assertEqual(len(top3_calls), 1)
        self.assertEqual(top3_calls[0]["mode"], "top3")
        self.assertEqual(top3_calls[0]["manual_picks"], ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"])
        self.assertTrue(top3_calls[0]["render_mla"])
        self.assertTrue(top3_calls[0]["send_telegram"])

        # 6) 9개국어 SRT 자막 + 8개국어 더빙 ZIP 생성 & 공개 보안(STRATEGY_PARAMS_JSON·로그 마스킹·경량 인코딩) 검증
        import io
        import zipfile
        import inspect
        import mla_audio_builder
        import voice_bull_v2

        sample_segs = [
            {"key": "hook", "t0": 1.0, "t1": 6.5, "sub_en": "BTC breakout alert", "tts_ja": "BTC検出", "tts_de": "BTC Signal", "tts_zh_tw": "即時偵測到 BTC 突破", "tts_es": "Alerta BTC", "tts_ar": "تنبيه BTC", "tts_fr": "Alerte BTC", "tts_ru": "Сигнал BTC", "tts_pt_br": "Alerta BTC"}
        ]
        with tempfile.TemporaryDirectory() as srt_tmp:
            srts = mla_audio_builder.write_multilang_srt_files(sample_segs, srt_tmp)
            self.assertEqual(set(srts.keys()), {"en", "ja", "de", "zh_tw", "es", "ar", "fr", "ru", "pt_br"})
            self.assertTrue(Path(srts["en"]).read_bytes().startswith(b"\xef\xbb\xbf"))
            en_srt = Path(srts["en"]).read_text(encoding="utf-8-sig")
            self.assertIn("00:00:01,000 --> 00:00:06,500", en_srt)
            self.assertIn("BTC breakout alert", en_srt)
            fake_ja = os.path.join(srt_tmp, mla_audio_builder.format_audio_filename("ja"))
            Path(fake_ja).write_bytes(b"ID3fake")
            zbytes, zname, zcnt = mla_audio_builder.build_mla_pack_zip_bytes(
                {"base_coin": "BTC", "audio_files": {"ja": fake_ja}, "srt_files": srts, "meta_txt_path": ""}
            )
            self.assertTrue(len(zbytes) > 0 and zname.endswith(".zip"))
            self.assertEqual(zcnt["srt"], 9)
            self.assertEqual(zcnt["audio"], 1)
            with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
                znames = zf.namelist()
                self.assertIn("자막/00_미국_영어_자막.srt", znames)
                self.assertIn("자막/03_대만_번체_자막.srt", znames)
                self.assertIn("음성_더빙/01_일본_음성.mp3", znames)
            self.assertEqual(
                mla_audio_builder.format_lang_display_list(["pt_br", "ja", "zh_tw"]),
                "일본, 대만(번체), 브라질(포르투갈)",
            )
            c_url = mla_audio_builder._build_signal_copy_page_url(
                {"symbol": "BTCUSDT", "base_coin": "BTC", "price": 100.0, "stop_price": 94.0, "sl_pct": 6}
            )
            self.assertIn("copy.html#", c_url)

        # STRATEGY_PARAMS_JSON 오버라이드 & 복구 + 공개 로그 마스킹 검증
        orig_params = config.export_current_strategy_params_dict()
        try:
            ok_ov = config.apply_strategy_params_override(json.dumps({
                "SCORE_THRESHOLD": 91,
                "REGIME_POLICY": {
                    "BTC_BEAR_MACRO": {
                        "short_cut": 92,
                        "allow_track_b_first_break": False,
                        "allowed_d_subs": ["D6"],
                        "max_active_short": 2,
                        "max_active_long": 2,
                    },
                    "BTC_BULL_MACRO": {"short_cut": 87, "allowed_d_subs": ["D1", "D2"]},
                },
                "EXTRA_PARAMS": {"TEST_MULT": 1.75},
            }))
            self.assertTrue(ok_ov)
            self.assertEqual(config.SCORE_THRESHOLD, 91)
            self.assertEqual(config.REGIME_POLICY["BTC_BEAR_MACRO"]["max_active_short"], 20)
            self.assertEqual(config.REGIME_POLICY["BTC_BEAR_MACRO"]["max_active_long"], 8)
            self.assertTrue(config.REGIME_POLICY["BTC_BEAR_MACRO"]["allow_track_b_first_break"])
            self.assertLessEqual(config.REGIME_POLICY["BTC_BEAR_MACRO"]["short_cut"], config.REGIME_POLICY["BTC_NEUTRAL_MACRO"]["short_cut"])
            for req_d in ("D2", "D4", "D5", "D6"):
                self.assertIn(req_d, config.REGIME_POLICY["BTC_BEAR_MACRO"]["allowed_d_subs"])
            self.assertEqual(config.REGIME_POLICY["BTC_BULL_MACRO"]["short_cut"], 87)
            self.assertEqual(config.REGIME_POLICY["BTC_BULL_MACRO"]["allowed_d_subs"], ("D1", "D2"))
            self.assertEqual(config.get_strategy_param("TEST_MULT"), 1.75)
        finally:
            config.STRATEGY_EXTRA_PARAMS.clear()
            config.apply_strategy_params_override(orig_params)

        redacted = config.sanitize_public_log("err bot123456:ABCDEF1234567890 STRATEGY_PARAMS_JSON={secret} SMTP_PASS=abcd1234efgh5678")
        self.assertNotIn("ABCDEF1234567890", redacted)
        self.assertNotIn("{secret}", redacted)
        self.assertNotIn("abcd1234efgh5678", redacted)

        # PC용 이메일(ZIP + 다국어 복사 페이지 URL) 자동 발송·미설정 스킵·18MB 초과 안전 폴백 검증
        import copy_master
        import smtplib
        import notifier
        mk_sample = copy_master.build_multilang_copy_reply_markup({"m": "signal", "sym": "BTCUSDT", "l": {"ja": {"t": "T", "d": "D", "g": "g"}}})
        ext_u = notifier.extract_copy_page_url(mk_sample)
        self.assertIn("copy.html#", ext_u)
        with mock.patch.dict(os.environ, {"SMTP_USER": "", "SMTP_PASS": "", "GMAIL_USER": "", "GMAIL_APP_PASSWORD": ""}, clear=False):
            self.assertFalse(notifier.send_email_mla_pack("$BTC 포착영상", copy_page_url=ext_u, zip_bytes=b"PK\x03\x04test"))
        sent_msgs = []
        class _FakeSMTP:
            def __init__(self, host, port, timeout=None, context=None):
                self.host, self.port = host, port
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def login(self, u, p):
                self.user = u
            def send_message(self, m):
                sent_msgs.append((self.host, self.port, m))
        with (
            mock.patch.dict(os.environ, {"SMTP_USER": "test@gmail.com", "SMTP_PASS": "apppass16chars00", "EMAIL_TO": ""}, clear=False),
            mock.patch.object(smtplib, "SMTP_SSL", _FakeSMTP),
        ):
            ok_mail = notifier.send_email_mla_pack(
                "$BTC 포착영상",
                copy_page_url=ext_u,
                zip_bytes=b"PK\x03\x04zipdata",
                zip_filename="btc_pack.zip",
                counts={"audio": 8, "srt": 9},
                audio_langs=["ja", "de"],
            )
            self.assertTrue(ok_mail)
            self.assertEqual(len(sent_msgs), 1)
            h_used, p_used, em_obj = sent_msgs[0]
            self.assertEqual((h_used, p_used), ("smtp.gmail.com", 465))
            self.assertEqual(em_obj["To"], "test@gmail.com")
            self.assertIn(ext_u, em_obj.get_body(preferencelist=("plain",)).get_content())
            self.assertIn("일본, 독일", em_obj.get_body(preferencelist=("plain",)).get_content())
            self.assertIn(ext_u, em_obj.get_body(preferencelist=("html",)).get_content())
            atts = list(em_obj.iter_attachments())
            self.assertEqual(len(atts), 1)
            self.assertEqual(atts[0].get_filename(), "btc_pack.zip")
            # >18MB 초과 시 ZIP 첨부 생략 후 URL만 안전 발송 검증
            ok_big = notifier.send_email_mla_pack(
                "B.C.S 익절 TOP 3",
                copy_page_url=ext_u,
                zip_bytes=b"0" * (19 * 1024 * 1024),
                zip_filename="huge.zip",
            )
            self.assertTrue(ok_big)
            self.assertEqual(len(list(sent_msgs[1][2].iter_attachments())), 0)
        for wf_nm in ("scan.yml", "weekly_video_report.yml", "test_v2_media.yml", "mla_dub_pack.yml"):
            self.assertIn("SMTP_PASS:", (REPO_ROOT / ".github" / "workflows" / wf_nm).read_text(encoding="utf-8"))

        # 전 워크플로우 pull_request·upload-artifact 완전 부재 + 경량 인코딩 기본값 검증
        for wf_file in (REPO_ROOT / ".github" / "workflows").glob("*.yml"):
            wf_body = wf_file.read_text(encoding="utf-8")
            self.assertNotIn("pull_request:", wf_body, f"{wf_file.name} must not trigger on pull_request")
            self.assertNotIn("upload-artifact", wf_body, f"{wf_file.name} must not upload media artifacts")

        enc_sig = inspect.signature(voice_bull_v2.encode_16x9_mp4_with_audio)
        self.assertEqual(enc_sig.parameters["crf"].default, 20)
        self.assertEqual(enc_sig.parameters["tune"].default, "animation")
        self.assertEqual(enc_sig.parameters["gop_sec"].default, 4)
        self.assertEqual(enc_sig.parameters["audio_bitrate"].default, "128k")
        self.assertTrue(enc_sig.parameters["skip_scale_if_exact"].default)

        # 7) 전체 코드 최적화(병렬 수집/TTS · JS 프레임 캐시 · HTTP Keep-Alive 풀 세션) 무결성 검증
        v2_src = (REPO_ROOT / "video_signal_v2.py").read_text(encoding="utf-8")
        rep_src = (REPO_ROOT / "weekly_report_builder.py").read_text(encoding="utf-8")
        mla_src = (REPO_ROOT / "mla_audio_builder.py").read_text(encoding="utf-8")
        scn_src = (REPO_ROOT / "scanner.py").read_text(encoding="utf-8")
        for tok in ("lastChartDataKey", "lastMarkerKey", "lastZoneKey", "ThreadPoolExecutor(max_workers=5)", "ThreadPoolExecutor(max_workers=4)"):
            self.assertIn(tok, v2_src)
        for tok in ("lastReplayDataKey", "lastReplayMarkerKey", "lastReplayZoneKey", "ThreadPoolExecutor(max_workers=4)"):
            self.assertIn(tok, rep_src)
        for tok in ("ThreadPoolExecutor(max_workers=4)", "ThreadPoolExecutor(max_workers=2)", "video_measured_durs"):
            self.assertIn(tok, mla_src)
        self.assertIn("video_duration_sec", scn_src)
        self.assertIn("atrim=0:", (REPO_ROOT / "voice_bull_v2.py").read_text(encoding="utf-8"))
        self.assertIn("probed_mp4_dur", v2_src)
        self.assertNotIn("컷{min_score_short}", scn_src)
        self.assertIs(api._get_http_session(), api._get_http_session())
        with mock.patch.object(api.requests, "get", return_value="PATCHED_OK") as m_get:
            self.assertEqual(api._http_get("https://example.com"), "PATCHED_OK")
            self.assertEqual(m_get.call_count, 1)

    def test_phase0_hotfix_regressions(self):
        import importlib.util
        from datetime import datetime, timezone
        import config
        import coin_meta_fetcher
        import copy_master
        import state_manager

        # 1) actions_gate.py: skipped-job completed/success MUST NOT cause cascading self-lockout
        gate_path = REPO_ROOT / ".github" / "scripts" / "actions_gate.py"
        spec = importlib.util.spec_from_file_location("actions_gate_mod", str(gate_path))
        gate_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate_mod)

        now_u = datetime(2026, 12, 10, 3, 5, 0, tzinfo=timezone.utc)
        runs_with_skipped = [
            {
                "id": 9902,
                "status": "completed",
                "conclusion": "success",
                "event": "workflow_dispatch",
                "run_started_at": "2026-12-10T01:05:00Z",
            },
            {
                "id": 9901,
                "status": "completed",
                "conclusion": "success",
                "event": "workflow_dispatch",
                "run_started_at": "2026-12-09T23:12:00Z",
            },
        ]
        jobs_map = {
            9902: {"jobs": [{"name": "gate", "status": "completed", "conclusion": "success"}, {"name": "scan", "status": "completed", "conclusion": "skipped"}]},
            9901: {"jobs": [{"name": "gate", "status": "completed", "conclusion": "success"}, {"name": "scan", "status": "completed", "conclusion": "success"}]},
        }
        ok_scan, reason_scan = gate_mod.evaluate_gate(
            mode="scan",
            event_name="workflow_dispatch",
            run_id="9903",
            runs=runs_with_skipped,
            now_utc=now_u,
            jobs_fetcher=lambda rid: jobs_map.get(int(rid), {"jobs": []}),
            min_start_gap_min=215.0,
            trigger_source="external_cron",
        )
        self.assertTrue(ok_scan, f"Skipped run 9902 must not lock out shift 9903: {reason_scan}")

        # weekly mode deduplicates [external_cron] runs
        weekly_runs = [
            {
                "id": 8801,
                "status": "completed",
                "conclusion": "success",
                "event": "workflow_dispatch",
                "display_title": "Weekly Performance Report [external_cron]",
                "run_started_at": "2026-12-10T01:00:00Z",
            }
        ]
        ok_wk, _ = gate_mod.evaluate_gate(
            mode="weekly",
            event_name="schedule",
            run_id="8802",
            runs=weekly_runs,
            now_utc=now_u,
            jobs_fetcher=lambda rid: {"jobs": [{"name": "report", "status": "completed", "conclusion": "success"}]},
            weekly_cooldown_hours=18.0,
        )
        self.assertFalse(ok_wk)

        # capture6h mode deduplicates automated runs in the same 6H KST slot, allows next slot & ignores skipped/manual runs
        cap_now_1044_kst = datetime(2026, 12, 17, 1, 44, 44, tzinfo=timezone.utc)  # 10:44 KST (06KST slot)
        cap_now_1205_kst = datetime(2026, 12, 17, 3, 5, 10, tzinfo=timezone.utc)   # 12:05 KST (12KST slot)
        cap_runs = [
            {
                "id": 7701,
                "status": "completed",
                "conclusion": "success",
                "event": "workflow_dispatch",
                "display_title": "YouTube 6H Capture Pack Batch [external_cron]",
                "run_started_at": "2026-12-16T21:05:11Z",  # 2026-12-17 06:05:11 KST (06KST slot)
            }
        ]
        ok_cap_dup, _ = gate_mod.evaluate_gate(
            mode="capture6h",
            event_name="workflow_dispatch",
            run_id="7702",
            runs=cap_runs,
            now_utc=cap_now_1044_kst,
            jobs_fetcher=lambda rid: {"jobs": [{"name": "upload-capture-pack", "status": "completed", "conclusion": "success"}]},
            trigger_source="external_cron",
        )
        self.assertFalse(ok_cap_dup)
        ok_cap_next, _ = gate_mod.evaluate_gate(
            mode="capture6h",
            event_name="workflow_dispatch",
            run_id="7703",
            runs=cap_runs,
            now_utc=cap_now_1205_kst,
            jobs_fetcher=lambda rid: {"jobs": [{"name": "upload-capture-pack", "status": "completed", "conclusion": "success"}]},
            trigger_source="external_cron",
        )
        self.assertTrue(ok_cap_next)
        ok_cap_manual, _ = gate_mod.evaluate_gate(
            mode="capture6h",
            event_name="workflow_dispatch",
            run_id="7704",
            runs=cap_runs,
            now_utc=cap_now_1044_kst,
            jobs_fetcher=lambda rid: {"jobs": [{"name": "upload-capture-pack", "status": "completed", "conclusion": "success"}]},
            trigger_source="manual",
        )
        self.assertTrue(ok_cap_manual)

        # 2) config.py: BTC crash gates declared BEFORE apply_strategy_params_override & truncated bot token redacted
        cfg_src = (REPO_ROOT / "config.py").read_text(encoding="utf-8")
        self.assertLess(cfg_src.index("BTC_CRASH_1H_PCT ="), cfg_src.index('apply_strategy_params_override(os.getenv("STRATEGY_PARAMS_JSON"'))
        self.assertNotIn("ABC123", config.sanitize_public_log("MaxRetryError /bot987654321:ABC123"))

        # 3) state_manager.py: closed tracked records MUST NOT trigger 5-min heartbeat sync storm
        now_i = 1800000000
        closed_rec = {
            "symbol": "VVVUSDT",
            "created_at": now_i - 50000,
            "closed_at": now_i - 40000,
            "closed_alerted": True,
            "sl_alerted": True,
            "last_checked_ts": now_i - 40000,
            "max_favorable_pct": 1.2,
        }
        st_same = {"alert_history": {}, "sl_history": {}, "signal_episodes": {}, "tracked": {"VVVUSDT": dict(closed_rec)}}
        self.assertFalse(state_manager._should_sync_short_state(st_same, st_same, now_i, heartbeat_sec=3600))
        self.assertFalse(state_manager._should_sync_long_state(st_same, st_same, now_i))

        # 4) coin_meta_fetcher.py: real K-prefixed tickers preserved, k-meme contracts mapped
        self.assertEqual(coin_meta_fetcher.normalize_base_coin("KASUSDT"), ("KAS", "KAS"))
        self.assertEqual(coin_meta_fetcher.normalize_base_coin("KAVAUSDT"), ("KAVA", "KAVA"))
        self.assertEqual(coin_meta_fetcher.normalize_base_coin("KERNELUSDT"), ("KERNEL", "KERNEL"))
        self.assertEqual(coin_meta_fetcher.normalize_base_coin("KPEPEUSDT"), ("KPEPE", "PEPE"))

        # 5) copy_master.py: json imported & recipe_path loaded without silent NameError
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "rec.json"
            rp.write_text(json.dumps({"chapters": [{"t": 0.0, "label_en": "Hook"}, {"t": 12.0, "label_en": "Setup"}]}), encoding="utf-8")
            bundle = copy_master.build_v2_telegram_signal_bundle({"symbol": "BTCUSDT", "price": 90000.0, "tps": [95000.0, 99000.0, 105000.0]}, recipe_path=str(rp))
            self.assertIn("00:12", bundle["youtube_description_en"])

        # 6) test_v2_media.yml: no raw inputs.symbol shell interpolation
        t2_yml = (REPO_ROOT / ".github" / "workflows" / "test_v2_media.yml").read_text(encoding="utf-8")
        self.assertNotIn('--symbol "${{ inputs.symbol }}"', t2_yml)

        # 7) Phase 1/2 regressions: meme coin precision, 4th-win carryover, AUTOPSY map, zero-tip replay
        import post_templates
        import weekly_report_builder
        import video_replay

        self.assertEqual(post_templates.fmt_price(0.00000123), "0.0000012300")
        self.assertGreater(config.round_price_sig(0.00000123 * 1.07), config.round_price_sig(0.00000123))
        self.assertIn("TOXIC_BREAKOUT", weekly_report_builder.AUTOPSY_KO_MAP)
        self.assertIn("NEUTRAL_CHOP", weekly_report_builder.AUTOPSY_KO_MAP)
        vr_src = (REPO_ROOT / "video_replay.py").read_text(encoding="utf-8")
        copy_master.assert_zero_tip_text(vr_src)

        # 4th win is NOT permanently orphaned after 3-win batch publish
        now_t = 1800000000
        four_state = {
            "tracked": {},
            "weekly_meta": {"top3_published_keys": [f"AUSDT_{now_t-5000}", f"BUSDT_{now_t-4000}", f"CUSDT_{now_t-3000}"], "top3_last_sent_at": now_t - 100},
            "signal_episodes": {
                f"DUSDT_{now_t-2000}": {"symbol": "DUSDT", "entry_price": 1.0, "created_at": now_t - 2000, "closed_at": now_t - 500, "max_favorable_pct": 25.0, "tp3_completed": True, "realized_weighted_pct": 18.0, "score": 91},
                f"EUSDT_{now_t-1500}": {"symbol": "EUSDT", "entry_price": 1.0, "created_at": now_t - 1500, "closed_at": now_t - 400, "max_favorable_pct": 22.0, "tp3_completed": True, "realized_weighted_pct": 15.0, "score": 90},
                f"FUSDT_{now_t-1000}": {"symbol": "FUSDT", "entry_price": 1.0, "created_at": now_t - 1000, "closed_at": now_t - 300, "max_favorable_pct": 20.0, "tp3_completed": True, "realized_weighted_pct": 14.0, "score": 89},
            },
        }
        p4, k4 = weekly_report_builder.find_pending_top3_win_batch(four_state, now_ts=now_t, min_count=3)
        self.assertEqual(len(p4), 3)
        self.assertIn(f"DUSDT_{now_t-2000}", k4)

    def test_top3_dedup_merge_unified_copy_100char_mobile_zip_and_2s_intro(self):
        import io
        import re
        import zipfile
        import copy_master
        import mla_audio_builder
        import notifier
        import scanner
        import state_manager
        import video_signal_v2
        import weekly_report_builder

        # 1) state_manager._merge_state_dicts MUST union top3_published_keys (never overwrite with older remote list!)
        local_st = {
            "tracked": {}, "alert_history": {}, "sl_history": {}, "signal_episodes": {},
            "weekly_meta": {
                "top3_baseline_ts": 1796875500,
                "top3_last_sent_at": 1796876000,
                "top3_published_keys": ["A_1", "B_2", "C_3", "D_4", "E_5", "F_6"],
            },
        }
        old_remote_st = {
            "tracked": {}, "alert_history": {}, "sl_history": {}, "signal_episodes": {},
            "weekly_meta": {
                "top3_last_sent_at": 1796874000,
                "top3_published_keys": ["A_1", "B_2", "C_3"],
            },
        }
        merged_st = state_manager._merge_state_dicts(local_st, old_remote_st)
        self.assertEqual(
            merged_st["weekly_meta"]["top3_published_keys"],
            ["A_1", "B_2", "C_3", "D_4", "E_5", "F_6"],
        )
        self.assertEqual(merged_st["weekly_meta"]["top3_last_sent_at"], 1796876000)
        self.assertEqual(merged_st["weekly_meta"]["top3_baseline_ts"], 1796875500)

        # 2) top3_baseline_ts blocks old historical backfill while keeping new 4th-win carryover alive
        now_t = 1800000000
        hist_st = {
            "tracked": {},
            "weekly_meta": {"top3_baseline_ts": now_t - 1000, "top3_published_keys": []},
            "signal_episodes": {
                f"OLD1USDT_{now_t - 86400}": {"symbol": "OLD1USDT", "entry_price": 1.0, "created_at": now_t - 86400, "closed_at": now_t - 5000, "max_favorable_pct": 40.0, "tp3_completed": True, "score": 92},
                f"OLD2USDT_{now_t - 86000}": {"symbol": "OLD2USDT", "entry_price": 1.0, "created_at": now_t - 86000, "closed_at": now_t - 4000, "max_favorable_pct": 35.0, "tp3_completed": True, "score": 91},
                f"OLD3USDT_{now_t - 85000}": {"symbol": "OLD3USDT", "entry_price": 1.0, "created_at": now_t - 85000, "closed_at": now_t - 3000, "max_favorable_pct": 30.0, "tp3_completed": True, "score": 90},
            },
        }
        p_old, k_old = weekly_report_builder.find_pending_top3_win_batch(hist_st, now_ts=now_t, min_count=3)
        self.assertEqual(p_old, [])
        self.assertEqual(k_old, [])

        # scanner cooldown prevents rapid repeat even if 4 new closed wins exist
        cool_st = {
            "tracked": {},
            "weekly_meta": {"top3_last_sent_at": now_t - 600, "top3_published_keys": []},
            "signal_episodes": {
                f"N1USDT_{now_t - 500}": {"symbol": "N1USDT", "entry_price": 1.0, "created_at": now_t - 500, "closed_at": now_t - 100, "max_favorable_pct": 30.0, "tp3_completed": True, "realized_weighted_pct": 18.0, "score": 92},
                f"N2USDT_{now_t - 400}": {"symbol": "N2USDT", "entry_price": 1.0, "created_at": now_t - 400, "closed_at": now_t - 100, "max_favorable_pct": 25.0, "tp3_completed": True, "realized_weighted_pct": 14.0, "score": 91},
                f"N3USDT_{now_t - 300}": {"symbol": "N3USDT", "entry_price": 1.0, "created_at": now_t - 300, "closed_at": now_t - 100, "max_favorable_pct": 20.0, "tp3_completed": True, "realized_weighted_pct": 10.0, "score": 90},
                f"N4USDT_{now_t - 200}": {"symbol": "N4USDT", "entry_price": 1.0, "created_at": now_t - 200, "closed_at": now_t - 100, "max_favorable_pct": 18.0, "tp3_completed": True, "realized_weighted_pct": 9.0, "score": 89},
            },
        }
        with mock.patch.object(scanner, "generate_weekly_report") as m_gen_rep:
            self.assertFalse(scanner._maybe_auto_send_top3_video(cool_st, now_t))
            m_gen_rep.assert_not_called()

        # 3) <= 100 char hard cap across ALL 3 video modes & ALL 9+ languages (even with 4 long/multiplier ticker names)
        long_bundle_top3 = {
            "mode": "top3",
            "date_str": "2026-12-10",
            "chapters": [{"t": 0.0, "label_en": "Cover · TOP 4 PEAK Winners"}, {"t": 2.0, "label_en": "Opening"}],
            "picks": [
                {"symbol": "BROCCOLIUSDT", "base_coin": "BROCCOLI", "peak_pct": 148.4},
                {"symbol": "1000BONKUSDT", "base_coin": "1000BONK", "peak_pct": 92.7},
                {"symbol": "MELANIAUSDT", "base_coin": "MELANIA", "peak_pct": 64.2},
                {"symbol": "1000000MOGUSDT", "base_coin": "1000000MOG", "peak_pct": 51.3},
            ],
        }
        top3_meta = copy_master.build_report_youtube_meta_dict(long_bundle_top3, mode="top3")
        for lk, blk in top3_meta.items():
            self.assertLessEqual(len(blk["title"]), 100, f"top3 {lk} > 100: {blk['title']}")
            self.assertNotIn("TP3", blk["title"], f"top3 {lk} title has TP3: {blk['title']}")
            self.assertNotIn("TP3", blk["description"], f"top3 {lk} desc has TP3")
        self.assertNotIn("週間レビュー", top3_meta["ja"]["tags"])
        self.assertIn("TOP 4", top3_meta["en"]["title"])
        self.assertIn("First Revealed", top3_meta["en"]["title"])
        copy_pl4 = copy_master.build_report_copy_payload("top3", long_bundle_top3)
        self.assertEqual(len(copy_pl4["p"]), 4)

        long_bundle_mon = {
            "mode": "monday",
            "date_str": "2026-12-10",
            "chapters": [{"t": 0.0, "label_en": "Cover"}, {"t": 2.0, "label_en": "Review"}],
            "top2": [
                {"symbol": "BROCCOLIUSDT", "base_coin": "BROCCOLI", "peak_pct": 148.4},
                {"symbol": "1000BONKUSDT", "base_coin": "1000BONK", "peak_pct": 92.7},
            ],
            "missed2": [
                {"symbol": "MELANIAUSDT", "base_coin": "MELANIA", "sl_pct": -6.5},
                {"symbol": "FARTCOINUSDT", "base_coin": "FARTCOIN", "sl_pct": -6.3},
            ],
        }
        mon_meta = copy_master.build_report_youtube_meta_dict(long_bundle_mon, mode="monday")
        for lk, blk in mon_meta.items():
            self.assertLessEqual(len(blk["title"]), 100, f"monday {lk} > 100: {blk['title']}")

        # 4) docs/copy.html static GitHub Pages copy sheet: UTF-8, 0-tip, 0 simplified CN, all 8 langs
        copy_html_path = REPO_ROOT / "docs" / "copy.html"
        self.assertTrue(copy_html_path.exists())
        copy_html_txt = copy_html_path.read_text(encoding="utf-8")
        self.assertIn('<meta charset="UTF-8"', copy_html_txt)
        self.assertIn('id="box-title"', copy_html_txt)
        self.assertNotIn('id="box-desc"', copy_html_txt)
        self.assertNotIn('id="box-tags"', copy_html_txt)
        self.assertIn("https://studio.youtube.com", copy_html_txt)
        self.assertIn("com.sec.android.app.sbrowser", copy_html_txt)
        yt_html_path = REPO_ROOT / "docs" / "yt.html"
        self.assertTrue(yt_html_path.exists())
        self.assertIn("com.sec.android.app.sbrowser", yt_html_path.read_text(encoding="utf-8"))
        copy_master.assert_zero_tip_text(copy_html_txt)
        for lg_k in copy_master.SIGNAL_MLA_DUB_LANGS:
            self.assertIn(f'key: "{lg_k}"', copy_html_txt)
        # Ensure zh_tw blocks inside copy.html contain zero Simplified CN forbidden chars
        for m_zh in re.finditer(r"zh_tw:\s*\{(.*?)\n\s*\},", copy_html_txt, flags=re.DOTALL):
            self.assertFalse(copy_master.contains_simplified_cn(m_zh.group(1)), f"Simplified CN in copy.html zh_tw: {m_zh.group(1)[:120]}")

        # 5) ZIP keeps sub_en.srt (UTF-8 BOM) + dubs ONLY (excludes meta txt/html since PC/mobile GitHub Pages handles 8-lang copy)
        with tempfile.TemporaryDirectory() as ztd:
            meta_txt_p, meta_json_p = mla_audio_builder.write_youtube_meta_files(top3_meta, ztd)
            self.assertTrue(Path(meta_txt_p).read_bytes().startswith(b"\xef\xbb\xbf"))
            self.assertNotIn("en", json.loads(Path(meta_json_p).read_text(encoding="utf-8")))
            srts = mla_audio_builder.write_multilang_srt_files([{"t0": 2.5, "t1": 6.0, "sub_en": "Cover done", "tts_ja": "テスト"}], ztd)
            zb, _, zc = mla_audio_builder.build_mla_pack_zip_bytes({"mode": "top3", "srt_files": srts, "meta_txt_path": meta_txt_p})
            self.assertFalse(zc["meta"])
            self.assertFalse(zc["html"])
            with zipfile.ZipFile(io.BytesIO(zb), "r") as zf:
                names = set(zf.namelist())
                self.assertIn("자막/00_미국_영어_자막.srt", names)
                self.assertNotIn("youtube_meta_i18n.txt", names)
                self.assertNotIn("youtube_metadata_mobile.html", names)
                self.assertTrue(zf.read("자막/00_미국_영어_자막.srt").startswith(b"\xef\xbb\xbf"))

        # 6) notifier.send_telegram_photo_with_caption prefers sendPhoto for gallery save & falls back to sendDocument on 400
        called_urls = []
        with (
            mock.patch.object(notifier, "TELEGRAM_BOT_TOKEN", "tok"),
            mock.patch.object(notifier, "TELEGRAM_CHAT_ID", "123"),
            mock.patch.object(
                notifier.requests,
                "post",
                side_effect=lambda u, **kw: called_urls.append(u) or mock.Mock(status_code=200, text="ok"),
            ),
            mock.patch.object(notifier.time, "sleep", return_value=None),
        ):
            self.assertTrue(notifier.send_telegram_photo_with_caption(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, caption_text="thumb"))
        self.assertTrue(called_urls[0].endswith("/sendPhoto"))

        # 7) 2.0s thumbnail intro constants & shifted chapters
        self.assertEqual(video_signal_v2.V2_THUMB_INTRO_SEC, 2.0)
        self.assertEqual(weekly_report_builder.REPORT_THUMB_INTRO_SEC, 2.0)

    def test_obs_live_dashboard_integrity(self):
        import copy_master
        import video_signal_v2

        live_html_path = REPO_ROOT / "docs" / "live.html"
        bull_js_path = REPO_ROOT / "docs" / "bull3d.js"
        self.assertTrue(live_html_path.exists(), "docs/live.html must exist")
        self.assertTrue(bull_js_path.exists(), "docs/bull3d.js must exist")

        live_txt = live_html_path.read_text(encoding="utf-8")
        bull_txt = bull_js_path.read_text(encoding="utf-8")

        # UTF-8, 1920x1080 OBS viewport, permanent split AI Bull + Live Chart, 10s Bybit scan, audio & NFA
        self.assertIn('<meta charset="UTF-8">', live_txt)
        self.assertIn("width: 1920px", live_txt)
        self.assertIn("height: 1080px", live_txt)
        self.assertIn("min-width: 1920px", live_txt)
        self.assertIn("translate(-50%, -50%) scale(", live_txt)
        self.assertIn("visualViewport", live_txt)
        self.assertIn('src="bull3d.js"', live_txt)

        # Docs-only GitHub Pages workflow prevents redundant rebuilds on bot_state_*.json commits
        pages_wf = REPO_ROOT / ".github" / "workflows" / "pages.yml"
        self.assertTrue(pages_wf.exists(), ".github/workflows/pages.yml must exist")
        pages_wf_txt = pages_wf.read_text(encoding="utf-8")
        self.assertIn("'docs/**'", pages_wf_txt)
        self.assertIn("deploy-pages@", pages_wf_txt)
        self.assertIn("timeout-minutes:", pages_wf_txt)
        self.assertIn("renderCyberBull3D", live_txt)
        self.assertIn("window.renderCyberBull3D", bull_txt)
        self.assertIn("LightweightCharts", live_txt)
        self.assertIn("SCAN_INTERVAL_SEC", live_txt)
        self.assertIn("Number(QP.get('scanSec')) || 6", live_txt)
        self.assertIn("currentTf", live_txt)
        self.assertIn("marqueeScroll 85s", live_txt)
        self.assertIn("/v5/market/instruments-info?category=linear&limit=1000", live_txt)
        self.assertIn("cryptoAllowedSet", live_txt)
        self.assertIn("id=\"radar-cv\"", live_txt)
        self.assertIn("id=\"tv-chart\"", live_txt)
        self.assertIn("id=\"btn-test-sfx\"", live_txt)
        self.assertIn("id=\"btn-bgm\"", live_txt)
        self.assertIn("scheduleBgmTrack10Step", live_txt)
        self.assertIn("duckBgmForAlert", live_txt)
        self.assertNotIn("Number(QP.get('bgmVol'))", live_txt, "Number(null)===0 bug must never mute default BGM")
        self.assertIn("id=\"brand-handle-big\"", live_txt)
        self.assertIn("social-logos-row", live_txt)
        self.assertNotIn('<div class="handle-tag">', live_txt)
        self.assertIn("BYBIT LIVE FEED", live_txt)
        self.assertIn("watch-chip", live_txt)
        self.assertIn("bot_state_short.json", live_txt)
        self.assertIn("bot_state_long.json", live_txt)
        self.assertIn("api.bybit.com", live_txt)
        self.assertIn("stream.bybit.com/v5/public/linear", live_txt)
        self.assertIn("AudioContext", live_txt)
        self.assertIn("NOT FINANCIAL ADVICE (NFA)", live_txt)

        # Zero tip/donation copy
        copy_master.assert_zero_tip_text(live_txt)
        copy_master.assert_zero_tip_text(bull_txt)

        # 100% Global English broadcast guarantee: zero Korean/CJK characters
        self.assertFalse(video_signal_v2._contains_non_english_cjk(live_txt), "docs/live.html must be 100% Global English")
        self.assertFalse(video_signal_v2._contains_non_english_cjk(bull_txt), "docs/bull3d.js must be 100% Global English")

        # Strict privacy & spoiler-free guard: no personal USD PnL, no secret strategy reasons, NO SL/TP levels exposed
        lowered = live_txt.lower()
        for forbidden_tok in (
            "account balance",
            "wallet balance",
            "realized usd",
            "pnl usd",
            "sub_strategy",
            "track_type",
            ".reasons",
            "stop_price",
            "display_tps",
            "tp_pcts",
            "invalidation sl",
        ):
            self.assertNotIn(forbidden_tok, lowered, f"docs/live.html leaked forbidden field: {forbidden_tok}")

        # Verify JavaScript syntax of bull3d.js and inline live.html script whenever Node.js is available (e.g. GitHub Actions CI)
        import re
        import shutil
        import subprocess
        node_bin = shutil.which("node")
        if node_bin:
            chk1 = subprocess.run([node_bin, "--check", str(bull_js_path)], capture_output=True, text=True)
            self.assertEqual(chk1.returncode, 0, f"bull3d.js syntax error: {chk1.stderr}")
            m_js = re.search(r"<script>\s*(.*?)\s*</script>", live_txt, flags=re.DOTALL)
            self.assertIsNotNone(m_js, "docs/live.html inline script missing")
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(m_js.group(1))
                tmp_js = tf.name
            try:
                chk2 = subprocess.run([node_bin, "--check", tmp_js], capture_output=True, text=True)
                self.assertEqual(chk2.returncode, 0, f"live.html JS syntax error: {chk2.stderr}")
            finally:
                os.remove(tmp_js)

            bgm_html = REPO_ROOT / "docs" / "bgm-preview.html"
            if bgm_html.exists():
                bgm_txt = bgm_html.read_text(encoding="utf-8")
                copy_master.assert_zero_tip_text(bgm_txt)
                m_bgm = re.search(r"<script>\s*(.*?)\s*</script>", bgm_txt, flags=re.DOTALL)
                self.assertIsNotNone(m_bgm)
                with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf2:
                    tf2.write(m_bgm.group(1))
                    tmp_bgm = tf2.name
                try:
                    chk3 = subprocess.run([node_bin, "--check", tmp_bgm], capture_output=True, text=True)
                    self.assertEqual(chk3.returncode, 0, f"bgm-preview.html JS syntax error: {chk3.stderr}")
                finally:
                    os.remove(tmp_bgm)


if __name__ == "__main__":
    unittest.main()
