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
            "demo_video_preview",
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
        wf_txt = (REPO_ROOT / ".github" / "workflows" / "demo_video_test.yml").read_text(encoding="utf-8")
        dv_txt = (REPO_ROOT / "demo_video_preview.py").read_text(encoding="utf-8")

        self.assertIn("playwright==1.49.1", vs_txt)
        self.assertIn("playwright==1.49.1", wf_txt)
        self.assertIn("fmtPriceJS", dv_txt)
        self.assertNotIn("pv.toFixed(4)", dv_txt)
        self.assertNotIn("lv.price.toFixed(3)", dv_txt)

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
        self.assertEqual(config.MIN_SHORT_OI_RATIO_PCT, 8.0)
        self.assertEqual(config.MAX_SPREAD_PCT, 0.15)
        self.assertEqual(config.ALT_BLEED_BREADTH_PCT, 30.0)
        self.assertEqual(config.ALT_BULL_BREADTH_PCT, 42.0)

        bear_p = config.REGIME_POLICY["BTC_BEAR_MACRO"]
        neu_p = config.REGIME_POLICY["BTC_NEUTRAL_MACRO"]
        bull_p = config.REGIME_POLICY["BTC_BULL_MACRO"]
        self.assertEqual(bear_p["allowed_d_subs"], ("D6",))
        self.assertEqual(bear_p["max_active_long"], 2)
        self.assertFalse(bear_p["allow_track_b_first_break"])
        self.assertEqual(neu_p["allowed_d_subs"], ("D2", "D4", "D5", "D6"))
        self.assertEqual(neu_p["max_active_long"], 5)
        self.assertTrue(neu_p["allow_track_b_first_break"])
        self.assertEqual(bull_p["allowed_d_subs"], ("D1", "D2", "D3", "D4", "D5", "D6"))
        self.assertEqual(bull_p["max_active_long"], 8)
        self.assertEqual(bull_p["short_tp3_trail_drop"], 6.5)
        self.assertEqual(bull_p["long_tp3_trail_drop"], 14.0)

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
            }
            for i in range(1, 6)
        ]
        with (
            mock.patch.object(postmortem.time, "time", return_value=now_ts),
            mock.patch.object(postmortem, "_load_db_unlocked", return_value={"records": losses_5, "wins": []}),
        ):
            self.assertTrue(postmortem.is_track_circuit_broken("TRACK_H"))

        win_1 = {
            "id": f"HW1_{now_ts}",
            "symbol": "HW1USDT",
            "created_at": now_ts - 9000,
            "track_type": "TRACK_H",
            "engine_ver": "v3",
            "win_at": now_ts - 600,
        }
        with (
            mock.patch.object(postmortem.time, "time", return_value=now_ts),
            mock.patch.object(postmortem, "_load_db_unlocked", return_value={"records": losses_5[:4], "wins": [win_1]}),
        ):
            self.assertFalse(postmortem.is_track_circuit_broken("TRACK_H"))

        with (
            mock.patch.object(postmortem.time, "time", return_value=now_ts),
            mock.patch.object(postmortem, "_load_db_unlocked", return_value={"records": losses_5[:4], "wins": []}),
        ):
            self.assertFalse(postmortem.is_track_circuit_broken("TRACK_H"))

    def test_position_tracker_wave_defenses_and_trump_simulation(self):
        import config
        import position_tracker
        import weekly_report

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
        self.assertAlmostEqual(trump_item.get("stop_price"), round(1.409 * 0.930, 6), places=5)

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
        self.assertAlmostEqual(trump_item.get("realized_weighted_pct"), round((22.0 * 0.35 + 30.0 * 0.65) - 0.15, 2), places=2)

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
        self.assertAlmostEqual(mid_bull.get("stop_price"), round(1.25 * 0.935, 6), places=5)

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
        self.assertAlmostEqual(long_lock_item.get("stop_price"), 1.180, places=6)

        df_1h_l2 = pd.DataFrame({
            "timestamp": [t0_ms, t0_ms + 3_600_000, t0_ms + 7_200_000],
            "open": [1.00, 1.20, 1.40], "high": [1.26, 1.41, 1.40],
            "low": [0.99, 1.18, 1.15], "close": [1.24, 1.40, 1.17], "volume": [200.0, 250.0, 300.0],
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
        self.assertAlmostEqual(long_1b_item.get("stop_price"), 1.015, places=6)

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
        self.assertAlmostEqual(long_tp3_item.get("stop_price"), round(2.00 * 0.86, 6), places=6)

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
        self.assertTrue(any("하드스탑(-23%)" in m for m in res_em["messages"]))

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

        # [Test 2-a] 하락장 (BTC_BEAR_MACRO)
        with mock.patch.object(scanner, "fetch_klines", side_effect=[df15_flat, df1h_flat, df4h_bear, df1d_bear]):
            reg_bear = scanner.check_btc_market_regime(candidates=high_breadth_cands, use_macro_cache=False)
        self.assertEqual(reg_bear["macro_regime"], "BTC_BEAR_MACRO")
        self.assertEqual(reg_bear["policy"]["allowed_d_subs"], ("D6",))
        self.assertEqual(reg_bear["policy"]["max_active_long"], 2)
        self.assertFalse(reg_bear["policy"]["allow_track_b_first_break"])

        # [Test 2-b] 횡보/전환기 (BTC_NEUTRAL_MACRO — 알트 폭 30% < 42%)
        with mock.patch.object(scanner, "fetch_klines", side_effect=[df15_flat, df1h_flat, df4h_bull, df1d_bull]):
            reg_neu = scanner.check_btc_market_regime(candidates=low_breadth_cands, use_macro_cache=False)
        self.assertEqual(reg_neu["macro_regime"], "BTC_NEUTRAL_MACRO")
        self.assertEqual(reg_neu["policy"]["allowed_d_subs"], ("D2", "D4", "D5", "D6"))
        self.assertEqual(reg_neu["policy"]["max_active_long"], 5)
        self.assertTrue(reg_neu["policy"]["allow_track_b_first_break"])

        # [Test 2-c] 상승장 (BTC_BULL_MACRO — 4H+1D 강세 + 알트 폭 50% >= 42%)
        with mock.patch.object(scanner, "fetch_klines", side_effect=[df15_flat, df1h_flat, df4h_bull, df1d_bull]):
            reg_bull = scanner.check_btc_market_regime(candidates=high_breadth_cands, use_macro_cache=False)
        self.assertEqual(reg_bull["macro_regime"], "BTC_BULL_MACRO")
        self.assertEqual(reg_bull["policy"]["allowed_d_subs"], ("D1", "D2", "D3", "D4", "D5", "D6"))
        self.assertEqual(reg_bull["policy"]["max_active_long"], 8)
        self.assertEqual(reg_bull["policy"]["short_tp3_trail_drop"], 6.5)
        self.assertEqual(reg_bull["policy"]["long_tp3_trail_drop"], 14.0)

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
            "symbol": "GTRIGGERUSDT", "price": 1.009, "change_24h": 4.0,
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
        g_c += [0.9985, 1.0010, 1.0090]
        g_h += [1.0020, 1.0020, 1.0100]
        g_l += [0.9975, 0.9980, 1.0005]
        g_v += [800.0, 1100.0, 3000.0]
        df15_g = pd.DataFrame({"timestamp": [i * 900_000 for i in range(n_g)], "open": g_o, "high": g_h, "low": g_l, "close": g_c, "volume": g_v})
        df1h_g = _make_df(80, base=0.95, step=0.0006, last_close=1.009, last_high=1.012)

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
        with (
            mock.patch.object(analyzer, "fetch_klines", side_effect=_g_router),
            mock.patch.object(analyzer, "_fetch_1d_and_1w", return_value=(df1d_base.copy(), df1w_base.copy())),
            mock.patch.object(analyzer, "_evaluate_macro_track_d") as m_track_d,
            mock.patch.object(analyzer, "_evaluate_supply_overlay", return_value=ov_mock),
            mock.patch.object(analyzer, "_evaluate_weekly_daily_pro_filter", return_value={"allow": True, "score_adj": 0, "reasons": [], "htf_tag": "1D강세"}),
            mock.patch.object(analyzer, "fetch_smart_money_ls_ratio", return_value=None),
            mock.patch.object(analyzer.postmortem, "get_setup_penalty", return_value=0),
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
        self.assertIsNone(res_gap["pm_sl_payload"])  # 0.9286 < 1.18 * 0.90 = 1.062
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
        self.assertAlmostEqual(ckb_item.get("realized_weighted_pct"), 97.85, places=2)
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
        self.assertAlmostEqual(elsa_item.get("realized_weighted_pct"), 16.97, places=2)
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
        self.assertAlmostEqual(long_em_prof_item.get("realized_weighted_pct"), 10.35, places=2)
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


if __name__ == "__main__":
    unittest.main()
