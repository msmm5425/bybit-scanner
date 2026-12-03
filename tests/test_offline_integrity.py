import importlib
import inspect
import json
import os
import sys
import tempfile
import threading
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
        self.assertIn("[3차 익절(비중 50%)]", pt_txt)
        self.assertIn("[최종 수익률(결과값)]", pt_txt)
        self.assertIn("포착금액", pt_txt)
        self.assertIn("포착 후 최고", pt_txt)


if __name__ == "__main__":
    unittest.main()
