import inspect
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_launchpad_15m_df(end_ts_ms, n_bars=180, launch_vol_mult=18.0):
    """정제 DNA 발사 패턴(횡보 응축 + 15x+ 폭발 발사 양봉 + 24h +35% 급등) 합성 15m 캔들."""
    step = 900_000
    ts = [end_ts_ms - (n_bars - 1 - i) * step for i in range(n_bars)]
    opens, highs, lows, closes, vols = [], [], [], [], []
    # 발사 지점: n_bars - 40 (충분한 선행 횡보 + 급등 지속)
    launch_i = n_bars - 40
    p = 1.0
    for i in range(n_bars):
        if i < launch_i - 8:
            # 보통 변동 횡보 (BBW ~2.5% 현실 범위)
            o = p
            c = 1.012 if i % 2 == 0 else 0.996
            h = max(o, c) * 1.006
            l = min(o, c) * 0.994
            v = 1000.0
        elif i < launch_i:
            # 직전 8봉 응축 & 거래량 건조 (BBW ~1.8%, RSI 중립, 직전봉 저점)
            o = p
            c = 1.005 if i % 2 == 0 else 0.995
            h = max(o, c) * 1.003
            l = 0.985 if i == launch_i - 1 else min(o, c) * 0.996
            v = 450.0
        elif i == launch_i:
            # 정석 발사 양봉 (대시세 18x 거래량 폭발!)
            o = p
            c = p * 1.048
            h = c * 1.004
            l = o * 0.999
            v = 1000.0 * launch_vol_mult
        else:
            # 발사 후 우상향 지속
            o = p
            c = p * 1.007
            h = c * 1.004
            l = o * 0.997
            v = 2200.0
        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
        vols.append(v)
        p = c
    return pd.DataFrame({
        "timestamp": ts,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
    })


def _make_1h_flat_then_surge_df(end_ts_ms, n_bars=72):
    step = 3_600_000
    ts = [end_ts_ms - (n_bars - 1 - i) * step for i in range(n_bars)]
    closes = [1.0 + (0.0 if i < n_bars - 12 else (i - (n_bars - 12)) * 0.03) for i in range(n_bars)]
    return pd.DataFrame({
        "timestamp": ts,
        "open": closes,
        "high": [c * 1.01 for c in closes],
        "low": [c * 0.99 for c in closes],
        "close": closes,
        "volume": [4000.0] * n_bars,
    })


class TestJan1LearningFreezeUpgrade(unittest.TestCase):
    def test_01_auto_learning_freeze_timestamp_and_modes(self):
        import config as cfg

        # 2027-01-01 00:00:00 KST 정확 검증
        dt_freeze = datetime.fromtimestamp(cfg.AUTO_LEARNING_FREEZE_TS, tz=cfg.KST)
        self.assertEqual((dt_freeze.year, dt_freeze.month, dt_freeze.day, dt_freeze.hour, dt_freeze.minute), (2027, 1, 1, 0, 0))

        before_ts = cfg.AUTO_LEARNING_FREEZE_TS - 1
        at_ts = cfg.AUTO_LEARNING_FREEZE_TS
        after_ts = cfg.AUTO_LEARNING_FREEZE_TS + 86400

        with mock.patch.dict(os.environ, {"AUTO_LEARNING_FROZEN": "auto"}):
            self.assertFalse(cfg.is_auto_learning_frozen(before_ts))
            self.assertTrue(cfg.is_auto_learning_frozen(at_ts))
            self.assertTrue(cfg.is_auto_learning_frozen(after_ts))

        with mock.patch.dict(os.environ, {"AUTO_LEARNING_FROZEN": "true"}):
            self.assertTrue(cfg.is_auto_learning_frozen(before_ts))

        with mock.patch.dict(os.environ, {"AUTO_LEARNING_FROZEN": "false"}):
            self.assertFalse(cfg.is_auto_learning_frozen(after_ts))

    def test_02_dna_quality_gate_winsorization_and_2pass_launchpad(self):
        import binance_analyzer as ba

        # 1) 대시세 25x 발사 양봉 + 스텔스 사전 거래량(1.35) 표본 보존 확인
        super_runner = {
            "change_24h": 58.0,
            "post_sustain_pct": 22.0,
            "pre_rsi6": 46.0,
            "pre_vol_dry_ratio": 1.35,
            "launch_vol_mult": 25.0,
            "pre_bb_width": 4.2,
            "pre_1h_ma20_dist": 1.1,
        }
        self.assertTrue(ba._is_clean_dna_sample(super_runner))
        # 기존 품질 경계(change_24h < 20 or sustain < 12)는 여전히 엄격 차단
        self.assertFalse(ba._is_clean_dna_sample({**super_runner, "change_24h": 18.0}))
        self.assertFalse(ba._is_clean_dna_sample({**super_runner, "post_sustain_pct": 11.5}))

        # 2) _build_regime_dna_formula 윈저라이징 (15x 초과 극단치·1.0 초과 pre_vol_dry 캡)
        samples = [
            dict(super_runner, symbol=f"S{i}USDT", btc_regime="BEAR", timestamp=1797500000 - i * 100,
                 launch_vol_mult=25.0 if i < 3 else 3.0, pre_vol_dry_ratio=1.40 if i < 2 else 0.65,
                 pattern_tag="초응축 돌파 폭발")
            for i in range(6)
        ]
        f_obj = ba._build_regime_dna_formula(samples, "BEAR", 1797500000)
        self.assertTrue(f_obj["enabled"])
        self.assertLessEqual(f_obj["launch_vol_min"], 3.5)
        self.assertLessEqual(f_obj["vol_dry_max"], 1.15)

        # 3) _find_launchpad_index 2차 완화 양봉 탐색 확인 (저거래량 1봉 폴백 회피)
        n = 100
        step = 900_000
        ts = [1797500000000 - (n - 1 - i) * step for i in range(n)]
        opens = [1.0] * n
        closes = [1.0] * n
        highs = [1.005] * n
        lows = [0.995] * n
        vols = [1000.0] * n
        # trough at 60, gentle breakout bar (1.6x vol, +0.8% gain -> 1차 기준 미달, 2차 통과) at 65, peak at 90
        lows[60] = 0.90
        opens[65], closes[65], highs[65], lows[65], vols[65] = 0.96, 0.968, 0.970, 0.958, 1700.0
        highs[90] = 1.35
        closes[90] = 1.32
        df_grad = pd.DataFrame({"timestamp": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})
        l_idx = ba._find_launchpad_index(df_grad)
        self.assertEqual(l_idx, 65)

        # 4) verify_48h_history: 24h 사후 후속 급등(+16% -> +18% 추가 = +34%) 승격 + sustain 하한 12%
        now_ts = 1797500000
        hist = {
            "records": [{
                "symbol": "FOLLOWUSDT", "price": 1.0, "change_24h": 16.0,
                "max_high_48h": 1.0, "timestamp": now_ts - 26 * 3600,
                "dna_promoted": False,
                "dna_snapshot": {
                    "dna_version": ba.DNA_VERSION,
                    "btc_regime": "BEAR",
                    "symbol": "FOLLOWUSDT",
                    "timestamp": now_ts - 26 * 3600,
                    "change_24h": 16.0,
                    "post_sustain_pct": 10.0,
                    "caught_by_scanner": False,
                    "caught_track": "MISSED",
                    "pre_bb_width": 4.0,
                    "pre_vol_dry_ratio": 0.60,
                    "launch_vol_mult": 19.5,
                    "pre_rsi6": 45.0,
                    "pre_1h_ma20_dist": 0.5,
                    "pattern_tag": "초응축 돌파 폭발",
                },
            }]
        }
        df_h = pd.DataFrame({
            "timestamp": [(now_ts - 2 * 3600) * 1000, (now_ts - 3600) * 1000],
            "open": [1.14, 1.16], "high": [1.20, 1.19], "low": [1.12, 1.15], "close": [1.16, 1.18], "volume": [100.0, 100.0],
        })
        with mock.patch.object(ba, "fetch_klines", return_value=df_h):
            ba.verify_48h_history(hist, {"FOLLOWUSDT": {"price": 1.18}}, now_ts)
        self.assertTrue(hist["records"][0]["dna_promoted"])
        prom = hist.get("promoted_dna_samples", [])
        self.assertEqual(len(prom), 1)
        self.assertGreaterEqual(prom[0]["change_24h"], 20.0)
        self.assertGreaterEqual(prom[0]["post_sustain_pct"], 12.0)

    def test_03_backfill_historical_regime_dna_mocked_end_to_end(self):
        import binance_analyzer as ba

        now_ts = 1797500000  # 2026-12-17 (pre-freeze)
        # 12종목(6 BEAR + 6 BULL)에 대해 1H 120봉 급등 이벤트 합성
        syms = [f"B{i}USDT" for i in range(6)] + [f"U{i}USDT" for i in range(6)]
        cands = [{"symbol": s, "turnover_m": 25.0 - idx, "price": 1.0} for idx, s in enumerate(syms)]
        valid_set = set(syms)

        # 각 심볼의 1H 시계열에 24h +28% 급등 + 사후 24h 지속 상승 배치
        def _fake_fetch_klines(symbol, interval="60", limit=1000, end_ms=None, allow_historical=False):
            if str(interval) == "60" and limit >= 500:
                n = 140
                step = 3_600_000
                # B*는 최근(t_bear), U*는 약간 이전(t_bull)에 급등 발생
                offset_h = 30 if symbol.startswith("B") else 55
                t_end = now_ts * 1000
                ts = [t_end - (n - 1 - i) * step for i in range(n)]
                closes = [1.0] * n
                highs = [1.01] * n
                surge_i = n - offset_h
                for i in range(surge_i, n):
                    closes[i] = 1.32 if i == surge_i else 1.38
                    highs[i] = 1.42
                return pd.DataFrame({
                    "timestamp": ts,
                    "open": closes,
                    "high": highs,
                    "low": [c * 0.99 for c in closes],
                    "close": closes,
                    "volume": [5000.0] * n,
                })
            if str(interval) == "15":
                return _make_launchpad_15m_df(end_ms or now_ts * 1000, n_bars=180, launch_vol_mult=18.0)
            if str(interval) == "60":
                return _make_1h_flat_then_surge_df(end_ms or now_ts * 1000, n_bars=72)
            return pd.DataFrame()

        split_ms = (now_ts - 42 * 3600) * 1000

        with tempfile.TemporaryDirectory() as td:
            dna_f = os.path.join(td, "top5_dna_profile.json")
            with (
                mock.patch.dict(os.environ, {"AUTO_LEARNING_FROZEN": "auto"}),
                mock.patch.object(ba, "DNA_PROFILE_FILE", dna_f),
                mock.patch.object(ba, "get_scanner_candidates", return_value=(cands, set(), set())),
                mock.patch.object(ba, "get_valid_bybit_linear_symbols", return_value=(valid_set, set())),
                mock.patch.object(ba, "_build_btc_historical_regime_series", return_value=lambda ts_ms: "BEAR" if ts_ms >= split_ms else "BULL"),
                mock.patch.object(ba, "_detect_btc_dna_regime", return_value="BEAR"),
                mock.patch.object(ba, "fetch_klines", side_effect=_fake_fetch_klines),
            ):
                res = ba.backfill_historical_regime_dna(now_ts=now_ts, max_symbols=12, target_per_regime=6)
                saved = json.loads(Path(dna_f).read_text(encoding="utf-8"))

        self.assertGreaterEqual(res["bear_added"], 5)
        self.assertGreaterEqual(res["bull_added"], 5)
        self.assertTrue(saved["regime_formulas"]["BEAR_DNA"]["enabled"])
        self.assertTrue(saved["regime_formulas"]["BULL_DNA"]["enabled"])
        self.assertEqual(saved["regime_formulas"]["BEAR_DNA"]["dna_version"], ba.DNA_VERSION)
        self.assertEqual(saved["regime_formulas"]["BULL_DNA"]["dna_version"], ba.DNA_VERSION)

    def test_04_freeze_all_learning_artifacts_and_market_cap_kept_alive(self):
        import binance_analyzer as ba
        import config as cfg
        import postmortem as pm

        freeze_ts = cfg.AUTO_LEARNING_FREEZE_TS + 32400  # 2027-01-01 09:00 KST
        with tempfile.TemporaryDirectory() as td:
            dna_f = os.path.join(td, "top5_dna_profile.json")
            hist_f = os.path.join(td, "analyzer_history.json")
            pm_f = os.path.join(td, "postmortem_db.json")
            Path(dna_f).write_text(json.dumps({
                "dna_version": ba.DNA_VERSION,
                "samples": [{"symbol": "AUSDT", "btc_regime": "BEAR", "timestamp": freeze_ts - 86400}],
                "regime_formulas": {"BEAR_DNA": {"enabled": True, "sample_count": 10, "dna_version": ba.DNA_VERSION}},
                "active_dna_formula": {"enabled": True, "sample_count": 10, "dna_version": ba.DNA_VERSION},
            }), encoding="utf-8")
            Path(hist_f).write_text(json.dumps({
                "records": [],
                "learned_tp_params": {"tp1_min_pct": 8.0, "tp2_min_pct": 14.5, "tp3_min_pct": 22.0},
            }), encoding="utf-8")
            Path(pm_f).write_text(json.dumps({"records": [], "wins": [], "engine_ver": pm.ENGINE_VER}), encoding="utf-8")

            pm.invalidate_cache()
            try:
                with (
                    mock.patch.dict(os.environ, {"AUTO_LEARNING_FROZEN": "auto"}),
                    mock.patch.object(ba, "DNA_PROFILE_FILE", dna_f),
                    mock.patch.object(ba, "HISTORY_FILE", hist_f),
                    mock.patch.object(pm, "POSTMORTEM_DB_FILE", pm_f),
                    mock.patch.object(ba.time, "time", return_value=freeze_ts),
                    mock.patch.object(ba, "update_market_cap_cache", return_value=(1200, 950)) as m_mc,
                    mock.patch.object(ba, "get_scanner_candidates") as m_cands,
                ):
                    ba.main()
                    # 시총 캐시는 동결 후에도 매일 갱신! 반면 후보군/DNA 재학습은 스킵!
                    m_mc.assert_called_once()
                    m_cands.assert_not_called()

                    dna_after = json.loads(Path(dna_f).read_text(encoding="utf-8"))
                    hist_after = json.loads(Path(hist_f).read_text(encoding="utf-8"))
                    pm_after = json.loads(Path(pm_f).read_text(encoding="utf-8"))
                    self.assertTrue(dna_after.get("frozen"))
                    self.assertTrue(hist_after.get("frozen"))
                    self.assertTrue(pm_after.get("frozen"))
                    self.assertIsInstance(pm_after.get("frozen_snapshot"), dict)

                    # 180일 뒤에도 frozen DNA 파일은 덮어쓰기/만료 차단
                    ba.update_top5_dna_profile([], freeze_ts + 180 * 86400, active_btc_regime="BEAR")
                    dna_later = json.loads(Path(dna_f).read_text(encoding="utf-8"))
                    self.assertEqual(len(dna_later.get("samples", [])), 1)
                    self.assertTrue(dna_later["regime_formulas"]["BEAR_DNA"]["enabled"])
            finally:
                pm.invalidate_cache()

    def test_05_postmortem_v4_isolation_8h_funding_rsi_rule_and_reduced_sl_weight(self):
        import postmortem as pm

        self.assertEqual(pm.ENGINE_VER, "v4")
        now_ts = 1797500000

        # 1) 구버전 v3 레코드는 v4에서 완전 격리
        v3_old = [
            {"id": f"OLD{i}", "symbol": f"OLD{i}USDT", "engine_ver": "v3", "sl_at": now_ts - 3600,
             "funding_8h_pct": 0.05, "rsi6_15m": 78.0, "track_type": "TRACK_A"}
            for i in range(6)
        ]
        self.assertEqual(pm._compute_toxic_patterns(v3_old, [], now_ts), {})

        # 2) 8H 환산 펀딩비(원시 1h 0.003% -> 8h 0.024%) 및 RSI6>=72 독성 패턴 탐지
        v4_sls = [
            {
                "id": f"F{i}", "symbol": f"F{i}USDT", "engine_ver": "v4", "sl_at": now_ts - 3600 * (i + 1),
                "track_type": "TRACK_A", "funding_pct": 0.003, "funding_interval_h": 1.0,
                "funding_8h_pct": 0.024, "rsi6_15m": 74.5, "close_type": "SL",
            }
            for i in range(5)
        ]
        tox = pm._compute_toxic_patterns(v4_sls, [], now_ts)
        self.assertIn("funding_overheat", tox)
        self.assertIn("rsi_overheat_chase", tox)

        # 3) TRAILING_100_REDUCED_SL 0.35x 경량화 검증 (5건 + 1승 -> 평활손실률 56.5% < 65%로 독성 오폭 차단)
        reduced_sls = [dict(r, close_type="TRAILING_100_REDUCED_SL") for r in v4_sls]
        one_win = [{
            "id": "W1", "symbol": "W1USDT", "engine_ver": "v4", "win_at": now_ts - 1800,
            "track_type": "TRACK_A", "funding_8h_pct": 0.024, "rsi6_15m": 74.5,
        }]
        tox_red = pm._compute_toxic_patterns(reduced_sls, one_win, now_ts)
        self.assertNotIn("funding_overheat", tox_red)
        tox_full = pm._compute_toxic_patterns(v4_sls, one_win, now_ts)
        self.assertIn("funding_overheat", tox_full)

    def test_06_postmortem_frozen_snapshot_never_expires_while_48h_cooldown_expires(self):
        import config as cfg
        import postmortem as pm

        dec30_ts = cfg.AUTO_LEARNING_FREEZE_TS - 2 * 86400  # 2026-12-30 00:00 KST
        jan01_ts = cfg.AUTO_LEARNING_FREEZE_TS + 60         # 2027-01-01 00:01 KST
        jul01_ts = cfg.AUTO_LEARNING_FREEZE_TS + 180 * 86400

        with tempfile.TemporaryDirectory() as td:
            pm_f = os.path.join(td, "postmortem_db.json")
            pm.invalidate_cache()
            try:
                with (
                    mock.patch.dict(os.environ, {"AUTO_LEARNING_FROZEN": "auto"}),
                    mock.patch.object(pm, "POSTMORTEM_DB_FILE", pm_f),
                ):
                    for i in range(5):
                        sym = "AAAUSDT" if i == 0 else f"X{i}USDT"
                        ok = pm.record_sl_postmortem(
                            {
                                "symbol": sym, "track_type": "TRACK_A",
                                "created_at": dec30_ts - 7200 - i * 60, "sl_at": dec30_ts - i * 60,
                                "entry_price": 1.0, "sl_trigger_price": 0.94, "sl_pct": 6,
                                "rsi6_15m": 75.0, "vol_mult": 2.4, "funding_8h_pct": 0.025,
                                "close_type": "SL",
                            },
                            now_ts=dec30_ts,
                        )
                        self.assertTrue(ok)

                    # 2027-01-01 동결 스냅샷 봉인
                    self.assertTrue(pm.freeze_postmortem_snapshot(now_ts=jan01_ts))
                    # 2회차 호출은 멱등(False)
                    self.assertFalse(pm.freeze_postmortem_snapshot(now_ts=jan01_ts + 60))

                    # 동결 후 신규 기록·부검 차단
                    self.assertFalse(pm.record_sl_postmortem({"symbol": "NEWUSDT", "created_at": jan01_ts}, now_ts=jan01_ts))
                    self.assertFalse(pm.record_win_postmortem({"symbol": "NEWUSDT", "created_at": jan01_ts}, now_ts=jan01_ts))
                    self.assertEqual(pm.run_post_sl_autopsy(lambda *a, **k: pd.DataFrame(), now_ts=jan01_ts), 0)

                    # 180일 뒤(2027-07-01): 구조 감점(RSI 과열 + 8H 펀딩 + overheat_tracks)은 영구 유지!
                    pen_struct = pm.get_setup_penalty(
                        "FRESHUSDT", "TRACK_A", 74.0, 2.5,
                        extra_meta={"funding_8h_pct": 0.025},
                        now_ts=jul01_ts,
                    )
                    self.assertGreaterEqual(pen_struct, 12)  # 5 + 4 + 3 = 12 (MAX_PENALTY_CAP)

                    # 180일 뒤(2027-07-01): AAAUSDT 48h 쿨다운은 자연 해제 (영구 밴 방지!)
                    pen_sym_expired = pm.get_setup_penalty("AAAUSDT", "TRACK_A", 52.0, 2.5, now_ts=jul01_ts)
                    self.assertEqual(pen_sym_expired, 0)

                    # 24시간 뒤(2026-12-31): AAAUSDT 48h 쿨다운은 정상 작동!
                    pen_sym_active = pm.get_setup_penalty("AAAUSDT", "TRACK_A", 52.0, 2.5, now_ts=dec30_ts + 86400)
                    self.assertEqual(pen_sym_active, 4)

                    # merge_postmortem_dbs: 어느 한쪽이라도 frozen이면 frozen_snapshot 보존 & 만료 삭제 금지
                    frozen_db = json.loads(Path(pm_f).read_text(encoding="utf-8"))
                    unfrozen_db = {"records": [], "wins": [], "updated_at": 0, "engine_ver": "v4"}
                    m1 = pm.merge_postmortem_dbs(unfrozen_db, frozen_db)
                    m2 = pm.merge_postmortem_dbs(frozen_db, unfrozen_db)
                    self.assertTrue(m1.get("frozen") and isinstance(m1.get("frozen_snapshot"), dict))
                    self.assertTrue(m2.get("frozen") and isinstance(m2.get("frozen_snapshot"), dict))
                    self.assertEqual(len(m1["records"]), 5)
            finally:
                pm.invalidate_cache()

    def test_07_position_tracker_passes_v4_metadata_into_postmortem_payloads(self):
        import position_tracker as pt

        t_item = {
            "track_type": "TRACK_B",
            "sub_strategy": "B_HTF",
            "macro_regime": "BTC_BEAR_MACRO",
            "orderflow": {"state": "SPOT_LED_BULL"},
            "close_type": "TRAILING_100_PROFIT",
            "score": 93,
            "created_at": 1797400000,
            "vol_mult": 2.6,
            "rsi6_15m": 62.0,
            "oi_ratio": 18.0,
            "funding_pct": 0.002,
            "funding_interval_h": 1.0,
            "funding_8h_pct": 0.016,
            "change_24h": 11.5,
            "btc_1h_pct": 0.4,
        }
        w_pay = pt._build_pm_win_payload("TESTUSDT", t_item, 1797403600, 14.2)
        self.assertEqual(w_pay["funding_8h_pct"], 0.016)
        self.assertEqual(w_pay["funding_interval_h"], 1.0)
        self.assertEqual(w_pay["macro_regime"], "BTC_BEAR_MACRO")
        self.assertEqual(w_pay["sub_strategy"], "B_HTF")
        self.assertEqual(w_pay["orderflow_state"], "SPOT_LED_BULL")
        self.assertEqual(w_pay["close_type"], "TRAILING_100_PROFIT")

        # sl_payload / sl_payload_100 코드 연결 검증
        src = inspect.getsource(pt.evaluate_single_tracked_1m)
        self.assertIn('"funding_8h_pct": _fund_8h', src)
        self.assertIn('"funding_8h_pct": _fund_8h_100', src)
        self.assertIn('"orderflow_state": str(_of_obj_100.get("state") or "")', src)

    def test_08_tp1_floor_7_5_bear_6_5_and_regime_split_tp(self):
        import analyzer
        import binance_analyzer as ba

        now_ts = 1797500000
        # 극단 저MFE 하락장 20건 + 강세장 20건 -> TP1은 무조건 >= 7.5% 방어 + by_regime 분리
        eps = {}
        for i in range(20):
            eps[f"B{i}_{now_ts - i * 100}"] = {
                "symbol": f"B{i}USDT", "created_at": now_ts - 86400 - i * 100,
                "is_long_term": False, "track_type": "TRACK_A", "macro_regime": "BTC_BEAR_MACRO",
                "max_favorable_pct": 4.2, "sl_alerted": True, "closed_alerted": True,
            }
            eps[f"U{i}_{now_ts - i * 100}"] = {
                "symbol": f"U{i}USDT", "created_at": now_ts - 86400 - i * 100,
                "is_long_term": False, "track_type": "TRACK_B", "macro_regime": "BTC_BULL_MACRO",
                "max_favorable_pct": 18.0, "trailing_closed": True, "closed_alerted": True,
            }
        p1, p2, p3, n, by_reg = ba.compute_realistic_tp_from_own_episodes({"signal_episodes": eps}, now_ts, return_by_regime=True)
        self.assertGreaterEqual(p1, 7.5)
        self.assertEqual(n, 40)
        self.assertIn("BEAR", by_reg)
        self.assertIn("BULL", by_reg)
        self.assertGreaterEqual(by_reg["BEAR"]["tp1_min_pct"], 7.5)
        self.assertGreater(by_reg["BULL"]["tp1_min_pct"], by_reg["BEAR"]["tp1_min_pct"])

        with tempfile.TemporaryDirectory() as td:
            hf = os.path.join(td, "analyzer_history.json")
            Path(hf).write_text(json.dumps({
                "dynamic_tp_tuning": {
                    "tp1_min_pct": 6.2, "tp2_min_pct": 13.0, "tp3_min_pct": 20.0,
                    "by_regime": {
                        "BEAR": {"tp1_min_pct": 6.8, "tp2_min_pct": 12.5, "tp3_min_pct": 19.5, "sample_count": 20},
                        "BULL": {"tp1_min_pct": 9.1, "tp2_min_pct": 15.5, "tp3_min_pct": 24.0, "sample_count": 20},
                    },
                }
            }), encoding="utf-8")
            with mock.patch.object(analyzer, "HISTORY_FILE", hf):
                tp_all = analyzer.get_dynamic_tp_params()
                tp_bear = analyzer.get_dynamic_tp_params("BTC_BEAR_MACRO")
                tp_bull = analyzer.get_dynamic_tp_params("BTC_BULL_MACRO")
            self.assertEqual(tp_all["tp1_min_pct"], 7.5)
            self.assertEqual(tp_bear["tp1_min_pct"], 7.5)
            self.assertEqual(tp_bull["tp1_min_pct"], 9.1)

        # 저항선 기반 TP: 일반 >= 7.5%, 약세장(0.78x) >= 6.5%
        df15_low = pd.DataFrame({"high": [100.5] * 100, "low": [99.5] * 100, "close": [100.0] * 100})
        df1h_low = pd.DataFrame({"high": [100.6] * 80, "low": [99.4] * 80, "close": [100.0] * 80})
        _, pcts_n, _ = analyzer._calculate_resistance_based_tps(100.0, df15_low, df1h_low, conservative_scale=1.0)
        _, pcts_b, _ = analyzer._calculate_resistance_based_tps(100.0, df15_low, df1h_low, conservative_scale=0.78)
        self.assertGreaterEqual(pcts_n[0], 7.5)
        self.assertGreaterEqual(pcts_b[0], 6.5)
        self.assertLess(pcts_b[0], pcts_n[0])

    def test_09_track_ab_combined_overheat_guard_logic(self):
        import analyzer
        import config as cfg

        src = inspect.getsource(analyzer.analyze_symbol)
        self.assertIn("ab_overheat_blocked = (rsi6_15m >= ab_max_rsi6) and (ma20_disp_pct >= ab_max_disp)", src)
        self.assertEqual(src.count("and (not ab_overheat_blocked)"), 2)

        # 초기 스퀴즈 발사(RSI6=75, MA20 이격=2.1%)는 허용, 과열 추격(RSI6=75, MA20 이격=4.8%)은 차단
        max_rsi = float(cfg.TRACK_AB_MAX_OVERHEAT_RSI6)
        max_disp = float(cfg.TRACK_AB_MAX_OVERHEAT_DISP_PCT)
        self.assertFalse((75.0 >= max_rsi) and (2.1 >= max_disp))
        self.assertFalse((68.0 >= max_rsi) and (5.2 >= max_disp))
        self.assertTrue((75.0 >= max_rsi) and (4.8 >= max_disp))

    def test_10_weekly_report_readiness_and_frozen_postmortem_summary(self):
        import config as cfg
        import postmortem as pm
        import weekly_report as wr

        with tempfile.TemporaryDirectory() as td:
            dna_f = os.path.join(td, "top5_dna_profile.json")
            hist_f = os.path.join(td, "analyzer_history.json")
            pm_f = os.path.join(td, "postmortem_db.json")
            Path(dna_f).write_text(json.dumps({
                "frozen": False,
                "regime_formulas": {
                    "BEAR_DNA": {"enabled": True, "sample_count": 20},
                    "BULL_DNA": {"enabled": True, "sample_count": 18},
                },
            }), encoding="utf-8")
            Path(hist_f).write_text(json.dumps({
                "frozen": False,
                "dynamic_tp_tuning": {"tp1_min_pct": 8.2},
            }), encoding="utf-8")
            Path(pm_f).write_text(json.dumps({
                "frozen": False, "engine_ver": "v4", "records": [], "wins": [],
            }), encoding="utf-8")

            pm.invalidate_cache()
            try:
                with (
                    mock.patch.dict(os.environ, {"AUTO_LEARNING_FROZEN": "auto"}),
                    mock.patch.object(wr, "DNA_PROFILE_FILE", dna_f),
                    mock.patch.object(wr, "ANALYZER_HISTORY_FILE", hist_f),
                    mock.patch.object(wr, "POSTMORTEM_DB_FILE", pm_f),
                    mock.patch.object(pm, "POSTMORTEM_DB_FILE", pm_f),
                ):
                    line_learn = wr._build_learning_readiness_line(cfg.AUTO_LEARNING_FREEZE_TS - 10 * 86400)
                    self.assertIn("BEAR_DNA 20건(활성)", line_learn)
                    self.assertIn("BULL_DNA 18건(활성)", line_learn)
                    self.assertIn("준비완료", line_learn)
                    self.assertIn("D-10", line_learn)

                    # 동결 봉인 후 대시보드 & 오답노트 요약 검증
                    Path(dna_f).write_text(json.dumps({
                        "frozen": True,
                        "regime_formulas": {
                            "BEAR_DNA": {"enabled": True, "sample_count": 20},
                            "BULL_DNA": {"enabled": True, "sample_count": 18},
                        },
                    }), encoding="utf-8")
                    Path(hist_f).write_text(json.dumps({
                        "frozen": True,
                        "dynamic_tp_tuning": {"tp1_min_pct": 8.2},
                    }), encoding="utf-8")
                    pm.freeze_postmortem_snapshot(now_ts=cfg.AUTO_LEARNING_FREEZE_TS + 60)

                    line_frz = wr._build_learning_readiness_line(cfg.AUTO_LEARNING_FREEZE_TS + 86400)
                    self.assertIn("동결 완료", line_frz)
                    pm_lines = pm.build_daily_postmortem_summary(now_ts=cfg.AUTO_LEARNING_FREEZE_TS + 86400)
                    self.assertTrue(any("동결 스냅샷" in ln for ln in pm_lines))
            finally:
                pm.invalidate_cache()

    def test_11_workflow_yaml_auto_learning_freeze_and_backfill_wiring(self):
        import scanner

        daily_yml = (REPO_ROOT / ".github" / "workflows" / "binance_daily.yml").read_text(encoding="utf-8")
        scan_yml = (REPO_ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
        weekly_yml = (REPO_ROOT / ".github" / "workflows" / "weekly_report.yml").read_text(encoding="utf-8")

        self.assertIn("backfill_dna:", daily_yml)
        self.assertIn("python binance_analyzer.py --backfill-dna", daily_yml)
        self.assertIn("postmortem_db.json", daily_yml)
        for wf in (daily_yml, scan_yml, weekly_yml):
            self.assertIn("AUTO_LEARNING_FROZEN", wf)

        scanner_src = inspect.getsource(scanner.main)
        self.assertIn("cfg.is_auto_learning_frozen(now_ts)", scanner_src)
        self.assertIn("freeze_postmortem_snapshot", scanner_src)
        self.assertIn("get_dynamic_tp_params(macro_regime)", scanner_src)


if __name__ == "__main__":
    unittest.main()
