import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import copy_master
import youtube_capture_batch as ycb
import youtube_uploader


def _make_item(sym: str, ts: int, price: float = 1.0):
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return {
        "queue_item_id": f"{sym}_{dt.strftime('%Y%m%dT%H%M%SZ')}",
        "symbol": sym,
        "detected_at_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "video_payload_ref": {
            "episode_key": f"{sym}_{ts}",
            "created_at": ts,
            "entry_price": price,
            "entry_low": price * 0.995,
            "entry_high": price * 1.005,
            "stop_price": price * 0.94,
            "sl_pct": 6,
            "display_tps": [
                {"pct": 8.0, "price_str": f"{price * 1.08:.4f}"},
                {"pct": 15.0, "price_str": f"{price * 1.15:.4f}"},
                {"pct": 25.0, "price_str": f"{price * 1.25:.4f}"},
                {"pct": 55.0, "price_str": f"{price * 1.55:.4f}"},
                {"pct": 120.0, "price_str": f"{price * 2.20:.4f}"},
            ],
        },
    }


class TestYouTubeCaptureQueue(unittest.TestCase):
    def test_1_fifo_selection_and_rollover_0_1_6_8(self):
        """1) 0 / 1 / 6 / 8종목 입력 시 스킵 / 1편(1종목) / 1편(6종목) / 앞 6종목 + 뒤 2종목 이월 검증."""
        empty_state = {"tracked": {}, "signal_episodes": {}}

        # 0종목 -> 스킵
        s0 = ycb.select_batch_from_queue({"items": [], "processed_ids": []}, empty_state)
        self.assertEqual(len(s0["selected"]), 0)
        self.assertEqual(len(s0["remaining"]), 0)

        base_ts = 1797200000
        # 1종목 -> 1편(1종목)
        q1 = {"items": [_make_item("RUNEUSDT", base_ts)], "processed_ids": []}
        s1 = ycb.select_batch_from_queue(q1, empty_state)
        self.assertEqual([x["symbol"] for x in s1["selected"]], ["RUNEUSDT"])
        self.assertEqual(len(s1["remaining"]), 0)

        # 6종목 -> 1편(6종목)
        syms6 = ["RUNEUSDT", "SOLUSDT", "SUIUSDT", "ARBUSDT", "LINKUSDT", "RIVERUSDT"]
        q6 = {"items": [_make_item(s, base_ts + i * 60) for i, s in enumerate(syms6)], "processed_ids": []}
        s6 = ycb.select_batch_from_queue(q6, empty_state)
        self.assertEqual([x["symbol"] for x in s6["selected"]], syms6)
        self.assertEqual(len(s6["remaining"]), 0)

        # 8종목 -> 앞 6종목 업로드 + 뒤 2종목 다음 시간대 이월 (큐 커밋 후 정확히 2종목 보존)
        syms8 = ["RUNEUSDT", "SOLUSDT", "SUIUSDT", "ARBUSDT", "LINKUSDT", "RIVERUSDT", "APTUSDT", "OPUSDT"]
        with tempfile.TemporaryDirectory() as td:
            q_path = os.path.join(td, "yt_capture_queue.json")
            for i, s in enumerate(syms8):
                ycb.enqueue_capture_item(s, base_ts + i * 60, {"entry_price": 1.0 + i}, queue_path=q_path)
            loaded = ycb.load_capture_queue(q_path)
            s8 = ycb.select_batch_from_queue(loaded, empty_state)
            self.assertEqual([x["symbol"] for x in s8["selected"]], syms8[:6])
            self.assertEqual([x["symbol"] for x in s8["remaining"]], syms8[6:])

            # 업로드 성공 커밋 후 뒤 2종목만 FIFO 순서대로 다음 시간대로 이월
            after = ycb.commit_queue_after_batch(
                loaded,
                completed_ids=[x["queue_item_id"] for x in s8["selected"]],
                queue_path=q_path,
            )
            self.assertEqual([x["symbol"] for x in after["items"]], ["APTUSDT", "OPUSDT"])

    def test_2_sl_invalidated_auto_exclusion_and_backfill(self):
        """2) 대기 중 손절·무효화된 항목은 렌더링 전 자동 제외되고 다음 대기 종목이 빈자리를 채워 최대 6종목 편성 검증."""
        base_ts = 1797200000
        items = [
            _make_item("RUNEUSDT", base_ts + 0),
            _make_item("BADSLUSDT", base_ts + 60),    # SL 도달 -> 제외
            _make_item("SOLUSDT", base_ts + 120),
            _make_item("INVALUSDT", base_ts + 180),   # 무효화 -> 제외
            _make_item("SUIUSDT", base_ts + 240),
            _make_item("ARBUSDT", base_ts + 300),
            _make_item("RIVERUSDT", base_ts + 360),
            _make_item("XDCUSDT", base_ts + 420),
            _make_item("LINKUSDT", base_ts + 480),    # 7번째 유효 종목 -> 이월
        ]
        merged_state = {
            "tracked": {},
            "signal_episodes": {
                f"RUNEUSDT_{base_ts + 0}": {"symbol": "RUNEUSDT", "created_at": base_ts + 0, "sl_alerted": False},
                f"BADSLUSDT_{base_ts + 60}": {"symbol": "BADSLUSDT", "created_at": base_ts + 60, "sl_alerted": True, "sl_at": base_ts + 900},
                f"SOLUSDT_{base_ts + 120}": {"symbol": "SOLUSDT", "created_at": base_ts + 120, "sl_alerted": False},
                f"INVALUSDT_{base_ts + 180}": {"symbol": "INVALUSDT", "created_at": base_ts + 180, "status": "INVALIDATED"},
                f"SUIUSDT_{base_ts + 240}": {"symbol": "SUIUSDT", "created_at": base_ts + 240, "sl_alerted": False},
                f"ARBUSDT_{base_ts + 300}": {"symbol": "ARBUSDT", "created_at": base_ts + 300, "sl_alerted": False},
                f"RIVERUSDT_{base_ts + 360}": {"symbol": "RIVERUSDT", "created_at": base_ts + 360, "sl_alerted": False},
                f"XDCUSDT_{base_ts + 420}": {"symbol": "XDCUSDT", "created_at": base_ts + 420, "sl_alerted": False},
                f"LINKUSDT_{base_ts + 480}": {"symbol": "LINKUSDT", "created_at": base_ts + 480, "sl_alerted": False},
            },
        }
        sel = ycb.select_batch_from_queue({"items": items, "processed_ids": []}, merged_state)
        self.assertEqual([it["symbol"] for it, _ in sel["excluded"]], ["BADSLUSDT", "INVALUSDT"])
        self.assertEqual(
            [it["symbol"] for it in sel["selected"]],
            ["RUNEUSDT", "SOLUSDT", "SUIUSDT", "ARBUSDT", "RIVERUSDT", "XDCUSDT"],
        )
        self.assertEqual([it["symbol"] for it in sel["remaining"]], ["LINKUSDT"])

    def test_3_no_ttl_expiry_no_reorder_and_keep_same_symbol_redetection(self):
        """3) 24시간+ 경과·다중 이월 유효 종목 및 동일 심볼 별도 포착 건이 삭제·재정렬되지 않고 FIFO 유지 검증."""
        ts_old_48h = 1797000000  # 48시간 이상 전
        ts_mid = 1797100000      # 20시간 전
        ts_new = 1797200000      # 최근 동일 심볼 재포착

        with tempfile.TemporaryDirectory() as td:
            q_path = os.path.join(td, "yt_capture_queue.json")
            # 의도적으로 오래된 종목(score 개념 없음)과 동일 심볼(SOLUSDT) 2건을 별도 시점으로 추가
            i1 = ycb.enqueue_capture_item("SOLUSDT", ts_old_48h, {"entry_price": 100.0}, queue_path=q_path)
            i2 = ycb.enqueue_capture_item("RUNEUSDT", ts_mid, {"entry_price": 2.0}, queue_path=q_path)
            i3 = ycb.enqueue_capture_item("SOLUSDT", ts_new, {"entry_price": 115.0}, queue_path=q_path)
            self.assertNotEqual(i1["queue_item_id"], i3["queue_item_id"])

            # 이전 SOLUSDT(ts_old_48h)가 아닌 다른 시점 상태가 섞여 있어도 유효 3건 모두 FIFO 순서 그대로 보존
            merged_state = {
                "tracked": {
                    "SOLUSDT": {"symbol": "SOLUSDT", "created_at": ts_new, "sl_alerted": False},
                },
                "signal_episodes": {
                    f"SOLUSDT_{ts_old_48h}": {"symbol": "SOLUSDT", "created_at": ts_old_48h, "sl_alerted": False},
                    f"RUNEUSDT_{ts_mid}": {"symbol": "RUNEUSDT", "created_at": ts_mid, "sl_alerted": False},
                    f"SOLUSDT_{ts_new}": {"symbol": "SOLUSDT", "created_at": ts_new, "sl_alerted": False},
                },
            }
            loaded = ycb.load_capture_queue(q_path)
            sel = ycb.select_batch_from_queue(loaded, merged_state)
            self.assertEqual(len(sel["excluded"]), 0)
            self.assertEqual(
                [x["queue_item_id"] for x in sel["selected"]],
                [i1["queue_item_id"], i2["queue_item_id"], i3["queue_item_id"]],
            )

            # 이전 SOLUSDT(ts_old_48h)만 SL 처리되더라도 최신 재포착 SOLUSDT(ts_new)는 절대 제외되지 않음
            merged_state["signal_episodes"][f"SOLUSDT_{ts_old_48h}"]["sl_alerted"] = True
            sel2 = ycb.select_batch_from_queue(loaded, merged_state)
            self.assertEqual([it["queue_item_id"] for it, _ in sel2["excluded"]], [i1["queue_item_id"]])
            self.assertEqual([it["queue_item_id"] for it in sel2["selected"]], [i2["queue_item_id"], i3["queue_item_id"]])

    def test_4_four_coin_pack_srt_offset_merge_and_chapters(self):
        """4) 4종목 합본 3개국 .srt 타임코드 누적 오프셋 병합 및 설명란 챕터 타임스탬프·14개국 메타 정확성 검증."""
        # 각 세그먼트 길이: 143.0s (02:23), 143.0s (04:46), 143.0s (07:09), 145.5s
        seg_specs = [("RUNE", 143.0), ("SOL", 143.0), ("SUI", 143.0), ("ARB", 145.5)]
        chapters = ycb.build_pack_chapters(seg_specs)
        self.assertEqual(
            [(c["t"], c["label"]) for c in chapters],
            [(0.0, "$RUNE"), (143.0, "$SOL"), (286.0, "$SUI"), (429.0, "$ARB")],
        )

        # 3개국 SRT 누적 오프셋 병합 검증
        srt_seg1 = "1\n00:00:02,500 --> 00:00:06,000\nRUNE signal detected\n"
        srt_seg2 = "1\n00:00:01,000 --> 00:00:04,500\nSOL breakout confirmed\n"
        srt_seg3 = "1\n00:00:00,250 --> 00:00:03,750\nSUI level unlocked\n"
        srt_seg4 = "1\n00:00:05,000 --> 00:00:09,000\nARB target mapped\n"
        merged_srt = ycb.merge_srt_texts_with_offsets(
            [(srt_seg1, 143.0), (srt_seg2, 143.0), (srt_seg3, 143.0), (srt_seg4, 145.5)]
        )
        cues = ycb.parse_srt_cues(merged_srt)
        self.assertEqual(len(cues), 4)
        self.assertIn("1\n00:00:02,500 --> 00:00:06,000\nRUNE signal detected", merged_srt)
        self.assertIn("2\n00:02:24,000 --> 00:02:27,500\nSOL breakout confirmed", merged_srt)
        self.assertIn("3\n00:04:46,250 --> 00:04:49,750\nSUI level unlocked", merged_srt)
        self.assertIn("4\n00:07:14,000 --> 00:07:18,000\nARB target mapped", merged_srt)

        # 4종목 합본 제목·챕터·14개국 현지화(한국어 0%) 검증
        pack_items = [
            _make_item("RUNEUSDT", 1797200000)["video_payload_ref"] | {"symbol": "RUNEUSDT", "base_coin": "RUNE", "price": 1.2},
            _make_item("SOLUSDT", 1797200060)["video_payload_ref"] | {"symbol": "SOLUSDT", "base_coin": "SOL", "price": 180.0},
            _make_item("SUIUSDT", 1797200120)["video_payload_ref"] | {"symbol": "SUIUSDT", "base_coin": "SUI", "price": 3.4},
            _make_item("ARBUSDT", 1797200180)["video_payload_ref"] | {"symbol": "ARBUSDT", "base_coin": "ARB", "price": 0.9},
        ]
        active14 = copy_master.get_active_yt_localization_locales("growth")
        meta_all = copy_master.build_capture_pack_youtube_meta_dict(
            pack_items, chapters, langs=["en"] + list(active14), window_label="2026-12-16 12:00 KST"
        )
        self.assertEqual(
            meta_all["en"]["title"],
            "$RUNE · $SOL · $SUI · $ARB Live Detections (4-Coin Pack) | B.C.S",
        )
        self.assertLessEqual(len(youtube_uploader.sanitize_youtube_title(meta_all["en"]["title"])), 100)
        for lc in ["en"] + list(active14):
            self.assertIn("00:00 $RUNE", meta_all[lc]["description"])
            self.assertIn("02:23 $SOL", meta_all[lc]["description"])
            self.assertIn("04:46 $SUI", meta_all[lc]["description"])
            self.assertIn("07:09 $ARB", meta_all[lc]["description"])
            self.assertIn("NFA", meta_all[lc]["description"])
        self.assertNotIn("ko", meta_all)

        # 1종목일 때는 기존 단편 포착 제목 포맷 유지 확인
        single_meta = copy_master.build_capture_pack_youtube_meta_dict([pack_items[0]], [], langs=["en", "ja"])
        self.assertIn("Live Detection · Max TP5", single_meta["en"]["title"])

    def test_5_daily_quota_split_capture_4_vs_report_buffer_3(self):
        """5) 일일 할당량 분리: 포착 합본 4편 도달 시 포착은 차단되지만 수익 TOP 3·주간 리포트 버퍼 3편은 정상 허용 검증."""
        with tempfile.TemporaryDirectory() as td:
            q_path = os.path.join(td, "yt_quota_state.json")
            pt_now = datetime(2026, 12, 16, 10, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
            # 포착 합본 이미 4편 완료 (총 4/7편, 5,000/9,200유닛)
            youtube_uploader.save_yt_quota_state(
                {
                    "pt_date": "2026-12-16",
                    "uploads": 4,
                    "capture_uploads": 4,
                    "general_units": 5000,
                    "uploaded_keys": ["C1", "C2", "C3", "C4"],
                },
                state_path=q_path,
            )

            vid_p = os.path.join(td, "m.mp4")
            Path(vid_p).write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)

            # 5번째 포착 합본 시도 -> capture 한도(4/4)로 즉시 차단 & 폴백
            cap_json = os.path.join(td, "cap5.json")
            copy_master.write_youtube_meta_i18n_json(
                {
                    "upload_key": "CAPTURE_5",
                    "upload_category": "capture",
                    "symbol": "RUNEUSDT",
                    "video_path": vid_p,
                    "thumbnail_path": "",
                    "default_language": "en",
                    "default_audio_language": "en",
                    "category_id": "27",
                    "locale_mode": "growth",
                    "default_meta": {"title": "$RUNE Live Detection | B.C.S", "description": "NFA", "tags": ["Crypto"]},
                    "localizations": {},
                    "subtitles": {},
                },
                cap_json,
            )
            fake_ntf = mock.Mock()
            fake_svc = mock.Mock()
            with mock.patch.dict(
                os.environ,
                {"YT_AUTO_UPLOAD_ENABLED": "true", "YT_DAILY_MAX_UPLOADS": "7", "YT_CAPTURE_DAILY_MAX_UPLOADS": "4"},
                clear=False,
            ):
                res_cap = youtube_uploader.upload_from_meta_json(
                    cap_json,
                    youtube_service=fake_svc,
                    quota_state_path=q_path,
                    notif_mod=fake_ntf,
                    cleanup_temp_files=False,
                    now_dt=pt_now,
                )
            self.assertFalse(res_cap["ok"])
            self.assertTrue(res_cap["fallback"])
            self.assertIn("capture=4/4", res_cap["reason"])
            limit_msg = fake_ntf.send_telegram_single.call_args[0][0]
            self.assertIn("수익 TOP 4", limit_msg)
            self.assertNotIn("TOP 3", limit_msg)

            # 반면 수익 TOP 4 리포트(upload_category='report')는 잔여 버퍼(4 < 7, 5000+1300 <= 9200)로 정상 허용!
            rep_json = os.path.join(td, "rep1.json")
            copy_master.write_youtube_meta_i18n_json(
                {
                    "upload_key": "TOP3_20261216_report",
                    "upload_category": "report",
                    "symbol": "BCS_TOP3",
                    "video_path": vid_p,
                    "thumbnail_path": "",
                    "default_language": "en",
                    "default_audio_language": "en",
                    "category_id": "27",
                    "locale_mode": "growth",
                    "default_meta": {"title": "TOP 3 PEAK Winners | B.C.S", "description": "NFA", "tags": ["Crypto"]},
                    "localizations": {},
                    "subtitles": {},
                },
                rep_json,
            )

            class _OkReq:
                _use_direct_execute = True
                def execute(self):
                    return {"id": "REP_VID_777"}

            fake_svc.videos.return_value.insert.return_value = _OkReq()
            with (
                mock.patch.dict(
                    os.environ,
                    {"YT_AUTO_UPLOAD_ENABLED": "true", "YT_DAILY_MAX_UPLOADS": "7", "YT_CAPTURE_DAILY_MAX_UPLOADS": "4"},
                    clear=False,
                ),
                mock.patch.object(youtube_uploader, "_build_media_upload", side_effect=lambda p, **kw: {"path": p}),
            ):
                res_rep = youtube_uploader.upload_from_meta_json(
                    rep_json,
                    youtube_service=fake_svc,
                    quota_state_path=q_path,
                    notif_mod=fake_ntf,
                    cleanup_temp_files=False,
                    now_dt=pt_now,
                )
            self.assertTrue(res_rep["ok"])
            self.assertEqual(res_rep["video_id"], "REP_VID_777")
            self.assertEqual(res_rep["daily_uploads"], 5)
            self.assertEqual(res_rep["daily_capture_uploads"], 4)  # 리포트는 capture 카운터 미증가
            done_msg = fake_ntf.send_telegram_single.call_args[0][0]
            self.assertIn("BCS_TOP4", done_msg)
            self.assertNotIn("BCS_TOP3", done_msg)

    def test_6_same_6h_kst_slot_dedup_guard(self):
        """6) 동일 6시간 KST 마감 슬롯(00/06/12/18 KST) 중복 실행 시 렌더링·업로드 없이 스킵 & 대기 큐 보존 검증."""
        with tempfile.TemporaryDirectory() as td:
            q_path = os.path.join(td, "yt_capture_queue.json")
            quota_path = os.path.join(td, "yt_quota_state.json")
            base_ts = 1797480000
            ycb.enqueue_capture_item("RIVERUSDT", base_ts, {"entry_price": 2.5}, queue_path=q_path)

            # 2026-12-17 12:05 KST 슬롯이 이미 업로드 완료된 상태
            kst_12_30 = datetime(2026, 12, 17, 12, 30, tzinfo=ZoneInfo("Asia/Seoul"))
            youtube_uploader.save_yt_quota_state(
                {
                    "pt_date": "2026-12-16",
                    "uploads": 1,
                    "capture_uploads": 1,
                    "general_units": 1250,
                    "uploaded_keys": ["CAPTURE_20261217_12KST_ARBUSDT_20261217T020124Z"],
                },
                state_path=quota_path,
            )

            self.assertEqual(
                ycb.has_slot_already_uploaded(youtube_uploader.load_yt_quota_state(quota_path, now_dt=kst_12_30), "20261217_12KST"),
                "CAPTURE_20261217_12KST_ARBUSDT_20261217T020124Z",
            )
            self.assertIsNone(
                ycb.has_slot_already_uploaded(youtube_uploader.load_yt_quota_state(quota_path, now_dt=kst_12_30), "20261217_18KST")
            )

            with (
                mock.patch.dict(os.environ, {"YT_AUTO_UPLOAD_ENABLED": "true"}, clear=False),
                mock.patch("weekly_report.load_merged_state_readonly", return_value={"tracked": {}, "signal_episodes": {}}),
                mock.patch("video_signal_v2.generate_signal_chart_video_bytes_v2") as m_render,
            ):
                res = ycb.run_capture_batch(
                    queue_path=q_path,
                    quota_state_path=quota_path,
                    now_dt=kst_12_30,
                    force_enable=False,
                )
            self.assertTrue(res["ok"])
            self.assertTrue(res["skipped"])
            self.assertEqual(res["reason"], "slot_already_uploaded:20261217_12KST")
            self.assertEqual(res["carried_over_count"], 1)
            m_render.assert_not_called()
            # 대기 큐 항목이 유실되지 않고 다음 18:05 KST 슬롯으로 보존됨
            after_q = ycb.load_capture_queue(q_path)
            self.assertEqual([x["symbol"] for x in after_q["items"]], ["RIVERUSDT"])

    def test_7_six_coin_title_multiplier_strip_and_compaction_within_100(self):
        """7) 6종목 합본 제목 100자 초과 시 1000 등 숫자 배수 접두어 우선 생략 + 필요 시 +N 축약(14개국 전부 <=100자) 검증."""
        # Case A: 1000/10000 접두어 6종목 -> 숫자 생략만으로 6개 모두 원형 보존 + (6-Coin Pack) 유지
        mult_syms = ["1000PEPEUSDT", "1000BONKUSDT", "1000FLOKIUSDT", "10000SATSUSDT", "1000RATSUSDT", "1000SHIBUSDT"]
        items_a = [
            _make_item(s, 1797200000 + i * 60)["video_payload_ref"] | {"symbol": s, "base_coin": s[:-4], "price": 0.01}
            for i, s in enumerate(mult_syms)
        ]
        ch_a = ycb.build_pack_chapters([(s[:-4], 120.0) for s in mult_syms])
        active14 = copy_master.get_active_yt_localization_locales("growth")
        meta_a = copy_master.build_capture_pack_youtube_meta_dict(items_a, ch_a, langs=["en"] + list(active14))
        en_t_a = meta_a["en"]["title"]
        self.assertLessEqual(len(en_t_a), 100)
        self.assertIn("$PEPE · $BONK · $FLOKI · $SATS · $RATS · $SHIB", en_t_a)
        self.assertNotIn("$1000PEPE", en_t_a)
        self.assertTrue(en_t_a.endswith("(6-Coin Pack) | B.C.S"))
        for lc in ["en"] + list(active14):
            t_loc = meta_a[lc]["title"]
            self.assertLessEqual(len(t_loc), 100, f"{lc} title exceeded 100 chars: {t_loc}")
            self.assertTrue(t_loc.endswith("| B.C.S"))

        # Case B: 숫자 생략 후에도 초장문 6종목 -> +N 축약으로 Pack 라벨 손상 없이 14개국 전부 <=100자
        long_syms = [
            "1000000BABYDOGEUSDT",
            "FARTCOINUSDT",
            "POPCATMEMEUSDT",
            "VIRTUALPROTOCOLUSDT",
            "HYPERLIQUIDUSDT",
            "PENGUCOINUSDT",
        ]
        items_b = [
            _make_item(s, 1797200000 + i * 60)["video_payload_ref"] | {"symbol": s, "base_coin": s[:-4], "price": 1.0}
            for i, s in enumerate(long_syms)
        ]
        meta_b = copy_master.build_capture_pack_youtube_meta_dict(items_b, [], langs=["en"] + list(active14))
        for lc in ["en"] + list(active14):
            t_loc = meta_b[lc]["title"]
            self.assertLessEqual(len(t_loc), 100, f"{lc} ultra-long title exceeded 100 chars: {t_loc}")
            self.assertTrue(t_loc.endswith("| B.C.S"))
        self.assertIn("+", meta_b["en"]["title"])
        self.assertIn("(6-Coin Pack) | B.C.S", meta_b["en"]["title"])
        # 설명란에는 6개 전체 종목과 해시태그 6개가 그대로 유지됨
        for s in long_syms:
            self.assertIn(f"({s})", meta_b["en"]["description"])

    def test_8_alert_x_buttons_reach_profit_without_trailing_and_sl_search_only(self):
        """8) 도달·익절 알림(트레일링 제외 인용 복사 + X 내 포착글 검색) 및 손절 알림(X 검색 단독) 버튼 검증."""
        import pandas as pd
        import position_tracker

        # 검색 URL 생성 검증 (일반 티커 vs 숫자 접두 티커)
        u_norm = position_tracker.build_x_capture_search_url("RIVERUSDT")
        self.assertEqual(u_norm, "https://x.com/search?q=from%3ABCS_scanner%20%24RIVER&src=typed_query&f=live")
        u_num = position_tracker.build_x_capture_search_url("1000PEPEUSDT")
        self.assertEqual(u_num, "https://x.com/search?q=from%3ABCS_scanner%201000PEPEUSDT&src=typed_query&f=live")

        # x_tweet_url 저장 시 1클릭 인용 URL 자동 승격 검증
        mk_quote_direct = position_tracker.build_alert_x_reply_markup(
            "RIVERUSDT",
            alert_kind="reach_profit",
            en_quote_text="✅ [TP1 Reached!] $RIVER (RIVERUSDT)",
            tweet_url="https://x.com/BCS_scanner/status/1234567890",
        )
        self.assertEqual(len(mk_quote_direct["inline_keyboard"]), 2)
        self.assertIn("x.com/intent/post?", mk_quote_direct["inline_keyboard"][1][0]["url"])
        self.assertIn("status%2F1234567890", mk_quote_direct["inline_keyboard"][1][0]["url"])

        # 실전 position_tracker 평가: TP1 도달 + 최종 익절 마감 vs 손절 마감
        tp_params = {"tp1_min_pct": 8.0, "tp2_min_pct": 15.0, "tp3_min_pct": 25.0}
        t0 = 1_800_000_000
        t0_ms = t0 * 1000

        # (A) TP1 도달 -> 알림 본문은 트레일링 문구 유지, 버튼 원문은 트레일링 제외 + X 검색 버튼 2행
        it_tp1 = {
            "symbol": "RIVERUSDT", "track_type": "TRACK_B", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.94, "stop_price": 0.94, "sl_pct": 6,
            "tps": [1.08, 1.15, 1.25], "tp_pcts": [8.0, 15.0, 25.0],
            "trailing_callback_pct": 11.5,
        }
        df1m_tp1 = pd.DataFrame({
            "timestamp": [t0_ms + 60_000],
            "open": [1.02], "high": [1.09], "low": [1.01], "close": [1.085], "volume": [100.0],
        })
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=None),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df1m_tp1),
        ):
            out_tp1 = position_tracker.evaluate_single_tracked_1m("RIVERUSDT", it_tp1, t0 + 120, tp_params)
        self.assertEqual(len(out_tp1["messages"]), 1)
        self.assertIn("트레일링", out_tp1["messages"][0])  # 한국어 알림 본문은 그대로 유지!
        rows_tp1 = out_tp1["message_markups"][0]["inline_keyboard"]
        self.assertEqual(len(rows_tp1), 2)
        q_tp1 = rows_tp1[0][0]["copy_text"]["text"]
        for banned in ("trailing", "trail", "callback", "stop"):
            self.assertNotIn(banned, q_tp1.lower())
        self.assertIn("TP1 Reached", q_tp1)
        self.assertIn("Detected", q_tp1)
        self.assertEqual(rows_tp1[1][0]["url"], u_norm)

        # (B) 최종 수익 마감 -> 한글 본문(트레일링·실정산)은 유지, 영문 인용 복사는 포착가->최고가 2줄만 (체결가·실정산·트레일링 비노출)
        df1m_exit = pd.DataFrame({
            "timestamp": [t0_ms + 120_000, t0_ms + 180_000],
            "open": [1.09, 1.26], "high": [1.30, 1.27], "low": [1.08, 1.14], "close": [1.26, 1.145], "volume": [100.0, 100.0],
        })
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=None),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df1m_exit),
        ):
            out_win = position_tracker.evaluate_single_tracked_1m("RIVERUSDT", it_tp1, t0 + 300, tp_params)
        self.assertTrue(it_tp1.get("closed_alerted"))
        self.assertIn("트레일링", out_win["messages"][-1])
        self.assertIn("최종 확정 수익률", out_win["messages"][-1])
        rows_win = out_win["message_markups"][-1]["inline_keyboard"]
        self.assertEqual(len(rows_win), 2)
        q_win = rows_win[0][0]["copy_text"]["text"]
        for banned in ("trailing", "trail", "callback", "stop", "-> close", "close ", "result", "held", "take-profit"):
            self.assertNotIn(banned, q_win.lower())
        self.assertIn("[100% Profit Closed] $RIVER (RIVERUSDT)", q_win)
        self.assertIn("Detected ", q_win)
        self.assertIn("-> Peak ", q_win)
        self.assertEqual(len(q_win.splitlines()), 2)
        self.assertEqual(rows_win[1][0]["url"], u_norm)

        # (B-2) 본절 부근 트레일링 마감 -> 개인 본절 체결 비공개(인용 복사 버튼 없이 X 검색 버튼 단독 1개)
        it_be = {
            "symbol": "STRKUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.94, "stop_price": 0.94, "sl_pct": 6,
            "tps": [1.08, 1.15, 1.25], "tp_pcts": [8.0, 15.0, 25.0],
            "trailing_callback_pct": 10.0, "tp1_hit": True, "tp1_alerted": True,
            "trailing_armed": True, "trailing_armed_ts_ms": t0_ms + 60_000,
            "max_high_price": 1.109, "max_favorable_pct": 10.9,
            "trail_confirmed_high": 1.109, "trail_confirmed_stop": 0.9981,
            "last_closed_bar_ts_ms": t0_ms + 60_000,
        }
        df1m_be = pd.DataFrame({
            "timestamp": [t0_ms + 120_000],
            "open": [1.01], "high": [1.01], "low": [0.997], "close": [0.9975], "volume": [100.0],
        })
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=None),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df1m_be),
        ):
            out_be = position_tracker.evaluate_single_tracked_1m("STRKUSDT", it_be, t0 + 180, tp_params)
        self.assertTrue(it_be.get("be_closed"))
        rows_be = out_be["message_markups"][-1]["inline_keyboard"]
        self.assertEqual(len(rows_be), 1)
        self.assertNotIn("copy_text", rows_be[0][0])

        # (C) 손절 알림 -> 기존 영문 복사 버튼 없이 X 내 포착글 열기 버튼 단독 1개
        it_sl = {
            "symbol": "1000PEPEUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.94, "stop_price": 0.94, "sl_pct": 6,
            "tps": [1.08, 1.15, 1.25], "tp_pcts": [8.0, 15.0, 25.0],
        }
        df1m_sl = pd.DataFrame({
            "timestamp": [t0_ms + 60_000],
            "open": [0.99], "high": [0.99], "low": [0.93], "close": [0.935], "volume": [100.0],
        })
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=None),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df1m_sl),
        ):
            out_sl = position_tracker.evaluate_single_tracked_1m("1000PEPEUSDT", it_sl, t0 + 120, tp_params)
        self.assertTrue(it_sl.get("sl_alerted"))
        rows_sl = out_sl["message_markups"][0]["inline_keyboard"]
        self.assertEqual(len(rows_sl), 1)
        self.assertNotIn("copy_text", rows_sl[0][0])
        self.assertEqual(rows_sl[0][0]["url"], u_num)

        # (D) TRAILING_100_REDUCED_SL (최고점 >= +8.0%) -> 본인 한글 알림은 유지, X 버튼은 중복 방지로 None (미부착)
        it_rsl = {
            "symbol": "ALGOUSDT", "track_type": "TRACK_A", "is_long_term": False,
            "created_at": t0, "entry_price": 1.0,
            "initial_stop_price": 0.94, "stop_price": 0.94, "sl_pct": 6,
            "tps": [1.08, 1.15, 1.25], "tp_pcts": [8.0, 15.0, 25.0],
            "trailing_callback_pct": 10.0, "tp1_hit": True, "tp1_alerted": True,
            "trailing_armed": True, "trailing_armed_ts_ms": t0_ms + 60_000,
            "max_high_price": 1.085, "max_favorable_pct": 8.5,
            "trail_confirmed_high": 1.085, "trail_confirmed_stop": 0.9765,
            "last_closed_bar_ts_ms": t0_ms + 60_000,
        }
        df1m_rsl = pd.DataFrame({
            "timestamp": [t0_ms + 120_000],
            "open": [1.00], "high": [1.00], "low": [0.975], "close": [0.976], "volume": [100.0],
        })
        with (
            mock.patch.object(position_tracker.cfg, "USE_SIMPLE_TRAILING_100", True),
            mock.patch.object(position_tracker, "_fetch_post_candles_no_gap", return_value=None),
            mock.patch.object(position_tracker, "fetch_verified_1m_klines", return_value=df1m_rsl),
        ):
            out_rsl = position_tracker.evaluate_single_tracked_1m("ALGOUSDT", it_rsl, t0 + 180, tp_params)
        self.assertTrue(it_rsl.get("trailing_reduced_sl"))
        self.assertIn("손실 축소", out_rsl["messages"][-1])
        self.assertIsNone(out_rsl["message_markups"][-1])


if __name__ == "__main__":
    unittest.main()
