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
    def test_1_fifo_selection_and_rollover_0_1_4_6(self):
        """1) 0 / 1 / 4 / 6종목 입력 시 스킵 / 1편(1종목) / 1편(4종목) / 앞 4종목 + 뒤 2종목 이월 검증."""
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

        # 4종목 -> 1편(4종목)
        syms4 = ["RUNEUSDT", "SOLUSDT", "SUIUSDT", "ARBUSDT"]
        q4 = {"items": [_make_item(s, base_ts + i * 60) for i, s in enumerate(syms4)], "processed_ids": []}
        s4 = ycb.select_batch_from_queue(q4, empty_state)
        self.assertEqual([x["symbol"] for x in s4["selected"]], syms4)
        self.assertEqual(len(s4["remaining"]), 0)

        # 6종목 -> 앞 4종목 업로드 + 뒤 2종목 다음 시간대 이월 (큐 커밋 후 정확히 2종목 보존)
        syms6 = ["RUNEUSDT", "SOLUSDT", "SUIUSDT", "ARBUSDT", "APTUSDT", "OPUSDT"]
        with tempfile.TemporaryDirectory() as td:
            q_path = os.path.join(td, "yt_capture_queue.json")
            for i, s in enumerate(syms6):
                ycb.enqueue_capture_item(s, base_ts + i * 60, {"entry_price": 1.0 + i}, queue_path=q_path)
            loaded = ycb.load_capture_queue(q_path)
            s6 = ycb.select_batch_from_queue(loaded, empty_state)
            self.assertEqual([x["symbol"] for x in s6["selected"]], syms6[:4])
            self.assertEqual([x["symbol"] for x in s6["remaining"]], syms6[4:])

            # 업로드 성공 커밋 후 뒤 2종목만 FIFO 순서대로 다음 시간대로 이월
            after = ycb.commit_queue_after_batch(
                loaded,
                completed_ids=[x["queue_item_id"] for x in s6["selected"]],
                queue_path=q_path,
            )
            self.assertEqual([x["symbol"] for x in after["items"]], ["APTUSDT", "OPUSDT"])

    def test_2_sl_invalidated_auto_exclusion_and_backfill(self):
        """2) 대기 중 손절·무효화된 항목은 렌더링 전 자동 제외되고 다음 대기 종목이 빈자리를 채워 최대 4종목 편성 검증."""
        base_ts = 1797200000
        items = [
            _make_item("RUNEUSDT", base_ts + 0),
            _make_item("BADSLUSDT", base_ts + 60),    # SL 도달 -> 제외
            _make_item("SOLUSDT", base_ts + 120),
            _make_item("INVALUSDT", base_ts + 180),   # 무효화 -> 제외
            _make_item("SUIUSDT", base_ts + 240),
            _make_item("ARBUSDT", base_ts + 300),
            _make_item("LINKUSDT", base_ts + 360),    # 5번째 유효 종목 -> 이월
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
                f"LINKUSDT_{base_ts + 360}": {"symbol": "LINKUSDT", "created_at": base_ts + 360, "sl_alerted": False},
            },
        }
        sel = ycb.select_batch_from_queue({"items": items, "processed_ids": []}, merged_state)
        self.assertEqual([it["symbol"] for it, _ in sel["excluded"]], ["BADSLUSDT", "INVALUSDT"])
        self.assertEqual([it["symbol"] for it in sel["selected"]], ["RUNEUSDT", "SOLUSDT", "SUIUSDT", "ARBUSDT"])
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

            # 반면 수익 TOP 3 리포트(upload_category='report')는 잔여 버퍼(4 < 7, 5000+1300 <= 9200)로 정상 허용!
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


if __name__ == "__main__":
    unittest.main()
