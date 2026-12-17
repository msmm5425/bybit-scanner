import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import copy_master
import youtube_uploader


class _FakeHttpError(Exception):
    """googleapiclient.errors.HttpError 호환 오프라인 테스트 예외."""

    def __init__(self, status: int, reason: str, message: str = ""):
        super().__init__(message or f"HttpError {status}: {reason}")
        self.resp = mock.Mock(status=status)
        self.content = json.dumps(
            {"error": {"code": status, "message": message or reason, "errors": [{"reason": reason}]}}
        ).encode("utf-8")


class _FakeReq:
    def __init__(self, handler):
        self._handler = handler
        self._use_direct_execute = True

    def execute(self):
        return self._handler()


class _FakeYouTubeService:
    """실제 API 호출 없이 videos.insert / videos.update / thumbnails.set / captions.insert를 모킹."""

    def __init__(
        self,
        *,
        insert_error=None,
        fail_insert_with_localizations=False,
        update_error=None,
        thumb_error=None,
        caption_error_by_lang=None,
        video_id="VID_TEST_001",
    ):
        self.insert_calls = []
        self.update_calls = []
        self.thumb_calls = []
        self.caption_calls = []
        self._insert_error = insert_error
        self._fail_insert_with_localizations = fail_insert_with_localizations
        self._update_error = update_error
        self._thumb_error = thumb_error
        self._caption_error_by_lang = dict(caption_error_by_lang or {})
        self._video_id = video_id

    def videos(self):
        svc = self

        class _Videos:
            def insert(self, **kwargs):
                def _run():
                    svc.insert_calls.append(kwargs)
                    if svc._insert_error is not None:
                        raise svc._insert_error
                    if svc._fail_insert_with_localizations and "localizations" in str(kwargs.get("part", "")):
                        raise _FakeHttpError(400, "invalidLocalization", "Bad localization payload")
                    return {"id": svc._video_id}

                return _FakeReq(_run)

            def update(self, **kwargs):
                def _run():
                    svc.update_calls.append(kwargs)
                    if svc._update_error is not None:
                        raise svc._update_error
                    return {"id": svc._video_id}

                return _FakeReq(_run)

        return _Videos()

    def thumbnails(self):
        svc = self

        class _Thumbs:
            def set(self, **kwargs):
                def _run():
                    svc.thumb_calls.append(kwargs)
                    if svc._thumb_error is not None:
                        raise svc._thumb_error
                    return {"items": [{"default": {"url": "https://img.example/t.png"}}]}

                return _FakeReq(_run)

        return _Thumbs()

    def captions(self):
        svc = self

        class _Captions:
            def insert(self, **kwargs):
                def _run():
                    svc.caption_calls.append(kwargs)
                    lang = ((kwargs.get("body") or {}).get("snippet") or {}).get("language", "")
                    err = svc._caption_error_by_lang.get(lang)
                    if err is not None:
                        raise err
                    return {"id": f"cap_{lang}"}

                return _FakeReq(_run)

        return _Captions()


def _make_sample_meta_bundle(
    tmpdir: str,
    *,
    locale_mode: str = "growth",
    upload_key: str = "RUNEUSDT_20261214T0000Z_signal",
    inject_ko: bool = False,
):
    vid_p = os.path.join(tmpdir, "master_en.mp4")
    thumb_p = os.path.join(tmpdir, "thumb.png")
    Path(vid_p).write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    Path(thumb_p).write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    sub_paths = {}
    for code, fname in (("es", "sub_es.srt"), ("pt-BR", "sub_pt_br.srt"), ("ja", "sub_ja.srt")):
        sp = os.path.join(tmpdir, fname)
        Path(sp).write_text("1\n00:00:01,000 --> 00:00:04,000\nSample cue\n", encoding="utf-8")
        sub_paths[code] = sp
    if inject_ko:
        ko_sp = os.path.join(tmpdir, "sub_ko.srt")
        Path(ko_sp).write_text("1\n00:00:01,000 --> 00:00:04,000\n한국어 차단 테스트\n", encoding="utf-8")
        sub_paths["ko"] = ko_sp

    rec_doc = {
        "symbol": "RUNEUSDT",
        "base_coin": "RUNE",
        "price": 1.25,
        "entry_low": 1.245,
        "entry_high": 1.252,
        "display_tps": [
            {"pct": 8.0, "price_str": "1.35"},
            {"pct": 15.0, "price_str": "1.44"},
            {"pct": 25.0, "price_str": "1.56"},
            {"pct": 55.0, "price_str": "1.94"},
            {"pct": 126.8, "price_str": "2.835"},
        ],
        "chapters": [
            {"t": 0.0, "label_en": "Cover · $RUNE"},
            {"t": 23.0, "label_en": "AI Neural Engine"},
        ],
    }
    active = copy_master.get_active_yt_localization_locales(locale_mode)
    meta_by_lang = copy_master.build_signal_youtube_meta_dict(rec_doc, langs=["en"] + list(active))
    payload = copy_master.build_youtube_meta_i18n_json_payload(
        upload_key=upload_key,
        symbol="RUNEUSDT",
        video_path=vid_p,
        thumbnail_path=thumb_p,
        meta_by_lang=meta_by_lang,
        subtitle_paths_by_lang=sub_paths,
        locale_mode=locale_mode,
    )
    if inject_ko:
        payload["localizations"]["ko"] = {"title": "한국어 주입", "description": "차단되어야 함"}
        payload["localizations"]["ko-KR"] = {"title": "한국어 주입2", "description": "차단되어야 함"}
        payload["subtitles"]["ko"] = sub_paths["ko"]

    meta_json_p = os.path.join(tmpdir, "youtube_meta_i18n.json")
    copy_master.write_youtube_meta_i18n_json(payload, meta_json_p)
    return meta_json_p, payload


class TestYouTubeUploader(unittest.TestCase):
    def test_1_locale_whitelist_and_korean_block(self):
        """1) growth 모드 14개국 localizations + 3개국(es/pt-BR/ja) 자막만 허용, ko/ko-KR 강제 차단 검증."""
        growth_list = copy_master.get_active_yt_localization_locales("growth")
        self.assertEqual(len(growth_list), 14)
        self.assertEqual(
            growth_list,
            ["es", "pt-BR", "ja", "de", "fr", "it", "nl", "pl", "ar", "id", "hi", "ru", "uk", "bn"],
        )
        for sub_l in copy_master.YT_SUBTITLE_LOCALES:
            self.assertIn(sub_l, growth_list)

        with tempfile.TemporaryDirectory() as td:
            meta_p, _ = _make_sample_meta_bundle(td, locale_mode="growth", inject_ko=True)
            raw_bytes = Path(meta_p).read_bytes()
            # UTF-8 without BOM
            self.assertFalse(raw_bytes.startswith(b"\xef\xbb\xbf"))
            parsed = json.loads(raw_bytes.decode("utf-8"))

            locs = youtube_uploader.sanitize_localizations(parsed["localizations"], locale_mode="growth")
            self.assertEqual(len(locs), 14)
            for bad in ("ko", "ko-KR", "ko_KR", "KO"):
                self.assertNotIn(bad, locs)

            subs = youtube_uploader.filter_subtitle_map(parsed["subtitles"])
            self.assertEqual(list(subs.keys()), ["es", "pt-BR", "ja"])
            self.assertNotIn("ko", subs)

    def test_2_revenue_mode_switch(self):
        """2) YT_LOCALE_MODE=revenue 설정 시 9개국만 포함되고 id/hi/ru/uk/bn 제외 검증."""
        with mock.patch.dict(os.environ, {"YT_LOCALE_MODE": "revenue"}, clear=False):
            rev_list = copy_master.get_active_yt_localization_locales()
            self.assertEqual(rev_list, ["es", "pt-BR", "ja", "de", "fr", "it", "nl", "pl", "ar"])
            self.assertEqual(len(rev_list), 9)
            for excl in ("id", "hi", "ru", "uk", "bn", "ko"):
                self.assertNotIn(excl, rev_list)

            with tempfile.TemporaryDirectory() as td:
                _, payload_growth = _make_sample_meta_bundle(td, locale_mode="growth")
                rev_sanitized = youtube_uploader.sanitize_localizations(
                    payload_growth["localizations"], locale_mode="revenue"
                )
                self.assertEqual(
                    list(rev_sanitized.keys()),
                    ["es", "pt-BR", "ja", "de", "fr", "it", "nl", "pl", "ar"],
                )

    def test_3_metadata_sanitizer_and_token_preservation(self):
        """3) 100자 제목 절단, <> 제거, UTF-8 · 보존, $TICKER/타임스탬프 보존, 팁 0% 및 NFA 면책 보존 검증."""
        long_title = "<ALERT> $RUNEUSDT.P Live Detection · Max TP5 +126.8% " + ("Breakout Momentum " * 6) + "| B.C.S"
        t_out = youtube_uploader.sanitize_youtube_title(long_title)
        self.assertLessEqual(len(t_out), 100)
        self.assertNotIn("<", t_out)
        self.assertNotIn(">", t_out)
        self.assertIn("$RUNEUSDT.P", t_out)
        self.assertIn("·", t_out)
        self.assertIn("+126.8%", t_out)

        raw_desc = "00:00 Cover <test>\n00:23 AI Scan $RUNEUSDT.P +126.8%\n" + ("A" * 5200) + "\nScanner data output only. (NFA) @BCS_scanner"
        d_out = youtube_uploader.sanitize_youtube_description(raw_desc)
        self.assertLessEqual(len(d_out), 5000)
        self.assertNotIn("<", d_out)
        self.assertNotIn(">", d_out)
        self.assertIn("00:00 Cover", d_out)
        self.assertIn("00:23 AI Scan $RUNEUSDT.P +126.8%", d_out)
        self.assertIn("NFA", d_out)
        copy_master.assert_zero_tip_text(d_out)

        tags_out = youtube_uploader.sanitize_youtube_tags(
            ["RUNE", "RUNE", "한국어태그", "technical analysis", "Bybit<Futures>"] + [f"tag_{i:02d}_crypto" for i in range(60)]
        )
        self.assertNotIn("한국어태그", tags_out)
        self.assertIn("RUNE", tags_out)
        self.assertEqual(tags_out.count("RUNE"), 1)
        total_len = sum(len(t) + (2 if " " in t else 0) for t in tags_out) + max(0, len(tags_out) - 1)
        self.assertLessEqual(total_len, 500)

    def test_4_four_step_upload_mock_and_units(self):
        """4) 정상 4단계 업로드: videos.insert(14개국 동시, defaultLanguage=en) -> thumbnails.set -> captions.insert(3회, sync 미전달) 및 1,250유닛 검증."""
        with tempfile.TemporaryDirectory() as td:
            meta_p, _ = _make_sample_meta_bundle(td, locale_mode="growth", inject_ko=True)
            q_path = os.path.join(td, "yt_quota_state.json")
            fake_yt = _FakeYouTubeService(video_id="YT_OK_123")
            tg_msgs = []
            fake_ntf = mock.Mock()
            fake_ntf.send_telegram_single.side_effect = lambda msg, **kw: tg_msgs.append(msg) or True

            pt_now = datetime(2026, 12, 14, 10, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
            with (
                mock.patch.dict(os.environ, {"YT_AUTO_UPLOAD_ENABLED": "true", "YT_PRIVACY_STATUS": "private", "YT_LOCALE_MODE": "growth"}, clear=False),
                mock.patch.object(youtube_uploader, "_build_media_upload", side_effect=lambda p, **kw: {"path": p, **kw}),
            ):
                res = youtube_uploader.upload_from_meta_json(
                    meta_p,
                    youtube_service=fake_yt,
                    quota_state_path=q_path,
                    notif_mod=fake_ntf,
                    now_dt=pt_now,
                )

            self.assertTrue(res["ok"])
            self.assertFalse(res["fallback"])
            self.assertEqual(res["video_id"], "YT_OK_123")
            self.assertEqual(res["units_used"], 1250)
            self.assertEqual(res["daily_uploads"], 1)
            self.assertEqual(res["daily_units"], 1250)
            self.assertEqual(len(fake_yt.insert_calls), 1)
            ins_kw = fake_yt.insert_calls[0]
            self.assertEqual(ins_kw["part"], "snippet,status,localizations")
            self.assertEqual(ins_kw["body"]["snippet"]["defaultLanguage"], "en")
            self.assertEqual(ins_kw["body"]["snippet"]["defaultAudioLanguage"], "en")
            self.assertEqual(ins_kw["body"]["status"]["privacyStatus"], "private")
            self.assertFalse(ins_kw["body"]["status"]["selfDeclaredMadeForKids"])
            self.assertEqual(len(ins_kw["body"]["localizations"]), 14)
            self.assertNotIn("ko", ins_kw["body"]["localizations"])
            self.assertEqual(len(fake_yt.update_calls), 0)
            self.assertEqual(len(fake_yt.thumb_calls), 1)
            self.assertEqual(len(fake_yt.caption_calls), 3)
            cap_langs = []
            for c_kw in fake_yt.caption_calls:
                self.assertNotIn("sync", c_kw)
                self.assertFalse(c_kw["body"]["snippet"]["isDraft"])
                cap_langs.append(c_kw["body"]["snippet"]["language"])
            self.assertEqual(cap_langs, ["es", "pt-BR", "ja"])
            # 임시 파일 정리 검증
            self.assertFalse(os.path.exists(meta_p))
            # 텔레그램 결과 보고에 /translations 검토 링크 포함
            self.assertEqual(len(tg_msgs), 1)
            self.assertIn("https://studio.youtube.com/video/YT_OK_123/translations", tg_msgs[0])

    def test_5_videos_update_fallback_on_400(self):
        """5) videos.insert 400(localizations) 발생 시 영상 우선 업로드 후 videos.update로 14개국 등록(+50유닛 -> 총 1,300유닛) 검증."""
        with tempfile.TemporaryDirectory() as td:
            meta_p, _ = _make_sample_meta_bundle(td, locale_mode="growth")
            q_path = os.path.join(td, "yt_quota_state.json")
            fake_yt = _FakeYouTubeService(video_id="YT_FB_456", fail_insert_with_localizations=True)
            fake_ntf = mock.Mock()

            with (
                mock.patch.dict(os.environ, {"YT_AUTO_UPLOAD_ENABLED": "true", "YT_PRIVACY_STATUS": "private"}, clear=False),
                mock.patch.object(youtube_uploader, "_build_media_upload", side_effect=lambda p, **kw: {"path": p, **kw}),
            ):
                res = youtube_uploader.upload_from_meta_json(
                    meta_p,
                    youtube_service=fake_yt,
                    quota_state_path=q_path,
                    notif_mod=fake_ntf,
                )

            self.assertTrue(res["ok"])
            self.assertTrue(res["used_update_fallback"])
            self.assertEqual(len(fake_yt.insert_calls), 2)
            self.assertEqual(fake_yt.insert_calls[0]["part"], "snippet,status,localizations")
            self.assertEqual(fake_yt.insert_calls[1]["part"], "snippet,status")
            self.assertEqual(len(fake_yt.update_calls), 1)
            self.assertEqual(fake_yt.update_calls[0]["part"], "snippet,localizations")
            self.assertEqual(len(fake_yt.update_calls[0]["body"]["localizations"]), 14)
            self.assertEqual(res["units_used"], 1300)

    def test_6_pacific_time_daily_reset_and_cap_guard(self):
        """6) PT(America/Los_Angeles) 날짜 변경 시 카운터 초기화, 일일 7편 도달 시 API 미호출 및 폴백 반환 검증."""
        with tempfile.TemporaryDirectory() as td:
            q_path = os.path.join(td, "yt_quota_state.json")
            youtube_uploader.save_yt_quota_state(
                {"pt_date": "2026-12-13", "uploads": 7, "general_units": 9100, "uploaded_keys": ["OLD_KEY"]},
                state_path=q_path,
            )
            # 다음날 PT 자정 이후 -> uploads/general_units 초기화, uploaded_keys 보존
            pt_next = datetime(2026, 12, 14, 0, 5, tzinfo=ZoneInfo("America/Los_Angeles"))
            reset_st = youtube_uploader.load_yt_quota_state(state_path=q_path, now_dt=pt_next)
            self.assertEqual(reset_st["pt_date"], "2026-12-14")
            self.assertEqual(reset_st["uploads"], 0)
            self.assertEqual(reset_st["general_units"], 0)
            self.assertEqual(reset_st["uploaded_keys"], ["OLD_KEY"])

            # 동일 날짜 7편 도달 -> API 호출 0회 & fallback=True
            youtube_uploader.save_yt_quota_state(
                {"pt_date": "2026-12-14", "uploads": 7, "general_units": 8750, "uploaded_keys": ["OLD_KEY"]},
                state_path=q_path,
            )
            meta_p, _ = _make_sample_meta_bundle(td, upload_key="NEW_KEY_8")
            fake_yt = _FakeYouTubeService()
            fake_ntf = mock.Mock()
            with mock.patch.dict(os.environ, {"YT_AUTO_UPLOAD_ENABLED": "true", "YT_DAILY_MAX_UPLOADS": "7"}, clear=False):
                res = youtube_uploader.upload_from_meta_json(
                    meta_p,
                    youtube_service=fake_yt,
                    quota_state_path=q_path,
                    notif_mod=fake_ntf,
                    now_dt=pt_next,
                )
            self.assertFalse(res["ok"])
            self.assertTrue(res["fallback"])
            self.assertEqual(len(fake_yt.insert_calls), 0)

    def test_7_http_403_quota_immediate_abort_and_idempotency(self):
        """7) HTTP 403 quotaExceeded 시 재시도 없이 즉시 폴백 반환 + 동일 upload_key 재실행 시 스킵 검증."""
        with tempfile.TemporaryDirectory() as td:
            q_path = os.path.join(td, "yt_quota_state.json")
            meta_p, _ = _make_sample_meta_bundle(td, upload_key="KEY_QUOTA_403")
            fake_yt = _FakeYouTubeService(insert_error=_FakeHttpError(403, "quotaExceeded", "Quota exceeded"))
            fake_ntf = mock.Mock()
            with (
                mock.patch.dict(os.environ, {"YT_AUTO_UPLOAD_ENABLED": "true"}, clear=False),
                mock.patch.object(youtube_uploader, "_build_media_upload", side_effect=lambda p, **kw: {"path": p, **kw}),
                mock.patch.object(youtube_uploader.time, "sleep") as m_sleep,
            ):
                res_403 = youtube_uploader.upload_from_meta_json(
                    meta_p,
                    youtube_service=fake_yt,
                    quota_state_path=q_path,
                    notif_mod=fake_ntf,
                )
            self.assertFalse(res_403["ok"])
            self.assertTrue(res_403["fallback"])
            self.assertEqual(len(fake_yt.insert_calls), 1)  # 재시도 0회
            m_sleep.assert_not_called()

            # Idempotency: 이미 업로드된 upload_key는 API 호출 없이 스킵
            youtube_uploader.save_yt_quota_state(
                {"pt_date": "2026-12-14", "uploads": 1, "general_units": 1250, "uploaded_keys": ["DUP_KEY_001"]},
                state_path=q_path,
            )
            meta_dup, _ = _make_sample_meta_bundle(td, upload_key="DUP_KEY_001")
            fake_yt2 = _FakeYouTubeService()
            pt_now = datetime(2026, 12, 14, 11, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
            with mock.patch.dict(os.environ, {"YT_AUTO_UPLOAD_ENABLED": "true"}, clear=False):
                res_dup = youtube_uploader.upload_from_meta_json(
                    meta_dup,
                    youtube_service=fake_yt2,
                    quota_state_path=q_path,
                    notif_mod=fake_ntf,
                    now_dt=pt_now,
                )
            self.assertTrue(res_dup["ok"])
            self.assertTrue(res_dup["skipped"])
            self.assertEqual(res_dup["reason"], "duplicate_upload_key")
            self.assertEqual(len(fake_yt2.insert_calls), 0)

    def test_8_log_masking_secrets_never_exposed(self):
        """8) 예외 발생 시 YT_REFRESH_TOKEN, YT_CLIENT_SECRET, access_token이 로그와 텔레그램에 절대 미노출 검증."""
        sec_ref = "1//0gSECRET_REFRESH_TOKEN_XYZ987654"
        sec_cli = "GOCSPX-SUPER_SECRET_CLIENT_123456"
        sec_acc = "ya29.a0AfH6SM_ACCESS_TOKEN_LEAK_TEST"
        tg_msgs = []
        fake_ntf = mock.Mock()
        fake_ntf.send_telegram_single.side_effect = lambda msg, **kw: tg_msgs.append(msg) or True

        with tempfile.TemporaryDirectory() as td:
            q_path = os.path.join(td, "yt_quota_state.json")
            meta_p, _ = _make_sample_meta_bundle(td, upload_key="KEY_MASK_TEST")
            leaky_err = RuntimeError(
                f"OAuth failed: refresh_token={sec_ref} client_secret={sec_cli} Authorization: Bearer {sec_acc}"
            )
            fake_yt = _FakeYouTubeService(insert_error=leaky_err)
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "YT_AUTO_UPLOAD_ENABLED": "true",
                        "YT_CLIENT_ID": "123456789-test.apps.googleusercontent.com",
                        "YT_CLIENT_SECRET": sec_cli,
                        "YT_REFRESH_TOKEN": sec_ref,
                    },
                    clear=False,
                ),
                mock.patch.object(youtube_uploader, "_build_media_upload", side_effect=lambda p, **kw: {"path": p, **kw}),
            ):
                res = youtube_uploader.upload_from_meta_json(
                    meta_p,
                    youtube_service=fake_yt,
                    quota_state_path=q_path,
                    notif_mod=fake_ntf,
                )

        self.assertFalse(res["ok"])
        combined = res["reason"] + "\n" + "\n".join(tg_msgs)
        for secret_val in (sec_ref, sec_cli, sec_acc):
            self.assertNotIn(secret_val, combined)
        self.assertIn("***", combined)

    def test_9_hangul_body_firewall_title_desc_localizations_and_srt(self):
        """9) 비-ko 코드(en/es/ja/pt-BR)로 위장 유입된 한글 문자도 제목·설명·현지화·.srt 자막 본문에서 강제 차단 검증."""
        # 비한글 다국어(일본어 한자/가나, 아랍어, 러시아어, 힌디어, 벵골어)는 오탐 0%
        self.assertFalse(youtube_uploader.contains_hangul("仮想通貨 スキャナー検出 · Крипто · كريبتو · क्रिप्टो · ক্রিপ্টো"))
        self.assertTrue(youtube_uploader.contains_hangul("Live Scan 포착 완료"))
        self.assertTrue(youtube_uploader.contains_hangul("test ㄱㄴㄷ"))

        # 제목·설명 한글 직접 주입 -> 예외 차단
        with self.assertRaises(ValueError):
            youtube_uploader.sanitize_youtube_title("$RUNE 실시간 포착 | B.C.S")
        with self.assertRaises(ValueError):
            youtube_uploader.sanitize_youtube_description("Scanner signal 한글 설명\nNFA")

        # 현지화 중 1개 언어(de)에 한글 오염 -> de만 제외, 나머지 13개국 정상 유지
        with tempfile.TemporaryDirectory() as td:
            meta_p, payload = _make_sample_meta_bundle(td, locale_mode="growth", upload_key="KEY_HANGUL_GUARD")
            payload["localizations"]["de"]["title"] = "$RUNE 한글 오염 제목 | B.C.S"
            # pt-BR .srt 자막 본문에 한글 오염 주입
            Path(payload["subtitles"]["pt-BR"]).write_text(
                "1\n00:00:01,000 --> 00:00:04,000\nDetecção 한글 오염 자막\n",
                encoding="utf-8",
            )
            copy_master.write_youtube_meta_i18n_json(payload, meta_p)

            q_path = os.path.join(td, "yt_quota_state.json")
            fake_yt = _FakeYouTubeService(video_id="YT_NO_KO_999")
            fake_ntf = mock.Mock()
            with (
                mock.patch.dict(os.environ, {"YT_AUTO_UPLOAD_ENABLED": "true", "YT_PRIVACY_STATUS": "private"}, clear=False),
                mock.patch.object(youtube_uploader, "_build_media_upload", side_effect=lambda p, **kw: {"path": p, **kw}),
            ):
                res = youtube_uploader.upload_from_meta_json(
                    meta_p,
                    youtube_service=fake_yt,
                    quota_state_path=q_path,
                    notif_mod=fake_ntf,
                )

            self.assertTrue(res["ok"])
            self.assertNotIn("de", res["localized_locales"])
            self.assertEqual(len(res["localized_locales"]), 13)
            # 오염된 pt-BR 자막은 captions.insert 미호출, 정상 es/ja 2개국만 업로드
            self.assertEqual(res["captions_uploaded"], ["es", "ja"])
            self.assertIn("pt-BR(hangul_blocked)", res["captions_failed"])
            self.assertEqual(len(fake_yt.caption_calls), 2)

            # 기본 영문 제목(default_meta)에 한글 오염 시 업로드 자체를 전면 차단(API 호출 0회)
            meta_bad_p, payload_bad = _make_sample_meta_bundle(td, locale_mode="growth", upload_key="KEY_HANGUL_EN_BLOCK")
            payload_bad["default_meta"]["title"] = "$RUNE 한국어 제목 차단 | B.C.S"
            copy_master.write_youtube_meta_i18n_json(payload_bad, meta_bad_p)
            fake_yt_bad = _FakeYouTubeService()
            with (
                mock.patch.dict(os.environ, {"YT_AUTO_UPLOAD_ENABLED": "true"}, clear=False),
                mock.patch.object(youtube_uploader, "_build_media_upload", side_effect=lambda p, **kw: {"path": p, **kw}),
            ):
                res_bad = youtube_uploader.upload_from_meta_json(
                    meta_bad_p,
                    youtube_service=fake_yt_bad,
                    quota_state_path=q_path,
                    notif_mod=fake_ntf,
                )
            self.assertFalse(res_bad["ok"])
            self.assertTrue(res_bad["fallback"])
            self.assertEqual(len(fake_yt_bad.insert_calls), 0)
            self.assertIn("Hangul", res_bad["reason"])


if __name__ == "__main__":
    unittest.main()
