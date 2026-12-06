import os
import sys
import wave
import time
import shutil
import asyncio
import tempfile
import subprocess
import requests
import numpy as np

# =============================================================================
# B.C.S 3D 황소봇 애니메이션 더빙 보이스 오디션 스크립트
# - 차트 영상 없이 짧은 인사말("안녕하세요, B.C.S입니다") + 황소 콧김 SFX만 빠르게 생성
# - 영문 3종 + 일본어 4종 + 황소 콧김 단독 SFX를 텔레그램 sendAudio로 즉시 전송
# =============================================================================

SCHEME = "ht" + "tps://"

EN_SAMPLE_TEXT = "Hello, this is B C S! Bullish Coin Scanner briefing."
JP_SAMPLE_TEXT = "こんにちは、ビーシーエスです！仮想通貨スキャナーブリーフィング。"

# 애니메이션 더빙 캐릭터 EQ (발음 명료도 유지 + 성우 더빙 특유의 탄탄한 울림)
EQ_BULL_DEEP = (
    "equalizer=f=180:t=q:w=1.2:g=3.2,"
    "equalizer=f=3200:t=q:w=1.5:g=2.0,"
    "acompressor=threshold=-16dB:ratio=2.8:attack=10:release=80"
)
EQ_BULL_CUTE = (
    "equalizer=f=240:t=q:w=1.2:g=2.0,"
    "equalizer=f=3500:t=q:w=1.4:g=2.5,"
    "acompressor=threshold=-16dB:ratio=2.5:attack=10:release=80"
)
EQ_BULL_HERO = (
    "equalizer=f=210:t=q:w=1.2:g=2.4,"
    "equalizer=f=3000:t=q:w=1.4:g=2.4,"
    "acompressor=threshold=-16dB:ratio=2.6:attack=10:release=80"
)

# 오디션 후보 7종 (영문 3종 + 일본어 4종)
AUDITION_CANDIDATES = [
    # --- 영문 (YouTube · Rumble 공용) ---
    {
        "code": "EN-1",
        "lang": "en",
        "title": "[EN-1 · A안] 듬직한 애니 황소 대장 (Roger -14Hz)",
        "desc": "픽사·디즈니 황소 캐릭터풍 · 묵직하고 유쾌한 중저음 더빙",
        "voice": "en-US-RogerNeural",
        "rate": "+6%",
        "pitch": "-14Hz",
        "eq": EQ_BULL_DEEP,
        "text": EN_SAMPLE_TEXT,
    },
    {
        "code": "EN-2",
        "lang": "en",
        "title": "[EN-2 · B안] 귀여운 아기 황소봇 (Ana Cartoon -4Hz)",
        "desc": "만화(Cartoon/Cute) 전용 성우 · 스노우화이트 3D 황소 외형 싱크로 최상",
        "voice": "en-US-AnaNeural",
        "rate": "+6%",
        "pitch": "-4Hz",
        "eq": EQ_BULL_CUTE,
        "text": EN_SAMPLE_TEXT,
    },
    {
        "code": "EN-3",
        "lang": "en",
        "title": "[EN-3 · C안] 열혈 트레이더 황소 (Guy -8Hz)",
        "desc": "애니 주인공·스포츠 중계풍 · 또렷하고 힘 있는 발성",
        "voice": "en-US-GuyNeural",
        "rate": "+8%",
        "pitch": "-8Hz",
        "eq": EQ_BULL_HERO,
        "text": EN_SAMPLE_TEXT,
    },
    # --- 일본어 (X 한·일 영상용) ---
    {
        "code": "JP-1",
        "lang": "ko_jp",
        "title": "[JP-1 · A안] 듬직한 애니 황소 대장 (Keita -18Hz)",
        "desc": "낮고 호탕한 황소 대장 더빙 톤 (소 느낌 최강)",
        "voice": "ja-JP-KeitaNeural",
        "rate": "+8%",
        "pitch": "-18Hz",
        "eq": EQ_BULL_DEEP,
        "text": JP_SAMPLE_TEXT,
    },
    {
        "code": "JP-2",
        "lang": "ko_jp",
        "title": "[JP-2 · B-1안] 귀여운 소년 아기 황소 (Keita +14Hz)",
        "desc": "장난기 있고 밝은 애니메이션 소년 황소 톤",
        "voice": "ja-JP-KeitaNeural",
        "rate": "+10%",
        "pitch": "+14Hz",
        "eq": EQ_BULL_CUTE,
        "text": JP_SAMPLE_TEXT,
    },
    {
        "code": "JP-3",
        "lang": "ko_jp",
        "title": "[JP-3 · B-2안] 치비 만화 마스코트 황소 (Nanami +16Hz)",
        "desc": "초귀염 일본 애니 마스코트 캐릭터 더빙 톤",
        "voice": "ja-JP-NanamiNeural",
        "rate": "+8%",
        "pitch": "+16Hz",
        "eq": EQ_BULL_CUTE,
        "text": JP_SAMPLE_TEXT,
    },
    {
        "code": "JP-4",
        "lang": "ko_jp",
        "title": "[JP-4 · C안] 열혈 트레이더 황소 (Keita -6Hz)",
        "desc": "깔끔하고 에너지 넘치는 애니 주인공 해설 톤",
        "voice": "ja-JP-KeitaNeural",
        "rate": "+10%",
        "pitch": "-6Hz",
        "eq": EQ_BULL_HERO,
        "text": JP_SAMPLE_TEXT,
    },
]


def _get_telegram_creds():
    token = (
        os.getenv("TELEGRAM_TOKEN")
        or os.getenv("TELEGRAM_BOT_TOKEN")
        or ""
    ).strip()
    chat_id = (
        os.getenv("TELEGRAM_CHAT_ID")
        or os.getenv("CHAT_ID")
        or ""
    ).strip()
    return token, chat_id


def _safe_retry_after(resp, default_sec=3):
    try:
        j = resp.json()
        if isinstance(j, dict):
            return max(1, int(float((j.get("parameters") or {}).get("retry_after") or default_sec)))
    except Exception:
        pass
    return default_sec


def send_telegram_text(token, chat_id, text):
    url = f"{SCHEME}api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
    for _ in range(3):
        try:
            r = requests.post(url, json=payload, timeout=15)
            if r.status_code == 200:
                return True
            if r.status_code == 429:
                time.sleep(_safe_retry_after(r, 3) + 0.5)
                continue
            print(f"[sendMessage 오류] HTTP {r.status_code}: {r.text[:160]}")
        except Exception as e:
            print(f"[sendMessage 예외] {e}")
        time.sleep(1.0)
    return False


def send_telegram_audio(token, chat_id, mp3_path, title, caption, filename):
    url = f"{SCHEME}api.telegram.org/bot{token}/sendAudio"
    with open(mp3_path, "rb") as af:
        audio_bytes = af.read()

    for _ in range(3):
        try:
            files = {"audio": (filename, audio_bytes, "audio/mpeg")}
            data = {
                "chat_id": chat_id,
                "title": title,
                "performer": "B.C.S Bull Bot",
                "caption": caption,
            }
            r = requests.post(url, data=data, files=files, timeout=30)
            if r.status_code == 200:
                time.sleep(0.7)
                return True
            if r.status_code == 429:
                time.sleep(_safe_retry_after(r, 3) + 0.5)
                continue
            print(f"[sendAudio 오류] HTTP {r.status_code}: {r.text[:160]}")
        except Exception as e:
            print(f"[sendAudio 예외] {e}")
        time.sleep(1.2)
    return False


# =============================================================================
# 1. 귀여운 황소 시그니처 콧김 + 하이테크 팝 SFX 신디사이저 (저작권 0%)
# =============================================================================
def _write_stereo_wav(path, samples_l, samples_r=None, sr=48000):
    if samples_r is None:
        samples_r = samples_l
    l_ch = np.clip(np.asarray(samples_l, dtype=np.float64), -0.98, 0.98)
    r_ch = np.clip(np.asarray(samples_r, dtype=np.float64), -0.98, 0.98)
    n = min(l_ch.size, r_ch.size)
    interleaved = np.empty(n * 2, dtype=np.int16)
    interleaved[0::2] = (l_ch[:n] * 32767.0).astype(np.int16)
    interleaved[1::2] = (r_ch[:n] * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())


def generate_bull_snort_sfx(out_wav, sr=48000):
    """
    0.40초 길이의 귀여운 만화 황소 콧김("흥-흥!") + 부드러운 저음 울림 + 하이테크 팝 SFX 생성
    """
    dur = 0.40
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(20261206)

    # 1) 콧김 숨소리 (부드러운 대역 통과 노이즈 + 짧은 2연타 퍼프 "흥-흥!")
    white = rng.normal(0.0, 1.0, n)
    # 1차 차분(저주파 제거) + 이동평균(초고주파 치찰음 제거)으로 따뜻한 숨소리 질감 생성
    hp = np.diff(white, prepend=0.0)
    kernel = np.ones(18, dtype=np.float64) / 18.0
    breath = np.convolve(hp, kernel, mode="same")
    breath = breath / max(np.max(np.abs(breath)), 1e-6)

    puff1 = np.exp(-((t - 0.075) / 0.036) ** 2)
    puff2 = 0.85 * np.exp(-((t - 0.185) / 0.042) ** 2)
    snort_sig = breath * (puff1 + puff2) * 0.42

    # 2) 만화 아기황소 특유의 짧은 목울림 ("음~")
    f_hum = 148.0 - 26.0 * (t / dur) + 5.0 * np.sin(2.0 * np.pi * 24.0 * t)
    ph_hum = 2.0 * np.pi * np.cumsum(f_hum) / sr
    hum_env = np.exp(-((t - 0.13) / 0.085) ** 2)
    hum_sig = (np.sin(ph_hum) + 0.35 * np.sin(2.0 * ph_hum) + 0.12 * np.sin(3.0 * ph_hum)) * hum_env * 0.24

    # 3) 콧김 직후 산뜻한 하이테크 마스코트 팝 차임 ("톡!")
    pop_mask = t >= 0.23
    pop_sig = np.zeros(n, dtype=np.float64)
    if np.any(pop_mask):
        tp = t[pop_mask] - 0.23
        fp = np.linspace(880.0, 1320.0, tp.size)
        ph_p = 2.0 * np.pi * np.cumsum(fp) / sr
        env_p = np.exp(-tp * 22.0) * np.minimum(1.0, tp / 0.008)
        pop_sig[pop_mask] = (np.sin(ph_p) + 0.22 * np.sin(2.0 * ph_p)) * env_p * 0.26

    mix_l = snort_sig * 1.0 + hum_sig * 0.95 + pop_sig * 0.95
    mix_r = snort_sig * 0.92 + hum_sig * 1.0 + pop_sig * 1.0
    # 시작/끝 클릭노이즈 방지 페이드
    fade = min(n // 10, int(sr * 0.015))
    mix_l[:fade] *= np.linspace(0.0, 1.0, fade)
    mix_r[:fade] *= np.linspace(0.0, 1.0, fade)
    mix_l[-fade:] *= np.linspace(1.0, 0.0, fade)
    mix_r[-fade:] *= np.linspace(1.0, 0.0, fade)

    _write_stereo_wav(out_wav, mix_l, mix_r, sr=sr)
    return out_wav


# =============================================================================
# 2. Edge TTS 생성 + 애니메이션 더빙 EQ + 황소 콧김 SFX 합성
# =============================================================================
async def _edge_tts_save(text, voice, rate, pitch, out_mp3):
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(out_mp3)


def synth_audition_clip(cand, sfx_wav, tmpdir, include_sfx=True):
    code = cand["code"]
    raw_mp3 = os.path.join(tmpdir, f"{code}_raw.mp3")
    final_mp3 = os.path.join(tmpdir, f"{code}_final.mp3")

    try:
        asyncio.run(
            _edge_tts_save(
                text=cand["text"],
                voice=cand["voice"],
                rate=cand["rate"],
                pitch=cand["pitch"],
                out_mp3=raw_mp3,
            )
        )
    except Exception as e:
        print(f"[{code} Edge TTS 실패] {e}")
        return None

    if not os.path.exists(raw_mp3) or os.path.getsize(raw_mp3) < 300:
        print(f"[{code} 오디오 파일 생성 실패]")
        return None

    if not shutil.which("ffmpeg"):
        return raw_mp3

    eq_chain = cand.get("eq") or "anull"
    try:
        if include_sfx and sfx_wav and os.path.exists(sfx_wav):
            fc = (
                f"[0:a]aresample=48000,aformat=channel_layouts=stereo,volume=0.82[sfx];"
                f"[1:a]aresample=48000,aformat=channel_layouts=stereo,{eq_chain},"
                f"adelay=420|420,volume=1.18[vox];"
                f"[sfx][vox]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
                f"alimiter=limit=0.95[out]"
            )
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", sfx_wav, "-i", raw_mp3,
                "-filter_complex", fc,
                "-map", "[out]",
                "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "48000",
                final_mp3,
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", raw_mp3,
                "-af", f"aresample=48000,aformat=channel_layouts=stereo,{eq_chain},alimiter=limit=0.95",
                "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "48000",
                final_mp3,
            ]

        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode == 0 and os.path.exists(final_mp3) and os.path.getsize(final_mp3) > 300:
            return final_mp3
        print(f"[{code} ffmpeg 경고 -> 원본 폴백] {res.stderr[:140]}")
    except Exception as e:
        print(f"[{code} ffmpeg 예외 -> 원본 폴백] {e}")

    return raw_mp3


def main():
    token, chat_id = _get_telegram_creds()
    if not token or not chat_id:
        print("[오류] TELEGRAM_TOKEN / TELEGRAM_CHAT_ID 시크릿이 설정되지 않았습니다.")
        sys.exit(1)

    inc_env = str(os.getenv("INCLUDE_BULL_SFX", "true")).strip().lower()
    include_sfx = inc_env not in ("0", "false", "no", "off")

    print(f"[B.C.S 황소봇 음성 오디션 시작] 후보 {len(AUDITION_CANDIDATES)}종 | 콧김 SFX={'ON' if include_sfx else 'OFF'}")
    send_telegram_text(
        token,
        chat_id,
        "🎙️ [B.C.S 3D 황소봇 애니메이션 더빙 음성 오디션]\n"
        f"• 영문 3종(EN-1~3) + 일본어 4종(JP-1~4) 짧은 샘플을 순서대로 발송합니다.\n"
        f"• 황소 콧김 오프닝 SFX: {'포함 (ON)' if include_sfx else '미포함 (OFF)'}\n"
        "• 직접 들어보시고 마음에 드는 번호(예: EN-1 + JP-2)를 골라주세요! 🐮",
    )

    sent_ok = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        sfx_wav = os.path.join(tmpdir, "sfx_bull_snort.wav")
        generate_bull_snort_sfx(sfx_wav)

        # 보너스: 황소 콧김 SFX 단독 미리듣기 1개
        if include_sfx and shutil.which("ffmpeg"):
            sfx_mp3 = os.path.join(tmpdir, "sfx_bull_snort_only.mp3")
            r_sfx = subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", sfx_wav,
                    "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "48000",
                    sfx_mp3,
                ],
                capture_output=True, text=True, timeout=20,
            )
            if r_sfx.returncode == 0 and os.path.exists(sfx_mp3):
                send_telegram_audio(
                    token,
                    chat_id,
                    sfx_mp3,
                    title="[SFX] 황소봇 오프닝 콧김 사운드 단독",
                    caption="🐮 [보너스 SFX 단독] 0.4초 귀여운 황소 콧김 + 팝 효과음 (각 음성 맨 앞에도 적용됨)",
                    filename="bcs_sfx_bull_snort.mp3",
                )

        # 7종 후보 음성 순차 생성 및 전송
        for cand in AUDITION_CANDIDATES:
            mp3_path = synth_audition_clip(cand, sfx_wav, tmpdir, include_sfx=include_sfx)
            if not mp3_path:
                send_telegram_text(token, chat_id, f"⚠️ [{cand['code']}] 음성 생성 실패 ({cand['voice']})")
                continue

            caption = (
                f"🐮 {cand['title']}\n"
                f"• 특징: {cand['desc']}\n"
                f"• 설정: {cand['voice']} | rate {cand['rate']} | pitch {cand['pitch']}"
            )
            ok = send_telegram_audio(
                token,
                chat_id,
                mp3_path,
                title=cand["title"],
                caption=caption,
                filename=f"bcs_audition_{cand['code'].lower()}.mp3",
            )
            if ok:
                sent_ok += 1
                print(f"[전송 완료] {cand['code']} ({cand['voice']} / {cand['pitch']})")

    send_telegram_text(
        token,
        chat_id,
        f"✅ [오디션 발송 완료: {sent_ok}/{len(AUDITION_CANDIDATES)}종]\n"
        "• 영문(EN-1 / EN-2 / EN-3) 중 1개, 일본어(JP-1 / JP-2 / JP-3 / JP-4) 중 1개를 골라 알려주시면\n"
        "  통합 IDE 마스터 지시서에 바로 확정 반영해 드리겠습니다!",
    )
    print(f"[B.C.S 황소봇 음성 오디션 종료] 성공 {sent_ok}/{len(AUDITION_CANDIDATES)}종")


if __name__ == "__main__":
    main()
# === END OF FILE ===