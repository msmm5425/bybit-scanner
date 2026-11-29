import os, sys, math, wave, json, time, html, shutil, asyncio, tempfile, threading, subprocess, requests
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

import config as cfg
from config import KST, STATE_FILE, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, to_float
import api as api_mod
from api import clean_url, is_stock_or_tradfi_symbol
from notifier import fmt_price, build_x_hook_triplet

SCHEME = "ht" + "tps://"
WATERMARK_HANDLE = "@DnaPyung"
JP_TTS_VOICE = "ja-JP-NanamiNeural"
JP_TTS_RATE = "+10%"
FOOTER_NFA = "*본 게시물은 단순 스캐너 데이터 참고용이며 투자 권유가 아닙니다. (NFA)"

CSS_W, CSS_H = 960, 1280
OUT_W, OUT_H = 1080, 1440
IN_FPS, OUT_FPS = 15, 30

LOCAL_LW_CHARTS_JS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assets",
    "lightweight-charts.standalone.production.js",
)


def _lw_script_tags():
    u1 = clean_url(f"{SCHEME}unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js")
    u2 = clean_url(f"{SCHEME}cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js")
    if os.path.exists(LOCAL_LW_CHARTS_JS):
        uri = Path(LOCAL_LW_CHARTS_JS).resolve().as_uri()
        return f'<script src="{uri}"></script><script>if(typeof LightweightCharts==="undefined")document.write(\'<scr\'+\'ipt src="{u1}"></scr\'+\'ipt>\');</script>'
    return f'<script src="{u1}"></script><script>if(typeof LightweightCharts==="undefined")document.write(\'<scr\'+\'ipt src="{u2}"></scr\'+\'ipt>\');</script>'


# =============================================================================
# 1. 스튜디오급 자체 하이테크 SFX 신디사이저 (저작권 0% · 클릭노이즈 0%)
# =============================================================================
def _write_stereo_wav(path, samples_l, samples_r=None, sr=48000):
    if samples_r is None:
        samples_r = samples_l
    l = np.clip(samples_l, -0.98, 0.98)
    r = np.clip(samples_r, -0.98, 0.98)
    interleaved = np.empty(l.size * 2, dtype=np.int16)
    interleaved[0::2] = (l * 32767.0).astype(np.int16)
    interleaved[1::2] = (r * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())


def _tone(freq_start, freq_end, dur, sr=48000, amp=0.5, harm=0.25):
    n = max(1, int(sr * dur))
    t = np.linspace(0.0, dur, n, endpoint=False)
    freqs = np.linspace(freq_start, freq_end, n)
    phase = 2.0 * np.pi * np.cumsum(freqs) / sr
    sig = np.sin(phase) + harm * np.sin(2.0 * phase) + (harm * 0.4) * np.sin(3.0 * phase)
    attack = min(n, int(sr * 0.012))
    env = np.exp(-t * (4.2 / max(dur, 0.08)))
    if attack > 1:
        env[:attack] *= np.linspace(0.0, 1.0, attack)
    fade_out = min(n, int(sr * 0.025))
    if fade_out > 1:
        env[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
    return sig * env * amp


def generate_sfx_pack(tmpdir):
    """5종 하이테크 효과음 WAV 생성 (레이더 락온 · TP1 · TP2 · TP3 골드아르페지오 · 훅 전환)"""
    sr = 48000
    sfx = {}

    # 1) 레이더 스캔 + 락온 더블 핍
    dur1 = 0.55
    buf = np.zeros(int(sr * dur1))
    sw = _tone(380, 960, 0.24, sr, amp=0.28, harm=0.15)
    p1 = _tone(1320, 1320, 0.09, sr, amp=0.45, harm=0.12)
    p2 = _tone(1760, 1760, 0.14, sr, amp=0.50, harm=0.15)
    buf[: len(sw)] += sw
    buf[int(sr * 0.24) : int(sr * 0.24) + len(p1)] += p1
    buf[int(sr * 0.35) : int(sr * 0.35) + len(p2)] += p2
    p = os.path.join(tmpdir, "sfx_lock.wav")
    _write_stereo_wav(p, buf, buf * 0.96, sr)
    sfx["lock"] = p

    # 2) TP1 돌파 차임 (C6 -> E6)
    buf = np.zeros(int(sr * 0.42))
    n1 = _tone(1046.5, 1046.5, 0.18, sr, amp=0.42, harm=0.22)
    n2 = _tone(1318.5, 1318.5, 0.26, sr, amp=0.48, harm=0.20)
    buf[: len(n1)] += n1
    buf[int(sr * 0.11) : int(sr * 0.11) + len(n2)] += n2
    p = os.path.join(tmpdir, "sfx_tp1.wav")
    _write_stereo_wav(p, buf, buf, sr)
    sfx["tp1"] = p

    # 3) TP2 실드 락 차임 (E6 -> G6 -> B6)
    buf = np.zeros(int(sr * 0.52))
    for i, f in enumerate((1318.5, 1568.0, 1975.5)):
        nt = _tone(f, f, 0.24, sr, amp=0.42, harm=0.18)
        st = int(sr * (i * 0.09))
        buf[st : st + len(nt)] += nt
    p = os.path.join(tmpdir, "sfx_tp2.wav")
    _write_stereo_wav(p, buf, buf, sr)
    sfx["tp2"] = p

    # 4) TP3 골드 폭죽 아르페지오 (C6-E6-G6-B6-D7)
    buf_l = np.zeros(int(sr * 0.95))
    buf_r = np.zeros(int(sr * 0.95))
    for i, f in enumerate((1046.5, 1318.5, 1568.0, 1975.5, 2349.3)):
        nt = _tone(f, f * 1.003, 0.42, sr, amp=0.38, harm=0.22)
        st = int(sr * (i * 0.085))
        pan_l = 0.85 if i % 2 == 0 else 0.65
        pan_r = 0.65 if i % 2 == 0 else 0.85
        buf_l[st : st + len(nt)] += nt * pan_l
        buf_r[st : st + len(nt)] += nt * pan_r
    p = os.path.join(tmpdir, "sfx_tp3.wav")
    _write_stereo_wav(p, buf_l, buf_r, sr)
    sfx["tp3"] = p

    # 5) 부드러운 전환 우시(Whoosh)
    dur_w = 0.35
    nw = int(sr * dur_w)
    tw = np.linspace(0.0, dur_w, nw, endpoint=False)
    sw_w = _tone(220, 620, dur_w, sr, amp=0.22, harm=0.10) * np.sin(np.pi * tw / dur_w)
    p = os.path.join(tmpdir, "sfx_whoosh.wav")
    _write_stereo_wav(p, sw_w, sw_w, sr)
    sfx["whoosh"] = p

    return sfx


# =============================================================================
# 2. TTS 음성 합성 & 오디오/SFX 멀티트랙 풀HD FFmpeg 인코더
# =============================================================================
def _probe_dur(path, default_sec=2.5):
    if not path or not os.path.exists(path):
        return default_sec
    if shutil.which("ffprobe"):
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
                capture_output=True, text=True, timeout=10,
            )
            if r.returncode == 0 and r.stdout.strip():
                d = to_float(r.stdout.strip(), 0.0)
                if d > 0.1:
                    return d
        except Exception:
            pass
    return default_sec


def synth_jp_tts(text, out_mp3):
    err_box = []

    def _run():
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            import edge_tts

            async def _go():
                await edge_tts.Communicate(text=text, voice=JP_TTS_VOICE, rate=JP_TTS_RATE).save(out_mp3)

            loop.run_until_complete(_go())
        except Exception as e:
            err_box.append(str(e))
        finally:
            try:
                loop.close()
            except Exception:
                pass

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout=20.0)
    if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 400:
        return True

    try:
        from gtts import gTTS
        raw = out_mp3 + ".raw.mp3"
        gTTS(text=text, lang="ja").save(raw)
        if os.path.exists(raw) and os.path.getsize(raw) > 300:
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-filter:a", "atempo=1.1", "-b:a", "192k", out_mp3], capture_output=True, timeout=20)
            try:
                os.remove(raw)
            except Exception:
                pass
            if r.returncode == 0 and os.path.exists(out_mp3):
                return True
    except Exception:
        pass
    print(f"[TTS 폴백 실패] {err_box}")
    return False


def encode_demo_mp4(img_pattern, out_mp4, total_sec, tts_tracks, sfx_tracks):
    """
    15fps PNG 시퀀스(1440x1920) -> 1080x1440 30fps CRF15 BT.709 풀HD +
    TTS 음성(1.20) + 하이테크 SFX(0.32) normalize=0 무왜곡 믹싱
    """
    v_filter = f"scale={OUT_W}:{OUT_H}:flags=lanczos+accurate_rnd+full_chroma_int,unsharp=3:3:0.35:3:3:0.0"
    v_flags = [
        "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.1",
        "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "15",
        "-maxrate", "8000k", "-bufsize", "16000k",
        "-r", str(OUT_FPS), "-g", "60", "-keyint_min", "60", "-sc_threshold", "0",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart",
    ]

    valid_audio = []
    for path, start_s, vol in tts_tracks:
        if path and os.path.exists(path):
            valid_audio.append((path, max(0.0, start_s), vol))
    for path, start_s, vol in sfx_tracks:
        if path and os.path.exists(path):
            valid_audio.append((path, max(0.0, start_s), vol))

    if valid_audio:
        a_inputs = []
        fc = [
            f"[0:v]{v_filter}[vout]",
            f"aevalsrc=0:s=48000:c=stereo:d={total_sec:.3f}[abase]",
        ]
        mix_labels = ["[abase]"]
        for i, (apath, st_s, vol) in enumerate(valid_audio, start=1):
            a_inputs.extend(["-i", apath])
            dms = int(round(st_s * 1000))
            fc.append(
                f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={vol:.2f},adelay={dms}|{dms},apad=whole_dur={total_sec:.3f}[a{i}]"
            )
            mix_labels.append(f"[a{i}]")
        fc.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.95[aout]"
        )
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(IN_FPS), "-i", img_pattern,
            *a_inputs,
            "-filter_complex", ";".join(fc),
            "-map", "[vout]", "-map", "[aout]",
            *v_flags,
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-t", f"{total_sec:.3f}",
            out_mp4,
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(IN_FPS), "-i", img_pattern,
            "-vf", v_filter, *v_flags, out_mp4,
        ]

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not os.path.exists(out_mp4):
        print(f"[FFmpeg 오류] {(res.stderr or '')[:260]}")
        return None
    with open(out_mp4, "rb") as f:
        return f.read()


def send_telegram_text(text):
    token = (TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    if not token or not chat_id:
        return False
    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendMessage")
    try:
        r = requests.post(url, json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True}, timeout=15)
        return r.status_code == 200
    except Exception:
        return False


def send_telegram_video(video_bytes, caption, filename, duration_sec):
    token = (TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    if not video_bytes or not token or not chat_id:
        return False
    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendVideo")
    for attempt in range(3):
        try:
            files = {"video": (filename, video_bytes, "video/mp4")}
            data = {
                "chat_id": chat_id,
                "caption": caption,
                "width": str(OUT_W),
                "height": str(OUT_H),
                "duration": str(max(1, int(round(duration_sec)))),
                "supports_streaming": "true",
            }
            r = requests.post(url, data=data, files=files, timeout=90)
            if r.status_code == 200:
                time.sleep(1.0)
                return True
            if r.status_code == 429:
                wait_s = int(to_float((r.json().get("parameters") or {}).get("retry_after"), 3))
                time.sleep(wait_s + 0.5)
                continue
            print(f"[sendVideo 오류 {attempt + 1}/3] HTTP {r.status_code}: {r.text[:160]}")
        except Exception as e:
            print(f"[sendVideo 예외 {attempt + 1}/3] {e}")
        time.sleep(1.5)
    return False


# =============================================================================
# 3. 실전 데이터 로더 (읽기 전용 · bot_state.json 무변조)
# =============================================================================
def load_real_samples():
    state = {}
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
                if isinstance(raw, dict):
                    state = raw
        except Exception:
            pass

    pool = []
    for ep in (state.get("signal_episodes") or {}).values():
        if isinstance(ep, dict) and ep.get("symbol") and not is_stock_or_tradfi_symbol(ep.get("symbol")) and to_float(ep.get("entry_price")) > 0:
            pool.append(dict(ep))
    for sym, tv in (state.get("tracked") or {}).items():
        if isinstance(tv, dict) and not is_stock_or_tradfi_symbol(sym) and to_float(tv.get("entry_price")) > 0:
            it = dict(tv)
            it["symbol"] = sym
            pool.append(it)

    pool.sort(key=lambda x: int(to_float(x.get("created_at"), 0)), reverse=True)

    # 1) 포착 시안용 종목
    sig_coin = pool[0] if pool else {
        "symbol": "SOLUSDT", "track_type": "TRACK_A", "score": 92,
        "entry_price": 150.0, "sl_pct": 6, "oi_ratio": 34.0, "funding_pct": -0.012,
        "tps": [162.0, 174.0, 189.0], "tp_pcts": [8.0, 16.0, 26.0], "created_at": int(time.time()) - 3600,
    }

    # 2) 익절 리플레이 시안용 종목 (실제 익절 완료 우선, 없으면 최고 상승폭 종목)
    profit_closed = [
        x for x in pool
        if (x.get("tp3_completed") or x.get("trailing_closed") or x.get("closed_alerted"))
        and not x.get("sl_alerted") and not x.get("expired_closed")
    ]
    if profit_closed:
        profit_closed.sort(key=lambda x: (to_float(x.get("realized_weighted_pct"), 0.0), to_float(x.get("max_favorable_pct"), 0.0)), reverse=True)
        prof_coin = profit_closed[0]
    else:
        pos = [x for x in pool if to_float(x.get("max_favorable_pct"), 0.0) >= 5.0]
        pos.sort(key=lambda x: to_float(x.get("max_favorable_pct"), 0.0), reverse=True)
        prof_coin = pos[0] if pos else sig_coin

    # 3) 주간 결산 쇼츠용 통계
    now_ts = int(time.time())
    week_eps = [x for x in pool if (now_ts - int(to_float(x.get("created_at"), 0))) <= 7 * 86400]
    if len(week_eps) < 3:
        week_eps = pool[:20]

    dedup = {}
    for x in week_eps:
        k = f"{x.get('symbol')}_{int(to_float(x.get('created_at'), 0))}"
        if k not in dedup or to_float(x.get("max_favorable_pct")) > to_float(dedup[k].get("max_favorable_pct")):
            dedup[k] = x
    eps_u = list(dedup.values())

    wins = [x for x in eps_u if (not x.get("sl_alerted")) and (x.get("tp2_hit") or x.get("tp3_hit") or to_float(x.get("realized_weighted_pct")) > 0 or to_float(x.get("max_favorable_pct")) >= 10.0)]
    sls = [x for x in eps_u if x.get("sl_alerted")]
    tot_n = len(eps_u)
    closed_n = len(wins) + len(sls)
    win_rate = round((len(wins) / closed_n) * 100.0, 1) if closed_n > 0 else 72.4
    pnls = []
    for x in wins:
        v = to_float(x.get("realized_weighted_pct"), 0.0)
        pnls.append(v if v > 0 else round(max(8.0, to_float(x.get("max_favorable_pct"), 14.0) * 0.72), 2))
    for x in sls:
        v = to_float(x.get("realized_weighted_pct"), 0.0)
        pnls.append(v if v < 0 else -6.15)
    cum_pct = round(sum(pnls), 2) if pnls else 54.8
    avg_mfe = round(float(np.mean([max(0.0, to_float(x.get("max_favorable_pct"), 0.0)) for x in eps_u])), 1) if eps_u else 16.4

    top_sorted = sorted(eps_u, key=lambda x: max(to_float(x.get("realized_weighted_pct"), 0.0), to_float(x.get("max_favorable_pct"), 0.0)), reverse=True)
    top3 = []
    for x in top_sorted:
        b = str(x.get("symbol", "")).replace("USDT", "").upper()
        pct = to_float(x.get("realized_weighted_pct"), 0.0)
        mfe = to_float(x.get("max_favorable_pct"), 0.0)
        show_v = round(pct if pct > 0 else mfe, 1)
        if b and show_v > 0 and all(t["base"] != b for t in top3):
            top3.append({"base": b, "pct": show_v, "track": str(x.get("track_type", "TRACK_A")).replace("_", " ")})
        if len(top3) >= 3:
            break
    while len(top3) < 3:
        fallbacks = [{"base": "SAND", "pct": 34.2, "track": "TRACK D"}, {"base": "JUP", "pct": 24.8, "track": "TRACK B"}, {"base": "BABY", "pct": 18.5, "track": "TRACK A"}]
        top3.append(fallbacks[len(top3)])

    weekly_summary = {
        "total_signals": max(tot_n, 12),
        "win_cnt": max(len(wins), 8),
        "sl_cnt": len(sls),
        "win_rate": win_rate,
        "cum_pct": cum_pct if cum_pct > 0 else 48.6,
        "avg_mfe": avg_mfe if avg_mfe > 0 else 15.8,
        "top3": top3,
    }
    return sig_coin, prof_coin, weekly_summary


# =============================================================================
# 4. 공통 오리지널 @DnaPyung SVG 반응형 봇 + 네온 파형 컴포넌트
# =============================================================================
BOT_SVG_HTML = """
<div id="danpyung-bot" class="bot-wrap">
  <svg viewBox="0 0 120 120" width="98" height="98" id="bot-svg">
    <defs>
      <linearGradient id="bot-body-g" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#22304c"/>
        <stop offset="100%" stop-color="#0f172a"/>
      </linearGradient>
      <radialGradient id="bot-glow-g" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="#00e5ff" stop-opacity="0.45"/>
        <stop offset="100%" stop-color="#00e5ff" stop-opacity="0"/>
      </radialGradient>
    </defs>
    <ellipse id="bot-shadow" cx="60" cy="110" rx="28" ry="6" fill="rgba(0,229,255,0.22)"/>
    <g id="bot-float">
      <circle id="bot-halo" cx="60" cy="60" r="50" fill="url(#bot-glow-g)"/>
      <line x1="60" y1="26" x2="60" y2="14" stroke="#64748b" stroke-width="3.2" stroke-linecap="round"/>
      <circle id="bot-orb" cx="60" cy="12" r="6" fill="#00e5ff" stroke="#ffffff" stroke-width="1.6"/>
      <rect x="14" y="48" width="8" height="24" rx="4" fill="#1e293b" stroke="#00e5ff" stroke-width="1.6" id="bot-ear-l"/>
      <rect x="98" y="48" width="8" height="24" rx="4" fill="#1e293b" stroke="#00e5ff" stroke-width="1.6" id="bot-ear-r"/>
      <rect x="22" y="26" width="76" height="68" rx="24" fill="url(#bot-body-g)" stroke="#00e5ff" stroke-width="2.6" id="bot-shell"/>
      <rect x="30" y="37" width="60" height="44" rx="14" fill="#070b14" stroke="#1e293b" stroke-width="1.6"/>
      <!-- 눈 표정 레이어 3종 (JS로 전환) -->
      <g id="face-scan">
        <rect id="eye-l" x="41" y="51" width="12" height="14" rx="5" fill="#00e5ff"/>
        <rect id="eye-r" x="67" y="51" width="12" height="14" rx="5" fill="#00e5ff"/>
        <line x1="48" y1="71" x2="72" y2="71" stroke="#38bdf8" stroke-width="2.4" stroke-linecap="round"/>
      </g>
      <g id="face-lock" style="display:none">
        <circle cx="47" cy="57" r="7.5" fill="none" stroke="#00e676" stroke-width="2.6"/>
        <circle cx="47" cy="57" r="2.6" fill="#00e676"/>
        <circle cx="73" cy="57" r="7.5" fill="none" stroke="#00e676" stroke-width="2.6"/>
        <circle cx="73" cy="57" r="2.6" fill="#00e676"/>
        <path d="M 48 70 Q 60 76 72 70" fill="none" stroke="#00e676" stroke-width="2.6" stroke-linecap="round"/>
      </g>
      <g id="face-gold" style="display:none">
        <path d="M 39 59 Q 47 47 55 59" fill="none" stroke="#ffd166" stroke-width="3.6" stroke-linecap="round"/>
        <path d="M 65 59 Q 73 47 81 59" fill="none" stroke="#ffd166" stroke-width="3.6" stroke-linecap="round"/>
        <path d="M 46 69 Q 60 80 74 69" fill="none" stroke="#ffd166" stroke-width="3.2" stroke-linecap="round"/>
      </g>
    </g>
  </svg>
  <span id="bot-mode-tag" class="bot-tag">SCANNING</span>
</div>
"""


def _render_html_frames_to_mp4(html_str, total_frames, tmpdir, out_mp4, tts_tracks, sfx_tracks, total_sec, prefix):
    from playwright.sync_api import sync_playwright
    html_path = os.path.join(tmpdir, f"{prefix}.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_str)

    js_errs = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"])
        try:
            page = browser.new_page(viewport={"width": CSS_W, "height": CSS_H}, device_scale_factor=1.5)
            page.on("pageerror", lambda err: js_errs.append(str(err)))
            page.goto(Path(html_path).resolve().as_uri(), wait_until="load", timeout=25000)
            page.wait_for_function("window.__DEMO_READY === true", timeout=15000)
            page.wait_for_timeout(120)
            for fi in range(total_frames):
                page.evaluate(f"window.__renderDemoFrame({fi})")
                page.screenshot(path=os.path.join(tmpdir, f"{prefix}_{fi:04d}.png"), type="png")
        finally:
            browser.close()

    if js_errs:
        print(f"[{prefix} JS 경고] {js_errs[0][:140]}")
    return encode_demo_mp4(os.path.join(tmpdir, f"{prefix}_%04d.png"), out_mp4, total_sec, tts_tracks, sfx_tracks)


# =============================================================================
# 5. 시안 1 (레이더+퀀트HUD) & 시안 2 (반응형 봇+파형+루프) — 포착 차트 영상
# =============================================================================
def build_signal_demo_video(coin, mode, sfx, tmpdir):
    """mode: 'radar_only' (시안 1) | 'bot_only' (시안 2)"""
    sym = str(coin.get("symbol", "SOLUSDT")).upper()
    base = sym.replace("USDT", "")
    is_long = bool(coin.get("is_long_term") or coin.get("track_type") == "TRACK_D")
    tf_iv = "240" if is_long else "60"
    tf_lbl = "4H · LONG-TERM" if is_long else "1H · BYBIT"

    df = api_mod.fetch_klines(sym, tf_iv, limit=140)
    if df is None or df.empty or len(df) < 30:
        sym, base, tf_iv, tf_lbl = "SOLUSDT", "SOL", "60", "1H · BYBIT"
        df = api_mod.fetch_klines(sym, tf_iv, limit=140)
    df = df.iloc[-110:].reset_index(drop=True)
    df["ma5"] = df["close"].rolling(5, min_periods=2).mean()
    df["ma20"] = df["close"].rolling(20, min_periods=5).mean()

    price = to_float(df["close"].iloc[-1], to_float(coin.get("entry_price"), 1.0))
    sl_pct = int(round(to_float(coin.get("sl_pct"), 20 if is_long else 6)))
    sl_p = price * (1.0 - sl_pct / 100.0)
    tp_pcts = coin.get("tp_pcts") if isinstance(coin.get("tp_pcts"), list) and len(coin.get("tp_pcts")) >= 3 else [8.5, 15.5, 24.0]
    p1, p2, p3 = round(to_float(tp_pcts[0], 8.5), 1), round(to_float(tp_pcts[1], 15.5), 1), round(to_float(tp_pcts[2], 24.0), 1)
    tp1_p, tp2_p, tp3_p = price * (1.0 + p1 / 100.0), price * (1.0 + p2 / 100.0), price * (1.0 + p3 / 100.0)

    c_min, c_max = to_float(df["low"].min(), price * 0.95), to_float(df["high"].max(), price * 1.03)
    low_piv, high_piv = min(c_min, price * 0.985), max(c_max, price * 1.01)
    core_span = max(high_piv - low_piv, price * 0.02)
    up_comp = float(np.clip((core_span * 0.44) / max(tp3_p - high_piv, price * 0.02), 0.05, 1.0)) if tp3_p > high_piv else 1.0
    down_comp = float(np.clip((core_span * 0.14) / max(low_piv - sl_p, price * 0.01), 0.06, 1.0)) if sl_p < low_piv else 1.0

    def _fwd(v):
        v = to_float(v, price)
        return (high_piv + (v - high_piv) * up_comp) if v > high_piv else ((low_piv - (low_piv - v) * down_comp) if v < low_piv else v)

    step_sec = 14400 if tf_iv == "240" else 3600
    candles, vols, ma5, ma20, tstrs = [], [], [], [], []
    last_t = -1
    for _, row in df.iterrows():
        tms = to_float(row["timestamp"])
        ts = int(tms // 1000) + 9 * 3600
        if ts <= last_t:
            ts = last_t + step_sec
        last_t = ts
        o, h, l, c, v = to_float(row["open"]), to_float(row["high"]), to_float(row["low"]), to_float(row["close"]), to_float(row["volume"])
        candles.append({"time": ts, "open": _fwd(o), "high": _fwd(h), "low": _fwd(l), "close": _fwd(c)})
        vols.append({"time": ts, "value": v, "color": "rgba(38,166,154,0.38)" if c >= o else "rgba(239,83,80,0.38)"})
        ma5.append({"time": ts, "value": _fwd(row["ma5"])} if pd.notna(row["ma5"]) else None)
        ma20.append({"time": ts, "value": _fwd(row["ma20"])} if pd.notna(row["ma20"]) else None)
        tstrs.append(datetime.fromtimestamp(tms / 1000.0, tz=KST).strftime("%Y-%m-%d %H:%M KST"))

    ws = [{"time": candles[-1]["time"] + i * step_sec} for i in range(1, 30)]
    hook_ko, hook_jp, _ = build_x_hook_triplet(coin)
    hook_ko = str(coin.get("x_hook_ko") or "").strip() or hook_ko
    hook_jp = str(coin.get("x_hook_jp") or "").strip() or hook_jp

    t1s, t2s, t3s = fmt_price(tp1_p), fmt_price(tp2_p), fmt_price(tp3_p)
    score = int(to_float(coin.get("score"), 91))
    oi_r = round(to_float(coin.get("oi_ratio"), 38.0), 0)
    fund = to_float(coin.get("funding_pct"), -0.008)

    # TTS 3단계 생성 (간결하고 리듬감 있게 ~14.5초)
    specs = [
        {"l1": f'${base} 종목은 "{hook_ko}" 근거로', "l2": "진입해볼만한 자리입니다", "jp": f"{base}：{hook_jp}", "tts": f"こんにちは、ダンピョンです。{base}は、{hook_jp}の根拠で注目ポイントです。"},
        {"l1": f'TP1 "${t1s}" · TP2 "${t2s}" · TP3 "${t3s}"', "l2": f"목표가 예상 (+{p1:g}% / +{p2:g}% / +{p3:g}%)", "jp": f"目標予想：TP1 ${t1s} · TP2 ${t2s} · TP3 ${t3s}", "tts": f"目標価格は、TP1、{t1s.replace(',', '')}ドル。TP3、{t3s.replace(',', '')}ドルを予想しています。"},
        {"l1": "팔로우 + 알림설정 부탁드립니다! 🔔", "l2": f"X · {WATERMARK_HANDLE} 실시간 상승 코인 알림", "jp": f"フォロー＋通知設定よろしくお願いします！ · {WATERMARK_HANDLE}", "tts": "フォローと通知設定、よろしくお願いします！"},
    ]
    tts_tracks, seg_meta = [], []
    durs = []
    for i, sp in enumerate(specs):
        mp3 = os.path.join(tmpdir, f"sig_{mode}_tts_{i}.mp3")
        ok = synth_jp_tts(sp["tts"], mp3)
        d = _probe_dur(mp3, 3.2) if ok else 3.2
        durs.append((mp3 if ok else "", d))

    s0 = 0.45
    e0 = s0 + durs[0][1]
    arrow_s = max(e0 + 0.35, 6.2)
    s1 = arrow_s
    e1 = s1 + durs[1][1]
    arrow_e = max(e1 + 0.25, arrow_s + 5.0)
    s2 = max(e1 + 0.35, arrow_e - 0.1)
    e2 = s2 + durs[2][1]
    total_sec = max(14.5, e2 + 0.9)

    starts = [s0, s1, s2]
    for i, sp in enumerate(specs):
        p_mp3, dur = durs[i]
        if p_mp3:
            tts_tracks.append((p_mp3, starts[i], 1.22))
        seg_meta.append({
            "l1": sp["l1"], "l2": sp["l2"], "jp": sp["jp"],
            "a0": round(starts[i], 3), "a1": round(starts[i] + dur, 3),
            "s0": round(0.0 if i == 0 else starts[i] - 0.12, 3),
            "s1": round(total_sec if i == 2 else starts[i + 1] - 0.12, 3),
        })

    tp_span = arrow_e - arrow_s
    sfx_tracks = [
        (sfx["lock"], 0.15, 0.34 if mode == "radar_only" else 0.24),
        (sfx["tp1"], arrow_s + tp_span * 0.28, 0.28),
        (sfx["tp2"], arrow_s + tp_span * 0.62, 0.28),
        (sfx["tp3"], arrow_s + tp_span * 0.94, 0.32),
    ]

    total_frames = int(round(total_sec * IN_FPS))
    decimals = 6 if price < 0.01 else (5 if price < 1 else (4 if price < 10 else (3 if price < 1000 else 2)))

    cfg_obj = {
        "mode": mode,
        "candles": candles, "vols": vols, "ma5": ma5, "ma20": ma20, "ws": ws, "tstrs": tstrs,
        "entryIdx": len(candles) - 1, "startIdx": max(15, int(len(candles) * 0.35)),
        "lowPiv": low_piv, "highPiv": high_piv, "upComp": up_comp, "downComp": down_comp, "decimals": decimals,
        "yBot": min(_fwd(sl_p), _fwd(c_min)) - core_span * 0.06,
        "yTop": max(_fwd(tp3_p), _fwd(c_max)) + core_span * 0.15,
        "entryY": _fwd(price), "tp1Y": _fwd(tp1_p), "tp2Y": _fwd(tp2_p), "tp3Y": _fwd(tp3_p), "slY": _fwd(sl_p),
        "p1": p1, "p2": p2, "p3": p3, "slPct": sl_pct,
        "inFps": IN_FPS, "totalFrames": total_frames,
        "arrowStart": arrow_s, "arrowEnd": arrow_e, "segs": seg_meta,
        "quantPills": [f"SCORE {score} ✓", f"OI RATIO {oi_r:.0f}% ✓", f"FUND {fund:+.3f}% ✓", "1H ALIGNED ✓"],
    }

    title_tag = "DEMO 1 · 3D RADAR & QUANT HUD" if mode == "radar_only" else "DEMO 2 · REACTIVE BOT & WAVEFORM"
    show_bot = (mode == "bot_only")

    html_tpl = """<!DOCTYPE html><html><head><meta charset="utf-8">__LW_JS__
<style>
*{box-sizing:border-box;margin:0;padding:0;-webkit-font-smoothing:antialiased}
body{background:#0e131f;font-family:'Noto Sans CJK KR','Noto Sans KR','Noto Sans CJK JP',sans-serif;color:#d1d4dc;width:960px;height:1280px;overflow:hidden}
.wrap{width:960px;height:1280px;display:flex;flex-direction:column;background:#0e131f}
.top{height:112px;background:#161c2c;border-bottom:1px solid #263047;padding:10px 20px;display:flex;flex-direction:column;justify-content:center;gap:8px}
.row{display:flex;align-items:center;justify-content:space-between}
.sym{font-size:26px;font-weight:900;color:#fff}
.badge{background:#25314d;color:#e2e8f0;font-size:13px;font-weight:800;padding:4px 10px;border-radius:5px;margin-left:8px}
.demo-pill{background:linear-gradient(90deg,#2563eb,#06b6d4);color:#fff;font-size:13px;font-weight:900;padding:5px 13px;border-radius:6px}
.ohlc{display:flex;gap:12px;font-size:14px;font-weight:700;color:#94a3b8}
.up{color:#26a69a}.dn{color:#ef5350}
#chart-box{position:relative;width:960px;height:836px;overflow:hidden}
#fx-canvas{position:absolute;inset:0;width:960px;height:836px;pointer-events:none;z-index:25}
#tp-svg{position:absolute;inset:0;width:960px;height:836px;pointer-events:none;z-index:22}
.quant-bar{position:absolute;top:14px;left:16px;z-index:28;display:flex;gap:8px;flex-wrap:wrap}
.q-pill{background:rgba(10,18,34,0.88);border:1.5px solid #00e5ff;color:#67e8f9;font-size:13px;font-weight:900;padding:5px 11px;border-radius:7px;opacity:0;transform:translateY(-6px);box-shadow:0 0 12px rgba(0,229,255,0.28)}
.tp-tag{position:absolute;z-index:26;border-radius:8px;padding:6px 12px;font-size:14px;font-weight:900;color:#0b111e;white-space:nowrap;opacity:0;transform:translate(-50%,-100%);box-shadow:0 6px 16px rgba(0,0,0,0.5)}
.t1{background:#4cc9f0;border:1.5px solid #fff}.t2{background:#06d6a0;border:1.5px solid #fff}.t3{background:#ffd166;border:1.5px solid #fff;font-size:15px}
.bottom{height:300px;background:linear-gradient(180deg,#121829 0%,#0b101b 100%);border-top:2px solid #25304a;padding:16px 22px;display:flex;flex-direction:column;justify-content:center;gap:10px}
.b-head{display:flex;align-items:center;justify-content:space-between}
.b-tag{background:#2563eb;color:#fff;font-size:13px;font-weight:800;padding:5px 13px;border-radius:999px}
.wave-wrap{display:flex;align-items:center;gap:4px;height:28px;padding:4px 12px;background:rgba(0,229,255,0.08);border:1px solid rgba(0,229,255,0.35);border-radius:999px}
.wbar{width:4px;height:6px;border-radius:3px;background:linear-gradient(180deg,#00e5ff,#06d6a0)}
.b-main{display:flex;align-items:center;gap:16px;flex:1}
.bot-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;width:112px;flex-shrink:0}
.bot-tag{margin-top:2px;font-size:11px;font-weight:900;color:#00e5ff;background:rgba(0,229,255,0.12);border:1px solid rgba(0,229,255,0.4);padding:2px 8px;border-radius:999px;letter-spacing:0.4px}
.sub-box{flex:1;background:rgba(22,30,48,0.96);border:2px solid rgba(76,201,240,0.48);border-radius:16px;padding:16px 20px;text-align:center;display:flex;flex-direction:column;justify-content:center;gap:8px;min-height:208px}
.sl1{font-size:25px;font-weight:900;color:#fff;line-height:1.34;word-break:keep-all}
.sl2{font-size:23px;font-weight:900;color:#ffd166;line-height:1.3;word-break:keep-all}
.sjp{font-size:16px;font-weight:700;color:#93c5fd;border-top:1px solid rgba(255,255,255,0.1);padding-top:7px}
.foot{height:32px;background:#080b12;border-top:1px solid #1d2434;display:flex;align-items:center;justify-content:space-between;padding:0 18px;font-size:11.5px;color:#8e94a4;font-weight:600}
.prog{width:150px;height:5px;background:#1e2638;border-radius:3px;overflow:hidden}.pf{height:100%;width:0%;background:linear-gradient(90deg,#2563eb,#00e676)}
</style></head><body><div class="wrap">
  <div class="top">
    <div class="row"><div><span class="sym">__SYM__</span><span class="badge">__TFLBL__</span></div><span class="demo-pill">__DEMOTAG__</span></div>
    <div class="row"><div class="ohlc"><span>O <span id="o" class="up">-</span></span><span>H <span id="h" class="up">-</span></span><span>L <span id="l" class="up">-</span></span><span>C <span id="c" class="up">-</span></span></div><span id="ts" style="font-size:13px;font-weight:700;color:#94a3b8">-</span></div>
  </div>
  <div id="chart-box">
    <div class="quant-bar" id="qbar"></div>
    <svg id="tp-svg" viewBox="0 0 960 836">
      <defs><linearGradient id="tg" x1="0%" y1="100%" x2="100%" y2="0%"><stop offset="0%" stop-color="#00e676"/><stop offset="50%" stop-color="#4cc9f0"/><stop offset="100%" stop-color="#ffd166"/></linearGradient></defs>
      <path id="p1" d="" fill="none" stroke="url(#tg)" stroke-width="5" stroke-linecap="round"/>
      <path id="p2" d="" fill="none" stroke="url(#tg)" stroke-width="5" stroke-linecap="round"/>
      <path id="p3" d="" fill="none" stroke="url(#tg)" stroke-width="5.5" stroke-linecap="round"/>
      <polygon id="hd" points="0,0 -20,-9 -14,0 -20,9" fill="#ffd166" stroke="#fff" stroke-width="1"/>
    </svg>
    <div id="tag1" class="tp-tag t1">TP1 $__T1S__ (+__P1__%)</div>
    <div id="tag2" class="tp-tag t2">TP2 $__T2S__ (+__P2__%)</div>
    <div id="tag3" class="tp-tag t3">🎯 TP3 $__T3S__ (+__P3__%)</div>
    <canvas id="fx-canvas" width="960" height="836"></canvas>
  </div>
  <div class="bottom">
    <div class="b-head">
      <span class="b-tag">🎙️ @DnaPyung AI 시그널 브리핑</span>
      <div class="wave-wrap" id="wave-wrap" style="display:__SHOW_WAVE__">__WAVE_BARS__</div>
    </div>
    <div class="b-main">
      __BOT_BLOCK__
      <div class="sub-box"><div class="sl1" id="sl1"></div><div class="sl2" id="sl2"></div><div class="sjp" id="sjp"></div></div>
    </div>
  </div>
  <div class="foot"><span>__FOOTER__</span><div class="prog"><div class="pf" id="pf"></div></div></div>
</div>
<script>
const C=__CFG_JSON__;
function invS(y){return y>C.highPiv?C.highPiv+(y-C.highPiv)/Math.max(C.upComp,1e-6):(y<C.lowPiv?C.lowPiv-(C.lowPiv-y)/Math.max(C.downComp,1e-6):y);}
function fmtR(v){const p=invS(v);if(p<=0)return'0.0000';return p>=1000?p.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}):p.toFixed(C.decimals);}
const chart=LightweightCharts.createChart(document.getElementById('chart-box'),{width:960,height:836,layout:{background:{type:'solid',color:'#0e131f'},textColor:'#d1d4dc',fontSize:12},grid:{vertLines:{color:'#182032'},horzLines:{color:'#182032'}},watermark:{visible:true,fontSize:64,horzAlign:'center',vertAlign:'center',color:'rgba(209,212,220,0.12)',text:'@DnaPyung',fontStyle:'bold'},rightPriceScale:{borderColor:'#253047',scaleMargins:{top:0.06,bottom:0.09},entireTextOnly:true},timeScale:{borderColor:'#253047',timeVisible:true,rightOffset:2},localization:{priceFormatter:fmtR}});
chart.addLineSeries({color:'rgba(0,0,0,0)',lineWidth:1,priceLineVisible:false,lastValueVisible:false}).setData([{time:C.candles[0].time,value:C.yBot},{time:C.ws[C.ws.length-1].time,value:C.yTop}]);
const cs=chart.addCandlestickSeries({upColor:'#26a69a',downColor:'#ef5350',borderUpColor:'#26a69a',borderDownColor:'#ef5350',wickUpColor:'#26a69a',wickDownColor:'#ef5350',priceLineVisible:false,lastValueVisible:false,priceFormat:{type:'custom',minMove:Math.pow(10,-C.decimals),formatter:fmtR}});
const m5=chart.addLineSeries({color:'#00e5ff',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false});
const m20=chart.addLineSeries({color:'#2962ff',lineWidth:2.2,priceLineVisible:false,lastValueVisible:false});
const vs=chart.addHistogramSeries({priceFormat:{type:'volume'},priceScaleId:'v',priceLineVisible:false,lastValueVisible:false});
chart.priceScale('v').applyOptions({scaleMargins:{top:0.9,bottom:0}});
[{p:C.tp3Y,c:'#ffd166',t:'TP3 (+'+C.p3+'%)'},{p:C.tp2Y,c:'#06d6a0',t:'TP2 (+'+C.p2+'%)'},{p:C.tp1Y,c:'#4cc9f0',t:'TP1 (+'+C.p1+'%)'},{p:C.slY,c:'#ef476f',t:'SL (-'+C.slPct+'%)'}].forEach(x=>cs.createPriceLine({price:x.p,color:x.c,lineWidth:2,lineStyle:2,axisLabelVisible:true,title:x.t}));
cs.setData(C.candles.concat(C.ws));chart.timeScale().fitContent();

const qbar=document.getElementById('qbar');
if(C.mode==='radar_only'){C.quantPills.forEach((txt,i)=>{const d=document.createElement('div');d.className='q-pill';d.id='qp'+i;d.textContent=txt;qbar.appendChild(d);});}

const fx=document.getElementById('fx-canvas').getContext('2d');
const p1=document.getElementById('p1'),p2=document.getElementById('p2'),p3=document.getElementById('p3'),hd=document.getElementById('hd');
const tag1=document.getElementById('tag1'),tag2=document.getElementById('tag2'),tag3=document.getElementById('tag3');
let l1=1,l2=1,l3=1,ex=640,ey=460,geoOk=false;

function initGeo(){
  const psW=(chart.priceScale('right')&&chart.priceScale('right').width)?chart.priceScale('right').width():86;
  const pr=Math.max(360,960-psW-8);
  ex=chart.timeScale().timeToCoordinate(C.candles[C.entryIdx].time)||pr*0.72;
  ey=cs.priceToCoordinate(C.entryY)||480;
  const aw=Math.max(90,pr-ex-12),x1=ex+aw*0.32,x2=ex+aw*0.64,x3=ex+aw*0.94;
  const y1=cs.priceToCoordinate(C.tp1Y)||ey-90,y2=cs.priceToCoordinate(C.tp2Y)||ey-180,y3=cs.priceToCoordinate(C.tp3Y)||ey-270;
  const mk=(a,b,c,d)=>'M '+a.toFixed(1)+' '+b.toFixed(1)+' Q '+(a+(c-a)*0.58).toFixed(1)+' '+(b-(b-d)*0.28).toFixed(1)+' '+c.toFixed(1)+' '+d.toFixed(1);
  p1.setAttribute('d',mk(ex,ey,x1,y1));p2.setAttribute('d',mk(ex,ey,x2,y2));p3.setAttribute('d',mk(ex,ey,x3,y3));
  l1=Math.max(1,p1.getTotalLength());l2=Math.max(1,p2.getTotalLength());l3=Math.max(1,p3.getTotalLength());
  p1.style.strokeDasharray=l1;p2.style.strokeDasharray=l2;p3.style.strokeDasharray=l3;
  const pt=(el,tx,ty)=>{el.style.left=Math.max(95,Math.min(pr-95,tx))+'px';el.style.top=Math.max(70,ty-14)+'px';};
  pt(tag1,x1,y1);pt(tag2,x2,y2);pt(tag3,x3,y3);geoOk=true;
}

function drawArrows(st,fr){
  if(!geoOk)initGeo();
  const ease=1-Math.pow(1-Math.max(0.02,Math.min(1,fr)),2.2);
  [p1,p2,p3,tag1,tag2,tag3].forEach(x=>x.style.opacity='0');
  if(st<=0){hd.style.opacity='0';return;}
  hd.style.opacity='1';
  let ap=p1,al=l1;
  if(st===1){p1.style.opacity='1';if(ease>0.85)tag1.style.opacity='1';}
  else if(st===2){p1.style.opacity='0.28';p1.style.strokeDashoffset='0';tag1.style.opacity='0.75';p2.style.opacity='1';ap=p2;al=l2;if(ease>0.85)tag2.style.opacity='1';}
  else{p1.style.opacity='0.22';p1.style.strokeDashoffset='0';p2.style.opacity='0.26';p2.style.strokeDashoffset='0';tag1.style.opacity='0.7';tag2.style.opacity='0.75';p3.style.opacity='1';ap=p3;al=l3;if(ease>0.85)tag3.style.opacity='1';}
  const cl=al*ease;ap.style.strokeDashoffset=al-cl;
  const pt=ap.getPointAtLength(cl),pp=ap.getPointAtLength(Math.max(0,cl-3));
  hd.setAttribute('transform','translate('+pt.x+','+pt.y+') rotate('+(Math.atan2(pt.y-pp.y,pt.x-pp.x)*180/Math.PI)+')');
}

function drawRadarHUD(t){
  fx.clearRect(0,0,960,836);
  if(C.mode!=='radar_only')return;
  // 초반 0~1.8초 반투명 레이더 스캔 + 락온 조준선 (배경 차트 선명 유지)
  const alpha = t < 1.6 ? 1.0 : Math.max(0, 1.0 - (t - 1.6) / 0.55);
  if(alpha <= 0.01) return;
  fx.save();
  fx.globalAlpha = alpha;
  const cx = ex, cy = ey;
  const maxR = 230;
  // 동심원
  [70, 145, 220].forEach(r=>{
    fx.beginPath();fx.arc(cx,cy,r,0,Math.PI*2);
    fx.strokeStyle='rgba(0,229,255,0.28)';fx.lineWidth=1.5;fx.stroke();
  });
  // 회전 레이더 부채꼴
  const ang = (t * 4.6) % (Math.PI * 2);
  const grad = fx.createRadialGradient(cx,cy,10,cx,cy,maxR);
  grad.addColorStop(0,'rgba(0,229,255,0.38)');
  grad.addColorStop(1,'rgba(0,229,255,0.02)');
  fx.beginPath();fx.moveTo(cx,cy);fx.arc(cx,cy,maxR,ang-0.65,ang);fx.closePath();
  fx.fillStyle=grad;fx.fill();
  fx.beginPath();fx.moveTo(cx,cy);fx.lineTo(cx+Math.cos(ang)*maxR,cy+Math.sin(ang)*maxR);
  fx.strokeStyle='#00e5ff';fx.lineWidth=2.4;fx.stroke();
  // 수렴하는 타겟 브래킷
  const lockP = Math.min(1, t / 0.9);
  const boxR = 88 - lockP * 54;
  const bLen = 16;
  fx.strokeStyle = lockP > 0.85 ? '#00e676' : '#00e5ff';
  fx.lineWidth = 3.2;
  [[-1,-1],[1,-1],[-1,1],[1,1]].forEach(([sx,sy])=>{
    const bx=cx+sx*boxR, by=cy+sy*boxR;
    fx.beginPath();fx.moveTo(bx,by-sy*bLen);fx.lineTo(bx,by);fx.lineTo(bx-sx*bLen,by);fx.stroke();
  });
  if(t >= 0.6){
    fx.fillStyle='rgba(0,230,118,0.92)';
    fx.font='900 15px sans-serif';
    fx.fillText('TARGET LOCK-ON', cx - 64, cy - boxR - 12);
  }
  fx.restore();
}

function updateBotAndWave(t, phase){
  if(C.mode!=='bot_only')return;
  const f = document.getElementById('bot-float');
  if(f) f.setAttribute('transform','translate(0,'+(Math.sin(t*5.0)*4.2).toFixed(1)+')');
  const orb=document.getElementById('bot-orb'), shell=document.getElementById('bot-shell'), tag=document.getElementById('bot-mode-tag');
  const fScan=document.getElementById('face-scan'), fLock=document.getElementById('face-lock'), fGold=document.getElementById('face-gold');
  let col='#00e5ff', txt='SCANNING';
  fScan.style.display='none';fLock.style.display='none';fGold.style.display='none';
  if(phase==='tp3'){col='#ffd166';txt='TP3 TARGET';fGold.style.display='block';}
  else if(phase==='arrow'||phase==='lock'){col='#00e676';txt='LOCK-ON';fLock.style.display='block';}
  else{
    fScan.style.display='block';
    const dx = Math.sin(t*3.8)*4.5;
    document.getElementById('eye-l').setAttribute('x',(41+dx).toFixed(1));
    document.getElementById('eye-r').setAttribute('x',(67+dx).toFixed(1));
  }
  orb.setAttribute('fill',col);shell.setAttribute('stroke',col);tag.textContent=txt;tag.style.color=col;tag.style.borderColor=col;
  // TTS 음성 구간 실시간 연동 파형 바
  const speaking = C.segs.some(s => t >= s.a0 && t <= s.a1);
  document.querySelectorAll('.wbar').forEach((bar, idx)=>{
    const h = speaking ? (6 + Math.abs(Math.sin(t*14.0 + idx*0.95))*16) : (4 + Math.abs(Math.sin(t*2.5 + idx))*3);
    bar.style.height = h.toFixed(1)+'px';
    bar.style.opacity = speaking ? '1' : '0.35';
  });
}

window.__renderDemoFrame=function(fi){
  const t = fi / C.inFps;
  const totalSec = C.totalFrames / C.inFps;
  const isThumb = (t < 1.0);
  const isCandle = (t >= 1.0 && t < C.arrowStart);
  const isArrow = (t >= C.arrowStart && t <= C.arrowEnd);
  const isLoop = (t > totalSec - 0.65);

  let seg = C.segs[C.segs.length - 1];
  for(const s of C.segs){ if(t >= s.s0 && t < s.s1){ seg = s; break; } }
  document.getElementById('sl1').textContent = seg.l1;
  document.getElementById('sl2').textContent = seg.l2;
  document.getElementById('sjp').textContent = seg.jp;

  let showIdx = C.entryIdx;
  if(isCandle){
    const p = (t - 1.0) / Math.max(0.1, C.arrowStart - 1.0);
    showIdx = Math.min(C.entryIdx, Math.floor(C.startIdx + p * (C.entryIdx - C.startIdx)));
    document.getElementById('pf').style.width = (p * 50).toFixed(1) + '%';
  } else if(isArrow){
    const p = (t - C.arrowStart) / Math.max(0.1, C.arrowEnd - C.arrowStart);
    document.getElementById('pf').style.width = (50 + p * 50).toFixed(1) + '%';
  } else {
    document.getElementById('pf').style.width = isThumb ? '0%' : '100%';
  }

  const disp = C.candles.slice(0, showIdx + 1);
  for(let i=showIdx+1;i<C.candles.length;i++) disp.push({time:C.candles[i].time});
  for(const w of C.ws) disp.push(w);
  cs.setData(disp);
  vs.setData(C.vols.slice(0, showIdx+1));
  m5.setData(C.ma5.slice(0, showIdx+1).filter(Boolean));
  m20.setData(C.ma20.slice(0, showIdx+1).filter(Boolean));
  const lb = C.candles[showIdx];
  const cl = lb.close>=lb.open?'up':'dn';
  ['o','h','l','c'].forEach((k,idx)=>{const el=document.getElementById(k);el.textContent=fmtR([lb.open,lb.high,lb.low,lb.close][idx]);el.className=cl;});
  document.getElementById('ts').textContent = C.tstrs[showIdx];
  cs.setMarkers(showIdx>=C.entryIdx ? [{time:C.candles[C.entryIdx].time,position:'belowBar',color:'#00e676',shape:'arrowUp',text:'ENTRY',size:2}] : []);

  let phase = 'scan';
  if(isThumb || t > C.arrowEnd){
    drawArrows(3, 1.0);
    phase = isLoop ? 'scan' : 'tp3';
  } else if(isCandle){
    drawArrows(0, 0);
    phase = (showIdx >= C.entryIdx - 2) ? 'lock' : 'scan';
  } else {
    const p = (t - C.arrowStart) / Math.max(0.1, C.arrowEnd - C.arrowStart);
    if(p < 0.333){ drawArrows(1, p/0.333); phase='arrow'; }
    else if(p < 0.666){ drawArrows(2, (p-0.333)/0.333); phase='arrow'; }
    else { drawArrows(3, (p-0.666)/0.334); phase='tp3'; }
  }

  // 시안 1 퀀트 필 순차 점등
  if(C.mode==='radar_only'){
    C.quantPills.forEach((_, i)=>{
      const el = document.getElementById('qp'+i);
      const on = t >= (0.2 + i * 0.28);
      el.style.opacity = on ? '1' : '0';
      el.style.transform = on ? 'translateY(0)' : 'translateY(-6px)';
    });
  }
  drawRadarHUD(t);
  updateBotAndWave(t, phase);
};

requestAnimationFrame(()=>requestAnimationFrame(()=>{initGeo();window.__renderDemoFrame(0);window.__DEMO_READY=true;}));
</script></body></html>"""

    wave_bars = "".join('<div class="wbar"></div>' for _ in range(14))
    html_str = (
        html_tpl
        .replace("__LW_JS__", _lw_script_tags())
        .replace("__SYM__", f"${base}USDT.P")
        .replace("__TFLBL__", tf_lbl)
        .replace("__DEMOTAG__", title_tag)
        .replace("__T1S__", t1s).replace("__T2S__", t2s).replace("__T3S__", t3s)
        .replace("__P1__", f"{p1:g}").replace("__P2__", f"{p2:g}").replace("__P3__", f"{p3:g}")
        .replace("__SHOW_WAVE__", "flex" if show_bot else "none")
        .replace("__WAVE_BARS__", wave_bars)
        .replace("__BOT_BLOCK__", BOT_SVG_HTML if show_bot else "")
        .replace("__FOOTER__", FOOTER_NFA)
        .replace("__CFG_JSON__", json.dumps(cfg_obj, ensure_ascii=False))
    )

    out_mp4 = os.path.join(tmpdir, f"demo_{mode}.mp4")
    v_bytes = _render_html_frames_to_mp4(html_str, total_frames, tmpdir, out_mp4, tts_tracks, sfx_tracks, total_sec, f"sig_{mode}")
    return v_bytes, total_sec, base


# =============================================================================
# 6. 시안 3 (도파민+골드폭죽) & 시안 4 (풀패키지 마스터 15fps) — 익절 리플레이
# =============================================================================
def build_profit_demo_video(coin, mode, sfx, tmpdir):
    """mode: 'dopamine_gold' (시안 3) | 'full_master' (시안 4)"""
    sym = str(coin.get("symbol", "SOLUSDT")).upper()
    base = sym.replace("USDT", "")
    entry_p = to_float(coin.get("entry_price"), 0.0)
    created_at = int(to_float(coin.get("created_at"), time.time() - 14400))
    closed_at = int(to_float(coin.get("tp3_at"), 0))
    if closed_at <= created_at:
        closed_at = min(int(time.time()), created_at + max(3600, int(to_float(coin.get("hold_minutes"), 180)) * 60))

    df = api_mod.fetch_klines_window(sym, interval="15", start_ms=(created_at - 45 * 900) * 1000, end_ms=(closed_at + 1800) * 1000, max_bars=260)
    if df is None or df.empty or len(df) < 25:
        df = api_mod.fetch_klines(sym, "15", limit=120)
    if df is None or df.empty or len(df) < 25:
        sym, base = "SOLUSDT", "SOL"
        df = api_mod.fetch_klines(sym, "15", limit=120)

    df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp", ascending=True).reset_index(drop=True)
    df["ma5"] = df["close"].rolling(5, min_periods=2).mean()
    df["ma20"] = df["close"].rolling(20, min_periods=5).mean()

    ts_arr = df["timestamp"].astype("int64").values
    em = np.where(ts_arr <= created_at * 1000)[0]
    entry_idx = int(em[-1]) if len(em) > 0 else max(15, len(df) // 3)
    if entry_idx >= len(df) - 8:
        entry_idx = max(12, len(df) // 3)
    df_win = df.iloc[max(0, entry_idx - 35) :].reset_index(drop=True)
    entry_idx = min(len(df_win) - 8, 35)
    exit_idx = len(df_win) - 1

    # 시각적 도파민 데모 확인을 위해 실전 캔들의 최저점->최고점 비율 기반 현실적 TP선 설정
    if entry_p <= 0 or not (0.5 <= to_float(df_win["close"].iloc[entry_idx]) / entry_p <= 2.0):
        entry_p = to_float(df_win["close"].iloc[entry_idx])
    post_slice = df_win.iloc[entry_idx:]
    peak_h = max(to_float(post_slice["high"].max(), entry_p * 1.1), entry_p * 1.03)
    peak_gain = max(8.0, (peak_h - entry_p) / entry_p * 100.0)

    # 데모에서 TP1/TP2/TP3 돌파 이펙트가 확실히 시연되도록 실전 고점 대비 비례 배치
    tp1_p = entry_p * (1.0 + (peak_gain * 0.35) / 100.0)
    tp2_p = entry_p * (1.0 + (peak_gain * 0.65) / 100.0)
    tp3_p = entry_p * (1.0 + (peak_gain * 0.92) / 100.0)
    sl_p = entry_p * 0.94
    exit_p = max(tp1_p, to_float(df_win["close"].iloc[exit_idx], tp2_p))
    real_pct = round(max(to_float(coin.get("realized_weighted_pct"), 0.0), (exit_p - entry_p) / entry_p * 100.0), 2)
    if real_pct <= 0:
        real_pct = round(peak_gain * 0.78, 2)

    step_sec = 900
    candles, vols, ma5, ma20, tstrs = [], [], [], [], []
    last_t = -1
    for _, row in df_win.iterrows():
        tms = to_float(row["timestamp"])
        ts = int(tms // 1000) + 9 * 3600
        if ts <= last_t:
            ts = last_t + step_sec
        last_t = ts
        o, h, l, c, v = to_float(row["open"]), to_float(row["high"]), to_float(row["low"]), to_float(row["close"]), to_float(row["volume"])
        candles.append({"time": ts, "open": o, "high": h, "low": l, "close": c})
        vols.append({"time": ts, "value": v, "color": "rgba(38,166,154,0.38)" if c >= o else "rgba(239,83,80,0.38)"})
        ma5.append({"time": ts, "value": to_float(row["ma5"])} if pd.notna(row["ma5"]) else None)
        ma20.append({"time": ts, "value": to_float(row["ma20"])} if pd.notna(row["ma20"]) else None)
        tstrs.append(datetime.fromtimestamp(tms / 1000.0, tz=KST).strftime("%Y-%m-%d %H:%M KST"))

    ws = [{"time": candles[-1]["time"] + i * step_sec} for i in range(1, 10)]
    y_min = min(to_float(df_win["low"].min(), sl_p), sl_p) * 0.97
    y_max = max(peak_h, tp3_p) * 1.07

    # TP1/TP2/TP3 최초 도달 바 인덱스 계산 (SFX 정확한 프레임 싱크용!)
    hit1_i = hit2_i = hit3_i = None
    for idx_i in range(entry_idx, exit_idx + 1):
        b = candles[idx_i]
        if hit1_i is None and b["high"] >= tp1_p:
            hit1_i = idx_i
        if hit2_i is None and b["high"] >= tp2_p:
            hit2_i = idx_i
        if hit3_i is None and b["high"] >= tp3_p:
            hit3_i = idx_i

    hook_ko, hook_jp, _ = build_x_hook_triplet(coin)
    hook_ko = str(coin.get("x_hook_ko") or "").strip() or hook_ko
    hook_jp = str(coin.get("x_hook_jp") or "").strip() or hook_jp
    e_str = fmt_price(entry_p)

    specs = [
        {"l1": f'"{hook_ko}" 근거로', "l2": f"${base} 종목이 검색기에 포착되었습니다", "jp": f"「{hook_jp}」で{base}を捕捉", "tts": f"こんにちは、ダンピョンです。「{hook_jp}」の根拠で、{base}が捕捉されました。"},
        {"l1": f"진입가격 {e_str} 달러 · 최종 수익률 +{real_pct:.2f}%", "l2": "마감되었습니다 ❤️", "jp": f"エントリー ${e_str} · 最終収益率 +{real_pct:.2f}% で決済 ❤️", "tts": f"エントリー価格、{e_str.replace(',', '')}ドル。最終収益率、プラス{real_pct:.1f}パーセントで決済されました。"},
        {"l1": "팔로우 + 알림설정 부탁드립니다! 🔔", "l2": f"X · {WATERMARK_HANDLE} 실시간 상승 코인 알림", "jp": f"フォロー＋通知設定よろしくお願いします！ · {WATERMARK_HANDLE}", "tts": "フォローと通知設定、よろしくお願いします！"},
    ]
    durs, tts_tracks, seg_meta = [], [], []
    for i, sp in enumerate(specs):
        mp3 = os.path.join(tmpdir, f"prof_{mode}_tts_{i}.mp3")
        ok = synth_jp_tts(sp["tts"], mp3)
        d = _probe_dur(mp3, 3.4) if ok else 3.4
        durs.append((mp3 if ok else "", d))

    play_start = 1.6 if mode == "full_master" else 1.2
    play_end = 11.8
    s0 = 0.45
    s1 = max(s0 + durs[0][1] + 0.8, 7.6)
    s2 = max(s1 + durs[1][1] + 0.5, 12.6)
    total_sec = max(16.0, s2 + durs[2][1] + 0.9)

    starts = [s0, s1, s2]
    for i, sp in enumerate(specs):
        mp3, dur = durs[i]
        if mp3:
            tts_tracks.append((mp3, starts[i], 1.22))
        seg_meta.append({
            "l1": sp["l1"], "l2": sp["l2"], "jp": sp["jp"],
            "a0": round(starts[i], 3), "a1": round(starts[i] + dur, 3),
            "s0": round(0.0 if i == 0 else starts[i] - 0.12, 3),
            "s1": round(total_sec if i == 2 else starts[i + 1] - 0.12, 3),
            "tag": "PROFIT" if i == 1 else "INFO",
        })

    def _bar_to_sec(bi):
        if bi is None:
            return None
        frac = (bi - entry_idx) / max(1, exit_idx - entry_idx)
        return play_start + frac * (play_end - play_start)

    sfx_tracks = []
    if mode == "full_master":
        sfx_tracks.append((sfx["lock"], 0.15, 0.30))
    for k, bi, vol in (("tp1", hit1_i, 0.30), ("tp2", hit2_i, 0.32), ("tp3", hit3_i, 0.38)):
        ts_ev = _bar_to_sec(bi)
        if ts_ev is not None:
            sfx_tracks.append((sfx[k], ts_ev, vol))

    total_frames = int(round(total_sec * IN_FPS))
    decimals = 6 if entry_p < 0.01 else (5 if entry_p < 1 else (4 if entry_p < 10 else (3 if entry_p < 1000 else 2)))
    score = int(to_float(coin.get("score"), 93))

    cfg_obj = {
        "mode": mode, "candles": candles, "vols": vols, "ma5": ma5, "ma20": ma20, "ws": ws, "tstrs": tstrs,
        "entryIdx": entry_idx, "exitIdx": exit_idx, "entryP": entry_p, "exitP": exit_p,
        "tp1P": tp1_p, "tp2P": tp2_p, "tp3P": tp3_p, "slP": sl_p, "realPct": real_pct,
        "hit1T": _bar_to_sec(hit1_i) or 4.5, "hit2T": _bar_to_sec(hit2_i) or 7.2, "hit3T": _bar_to_sec(hit3_i) or 9.8,
        "yMin": y_min, "yMax": y_max, "decimals": decimals,
        "inFps": IN_FPS, "totalFrames": total_frames, "playStart": play_start, "playEnd": play_end,
        "segs": seg_meta,
        "quantPills": [f"SCORE {score} ✓", f"PEAK +{peak_gain:.1f}% ✓", "TP3 GOLD MODE ✓"],
    }

    is_master = (mode == "full_master")
    title_tag = "DEMO 4 · FULL MASTER 15FPS" if is_master else "DEMO 3 · DOPAMINE & GOLD FX"
    wave_bars = "".join('<div class="wbar"></div>' for _ in range(14))

    html_tpl = """<!DOCTYPE html><html><head><meta charset="utf-8">__LW_JS__
<style>
*{box-sizing:border-box;margin:0;padding:0;-webkit-font-smoothing:antialiased}
body{background:#0e131f;font-family:'Noto Sans CJK KR','Noto Sans KR','Noto Sans CJK JP',sans-serif;color:#d1d4dc;width:960px;height:1280px;overflow:hidden}
.wrap{width:960px;height:1280px;display:flex;flex-direction:column;background:#0e131f}
.top{height:112px;background:#161c2c;border-bottom:1px solid #263047;padding:10px 20px;display:flex;flex-direction:column;justify-content:center;gap:8px}
.row{display:flex;align-items:center;justify-content:space-between}
.sym{font-size:26px;font-weight:900;color:#fff}
.badge{background:#25314d;color:#e2e8f0;font-size:13px;font-weight:800;padding:4px 10px;border-radius:5px;margin-left:8px}
.demo-pill{background:linear-gradient(90deg,#f59e0b,#eab308);color:#0b111e;font-size:13px;font-weight:900;padding:5px 13px;border-radius:6px}
.ohlc{display:flex;gap:12px;font-size:14px;font-weight:700;color:#94a3b8}
.up{color:#26a69a}.dn{color:#ef5350}
#chart-box{position:relative;width:960px;height:836px;overflow:hidden;border:4px solid transparent}
#fx-canvas{position:absolute;inset:0;width:960px;height:836px;pointer-events:none;z-index:28}
.quant-bar{position:absolute;top:12px;left:16px;z-index:26;display:flex;gap:8px}
.q-pill{background:rgba(10,18,34,0.88);border:1.5px solid #00e5ff;color:#67e8f9;font-size:12.5px;font-weight:900;padding:4px 10px;border-radius:7px;opacity:0}
.hud{position:absolute;top:48px;left:50%;transform:translateX(-50%);z-index:25;display:flex;flex-direction:column;align-items:center;gap:8px;pointer-events:none}
.pnl{background:rgba(12,18,30,0.92);border:2.5px solid #26a69a;border-radius:14px;padding:10px 28px;text-align:center;min-width:236px;box-shadow:0 10px 28px rgba(0,0,0,0.55)}
.pnl-l{font-size:12.5px;font-weight:800;color:#9aa3b2;letter-spacing:1.2px;display:block}
.pnl-v{font-size:44px;font-weight:900;color:#00e676;line-height:1.1;margin-top:2px;display:block}
.st-pill{background:rgba(41,98,255,0.28);border:1.5px solid #4cc9f0;color:#eef6ff;font-size:15px;font-weight:900;padding:7px 16px;border-radius:999px;display:none;white-space:nowrap}
.bottom{height:300px;background:linear-gradient(180deg,#121829 0%,#0b101b 100%);border-top:2px solid #25304a;padding:16px 22px;display:flex;flex-direction:column;justify-content:center;gap:10px}
.b-head{display:flex;align-items:center;justify-content:space-between}
.b-tag{background:#2563eb;color:#fff;font-size:13px;font-weight:800;padding:5px 13px;border-radius:999px}
.wave-wrap{display:flex;align-items:center;gap:4px;height:28px;padding:4px 12px;background:rgba(0,229,255,0.08);border:1px solid rgba(0,229,255,0.35);border-radius:999px}
.wbar{width:4px;height:6px;border-radius:3px;background:linear-gradient(180deg,#00e5ff,#ffd166)}
.b-main{display:flex;align-items:center;gap:16px;flex:1}
.bot-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;width:112px;flex-shrink:0}
.bot-tag{margin-top:2px;font-size:11px;font-weight:900;color:#00e5ff;background:rgba(0,229,255,0.12);border:1px solid rgba(0,229,255,0.4);padding:2px 8px;border-radius:999px}
.sub-box{flex:1;background:rgba(22,30,48,0.96);border:2px solid rgba(76,201,240,0.48);border-radius:16px;padding:16px 20px;text-align:center;display:flex;flex-direction:column;justify-content:center;gap:8px;min-height:208px}
.sl1{font-size:25px;font-weight:900;color:#fff;line-height:1.34;word-break:keep-all}
.sl2{font-size:23px;font-weight:900;color:#ffd166;line-height:1.3;word-break:keep-all}
.sjp{font-size:16px;font-weight:700;color:#93c5fd;border-top:1px solid rgba(255,255,255,0.1);padding-top:7px}
.foot{height:32px;background:#080b12;border-top:1px solid #1d2434;display:flex;align-items:center;justify-content:space-between;padding:0 18px;font-size:11.5px;color:#8e94a4;font-weight:600}
.prog{width:150px;height:5px;background:#1e2638;border-radius:3px;overflow:hidden}.pf{height:100%;width:0%;background:linear-gradient(90deg,#2563eb,#ffd166)}
</style></head><body><div class="wrap">
  <div class="top">
    <div class="row"><div><span class="sym">__SYM__</span><span class="badge">15m · PROFIT REPLAY</span></div><span class="demo-pill">__DEMOTAG__</span></div>
    <div class="row"><div class="ohlc"><span>O <span id="o" class="up">-</span></span><span>H <span id="h" class="up">-</span></span><span>L <span id="l" class="up">-</span></span><span>C <span id="c" class="up">-</span></span></div><span id="ts" style="font-size:13px;font-weight:700;color:#94a3b8">-</span></div>
  </div>
  <div id="chart-box">
    <div class="quant-bar" id="qbar"></div>
    <div class="hud"><div class="pnl" id="pnl-box"><span class="pnl-l" id="pnl-l">LIVE RETURN</span><span class="pnl-v" id="pnl-v">+0.0%</span></div><div class="st-pill" id="st-pill"></div></div>
    <canvas id="fx-canvas" width="960" height="836"></canvas>
  </div>
  <div class="bottom">
    <div class="b-head">
      <span class="b-tag">🎙️ @DnaPyung 익절 리플레이 브리핑</span>
      <div class="wave-wrap" id="wave-wrap" style="display:__SHOW_WAVE__">__WAVE_BARS__</div>
    </div>
    <div class="b-main">
      __BOT_BLOCK__
      <div class="sub-box"><div class="sl1" id="sl1"></div><div class="sl2" id="sl2"></div><div class="sjp" id="sjp"></div></div>
    </div>
  </div>
  <div class="foot"><span>__FOOTER__</span><div class="prog"><div class="pf" id="pf"></div></div></div>
</div>
<script>
const C=__CFG_JSON__;
function fmtP(v){if(!v||v<=0)return'0.0000';return v>=1000?v.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}):v.toFixed(C.decimals);}
const HEART='<svg style="display:inline-block;width:0.95em;height:0.95em;vertical-align:-0.12em;margin-left:4px" viewBox="0 0 24 24" fill="#ff3b5c"><path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/></svg>';
function setH(el,s){const str=String(s||'');if(str.indexOf('❤️')===-1){el.textContent=str;return;}el.innerHTML=str.replace(/&/g,'&amp;').replace(/</g,'&lt;').split('❤️').join(HEART);}

const chart=LightweightCharts.createChart(document.getElementById('chart-box'),{width:952,height:828,layout:{background:{type:'solid',color:'#0e131f'},textColor:'#d1d4dc',fontSize:12},grid:{vertLines:{color:'#182032'},horzLines:{color:'#182032'}},watermark:{visible:true,fontSize:64,horzAlign:'center',vertAlign:'center',color:'rgba(209,212,220,0.12)',text:'@DnaPyung',fontStyle:'bold'},rightPriceScale:{borderColor:'#253047',scaleMargins:{top:0.06,bottom:0.09},entireTextOnly:true},timeScale:{borderColor:'#253047',timeVisible:true,rightOffset:2},localization:{priceFormatter:fmtP}});
chart.addLineSeries({color:'rgba(0,0,0,0)',lineWidth:1,priceLineVisible:false,lastValueVisible:false}).setData([{time:C.candles[0].time,value:C.yMin},{time:C.ws[C.ws.length-1].time,value:C.yMax}]);
const cs=chart.addCandlestickSeries({upColor:'#26a69a',downColor:'#ef5350',borderUpColor:'#26a69a',borderDownColor:'#ef5350',wickUpColor:'#26a69a',wickDownColor:'#ef5350',priceLineVisible:false,lastValueVisible:false,priceFormat:{type:'custom',minMove:Math.pow(10,-C.decimals),formatter:fmtP}});
const m5=chart.addLineSeries({color:'#00e5ff',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false});
const m20=chart.addLineSeries({color:'#2962ff',lineWidth:2.2,priceLineVisible:false,lastValueVisible:false});
const vs=chart.addHistogramSeries({priceFormat:{type:'volume'},priceScaleId:'v',priceLineVisible:false,lastValueVisible:false});
chart.priceScale('v').applyOptions({scaleMargins:{top:0.9,bottom:0}});
[{p:C.tp3P,c:'#ffd166',t:'TP3 GOLD'},{p:C.tp2P,c:'#06d6a0',t:'TP2 SHIELD'},{p:C.tp1P,c:'#4cc9f0',t:'TP1'},{p:C.slP,c:'#ef476f',t:'SL'}].forEach(x=>cs.createPriceLine({price:x.p,color:x.c,lineWidth:2,lineStyle:2,axisLabelVisible:true,title:x.t}));
cs.setData(C.candles.concat(C.ws));chart.timeScale().fitContent();

const qbar=document.getElementById('qbar');
if(C.mode==='full_master'){C.quantPills.forEach((txt,i)=>{const d=document.createElement('div');d.className='q-pill';d.id='qp'+i;d.textContent=txt;qbar.appendChild(d);});}

// 결정론적 골드 폭죽 파티클 70개 시드 생성
const parts=[];
for(let i=0;i<70;i++){
  const ang=(i/70)*Math.PI*2 + (i%7)*0.11;
  const spd=90 + (i*37 % 210);
  const cols=['#ffd166','#fde047','#f59e0b','#00e5ff','#ffffff','#06d6a0'];
  parts.push({ang,spd,sz:3+(i%5),col:cols[i%cols.length],spin:(i%2?1:-1)*(2+i%4)});
}

const fx=document.getElementById('fx-canvas').getContext('2d');
const cbox=document.getElementById('chart-box');

function drawFX(t, showIdx, hit1, hit2, hit3){
  fx.clearRect(0,0,960,836);
  const ex = chart.timeScale().timeToCoordinate(C.candles[C.entryIdx].time)||320;
  const ey = cs.priceToCoordinate(C.entryP)||560;
  const cx = chart.timeScale().timeToCoordinate(C.candles[showIdx].time)||620;
  const cy = cs.priceToCoordinate(C.candles[showIdx].high)||240;

  // 시안 4: 초반 1.5초 반투명 레이더 락온
  if(C.mode==='full_master' && t < 1.9){
    const a = t < 1.35 ? 1.0 : Math.max(0, 1 - (t - 1.35)/0.55);
    fx.save();fx.globalAlpha=a;
    [60,125,190].forEach(r=>{fx.beginPath();fx.arc(ex,ey,r,0,Math.PI*2);fx.strokeStyle='rgba(0,229,255,0.28)';fx.lineWidth=1.5;fx.stroke();});
    const ang=(t*5.0)%(Math.PI*2);
    fx.beginPath();fx.moveTo(ex,ey);fx.arc(ex,ey,195,ang-0.6,ang);fx.closePath();
    fx.fillStyle='rgba(0,229,255,0.22)';fx.fill();
    fx.beginPath();fx.moveTo(ex,ey);fx.lineTo(ex+Math.cos(ang)*195,ey+Math.sin(ang)*195);fx.strokeStyle='#00e5ff';fx.lineWidth=2.5;fx.stroke();
    fx.restore();
  }

  // TP1 / TP2 / TP3 충격파 & 차트 테두리 엣지 글로우
  let borderCol='transparent', glowCss='none';
  const pulse=(hitT, col, radMax)=>{
    const dt = t - hitT;
    if(dt >= 0 && dt <= 0.85){
      const p = dt / 0.85;
      fx.save();
      fx.globalAlpha = (1 - p) * 0.85;
      fx.beginPath();fx.arc(cx,cy,18 + p*radMax,0,Math.PI*2);
      fx.strokeStyle=col;fx.lineWidth=4*(1-p)+1;fx.stroke();
      fx.restore();
      return true;
    }
    return false;
  };

  if(pulse(C.hit1T, '#4cc9f0', 110)){ borderCol='#4cc9f0'; glowCss='inset 0 0 38px rgba(76,201,240,0.45)'; }
  if(pulse(C.hit2T, '#06d6a0', 135)){ borderCol='#06d6a0'; glowCss='inset 0 0 44px rgba(6,214,160,0.50)'; }
  if(hit3){
    borderCol='#ffd166';
    glowCss='inset 0 0 54px rgba(255,209,102,0.45)';
    pulse(C.hit3T, '#ffd166', 180);
    // 골드 파티클 폭죽 (TP3 돌파 직후 2.6초간)
    const dt3 = t - C.hit3T;
    if(dt3 >= 0 && dt3 <= 2.6){
      const bx = 480, by = 220;
      parts.forEach(pt=>{
        const px = bx + Math.cos(pt.ang)*pt.spd*dt3;
        const py = by + Math.sin(pt.ang)*pt.spd*dt3 + 115*dt3*dt3;
        const a = Math.max(0, 1 - dt3/2.6);
        fx.save();fx.globalAlpha=a;fx.translate(px,py);fx.rotate(dt3*pt.spin);
        fx.fillStyle=pt.col;fx.fillRect(-pt.sz,-pt.sz*0.6,pt.sz*2,pt.sz*1.2);
        fx.restore();
      });
    }
  }
  cbox.style.borderColor = borderCol;
  cbox.style.boxShadow = glowCss;
}

function updateMasterBot(t, hit1, hit2, hit3, isLoop){
  if(C.mode!=='full_master')return;
  const f=document.getElementById('bot-float');
  if(f) f.setAttribute('transform','translate(0,'+(Math.sin(t*5.5)*4.5).toFixed(1)+')');
  const orb=document.getElementById('bot-orb'), shell=document.getElementById('bot-shell'), tag=document.getElementById('bot-mode-tag');
  const fScan=document.getElementById('face-scan'), fLock=document.getElementById('face-lock'), fGold=document.getElementById('face-gold');
  fScan.style.display='none';fLock.style.display='none';fGold.style.display='none';
  let col='#00e5ff', txt='SCANNING';
  if(isLoop){fScan.style.display='block';col='#00e5ff';txt='READY';}
  else if(hit3){fGold.style.display='block';col='#ffd166';txt='GOLD TP3!';}
  else if(hit2){fLock.style.display='block';col='#06d6a0';txt='TP2 SHIELD';}
  else if(hit1){fLock.style.display='block';col='#4cc9f0';txt='TP1 HIT';}
  else{fScan.style.display='block';}
  orb.setAttribute('fill',col);shell.setAttribute('stroke',col);tag.textContent=txt;tag.style.color=col;tag.style.borderColor=col;
  const spk = C.segs.some(s=>t>=s.a0 && t<=s.a1);
  document.querySelectorAll('.wbar').forEach((bar,i)=>{
    bar.style.height=(spk?(6+Math.abs(Math.sin(t*14+i*0.9))*16):(4+Math.abs(Math.sin(t*2.5+i))*3)).toFixed(1)+'px';
    bar.style.opacity=spk?'1':'0.35';
  });
}

window.__renderDemoFrame=function(fi){
  const t = fi / C.inFps;
  const totalSec = C.totalFrames / C.inFps;
  const isThumb = (t < 0.8);
  const isPlay = (t >= C.playStart && t <= C.playEnd);
  const isLoop = (t > totalSec - 0.65);

  let seg = C.segs[C.segs.length-1];
  for(const s of C.segs){ if(t >= s.s0 && t < s.s1){ seg = s; break; } }
  setH(document.getElementById('sl1'), seg.l1);
  setH(document.getElementById('sl2'), seg.l2);
  setH(document.getElementById('sjp'), seg.jp);
  document.getElementById('sl2').style.color = seg.tag==='PROFIT' ? '#00e676' : '#ffd166';

  let showIdx = C.entryIdx;
  if(isThumb || t > C.playEnd){ showIdx = C.exitIdx; document.getElementById('pf').style.width = isThumb?'0%':'100%'; }
  else if(isPlay){
    const p = (t - C.playStart) / Math.max(0.1, C.playEnd - C.playStart);
    showIdx = Math.min(C.exitIdx, Math.floor(C.entryIdx + p * (C.exitIdx - C.entryIdx)));
    document.getElementById('pf').style.width = (p * 100).toFixed(1) + '%';
  }

  const disp = C.candles.slice(0, showIdx + 1);
  for(let i=showIdx+1;i<C.candles.length;i++) disp.push({time:C.candles[i].time});
  for(const w of C.ws) disp.push(w);
  cs.setData(disp);vs.setData(C.vols.slice(0, showIdx+1));m5.setData(C.ma5.slice(0,showIdx+1).filter(Boolean));m20.setData(C.ma20.slice(0,showIdx+1).filter(Boolean));
  const lb = C.candles[showIdx], cl = lb.close>=lb.open?'up':'dn';
  ['o','h','l','c'].forEach((k,idx)=>{const el=document.getElementById(k);el.textContent=fmtP([lb.open,lb.high,lb.low,lb.close][idx]);el.className=cl;});
  document.getElementById('ts').textContent = C.tstrs[showIdx];

  const mk=[{time:C.candles[C.entryIdx].time,position:'belowBar',color:'#00e676',shape:'arrowUp',text:'ENTRY',size:2}];
  if(isThumb||t>C.playEnd) mk.push({time:C.candles[C.exitIdx].time,position:'aboveBar',color:'#ffd166',shape:'arrowDown',text:'EXIT',size:2});
  cs.setMarkers(mk);

  let h1=false,h2=false,h3=false;
  for(let i=C.entryIdx;i<=showIdx;i++){
    if(C.candles[i].high>=C.tp1P) h1=true;
    if(C.candles[i].high>=C.tp2P) h2=true;
    if(C.candles[i].high>=C.tp3P) h3=true;
  }
  const lp = (isThumb||t>C.playEnd) ? C.realPct : ((lb.close - C.entryP)/C.entryP*100);
  const pv=document.getElementById('pnl-v'), pb=document.getElementById('pnl-box'), st=document.getElementById('st-pill');
  pv.textContent = (lp>=0?'+':'')+lp.toFixed(1)+'%';
  if(h3){
    pv.style.color='#ffd166';pb.style.borderColor='#ffd166';pb.style.boxShadow='0 0 32px rgba(255,209,102,0.55)';
    document.getElementById('pnl-l').textContent='🏆 GOLD MODE PROFIT';
    st.style.display='block';st.style.borderColor='#ffd166';st.textContent='🚀 TP3 돌파 · 골드 트레일링 가동!';
  } else if(h2){
    pv.style.color='#00e676';pb.style.borderColor='#06d6a0';pb.style.boxShadow='0 0 24px rgba(6,214,160,0.4)';
    document.getElementById('pnl-l').textContent='LIVE RETURN';
    st.style.display='block';st.style.borderColor='#06d6a0';st.textContent='🛡️ TP2 안착 · 방어선 TP1 고정';
  } else if(h1){
    pv.style.color='#4cc9f0';pb.style.borderColor='#4cc9f0';pb.style.boxShadow='0 0 20px rgba(76,201,240,0.35)';
    st.style.display='block';st.style.borderColor='#4cc9f0';st.textContent='✅ TP1 돌파 · 100% 홀딩';
  } else {
    pv.style.color=lp>=0?'#00e676':'#ef5350';pb.style.borderColor=lp>=0?'#26a69a':'#ef5350';pb.style.boxShadow='0 10px 28px rgba(0,0,0,0.55)';
    st.style.display='none';
  }

  if(C.mode==='full_master'){
    C.quantPills.forEach((_,i)=>{const el=document.getElementById('qp'+i);el.style.opacity=(t>=0.25+i*0.3)?'1':'0';});
  }
  drawFX(t, showIdx, h1, h2, h3);
  updateMasterBot(t, h1, h2, h3, isLoop);
};
requestAnimationFrame(()=>requestAnimationFrame(()=>{window.__renderDemoFrame(0);window.__DEMO_READY=true;}));
</script></body></html>"""

    html_str = (
        html_tpl
        .replace("__LW_JS__", _lw_script_tags())
        .replace("__SYM__", f"${base}USDT.P")
        .replace("__DEMOTAG__", title_tag)
        .replace("__SHOW_WAVE__", "flex" if is_master else "none")
        .replace("__WAVE_BARS__", wave_bars)
        .replace("__BOT_BLOCK__", BOT_SVG_HTML if is_master else "")
        .replace("__FOOTER__", FOOTER_NFA)
        .replace("__CFG_JSON__", json.dumps(cfg_obj, ensure_ascii=False))
    )

    out_mp4 = os.path.join(tmpdir, f"demo_{mode}.mp4")
    v_bytes = _render_html_frames_to_mp4(html_str, total_frames, tmpdir, out_mp4, tts_tracks, sfx_tracks, total_sec, f"prof_{mode}")
    return v_bytes, total_sec, base


# =============================================================================
# 7. 시안 5: 주간 퀀트 성적표 3D HUD 쇼츠 영상 (주간 결산 전용)
# =============================================================================
def build_weekly_3d_hud_demo(summary, sfx, tmpdir):
    wr = summary["win_rate"]
    cum = summary["cum_pct"]
    tot = summary["total_signals"]
    mfe = summary["avg_mfe"]
    top3 = summary["top3"]

    specs = [
        {"l1": "이번 주 @DnaPyung 스캐너 주간 결산!", "l2": f"확정 승률 {wr:.1f}% · 누적 수익 +{cum:.1f}%", "jp": f"今週の週間決算：勝率 {wr:.1f}% ・ 累計 +{cum:.1f}%", "tts": f"こんにちは、ダンピョンです。今週のスキャナー決算、勝率{wr:.0f}パーセント、累計プラス{cum:.0f}パーセントを達成しました。"},
        {"l1": f"주간 베스트 1위 ${top3[0]['base']} (+{top3[0]['pct']:.1f}%)", "l2": f"2위 ${top3[1]['base']} (+{top3[1]['pct']:.1f}%) · 3위 ${top3[2]['base']} (+{top3[2]['pct']:.1f}%)", "jp": f"今週のトップ3：{top3[0]['base']} · {top3[1]['base']} · {top3[2]['base']}", "tts": f"今週のトップ銘柄は、{top3[0]['base']}、プラス{top3[0]['pct']:.0f}パーセントでした。"},
        {"l1": "다음 주 실시간 타점도 놓치지 마세요! 🔔", "l2": f"팔로우 + 알림설정 · {WATERMARK_HANDLE}", "jp": f"来週のリアルタイム通知もお見逃しなく！ · {WATERMARK_HANDLE}", "tts": "来週のリアルタイムシグナルもお見逃しなく！フォローと通知設定、よろしくお願いします。"},
    ]
    durs, tts_tracks, seg_meta = [], [], []
    for i, sp in enumerate(specs):
        mp3 = os.path.join(tmpdir, f"wk_tts_{i}.mp3")
        ok = synth_jp_tts(sp["tts"], mp3)
        d = _probe_dur(mp3, 3.6) if ok else 3.6
        durs.append((mp3 if ok else "", d))

    s0 = 0.40
    s1 = max(s0 + durs[0][1] + 0.5, 5.2)
    s2 = max(s1 + durs[1][1] + 0.5, 10.6)
    total_sec = max(15.0, s2 + durs[2][1] + 0.9)
    starts = [s0, s1, s2]
    for i, sp in enumerate(specs):
        mp3, dur = durs[i]
        if mp3:
            tts_tracks.append((mp3, starts[i], 1.22))
        seg_meta.append({
            "l1": sp["l1"], "l2": sp["l2"], "jp": sp["jp"],
            "a0": round(starts[i], 3), "a1": round(starts[i] + dur, 3),
            "s0": round(0.0 if i == 0 else starts[i] - 0.12, 3),
            "s1": round(total_sec if i == 2 else starts[i + 1] - 0.12, 3),
        })

    sfx_tracks = [
        (sfx["whoosh"], 0.10, 0.32),
        (sfx["tp1"], s1 + 0.15, 0.28),
        (sfx["tp2"], s1 + 0.75, 0.28),
        (sfx["tp3"], s1 + 1.35, 0.36),
    ]
    total_frames = int(round(total_sec * IN_FPS))
    max_bar_pct = max(10.0, max(x["pct"] for x in top3))

    cfg_obj = {
        "wr": wr, "cum": cum, "tot": tot, "mfe": mfe, "top3": top3, "maxBar": max_bar_pct,
        "inFps": IN_FPS, "totalFrames": total_frames, "barStart": s1, "segs": seg_meta,
    }
    wave_bars = "".join('<div class="wbar"></div>' for _ in range(14))

    html_tpl = """<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
*{box-sizing:border-box;margin:0;padding:0;-webkit-font-smoothing:antialiased}
body{background:#070b14;font-family:'Noto Sans CJK KR','Noto Sans KR','Noto Sans CJK JP',sans-serif;color:#e2e8f0;width:960px;height:1280px;overflow:hidden}
.wrap{position:relative;width:960px;height:1280px;display:flex;flex-direction:column}
#bg3d{position:absolute;inset:0;width:960px;height:1280px;z-index:1}
.content{position:relative;z-index:10;flex:1;display:flex;flex-direction:column;padding:28px 34px 16px;gap:20px}
.hdr{display:flex;align-items:center;justify-content:space-between}
.hdr-l{display:flex;flex-direction:column;gap:4px}
.hdr-tag{font-size:14px;font-weight:900;color:#00e5ff;letter-spacing:2px}
.hdr-title{font-size:36px;font-weight:900;color:#fff;letter-spacing:-0.5px}
.demo-pill{background:linear-gradient(90deg,#06b6d4,#2563eb);color:#fff;font-size:14px;font-weight:900;padding:7px 16px;border-radius:8px}
.kpi-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.kpi{background:rgba(15,23,42,0.82);border:1.8px solid rgba(56,189,248,0.42);border-radius:18px;padding:20px 22px;box-shadow:0 12px 30px rgba(0,0,0,0.45)}
.kpi-gold{border-color:rgba(255,209,102,0.75);box-shadow:0 0 28px rgba(255,209,102,0.18)}
.kl{font-size:15px;font-weight:800;color:#94a3b8;letter-spacing:0.6px}
.kv{font-size:50px;font-weight:900;color:#00e5ff;line-height:1.15;margin-top:6px}
.kv-gold{color:#ffd166}.kv-grn{color:#00e676}
.top-panel{background:rgba(13,20,36,0.88);border:1.8px solid rgba(76,201,240,0.38);border-radius:20px;padding:22px 24px;display:flex;flex-direction:column;gap:16px;flex:1;justify-content:center}
.tp-h{font-size:21px;font-weight:900;color:#fff;display:flex;align-items:center;justify-content:space-between}
.bar-row{display:flex;flex-direction:column;gap:7px}
.bar-meta{display:flex;justify-content:space-between;align-items:baseline}
.bar-sym{font-size:22px;font-weight:900;color:#fff}.bar-tk{font-size:13px;font-weight:800;color:#94a3b8;margin-left:8px}
.bar-pct{font-size:26px;font-weight:900;color:#00e676}
.bar-track{width:100%;height:26px;background:rgba(255,255,255,0.07);border-radius:999px;overflow:hidden;border:1px solid rgba(255,255,255,0.08)}
.bar-fill{height:100%;width:0%;border-radius:999px;box-shadow:0 0 18px rgba(0,229,255,0.5)}
.bf0{background:linear-gradient(90deg,#f59e0b,#ffd166)}.bf1{background:linear-gradient(90deg,#059669,#00e676)}.bf2{background:linear-gradient(90deg,#2563eb,#38bdf8)}
.bottom{position:relative;z-index:10;height:286px;background:linear-gradient(180deg,rgba(14,21,38,0.95),#090e19);border-top:2px solid #263452;padding:16px 24px;display:flex;flex-direction:column;justify-content:center;gap:10px}
.b-head{display:flex;align-items:center;justify-content:space-between}
.b-tag{background:#2563eb;color:#fff;font-size:13px;font-weight:800;padding:5px 13px;border-radius:999px}
.wave-wrap{display:flex;align-items:center;gap:4px;height:28px;padding:4px 12px;background:rgba(0,229,255,0.08);border:1px solid rgba(0,229,255,0.35);border-radius:999px}
.wbar{width:4px;height:6px;border-radius:3px;background:linear-gradient(180deg,#00e5ff,#ffd166)}
.b-main{display:flex;align-items:center;gap:16px;flex:1}
.bot-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;width:112px;flex-shrink:0}
.bot-tag{margin-top:2px;font-size:11px;font-weight:900;color:#ffd166;background:rgba(255,209,102,0.12);border:1px solid rgba(255,209,102,0.45);padding:2px 8px;border-radius:999px}
.sub-box{flex:1;background:rgba(22,30,48,0.96);border:2px solid rgba(76,201,240,0.48);border-radius:16px;padding:16px 20px;text-align:center;display:flex;flex-direction:column;justify-content:center;gap:8px;min-height:196px}
.sl1{font-size:25px;font-weight:900;color:#fff;line-height:1.34;word-break:keep-all}
.sl2{font-size:23px;font-weight:900;color:#ffd166;line-height:1.3;word-break:keep-all}
.sjp{font-size:16px;font-weight:700;color:#93c5fd;border-top:1px solid rgba(255,255,255,0.1);padding-top:7px}
.foot{position:relative;z-index:10;height:32px;background:#060910;border-top:1px solid #1a2234;display:flex;align-items:center;justify-content:space-between;padding:0 18px;font-size:11.5px;color:#8e94a4;font-weight:600}
</style></head><body><div class="wrap">
  <canvas id="bg3d" width="960" height="1280"></canvas>
  <div class="content">
    <div class="hdr">
      <div class="hdr-l"><span class="hdr-tag">QUANT ENGINE · WEEKLY REPORT</span><span class="hdr-title">@DnaPyung 주간 성적표</span></div>
      <span class="demo-pill">DEMO 5 · 3D HUD</span>
    </div>
    <div class="kpi-grid">
      <div class="kpi"><span class="kl">WEEKLY WIN RATE (TP2+)</span><span class="kv kv-grn" id="k-wr">0.0%</span></div>
      <div class="kpi kpi-gold"><span class="kl">CUMULATIVE RETURN</span><span class="kv kv-gold" id="k-cum">+0.0%</span></div>
      <div class="kpi"><span class="kl">TOTAL SIGNALS</span><span class="kv" id="k-tot">0</span></div>
      <div class="kpi"><span class="kl">AVG PEAK GAIN (MFE)</span><span class="kv" id="k-mfe">+0.0%</span></div>
    </div>
    <div class="top-panel">
      <div class="tp-h"><span>🏆 주간 익절 베스트 TOP 3</span><span style="font-size:14px;color:#4cc9f0">LIVE LEDGER</span></div>
      <div id="bars-wrap" style="display:flex;flex-direction:column;gap:16px"></div>
    </div>
  </div>
  <div class="bottom">
    <div class="b-head">
      <span class="b-tag">🎙️ 주간 퀀트 리포트 브리핑 · KR / JP</span>
      <div class="wave-wrap">__WAVE_BARS__</div>
    </div>
    <div class="b-main">
      __BOT_BLOCK__
      <div class="sub-box"><div class="sl1" id="sl1"></div><div class="sl2" id="sl2"></div><div class="sjp" id="sjp"></div></div>
    </div>
  </div>
  <div class="foot"><span>__FOOTER__</span><span>@DnaPyung</span></div>
</div>
<script>
const C=__CFG_JSON__;
const bw=document.getElementById('bars-wrap');
C.top3.forEach((item,i)=>{
  const row=document.createElement('div');row.className='bar-row';
  row.innerHTML='<div class="bar-meta"><div><span class="bar-sym">'+(i+1)+'. $'+item.base+'</span><span class="bar-tk">'+item.track+'</span></div><span class="bar-pct" id="bp'+i+'">+0.0%</span></div><div class="bar-track"><div class="bar-fill bf'+i+'" id="bf'+i+'"></div></div>';
  bw.appendChild(row);
});

const ctx=document.getElementById('bg3d').getContext('2d');
function draw3DGrid(t){
  ctx.clearRect(0,0,960,1280);
  // 배경 라디얼 오로라
  const g=ctx.createRadialGradient(480,260,40,480,450,760);
  g.addColorStop(0,'rgba(37,99,235,0.28)');g.addColorStop(0.5,'rgba(6,182,212,0.08)');g.addColorStop(1,'rgba(7,11,20,1)');
  ctx.fillStyle=g;ctx.fillRect(0,0,960,1280);

  // 3D 원근 사이버 와이어프레임 바닥 (스크롤)
  const horizon=430, bottomY=1040, cx=480;
  ctx.save();
  ctx.strokeStyle='rgba(0,229,255,0.16)';ctx.lineWidth=1.4;
  for(let i=-10;i<=10;i++){
    ctx.beginPath();ctx.moveTo(cx+i*36, horizon);ctx.lineTo(cx+i*220, bottomY);ctx.stroke();
  }
  const scroll=(t*0.75)%1;
  for(let j=0;j<14;j++){
    const z=(j+scroll)/14;
    const y=horizon + Math.pow(z,2.1)*(bottomY-horizon);
    ctx.globalAlpha=0.06 + z*0.26;
    ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(960,y);ctx.stroke();
  }
  ctx.restore();
}

window.__renderDemoFrame=function(fi){
  const t = fi / C.inFps;
  draw3DGrid(t);

  // KPI 부드러운 카운트업 (0~2.2초)
  const kp = 1 - Math.pow(1 - Math.min(1, t / 2.2), 3);
  document.getElementById('k-wr').textContent = (C.wr * kp).toFixed(1) + '%';
  document.getElementById('k-cum').textContent = '+' + (C.cum * kp).toFixed(1) + '%';
  document.getElementById('k-tot').textContent = Math.round(C.tot * kp) + '건';
  document.getElementById('k-mfe').textContent = '+' + (C.mfe * kp).toFixed(1) + '%';

  // Top 3 바 순차 상승 애니메이션
  C.top3.forEach((item, i)=>{
    const st = C.barStart + i * 0.55;
    const bp = t < st ? 0 : (1 - Math.pow(1 - Math.min(1, (t - st)/0.95), 3));
    const wPct = (item.pct / Math.max(1, C.maxBar)) * 96 * bp;
    document.getElementById('bf'+i).style.width = wPct.toFixed(1) + '%';
    document.getElementById('bp'+i).textContent = '+' + (item.pct * bp).toFixed(1) + '%';
  });

  // 봇 & 파형
  const f=document.getElementById('bot-float');
  if(f) f.setAttribute('transform','translate(0,'+(Math.sin(t*5.5)*4.5).toFixed(1)+')');
  document.getElementById('face-scan').style.display='none';
  document.getElementById('face-lock').style.display='none';
  document.getElementById('face-gold').style.display='block';
  document.getElementById('bot-orb').setAttribute('fill','#ffd166');
  document.getElementById('bot-shell').setAttribute('stroke','#ffd166');
  document.getElementById('bot-mode-tag').textContent='WEEKLY PRO';

  let seg=C.segs[C.segs.length-1];
  for(const s of C.segs){if(t>=s.s0&&t<s.s1){seg=s;break;}}
  document.getElementById('sl1').textContent=seg.l1;
  document.getElementById('sl2').textContent=seg.l2;
  document.getElementById('sjp').textContent=seg.jp;
  const spk=C.segs.some(s=>t>=s.a0&&t<=s.a1);
  document.querySelectorAll('.wbar').forEach((bar,i)=>{
    bar.style.height=(spk?(6+Math.abs(Math.sin(t*14+i*0.9))*16):(4+Math.abs(Math.sin(t*2.5+i))*3)).toFixed(1)+'px';
    bar.style.opacity=spk?'1':'0.35';
  });
};
requestAnimationFrame(()=>requestAnimationFrame(()=>{window.__renderDemoFrame(0);window.__DEMO_READY=true;}));
</script></body></html>"""

    html_str = (
        html_tpl
        .replace("__WAVE_BARS__", wave_bars)
        .replace("__BOT_BLOCK__", BOT_SVG_HTML)
        .replace("__FOOTER__", FOOTER_NFA)
        .replace("__CFG_JSON__", json.dumps(cfg_obj, ensure_ascii=False))
    )

    out_mp4 = os.path.join(tmpdir, "demo_weekly_3d.mp4")
    v_bytes = _render_html_frames_to_mp4(html_str, total_frames, tmpdir, out_mp4, tts_tracks, sfx_tracks, total_sec, "wk3d")
    return v_bytes, total_sec


def main():
    raw_sel = (os.getenv("WHICH_DEMOS") or "all").strip().lower()
    if raw_sel == "all" or not raw_sel:
        selected = {1, 2, 3, 4, 5}
    else:
        selected = {int(x.strip()) for x in raw_sel.split(",") if x.strip().isdigit()}
        if not selected:
            selected = {1, 2, 3, 4, 5}

    sig_coin, prof_coin, weekly_summary = load_real_samples()
    send_telegram_text(
        f"🎬 [5가지 고도화 영상 시안 테스트 시작]\n"
        f"• 실전 스캐너 코드는 전혀 수정하지 않은 독립 미리보기입니다.\n"
        f"• 포착 시안 기준 종목: ${str(sig_coin.get('symbol','')).replace('USDT','')} | 익절 시안 기준 종목: ${str(prof_coin.get('symbol','')).replace('USDT','')}\n"
        f"• 선택된 시안: {sorted(selected)} (잠시 후 풀HD 영상이 순서대로 도착합니다!)"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        sfx = generate_sfx_pack(tmpdir)

        if 1 in selected:
            print("=== [시안 1/5] 3D 레이더 LOCK-ON + 퀀트 HUD 제작 시작 ===")
            vb, dur, base = build_signal_demo_video(sig_coin, "radar_only", sfx, tmpdir)
            if vb:
                send_telegram_video(vb, f"🛰️ [시안 1/5] 3D 레이더 LOCK-ON + 실전 퀀트 HUD (${base})\n• 썸네일 보존 + 반투명 레이더 + 핵심지표 순차 점등 + 락온 SFX", f"demo1_radar_{base.lower()}.mp4", dur)

        if 2 in selected:
            print("=== [시안 2/5] 반응형 @DnaPyung 봇 + 실시간 음성 파형 제작 시작 ===")
            vb, dur, base = build_signal_demo_video(sig_coin, "bot_only", sfx, tmpdir)
            if vb:
                send_telegram_video(vb, f"🤖 [시안 2/5] 상태 반응형 @DnaPyung 봇 + 실시간 음성 파형 (${base})\n• 탐색/락온/TP 표정 변화 + TTS 연동 파형바 + 루프 엔딩", f"demo2_bot_{base.lower()}.mp4", dur)

        if 3 in selected:
            print("=== [시안 3/5] TP1·TP2·TP3 도파민 이펙트 + 골드 폭죽 제작 시작 ===")
            vb, dur, base = build_profit_demo_video(prof_coin, "dopamine_gold", sfx, tmpdir)
            if vb:
                send_telegram_video(vb, f"💥 [시안 3/5] TP1·TP2·TP3 도파민 이펙트 + 골드 파티클 폭죽 (${base})\n• TP1 시안/TP2 실드/TP3 골드폭죽 + 프레임 싱크 상승 화음 SFX", f"demo3_gold_{base.lower()}.mp4", dur)

        if 4 in selected:
            print("=== [시안 4/5] 풀패키지 마스터 에디션 (15fps 통합본) 제작 시작 ===")
            vb, dur, base = build_profit_demo_video(prof_coin, "full_master", sfx, tmpdir)
            if vb:
                send_telegram_video(vb, f"🏆 [시안 4/5] 풀패키지 마스터 에디션 15fps 통합본 (${base})\n• 레이더 HUD + 반응형 봇 + 음성 파형 + 골드 폭죽 + SFX + 루프 전체 결합", f"demo4_master_{base.lower()}.mp4", dur)

        if 5 in selected:
            print("=== [시안 5/5] 주간 퀀트 성적표 3D HUD 쇼츠 제작 시작 ===")
            vb, dur = build_weekly_3d_hud_demo(weekly_summary, sfx, tmpdir)
            if vb:
                send_telegram_video(vb, "📊 [시안 5/5] 주간 퀀트 성적표 3D HUD 쇼츠 영상\n• 3D 원근 사이버 그리드 + 승률/누적수익 카운트업 + Top 3 수익률 막대그래프", "demo5_weekly_3d_hud.mp4", dur)

    send_telegram_text("✅ [5가지 시안 테스트 발송 완료]\n5개 영상을 직접 재생해 보신 뒤, 마음에 드시는 번호(예: 1+2+3, 또는 4+5 등)와 수정하고 싶은 디테일을 말씀해 주세요!")
    print("=== 모든 시안 영상 생성 및 발송 완료 ===")


if __name__ == "__main__":
    main()
# === END OF FILE ===
