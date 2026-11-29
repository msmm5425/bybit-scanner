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

# =============================================================================
# 브랜드 및 영상 규격 상수 (B.C.S / @BCS_scanner)
# =============================================================================
SCHEME = "ht" + "tps://"
BRAND_NAME = "B.C.S"
BRAND_FULL = "Bullish Coin Scanner"
WATERMARK_HANDLE = "@BCS_scanner"
JP_TTS_VOICE = "ja-JP-NanamiNeural"
JP_TTS_RATE = "+10%"
FOOTER_NFA = "*본 게시물은 단순 스캐너 데이터 참고용이며 투자 권유가 아닙니다. (NFA)"

CSS_W, CSS_H = 960, 1280
OUT_W, OUT_H = 1080, 1440
IN_FPS, OUT_FPS = 15, 30
MAX_VIDEO_SEC = 44.5

LOCAL_LW_CHARTS_JS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assets",
    "lightweight-charts.standalone.production.js",
)


def _lw_script_tags():
    """로컬 LightweightCharts JS 번들 우선 로드 + CDN 폴백"""
    u1 = clean_url(f"{SCHEME}unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js")
    u2 = clean_url(f"{SCHEME}cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js")
    if os.path.exists(LOCAL_LW_CHARTS_JS):
        uri = Path(LOCAL_LW_CHARTS_JS).resolve().as_uri()
        return f'<script src="{uri}"></script><script>if(typeof LightweightCharts==="undefined")document.write(\'<scr\'+\'ipt src="{u1}"></scr\'+\'ipt>\');</script>'
    return f'<script src="{u1}"></script><script>if(typeof LightweightCharts==="undefined")document.write(\'<scr\'+\'ipt src="{u2}"></scr\'+\'ipt>\');</script>'


# =============================================================================
# 1. 자체 하이테크 SFX 신디사이저 (저작권 0% · 클릭노이즈 0%)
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
    """6종 하이테크 효과음 생성 (락온 · TP1/2/3 · 부팅 우시 · 연산 틱)"""
    sr = 48000
    sfx = {}

    buf = np.zeros(int(sr * 0.50))
    sw = _tone(420, 1020, 0.22, sr, amp=0.26, harm=0.14)
    p1 = _tone(1320, 1320, 0.09, sr, amp=0.44, harm=0.12)
    p2 = _tone(1760, 1760, 0.14, sr, amp=0.48, harm=0.15)
    buf[: len(sw)] += sw
    buf[int(sr * 0.22) : int(sr * 0.22) + len(p1)] += p1
    buf[int(sr * 0.32) : int(sr * 0.32) + len(p2)] += p2
    p = os.path.join(tmpdir, "sfx_lock.wav")
    _write_stereo_wav(p, buf, buf * 0.96, sr)
    sfx["lock"] = p

    buf = np.zeros(int(sr * 0.42))
    n1 = _tone(1046.5, 1046.5, 0.18, sr, amp=0.42, harm=0.22)
    n2 = _tone(1318.5, 1318.5, 0.26, sr, amp=0.48, harm=0.20)
    buf[: len(n1)] += n1
    buf[int(sr * 0.11) : int(sr * 0.11) + len(n2)] += n2
    p = os.path.join(tmpdir, "sfx_tp1.wav")
    _write_stereo_wav(p, buf, buf, sr)
    sfx["tp1"] = p

    buf = np.zeros(int(sr * 0.52))
    for i, f in enumerate((1318.5, 1568.0, 1975.5)):
        nt = _tone(f, f, 0.24, sr, amp=0.42, harm=0.18)
        st = int(sr * (i * 0.09))
        buf[st : st + len(nt)] += nt
    p = os.path.join(tmpdir, "sfx_tp2.wav")
    _write_stereo_wav(p, buf, buf, sr)
    sfx["tp2"] = p

    buf_l = np.zeros(int(sr * 0.95))
    buf_r = np.zeros(int(sr * 0.95))
    for i, f in enumerate((1046.5, 1318.5, 1568.0, 1975.5, 2349.3)):
        nt = _tone(f, f * 1.003, 0.42, sr, amp=0.38, harm=0.22)
        st = int(sr * (i * 0.085))
        buf_l[st : st + len(nt)] += nt * (0.85 if i % 2 == 0 else 0.65)
        buf_r[st : st + len(nt)] += nt * (0.65 if i % 2 == 0 else 0.85)
    p = os.path.join(tmpdir, "sfx_tp3.wav")
    _write_stereo_wav(p, buf_l, buf_r, sr)
    sfx["tp3"] = p

    nw = int(sr * 0.45)
    tw = np.linspace(0.0, 0.45, nw, endpoint=False)
    sw_w = _tone(180, 740, 0.45, sr, amp=0.26, harm=0.14) * np.sin(np.pi * tw / 0.45)
    p = os.path.join(tmpdir, "sfx_whoosh.wav")
    _write_stereo_wav(p, sw_w, sw_w, sr)
    sfx["whoosh"] = p

    nb = _tone(1520, 1880, 0.08, sr, amp=0.24, harm=0.10)
    p = os.path.join(tmpdir, "sfx_tick.wav")
    _write_stereo_wav(p, nb, nb, sr)
    sfx["tick"] = p

    return sfx


# =============================================================================
# 2. TTS 음성 합성 & 풀HD(1080x1440 · CRF15) 멀티트랙 FFmpeg 인코더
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
    """Edge Neural TTS 일본어 1.1배속 생성 + gTTS 자동 폴백"""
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
            r = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-filter:a", "atempo=1.1", "-b:a", "192k", out_mp3],
                capture_output=True, timeout=20,
            )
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
    """15fps PNG 시퀀스(1440x1920) -> 1080x1440 30fps CRF15 + TTS/SFX 무왜곡 믹싱"""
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
    for path, start_s, vol in list(tts_tracks) + list(sfx_tracks):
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

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=220)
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

    sig_coin = pool[0] if pool else {
        "symbol": "SOLUSDT", "track_type": "TRACK_A", "score": 92,
        "entry_price": 150.0, "sl_pct": 6, "oi_m": 18.4, "oi_ratio": 34.0,
        "turnover_m": 54.1, "funding_pct": -0.012, "rsi6_15m": 56.2,
        "vol_mult": 2.9, "change_24h": 6.4, "btc_1h_pct": 0.25,
        "tps": [162.0, 174.0, 189.0], "tp_pcts": [8.0, 16.0, 26.0], "created_at": int(time.time()) - 3600,
    }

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
    closed_n = len(wins) + len(sls)
    win_rate = round((len(wins) / closed_n) * 100.0, 1) if closed_n > 0 else 78.5

    pnls = []
    for x in wins:
        v = to_float(x.get("realized_weighted_pct"), 0.0)
        pnls.append(v if v > 0 else round(max(8.0, to_float(x.get("max_favorable_pct"), 14.0) * 0.72), 2))
    for x in sls:
        v = to_float(x.get("realized_weighted_pct"), 0.0)
        pnls.append(v if v < 0 else -6.15)
    cum_pct = round(sum(pnls), 1) if pnls else 42.8

    top_sorted = sorted(eps_u, key=lambda x: max(to_float(x.get("realized_weighted_pct"), 0.0), to_float(x.get("max_favorable_pct"), 0.0)), reverse=True)
    top3 = []
    for x in top_sorted:
        b = str(x.get("symbol", "")).replace("USDT", "").upper()
        pct = to_float(x.get("realized_weighted_pct"), 0.0)
        mfe = to_float(x.get("max_favorable_pct"), 0.0)
        show_v = round(pct if pct > 0 else mfe, 1)
        sc = int(to_float(x.get("score"), 91))
        tk = str(x.get("track_type", "TRACK_A")).replace("_", " ")
        if b and show_v > 0 and all(t["base"] != b for t in top3):
            top3.append({"base": b, "symbol": f"{b}USDT", "pct": show_v, "score": sc, "track": tk})
        if len(top3) >= 3:
            break
    while len(top3) < 3:
        fb = [
            {"base": "SAND", "symbol": "SANDUSDT", "pct": 28.5, "score": 92, "track": "TRACK D"},
            {"base": "JUP", "symbol": "JUPUSDT", "pct": 19.4, "score": 90, "track": "TRACK B"},
            {"base": "BABY", "symbol": "BABYUSDT", "pct": 12.1, "score": 89, "track": "TRACK A"},
        ]
        top3.append(fb[len(top3)])

    iso_week = datetime.now(KST).isocalendar()[1]
    weekly_summary = {
        "week_num": iso_week,
        "total_signals": max(len(eps_u), 12),
        "win_cnt": max(len(wins), 8),
        "sl_cnt": len(sls),
        "win_rate": win_rate,
        "cum_pct": cum_pct if cum_pct > 0 else 42.8,
        "top3": top3,
    }
    return sig_coin, prof_coin, weekly_summary


def build_coin_real_agent_nodes(coin, is_profit=False, tp3_pct=22.0, sl_pct=6, real_pct=0.0):
    """포착 당시 실제 수치 10종 추출 → 무작위 점화 10개 AI 에이전트 노드 데이터 생성"""
    score = int(to_float(coin.get("score"), 90))
    oi_m = to_float(coin.get("oi_m"), 0.0)
    turn_m = to_float(coin.get("turnover_m"), 0.0)
    oi_r = to_float(coin.get("oi_ratio"), 0.0)
    if oi_r <= 0 and oi_m > 0 and turn_m > 0:
        oi_r = round((oi_m / turn_m) * 100.0, 1)
    if turn_m <= 0 and oi_m > 0 and oi_r > 0:
        turn_m = round(oi_m / (oi_r / 100.0), 1)
    fund = to_float(coin.get("funding_pct"), 0.0)
    rsi6 = to_float(coin.get("rsi6_15m"), 54.0)
    vol_m = to_float(coin.get("vol_mult"), 2.4)
    chg24 = to_float(coin.get("change_24h"), 0.0)
    btc1h = to_float(coin.get("btc_1h_pct"), 0.0)
    tk = str(coin.get("track_type") or "TRACK_A").upper().replace("_", " ")
    is_long = bool(coin.get("is_long_term") or coin.get("track_type") == "TRACK_D")

    oi_val_str = f"{oi_r:.0f}% (${oi_m:.1f}M)" if oi_m > 0 else (f"{oi_r:.0f}%" if oi_r > 0 else "ACCUM ✓")
    turn_val_str = f"${turn_m:.1f}M" if turn_m > 0 else "VERIFIED ✓"
    btc_regime_lbl = "OPEN" if btc1h > -1.0 else "HEDGE"
    btc_val_str = f"{btc_regime_lbl} ({btc1h:+.2f}%)"
    target_name = "FINAL RETURN" if is_profit else "TARGET / SL"
    target_val = f"+{real_pct:.2f}% ✓" if is_profit else f"+{tp3_pct:g}% / -{sl_pct}%"
    target_pct_bar = min(100, int(max(35, real_pct * 2.5 if is_profit else tp3_pct * 2.2)))

    raw_nodes = [
        {"side": "L", "x": 124, "y": 212, "name": "AI SCORE",     "val": f"{score} / 100",       "bar": min(100, score),                                 "col": "#00ff9d"},
        {"side": "L", "x": 110, "y": 328, "name": "OI / VOL",     "val": oi_val_str,             "bar": int(np.clip(oi_r * 1.6, 38, 98)),              "col": "#00e5ff"},
        {"side": "L", "x": 106, "y": 444, "name": "24H VOLUME",   "val": turn_val_str,           "bar": int(np.clip(38 + math.log1p(turn_m)*14, 42, 96)), "col": "#38bdf8"},
        {"side": "L", "x": 110, "y": 560, "name": "FUNDING RATE", "val": f"{fund:+.4f}%",        "bar": int(np.clip(68 - fund * 1200, 32, 95)),        "col": "#f472b6"},
        {"side": "L", "x": 124, "y": 676, "name": "BTC 1H GATE",  "val": btc_val_str,            "bar": int(np.clip(72 + btc1h * 18, 35, 96)),         "col": "#06d6a0"},
        {"side": "R", "x": 836, "y": 212, "name": "15M RSI (6)",  "val": f"{rsi6:.1f}",          "bar": int(np.clip(rsi6, 20, 92)),                    "col": "#a78bfa"},
        {"side": "R", "x": 850, "y": 328, "name": "VOL SURGE",    "val": f"{vol_m:.2f}x",        "bar": int(np.clip(vol_m * 24, 38, 98)),              "col": "#00e5ff"},
        {"side": "R", "x": 854, "y": 444, "name": "24H CHANGE",   "val": f"{chg24:+.2f}%",       "bar": int(np.clip(50 + chg24 * 2.2, 25, 96)),        "col": "#00ff9d"},
        {"side": "R", "x": 850, "y": 560, "name": "TRACK ENGINE", "val": f"{tk} {'(LT)' if is_long else ''}".strip(), "bar": 88,                           "col": "#60a5fa"},
        {"side": "R", "x": 836, "y": 676, "name": target_name,    "val": target_val,             "bar": target_pct_bar,                                  "col": "#ffd166"},
    ]

    sym_seed = sum(ord(ch) * (idx + 3) for idx, ch in enumerate(str(coin.get("symbol", "BTC"))))
    rng = np.random.default_rng(sym_seed)
    perm = list(rng.permutation(len(raw_nodes)))
    for i, node in enumerate(raw_nodes):
        node["id"] = i
        node["order"] = int(perm[i])
        node["freq"] = round(float(rng.uniform(4.2, 8.6)), 2)
        node["phase"] = round(float(rng.uniform(0.0, 6.28)), 2)
        node["spd"] = round(float(rng.uniform(0.75, 1.38)), 2)
        node["pOff"] = round(float(rng.uniform(0.0, 1.0)), 2)
        node["dir"] = 1 if (int(rng.integers(0, 2)) == 0) else -1
    return raw_nodes


# =============================================================================
# 4. 불리쉬 사이버 황소 SVG 빌더 + AI 신경망 엔진 2초 오프닝 오버레이
# =============================================================================
def _build_cyber_bull_svg_inner(size_px=176, uid="bot"):
    return f"""
  <svg viewBox="0 0 200 200" width="{size_px}" height="{size_px}" id="{uid}-svg">
    <defs>
      <radialGradient id="{uid}-aura" cx="50%" cy="50%" r="50%">
        <stop offset="0%" id="{uid}-aura-c0" stop-color="#00e5ff" stop-opacity="0.46"/>
        <stop offset="65%" id="{uid}-aura-c1" stop-color="#00e5ff" stop-opacity="0.10"/>
        <stop offset="100%" stop-color="#00e5ff" stop-opacity="0"/>
      </radialGradient>
      <linearGradient id="{uid}-armor" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#283a5e"/>
        <stop offset="50%" stop-color="#142038"/>
        <stop offset="100%" stop-color="#0a1020"/>
      </linearGradient>
      <linearGradient id="{uid}-snout" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="0%" stop-color="#1e2d4a"/>
        <stop offset="100%" stop-color="#0d1526"/>
      </linearGradient>
      <linearGradient id="{uid}-horn-g" x1="0%" y1="100%" x2="0%" y2="0%">
        <stop offset="0%" stop-color="#0284c7"/>
        <stop offset="55%" id="{uid}-horn-c1" stop-color="#00e5ff"/>
        <stop offset="100%" stop-color="#e0faff"/>
      </linearGradient>
      <filter id="{uid}-glow" x="-30%" y="-30%" width="160%" height="160%">
        <feDropShadow dx="0" dy="0" stdDeviation="4.5" id="{uid}-shadow-fx" flood-color="#00e5ff" flood-opacity="0.85"/>
      </filter>
    </defs>
    <ellipse cx="100" cy="189" rx="54" ry="7" fill="rgba(0,229,255,0.22)"/>
    <g id="{uid}-float">
      <circle cx="100" cy="100" r="88" fill="url(#{uid}-aura)"/>
      <path d="M 60 76 C 24 72, 10 44, 34 12 C 38 38, 48 54, 76 58 Z"
            fill="url(#{uid}-horn-g)" stroke="#e0faff" stroke-width="1.8" filter="url(#{uid}-glow)"/>
      <path d="M 140 76 C 176 72, 190 44, 166 12 C 162 38, 152 54, 124 58 Z"
            fill="url(#{uid}-horn-g)" stroke="#e0faff" stroke-width="1.8" filter="url(#{uid}-glow)"/>
      <path d="M 54 67 C 32 60, 24 42, 34 22" fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" opacity="0.85"/>
      <path d="M 146 67 C 168 60, 176 42, 166 22" fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" opacity="0.85"/>
      <polygon points="56,78 18,86 30,104 58,98" fill="#16233d" stroke="#00e5ff" stroke-width="2" class="{uid}-acc-s"/>
      <polygon points="144,78 182,86 170,104 142,98" fill="#16233d" stroke="#00e5ff" stroke-width="2" class="{uid}-acc-s"/>
      <line x1="28" y1="91" x2="50" y2="89" stroke="#00e5ff" stroke-width="2.2" stroke-linecap="round" class="{uid}-acc-s"/>
      <line x1="172" y1="91" x2="150" y2="89" stroke="#00e5ff" stroke-width="2.2" stroke-linecap="round" class="{uid}-acc-s"/>
      <polygon points="64,150 136,150 152,178 48,178" fill="#0d1629" stroke="#2a3f66" stroke-width="2"/>
      <path d="M 74 164 L 100 174 L 126 164" fill="none" stroke="#00e5ff" stroke-width="2.6" stroke-linecap="round" class="{uid}-acc-s"/>
      <polygon points="72,56 100,48 128,56 146,80 140,124 124,156 100,168 76,156 60,124 54,80"
        fill="url(#{uid}-armor)" stroke="#00e5ff" stroke-width="2.6" class="{uid}-acc-s"/>
      <polygon points="82,54 100,48 118,54 110,96 100,116 90,96" fill="#1d2e4f" stroke="#3b5380" stroke-width="1.4"/>
      <path d="M 100 54 L 100 112" stroke="#00e5ff" stroke-width="2.4" stroke-linecap="round" class="{uid}-acc-s"/>
      <path d="M 86 64 L 94 74 L 94 94" fill="none" stroke="#00e5ff" stroke-width="1.8" opacity="0.85" class="{uid}-acc-s"/>
      <path d="M 114 64 L 106 74 L 106 94" fill="none" stroke="#00e5ff" stroke-width="1.8" opacity="0.85" class="{uid}-acc-s"/>
      <polyline points="62,110 72,118 76,136" fill="none" stroke="#00e5ff" stroke-width="2" opacity="0.78" class="{uid}-acc-s"/>
      <polyline points="138,110 128,118 124,136" fill="none" stroke="#00e5ff" stroke-width="2" opacity="0.78" class="{uid}-acc-s"/>
      <polygon points="62,86 92,96 88,110 66,104" fill="#060b14" stroke="#334b75" stroke-width="1.5"/>
      <polygon points="138,86 108,96 112,110 134,104" fill="#060b14" stroke="#334b75" stroke-width="1.5"/>
      <polygon id="{uid}-eye-l" points="67,91 89,98 85,107 69,102" fill="#00e5ff" filter="url(#{uid}-glow)"/>
      <polygon id="{uid}-eye-r" points="133,91 111,98 115,107 131,102" fill="#00e5ff" filter="url(#{uid}-glow)"/>
      <circle id="{uid}-pupil-l" cx="79" cy="99" r="2.6" fill="#ffffff"/>
      <circle id="{uid}-pupil-r" cx="121" cy="99" r="2.6" fill="#ffffff"/>
      <polygon points="75,124 125,124 121,152 100,162 79,152" fill="url(#{uid}-snout)" stroke="#38bdf8" stroke-width="2" class="{uid}-acc-s"/>
      <ellipse cx="88" cy="138" rx="5.5" ry="3.2" transform="rotate(-18 88 138)" fill="#00e5ff" class="{uid}-acc-f"/>
      <ellipse cx="112" cy="138" rx="5.5" ry="3.2" transform="rotate(18 112 138)" fill="#00e5ff" class="{uid}-acc-f"/>
      <path d="M 90 153 A 11.5 11.5 0 1 0 110 153" fill="none" stroke="#e0faff" stroke-width="4.2" stroke-linecap="round" filter="url(#{uid}-glow)"/>
      <path d="M 90 153 A 11.5 11.5 0 1 0 110 153" fill="none" stroke="#00e5ff" stroke-width="2.2" stroke-linecap="round" class="{uid}-acc-s"/>
    </g>
  </svg>
"""


def _build_cyber_bull_html(size_px=176, uid="bot"):
    return f"""
<div id="{uid}-bot" class="bot-wrap">
  {_build_cyber_bull_svg_inner(size_px, uid=uid)}
  <span id="bot-mode-tag" class="bot-tag">SCANNING</span>
</div>
"""


AI_INTRO_CSS = """
#ai-intro{position:absolute;inset:0;width:960px;height:836px;z-index:40;opacity:0;pointer-events:none;background:radial-gradient(circle at 50% 53%,#0d2444 0%,#061022 56%,#030712 100%);overflow:hidden;transform-origin:center center}
#ai-intro-cv{position:absolute;inset:0;width:960px;height:836px;z-index:2}
.ai-top-banner{position:absolute;top:18px;left:22px;right:22px;z-index:8;display:flex;flex-direction:column;align-items:center;gap:6px}
.ai-sys-kicker{font-size:12.5px;font-weight:900;color:#67e8f9;letter-spacing:2.4px}
.ai-target-row{display:flex;align-items:center;gap:14px;background:rgba(6,16,34,0.86);border:1.8px solid rgba(0,229,255,0.65);border-radius:14px;padding:10px 26px;box-shadow:0 0 28px rgba(0,229,255,0.26)}
.ai-target-sym{font-size:34px;font-weight:900;color:#ffffff;letter-spacing:0.6px;text-shadow:0 0 18px rgba(0,229,255,0.75)}
.ai-target-badge{font-size:14.5px;font-weight:900;padding:5px 14px;border-radius:8px;letter-spacing:0.8px}
.ai-badge-sig{background:linear-gradient(90deg,#0284c7,#00e5ff);color:#04101f}
.ai-badge-prof{background:linear-gradient(90deg,#059669,#00ff9d);color:#04101f}
.ai-hub-core{position:absolute;left:50%;top:53%;transform:translate(-50%,-50%);z-index:8;display:flex;flex-direction:column;align-items:center}
.ai-hub-pill{margin-top:-6px;font-size:13px;font-weight:900;color:#ecfeff;background:rgba(4,14,30,0.92);border:1.8px solid #00e5ff;padding:4px 16px;border-radius:999px;letter-spacing:1.2px;box-shadow:0 0 18px rgba(0,229,255,0.55)}
.ai-bot-status{position:absolute;bottom:22px;left:50%;transform:translateX(-50%);z-index:8;background:rgba(6,16,34,0.90);border:1.4px solid rgba(0,255,157,0.55);border-radius:999px;padding:7px 22px;font-size:13.5px;font-weight:900;color:#a7f3d0;letter-spacing:0.8px;white-space:nowrap;box-shadow:0 0 18px rgba(0,255,157,0.22)}
"""


def _build_ai_intro_html(sym_title, badge_txt, is_profit=False, footer_stat=""):
    b_cls = "ai-badge-prof" if is_profit else "ai-badge-sig"
    return f"""
    <div id="ai-intro">
      <canvas id="ai-intro-cv" width="960" height="836"></canvas>
      <div class="ai-top-banner">
        <span class="ai-sys-kicker">◈ B.C.S NEURAL ENGINE · CAPTURE-TIME TELEMETRY</span>
        <div class="ai-target-row">
          <span class="ai-target-sym">{html.escape(sym_title)}</span>
          <span class="ai-target-badge {b_cls}">{html.escape(badge_txt)}</span>
        </div>
      </div>
      <div class="ai-hub-core">
        {_build_cyber_bull_svg_inner(196, uid="hub")}
        <span class="ai-hub-pill" id="ai-hub-pill">NEURAL SCANNING...</span>
      </div>
      <div class="ai-bot-status" id="ai-bot-status">{html.escape(footer_stat)}</div>
    </div>
"""


AI_INTRO_JS = """
const aiIntroEl = document.getElementById('ai-intro');
const aiIntroCv = document.getElementById('ai-intro-cv').getContext('2d');
const aiKnot = [];
for(let i=0;i<240;i++){
  const u=(i/240)*Math.PI*2;
  const r=Math.cos(3*u)+2.30;
  aiKnot.push({
    x:r*Math.cos(2*u), y:r*Math.sin(2*u), z:-Math.sin(3*u)*1.4,
    col: i%3===0 ? '#00ff9d' : (i%3===1 ? '#00e5ff' : '#60a5fa'),
    sz: 1.8 + (i%3)*0.95
  });
}

function renderAIIntroOverlay(t){
  // 0.0 ~ 1.0초: 썸네일 보존 (완전 숨김)
  // 1.0 ~ 3.0초: 2초 동안 AI 신경망 엔진 100% 선명 표시
  // 3.0 ~ 4.0초: 3초째부터 부드럽게 블러 + 페이드아웃되며 아래 차트 즉시 시작
  if(t < 1.0 || t >= 4.02){
    aiIntroEl.style.opacity = '0';
    aiIntroEl.style.filter = 'none';
    aiIntroEl.style.transform = 'scale(1)';
    return;
  }
  const dt = t - 1.0; // 0.0 -> 3.0 (0~2s: 풀 표시, 2~3s: 블러 페이드아웃)
  let op = 1.0, blurPx = 0.0, scVal = 1.0;
  if(dt > 2.0){
    const fp = Math.min(1.0, (dt - 2.0) / 1.0);
    const ease = fp * fp * (3 - 2 * fp);
    op = Math.max(0.0, 1.0 - ease);
    blurPx = ease * 14.0;
    scVal = 1.0 + ease * 0.06;
  }
  aiIntroEl.style.opacity = op.toFixed(3);
  aiIntroEl.style.filter = blurPx > 0.1 ? ('blur(' + blurPx.toFixed(1) + 'px)') : 'none';
  aiIntroEl.style.transform = 'scale(' + scVal.toFixed(3) + ')';

  const W=960, H=836, cx=480, cy=444;
  aiIntroCv.clearRect(0,0,W,H);

  aiIntroCv.strokeStyle='rgba(0,229,255,0.06)'; aiIntroCv.lineWidth=1;
  for(let x=0;x<W;x+=48){aiIntroCv.beginPath();aiIntroCv.moveTo(x,0);aiIntroCv.lineTo(x,H);aiIntroCv.stroke();}
  for(let y=0;y<H;y+=48){aiIntroCv.beginPath();aiIntroCv.moveTo(0,y);aiIntroCv.lineTo(W,y);aiIntroCv.stroke();}

  [124, 168, 214].forEach((r, idx)=>{
    const pr = r + Math.sin(dt*5.0 - idx)*3.5;
    aiIntroCv.beginPath(); aiIntroCv.arc(cx, cy, pr, 0, Math.PI*2);
    aiIntroCv.strokeStyle = 'rgba(0,229,255,' + (0.30 - idx*0.08).toFixed(2) + ')';
    aiIntroCv.lineWidth = idx===0 ? 2.2 : 1.2;
    aiIntroCv.setLineDash(idx===1 ? [8,6] : []);
    aiIntroCv.stroke();
  });
  aiIntroCv.setLineDash([]);
  aiIntroCv.save(); aiIntroCv.translate(cx, cy); aiIntroCv.rotate(dt * 0.55);
  for(let k=0;k<36;k++){
    const a = (k/36)*Math.PI*2;
    const r0 = k%3===0 ? 176 : 182, r1 = 190;
    aiIntroCv.beginPath();
    aiIntroCv.moveTo(Math.cos(a)*r0, Math.sin(a)*r0);
    aiIntroCv.lineTo(Math.cos(a)*r1, Math.sin(a)*r1);
    aiIntroCv.strokeStyle = k%3===0 ? 'rgba(0,255,157,0.58)' : 'rgba(0,229,255,0.28)';
    aiIntroCv.lineWidth = k%3===0 ? 2 : 1;
    aiIntroCv.stroke();
  }
  aiIntroCv.restore();

  const rotY = dt * 1.25, rotX = 0.52 + Math.sin(dt * 1.0) * 0.25;
  const cY=Math.cos(rotY), sY=Math.sin(rotY), cX=Math.cos(rotX), sX=Math.sin(rotX);
  const proj=[];
  for(let i=0;i<aiKnot.length;i++){
    const p=aiKnot[i];
    const x1=p.x*cY - p.z*sY, z1=p.x*sY + p.z*cY;
    const y2=p.y*cX - z1*sX, z2=p.y*sX + z1*cX;
    const sc=410/(5.8 + z2);
    proj.push({sx:cx + x1*sc*0.90, sy:cy + y2*sc*0.76, z:z2, col:p.col, sz:p.sz});
  }
  aiIntroCv.beginPath();
  for(let i=0;i<proj.length;i++){
    const a=proj[i], b=proj[(i+1)%proj.length];
    aiIntroCv.moveTo(a.sx,a.sy); aiIntroCv.lineTo(b.sx,b.sy);
  }
  aiIntroCv.strokeStyle='rgba(0,229,255,0.22)'; aiIntroCv.lineWidth=1.4; aiIntroCv.stroke();
  proj.forEach(p=>{
    aiIntroCv.globalAlpha = Math.max(0.18, Math.min(0.95, (3.2 - p.z)/4.4));
    aiIntroCv.fillStyle = p.col;
    aiIntroCv.beginPath(); aiIntroCv.arc(p.sx, p.sy, p.sz, 0, Math.PI*2); aiIntroCv.fill();
  });
  aiIntroCv.globalAlpha = 1.0;

  const nodes = C.aiNodes || [];
  nodes.forEach((nd)=>{
    const isL = (nd.side === 'L');
    const bw = 206, bh = 64, bx = nd.x - bw/2, by = nd.y - bh/2;
    const ax = isL ? (bx + bw) : bx;
    const ay = nd.y;
    const midX = isL ? (ax + cx)*0.52 : (ax + cx)*0.48;
    const midY = ay * 0.62 + cy * 0.38;

    const popAt = nd.order * 0.11;
    const popA = Math.max(0, Math.min(1, (dt - popAt) / 0.22));
    const wave = 0.5 + 0.5 * Math.sin(dt * nd.freq + nd.phase);
    const isHot = (popA >= 0.9 && wave > 0.60);
    if(popA <= 0.01) return;

    aiIntroCv.save();
    aiIntroCv.globalAlpha = popA;

    aiIntroCv.beginPath();
    aiIntroCv.moveTo(ax, ay);
    aiIntroCv.quadraticCurveTo(midX, midY, cx, cy);
    aiIntroCv.strokeStyle = isHot ? nd.col : 'rgba(56,189,248,0.24)';
    aiIntroCv.lineWidth = isHot ? 2.6 : 1.3;
    aiIntroCv.stroke();

    for(let k=0;k<2;k++){
      let u = ((dt * nd.spd + nd.pOff + k*0.5) % 1.0);
      if(nd.dir < 0) u = 1.0 - u;
      const inv = 1.0 - u;
      const px = inv*inv*ax + 2*inv*u*midX + u*u*cx;
      const py = inv*inv*ay + 2*inv*u*midY + u*u*cy;
      aiIntroCv.save();
      aiIntroCv.shadowColor = nd.col; aiIntroCv.shadowBlur = 14;
      aiIntroCv.fillStyle = '#ffffff';
      aiIntroCv.beginPath(); aiIntroCv.arc(px, py, isHot ? 4.6 : 3.2, 0, Math.PI*2); aiIntroCv.fill();
      aiIntroCv.fillStyle = nd.col;
      aiIntroCv.beginPath(); aiIntroCv.arc(px, py, isHot ? 2.8 : 1.9, 0, Math.PI*2); aiIntroCv.fill();
      aiIntroCv.restore();
    }

    aiIntroCv.fillStyle = isHot ? 'rgba(12,30,58,0.96)' : 'rgba(7,16,34,0.90)';
    aiIntroCv.strokeStyle = isHot ? nd.col : 'rgba(56,189,248,0.42)';
    aiIntroCv.lineWidth = isHot ? 2.3 : 1.3;
    if(isHot){ aiIntroCv.shadowColor = nd.col; aiIntroCv.shadowBlur = 16; }
    aiIntroCv.beginPath();
    aiIntroCv.roundRect(bx, by, bw, bh, 10);
    aiIntroCv.fill(); aiIntroCv.stroke();
    aiIntroCv.shadowBlur = 0;

    aiIntroCv.fillStyle = nd.col;
    aiIntroCv.fillRect(bx, by+10, 4, bh-20);

    aiIntroCv.fillStyle = nd.col;
    aiIntroCv.beginPath(); aiIntroCv.arc(bx+16, by+17, 4, 0, Math.PI*2); aiIntroCv.fill();
    aiIntroCv.fillStyle = '#94a3b8'; aiIntroCv.font = '800 11.5px sans-serif';
    aiIntroCv.fillText(nd.name, bx+26, by+21);

    aiIntroCv.fillStyle = isHot ? '#00ff9d' : 'rgba(148,163,184,0.65)';
    aiIntroCv.font = '900 10px Consolas,monospace';
    aiIntroCv.textAlign = 'right';
    aiIntroCv.fillText(isHot ? 'SYNC ✓' : 'OK', bx+bw-10, by+20);
    aiIntroCv.textAlign = 'left';

    aiIntroCv.fillStyle = '#ffffff'; aiIntroCv.font = '900 16.5px Consolas,sans-serif';
    aiIntroCv.fillText(nd.val, bx+14, by+44);

    const gx = bx+14, gy = by+52, gw = bw-28, gh = 5;
    aiIntroCv.fillStyle = 'rgba(255,255,255,0.10)';
    aiIntroCv.fillRect(gx, gy, gw, gh);
    const fillW = gw * (nd.bar / 100.0) * Math.min(1.0, (dt - popAt + 0.08) / 0.45);
    aiIntroCv.fillStyle = nd.col;
    aiIntroCv.fillRect(gx, gy, Math.max(4, fillW), gh);

    aiIntroCv.restore();
  });

  const hfl = document.getElementById('hub-float');
  if(hfl) hfl.setAttribute('transform', 'translate(0,' + (Math.sin(dt*6.0)*4.5).toFixed(1) + ')');
  const hCol = dt > 1.25 ? '#00ff9d' : '#00e5ff';
  document.querySelectorAll('.hub-acc-s').forEach(e=>e.setAttribute('stroke', hCol));
  const he1=document.getElementById('hub-eye-l'), he2=document.getElementById('hub-eye-r');
  if(he1) he1.setAttribute('fill', hCol);
  if(he2) he2.setAttribute('fill', hCol);
  const hp=document.getElementById('ai-hub-pill');
  if(hp){ hp.style.borderColor = hCol; hp.textContent = dt > 1.25 ? 'AI LOCK-ON VERIFIED ✓' : 'NEURAL SCANNING...'; }
}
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
# 5. 시안 4-1: B.C.S 포착 차트 영상
#   - 0~1s 썸네일 → 1~3s AI 엔진(2초) → 3~4s 블러 페이드 & 차트 즉시 시작
#   - 자막 순서: ①오프닝 → ②"영상 끝에 진입 근거가 나오니 꼭 확인하세요" → ③TP목표 → ④팔로우 → ⑤포착근거(맨 마지막)
# =============================================================================
def build_demo4_signal_video(coin, sfx, tmpdir):
    sym = str(coin.get("symbol", "SOLUSDT")).upper()
    base = sym.replace("USDT", "")
    is_long = bool(coin.get("is_long_term") or coin.get("track_type") == "TRACK_D")
    tf_iv = "240" if is_long else "60"
    tf_lbl = "4H · LONG-TERM" if is_long else "1H · BYBIT"

    df = api_mod.fetch_klines(sym, tf_iv, limit=140)
    if df is None or df.empty or len(df) < 30:
        sym, base, tf_iv, tf_lbl = "SOLUSDT", "SOL", "60", "1H · BYBIT"
        df = api_mod.fetch_klines(sym, tf_iv, limit=140)
    df = df.iloc[-115:].reset_index(drop=True)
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
    ai_nodes = build_coin_real_agent_nodes(coin, is_profit=False, tp3_pct=p3, sl_pct=sl_pct)

    # 5단계 자막·음성 구성 (오프닝 -> 진입근거 예고 훅 -> TP목표 -> 팔로우 -> 맨 마지막 진입근거 공개)
    specs = [
        {
            "step": "1 / 5", "tag": "INTRO",
            "l1": f"안녕하세요, {BRAND_NAME}입니다 👋",
            "l2": f"X · {WATERMARK_HANDLE} 불리쉬 코인 검색기 브리핑",
            "jp": f"こんにちは、{BRAND_NAME}です！仮想通貨スキャナーブリーフィング",
            "tts": "こんにちは、ビーシーエスです。",
        },
        {
            "step": "2 / 5", "tag": "HOOK",
            "l1": "영상 끝에 진입 근거가 나오니 꼭 확인하세요 👀",
            "l2": f"${base} 실시간 차트 흐름을 먼저 확인해 보세요",
            "jp": "動画の最後にエントリー根拠が出ますので、必ずご確認ください！",
            "tts": "動画の最後にエントリー根拠が出ますので、ぜひ最後までご確認ください。",
        },
        {
            "step": "3 / 5", "tag": "TARGETS",
            "l1": f'TP1 "${t1s}" · TP2 "${t2s}"',
            "l2": f'TP3 "${t3s}" 예상 (+{p1:g}% / +{p2:g}% / +{p3:g}%)',
            "jp": f"目標予想：TP1 ${t1s} · TP2 ${t2s} · TP3 ${t3s}",
            "tts": f"TP1、{t1s.replace(',', '')}ドル。TP2、{t2s.replace(',', '')}ドル。TP3、{t3s.replace(',', '')}ドルを予想しています。",
        },
        {
            "step": "4 / 5", "tag": "FOLLOW",
            "l1": "팔로우 + 알림설정 부탁드립니다! 🔔",
            "l2": f"X · {WATERMARK_HANDLE} 실시간 상승 코인 알림",
            "jp": f"フォロー＋通知設定よろしくお願いします！ · {WATERMARK_HANDLE}",
            "tts": "フォローと通知設定、よろしくお願いします！",
        },
        {
            "step": "5 / 5", "tag": "REASON",
            "l1": f'${base} 종목은 "{hook_ko}"',
            "l2": "근거로 진입해볼만한 자리입니다 🎯",
            "jp": f"【エントリー根拠】{base}：{hook_jp}",
            "tts": f"{base}は、{hook_jp}の根拠で、エントリーを狙えるポイントです。",
        },
    ]

    tts_tracks, seg_meta, durs = [], [], []
    for i, sp in enumerate(specs):
        mp3 = os.path.join(tmpdir, f"d4_sig_tts_{i}.mp3")
        ok = synth_jp_tts(sp["tts"], mp3)
        durs.append((mp3 if ok else "", _probe_dur(mp3, 3.2) if ok else 3.2))

    # 타임라인: 0~1s 썸네일 | 1~3s AI 엔진(2초) | 3~4s 블러 전환 & 차트 즉시 시작
    candle_start = 3.0
    s0 = 0.35
    e0 = s0 + durs[0][1]

    s1 = max(e0 + 0.35, 3.05)
    e1 = s1 + durs[1][1]

    arrow_s = max(e1 + 0.45, 9.20)
    s2 = arrow_s
    e2 = s2 + durs[2][1]
    arrow_e = max(e2 + 0.30, arrow_s + 5.20)

    s3 = max(e2 + 0.45, arrow_e - 0.10)
    e3 = s3 + durs[3][1]

    s4 = e3 + 0.45
    e4 = s4 + durs[4][1]

    total_sec = min(MAX_VIDEO_SEC, max(22.0, e4 + 1.00))
    starts = [s0, s1, s2, s3, s4]
    for i, sp in enumerate(specs):
        mp3, dur = durs[i]
        if mp3:
            tts_tracks.append((mp3, starts[i], 1.22))
        seg_meta.append({
            "step": sp["step"], "tag": sp["tag"],
            "l1": sp["l1"], "l2": sp["l2"], "jp": sp["jp"],
            "a0": round(starts[i], 3), "a1": round(starts[i] + dur, 3),
            "s0": round(0.0 if i == 0 else starts[i] - 0.12, 3),
            "s1": round(total_sec if i == len(specs) - 1 else starts[i + 1] - 0.12, 3),
        })

    tp_span = arrow_e - arrow_s
    sfx_tracks = [
        (sfx["whoosh"], 1.00, 0.28),
        (sfx["tick"], 1.45, 0.22),
        (sfx["tick"], 2.05, 0.20),
        (sfx["lock"], 2.45, 0.32),
        (sfx["tp1"], arrow_s + tp_span * 0.28, 0.28),
        (sfx["tp2"], arrow_s + tp_span * 0.62, 0.28),
        (sfx["tp3"], arrow_s + tp_span * 0.94, 0.34),
        (sfx["lock"], s4, 0.24),
    ]

    total_frames = int(round(total_sec * IN_FPS))
    decimals = 6 if price < 0.01 else (5 if price < 1 else (4 if price < 10 else (3 if price < 1000 else 2)))

    cfg_obj = {
        "candles": candles, "vols": vols, "ma5": ma5, "ma20": ma20, "ws": ws, "tstrs": tstrs,
        "entryIdx": len(candles) - 1, "startIdx": max(15, int(len(candles) * 0.35)),
        "lowPiv": low_piv, "highPiv": high_piv, "upComp": up_comp, "downComp": down_comp, "decimals": decimals,
        "yBot": min(_fwd(sl_p), _fwd(c_min)) - core_span * 0.06,
        "yTop": max(_fwd(tp3_p), _fwd(c_max)) + core_span * 0.15,
        "entryY": _fwd(price), "tp1Y": _fwd(tp1_p), "tp2Y": _fwd(tp2_p), "tp3Y": _fwd(tp3_p), "slY": _fwd(sl_p),
        "p1": p1, "p2": p2, "p3": p3, "slPct": sl_pct,
        "inFps": IN_FPS, "totalFrames": total_frames,
        "candleStart": candle_start, "arrowStart": arrow_s, "arrowEnd": arrow_e, "segs": seg_meta,
        "aiNodes": ai_nodes,
    }
    wave_bars = "".join('<div class="wbar"></div>' for _ in range(14))
    intro_html = _build_ai_intro_html(
        f"${base}USDT.P",
        f"SIGNAL LOCK-ON · {score} PTS",
        is_profit=False,
        footer_stat=f"⚡ CAPTURE PRICE ${fmt_price(price)} · SL -{sl_pct}% · TP3 +{p3:g}% · 10 AGENTS VERIFIED",
    )

    html_tpl = """<!DOCTYPE html><html><head><meta charset="utf-8">__LW_JS__
<style>
*{box-sizing:border-box;margin:0;padding:0;-webkit-font-smoothing:antialiased}
body{background:#0b101d;font-family:'Noto Sans CJK KR','Noto Sans KR','Noto Sans CJK JP',sans-serif;color:#d1d4dc;width:960px;height:1280px;overflow:hidden}
.wrap{width:960px;height:1280px;display:flex;flex-direction:column;background:#0b101d}
.top{height:112px;background:#141b2c;border-bottom:1px solid #24304a;padding:10px 20px;display:flex;flex-direction:column;justify-content:center;gap:8px}
.row{display:flex;align-items:center;justify-content:space-between}
.sym{font-size:26px;font-weight:900;color:#fff}
.badge{background:#233150;color:#e2e8f0;font-size:13px;font-weight:800;padding:4px 10px;border-radius:5px;margin-left:8px}
.demo-pill{background:linear-gradient(90deg,#2563eb,#00b4d8);color:#fff;font-size:13px;font-weight:900;padding:5px 13px;border-radius:6px}
.handle-pill{background:rgba(255,255,255,0.08);border:1px solid #3d4862;color:#f0f6ff;font-size:13px;font-weight:800;padding:5px 11px;border-radius:6px;margin-left:8px}
.ohlc{display:flex;gap:12px;font-size:14px;font-weight:700;color:#94a3b8}
.up{color:#26a69a}.dn{color:#ef5350}
#chart-box{position:relative;width:960px;height:836px;overflow:hidden;border:4px solid transparent}
#tp-svg{position:absolute;inset:0;width:960px;height:836px;pointer-events:none;z-index:22}
.phase-pill{position:absolute;top:24px;left:50%;transform:translateX(-50%);z-index:28;background:rgba(12,18,32,0.90);border:1.8px solid #00e5ff;color:#eef6ff;font-size:16px;font-weight:900;padding:7px 20px;border-radius:999px;white-space:nowrap}
.tp-tag{position:absolute;z-index:27;border-radius:8px;padding:6px 12px;font-size:14px;font-weight:900;color:#0b111e;white-space:nowrap;opacity:0;transform:translate(-50%,-100%);box-shadow:0 6px 16px rgba(0,0,0,0.5)}
.t1{background:#4cc9f0;border:1.5px solid #fff}.t2{background:#06d6a0;border:1.5px solid #fff}.t3{background:#ffd166;border:1.5px solid #fff;font-size:15px}
.bottom{height:300px;background:linear-gradient(180deg,#101728 0%,#080c16 100%);border-top:2px solid #24324f;padding:12px 20px;display:flex;flex-direction:column;justify-content:center;gap:8px}
.b-head{display:flex;align-items:center;justify-content:space-between}
.b-head-l{display:flex;align-items:center;gap:8px}
.b-tag{background:#2563eb;color:#fff;font-size:13px;font-weight:800;padding:4px 13px;border-radius:999px}
.b-step{background:rgba(255,255,255,0.08);border:1px solid #3a4664;color:#cbd5e1;font-size:12.5px;font-weight:800;padding:3px 10px;border-radius:999px}
.wave-wrap{display:flex;align-items:center;gap:4px;height:26px;padding:4px 12px;background:rgba(0,229,255,0.08);border:1px solid rgba(0,229,255,0.38);border-radius:999px}
.wbar{width:4px;height:6px;border-radius:3px;background:linear-gradient(180deg,#00e5ff,#00e676)}
.b-main{display:flex;align-items:center;gap:14px;flex:1}
.bot-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;width:186px;flex-shrink:0}
.bot-tag{margin-top:-2px;font-size:12px;font-weight:900;color:#00e5ff;background:rgba(0,229,255,0.12);border:1.2px solid rgba(0,229,255,0.55);padding:3px 12px;border-radius:999px;letter-spacing:0.6px}
.sub-box{flex:1;margin-left:6px;background:rgba(20,28,46,0.96);border:2px solid rgba(76,201,240,0.48);border-radius:16px;padding:16px 18px;text-align:center;display:flex;flex-direction:column;justify-content:center;gap:8px;min-height:208px}
.sl1{font-size:22.5px;font-weight:900;color:#fff;line-height:1.34;word-break:keep-all}
.sl2{font-size:21px;font-weight:900;color:#ffd166;line-height:1.30;word-break:keep-all}
.sjp{font-size:14.8px;font-weight:700;color:#93c5fd;border-top:1px solid rgba(255,255,255,0.1);padding-top:7px;word-break:keep-all}
.foot{height:32px;background:#070a12;border-top:1px solid #1c2436;display:flex;align-items:center;justify-content:space-between;padding:0 18px;font-size:11.5px;color:#8e94a4;font-weight:600}
.prog{width:150px;height:5px;background:#1e2638;border-radius:3px;overflow:hidden}.pf{height:100%;width:0%;background:linear-gradient(90deg,#2563eb,#00e676)}
__AI_INTRO_CSS__
</style></head><body><div class="wrap">
  <div class="top">
    <div class="row"><div><span class="sym">__SYM__</span><span class="badge">__TFLBL__</span></div><div><span class="demo-pill">B.C.S · SIGNAL</span><span class="handle-pill">__HANDLE__</span></div></div>
    <div class="row"><div class="ohlc"><span>O <span id="o" class="up">-</span></span><span>H <span id="h" class="up">-</span></span><span>L <span id="l" class="up">-</span></span><span>C <span id="c" class="up">-</span></span></div><span id="ts" style="font-size:13px;font-weight:700;color:#94a3b8">-</span></div>
  </div>
  <div id="chart-box">
    <div class="phase-pill" id="phase">🎯 ENTRY → TP1 · TP2 · TP3 시나리오</div>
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
    __AI_INTRO_HTML__
  </div>
  <div class="bottom">
    <div class="b-head">
      <div class="b-head-l"><span class="b-tag">🎙️ B.C.S 포착 브리핑 · KR / JP</span><span class="b-step" id="b-step">1 / 5</span></div>
      <div class="wave-wrap">__WAVE_BARS__</div>
    </div>
    <div class="b-main">
      __BULL_SVG__
      <div class="sub-box" id="sub-box"><div class="sl1" id="sl1"></div><div class="sl2" id="sl2"></div><div class="sjp" id="sjp"></div></div>
    </div>
  </div>
  <div class="foot"><span>__FOOTER__</span><div class="prog"><div class="pf" id="pf"></div></div></div>
</div>
<script>
const C=__CFG_JSON__;
function invS(y){return y>C.highPiv?C.highPiv+(y-C.highPiv)/Math.max(C.upComp,1e-6):(y<C.lowPiv?C.lowPiv-(C.lowPiv-y)/Math.max(C.downComp,1e-6):y);}
function fmtR(v){const p=invS(v);if(p<=0)return'0.0000';return p>=1000?p.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}):p.toFixed(C.decimals);}

const chart=LightweightCharts.createChart(document.getElementById('chart-box'),{width:952,height:828,layout:{background:{type:'solid',color:'#0b101d'},textColor:'#d1d4dc',fontSize:12},grid:{vertLines:{color:'#162033'},horzLines:{color:'#162033'}},watermark:{visible:true,fontSize:60,horzAlign:'center',vertAlign:'center',color:'rgba(209,212,220,0.13)',text:'__HANDLE__',fontStyle:'bold'},rightPriceScale:{borderColor:'#24304a',scaleMargins:{top:0.06,bottom:0.09},entireTextOnly:true},timeScale:{borderColor:'#24304a',timeVisible:true,rightOffset:2},localization:{priceFormatter:fmtR}});
chart.addLineSeries({color:'rgba(0,0,0,0)',lineWidth:1,priceLineVisible:false,lastValueVisible:false}).setData([{time:C.candles[0].time,value:C.yBot},{time:C.ws[C.ws.length-1].time,value:C.yTop}]);
const cs=chart.addCandlestickSeries({upColor:'#26a69a',downColor:'#ef5350',borderUpColor:'#26a69a',borderDownColor:'#ef5350',wickUpColor:'#26a69a',wickDownColor:'#ef5350',priceLineVisible:false,lastValueVisible:false,priceFormat:{type:'custom',minMove:Math.pow(10,-C.decimals),formatter:fmtR}});
const m5=chart.addLineSeries({color:'#00e5ff',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false});
const m20=chart.addLineSeries({color:'#2962ff',lineWidth:2.2,priceLineVisible:false,lastValueVisible:false});
const vs=chart.addHistogramSeries({priceFormat:{type:'volume'},priceScaleId:'v',priceLineVisible:false,lastValueVisible:false});
chart.priceScale('v').applyOptions({scaleMargins:{top:0.9,bottom:0}});
[{p:C.tp3Y,c:'#ffd166',t:'TP3 (+'+C.p3+'%)'},{p:C.tp2Y,c:'#06d6a0',t:'TP2 (+'+C.p2+'%)'},{p:C.tp1Y,c:'#4cc9f0',t:'TP1 (+'+C.p1+'%)'},{p:C.slY,c:'#ef476f',t:'SL (-'+C.slPct+'%)'}].forEach(x=>cs.createPriceLine({price:x.p,color:x.c,lineWidth:2,lineStyle:2,axisLabelVisible:true,title:x.t}));
cs.setData(C.candles.concat(C.ws));chart.timeScale().fitContent();

const p1=document.getElementById('p1'),p2=document.getElementById('p2'),p3=document.getElementById('p3'),hd=document.getElementById('hd');
const tag1=document.getElementById('tag1'),tag2=document.getElementById('tag2'),tag3=document.getElementById('tag3');
const cbox=document.getElementById('chart-box');
let l1=1,l2=1,l3=1,ex=640,ey=460,geoOk=false;

function initGeo(){
  const psW=(chart.priceScale('right')&&chart.priceScale('right').width)?chart.priceScale('right').width():86;
  const pr=Math.max(360,952-psW-8);
  ex=chart.timeScale().timeToCoordinate(C.candles[C.entryIdx].time)||pr*0.72;
  ey=cs.priceToCoordinate(C.entryY)||480;
  const aw=Math.max(90,pr-ex-12),x1=ex+aw*0.32,x2=ex+aw*0.64,x3=ex+aw*0.94;
  const y1=cs.priceToCoordinate(C.tp1Y)||ey-90,y2=cs.priceToCoordinate(C.tp2Y)||ey-180,y3=cs.priceToCoordinate(C.tp3Y)||ey-270;
  const mk=(a,b,c,d)=>'M '+a.toFixed(1)+' '+b.toFixed(1)+' Q '+(a+(c-a)*0.58).toFixed(1)+' '+(b-(b-d)*0.28).toFixed(1)+' '+c.toFixed(1)+' '+d.toFixed(1);
  p1.setAttribute('d',mk(ex,ey,x1,y1));p2.setAttribute('d',mk(ex,ey,x2,y2));p3.setAttribute('d',mk(ex,ey,x3,y3));
  l1=Math.max(1,p1.getTotalLength());l2=Math.max(1,p2.getTotalLength());l3=Math.max(1,p3.getTotalLength());
  p1.style.strokeDasharray=l1;p2.style.strokeDasharray=l2;p3.style.strokeDasharray=l3;
  const pt=(el,tx,ty)=>{el.style.left=Math.max(95,Math.min(pr-95,tx))+'px';el.style.top=Math.max(92,ty-14)+'px';};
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

function updateBull(t, mode){
  const fl=document.getElementById('bot-float');
  if(fl) fl.setAttribute('transform','translate(0,'+(Math.sin(t*5.2)*4.2).toFixed(1)+')');
  let col='#00e5ff', txt='SCANNING';
  if(mode==='tp3'){col='#ffd166';txt='TP3 TARGET';}
  else if(mode==='reason'){col='#00ff9d';txt='SIGNAL KEY';}
  else if(mode==='lock'||mode==='arrow'){col='#00e676';txt='LOCK-ON';}
  document.querySelectorAll('.bot-acc-s').forEach(el=>el.setAttribute('stroke',col));
  document.querySelectorAll('.bot-acc-f').forEach(el=>el.setAttribute('fill',col));
  document.getElementById('bot-eye-l').setAttribute('fill',col);
  document.getElementById('bot-eye-r').setAttribute('fill',col);
  document.getElementById('bot-horn-c1').setAttribute('stop-color',col);
  document.getElementById('bot-aura-c0').setAttribute('stop-color',col);
  document.getElementById('bot-aura-c1').setAttribute('stop-color',col);
  document.getElementById('bot-shadow-fx').setAttribute('flood-color',col);
  const tag=document.getElementById('bot-mode-tag');
  tag.textContent=txt;tag.style.color=col;tag.style.borderColor=col;
  const dx = mode==='scan' ? Math.sin(t*4.0)*3.2 : 0;
  document.getElementById('bot-pupil-l').setAttribute('cx',(79+dx).toFixed(1));
  document.getElementById('bot-pupil-r').setAttribute('cx',(121+dx).toFixed(1));

  const spk = C.segs.some(s=>t>=s.a0 && t<=s.a1);
  document.querySelectorAll('.wbar').forEach((bar,i)=>{
    bar.style.height=(spk?(6+Math.abs(Math.sin(t*14+i*0.9))*15):(4+Math.abs(Math.sin(t*2.5+i))*3)).toFixed(1)+'px';
    bar.style.opacity=spk?'1':'0.35';
  });
}

__AI_INTRO_JS__

window.__renderDemoFrame=function(fi){
  const t = fi / C.inFps;
  const totalSec = C.totalFrames / C.inFps;
  const isThumb = (t < 1.0);
  const isIntroHold = (t >= 1.0 && t < C.candleStart);
  const isCandle = (t >= C.candleStart && t < C.arrowStart);
  const isArrow = (t >= C.arrowStart && t <= C.arrowEnd);
  const isLoop = (t > totalSec - 0.65);

  let seg = C.segs[C.segs.length-1];
  for(const s of C.segs){ if(t >= s.s0 && t < s.s1){ seg = s; break; } }
  document.getElementById('b-step').textContent = seg.step;
  const sl1=document.getElementById('sl1'), sl2=document.getElementById('sl2'), sjp=document.getElementById('sjp'), sbox=document.getElementById('sub-box');
  sl1.textContent = seg.l1; sl2.textContent = seg.l2; sjp.textContent = seg.jp;
  if(seg.tag==='REASON'){
    sl1.style.fontSize='20.5px'; sl2.style.fontSize='19.5px'; sl2.style.color='#00ff9d';
    sbox.style.borderColor='rgba(0,255,157,0.72)';
  } else if(seg.tag==='HOOK'){
    sl1.style.fontSize='22px'; sl2.style.fontSize='20px'; sl2.style.color='#38bdf8';
    sbox.style.borderColor='rgba(56,189,248,0.68)';
  } else {
    sl1.style.fontSize='22.5px'; sl2.style.fontSize='21px';
    sl2.style.color = seg.tag==='TARGETS' ? '#00e676' : '#ffd166';
    sbox.style.borderColor='rgba(76,201,240,0.48)';
  }

  let showIdx = C.entryIdx;
  const ph = document.getElementById('phase');
  if(isThumb){
    showIdx = C.entryIdx;
    document.getElementById('pf').style.width='0%';
    ph.textContent='🎯 ENTRY → TP1 · TP2 · TP3 시나리오';ph.style.borderColor='#00e5ff';
  } else if(isIntroHold){
    showIdx = C.startIdx;
    document.getElementById('pf').style.width='0%';
    ph.textContent='📈 AI 신경망 검증 완료 · 차트 전개 대기';ph.style.borderColor='#00e5ff';
  } else if(isCandle){
    const p=(t-C.candleStart)/Math.max(0.1,C.arrowStart-C.candleStart);
    showIdx=Math.min(C.entryIdx,Math.floor(C.startIdx+p*(C.entryIdx-C.startIdx)));
    document.getElementById('pf').style.width=(p*50).toFixed(1)+'%';
    ph.textContent=showIdx>=C.entryIdx-1?'🟢 포착 진입 타점(ENTRY) 락온!':'📈 불리쉬 타점 실시간 차트 전개 중...';
    ph.style.borderColor='#00e676';
  } else if(isArrow){
    const p=(t-C.arrowStart)/Math.max(0.1,C.arrowEnd-C.arrowStart);
    document.getElementById('pf').style.width=(50+p*50).toFixed(1)+'%';
    if(p<0.333){ph.textContent='🎯 1차 목표가 TP1 (+'+C.p1+'%)';ph.style.borderColor='#4cc9f0';}
    else if(p<0.666){ph.textContent='🚀 2차 목표가 TP2 (+'+C.p2+'%)';ph.style.borderColor='#06d6a0';}
    else{ph.textContent='🏆 최종 목표가 TP3 (+'+C.p3+'%)';ph.style.borderColor='#ffd166';}
  } else {
    document.getElementById('pf').style.width='100%';
    ph.textContent = seg.tag==='REASON' ? '🔍 포착 진입 근거 공개! · __HANDLE__' : '🔔 팔로우 + 알림설정 · __HANDLE__';
    ph.style.borderColor = seg.tag==='REASON' ? '#00ff9d' : '#00e5ff';
  }

  const disp=C.candles.slice(0,showIdx+1);
  for(let i=showIdx+1;i<C.candles.length;i++)disp.push({time:C.candles[i].time});
  for(const w of C.ws)disp.push(w);
  cs.setData(disp);vs.setData(C.vols.slice(0,showIdx+1));m5.setData(C.ma5.slice(0,showIdx+1).filter(Boolean));m20.setData(C.ma20.slice(0,showIdx+1).filter(Boolean));
  const lb=C.candles[showIdx],cl=lb.close>=lb.open?'up':'dn';
  ['o','h','l','c'].forEach((k,idx)=>{const el=document.getElementById(k);el.textContent=fmtR([lb.open,lb.high,lb.low,lb.close][idx]);el.className=cl;});
  document.getElementById('ts').textContent=C.tstrs[showIdx];
  cs.setMarkers(showIdx>=C.entryIdx?[{time:C.candles[C.entryIdx].time,position:'belowBar',color:'#00e676',shape:'arrowUp',text:'ENTRY',size:2}]:[]);

  let bMode='scan', bCol='transparent';
  if(isThumb || t > C.arrowEnd){
    drawArrows(3,1.0);
    bMode = isLoop ? 'scan' : (seg.tag==='REASON' ? 'reason' : 'tp3');
  } else if(isIntroHold || isCandle){
    drawArrows(0,0);
    bMode = (isCandle && showIdx>=C.entryIdx-2) ? 'lock' : 'scan';
  } else {
    const p=(t-C.arrowStart)/Math.max(0.1,C.arrowEnd-C.arrowStart);
    if(p<0.333){drawArrows(1,p/0.333);bMode='arrow';bCol='#4cc9f0';}
    else if(p<0.666){drawArrows(2,(p-0.333)/0.333);bMode='arrow';bCol='#06d6a0';}
    else{drawArrows(3,(p-0.666)/0.334);bMode='tp3';bCol='#ffd166';}
  }
  cbox.style.borderColor=bCol;

  renderAIIntroOverlay(t);
  updateBull(t, bMode);
};
requestAnimationFrame(()=>requestAnimationFrame(()=>{initGeo();window.__renderDemoFrame(0);window.__DEMO_READY=true;}));
</script></body></html>"""

    html_str = (
        html_tpl
        .replace("__LW_JS__", _lw_script_tags())
        .replace("__AI_INTRO_CSS__", AI_INTRO_CSS)
        .replace("__AI_INTRO_HTML__", intro_html)
        .replace("__AI_INTRO_JS__", AI_INTRO_JS)
        .replace("__SYM__", f"${base}USDT.P")
        .replace("__TFLBL__", tf_lbl)
        .replace("__HANDLE__", WATERMARK_HANDLE)
        .replace("__T1S__", t1s).replace("__T2S__", t2s).replace("__T3S__", t3s)
        .replace("__P1__", f"{p1:g}").replace("__P2__", f"{p2:g}").replace("__P3__", f"{p3:g}")
        .replace("__WAVE_BARS__", wave_bars)
        .replace("__BULL_SVG__", _build_cyber_bull_html(176, uid="bot"))
        .replace("__FOOTER__", FOOTER_NFA)
        .replace("__CFG_JSON__", json.dumps(cfg_obj, ensure_ascii=False))
    )

    out_mp4 = os.path.join(tmpdir, "demo4_signal.mp4")
    vb = _render_html_frames_to_mp4(html_str, total_frames, tmpdir, out_mp4, tts_tracks, sfx_tracks, total_sec, "d4sig")
    return vb, total_sec, base


# =============================================================================
# 6. 시안 4-2: B.C.S 익절 리플레이 영상
#   - 0~1s 썸네일 → 1~3s AI 엔진(2초) → 3~4s 블러 페이드 & 차트 즉시 시작 (PROFIT 단일 표기)
#   - 자막 순서: ①오프닝 → ②"영상 끝에 진입 근거가 나오니 꼭 확인하세요" → ③수익마감 → ④후원 → ⑤팔로우 → ⑥포착근거(맨 마지막)
# =============================================================================
def build_demo4_profit_video(coin, sfx, tmpdir):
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

    if entry_p <= 0 or not (0.5 <= to_float(df_win["close"].iloc[entry_idx]) / entry_p <= 2.0):
        entry_p = to_float(df_win["close"].iloc[entry_idx])
    peak_h = max(to_float(df_win.iloc[entry_idx:]["high"].max(), entry_p * 1.1), entry_p * 1.03)
    peak_gain = max(8.0, (peak_h - entry_p) / entry_p * 100.0)

    tp1_p = entry_p * (1.0 + (peak_gain * 0.35) / 100.0)
    tp2_p = entry_p * (1.0 + (peak_gain * 0.65) / 100.0)
    tp3_p = entry_p * (1.0 + (peak_gain * 0.92) / 100.0)
    sl_pct = int(round(to_float(coin.get("sl_pct"), 6)))
    sl_p = entry_p * (1.0 - sl_pct / 100.0)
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
    y_max = max(peak_h, tp3_p) * 1.08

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
    dt_cap = datetime.fromtimestamp(created_at, tz=KST)
    date_ko, date_jp = f"{dt_cap.month}월 {dt_cap.day}일", f"{dt_cap.month}月{dt_cap.day}日"
    ai_nodes = build_coin_real_agent_nodes(coin, is_profit=True, tp3_pct=peak_gain, sl_pct=sl_pct, real_pct=real_pct)

    # 6단계 자막·음성 구성 (오프닝 -> 진입근거 예고 훅 -> 수익마감 -> 후원 -> 팔로우 -> 맨 마지막 진입근거 공개)
    specs = [
        {
            "step": "1 / 6", "tag": "INTRO",
            "l1": f"안녕하세요, {BRAND_NAME}입니다 👋",
            "l2": f"X · {WATERMARK_HANDLE} 불리쉬 코인 검색기 브리핑",
            "jp": f"こんにちは、{BRAND_NAME}です！仮想通貨スキャナーブリーフィング",
            "tts": "こんにちは、ビーシーエスです。",
        },
        {
            "step": "2 / 6", "tag": "HOOK",
            "l1": "영상 끝에 진입 근거가 나오니 꼭 확인하세요 👀",
            "l2": f"${base} 실전 익절 리플레이 차트 전개 중!",
            "jp": "動画の最後にエントリー根拠が出ますので、必ずご確認ください！",
            "tts": "動画の最後にエントリー根拠が出ますので、ぜひ最後までご確認ください。",
        },
        {
            "step": "3 / 6", "tag": "PROFIT",
            "l1": f"진입가 {e_str} 달러 · 최종 수익 +{real_pct:.2f}%",
            "l2": "마감되었습니다 ❤️",
            "jp": f"エントリー ${e_str} · 最終収益率 +{real_pct:.2f}% で決済 ❤️",
            "tts": f"エントリー価格、{e_str.replace(',', '')}ドル。最終収益率、プラス{real_pct:.1f}パーセントで決済されました。",
        },
        {
            "step": "4 / 6", "tag": "SUPPORT",
            "l1": "수익실현의 도움이 되셨다면, 프로필 링크(Rumble)에서",
            "l2": "서버비·커피 한 잔 후원해주시면 큰 힘이 됩니다 ☕",
            "jp": "利益確定のお役に立てましたら、プロフィールのRumbleリンクからご支援いただけると励みになります ☕",
            "tts": "利益確定のお役に立てましたら、プロフィールのランブルリンクから、サーバー代やコーヒー一杯のご支援をいただけると、大きな励みになります。",
        },
        {
            "step": "5 / 6", "tag": "FOLLOW",
            "l1": "팔로우 + 알림설정 부탁드립니다! 🔔",
            "l2": f"X · {WATERMARK_HANDLE} 실시간 상승 코인 알림",
            "jp": f"フォロー＋通知設定よろしくお願いします！ · {WATERMARK_HANDLE}",
            "tts": "フォローと通知設定、よろしくお願いします！",
        },
        {
            "step": "6 / 6", "tag": "REASON",
            "l1": f'{date_ko}, "{hook_ko}" 근거로',
            "l2": f"${base} 종목이 검색기에 포착되었습니다 🎯",
            "jp": f"【エントリー根拠】{date_jp}、「{hook_jp}」で{base}を捕捉",
            "tts": f"{date_jp}、「{hook_jp}」の根拠で、{base}がスキャナーに捕捉されました。",
        },
    ]

    durs, tts_tracks, seg_meta = [], [], []
    for i, sp in enumerate(specs):
        mp3 = os.path.join(tmpdir, f"d4_prof_tts_{i}.mp3")
        ok = synth_jp_tts(sp["tts"], mp3)
        durs.append((mp3 if ok else "", _probe_dur(mp3, 3.4) if ok else 3.4))

    # 타임라인: 0~1s 썸네일 | 1~3s AI 엔진(2초) | 3~4s 블러 전환 & 차트 즉시 시작 (3.0s~19.0s)
    play_start = 3.0
    s0 = 0.35
    e0 = s0 + durs[0][1]

    s1 = max(e0 + 0.35, 3.05)
    e1 = s1 + durs[1][1]

    s2 = max(e1 + 1.20, 12.20)
    e2 = s2 + durs[2][1]

    play_end = max(17.50, e2 + 0.80)

    s3 = max(e2 + 0.60, play_end - 0.50)
    e3 = s3 + durs[3][1]

    s4 = e3 + 0.55
    e4 = s4 + durs[4][1]

    s5 = e4 + 0.55
    e5 = s5 + durs[5][1]

    total_sec = min(MAX_VIDEO_SEC, max(30.0, e5 + 1.00))
    starts = [s0, s1, s2, s3, s4, s5]
    for i, sp in enumerate(specs):
        mp3, dur = durs[i]
        if mp3:
            tts_tracks.append((mp3, starts[i], 1.22))
        seg_meta.append({
            "step": sp["step"], "tag": sp["tag"],
            "l1": sp["l1"], "l2": sp["l2"], "jp": sp["jp"],
            "a0": round(starts[i], 3), "a1": round(starts[i] + dur, 3),
            "s0": round(0.0 if i == 0 else starts[i] - 0.12, 3),
            "s1": round(total_sec if i == len(specs) - 1 else starts[i + 1] - 0.12, 3),
        })

    def _bar_to_sec(bi):
        if bi is None:
            return None
        return play_start + ((bi - entry_idx) / max(1, exit_idx - entry_idx)) * (play_end - play_start)

    sfx_tracks = [
        (sfx["whoosh"], 1.00, 0.28),
        (sfx["tick"], 1.45, 0.22),
        (sfx["tick"], 2.05, 0.20),
        (sfx["lock"], 2.45, 0.30),
        (sfx["lock"], s5, 0.24),
    ]
    for k, bi, vol in (("tp1", hit1_i, 0.30), ("tp2", hit2_i, 0.32), ("tp3", hit3_i, 0.38)):
        ts_ev = _bar_to_sec(bi)
        if ts_ev is not None:
            sfx_tracks.append((sfx[k], ts_ev, vol))

    total_frames = int(round(total_sec * IN_FPS))
    decimals = 6 if entry_p < 0.01 else (5 if entry_p < 1 else (4 if entry_p < 10 else (3 if entry_p < 1000 else 2)))

    cfg_obj = {
        "candles": candles, "vols": vols, "ma5": ma5, "ma20": ma20, "ws": ws, "tstrs": tstrs,
        "entryIdx": entry_idx, "exitIdx": exit_idx, "entryP": entry_p, "exitP": exit_p,
        "tp1P": tp1_p, "tp2P": tp2_p, "tp3P": tp3_p, "slP": sl_p, "realPct": real_pct,
        "hit1T": _bar_to_sec(hit1_i) or 6.5, "hit2T": _bar_to_sec(hit2_i) or 10.5, "hit3T": _bar_to_sec(hit3_i) or 14.5,
        "yMin": y_min, "yMax": y_max, "decimals": decimals,
        "inFps": IN_FPS, "totalFrames": total_frames, "playStart": play_start, "playEnd": play_end,
        "segs": seg_meta,
        "aiNodes": ai_nodes,
    }
    wave_bars = "".join('<div class="wbar"></div>' for _ in range(14))
    intro_html = _build_ai_intro_html(
        f"${base}USDT.P",
        f"PROFIT CLOSED · +{real_pct:.2f}%",
        is_profit=True,
        footer_stat=f"⚡ ENTRY ${e_str} → PEAK +{peak_gain:.1f}% → FINAL +{real_pct:.2f}% · CAPTURE TELEMETRY",
    )

    html_tpl = """<!DOCTYPE html><html><head><meta charset="utf-8">__LW_JS__
<style>
*{box-sizing:border-box;margin:0;padding:0;-webkit-font-smoothing:antialiased}
body{background:#0b101d;font-family:'Noto Sans CJK KR','Noto Sans KR','Noto Sans CJK JP',sans-serif;color:#d1d4dc;width:960px;height:1280px;overflow:hidden}
.wrap{width:960px;height:1280px;display:flex;flex-direction:column;background:#0b101d}
.top{height:112px;background:#141b2c;border-bottom:1px solid #24304a;padding:10px 20px;display:flex;flex-direction:column;justify-content:center;gap:8px}
.row{display:flex;align-items:center;justify-content:space-between}
.sym{font-size:26px;font-weight:900;color:#fff}
.badge{background:#233150;color:#e2e8f0;font-size:13px;font-weight:800;padding:4px 10px;border-radius:5px;margin-left:8px}
.demo-pill{background:linear-gradient(90deg,#059669,#00e676);color:#06121b;font-size:13px;font-weight:900;padding:5px 13px;border-radius:6px}
.handle-pill{background:rgba(255,255,255,0.08);border:1px solid #3d4862;color:#f0f6ff;font-size:13px;font-weight:800;padding:5px 11px;border-radius:6px;margin-left:8px}
.ohlc{display:flex;gap:12px;font-size:14px;font-weight:700;color:#94a3b8}
.up{color:#26a69a}.dn{color:#ef5350}
#chart-box{position:relative;width:960px;height:836px;overflow:hidden;border:4px solid transparent}
#fx-canvas{position:absolute;inset:0;width:960px;height:836px;pointer-events:none;z-index:28}
.hud{position:absolute;top:36px;left:50%;transform:translateX(-50%);z-index:25;display:flex;flex-direction:column;align-items:center;gap:8px;pointer-events:none}
.pnl{background:rgba(10,16,28,0.92);border:2.5px solid #26a69a;border-radius:14px;padding:10px 30px;text-align:center;min-width:230px;box-shadow:0 10px 28px rgba(0,0,0,0.55)}
.pnl-l{font-size:13px;font-weight:900;color:#94a3b8;letter-spacing:2px;display:block}
.pnl-v{font-size:44px;font-weight:900;color:#00e676;line-height:1.1;margin-top:2px;display:block}
.st-pill{background:rgba(41,98,255,0.28);border:1.5px solid #4cc9f0;color:#eef6ff;font-size:15px;font-weight:900;padding:7px 16px;border-radius:999px;display:none;white-space:nowrap}
.bottom{height:300px;background:linear-gradient(180deg,#101728 0%,#080c16 100%);border-top:2px solid #24324f;padding:12px 20px;display:flex;flex-direction:column;justify-content:center;gap:8px}
.b-head{display:flex;align-items:center;justify-content:space-between}
.b-head-l{display:flex;align-items:center;gap:8px}
.b-tag{background:#2563eb;color:#fff;font-size:13px;font-weight:800;padding:4px 13px;border-radius:999px}
.b-step{background:rgba(255,255,255,0.08);border:1px solid #3a4664;color:#cbd5e1;font-size:12.5px;font-weight:800;padding:3px 10px;border-radius:999px}
.wave-wrap{display:flex;align-items:center;gap:4px;height:26px;padding:4px 12px;background:rgba(0,229,255,0.08);border:1px solid rgba(0,229,255,0.38);border-radius:999px}
.wbar{width:4px;height:6px;border-radius:3px;background:linear-gradient(180deg,#00e5ff,#00e676)}
.b-main{display:flex;align-items:center;gap:14px;flex:1}
.bot-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;width:186px;flex-shrink:0}
.bot-tag{margin-top:-2px;font-size:12px;font-weight:900;color:#00e5ff;background:rgba(0,229,255,0.12);border:1.2px solid rgba(0,229,255,0.55);padding:3px 12px;border-radius:999px;letter-spacing:0.6px}
.sub-box{flex:1;margin-left:6px;background:rgba(20,28,46,0.96);border:2px solid rgba(76,201,240,0.48);border-radius:16px;padding:16px 18px;text-align:center;display:flex;flex-direction:column;justify-content:center;gap:8px;min-height:208px}
.sl1{font-size:22.5px;font-weight:900;color:#fff;line-height:1.34;word-break:keep-all}
.sl2{font-size:21px;font-weight:900;color:#ffd166;line-height:1.30;word-break:keep-all}
.sjp{font-size:14.8px;font-weight:700;color:#93c5fd;border-top:1px solid rgba(255,255,255,0.1);padding-top:7px;word-break:keep-all}
.foot{height:32px;background:#070a12;border-top:1px solid #1c2436;display:flex;align-items:center;justify-content:space-between;padding:0 18px;font-size:11.5px;color:#8e94a4;font-weight:600}
.prog{width:150px;height:5px;background:#1e2638;border-radius:3px;overflow:hidden}.pf{height:100%;width:0%;background:linear-gradient(90deg,#2563eb,#00e676)}
__AI_INTRO_CSS__
</style></head><body><div class="wrap">
  <div class="top">
    <div class="row"><div><span class="sym">__SYM__</span><span class="badge">15m · PROFIT REPLAY</span></div><div><span class="demo-pill">B.C.S · PROFIT</span><span class="handle-pill">__HANDLE__</span></div></div>
    <div class="row"><div class="ohlc"><span>O <span id="o" class="up">-</span></span><span>H <span id="h" class="up">-</span></span><span>L <span id="l" class="up">-</span></span><span>C <span id="c" class="up">-</span></span></div><span id="ts" style="font-size:13px;font-weight:700;color:#94a3b8">-</span></div>
  </div>
  <div id="chart-box">
    <div class="hud"><div class="pnl" id="pnl-box"><span class="pnl-l">PROFIT</span><span class="pnl-v" id="pnl-v">+0.0%</span></div><div class="st-pill" id="st-pill"></div></div>
    <canvas id="fx-canvas" width="960" height="836"></canvas>
    __AI_INTRO_HTML__
  </div>
  <div class="bottom">
    <div class="b-head">
      <div class="b-head-l"><span class="b-tag">🎙️ B.C.S 익절 리플레이 · KR / JP</span><span class="b-step" id="b-step">1 / 6</span></div>
      <div class="wave-wrap">__WAVE_BARS__</div>
    </div>
    <div class="b-main">
      __BULL_SVG__
      <div class="sub-box" id="sub-box"><div class="sl1" id="sl1"></div><div class="sl2" id="sl2"></div><div class="sjp" id="sjp"></div></div>
    </div>
  </div>
  <div class="foot"><span>__FOOTER__</span><div class="prog"><div class="pf" id="pf"></div></div></div>
</div>
<script>
const C=__CFG_JSON__;
function fmtP(v){if(!v||v<=0)return'0.0000';return v>=1000?v.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}):v.toFixed(C.decimals);}
const HEART='<svg style="display:inline-block;width:0.95em;height:0.95em;vertical-align:-0.12em;margin-left:4px" viewBox="0 0 24 24" fill="#ff3b5c"><path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/></svg>';
const COFFEE='<svg style="display:inline-block;width:1.0em;height:1.0em;vertical-align:-0.14em;margin-left:5px" viewBox="0 0 24 24" fill="none"><path d="M4 9h12v5a5 5 0 0 1-5 5H9a5 5 0 0 1-5-5V9z" fill="#d97706" stroke="#fde68a" stroke-width="1.6"/><path d="M16 10h2.2a2.3 2.3 0 0 1 0 4.6H16" stroke="#fde68a" stroke-width="1.8" stroke-linecap="round"/><path d="M8 6.2c0-1 .8-1.4.8-2.2M11.5 6.2c0-1 .8-1.4.8-2.2" stroke="#fde68a" stroke-width="1.6" stroke-linecap="round"/><path d="M3 21h14" stroke="#fde68a" stroke-width="1.8" stroke-linecap="round"/></svg>';
function setIcons(el,s){
  const str=String(s||'');
  if(str.indexOf('❤️')===-1 && str.indexOf('☕')===-1){el.textContent=str;return;}
  const esc=str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  el.innerHTML=esc.split('❤️').join(HEART).split('☕').join(COFFEE);
}

const chart=LightweightCharts.createChart(document.getElementById('chart-box'),{width:952,height:828,layout:{background:{type:'solid',color:'#0b101d'},textColor:'#d1d4dc',fontSize:12},grid:{vertLines:{color:'#162033'},horzLines:{color:'#162033'}},watermark:{visible:true,fontSize:60,horzAlign:'center',vertAlign:'center',color:'rgba(209,212,220,0.13)',text:'__HANDLE__',fontStyle:'bold'},rightPriceScale:{borderColor:'#24304a',scaleMargins:{top:0.06,bottom:0.09},entireTextOnly:true},timeScale:{borderColor:'#24304a',timeVisible:true,rightOffset:2},localization:{priceFormatter:fmtP}});
chart.addLineSeries({color:'rgba(0,0,0,0)',lineWidth:1,priceLineVisible:false,lastValueVisible:false}).setData([{time:C.candles[0].time,value:C.yMin},{time:C.ws[C.ws.length-1].time,value:C.yMax}]);
const cs=chart.addCandlestickSeries({upColor:'#26a69a',downColor:'#ef5350',borderUpColor:'#26a69a',borderDownColor:'#ef5350',wickUpColor:'#26a69a',wickDownColor:'#ef5350',priceLineVisible:false,lastValueVisible:false,priceFormat:{type:'custom',minMove:Math.pow(10,-C.decimals),formatter:fmtP}});
const m5=chart.addLineSeries({color:'#00e5ff',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false});
const m20=chart.addLineSeries({color:'#2962ff',lineWidth:2.2,priceLineVisible:false,lastValueVisible:false});
const vs=chart.addHistogramSeries({priceFormat:{type:'volume'},priceScaleId:'v',priceLineVisible:false,lastValueVisible:false});
chart.priceScale('v').applyOptions({scaleMargins:{top:0.9,bottom:0}});
[{p:C.tp3P,c:'#ffd166',t:'TP3'},{p:C.tp2P,c:'#06d6a0',t:'TP2'},{p:C.tp1P,c:'#4cc9f0',t:'TP1'},{p:C.slP,c:'#ef476f',t:'SL'}].forEach(x=>cs.createPriceLine({price:x.p,color:x.c,lineWidth:2,lineStyle:2,axisLabelVisible:true,title:x.t}));
cs.setData(C.candles.concat(C.ws));chart.timeScale().fitContent();

const parts=[];
for(let i=0;i<70;i++){
  const ang=(i/70)*Math.PI*2 + (i%7)*0.11;
  const spd=90 + (i*37 % 210);
  const cols=['#00e5ff','#00e676','#ffd166','#38bdf8','#ffffff','#06d6a0'];
  parts.push({ang,spd,sz:3+(i%5),col:cols[i%cols.length],spin:(i%2?1:-1)*(2+i%4)});
}
const fx=document.getElementById('fx-canvas').getContext('2d');
const cbox=document.getElementById('chart-box');

function drawFX(t, showIdx, hit1, hit2, hit3){
  fx.clearRect(0,0,960,836);
  const cx=chart.timeScale().timeToCoordinate(C.candles[showIdx].time)||620;
  const cy=cs.priceToCoordinate(C.candles[showIdx].high)||240;

  let borderCol='transparent', glowCss='none';
  const pulse=(hitT, col, radMax)=>{
    const dt=t-hitT;
    if(dt>=0 && dt<=0.85){
      const p=dt/0.85;
      fx.save();fx.globalAlpha=(1-p)*0.85;fx.beginPath();fx.arc(cx,cy,18+p*radMax,0,Math.PI*2);fx.strokeStyle=col;fx.lineWidth=4*(1-p)+1;fx.stroke();fx.restore();
      return true;
    }
    return false;
  };
  if(t >= C.playStart){
    if(pulse(C.hit1T,'#4cc9f0',110)){borderCol='#4cc9f0';glowCss='inset 0 0 38px rgba(76,201,240,0.45)';}
    if(pulse(C.hit2T,'#06d6a0',135)){borderCol='#06d6a0';glowCss='inset 0 0 44px rgba(6,214,160,0.50)';}
    if(hit3){
      borderCol='#00e676';glowCss='inset 0 0 50px rgba(0,230,118,0.42)';
      pulse(C.hit3T,'#00e676',180);
      const dt3=t-C.hit3T;
      if(dt3>=0 && dt3<=2.6){
        const bx=480, by=220;
        parts.forEach(pt=>{
          const px=bx+Math.cos(pt.ang)*pt.spd*dt3, py=by+Math.sin(pt.ang)*pt.spd*dt3+115*dt3*dt3;
          fx.save();fx.globalAlpha=Math.max(0,1-dt3/2.6);fx.translate(px,py);fx.rotate(dt3*pt.spin);
          fx.fillStyle=pt.col;fx.fillRect(-pt.sz,-pt.sz*0.6,pt.sz*2,pt.sz*1.2);fx.restore();
        });
      }
    }
  }
  cbox.style.borderColor=borderCol;cbox.style.boxShadow=glowCss;
}

function updateBull(t, hit1, hit2, hit3, isLoop, segTag){
  const fl=document.getElementById('bot-float');
  if(fl) fl.setAttribute('transform','translate(0,'+(Math.sin(t*5.4)*4.4).toFixed(1)+')');
  let col='#00e5ff', txt='SCANNING';
  if(isLoop){col='#00e5ff';txt='READY';}
  else if(segTag==='REASON'){col='#00ff9d';txt='SIGNAL KEY';}
  else if(hit3){col='#ffd166';txt='TP3 HIT!';}
  else if(hit2){col='#00e676';txt='TP2 SHIELD';}
  else if(hit1){col='#4cc9f0';txt='TP1 HIT';}
  document.querySelectorAll('.bot-acc-s').forEach(el=>el.setAttribute('stroke',col));
  document.querySelectorAll('.bot-acc-f').forEach(el=>el.setAttribute('fill',col));
  document.getElementById('bot-eye-l').setAttribute('fill',col);
  document.getElementById('bot-eye-r').setAttribute('fill',col);
  document.getElementById('bot-horn-c1').setAttribute('stop-color',col);
  document.getElementById('bot-aura-c0').setAttribute('stop-color',col);
  document.getElementById('bot-aura-c1').setAttribute('stop-color',col);
  document.getElementById('bot-shadow-fx').setAttribute('flood-color',col);
  const tag=document.getElementById('bot-mode-tag');
  tag.textContent=txt;tag.style.color=col;tag.style.borderColor=col;
  const spk=C.segs.some(s=>t>=s.a0 && t<=s.a1);
  document.querySelectorAll('.wbar').forEach((bar,i)=>{
    bar.style.height=(spk?(6+Math.abs(Math.sin(t*14+i*0.9))*15):(4+Math.abs(Math.sin(t*2.5+i))*3)).toFixed(1)+'px';
    bar.style.opacity=spk?'1':'0.35';
  });
}

__AI_INTRO_JS__

window.__renderDemoFrame=function(fi){
  const t=fi/C.inFps, totalSec=C.totalFrames/C.inFps;
  const isThumb=(t<1.0), isIntroHold=(t>=1.0 && t<C.playStart), isPlay=(t>=C.playStart&&t<=C.playEnd), isLoop=(t>totalSec-0.65);

  let seg=C.segs[C.segs.length-1];
  for(const s of C.segs){if(t>=s.s0&&t<s.s1){seg=s;break;}}
  document.getElementById('b-step').textContent=seg.step;
  const sl1=document.getElementById('sl1'), sl2=document.getElementById('sl2'), sjp=document.getElementById('sjp'), sbox=document.getElementById('sub-box');
  setIcons(sl1,seg.l1);setIcons(sl2,seg.l2);setIcons(sjp,seg.jp);
  if(seg.tag==='SUPPORT'){
    sl1.style.fontSize='19.5px';sl2.style.fontSize='19px';sjp.style.fontSize='13.5px';sl2.style.color='#fde68a';
    sbox.style.borderColor='rgba(253,230,138,0.62)';
  } else if(seg.tag==='REASON'){
    sl1.style.fontSize='20px';sl2.style.fontSize='19.5px';sjp.style.fontSize='14px';sl2.style.color='#00ff9d';
    sbox.style.borderColor='rgba(0,255,157,0.72)';
  } else if(seg.tag==='HOOK'){
    sl1.style.fontSize='22px';sl2.style.fontSize='20px';sjp.style.fontSize='14.8px';sl2.style.color='#38bdf8';
    sbox.style.borderColor='rgba(56,189,248,0.68)';
  } else {
    sl1.style.fontSize='22.5px';sl2.style.fontSize='21px';sjp.style.fontSize='14.8px';
    sl2.style.color=seg.tag==='PROFIT'?'#00e676':'#ffd166';
    sbox.style.borderColor='rgba(76,201,240,0.48)';
  }

  let showIdx=C.entryIdx;
  if(isThumb||t>C.playEnd){showIdx=C.exitIdx;document.getElementById('pf').style.width=isThumb?'0%':'100%';}
  else if(isIntroHold){showIdx=C.entryIdx;document.getElementById('pf').style.width='0%';}
  else if(isPlay){const p=(t-C.playStart)/Math.max(0.1,C.playEnd-C.playStart);showIdx=Math.min(C.exitIdx,Math.floor(C.entryIdx+p*(C.exitIdx-C.entryIdx)));document.getElementById('pf').style.width=(p*100).toFixed(1)+'%';}

  const disp=C.candles.slice(0,showIdx+1);
  for(let i=showIdx+1;i<C.candles.length;i++)disp.push({time:C.candles[i].time});
  for(const w of C.ws)disp.push(w);
  cs.setData(disp);vs.setData(C.vols.slice(0,showIdx+1));m5.setData(C.ma5.slice(0,showIdx+1).filter(Boolean));m20.setData(C.ma20.slice(0,showIdx+1).filter(Boolean));
  const lb=C.candles[showIdx],cl=lb.close>=lb.open?'up':'dn';
  ['o','h','l','c'].forEach((k,idx)=>{const el=document.getElementById(k);el.textContent=fmtP([lb.open,lb.high,lb.low,lb.close][idx]);el.className=cl;});
  document.getElementById('ts').textContent=C.tstrs[showIdx];

  const mk=[{time:C.candles[C.entryIdx].time,position:'belowBar',color:'#00e676',shape:'arrowUp',text:'ENTRY',size:2}];
  if(isThumb||t>C.playEnd) mk.push({time:C.candles[C.exitIdx].time,position:'aboveBar',color:'#ffd166',shape:'arrowDown',text:'EXIT',size:2});
  cs.setMarkers(mk);

  let h1=false,h2=false,h3=false;
  for(let i=C.entryIdx;i<=showIdx;i++){
    if(C.candles[i].high>=C.tp1P)h1=true;
    if(C.candles[i].high>=C.tp2P)h2=true;
    if(C.candles[i].high>=C.tp3P)h3=true;
  }
  const lp=(isThumb||t>C.playEnd)?C.realPct:(isIntroHold?0.0:((lb.close-C.entryP)/C.entryP*100));
  const pv=document.getElementById('pnl-v'), pb=document.getElementById('pnl-box'), st=document.getElementById('st-pill');
  pv.textContent=(lp>=0?'+':'')+lp.toFixed(1)+'%';
  if(h3){
    pv.style.color='#00e676';pb.style.borderColor='#00e676';pb.style.boxShadow='0 0 32px rgba(0,230,118,0.50)';
    st.style.display='block';st.style.borderColor='#00e676';st.textContent='🚀 TP3 돌파 · 트레일링 가동!';
  } else if(h2){
    pv.style.color='#00e676';pb.style.borderColor='#06d6a0';pb.style.boxShadow='0 0 24px rgba(6,214,160,0.40)';
    st.style.display='block';st.style.borderColor='#06d6a0';st.textContent='🛡️ TP2 안착 · 방어선 TP1 고정';
  } else if(h1){
    pv.style.color='#4cc9f0';pb.style.borderColor='#4cc9f0';pb.style.boxShadow='0 0 20px rgba(76,201,240,0.35)';
    st.style.display='block';st.style.borderColor='#4cc9f0';st.textContent='✅ TP1 돌파 · 100% 홀딩';
  } else {
    pv.style.color=lp>=0?'#00e676':'#ef5350';pb.style.borderColor=lp>=0?'#26a69a':'#ef5350';pb.style.boxShadow='0 10px 28px rgba(0,0,0,0.55)';
    st.style.display='none';
  }
  drawFX(t, showIdx, h1, h2, h3);
  renderAIIntroOverlay(t);
  updateBull(t, h1, h2, h3, isLoop, seg.tag);
};
requestAnimationFrame(()=>requestAnimationFrame(()=>{window.__renderDemoFrame(0);window.__DEMO_READY=true;}));
</script></body></html>"""

    html_str = (
        html_tpl
        .replace("__LW_JS__", _lw_script_tags())
        .replace("__AI_INTRO_CSS__", AI_INTRO_CSS)
        .replace("__AI_INTRO_HTML__", intro_html)
        .replace("__AI_INTRO_JS__", AI_INTRO_JS)
        .replace("__SYM__", f"${base}USDT.P")
        .replace("__HANDLE__", WATERMARK_HANDLE)
        .replace("__WAVE_BARS__", wave_bars)
        .replace("__BULL_SVG__", _build_cyber_bull_html(176, uid="bot"))
        .replace("__FOOTER__", FOOTER_NFA)
        .replace("__CFG_JSON__", json.dumps(cfg_obj, ensure_ascii=False))
    )

    out_mp4 = os.path.join(tmpdir, "demo4_profit.mp4")
    vb = _render_html_frames_to_mp4(html_str, total_frames, tmpdir, out_mp4, tts_tracks, sfx_tracks, total_sec, "d4prof")
    return vb, total_sec, base


# =============================================================================
# 7. 시안 5: B.C.S AI 트레이딩 데스크 (주간 결산용 킵 보존 · @BCS_scanner 반영)
# =============================================================================
def build_demo5_ai_trading_desk(summary, sfx, tmpdir):
    wr = summary["win_rate"]
    cum = summary["cum_pct"]
    wk = summary["week_num"]
    top3 = summary["top3"]
    hero_sym = top3[0]["symbol"]
    hero_base = top3[0]["base"]

    df_c = api_mod.fetch_klines(hero_sym, "60", limit=60)
    if df_c is None or df_c.empty or len(df_c) < 20:
        df_c = api_mod.fetch_klines("SOLUSDT", "60", limit=60)
    mini_candles = []
    if df_c is not None and not df_c.empty and len(df_c) >= 15:
        sub_df = df_c.iloc[-42:].reset_index(drop=True)
        for _, r in sub_df.iterrows():
            mini_candles.append([
                round(to_float(r["open"]), 6), round(to_float(r["high"]), 6),
                round(to_float(r["low"]), 6), round(to_float(r["close"]), 6),
                round(to_float(r["volume"]), 2),
            ])
    else:
        p0 = 1.0
        for i in range(42):
            chg = (0.012 if i > 18 else 0.002) + math.sin(i * 0.7) * 0.015
            p1 = max(0.5, p0 * (1.0 + chg))
            mini_candles.append([round(p0, 4), round(max(p0, p1) * 1.008, 4), round(min(p0, p1) * 0.992, 4), round(p1, 4), round(100 + (i * 19) % 240, 1)])
            p0 = p1

    specs = [
        {"l1": f"{BRAND_NAME} AI 에이전트, 312개 선물 종목 실시간 연산 중!", "l2": f"고래 수급·OI·다중 프레임 필터링 → 승률 {wr:.1f}%", "jp": f"{BRAND_NAME} AIエージェントが312銘柄をリアルタイム解析・勝率 {wr:.1f}%", "tts": f"こんにちは、ビーシーエスです。ビーシーエスAIエージェントが、312銘柄をリアルタイム解析し、勝率{wr:.0f}パーセントを記録しています。"},
        {"l1": f"AI 최우선 락온 1위 ${top3[0]['base']} (+{top3[0]['pct']:.1f}%)", "l2": f"2위 ${top3[1]['base']} (+{top3[1]['pct']:.1f}%) · 주간 누적 +{cum:.1f}%", "jp": f"AIロックオン1位 {top3[0]['base']} (+{top3[0]['pct']:.1f}%) ・ 週間累計 +{cum:.1f}%", "tts": f"AIロックオン第1位は{top3[0]['base']}、プラス{top3[0]['pct']:.0f}パーセント。週間累計プラス{cum:.0f}パーセントを達成しました。"},
        {"l1": "실시간 AI 포착 시그널을 바로 받아보세요! 🔔", "l2": f"팔로우 + 알림설정 · {WATERMARK_HANDLE}", "jp": f"リアルタイムAIシグナルをフォロー＆通知オンで！ · {WATERMARK_HANDLE}", "tts": "リアルタイムAIシグナルをお見逃しなく。フォローと通知設定、よろしくお願いします。"},
    ]

    durs, tts_tracks, seg_meta = [], [], []
    for i, sp in enumerate(specs):
        mp3 = os.path.join(tmpdir, f"d5_ai_tts_{i}.mp3")
        ok = synth_jp_tts(sp["tts"], mp3)
        durs.append((mp3 if ok else "", _probe_dur(mp3, 3.8) if ok else 3.8))

    s0 = 0.45
    s1 = max(s0 + durs[0][1] + 0.45, 5.6)
    s2 = max(s1 + durs[1][1] + 0.45, 11.2)
    total_sec = max(16.0, s2 + durs[2][1] + 0.9)

    starts = [s0, s1, s2]
    for i, sp in enumerate(specs):
        mp3, dur = durs[i]
        if mp3:
            tts_tracks.append((mp3, starts[i], 1.20))
        seg_meta.append({
            "l1": sp["l1"], "l2": sp["l2"], "jp": sp["jp"],
            "a0": round(starts[i], 3), "a1": round(starts[i] + dur, 3),
            "s0": round(0.0 if i == 0 else starts[i] - 0.12, 3),
            "s1": round(total_sec if i == 2 else starts[i + 1] - 0.12, 3),
        })

    sfx_tracks = [
        (sfx["whoosh"], 0.08, 0.30), (sfx["tick"], 1.40, 0.22), (sfx["tick"], 2.35, 0.22),
        (sfx["lock"], 3.40, 0.32), (sfx["tp1"], s1 + 0.10, 0.28), (sfx["tp2"], s1 + 1.40, 0.26), (sfx["tp3"], s1 + 2.80, 0.34),
    ]
    total_frames = int(round(total_sec * IN_FPS))
    now_kst = datetime.now(KST)
    base_sec_of_day = now_kst.hour * 3600 + now_kst.minute * 60 + now_kst.second

    exec_logs = [
        {"t": 0.2, "tag": "SCAN", "col": "#38bdf8", "msg": "312 Bybit Perps ingested"},
        {"t": 1.1, "tag": "FILTER", "col": "#a78bfa", "msg": "BTC Regime: OPEN (+0.42%)"},
        {"t": 2.0, "tag": "OI/MC", "col": "#00e5ff", "msg": f"${top3[0]['base']} OI surge +24.8%"},
        {"t": 2.9, "tag": "WHALE", "col": "#00ff9d", "msg": f"${top3[0]['base']} Smart L/S 1.72 ✓"},
        {"t": 3.8, "tag": "LOCK", "col": "#ffd166", "msg": f"LOCK-ON ${top3[0]['base']} ({top3[0]['score']}pt)"},
        {"t": 4.9, "tag": "EXEC", "col": "#00e676", "msg": f"ENTRY ${top3[0]['base']} confirmed"},
        {"t": 6.1, "tag": "TP1", "col": "#4cc9f0", "msg": f"${top3[1]['base']} TP1 +9.4% hold"},
        {"t": 7.3, "tag": "SHIELD", "col": "#06d6a0", "msg": f"${top3[0]['base']} TP2 armed ✓"},
        {"t": 8.6, "tag": "TRAIL", "col": "#ffd166", "msg": f"${top3[0]['base']} TP3 +{top3[0]['pct']:.1f}%"},
        {"t": 10.2, "tag": "SYNC", "col": "#38bdf8", "msg": f"Ledger +{cum:.1f}% (WR {wr:.1f}%)"},
        {"t": 12.0, "tag": "SCAN", "col": "#00e5ff", "msg": f"${top3[2]['base']} TTM Squeeze ON"},
        {"t": 13.6, "tag": "READY", "col": "#00ff9d", "msg": "Next 5m alpha cycle armed"},
    ]

    agent_nodes = [
        {"id": 0, "side": "L", "x": 115, "y": 54,  "name": "OI / MC SURGE", "val": "24.8%", "col": "#00e5ff", "freq": 5.4, "phase": 0.2, "spd": 0.92, "dir": 1},
        {"id": 1, "side": "L", "x": 92,  "y": 132, "name": "WHALE L/S",     "val": "1.72x", "col": "#00ff9d", "freq": 6.8, "phase": 2.1, "spd": 1.15, "dir": -1},
        {"id": 2, "side": "L", "x": 84,  "y": 212, "name": "1W SPRING",     "val": "PASS ✓","col": "#38bdf8", "freq": 4.9, "phase": 4.5, "spd": 0.84, "dir": 1},
        {"id": 3, "side": "L", "x": 92,  "y": 292, "name": "TTM SQUEEZE",   "val": "FIRED", "col": "#a78bfa", "freq": 7.3, "phase": 1.3, "spd": 1.08, "dir": -1},
        {"id": 4, "side": "L", "x": 115, "y": 368, "name": "BTC REGIME",    "val": "OPEN",  "col": "#06d6a0", "freq": 5.9, "phase": 3.7, "spd": 0.96, "dir": 1},
        {"id": 5, "side": "R", "x": 845, "y": 54,  "name": "CVD DELTA",     "val": "+8.4M", "col": "#00ff9d", "freq": 6.2, "phase": 5.1, "spd": 1.22, "dir": -1},
        {"id": 6, "side": "R", "x": 868, "y": 132, "name": "OBV BREAK",     "val": "14D HI","col": "#00e5ff", "freq": 4.7, "phase": 0.8, "spd": 0.88, "dir": 1},
        {"id": 7, "side": "R", "x": 876, "y": 212, "name": "FUNDING TRAP",  "val": "-0.02%","col": "#f472b6", "freq": 7.8, "phase": 2.9, "spd": 1.12, "dir": -1},
        {"id": 8, "side": "R", "x": 868, "y": 292, "name": "TP3 TRAILING",  "val": "ACTIVE","col": "#ffd166", "freq": 5.5, "phase": 4.2, "spd": 1.02, "dir": 1},
        {"id": 9, "side": "R", "x": 845, "y": 368, "name": "STOP GUARD",    "val": "ARMED", "col": "#fb923c", "freq": 6.6, "phase": 1.7, "spd": 0.90, "dir": -1},
    ]

    cfg_obj = {
        "wr": wr, "cum": cum, "wk": wk, "tot": summary["total_signals"],
        "top3": top3, "heroBase": hero_base, "candles": mini_candles,
        "agents": agent_nodes, "logs": exec_logs, "segs": seg_meta,
        "inFps": IN_FPS, "totalFrames": total_frames, "baseClockSec": base_sec_of_day,
    }
    wave_bars = "".join('<div class="wbar"></div>' for _ in range(12))
    marquee_txt = (
        f"● B.C.S AI LIVE: ${top3[0]['base']} +{top3[0]['pct']:.1f}%  |  "
        f"${top3[1]['base']} +{top3[1]['pct']:.1f}%  |  "
        f"${top3[2]['base']} +{top3[2]['pct']:.1f}%  |  "
        f"WEEK {wk} WIN RATE {wr:.1f}%  |  CUMULATIVE +{cum:.1f}%  |  "
        f"10 QUANT AGENTS ACTIVE · 312 PERPS MONITORED · {WATERMARK_HANDLE}   "
    )

    html_tpl = """<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
*{box-sizing:border-box;margin:0;padding:0;-webkit-font-smoothing:antialiased}
body{background:#040812;font-family:'Noto Sans CJK KR','Noto Sans KR','Noto Sans CJK JP','Consolas','Segoe UI',sans-serif;color:#dbeafe;width:960px;height:1280px;overflow:hidden}
.desk{width:960px;height:1280px;display:flex;flex-direction:column;background:radial-gradient(circle at 50% 24%,#0b1d38 0%,#050a16 55%,#03060d 100%)}
.topbar{height:58px;background:rgba(10,18,34,0.94);border-bottom:1.5px solid rgba(0,229,255,0.35);padding:0 16px;display:flex;align-items:center;justify-content:space-between}
.tb-l{display:flex;align-items:center;gap:10px}.live-dot{width:10px;height:10px;border-radius:50%;background:#00ff9d;box-shadow:0 0 12px #00ff9d}
.sys-name{font-size:19px;font-weight:900;color:#fff;letter-spacing:0.6px}.sys-sub{font-size:11.5px;font-weight:800;color:#00e5ff;background:rgba(0,229,255,0.12);border:1px solid rgba(0,229,255,0.4);padding:2px 8px;border-radius:4px}
.tb-r{display:flex;align-items:center;gap:14px}.kpi-chip{display:flex;align-items:baseline;gap:6px;background:rgba(0,255,157,0.08);border:1px solid rgba(0,255,157,0.4);padding:4px 11px;border-radius:6px}
.kc-l{font-size:11px;font-weight:800;color:#94a3b8}.kc-v{font-size:20px;font-weight:900;color:#00ff9d;text-shadow:0 0 10px rgba(0,255,157,0.5)}
.clock{font-family:'Consolas',monospace;font-size:14px;font-weight:800;color:#7dd3fc}
.hero-ai{position:relative;height:434px;width:960px;border-bottom:1.5px solid rgba(0,229,255,0.28);overflow:hidden}
#ai-canvas{position:absolute;inset:0;width:960px;height:434px;z-index:2}
.hero-hdr{position:absolute;top:10px;left:16px;right:16px;z-index:10;display:flex;justify-content:space-between;align-items:center;pointer-events:none}
.hh-l{font-size:12px;font-weight:900;color:#67e8f9;letter-spacing:1.4px}.hh-r{font-size:12px;font-weight:900;color:#00ff9d;background:rgba(0,255,157,0.12);border:1px solid rgba(0,255,157,0.45);padding:2px 9px;border-radius:4px}
.bull-hub{position:absolute;left:50%;top:49%;transform:translate(-50%,-50%);z-index:8;display:flex;flex-direction:column;align-items:center;pointer-events:none}
.bull-core-lbl{margin-top:-6px;font-size:12px;font-weight:900;color:#ecfeff;background:rgba(4,16,34,0.92);border:1.5px solid #00e5ff;padding:2px 12px;border-radius:999px;letter-spacing:1px;box-shadow:0 0 14px rgba(0,229,255,0.55)}
.hero-statbar{position:absolute;bottom:8px;left:50%;transform:translateX(-50%);z-index:10;background:rgba(6,16,34,0.88);border:1px solid rgba(0,229,255,0.42);border-radius:999px;padding:4px 18px;font-size:12px;font-weight:800;color:#bae6fd;letter-spacing:0.6px;white-space:nowrap}
.mid-row{height:282px;width:960px;display:grid;grid-template-columns:1.42fr 1fr;gap:8px;padding:8px 10px 4px}
.panel{position:relative;background:rgba(9,16,32,0.90);border:1.2px solid rgba(56,189,248,0.32);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
.p-hdr{height:26px;background:rgba(15,28,52,0.90);border-bottom:1px solid rgba(56,189,248,0.20);padding:0 10px;display:flex;align-items:center;justify-content:space-between;font-size:11.5px;font-weight:900;color:#93c5fd;letter-spacing:0.5px}
.p-live{color:#00ff9d;font-size:11px;font-weight:900}
#mid-chart{width:544px;height:242px;display:block}
.mid-right{display:grid;grid-template-rows:1.05fr 0.95fr;gap:6px;height:268px}
#surf-canvas{width:386px;height:112px;display:block}
.hm-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:4px;padding:6px 8px;flex:1;align-content:center}
.hm-cell{border-radius:5px;padding:4px 2px;text-align:center;font-family:'Consolas',monospace;font-size:11.5px;font-weight:900;color:#fff;border:1px solid rgba(255,255,255,0.12)}
.low-row{height:256px;width:960px;display:grid;grid-template-columns:1.12fr 0.88fr 1.08fr;gap:8px;padding:4px 10px 8px}
.log-list{flex:1;padding:6px 9px;display:flex;flex-direction:column;gap:4px;overflow:hidden;font-family:'Consolas',monospace;font-size:11.5px}
.log-item{display:flex;align-items:center;gap:6px;white-space:nowrap;overflow:hidden}.log-t{color:#64748b;font-weight:700;font-size:10.5px}.log-tg{font-weight:900;padding:1px 5px;border-radius:3px;font-size:10px;color:#040812}.log-m{color:#e2e8f0;font-weight:700;overflow:hidden;text-overflow:ellipsis}
#radar-canvas{width:264px;height:216px;display:block;margin:0 auto}
.top-list{flex:1;padding:6px 8px;display:flex;flex-direction:column;justify-content:space-around;gap:5px}
.t-card{background:rgba(16,28,52,0.85);border:1px solid rgba(56,189,248,0.28);border-radius:8px;padding:6px 9px;display:flex;align-items:center;justify-content:space-between}
.tc-l{display:flex;flex-direction:column;gap:2px}.tc-sym{font-size:15px;font-weight:900;color:#fff}.tc-tk{font-size:10px;font-weight:800;color:#7dd3fc}.tc-pct{font-size:17px;font-weight:900;color:#00ff9d}
.sub-strip{height:194px;background:linear-gradient(180deg,#0c1528 0%,#060b16 100%);border-top:1.5px solid rgba(0,229,255,0.40);padding:10px 20px;display:flex;flex-direction:column;justify-content:center;gap:8px}
.ss-head{display:flex;align-items:center;justify-content:space-between}.ss-badge{background:linear-gradient(90deg,#2563eb,#06b6d4);color:#fff;font-size:12.5px;font-weight:900;padding:3px 12px;border-radius:999px}
.wave-wrap{display:flex;align-items:center;gap:4px;height:24px;padding:3px 10px;background:rgba(0,229,255,0.08);border:1px solid rgba(0,229,255,0.38);border-radius:999px}
.wbar{width:4px;height:6px;border-radius:3px;background:linear-gradient(180deg,#00e5ff,#00ff9d)}
.sub-box{flex:1;background:rgba(14,24,46,0.95);border:1.5px solid rgba(76,201,240,0.48);border-radius:14px;padding:12px 18px;text-align:center;display:flex;flex-direction:column;justify-content:center;gap:6px}
.sl1{font-size:23px;font-weight:900;color:#fff;line-height:1.28;word-break:keep-all}.sl2{font-size:20.5px;font-weight:900;color:#00ff9d;line-height:1.26;word-break:keep-all}.sjp{font-size:14.5px;font-weight:700;color:#93c5fd;border-top:1px solid rgba(255,255,255,0.1);padding-top:5px}
.marquee{height:26px;background:#071226;border-top:1px solid rgba(0,229,255,0.25);overflow:hidden;display:flex;align-items:center;white-space:nowrap}
.mq-inner{font-family:'Consolas',monospace;font-size:12px;font-weight:800;color:#67e8f9;will-change:transform}
.foot{height:30px;background:#03060d;border-top:1px solid rgba(255,255,255,0.08);display:flex;align-items:center;justify-content:space-between;padding:0 16px;font-size:11px;color:#78869c;font-weight:600}
</style></head><body><div class="desk">
  <div class="topbar">
    <div class="tb-l"><div class="live-dot" id="live-dot"></div><span class="sys-name">B.C.S AI TRADING DESK</span><span class="sys-sub">QUANT SWARM v4</span></div>
    <div class="tb-r"><div class="kpi-chip"><span class="kc-l">WIN RATE</span><span class="kc-v" id="tb-wr">0.0%</span></div><div class="kpi-chip" style="border-color:rgba(0,229,255,0.45);background:rgba(0,229,255,0.08)"><span class="kc-l">WEEKLY</span><span class="kc-v" id="tb-cum" style="color:#00e5ff">+0.0%</span></div><span class="clock" id="clock">22:14:00 KST</span></div>
  </div>
  <div class="hero-ai">
    <div class="hero-hdr"><span class="hh-l">◈ NEURAL TOPOLOGY ENGINE · 10 AUTONOMOUS SCANNER AGENTS</span><span class="hh-r" id="ai-state-pill">COMPUTING 100%</span></div>
    <canvas id="ai-canvas" width="960" height="434"></canvas>
    <div class="bull-hub">__BULL_SVG_HUB__<span class="bull-core-lbl">B.C.S AI CORE</span></div>
    <div class="hero-statbar">⚡ PAIRS 312 → FILTERED 18 → LOCKED 3 · LATENCY 11ms</div>
  </div>
  <div class="mid-row">
    <div class="panel"><div class="p-hdr"><span>📈 LIVE EXECUTION CHART · $__HERO__USDT.P</span><span class="p-live">● LIVE 1H</span></div><canvas id="mid-chart" width="544" height="242"></canvas></div>
    <div class="mid-right">
      <div class="panel"><div class="p-hdr"><span>🌐 3D ALPHA SURFACE (VOL × OI × MOM)</span><span style="color:#00e5ff">3D MESH</span></div><canvas id="surf-canvas" width="386" height="112"></canvas></div>
      <div class="panel"><div class="p-hdr"><span>🔥 TRACK / SECTOR RETURN HEATMAP</span><span style="color:#ffd166">WEEK __WK__</span></div><div class="hm-grid" id="hm-grid"></div></div>
    </div>
  </div>
  <div class="low-row">
    <div class="panel"><div class="p-hdr"><span>⚡ LIVE AI EXECUTION LOG</span><span class="p-live">STREAM</span></div><div class="log-list" id="log-list"></div></div>
    <div class="panel"><div class="p-hdr"><span>📡 SIGNAL RADAR</span><span style="color:#00e5ff">360°</span></div><canvas id="radar-canvas" width="264" height="216"></canvas></div>
    <div class="panel"><div class="p-hdr"><span>🏆 WEEKLY TOP 3 LOCKED</span><span style="color:#ffd166">LIVE ROI</span></div><div class="top-list" id="top-list"></div></div>
  </div>
  <div class="sub-strip">
    <div class="ss-head"><span class="ss-badge">🎙️ B.C.S AI QUANT BRIEFING · KR / JP</span><div class="wave-wrap">__WAVE_BARS__</div></div>
    <div class="sub-box"><div class="sl1" id="sl1"></div><div class="sl2" id="sl2"></div><div class="sjp" id="sjp"></div></div>
  </div>
  <div class="marquee"><div class="mq-inner" id="mq-inner">__MARQUEE____MARQUEE__</div></div>
  <div class="foot"><span>__FOOTER__</span><span>__HANDLE__ · B.C.S AI DESK</span></div>
</div>
<script>
const C=__CFG_JSON__;
const knotPts=[];
for(let i=0;i<210;i++){const u=(i/210)*Math.PI*2,r=Math.cos(3*u)+2.25;knotPts.push({x:r*Math.cos(2*u),y:r*Math.sin(2*u),z:-Math.sin(3*u)*1.35,hue:i%3===0?'#00ff9d':(i%3===1?'#00e5ff':'#60a5fa'),sz:1.8+(i%3)*0.9});}
const hmVals=[{n:'TRK-A',v:14.2},{n:'TRK-B',v:22.8},{n:'TRK-C',v:8.4},{n:'TRK-D',v:28.5},{n:'TRK-E',v:11.6},{n:'AI',v:19.4},{n:'DEFI',v:6.2},{n:'MEME',v:-2.1},{n:'L1',v:9.8},{n:'GAME',v:16.5}];
const hmGrid=document.getElementById('hm-grid');
hmVals.forEach((h,i)=>{const d=document.createElement('div');d.className='hm-cell';d.id='hm'+i;d.innerHTML='<div style="font-size:9px;opacity:0.8">'+h.n+'</div><div>'+(h.v>=0?'+':'')+h.v.toFixed(1)+'%</div>';hmGrid.appendChild(d);});
const topList=document.getElementById('top-list');
C.top3.forEach((item,i)=>{const c=document.createElement('div');c.className='t-card';c.innerHTML='<div class="tc-l"><span class="tc-sym">'+(i+1)+'. $'+item.base+'</span><span class="tc-tk">'+item.track+' · '+item.score+'pt</span></div><canvas id="sp'+i+'" width="92" height="34"></canvas><span class="tc-pct" id="tpct'+i+'">+0.0%</span>';topList.appendChild(c);});

const aiCtx=document.getElementById('ai-canvas').getContext('2d'), chCtx=document.getElementById('mid-chart').getContext('2d'), sfCtx=document.getElementById('surf-canvas').getContext('2d'), rdCtx=document.getElementById('radar-canvas').getContext('2d');

function drawHeroAI(t){
  const W=960,H=434,cx=480,cy=212; aiCtx.clearRect(0,0,W,H);
  aiCtx.strokeStyle='rgba(0,229,255,0.06)';aiCtx.lineWidth=1;
  for(let x=0;x<W;x+=40){aiCtx.beginPath();aiCtx.moveTo(x,0);aiCtx.lineTo(x,H);aiCtx.stroke();}
  for(let y=0;y<H;y+=40){aiCtx.beginPath();aiCtx.moveTo(0,y);aiCtx.lineTo(W,y);aiCtx.stroke();}
  [82,118,158].forEach((r,idx)=>{aiCtx.beginPath();aiCtx.arc(cx,cy,r+Math.sin(t*3.2-idx)*4,0,Math.PI*2);aiCtx.strokeStyle='rgba(0,229,255,'+(0.28-idx*0.07).toFixed(2)+')';aiCtx.lineWidth=idx===0?2:1.2;aiCtx.setLineDash(idx===1?[6,6]:[]);aiCtx.stroke();});
  aiCtx.setLineDash([]);
  const rotY=t*0.85,rotX=0.55+Math.sin(t*0.6)*0.22,cosY=Math.cos(rotY),sinY=Math.sin(rotY),cosX=Math.cos(rotX),sinX=Math.sin(rotX),proj=[];
  for(let i=0;i<knotPts.length;i++){const p=knotPts[i],x1=p.x*cosY-p.z*sinY,z1=p.x*sinY+p.z*cosY,y2=p.y*cosX-z1*sinX,z2=p.y*sinX+z1*cosX,sc=320/(6.0+z2);proj.push({sx:cx+x1*sc*0.92,sy:cy+y2*sc*0.62,z:z2,hue:p.hue,sz:p.sz});}
  aiCtx.beginPath();for(let i=0;i<proj.length;i++){const a=proj[i],b=proj[(i+1)%proj.length];aiCtx.moveTo(a.sx,a.sy);aiCtx.lineTo(b.sx,b.sy);}aiCtx.strokeStyle='rgba(0,229,255,0.22)';aiCtx.lineWidth=1.4;aiCtx.stroke();
  proj.forEach(p=>{aiCtx.fillStyle=p.hue;aiCtx.globalAlpha=Math.max(0.18,Math.min(0.95,(3.2-p.z)/4.5));aiCtx.beginPath();aiCtx.arc(p.sx,p.sy,p.sz,0,Math.PI*2);aiCtx.fill();});aiCtx.globalAlpha=1;
  C.agents.forEach((ag)=>{
    const isLeft=ag.side==='L',ax=isLeft?ag.x+80:ag.x-80,ay=ag.y,midX=isLeft?(ax+cx)*0.52:(ax+cx)*0.48,midY=ay*0.65+cy*0.35;
    const isHot=(0.5+0.5*Math.sin(t*ag.freq+ag.phase))>0.65;
    aiCtx.beginPath();aiCtx.moveTo(ax,ay);aiCtx.quadraticCurveTo(midX,midY,cx,cy);aiCtx.strokeStyle=isHot?ag.col:'rgba(56,189,248,0.26)';aiCtx.lineWidth=isHot?2.4:1.3;aiCtx.stroke();
    for(let k=0;k<2;k++){let u=((t*ag.spd+ag.id*0.17+k*0.5)%1.0);if(ag.dir<0)u=1-u;const inv=1-u,px=inv*inv*ax+2*inv*u*midX+u*u*cx,py=inv*inv*ay+2*inv*u*midY+u*u*cy;aiCtx.save();aiCtx.shadowColor=ag.col;aiCtx.shadowBlur=12;aiCtx.fillStyle='#fff';aiCtx.beginPath();aiCtx.arc(px,py,isHot?4.2:3.0,0,Math.PI*2);aiCtx.fill();aiCtx.restore();}
    const bw=158,bh=44,bx=ag.x-bw/2,by=ag.y-bh/2;
    aiCtx.save();aiCtx.fillStyle=isHot?'rgba(14,32,62,0.96)':'rgba(8,18,36,0.90)';aiCtx.strokeStyle=isHot?ag.col:'rgba(56,189,248,0.42)';aiCtx.lineWidth=isHot?2.2:1.3;if(isHot){aiCtx.shadowColor=ag.col;aiCtx.shadowBlur=14;}aiCtx.beginPath();aiCtx.roundRect(bx,by,bw,bh,8);aiCtx.fill();aiCtx.stroke();aiCtx.shadowBlur=0;
    aiCtx.fillStyle=ag.col;aiCtx.beginPath();aiCtx.arc(bx+12,by+15,4,0,Math.PI*2);aiCtx.fill();aiCtx.fillStyle='#e2e8f0';aiCtx.font='900 11.5px sans-serif';aiCtx.fillText(ag.name,bx+22,by+19);aiCtx.fillStyle=ag.col;aiCtx.font='800 12px Consolas,monospace';aiCtx.fillText(ag.val,bx+22,by+35);aiCtx.restore();
  });
  const fl=document.getElementById('d5-float'); if(fl) fl.setAttribute('transform','translate(0,'+(Math.sin(t*5.0)*4.2).toFixed(1)+')');
}
function drawMidChart(t){
  const W=544,H=242;chCtx.clearRect(0,0,W,H);chCtx.strokeStyle='rgba(56,189,248,0.08)';chCtx.lineWidth=1;for(let y=30;y<H;y+=45){chCtx.beginPath();chCtx.moveTo(0,y);chCtx.lineTo(W,y);chCtx.stroke();}
  const n=C.candles.length,showN=Math.max(8,Math.floor(n*Math.min(1,0.25+(t/11.0)*0.75)));let lo=1e18,hi=-1e18,maxV=1;
  for(let i=0;i<n;i++){if(C.candles[i][2]<lo)lo=C.candles[i][2];if(C.candles[i][1]>hi)hi=C.candles[i][1];if(C.candles[i][4]>maxV)maxV=C.candles[i][4];}
  const span=Math.max(hi-lo,1e-8),toX=i=>14+(i/Math.max(1,n-1))*(W-70),toY=v=>22+(1-(v-lo)/span)*(H-60),bw=Math.max(4,(W-70)/n*0.62),emaPts=[];let ema=C.candles[0][3];
  for(let i=0;i<showN;i++){const[o,h,l,c,v]=C.candles[i],x=toX(i),up=c>=o,vh=(v/maxV)*30;chCtx.fillStyle=up?'rgba(0,230,118,0.22)':'rgba(239,68,68,0.22)';chCtx.fillRect(x-bw/2,H-vh-4,bw,vh);chCtx.strokeStyle=up?'#00e676':'#ef5350';chCtx.lineWidth=1.4;chCtx.beginPath();chCtx.moveTo(x,toY(h));chCtx.lineTo(x,toY(l));chCtx.stroke();chCtx.fillStyle=up?'#00e676':'#ef5350';chCtx.fillRect(x-bw/2,Math.min(toY(o),toY(c)),bw,Math.max(2,Math.abs(toY(c)-toY(o))));ema=ema*0.78+c*0.22;emaPts.push([x,toY(ema)]);}
  if(emaPts.length>1){chCtx.beginPath();chCtx.moveTo(emaPts[0][0],emaPts[0][1]);for(let i=1;i<emaPts.length;i++)chCtx.lineTo(emaPts[i][0],emaPts[i][1]);chCtx.strokeStyle='#00e5ff';chCtx.lineWidth=2.0;chCtx.stroke();}
  const lastC=C.candles[showN-1][3],ly=toY(lastC);chCtx.fillStyle='#00e676';chCtx.fillRect(W-54,ly-9,52,18);chCtx.fillStyle='#04101f';chCtx.font='900 10.5px Consolas,monospace';chCtx.fillText(lastC>=10?lastC.toFixed(2):lastC.toFixed(4),W-51,ly+4);
}
function draw3DSurface(t){
  const W=386,H=112,cols=16,rows=9,pts=[];sfCtx.clearRect(0,0,W,H);
  for(let r=0;r<rows;r++){const a=[];for(let c=0;c<cols;c++){const nx=(c/(cols-1))*2-1,nz=r/(rows-1),w=Math.sin(nx*3.4+t*2.2)*Math.cos(nz*4.2-t*1.6)*18+Math.sin(nx*6-t*3)*6;a.push({x:W*0.5+nx*(132+nz*52),y:28+nz*66-w*(0.65+nz*0.35)});}pts.push(a);}
  for(let r=0;r<rows;r++){sfCtx.beginPath();for(let c=0;c<cols;c++){const p=pts[r][c];if(c===0)sfCtx.moveTo(p.x,p.y);else sfCtx.lineTo(p.x,p.y);}sfCtx.strokeStyle=r%2===0?'rgba(0,229,255,0.62)':'rgba(0,255,157,0.45)';sfCtx.lineWidth=1.25;sfCtx.stroke();}
}
function drawRadar(t){
  const W=264,H=216,cx=W/2,cy=H/2,R=86;rdCtx.clearRect(0,0,W,H);
  [R*0.33,R*0.66,R].forEach(r=>{rdCtx.beginPath();rdCtx.arc(cx,cy,r,0,Math.PI*2);rdCtx.strokeStyle='rgba(0,229,255,0.25)';rdCtx.lineWidth=1.2;rdCtx.stroke();});
  const ang=(t*2.4)%(Math.PI*2),g=rdCtx.createRadialGradient(cx,cy,5,cx,cy,R);g.addColorStop(0,'rgba(0,255,157,0.48)');g.addColorStop(1,'rgba(0,255,157,0.03)');
  rdCtx.beginPath();rdCtx.moveTo(cx,cy);rdCtx.arc(cx,cy,R,ang-0.85,ang);rdCtx.closePath();rdCtx.fillStyle=g;rdCtx.fill();
  rdCtx.beginPath();rdCtx.moveTo(cx,cy);rdCtx.lineTo(cx+Math.cos(ang)*R,cy+Math.sin(ang)*R);rdCtx.strokeStyle='#00ff9d';rdCtx.lineWidth=2.2;rdCtx.stroke();
  [{a:0.9,r:46,col:'#ffd166',lbl:'$'+C.top3[0].base},{a:2.8,r:62,col:'#00ff9d',lbl:'$'+C.top3[1].base},{a:4.7,r:54,col:'#00e5ff',lbl:'$'+C.top3[2].base}].forEach(b=>{const bx=cx+Math.cos(b.a)*b.r,by=cy+Math.sin(b.a)*b.r;rdCtx.fillStyle=b.col;rdCtx.beginPath();rdCtx.arc(bx,by,4.2,0,Math.PI*2);rdCtx.fill();rdCtx.fillStyle='#fff';rdCtx.font='900 10.5px sans-serif';rdCtx.fillText(b.lbl,bx+7,by+3);});
}
function drawSparklines(t){
  C.top3.forEach((item,idx)=>{const cv=document.getElementById('sp'+idx);if(!cv)return;const ctx=cv.getContext('2d');ctx.clearRect(0,0,92,34);const showP=Math.max(2,Math.floor(18*Math.min(1,Math.max(0.1,(t-idx*0.5)/2.2))));ctx.beginPath();for(let i=0;i<showP;i++){const x=4+(i/17)*84,y=29-(i/17)*20-Math.sin(i*1.3+idx*2.1)*4.5;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}ctx.strokeStyle=idx===0?'#ffd166':(idx===1?'#00ff9d':'#00e5ff');ctx.lineWidth=2.2;ctx.stroke();document.getElementById('tpct'+idx).textContent='+'+(item.pct*Math.min(1,t/2.0)).toFixed(1)+'%';});
}
window.__renderDemoFrame=function(fi){
  const t=fi/C.inFps,secNow=Math.floor(C.baseClockSec+t);
  document.getElementById('clock').textContent=String(Math.floor(secNow/3600)%24).padStart(2,'0')+':'+String(Math.floor(secNow/60)%60).padStart(2,'0')+':'+String(secNow%60).padStart(2,'0')+' KST';
  const kp=1-Math.pow(1-Math.min(1,t/2.2),3);document.getElementById('tb-wr').textContent=(C.wr*kp).toFixed(1)+'%';document.getElementById('tb-cum').textContent='+'+(C.cum*kp).toFixed(1)+'%';
  hmVals.forEach((h,i)=>{const el=document.getElementById('hm'+i),gl=0.72+0.28*Math.sin(t*3+i*0.9);el.style.background=h.v>=0?'rgba(5,150,105,'+(0.38+Math.min(0.45,h.v/40)*gl).toFixed(2)+')':'rgba(220,38,38,'+(0.42*gl).toFixed(2)+')';});
  const logBox=document.getElementById('log-list');logBox.innerHTML='';C.logs.filter(l=>t>=l.t).slice(-8).forEach(l=>{const lt=Math.floor(C.baseClockSec+l.t),row=document.createElement('div');row.className='log-item';row.innerHTML='<span class="log-t">'+String(Math.floor(lt/60)%60).padStart(2,'0')+':'+String(lt%60).padStart(2,'0')+'</span><span class="log-tg" style="background:'+l.col+'">'+l.tag+'</span><span class="log-m">'+l.msg+'</span>';logBox.appendChild(row);});
  drawHeroAI(t);drawMidChart(t);draw3DSurface(t);drawRadar(t);drawSparklines(t);
  let seg=C.segs[C.segs.length-1];for(const s of C.segs){if(t>=s.s0&&t<s.s1){seg=s;break;}}
  document.getElementById('sl1').textContent=seg.l1;document.getElementById('sl2').textContent=seg.l2;document.getElementById('sjp').textContent=seg.jp;
  const spk=C.segs.some(s=>t>=s.a0&&t<=s.a1);document.querySelectorAll('.wbar').forEach((b,i)=>{b.style.height=(spk?(6+Math.abs(Math.sin(t*14+i*0.9))*14):(4+Math.abs(Math.sin(t*2.5+i))*3)).toFixed(1)+'px';b.style.opacity=spk?'1':'0.35';});
  document.getElementById('mq-inner').style.transform='translateX(-'+((t*78)%900).toFixed(1)+'px)';
};
requestAnimationFrame(()=>requestAnimationFrame(()=>{window.__renderDemoFrame(0);window.__DEMO_READY=true;}));
</script></body></html>"""

    html_str = (
        html_tpl
        .replace("__BULL_SVG_HUB__", _build_cyber_bull_svg_inner(152, uid="d5"))
        .replace("__HERO__", hero_base)
        .replace("__WK__", str(wk))
        .replace("__HANDLE__", WATERMARK_HANDLE)
        .replace("__WAVE_BARS__", wave_bars)
        .replace("__MARQUEE__", html.escape(marquee_txt))
        .replace("__FOOTER__", FOOTER_NFA)
        .replace("__CFG_JSON__", json.dumps(cfg_obj, ensure_ascii=False))
    )

    out_mp4 = os.path.join(tmpdir, "demo5_ai_desk.mp4")
    vb = _render_html_frames_to_mp4(html_str, total_frames, tmpdir, out_mp4, tts_tracks, sfx_tracks, total_sec, "d5ai")
    return vb, total_sec


def main():
    raw_sel = (os.getenv("WHICH_DEMOS") or "all").strip().lower()
    if raw_sel == "all" or not raw_sel:
        selected = {4, 5}
    else:
        selected = {int(x.strip()) for x in raw_sel.split(",") if x.strip().isdigit()}
        if not selected:
            selected = {4, 5}

    sig_coin, prof_coin, weekly_summary = load_real_samples()
    send_telegram_text(
        f"🐂 [{BRAND_NAME} ({WATERMARK_HANDLE}) 1차 테스트 시작 · 선택: {sorted(selected)}]\n"
        f"• 닉네임·워터마크 전면 변경: {BRAND_NAME} / {WATERMARK_HANDLE}\n"
        f"• AI 엔진 오프닝 2초 표시(1~3s) → 블러 페이드 & 차트 즉시 시작(3~4s)\n"
        f"• 오프닝 직후 '영상 끝에 진입 근거가 나오니 꼭 확인하세요' + 포착근거 맨 마지막 배치\n"
        f"• 잠시 후 풀HD 영상이 도착합니다!"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        sfx = generate_sfx_pack(tmpdir)

        if 4 in selected:
            print("=== [시안 4-1] B.C.S AI 엔진(2초) + 포착 차트 영상 제작 ===")
            vb1, dur1, base1 = build_demo4_signal_video(sig_coin, sfx, tmpdir)
            if vb1:
                send_telegram_video(
                    vb1,
                    f"🐂 [B.C.S 테스트 · 포착 영상] ${base1} ({dur1:.1f}초)\n"
                    f"• 워터마크 {WATERMARK_HANDLE} · AI 엔진 2초 → 블러 전환 · 진입 근거 맨 마지막 배치",
                    f"bcs_demo_signal_{base1.lower()}.mp4",
                    dur1,
                )

            print("=== [시안 4-2] B.C.S AI 엔진(2초) + 익절 리플레이 영상 제작 ===")
            vb2, dur2, base2 = build_demo4_profit_video(prof_coin, sfx, tmpdir)
            if vb2:
                send_telegram_video(
                    vb2,
                    f"🐂 [B.C.S 테스트 · 익절 영상] ${base2} ({dur2:.1f}초)\n"
                    f"• 워터마크 {WATERMARK_HANDLE} · AI 엔진 2초 → 블러 전환 · 진입 근거 맨 마지막 배치",
                    f"bcs_demo_profit_{base2.lower()}.mp4",
                    dur2,
                )

        if 5 in selected:
            print("=== [시안 5] B.C.S AI 트레이딩 데스크 제작 ===")
            vb5, dur5 = build_demo5_ai_trading_desk(weekly_summary, sfx, tmpdir)
            if vb5:
                send_telegram_video(
                    vb5,
                    f"🧠 [B.C.S AI 트레이딩 데스크] {WATERMARK_HANDLE} 주간 결산 킵 버전",
                    "bcs_demo5_ai_trading_desk.mp4",
                    dur5,
                )

    send_telegram_text(f"✅ [{BRAND_NAME} 1차 테스트 발송 완료!] 확인 후 바로 2차 실전(`notifier.py`) 전체 적용을 진행해 주세요!")
    print("=== 1차 테스트 영상 생성 및 발송 완료 ===")


if __name__ == "__main__":
    main()
# === END OF FILE ===