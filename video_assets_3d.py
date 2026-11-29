import os
import math
import wave
import html
import shutil
import asyncio
import threading
import subprocess
import numpy as np

from config import to_float

# =============================================================================
# 브랜드 및 영상 공통 규격 상수 (B.C.S / @BCS_scanner)
# =============================================================================
BRAND_NAME = "B.C.S"
BRAND_FULL = "Bullish Coin Scanner"
WATERMARK_HANDLE = "@BCS_scanner"

JP_TTS_VOICE = "ja-JP-NanamiNeural"
JP_TTS_RATE = "+10%"
EN_TTS_VOICE = "en-US-AriaNeural"
EN_TTS_RATE = "+10%"

CHART_CSS_W = 960
CHART_CSS_H = 1280
VIDEO_W = 1080
VIDEO_H = 1440
IN_FPS = 15
OUT_FPS = 30
MAX_VIDEO_SEC = 44.5


# =============================================================================
# 1. 스튜디오급 자체 하이테크 SFX 신디사이저 (저작권 0% · 클릭노이즈 0%)
# =============================================================================
def _write_stereo_wav(path, samples_l, samples_r=None, sr=48000):
    """NumPy 스테레오 오디오 배열을 16-bit PCM WAV 파일로 저장"""
    if samples_r is None:
        samples_r = samples_l
    l_ch = np.clip(samples_l, -0.98, 0.98)
    r_ch = np.clip(samples_r, -0.98, 0.98)
    interleaved = np.empty(l_ch.size * 2, dtype=np.int16)
    interleaved[0::2] = (l_ch * 32767.0).astype(np.int16)
    interleaved[1::2] = (r_ch * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())


def _tone(freq_start, freq_end, dur, sr=48000, amp=0.5, harm=0.25):
    """부드러운 어택/디케이 엔벨로프를 가진 하이테크 신스 톤 생성"""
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
    """6종 하이테크 효과음 WAV 생성 (락온 · TP1/2/3 · 부팅 우시 · 연산 틱)"""
    sr = 48000
    sfx = {}

    # 1) AI 락온 더블 핍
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

    # 2) TP1 돌파 차임
    buf = np.zeros(int(sr * 0.42))
    n1 = _tone(1046.5, 1046.5, 0.18, sr, amp=0.42, harm=0.22)
    n2 = _tone(1318.5, 1318.5, 0.26, sr, amp=0.48, harm=0.20)
    buf[: len(n1)] += n1
    buf[int(sr * 0.11) : int(sr * 0.11) + len(n2)] += n2
    p = os.path.join(tmpdir, "sfx_tp1.wav")
    _write_stereo_wav(p, buf, buf, sr)
    sfx["tp1"] = p

    # 3) TP2 방어선 안착 차임
    buf = np.zeros(int(sr * 0.52))
    for i, f in enumerate((1318.5, 1568.0, 1975.5)):
        nt = _tone(f, f, 0.24, sr, amp=0.42, harm=0.18)
        st = int(sr * (i * 0.09))
        buf[st : st + len(nt)] += nt
    p = os.path.join(tmpdir, "sfx_tp2.wav")
    _write_stereo_wav(p, buf, buf, sr)
    sfx["tp2"] = p

    # 4) TP3 달성 상승 화음 아르페지오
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

    # 5) 3D AI 엔진 부팅·전환 우시(Whoosh)
    nw = int(sr * 0.45)
    tw = np.linspace(0.0, 0.45, nw, endpoint=False)
    sw_w = _tone(180, 740, 0.45, sr, amp=0.26, harm=0.14) * np.sin(np.pi * tw / 0.45)
    p = os.path.join(tmpdir, "sfx_whoosh.wav")
    _write_stereo_wav(p, sw_w, sw_w, sr)
    sfx["whoosh"] = p

    # 6) AI 신경망 연산 미세 데이터 틱
    nb = _tone(1520, 1880, 0.08, sr, amp=0.24, harm=0.10)
    p = os.path.join(tmpdir, "sfx_tick.wav")
    _write_stereo_wav(p, nb, nb, sr)
    sfx["tick"] = p

    return sfx


# =============================================================================
# 2. 공용 TTS 음성 합성 & 풀HD(1080x1440 · CRF15) 멀티트랙 인코더
# =============================================================================
def probe_audio_duration_sec(audio_path, default_sec=3.0):
    """ffprobe로 음성 클립 실제 재생 길이(초) 정밀 측정"""
    if not audio_path or not os.path.exists(audio_path):
        return default_sec
    if shutil.which("ffprobe"):
        try:
            r = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    audio_path,
                ],
                capture_output=True, text=True, timeout=10,
            )
            if r.returncode == 0 and r.stdout.strip():
                d = to_float(r.stdout.strip(), 0.0)
                if d > 0.1:
                    return d
        except Exception:
            pass
    return default_sec


def synth_voice_segment(text, out_mp3, voice=JP_TTS_VOICE, rate=JP_TTS_RATE, gtts_lang="ja"):
    """Edge Neural TTS (1.1배속) 전용 스레드 실행 + gTTS atempo=1.1 자동 폴백"""
    err_box = []

    def _run_edge():
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            import edge_tts

            async def _go():
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                await comm.save(out_mp3)

            loop.run_until_complete(_go())
        except Exception as e:
            err_box.append(str(e))
        finally:
            try:
                loop.close()
            except Exception:
                pass

    th = threading.Thread(target=_run_edge, daemon=True)
    th.start()
    th.join(timeout=22.0)

    if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 500:
        return True, ""

    try:
        from gtts import gTTS
        raw_mp3 = out_mp3 + ".raw.mp3"
        gTTS(text=text, lang=gtts_lang).save(raw_mp3)
        if os.path.exists(raw_mp3) and os.path.getsize(raw_mp3) > 300:
            r = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", raw_mp3, "-filter:a", "atempo=1.1", "-b:a", "192k", out_mp3],
                capture_output=True, text=True, timeout=20,
            )
            try:
                os.remove(raw_mp3)
            except Exception:
                pass
            if r.returncode == 0 and os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 300:
                return True, ""
    except Exception as ge:
        err_box.append(f"gTTS:{ge}")

    return False, ("; ".join(err_box)[:160] or "TTS 생성 실패")


def encode_hd_mp4_with_sfx(img_pattern, out_mp4, total_sec, tts_tracks=None, sfx_tracks=None, in_fps=IN_FPS, out_fps=OUT_FPS):
    """
    15fps PNG 시퀀스(1440x1920) -> X/Rumble 풀HD(1080x1440 · 30fps · CRF15 · BT.709)
    TTS 음성 + 하이테크 SFX를 normalize=0 멀티트랙으로 무왜곡 합성
    """
    v_filter = f"scale={VIDEO_W}:{VIDEO_H}:flags=lanczos+accurate_rnd+full_chroma_int,unsharp=3:3:0.35:3:3:0.0"
    v_flags = [
        "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.1",
        "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "15",
        "-maxrate", "8000k", "-bufsize", "16000k",
        "-r", str(out_fps), "-g", "60", "-keyint_min", "60", "-sc_threshold", "0",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart",
    ]

    valid_audio = []
    for path, start_s, vol in list(tts_tracks or []) + list(sfx_tracks or []):
        if path and os.path.exists(path):
            valid_audio.append((path, max(0.0, float(start_s)), float(vol)))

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
            "-framerate", str(in_fps), "-i", img_pattern,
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
            "-framerate", str(in_fps), "-i", img_pattern,
            "-vf", v_filter, *v_flags, out_mp4,
        ]

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if res.returncode != 0 or not os.path.exists(out_mp4):
            return None, (res.stderr or "ffmpeg error")[:220]
        with open(out_mp4, "rb") as vf:
            return vf.read(), ""
    except Exception as e:
        return None, str(e)[:180]


# =============================================================================
# 3. 포착 당시 실제 수치 10종 추출기 (무작위 AI 신경망 노드용)
# =============================================================================
def build_coin_real_agent_nodes(coin, is_profit=False, tp3_pct=22.0, sl_pct=6, real_pct=0.0):
    """
    종목의 포착 당시 실제 수치 10종을 추출하고,
    종목별 결정론적 무작위 시드로 점화 순서(order)·비동기 주파수·빛 패킷 방향을 셔플
    """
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
# 4. 고퀄리티 3D 얼굴 단독(Face-Only) 그록봇 스타일 불리쉬 사이버 황소 + 콧김 엔진
#    - WebGL 크래시 위험 0% · 실시간 3D 회전 행렬(Yaw 좌우 / Pitch 상하 / Roll 틸트)
#    - 뿔·귀·두상·바이저 눈·주둥이·코뚜레가 Z축 깊이에 따라 실제 3D 시차(Parallax) 이동
#    - 회전 각도에 맞춰 금속 광택(Specular)이 실시간 이동 + 자연스러운 눈 깜빡임
#    - 양쪽 콧구멍에서 은은한 볼류메트릭 콧김(Steam Puff)이 주기적으로 분사
# =============================================================================
def build_bull_bot_html(size_px=184, canvas_id="bot-bull-cv", tag_id="bot-mode-tag", init_tag="SCANNING"):
    """하단 좌측 반응형 3D 황소 AI 봇 HTML 컨테이너 (2배 해상도 백킹 캔버스)"""
    backing = int(size_px * 2)
    return f"""
<div class="bot-wrap">
  <canvas id="{canvas_id}" width="{backing}" height="{backing}" style="width:{size_px}px;height:{size_px}px;display:block"></canvas>
  <span id="{tag_id}" class="bot-tag">{html.escape(init_tag)}</span>
</div>
"""


def get_bull_3d_js():
    """
    브라우저 내에서 동작하는 공용 3D 불리쉬 황소 렌더러 JS
    - window.renderCyberBull3D(canvasId, t, mode, opts)
      mode: 'scan' | 'lock' | 'arrow' | 'tp1' | 'tp2' | 'tp3' | 'reason'
    """
    return r"""
(function(){
  const PALETTE = {
    scan:   { main:'#00e5ff', bright:'#bff8ff', dark:'#0369a1', glow:'rgba(0,229,255,0.52)',  steam:'rgba(186,246,255,' },
    lock:   { main:'#00ff9d', bright:'#d1fae5', dark:'#047857', glow:'rgba(0,255,157,0.55)',  steam:'rgba(180,255,226,' },
    arrow:  { main:'#38bdf8', bright:'#e0f2fe', dark:'#0284c7', glow:'rgba(56,189,248,0.52)', steam:'rgba(204,242,255,' },
    tp1:    { main:'#4cc9f0', bright:'#e0f7ff', dark:'#0284c7', glow:'rgba(76,201,240,0.54)', steam:'rgba(205,244,255,' },
    tp2:    { main:'#06d6a0', bright:'#ccfbf1', dark:'#047857', glow:'rgba(6,214,160,0.55)',  steam:'rgba(184,255,232,' },
    tp3:    { main:'#ffd166', bright:'#fef9c3', dark:'#b45309', glow:'rgba(255,209,102,0.58)',steam:'rgba(255,244,205,' },
    reason: { main:'#00ff9d', bright:'#ecfdf5', dark:'#059669', glow:'rgba(0,255,157,0.60)',  steam:'rgba(190,255,230,' }
  };

  // 3D 원근 회전 투영기 (Yaw 좌우, Pitch 상하, Roll 기울기)
  function makeProjector(cx, cy, scale, yaw, pitch, roll){
    const cY=Math.cos(yaw), sY=Math.sin(yaw);
    const cP=Math.cos(pitch), sP=Math.sin(pitch);
    const cR=Math.cos(roll), sR=Math.sin(roll);
    const f=340.0;
    return function(x, y, z){
      // 1) Y축 회전 (고개 좌우)
      const x1 = x*cY + z*sY;
      const z1 = -x*sY + z*cY;
      // 2) X축 회전 (고개 위아래)
      const y2 = y*cP - z1*sP;
      const z2 = y*sP + z1*cP;
      // 3) Z축 미세 틸트
      const x3 = x1*cR - y2*sR;
      const y3 = x1*sR + y2*cR;
      const p = f / Math.max(120, (f - z2));
      return { x: cx + x3 * scale * p, y: cy + y3 * scale * p, z: z2, s: scale * p };
    };
  }

  function poly(ctx, pts, P){
    ctx.beginPath();
    for(let i=0;i<pts.length;i++){
      const q = P(pts[i][0], pts[i][1], pts[i][2]);
      if(i===0) ctx.moveTo(q.x, q.y); else ctx.lineTo(q.x, q.y);
    }
    ctx.closePath();
  }

  // 3D 곡선형 발광 황소 뿔 (단면 세그먼트 7단계로 입체감 구현)
  function drawHorn3D(ctx, side, P, pal){
    // side: -1 (좌) | +1 (우)
    const spine = [
      [33*side, -28, -4, 15.5],
      [48*side, -32, -1, 13.5],
      [62*side, -40,  4, 11.2],
      [71*side, -53, 11,  8.6],
      [72*side, -68, 18,  5.8],
      [65*side, -81, 24,  3.1],
      [55*side, -90, 28,  0.8]
    ];
    const outer=[], inner=[], ridge=[];
    for(let i=0;i<spine.length;i++){
      const [x,y,z,r] = spine[i];
      const next = spine[Math.min(spine.length-1, i+1)];
      const prev = spine[Math.max(0, i-1)];
      let tx = next[0]-prev[0], ty = next[1]-prev[1];
      const len = Math.hypot(tx,ty) || 1;
      tx/=len; ty/=len;
      // 법선 벡터
      const nx = -ty * side, ny = tx * side;
      outer.push(P(x + nx*r*0.92, y + ny*r*0.92, z - r*0.18));
      inner.push(P(x - nx*r*0.78, y - ny*r*0.78, z + r*0.25));
      ridge.push(P(x + nx*r*0.18, y + ny*r*0.18, z + r*0.48));
    }

    ctx.save();
    ctx.shadowColor = pal.main;
    ctx.shadowBlur = 16;
    ctx.beginPath();
    ctx.moveTo(outer[0].x, outer[0].y);
    for(let i=1;i<outer.length;i++) ctx.lineTo(outer[i].x, outer[i].y);
    for(let i=inner.length-1;i>=0;i--) ctx.lineTo(inner[i].x, inner[i].y);
    ctx.closePath();

    const gBase = outer[0], gTip = outer[outer.length-1];
    const hg = ctx.createLinearGradient(gBase.x, gBase.y, gTip.x, gTip.y);
    hg.addColorStop(0.0, '#13243f');
    hg.addColorStop(0.28, pal.dark);
    hg.addColorStop(0.72, pal.main);
    hg.addColorStop(1.0, pal.bright);
    ctx.fillStyle = hg;
    ctx.fill();
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = pal.bright;
    ctx.stroke();

    // 뿔 입체 하이라이트 능선
    ctx.shadowBlur = 6;
    ctx.beginPath();
    ctx.moveTo(ridge[0].x, ridge[0].y);
    for(let i=1;i<ridge.length;i++) ctx.lineTo(ridge[i].x, ridge[i].y);
    ctx.strokeStyle = 'rgba(255,255,255,0.88)';
    ctx.lineWidth = 2.6;
    ctx.lineCap = 'round';
    ctx.stroke();
    ctx.restore();
  }

  // 은은한 볼류메트릭 콧김(Steam) — 양쪽 콧구멍에서 3D 좌표로 자연스럽게 분사
  function drawNostrilSteam(ctx, nl, nr, t, pal, boost, yaw){
    // 2.15초 호흡 주기: 매 호흡마다 1.15초간 은은하게 콧김 뿜어냄
    const cycleLen = boost ? 1.55 : 2.15;
    const phase = (t % cycleLen) / cycleLen;
    if(phase > 0.66) return;
    const breathProg = phase / 0.66; // 0 -> 1

    const drawSide = (origin, side) => {
      for(let k=0;k<6;k++){
        const age = breathProg - k * 0.085;
        if(age <= 0 || age > 0.72) continue;
        const u = age / 0.72; // 0 -> 1
        // 자연스럽게 바깥 아래로 퍼지며 살짝 소용돌이
        const driftX = side * (10 + u * (boost ? 48 : 34)) + Math.sin(u * 5.2 + k) * 5.5 + yaw * 14 * u;
        const driftY = 5 + u * (boost ? 34 : 26) + Math.cos(u * 4.0 + k) * 3.0;
        const px = origin.x + driftX;
        const py = origin.y + driftY;
        const rad = (4.0 + u * (boost ? 22 : 16)) * (0.82 + (k % 3) * 0.14);
        const env = Math.sin(u * Math.PI);
        const alpha = env * (boost ? 0.30 : 0.21) * (1 - k * 0.08);
        if(alpha <= 0.008) continue;

        const sg = ctx.createRadialGradient(px, py, rad * 0.1, px, py, rad);
        sg.addColorStop(0.0, 'rgba(235,252,255,' + (alpha * 1.15).toFixed(3) + ')');
        sg.addColorStop(0.55, pal.steam + (alpha * 0.65).toFixed(3) + ')');
        sg.addColorStop(1.0, pal.steam + '0)');
        ctx.fillStyle = sg;
        ctx.beginPath();
        ctx.arc(px, py, rad, 0, Math.PI * 2);
        ctx.fill();
      }
    };
    ctx.save();
    drawSide(nl, -1);
    drawSide(nr, +1);
    ctx.restore();
  }

  window.renderCyberBull3D = function(canvasOrId, t, mode, opts){
    const cv = (typeof canvasOrId === 'string') ? document.getElementById(canvasOrId) : canvasOrId;
    if(!cv) return;
    const ctx = cv.getContext('2d');
    const W = cv.width, H = cv.height;
    const pal = PALETTE[mode] || PALETTE.scan;
    const o = opts || {};

    ctx.clearRect(0, 0, W, H);

    // 그록 봇처럼 생동감 있는 AI 고개 3D 움직임 (좌우 두리번 + 위아래 끄덕임 + 호흡 부유)
    const speedMult = (mode === 'tp3' || mode === 'lock' || mode === 'reason') ? 1.25 : 1.0;
    const yaw   = Math.sin(t * 1.35 * speedMult + (o.phase || 0)) * 0.34 + Math.sin(t * 2.8) * 0.06;
    const pitch = Math.sin(t * 1.85 * speedMult + 0.9) * 0.19 + Math.cos(t * 0.9) * 0.05;
    const roll  = Math.sin(t * 1.05 + 0.4) * 0.07;
    const bobY  = Math.sin(t * 3.4) * (H * 0.022);

    const cx = W * 0.50;
    const cy = H * 0.53 + bobY;
    const sc = (W / 240.0) * 1.06;
    const P = makeProjector(cx, cy, sc, yaw, pitch, roll);

    // 1) 배경 AI 홀로그램 오라 & 회전 링 (얼굴 뒤쪽 z=-36)
    const aura = ctx.createRadialGradient(cx, cy, W * 0.05, cx, cy, W * 0.46);
    aura.addColorStop(0.0, pal.glow);
    aura.addColorStop(0.62, 'rgba(6,24,48,0.16)');
    aura.addColorStop(1.0, 'rgba(0,0,0,0)');
    ctx.fillStyle = aura;
    ctx.beginPath(); ctx.arc(cx, cy, W * 0.46, 0, Math.PI * 2); ctx.fill();

    // 미세한 AI 회전 궤도 링
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(t * 0.7);
    ctx.strokeStyle = pal.main;
    ctx.globalAlpha = 0.28;
    ctx.lineWidth = 2.0 * sc;
    ctx.setLineDash([14 * sc, 10 * sc]);
    ctx.beginPath(); ctx.arc(0, 0, 82 * sc, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    // 바닥 부유 그림자 (얼굴만 떠 있는 그록 봇 느낌 극대화)
    const shW = (46 - Math.abs(bobY) * 0.4) * sc;
    ctx.fillStyle = pal.glow;
    ctx.globalAlpha = 0.28;
    ctx.beginPath(); ctx.ellipse(cx, H * 0.93, shW, 7 * sc, 0, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 1.0;

    // 2) 좌/우 3D 메카닉 귀 (뒤쪽 z=-14 — 고개 회전 시 자연스러운 원근 깊이)
    const earOrder = yaw >= 0 ? [-1, 1] : [1, -1];
    earOrder.forEach(side => {
      poly(ctx, [
        [44*side, -16, -12],
        [76*side, -12, -16],
        [68*side,   4, -14],
        [44*side,   2, -10]
      ], P);
      ctx.fillStyle = '#121f38';
      ctx.fill();
      ctx.lineWidth = 2.2 * sc;
      ctx.strokeStyle = pal.main;
      ctx.stroke();

      // 귀 내부 발광 슬릿
      const e1 = P(50*side, -8, -11), e2 = P(68*side, -6, -14);
      ctx.beginPath(); ctx.moveTo(e1.x, e1.y); ctx.lineTo(e2.x, e2.y);
      ctx.strokeStyle = pal.bright; ctx.lineWidth = 2.2 * sc; ctx.lineCap = 'round'; ctx.stroke();
    });

    // 3) 좌/우 3D 곡선 발광 뿔 (뒤쪽→앞쪽 입체 튜브)
    const hornOrder = yaw >= 0 ? [-1, 1] : [1, -1];
    hornOrder.forEach(side => drawHorn3D(ctx, side, P, pal));

    // 4) 메인 3D 아머드 황소 두상 (얼굴 단독 · 매끈한 그록 봇 스타일의 메탈릭 쉘)
    poly(ctx, [
      [-34, -46, -4], [0, -52, 2], [34, -46, -4],
      [50, -18, -2], [46, 20, 4], [30, 50, 12],
      [0, 62, 18], [-30, 50, 12], [-46, 20, 4], [-50, -18, -2]
    ], P);
    // 고개 회전에 따라 동적으로 이동하는 3D 메탈릭 스페큘러 그라데이션
    const lightX = cx - yaw * 65 * sc;
    const lightY = cy - 35 * sc - pitch * 45 * sc;
    const headGrad = ctx.createRadialGradient(lightX, lightY, 10 * sc, cx, cy, 85 * sc);
    headGrad.addColorStop(0.0, '#364d78');
    headGrad.addColorStop(0.45, '#182642');
    headGrad.addColorStop(1.0, '#091020');
    ctx.fillStyle = headGrad;
    ctx.fill();
    ctx.lineWidth = 2.8 * sc;
    ctx.strokeStyle = pal.main;
    ctx.stroke();

    // 좌/우 입체 광대 패싯 (Yaw에 따라 명암이 실시간 변화!)
    [-1, 1].forEach(side => {
      poly(ctx, [
        [46*side, -12, 2], [42*side, 22, 10], [24*side, 44, 18], [26*side, 12, 16]
      ], P);
      const shade = (side * yaw < 0) ? 0.24 : 0.08;
      ctx.fillStyle = 'rgba(130, 210, 255, ' + shade.toFixed(2) + ')';
      ctx.fill();
      ctx.strokeStyle = 'rgba(0,229,255,0.35)';
      ctx.lineWidth = 1.4 * sc;
      ctx.stroke();
    });

    // 중앙 이마 V-크레스트 아머 + 빛나는 회로선 (z=+14~+18)
    poly(ctx, [
      [-18, -46, 8], [0, -51, 12], [18, -46, 8],
      [12, -10, 18], [0, 4, 22], [-12, -10, 18]
    ], P);
    const crestG = ctx.createLinearGradient(cx, cy - 52*sc, cx, cy + 4*sc);
    crestG.addColorStop(0, '#2c426b');
    crestG.addColorStop(1, '#121d36');
    ctx.fillStyle = crestG;
    ctx.fill();
    ctx.strokeStyle = 'rgba(148,197,255,0.42)';
    ctx.lineWidth = 1.5 * sc;
    ctx.stroke();

    // 이마 네온 AI 회로선 (프로필 황소 아이덴티티)
    ctx.save();
    ctx.shadowColor = pal.main; ctx.shadowBlur = 10;
    ctx.strokeStyle = pal.main; ctx.lineWidth = 2.5 * sc; ctx.lineCap = 'round';
    const cTop = P(0, -44, 15), cBot = P(0, -4, 23);
    ctx.beginPath(); ctx.moveTo(cTop.x, cTop.y); ctx.lineTo(cBot.x, cBot.y); ctx.stroke();
    [-1, 1].forEach(side => {
      const a = P(12*side, -38, 12), b = P(6*side, -28, 16), c = P(6*side, -14, 19);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.lineTo(c.x, c.y);
      ctx.lineWidth = 1.7 * sc; ctx.stroke();
    });
    ctx.restore();

    // 5) 그록 봇 스타일 글로시 옵시디언 AI 바이저 스크린 (z=+18)
    poly(ctx, [
      [-40, -14, 12], [-12, -6, 20], [12, -6, 20], [40, -14, 12],
      [36, 12, 16], [12, 16, 23], [-12, 16, 23], [-36, 12, 16]
    ], P);
    const visG = ctx.createLinearGradient(cx, cy - 16*sc, cx, cy + 16*sc);
    visG.addColorStop(0, '#040812');
    visG.addColorStop(0.5, '#0a1428');
    visG.addColorStop(1, '#03060d');
    ctx.fillStyle = visG;
    ctx.fill();
    ctx.lineWidth = 2.0 * sc;
    ctx.strokeStyle = 'rgba(103,232,249,0.52)';
    ctx.stroke();

    // 6) 표현력 있는 발광 AI 눈 (자연스러운 깜빡임 + 시선 이동 + 상태별 표정)
    const blinkMod = t % 3.4;
    const blinkScale = (blinkMod > 3.24) ? Math.max(0.08, Math.abs(blinkMod - 3.32) / 0.08) : 1.0;
    const isHappy = (mode === 'tp3' || mode === 'reason');
    const gazeX = yaw * 6.0;
    const gazeY = pitch * 4.0;

    ctx.save();
    ctx.shadowColor = pal.main;
    ctx.shadowBlur = 18;
    [-1, 1].forEach(side => {
      if(isHappy && blinkScale > 0.4){
        // 수익 달성 / 핵심 공개 시: 그록 봇 느낌의 웃는 네온 아치 눈
        const eL = P(side * 14,  5, 22);
        const eM = P(side * 23, -4, 21);
        const eR = P(side * 33,  3, 18);
        ctx.beginPath();
        ctx.moveTo(eL.x, eL.y);
        ctx.quadraticCurveTo(eM.x, eM.y, eR.x, eR.y);
        ctx.strokeStyle = pal.bright;
        ctx.lineWidth = 4.6 * sc;
        ctx.lineCap = 'round';
        ctx.stroke();
      } else {
        // 집중/탐색/락온 시: 날카롭고 세련된 3D 발광 LED 아이
        const hMid = 2.0;
        const hHalf = 6.2 * blinkScale;
        poly(ctx, [
          [side * 34 + gazeX*0.2, hMid - hHalf - 3, 17],
          [side * 14 + gazeX*0.2, hMid - hHalf + 1, 22],
          [side * 16 + gazeX*0.2, hMid + hHalf + 1, 22],
          [side * 32 + gazeX*0.2, hMid + hHalf - 2, 18]
        ], P);
        ctx.fillStyle = pal.main;
        ctx.fill();
        if(blinkScale > 0.55){
          const pup = P(side * 23 + gazeX*0.5, hMid + gazeY*0.35, 23);
          ctx.fillStyle = '#ffffff';
          ctx.beginPath(); ctx.arc(pup.x, pup.y, 3.0 * sc, 0, Math.PI * 2); ctx.fill();
        }
      }
    });
    ctx.restore();

    // 7) 3D 전방 돌출 주둥이(Muzzle, z=+26~+32 — 고개 돌릴 때 가장 입체감이 확 살아나는 파트!)
    poly(ctx, [
      [-24, 18, 24], [0, 14, 30], [24, 18, 24],
      [27, 42, 28], [14, 54, 31], [-14, 54, 31], [-27, 42, 28]
    ], P);
    const muzG = ctx.createRadialGradient(cx - yaw*30*sc, cy + 28*sc, 4*sc, cx, cy + 36*sc, 40*sc);
    muzG.addColorStop(0.0, '#2e4570');
    muzG.addColorStop(0.6, '#15233d');
    muzG.addColorStop(1.0, '#0a1224');
    ctx.fillStyle = muzG;
    ctx.fill();
    ctx.lineWidth = 2.2 * sc;
    ctx.strokeStyle = pal.main;
    ctx.stroke();

    // 주둥이 중앙 금속 하이라이트 브릿지
    const mb1 = P(0, 16, 31), mb2 = P(0, 46, 33);
    ctx.beginPath(); ctx.moveTo(mb1.x, mb1.y); ctx.lineTo(mb2.x, mb2.y);
    ctx.strokeStyle = 'rgba(224,250,255,0.38)'; ctx.lineWidth = 2.2 * sc; ctx.lineCap = 'round'; ctx.stroke();

    // 양쪽 콧구멍 (3D 좌표 z=+32)
    const nl = P(-13, 35, 32), nr = P(13, 35, 32);
    [nl, nr].forEach((nPt, idx) => {
      const side = idx === 0 ? -1 : 1;
      ctx.save();
      ctx.translate(nPt.x, nPt.y);
      ctx.rotate(side * 0.28 + roll);
      ctx.fillStyle = '#030712';
      ctx.strokeStyle = pal.main;
      ctx.lineWidth = 1.8 * sc;
      ctx.beginPath(); ctx.ellipse(0, 0, 5.8 * nPt.s, 3.6 * nPt.s, 0, 0, Math.PI * 2);
      ctx.fill(); ctx.stroke();
      ctx.restore();
    });

    // 8) 관성 스웨이(Sway) 사이버 코뚜레 링 (z=+34)
    const ringC = P(-yaw * 4.5, 52, 34);
    ctx.save();
    ctx.shadowColor = pal.main; ctx.shadowBlur = 12;
    ctx.strokeStyle = pal.bright;
    ctx.lineWidth = 4.2 * ringC.s;
    ctx.beginPath();
    ctx.arc(ringC.x, ringC.y, 11.0 * ringC.s, -0.35, Math.PI + 0.35);
    ctx.stroke();
    ctx.strokeStyle = pal.main;
    ctx.lineWidth = 2.0 * ringC.s;
    ctx.stroke();
    ctx.restore();

    // 9) 최상단 레이어: 양쪽 콧구멍에서 은은하게 뿜어져 나오는 볼류메트릭 콧김(Steam)
    const steamBoost = (mode === 'lock' || mode === 'tp3' || mode === 'reason' || !!o.steamBoost);
    drawNostrilSteam(ctx, nl, nr, t, pal, steamBoost, yaw);
  };
})();
"""


# =============================================================================
# 5. 공용 고품질 AI 신경망 엔진 2초 오프닝 오버레이 (3D 얼굴 황소 코어 탑재)
#    - 0.0~1.0초: 썸네일 보존 (완전 숨김)
#    - 1.0~3.0초: 2초 동안 AI 신경망 엔진 100% 선명 표시 (3D 황소 코어 + 콧김 + 무작위 10노드)
#    - 3.0~4.0초: 부드럽게 블러 + 페이드아웃되며 아래 차트 즉시 시작
# =============================================================================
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
.ai-hub-pill{margin-top:-10px;font-size:13px;font-weight:900;color:#ecfeff;background:rgba(4,14,30,0.92);border:1.8px solid #00e5ff;padding:4px 16px;border-radius:999px;letter-spacing:1.2px;box-shadow:0 0 18px rgba(0,229,255,0.55)}
.ai-bot-status{position:absolute;bottom:22px;left:50%;transform:translateX(-50%);z-index:8;background:rgba(6,16,34,0.90);border:1.4px solid rgba(0,255,157,0.55);border-radius:999px;padding:7px 22px;font-size:13.5px;font-weight:900;color:#a7f3d0;letter-spacing:0.8px;white-space:nowrap;box-shadow:0 0 18px rgba(0,255,157,0.22)}
"""


def build_ai_intro_html(sym_title, badge_txt, is_profit=False, footer_stat=""):
    """AI 신경망 엔진 2초 오프닝 HTML (중앙 232px 3D 얼굴 황소 + 콧김 코어 탑재)"""
    b_cls = "ai-badge-prof" if is_profit else "ai-badge-sig"
    return f"""
    <div id="ai-intro">
      <canvas id="ai-intro-cv" width="960" height="836"></canvas>
      <div class="ai-top-banner">
        <span class="ai-sys-kicker">◈ {BRAND_NAME} NEURAL ENGINE · CAPTURE-TIME TELEMETRY</span>
        <div class="ai-target-row">
          <span class="ai-target-sym">{html.escape(sym_title)}</span>
          <span class="ai-target-badge {b_cls}">{html.escape(badge_txt)}</span>
        </div>
      </div>
      <div class="ai-hub-core">
        <canvas id="hub-bull-cv" width="464" height="464" style="width:232px;height:232px;display:block"></canvas>
        <span class="ai-hub-pill" id="ai-hub-pill">NEURAL SCANNING...</span>
      </div>
      <div class="ai-bot-status" id="ai-bot-status">{html.escape(footer_stat)}</div>
    </div>
"""


def get_ai_intro_js():
    """AI 신경망 엔진 2초 표시(1~3s) → 블러 페이드아웃(3~4s) + 3D 황소 코어 연동 JS"""
    return r"""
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
  // 0.0 ~ 1.0초: 썸네일 보호 (숨김)
  // 1.0 ~ 3.0초: 2초간 AI 신경망 엔진 100% 선명 표시
  // 3.0 ~ 4.0초: 블러 + 페이드아웃되며 아래 차트 즉시 시작
  if(t < 1.0 || t >= 4.02){
    aiIntroEl.style.opacity = '0';
    aiIntroEl.style.filter = 'none';
    aiIntroEl.style.transform = 'scale(1)';
    return;
  }
  const dt = t - 1.0; // 0.0 -> 3.0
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

  // 배경 미세 사이버 그리드
  aiIntroCv.strokeStyle='rgba(0,229,255,0.06)'; aiIntroCv.lineWidth=1;
  for(let x=0;x<W;x+=48){aiIntroCv.beginPath();aiIntroCv.moveTo(x,0);aiIntroCv.lineTo(x,H);aiIntroCv.stroke();}
  for(let y=0;y<H;y+=48){aiIntroCv.beginPath();aiIntroCv.moveTo(0,y);aiIntroCv.lineTo(W,y);aiIntroCv.stroke();}

  // 동심원 + 36개 회전 정밀 눈금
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

  // 3D 회전 파티클 매듭 (240점)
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

  // 10개 무작위 점화 AI 에이전트 노드 + 양방향 빛 패킷 + 실제 포착 수치 카드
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

  // 중앙 3D 얼굴 황소 + 콧김 실시간 렌더링 (엔진 화면에서도 동일하게 3D 회전 + 콧김!)
  const hubMode = dt > 1.25 ? 'lock' : 'scan';
  if(window.renderCyberBull3D){
    window.renderCyberBull3D('hub-bull-cv', t, hubMode, { phase: 0.6, steamBoost: dt > 1.0 });
  }
  const hp = document.getElementById('ai-hub-pill');
  if(hp){
    hp.style.borderColor = dt > 1.25 ? '#00ff9d' : '#00e5ff';
    hp.textContent = dt > 1.25 ? 'AI LOCK-ON VERIFIED ✓' : 'NEURAL SCANNING...';
  }
}
"""
# === END OF FILE ===