import os
import html
import time
import json
import shutil
import tempfile
import threading
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from config import (
    FIXED_SL_PCT,
    LONGTERM_SL_PCT,
    KST,
    to_float,
)
from video_assets_3d import (
    BRAND_NAME,
    WATERMARK_HANDLE,
    JP_TTS_VOICE,
    JP_TTS_RATE,
    EN_TTS_VOICE,
    EN_TTS_RATE,
    CHART_CSS_W,
    CHART_CSS_H,
    TOPBAR_H,
    CHART_BOX_H,
    BOTTOM_PANEL_H,
    FOOTER_H,
    VIDEO_W,
    VIDEO_H,
    IN_FPS,
    OUT_FPS,
    MAX_VIDEO_SEC,
    generate_sfx_pack,
    probe_audio_duration_sec,
    synth_voice_segment,
    encode_hd_mp4_with_sfx,
    build_coin_real_agent_nodes,
    build_bull_bot_html,
    get_bull_3d_js,
    AI_INTRO_CSS,
    build_ai_intro_html,
    get_ai_intro_js,
)
from post_templates import (
    VIDEO_FOOTER_NFA_KR,
    VIDEO_FOOTER_NFA_EN,
    fmt_price,
    _fmt_hold_duration,
    _safe_tp_triplet,
    build_x_hook_triplet,
    _unified_opening_spec,
    _unified_hook_spec,
    _unified_follow_spec,
    _rumble_en_channel_cta_spec,
)
from video_signal import (
    _get_lw_charts_script_tags,
    _ensure_playwright,
    _fetch_replay_klines_window,
)

LAST_REPLAY_VIDEO_ERROR = ""
_REPLAY_ERR_TLS = threading.local()
_REPLAY_ERR_LOCK = threading.Lock()


def _set_replay_video_error(msg=""):
    global LAST_REPLAY_VIDEO_ERROR
    val = str(msg or "")
    _REPLAY_ERR_TLS.msg = val
    with _REPLAY_ERR_LOCK:
        LAST_REPLAY_VIDEO_ERROR = val


def get_replay_video_error():
    if hasattr(_REPLAY_ERR_TLS, "msg"):
        return str(_REPLAY_ERR_TLS.msg or "")
    with _REPLAY_ERR_LOCK:
        return str(LAST_REPLAY_VIDEO_ERROR or "")


# =============================================================================
# 1. 사후 추적(익절) 리플레이 영상 나레이션 (X 한/일 · Rumble 영문 · '포착된 전략사유' 통일)
# =============================================================================
def _build_profit_narration_plan(close_info, entry_p, total_realized_pct, created_at, tmpdir, lang="kr_jp"):
    """
    [사후 추적 리플레이 영상 나레이션 · AI 엔진 2초 오프닝 + 포착된 전략사유 맨 마지막 배치]
    - TTS 전체 실패 시에도 무음 추정 길이로 6~7단계 자막 전체 유지
    """
    base = str(close_info.get("base_coin") or str(close_info.get("symbol", "")).replace("USDT", "")).upper()
    hook_ko = str(close_info.get("x_hook_ko") or "").strip()
    hook_jp = str(close_info.get("x_hook_jp") or "").strip()
    hook_en = str(close_info.get("x_hook_en") or "").strip()
    if not hook_ko or not hook_jp or not hook_en:
        t_ko, t_jp, t_en = build_x_hook_triplet(close_info)
        hook_ko = hook_ko or t_ko
        hook_jp = hook_jp or t_jp
        hook_en = hook_en or t_en

    entry_str = fmt_price(entry_p)
    entry_num = entry_str.replace(",", "")
    pct_str = f"{total_realized_pct:.2f}"
    pct_spoken = f"{total_realized_pct:.1f}"

    if lang == "en":
        voice, rate, gtts_lang = EN_TTS_VOICE, EN_TTS_RATE, "en"
        dt_utc = datetime.fromtimestamp(created_at, tz=timezone.utc)
        date_en = dt_utc.strftime("%b %d")
        date_en_spoken = dt_utc.strftime("%B %d")
        raw_specs = [
            _unified_opening_spec("en", step_str="1 / 7"),
            _unified_hook_spec(base, is_profit=True, lang="en", step_str="2 / 7"),
            {
                "step": "3 / 7", "tag": "PROFIT",
                "l1": f"Detected ${entry_str} · Reference Move +{pct_str}%",
                "l2": "Detected & captured on scanner ❤️",
                "sub": "",
                "tts_text": f"Detected price {entry_num} dollars. Detected and captured on the scanner with a plus {pct_spoken} percent move.",
            },
            {
                "step": "4 / 7", "tag": "SUPPORT",
                "l1": "If our scanner data was helpful to you, a coffee or server tip",
                "l2": "via TIP (Rumble Wallet) at the bottom right is a huge help ☕",
                "sub": "",
                "tts_text": "If our scanner data was helpful to you, supporting server costs or a cup of coffee using the TIP button with Rumble Wallet at the bottom right would be a huge help.",
            },
            _unified_follow_spec("en", step_str="5 / 7"),
            _rumble_en_channel_cta_spec(step_str="6 / 7"),
            {
                "step": "7 / 7", "tag": "REASON",
                "l1": f'{date_en}, detected on "{hook_en}"',
                "l2": f"Detected strategy reason for ${base} on {BRAND_NAME} 🎯",
                "sub": "",
                "tts_text": f"Here is the detected strategy reason. On {date_en_spoken}, {base} was detected on the scanner based on {hook_en}.",
            },
        ]
    else:
        voice, rate, gtts_lang = JP_TTS_VOICE, JP_TTS_RATE, "ja"
        dt_kst = datetime.fromtimestamp(created_at, tz=KST)
        date_ko, date_jp = f"{dt_kst.month}월 {dt_kst.day}일", f"{dt_kst.month}月{dt_kst.day}日"
        raw_specs = [
            _unified_opening_spec("kr_jp", step_str="1 / 6"),
            _unified_hook_spec(base, is_profit=True, lang="kr_jp", step_str="2 / 6"),
            {
                "step": "3 / 6", "tag": "PROFIT",
                "l1": f"감지가격 {entry_str} 달러 · 기준가 대비 +{pct_str}%",
                "l2": "스캐너 감지후 포착 완료❤️",
                "sub": f"検出価格 ${entry_str} · 基準価格比 +{pct_str}% · スキャナー捕捉完了 ❤️",
                "tts_text": f"検出価格、{entry_num}ドル。基準価格比、プラス{pct_spoken}パーセント。スキャナー捕捉完了しました。",
            },
            {
                "step": "4 / 6", "tag": "SUPPORT",
                "l1": "스캐너 데이터 참고에 도움이 되셨다면, 프로필 링크(Rumble)에서",
                "l2": "서버비·커피 한 잔 후원해주시면 큰 힘이 됩니다 ☕",
                "sub": "スキャナーデータのご参考になりましたら、プロフィールのRumbleリンクからご支援いただけると励みになります ☕",
                "tts_text": "スキャナーデータのご参考になりましたら、プロフィールのランブルリンクから、サーバー代やコーヒー一杯のご支援をいただけると、大きな励みになります。",
            },
            _unified_follow_spec("kr_jp", step_str="5 / 6"),
            {
                "step": "6 / 6", "tag": "REASON",
                "l1": f'{date_ko}, "{hook_ko}"',
                "l2": f"포착된 전략사유로 ${base} 종목이 감지되었습니다 🎯",
                "sub": f"【検出戦略理由】{date_jp}、「{hook_jp}」で{base}を検出",
                "tts_text": f"検出された戦略理由です。{date_jp}、「{hook_jp}」の理由で、{base}がスキャナーに検出されました。",
            },
        ]

    durs, paths = [], []
    tts_ok, tts_err = True, ""
    for idx, sp in enumerate(raw_specs):
        mp3_p = os.path.join(tmpdir, f"tts_seg_{lang}_{idx}.mp3")
        ok, err = synth_voice_segment(sp["tts_text"], mp3_p, voice=voice, rate=rate, gtts_lang=gtts_lang)
        if not ok:
            tts_ok, tts_err = False, err
            break
        durs.append(probe_audio_duration_sec(mp3_p, default_sec=3.5))
        paths.append(mp3_p)

    if not tts_ok or len(durs) != len(raw_specs):
        durs = [2.0, 3.8, 4.8, 5.2, 2.6, 2.8, 4.8] if lang == "en" else [2.0, 3.8, 4.8, 5.2, 2.6, 4.8]
        paths = [""] * len(raw_specs)

    play_start_sec = 4.0
    s0 = 0.35
    e0 = s0 + durs[0]

    s1 = max(e0 + 0.35, 2.50)
    e1 = s1 + durs[1]

    s2 = max(e1 + 1.10, 12.80)
    e2 = s2 + durs[2]

    play_end_sec = max(18.50, e2 + 0.70)

    s3 = max(e2 + 0.55, play_end_sec - 0.50)
    e3 = s3 + durs[3]

    starts = [s0, s1, s2, s3]
    ends = [e0, e1, e2, e3]
    cursor = e3
    for i in range(4, len(raw_specs)):
        si = cursor + 0.50
        ei = si + durs[i]
        starts.append(si)
        ends.append(ei)
        cursor = ei

    final_total_sec = max(30.0, cursor + 0.90)
    if final_total_sec > MAX_VIDEO_SEC:
        gap = 0.28
        s1 = max(e0 + gap, 2.40)
        e1 = s1 + durs[1]
        s2 = max(e1 + 0.55, 10.40)
        e2 = s2 + durs[2]
        play_end_sec = max(15.50, e2 + 0.45)
        s3 = max(e2 + gap, play_end_sec - 0.35)
        e3 = s3 + durs[3]
        starts, ends, cursor = [s0, s1, s2, s3], [e0, e1, e2, e3], e3
        for i in range(4, len(raw_specs)):
            si = cursor + gap
            ei = si + durs[i]
            starts.append(si)
            ends.append(ei)
            cursor = ei
        final_total_sec = max(cursor + 0.75, min(MAX_VIDEO_SEC, cursor + 0.90))

    ai_end_sec = play_start_sec
    ai_start_sec = max(2.0, ai_end_sec - 2.0)

    segments = []
    for i, sp in enumerate(raw_specs):
        segments.append({
            "step": sp["step"], "tag": sp["tag"],
            "l1": sp["l1"], "l2": sp["l2"], "sub": sp["sub"],
            "audio_path": paths[i], "audio_start": round(starts[i], 3),
            "audio_dur": round(durs[i], 3), "audio_end": round(ends[i], 3),
            "sub_start": round(0.0 if i == 0 else starts[i] - 0.14, 3),
            "sub_end": round(final_total_sec if i == len(raw_specs) - 1 else starts[i + 1] - 0.14, 3),
        })

    return {
        "segments": segments,
        "ai_start_sec": round(ai_start_sec, 3),
        "ai_end_sec": round(ai_end_sec, 3),
        "play_start_sec": round(play_start_sec, 3),
        "play_end_sec": round(play_end_sec, 3),
        "reason_start_sec": round(starts[-1], 3),
        "total_sec": round(final_total_sec, 3),
    }, final_total_sec, tts_ok, tts_err


# =============================================================================
# 2. 실전 <사후 추적 리플레이 영상> 렌더러
#    - 3차 저항선 노란색(#ffd166) 통일 · 가로 저항선 가격만 표기 · 손절선 '전략무효화'
# =============================================================================
def generate_profit_replay_videos_bundle(close_info, include_clean=True, lang="kr_jp"):
    _set_replay_video_error("")
    is_en = (str(lang).lower() == "en")

    if not shutil.which("ffmpeg"):
        _set_replay_video_error("ffmpeg 미설치")
        return None
    if not _ensure_playwright():
        _set_replay_video_error("Playwright 준비 실패")
        return None

    symbol = str(close_info.get("symbol", "")).upper().strip()
    base = str(close_info.get("base_coin") or symbol.replace("USDT", "")).upper()
    entry_p = to_float(close_info.get("entry_price"))
    if not symbol or entry_p <= 0:
        _set_replay_video_error(f"유효하지 않은 심볼/진입가({symbol}, {entry_p})")
        return None

    created_at = int(to_float(close_info.get("created_at"), 0))
    closed_at = int(to_float(close_info.get("closed_at"), time.time()))
    if created_at <= 0 or closed_at <= created_at:
        created_at = closed_at - 3600

    hold_minutes = max(1, int(to_float(close_info.get("hold_minutes"), (closed_at - created_at) // 60)))
    hold_hours = (closed_at - created_at) / 3600.0
    tf_ladder = [("1", "1m", 60, 860), ("5", "5m", 300, 480), ("15", "15m", 900, 480), ("60", "1H", 3600, 360), ("240", "4H", 14400, 600)]
    start_tier = 0 if hold_hours < 10.0 else (1 if hold_hours < 20.0 else (2 if hold_hours < 70.0 else (3 if hold_hours < 260.0 else 4)))

    created_ms, closed_ms = created_at * 1000, closed_at * 1000
    df_raw, tf_code, tf_label, step_sec, best_fallback = pd.DataFrame(), *tf_ladder[start_tier][:3], None
    for idx_t in range(start_tier, len(tf_ladder)):
        cand_code, cand_lbl, cand_step, cand_max = tf_ladder[idx_t]
        cand_df = _fetch_replay_klines_window(symbol, interval=cand_code, start_ms=created_ms - (85 * cand_step * 1000), end_ms=closed_ms + (2 * cand_step * 1000), max_bars=cand_max)
        if cand_df.empty or len(cand_df) < 10:
            continue
        if best_fallback is None:
            best_fallback = (cand_df, cand_code, cand_lbl, cand_step)
        if int(to_float(cand_df["timestamp"].iloc[0], 0)) <= (created_ms + cand_step * 1000 * 3):
            df_raw, tf_code, tf_label, step_sec = cand_df, cand_code, cand_lbl, cand_step
            break
    if df_raw.empty and best_fallback is not None:
        df_raw, tf_code, tf_label, step_sec = best_fallback
    if df_raw.empty:
        _set_replay_video_error(f"{symbol} {tf_label} 캔들 데이터 API 조회 실패")
        return None

    df = df_raw.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp", ascending=True).reset_index(drop=True)
    try:
        ratio_c = df["close"].astype(float) / entry_p
        df_clean = df[(ratio_c >= 0.20) & (ratio_c <= 15.0)].reset_index(drop=True)
        if len(df_clean) >= 6:
            df = df_clean
    except Exception:
        pass

    df["ma5"] = df["close"].rolling(5, min_periods=2).mean()
    df["ma9"] = df["close"].rolling(9, min_periods=3).mean()
    df["ma20"] = df["close"].rolling(20, min_periods=5).mean()

    ts_arr = df["timestamp"].astype("int64").values
    entry_matches, exit_matches = np.where(ts_arr <= created_ms)[0], np.where(ts_arr <= closed_ms)[0]
    entry_abs = int(entry_matches[-1]) if len(entry_matches) > 0 else 0
    exit_abs = int(exit_matches[-1]) if len(exit_matches) > 0 else (len(df) - 1)
    if exit_abs < entry_abs:
        exit_abs = min(len(df) - 1, entry_abs)

    post_count = (exit_abs - entry_abs) + 1
    pre_bars = 44 if post_count <= 90 else (34 if post_count <= 220 else 26)
    slice_start = max(0, entry_abs - pre_bars)
    df_win = df.iloc[slice_start : exit_abs + 1].reset_index(drop=True)
    if len(df_win) < 4:
        _set_replay_video_error(f"{symbol} 리플레이 구간 캔들 부족({len(df_win)}개)")
        return None

    entry_idx, exit_idx = max(0, entry_abs - slice_start), len(df_win) - 1
    is_long = bool(close_info.get("is_long_term") or close_info.get("track_type") == "TRACK_D")
    track_type = str(close_info.get("track_type", "TRACK_A"))
    close_type = str(close_info.get("close_type", "TP3_TRAILING"))
    sl_pct = int(round(to_float(close_info.get("sl_pct"), LONGTERM_SL_PCT if is_long else FIXED_SL_PCT)))
    sl_p = to_float(close_info.get("initial_stop_price"), entry_p * (1.0 - sl_pct / 100.0))
    tps_safe, _, _ = _safe_tp_triplet(close_info.get("tps"), None, entry_p)
    tp1_p, tp2_p, tp3_p = tps_safe[0], tps_safe[1], tps_safe[2]
    p1, p2, p3 = round((tp1_p - entry_p) / entry_p * 100.0, 1), round((tp2_p - entry_p) / entry_p * 100.0, 1), round((tp3_p - entry_p) / entry_p * 100.0, 1)

    max_high_val = max(to_float(close_info.get("max_high_price"), entry_p), to_float(df_win["high"].max(), entry_p))
    exit_p = to_float(close_info.get("exit_price"), to_float(df_win["close"].iloc[-1], entry_p))
    total_realized_pct = round(to_float(close_info.get("realized_weighted_pct"), max(p1, (exit_p - entry_p) / entry_p * 100.0)), 2)
    max_fav_val = round(max(to_float(close_info.get("max_favorable_pct"), total_realized_pct), (max_high_val - entry_p) / entry_p * 100.0), 1)

    tz_use = timezone.utc if is_en else KST
    tz_offset_sec = 0 if is_en else (9 * 3600)
    tz_suffix = "UTC" if is_en else "KST"

    hold_str = _fmt_hold_duration(hold_minutes, lang="en" if is_en else "kr_jp")
    entry_dt_str = datetime.fromtimestamp(created_at, tz=tz_use).strftime(f"%Y-%m-%d %H:%M{' UTC' if is_en else ''}")
    exit_dt_str = datetime.fromtimestamp(closed_at, tz=tz_use).strftime(f"%Y-%m-%d %H:%M{' UTC' if is_en else ''}")

    win_low = min(to_float(df_win["low"].min(), entry_p * 0.94), sl_p, entry_p)
    win_high = max(to_float(df_win["high"].max(), entry_p * 1.15), tp2_p, exit_p)
    if close_type == "TP3_TRAILING" or max_high_val >= tp3_p * 0.92:
        win_high = max(win_high, tp3_p)
    y_span = max(win_high - win_low, entry_p * 0.05)
    y_min_anchor, y_max_anchor = win_low - (y_span * 0.28), win_high + (y_span * 0.46)

    candles_js, vol_js, ma5_js, ma9_js, ma20_js, time_strs = [], [], [], [], [], []
    last_ts_sec = -1
    for _, row in df_win.iterrows():
        ts_ms = to_float(row["timestamp"])
        ts_sec = int(ts_ms // 1000) + tz_offset_sec
        if ts_sec <= last_ts_sec:
            ts_sec = last_ts_sec + step_sec
        last_ts_sec = ts_sec
        o_v, h_v, l_v, c_v, v_v = to_float(row["open"]), to_float(row["high"]), to_float(row["low"]), to_float(row["close"]), to_float(row["volume"])
        candles_js.append({"time": ts_sec, "open": o_v, "high": h_v, "low": l_v, "close": c_v})
        vol_js.append({"time": ts_sec, "value": v_v, "color": "rgba(38,166,154,0.38)" if c_v >= o_v else "rgba(239,83,80,0.38)"})
        ma5_js.append({"time": ts_sec, "value": to_float(row["ma5"])} if pd.notna(row.get("ma5")) else None)
        ma9_js.append({"time": ts_sec, "value": to_float(row["ma9"])} if pd.notna(row.get("ma9")) else None)
        ma20_js.append({"time": ts_sec, "value": to_float(row["ma20"])} if pd.notna(row.get("ma20")) else None)
        time_strs.append(datetime.fromtimestamp(ts_ms / 1000.0, tz=tz_use).strftime(f"%Y-%m-%d %H:%M {tz_suffix}"))

    hit1_i = hit2_i = hit3_i = None
    for idx_i in range(entry_idx, exit_idx + 1):
        b = candles_js[idx_i]
        if hit1_i is None and b["high"] >= tp1_p:
            hit1_i = idx_i
        if hit2_i is None and (b["close"] >= tp2_p or b["high"] >= tp3_p):
            hit2_i = idx_i
        if hit3_i is None and b["high"] >= tp3_p:
            hit3_i = idx_i

    tail_bars = max(5, min(42, int(round(len(candles_js) * 0.08))))
    ws_tail = [{"time": candles_js[-1]["time"] + (i * step_sec)} for i in range(1, tail_bars + 1)]
    decimals = 6 if entry_p < 0.01 else (5 if entry_p < 1 else (4 if entry_p < 10 else (3 if entry_p < 1000 else 2)))

    pos_badge = "LONG-TERM REPLAY" if is_long else f"{track_type.replace('_', ' ')} REPLAY"
    price_diff_abs = abs(exit_p - entry_p)
    price_diff_prefix = "+" if exit_p >= entry_p else "-"
    exit_headline = f"+{total_realized_pct:.2f}% ({price_diff_prefix}{fmt_price(price_diff_abs)}) · {hold_str}"
    measure_text = f"{price_diff_prefix}{fmt_price(price_diff_abs)} (+{total_realized_pct:.2f}%)"

    ui_footer = VIDEO_FOOTER_NFA_EN if is_en else VIDEO_FOOTER_NFA_KR
    ui_init_step = "1 / 7" if is_en else "1 / 6"
    ui_stages = {
        "tp3": "🚀 3rd Resistance Reached · Trend Tracking" if is_en else "🚀 3차 저항선 도달 · 추세 추적",
        "tp2": "📊 2nd Resistance Reached · Breakout" if is_en else "📊 2차 저항선 도달 · 돌파",
        "tp1": "✅ 1st Resistance Reached" if is_en else "✅ 1차 저항선 도달",
    }
    line_titles = {
        "tp3": "",
        "tp2": "",
        "tp1": "",
        "sl": "Invalidation" if is_en else "전략무효화",
    }
    ai_nodes = build_coin_real_agent_nodes(close_info, is_profit=True, tp3_pct=max_fav_val, sl_pct=sl_pct, real_pct=total_realized_pct)

    js_errors = []
    try:
        from playwright.sync_api import sync_playwright
        with tempfile.TemporaryDirectory() as tmpdir:
            sfx = generate_sfx_pack(tmpdir)
            plan, final_total_sec, tts_ok, tts_err = _build_profit_narration_plan(
                close_info, entry_p, total_realized_pct, created_at, tmpdir, lang=lang
            )

            segments = plan["segments"]
            ai_start_sec = plan["ai_start_sec"]
            ai_end_sec = plan["ai_end_sec"]
            play_start_sec = plan["play_start_sec"]
            play_end_sec = plan["play_end_sec"]
            reason_start_sec = plan["reason_start_sec"]
            final_total_sec = plan["total_sec"]

            total_frames = max(320, int(round(final_total_sec * IN_FPS)))

            def _bar_to_sec(bi):
                if bi is None:
                    return None
                return play_start_sec + ((bi - entry_idx) / max(1, exit_idx - entry_idx)) * (play_end_sec - play_start_sec)

            tts_tracks = [(s["audio_path"], s["audio_start"], 1.22) for s in segments if s.get("audio_path")] if tts_ok else []
            sfx_tracks = [
                (sfx["whoosh"], ai_start_sec, 0.28),
                (sfx["tick"], ai_start_sec + 0.35, 0.22),
                (sfx["tick"], ai_start_sec + 0.85, 0.20),
                (sfx["lock"], ai_start_sec + 1.15, 0.30),
                (sfx["lock"], reason_start_sec, 0.24),
            ]
            for k, bi, vol in (("tp1", hit1_i, 0.30), ("tp2", hit2_i, 0.32), ("tp3", hit3_i, 0.38)):
                ts_ev = _bar_to_sec(bi)
                if ts_ev is not None:
                    sfx_tracks.append((sfx[k], ts_ev, vol))

            sub_meta_js = [
                {
                    "step": s["step"], "tag": s["tag"], "l1": s["l1"], "l2": s["l2"], "sub": s["sub"],
                    "a0": s["audio_start"], "a1": s["audio_end"], "s0": s["sub_start"], "s1": s["sub_end"],
                }
                for s in segments
            ]

            cfg_obj = {
                "candles": candles_js, "vols": vol_js, "ma5": ma5_js, "ma9": ma9_js, "ma20": ma20_js,
                "tAll": time_strs, "wsTail": ws_tail,
                "entryIdx": entry_idx, "exitIdx": exit_idx,
                "entryP": entry_p, "exitP": exit_p, "tp1P": tp1_p, "tp2P": tp2_p, "tp3P": tp3_p, "slP": sl_p,
                "p1": p1, "p2": p2, "p3": p3, "slPct": sl_pct, "realPct": total_realized_pct,
                "hit1T": _bar_to_sec(hit1_i) if hit1_i is not None else -99.0,
                "hit2T": _bar_to_sec(hit2_i) if hit2_i is not None else -99.0,
                "hit3T": _bar_to_sec(hit3_i) if hit3_i is not None else -99.0,
                "yMin": y_min_anchor, "yMax": y_max_anchor, "decimals": decimals,
                "inFps": IN_FPS, "totalFrames": total_frames,
                "aiStart": ai_start_sec, "aiEnd": ai_end_sec,
                "playStart": play_start_sec, "playEnd": play_end_sec,
                "segs": sub_meta_js, "uiS": ui_stages, "lineT": line_titles, "aiNodes": ai_nodes,
            }

            intro_html = build_ai_intro_html(
                f"${base}USDT.P",
                f"TRACKING CLOSED · +{total_realized_pct:.2f}%",
                is_profit=True,
                footer_stat=f"⚡ DETECTED ${fmt_price(entry_p)} → PEAK +{max_fav_val:.1f}% → END +{total_realized_pct:.2f}% · TELEMETRY",
            )
            wave_bars = "".join('<div class="wbar"></div>' for _ in range(14))
            sub_jp_display = "none" if is_en else "block"
            zone_legend_lbl = "■ RES / INVALIDATION" if is_en else "■ 저항 · 전략무효화 구간"

            html_tpl = """<!DOCTYPE html><html><head><meta charset="utf-8">__LW_JS__
<style>
*{box-sizing:border-box;margin:0;padding:0;-webkit-font-smoothing:antialiased}
body{background:#0b101d;font-family:'Noto Sans CJK KR','Noto Sans KR','Noto Sans CJK JP','Segoe UI',-apple-system,Roboto,sans-serif;color:#d1d4dc;width:960px;height:1280px;overflow:hidden}
.tv-wrap{width:960px;height:1280px;background:#0b101d;display:flex;flex-direction:column}
/* 상단 종목명 헤더 (84px) */
.tv-topbar{height:__TOP_H__px;background:#141b2c;border-bottom:1px solid #24304a;display:flex;flex-direction:column;justify-content:center;gap:4px;padding:6px 18px}
.tb-row{display:flex;align-items:center;justify-content:space-between}
.tv-left,.tv-right{display:flex;align-items:center;gap:8px}
.tv-symbol{font-size:23px;font-weight:900;color:#fff}.tv-tf-badge{background:#233150;color:#e0e7f1;font-size:12px;font-weight:800;padding:3px 8px;border-radius:5px}
.tv-replay-pill{background:linear-gradient(90deg,#059669,#00e676);color:#06121b;font-size:12px;font-weight:900;padding:3px 10px;border-radius:6px}
.tv-handle-pill{background:rgba(255,255,255,0.08);border:1px solid #3d4862;color:#f0f6ff;font-size:12px;font-weight:800;padding:3px 9px;border-radius:6px}
.tv-ohlc{display:flex;gap:10px;font-size:12.5px;font-weight:700;color:#94a3b8}.tv-val-up{color:#26a69a}.tv-val-dn{color:#ef5350}
/* 메인 차트 박스 (820px) */
#chart-box{position:relative;width:960px;height:__CHART_H__px;overflow:hidden;border:4px solid transparent}
.tv-ma-legend{position:absolute;top:10px;left:14px;z-index:20;display:flex;flex-wrap:wrap;gap:12px;font-size:12px;font-weight:700;background:rgba(11,16,29,0.88);padding:5px 11px;border-radius:6px;border:1px solid #24304a}
/* 반투명 그린/레드 존 (상단 노란 3차 저항선 시인성 확보 위해 border-top 제거) */
#zone-overlay{position:absolute;inset:0;pointer-events:none;z-index:12;overflow:hidden}
.tv-zone-green{position:absolute;background:linear-gradient(180deg,rgba(16,185,129,0.22) 0%,rgba(16,185,129,0.10) 100%);border-bottom:1px solid rgba(52,211,153,0.45)}
.tv-zone-red{position:absolute;background:linear-gradient(180deg,rgba(239,68,68,0.12) 0%,rgba(239,68,68,0.24) 100%);border-bottom:1.5px solid rgba(248,113,113,0.65)}
.live-hud{position:absolute;top:40px;left:50%;transform:translateX(-50%);z-index:25;display:flex;flex-direction:column;align-items:center;gap:8px;pointer-events:none}
.pnl-pill{background:rgba(10,16,28,0.92);border:2.5px solid #26a69a;border-radius:14px;padding:9px 28px;display:flex;flex-direction:column;align-items:center;min-width:232px;box-shadow:0 10px 28px rgba(0,0,0,0.55)}
.pnl-label{font-size:13px;font-weight:900;color:#94a3b8;letter-spacing:2px}.pnl-val{font-size:44px;font-weight:900;color:#00e676;line-height:1.1;margin-top:2px}
.stage-pill{background:rgba(41,98,255,0.28);border:1.5px solid #4cc9f0;color:#e0f7fa;font-size:15px;font-weight:800;padding:6px 16px;border-radius:999px;display:none;white-space:nowrap}
#fx-canvas{position:absolute;inset:0;width:960px;height:__CHART_H__px;pointer-events:none;z-index:29}
#result-overlay{position:absolute;inset:0;pointer-events:none;z-index:30;opacity:0}
#arc-svg{position:absolute;inset:0;width:960px;height:__CHART_H__px;overflow:visible}
.tv-callout{position:absolute;background:linear-gradient(135deg,#2962ff 0%,#1d4ed8 100%);color:#fff;border-radius:12px;box-shadow:0 12px 28px rgba(0,0,0,0.62);white-space:nowrap}
.tv-callout-exit{padding:11px 18px}.tv-callout-exit .co-main{font-size:23px;font-weight:900}.tv-callout-exit .co-sub{font-size:16px;font-weight:800;color:#e8f0ff;margin-top:4px;display:flex;gap:12px}
.tv-callout-entry{padding:10px 16px}.tv-callout-entry .co-main{font-size:20px;font-weight:900}.tv-callout-entry .co-sub{font-size:15px;font-weight:700;color:#e0ecff;margin-top:3px}
.co-caret-down{position:absolute;bottom:-9px;width:0;height:0;border-left:9px solid transparent;border-right:9px solid transparent;border-top:9px solid #1f52df}
.co-caret-up{position:absolute;top:-9px;width:0;height:0;border-left:9px solid transparent;border-right:9px solid transparent;border-bottom:9px solid #2962ff}
/* 3차 저항선 우측 배치 로열 블루(#2962ff) 가격폭 측정 박스 */
.tv-measure-box{position:absolute;background:#2962ff;border:1.5px solid #60a5fa;color:#ffffff;border-radius:8px;padding:6px 12px;font-size:14px;font-weight:900;white-space:nowrap;box-shadow:0 6px 18px rgba(41,98,255,0.50);transform:translate(0,-100%);opacity:0}
/* 하단 대형 황소 + 우측 자막 (344px) */
#bottom-panel{height:__BOT_H__px;width:960px;background:linear-gradient(180deg,#101728 0%,#080c16 100%);border-top:2px solid #24324f;padding:10px 18px 10px 10px;display:flex;align-items:center;gap:14px}
.bot-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;width:278px;height:100%;flex-shrink:0}
.bot-tag{margin-top:-10px;font-size:12.5px;font-weight:900;color:#00e5ff;background:rgba(6,12,24,0.92);border:1.4px solid rgba(0,229,255,0.60);padding:3px 14px;border-radius:999px;letter-spacing:0.6px;position:relative;z-index:2}
.sub-col{flex:1;height:100%;display:flex;flex-direction:column;justify-content:center;gap:8px;padding-left:6px}
.sub-top-bar{display:flex;align-items:center;justify-content:space-between;padding:0 4px}
.sub-step{background:rgba(255,255,255,0.08);border:1px solid #3a4664;color:#cbd5e1;font-size:13px;font-weight:800;padding:4px 12px;border-radius:999px}
.wave-wrap{display:flex;align-items:center;gap:4px;height:26px;padding:4px 12px;background:rgba(0,229,255,0.08);border:1px solid rgba(0,229,255,0.38);border-radius:999px}
.wbar{width:4px;height:6px;border-radius:3px;background:linear-gradient(180deg,#00e5ff,#00e676)}
.sub-box{flex:1;background:rgba(20,28,46,0.96);border:2px solid rgba(76,201,240,0.48);border-radius:18px;padding:18px 20px;text-align:center;box-shadow:0 10px 26px rgba(0,0,0,0.45);display:flex;flex-direction:column;gap:10px;justify-content:center}
.sub-l1{font-size:23px;font-weight:900;color:#fff;line-height:1.35;word-break:keep-all;text-shadow:0 2px 6px rgba(0,0,0,0.55)}
.sub-l2{font-size:21px;font-weight:900;color:#ffd166;line-height:1.32;word-break:keep-all;text-shadow:0 2px 6px rgba(0,0,0,0.55)}
.sub-jp{display:__SUB_JP_DISP__;font-size:15px;font-weight:700;color:#93c5fd;line-height:1.34;border-top:1px solid rgba(255,255,255,0.10);padding-top:8px;word-break:keep-all}
.tv-footer{height:__FOOT_H__px;background:#070a12;border-top:1px solid #1c2436;display:flex;align-items:center;justify-content:space-between;padding:0 18px;font-size:11.5px;color:#8e94a4;font-weight:600}
.prog-wrap{width:150px;height:5px;background:#1e2638;border-radius:3px;overflow:hidden}.prog-fill{height:100%;width:0%;background:linear-gradient(90deg,#2563eb,#00e676)}
__AI_INTRO_CSS__
</style></head><body><div class="tv-wrap">
  <div class="tv-topbar">
    <div class="tb-row"><div class="tv-left"><span class="tv-symbol">__SYM__</span><span class="tv-tf-badge">__TFLBL__ · REPLAY</span></div><div class="tv-right"><span class="tv-replay-pill">__POS_BADGE__</span><span class="tv-handle-pill">__HANDLE__</span></div></div>
    <div class="tb-row"><div class="tv-ohlc"><span>O <span id="oh-o" class="tv-val-up">-</span></span><span>H <span id="oh-h" class="tv-val-up">-</span></span><span>L <span id="oh-l" class="tv-val-up">-</span></span><span>C <span id="oh-c" class="tv-val-up">-</span></span></div><span id="top-time" style="font-size:12px;font-weight:700;color:#b2b5be">-</span></div>
  </div>
  <div id="chart-box">
    <div class="tv-ma-legend"><span style="color:#00e5ff">● MA(5) <span id="lg-m5">-</span></span><span style="color:#ffd166">● MA(9) <span id="lg-m9">-</span></span><span style="color:#2962ff">● MA(20) <span id="lg-m20">-</span></span><span style="color:#10b981">__ZONE_LBL__</span></div>
    <div id="zone-overlay"></div>
    <div class="live-hud" id="live-hud"><div class="pnl-pill" id="pnl-box"><span class="pnl-label">CHANGE</span><span class="pnl-val" id="pnl-val">+0.0%</span></div><div id="stage-pill" class="stage-pill"></div></div>
    <canvas id="fx-canvas" width="960" height="__CHART_H__"></canvas>
    <div id="result-overlay">
      <svg id="arc-svg" viewBox="0 0 960 __CHART_H__">
        <line id="exit-guide" x1="0" y1="0" x2="0" y2="0" stroke="#60a5fa" stroke-width="2.2" stroke-dasharray="5,4" opacity="0"/>
        <line id="entry-guide" x1="0" y1="0" x2="0" y2="0" stroke="#60a5fa" stroke-width="2.2" stroke-dasharray="5,4" opacity="0"/>
        <path id="arc-path" d="" fill="none" stroke="#2962ff" stroke-width="4.4" stroke-linecap="round"/>
        <circle id="dot-entry" cx="0" cy="0" r="6.5" fill="#2962ff" stroke="#fff" stroke-width="2.2"/>
        <circle id="dot-exit" cx="0" cy="0" r="6.5" fill="#2962ff" stroke="#fff" stroke-width="2.2"/>
        <polygon id="arc-head" points="0,0 -15,-7 -11,0 -15,7" fill="#3b82f6" stroke="#fff" stroke-width="0.8"/>
      </svg>
      <div id="callout-exit" class="tv-callout tv-callout-exit"><div class="co-main">__EXIT_HEAD__</div><div class="co-sub"><span>END $__EXIT_P__</span><span>🕒 __EXIT_DT__</span></div><div id="caret-exit" class="co-caret-down"></div></div>
      <div id="callout-entry" class="tv-callout tv-callout-entry"><div id="caret-entry" class="co-caret-up"></div><div class="co-main">DETECT $__ENTRY_P__</div><div class="co-sub">🕒 __ENTRY_DT__</div></div>
      <div id="measure-box" class="tv-measure-box">__MEASURE_TXT__</div>
    </div>
    __AI_INTRO_HTML__
  </div>
  <div id="bottom-panel">
    __BULL_BOT_HTML__
    <div class="sub-col">
      <div class="sub-top-bar">
        <span class="sub-step" id="sub-step">__INIT_STEP__</span>
        <div class="wave-wrap">__WAVE_BARS__</div>
      </div>
      <div class="sub-box" id="sub-box"><div class="sub-l1" id="sub-l1"></div><div class="sub-l2" id="sub-l2"></div><div class="sub-jp" id="sub-jp"></div></div>
    </div>
  </div>
  <div class="tv-footer"><span>__UI_FOOTER__</span><div class="prog-wrap"><div class="prog-fill" id="prog-fill"></div></div></div>
</div>
<script>
const C = __CFG_JSON__;
__BULL_3D_JS__
function fmtP(v){if(!v||v<=0)return'0.0000';return v>=1000?v.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}):v.toFixed(C.decimals);}
function fmtReal(v){return fmtP(v);}
const pf={type:'custom',minMove:Math.pow(10,-C.decimals),formatter:fmtP};
const HEART_SVG='<svg style="display:inline-block;width:0.95em;height:0.95em;vertical-align:-0.12em;margin-left:4px" viewBox="0 0 24 24" fill="#ff3b5c"><path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/></svg>';
const COFFEE_SVG='<svg style="display:inline-block;width:1.0em;height:1.0em;vertical-align:-0.14em;margin-left:5px" viewBox="0 0 24 24" fill="none"><path d="M4 9h12v5a5 5 0 0 1-5 5H9a5 5 0 0 1-5-5V9z" fill="#d97706" stroke="#fde68a" stroke-width="1.6"/><path d="M16 10h2.2a2.3 2.3 0 0 1 0 4.6H16" stroke="#fde68a" stroke-width="1.8" stroke-linecap="round"/><path d="M8 6.2c0-1 .8-1.4.8-2.2M11.5 6.2c0-1 .8-1.4.8-2.2" stroke="#fde68a" stroke-width="1.6" stroke-linecap="round"/><path d="M3 21h14" stroke="#fde68a" stroke-width="1.8" stroke-linecap="round"/></svg>';
function setTextWithIcons(el,txt){
  const s=String(txt||'');
  if(s.indexOf('❤️')===-1&&s.indexOf('☕')===-1){el.textContent=s;return;}
  const esc=s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  el.innerHTML=esc.split('❤️').join(HEART_SVG).split('☕').join(COFFEE_SVG);
}

const chart=LightweightCharts.createChart(document.getElementById('chart-box'),{
  width:952,height:__CHART_INNER_H__,
  layout:{background:{type:'solid',color:'#0b101d'},textColor:'#d1d4dc',fontSize:12},
  grid:{vertLines:{color:'#162033'},horzLines:{color:'#162033'}},
  watermark:{visible:true,fontSize:60,horzAlign:'center',vertAlign:'center',color:'rgba(209,212,220,0.13)',text:'__HANDLE__',fontStyle:'bold'},
  rightPriceScale:{borderColor:'#24304a',scaleMargins:{top:0.06,bottom:0.09},entireTextOnly:true,ticksVisible:true,minimumWidth:78},
  timeScale:{borderColor:'#24304a',timeVisible:true,rightOffset:2},
  localization:{locale:'en-US',priceFormatter:fmtP}
});
const candleSeries=chart.addCandlestickSeries({upColor:'#26a69a',downColor:'#ef5350',borderUpColor:'#26a69a',borderDownColor:'#ef5350',wickUpColor:'#26a69a',wickDownColor:'#ef5350',priceLineVisible:false,lastValueVisible:false,priceFormat:pf});
chart.addLineSeries({color:'rgba(0,0,0,0)',lineWidth:1,priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false,priceFormat:pf}).setData([{time:C.candles[0].time,value:C.yMin},{time:C.wsTail[C.wsTail.length-1].time,value:C.yMax}]);
const ma5Series=chart.addLineSeries({color:'#00e5ff',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false,priceFormat:pf});
const ma9Series=chart.addLineSeries({color:'#ffd166',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false,priceFormat:pf});
const ma20Series=chart.addLineSeries({color:'#2962ff',lineWidth:2.2,priceLineVisible:false,lastValueVisible:false,priceFormat:pf});
const volSeries=chart.addHistogramSeries({priceFormat:{type:'volume'},priceScaleId:'vol_scale',priceLineVisible:false,lastValueVisible:false});
chart.priceScale('vol_scale').applyOptions({scaleMargins:{top:0.90,bottom:0.0}});
[
  {p:C.tp3P,c:'#ffd166',t:C.lineT.tp3},
  {p:C.tp2P,c:'#06d6a0',t:C.lineT.tp2},
  {p:C.tp1P,c:'#4cc9f0',t:C.lineT.tp1},
  {p:C.slP,c:'#ef476f',t:C.lineT.sl}
].forEach(x=>candleSeries.createPriceLine({price:x.p,color:x.c,lineWidth:2,lineStyle:2,axisLabelVisible:true,title:x.t}));
candleSeries.setData(C.candles.concat(C.wsTail));chart.timeScale().fitContent();

const elO=document.getElementById('oh-o'),elH=document.getElementById('oh-h'),elL=document.getElementById('oh-l'),elC=document.getElementById('oh-c'),elTime=document.getElementById('top-time'),elM5=document.getElementById('lg-m5'),elM9=document.getElementById('lg-m9'),elM20=document.getElementById('lg-m20');
const elHud=document.getElementById('live-hud'),elPnl=document.getElementById('pnl-val'),elPnlBox=document.getElementById('pnl-box'),elStage=document.getElementById('stage-pill'),elProg=document.getElementById('prog-fill'),cbox=document.getElementById('chart-box');
const elOverlay=document.getElementById('result-overlay'),elArcPath=document.getElementById('arc-path'),elArcHead=document.getElementById('arc-head'),elExitGuide=document.getElementById('exit-guide'),elEntryGuide=document.getElementById('entry-guide'),elDotEntry=document.getElementById('dot-entry'),elDotExit=document.getElementById('dot-exit'),elCoExit=document.getElementById('callout-exit'),elCoEntry=document.getElementById('callout-entry'),elCaretExit=document.getElementById('caret-exit'),elCaretEntry=document.getElementById('caret-entry');
const elMBox=document.getElementById('measure-box');
const elSubStep=document.getElementById('sub-step'),elSubL1=document.getElementById('sub-l1'),elSubL2=document.getElementById('sub-l2'),elSubJp=document.getElementById('sub-jp'),elSubBox=document.getElementById('sub-box');
const fx=document.getElementById('fx-canvas').getContext('2d');
let arcTotalLen=1,geometryReady=false,showExitGuide=false,showEntryGuide=false;

const parts=[];
for(let i=0;i<70;i++){
  const ang=(i/70)*Math.PI*2+(i%7)*0.11, spd=90+(i*37%210);
  const cols=['#00e5ff','#00e676','#ffd166','#38bdf8','#ffffff','#06d6a0'];
  parts.push({ang,spd,sz:3+(i%5),col:cols[i%cols.length],spin:(i%2?1:-1)*(2+i%4)});
}

function setupResultOverlayGeometry(){
  const psW=(chart.priceScale('right')&&chart.priceScale('right').width)?chart.priceScale('right').width():86;
  const plotRight=Math.max(360,952-(psW||86)-8),totalSlots=C.candles.length+C.wsTail.length;
  let x1=chart.timeScale().timeToCoordinate(C.candles[C.entryIdx].time),x2=chart.timeScale().timeToCoordinate(C.candles[C.exitIdx].time);
  if(x1===null||!isFinite(x1))x1=32+(C.entryIdx/Math.max(1,totalSlots))*(plotRight-64);
  if(x2===null||!isFinite(x2))x2=32+(C.exitIdx/Math.max(1,totalSlots))*(plotRight-64);
  let y1=candleSeries.priceToCoordinate(C.entryP),y1Low=candleSeries.priceToCoordinate(C.candles[C.entryIdx].low),y2=candleSeries.priceToCoordinate(C.exitP),y2High=candleSeries.priceToCoordinate(C.candles[C.exitIdx].high),yTp3=candleSeries.priceToCoordinate(C.tp3P),ySl=candleSeries.priceToCoordinate(C.slP);
  if(y1===null||!isFinite(y1))y1=550;if(y1Low===null||!isFinite(y1Low))y1Low=y1;if(y2===null||!isFinite(y2))y2=255;if(y2High===null||!isFinite(y2High))y2High=y2;if(yTp3===null||!isFinite(yTp3))yTp3=y2;if(ySl===null||!isFinite(ySl))ySl=y1+75;
  y1=Math.max(110,Math.min(685,y1));y1Low=Math.max(y1,Math.min(695,y1Low));y2=Math.max(115,Math.min(625,y2));y2High=Math.max(90,Math.min(y2,y2High));
  let peakY=y2High;for(let i=C.entryIdx;i<=C.exitIdx;i++){const hy=candleSeries.priceToCoordinate(C.candles[i].high);if(hy!==null&&isFinite(hy)&&hy<peakY)peakY=hy;}

  // 반투명 그린 존(감지가격~최고/종료) + 반투명 레드 존(감지가격~전략무효화)
  try{
    const zOv=document.getElementById('zone-overlay');
    if(zOv){
      zOv.innerHTML='';
      const zStart=Math.max(12, x1);
      const zEnd=Math.max(zStart+60, plotRight - 6);
      const zW=zEnd - zStart;
      const topGreen=Math.min(y2, peakY);
      if(y1 > topGreen + 4){
        const gDiv=document.createElement('div');
        gDiv.className='tv-zone-green';
        gDiv.style.left=zStart.toFixed(1)+'px';
        gDiv.style.width=zW.toFixed(1)+'px';
        gDiv.style.top=topGreen.toFixed(1)+'px';
        gDiv.style.height=(y1 - topGreen).toFixed(1)+'px';
        zOv.appendChild(gDiv);
      }
      if(ySl > y1 + 4){
        const rDiv=document.createElement('div');
        rDiv.className='tv-zone-red';
        rDiv.style.left=zStart.toFixed(1)+'px';
        rDiv.style.width=zW.toFixed(1)+'px';
        rDiv.style.top=y1.toFixed(1)+'px';
        rDiv.style.height=(ySl - y1).toFixed(1)+'px';
        zOv.appendChild(rDiv);
      }
    }
  }catch(e){}

  const dx=x2-x1,dy=y1-y2;
  const cx=(dx>=40)?Math.min(plotRight-14,x1+dx*0.90+14):Math.min(plotRight-14,Math.max(x1,x2)+64);
  const cy=(dx>=40)?Math.min(725,y1-dy*0.04+14):Math.min(725,y1-dy*0.25+16);
  elArcPath.setAttribute('d','M '+x1.toFixed(1)+' '+y1.toFixed(1)+' Q '+cx.toFixed(1)+' '+cy.toFixed(1)+' '+x2.toFixed(1)+' '+y2.toFixed(1));
  elDotEntry.setAttribute('cx',x1.toFixed(1));elDotEntry.setAttribute('cy',y1.toFixed(1));elDotExit.setAttribute('cx',x2.toFixed(1));elDotExit.setAttribute('cy',y2.toFixed(1));
  arcTotalLen=Math.max(1,elArcPath.getTotalLength());elArcPath.style.strokeDasharray=arcTotalLen.toFixed(1);

  const exitW=elCoExit.offsetWidth||360,exitH=elCoExit.offsetHeight||74;
  let exitLeft=Math.max(14,Math.min(plotRight-exitW-10,x2-exitW*0.52)),exitTop=Math.max(46,Math.min(y2,y2High,peakY+10)-exitH-46);
  elCoExit.style.left=exitLeft.toFixed(1)+'px';elCoExit.style.top=exitTop.toFixed(1)+'px';
  const exitCaretX=Math.max(16,Math.min(exitW-30,x2-exitLeft-9));elCaretExit.style.left=exitCaretX.toFixed(1)+'px';
  const exitTipX=exitLeft+exitCaretX+9,exitTipY=exitTop+exitH+9;
  if((y2-exitTipY)>14){elExitGuide.setAttribute('x1',exitTipX.toFixed(1));elExitGuide.setAttribute('y1',exitTipY.toFixed(1));elExitGuide.setAttribute('x2',x2.toFixed(1));elExitGuide.setAttribute('y2',(y2-7).toFixed(1));showExitGuide=true;}

  const entryW=elCoEntry.offsetWidth||240,entryH=elCoEntry.offsetHeight||66;
  let entryLeft=Math.max(14,Math.min(plotRight-entryW-10,x1-entryW*0.35)),entryTop=Math.min(782-entryH,Math.max(y1Low+44,exitTop+exitH+14));
  elCoEntry.style.left=entryLeft.toFixed(1)+'px';elCoEntry.style.top=entryTop.toFixed(1)+'px';
  const entryCaretX=Math.max(16,Math.min(entryW-30,x1-entryLeft-9));elCaretEntry.style.left=entryCaretX.toFixed(1)+'px';
  const entryTipX=entryLeft+entryCaretX+9,entryTipY=entryTop-9;
  if((entryTipY-y1)>16){elEntryGuide.setAttribute('x1',x1.toFixed(1));elEntryGuide.setAttribute('y1',(y1+7).toFixed(1));elEntryGuide.setAttribute('x2',entryTipX.toFixed(1));elEntryGuide.setAttribute('y2',entryTipY.toFixed(1));showEntryGuide=true;}

  // 로열 블루(#2962ff) 측정 박스: 3차 저항선 우측 배치 (상단 콜아웃과 세로 겹침 회피)
  const mBoxW = elMBox.offsetWidth || 168;
  const mLeft = Math.max(14, plotRight - mBoxW - 10);
  let mTop = Math.max(76, Math.min(720, yTp3 - 8));
  const overlapsExit = (mLeft < exitLeft + exitW + 8) && (mTop - 36 < exitTop + exitH + 8) && (mTop > exitTop - 8);
  if(overlapsExit){ mTop = Math.min(740, Math.max(exitTop + exitH + 42, yTp3 + 36)); }
  elMBox.style.left = mLeft.toFixed(1) + 'px';
  elMBox.style.top = mTop.toFixed(1) + 'px';
  geometryReady=true;
}

function setResultOverlayVisual(op,ap,sc){
  if(!geometryReady)setupResultOverlayGeometry();
  elOverlay.style.opacity=op.toFixed(2);if(op<=0.01)return;
  const p=Math.max(0.02,Math.min(1.0,ap)),curLen=arcTotalLen*p;
  elArcPath.style.strokeDashoffset=(arcTotalLen-curLen).toFixed(1);
  const pt=elArcPath.getPointAtLength(curLen),ptPrev=elArcPath.getPointAtLength(Math.max(0,curLen-3));
  elArcHead.setAttribute('transform','translate('+pt.x.toFixed(1)+','+pt.y.toFixed(1)+') rotate('+(Math.atan2(pt.y-ptPrev.y,pt.x-ptPrev.x)*180/Math.PI).toFixed(1)+')');
  elDotExit.style.opacity=(p>=0.95?'1':'0');
  const ba=sc?Math.min(1.0,op):0,er=(p>=0.85?ba:0);
  elCoEntry.style.opacity=ba.toFixed(2);elCoExit.style.opacity=er.toFixed(2);
  elEntryGuide.setAttribute('opacity',(showEntryGuide&&ba>0.5)?'0.80':'0');elExitGuide.setAttribute('opacity',(showExitGuide&&er>0.5)?'0.80':'0');
  elMBox.style.opacity = er.toFixed(2);
}

function drawFX(t, showIdx, hit1, hit2, hit3){
  fx.clearRect(0,0,960,__CHART_H__);
  const cx=chart.timeScale().timeToCoordinate(C.candles[showIdx].time)||620;
  const cy=candleSeries.priceToCoordinate(C.candles[showIdx].high)||235;
  let borderCol='transparent', glowCss='none';
  const pulse=(hitT, col, radMax)=>{
    if(hitT < 0) return false;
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
      if(C.hit3T > 0 && dt3>=0 && dt3<=2.6){
        const bx=480, by=215;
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

__AI_INTRO_JS__

window.__renderFrame=function(fi){
  const t = fi / C.inFps;
  const totalSec = C.totalFrames / C.inFps;
  const isThumb = (t < 2.0);
  const isIntroHold = (t >= 2.0 && t < C.playStart);
  const isPlay = (t >= C.playStart && t <= C.playEnd);
  const isLoop = (t > totalSec - 0.65);

  let seg = C.segs.length ? C.segs[C.segs.length-1] : {step:'',tag:'PROFIT',l1:'DETECT $'+fmtP(C.entryP),l2:'+'+C.realPct.toFixed(2)+'%',sub:''};
  for(const s of C.segs){ if(t >= s.s0 && t < s.s1){ seg = s; break; } }
  elSubStep.textContent = seg.step || '';
  setTextWithIcons(elSubL1, seg.l1);
  setTextWithIcons(elSubL2, seg.l2);
  setTextWithIcons(elSubJp, seg.sub || '');
  if(seg.tag === 'SUPPORT'){
    elSubL1.style.fontSize='20px'; elSubL2.style.fontSize='19.5px'; elSubJp.style.fontSize='14px';
    elSubL2.style.color='#fde68a'; elSubBox.style.borderColor='rgba(253,230,138,0.62)';
  } else if(seg.tag === 'REASON'){
    elSubL1.style.fontSize='20.5px'; elSubL2.style.fontSize='20px'; elSubJp.style.fontSize='14.5px';
    elSubL2.style.color='#00ff9d'; elSubBox.style.borderColor='rgba(0,255,157,0.72)';
  } else if(seg.tag === 'HOOK'){
    elSubL1.style.fontSize='22px'; elSubL2.style.fontSize='20px'; elSubJp.style.fontSize='14.8px';
    elSubL2.style.color='#38bdf8'; elSubBox.style.borderColor='rgba(56,189,248,0.68)';
  } else {
    elSubL1.style.fontSize='23px'; elSubL2.style.fontSize='21px'; elSubJp.style.fontSize='15px';
    elSubL2.style.color = (seg.tag==='PROFIT') ? '#00e676' : ((seg.tag==='CHANNEL') ? '#4cc9f0' : '#ffd166');
    elSubBox.style.borderColor='rgba(76,201,240,0.48)';
  }

  let showIdx = C.entryIdx, frac = 1.0;
  const postSteps = Math.max(1, C.exitIdx - C.entryIdx);
  if(isThumb || t > C.playEnd){ showIdx = C.exitIdx; elProg.style.width = isThumb ? '0%' : '100%'; }
  else if(isIntroHold){ showIdx = C.entryIdx; elProg.style.width = '0%'; }
  else if(isPlay){
    const p = (t - C.playStart) / Math.max(0.1, C.playEnd - C.playStart);
    elProg.style.width = (p * 100.0).toFixed(1) + '%';
    const pos = C.entryIdx + p * postSteps;
    showIdx = Math.min(C.exitIdx, Math.floor(pos));
    frac = Math.min(1.0, Math.max(0.15, pos - Math.floor(pos)));
    if(t >= C.playEnd - 0.08){ showIdx = C.exitIdx; frac = 1.0; }
  }

  const dispC=[];
  for(let i=0;i<=showIdx;i++){
    const src=C.candles[i];
    if(i===showIdx && i>C.entryIdx && isPlay && frac<0.999){
      const cN=src.open+(src.close-src.open)*frac;
      dispC.push({time:src.time,open:src.open,high:Math.max(src.open,cN,src.open+(src.high-src.open)*frac),low:Math.min(src.open,cN,src.open+(src.low-src.open)*frac),close:cN});
    } else dispC.push(src);
  }
  for(let i=showIdx+1;i<C.candles.length;i++)dispC.push({time:C.candles[i].time});
  for(let i=0;i<C.wsTail.length;i++)dispC.push(C.wsTail[i]);
  candleSeries.setData(dispC);
  volSeries.setData(C.vols.slice(0,showIdx+1));
  ma5Series.setData(C.ma5.slice(0,showIdx+1).filter(Boolean));
  ma9Series.setData(C.ma9.slice(0,showIdx+1).filter(Boolean));
  ma20Series.setData(C.ma20.slice(0,showIdx+1).filter(Boolean));

  const lb=dispC[showIdx], cls=(lb.close>=lb.open)?'tv-val-up':'tv-val-dn';
  elO.textContent=fmtP(lb.open);elO.className=cls;elH.textContent=fmtP(lb.high);elH.className=cls;
  elL.textContent=fmtP(lb.low);elL.className=cls;elC.textContent=fmtP(lb.close);elC.className=cls;
  elTime.textContent=C.tAll[showIdx];
  elM5.textContent=C.ma5[showIdx]?fmtP(C.ma5[showIdx].value):'-';
  elM9.textContent=C.ma9[showIdx]?fmtP(C.ma9[showIdx].value):'-';
  elM20.textContent=C.ma20[showIdx]?fmtP(C.ma20[showIdx].value):'-';

  const mk=[{time:C.candles[C.entryIdx].time,position:'belowBar',color:'#00e676',shape:'arrowUp',text:'DETECT',size:2}];
  if(isThumb || t > C.playEnd) mk.push({time:C.candles[C.exitIdx].time,position:'aboveBar',color:'#ffd166',shape:'arrowDown',text:'END',size:2});
  candleSeries.setMarkers(mk);

  let h1=false, h2=false, h3=false;
  for(let i=C.entryIdx;i<=showIdx;i++){
    const b=dispC[i];
    if(b.high>=C.tp1P)h1=true;
    if(b.close>=C.tp2P||b.high>=C.tp3P)h2=true;
    if(b.high>=C.tp3P)h3=true;
  }

  if(isThumb){
    elHud.style.opacity='0';
    setResultOverlayVisual(1.0, 1.0, true);
  } else if(isIntroHold || isPlay){
    elHud.style.opacity='1';
    setResultOverlayVisual(0.0, 0.0, false);
    const lp = isIntroHold ? 0.0 : ((lb.close - C.entryP) / C.entryP * 100.0);
    elPnl.textContent = (lp>=0?'+':'') + lp.toFixed(1) + '%';
    if(h3){
      elPnl.style.color='#00e676';elPnlBox.style.borderColor='#00e676';elPnlBox.style.boxShadow='0 0 32px rgba(0,230,118,0.50)';
      elStage.style.display='block';elStage.style.borderColor='#00e676';elStage.textContent=C.uiS.tp3;
    } else if(h2){
      elPnl.style.color='#00e676';elPnlBox.style.borderColor='#06d6a0';elPnlBox.style.boxShadow='0 0 24px rgba(6,214,160,0.40)';
      elStage.style.display='block';elStage.style.borderColor='#06d6a0';elStage.textContent=C.uiS.tp2;
    } else if(h1){
      elPnl.style.color='#4cc9f0';elPnlBox.style.borderColor='#4cc9f0';elPnlBox.style.boxShadow='0 0 20px rgba(76,201,240,0.35)';
      elStage.style.display='block';elStage.style.borderColor='#4cc9f0';elStage.textContent=C.uiS.tp1;
    } else {
      elPnl.style.color=lp>=0?'#00e676':'#ef5350';elPnlBox.style.borderColor=lp>=0?'#26a69a':'#ef5350';elPnlBox.style.boxShadow='0 10px 28px rgba(0,0,0,0.55)';
      elStage.style.display='none';
    }
  } else {
    elHud.style.opacity='0';
    setResultOverlayVisual(1.0, Math.min(1.0, (t - C.playEnd) / 0.85), true);
  }

  let bMode='scan', bTag='SCANNING', tagCol='#00e5ff';
  if(isThumb){ bMode='dollar'; bTag='RES 3 ★'; tagCol='#00f59b'; }
  else if(isLoop){ bMode='scan'; bTag='READY'; tagCol='#00e5ff'; }
  else if(seg.tag==='INTRO'){ bMode='wink'; bTag='HELLO! ;)'; tagCol='#38bdf8'; }
  else if(seg.tag==='REASON'){ bMode='star'; bTag='SIGNAL KEY ★'; tagCol='#ffd166'; }
  else if(seg.tag==='SUPPORT' || seg.tag==='FOLLOW'){ bMode='heart'; bTag='THANK YOU ♥'; tagCol='#ff5c93'; }
  else if(seg.tag==='CHANNEL'){ bMode='wink'; bTag='VISIT US ;)'; tagCol='#38bdf8'; }
  else if(h3 || seg.tag==='PROFIT'){ bMode='dollar'; bTag='RES 3 ★'; tagCol='#00f59b'; }
  else if(h2){ bMode='bullish'; bTag='RES 2 !'; tagCol='#00ff9d'; }
  else if(h1){ bMode='happy'; bTag='RES 1 ^_^'; tagCol='#22d3ee'; }
  else if(isPlay && showIdx <= C.entryIdx + 2){ bMode='spotted'; bTag='DETECT !'; tagCol='#67e8f9'; }

  drawFX(t, showIdx, h1, h2, h3);
  renderAIIntroOverlay(t, C.aiStart, C.aiEnd);
  window.renderCyberBull3D('bot-bull-cv', t, bMode, { phase: 0.0, showRing: true });
  const bt=document.getElementById('bot-mode-tag');
  if(bt){ bt.textContent=bTag; bt.style.color=tagCol; bt.style.borderColor=tagCol; }
  const spk = C.segs.some(s=>t>=s.a0 && t<=s.a1);
  document.querySelectorAll('.wbar').forEach((bar,i)=>{
    bar.style.height=(spk?(6+Math.abs(Math.sin(t*14+i*0.9))*15):(4+Math.abs(Math.sin(t*2.5+i))*3)).toFixed(1)+'px';
    bar.style.opacity=spk?'1':'0.35';
  });
};

requestAnimationFrame(()=>requestAnimationFrame(()=>{
  setupResultOverlayGeometry();
  window.__renderFrame(0);
  window.__REPLAY_READY=true;
}));
</script></body></html>"""

            html_content = (
                html_tpl
                .replace("__LW_JS__", _get_lw_charts_script_tags())
                .replace("__TOP_H__", str(TOPBAR_H))
                .replace("__CHART_H__", str(CHART_BOX_H))
                .replace("__CHART_INNER_H__", str(CHART_BOX_H - 8))
                .replace("__BOT_H__", str(BOTTOM_PANEL_H))
                .replace("__FOOT_H__", str(FOOTER_H))
                .replace("__AI_INTRO_CSS__", AI_INTRO_CSS)
                .replace("__AI_INTRO_HTML__", intro_html)
                .replace("__AI_INTRO_JS__", get_ai_intro_js())
                .replace("__BULL_3D_JS__", get_bull_3d_js())
                .replace("__BULL_BOT_HTML__", build_bull_bot_html(274, canvas_id="bot-bull-cv", tag_id="bot-mode-tag", init_tag="SCANNING", height_px=292))
                .replace("__SUB_JP_DISP__", sub_jp_display)
                .replace("__SYM__", html.escape(f"${base}USDT.P"))
                .replace("__TFLBL__", html.escape(tf_label))
                .replace("__POS_BADGE__", html.escape(pos_badge))
                .replace("__HANDLE__", html.escape(WATERMARK_HANDLE))
                .replace("__ZONE_LBL__", html.escape(zone_legend_lbl))
                .replace("__EXIT_HEAD__", html.escape(exit_headline))
                .replace("__EXIT_P__", fmt_price(exit_p))
                .replace("__EXIT_DT__", html.escape(exit_dt_str))
                .replace("__ENTRY_P__", fmt_price(entry_p))
                .replace("__ENTRY_DT__", html.escape(entry_dt_str))
                .replace("__MEASURE_TXT__", html.escape(measure_text))
                .replace("__INIT_STEP__", html.escape(ui_init_step))
                .replace("__WAVE_BARS__", wave_bars)
                .replace("__UI_FOOTER__", html.escape(ui_footer))
                .replace("__CFG_JSON__", json.dumps(cfg_obj, ensure_ascii=False))
            )

            html_path = os.path.join(tmpdir, f"replay_vertical_{lang}.html")
            out_mp4 = os.path.join(tmpdir, f"replay_voiced_{lang}.mp4")
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(html_content)

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"])
                try:
                    page = browser.new_page(viewport={"width": CHART_CSS_W, "height": CHART_CSS_H}, device_scale_factor=1.5)
                    page.on("pageerror", lambda err: js_errors.append(str(err)))
                    page.goto(Path(html_path).resolve().as_uri(), wait_until="load", timeout=25000)
                    page.wait_for_function("window.__REPLAY_READY === true", timeout=15000)
                    page.wait_for_timeout(140)
                    for fi in range(total_frames):
                        page.evaluate(f"window.__renderFrame({fi})")
                        page.screenshot(path=os.path.join(tmpdir, f"s_{fi:04d}.png"), type="png")
                finally:
                    browser.close()

            voiced_bytes, v_err = encode_hd_mp4_with_sfx(
                os.path.join(tmpdir, "s_%04d.png"), out_mp4, final_total_sec,
                tts_tracks=tts_tracks, sfx_tracks=sfx_tracks, in_fps=IN_FPS, out_fps=OUT_FPS,
            )
            voiced_error = v_err or (tts_err if not tts_ok else "")
            if not voiced_bytes:
                err_r = f"익절 리플레이({lang}) ffmpeg 오류: {voiced_error}"
                _set_replay_video_error(err_r)
                print(f"[익절 리플레이 실패] {err_r}")
                return None

            print(f"[B.C.S 익절 리플레이 완료({lang})] {symbol} ({tf_label}, {len(df_win)}봉 · {VIDEO_W}x{VIDEO_H} {IN_FPS}fps) | {len(segments)}단계 · {final_total_sec:.1f}초 · TTS={'OK' if tts_ok else 'OFF'}")
            return {
                "clean": None,
                "voiced": voiced_bytes,
                "width": VIDEO_W,
                "height": VIDEO_H,
                "clean_duration": round(final_total_sec, 1),
                "voiced_duration": round(final_total_sec, 1),
                "voiced_error": voiced_error,
            }
    except Exception as e:
        err_extra = f" | JS: {js_errors[0][:120]}" if js_errors else ""
        err_r = f"리플레이({lang}) 예외: {str(e)[:150]}{err_extra}"
        _set_replay_video_error(err_r)
        print(f"[세로형 리플레이 예외] {symbol}: {err_r}")
        return None


def generate_profit_replay_video_bytes(close_info, lang="kr_jp"):
    """단일 영상 호환 래퍼"""
    bundle = generate_profit_replay_videos_bundle(close_info, include_clean=False, lang=lang)
    if isinstance(bundle, dict):
        return bundle.get("voiced") or bundle.get("clean")
    return None
# === END OF FILE ===
