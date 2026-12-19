"""
주간 16:9 리포트 영상 자동/수동 빌더 (--mode top3 / --mode monday).

기능 요약:
- --mode top3 (210초): 손절 종목 철저 배제, 마감/TP2+ 최고 수익 TOP 3 선정.
  0~15s 오프닝(0.40s bull_snort) -> 종목당 60s(Before 스냅샷 10s + 실전 캔들 리플레이 28s + TP3 달성 시 스캐너 실제 포착 조건 최초 공개 카드 22s) -> 195~210s 리더보드/CTA.
- --mode monday (240초): 최근 7일 최고 수익 TOP 2 + Regret Score 기반 가장 아쉬운 손절(SL) TOP 2 선정.
  0~20s 주간 BTC 매크로/통계 -> Top 2 (각 50s: Before 10s + 리플레이 22s + TP3 조건 공개 18s) -> Regret SL 2선 (각 45s: 손절+24h 이후 캔들 리플레이 22s + postmortem_db 상세 지표 & 교훈 1줄 카드 23s) -> 210~240s 4종목 요약/차주 포커스/CTA.
- 공통 엔진: 1920x1080, 6fps->30fps, 영어 전용 온스크린 UI, EN-2(en-US-AnaNeural) 영어 마스터 음성, 팁/후원 0%.
- voice_bull_v2 sfx_bgm_bed.wav + mla_audio_builder.build_report_mla_pack 연동(ko/ja/de/zh_tw 오디오/메타/썸네일).
- 15초 X 티저(*_x_teaser_15s.mp4), upload_texts.txt, 텔레그램 48MB 기준 분기 발송.
"""

import os
import re
import math
import json
import html
import time
import base64
import shutil
import argparse
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import config as cfg
from config import KST, to_float
from coin_meta_fetcher import normalize_base_coin, fetch_coin_meta, download_coin_icon_b64
from voice_bull_v2 import (
    VIDEO_W_16X9,
    VIDEO_H_16X9,
    canonical_lang,
    synth_bull_voice_v2,
    generate_sfx_pack_v2,
    render_bgm_sfx_bed,
    mix_bed_with_tts_track,
    encode_16x9_mp4_with_audio,
)
from mla_audio_builder import (
    DEFAULT_MLA_LANGS,
    SIGNAL_MLA_DUB_LANGS,
    assert_zero_tip_text,
    contains_simplified_cn,
    render_report_thumbnail_html,
    render_thumbnail_png_from_html,
    build_report_mla_pack,
    send_mla_pack_zip_to_telegram,
)
from video_assets_3d import BRAND_NAME, BRAND_FULL, WATERMARK_HANDLE, get_bull_3d_js, probe_audio_duration_sec
from video_signal import _ensure_playwright, _fetch_replay_klines_window, _get_lw_charts_script_tags
from video_signal_v2 import (
    V2_CHART_CANDLE_LIMIT,
    V2_LEFT_W,
    V2_RIGHT_W,
    V2_TOP_H,
    V2_CHAP_H,
    V2_STAGE_H,
    V2_SUB_DOCK_H,
    V2_FOOT_H,
    V2_VOICE_TEMPO,
    _contains_non_english_cjk,
    build_vertical_rocket_arrow_svg_html,
    build_vertical_rocket_arrow_update_js,
)
from copy_master import (
    ALL_KNOWN_LOCALE_KEYS,
    _weekly_multi_tts_fill,
    build_report_x_copy_v2,
    build_report_unified_copy_v2,
    build_report_rumble_copy_v2,
    build_report_youtube_copy_v2,
)
from post_templates import (
    fmt_price,
    VIDEO_FOOTER_NFA_KR,
    VIDEO_FOOTER_NFA_EN,
    X_POST_DISCLAIMER,
    RUMBLE_DISCLAIMER_EN,
    build_x_intent_reply_markup,
)
import state_manager
import weekly_report
import postmortem
import notifier

REPORT_IN_FPS = 6
REPORT_OUT_FPS = 30
REPORT_THUMB_INTRO_SEC = 2.0  # X 자동재생 대응: 0.0~2.0초 하트황소 썸네일 고정 인트로
TOP3_TOTAL_SEC = 272.0  # 2.0초 썸네일 인트로 + 270.0초 본편 (0~15s 오프닝 + 4종목×60s + 255~270s 아웃트로)
MONDAY_TOTAL_SEC = 242.0  # 2.0초 썸네일 인트로 + 240.0초 본편 (월요 주간 TOP 2 + 아쉬운 손절 2 유지)
REPORT_BULL_SNORT_AT_SEC = 2.40  # 썸네일 인트로(2.0s) 직후 오프닝 0.40s 시점
WEEKLY_OUTPUTS_DIR = "weekly_outputs"
TELEGRAM_SAFE_MAX_BYTES = 48 * 1024 * 1024

TRACK_NAME_EN_MAP = {
    "TRACK_A": "Track A · TTM Squeeze Delta",
    "TRACK_B": "Track B · OBV Surge Breakout",
    "TRACK_C": "Track C · Box Accumulation",
    "TRACK_D": "Track D · Long-Term Horizon",
    "TRACK_E": "Track E · SFP Reversal",
    "TRACK_F": "Track F · BTC RS Leader",
    "TRACK_G": "Track G · Short Squeeze",
    "TRACK_H": "Track H · Top5 Clean DNA",
}

TRACK_NAME_KO_MAP = {
    "TRACK_A": "Track A · TTM 스퀴즈·델타",
    "TRACK_B": "Track B · OBV 거래량 돌파",
    "TRACK_C": "Track C · 박스권 매집 돌파",
    "TRACK_D": "Track D · 장기 대시세 스윙",
    "TRACK_E": "Track E · 유동성 스윕 반등",
    "TRACK_F": "Track F · BTC 상대강도 주도",
    "TRACK_G": "Track G · 숏 스퀴즈 추세전환",
    "TRACK_H": "Track H · 정제 DNA 초응축",
}

AUTOPSY_KO_MAP = {
    "EARLY_ENTRY": "조기 진입 · 스탑헌팅 헛털림",
    "TOXIC_BREAKOUT": "돌파 직후 매수세 실종 · 가짜 돌파",
    "NEUTRAL_CHOP": "횡보 변동성 · 방향성 미형성",
    "SIDEWAYS_CHOP": "횡보 변동성 · 목표 직전 반납",
    "BTC_HEADWIND": "BTC 급락 · 시장 역풍 무효화",
    "STRUCTURE_BREAK": "지지 이탈 · 전략 무효화",
}

AUTOPSY_EN_MAP = {
    "EARLY_ENTRY": "Early Entry · Stop-Hunt Shakeout",
    "TOXIC_BREAKOUT": "False Breakout · Buying Momentum Fade",
    "NEUTRAL_CHOP": "Sideways Chop · Range Invalidation",
    "SIDEWAYS_CHOP": "Sideways Volatility · Pre-Target Pullback",
    "BTC_HEADWIND": "BTC Headwind · Market Drag Invalidation",
    "STRUCTURE_BREAK": "Support Break · Strategy Invalidation",
}


def _to_ts_sec(val, default=0.0):
    v = to_float(val, 0.0)
    if v <= 0:
        return float(default)
    return v / 1000.0 if v > 1e12 else v


def _norm_sym(sym):
    s = re.sub(r"[^A-Z0-9]", "", str(sym or "").upper())
    if not s:
        return ""
    if not s.endswith("USDT"):
        s = f"{s}USDT"
    return s


def _track_label_en(track_type):
    t = str(track_type or "").upper().strip()
    if t in TRACK_NAME_EN_MAP:
        return TRACK_NAME_EN_MAP[t]
    return t.replace("_", " ").title() if t else "Track Quant"


def _track_label_ko(track_type):
    t = str(track_type or "").upper().strip()
    if t in TRACK_NAME_KO_MAP:
        return TRACK_NAME_KO_MAP[t]
    return _track_label_en(t)


def _ascii_clean(text, fallback=""):
    s = re.sub(r"[^\x20-\x7e]+", " ", str(text or "")).strip()
    s = re.sub(r"\s{2,}", " ", s)
    return s or fallback


def _extract_condition_snapshot(rec):
    """한글 reasons를 정규식으로 파괴(_ascii_clean)하지 않고 x_hook_en + 구조화 퀀트 지표 우선 사용."""
    track_type = str(rec.get("track_type") or ("TRACK_D" if rec.get("is_long_term") else "TRACK_A")).upper()
    track_en = _track_label_en(track_type)
    clean_reasons = []
    hook_en = _ascii_clean(rec.get("x_hook_en"))
    if hook_en and len(hook_en) >= 8:
        clean_reasons.append(hook_en)
    for r in (rec.get("reasons") or []):
        rs = str(r or "").strip()
        if not rs or rs.startswith("⚠"):
            continue
        # 한글이 포함된 실전 문장은 _ascii_clean 시 깨지므로 영문 비율이 높은 문장만 채택
        ascii_letters = sum(1 for ch in rs if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
        non_ascii = sum(1 for ch in rs if ord(ch) > 127)
        if non_ascii == 0 or ascii_letters >= non_ascii * 2:
            c = _ascii_clean(rs)
            if c and len(c) >= 8 and c not in clean_reasons:
                clean_reasons.append(c)
    vol_m = to_float(rec.get("vol_mult"), 0.0)
    oi_r = to_float(rec.get("oi_ratio"), 0.0)
    fund_p = to_float(rec.get("funding_pct"), 0.0)
    rsi_v = to_float(rec.get("rsi6_15m"), 0.0)
    if len(clean_reasons) < 3:
        fallback_items = [
            f"{track_en} Setup Confirmed",
            f"Volume Expansion x{vol_m:.1f}" if vol_m > 0 else "Volume Expansion Confirmed",
            f"OI Ratio {oi_r:.1f}% · Funding {fund_p:+.3f}%" if oi_r > 0 else f"RSI6 {rsi_v:.0f} Momentum Alignment",
        ]
        for fi in fallback_items:
            if fi not in clean_reasons:
                clean_reasons.append(fi)
    return {
        "track_type": track_type,
        "track_short": track_en,
        "score": int(round(to_float(rec.get("score"), 90))),
        "reasons": clean_reasons[:4],
        "vol_mult": round(vol_m, 2),
        "oi_ratio": round(oi_r, 2),
        "funding_pct": round(fund_p, 4),
        "btc_1h_pct": round(to_float(rec.get("btc_1h_pct"), 0.0), 2),
        "rsi6_15m": round(rsi_v, 1),
    }


def parse_manual_picks_cmd(cmd_str):
    """
    수동 명령 파서:
      - "/top3 SOON BEAM LINK" -> {"mode": "top3", "picks": ["SOONUSDT", "BEAMUSDT", "LINKUSDT"], ...}
      - "/monday --top2 SOON BEAM --missed AERO VVV" 또는 "/monday SOON BEAM / AERO VVV"
    """
    raw = str(cmd_str or "").strip()
    if not raw:
        return {"mode": "", "picks": [], "top2": [], "missed": []}

    low = raw.lower()
    mode = ""
    if low.startswith("/top3") or low.startswith("/top4") or "--mode top3" in low or "--mode top4" in low:
        mode = "top3"
    elif low.startswith("/monday") or "--mode monday" in low or "--top2" in low or "--missed" in low:
        mode = "monday"

    # --top2 / --missed 플래그 우선 파싱
    m_top2 = re.search(r"--top2\s+([^-\n/]+)", raw, flags=re.IGNORECASE)
    m_missed = re.search(r"--missed\s+([^-\n/]+)", raw, flags=re.IGNORECASE)
    if m_top2 or m_missed:
        top2 = [_norm_sym(t) for t in re.split(r"[\s,]+", (m_top2.group(1) if m_top2 else "")) if _norm_sym(t)]
        missed = [_norm_sym(t) for t in re.split(r"[\s,]+", (m_missed.group(1) if m_missed else "")) if _norm_sym(t)]
        return {"mode": mode or "monday", "picks": [], "top2": top2, "missed": missed}

    cleaned = re.sub(r"^/(?:top3|top4|monday)\b", "", raw, flags=re.IGNORECASE).strip()
    if mode == "monday" and "/" in cleaned:
        left, right = cleaned.split("/", 1)
        top2 = [_norm_sym(t) for t in re.split(r"[\s,]+", left) if _norm_sym(t)]
        missed = [_norm_sym(t) for t in re.split(r"[\s,]+", right) if _norm_sym(t)]
        return {"mode": "monday", "picks": [], "top2": top2, "missed": missed}

    tokens = [_norm_sym(t) for t in re.split(r"[\s,|]+", cleaned) if _norm_sym(t)]
    if mode == "monday":
        return {"mode": "monday", "picks": [], "top2": tokens[:2], "missed": tokens[2:4]}
    return {"mode": mode or "top3", "picks": tokens, "top2": [], "missed": []}


def _collect_state_records(state):
    """state_manager / weekly_report 상태 딕셔너리에서 (symbol, created_at) 중복 없이 에피소드·트래킹 레코드 수집"""
    if not isinstance(state, dict):
        return []
    dedup = {}
    extras = []
    for pool_key in ("signal_episodes", "tracked", "closed_episodes", "closed_positions"):
        pool = state.get(pool_key)
        items_iter = []
        if isinstance(pool, dict):
            for k, v in pool.items():
                if isinstance(v, dict):
                    item = dict(v)
                    if not item.get("symbol") and isinstance(k, str):
                        sym_guess = k.split(":")[0].split("_")[0]
                        if sym_guess.endswith("USDT"):
                            item["symbol"] = sym_guess
                    items_iter.append(item)
        elif isinstance(pool, list):
            for v in pool:
                if isinstance(v, dict):
                    items_iter.append(dict(v))
        for item in items_iter:
            sym = _norm_sym(item.get("symbol"))
            c_at = int(round(_to_ts_sec(item.get("created_at"), 0.0)))
            if sym and c_at > 0:
                dk = (sym, c_at)
                prev = dedup.get(dk)
                if prev is None:
                    dedup[dk] = item
                else:
                    merged_it = dict(prev)
                    for mk, mv in item.items():
                        if mv not in (None, "", [], {}) or mk not in merged_it:
                            if isinstance(mv, bool):
                                merged_it[mk] = bool(merged_it.get(mk)) or mv
                            elif mk in ("max_favorable_pct", "peak_pct", "max_high_price"):
                                merged_it[mk] = max(to_float(merged_it.get(mk), 0.0), to_float(mv, 0.0))
                            else:
                                merged_it[mk] = mv
                    dedup[dk] = merged_it
            else:
                extras.append(item)
    return list(dedup.values()) + extras


def _is_trailing_reduced_sl_record(rec):
    """TP1 도달 후 100% 트레일링 콜백으로 손실 축소 마감된 레코드 여부 (초기 SL 무효화와 구분)."""
    if not isinstance(rec, dict):
        return False
    return bool(
        rec.get("trailing_reduced_sl")
        or str(rec.get("close_type") or "").upper() == "TRAILING_100_REDUCED_SL"
    )


def _is_initial_sl_invalidation(rec):
    """초기 손절(SL) 또는 방어선 갭 손절 무효화 여부 (트레일링 손실축소 마감과 엄격 분리)."""
    if not isinstance(rec, dict):
        return False
    close_type = str(rec.get("close_type") or "").upper()
    if close_type in ("SL", "DEFENSE_GAP_SL", "SL_TRAILING"):
        return True
    if rec.get("defense_gap_sl"):
        return True
    if rec.get("sl_alerted") and not _is_trailing_reduced_sl_record(rec):
        return True
    return False


def _is_profitable_non_sl_record(rec):
    """
    익절4 / 월요 TOP 2 차트 영상 후보 자격:
    - 초기 SL 무효화 및 상폐/만료(TP 미도달) 철저 배제
    - 트레일링 마감(수익·본절·손실축소 포함)이라도 진입 후 최고점 >= TOP3_WIN_MIN_PEAK_PCT(8.0%)이면 차트 영상 후보 인정
    """
    if not isinstance(rec, dict):
        return False
    if _is_initial_sl_invalidation(rec):
        return False
    close_type = str(rec.get("close_type") or "").upper()
    tp1 = bool(rec.get("tp1_hit"))
    tp2 = bool(rec.get("tp2_hit"))
    tp3 = bool(rec.get("tp3_hit"))
    locked = bool(rec.get("profit_locked"))
    if rec.get("expired_closed") or close_type == "EXPIRED":
        return False
    mfe = max(to_float(rec.get("max_favorable_pct"), 0.0), to_float(rec.get("peak_pct"), 0.0))
    min_peak = float(getattr(cfg, "TOP3_WIN_MIN_PEAK_PCT", 8.0))
    if _is_trailing_reduced_sl_record(rec):
        return mfe >= min_peak
    if rec.get("be_closed") or rec.get("be_protected") or close_type in ("TRAILING_100_BE", "BE_PROFIT", "BE_PROTECTED"):
        return mfe >= min_peak
    if close_type == "TRAILING_100_PROFIT":
        return mfe >= min_peak
    return bool((mfe >= min_peak) and (tp1 or tp2 or tp3 or locked or rec.get("trailing_closed") or rec.get("closed_alerted") or _to_ts_sec(rec.get("closed_at"), 0.0) > 0.0))


def _resolve_closed_realized_pct(rec):
    """최종 확정 수익률(%) 산출: 저장된 realized_weighted_pct 우선, 없으면 exit_price/entry_price 원가 기준 계산."""
    if not isinstance(rec, dict):
        return 0.0
    rw = to_float(rec.get("realized_weighted_pct"), 0.0)
    if abs(rw) > 0.0:
        return round(rw, 2)
    entry_p = to_float(rec.get("entry_price") or rec.get("price"), 0.0)
    exit_p = to_float(rec.get("exit_price"), 0.0)
    if entry_p > 0.0 and exit_p > 0.0:
        return round(((exit_p - entry_p) / entry_p) * 100.0, 2)
    return 0.0


def _is_final_closed_profit_win(rec, min_realized_pct=None, min_peak_pct=None):
    """
    익절 4종목 / 월요 TOP 2 차트 영상 전용 마감 선별 판정:
    - 반드시 트레일링/전략 마감 완료된 종목만 포함 (미마감 진행 중 종목 제외)
    - 초기 SL 무효화 및 상장폐지/만료(EXPIRED) 철저 배제
    - 트레일링 마감 완료(수익·본절·손실축소 포함) 중 진입 후 최고점(PEAK) >= TOP3_WIN_MIN_PEAK_PCT(8.0%) 통과 시 포함
      (본인 전용 전략의 약손실/본절 집계는 그대로 유지하고, 외부 차트 영상만 최고가 +8.0% 이상 기준으로 제작)
    """
    if not _is_profitable_non_sl_record(rec):
        return False, 0.0
    close_type_u = str(rec.get("close_type") or "").upper()
    if rec.get("expired_closed") or close_type_u == "EXPIRED":
        return False, 0.0
    is_closed_trailing = bool(
        rec.get("trailing_closed")
        or rec.get("tp3_completed")
        or _is_trailing_reduced_sl_record(rec)
        or rec.get("be_closed")
        or rec.get("be_protected")
        or close_type_u in (
            "TRAILING_100_PROFIT",
            "TRAILING_100_BE",
            "TRAILING_100_REDUCED_SL",
            "PROFIT_LOCK",
            "TP3_TRAILING",
            "TP2_TRAILING",
            "TP1_DEFENSE",
            "BE_PROFIT",
            "BE_PROTECTED",
        )
        or (rec.get("closed_alerted") and _to_ts_sec(rec.get("closed_at"), 0.0) > 0.0)
    )
    if not is_closed_trailing:
        return False, 0.0
    peak_pct = max(to_float(rec.get("max_favorable_pct"), 0.0), to_float(rec.get("peak_pct"), 0.0))
    min_peak_cut = (
        float(min_peak_pct)
        if min_peak_pct is not None
        else float(getattr(cfg, "TOP3_WIN_MIN_PEAK_PCT", 8.0))
    )
    if peak_pct < min_peak_cut:
        return False, _resolve_closed_realized_pct(rec)
    return True, _resolve_closed_realized_pct(rec)


def _base_coin_str(sym):
    base, _ = normalize_base_coin(sym)
    return base or "ALT"


def _normalize_peak_pick(rec):
    sym = _norm_sym(rec.get("symbol"))
    base = _base_coin_str(rec.get("base_coin") or sym)
    cond = _extract_condition_snapshot(rec)
    mfe = max(to_float(rec.get("max_favorable_pct"), 0.0), to_float(rec.get("peak_pct"), 0.0))
    sl_pct_val = abs(to_float(rec.get("sl_pct"), 20.0 if cond["track_type"] == "TRACK_D" else 6.0))
    sl_pct = -round(sl_pct_val if sl_pct_val > 0 else 6.0, 2)

    raw_tps = list(rec.get("tps") or [])
    tp1_raw = to_float(raw_tps[0] if len(raw_tps) >= 1 else rec.get("tp1"), 0.0)
    tp2_raw = to_float(raw_tps[1] if len(raw_tps) >= 2 else rec.get("tp2"), 0.0)
    tp3_raw = to_float(raw_tps[2] if len(raw_tps) >= 3 else rec.get("tp3"), 0.0)
    init_sl = to_float(rec.get("initial_stop_price"), 0.0)
    cur_sl = to_float(rec.get("stop_price"), 0.0)
    max_hi = to_float(rec.get("max_high_price") or rec.get("peak_price"), 0.0)

    price = to_float(rec.get("price") or rec.get("entry_price"), 0.0)
    if price <= 0 and init_sl > 0 and 0 < abs(sl_pct) < 90:
        price = round(init_sl / (1.0 - abs(sl_pct) / 100.0), 8)
    if price <= 0 and max_hi > 0 and mfe > 0:
        price = round(max_hi / (1.0 + mfe / 100.0), 8)
    if price <= 0 and tp1_raw > 0:
        price = round(tp1_raw / 1.06, 8)
    if price <= 0:
        price = 1.0

    if mfe <= 0 and tp3_raw > price > 0:
        mfe = round(((tp3_raw - price) / price) * 100.0, 1)

    if 0 < init_sl < price:
        sl_p = init_sl
    elif 0 < cur_sl < price:
        sl_p = cur_sl
    else:
        sl_p = price * (1.0 - abs(sl_pct) / 100.0)

    tp1_p = tp1_raw if tp1_raw > price else price * 1.06
    tp2_p = tp2_raw if tp2_raw > tp1_p else price * max(1.12, 1.0 + mfe / 100.0 * 0.45)
    tp3_p = tp3_raw if tp3_raw > tp2_p else price * max(1.18, 1.0 + mfe / 100.0 * 0.72)
    peak_p = max_hi if max_hi > price else price * (1.0 + max(0.05, mfe / 100.0))

    created_at = _to_ts_sec(rec.get("created_at"), time.time() - 86400)
    peak_at = _to_ts_sec(rec.get("peak_ts_ms"), 0.0)
    hold_min = to_float(rec.get("hold_minutes"), 0.0)
    closed_at = _to_ts_sec(
        rec.get("closed_at") or rec.get("tp3_at") or rec.get("be_at") or rec.get("last_checked_ts"),
        0.0,
    )
    if closed_at <= created_at:
        closed_at = max(created_at + max(3600.0, hold_min * 60.0), peak_at, created_at + 12 * 3600.0)

    snap_path_val = str(rec.get("snapshot_path") or "").strip()
    if not snap_path_val and sym and created_at > 0:
        cand_snap = os.path.join("snapshots", f"{sym}_{int(created_at)}.png")
        if os.path.exists(cand_snap):
            snap_path_val = cand_snap.replace("\\", "/")

    has_tp1_flag = "tp1_hit" in rec
    has_tp2_flag = "tp2_hit" in rec
    has_tp3_flag = "tp3_hit" in rec
    tp1_hit_v = bool(rec.get("tp1_hit")) if has_tp1_flag else (peak_p >= tp1_p * 0.9999)
    tp2_hit_v = bool(rec.get("tp2_hit")) if has_tp2_flag else (peak_p >= tp2_p * 0.9999)
    tp3_hit_v = bool(rec.get("tp3_hit")) if has_tp3_flag else (peak_p >= tp3_p * 0.9999)
    out = {
        "symbol": sym,
        "base_coin": base,
        "price": price,
        "stop_price": sl_p,
        "sl_pct": sl_pct,
        "tp1": tp1_p,
        "tp2": tp2_p,
        "tp3": tp3_p,
        "peak_price": peak_p,
        "max_favorable_pct": round(mfe, 2),
        "peak_pct": round(mfe, 2),
        "realized_weighted_pct": _resolve_closed_realized_pct(rec),
        "created_at": created_at,
        "closed_at": closed_at,
        "peak_at": peak_at,
        "snapshot_path": snap_path_val,
        "tp1_hit": tp1_hit_v,
        "tp2_hit": tp2_hit_v,
        "tp3_hit": tp3_hit_v,
        "sl_alerted": False,
    }
    out.update(cond)
    return out


def _is_closed_non_sl_record(rec):
    """마감 완료된 트레일링/수익 레코드 여부 판정 (진행 중 미마감 tracked · 초기 SL · 만료 · 최고점 <8% 철저 배제)."""
    if not _is_profitable_non_sl_record(rec):
        return False
    close_type_u = str(rec.get("close_type") or "").upper()
    if rec.get("expired_closed") or close_type_u == "EXPIRED":
        return False
    return bool(
        rec.get("trailing_closed")
        or rec.get("tp3_completed")
        or _is_trailing_reduced_sl_record(rec)
        or rec.get("be_closed")
        or rec.get("be_protected")
        or rec.get("closed_alerted")
        or _to_ts_sec(rec.get("closed_at"), 0.0) > 0.0
        or close_type_u in (
            "TRAILING_100_PROFIT",
            "TRAILING_100_BE",
            "TRAILING_100_REDUCED_SL",
            "PROFIT_LOCK",
            "TP3_TRAILING",
            "TP2_TRAILING",
            "TP1_DEFENSE",
            "BE_PROFIT",
            "BE_PROTECTED",
        )
    )


def select_top3_peak_picks(state, manual_picks=None, now_ts=None, window_days=14, max_picks=4, closed_only=True):
    """
    --mode top3 (TOP 4 익절 합본) 및 월요 TOP 2 종목 선정:
    - sl_alerted / defense_gap_sl 등 손절 종목은 절대 포함하지 않음.
    - closed_only=True(기본값): 트레일링/최종 마감 완료된 종목만 선별 (미마감 진행 중 종목 배제).
    - 선정 후 영상 정렬·표시는 최고가(max_favorable_pct · PEAK +XX%) 내림차순 기준.
    - manual_picks 지정 시 해당 순서 우선(단, SL 오염 종목은 제외).
    """
    cap = max(1, int(max_picks or 4))
    now_sec = float(now_ts if now_ts is not None else time.time())
    cutoff_sec = now_sec - (window_days * 86400.0)
    all_recs = [r for r in _collect_state_records(state) if _is_profitable_non_sl_record(r) and _norm_sym(r.get("symbol"))]

    # 심볼당 최고 MFE 1건으로 중복 제거
    best_by_sym = {}
    for rec in all_recs:
        norm = _normalize_peak_pick(rec)
        sym = norm["symbol"]
        prev = best_by_sym.get(sym)
        if prev is None or norm["peak_pct"] > prev["peak_pct"]:
            best_by_sym[sym] = norm

    if manual_picks:
        out = []
        for raw_s in manual_picks:
            sym = _norm_sym(raw_s)
            if not sym:
                continue
            if sym in best_by_sym:
                out.append(best_by_sym[sym])
            else:
                out.append(
                    _normalize_peak_pick(
                        {
                            "symbol": sym,
                            "price": 1.0,
                            "max_favorable_pct": 20.0,
                            "track_type": "TRACK_A",
                            "score": 92,
                            "tp2_hit": True,
                            "tp3_hit": True,
                            "created_at": now_sec - 2 * 86400,
                        }
                    )
                )
        return out[:cap]

    strict_recent = []
    closed_recent = []
    closed_all = []
    for rec in all_recs:
        ok_win, _ = _is_final_closed_profit_win(rec)
        ok_closed = ok_win or _is_closed_non_sl_record(rec)
        if not ok_closed:
            continue
        norm = _normalize_peak_pick(rec)
        is_recent = max(norm["closed_at"], norm["created_at"]) >= cutoff_sec
        closed_all.append(norm)
        if is_recent:
            closed_recent.append(norm)
            if ok_win:
                strict_recent.append(norm)

    def _dedup_best(items):
        out_map = {}
        for item in items:
            sym = item["symbol"]
            prev = out_map.get(sym)
            if prev is None or item["peak_pct"] > prev["peak_pct"]:
                out_map[sym] = item
        return out_map

    strict_by_sym = _dedup_best(strict_recent)
    closed_recent_by_sym = _dedup_best(closed_recent)
    closed_all_by_sym = _dedup_best(closed_all)

    if len(strict_by_sym) >= cap:
        pool = list(strict_by_sym.values())
    elif len(closed_recent_by_sym) >= cap:
        pool = list(closed_recent_by_sym.values())
    elif closed_only:
        pool = list(closed_all_by_sym.values())
    else:
        recent = [v for v in best_by_sym.values() if max(v["closed_at"], v["created_at"]) >= cutoff_sec]
        pool = recent if len(recent) >= cap else list(best_by_sym.values())
    pool.sort(key=lambda x: (x["peak_pct"], x["score"]), reverse=True)
    return pool[:cap]


def find_pending_top3_win_batch(state, now_ts=None, min_count=4, window_days=14, min_realized_pct=None):
    """
    [4종 익절 누적 자동 발송 선별기]
    - 직전 발송(weekly_meta.top3_last_sent_at / top3_published_keys) 이후 새롭게 누적된
      최종 익절 마감 완료 종목 중 최종 수익률 >= TOP3_WIN_MIN_REALIZED_PCT(3.0%)인 종목이
      min_count(기본 4)개 이상 모이면 상위 4종목과 에피소드 키를 반환.
    - 미마감(진행 중 TP2/TP3), 손절(SL·손실축소), 본절(BE), 만료, 최종 수익률 3% 미만 종목은 절대 포함하지 않음.
    """
    if not isinstance(state, dict):
        return [], []
    now_sec = float(now_ts if now_ts is not None else time.time())
    cutoff_sec = now_sec - (window_days * 86400.0)
    wm = state.get("weekly_meta") or {}
    published_keys = {str(k) for k in (wm.get("top3_published_keys") or []) if str(k)}
    baseline_ts = float(to_float(wm.get("top3_baseline_ts"), 0.0))

    best_by_sym = {}
    for rec in _collect_state_records(state):
        sym = _norm_sym(rec.get("symbol"))
        if not sym:
            continue
        ok_win, realized_pct = _is_final_closed_profit_win(rec, min_realized_pct=min_realized_pct)
        if not ok_win:
            continue

        if _to_ts_sec(rec.get("created_at"), 0.0) <= 0:
            continue
        norm = _normalize_peak_pick(rec)
        norm["realized_weighted_pct"] = realized_pct
        created_i = int(round(norm["created_at"]))
        ep_key = f"{sym}_{created_i}"
        if ep_key in published_keys:
            continue
        win_ts = max(
            _to_ts_sec(rec.get("closed_at"), 0.0),
            _to_ts_sec(rec.get("tp3_at"), 0.0),
            norm["created_at"],
        )
        if win_ts < cutoff_sec:
            continue
        if baseline_ts > 0 and win_ts <= baseline_ts:
            continue

        norm["episode_key"] = ep_key
        norm["win_ts"] = win_ts
        prev = best_by_sym.get(sym)
        if prev is None or norm["peak_pct"] > prev["peak_pct"]:
            best_by_sym[sym] = norm

    if len(best_by_sym) < int(min_count):
        return [], []
    ranked = sorted(best_by_sym.values(), key=lambda x: (x["peak_pct"], x["score"]), reverse=True)
    chosen = ranked[: int(min_count)]
    return chosen, [c["episode_key"] for c in chosen]


def _compute_regret_score(rec, pm_rec=None):
    """
    월요 복기 Regret Score 계산:
      1순위: autopsy_type == "EARLY_ENTRY" (손절 직후 강한 반등)
      2순위: 손절 전 MFE(max_favorable_pct +5%~+15%+) 반납
      3순위: 고점수(score >= 93) + 비트 하락(btc_1h_pct < 0) 붕괴
    """
    pm = pm_rec if isinstance(pm_rec, dict) else {}
    sym = _norm_sym(rec.get("symbol") or pm.get("symbol"))
    base = _base_coin_str(rec.get("base_coin") or sym)
    mfe = max(to_float(rec.get("max_favorable_pct"), 0.0), to_float(pm.get("max_favorable_pct"), 0.0))
    sig_score = int(round(max(to_float(rec.get("score"), 0.0), to_float(pm.get("score"), 90.0))))
    autopsy_type = str(pm.get("autopsy_type") or rec.get("autopsy_type") or "").upper().strip()
    post_hi = max(to_float(pm.get("autopsy_post_high_pct"), 0.0), to_float(rec.get("autopsy_post_high_pct"), 0.0))
    btc_1h = to_float(pm.get("btc_1h_pct"), to_float(rec.get("btc_1h_pct"), 0.0))
    rsi6 = to_float(pm.get("rsi6_15m"), to_float(rec.get("rsi6_15m"), 0.0))
    funding = to_float(pm.get("funding_pct"), to_float(rec.get("funding_pct"), 0.0))
    oi_ratio = to_float(pm.get("oi_ratio"), to_float(rec.get("oi_ratio"), 0.0))
    raw_cause = str(pm.get("cause") or rec.get("sl_reason") or "").strip()
    cause_en_default = AUTOPSY_EN_MAP.get(autopsy_type or "STRUCTURE_BREAK", "Support Break · Strategy Invalidation")
    has_non_ascii_cause = any(ord(ch) > 127 for ch in raw_cause)
    cause = cause_en_default if (not raw_cause or has_non_ascii_cause) else _ascii_clean(raw_cause, cause_en_default)
    actual_sl = to_float(pm.get("actual_sl_pct"), to_float(rec.get("actual_sl_pct"), -6.5))
    if actual_sl > 0:
        actual_sl = -actual_sl

    r_score = 0.0
    if autopsy_type == "EARLY_ENTRY":
        r_score += 100.0 + max(0.0, post_hi) * 2.5
    if mfe >= 5.0:
        r_score += mfe * 3.0
    else:
        r_score += max(0.0, mfe) * 0.8
    if sig_score >= 93:
        r_score += (sig_score - 90) * 8.0
    if btc_1h < 0:
        r_score += abs(btc_1h) * 4.0

    # 1줄 교훈 생성 (5개국어 + 팁 0%)
    if autopsy_type == "EARLY_ENTRY":
        l_en = f"Stop-hunt shakeout before a +{post_hi:.1f}% rebound: wait for 15m close confirmation after sweep."
        l_ko = f"손절 직후 +{post_hi:.1f}% 반등한 헛털림 유형: 직전 저점 재안착 15분 마감 확인 후 진입."
        l_ja = f"損切り直後に+{post_hi:.1f}%反発したダマシ型：安値回復の15分足確定を待つべき場面。"
        l_de = f"Stop-Hunt vor +{post_hi:.1f}% Rebound: Nach dem Sweep die 15m-Bestätigung abwarten."
        l_zh = f"過早進場遭遇掃損後反彈 +{post_hi:.1f}%，可等待結構回踩確認。"
    elif mfe >= 5.0:
        l_en = f"Reached +{mfe:.1f}% peak before reversing: momentum faded after testing the initial TP1 resistance zone."
        l_ko = f"손절 전 최고 +{mfe:.1f}% 도달 후 반전: 1차 저항 구간(TP1) 테스트 이후 상승 탄력 둔화."
        l_ja = f"損切り前に最高+{mfe:.1f}%到達後に反落：TP1付近の抵抗帯テスト後に勢いが鈍化。"
        l_de = f"Vor der Umkehr +{mfe:.1f}% Spitze erreicht: Nach dem Test der TP1-Zone ließ das Momentum nach."
        l_zh = f"止損前最高觸及 +{mfe:.1f}% 後反轉：測試第一壓力區(TP1)後動能轉弱。"
    else:
        l_en = f"High-conviction ({sig_score}pts) setup pressured by BTC ({btc_1h:+.1f}%): size down in weak BTC tapes."
        l_ko = f"고점수({sig_score}점) 신호였으나 BTC({btc_1h:+.1f}%) 하락 압력에 무효화: 약세 레짐 비중 축소."
        l_ja = f"高スコア({sig_score}点)もBTC下落({btc_1h:+.1f}%)で無効化：弱気相場ではポジション縮小。"
        l_de = f"Starkes Signal ({sig_score} Pkt.), aber durch BTC ({btc_1h:+.1f}%) invalidiert: Risiko im Bärenmarkt reduzieren."
        l_zh = f"比特幣急跌 ({btc_1h:+.1f}%) 壓抑高分 ({sig_score}分) 結構，大盤轉弱時需降低倉位比重。"

    price = to_float(rec.get("price") or rec.get("entry_price") or pm.get("entry_price") or pm.get("price"), 0.0)
    init_sl = to_float(rec.get("initial_stop_price") or pm.get("initial_stop_price"), 0.0)
    cur_sl = to_float(rec.get("stop_price") or pm.get("stop_price"), 0.0)
    if price <= 0 and init_sl > 0:
        price = round(init_sl / max(0.1, 1.0 + actual_sl / 100.0), 8)
    if price <= 0:
        price = 1.0
    sl_p = init_sl if (0 < init_sl < price) else (cur_sl if (0 < cur_sl < price) else price * (1.0 + actual_sl / 100.0))
    raw_tps = list(rec.get("tps") or pm.get("tps") or [])
    tp1_r = to_float(raw_tps[0] if len(raw_tps) >= 1 else rec.get("tp1"), 0.0)
    tp2_r = to_float(raw_tps[1] if len(raw_tps) >= 2 else rec.get("tp2"), 0.0)
    tp3_r = to_float(raw_tps[2] if len(raw_tps) >= 3 else rec.get("tp3"), 0.0)
    cond = _extract_condition_snapshot({**pm, **rec, "score": sig_score})
    return {
        "symbol": sym,
        "base_coin": base,
        "price": price,
        "stop_price": sl_p,
        "tp1": tp1_r if tp1_r > price else price * 1.06,
        "tp2": tp2_r if tp2_r > price else price * 1.12,
        "tp3": tp3_r if tp3_r > price else price * 1.18,
        "regret_score": round(r_score, 2),
        "sl_pct": round(actual_sl, 2),
        "actual_sl_pct": round(actual_sl, 2),
        "max_favorable_pct": round(mfe, 2),
        "cause": cause,
        "autopsy_type": autopsy_type or "STRUCTURE_BREAK",
        "autopsy_post_high_pct": round(post_hi, 2),
        "btc_1h_pct": round(btc_1h, 2),
        "rsi6_15m": round(rsi6, 1),
        "funding_pct": round(funding, 4),
        "oi_ratio": round(oi_ratio, 2),
        "created_at": _to_ts_sec(pm.get("created_at") or rec.get("created_at"), time.time() - 3 * 86400),
        "sl_at": _to_ts_sec(pm.get("sl_at") or rec.get("sl_at") or rec.get("closed_at"), time.time() - 2 * 86400),
        "lesson_en": l_en,
        "lesson_ko": l_ko,
        "lesson_ja": l_ja,
        "lesson_de": l_de,
        "lesson_zh_tw": l_zh,
        "sl_alerted": True,
        **cond,
    }


def select_monday_picks(
    state,
    pm_db,
    now_ts=None,
    manual_top2=None,
    manual_missed=None,
    window_days=7,
):
    """
    --mode monday 종목 선정:
    - Top 2 Peak: 최근 7일 비손절 최고 MFE 2종목
    - Regret Score Top 2: 최근 7일 손절 종목(state + postmortem_db 병합) 중 Regret Score 상위 2종목
    """
    now_sec = float(now_ts if now_ts is not None else time.time())
    cutoff_sec = now_sec - (window_days * 86400.0)
    date_str = datetime.fromtimestamp(now_sec, tz=KST).strftime("%Y-%m-%d")

    top2 = select_top3_peak_picks(
        state,
        manual_picks=manual_top2,
        now_ts=now_sec,
        window_days=window_days,
        max_picks=2,
        closed_only=True,
    )[:2]
    top2_syms = {p["symbol"] for p in top2}

    state_recs = _collect_state_records(state)
    pm_recs = list((pm_db or {}).get("records") or [])

    # 최근 7일 손절 state 레코드와 pm_db 매칭
    pm_by_sym = {}
    for p in pm_recs:
        if not isinstance(p, dict):
            continue
        sym = _norm_sym(p.get("symbol"))
        ts = _to_ts_sec(p.get("sl_at") or p.get("created_at"), 0.0)
        if not sym:
            continue
        prev = pm_by_sym.get(sym)
        if prev is None or ts >= _to_ts_sec(prev.get("sl_at") or prev.get("created_at"), 0.0):
            pm_by_sym[sym] = p

    sl_candidates = {}
    for rec in state_recs:
        if not (rec.get("sl_alerted") or rec.get("defense_gap_sl")):
            continue
        sym = _norm_sym(rec.get("symbol"))
        if not sym:
            continue
        sl_ts = _to_ts_sec(rec.get("sl_at") or rec.get("closed_at") or rec.get("created_at"), 0.0)
        if sl_ts > 0 and sl_ts < cutoff_sec and not manual_missed:
            continue
        reg = _compute_regret_score(rec, pm_by_sym.get(sym))
        prev = sl_candidates.get(sym)
        if prev is None or reg["regret_score"] > prev["regret_score"]:
            sl_candidates[sym] = reg

    # state에 없는 최근 pm_db 단독 손절 레코드도 보완 병합
    for sym, pm in pm_by_sym.items():
        if sym in sl_candidates:
            continue
        sl_ts = _to_ts_sec(pm.get("sl_at") or pm.get("created_at"), 0.0)
        if sl_ts > 0 and sl_ts < cutoff_sec and not manual_missed:
            continue
        sl_candidates[sym] = _compute_regret_score({"symbol": sym, "sl_alerted": True}, pm)

    if manual_missed:
        missed2 = []
        for raw_s in manual_missed:
            sym = _norm_sym(raw_s)
            if not sym:
                continue
            if sym in sl_candidates:
                missed2.append(sl_candidates[sym])
            else:
                missed2.append(_compute_regret_score({"symbol": sym, "sl_alerted": True, "created_at": now_sec - 2 * 86400}, pm_by_sym.get(sym)))
        missed2 = missed2[:2]
    else:
        pool = [v for sym, v in sl_candidates.items() if sym not in top2_syms]
        if len(pool) < 2:
            pool = list(sl_candidates.values())
        pool.sort(key=lambda x: (x["regret_score"], x["autopsy_post_high_pct"], x["max_favorable_pct"]), reverse=True)
        missed2 = pool[:2]

    recent_all = [r for r in state_recs if _to_ts_sec(r.get("created_at"), 0.0) >= cutoff_sec]
    win_cnt = sum(1 for r in recent_all if _is_profitable_non_sl_record(r))
    sl_cnt = len(sl_candidates)
    be_cnt = sum(1 for r in recent_all if r.get("be_closed"))
    best_peak = max([p["peak_pct"] for p in top2] or [0.0])

    return {
        "date_str": date_str,
        "stats": {
            "total_signals": max(len(recent_all), len(top2) + len(missed2)),
            "win_count": max(win_cnt, len(top2)),
            "sl_count": max(sl_cnt, len(missed2)),
            "be_count": be_cnt,
            "best_peak_pct": round(best_peak, 1),
        },
        "top2": top2,
        "missed2": missed2,
    }


def _make_synthetic_candles(
    price,
    target_peak_pct=25.0,
    sl_pct=-6.0,
    is_missed=False,
    post_high_pct=18.0,
    n_bars=V2_CHART_CANDLE_LIMIT,
):
    """오프라인 테스트 및 API 장애 시 포착영상 V2(260봉 · MA5/9/20 · 거래량) 동일 규격 안전 폴백 캔들 생성"""
    step_sec = 900
    n_total = max(60, int(n_bars or V2_CHART_CANDLE_LIMIT))
    base_ts = int(time.time() // step_sec * step_sec) - n_total * step_sec
    entry_idx = max(24, min(n_total - 24, int(round(n_total * 0.62))))
    candles = []
    p = max(1e-6, to_float(price, 1.0))
    pre_len = max(1, entry_idx)
    post_len = max(1, n_total - 1 - entry_idx)
    for i in range(n_total):
        t = base_ts + i * step_sec
        if i <= entry_idx:
            rel = -0.05 + 0.05 * (i / pre_len) + float(np.sin(i / 11.0)) * 0.011 + (0.0025 if i % 3 == 0 else -0.0015)
            c = p * (1.0 + rel)
            if i == entry_idx:
                c = p
        elif not is_missed:
            prog = (i - entry_idx) / post_len
            peak_mul = max(0.08, target_peak_pct / 100.0)
            wave = float(np.sin(prog * np.pi * 2.5)) * 0.012
            c = p * (1.0 + peak_mul * (prog ** 0.85) + wave)
        else:
            sl_bar = entry_idx + max(8, int(round(post_len * 0.34)))
            if i <= sl_bar:
                mid = (i - entry_idx) / max(1, sl_bar - entry_idx)
                if mid < 0.42:
                    c = p * (1.0 + max(0.03, target_peak_pct / 100.0) * (mid / 0.42))
                else:
                    c = p * (1.0 + max(0.03, target_peak_pct / 100.0) - (max(0.03, target_peak_pct / 100.0) + abs(sl_pct) / 100.0 + 0.006) * ((mid - 0.42) / 0.58))
            else:
                post = (i - sl_bar) / max(1, n_total - 1 - sl_bar)
                reb = max(0.05, post_high_pct / 100.0)
                c = p * (1.0 - abs(sl_pct) / 100.0 + (reb + abs(sl_pct) / 100.0) * (post ** 0.85))
        o = candles[-1]["c"] if candles else c * 0.996
        h = max(o, c) * (1.010 if i != entry_idx else 1.005)
        l = min(o, c) * 0.990
        v = 1200.0 + (i % 17) * 95.0 + (900.0 if i >= entry_idx else 0.0)
        candles.append({
            "t": t, "o": round(o, 8), "h": round(h, 8), "l": round(l, 8), "c": round(c, 8),
            "v": round(v, 2), "tf": "15m", "step_sec": step_sec,
        })

    closes = pd.Series([b["c"] for b in candles], dtype=float)
    ma5 = closes.rolling(5, min_periods=1).mean()
    ma9 = closes.rolling(9, min_periods=1).mean()
    ma20 = closes.rolling(20, min_periods=1).mean()
    for idx_b, b in enumerate(candles):
        b["ma5"] = round(float(ma5.iloc[idx_b]), 8)
        b["ma9"] = round(float(ma9.iloc[idx_b]), 8)
        b["ma20"] = round(float(ma20.iloc[idx_b]), 8)
    return candles, entry_idx


def _load_report_coin_candles(item, is_missed=False, allow_synthetic=False):
    """포착영상(V2 260봉 15m/1H/4H · MA5/9/20 · 거래량)과 동일한 무손실 캔들 로더 (가격 일관성 검증 포함)"""
    symbol = item["symbol"]
    entry_p = to_float(item.get("price") or item.get("entry_price"), 0.0)
    created_ms = int(_to_ts_sec(item.get("created_at"), time.time() - 3 * 86400) * 1000)
    end_raw_sec = max(
        _to_ts_sec(item.get("sl_at") if is_missed else item.get("closed_at"), time.time()),
        _to_ts_sec(item.get("peak_at"), 0.0),
    )
    end_ms = int(end_raw_sec * 1000)
    if is_missed:
        end_ms += 24 * 3600 * 1000
    if end_ms <= created_ms + 3600 * 1000:
        end_ms = created_ms + 12 * 3600 * 1000

    post_span_ms = max(3600 * 1000, end_ms - created_ms)
    if post_span_ms <= 165 * 900 * 1000:
        iv_plan = [("15", 900, "15m"), ("60", 3600, "1H")]
    elif post_span_ms <= 195 * 3600 * 1000:
        iv_plan = [("60", 3600, "1H"), ("240", 14400, "4H"), ("15", 900, "15m")]
    else:
        iv_plan = [("240", 14400, "4H"), ("60", 3600, "1H")]

    df = pd.DataFrame()
    chosen_tf, chosen_step = iv_plan[0][2], iv_plan[0][1]
    if not allow_synthetic:
        best_fb = (pd.DataFrame(), chosen_tf, chosen_step)
        for iv_code, step_s, tf_lbl in iv_plan:
            try:
                win_start = end_ms - V2_CHART_CANDLE_LIMIT * step_s * 1000
                df_try = _fetch_replay_klines_window(
                    symbol,
                    interval=iv_code,
                    start_ms=win_start,
                    end_ms=end_ms + step_s * 1000,
                    max_bars=V2_CHART_CANDLE_LIMIT + 40,
                )
                if df_try is not None and not df_try.empty and len(df_try) >= 20:
                    med_p = to_float(df_try["close"].median(), 0.0)
                    if entry_p > 0 and med_p > 0 and not (0.04 <= (med_p / entry_p) <= 25.0):
                        print(f"[리포트 캔들 스케일 불일치 스킵] {symbol} ({iv_code}): med={med_p}, entry={entry_p}")
                        continue
                    if len(df_try) >= 85:
                        df = df_try
                        chosen_tf, chosen_step = tf_lbl, step_s
                        break
                    if best_fb[0].empty or len(df_try) > len(best_fb[0]):
                        best_fb = (df_try, tf_lbl, step_s)
            except Exception as e:
                print(f"[리포트 캔들 조회 경고] {symbol} ({iv_code}): {e}")
        if df.empty and not best_fb[0].empty:
            df, chosen_tf, chosen_step = best_fb

    if not df.empty and len(df) >= 20:
        df = (
            df.sort_values("timestamp", ascending=True)
            .drop_duplicates(subset=["timestamp"], keep="last")
            .iloc[-V2_CHART_CANDLE_LIMIT:]
            .reset_index(drop=True)
        )
        df["ma5"] = df["close"].rolling(5, min_periods=1).mean()
        df["ma9"] = df["close"].rolling(9, min_periods=1).mean()
        df["ma20"] = df["close"].rolling(20, min_periods=1).mean()

        ts_arr = df["timestamp"].astype("int64").values
        matches = np.where(ts_arr <= created_ms)[0]
        entry_idx = int(matches[-1]) if len(matches) > 0 else min(max(8, len(df) // 4), max(8, len(df) - 16))
        if entry_idx < 8 and len(df) >= 28:
            entry_idx = 8
        if entry_idx >= len(df) - 6 and len(df) >= 24:
            entry_idx = max(12, len(df) - 12)
        candles = [
            {
                "t": int(to_float(row["timestamp"]) // 1000),
                "o": to_float(row["open"]),
                "h": to_float(row["high"]),
                "l": to_float(row["low"]),
                "c": to_float(row["close"]),
                "v": to_float(row.get("volume"), 1000.0),
                "ma5": to_float(row.get("ma5"), to_float(row["close"])),
                "ma9": to_float(row.get("ma9"), to_float(row["close"])),
                "ma20": to_float(row.get("ma20"), to_float(row["close"])),
                "tf": chosen_tf,
                "step_sec": chosen_step,
            }
            for _, row in df.iterrows()
        ]
        return candles, entry_idx

    return _make_synthetic_candles(
        entry_p if entry_p > 0 else 1.0,
        target_peak_pct=to_float(item.get("max_favorable_pct") if is_missed else item.get("peak_pct", 25.0), 25.0),
        sl_pct=to_float(item.get("sl_pct", -6.0), -6.0),
        is_missed=is_missed,
        post_high_pct=to_float(item.get("autopsy_post_high_pct", 15.0), 15.0),
        n_bars=V2_CHART_CANDLE_LIMIT,
    )


def _encode_snapshot_b64(snap_path):
    if snap_path and os.path.exists(snap_path):
        try:
            with open(snap_path, "rb") as sf:
                return base64.b64encode(sf.read()).decode("ascii")
        except Exception:
            pass
    return ""


def _resolve_pick_tp_stage(pick):
    """종목의 실제 TP 도달 단계 산출: 3(TP3), 2(TP2), 1(TP1), 0(TP1 미도달 최고가 종료)."""
    if not isinstance(pick, dict):
        return 3
    if bool(pick.get("tp3_hit")):
        return 3
    if bool(pick.get("tp2_hit")):
        return 2
    if bool(pick.get("tp1_hit")):
        return 1
    return 0


def _chapter_label_for_pick(prefix, pick):
    base = pick.get("base_coin") or "Pick"
    peak = to_float(pick.get("peak_pct"), 0.0)
    stage = _resolve_pick_tp_stage(pick)
    if stage >= 3:
        return f"{prefix} {base} Replay & TP3 Condition Reveal"
    if stage == 2:
        return f"{prefix} {base} Replay & TP2 Peak (+{peak:.1f}%)"
    if stage == 1:
        return f"{prefix} {base} Replay & TP1 Peak (+{peak:.1f}%)"
    return f"{prefix} {base} Peak +{peak:.1f}% (Short of TP1)"


def build_report_script_bundle(mode, selection, coin_meta_map=None, total_sec=None, intro_sec=REPORT_THUMB_INTRO_SEC):
    """
    --mode top3 (272s = 2s 커버 + 270s 본편) / --mode monday (242s = 2s 커버 + 240s 본편) 다국어 내레이션·SFX·챕터 번들 생성.
    - 0.0~2.0s 하트황소 썸네일 커버 인트로 + 오프닝 2.40s bull_snort 훅 포함
    - Before -> Replay -> 실제 TP 도달 단계별(TP3/TP2/TP1/TP1 미도달 종료) 스캐너 조건 공개(및 Regret 사후부검 교훈)
    - 팁/후원 0%, zh_tw 순수 번체
    """
    m = str(mode or "top3").strip().lower()
    if m == "top4":
        m = "top3"
    meta_map = coin_meta_map or {}
    date_str = str(selection.get("date_str") or datetime.now(KST).strftime("%Y-%m-%d"))
    intro_s = max(0.0, float(intro_sec or 0.0))

    segments = []
    chapters = []
    sfx_schedule = [{"key": "bull_snort", "at": 0.40, "vol": 0.78}]

    if m == "top3":
        body_tot = float((total_sec - intro_s) if total_sec else (TOP3_TOTAL_SEC - REPORT_THUMB_INTRO_SEC))
        tot = body_tot
        picks = list(selection.get("picks") or [])[:4]
        syms_en = ", ".join(p["base_coin"] for p in picks) or "Altcoins"
        chapters = [
            {"t": 0.0, "label_en": "Opening · TOP 4 PEAK Leaderboard"},
            {"t": 15.0, "label_en": _chapter_label_for_pick("#1", picks[0]) if len(picks) > 0 else "#1 Pick 1 Replay"},
            {"t": 75.0, "label_en": _chapter_label_for_pick("#2", picks[1]) if len(picks) > 1 else "#2 Pick 2 Replay"},
            {"t": 135.0, "label_en": _chapter_label_for_pick("#3", picks[2]) if len(picks) > 2 else "#3 Pick 3 Replay"},
            {"t": 195.0, "label_en": _chapter_label_for_pick("#4", picks[3]) if len(picks) > 3 else "#4 Pick 4 Replay"},
            {"t": 255.0, "label_en": "TOP 4 Recap & Next Catch"},
        ]
        segments.append(_weekly_multi_tts_fill({
            "key": "intro",
            "t0": 0.9,
            "t1": 14.2,
            "sub_en": f"B.C.S TOP 4 PEAK WINNERS ({syms_en}) · Real Candle Replay & Scanner Setup Reveal",
            "sub_ko_jp": f"B.C.S 실전 TOP 4 ({syms_en}) · 최고가 리플레이 & 포착 조건 공개!",
            "tts_en": f"Bullish Coin Scanner TOP 4 PEAK showcase: {syms_en}! Watch each real Bybit candle replay and the exact scanner conditions behind every catch. Let's roll the tape!",
            "tts_ko": f"비씨에스 스캐너 실전 최고가 TOP 4, {syms_en} 종목입니다! 실제 바이비트 차트 리플레이와 스캐너 포착 조건을 지금 공개합니다!",
            "tts_ja": f"ビーシーエス・スキャナー実績TOP4、{syms_en}！実際のチャートリプレイとスキャナー検出条件を公開します！",
            "tts_de": f"Bullish Coin Scanner TOP 4 PEAK-Auswahl: {syms_en}! Schauen wir auf das echte Kerzen-Replay und die Scanner-Bedingungen!",
            "tts_zh_tw": f"B.C.S 牛市掃描器實戰 TOP 4 高點精選：{syms_en}！今天完整揭曉實際 K 線回放與偵測條件，先看排行。",
        }, "top3", date_str=date_str, sym_txt=syms_en))

        for idx, p in enumerate(picks):
            t_base = 15.0 + idx * 60.0
            base = p["base_coin"]
            peak = p["peak_pct"]
            cond_en = "; ".join(p.get("reasons") or [])
            c_track = p.get("track_short") or p.get("track_type")
            c_track_ko = _track_label_ko(p.get("track_type"))
            score = p.get("score", 90)
            vol_m = p.get("vol_mult", 1.8)
            oi_r = p.get("oi_ratio", 12.0)
            tp_stage = _resolve_pick_tp_stage(p)

            sfx_schedule.extend([
                {"key": "whoosh", "at": t_base + 0.2, "vol": 0.42},
                {"key": "lock", "at": t_base + 10.2, "vol": 0.45},
            ])
            if tp_stage >= 1:
                sfx_schedule.append({"key": "tp1", "at": t_base + 19.0, "vol": 0.48})
            if tp_stage >= 2:
                sfx_schedule.append({"key": "tp2", "at": t_base + 27.5, "vol": 0.50})
            if tp_stage >= 3:
                sfx_schedule.append({"key": "tp3", "at": t_base + 38.2, "vol": 0.62})
            else:
                sfx_schedule.append({"key": "tick", "at": t_base + 38.2, "vol": 0.48})

            # 0~10s Before
            segments.append(_weekly_multi_tts_fill({
                "key": f"top3_{idx}_before",
                "t0": t_base + 0.6,
                "t1": t_base + 9.4,
                "sub_en": f"#{idx + 1} ${base} · Peak +{peak:.1f}% · Original Before Alert Snapshot",
                "sub_ko_jp": f"{idx + 1}위 ${base} (+{peak:.1f}%) · 포착 당시 Before 차트 확인",
                "tts_en": f"Number {idx + 1}, {base}, reaching plus {peak:.1f} percent peak. Here was the original Before snapshot at alert time.",
                "tts_ko": f"{idx + 1}위 {base}, 최고 플러스 {peak:.1f}퍼센트! 당시 텔레그램으로 전송된 실제 포착 직전 Before 차트입니다.",
                "tts_ja": f"第{idx + 1}位、{base}、最大プラス{peak:.1f}パーセント！こちらが検出直前のBeforeスナップショットです。",
                "tts_de": f"Platz {idx + 1}: {base} mit plus {peak:.1f} Prozent Peak. Hier der ursprüngliche Before-Snapshot zum Alarmzeitpunkt.",
                "tts_zh_tw": f"第 {idx + 1} 名 {base}，最高漲幅正 {peak:.1f}%！這就是當時發送的偵測前基準線與失效止損區域。",
            }, "top3", date_str=date_str, base=base, peak=peak, tp_stage=tp_stage))
            # 10~38s After live replay (실제 TP 도달 단계별 정직 표현)
            if tp_stage >= 3:
                rep_sg = {
                    "sub_en": f"${base} Live Replay · Clearing TP1, TP2 & TP3 up to +{peak:.1f}% Peak",
                    "sub_ko_jp": f"${base} 실전 캔들 리플레이 · TP1 → TP2 → TP3 (+{peak:.1f}%) 돌파!",
                    "tts_en": f"Now watch the live Bybit candles unfold after detection. Momentum clears TP1, surges through TP2, and explodes past TP3 toward plus {peak:.1f} percent!",
                    "tts_ko": f"포착 이후 실제 바이비트 캔들 흐름입니다. 1차와 2차 저항선을 연달아 돌파한 뒤, 3차 목표 TP3까지 폭발적으로 도달했습니다!",
                    "tts_ja": f"検出後の実際のバイビット足リプレイです。TP1、TP2を次々と突破し、TP3そしてピークのプラス{peak:.1f}パーセントまで急伸！",
                    "tts_de": f"Jetzt das Live-Kerzen-Replay: Nach der Erkennung bricht der Kurs durch TP1, TP2 und erreicht TP3 bis plus {peak:.1f} Prozent!",
                    "tts_zh_tw": f"看實戰 K 線一路突破 TP1、TP2 與 TP3，強勢噴出至最高正 {peak:.1f}%！",
                }
            elif tp_stage == 2:
                rep_sg = {
                    "sub_en": f"${base} Live Replay · Clearing TP1 & TP2 up to +{peak:.1f}% Peak",
                    "sub_ko_jp": f"${base} 실전 캔들 리플레이 · TP1 → TP2 돌파 · 최고 +{peak:.1f}% 달성!",
                    "tts_en": f"Now watch the live Bybit candles for {base}. Momentum clears TP1 and surges past TP2 to reach a peak of plus {peak:.1f} percent!",
                    "tts_ko": f"포착 이후 {base} 실제 바이비트 캔들 흐름입니다. 1차 저항 TP1과 2차 저항 TP2를 연달아 돌파하며 최고 플러스 {peak:.1f}퍼센트를 달성했습니다!",
                    "tts_ja": f"検出後の{base}実戦リプレイです。TP1とTP2を突破し、最大プラス{peak:.1f}パーセントまで到達しました！",
                    "tts_de": f"Jetzt das Live-Replay für {base}: Der Kurs bricht durch TP1 und TP2 bis zu einer Spitze von plus {peak:.1f} Prozent!",
                    "tts_zh_tw": f"看 {base} 實戰 K 線突破 TP1 與 TP2，最高推進至正 {peak:.1f}%！",
                }
            elif tp_stage == 1:
                rep_sg = {
                    "sub_en": f"${base} Live Replay · TP1 Reached · Peaked +{peak:.1f}%",
                    "sub_ko_jp": f"${base} 실전 캔들 리플레이 · TP1 돌파 · 최고 +{peak:.1f}% 달성 마감",
                    "tts_en": f"Now watch the live Bybit candles for {base}. Price clears TP1 and prints a peak gain of plus {peak:.1f} percent before concluding the cycle.",
                    "tts_ko": f"포착 이후 {base} 실제 캔들 흐름입니다. 1차 저항선 TP1을 돌파하며 최고 플러스 {peak:.1f}퍼센트를 달성하고 전략이 종료되었습니다.",
                    "tts_ja": f"検出後の{base}実戦リプレイです。第1目標TP1を突破し、最高プラス{peak:.1f}パーセントを達成してサイクル終了となりました。",
                    "tts_de": f"Live-Replay für {base}: TP1 wurde erreicht mit einer Spitze von plus {peak:.1f} Prozent bis zum Zyklusende.",
                    "tts_zh_tw": f"看 {base} 實戰 K 線突破第一目標 TP1，最高達到正 {peak:.1f}% 後完成本次循環。",
                }
            else:
                rep_sg = {
                    "sub_en": f"${base} Live Replay · Peaked +{peak:.1f}% (Closed Short of TP1)",
                    "sub_ko_jp": f"${base} 실전 리플레이 · 최고 +{peak:.1f}% 달성 후 TP1 미도달 전략 종료",
                    "tts_en": f"Watch the live Bybit candles for {base}. The detected setup climbed to a peak of plus {peak:.1f} percent, but unfortunately closed short of TP1 to conclude the strategy.",
                    "tts_ko": f"{base} 실전 캔들 흐름입니다. 감지된 전략이 아쉽게도 최고가 플러스 {peak:.1f}퍼센트를 달성하고 TP1 미도달로 전략 종료되었습니다.",
                    "tts_ja": f"{base}の実戦リプレイです。検出された戦略は最高プラス{peak:.1f}パーセントを達成しましたが、惜しくもTP1未到達で戦略終了となりました。",
                    "tts_de": f"Live-Replay für {base}: Das Setup erreichte plus {peak:.1f} Prozent Spitze, schloss jedoch leider knapp vor TP1 ab.",
                    "tts_zh_tw": f"{base} 實戰 K 線回放：偵測策略最高達到正 {peak:.1f}%，但遺憾未能觸及 TP1 即結束本次策略。",
                }
            rep_sg.update({"key": f"top3_{idx}_replay", "t0": t_base + 10.6, "t1": t_base + 37.2})
            segments.append(_weekly_multi_tts_fill(rep_sg, "top3", date_str=date_str, base=base, peak=peak, tp_stage=tp_stage))

            # 38~60s Condition Reveal (실제 TP 도달 단계별 정직 표현)
            if tp_stage >= 3:
                rev_sg = {
                    "sub_en": f"TP3 Unlocked · ${base}: {c_track} | {score}pts · Vol x{vol_m:.1f} · OI {oi_r:.1f}%",
                    "sub_ko_jp": f"🔓 TP3 포착 조건 공개 · ${base}: {c_track_ko} | {score}점 · 거래량 {vol_m:.1f}x · OI {oi_r:.1f}%",
                    "tts_en": f"TP3 hit, condition reveal unlocked! {base} fired on {c_track}, score {score}, volume {vol_m:.1f}x, OI ratio {oi_r:.1f} percent. Key triggers: {cond_en}.",
                    "tts_ko": f"TP3 돌파 완료, 스캐너 포착 조건을 최초 공개합니다! {base} 종목은 {c_track} 트랙, {score}점, 거래량 {vol_m:.1f}배, OI 비중 {oi_r:.1f}퍼센트 조건이 겹쳤습니다.",
                    "tts_ja": f"TP3到達につき検出条件を公開！{base}は{c_track}、スコア{score}点、出来高{vol_m:.1f}倍、OI比率{oi_r:.1f}パーセントが揃いました。",
                    "tts_de": f"TP3 erreicht, Bedingungen enthüllt! {base} startete mit {c_track}, Score {score}, Volumen {vol_m:.1f}x und OI-Quote {oi_r:.1f} Prozent.",
                    "tts_zh_tw": f"成功站上 TP3，公開觸發條件！{base} 觸發自 {c_track}，綜合評分 {score} 分，成交量 {vol_m:.1f} 倍與 OI 佔比 {oi_r:.1f}%。",
                }
            elif tp_stage >= 1:
                tp_lbl = f"TP{tp_stage}"
                rev_sg = {
                    "sub_en": f"{tp_lbl} Hit · Peak +{peak:.1f}% · ${base}: {c_track} | {score}pts · Vol x{vol_m:.1f}",
                    "sub_ko_jp": f"🔓 {tp_lbl} 달성 · 최고 +{peak:.1f}% · ${base}: {c_track_ko} | {score}점 · 거래량 {vol_m:.1f}x",
                    "tts_en": f"{tp_lbl} reached with plus {peak:.1f} percent peak. Scanner setup for {base}: {c_track}, score {score}, volume {vol_m:.1f}x, OI ratio {oi_r:.1f} percent. Key triggers: {cond_en}.",
                    "tts_ko": f"{tp_lbl} 돌파 및 최고 플러스 {peak:.1f}퍼센트 달성! {base} 포착 조건은 {c_track} 트랙, {score}점, 거래량 {vol_m:.1f}배, OI 비중 {oi_r:.1f}퍼센트였습니다.",
                    "tts_ja": f"{tp_lbl}突破・最高プラス{peak:.1f}パーセント達成！{base}は{c_track}、スコア{score}点、出来高{vol_m:.1f}倍、OI比率{oi_r:.1f}パーセントでの検出でした。",
                    "tts_de": f"{tp_lbl} erreicht mit plus {peak:.1f} Prozent Spitze! {base} startete mit {c_track}, Score {score}, Volumen {vol_m:.1f}x und OI-Quote {oi_r:.1f} Prozent.",
                    "tts_zh_tw": f"突破 {tp_lbl} 並達最高正 {peak:.1f}%！{base} 觸發自 {c_track}，評分 {score} 分，成交量 {vol_m:.1f} 倍與 OI 佔比 {oi_r:.1f}%。",
                }
            else:
                rev_sg = {
                    "sub_en": f"Peak +{peak:.1f}% (Short of TP1) · ${base}: {c_track} | {score}pts · Vol x{vol_m:.1f}",
                    "sub_ko_jp": f"📊 최고 +{peak:.1f}% (TP1 미도달 종료) · ${base}: {c_track_ko} | {score}점 · 거래량 {vol_m:.1f}x",
                    "tts_en": f"Concluded at plus {peak:.1f} percent peak just short of TP1. Here is the scanner setup for {base}: {c_track}, score {score}, volume {vol_m:.1f}x, OI ratio {oi_r:.1f} percent.",
                    "tts_ko": f"아쉽게도 최고 플러스 {peak:.1f}퍼센트 달성 후 TP1 미도달로 종료된 {base} 포착 조건입니다. {c_track} 트랙, {score}점, 거래량 {vol_m:.1f}배, OI 비중 {oi_r:.1f}퍼센트였습니다.",
                    "tts_ja": f"惜しくもTP1未到達・最高プラス{peak:.1f}パーセントで終了した{base}の検出条件です。{c_track}、スコア{score}点、出来高{vol_m:.1f}倍でした。",
                    "tts_de": f"Bei plus {peak:.1f} Prozent Spitze knapp vor TP1 beendet. Setup für {base}: {c_track}, Score {score}, Volumen {vol_m:.1f}x.",
                    "tts_zh_tw": f"遺憾未能觸及 TP1、於最高正 {peak:.1f}% 結束策略的 {base} 偵測條件：{c_track}，評分 {score} 分，成交量 {vol_m:.1f} 倍。",
                }
            rev_sg.update({"key": f"top3_{idx}_reveal", "t0": t_base + 38.6, "t1": t_base + 59.2})
            segments.append(_weekly_multi_tts_fill(rev_sg, "top3", date_str=date_str, base=base, peak=peak, score=score, c_track=c_track, tp_stage=tp_stage))

        segments.append(_weekly_multi_tts_fill({
            "key": "outro",
            "t0": 255.8,
            "t1": tot - 1.0,
            "sub_en": "TOP 4 PEAK Review Complete · Follow & Enable Alerts for Next Breakout 🔔",
            "sub_ko_jp": "실전 TOP 4 급등 및 포착 조건 공개 완료 · 팔로우 + 알림설정 🔔",
            "tts_en": "There you have this cycle's TOP 4 PEAK winners with full scanner conditions revealed. Follow and enable alerts before the next breakout!",
            "tts_ko": "지금까지 실전 TOP 4 급등 종목과 포착 조건이었습니다. 다음 대시세 포착을 놓치지 않도록 팔로우와 알림 설정 부탁드립니다!",
            "tts_ja": "以上、実績TOP4と検出条件の公開でした。次の急騰アラートを見逃さないようフォローと通知オンをお願いします！",
            "tts_de": "Das waren die TOP 4 PEAK-Gewinner mit allen Scanner-Bedingungen. Jetzt folgen und Benachrichtigungen aktivieren!",
            "tts_zh_tw": "以上就是本次 TOP 4 實戰精選與偵測條件公開。追蹤本頻道與開啟小鈴鐺，掌握下一次爆發！",
        }, "top3", date_str=date_str))
    else:
        body_tot = float((total_sec - intro_s) if total_sec else (MONDAY_TOTAL_SEC - REPORT_THUMB_INTRO_SEC))
        tot = body_tot
        top2 = list(selection.get("top2") or [])[:2]
        missed2 = list(selection.get("missed2") or [])[:2]
        stats = dict(selection.get("stats") or {})
        chapters = [
            {"t": 0.0, "label_en": "Weekly Quantitative Review & Stats"},
            {"t": 20.0, "label_en": _chapter_label_for_pick("TOP #1", top2[0]) if len(top2) > 0 else "TOP #1 Winner"},
            {"t": 70.0, "label_en": _chapter_label_for_pick("TOP #2", top2[1]) if len(top2) > 1 else "TOP #2 Winner"},
            {"t": 120.0, "label_en": f"Regret #1 {missed2[0]['base_coin'] if len(missed2) > 0 else 'Lesson 1'} · Postmortem"},
            {"t": 165.0, "label_en": f"Regret #2 {missed2[1]['base_coin'] if len(missed2) > 1 else 'Lesson 2'} · Postmortem"},
            {"t": 210.0, "label_en": "4-Coin Summary & Next Week Focus"},
        ]
        segments.append(_weekly_multi_tts_fill({
            "key": "intro",
            "t0": 0.9,
            "t1": 19.2,
            "sub_en": f"Monday Review ({date_str}) · {stats.get('total_signals', 0)} Alerts · Best Peak +{stats.get('best_peak_pct', 0):.1f}%",
            "sub_ko_jp": f"{date_str} 주간 정량 복기 · 추적 {stats.get('total_signals', 0)}건 · 최고 +{stats.get('best_peak_pct', 0):.1f}% (TOP 2 & 아쉬운 2선)",
            "tts_en": (
                f"Bullish Coin Scanner Monday Review for {date_str}! This week logged {stats.get('total_signals', 0)} tracked alerts, "
                f"with our top runner hitting plus {stats.get('best_peak_pct', 0):.1f} percent. Let's review our TOP 2 peaks and 2 biggest regret invalidations."
            ),
            "tts_ko": (
                f"{date_str} 비씨에스 스캐너 월요 주간 복기! 최근 7일 {stats.get('total_signals', 0)}건 추적, 최고 수익 플러스 {stats.get('best_peak_pct', 0):.1f}퍼센트를 기록했습니다. "
                f"TOP 2 급등과 가장 아쉬운 손절 2선을 복기합니다."
            ),
            "tts_ja": (
                f"{date_str} 週間定量レビュー！今週は{stats.get('total_signals', 0)}件を追跡し、最高プラス{stats.get('best_peak_pct', 0):.1f}パーセントを記録。"
                f"TOP2銘柄と惜敗した損切り2銘柄を検証します。"
            ),
            "tts_de": (
                f"Montags-Rückblick für {date_str}! {stats.get('total_signals', 0)} Signale verfolgt, bester Peak plus {stats.get('best_peak_pct', 0):.1f} Prozent. "
                f"Schauen wir auf unsere TOP 2 Gewinner und 2 schmerzhafte Lektionen."
            ),
            "tts_zh_tw": (
                f"{date_str} 本週復盤：兩檔最佳強勢幣種與兩檔遺憾止損教訓。"
                f"過去七日共追蹤 {stats.get('total_signals', 0)} 檔訊號，最高漲幅達正 {stats.get('best_peak_pct', 0):.1f}%。"
            ),
        }, "monday", date_str=date_str))

        for idx, p in enumerate(top2):
            t_base = 20.0 + idx * 50.0
            base = p["base_coin"]
            peak = p["peak_pct"]
            c_track = p.get("track_short") or p.get("track_type")
            c_track_ko = _track_label_ko(p.get("track_type"))
            score = p.get("score", 90)
            tp_stage = _resolve_pick_tp_stage(p)
            sfx_schedule.append({"key": "whoosh", "at": t_base + 0.2, "vol": 0.42})
            if tp_stage >= 1:
                sfx_schedule.append({"key": "tp1", "at": t_base + 14.5, "vol": 0.48})
            if tp_stage >= 2:
                sfx_schedule.append({"key": "tp2", "at": t_base + 22.0, "vol": 0.50})
            if tp_stage >= 3:
                sfx_schedule.append({"key": "tp3", "at": t_base + 32.2, "vol": 0.62})
            else:
                sfx_schedule.append({"key": "tick", "at": t_base + 32.2, "vol": 0.48})

            if tp_stage >= 3:
                mon_rep = {
                    "sub_en": f"${base} Real Candle Replay · Clearing TP1, TP2 & TP3 (+{peak:.1f}%)",
                    "sub_ko_jp": f"${base} 실전 캔들 리플레이 · TP1 · TP2 · TP3 (+{peak:.1f}%) 돌파",
                    "tts_en": f"Replaying {base} live through TP1, TP2, and TP3 breakout expansion up to plus {peak:.1f} percent.",
                    "tts_ko": f"{base} 종목이 TP1과 TP2를 넘어 TP3까지 돌파한 실전 리플레이입니다.",
                    "tts_ja": f"{base}がTP1・TP2を越えてTP3へ到達した実戦リプレイです。",
                    "tts_de": f"Live-Replay von {base} über TP1 und TP2 bis zum TP3-Durchbruch.",
                    "tts_zh_tw": f"看實戰 K 線一路突破 TP1、TP2 與 TP3 達到正 {peak:.1f}%。",
                }
                mon_rev = {
                    "sub_en": f"TP3 Condition Reveal · ${base}: {c_track} · Score {score}",
                    "sub_ko_jp": f"🔓 TP3 포착 조건 공개 · ${base}: {c_track_ko} · {score}점 타점",
                    "tts_en": f"TP3 condition reveal: {base} triggered via {c_track} at {score} points with volume expansion.",
                    "tts_ko": f"TP3 달성으로 공개하는 조건: {base}는 {c_track} 트랙, {score}점 돌파 타점이었습니다.",
                    "tts_ja": f"TP3到達で公開：{base}は{c_track}、スコア{score}点での検出でした。",
                    "tts_de": f"Bedingungen bei TP3: {base} über {c_track} mit {score} Punkten ausgelöst.",
                    "tts_zh_tw": f"成功站上 TP3，公開觸發條件：{base} 觸發於 {c_track} 評分 {score} 分。",
                }
            elif tp_stage >= 1:
                tp_lbl = f"TP{tp_stage}"
                mon_rep = {
                    "sub_en": f"${base} Real Candle Replay · {tp_lbl} Hit · Peak +{peak:.1f}%",
                    "sub_ko_jp": f"${base} 실전 캔들 리플레이 · {tp_lbl} 돌파 · 최고 +{peak:.1f}% 달성",
                    "tts_en": f"Replaying {base} live as momentum clears {tp_lbl} up to a peak of plus {peak:.1f} percent.",
                    "tts_ko": f"{base} 종목이 {tp_lbl} 저항을 돌파하며 최고 플러스 {peak:.1f}퍼센트를 달성한 실전 리플레이입니다.",
                    "tts_ja": f"{base}が{tp_lbl}を突破し最高プラス{peak:.1f}パーセントを達成した実戦リプレイです。",
                    "tts_de": f"Live-Replay von {base} über {tp_lbl} bis zu einer Spitze von plus {peak:.1f} Prozent.",
                    "tts_zh_tw": f"看 {base} 實戰 K 線突破 {tp_lbl} 達到最高正 {peak:.1f}%。",
                }
                mon_rev = {
                    "sub_en": f"{tp_lbl} Peak Setup · ${base}: {c_track} · Score {score}",
                    "sub_ko_jp": f"🔓 {tp_lbl} 달성 조건 · ${base}: {c_track_ko} · {score}점 타점",
                    "tts_en": f"{tp_lbl} setup review: {base} triggered via {c_track} at {score} points with volume expansion.",
                    "tts_ko": f"{tp_lbl} 달성 포착 조건: {base}는 {c_track} 트랙, {score}점 돌파 타점이었습니다.",
                    "tts_ja": f"{tp_lbl}到達の検出条件：{base}は{c_track}、スコア{score}点での検出でした。",
                    "tts_de": f"Setup bei {tp_lbl}: {base} über {c_track} mit {score} Punkten ausgelöst.",
                    "tts_zh_tw": f"{tp_lbl} 達成觸發條件：{base} 觸發於 {c_track} 評分 {score} 分。",
                }
            else:
                mon_rep = {
                    "sub_en": f"${base} Real Candle Replay · Peaked +{peak:.1f}% (Closed Short of TP1)",
                    "sub_ko_jp": f"${base} 실전 리플레이 · 최고 +{peak:.1f}% 달성 후 TP1 미도달 전략 종료",
                    "tts_en": f"Replaying {base}: the detected setup reached plus {peak:.1f} percent peak, but unfortunately closed short of TP1 to conclude the strategy.",
                    "tts_ko": f"{base} 실전 리플레이입니다. 감지된 전략이 아쉽게도 최고가 플러스 {peak:.1f}퍼센트를 달성하고 TP1 미도달로 전략 종료되었습니다.",
                    "tts_ja": f"{base}の実戦リプレイです。最高プラス{peak:.1f}パーセントを達成しましたが、惜しくもTP1未到達で戦略終了となりました。",
                    "tts_de": f"Live-Replay von {base}: Plus {peak:.1f} Prozent Spitze erreicht, jedoch knapp vor TP1 beendet.",
                    "tts_zh_tw": f"{base} 實戰回放：最高達到正 {peak:.1f}%，但遺憾未能觸及 TP1 即結束策略。",
                }
                mon_rev = {
                    "sub_en": f"Peak +{peak:.1f}% (Short of TP1) · ${base}: {c_track} · Score {score}",
                    "sub_ko_jp": f"📊 최고 +{peak:.1f}% (TP1 미도달 종료) · ${base}: {c_track_ko} · {score}점",
                    "tts_en": f"Strategy concluded at plus {peak:.1f} percent peak short of TP1: {base} fired via {c_track} at {score} points.",
                    "tts_ko": f"최고 플러스 {peak:.1f}퍼센트 달성 후 TP1 미도달 종료: {base}는 {c_track} 트랙, {score}점 타점이었습니다.",
                    "tts_ja": f"TP1未到達・最高プラス{peak:.1f}パーセント終了：{base}は{c_track}、スコア{score}点でした。",
                    "tts_de": f"Knapp vor TP1 bei plus {peak:.1f} Prozent beendet: {base} über {c_track} mit {score} Punkten.",
                    "tts_zh_tw": f"最高正 {peak:.1f}% 未及 TP1 結束：{base} 觸發於 {c_track} 評分 {score} 分。",
                }

            mon_rep.update({"key": f"mon_top_{idx}_replay", "t0": t_base + 10.5, "t1": t_base + 31.4})
            mon_rev.update({"key": f"mon_top_{idx}_reveal", "t0": t_base + 32.6, "t1": t_base + 49.4})
            segments.extend([
                _weekly_multi_tts_fill({
                    "key": f"mon_top_{idx}_before",
                    "t0": t_base + 0.6,
                    "t1": t_base + 9.4,
                    "sub_en": f"TOP #{idx + 1} ${base} (+{peak:.1f}%) · Original Before Alert Chart",
                    "sub_ko_jp": f"주간 TOP {idx + 1} ${base} (+{peak:.1f}%) · 포착 직전 Before 차트",
                    "tts_en": f"Weekly TOP {idx + 1}: {base}, surging plus {peak:.1f} percent. Original Before alert chart.",
                    "tts_ko": f"주간 TOP {idx + 1} {base}, 플러스 {peak:.1f}퍼센트! 포착 당시 Before 차트입니다.",
                    "tts_ja": f"週間TOP{idx + 1}、{base}、プラス{peak:.1f}パーセント！検出時のBeforeチャートです。",
                    "tts_de": f"Wochen-TOP {idx + 1}: {base} mit plus {peak:.1f} Prozent. Hier der Before-Snapshot.",
                    "tts_zh_tw": f"本週最佳第 {idx + 1} 名 {base}，最高正 {peak:.1f}%，偵測前結構圖表。",
                }, "monday", date_str=date_str, base=base, peak=peak, tp_stage=tp_stage),
                _weekly_multi_tts_fill(mon_rep, "monday", date_str=date_str, base=base, peak=peak, tp_stage=tp_stage),
                _weekly_multi_tts_fill(mon_rev, "monday", date_str=date_str, base=base, peak=peak, score=score, c_track=c_track, tp_stage=tp_stage),
            ])

        for idx, m_it in enumerate(missed2):
            t_base = 120.0 + idx * 45.0
            base = m_it["base_coin"]
            sl_p = m_it["sl_pct"]
            mfe = m_it["max_favorable_pct"]
            post_hi = m_it["autopsy_post_high_pct"]
            atype = m_it["autopsy_type"]
            atype_ko = AUTOPSY_KO_MAP.get(atype, atype)
            btc_1h = m_it["btc_1h_pct"]
            sfx_schedule.extend([
                {"key": "whoosh", "at": t_base + 0.2, "vol": 0.42},
                {"key": "tick", "at": t_base + 22.2, "vol": 0.45},
            ])
            segments.extend([
                _weekly_multi_tts_fill({
                    "key": f"mon_missed_{idx}_replay",
                    "t0": t_base + 0.6,
                    "t1": t_base + 21.4,
                    "sub_en": f"Regret #{idx + 1} ${base} · +{mfe:.1f}% MFE -> {sl_p:.1f}% SL -> 24H Post +{post_hi:.1f}%",
                    "sub_ko_jp": f"아쉬운 종목 {idx + 1} ${base} · +{mfe:.1f}% 반등 후 {sl_p:.1f}% 손절 (사후 +{post_hi:.1f}%)",
                    "tts_en": (
                        f"Missed regret number {idx + 1}: {base}, stopped at {sl_p:.1f} percent after touching plus {mfe:.1f} percent MFE. "
                        f"Watch the 24-hour post-stop path reaching plus {post_hi:.1f} percent."
                    ),
                    "tts_ko": (
                        f"아쉬운 무효화 {idx + 1}선 {base}: 플러스 {mfe:.1f}퍼센트 도달 후 {sl_p:.1f}퍼센트 손절되었고, 이후 24시간 내 +{post_hi:.1f}퍼센트 경로를 보였습니다."
                    ),
                    "tts_ja": (
                        f"惜敗{idx + 1}銘柄目 {base}：+{mfe:.1f}%後に{sl_p:.1f}%で損切りとなり、その後24時間で+{post_hi:.1f}%の動きとなりました。"
                    ),
                    "tts_de": (
                        f"Verpasste Chance {idx + 1}: {base}, Stop bei {sl_p:.1f}% nach +{mfe:.1f}% MFE, gefolgt von +{post_hi:.1f}% im 24h-Pfad."
                    ),
                    "tts_zh_tw": (
                        f"遺憾止損第 {idx + 1} 檔 {base}：曾達正 {mfe:.1f}% 後觸發 {sl_p:.1f}% 止損，止損後 24 小時反彈達正 {post_hi:.1f}%。"
                    ),
                }, "monday", date_str=date_str, base=base, sl_p=sl_p, mfe=mfe, post_hi=post_hi),
                _weekly_multi_tts_fill({
                    "key": f"mon_missed_{idx}_card",
                    "t0": t_base + 22.5,
                    "t1": t_base + 44.2,
                    "sub_en": f"{atype} (BTC {btc_1h:+.1f}%) · {m_it['lesson_en']}",
                    "sub_ko_jp": f"[{atype_ko} · BTC {btc_1h:+.1f}%] {m_it['lesson_ko']}",
                    "tts_en": f"Postmortem verdict: {atype}, BTC 1H was {btc_1h:+.1f} percent. Key lesson: {m_it['lesson_en']}",
                    "tts_ko": f"사후 부검 판정 {atype}, 당시 비트 1시간 {btc_1h:+.1f}퍼센트. 핵심 교훈: {m_it['lesson_ko']}",
                    "tts_ja": f"事後検証は{atype}、BTC1時間足は{btc_1h:+.1f}%。教訓：{m_it['lesson_ja']}",
                    "tts_de": f"Postmortem: {atype}, BTC 1H lag bei {btc_1h:+.1f}%. Lektion: {m_it['lesson_de']}",
                    "tts_zh_tw": f"止損觸發後卻出現強勁反彈，來檢視事後數據與風控啟示：{atype}。{m_it['lesson_zh_tw']}",
                }, "monday", date_str=date_str, base=base, btc_1h=btc_1h, lesson_en=m_it["lesson_en"], atype=atype),
            ])

        segments.append(_weekly_multi_tts_fill({
            "key": "outro",
            "t0": 210.8,
            "t1": tot - 1.0,
            "sub_en": "Weekly 4-Coin Scorecard Complete · Subscribe & Enable Alerts 🔔",
            "sub_ko_jp": "주간 4종목 스코어카드 완료 · 구독 & 알림설정으로 다음 포착을 받으세요 🔔",
            "tts_en": "That wraps our four-coin weekly scorecard! Keep risk tight, let data guide every filter update, and subscribe for the next scan!",
            "tts_ko": "4개 종목 주간 스코어카드를 마칩니다. 손실은 짧게, 데이터로 필터를 진화시키며 다음 주 포착으로 돌아오겠습니다!",
            "tts_ja": "今週の4銘柄レビューは以上です。リスクを厳格に抑え、データで進化を続けます。フォローをお忘れなく！",
            "tts_de": "Das war der 4-Coin-Wochenrückblick! Risiko eng begrenzen und für die nächsten Scans abonnieren!",
            "tts_zh_tw": "以上就是本週四檔幣種復盤。嚴守風險控管並持續透過數據最佳化策略，訂閱我們掌握下週突破！",
        }, "monday", date_str=date_str))

    for sg in segments:
        for lk in ALL_KNOWN_LOCALE_KEYS:
            assert_zero_tip_text(sg.get(f"tts_{lk}", ""))
        if contains_simplified_cn(sg.get("tts_zh_tw", "")):
            raise ValueError(f"Simplified CN detected in zh_tw segment {sg.get('key')}: {sg.get('tts_zh_tw')}")

    # X 자동재생 대응: 0.0~intro_s(2.0초) 하트황소 썸네일 커버에 맞춰 모든 챕터·세그먼트·SFX를 +intro_s 동기 이동
    if intro_s > 0:
        for sg in segments:
            sg["t0"] = round(float(sg["t0"]) + intro_s, 2)
            sg["t1"] = round(float(sg["t1"]) + intro_s, 2)
        for sfx_it in sfx_schedule:
            sfx_it["at"] = round(float(sfx_it["at"]) + intro_s, 2)
        cover_lbl = "Cover · TOP 4 PEAK Winners" if m == "top3" else "Cover · Weekly Review"
        chapters = [{"t": 0.0, "label_en": cover_lbl}] + [
            {"t": round(float(c["t"]) + intro_s, 1), "label_en": c["label_en"]} for c in chapters
        ]
        tot = round(float(tot) + intro_s, 1)

    out = {
        "mode": m,
        "date_str": date_str,
        "total_sec": float(tot),
        "intro_sec": float(intro_s),
        "bull_snort_at": round(0.40 + intro_s, 2),
        "chapters": chapters,
        "sfx_schedule": sfx_schedule,
        "segments": segments,
        "coin_meta_map": meta_map,
    }
    if m == "top3":
        out["picks"] = selection.get("picks") or []
    else:
        out["top2"] = selection.get("top2") or []
        out["missed2"] = selection.get("missed2") or []
        out["stats"] = selection.get("stats") or {}
    return out


def render_weekly_report_html(bundle, coin_chart_payloads, lang="en"):
    """
    주간 TOP 3(210초) / 월요 복기(240초) 공용 V2 포착영상 동일 차트(LightweightCharts · 260봉 · MA5/9/20 · 거래량 · 시네마 자막 · 3D 황소) 렌더러.
    - lang="en": 100% 순수 영문·숫자 고정(UTC, CJK 0건 · 유튜브 MLA 마스터용)
    - lang="ko_jp": 한국어 UI/자막/해설 + KST 기준(X/SNS 한·일 버전용, JP-3 보이스와 결합)
    """
    canon = canonical_lang(lang)
    is_en = (canon == "en")
    mode = bundle["mode"]
    total_sec = float(bundle["total_sec"])
    bull_js = get_bull_3d_js()
    lw_tags = _get_lw_charts_script_tags()

    localized_items = []
    for raw_it in coin_chart_payloads:
        base_c = str(raw_it.get("baseCoin") or _base_coin_str(raw_it.get("symbol")))
        sym_c = str(raw_it.get("symbol") or f"{base_c}USDT").upper()
        is_m = bool(raw_it.get("isMissed"))
        entry_p = max(1e-8, to_float(raw_it.get("price") or raw_it.get("entry_price"), 1.0))
        sl_pct = to_float(raw_it.get("slPct"), -6.0)
        if sl_pct > 0:
            sl_pct = -sl_pct
        sl_p = to_float(raw_it.get("stopPrice"), entry_p * (1.0 - abs(sl_pct) / 100.0))
        if sl_p <= 0 or sl_p >= entry_p:
            sl_p = entry_p * (1.0 - max(0.02, abs(sl_pct) / 100.0))
        tp1_p = to_float(raw_it.get("tp1"), entry_p * 1.06)
        tp2_p = to_float(raw_it.get("tp2"), entry_p * 1.12)
        tp3_p = to_float(raw_it.get("tp3"), entry_p * 1.18)
        peak_pct = to_float(raw_it.get("peakPct"), 0.0)
        mfe_pct = to_float(raw_it.get("maxFavorablePct"), 0.0)
        post_hi_pct = to_float(raw_it.get("postHighPct"), 0.0)
        raw_peak_p = to_float(raw_it.get("peakPrice"), 0.0)
        peak_p = raw_peak_p if raw_peak_p > entry_p else entry_p * (1.0 + max(0.05, peak_pct / 100.0))

        candles_raw = list(raw_it.get("candles") or [])
        entry_idx = int(to_float(raw_it.get("entryBarIdx"), max(0, len(candles_raw) // 2)))
        entry_idx = max(0, min(max(0, len(candles_raw) - 1), entry_idx)) if candles_raw else 0
        tf_name = str(raw_it.get("tfName") or (candles_raw[-1].get("tf") if candles_raw else "15m") or "15m")
        step_sec = int(to_float(raw_it.get("stepSec") or (candles_raw[-1].get("step_sec") if candles_raw else 900), 900))
        tz_off = 0 if is_en else (9 * 3600)
        tz_lbl = "UTC" if is_en else "KST"

        pre_bars = candles_raw[: max(1, entry_idx + 1)] if candles_raw else []
        pre_lo = min([to_float(b.get("l"), entry_p) for b in pre_bars] + [sl_p * 0.99, entry_p * 0.96]) if pre_bars else min(sl_p, entry_p * 0.94)
        pre_hi = max([to_float(b.get("h"), entry_p) for b in pre_bars] + [entry_p * 1.12]) if pre_bars else entry_p * 1.12
        if pre_hi <= pre_lo:
            pre_lo, pre_hi = entry_p * 0.94, entry_p * 1.10
        pre_span = max(pre_hi - pre_lo, entry_p * 0.05)
        post_hi_all = max([to_float(b.get("h"), peak_p) for b in candles_raw] + [peak_p]) if candles_raw else peak_p
        up_comp = float(np.clip((pre_span * 1.05) / max(post_hi_all - pre_hi, entry_p * 0.05), 0.16, 1.0)) if post_hi_all > pre_hi else 1.0
        down_comp = float(np.clip((pre_span * 0.25) / max(pre_lo - sl_p, entry_p * 0.01), 0.18, 1.0)) if sl_p < pre_lo else 1.0

        def _fwd_w(val):
            v = to_float(val, entry_p)
            if v > pre_hi:
                return pre_hi + (v - pre_hi) * up_comp
            if v < pre_lo:
                return pre_lo - (pre_lo - v) * down_comp
            return v

        c_list, v_list, m5_list, m9_list, m20_list, t_strs = [], [], [], [], [], []
        c_raw_vals = []
        last_t = -1
        for b in candles_raw:
            ts_raw = int(to_float(b.get("t"), 0))
            t_s = ts_raw + tz_off
            if t_s <= last_t:
                t_s = last_t + max(60, step_sec)
            last_t = t_s
            o = to_float(b.get("o"), entry_p)
            h = to_float(b.get("h"), o)
            l = to_float(b.get("l"), o)
            c = to_float(b.get("c"), o)
            v = to_float(b.get("v"), 1000.0)
            m5 = to_float(b.get("ma5"), c)
            m9 = to_float(b.get("ma9"), c)
            m20 = to_float(b.get("ma20"), c)
            c_list.append({"time": t_s, "open": _fwd_w(o), "high": _fwd_w(h), "low": _fwd_w(l), "close": _fwd_w(c)})
            c_raw_vals.append({"o": o, "h": h, "l": l, "c": c, "m5": m5, "m9": m9, "m20": m20})
            v_list.append({"time": t_s, "value": v, "color": "rgba(16,185,129,0.40)" if c >= o else "rgba(239,68,68,0.40)"})
            m5_list.append({"time": t_s, "value": _fwd_w(m5)})
            m9_list.append({"time": t_s, "value": _fwd_w(m9)})
            m20_list.append({"time": t_s, "value": _fwd_w(m20)})
            if ts_raw > 0:
                t_strs.append(datetime.fromtimestamp(ts_raw + tz_off, tz=timezone.utc).strftime(f"%Y-%m-%d %H:%M {tz_lbl}"))
            else:
                t_strs.append(tz_lbl)

        ws_cnt = max(54, min(115, int(round(len(c_list) * 0.40)))) if c_list else 0
        ws_tail = [{"time": c_list[-1]["time"] + (i * step_sec)} for i in range(1, ws_cnt + 1)] if c_list else []

        sl_bar_idx = entry_idx
        mfe_bar_idx = entry_idx
        post_bar_idx = entry_idx
        peak_bar_idx = entry_idx
        if c_raw_vals:
            post_bars = list(enumerate(c_raw_vals))[entry_idx:]
            if is_m:
                sl_hits = [i for i, bb in post_bars if bb["l"] <= sl_p or bb["c"] <= sl_p]
                sl_bar_idx = sl_hits[0] if sl_hits else min(len(c_raw_vals) - 1, entry_idx + max(4, (len(c_raw_vals) - entry_idx) // 3))
                before_sl = c_raw_vals[entry_idx:max(entry_idx + 1, sl_bar_idx + 1)]
                if before_sl:
                    mfe_bar_idx = entry_idx + int(np.argmax([bb["h"] for bb in before_sl]))
                after_sl = c_raw_vals[sl_bar_idx:]
                if after_sl:
                    post_bar_idx = sl_bar_idx + int(np.argmax([bb["h"] for bb in after_sl]))
            elif post_bars:
                peak_bar_idx = entry_idx + int(np.argmax([bb["h"] for _, bb in post_bars]))

        if entry_p >= 1000:
            dec = 2
        elif entry_p >= 10:
            dec = 3
        elif entry_p >= 1:
            dec = 4
        elif entry_p >= 0.01:
            dec = 5
        elif entry_p >= 0.0001:
            dec = 6
        else:
            dec = min(10, max(6, -int(math.floor(math.log10(max(entry_p, 1e-10)))) + 4))
        atype_raw = str(raw_it.get("autopsyType") or "STRUCTURE_BREAK")
        atype_lbl = AUTOPSY_EN_MAP.get(atype_raw, _ascii_clean(atype_raw, "Support Break")) if is_en else AUTOPSY_KO_MAP.get(atype_raw, atype_raw)
        track_en = _ascii_clean(raw_it.get("trackShort") or "Track Quant", "Track Quant")
        track_ko = str(raw_it.get("trackKo") or raw_it.get("trackShort") or "Quant Track")
        reasons_clean = [_ascii_clean(r, "Signal Trigger Confirmed") for r in (raw_it.get("reasons") or []) if _ascii_clean(r)]
        if not reasons_clean:
            reasons_clean = [f"{track_en} Trigger"]

        lesson_txt = _ascii_clean(raw_it.get("lessonEn"), "Enforce regime filter & confirmation close.") if is_en else str(raw_it.get("lessonKo") or raw_it.get("lessonEn") or "")
        cause_txt = _ascii_clean(raw_it.get("cause"), atype_lbl)
        if is_en:
            prof_meta = _ascii_clean(f"{raw_it.get('sector') or 'Perpetual Altcoin'} · MC {raw_it.get('mcStr') or 'N/A'} · 24H {raw_it.get('volStr') or 'N/A'}")
        else:
            prof_meta = f"{raw_it.get('sector') or 'Perpetual Altcoin'} · 시총 {raw_it.get('mcStr') or 'N/A'} · 24H {raw_it.get('volStr') or 'N/A'}"

        mfe_p = entry_p * (1.0 + max(0.0, mfe_pct / 100.0))
        post_hi_p = entry_p * (1.0 + max(0.0, post_hi_pct / 100.0))
        localized_items.append({
            "key": f"{sym_c}_{'M' if is_m else 'W'}_{len(localized_items)}",
            "symbol": sym_c,
            "baseCoin": base_c,
            "isMissed": is_m,
            "tfName": tf_name,
            "stepSec": step_sec,
            "decimals": dec,
            "highPiv": pre_hi,
            "lowPiv": pre_lo,
            "upComp": up_comp,
            "downComp": down_comp,
            "price": round(_fwd_w(entry_p), max(8, dec)),
            "rawPrice": entry_p,
            "stopPrice": round(_fwd_w(sl_p), max(8, dec)),
            "rawStopPrice": sl_p,
            "tp1": round(_fwd_w(tp1_p), max(8, dec)),
            "tp2": round(_fwd_w(tp2_p), max(8, dec)),
            "tp3": round(_fwd_w(tp3_p), max(8, dec)),
            "peakPrice": round(_fwd_w(peak_p), max(8, dec)),
            "rawPeakPrice": round(peak_p, max(8, dec)),
            "tp1Reached": bool(peak_p >= tp1_p * 0.995),
            "tp2Reached": bool(peak_p >= tp2_p * 0.995),
            "tp3Reached": bool(peak_p >= tp3_p * 0.995),
            "mfePrice": round(_fwd_w(mfe_p), max(8, dec)),
            "postHighPrice": round(_fwd_w(post_hi_p), max(8, dec)),
            "mfeStr": fmt_price(mfe_p),
            "postHighStr": fmt_price(post_hi_p),
            "priceStr": fmt_price(entry_p),
            "slStr": fmt_price(sl_p),
            "tp1Str": fmt_price(tp1_p),
            "tp2Str": fmt_price(tp2_p),
            "tp3Str": fmt_price(tp3_p),
            "peakStr": fmt_price(peak_p),
            "tp1Pct": round(((tp1_p - entry_p) / entry_p) * 100.0, 1),
            "tp2Pct": round(((tp2_p - entry_p) / entry_p) * 100.0, 1),
            "tp3Pct": round(((tp3_p - entry_p) / entry_p) * 100.0, 1),
            "peakPct": round(peak_pct, 1),
            "slPct": round(sl_pct, 1),
            "maxFavorablePct": round(mfe_pct, 1),
            "postHighPct": round(post_hi_pct, 1),
            "btc1hPct": round(to_float(raw_it.get("btc1hPct"), 0.0), 1),
            "rsi6": round(to_float(raw_it.get("rsi6"), 0.0), 1),
            "fundingPct": round(to_float(raw_it.get("fundingPct"), 0.0), 3),
            "oiRatio": round(to_float(raw_it.get("oiRatio"), 0.0), 1),
            "autopsyLabel": atype_lbl,
            "cause": cause_txt,
            "lesson": lesson_txt,
            "trackLabel": track_en if is_en else track_ko,
            "score": int(to_float(raw_it.get("score"), 90)),
            "volMult": round(to_float(raw_it.get("volMult"), 1.5), 1),
            "reasons": reasons_clean[:4],
            "profMeta": prof_meta,
            "iconB64": raw_it.get("iconB64") or "",
            "snapshotB64": raw_it.get("snapshotB64") or "",
            "entryBarIdx": entry_idx,
            "slBarIdx": sl_bar_idx,
            "mfeBarIdx": mfe_bar_idx,
            "postBarIdx": post_bar_idx,
            "peakBarIdx": peak_bar_idx,
            "candles": c_list,
            "cRaw": c_raw_vals,
            "wsTail": ws_tail,
            "vol": v_list,
            "ma5": m5_list,
            "ma9": m9_list,
            "ma20": m20_list,
            "tAll": t_strs,
        })

    segs_ui = []
    for sg in bundle.get("segments") or []:
        sub_txt = sg.get("sub_en") if is_en else (sg.get("sub_ko_jp") or sg.get("tts_ko") or sg.get("sub_en"))
        if is_en:
            sub_txt = _ascii_clean(sub_txt or sg.get("tts_en"), "Bullish Coin Scanner Review")
        segs_ui.append({"t0": float(sg["t0"]), "t1": float(sg["t1"]), "sub": str(sub_txt or "")})

    ui_copy = {
        "brandFull": BRAND_FULL,
        "handle": WATERMARK_HANDLE,
        "footerNfa": VIDEO_FOOTER_NFA_EN if is_en else VIDEO_FOOTER_NFA_KR,
        "defaultSub": (
            f"B.C.S {'TOP 4 PEAK Review' if mode == 'top3' else 'Monday Quant Review'}"
            if is_en
            else f"B.C.S {'실전 TOP 4 급등 복기' if mode == 'top3' else '월요 정량 리포트'}"
        ),
        "introTitle": (
            ("TOP 4 PEAK WINNERS · CONDITION REVEAL" if mode == "top3" else f"WEEKLY REVIEW ({bundle['date_str']}) · TOP 2 & 2 LESSONS")
            if is_en
            else ("실전 TOP 4 급등 달성 · 포착 조건 최초 공개" if mode == "top3" else f"주간 리포트 ({bundle['date_str']}) · TOP 2 & 아쉬운 손절 2선")
        ),
        "outroTitle": (
            "SUBSCRIBE & ENABLE ALERTS FOR NEXT BREAKOUT"
            if is_en
            else "구독 & 알림설정으로 다음 실시간 포착을 놓치지 마세요 🔔"
        ),
        "beforeLbl": "BEFORE DETECTION · ORIGINAL CHART" if is_en else "포착 당시 BEFORE · 차트 원형",
        "replayHdr": "LIVE CANDLE REPLAY" if is_en else "실전 캔들 리플레이",
        "revealHdr": "TP3 CONDITION REVEALED" if is_en else "TP3 포착 조건 최초 공개",
        "missedHdr": "REGRET SL · 24H POST-PATH" if is_en else "아쉬운 손절 · 사후 24H 추적",
        "lessonHdr": "24H POSTMORTEM LESSON" if is_en else "24시간 사후 부검 교훈",
        "tfSuffix": " CANDLES" if is_en else " 시간봉",
        "ptsSuffix": " PTS" if is_en else "점",
        "detLock": "DETECTION LOCK" if is_en else "포착 기준가 확정",
        "stratFired": "Strategy Signal Fired" if is_en else "스캐너 포착 발동",
        "stratInv": "Strategy Invalidation" if is_en else "전략 무효화 기준",
        "tp1Ref": "1st Reference Level" if is_en else "1차 목표 저항",
        "tp3Gate": "Condition Reveal Gate" if is_en else "포착 조건 해금선",
        "unlocksRep": "Unlocks in Replay" if is_en else "실전 리플레이에서 공개",
        "liveGain": "LIVE GAIN FROM DETECTION" if is_en else "감지 후 실시간 상승폭",
        "entryInvFix": "Entry & Invalidation Fixed" if is_en else "감지가 · 손절선 고정",
        "tp1Clear": "15m/1H Swing Cleared" if is_en else "1차 저항 돌파",
        "tp2Clear": "1H Volume Node Cleared" if is_en else "2차 핵심 매물대 돌파",
        "tp3Unlock": "Unlocking Secret Triggers!" if is_en else "3차 돌파 · 조건 해금!",
        "realPeak": "Realized Cycle High" if is_en else "최고 도달 고점",
        "tp3RevPeak": "TP3 REVEAL · PEAK GAIN" if is_en else "TP3 조건 공개 · 최고 상승",
        "noTp1RevPeak": "PEAK · CLOSED SHORT OF TP1" if is_en else "최고 달성 · TP1 미도달 종료",
        "volOiLbl": "Volume Spike & OI Share" if is_en else "거래량 배수 · OI 비중",
        "k2Fallback": "Orderflow Delta Confirmed" if is_en else "수급 델타·체결 강도 일치",
        "k3Fallback": "Low-Overheat Entry Structure" if is_en else "비과열 초응축 타점 일치",
        "rfcWinKicker": "🔓 TP3 REACHED · SCANNER CONDITIONS REVEALED" if is_en else "🔓 TP3 달성 · 스캐너 실제 포착 조건 최초 공개",
        "volWord": "Vol Spike " if is_en else "거래량 ",
        "volUnit": "x · OI Ratio " if is_en else "배 · OI 비중 ",
        "peakWord": "% · Peak +" if is_en else "% · 최고 +",
        "slRebHdr": "SL HIT → 24H REBOUND" if is_en else "손절 후 24H 사후 흐름",
        "regInvHdr": "REGRET INVALIDATION · SL" if is_en else "아쉬운 무효화 복기 · SL",
        "preSlWord": "Pre-SL +" if is_en else "손절 전 +",
        "mfeExp": "Max Gain Before Stop" if is_en else "손절 전 최고 반등폭",
        "post24Exp": "Post-Stop 24H High" if is_en else "손절 후 24시간 최고 반등",
        "lesRevTxt": "Revealing postmortem lesson..." if is_en else "사후 부검 교훈 정리 중...",
        "rfcMissKicker": "🔍 24H POSTMORTEM · REGRET LESSON" if is_en else "🔍 24시간 사후 부검 · 놓친 포인트 복기",
        "causePrefix": "Cause: " if is_en else "원인: ",
        "postArrow": "% → 24H Post +" if is_en else "% → 손절 후 24H 최고 +",
    }

    payload_json = json.dumps(
        {
            "mode": mode,
            "isEn": is_en,
            "dateStr": _ascii_clean(bundle["date_str"], ""),
            "totalSec": total_sec,
            "introSec": float(bundle.get("intro_sec", 0.0)),
            "fps": REPORT_IN_FPS,
            "stats": bundle.get("stats") or {},
            "items": localized_items,
            "segments": segs_ui,
            "ui": ui_copy,
        },
        ensure_ascii=False,
    )

    wave_bars = "".join(f'<span class="wbar" style="height:{6 + (i % 5) * 2}px"></span>' for i in range(14))
    font_stack = (
        "'Inter','Segoe UI',-apple-system,sans-serif"
        if is_en
        else "'Inter','Noto Sans CJK KR','Noto Sans CJK JP','Noto Sans KR',sans-serif"
    )

    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"/>
{lw_tags}
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{width:{VIDEO_W_16X9}px;height:{VIDEO_H_16X9}px;overflow:hidden;background:#050814;color:#e2e8f0;font-family:{font_stack};position:relative}}
#v2-shell{{width:{VIDEO_W_16X9}px;height:{VIDEO_H_16X9}px;display:flex;position:relative;z-index:10}}
.left-col{{width:{V2_LEFT_W}px;height:{VIDEO_H_16X9}px;display:flex;flex-direction:column;border-right:1.5px solid rgba(56,189,248,0.22);position:relative}}
.right-col{{width:{V2_RIGHT_W}px;height:{VIDEO_H_16X9}px;display:flex;flex-direction:column;padding:10px 14px;gap:7px;background:linear-gradient(180deg,#081124 0%,#050915 100%);overflow:hidden}}
.topbar{{height:{V2_TOP_H}px;padding:0 18px;display:flex;align-items:center;justify-content:space-between;background:#09142b;border-bottom:1px solid rgba(56,189,248,0.22);white-space:nowrap}}
.sym-main{{font-size:28px;font-weight:900;color:#fff;letter-spacing:0.4px;white-space:nowrap}}
.tf-pill{{font-size:15px;font-weight:800;color:#38bdf8;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.38);padding:4px 13px;border-radius:999px;white-space:nowrap}}
.tv-ohlc{{display:flex;gap:10px;font-size:15.5px;font-weight:800;color:#94a3b8;white-space:nowrap}}
.tv-val-up{{color:#26a69a}}.tv-val-dn{{color:#ef5350}}
.chart-stage{{position:relative;width:{V2_LEFT_W}px;height:{V2_STAGE_H}px;background:#050814;overflow:hidden}}
#chart-el{{position:absolute;inset:4px 4px 4px 4px}}
.ma-legend{{position:absolute;top:12px;left:16px;z-index:8;display:flex;gap:16px;background:rgba(6,12,28,0.90);border:1px solid #24304a;border-radius:8px;padding:6px 15px;font-size:15.5px;font-weight:800}}
#zone-overlay{{position:absolute;inset:4px;pointer-events:none;z-index:6}}
.tv-zone-green{{position:absolute;background:rgba(16,185,129,0.10);border-top:1px dashed rgba(16,185,129,0.45)}}
.tv-zone-amber{{position:absolute;background:rgba(250,204,21,0.09);border-top:1px dashed rgba(250,204,21,0.55)}}
.tv-zone-red{{position:absolute;background:rgba(239,68,68,0.14);border-bottom:1.5px dashed rgba(248,113,113,0.68)}}
#arrow-svg{{position:absolute;inset:4px;width:{V2_LEFT_W - 8}px;height:{V2_STAGE_H - 8}px;pointer-events:none;z-index:10;opacity:0}}
.tp-tag,.tv-tag{{position:absolute;padding:6px 12px;border-radius:8px;font-size:15.5px;font-weight:900;color:#04101f;box-shadow:0 4px 14px rgba(0,0,0,0.48);opacity:0;white-space:nowrap;z-index:11}}
.tv-measure-box{{position:absolute;background:rgba(16,185,129,0.95);color:#fff;font-size:17px;font-weight:900;padding:7px 15px;border-radius:9px;border:1.5px solid #34d399;opacity:0;z-index:12;white-space:nowrap}}

#before-layer{{position:absolute;inset:0;background:#050814;z-index:22;display:none;align-items:center;justify-content:center;overflow:hidden}}
.before-img{{width:100%;height:100%;object-fit:contain;transform-origin:center center}}
.before-pill{{position:absolute;top:16px;left:18px;background:rgba(6,14,32,0.92);border:1.5px solid #38bdf8;color:#67e8f9;padding:8px 18px;border-radius:999px;font-size:17px;font-weight:900;letter-spacing:0.4px;z-index:25}}

#reveal-float-card{{position:absolute;top:56px;left:14px;max-width:560px;background:rgba(6,14,32,0.88);backdrop-filter:blur(8px);border:1.8px solid #00ff9d;border-radius:14px;padding:11px 16px;z-index:28;display:none;box-shadow:0 10px 28px rgba(0,0,0,0.64)}}
#reveal-float-card.missed{{border-color:#ff4d6d;background:rgba(24,8,16,0.90)}}
.rfc-kicker{{font-size:13.5px;font-weight:900;letter-spacing:0.5px;margin-bottom:4px}}
.rfc-title{{font-size:21px;font-weight:950;color:#ffffff;margin-bottom:6px;line-height:1.18}}
.rfc-bullets{{list-style:none;display:flex;flex-direction:column;gap:4px;font-size:15.5px;font-weight:700;color:#e2e8f0;line-height:1.25}}

.footbar{{height:{V2_FOOT_H}px;padding:0 18px;display:flex;align-items:center;justify-content:space-between;background:#060c1d;border-top:1px solid rgba(148,163,184,0.14);font-size:14.5px;font-weight:700;color:#94a3b8;white-space:nowrap}}

.kpi-card{{background:linear-gradient(135deg,#0d1b38,#091229);border:1.5px solid rgba(0,229,255,0.48);border-radius:13px;padding:9px 14px;flex-shrink:0}}
.kpi-card.missed{{background:linear-gradient(135deg,#2a0d18,#150812);border-color:rgba(255,77,109,0.58)}}
.kpi-title{{font-size:16px;font-weight:900;color:#67e8f9;letter-spacing:0.4px;line-height:1.2}}
.kpi-val{{font-size:50px;font-weight:950;color:#00ff9d;line-height:1.05;margin-top:2px}}
.kpi-sub{{font-size:16px;font-weight:800;color:#cbd5e1;margin-top:3px;line-height:1.25}}
.profile-card{{background:rgba(15,23,42,0.90);border:1px solid rgba(148,163,184,0.26);border-radius:12px;padding:8px 12px;display:flex;gap:11px;align-items:center;flex-shrink:0}}
.prof-meta{{font-size:15.5px;font-weight:900;color:#93c5fd;line-height:1.22}}
.prof-sum{{font-size:15px;color:#e2e8f0;line-height:1.28;margin-top:2px}}

.tp-list{{display:flex;flex-direction:column;gap:5px;flex:1;justify-content:center;min-height:0}}
.tp-row{{background:rgba(15,23,42,0.78);border:1.2px solid rgba(148,163,184,0.20);border-radius:10px;padding:7px 11px;transition:all 0.15s}}
.tp-row.waiting{{opacity:0.46}}
.tp-row.arrived{{opacity:1.0;border-color:rgba(56,189,248,0.52)}}
.tp-row.active{{opacity:1.0;border-color:#00ff9d;background:rgba(16,185,129,0.18);box-shadow:0 0 16px rgba(0,255,157,0.26)}}
.tp-row.missed-active{{opacity:1.0;border-color:#ff4d6d;background:rgba(255,77,109,0.18);box-shadow:0 0 14px rgba(255,77,109,0.24)}}
.tp-row-top{{display:flex;justify-content:space-between;align-items:center;font-size:20px;font-weight:950}}
.tp-badge{{padding:3px 9px;border-radius:6px;font-size:15px;color:#04101f;font-weight:900}}
.tp-px{{color:#f8fafc;font-size:20px;font-weight:900}}
.tp-pct{{font-size:21.5px;font-weight:950}}
.tp-exp{{font-size:16px;color:#cbd5e1;margin-top:3px;line-height:1.26;word-break:keep-all}}

.bot-bull-panel{{display:flex;flex-direction:column;align-items:center;justify-content:center;background:rgba(9,18,38,0.94);border:1.5px solid rgba(0,229,255,0.38);border-radius:14px;padding:6px 10px 8px 10px;flex-shrink:0;margin-top:auto}}
.bot-bull-meta{{display:flex;align-items:center;justify-content:space-between;width:100%;padding:0 10px;margin-top:-2px}}
.wave-row{{display:flex;align-items:center;gap:4px;height:20px}}
.wbar{{width:4px;background:#00ff9d;border-radius:2px}}

#fullscreen-scene{{position:absolute;left:0;right:0;top:{V2_SUB_DOCK_H}px;bottom:{V2_FOOT_H}px;z-index:55;background:radial-gradient(circle at 14% 20%, rgba(0,230,118,0.16), transparent 44%),radial-gradient(circle at 86% 24%, rgba(56,189,248,0.16), transparent 46%),#050814;display:none;flex-direction:column;padding:18px 48px 20px 48px;gap:18px}}
.fs-hdr{{height:60px;display:flex;align-items:center;justify-content:space-between;border-bottom:1.5px solid rgba(56,189,248,0.24);padding-bottom:10px}}
.fs-grid{{flex:1;display:grid;grid-template-columns:1.35fr 0.65fr;gap:30px;align-items:center}}
.fs-card{{background:rgba(15,23,42,0.92);border:1.8px solid #334155;border-radius:20px;padding:20px 24px}}

/* 포착영상 V2 동일: 상단 종목명 헤더(.topbar) 바로 아래 · 차트(.chart-stage) 위 전용 자막 바(.sub-dock) */
.sub-dock{{height:{V2_SUB_DOCK_H}px;padding:4px 18px;background:#050a18;border-bottom:1px solid rgba(56,189,248,0.24);display:flex;align-items:center;justify-content:center;position:relative;z-index:75;flex-shrink:0}}
.cinema-sub-wrap{{width:100%;pointer-events:none;display:flex;justify-content:center;align-items:center}}
.cinema-sub-wrap.fs-center{{position:fixed;left:0;right:0;top:0px;height:{V2_SUB_DOCK_H}px;width:{V2_LEFT_W + V2_RIGHT_W}px;padding:4px 48px;background:#050a18;border-bottom:1px solid rgba(56,189,248,0.24);z-index:75}}
.cinema-sub-box{{background:rgba(4,8,20,0.92);border:1.5px solid rgba(56,189,248,0.58);border-radius:13px;padding:8px 26px;font-size:28px;font-weight:900;color:#ffffff;text-align:center;line-height:1.22;letter-spacing:0.2px;text-shadow:0 2px 8px rgba(0,0,0,0.95);max-width:1380px;box-shadow:0 6px 20px rgba(0,0,0,0.62);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
</style></head><body>
<div id="v2-shell">
  <div class="left-col">
    <div class="topbar">
      <div style="display:flex;align-items:center;gap:12px">
        <span class="sym-main" id="sym-main">$ALTUSDT.P</span>
        <span class="tf-pill" id="tf-pill">15m</span>
        <div class="tv-ohlc"><span>O <span id="oh-o">-</span></span><span>H <span id="oh-h">-</span></span><span>L <span id="oh-l">-</span></span><span>C <span id="oh-c">-</span></span></div>
      </div>
      <div style="display:flex;align-items:center;gap:14px">
        <span id="bar-time-lbl" style="font-size:15px;font-weight:800;color:#93c5fd">-</span>
        <div id="hdr-leg-txt" style="font-size:14.5px;font-weight:800;color:#67e8f9">WEEKLY REPLAY</div>
        <span style="font-size:14.5px;font-weight:800;color:#94a3b8" id="clock-lbl">00:00 / 03:30</span>
      </div>
    </div>
    <div class="sub-dock" id="sub-dock">
      <div class="cinema-sub-wrap" id="cinema-sub-wrap"><div class="cinema-sub-box" id="sub-box">{html.escape(ui_copy['defaultSub'])}</div></div>
    </div>
    <div class="chart-stage">
      <div id="chart-el"></div>
      <div class="ma-legend"><span style="color:#00e5ff">● MA(5) <span id="lg-m5">-</span></span><span style="color:#ffd166">● MA(9) <span id="lg-m9">-</span></span><span style="color:#2962ff">● MA(20) <span id="lg-m20">-</span></span></div>
      <div id="zone-overlay"></div>
      {build_vertical_rocket_arrow_svg_html(V2_LEFT_W - 8, V2_STAGE_H - 8)}
      <div class="tv-tag" id="tag1" style="background:#4cc9f0">TP1</div>
      <div class="tv-tag" id="tag2" style="background:#38bdf8">TP2</div>
      <div class="tv-tag" id="tag3" style="background:#00e5ff">TP3</div>
      <div class="tv-tag" id="tag4" style="background:#00ff9d">PEAK</div>
      <div class="tv-measure-box" id="measure-box">PEAK</div>
      <div id="before-layer"><div class="before-pill" id="before-pill">BEFORE</div><img id="before-img" class="before-img" alt="before"/></div>
      <div id="reveal-float-card">
        <div class="rfc-kicker" id="rfc-kicker"></div>
        <div class="rfc-title" id="rfc-title"></div>
        <ul class="rfc-bullets" id="rfc-bullets"></ul>
      </div>
    </div>
    <div class="footbar">
      <span>{html.escape(BRAND_FULL)} · {html.escape(WATERMARK_HANDLE)}</span>
      <span>{html.escape(ui_copy['footerNfa'])}</span>
    </div>
  </div>
  <div class="right-col">
    <div class="kpi-card" id="kpi-card">
      <div class="kpi-title" id="kpi-title">REPLAY</div>
      <div class="kpi-val" id="kpi-val">+0.0%</div>
      <div class="kpi-sub" id="kpi-sub">-</div>
    </div>
    <div class="profile-card">
      <div id="prof-icon-slot"></div>
      <div style="min-width:0;flex:1">
        <div class="prof-meta" id="prof-meta">-</div>
        <div class="prof-sum" id="prof-sum">-</div>
      </div>
    </div>
    <div class="tp-list" id="tp-list">
      <div class="tp-row" id="rrow-1"><div class="tp-row-top"><span class="tp-badge" id="rbg-1">-</span><span class="tp-px" id="rpx-1">-</span><span class="tp-pct" id="rpct-1">-</span></div><div class="tp-exp" id="rexp-1">-</div></div>
      <div class="tp-row" id="rrow-2"><div class="tp-row-top"><span class="tp-badge" id="rbg-2">-</span><span class="tp-px" id="rpx-2">-</span><span class="tp-pct" id="rpct-2">-</span></div><div class="tp-exp" id="rexp-2">-</div></div>
      <div class="tp-row" id="rrow-3"><div class="tp-row-top"><span class="tp-badge" id="rbg-3">-</span><span class="tp-px" id="rpx-3">-</span><span class="tp-pct" id="rpct-3">-</span></div><div class="tp-exp" id="rexp-3">-</div></div>
      <div class="tp-row" id="rrow-4"><div class="tp-row-top"><span class="tp-badge" id="rbg-4">-</span><span class="tp-px" id="rpx-4">-</span><span class="tp-pct" id="rpct-4">-</span></div><div class="tp-exp" id="rexp-4">-</div></div>
      <div class="tp-row" id="rrow-5"><div class="tp-row-top"><span class="tp-badge" id="rbg-5">-</span><span class="tp-px" id="rpx-5">-</span><span class="tp-pct" id="rpct-5">-</span></div><div class="tp-exp" id="rexp-5">-</div></div>
    </div>
    <div class="bot-bull-panel">
      <canvas id="bot-bull-cv" width="544" height="456" style="width:272px;height:228px;display:block"></canvas>
      <div class="bot-bull-meta">
        <span id="bot-mode-tag" style="font-size:15px;font-weight:900;color:#00e5ff;border:1px solid #00e5ff;padding:4px 14px;border-radius:999px">REPLAY</span>
        <div class="wave-row">{wave_bars}</div>
      </div>
    </div>
  </div>
</div>
<div id="fullscreen-scene"></div>
<script>
{bull_js}
const CFG = {payload_json};

function esc(s) {{
  return String(s || '').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
}}
function fmtPx(p, dec) {{
  if(!isFinite(p) || p <= 0) return '0.0000';
  return p >= 1000 ? p.toLocaleString('en-US',{{minimumFractionDigits:2,maximumFractionDigits:2}}) : p.toFixed(dec || 4);
}}
function fmtClock(sec){{
  const s = Math.max(0, Math.floor(sec));
  return String(Math.floor(s/60)).padStart(2,'0') + ':' + String(s%60).padStart(2,'0');
}}
function coinIconTag(it, sz) {{
  if (it.iconB64) {{
    const srcUri = String(it.iconB64).startsWith('data:') ? it.iconB64 : ('data:image/png;base64,' + it.iconB64);
    return `<img src="${{esc(srcUri)}}" style="width:${{sz}}px;height:${{sz}}px;border-radius:50%;border:2px solid #00e5ff;object-fit:cover;flex-shrink:0"/>`;
  }}
  return `<div style="width:${{sz}}px;height:${{sz}}px;border-radius:50%;background:linear-gradient(135deg,#00e5ff,#00ff9d);color:#04101f;font-weight:900;font-size:${{Math.round(sz*0.36)}}px;display:flex;align-items:center;justify-content:center;border:2px solid #00e5ff;flex-shrink:0">${{esc((it.baseCoin||'ALT').slice(0,4))}}</div>`;
}}

let chart = null, cSeries = null, yBoundSeries = null, ma5S = null, ma9S = null, ma20S = null, vSeries = null;
let curDecimals = 4;
let activeCoinObj = null;
function invScaleRep(y){{
  if(!activeCoinObj) return y;
  const hi = activeCoinObj.highPiv || y, lo = activeCoinObj.lowPiv || 0;
  const uc = Math.max(activeCoinObj.upComp || 1.0, 1e-6), dc = Math.max(activeCoinObj.downComp || 1.0, 1e-6);
  return y > hi ? (hi + (y - hi) / uc) : (y < lo ? (lo - (lo - y) / dc) : y);
}}
function fmtRealRep(val){{
  return fmtPx(invScaleRep(val), curDecimals);
}}
if(typeof LightweightCharts !== 'undefined'){{
  chart = LightweightCharts.createChart(document.getElementById('chart-el'), {{
    width: {V2_LEFT_W - 8}, height: {V2_STAGE_H - 8},
    layout: {{ background: {{ color: '#050814' }}, textColor: '#cbd5e1', fontSize: 15 }},
    grid: {{ vertLines: {{ color: 'rgba(56,189,248,0.08)' }}, horzLines: {{ color: 'rgba(56,189,248,0.08)' }} }},
    watermark: {{ visible: true, fontSize: 54, horzAlign: 'center', vertAlign: 'center', color: 'rgba(148,163,184,0.10)', text: '{WATERMARK_HANDLE}', fontStyle: 'bold' }},
    rightPriceScale: {{ borderColor: 'rgba(148,163,184,0.28)', autoScale: true, scaleMargins: {{ top: 0.08, bottom: 0.16 }}, entireTextOnly: true, ticksVisible: true, minimumWidth: 96 }},
    timeScale: {{ borderColor: 'rgba(148,163,184,0.34)', timeVisible: true, secondsVisible: false, rightOffset: 2, barSpacing: 4, minBarSpacing: 1 }},
    localization: {{ locale: 'en-US', priceFormatter: p => fmtRealRep(p) }}
  }});
  const pf0 = {{type:'custom',minMove:0.0001,formatter: p => fmtRealRep(p)}};
  cSeries = chart.addCandlestickSeries({{ upColor:'#10b981', downColor:'#ef4444', borderUpColor:'#10b981', borderDownColor:'#ef4444', wickUpColor:'#10b981', wickDownColor:'#ef4444', priceLineVisible:false, lastValueVisible:false, priceFormat:pf0 }});
  yBoundSeries = chart.addLineSeries({{ color:'rgba(0,0,0,0)', lineWidth:1, priceLineVisible:false, lastValueVisible:false, crosshairMarkerVisible:false, priceFormat:pf0 }});
  ma5S = chart.addLineSeries({{ color:'#00e5ff', lineWidth:1.8, priceLineVisible:false, lastValueVisible:false, priceFormat:pf0 }});
  ma9S = chart.addLineSeries({{ color:'#ffd166', lineWidth:1.8, priceLineVisible:false, lastValueVisible:false, priceFormat:pf0 }});
  ma20S = chart.addLineSeries({{ color:'#2962ff', lineWidth:2.2, priceLineVisible:false, lastValueVisible:false, priceFormat:pf0 }});
  vSeries = chart.addHistogramSeries({{ priceFormat:{{type:'volume'}}, priceScaleId:'vol_s', priceLineVisible:false, lastValueVisible:false }});
  chart.priceScale('vol_s').applyOptions({{ scaleMargins:{{top:0.87,bottom:0.0}} }});
}}

const priceLineMap = {{}};
function clearPriceLines(){{
  if(!cSeries) return;
  Object.keys(priceLineMap).forEach(k => {{
    try {{ cSeries.removePriceLine(priceLineMap[k]); }} catch(e){{}}
    delete priceLineMap[k];
  }});
}}
function syncPriceLine(key, shouldShow, opts){{
  if(!cSeries) return;
  const ex = priceLineMap[key];
  if(shouldShow && !ex){{
    priceLineMap[key] = cSeries.createPriceLine(opts);
  }} else if(!shouldShow && ex){{
    try {{ cSeries.removePriceLine(ex); }} catch(e){{}}
    delete priceLineMap[key];
  }}
}}

let loadedCoinKey = '', lastBoundKey = '', lastFsScene = '';
let lastReplayDataKey = '', lastReplayMarkerKey = '', lastReplayZoneKey = '';
function loadCoinIfNeeded(it){{
  if(!it || loadedCoinKey === it.key) return;
  loadedCoinKey = it.key;
  activeCoinObj = it;
  lastBoundKey = '';
  lastReplayDataKey = '';
  lastReplayMarkerKey = '';
  lastReplayZoneKey = '';
  clearPriceLines();
  curDecimals = it.decimals || 4;
  if(cSeries){{
    const pfNew = {{type:'custom',minMove:Math.pow(10,-curDecimals),formatter: p => fmtRealRep(p)}};
    cSeries.applyOptions({{priceFormat:pfNew}});
    yBoundSeries.applyOptions({{priceFormat:pfNew}});
    ma5S.applyOptions({{priceFormat:pfNew}});
    ma9S.applyOptions({{priceFormat:pfNew}});
    ma20S.applyOptions({{priceFormat:pfNew}});
    if(it.candles.length > 0 && it.wsTail.length > 0){{
      cSeries.setData(it.candles.concat(it.wsTail));
      let lo = it.stopPrice || it.price * 0.9, hi = it.price * 1.1;
      it.candles.forEach(b => {{ lo = Math.min(lo, b.low); hi = Math.max(hi, b.high); }});
      const pad = Math.max((hi - lo) * 0.12, it.price * 0.02);
      yBoundSeries.setData([{{time:it.candles[0].time,value:lo - pad}},{{time:it.wsTail[it.wsTail.length-1].time,value:hi + pad}}]);
      chart.timeScale().fitContent();
    }}
  }}
  document.getElementById('sym-main').textContent = '$' + it.baseCoin + 'USDT.P';
  document.getElementById('tf-pill').textContent = it.tfName + CFG.ui.tfSuffix;
  document.getElementById('prof-icon-slot').innerHTML = coinIconTag(it, 44);
  document.getElementById('prof-meta').textContent = it.profMeta || it.trackLabel;
  document.getElementById('prof-sum').textContent = it.isMissed ? it.autopsyLabel : (it.trackLabel + ' · ' + it.score + CFG.ui.ptsSuffix);
}}

function syncYBounds(it, showCount, includeTpLevel){{
  if(!yBoundSeries || it.candles.length === 0 || it.wsTail.length === 0) return;
  let lo = Infinity, hi = -Infinity;
  const lim = Math.max(1, Math.min(it.candles.length, showCount));
  for(let i=0; i<lim; i++){{
    lo = Math.min(lo, it.candles[i].low);
    hi = Math.max(hi, it.candles[i].high);
  }}
  if(it.stopPrice > 0) lo = Math.min(lo, it.stopPrice);
  if(it.price > 0) {{ lo = Math.min(lo, it.price); hi = Math.max(hi, it.price); }}
  if(includeTpLevel >= 1 && (it.tp1Reached !== false)) hi = Math.max(hi, it.tp1 || 0);
  if(includeTpLevel >= 2 && (it.tp2Reached !== false)) hi = Math.max(hi, it.tp2 || 0);
  if(includeTpLevel >= 3 && (it.tp3Reached !== false)) hi = Math.max(hi, it.tp3 || 0);
  if(includeTpLevel >= 4) hi = Math.max(hi, it.peakPrice || 0);
  if(it.isMissed && showCount > it.slBarIdx && it.postHighPrice > 0) hi = Math.max(hi, it.postHighPrice);
  const span = Math.max(hi - lo, Math.abs(it.price) * 0.04, 1e-10);
  const key = (lo - span*0.14).toPrecision(8) + '|' + (hi + span*0.14).toPrecision(8);
  if(key !== lastBoundKey){{
    lastBoundKey = key;
    yBoundSeries.setData([{{time:it.candles[0].time,value:lo - span*0.14}},{{time:it.wsTail[it.wsTail.length-1].time,value:hi + span*0.14}}]);
  }}
}}

function updateZones(it, topPrice){{
  const zOv = document.getElementById('zone-overlay');
  const zKey = it.key + '|' + Number(topPrice || 0).toFixed(6) + '|' + lastBoundKey;
  if(zKey === lastReplayZoneKey) return;
  lastReplayZoneKey = zKey;
  zOv.innerHTML = '';
  if(!cSeries || it.candles.length === 0) return;
  const y0 = cSeries.priceToCoordinate(it.price);
  const ySl = cSeries.priceToCoordinate(it.stopPrice);
  if(y0 !== null && ySl !== null && isFinite(y0) && isFinite(ySl) && ySl > y0 + 3){{
    const r = document.createElement('div'); r.className = 'tv-zone-red';
    r.style.left = '16px'; r.style.right = '106px'; r.style.top = y0.toFixed(1)+'px'; r.style.height = (ySl - y0).toFixed(1)+'px';
    zOv.appendChild(r);
  }}
  if(topPrice > it.price){{
    const yTop = cSeries.priceToCoordinate(topPrice);
    if(y0 !== null && yTop !== null && isFinite(y0) && isFinite(yTop) && y0 > yTop + 3){{
      const g = document.createElement('div'); g.className = it.isMissed ? 'tv-zone-amber' : 'tv-zone-green';
      g.style.left = '16px'; g.style.right = '106px'; g.style.top = yTop.toFixed(1)+'px'; g.style.height = (y0 - yTop).toFixed(1)+'px';
      zOv.appendChild(g);
    }}
  }}
}}

{build_vertical_rocket_arrow_update_js()}
function drawWinnerArrows(it, prog, showArrows, tSec){{
  const svg = document.getElementById('arrow-svg');
  const mb = document.getElementById('measure-box');
  const flameG = document.getElementById('rocket-flame');
  const linksG = document.getElementById('tp-links');
  const msG = document.getElementById('v-milestones');
  if(!cSeries || !showArrows || it.candles.length === 0){{
    svg.style.opacity = '0';
    flameG.setAttribute('opacity', '0');
    linksG.innerHTML = '';
    msG.innerHTML = '';
    mb.style.opacity = '0';
    for(let i=1;i<=4;i++) document.getElementById('tag'+i).style.opacity='0';
    return;
  }}

  const psW = (chart.priceScale('right') && chart.priceScale('right').width) ? chart.priceScale('right').width() : 82;
  const plotRight = Math.max(740, {V2_LEFT_W - 8} - (psW || 82) - 4);
  const entBar = it.candles[Math.min(it.candles.length-1, Math.max(0, it.entryBarIdx))];
  let x0 = chart.timeScale().timeToCoordinate(entBar.time);
  if(x0 === null || !isFinite(x0)) x0 = plotRight * 0.56;
  const y0Raw = cSeries.priceToCoordinate(it.price);
  const yBase = Math.max(140, Math.min({V2_STAGE_H - 86}, (y0Raw !== null && isFinite(y0Raw)) ? y0Raw : 640));
  const lastCandleX = chart.timeScale().timeToCoordinate(it.candles[it.candles.length-1].time);
  const arrowStartX = Math.max(x0, isFinite(lastCandleX) ? lastCandleX : x0);
  const xAxis = Math.min(plotRight - 178, Math.max(arrowStartX + 54, plotRight * 0.80));

  const lvls = [
    {{ id: 'tag1', col: '#4cc9f0', price: it.tp1, th: 0.22, span: 0.14, reached: (it.tp1Reached !== false), label: 'TP1 +' + it.tp1Pct.toFixed(1) + '%' }},
    {{ id: 'tag2', col: '#38bdf8', price: it.tp2, th: 0.48, span: 0.14, reached: (it.tp2Reached !== false), label: 'TP2 +' + it.tp2Pct.toFixed(1) + '%' }},
    {{ id: 'tag3', col: '#00e5ff', price: it.tp3, th: 0.74, span: 0.14, reached: (it.tp3Reached !== false), label: 'TP3 +' + it.tp3Pct.toFixed(1) + '%' }},
    {{ id: 'tag4', col: '#00ff9d', price: it.peakPrice, th: 0.88, span: 0.11, reached: true, label: 'PEAK +' + it.peakPct.toFixed(1) + '%' }},
  ];

  const activeStops = [];
  for(let i=0; i<lvls.length; i++){{
    const lv = lvls[i];
    const tEl = document.getElementById(lv.id);
    if(!lv.reached){{
      if(tEl) tEl.style.opacity = '0';
      continue;
    }}
    if(tEl) tEl.textContent = lv.label;
    const ytRaw = cSeries.priceToCoordinate(lv.price);
    const prevLim = (activeStops.length === 0) ? (yBase - 14) : (activeStops[activeStops.length - 1].yt - 14);
    let ytVal = (ytRaw !== null && isFinite(ytRaw)) ? ytRaw : (yBase - (i + 1) * 88);
    ytVal = Math.max(42, Math.min(prevLim, ytVal));
    activeStops.push({{ el: tEl, yt: ytVal, col: lv.col, th: lv.th, span: lv.span, drawStart: lv.th - lv.span }});
  }}

  if(activeStops.length === 0 || prog < activeStops[0].drawStart){{
    svg.style.opacity = '0';
    flameG.setAttribute('opacity', '0');
    linksG.innerHTML = '';
    msG.innerHTML = '';
    mb.style.opacity = '0';
    for(let i=1;i<=4;i++) document.getElementById('tag'+i).style.opacity='0';
    return;
  }}

  let yTip = yBase;
  let isExtending = false;
  let segProg = 0.0;
  for(let i=0; i<activeStops.length; i++){{
    const st = activeStops[i];
    const yStart = (i === 0) ? yBase : activeStops[i - 1].yt;
    const yEnd = st.yt;
    st.arrived = (prog >= st.th);
    if(prog >= st.th){{
      yTip = yEnd;
    }} else if(prog >= st.drawStart){{
      const raw = Math.max(0.0, Math.min(1.0, (prog - st.drawStart) / Math.max(0.04, st.span)));
      const ease = raw < 0.5 ? 4 * raw * raw * raw : 1 - Math.pow(-2 * raw + 2, 3) / 2;
      yTip = yStart + (yEnd - yStart) * ease;
      isExtending = true;
      segProg = raw;
      for(let j=i+1; j<activeStops.length; j++) activeStops[j].arrived = false;
      break;
    }} else {{
      for(let j=i; j<activeStops.length; j++) activeStops[j].arrived = false;
      break;
    }}
  }}

  renderVerticalRocketVisual({{
    t: (tSec !== undefined && isFinite(tSec)) ? tSec : (prog * 30.0),
    yBase: yBase,
    xAxis: xAxis,
    plotRight: plotRight,
    stageH: {V2_STAGE_H},
    yTip: yTip,
    isExtending: isExtending,
    segProg: segProg,
    tags: activeStops,
    mbEl: mb,
    mbShow: (prog >= 0.88),
    mbText: 'PEAK +' + it.peakPct.toFixed(1) + '% (' + (it.peakStr || fmtRealRep(it.peakPrice)) + ')',
    mbTargetY: activeStops[activeStops.length - 1].yt,
    mbMinLeft: (prog >= 0.74) ? 592 : 180,
  }});
}}

function setRow(idx, bg, bgCol, pxTxt, pctTxt, pctCol, expTxt, clsState){{
  const row = document.getElementById('rrow-' + idx);
  row.className = 'tp-row ' + (clsState || '');
  const bEl = document.getElementById('rbg-' + idx);
  bEl.textContent = bg; bEl.style.background = bgCol;
  document.getElementById('rpx-' + idx).textContent = pxTxt;
  const pEl = document.getElementById('rpct-' + idx);
  pEl.textContent = pctTxt; pEl.style.color = pctCol;
  document.getElementById('rexp-' + idx).textContent = expTxt;
}}

function renderWinnerRightAndOverlay(it, prog, phase){{
  const kCard = document.getElementById('kpi-card');
  kCard.className = 'kpi-card';
  const kT = document.getElementById('kpi-title'), kV = document.getElementById('kpi-val'), kS = document.getElementById('kpi-sub');
  const bullTag = document.getElementById('bot-mode-tag');
  const rfc = document.getElementById('reveal-float-card');

  if(phase === 'before'){{
    kT.textContent = CFG.ui.detLock;
    kV.textContent = it.priceStr; kV.style.color = '#38bdf8';
    kS.textContent = 'SL ' + it.slStr + ' (' + it.slPct.toFixed(1) + '%)';
    setRow(1,'DETECT','#38bdf8',it.priceStr,'0.0%','#38bdf8', CFG.ui.stratFired,'arrived');
    setRow(2,'SL','#ef4444',it.slStr,it.slPct.toFixed(1)+'%','#f87171', CFG.ui.stratInv,'arrived');
    setRow(3,'TP1','#4cc9f0',it.tp1Str,'+'+it.tp1Pct.toFixed(1)+'%','#4cc9f0', CFG.ui.tp1Ref,'waiting');
    setRow(4,'TP3','#00e5ff',it.tp3Str,'+'+it.tp3Pct.toFixed(1)+'%','#00e5ff', CFG.ui.tp3Gate,'waiting');
    setRow(5,'PEAK','#00ff9d','🔒 ••••','🔒', '#00ff9d', CFG.ui.unlocksRep,'waiting');
    bullTag.textContent = 'BEFORE'; bullTag.style.color='#38bdf8'; bullTag.style.borderColor='#38bdf8';
    rfc.style.display = 'none';
    return 'spotted';
  }}

  if(phase === 'replay'){{
    const curPct = Math.min(it.peakPct, Math.max(0.0, it.peakPct * prog));
    kT.textContent = CFG.ui.liveGain;
    kV.textContent = '+' + curPct.toFixed(1) + '%'; kV.style.color = '#00ff9d';
    kS.textContent = it.priceStr + ' → ' + (prog >= 0.88 ? (it.peakStr || fmtRealRep(it.peakPrice)) : it.tp3Str);
    const h1 = prog >= 0.22, h2 = prog >= 0.48, h3 = prog >= 0.74, hp = prog >= 0.88;
    const r1 = (it.tp1Reached !== false), r2 = (it.tp2Reached !== false), r3 = (it.tp3Reached !== false);
    setRow(1,'DETECT','#38bdf8',it.priceStr,'SL '+it.slPct.toFixed(1)+'%','#f87171', CFG.ui.entryInvFix,'arrived');
    setRow(2,'TP1','#4cc9f0',it.tp1Str,'+'+it.tp1Pct.toFixed(1)+'%','#4cc9f0', CFG.ui.tp1Clear, (h1 && r1)?((h2 && r2)?'arrived':'active'):'waiting');
    setRow(3,'TP2','#38bdf8',it.tp2Str,'+'+it.tp2Pct.toFixed(1)+'%','#38bdf8', CFG.ui.tp2Clear, (h2 && r2)?((h3 && r3)?'arrived':'active'):'waiting');
    setRow(4,'TP3','#00e5ff',it.tp3Str,'+'+it.tp3Pct.toFixed(1)+'%','#00e5ff', CFG.ui.tp3Unlock, (h3 && r3)?(hp?'arrived':'active'):'waiting');
    setRow(5,'PEAK','#00ff9d', hp?(it.peakStr || fmtRealRep(it.peakPrice)):'🔒 ••••', hp?('+'+it.peakPct.toFixed(1)+'%'):'🔒', '#00ff9d', CFG.ui.realPeak, hp?'active':'waiting');
    bullTag.textContent = (h3 && r3) ? 'TP3 HIT! 🔓' : ((h2 && r2) ? 'TP2 HIT! 🔥' : ((h1 && r1) ? 'TP1 HIT! ✅' : (hp ? 'PEAK +' + it.peakPct.toFixed(1) + '%' : 'RUNNING 🚀'))); bullTag.style.color='#00ff9d'; bullTag.style.borderColor='#00ff9d';
    rfc.style.display = 'none';
    return (h3 && r3) ? 'dollar' : 'bullish';
  }}

  // reveal phase
  const revNoTp1 = (it.tp1Reached === false);
  kT.textContent = revNoTp1 ? CFG.ui.noTp1RevPeak : CFG.ui.tp3RevPeak;
  kV.textContent = '+' + it.peakPct.toFixed(1) + '%'; kV.style.color = '#00ff9d';
  kS.textContent = it.trackLabel + ' · ' + it.score + CFG.ui.ptsSuffix;
  setRow(1,'TRACK','#00ff9d',it.score+CFG.ui.ptsSuffix,'+'+it.peakPct.toFixed(1)+'%','#00ff9d', it.trackLabel,'active');
  setRow(2,'VOL · OI','#38bdf8','x'+it.volMult.toFixed(1), it.oiRatio.toFixed(1)+'%','#67e8f9', CFG.ui.volOiLbl,'arrived');
  setRow(3,'KEY #1','#00e5ff','','✓','#00ff9d', it.reasons[0] || it.trackLabel,'arrived');
  setRow(4,'KEY #2','#4cc9f0','','✓','#00ff9d', it.reasons[1] || CFG.ui.k2Fallback,'arrived');
  setRow(5,'KEY #3','#ffd166','','★','#ffd166', it.reasons[2] || CFG.ui.k3Fallback,'arrived');
  bullTag.textContent = revNoTp1 ? 'SHORT OF TP1' : 'UNLOCKED 🔓'; bullTag.style.color='#ffd166'; bullTag.style.borderColor='#ffd166';

  rfc.className = '';
  rfc.style.display = 'block';
  document.getElementById('rfc-kicker').textContent = CFG.ui.rfcWinKicker;
  document.getElementById('rfc-kicker').style.color = '#00ff9d';
  document.getElementById('rfc-title').textContent = '$' + it.baseCoin + ' · ' + it.trackLabel + ' (' + it.score + CFG.ui.ptsSuffix + ')';
  const statLine = CFG.ui.volWord + it.volMult.toFixed(1) + CFG.ui.volUnit + it.oiRatio.toFixed(1) + CFG.ui.peakWord + it.peakPct.toFixed(1) + '%';
  document.getElementById('rfc-bullets').innerHTML = [statLine].concat(it.reasons).slice(0,4).map(r => '<li>✓ ' + esc(r) + '</li>').join('');
  return 'star';
}}

function renderMissedRightAndOverlay(it, prog, isLesson){{
  const kCard = document.getElementById('kpi-card');
  kCard.className = 'kpi-card missed';
  const kT = document.getElementById('kpi-title'), kV = document.getElementById('kpi-val'), kS = document.getElementById('kpi-sub');
  const bullTag = document.getElementById('bot-mode-tag');
  const rfc = document.getElementById('reveal-float-card');

  const hitSl = isLesson || prog >= 0.42;
  const hitPost = isLesson || prog >= 0.72;
  kT.textContent = (hitPost && it.postHighPct > 0) ? CFG.ui.slRebHdr : CFG.ui.regInvHdr;
  kV.textContent = (isLesson && it.postHighPct > 0) ? ('+' + it.postHighPct.toFixed(1) + '% POST') : (it.slPct.toFixed(1) + '%');
  kV.style.color = (isLesson && it.postHighPct > 0) ? '#ffd166' : '#ff4d6d';
  kS.textContent = CFG.ui.preSlWord + it.maxFavorablePct.toFixed(1) + '% · SL ' + it.slPct.toFixed(1) + '%';

  setRow(1,'MFE','#ffd166', it.mfeStr || fmtPx(it.mfePrice,it.decimals), '+'+it.maxFavorablePct.toFixed(1)+'%', '#ffd166', CFG.ui.mfeExp, (prog>=0.15||isLesson)?'arrived':'waiting');
  setRow(2,'SL HIT','#ff4d6d', it.slStr, it.slPct.toFixed(1)+'%', '#ff4d6d', it.autopsyLabel, hitSl?(hitPost?'arrived':'missed-active'):'waiting');
  setRow(3,'24H POST','#00ff9d', it.postHighStr || fmtPx(it.postHighPrice,it.decimals), '+'+it.postHighPct.toFixed(1)+'%', '#00ff9d', CFG.ui.post24Exp, hitPost?(isLesson?'arrived':'active'):'waiting');
  setRow(4,'CONTEXT','#38bdf8', 'BTC '+it.btc1hPct.toFixed(1)+'%', 'RSI '+it.rsi6.toFixed(0), '#93c5fd', 'OI '+it.oiRatio.toFixed(1)+'% · Fund '+it.fundingPct.toFixed(3)+'%', isLesson?'active':'arrived');
  setRow(5,'LESSON','#ff4d6d', '', hitPost?'★':'🔒', '#fecdd3', isLesson ? it.lesson : CFG.ui.lesRevTxt, isLesson?'missed-active':'waiting');

  if(isLesson){{
    bullTag.textContent = 'POSTMORTEM'; bullTag.style.color='#ffd166'; bullTag.style.borderColor='#ffd166';
    rfc.className = 'missed';
    rfc.style.display = 'block';
    document.getElementById('rfc-kicker').textContent = CFG.ui.rfcMissKicker;
    document.getElementById('rfc-kicker').style.color = '#ff8fa3';
    document.getElementById('rfc-title').textContent = '$' + it.baseCoin + ' · ' + it.autopsyLabel + ' (' + it.slPct.toFixed(1) + '%)';
    document.getElementById('rfc-bullets').innerHTML = [
      CFG.ui.causePrefix + it.cause + ' (BTC 1H ' + it.btc1hPct.toFixed(1) + '% · RSI6 ' + it.rsi6.toFixed(0) + ')',
      CFG.ui.preSlWord + it.maxFavorablePct.toFixed(1) + CFG.ui.postArrow + it.postHighPct.toFixed(1) + '%',
      '💡 ' + it.lesson
    ].map(x => '<li>' + esc(x) + '</li>').join('');
    return 'spotted';
  }}
  bullTag.textContent = hitSl ? 'SL BREACH' : 'TRACKING'; bullTag.style.color='#ff4d6d'; bullTag.style.borderColor='#ff4d6d';
  rfc.style.display = 'none';
  return hitSl ? 'shock' : 'bullish';
}}

function renderChartReplayFrame(it, showBarCount, isMissed, winnerProg, showWinnerArrows, tSec){{
  const nCand = it.candles.length;
  if(cSeries && nCand > 0){{
    const safeCnt = Math.max(1, Math.min(nCand, showBarCount));
    const dataKey = it.key + '|' + safeCnt;
    if(dataKey !== lastReplayDataKey){{
      lastReplayDataKey = dataKey;
      const dispC = [];
      for(let i=0; i<safeCnt; i++) dispC.push(it.candles[i]);
      for(let i=safeCnt; i<nCand; i++) dispC.push({{ time: it.candles[i].time }});
      for(let i=0; i<it.wsTail.length; i++) dispC.push(it.wsTail[i]);
      cSeries.setData(dispC);
      vSeries.setData(it.vol.slice(0, safeCnt));
      ma5S.setData(it.ma5.slice(0, safeCnt));
      ma9S.setData(it.ma9.slice(0, safeCnt));
      ma20S.setData(it.ma20.slice(0, safeCnt));

      const lastIdx = Math.max(0, safeCnt - 1);
      const lb = it.candles[lastIdx];
      const rb = (it.cRaw && it.cRaw[lastIdx]) ? it.cRaw[lastIdx] : lb;
      const cls = lb.close >= lb.open ? 'tv-val-up' : 'tv-val-dn';
      const oEl = document.getElementById('oh-o'), hEl = document.getElementById('oh-h'), lEl = document.getElementById('oh-l'), cEl = document.getElementById('oh-c');
      oEl.textContent = fmtPx(rb.o !== undefined ? rb.o : invScaleRep(lb.open), it.decimals); oEl.className = cls;
      hEl.textContent = fmtPx(rb.h !== undefined ? rb.h : invScaleRep(lb.high), it.decimals); hEl.className = cls;
      lEl.textContent = fmtPx(rb.l !== undefined ? rb.l : invScaleRep(lb.low), it.decimals); lEl.className = cls;
      cEl.textContent = fmtPx(rb.c !== undefined ? rb.c : invScaleRep(lb.close), it.decimals); cEl.className = cls;
      document.getElementById('bar-time-lbl').textContent = it.tAll[lastIdx] || '-';
      document.getElementById('lg-m5').textContent = rb.m5 !== undefined ? fmtPx(rb.m5, it.decimals) : (it.ma5[lastIdx] ? fmtRealRep(it.ma5[lastIdx].value) : '-');
      document.getElementById('lg-m9').textContent = rb.m9 !== undefined ? fmtPx(rb.m9, it.decimals) : (it.ma9[lastIdx] ? fmtRealRep(it.ma9[lastIdx].value) : '-');
      document.getElementById('lg-m20').textContent = rb.m20 !== undefined ? fmtPx(rb.m20, it.decimals) : (it.ma20[lastIdx] ? fmtRealRep(it.ma20[lastIdx].value) : '-');
    }}

    const mkState = isMissed
      ? (it.key + '|M|' + (safeCnt > it.slBarIdx ? 1 : 0) + '|' + (it.postHighPct > 0 && safeCnt > it.postBarIdx && it.postBarIdx > it.slBarIdx ? 1 : 0))
      : (it.key + '|W|' + (safeCnt >= nCand - 2 ? 1 : 0));
    if(mkState !== lastReplayMarkerKey){{
      lastReplayMarkerKey = mkState;
      const markers = [{{ time: it.candles[it.entryBarIdx].time, position:'belowBar', color:'#38bdf8', shape:'arrowUp', text:'DETECT', size:2 }}];
      if(isMissed){{
        if(safeCnt > it.slBarIdx){{
          markers.push({{ time: it.candles[it.slBarIdx].time, position:'aboveBar', color:'#ff4d6d', shape:'arrowDown', text:'SL ' + it.slPct.toFixed(1)+'%', size:2 }});
        }}
        if(it.postHighPct > 0 && safeCnt > it.postBarIdx && it.postBarIdx > it.slBarIdx){{
          markers.push({{ time: it.candles[it.postBarIdx].time, position:'aboveBar', color:'#00ff9d', shape:'arrowUp', text:'POST +'+it.postHighPct.toFixed(1)+'%', size:2 }});
        }}
        markers.sort((a,b) => a.time - b.time);
      }} else if(safeCnt >= nCand - 2){{
        markers.push({{ time: it.candles[it.peakBarIdx].time, position:'aboveBar', color:'#00ff9d', shape:'circle', text:'PEAK +'+it.peakPct.toFixed(1)+'%', size:2 }});
        markers.sort((a,b) => a.time - b.time);
      }}
      cSeries.setMarkers(markers);
    }}

    const tpLvl = isMissed ? 0 : (winnerProg >= 0.88 ? 4 : (winnerProg >= 0.74 ? 3 : (winnerProg >= 0.48 ? 2 : (winnerProg >= 0.22 ? 1 : 0))));
    syncYBounds(it, safeCnt, showWinnerArrows ? tpLvl : 0);

    syncPriceLine('detect', true, {{ price: it.price, color:'#38bdf8', lineWidth:2, lineStyle:0, axisLabelVisible:true, title:'DETECT' }});
    syncPriceLine('sl', true, {{ price: it.stopPrice, color:'#ef4444', lineWidth:2, lineStyle:2, axisLabelVisible:true, title:'SL' }});
    if(isMissed){{
      syncPriceLine('tp1', false, {{}}); syncPriceLine('tp2', false, {{}}); syncPriceLine('tp3', false, {{}}); syncPriceLine('peak', false, {{}});
      syncPriceLine('mfe', (safeCnt >= it.mfeBarIdx && it.maxFavorablePct > 0), {{ price: it.mfePrice, color:'#ffd166', lineWidth:1.6, lineStyle:2, axisLabelVisible:true, title:'MFE +' + it.maxFavorablePct.toFixed(1) + '%' }});
      syncPriceLine('post', (safeCnt > it.slBarIdx + 3 && it.postHighPct > 0), {{ price: it.postHighPrice, color:'#00ff9d', lineWidth:2, lineStyle:2, axisLabelVisible:true, title:'POST +' + it.postHighPct.toFixed(1) + '%' }});
      updateZones(it, it.mfePrice);
      drawWinnerArrows(it, 0, false, tSec);
    }} else {{
      syncPriceLine('mfe', false, {{}}); syncPriceLine('post', false, {{}});
      const s1 = showWinnerArrows && winnerProg >= 0.22 && (it.tp1Reached !== false);
      const s2 = showWinnerArrows && winnerProg >= 0.48 && (it.tp2Reached !== false);
      const s3 = showWinnerArrows && winnerProg >= 0.74 && (it.tp3Reached !== false);
      const sp = showWinnerArrows && winnerProg >= 0.88;
      syncPriceLine('tp1', s1, {{ price: it.tp1, color:'#4cc9f0', lineWidth:1.6, lineStyle:2, axisLabelVisible:true, title:'' }});
      syncPriceLine('tp2', s2, {{ price: it.tp2, color:'#38bdf8', lineWidth:1.6, lineStyle:2, axisLabelVisible:true, title:'' }});
      syncPriceLine('tp3', s3, {{ price: it.tp3, color:'#00e5ff', lineWidth:2.0, lineStyle:2, axisLabelVisible:true, title:'' }});
      syncPriceLine('peak', sp, {{ price: it.peakPrice, color:'#00ff9d', lineWidth:2.2, lineStyle:0, axisLabelVisible:true, title:'' }});
      const zTop = sp ? it.peakPrice : (s3 ? it.tp3 : (s2 ? it.tp2 : (s1 ? it.tp1 : 0)));
      updateZones(it, zTop);
      drawWinnerArrows(it, winnerProg, showWinnerArrows, tSec);
    }}
  }} else {{
    drawWinnerArrows(it, 0, false, tSec);
  }}
}}

function showFullscreen(kind, t){{
  const fs = document.getElementById('fullscreen-scene');
  fs.style.display = 'flex';
  document.getElementById('cinema-sub-wrap').classList.add('fs-center');
  if(lastFsScene !== kind){{
    lastFsScene = kind;
    if(kind === 'intro'){{
      const cards = CFG.items.map(it => `
        <div class="fs-card" style="display:flex;align-items:center;justify-content:space-between;border-color:${{it.isMissed ? '#ff4d6d' : '#00e676'}}">
          <div style="display:flex;align-items:center;gap:14px">${{coinIconTag(it, 60)}}<div><div style="font-size:28px;font-weight:950">$${{esc(it.baseCoin)}}</div><div style="font-size:17px;color:#94a3b8;font-weight:800">${{esc(it.isMissed ? it.autopsyLabel : it.trackLabel)}}</div></div></div>
          <div style="font-size:34px;font-weight:950;color:${{it.isMissed ? '#ff4d6d' : '#00ff9d'}}">${{it.isMissed ? (it.slPct.toFixed(1)+'%') : ('+'+it.peakPct.toFixed(1)+'%')}}</div>
        </div>`).join('');
      fs.innerHTML = `
        <div class="fs-hdr">
          <div style="display:flex;align-items:center;gap:14px;font-size:26px;font-weight:950;color:#e0f2fe"><span>${{esc(CFG.ui.brandFull)}}</span><span class="tf-pill">${{CFG.mode === 'top3' ? 'TOP 4 PEAK' : 'MONDAY REVIEW'}}</span></div>
          <div style="font-size:20px;font-weight:800;color:#94a3b8">${{esc(CFG.dateStr)}} · ${{esc(CFG.ui.handle)}}</div>
        </div>
        <div class="fs-grid">
          <div style="display:flex;flex-direction:column;gap:22px">
            <div style="font-size:50px;font-weight:950;line-height:1.14;color:#fff">${{esc(CFG.ui.introTitle)}}</div>
            <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:16px">${{cards}}</div>
          </div>
          <div class="fs-card" style="height:600px;display:flex;align-items:center;justify-content:center;border-color:#ffd166"><canvas id="fs-bull-cv" width="520" height="520" style="width:100%;height:100%"></canvas></div>
        </div>`;
    }} else {{
      const rows = CFG.items.map(it => `
        <div class="fs-card" style="display:flex;flex-direction:column;gap:12px;border-color:${{it.isMissed ? '#ff4d6d' : '#00ff9d'}}">
          <div style="display:flex;align-items:center;gap:14px">${{coinIconTag(it, 60)}}<div style="font-size:32px;font-weight:950">$${{esc(it.baseCoin)}}</div></div>
          <div style="font-size:44px;font-weight:950;color:${{it.isMissed ? '#ff4d6d' : '#00ff9d'}}">${{it.isMissed ? (it.slPct.toFixed(1)+'% SL') : ('PEAK +'+it.peakPct.toFixed(1)+'%')}}</div>
          <div style="font-size:18px;color:#cbd5e1;line-height:1.32">${{esc(it.isMissed ? it.lesson : it.trackLabel)}}</div>
        </div>`).join('');
      fs.innerHTML = `
        <div class="fs-hdr">
          <div style="display:flex;align-items:center;gap:14px;font-size:26px;font-weight:950;color:#e0f2fe"><span>${{esc(CFG.ui.brandFull)}}</span><span class="tf-pill">SCORECARD</span></div>
          <div style="font-size:20px;font-weight:800;color:#94a3b8">${{esc(CFG.ui.handle)}}</div>
        </div>
        <div style="display:flex;flex-direction:column;gap:24px;flex:1;justify-content:center">
          <div style="font-size:48px;font-weight:950;color:#fff;text-align:center">${{esc(CFG.ui.outroTitle)}}</div>
          <div style="display:grid;grid-template-columns:repeat(${{Math.min(4, Math.max(1, CFG.items.length))}},1fr);gap:20px">${{rows}}</div>
        </div>`;
    }}
  }}
  if(kind === 'intro' && typeof window.renderCyberBull3D === 'function'){{
    try {{ window.renderCyberBull3D('fs-bull-cv', t, t < 4.0 ? 'bullish' : 'star', {{ phase: 0.0, showRing: true, steamBoost: t < 4.0 }}); }} catch(e){{}}
  }}
}}

window.__renderFrame = function(frameIdx){{
  const tAbs = frameIdx / CFG.fps;
  const introSec = CFG.introSec || 0.0;
  const t = Math.max(0.0, tAbs - introSec);
  let subTxt = CFG.ui.defaultSub;
  for(const sg of CFG.segments){{
    if(tAbs >= sg.t0 && tAbs <= sg.t1){{ subTxt = sg.sub; break; }}
  }}
  document.getElementById('sub-box').textContent = subTxt;
  document.getElementById('clock-lbl').textContent = fmtClock(tAbs) + ' / ' + fmtClock(CFG.totalSec);

  const isTop3 = (CFG.mode === 'top3');
  const introEnd = isTop3 ? 15.0 : 20.0;
  const outroStart = isTop3 ? 255.0 : 210.0;
  if(t < introEnd) return showFullscreen('intro', t);
  if(t >= outroStart) return showFullscreen('outro', t);

  document.getElementById('fullscreen-scene').style.display = 'none';
  document.getElementById('cinema-sub-wrap').classList.remove('fs-center');

  const winners = CFG.items.filter(x => !x.isMissed);
  const missedList = CFG.items.filter(x => x.isMissed);
  const winPool = winners.length > 0 ? winners : CFG.items;
  const missPool = missedList.length > 0 ? missedList : CFG.items;

  let it = CFG.items[0];
  if(!it) return;
  let localT = 0, phase = 'replay', prog = 1.0, isMissed = false;
  if(isTop3){{
    const idx = Math.min(winPool.length - 1, Math.floor((t - 15.0) / 60.0));
    it = winPool[idx] || CFG.items[0];
    localT = (t - 15.0) - idx * 60.0;
    phase = localT < 10.0 ? 'before' : (localT < 38.0 ? 'replay' : 'reveal');
    prog = phase === 'before' ? 0.0 : (phase === 'replay' ? Math.min(1.0, (localT - 10.0) / 28.0) : 1.0);
  }} else if(t < 120.0){{
    const idx = Math.min(winPool.length - 1, Math.floor((t - 20.0) / 50.0));
    it = winPool[idx] || CFG.items[0];
    localT = (t - 20.0) - idx * 50.0;
    phase = localT < 10.0 ? 'before' : (localT < 32.0 ? 'replay' : 'reveal');
    prog = phase === 'before' ? 0.0 : (phase === 'replay' ? Math.min(1.0, (localT - 10.0) / 22.0) : 1.0);
  }} else {{
    const mIdx = Math.min(missPool.length - 1, Math.floor((t - 120.0) / 45.0));
    it = missPool[mIdx] || CFG.items[CFG.items.length - 1];
    isMissed = true;
    localT = (t - 120.0) - mIdx * 45.0;
    phase = localT < 22.0 ? 'replay' : 'lesson';
    prog = phase === 'replay' ? Math.min(1.0, localT / 22.0) : 1.0;
  }}

  loadCoinIfNeeded(it);
  const bfLayer = document.getElementById('before-layer');
  const bfImg = document.getElementById('before-img');
  const hasBeforePng = (phase === 'before' && it.snapshotB64);
  if(hasBeforePng){{
    bfLayer.style.display = 'flex';
    const zoom = 1.0 + Math.min(0.12, localT * 0.012);
    const uri = String(it.snapshotB64).startsWith('data:') ? it.snapshotB64 : ('data:image/png;base64,' + it.snapshotB64);
    if(bfImg.getAttribute('src') !== uri) bfImg.setAttribute('src', uri);
    bfImg.style.transform = 'scale(' + zoom.toFixed(3) + ')';
    document.getElementById('before-pill').textContent = '$' + it.baseCoin + ' · ' + CFG.ui.beforeLbl;
  }} else {{
    bfLayer.style.display = 'none';
  }}

  const legEl = document.getElementById('hdr-leg-txt');
  if(legEl){{
    if(isMissed){{
      legEl.textContent = '$' + it.baseCoin + ' · ' + (phase === 'lesson' ? CFG.ui.lessonHdr : CFG.ui.missedHdr);
    }} else {{
      legEl.textContent = '$' + it.baseCoin + ' · ' + (phase === 'before' ? CFG.ui.beforeLbl : (phase === 'replay' ? CFG.ui.replayHdr : CFG.ui.revealHdr));
    }}
  }}

  const nCand = it.candles.length;
  let showBarCount = nCand;
  if(nCand > 0){{
    const ent = Math.max(12, Math.min(nCand - 1, it.entryBarIdx + 1));
    if(phase === 'before') showBarCount = ent;
    else if(phase === 'replay') showBarCount = Math.min(nCand, Math.floor(ent + (nCand - ent) * prog));
    else showBarCount = nCand;
  }}

  renderChartReplayFrame(it, showBarCount, isMissed, prog, (phase === 'replay' || phase === 'reveal'), t);
  const bullMode = isMissed
    ? renderMissedRightAndOverlay(it, prog, phase === 'lesson')
    : renderWinnerRightAndOverlay(it, prog, phase);

  try {{
    window.renderCyberBull3D('bot-bull-cv', t, bullMode, {{ phase: 0.0, showRing: true, steamBoost: (phase === 'reveal' || phase === 'lesson') }});
  }} catch(e){{}}
  const speaking = CFG.segments.some(sg => tAbs >= sg.t0 && tAbs <= sg.t1);
  document.querySelectorAll('.wbar').forEach((bar, i)=>{{
    bar.style.height = (speaking ? (6 + Math.abs(Math.sin(t*14+i))*13) : (4 + Math.abs(Math.sin(t*2.5+i))*3)).toFixed(1) + 'px';
  }});
}};

requestAnimationFrame(()=>requestAnimationFrame(()=>{{
  if(typeof LightweightCharts === 'undefined'){{
    console.error('LightweightCharts asset missing');
    return;
  }}
  if(CFG.items && CFG.items.length > 0) window.__renderFrame(0);
  window.__V2_READY = true;
  window.__REPORT_READY = true;
}}));
</script>
</body></html>"""
    assert_zero_tip_text(html_doc)
    if is_en:
        probe_plain = html_doc.replace(bull_js, "")
        probe_plain = re.sub(r"<style>.*?</style>", "", probe_plain, flags=re.DOTALL)
        probe_plain = re.sub(r"data:image/[^\"'\s]+", "", probe_plain)
        if _contains_non_english_cjk(probe_plain):
            raise ValueError("Non-English CJK detected in lang=en weekly report HTML")
    return html_doc


def _build_report_x_copy(mode, bundle):
    """X 피드용 영문 단일 원문 생성 (해시태그 <= 2개 · 팁 0%)."""
    return build_report_x_copy_v2(mode, bundle)


def _write_upload_texts(out_dir, mode, bundle, meta_i18n):
    en_meta = (meta_i18n or {}).get("en") or {}
    x_copy = _build_report_x_copy(mode, bundle)
    rumble_pack = build_report_rumble_copy_v2(mode, bundle)
    txt = (
        f"=== X (공용 영문차트 · 해시태그 최대 2개) ===\n{x_copy['en']}\n\n"
        f"=== RUMBLE TITLE (EN) ===\n{rumble_pack['title_en']}\n\n"
        f"=== RUMBLE DESCRIPTION (EN) ===\n{rumble_pack['description_en']}\n\n"
        f"=== YOUTUBE ORIGINAL TITLE (EN) ===\n{en_meta.get('title', '')}\n\n"
        f"=== YOUTUBE ORIGINAL DESCRIPTION (EN) ===\n{en_meta.get('description', '')}\n\n"
        f"NFA: Data simulation only. Not financial advice.\n"
    )
    assert_zero_tip_text(txt)
    up_path = os.path.join(out_dir, "upload_texts.txt")
    with open(up_path, "w", encoding="utf-8") as uf:
        uf.write(txt)
    return up_path


def _create_15s_teaser(full_mp4_path, teaser_mp4_path):
    if not shutil.which("ffmpeg") or not os.path.exists(full_mp4_path):
        return False
    cmd = [
        "ffmpeg", "-y", "-i", full_mp4_path, "-t", "15.0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", teaser_mp4_path,
    ]
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        return r.returncode == 0 and os.path.exists(teaser_mp4_path) and os.path.getsize(teaser_mp4_path) > 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def _encode_telegram_safe_report_mp4(img_pattern, out_mp4, total_sec, audio_path, in_fps=REPORT_IN_FPS, out_fps=REPORT_OUT_FPS):
    """272s(TOP 4)/242s(Monday) 1920x1080 풀영상도 텔레그램 sendVideo 48MB 제한 이내로 단일 단조감소 사다리 압축 보장"""
    return encode_16x9_mp4_with_audio(
        img_pattern,
        out_mp4,
        total_sec=total_sec,
        audio_path=audio_path,
        in_fps=in_fps,
        out_fps=out_fps,
        width=VIDEO_W_16X9,
        height=VIDEO_H_16X9,
        crf=22,
        maxrate="1150k",
        bufsize="2300k",
        audio_bitrate="128k",
        max_bytes=46 * 1024 * 1024,
    )


def _dispatch_report_to_telegram(res):
    mode = res.get("mode", "top3")
    mode_kor = "4종목 최고점 합본(TOP 4)" if mode == "top3" else "월요 주간리포트(TOP 2+아쉬운 2)"
    thumb_path = res.get("thumb_path", "")
    dur_s = int(round(to_float(res.get("total_sec"), 272 if mode == "top3" else 242)))
    x_copy = res.get("x_copy") or {}
    unified_copy = res.get("unified_copy") or build_report_unified_copy_v2(
        mode,
        res.get("bundle") or {},
        meta_i18n=(res.get("mla") or {}).get("meta_i18n"),
    )
    status = {"thumb_sent": False, "video_sent": False, "zip_sent": False}

    if thumb_path and os.path.exists(thumb_path):
        with open(thumb_path, "rb") as tf:
            status["thumb_sent"] = bool(notifier.send_telegram_photo_with_caption(
                tf.read(),
                caption_text=f"🖼️ [B.C.S {mode_kor}] X·럼블·유튜브 공용 영문 썸네일 (하트 황소봇)",
            ))

    en_mp4 = res.get("video_path", "")
    markup = build_x_intent_reply_markup(x_copy.get("en", ""), button_label="🚀 X(트위터)에 영문 원문 입력하기 (해시태그 ≤2)") if x_copy.get("en") else None
    if en_mp4 and os.path.exists(en_mp4):
        sz_en = os.path.getsize(en_mp4)
        if sz_en < TELEGRAM_SAFE_MAX_BYTES:
            with open(en_mp4, "rb") as ve:
                status["video_sent"] = bool(notifier.send_telegram_video_with_caption(
                    ve.read(),
                    caption_text=(
                        f"🎬 [B.C.S {mode_kor} · 공용 영문차트 마스터] ({dur_s}s · {sz_en / (1024*1024):.1f} MB)\n"
                        f"• 공용 사용처: X / Rumble / YouTube 원본 (썸네일 2초 인트로 · en-US)\n"
                        f"• 유튜브 다국어 오디오(8종) · 자막(9종) · 8개국 1탭 복사 지원"
                    ),
                    filename=os.path.basename(en_mp4),
                    width=VIDEO_W_16X9,
                    height=VIDEO_H_16X9,
                    duration=dur_s,
                    reply_markup=markup,
                ))
        else:
            notifier.send_telegram_single(
                f"📦 [{mode_kor}] MP4 크기 {sz_en / (1024*1024):.1f} MB (>= 48 MB)로 영상 본편 전송을 건너뛰었습니다."
            )
            if markup:
                notifier.send_telegram_single(f"📲 [{mode_kor}] X 포스팅 바로가기", reply_markup=markup)

    if unified_copy.get("telegram_html"):
        # Rumble·YouTube 영문 제목·본문 복사 문구 유지, 텔레그램 하단 8개국·유튜브 스튜디오 버튼은 제거
        notifier.send_telegram_single(
            unified_copy["telegram_html"],
            parse_mode="HTML",
        )
    if isinstance(res.get("mla"), dict):
        ext_url = getattr(notifier, "extract_copy_page_url", None)
        copy_url = ext_url(unified_copy.get("reply_markup")) if callable(ext_url) else ""
        # 알집(.zip) 및 8개국 복사 URL은 PC 지메일 백업으로만 발송 (텔레그램 .zip 미발송)
        status["zip_sent"] = bool(send_mla_pack_zip_to_telegram(
            res["mla"],
            label_prefix=f"B.C.S {mode_kor}",
            zip_name=f"{mode}_youtube_mla_dub_srt_pack.zip",
            notif_mod=notifier,
            copy_page_url=copy_url,
            send_telegram_doc=False,
        ))
    return status


def generate_weekly_report(
    mode="top3",
    state=None,
    pm_db=None,
    manual_cmd="",
    manual_picks=None,
    manual_top2=None,
    manual_missed=None,
    out_root=".",
    allow_synthetic_candles=False,
    render_video=True,
    render_mla=True,
    send_telegram=False,
    now_ts=None,
    lang="en",
):
    """
    주간 3종목(TOP 3) / 탑2(Monday) 공용 영문차트 마스터 1종 + 9개 활성 로케일 유튜브 MLA 팩.
    - X·Rumble·YouTube 모두 동일한 영문차트 1종(en-US 영어 음성) 사용
    """
    parsed = parse_manual_picks_cmd(manual_cmd)
    m = str(parsed.get("mode") or mode or "top3").strip().lower()
    if m == "top4":
        m = "top3"
    lang_arg = str(lang or "en").strip().lower()
    if lang_arg in ("both", "all"):
        target_langs = ["en", "ko_jp"]
    elif lang_arg in ("ko_jp", "kr_jp"):
        target_langs = ["ko_jp"]
    else:
        target_langs = ["en"]

    if state is None:
        state = weekly_report.load_merged_state_readonly() or state_manager.load_state()
    if pm_db is None:
        pm_db = postmortem._load_db_unlocked(use_cache=False)

    picks_override = manual_picks or parsed.get("picks")
    top2_override = manual_top2 or parsed.get("top2")
    missed_override = manual_missed or parsed.get("missed")

    if m == "top3":
        picks = select_top3_peak_picks(state, manual_picks=picks_override, now_ts=now_ts)
        selection = {"date_str": datetime.fromtimestamp(now_ts or time.time(), tz=KST).strftime("%Y-%m-%d"), "picks": picks}
        raw_items = [(p, False) for p in picks]
    else:
        selection = select_monday_picks(
            state,
            pm_db,
            now_ts=now_ts,
            manual_top2=top2_override,
            manual_missed=missed_override,
        )
        raw_items = [(p, False) for p in selection["top2"]] + [(x, True) for x in selection["missed2"]]

    coin_meta_map = {}
    chart_payloads = []
    for item, is_missed in raw_items:
        cmeta = fetch_coin_meta(item["symbol"], bybit_fallback={"volume_24h": item.get("volume_24h")}) if not allow_synthetic_candles else {"symbol": item["symbol"], "base_coin": item["base_coin"]}
        icon_b64 = ""
        if not allow_synthetic_candles and cmeta.get("icon_url"):
            icon_b64 = download_coin_icon_b64(cmeta["icon_url"]) or ""
        item["icon_b64"] = icon_b64
        item["coin_meta"] = cmeta
        coin_meta_map[item["symbol"]] = cmeta

        candles, entry_idx = _load_report_coin_candles(item, is_missed=is_missed, allow_synthetic=allow_synthetic_candles)
        mc_val = to_float(cmeta.get("market_cap"), 0.0)
        vol24_val = to_float(cmeta.get("volume_24h"), 0.0)
        mc_str = f"${mc_val/1e9:.2f}B" if mc_val >= 1e9 else (f"${mc_val/1e6:.1f}M" if mc_val >= 1e6 else "N/A")
        v_str = f"${vol24_val/1e9:.2f}B" if vol24_val >= 1e9 else (f"${vol24_val/1e6:.1f}M" if vol24_val >= 1e6 else "N/A")
        chart_payloads.append({
            "symbol": item["symbol"],
            "baseCoin": item["base_coin"],
            "isMissed": bool(is_missed),
            "price": to_float(item.get("price"), 1.0),
            "stopPrice": to_float(item.get("stop_price"), 0.9),
            "tp1": to_float(item.get("tp1"), 1.05),
            "tp2": to_float(item.get("tp2"), 1.12),
            "tp3": to_float(item.get("tp3"), 1.18),
            "tp1Reached": bool(item.get("tp1_hit", True)),
            "tp2Reached": bool(item.get("tp2_hit", False)),
            "tp3Reached": bool(item.get("tp3_hit", False)),
            "peakPrice": to_float(item.get("peak_price") or item.get("max_high_price"), 0.0),
            "peakPct": to_float(item.get("peak_pct"), 0.0),
            "slPct": to_float(item.get("sl_pct"), -6.0),
            "maxFavorablePct": to_float(item.get("max_favorable_pct"), 0.0),
            "postHighPct": to_float(item.get("autopsy_post_high_pct"), 0.0),
            "btc1hPct": to_float(item.get("btc_1h_pct"), 0.0),
            "rsi6": to_float(item.get("rsi6_15m"), 0.0),
            "fundingPct": to_float(item.get("funding_pct"), 0.0),
            "oiRatio": to_float(item.get("oi_ratio"), 0.0),
            "autopsyType": item.get("autopsy_type", ""),
            "cause": item.get("cause", ""),
            "lessonEn": item.get("lesson_en", ""),
            "lessonKo": item.get("lesson_ko", ""),
            "trackShort": item.get("track_short", "TRACK"),
            "trackKo": _track_label_ko(item.get("track_type")),
            "sector": str(cmeta.get("sector") or "Perpetual Altcoin"),
            "mcStr": mc_str,
            "volStr": v_str,
            "score": int(item.get("score", 90)),
            "volMult": to_float(item.get("vol_mult"), 0.0),
            "reasons": list(item.get("reasons") or []),
            "iconB64": icon_b64,
            "snapshotB64": _encode_snapshot_b64(item.get("snapshot_path")),
            "candles": candles,
            "entryBarIdx": entry_idx,
        })

    bundle = build_report_script_bundle(m, selection, coin_meta_map=coin_meta_map)
    total_sec = bundle["total_sec"]
    day_tag = datetime.fromtimestamp(now_ts or time.time(), tz=KST).strftime("%Y%m%d")
    out_dir = os.path.join(out_root, WEEKLY_OUTPUTS_DIR, f"{m}_{day_tag}")
    os.makedirs(out_dir, exist_ok=True)

    thumb_name = "top3_thumb.png" if m == "top3" else "monday_weekly_thumb.png"
    thumb_path = os.path.join(out_dir, thumb_name)
    intro_thumb_jpg = os.path.join(out_dir, "intro_thumb.jpg")
    en_thumb_html = render_report_thumbnail_html(bundle, mode=m, lang="en")
    if render_video:
        render_thumbnail_png_from_html(en_thumb_html, thumb_path, also_jpg_path=intro_thumb_jpg)

    bed_wav_path = os.path.join(out_dir, "sfx_bgm_bed.wav")
    video_name_en = "top3_peak_video.mp4" if m == "top3" else "monday_weekly_video.mp4"
    video_path = os.path.join(out_dir, video_name_en)
    teaser_name_en = "top3_x_teaser_15s.mp4" if m == "top3" else "monday_x_teaser_15s.mp4"
    teaser_path = os.path.join(out_dir, teaser_name_en)

    video_name_ko = "top3_peak_ko_jp.mp4" if m == "top3" else "monday_weekly_ko_jp.mp4"
    video_ko_jp_path = os.path.join(out_dir, video_name_ko)
    teaser_name_ko = "top3_x_teaser_15s_ko_jp.mp4" if m == "top3" else "monday_x_teaser_15s_ko_jp.mp4"
    teaser_ko_jp_path = os.path.join(out_dir, teaser_name_ko)
    videos_map = {}

    if render_video and shutil.which("ffmpeg") and _ensure_playwright():
        with tempfile.TemporaryDirectory() as tmpdir:
            sfx_pack = generate_sfx_pack_v2(tmpdir, total_sec=total_sec)
            sfx_tracks = [
                (sfx_pack[s["key"]], to_float(s["at"], 0.0), to_float(s.get("vol"), 0.5))
                for s in bundle["sfx_schedule"]
                if s.get("key") in sfx_pack
            ]
            render_bgm_sfx_bed(bed_wav_path, total_sec, sfx_tracks, bgm_wav=sfx_pack.get("bgm"), bgm_vol=0.14)

            total_frames = int(round(total_sec * REPORT_IN_FPS))
            from playwright.sync_api import sync_playwright

            for rlang in target_langs:
                is_ko_jp = (rlang == "ko_jp")
                tts_key = "tts_ja" if is_ko_jp else "tts_en"
                voice_lang = "ja" if is_ko_jp else "en"
                out_mp4 = video_ko_jp_path if is_ko_jp else video_path
                out_teaser = teaser_ko_jp_path if is_ko_jp else teaser_path

                def _synth_rep_seg(idx_sg):
                    idx_i, sg_i = idx_sg
                    slot_s = max(1.0, sg_i["t1"] - sg_i["t0"])
                    seg_p = os.path.join(tmpdir, f"{rlang}_{idx_i:02d}.mp3")
                    txt_seg = sg_i.get(tts_key) or sg_i.get("tts_en", "")
                    ok_v, _, _ = synth_bull_voice_v2(
                        txt_seg,
                        seg_p,
                        lang=voice_lang,
                        max_slot_sec=slot_s,
                        fixed_atempo=V2_VOICE_TEMPO,
                    )
                    return ok_v, seg_p, sg_i["t0"]

                tts_tracks = []
                with ThreadPoolExecutor(max_workers=4) as rep_tts_ex:
                    for ok_v, seg_mp3, t0_v in rep_tts_ex.map(_synth_rep_seg, enumerate(bundle["segments"])):
                        if ok_v:
                            tts_tracks.append((seg_mp3, t0_v, 1.0))

                master_mp3 = os.path.join(tmpdir, f"master_{rlang}.mp3")
                ok_mix_r, err_mix_r = mix_bed_with_tts_track(bed_wav_path, tts_tracks, total_sec, master_mp3, codec="mp3", bitrate="128k")
                if not ok_mix_r:
                    print(f"[리포트 오디오 믹스 경고] {m}/{rlang}: {err_mix_r}")

                html_doc = render_weekly_report_html(bundle, chart_payloads, lang=rlang)
                html_path = os.path.join(tmpdir, f"report_{m}_{rlang}.html")
                with open(html_path, "w", encoding="utf-8") as hf:
                    hf.write(html_doc)

                frame_dir = os.path.join(tmpdir, f"frames_{rlang}")
                os.makedirs(frame_dir, exist_ok=True)
                intro_sec_eff = float(bundle.get("intro_sec", REPORT_THUMB_INTRO_SEC))
                intro_frames = max(0, min(total_frames - 1, int(round(intro_sec_eff * REPORT_IN_FPS))))
                intro_src_img = intro_thumb_jpg if (intro_thumb_jpg and os.path.exists(intro_thumb_jpg)) else (
                    thumb_path if (thumb_path and os.path.exists(thumb_path)) else ""
                )
                chart_start_fi = 0
                if intro_frames > 0 and intro_src_img:
                    for fi_i in range(intro_frames):
                        shutil.copyfile(intro_src_img, os.path.join(frame_dir, f"rf_{fi_i:04d}.jpg"))
                    chart_start_fi = intro_frames

                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"])
                    try:
                        page = browser.new_page(viewport={"width": VIDEO_W_16X9, "height": VIDEO_H_16X9}, device_scale_factor=1.0)
                        page.goto(Path(html_path).resolve().as_uri(), wait_until="load", timeout=30000)
                        page.wait_for_function("window.__REPORT_READY === true", timeout=15000)
                        for fi in range(chart_start_fi, total_frames):
                            page.evaluate(f"window.__renderFrame({fi})")
                            page.screenshot(path=os.path.join(frame_dir, f"rf_{fi:04d}.jpg"), type="jpeg", quality=88)
                    finally:
                        browser.close()

                v_enc, err_enc = _encode_telegram_safe_report_mp4(
                    os.path.join(frame_dir, "rf_%04d.jpg"),
                    out_mp4,
                    total_sec=total_sec,
                    audio_path=master_mp3,
                    in_fps=REPORT_IN_FPS,
                    out_fps=REPORT_OUT_FPS,
                )
                if not v_enc:
                    print(f"[리포트 인코딩 경고] {m}/{rlang}: {err_enc}")
                shutil.rmtree(frame_dir, ignore_errors=True)
                if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 0:
                    _create_15s_teaser(out_mp4, out_teaser)
                    videos_map[rlang] = out_mp4

    mla_res = {}
    yt_upload_result = {}
    if render_mla:
        import youtube_uploader
        from copy_master import (
            YT_SUBTITLE_LOCALES,
            build_report_youtube_meta_dict,
            build_youtube_meta_i18n_json_payload,
            get_active_yt_localization_locales,
            write_youtube_meta_i18n_json,
            yt_bcp47_to_internal_key,
        )

        mla_total_sec = total_sec
        en_mp4_p = videos_map.get("en")
        if en_mp4_p and os.path.exists(en_mp4_p):
            probed_r = probe_audio_duration_sec(en_mp4_p, default_sec=total_sec)
            if probed_r > 0.0 and abs(float(probed_r) - float(total_sec)) <= 5.0:
                mla_total_sec = float(probed_r)
        gen_dub_audio = youtube_uploader.is_multilang_dub_audio_enabled()
        rep_langs = (
            SIGNAL_MLA_DUB_LANGS
            if gen_dub_audio
            else tuple(yt_bcp47_to_internal_key(c) for c in YT_SUBTITLE_LOCALES)
        )
        mla_res = build_report_mla_pack(
            bundle,
            bed_wav_path=bed_wav_path,
            total_sec=mla_total_sec,
            out_dir=out_dir,
            mode=m,
            langs=rep_langs,
            synth_audio=bool(render_video and gen_dub_audio),
            render_thumbs=bool(render_video and not (thumb_path and os.path.exists(thumb_path))),
        )
        if thumb_path and os.path.exists(thumb_path) and isinstance(mla_res, dict):
            mla_res.setdefault("thumb_files", {})["en"] = thumb_path

        # YouTube Data API v3 무인 업로드 (TOP 3 / 주간 TOP 2 공용 · 실패 시 안전 격리 & 기존 수동 흐름 유지)
        if render_video and youtube_uploader.is_yt_auto_upload_enabled() and en_mp4_p and os.path.exists(en_mp4_p):
            try:
                yt_mode = youtube_uploader.get_yt_locale_mode()
                yt_active = get_active_yt_localization_locales(yt_mode)
                yt_meta_all = build_report_youtube_meta_dict(bundle, mode=m, langs=["en"] + list(yt_active))
                srt_map_in = (mla_res or {}).get("srt_files") or {}
                yt_srt_map = {}
                for bcp_s in YT_SUBTITLE_LOCALES:
                    ik_s = yt_bcp47_to_internal_key(bcp_s)
                    if srt_map_in.get(ik_s) and os.path.exists(srt_map_in[ik_s]):
                        yt_srt_map[bcp_s] = srt_map_in[ik_s]
                yt_thumb_p = thumb_path if (thumb_path and os.path.exists(thumb_path)) else str(((mla_res or {}).get("thumb_files") or {}).get("en") or "")
                yt_display_tag = "TOP4" if m == "top3" else m.upper()
                yt_payload = build_youtube_meta_i18n_json_payload(
                    upload_key=f"{m.upper()}_{day_tag}_report",
                    symbol=f"BCS_{yt_display_tag}",
                    video_path=en_mp4_p,
                    thumbnail_path=yt_thumb_p,
                    meta_by_lang=yt_meta_all,
                    subtitle_paths_by_lang=yt_srt_map,
                    locale_mode=yt_mode,
                    category_id="27",
                    upload_category="report",
                )
                yt_json_p = write_youtube_meta_i18n_json(yt_payload, os.path.join(out_dir, "youtube_meta_i18n.json"))
                # 텔레그램/이메일 병행 전송(2B)을 위해 영상/썸네일/자막은 유지하고 메타 JSON만 즉시 정리
                yt_upload_result = youtube_uploader.upload_from_meta_json(yt_json_p, cleanup_temp_files=False)
                try:
                    if os.path.exists(yt_json_p):
                        os.remove(yt_json_p)
                except Exception:
                    pass
            except Exception as yt_rep_ex:
                print(f"[리포트 YouTube 자동 업로드 예외 -> 폴백] {m}: {youtube_uploader.sanitize_log(yt_rep_ex)}")

    up_path = _write_upload_texts(out_dir, m, bundle, mla_res.get("meta_i18n"))
    x_copy = _build_report_x_copy(m, bundle)
    unified_copy = build_report_unified_copy_v2(m, bundle, meta_i18n=mla_res.get("meta_i18n"))
    rumble_copy = unified_copy
    youtube_copy = unified_copy
    result = {
        "mode": m,
        "lang": lang_arg,
        "out_dir": out_dir,
        "total_sec": total_sec,
        "selection": selection,
        "bundle": bundle,
        "thumb_path": thumb_path,
        "bed_wav_path": bed_wav_path,
        "video_path": video_path if os.path.exists(video_path) else (video_path if not render_video else ""),
        "video_exists": os.path.exists(video_path) and os.path.getsize(video_path) > 0,
        "video_ko_jp_path": video_ko_jp_path,
        "videos": videos_map,
        "teaser_path": teaser_path,
        "teaser_ko_jp_path": teaser_ko_jp_path,
        "upload_texts_path": up_path,
        "x_copy": x_copy,
        "unified_copy": unified_copy,
        "rumble_copy": rumble_copy,
        "youtube_copy": youtube_copy,
        "mla": mla_res,
        "yt_upload_result": yt_upload_result,
        "dispatch_ok": None,
    }
    if send_telegram:
        result["dispatch_ok"] = _dispatch_report_to_telegram(result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Build Weekly TOP 3 or Monday Quant Review 16:9 Unified English Videos + MLA Packs.")
    parser.add_argument("--mode", default="top3", choices=["top3", "top4", "monday"], help="Report mode (top3/top4 = 4-coin profit showcase, monday = TOP 2 + 2 SL)")
    parser.add_argument("--lang", default="en", choices=["en", "ko_jp", "both"], help="Video language output (default single English master)")
    parser.add_argument("--picks", nargs="*", default=None, help="Manual symbols for --mode top3")
    parser.add_argument("--top2", nargs="*", default=None, help="Manual TOP 2 symbols for --mode monday")
    parser.add_argument("--missed", nargs="*", default=None, help="Manual missed symbols for --mode monday")
    parser.add_argument("--cmd", default="", help='Optional slash command e.g. "/top3 SOON BEAM LINK"')
    parser.add_argument("--out-root", default=".", help="Workspace output root")
    parser.add_argument("--no-telegram", action="store_true", help="Skip Telegram dispatch")
    parser.add_argument("--keep-files", action="store_true", help="Keep rendered media files after Telegram send")
    args = parser.parse_args()

    res = generate_weekly_report(
        mode=args.mode,
        lang=args.lang,
        manual_cmd=args.cmd,
        manual_picks=args.picks,
        manual_top2=args.top2,
        manual_missed=args.missed,
        out_root=args.out_root,
        send_telegram=not args.no_telegram,
    )
    summary_out = {
        "mode": res["mode"],
        "lang": res["lang"],
        "out_dir": res["out_dir"],
        "total_sec": res["total_sec"],
        "video_en_exists": os.path.exists(res["video_path"]),
        "video_ko_jp_exists": os.path.exists(res["video_ko_jp_path"]),
        "teaser_exists": os.path.exists(res["teaser_path"]),
        "thumb_exists": os.path.exists(res["thumb_path"]),
        "mla_audio_cnt": len((res.get("mla") or {}).get("audio_files") or {}),
        "mla_srt_cnt": len((res.get("mla") or {}).get("srt_files") or {}),
    }
    print(json.dumps(summary_out, ensure_ascii=False))
    if (not args.keep_files) and (not args.no_telegram) and os.getenv("GITHUB_ACTIONS", "").lower() == "true":
        out_d = res.get("out_dir") or ""
        if out_d and os.path.isdir(out_d):
            shutil.rmtree(out_d, ignore_errors=True)


if __name__ == "__main__":
    main()
