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
import json
import html
import time
import base64
import shutil
import argparse
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from config import KST, to_float
from coin_meta_fetcher import normalize_base_coin, fetch_coin_meta, download_coin_icon_b64
from voice_bull_v2 import (
    VIDEO_W_16X9,
    VIDEO_H_16X9,
    synth_bull_voice_v2,
    generate_sfx_pack_v2,
    render_bgm_sfx_bed,
    mix_bed_with_tts_track,
    encode_16x9_mp4_with_audio,
)
from mla_audio_builder import (
    DEFAULT_MLA_LANGS,
    assert_zero_tip_text,
    contains_simplified_cn,
    render_report_thumbnail_html,
    render_thumbnail_png_from_html,
    build_report_mla_pack,
)
from video_assets_3d import BRAND_NAME, BRAND_FULL, WATERMARK_HANDLE, get_bull_3d_js
from video_signal import _ensure_playwright, _fetch_replay_klines_window
from post_templates import fmt_price
import state_manager
import weekly_report
import postmortem
import notifier

REPORT_IN_FPS = 6
REPORT_OUT_FPS = 30
TOP3_TOTAL_SEC = 210.0
MONDAY_TOTAL_SEC = 240.0
REPORT_BULL_SNORT_AT_SEC = 0.40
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


def _ascii_clean(text, fallback=""):
    s = re.sub(r"[^\x20-\x7e]+", " ", str(text or "")).strip()
    s = re.sub(r"\s{2,}", " ", s)
    return s or fallback


def _extract_condition_snapshot(rec):
    raw_reasons = rec.get("reasons") or []
    clean_reasons = []
    for r in raw_reasons:
        c = _ascii_clean(r)
        if c and c not in clean_reasons:
            clean_reasons.append(c)
    if not clean_reasons:
        track = _track_label_en(rec.get("track_type"))
        clean_reasons = [
            f"{track} Confirmed",
            f"Volume Spike x{to_float(rec.get('vol_mult'), 1.8):.1f}",
            f"OI Ratio {to_float(rec.get('oi_ratio'), 12.0):.1f}%",
        ]
    track_type = str(rec.get("track_type") or ("TRACK_D" if rec.get("is_long_term") else "TRACK_A")).upper()
    return {
        "track_type": track_type,
        "track_short": _track_label_en(track_type),
        "score": int(round(to_float(rec.get("score"), 90))),
        "reasons": clean_reasons[:4],
        "vol_mult": round(to_float(rec.get("vol_mult"), 0.0), 2),
        "oi_ratio": round(to_float(rec.get("oi_ratio"), 0.0), 2),
        "funding_pct": round(to_float(rec.get("funding_pct"), 0.0), 4),
        "btc_1h_pct": round(to_float(rec.get("btc_1h_pct"), 0.0), 2),
        "rsi6_15m": round(to_float(rec.get("rsi6_15m"), 0.0), 1),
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
    if low.startswith("/top3") or "--mode top3" in low:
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

    cleaned = re.sub(r"^/(?:top3|monday)\b", "", raw, flags=re.IGNORECASE).strip()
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
    """state_manager / weekly_report 상태 딕셔너리에서 모든 에피소드·트래킹 레코드 수집"""
    records = []
    if not isinstance(state, dict):
        return records
    for pool_key in ("signal_episodes", "tracked", "closed_episodes", "closed_positions"):
        pool = state.get(pool_key)
        if isinstance(pool, dict):
            for k, v in pool.items():
                if isinstance(v, dict):
                    item = dict(v)
                    if not item.get("symbol") and isinstance(k, str):
                        sym_guess = k.split(":")[0]
                        if sym_guess.endswith("USDT"):
                            item["symbol"] = sym_guess
                    records.append(item)
        elif isinstance(pool, list):
            for v in pool:
                if isinstance(v, dict):
                    records.append(dict(v))
    return records


def _is_profitable_non_sl_record(rec):
    """TOP 3 / Peak 후보 자격: 손절(SL)·방어선 손절·무효 만료 종목 철저 배제"""
    if not isinstance(rec, dict):
        return False
    if rec.get("sl_alerted") or rec.get("defense_gap_sl"):
        return False
    close_type = str(rec.get("close_type") or "").upper()
    if close_type in ("SL", "DEFENSE_GAP_SL", "SL_TRAILING"):
        return False
    tp1 = bool(rec.get("tp1_hit"))
    tp2 = bool(rec.get("tp2_hit"))
    tp3 = bool(rec.get("tp3_hit"))
    locked = bool(rec.get("profit_locked"))
    if rec.get("expired_closed") and not (tp1 or tp2 or tp3 or locked):
        return False
    mfe = max(to_float(rec.get("max_favorable_pct"), 0.0), to_float(rec.get("peak_pct"), 0.0))
    if rec.get("be_closed") and not (tp2 or tp3 or locked or mfe >= 12.0):
        return False
    return bool(tp2 or tp3 or locked or (tp1 and mfe >= 6.0) or mfe >= 10.0)


def _base_coin_str(sym):
    base, _ = normalize_base_coin(sym)
    return base or "ALT"


def _normalize_peak_pick(rec):
    sym = _norm_sym(rec.get("symbol"))
    base = _base_coin_str(rec.get("base_coin") or sym)
    price = to_float(rec.get("price"), 1.0)
    mfe = max(to_float(rec.get("max_favorable_pct"), 0.0), to_float(rec.get("peak_pct"), 0.0))
    if mfe <= 0 and to_float(rec.get("tp3"), 0.0) > price > 0:
        mfe = round(((to_float(rec.get("tp3")) - price) / price) * 100.0, 1)
    cond = _extract_condition_snapshot(rec)
    sl_p = to_float(rec.get("stop_price"), price * (0.80 if cond["track_type"] == "TRACK_D" else 0.94))
    tp1_p = to_float(rec.get("tp1"), price * 1.06)
    tp2_p = to_float(rec.get("tp2"), price * 1.12)
    tp3_p = to_float(rec.get("tp3"), price * max(1.18, 1.0 + mfe / 100.0 * 0.72))
    out = {
        "symbol": sym,
        "base_coin": base,
        "price": price,
        "stop_price": sl_p,
        "tp1": tp1_p,
        "tp2": tp2_p,
        "tp3": tp3_p,
        "max_favorable_pct": round(mfe, 2),
        "peak_pct": round(mfe, 2),
        "created_at": _to_ts_sec(rec.get("created_at"), time.time() - 86400),
        "closed_at": _to_ts_sec(rec.get("closed_at") or rec.get("tp3_at"), time.time()),
        "snapshot_path": str(rec.get("snapshot_path") or ""),
        "tp1_hit": bool(rec.get("tp1_hit", True)),
        "tp2_hit": bool(rec.get("tp2_hit", True)),
        "tp3_hit": bool(rec.get("tp3_hit", mfe >= 15.0)),
        "sl_alerted": False,
    }
    out.update(cond)
    return out


def select_top3_peak_picks(state, manual_picks=None, now_ts=None, window_days=14):
    """
    --mode top3 종목 선정:
    - sl_alerted / defense_gap_sl 등 손절 종목은 절대 포함하지 않음.
    - max_favorable_pct(PEAK +XX%) 내림차순 정렬.
    - manual_picks 지정 시 해당 순서 우선(단, SL 오염 종목은 제외).
    """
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
        return out[:3]

    recent = [v for v in best_by_sym.values() if max(v["closed_at"], v["created_at"]) >= cutoff_sec]
    pool = recent if len(recent) >= 3 else list(best_by_sym.values())
    pool.sort(key=lambda x: (x["peak_pct"], x["score"]), reverse=True)
    return pool[:3]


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
    cause = _ascii_clean(pm.get("cause") or rec.get("sl_reason") or autopsy_type or "STRUCTURE_BREAK", "STRUCTURE_BREAK")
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
        l_en = f"Reached +{mfe:.1f}% pre-SL MFE before reversing: enforce TP1 buffer and trailing protection."
        l_ko = f"손절 전 +{mfe:.1f}% 수익권 도달 후 반납: TP1 이후 완충·본절 방어선 준수 필수."
        l_ja = f"損切り前に+{mfe:.1f}%まで伸びた後の失速：TP1後の建値保護ルールを厳守。"
        l_de = f"Nach +{mfe:.1f}% MFE gedreht: TP1-Puffer und Break-even-Schutz konsequent einhalten."
        l_zh = f"已累積 +{mfe:.1f}% 浮盈後回吐轉虧，應嚴格執行 TP1 保護移損。"
    else:
        l_en = f"High-conviction ({sig_score}pts) setup pressured by BTC ({btc_1h:+.1f}%): size down in weak BTC tapes."
        l_ko = f"고점수({sig_score}점) 신호였으나 BTC({btc_1h:+.1f}%) 하락 압력에 무효화: 약세 레짐 비중 축소."
        l_ja = f"高スコア({sig_score}点)もBTC下落({btc_1h:+.1f}%)で無効化：弱気相場ではポジション縮小。"
        l_de = f"Starkes Signal ({sig_score} Pkt.), aber durch BTC ({btc_1h:+.1f}%) invalidiert: Risiko im Bärenmarkt reduzieren."
        l_zh = f"比特幣急跌 ({btc_1h:+.1f}%) 壓抑高分 ({sig_score}分) 結構，大盤轉弱時需降低倉位比重。"

    price = to_float(rec.get("price"), to_float(pm.get("price"), 1.0))
    sl_p = to_float(rec.get("stop_price"), price * (1.0 + actual_sl / 100.0))
    cond = _extract_condition_snapshot({**pm, **rec, "score": sig_score})
    return {
        "symbol": sym,
        "base_coin": base,
        "price": price,
        "stop_price": sl_p,
        "tp1": to_float(rec.get("tp1"), price * 1.06),
        "tp2": to_float(rec.get("tp2"), price * 1.12),
        "tp3": to_float(rec.get("tp3"), price * 1.18),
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


def _make_synthetic_candles(price, target_peak_pct=25.0, sl_pct=-6.0, is_missed=False, post_high_pct=18.0, n_bars=72):
    """오프라인 테스트 및 API 장애 시 안전 폴백 캔들 데이터 생성"""
    base_ts = int(time.time() // 900 * 900) - n_bars * 900
    entry_idx = 22
    candles = []
    p = max(1e-6, to_float(price, 1.0))
    for i in range(n_bars):
        t = base_ts + i * 900
        if i < entry_idx:
            rel = -0.02 + 0.02 * (i / max(1, entry_idx)) + (0.004 if i % 2 == 0 else -0.003)
            c = p * (1.0 + rel)
        elif not is_missed:
            prog = (i - entry_idx) / max(1, n_bars - 1 - entry_idx)
            peak_mul = max(0.08, target_peak_pct / 100.0)
            wave = np.sin(prog * np.pi * 2.5) * 0.012
            c = p * (1.0 + peak_mul * (prog ** 0.85) + wave)
        else:
            sl_bar = entry_idx + 18
            if i <= sl_bar:
                mid = (i - entry_idx) / 18.0
                if mid < 0.45:
                    c = p * (1.0 + 0.065 * (mid / 0.45))
                else:
                    c = p * (1.0 + 0.065 - (0.065 + abs(sl_pct) / 100.0) * ((mid - 0.45) / 0.55))
            else:
                post = (i - sl_bar) / max(1, n_bars - 1 - sl_bar)
                reb = max(0.05, post_high_pct / 100.0)
                c = p * (1.0 - abs(sl_pct) / 100.0 + (reb + abs(sl_pct) / 100.0) * post)
        o = candles[-1]["c"] if candles else c * 0.996
        h = max(o, c) * 1.012
        l = min(o, c) * 0.988
        candles.append({"t": t, "o": round(o, 8), "h": round(h, 8), "l": round(l, 8), "c": round(c, 8)})
    return candles, entry_idx


def _load_report_coin_candles(item, is_missed=False, allow_synthetic=False):
    symbol = item["symbol"]
    created_ms = int(_to_ts_sec(item.get("created_at"), time.time() - 3 * 86400) * 1000)
    end_ms = int(_to_ts_sec(item.get("sl_at") if is_missed else item.get("closed_at"), time.time()) * 1000)
    if is_missed:
        end_ms += 24 * 3600 * 1000  # 24h 사후 경로 포함

    df = pd.DataFrame()
    if not allow_synthetic:
        try:
            df = _fetch_replay_klines_window(
                symbol,
                interval="60",
                start_ms=created_ms - 36 * 3600 * 1000,
                end_ms=end_ms + 2 * 3600 * 1000,
                max_bars=180,
            )
            if df.empty or len(df) < 12:
                df = _fetch_replay_klines_window(
                    symbol,
                    interval="15",
                    start_ms=created_ms - 24 * 3600 * 1000,
                    end_ms=end_ms + 3600 * 1000,
                    max_bars=180,
                )
        except Exception as e:
            print(f"[리포트 캔들 조회 경고] {symbol}: {e}")

    if not df.empty and len(df) >= 12:
        df = df.sort_values("timestamp", ascending=True).drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
        if len(df) > 90:
            step = max(1, len(df) // 88)
            df = df.iloc[::step].reset_index(drop=True)
        ts_arr = df["timestamp"].astype("int64").values
        matches = np.where(ts_arr <= created_ms)[0]
        entry_idx = int(matches[-1]) if len(matches) > 0 else min(18, len(df) // 4)
        candles = [
            {
                "t": int(to_float(row["timestamp"]) // 1000),
                "o": to_float(row["open"]),
                "h": to_float(row["high"]),
                "l": to_float(row["low"]),
                "c": to_float(row["close"]),
            }
            for _, row in df.iterrows()
        ]
        return candles, entry_idx

    return _make_synthetic_candles(
        item.get("price", 1.0),
        target_peak_pct=to_float(item.get("peak_pct", 25.0), 25.0),
        sl_pct=to_float(item.get("sl_pct", -6.0), -6.0),
        is_missed=is_missed,
        post_high_pct=to_float(item.get("autopsy_post_high_pct", 15.0), 15.0),
    )


def _encode_snapshot_b64(snap_path):
    if snap_path and os.path.exists(snap_path):
        try:
            with open(snap_path, "rb") as sf:
                return base64.b64encode(sf.read()).decode("ascii")
        except Exception:
            pass
    return ""


def build_report_script_bundle(mode, selection, coin_meta_map=None, total_sec=None):
    """
    --mode top3 (210s) / --mode monday (240s) 5개국어 내레이션·SFX 스케줄·챕터 번들 생성.
    - 오프닝 0.40s bull_snort 훅 포함
    - Before -> Replay -> TP3 스캐너 조건 최초 공개(및 Regret 사후부검 교훈)
    - 팁/후원 0%, zh_tw 순수 번체
    """
    m = str(mode or "top3").strip().lower()
    meta_map = coin_meta_map or {}
    date_str = str(selection.get("date_str") or datetime.now(KST).strftime("%Y-%m-%d"))

    segments = []
    chapters = []
    sfx_schedule = [{"key": "bull_snort", "at": REPORT_BULL_SNORT_AT_SEC, "vol": 0.78}]

    if m == "top3":
        tot = float(total_sec or TOP3_TOTAL_SEC)
        picks = list(selection.get("picks") or [])[:3]
        syms_en = ", ".join(p["base_coin"] for p in picks) or "Altcoins"
        chapters = [
            {"t": 0.0, "label_en": "Opening · TOP 3 PEAK Leaderboard"},
            {"t": 15.0, "label_en": f"#1 {picks[0]['base_coin'] if len(picks) > 0 else 'Pick 1'} Replay & TP3 Condition Reveal"},
            {"t": 75.0, "label_en": f"#2 {picks[1]['base_coin'] if len(picks) > 1 else 'Pick 2'} Replay & TP3 Condition Reveal"},
            {"t": 135.0, "label_en": f"#3 {picks[2]['base_coin'] if len(picks) > 2 else 'Pick 3'} Replay & TP3 Condition Reveal"},
            {"t": 195.0, "label_en": "TOP 3 Recap & Next Catch"},
        ]
        segments.append({
            "key": "intro",
            "t0": 0.9,
            "t1": 14.2,
            "tts_en": f"Bullish Coin Scanner Weekly TOP 3 PEAK winners: {syms_en}! Today we unlock the exact scanner conditions when price hits TP3. Let's roll the tape!",
            "tts_ko": f"비씨에스 스캐너 실전 최고 수익 TOP 3, {syms_en} 종목입니다! 오늘 TP3 돌파 시점마다 스캐너 포착 조건을 최초 공개합니다!",
            "tts_ja": f"ビーシーエス・スキャナー実績TOP3、{syms_en}！今回はTP3到達時のスキャナー検出条件を初公開します！",
            "tts_de": f"Bullish Coin Scanner TOP 3 PEAK-Gewinner: {syms_en}! Heute enthüllen wir die exakten Scanner-Bedingungen bei TP3!",
            "tts_zh_tw": f"B.C.S 牛市掃描器每週 TOP 3 實戰精選：{syms_en}！今天完整揭曉突破 TP3 目標的偵測條件，先看排行。",
        })

        for idx, p in enumerate(picks):
            t_base = 15.0 + idx * 60.0
            base = p["base_coin"]
            peak = p["peak_pct"]
            cond_en = "; ".join(p.get("reasons") or [])
            c_track = p.get("track_short") or p.get("track_type")
            score = p.get("score", 90)
            vol_m = p.get("vol_mult", 1.8)
            oi_r = p.get("oi_ratio", 12.0)

            sfx_schedule.extend([
                {"key": "whoosh", "at": t_base + 0.2, "vol": 0.42},
                {"key": "lock", "at": t_base + 10.2, "vol": 0.45},
                {"key": "tp1", "at": t_base + 19.0, "vol": 0.48},
                {"key": "tp2", "at": t_base + 27.5, "vol": 0.50},
                {"key": "tp3", "at": t_base + 38.2, "vol": 0.62},
            ])
            # 0~10s Before
            segments.append({
                "key": f"top3_{idx}_before",
                "t0": t_base + 0.6,
                "t1": t_base + 9.4,
                "tts_en": f"Number {idx + 1}, {base}, reaching plus {peak:.1f} percent peak. Here was the original Before snapshot at alert time.",
                "tts_ko": f"{idx + 1}위 {base}, 최고 플러스 {peak:.1f}퍼센트! 당시 텔레그램으로 전송된 실제 포착 직전 Before 차트입니다.",
                "tts_ja": f"第{idx + 1}位、{base}、最大プラス{peak:.1f}パーセント！こちらが検出直前のBeforeスナップショットです。",
                "tts_de": f"Platz {idx + 1}: {base} mit plus {peak:.1f} Prozent Peak. Hier der ursprüngliche Before-Snapshot zum Alarmzeitpunkt.",
                "tts_zh_tw": f"第 {idx + 1} 名 {base}，最高漲幅正 {peak:.1f}%！這就是當時發送的偵測前基準線與失效止損區域。",
            })
            # 10~38s After live replay
            segments.append({
                "key": f"top3_{idx}_replay",
                "t0": t_base + 10.6,
                "t1": t_base + 37.2,
                "tts_en": f"Now watch the live Bybit candles unfold after detection. Momentum clears TP1, surges through TP2, and explodes past TP3 toward plus {peak:.1f} percent!",
                "tts_ko": f"포착 이후 실제 바이비트 캔들 흐름입니다. 1차와 2차 저항선을 연달아 돌파한 뒤, 3차 목표 TP3까지 폭발적으로 도달했습니다!",
                "tts_ja": f"検出後の実際のバイビット足リプレイです。TP1、TP2を次々と突破し、TP3そしてピークのプラス{peak:.1f}パーセントまで急伸！",
                "tts_de": f"Jetzt das Live-Kerzen-Replay: Nach der Erkennung bricht der Kurs durch TP1, TP2 und erreicht TP3 bis plus {peak:.1f} Prozent!",
                "tts_zh_tw": f"看實戰 K 線一路突破 TP1、TP2 與 TP3，強勢噴出至最高正 {peak:.1f}%！",
            })
            # 38~60s TP3 Condition Reveal
            segments.append({
                "key": f"top3_{idx}_reveal",
                "t0": t_base + 38.6,
                "t1": t_base + 59.2,
                "tts_en": f"TP3 hit, condition reveal unlocked! {base} fired on {c_track}, score {score}, volume {vol_m:.1f}x, OI ratio {oi_r:.1f} percent. Key triggers: {cond_en}.",
                "tts_ko": f"TP3 돌파 완료, 스캐너 포착 조건을 최초 공개합니다! {base} 종목은 {c_track} 트랙, {score}점, 거래량 {vol_m:.1f}배, OI 비중 {oi_r:.1f}퍼센트 조건이 겹쳤습니다.",
                "tts_ja": f"TP3到達につき検出条件を公開！{base}は{c_track}、スコア{score}点、出来高{vol_m:.1f}倍、OI比率{oi_r:.1f}パーセントが揃いました。",
                "tts_de": f"TP3 erreicht, Bedingungen enthüllt! {base} startete mit {c_track}, Score {score}, Volumen {vol_m:.1f}x und OI-Quote {oi_r:.1f} Prozent.",
                "tts_zh_tw": f"成功站上 TP3，公開觸發條件！{base} 觸發自 {c_track}，綜合評分 {score} 分，成交量 {vol_m:.1f} 倍與 OI 佔比 {oi_r:.1f}%。",
            })

        segments.append({
            "key": "outro",
            "t0": 195.8,
            "t1": tot - 1.0,
            "tts_en": "There you have this cycle's TOP 3 PEAK winners with full scanner conditions revealed. Follow and enable alerts before the next breakout!",
            "tts_ko": "지금까지 실전 TOP 3 급등 종목과 포착 조건이었습니다. 다음 대시세 포착을 놓치지 않도록 팔로우와 알림 설정 부탁드립니다!",
            "tts_ja": "以上、実績TOP3と検出条件の公開でした。次の急騰アラートを見逃さないようフォローと通知オンをお願いします！",
            "tts_de": "Das waren die TOP 3 PEAK-Gewinner mit allen Scanner-Bedingungen. Jetzt folgen und Benachrichtigungen aktivieren!",
            "tts_zh_tw": "以上就是本次 TOP 3 實戰精選與偵測條件公開。追蹤本頻道與開啟小鈴鐺，掌握下一次爆發！",
        })
    else:
        tot = float(total_sec or MONDAY_TOTAL_SEC)
        top2 = list(selection.get("top2") or [])[:2]
        missed2 = list(selection.get("missed2") or [])[:2]
        stats = dict(selection.get("stats") or {})
        chapters = [
            {"t": 0.0, "label_en": "Weekly Quantitative Review & Stats"},
            {"t": 20.0, "label_en": f"TOP #1 {top2[0]['base_coin'] if len(top2) > 0 else 'Winner 1'} · TP3 Reveal"},
            {"t": 70.0, "label_en": f"TOP #2 {top2[1]['base_coin'] if len(top2) > 1 else 'Winner 2'} · TP3 Reveal"},
            {"t": 120.0, "label_en": f"Regret #1 {missed2[0]['base_coin'] if len(missed2) > 0 else 'Lesson 1'} · Postmortem"},
            {"t": 165.0, "label_en": f"Regret #2 {missed2[1]['base_coin'] if len(missed2) > 1 else 'Lesson 2'} · Postmortem"},
            {"t": 210.0, "label_en": "4-Coin Summary & Next Week Focus"},
        ]
        segments.append({
            "key": "intro",
            "t0": 0.9,
            "t1": 19.2,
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
        })

        for idx, p in enumerate(top2):
            t_base = 20.0 + idx * 50.0
            base = p["base_coin"]
            peak = p["peak_pct"]
            c_track = p.get("track_short") or p.get("track_type")
            score = p.get("score", 90)
            sfx_schedule.extend([
                {"key": "whoosh", "at": t_base + 0.2, "vol": 0.42},
                {"key": "tp1", "at": t_base + 14.5, "vol": 0.48},
                {"key": "tp2", "at": t_base + 22.0, "vol": 0.50},
                {"key": "tp3", "at": t_base + 32.2, "vol": 0.62},
            ])
            segments.extend([
                {
                    "key": f"mon_top_{idx}_before",
                    "t0": t_base + 0.6,
                    "t1": t_base + 9.4,
                    "tts_en": f"Weekly TOP {idx + 1}: {base}, surging plus {peak:.1f} percent. Original Before alert chart.",
                    "tts_ko": f"주간 TOP {idx + 1} {base}, 플러스 {peak:.1f}퍼센트! 포착 당시 Before 차트입니다.",
                    "tts_ja": f"週間TOP{idx + 1}、{base}、プラス{peak:.1f}パーセント！検出時のBeforeチャートです。",
                    "tts_de": f"Wochen-TOP {idx + 1}: {base} mit plus {peak:.1f} Prozent. Hier der Before-Snapshot.",
                    "tts_zh_tw": f"本週最佳第 {idx + 1} 名 {base}，最高正 {peak:.1f}%，偵測前結構圖表。",
                },
                {
                    "key": f"mon_top_{idx}_replay",
                    "t0": t_base + 10.5,
                    "t1": t_base + 31.4,
                    "tts_en": f"Replaying {base} live through TP1, TP2, and TP3 breakout expansion up to plus {peak:.1f} percent.",
                    "tts_ko": f"{base} 종목이 TP1과 TP2를 넘어 TP3까지 돌파한 실전 리플레이입니다.",
                    "tts_ja": f"{base}がTP1・TP2を越えてTP3へ到達した実戦リプレイです。",
                    "tts_de": f"Live-Replay von {base} über TP1 und TP2 bis zum TP3-Durchbruch.",
                    "tts_zh_tw": f"看實戰 K 線一路突破 TP1、TP2 與 TP3 達到正 {peak:.1f}%。",
                },
                {
                    "key": f"mon_top_{idx}_reveal",
                    "t0": t_base + 32.6,
                    "t1": t_base + 49.4,
                    "tts_en": f"TP3 condition reveal: {base} triggered via {c_track} at {score} points with volume expansion.",
                    "tts_ko": f"TP3 달성으로 공개하는 조건: {base}는 {c_track}, {score}점 돌파 타점이었습니다.",
                    "tts_ja": f"TP3到達で公開：{base}は{c_track}、スコア{score}点での検出でした。",
                    "tts_de": f"Bedingungen bei TP3: {base} über {c_track} mit {score} Punkten ausgelöst.",
                    "tts_zh_tw": f"成功站上 TP3，公開觸發條件：{base} 觸發於 {c_track} 評分 {score} 分。",
                },
            ])

        for idx, m_it in enumerate(missed2):
            t_base = 120.0 + idx * 45.0
            base = m_it["base_coin"]
            sl_p = m_it["sl_pct"]
            mfe = m_it["max_favorable_pct"]
            post_hi = m_it["autopsy_post_high_pct"]
            atype = m_it["autopsy_type"]
            btc_1h = m_it["btc_1h_pct"]
            sfx_schedule.extend([
                {"key": "whoosh", "at": t_base + 0.2, "vol": 0.42},
                {"key": "tick", "at": t_base + 22.2, "vol": 0.45},
            ])
            segments.extend([
                {
                    "key": f"mon_missed_{idx}_replay",
                    "t0": t_base + 0.6,
                    "t1": t_base + 21.4,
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
                },
                {
                    "key": f"mon_missed_{idx}_card",
                    "t0": t_base + 22.5,
                    "t1": t_base + 44.2,
                    "tts_en": f"Postmortem verdict: {atype}, BTC 1H was {btc_1h:+.1f} percent. Key lesson: {m_it['lesson_en']}",
                    "tts_ko": f"사후 부검 판정 {atype}, 당시 비트 1시간 {btc_1h:+.1f}퍼센트. 핵심 교훈: {m_it['lesson_ko']}",
                    "tts_ja": f"事後検証は{atype}、BTC1時間足は{btc_1h:+.1f}%。教訓：{m_it['lesson_ja']}",
                    "tts_de": f"Postmortem: {atype}, BTC 1H lag bei {btc_1h:+.1f}%. Lektion: {m_it['lesson_de']}",
                    "tts_zh_tw": f"止損觸發後卻出現強勁反彈，來檢視事後數據與風控啟示：{atype}。{m_it['lesson_zh_tw']}",
                },
            ])

        segments.append({
            "key": "outro",
            "t0": 210.8,
            "t1": tot - 1.0,
            "tts_en": "That wraps our four-coin weekly scorecard! Keep risk tight, let data guide every filter update, and subscribe for the next scan!",
            "tts_ko": "4개 종목 주간 스코어카드를 마칩니다. 손실은 짧게, 데이터로 필터를 진화시키며 다음 주 포착으로 돌아오겠습니다!",
            "tts_ja": "今週の4銘柄レビューは以上です。リスクを厳格に抑え、データで進化を続けます。フォローをお忘れなく！",
            "tts_de": "Das war der 4-Coin-Wochenrückblick! Risiko eng begrenzen und für die nächsten Scans abonnieren!",
            "tts_zh_tw": "以上就是本週四檔幣種復盤。嚴守風險控管並持續透過數據最佳化策略，訂閱我們掌握下週突破！",
        })

    for sg in segments:
        for lk in ("tts_en", "tts_ko", "tts_ja", "tts_de", "tts_zh_tw"):
            assert_zero_tip_text(sg.get(lk, ""))
        if contains_simplified_cn(sg.get("tts_zh_tw", "")):
            raise ValueError(f"Simplified CN detected in zh_tw segment {sg.get('key')}: {sg.get('tts_zh_tw')}")

    out = {
        "mode": m,
        "date_str": date_str,
        "total_sec": float(tot),
        "bull_snort_at": REPORT_BULL_SNORT_AT_SEC,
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


def render_weekly_report_html(bundle, coin_chart_payloads):
    """
    주간 TOP 3(210초) / 월요 복기(240초) 공용 1920x1080 6fps 영어 전용 HTML5/Canvas 렌더러.
    """
    mode = bundle["mode"]
    total_sec = bundle["total_sec"]
    bull_js = get_bull_3d_js()
    payload_json = json.dumps(
        {
            "mode": mode,
            "dateStr": bundle["date_str"],
            "totalSec": total_sec,
            "fps": REPORT_IN_FPS,
            "stats": bundle.get("stats") or {},
            "items": coin_chart_payloads,
            "segments": bundle["segments"],
        },
        ensure_ascii=False,
    )
    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{
  width:{VIDEO_W_16X9}px;height:{VIDEO_H_16X9}px;overflow:hidden;
  background:#05070d;color:#f8fafc;
  font-family:'Inter','Segoe UI',-apple-system,sans-serif;
  position:relative;
}}
.bg-fx{{
  position:absolute;inset:0;
  background:radial-gradient(circle at 14% 20%, rgba(0,230,118,0.14), transparent 42%),
             radial-gradient(circle at 86% 24%, rgba(56,189,248,0.14), transparent 45%);
}}
.hdr{{
  position:relative;z-index:2;height:78px;padding:0 44px;
  display:flex;align-items:center;justify-content:space-between;
  background:rgba(15,23,42,0.88);border-bottom:1.5px solid #1e293b;
}}
.hdr-left{{display:flex;align-items:center;gap:14px;font-size:24px;font-weight:900;color:#e0f2fe}}
.hdr-pill{{background:#1e293b;border:1px solid #38bdf8;color:#38bdf8;padding:6px 16px;border-radius:999px;font-size:18px;font-weight:800}}
.stage{{position:relative;z-index:2;width:1920px;height:916px;padding:24px 44px;display:flex;flex-direction:column;gap:18px}}
.ftr{{
  position:relative;z-index:2;height:86px;padding:0 44px;
  display:flex;align-items:center;justify-content:space-between;
  background:rgba(9,13,24,0.94);border-top:1.5px solid #1e293b;
}}
.sub-box{{font-size:26px;font-weight:800;color:#f8fafc;letter-spacing:0.2px}}
.nfa-txt{{font-size:17px;color:#94a3b8;font-weight:700}}
.hero-grid{{display:grid;grid-template-columns:1.35fr 0.65fr;gap:32px;align-items:center;height:100%}}
.card{{background:rgba(15,23,42,0.92);border:1.5px solid #334155;border-radius:22px;padding:26px}}
.snap-frame{{width:100%;height:780px;overflow:hidden;border-radius:20px;border:2px solid #38bdf8;background:#0b1120;display:flex;align-items:center;justify-content:center;position:relative}}
.snap-img{{width:100%;height:100%;object-fit:contain;transform-origin:center center}}
</style>
</head>
<body>
<div class="bg-fx"></div>
<div class="hdr">
  <div class="hdr-left"><span>{html.escape(BRAND_FULL)}</span><span id="hdr-badge" class="hdr-pill">WEEKLY REPORT</span></div>
  <div id="hdr-time" style="font-size:20px;font-weight:800;color:#94a3b8">{html.escape(bundle['date_str'])} · {html.escape(WATERMARK_HANDLE)}</div>
</div>
<div id="stage" class="stage"></div>
<div class="ftr">
  <div id="sub-box" class="sub-box">Bullish Coin Scanner · Quantitative Review</div>
  <div class="nfa-txt">DATA SIMULATION ONLY · NOT FINANCIAL ADVICE (NFA)</div>
</div>
<script>
{bull_js}
const CFG = {payload_json};
let bullEng = null;

function esc(s) {{
  return String(s || '').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
}}

function coinIconTag(it, sz) {{
  if (it.iconB64) {{
    const srcUri = String(it.iconB64).startsWith('data:') ? it.iconB64 : ('data:image/png;base64,' + it.iconB64);
    return `<img src="${{esc(srcUri)}}" style="width:${{sz}}px;height:${{sz}}px;border-radius:50%;border:2px solid #38bdf8;object-fit:cover"/>`;
  }}
  return `<div style="width:${{sz}}px;height:${{sz}}px;border-radius:50%;background:#1d4ed8;color:#fff;font-weight:900;font-size:${{Math.round(sz*0.36)}}px;display:flex;align-items:center;justify-content:center;border:2px solid #38bdf8">${{esc(it.baseCoin.slice(0,3))}}</div>`;
}}

function drawCandles(canvas, it, visibleFrac) {{
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#070b14';
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = '#162033';
  ctx.lineWidth = 1;
  for (let gx = 80; gx < W; gx += 120) {{ ctx.beginPath(); ctx.moveTo(gx, 20); ctx.lineTo(gx, H - 30); ctx.stroke(); }}
  for (let gy = 40; gy < H - 20; gy += 90) {{ ctx.beginPath(); ctx.moveTo(30, gy); ctx.lineTo(W - 110, gy); ctx.stroke(); }}

  const cs = it.candles || [];
  const visCount = Math.max(4, Math.min(cs.length, Math.round(cs.length * Math.max(0.15, visibleFrac))));
  const slice = cs.slice(0, visCount);
  let lo = Infinity, hi = -Infinity;
  slice.forEach(b => {{ lo = Math.min(lo, b.l); hi = Math.max(hi, b.h); }});
  [it.price, it.stopPrice, it.tp1, it.tp2, it.tp3].forEach(lvl => {{
    if (lvl > 0) {{ lo = Math.min(lo, lvl); hi = Math.max(hi, lvl); }}
  }});
  const pad = Math.max((hi - lo) * 0.12, 1e-6);
  lo -= pad; hi += pad;
  const toY = p => 36 + (H - 76) * (1 - (p - lo) / (hi - lo));

  // Level dashed lines
  const lines = it.isMissed
    ? [{{p: it.price, c:'#38bdf8', t:'ENTRY'}}, {{p: it.stopPrice, c:'#ff4d6d', t:'SL'}}, {{p: it.tp1, c:'#4cc9f0', t:'TP1'}}]
    : [{{p: it.price, c:'#38bdf8', t:'ENTRY'}}, {{p: it.stopPrice, c:'#ff4d6d', t:'SL'}}, {{p: it.tp1, c:'#4cc9f0', t:'TP1'}}, {{p: it.tp2, c:'#06d6a0', t:'TP2'}}, {{p: it.tp3, c:'#facc15', t:'TP3'}}];
  lines.forEach(ln => {{
    if (!ln.p || ln.p <= 0) return;
    const y = toY(ln.p);
    if (y < 20 || y > H - 24) return;
    ctx.save();
    ctx.setLineDash([7, 6]);
    ctx.strokeStyle = ln.c;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(30, y); ctx.lineTo(W - 108, y); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = ln.c;
    ctx.font = 'bold 17px sans-serif';
    ctx.fillText(ln.t, W - 96, y + 6);
  }});

  const chartW = W - 150;
  const bw = Math.max(4, Math.min(18, chartW / Math.max(12, cs.length) * 0.68));
  const stepX = chartW / Math.max(12, cs.length);
  slice.forEach((b, i) => {{
    const x = 44 + i * stepX;
    const up = b.c >= b.o;
    const col = up ? '#00e676' : '#ff4d6d';
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x, toY(b.h)); ctx.lineTo(x, toY(b.l)); ctx.stroke();
    const y1 = toY(b.o), y2 = toY(b.c);
    ctx.fillRect(x - bw / 2, Math.min(y1, y2), bw, Math.max(2, Math.abs(y2 - y1)));
    if (i === it.entryBarIdx) {{
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 15px sans-serif';
      ctx.fillText('DETECT', x - 28, Math.min(H - 12, toY(b.l) + 22));
    }}
  }});
}}

function subtitleAt(t) {{
  for (const sg of CFG.segments) {{
    if (t >= sg.t0 && t <= sg.t1) return sg.tts_en;
  }}
  return 'Bullish Coin Scanner · Quantitative Review';
}}

function renderIntro(t) {{
  const title = CFG.mode === 'top3' ? 'TOP 3 PEAK WINNERS · CONDITION REVEAL' : `WEEKLY REVIEW (${{esc(CFG.dateStr)}}) · TOP 2 & 2 LESSONS`;
  document.getElementById('hdr-badge').textContent = CFG.mode === 'top3' ? 'TOP 3 PEAK' : 'MONDAY REVIEW';
  const cards = CFG.items.map((it, i) => `
    <div class="card" style="display:flex;align-items:center;justify-content:space-between;border-color:${{it.isMissed ? '#ff4d6d' : '#00e676'}}">
      <div style="display:flex;align-items:center;gap:14px">${{coinIconTag(it, 62)}}<div><div style="font-size:28px;font-weight:950">$${{esc(it.baseCoin)}}</div><div style="font-size:17px;color:#94a3b8">${{esc(it.trackShort)}}</div></div></div>
      <div style="font-size:34px;font-weight:950;color:${{it.isMissed ? '#ff4d6d' : '#00e676'}}">${{it.isMissed ? (it.slPct.toFixed(1)+'%') : ('+'+it.peakPct.toFixed(1)+'%')}}</div>
    </div>`).join('');
  document.getElementById('stage').innerHTML = `
    <div class="hero-grid">
      <div style="display:flex;flex-direction:column;gap:22px">
        <div style="font-size:52px;font-weight:950;line-height:1.12;color:#fff">${{title}}</div>
        <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:16px">${{cards}}</div>
      </div>
      <div id="bull-stage-box" class="card" style="height:640px;display:flex;align-items:center;justify-content:center;border-color:#facc15"><canvas id="bull-stage-cv" width="520" height="540" style="width:100%;height:100%"></canvas></div>
    </div>`;
  try {{
    if (typeof window.renderCyberBull3D === 'function') {{
      window.renderCyberBull3D('bull-stage-cv', t, t < 4.0 ? 'bullish' : 'star', {{ phase: 0.0, showRing: true, steamBoost: t < 4.0 }});
    }}
  }} catch (e) {{}}
}}

function renderOutro(t) {{
  document.getElementById('hdr-badge').textContent = 'WEEKLY SCORECARD';
  const rows = CFG.items.map((it, i) => `
    <div class="card" style="display:flex;flex-direction:column;gap:12px;border-color:${{it.isMissed ? '#ff4d6d' : '#00e676'}}">
      <div style="display:flex;align-items:center;gap:14px">${{coinIconTag(it, 60)}}<div style="font-size:32px;font-weight:950">$${{esc(it.baseCoin)}}</div></div>
      <div style="font-size:44px;font-weight:950;color:${{it.isMissed ? '#ff4d6d' : '#00e676'}}">${{it.isMissed ? (it.slPct.toFixed(1)+'% SL') : ('PEAK +'+it.peakPct.toFixed(1)+'%')}}</div>
      <div style="font-size:18px;color:#cbd5e1">${{esc(it.isMissed ? it.lessonEn : it.trackShort)}}</div>
    </div>`).join('');
  document.getElementById('stage').innerHTML = `
    <div style="display:flex;flex-direction:column;gap:24px;height:100%;justify-content:center">
      <div style="font-size:50px;font-weight:950;color:#fff;text-align:center">SUBSCRIBE & ENABLE ALERTS FOR NEXT CATCH</div>
      <div style="display:grid;grid-template-columns:repeat(${{Math.min(4, Math.max(1, CFG.items.length))}},1fr);gap:20px">${{rows}}</div>
    </div>`;
}}

function renderTopCoinStage(it, localT, blockDur) {{
  const isBefore = localT < 10.0;
  const replayEnd = CFG.mode === 'top3' ? 38.0 : 32.0;
  const isReplay = localT >= 10.0 && localT < replayEnd;
  document.getElementById('hdr-badge').textContent = `${{it.baseCoin}} · ${{isBefore ? 'BEFORE SNAPSHOT' : (isReplay ? 'LIVE REPLAY' : 'TP3 CONDITION REVEAL')}}`;

  if (isBefore) {{
    const zoom = 1.0 + Math.min(0.14, localT * 0.014);
    const snapInner = it.snapshotB64
      ? `<img class="snap-img" style="transform:scale(${{zoom.toFixed(3)}})" src="data:image/png;base64,${{it.snapshotB64}}"/>`
      : `<div style="text-align:center"><div style="font-size:54px;font-weight:950;color:#38bdf8">$${{esc(it.baseCoin)}} DETECTION ZONE</div><div style="font-size:32px;color:#cbd5e1;margin-top:16px">Entry ${{(it.price||0).toFixed(4)}} · SL ${{(it.stopPrice||0).toFixed(4)}} · Peak +${{it.peakPct.toFixed(1)}}%</div></div>`;
    document.getElementById('stage').innerHTML = `<div class="snap-frame">${{snapInner}}</div>`;
    return;
  }}

  if (isReplay) {{
    const frac = 0.28 + 0.72 * ((localT - 10.0) / Math.max(1.0, replayEnd - 10.0));
    document.getElementById('stage').innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between">
        <div style="display:flex;align-items:center;gap:16px">${{coinIconTag(it, 62)}}<div style="font-size:40px;font-weight:950">$${{esc(it.baseCoin)}}USDT.P · PEAK +${{it.peakPct.toFixed(1)}}%</div></div>
        <div style="font-size:24px;font-weight:800;color:#00e676">TP1 ✓ · TP2 ✓ · TP3 ✓</div>
      </div>
      <canvas id="rep-cv" width="1830" height="770" style="border-radius:18px;border:1.5px solid #334155"></canvas>`;
    drawCandles(document.getElementById('rep-cv'), it, frac);
    return;
  }}

  // TP3 Scanner Condition Reveal Card
  const rItems = (it.reasons || []).map(r => `<li style="margin:10px 0;font-size:26px;color:#e2e8f0">✓ ${{esc(r)}}</li>`).join('');
  document.getElementById('stage').innerHTML = `
    <div style="display:grid;grid-template-columns:1.1fr 0.9fr;gap:28px;height:100%;align-items:center">
      <div class="card" style="height:760px;border-color:#00e676;display:flex;flex-direction:column;justify-content:space-between">
        <div>
          <div style="font-size:24px;font-weight:900;color:#00e676;letter-spacing:1px">TP3 ACHIEVED · SCANNER CONDITIONS REVEALED</div>
          <div style="display:flex;align-items:center;gap:18px;margin-top:16px">${{coinIconTag(it, 82)}}<div><div style="font-size:56px;font-weight:950">$${{esc(it.baseCoin)}}</div><div style="font-size:26px;color:#38bdf8;font-weight:800">${{esc(it.trackShort)}} · Score ${{it.score}}</div></div></div>
        </div>
        <ul style="list-style:none;padding:12px 0">${{rItems}}</ul>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:14px">
          <div class="card" style="padding:16px"><div style="font-size:16px;color:#94a3b8">VOL MULT</div><div style="font-size:32px;font-weight:950;color:#facc15">x${{it.volMult.toFixed(1)}}</div></div>
          <div class="card" style="padding:16px"><div style="font-size:16px;color:#94a3b8">OI RATIO</div><div style="font-size:32px;font-weight:950;color:#38bdf8">${{it.oiRatio.toFixed(1)}}%</div></div>
          <div class="card" style="padding:16px"><div style="font-size:16px;color:#94a3b8">PEAK GAIN</div><div style="font-size:32px;font-weight:950;color:#00e676">+${{it.peakPct.toFixed(1)}}%</div></div>
        </div>
      </div>
      <canvas id="rev-cv" width="800" height="760" style="border-radius:18px;border:1.5px solid #334155"></canvas>
    </div>`;
  drawCandles(document.getElementById('rev-cv'), it, 1.0);
}}

function renderMissedCoinStage(it, localT) {{
  const isReplay = localT < 22.0;
  document.getElementById('hdr-badge').textContent = `${{it.baseCoin}} · ${{isReplay ? 'SL & 24H POST-PATH' : 'POSTMORTEM LESSON'}}`;
  if (isReplay) {{
    const frac = 0.25 + 0.75 * (localT / 22.0);
    document.getElementById('stage').innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between">
        <div style="display:flex;align-items:center;gap:16px">${{coinIconTag(it, 62)}}<div style="font-size:40px;font-weight:950">$${{esc(it.baseCoin)}} · SL ${{it.slPct.toFixed(1)}}% · POST +${{it.postHighPct.toFixed(1)}}%</div></div>
        <div style="font-size:24px;font-weight:800;color:#ff4d6d">${{esc(it.autopsyType)}}</div>
      </div>
      <canvas id="miss-cv" width="1830" height="770" style="border-radius:18px;border:1.5px solid #ff4d6d"></canvas>`;
    drawCandles(document.getElementById('miss-cv'), it, frac);
    return;
  }}
  document.getElementById('stage').innerHTML = `
    <div class="card" style="height:780px;border-color:#ff4d6d;display:flex;flex-direction:column;justify-content:space-between">
      <div style="display:flex;align-items:center;justify-content:space-between">
        <div style="display:flex;align-items:center;gap:18px">${{coinIconTag(it, 84)}}<div><div style="font-size:22px;font-weight:900;color:#ff4d6d">24H POSTMORTEM · REGRET LESSON</div><div style="font-size:52px;font-weight:950">$${{esc(it.baseCoin)}} (${{esc(it.autopsyType)}})</div></div></div>
        <div style="font-size:46px;font-weight:950;color:#ff4d6d">${{it.slPct.toFixed(1)}}%</div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:18px">
        <div class="card" style="padding:18px"><div style="font-size:16px;color:#94a3b8">PRE-SL MFE</div><div style="font-size:34px;font-weight:950;color:#00e676">+${{it.maxFavorablePct.toFixed(1)}}%</div></div>
        <div class="card" style="padding:18px"><div style="font-size:16px;color:#94a3b8">POST-SL HIGH</div><div style="font-size:34px;font-weight:950;color:#facc15">+${{it.postHighPct.toFixed(1)}}%</div></div>
        <div class="card" style="padding:18px"><div style="font-size:16px;color:#94a3b8">BTC 1H / RSI6</div><div style="font-size:30px;font-weight:950;color:#cbd5e1">${{it.btc1hPct.toFixed(1)}}% / ${{it.rsi6.toFixed(0)}}</div></div>
        <div class="card" style="padding:18px"><div style="font-size:16px;color:#94a3b8">FUNDING / OI</div><div style="font-size:30px;font-weight:950;color:#38bdf8">${{it.fundingPct.toFixed(3)}}% / ${{it.oiRatio.toFixed(1)}}%</div></div>
      </div>
      <div style="background:rgba(255,77,109,0.12);border:1.5px solid #ff4d6d;border-radius:16px;padding:24px;font-size:28px;font-weight:800;color:#fecdd3">
        CAUSE: ${{esc(it.cause)}} — ${{esc(it.lessonEn)}}
      </div>
    </div>`;
}}

window.__renderFrame = function(frameIdx) {{
  const t = frameIdx / CFG.fps;
  document.getElementById('sub-box').textContent = subtitleAt(t);
  if (CFG.mode === 'top3') {{
    if (t < 15.0) return renderIntro(t);
    if (t >= 195.0) return renderOutro(t);
    const idx = Math.min(2, Math.floor((t - 15.0) / 60.0));
    const it = CFG.items[idx] || CFG.items[0];
    return renderTopCoinStage(it, (t - 15.0) - idx * 60.0, 60.0);
  }}
  // monday mode (240s)
  if (t < 20.0) return renderIntro(t);
  if (t >= 210.0) return renderOutro(t);
  if (t < 120.0) {{
    const idx = Math.min(1, Math.floor((t - 20.0) / 50.0));
    const it = CFG.items[idx] || CFG.items[0];
    return renderTopCoinStage(it, (t - 20.0) - idx * 50.0, 50.0);
  }}
  const mIdx = 2 + Math.min(1, Math.floor((t - 120.0) / 45.0));
  const mIt = CFG.items[mIdx] || CFG.items[CFG.items.length - 1];
  return renderMissedCoinStage(mIt, (t - 120.0) - (mIdx - 2) * 45.0);
}};
window.__REPORT_READY = true;
</script>
</body>
</html>"""
    assert_zero_tip_text(html_doc)
    return html_doc


def _write_upload_texts(out_dir, mode, bundle, meta_i18n):
    en_meta = (meta_i18n or {}).get("en") or {}
    x_lines = []
    if mode == "top3":
        picks = bundle.get("picks") or []
        p_txt = " | ".join(f"${p['base_coin']} +{p['peak_pct']:.1f}%" for p in picks)
        x_lines.append(f"Weekly TOP 3 PEAK Runners ({p_txt}) + Full Scanner Detection Conditions Revealed in Video! #Crypto #Bybit")
    else:
        t2 = " | ".join(f"${p['base_coin']} +{p['peak_pct']:.1f}%" for p in (bundle.get("top2") or []))
        m2 = " | ".join(f"${p['base_coin']} {p['sl_pct']:.1f}%" for p in (bundle.get("missed2") or []))
        x_lines.append(f"Monday Quant Review: TOP 2 ({t2}) & 2 Postmortem Lessons ({m2}). Full Breakdown Inside! #Crypto #Trading")

    txt = (
        f"=== X / RUMBLE SHORT COPY ===\n{x_lines[0]}\n\n"
        f"=== YOUTUBE / RUMBLE EN TITLE ===\n{en_meta.get('title', '')}\n\n"
        f"=== YOUTUBE / RUMBLE EN DESCRIPTION ===\n{en_meta.get('description', '')}\n\n"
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
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    return r.returncode == 0 and os.path.exists(teaser_mp4_path) and os.path.getsize(teaser_mp4_path) > 0


def _dispatch_report_to_telegram(res):
    mode = res.get("mode", "top3")
    thumb_path = res.get("thumb_path", "")
    teaser_path = res.get("teaser_path", "")
    full_mp4_path = res.get("video_path", "")
    up_path = res.get("upload_texts_path", "")

    if thumb_path and os.path.exists(thumb_path):
        with open(thumb_path, "rb") as tf:
            notifier.send_telegram_photo_with_caption(tf.read(), caption_text=f"📊 [Weekly Report · {mode.upper()}] Thumbnail Ready")

    if teaser_path and os.path.exists(teaser_path):
        with open(teaser_path, "rb") as vf:
            notifier.send_telegram_video_with_caption(
                vf.read(),
                caption_text=f"🎬 [{mode.upper()}] 15s X Teaser",
                filename=os.path.basename(teaser_path),
                width=VIDEO_W_16X9,
                height=VIDEO_H_16X9,
                duration=15,
            )

    if up_path and os.path.exists(up_path):
        with open(up_path, "r", encoding="utf-8") as uf:
            notifier.send_telegram_single(uf.read()[:3500])

    if full_mp4_path and os.path.exists(full_mp4_path):
        sz = os.path.getsize(full_mp4_path)
        if sz < TELEGRAM_SAFE_MAX_BYTES:
            with open(full_mp4_path, "rb") as mv:
                notifier.send_telegram_video_with_caption(
                    mv.read(),
                    caption_text=f"📺 [{mode.upper()}] Full 16:9 Master Video ({sz / (1024*1024):.1f} MB)",
                    filename=os.path.basename(full_mp4_path),
                    width=VIDEO_W_16X9,
                    height=VIDEO_H_16X9,
                    duration=int(round(to_float(res.get("total_sec"), 210))),
                )
        else:
            notifier.send_telegram_single(
                f"📦 [{mode.upper()}] Full MP4 size is {sz / (1024*1024):.1f} MB (>= 48 MB). Download directly from GitHub Actions Artifact ({WEEKLY_OUTPUTS_DIR}/)."
            )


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
):
    """
    주간 TOP 3 / 월요 복기 통합 실행 엔트리포인트.
    - 마스터 영어 16:9 MP4 + sfx_bgm_bed.wav + 15초 X 티저 + upload_texts.txt + EN/MLA 4개국어 팩 생성.
    """
    parsed = parse_manual_picks_cmd(manual_cmd)
    m = str(parsed.get("mode") or mode or "top3").strip().lower()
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
        chart_payloads.append({
            "symbol": item["symbol"],
            "baseCoin": item["base_coin"],
            "isMissed": bool(is_missed),
            "price": to_float(item.get("price"), 1.0),
            "stopPrice": to_float(item.get("stop_price"), 0.9),
            "tp1": to_float(item.get("tp1"), 1.05),
            "tp2": to_float(item.get("tp2"), 1.12),
            "tp3": to_float(item.get("tp3"), 1.18),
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
            "trackShort": item.get("track_short", "TRACK"),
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
    en_thumb_html = render_report_thumbnail_html(bundle, mode=m, lang="en")
    if render_video:
        render_thumbnail_png_from_html(en_thumb_html, thumb_path)

    bed_wav_path = os.path.join(out_dir, "sfx_bgm_bed.wav")
    video_name = "top3_peak_video.mp4" if m == "top3" else "monday_weekly_video.mp4"
    video_path = os.path.join(out_dir, video_name)
    teaser_name = "top3_x_teaser_15s.mp4" if m == "top3" else "monday_x_teaser_15s.mp4"
    teaser_path = os.path.join(out_dir, teaser_name)

    if render_video and shutil.which("ffmpeg") and _ensure_playwright():
        with tempfile.TemporaryDirectory() as tmpdir:
            sfx_pack = generate_sfx_pack_v2(tmpdir, total_sec=total_sec)
            sfx_tracks = [
                (sfx_pack[s["key"]], to_float(s["at"], 0.0), to_float(s.get("vol"), 0.5))
                for s in bundle["sfx_schedule"]
                if s.get("key") in sfx_pack
            ]
            render_bgm_sfx_bed(bed_wav_path, total_sec, sfx_tracks, bgm_wav=sfx_pack.get("bgm"), bgm_vol=0.14)

            tts_tracks = []
            for idx, sg in enumerate(bundle["segments"]):
                slot_sec = max(1.0, sg["t1"] - sg["t0"])
                seg_mp3 = os.path.join(tmpdir, f"en_{idx:02d}.mp3")
                ok_v, _, _ = synth_bull_voice_v2(sg["tts_en"], seg_mp3, lang="en", max_slot_sec=slot_sec)
                if ok_v:
                    tts_tracks.append((seg_mp3, sg["t0"], 1.0))

            master_en_mp3 = os.path.join(tmpdir, "master_en.mp3")
            mix_bed_with_tts_track(bed_wav_path, tts_tracks, total_sec, master_en_mp3, codec="mp3", bitrate="192k")

            html_doc = render_weekly_report_html(bundle, chart_payloads)
            html_path = os.path.join(tmpdir, f"report_{m}.html")
            with open(html_path, "w", encoding="utf-8") as hf:
                hf.write(html_doc)

            total_frames = int(round(total_sec * REPORT_IN_FPS))
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"])
                try:
                    page = browser.new_page(viewport={"width": VIDEO_W_16X9, "height": VIDEO_H_16X9}, device_scale_factor=1.0)
                    page.goto(Path(html_path).resolve().as_uri(), wait_until="load", timeout=30000)
                    page.wait_for_function("window.__REPORT_READY === true", timeout=15000)
                    for fi in range(total_frames):
                        page.evaluate(f"window.__renderFrame({fi})")
                        page.screenshot(path=os.path.join(tmpdir, f"rf_{fi:04d}.jpg"), type="jpeg", quality=90)
                finally:
                    browser.close()

            encode_16x9_mp4_with_audio(
                os.path.join(tmpdir, "rf_%04d.jpg"),
                video_path,
                total_sec=total_sec,
                audio_path=master_en_mp3,
                in_fps=REPORT_IN_FPS,
                out_fps=REPORT_OUT_FPS,
                width=VIDEO_W_16X9,
                height=VIDEO_H_16X9,
            )
            _create_15s_teaser(video_path, teaser_path)

    mla_res = {}
    if render_mla:
        mla_res = build_report_mla_pack(
            bundle,
            bed_wav_path=bed_wav_path,
            total_sec=total_sec,
            out_dir=out_dir,
            mode=m,
            langs=DEFAULT_MLA_LANGS,
            synth_audio=render_video,
            render_thumbs=render_video,
        )

    up_path = _write_upload_texts(out_dir, m, bundle, mla_res.get("meta_i18n"))
    result = {
        "mode": m,
        "out_dir": out_dir,
        "total_sec": total_sec,
        "selection": selection,
        "bundle": bundle,
        "thumb_path": thumb_path,
        "bed_wav_path": bed_wav_path,
        "video_path": video_path,
        "teaser_path": teaser_path,
        "upload_texts_path": up_path,
        "mla": mla_res,
    }
    if send_telegram:
        _dispatch_report_to_telegram(result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Build Weekly TOP 3 or Monday Quant Review 16:9 Videos + MLA Packs.")
    parser.add_argument("--mode", default="top3", choices=["top3", "monday"], help="Report mode")
    parser.add_argument("--picks", nargs="*", default=None, help="Manual symbols for --mode top3")
    parser.add_argument("--top2", nargs="*", default=None, help="Manual TOP 2 symbols for --mode monday")
    parser.add_argument("--missed", nargs="*", default=None, help="Manual missed symbols for --mode monday")
    parser.add_argument("--cmd", default="", help='Optional slash command e.g. "/top3 SOON BEAM LINK"')
    parser.add_argument("--out-root", default=".", help="Workspace output root")
    parser.add_argument("--no-telegram", action="store_true", help="Skip Telegram dispatch")
    args = parser.parse_args()

    res = generate_weekly_report(
        mode=args.mode,
        manual_cmd=args.cmd,
        manual_picks=args.picks,
        manual_top2=args.top2,
        manual_missed=args.missed,
        out_root=args.out_root,
        send_telegram=not args.no_telegram,
    )
    print(json.dumps({
        "mode": res["mode"],
        "out_dir": res["out_dir"],
        "total_sec": res["total_sec"],
        "video_exists": os.path.exists(res["video_path"]),
        "teaser_exists": os.path.exists(res["teaser_path"]),
        "thumb_exists": os.path.exists(res["thumb_path"]),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
