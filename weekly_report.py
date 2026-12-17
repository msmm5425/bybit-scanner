import os, json, time, requests
import numpy as np
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import config as cfg
from config import (
    SHORT_STATE_FILE,
    LONGTERM_STATE_FILE,
    STATE_FILE,
    LEGACY_DUPLICATE_STATE_FILE,
    KST,
    FIXED_SL_PCT,
    LONGTERM_SL_PCT,
    ROUNDTRIP_FEE_SLIPPAGE_PCT,
    DNA_PROFILE_FILE,
    ANALYZER_HISTORY_FILE,
    POSTMORTEM_DB_FILE,
    to_float,
)
from api import (
    get_scanner_candidates,
    fetch_klines,
    is_stock_or_tradfi_symbol,
    clean_url,
)

try:
    import postmortem
except Exception:
    postmortem = None

SCHEME = "ht" + "tps://"
FEE_SLIPPAGE_PCT = 0.0
STATE_CANDIDATE_FILES = list(dict.fromkeys([
    SHORT_STATE_FILE, LONGTERM_STATE_FILE, STATE_FILE, LEGACY_DUPLICATE_STATE_FILE,
]))

LOCK_FLAGS = (
    "tp1_hit", "tp2_hit", "tp3_hit",
    "tp1_alerted", "tp2_alerted", "tp3_alerted",
    "tp1_be_armed", "long_stage1a_armed", "long_be_armed", "long_lock15_armed", "be_closed", "be_protected",
    "defense_gap_sl", "ratchet60_alerted", "ratchet100_alerted",
    "trailing_armed", "trailing_reduced_sl", "of_warn_alerted",
    "tp3_completed", "trailing_closed", "sl_alerted", "expired_closed", "closed_alerted",
)
TS_FIELDS = (
    "tp1_armed_ts_ms", "tp1_be_armed_ts_ms", "long_be_armed_ts_ms", "long_lock15_armed_ts_ms",
    "long_ratchet_armed_ts_ms", "tp2_armed_ts_ms", "tp3_armed_ts_ms",
    "trailing_armed_ts_ms", "last_closed_bar_ts_ms",
    "be_at", "tp3_at", "sl_at", "expired_at", "closed_at", "last_checked_ts",
)


def fmt_price(price):
    p = to_float(price, 0.0)
    if p <= 0:
        return "0.0000"
    return f"{p:,.2f}" if p >= 1000 else (f"{p:.3f}" if p >= 10 else (f"{p:.4f}" if p >= 1 else (f"{p:.5f}" if p >= 0.01 else f"{p:.6f}")))


def _merge_record_safe(prev_sv, sv):
    """단방향 안전 병합 — 최신 체결가·실현수익률·타임스탬프·플래그 유실 원천 차단"""
    cand = dict(prev_sv)
    for k, v in sv.items():
        if k in LOCK_FLAGS or k in TS_FIELDS or k in ("max_high_price", "max_favorable_pct", "exit_price", "realized_weighted_pct"):
            continue
        if v not in (None, "", [], {}) or k not in cand:
            cand[k] = v

    for fg in LOCK_FLAGS:
        if prev_sv.get(fg) or sv.get(fg):
            cand[fg] = True

    for tf in TS_FIELDS:
        m_ts = max(int(to_float(prev_sv.get(tf), 0)), int(to_float(sv.get(tf), 0)))
        if m_ts > 0:
            cand[tf] = m_ts

    cand["max_high_price"] = max(to_float(prev_sv.get("max_high_price")), to_float(sv.get("max_high_price")))
    cand["max_favorable_pct"] = max(to_float(prev_sv.get("max_favorable_pct")), to_float(sv.get("max_favorable_pct")))
    m_ch = max(to_float(prev_sv.get("trail_confirmed_high"), 0.0), to_float(sv.get("trail_confirmed_high"), 0.0))
    if m_ch > 0.0:
        cand["trail_confirmed_high"] = m_ch
    m_cs = max(to_float(prev_sv.get("trail_confirmed_stop"), 0.0), to_float(sv.get("trail_confirmed_stop"), 0.0))
    if m_cs > 0.0:
        cand["trail_confirmed_stop"] = m_cs

    prev_exit = to_float(prev_sv.get("exit_price"), 0.0)
    new_exit = to_float(sv.get("exit_price"), 0.0)
    if new_exit > 0 and prev_exit <= 0:
        cand["exit_price"] = new_exit
    elif prev_exit > 0 and new_exit <= 0:
        cand["exit_price"] = prev_exit
    elif new_exit > 0 and prev_exit > 0:
        prev_close_ts = max(int(to_float(prev_sv.get(tf), 0)) for tf in ("closed_at", "tp3_at", "be_at", "sl_at", "expired_at", "last_checked_ts"))
        new_close_ts = max(int(to_float(sv.get(tf), 0)) for tf in ("closed_at", "tp3_at", "be_at", "sl_at", "expired_at", "last_checked_ts"))
        cand["exit_price"] = new_exit if new_close_ts >= prev_close_ts else prev_exit

    prev_rw = to_float(prev_sv.get("realized_weighted_pct"), 0.0)
    new_rw = to_float(sv.get("realized_weighted_pct"), 0.0)
    if abs(new_rw) > 0 and abs(prev_rw) == 0:
        cand["realized_weighted_pct"] = new_rw
    elif abs(prev_rw) > 0 and abs(new_rw) == 0:
        cand["realized_weighted_pct"] = prev_rw
    elif abs(new_rw) > 0 and abs(prev_rw) > 0:
        prev_close_ts = max(int(to_float(prev_sv.get(tf), 0)) for tf in ("closed_at", "tp3_at", "be_at", "sl_at", "expired_at", "last_checked_ts"))
        new_close_ts = max(int(to_float(sv.get(tf), 0)) for tf in ("closed_at", "tp3_at", "be_at", "sl_at", "expired_at", "last_checked_ts"))
        cand["realized_weighted_pct"] = new_rw if new_close_ts >= prev_close_ts else prev_rw

    return cand


def calc_weighted_realized_pct(e, c):
    """실체결가(exit_price) 기준 실현 수익률 산출 (별도 비용 차감 없음)"""
    is_long = bool(e.get("is_long_term") or e.get("track_type") == "TRACK_D")
    entry_ref = max(to_float(e.get("entry_price")), 1e-8)
    saved_w = to_float(e.get("realized_weighted_pct"), 0.0)
    exit_p = to_float(e.get("exit_price"), 0.0)

    if c["sl"]:
        if saved_w < 0:
            return round(saved_w, 2)
        if exit_p > 0 and entry_ref > 0:
            return round((exit_p - entry_ref) / entry_ref * 100.0, 2)
        sl_base = float(int(round(to_float(e.get("sl_pct"), LONGTERM_SL_PCT if is_long else FIXED_SL_PCT))))
        return round(-sl_base, 2)

    if c["expired"]:
        if abs(saved_w) > 0:
            return round(saved_w, 2)
        if exit_p > 0 and entry_ref > 0:
            return round((exit_p - entry_ref) / entry_ref * 100.0, 2)
        return 0.0

    if abs(saved_w) > 0:
        return round(saved_w, 2)

    ct_u = str(e.get("close_type") or "").upper()
    is_simple_100 = (str(e.get("trailing_mode") or "").upper() == "SIMPLE_100") or ct_u.startswith("TRAILING_100_")
    if is_simple_100:
        if exit_p > 0 and entry_ref > 0:
            return round((exit_p - entry_ref) / entry_ref * 100.0, 2)
        return round(c["fav"], 2) if c["tp1"] else 0.0

    trail_drop = 12.0 if is_long else 5.5
    tps = e.get("tps") or []
    tp1_p = to_float(tps[0]) if (len(tps) > 0 and to_float(tps[0]) > entry_ref) else entry_ref * 1.08
    tp2_p = to_float(tps[1]) if (len(tps) > 1 and to_float(tps[1]) > entry_ref) else entry_ref * 1.15
    tp3_p = to_float(tps[2]) if (len(tps) > 2 and to_float(tps[2]) > entry_ref) else entry_ref * 1.22

    g1 = round((tp1_p - entry_ref) / entry_ref * 100.0, 1)
    g2 = round((tp2_p - entry_ref) / entry_ref * 100.0, 1)
    g3 = round((tp3_p - entry_ref) / entry_ref * 100.0, 1)

    if c["tp3"]:
        if c["trailing_closed"] and exit_p > 0:
            trail_exit_g = round((exit_p - entry_ref) / entry_ref * 100.0, 2)
            return round(g3 * 0.35 + trail_exit_g * 0.65, 2)
        trail_est_g = max(g2, round(c["fav"] - trail_drop, 1))
        return round(g3 * 0.35 + trail_est_g * 0.65, 2)

    if c["tp2"]:
        if c["trailing_closed"]:
            if exit_p > 0:
                return round((exit_p - entry_ref) / entry_ref * 100.0, 2)
            return round(g1, 2)
        return round(c["fav"], 2)

    if c["is_closed"] and exit_p > 0:
        return round((exit_p - entry_ref) / entry_ref * 100.0, 2)

    return round(c["fav"], 2) if c["tp1"] else 0.0


def load_merged_state_readonly():
    """완전 읽기 전용 상태 로드 (디스크 및 GitHub에 절대 쓰지 않음 · weekly_meta 보존)"""
    merged = {"tracked": {}, "alert_history": {}, "sl_history": {}, "signal_episodes": {}, "weekly_meta": {}}
    for path in STATE_CANDIDATE_FILES:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict):
                continue
            wm = d.get("weekly_meta")
            if isinstance(wm, dict):
                for wk, wv in wm.items():
                    if isinstance(wv, list):
                        prev_l = merged["weekly_meta"].get(wk) if isinstance(merged["weekly_meta"].get(wk), list) else []
                        merged["weekly_meta"][wk] = list(dict.fromkeys(list(prev_l) + list(wv)))
                    elif isinstance(wv, (int, float)):
                        merged["weekly_meta"][wk] = max(to_float(merged["weekly_meta"].get(wk), 0.0), float(wv))
                    elif wv:
                        merged["weekly_meta"][wk] = wv
            for k in ("tracked", "alert_history", "sl_history", "signal_episodes"):
                sub = d.get(k)
                if isinstance(sub, dict):
                    for sk, sv in sub.items():
                        sym_chk = sv.get("symbol", sk) if isinstance(sv, dict) else sk
                        if is_stock_or_tradfi_symbol(sym_chk):
                            continue
                        prev_sv = merged[k].get(sk)
                        if prev_sv is None:
                            merged[k][sk] = dict(sv) if isinstance(sv, dict) else sv
                        elif isinstance(sv, dict) and isinstance(prev_sv, dict):
                            merged[k][sk] = _merge_record_safe(prev_sv, sv)
        except Exception:
            pass
    return merged


def _load_dna_summary_line():
    if not os.path.exists(DNA_PROFILE_FILE):
        return ""
    try:
        with open(DNA_PROFILE_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return ""
        samples = raw.get("samples") or []
        af = raw.get("active_dna_formula") or {}
        rf = raw.get("regime_formulas") or {}
        ver = str(af.get("dna_version") or "v4_clean_launchpad")
        reg_tag = str(af.get("btc_regime") or "BEAR").upper()
        n_samp = int(to_float(af.get("sample_count"), 0))
        n_total = max(n_samp, len([s for s in samples if isinstance(s, dict)]))
        frz_tag = " · 🔒동결" if raw.get("frozen") else ""
        if af.get("enabled"):
            return (
                f"• 🧬 Top 5 정제 차트 DNA (Track H · {ver} · {reg_tag}{frz_tag}): "
                f"현재레짐 {n_samp}건 / 전체누적 {n_total}건(사각지대 {af.get('missed_count', 0)}건) | "
                f"주력 [{af.get('dominant_tag', '-')}] · 응축<={af.get('bb_width_max', 0)}% · "
                f"건조<={af.get('vol_dry_max', 0)} · 발사양봉>={af.get('launch_vol_min', 0)}x · "
                f"직전RSI {af.get('pre_rsi_min', 0)}~{af.get('pre_rsi_max', 0)}"
            )
        leg_f = rf.get("LEGACY_CLEAN") or rf.get("NEUTRAL_DNA") or {}
        if isinstance(leg_f, dict) and leg_f.get("enabled"):
            leg_n = int(to_float(leg_f.get("sample_count"), n_total))
            return (
                f"• 🧬 Top 5 정제 차트 DNA (Track H · {ver} · {reg_tag}→LEGACY 폴백{frz_tag}): "
                f"현재레짐 {n_samp}/5건 · 전체누적 {n_total}건(레거시 {leg_n}건 활성 | 주력 [{leg_f.get('dominant_tag', '-')}])"
            )
        return (
            f"• 🧬 Top 5 정제 차트 DNA (Track H · {ver} · {reg_tag}{frz_tag}): "
            f"현재레짐 {n_samp}/5건 · 전체누적 {n_total}건 (과열 표본 배제)"
        )
    except Exception:
        pass
    return ""


def _build_learning_readiness_line(now_ts=None):
    """자동학습 건강도 & 2027-01-01 동결 준비도 1줄 대시보드 생성."""
    cur_ts = int(now_ts if now_ts is not None else time.time())
    bear_n, bull_n = 0, 0
    bear_on, bull_on = False, False
    dna_frozen = False
    if os.path.exists(DNA_PROFILE_FILE):
        try:
            with open(DNA_PROFILE_FILE, "r", encoding="utf-8") as f:
                raw_dna = json.load(f)
            if isinstance(raw_dna, dict):
                dna_frozen = bool(raw_dna.get("frozen"))
                rf = raw_dna.get("regime_formulas") or {}
                bf = rf.get("BEAR_DNA") or {}
                uf = rf.get("BULL_DNA") or {}
                bear_n = int(to_float(bf.get("sample_count"), 0))
                bull_n = int(to_float(uf.get("sample_count"), 0))
                bear_on = bool(bf.get("enabled"))
                bull_on = bool(uf.get("enabled"))
        except Exception:
            pass

    tp1_val = float(getattr(cfg, "TP1_LEARNED_MIN_PCT", 7.5))
    tp_frozen = False
    if os.path.exists(ANALYZER_HISTORY_FILE):
        try:
            with open(ANALYZER_HISTORY_FILE, "r", encoding="utf-8") as f:
                raw_hist = json.load(f)
            if isinstance(raw_hist, dict):
                tp_frozen = bool(raw_hist.get("frozen"))
                ltp = raw_hist.get("dynamic_tp_tuning") or raw_hist.get("learned_tp_params") or {}
                if isinstance(ltp, dict) and ltp.get("tp1_min_pct") is not None:
                    tp1_val = max(tp1_val, round(to_float(ltp.get("tp1_min_pct"), tp1_val), 1))
        except Exception:
            pass

    pm_w, pm_l, pm_tox = 0, 0, 0
    pm_frozen = False
    if os.path.exists(POSTMORTEM_DB_FILE):
        try:
            with open(POSTMORTEM_DB_FILE, "r", encoding="utf-8") as f:
                raw_pm = json.load(f)
            if isinstance(raw_pm, dict):
                pm_frozen = bool(raw_pm.get("frozen"))
                eng_v = getattr(postmortem, "ENGINE_VER", "v4") if postmortem is not None else "v4"
                if pm_frozen and isinstance(raw_pm.get("frozen_snapshot"), dict):
                    snap = raw_pm["frozen_snapshot"]
                    pm_w = int(to_float(snap.get("window_wins"), 0))
                    pm_l = int(to_float(snap.get("window_losses"), 0))
                    pm_tox = len(snap.get("toxic_patterns") or {})
                else:
                    win_sec = int(getattr(postmortem, "ACTIVE_LEARNING_WINDOW_SEC", 14 * 86400)) if postmortem is not None else (14 * 86400)
                    r_v4 = [
                        r for r in (raw_pm.get("records") or [])
                        if isinstance(r, dict) and r.get("engine_ver") == eng_v and (cur_ts - int(to_float(r.get("sl_at"), 0))) <= win_sec
                    ]
                    w_v4 = [
                        w for w in (raw_pm.get("wins") or [])
                        if isinstance(w, dict) and w.get("engine_ver") == eng_v and (cur_ts - int(to_float(w.get("win_at"), 0))) <= win_sec
                    ]
                    pm_w, pm_l = len(w_v4), len(r_v4)
                    if postmortem is not None and hasattr(postmortem, "_compute_toxic_patterns"):
                        pm_tox = len(postmortem._compute_toxic_patterns(r_v4, w_v4, cur_ts, db_updated_at=-1) or {})
        except Exception:
            pass

    is_frz_now = bool(cfg.is_auto_learning_frozen(cur_ts))
    if is_frz_now:
        all_sealed = dna_frozen and tp_frozen and pm_frozen
        mode_lbl = "🔒 동결 완료 (규칙 고정 · 시총캐시 단독 갱신)" if all_sealed else "🔒 동결 활성 (스냅샷 봉인 진행)"
    else:
        rem_days = max(0, int((int(getattr(cfg, "AUTO_LEARNING_FREEZE_TS", 1798729200)) - cur_ts) // 86400))
        ready_tag = "준비완료" if (bear_on and bull_on) else "표본보강중"
        mode_lbl = f"🟢 학습 중 (1/1 자동동결 D-{rem_days} · {ready_tag})"

    b_tag = "활성" if bear_on else "대기"
    u_tag = "활성" if bull_on else "대기"
    return (
        f"• 🧠 [자동학습 건강도 & 1/1 동결 준비도]: "
        f"BEAR_DNA {bear_n}건({b_tag}) / BULL_DNA {bull_n}건({u_tag}) | "
        f"오답 v4 {pm_w}승 {pm_l}패(독성 {pm_tox}건) | 백업 TP1 +{tp1_val:.1f}% | {mode_lbl}"
    )


def _backfill_single_ep(ep_k, e):
    sym = str(e.get("symbol", "")).upper()
    entry_p = to_float(e.get("entry_price"))
    c_at = int(to_float(e.get("created_at"), 0))
    if not sym or entry_p <= 0 or c_at <= 0:
        return ep_k, e
    df_15m = fetch_klines(sym, "15", limit=192)
    if df_15m is not None and not df_15m.empty and "timestamp" in df_15m.columns:
        post_df = df_15m[df_15m["timestamp"] >= (c_at * 1000)]
        if not post_df.empty:
            h_max = to_float(post_df["high"].max(), entry_p)
            if 0.40 <= (h_max / entry_p) <= 15.0 and h_max > to_float(e.get("max_high_price"), entry_p):
                e["max_high_price"] = h_max
                e["max_favorable_pct"] = round((h_max - entry_p) / entry_p * 100.0, 2)
    return ep_k, e


def backfill_in_memory_only(episodes, now_ts):
    """리포트 MFE 표시 정확도용 메모리 내 최고가 보정 (파일 쓰기·승패 플래그 변조 없음)"""
    to_bf = []
    for ep_k, e in list(episodes.items()):
        if not isinstance(e, dict):
            continue
        sym = str(e.get("symbol", "")).upper()
        if is_stock_or_tradfi_symbol(sym):
            del episodes[ep_k]
            continue
        entry_p = to_float(e.get("entry_price"))
        c_at = int(to_float(e.get("created_at"), 0))
        fav = to_float(e.get("max_favorable_pct"))
        if (
            sym
            and entry_p > 0
            and c_at > 0
            and (now_ts - c_at) <= 172800
            and fav < 19.5
            and not e.get("sl_alerted")
            and not e.get("closed_alerted")
        ):
            to_bf.append((ep_k, e))

    if to_bf:
        to_bf.sort(key=lambda kv: int(to_float(kv[1].get("created_at"), 0)), reverse=True)
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_backfill_single_ep, k, v) for k, v in to_bf[:20]]
            for fut in as_completed(futs):
                try:
                    k, v = fut.result()
                    episodes[k] = v
                except Exception:
                    pass


def classify_episode_by_actual_flags(e):
    """실제 체결 플래그·실현 수익률 최우선 분류 + 마감/실시간 활성 포지션 정확 분리"""
    fav = to_float(e.get("max_favorable_pct"))
    entry_p = to_float(e.get("entry_price"))
    max_h = to_float(e.get("max_high_price"))
    if entry_p > 0 and max_h > entry_p:
        fav = max(fav, round((max_h - entry_p) / entry_p * 100.0, 2))
    tps = e.get("tps") or []
    tp1_req = ((to_float(tps[0]) - entry_p) / entry_p * 100.0 - 0.3) if (len(tps) > 0 and entry_p > 0 and to_float(tps[0]) > entry_p) else 6.8

    ct = str(e.get("close_type") or "")
    exit_p = to_float(e.get("exit_price"), 0.0)
    rw = to_float(e.get("realized_weighted_pct"), 0.0)
    has_closed_flag = bool(
        e.get("sl_alerted")
        or e.get("defense_gap_sl")
        or e.get("expired_closed")
        or e.get("be_closed")
        or e.get("be_protected")
        or e.get("tp3_completed")
        or e.get("trailing_closed")
        or e.get("closed_alerted")
    )
    eff_rw = rw
    if eff_rw == 0.0 and has_closed_flag and exit_p > 0 and entry_p > 0:
        eff_rw = round((exit_p - entry_p) / entry_p * 100.0, 2)

    is_sl = bool(
        e.get("sl_alerted")
        or e.get("defense_gap_sl")
        or e.get("trailing_reduced_sl")
        or ct in ("DEFENSE_GAP_SL", "TRAILING_100_REDUCED_SL")
        or (has_closed_flag and eff_rw < -0.5)
    )
    is_expired = (not is_sl) and bool(e.get("expired_closed"))
    is_be = (not is_sl) and (not is_expired) and (
        ct in ("BE_PROTECTED", "TRAILING_100_BE")
        or (bool(e.get("be_closed") or e.get("be_protected")) and eff_rw <= 0.0)
        or (has_closed_flag and (-0.5 <= eff_rw < 0.0))
    )
    tp3 = (not is_sl) and bool(e.get("tp3_hit") or e.get("tp3_alerted"))
    tp2 = (not is_sl) and (tp3 or bool(e.get("tp2_hit") or e.get("tp2_alerted")))
    tp1 = tp2 or bool(e.get("tp1_hit") or e.get("tp1_alerted")) or (fav >= max(6.5, tp1_req))

    has_explicit_nonpos_rw = bool(
        has_closed_flag
        and (("realized_weighted_pct" in e) or exit_p > 0)
        and eff_rw <= 0.0
    )
    realized_saved = eff_rw
    is_profit_closed = bool(
        (not is_sl)
        and (not is_expired)
        and (not is_be)
        and (not has_explicit_nonpos_rw)
        and bool(e.get("trailing_closed") or e.get("tp3_completed") or e.get("closed_alerted"))
        and ((realized_saved > 0.0) or (realized_saved == 0.0 and tp2))
    )
    trailing_closed = is_profit_closed
    is_closed = bool(is_sl or is_expired or is_be or trailing_closed or has_closed_flag)
    legacy_closed = (not is_sl) and (not is_expired) and (not is_be) and (not trailing_closed) and is_closed

    return {
        "fav": fav,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "sl": is_sl,
        "expired": is_expired,
        "be": is_be,
        "legacy_closed": legacy_closed,
        "is_profit_closed": is_profit_closed,
        "trailing_closed": trailing_closed,
        "is_closed": is_closed,
        "is_active": not is_closed,
    }


def _split_telegram_chunks(text, max_len=3800):
    """줄바꿈(\\n) 경계를 존중하여 문장·이모지 중간 잘림 없이 안전 분할"""
    if len(text) <= max_len:
        return [text]
    chunks = []
    cur = []
    cur_len = 0
    for line in text.splitlines():
        add_len = len(line) + (1 if cur else 0)
        if cur and (cur_len + add_len) > max_len:
            chunks.append("\n".join(cur))
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += add_len
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def send_telegram_weekly(text):
    """429 retry_after 자동 대기 · 줄바꿈 경계 안전 분할 · 전 청크 성공 시에만 True 반환"""
    token = (os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or getattr(cfg, "TELEGRAM_BOT_TOKEN", "") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or getattr(cfg, "TELEGRAM_CHAT_ID", "") or "").strip()
    if not text or not token or not chat_id:
        return False
    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendMessage")
    all_ok = True
    for chunk in _split_telegram_chunks(text, max_len=3800):
        chunk_ok = False
        for attempt in range(3):
            try:
                r = requests.post(url, json={"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True}, timeout=12)
                if r.status_code == 200:
                    chunk_ok = True
                    time.sleep(0.6)
                    break
                if r.status_code == 429:
                    wait_s = int(to_float((r.json().get("parameters") or {}).get("retry_after"), 3))
                    time.sleep(wait_s + 0.5)
                    continue
                print(f"[weekly sendMessage 오류 {attempt + 1}/3] HTTP {r.status_code}: {r.text[:160]}")
            except Exception as e:
                print(f"[weekly sendMessage 예외 {attempt + 1}/3] {e}")
            time.sleep(1.0)
        if not chunk_ok:
            all_ok = False
    return all_ok


def main():
    now_ts = int(time.time())
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    week_ago_ts = now_ts - (7 * 86400)

    state = load_merged_state_readonly()
    episodes = state.get("signal_episodes") or {}
    tracked = state.get("tracked") or {}
    sl_history = state.get("sl_history") or {}

    for sym, t_item in list(tracked.items()):
        if is_stock_or_tradfi_symbol(sym):
            continue
        if isinstance(t_item, dict):
            c_at = int(to_float(t_item.get("created_at"), 0))
            ep_k = f"{sym}_{c_at}"
            if c_at > 0:
                t_copy = dict(t_item, symbol=sym)
                if ep_k not in episodes:
                    episodes[ep_k] = t_copy
                else:
                    episodes[ep_k] = _merge_record_safe(episodes[ep_k], t_copy)

    for sl_k, sl_v in sl_history.items():
        if not isinstance(sl_v, dict):
            continue
        ep_ref = episodes.get(sl_k)
        if isinstance(ep_ref, dict):
            ep_ref["sl_alerted"] = True
            ep_ref["closed_alerted"] = True
            if to_float(ep_ref.get("sl_at"), 0) <= 0 and to_float(sl_v.get("sl_at"), 0) > 0:
                ep_ref["sl_at"] = int(to_float(sl_v.get("sl_at"), 0))
            if to_float(ep_ref.get("exit_price"), 0.0) <= 0 and to_float(sl_v.get("sl_trigger_price"), 0.0) > 0:
                ep_ref["exit_price"] = to_float(sl_v.get("sl_trigger_price"))
            if to_float(ep_ref.get("realized_weighted_pct"), 0.0) == 0.0 and to_float(sl_v.get("actual_sl_pct"), 0.0) < 0:
                ep_ref["realized_weighted_pct"] = to_float(sl_v.get("actual_sl_pct"))

    backfill_in_memory_only(episodes, now_ts)
    candidates, _, _ = get_scanner_candidates()

    weekly_eps = []
    past_long_closed = []
    for ep in episodes.values():
        if not isinstance(ep, dict):
            continue
        c_at = int(to_float(ep.get("created_at"), 0))
        sym = str(ep.get("symbol", "")).upper()
        if c_at <= 0 or is_stock_or_tradfi_symbol(sym):
            continue
        c_info = classify_episode_by_actual_flags(ep)
        if c_at >= week_ago_ts:
            weekly_eps.append((ep, c_info))
        else:
            is_long_ep = bool(ep.get("is_long_term") or ep.get("track_type") == "TRACK_D")
            if is_long_ep and c_info["is_closed"]:
                close_ts = max(
                    int(to_float(ep.get("closed_at"), 0)),
                    int(to_float(ep.get("tp3_at"), 0)),
                    int(to_float(ep.get("be_at"), 0)),
                    int(to_float(ep.get("sl_at"), 0)),
                    int(to_float(ep.get("expired_at"), 0)),
                )
                if close_ts >= week_ago_ts:
                    w_pct = calc_weighted_realized_pct(ep, c_info)
                    hold_days = max(1, int(round((close_ts - c_at) / 86400.0)))
                    past_long_closed.append((ep, c_info, w_pct, hold_days, close_ts))

    past_long_closed.sort(key=lambda x: x[4], reverse=True)

    total_signals = len(weekly_eps)
    tp1_hits = sum(1 for _, c in weekly_eps if c["tp1"])
    tp2_hits = sum(1 for _, c in weekly_eps if c["tp2"])
    tp3_hits = sum(1 for _, c in weekly_eps if c["tp3"])
    trail_closes = sum(1 for _, c in weekly_eps if c["trailing_closed"])
    sl_hits = sum(1 for _, c in weekly_eps if c["sl"])
    expired_cnt = sum(1 for _, c in weekly_eps if c["expired"])
    be_cnt = sum(1 for _, c in weekly_eps if c.get("be"))
    legacy_cnt = sum(1 for _, c in weekly_eps if c["legacy_closed"])
    active_cnt = sum(1 for _, c in weekly_eps if c["is_active"])

    # 확정 마감 모수(전체 마감 건수) 기반 승률 교정 + 진행 중 TP2+ 확보 건수 별도 분리
    closed_eps = [(e, c) for e, c in weekly_eps if c["is_closed"]]
    closed_total_cnt = len(closed_eps)
    closed_profit_cnt = sum(1 for e, c in closed_eps if c["is_profit_closed"] and calc_weighted_realized_pct(e, c) > 0.0)
    active_tp2_cnt = sum(1 for _, c in weekly_eps if c["is_active"] and c["tp2"])
    win_rate = round((closed_profit_cnt / closed_total_cnt) * 100.0, 1) if closed_total_cnt > 0 else 0.0

    closed_pnls = [calc_weighted_realized_pct(e, c) for e, c in closed_eps]
    cum_realized_pct = round(sum(closed_pnls), 2) if closed_pnls else 0.0
    expectancy_pct = round(float(np.mean(closed_pnls)), 2) if closed_pnls else 0.0
    win_pnls = [p for p in closed_pnls if p > 0]
    loss_pnls = [p for p in closed_pnls if p <= 0]
    avg_win_pct = round(float(np.mean(win_pnls)), 2) if win_pnls else 0.0
    avg_loss_pct = round(float(np.mean(loss_pnls)), 2) if loss_pnls else 0.0

    fav_list = [c["fav"] for _, c in weekly_eps if c["fav"] > 0]
    avg_mfe = round(float(np.mean(fav_list)), 1) if fav_list else 0.0
    med_mfe = round(float(np.median(fav_list)), 1) if fav_list else 0.0

    w1_rate = round(tp1_hits / max(total_signals, 1) * 100.0, 1)
    w2_retention = round(tp2_hits / max(tp1_hits, 1) * 100.0, 1) if tp1_hits > 0 else 0.0
    w3_retention = round(tp3_hits / max(tp2_hits, 1) * 100.0, 1) if tp2_hits > 0 else 0.0

    track_names = {
        "TRACK_A": "Track A (TTM 스퀴즈·델타)",
        "TRACK_B": "Track B (24H 돌파·S-R Flip)",
        "TRACK_C": "Track C (대장주 심층 눌림)",
        "TRACK_D": "Track D (장기 포지션 · D1~D6)",
        "TRACK_E": "Track E (SFP 유동성 스윕)",
        "TRACK_F": "Track F (BTC 역행 RS 대장주)",
        "TRACK_G": "Track G (숏스퀴즈 강제청산)",
        "TRACK_H": "Track H (Top 5 정제 DNA)",
    }
    # [총포착, 확정수익마감, 손절마감, MFE리스트, 전체확정마감]
    track_stats = {tk: [0, 0, 0, [], 0] for tk in track_names}
    for e, c in weekly_eps:
        tk = str(e.get("track_type", "TRACK_A"))
        if tk not in track_stats:
            track_stats[tk] = [0, 0, 0, [], 0]
        track_stats[tk][0] += 1
        if c["is_profit_closed"] and calc_weighted_realized_pct(e, c) > 0.0:
            track_stats[tk][1] += 1
        if c["sl"]:
            track_stats[tk][2] += 1
        track_stats[tk][3].append(c["fav"])
        if c["is_closed"]:
            track_stats[tk][4] += 1

    best_5_realized = sorted(
        [
            (e, c, calc_weighted_realized_pct(e, c))
            for e, c in closed_eps
            if c["is_profit_closed"] and calc_weighted_realized_pct(e, c) > 0.0
        ],
        key=lambda x: (x[2], x[1]["fav"]),
        reverse=True,
    )[:5]

    open_top3 = sorted(
        [(e, c) for e, c in weekly_eps if c["is_active"] and c["fav"] >= 6.5],
        key=lambda x: x[1]["fav"],
        reverse=True,
    )[:3]

    sl_eps = [(e, c) for e, c in weekly_eps if c["sl"]]

    other_closed_cnt = expired_cnt + legacy_cnt + be_cnt
    other_wr_note = f" · 본절/만료 {other_closed_cnt}건" if other_closed_cnt > 0 else ""

    is_simple_100_mode = bool(getattr(cfg, "USE_SIMPLE_TRAILING_100", True))
    stage_summary_line = (
        f"• 단계별 실제 달성: TP1발동(100%트레일링) {tp1_hits}건 | TP2돌파 {tp2_hits}건 | TP3돌파 {tp3_hits}건 | 최종수익마감 {trail_closes}건"
        if is_simple_100_mode
        else f"• 단계별 실제 달성: 1차돌파(완충/본절) {tp1_hits}건 | 2차안착(TP1방어) {tp2_hits}건 | 3차돌파(35%익절+65%트레일링) {tp3_hits}건 | 최종수익마감 {trail_closes}건"
    )
    lines = [
        f"📅 [Bybit 멀티프레임 스캐너 주간 종합 & 3파동 심층 리포트] ({now_str})",
        "",
        "📊 [1. 최근 7일 실전 시그널 종합 성적 (실체결가 기준)]",
        f"• 주간 총 포착 종목: {total_signals}건 (확정마감 {closed_total_cnt}건 [수익 {closed_profit_cnt} · 손절 {sl_hits} · 본절/만료 {other_closed_cnt}] / 실시간 홀딩 {active_cnt}건)",
        f"• 확정 마감 승률(수익마감 / 전체 마감): {win_rate:.1f}% (수익마감 {closed_profit_cnt}건 vs 손절 {sl_hits}건{other_wr_note} | 진행중 TP2+ 확보 {active_tp2_cnt}건)",
        f"• 마감 실현 손익({closed_total_cnt}건): 누적 {cum_realized_pct:+.2f}% | 거래당 기대값 {expectancy_pct:+.2f}% (평균익절 {avg_win_pct:+.2f}% vs 평균손실 {avg_loss_pct:+.2f}%)",
        stage_summary_line,
        f"• 포착 종목 평균 최고 상승폭(MFE): +{avg_mfe:.1f}% (중앙값 +{med_mfe:.1f}%)",
        "",
        "🧭 [2. 트랙별(Track A~H) 확정 성과 및 평균 상승폭]",
    ]

    best_track_label = "Track B (24H 돌파·S-R Flip)"
    best_track_rate = -1.0
    for tk, label in track_names.items():
        tot_t, win_t, sl_t, mfes, closed_t = track_stats.get(tk, [0, 0, 0, [], 0])
        if tot_t == 0 and tk in ("TRACK_E", "TRACK_F", "TRACK_G", "TRACK_H"):
            continue
        rate_t = round((win_t / closed_t) * 100.0, 1) if closed_t > 0 else 0.0
        avg_t = round(float(np.mean(mfes)), 1) if mfes else 0.0
        if closed_t > 0 and rate_t > best_track_rate:
            best_track_rate = rate_t
            best_track_label = label
        lines.append(f"• {label}: 총 {tot_t}건 (수익마감 {win_t}건 vs 손절 {sl_t}건 | 확정승률 {rate_t:.1f}% | 평균 최고 +{avg_t:.1f}%)")

    if is_simple_100_mode:
        lines.extend([
            "",
            "🌊 [3. 3파동(TP1→TP2→TP3) 실제 도달률 심층 해부]",
            f"• 1파동(TP1) 발동률: 전체 포착 중 {w1_rate:.1f}% ({tp1_hits}/{total_signals}건)",
            f"• 2파동(TP2) 도달률 (100% 추격 중): TP1 발동 종목 중 {w2_retention:.1f}%가 2차 돌파 ({tp2_hits}/{max(tp1_hits, 1)}건)",
            f"• 3파동(TP3) 클라이맥스 도달률: TP2 돌파 종목 중 {w3_retention:.1f}%가 3차 돌파 ({tp3_hits}/{max(tp2_hits, 1)}건)",
            "\n🏆 [4. 주간 확정 익절 베스트 Top 5 (실제 수익 마감 완료 기준)]",
        ])
    else:
        lines.extend([
            "",
            "🌊 [3. 3파동(TP1→TP2→TP3) 실제 도달률 심층 해부]",
            f"• 1파동(TP1) 돌파율: 전체 포착 중 {w1_rate:.1f}% ({tp1_hits}/{total_signals}건)",
            f"• 2파동(TP2) 종가안착 유지력: TP1 돌파 종목 중 {w2_retention:.1f}%가 2차 구간 안착 ({tp2_hits}/{max(tp1_hits, 1)}건)",
            f"• 3파동(TP3) 클라이맥스 도달률: TP2 안착 종목 중 {w3_retention:.1f}% 3차 돌파 ({tp3_hits}/{max(tp2_hits, 1)}건)",
            "\n🏆 [4. 주간 확정 익절 베스트 Top 5 (실제 수익 마감 완료 기준)]",
        ])

    if best_5_realized:
        for idx, (b, c, w_pct) in enumerate(best_5_realized, 1):
            sym = b.get("symbol", "")
            base = sym.replace("USDT", "")
            entry_p = to_float(b.get("entry_price"))
            max_h = to_float(b.get("max_high_price"))
            fav_pct = c["fav"]
            h_tag = "[장기] " if (b.get("is_long_term") or b.get("track_type") == "TRACK_D") else ""
            is_s100_b = (str(b.get("trailing_mode") or "").upper() == "SIMPLE_100") or str(b.get("close_type") or "").upper().startswith("TRAILING_100_")
            if is_s100_b:
                stage = "100%트레일링마감"
            else:
                stage = (
                    "3차35%·트레일링마감"
                    if c["tp3"]
                    else ("TP1방어선마감" if c["tp2"] else ("본절보호마감(BE)" if c.get("be") else "익절마감"))
                )
            lines.append(
                f"{idx}. {h_tag}${base} ({sym}): 진입 {fmt_price(entry_p)} → 최고 {fmt_price(max_h)} (최고 +{fav_pct:.1f}% | 실현 {w_pct:+.2f}% | {stage})"
            )
    else:
        lines.append("• 이번 주 최종 수익 마감(실현) 완료된 종목이 아직 없습니다.")

    if open_top3:
        lines.append("\n🏃 [진행 중(미실현) 최고 수익 추적 Top 3 (홀딩 진행 중)]")
        for idx, (b, c) in enumerate(open_top3, 1):
            sym = b.get("symbol", "")
            base = sym.replace("USDT", "")
            entry_p = to_float(b.get("entry_price"))
            max_h = to_float(b.get("max_high_price"))
            fav_pct = c["fav"]
            h_tag = "[장기] " if (b.get("is_long_term") or b.get("track_type") == "TRACK_D") else ""
            if str(b.get("trailing_mode") or "").upper() == "SIMPLE_100":
                stage = (
                    "TP3돌파·100%트레일링중"
                    if c["tp3"]
                    else ("TP2돌파·100%트레일링중" if c["tp2"] else "TP1발동·100%트레일링중")
                )
            else:
                stage = (
                    "3차35%·트레일링중"
                    if c["tp3"]
                    else ("2차안착·TP1방어중" if c["tp2"] else "1차돌파·방어추적중")
                )
            lines.append(
                f"{idx}. {h_tag}${base} ({sym}): 진입 {fmt_price(entry_p)} → 장중최고 {fmt_price(max_h)} (최고 +{fav_pct:.1f}% | {stage})"
            )

    if past_long_closed:
        plc_sls = sum(1 for _, c, p, _, _ in past_long_closed if c["sl"] or p < -0.5)
        plc_be = sum(
            1 for _, c, p, _, _ in past_long_closed
            if (not (c["sl"] or p < -0.5)) and (c.get("be") or (-0.5 <= p <= 0.0))
        )
        plc_wins = sum(
            1 for _, c, p, _, _ in past_long_closed
            if c["is_profit_closed"] and p > 0.0
        )
        plc_be_note = f" · 본절 {plc_be}건" if plc_be > 0 else ""
        plc_items = ", ".join(
            f"${str(e.get('symbol', '')).replace('USDT', '')}({p:+.1f}%·{d}일)"
            for e, _, p, d, _ in past_long_closed[:5]
        )
        extra_more = f" 외 {len(past_long_closed) - 5}건" if len(past_long_closed) > 5 else ""
        lines.append(
            f"\n🐋 [이번 주 마감된 과거 진입 장기 포지션 ({len(past_long_closed)}건)]: 익절 {plc_wins}건 · 손절 {plc_sls}건{plc_be_note} | {plc_items}{extra_more}"
        )
    else:
        lines.append("\n🐋 [이번 주 마감된 과거 진입 장기 포지션]: 이번 주 마감 건 없음")

    lines.append(
        f"\n📓 [5. 주간 손절(SL) 오답노트 v4 & 25h 사후 부검 (주간 진입분 SL {len(sl_eps)}건 · 아래 v4 DB는 최근 14일 학습 / 동결 스냅샷 기준)]"
    )
    pm_lines = []
    if postmortem is not None and hasattr(postmortem, "build_daily_postmortem_summary"):
        try:
            pm_lines = list(postmortem.build_daily_postmortem_summary() or [])
        except Exception as e:
            print(f"[weekly postmortem 요약 예외] {e}")

    if pm_lines:
        lines.extend(pm_lines)
    elif sl_eps:
        for s, c in sorted(sl_eps, key=lambda x: int(to_float(x[0].get("created_at"), 0)), reverse=True)[:5]:
            base = str(s.get("symbol", "")).replace("USDT", "")
            fav = c["fav"]
            sc = int(to_float(s.get("score"), 88))
            tk = str(s.get("track_type", "TRACK_A"))
            act_loss = calc_weighted_realized_pct(s, c)
            cause = "돌파 직후 매수세 실종(가짜 돌파)" if fav < 1.5 else f"+{fav:.1f}% 반등 후 차익 매물 출회"
            lines.append(f"  ↳ ⚠️ ${base} ({tk}·{sc}점): 최고 +{fav:.1f}% 도달 후 {act_loss:+.2f}% 이탈 ({cause})")
    else:
        lines.append("• 최근 7일 내 손절 마감된 종목이 없습니다.")

    lines.extend([
        "",
        "⚙️ [6. 차주 매매 전략 & 자율 학습 현황]",
        f"• 주력 우위 트랙: 현재 장세에서는 [{best_track_label}] 타점의 확정 승률이 가장 우수합니다.",
    ])
    dna_line = _load_dna_summary_line()
    if dna_line:
        lines.append(dna_line)
    readiness_line = _build_learning_readiness_line(now_ts)
    if readiness_line:
        lines.append(readiness_line)
    if is_simple_100_mode:
        if bool(getattr(cfg, "ENABLE_ADAPTIVE_TRAILING_CALLBACK", False)):
            lines.append(
                "• 운용 원칙: 단기(-6% SL · TP1 발동 100% 동적 트레일링 7~11.5%) · 장기(-20% 1H/-23% 비상 · TP1 발동 100% 동적 트레일링 12~18%) | 1D 체급 보정으로 횡보 돌파 헛털림 차단."
            )
        elif bool(getattr(cfg, "ENABLE_3TIER_FIXED_CALLBACK", True)):
            low_cb = float(getattr(cfg, "FIXED_SHORT_LOW_VOL_LARGE_CAP_CB_PCT", 8.5))
            norm_cb = float(getattr(cfg, "FIXED_SHORT_NORMAL_CB_PCT", 11.5))
            long_cb = float(getattr(cfg, "FIXED_LONG_CB_PCT", 18.5))
            lines.append(
                f"• 운용 원칙: 단기(-6% SL · TP1 발동 100% 트레일링 저변동 대형주 {low_cb:g}% / 일반 {norm_cb:g}%) · 장기(-20% 1H/-23% 비상 · TP1 발동 100% 트레일링 {long_cb:g}%) | 부분 익절 없이 대시세 전량 추격."
            )
        else:
            lines.append(
                "• 운용 원칙: 단기(-6% SL · TP1 발동 100% 트레일링 10%) · 장기(-20% 1H/-23% 비상 · TP1 발동 100% 트레일링 15%) | 부분 익절 없이 대시세 전량 추격."
            )
    else:
        lines.append(
            "• 운용 원칙: 단기·장기 분리 3파동 계단식 방어선 및 레짐 연동 트레일링 자동 정산 적용."
        )

    if candidates:
        top_mkt = candidates[:3]
        mkt_str = ", ".join(f"${c.get('base_coin', 'ALT')}({to_float(c.get('change_24h'), 0.0):+.1f}%)" for c in top_mkt)
        lines.append(f"\n🔥 [현재 바이비트 선물 수급 주도주]: {mkt_str}")

    report_text = "\n".join(lines)
    print(f"[주간 리포트 생성 완료] 총 {len(report_text)}자")
    ok = send_telegram_weekly(report_text)
    print(f"[주간 리포트 전송 결과] {'성공' if ok else '실패'}")


if __name__ == "__main__":
    main()
# === END OF FILE ===
