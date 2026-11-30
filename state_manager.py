import os
import json
import time
import copy
import tempfile
import subprocess

from config import (
    STATE_FILE,
    SCORE_THRESHOLD,
    FIXED_SL_PCT,
    POSTMORTEM_DB_FILE,
    to_float,
    is_tradfi_ticker,
)
from api import is_stock_or_tradfi_symbol

try:
    import postmortem
except Exception:
    postmortem = None

HISTORY_RETENTION_SEC = 259200

# 원장·추적 보존 기간: 단기 원장 35일(추적 안전상한 90일) / 장기(Track D) 원장·추적 모두 365일(1년)
EPISODE_RETENTION_SEC = 35 * 86400
LONGTERM_EPISODE_RETENTION_SEC = 365 * 86400
SHORT_TRACK_MAX_AGE_SEC = 90 * 86400
LONGTERM_TRACK_MAX_AGE_SEC = 365 * 86400

ELITE_SCORE_THRESHOLD = int(SCORE_THRESHOLD)
DEFAULT_FIXED_SL_PCT = int(FIXED_SL_PCT)

# Windows / Linux OS 공용 임시 폴더 사용 (Git 저장 파일은 STATE_FILE 단일화)
_TMP_DIR = tempfile.gettempdir()
LOCAL_RUNTIME_CACHE = os.path.join(_TMP_DIR, "scanner_runtime_state.json")
GIT_STATE_STAGE_TMP = os.path.join(_TMP_DIR, "scanner_git_state_clean.json")
GIT_PM_STAGE_TMP = os.path.join(_TMP_DIR, "postmortem_git_merged.json")
LEGACY_DUPLICATE_STATE_FILE = "scanner_state.json"
READ_STATE_FILES = list(dict.fromkeys([STATE_FILE, LEGACY_DUPLICATE_STATE_FILE, LOCAL_RUNTIME_CACHE]))

ALL_LOCK_FLAGS = (
    "tp1_hit", "tp2_hit", "tp3_hit",
    "tp1_alerted", "tp2_alerted", "tp3_alerted",
    "tp3_completed", "trailing_closed", "sl_alerted", "expired_closed", "closed_alerted",
)


def _read_json(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
                return d if isinstance(d, dict) else {}
        except Exception:
            pass
    return {}


def _write_json_atomic(path, obj):
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def sanitize_flags_by_mfe(item):
    """단순 윗꼬리 MFE로 tp2_hit·tp3_hit 강제 승격 방지 (확정 종가 플래그 유지)"""
    if not isinstance(item, dict):
        return item
    entry_p = to_float(item.get("entry_price"))
    max_h = max(to_float(item.get("max_high_price")), entry_p)
    fav = to_float(item.get("max_favorable_pct"))
    if entry_p > 0 and max_h > entry_p:
        fav = max(fav, round((max_h - entry_p) / entry_p * 100.0, 2))
        item["max_favorable_pct"] = fav

    tps = item.get("tps") or []
    tp1_req = ((to_float(tps[0]) - entry_p) / entry_p * 100.0 - 0.2) if (len(tps) > 0 and entry_p > 0 and to_float(tps[0]) > entry_p) else 6.8

    if fav >= max(6.5, tp1_req) or item.get("tp1_alerted"):
        item["tp1_hit"] = True
    if not item.get("sl_alerted"):
        if item.get("tp2_alerted") or item.get("tp3_alerted"):
            item["tp2_hit"] = True
            item["tp1_hit"] = True
        if item.get("tp3_alerted"):
            item["tp3_hit"] = True
    return item


def _record_pruned_tracked(state, sym, created_at, now_ts):
    """의도적으로 삭제한 tracked 심볼의 (created_at) 툼스톤 기록 (원격 병합 부활 방지)"""
    pruned = state.setdefault("_pruned_tracked", {})
    prev_c = int(to_float((pruned.get(sym) or {}).get("created_at"), 0))
    pruned[sym] = {"created_at": max(prev_c, int(to_float(created_at, 0))), "pruned_at": int(now_ts)}


def _apply_state_cleanup(state, now_ts, rwa_blocked=None):
    """
    - 장기 포지션(Track D): tracked 최대 추적 365일(1년) + 원장 보존 마감일 기준 365일(1년)
    - 단기 포지션: tracked 안전상한 90일 + 원장 보존 마감일 기준 35일
    - tracked에 살아 있는 에피소드 키는 기간과 무관하게 signal_episodes 선삭제 원천 차단
    """
    rwa_set = set(rwa_blocked or ())
    tracked = state.setdefault("tracked", {})
    alert_history = state.setdefault("alert_history", {})
    sl_history = state.setdefault("sl_history", {})
    signal_episodes = state.setdefault("signal_episodes", {})
    pruned = state.setdefault("_pruned_tracked", {})

    for ps in list(pruned.keys()):
        p_info = pruned.get(ps)
        if not isinstance(p_info, dict) or (now_ts - int(to_float(p_info.get("pruned_at"), 0))) > 172800:
            del pruned[ps]

    for h_sym in list(alert_history.keys()):
        if is_stock_or_tradfi_symbol(h_sym) or (now_ts - int(to_float(alert_history.get(h_sym), 0)) > 172800):
            del alert_history[h_sym]

    for sl_k in list(sl_history.keys()):
        sl_v = sl_history.get(sl_k) or {}
        if is_stock_or_tradfi_symbol(sl_v.get("symbol", "")) or (now_ts - int(to_float(sl_v.get("sl_at"), 0)) > HISTORY_RETENTION_SEC):
            del sl_history[sl_k]

    for sym in list(tracked.keys()):
        t_item = tracked.get(sym)
        if not isinstance(t_item, dict):
            del tracked[sym]
            continue
        base_c = sym[:-4].upper() if sym.endswith("USDT") else sym
        c_at = int(to_float(t_item.get("created_at"), 0))
        is_long_t = bool(t_item.get("is_long_term") or t_item.get("track_type") == "TRACK_D")

        p_rec = pruned.get(sym)
        if isinstance(p_rec, dict) and c_at <= int(to_float(p_rec.get("created_at"), 0)):
            del tracked[sym]
            continue

        if is_stock_or_tradfi_symbol(sym) or is_tradfi_ticker(base_c) or (rwa_set and base_c in rwa_set):
            _record_pruned_tracked(state, sym, c_at, now_ts)
            del tracked[sym]
            continue

        is_done = bool(
            t_item.get("sl_alerted")
            or t_item.get("tp3_completed")
            or t_item.get("expired_closed")
            or t_item.get("closed_alerted")
        )
        done_ts = int(to_float(t_item.get("sl_at") or t_item.get("tp3_at") or t_item.get("expired_at") or c_at, c_at))
        if is_done and (now_ts - done_ts) > 86400:
            _record_pruned_tracked(state, sym, c_at, now_ts)
            del tracked[sym]
            continue

        track_max_age = LONGTERM_TRACK_MAX_AGE_SEC if is_long_t else SHORT_TRACK_MAX_AGE_SEC
        if c_at > 0 and (now_ts - c_at) > track_max_age:
            if not is_done:
                t_item["expired_closed"] = True
                t_item["closed_alerted"] = True
                t_item["expired_at"] = now_ts
                ep_exp_k = f"{sym}_{c_at}"
                if ep_exp_k in signal_episodes and isinstance(signal_episodes[ep_exp_k], dict):
                    signal_episodes[ep_exp_k]["expired_closed"] = True
                    signal_episodes[ep_exp_k]["closed_alerted"] = True
                    signal_episodes[ep_exp_k]["expired_at"] = now_ts
            _record_pruned_tracked(state, sym, c_at, now_ts)
            del tracked[sym]
            continue

    active_tracked_ep_keys = set()
    for s_k, t_v in tracked.items():
        if isinstance(t_v, dict):
            c_v = int(to_float(t_v.get("created_at"), 0))
            if c_v > 0:
                active_tracked_ep_keys.add(f"{s_k}_{c_v}")

    for ep_k in list(signal_episodes.keys()):
        ep = signal_episodes.get(ep_k) or {}
        sym_ep = str(ep.get("symbol", "")).upper()
        c_at = int(to_float(ep.get("created_at"), 0))
        if is_stock_or_tradfi_symbol(sym_ep):
            del signal_episodes[ep_k]
            continue
        if ep_k not in active_tracked_ep_keys:
            is_long_ep = bool(ep.get("is_long_term") or ep.get("track_type") == "TRACK_D")
            ret_limit = LONGTERM_EPISODE_RETENTION_SEC if is_long_ep else EPISODE_RETENTION_SEC
            anchor_ts = max(
                c_at,
                int(to_float(ep.get("sl_at"), 0)),
                int(to_float(ep.get("tp3_at"), 0)),
                int(to_float(ep.get("expired_at"), 0)),
            )
            if anchor_ts > 0 and (now_ts - anchor_ts) > ret_limit:
                del signal_episodes[ep_k]
                continue
        signal_episodes[ep_k] = sanitize_flags_by_mfe(ep)
        if sym_ep and c_at > int(to_float(alert_history.get(sym_ep), 0)) and (now_ts - c_at) <= 172800:
            alert_history[sym_ep] = c_at


def _merge_state_dicts(base_state, incoming_state):
    """상태 딕셔너리 단방향 합집합 병합 (_pruned_tracked 툼스톤 존중)"""
    if not isinstance(incoming_state, dict):
        return base_state
    pruned = base_state.setdefault("_pruned_tracked", {})
    for ps, pv in (incoming_state.get("_pruned_tracked") or {}).items():
        if isinstance(pv, dict):
            prev_p = pruned.get(ps) or {}
            if int(to_float(pv.get("created_at"), 0)) >= int(to_float(prev_p.get("created_at"), 0)):
                pruned[ps] = dict(pv)

    for s, ts_v in (incoming_state.get("alert_history") or {}).items():
        if not is_stock_or_tradfi_symbol(s):
            base_state["alert_history"][s] = max(int(base_state["alert_history"].get(s, 0)), int(to_float(ts_v, 0)))
    for k, v in (incoming_state.get("sl_history") or {}).items():
        if isinstance(v, dict) and not is_stock_or_tradfi_symbol(v.get("symbol", "")):
            base_state["sl_history"][k] = v
    for s, h_list in (incoming_state.get("oi_snapshot") or {}).items():
        if not is_stock_or_tradfi_symbol(s) and isinstance(h_list, list):
            cur_list = base_state.setdefault("oi_snapshot", {}).get(s, [])
            by_ts = {int(x[0]): x for x in cur_list + h_list if isinstance(x, list) and len(x) == 3}
            base_state["oi_snapshot"][s] = [by_ts[t] for t in sorted(by_ts.keys())][-8:]
    for ek, ev in (incoming_state.get("signal_episodes") or {}).items():
        if not isinstance(ev, dict) or is_stock_or_tradfi_symbol(ev.get("symbol", "")):
            continue
        ev = sanitize_flags_by_mfe(dict(ev))
        sym_e = str(ev.get("symbol", "")).upper()
        c_e = int(ev.get("created_at", 0))
        if sym_e and c_e > 0:
            base_state["alert_history"][sym_e] = max(int(base_state["alert_history"].get(sym_e, 0)), c_e)
        p = base_state["signal_episodes"].get(ek, {})
        if not p:
            base_state["signal_episodes"][ek] = ev
        else:
            p["max_high_price"] = max(to_float(p.get("max_high_price")), to_float(ev.get("max_high_price")))
            p["max_favorable_pct"] = max(to_float(p.get("max_favorable_pct")), to_float(ev.get("max_favorable_pct")))
            p["stop_price"] = max(to_float(p.get("stop_price")), to_float(ev.get("stop_price")))
            if to_float(ev.get("exit_price"), 0.0) > 0:
                p["exit_price"] = to_float(ev.get("exit_price"))
            if abs(to_float(ev.get("realized_weighted_pct"), 0.0)) > 0 and abs(to_float(p.get("realized_weighted_pct"), 0.0)) == 0:
                p["realized_weighted_pct"] = to_float(ev.get("realized_weighted_pct"))
            for num_k in ("turnover_m", "oi_m", "oi_ratio"):
                if to_float(ev.get(num_k), 0.0) > 0 and to_float(p.get(num_k), 0.0) <= 0:
                    p[num_k] = to_float(ev.get(num_k))
            for str_k in ("x_hook_ko", "x_hook_jp", "x_hook_en", "sub_strategy"):
                if ev.get(str_k) and not p.get(str_k):
                    p[str_k] = ev.get(str_k)
            if ev.get("reasons") and not p.get("reasons"):
                p["reasons"] = ev.get("reasons")
            for tk_ts in ("tp2_armed_ts_ms", "tp3_armed_ts_ms", "tp3_at", "sl_at", "expired_at", "last_checked_ts"):
                p[tk_ts] = max(int(to_float(p.get(tk_ts), 0)), int(to_float(ev.get(tk_ts), 0)))
            for fg in ALL_LOCK_FLAGS:
                if ev.get(fg) or p.get(fg):
                    p[fg] = True
            base_state["signal_episodes"][ek] = sanitize_flags_by_mfe(p)
    for s, tv in (incoming_state.get("tracked") or {}).items():
        if not isinstance(tv, dict) or is_stock_or_tradfi_symbol(s):
            continue
        tv = sanitize_flags_by_mfe(dict(tv))
        c_t = int(tv.get("created_at", 0))
        p_rec = pruned.get(s)
        if isinstance(p_rec, dict) and c_t <= int(to_float(p_rec.get("created_at"), 0)):
            continue
        if c_t > 0:
            base_state["alert_history"][s] = max(int(base_state["alert_history"].get(s, 0)), c_t)
        pt = base_state["tracked"].get(s)
        if not pt or c_t > int(pt.get("created_at", 0)):
            base_state["tracked"][s] = tv
        elif c_t == int(pt.get("created_at", 0)):
            pt["max_high_price"] = max(to_float(pt.get("max_high_price")), to_float(tv.get("max_high_price")))
            pt["max_favorable_pct"] = max(to_float(pt.get("max_favorable_pct")), to_float(tv.get("max_favorable_pct")))
            pt["stop_price"] = max(to_float(pt.get("stop_price")), to_float(tv.get("stop_price")))
            if to_float(tv.get("exit_price"), 0.0) > 0:
                pt["exit_price"] = to_float(tv.get("exit_price"))
            if abs(to_float(tv.get("realized_weighted_pct"), 0.0)) > 0 and abs(to_float(pt.get("realized_weighted_pct"), 0.0)) == 0:
                pt["realized_weighted_pct"] = to_float(tv.get("realized_weighted_pct"))
            for num_k in ("turnover_m", "oi_m", "oi_ratio"):
                if to_float(tv.get(num_k), 0.0) > 0 and to_float(pt.get(num_k), 0.0) <= 0:
                    pt[num_k] = to_float(tv.get(num_k))
            for str_k in ("x_hook_ko", "x_hook_jp", "x_hook_en", "sub_strategy"):
                if tv.get(str_k) and not pt.get(str_k):
                    pt[str_k] = tv.get(str_k)
            if tv.get("reasons") and not pt.get("reasons"):
                pt["reasons"] = tv.get("reasons")
            for tk_ts in ("tp2_armed_ts_ms", "tp3_armed_ts_ms", "tp3_at", "sl_at", "expired_at", "last_checked_ts"):
                pt[tk_ts] = max(int(to_float(pt.get(tk_ts), 0)), int(to_float(tv.get(tk_ts), 0)))
            for fg in ALL_LOCK_FLAGS:
                if tv.get(fg) or pt.get(fg):
                    pt[fg] = True
            base_state["tracked"][s] = sanitize_flags_by_mfe(pt)

        cur_t = base_state["tracked"].get(s)
        if isinstance(cur_t, dict):
            ep_ref = base_state["signal_episodes"].get(f"{s}_{int(cur_t.get('created_at', 0))}")
            if isinstance(ep_ref, dict):
                for fg in ALL_LOCK_FLAGS:
                    if ep_ref.get(fg) or cur_t.get(fg):
                        cur_t[fg] = True
                        ep_ref[fg] = True
                for str_k in ("x_hook_ko", "x_hook_jp", "x_hook_en", "sub_strategy"):
                    if cur_t.get(str_k) and not ep_ref.get(str_k):
                        ep_ref[str_k] = cur_t.get(str_k)
                    elif ep_ref.get(str_k) and not cur_t.get(str_k):
                        cur_t[str_k] = ep_ref.get(str_k)
                for num_k in ("turnover_m", "oi_m", "oi_ratio"):
                    if to_float(cur_t.get(num_k), 0.0) > 0 and to_float(ep_ref.get(num_k), 0.0) <= 0:
                        ep_ref[num_k] = to_float(cur_t.get(num_k))
                    elif to_float(ep_ref.get(num_k), 0.0) > 0 and to_float(cur_t.get(num_k), 0.0) <= 0:
                        cur_t[num_k] = to_float(ep_ref.get(num_k))
                for tk_ts in ("tp2_armed_ts_ms", "tp3_armed_ts_ms", "tp3_at", "sl_at", "expired_at", "last_checked_ts"):
                    m_ts = max(int(to_float(cur_t.get(tk_ts), 0)), int(to_float(ep_ref.get(tk_ts), 0)))
                    if m_ts > 0:
                        cur_t[tk_ts] = m_ts
                        ep_ref[tk_ts] = m_ts
    return base_state


def _sync_memory_state_in_place(target_state, fresh_state):
    """Git 병합 직후 main() 메모리의 state 및 하위 딕셔너리 참조를 제자리(in-place) 최신화"""
    if not isinstance(target_state, dict) or not isinstance(fresh_state, dict):
        return
    for key in ("tracked", "alert_history", "sl_history", "signal_episodes", "oi_snapshot", "_pruned_tracked"):
        sub_t = target_state.setdefault(key, {})
        sub_f = fresh_state.get(key)
        if isinstance(sub_t, dict) and isinstance(sub_f, dict):
            sub_t.clear()
            sub_t.update(copy.deepcopy(sub_f))


def _build_git_clean_state(state):
    """Git 저장용 경량 상태 생성 (휘발성 oi_snapshot·런타임 툼스톤 제외)"""
    return {
        "tracked": state.get("tracked") or {},
        "alert_history": state.get("alert_history") or {},
        "sl_history": state.get("sl_history") or {},
        "signal_episodes": state.get("signal_episodes") or {},
    }


def load_state():
    merged = {
        "tracked": {}, "alert_history": {}, "sl_history": {},
        "signal_episodes": {}, "oi_snapshot": {}, "_pruned_tracked": {},
    }
    _merge_state_dicts(merged, _read_json(LOCAL_RUNTIME_CACHE))
    for path in READ_STATE_FILES:
        if path != LOCAL_RUNTIME_CACHE:
            _merge_state_dicts(merged, _read_json(path))
    return merged


def save_state(state):
    """전체 런타임 상태는 OS 임시 캐시에, Git용 단일 상태(bot_state.json)는 경량본으로 저장"""
    _write_json_atomic(LOCAL_RUNTIME_CACHE, state)
    _write_json_atomic(STATE_FILE, _build_git_clean_state(state))


def sync_episode_ledger(signal_episodes, symbol, t_item, sl_history=None):
    c_at = int(t_item.get("created_at", 0))
    if c_at <= 0 or is_stock_or_tradfi_symbol(symbol):
        return
    ep_key = f"{symbol}_{c_at}"
    prev = signal_episodes.get(ep_key, {})
    max_h = max(to_float(prev.get("max_high_price")), to_float(t_item.get("max_high_price")), to_float(t_item.get("entry_price")))
    max_fav = max(to_float(prev.get("max_favorable_pct")), to_float(t_item.get("max_favorable_pct")))
    t_item["max_high_price"] = max_h
    t_item["max_favorable_pct"] = max_fav
    for tk_ts in ("tp2_armed_ts_ms", "tp3_armed_ts_ms", "tp3_at", "sl_at", "expired_at", "last_checked_ts"):
        m_ts = max(int(to_float(prev.get(tk_ts), 0)), int(to_float(t_item.get(tk_ts), 0)))
        if m_ts > 0:
            t_item[tk_ts] = m_ts
    for fg in ALL_LOCK_FLAGS:
        if prev.get(fg) or t_item.get(fg):
            t_item[fg] = True
    sanitize_flags_by_mfe(t_item)

    realized_v = to_float(t_item.get("realized_weighted_pct"), 0.0)
    if realized_v == 0.0 and abs(to_float(prev.get("realized_weighted_pct"), 0.0)) > 0:
        realized_v = to_float(prev.get("realized_weighted_pct"), 0.0)
        t_item["realized_weighted_pct"] = realized_v

    turnover_v = to_float(t_item.get("turnover_m"), 0.0) or to_float(prev.get("turnover_m"), 0.0)

    signal_episodes[ep_key] = {
        "symbol": symbol, "created_at": c_at, "track_type": t_item.get("track_type", "TRACK_A"),
        "is_long_term": bool(t_item.get("is_long_term", False)),
        "sub_strategy": str(t_item.get("sub_strategy") or prev.get("sub_strategy") or ""),
        "x_hook_ko": str(t_item.get("x_hook_ko") or prev.get("x_hook_ko") or ""),
        "x_hook_jp": str(t_item.get("x_hook_jp") or prev.get("x_hook_jp") or ""),
        "x_hook_en": str(t_item.get("x_hook_en") or prev.get("x_hook_en") or ""),
        "score": int(t_item.get("score", ELITE_SCORE_THRESHOLD)), "entry_price": to_float(t_item.get("entry_price")),
        "entry_low": to_float(t_item.get("entry_low") or prev.get("entry_low"), 0.0),
        "entry_high": to_float(t_item.get("entry_high") or prev.get("entry_high"), 0.0),
        "initial_stop_price": to_float(t_item.get("initial_stop_price") or t_item.get("stop_price")),
        "stop_price": to_float(t_item.get("stop_price")), "sl_pct": to_float(t_item.get("sl_pct", DEFAULT_FIXED_SL_PCT)),
        "exit_price": to_float(t_item.get("exit_price") or prev.get("exit_price"), 0.0),
        "tps": t_item.get("tps", []), "tp_pcts": t_item.get("tp_pcts", []),
        "max_high_price": t_item["max_high_price"], "max_favorable_pct": t_item["max_favorable_pct"],
        "realized_weighted_pct": round(realized_v, 2),
        "vol_mult": to_float(t_item.get("vol_mult", 1.0)), "rsi6_15m": to_float(t_item.get("rsi6_15m", 50.0)),
        "oi_m": to_float(t_item.get("oi_m", 0.0)), "oi_ratio": to_float(t_item.get("oi_ratio", 0.0)),
        "turnover_m": turnover_v,
        "funding_pct": to_float(t_item.get("funding_pct", 0.0)),
        "change_24h": to_float(t_item.get("change_24h", 0.0)),
        "btc_1h_pct": to_float(t_item.get("btc_1h_pct", 0.0)),
        "reasons": t_item.get("reasons") or prev.get("reasons") or [],
        "hold_minutes": int(t_item.get("hold_minutes", 0)),
        "tp2_armed_ts_ms": int(to_float(t_item.get("tp2_armed_ts_ms"), 0)),
        "tp3_armed_ts_ms": int(to_float(t_item.get("tp3_armed_ts_ms"), 0)),
        "tp3_at": int(to_float(t_item.get("tp3_at"), 0)),
        "sl_at": int(to_float(t_item.get("sl_at"), 0)),
        "expired_at": int(to_float(t_item.get("expired_at"), 0)),
        "last_checked_ts": int(to_float(t_item.get("last_checked_ts"), 0)),
        **{fg: bool(t_item.get(fg, False)) for fg in ALL_LOCK_FLAGS},
    }


def _git_sync_state(state_ref=None):
    """
    [Git .py 롤백 차단 + 삭제 심볼 부활 방지 + git 타임아웃 방어 + 메모리 state 제자리 재동기화]
    """
    is_ci = os.getenv("GITHUB_ACTIONS", "").lower() == "true"
    if not is_ci:
        return True

    try:
        subprocess.run(["git", "config", "--local", "user.email", "actions@github.com"], check=False, timeout=15)
        subprocess.run(["git", "config", "--local", "user.name", "GitHub Actions"], check=False, timeout=15)
        for attempt in range(4):
            fetch_r = subprocess.run(["git", "fetch", "origin", "main"], check=False, timeout=45)
            if fetch_r.returncode != 0:
                time.sleep(2.0)
                continue

            now_sync = int(time.time())
            loc_dict = load_state()
            for rf in (STATE_FILE, LEGACY_DUPLICATE_STATE_FILE):
                show_res = subprocess.run(["git", "show", f"origin/main:{rf}"], capture_output=True, text=True, check=False, timeout=20)
                if show_res.returncode == 0 and show_res.stdout:
                    try:
                        loc_dict = _merge_state_dicts(loc_dict, json.loads(show_res.stdout))
                    except Exception:
                        pass
            _apply_state_cleanup(loc_dict, now_sync)
            _write_json_atomic(LOCAL_RUNTIME_CACHE, loc_dict)
            if not _write_json_atomic(GIT_STATE_STAGE_TMP, _build_git_clean_state(loc_dict)):
                time.sleep(1.5)
                continue

            pm_merged = None
            local_pm = _read_json(POSTMORTEM_DB_FILE)
            remote_pm = {}
            show_pm = subprocess.run(["git", "show", f"origin/main:{POSTMORTEM_DB_FILE}"], capture_output=True, text=True, check=False, timeout=20)
            if show_pm.returncode == 0 and show_pm.stdout:
                try:
                    parsed_rpm = json.loads(show_pm.stdout)
                    if isinstance(parsed_rpm, dict):
                        remote_pm = parsed_rpm
                except Exception:
                    pass
            if local_pm or remote_pm:
                if postmortem is not None and hasattr(postmortem, "merge_postmortem_dbs"):
                    try:
                        pm_merged = postmortem.merge_postmortem_dbs(local_pm, remote_pm)
                    except Exception:
                        pm_merged = local_pm or remote_pm
                else:
                    pm_merged = local_pm or remote_pm
                _write_json_atomic(GIT_PM_STAGE_TMP, pm_merged)

            reset_r = subprocess.run(["git", "reset", "--hard", "origin/main"], check=False, timeout=30)
            if reset_r.returncode != 0:
                time.sleep(2.0)
                continue

            if not os.path.exists(GIT_STATE_STAGE_TMP):
                time.sleep(1.5)
                continue
            with open(GIT_STATE_STAGE_TMP, "r", encoding="utf-8") as s:
                clean_state_txt = s.read()
            with open(STATE_FILE, "w", encoding="utf-8") as d:
                d.write(clean_state_txt)
            subprocess.run(["git", "add", STATE_FILE], check=False, timeout=20)

            if os.path.exists(LEGACY_DUPLICATE_STATE_FILE) and LEGACY_DUPLICATE_STATE_FILE != STATE_FILE:
                subprocess.run(["git", "rm", "-f", "--ignore-unmatch", LEGACY_DUPLICATE_STATE_FILE], check=False, timeout=20)

            if pm_merged and os.path.exists(GIT_PM_STAGE_TMP):
                with open(GIT_PM_STAGE_TMP, "r", encoding="utf-8") as ps:
                    pm_txt = ps.read()
                with open(POSTMORTEM_DB_FILE, "w", encoding="utf-8") as pd_f:
                    pd_f.write(pm_txt)
                subprocess.run(["git", "add", POSTMORTEM_DB_FILE], check=False, timeout=20)
                if postmortem is not None and hasattr(postmortem, "invalidate_cache"):
                    postmortem.invalidate_cache()

            if subprocess.run(["git", "diff", "--staged", "--quiet"], check=False, timeout=20).returncode != 0:
                subprocess.run(["git", "commit", "-m", "chore: update scanner state [skip ci]"], check=False, timeout=30)
                if subprocess.run(["git", "push", "origin", "HEAD:main"], check=False, timeout=45).returncode == 0:
                    _sync_memory_state_in_place(state_ref, loc_dict)
                    return True
            else:
                _sync_memory_state_in_place(state_ref, loc_dict)
                return True
            time.sleep(2.0 + attempt)
    except Exception as e:
        print(f"[Git 동기화 예외] {e}")
    return False


def _ensure_synced_before_alert(state_ref=None):
    if _git_sync_state(state_ref=state_ref):
        return True
    time.sleep(2.0)
    return _git_sync_state(state_ref=state_ref)
# === END OF FILE ===
