import os
import re
import json
import time
import copy
import shutil
import tempfile
import subprocess
import traceback

import config as cfg
from config import (
    SHORT_STATE_FILE,
    LONGTERM_STATE_FILE,
    STATE_FILE,
    LEGACY_DUPLICATE_STATE_FILE,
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

# 원장·추적 보존 기간: 단기 원장 16일(분석기 14일+여유2일, 추적 30일) / 장기(TRACK_D) 365일(1년)
EPISODE_RETENTION_SEC = 16 * 86400
LONGTERM_EPISODE_RETENTION_SEC = 365 * 86400
SHORT_TRACK_MAX_AGE_SEC = 30 * 86400
LONGTERM_TRACK_MAX_AGE_SEC = 365 * 86400
CLOSED_UI_TRIM_AGE_SEC = 7 * 86400
LONG_HEARTBEAT_SYNC_SEC = 6 * 3600

ELITE_SCORE_THRESHOLD = int(SCORE_THRESHOLD)
DEFAULT_FIXED_SL_PCT = int(FIXED_SL_PCT)

# Windows / Linux OS 공용 임시 폴더 사용 (Git 저장 파일은 단기/장기 2종으로 분리)
_TMP_DIR = tempfile.gettempdir()
LOCAL_RUNTIME_CACHE = os.path.join(_TMP_DIR, "scanner_runtime_state.json")
GIT_STATE_STAGE_TMP = os.path.join(_TMP_DIR, "scanner_git_state_clean.json")
GIT_SHORT_STAGE_TMP = os.path.join(_TMP_DIR, "scanner_git_short_clean.json")
GIT_LONG_STAGE_TMP = os.path.join(_TMP_DIR, "scanner_git_long_clean.json")
GIT_PM_STAGE_TMP = os.path.join(_TMP_DIR, "postmortem_git_merged.json")
READ_STATE_FILES = list(dict.fromkeys([
    SHORT_STATE_FILE,
    LONGTERM_STATE_FILE,
    STATE_FILE,
    LEGACY_DUPLICATE_STATE_FILE,
    LOCAL_RUNTIME_CACHE,
]))

ALL_LOCK_FLAGS = (
    "tp1_hit", "tp2_hit", "tp3_hit",
    "tp1_alerted", "tp2_alerted", "tp3_alerted",
    "tp1_be_armed", "long_stage1a_armed", "long_be_armed", "long_lock15_armed", "be_closed", "be_protected",
    "defense_gap_sl", "ratchet60_alerted", "ratchet100_alerted",
    "tp3_completed", "trailing_closed", "sl_alerted", "expired_closed", "closed_alerted",
)
_TS_MERGE_FIELDS = (
    "tp1_armed_ts_ms", "tp1_be_armed_ts_ms", "long_be_armed_ts_ms", "long_lock15_armed_ts_ms",
    "long_ratchet_armed_ts_ms", "tp2_armed_ts_ms", "tp3_armed_ts_ms",
    "be_at", "tp3_at", "sl_at", "expired_at", "closed_at", "last_checked_ts", "peak_ts_ms",
)
_CLOSED_UI_TRIM_FIELDS = frozenset({
    "x_hook_ko", "x_hook_jp", "x_hook_en", "reasons", "entry_low", "entry_high", "swing_high_line",
})
_OPTIONAL_ZERO_FIELDS = frozenset({
    "exit_price", "realized_weighted_pct",
    "tp1_armed_ts_ms", "tp1_be_armed_ts_ms", "long_be_armed_ts_ms", "long_lock15_armed_ts_ms",
    "long_ratchet_armed_ts_ms", "tp2_armed_ts_ms", "tp3_armed_ts_ms",
    "be_at", "tp3_at", "sl_at", "expired_at", "closed_at", "last_checked_ts",
    "entry_low", "entry_high", "swing_high_line",
    "oi_m", "oi_ratio", "turnover_m", "hold_minutes",
})


def is_long_record(rec):
    """단기(TRACK_A/B/C 등) vs 장기(TRACK_D) 레코드 판별"""
    if not isinstance(rec, dict):
        return False
    return bool(rec.get("is_long_term") or str(rec.get("track_type", "")).upper() == "TRACK_D")


def _is_closed_record(rec):
    if not isinstance(rec, dict):
        return False
    return bool(
        rec.get("sl_alerted")
        or rec.get("tp3_completed")
        or rec.get("trailing_closed")
        or rec.get("expired_closed")
        or rec.get("closed_alerted")
    )


def _get_record_anchor_ts(rec):
    if not isinstance(rec, dict):
        return 0
    return max(
        int(to_float(rec.get("created_at"), 0)),
        int(to_float(rec.get("closed_at"), 0)),
        int(to_float(rec.get("sl_at"), 0)),
        int(to_float(rec.get("tp3_at"), 0)),
        int(to_float(rec.get("be_at"), 0)),
        int(to_float(rec.get("expired_at"), 0)),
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


def serialize_compact_state_lines(state_obj):
    """엔트리당 1줄 압축 직렬화 (표준 JSON 100% 호환 + Git diff·용량 최소화)"""
    sections = ("tracked", "alert_history", "sl_history", "signal_episodes")
    extra_keys = [k for k in state_obj.keys() if k not in sections]
    ordered_keys = list(sections) + extra_keys

    lines = ["{"]
    for idx, sec_key in enumerate(ordered_keys):
        sec_val = state_obj.get(sec_key)
        comma = "," if idx < len(ordered_keys) - 1 else ""
        if not isinstance(sec_val, dict) or not sec_val:
            lines.append(f'  {json.dumps(sec_key, ensure_ascii=False)}: {json.dumps(sec_val or {}, ensure_ascii=False, separators=(",", ":"))}{comma}')
            continue

        if sec_key in ("signal_episodes", "sl_history"):
            items_sorted = sorted(
                sec_val.items(),
                key=lambda kv: (
                    int(to_float((kv[1] or {}).get("created_at") if isinstance(kv[1], dict) else 0, 0)),
                    str(kv[0]),
                ),
            )
        else:
            items_sorted = sorted(sec_val.items(), key=lambda kv: str(kv[0]))

        lines.append(f'  {json.dumps(sec_key, ensure_ascii=False)}: {{')
        total_items = len(items_sorted)
        for item_idx, (ik, iv) in enumerate(items_sorted):
            item_comma = "," if item_idx < total_items - 1 else ""
            k_json = json.dumps(str(ik), ensure_ascii=False)
            v_json = json.dumps(iv, ensure_ascii=False, separators=(",", ":"))
            lines.append(f"    {k_json}: {v_json}{item_comma}")
        lines.append(f"  }}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _write_text_atomic(path, text):
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def _write_json_atomic(path, obj, compact_lines=False):
    if compact_lines and isinstance(obj, dict):
        return _write_text_atomic(path, serialize_compact_state_lines(obj))
    try:
        payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return False
    return _write_text_atomic(path, payload)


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
    - 단기 포지션: tracked 안전상한 30일 + 원장 보존 마감일 기준 16일 (분석기 14일 + 주간리포트 7일 커버)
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
        is_long_t = is_long_record(t_item)

        p_rec = pruned.get(sym)
        if isinstance(p_rec, dict) and c_at <= int(to_float(p_rec.get("created_at"), 0)):
            del tracked[sym]
            continue

        if is_stock_or_tradfi_symbol(sym) or is_tradfi_ticker(base_c) or (rwa_set and base_c in rwa_set):
            _record_pruned_tracked(state, sym, c_at, now_ts)
            del tracked[sym]
            continue

        is_done = _is_closed_record(t_item)
        done_ts = int(to_float(t_item.get("closed_at") or t_item.get("sl_at") or t_item.get("tp3_at") or t_item.get("be_at") or t_item.get("expired_at") or c_at, c_at))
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
            ret_limit = LONGTERM_EPISODE_RETENTION_SEC if is_long_record(ep) else EPISODE_RETENTION_SEC
            anchor_ts = _get_record_anchor_ts(ep)
            if anchor_ts > 0 and (now_ts - anchor_ts) > ret_limit:
                del signal_episodes[ep_k]
                continue
        signal_episodes[ep_k] = sanitize_flags_by_mfe(ep)
        if sym_ep and c_at > int(to_float(alert_history.get(sym_ep), 0)) and (now_ts - c_at) <= 172800:
            alert_history[sym_ep] = c_at


def _merge_position_record(dst, src):
    """tracked / signal_episodes 레코드 공용 무손실 단방향 병합"""
    dst["max_high_price"] = max(to_float(dst.get("max_high_price")), to_float(src.get("max_high_price")))
    dst["max_favorable_pct"] = max(to_float(dst.get("max_favorable_pct")), to_float(src.get("max_favorable_pct")))
    dst["stop_price"] = max(to_float(dst.get("stop_price")), to_float(src.get("stop_price")))
    if is_long_record(src):
        dst["is_long_term"] = True

    dst_close_ts = max(int(to_float(dst.get(k), 0)) for k in ("closed_at", "tp3_at", "sl_at", "be_at", "expired_at", "last_checked_ts"))
    src_close_ts = max(int(to_float(src.get(k), 0)) for k in ("closed_at", "tp3_at", "sl_at", "be_at", "expired_at", "last_checked_ts"))

    src_exit = to_float(src.get("exit_price"), 0.0)
    dst_exit = to_float(dst.get("exit_price"), 0.0)
    if src_exit > 0 and (dst_exit <= 0 or src_close_ts >= dst_close_ts):
        dst["exit_price"] = src_exit

    src_rw = to_float(src.get("realized_weighted_pct"), 0.0)
    dst_rw = to_float(dst.get("realized_weighted_pct"), 0.0)
    if abs(src_rw) > 0 and (abs(dst_rw) == 0 or src_close_ts >= dst_close_ts):
        dst["realized_weighted_pct"] = src_rw

    if src.get("close_type") and (not dst.get("close_type") or src_close_ts >= dst_close_ts):
        dst["close_type"] = str(src.get("close_type"))
    if src.get("display_tps") and not dst.get("display_tps"):
        dst["display_tps"] = list(src.get("display_tps"))

    for num_k in ("turnover_m", "oi_m", "oi_ratio"):
        if to_float(src.get(num_k), 0.0) > 0 and to_float(dst.get(num_k), 0.0) <= 0:
            dst[num_k] = to_float(src.get(num_k))
    for str_k in ("x_hook_ko", "x_hook_jp", "x_hook_en", "sub_strategy", "snapshot_path", "recipe_path"):
        if src.get(str_k) and not dst.get(str_k):
            dst[str_k] = src.get(str_k)
    if src.get("reasons") and not dst.get("reasons"):
        dst["reasons"] = src.get("reasons")
    for tk_ts in _TS_MERGE_FIELDS:
        m_ts = max(int(to_float(dst.get(tk_ts), 0)), int(to_float(src.get(tk_ts), 0)))
        if m_ts > 0:
            dst[tk_ts] = m_ts
    for fg in ALL_LOCK_FLAGS:
        if src.get(fg) or dst.get(fg):
            dst[fg] = True
    if int(to_float(src.get("hold_minutes"), 0)) > int(to_float(dst.get("hold_minutes"), 0)):
        dst["hold_minutes"] = int(to_float(src.get("hold_minutes"), 0))
    return sanitize_flags_by_mfe(dst)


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
            base_state["sl_history"][k] = dict(v)
    for s, h_list in (incoming_state.get("oi_snapshot") or {}).items():
        if not is_stock_or_tradfi_symbol(s) and isinstance(h_list, list):
            cur_list = base_state.setdefault("oi_snapshot", {}).get(s, [])
            by_ts = {int(x[0]): x for x in cur_list + h_list if isinstance(x, list) and len(x) == 3}
            base_state["oi_snapshot"][s] = [by_ts[t] for t in sorted(by_ts.keys())][-8:]

    for ek, ev in (incoming_state.get("signal_episodes") or {}).items():
        if not isinstance(ev, dict) or is_stock_or_tradfi_symbol(ev.get("symbol", "")):
            continue
        ev_c = sanitize_flags_by_mfe(dict(ev))
        sym_e = str(ev_c.get("symbol", "")).upper()
        c_e = int(to_float(ev_c.get("created_at"), 0))
        if sym_e and c_e > 0:
            base_state["alert_history"][sym_e] = max(int(base_state["alert_history"].get(sym_e, 0)), c_e)
        p = base_state["signal_episodes"].get(ek)
        if not isinstance(p, dict):
            base_state["signal_episodes"][ek] = ev_c
        else:
            base_state["signal_episodes"][ek] = _merge_position_record(p, ev_c)

    for s, tv in (incoming_state.get("tracked") or {}).items():
        if not isinstance(tv, dict) or is_stock_or_tradfi_symbol(s):
            continue
        tv_c = sanitize_flags_by_mfe(dict(tv))
        c_t = int(to_float(tv_c.get("created_at"), 0))
        p_rec = pruned.get(s)
        if isinstance(p_rec, dict) and c_t <= int(to_float(p_rec.get("created_at"), 0)):
            continue
        if c_t > 0:
            base_state["alert_history"][s] = max(int(base_state["alert_history"].get(s, 0)), c_t)
        pt = base_state["tracked"].get(s)
        if not isinstance(pt, dict) or c_t > int(to_float(pt.get("created_at"), 0)):
            base_state["tracked"][s] = tv_c
        elif c_t == int(to_float(pt.get("created_at"), 0)):
            base_state["tracked"][s] = _merge_position_record(pt, tv_c)

    # tracked <-> signal_episodes 간 잠금 플래그·타임스탬프 상호 보완 동기화
    for s, cur_t in (base_state.get("tracked") or {}).items():
        if not isinstance(cur_t, dict):
            continue
        ep_ref = base_state["signal_episodes"].get(f"{s}_{int(to_float(cur_t.get('created_at'), 0))}")
        if isinstance(ep_ref, dict):
            _merge_position_record(cur_t, ep_ref)
            _merge_position_record(ep_ref, cur_t)

    inc_wm = incoming_state.get("weekly_meta")
    if isinstance(inc_wm, dict) and inc_wm:
        cur_wm = base_state.setdefault("weekly_meta", {})
        for wk_k, wk_v in inc_wm.items():
            prev_w = cur_wm.get(wk_k)
            if isinstance(wk_v, dict) and isinstance(prev_w, dict):
                cur_w_ts = max(int(to_float(prev_w.get("updated_at"), 0)), int(to_float(prev_w.get("published_at"), 0)))
                inc_w_ts = max(int(to_float(wk_v.get("updated_at"), 0)), int(to_float(wk_v.get("published_at"), 0)))
                if inc_w_ts >= cur_w_ts:
                    merged_w = dict(prev_w)
                    merged_w.update(copy.deepcopy(wk_v))
                    cur_wm[wk_k] = merged_w
            elif isinstance(wk_v, (int, float)) and not isinstance(wk_v, bool) and isinstance(prev_w, (int, float)) and not isinstance(prev_w, bool):
                cur_wm[wk_k] = max(prev_w, wk_v)
            elif wk_v is not None and (prev_w is None or wk_v):
                cur_wm[wk_k] = copy.deepcopy(wk_v) if isinstance(wk_v, (dict, list)) else wk_v
    return base_state


def _sync_memory_state_in_place(target_state, fresh_state):
    """Git 병합 직후 main() 메모리의 state 및 하위 딕셔너리 참조를 제자리(in-place) 최신화"""
    if not isinstance(target_state, dict) or not isinstance(fresh_state, dict):
        return
    for key in ("tracked", "alert_history", "sl_history", "signal_episodes", "oi_snapshot", "_pruned_tracked", "weekly_meta"):
        sub_t = target_state.setdefault(key, {})
        sub_f = fresh_state.get(key)
        if isinstance(sub_t, dict) and isinstance(sub_f, dict):
            sub_t.clear()
            sub_t.update(copy.deepcopy(sub_f))


def _compact_state_record(rec, trim_closed_ui=False):
    """불필요한 False·빈문자열·빈배열·0 기본값 제거 (모든 .get() 소비자 무손실 호환)"""
    if not isinstance(rec, dict):
        return rec
    out = {}
    for k, v in rec.items():
        if trim_closed_ui and k in _CLOSED_UI_TRIM_FIELDS:
            continue
        if v is None or v is False:
            continue
        if isinstance(v, str) and not v:
            continue
        if isinstance(v, (list, dict)) and not v:
            continue
        if not isinstance(v, bool) and k in _OPTIONAL_ZERO_FIELDS and isinstance(v, (int, float)) and v == 0:
            continue
        out[k] = v
    return out


def split_and_compact_state(state, now_ts=None):
    """단기/장기(TRACK_D) 분리 + 무손실 경량화"""
    if now_ts is None:
        now_ts = int(time.time())
    short_s = {"tracked": {}, "alert_history": {}, "sl_history": {}, "signal_episodes": {}}
    long_s = {"tracked": {}, "alert_history": {}, "sl_history": {}, "signal_episodes": {}}

    tracked = state.get("tracked") or {}
    episodes = state.get("signal_episodes") or {}
    sl_history = state.get("sl_history") or {}
    alert_history = state.get("alert_history") or {}

    active_ep_keys = set()
    long_syms_recent = set()
    for sym, tv in tracked.items():
        if not isinstance(tv, dict):
            continue
        c_v = int(to_float(tv.get("created_at"), 0))
        if c_v > 0:
            active_ep_keys.add(f"{sym}_{c_v}")
        comp_t = _compact_state_record(tv, trim_closed_ui=False)
        if is_long_record(tv):
            long_s["tracked"][sym] = comp_t
            long_syms_recent.add(str(sym).upper())
        else:
            short_s["tracked"][sym] = comp_t

    # 최근 포착/영상 테스트(--test-chart/--test-video)용 최신 3건은 UI 문구 보존
    ranked_eps = sorted(
        [(ek, ev) for ek, ev in episodes.items() if isinstance(ev, dict)],
        key=lambda kv: int(to_float(kv[1].get("created_at"), 0)),
        reverse=True,
    )
    protected_recent_keys = {ek for ek, _ in ranked_eps[:3]}

    long_ep_keys = set()
    for ek, ev in episodes.items():
        if not isinstance(ev, dict):
            continue
        is_long_ep = is_long_record(ev)
        if is_long_ep:
            long_ep_keys.add(ek)
            sym_up = str(ev.get("symbol", "")).upper()
            c_e = int(to_float(ev.get("created_at"), 0))
            if sym_up and (now_ts - c_e) <= 172800:
                long_syms_recent.add(sym_up)

        anchor_ts = _get_record_anchor_ts(ev)
        can_trim_ui = (
            ek not in active_ep_keys
            and ek not in protected_recent_keys
            and _is_closed_record(ev)
            and anchor_ts > 0
            and (now_ts - anchor_ts) > CLOSED_UI_TRIM_AGE_SEC
        )
        comp_e = _compact_state_record(ev, trim_closed_ui=can_trim_ui)
        target_eps = long_s["signal_episodes"] if is_long_ep else short_s["signal_episodes"]
        target_eps[ek] = comp_e

    for sl_k, sl_v in sl_history.items():
        if not isinstance(sl_v, dict):
            continue
        is_long_sl = is_long_record(sl_v) or (sl_k in long_ep_keys)
        comp_sl = _compact_state_record(sl_v, trim_closed_ui=False)
        target_sl = long_s["sl_history"] if is_long_sl else short_s["sl_history"]
        target_sl[sl_k] = comp_sl

    for h_sym, h_ts in alert_history.items():
        sym_up = str(h_sym).upper()
        if sym_up in long_syms_recent:
            long_s["alert_history"][h_sym] = h_ts
        else:
            short_s["alert_history"][h_sym] = h_ts

    if isinstance(state.get("weekly_meta"), dict) and state.get("weekly_meta"):
        short_s["weekly_meta"] = copy.deepcopy(state["weekly_meta"])

    return short_s, long_s


def _build_git_clean_state(state):
    """Git 저장용 경량 상태 생성 (휘발성 oi_snapshot·런타임 툼스톤 제외)"""
    out = {
        "tracked": state.get("tracked") or {},
        "alert_history": state.get("alert_history") or {},
        "sl_history": state.get("sl_history") or {},
        "signal_episodes": state.get("signal_episodes") or {},
    }
    if isinstance(state.get("weekly_meta"), dict) and state.get("weekly_meta"):
        out["weekly_meta"] = state["weekly_meta"]
    return out


def _without_heartbeat(rec):
    return {k: v for k, v in rec.items() if k not in ("last_checked_ts", "hold_minutes")}


def _should_sync_long_state(new_long_clean, remote_long_raw, now_ts):
    """
    장기 추적(TRACK_D) 포지션이 단지 5분 폴링 시각(last_checked_ts/hold_minutes)만 바뀐 경우
    불필요한 5분 주기 Git 커밋을 생략하고 6시간 하트비트 또는 실제 지표·플래그 변동 시에만 동기화
    """
    if not isinstance(remote_long_raw, dict) or not remote_long_raw:
        return True
    for sec in ("alert_history", "sl_history"):
        if (new_long_clean.get(sec) or {}) != (remote_long_raw.get(sec) or {}):
            return True

    new_eps = new_long_clean.get("signal_episodes") or {}
    rem_eps = remote_long_raw.get("signal_episodes") or {}
    if set(new_eps.keys()) != set(rem_eps.keys()):
        return True
    for ek, nv in new_eps.items():
        rv = rem_eps.get(ek)
        if not isinstance(nv, dict) or not isinstance(rv, dict):
            return True
        if _without_heartbeat(nv) != _without_heartbeat(rv):
            return True

    new_tr = new_long_clean.get("tracked") or {}
    rem_tr = remote_long_raw.get("tracked") or {}
    if set(new_tr.keys()) != set(rem_tr.keys()):
        return True

    for sym, nv in new_tr.items():
        rv = rem_tr.get(sym)
        if not isinstance(nv, dict) or not isinstance(rv, dict):
            return True
        nv_last = int(to_float(nv.get("last_checked_ts"), 0))
        rv_last = int(to_float(rv.get("last_checked_ts"), 0))
        if rv_last <= 0 or (now_ts - rv_last) >= LONG_HEARTBEAT_SYNC_SEC or nv_last <= 0:
            return True
        if _without_heartbeat(nv) != _without_heartbeat(rv):
            return True
    return False


def load_state():
    merged = {
        "tracked": {}, "alert_history": {}, "sl_history": {},
        "signal_episodes": {}, "oi_snapshot": {}, "_pruned_tracked": {},
        "weekly_meta": {},
    }
    _merge_state_dicts(merged, _read_json(LOCAL_RUNTIME_CACHE))
    for path in READ_STATE_FILES:
        if path != LOCAL_RUNTIME_CACHE:
            _merge_state_dicts(merged, _read_json(path))
    return merged


def save_state(state):
    """전체 런타임 상태는 OS 임시 캐시에, Git용 상태는 단기/장기 분리 파일로 저장"""
    _write_json_atomic(LOCAL_RUNTIME_CACHE, state)
    short_s, long_s = split_and_compact_state(state, now_ts=int(time.time()))
    _write_json_atomic(SHORT_STATE_FILE, short_s, compact_lines=True)
    _write_json_atomic(LONGTERM_STATE_FILE, long_s, compact_lines=True)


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
    for tk_ts in _TS_MERGE_FIELDS:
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
        "tp1_armed_ts_ms": int(to_float(t_item.get("tp1_armed_ts_ms"), 0)),
        "tp1_be_armed_ts_ms": int(to_float(t_item.get("tp1_be_armed_ts_ms"), 0)),
        "long_be_armed_ts_ms": int(to_float(t_item.get("long_be_armed_ts_ms"), 0)),
        "long_lock15_armed_ts_ms": int(to_float(t_item.get("long_lock15_armed_ts_ms"), 0)),
        "long_ratchet_armed_ts_ms": int(to_float(t_item.get("long_ratchet_armed_ts_ms"), 0)),
        "tp2_armed_ts_ms": int(to_float(t_item.get("tp2_armed_ts_ms"), 0)),
        "tp3_armed_ts_ms": int(to_float(t_item.get("tp3_armed_ts_ms"), 0)),
        "be_at": int(to_float(t_item.get("be_at"), 0)),
        "tp3_at": int(to_float(t_item.get("tp3_at"), 0)),
        "sl_at": int(to_float(t_item.get("sl_at"), 0)),
        "expired_at": int(to_float(t_item.get("expired_at"), 0)),
        "closed_at": int(to_float(t_item.get("closed_at"), 0)),
        "close_type": str(t_item.get("close_type") or prev.get("close_type") or ""),
        "snapshot_path": str(t_item.get("snapshot_path") or prev.get("snapshot_path") or ""),
        "recipe_path": str(t_item.get("recipe_path") or prev.get("recipe_path") or ""),
        "display_tps": list(t_item.get("display_tps") or prev.get("display_tps") or []),
        "last_checked_ts": int(to_float(t_item.get("last_checked_ts"), 0)),
        **{fg: bool(t_item.get(fg, False)) for fg in ALL_LOCK_FLAGS},
    }


_LIVE_V2_SNAPSHOT_RE = re.compile(r"^([A-Z0-9]+USDT)_(\d{10,12})\.png$")
_LIVE_V2_RECIPE_RE = re.compile(r"^([A-Z0-9]+USDT)_(\d{10,12})_signal\.json$")
V2_SNAPSHOTS_DIR = "snapshots"
V2_RECIPES_DIR = "audio_recipes"


def _parse_v2_artifact_ts(rel_dir, fname):
    pat = _LIVE_V2_SNAPSHOT_RE if rel_dir == V2_SNAPSHOTS_DIR else _LIVE_V2_RECIPE_RE
    m = pat.match(str(fname or ""))
    if not m:
        return None
    try:
        return int(m.group(2))
    except Exception:
        return None


def _collect_new_v2_artifacts(work_root=".", remote_paths=None, now_ts=None, retention_sec=None):
    """git reset --hard 전 로컬에 새로 생성된 실전 V2 스냅샷·레시피 바이트를 메모리 스테이징"""
    rem = set(remote_paths or ())
    now_v = int(now_ts if now_ts is not None else time.time())
    ret_sec = int(retention_sec if retention_sec is not None else getattr(cfg, "V2_ARTIFACT_RETENTION_SEC", EPISODE_RETENTION_SEC))
    staged = {}
    for rel_dir in (V2_SNAPSHOTS_DIR, V2_RECIPES_DIR):
        abs_dir = os.path.join(work_root, rel_dir)
        if not os.path.isdir(abs_dir):
            continue
        try:
            names = sorted(os.listdir(abs_dir))
        except Exception:
            continue
        for fn in names:
            ts_val = _parse_v2_artifact_ts(rel_dir, fn)
            if ts_val is None:
                continue
            if ret_sec > 0 and (now_v - ts_val) > ret_sec:
                continue
            rel_posix = f"{rel_dir}/{fn}"
            if rel_posix in rem:
                continue
            abs_p = os.path.join(abs_dir, fn)
            if not os.path.isfile(abs_p):
                continue
            try:
                with open(abs_p, "rb") as rf:
                    staged[rel_posix] = rf.read()
            except Exception:
                pass
    return staged


def _stage_and_prune_v2_artifacts(staged_new, now_ts=None, work_root=".", remote_paths=None, retention_sec=None, max_per_dir=None):
    """git reset --hard 후 신규 V2 산출물 복원·git add + 보존기간(16일)/개수(60건) 초과분 자동 정리"""
    now_v = int(now_ts if now_ts is not None else time.time())
    rem = set(remote_paths or ())
    ret_sec = int(retention_sec if retention_sec is not None else getattr(cfg, "V2_ARTIFACT_RETENTION_SEC", EPISODE_RETENTION_SEC))
    max_n = int(max_per_dir if max_per_dir is not None else getattr(cfg, "V2_MAX_TRACKED_ARTIFACTS", 60))

    added_paths = []
    for rel_posix, raw_bytes in (staged_new or {}).items():
        abs_p = os.path.join(work_root, *rel_posix.split("/"))
        os.makedirs(os.path.dirname(abs_p), exist_ok=True)
        tmp_p = f"{abs_p}.tmp.{os.getpid()}"
        try:
            with open(tmp_p, "wb") as wf:
                wf.write(raw_bytes)
                wf.flush()
            os.replace(tmp_p, abs_p)
            added_paths.append(rel_posix)
        except Exception:
            try:
                if os.path.exists(tmp_p):
                    os.remove(tmp_p)
            except Exception:
                pass
    if added_paths:
        subprocess.run(["git", "add", "--"] + added_paths, check=False, timeout=20)

    pruned_git = []
    for rel_dir in (V2_SNAPSHOTS_DIR, V2_RECIPES_DIR):
        abs_dir = os.path.join(work_root, rel_dir)
        if not os.path.isdir(abs_dir):
            continue
        entries = []
        try:
            for fn in os.listdir(abs_dir):
                ts_val = _parse_v2_artifact_ts(rel_dir, fn)
                if ts_val is None:
                    continue
                entries.append((ts_val, fn, f"{rel_dir}/{fn}", os.path.join(abs_dir, fn)))
        except Exception:
            continue
        entries.sort(key=lambda x: (x[0], x[1]), reverse=True)
        for idx, (ts_val, _fn, rel_posix, abs_p) in enumerate(entries):
            is_expired = ret_sec > 0 and (now_v - ts_val) > ret_sec
            is_overflow = max_n > 0 and idx >= max_n
            if is_expired or is_overflow:
                if rel_posix in rem or rel_posix in added_paths:
                    pruned_git.append(rel_posix)
                else:
                    try:
                        if os.path.exists(abs_p):
                            os.remove(abs_p)
                    except Exception:
                        pass
    if pruned_git:
        subprocess.run(["git", "rm", "-f", "--ignore-unmatch", "--"] + pruned_git, check=False, timeout=20)
    return added_paths, pruned_git


def _git_sync_state(state_ref=None):
    """
    [단기/장기 분리 Git 동기화 + 레거시 bot_state.json 자동 흡수·정리 + V2 스냅샷·레시피 동기화 + 메모리 state 제자리 재동기화]
    """
    is_ci = os.getenv("GITHUB_ACTIONS", "").lower() == "true"
    if not is_ci:
        return True

    try:
        subprocess.run(["git", "config", "--local", "user.email", "actions@github.com"], check=False, timeout=15)
        subprocess.run(["git", "config", "--local", "user.name", "GitHub Actions"], check=False, timeout=15)
        for attempt in range(4):
            fetch_r = subprocess.run(["git", "fetch", "origin", "main"], capture_output=True, text=True, check=False, timeout=45)
            if fetch_r.returncode != 0:
                print(f"[Git 동기화 경고 attempt={attempt + 1}] git fetch 실패 (rc={fetch_r.returncode}): {(fetch_r.stderr or fetch_r.stdout or '').strip()[:240]}")
                time.sleep(2.0)
                continue

            now_sync = int(time.time())
            ls_v2 = subprocess.run(
                ["git", "ls-tree", "-r", "--name-only", "origin/main", V2_SNAPSHOTS_DIR, V2_RECIPES_DIR],
                capture_output=True, text=True, check=False, timeout=20,
            )
            remote_v2_paths = {ln.strip() for ln in (ls_v2.stdout or "").splitlines() if ln.strip()} if ls_v2.returncode == 0 else set()
            staged_v2_new = _collect_new_v2_artifacts(".", remote_paths=remote_v2_paths, now_ts=now_sync)

            loc_dict = load_state()
            remote_long_parsed = None
            for rf in (SHORT_STATE_FILE, LONGTERM_STATE_FILE, STATE_FILE, LEGACY_DUPLICATE_STATE_FILE):
                show_res = subprocess.run(["git", "show", f"origin/main:{rf}"], capture_output=True, text=True, check=False, timeout=20)
                if show_res.returncode == 0 and show_res.stdout:
                    try:
                        parsed_rf = json.loads(show_res.stdout)
                        if isinstance(parsed_rf, dict):
                            if rf == LONGTERM_STATE_FILE:
                                remote_long_parsed = parsed_rf
                            loc_dict = _merge_state_dicts(loc_dict, parsed_rf)
                    except Exception:
                        pass

            _apply_state_cleanup(loc_dict, now_sync)
            _write_json_atomic(LOCAL_RUNTIME_CACHE, loc_dict)

            short_clean, long_clean = split_and_compact_state(loc_dict, now_ts=now_sync)
            sync_long = _should_sync_long_state(long_clean, remote_long_parsed, now_sync)

            if not _write_json_atomic(GIT_SHORT_STAGE_TMP, short_clean, compact_lines=True):
                time.sleep(1.5)
                continue
            if sync_long and not _write_json_atomic(GIT_LONG_STAGE_TMP, long_clean, compact_lines=True):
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

            reset_r = subprocess.run(["git", "reset", "--hard", "origin/main"], capture_output=True, text=True, check=False, timeout=30)
            if reset_r.returncode != 0:
                print(f"[Git 동기화 경고 attempt={attempt + 1}] git reset 실패 (rc={reset_r.returncode}): {(reset_r.stderr or reset_r.stdout or '').strip()[:240]}")
                time.sleep(2.0)
                continue

            if not os.path.exists(GIT_SHORT_STAGE_TMP):
                time.sleep(1.5)
                continue
            with open(GIT_SHORT_STAGE_TMP, "r", encoding="utf-8") as s_short:
                short_txt = s_short.read()
            if not _write_text_atomic(SHORT_STATE_FILE, short_txt):
                time.sleep(1.5)
                continue
            subprocess.run(["git", "add", SHORT_STATE_FILE], check=False, timeout=20)

            if sync_long and os.path.exists(GIT_LONG_STAGE_TMP):
                with open(GIT_LONG_STAGE_TMP, "r", encoding="utf-8") as s_long:
                    long_txt = s_long.read()
                if not _write_text_atomic(LONGTERM_STATE_FILE, long_txt):
                    time.sleep(1.5)
                    continue
                subprocess.run(["git", "add", LONGTERM_STATE_FILE], check=False, timeout=20)

            for legacy_f in (STATE_FILE, LEGACY_DUPLICATE_STATE_FILE):
                if legacy_f not in (SHORT_STATE_FILE, LONGTERM_STATE_FILE) and os.path.exists(legacy_f):
                    subprocess.run(["git", "rm", "-f", "--ignore-unmatch", legacy_f], check=False, timeout=20)

            if pm_merged and os.path.exists(GIT_PM_STAGE_TMP):
                with open(GIT_PM_STAGE_TMP, "r", encoding="utf-8") as ps:
                    pm_txt = ps.read()
                with open(POSTMORTEM_DB_FILE, "w", encoding="utf-8") as pd_f:
                    pd_f.write(pm_txt)
                subprocess.run(["git", "add", POSTMORTEM_DB_FILE], check=False, timeout=20)
                if postmortem is not None and hasattr(postmortem, "invalidate_cache"):
                    postmortem.invalidate_cache()

            _stage_and_prune_v2_artifacts(staged_v2_new, now_ts=now_sync, work_root=".", remote_paths=remote_v2_paths)

            if subprocess.run(["git", "diff", "--staged", "--quiet"], check=False, timeout=20).returncode != 0:
                commit_r = subprocess.run(
                    ["git", "commit", "-m", "chore: update scanner state [skip ci]"],
                    capture_output=True, text=True, check=False, timeout=30,
                )
                if commit_r.returncode != 0:
                    print(f"[Git 동기화 경고 attempt={attempt + 1}] git commit 실패 (rc={commit_r.returncode}): {(commit_r.stderr or commit_r.stdout or '').strip()[:240]}")
                    time.sleep(2.0 + attempt)
                    continue
                push_r = subprocess.run(["git", "push", "origin", "HEAD:main"], capture_output=True, text=True, check=False, timeout=45)
                if push_r.returncode == 0:
                    _sync_memory_state_in_place(state_ref, loc_dict)
                    return True
                print(f"[Git 동기화 경고 attempt={attempt + 1}] git push 실패 (rc={push_r.returncode}): {(push_r.stderr or push_r.stdout or '').strip()[:240]}")
            else:
                _sync_memory_state_in_place(state_ref, loc_dict)
                return True
            time.sleep(2.0 + attempt)
    except Exception as e:
        print(f"[Git 동기화 예외] {e}")
        traceback.print_exc()
    return False


def _ensure_synced_before_alert(state_ref=None):
    if _git_sync_state(state_ref=state_ref):
        return True
    time.sleep(2.0)
    return _git_sync_state(state_ref=state_ref)
# === END OF FILE ===
