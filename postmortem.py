import os
import json
import time
import threading
from collections import Counter
from datetime import datetime

import config as cfg
from config import (
    KST,
    POSTMORTEM_DB_FILE,
    ROUNDTRIP_FEE_SLIPPAGE_PCT,
    to_float as _to_float,
)

RETENTION_SEC = 21 * 86400
ACTIVE_LEARNING_WINDOW_SEC = 14 * 86400
ENGINE_VER = "v4"
MAX_PENALTY_CAP = 12
FEE_SLIPPAGE_PCT = 0.0
LOWVOL_EXEMPT_TRACKS = {"TRACK_D", "TRACK_C", "TRACK_F", "TRACK_G"}

_DB_LOCK = threading.RLock()
_DB_MEM_CACHE = {"mtime": -1.0, "ts": 0.0, "data": None}
_TOXIC_MEM_CACHE = {"updated_at": -1, "ts": 0.0, "data": {}}


def get_kst_block(ts=None):
    """KST 기준 3시간 단위 세션 블록 문자열 반환 (예: '09-12')"""
    dt = datetime.fromtimestamp(int(ts), tz=KST) if ts else datetime.now(KST)
    start_h = (dt.hour // 3) * 3
    return f"{start_h:02d}-{start_h + 3:02d}"


def invalidate_cache():
    """Git 동기화 직후 메모리 캐시를 즉시 무효화해 최신 원격 DB 반영"""
    with _DB_LOCK:
        _DB_MEM_CACHE.update({"mtime": -1.0, "ts": 0.0, "data": None})
        _TOXIC_MEM_CACHE.update({"updated_at": -1, "ts": 0.0, "data": {}})


def _calc_actual_sl_pct(rec):
    """실정산 손실률(actual_sl_pct) 누락 시 진입가·이탈가 기준으로 정확 산출"""
    saved = _to_float(rec.get("actual_sl_pct"), 0.0)
    if saved < 0.0:
        return round(saved, 2)
    entry_p = _to_float(rec.get("entry_price"), 0.0)
    trig_p = _to_float(rec.get("sl_trigger_price") or rec.get("stop_price"), 0.0)
    if entry_p > 0.0 and trig_p > 0.0:
        return round((trig_p - entry_p) / entry_p * 100.0, 2)
    tk = str(rec.get("track_type", "TRACK_A")).upper()
    sl_pct = _to_float(rec.get("sl_pct"), 20.0 if tk == "TRACK_D" else 6.0)
    return round(-abs(sl_pct), 2)


def _get_funding_8h(item):
    """8H 환산 펀딩비 우선 조회 (누락 시 원시 funding_pct 폴백)."""
    if not isinstance(item, dict):
        return 0.0
    if item.get("funding_8h_pct") is not None:
        return _to_float(item.get("funding_8h_pct"), 0.0)
    return _to_float(item.get("funding_pct"), 0.0)


def _normalize_sl_record(rec):
    """손절 레코드 핵심 수치 정규화 (누락 actual_sl_pct 보충 · 부동소수점 노이즈 정리)"""
    out = dict(rec)
    out["actual_sl_pct"] = _calc_actual_sl_pct(out)
    if "funding_pct" in out:
        out["funding_pct"] = round(_to_float(out.get("funding_pct"), 0.0), 6)
    if "funding_8h_pct" in out and out.get("funding_8h_pct") is not None:
        out["funding_8h_pct"] = round(_to_float(out.get("funding_8h_pct"), 0.0), 6)
    return out


def _load_db_unlocked(use_cache=True):
    now = time.time()
    file_exists = os.path.exists(POSTMORTEM_DB_FILE)
    mtime = os.path.getmtime(POSTMORTEM_DB_FILE) if file_exists else -1.0

    if use_cache and _DB_MEM_CACHE["data"] is not None:
        if _DB_MEM_CACHE["mtime"] == mtime and (now - _DB_MEM_CACHE["ts"]) < 120.0:
            return _DB_MEM_CACHE["data"]

    data = {"records": [], "wins": [], "updated_at": 0, "engine_ver": ENGINE_VER}
    if file_exists:
        try:
            with open(POSTMORTEM_DB_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                if not isinstance(raw.get("records"), list):
                    raw["records"] = []
                if not isinstance(raw.get("wins"), list):
                    raw["wins"] = []
                data = raw
        except Exception:
            pass

    _DB_MEM_CACHE.update({"mtime": mtime, "ts": now, "data": data})
    return data


def _save_db_unlocked(data):
    tmp = f"{POSTMORTEM_DB_FILE}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, POSTMORTEM_DB_FILE)
        mtime = os.path.getmtime(POSTMORTEM_DB_FILE) if os.path.exists(POSTMORTEM_DB_FILE) else time.time()
        _DB_MEM_CACHE.update({"mtime": mtime, "ts": time.time(), "data": data})
        _TOXIC_MEM_CACHE.update({"updated_at": -1, "ts": 0.0, "data": {}})
    except Exception:
        pass


def merge_postmortem_dbs(local_db, remote_db):
    """원격과 로컬 postmortem_db.json ID 기준 단방향 안전 합집합 병합 (부검 완료·실정산·동결 스냅샷 유실 차단)"""
    now_ts = int(time.time())
    l_db = local_db if isinstance(local_db, dict) else {}
    r_db = remote_db if isinstance(remote_db, dict) else {}
    is_frozen = bool(l_db.get("frozen") or r_db.get("frozen"))

    rec_map = {}
    for src in (r_db.get("records") or [], l_db.get("records") or []):
        for r in src:
            if not isinstance(r, dict):
                continue
            sl_at = int(_to_float(r.get("sl_at"), 0))
            if (not is_frozen) and sl_at > 0 and (now_ts - sl_at) > RETENTION_SEC:
                continue
            r_norm = _normalize_sl_record(r)
            rid = str(r_norm.get("id") or f"{r_norm.get('symbol')}_{r_norm.get('created_at')}")
            prev = rec_map.get(rid)
            if not prev:
                rec_map[rid] = r_norm
            else:
                merged_r = dict(prev)
                for k, v in r_norm.items():
                    if v not in (None, "", [], {}) or k not in merged_r:
                        merged_r[k] = v
                merged_r["max_high_price"] = max(_to_float(prev.get("max_high_price")), _to_float(r_norm.get("max_high_price")))
                merged_r["max_favorable_pct"] = max(_to_float(prev.get("max_favorable_pct")), _to_float(r_norm.get("max_favorable_pct")))
                if _to_float(prev.get("oi_ratio"), 0.0) > 0 and _to_float(merged_r.get("oi_ratio"), 0.0) <= 0:
                    merged_r["oi_ratio"] = _to_float(prev.get("oi_ratio"))
                if prev.get("autopsy_done") and not r_norm.get("autopsy_done"):
                    merged_r["autopsy_done"] = True
                    merged_r["autopsy_type"] = prev.get("autopsy_type", "")
                    merged_r["autopsy_post_high_pct"] = prev.get("autopsy_post_high_pct", 0.0)
                    merged_r["autopsy_post_low_pct"] = prev.get("autopsy_post_low_pct", 0.0)
                    if "autopsy_rebound_from_entry_pct" in prev:
                        merged_r["autopsy_rebound_from_entry_pct"] = prev.get("autopsy_rebound_from_entry_pct", 0.0)
                merged_r["actual_sl_pct"] = _calc_actual_sl_pct(merged_r)
                rec_map[rid] = merged_r

    win_map = {}
    for src in (r_db.get("wins") or [], l_db.get("wins") or []):
        for w in src:
            if not isinstance(w, dict):
                continue
            win_at = int(_to_float(w.get("win_at"), 0))
            if (not is_frozen) and win_at > 0 and (now_ts - win_at) > RETENTION_SEC:
                continue
            wid = str(w.get("id") or f"{w.get('symbol')}_{w.get('created_at')}")
            w_clean = dict(w)
            if "funding_pct" in w_clean:
                w_clean["funding_pct"] = round(_to_float(w_clean.get("funding_pct"), 0.0), 6)
            if "funding_8h_pct" in w_clean and w_clean.get("funding_8h_pct") is not None:
                w_clean["funding_8h_pct"] = round(_to_float(w_clean.get("funding_8h_pct"), 0.0), 6)
            prev_w = win_map.get(wid)
            if not prev_w:
                win_map[wid] = w_clean
            else:
                merged_w = dict(prev_w)
                for k, v in w_clean.items():
                    if v not in (None, "", [], {}) or k not in merged_w:
                        merged_w[k] = v
                merged_w["max_favorable_pct"] = max(_to_float(prev_w.get("max_favorable_pct")), _to_float(w_clean.get("max_favorable_pct")))
                win_map[wid] = merged_w

    recs_sorted = sorted(rec_map.values(), key=lambda x: int(_to_float(x.get("sl_at"), 0)), reverse=True)[:250]
    wins_sorted = sorted(win_map.values(), key=lambda x: int(_to_float(x.get("win_at"), 0)), reverse=True)[:250]

    r_recs = r_db.get("records") if isinstance(r_db.get("records"), list) else []
    r_wins = r_db.get("wins") if isinstance(r_db.get("wins"), list) else []
    base_upd = max(int(_to_float(l_db.get("updated_at"), 0)), int(_to_float(r_db.get("updated_at"), 0)))

    frozen_snap = None
    if isinstance(r_db.get("frozen_snapshot"), dict) and r_db.get("frozen_snapshot"):
        frozen_snap = dict(r_db["frozen_snapshot"])
    elif isinstance(l_db.get("frozen_snapshot"), dict) and l_db.get("frozen_snapshot"):
        frozen_snap = dict(l_db["frozen_snapshot"])
    frozen_at = max(int(_to_float(l_db.get("frozen_at"), 0)), int(_to_float(r_db.get("frozen_at"), 0)))

    content_changed = (
        (recs_sorted != r_recs)
        or (wins_sorted != r_wins)
        or (is_frozen != bool(r_db.get("frozen")))
        or (frozen_snap != r_db.get("frozen_snapshot"))
    )
    final_upd = now_ts if (content_changed or base_upd <= 0) else base_upd

    out = {
        "records": recs_sorted,
        "wins": wins_sorted,
        "updated_at": final_upd,
        "engine_ver": ENGINE_VER,
    }
    if is_frozen:
        out["frozen"] = True
        if frozen_at > 0:
            out["frozen_at"] = frozen_at
        if frozen_snap is not None:
            out["frozen_snapshot"] = frozen_snap
    return out


def classify_sl_cause(sl_item):
    """손절 시점 지표·MFE·보유시간 기반 손절 원인 분류 (8H 펀딩 표준화 · 대폭 반등 후 반납과 즉시 과열 추격 분리)"""
    rsi_v = _to_float(sl_item.get("rsi6_15m"), 50.0)
    vol_m = _to_float(sl_item.get("vol_mult"), 1.0)
    max_f = _to_float(sl_item.get("max_favorable_pct"), 0.0)
    hold_m = int(_to_float(sl_item.get("hold_minutes"), 0))
    fund_v = _get_funding_8h(sl_item)
    chg_24 = _to_float(sl_item.get("change_24h"), 0.0)
    btc_1h = _to_float(sl_item.get("btc_1h_pct"), 0.0)

    if fund_v >= 0.020:
        return "8H 펀딩비 과열 롱 쏠림 함정"
    if chg_24 >= 25.0 and max_f < 3.0:
        return "기상승 고점 추격 진입"
    if rsi_v >= 72.0 and max_f < 8.0:
        return "단기 고점 RSI 과열 추격"
    if btc_1h <= -1.0 and hold_m <= 60:
        return "BTC 역풍 구간 진입"
    if vol_m < 1.8 and max_f < 2.0:
        return "돌파 거래량 부족(가짜 돌파)"
    if hold_m <= 45 and max_f < 1.5:
        return "진입 직후 급락(스탑헌팅/비트 연동)"
    if max_f >= 4.0:
        return f"+{max_f:.1f}% 반등 후 차익 매물 출회"
    return "비트 연동 급락 및 지지선 이탈"


def record_sl_postmortem(sl_payload, now_ts=None):
    if not isinstance(sl_payload, dict):
        return False

    cur_ts = int(now_ts if now_ts is not None else time.time())
    if cfg.is_auto_learning_frozen(cur_ts):
        return False
    sym = str(sl_payload.get("symbol", "")).upper().strip()
    c_at = int(_to_float(sl_payload.get("created_at"), cur_ts))
    sl_at = int(_to_float(sl_payload.get("sl_at"), cur_ts))
    if not sym:
        return False

    rec_id = f"{sym}_{c_at}"
    record = _normalize_sl_record({
        "id": rec_id,
        "engine_ver": ENGINE_VER,
        "symbol": sym,
        "track_type": str(sl_payload.get("track_type", "TRACK_A")),
        "sub_strategy": str(sl_payload.get("sub_strategy") or ""),
        "macro_regime": str(sl_payload.get("macro_regime") or ""),
        "orderflow_state": str(sl_payload.get("orderflow_state") or ""),
        "score": int(_to_float(sl_payload.get("score"), 88)),
        "entry_price": _to_float(sl_payload.get("entry_price")),
        "stop_price": _to_float(sl_payload.get("stop_price")),
        "sl_trigger_price": _to_float(sl_payload.get("sl_trigger_price")),
        "sl_pct": int(round(_to_float(sl_payload.get("sl_pct"), 6))),
        "actual_sl_pct": _to_float(sl_payload.get("actual_sl_pct"), 0.0),
        "created_at": c_at,
        "sl_at": sl_at,
        "hold_minutes": int(_to_float(sl_payload.get("hold_minutes"), 0)),
        "max_high_price": _to_float(sl_payload.get("max_high_price")),
        "max_favorable_pct": _to_float(sl_payload.get("max_favorable_pct")),
        "vol_mult": _to_float(sl_payload.get("vol_mult"), 1.0),
        "rsi6_15m": _to_float(sl_payload.get("rsi6_15m"), 50.0),
        "oi_m": _to_float(sl_payload.get("oi_m"), 0.0),
        "oi_ratio": _to_float(sl_payload.get("oi_ratio"), 0.0),
        "funding_pct": round(_to_float(sl_payload.get("funding_pct"), 0.0), 6),
        "funding_interval_h": round(_to_float(sl_payload.get("funding_interval_h"), 8.0), 2),
        "funding_8h_pct": round(_get_funding_8h(sl_payload), 6),
        "change_24h": _to_float(sl_payload.get("change_24h"), 0.0),
        "btc_1h_pct": _to_float(sl_payload.get("btc_1h_pct"), 0.0),
        "kst_block": str(sl_payload.get("kst_block") or get_kst_block(c_at)),
        "close_type": str(sl_payload.get("close_type") or ""),
        "cause": classify_sl_cause(sl_payload),
        "autopsy_done": False,
        "autopsy_type": "",
        "autopsy_post_high_pct": 0.0,
        "autopsy_post_low_pct": 0.0,
        "autopsy_rebound_from_entry_pct": 0.0,
    })

    with _DB_LOCK:
        db = dict(_load_db_unlocked(use_cache=False))
        if db.get("frozen"):
            return False
        recs = [
            r for r in db.get("records", [])
            if isinstance(r, dict)
            and r.get("id") != rec_id
            and (cur_ts - int(_to_float(r.get("sl_at"), 0))) <= RETENTION_SEC
        ]
        recs.insert(0, record)
        db["records"] = recs[:250]
        db["updated_at"] = cur_ts
        db["engine_ver"] = ENGINE_VER
        _save_db_unlocked(db)
    return True


def record_win_postmortem(win_payload, now_ts=None):
    if not isinstance(win_payload, dict):
        return False

    cur_ts = int(now_ts if now_ts is not None else time.time())
    if cfg.is_auto_learning_frozen(cur_ts):
        return False
    sym = str(win_payload.get("symbol", "")).upper().strip()
    c_at = int(_to_float(win_payload.get("created_at"), cur_ts))
    win_at = int(_to_float(win_payload.get("win_at"), cur_ts))
    if not sym:
        return False

    rec_id = f"{sym}_{c_at}"
    record = {
        "id": rec_id,
        "engine_ver": ENGINE_VER,
        "symbol": sym,
        "track_type": str(win_payload.get("track_type", "TRACK_A")),
        "sub_strategy": str(win_payload.get("sub_strategy") or ""),
        "macro_regime": str(win_payload.get("macro_regime") or ""),
        "orderflow_state": str(win_payload.get("orderflow_state") or ""),
        "close_type": str(win_payload.get("close_type") or ""),
        "score": int(_to_float(win_payload.get("score"), 88)),
        "created_at": c_at,
        "win_at": win_at,
        "max_favorable_pct": _to_float(win_payload.get("max_favorable_pct")),
        "vol_mult": _to_float(win_payload.get("vol_mult"), 1.0),
        "rsi6_15m": _to_float(win_payload.get("rsi6_15m"), 50.0),
        "oi_ratio": _to_float(win_payload.get("oi_ratio"), 0.0),
        "funding_pct": round(_to_float(win_payload.get("funding_pct"), 0.0), 6),
        "funding_interval_h": round(_to_float(win_payload.get("funding_interval_h"), 8.0), 2),
        "funding_8h_pct": round(_get_funding_8h(win_payload), 6),
        "change_24h": _to_float(win_payload.get("change_24h"), 0.0),
        "btc_1h_pct": _to_float(win_payload.get("btc_1h_pct"), 0.0),
        "kst_block": str(win_payload.get("kst_block") or get_kst_block(c_at)),
    }

    with _DB_LOCK:
        db = dict(_load_db_unlocked(use_cache=False))
        if db.get("frozen"):
            return False
        wins = [
            w for w in db.get("wins", [])
            if isinstance(w, dict)
            and w.get("id") != rec_id
            and (cur_ts - int(_to_float(w.get("win_at"), 0))) <= RETENTION_SEC
        ]
        wins.insert(0, record)
        db["wins"] = wins[:250]
        db["updated_at"] = cur_ts
        db["engine_ver"] = ENGINE_VER
        _save_db_unlocked(db)
    return True


def run_post_sl_autopsy(fetch_klines_fn, max_checks=6, now_ts=None):
    """
    [손절 사후 부검 v4]
    - 15m 봉 시작 타임스탬프 정렬 보정(sl_at 포함 봉 ~ +24h 창 고정) + 가격 이상치 필터
    - 24h~72h 백로그 미부검 건은 1H 캔들로 자동 소급 완료
    - 손절 2시간 직후 일시 -5% 터치로 성급히 동결되지 않도록 6시간 가드(또는 -10% 급붕괴) 적용
    - autopsy_post_high_pct를 손절가 대비 반등폭(rebound_from_sl)으로 기준 통일
    - 동결 모드(frozen)에서는 즉시 스킵
    """
    if not callable(fetch_klines_fn):
        return 0

    cur_ts = int(now_ts if now_ts is not None else time.time())
    if cfg.is_auto_learning_frozen(cur_ts):
        return 0
    with _DB_LOCK:
        db = _load_db_unlocked(use_cache=False)
        if db.get("frozen"):
            return 0
        candidates = [
            dict(r) for r in db.get("records", [])
            if isinstance(r, dict)
            and not r.get("autopsy_done")
            and 7200 <= (cur_ts - int(_to_float(r.get("sl_at"), 0))) <= (3 * 86400)
        ][:max_checks]

    if not candidates:
        return 0

    now_ts = cur_ts

    updates = {}
    for rec in candidates:
        sym = str(rec.get("symbol", "")).upper()
        sl_at = int(_to_float(rec.get("sl_at"), 0))
        entry_p = _to_float(rec.get("entry_price"), 0.0)
        sl_trig = _to_float(rec.get("sl_trigger_price") or rec.get("stop_price"), entry_p * 0.94)
        is_long = str(rec.get("track_type", "")).upper() == "TRACK_D" or _to_float(rec.get("sl_pct"), 6) >= 15.0
        if not sym or entry_p <= 0 or sl_trig <= 0 or sl_at <= 0:
            continue

        elapsed_after_sl = now_ts - sl_at
        try:
            if elapsed_after_sl > 86400:
                df_k = fetch_klines_fn(sym, interval="60", limit=96)
                pad_ms = 3600 * 1000
                min_bars = 4
            else:
                df_k = fetch_klines_fn(sym, interval="15", limit=104)
                pad_ms = 900 * 1000
                min_bars = 4

            if df_k is None or df_k.empty or "timestamp" not in df_k.columns:
                continue

            sl_ms = sl_at * 1000
            win_end_ms = (sl_at + 86400) * 1000
            post_df = df_k[
                (df_k["timestamp"].astype("int64") >= (sl_ms - pad_ms))
                & (df_k["timestamp"].astype("int64") <= win_end_ms)
            ]
            if len(post_df) < min_bars:
                continue

            ratio_c = post_df["close"].astype(float) / entry_p
            post_df = post_df[(ratio_c >= 0.20) & (ratio_c <= 15.0)]
            if len(post_df) < min_bars:
                continue

            strict_post = post_df[post_df["timestamp"].astype("int64") >= sl_ms]
            eval_df = strict_post if len(strict_post) >= min_bars else post_df

            post_high = max(_to_float(eval_df["high"].max(), sl_trig), sl_trig)
            post_low = min(_to_float(eval_df["low"].min(), sl_trig), sl_trig)
            rebound_from_entry = round(((post_high - entry_p) / entry_p) * 100.0, 1)
            rebound_from_sl = round(((post_high - sl_trig) / sl_trig) * 100.0, 1)
            drop_from_sl = round(((post_low - sl_trig) / sl_trig) * 100.0, 1)

            early_sl_req = 15.0 if is_long else 10.0
            early_entry_req = 4.0
            # 시간순 선행 판정: -10% 급락이 반등보다 먼저 터졌다면 EARLY_ENTRY 오분류 방지
            try:
                hi_pos = int(eval_df["high"].astype(float).reset_index(drop=True).idxmax())
                lo_pos = int(eval_df["low"].astype(float).reset_index(drop=True).idxmin())
                crash_before_rebound = (drop_from_sl <= -10.0) and (lo_pos < hi_pos)
            except Exception:
                crash_before_rebound = False

            autopsy_type = ""
            done = False

            if crash_before_rebound:
                autopsy_type = "TOXIC_BREAKOUT"
                done = True
            elif rebound_from_entry >= early_entry_req or rebound_from_sl >= early_sl_req:
                autopsy_type = "EARLY_ENTRY"
                done = True
            elif drop_from_sl <= -10.0 or (elapsed_after_sl >= 21600 and drop_from_sl <= -5.0):
                autopsy_type = "TOXIC_BREAKOUT"
                done = True
            elif elapsed_after_sl >= 43200 and drop_from_sl <= -3.0 and rebound_from_sl < 2.5:
                autopsy_type = "TOXIC_BREAKOUT"
                done = True
            elif elapsed_after_sl >= 64800:
                autopsy_type = "NEUTRAL_CHOP"
                done = True

            if done:
                updates[rec["id"]] = {
                    "autopsy_done": True,
                    "autopsy_type": autopsy_type,
                    "autopsy_post_high_pct": rebound_from_sl,
                    "autopsy_post_low_pct": drop_from_sl,
                    "autopsy_rebound_from_entry_pct": rebound_from_entry,
                }
        except Exception:
            continue

    if updates:
        with _DB_LOCK:
            db = dict(_load_db_unlocked(use_cache=False))
            changed = 0
            for r in db.get("records", []):
                if isinstance(r, dict) and r.get("id") in updates:
                    r.update(updates[r["id"]])
                    changed += 1
            if changed > 0:
                db["updated_at"] = now_ts
                _save_db_unlocked(db)
            return changed
    return 0


def _time_decay_weight(event_ts, now_ts):
    age_sec = max(0, now_ts - int(_to_float(event_ts, 0)))
    return 1.0 if age_sec <= (3 * 86400) else 0.6


def _compute_toxic_patterns(recs, wins, now_ts, db_updated_at=-1, window_sec=None):
    """베이지안 평활 + 시간 감쇠 + 엔진 버전(v4) 격리 + 8H 펀딩/RSI 과열 5D 독성 패턴 탐지."""
    win_sec = int(window_sec if window_sec is not None else ACTIVE_LEARNING_WINDOW_SEC)
    if db_updated_at >= 0 and _TOXIC_MEM_CACHE["updated_at"] == db_updated_at and (time.time() - _TOXIC_MEM_CACHE["ts"]) < 120.0:
        return _TOXIC_MEM_CACHE["data"]

    r_win = [
        r for r in recs
        if isinstance(r, dict)
        and r.get("engine_ver") == ENGINE_VER
        and (now_ts - int(_to_float(r.get("sl_at"), 0))) <= win_sec
    ]
    w_win = [
        w for w in wins
        if isinstance(w, dict)
        and w.get("engine_ver") == ENGINE_VER
        and (now_ts - int(_to_float(w.get("win_at"), 0))) <= win_sec
    ]

    def _loss_weight(r):
        decay_w = _time_decay_weight(r.get("sl_at"), now_ts)
        ct = str(r.get("close_type") or "").upper()
        at = str(r.get("autopsy_type") or "").upper()
        if ct == "TRAILING_100_REDUCED_SL":
            base_w = 0.35
        elif at == "EARLY_ENTRY":
            base_w = 0.5
        elif at == "TOXIC_BREAKOUT":
            base_w = 1.2
        else:
            base_w = 1.0
        return base_w * decay_w

    def _win_weight(w):
        return _time_decay_weight(w.get("win_at"), now_ts)

    rules = [
        ("funding_overheat", "8H 펀딩비 과열(>=+0.02%)", 5, lambda x: _get_funding_8h(x) >= 0.020),
        ("pump_chase", "기상승 추격(24h>=+25%)", 5, lambda x: _to_float(x.get("change_24h"), 0.0) >= 25.0),
        ("low_oi_ratio", "저OI 빈수급(OI비중<8%)", 4, lambda x: 0.0 < _to_float(x.get("oi_ratio"), 0.0) < 8.0),
        ("btc_headwind", "BTC 역풍 진입(1H<-1.0%)", 4, lambda x: _to_float(x.get("btc_1h_pct"), 0.0) < -1.0),
        ("rsi_overheat_chase", "15m RSI6 과열 추격(>=72)", 4, lambda x: _to_float(x.get("rsi6_15m"), 50.0) >= 72.0),
    ]

    active_toxic = {}
    for key, label, pen, pred in rules:
        matched_sl = [r for r in r_win if pred(r)]
        matched_win = [w for w in w_win if pred(w)]
        raw_tot = len(matched_sl) + len(matched_win)
        eff_loss = sum(_loss_weight(r) for r in matched_sl)
        eff_win = sum(_win_weight(w) for w in matched_win)
        smoothed_lr = (eff_loss + 1.5) / (eff_loss + eff_win + 3.0)
        if raw_tot >= 5 and len(matched_sl) >= 3 and smoothed_lr >= 0.65:
            active_toxic[key] = {
                "key": key,
                "label": label,
                "penalty": pen,
                "loss_rate_pct": round(smoothed_lr * 100.0, 1),
                "losses": len(matched_sl),
                "wins": len(matched_win),
            }

    if db_updated_at >= 0:
        _TOXIC_MEM_CACHE.update({"updated_at": db_updated_at, "ts": time.time(), "data": active_toxic})
    return active_toxic


def _compute_track_flags(recs, wins, now_ts, window_sec=None):
    """트랙별 RSI 과열/저거래량 대칭 검증 플래그 산출 (live 학습 & 1/1 동결 스냅샷 공용)."""
    win_sec = int(window_sec if window_sec is not None else ACTIVE_LEARNING_WINDOW_SEC)
    overheat_tracks = set()
    lowvol_tracks = set()
    tracks = set()
    for r in recs:
        if isinstance(r, dict) and r.get("engine_ver") == ENGINE_VER:
            tracks.add(str(r.get("track_type", "TRACK_A")).upper().strip())

    def _sl_eff(r):
        return 0.35 if str(r.get("close_type") or "").upper() == "TRAILING_100_REDUCED_SL" else 1.0

    for tk in tracks:
        tk_sls = [
            r for r in recs
            if isinstance(r, dict)
            and r.get("engine_ver") == ENGINE_VER
            and str(r.get("track_type", "")).upper().strip() == tk
            and (now_ts - int(_to_float(r.get("sl_at"), 0))) <= win_sec
        ]
        if len(tk_sls) < 3:
            continue
        tk_wins = [
            w for w in wins
            if isinstance(w, dict)
            and w.get("engine_ver") == ENGINE_VER
            and str(w.get("track_type", "")).upper().strip() == tk
            and (now_ts - int(_to_float(w.get("win_at"), 0))) <= win_sec
        ]
        ov_sl = sum(_sl_eff(r) for r in tk_sls if _to_float(r.get("rsi6_15m"), 50.0) >= 70.0)
        ov_win = sum(1.0 for w in tk_wins if _to_float(w.get("rsi6_15m"), 50.0) >= 70.0)
        if ov_sl >= 3.0 and ov_sl > (ov_win * 2.0):
            overheat_tracks.add(tk)
        if tk not in LOWVOL_EXEMPT_TRACKS:
            lv_sl = sum(_sl_eff(r) for r in tk_sls if _to_float(r.get("vol_mult"), 1.0) < 1.8)
            lv_win = sum(1.0 for w in tk_wins if _to_float(w.get("vol_mult"), 1.0) < 1.8)
            if lv_sl >= 3.0 and lv_sl > (lv_win * 2.0):
                lowvol_tracks.add(tk)
    return overheat_tracks, lowvol_tracks


def freeze_postmortem_snapshot(now_ts=None):
    """
    [2027-01-01 자동학습 동결 스냅샷 봉인]
    - 현재 활성 v4 독성 패턴 및 트랙 과열/저거래량 플래그를 frozen_snapshot에 영구 고정.
    - 동결 후에는 시간 만료(14일) 없이 구조 감점만 유지하며, 종목 48h 쿨다운은 정상 만료.
    """
    cur_ts = int(now_ts if now_ts is not None else time.time())
    with _DB_LOCK:
        db = dict(_load_db_unlocked(use_cache=False))
        if db.get("frozen") and isinstance(db.get("frozen_snapshot"), dict):
            return False
        recs_v4 = [r for r in db.get("records", []) if isinstance(r, dict) and r.get("engine_ver") == ENGINE_VER]
        wins_v4 = [w for w in db.get("wins", []) if isinstance(w, dict) and w.get("engine_ver") == ENGINE_VER]
        toxic_map = _compute_toxic_patterns(recs_v4, wins_v4, cur_ts, db_updated_at=-1)
        overheat_tracks, lowvol_tracks = _compute_track_flags(recs_v4, wins_v4, cur_ts)
        r_14d = [r for r in recs_v4 if (cur_ts - int(_to_float(r.get("sl_at"), 0))) <= ACTIVE_LEARNING_WINDOW_SEC]
        w_14d = [w for w in wins_v4 if (cur_ts - int(_to_float(w.get("win_at"), 0))) <= ACTIVE_LEARNING_WINDOW_SEC]
        db["frozen"] = True
        db["frozen_at"] = cur_ts
        db["engine_ver"] = ENGINE_VER
        db["updated_at"] = cur_ts
        db["frozen_snapshot"] = {
            "engine_ver": ENGINE_VER,
            "frozen_at": cur_ts,
            "toxic_patterns": toxic_map,
            "overheat_tracks": sorted(overheat_tracks),
            "lowvol_tracks": sorted(lowvol_tracks),
            "window_wins": len(w_14d),
            "window_losses": len(r_14d),
        }
        _save_db_unlocked(db)
    return True


def is_track_circuit_broken(track_type, min_samples=5, min_win_rate=0.15, window_sec=604800):
    """
    [운영 정책] 트랙 자동 정지 서킷브레이커 비활성화 — 하락장/변동성 구간에서도 전 트랙 상시 탐색 유지.
    """
    return False


def get_setup_penalty(symbol, track_type, rsi6_15m, vol_mult, extra_meta=None, now_ts=None):
    """
    [오답노트 v4 통합 자동 감점 엔진 — 최대 12점 캡 · 8H 펀딩/RSI 과열 · 동결 스냅샷 영구 유지(종목 48h 쿨다운 제외)]
    """
    sym = str(symbol or "").upper().strip()
    tk = str(track_type or "TRACK_A").upper().strip()
    rsi_v = _to_float(rsi6_15m, 50.0)
    vol_v = _to_float(vol_mult, 1.0)
    meta = extra_meta if isinstance(extra_meta, dict) else {}
    cur_ts = int(now_ts if now_ts is not None else time.time())

    with _DB_LOCK:
        db = _load_db_unlocked(use_cache=True)
        db_upd = int(_to_float(db.get("updated_at"), 0))
        is_frozen = bool(db.get("frozen") and isinstance(db.get("frozen_snapshot"), dict))
        recs = [r for r in db.get("records", []) if isinstance(r, dict) and r.get("engine_ver") == ENGINE_VER]
        wins = [w for w in db.get("wins", []) if isinstance(w, dict) and w.get("engine_ver") == ENGINE_VER]
        if is_frozen:
            snap = db.get("frozen_snapshot") or {}
            toxic_map = dict(snap.get("toxic_patterns") or {})
            overheat_tracks = set(snap.get("overheat_tracks") or [])
            lowvol_tracks = set(snap.get("lowvol_tracks") or [])
        else:
            if not recs:
                return 0
            toxic_map = _compute_toxic_patterns(recs, wins, cur_ts, db_updated_at=db_upd)
            overheat_tracks, lowvol_tracks = _compute_track_flags(recs, wins, cur_ts)

    penalty = 0

    # 종목별 48시간 손절 쿨다운은 동결 상태에서도 반드시 48h 경과 시 자연 해제 (영구 밴 방지)
    recent_sym_sls = [
        r for r in recs
        if str(r.get("symbol", "")).upper() == sym
        and (cur_ts - int(_to_float(r.get("sl_at"), 0))) <= 172800
    ]
    if recent_sym_sls:
        sym_pen = 0
        for r in recent_sym_sls:
            ct = str(r.get("close_type") or "").upper()
            if ct == "TRAILING_100_REDUCED_SL":
                sym_pen += 1
            elif r.get("autopsy_type") == "EARLY_ENTRY":
                sym_pen += 2
            else:
                sym_pen += 4
        penalty += min(6, sym_pen)

    if tk in overheat_tracks and rsi_v >= 70.0:
        penalty += 3
    if tk not in LOWVOL_EXEMPT_TRACKS and tk in lowvol_tracks and vol_v < 1.8:
        penalty += 3

    recent_toxic_bo = [
        r for r in recs
        if str(r.get("track_type", "")).upper() == tk
        and r.get("autopsy_type") == "TOXIC_BREAKOUT"
        and str(r.get("close_type") or "").upper() != "TRAILING_100_REDUCED_SL"
        and (cur_ts - int(_to_float(r.get("sl_at"), 0))) <= 172800
    ]
    if len(recent_toxic_bo) >= 3:
        penalty += 2

    if toxic_map:
        fund_v = _get_funding_8h(meta)
        chg_24 = _to_float(meta.get("change_24h"), 0.0)
        oi_r = _to_float(meta.get("oi_ratio"), 0.0)
        btc_1h = _to_float(meta.get("btc_1h_pct"), 0.0)

        if meta and "funding_overheat" in toxic_map and fund_v >= 0.020:
            penalty += toxic_map["funding_overheat"]["penalty"]
        if meta and "pump_chase" in toxic_map and chg_24 >= 25.0:
            penalty += toxic_map["pump_chase"]["penalty"]
        if meta and "low_oi_ratio" in toxic_map and 0.0 < oi_r < 8.0:
            penalty += toxic_map["low_oi_ratio"]["penalty"]
        if meta and "btc_headwind" in toxic_map and btc_1h < -1.0 and tk not in ("TRACK_E", "TRACK_F"):
            penalty += toxic_map["btc_headwind"]["penalty"]
        if "rsi_overheat_chase" in toxic_map and rsi_v >= 72.0:
            penalty += toxic_map["rsi_overheat_chase"]["penalty"]

    return int(min(MAX_PENALTY_CAP, max(0, penalty)))


def build_daily_postmortem_summary(sls_recent=None, now_ts=None):
    """주간 리포트용 오답노트 v4 전용 대시보드 요약 (14일 활성 학습 / 1/1 동결 스냅샷 지원)."""
    cur_ts = int(now_ts if now_ts is not None else time.time())

    with _DB_LOCK:
        db = _load_db_unlocked(use_cache=False)
    is_frozen = bool(db.get("frozen") and isinstance(db.get("frozen_snapshot"), dict))
    recs = db.get("records", [])
    wins = db.get("wins", [])

    if is_frozen:
        snap = db.get("frozen_snapshot") or {}
        toxic_map = dict(snap.get("toxic_patterns") or {})
        toxic_sorted = sorted(toxic_map.values(), key=lambda x: (x["loss_rate_pct"], x["losses"]), reverse=True)[:3]
        f_wins = int(_to_float(snap.get("window_wins"), 0))
        f_losses = int(_to_float(snap.get("window_losses"), 0))
        ov_tks = snap.get("overheat_tracks") or []
        lv_tks = snap.get("lowvol_tracks") or []
        lines = [
            f"• 📓 [오답노트 {ENGINE_VER} 🔒 동결 스냅샷 고정 적용 중 (동결 시점 표본 {f_wins}승 {f_losses}패 · 최대 -{MAX_PENALTY_CAP}점)]:",
        ]
        if toxic_sorted:
            tx_str = " / ".join(f"{t['label']} (평활손실률 {t['loss_rate_pct']:.0f}% · -{t['penalty']}점)" for t in toxic_sorted)
            lines.append(f"  ↳ 🛡️ 영구 고정 독성 패턴 감점: {tx_str}")
        else:
            lines.append("  ↳ 🛡️ 영구 고정 독성 패턴 감점: 활성 독성 패턴 0건 (클린 동결)")
        if ov_tks or lv_tks:
            lines.append(f"  ↳ 🎛️ 고정 트랙 가드: 과열감점({', '.join(ov_tks) or '없음'}) | 저거래량감점({', '.join(lv_tks) or '없음'})")
        return lines

    v4_items = [
        _normalize_sl_record(r) for r in recs
        if isinstance(r, dict)
        and r.get("engine_ver") == ENGINE_VER
        and (cur_ts - int(_to_float(r.get("sl_at"), 0))) <= ACTIVE_LEARNING_WINDOW_SEC
    ]
    v4_items.sort(key=lambda x: int(_to_float(x.get("sl_at"), 0)), reverse=True)

    v4_wins = [
        w for w in wins
        if isinstance(w, dict)
        and w.get("engine_ver") == ENGINE_VER
        and (cur_ts - int(_to_float(w.get("win_at"), 0))) <= ACTIVE_LEARNING_WINDOW_SEC
    ]

    if not v4_items:
        return [f"• 📓 [오답노트 {ENGINE_VER}]: 최근 14일 {ENGINE_VER} 학습 표본 {len(v4_wins)}승 0패 (손절 기록 없음)"]

    cause_counts = Counter(str(x.get("cause") or classify_sl_cause(x)) for x in v4_items)
    tk_counts = Counter(str(x.get("track_type", "TRACK_A")) for x in v4_items)
    top_cause, top_c_n = cause_counts.most_common(1)[0]
    top_tk, top_tk_n = tk_counts.most_common(1)[0]

    toxic_map = _compute_toxic_patterns(v4_items, v4_wins, cur_ts, db_updated_at=-1)
    toxic_sorted = sorted(toxic_map.values(), key=lambda x: (x["loss_rate_pct"], x["losses"]), reverse=True)[:3]

    early_cnt = sum(1 for x in v4_items if x.get("autopsy_type") == "EARLY_ENTRY")
    toxic_bo_cnt = sum(1 for x in v4_items if x.get("autopsy_type") == "TOXIC_BREAKOUT")
    chop_cnt = sum(1 for x in v4_items if x.get("autopsy_type") == "NEUTRAL_CHOP")
    pending_cnt = sum(1 for x in v4_items if not x.get("autopsy_done"))

    lines = [
        f"• 📓 [오답노트 {ENGINE_VER} 자가 학습 & 베이지안 감점 (최근 14일 {ENGINE_VER} 표본 {len(v4_wins)}승 {len(v4_items)}패 · 최대 -{MAX_PENALTY_CAP}점)]:",
        f"  ↳ 📌 주요 손절 원인: [{top_cause}] ({top_c_n}건) | 최다 손절 트랙: {top_tk} ({top_tk_n}건)",
    ]

    if toxic_sorted:
        tx_str = " / ".join(f"{t['label']} (평활손실률 {t['loss_rate_pct']:.0f}% · -{t['penalty']}점)" for t in toxic_sorted)
        lines.append(f"  ↳ 🛡️ 작동 중인 독성 패턴 감점: {tx_str}")
    else:
        lines.append(f"  ↳ 🛡️ 작동 중인 독성 패턴 감점: {ENGINE_VER} 표본 축적 중 / 임계치 초과 패턴 없음")

    lines.append(
        f"  ↳ 🔬 손절 사후 부검(24h): 스탑헌팅 헛털림 {early_cnt}건 | 구조 붕괴 {toxic_bo_cnt}건 | 횡보 {chop_cnt}건 (대기 {pending_cnt}건)"
    )

    for s in v4_items[:3]:
        sym = str(s.get("symbol", "")).replace("USDT", "")
        tk = str(s.get("track_type", "TRACK_A"))
        hold_m = int(_to_float(s.get("hold_minutes"), 0))
        max_f = _to_float(s.get("max_favorable_pct"), 0.0)
        act_sl = _calc_actual_sl_pct(s)
        cause = str(s.get("cause") or classify_sl_cause(s))
        at = s.get("autopsy_type", "")
        at_tag = " [부검:헛털림]" if at == "EARLY_ENTRY" else (" [부검:구조붕괴]" if at == "TOXIC_BREAKOUT" else "")
        lines.append(
            f"  ↳ ⚠️ ${sym} ({tk}): 보유 {hold_m}분 후 {act_sl:+.2f}% 손절 (최고 +{max_f:.1f}% | {cause}{at_tag})"
        )

    return lines
# === END OF FILE ===
