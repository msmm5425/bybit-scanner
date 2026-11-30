import os
import re
import sys
import html
import time
import json
import shutil
import tempfile
import subprocess
import urllib.parse
import requests
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

import config as cfg
from config import (
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    FIXED_SL_PCT,
    LONGTERM_SL_PCT,
    KST,
    BROWSER_HEADERS,
    to_float,
)

from video_assets_3d import (
    BRAND_NAME,
    BRAND_FULL,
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

try:
    import api as api_mod
    from api import clean_url
except Exception:
    api_mod = None

    def clean_url(raw_url):
        s = str(raw_url or "").strip()
        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\2", s)
        s = s.replace("[", "").replace("]", "")
        if not s.startswith("http"):
            s = ("ht" + "tps://") + s.lstrip("/")
        return s

SCHEME = "ht" + "tps://"

VIDEO_FOOTER_NFA_KR = "*본 게시물은 단순 스캐너 데이터 참고용이며 투자 권유가 아닙니다. (NFA)"
VIDEO_FOOTER_NFA_EN = "*For algorithmic scanner data reference only. Not financial advice. (NFA)"
X_POST_DISCLAIMER = (
    "본 계정의 감지가격·SL·참고저항구간(TP)은 포착된 전략 조건에 따른 스캐너 단순 결과값이며, "
    "특정 자산의 매수·매도 권유나 수익 보장이 아닙니다. "
    "가상자산은 원금 손실 위험이 있으며, 모든 투자 판단과 책임은 본인에게 있습니다."
)
RUMBLE_DISCLAIMER_EN = (
    "All charts and alerts on this account are merely data logs from an algorithmic scanner "
    "and do not constitute a recommendation to buy or sell any specific asset, nor do they guarantee returns. "
    "You are solely responsible for all investment decisions."
)

LOCAL_LW_CHARTS_JS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assets",
    "lightweight-charts.standalone.production.js",
)
_PLAYWRIGHT_READY = False
LAST_VIDEO_ERROR = ""


def get_last_video_error():
    """최근 영상 렌더링/전송 오류 메시지 반환"""
    return LAST_VIDEO_ERROR


def _safe_retry_after(resp, default_sec=3):
    """HTTP 429 응답에서 retry_after 초를 예외 없이 안전 추출"""
    try:
        data = resp.json()
        if isinstance(data, dict):
            return max(1, int(to_float((data.get("parameters") or {}).get("retry_after"), default_sec)))
    except Exception:
        pass
    return default_sec


def _safe_tp_triplet(tps, tp_pcts, ref_price, tp_labels=None):
    """저항선(TP) 3단 리스트 길이 부족 시 IndexError 없이 안전 보정"""
    p = max(to_float(ref_price, 0.0), 1e-8)
    def_tps = [p * 1.08, p * 1.15, p * 1.22]
    def_pcts = [8.0, 15.0, 22.0]
    def_lbls = ["단기 매물대 저항", "1H 주요 저항구간", "상단 확장 저항선"]

    raw_tps = list(tps) if isinstance(tps, (list, tuple)) else []
    raw_pcts = list(tp_pcts) if isinstance(tp_pcts, (list, tuple)) else []
    raw_lbls = list(tp_labels) if isinstance(tp_labels, (list, tuple)) else []

    out_tps = [
        to_float(raw_tps[i], def_tps[i]) if (i < len(raw_tps) and to_float(raw_tps[i], 0.0) > 0) else def_tps[i]
        for i in range(3)
    ]
    out_pcts = [
        round(to_float(raw_pcts[i], def_pcts[i]), 1)
        if i < len(raw_pcts)
        else round((out_tps[i] - p) / p * 100.0, 1)
        for i in range(3)
    ]
    out_lbls = [
        str(raw_lbls[i]) if (i < len(raw_lbls) and str(raw_lbls[i]).strip()) else def_lbls[i]
        for i in range(3)
    ]
    return out_tps, out_pcts, out_lbls


def _get_lw_charts_script_tags():
    """로컬 LightweightCharts JS 번들 우선 로드 + unpkg/jsdelivr 이중 CDN 폴백"""
    lw_unpkg = clean_url(f"{SCHEME}unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js")
    lw_jsdelivr = clean_url(f"{SCHEME}cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js")
    if os.path.exists(LOCAL_LW_CHARTS_JS):
        local_uri = Path(LOCAL_LW_CHARTS_JS).resolve().as_uri()
        return (
            f'<script src="{local_uri}"></script>\n'
            f'<script>if(typeof LightweightCharts==="undefined"){{document.write(\'<scr\'+\'ipt src="{lw_unpkg}"></scr\'+\'ipt>\');}}</script>'
        )
    return (
        f'<script src="{lw_unpkg}"></script>\n'
        f'<script>if(typeof LightweightCharts==="undefined"){{document.write(\'<scr\'+\'ipt src="{lw_jsdelivr}"></scr\'+\'ipt>\');}}</script>'
    )


def fmt_price(price):
    """가격대별 최적 소수점 포맷팅"""
    p = to_float(price, 0.0)
    if p <= 0:
        return "0.0000"
    return (
        f"{p:,.2f}" if p >= 1000
        else (f"{p:.3f}" if p >= 10
        else (f"{p:.4f}" if p >= 1
        else (f"{p:.5f}" if p >= 0.01 else f"{p:.6f}")))
    )


def _fmt_market_cap(mc_m):
    v = to_float(mc_m, 0.0)
    if v >= 1000.0:
        return f"{v / 1000.0:.2f}B"
    if v >= 100.0:
        return f"{v:.0f}M"
    return f"{v:.1f}M"


def _fmt_hold_duration(hold_minutes, lang="kr_jp"):
    m = max(1, int(to_float(hold_minutes, 1)))
    if lang == "en":
        if m < 60:
            return f"{m}m"
        h, rem_m = divmod(m, 60)
        if h < 24:
            return f"{h}h {rem_m}m" if rem_m > 0 else f"{h}h"
        d, rem_h = divmod(h, 24)
        return f"{d}d {rem_h}h" if rem_h > 0 else f"{d}d"
    if m < 60:
        return f"{m}분"
    h, rem_m = divmod(m, 60)
    if h < 24:
        return f"{h}시간 {rem_m}분" if rem_m > 0 else f"{h}시간"
    d, rem_h = divmod(h, 24)
    return f"{d}일 {rem_h}시간" if rem_h > 0 else f"{d}일"


def _ensure_playwright():
    """Playwright Chromium 런타임 준비 확인"""
    global _PLAYWRIGHT_READY
    if _PLAYWRIGHT_READY:
        return True
    try:
        import playwright  # noqa: F401
        _PLAYWRIGHT_READY = True
        return True
    except ImportError:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "playwright"])
            subprocess.check_call([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"])
            _PLAYWRIGHT_READY = True
            return True
        except Exception:
            return False


# =============================================================================
# 1. 캔들 데이터 수집 및 리샘플링 유틸리티
# =============================================================================
def fetch_exact_bybit_klines(symbol, interval="60", limit=150, min_rows=10):
    if api_mod is not None and hasattr(api_mod, "fetch_klines"):
        for attempt in range(2):
            df = api_mod.fetch_klines(symbol, str(interval), limit=int(limit))
            if isinstance(df, pd.DataFrame) and not df.empty and len(df) >= min_rows:
                df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp", ascending=True).reset_index(drop=True)
                if len(df) >= min_rows:
                    return df
            if attempt == 0:
                time.sleep(0.5)
    return pd.DataFrame()


def _fetch_replay_klines_window(symbol, interval, start_ms, end_ms, max_bars=860):
    if api_mod is not None and hasattr(api_mod, "fetch_klines_window"):
        df = api_mod.fetch_klines_window(symbol, interval=str(interval), start_ms=start_ms, end_ms=end_ms, max_bars=max_bars)
        if isinstance(df, pd.DataFrame) and not df.empty:
            return df
    return fetch_exact_bybit_klines(symbol, interval=str(interval), limit=min(max_bars, 300), min_rows=10)


def _resample_4h_to_12h(df_4h):
    if df_4h is None or df_4h.empty or len(df_4h) < 30:
        return pd.DataFrame()
    try:
        tmp = df_4h.copy()
        bucket_ms = 12 * 3600 * 1000
        tmp["bucket"] = (tmp["timestamp"].astype("int64") // bucket_ms) * bucket_ms
        grouped = tmp.groupby("bucket", as_index=False).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        grouped = grouped.rename(columns={"bucket": "timestamp"})
        return grouped.sort_values("timestamp", ascending=True).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def _load_signal_chart_df(symbol, is_long):
    """포착 차트(정적 PNG / 포착 영상 공용) 120봉 + MA5/9/20 로더"""
    actual_tf = "720" if is_long else "60"
    df = pd.DataFrame()
    if is_long:
        df = fetch_exact_bybit_klines(symbol, interval="720", limit=155, min_rows=20)
        if df.empty:
            df_4h_raw = fetch_exact_bybit_klines(symbol, interval="240", limit=380, min_rows=30)
            if not df_4h_raw.empty:
                df_resamp = _resample_4h_to_12h(df_4h_raw)
                if not df_resamp.empty and len(df_resamp) >= 20:
                    df = df_resamp
                    actual_tf = "720"
                else:
                    df = df_4h_raw
                    actual_tf = "240"
        if df.empty:
            df = fetch_exact_bybit_klines(symbol, interval="60", limit=155, min_rows=20)
            actual_tf = "60"
    else:
        df = fetch_exact_bybit_klines(symbol, interval="60", limit=155, min_rows=20)
        if df.empty:
            df = fetch_exact_bybit_klines(symbol, interval="15", limit=155, min_rows=20)
            actual_tf = "15"

    if df is None or df.empty or len(df) < 20:
        return pd.DataFrame(), actual_tf

    df = df.copy()
    df["ma5"] = df["close"].rolling(5, min_periods=2).mean()
    df["ma9"] = df["close"].rolling(9, min_periods=3).mean()
    df["ma20"] = df["close"].rolling(20, min_periods=5).mean()
    return df.iloc[-120:].reset_index(drop=True), actual_tf


# =============================================================================
# 2. 텔레그램 브리핑 · 36종 한/일/영 훅 · X / Rumble 포스팅 양식 빌더
# =============================================================================
def _build_supply_overlay_line(res):
    parts = []
    mc_m = to_float(res.get("market_cap_m"), 0.0)
    oi_mc_pct = to_float(res.get("oi_mc_pct"), 0.0)
    turn_mc_pct = to_float(res.get("turn_mc_pct"), 0.0)

    if mc_m >= 1.0:
        parts.append(f"시총 {_fmt_market_cap(mc_m)}")
        parts.append(f"Bybit OI/시총 {oi_mc_pct:.1f}% · 회전 {turn_mc_pct:.1f}%")

    ls_src = str(res.get("ls_source") or "NONE").upper()
    s_val = to_float(res.get("top_ls"), 0.0)
    t_val = to_float(res.get("retail_ls"), 0.0)
    div = to_float(res.get("ls_divergence"), 0.0)
    if div <= 0 and s_val > 0 and t_val > 0:
        div = round(s_val / max(t_val, 0.05), 2)

    src_lbl = {"BINANCE": "BN", "GATE": "GATE", "BITGET": "BG", "BYBIT": "BYBIT", "OKX": "OKX"}.get(ls_src, ls_src)

    if ls_src in ("BINANCE", "GATE", "BITGET") and s_val > 0 and t_val > 0:
        if s_val >= 1.30 and div >= 1.35:
            ls_badge = "🟢고래우위"
        elif (s_val <= 1.05 and t_val >= 2.20) or (s_val < 0.90 and t_val >= 1.80) or (t_val >= 3.00 and div <= 0.65):
            ls_badge = "🔴개미쏠림"
        elif s_val <= 1.10 and t_val >= 2.10 and div <= 0.60:
            ls_badge = "🟠개미편중"
        else:
            ls_badge = "⚪중립"
        parts.append(f"L/S({src_lbl}) 고래 {s_val:.2f} vs 개미 {t_val:.2f} ({div:.2f}x · {ls_badge})")
    elif ls_src in ("BINANCE", "GATE", "BITGET", "BYBIT", "OKX") and t_val > 0:
        ls_badge = "🟢숏쏠림" if t_val <= 0.75 else ("🔴롱과밀" if t_val >= 2.50 else "⚪중립")
        parts.append(f"L/S({src_lbl}) 리테일 {t_val:.2f} ({ls_badge})")

    return f"• 수급심층: {' | '.join(parts)}" if parts else ""


def build_briefing_message(res, now_str):
    base = res.get("base_coin") or res.get("base") or ""
    symbol = res.get("symbol", "")
    is_long = bool(res.get("is_long_term") or res.get("track_type") == "TRACK_D")
    title = res.get("track_title", "🐋 [장기 포지션 · 세력 대시세 매집 초입]" if is_long else "🚀 [타점 포착]")
    horizon = res.get("position_horizon", "장기 포지션 (1개월 이상 홀딩 예상)" if is_long else "단기·스윙 포지션")
    score = res.get("score", 88)
    price = to_float(res.get("price"))
    chg = to_float(res.get("change_24h"))
    turn_m = to_float(res.get("turnover_m"))
    oi_m = to_float(res.get("oi_m"))
    oi_ratio = to_float(res.get("oi_ratio"))
    fund = to_float(res.get("funding_pct"))
    htf = res.get("htf_status", "1H 중심선지지")
    rsi15 = to_float(res.get("rsi6_15m"))
    kdj15 = to_float(res.get("kdj_j_15m"))
    ppo15 = res.get("ppo_15m")
    ppo_str = f" · PPO {to_float(ppo15):+.2f}%" if ppo15 is not None else ""

    e_low = to_float(res.get("entry_low"), price * 0.9970)
    e_high = to_float(res.get("entry_high"), price * 1.0015)
    sl_p = to_float(res.get("stop_price"))
    sl_pct = int(round(to_float(res.get("sl_pct"), LONGTERM_SL_PCT if is_long else FIXED_SL_PCT)))
    sl_note = res.get("sl_note", f"장기 고정손절(-{sl_pct}%)" if is_long else f"고정손절(-{sl_pct}%)")

    tps, tp_pcts, tp_labels = _safe_tp_triplet(res.get("tps"), res.get("tp_pcts"), price, res.get("tp_labels"))
    reasons = res.get("reasons") or []
    trail_drop = 10 if is_long else 4

    lines = [
        f"{title} ${base} ({symbol})",
        f"📌 포지션 구분: 【{horizon}】 | 종합점수: {score}점",
        f"🕒 포착 시각: {now_str}",
        f"• 현재가: {fmt_price(price)} USDT (24h {chg:+.2f}%)",
        f"• 수급: 거래대금 {turn_m:.1f}M | OI {oi_m:.1f}M (비중 {oi_ratio:.0f}%) | 펀딩 {fund:+.4f}%",
    ]
    overlay_line = _build_supply_overlay_line(res)
    if overlay_line:
        lines.append(overlay_line)

    lines.extend([
        f"• 멀티프레임: {htf} | 15m RSI6 {rsi15:.1f} · J {kdj15:.1f}{ppo_str}",
        "",
        f"🎯 [{'장기 포지션 매매 전략 가이드' if is_long else '매매 전략 가이드'}]",
        f"• 진입 구간: {fmt_price(e_low)} ~ {fmt_price(e_high)} USDT",
        f"• 손절가(SL): {fmt_price(sl_p)} USDT (-{sl_pct}% | {sl_note})",
        f"• 1차 구간(TP1·전량 홀딩): {fmt_price(tps[0])} USDT (+{to_float(tp_pcts[0]):.1f}% | {tp_labels[0]} · 익절 없이 100% 홀딩)",
        f"• 2차 구간(TP2·전량 홀딩): {fmt_price(tps[1])} USDT (+{to_float(tp_pcts[1]):.1f}% | {tp_labels[1]} · 돌파시 방어선 TP1({fmt_price(tps[0])}) 상향 고정)",
        f"• 3차 목표(TP3·50% 익절): {fmt_price(tps[2])} USDT (+{to_float(tp_pcts[2]):.1f}% | {tp_labels[2]} · 방어선 TP2 상향 & 잔여 50% 고점 -{trail_drop}% 트레일링)",
    ])
    if reasons:
        lines.append("\n🔍 [포착 근거]")
        for r in reasons:
            lines.append(f"• {r}")
    if is_long:
        lines.append("\n⚠️ [장기 진입 전 10초 체크]: 30일 내 대형 클리프 언락(Tokenomist) · 바이낸스 유의종목(Monitoring Tag) 여부 확인 권장")
    return "\n".join(lines)


def _pick_triplet(triplets, symbol):
    if not triplets:
        return "", "", ""
    seed = sum(ord(ch) for ch in str(symbol or "BTC"))
    return triplets[seed % len(triplets)]


def build_x_hook_triplet(res):
    """[36종 전략별 한·일·영 네이티브 훅(Hook) 1:1:1 매핑 엔진]"""
    symbol = str(res.get("symbol", ""))
    track_type = str(res.get("track_type", "TRACK_A")).upper()
    r_text = " ".join(str(x) for x in (res.get("reasons") or []))
    title_str = str(res.get("track_title", ""))

    if track_type == "TRACK_D" or res.get("is_long_term"):
        sub_s = str(res.get("sub_strategy", "")).upper()
        if "D6" in sub_s or "스프링" in sub_s:
            return _pick_triplet([
                ("신저가 개미털기(스프링) 후 다개월 바닥선 거래량 동반 재탈환 포착",
                 "安値更新のふるい落とし後、出来高を伴う底値ライン奪還シグナル",
                 "Wyckoff spring sweep below lows followed by high-volume floor reclaim"),
                ("공포 투매 물량 흡수 완료! 바닥선 강하게 재탈환하는 역발상 대시세 초입",
                 "パニック売りを吸収し、底値ラインを力強く奪還する逆張り初動シグナル",
                 "panic sell absorption and strong contrarian base reclaim"),
                ("개미 손절 털어낸 뒤 거래량 터지며 바닥 위로 올라탄 와이코프 스프링 포착",
                 "損切りを巻き込んだ直後に出来高急増で反発するワイコフスプリング",
                 "liquidity shakeout below support with surging volume recovery"),
            ], symbol)
        if "D1" in sub_s:
            return _pick_triplet([
                ("가격 횡보 속 세력 OI·OBV 선행 매집 포착! 조용히 물량 잠기는 대시세 초입",
                 "レンジ推移の中で大口の建玉とOBVが先行して積み上がる静かな仕込み初動",
                 "stealth whale OI and OBV accumulation inside a quiet base"),
                ("티 안 나게 세력 수급이 먼저 뚫린 스텔스 바닥 매집 구간 포착",
                 "目立たない形で大口需給が先行突破したステルス底値仕込みシグナル",
                 "early institutional OBV breakout during silent bottom accumulation"),
            ], symbol)
        if "D2" in sub_s:
            return _pick_triplet([
                ("세력 매집봉 출현 후 거래량 건조 눌림 마무리! 2차 대시세 출발 직전",
                 "大口の買い集め後に出来高が細る押し目を完了した上昇出発直前シグナル",
                 "accumulation candle followed by dry-volume pullback reversal"),
                ("매집봉 지지선 방어 후 거래량 말리며 반등 턴 나오는 세력 눌림목 포착",
                 "大口サポートを維持し、出来高減少から反発に転じた押し目シグナル",
                 "whale demand defense with volume dry-up rebound turn"),
            ], symbol)
        if "D3" in sub_s:
            return _pick_triplet([
                ("30일 장기 박스권 상단 거래량 폭발 첫 돌파! 큰 추세 파동 개시 포착",
                 "30日間の長期レンジ上限を出来高急増で初突破したトレンド開始シグナル",
                 "30-day macro range breakout backed by explosive volume"),
                ("한 달간 응축된 장기 박스권 저항을 거래량 싣고 뚫어낸 대시세 초입",
                 "1か月間凝縮された長期抵抗帯を出来高を伴って突破した大相場初動",
                 "month-long consolidation breakout kicking off a macro trend"),
            ], symbol)
        if "D4" in sub_s:
            return _pick_triplet([
                ("장기 하락추세 탈출 및 4H 50MA 거래량 돌파 안착! 추세 턴어라운드 초입",
                 "長期下落トレンドからの脱出と4時間足50MA突破定着の転換初動",
                 "long-term downtrend breakout above the 4H 50MA with strong volume"),
                ("이중바닥 완성 후 주요 추세선 돌파! 중장기 상승 1파동 시작점 포착",
                 "ダブルボトム完成後に主要トレンドラインを突破した上昇第1波の起点",
                 "double-bottom trendline breakout starting macro wave one"),
            ], symbol)
        if "D5" in sub_s:
            return _pick_triplet([
                ("바닥권 4H PPO·RSI·OBV 3중 강세 다이버전스 완성! 세력 바닥 흡수 포착",
                 "底値圏でのPPO・RSI・OBV三重強気ダイバージェンス完成シグナル",
                 "4H triple bullish divergence across PPO, RSI, and OBV at the bottom"),
                ("하락 에너지는 멈추고 세력 매수세는 유입되는 매크로 바닥 반전 초입",
                 "下落圧力が止まり大口の買いが流入するマクロ底値反転初動",
                 "exhausted selling pressure with macro bottom accumulation"),
            ], symbol)
        return _pick_triplet([
            ("세력 4H·1D 매집 후 대시세 1파동 초입 포착",
             "4時間足と日足での大口仕込み完了後の上昇第1波初動シグナル",
             "4H and daily institutional accumulation launching wave one"),
            ("상위 프레임 바닥 숙성 완료! 세력 수급 결집되는 중장기 대시세 초입",
             "上位足の底固めが完了し大口需給が集中する中長期上昇初動",
             "higher-timeframe base maturity with fresh smart-money inflows"),
        ], symbol)

    if "재진입" in title_str or "재탈환" in r_text:
        return _pick_triplet([
            ("개미털기 바닥 확인 후 거래량 실리며 V자 반등 시도중",
             "ふるい落としの底打ち確認後、出来高を伴うV字反発シグナル",
             "stop-hunt bottom confirmation with a V-shaped volume rebound"),
            ("스탑헌팅 악성 매물 소화 완료! 비과열 구간에서 V자 재탈환 시도중",
             "ストップ狩りの売りを消化し、非過熱圏からV字奪還を狙うシグナル",
             "post-shakeout V-recovery from a non-overheated zone"),
            ("밑꼬리 개미털기 후 매수세 재유입되며 단기 추세 재가동중",
             "下ヒゲのふるい落とし後に買いが再流入する短期トレンド再始動シグナル",
             "lower-wick liquidity flush with renewed buying momentum"),
        ], symbol)

    oi_mc_pct = to_float(res.get("oi_mc_pct"), 0.0)
    top_ls = to_float(res.get("top_ls"), 0.0)
    retail_ls = to_float(res.get("retail_ls"), 0.0)
    ls_div = to_float(res.get("ls_divergence"), 0.0)
    if top_ls >= 1.50 and 0 < retail_ls <= 1.05 and ls_div >= 1.60:
        return _pick_triplet([
            ("고래는 롱 매집, 개미는 숏 쏠림! 스마트머니 포지션 괴리 폭발 초입",
             "クジラはロング、個人はショート偏重のスマートマネー乖離シグナル",
             "whales loading longs against crowded retail shorts"),
            ("탑트레이더 롱 베팅 vs 일반투자자 숏 쏠림! 수급 비대칭 급등 후보 포착",
             "トップトレーダーのロング優位と個人ショート偏重の需給非対称シグナル",
             "smart-money long divergence versus heavy retail shorting"),
        ], symbol)
    if oi_mc_pct >= 15.0:
        return _pick_triplet([
            ("시총 대비 선물 OI 압축 임계치 도달! 레버리지 화약고 점화 초입 포착",
             "時価総額に対する先物建玉の圧縮が臨界点に達したレバレッジ点火初動",
             "high futures OI-to-market-cap compression nearing ignition"),
            ("과적재된 선물 OI에 매수 거래량 점화! 강한 변동성 분출 직전 타점",
             "積み上がった先物建玉に買い出来高が点火したボラティリティ噴出直前",
             "loaded futures open interest igniting with buy-side volume"),
        ], symbol)

    if track_type == "TRACK_H":
        return _pick_triplet([
            ("최근 급등 대장주 Top 5 발사 직전 DNA 패턴과 일치하는 초입 포착",
             "直近急騰トップ5銘柄の発射直前チャートDNAに一致した初動シグナル",
             "pre-breakout DNA matching recent top 5 gainer launches"),
            ("최근 시장을 주도한 급등주들의 발사 직전 차트 공식을 그대로 닮은 초입",
             "市場を牽引した急騰銘柄の発射直前パターンを再現した初動シグナル",
             "high-momentum launchpad pattern mirrored from market leaders"),
            ("급등주 역추적 알고리즘이 포착한 에너지 응축·거래량 점화 초입 타점",
             "急騰銘柄アルゴリズムが捉えたエネルギー凝縮と出来高点火の初動",
             "algorithmic compression and volume ignition launchpad setup"),
        ], symbol)
    if track_type == "TRACK_E":
        return _pick_triplet([
            ("24H 저점 유동성 스윕(개미털기) 직후 강한 반전 매수세 유입중",
             "24時間安値の流動性スイープ直後に強い反転買いが流入したシグナル",
             "24H low liquidity sweep followed by strong reversal buying"),
            ("전저점 스탑헌팅 아래꼬리 흡수 후 강세 다이버전스와 함께 급반전 시도중",
             "直近安値のストップ狩りを吸収し強気ダイバージェンスで反転するシグナル",
             "stop-hunt wick absorption with bullish divergence reversal"),
            ("저점 이탈 공포 물량을 세력이 받아먹고 지지선 탈환하는 SFP 반전 타점",
             "安値割れの投げ売りを大口が吸収しサポートを奪還するSFP反転シグナル",
             "swing failure pattern reclaiming key support after a flush"),
        ], symbol)
    if track_type == "TRACK_F":
        return _pick_triplet([
            ("비트코인 흔들림 속에서도 역행 강세 보이는 상대강도 대장주 포착",
             "ビットコイン調整局面でも逆行高を見せる相対強度リーダー銘柄シグナル",
             "strong relative strength outperforming Bitcoin weakness"),
            ("시장 조정장에서도 고점권 버티며 독주하는 상대강도(RS) 1티어 주도주",
             "相場全体の調整をものともせず高値圏を維持する相対強度トップ銘柄",
             "tier-1 relative strength leader holding near highs"),
            ("비트코인 약세를 무시하고 OBV 신고가와 함께 치고 나가는 역행 대장주",
             "ビットコイン弱含みを無視しOBV高値更新で上昇する逆行リーダー銘柄",
             "counter-trend leader breaking OBV highs despite BTC dip"),
        ], symbol)
    if track_type == "TRACK_G":
        return _pick_triplet([
            ("깊은 음수 펀딩비와 OI 집중 속 숏스퀴즈 강제청산 초입 포착",
             "深いマイナス金利と建玉集中によるショートスクイーズ初動シグナル",
             "deep negative funding and high OI triggering a short squeeze"),
            ("과도하게 쌓인 숏 포지션 위에 매수 폭발! 연쇄 숏스퀴즈 발사 직전",
             "積み上がったショートに買いが殺到する連鎖ショートスクイーズ直前",
             "crowded short positions facing an explosive liquidation squeeze"),
            ("음수 펀딩비 연료 가득 찬 상태에서 저항선 돌파하는 숏스퀴즈 초입 타점",
             "マイナス金利を燃料に抵抗線を突破するショートスクイーズ初動シグナル",
             "resistance breakout fueled by heavy negative funding shorts"),
        ], symbol)
    if track_type == "TRACK_C":
        return _pick_triplet([
            ("급등 대장주 핵심 눌림목 지지 후 2차 파동 시도중",
             "急騰リーダー銘柄の重要押し目サポートからの第2波上昇シグナル",
             "healthy leader pullback bouncing into a second upward wave"),
            ("1파 급등 후 거래량 건조 조정 마무리! 피보나치 핵심 지지선 반등 타점",
             "第1波急騰後の出来高減少調整を終えフィボナッチ支持線で反発するシグナル",
             "volume-dry Fibonacci retracement bounce after wave one"),
            ("대장주 건강한 눌림목 소화 완료! 5분봉 추세 전환과 함께 2차 상승 시동",
             "健全な押し目を消化し5分足トレンド転換とともに第2波へ移行するシグナル",
             "5m market structure shift launching wave two from support"),
        ], symbol)
    if track_type == "TRACK_B":
        return _pick_triplet([
            ("거래량이 살아나면서 24H 전고점 돌파 시도중",
             "出来高の急増を伴う24時間高値ブレイクアウトシグナル",
             "24H structural high breakout backed by surging volume"),
            ("24시간 주요 저항선을 건전한 양봉과 거래량으로 뚫어낸 구조 돌파 초입",
             "24時間主要抵抗線を力強い陽線と出来高で突破した構造ブレイク初動",
             "clean bullish candle breaking key 24H resistance with volume"),
            ("돌파 후 지지 전환(S-R Flip) 확인! 매물벽 소화하고 상방 확장 시도중",
             "ブレイク後のロールリバーサルを確認し上値拡大を狙うシグナル",
             "confirmed support-resistance flip ready for upside expansion"),
        ], symbol)
    if track_type == "TRACK_A" or "응축" in r_text or "스퀴즈" in r_text:
        return _pick_triplet([
            ("박스권 에너지 응축 후 거래량 살아나며 추세 전환중",
             "レンジでのエネルギー凝縮後、出来高回復とともにトレンド転換するシグナル",
             "tight volatility squeeze firing upward with fresh volume"),
            ("볼린저·켈트너 초응축(TTM 스퀴즈) 상방 발사! 매수 델타 유입 초입",
             "TTMスクイーズの極限収縮から上放れし買いデルタが流入した初動",
             "TTM squeeze breakout with strong positive buy-side delta"),
            ("좁아진 변동성 박스를 거래량 싣고 뚫어내는 에너지 폭발 초입 포착",
             "狭まったボラティリティレンジを出来高を伴って上抜ける爆発初動",
             "compressed range breakout with expanding buy momentum"),
        ], symbol)
    if "음수 펀딩" in r_text:
        return (
            "숏 스퀴즈 수급 유입되며 단기 추세 반등 시도중",
            "ショートスクイーズ需給の流入による短期トレンド反発シグナル",
            "short-squeeze buying flow driving a bullish reversal",
        )
    return (
        "눌림목 거래량 건조 후 수급 살아나며 반등 시도중",
        "押し目での出来高減少後、需給回復とともに反発を狙うシグナル",
        "dry-volume pullback followed by fresh bullish demand",
    )


def build_x_hook_pair(res):
    ko, jp, _ = build_x_hook_triplet(res)
    return ko, jp


def build_x_hook_line(res):
    return build_x_hook_triplet(res)[0]


def build_x_post_message(res):
    """[X 포스팅 양식] 실시간 감지 중립화 양식 · 3안 일본어 헤더 · 감지가격/SL/참고저항구간(tp) · 강화 면책 문구"""
    base = str(res.get("base_coin") or res.get("base") or str(res.get("symbol", "")).replace("USDT", "")).upper()
    symbol = str(res.get("symbol", "")).upper()
    is_long = bool(res.get("is_long_term") or res.get("track_type") == "TRACK_D")
    price = to_float(res.get("price"))
    e_low = to_float(res.get("entry_low"), price * 0.9970)
    e_high = to_float(res.get("entry_high"), price * 1.0015)
    sl_p = to_float(res.get("stop_price"))

    tps, _, _ = _safe_tp_triplet(res.get("tps"), res.get("tp_pcts"), price)

    jp_header = "リアルタイムコインスキャナー検出銘柄📊\n#仮想通貨 #アルトコイン\n\n"
    footer_tags = f"#코인시황 #코인신호 #코인 #재테크 #{base}" if base else "#코인시황 #코인신호 #코인 #재테크"
    long_line = "【장기전략감지】\n" if is_long else ""

    return (
        f"{jp_header}"
        f"{long_line}"
        "🔺️실시간 코인 검색기에 포착된 종목😎\n\n"
        f"${base} ({symbol})\n\n"
        f"- 감지가격: {fmt_price(e_low)} ~ {fmt_price(e_high)} USDT\n"
        f"- SL: {fmt_price(sl_p)} (전략 무효화 기준)\n"
        "- 참고저항구간(tp)\n"
        f"- tp1: {fmt_price(tps[0])}\n"
        f"- tp2: {fmt_price(tps[1])}\n"
        f"- tp3: {fmt_price(tps[2])}\n\n"
        "여러분은 어떤 코인에 관심이 있으신가요?\n\n"
        f"{footer_tags}\n\n"
        f"{X_POST_DISCLAIMER}"
    )


def build_rumble_signal_post_message(res):
    """[럼블(Rumble) 포착 업로드용 1탭 복사 양식 — Title + Description(해시태그 통합)]"""
    base = str(res.get("base_coin") or res.get("base") or str(res.get("symbol", "")).replace("USDT", "")).upper()
    symbol = str(res.get("symbol", "")).upper()
    is_long = bool(res.get("is_long_term") or res.get("track_type") == "TRACK_D")
    price = to_float(res.get("price"))
    e_low = to_float(res.get("entry_low"), price * 0.9970)
    e_high = to_float(res.get("entry_high"), price * 1.0015)
    sl_p = to_float(res.get("stop_price"))
    sl_pct = int(round(to_float(res.get("sl_pct"), LONGTERM_SL_PCT if is_long else FIXED_SL_PCT)))
    tps, tp_pcts, _ = _safe_tp_triplet(res.get("tps"), res.get("tp_pcts"), price)
    p1, p2, p3 = tp_pcts[0], tp_pcts[1], tp_pcts[2]

    long_prefix = "【Long-Term Position】Expected Holding: 1+ Month\n" if is_long else ""
    title_prefix = "[Long-Term] " if is_long else ""
    rumble_title = f"{title_prefix}${base} ({symbol}) {BRAND_FULL} Alert | TP3 +{p3:g}% Setup"
    hashtags_en = f"#{base} #Crypto #Altcoin #CryptoSignals #Trading #Bybit #BCS"
    rumble_desc = (
        f"{long_prefix}"
        f"🔺️Spotted on the {BRAND_FULL} ({BRAND_NAME})😎\n"
        f"${base} ({symbol})\n"
        f"Entry Zone: {fmt_price(e_low)} ~ {fmt_price(e_high)} USDT\n"
        f"SL: {fmt_price(sl_p)} (-{sl_pct}%)\n"
        f"TP1: {fmt_price(tps[0])} (+{p1:g}%)\n"
        f"TP2: {fmt_price(tps[1])} (+{p2:g}%)\n"
        f"TP3: {fmt_price(tps[2])} (+{p3:g}%)\n\n"
        f"How high do you think #{base} will go?\n"
        "Anyone currently holding this?\n\n"
        f"{hashtags_en}\n\n"
        f"{RUMBLE_DISCLAIMER_EN}"
    )

    return (
        f"<b>📺 [Rumble 영문 포착 복사 양식 · ${html.escape(base)}]</b>\n"
        f"🔗 업로드: https://rumble.com/upload.php\n\n"
        f"<b>1) Title (터치 복사)</b>\n<code>{html.escape(rumble_title)}</code>\n\n"
        f"<b>2) Description (해시태그 포함 · 터치 복사)</b>\n<pre>{html.escape(rumble_desc)}</pre>"
    )


def build_rumble_profit_post_message(vp):
    """[럼블(Rumble) 익절 리플레이 업로드용 1탭 복사 양식 — Title + Description(해시태그 통합)]"""
    base = str(vp.get("base_coin") or str(vp.get("symbol", "")).replace("USDT", "")).upper()
    symbol = str(vp.get("symbol", "")).upper()
    is_long = bool(vp.get("is_long_term") or vp.get("track_type") == "TRACK_D")
    entry_p = to_float(vp.get("entry_price"))
    exit_p = to_float(vp.get("exit_price"), entry_p)
    tot_pct = to_float(vp.get("realized_weighted_pct"))
    max_fav = to_float(vp.get("max_favorable_pct"), tot_pct)
    hold_en = _fmt_hold_duration(vp.get("hold_minutes", 60), lang="en")

    long_prefix = "【Long-Term Position】\n" if is_long else ""
    title_prefix = "[Long-Term] " if is_long else ""
    rumble_title = f"{title_prefix}${base} ({symbol}) +{tot_pct:.2f}% Profit Replay | {BRAND_FULL}"
    hashtags_en = f"#{base} #Crypto #CryptoProfit #Altcoin #TradingReplay #Bybit #BCS"
    rumble_desc = (
        f"{long_prefix}"
        f"🎯 {BRAND_FULL} ({BRAND_NAME}) Profit Replay 😎\n"
        f"${base} ({symbol})\n"
        f"Entry Price: {fmt_price(entry_p)} USDT\n"
        f"Exit Price: {fmt_price(exit_p)} USDT\n"
        f"Peak Gain: +{max_fav:.1f}%\n"
        f"Final Return: +{tot_pct:.2f}% (Held {hold_en})\n\n"
        f"Did you catch this #{base} move?\n"
        "Follow and turn on notifications for real-time scanner alerts!\n\n"
        f"{hashtags_en}\n\n"
        f"{RUMBLE_DISCLAIMER_EN}"
    )

    return (
        f"<b>📺 [Rumble 영문 익절 복사 양식 · ${html.escape(base)}]</b>\n"
        f"🔗 업로드: https://rumble.com/upload.php\n\n"
        f"<b>1) Title (터치 복사)</b>\n<code>{html.escape(rumble_title)}</code>\n\n"
        f"<b>2) Description (해시태그 포함 · 터치 복사)</b>\n<pre>{html.escape(rumble_desc)}</pre>"
    )


def build_x_intent_reply_markup(x_post_text, button_label="🚀 X(트위터) 앱에 본문 자동 입력하기"):
    encoded_text = urllib.parse.quote(str(x_post_text or ""), safe="")
    intent_url = clean_url(f"{SCHEME}x.com/intent/post?text={encoded_text}")
    return {"inline_keyboard": [[{"text": button_label, "url": intent_url}]]}


# =============================================================================
# 3. 공통 자막 스펙 (B.C.S · 리텐션 예고 훅 · 엔딩 · 채널방문 · 포착근거 마지막)
# =============================================================================
def _unified_opening_spec(lang="kr_jp", step_str="1 / 5"):
    if lang == "en":
        return {
            "step": step_str, "tag": "INTRO",
            "l1": f"Hello, this is {BRAND_NAME} 👋",
            "l2": f"{WATERMARK_HANDLE} {BRAND_FULL} Briefing",
            "sub": "",
            "tts_text": "Hello, this is B C S.",
        }
    return {
        "step": step_str, "tag": "INTRO",
        "l1": f"안녕하세요, {BRAND_NAME}입니다 👋",
        "l2": f"X · {WATERMARK_HANDLE} 불리쉬 코인 검색기 브리핑",
        "sub": f"こんにちは、{BRAND_NAME}です！仮想通貨スキャナーブリーフィング",
        "tts_text": "こんにちは、ビーシーエスです。",
    }


def _unified_hook_spec(base, is_profit=False, lang="kr_jp", step_str="2 / 5"):
    """오프닝 직후 시청 지속시간(리텐션) 극대화 자막"""
    if lang == "en":
        l2_en = f"Watch the live ${base} chart replay unfold" if is_profit else f"Watch the live ${base} chart setup unfold"
        return {
            "step": step_str, "tag": "HOOK",
            "l1": "Detection rationale is revealed at the end — stay tuned! 👀",
            "l2": l2_en,
            "sub": "",
            "tts_text": "The detection rationale is revealed at the end of this video, so make sure to watch until the finish.",
        }
    l2_kr = f"${base} 사후 추적 리플레이 차트 전개 중!" if is_profit else f"${base} 실시간 차트 흐름을 먼저 확인해 보세요"
    return {
        "step": step_str, "tag": "HOOK",
        "l1": "영상 끝에 포착 근거가 나오니 꼭 확인하세요 👀",
        "l2": l2_kr,
        "sub": "動画の最後に検出根拠が出ますので、必ずご確認ください！",
        "tts_text": "動画の最後に検出根拠が出ますので、ぜひ最後までご確認ください。",
    }


def _unified_follow_spec(lang="kr_jp", step_str="4 / 5"):
    if lang == "en":
        return {
            "step": step_str, "tag": "FOLLOW",
            "l1": "Please Follow + Turn on Notifications! 🔔",
            "l2": f"{WATERMARK_HANDLE} Real-Time Crypto Scanner Alerts",
            "sub": "",
            "tts_text": "Please follow and turn on notifications!",
        }
    return {
        "step": step_str, "tag": "FOLLOW",
        "l1": "팔로우 + 알림설정 부탁드립니다! 🔔",
        "l2": f"X · {WATERMARK_HANDLE} 실시간 코인 스캐너 알림",
        "sub": f"フォロー＋通知設定よろしくお願いします！ · {WATERMARK_HANDLE}",
        "tts_text": "フォローと通知設定、よろしくお願いします！",
    }


def _rumble_en_channel_cta_spec(step_str="5 / 6"):
    return {
        "step": step_str, "tag": "CHANNEL",
        "l1": "Visit our channel to watch real-time chart videos!",
        "l2": f"Live Chart Alerts · {WATERMARK_HANDLE}",
        "sub": "",
        "tts_text": "Visit our channel to watch real-time chart videos.",
    }


def _build_signal_video_narration(res, tp1_p, tp2_p, tp3_p, p1, p2, p3, tmpdir, lang="kr_jp"):
    """
    [포착 차트 영상 나레이션 · AI 엔진 2초 오프닝 + 포착근거 맨 마지막 배치]
    """
    base = str(res.get("base_coin") or res.get("base") or str(res.get("symbol", "")).replace("USDT", "")).upper()
    hook_ko = str(res.get("x_hook_ko") or "").strip()
    hook_jp = str(res.get("x_hook_jp") or "").strip()
    hook_en = str(res.get("x_hook_en") or "").strip()
    if not hook_ko or not hook_jp or not hook_en:
        t_ko, t_jp, t_en = build_x_hook_triplet(res)
        hook_ko = hook_ko or t_ko
        hook_jp = hook_jp or t_jp
        hook_en = hook_en or t_en

    t1_s, t2_s, t3_s = fmt_price(tp1_p), fmt_price(tp2_p), fmt_price(tp3_p)
    t1_num, t2_num, t3_num = t1_s.replace(",", ""), t2_s.replace(",", ""), t3_s.replace(",", "")

    if lang == "en":
        voice, rate, gtts_lang = EN_TTS_VOICE, EN_TTS_RATE, "en"
        raw_specs = [
            _unified_opening_spec("en", step_str="1 / 6"),
            _unified_hook_spec(base, is_profit=False, lang="en", step_str="2 / 6"),
            {
                "step": "3 / 6", "tag": "TARGETS",
                "l1": f'1st Res "${t1_s}" · 2nd Res "${t2_s}"',
                "l2": f'3rd Resistance "${t3_s}" (+{p1:g}% / +{p2:g}% / +{p3:g}%)',
                "sub": "",
                "tts_text": f"Reference resistance levels are {t1_num} dollars, {t2_num} dollars, and {t3_num} dollars.",
            },
            _unified_follow_spec("en", step_str="4 / 6"),
            _rumble_en_channel_cta_spec(step_str="5 / 6"),
            {
                "step": "6 / 6", "tag": "REASON",
                "l1": f'${base} spotted on "{hook_en}"',
                "l2": "Detected on algorithmic scanner criteria 🎯",
                "sub": "",
                "tts_text": f"Here is the detection rationale. {base} was spotted on scanner criteria based on {hook_en}.",
            },
        ]
    else:
        voice, rate, gtts_lang = JP_TTS_VOICE, JP_TTS_RATE, "ja"
        raw_specs = [
            _unified_opening_spec("kr_jp", step_str="1 / 5"),
            _unified_hook_spec(base, is_profit=False, lang="kr_jp", step_str="2 / 5"),
            {
                "step": "3 / 5", "tag": "TARGETS",
                "l1": f'1차 저항 "${t1_s}" · 2차 저항 "${t2_s}"',
                "l2": f'3차 저항 "${t3_s}" 기준 (+{p1:g}% / +{p2:g}% / +{p3:g}%)',
                "sub": f"参考抵抗帯：1次 ${t1_s} · 2次 ${t2_s} · 3次 ${t3_s}",
                "tts_text": f"参考抵抗ラインは、1次、{t1_num}ドル。2次、{t2_num}ドル。3次、{t3_num}ドルです。",
            },
            _unified_follow_spec("kr_jp", step_str="4 / 5"),
            {
                "step": "5 / 5", "tag": "REASON",
                "l1": f'${base} 종목은 "{hook_ko}"',
                "l2": "근거로 검색기 전략 조건에 포착되었습니다 🎯",
                "sub": f"【検出根拠】{base}：{hook_jp}",
                "tts_text": f"検出根拠です。{base}は、{hook_jp}の根拠で、スキャナーの戦略条件に検出されました。",
            },
        ]

    durs, paths = [], []
    tts_ok, tts_err = True, ""
    for idx, sp in enumerate(raw_specs):
        mp3_p = os.path.join(tmpdir, f"sig_tts_{lang}_{idx}.mp3")
        ok, err = synth_voice_segment(sp["tts_text"], mp3_p, voice=voice, rate=rate, gtts_lang=gtts_lang)
        if not ok:
            tts_ok, tts_err = False, err
            break
        durs.append(probe_audio_duration_sec(mp3_p, default_sec=3.5))
        paths.append(mp3_p)

    if not tts_ok or len(durs) != len(raw_specs):
        durs = [2.0, 3.8, 5.4, 2.6, 2.8, 4.8] if lang == "en" else [2.0, 3.8, 5.4, 2.6, 4.8]
        paths = [""] * len(raw_specs)

    candle_start_sec = 3.0
    s0 = 0.35
    e0 = s0 + durs[0]

    s1 = max(e0 + 0.35, 3.05)
    e1 = s1 + durs[1]

    arrow_start_sec = max(e1 + 0.45, 9.20)
    s2 = arrow_start_sec
    e2 = s2 + durs[2]
    arrow_end_sec = max(e2 + 0.25, arrow_start_sec + 5.20)

    s3 = max(e2 + 0.45, arrow_end_sec - 0.10)
    e3 = s3 + durs[3]

    starts = [s0, s1, s2, s3]
    ends = [e0, e1, e2, e3]
    cursor = e3
    for i in range(4, len(raw_specs)):
        si = cursor + 0.45
        ei = si + durs[i]
        starts.append(si)
        ends.append(ei)
        cursor = ei

    final_total_sec = max(22.0, cursor + 0.85)
    if final_total_sec > MAX_VIDEO_SEC:
        gap = 0.25
        s1 = max(e0 + gap, 3.02)
        e1 = s1 + durs[1]
        arrow_start_sec = max(e1 + gap, 7.60)
        s2 = arrow_start_sec
        e2 = s2 + durs[2]
        arrow_end_sec = max(e2 + 0.20, arrow_start_sec + 4.40)
        s3 = max(e2 + gap, arrow_end_sec - 0.10)
        e3 = s3 + durs[3]
        starts, ends, cursor = [s0, s1, s2, s3], [e0, e1, e2, e3], e3
        for i in range(4, len(raw_specs)):
            si = cursor + gap
            ei = si + durs[i]
            starts.append(si)
            ends.append(ei)
            cursor = ei
        final_total_sec = max(cursor + 0.70, min(MAX_VIDEO_SEC, cursor + 0.85))

    segments = []
    for i, sp in enumerate(raw_specs):
        segments.append({
            "step": sp["step"], "tag": sp["tag"],
            "l1": sp["l1"], "l2": sp["l2"], "sub": sp["sub"],
            "audio_path": paths[i], "audio_start": round(starts[i], 3),
            "audio_dur": round(durs[i], 3), "audio_end": round(ends[i], 3),
            "sub_start": round(0.0 if i == 0 else starts[i] - 0.12, 3),
            "sub_end": round(final_total_sec if i == len(raw_specs) - 1 else starts[i + 1] - 0.12, 3),
        })

    return {
        "segments": segments,
        "candle_start_sec": round(candle_start_sec, 3),
        "arrow_start_sec": round(arrow_start_sec, 3),
        "arrow_end_sec": round(arrow_end_sec, 3),
        "reason_start_sec": round(starts[-1], 3),
        "total_sec": round(final_total_sec, 3),
        "tts_ok": tts_ok,
        "tts_err": tts_err,
    }


def _build_profit_narration_plan(close_info, entry_p, total_realized_pct, created_at, tmpdir, lang="kr_jp"):
    """
    [사후 추적 리플레이 영상 나레이션 · AI 엔진 2초 오프닝 + 포착근거 맨 마지막 배치]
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
                "l2": "Scanner tracking completed ❤️",
                "sub": "",
                "tts_text": f"Detected price {entry_num} dollars. Scanner tracking completed with a plus {pct_spoken} percent move.",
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
                "l1": f'{date_en}, spotted on "{hook_en}"',
                "l2": f"${base} triggered on the {BRAND_NAME} scanner 🎯",
                "sub": "",
                "tts_text": f"Here is the detection rationale. On {date_en_spoken}, {base} was spotted on the scanner based on {hook_en}.",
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
                "l2": "스캐너 추적 완료되었습니다 ❤️",
                "sub": f"検出価格 ${entry_str} · 基準価格比 +{pct_str}% を記録しました ❤️",
                "tts_text": f"検出価格、{entry_num}ドル。基準価格比、プラス{pct_spoken}パーセントを記録しました。",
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
                "l1": f'{date_ko}, "{hook_ko}" 근거로',
                "l2": f"${base} 종목이 검색기에 포착되었습니다 🎯",
                "sub": f"【検出根拠】{date_jp}、「{hook_jp}」で{base}を捕捉",
                "tts_text": f"検出根拠です。{date_jp}、「{hook_jp}」の根拠で、{base}がスキャナーに捕捉されました。",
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

    play_start_sec = 3.0
    s0 = 0.35
    e0 = s0 + durs[0]

    s1 = max(e0 + 0.35, 3.05)
    e1 = s1 + durs[1]

    s2 = max(e1 + 1.10, 12.20)
    e2 = s2 + durs[2]

    play_end_sec = max(17.50, e2 + 0.70)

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
        s1 = max(e0 + gap, 3.02)
        e1 = s1 + durs[1]
        s2 = max(e1 + 0.55, 9.60)
        e2 = s2 + durs[2]
        play_end_sec = max(14.50, e2 + 0.45)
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
        "play_start_sec": round(play_start_sec, 3),
        "play_end_sec": round(play_end_sec, 3),
        "reason_start_sec": round(starts[-1], 3),
        "total_sec": round(final_total_sec, 3),
    }, final_total_sec, tts_ok, tts_err


# =============================================================================
# 4. 실전 <포착알림차트영상> 엔진
#    - 피보나치 제거 → 반투명 그린 존(상방 저항) + 반투명 레드 존(하단 기준)
#    - 우측 파란색 가격폭 측정 수직 화살표 + 상단 로열 블루(#2962ff) 측정 박스
# =============================================================================
def generate_signal_chart_video_bytes(res, lang="kr_jp"):
    global LAST_VIDEO_ERROR
    LAST_VIDEO_ERROR = ""
    is_en = (str(lang).lower() == "en")

    if not shutil.which("ffmpeg"):
        LAST_VIDEO_ERROR = "ffmpeg 미설치"
        return None
    if not _ensure_playwright():
        LAST_VIDEO_ERROR = "Playwright 준비 실패"
        return None

    symbol = str(res.get("symbol", "")).upper().strip()
    base = str(res.get("base_coin") or res.get("base") or symbol.replace("USDT", "")).upper()
    orig_entry = to_float(res.get("price"))
    if not symbol or orig_entry <= 0:
        LAST_VIDEO_ERROR = f"유효하지 않은 포착 심볼/가격({symbol}, {orig_entry})"
        return None

    track_type = str(res.get("track_type", "TRACK_A"))
    is_long = bool(res.get("is_long_term") or track_type == "TRACK_D")
    sub_s = str(res.get("sub_strategy", "")).upper()
    score = int(to_float(res.get("score"), 88))

    df, chart_tf = _load_signal_chart_df(symbol, is_long)
    if df.empty or len(df) < 20:
        LAST_VIDEO_ERROR = f"{symbol} 포착 차트 캔들 데이터 부족"
        return None

    latest_row = df.iloc[-1]
    price = to_float(latest_row["close"], orig_entry)
    if price <= 0:
        price = orig_entry
    ratio_adj = price / orig_entry if orig_entry > 0 else 1.0
    sl_pct = int(round(to_float(res.get("sl_pct"), LONGTERM_SL_PCT if is_long else FIXED_SL_PCT)))
    sl_p = to_float(res.get("stop_price"), orig_entry * (1.0 - sl_pct / 100.0)) * ratio_adj
    tps_safe, tp_pcts_safe, _ = _safe_tp_triplet(res.get("tps"), res.get("tp_pcts"), orig_entry)
    tp1_p, tp2_p, tp3_p = tps_safe[0] * ratio_adj, tps_safe[1] * ratio_adj, tps_safe[2] * ratio_adj
    p1, p2, p3 = tp_pcts_safe[0], tp_pcts_safe[1], tp_pcts_safe[2]

    candle_min_low, candle_max_high = to_float(df["low"].min(), price * 0.97), to_float(df["high"].max(), price * 1.02)
    low_piv, high_piv = min(candle_min_low, price * 0.988), max(candle_max_high, price * 1.010)
    if high_piv <= low_piv:
        low_piv, high_piv = price * 0.985, price * 1.015

    core_span = max(high_piv - low_piv, price * 0.018)
    up_comp = float(np.clip((core_span * 0.44) / max(tp3_p - high_piv, price * 0.02), 0.05, 1.0)) if tp3_p > high_piv else 1.0
    down_comp = float(np.clip((core_span * 0.14) / max(low_piv - sl_p, price * 0.008), 0.06, 1.0)) if sl_p < low_piv else 1.0

    def _fwd(val):
        v = to_float(val, price)
        return (high_piv + (v - high_piv) * up_comp) if v > high_piv else ((low_piv - (low_piv - v) * down_comp) if v < low_piv else v)

    tz_use = timezone.utc if is_en else KST
    tz_offset_sec = 0 if is_en else (9 * 3600)
    tz_suffix = "UTC" if is_en else "KST"

    candles_js, vol_js, ma5_js, ma9_js, ma20_js, time_strs = [], [], [], [], [], []
    tf_str = str(chart_tf).upper().strip()
    step_sec = {"720": 43200, "240": 14400, "60": 3600, "15": 900}.get(tf_str, 43200 if is_long else 3600)

    last_ts_sec = -1
    for _, row in df.iterrows():
        ts_ms = to_float(row["timestamp"])
        ts_sec = int(ts_ms // 1000) + tz_offset_sec
        if ts_sec <= last_ts_sec:
            ts_sec = last_ts_sec + step_sec
        last_ts_sec = ts_sec
        o_v, h_v, l_v, c_v, v_v = to_float(row["open"]), to_float(row["high"]), to_float(row["low"]), to_float(row["close"]), to_float(row["volume"])
        candles_js.append({"time": ts_sec, "open": _fwd(o_v), "high": _fwd(h_v), "low": _fwd(l_v), "close": _fwd(c_v)})
        vol_js.append({"time": ts_sec, "value": v_v, "color": "rgba(38,166,154,0.38)" if c_v >= o_v else "rgba(239,83,80,0.38)"})
        ma5_js.append({"time": ts_sec, "value": _fwd(row["ma5"])} if pd.notna(row.get("ma5")) else None)
        ma9_js.append({"time": ts_sec, "value": _fwd(row["ma9"])} if pd.notna(row.get("ma9")) else None)
        ma20_js.append({"time": ts_sec, "value": _fwd(row["ma20"])} if pd.notna(row.get("ma20")) else None)
        time_strs.append(datetime.fromtimestamp(ts_ms / 1000.0, tz=tz_use).strftime(f"%Y-%m-%d %H:%M {tz_suffix}"))

    ws_tail = [{"time": candles_js[-1]["time"] + (i * step_sec)} for i in range(1, 31)]
    entry_idx = len(candles_js) - 1
    replay_start_idx = min(max(0, entry_idx - 2), max(12, int(len(candles_js) * 0.28)))

    y_bot_bound = min(_fwd(sl_p), _fwd(candle_min_low)) - core_span * 0.06
    y_top_bound = max(_fwd(tp3_p), _fwd(candle_max_high)) + core_span * 0.14
    tf_name = {"720": "12H", "240": "4H", "60": "1H", "15": "15m"}.get(tf_str, "12H" if is_long else "1H")
    tf_label = f"{tf_name} · LONG-TERM" if is_long else f"{tf_name} · BYBIT"
    track_badge = {
        "TRACK_A": "TRACK A · TTM Squeeze", "TRACK_B": "TRACK B · 24H Breakout",
        "TRACK_C": "TRACK C · Deep Pullback",
        "TRACK_D": "LONG-TERM · Track D6 Spring" if ("D6" in sub_s or "스프링" in sub_s) else "LONG-TERM · Track D Macro",
        "TRACK_E": "TRACK E · SFP Reversal", "TRACK_F": "TRACK F · BTC RS Leader",
        "TRACK_G": "TRACK G · Short Squeeze", "TRACK_H": "TRACK H · Top5 DNA",
    }.get(track_type, track_type)

    decimals = 6 if price < 0.01 else (5 if price < 1 else (4 if price < 10 else (3 if price < 1000 else 2)))
    ai_nodes = build_coin_real_agent_nodes(res, is_profit=False, tp3_pct=p3, sl_pct=sl_pct)

    diff_tp3 = max(0.0, tp3_p - price)
    measure_text = f"{fmt_price(diff_tp3)} (+{p3:g}%)"

    ui_footer = VIDEO_FOOTER_NFA_EN if is_en else VIDEO_FOOTER_NFA_KR
    ui_init_step = "1 / 6" if is_en else "1 / 5"
    ui_phases = {
        "thumb": "📊 감지가격 → 1차 · 2차 · 3차 저항구간" if not is_en else "📊 Detected → 1st · 2nd · 3rd Resistance",
        "scan": "📈 Bullish Setup Chart Unfolding..." if is_en else "📈 불리쉬 타점 실시간 차트 전개 중...",
        "entry": "🟢 DETECT Trigger Locked!" if is_en else "🟢 전략 조건 감지 구간 도달!",
        "tp1": f"📊 1st Resistance · TP1 (+{p1:g}%)" if is_en else f"📊 1차 저항선 구간 (+{p1:g}%)",
        "tp2": f"📊 2nd Resistance · TP2 (+{p2:g}%)" if is_en else f"📊 2차 저항선 구간 (+{p2:g}%)",
        "tp3": f"📊 3rd Resistance · TP3 (+{p3:g}%)" if is_en else f"📊 3차 저항선 구간 (+{p3:g}%)",
        "reason": f"🔍 Detection Rationale Revealed! · {WATERMARK_HANDLE}" if is_en else f"🔍 포착 근거 공개! · {WATERMARK_HANDLE}",
        "outro": f"🔔 Follow + Notifications · {WATERMARK_HANDLE}" if is_en else f"🔔 팔로우 + 알림설정 · {WATERMARK_HANDLE}",
    }
    line_titles = {
        "tp3": f"3rd Res (+{p3:g}%)" if is_en else f"3차 저항선 (+{p3:g}%)",
        "tp2": f"2nd Res (+{p2:g}%)" if is_en else f"2차 저항선 (+{p2:g}%)",
        "tp1": f"1st Res (+{p1:g}%)" if is_en else f"1차 저항선 (+{p1:g}%)",
        "sl": f"Base Line (-{sl_pct}%)" if is_en else f"하단 기준선 (-{sl_pct}%)",
    }

    js_errors = []
    try:
        from playwright.sync_api import sync_playwright
        with tempfile.TemporaryDirectory() as tmpdir:
            sfx = generate_sfx_pack(tmpdir)
            plan = _build_signal_video_narration(res, tp1_p, tp2_p, tp3_p, p1, p2, p3, tmpdir, lang=lang)
            segments = plan["segments"]
            total_sec = plan["total_sec"]
            candle_start_sec = plan["candle_start_sec"]
            arrow_start_sec = plan["arrow_start_sec"]
            arrow_end_sec = plan["arrow_end_sec"]
            reason_start_sec = plan["reason_start_sec"]
            tts_ok = plan["tts_ok"]

            total_frames = max(240, int(round(total_sec * IN_FPS)))
            tts_tracks = [(seg["audio_path"], seg["audio_start"], 1.22) for seg in segments if seg.get("audio_path")] if tts_ok else []
            tp_span = max(0.5, arrow_end_sec - arrow_start_sec)
            sfx_tracks = [
                (sfx["whoosh"], 1.00, 0.28),
                (sfx["tick"], 1.45, 0.22),
                (sfx["tick"], 2.05, 0.20),
                (sfx["lock"], 2.45, 0.32),
                (sfx["tp1"], arrow_start_sec + tp_span * 0.28, 0.28),
                (sfx["tp2"], arrow_start_sec + tp_span * 0.62, 0.28),
                (sfx["tp3"], arrow_start_sec + tp_span * 0.94, 0.34),
                (sfx["lock"], reason_start_sec, 0.24),
            ]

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
                "entryIdx": entry_idx, "startIdx": replay_start_idx,
                "lowPiv": low_piv, "highPiv": high_piv, "upComp": up_comp, "downComp": down_comp, "decimals": decimals,
                "yBot": y_bot_bound, "yTop": y_top_bound,
                "entryY": _fwd(price), "tp1Y": _fwd(tp1_p), "tp2Y": _fwd(tp2_p), "tp3Y": _fwd(tp3_p), "slY": _fwd(sl_p),
                "p1": p1, "p2": p2, "p3": p3, "slPct": sl_pct,
                "inFps": IN_FPS, "totalFrames": total_frames,
                "candleStart": candle_start_sec, "arrowStart": arrow_start_sec, "arrowEnd": arrow_end_sec,
                "segs": sub_meta_js, "uiP": ui_phases, "lineT": line_titles, "aiNodes": ai_nodes,
            }

            intro_html = build_ai_intro_html(
                f"${base}USDT.P",
                f"SIGNAL LOCK-ON · {score} PTS",
                is_profit=False,
                footer_stat=f"⚡ DETECTED ${fmt_price(price)} · SL -{sl_pct}% · RES3 +{p3:g}% · 10 AGENTS VERIFIED",
            )
            wave_bars = "".join('<div class="wbar"></div>' for _ in range(14))
            sub_jp_display = "none" if is_en else "block"
            zone_legend_lbl = "■ RES / BASE ZONE" if is_en else "■ 저항 · 기준 구간"

            html_tpl = """<!DOCTYPE html><html><head><meta charset="utf-8">__LW_JS__
<style>
*{box-sizing:border-box;margin:0;padding:0;-webkit-font-smoothing:antialiased}
body{background:#0b101d;font-family:'Noto Sans CJK KR','Noto Sans KR','Noto Sans CJK JP','Segoe UI',-apple-system,Roboto,sans-serif;color:#d1d4dc;width:960px;height:1280px;overflow:hidden}
.tv-wrap{width:960px;height:1280px;background:#0b101d;display:flex;flex-direction:column}
/* 상단 종목명 헤더 (84px) */
.tv-topbar{height:__TOP_H__px;background:#141b2c;border-bottom:1px solid #24304a;display:flex;flex-direction:column;justify-content:center;gap:4px;padding:6px 18px}
.tb-row{display:flex;align-items:center;justify-content:space-between}
.tv-left,.tv-right{display:flex;align-items:center;gap:8px}
.tv-symbol{font-size:23px;font-weight:900;color:#fff;letter-spacing:0.2px}
.tv-tf-badge{background:#233150;color:#e0e7f1;font-size:12px;font-weight:800;padding:3px 8px;border-radius:5px}
.tv-score-pill{background:linear-gradient(90deg,#2563eb,#00b4d8);color:#fff;font-size:12px;font-weight:800;padding:3px 10px;border-radius:6px}
.tv-handle-pill{background:rgba(255,255,255,0.08);border:1px solid #3d4862;color:#f0f6ff;font-size:12px;font-weight:800;padding:3px 9px;border-radius:6px}
.tv-ohlc{display:flex;gap:10px;font-size:12.5px;font-weight:700;color:#94a3b8}
.tv-val-up{color:#26a69a}.tv-val-dn{color:#ef5350}
/* 메인 차트 박스 (820px) */
#chart-box{position:relative;width:960px;height:__CHART_H__px;overflow:hidden;border:4px solid transparent}
.tv-ma-legend{position:absolute;top:10px;left:14px;z-index:20;display:flex;flex-wrap:wrap;gap:12px;font-size:12px;font-weight:700;background:rgba(11,16,29,0.88);padding:5px 11px;border-radius:6px;border:1px solid #24304a}
/* 피보나치 대체: 트레이딩뷰 반투명 그린/레드 존 */
#zone-overlay{position:absolute;inset:0;pointer-events:none;z-index:12;overflow:hidden}
.tv-zone-green{position:absolute;background:linear-gradient(180deg,rgba(16,185,129,0.22) 0%,rgba(16,185,129,0.10) 100%);border-top:1.5px solid rgba(52,211,153,0.65);border-bottom:1px solid rgba(52,211,153,0.45)}
.tv-zone-red{position:absolute;background:linear-gradient(180deg,rgba(239,68,68,0.12) 0%,rgba(239,68,68,0.24) 100%);border-bottom:1.5px solid rgba(248,113,113,0.65)}
#arrow-overlay{position:absolute;inset:0;pointer-events:none;z-index:26;opacity:0}
#tp-svg{position:absolute;inset:0;width:960px;height:__CHART_H__px;overflow:visible}
.tp-tag{position:absolute;border-radius:8px;padding:6px 12px;font-size:14px;font-weight:900;color:#0b111e;white-space:nowrap;box-shadow:0 6px 18px rgba(0,0,0,0.55);opacity:0;transform:translate(-50%,-100%)}
.tp-tag-1{background:#4cc9f0;border:1.5px solid #fff}.tp-tag-2{background:#06d6a0;border:1.5px solid #fff}.tp-tag-3{background:#ffd166;border:1.5px solid #fff;font-size:15px}
/* 우측 상단 1순위 로열 블루(#2962ff) 가격폭 측정 박스 */
.tv-measure-box{position:absolute;background:#2962ff;border:1.5px solid #60a5fa;color:#ffffff;border-radius:8px;padding:5px 12px;font-size:13.5px;font-weight:900;white-space:nowrap;box-shadow:0 6px 18px rgba(41,98,255,0.45);transform:translate(-50%,-100%);opacity:0}
.phase-pill{position:absolute;top:46px;left:50%;transform:translateX(-50%);z-index:28;background:rgba(12,18,32,0.90);border:1.8px solid #00e5ff;color:#eef6ff;font-size:15.5px;font-weight:900;padding:6px 18px;border-radius:999px;box-shadow:0 8px 22px rgba(0,0,0,0.50);white-space:nowrap}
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
    <div class="tb-row"><div class="tv-left"><span class="tv-symbol">__SYM__</span><span class="tv-tf-badge">__TFLBL__</span></div><div class="tv-right"><span class="tv-score-pill">__TRK_BADGE__</span><span class="tv-handle-pill">__HANDLE__</span></div></div>
    <div class="tb-row"><div class="tv-ohlc"><span>O <span id="oh-o" class="tv-val-up">-</span></span><span>H <span id="oh-h" class="tv-val-up">-</span></span><span>L <span id="oh-l" class="tv-val-up">-</span></span><span>C <span id="oh-c" class="tv-val-up">-</span></span></div><span id="top-time" style="font-size:12px;font-weight:700;color:#b2b5be">-</span></div>
  </div>
  <div id="chart-box">
    <div class="tv-ma-legend" id="ma-legend"><span style="color:#00e5ff">● MA(5) <span id="lg-m5">-</span></span><span style="color:#ffd166">● MA(9) <span id="lg-m9">-</span></span><span style="color:#2962ff">● MA(20) <span id="lg-m20">-</span></span><span style="color:#10b981">__ZONE_LBL__</span></div>
    <div id="zone-overlay"></div>
    <div class="phase-pill" id="phase-pill">__INIT_PHASE__</div>
    <div id="arrow-overlay">
      <svg id="tp-svg" viewBox="0 0 960 __CHART_H__">
        <defs>
          <linearGradient id="tp-grad" x1="0%" y1="100%" x2="100%" y2="0%"><stop offset="0%" stop-color="#00e676"/><stop offset="45%" stop-color="#4cc9f0"/><stop offset="100%" stop-color="#ffd166"/></linearGradient>
          <filter id="tp-glow" x="-25%" y="-25%" width="150%" height="150%"><feDropShadow dx="0" dy="0" stdDeviation="4.5" flood-color="#4cc9f0" flood-opacity="0.75"/></filter>
        </defs>
        <!-- 우측 파란색 가격폭 측정 밴드 및 수직 화살표 -->
        <rect id="m-band" x="0" y="0" width="38" height="0" fill="rgba(41,98,255,0.16)" stroke="rgba(96,165,250,0.45)" stroke-width="1" opacity="0"/>
        <line id="m-line" x1="0" y1="0" x2="0" y2="0" stroke="#3b82f6" stroke-width="2.6" opacity="0"/>
        <polygon id="m-head" points="0,0 -6,11 6,11" fill="#60a5fa" stroke="#fff" stroke-width="0.8" opacity="0"/>

        <path id="tp-path-1" d="" fill="none" stroke="url(#tp-grad)" stroke-width="5.2" stroke-linecap="round" filter="url(#tp-glow)"/>
        <path id="tp-path-2" d="" fill="none" stroke="url(#tp-grad)" stroke-width="5.2" stroke-linecap="round" filter="url(#tp-glow)"/>
        <path id="tp-path-3" d="" fill="none" stroke="url(#tp-grad)" stroke-width="5.4" stroke-linecap="round" filter="url(#tp-glow)"/>
        <circle id="pt-entry" cx="0" cy="0" r="7" fill="#00e676" stroke="#fff" stroke-width="2.4"/>
        <circle id="pt-tp1" cx="0" cy="0" r="6.5" fill="#4cc9f0" stroke="#fff" stroke-width="2.2" opacity="0"/>
        <circle id="pt-tp2" cx="0" cy="0" r="6.5" fill="#06d6a0" stroke="#fff" stroke-width="2.2" opacity="0"/>
        <circle id="pt-tp3" cx="0" cy="0" r="7.5" fill="#ffd166" stroke="#fff" stroke-width="2.4" opacity="0"/>
        <polygon id="tp-head" points="0,0 -20,-10 -14,0 -20,10" fill="#ffd166" stroke="#fff" stroke-width="1.2"/>
      </svg>
      <div id="tag-tp1" class="tp-tag tp-tag-1">1차 저항 $__T1S__</div>
      <div id="tag-tp2" class="tp-tag tp-tag-2">2차 저항 $__T2S__</div>
      <div id="tag-tp3" class="tp-tag tp-tag-3">3차 저항 $__T3S__</div>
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
function invScale(y){return y>C.highPiv?C.highPiv+(y-C.highPiv)/Math.max(C.upComp,1e-6):(y<C.lowPiv?C.lowPiv-(C.lowPiv-y)/Math.max(C.downComp,1e-6):y);}
function fmtReal(val){const p=invScale(val);if(p<=0)return '0.0000';return p>=1000?p.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}):p.toFixed(C.decimals);}

const chart=LightweightCharts.createChart(document.getElementById('chart-box'),{
  width:952,height:__CHART_INNER_H__,
  layout:{background:{type:'solid',color:'#0b101d'},textColor:'#d1d4dc',fontSize:12},
  grid:{vertLines:{color:'#162033'},horzLines:{color:'#162033'}},
  watermark:{visible:true,fontSize:60,horzAlign:'center',vertAlign:'center',color:'rgba(209,212,220,0.13)',text:'__HANDLE__',fontStyle:'bold'},
  rightPriceScale:{borderColor:'#24304a',scaleMargins:{top:0.06,bottom:0.09},entireTextOnly:true},
  timeScale:{borderColor:'#24304a',timeVisible:true,rightOffset:2},
  localization:{locale:'en-US',priceFormatter:fmtReal}
});
chart.addLineSeries({color:'rgba(0,0,0,0)',lineWidth:1,priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false}).setData([{time:C.candles[0].time,value:C.yBot},{time:C.wsTail[C.wsTail.length-1].time,value:C.yTop}]);
const candleSeries=chart.addCandlestickSeries({upColor:'#26a69a',downColor:'#ef5350',borderUpColor:'#26a69a',borderDownColor:'#ef5350',wickUpColor:'#26a69a',wickDownColor:'#ef5350',priceLineVisible:false,lastValueVisible:false,priceFormat:{type:'custom',minMove:Math.pow(10,-C.decimals),formatter:fmtReal}});
const ma5Series=chart.addLineSeries({color:'#00e5ff',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false});
const ma9Series=chart.addLineSeries({color:'#ffd166',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false});
const ma20Series=chart.addLineSeries({color:'#2962ff',lineWidth:2.2,priceLineVisible:false,lastValueVisible:false});
const volSeries=chart.addHistogramSeries({priceFormat:{type:'volume'},priceScaleId:'vol_scale',priceLineVisible:false,lastValueVisible:false});
chart.priceScale('vol_scale').applyOptions({scaleMargins:{top:0.90,bottom:0.0}});
[
  {p:C.tp3Y,c:'#10b981',t:C.lineT.tp3},
  {p:C.tp2Y,c:'#06d6a0',t:C.lineT.tp2},
  {p:C.tp1Y,c:'#4cc9f0',t:C.lineT.tp1},
  {p:C.slY,c:'#ef476f',t:C.lineT.sl}
].forEach(x=>candleSeries.createPriceLine({price:x.p,color:x.c,lineWidth:2,lineStyle:2,axisLabelVisible:true,title:x.t}));
candleSeries.setData(C.candles.concat(C.wsTail));chart.timeScale().fitContent();

const elO=document.getElementById('oh-o'),elH=document.getElementById('oh-h'),elL=document.getElementById('oh-l'),elC=document.getElementById('oh-c'),elTime=document.getElementById('top-time'),elM5=document.getElementById('lg-m5'),elM9=document.getElementById('lg-m9'),elM20=document.getElementById('lg-m20');
const elProg=document.getElementById('prog-fill'),elPhase=document.getElementById('phase-pill'),elArrowOv=document.getElementById('arrow-overlay'),cbox=document.getElementById('chart-box');
const elP1=document.getElementById('tp-path-1'),elP2=document.getElementById('tp-path-2'),elP3=document.getElementById('tp-path-3');
const elPtE=document.getElementById('pt-entry'),elPt1=document.getElementById('pt-tp1'),elPt2=document.getElementById('pt-tp2'),elPt3=document.getElementById('pt-tp3'),elHead=document.getElementById('tp-head');
const elTag1=document.getElementById('tag-tp1'),elTag2=document.getElementById('tag-tp2'),elTag3=document.getElementById('tag-tp3');
const elMBand=document.getElementById('m-band'),elMLine=document.getElementById('m-line'),elMHead=document.getElementById('m-head'),elMBox=document.getElementById('measure-box');
const elSubStep=document.getElementById('sub-step'),elSubL1=document.getElementById('sub-l1'),elSubL2=document.getElementById('sub-l2'),elSubJp=document.getElementById('sub-jp'),elSubBox=document.getElementById('sub-box');
let len1=1,len2=1,len3=1,geoReady=false,mX=800,mY0=490,mY3=205;

function buildZoneAndArrowGeometry(){
  const psW=(chart.priceScale('right')&&chart.priceScale('right').width)?chart.priceScale('right').width():86;
  const plotRight=Math.max(360,952-(psW||86)-6);
  let x0=chart.timeScale().timeToCoordinate(C.candles[C.entryIdx].time); if(x0===null||!isFinite(x0))x0=plotRight*0.72;
  let y0=candleSeries.priceToCoordinate(C.entryY),y1=candleSeries.priceToCoordinate(C.tp1Y),y2=candleSeries.priceToCoordinate(C.tp2Y),y3=candleSeries.priceToCoordinate(C.tp3Y),ySl=candleSeries.priceToCoordinate(C.slY);
  if(y0===null||!isFinite(y0))y0=490;if(y1===null||!isFinite(y1))y1=y0-95;if(y2===null||!isFinite(y2))y2=y0-190;if(y3===null||!isFinite(y3))y3=y0-285;if(ySl===null||!isFinite(ySl))ySl=y0+75;

  // 피보나치 대체 반투명 그린 존(상단) + 반투명 레드 존(하단) 렌더링
  try{
    const zOv=document.getElementById('zone-overlay');
    if(zOv){
      zOv.innerHTML='';
      const zStart=Math.max(12, x0 - 110);
      const zEnd=Math.max(zStart+60, plotRight - 6);
      const zW=zEnd - zStart;
      if(y0 > y3 + 4){
        const gDiv=document.createElement('div');
        gDiv.className='tv-zone-green';
        gDiv.style.left=zStart.toFixed(1)+'px';
        gDiv.style.width=zW.toFixed(1)+'px';
        gDiv.style.top=y3.toFixed(1)+'px';
        gDiv.style.height=(y0 - y3).toFixed(1)+'px';
        zOv.appendChild(gDiv);
      }
      if(ySl > y0 + 4){
        const rDiv=document.createElement('div');
        rDiv.className='tv-zone-red';
        rDiv.style.left=zStart.toFixed(1)+'px';
        rDiv.style.width=zW.toFixed(1)+'px';
        rDiv.style.top=y0.toFixed(1)+'px';
        rDiv.style.height=(ySl - y0).toFixed(1)+'px';
        zOv.appendChild(rDiv);
      }
    }
  }catch(e){}

  const aw=Math.max(90,plotRight-x0-12),x1=x0+aw*0.30,x2=x0+aw*0.58,x3=x0+aw*0.86;
  const mkQ=(ax,ay,bx,by)=>'M '+ax.toFixed(1)+' '+ay.toFixed(1)+' Q '+(ax+(bx-ax)*0.58).toFixed(1)+' '+(ay-(ay-by)*0.28).toFixed(1)+' '+bx.toFixed(1)+' '+by.toFixed(1);
  elP1.setAttribute('d',mkQ(x0,y0,x1,y1));elP2.setAttribute('d',mkQ(x0,y0,x2,y2));elP3.setAttribute('d',mkQ(x0,y0,x3,y3));
  len1=Math.max(1,elP1.getTotalLength());len2=Math.max(1,elP2.getTotalLength());len3=Math.max(1,elP3.getTotalLength());
  elP1.style.strokeDasharray=len1.toFixed(1);elP2.style.strokeDasharray=len2.toFixed(1);elP3.style.strokeDasharray=len3.toFixed(1);
  elPtE.setAttribute('cx',x0.toFixed(1));elPtE.setAttribute('cy',y0.toFixed(1));elPt1.setAttribute('cx',x1.toFixed(1));elPt1.setAttribute('cy',y1.toFixed(1));
  elPt2.setAttribute('cx',x2.toFixed(1));elPt2.setAttribute('cy',y2.toFixed(1));elPt3.setAttribute('cx',x3.toFixed(1));elPt3.setAttribute('cy',y3.toFixed(1));

  // 우측 가격폭 측정 수직 화살표 & 로열 블루 측정 박스 좌표
  mX = Math.min(plotRight - 22, x0 + aw * 0.94);
  mY0 = y0;
  mY3 = y3;
  elMBand.setAttribute('x', (mX - 19).toFixed(1));
  elMBand.setAttribute('width', '38');
  elMLine.setAttribute('x1', mX.toFixed(1));
  elMLine.setAttribute('x2', mX.toFixed(1));
  elMBox.style.left = Math.max(95, Math.min(plotRight - 88, mX)).toFixed(1) + 'px';
  elMBox.style.top = Math.max(44, y3 - 10).toFixed(1) + 'px';

  // 저항선 배지 세로 최소 간격(36px) 충돌 회피
  const minGap = 36;
  const yTag3 = Math.max(88, Math.min(730, y3 - 14));
  const yTag2 = Math.max(yTag3 + minGap, Math.min(766, y2 - 14));
  const yTag1 = Math.max(yTag2 + minGap, Math.min(802, y1 - 14));
  const pT = (el, tx, topY) => {
    el.style.left = Math.max(95, Math.min(plotRight - 115, tx)).toFixed(1) + 'px';
    el.style.top = topY.toFixed(1) + 'px';
  };
  pT(elTag3, x3, yTag3);
  pT(elTag2, x2, yTag2);
  pT(elTag1, x1, yTag1);
  geoReady = true;
}

function setTpArrowStage(stage,frac){
  if(!geoReady)buildZoneAndArrowGeometry();
  const ease=1-Math.pow(1-Math.max(0.02,Math.min(1.0,frac)),2.2);
  [elP1,elP2,elP3,elPt1,elPt2,elPt3,elTag1,elTag2,elTag3].forEach(x=>x.style.opacity='0');
  if(stage<=0){
    elArrowOv.style.opacity='0';
    elMBand.style.opacity='0';elMLine.style.opacity='0';elMHead.style.opacity='0';elMBox.style.opacity='0';
    return;
  }
  elArrowOv.style.opacity='1';
  let ap=elP1,al=len1,mProg=0.33*ease;
  if(stage===1){elP1.style.opacity='1';if(ease>=0.88){elPt1.style.opacity='1';elTag1.style.opacity='1';}}
  else if(stage===2){elP1.style.opacity='0.30';elP1.style.strokeDashoffset='0';elPt1.style.opacity='0.85';elTag1.style.opacity='0.78';elP2.style.opacity='1';ap=elP2;al=len2;mProg=0.33+0.33*ease;if(ease>=0.88){elPt2.style.opacity='1';elTag2.style.opacity='1';}}
  else{elP1.style.opacity='0.24';elP1.style.strokeDashoffset='0';elP2.style.opacity='0.28';elP2.style.strokeDashoffset='0';elPt1.style.opacity='0.80';elPt2.style.opacity='0.85';elTag1.style.opacity='0.72';elTag2.style.opacity='0.78';elP3.style.opacity='1';ap=elP3;al=len3;mProg=0.66+0.34*ease;if(ease>=0.88){elPt3.style.opacity='1';elTag3.style.opacity='1';}}
  const curL=al*ease; ap.style.strokeDashoffset=(al-curL).toFixed(1);
  const pt=ap.getPointAtLength(curL),pp=ap.getPointAtLength(Math.max(0,curL-3.5));
  elHead.setAttribute('transform','translate('+pt.x.toFixed(1)+','+pt.y.toFixed(1)+') rotate('+(Math.atan2(pt.y-pp.y,pt.x-pp.x)*180/Math.PI).toFixed(1)+')');

  // 우측 파란색 가격폭 측정 수직 화살표 + 로열 블루 박스 동기화
  const curMY = mY0 - (mY0 - mY3) * Math.min(1.0, mProg);
  const bandH = Math.max(2, mY0 - curMY);
  elMBand.setAttribute('y', curMY.toFixed(1));
  elMBand.setAttribute('height', bandH.toFixed(1));
  elMBand.style.opacity = '1';
  elMLine.setAttribute('y1', mY0.toFixed(1));
  elMLine.setAttribute('y2', curMY.toFixed(1));
  elMLine.style.opacity = '1';
  elMHead.setAttribute('transform', 'translate(' + mX.toFixed(1) + ',' + curMY.toFixed(1) + ')');
  elMHead.style.opacity = '1';
  elMBox.style.opacity = (stage === 3 && ease >= 0.85) ? '1' : '0';
}

__AI_INTRO_JS__

window.__renderFrame=function(fi){
  const t = fi / C.inFps;
  const totalSec = C.totalFrames / C.inFps;
  const isThumb = (t < 1.0);
  const isIntroHold = (t >= 1.0 && t < C.candleStart);
  const isCandle = (t >= C.candleStart && t < C.arrowStart);
  const isArrow = (t >= C.arrowStart && t <= C.arrowEnd);
  const isLoop = (t > totalSec - 0.65);

  let seg = C.segs[C.segs.length - 1];
  for(const s of C.segs){ if(t >= s.s0 && t < s.s1){ seg = s; break; } }
  elSubStep.textContent = seg.step;
  elSubL1.textContent = seg.l1;
  elSubL2.textContent = seg.l2;
  elSubJp.textContent = seg.sub || '';
  if(seg.tag === 'REASON'){
    elSubL1.style.fontSize='21px'; elSubL2.style.fontSize='20px'; elSubL2.style.color='#00ff9d';
    elSubBox.style.borderColor='rgba(0,255,157,0.72)';
  } else if(seg.tag === 'HOOK'){
    elSubL1.style.fontSize='22px'; elSubL2.style.fontSize='20px'; elSubL2.style.color='#38bdf8';
    elSubBox.style.borderColor='rgba(56,189,248,0.68)';
  } else {
    elSubL1.style.fontSize='23px'; elSubL2.style.fontSize='21px';
    elSubL2.style.color = (seg.tag==='TARGETS') ? '#00e676' : ((seg.tag==='CHANNEL') ? '#4cc9f0' : '#ffd166');
    elSubBox.style.borderColor='rgba(76,201,240,0.48)';
  }

  let showIdx = C.entryIdx, frac = 1.0;
  if(isThumb){
    showIdx = C.entryIdx; elProg.style.width='0%';
    elPhase.textContent = C.uiP.thumb; elPhase.style.borderColor='#00e5ff';
  } else if(isIntroHold){
    showIdx = C.startIdx; elProg.style.width='0%';
    elPhase.textContent = C.uiP.scan; elPhase.style.borderColor='#00e5ff';
  } else if(isCandle){
    const p = (t - C.candleStart) / Math.max(0.1, C.arrowStart - C.candleStart);
    elProg.style.width = (p * 50.0).toFixed(1) + '%';
    const pos = C.startIdx + p * (C.entryIdx - C.startIdx);
    showIdx = Math.min(C.entryIdx, Math.floor(pos));
    frac = Math.min(1.0, Math.max(0.20, pos - Math.floor(pos)));
    if(t >= C.arrowStart - 0.12){ showIdx = C.entryIdx; frac = 1.0; }
    elPhase.textContent = (showIdx >= C.entryIdx - 1) ? C.uiP.entry : C.uiP.scan;
    elPhase.style.borderColor = '#00e676';
  } else if(isArrow){
    const p = (t - C.arrowStart) / Math.max(0.1, C.arrowEnd - C.arrowStart);
    elProg.style.width = (50.0 + p * 50.0).toFixed(1) + '%';
    if(p < 0.333){ elPhase.textContent=C.uiP.tp1; elPhase.style.borderColor='#4cc9f0'; }
    else if(p < 0.666){ elPhase.textContent=C.uiP.tp2; elPhase.style.borderColor='#06d6a0'; }
    else { elPhase.textContent=C.uiP.tp3; elPhase.style.borderColor='#ffd166'; }
  } else {
    elProg.style.width='100%';
    elPhase.textContent = (seg.tag==='REASON') ? C.uiP.reason : C.uiP.outro;
    elPhase.style.borderColor = (seg.tag==='REASON') ? '#00ff9d' : '#00e5ff';
  }

  const dispC=[];
  for(let i=0;i<=showIdx;i++){
    const s=C.candles[i];
    if(i===showIdx && isCandle && frac<0.999){
      const cN=s.open+(s.close-s.open)*frac;
      dispC.push({time:s.time,open:s.open,high:Math.max(s.open,cN,s.open+(s.high-s.open)*frac),low:Math.min(s.open,cN,s.open+(s.low-s.open)*frac),close:cN});
    } else dispC.push(s);
  }
  for(let i=showIdx+1;i<C.candles.length;i++)dispC.push({time:C.candles[i].time});
  for(let i=0;i<C.wsTail.length;i++)dispC.push(C.wsTail[i]);
  candleSeries.setData(dispC);
  volSeries.setData(C.vols.slice(0,showIdx+1));
  ma5Series.setData(C.ma5.slice(0,showIdx+1).filter(Boolean));
  ma9Series.setData(C.ma9.slice(0,showIdx+1).filter(Boolean));
  ma20Series.setData(C.ma20.slice(0,showIdx+1).filter(Boolean));

  const lb=dispC[showIdx], cls=(lb.close>=lb.open)?'tv-val-up':'tv-val-dn';
  elO.textContent=fmtReal(lb.open);elO.className=cls;elH.textContent=fmtReal(lb.high);elH.className=cls;
  elL.textContent=fmtReal(lb.low);elL.className=cls;elC.textContent=fmtReal(lb.close);elC.className=cls;
  elTime.textContent=C.tAll[showIdx];
  elM5.textContent=C.ma5[showIdx]?fmtReal(C.ma5[showIdx].value):'-';
  elM9.textContent=C.ma9[showIdx]?fmtReal(C.ma9[showIdx].value):'-';
  elM20.textContent=C.ma20[showIdx]?fmtReal(C.ma20[showIdx].value):'-';
  candleSeries.setMarkers(showIdx>=C.entryIdx?[{time:C.candles[C.entryIdx].time,position:'belowBar',color:'#00e676',shape:'arrowUp',text:'DETECT',size:2}]:[]);

  let bMode='scan', bTag='SCANNING', bCol='transparent', tagCol='#00e5ff';
  if(isThumb){
    setTpArrowStage(3, 1.0);
    bMode='star'; bTag='LOCK-ON ★'; tagCol='#ffd166';
  } else if(isLoop){
    setTpArrowStage(3, 1.0);
    bMode='scan'; bTag='READY'; tagCol='#00e5ff';
  } else if(isIntroHold){
    setTpArrowStage(0, 0.0);
    bMode='wink'; bTag='HELLO! ;)'; tagCol='#38bdf8';
  } else if(isCandle){
    setTpArrowStage(0, 0.0);
    if(showIdx>=C.entryIdx-2){ bMode='spotted'; bTag='SPOTTED !'; tagCol='#67e8f9'; }
    else { bMode='scan'; bTag='SCANNING'; tagCol='#00e5ff'; }
  } else if(isArrow){
    const p=(t-C.arrowStart)/Math.max(0.1,C.arrowEnd-C.arrowStart);
    if(p<0.333){ setTpArrowStage(1,p/0.333); bMode='happy'; bTag='RES 1 ^_^'; bCol='#4cc9f0'; tagCol='#22d3ee'; }
    else if(p<0.666){ setTpArrowStage(2,(p-0.333)/0.333); bMode='bullish'; bTag='RES 2 BULLISH!'; bCol='#06d6a0'; tagCol='#00ff9d'; }
    else { setTpArrowStage(3,(p-0.666)/0.334); bMode='dollar'; bTag='RES 3 ★'; bCol='#ffd166'; tagCol='#00f59b'; }
  } else {
    setTpArrowStage(3, 1.0);
    if(seg.tag==='REASON'){ bMode='star'; bTag='SIGNAL KEY ★'; tagCol='#ffd166'; }
    else if(seg.tag==='FOLLOW'){ bMode='heart'; bTag='THANK YOU ♥'; tagCol='#ff5c93'; }
    else if(seg.tag==='CHANNEL'){ bMode='wink'; bTag='VISIT US ;)'; tagCol='#38bdf8'; }
    else { bMode='dollar'; bTag='RES 3 ★'; tagCol='#00f59b'; }
  }
  cbox.style.borderColor=bCol;

  renderAIIntroOverlay(t);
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
  buildZoneAndArrowGeometry();
  window.__renderFrame(0);
  window.__SIG_VID_READY=true;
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
                .replace("__TRK_BADGE__", html.escape(f"{track_badge} · {score} pts"))
                .replace("__HANDLE__", html.escape(WATERMARK_HANDLE))
                .replace("__ZONE_LBL__", html.escape(zone_legend_lbl))
                .replace("__INIT_PHASE__", html.escape(ui_phases["thumb"]))
                .replace("__T1S__", fmt_price(tp1_p)).replace("__T2S__", fmt_price(tp2_p)).replace("__T3S__", fmt_price(tp3_p))
                .replace("__MEASURE_TXT__", html.escape(measure_text))
                .replace("__INIT_STEP__", html.escape(ui_init_step))
                .replace("__WAVE_BARS__", wave_bars)
                .replace("__UI_FOOTER__", html.escape(ui_footer))
                .replace("__CFG_JSON__", json.dumps(cfg_obj, ensure_ascii=False))
            )

            html_path = os.path.join(tmpdir, f"signal_video_{lang}.html")
            out_mp4 = os.path.join(tmpdir, f"signal_video_{lang}.mp4")
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(html_content)

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"])
                try:
                    page = browser.new_page(viewport={"width": CHART_CSS_W, "height": CHART_CSS_H}, device_scale_factor=1.5)
                    page.on("pageerror", lambda err: js_errors.append(str(err)))
                    page.goto(Path(html_path).resolve().as_uri(), wait_until="load", timeout=25000)
                    page.wait_for_function("window.__SIG_VID_READY === true", timeout=15000)
                    page.wait_for_timeout(140)
                    for fi in range(total_frames):
                        page.evaluate(f"window.__renderFrame({fi})")
                        page.screenshot(path=os.path.join(tmpdir, f"sf_{fi:04d}.png"), type="png")
                finally:
                    browser.close()

            video_bytes, enc_err = encode_hd_mp4_with_sfx(
                os.path.join(tmpdir, "sf_%04d.png"), out_mp4, total_sec,
                tts_tracks=tts_tracks, sfx_tracks=sfx_tracks, in_fps=IN_FPS, out_fps=OUT_FPS,
            )
            if not video_bytes:
                LAST_VIDEO_ERROR = f"포착 영상({lang}) ffmpeg 오류: {enc_err}"
                print(f"[포착 차트 영상 실패] {LAST_VIDEO_ERROR}")
                return None

            print(f"[B.C.S 포착 차트 영상 완료({lang})] {symbol} ({tf_name}, {len(df)}봉 · {VIDEO_W}x{VIDEO_H} {IN_FPS}fps) | {len(segments)}단계 · {total_sec:.1f}초 · TTS={'OK' if tts_ok else 'OFF'}")
            return {"video": video_bytes, "width": VIDEO_W, "height": VIDEO_H, "duration": round(total_sec, 1)}
    except Exception as e:
        err_extra = f" | JS: {js_errors[0][:120]}" if js_errors else ""
        LAST_VIDEO_ERROR = f"포착 영상({lang}) 예외: {str(e)[:150]}{err_extra}"
        print(f"[포착 차트 영상 예외] {symbol}: {LAST_VIDEO_ERROR}")
        return None


# =============================================================================
# 5. 실전 <사후 추적 리플레이 영상> 엔진
#    - 반투명 그린 존(감지가격~최고/종료가) + 반투명 레드 존(감지가격~하단기준선)
#    - 우측 파란색 가격폭 측정 수직 화살표 + 로열 블루(#2962ff) 측정 박스
# =============================================================================
def generate_profit_replay_videos_bundle(close_info, include_clean=True, lang="kr_jp"):
    global LAST_VIDEO_ERROR
    LAST_VIDEO_ERROR = ""
    is_en = (str(lang).lower() == "en")

    if not shutil.which("ffmpeg"):
        LAST_VIDEO_ERROR = "ffmpeg 미설치"
        return None
    if not _ensure_playwright():
        LAST_VIDEO_ERROR = "Playwright 준비 실패"
        return None

    symbol = str(close_info.get("symbol", "")).upper().strip()
    base = str(close_info.get("base_coin") or symbol.replace("USDT", "")).upper()
    entry_p = to_float(close_info.get("entry_price"))
    if not symbol or entry_p <= 0:
        LAST_VIDEO_ERROR = f"유효하지 않은 심볼/진입가({symbol}, {entry_p})"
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
        LAST_VIDEO_ERROR = f"{symbol} {tf_label} 캔들 데이터 API 조회 실패"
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
        LAST_VIDEO_ERROR = f"{symbol} 리플레이 구간 캔들 부족({len(df_win)}개)"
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
        "tp3": "🚀 3rd Resistance Reached · Trailing" if is_en else "🚀 3차 저항선 돌파 · 추세 추적",
        "tp2": "📊 2nd Resistance Confirmed" if is_en else "📊 2차 저항선 돌파 · 안착",
        "tp1": "✅ 1st Resistance Reached" if is_en else "✅ 1차 저항선 도달",
    }
    line_titles = {
        "tp3": f"3rd Res (+{p3:g}%)" if is_en else f"3차 저항선 (+{p3:g}%)",
        "tp2": f"2nd Res (+{p2:g}%)" if is_en else f"2차 저항선 (+{p2:g}%)",
        "tp1": f"1st Res (+{p1:g}%)" if is_en else f"1차 저항선 (+{p1:g}%)",
        "sl": f"Base Line (-{sl_pct}%)" if is_en else f"하단 기준선 (-{sl_pct}%)",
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
                (sfx["whoosh"], 1.00, 0.28),
                (sfx["tick"], 1.45, 0.22),
                (sfx["tick"], 2.05, 0.20),
                (sfx["lock"], 2.45, 0.30),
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
.tv-ma-legend{position:absolute;top:10px;left:14px;z-index:20;display:flex;gap:12px;font-size:12px;font-weight:700;background:rgba(11,16,29,0.88);padding:5px 11px;border-radius:6px;border:1px solid #24304a}
/* 반투명 그린/레드 존 */
#zone-overlay{position:absolute;inset:0;pointer-events:none;z-index:12;overflow:hidden}
.tv-zone-green{position:absolute;background:linear-gradient(180deg,rgba(16,185,129,0.22) 0%,rgba(16,185,129,0.10) 100%);border-top:1.5px solid rgba(52,211,153,0.65);border-bottom:1px solid rgba(52,211,153,0.45)}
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
/* 우측 상단 1순위 로열 블루(#2962ff) 가격폭 측정 박스 */
.tv-measure-box{position:absolute;background:#2962ff;border:1.5px solid #60a5fa;color:#ffffff;border-radius:8px;padding:5px 12px;font-size:13.5px;font-weight:900;white-space:nowrap;box-shadow:0 6px 18px rgba(41,98,255,0.45);transform:translate(-50%,-100%);opacity:0}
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
    <div class="tv-ma-legend"><span style="color:#00e5ff">● MA(5) <span id="lg-m5">-</span></span><span style="color:#ffd166">● MA(9) <span id="lg-m9">-</span></span><span style="color:#2962ff">● MA(20) <span id="lg-m20">-</span></span></div>
    <div id="zone-overlay"></div>
    <div class="live-hud" id="live-hud"><div class="pnl-pill" id="pnl-box"><span class="pnl-label">CHANGE</span><span class="pnl-val" id="pnl-val">+0.0%</span></div><div id="stage-pill" class="stage-pill"></div></div>
    <canvas id="fx-canvas" width="960" height="__CHART_H__"></canvas>
    <div id="result-overlay">
      <svg id="arc-svg" viewBox="0 0 960 __CHART_H__">
        <!-- 우측 파란색 가격폭 측정 밴드 및 수직 화살표 -->
        <rect id="m-band" x="0" y="0" width="38" height="0" fill="rgba(41,98,255,0.16)" stroke="rgba(96,165,250,0.45)" stroke-width="1" opacity="0"/>
        <line id="m-line" x1="0" y1="0" x2="0" y2="0" stroke="#3b82f6" stroke-width="2.6" opacity="0"/>
        <polygon id="m-head" points="0,0 -6,11 6,11" fill="#60a5fa" stroke="#fff" stroke-width="0.8" opacity="0"/>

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
  rightPriceScale:{borderColor:'#24304a',scaleMargins:{top:0.06,bottom:0.09},entireTextOnly:true},
  timeScale:{borderColor:'#24304a',timeVisible:true,rightOffset:2},
  localization:{locale:'en-US',priceFormatter:fmtP}
});
chart.addLineSeries({color:'rgba(0,0,0,0)',lineWidth:1,priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false}).setData([{time:C.candles[0].time,value:C.yMin},{time:C.wsTail[C.wsTail.length-1].time,value:C.yMax}]);
const candleSeries=chart.addCandlestickSeries({upColor:'#26a69a',downColor:'#ef5350',borderUpColor:'#26a69a',borderDownColor:'#ef5350',wickUpColor:'#26a69a',wickDownColor:'#ef5350',priceLineVisible:false,lastValueVisible:false,priceFormat:{type:'custom',minMove:Math.pow(10,-C.decimals),formatter:fmtP}});
const ma5Series=chart.addLineSeries({color:'#00e5ff',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false});
const ma9Series=chart.addLineSeries({color:'#ffd166',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false});
const ma20Series=chart.addLineSeries({color:'#2962ff',lineWidth:2.2,priceLineVisible:false,lastValueVisible:false});
const volSeries=chart.addHistogramSeries({priceFormat:{type:'volume'},priceScaleId:'vol_scale',priceLineVisible:false,lastValueVisible:false});
chart.priceScale('vol_scale').applyOptions({scaleMargins:{top:0.90,bottom:0.0}});
[
  {p:C.tp3P,c:'#10b981',t:C.lineT.tp3},
  {p:C.tp2P,c:'#06d6a0',t:C.lineT.tp2},
  {p:C.tp1P,c:'#4cc9f0',t:C.lineT.tp1},
  {p:C.slP,c:'#ef476f',t:C.lineT.sl}
].forEach(x=>candleSeries.createPriceLine({price:x.p,color:x.c,lineWidth:2,lineStyle:2,axisLabelVisible:true,title:x.t}));
candleSeries.setData(C.candles.concat(C.wsTail));chart.timeScale().fitContent();

const elO=document.getElementById('oh-o'),elH=document.getElementById('oh-h'),elL=document.getElementById('oh-l'),elC=document.getElementById('oh-c'),elTime=document.getElementById('top-time'),elM5=document.getElementById('lg-m5'),elM9=document.getElementById('lg-m9'),elM20=document.getElementById('lg-m20');
const elHud=document.getElementById('live-hud'),elPnl=document.getElementById('pnl-val'),elPnlBox=document.getElementById('pnl-box'),elStage=document.getElementById('stage-pill'),elProg=document.getElementById('prog-fill'),cbox=document.getElementById('chart-box');
const elOverlay=document.getElementById('result-overlay'),elArcPath=document.getElementById('arc-path'),elArcHead=document.getElementById('arc-head'),elExitGuide=document.getElementById('exit-guide'),elEntryGuide=document.getElementById('entry-guide'),elDotEntry=document.getElementById('dot-entry'),elDotExit=document.getElementById('dot-exit'),elCoExit=document.getElementById('callout-exit'),elCoEntry=document.getElementById('callout-entry'),elCaretExit=document.getElementById('caret-exit'),elCaretEntry=document.getElementById('caret-entry');
const elMBand=document.getElementById('m-band'),elMLine=document.getElementById('m-line'),elMHead=document.getElementById('m-head'),elMBox=document.getElementById('measure-box');
const elSubStep=document.getElementById('sub-step'),elSubL1=document.getElementById('sub-l1'),elSubL2=document.getElementById('sub-l2'),elSubJp=document.getElementById('sub-jp'),elSubBox=document.getElementById('sub-box');
const fx=document.getElementById('fx-canvas').getContext('2d');
let arcTotalLen=1,geometryReady=false,showExitGuide=false,showEntryGuide=false,mX=800,mY0=550,mY2=255;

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
  let y1=candleSeries.priceToCoordinate(C.entryP),y1Low=candleSeries.priceToCoordinate(C.candles[C.entryIdx].low),y2=candleSeries.priceToCoordinate(C.exitP),y2High=candleSeries.priceToCoordinate(C.candles[C.exitIdx].high),ySl=candleSeries.priceToCoordinate(C.slP);
  if(y1===null||!isFinite(y1))y1=550;if(y1Low===null||!isFinite(y1Low))y1Low=y1;if(y2===null||!isFinite(y2))y2=255;if(y2High===null||!isFinite(y2High))y2High=y2;if(ySl===null||!isFinite(ySl))ySl=y1+75;
  y1=Math.max(110,Math.min(685,y1));y1Low=Math.max(y1,Math.min(695,y1Low));y2=Math.max(115,Math.min(625,y2));y2High=Math.max(90,Math.min(y2,y2High));
  let peakY=y2High;for(let i=C.entryIdx;i<=C.exitIdx;i++){const hy=candleSeries.priceToCoordinate(C.candles[i].high);if(hy!==null&&isFinite(hy)&&hy<peakY)peakY=hy;}

  // 반투명 그린 존(감지가격~최고/종료) + 반투명 레드 존(감지가격~하단기준선)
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

  // 우측 파란색 가격폭 측정 수직 화살표 & 로열 블루 측정 박스 좌표
  mX = Math.min(plotRight - 22, x2 + 28);
  mY0 = y1;
  mY2 = y2;
  elMBand.setAttribute('x', (mX - 19).toFixed(1));
  elMBand.setAttribute('width', '38');
  elMLine.setAttribute('x1', mX.toFixed(1));
  elMLine.setAttribute('x2', mX.toFixed(1));
  elMBox.style.left = Math.max(95, Math.min(plotRight - 88, mX)).toFixed(1) + 'px';
  elMBox.style.top = Math.max(44, y2 - 10).toFixed(1) + 'px';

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

  // 우측 가격폭 측정 화살표 + 로열 블루 측정 박스 연동
  const curMY = mY0 - (mY0 - mY2) * p;
  elMBand.setAttribute('y', Math.min(mY0, curMY).toFixed(1));
  elMBand.setAttribute('height', Math.max(2, Math.abs(mY0 - curMY)).toFixed(1));
  elMBand.style.opacity = '1';
  elMLine.setAttribute('y1', mY0.toFixed(1));
  elMLine.setAttribute('y2', curMY.toFixed(1));
  elMLine.style.opacity = '1';
  elMHead.setAttribute('transform', 'translate(' + mX.toFixed(1) + ',' + curMY.toFixed(1) + ')');
  elMHead.style.opacity = '1';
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
  const isThumb = (t < 1.0);
  const isIntroHold = (t >= 1.0 && t < C.playStart);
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
  elL.textContent=fmtReal(lb.low);elL.className=cls;elC.textContent=fmtP(lb.close);elC.className=cls;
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
  renderAIIntroOverlay(t);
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
                LAST_VIDEO_ERROR = f"익절 리플레이({lang}) ffmpeg 오류: {voiced_error}"
                print(f"[익절 리플레이 실패] {LAST_VIDEO_ERROR}")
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
        LAST_VIDEO_ERROR = f"리플레이({lang}) 예외: {str(e)[:150]}{err_extra}"
        print(f"[세로형 리플레이 예외] {symbol}: {LAST_VIDEO_ERROR}")
        return None


def generate_profit_replay_video_bytes(close_info, lang="kr_jp"):
    """단일 영상 호환 래퍼"""
    bundle = generate_profit_replay_videos_bundle(close_info, include_clean=False, lang=lang)
    if isinstance(bundle, dict):
        return bundle.get("voiced") or bundle.get("clean")
    return None


# =============================================================================
# 6. 정적 초고화질 PNG 폴백 렌더러 (1920x2560 · @BCS_scanner · 슬림 상단 84px 반영)
# =============================================================================
def _render_tradingview_lightweight_chart(df, res, chart_tf="60"):
    if not _ensure_playwright():
        return None
    symbol = res.get("symbol", "")
    base = str(res.get("base_coin") or res.get("base") or symbol.replace("USDT", "")).upper()
    score = res.get("score", 88)
    track_type = res.get("track_type", "TRACK_A")
    is_long = bool(res.get("is_long_term") or track_type == "TRACK_D")
    sub_s = str(res.get("sub_strategy", "")).upper()

    latest_row = df.iloc[-1]
    price = to_float(latest_row["close"], to_float(res.get("price")))
    if price <= 0:
        price = to_float(res.get("price"), 1.0)
    open_last, high_last, low_last = to_float(latest_row["open"], price), to_float(latest_row["high"], price), to_float(latest_row["low"], price)
    orig_entry = to_float(res.get("price"), price)
    ratio_adj = price / orig_entry if orig_entry > 0 else 1.0
    sl_pct = int(round(to_float(res.get("sl_pct"), LONGTERM_SL_PCT if is_long else FIXED_SL_PCT)))
    sl_p = to_float(res.get("stop_price"), orig_entry * (1.0 - sl_pct / 100.0)) * ratio_adj
    tps_safe, tp_pcts_safe, _ = _safe_tp_triplet(res.get("tps"), res.get("tp_pcts"), orig_entry)
    tp1_p, tp2_p, tp3_p = tps_safe[0] * ratio_adj, tps_safe[1] * ratio_adj, tps_safe[2] * ratio_adj
    p1, p2, p3 = tp_pcts_safe[0], tp_pcts_safe[1], tp_pcts_safe[2]

    candle_min_low, candle_max_high = to_float(df["low"].min(), price * 0.97), to_float(df["high"].max(), price * 1.02)
    low_piv, high_piv = min(candle_min_low, price * 0.988), max(candle_max_high, price * 1.010)
    if high_piv <= low_piv:
        low_piv, high_piv = price * 0.985, price * 1.015
    core_span = max(high_piv - low_piv, price * 0.018)
    up_comp = float(np.clip((core_span * 0.36) / max(tp3_p - high_piv, price * 0.02), 0.04, 1.0)) if tp3_p > high_piv else 1.0
    down_comp = float(np.clip((core_span * 0.14) / max(low_piv - sl_p, price * 0.008), 0.06, 1.0)) if sl_p < low_piv else 1.0

    def _fwd(val):
        v = to_float(val, price)
        return (high_piv + (v - high_piv) * up_comp) if v > high_piv else ((low_piv - (low_piv - v) * down_comp) if v < low_piv else v)

    candles_js, ma5_js, ma9_js, ma20_js = [], [], [], []
    for _, row in df.iterrows():
        ts_sec = int(to_float(row["timestamp"]) // 1000) + (9 * 3600)
        candles_js.append({"time": ts_sec, "open": _fwd(row["open"]), "high": _fwd(row["high"]), "low": _fwd(row["low"]), "close": _fwd(row["close"])})
        if pd.notna(row.get("ma5")):
            ma5_js.append({"time": ts_sec, "value": _fwd(row["ma5"])})
        if pd.notna(row.get("ma9")):
            ma9_js.append({"time": ts_sec, "value": _fwd(row["ma9"])})
        if pd.notna(row.get("ma20")):
            ma20_js.append({"time": ts_sec, "value": _fwd(row["ma20"])})

    tf_str = str(chart_tf).upper().strip()
    step_sec = {"720": 43200, "240": 14400, "60": 3600, "15": 900}.get(tf_str, 43200 if is_long else 3600)
    whitespace_js = [{"time": candles_js[-1]["time"] + (i * step_sec)} for i in range(1, 7)]
    y_bot_bound, y_top_bound = min(_fwd(sl_p), _fwd(candle_min_low)) - core_span * 0.05, max(_fwd(tp3_p), _fwd(candle_max_high)) + core_span * 0.06
    kst_str = datetime.fromtimestamp(to_float(latest_row["timestamp"]) / 1000.0, tz=KST).strftime("%Y-%m-%d %H:%M KST")
    tf_name = {"720": "12H", "240": "4H", "60": "1H", "15": "15m"}.get(tf_str, "12H" if is_long else "1H")
    tf_label = f"{tf_name} · LONG-TERM" if is_long else f"{tf_name} · BYBIT"
    track_badge = {
        "TRACK_A": "TRACK A · TTM Squeeze", "TRACK_B": "TRACK B · 24H Breakout",
        "TRACK_C": "TRACK C · Deep Pullback",
        "TRACK_D": "LONG-TERM · Track D6 Spring" if ("D6" in sub_s or "스프링" in sub_s) else "LONG-TERM · Track D Macro",
        "TRACK_E": "TRACK E · SFP Reversal", "TRACK_F": "TRACK F · BTC RS Leader",
        "TRACK_G": "TRACK G · Short Squeeze", "TRACK_H": "TRACK H · Top5 DNA",
    }.get(track_type, track_type)
    decimals = 6 if price < 0.01 else (5 if price < 1 else (4 if price < 10 else (3 if price < 1000 else 2)))
    min_move = 10 ** (-decimals)

    html_content = f"""<!DOCTYPE html><html><head><meta charset="utf-8">{_get_lw_charts_script_tags()}
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#0b101d;font-family:'Noto Sans CJK KR','Noto Sans KR',-apple-system,sans-serif;color:#d1d4dc;width:960px;height:1280px;overflow:hidden}}
.tv-wrap{{width:960px;height:1280px;display:flex;flex-direction:column}}
.tv-topbar{{height:{TOPBAR_H}px;background:#141b2c;border-bottom:1px solid #24304a;display:flex;flex-direction:column;justify-content:center;gap:4px;padding:6px 18px}}
.tb-row{{display:flex;align-items:center;justify-content:space-between}}
.tv-symbol{{font-size:23px;font-weight:900;color:#fff}}.tv-tf-badge{{background:#233150;color:#e0e7f1;font-size:12px;font-weight:800;padding:3px 8px;border-radius:5px;margin-left:8px}}
.tv-score-pill{{background:#2563eb;color:#fff;font-size:12px;font-weight:800;padding:3px 10px;border-radius:6px}}
#chart-box{{position:relative;width:960px;height:{CHART_BOX_H}px}}
#bottom-panel{{height:{BOTTOM_PANEL_H}px;background:#0c1220;border-top:2px solid #24324f;padding:18px 24px;display:flex;flex-direction:column;justify-content:center;gap:14px}}
.cc-cta{{background:rgba(37,99,235,0.18);border:1.5px solid rgba(76,201,240,0.45);border-radius:12px;padding:14px 20px;font-size:23px;font-weight:900;color:#fff;text-align:center}}
.cc-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
.cc-box{{background:#161e30;border:1px solid #2a344c;border-radius:12px;padding:15px 10px;text-align:center}}
.cc-k{{font-size:13px;color:#94a3b8;display:block}}.cc-v{{font-size:21px;font-weight:900;color:#fff;display:block;margin-top:4px}}
.tv-footer{{height:{FOOTER_H}px;background:#070a12;display:flex;align-items:center;justify-content:space-between;padding:0 18px;font-size:11.5px;color:#8e94a4;font-weight:600}}
</style></head><body><div class="tv-wrap">
  <div class="tv-topbar">
    <div class="tb-row"><div><span class="tv-symbol">${html.escape(base)}USDT.P</span><span class="tv-tf-badge">{html.escape(tf_label)}</span></div><span class="tv-score-pill">{html.escape(track_badge)} · {score} pts</span></div>
    <div class="tb-row"><span style="font-size:12.5px;color:#26a69a">O {fmt_price(open_last)} H {fmt_price(high_last)} L {fmt_price(low_last)} C {fmt_price(price)}</span><span style="font-size:12px;color:#b2b5be">{kst_str}</span></div>
  </div>
  <div id="chart-box"></div>
  <div id="bottom-panel">
    <div class="cc-cta">{html.escape(WATERMARK_HANDLE)} ({html.escape(BRAND_NAME)}) 팔로우+알림설정 해주세요 ♥</div>
    <div class="cc-grid">
      <div class="cc-box"><span class="cc-k">감지 현재가</span><span class="cc-v">${fmt_price(price)}</span></div>
      <div class="cc-box"><span class="cc-k">하단 기준선</span><span class="cc-v" style="color:#ef476f">${fmt_price(sl_p)}</span></div>
      <div class="cc-box"><span class="cc-k">1차 · 2차 저항</span><span class="cc-v" style="color:#4cc9f0">+{p1:g}% / +{p2:g}%</span></div>
      <div class="cc-box"><span class="cc-k">3차 저항선</span><span class="cc-v" style="color:#ffd166">${fmt_price(tp3_p)}</span></div>
    </div>
  </div>
  <div class="tv-footer"><span>{html.escape(VIDEO_FOOTER_NFA_KR)}</span><span>{html.escape(WATERMARK_HANDLE)}</span></div>
</div><script>
const lowPiv={low_piv},highPiv={high_piv},upComp={up_comp},downComp={down_comp},decimals={decimals};
function invScale(y){{if(y>highPiv)return highPiv+(y-highPiv)/Math.max(upComp,1e-6);if(y<lowPiv)return lowPiv-(lowPiv-y)/Math.max(downComp,1e-6);return y;}}
function fmtReal(val){{const p=invScale(val);if(p<=0)return '0.0000';return p>=1000?p.toLocaleString('en-US',{{minimumFractionDigits:2,maximumFractionDigits:2}}):p.toFixed(decimals);}}
const chart=LightweightCharts.createChart(document.getElementById('chart-box'),{{width:960,height:{CHART_BOX_H},layout:{{background:{{type:'solid',color:'#0b101d'}},textColor:'#d1d4dc'}},grid:{{vertLines:{{color:'#162033'}},horzLines:{{color:'#162033'}}}},watermark:{{visible:true,fontSize:60,horzAlign:'center',vertAlign:'center',color:'rgba(209,212,220,0.13)',text:'{WATERMARK_HANDLE}',fontStyle:'bold'}},rightPriceScale:{{borderColor:'#24304a'}},timeScale:{{borderColor:'#24304a',timeVisible:true}},localization:{{locale:'en-US',priceFormatter:fmtReal}}}});
const cs=chart.addCandlestickSeries({{upColor:'#26a69a',downColor:'#ef5350',borderUpColor:'#26a69a',borderDownColor:'#ef5350',wickUpColor:'#26a69a',wickDownColor:'#ef5350',priceLineVisible:false,lastValueVisible:false,priceFormat:{{type:'custom',minMove:{min_move},formatter:fmtReal}}}});
const cData={json.dumps(candles_js)};
cs.setData([...cData,...{json.dumps(whitespace_js)}]);
cs.setMarkers([{{time:cData[cData.length-1].time,position:'belowBar',color:'#00e676',shape:'arrowUp',text:'DETECT',size:2}}]);
chart.addLineSeries({{color:'#00e5ff',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false}}).setData({json.dumps(ma5_js)});
chart.addLineSeries({{color:'#ffd166',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false}}).setData({json.dumps(ma9_js)});
chart.addLineSeries({{color:'#2962ff',lineWidth:2.2,priceLineVisible:false,lastValueVisible:false}}).setData({json.dumps(ma20_js)});
[{{p:{_fwd(tp3_p)},c:'#10b981',t:'3차 저항선 (+{p3:g}%)'}},{{p:{_fwd(tp2_p)},c:'#06d6a0',t:'2차 저항선 (+{p2:g}%)'}},{{p:{_fwd(tp1_p)},c:'#4cc9f0',t:'1차 저항선 (+{p1:g}%)'}},{{p:{_fwd(sl_p)},c:'#ef476f',t:'하단 기준선 (-{sl_pct}%)'}}].forEach(x=>cs.createPriceLine({{price:x.p,color:x.c,lineWidth:2,lineStyle:2,axisLabelVisible:true,title:x.t}}));
chart.addLineSeries({{color:'rgba(0,0,0,0)',lineWidth:1,priceLineVisible:false,lastValueVisible:false}}).setData([{{time:cData[0].time,value:{y_bot_bound}}},{{time:cData[cData.length-1].time,value:{y_top_bound}}}]);
chart.timeScale().fitContent();
requestAnimationFrame(()=>{{window.__CHART_DONE=true;}});
</script></body></html>"""

    tmp_html_path = None
    try:
        from playwright.sync_api import sync_playwright
        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
            f.write(html_content)
            tmp_html_path = f.name
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"])
            try:
                page = browser.new_page(viewport={"width": CHART_CSS_W, "height": CHART_CSS_H}, device_scale_factor=2.0)
                page.goto(Path(tmp_html_path).resolve().as_uri(), wait_until="load", timeout=25000)
                page.wait_for_function("window.__CHART_DONE === true", timeout=10000)
                page.wait_for_timeout(180)
                return page.screenshot(type="png")
            finally:
                browser.close()
    except Exception as e:
        print(f"[정적 차트 폴백 예외] {symbol}: {e}")
        return None
    finally:
        if tmp_html_path and os.path.exists(tmp_html_path):
            try:
                os.remove(tmp_html_path)
            except Exception:
                pass


def generate_signal_chart_bytes(res):
    symbol, price = res.get("symbol", ""), to_float(res.get("price"))
    if not symbol or price <= 0:
        return None
    is_long = bool(res.get("is_long_term") or res.get("track_type") == "TRACK_D")
    df, actual_tf = _load_signal_chart_df(symbol, is_long)
    if df.empty or len(df) < 20:
        return None
    return _render_tradingview_lightweight_chart(df, res, chart_tf=actual_tf)


# =============================================================================
# 7. 텔레그램 발송기 (텍스트 · 무손실 PNG · 풀HD MP4)
# =============================================================================
def send_telegram_single(text, reply_markup=None):
    token = (TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    if not text or not token or not chat_id:
        return False
    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendMessage")
    payload = {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
    if reply_markup:
        payload["reply_markup"] = reply_markup
    for attempt in range(3):
        try:
            resp = requests.post(url, json=payload, timeout=12)
            if resp.status_code == 200:
                return True
            if resp.status_code == 429:
                time.sleep(_safe_retry_after(resp, 3) + 0.5)
                continue
            print(f"[sendMessage 오류 {attempt + 1}/3] HTTP {resp.status_code}: {resp.text[:160]}")
        except Exception as e:
            print(f"[sendMessage 예외 {attempt + 1}/3] {e}")
        time.sleep(1.0)
    return False


def send_telegram_photo_with_caption(photo_bytes, caption_text="", reply_markup=None):
    """초고화질 무손실 PNG 원본 전송 (sendDocument)"""
    token = (TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    if not photo_bytes or not token or not chat_id:
        return False
    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendDocument")
    for attempt in range(3):
        try:
            files = {"document": ("bcs_chart_hd.png", photo_bytes, "image/png")}
            data = {"chat_id": chat_id}
            if caption_text:
                data["caption"] = caption_text
            if reply_markup:
                data["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False) if isinstance(reply_markup, dict) else str(reply_markup)
            resp = requests.post(url, data=data, files=files, timeout=25)
            if resp.status_code == 200:
                time.sleep(0.7)
                return True
            if resp.status_code == 429:
                time.sleep(_safe_retry_after(resp, 3) + 0.5)
                continue
            print(f"[sendDocument(HD차트) 오류 {attempt + 1}/3] HTTP {resp.status_code}: {resp.text[:160]}")
        except Exception as e:
            print(f"[sendDocument(HD차트) 예외 {attempt + 1}/3] {e}")
        time.sleep(1.2)
    return False


def send_telegram_video_with_caption(
    video_bytes,
    caption_text="",
    reply_markup=None,
    filename="profit_replay.mp4",
    width=VIDEO_W,
    height=VIDEO_H,
    duration=30,
):
    """세로형(1080x1440) 풀HD MP4 영상을 텔레그램 sendVideo로 전송"""
    global LAST_VIDEO_ERROR
    token = (TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    if not video_bytes or not token or not chat_id:
        LAST_VIDEO_ERROR = "영상 데이터 또는 텔레그램 토큰/챗ID 누락"
        return False
    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendVideo")
    last_resp_err = ""
    for attempt in range(3):
        try:
            files = {"video": (filename, video_bytes, "video/mp4")}
            data = {
                "chat_id": chat_id,
                "width": str(int(to_float(width, VIDEO_W))),
                "height": str(int(to_float(height, VIDEO_H))),
                "duration": str(max(1, int(round(to_float(duration, 30))))),
                "supports_streaming": "true",
            }
            if caption_text:
                data["caption"] = caption_text
            if reply_markup:
                data["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False) if isinstance(reply_markup, dict) else str(reply_markup)
            resp = requests.post(url, data=data, files=files, timeout=90)
            if resp.status_code == 200:
                time.sleep(0.8)
                return True
            if resp.status_code == 429:
                time.sleep(_safe_retry_after(resp, 3) + 0.5)
                continue
            last_resp_err = f"Telegram HTTP {resp.status_code}: {resp.text[:160]}"
            print(f"[sendVideo 오류 {attempt + 1}/3] {last_resp_err}")
        except Exception as e:
            last_resp_err = f"Telegram 전송 예외: {str(e)[:150]}"
            print(f"[sendVideo 예외 {attempt + 1}/3] {last_resp_err}")
        time.sleep(1.5)
    LAST_VIDEO_ERROR = last_resp_err or "Telegram sendVideo 3회 실패"
    print(f"[sendVideo 실패] {LAST_VIDEO_ERROR}")
    return False
# === END OF FILE ===
