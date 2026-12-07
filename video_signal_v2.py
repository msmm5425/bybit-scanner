import os
import re
import sys
import html
import time
import json
import shutil
import argparse
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from config import FIXED_SL_PCT, LONGTERM_SL_PCT, KST, to_float
from video_assets_3d import (
    BRAND_NAME,
    BRAND_FULL,
    WATERMARK_HANDLE,
    AI_INTRO_CSS,
    build_coin_real_agent_nodes,
    build_ai_intro_html,
    get_ai_intro_js,
    get_bull_3d_js,
    probe_audio_duration_sec,
)
from video_signal import (
    _get_lw_charts_script_tags,
    _ensure_playwright,
    _load_signal_chart_df,
    fetch_exact_bybit_klines,
)
from post_templates import fmt_price, _safe_tp_triplet, VIDEO_FOOTER_NFA_KR, VIDEO_FOOTER_NFA_EN
from coin_meta_fetcher import fetch_coin_meta, download_coin_icon_b64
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

V2_IN_FPS = 8
V2_OUT_FPS = 30
V2_TOTAL_SEC = 102.0  # 최소 100.0s+ 엄격 보장 (1.1배속 발화 길이에 따라 동적 확장)
V2_BULL_SNORT_AT_SEC = 1.05
V2_VOICE_TEMPO = 1.10  # 요청사항 #4: 생동감 있는 균일 1.1배속
V2_AI_PRE_DETECT_SEC = 3.00  # 요청사항 #6: AI 블러 퇴장 완료 = 감지 3초 전
V2_AI_WINDOW_SEC = 2.60  # 2.0s 풀표시 + 0.6s 블러 페이드아웃
V2_ARROW_DRAW_SEC = 1.25
V2_SNAPSHOT_AT_SEC = 84.0
V2_CHART_CANDLE_LIMIT = 260  # 15분봉 약 2.7일(65시간) 매크로 큰 프레임 표기
SNAPSHOTS_DIR = "snapshots"
RECIPES_DIR = "audio_recipes"

# 16:9 1920x1080 분할 규격 (우측 폭 480px로 슬림화 + 큰 글씨/황소, 좌측 1440px + 영화 자막)
V2_LEFT_W = 1440
V2_RIGHT_W = 480
V2_TOP_H = 64
V2_CHAP_H = 32
V2_STAGE_H = 942
V2_FOOT_H = 42


def _fmt_usd_compact(v):
    val = to_float(v, 0.0)
    if val >= 1e9:
        return f"${val / 1e9:.2f}B"
    if val >= 1e6:
        return f"${val / 1e6:.1f}M"
    if val >= 1e3:
        return f"${val / 1e3:.0f}K"
    return "N/A"


def build_display_tp5_levels(res, df_1h=None, df_1d=None):
    """
    내부 실전 TP1~TP3은 그대로 유지하고, 영상 표시 전용 TP4(일봉 매물대/Fib2.618)·TP5(주봉 확장/Fib3.618) 및
    각 저항선별 구체적 가격·도달거리·차트 구조 근거를 산출 (스캐너 진입 비밀 조건은 미노출).
    """
    price = max(to_float(res.get("price"), 1.0), 1e-8)
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
    sl_pct = max(2.0, to_float(res.get("sl_pct"), LONGTERM_SL_PCT if is_long else FIXED_SL_PCT))
    tps3, pcts3, _ = _safe_tp_triplet(res.get("tps"), res.get("tp_pcts"), price)
    tp1_p, tp2_p, tp3_p = float(tps3[0]), float(tps3[1]), float(tps3[2])
    p1, p2, p3 = round(float(pcts3[0]), 1), round(float(pcts3[1]), 1), round(float(pcts3[2]), 1)

    wave_span = max(tp3_p - price, price * (0.45 if is_long else 0.18))
    swing_1d_hi = price * (2.35 if is_long else 1.48)
    if df_1d is not None and not getattr(df_1d, "empty", True) and "high" in df_1d.columns:
        cand_d = to_float(df_1d["high"].astype(float).max(), 0.0)
        if cand_d > tp3_p * 1.10:
            swing_1d_hi = cand_d
    elif df_1h is not None and not getattr(df_1h, "empty", True) and "high" in df_1h.columns:
        cand_h = to_float(df_1h["high"].astype(float).max(), 0.0) * (1.55 if is_long else 1.25)
        if cand_h > tp3_p * 1.10:
            swing_1d_hi = cand_h

    tp4_min_pct = 120.0 if is_long else 38.0
    tp4_max_pct = 180.0 if is_long else 65.0
    tp4_raw_pct = max(
        ((swing_1d_hi - price) / price) * 100.0,
        (((price + wave_span * (2.2 if is_long else 1.6)) - price) / price) * 100.0,
    )
    p4 = round(max(p3 + (25.0 if is_long else 12.0), float(np.clip(tp4_raw_pct, tp4_min_pct, tp4_max_pct))), 1)
    tp4_p = round(price * (1.0 + p4 / 100.0), 6)

    tp5_min_pct = 220.0 if is_long else 75.0
    tp5_max_pct = 400.0 if is_long else 140.0
    tp5_raw_pct = max(
        p4 * (1.85 if is_long else 1.95),
        (((price + wave_span * (3.6 if is_long else 2.6)) - price) / price) * 100.0,
    )
    p5 = round(max(p4 + (50.0 if is_long else 22.0), float(np.clip(tp5_raw_pct, tp5_min_pct, tp5_max_pct))), 1)
    tp5_p = round(price * (1.0 + p5 / 100.0), 6)

    rr1 = max(0.5, round(p1 / sl_pct, 1))
    rr2 = max(1.0, round(p2 / sl_pct, 1))
    rr3 = max(1.5, round(p3 / sl_pct, 1))
    rr4 = max(2.5, round(p4 / sl_pct, 1))
    rr5 = max(4.0, round(p5 / sl_pct, 1))

    def _px(v):
        return fmt_price(v)

    tier_copy = [
        (
            1, tp1_p, p1,
            f"15m/1H swing ceiling ({_px(tp1_p)}, {rr1:.1f}R liquidity shelf)",
            f"15m·1H 직전 스윙 상단({_px(tp1_p)}) · {rr1:.1f}R 첫 매물대 돌파",
            f"TP1 reached at plus {p1:.1f} percent, {_px(tp1_p)}. That hits our {rr1:.1f}R intraday liquidity shelf above the recent 15-minute and 1-hour swing ceiling.",
            f"1차 저항 TP1 도달, 감지 후 플러스 {p1:.1f}퍼센트, {_px(tp1_p)}입니다. 손절 대비 {rr1:.1f}배 거리의 15분·1시간 직전 스윙 상단 첫 매물대 돌파 구간입니다.",
            f"第1目標TP1に到達、検出からプラス{p1:.1f}パーセント、{_px(tp1_p)}。リスク比{rr1:.1f}倍の直近15分・1時間足スイング供給帯です。",
            f"TP1 erreicht bei plus {p1:.1f} Prozent und {_px(tp1_p)}: das erste {rr1:.1f}R Liquiditätsziel am 15m- und 1H-Swinghoch.",
            f"抵達第一阻力 TP1，偵測後上漲正 {p1:.1f}%、目標價 {_px(tp1_p)}，對應 {rr1:.1f} 倍風報比的 15 分鐘與 1 小時前高籌碼壓力區。",
        ),
        (
            2, tp2_p, p2,
            f"1H high-volume node & pivot ({_px(tp2_p)}, {rr2:.1f}R acceleration gate)",
            f"1H 거래량 밀집 구조벽({_px(tp2_p)}) · {rr2:.1f}R 추세 가속 분기점",
            f"TP2 arrived at plus {p2:.1f} percent, {_px(tp2_p)}. This {rr2:.1f}R level clears the core 1-hour high-volume node and trapped supply shelf.",
            f"2차 저항 TP2 도달, 감지 후 플러스 {p2:.1f}퍼센트, {_px(tp2_p)}입니다. {rr2:.1f}배 거리의 1시간봉 핵심 거래량 밀집 매물대이자 추세 가속 분기점입니다.",
            f"第2目標TP2に到達、プラス{p2:.1f}パーセント、{_px(tp2_p)}。{rr2:.1f}倍距離の1時間足出来高集中ノード突破ラインです。",
            f"TP2 erreicht bei plus {p2:.1f} Prozent und {_px(tp2_p)}: der zentrale {rr2:.1f}R Volumenknoten im Stundenchart.",
            f"抵達第二阻力 TP2，偵測後距離正 {p2:.1f}%、價位 {_px(tp2_p)}，這是 {rr2:.1f} 倍風報比的 1 小時圖高成交密集壓力帶。",
        ),
        (
            3, tp3_p, p3,
            f"4H Fibonacci 1.618 impulse target ({_px(tp3_p)}, {rr3:.1f}R wave peak)",
            f"4H 추세 확장 Fib 1.618 목표({_px(tp3_p)}) · {rr3:.1f}R 3파동 완성선",
            f"TP3 hit at plus {p3:.1f} percent, {_px(tp3_p)}. This {rr3:.1f}R target marks the 4-hour Fibonacci 1.618 three-wave impulse completion.",
            f"3차 저항 TP3 도달, 감지 후 플러스 {p3:.1f}퍼센트, {_px(tp3_p)}입니다. {rr3:.1f}배 거리의 4시간봉 추세 확장 피보나치 1.618 임펄스 완성 구간입니다.",
            f"第3目標TP3に到達、プラス{p3:.1f}パーセント、{_px(tp3_p)}。{rr3:.1f}倍距離の4時間足フィボナッチ1.618拡張目標です。",
            f"TP3 erreicht bei plus {p3:.1f} Prozent und {_px(tp3_p)}: das {rr3:.1f}R Ziel der 4H-Fibonacci-1.618-Erweiterung.",
            f"抵達第三阻力 TP3，偵測後距離正 {p3:.1f}%、目標 {_px(tp3_p)}，對應 4 小時趨勢延伸的黃金比例 1.618 目標位。",
        ),
        (
            4, tp4_p, p4,
            f"Daily swing ceiling & Fib 2.618 ({_px(tp4_p)}, {rr4:.1f}R macro pivot)",
            f"일봉(1D) 중기 매물대 · Fib 2.618 ({_px(tp4_p)}) · {rr4:.1f}R 전환 구간",
            f"TP4 arrived at plus {p4:.1f} percent, {_px(tp4_p)}. Expanding scale reveals this {rr4:.1f}R daily chart supply ceiling and Fibonacci 2.618 pivot.",
            f"차트 확장 4차 저항 TP4 도달, 감지 후 플러스 {p4:.1f}퍼센트, {_px(tp4_p)}입니다. {rr4:.1f}배 거리의 일봉 중기 매물대 상단과 피보나치 2.618 전환선입니다.",
            f"スケール拡大でTP4到達、プラス{p4:.1f}パーセント、{_px(tp4_p)}。{rr4:.1f}倍距離の日足中期サプライ帯およびフィボナッチ2.618節目です。",
            f"Zoom-Out auf TP4 bei plus {p4:.1f} Prozent und {_px(tp4_p)}: die mittelfristige Tages-Zone am {rr4:.1f}R Fibonacci-2.618-Pivot.",
            f"放大格局抵達 TP4，偵測後距離正 {p4:.1f}%、目標 {_px(tp4_p)}，這是日線級別中期供給壓力區與費波納奇 2.618 關鍵轉折位。",
        ),
        (
            5, tp5_p, p5,
            f"Weekly breakout band & Fib 3.618 ({_px(tp5_p)}, {rr5:.1f}R max extension)",
            f"주봉(1W) 대시세 유동성 밴드 · Fib 3.618 ({_px(tp5_p)}) · {rr5:.1f}R 최대 거리",
            f"Maximum reference TP5 reached at plus {p5:.1f} percent, {_px(tp5_p)}. That completes the {rr5:.1f}R weekly Fibonacci 3.618 macro breakout path.",
            f"최종 5차 확장 TP5 도달, 감지 후 최대 거리 플러스 {p5:.1f}퍼센트, {_px(tp5_p)}입니다. {rr5:.1f}배 거리의 주봉 대시세 유동성 확장 구간입니다.",
            f"最終第5目標TP5到達、最大距離プラス{p5:.1f}パーセント、{_px(tp5_p)}。{rr5:.1f}倍距離の週足フィボナッチ3.618大相場拡張帯です。",
            f"Maximalziel TP5 bei plus {p5:.1f} Prozent und {_px(tp5_p)} erreicht: die volle wöchentliche {rr5:.1f}R Ausbruchszone.",
            f"抵達終極延伸目標 TP5，偵測後最大距離正 {p5:.1f}%、目標 {_px(tp5_p)}，涵蓋週線級別 {rr5:.1f} 倍完整擴展阻力帶。",
        ),
    ]

    levels = []
    for idx, px, pct, exp_en, exp_ko, tts_en, tts_ko, tts_ja, tts_de, tts_zh in tier_copy:
        levels.append({
            "tier": idx,
            "code": f"TP{idx}",
            "price": round(px, 6),
            "price_str": _px(px),
            "pct": pct,
            "explanation_en": exp_en,
            "explanation_ko": exp_ko,
            "tts_en": tts_en,
            "tts_ko": tts_ko,
            "tts_ja": tts_ja,
            "tts_de": tts_de,
            "tts_zh_tw": tts_zh,
        })
    return levels


def _default_duration_estimate(text, lang="en"):
    s = str(text or "").strip()
    if lang == "en":
        words = max(4, len(s.split()))
        return round(max(4.2, (words / 2.45 + 0.7) / V2_VOICE_TEMPO), 2)
    return round(max(4.2, (len(s) / 5.2 + 0.8) / V2_VOICE_TEMPO), 2)


def _build_v2_signal_narration_spec(res, coin_meta, display_tps, total_sec=V2_TOTAL_SEC, measured_durs=None):
    """
    스포일러 제로 + 무중첩 + 1.1배속 타임라인 플래너:
    1) hook / profile: 15분봉 실시간 캔들 전개 (감지선·SL·TP 가로선·우측 TP 수치 모두 미표기!)
    2) aiStart ~ aiEnd: v1 동일 10종 수치 AI 화면 + 황소 콧김 + 마지막 블러 페이드아웃 (감지 정확히 3초 전 종료!)
    3) aiEnd ~ detectAt (3.0s): 나머지 캔들 전개 후 detectAt 시점에 감지구간·SL 라인 점등 + zone 음성
    4) tp1 ~ tp5: 화살표가 목표선 도달(arrivedAt)한 즉시 해당 가로선 + 우측 TP 가격/%/이유 해금 + 1.1배속 음성
    """
    base = str(res.get("base_coin") or res.get("base") or str(res.get("symbol", "")).replace("USDT", "")).upper()
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
    sector = str(coin_meta.get("sector") or "Perpetual Altcoin")
    mc_str = _fmt_usd_compact(coin_meta.get("market_cap"))
    vol_str = _fmt_usd_compact(coin_meta.get("volume_24h"))
    entry_p = to_float(res.get("price"))
    sl_p = to_float(res.get("stop_price"))
    tp1, tp2, tp3, tp4, tp5 = display_tps[0], display_tps[1], display_tps[2], display_tps[3], display_tps[4]
    hz_en = "Macro Horizon" if is_long else "Swing Horizon"
    hz_ko = "장기 추적" if is_long else "단기 스윙"

    # 참고: 초기 hook/profile 음성에서도 TP5 수치나 감지가격 스포일러 없이 실시간 스캔을 도입!
    raw_items = [
        {
            "key": "hook",
            "sub_en": f"B.C.S AI Scanner · ${base} ({hz_en}) · Scanning 15m Candles in Real Time",
            "sub_ko_jp": f"${base} ({hz_ko}) · 15분봉 실시간 파동 스캔 중...",
            "tts_en": f"Bullish Coin Scanner alert! Watching {base} on the 15-minute chart as momentum builds across key intraday structure.",
            "tts_ko": f"비씨에스 스캐너 알림! {base} 종목의 15분봉 실시간 차트 흐름이 포착 구간을 향해 모이고 있습니다.",
            "tts_ja": f"ビーシーエス・スキャナー速報！{base}の15分足リアルタイムチャートでエネルギーが収束しています。",
            "tts_de": f"Bullish Coin Scanner Live-Scan für {base} im 15-Minuten-Chart!",
            "tts_zh_tw": f"B.C.S 掃描器快訊！即時追蹤 {base} 15分鐘線關鍵動能走勢！",
        },
        {
            "key": "profile",
            "sub_en": f"Sector: {sector} · MC: {mc_str} · 24H Vol: {vol_str}",
            "sub_ko_jp": f"섹터: {sector} · 시총 {mc_str} · 24H 거래대금 {vol_str}",
            "tts_en": f"{base} trades in the {sector} sector with {mc_str} market cap and {vol_str} 24-hour volume. Now running neural telemetry scan.",
            "tts_ko": f"{base}는 {sector} 섹터 코인으로 시가총액 {mc_str}, 24시간 거래대금 {vol_str} 규모입니다. 10대 실시간 지표를 스캔합니다.",
            "tts_ja": f"{base}は{sector}セクター、時価総額{mc_str}、24時間出来高{vol_str}。ニューラルテレメトリーを実行します。",
            "tts_de": f"{base} aus dem Sektor {sector} mit {mc_str} Marktkapitalisierung und {vol_str} Volumen.",
            "tts_zh_tw": f"{base} 屬於 {sector} 賽道，市值 {mc_str}，24小時成交額 {vol_str}，正在掃描核心數據。",
        },
        {
            "key": "zone",
            "sub_en": f"Detected {fmt_price(entry_p)} · Strategy Invalidation {fmt_price(sl_p)}",
            "sub_ko_jp": f"감지 완료 {fmt_price(entry_p)} · 전략 무효화(SL) {fmt_price(sl_p)}",
            "tts_en": f"Detection confirmed at {fmt_price(entry_p)}! Strategy Invalidation floor is locked at {fmt_price(sl_p)}. Now mapping resistance levels step by step.",
            "tts_ko": f"감지가격 {fmt_price(entry_p)} 포착 완료! 하단 전략 무효화 기준선 {fmt_price(sl_p)} 고정 후 1차 저항선부터 순서대로 추적합니다.",
            "tts_ja": f"検出確定 {fmt_price(entry_p)}！戦略無効化ライン{fmt_price(sl_p)}を固定し、各レジスタンス帯を順に確認します。",
            "tts_de": f"Erkennung bestätigt bei {fmt_price(entry_p)}, Invalidierung bei {fmt_price(sl_p)}.",
            "tts_zh_tw": f"確認偵測價位 {fmt_price(entry_p)}！下方策略失效止損線鎖定於 {fmt_price(sl_p)}，依序追蹤上方阻力目標。",
        },
        {
            "key": "tp1",
            "tier": 1,
            "sub_en": f"TP1 Arrived · +{tp1['pct']:.1f}% Distance ({tp1['price_str']}) · {tp1['explanation_en']}",
            "sub_ko_jp": f"1차 저항 TP1 도달 +{tp1['pct']:.1f}% ({tp1['price_str']}) · {tp1['explanation_ko']}",
            "tts_en": tp1["tts_en"], "tts_ko": tp1["tts_ko"], "tts_ja": tp1["tts_ja"], "tts_de": tp1["tts_de"], "tts_zh_tw": tp1["tts_zh_tw"],
        },
        {
            "key": "tp2",
            "tier": 2,
            "sub_en": f"TP2 Arrived · +{tp2['pct']:.1f}% Distance ({tp2['price_str']}) · {tp2['explanation_en']}",
            "sub_ko_jp": f"2차 저항 TP2 도달 +{tp2['pct']:.1f}% ({tp2['price_str']}) · {tp2['explanation_ko']}",
            "tts_en": tp2["tts_en"], "tts_ko": tp2["tts_ko"], "tts_ja": tp2["tts_ja"], "tts_de": tp2["tts_de"], "tts_zh_tw": tp2["tts_zh_tw"],
        },
        {
            "key": "tp3",
            "tier": 3,
            "sub_en": f"TP3 Arrived · +{tp3['pct']:.1f}% Distance ({tp3['price_str']}) · {tp3['explanation_en']}",
            "sub_ko_jp": f"3차 저항 TP3 도달 +{tp3['pct']:.1f}% ({tp3['price_str']}) · {tp3['explanation_ko']}",
            "tts_en": tp3["tts_en"], "tts_ko": tp3["tts_ko"], "tts_ja": tp3["tts_ja"], "tts_de": tp3["tts_de"], "tts_zh_tw": tp3["tts_zh_tw"],
        },
        {
            "key": "tp4",
            "tier": 4,
            "sub_en": f"TP4 Arrived · +{tp4['pct']:.1f}% Distance ({tp4['price_str']}) · {tp4['explanation_en']}",
            "sub_ko_jp": f"4차 저항 TP4 도달 +{tp4['pct']:.1f}% ({tp4['price_str']}) · {tp4['explanation_ko']}",
            "tts_en": tp4["tts_en"], "tts_ko": tp4["tts_ko"], "tts_ja": tp4["tts_ja"], "tts_de": tp4["tts_de"], "tts_zh_tw": tp4["tts_zh_tw"],
        },
        {
            "key": "tp5",
            "tier": 5,
            "sub_en": f"TP5 Arrived · +{tp5['pct']:.1f}% Max Distance ({tp5['price_str']}) · {tp5['explanation_en']}",
            "sub_ko_jp": f"5차 확장 TP5 도달 +{tp5['pct']:.1f}% ({tp5['price_str']}) · {tp5['explanation_ko']}",
            "tts_en": tp5["tts_en"], "tts_ko": tp5["tts_ko"], "tts_ja": tp5["tts_ja"], "tts_de": tp5["tts_de"], "tts_zh_tw": tp5["tts_zh_tw"],
        },
        {
            "key": "summary",
            "sub_en": f"Full TP1-TP5 Distance Map Unlocked · {fmt_price(entry_p)} -> {tp5['price_str']} (+{tp5['pct']:.1f}%)",
            "sub_ko_jp": f"감지 후 TP1~TP5 도달 거리 전체 완성 · {fmt_price(entry_p)} -> {tp5['price_str']} (+{tp5['pct']:.1f}%)",
            "tts_en": f"All five reference resistance tiers from detection to plus {tp5['pct']:.1f} percent for {base} are now mapped cleanly.",
            "tts_ko": f"{base} 종목의 감지 후 플러스 {tp5['pct']:.1f}퍼센트까지 다섯 단계 참고 저항선이 모두 완성되었습니다.",
            "tts_ja": f"{base}の検出後プラス{tp5['pct']:.1f}パーセントまでの全5段階マップが完成しました。",
            "tts_de": f"Alle fünf Distanzziele bis plus {tp5['pct']:.1f} Prozent für {base} sind jetzt sichtbar.",
            "tts_zh_tw": f"{base} 從偵測價到正 {tp5['pct']:.1f}% 的五階段參考阻力地圖已全部解鎖。",
        },
        {
            "key": "teaser",
            "sub_en": "The scanner conditions that detected this coin will be revealed in our upcoming result video! 🔒 Subscribe & Turn on Notifications 🔔",
            "sub_ko_jp": "이 종목이 스캐너에 감지된 조건은 추후 영상으로 업로드 예정입니다! 🔒 팔로우 + 알림설정 해주세요 🔔",
            "tts_en": f"The exact scanner conditions that spotted {base} will be revealed in our upcoming result video! Subscribe and turn on notifications!",
            "tts_ko": f"이 종목이 스캐너에 감지된 정확한 조건은 추후 결과 영상에서 최초 공개 예정입니다! 팔로우와 알림 설정 잊지 마세요!",
            "tts_ja": f"この銘柄が検出された正確な条件は、今後の結果動画で初公開予定です！フォローと通知オンをお忘れなく！",
            "tts_de": f"Die genauen Scanner-Bedingungen werden in unserem kommenden Ergebnisvideo enthüllt! Abonnieren und Glocke aktivieren!",
            "tts_zh_tw": f"這個幣種被掃描器偵測到的關鍵條件，將在後續成果影片中首度公開！記得訂閱並開啟小鈴鐺！",
        },
        {
            "key": "exit",
            "sub_en": f"{BRAND_FULL} ({WATERMARK_HANDLE}) · Simulation Only (NFA)",
            "sub_ko_jp": f"{BRAND_FULL} ({WATERMARK_HANDLE}) · 데이터 시뮬레이션 (NFA)",
            "tts_en": "Bullish Coin Scanner. See you on the next breakout.",
            "tts_ko": "비씨에스 스캐너! 다음 실시간 포착 브리핑으로 돌아오겠습니다.",
            "tts_ja": "ビーシーエス・スキャナー！次のブレイクアウト速報をお楽しみに。",
            "tts_de": "Bullish Coin Scanner. Bis zum nächsten Breakout!",
            "tts_zh_tw": "B.C.S 牛市掃描器，我們下次突破見！",
        },
    ]

    durs = measured_durs if isinstance(measured_durs, dict) else {}
    segments = []
    tp_timings = {}
    sfx_schedule = []

    cursor = 0.65  # 0s부터 15m 캔들 스캔 시작
    phase_bounds = {"candleStart": 0.0}

    for item in raw_items:
        key = item["key"]
        est_dur = to_float(durs.get(key), _default_duration_estimate(item["tts_en"], "en"))

        if key == "hook":
            t0 = round(cursor, 2)
            t1 = round(t0 + max(est_dur, 5.5), 2)
            cursor = t1
        elif key == "profile":
            t0 = round(cursor + 0.45, 2)
            t1 = round(t0 + max(est_dur, 7.5), 2)
            # 요청사항 #6: 프로필 종료 직후 AI 화면 등장 -> 2.6s(마지막 0.6s 블러) -> 정확히 3.0초 후 감지(detectAt)!
            ai_start = round(t1 + 0.35, 2)
            ai_end = round(ai_start + V2_AI_WINDOW_SEC, 2)
            detect_at = round(ai_end + V2_AI_PRE_DETECT_SEC, 2)
            phase_bounds["aiStart"] = ai_start
            phase_bounds["aiEnd"] = ai_end
            phase_bounds["detectAt"] = detect_at
            sfx_schedule.append({"key": "bull_snort", "at": round(ai_start + 0.08, 2), "vol": 0.72})
            sfx_schedule.append({"key": "whoosh", "at": round(ai_end - 0.35, 2), "vol": 0.38})
            cursor = detect_at
        elif key == "zone":
            # 감지구간 · SL은 detectAt 시점 이후에만 표기 & 음성 시작!
            t0 = round(phase_bounds["detectAt"] + 0.12, 2)
            t1 = round(t0 + max(est_dur, 7.8), 2)
            sfx_schedule.append({"key": "lock", "at": round(phase_bounds["detectAt"], 2), "vol": 0.48})
            cursor = t1
        elif key.startswith("tp"):
            tier = int(item["tier"])
            draw_start = round(cursor + 0.40, 2)
            arrived_at = round(draw_start + V2_ARROW_DRAW_SEC, 2)
            # 화살표가 TPk에 도달한(arrived_at) 직후 가로선 + 우측 금액/%/이유 표출 + 음성 시작!
            t0 = round(arrived_at + 0.12, 2)
            t1 = round(t0 + max(est_dur, 7.0), 2)
            tp_timings[tier] = {
                "drawStart": draw_start,
                "arrivedAt": arrived_at,
                "voiceEnd": t1,
            }
            sfx_key = "tp1" if tier == 1 else ("tp2" if tier in (2, 4) else "tp3")
            sfx_schedule.append({"key": sfx_key, "at": round(arrived_at - 0.05, 2), "vol": 0.52})
            cursor = t1
        elif key == "summary":
            t0 = round(cursor + 0.50, 2)
            t1 = round(t0 + max(est_dur, 5.2), 2)
            phase_bounds["summaryStart"] = t0
            phase_bounds["snapshotAt"] = round(t0 + 0.35, 2)
            cursor = t1
        elif key == "teaser":
            t0 = round(cursor + 0.50, 2)
            t1 = round(t0 + max(est_dur, 5.6), 2)
            phase_bounds["teaserStart"] = t0
            sfx_schedule.append({"key": "tick", "at": round(t0, 2), "vol": 0.36})
            cursor = t1
        else:  # exit
            t0 = round(cursor + 0.45, 2)
            t1 = round(t0 + max(est_dur, 4.4), 2)
            phase_bounds["exitStart"] = t0
            cursor = t1

        seg_out = dict(item)
        seg_out["t0"] = t0
        seg_out["t1"] = t1
        segments.append(seg_out)

    final_total = max(float(total_sec or V2_TOTAL_SEC), round(cursor + 1.3, 1), 102.0)

    chapters = [
        {"t": 0.0, "label_en": f"15m Live Candle Scan · ${base}"},
        {"t": round(phase_bounds["aiStart"], 1), "label_en": "AI Neural Engine & 10-Node Telemetry"},
        {"t": round(phase_bounds["detectAt"], 1), "label_en": "Detection Zone & Strategy Invalidation"},
        {"t": round(tp_timings[1]["drawStart"], 1), "label_en": "TP1-TP5 Arrival & Reason Breakdown"},
        {"t": round(phase_bounds["summaryStart"], 1), "label_en": "Full Map & Secret Reveal Teaser"},
    ]

    return {
        "total_sec": float(final_total),
        "bull_snort_at": float(round(phase_bounds["aiStart"] + 0.08, 2)),
        "snapshot_at": float(phase_bounds.get("snapshotAt", V2_SNAPSHOT_AT_SEC)),
        "phase_bounds": phase_bounds,
        "tp_timings": tp_timings,
        "chapters": chapters,
        "sfx_schedule": sfx_schedule,
        "segments": segments,
    }


def _contains_non_english_cjk(text):
    return bool(re.search(r"[\u3040-\u30ff\u3130-\u318f\u4e00-\u9fff\uac00-\ud7af]", str(text or "")))


def _render_v2_html(cfg_obj, display_tps, coin_meta, icon_b64, lang="en"):
    canon = canonical_lang(lang)
    is_en = (canon == "en")
    base = html.escape(cfg_obj["base_coin"])
    sym_lbl = html.escape(f"${cfg_obj['base_coin']}USDT.P")
    hz_lbl = ("SWING" if not cfg_obj["is_long"] else "MACRO") if is_en else ("단기" if not cfg_obj["is_long"] else "장기")
    tf_lbl = html.escape(f"{cfg_obj['tf_name']} CANDLES · {hz_lbl}" if is_en else f"{cfg_obj['tf_name']} 시간봉 · {hz_lbl}")
    sector = html.escape(str(coin_meta.get("sector") or "Perpetual Altcoin"))
    mc_str = html.escape(_fmt_usd_compact(coin_meta.get("market_cap")))
    vol_str = html.escape(_fmt_usd_compact(coin_meta.get("volume_24h")))
    summary_raw = str(coin_meta.get("summary_en") if is_en else coin_meta.get("summary_ko") or coin_meta.get("summary_en") or "")
    summary_txt = html.escape(summary_raw)
    footer_txt = html.escape(VIDEO_FOOTER_NFA_EN if is_en else VIDEO_FOOTER_NFA_KR)
    tp5 = display_tps[4]

    if icon_b64:
        src_uri = str(icon_b64) if str(icon_b64).startswith("data:") else f"data:image/png;base64,{icon_b64}"
        icon_html = f'<img src="{html.escape(src_uri)}" class="coin-icon-img" alt="{base}" />'
    else:
        icon_html = f'<div class="coin-icon-fallback">{base[:4]}</div>'

    tier_rows = []
    for lv in display_tps:
        t_idx = lv["tier"]
        col_cls = f"tp-col-{t_idx}"
        exp = lv["explanation_en"] if is_en else lv["explanation_ko"]
        wait_lbl = f"🔒 Unlocks on TP{t_idx} arrow arrival" if is_en else f"🔒 TP{t_idx} 화살표 도달 시 공개"
        tier_rows.append(
            f'<div class="tp-row waiting" id="tp-row-{t_idx}">'
            f'<div class="tp-row-top"><span class="tp-badge {col_cls}">TP{t_idx}</span>'
            f'<span class="tp-px" id="tp-px-{t_idx}" data-px="{html.escape(lv["price_str"])}">🔒 ••••</span>'
            f'<span class="tp-pct {col_cls}" id="tp-pct-{t_idx}" data-pct="+{lv["pct"]:.1f}%">🔒 WAIT</span></div>'
            f'<div class="tp-exp" id="tp-exp-{t_idx}" data-reason="{html.escape(exp)}" data-wait="{html.escape(wait_lbl)}">{html.escape(wait_lbl)}</div></div>'
        )
    tier_html = "".join(tier_rows)
    wave_bars = "".join(f'<span class="wbar" style="height:{6 + (i % 5) * 2}px"></span>' for i in range(14))

    intro_raw = build_ai_intro_html(
        f"${cfg_obj['base_coin']}USDT.P",
        f"{cfg_obj['tf_name']} SCAN LOCK · {int(to_float(cfg_obj.get('score'), 90))} PTS",
        is_profit=False,
        footer_stat=f"⚡ NEURAL TELEMETRY · {BRAND_NAME} 10 AGENTS VERIFIED",
    )
    intro_html = intro_raw.replace(
        'id="ai-intro-cv" width="960" height="820"',
        f'id="ai-intro-cv" width="{V2_LEFT_W}" height="{V2_STAGE_H}"',
    )

    zone_leg = (
        '15M SCANNING · PROGRESSIVE TARGETS'
        if is_en
        else '실시간 스캔 · 단계별 순차 공개'
    )
    kpi_init_title = "15M LIVE CANDLE SCAN" if is_en else "실시간 차트 스캔 중"

    if is_en:
        probe_blob = f"{sym_lbl} {tf_lbl} {sector} {mc_str} {vol_str} {summary_txt} {footer_txt} {kpi_init_title} " + " ".join(
            lv["explanation_en"] for lv in display_tps
        )
        if _contains_non_english_cjk(probe_blob):
            raise ValueError("Non-English CJK detected in lang=en v2 template")

    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"/>
{ _get_lw_charts_script_tags() }
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{width:{VIDEO_W_16X9}px;height:{VIDEO_H_16X9}px;overflow:hidden;background:#050814;color:#e2e8f0;font-family:'Inter','Noto Sans CJK KR','Noto Sans CJK JP','Noto Sans KR',sans-serif;display:flex}}
.left-col{{width:{V2_LEFT_W}px;height:{VIDEO_H_16X9}px;display:flex;flex-direction:column;border-right:1.5px solid rgba(56,189,248,0.22);position:relative}}
.right-col{{width:{V2_RIGHT_W}px;height:{VIDEO_H_16X9}px;display:flex;flex-direction:column;padding:10px 14px;gap:7px;background:linear-gradient(180deg,#081124 0%,#050915 100%);overflow:hidden}}
.topbar{{height:{V2_TOP_H}px;padding:0 18px;display:flex;align-items:center;justify-content:space-between;background:#09142b;border-bottom:1px solid rgba(56,189,248,0.2);white-space:nowrap}}
.sym-main{{font-size:28px;font-weight:900;color:#fff;letter-spacing:0.4px;white-space:nowrap}}
.tf-pill{{font-size:15px;font-weight:800;color:#38bdf8;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.38);padding:4px 13px;border-radius:999px;white-space:nowrap}}
.tv-ohlc{{display:flex;gap:10px;font-size:15.5px;font-weight:800;color:#94a3b8;white-space:nowrap}}
.tv-val-up{{color:#26a69a}}.tv-val-dn{{color:#ef5350}}
.chap-bar{{height:{V2_CHAP_H}px;background:#060c1d;display:flex;align-items:center;padding:0 18px;gap:12px;border-bottom:1px solid rgba(148,163,184,0.14);white-space:nowrap}}
.chap-track{{flex:1;height:7px;background:rgba(148,163,184,0.2);border-radius:999px;overflow:hidden}}
.chap-fill{{height:100%;width:0%;background:linear-gradient(90deg,#00e5ff,#00ff9d);border-radius:999px}}
.chap-lbl{{font-size:15px;font-weight:800;color:#67e8f9;min-width:340px;white-space:nowrap}}
.chart-stage{{position:relative;width:{V2_LEFT_W}px;height:{V2_STAGE_H}px;background:#050814;overflow:hidden}}
#chart-el{{position:absolute;inset:4px 4px 4px 4px}}
.ma-legend{{position:absolute;top:12px;left:16px;z-index:8;display:flex;gap:16px;background:rgba(6,12,28,0.90);border:1px solid #24304a;border-radius:8px;padding:6px 15px;font-size:15.5px;font-weight:800}}
#zone-overlay{{position:absolute;inset:4px;pointer-events:none;z-index:6}}
.tv-zone-green{{position:absolute;background:rgba(16,185,129,0.10);border-top:1px dashed rgba(16,185,129,0.45)}}
.tv-zone-red{{position:absolute;background:rgba(239,68,68,0.13);border-bottom:1.5px dashed rgba(248,113,113,0.65)}}
#arrow-svg{{position:absolute;inset:4px;width:{V2_LEFT_W - 8}px;height:{V2_STAGE_H - 8}px;pointer-events:none;z-index:10;opacity:0}}
.tp-tag,.tv-tag{{position:absolute;padding:6px 13px;border-radius:8px;font-size:16px;font-weight:900;color:#04101f;box-shadow:0 4px 14px rgba(0,0,0,0.45);opacity:0;white-space:nowrap;z-index:11}}
.tv-measure-box{{position:absolute;background:rgba(16,185,129,0.94);color:#fff;font-size:17px;font-weight:900;padding:7px 15px;border-radius:9px;border:1.5px solid #34d399;opacity:0;z-index:12;white-space:nowrap}}

/* 요청사항 #7: 영화처럼 전체 영상(차트) 하단 거래량 위에 가로로 떠있는 시네마 자막 (전체 확대 폰트 반영)! */
.cinema-sub-wrap{{position:absolute;left:24px;right:108px;bottom:128px;z-index:45;pointer-events:none;display:flex;justify-content:center}}
.cinema-sub-box{{background:rgba(4,8,20,0.88);backdrop-filter:blur(7px);border:1.5px solid rgba(56,189,248,0.56);border-radius:15px;padding:12px 30px;font-size:28px;font-weight:900;color:#ffffff;text-align:center;line-height:1.34;letter-spacing:0.2px;text-shadow:0 2px 8px rgba(0,0,0,0.95);max-width:1240px;box-shadow:0 8px 26px rgba(0,0,0,0.65)}}

.footbar{{height:{V2_FOOT_H}px;padding:0 18px;display:flex;align-items:center;justify-content:space-between;background:#060c1d;border-top:1px solid rgba(148,163,184,0.14);font-size:14.5px;font-weight:700;color:#94a3b8;white-space:nowrap}}

/* 우측 슬림 정보 패널 (480px) — 전체 문구 확대 + 오버플로우 방지 레이아웃 */
.kpi-card{{background:linear-gradient(135deg,#0d1b38,#091229);border:1.5px solid rgba(0,229,255,0.48);border-radius:13px;padding:9px 14px;flex-shrink:0}}
.kpi-title{{font-size:16px;font-weight:900;color:#67e8f9;letter-spacing:0.4px;line-height:1.2}}
.kpi-val{{font-size:50px;font-weight:950;color:#00ff9d;line-height:1.05;margin-top:2px}}
.kpi-sub{{font-size:16px;font-weight:800;color:#cbd5e1;margin-top:3px;line-height:1.25}}
.profile-card{{background:rgba(15,23,42,0.90);border:1px solid rgba(148,163,184,0.26);border-radius:12px;padding:8px 12px;display:flex;gap:11px;align-items:center;flex-shrink:0}}
.coin-icon-img,.coin-icon-fallback{{width:44px;height:44px;border-radius:50%;object-fit:cover;flex-shrink:0;border:2px solid #00e5ff}}
.coin-icon-fallback{{display:flex;align-items:center;justify-content:center;font-weight:900;font-size:14px;color:#04101f;background:linear-gradient(135deg,#00e5ff,#00ff9d)}}
.prof-meta{{font-size:15.5px;font-weight:900;color:#93c5fd;line-height:1.22}}
.prof-sum{{font-size:15px;color:#e2e8f0;line-height:1.28;margin-top:2px;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}}

.tp-list{{display:flex;flex-direction:column;gap:5px;flex:1;justify-content:center;min-height:0}}
.tp-row{{background:rgba(15,23,42,0.78);border:1.2px solid rgba(148,163,184,0.20);border-radius:10px;padding:7px 11px;transition:all 0.15s}}
.tp-row.waiting{{opacity:0.46}}
.tp-row.arrived{{opacity:1.0;border-color:rgba(56,189,248,0.52)}}
.tp-row.active{{opacity:1.0;border-color:#00ff9d;background:rgba(16,185,129,0.18);box-shadow:0 0 16px rgba(0,255,157,0.26)}}
.tp-row-top{{display:flex;justify-content:space-between;align-items:center;font-size:20px;font-weight:950}}
.tp-badge{{padding:3px 9px;border-radius:6px;font-size:15px;color:#04101f}}
.tp-col-1{{background:#4cc9f0;color:#4cc9f0}}.tp-col-2{{background:#38bdf8;color:#38bdf8}}.tp-col-3{{background:#00e5ff;color:#00e5ff}}.tp-col-4{{background:#ffd166;color:#ffd166}}.tp-col-5{{background:#00ff9d;color:#00ff9d}}
.tp-badge.tp-col-1,.tp-badge.tp-col-2,.tp-badge.tp-col-3,.tp-badge.tp-col-4,.tp-badge.tp-col-5{{color:#04101f}}
.tp-row-top .tp-pct{{background:transparent;font-size:21.5px}}
.tp-px{{color:#f8fafc;font-size:20px}}
.tp-exp{{font-size:16px;color:#cbd5e1;margin-top:3px;line-height:1.26;word-break:keep-all}}
.tp-row.active .tp-exp{{color:#ecfdf5;font-weight:800}}

.bot-bull-panel{{display:flex;flex-direction:column;align-items:center;justify-content:center;background:rgba(9,18,38,0.94);border:1.5px solid rgba(0,229,255,0.38);border-radius:14px;padding:6px 10px 8px 10px;flex-shrink:0;margin-top:auto}}
.bot-bull-meta{{display:flex;align-items:center;justify-content:space-between;width:100%;padding:0 10px;margin-top:-2px}}
.wave-row{{display:flex;align-items:center;gap:4px;height:20px}}
.wbar{{width:4px;background:#00ff9d;border-radius:2px}}

{AI_INTRO_CSS}
#ai-intro,#ai-intro-cv{{width:{V2_LEFT_W}px;height:{V2_STAGE_H}px}}
.ai-sys-kicker{{font-size:15px;letter-spacing:2.4px}}
.ai-target-sym{{font-size:38px}}
.ai-target-badge{{font-size:17px;padding:6px 16px}}
.ai-hub-pill{{font-size:16px;padding:6px 16px}}
.ai-bot-status{{font-size:16px}}
</style></head><body>
<div class="left-col">
  <div class="topbar">
    <div style="display:flex;align-items:center;gap:12px">
      <span class="sym-main">{sym_lbl}</span>
      <span class="tf-pill">{tf_lbl}</span>
      <div class="tv-ohlc"><span>O <span id="oh-o">-</span></span><span>H <span id="oh-h">-</span></span><span>L <span id="oh-l">-</span></span><span>C <span id="oh-c">-</span></span></div>
    </div>
    <div style="display:flex;align-items:center;gap:14px">
      <span id="bar-time-lbl" style="font-size:15px;font-weight:800;color:#93c5fd;white-space:nowrap">-</span>
      <div id="hdr-leg-txt" style="font-size:14.5px;font-weight:800;color:#94a3b8;white-space:nowrap">{zone_leg}</div>
    </div>
  </div>
  <div class="chap-bar">
    <span class="chap-lbl" id="chap-lbl">CHAPTER 1 · 15M LIVE SCAN</span>
    <div class="chap-track"><div class="chap-fill" id="chap-fill"></div></div>
    <span style="font-size:15px;font-weight:800;color:#94a3b8;white-space:nowrap" id="clock-lbl">00:00 / 01:42</span>
  </div>
  <div class="chart-stage">
    <div id="chart-el"></div>
    <div class="ma-legend"><span style="color:#00e5ff">● MA(5) <span id="lg-m5">-</span></span><span style="color:#ffd166">● MA(9) <span id="lg-m9">-</span></span><span style="color:#2962ff">● MA(20) <span id="lg-m20">-</span></span></div>
    <div id="zone-overlay"></div>
    <svg id="arrow-svg" viewBox="0 0 {V2_LEFT_W - 8} {V2_STAGE_H - 8}">
      <defs><marker id="arr-hd" markerWidth="10" markerHeight="10" refX="7" refY="5" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#00ff9d"/></marker></defs>
      <path id="p1" fill="none" stroke="#4cc9f0" stroke-width="3.8" marker-end="url(#arr-hd)"/>
      <path id="p2" fill="none" stroke="#38bdf8" stroke-width="3.8" marker-end="url(#arr-hd)"/>
      <path id="p3" fill="none" stroke="#00e5ff" stroke-width="4.0" marker-end="url(#arr-hd)"/>
      <path id="p4" fill="none" stroke="#ffd166" stroke-width="4.2" marker-end="url(#arr-hd)"/>
      <path id="p5" fill="none" stroke="#00ff9d" stroke-width="4.6" marker-end="url(#arr-hd)"/>
    </svg>
    <div class="tv-tag" id="tag1" style="background:#4cc9f0">TP1 +{display_tps[0]['pct']:.1f}%</div>
    <div class="tv-tag" id="tag2" style="background:#38bdf8">TP2 +{display_tps[1]['pct']:.1f}%</div>
    <div class="tv-tag" id="tag3" style="background:#00e5ff">TP3 +{display_tps[2]['pct']:.1f}%</div>
    <div class="tv-tag" id="tag4" style="background:#ffd166">TP4 +{display_tps[3]['pct']:.1f}%</div>
    <div class="tv-tag" id="tag5" style="background:#00ff9d">TP5 +{display_tps[4]['pct']:.1f}%</div>
    <div class="tv-measure-box" id="measure-box">TP5 MAX +{tp5['pct']:.1f}% ({html.escape(tp5['price_str'])})</div>
    <div class="cinema-sub-wrap"><div class="cinema-sub-box" id="sub-box">{html.escape(cfg_obj['defaultSub'])}</div></div>
    {intro_html}
  </div>
  <div class="footbar">
    <span>{html.escape(BRAND_FULL)} · {html.escape(WATERMARK_HANDLE)}</span>
    <span>{footer_txt}</span>
  </div>
</div>
<div class="right-col">
  <div class="kpi-card">
    <div class="kpi-title" id="kpi-title">{html.escape(kpi_init_title)}</div>
    <div class="kpi-val" id="kpi-val">SCANNING</div>
    <div class="kpi-sub" id="kpi-sub">{html.escape('Analyzing live 15m momentum...' if is_en else '실시간 15분봉 파동 탐색 중...')}</div>
  </div>
  <div class="profile-card">
    {icon_html}
    <div>
      <div class="prof-meta">{sector} · MC {mc_str} · 24H {vol_str}</div>
      <div class="prof-sum">{summary_txt}</div>
    </div>
  </div>
  <div class="tp-list">{tier_html}</div>
  <div class="bot-bull-panel">
    <canvas id="bot-bull-cv" width="544" height="456" style="width:272px;height:228px;display:block"></canvas>
    <div class="bot-bull-meta">
      <span id="bot-mode-tag" style="font-size:15px;font-weight:900;color:#00e5ff;border:1px solid #00e5ff;padding:4px 14px;border-radius:999px">SCANNING</span>
      <div class="wave-row">{wave_bars}</div>
    </div>
  </div>
</div>
<script>
const C = {json.dumps(cfg_obj, ensure_ascii=False)};
function invScale(y){{return y>C.highPiv?C.highPiv+(y-C.highPiv)/Math.max(C.upComp,1e-6):(y<C.lowPiv?C.lowPiv-(C.lowPiv-y)/Math.max(C.downComp,1e-6):y);}}
function fmtReal(val){{const p=invScale(val);if(p<=0)return '0.0000';return p>=1000?p.toLocaleString('en-US',{{minimumFractionDigits:2,maximumFractionDigits:2}}):p.toFixed(C.decimals);}}
const pf={{type:'custom',minMove:Math.pow(10,-C.decimals),formatter:fmtReal}};

const chart = LightweightCharts.createChart(document.getElementById('chart-el'), {{
  width: {V2_LEFT_W - 8}, height: {V2_STAGE_H - 8},
  layout: {{ background: {{ color: '#050814' }}, textColor: '#cbd5e1', fontSize: 15 }},
  grid: {{ vertLines: {{ color: 'rgba(56,189,248,0.08)' }}, horzLines: {{ color: 'rgba(56,189,248,0.08)' }} }},
  watermark: {{ visible: true, fontSize: 54, horzAlign: 'center', vertAlign: 'center', color: 'rgba(148,163,184,0.10)', text: '{WATERMARK_HANDLE}', fontStyle: 'bold' }},
  rightPriceScale: {{ borderColor: 'rgba(148,163,184,0.28)', autoScale: true, scaleMargins: {{ top: 0.06, bottom: 0.16 }}, entireTextOnly: true, ticksVisible: true, minimumWidth: 96 }},
  timeScale: {{ borderColor: 'rgba(148,163,184,0.34)', timeVisible: true, secondsVisible: false, rightOffset: 2, barSpacing: 4, minBarSpacing: 1 }},
  localization: {{ locale: 'en-US', priceFormatter: fmtReal }}
}});
const cSeries = chart.addCandlestickSeries({{ upColor:'#10b981', downColor:'#ef4444', borderUpColor:'#10b981', borderDownColor:'#ef4444', wickUpColor:'#10b981', wickDownColor:'#ef4444', priceLineVisible:false, lastValueVisible:false, priceFormat:pf }});
const yBoundSeries = chart.addLineSeries({{ color:'rgba(0,0,0,0)', lineWidth:1, priceLineVisible:false, lastValueVisible:false, crosshairMarkerVisible:false, priceFormat:pf }});
const ma5S = chart.addLineSeries({{ color:'#00e5ff', lineWidth:1.8, priceLineVisible:false, lastValueVisible:false, priceFormat:pf }});
const ma9S = chart.addLineSeries({{ color:'#ffd166', lineWidth:1.8, priceLineVisible:false, lastValueVisible:false, priceFormat:pf }});
const ma20S = chart.addLineSeries({{ color:'#2962ff', lineWidth:2.2, priceLineVisible:false, lastValueVisible:false, priceFormat:pf }});
const vSeries = chart.addHistogramSeries({{ priceFormat:{{type:'volume'}}, priceScaleId:'vol_s', priceLineVisible:false, lastValueVisible:false }});
chart.priceScale('vol_s').applyOptions({{ scaleMargins:{{top:0.87,bottom:0.0}} }});

if(C.candles.length > 0 && C.wsTail.length > 0){{
  cSeries.setData(C.candles.concat(C.wsTail));
  yBoundSeries.setData([{{time:C.candles[0].time,value:C.candLowBound}},{{time:C.wsTail[C.wsTail.length-1].time,value:C.candHighBound}}]);
  chart.timeScale().fitContent();
}}
{get_bull_3d_js()}
{get_ai_intro_js()}

const elOhO=document.getElementById('oh-o'), elOhH=document.getElementById('oh-h'), elOhL=document.getElementById('oh-l'), elOhC=document.getElementById('oh-c');
const elBarTime=document.getElementById('bar-time-lbl'), elM5=document.getElementById('lg-m5'), elM9=document.getElementById('lg-m9'), elM20=document.getElementById('lg-m20');

// 동적 가로선 관리 (요구사항 #2 & #3: 도달 전에는 표기 안 하다가 감지/도달 시점에 순서대로 생성!)
const priceLineMap = {{}};
function syncPriceLine(key, shouldShow, opts){{
  const ex = priceLineMap[key];
  if(shouldShow && !ex){{
    priceLineMap[key] = cSeries.createPriceLine(opts);
  }} else if(!shouldShow && ex){{
    try {{ cSeries.removePriceLine(ex); }} catch(e){{}}
    delete priceLineMap[key];
  }}
}}

let lastBoundKey = '';
function syncYBounds(showSl, highestTpIdx){{
  if(C.candles.length === 0 || C.wsTail.length === 0) return;
  let minY = C.candLowBound;
  let maxY = C.candHighBound;
  if(showSl) minY = Math.min(minY, C.slBound);
  if(highestTpIdx >= 1 && C.tps[highestTpIdx - 1]){{
    maxY = Math.max(maxY, C.tps[highestTpIdx - 1].yScaled + C.topPad);
  }}
  const key = minY.toFixed(6) + '|' + maxY.toFixed(6);
  if(key !== lastBoundKey){{
    lastBoundKey = key;
    yBoundSeries.setData([{{time:C.candles[0].time,value:minY}},{{time:C.wsTail[C.wsTail.length-1].time,value:maxY}}]);
  }}
}}

function updateZones(showDetect, topTpIdx){{
  const zOv = document.getElementById('zone-overlay');
  if(!zOv) return;
  zOv.innerHTML = '';
  if(!showDetect) return;
  const y0 = cSeries.priceToCoordinate(C.entryY);
  const ySl = cSeries.priceToCoordinate(C.slY);
  if(y0 !== null && ySl !== null && ySl > y0 + 4){{
    const r = document.createElement('div'); r.className = 'tv-zone-red';
    r.style.left = '16px'; r.style.right = '92px'; r.style.top = y0.toFixed(1) + 'px'; r.style.height = (ySl - y0).toFixed(1) + 'px';
    zOv.appendChild(r);
  }}
  if(topTpIdx >= 1 && C.tps[topTpIdx - 1]){{
    const yTop = cSeries.priceToCoordinate(C.tps[topTpIdx - 1].yScaled);
    if(y0 !== null && yTop !== null && y0 > yTop + 4){{
      const d = document.createElement('div'); d.className = 'tv-zone-green';
      d.style.left = '16px'; d.style.right = '92px'; d.style.top = yTop.toFixed(1) + 'px'; d.style.height = (y0 - yTop).toFixed(1) + 'px';
      zOv.appendChild(d);
    }}
  }}
}}

function drawArrows(t){{
  const svg = document.getElementById('arrow-svg');
  const timings = C.tpTimings;
  const firstStart = timings['1'] ? timings['1'].drawStart : 36.0;
  svg.style.opacity = t >= firstStart ? '1' : '0';
  const y0 = cSeries.priceToCoordinate(C.entryY) || 640;
  const psW = (chart.priceScale('right') && chart.priceScale('right').width) ? chart.priceScale('right').width() : 96;
  const plotRight = Math.max(620, {V2_LEFT_W - 8} - (psW || 96) - 10);
  let x0 = (C.candles.length > 0) ? chart.timeScale().timeToCoordinate(C.candles[C.candles.length-1].time) : null;
  if(x0 === null || !isFinite(x0)) x0 = plotRight * 0.62;
  const maxTagX = plotRight - 138;
  const tipSpan = Math.max(125, maxTagX - x0 - 10);

  let drawingOrArrivedMax = 0;
  let arrivedMax = 0;
  for(let i=1; i<=5; i++){{
    const tm = timings[String(i)];
    if(!tm) continue;
    const pEl = document.getElementById('p'+i);
    const tEl = document.getElementById('tag'+i);
    const yt = cSeries.priceToCoordinate(C.tps[i-1].yScaled) || (y0 - i*95);
    const xt = Math.min(maxTagX, x0 + 24 + ((tipSpan - 24) * i) / 5.0);
    const d = 'M '+x0.toFixed(1)+' '+y0.toFixed(1)+' Q '+(x0+(xt-x0)*0.52).toFixed(1)+' '+(y0-(y0-yt)*0.24).toFixed(1)+' '+xt.toFixed(1)+' '+yt.toFixed(1);
    pEl.setAttribute('d', d);
    const len = Math.max(1, pEl.getTotalLength());
    pEl.style.strokeDasharray = len.toFixed(1);

    if(t < tm.drawStart){{
      pEl.style.opacity = '0';
      pEl.setAttribute('marker-end', 'none');
      tEl.style.opacity = '0';
    }} else {{
      drawingOrArrivedMax = i;
      const drawDur = Math.max(0.4, tm.arrivedAt - tm.drawStart);
      const frac = Math.min(1.0, (t - tm.drawStart) / drawDur);
      const ease = 1 - Math.pow(1 - frac, 2.2);
      pEl.style.opacity = (t >= tm.arrivedAt && i < 5 && timings[String(i+1)] && t >= timings[String(i+1)].drawStart) ? '0.45' : '1';
      pEl.style.strokeDashoffset = (len * (1.0 - ease)).toFixed(1);
      pEl.setAttribute('marker-end', frac >= 0.90 ? 'url(#arr-hd)' : 'none');
      tEl.style.left = Math.min(plotRight - 128, xt + 8).toFixed(1) + 'px';
      tEl.style.top = Math.max(20, Math.min({V2_STAGE_H - 56}, yt - 14)).toFixed(1) + 'px';
      tEl.style.opacity = (t >= tm.arrivedAt) ? '1' : '0';
      if(t >= tm.arrivedAt) arrivedMax = i;
    }}
  }}
  const mb = document.getElementById('measure-box');
  if(timings['5'] && t >= timings['5'].arrivedAt){{
    const y5 = cSeries.priceToCoordinate(C.tps[4].yScaled) || 90;
    mb.style.left = Math.max(160, Math.min(plotRight - 400, x0 - 60)).toFixed(1) + 'px';
    mb.style.top = Math.max(16, y5 - 46).toFixed(1) + 'px';
    mb.style.opacity = '1';
  }} else {{ mb.style.opacity = '0'; }}
  return {{ drawingOrArrivedMax, arrivedMax }};
}}

function fmtClock(sec){{
  const s = Math.max(0, Math.floor(sec));
  return String(Math.floor(s/60)).padStart(2,'0') + ':' + String(s%60).padStart(2,'0');
}}

window.__renderFrame = function(fi){{
  const t = fi / C.inFps;
  const pctTotal = Math.min(100, (t / C.totalSec) * 100);
  document.getElementById('chap-fill').style.width = pctTotal.toFixed(2) + '%';
  document.getElementById('clock-lbl').textContent = fmtClock(t) + ' / ' + fmtClock(C.totalSec);

  const pb = C.phaseBounds;
  const aiStart = pb.aiStart || 16.0;
  const aiEnd = pb.aiEnd || 18.6;
  const detectAt = pb.detectAt || 21.6;
  const nCand = C.candles.length;
  const freezeCount = Math.max(12, nCand - 5);

  // 캔들 진행: 0..aiStart 동안 freezeCount까지 스캔 -> aiStart..aiEnd 멈춤 -> aiEnd..detectAt(3초) 동안 감지 캔들까지 도달!
  let showBarCount = nCand;
  if(nCand > 0){{
    if(t < aiStart){{
      const u = Math.max(0.0, Math.min(1.0, t / Math.max(1.0, aiStart)));
      showBarCount = Math.max(24, Math.floor(nCand * 0.62 + (freezeCount - nCand * 0.62) * u));
    }} else if(t < aiEnd){{
      showBarCount = freezeCount;
    }} else if(t < detectAt){{
      const u = Math.max(0.0, Math.min(1.0, (t - aiEnd) / Math.max(0.5, detectAt - aiEnd)));
      showBarCount = Math.min(nCand, Math.floor(freezeCount + (nCand - freezeCount) * u));
    }} else {{
      showBarCount = nCand;
    }}
    const dispC = [];
    for(let i=0; i<showBarCount; i++) dispC.push(C.candles[i]);
    for(let i=showBarCount; i<nCand; i++) dispC.push({{ time: C.candles[i].time }});
    for(let i=0; i<C.wsTail.length; i++) dispC.push(C.wsTail[i]);
    cSeries.setData(dispC);
    vSeries.setData(C.vol.slice(0, showBarCount));
    ma5S.setData(C.ma5.slice(0, showBarCount).filter(Boolean));
    ma9S.setData(C.ma9.slice(0, showBarCount).filter(Boolean));
    ma20S.setData(C.ma20.slice(0, showBarCount).filter(Boolean));

    const lastIdx = Math.max(0, showBarCount - 1);
    const lb = C.candles[lastIdx];
    const cls = lb.close >= lb.open ? 'tv-val-up' : 'tv-val-dn';
    elOhO.textContent = fmtReal(lb.open); elOhO.className = cls;
    elOhH.textContent = fmtReal(lb.high); elOhH.className = cls;
    elOhL.textContent = fmtReal(lb.low); elOhL.className = cls;
    elOhC.textContent = fmtReal(lb.close); elOhC.className = cls;
    elBarTime.textContent = C.tAll[lastIdx] || '-';
    elM5.textContent = C.ma5[lastIdx] ? fmtReal(C.ma5[lastIdx].value) : '-';
    elM9.textContent = C.ma9[lastIdx] ? fmtReal(C.ma9[lastIdx].value) : '-';
    elM20.textContent = C.ma20[lastIdx] ? fmtReal(C.ma20[lastIdx].value) : '-';
  }}

  const isDetected = (t >= detectAt);
  if(nCand > 0){{
    cSeries.setMarkers(isDetected ? [{{ time: C.candles[nCand-1].time, position:'belowBar', color:'#00e676', shape:'arrowUp', text:'DETECT', size:2 }}] : []);
  }}

  // 먼저 스케일 확장 -> 화살표/가로선 순차 동기화
  let drawMax = 0, arrMax = 0;
  for(let k=1; k<=5; k++){{
    const tm = C.tpTimings[String(k)];
    if(tm && t >= tm.drawStart) drawMax = k;
    if(tm && t >= tm.arrivedAt) arrMax = k;
  }}
  syncYBounds(isDetected, drawMax);

  // 요구사항 #2 & #3: 감지 전엔 감지/SL선도 없음! 각 TP 가로선도 도달(arrivedAt) 후에만 순서대로 표기!
  syncPriceLine('detect', isDetected, {{ price: C.entryY, color:'#38bdf8', lineWidth:2, lineStyle:0, axisLabelVisible:true, title:'DETECT' }});
  syncPriceLine('sl', isDetected, {{ price: C.slY, color:'#ef4444', lineWidth:2, lineStyle:2, axisLabelVisible:true, title:'SL' }});
  const tpCols = ['#4cc9f0','#38bdf8','#00e5ff','#ffd166','#00ff9d'];
  for(let k=1; k<=5; k++){{
    const tm = C.tpTimings[String(k)];
    syncPriceLine('tp'+k, tm ? (t >= tm.arrivedAt) : false, {{
      price: C.tps[k-1].yScaled, color: tpCols[k-1], lineWidth: k>=4?2:1.6, lineStyle:2, axisLabelVisible:true, title:'TP'+k
    }});
  }}

  drawArrows(t);
  updateZones(isDetected, arrMax);

  // 요구사항 #1: TP1 화살표 도달 전까지 우측 TP 금액/%/이유 절대 미표기! TP1->TP2->... 순서대로만 표기!
  for(let k=1; k<=5; k++){{
    const row = document.getElementById('tp-row-'+k);
    const pxEl = document.getElementById('tp-px-'+k);
    const pctEl = document.getElementById('tp-pct-'+k);
    const expEl = document.getElementById('tp-exp-'+k);
    const tm = C.tpTimings[String(k)];
    const isArr = tm ? (t >= tm.arrivedAt) : false;
    const isCurrent = (arrMax === k) || (t >= (pb.summaryStart || 84.0) && t < (pb.teaserStart || 92.0) && isArr);
    if(row){{
      row.classList.toggle('active', isCurrent);
      row.classList.toggle('arrived', isArr && !isCurrent);
      row.classList.toggle('waiting', !isArr);
    }}
    if(pxEl) pxEl.textContent = isArr ? pxEl.dataset.px : '🔒 ••••';
    if(pctEl) pctEl.textContent = isArr ? pctEl.dataset.pct : '🔒';
    if(expEl) expEl.textContent = isArr ? expEl.dataset.reason : expEl.dataset.wait;
  }}

  const chapEl = document.getElementById('chap-lbl');
  if(t < aiStart) chapEl.textContent = 'CHAPTER 1 · 15M LIVE SCAN';
  else if(t < detectAt) chapEl.textContent = 'CHAPTER 2 · AI NEURAL TELEMETRY';
  else if(!C.tpTimings['1'] || t < C.tpTimings['1'].drawStart) chapEl.textContent = 'CHAPTER 3 · DETECTED & INVALIDATION';
  else if(t < (pb.summaryStart || 84.0)) chapEl.textContent = 'CHAPTER 4 · TP' + Math.max(1, drawMax) + ' PROGRESSIVE TARGET';
  else if(t < (pb.exitStart || 96.0)) chapEl.textContent = 'CHAPTER 5 · FULL MAP & TEASER';
  else chapEl.textContent = 'CHAPTER 6 · B.C.S OUTRO';

  const kpiT = document.getElementById('kpi-title'), kpiV = document.getElementById('kpi-val'), kpiS = document.getElementById('kpi-sub');
  if(arrMax >= 1){{
    const lv = C.tps[arrMax - 1];
    kpiT.textContent = C.isEn ? ('DISTANCE FROM DETECTION · TP' + arrMax) : ('감지 후 도달 거리 · TP' + arrMax);
    kpiV.textContent = '+' + lv.pct.toFixed(1) + '%';
    kpiS.textContent = (C.isEn ? 'Detected ' : '감지가 ') + C.entryStr + ' → ' + lv.price_str;
  }} else if(isDetected){{
    kpiT.textContent = C.isEn ? 'DETECTION & INVALIDATION LOCKED' : '감지구간 · 전략무효화 확정';
    kpiV.textContent = C.entryStr;
    kpiS.textContent = 'SL ' + C.slStr;
  }} else {{
    kpiT.textContent = C.isEn ? '15M LIVE CANDLE SCAN' : '실시간 차트 스캔 중';
    kpiV.textContent = 'SCANNING';
    kpiS.textContent = C.isEn ? 'Awaiting strategy detection lock...' : '실시간 15분봉 포착 탐색 중...';
  }}

  let subTxt = C.defaultSub;
  for(const sg of C.segs){{
    if(t >= sg.t0 && t <= sg.t1){{ subTxt = sg.sub; break; }}
  }}
  document.getElementById('sub-box').textContent = subTxt;

  let bMode = 'scan', bTag = 'SCANNING', bCol = '#00e5ff';
  if(t >= aiStart && t < detectAt){{ bMode = isDetected ? 'spotted' : 'bullish'; bTag = isDetected ? 'LOCKED!' : 'AI TELEMETRY'; bCol = '#00ff9d'; }}
  else if(isDetected && arrMax === 0){{ bMode = 'spotted'; bTag = 'DETECTED!'; bCol = '#38bdf8'; }}
  else if(arrMax >= 1 && t < (pb.summaryStart || 84.0)){{
    bMode = arrMax >= 3 ? 'dollar' : 'bullish';
    bTag = 'TP' + arrMax + ' ARRIVED ✓';
    bCol = arrMax >= 4 ? '#ffd166' : '#00ff9d';
  }}
  else if(t >= (pb.teaserStart || 90.0) && t < (pb.exitStart || 96.0)){{ bMode = 'star'; bTag = 'SECRET KEY ★'; bCol = '#ffd166'; }}
  else if(t >= (pb.exitStart || 96.0)){{ bMode = 'wink'; bTag = 'B.C.S ;)'; bCol = '#38bdf8'; }}

  renderAIIntroOverlay(t, aiStart, aiEnd);
  window.renderCyberBull3D('bot-bull-cv', t, bMode, {{ phase: 0.0, showRing: true, steamBoost: (t>=aiStart && t<detectAt) }});
  const tagEl = document.getElementById('bot-mode-tag');
  tagEl.textContent = bTag; tagEl.style.color = bCol; tagEl.style.borderColor = bCol;
  const speaking = C.segs.some(sg => t >= sg.t0 && t <= sg.t1);
  document.querySelectorAll('.wbar').forEach((bar, i)=>{{
    bar.style.height = (speaking ? (6 + Math.abs(Math.sin(t*14+i))*13) : (4 + Math.abs(Math.sin(t*2.5+i))*3)).toFixed(1) + 'px';
  }});
}};

requestAnimationFrame(()=>requestAnimationFrame(()=>{{
  window.__renderFrame(0);
  window.__V2_READY = true;
}}));
</script></body></html>"""
    return html_doc


def _load_v2_15m_chart_df(symbol, is_long, allow_synthetic_candles=False, ts_tag=None, orig_price=1.0):
    """요청사항 #4 + 큰 프레임: 15분봉(15m) 최대 V2_CHART_CANDLE_LIMIT(260)봉 우선 로드 + MA5/9/20 계산, 미수신 시 폴백"""
    df = fetch_exact_bybit_klines(symbol, "15", limit=V2_CHART_CANDLE_LIMIT, min_rows=20)
    tf_str = "15"
    if df is None or getattr(df, "empty", True) or len(df) < 20:
        df_fb, tf_fb = _load_signal_chart_df(symbol, is_long)
        if df_fb is not None and not getattr(df_fb, "empty", True) and len(df_fb) >= 20:
            df, tf_str = df_fb, str(tf_fb)
    if (df is None or getattr(df, "empty", True) or len(df) < 20) and allow_synthetic_candles:
        rows = []
        n_syn = V2_CHART_CANDLE_LIMIT
        base_t = (int(ts_tag or time.time()) - n_syn * 900) * 1000
        px_cur = orig_price * 0.91
        for i in range(n_syn):
            wave = 0.0018 * float(np.sin(i / 14.0))
            nxt = px_cur * (1.0 + 0.00035 + wave + (0.0011 if i % 3 == 0 else -0.0005))
            rows.append({"timestamp": base_t + i * 900000, "open": px_cur, "high": max(px_cur, nxt) * 1.0045, "low": min(px_cur, nxt) * 0.9955, "close": nxt, "volume": 1000.0 + i * 18})
            px_cur = nxt
        df = pd.DataFrame(rows)
        tf_str = "15"
    if df is not None and not getattr(df, "empty", True):
        df = df.iloc[-V2_CHART_CANDLE_LIMIT:].copy().reset_index(drop=True)
        df["ma5"] = df["close"].rolling(5, min_periods=1).mean()
        df["ma9"] = df["close"].rolling(9, min_periods=1).mean()
        df["ma20"] = df["close"].rolling(20, min_periods=1).mean()
    return df, tf_str


def generate_signal_chart_video_bytes_v2(res, lang="en", out_root=".", allow_synthetic_candles=False):
    """
    1920x1080 16:9 (15분봉 · 1.1배속 무중첩 · 감지 3초전 AI 블러 · 순차 TP 해금 · 영화식 거래량 상단 자막).
    - 반환: {"video", "width", "height", "duration", "snapshot_path", "recipe_path", "display_tps"}
    """
    symbol = str(res.get("symbol", "")).upper().strip()
    orig_price = to_float(res.get("price"), 0.0)
    if not symbol or orig_price <= 0:
        return None

    canon = canonical_lang(lang)
    is_en = (canon == "en")
    base = str(res.get("base_coin") or res.get("base") or symbol.replace("USDT", "")).upper()
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
    ts_tag = int(to_float(res.get("created_at"), time.time()))

    coin_meta = res.get("coin_meta") if isinstance(res.get("coin_meta"), dict) else fetch_coin_meta(symbol, bybit_fallback=res)
    icon_b64 = download_coin_icon_b64(coin_meta.get("icon_url"))

    df, tf_str = _load_v2_15m_chart_df(
        symbol, is_long, allow_synthetic_candles=allow_synthetic_candles, ts_tag=ts_tag, orig_price=orig_price
    )
    if df is None or df.empty or len(df) < 20:
        return None

    live_price = to_float(df["close"].iloc[-1], orig_price)
    res_eff = dict(res, price=live_price, base_coin=base, symbol=symbol)
    if to_float(res_eff.get("turnover_m"), 0.0) <= 0 and to_float(coin_meta.get("volume_24h_m"), 0.0) > 0:
        res_eff["turnover_m"] = to_float(coin_meta.get("volume_24h_m"))
    if to_float(res_eff.get("oi_m"), 0.0) <= 0 and to_float(coin_meta.get("oi_usd"), 0.0) > 0:
        res_eff["oi_m"] = round(to_float(coin_meta.get("oi_usd")) / 1e6, 2)
    if to_float(res_eff.get("funding_pct"), 0.0) == 0.0 and to_float(coin_meta.get("funding_pct"), 0.0) != 0.0:
        res_eff["funding_pct"] = to_float(coin_meta.get("funding_pct"))

    df_1h = fetch_exact_bybit_klines(symbol, "60", limit=120, min_rows=10)
    df_1d = fetch_exact_bybit_klines(symbol, "D", limit=90, min_rows=10)
    display_tps = build_display_tp5_levels(res_eff, df_1h=df_1h, df_1d=df_1d)

    sl_pct = int(round(to_float(res_eff.get("sl_pct"), LONGTERM_SL_PCT if is_long else FIXED_SL_PCT)))
    sl_price = to_float(res_eff.get("stop_price"), live_price * (1.0 - sl_pct / 100.0))
    if sl_price <= 0 or sl_price >= live_price:
        sl_price = round(live_price * (1.0 - sl_pct / 100.0), 6)
    res_eff["stop_price"] = sl_price

    # 1) 균일 1.1배속(fixed_atempo=1.10, max_slot_sec=None) 발화 실측 후 무중첩 순차 배치
    prelim_spec = _build_v2_signal_narration_spec(res_eff, coin_meta, display_tps, total_sec=V2_TOTAL_SEC)
    tts_key = "tts_en" if is_en else ("tts_ja" if canon == "ja" else f"tts_{canon}")
    voice_lang = "en" if is_en else canon

    snap_dir = os.path.join(out_root, SNAPSHOTS_DIR)
    rec_dir = os.path.join(out_root, RECIPES_DIR)
    os.makedirs(snap_dir, exist_ok=True)
    os.makedirs(rec_dir, exist_ok=True)
    snap_path = os.path.join(snap_dir, f"{symbol}_{ts_tag}.png")
    recipe_path = os.path.join(rec_dir, f"{symbol}_{ts_tag}_signal.json")

    if not shutil.which("ffmpeg") or not _ensure_playwright():
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        measured_durs = {}
        raw_seg_mp3s = {}
        for idx, sg in enumerate(prelim_spec["segments"]):
            txt = sg.get(tts_key) or sg["tts_en"]
            mp3_p = os.path.join(tmpdir, f"tts_{idx:02d}.mp3")
            ok_v, dur_v, _ = synth_bull_voice_v2(
                txt, mp3_p, lang=voice_lang, max_slot_sec=None, fixed_atempo=V2_VOICE_TEMPO
            )
            if ok_v and dur_v > 0:
                measured_durs[sg["key"]] = dur_v
                raw_seg_mp3s[sg["key"]] = mp3_p

        narration_spec = _build_v2_signal_narration_spec(
            res_eff, coin_meta, display_tps, total_sec=V2_TOTAL_SEC, measured_durs=measured_durs
        )
        total_sec = narration_spec["total_sec"]
        assert total_sec >= 100.0

        # 2) v1 비선형 압축 스케일링 -> 초기엔 캔들 꽉 차고 TP 도달 시 단계적으로 상단 확장
        tp5_p = to_float(display_tps[4]["price"], live_price * 1.8)
        candle_min_low = to_float(df["low"].min(), live_price * 0.94)
        candle_max_high = to_float(df["high"].max(), live_price * 1.04)
        low_piv = min(candle_min_low, live_price * 0.985)
        high_piv = max(candle_max_high, live_price * 1.015)
        if high_piv <= low_piv:
            low_piv, high_piv = live_price * 0.98, live_price * 1.02

        core_span = max(high_piv - low_piv, live_price * 0.02)
        up_comp = float(np.clip((core_span * 0.72) / max(tp5_p - high_piv, live_price * 0.02), 0.04, 1.0)) if tp5_p > high_piv else 1.0
        down_comp = float(np.clip((core_span * 0.16) / max(low_piv - sl_price, live_price * 0.01), 0.06, 1.0)) if sl_price < low_piv else 1.0

        def _fwd(val):
            v = to_float(val, live_price)
            if v > high_piv:
                return high_piv + (v - high_piv) * up_comp
            if v < low_piv:
                return low_piv - (low_piv - v) * down_comp
            return v

        for lv in display_tps:
            lv["yScaled"] = round(_fwd(lv["price"]), 6)

        tz_use = timezone.utc if is_en else KST
        tz_offset_sec = 0 if is_en else (9 * 3600)
        tz_suffix = "UTC" if is_en else "KST"
        step_sec = {"720": 43200, "240": 14400, "60": 3600, "15": 900}.get(str(tf_str), 900)

        candles_js, vol_js, ma5_js, ma9_js, ma20_js, time_strs = [], [], [], [], [], []
        last_t = -1
        for _, r in df.iterrows():
            ts_ms = to_float(r["timestamp"], 0)
            t_s = int(ts_ms // 1000) + tz_offset_sec
            if t_s <= last_t:
                t_s = last_t + step_sec
            last_t = t_s
            o, h, l, c, v = to_float(r["open"]), to_float(r["high"]), to_float(r["low"]), to_float(r["close"]), to_float(r["volume"])
            candles_js.append({"time": t_s, "open": _fwd(o), "high": _fwd(h), "low": _fwd(l), "close": _fwd(c)})
            vol_js.append({"time": t_s, "value": v, "color": "rgba(16,185,129,0.38)" if c >= o else "rgba(239,68,68,0.38)"})
            ma5_val = r.get("ma5") if "ma5" in df.columns else None
            ma9_val = r.get("ma9") if "ma9" in df.columns else None
            ma20_val = r.get("ma20") if "ma20" in df.columns else None
            ma5_js.append({"time": t_s, "value": _fwd(ma5_val)} if pd.notna(ma5_val) else None)
            ma9_js.append({"time": t_s, "value": _fwd(ma9_val)} if pd.notna(ma9_val) else None)
            ma20_js.append({"time": t_s, "value": _fwd(ma20_val)} if pd.notna(ma20_val) else None)
            time_strs.append(datetime.fromtimestamp(ts_ms / 1000.0, tz=tz_use).strftime(f"%Y-%m-%d %H:%M {tz_suffix}"))

        ws_count = max(36, min(110, int(round(len(candles_js) * 0.32))))
        ws_tail = [{"time": candles_js[-1]["time"] + (i * step_sec)} for i in range(1, ws_count + 1)]
        cand_low_bound = _fwd(candle_min_low) - core_span * 0.12
        cand_high_bound = _fwd(candle_max_high) + core_span * 0.12
        sl_bound = _fwd(sl_price) - core_span * 0.06
        top_pad = core_span * 0.08

        decimals = 6 if live_price < 0.01 else (5 if live_price < 1 else (4 if live_price < 10 else (3 if live_price < 1000 else 2)))
        tf_name = {"720": "12H", "240": "4H", "60": "1H", "15": "15m"}.get(str(tf_str), "15m")

        segs_ui = [
            {"t0": sg["t0"], "t1": sg["t1"], "sub": sg["sub_en"] if is_en else sg["sub_ko_jp"]}
            for sg in narration_spec["segments"]
        ]

        raw_nodes = build_coin_real_agent_nodes(res_eff, is_profit=False, tp3_pct=display_tps[2]["pct"], sl_pct=sl_pct)
        sx_n, sy_n = V2_LEFT_W / 960.0, V2_STAGE_H / 820.0
        for nd in raw_nodes:
            nd["x"] = int(round(nd["x"] * sx_n))
            nd["y"] = int(round(nd["y"] * sy_n))

        cfg_obj = {
            "symbol": symbol,
            "base_coin": base,
            "is_long": is_long,
            "isEn": is_en,
            "score": int(round(to_float(res_eff.get("score"), 90))),
            "tf_name": tf_name,
            "decimals": decimals,
            "inFps": V2_IN_FPS,
            "totalSec": total_sec,
            "entryPrice": live_price,
            "entryStr": fmt_price(live_price),
            "slPrice": sl_price,
            "slStr": fmt_price(sl_price),
            "entryY": round(_fwd(live_price), 6),
            "slY": round(_fwd(sl_price), 6),
            "lowPiv": low_piv,
            "highPiv": high_piv,
            "upComp": up_comp,
            "downComp": down_comp,
            "candLowBound": cand_low_bound,
            "candHighBound": cand_high_bound,
            "slBound": sl_bound,
            "topPad": top_pad,
            "tps": display_tps,
            "tpTimings": {str(k): v for k, v in narration_spec["tp_timings"].items()},
            "phaseBounds": narration_spec["phase_bounds"],
            "aiNodes": raw_nodes,
            "candles": candles_js,
            "wsTail": ws_tail,
            "vol": vol_js,
            "ma5": ma5_js,
            "ma9": ma9_js,
            "ma20": ma20_js,
            "tAll": time_strs,
            "segs": segs_ui,
            "defaultSub": f"${base} · {tf_name} LIVE SCAN",
        }

        if is_en or not os.path.exists(recipe_path):
            meta_slim = {k: coin_meta.get(k) for k in ("symbol", "base_coin", "name", "market_cap", "market_cap_m", "volume_24h", "volume_24h_m", "sector", "summary_en", "summary_ko", "icon_url")}
            recipe_doc = {
                "symbol": symbol,
                "base_coin": base,
                "is_long_term": is_long,
                "created_at": ts_tag,
                "price": live_price,
                "stop_price": sl_price,
                "sl_pct": sl_pct,
                "total_sec": total_sec,
                "bull_snort_at": narration_spec["bull_snort_at"],
                "chapters": narration_spec["chapters"],
                "sfx_schedule": narration_spec["sfx_schedule"],
                "display_tps": [{k: v for k, v in lv.items() if k != "yScaled"} for lv in display_tps],
                "coin_meta": meta_slim,
                "segments": narration_spec["segments"],
            }
            with open(recipe_path, "w", encoding="utf-8") as rf:
                json.dump(recipe_doc, rf, ensure_ascii=False, separators=(",", ":"))

        html_doc = _render_v2_html(cfg_obj, display_tps, coin_meta, icon_b64, lang=lang)
        sfx = generate_sfx_pack_v2(tmpdir, total_sec=total_sec)
        tts_tracks = [(raw_seg_mp3s[sg["key"]], sg["t0"], 1.0) for sg in narration_spec["segments"] if sg["key"] in raw_seg_mp3s]
        sfx_tracks = [(sfx[item["key"]], to_float(item["at"], 0.0), to_float(item.get("vol"), 0.5)) for item in narration_spec["sfx_schedule"] if item.get("key") in sfx]

        bed_wav = os.path.join(tmpdir, "sfx_bgm_bed.wav")
        render_bgm_sfx_bed(bed_wav, total_sec, sfx_tracks, bgm_wav=sfx["bgm"], bgm_vol=0.14)
        master_audio = os.path.join(tmpdir, f"master_{canon}.mp3")
        mix_bed_with_tts_track(bed_wav, tts_tracks, total_sec, master_audio, codec="mp3", bitrate="192k")

        html_path = os.path.join(tmpdir, f"v2_{canon}.html")
        with open(html_path, "w", encoding="utf-8") as hf:
            hf.write(html_doc)

        total_frames = int(round(total_sec * V2_IN_FPS))
        snap_fi = min(total_frames - 1, int(round(narration_spec["snapshot_at"] * V2_IN_FPS)))
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"])
            try:
                page = browser.new_page(viewport={"width": VIDEO_W_16X9, "height": VIDEO_H_16X9}, device_scale_factor=1.0)
                page.goto(Path(html_path).resolve().as_uri(), wait_until="load", timeout=30000)
                page.wait_for_function("window.__V2_READY === true", timeout=15000)
                page.wait_for_timeout(120)
                for fi in range(total_frames):
                    page.evaluate(f"window.__renderFrame({fi})")
                    frame_p = os.path.join(tmpdir, f"vf_{fi:04d}.jpg")
                    page.screenshot(path=frame_p, type="jpeg", quality=90)
                    if fi == snap_fi:
                        page.screenshot(path=snap_path, type="png")
            finally:
                browser.close()

        out_mp4 = os.path.join(tmpdir, f"signal_v2_{canon}.mp4")
        video_bytes, enc_err = encode_16x9_mp4_with_audio(
            os.path.join(tmpdir, "vf_%04d.jpg"),
            out_mp4,
            total_sec=total_sec,
            audio_path=master_audio,
            in_fps=V2_IN_FPS,
            out_fps=V2_OUT_FPS,
            width=VIDEO_W_16X9,
            height=VIDEO_H_16X9,
        )
        if not video_bytes:
            print(f"[video_signal_v2 실패] {symbol} ({lang}): {enc_err}")
            return None

    return {
        "video": video_bytes,
        "width": VIDEO_W_16X9,
        "height": VIDEO_H_16X9,
        "duration": round(total_sec, 1),
        "snapshot_path": snap_path,
        "recipe_path": recipe_path,
        "display_tps": display_tps,
    }


def _pick_latest_signal_item(symbol_arg=None):
    import state_manager

    state = state_manager.load_state()
    eps = list((state.get("signal_episodes") or {}).values()) + list((state.get("tracked") or {}).values())
    if symbol_arg:
        want = str(symbol_arg).upper().strip()
        if not want.endswith("USDT"):
            want += "USDT"
        matched = [e for e in eps if isinstance(e, dict) and str(e.get("symbol", "")).upper() == want]
        if matched:
            matched.sort(key=lambda x: int(to_float(x.get("created_at"), 0)), reverse=True)
            item = dict(matched[0])
            item["price"] = to_float(item.get("entry_price") or item.get("price"))
            return item
    valid = [e for e in eps if isinstance(e, dict) and to_float(e.get("entry_price") or e.get("price")) > 0]
    if valid:
        valid.sort(key=lambda x: int(to_float(x.get("created_at"), 0)), reverse=True)
        item = dict(valid[0])
        item["price"] = to_float(item.get("entry_price") or item.get("price"))
        return item
    return {
        "symbol": "BTCUSDT", "base_coin": "BTC", "track_type": "TRACK_A",
        "is_long_term": False, "price": 90000.0, "stop_price": 84600.0, "sl_pct": 6,
        "created_at": int(time.time()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B.C.S 16:9 Signal Video v2 Generator")
    parser.add_argument("--test", action="store_true", help="Latest state signal test render & Telegram send")
    parser.add_argument("--lang", default="both", choices=["both", "ko_jp", "kr_jp", "en", "ko", "ja", "de", "zh_tw"])
    parser.add_argument("--symbol", default="", help="Optional target symbol")
    args = parser.parse_args()

    target_res = _pick_latest_signal_item(args.symbol or None)
    langs = ["ko_jp", "en"] if args.lang == "both" else [args.lang]
    import notifier

    for lg in langs:
        out = generate_signal_chart_video_bytes_v2(target_res, lang=lg, allow_synthetic_candles=True)
        if not out:
            print(f"[CLI V2] failed for {lg}")
            sys.exit(1)
        fn = f"{target_res.get('symbol', 'SIG').lower()}_v2_{lg}.mp4"
        cap = (
            f"🎬 [V2 Test {lg.upper()}] ${target_res.get('base_coin', target_res.get('symbol'))} "
            f"({out['duration']:.1f}s · {out['width']}x{out['height']})\n"
            f"snapshot={out['snapshot_path']} | recipe={out['recipe_path']}"
        )
        notifier.send_telegram_video_with_caption(
            out["video"],
            caption_text=cap,
            filename=fn,
            width=out["width"],
            height=out["height"],
            duration=int(round(out["duration"])),
        )
        print(cap)
