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
V2_TOTAL_SEC = 102.0  # 엄격 최소 100.0s+ 보장 (자연 발화 길이에 따라 더 길어질 수 있음)
V2_BULL_SNORT_AT_SEC = 1.05
V2_ARROW_DRAW_SEC = 1.25
V2_SNAPSHOT_AT_SEC = 84.0
SNAPSHOTS_DIR = "snapshots"
RECIPES_DIR = "audio_recipes"

# 16:9 1920x1080 분할 규격 (우측 폭 470px로 축소, 좌측 차트 1450px로 확대)
V2_LEFT_W = 1450
V2_RIGHT_W = 470
V2_TOP_H = 58
V2_CHAP_H = 28
V2_STAGE_H = 956
V2_FOOT_H = 38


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
            f"15m/1H immediate swing ceiling ({_px(tp1_p)}, {rr1:.1f}R liquidity shelf)",
            f"15m·1H 직전 스윙 상단({_px(tp1_p)}) · {rr1:.1f}R 첫 단기 매물대 돌파 구간",
            f"First checkpoint TP1 at plus {p1:.1f} percent, price {_px(tp1_p)}. That marks a {rr1:.1f}R distance above the immediate 15-minute and 1-hour swing supply shelf where intraday sellers cluster.",
            f"1차 저항 TP1 도달, 감지 후 플러스 {p1:.1f}퍼센트, 가격 {_px(tp1_p)}입니다. 손절 대비 {rr1:.1f}배 거리의 15분·1시간 직전 스윙 상단 매물대 돌파 구간입니다.",
            f"第1目標TP1に到達、検出からプラス{p1:.1f}パーセント、価格{_px(tp1_p)}。リスク比{rr1:.1f}倍の直近15分・1時間足スイング供給帯です。",
            f"TP1 erreicht bei plus {p1:.1f} Prozent und {_px(tp1_p)}: das erste {rr1:.1f}R Liquiditätsziel am kurzfristigen 15m- und 1H-Swinghoch.",
            f"抵達第一阻力 TP1，偵測後上漲正 {p1:.1f}%、目標價 {_px(tp1_p)}，對應 {rr1:.1f} 倍風報比的 15 分鐘與 1 小時前高籌碼壓力區。",
        ),
        (
            2, tp2_p, p2,
            f"1H high-volume order shelf & breakdown pivot ({_px(tp2_p)}, {rr2:.1f}R breakout gate)",
            f"1H 거래량 밀집 구조벽({_px(tp2_p)}) · {rr2:.1f}R 추세 가속 분기점",
            f"Second target TP2 arrived at plus {p2:.1f} percent, {_px(tp2_p)}. Reaching this {rr2:.1f}R distance clears the primary 1-hour high-volume distribution node and trapped supply.",
            f"2차 저항 TP2 도달, 감지 후 플러스 {p2:.1f}퍼센트, {_px(tp2_p)}입니다. {rr2:.1f}배 거리의 1시간봉 핵심 거래량 밀집 매물대이자 추세 가속 분기점입니다.",
            f"第2目標TP2に到達、プラス{p2:.1f}パーセント、{_px(tp2_p)}。{rr2:.1f}倍距離にある1時間足の主要出来高集中ノード突破ポイントです。",
            f"TP2 erreicht bei plus {p2:.1f} Prozent und {_px(tp2_p)}: der zentrale {rr2:.1f}R Volumenknoten im Stundenchart zur Trendbeschleunigung.",
            f"抵達第二阻力 TP2，偵測後距離正 {p2:.1f}%、價位 {_px(tp2_p)}，這是 {rr2:.1f} 倍風報比的 1 小時圖高成交密集壓力帶。",
        ),
        (
            3, tp3_p, p3,
            f"4H trend impulse Fibonacci 1.618 target ({_px(tp3_p)}, {rr3:.1f}R wave extension)",
            f"4H 추세 확장 피보나치 1.618 목표({_px(tp3_p)}) · {rr3:.1f}R 3파동 완성선",
            f"Third target TP3 reached at plus {p3:.1f} percent, {_px(tp3_p)}. This {rr3:.1f}R extension aligns with the 4-hour Fibonacci 1.618 impulse completion zone.",
            f"3차 저항 TP3 도달, 감지 후 플러스 {p3:.1f}퍼센트, {_px(tp3_p)}입니다. {rr3:.1f}배 거리의 4시간봉 추세 확장 피보나치 1.618 임펄스 완성 구간입니다.",
            f"第3目標TP3に到達、プラス{p3:.1f}パーセント、{_px(tp3_p)}。{rr3:.1f}倍距離の4時間足フィボナッチ1.618トレンド拡張目標帯です。",
            f"TP3 erreicht bei plus {p3:.1f} Prozent und {_px(tp3_p)}: das {rr3:.1f}R Ziel der 4-Stunden-Fibonacci-1.618-Impulserweiterung.",
            f"抵達第三阻力 TP3，偵測後距離正 {p3:.1f}%、目標 {_px(tp3_p)}，對應 4 小時趨勢延伸的黃金比例 1.618 目標位。",
        ),
        (
            4, tp4_p, p4,
            f"Daily macro swing supply & Fib 2.618 zone ({_px(tp4_p)}, {rr4:.1f}R HTF pivot)",
            f"일봉(1D) 중기 전환 매물대 · Fib 2.618 ({_px(tp4_p)}) · {rr4:.1f}R 구간",
            f"Expanded scale to TP4 at plus {p4:.1f} percent, {_px(tp4_p)}. This {rr4:.1f}R distance taps the daily chart overhead swing supply ceiling and Fibonacci 2.618 pivot.",
            f"차트 확장 4차 저항 TP4 도달, 감지 후 플러스 {p4:.1f}퍼센트, {_px(tp4_p)}입니다. {rr4:.1f}배 거리의 일봉 중기 매물대 상단과 피보나치 2.618 전환 구간입니다.",
            f"スケール拡大でTP4到達、プラス{p4:.1f}パーセント、{_px(tp4_p)}。{rr4:.1f}倍距離の日足中期サプライ帯およびフィボナッチ2.618節目です。",
            f"Zoom-Out auf TP4 bei plus {p4:.1f} Prozent und {_px(tp4_p)}: die mittelfristige Tages-Angebotszone am {rr4:.1f}R Fibonacci-2.618-Pivot.",
            f"放大格局抵達 TP4，偵測後距離正 {p4:.1f}%、目標 {_px(tp4_p)}，這是日線級別中期供給壓力區與費波納奇 2.618 關鍵轉折位。",
        ),
        (
            5, tp5_p, p5,
            f"Weekly price-discovery breakout & Fib 3.618 band ({_px(tp5_p)}, {rr5:.1f}R max extension)",
            f"주봉(1W) 대시세 확장 유동성 밴드 · Fib 3.618 ({_px(tp5_p)}) · {rr5:.1f}R 최대 거리",
            f"Maximum breakout reference TP5 arrived at plus {p5:.1f} percent, {_px(tp5_p)}. That covers a {rr5:.1f}R full weekly Fib 3.618 macro expansion path.",
            f"최종 5차 확장 TP5 도달, 감지 후 최대 거리 플러스 {p5:.1f}퍼센트, {_px(tp5_p)}입니다. {rr5:.1f}배 거리의 주봉 대시세 유동성 확장 구간입니다.",
            f"最終第5目標TP5到達、最大距離プラス{p5:.1f}パーセント、{_px(tp5_p)}。{rr5:.1f}倍距離の週足フィボナッチ3.618大相場拡張帯です。",
            f"Maximalziel TP5 bei plus {p5:.1f} Prozent und {_px(tp5_p)} erreicht: die volle wöchentliche {rr5:.1f}R Fibonacci-3.618-Ausbruchszone.",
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
        return round(max(4.5, words / 2.45 + 0.8), 2)
    return round(max(4.5, len(s) / 5.2 + 0.9), 2)


def _build_v2_signal_narration_spec(res, coin_meta, display_tps, total_sec=V2_TOTAL_SEC, measured_durs=None):
    """
    무중첩 · 무가속 타임라인 플래너 (필요 시 total_sec 자동 확장 >= 102.0s).
    - TP1~TP5는 화살표가 V2_ARROW_DRAW_SEC(1.25s) 동안 도달한 뒤, 도착 시점부터 이유·% 카드 강조 + 음성 시작!
    - TTM / Squeeze / S-R Flip / OI Ratio / Funding / RSI / PPO 등 내부 감지 조건은 음성·자막 미노출!
    - 팁/후원 문구 0%! zh-TW 번체 전용!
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

    raw_items = [
        {
            "key": "hook",
            "sub_en": f"B.C.S AI Alert · ${base} ({hz_en}) · Max Distance TP5 +{tp5['pct']:.0f}%",
            "sub_ko_jp": f"${base} ({hz_ko}) AI 코어 포착! 감지 후 최대 도달 거리 TP5 +{tp5['pct']:.0f}%",
            "tts_en": f"Bullish Coin Scanner alert! {base} is locked in on the {hz_en}, with maximum reference distance up to plus {tp5['pct']:.0f} percent at TP5!",
            "tts_ko": f"비씨에스 스캐너 알림! {base} 종목이 포착되었습니다! 감지 후 최대 도달 거리 TP5 플러스 {tp5['pct']:.0f}퍼센트 구간을 확인합니다!",
            "tts_ja": f"ビーシーエス・スキャナー速報！{base}を検出しました！検出後の最大到達目標TP5、プラス{tp5['pct']:.0f}パーセントに注目です！",
            "tts_de": f"Bullish Coin Scanner Alarm! {base} erkannt, mit maximaler Zieldistanz bis plus {tp5['pct']:.0f} Prozent bei TP5!",
            "tts_zh_tw": f"B.C.S 掃描器快訊！已偵測到 {base}，偵測後最大目標距離高達 TP5 正 {tp5['pct']:.0f}%！",
        },
        {
            "key": "profile",
            "sub_en": f"Sector: {sector} · MC: {mc_str} · 24H Vol: {vol_str}",
            "sub_ko_jp": f"섹터: {sector} · 시총 {mc_str} · 24H 거래대금 {vol_str}",
            "tts_en": f"Let's inspect {base}. Operating in the {sector} sector with {mc_str} market cap and {vol_str} 24-hour liquidity. Higher timeframe structure is lined up cleanly.",
            "tts_ko": f"{base} 종목 브리핑입니다. {sector} 섹터이며 시가총액 {mc_str}, 24시간 거래대금 {vol_str} 규모로 상위 시간봉 추세가 정돈되고 있습니다.",
            "tts_ja": f"{base}の概要です。セクターは{sector}、時価総額は{mc_str}、24時間出来高は{vol_str}。上位足のトレンド構造を確認します。",
            "tts_de": f"Profil von {base}: Sektor {sector}, Marktkapitalisierung {mc_str} und 24-Stunden-Volumen {vol_str}.",
            "tts_zh_tw": f"來看看 {base} 的基本面。屬於 {sector} 賽道，市值 {mc_str}，24小時成交額 {vol_str}，大週期走勢結構整齊。",
        },
        {
            "key": "zone",
            "sub_en": f"Detection {fmt_price(entry_p)} · Invalidation {fmt_price(sl_p)}",
            "sub_ko_jp": f"감지가 {fmt_price(entry_p)} · 전략 무효화(SL) {fmt_price(sl_p)}",
            "tts_en": f"Watch the live candles reach our Detection Zone at {fmt_price(entry_p)}. Beneath sits the fixed Strategy Invalidation level at {fmt_price(sl_p)} to cap downside strictly.",
            "tts_ko": f"실시간 캔들이 감지가격 {fmt_price(entry_p)}에 도달하는 구간입니다. 하단에는 손실 한도를 고정하는 전략 무효화 기준선 {fmt_price(sl_p)}가 위치합니다.",
            "tts_ja": f"リアルタイムローソク足が検出ゾーン{fmt_price(entry_p)}に到達。下限の戦略無効化ライン{fmt_price(sl_p)}でリスクを厳格に限定します。",
            "tts_de": f"Hier erreicht der Kurs die Erkennungszone bei {fmt_price(entry_p)} mit festem Invalidierungsboden bei {fmt_price(sl_p)}.",
            "tts_zh_tw": f"請看即時 K 線抵達偵測價 {fmt_price(entry_p)}，下方設有嚴格控管風險的策略失效止損線 {fmt_price(sl_p)}。",
        },
        {
            "key": "tp1",
            "tier": 1,
            "sub_en": f"TP1 Arrived · +{tp1['pct']:.1f}% Distance ({tp1['price_str']}) · {tp1['explanation_en']}",
            "sub_ko_jp": f"1차 저항 TP1 +{tp1['pct']:.1f}% ({tp1['price_str']}) · {tp1['explanation_ko']}",
            "tts_en": tp1["tts_en"], "tts_ko": tp1["tts_ko"], "tts_ja": tp1["tts_ja"], "tts_de": tp1["tts_de"], "tts_zh_tw": tp1["tts_zh_tw"],
        },
        {
            "key": "tp2",
            "tier": 2,
            "sub_en": f"TP2 Arrived · +{tp2['pct']:.1f}% Distance ({tp2['price_str']}) · {tp2['explanation_en']}",
            "sub_ko_jp": f"2차 저항 TP2 +{tp2['pct']:.1f}% ({tp2['price_str']}) · {tp2['explanation_ko']}",
            "tts_en": tp2["tts_en"], "tts_ko": tp2["tts_ko"], "tts_ja": tp2["tts_ja"], "tts_de": tp2["tts_de"], "tts_zh_tw": tp2["tts_zh_tw"],
        },
        {
            "key": "tp3",
            "tier": 3,
            "sub_en": f"TP3 Arrived · +{tp3['pct']:.1f}% Distance ({tp3['price_str']}) · {tp3['explanation_en']}",
            "sub_ko_jp": f"3차 저항 TP3 +{tp3['pct']:.1f}% ({tp3['price_str']}) · {tp3['explanation_ko']}",
            "tts_en": tp3["tts_en"], "tts_ko": tp3["tts_ko"], "tts_ja": tp3["tts_ja"], "tts_de": tp3["tts_de"], "tts_zh_tw": tp3["tts_zh_tw"],
        },
        {
            "key": "tp4",
            "tier": 4,
            "sub_en": f"TP4 Arrived · +{tp4['pct']:.1f}% Distance ({tp4['price_str']}) · {tp4['explanation_en']}",
            "sub_ko_jp": f"4차 저항 TP4 +{tp4['pct']:.1f}% ({tp4['price_str']}) · {tp4['explanation_ko']}",
            "tts_en": tp4["tts_en"], "tts_ko": tp4["tts_ko"], "tts_ja": tp4["tts_ja"], "tts_de": tp4["tts_de"], "tts_zh_tw": tp4["tts_zh_tw"],
        },
        {
            "key": "tp5",
            "tier": 5,
            "sub_en": f"TP5 Arrived · +{tp5['pct']:.1f}% Max Distance ({tp5['price_str']}) · {tp5['explanation_en']}",
            "sub_ko_jp": f"5차 확장 TP5 +{tp5['pct']:.1f}% ({tp5['price_str']}) · {tp5['explanation_ko']}",
            "tts_en": tp5["tts_en"], "tts_ko": tp5["tts_ko"], "tts_ja": tp5["tts_ja"], "tts_de": tp5["tts_de"], "tts_zh_tw": tp5["tts_zh_tw"],
        },
        {
            "key": "summary",
            "sub_en": f"Full TP1-TP5 Distance Map Locked · {fmt_price(entry_p)} -> {tp5['price_str']}",
            "sub_ko_jp": f"감지 후 TP1~TP5 도달 거리 지도 완성 · {fmt_price(entry_p)} -> {tp5['price_str']}",
            "tts_en": f"All five distance tiers from detection to TP5 for {base} are now mapped clearly on the chart.",
            "tts_ko": f"{base} 종목의 감지 후 TP1부터 TP5까지 다섯 단계 도달 거리 지도가 모두 완성되었습니다.",
            "tts_ja": f"{base}のTP1からTP5までの到達距離マップがすべて完成しました。",
            "tts_de": f"Alle fünf Distanzstufen von der Erkennung bis TP5 für {base} sind vollständig markiert.",
            "tts_zh_tw": f"{base} 從偵測區間到 TP5 的五階段目標距離地圖已完整鎖定。",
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
            "tts_en": "Bullish Coin Scanner. See you on the next breakout alert.",
            "tts_ko": "비씨에스 스캐너! 다음 실시간 포착 브리핑으로 돌아오겠습니다.",
            "tts_ja": "ビーシーエス・スキャナー！次のブレイクアウト速報をお楽しみに。",
            "tts_de": "Bullish Coin Scanner. Bis zum nächsten Breakout-Alarm!",
            "tts_zh_tw": "B.C.S 牛市掃描器，我們下次突破見！",
        },
    ]

    durs = measured_durs if isinstance(measured_durs, dict) else {}
    segments = []
    tp_timings = {}
    sfx_schedule = [{"key": "bull_snort", "at": V2_BULL_SNORT_AT_SEC, "vol": 0.72}]

    cursor = 1.15  # 0~1s 썸네일 -> 1.05s 황소 콧김 직후 1.15s 오프닝 발화 시작
    phase_bounds = {"aiStart": 1.0}

    for item in raw_items:
        key = item["key"]
        est_dur = to_float(durs.get(key), _default_duration_estimate(item["tts_en"], "en"))

        if key == "hook":
            t0 = round(cursor, 2)
            t1 = round(t0 + max(est_dur, 6.2), 2)
            ai_end = round(max(4.8, min(t1 - 0.5, 5.2)), 2)
            phase_bounds["aiEnd"] = ai_end
            phase_bounds["profileStart"] = round(t1 + 0.45, 2)
            sfx_schedule.append({"key": "whoosh", "at": round(ai_end - 0.25, 2), "vol": 0.36})
            cursor = t1
        elif key == "profile":
            t0 = round(max(phase_bounds["profileStart"], cursor + 0.50), 2)
            t1 = round(t0 + max(est_dur, 9.5), 2)
            phase_bounds["zoneStart"] = round(t1 + 0.50, 2)
            cursor = t1
        elif key == "zone":
            t0 = round(max(phase_bounds["zoneStart"], cursor + 0.50), 2)
            t1 = round(t0 + max(est_dur, 8.5), 2)
            sfx_schedule.append({"key": "lock", "at": round(t0 + 0.3, 2), "vol": 0.42})
            cursor = t1
        elif key.startswith("tp"):
            tier = int(item["tier"])
            draw_start = round(cursor + 0.45, 2)
            arrived_at = round(draw_start + V2_ARROW_DRAW_SEC, 2)
            # 핵심 요구사항 #3: 화살표가 TP 목표선에 도달한 직후(arrived_at + 0.12s)부터 이유/% 카드 강조 + 음성 시작!
            t0 = round(arrived_at + 0.12, 2)
            t1 = round(t0 + max(est_dur, 7.2), 2)
            tp_timings[tier] = {
                "drawStart": draw_start,
                "arrivedAt": arrived_at,
                "voiceEnd": t1,
            }
            sfx_key = "tp1" if tier == 1 else ("tp2" if tier in (2, 4) else "tp3")
            sfx_schedule.append({"key": sfx_key, "at": round(arrived_at - 0.06, 2), "vol": 0.50})
            cursor = t1
        elif key == "summary":
            t0 = round(cursor + 0.55, 2)
            t1 = round(t0 + max(est_dur, 5.2), 2)
            phase_bounds["summaryStart"] = t0
            phase_bounds["snapshotAt"] = round(t0 + 0.35, 2)
            cursor = t1
        elif key == "teaser":
            t0 = round(cursor + 0.55, 2)
            t1 = round(t0 + max(est_dur, 5.8), 2)
            phase_bounds["teaserStart"] = t0
            sfx_schedule.append({"key": "tick", "at": round(t0, 2), "vol": 0.36})
            cursor = t1
        else:  # exit
            t0 = round(cursor + 0.50, 2)
            t1 = round(t0 + max(est_dur, 4.5), 2)
            phase_bounds["exitStart"] = t0
            cursor = t1

        seg_out = dict(item)
        seg_out["t0"] = t0
        seg_out["t1"] = t1
        segments.append(seg_out)

    # 최소 102.0s 보장 + 마지막 발화가 충분히 끝나도록 동적 확장 (#9)
    final_total = max(float(total_sec or V2_TOTAL_SEC), round(cursor + 1.4, 1), 102.0)

    chapters = [
        {"t": 0.0, "label_en": "AI Neural Telemetry & Max TP5 Distance"},
        {"t": round(phase_bounds["profileStart"], 1), "label_en": f"{base} Overview & Higher Timeframe"},
        {"t": round(phase_bounds["zoneStart"], 1), "label_en": "Detection Zone & Strategy Invalidation"},
        {"t": round(tp_timings[1]["drawStart"], 1), "label_en": "TP1-TP5 Arrival & Distance Breakdown"},
        {"t": round(phase_bounds["summaryStart"], 1), "label_en": "Full Map & Secret Reveal Teaser"},
    ]

    return {
        "total_sec": float(final_total),
        "bull_snort_at": V2_BULL_SNORT_AT_SEC,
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
        wait_lbl = "Awaiting arrow..." if is_en else "화살표 도달 대기..."
        tier_rows.append(
            f'<div class="tp-row" id="tp-row-{t_idx}">'
            f'<div class="tp-row-top"><span class="tp-badge {col_cls}">TP{t_idx}</span>'
            f'<span class="tp-px">{html.escape(lv["price_str"])}</span>'
            f'<span class="tp-pct {col_cls}" id="tp-pct-{t_idx}">+{lv["pct"]:.1f}%</span></div>'
            f'<div class="tp-exp" id="tp-exp-{t_idx}" data-reason="{html.escape(exp)}" data-wait="{html.escape(wait_lbl)}">{html.escape(exp)}</div></div>'
        )
    tier_html = "".join(tier_rows)
    wave_bars = "".join(f'<span class="wbar" style="height:{6 + (i % 5) * 2}px"></span>' for i in range(12))

    # v1 build_ai_intro_html 결과를 1450x956 좌측 차트 스테이지 크기에 정확히 맞춤
    intro_raw = build_ai_intro_html(
        f"${cfg_obj['base_coin']}USDT.P",
        f"MAX DIST TP5 +{tp5['pct']:.0f}%",
        is_profit=False,
        footer_stat=f"⚡ DETECTED {cfg_obj['entryStr']} · {BRAND_NAME} 10 AGENTS TELEMETRY",
    )
    intro_html = intro_raw.replace(
        f'id="ai-intro-cv" width="960" height="820"',
        f'id="ai-intro-cv" width="{V2_LEFT_W}" height="{V2_STAGE_H}"',
    )

    zone_leg = (
        'DETECTION &amp; <span style="color:#ef5350">INVALIDATION</span> · REF TP1-TP5'
        if is_en
        else '감지 &amp; <span style="color:#ef5350">무효화</span> · 참고 TP1~TP5'
    )
    kpi_init_title = "MAX DISTANCE FROM DETECTION · TP5" if is_en else "감지 후 최대 도달 거리 · TP5"
    entry_lbl = "Detected" if is_en else "감지가"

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
.right-col{{width:{V2_RIGHT_W}px;height:{VIDEO_H_16X9}px;display:flex;flex-direction:column;padding:12px 16px;gap:8px;background:linear-gradient(180deg,#081124 0%,#050915 100%)}}
.topbar{{height:{V2_TOP_H}px;padding:0 18px;display:flex;align-items:center;justify-content:space-between;background:#09142b;border-bottom:1px solid rgba(56,189,248,0.2)}}
.sym-main{{font-size:24px;font-weight:900;color:#fff;letter-spacing:0.4px}}
.tf-pill{{font-size:12px;font-weight:800;color:#38bdf8;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.38);padding:4px 11px;border-radius:999px}}
.tv-ohlc{{display:flex;gap:10px;font-size:12px;font-weight:800;color:#94a3b8}}
.tv-val-up{{color:#26a69a}}.tv-val-dn{{color:#ef5350}}
.chap-bar{{height:{V2_CHAP_H}px;background:#060c1d;display:flex;align-items:center;padding:0 18px;gap:12px;border-bottom:1px solid rgba(148,163,184,0.14)}}
.chap-track{{flex:1;height:6px;background:rgba(148,163,184,0.2);border-radius:999px;overflow:hidden}}
.chap-fill{{height:100%;width:0%;background:linear-gradient(90deg,#00e5ff,#00ff9d);border-radius:999px}}
.chap-lbl{{font-size:11.5px;font-weight:800;color:#67e8f9;min-width:255px}}
.chart-stage{{position:relative;width:{V2_LEFT_W}px;height:{V2_STAGE_H}px;background:#050814;overflow:hidden}}
#chart-el{{position:absolute;inset:4px 4px 4px 4px}}
.ma-legend{{position:absolute;top:10px;left:14px;z-index:8;display:flex;gap:12px;background:rgba(6,12,28,0.86);border:1px solid #24304a;border-radius:6px;padding:4px 10px;font-size:11.5px;font-weight:800}}
#zone-overlay{{position:absolute;inset:4px;pointer-events:none;z-index:6}}
.tv-zone-green{{position:absolute;background:rgba(16,185,129,0.10);border-top:1px dashed rgba(16,185,129,0.45)}}
.tv-zone-red{{position:absolute;background:rgba(239,68,68,0.13);border-bottom:1.5px dashed rgba(239,68,68,0.65)}}
#arrow-svg{{position:absolute;inset:4px;width:{V2_LEFT_W - 8}px;height:{V2_STAGE_H - 8}px;pointer-events:none;z-index:10;opacity:0}}
.tp-tag{{position:absolute;padding:4px 10px;border-radius:7px;font-size:12.5px;font-weight:900;color:#04101f;box-shadow:0 4px 14px rgba(0,0,0,0.45);opacity:0;white-space:nowrap;z-index:11}}
.tv-measure-box{{position:absolute;background:rgba(16,185,129,0.94);color:#fff;font-size:13.5px;font-weight:900;padding:5px 12px;border-radius:8px;border:1.5px solid #34d399;opacity:0;z-index:12;white-space:nowrap}}
.footbar{{height:{V2_FOOT_H}px;padding:0 18px;display:flex;align-items:center;justify-content:space-between;background:#060c1d;border-top:1px solid rgba(148,163,184,0.14);font-size:11.5px;color:#94a3b8}}

/* 우측 슬림 정보 패널 (470px) */
.kpi-card{{background:linear-gradient(135deg,#0d1b38,#091229);border:1.5px solid rgba(0,229,255,0.45);border-radius:12px;padding:10px 14px;flex-shrink:0}}
.kpi-title{{font-size:11.5px;font-weight:900;color:#67e8f9;letter-spacing:0.6px}}
.kpi-val{{font-size:44px;font-weight:950;color:#00ff9d;line-height:1.05;margin-top:2px}}
.kpi-sub{{font-size:11.5px;font-weight:700;color:#94a3b8;margin-top:2px}}
.profile-card{{background:rgba(15,23,42,0.88);border:1px solid rgba(148,163,184,0.22);border-radius:11px;padding:8px 12px;display:flex;gap:10px;align-items:center;flex-shrink:0}}
.coin-icon-img,.coin-icon-fallback{{width:38px;height:38px;border-radius:50%;object-fit:cover;flex-shrink:0;border:2px solid #00e5ff}}
.coin-icon-fallback{{display:flex;align-items:center;justify-content:center;font-weight:900;font-size:11px;color:#04101f;background:linear-gradient(135deg,#00e5ff,#00ff9d)}}
.prof-meta{{font-size:11px;font-weight:800;color:#93c5fd}}
.prof-sum{{font-size:10.5px;color:#cbd5e1;line-height:1.28;margin-top:2px}}

.tp-list{{display:flex;flex-direction:column;gap:5px;flex-shrink:0}}
.tp-row{{background:rgba(15,23,42,0.72);border:1px solid rgba(148,163,184,0.16);border-radius:9px;padding:6px 10px;transition:all 0.15s}}
.tp-row.waiting{{opacity:0.55}}
.tp-row.arrived{{opacity:1.0;border-color:rgba(56,189,248,0.45)}}
.tp-row.active{{opacity:1.0;border-color:#00ff9d;background:rgba(16,185,129,0.16);box-shadow:0 0 14px rgba(0,255,157,0.24)}}
.tp-row-top{{display:flex;justify-content:space-between;align-items:center;font-size:13.5px;font-weight:900}}
.tp-badge{{padding:2px 7px;border-radius:5px;font-size:11px;color:#04101f}}
.tp-col-1{{background:#4cc9f0;color:#4cc9f0}}.tp-col-2{{background:#38bdf8;color:#38bdf8}}.tp-col-3{{background:#00e5ff;color:#00e5ff}}.tp-col-4{{background:#ffd166;color:#ffd166}}.tp-col-5{{background:#00ff9d;color:#00ff9d}}
.tp-badge.tp-col-1,.tp-badge.tp-col-2,.tp-badge.tp-col-3,.tp-badge.tp-col-4,.tp-badge.tp-col-5{{color:#04101f}}
.tp-row-top .tp-pct{{background:transparent}}
.tp-px{{color:#f8fafc;font-size:13px}}
.tp-exp{{font-size:10.5px;color:#cbd5e1;margin-top:3px;line-height:1.28}}
.tp-row.active .tp-exp{{color:#ecfdf5;font-weight:700}}

/* 요구사항 #7: TP 아래 큰 AI 황소 + 그 아래 자막 박스 */
.bot-bull-panel{{display:flex;flex-direction:column;align-items:center;justify-content:center;background:rgba(9,18,38,0.92);border:1.5px solid rgba(0,229,255,0.34);border-radius:14px;padding:6px 10px 8px 10px;flex-shrink:0}}
.bot-bull-meta{{display:flex;align-items:center;justify-content:space-between;width:100%;padding:0 8px;margin-top:-4px}}
.wave-row{{display:flex;align-items:center;gap:4px;height:18px}}
.wbar{{width:3.5px;background:#00ff9d;border-radius:2px}}
.sub-card{{flex:1;min-height:132px;background:rgba(15,25,48,0.96);border:1.8px solid rgba(76,201,240,0.52);border-radius:14px;padding:12px 14px;display:flex;align-items:center;justify-content:center;text-align:center}}
.sub-box{{font-size:15.5px;font-weight:800;color:#ffffff;line-height:1.38;word-break:keep-all}}

{AI_INTRO_CSS}
#ai-intro,#ai-intro-cv{{width:{V2_LEFT_W}px;height:{V2_STAGE_H}px}}
</style></head><body>
<div class="left-col">
  <div class="topbar">
    <div style="display:flex;align-items:center;gap:12px">
      <span class="sym-main">{sym_lbl}</span>
      <span class="tf-pill">{tf_lbl}</span>
      <div class="tv-ohlc"><span>O <span id="oh-o">-</span></span><span>H <span id="oh-h">-</span></span><span>L <span id="oh-l">-</span></span><span>C <span id="oh-c">-</span></span></div>
    </div>
    <div style="display:flex;align-items:center;gap:14px">
      <span id="bar-time-lbl" style="font-size:11.5px;font-weight:800;color:#93c5fd">-</span>
      <div style="font-size:12px;font-weight:800;color:#94a3b8">{zone_leg}</div>
    </div>
  </div>
  <div class="chap-bar">
    <span class="chap-lbl" id="chap-lbl">CHAPTER 1 · AI NEURAL CORE</span>
    <div class="chap-track"><div class="chap-fill" id="chap-fill"></div></div>
    <span style="font-size:11.5px;font-weight:800;color:#94a3b8" id="clock-lbl">00:00 / 01:42</span>
  </div>
  <div class="chart-stage">
    <div id="chart-el"></div>
    <div class="ma-legend"><span style="color:#00e5ff">● MA(5) <span id="lg-m5">-</span></span><span style="color:#ffd166">● MA(9) <span id="lg-m9">-</span></span><span style="color:#2962ff">● MA(20) <span id="lg-m20">-</span></span></div>
    <div id="zone-overlay"></div>
    <svg id="arrow-svg" viewBox="0 0 {V2_LEFT_W - 8} {V2_STAGE_H - 8}">
      <defs><marker id="arr-hd" markerWidth="10" markerHeight="10" refX="7" refY="5" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#00ff9d"/></marker></defs>
      <path id="p1" fill="none" stroke="#4cc9f0" stroke-width="3.6" marker-end="url(#arr-hd)"/>
      <path id="p2" fill="none" stroke="#38bdf8" stroke-width="3.6" marker-end="url(#arr-hd)"/>
      <path id="p3" fill="none" stroke="#00e5ff" stroke-width="3.8" marker-end="url(#arr-hd)"/>
      <path id="p4" fill="none" stroke="#ffd166" stroke-width="4.0" marker-end="url(#arr-hd)"/>
      <path id="p5" fill="none" stroke="#00ff9d" stroke-width="4.4" marker-end="url(#arr-hd)"/>
    </svg>
    <div class="tv-tag" id="tag1" style="background:#4cc9f0">TP1 +{display_tps[0]['pct']:.1f}%</div>
    <div class="tv-tag" id="tag2" style="background:#38bdf8">TP2 +{display_tps[1]['pct']:.1f}%</div>
    <div class="tv-tag" id="tag3" style="background:#00e5ff">TP3 +{display_tps[2]['pct']:.1f}%</div>
    <div class="tv-tag" id="tag4" style="background:#ffd166">TP4 +{display_tps[3]['pct']:.1f}%</div>
    <div class="tv-tag" id="tag5" style="background:#00ff9d">TP5 +{display_tps[4]['pct']:.1f}%</div>
    <div class="tv-measure-box" id="measure-box">TP5 MAX +{tp5['pct']:.1f}% ({html.escape(tp5['price_str'])})</div>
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
    <div class="kpi-val" id="kpi-val">+{tp5['pct']:.1f}%</div>
    <div class="kpi-sub" id="kpi-sub">{html.escape(entry_lbl)} {html.escape(cfg_obj['entryStr'])} → {html.escape(tp5['price_str'])}</div>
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
    <canvas id="bot-bull-cv" width="496" height="448" style="width:248px;height:224px;display:block"></canvas>
    <div class="bot-bull-meta">
      <span id="bot-mode-tag" style="font-size:11px;font-weight:900;color:#00e5ff;border:1px solid #00e5ff;padding:2px 10px;border-radius:999px">SCANNING</span>
      <div class="wave-row">{wave_bars}</div>
    </div>
  </div>
  <div class="sub-card">
    <div class="sub-box" id="sub-box">{html.escape(cfg_obj['defaultSub'])}</div>
  </div>
</div>
<script>
const C = {json.dumps(cfg_obj, ensure_ascii=False)};
function invScale(y){{return y>C.highPiv?C.highPiv+(y-C.highPiv)/Math.max(C.upComp,1e-6):(y<C.lowPiv?C.lowPiv-(C.lowPiv-y)/Math.max(C.downComp,1e-6):y);}}
function fmtReal(val){{const p=invScale(val);if(p<=0)return '0.0000';return p>=1000?p.toLocaleString('en-US',{{minimumFractionDigits:2,maximumFractionDigits:2}}):p.toFixed(C.decimals);}}
const pf={{type:'custom',minMove:Math.pow(10,-C.decimals),formatter:fmtReal}};

const chart = LightweightCharts.createChart(document.getElementById('chart-el'), {{
  width: {V2_LEFT_W - 8}, height: {V2_STAGE_H - 8},
  layout: {{ background: {{ color: '#050814' }}, textColor: '#cbd5e1', fontSize: 12 }},
  grid: {{ vertLines: {{ color: 'rgba(56,189,248,0.08)' }}, horzLines: {{ color: 'rgba(56,189,248,0.08)' }} }},
  watermark: {{ visible: true, fontSize: 54, horzAlign: 'center', vertAlign: 'center', color: 'rgba(148,163,184,0.10)', text: '{WATERMARK_HANDLE}', fontStyle: 'bold' }},
  rightPriceScale: {{ borderColor: 'rgba(148,163,184,0.28)', autoScale: true, scaleMargins: {{ top: 0.08, bottom: 0.14 }}, entireTextOnly: true, ticksVisible: true, minimumWidth: 84 }},
  timeScale: {{ borderColor: 'rgba(148,163,184,0.32)', timeVisible: true, secondsVisible: false, rightOffset: 4, barSpacing: 11 }},
  localization: {{ locale: 'en-US', priceFormatter: fmtReal }}
}});
const cSeries = chart.addCandlestickSeries({{ upColor:'#10b981', downColor:'#ef4444', borderUpColor:'#10b981', borderDownColor:'#ef4444', wickUpColor:'#10b981', wickDownColor:'#ef4444', priceLineVisible:false, lastValueVisible:false, priceFormat:pf }});
if(C.candles.length > 0 && C.wsTail.length > 0){{
  chart.addLineSeries({{ color:'rgba(0,0,0,0)', lineWidth:1, priceLineVisible:false, lastValueVisible:false, crosshairMarkerVisible:false, priceFormat:pf }}).setData([{{time:C.candles[0].time,value:C.yBot}},{{time:C.wsTail[C.wsTail.length-1].time,value:C.yTop}}]);
}}
const ma5S = chart.addLineSeries({{ color:'#00e5ff', lineWidth:1.8, priceLineVisible:false, lastValueVisible:false, priceFormat:pf }});
const ma9S = chart.addLineSeries({{ color:'#ffd166', lineWidth:1.8, priceLineVisible:false, lastValueVisible:false, priceFormat:pf }});
const ma20S = chart.addLineSeries({{ color:'#2962ff', lineWidth:2.2, priceLineVisible:false, lastValueVisible:false, priceFormat:pf }});
const vSeries = chart.addHistogramSeries({{ priceFormat:{{type:'volume'}}, priceScaleId:'vol_s', priceLineVisible:false, lastValueVisible:false }});
chart.priceScale('vol_s').applyOptions({{ scaleMargins:{{top:0.86,bottom:0.0}} }});
cSeries.createPriceLine({{ price: C.entryY, color:'#38bdf8', lineWidth:2, lineStyle:0, axisLabelVisible:true, title:'DETECT' }});
cSeries.createPriceLine({{ price: C.slY, color:'#ef4444', lineWidth:2, lineStyle:2, axisLabelVisible:true, title:'SL' }});
C.tps.forEach((tp, idx)=>{{
  const cols = ['#4cc9f0','#38bdf8','#00e5ff','#ffd166','#00ff9d'];
  cSeries.createPriceLine({{ price: tp.yScaled, color: cols[idx], lineWidth: idx>=3?2:1.5, lineStyle:2, axisLabelVisible:true, title: 'TP'+(idx+1) }});
}});
cSeries.setData(C.candles.concat(C.wsTail));
chart.timeScale().fitContent();
{get_bull_3d_js()}
{get_ai_intro_js()}

const elOhO=document.getElementById('oh-o'), elOhH=document.getElementById('oh-h'), elOhL=document.getElementById('oh-l'), elOhC=document.getElementById('oh-c');
const elBarTime=document.getElementById('bar-time-lbl'), elM5=document.getElementById('lg-m5'), elM9=document.getElementById('lg-m9'), elM20=document.getElementById('lg-m20');

function updateZones(showTopY){{
  const zOv = document.getElementById('zone-overlay');
  if(!zOv) return;
  zOv.innerHTML='';
  const y0 = cSeries.priceToCoordinate(C.entryY);
  const yTop = cSeries.priceToCoordinate(showTopY);
  const ySl = cSeries.priceToCoordinate(C.slY);
  if(y0!==null && yTop!==null && y0>yTop+4){{
    const d=document.createElement('div'); d.className='tv-zone-green';
    d.style.left='16px'; d.style.right='92px'; d.style.top=yTop.toFixed(1)+'px'; d.style.height=(y0-yTop).toFixed(1)+'px';
    zOv.appendChild(d);
  }}
  if(y0!==null && ySl!==null && ySl>y0+4){{
    const r=document.createElement('div'); r.className='tv-zone-red';
    r.style.left='16px'; r.style.right='92px'; r.style.top=y0.toFixed(1)+'px'; r.style.height=(ySl-y0).toFixed(1)+'px';
    zOv.appendChild(r);
  }}
}}

function drawArrows(t){{
  const svg = document.getElementById('arrow-svg');
  const timings = C.tpTimings;
  const firstStart = timings['1'] ? timings['1'].drawStart : 36.0;
  svg.style.opacity = t >= firstStart ? '1' : '0';
  const y0 = cSeries.priceToCoordinate(C.entryY) || 640;
  const psW = (chart.priceScale('right') && chart.priceScale('right').width) ? chart.priceScale('right').width() : 84;
  const plotRight = Math.max(620, {V2_LEFT_W - 8} - (psW || 84) - 10);
  let x0 = (C.candles.length > 0) ? chart.timeScale().timeToCoordinate(C.candles[C.candles.length-1].time) : null;
  if(x0===null || !isFinite(x0)) x0 = plotRight * 0.62;

  let activeTier = 0;
  let activeArrived = false;
  for(let i=1;i<=5;i++){{
    const tm = timings[String(i)];
    if(!tm) continue;
    const pEl = document.getElementById('p'+i);
    const tEl = document.getElementById('tag'+i);
    const yt = cSeries.priceToCoordinate(C.tps[i-1].yScaled) || (y0 - i*95);
    const xt = Math.min(plotRight - 40, x0 + 55 + i * 62);
    const d = 'M '+x0.toFixed(1)+' '+y0.toFixed(1)+' Q '+(x0+(xt-x0)*0.52).toFixed(1)+' '+(y0-(y0-yt)*0.24).toFixed(1)+' '+xt.toFixed(1)+' '+yt.toFixed(1);
    pEl.setAttribute('d', d);
    const len = Math.max(1, pEl.getTotalLength());
    pEl.style.strokeDasharray = len.toFixed(1);

    if(t < tm.drawStart){{
      pEl.style.opacity = '0';
      tEl.style.opacity = '0';
    }} else {{
      activeTier = i;
      const drawDur = Math.max(0.4, tm.arrivedAt - tm.drawStart);
      const frac = Math.min(1.0, (t - tm.drawStart) / drawDur);
      const ease = 1 - Math.pow(1 - frac, 2.2);
      pEl.style.opacity = (t >= tm.arrivedAt && i < 5 && timings[String(i+1)] && t >= timings[String(i+1)].drawStart) ? '0.45' : '1';
      pEl.style.strokeDashoffset = (len * (1.0 - ease)).toFixed(1);
      pEl.setAttribute('marker-end', frac >= 0.90 ? 'url(#arr-hd)' : 'none');
      tEl.style.left = Math.min(plotRight - 105, xt + 8).toFixed(1) + 'px';
      tEl.style.top = Math.max(20, Math.min({V2_STAGE_H - 56}, yt - 14)).toFixed(1) + 'px';
      tEl.style.opacity = frac >= 0.90 ? '1' : '0';
      if(t >= tm.arrivedAt) activeArrived = true;
    }}
  }}
  const mb = document.getElementById('measure-box');
  if(timings['5'] && t >= timings['5'].arrivedAt){{
    const y5 = cSeries.priceToCoordinate(C.tps[4].yScaled) || 90;
    mb.style.left = Math.max(plotRight - 360, x0 + 180).toFixed(1) + 'px';
    mb.style.top = Math.max(20, y5 - 42).toFixed(1) + 'px';
    mb.style.opacity = '1';
  }} else {{ mb.style.opacity = '0'; }}
  return {{ activeTier, activeArrived }};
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
  const profStart = pb.profileStart || 8.0;
  const zoneStart = pb.zoneStart || 20.0;
  const tp1Start = C.tpTimings['1'] ? C.tpTimings['1'].drawStart : 32.0;

  let showBarCount = C.candles.length;
  if(t >= profStart && t < zoneStart){{
    const u = (t - profStart) / Math.max(1.0, zoneStart - profStart);
    showBarCount = Math.max(18, Math.floor(C.candles.length * (0.42 + 0.36 * u)));
  }} else if(t >= zoneStart && t < tp1Start){{
    const u = (t - zoneStart) / Math.max(1.0, tp1Start - zoneStart);
    showBarCount = Math.max(24, Math.min(C.candles.length, Math.floor(C.candles.length * (0.78 + 0.22 * u))));
  }}
  const dispC = [];
  for(let i=0; i<showBarCount; i++) dispC.push(C.candles[i]);
  for(let i=showBarCount; i<C.candles.length; i++) dispC.push({{ time: C.candles[i].time }});
  for(let i=0; i<C.wsTail.length; i++) dispC.push(C.wsTail[i]);
  cSeries.setData(dispC);
  vSeries.setData(C.vol.slice(0, showBarCount));
  ma5S.setData(C.ma5.slice(0, showBarCount).filter(Boolean));
  ma9S.setData(C.ma9.slice(0, showBarCount).filter(Boolean));
  ma20S.setData(C.ma20.slice(0, showBarCount).filter(Boolean));

  const lastIdx = Math.max(0, showBarCount - 1);
  if(C.candles.length > 0){{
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
    cSeries.setMarkers(showBarCount >= C.candles.length ? [{{ time: C.candles[C.candles.length-1].time, position:'belowBar', color:'#00e676', shape:'arrowUp', text:'DETECT', size:2 }}] : []);
  }}

  const arrState = drawArrows(t);
  const zoomTopY = (arrState.activeTier >= 4) ? C.tps[4].yScaled : ((arrState.activeTier >= 1) ? C.tps[2].yScaled : C.tps[0].yScaled);
  updateZones(zoomTopY);

  // 요구사항 #3: 화살표가 TPk에 도달(arrivedAt)한 이후 해당 TPk의 구체적 이유 + % 강조!
  const beforeTpPhase = t < tp1Start;
  for(let k=1; k<=5; k++){{
    const row = document.getElementById('tp-row-'+k);
    const expEl = document.getElementById('tp-exp-'+k);
    const pctEl = document.getElementById('tp-pct-'+k);
    const tm = C.tpTimings[String(k)];
    const isArr = tm ? (t >= tm.arrivedAt) : false;
    const isCurrent = (arrState.activeTier === k && isArr) || (t >= (pb.summaryStart || 84.0) && t < (pb.teaserStart || 92.0));
    if(row){{
      row.classList.toggle('active', isCurrent);
      row.classList.toggle('arrived', isArr && !isCurrent);
      row.classList.toggle('waiting', !beforeTpPhase && !isArr && t >= 1.0);
    }}
    if(expEl){{
      const showReason = (t < 1.0) || beforeTpPhase || isArr;
      expEl.textContent = showReason ? expEl.dataset.reason : expEl.dataset.wait;
    }}
    if(pctEl){{
      pctEl.style.opacity = ((t < 1.0) || beforeTpPhase || isArr) ? '1' : '0.35';
    }}
  }}

  const chapEl = document.getElementById('chap-lbl');
  if(t < profStart) chapEl.textContent = 'CHAPTER 1 · AI NEURAL ENGINE';
  else if(t < zoneStart) chapEl.textContent = 'CHAPTER 2 · COIN TELEMETRY & HTF';
  else if(t < tp1Start) chapEl.textContent = 'CHAPTER 3 · ZONE & INVALIDATION';
  else if(t < (pb.summaryStart || 84.0)) chapEl.textContent = 'CHAPTER 4 · TP' + Math.max(1, arrState.activeTier) + ' DISTANCE & REASON';
  else if(t < (pb.exitStart || 96.0)) chapEl.textContent = 'CHAPTER 5 · MAP SUMMARY & TEASER';
  else chapEl.textContent = 'CHAPTER 6 · B.C.S OUTRO';

  // 요구사항 #4: 우측 상단 % = "감지 후 도달 거리" (Distance from Detection)
  const kpiT = document.getElementById('kpi-title'), kpiV = document.getElementById('kpi-val'), kpiS = document.getElementById('kpi-sub');
  if(arrState.activeTier >= 1 && arrState.activeArrived){{
    const lv = C.tps[arrState.activeTier - 1];
    kpiT.textContent = C.isEn ? ('DISTANCE FROM DETECTION · TP' + arrState.activeTier) : ('감지 후 도달 거리 · TP' + arrState.activeTier);
    kpiV.textContent = '+' + lv.pct.toFixed(1) + '%';
    kpiS.textContent = (C.isEn ? 'Detected ' : '감지가 ') + C.entryStr + ' → ' + lv.price_str;
  }} else if(arrState.activeTier >= 1 && !arrState.activeArrived){{
    const prevIdx = Math.max(0, arrState.activeTier - 2);
    const lv = arrState.activeTier === 1 ? null : C.tps[prevIdx];
    kpiT.textContent = C.isEn ? ('TRACKING TO TP' + arrState.activeTier + '...') : ('TP' + arrState.activeTier + ' 도달 경로 추적 중...');
    kpiV.textContent = lv ? ('+' + lv.pct.toFixed(1) + '%') : C.entryStr;
    kpiS.textContent = (C.isEn ? 'Detected ' : '감지가 ') + C.entryStr + ' → ' + C.tps[arrState.activeTier - 1].price_str;
  }} else if(t < profStart){{
    kpiT.textContent = C.isEn ? 'MAX DISTANCE FROM DETECTION · TP5' : '감지 후 최대 도달 거리 · TP5';
    kpiV.textContent = '+' + C.tps[4].pct.toFixed(1) + '%';
    kpiS.textContent = (C.isEn ? 'Detected ' : '감지가 ') + C.entryStr + ' → ' + C.tps[4].price_str;
  }} else {{
    kpiT.textContent = C.isEn ? 'DETECTION BASELINE' : '감지 기준 구간';
    kpiV.textContent = C.entryStr;
    kpiS.textContent = 'SL ' + C.slStr;
  }}

  let subTxt = C.defaultSub;
  for(const sg of C.segs){{
    if(t >= sg.t0 && t <= sg.t1){{ subTxt = sg.sub; break; }}
  }}
  document.getElementById('sub-box').textContent = subTxt;

  let bMode = 'scan', bTag = 'SCANNING', bCol = '#00e5ff';
  if(t >= 1.0 && t < (pb.aiEnd || 5.0)){{ bMode = 'bullish'; bTag = 'AI CORE LIVE'; bCol = '#00ff9d'; }}
  else if(t >= zoneStart && t < tp1Start){{ bMode = 'spotted'; bTag = 'ZONE LOCKED'; bCol = '#38bdf8'; }}
  else if(arrState.activeTier >= 1 && t < (pb.summaryStart || 84.0)){{
    bMode = arrState.activeArrived ? (arrState.activeTier >= 3 ? 'dollar' : 'bullish') : 'happy';
    bTag = 'TP' + arrState.activeTier + (arrState.activeArrived ? ' ARRIVED ✓' : ' TARGETING');
    bCol = arrState.activeTier >= 4 ? '#ffd166' : '#00ff9d';
  }}
  else if(t >= (pb.teaserStart || 90.0) && t < (pb.exitStart || 96.0)){{ bMode = 'star'; bTag = 'SECRET KEY ★'; bCol = '#ffd166'; }}
  else if(t >= (pb.exitStart || 96.0)){{ bMode = 'wink'; bTag = 'B.C.S ;)'; bCol = '#38bdf8'; }}

  renderAIIntroOverlay(t, pb.aiStart || 1.0, pb.aiEnd || 5.0);
  window.renderCyberBull3D('bot-bull-cv', t, bMode, {{ phase: 0.0, showRing: true, steamBoost: (t>=1.0 && t<(pb.aiEnd||5.0)) }});
  const tagEl = document.getElementById('bot-mode-tag');
  tagEl.textContent = bTag; tagEl.style.color = bCol; tagEl.style.borderColor = bCol;
  const speaking = C.segs.some(sg => t >= sg.t0 && t <= sg.t1);
  document.querySelectorAll('.wbar').forEach((bar, i)=>{{
    bar.style.height = (speaking ? (6 + Math.abs(Math.sin(t*14+i))*12) : (4 + Math.abs(Math.sin(t*2.5+i))*3)).toFixed(1) + 'px';
  }});
}};

requestAnimationFrame(()=>requestAnimationFrame(()=>{{
  window.__renderFrame(0);
  window.__V2_READY = true;
}}));
</script></body></html>"""
    return html_doc


def generate_signal_chart_video_bytes_v2(res, lang="en", out_root=".", allow_synthetic_candles=False):
    """
    1920x1080 16:9 (>=102s, 무중첩·무가속) TP1~TP5 확장 저항 포착 영상 생성기.
    - Before 스냅샷 PNG + 다국어 확장용 오디오 레시피 JSON 동시 저장.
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

    df, tf_str = _load_signal_chart_df(symbol, is_long)
    if (df is None or df.empty or len(df) < 20) and allow_synthetic_candles:
        rows = []
        base_t = (ts_tag - 96 * 3600) * 1000
        px_cur = orig_price * 0.92
        for i in range(96):
            nxt = px_cur * (1.0 + 0.0008 + (0.0014 if i % 3 == 0 else -0.0006))
            rows.append({"timestamp": base_t + i * 3600000, "open": px_cur, "high": max(px_cur, nxt) * 1.005, "low": min(px_cur, nxt) * 0.995, "close": nxt, "volume": 1000.0 + i * 25})
            px_cur = nxt
        df = pd.DataFrame(rows)
        df["ma5"] = df["close"].rolling(5, min_periods=1).mean()
        df["ma9"] = df["close"].rolling(9, min_periods=1).mean()
        df["ma20"] = df["close"].rolling(20, min_periods=1).mean()
        tf_str = "60"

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

    df_1h = df if str(tf_str) == "60" else fetch_exact_bybit_klines(symbol, "60", limit=120, min_rows=10)
    df_1d = fetch_exact_bybit_klines(symbol, "D", limit=90, min_rows=10)
    display_tps = build_display_tp5_levels(res_eff, df_1h=df_1h, df_1d=df_1d)

    sl_pct = int(round(to_float(res_eff.get("sl_pct"), LONGTERM_SL_PCT if is_long else FIXED_SL_PCT)))
    sl_price = to_float(res_eff.get("stop_price"), live_price * (1.0 - sl_pct / 100.0))
    if sl_price <= 0 or sl_price >= live_price:
        sl_price = round(live_price * (1.0 - sl_pct / 100.0), 6)
    res_eff["stop_price"] = sl_price

    # 1) 무가속(atempo=None) 1차 음성 합성으로 각 세그먼트 실제 길이 실측 -> 겹침/빠른배속 원천 제거!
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
            ok_v, dur_v, _ = synth_bull_voice_v2(txt, mp3_p, lang=voice_lang, max_slot_sec=None)
            if ok_v and dur_v > 0:
                measured_durs[sg["key"]] = dur_v
                raw_seg_mp3s[sg["key"]] = mp3_p

        narration_spec = _build_v2_signal_narration_spec(
            res_eff, coin_meta, display_tps, total_sec=V2_TOTAL_SEC, measured_durs=measured_durs
        )
        total_sec = narration_spec["total_sec"]
        assert total_sec >= 100.0

        # 2) v1 호환 비선형 상/하단 압축 스케일링 -> 1H/12H 캔들이 찌그러지지 않고 또렷하게 표시 (#1)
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
        step_sec = {"720": 43200, "240": 14400, "60": 3600, "15": 900}.get(str(tf_str), 43200 if is_long else 3600)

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

        ws_tail = [{"time": candles_js[-1]["time"] + (i * step_sec)} for i in range(1, 32)]
        y_bot_bound = min(_fwd(sl_price), _fwd(candle_min_low)) - core_span * 0.08
        y_top_bound = _fwd(tp5_p) + core_span * 0.10

        decimals = 6 if live_price < 0.01 else (5 if live_price < 1 else (4 if live_price < 10 else (3 if live_price < 1000 else 2)))
        tf_name = {"720": "12H", "240": "4H", "60": "1H", "15": "15m"}.get(str(tf_str), "1H")

        segs_ui = [
            {"t0": sg["t0"], "t1": sg["t1"], "sub": sg["sub_en"] if is_en else sg["sub_ko_jp"]}
            for sg in narration_spec["segments"]
        ]

        # 요구사항 #5: 기존 v1 AI 화면과 동일하게 각 종목 10종 수치를 좌측 스테이지 크기에 맞춰 배치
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
            "yBot": y_bot_bound,
            "yTop": y_top_bound,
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
            "defaultSub": f"${base} · TP1-TP5 DISTANCE FROM DETECTION",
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
                "bull_snort_at": V2_BULL_SNORT_AT_SEC,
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
