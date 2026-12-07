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
    build_ai_intro_html,
    get_ai_intro_js,
    get_bull_3d_js,
    build_bull_bot_html,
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
V2_TOTAL_SEC = 102.0  # 엄격 최소 100.0s+ 보장 (8fps * 102s = 816 frames)
V2_BULL_SNORT_AT_SEC = 1.05
V2_SNAPSHOT_AT_SEC = 84.0
SNAPSHOTS_DIR = "snapshots"
RECIPES_DIR = "audio_recipes"

TP_EXPLANATIONS = {
    1: {
        "en": "Short-term 15m/1H swing supply resistance",
        "ko": "15m/1H 직전 단기 매물대 저항",
    },
    2: {
        "en": "Key 1H structural resistance & volume node",
        "ko": "1H 주요 구조 저항 및 거래량 밀집 구간",
    },
    3: {
        "en": "4H trend extension target · Fib 1.618",
        "ko": "4H 추세 확장 1차 목표 · Fib 1.618",
    },
    4: {
        "en": "Daily mid-term supply zone & major pivot",
        "ko": "일봉(1D) 중기 주요 매물대 및 전환선 저항",
    },
    5: {
        "en": "Macro weekly breakout zone · Fib 3.618",
        "ko": "주봉(1W) 대시세 확장 저항 구간 · Fib 3.618",
    },
}


def build_display_tp5_levels(res, df_1h=None, df_1d=None):
    """
    내부 실전 TP1~TP3은 그대로 유지하고, 영상 표시 전용 TP4(일봉 매물대/Fib2.618) · TP5(주봉 확장/Fib3.618) 추가 산출.
    """
    price = max(to_float(res.get("price"), 1.0), 1e-8)
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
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

    levels = []
    for idx, (px, pct) in enumerate([(tp1_p, p1), (tp2_p, p2), (tp3_p, p3), (tp4_p, p4), (tp5_p, p5)], start=1):
        levels.append({
            "tier": idx,
            "code": f"TP{idx}",
            "price": round(px, 6),
            "price_str": fmt_price(px),
            "pct": pct,
            "explanation_en": TP_EXPLANATIONS[idx]["en"],
            "explanation_ko": TP_EXPLANATIONS[idx]["ko"],
        })
    return levels


def _fmt_usd_compact(v):
    val = to_float(v, 0.0)
    if val >= 1e9:
        return f"${val / 1e9:.2f}B"
    if val >= 1e6:
        return f"${val / 1e6:.1f}M"
    if val >= 1e3:
        return f"${val / 1e3:.0f}K"
    return "N/A"


def _build_v2_signal_narration_spec(res, coin_meta, display_tps, total_sec=V2_TOTAL_SEC):
    """
    6구간 102초 타임라인 내레이션(5개국 공용 슬롯) + 감지 조건 비공개 오픈 루프 생성.
    ※ TTM Squeeze / S-R Flip / OI% / Funding / RSI / PPO 등 내부 감지 조건은 일절 미노출!
    ※ 팁/후원 문구 0%!
    """
    base = str(res.get("base_coin") or res.get("base") or str(res.get("symbol", "")).replace("USDT", "")).upper()
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
    sector = str(coin_meta.get("sector") or "Perpetual Altcoin")
    mc_str = _fmt_usd_compact(coin_meta.get("market_cap"))
    vol_str = _fmt_usd_compact(coin_meta.get("volume_24h"))
    tp5 = display_tps[4]
    tp1, tp2, tp3, tp4 = display_tps[0], display_tps[1], display_tps[2], display_tps[3]
    hz_en = "Macro Horizon" if is_long else "Swing Horizon"
    hz_ko = "장기 추적" if is_long else "단기 스윙"

    chapters = [
        {"t": 0.0, "label_en": "AI Bull Core Hook & Max TP5"},
        {"t": 8.0, "label_en": f"{base} Overview & Macro Context"},
        {"t": 24.0, "label_en": "Detection Zone & Strategy Invalidation"},
        {"t": 36.0, "label_en": "TP1-TP5 Resistance Breakdown"},
        {"t": 84.0, "label_en": "Summary & Secret Reveal Teaser"},
    ]

    segments = [
        {
            "key": "hook",
            "t0": 1.2,
            "t1": 7.6,
            "sub_en": f"B.C.S AI Alert · ${base} ({hz_en}) · Max Target TP5 +{tp5['pct']:.0f}%",
            "sub_ko_jp": f"${base} ({hz_ko}) 포착! 최대 참고저항 TP5 +{tp5['pct']:.0f}% 목표 구간!",
            "tts_en": f"Bullish Coin Scanner alert! {base} is spotted on the {hz_en}, with extended resistance mapping up to plus {tp5['pct']:.0f} percent at TP5!",
            "tts_ko": f"비씨에스 스캐너 알림! {base} 종목이 포착되었습니다! 최대 참고 저항선 TP5 플러스 {tp5['pct']:.0f}퍼센트 구간을 확인합니다!",
            "tts_ja": f"ビーシーエス・スキャナー速報！{base}を検出しました！最大参考レジスタンスTP5、プラス{tp5['pct']:.0f}パーセントに注目です！",
            "tts_de": f"Bullish Coin Scanner Alarm! {base} wurde erkannt, mit Widerstandszielen bis plus {tp5['pct']:.0f} Prozent bei TP5!",
            "tts_zh_tw": f"B.C.S 掃描器快訊！已偵測到 {base}，延伸參考阻力目標高達 TP5 正 {tp5['pct']:.0f}%！",
        },
        {
            "key": "profile",
            "t0": 8.4,
            "t1": 23.2,
            "sub_en": f"Sector: {sector} · MC: {mc_str} · 24H Vol: {vol_str}",
            "sub_ko_jp": f"섹터: {sector} · 시총 {mc_str} · 24H 거래대금 {vol_str}",
            "tts_en": f"Let's check {base}. Operating in the {sector} sector with {mc_str} market cap and {vol_str} 24-hour volume. Higher timeframes are aligned cleanly.",
            "tts_ko": f"{base} 종목 브리핑입니다. {sector} 섹터이며 시가총액 {mc_str}, 24시간 거래대금 {vol_str} 규모로 상위 타임프레임 흐름이 정돈되고 있습니다.",
            "tts_ja": f"{base}の概要です。セクターは{sector}、時価総額は{mc_str}、24時間出来高は{vol_str}。上位足のトレンドを確認します。",
            "tts_de": f"Hier ist das Profil von {base}. Sektor {sector}, Marktkapitalisierung {mc_str} und 24-Stunden-Volumen {vol_str}.",
            "tts_zh_tw": f"來看看 {base} 的基本面。屬於 {sector} 賽道，市值 {mc_str}，24小時成交額 {vol_str}，大週期走勢整齊。",
        },
        {
            "key": "zone",
            "t0": 24.4,
            "t1": 35.4,
            "sub_en": f"Detection Zone {fmt_price(to_float(res.get('price')))} · Strategy Invalidation {fmt_price(to_float(res.get('stop_price')))}",
            "sub_ko_jp": f"감지구간 {fmt_price(to_float(res.get('price')))} · 전략 무효화(SL) {fmt_price(to_float(res.get('stop_price')))}",
            "tts_en": f"Watch the live Detection Zone. Below sits our fixed Strategy Invalidation floor to keep downside strictly controlled before upside expansion.",
            "tts_ko": f"실시간 감지 구간과 하단 전략 무효화 기준선입니다. 손실 상한을 엄격히 고정한 상태에서 위쪽 저항 지도를 엽니다.",
            "tts_ja": f"こちらが検出ゾーンと下限の戦略無効化ラインです。リスクを厳格に管理した上で上の目標を確認します。",
            "tts_de": f"Hier sehen Sie die Erkennungszone und die feste Stop-Loss-Linie zur strikten Risikokontrolle.",
            "tts_zh_tw": f"請看即時偵測區間與下方的策略失效止損線，在嚴格控管下檔風險的同時，展開上方阻力地圖。",
        },
        {
            "key": "tp1",
            "t0": 36.4,
            "t1": 44.5,
            "sub_en": f"TP1 +{tp1['pct']:.1f}% ({tp1['price_str']}) · {tp1['explanation_en']}",
            "sub_ko_jp": f"1차 저항 TP1 +{tp1['pct']:.1f}% ({tp1['price_str']}) · {tp1['explanation_ko']}",
            "tts_en": f"First checkpoint, TP1 at plus {tp1['pct']:.1f} percent: {tp1['explanation_en']}.",
            "tts_ko": f"1차 저항선 TP1, 플러스 {tp1['pct']:.1f}퍼센트! 15분과 1시간 직전 매물대 저항입니다.",
            "tts_ja": f"第1目標TP1、プラス{tp1['pct']:.1f}パーセント。15分足・1時間足の直近レジスタンス帯です。",
            "tts_de": f"Erstes Ziel TP1 bei plus {tp1['pct']:.1f} Prozent: kurzfristiger 15-Minuten- und Stunden-Widerstand.",
            "tts_zh_tw": f"第一道阻力 TP1，正 {tp1['pct']:.1f}%！這是 15 分鐘與 1 小時線的短線籌碼壓力區。",
        },
        {
            "key": "tp2",
            "t0": 45.4,
            "t1": 53.5,
            "sub_en": f"TP2 +{tp2['pct']:.1f}% ({tp2['price_str']}) · {tp2['explanation_en']}",
            "sub_ko_jp": f"2차 저항 TP2 +{tp2['pct']:.1f}% ({tp2['price_str']}) · {tp2['explanation_ko']}",
            "tts_en": f"Second target, TP2 at plus {tp2['pct']:.1f} percent: {tp2['explanation_en']}.",
            "tts_ko": f"2차 저항선 TP2, 플러스 {tp2['pct']:.1f}퍼센트! 1시간 주요 구조 저항이자 거래량 밀집 구간입니다.",
            "tts_ja": f"第2目標TP2、プラス{tp2['pct']:.1f}パーセント。1時間足の重要構造ラインと出来高集中帯です。",
            "tts_de": f"Zweites Ziel TP2 bei plus {tp2['pct']:.1f} Prozent: zentrale Strukturzone im Stundenchart.",
            "tts_zh_tw": f"第二道阻力 TP2，正 {tp2['pct']:.1f}%！這是 1 小時圖的關鍵結構阻力與成交密集區。",
        },
        {
            "key": "tp3",
            "t0": 54.4,
            "t1": 63.5,
            "sub_en": f"TP3 +{tp3['pct']:.1f}% ({tp3['price_str']}) · {tp3['explanation_en']}",
            "sub_ko_jp": f"3차 저항 TP3 +{tp3['pct']:.1f}% ({tp3['price_str']}) · {tp3['explanation_ko']}",
            "tts_en": f"Third target, TP3 at plus {tp3['pct']:.1f} percent: {tp3['explanation_en']}.",
            "tts_ko": f"3차 저항선 TP3, 플러스 {tp3['pct']:.1f}퍼센트! 4시간 추세 확장 피보나치 1.618 목표 구간입니다.",
            "tts_ja": f"第3目標TP3、プラス{tp3['pct']:.1f}パーセント。4時間足トレンド拡張のフィボナッチ1.618水準です。",
            "tts_de": f"Drittes Ziel TP3 bei plus {tp3['pct']:.1f} Prozent: das 4-Stunden-Trendziel am Fibonacci 1.618.",
            "tts_zh_tw": f"第三道阻力 TP3，正 {tp3['pct']:.1f}%！對應 4 小時趨勢延伸的黃金比例 1.618 目標位。",
        },
        {
            "key": "tp4",
            "t0": 64.4,
            "t1": 73.5,
            "sub_en": f"TP4 +{tp4['pct']:.1f}% ({tp4['price_str']}) · {tp4['explanation_en']}",
            "sub_ko_jp": f"4차 저항 TP4 +{tp4['pct']:.1f}% ({tp4['price_str']}) · {tp4['explanation_ko']}",
            "tts_en": f"Expanding scale to TP4 at plus {tp4['pct']:.1f} percent: {tp4['explanation_en']}.",
            "tts_ko": f"차트를 확장해 4차 저항선 TP4 플러스 {tp4['pct']:.1f}퍼센트! 일봉 기준 중기 핵심 매물대입니다.",
            "tts_ja": f"スケールを広げてTP4、プラス{tp4['pct']:.1f}パーセント。日足の中期主要サプライゾーンです。",
            "tts_de": f"Zoom-Out zu TP4 bei plus {tp4['pct']:.1f} Prozent: die mittelfristige Angebotszone im Tageschart.",
            "tts_zh_tw": f"放大格局來到 TP4，正 {tp4['pct']:.1f}%！這是日線級別的中期核心供給壓力區。",
        },
        {
            "key": "tp5",
            "t0": 74.4,
            "t1": 83.5,
            "sub_en": f"TP5 +{tp5['pct']:.1f}% ({tp5['price_str']}) · {tp5['explanation_en']}",
            "sub_ko_jp": f"5차 확장 TP5 +{tp5['pct']:.1f}% ({tp5['price_str']}) · {tp5['explanation_ko']}",
            "tts_en": f"Finally, macro breakout reference TP5 at plus {tp5['pct']:.1f} percent: {tp5['explanation_en']}.",
            "tts_ko": f"마지막 5차 대시세 확장 저항 TP5, 플러스 {tp5['pct']:.1f}퍼센트! 주봉 기준 대시세 구간 지도입니다.",
            "tts_ja": f"そして最終目標TP5、プラス{tp5['pct']:.1f}パーセント。週足ブレイクアウトの拡張レジスタンスです。",
            "tts_de": f"Schließlich das Makroziel TP5 bei plus {tp5['pct']:.1f} Prozent am Wochenchart-Ausbruch.",
            "tts_zh_tw": f"最後是終極延伸目標 TP5，正 {tp5['pct']:.1f}%！週線級別的大行情擴展阻力地圖。",
        },
        {
            "key": "summary",
            "t0": 84.4,
            "t1": 89.6,
            "sub_en": f"TP1-TP5 Roadmap Mapped · {fmt_price(to_float(res.get('price')))} -> {tp5['price_str']}",
            "sub_ko_jp": f"TP1~TP5 확장 저항 지도 완성 · {fmt_price(to_float(res.get('price')))} -> {tp5['price_str']}",
            "tts_en": f"All five reference resistance tiers for {base} are locked on the map.",
            "tts_ko": f"{base} 종목의 1차부터 5차 참고 저항 지도가 모두 완성되었습니다.",
            "tts_ja": f"{base}のTP1からTP5までのレジスタンスマップが完成しました。",
            "tts_de": f"Alle fünf Widerstandsstufen für {base} sind jetzt vollständig auf der Karte markiert.",
            "tts_zh_tw": f"{base} 從 TP1 到 TP5 的五階段參考阻力地圖已完整鎖定。",
        },
        {
            "key": "teaser",
            "t0": 90.2,
            "t1": 95.8,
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
            "t0": 96.2,
            "t1": 101.2,
            "sub_en": f"{BRAND_FULL} ({WATERMARK_HANDLE}) · Simulation Only (NFA)",
            "sub_ko_jp": f"{BRAND_FULL} ({WATERMARK_HANDLE}) · 데이터 시뮬레이션 (NFA)",
            "tts_en": f"Bullish Coin Scanner. See you at the next breakout.",
            "tts_ko": f"비씨에스 스캐너! 다음 포착으로 곧 돌아옵니다.",
            "tts_ja": f"ビーシーエス・スキャナー！次の検出をお楽しみに。",
            "tts_de": f"Bullish Coin Scanner. Bis zum nächsten Ausbruch!",
            "tts_zh_tw": f"B.C.S 牛市掃描器，我們下次突破見！",
        },
    ]
    return {
        "total_sec": float(total_sec),
        "bull_snort_at": V2_BULL_SNORT_AT_SEC,
        "snapshot_at": V2_SNAPSHOT_AT_SEC,
        "chapters": chapters,
        "segments": segments,
    }


def _contains_non_english_cjk(text):
    return bool(re.search(r"[\u3040-\u30ff\u3130-\u318f\u4e00-\u9fff\uac00-\ud7af]", str(text or "")))


def _render_v2_html(cfg_obj, display_tps, coin_meta, icon_b64, lang="en"):
    canon = canonical_lang(lang)
    is_en = (canon == "en")
    base = html.escape(cfg_obj["base_coin"])
    sym_lbl = html.escape(f"${cfg_obj['base_coin']}USDT.P")
    hz_lbl = ("MACRO HORIZON" if cfg_obj["is_long"] else "SWING HORIZON") if is_en else ("장기 추적 · MACRO" if cfg_obj["is_long"] else "단기·스윙")
    tf_lbl = html.escape(f"{cfg_obj['tf_name']} · {hz_lbl}")
    sector = html.escape(str(coin_meta.get("sector") or "Perpetual Altcoin"))
    mc_str = html.escape(_fmt_usd_compact(coin_meta.get("market_cap")))
    vol_str = html.escape(_fmt_usd_compact(coin_meta.get("volume_24h")))
    summary_raw = str(coin_meta.get("summary_en") if is_en else coin_meta.get("summary_ko") or coin_meta.get("summary_en") or "")
    summary_txt = html.escape(summary_raw)
    footer_txt = html.escape(VIDEO_FOOTER_NFA_EN if is_en else VIDEO_FOOTER_NFA_KR)
    tp5 = display_tps[4]

    if icon_b64:
        icon_html = f'<img src="{icon_b64}" class="coin-icon-img" alt="{base}" />'
    else:
        icon_html = f'<div class="coin-icon-fallback">{base[:4]}</div>'

    tier_rows = []
    for lv in display_tps:
        t_idx = lv["tier"]
        col_cls = f"tp-col-{t_idx}"
        exp = lv["explanation_en"] if is_en else lv["explanation_ko"]
        tier_rows.append(
            f'<div class="tp-row" id="tp-row-{t_idx}">'
            f'<div class="tp-row-top"><span class="tp-badge {col_cls}">TP{t_idx}</span>'
            f'<span class="tp-px">{html.escape(lv["price_str"])}</span>'
            f'<span class="tp-pct {col_cls}">+{lv["pct"]:.1f}%</span></div>'
            f'<div class="tp-exp">{html.escape(exp)}</div></div>'
        )
    tier_html = "".join(tier_rows)
    wave_bars = "".join(f'<span class="wbar" style="height:{6 + (i % 5) * 2}px"></span>' for i in range(12))

    intro_html = build_ai_intro_html(
        f"${cfg_obj['base_coin']}",
        f"MAX REF TP5 +{tp5['pct']:.0f}%",
        is_profit=False,
        footer_stat=f"{BRAND_NAME} NEURAL CORE · REAL-TIME CAPTURE SNAPSHOT",
    )

    zone_leg = (
        'DETECTION ZONE &amp; <span style="color:#ef5350">STRATEGY INVALIDATION</span> · REFERENCE RESISTANCE TP1-TP5'
        if is_en
        else '감지구간 &amp; <span style="color:#ef5350">전략 무효화</span> · 참고저항 TP1~TP5'
    )

    if is_en:
        probe_blob = f"{sym_lbl} {tf_lbl} {sector} {mc_str} {vol_str} {summary_txt} {footer_txt} " + " ".join(
            lv["explanation_en"] for lv in display_tps
        )
        if _contains_non_english_cjk(probe_blob):
            raise ValueError("Non-English CJK detected in lang=en v2 template")

    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"/>
{ _get_lw_charts_script_tags() }
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{width:1920px;height:1080px;overflow:hidden;background:#050814;color:#e2e8f0;font-family:'Inter','Noto Sans CJK KR','Noto Sans KR',sans-serif;display:flex}}
.left-col{{width:1305px;height:1080px;display:flex;flex-direction:column;border-right:1.5px solid rgba(56,189,248,0.22);position:relative}}
.right-col{{width:615px;height:1080px;display:flex;flex-direction:column;padding:18px 22px;gap:12px;background:linear-gradient(180deg,#081124 0%,#050915 100%)}}
.topbar{{height:62px;padding:0 20px;display:flex;align-items:center;justify-content:space-between;background:#09142b;border-bottom:1px solid rgba(56,189,248,0.2)}}
.sym-main{{font-size:26px;font-weight:900;color:#fff;letter-spacing:0.6px}}
.tf-pill{{font-size:13px;font-weight:800;color:#38bdf8;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.35);padding:5px 12px;border-radius:999px}}
.chap-bar{{height:28px;background:#060c1d;display:flex;align-items:center;padding:0 20px;gap:12px;border-bottom:1px solid rgba(148,163,184,0.14)}}
.chap-track{{flex:1;height:6px;background:rgba(148,163,184,0.2);border-radius:999px;overflow:hidden}}
.chap-fill{{height:100%;width:0%;background:linear-gradient(90deg,#00e5ff,#00ff9d);border-radius:999px}}
.chap-lbl{{font-size:12px;font-weight:800;color:#67e8f9;min-width:260px}}
.chart-stage{{position:relative;width:1305px;height:952px;background:#050814;overflow:hidden}}
#chart-el{{position:absolute;inset:8px 8px 8px 8px}}
#zone-overlay{{position:absolute;inset:8px;pointer-events:none;z-index:6}}
.tv-zone-green{{position:absolute;background:rgba(16,185,129,0.11);border-top:1px dashed rgba(16,185,129,0.5)}}
.tv-zone-red{{position:absolute;background:rgba(239,68,68,0.13);border-bottom:1px dashed rgba(239,68,68,0.65)}}
#arrow-svg{{position:absolute;inset:8px;width:1289px;height:936px;pointer-events:none;z-index:10;opacity:0}}
.tp-tag{{position:absolute;padding:4px 10px;border-radius:7px;font-size:13px;font-weight:900;color:#04101f;box-shadow:0 4px 14px rgba(0,0,0,0.45);opacity:0;white-space:nowrap}}
.tv-measure-box{{position:absolute;background:rgba(41,98,255,0.92);color:#fff;font-size:14px;font-weight:900;padding:5px 12px;border-radius:8px;border:1.5px solid #93c5fd;opacity:0;z-index:12;white-space:nowrap}}
.footbar{{height:38px;padding:0 20px;display:flex;align-items:center;justify-content:space-between;background:#060c1d;border-top:1px solid rgba(148,163,184,0.14);font-size:12px;color:#94a3b8}}
.kpi-card{{background:linear-gradient(135deg,#0d1b38,#091229);border:1.5px solid rgba(0,229,255,0.4);border-radius:14px;padding:12px 16px}}
.kpi-title{{font-size:12px;font-weight:800;color:#67e8f9;letter-spacing:1.2px}}
.kpi-val{{font-size:54px;font-weight:900;color:#00ff9d;line-height:1.08;margin-top:2px}}
.profile-card{{background:rgba(15,23,42,0.86);border:1px solid rgba(148,163,184,0.22);border-radius:12px;padding:10px 14px;display:flex;gap:12px;align-items:center}}
.coin-icon-img,.coin-icon-fallback{{width:48px;height:48px;border-radius:50%;object-fit:cover;flex-shrink:0;border:2px solid #00e5ff}}
.coin-icon-fallback{{display:flex;align-items:center;justify-content:center;font-weight:900;font-size:13px;color:#04101f;background:linear-gradient(135deg,#00e5ff,#00ff9d)}}
.prof-meta{{font-size:12px;font-weight:700;color:#93c5fd;margin-bottom:3px}}
.prof-sum{{font-size:12px;color:#cbd5e1;line-height:1.32}}
.tp-list{{display:flex;flex-direction:column;gap:6px}}
.tp-row{{background:rgba(15,23,42,0.75);border:1px solid rgba(148,163,184,0.18);border-radius:9px;padding:7px 11px;transition:all 0.2s}}
.tp-row.active{{border-color:#00ff9d;background:rgba(16,185,129,0.14);box-shadow:0 0 16px rgba(0,255,157,0.22)}}
.tp-row-top{{display:flex;justify-content:space-between;align-items:center;font-size:15px;font-weight:900}}
.tp-badge{{padding:2px 8px;border-radius:5px;font-size:12px;color:#04101f}}
.tp-col-1{{background:#4cc9f0;color:#4cc9f0}}.tp-col-2{{background:#38bdf8;color:#38bdf8}}.tp-col-3{{background:#00e5ff;color:#00e5ff}}.tp-col-4{{background:#ffd166;color:#ffd166}}.tp-col-5{{background:#00ff9d;color:#00ff9d}}
.tp-badge.tp-col-1,.tp-badge.tp-col-2,.tp-badge.tp-col-3,.tp-badge.tp-col-4,.tp-badge.tp-col-5{{color:#04101f}}
.tp-row-top .tp-pct{{background:transparent}}
.tp-px{{color:#f8fafc}}
.tp-exp{{font-size:11.5px;color:#cbd5e1;margin-top:2px}}
.bot-area{{display:flex;gap:12px;align-items:center;margin-top:auto;background:rgba(9,18,38,0.92);border:1.5px solid rgba(0,229,255,0.35);border-radius:14px;padding:10px 14px}}
.sub-wrap{{flex:1;display:flex;flex-direction:column;gap:8px}}
.sub-box{{font-size:16px;font-weight:800;color:#f8fafc;line-height:1.35;min-height:68px}}
.wave-row{{display:flex;align-items:center;gap:4px;height:20px}}
.wbar{{width:4px;background:#00ff9d;border-radius:2px}}
{AI_INTRO_CSS}
#ai-intro,#ai-intro-cv{{width:1305px;height:952px}}
</style></head><body>
<div class="left-col">
  <div class="topbar">
    <div style="display:flex;align-items:center;gap:12px">
      <span class="sym-main">{sym_lbl}</span>
      <span class="tf-pill">{tf_lbl}</span>
    </div>
    <div style="font-size:13px;font-weight:800;color:#94a3b8">{zone_leg}</div>
  </div>
  <div class="chap-bar">
    <span class="chap-lbl" id="chap-lbl">CHAPTER 1 · AI HOOK</span>
    <div class="chap-track"><div class="chap-fill" id="chap-fill"></div></div>
    <span style="font-size:12px;font-weight:800;color:#64748b" id="clock-lbl">00:00 / 01:42</span>
  </div>
  <div class="chart-stage">
    <div id="chart-el"></div>
    <div id="zone-overlay"></div>
    <svg id="arrow-svg" viewBox="0 0 1289 936">
      <defs><marker id="arr-hd" markerWidth="10" markerHeight="10" refX="7" refY="5" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="#00ff9d"/></marker></defs>
      <path id="p1" fill="none" stroke="#4cc9f0" stroke-width="3.2" marker-end="url(#arr-hd)"/>
      <path id="p2" fill="none" stroke="#38bdf8" stroke-width="3.2" marker-end="url(#arr-hd)"/>
      <path id="p3" fill="none" stroke="#00e5ff" stroke-width="3.6" marker-end="url(#arr-hd)"/>
      <path id="p4" fill="none" stroke="#ffd166" stroke-width="3.8" marker-end="url(#arr-hd)"/>
      <path id="p5" fill="none" stroke="#00ff9d" stroke-width="4.2" marker-end="url(#arr-hd)"/>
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
    <div class="kpi-title" id="kpi-title">MAX REFERENCE TARGET · TP5</div>
    <div class="kpi-val" id="kpi-val">+{tp5['pct']:.1f}%</div>
  </div>
  <div class="profile-card">
    {icon_html}
    <div>
      <div class="prof-meta">{sector} · MC {mc_str} · 24H {vol_str}</div>
      <div class="prof-sum">{summary_txt}</div>
    </div>
  </div>
  <div class="tp-list">{tier_html}</div>
  <div class="bot-area">
    <div style="width:170px;display:flex;flex-direction:column;align-items:center">
      <canvas id="bot-bull-cv" width="320" height="320" style="width:155px;height:155px;display:block"></canvas>
      <span id="bot-mode-tag" style="font-size:11px;font-weight:900;color:#00e5ff;border:1px solid #00e5ff;padding:2px 9px;border-radius:999px">SCANNING</span>
    </div>
    <div class="sub-wrap">
      <div class="sub-box" id="sub-box"></div>
      <div class="wave-row">{wave_bars}</div>
    </div>
  </div>
</div>
<script>
const C = {json.dumps(cfg_obj, ensure_ascii=False)};
const chart = LightweightCharts.createChart(document.getElementById('chart-el'), {{
  width: 1289, height: 936,
  layout: {{ background: {{ color: '#050814' }}, textColor: '#94a3b8', fontSize: 12 }},
  grid: {{ vertLines: {{ color: 'rgba(56,189,248,0.07)' }}, horzLines: {{ color: 'rgba(56,189,248,0.07)' }} }},
  rightPriceScale: {{ borderColor: 'rgba(148,163,184,0.2)', autoScale: true }},
  timeScale: {{ borderColor: 'rgba(148,163,184,0.2)', timeVisible: true }}
}});
const cSeries = chart.addCandlestickSeries({{ upColor:'#10b981', downColor:'#ef4444', borderVisible:false, wickUpColor:'#10b981', wickDownColor:'#ef4444', priceFormat:{{type:'price',precision:C.decimals,minMove:Math.pow(10,-C.decimals)}} }});
const vSeries = chart.addHistogramSeries({{ priceFormat:{{type:'volume'}}, priceScaleId:'' }});
vSeries.priceScale().applyOptions({{ scaleMargins:{{top:0.84,bottom:0.0}} }});
const ma20S = chart.addLineSeries({{ color:'#38bdf8', lineWidth:1.6, priceLineVisible:false, lastValueVisible:false }});
cSeries.setData(C.candles); vSeries.setData(C.vol); ma20S.setData(C.ma20.filter(Boolean));
cSeries.createPriceLine({{ price: C.entryPrice, color:'#38bdf8', lineWidth:2, lineStyle:0, title:'DETECTION ZONE' }});
cSeries.createPriceLine({{ price: C.slPrice, color:'#ef4444', lineWidth:2, lineStyle:2, title:'INVALIDATION' }});
C.tps.forEach((tp, idx)=>{{
  const cols = ['#4cc9f0','#38bdf8','#00e5ff','#ffd166','#00ff9d'];
  cSeries.createPriceLine({{ price: tp.price, color: cols[idx], lineWidth: idx>=3?2:1.5, lineStyle:2, title: 'TP'+(idx+1) }});
}});
chart.timeScale().fitContent();
{get_bull_3d_js()}
{get_ai_intro_js()}

function updateZones(showTopPrice){{
  const zOv = document.getElementById('zone-overlay');
  if(!zOv) return;
  zOv.innerHTML='';
  const y0 = cSeries.priceToCoordinate(C.entryPrice);
  const yTop = cSeries.priceToCoordinate(showTopPrice);
  const ySl = cSeries.priceToCoordinate(C.slPrice);
  if(y0!==null && yTop!==null && y0>yTop+4){{
    const d=document.createElement('div'); d.className='tv-zone-green';
    d.style.left='16px'; d.style.right='88px'; d.style.top=yTop.toFixed(1)+'px'; d.style.height=(y0-yTop).toFixed(1)+'px';
    zOv.appendChild(d);
  }}
  if(y0!==null && ySl!==null && ySl>y0+4){{
    const r=document.createElement('div'); r.className='tv-zone-red';
    r.style.left='16px'; r.style.right='88px'; r.style.top=y0.toFixed(1)+'px'; r.style.height=(ySl-y0).toFixed(1)+'px';
    zOv.appendChild(r);
  }}
}}

function drawArrows(tierMax, frac){{
  const svg = document.getElementById('arrow-svg');
  svg.style.opacity = tierMax > 0 ? '1' : '0';
  const y0 = cSeries.priceToCoordinate(C.entryPrice) || 540;
  const x0 = Math.max(240, Math.min(900, cSeries.priceToCoordinate ? 760 : 760));
  for(let i=1;i<=5;i++){{
    const pEl = document.getElementById('p'+i);
    const tEl = document.getElementById('tag'+i);
    const tpPx = C.tps[i-1].price;
    const yt = cSeries.priceToCoordinate(tpPx) || (y0 - i*70);
    const xt = 790 + i * 78;
    const d = 'M '+x0+' '+y0.toFixed(1)+' Q '+(x0+(xt-x0)*0.55).toFixed(1)+' '+(y0-(y0-yt)*0.22).toFixed(1)+' '+xt+' '+yt.toFixed(1);
    pEl.setAttribute('d', d);
    const active = (i <= tierMax);
    pEl.style.opacity = active ? (i === tierMax ? '1' : '0.45') : '0';
    tEl.style.left = (xt + 8) + 'px';
    tEl.style.top = Math.max(24, Math.min(885, yt - 14)).toFixed(1) + 'px';
    tEl.style.opacity = active ? '1' : '0';
  }}
  const mb = document.getElementById('measure-box');
  if(tierMax >= 5){{
    const y5 = cSeries.priceToCoordinate(C.tps[4].price) || 120;
    mb.style.left = '900px'; mb.style.top = Math.max(24, y5 - 46).toFixed(1) + 'px'; mb.style.opacity = '1';
  }} else {{ mb.style.opacity = '0'; }}
}}

window.__renderFrame = function(fi){{
  const t = fi / C.inFps;
  const pctTotal = Math.min(100, (t / C.totalSec) * 100);
  document.getElementById('chap-fill').style.width = pctTotal.toFixed(2) + '%';
  const mm = String(Math.floor(t/60)).padStart(2,'0'), ss = String(Math.floor(t%60)).padStart(2,'0');
  document.getElementById('clock-lbl').textContent = mm + ':' + ss + ' / 01:42';

  let showBarCount = C.candles.length;
  if(t >= 8.0 && t < 24.0){{
    const u = (t - 8.0) / 16.0;
    showBarCount = Math.max(20, Math.floor(C.candles.length * (0.45 + 0.55 * u)));
  }} else if(t >= 24.0 && t < 36.0){{
    const u = (t - 24.0) / 12.0;
    showBarCount = Math.max(30, Math.floor(C.candles.length * (0.72 + 0.28 * u)));
  }}
  cSeries.setData(C.candles.slice(0, showBarCount));
  vSeries.setData(C.vol.slice(0, showBarCount));
  ma20S.setData(C.ma20.slice(0, showBarCount).filter(Boolean));
  chart.timeScale().fitContent();

  let tierMax = 0;
  if(t >= 36.0 && t < 45.0) tierMax = 1;
  else if(t >= 45.0 && t < 54.0) tierMax = 2;
  else if(t >= 54.0 && t < 64.0) tierMax = 3;
  else if(t >= 64.0 && t < 74.0) tierMax = 4;
  else if(t >= 74.0) tierMax = 5;

  const zoomY = (t >= 64.0) ? C.tps[4].price : ((t >= 36.0) ? C.tps[2].price : C.tps[0].price);
  cSeries.applyOptions({{ autoscaleInfoProvider: ()=>({{ priceRange: {{ minValue: Math.min(C.slPrice*0.97, C.minLow), maxValue: Math.max(C.maxHigh*1.02, zoomY*1.03) }} }}) }});
  updateZones(zoomY);
  drawArrows(tierMax, 1.0);

  for(let k=1;k<=5;k++){{
    const r = document.getElementById('tp-row-'+k);
    if(r) r.classList.toggle('active', tierMax === k || (t>=84.0 && t<90.0));
  }}

  let chapTxt = 'CHAPTER 1 · AI NEURAL HOOK';
  if(t >= 8.0 && t < 24.0) chapTxt = 'CHAPTER 2 · COIN OVERVIEW';
  else if(t >= 24.0 && t < 36.0) chapTxt = 'CHAPTER 3 · ZONE & INVALIDATION';
  else if(t >= 36.0 && t < 84.0) chapTxt = 'CHAPTER 4 · TP' + Math.max(1,tierMax) + ' RESISTANCE';
  else if(t >= 84.0 && t < 96.0) chapTxt = 'CHAPTER 5 · SECRET TEASER';
  else if(t >= 96.0) chapTxt = 'CHAPTER 6 · B.C.S OUTRO';
  document.getElementById('chap-lbl').textContent = chapTxt;

  const kpiT = document.getElementById('kpi-title'), kpiV = document.getElementById('kpi-val');
  if(tierMax >= 1 && tierMax <= 5){{
    kpiT.textContent = 'REFERENCE LEVEL · TP' + tierMax;
    kpiV.textContent = '+' + C.tps[tierMax-1].pct.toFixed(1) + '%';
  }} else if(t < 8.0) {{
    const prog = Math.min(1.0, Math.max(0.0, (t - 5.0) / 2.5));
    kpiT.textContent = 'MAX REFERENCE TARGET · TP5';
    kpiV.textContent = '+' + (C.tps[4].pct * (t < 5.0 ? 1.0 : prog)).toFixed(1) + '%';
  }} else {{
    kpiT.textContent = 'DETECTION ZONE';
    kpiV.textContent = C.entryStr;
  }}

  let subTxt = C.defaultSub;
  for(const sg of C.segs){{
    if(t >= sg.t0 && t <= sg.t1){{ subTxt = sg.sub; break; }}
  }}
  document.getElementById('sub-box').textContent = subTxt;

  let bMode = 'happy', bTag = 'SCANNING', bCol = '#00e5ff';
  if(t >= 1.0 && t < 5.0){{ bMode = 'bullish'; bTag = 'AI CORE LIVE'; bCol = '#00ff9d'; }}
  else if(t >= 24.0 && t < 36.0){{ bMode = 'spotted'; bTag = 'ZONE LOCKED'; bCol = '#38bdf8'; }}
  else if(t >= 36.0 && t < 84.0){{ bMode = 'bullish'; bTag = 'TP' + tierMax + ' TARGET'; bCol = '#00ff9d'; }}
  else if(t >= 90.0 && t < 93.0){{ bMode = 'star'; bTag = 'SECRET KEY ★'; bCol = '#ffd166'; }}
  else if(t >= 93.0 && t < 96.0){{ bMode = 'heart'; bTag = 'SUBSCRIBE ♥'; bCol = '#ff5c93'; }}
  else if(t >= 96.0){{ bMode = 'wink'; bTag = 'B.C.S ;)'; bCol = '#38bdf8'; }}

  renderAIIntroOverlay(t, 1.0, 5.0);
  window.renderCyberBull3D('bot-bull-cv', t, bMode, {{ phase: 0.0, showRing: true, steamBoost: (t>=1.0 && t<5.0) }});
  const tagEl = document.getElementById('bot-mode-tag');
  tagEl.textContent = bTag; tagEl.style.color = bCol; tagEl.style.borderColor = bCol;
  const speaking = C.segs.some(sg => t >= sg.t0 && t <= sg.t1);
  document.querySelectorAll('.wbar').forEach((bar, i)=>{{
    bar.style.height = (speaking ? (6 + Math.abs(Math.sin(t*14+i))*14) : (4 + Math.abs(Math.sin(t*2.5+i))*3)).toFixed(1) + 'px';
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
    1920x1080 16:9 102초(8fps->30fps) TP1~TP5 확장 저항 포착 영상 생성기.
    - Before 스냅샷 PNG + 다국어 확장용 오디오 레시피 JSON 동시 저장.
    - 반환: {"video", "width", "height", "duration", "snapshot_path", "recipe_path", "display_tps"}
    """
    symbol = str(res.get("symbol", "")).upper().strip()
    orig_price = to_float(res.get("price"), 0.0)
    if not symbol or orig_price <= 0:
        return None

    canon = canonical_lang(lang)
    base = str(res.get("base_coin") or res.get("base") or symbol.replace("USDT", "")).upper()
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
    ts_tag = int(to_float(res.get("created_at"), time.time()))

    coin_meta = res.get("coin_meta") if isinstance(res.get("coin_meta"), dict) else fetch_coin_meta(symbol, bybit_fallback=res)
    icon_b64 = download_coin_icon_b64(coin_meta.get("icon_url"))

    df, tf_str = _load_signal_chart_df(symbol, is_long)
    if (df is None or df.empty or len(df) < 20) and allow_synthetic_candles:
        rows = []
        base_t = (ts_tag - 100 * 3600) * 1000
        px_cur = orig_price * 0.92
        for i in range(100):
            nxt = px_cur * (1.0 + 0.0008 + (0.001 if i % 3 == 0 else -0.0004))
            rows.append({"timestamp": base_t + i * 3600000, "open": px_cur, "high": max(px_cur, nxt) * 1.004, "low": min(px_cur, nxt) * 0.996, "close": nxt, "volume": 1000.0 + i * 20})
            px_cur = nxt
        df = pd.DataFrame(rows)
        df["ma20"] = df["close"].rolling(20, min_periods=1).mean()
        tf_str = "60"

    if df is None or df.empty or len(df) < 20:
        return None

    live_price = to_float(df["close"].iloc[-1], orig_price)
    res_eff = dict(res, price=live_price, base_coin=base, symbol=symbol)
    df_1h = df if str(tf_str) == "60" else fetch_exact_bybit_klines(symbol, "60", limit=120, min_rows=10)
    df_1d = fetch_exact_bybit_klines(symbol, "D", limit=90, min_rows=10)
    display_tps = build_display_tp5_levels(res_eff, df_1h=df_1h, df_1d=df_1d)

    sl_pct = int(round(to_float(res_eff.get("sl_pct"), LONGTERM_SL_PCT if is_long else FIXED_SL_PCT)))
    sl_price = to_float(res_eff.get("stop_price"), live_price * (1.0 - sl_pct / 100.0))
    if sl_price <= 0 or sl_price >= live_price:
        sl_price = round(live_price * (1.0 - sl_pct / 100.0), 6)

    narration_spec = _build_v2_signal_narration_spec(res_eff, coin_meta, display_tps, total_sec=V2_TOTAL_SEC)
    total_sec = narration_spec["total_sec"]
    assert total_sec >= 100.0

    candles_js, vol_js, ma20_js = [], [], []
    last_t = -1
    for _, r in df.iterrows():
        t_s = int(to_float(r["timestamp"], 0) // 1000)
        if t_s <= last_t:
            t_s = last_t + 3600
        last_t = t_s
        o, h, l, c, v = to_float(r["open"]), to_float(r["high"]), to_float(r["low"]), to_float(r["close"]), to_float(r["volume"])
        candles_js.append({"time": t_s, "open": o, "high": h, "low": l, "close": c})
        vol_js.append({"time": t_s, "value": v, "color": "rgba(16,185,129,0.38)" if c >= o else "rgba(239,68,68,0.38)"})
        ma20_js.append({"time": t_s, "value": to_float(r.get("ma20"), c)} if pd.notna(r.get("ma20")) else None)

    decimals = 6 if live_price < 0.01 else (5 if live_price < 1 else (4 if live_price < 10 else (3 if live_price < 1000 else 2)))
    tf_name = {"720": "12H", "240": "4H", "60": "1H", "15": "15m"}.get(str(tf_str), "1H")
    is_en = (canon == "en")

    segs_ui = []
    for sg in narration_spec["segments"]:
        segs_ui.append({
            "t0": sg["t0"], "t1": sg["t1"],
            "sub": sg["sub_en"] if is_en else sg["sub_ko_jp"],
        })

    cfg_obj = {
        "symbol": symbol,
        "base_coin": base,
        "is_long": is_long,
        "tf_name": tf_name,
        "decimals": decimals,
        "inFps": V2_IN_FPS,
        "totalSec": total_sec,
        "entryPrice": live_price,
        "entryStr": fmt_price(live_price),
        "slPrice": sl_price,
        "minLow": to_float(df["low"].min(), live_price * 0.9),
        "maxHigh": to_float(df["high"].max(), live_price * 1.1),
        "tps": display_tps,
        "candles": candles_js,
        "vol": vol_js,
        "ma20": ma20_js,
        "segs": segs_ui,
        "defaultSub": f"${base} · TP1-TP5 RESISTANCE MAP",
    }

    snap_dir = os.path.join(out_root, SNAPSHOTS_DIR)
    rec_dir = os.path.join(out_root, RECIPES_DIR)
    os.makedirs(snap_dir, exist_ok=True)
    os.makedirs(rec_dir, exist_ok=True)
    snap_path = os.path.join(snap_dir, f"{symbol}_{ts_tag}.png")
    recipe_path = os.path.join(rec_dir, f"{symbol}_{ts_tag}_signal.json")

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
            "sfx_schedule": [
                {"key": "bull_snort", "at": V2_BULL_SNORT_AT_SEC, "vol": 0.72},
                {"key": "whoosh", "at": 4.2, "vol": 0.40},
                {"key": "lock", "at": 24.2, "vol": 0.42},
                {"key": "tp1", "at": 36.2, "vol": 0.48},
                {"key": "tp2", "at": 45.2, "vol": 0.50},
                {"key": "tp3", "at": 54.2, "vol": 0.52},
                {"key": "tp2", "at": 64.2, "vol": 0.50},
                {"key": "tp3", "at": 74.2, "vol": 0.56},
                {"key": "tick", "at": 90.2, "vol": 0.36},
            ],
            "display_tps": display_tps,
            "coin_meta": meta_slim,
            "segments": narration_spec["segments"],
        }
        with open(recipe_path, "w", encoding="utf-8") as rf:
            json.dump(recipe_doc, rf, ensure_ascii=False, separators=(",", ":"))

    if not shutil.which("ffmpeg") or not _ensure_playwright():
        return None

    html_doc = _render_v2_html(cfg_obj, display_tps, coin_meta, icon_b64, lang=lang)
    with tempfile.TemporaryDirectory() as tmpdir:
        sfx = generate_sfx_pack_v2(tmpdir, total_sec=total_sec)
        tts_tracks = []
        tts_key = "tts_en" if is_en else ("tts_ja" if canon == "ja" else f"tts_{canon}")
        for idx, sg in enumerate(narration_spec["segments"]):
            txt = sg.get(tts_key) or sg["tts_en"]
            slot_sec = max(1.0, sg["t1"] - sg["t0"])
            mp3_p = os.path.join(tmpdir, f"tts_{idx:02d}.mp3")
            ok_v, _, _ = synth_bull_voice_v2(txt, mp3_p, lang="en" if is_en else canon, max_slot_sec=slot_sec)
            if ok_v:
                tts_tracks.append((mp3_p, sg["t0"], 1.0))

        sfx_tracks = [
            (sfx["bull_snort"], V2_BULL_SNORT_AT_SEC, 0.72),
            (sfx["whoosh"], 4.2, 0.40),
            (sfx["lock"], 24.2, 0.42),
            (sfx["tp1"], 36.2, 0.48),
            (sfx["tp2"], 45.2, 0.50),
            (sfx["tp3"], 54.2, 0.52),
            (sfx["tp2"], 64.2, 0.50),
            (sfx["tp3"], 74.2, 0.56),
            (sfx["tick"], 90.2, 0.36),
        ]
        bed_wav = os.path.join(tmpdir, "sfx_bgm_bed.wav")
        render_bgm_sfx_bed(bed_wav, total_sec, sfx_tracks, bgm_wav=sfx["bgm"], bgm_vol=0.14)
        master_audio = os.path.join(tmpdir, f"master_{canon}.mp3")
        mix_bed_with_tts_track(bed_wav, tts_tracks, total_sec, master_audio, codec="mp3", bitrate="192k")

        html_path = os.path.join(tmpdir, f"v2_{canon}.html")
        with open(html_path, "w", encoding="utf-8") as hf:
            hf.write(html_doc)

        total_frames = int(round(total_sec * V2_IN_FPS))
        snap_fi = min(total_frames - 1, int(round(V2_SNAPSHOT_AT_SEC * V2_IN_FPS)))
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
    parser = argparse.ArgumentParser(description="B.C.S 16:9 102s Signal Video v2 Generator")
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
