"""
MLA(Multi-Language Audio) 4개국 + 영어 메타/썸네일/더빙 오디오 팩 빌더.

지원 언어:
- en (영어 원본 참조 / YouTube 메타)
- ko (한국어 · ko-KR-InJoonNeural)
- ja (일본어 · ja-JP-KeitaNeural)
- de (독일어 · de-DE-KillianNeural)
- zh_tw (번체 중국어 · zh-TW-HsiaoChenNeural · 간체 zh-CN 금지)

원칙:
- 영상/음성 재사용(단일 16:9 영어 마스터 영상 + sfx_bgm_bed.wav 기반 다국어 더빙 트랙 생성)
- 팁/후원/Rumble Wallet/서버비/커피 문구 0%
- 기존 운영 모듈(notifier.py / scanner.py / post_templates.py) 무수정
"""

import os
import re
import glob
import json
import html
import shutil
import argparse
import tempfile
from pathlib import Path
from datetime import datetime

from config import KST, to_float
from coin_meta_fetcher import normalize_base_coin, fetch_coin_meta, download_coin_icon_b64
from voice_bull_v2 import (
    VIDEO_W_16X9,
    VIDEO_H_16X9,
    MLA_VOICE_PROFILES,
    canonical_lang,
    synth_bull_voice_v2,
    generate_sfx_pack_v2,
    render_bgm_sfx_bed,
    mix_bed_with_tts_track,
)
from video_assets_3d import BRAND_NAME, BRAND_FULL, WATERMARK_HANDLE, get_bull_3d_js
from video_signal import _ensure_playwright
from post_templates import fmt_price
import notifier

DEFAULT_MLA_LANGS = ("ko", "ja", "de", "zh_tw")
META_LANGS = ("en", "ko", "ja", "de", "zh_tw")
RECIPES_DIR = "audio_recipes"
MLA_OUTPUTS_DIR = "mla_outputs"

# 금지 문구(팁/후원 0% 검증용) & 간체자 방지 체크 목록
FORBIDDEN_TIP_PATTERNS = (
    r"\btip\s+jar\b",
    r"\bsend\s+(?:a\s+)?tip\b",
    r"\brumble\s+wallet\b",
    r"\bdonat(?:e|ion)\b",
    r"\bbuy\s+me\s+(?:a\s+)?coffee\b",
    r"\bserver\s+fee\b",
    r"후원",
    r"팁\s*보내기",
    r"커피값",
    r"서버비",
    r"寄付",
    r"投げ銭",
    r"Spende",
    r"Trinkgeld",
    r"贊助",
    r"打賞",
    r"小費",
)

# zh-TW 내에 절대 들어가면 안 되는 흔한 간체자(Simplified Chinese) 글자 검사용
SIMPLIFIED_CN_FORBIDDEN_CHARS = set("扫测条开侦标复盘与档遗损训频订阅钟观战顾选错币龙涨额仅议费区撑无结胜")


def assert_zero_tip_text(text):
    """팁/후원 문구 0% 검사 (위반 시 ValueError 발생)"""
    s = str(text or "")
    for pat in FORBIDDEN_TIP_PATTERNS:
        if re.search(pat, s, flags=re.IGNORECASE):
            raise ValueError(f"Forbidden tip/donation wording detected: {pat}")
    return s


def contains_simplified_cn(text):
    """번체(zh-TW) 텍스트에 간체자(zh-CN) 혼입 여부 검출"""
    return any(ch in SIMPLIFIED_CN_FORBIDDEN_CHARS for ch in str(text or ""))


def _fmt_timestamp(sec):
    s = max(0, int(round(to_float(sec, 0.0))))
    mm, ss = divmod(s, 60)
    return f"{mm:02d}:{ss:02d}"


def _thumb_prefix_for_mode(mode):
    m = str(mode or "signal").strip().lower()
    if m == "top3":
        return "top3_thumb"
    if m == "monday":
        return "monday_weekly_thumb"
    return "thumb"


def _base_coin_str(symbol_or_base):
    base, _ = normalize_base_coin(symbol_or_base)
    return base or "ALT"


def _coin_badge_html(coin_meta, icon_b64, size=82):
    base = html.escape(str((coin_meta or {}).get("base_coin") or "ALT")[:6])
    if icon_b64:
        src_uri = str(icon_b64) if str(icon_b64).startswith("data:") else f"data:image/png;base64,{icon_b64}"
        return (
            f'<img src="{html.escape(src_uri)}" '
            f'style="width:{size}px;height:{size}px;border-radius:50%;object-fit:cover;'
            f'border:2.5px solid rgba(76,201,240,0.75);box-shadow:0 0 22px rgba(76,201,240,0.45);background:#0f172a"/>'
        )
    mono = base[:3]
    return (
        f'<div style="width:{size}px;height:{size}px;border-radius:50%;display:flex;align-items:center;'
        f'justify-content:center;font-weight:900;font-size:{int(size * 0.34)}px;color:#e0f2fe;'
        f'background:radial-gradient(circle at 30% 30%, #1d4ed8, #0f172a);'
        f'border:2.5px solid rgba(76,201,240,0.78);box-shadow:0 0 22px rgba(76,201,240,0.4)">{mono}</div>'
    )


def _render_thumbnail_html_shell(body_inner, bull_mood="dollar", extra_css=""):
    bull_js = get_bull_3d_js()
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{
  width:{VIDEO_W_16X9}px;height:{VIDEO_H_16X9}px;overflow:hidden;
  background:#05070d;color:#f8fafc;
  font-family:'Noto Sans CJK KR','Noto Sans CJK JP','Noto Sans CJK TC','Noto Sans',-apple-system,sans-serif;
  position:relative;
}}
.bg-glow{{
  position:absolute;inset:0;
  background:
    radial-gradient(circle at 18% 22%, rgba(0,230,118,0.16), transparent 44%),
    radial-gradient(circle at 82% 20%, rgba(56,189,248,0.18), transparent 45%),
    radial-gradient(circle at 50% 90%, rgba(250,204,21,0.12), transparent 50%);
}}
.grid-overlay{{
  position:absolute;inset:0;opacity:0.16;
  background-image:linear-gradient(#1e293b 1px, transparent 1px),linear-gradient(90deg, #1e293b 1px, transparent 1px);
  background-size:64px 64px;
}}
.wrap{{position:relative;z-index:2;width:100%;height:100%;padding:56px 68px;display:flex;flex-direction:column;justify-content:space-between}}
.topbar{{display:flex;align-items:center;justify-content:space-between}}
.brand-pill{{
  display:inline-flex;align-items:center;gap:12px;
  padding:12px 24px;border-radius:999px;
  background:rgba(15,23,42,0.88);border:1.5px solid rgba(56,189,248,0.45);
  font-size:24px;font-weight:900;letter-spacing:0.6px;color:#e0f2fe;
}}
.brand-dot{{width:14px;height:14px;border-radius:50%;background:#00e676;box-shadow:0 0 14px #00e676}}
.handle-pill{{font-size:24px;font-weight:800;color:#94a3b8;letter-spacing:0.5px}}
.footer-bar{{display:flex;align-items:center;justify-content:space-between;font-size:20px;color:#94a3b8;font-weight:700}}
#bull-thumb-box{{position:relative;display:flex;align-items:center;justify-content:center}}
{extra_css}
</style>
</head>
<body>
<div class="bg-glow"></div>
<div class="grid-overlay"></div>
<div class="wrap">
  <div class="topbar">
    <div class="brand-pill"><span class="brand-dot"></span><span>{html.escape(BRAND_FULL)}</span></div>
    <div class="handle-pill">{html.escape(WATERMARK_HANDLE)}</div>
  </div>
  {body_inner}
  <div class="footer-bar">
    <span>{html.escape(BRAND_NAME)} · QUANTITATIVE FUTURES ENGINE</span>
    <span>DATA SIMULATION ONLY · NOT FINANCIAL ADVICE (NFA)</span>
  </div>
</div>
<script>
{bull_js}
try {{
  const cv = document.getElementById('bull-thumb-cv');
  if (cv && typeof window.renderCyberBull3D === 'function') {{
    window.renderCyberBull3D('bull-thumb-cv', 1.2, '{html.escape(bull_mood)}', {{ phase: 0.25, showRing: true, steamBoost: true }});
  }}
}} catch (e) {{}}
window.__THUMB_READY = true;
</script>
</body>
</html>"""


def render_signal_thumbnail_html(symbol, base_coin, display_tps, coin_meta, icon_b64=None, lang="en"):
    """단일 신호 영상용 5개국어(en/ko/ja/de/zh_tw) 16:9 썸네일 HTML 생성 (조건 비공개 원칙 준수)"""
    canon = canonical_lang(lang) if lang != "en" else "en"
    base = _base_coin_str(base_coin or symbol)
    tp5_pct = 0.0
    tp5_price_str = ""
    if display_tps and len(display_tps) >= 5:
        tp5_pct = to_float(display_tps[4].get("pct"), 0.0)
        tp5_price_str = str(display_tps[4].get("price_str") or "")
    sector = str((coin_meta or {}).get("sector") or "Perpetual Altcoin")

    copy_map = {
        "en": (
            "AI BULL SCANNER · LIVE DETECTION",
            f"MAX TARGET TP5 +{tp5_pct:.0f}%" if tp5_pct > 0 else "TP1-TP5 RESISTANCE MAP",
            "Detection Conditions Revealed Next Video",
        ),
        "ko": (
            "AI 황소 스캐너 · 실시간 포착",
            f"최대 참고목표 TP5 +{tp5_pct:.0f}%" if tp5_pct > 0 else "TP1~TP5 저항 지도",
            "포착 조건은 다음 결과 영상에서 공개!",
        ),
        "ja": (
            "AIブル・スキャナー · リアルタイム検出",
            f"最大参考目標 TP5 +{tp5_pct:.0f}%" if tp5_pct > 0 else "TP1~TP5 レジスタンス",
            "検出条件は今後の結果動画で初公開！",
        ),
        "de": (
            "AI BULL SCANNER · LIVE-SIGNAL",
            f"MAXIMALZIEL TP5 +{tp5_pct:.0f}%" if tp5_pct > 0 else "TP1-TP5 WIDERSTANDSKARTE",
            "Bedingungen werden im Ergebnisvideo enthüllt!",
        ),
        "zh_tw": (
            "AI 牛市掃描器 · 即時偵測",
            f"終極參考目標 TP5 +{tp5_pct:.0f}%" if tp5_pct > 0 else "TP1~TP5 阻力地圖",
            "偵測條件將於後續成果影片公開！",
        ),
    }
    kicker, tp_line, mystery_line = copy_map.get(canon, copy_map["en"])
    badge_html = _coin_badge_html(coin_meta or {"base_coin": base}, icon_b64, size=144)

    body = f"""
  <div style="display:grid;grid-template-columns:1.32fr 0.68fr;gap:42px;align-items:center;flex:1;padding:24px 0">
    <div style="display:flex;flex-direction:column;gap:26px">
      <div style="display:flex;align-items:center;gap:28px">
        {badge_html}
        <div>
          <div style="font-size:28px;font-weight:800;color:#38bdf8;letter-spacing:1px">{html.escape(kicker)}</div>
          <div style="font-size:108px;font-weight:950;line-height:1.0;color:#ffffff;margin-top:6px">${html.escape(base)}<span style="font-size:44px;color:#94a3b8">.USDT</span></div>
          <div style="font-size:24px;color:#cbd5e1;font-weight:700;margin-top:8px">{html.escape(sector)}</div>
        </div>
      </div>
      <div style="background:linear-gradient(90deg, rgba(0,230,118,0.22), rgba(56,189,248,0.14));border:2px solid #00e676;border-radius:22px;padding:26px 34px;box-shadow:0 0 36px rgba(0,230,118,0.22)">
        <div style="font-size:66px;font-weight:950;color:#00e676;line-height:1.1">{html.escape(tp_line)}</div>
        <div style="font-size:32px;font-weight:800;color:#facc15;margin-top:10px">{html.escape(tp5_price_str)}</div>
      </div>
      <div style="display:inline-flex;align-items:center;gap:14px;background:rgba(15,23,42,0.9);border:1.5px solid #facc15;border-radius:16px;padding:18px 26px;font-size:31px;font-weight:800;color:#fef08a">
        <span>🔒 {html.escape(mystery_line)}</span>
      </div>
    </div>
    <div id="bull-thumb-box" style="width:520px;height:560px;background:radial-gradient(circle, rgba(37,99,235,0.24), rgba(5,7,13,0.4));border:2px solid rgba(76,201,240,0.42);border-radius:32px"><canvas id="bull-thumb-cv" width="480" height="520" style="width:100%;height:100%"></canvas></div>
  </div>"""
    html_out = _render_thumbnail_html_shell(body, bull_mood="bullish")
    assert_zero_tip_text(html_out)
    return html_out


def render_report_thumbnail_html(report_bundle, mode="top3", lang="en"):
    """주간/TOP3 리포트 5개국어(en/ko/ja/de/zh_tw) 16:9 썸네일 HTML 생성"""
    canon = canonical_lang(lang) if lang != "en" else "en"
    m = str(mode or report_bundle.get("mode") or "top3").strip().lower()

    if m == "top3":
        picks = list(report_bundle.get("picks") or [])[:3]
        headlines = {
            "en": ("TOP 3 PEAK WINNERS", "SCANNER DETECTION CONDITIONS REVEALED"),
            "ko": ("실전 TOP 3 급등 달성", "스캐너 포착 조건 최초 공개"),
            "ja": ("実績 TOP 3 急騰銘柄", "スキャナー検出条件を初公開"),
            "de": ("TOP 3 PEAK-GEWINNER", "SCANNER-BEDINGUNGEN ENTHÜLLT"),
            "zh_tw": ("實戰 TOP 3 飆漲精選", "掃描器偵測條件首度公開"),
        }
        badge_lbl, title_txt = headlines.get(canon, headlines["en"])
        cards = []
        for idx, p in enumerate(picks, start=1):
            sym = _base_coin_str(p.get("base_coin") or p.get("symbol"))
            peak_pct = to_float(p.get("peak_pct", p.get("max_favorable_pct")), 0.0)
            track_lbl = html.escape(str(p.get("track_short") or p.get("track_type") or "TRACK"))
            icon_html = _coin_badge_html({"base_coin": sym}, p.get("icon_b64"), size=92)
            cards.append(f"""
            <div style="background:rgba(15,23,42,0.92);border:2px solid rgba(0,230,118,0.58);border-radius:24px;padding:26px 24px;display:flex;flex-direction:column;gap:16px;box-shadow:0 0 28px rgba(0,230,118,0.16)">
              <div style="display:flex;align-items:center;justify-content:space-between">
                <span style="font-size:22px;font-weight:900;color:#facc15">#{idx} PEAK</span>
                <span style="font-size:18px;font-weight:800;color:#93c5fd;background:#1e293b;padding:4px 12px;border-radius:999px">{track_lbl}</span>
              </div>
              <div style="display:flex;align-items:center;gap:18px">
                {icon_html}
                <div style="font-size:48px;font-weight:950;color:#ffffff">${html.escape(sym)}</div>
              </div>
              <div style="font-size:56px;font-weight:950;color:#00e676;line-height:1.05">PEAK +{peak_pct:.1f}%</div>
            </div>""")
        cards_html = "".join(cards) or '<div style="color:#94a3b8;font-size:32px">NO PICKS</div>'
        body = f"""
  <div style="display:flex;flex-direction:column;gap:26px;flex:1;justify-content:center">
    <div style="display:flex;align-items:center;justify-content:space-between;gap:28px">
      <div style="flex:1">
        <div style="display:inline-block;padding:10px 22px;border-radius:999px;background:rgba(0,230,118,0.18);border:1.5px solid #00e676;color:#00e676;font-size:25px;font-weight:900;letter-spacing:1px">{html.escape(badge_lbl)}</div>
        <div style="font-size:66px;font-weight:950;line-height:1.12;color:#ffffff;margin-top:16px;text-shadow:0 0 28px rgba(56,189,248,0.35)">{html.escape(title_txt)}</div>
      </div>
      <div id="bull-thumb-box" style="width:320px;height:300px;background:radial-gradient(circle, rgba(250,204,21,0.2), rgba(5,7,13,0.4));border:2px solid rgba(250,204,21,0.45);border-radius:26px"><canvas id="bull-thumb-cv" width="300" height="280" style="width:100%;height:100%"></canvas></div>
    </div>
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:24px">{cards_html}</div>
  </div>"""
        html_out = _render_thumbnail_html_shell(body, bull_mood="bullish")
        assert_zero_tip_text(html_out)
        return html_out

    # monday mode: Left Green TOP 2 PEAK vs Center Bull vs Right Red MISSED 2 · INVALIDATED
    top2 = list(report_bundle.get("top2") or [])[:2]
    missed2 = list(report_bundle.get("missed2") or [])[:2]
    headlines = {
        "en": ("WEEKLY REVIEW: TOP 2 & 2 MISSED LESSONS", "TOP 2 PEAK", "MISSED 2 · INVALIDATED"),
        "ko": ("주간 복기: TOP 2 & 아쉬운 손절 2선", "주간 TOP 2 수익", "아쉬운 무효화 2선 · 복기"),
        "ja": ("週間振り返り: TOP 2 & 惜敗 2銘柄", "週間 TOP 2 PEAK", "惜敗 2銘柄 · 教訓"),
        "de": ("WOCHENRÜCKBLICK: TOP 2 & 2 LEKTIONEN", "TOP 2 PEAK", "VERPASST 2 · LEKTIONEN"),
        "zh_tw": ("每週復盤：TOP 2 與 2 檔遺憾止損教訓", "每週 TOP 2 PEAK", "遺憾止損 2 檔 · 復盤"),
    }
    title_txt, left_hdr, right_hdr = headlines.get(canon, headlines["en"])

    def _side_cards(items, is_win=True):
        out = []
        color = "#00e676" if is_win else "#ff4d6d"
        border = "rgba(0,230,118,0.62)" if is_win else "rgba(255,77,109,0.62)"
        for it in items:
            sym = _base_coin_str(it.get("base_coin") or it.get("symbol"))
            icon_html = _coin_badge_html({"base_coin": sym}, it.get("icon_b64"), size=74)
            if is_win:
                pct = to_float(it.get("peak_pct", it.get("max_favorable_pct")), 0.0)
                pct_str = f"+{pct:.1f}%"
                sub = str(it.get("track_short") or "PEAK WIN")
            else:
                sl_pct = to_float(it.get("sl_pct", it.get("actual_sl_pct")), -6.0)
                if sl_pct > 0:
                    sl_pct = -sl_pct
                post_hi = to_float(it.get("autopsy_post_high_pct"), 0.0)
                pct_str = f"{sl_pct:.1f}%"
                sub = str(it.get("autopsy_type") or "REGRET") + (f" · POST +{post_hi:.0f}%" if post_hi > 0 else "")
            out.append(f"""
            <div style="background:rgba(15,23,42,0.92);border:2px solid {border};border-radius:20px;padding:18px 22px;display:flex;align-items:center;justify-content:space-between;gap:16px">
              <div style="display:flex;align-items:center;gap:16px">
                {icon_html}
                <div>
                  <div style="font-size:38px;font-weight:950;color:#ffffff">${html.escape(sym)}</div>
                  <div style="font-size:19px;font-weight:800;color:#cbd5e1;margin-top:4px">{html.escape(sub)}</div>
                </div>
              </div>
              <div style="font-size:44px;font-weight:950;color:{color}">{html.escape(pct_str)}</div>
            </div>""")
        return "".join(out) or '<div style="color:#94a3b8;font-size:26px">NO DATA</div>'

    left_cards = _side_cards(top2, is_win=True)
    right_cards = _side_cards(missed2, is_win=False)
    extra_css = ".bg-glow{background:radial-gradient(circle at 18% 55%, rgba(0,230,118,0.22), transparent 46%),radial-gradient(circle at 82% 55%, rgba(255,77,109,0.22), transparent 46%);}"
    body = f"""
  <div style="display:flex;flex-direction:column;gap:24px;flex:1;justify-content:center">
    <div style="text-align:center;font-size:56px;font-weight:950;color:#ffffff;letter-spacing:0.5px">{html.escape(title_txt)}</div>
    <div style="display:grid;grid-template-columns:1fr 310px 1fr;gap:24px;align-items:center">
      <div style="display:flex;flex-direction:column;gap:16px">
        <div style="font-size:26px;font-weight:950;color:#00e676;letter-spacing:1px">▲ {html.escape(left_hdr)}</div>
        {left_cards}
      </div>
      <div id="bull-thumb-box" style="width:310px;height:380px;background:radial-gradient(circle, rgba(56,189,248,0.22), rgba(5,7,13,0.45));border:2px solid rgba(56,189,248,0.45);border-radius:26px"><canvas id="bull-thumb-cv" width="290" height="350" style="width:100%;height:100%"></canvas></div>
      <div style="display:flex;flex-direction:column;gap:16px">
        <div style="font-size:26px;font-weight:950;color:#ff4d6d;letter-spacing:1px">▼ {html.escape(right_hdr)}</div>
        {right_cards}
      </div>
    </div>
  </div>"""
    html_out = _render_thumbnail_html_shell(body, bull_mood="spotted", extra_css=extra_css)
    assert_zero_tip_text(html_out)
    return html_out


def render_thumbnail_png_from_html(html_doc, out_png_path, width=VIDEO_W_16X9, height=VIDEO_H_16X9):
    """Playwright Chromium으로 1920x1080 무손실 PNG 썸네일 캡처"""
    assert_zero_tip_text(html_doc)
    os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
    if not _ensure_playwright():
        return False
    tmp_html = None
    try:
        from playwright.sync_api import sync_playwright

        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as hf:
            hf.write(html_doc)
            tmp_html = hf.name
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"])
            try:
                page = browser.new_page(viewport={"width": int(width), "height": int(height)}, device_scale_factor=1.0)
                page.goto(Path(tmp_html).resolve().as_uri(), wait_until="load", timeout=25000)
                page.wait_for_function("window.__THUMB_READY === true", timeout=10000)
                page.wait_for_timeout(120)
                page.screenshot(path=out_png_path, type="png")
                return os.path.exists(out_png_path) and os.path.getsize(out_png_path) > 0
            finally:
                browser.close()
    except Exception as e:
        print(f"[썸네일 렌더링 예외] {out_png_path}: {e}")
        return False
    finally:
        if tmp_html and os.path.exists(tmp_html):
            try:
                os.remove(tmp_html)
            except Exception:
                pass


def build_signal_youtube_meta_i18n(recipe_doc):
    """단일 신호 V2용 5개국어(en/ko/ja/de/zh_tw) YouTube 메타 딕셔너리 생성 (조건 비공개 · 팁 0% · 번체 zh-TW)"""
    base = _base_coin_str(recipe_doc.get("base_coin") or recipe_doc.get("symbol"))
    symbol = str(recipe_doc.get("symbol") or f"{base}USDT")
    tps = list(recipe_doc.get("display_tps") or [])
    tp5_pct = to_float(tps[4].get("pct"), 0.0) if len(tps) >= 5 else 0.0
    chapters = list(recipe_doc.get("chapters") or [])
    ts_lines = "\n".join(f"{_fmt_timestamp(c.get('t', 0))} {c.get('label_en', '')}" for c in chapters)

    meta = {
        "en": {
            "title": f"${base}USDT.P Alert · TP1-TP5 Resistance Roadmap (+{tp5_pct:.0f}% Max Ref) | {BRAND_NAME}",
            "description": (
                f"Live breakout structure spotted on ${base}USDT.P ({symbol}).\n"
                f"Check fixed invalidation and multi-tier reference targets TP1 through TP5 (up to +{tp5_pct:.0f}%).\n"
                f"The exact scanner detection conditions will be revealed in our upcoming result video! Subscribe and turn on notifications.\n\n"
                f"Chapters:\n{ts_lines}\n\n"
                f"Data simulation only. Not financial advice (NFA). Follow {WATERMARK_HANDLE}."
            ),
            "tags": [base, symbol, "Crypto", "Bybit", "Futures", "TechnicalAnalysis", "Altcoin", BRAND_NAME],
        },
        "ko": {
            "title": f"${base}USDT.P 실시간 포착 · TP1~TP5 저항 지도 (+{tp5_pct:.0f}% 확장 참고) | {BRAND_NAME}",
            "description": (
                f"${base} ({symbol}) 선물 스캐너 포착 브리핑 및 TP1~TP5 참고 저항 지도입니다.\n"
                f"이 종목이 스캐너에 감지된 정확한 조건은 추후 결과 영상에서 최초 공개 예정입니다! 팔로우 + 알림설정 부탁드립니다.\n\n"
                f"타임라인:\n{ts_lines}\n\n"
                f"본 영상은 투자 권유가 아닌 데이터 기반 참고 시뮬레이션입니다(NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "바이비트", "알트코인", "선물분석", "차트분석", BRAND_NAME],
        },
        "ja": {
            "title": f"${base}USDT.P 速報 · TP1~TP5 レジスタンス目標 (+{tp5_pct:.0f}% 参考) | {BRAND_NAME}",
            "description": (
                f"${base} ({symbol}) リアルタイム検出アラートとTP1〜TP5参考目標ライン。\n"
                f"この銘柄がスキャナーに検出された正確な条件は、今後の結果動画で初公開予定です！フォローと通知オンをお忘れなく。\n\n"
                f"チャプター:\n{ts_lines}\n\n"
                f"投資助言ではありません(NFA)。データ分析シミュレーションです。{WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "仮想通貨", "バイビット", "アルトコイン", "テクニカル分析", BRAND_NAME],
        },
        "de": {
            "title": f"${base}USDT.P Signal · TP1-TP5 Widerstandskarte (+{tp5_pct:.0f}% Max) | {BRAND_NAME}",
            "description": (
                f"Live-Erkennung für ${base} ({symbol}) mit fester Invalidierung und TP1-TP5 Referenzzielen (+{tp5_pct:.0f}%).\n"
                f"Die genauen Scanner-Bedingungen werden im kommenden Ergebnisvideo enthüllt! Jetzt abonnieren.\n\n"
                f"Kapitel:\n{ts_lines}\n\n"
                f"Keine Anlageberatung (NFA). Nur Datensimulation. {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "Krypto", "Bybit", "Futures", "Chartanalyse", "Altcoin", BRAND_NAME],
        },
        "zh_tw": {
            "title": f"${base}USDT.P 即時偵測 · TP1~TP5 阻力目標地圖 (+{tp5_pct:.0f}% 參考) | {BRAND_NAME}",
            "description": (
                f"${base} ({symbol}) 掃描器即時偵測播報，整理失效止損線與 TP1 至 TP5 參考阻力目標 (+{tp5_pct:.0f}%)。\n"
                f"此幣種被掃描器偵測到的關鍵條件，將於後續成果影片首度公開！歡迎訂閱並開啟通知。\n\n"
                f"章節時間軸：\n{ts_lines}\n\n"
                f"純屬量化數據模擬，不構成任何投資建議 (NFA)。{WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "加密貨幣", "Bybit", "合約交易", "技術分析", "山寨幣", BRAND_NAME],
        },
    }
    for lang_key, block in meta.items():
        assert_zero_tip_text(block["title"])
        assert_zero_tip_text(block["description"])
    if contains_simplified_cn(meta["zh_tw"]["title"] + meta["zh_tw"]["description"]):
        raise ValueError("Simplified Chinese character detected in zh_tw metadata")
    return meta


def build_report_youtube_meta_i18n(report_bundle, mode="top3"):
    """TOP3 / 월요 복기 리포트용 5개국어 YouTube 메타 딕셔너리 생성 (팁 0% · 번체 zh-TW)"""
    m = str(mode or report_bundle.get("mode") or "top3").strip().lower()
    date_str = str(report_bundle.get("date_str") or datetime.now(KST).strftime("%Y-%m-%d"))
    chapters = list(report_bundle.get("chapters") or [])
    ts_lines = "\n".join(f"{_fmt_timestamp(c.get('t', 0))} {c.get('label_en', '')}" for c in chapters)

    if m == "top3":
        picks = list(report_bundle.get("picks") or [])[:3]
        syms_str = ", ".join(f"${_base_coin_str(p.get('base_coin') or p.get('symbol'))}" for p in picks) or "$ALT"
        meta = {
            "en": {
                "title": f"TOP 3 PEAK WINNERS ({syms_str}) · Scanner Conditions Revealed | {BRAND_NAME}",
                "description": (
                    f"Realized PEAK showcase ({date_str}): {syms_str}.\n"
                    f"Watch the original Before snapshot, live Bybit candle replay past TP1-TP3, and full scanner condition reveal at TP3.\n\n"
                    f"Chapters:\n{ts_lines}\n\n"
                    f"Data review only. Not financial advice (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Crypto", "Bybit", "Top3", "Altcoins", "QuantScanner", BRAND_NAME],
            },
            "ko": {
                "title": f"실전 TOP 3 급등 달성 ({syms_str}) · 스캐너 포착 조건 공개 | {BRAND_NAME}",
                "description": (
                    f"{date_str} 기준 최고 수익률 TOP 3 ({syms_str}) 실전 복기입니다.\n"
                    f"Before 스냅샷부터 TP1~TP3 실전 캔들 리플레이, 그리고 TP3 달성 시점의 실제 스캐너 포착 조건까지 모두 공개합니다.\n\n"
                    f"타임라인:\n{ts_lines}\n\n"
                    f"본 영상은 투자 권유가 아닌 데이터 복기 시뮬레이션입니다(NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["바이비트", "알트코인", "TOP3", "퀀트스캐너", "실전복기", BRAND_NAME],
            },
            "ja": {
                "title": f"実績 TOP 3 急騰達成 ({syms_str}) · 検出条件を公開 | {BRAND_NAME}",
                "description": (
                    f"{date_str} 実績ハイライト ({syms_str})。\n"
                    f"検出前スナップショットからTP1〜TP3リプレイ、そしてTP3到達時のスキャナー検出条件を公開します。\n\n"
                    f"チャプター:\n{ts_lines}\n\n"
                    f"投資助言ではありません(NFA)。{WATERMARK_HANDLE}"
                ),
                "tags": ["仮想通貨", "バイビット", "アルトコイン", "週間レビュー", BRAND_NAME],
            },
            "de": {
                "title": f"TOP 3 PEAK-GEWINNER ({syms_str}) · Scanner-Bedingungen enthüllt | {BRAND_NAME}",
                "description": (
                    f"Performance-Showcase ({date_str}) für {syms_str}: Before-Snapshot, Live-Kerzen-Replay und vollständige Bedingungsanalyse bei TP3.\n\n"
                    f"Kapitel:\n{ts_lines}\n\n"
                    f"Keine Anlageberatung (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Krypto", "Bybit", "Top3", "Futures", "Scanner", BRAND_NAME],
            },
            "zh_tw": {
                "title": f"實戰 TOP 3 飆漲精選 ({syms_str}) · 掃描器偵測條件公開 | {BRAND_NAME}",
                "description": (
                    f"{date_str} 實戰精選復盤 ({syms_str})。\n"
                    f"完整呈現偵測前快照、Bybit 實戰 K 線回放，以及突破 TP3 時公開的掃描器關鍵條件。\n\n"
                    f"章節時間軸：\n{ts_lines}\n\n"
                    f"純屬量化數據復盤，不構成任何投資建議 (NFA)。{WATERMARK_HANDLE}"
                ),
                "tags": ["加密貨幣", "Bybit", "山寨幣", "量化復盤", "技術分析", BRAND_NAME],
            },
        }
    else:
        top2 = list(report_bundle.get("top2") or [])[:2]
        missed2 = list(report_bundle.get("missed2") or [])[:2]
        w_str = ", ".join(f"${_base_coin_str(p.get('base_coin') or p.get('symbol'))}" for p in top2) or "TOP2"
        m_str = ", ".join(f"${_base_coin_str(p.get('base_coin') or p.get('symbol'))}" for p in missed2) or "MISSED2"
        meta = {
            "en": {
                "title": f"Weekly Review ({date_str}): TOP 2 ({w_str}) & 2 Missed Lessons ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"Weekly quantitative postmortem ({date_str}): TOP 2 PEAK winners ({w_str}) + 2 highest-regret invalidations ({m_str}).\n"
                    f"Full replay, post-SL path check, and next-week focus.\n\n"
                    f"Chapters:\n{ts_lines}\n\n"
                    f"Data review only. Not financial advice (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Crypto", "WeeklyReview", "Bybit", "Postmortem", "RiskManagement", BRAND_NAME],
            },
            "ko": {
                "title": f"주간 복기 ({date_str}): TOP 2 ({w_str}) & 아쉬운 손절 2선 ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"{date_str} 주간 정량 리포트입니다. 최고 수익 TOP 2 ({w_str}) 포착 조건 공개 및 가장 아쉬운 무효화 2선 ({m_str}) 사후 부검 교훈을 정리합니다.\n\n"
                    f"타임라인:\n{ts_lines}\n\n"
                    f"본 영상은 투자 권유가 아닌 데이터 복기입니다(NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["주간리포트", "사후부검", "바이비트", "리스크관리", BRAND_NAME],
            },
            "ja": {
                "title": f"週間振り返り ({date_str}): TOP 2 ({w_str}) & 惜敗 2銘柄 ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"{date_str} 週間定量レビュー：TOP 2 急騰銘柄 ({w_str}) と損切り後の反発など惜敗2銘柄 ({m_str}) の検証教訓。\n\n"
                    f"チャプター:\n{ts_lines}\n\n"
                    f"投資助言ではありません(NFA)。{WATERMARK_HANDLE}"
                ),
                "tags": ["週間レビュー", "仮想通貨", "バイビット", "リスク管理", BRAND_NAME],
            },
            "de": {
                "title": f"Wochenrückblick ({date_str}): TOP 2 ({w_str}) & 2 Lektionen ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"Wöchentliche Quant-Analyse ({date_str}): Die besten 2 Gewinner ({w_str}) und 2 schmerzhafte Fehlausbrüche ({m_str}) im Detail.\n\n"
                    f"Kapitel:\n{ts_lines}\n\n"
                    f"Keine Anlageberatung (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Wochenrückblick", "Krypto", "Bybit", "Risikomanagement", BRAND_NAME],
            },
            "zh_tw": {
                "title": f"每週復盤 ({date_str})：TOP 2 ({w_str}) 與 2 檔遺憾止損教訓 ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"{date_str} 每週量化覆盤：解析本週最佳 2 檔強勢幣種 ({w_str}) 偵測條件，以及 2 檔遺憾止損 ({m_str}) 的後續走勢與風控教訓。\n\n"
                    f"章節時間軸：\n{ts_lines}\n\n"
                    f"純屬量化數據復盤，不構成任何投資建議 (NFA)。{WATERMARK_HANDLE}"
                ),
                "tags": ["每週復盤", "加密貨幣", "Bybit", "風險控管", "山寨幣", BRAND_NAME],
            },
        }

    for lang_key, block in meta.items():
        assert_zero_tip_text(block["title"])
        assert_zero_tip_text(block["description"])
    if contains_simplified_cn(meta["zh_tw"]["title"] + meta["zh_tw"]["description"]):
        raise ValueError("Simplified Chinese character detected in zh_tw report metadata")
    return meta


def write_youtube_meta_files(meta_dict, out_dir):
    """5개국어 메타 txt + json 저장"""
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "youtube_meta_i18n.json")
    txt_path = os.path.join(out_dir, "youtube_meta_i18n.txt")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(meta_dict, jf, ensure_ascii=False, indent=2)

    blocks = []
    for lang_key in META_LANGS:
        blk = meta_dict.get(lang_key) or {}
        tags_str = ", ".join(blk.get("tags") or [])
        blocks.append(
            f"================ [{lang_key.upper()}] ================\n"
            f"TITLE:\n{blk.get('title', '')}\n\n"
            f"DESCRIPTION:\n{blk.get('description', '')}\n\n"
            f"TAGS:\n{tags_str}\n"
        )
    full_txt = "\n".join(blocks)
    assert_zero_tip_text(full_txt)
    with open(txt_path, "w", encoding="utf-8") as tf:
        tf.write(full_txt)
    return txt_path, json_path


def _synthesize_lang_mixed_audio(segments, bed_wav_path, total_sec, out_mp3_path, lang):
    """공용 SFX/BGM 베드(bed_wav_path) 위에 특정 언어 TTS 세그먼트만 합성·믹싱"""
    canon = canonical_lang(lang)
    tts_key = "tts_ja" if canon == "ja" else f"tts_{canon}"
    with tempfile.TemporaryDirectory() as tmpdir:
        tts_tracks = []
        for idx, sg in enumerate(segments):
            txt = str(sg.get(tts_key) or sg.get("tts_en") or "").strip()
            if not txt:
                continue
            assert_zero_tip_text(txt)
            t0 = to_float(sg.get("t0"), 0.0)
            t1 = to_float(sg.get("t1"), t0 + 3.0)
            slot_sec = max(1.0, t1 - t0)
            seg_mp3 = os.path.join(tmpdir, f"{canon}_{idx:02d}.mp3")
            ok_v, _, err_v = synth_bull_voice_v2(txt, seg_mp3, lang=canon, max_slot_sec=slot_sec, fixed_atempo=1.10)
            if ok_v:
                tts_tracks.append((seg_mp3, t0, 1.0))
            elif err_v:
                print(f"[MLA TTS 경고] {canon} seg#{idx}: {err_v}")
        ok_m, err_m = mix_bed_with_tts_track(
            bed_wav_path,
            tts_tracks,
            total_sec=to_float(total_sec, 102.0),
            out_audio_path=out_mp3_path,
            codec="mp3",
            bitrate="192k",
        )
        return ok_m, err_m


def build_signal_mla_pack(
    recipe_json_path,
    out_dir,
    langs=DEFAULT_MLA_LANGS,
    synth_audio=True,
    render_thumbs=True,
):
    """
    audio_recipes/{SYM}_{TS}_signal.json을 읽어 영상 재렌더링 없이
    ko/ja/de/zh_tw 4개국어 더빙 오디오 + 5개국어 메타 + 4개국어 썸네일 생성.
    """
    with open(recipe_json_path, "r", encoding="utf-8") as rf:
        recipe = json.load(rf)

    symbol = str(recipe.get("symbol") or "UNKNOWNUSDT").upper()
    base = _base_coin_str(recipe.get("base_coin") or symbol)
    total_sec = to_float(recipe.get("total_sec"), 102.0)
    coin_meta = dict(recipe.get("coin_meta") or {"symbol": symbol, "base_coin": base})
    display_tps = list(recipe.get("display_tps") or [])
    segments = list(recipe.get("segments") or [])
    sfx_schedule = list(recipe.get("sfx_schedule") or [])

    os.makedirs(out_dir, exist_ok=True)
    bed_wav_path = os.path.join(out_dir, "sfx_bgm_bed.wav")
    audio_files = {}
    thumb_files = {}
    errors = []

    if synth_audio:
        with tempfile.TemporaryDirectory() as sfx_tmp:
            sfx_pack = generate_sfx_pack_v2(sfx_tmp, total_sec=total_sec)
            sfx_tracks = []
            for item in sfx_schedule:
                key = str(item.get("key") or "")
                if key in sfx_pack and key != "bgm":
                    sfx_tracks.append((sfx_pack[key], to_float(item.get("at"), 0.0), to_float(item.get("vol"), 0.5)))
            ok_bed, err_bed = render_bgm_sfx_bed(
                bed_wav_path,
                total_sec=total_sec,
                sfx_tracks=sfx_tracks,
                bgm_wav=sfx_pack.get("bgm"),
                bgm_vol=0.14,
            )
            if not ok_bed:
                errors.append(f"bed:{err_bed}")
        if os.path.exists(bed_wav_path):
            for lang in langs:
                canon = canonical_lang(lang)
                out_mp3 = os.path.join(out_dir, f"audio_{canon}.mp3")
                ok_m, err_m = _synthesize_lang_mixed_audio(segments, bed_wav_path, total_sec, out_mp3, canon)
                if ok_m and os.path.exists(out_mp3):
                    audio_files[canon] = out_mp3
                else:
                    errors.append(f"audio_{canon}:{err_m}")

    meta_dict = build_signal_youtube_meta_i18n(recipe)
    meta_txt_path, meta_json_path = write_youtube_meta_files(meta_dict, out_dir)

    icon_b64 = None
    if render_thumbs and coin_meta.get("icon_url"):
        icon_b64 = download_coin_icon_b64(coin_meta.get("icon_url"))

    for lang in langs:
        canon = canonical_lang(lang)
        thumb_html = render_signal_thumbnail_html(symbol, base, display_tps, coin_meta, icon_b64=icon_b64, lang=canon)
        if render_thumbs:
            out_png = os.path.join(out_dir, f"thumb_{canon}.png")
            if render_thumbnail_png_from_html(thumb_html, out_png):
                thumb_files[canon] = out_png
            else:
                errors.append(f"thumb_{canon}:render_failed")

    return {
        "symbol": symbol,
        "base_coin": base,
        "out_dir": out_dir,
        "bed_wav_path": bed_wav_path if os.path.exists(bed_wav_path) else "",
        "audio_files": audio_files,
        "thumb_files": thumb_files,
        "meta_txt_path": meta_txt_path,
        "meta_json_path": meta_json_path,
        "meta_i18n": meta_dict,
        "errors": errors,
    }


def build_report_mla_pack(
    report_script_bundle,
    bed_wav_path,
    total_sec,
    out_dir,
    mode="top3",
    langs=DEFAULT_MLA_LANGS,
    synth_audio=True,
    render_thumbs=True,
):
    """
    주간/TOP3 리포트가 이미 생성한 sfx_bgm_bed.wav를 그대로 재사용하여
    ko/ja/de/zh_tw 4개국어 더빙 오디오 + 5개국어 메타 + 4개국어 썸네일 생성.
    """
    os.makedirs(out_dir, exist_ok=True)
    m = str(mode or report_script_bundle.get("mode") or "top3").strip().lower()
    segments = list(report_script_bundle.get("segments") or [])
    thumb_prefix = _thumb_prefix_for_mode(m)
    audio_files = {}
    thumb_files = {}
    errors = []

    if synth_audio and bed_wav_path and os.path.exists(bed_wav_path):
        for lang in langs:
            canon = canonical_lang(lang)
            out_mp3 = os.path.join(out_dir, f"audio_{canon}.mp3")
            ok_m, err_m = _synthesize_lang_mixed_audio(segments, bed_wav_path, total_sec, out_mp3, canon)
            if ok_m and os.path.exists(out_mp3):
                audio_files[canon] = out_mp3
            else:
                errors.append(f"audio_{canon}:{err_m}")

    meta_dict = build_report_youtube_meta_i18n(report_script_bundle, mode=m)
    meta_txt_path, meta_json_path = write_youtube_meta_files(meta_dict, out_dir)

    for lang in langs:
        canon = canonical_lang(lang)
        thumb_html = render_report_thumbnail_html(report_script_bundle, mode=m, lang=canon)
        if render_thumbs:
            out_png = os.path.join(out_dir, f"{thumb_prefix}_{canon}.png")
            if render_thumbnail_png_from_html(thumb_html, out_png):
                thumb_files[canon] = out_png
            else:
                errors.append(f"{thumb_prefix}_{canon}:render_failed")

    return {
        "mode": m,
        "out_dir": out_dir,
        "bed_wav_path": bed_wav_path,
        "audio_files": audio_files,
        "thumb_files": thumb_files,
        "meta_txt_path": meta_txt_path,
        "meta_json_path": meta_json_path,
        "meta_i18n": meta_dict,
        "errors": errors,
    }


def find_latest_signal_recipe(symbol_arg, recipes_dir=RECIPES_DIR):
    """audio_recipes/ 폴더에서 해당 심볼의 최신 *_signal.json 탐색"""
    if not os.path.isdir(recipes_dir):
        return None
    want = str(symbol_arg or "").upper().strip()
    if want and not want.endswith("USDT"):
        want_usdt = f"{want}USDT"
    else:
        want_usdt = want
    candidates = sorted(glob.glob(os.path.join(recipes_dir, "*_signal.json")), reverse=True)
    if want_usdt:
        matched = [
            p for p in candidates
            if os.path.basename(p).upper().startswith(f"{want_usdt}_")
            or os.path.basename(p).upper().startswith(f"{want}_")
        ]
        if matched:
            return max(matched, key=lambda p: (os.path.getmtime(p), p))
        return None
    return max(candidates, key=lambda p: (os.path.getmtime(p), p)) if candidates else None


def _dispatch_mla_telegram_summary(pack_res):
    sym = pack_res.get("base_coin") or pack_res.get("symbol") or "ALT"
    langs_ok = ", ".join(sorted((pack_res.get("audio_files") or {}).keys())) or "none"
    summary_msg = (
        f"🌍 [MLA Dub Pack 완료] ${sym}\n"
        f"- 출력 폴더: {pack_res.get('out_dir', '')}\n"
        f"- 생성 오디오 트랙: {langs_ok}\n"
        f"- 메타 파일: youtube_meta_i18n.txt / .json (5개국어 · 번체 zh-TW · 팁 0%)"
    )
    notifier.send_telegram_single(summary_msg)
    for lang_key, thumb_path in sorted((pack_res.get("thumb_files") or {}).items()):
        try:
            with open(thumb_path, "rb") as tf:
                img_bytes = tf.read()
            notifier.send_telegram_photo_with_caption(img_bytes, caption_text=f"🖼️ ${sym} MLA Thumbnail ({lang_key})")
        except Exception as e:
            print(f"[MLA 텔레그램 썸네일 전송 경고] {lang_key}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Build 4-language MLA audio + 5-language metadata + 4-language thumbnails.")
    parser.add_argument("--symbol", default="", help="Base coin or symbol (e.g. SOON or SOONUSDT)")
    parser.add_argument("--recipe", default="", help="Optional explicit path to *_signal.json")
    parser.add_argument("--out-root", default=".", help="Workspace output root")
    parser.add_argument("--langs", default="ko,ja,de,zh_tw", help="Comma-separated target MLA languages")
    parser.add_argument("--no-telegram", action="store_true", help="Skip Telegram notification")
    args = parser.parse_args()

    recipes_dir = os.path.join(args.out_root, RECIPES_DIR)
    recipe_path = args.recipe or find_latest_signal_recipe(args.symbol, recipes_dir=recipes_dir)
    if not recipe_path or not os.path.exists(recipe_path):
        print(f"[mla_audio_builder] 레시피 JSON을 찾을 수 없습니다 (symbol={args.symbol}, dir={recipes_dir})")
        raise SystemExit(1)

    with open(recipe_path, "r", encoding="utf-8") as rf:
        rec_meta = json.load(rf)
    sym = _base_coin_str(rec_meta.get("base_coin") or rec_meta.get("symbol") or args.symbol or "ALT")
    day_tag = datetime.now(KST).strftime("%Y%m%d")
    out_dir = os.path.join(args.out_root, MLA_OUTPUTS_DIR, f"{sym}_{day_tag}")
    langs = tuple(canonical_lang(x.strip()) for x in str(args.langs).split(",") if x.strip()) or DEFAULT_MLA_LANGS

    res = build_signal_mla_pack(recipe_path, out_dir=out_dir, langs=langs)
    print(f"[mla_audio_builder] 완료: {json.dumps({'out_dir': res['out_dir'], 'audio': list(res['audio_files'].keys()), 'thumbs': list(res['thumb_files'].keys()), 'errors': res['errors']}, ensure_ascii=False)}")
    if not args.no_telegram:
        _dispatch_mla_telegram_summary(res)


if __name__ == "__main__":
    main()
