import os
import html
import time
import json
import tempfile
import threading
import requests
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

from config import (
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    FIXED_SL_PCT,
    LONGTERM_SL_PCT,
    KST,
    to_float,
    sanitize_public_log,
)
from video_assets_3d import (
    BRAND_NAME,
    WATERMARK_HANDLE,
    CHART_CSS_W,
    CHART_CSS_H,
    TOPBAR_H,
    CHART_BOX_H,
    BOTTOM_PANEL_H,
    FOOTER_H,
    VIDEO_W,
    VIDEO_H,
)

# 1단계 분할 모듈 re-export (기존 scanner.py import 100% 무중단 호환)
from post_templates import (  # noqa: F401
    SCHEME,
    VIDEO_FOOTER_NFA_KR,
    VIDEO_FOOTER_NFA_EN,
    X_POST_DISCLAIMER,
    RUMBLE_DISCLAIMER_EN,
    clean_url,
    _safe_retry_after,
    _safe_tp_triplet,
    fmt_price,
    _fmt_market_cap,
    _fmt_hold_duration,
    build_briefing_message,
    build_x_hook_triplet,
    build_x_hook_pair,
    build_x_hook_line,
    build_x_post_message,
    build_rumble_signal_post_message,
    build_rumble_profit_post_message,
    build_x_intent_reply_markup,
)
from video_signal import (  # noqa: F401
    _get_lw_charts_script_tags,
    _ensure_playwright,
    fetch_exact_bybit_klines,
    _load_signal_chart_df,
    generate_signal_chart_video_bytes as _gen_signal_video_impl,
    get_signal_video_error,
)
from video_replay import (  # noqa: F401
    generate_profit_replay_videos_bundle as _gen_replay_bundle_impl,
    generate_profit_replay_video_bytes as _gen_replay_single_impl,
    get_replay_video_error,
)

LAST_VIDEO_ERROR = ""
_VIDEO_ERR_TLS = threading.local()
_VIDEO_ERR_LOCK = threading.Lock()


def _set_video_error(msg=""):
    global LAST_VIDEO_ERROR
    val = str(msg or "")
    _VIDEO_ERR_TLS.msg = val
    with _VIDEO_ERR_LOCK:
        LAST_VIDEO_ERROR = val


def get_last_video_error():
    """최근 영상 렌더링(포착/리플레이) 또는 텔레그램 전송 오류 메시지 반환"""
    tls_err = str(getattr(_VIDEO_ERR_TLS, "msg", "") or "")
    if tls_err:
        return tls_err
    if hasattr(_VIDEO_ERR_TLS, "msg"):
        return get_replay_video_error() or get_signal_video_error()
    with _VIDEO_ERR_LOCK:
        g_err = LAST_VIDEO_ERROR
    return g_err or get_replay_video_error() or get_signal_video_error()


def generate_signal_chart_video_bytes(res, lang="kr_jp"):
    """포착 차트 영상 생성 래퍼 (스레드 안전 오류 상태 동기화)"""
    _set_video_error("")
    out = _gen_signal_video_impl(res, lang=lang)
    if out is None:
        _set_video_error(get_signal_video_error())
    return out


def generate_profit_replay_videos_bundle(close_info, include_clean=True, lang="kr_jp"):
    """사후 추적 리플레이 영상 생성 래퍼 (스레드 안전 오류 상태 동기화)"""
    _set_video_error("")
    out = _gen_replay_bundle_impl(close_info, include_clean=include_clean, lang=lang)
    if out is None:
        _set_video_error(get_replay_video_error())
    return out


def generate_profit_replay_video_bytes(close_info, lang="kr_jp"):
    """단일 영상 호환 래퍼"""
    bundle = generate_profit_replay_videos_bundle(close_info, include_clean=False, lang=lang)
    if isinstance(bundle, dict):
        return bundle.get("voiced") or bundle.get("clean")
    return None


# =============================================================================
# 1. 정적 초고화질 PNG 폴백 렌더러 (1920x2560 · @BCS_scanner · 눈금/저항선 규칙 통일)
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
      <div class="cc-box"><span class="cc-k">전략무효화</span><span class="cc-v" style="color:#ef476f">${fmt_price(sl_p)}</span></div>
      <div class="cc-box"><span class="cc-k">1차 · 2차 저항</span><span class="cc-v" style="color:#4cc9f0">${fmt_price(tp1_p)} / ${fmt_price(tp2_p)}</span></div>
      <div class="cc-box"><span class="cc-k">3차 저항선</span><span class="cc-v" style="color:#ffd166">${fmt_price(tp3_p)}</span></div>
    </div>
  </div>
  <div class="tv-footer"><span>{html.escape(VIDEO_FOOTER_NFA_KR)}</span><span>{html.escape(WATERMARK_HANDLE)}</span></div>
</div><script>
const lowPiv={low_piv},highPiv={high_piv},upComp={up_comp},downComp={down_comp},decimals={decimals};
function invScale(y){{if(y>highPiv)return highPiv+(y-highPiv)/Math.max(upComp,1e-6);if(y<lowPiv)return lowPiv-(lowPiv-y)/Math.max(downComp,1e-6);return y;}}
function fmtReal(val){{const p=invScale(val);if(p<=0)return '0.0000';return p>=1000?p.toLocaleString('en-US',{{minimumFractionDigits:2,maximumFractionDigits:2}}):p.toFixed(decimals);}}
const pf={{type:'custom',minMove:{min_move},formatter:fmtReal}};
const chart=LightweightCharts.createChart(document.getElementById('chart-box'),{{width:960,height:{CHART_BOX_H},layout:{{background:{{type:'solid',color:'#0b101d'}},textColor:'#d1d4dc'}},grid:{{vertLines:{{color:'#162033'}},horzLines:{{color:'#162033'}}}},watermark:{{visible:true,fontSize:60,horzAlign:'center',vertAlign:'center',color:'rgba(209,212,220,0.13)',text:'{WATERMARK_HANDLE}',fontStyle:'bold'}},rightPriceScale:{{borderColor:'#24304a',ticksVisible:true,minimumWidth:78}},timeScale:{{borderColor:'#24304a',timeVisible:true}},localization:{{locale:'en-US',priceFormatter:fmtReal}}}});
const cs=chart.addCandlestickSeries({{upColor:'#26a69a',downColor:'#ef5350',borderUpColor:'#26a69a',borderDownColor:'#ef5350',wickUpColor:'#26a69a',wickDownColor:'#ef5350',priceLineVisible:false,lastValueVisible:false,priceFormat:pf}});
const cData={json.dumps(candles_js)};
cs.setData([...cData,...{json.dumps(whitespace_js)}]);
cs.setMarkers([{{time:cData[cData.length-1].time,position:'belowBar',color:'#00e676',shape:'arrowUp',text:'DETECT',size:2}}]);
chart.addLineSeries({{color:'#00e5ff',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false,priceFormat:pf}}).setData({json.dumps(ma5_js)});
chart.addLineSeries({{color:'#ffd166',lineWidth:1.8,priceLineVisible:false,lastValueVisible:false,priceFormat:pf}}).setData({json.dumps(ma9_js)});
chart.addLineSeries({{color:'#2962ff',lineWidth:2.2,priceLineVisible:false,lastValueVisible:false,priceFormat:pf}}).setData({json.dumps(ma20_js)});
[{{p:{_fwd(tp3_p)},c:'#ffd166',t:''}},{{p:{_fwd(tp2_p)},c:'#06d6a0',t:''}},{{p:{_fwd(tp1_p)},c:'#4cc9f0',t:''}},{{p:{_fwd(sl_p)},c:'#ef476f',t:'전략무효화'}}].forEach(x=>cs.createPriceLine({{price:x.p,color:x.c,lineWidth:2,lineStyle:2,axisLabelVisible:true,title:x.t}}));
chart.addLineSeries({{color:'rgba(0,0,0,0)',lineWidth:1,priceLineVisible:false,lastValueVisible:false,priceFormat:pf}}).setData([{{time:cData[0].time,value:{y_bot_bound}}},{{time:cData[cData.length-1].time,value:{y_top_bound}}}]);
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
# 2. 텔레그램 발송기 (텍스트 · 무손실 PNG · 풀HD MP4)
# =============================================================================
def _split_telegram_chunks(text, limit=3950):
    s = str(text or "")
    if len(s) <= limit:
        return [s]
    chunks, cur, cur_len = [], [], 0
    for line in s.splitlines(keepends=True):
        if len(line) > limit:
            if cur:
                chunks.append("".join(cur).rstrip())
                cur, cur_len = [], 0
            for idx in range(0, len(line), limit):
                chunks.append(line[idx : idx + limit])
            continue
        if cur_len + len(line) > limit and cur:
            chunks.append("".join(cur).rstrip())
            cur, cur_len = [line], len(line)
        else:
            cur.append(line)
            cur_len += len(line)
    if cur:
        chunks.append("".join(cur).rstrip())
    return [c for c in chunks if c]


def send_telegram_single(text, reply_markup=None, parse_mode=None):
    token = (TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    if not text or not token or not chat_id:
        return False
    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendMessage")
    chunks = _split_telegram_chunks(text, 3950) if not parse_mode else [str(text)[:4090]]
    ok_all = True
    for ci, chunk in enumerate(chunks):
        payload = {"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True}
        if reply_markup and ci == len(chunks) - 1:
            payload["reply_markup"] = reply_markup
        if parse_mode:
            payload["parse_mode"] = str(parse_mode)
        sent = False
        for attempt in range(3):
            try:
                resp = requests.post(url, json=payload, timeout=12)
                if resp.status_code == 200:
                    sent = True
                    break
                if resp.status_code == 429:
                    time.sleep(min(_safe_retry_after(resp, 3), 30) + 0.5)
                    continue
                safe_body = sanitize_public_log(resp.text)[:160]
                if resp.status_code == 400 and "parse_mode" in payload:
                    print(f"[sendMessage HTML 경고] {safe_body} -> 평문 폴백")
                    payload.pop("parse_mode", None)
                    continue
                print(f"[sendMessage 오류 {attempt + 1}/3] HTTP {resp.status_code}: {safe_body}")
                if resp.status_code in (400, 401, 403, 413):
                    break
            except Exception as e:
                print(f"[sendMessage 예외 {attempt + 1}/3] {sanitize_public_log(e)[:180]}")
            time.sleep(1.0)
        if not sent:
            ok_all = False
    return ok_all


def send_telegram_photo_with_caption(photo_bytes, caption_text="", reply_markup=None):
    """썸네일·차트 PNG 전송 (9.5MB 이하 sendPhoto 우선 -> 모바일 갤러리 1탭/자동 저장 지원, 실패·대용량 시 sendDocument 폴백)"""
    token = (TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    if not photo_bytes or not token or not chat_id:
        return False
    if len(photo_bytes) >= 49 * 1024 * 1024:
        print(f"[sendPhoto/HD차트 용량초과 스킵] {len(photo_bytes) / (1024*1024):.1f}MB")
        return False

    # 9.5MB 이하는 sendPhoto 우선 전송 (모바일 텔레그램 갤러리 바로 저장 & 자동 저장 호환)
    if len(photo_bytes) < int(9.5 * 1024 * 1024):
        photo_url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendPhoto")
        for attempt in range(3):
            try:
                files = {"photo": ("bcs_thumb_hd.png", photo_bytes, "image/png")}
                data = {"chat_id": chat_id}
                if caption_text:
                    data["caption"] = str(caption_text)[:1000]
                if reply_markup:
                    data["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False) if isinstance(reply_markup, dict) else str(reply_markup)
                resp = requests.post(photo_url, data=data, files=files, timeout=25)
                if resp.status_code == 200:
                    time.sleep(0.7)
                    return True
                if resp.status_code == 429:
                    time.sleep(min(_safe_retry_after(resp, 3), 30) + 0.5)
                    continue
                print(f"[sendPhoto 오류 {attempt + 1}/3] HTTP {resp.status_code}: {sanitize_public_log(resp.text)[:160]}")
                if resp.status_code in (400, 413):
                    break  # 비율/크기 제한 시 무손실 sendDocument 폴백
                if resp.status_code in (401, 403):
                    return False
            except Exception as e:
                print(f"[sendPhoto 예외 {attempt + 1}/3] {sanitize_public_log(e)[:180]}")
            time.sleep(1.2)

    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendDocument")
    for attempt in range(3):
        try:
            files = {"document": ("bcs_chart_hd.png", photo_bytes, "image/png")}
            data = {"chat_id": chat_id}
            if caption_text:
                data["caption"] = str(caption_text)[:1000]
            if reply_markup:
                data["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False) if isinstance(reply_markup, dict) else str(reply_markup)
            resp = requests.post(url, data=data, files=files, timeout=25)
            if resp.status_code == 200:
                time.sleep(0.7)
                return True
            if resp.status_code == 429:
                time.sleep(min(_safe_retry_after(resp, 3), 30) + 0.5)
                continue
            print(f"[sendDocument(HD차트) 오류 {attempt + 1}/3] HTTP {resp.status_code}: {sanitize_public_log(resp.text)[:160]}")
            if resp.status_code in (400, 401, 403, 413):
                break
        except Exception as e:
            print(f"[sendDocument(HD차트) 예외 {attempt + 1}/3] {sanitize_public_log(e)[:180]}")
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
    """세로형/가로형 풀HD MP4 영상을 텔레그램 sendVideo로 전송"""
    token = (TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    if not video_bytes or not token or not chat_id:
        _set_video_error("영상 데이터 또는 텔레그램 토큰/챗ID 누락")
        return False
    if len(video_bytes) >= 49.5 * 1024 * 1024:
        err_sz = f"Telegram 50MB 용량 초과 스킵 ({filename}: {len(video_bytes) / (1024*1024):.1f}MB)"
        _set_video_error(err_sz)
        print(f"[sendVideo 실패] {err_sz}")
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
                data["caption"] = str(caption_text)[:1000]
            if reply_markup:
                data["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False) if isinstance(reply_markup, dict) else str(reply_markup)
            resp = requests.post(url, data=data, files=files, timeout=90)
            if resp.status_code == 200:
                time.sleep(0.8)
                return True
            if resp.status_code == 429:
                time.sleep(min(_safe_retry_after(resp, 3), 30) + 0.5)
                continue
            last_resp_err = f"Telegram HTTP {resp.status_code}: {sanitize_public_log(resp.text)[:160]}"
            print(f"[sendVideo 오류 {attempt + 1}/3] {last_resp_err}")
            if resp.status_code in (400, 401, 403, 413):
                break
        except Exception as e:
            last_resp_err = f"Telegram 전송 예외: {sanitize_public_log(e)[:150]}"
            print(f"[sendVideo 예외 {attempt + 1}/3] {last_resp_err}")
        time.sleep(1.5)
    err_txt = last_resp_err or "Telegram sendVideo 3회 실패"
    _set_video_error(err_txt)
    print(f"[sendVideo 실패] {err_txt}")
    return False


def send_telegram_document(
    file_bytes,
    filename="bcs_mla_pack.zip",
    caption_text="",
    mime_type="application/zip",
    reply_markup=None,
):
    """50MB 이하 ZIP/SRT/MP3/TXT 등 일반 파일 텔레그램 sendDocument 신뢰 전송 (429 재시도 포함)"""
    token = (TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    if not file_bytes or not token or not chat_id:
        return False
    if len(file_bytes) >= 49 * 1024 * 1024:
        print(f"[sendDocument 용량초과 스킵] {filename}: {len(file_bytes) / (1024*1024):.1f}MB")
        return False
    url = clean_url(f"{SCHEME}api.telegram.org/bot{token}/sendDocument")
    for attempt in range(3):
        try:
            files = {"document": (filename, file_bytes, mime_type)}
            data = {"chat_id": chat_id}
            if caption_text:
                data["caption"] = str(caption_text)[:1000]
            if reply_markup:
                data["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False) if isinstance(reply_markup, dict) else str(reply_markup)
            resp = requests.post(url, data=data, files=files, timeout=90)
            if resp.status_code == 200:
                time.sleep(0.8)
                return True
            if resp.status_code == 429:
                time.sleep(min(_safe_retry_after(resp, 3), 30) + 0.5)
                continue
            print(f"[sendDocument 오류 {attempt + 1}/3] HTTP {resp.status_code}: {sanitize_public_log(resp.text)[:160]}")
            if resp.status_code in (400, 401, 403, 413):
                break
        except Exception as e:
            print(f"[sendDocument 예외 {attempt + 1}/3] {sanitize_public_log(e)[:180]}")
        time.sleep(1.5)
    return False


def extract_copy_page_url(reply_markup):
    """텔레그램 인라인 버튼(reply_markup)에서 8개국 다국어 복사 페이지 URL(copy.html#...) 추출."""
    if not isinstance(reply_markup, dict):
        return ""
    rows = reply_markup.get("inline_keyboard") or []
    first_url = ""
    for row in rows:
        if not isinstance(row, list):
            continue
        for btn in row:
            if not isinstance(btn, dict):
                continue
            u = str(btn.get("url") or "").strip()
            if not u:
                continue
            if "copy.html" in u:
                return u
            if not first_url and "studio.youtube.com" not in u and "yt.html" not in u:
                first_url = u
    return first_url


def send_email_mla_pack(
    label,
    copy_page_url="",
    zip_bytes=b"",
    zip_filename="bcs_mla_pack.zip",
    counts=None,
    audio_langs=None,
    is_test=False,
):
    """
    PC 업로드용 Gmail/Naver SMTP 자동 발송:
    - 다국어 복사 페이지 URL + 다국어 자막·더빙 ZIP 첨부만 깔끔하게 발송 (영상 MP4 미첨부)
    - SMTP_USER / SMTP_PASS 시크릿 미설정 시 무음 스킵 (기존 텔레그램 파이프라인 무영향)
    - Gmail 25MB(Base64 포함 실첨부 약 18MB) 초과 시 ZIP 첨부 생략 후 URL만 안전 발송
    """
    import html as _html
    import smtplib
    import ssl
    from email.message import EmailMessage

    smtp_user = (os.getenv("SMTP_USER") or os.getenv("GMAIL_USER") or "").strip()
    smtp_pass = (os.getenv("SMTP_PASS") or os.getenv("GMAIL_APP_PASSWORD") or "").strip()
    if not smtp_user or not smtp_pass:
        return False

    email_to = (os.getenv("EMAIL_TO") or smtp_user).strip()
    if not email_to:
        return False

    smtp_host = (os.getenv("SMTP_HOST") or "").strip()
    if not smtp_host:
        smtp_host = "smtp.naver.com" if smtp_user.lower().endswith("@naver.com") else "smtp.gmail.com"
    try:
        smtp_port = int(os.getenv("SMTP_PORT") or 465)
    except Exception:
        smtp_port = 465

    test_tag = "[테스트] " if is_test else ""
    safe_label = str(label or "B.C.S").strip()
    subject = f"{test_tag}[B.C.S] {safe_label} 다국어 업로드 팩"

    c_map = counts if isinstance(counts, dict) else {}
    _email_lang_map = {
        "en": ("00", "미국(영어)"),
        "ja": ("01", "일본"),
        "de": ("02", "독일"),
        "zh_tw": ("03", "대만(번체)"),
        "es": ("04", "스페인"),
        "ar": ("05", "아랍"),
        "fr": ("06", "프랑스"),
        "ru": ("07", "러시아"),
        "pt_br": ("08", "브라질(포르투갈)"),
    }
    _norm_langs = []
    for _x in (audio_langs or []):
        _k = str(_x or "").strip().lower().replace("-", "_")
        if _k:
            _norm_langs.append(_email_lang_map.get(_k, ("98", str(_x))))
    _norm_langs.sort(key=lambda it: it[0])
    langs_str = ", ".join(lbl for _, lbl in _norm_langs) or "8개국"
    zbytes = bytes(zip_bytes or b"")
    zname = str(zip_filename or "bcs_mla_pack.zip").strip() or "bcs_mla_pack.zip"
    mb = len(zbytes) / (1024 * 1024) if zbytes else 0.0
    max_raw_bytes = 18 * 1024 * 1024  # Gmail 25MB 한도 (Base64 +33% 감안 18MB 안전선)
    can_attach_zip = bool(zbytes and len(zbytes) <= max_raw_bytes)
    zip_too_large = bool(zbytes and len(zbytes) > max_raw_bytes)

    url_clean = str(copy_page_url or "").strip()
    url_line_txt = url_clean if url_clean else "(복사 페이지 URL 없음 — 텔레그램 버튼 확인)"
    if can_attach_zip:
        zip_note_txt = f"첨부 파일: {zname} ({mb:.1f} MB | 더빙 {c_map.get('audio', 0)}개국: {langs_str} | 자막 {c_map.get('srt', 0)}개국 .srt)"
    elif zip_too_large:
        zip_note_txt = f"첨부 생략: {zname} ({mb:.1f} MB > Gmail 18MB 안전 한도) — 압축파일은 텔레그램에서 다운로드해 주세요."
    else:
        zip_note_txt = "첨부 파일: 없음"

    plain_body = (
        f"[B.C.S PC 업로드용 다국어 팩] {safe_label}\n\n"
        f"1) 8개국 다국어 제목·설명·태그 복사 페이지 (PC 브라우저에서 클릭):\n"
        f"{url_line_txt}\n\n"
        f"2) YouTube 스튜디오 (PC):\n"
        f"https://studio.youtube.com\n\n"
        f"3) 압축파일 안내:\n"
        f"{zip_note_txt}\n"
    )

    btn_html = (
        f'<p style="margin:18px 0;">'
        f'<a href="{_html.escape(url_clean, quote=True)}" target="_blank" '
        f'style="display:inline-block;padding:12px 22px;background:#1a73e8;color:#ffffff;'
        f'text-decoration:none;border-radius:8px;font-weight:700;font-size:15px;">'
        f'🌍 8개국 다국어 복사 페이지 열기</a>'
        f' &nbsp; '
        f'<a href="https://studio.youtube.com" target="_blank" '
        f'style="display:inline-block;padding:12px 18px;background:#cc0000;color:#ffffff;'
        f'text-decoration:none;border-radius:8px;font-weight:700;font-size:15px;">'
        f'▶️ YouTube 스튜디오</a>'
        f'</p>'
        if url_clean
        else ""
    )
    html_body = (
        f'<div style="font-family:Segoe UI,Apple SD Gothic Neo,Malgun Gothic,sans-serif;line-height:1.6;color:#202124;">'
        f'<h2 style="margin:0 0 10px 0;">{_html.escape(subject)}</h2>'
        f'{btn_html}'
        f'<p style="margin:10px 0;font-size:13px;color:#5f6368;">{_html.escape(zip_note_txt)}</p>'
        + (
            f'<p style="margin:10px 0;font-size:12px;word-break:break-all;color:#5f6368;">'
            f'직접 링크: <a href="{_html.escape(url_clean, quote=True)}">{_html.escape(url_clean)}</a></p>'
            if url_clean
            else ""
        )
        + '</div>'
    )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = email_to
    msg.set_content(plain_body, charset="utf-8")
    msg.add_alternative(html_body, subtype="html", charset="utf-8")
    if can_attach_zip:
        msg.add_attachment(zbytes, maintype="application", subtype="zip", filename=zname)

    ctx = ssl.create_default_context()
    for attempt in range(2):
        try:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=45, context=ctx) as server:
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
            print(f"[Email MLA 발송 완료] {safe_label} ({zname}, {mb:.1f}MB, attach={can_attach_zip})")
            return True
        except Exception as e:
            print(f"[Email MLA 발송 오류 {attempt + 1}/2] {sanitize_public_log(e)[:180]}")
            time.sleep(1.5)
    return False
# === END OF FILE ===
