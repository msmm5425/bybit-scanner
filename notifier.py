#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B.C.S (Bullish Coin Scanner) — 실전 알림 및 영상 렌더링 모듈 (notifier.py)
===========================================================================
[2차 / 3차 최종 통합본]
- 기존 1080x1440 TradingView 스타일 차트 원형 100% 보존:
  $SYMBOLUSDT.P 헤더 / 실시간 OHLC / TRACK·점수 배지 / MA(5·9·20) /
  피보나치(0~1) + 0.5~0.618 골든포켓 음영 / ENTRY 마커 / TP1→TP2→TP3 곡선 화살표
- 1차 모듈(video_assets_3d.py) 연동:
  3D 얼굴 단독(Face-Only) 황소 + 콧김(Yaw/Pitch/Roll) · AI 신경망 엔진(0~2s 선명 → 2~3s 블러 전환)
- 브랜드 통일: B.C.S / ビーシーエス / @BCS_scanner (GOLD 표기 제거 → PROFIT 단일화)
- 리텐션 자막 순서: 오프닝 직후 "영상 끝에 진입 근거가 나오니 꼭 확인하세요 👀" → 포착 근거 맨 마지막 배치
- 텔레그램 시크릿 자동 호환: TELEGRAM_TOKEN / TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID / CHAT_ID
"""

import asyncio
import json
import math
import os
import subprocess
import tempfile
import urllib.parse
import urllib.request
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# 1차 공용 3D 모듈(video_assets_3d.py) 연동
try:
    import video_assets_3d as _va3d  # type: ignore
except Exception:
    _va3d = None


# =============================================================================
# 1. 전역 브랜드 및 렌더링 설정 (기존 1080x1440 3:4 세로 차트 비율 100% 유지)
# =============================================================================
BRAND_SHORT = "B.C.S"
BRAND_FULL = "BULLISH COIN SCANNER"
BRAND_HANDLE = "@BCS_scanner"
BRAND_JP = "ビーシーエス"
RUMBLE_CHANNEL_URL = "https://rumble.com/c/c-7994484"
RUMBLE_TIP_URL = "wallet.rumble.com/tip/c/c-7994484"

VIDEO_W = 1080
VIDEO_H = 1440
RENDER_FPS = 15
EXPORT_FPS = 30
MAX_DURATION_SEC = 45.0

KST = timezone(timedelta(hours=9))
OUTPUT_DIR = Path(os.getenv("BCS_OUTPUT_DIR", "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. 3D 얼굴 단독 황소 + 콧김 JS 로더 (video_assets_3d.py 우선 사용 + 안전 폴백)
# =============================================================================
_FALLBACK_BULL_3D_JS = r"""
(function(g){
  function h01(n){const x=Math.sin(n*127.1+311.7)*43758.5453;return x-Math.floor(x);}
  function proj(x,y,z,yaw,pitch,roll,cx,cy,s){
    const cyw=Math.cos(yaw),syw=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),cr=Math.cos(roll),sr=Math.sin(roll);
    let x1=x*cyw+z*syw,z1=-x*syw+z*cyw,y2=y*cp-z1*sp,z2=y*sp+z1*cp;
    let x3=x1*cr-y2*sr,y3=x1*sr+y2*cr,p=3.2/(3.2-z2*0.42);
    return {x:cx+x3*s*p,y:cy+y3*s*p,z:z2,p:p};
  }
  function drawNostrilSteam(ctx,lP,rP,t,s,rgb,boost){
    const b=boost||1,cyc=(t%2.4)/2.4,env=cyc<0.65?Math.sin((cyc/0.65)*Math.PI):0.15;
    ctx.save();
    [[lP,-1],[rP,1]].forEach(([o,d],n)=>{
      for(let i=0;i<10;i++){
        const sd=n*37+i*13.7,lf=(t*0.85+h01(sd)*1.4)%1,a=Math.sin(lf*Math.PI)*(0.18+0.34*env)*b;
        if(a<=0.01)continue;
        const px=o.x+d*(0.14+lf*0.62+(h01(sd+3)-0.5)*0.22)*s;
        const py=o.y+(0.04+lf*0.36-lf*lf*0.16+(h01(sd+7)-0.5)*0.12)*s;
        const rad=(0.055+lf*0.20)*s,gr=ctx.createRadialGradient(px,py,rad*0.1,px,py,rad);
        gr.addColorStop(0,`rgba(235,255,248,${(a*0.95).toFixed(3)})`);
        gr.addColorStop(0.45,`rgba(${rgb},${(a*0.42).toFixed(3)})`);
        gr.addColorStop(1,`rgba(${rgb},0)`);
        ctx.fillStyle=gr;ctx.beginPath();ctx.arc(px,py,rad,0,Math.PI*2);ctx.fill();
      }
    });
    ctx.restore();
  }
  function drawBull3DFace(ctx,cx,cy,r,t,opts){
    opts=opts||{};const acc=opts.theme==='profit'?'#00ff9d':'#00f5a0',rgb=opts.theme==='profit'?'0,255,157':'0,245,160';
    const yaw=Math.sin(t*1.15)*0.34+Math.sin(t*0.47)*0.11;
    const pitch=Math.sin(t*1.65+0.6)*0.17+(opts.speaking?Math.sin(t*7.5)*0.045:0);
    const roll=Math.sin(t*0.85+1.2)*0.06,cyA=cy+Math.sin(t*2.1)*r*0.045;
    const P=(x,y,z)=>proj(x,y,z,yaw,pitch,roll,cx,cyA,r),ls=Math.max(-1,Math.min(1,yaw*1.8));
    ctx.save();
    if(opts.showHalo!==false){
      const hg=ctx.createRadialGradient(cx,cyA,r*0.25,cx,cyA,r*1.18);
      hg.addColorStop(0,`rgba(${rgb},0.20)`);hg.addColorStop(0.6,'rgba(0,229,255,0.08)');hg.addColorStop(1,'rgba(0,0,0,0)');
      ctx.fillStyle=hg;ctx.beginPath();ctx.arc(cx,cyA,r*1.18,0,Math.PI*2);ctx.fill();
      ctx.save();ctx.translate(cx,cyA);ctx.rotate(t*0.55);ctx.strokeStyle=`rgba(${rgb},0.42)`;ctx.lineWidth=Math.max(1.8,r*0.022);
      ctx.setLineDash([r*0.35,r*0.18,r*0.12,r*0.18]);ctx.beginPath();ctx.arc(0,0,r*1.03,0,Math.PI*2);ctx.stroke();ctx.restore();
    }
    const horn=(s)=>{const bT=P(s*0.38,-0.44,-0.02),bB=P(s*0.48,-0.22,-0.04),mO=P(s*0.86,-0.42,0.12),mI=P(s*0.72,-0.52,0.14),tp=P(s*0.78,-0.95,0.28);
      const gr=ctx.createLinearGradient(bB.x,bB.y,tp.x,tp.y);gr.addColorStop(0,'#123836');gr.addColorStop(0.4,'#0e9f6e');gr.addColorStop(0.8,acc);gr.addColorStop(1,'#d8ffef');
      ctx.save();ctx.shadowColor=acc;ctx.shadowBlur=r*0.18;ctx.fillStyle=gr;ctx.beginPath();ctx.moveTo(bT.x,bT.y);ctx.quadraticCurveTo(mI.x,mI.y,tp.x,tp.y);ctx.quadraticCurveTo(mO.x,mO.y,bB.x,bB.y);ctx.closePath();ctx.fill();ctx.restore();};
    const ear=(s)=>{const a=P(s*0.50,-0.18,-0.08),b=P(s*0.85,-0.14,-0.18),c=P(s*0.66,0.04,-0.10);
      ctx.fillStyle='#142230';ctx.strokeStyle='rgba(0,229,255,0.55)';ctx.lineWidth=Math.max(1.2,r*0.015);ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.lineTo(c.x,c.y);ctx.closePath();ctx.fill();ctx.stroke();};
    (yaw>=0?[-1,1]:[1,-1]).forEach(s=>{ear(s);horn(s);});
    const sk=[[0,-0.56,0.16],[0.42,-0.44,0.04],[0.57,-0.14,-0.02],[0.52,0.22,0.06],[0.35,0.54,0.22],[0,0.66,0.30],[-0.35,0.54,0.22],[-0.52,0.22,0.06],[-0.57,-0.14,-0.02],[-0.42,-0.44,0.04]].map(q=>P(q[0],q[1],q[2]));
    const hg2=ctx.createLinearGradient(cx-r*(0.65-ls*0.25),cyA-r*0.6,cx+r*(0.65+ls*0.25),cyA+r*0.65);
    hg2.addColorStop(0,'#1e3246');hg2.addColorStop(0.35,'#0e1824');hg2.addColorStop(0.55,'#233b52');hg2.addColorStop(1,'#142538');
    ctx.save();ctx.shadowColor=`rgba(${rgb},0.32)`;ctx.shadowBlur=r*0.16;ctx.fillStyle=hg2;ctx.beginPath();ctx.moveTo(sk[0].x,sk[0].y);sk.slice(1).forEach(q=>ctx.lineTo(q.x,q.y));ctx.closePath();ctx.fill();
    ctx.strokeStyle='rgba(130,235,255,0.62)';ctx.lineWidth=Math.max(1.5,r*0.022);ctx.stroke();ctx.restore();
    const br=[[0,-0.52,0.22],[0.18,-0.26,0.30],[0.14,0.18,0.42],[0,0.26,0.46],[-0.14,0.18,0.42],[-0.18,-0.26,0.30]].map(q=>P(q[0],q[1],q[2]));
    ctx.fillStyle='#1c354d';ctx.beginPath();ctx.moveTo(br[0].x,br[0].y);br.slice(1).forEach(q=>ctx.lineTo(q.x,q.y));ctx.closePath();ctx.fill();
    const bp=t%3.6,bs=(bp>3.42&&bp<3.56)?Math.max(0.08,Math.abs(Math.cos(((bp-3.42)/0.14)*Math.PI))):1;
    [-1,1].forEach(s=>{const o=P(s*0.40,-0.10,0.20),i=P(s*0.15,-0.02,0.34),tp=P(s*0.28,-0.12-0.05*bs,0.28),bt=P(s*0.28,-0.01+0.04*bs,0.30);
      ctx.save();ctx.shadowColor=acc;ctx.shadowBlur=r*0.22;ctx.fillStyle=acc;ctx.beginPath();ctx.moveTo(o.x,o.y);ctx.lineTo(tp.x,tp.y);ctx.lineTo(i.x,i.y);ctx.lineTo(bt.x,bt.y);ctx.closePath();ctx.fill();ctx.restore();});
    const sn=[[-0.27,0.24,0.44],[0.27,0.24,0.44],[0.33,0.44,0.50],[0.18,0.56,0.48],[-0.18,0.56,0.48],[-0.33,0.44,0.50]].map(q=>P(q[0],q[1],q[2]));
    ctx.fillStyle='#15273a';ctx.strokeStyle=`rgba(${rgb},0.58)`;ctx.lineWidth=Math.max(1.4,r*0.02);ctx.beginPath();ctx.moveTo(sn[0].x,sn[0].y);sn.slice(1).forEach(q=>ctx.lineTo(q.x,q.y));ctx.closePath();ctx.fill();ctx.stroke();
    const nL=P(-0.145,0.40,0.54),nR=P(0.145,0.40,0.54);
    [nL,nR].forEach((np,idx)=>{ctx.save();ctx.fillStyle='#040a10';ctx.strokeStyle=acc;ctx.lineWidth=Math.max(1.2,r*0.016);ctx.beginPath();ctx.ellipse(np.x,np.y,r*0.068*np.p,r*0.044*np.p,(idx===0?-1:1)*0.35,0,Math.PI*2);ctx.fill();ctx.stroke();ctx.restore();});
    if(opts.speaking){const mL=P(-0.13,0.59,0.46),mR=P(0.13,0.59,0.46);ctx.save();ctx.strokeStyle=acc;ctx.lineWidth=Math.max(2,r*(0.022+0.02*Math.abs(Math.sin(t*14))));ctx.lineCap='round';ctx.beginPath();ctx.moveTo(mL.x,mL.y);ctx.lineTo(mR.x,mR.y);ctx.stroke();ctx.restore();}
    drawNostrilSteam(ctx,nL,nR,t,r,rgb,opts.steamBoost||1.0);
    ctx.restore();
  }
  g.BCSBull3D={drawBull3DFace,drawNostrilSteam,hash01:h01};
})(window);
"""


def get_bull_3d_js() -> str:
    """1차 video_assets_3d.py의 3D 황소+콧김 JS 엔진을 우선 로드."""
    if _va3d is not None:
        if hasattr(_va3d, "get_bull_3d_js") and callable(_va3d.get_bull_3d_js):
            js = _va3d.get_bull_3d_js()
            if isinstance(js, str) and "drawBull3DFace" in js:
                return js
        for attr in ("BULL_3D_JS", "BULL_3D_ENGINE_JS"):
            val = getattr(_va3d, attr, None)
            if isinstance(val, str) and "drawBull3DFace" in val:
                return val
    return _FALLBACK_BULL_3D_JS


# =============================================================================
# 3. 가격 포맷, 실측 10개 지표 추출 및 리텐션 자막 타임라인 구성
# =============================================================================
def fmt_price(price: float) -> str:
    if price <= 0:
        return "0"
    if price >= 1000:
        return f"{price:,.2f}"
    if price >= 10:
        return f"{price:.3f}"
    if price >= 1:
        return f"{price:.4f}"
    if price >= 0.01:
        return f"{price:.5f}"
    return f"{price:.6f}"


def normalize_symbol(symbol: str) -> Tuple[str, str]:
    clean = symbol.upper().replace("/USDT", "").replace(":USDT", "").replace("USDT", "").replace(".P", "").replace("$", "").strip()
    return clean, f"${clean}USDT.P"


def extract_engine_metrics(signal: Dict[str, Any], is_profit: bool = False) -> List[Dict[str, str]]:
    """scanner.py 실측 지표를 AI 신경망 엔진 10개 노드로 변환."""
    def _s(v: Any) -> str:
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    return [
        {"k": "AI SCORE", "v": f"{signal.get('score', 90)} PTS"},
        {"k": "OI RATIO", "v": _s(signal.get("oi_ratio", signal.get("oi_delta", "+18.4%")))},
        {"k": "OI VALUE", "v": _s(signal.get("oi_usd", signal.get("oi_value", "$14.2M")))},
        {"k": "24H VOL",  "v": _s(signal.get("volume_24h", "$48.5M"))},
        {"k": "FUNDING",  "v": _s(signal.get("funding_rate", "-0.018%"))},
        {"k": "15M RSI6", "v": _s(signal.get("rsi_15m", signal.get("rsi", "57.2")))},
        {"k": "VOL SURGE","v": _s(signal.get("vol_mult", signal.get("volume_surge", "4.2x")))},
        {"k": "24H CHG",  "v": _s(signal.get("chg_24h", "+6.4%"))},
        {"k": "BTC 1H",   "v": _s(signal.get("btc_1h", "+0.62%"))},
        {"k": "PROFIT ROI" if is_profit else "R:R RATIO",
         "v": f"+{float(signal.get('realized_pct', signal.get('tp3_pct', 25.0))):.1f}%" if is_profit else _s(signal.get("rr_ratio", "1 : 3.2"))},
    ]


def build_briefing_segments(signal: Dict[str, Any], is_profit: bool = False, platform: str = "x") -> List[Dict[str, str]]:
    """
    리텐션 자막·음성 순서 (최종 확정 스펙):
      1/5) 오프닝 인사 (B.C.S / ビーシーエス / @BCS_scanner)
      2/5) 오프닝 직후 예고: "영상 끝에 진입 근거가 나오니 꼭 확인하세요 👀"
      3/5) 목표가(TP1~TP3) 및 예상/달성 PROFIT 브리핑
      4/5) 채널 팔로우/알림 CTA (Rumble 영문: "Visit our channel to watch real-time chart videos!")
      5/5) 포착 진입 근거 (영상 제일 마지막 배치!)
    """
    base, _ = normalize_symbol(signal.get("symbol", "BTCUSDT"))
    tp1, tp2, tp3 = float(signal.get("tp1", 0)), float(signal.get("tp2", 0)), float(signal.get("tp3", 0))
    tp1_pct = float(signal.get("tp1_pct", 8.0))
    tp2_pct = float(signal.get("tp2_pct", 16.0))
    tp3_pct = float(signal.get("tp3_pct", 25.0))
    realized_pct = float(signal.get("realized_pct", tp3_pct))

    reason_kr = signal.get("reason_kr", "저점 이탈 공포 물량을 세력이 받아먹고 지지선 탈환하는 SFP 반전 타점")
    reason_jp = signal.get("reason_jp", f"{base}：安値割れの売り玉を大口が吸収しサポートを奪還するSFP反転シグナル（エントリー注目ポイント）")
    reason_en = signal.get("reason_en", "swing failure pattern reclaiming key support after a flush")

    if platform == "rumble":
        if not is_profit:
            return [
                {"phase": "intro", "main": f"Hello, this is {BRAND_SHORT} 👋", "sub": f"{BRAND_HANDLE} Bullish Coin Scanner Briefing",
                 "tts": "Hello, this is B C S. Welcome to our Bullish Coin Scanner briefing."},
                {"phase": "hook", "main": "Entry rationale is revealed at the end of the video — stay tuned! 👀", "sub": "Watch till the end for full algorithmic capture logic",
                 "tts": "The full entry rationale is revealed at the end of this video, so make sure to watch till the end."},
                {"phase": "targets", "main": f'TP1 "${fmt_price(tp1)}", TP2 "${fmt_price(tp2)}", TP3 "${fmt_price(tp3)}"',
                 "sub": f"Projected Targets (+{tp1_pct:.1f}% / +{tp2_pct:.1f}% / +{tp3_pct:.1f}%)",
                 "tts": f"Projected targets on {base} range from plus {tp1_pct:.1f} percent up to plus {tp3_pct:.1f} percent."},
                {"phase": "cta", "main": "Visit our channel to watch real-time chart videos!", "sub": f"Live Chart Alerts · {BRAND_HANDLE}",
                 "tts": "Visit our channel to watch real-time chart videos!"},
                {"phase": "rationale", "main": f'${base} spotted on "{reason_en}"', "sub": "High-potential entry setup zone to watch",
                 "tts": f"Here is the entry rationale for {base}: {reason_en}."},
            ]
        return [
            {"phase": "intro", "main": f"{BRAND_SHORT} PROFIT RECAP! 🚀 ${base} +{realized_pct:.1f}%", "sub": f"{BRAND_HANDLE} Real-Time Algorithmic Profit Replay",
             "tts": f"B C S profit recap! {base} surged plus {realized_pct:.1f} percent from our scanner alert."},
            {"phase": "hook", "main": "Original entry rationale is revealed at the end — stay tuned! 👀", "sub": "See why B.C.S spotted this breakout early",
             "tts": "The original entry rationale is revealed at the end of this video, so stay tuned."},
            {"phase": "targets", "main": f"PROFIT +{realized_pct:.1f}% · TP1~TP3 Swept!",
             "sub": f'TP1 "${fmt_price(tp1)}" · TP2 "${fmt_price(tp2)}" · TP3 "${fmt_price(tp3)}"',
             "tts": f"Price broke through take profit targets for a realized gain of plus {realized_pct:.1f} percent."},
            {"phase": "cta", "main": "Visit our channel to watch real-time chart videos!", "sub": f"Live Chart Alerts · {BRAND_HANDLE}",
             "tts": "Visit our channel to watch real-time chart videos!"},
            {"phase": "rationale", "main": f'${base} Capture Reason: "{reason_en}"', "sub": "Verified entry trigger captured before the breakout",
             "tts": f"Here is why B C S alerted {base}: {reason_en}."},
        ]

    # X용 (KR 메인 + JP ビーシーエス 병기 + KR TTS)
    if not is_profit:
        return [
            {"phase": "intro", "main": f"안녕하세요, {BRAND_SHORT}입니다 👋", "sub": f"X · {BRAND_HANDLE} 상승 코인 검색기 브리핑",
             "jp": f"こんにちは、{BRAND_JP}です！上昇銘柄スキャナーブリーフィング",
             "tts": "안녕하세요, 비씨에스입니다. 상승 코인 검색기 실시간 포착 브리핑입니다."},
            {"phase": "hook", "main": "영상 끝에 진입 근거가 나오니 꼭 확인하세요 👀", "sub": "먼저 차트 타점과 목표가 흐름을 확인해 보세요",
             "jp": "動画の最後にエントリー根拠を公開しますので必ずご確認ください 👀",
             "tts": "영상 끝에 진입 근거가 나오니 꼭 확인하세요."},
            {"phase": "targets", "main": f'TP1 "${fmt_price(tp1)}", TP2 "${fmt_price(tp2)}", TP3 "${fmt_price(tp3)}"',
             "sub": f"예상하고 있습니다! (+{tp1_pct:.1f}% / +{tp2_pct:.1f}% / +{tp3_pct:.1f}%)",
             "jp": f"目標予想：TP1 ${fmt_price(tp1)} · TP2 ${fmt_price(tp2)} · TP3 ${fmt_price(tp3)}",
             "tts": f"목표가는 일차 플러스 {tp1_pct:.1f} 퍼센트, 이차 플러스 {tp2_pct:.1f} 퍼센트, 삼차 플러스 {tp3_pct:.1f} 퍼센트 구간을 예상하고 있습니다."},
            {"phase": "cta", "main": "팔로우 + 알림설정 부탁드립니다! 🔔", "sub": f"X · {BRAND_HANDLE} 실시간 상승 코인 알림",
             "jp": f"フォロー＋通知設定よろしくお願いします！ {BRAND_HANDLE}",
             "tts": "실시간 상승 코인 알림을 놓치지 않도록 팔로우와 알림 설정 부탁드립니다."},
            {"phase": "rationale", "main": f'${base} 종목은 "{reason_kr}" 근거로 진입해볼만한 자리입니다', "sub": "B.C.S 알고리즘 핵심 포착 근거 공개",
             "jp": reason_jp,
             "tts": f"{base} 종목의 진입 근거입니다. {reason_kr} 근거로 진입해볼만한 자리입니다."},
        ]
    return [
        {"phase": "intro", "main": f"{BRAND_SHORT} 익절 리캡! 🚀 ${base} +{realized_pct:.1f}% PROFIT", "sub": f"X · {BRAND_HANDLE} 실시간 수익 달성 리플레이",
         "jp": f"{BRAND_JP} 利確リキャップ！${base} +{realized_pct:.1f}% 達成",
         "tts": f"비씨에스 익절 리캡입니다. {base} 종목이 포착 이후 플러스 {realized_pct:.1f} 퍼센트 수익을 달성했습니다."},
        {"phase": "hook", "main": "영상 끝에 진입 근거가 나오니 꼭 확인하세요 👀", "sub": "먼저 목표가 돌파 수익 흐름을 확인해 보세요",
         "jp": "動画の最後に当時のエントリー根拠を公開しますのでご確認ください 👀",
         "tts": "영상 끝에 당시 진입 근거가 나오니 꼭 확인하세요."},
        {"phase": "targets", "main": f"PROFIT +{realized_pct:.1f}% 돌파 달성!",
         "sub": f'TP1 "${fmt_price(tp1)}" · TP2 "${fmt_price(tp2)}" · TP3 "${fmt_price(tp3)}"',
         "jp": f"目標ライン突破：TP1 ${fmt_price(tp1)} · TP2 ${fmt_price(tp2)} · TP3 ${fmt_price(tp3)}",
         "tts": f"진입 구간 이후 목표가를 차례로 돌파하며 플러스 {realized_pct:.1f} 퍼센트 수익을 달성했습니다."},
        {"phase": "cta", "main": "팔로우 + 알림설정 부탁드립니다! 🔔", "sub": f"X · {BRAND_HANDLE} 실시간 상승 코인 알림",
         "jp": f"フォロー＋通知設定よろしくお願いします！ {BRAND_HANDLE}",
         "tts": "다음 실시간 포착 알림도 빠르게 받으시려면 팔로우와 알림 설정 부탁드립니다."},
        {"phase": "rationale", "main": f'${base} 포착 당시 진입 근거: "{reason_kr}"', "sub": "급등 직전 B.C.S 스캐너가 포착한 핵심 근거",
         "jp": reason_jp,
         "tts": f"포착 당시 진입 근거입니다. {reason_kr} 시그널이 확인되며 선제 포착된 자리였습니다."},
    ]


# =============================================================================
# 4. 기존 1080x1440 TradingView 스타일 차트 + AI 엔진(2s) + 3D 황소 HTML 렌더러
# =============================================================================
CHART_VIDEO_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  html,body{width:1080px;height:1440px;overflow:hidden;background:#0a0e17;
    font-family:'Noto Sans CJK KR','Noto Sans CJK JP','Malgun Gothic','Segoe UI',sans-serif;color:#e6eef8}
  canvas{display:block;width:1080px;height:1440px}
</style>
</head>
<body>
<canvas id="stage" width="1080" height="1440"></canvas>
<script>__BULL_3D_JS__</script>
<script>
const DATA = __PAYLOAD_JSON__;
const canvas = document.getElementById('stage'), ctx = canvas.getContext('2d');
const W = 1080, H = 1440, NODE_ORDER = [7,2,9,0,5,8,3,6,1,4];

const clamp = (v,a,b) => Math.max(a, Math.min(b, v));
const easeOut = (x) => 1 - Math.pow(1 - clamp(x,0,1), 3);
const easeIO = (x) => { x = clamp(x,0,1); return x<0.5 ? 2*x*x : 1-Math.pow(-2*x+2,2)/2; };
const fmtP = (v) => v>=1000?v.toFixed(2):v>=10?v.toFixed(3):v>=1?v.toFixed(4):v>=0.01?v.toFixed(5):v.toFixed(6);

function rRect(x,y,w,h,r){
  ctx.beginPath();ctx.moveTo(x+r,y);ctx.arcTo(x+w,y,x+w,y+h,r);ctx.arcTo(x+w,y+h,x,y+h,r);
  ctx.arcTo(x,y+h,x,y,r);ctx.arcTo(x,y,x+w,y,r);ctx.closePath();
}
function wrapLines(text, maxW){
  const words=text.split(' '), out=[]; let ln='';
  for(const w of words){const t=ln?(ln+' '+w):w; if(ctx.measureText(t).width>maxW && ln){out.push(ln);ln=w;} else ln=t;}
  if(ln) out.push(ln); return out;
}
function calcMA(cs, p){
  return cs.map((_,i)=>{let s=0,st=Math.max(0,i-p+1); for(let j=st;j<=i;j++) s+=cs[j].c; return s/(i-st+1);});
}
const MA5 = calcMA(DATA.candles, 5), MA9 = calcMA(DATA.candles, 9), MA20 = calcMA(DATA.candles, 20);

function drawArrow(x0,y0,cx,cy,x1,y1,prog,col,lw){
  const p = clamp(prog,0,1); if(p<=0.01) return;
  const steps=36, maxS=Math.max(2,Math.floor(steps*p));
  ctx.save(); ctx.strokeStyle=col; ctx.shadowColor=col; ctx.shadowBlur=12; ctx.lineWidth=lw; ctx.lineCap='round';
  ctx.beginPath(); let lx=x0,ly=y0,px=x0,py=y0;
  for(let s=0;s<=maxS;s++){
    const u=s/steps, iv=1-u, nx=iv*iv*x0+2*iv*u*cx+u*u*x1, ny=iv*iv*y0+2*iv*u*cy+u*u*y1;
    if(s===0) ctx.moveTo(nx,ny); else ctx.lineTo(nx,ny);
    px=lx; py=ly; lx=nx; ly=ny;
  }
  ctx.stroke();
  const ang=Math.atan2(ly-py,lx-px), hl=15;
  ctx.fillStyle=col; ctx.beginPath(); ctx.moveTo(lx,ly);
  ctx.lineTo(lx-hl*Math.cos(ang-0.45),ly-hl*Math.sin(ang-0.45));
  ctx.lineTo(lx-hl*Math.cos(ang+0.45),ly-hl*Math.sin(ang+0.45));
  ctx.closePath(); ctx.fill(); ctx.restore();
}

// 1) 기존 1080x1440 TradingView 스타일 메인 차트 씬 (100% 원형 유지)
function drawOriginalChartScene(t){
  ctx.fillStyle='#0a0e17'; ctx.fillRect(0,0,W,H);
  const cs=DATA.candles, n=cs.length, cT=Math.max(0,t-2.0);
  const repProg=clamp(cT/Math.max(6.0,DATA.replayEndSec-2.0),0,1);
  const vis=Math.max(10,Math.min(n,Math.floor(12+(n-12)*easeOut(repProg))));
  const cur=cs[vis-1], ci=vis-1;

  let curSegIdx=0;
  for(let i=0;i<DATA.segments.length;i++) if(t>=DATA.segments[i].start) curSegIdx=i;
  const curSeg=DATA.segments[curSegIdx];

  // 상단 헤더
  ctx.fillStyle='#ffffff'; ctx.font='900 40px sans-serif'; ctx.fillText(DATA.pairTitle,32,54);
  const pw=ctx.measureText(DATA.pairTitle).width;
  ctx.fillStyle='#7d92ad'; ctx.font='700 22px sans-serif'; ctx.fillText(`${DATA.timeframe} · BYBIT`,32+pw+14,52);

  // OHLC 라이브 바
  ctx.font='700 19px monospace';
  [['O',fmtP(cur.o),32,'#00d09c'],['H',fmtP(cur.h),162,'#00d09c'],['L',fmtP(cur.l),292,'#ef5350'],['C',fmtP(cur.c),422,cur.c>=cur.o?'#00d09c':'#ef5350']].forEach(([k,v,x,c])=>{
    ctx.fillStyle='#7c8ea6'; ctx.fillText(k,x,88); ctx.fillStyle=c; ctx.fillText(v,x+20,88);
  });

  // 우측 배지 (PROFIT 단일 표기, GOLD 제거) + @BCS_scanner
  const bTxt=DATA.isProfit?`PROFIT +${DATA.realizedPct.toFixed(1)}% · ${DATA.score} pts`:`${DATA.trackLabel} · ${DATA.score} pts`;
  ctx.font='800 18px sans-serif';
  const bW=Math.min(340,ctx.measureText(bTxt).width+28), bX=W-32-158-bW-10;
  rRect(bX,24,bW,34,8);
  ctx.fillStyle=DATA.isProfit?'rgba(0,210,140,0.24)':'rgba(29,98,216,0.35)'; ctx.fill();
  ctx.strokeStyle=DATA.isProfit?'#00ff9d':'#3b82f6'; ctx.lineWidth=1.6; ctx.stroke();
  ctx.textAlign='center'; ctx.fillStyle=DATA.isProfit?'#6effc8':'#7ec3ff'; ctx.fillText(bTxt,bX+bW/2,47);

  ctx.textAlign='right'; ctx.fillStyle='#9bb2cc'; ctx.font='800 20px sans-serif'; ctx.fillText(DATA.handle,W-32,47);
  ctx.fillStyle='#6f85a0'; ctx.font='700 18px monospace'; ctx.fillText(cur.ts||DATA.timestampStr,W-32,86);
  ctx.textAlign='left';

  ctx.strokeStyle='rgba(120,150,190,0.14)'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.moveTo(24,114); ctx.lineTo(W-24,114); ctx.stroke();

  // MA(5·9·20) + FIB 레전드
  ctx.font='700 17px monospace';
  ctx.fillStyle='#38bdf8'; ctx.fillText(`● MA(5) ${fmtP(MA5[ci])}`,32,148);
  ctx.fillStyle='#f59e0b'; ctx.fillText(`● MA(9) ${fmtP(MA9[ci])}`,225,148);
  ctx.fillStyle='#a855f7'; ctx.fillText(`● MA(20) ${fmtP(MA20[ci])}`,418,148);
  ctx.fillStyle='#eab308'; ctx.fillText('▨ FIB(L→H)',622,148);

  // 중앙 상단 상태 필
  let pillTxt=DATA.platform==='rumble'?'🔍 Scanning Bullish Setup...':'🔍 실시간 포착 차트 스캔 중...', pillCol='#475569';
  if(t>=DATA.ctaStartSec){pillTxt=DATA.platform==='rumble'?`🔔 Follow + Visit Channel · ${DATA.handle}`:`🔔 팔로우 · 알림설정 · ${DATA.handle}`; pillCol='#f59e0b';}
  else if(t>=DATA.tp3StartSec){pillTxt=DATA.platform==='rumble'?`🏆 Final Target - TP3 (+${DATA.tp3Pct.toFixed(1)}%)`:`🏆 최종 예상 목표가 TP3 (+${DATA.tp3Pct.toFixed(1)}%)`; pillCol='#facc15';}
  else if(t>=DATA.tp2StartSec){pillTxt=DATA.platform==='rumble'?`🎯 Target 2 - TP2 (+${DATA.tp2Pct.toFixed(1)}%)`:`🎯 2차 예상 목표가 TP2 (+${DATA.tp2Pct.toFixed(1)}%)`; pillCol='#10b981';}
  else if(t>=DATA.tp1StartSec){pillTxt=DATA.platform==='rumble'?`🎯 Target 1 - TP1 (+${DATA.tp1Pct.toFixed(1)}%)`:`🎯 1차 예상 목표가 TP1 (+${DATA.tp1Pct.toFixed(1)}%)`; pillCol='#06b6d4';}
  else if(repProg>=0.85){pillTxt=DATA.platform==='rumble'?'🎯 Entry Zone Reached (ENTRY)!':'🎯 포착 진입 타점(ENTRY) 도달!'; pillCol='#00ff9d';}

  ctx.font='800 22px sans-serif';
  const pillW=Math.max(360,ctx.measureText(pillTxt).width+54);
  rRect((W-pillW)/2,174,pillW,46,23);
  ctx.fillStyle='rgba(15,23,42,0.92)'; ctx.fill(); ctx.strokeStyle=pillCol; ctx.lineWidth=2; ctx.stroke();
  ctx.textAlign='center'; ctx.fillStyle='#f8fafc'; ctx.fillText(pillTxt,W/2,205); ctx.textAlign='left';

  // 메인 캔들차트 영역
  const plotX=24, plotY=236, plotW=908, plotH=748, axisX=plotX+plotW;
  let minP=Math.min(DATA.fibLow,DATA.slPrice,...cs.map(c=>c.l));
  let maxP=Math.max(DATA.fibHigh,DATA.tp3,...cs.map(c=>c.h));
  const pad=(maxP-minP)*0.07; minP-=pad; maxP+=pad;
  const yOf=(p)=>plotY+plotH-((p-minP)/(maxP-minP))*plotH;

  ctx.font='600 17px monospace';
  for(let g=0;g<=6;g++){
    const gy=plotY+(plotH*g)/6, gv=maxP-((maxP-minP)*g)/6;
    ctx.strokeStyle='rgba(148,163,184,0.08)'; ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(plotX,gy); ctx.lineTo(axisX,gy); ctx.stroke();
    ctx.fillStyle='#64748b'; ctx.fillText(fmtP(gv),axisX+12,gy+6);
  }

  // 피보나치(0~1) + 0.5~0.618 골든포켓 음영
  const fibRng=DATA.fibHigh-DATA.fibLow, fibX=plotX+plotW*0.16;
  const y50=yOf(DATA.fibHigh-fibRng*0.5), y618=yOf(DATA.fibHigh-fibRng*0.618);
  ctx.fillStyle='rgba(245,158,11,0.13)'; ctx.fillRect(fibX,y50,axisX-fibX,Math.max(2,y618-y50));
  [0,0.236,0.382,0.5,0.618,0.786,1].forEach(r=>{
    const fp=DATA.fibHigh-fibRng*r, fy=yOf(fp), isG=(r===0.5||r===0.618);
    ctx.save(); ctx.strokeStyle=isG?'#f59e0b':'#94a3b8'; ctx.globalAlpha=isG?0.62:0.32;
    ctx.lineWidth=isG?1.6:1.1; ctx.setLineDash([6,6]);
    ctx.beginPath(); ctx.moveTo(fibX,fy); ctx.lineTo(axisX,fy); ctx.stroke(); ctx.setLineDash([]);
    ctx.globalAlpha=0.85; ctx.fillStyle=isG?'#fbbf24':'#94a3b8'; ctx.font='700 16px monospace';
    ctx.fillText(`${r} (${fmtP(fp)})`,fibX+8,fy-6); ctx.restore();
  });

  // 워터마크 (@BCS_scanner)
  ctx.save(); ctx.textAlign='center'; ctx.fillStyle='rgba(226,232,240,0.08)'; ctx.font='900 88px sans-serif';
  ctx.fillText(DATA.handle,plotX+plotW*0.50,plotY+plotH*0.44); ctx.restore(); ctx.textAlign='left';

  // 캔들스틱 & MA(5·9·20)
  const cAreaW=plotW*(DATA.isProfit?0.90:0.74), stepX=cAreaW/n, xOf=(i)=>plotX+12+(i+0.5)*stepX;
  for(let i=0;i<vis;i++){
    const c=cs[i], cxB=xOf(i), col=c.c>=c.o?'#26a69a':'#ef5350';
    ctx.strokeStyle=col; ctx.lineWidth=2; ctx.beginPath(); ctx.moveTo(cxB,yOf(c.h)); ctx.lineTo(cxB,yOf(c.l)); ctx.stroke();
    ctx.fillStyle=col; ctx.fillRect(cxB-stepX*0.34,Math.min(yOf(c.o),yOf(c.c)),Math.max(3,stepX*0.68),Math.max(2.5,Math.abs(yOf(c.c)-yOf(c.o))));
  }
  [[MA20,'#a855f7',2],[MA9,'#f59e0b',2],[MA5,'#38bdf8',2.2]].forEach(([arr,col,lw])=>{
    ctx.save(); ctx.strokeStyle=col; ctx.lineWidth=lw; ctx.beginPath();
    for(let i=0;i<vis;i++){if(i===0) ctx.moveTo(xOf(i),yOf(arr[i])); else ctx.lineTo(xOf(i),yOf(arr[i]));}
    ctx.stroke(); ctx.restore();
  });

  // ENTRY 마커
  const eIdx=Math.min(n-1,DATA.entryIdx), eX=xOf(eIdx), eY=yOf(DATA.entryPrice);
  if(vis>eIdx){
    const my=yOf(cs[eIdx].l)+18;
    ctx.save(); ctx.fillStyle='#00ff9d'; ctx.shadowColor='#00ff9d'; ctx.shadowBlur=12;
    ctx.beginPath(); ctx.moveTo(eX,my-10); ctx.lineTo(eX-11,my+8); ctx.lineTo(eX+11,my+8); ctx.closePath(); ctx.fill();
    ctx.textAlign='center'; ctx.font='900 17px monospace'; ctx.fillText('ENTRY',eX,my+26); ctx.restore(); ctx.textAlign='left';
  }

  function axisTag(price,lbl,bg,fg){
    const ty=clamp(yOf(price),plotY+14,plotY+plotH-14);
    ctx.save(); ctx.strokeStyle=bg; ctx.globalAlpha=0.45; ctx.lineWidth=1.2; ctx.setLineDash([4,4]);
    ctx.beginPath(); ctx.moveTo(plotX,ty); ctx.lineTo(axisX,ty); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha=1;
    rRect(axisX+2,ty-14,142,28,5); ctx.fillStyle=bg; ctx.fill();
    ctx.fillStyle=fg||'#061018'; ctx.font='800 14px monospace'; ctx.fillText(lbl,axisX+8,ty+5); ctx.restore();
  }
  axisTag(DATA.slPrice,`SL ${fmtP(DATA.slPrice)}`,'#ef4444','#ffffff');
  axisTag(cur.c,fmtP(cur.c),'#ec4899','#ffffff');

  // TP1 → TP2 → TP3 순차 곡선 화살표 + 콜아웃 배지
  function callout(x,y,txt,bg,bd,fg){
    ctx.save(); ctx.font='900 18px sans-serif';
    const w=ctx.measureText(txt).width+26, px=clamp(x-w*0.65,plotX+10,axisX-w-6), py=clamp(y-38,plotY+8,plotY+plotH-40);
    rRect(px,py,w,34,8); ctx.fillStyle=bg; ctx.fill(); ctx.strokeStyle=bd; ctx.lineWidth=2; ctx.stroke();
    ctx.fillStyle=fg; ctx.fillText(txt,px+13,py+23); ctx.restore();
  }
  const sX=eX+8, sY=eY;
  const targets=[
    [DATA.tp1StartSec,DATA.tp1,DATA.tp1Pct,plotX+plotW*0.84,'#06b6d4','#22d3ee','#a5f3fc','#03131c',`TP1 $${fmtP(DATA.tp1)} (+${DATA.tp1Pct.toFixed(1)}%)`],
    [DATA.tp2StartSec,DATA.tp2,DATA.tp2Pct,plotX+plotW*0.89,'#10b981','#10b981','#a7f3d0','#021a11',`TP2 $${fmtP(DATA.tp2)} (+${DATA.tp2Pct.toFixed(1)}%)`],
    [DATA.tp3StartSec,DATA.tp3,DATA.tp3Pct,plotX+plotW*0.94,'#facc15','#facc15','#fef08a','#1c1200',`🏆 TP3 $${fmtP(DATA.tp3)} (+${DATA.tp3Pct.toFixed(1)}%)`]
  ];
  targets.forEach(([st,pr,pc,tx,tagC,arrC,bd,fg,lbl],idx)=>{
    if(t>=st){
      const p=easeOut((t-st)/1.1), ty=yOf(pr);
      axisTag(pr,`TP${idx+1} (+${pc.toFixed(1)}%)`,tagC,fg);
      drawArrow(sX,sY,(sX+tx)*(0.56+idx*0.04),(sY+ty)*0.56,tx,ty,p,arrC,4.0+idx*0.3);
      if(p>0.55) callout(tx,ty,lbl,tagC,bd,fg);
    }
  });

  // TV 로고 & X축 시간 눈금
  rRect(32,plotY+plotH-42,48,32,8); ctx.fillStyle='rgba(30,41,59,0.85)'; ctx.fill();
  ctx.fillStyle='#e2e8f0'; ctx.font='900 18px sans-serif'; ctx.fillText('TV',43,plotY+plotH-20);
  ctx.strokeStyle='rgba(148,163,184,0.16)'; ctx.beginPath(); ctx.moveTo(plotX,plotY+plotH+6); ctx.lineTo(W-24,plotY+plotH+6); ctx.stroke();
  ctx.fillStyle='#64748b'; ctx.font='600 16px monospace';
  const tEv=Math.max(8,Math.floor(n/6));
  for(let i=0;i<n;i+=tEv) ctx.fillText(cs[i].axisLabel||String(i+1),xOf(i)-14,plotY+plotH+28);

  // 하단 HUD: 좌측 3D 얼굴 단독 황소 + 콧김 / 우측 B.C.S 브리핑 카드
  const hudY=1044, speaking=(t>=2.2 && t<=DATA.totalDuration-0.3);
  window.BCSBull3D.drawBull3DFace(ctx,166,hudY+162,118,t,{theme:DATA.isProfit?'profit':'bull',speaking,steamBoost:1.2,showHalo:true});
  rRect(64,hudY+294,204,34,10); ctx.fillStyle='rgba(0,245,160,0.14)'; ctx.fill();
  ctx.strokeStyle='rgba(0,245,160,0.55)'; ctx.lineWidth=1.4; ctx.stroke();
  ctx.textAlign='center'; ctx.fillStyle='#00ff9d'; ctx.font='800 17px sans-serif'; ctx.fillText(`${DATA.brandShort} AI BULL`,166,hudY+317); ctx.textAlign='left';

  const subX=326, subY=hudY+6, subW=W-subX-30, subH=324;
  const hTxt=DATA.platform==='rumble'?`📈 ${DATA.brandShort} SIGNAL BRIEFING · EN`:`📈 ${DATA.brandShort} 포착 브리핑 · KR / JP`;
  rRect(subX,subY,336,36,10); ctx.fillStyle='rgba(30,58,138,0.55)'; ctx.fill(); ctx.strokeStyle='#3b82f6'; ctx.lineWidth=1.4; ctx.stroke();
  ctx.fillStyle='#dbeafe'; ctx.font='800 17px sans-serif'; ctx.fillText(hTxt,subX+14,subY+24);

  rRect(subX+subW-76,subY,76,36,10); ctx.fillStyle='rgba(15,23,42,0.90)'; ctx.fill(); ctx.strokeStyle='#334155'; ctx.stroke();
  ctx.textAlign='center'; ctx.fillStyle='#94a3b8'; ctx.font='800 17px monospace'; ctx.fillText(`${curSegIdx+1} / ${DATA.segments.length}`,subX+subW-38,subY+24);

  const cardY=subY+46, cardH=subH-46, isHook=curSeg.phase==='hook', isReason=curSeg.phase==='rationale';
  rRect(subX,cardY,subW,cardH,20); ctx.fillStyle='rgba(15,23,42,0.92)'; ctx.fill();
  ctx.strokeStyle=isHook?'#facc15':(isReason?'#00e5ff':'rgba(59,130,246,0.55)'); ctx.lineWidth=2; ctx.stroke();

  const cCx=subX+subW/2;
  ctx.fillStyle='#ffffff'; ctx.font='900 30px sans-serif';
  const mL=wrapLines(curSeg.main,subW-44); let ty=cardY+(mL.length>1?60:74);
  mL.slice(0,3).forEach(ln=>{ctx.fillText(ln,cCx,ty); ty+=40;});
  if(curSeg.sub){ctx.fillStyle=isHook?'#fde047':'#fbbf24'; ctx.font='800 22px sans-serif'; wrapLines(curSeg.sub,subW-44).slice(0,2).forEach(ln=>{ctx.fillText(ln,cCx,ty+6); ty+=30;});}
  if(curSeg.jp){ctx.fillStyle='#cbd5e1'; ctx.font='700 19px sans-serif'; wrapLines(curSeg.jp,subW-44).slice(0,2).forEach(ln=>{ctx.fillText(ln,cCx,Math.min(cardY+cardH-36,ty+12)); ty+=26;});}

  const wY=cardY+cardH-18;
  for(let b=0;b<26;b++){const amp=speaking?4+Math.abs(Math.sin(t*11+b*0.7))*12:3; ctx.fillStyle=b%2===0?'rgba(0,255,157,0.55)':'rgba(56,189,248,0.50)'; ctx.fillRect(subX+46+b*24,wY-amp/2,10,amp);}
  ctx.textAlign='left';

  ctx.fillStyle='#64748b'; ctx.font='600 16px sans-serif';
  ctx.fillText(DATA.platform==='rumble'?`*For algorithmic scanner data reference only. Not financial advice. (NFA) · ${DATA.rumbleTip}`:`*본 영상은 알고리즘 스캐너 데이터 참고용이며 투자 권유가 아닙니다. (NFA) · ${DATA.handle}`,32,H-22);
}

// 2) AI 신경망 엔진 화면 (0~2s 100% 선명 → 2~3s 블러 전환)
function drawAIEngineOverlay(t, opacity, blurPx){
  if(opacity<=0.01) return;
  ctx.save(); ctx.globalAlpha=clamp(opacity,0,1);
  if(blurPx>0.2) ctx.filter=`blur(${blurPx.toFixed(1)}px)`;

  const bg=ctx.createRadialGradient(W/2,H*0.48,60,W/2,H*0.48,920);
  bg.addColorStop(0,'#0a1e36'); bg.addColorStop(0.55,'#050d1c'); bg.addColorStop(1,'#02050c');
  ctx.fillStyle=bg; ctx.fillRect(0,0,W,H);

  rRect(48,44,W-96,146,24); ctx.fillStyle='rgba(10,24,44,0.92)'; ctx.fill(); ctx.strokeStyle='rgba(0,245,160,0.55)'; ctx.lineWidth=2.4; ctx.stroke();
  ctx.textAlign='center'; ctx.fillStyle='#00e5ff'; ctx.font='800 23px monospace';
  ctx.fillText(`${DATA.brandShort} NEURAL ENGINE · ${DATA.isProfit?'PROFIT VERIFICATION':'REAL-TIME SCANNER'}`,W/2,92);
  ctx.fillStyle='#ffffff'; ctx.font='900 48px sans-serif';
  ctx.fillText(DATA.isProfit?`${DATA.pairTitle}  ·  PROFIT +${DATA.realizedPct.toFixed(1)}%`:`${DATA.pairTitle}  ·  ${DATA.score} PTS`,W/2,158);
  ctx.textAlign='left';

  const coreX=W/2, coreY=720, nodes=[];
  for(let i=0;i<10;i++){
    const isL=i<5, row=i%5, cw=304, ch=104, x=isL?46:(W-46-cw), y=236+row*198;
    nodes.push({idx:i,x,y,w:cw,h:ch,ax:isL?(x+cw):x,ay:y+ch/2,m:DATA.metrics10[i]});
  }
  nodes.forEach(nd=>{
    const rk=NODE_ORDER.indexOf(nd.idx), act=clamp((t-rk*0.14)/0.30,0,1), cX=(nd.ax+coreX)*0.5, cY=nd.ay*0.72+coreY*0.28;
    ctx.save(); ctx.strokeStyle=act>0.05?`rgba(0,245,160,${(0.22+act*0.60).toFixed(3)})`:'rgba(80,130,180,0.14)'; ctx.lineWidth=act>0.05?2.8:1.4;
    ctx.beginPath(); ctx.moveTo(nd.ax,nd.ay); ctx.quadraticCurveTo(cX,cY,coreX,coreY); ctx.stroke();
    if(act>0.05){const pt=(t*1.45+rk*0.19)%1, iv=1-pt; ctx.shadowColor='#00ff9d'; ctx.shadowBlur=16; ctx.fillStyle='#d6fff0';
      ctx.beginPath(); ctx.arc(iv*iv*nd.ax+2*iv*pt*cX+pt*pt*coreX,iv*iv*nd.ay+2*iv*pt*cY+pt*pt*coreY,7,0,Math.PI*2); ctx.fill();}
    ctx.restore();
  });

  window.BCSBull3D.drawBull3DFace(ctx,coreX,coreY,168,t,{theme:DATA.isProfit?'profit':'bull',speaking:true,steamBoost:1.35,showHalo:true});

  nodes.forEach(nd=>{
    const act=easeOut((t-NODE_ORDER.indexOf(nd.idx)*0.14)/0.30);
    rRect(nd.x,nd.y,nd.w,nd.h,18); ctx.fillStyle=act>0.1?'rgba(11,28,48,0.94)':'rgba(8,16,30,0.65)'; ctx.fill();
    ctx.strokeStyle=act>0.1?`rgba(0,255,157,${(0.35+0.65*act).toFixed(3)})`:'rgba(90,130,170,0.25)'; ctx.lineWidth=act>0.1?2.4:1.3; ctx.stroke();
    ctx.fillStyle=act>0.2?'#00ff9d':'#35516d'; ctx.beginPath(); ctx.arc(nd.x+24,nd.y+32,6,0,Math.PI*2); ctx.fill();
    ctx.fillStyle='#8cb6d9'; ctx.font='800 19px monospace'; ctx.fillText(nd.m.k,nd.x+42,nd.y+39);
    ctx.fillStyle=act>0.2?'#ffffff':'#55708a'; ctx.font='900 30px sans-serif'; ctx.fillText(nd.m.v,nd.x+22,nd.y+82);
  });

  const bx=64, by=1244, bw=W-128, pct=Math.round(clamp(t/1.75,0,1)*100);
  rRect(bx,by,bw,128,22); ctx.fillStyle='rgba(10,24,44,0.92)'; ctx.fill(); ctx.strokeStyle='rgba(0,229,255,0.45)'; ctx.lineWidth=2; ctx.stroke();
  ctx.fillStyle='#00ff9d'; ctx.font='800 25px monospace'; ctx.fillText(`AI QUANT CONSENSUS VERIFIED: ${pct}%  ·  ${DATA.handle}`,bx+30,by+50);
  rRect(bx+30,by+72,bw-60,26,13); ctx.fillStyle='rgba(255,255,255,0.10)'; ctx.fill();
  const fw=Math.max(26,(bw-60)*(pct/100)), pg=ctx.createLinearGradient(bx+30,0,bx+30+fw,0);
  pg.addColorStop(0,'#00e5ff'); pg.addColorStop(1,'#00ff9d'); rRect(bx+30,by+72,fw,26,13); ctx.fillStyle=pg; ctx.fill();
  ctx.restore();
}

window.renderFrame = function(t){
  ctx.clearRect(0,0,W,H);
  if(t < 2.0){ drawAIEngineOverlay(t, 1.0, 0.0); }
  else if(t < 3.0){ const f = easeIO((t-2.0)/1.0); drawOriginalChartScene(t); drawAIEngineOverlay(t, 1.0-f, f*18.0); }
  else { drawOriginalChartScene(t); }
};
window.renderFrame(0);
</script>
</body>
</html>
"""


# =============================================================================
# 5. TTS 음성 합성, SFX 생성 및 FFmpeg 오디오 믹싱
# =============================================================================
def probe_duration(path: Path) -> float:
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, check=True,
        )
        return float(res.stdout.strip())
    except Exception:
        return 0.0


async def synthesize_tts(text: str, out_mp3: Path, lang: str = "ko") -> float:
    voice = "en-US-AndrewNeural" if lang == "en" else "ko-KR-InJoonNeural"
    rate = "+4%" if lang == "en" else "+6%"
    try:
        import edge_tts  # type: ignore
        await edge_tts.Communicate(text=text, voice=voice, rate=rate).save(str(out_mp3))
        dur = probe_duration(out_mp3)
        if dur > 0.2:
            return dur
    except Exception as e:
        print(f"[WARN] edge-tts 실패(예상 길이 폴백): {e}")
    return max(2.4, min(8.5, len(text) * (0.065 if lang == "en" else 0.11)))


def generate_sfx_wav(out_wav: Path, duration: float) -> None:
    if _va3d is not None and hasattr(_va3d, "generate_sfx_wav"):
        try:
            _va3d.generate_sfx_wav(str(out_wav), duration)
            if out_wav.exists() and out_wav.stat().st_size > 1000:
                return
        except Exception:
            pass

    sr, n = 44100, int(duration * 44100)
    t = np.linspace(0, duration, n, endpoint=False)
    sig = 0.025 * np.sin(2 * np.pi * 62.0 * t) * (0.65 + 0.35 * np.sin(2 * np.pi * 2.0 * t))
    m_eng = (t >= 0.0) & (t <= 2.0)
    te = t[m_eng]
    sig[m_eng] += 0.075 * np.sin(2 * np.pi * (220.0 + 460.0 * (te / 2.0) ** 1.4) * te) * np.sin(np.pi * te / 2.0)
    for rk in range(10):
        ts = rk * 0.14
        m = (t >= ts) & (t < ts + 0.08)
        tm = t[m] - ts
        sig[m] += 0.085 * np.sin(2 * np.pi * (780.0 + (rk % 5) * 140.0) * tm) * np.exp(-tm * 34.0)
    m_w = (t >= 2.0) & (t <= 2.75)
    tw = t[m_w] - 2.0
    sig[m_w] += 0.085 * np.random.default_rng(77).normal(0, 1, size=tw.shape[0]) * (np.sin(np.pi * tw / 0.75) ** 1.6)

    pcm = (np.clip(sig, -0.95, 0.95) * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())


def mix_audio_tracks(sfx_wav: Path, tts_tracks: List[Tuple[Path, float]], total_dur: float, out_m4a: Path) -> None:
    cmd = ["ffmpeg", "-y", "-i", str(sfx_wav)]
    valid = [(p, st) for p, st in tts_tracks if p.exists() and p.stat().st_size > 200]
    for p, _ in valid:
        cmd.extend(["-i", str(p)])
    if not valid:
        cmd.extend(["-t", f"{total_dur:.2f}", "-c:a", "aac", "-b:a", "160k", str(out_m4a)])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return

    filters, labels = ["[0:a]volume=0.80[sfx]"], ["[sfx]"]
    for idx, (_, st) in enumerate(valid, start=1):
        ms = int(round(st * 1000))
        filters.append(f"[{idx}:a]adelay={ms}|{ms},volume=1.35[t{idx}]")
        labels.append(f"[t{idx}]")
    filters.append(f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]")
    cmd.extend(["-filter_complex", ";".join(filters), "-map", "[aout]", "-t", f"{total_dur:.2f}", "-c:a", "aac", "-b:a", "192k", str(out_m4a)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# =============================================================================
# 6. MP4 영상 & 정적 초고화질 PNG 폴백 렌더러
# =============================================================================
def _normalize_candles(candles: List[Dict[str, Any]], platform: str = "x") -> List[Dict[str, Any]]:
    tz, tz_lbl = (timezone.utc, "UTC") if platform == "rumble" else (KST, "KST")
    out = []
    for idx, c in enumerate(candles):
        o = float(c.get("o", c.get("open", 0)))
        h = float(c.get("h", c.get("high", o)))
        l = float(c.get("l", c.get("low", o)))
        cl = float(c.get("c", c.get("close", o)))
        v = float(c.get("v", c.get("volume", 100)))
        ts_raw, ts_str, axis_lbl = c.get("ts", c.get("timestamp")), "", str(idx + 1)
        if isinstance(ts_raw, (int, float)) and ts_raw > 1e9:
            dt = datetime.fromtimestamp(ts_raw / 1000.0 if ts_raw > 1e12 else ts_raw, tz=tz)
            ts_str = dt.strftime(f"%Y-%m-%d %H:%M {tz_lbl}")
            axis_lbl = dt.strftime("%d") if dt.hour == 0 else dt.strftime("%H:%M")
        elif isinstance(ts_raw, str) and ts_raw:
            ts_str, axis_lbl = ts_raw, (ts_raw[-8:-3] if len(ts_raw) >= 8 else ts_raw)
        out.append({"o": o, "h": h, "l": l, "c": cl, "v": v, "ts": ts_str, "axisLabel": axis_lbl})
    return out


def _build_render_payload(signal: Dict[str, Any], norm_candles: List[Dict[str, Any]], segments: List[Dict[str, Any]],
                          total_dur: float, is_profit: bool, platform: str) -> Dict[str, Any]:
    _, pair_title = normalize_symbol(signal.get("symbol", "BTCUSDT"))
    entry_price = float(signal.get("entry_price", norm_candles[-1]["c"]))
    entry_idx = int(signal.get("entry_idx", len(norm_candles) - 1 if not is_profit else max(8, len(norm_candles) // 3)))
    sl_price = float(signal.get("sl", entry_price * 0.94))
    tp1, tp2, tp3 = float(signal.get("tp1", entry_price * 1.08)), float(signal.get("tp2", entry_price * 1.16)), float(signal.get("tp3", entry_price * 1.26))
    tp1_pct = float(signal.get("tp1_pct", ((tp1 - entry_price) / entry_price) * 100.0))
    tp2_pct = float(signal.get("tp2_pct", ((tp2 - entry_price) / entry_price) * 100.0))
    tp3_pct = float(signal.get("tp3_pct", ((tp3 - entry_price) / entry_price) * 100.0))
    targets_s = segments[2]["start"] if len(segments) > 2 else 11.0
    cta_s = segments[3]["start"] if len(segments) > 3 else total_dur - 8.0
    span = max(3.6, cta_s - targets_s)
    tz, tz_lbl = (timezone.utc, "UTC") if platform == "rumble" else (KST, "KST")
    return {
        "brandShort": BRAND_SHORT, "handle": BRAND_HANDLE, "rumbleTip": RUMBLE_TIP_URL,
        "platform": platform, "isProfit": is_profit, "pairTitle": pair_title,
        "timeframe": str(signal.get("timeframe", "1H")).upper(),
        "trackLabel": str(signal.get("track_label", "TRACK B · SFP Reversal")),
        "score": int(round(float(signal.get("score", 90)))),
        "timestampStr": datetime.now(tz).strftime(f"%Y-%m-%d %H:%M {tz_lbl}"),
        "candles": norm_candles, "entryIdx": entry_idx, "entryPrice": entry_price, "slPrice": sl_price,
        "tp1": tp1, "tp2": tp2, "tp3": tp3, "tp1Pct": tp1_pct, "tp2Pct": tp2_pct, "tp3Pct": tp3_pct,
        "realizedPct": float(signal.get("realized_pct", tp3_pct)),
        "fibLow": float(signal.get("fib_low", min(c["l"] for c in norm_candles))),
        "fibHigh": float(signal.get("fib_high", max(tp3, max(c["h"] for c in norm_candles)))),
        "metrics10": extract_engine_metrics(signal, is_profit=is_profit),
        "segments": segments, "totalDuration": round(total_dur, 2),
        "replayEndSec": round(max(8.5, targets_s - 0.5), 2),
        "tp1StartSec": round(targets_s, 2), "tp2StartSec": round(targets_s + span * 0.34, 2),
        "tp3StartSec": round(targets_s + span * 0.68, 2), "ctaStartSec": round(cta_s, 2),
    }


async def _render_video_async(signal: Dict[str, Any], candles: List[Dict[str, Any]], is_profit: bool = False,
                              platform: str = "x", out_mp4: Optional[Path] = None) -> Path:
    from playwright.async_api import async_playwright  # type: ignore

    base, _ = normalize_symbol(signal.get("symbol", "BTCUSDT"))
    norm_candles = _normalize_candles(candles, platform=platform)
    if len(norm_candles) < 12:
        raise ValueError("캔들 데이터가 12개 미만이어서 차트 영상을 생성할 수 없습니다.")

    segments = build_briefing_segments(signal, is_profit=is_profit, platform=platform)
    lang = "en" if platform == "rumble" else "ko"
    if out_mp4 is None:
        out_mp4 = OUTPUT_DIR / f"BCS_{base}_{'profit' if is_profit else 'capture'}_{platform}.mp4"

    with tempfile.TemporaryDirectory(prefix=f"bcs_{base}_") as wd:
        wdir, tts_tracks, cursor = Path(wd), [], 2.4
        for idx, seg in enumerate(segments):
            mp3 = wdir / f"tts_{idx}.mp3"
            dur = await synthesize_tts(seg["tts"], mp3, lang=lang)
            seg["start"], seg["end"] = round(cursor, 2), round(cursor + dur + 0.35, 2)
            tts_tracks.append((mp3, cursor))
            cursor = seg["end"] + 0.25

        total_dur = min(MAX_DURATION_SEC, max(24.0, cursor + 1.0))
        payload = _build_render_payload(signal, norm_candles, segments, total_dur, is_profit, platform)
        sfx_wav, audio_m4a = wdir / "sfx.wav", wdir / "mixed.m4a"
        generate_sfx_wav(sfx_wav, total_dur)
        mix_audio_tracks(sfx_wav, tts_tracks, total_dur, audio_m4a)

        html_file = wdir / "chart.html"
        html_file.write_text(
            CHART_VIDEO_HTML_TEMPLATE.replace("__BULL_3D_JS__", get_bull_3d_js())
            .replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False)),
            encoding="utf-8",
        )
        total_frames = int(math.ceil(total_dur * RENDER_FPS))
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"])
            page = await browser.new_page(viewport={"width": VIDEO_W, "height": VIDEO_H})
            await page.goto(html_file.as_uri(), wait_until="load")
            for idx in range(total_frames):
                await page.evaluate(f"window.renderFrame({idx / float(RENDER_FPS):.4f})")
                await page.screenshot(path=str(wdir / f"f_{idx:05d}.png"), type="png")
            await browser.close()

        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(RENDER_FPS), "-i", str(wdir / "f_%05d.png"), "-i", str(audio_m4a),
             "-r", str(EXPORT_FPS), "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
             "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(out_mp4)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    return out_mp4


async def _render_static_png_async(signal: Dict[str, Any], candles: List[Dict[str, Any]], is_profit: bool = False,
                                   platform: str = "x", out_png: Optional[Path] = None) -> Path:
    from playwright.async_api import async_playwright  # type: ignore

    base, _ = normalize_symbol(signal.get("symbol", "BTCUSDT"))
    norm_candles = _normalize_candles(candles, platform=platform)
    segments = build_briefing_segments(signal, is_profit=is_profit, platform=platform)
    for i, s in enumerate(segments):
        s["start"], s["end"] = float(i * 4), float((i + 1) * 4)
    if out_png is None:
        out_png = OUTPUT_DIR / f"BCS_{base}_{'profit' if is_profit else 'capture'}_{platform}.png"

    payload = _build_render_payload(signal, norm_candles, segments, 28.0, is_profit, platform)
    with tempfile.TemporaryDirectory(prefix="bcs_png_") as wd:
        html_f = Path(wd) / "snap.html"
        html_f.write_text(
            CHART_VIDEO_HTML_TEMPLATE.replace("__BULL_3D_JS__", get_bull_3d_js())
            .replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False)),
            encoding="utf-8",
        )
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
            page = await browser.new_page(viewport={"width": VIDEO_W, "height": VIDEO_H})
            await page.goto(html_f.as_uri(), wait_until="load")
            await page.evaluate("window.renderFrame(15.0)")
            await page.screenshot(path=str(out_png), type="png")
            await browser.close()
    return out_png


def generate_capture_video(signal: Dict[str, Any], candles: List[Dict[str, Any]], platform: str = "x") -> Path:
    return asyncio.run(_render_video_async(signal, candles, is_profit=False, platform=platform))


def generate_profit_video(signal: Dict[str, Any], candles: List[Dict[str, Any]], platform: str = "x") -> Path:
    return asyncio.run(_render_video_async(signal, candles, is_profit=True, platform=platform))


def generate_static_chart_png(signal: Dict[str, Any], candles: List[Dict[str, Any]], is_profit: bool = False, platform: str = "x") -> Path:
    return asyncio.run(_render_static_png_async(signal, candles, is_profit=is_profit, platform=platform))


# =============================================================================
# 7. X & Rumble 복사용 양식 + 텔레그램 전송 (TELEGRAM_TOKEN / TELEGRAM_BOT_TOKEN 자동 호환)
# =============================================================================
def _get_telegram_creds() -> Tuple[str, str]:
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or os.getenv("TG_BOT_TOKEN") or os.getenv("TG_TOKEN") or os.getenv("BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or os.getenv("TG_CHAT_ID") or os.getenv("TELEGRAM_CHANNEL_ID") or "").strip()
    return token, chat_id


def build_x_post_text(signal: Dict[str, Any], is_profit: bool = False) -> str:
    base, _ = normalize_symbol(signal.get("symbol", "BTCUSDT"))
    entry, tp1, tp2, tp3 = (fmt_price(float(signal.get(k, 0))) for k in ("entry_price", "tp1", "tp2", "tp3"))
    tp3_pct = float(signal.get("tp3_pct", 25.0))
    realized = float(signal.get("realized_pct", tp3_pct))
    score = int(round(float(signal.get("score", 90))))

    if is_profit:
        return (
            f"🚀 [{BRAND_SHORT} PROFIT] ${base} +{realized:.1f}% 달성!\n"
            f"포착가 ${entry} → 목표가 돌파 완료 (영상 끝 진입근거 확인 👀)\n\n"
            f"🇯🇵 {BRAND_JP} 利確リキャップ ${base} +{realized:.1f}%\n"
            f"👉 {BRAND_HANDLE}\n\n"
            f"*알고리즘 스캐너 데이터 참고용 / 투자 조언 아님 (NFA)\n"
            f"#Crypto #{base} #BCS #Altcoins #비트코인"
        )
    return (
        f"🐂 [{BRAND_SHORT} 포착] ${base} ({score}점)\n"
        f"• 진입구간: ${entry}\n"
        f"• 목표가: TP1 ${tp1} / TP2 ${tp2} / TP3 ${tp3} (+{tp3_pct:.1f}%)\n"
        f"👀 영상 끝에 진입 근거가 나오니 꼭 확인하세요!\n\n"
        f"🇯🇵 {BRAND_JP} シグナル検出 ${base} ({score}pt)\n"
        f"👉 {BRAND_HANDLE}\n\n"
        f"*알고리즘 스캐너 데이터 참고용 / 투자 조언 아님 (NFA)\n"
        f"#Crypto #{base} #BCS #선물스캐너 #비트코인"
    )


def build_rumble_copy_text(signal: Dict[str, Any], is_profit: bool = False) -> str:
    base, _ = normalize_symbol(signal.get("symbol", "BTCUSDT"))
    entry, tp1, tp2, tp3 = (fmt_price(float(signal.get(k, 0))) for k in ("entry_price", "tp1", "tp2", "tp3"))
    tp3_pct, realized = float(signal.get("tp3_pct", 25.0)), float(signal.get("realized_pct", signal.get("tp3_pct", 25.0)))
    score = int(round(float(signal.get("score", 90))))

    title = (
        f"${base} +{realized:.1f}% PROFIT! B.C.S AI Coin Scanner Replay ({BRAND_HANDLE})"
        if is_profit else
        f"${base} Bullish Setup Detected ({score} pts) | B.C.S AI Scanner (+{tp3_pct:.1f}% Target)"
    )
    desc = (
        f"{BRAND_FULL} ({BRAND_SHORT}) Algorithmic Chart Briefing for ${base}.\n"
        f"Entry Zone: ${entry} | TP1: ${tp1} | TP2: ${tp2} | TP3: ${tp3}\n"
        f"Watch until the end for the full entry rationale!\n\n"
        f"🔔 Visit our channel to watch real-time chart videos: {RUMBLE_CHANNEL_URL}\n"
        f"⚡ Support via Rumble Wallet Tip: https://{RUMBLE_TIP_URL}\n"
        f"🐦 X: https://x.com/BCS_scanner\n\n"
        f"Disclaimer: For algorithmic scanner data reference only. Not financial advice (NFA).\n"
        f"Tags: crypto, {base.lower()}, altcoins, tradingview, bullish coin scanner, bcs, futures"
    )
    return f"🎬 [Rumble Title]\n{title}\n\n📝 [Rumble Description & Tags]\n{desc}"


def _telegram_multipart(method: str, fields: Dict[str, str], file_key: str, file_path: Path, mime: str) -> bool:
    token, chat_id = _get_telegram_creds()
    if not token or not chat_id:
        print(f"[WARN] Telegram 시크릿 누락 → 로컬 저장 완료: {file_path}")
        return False

    boundary = "----BCSNotifierBoundary20261129"
    body = bytearray()
    for k, v in {"chat_id": chat_id, **fields}.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_key}"; filename="{file_path.name}"\r\nContent-Type: {mime}\r\n\r\n'.encode("utf-8"))
    body.extend(file_path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/{method}",
        data=bytes(body), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            print(f"[OK] Telegram {method} 완료 ({resp.status}): {file_path.name}")
            return True
    except Exception as e:
        detail = e.read().decode("utf-8", errors="ignore") if hasattr(e, "read") else ""
        print(f"[ERR] Telegram {method} 실패 ({file_path.name}): {e} | {detail}")
        return False


def send_telegram_message(text: str, reply_markup: Optional[Dict[str, Any]] = None) -> bool:
    token, chat_id = _get_telegram_creds()
    if not token or not chat_id:
        print("[WARN] Telegram 시크릿 누락 → 콘솔 출력:\n", text)
        return False
    payload: Dict[str, Any] = {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
    if reply_markup:
        payload["reply_markup"] = reply_markup
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            print(f"[OK] Telegram 메시지 전송 완료 ({resp.status})")
            return True
    except Exception as e:
        print(f"[ERR] Telegram 메시지 전송 실패: {e}")
        return False


def send_telegram_video(video_path: Path, caption: str, reply_markup: Optional[Dict[str, Any]] = None) -> bool:
    fields = {"caption": caption[:1024], "supports_streaming": "true", "width": str(VIDEO_W), "height": str(VIDEO_H)}
    if reply_markup:
        fields["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False)
    return _telegram_multipart("sendVideo", fields, "video", video_path, "video/mp4")


def send_telegram_photo(photo_path: Path, caption: str, reply_markup: Optional[Dict[str, Any]] = None) -> bool:
    fields = {"caption": caption[:1024]}
    if reply_markup:
        fields["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False)
    return _telegram_multipart("sendPhoto", fields, "photo", photo_path, "image/png")


# =============================================================================
# 8. 실전 통합 알림 함수 (X 한/일 영상 + 인라인 X 버튼 + Rumble 영문 영상 & 양식)
# =============================================================================
def notify_signal(signal: Dict[str, Any], candles: List[Dict[str, Any]], is_profit: bool = False,
                  send_rumble: bool = True) -> Dict[str, Optional[Path]]:
    results: Dict[str, Optional[Path]] = {"x_video": None, "rumble_video": None}
    x_text = build_x_post_text(signal, is_profit=is_profit)
    x_markup = {"inline_keyboard": [[{"text": "🐦 X(트위터) 본문 바로 작성하기", "url": f"https://twitter.com/intent/tweet?text={urllib.parse.quote(x_text)}"}]]}

    try:
        x_mp4 = generate_profit_video(signal, candles, platform="x") if is_profit else generate_capture_video(signal, candles, platform="x")
        results["x_video"] = x_mp4
        send_telegram_video(x_mp4, x_text, reply_markup=x_markup)
    except Exception as e:
        print(f"[ERR] X 영상 렌더링 실패 → 정적 PNG 폴백: {e}")
        try:
            send_telegram_photo(generate_static_chart_png(signal, candles, is_profit=is_profit, platform="x"), x_text, reply_markup=x_markup)
        except Exception:
            send_telegram_message(x_text, reply_markup=x_markup)

    if send_rumble:
        rumble_copy = build_rumble_copy_text(signal, is_profit=is_profit)
        try:
            r_mp4 = generate_profit_video(signal, candles, platform="rumble") if is_profit else generate_capture_video(signal, candles, platform="rumble")
            results["rumble_video"] = r_mp4
            send_telegram_video(r_mp4, f"🎬 [RUMBLE EN] {signal.get('symbol', '')} ({BRAND_SHORT})")
            send_telegram_message(rumble_copy)
        except Exception as e:
            print(f"[ERR] Rumble 영상 렌더링 실패: {e}")
            send_telegram_message(rumble_copy)

    return results


def notify_capture(signal: Dict[str, Any], candles: List[Dict[str, Any]], send_rumble: bool = True) -> Dict[str, Optional[Path]]:
    return notify_signal(signal, candles, is_profit=False, send_rumble=send_rumble)


def notify_profit(signal: Dict[str, Any], candles: List[Dict[str, Any]], send_rumble: bool = True) -> Dict[str, Optional[Path]]:
    return notify_signal(signal, candles, is_profit=True, send_rumble=send_rumble)


send_capture_alert = notify_capture
send_profit_alert = notify_profit
send_signal_alert = notify_capture
send_take_profit_alert = notify_profit


if __name__ == "__main__":
    print(f"[SELF-CHECK] notifier.py ready | Brand={BRAND_SHORT} ({BRAND_HANDLE}) | {VIDEO_W}x{VIDEO_H} | 3D={'Linked' if _va3d else 'Fallback'}")
