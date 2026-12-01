#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B.C.S (Bullish Coin Scanner) — Demo 4 & 5 Showcase Video Preview Generator
==========================================================================
- 브랜드 통일: B.C.S (Bullish Coin Scanner) / @BCS_scanner / ビーシーエス
- 시안 4 (4-1 포착, 4-2 익절) & 시안 5 (AI 퀀트 트레이딩 데스크) 전용
- 안정성 보강: Playwright try/finally 정리 · FFmpeg 타임아웃 · 텔레그램 HTTP 429 재시도
"""

import asyncio
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# 1차 공용 3D 모듈 연동 (함수 시그니처 불일치 시 내장 동기화 엔진으로 안전 폴백)
try:
    import video_assets_3d as _va3d  # type: ignore
except Exception:
    _va3d = None


# =============================================================================
# 1. 전역 브랜드 및 출력 설정
# =============================================================================
BRAND_SHORT = "B.C.S"
BRAND_FULL = str(getattr(_va3d, "BRAND_NAME", "BULLISH COIN SCANNER")).upper() if _va3d else "BULLISH COIN SCANNER"
BRAND_HANDLE = str(getattr(_va3d, "WATERMARK_HANDLE", "@BCS_scanner")) if _va3d else "@BCS_scanner"
BRAND_JP = "ビーシーエス"
RUMBLE_TIP_URL = "wallet.rumble.com/tip/c/c-7994484"

VIDEO_W = 1080
VIDEO_H = 1920
RENDER_FPS = 15
EXPORT_FPS = 30
MAX_DURATION_SEC = 45.0

OUTPUT_DIR = Path(os.getenv("DEMO_OUTPUT_DIR", "demo_outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. 공용 3D 얼굴 단독(Face-Only) 사이버 황소 + 콧김(Nostril Steam) JS 엔진
# =============================================================================
BULL_3D_JS = r"""
(function(global) {
  function hash01(n) {
    const x = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
    return x - Math.floor(x);
  }

  function project3D(x, y, z, yaw, pitch, roll, cx, cy, scale, fov) {
    const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
    let x1 = x * cyaw + z * syaw;
    let z1 = -x * syaw + z * cyaw;
    let y1 = y;

    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    let y2 = y1 * cp - z1 * sp;
    let z2 = y1 * sp + z1 * cp;
    let x2 = x1;

    const cr = Math.cos(roll), sr = Math.sin(roll);
    let x3 = x2 * cr - y2 * sr;
    let y3 = x2 * sr + y2 * cr;
    let z3 = z2;

    const persp = fov / (fov - z3 * 0.42);
    return {
      x: cx + x3 * scale * persp,
      y: cy + y3 * scale * persp,
      z: z3,
      p: persp
    };
  }

  function drawNostrilSteam(ctx, leftPos, rightPos, t, scale, accentRgb, intensity) {
    const boost = intensity || 1.0;
    const breathCycle = (t % 2.4) / 2.4;
    const puffEnv = breathCycle < 0.65
      ? Math.sin((breathCycle / 0.65) * Math.PI)
      : 0.15;

    const nostrils = [
      { pos: leftPos, dirX: -1 },
      { pos: rightPos, dirX: 1 }
    ];

    ctx.save();
    for (let nIdx = 0; nIdx < nostrils.length; nIdx++) {
      const origin = nostrils[nIdx].pos;
      const dirX = nostrils[nIdx].dirX;

      for (let i = 0; i < 11; i++) {
        const seed = nIdx * 37 + i * 13.7;
        const life = ((t * 0.85 + hash01(seed) * 1.4) % 1.0);
        const alphaBase = Math.sin(life * Math.PI) * (0.18 + 0.34 * puffEnv) * boost;
        if (alphaBase <= 0.01) continue;

        const spreadX = dirX * (0.14 + life * 0.62 + (hash01(seed + 3) - 0.5) * 0.22) * scale;
        const driftY = (0.04 + life * 0.38 - Math.pow(life, 2) * 0.18 + (hash01(seed + 7) - 0.5) * 0.12) * scale;
        const px = origin.x + spreadX;
        const py = origin.y + driftY;
        const radius = (0.055 + life * 0.21) * scale;

        const grad = ctx.createRadialGradient(px, py, radius * 0.1, px, py, radius);
        grad.addColorStop(0.0, `rgba(235, 255, 248, ${(alphaBase * 0.95).toFixed(3)})`);
        grad.addColorStop(0.45, `rgba(${accentRgb}, ${(alphaBase * 0.42).toFixed(3)})`);
        grad.addColorStop(1.0, `rgba(${accentRgb}, 0)`);

        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(px, py, radius, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  function drawBull3DFace(ctx, cx, cy, radius, t, opts) {
    opts = opts || {};
    const theme = opts.theme || 'bull';
    const speaking = !!opts.speaking;
    const steamBoost = opts.steamBoost !== undefined ? opts.steamBoost : 1.0;
    const showHalo = opts.showHalo !== false;

    const accentHex = theme === 'profit' ? '#00ff9d' : (theme === 'desk' ? '#18f2b2' : '#00f5a0');
    const accentRgb = theme === 'profit' ? '0, 255, 157' : '0, 245, 160';
    const cyanHex = '#00e5ff';

    const yaw = Math.sin(t * 1.15) * 0.34 + Math.sin(t * 0.47) * 0.11;
    const pitch = Math.sin(t * 1.65 + 0.6) * 0.17 + (speaking ? Math.sin(t * 7.5) * 0.045 : 0);
    const roll = Math.sin(t * 0.85 + 1.2) * 0.06;
    const floatY = Math.sin(t * 2.1) * radius * 0.045;
    const cyAnim = cy + floatY;
    const fov = 3.2;

    const P = (x, y, z) => project3D(x, y, z, yaw, pitch, roll, cx, cyAnim, radius, fov);
    const lightShift = Math.max(-1, Math.min(1, yaw * 1.8));

    ctx.save();

    if (showHalo) {
      const haloGrad = ctx.createRadialGradient(cx, cyAnim, radius * 0.25, cx, cyAnim, radius * 1.18);
      haloGrad.addColorStop(0, `rgba(${accentRgb}, 0.20)`);
      haloGrad.addColorStop(0.58, 'rgba(0, 229, 255, 0.08)');
      haloGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
      ctx.fillStyle = haloGrad;
      ctx.beginPath();
      ctx.arc(cx, cyAnim, radius * 1.18, 0, Math.PI * 2);
      ctx.fill();

      ctx.save();
      ctx.translate(cx, cyAnim);
      ctx.rotate(t * 0.55);
      ctx.strokeStyle = `rgba(${accentRgb}, 0.42)`;
      ctx.lineWidth = Math.max(1.8, radius * 0.022);
      ctx.setLineDash([radius * 0.35, radius * 0.18, radius * 0.12, radius * 0.18]);
      ctx.beginPath();
      ctx.arc(0, 0, radius * 1.03, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      ctx.save();
      ctx.translate(cx, cyAnim);
      ctx.rotate(-t * 0.38);
      ctx.strokeStyle = 'rgba(0, 229, 255, 0.28)';
      ctx.lineWidth = Math.max(1.2, radius * 0.015);
      ctx.setLineDash([radius * 0.16, radius * 0.24]);
      ctx.beginPath();
      ctx.arc(0, 0, radius * 0.94, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    function drawHorn(side) {
      const baseTop = P(side * 0.38, -0.44, -0.02);
      const baseBot = P(side * 0.48, -0.22, -0.04);
      const midOut = P(side * 0.86, -0.42, 0.12);
      const midIn = P(side * 0.72, -0.52, 0.14);
      const tip = P(side * 0.78, -0.95, 0.28);

      const hGrad = ctx.createLinearGradient(baseBot.x, baseBot.y, tip.x, tip.y);
      hGrad.addColorStop(0.0, '#123836');
      hGrad.addColorStop(0.35, '#0e9f6e');
      hGrad.addColorStop(0.75, accentHex);
      hGrad.addColorStop(1.0, '#d8ffef');

      ctx.save();
      ctx.shadowColor = accentHex;
      ctx.shadowBlur = radius * 0.18;
      ctx.fillStyle = hGrad;
      ctx.beginPath();
      ctx.moveTo(baseTop.x, baseTop.y);
      ctx.quadraticCurveTo(midIn.x, midIn.y, tip.x, tip.y);
      ctx.quadraticCurveTo(midOut.x, midOut.y, baseBot.x, baseBot.y);
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = 'rgba(220, 255, 240, 0.75)';
      ctx.lineWidth = Math.max(1.2, radius * 0.018);
      ctx.beginPath();
      ctx.moveTo(baseTop.x, baseTop.y);
      ctx.quadraticCurveTo(midIn.x, midIn.y, tip.x, tip.y);
      ctx.stroke();
      ctx.restore();
    }

    function drawEar(side) {
      const e1 = P(side * 0.50, -0.18, -0.08);
      const e2 = P(side * 0.85, -0.14, -0.18);
      const e3 = P(side * 0.66, 0.04, -0.10);

      ctx.fillStyle = '#142230';
      ctx.strokeStyle = 'rgba(0, 229, 255, 0.55)';
      ctx.lineWidth = Math.max(1.2, radius * 0.015);
      ctx.beginPath();
      ctx.moveTo(e1.x, e1.y);
      ctx.lineTo(e2.x, e2.y);
      ctx.lineTo(e3.x, e3.y);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    const leftFirst = yaw >= 0;
    const order = leftFirst ? [-1, 1] : [1, -1];
    drawEar(order[0]);
    drawHorn(order[0]);
    drawEar(order[1]);
    drawHorn(order[1]);

    const skullPts = [
      P(0.00, -0.56, 0.16),
      P(0.42, -0.44, 0.04),
      P(0.57, -0.14, -0.02),
      P(0.52,  0.22, 0.06),
      P(0.35,  0.54, 0.22),
      P(0.00,  0.66, 0.30),
      P(-0.35, 0.54, 0.22),
      P(-0.52, 0.22, 0.06),
      P(-0.57,-0.14, -0.02),
      P(-0.42,-0.44, 0.04)
    ];

    const headGrad = ctx.createLinearGradient(
      cx - radius * (0.65 - lightShift * 0.25),
      cyAnim - radius * 0.6,
      cx + radius * (0.65 + lightShift * 0.25),
      cyAnim + radius * 0.65
    );
    headGrad.addColorStop(0.0, '#1e3246');
    headGrad.addColorStop(0.32, '#0e1824');
    headGrad.addColorStop(0.52, '#233b52');
    headGrad.addColorStop(0.75, '#0b131e');
    headGrad.addColorStop(1.0, '#182b3e');

    ctx.save();
    ctx.shadowColor = 'rgba(0, 245, 160, 0.32)';
    ctx.shadowBlur = radius * 0.16;
    ctx.fillStyle = headGrad;
    ctx.beginPath();
    ctx.moveTo(skullPts[0].x, skullPts[0].y);
    for (let i = 1; i < skullPts.length; i++) ctx.lineTo(skullPts[i].x, skullPts[i].y);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = 'rgba(130, 235, 255, 0.62)';
    ctx.lineWidth = Math.max(1.5, radius * 0.022);
    ctx.stroke();
    ctx.restore();

    function drawFacet(pts3d, shade) {
      const pts = pts3d.map(pt => P(pt[0], pt[1], pt[2]));
      ctx.fillStyle = shade;
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
      ctx.closePath();
      ctx.fill();
    }

    const leftHighlight = `rgba(90, 215, 255, ${(0.08 + Math.max(0, -lightShift) * 0.14).toFixed(3)})`;
    const rightHighlight = `rgba(90, 215, 255, ${(0.08 + Math.max(0, lightShift) * 0.14).toFixed(3)})`;

    drawFacet([[-0.48, -0.10, 0.04], [-0.16, -0.05, 0.26], [-0.22, 0.34, 0.28], [-0.46, 0.22, 0.08]], leftHighlight);
    drawFacet([[0.48, -0.10, 0.04], [0.16, -0.05, 0.26], [0.22, 0.34, 0.28], [0.46, 0.22, 0.08]], rightHighlight);

    const bridgePts = [
      P(0.00, -0.52, 0.22),
      P(0.18, -0.26, 0.30),
      P(0.14,  0.18, 0.42),
      P(0.00,  0.26, 0.46),
      P(-0.14, 0.18, 0.42),
      P(-0.18,-0.26, 0.30)
    ];
    const bridgeGrad = ctx.createLinearGradient(cx, cyAnim - radius * 0.5, cx, cyAnim + radius * 0.3);
    bridgeGrad.addColorStop(0, '#2a4a66');
    bridgeGrad.addColorStop(0.5, '#132436');
    bridgeGrad.addColorStop(1, '#203b54');
    ctx.fillStyle = bridgeGrad;
    ctx.beginPath();
    ctx.moveTo(bridgePts[0].x, bridgePts[0].y);
    for (let i = 1; i < bridgePts.length; i++) ctx.lineTo(bridgePts[i].x, bridgePts[i].y);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = 'rgba(0, 229, 255, 0.45)';
    ctx.lineWidth = Math.max(1.0, radius * 0.014);
    ctx.stroke();

    const coreTop = P(0.0, -0.44, 0.28);
    const coreMid = P(0.0, -0.22, 0.35);
    const coreL = P(-0.11, -0.33, 0.31);
    const coreR = P(0.11, -0.33, 0.31);
    ctx.save();
    ctx.strokeStyle = cyanHex;
    ctx.shadowColor = cyanHex;
    ctx.shadowBlur = radius * 0.14;
    ctx.lineWidth = Math.max(1.6, radius * 0.024);
    ctx.beginPath();
    ctx.moveTo(coreTop.x, coreTop.y);
    ctx.lineTo(coreMid.x, coreMid.y);
    ctx.moveTo(coreL.x, coreL.y);
    ctx.lineTo(coreMid.x, coreMid.y);
    ctx.lineTo(coreR.x, coreR.y);
    ctx.stroke();
    ctx.restore();

    const blinkPhase = (t % 3.6);
    const blinkScale = (blinkPhase > 3.42 && blinkPhase < 3.56)
      ? Math.max(0.08, Math.abs(Math.cos(((blinkPhase - 3.42) / 0.14) * Math.PI)))
      : 1.0;

    function drawEye(side) {
      const eOuter = P(side * 0.40, -0.10, 0.20);
      const eInner = P(side * 0.15, -0.02, 0.34);
      const eTop   = P(side * 0.28, -0.12 - 0.05 * blinkScale, 0.28);
      const eBot   = P(side * 0.28, -0.01 + 0.04 * blinkScale, 0.30);

      ctx.fillStyle = '#04090f';
      ctx.beginPath();
      ctx.moveTo(eOuter.x, eOuter.y);
      ctx.lineTo(eTop.x, eTop.y);
      ctx.lineTo(eInner.x, eInner.y);
      ctx.lineTo(eBot.x, eBot.y);
      ctx.closePath();
      ctx.fill();

      ctx.save();
      ctx.shadowColor = accentHex;
      ctx.shadowBlur = radius * 0.22;
      ctx.fillStyle = accentHex;
      ctx.beginPath();
      ctx.moveTo(eOuter.x * 0.92 + eInner.x * 0.08, eOuter.y * 0.92 + eInner.y * 0.08);
      ctx.lineTo(eTop.x, eTop.y + (eBot.y - eTop.y) * 0.15);
      ctx.lineTo(eInner.x, eInner.y);
      ctx.lineTo(eBot.x, eBot.y - (eBot.y - eTop.y) * 0.15);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = '#e8fff5';
      const ex = (eOuter.x + eInner.x) * 0.5;
      const ey = (eTop.y + eBot.y) * 0.5;
      ctx.beginPath();
      ctx.ellipse(ex, ey, radius * 0.045, Math.max(1.2, radius * 0.022 * blinkScale), side * 0.25, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    drawEye(-1);
    drawEye(1);

    const snoutPts = [
      P(-0.27, 0.24, 0.44),
      P( 0.27, 0.24, 0.44),
      P( 0.33, 0.44, 0.50),
      P( 0.18, 0.56, 0.48),
      P(-0.18, 0.56, 0.48),
      P(-0.33, 0.44, 0.50)
    ];
    const snoutGrad = ctx.createLinearGradient(cx, cyAnim + radius * 0.22, cx, cyAnim + radius * 0.60);
    snoutGrad.addColorStop(0.0, '#2c4964');
    snoutGrad.addColorStop(0.45, '#132231');
    snoutGrad.addColorStop(1.0, '#0a121c');

    ctx.fillStyle = snoutGrad;
    ctx.strokeStyle = `rgba(${accentRgb}, 0.58)`;
    ctx.lineWidth = Math.max(1.4, radius * 0.020);
    ctx.beginPath();
    ctx.moveTo(snoutPts[0].x, snoutPts[0].y);
    for (let i = 1; i < snoutPts.length; i++) ctx.lineTo(snoutPts[i].x, snoutPts[i].y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    const nostrilL = P(-0.145, 0.40, 0.54);
    const nostrilR = P( 0.145, 0.40, 0.54);

    [nostrilL, nostrilR].forEach((nPos, idx) => {
      const s = idx === 0 ? -1 : 1;
      ctx.save();
      ctx.fillStyle = '#040a10';
      ctx.strokeStyle = accentHex;
      ctx.shadowColor = accentHex;
      ctx.shadowBlur = radius * 0.10;
      ctx.lineWidth = Math.max(1.2, radius * 0.016);
      ctx.beginPath();
      ctx.ellipse(nPos.x, nPos.y, radius * 0.068 * nPos.p, radius * 0.044 * nPos.p, s * 0.35, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    });

    if (speaking) {
      const voicePulse = 0.4 + 0.6 * Math.abs(Math.sin(t * 14.0));
      const mouthL = P(-0.13, 0.59, 0.46);
      const mouthR = P( 0.13, 0.59, 0.46);
      ctx.save();
      ctx.strokeStyle = accentHex;
      ctx.shadowColor = accentHex;
      ctx.shadowBlur = radius * 0.12;
      ctx.lineWidth = Math.max(2.0, radius * (0.022 + 0.020 * voicePulse));
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(mouthL.x, mouthL.y);
      ctx.lineTo(mouthR.x, mouthR.y);
      ctx.stroke();
      ctx.restore();
    }

    drawNostrilSteam(ctx, nostrilL, nostrilR, t, radius, accentRgb, steamBoost);
    ctx.restore();
  }

  global.BCSBull3D = {
    drawBull3DFace: drawBull3DFace,
    drawNostrilSteam: drawNostrilSteam,
    hash01: hash01
  };
})(window);
"""


# =============================================================================
# 3. 시안 4 (포착 4-1 / 익절 4-2) 샘플 데이터 & 리텐션 자막 타임라인 구성
# =============================================================================
def generate_ohlcv_series(
    start_price: float,
    mode: str = "capture",
    n_candles: int = 54,
    seed: int = 42,
) -> List[Dict[str, float]]:
    rng = np.random.default_rng(seed)
    candles: List[Dict[str, float]] = []
    price = start_price

    for i in range(n_candles):
        if mode == "capture":
            if i < 24:
                drift = rng.normal(-0.0006, 0.0055)
            elif i < 38:
                drift = rng.normal(0.0012, 0.0060)
            else:
                drift = rng.normal(0.0085, 0.0075)
        else:
            if i < 14:
                drift = rng.normal(0.0005, 0.0050)
            elif i < 32:
                drift = rng.normal(0.0075, 0.0075)
            elif i < 42:
                drift = rng.normal(-0.0015, 0.0060)
            else:
                drift = rng.normal(0.0110, 0.0085)

        o = price
        c = max(start_price * 0.65, o * (1.0 + drift))
        wick_up = abs(rng.normal(0.0035, 0.0030))
        wick_dn = abs(rng.normal(0.0035, 0.0030))
        h = max(o, c) * (1.0 + wick_up)
        l = min(o, c) * (1.0 - wick_dn)

        vol_base = 120.0 + rng.uniform(0, 90)
        if (mode == "capture" and i >= 38) or (mode == "profit" and (16 <= i <= 30 or i >= 43)):
            vol_base *= rng.uniform(2.2, 4.6)

        candles.append({
            "o": round(float(o), 6),
            "h": round(float(h), 6),
            "l": round(float(l), 6),
            "c": round(float(c), 6),
            "v": round(float(vol_base), 2),
        })
        price = c

    return candles


def build_demo4_payload(mode: str = "capture", lang: str = "ko") -> Dict[str, Any]:
    is_profit = (mode == "profit")

    if not is_profit:
        symbol = "HAEDAL/USDT"
        candles = generate_ohlcv_series(0.1420, mode="capture", n_candles=54, seed=108)
        entry_idx = 39
        entry_price = candles[entry_idx]["c"]
        sl_price = round(entry_price * 0.945, 5)
        tp1 = round(entry_price * 1.08, 5)
        tp2 = round(entry_price * 1.16, 5)
        tp3 = round(entry_price * 1.26, 5)
        headline_badge = "PROFIT SETUP"
        roi_text = "+26.0% TARGET"
        engine_subtitle = "REAL-TIME CAPTURE SNAPSHOT"
        metrics_10 = [
            {"k": "AI SCORE", "v": "94.2 / 100", "ok": True},
            {"k": "RSI (14)", "v": "58.4 BULL", "ok": True},
            {"k": "VOL SURGE", "v": "4.8x AVG", "ok": True},
            {"k": "ATR VOLAT", "v": "3.42%", "ok": True},
            {"k": "FUNDING", "v": "-0.024%", "ok": True},
            {"k": "OI DELTA", "v": "+18.6%", "ok": True},
            {"k": "EMA ALIGN", "v": "20>50>200", "ok": True},
            {"k": "OBV SLOPE", "v": "+2.74 SIG", "ok": True},
            {"k": "FIB ZONE", "v": "0.618 HOLD", "ok": True},
            {"k": "R:R RATIO", "v": "1 : 3.4", "ok": True},
        ]

        if lang == "en":
            segments = [
                {
                    "tag": "OPENING",
                    "text": f"B.C.S AI Scanner just detected a high-conviction long setup on {symbol.split('/')[0]}.",
                    "tts": f"B C S AI scanner just detected a high conviction long setup on {symbol.split('/')[0]}.",
                },
                {
                    "tag": "WATCH TILL END",
                    "text": "Full entry rationale is revealed at the end of the video — stay tuned! 👀",
                    "tts": "The full entry rationale is revealed at the end of this video, so make sure to watch till the end.",
                },
                {
                    "tag": "LEVELS",
                    "text": f"Entry {entry_price:.5f} · Stop {sl_price:.5f} · Targets up to +26.0% (TP1~TP3).",
                    "tts": f"Key entry sits near {entry_price:.4f}, with structured take profit targets up to twenty six percent.",
                },
                {
                    "tag": "ENTRY RATIONALE",
                    "text": "Capture Reason: 4.8x volume surge, negative funding squeeze, 0.618 Fib defense & full EMA alignment.",
                    "tts": "Here is the capture rationale: four point eight x volume surge, negative funding squeeze, and clean golden pocket defense.",
                },
                {
                    "tag": "RUMBLE CTA",
                    "text": "Visit our channel to watch real-time chart videos! (Not Financial Advice)",
                    "tts": "Visit our channel to watch real-time chart videos!",
                },
            ]
        else:
            segments = [
                {
                    "tag": "B.C.S 포착",
                    "text": f"B.C.S 스캐너가 {symbol.split('/')[0]} 94점 강력 매수 셋업을 포착했습니다.",
                    "tts": f"비씨에스 스캐너가 {symbol.split('/')[0]} 구십사점 강력 매수 셋업을 포착했습니다.",
                },
                {
                    "tag": "끝까지 확인",
                    "text": "영상 끝에 진입 근거가 나오니 꼭 확인하세요 👀",
                    "tts": "영상 끝에 진입 근거가 나오니 꼭 확인하세요.",
                },
                {
                    "tag": "핵심 가격대",
                    "text": f"진입가 {entry_price:.5f} · 손절 {sl_price:.5f} · 목표가 TP1~TP3 (+26.0%)",
                    "tts": "진입 구간과 손절 라인을 기준으로 일차부터 삼차 목표가 최대 플러스 이십육 퍼센트 구간을 추적합니다.",
                },
                {
                    "tag": "포착 진입 근거",
                    "text": "진입 근거: 거래량 4.8배 폭증 · 음수 펀딩(-0.024%) · 피보나치 0.618 지지 · EMA 정배열 완성 (투자 조언 아님)",
                    "tts": "포착 진입 근거입니다. 평균 대비 사점팔배 거래량 폭증과 음수 펀딩비, 피보나치 영점 육일팔 지지 및 이평선 정배열이 동시에 확인되었습니다.",
                },
            ]
    else:
        symbol = "MOVE/USDT"
        candles = generate_ohlcv_series(0.4150, mode="profit", n_candles=54, seed=209)
        entry_idx = 14
        entry_price = candles[entry_idx]["c"]
        final_price = candles[-1]["c"]
        realized_pct = max(18.4, ((final_price - entry_price) / entry_price) * 100.0)
        sl_price = round(entry_price * 0.94, 5)
        tp1 = round(entry_price * 1.07, 5)
        tp2 = round(entry_price * 1.14, 5)
        tp3 = round(max(final_price * 0.985, entry_price * 1.21), 5)
        headline_badge = "PROFIT"
        roi_text = f"+{realized_pct:.1f}%"
        engine_subtitle = "TAKE-PROFIT VERIFICATION SNAPSHOT"
        metrics_10 = [
            {"k": "AI SCORE", "v": "91.8 / 100", "ok": True},
            {"k": "RSI ENTRY", "v": "54.2 → 74.1", "ok": True},
            {"k": "VOL SURGE", "v": "5.3x BREAK", "ok": True},
            {"k": "ATR VOLAT", "v": "4.15%", "ok": True},
            {"k": "FUNDING", "v": "-0.031%", "ok": True},
            {"k": "OI DELTA", "v": "+24.9%", "ok": True},
            {"k": "HOLD TIME", "v": "11H 40M", "ok": True},
            {"k": "MAX DD", "v": "-1.4% ONLY", "ok": True},
            {"k": "TP STATUS", "v": "TP1·2·3 HIT", "ok": True},
            {"k": "REALIZED", "v": f"+{realized_pct:.1f}%", "ok": True},
        ]

        if lang == "en":
            segments = [
                {
                    "tag": "PROFIT HIT",
                    "text": f"B.C.S Profit Recap! {symbol.split('/')[0]} smashed TP3 for {roi_text}!",
                    "tts": f"B C S profit recap! {symbol.split('/')[0]} smashed take profit three for plus {realized_pct:.1f} percent!",
                },
                {
                    "tag": "WATCH TILL END",
                    "text": "Original entry rationale is revealed at the end — don't miss it! 👀",
                    "tts": "The original entry rationale is revealed at the end of the video, so make sure to watch till the end.",
                },
                {
                    "tag": "PROFIT RUN",
                    "text": f"Clean breakout from {entry_price:.4f} straight through TP1, TP2, and TP3 with only -1.4% drawdown.",
                    "tts": "Price broke out cleanly from our alert zone and swept every target with minimal drawdown.",
                },
                {
                    "tag": "ENTRY RATIONALE",
                    "text": "Why B.C.S alerted: 5.3x volume breakout, -0.031% funding short squeeze & +24.9% OI expansion.",
                    "tts": "Here is why B C S caught this move early: five point three x volume breakout, negative funding squeeze, and surging open interest.",
                },
                {
                    "tag": "RUMBLE CTA",
                    "text": "Visit our channel to watch real-time chart videos! (Not Financial Advice)",
                    "tts": "Visit our channel to watch real-time chart videos!",
                },
            ]
        else:
            segments = [
                {
                    "tag": "PROFIT 달성",
                    "text": f"B.C.S 익절 리캡! {symbol.split('/')[0]} 최종 목표가 돌파 {roi_text} 수익 달성!",
                    "tts": f"비씨에스 익절 리캡! {symbol.split('/')[0]} 종목이 최종 목표가를 돌파하며 플러스 {realized_pct:.1f} 퍼센트 수익을 달성했습니다!",
                },
                {
                    "tag": "끝까지 확인",
                    "text": "영상 끝에 진입 근거가 나오니 꼭 확인하세요 👀",
                    "tts": "영상 끝에 진입 근거가 나오니 꼭 확인하세요.",
                },
                {
                    "tag": "수익 흐름",
                    "text": f"포착가 {entry_price:.4f} 진입 후 최대 낙폭 -1.4% 이내로 TP1·TP2·TP3 연속 돌파!",
                    "tts": "포착 구간 진입 이후 큰 흔들림 없이 일차, 이차, 삼차 목표가를 차례로 돌파하며 완벽한 추세가 터졌습니다.",
                },
                {
                    "tag": "포착 진입 근거",
                    "text": "포착 당시 근거: 매집봉 5.3배 거래량 폭발 · 음수 펀딩(-0.031%) 숏스퀴즈 · 미결제약정 +24.9% 급증 (투자 조언 아님)",
                    "tts": "당시 포착 진입 근거입니다. 오점삼배 거래량 폭발과 음수 펀딩비 숏스퀴즈, 그리고 미결제약정 급증이 동시에 포착된 자리였습니다.",
                },
            ]

    return {
        "mode": mode,
        "lang": lang,
        "brandShort": BRAND_SHORT,
        "brandFull": BRAND_FULL,
        "handle": BRAND_HANDLE,
        "rumbleUrl": RUMBLE_TIP_URL,
        "symbol": symbol,
        "headlineBadge": headline_badge,
        "roiText": roi_text,
        "engineSubtitle": engine_subtitle,
        "entryIdx": entry_idx,
        "entryPrice": entry_price,
        "slPrice": sl_price,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "candles": candles,
        "metrics10": metrics_10,
        "segments": segments,
    }


# =============================================================================
# 4. 시안 4 HTML/Canvas 렌더러
# =============================================================================
DEMO4_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1080px;
    height: 1920px;
    overflow: hidden;
    background: #040812;
    font-family: 'Noto Sans CJK KR', 'Malgun Gothic', 'Apple SD Gothic Neo', 'Segoe UI', sans-serif;
    color: #eaf6ff;
  }
  canvas { display: block; width: 1080px; height: 1920px; }
</style>
</head>
<body>
<canvas id="stage" width="1080" height="1920"></canvas>
<script>
__BULL_3D_JS__
</script>
<script>
const DATA = __PAYLOAD_JSON__;
const canvas = document.getElementById('stage');
const ctx = canvas.getContext('2d');
const W = 1080, H = 1920;
const NODE_ORDER = [7, 2, 9, 0, 5, 8, 3, 6, 1, 4];

function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
function easeOutCubic(x) { return 1 - Math.pow(1 - clamp(x, 0, 1), 3); }
function easeInOutQuad(x) {
  x = clamp(x, 0, 1);
  return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
}

function roundRect(c, x, y, w, h, r) {
  c.beginPath();
  c.moveTo(x + r, y);
  c.arcTo(x + w, y, x + w, y + h, r);
  c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r);
  c.arcTo(x, y, x + w, y, r);
  c.closePath();
}

function wrapText(c, text, maxWidth) {
  const words = text.split(' ');
  const lines = [];
  let line = '';
  for (let i = 0; i < words.length; i++) {
    const test = line ? (line + ' ' + words[i]) : words[i];
    if (c.measureText(test).width > maxWidth && line) {
      lines.push(line);
      line = words[i];
    } else {
      line = test;
    }
  }
  if (line) lines.push(line);
  return lines;
}

function drawBackground(t) {
  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0.0, '#050b16');
  bg.addColorStop(0.5, '#071122');
  bg.addColorStop(1.0, '#030710');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = 'rgba(0, 229, 255, 0.045)';
  ctx.lineWidth = 1;
  const step = 60;
  for (let x = 0; x <= W; x += step) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
  }
  for (let y = 0; y <= H; y += step) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  const glow = ctx.createRadialGradient(W * 0.5, 220, 40, W * 0.5, 220, 560);
  glow.addColorStop(0, 'rgba(0, 245, 160, 0.12)');
  glow.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, W, 760);
}

function drawChartScene(t) {
  const isProfit = DATA.mode === 'profit';
  const accent = isProfit ? '#00ff9d' : '#00f5a0';
  const chartT = Math.max(0, t - 3.0);
  const totalChartDur = Math.max(12.0, DATA.totalDuration - 3.0);
  const prog = clamp(chartT / (totalChartDur * 0.78), 0, 1);

  roundRect(ctx, 44, 48, W - 88, 146, 26);
  ctx.fillStyle = 'rgba(10, 20, 36, 0.90)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(0, 245, 160, 0.42)';
  ctx.lineWidth = 2.2;
  ctx.stroke();

  ctx.fillStyle = accent;
  ctx.font = '800 32px sans-serif';
  ctx.fillText(`${DATA.brandShort}  ·  ${DATA.handle}`, 78, 102);

  ctx.fillStyle = '#ffffff';
  ctx.font = '900 52px sans-serif';
  ctx.fillText(DATA.symbol, 78, 164);

  const badgeW = 350, badgeH = 98, badgeX = W - 44 - badgeW - 22, badgeY = 72;
  const bGrad = ctx.createLinearGradient(badgeX, badgeY, badgeX + badgeW, badgeY + badgeH);
  bGrad.addColorStop(0, isProfit ? 'rgba(0, 255, 157, 0.25)' : 'rgba(0, 229, 255, 0.22)');
  bGrad.addColorStop(1, 'rgba(0, 245, 160, 0.08)');
  roundRect(ctx, badgeX, badgeY, badgeW, badgeH, 20);
  ctx.fillStyle = bGrad;
  ctx.fill();
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.5;
  ctx.stroke();

  ctx.textAlign = 'center';
  ctx.fillStyle = '#aefce0';
  ctx.font = '800 24px sans-serif';
  ctx.fillText(DATA.headlineBadge, badgeX + badgeW / 2, badgeY + 36);

  ctx.fillStyle = accent;
  ctx.font = '900 42px sans-serif';
  ctx.fillText(DATA.roiText, badgeX + badgeW / 2, badgeY + 82);
  ctx.textAlign = 'left';

  const cx0 = 44, cy0 = 224, cw = W - 88, ch = 1090;
  roundRect(ctx, cx0, cy0, cw, ch, 28);
  ctx.fillStyle = 'rgba(7, 15, 29, 0.92)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(0, 229, 255, 0.25)';
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = 'rgba(0, 245, 160, 0.12)';
  roundRect(ctx, cx0 + 26, cy0 + 22, 168, 42, 12);
  ctx.fill();
  ctx.fillStyle = accent;
  ctx.font = '800 22px sans-serif';
  ctx.fillText('● PROFIT', cx0 + 48, cy0 + 50);

  ctx.fillStyle = '#8fb3d4';
  ctx.font = '700 22px sans-serif';
  ctx.fillText('15M FUTURES  |  AI FIB & TARGET OVERLAY', cx0 + 214, cy0 + 50);

  ctx.save();
  ctx.fillStyle = 'rgba(255, 255, 255, 0.055)';
  ctx.font = '900 84px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(`${DATA.brandShort}  ${DATA.handle}`, cx0 + cw / 2, cy0 + ch * 0.48);
  ctx.restore();
  ctx.textAlign = 'left';

  const candles = DATA.candles;
  const visibleCount = Math.max(8, Math.floor(10 + (candles.length - 10) * easeOutCubic(prog)));
  const plotX = cx0 + 32, plotY = cy0 + 96, plotW = cw - 170, plotH = ch - 260;

  let minP = Math.min(DATA.slPrice, ...candles.map(c => c.l));
  let maxP = Math.max(DATA.tp3, ...candles.map(c => c.h));
  const pad = (maxP - minP) * 0.08;
  minP -= pad; maxP += pad;

  const yOf = (p) => plotY + plotH - ((p - minP) / (maxP - minP)) * plotH;

  const fmtPriceJS = (p) => {
    const v = Number(p);
    if (!isFinite(v) || v <= 0) return '0.0000';
    if (v >= 1000) return v.toFixed(2);
    if (v >= 10) return v.toFixed(3);
    if (v >= 1) return v.toFixed(4);
    if (v >= 0.01) return v.toFixed(5);
    return v.toFixed(6);
  };

  ctx.font = '600 20px monospace';
  for (let g = 0; g <= 5; g++) {
    const py = plotY + (plotH * g) / 5;
    const pv = maxP - ((maxP - minP) * g) / 5;
    ctx.strokeStyle = 'rgba(130, 180, 220, 0.09)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(plotX, py); ctx.lineTo(plotX + plotW, py); ctx.stroke();
    ctx.fillStyle = '#6f8ea8';
    ctx.fillText(fmtPriceJS(pv), plotX + plotW + 14, py + 7);
  }

  const levels = [
    { label: 'TP3', price: DATA.tp3, color: '#00ff9d' },
    { label: 'TP2', price: DATA.tp2, color: '#00e5ff' },
    { label: 'TP1', price: DATA.tp1, color: '#47ffd1' },
    { label: 'ENTRY', price: DATA.entryPrice, color: '#ffffff' },
    { label: 'SL', price: DATA.slPrice, color: '#ff4d6d' }
  ];

  const yEntry = yOf(DATA.entryPrice);
  const yTp3 = yOf(DATA.tp3);
  const zoneGrad = ctx.createLinearGradient(0, yTp3, 0, yEntry);
  zoneGrad.addColorStop(0, 'rgba(0, 255, 157, 0.14)');
  zoneGrad.addColorStop(1, 'rgba(0, 255, 157, 0.02)');
  ctx.fillStyle = zoneGrad;
  ctx.fillRect(plotX, yTp3, plotW, Math.max(0, yEntry - yTp3));

  levels.forEach(lv => {
    const ly = yOf(lv.price);
    ctx.save();
    ctx.strokeStyle = lv.color;
    ctx.globalAlpha = 0.72;
    ctx.lineWidth = lv.label === 'ENTRY' ? 2.2 : 1.8;
    ctx.setLineDash(lv.label === 'ENTRY' ? [10, 6] : [6, 6]);
    ctx.beginPath(); ctx.moveTo(plotX, ly); ctx.lineTo(plotX + plotW, ly); ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    roundRect(ctx, plotX + plotW + 8, ly - 15, 134, 30, 7);
    ctx.fillStyle = lv.color;
    ctx.fill();
    ctx.fillStyle = '#041018';
    ctx.font = '800 18px sans-serif';
    ctx.fillText(`${lv.label} ${fmtPriceJS(lv.price)}`, plotX + plotW + 14, ly + 6);
    ctx.restore();
  });

  const stepX = plotW / candles.length;
  const maxVol = Math.max(...candles.map(c => c.v));
  const volBaseY = cy0 + ch - 28;
  const volMaxH = 128;

  const emaPts = [];
  let emaVal = candles[0].c;
  const alphaEma = 2 / (12 + 1);

  for (let i = 0; i < visibleCount; i++) {
    const c = candles[i];
    emaVal = i === 0 ? c.c : (c.c * alphaEma + emaVal * (1 - alphaEma));
    const cxBar = plotX + (i + 0.5) * stepX;
    emaPts.push({ x: cxBar, y: yOf(emaVal) });

    const bull = c.c >= c.o;
    const col = bull ? '#00f5a0' : '#ff4d6d';

    const vh = (c.v / maxVol) * volMaxH;
    ctx.fillStyle = bull ? 'rgba(0, 245, 160, 0.28)' : 'rgba(255, 77, 109, 0.25)';
    ctx.fillRect(cxBar - stepX * 0.34, volBaseY - vh, stepX * 0.68, vh);

    const yH = yOf(c.h), yL = yOf(c.l), yO = yOf(c.o), yC = yOf(c.c);
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(cxBar, yH); ctx.lineTo(cxBar, yL); ctx.stroke();

    const bodyY = Math.min(yO, yC);
    const bodyH = Math.max(3.5, Math.abs(yC - yO));
    ctx.fillStyle = col;
    ctx.fillRect(cxBar - stepX * 0.34, bodyY, stepX * 0.68, bodyH);
  }

  if (emaPts.length > 1) {
    ctx.save();
    ctx.strokeStyle = '#00e5ff';
    ctx.shadowColor = '#00e5ff';
    ctx.shadowBlur = 10;
    ctx.lineWidth = 3.0;
    ctx.beginPath();
    ctx.moveTo(emaPts[0].x, emaPts[0].y);
    for (let i = 1; i < emaPts.length; i++) ctx.lineTo(emaPts[i].x, emaPts[i].y);
    ctx.stroke();
    ctx.restore();
  }

  if (visibleCount > DATA.entryIdx) {
    const ex = plotX + (DATA.entryIdx + 0.5) * stepX;
    const ey = yOf(candles[DATA.entryIdx].l) + 28;
    ctx.save();
    ctx.fillStyle = '#00ff9d';
    ctx.shadowColor = '#00ff9d';
    ctx.shadowBlur = 16;
    ctx.beginPath();
    ctx.moveTo(ex, ey - 22);
    ctx.lineTo(ex - 16, ey + 8);
    ctx.lineTo(ex + 16, ey + 8);
    ctx.closePath();
    ctx.fill();
    ctx.font = '900 22px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('B.C.S ENTRY', ex, ey + 34);
    ctx.restore();
    ctx.textAlign = 'left';
  }

  const hudY = 1354;
  let curSeg = DATA.segments[0];
  for (let i = 0; i < DATA.segments.length; i++) {
    const s = DATA.segments[i];
    if (t >= s.start && t <= s.end + 0.25) {
      curSeg = s;
      break;
    }
    if (t > s.end) curSeg = s;
  }

  const bullCx = 214;
  const bullCy = hudY + 224;
  const speakingNow = (t >= 3.2 && t <= DATA.totalDuration - 0.5);
  window.BCSBull3D.drawBull3DFace(ctx, bullCx, bullCy, 158, t, {
    theme: isProfit ? 'profit' : 'bull',
    speaking: speakingNow,
    steamBoost: 1.15,
    showHalo: true
  });

  roundRect(ctx, 74, hudY + 402, 280, 44, 14);
  ctx.fillStyle = 'rgba(0, 245, 160, 0.16)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(0, 245, 160, 0.55)';
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.textAlign = 'center';
  ctx.fillStyle = '#00ff9d';
  ctx.font = '800 22px sans-serif';
  ctx.fillText('B.C.S AI BULL BOT', 214, hudY + 432);
  ctx.textAlign = 'left';

  const subX = 414, subY = hudY + 26, subW = W - subX - 44, subH = 418;
  roundRect(ctx, subX, subY, subW, subH, 26);
  ctx.fillStyle = 'rgba(9, 19, 36, 0.94)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(0, 245, 160, 0.50)';
  ctx.lineWidth = 2.4;
  ctx.stroke();

  const isHook = curSeg.tag.includes('끝까지') || curSeg.tag.includes('WATCH');
  const isReason = curSeg.tag.includes('근거') || curSeg.tag.includes('RATIONALE');
  const tagColor = isHook ? '#ffd166' : (isReason ? '#00e5ff' : '#00ff9d');

  roundRect(ctx, subX + 26, subY + 26, 260, 46, 12);
  ctx.fillStyle = tagColor;
  ctx.fill();
  ctx.fillStyle = '#04101a';
  ctx.font = '900 24px sans-serif';
  ctx.fillText(`▶ ${curSeg.tag}`, subX + 42, subY + 57);

  ctx.fillStyle = '#7ea6c8';
  ctx.font = '700 20px monospace';
  ctx.textAlign = 'right';
  ctx.fillText(`${Math.min(t, DATA.totalDuration).toFixed(1)}s / ${DATA.totalDuration.toFixed(0)}s`, subX + subW - 26, subY + 56);
  ctx.textAlign = 'left';

  ctx.fillStyle = '#ffffff';
  ctx.font = '800 35px sans-serif';
  const lines = wrapText(ctx, curSeg.text, subW - 56);
  const startTextY = subY + 132;
  lines.slice(0, 5).forEach((ln, idx) => {
    ctx.fillText(ln, subX + 28, startTextY + idx * 50);
  });

  const waveY = subY + subH - 42;
  for (let b = 0; b < 32; b++) {
    const amp = speakingNow ? 6 + Math.abs(Math.sin(t * 11.0 + b * 0.65)) * 22 : 4;
    ctx.fillStyle = b % 2 === 0 ? 'rgba(0, 255, 157, 0.72)' : 'rgba(0, 229, 255, 0.65)';
    ctx.fillRect(subX + 28 + b * 17.5, waveY - amp / 2, 9, amp);
  }

  ctx.textAlign = 'center';
  ctx.fillStyle = '#7395b4';
  ctx.font = '700 22px sans-serif';
  ctx.fillText(`${DATA.brandFull} (${DATA.handle})  ·  ${DATA.rumbleUrl}  ·  NFA`, W / 2, H - 34);
  ctx.textAlign = 'left';
}

function drawAIEngineOverlay(t, opacity, blurPx) {
  if (opacity <= 0.01) return;
  const engT = Math.max(0, t - 1.0);

  ctx.save();
  ctx.globalAlpha = clamp(opacity, 0, 1);
  if (blurPx > 0.2) {
    ctx.filter = `blur(${blurPx.toFixed(1)}px)`;
  }

  const bg = ctx.createRadialGradient(W / 2, H * 0.44, 80, W / 2, H * 0.44, 1180);
  bg.addColorStop(0.0, '#0a1d33');
  bg.addColorStop(0.55, '#050d1c');
  bg.addColorStop(1.0, '#02050c');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  roundRect(ctx, 56, 76, W - 112, 168, 28);
  ctx.fillStyle = 'rgba(10, 24, 44, 0.90)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(0, 245, 160, 0.55)';
  ctx.lineWidth = 2.4;
  ctx.stroke();

  ctx.textAlign = 'center';
  ctx.fillStyle = '#00e5ff';
  ctx.font = '800 26px monospace';
  ctx.fillText(`B.C.S NEURAL ENGINE v4.2  ·  ${DATA.engineSubtitle}`, W / 2, 128);

  ctx.fillStyle = '#ffffff';
  ctx.font = '900 58px sans-serif';
  ctx.fillText(`${DATA.symbol}  ·  ${DATA.headlineBadge}`, W / 2, 206);
  ctx.textAlign = 'left';

  const coreX = W / 2;
  const coreY = 890;

  const nodeCoords = [];
  for (let i = 0; i < 10; i++) {
    const isLeft = i < 5;
    const row = i % 5;
    const cardW = 310, cardH = 122;
    const x = isLeft ? 54 : (W - 54 - cardW);
    const y = 330 + row * 246;
    nodeCoords.push({
      idx: i, x, y, w: cardW, h: cardH,
      anchorX: isLeft ? (x + cardW) : x,
      anchorY: y + cardH / 2,
      metric: DATA.metrics10[i]
    });
  }

  nodeCoords.forEach((nd) => {
    const orderRank = NODE_ORDER.indexOf(nd.idx);
    const fireStart = orderRank * 0.14;
    const active = clamp((engT - fireStart) / 0.35, 0, 1);

    const ctrlX = (nd.anchorX + coreX) * 0.5;
    const ctrlY = nd.anchorY * 0.72 + coreY * 0.28;

    ctx.save();
    ctx.strokeStyle = active > 0.05
      ? `rgba(0, 245, 160, ${(0.22 + active * 0.58).toFixed(3)})`
      : 'rgba(80, 130, 180, 0.14)';
    ctx.lineWidth = active > 0.05 ? 3.0 : 1.5;
    ctx.beginPath();
    ctx.moveTo(nd.anchorX, nd.anchorY);
    ctx.quadraticCurveTo(ctrlX, ctrlY, coreX, coreY);
    ctx.stroke();

    if (active > 0.05) {
      const pT = ((engT * 1.35 + orderRank * 0.19) % 1.0);
      const inv = 1 - pT;
      const px = inv * inv * nd.anchorX + 2 * inv * pT * ctrlX + pT * pT * coreX;
      const py = inv * inv * nd.anchorY + 2 * inv * pT * ctrlY + pT * pT * coreY;

      ctx.shadowColor = '#00ff9d';
      ctx.shadowBlur = 18;
      ctx.fillStyle = '#d6fff0';
      ctx.beginPath();
      ctx.arc(px, py, 7.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  });

  for (let p = 0; p < 56; p++) {
    const ang = (p / 56) * Math.PI * 2 + engT * 1.4;
    const rad = 215 + Math.sin(p * 3.1 + engT * 2.5) * 34;
    const px = coreX + Math.cos(ang) * rad;
    const py = coreY + Math.sin(ang) * rad * 0.88;
    const alpha = 0.25 + 0.55 * Math.abs(Math.sin(ang + engT));
    ctx.fillStyle = p % 2 === 0
      ? `rgba(0, 255, 157, ${alpha.toFixed(3)})`
      : `rgba(0, 229, 255, ${alpha.toFixed(3)})`;
    ctx.beginPath();
    ctx.arc(px, py, 3.2, 0, Math.PI * 2);
    ctx.fill();
  }

  window.BCSBull3D.drawBull3DFace(ctx, coreX, coreY, 178, t, {
    theme: DATA.mode === 'profit' ? 'profit' : 'bull',
    speaking: true,
    steamBoost: 1.35,
    showHalo: true
  });

  nodeCoords.forEach((nd) => {
    const orderRank = NODE_ORDER.indexOf(nd.idx);
    const fireStart = orderRank * 0.14;
    const active = easeOutCubic((engT - fireStart) / 0.32);

    ctx.save();
    roundRect(ctx, nd.x, nd.y, nd.w, nd.h, 20);
    ctx.fillStyle = active > 0.1
      ? `rgba(11, 28, 48, ${(0.82 + 0.14 * active).toFixed(3)})`
      : 'rgba(8, 16, 30, 0.65)';
    ctx.fill();
    ctx.strokeStyle = active > 0.1
      ? `rgba(0, 255, 157, ${(0.35 + 0.65 * active).toFixed(3)})`
      : 'rgba(90, 130, 170, 0.25)';
    ctx.lineWidth = active > 0.1 ? 2.6 : 1.4;
    ctx.stroke();

    ctx.fillStyle = active > 0.2 ? '#00ff9d' : '#35516d';
    ctx.beginPath();
    ctx.arc(nd.x + 26, nd.y + 36, 7, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#8cb6d9';
    ctx.font = '800 22px monospace';
    ctx.fillText(nd.metric.k, nd.x + 46, nd.y + 44);

    ctx.fillStyle = active > 0.2 ? '#ffffff' : '#55708a';
    ctx.font = '900 34px sans-serif';
    ctx.fillText(nd.metric.v, nd.x + 24, nd.y + 96);
    ctx.restore();
  });

  const barX = 76, barY = 1664, barW = W - 152, barH = 140;
  roundRect(ctx, barX, barY, barW, barH, 24);
  ctx.fillStyle = 'rgba(10, 24, 44, 0.90)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(0, 229, 255, 0.45)';
  ctx.lineWidth = 2;
  ctx.stroke();

  const scanPct = Math.round(clamp(engT / 1.75, 0, 1) * 100);
  ctx.fillStyle = '#00ff9d';
  ctx.font = '800 28px monospace';
  ctx.fillText(`AI QUANT CONSENSUS VERIFIED: ${scanPct}%`, barX + 34, barY + 56);

  roundRect(ctx, barX + 34, barY + 80, barW - 68, 28, 14);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.10)';
  ctx.fill();
  const fillW = Math.max(28, (barW - 68) * (scanPct / 100));
  const pGrad = ctx.createLinearGradient(barX + 34, 0, barX + 34 + fillW, 0);
  pGrad.addColorStop(0, '#00e5ff');
  pGrad.addColorStop(1, '#00ff9d');
  roundRect(ctx, barX + 34, barY + 80, fillW, 28, 14);
  ctx.fillStyle = pGrad;
  ctx.fill();

  ctx.restore();
}

function drawThumbnail(t) {
  drawBackground(t);
  const isProfit = DATA.mode === 'profit';
  const accent = isProfit ? '#00ff9d' : '#00f5a0';

  const grad = ctx.createRadialGradient(W / 2, 760, 60, W / 2, 760, 720);
  grad.addColorStop(0, 'rgba(0, 245, 160, 0.24)');
  grad.addColorStop(0.6, 'rgba(0, 229, 255, 0.08)');
  grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  roundRect(ctx, W / 2 - 260, 110, 520, 76, 38);
  ctx.fillStyle = 'rgba(0, 245, 160, 0.16)';
  ctx.fill();
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.6;
  ctx.stroke();

  ctx.textAlign = 'center';
  ctx.fillStyle = accent;
  ctx.font = '900 34px sans-serif';
  ctx.fillText(`${DATA.brandShort}  ·  ${DATA.handle}`, W / 2, 160);

  window.BCSBull3D.drawBull3DFace(ctx, W / 2, 660, 290, t + 0.4, {
    theme: isProfit ? 'profit' : 'bull',
    speaking: false,
    steamBoost: 1.4,
    showHalo: true
  });

  ctx.fillStyle = '#ffffff';
  ctx.font = '900 96px sans-serif';
  ctx.fillText(DATA.symbol, W / 2, 1170);

  roundRect(ctx, 130, 1236, W - 260, 178, 34);
  ctx.fillStyle = 'rgba(0, 255, 157, 0.18)';
  ctx.fill();
  ctx.strokeStyle = accent;
  ctx.lineWidth = 4;
  ctx.stroke();

  ctx.fillStyle = '#c8ffea';
  ctx.font = '800 36px sans-serif';
  ctx.fillText(DATA.headlineBadge, W / 2, 1300);
  ctx.fillStyle = accent;
  ctx.font = '900 84px sans-serif';
  ctx.fillText(DATA.roiText, W / 2, 1390);

  ctx.fillStyle = '#ffd166';
  ctx.font = '800 38px sans-serif';
  const hookLine = DATA.lang === 'en'
    ? 'AI ENTRY RATIONALE AT THE END 👀'
    : '영상 끝에 진입 근거 공개 👀';
  ctx.fillText(hookLine, W / 2, 1560);

  ctx.fillStyle = '#7ea6c8';
  ctx.font = '700 26px sans-serif';
  ctx.fillText(`${DATA.brandFull}  ·  ${DATA.rumbleUrl}`, W / 2, 1790);
  ctx.textAlign = 'left';
}

window.renderFrame = function(t) {
  ctx.clearRect(0, 0, W, H);
  if (t < 1.0) {
    drawThumbnail(t);
  } else if (t < 3.0) {
    drawAIEngineOverlay(t, 1.0, 0.0);
  } else if (t < 4.0) {
    const fade = easeInOutQuad((t - 3.0) / 1.0);
    drawBackground(t);
    drawChartScene(t);
    drawAIEngineOverlay(t, 1.0 - fade, fade * 18.0);
  } else {
    drawBackground(t);
    drawChartScene(t);
  }
};

window.renderFrame(0);
</script>
</body>
</html>
"""


# =============================================================================
# 5. 시안 5 HTML/Canvas 렌더러 (B.C.S AI QUANT TRADING DESK)
# =============================================================================
DEMO5_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1080px;
    height: 1920px;
    overflow: hidden;
    background: #030712;
    font-family: 'Noto Sans CJK KR', 'Malgun Gothic', 'Segoe UI', sans-serif;
    color: #e6f4ff;
  }
  canvas { display: block; width: 1080px; height: 1920px; }
</style>
</head>
<body>
<canvas id="desk" width="1080" height="1920"></canvas>
<script>
__BULL_3D_JS__
</script>
<script>
const DESK = __PAYLOAD_JSON__;
const canvas = document.getElementById('desk');
const ctx = canvas.getContext('2d');
const W = 1080, H = 1920;

function roundRect(c, x, y, w, h, r) {
  c.beginPath();
  c.moveTo(x + r, y);
  c.arcTo(x + w, y, x + w, y + h, r);
  c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r);
  c.arcTo(x, y, x + w, y, r);
  c.closePath();
}

function drawPanel(x, y, w, h, title, accent) {
  roundRect(ctx, x, y, w, h, 20);
  ctx.fillStyle = 'rgba(8, 17, 33, 0.90)';
  ctx.fill();
  ctx.strokeStyle = accent || 'rgba(0, 229, 255, 0.30)';
  ctx.lineWidth = 1.8;
  ctx.stroke();

  if (title) {
    ctx.fillStyle = '#00ff9d';
    ctx.font = '800 20px monospace';
    ctx.fillText(`● ${title}`, x + 18, y + 32);
  }
}

window.renderFrame = function(t) {
  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, '#040915');
  bg.addColorStop(0.5, '#071124');
  bg.addColorStop(1, '#03060f');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = 'rgba(0, 229, 255, 0.04)';
  ctx.lineWidth = 1;
  for (let x = 0; x <= W; x += 54) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
  for (let y = 0; y <= H; y += 54) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

  drawPanel(28, 28, W - 56, 210, '', 'rgba(0, 255, 157, 0.48)');

  ctx.fillStyle = '#00e5ff';
  ctx.font = '800 22px monospace';
  ctx.fillText('B.C.S AI QUANT TRADING DESK', 52, 74);

  ctx.fillStyle = '#00ff9d';
  ctx.font = '900 50px monospace';
  const livePnl = 186.4 + Math.sin(t * 1.8) * 1.9;
  ctx.fillText(`+${livePnl.toFixed(1)}%`, 52, 138);

  ctx.fillStyle = '#8cb4d6';
  ctx.font = '700 20px sans-serif';
  ctx.fillText(`WEEKLY PROFIT  ·  ${DESK.handle}`, 52, 178);
  ctx.fillStyle = '#62f5c3';
  ctx.font = '700 18px monospace';
  ctx.fillText('WIN RATE 81.4%  |  10 AGENTS LIVE', 52, 210);

  window.BCSBull3D.drawBull3DFace(ctx, W / 2, 132, 86, t, {
    theme: 'desk', speaking: true, steamBoost: 1.25, showHalo: true
  });

  ctx.textAlign = 'right';
  const secs = Math.floor(t);
  ctx.fillStyle = '#00ff9d';
  ctx.font = '800 24px monospace';
  ctx.fillText(`LIVE  22:14:${String(10 + secs).padStart(2, '0')} KST`, W - 52, 74);

  ctx.fillStyle = '#ffffff';
  ctx.font = '900 32px sans-serif';
  ctx.fillText('NEURAL ENGINE ON', W - 52, 128);

  ctx.fillStyle = '#9ec3e2';
  ctx.font = '700 20px monospace';
  ctx.fillText('LATENCY: 14ms  |  GPU 3D SIM', W - 52, 172);
  ctx.fillStyle = '#00e5ff';
  ctx.fillText(DESK.rumbleUrl, W - 52, 208);
  ctx.textAlign = 'left';

  drawPanel(28, 256, W - 56, 470, 'AI NEURAL MANIFOLD & 10 AGENT PACKET ROUTING', 'rgba(0, 229, 255, 0.36)');
  const mCx = W / 2, mCy = 500;

  const agents = DESK.agents;
  agents.forEach((ag, idx) => {
    const isLeft = idx < 5;
    const row = idx % 5;
    const bx = isLeft ? 50 : (W - 294);
    const by = 308 + row * 80;
    const bw = 244, bh = 64;
    const ax = isLeft ? (bx + bw) : bx;
    const ay = by + bh / 2;

    const activePulse = 0.5 + 0.5 * Math.sin(t * 3.2 + idx * 1.1);
    ctx.strokeStyle = `rgba(0, 245, 160, ${(0.18 + 0.42 * activePulse).toFixed(3)})`;
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.quadraticCurveTo((ax + mCx) / 2, ay, mCx, mCy);
    ctx.stroke();

    const pt = (t * 0.85 + idx * 0.13) % 1.0;
    const inv = 1 - pt;
    const px = inv * inv * ax + 2 * inv * pt * ((ax + mCx) / 2) + pt * pt * mCx;
    const py = inv * inv * ay + 2 * inv * pt * ay + pt * pt * mCy;
    ctx.save();
    ctx.fillStyle = idx % 2 === 0 ? '#00ff9d' : '#00e5ff';
    ctx.shadowColor = ctx.fillStyle;
    ctx.shadowBlur = 12;
    ctx.beginPath(); ctx.arc(px, py, 5.2, 0, Math.PI * 2); ctx.fill();
    ctx.restore();

    roundRect(ctx, bx, by, bw, bh, 12);
    ctx.fillStyle = 'rgba(12, 26, 48, 0.92)';
    ctx.fill();
    ctx.strokeStyle = activePulse > 0.65 ? 'rgba(0, 255, 157, 0.72)' : 'rgba(0, 229, 255, 0.30)';
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.fillStyle = '#8bb5d9';
    ctx.font = '700 16px monospace';
    ctx.fillText(ag.name, bx + 14, by + 24);
    ctx.fillStyle = '#ffffff';
    ctx.font = '900 22px monospace';
    ctx.fillText(ag.val, bx + 14, by + 51);
  });

  const pts3d = [];
  for (let i = 0; i < 160; i++) {
    const u = (i / 160) * Math.PI * 2;
    const v = u * 3 + t * 1.8;
    const R = 108, r = 42;
    const x0 = (R + r * Math.cos(v)) * Math.cos(u * 2 + t * 0.55);
    const y0 = (R + r * Math.cos(v)) * Math.sin(u * 2 + t * 0.55);
    const z0 = r * Math.sin(v) + Math.sin(u * 3 - t) * 28;

    const ca = Math.cos(t * 0.7), sa = Math.sin(t * 0.7);
    const rx = x0 * ca - z0 * sa;
    const rz = x0 * sa + z0 * ca;
    const ry = y0 * 0.85;
    const sc = 360 / (360 - rz);
    pts3d.push({ x: mCx + rx * sc, y: mCy + ry * sc, z: rz, idx: i });
  }
  pts3d.sort((a, b) => a.z - b.z);
  pts3d.forEach((pt) => {
    const depth = (pt.z + 90) / 180;
    const alpha = Math.max(0.18, Math.min(0.95, depth));
    ctx.fillStyle = pt.idx % 3 === 0
      ? `rgba(0, 255, 157, ${alpha.toFixed(3)})`
      : `rgba(0, 229, 255, ${alpha.toFixed(3)})`;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 2.2 + depth * 2.6, 0, Math.PI * 2);
    ctx.fill();
  });

  drawPanel(28, 744, W - 56, 326, 'LIVE FUTURES EXECUTION CHART  ·  HAEDAL/USDT 15M', 'rgba(0, 255, 157, 0.34)');
  const cX = 56, cY = 796, cW = W - 112, cH = 248;
  const candles = DESK.candles;
  const nVis = Math.max(16, Math.min(candles.length, Math.floor(18 + (t / DESK.duration) * (candles.length - 18))));
  const minP = Math.min(...candles.map(c => c.l)) * 0.992;
  const maxP = Math.max(...candles.map(c => c.h)) * 1.008;
  const stepX = cW / candles.length;
  for (let i = 0; i < nVis; i++) {
    const c = candles[i];
    const bx = cX + (i + 0.5) * stepX;
    const yH = cY + cH - ((c.h - minP) / (maxP - minP)) * cH;
    const yL = cY + cH - ((c.l - minP) / (maxP - minP)) * cH;
    const yO = cY + cH - ((c.o - minP) / (maxP - minP)) * cH;
    const yC = cY + cH - ((c.c - minP) / (maxP - minP)) * cH;
    const bull = c.c >= c.o;
    ctx.strokeStyle = bull ? '#00ff9d' : '#ff4d6d';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(bx, yH); ctx.lineTo(bx, yL); ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillRect(bx - stepX * 0.34, Math.min(yO, yC), stepX * 0.68, Math.max(3, Math.abs(yC - yO)));
  }

  drawPanel(28, 1088, 504, 314, '3D PROFIT TERRAIN', 'rgba(0, 229, 255, 0.32)');
  const rows = 9, cols = 13;
  for (let r = 0; r < rows; r++) {
    ctx.beginPath();
    for (let c = 0; c < cols; c++) {
      const wave = Math.sin(c * 0.65 + t * 2.2) * Math.cos(r * 0.55 - t * 1.3) * 32
                 + Math.sin((c + r) * 0.4 + t) * 16;
      const sx = 64 + c * 34 + r * 5;
      const sy = 1220 + r * 18 - wave;
      if (c === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }
    ctx.strokeStyle = r % 2 === 0 ? 'rgba(0, 255, 157, 0.65)' : 'rgba(0, 229, 255, 0.55)';
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }

  drawPanel(548, 1088, 504, 314, 'SECTOR HEATMAP', 'rgba(0, 229, 255, 0.32)');
  const hmRows = 4, hmCols = 5;
  const hmLabels = ['BTC', 'ETH', 'SOL', 'LINK', 'WIF', 'MOVE', 'HAED', 'SUI', 'AVAX', 'NEAR', 'ARB', 'OP', 'TIA', 'INJ', 'APT', 'TON', 'DOGE', 'PEPE', 'W', 'ENA'];
  for (let r = 0; r < hmRows; r++) {
    for (let c = 0; c < hmCols; c++) {
      const idx = r * hmCols + c;
      const val = Math.sin(idx * 1.7 + t * 0.9) * 14 + 4.5;
      const hx = 570 + c * 93, hy = 1140 + r * 61;
      roundRect(ctx, hx, hy, 85, 53, 8);
      ctx.fillStyle = val >= 0
        ? `rgba(0, 230, 140, ${(0.22 + Math.min(0.6, val / 24)).toFixed(2)})`
        : `rgba(255, 77, 109, ${(0.24 + Math.min(0.55, Math.abs(val) / 22)).toFixed(2)})`;
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = '800 15px monospace';
      ctx.fillText(hmLabels[idx], hx + 8, hy + 22);
      ctx.font = '700 15px monospace';
      ctx.fillText(`${val >= 0 ? '+' : ''}${val.toFixed(1)}%`, hx + 8, hy + 43);
    }
  }

  drawPanel(28, 1420, 412, 384, 'LIVE AI EXECUTION LOG', 'rgba(0, 255, 157, 0.34)');
  const logs = DESK.logs;
  const scrollIdx = Math.floor(t * 1.4);
  for (let i = 0; i < 8; i++) {
    const item = logs[(scrollIdx + i) % logs.length];
    const ly = 1476 + i * 39;
    ctx.fillStyle = i === 0 ? '#00ff9d' : '#8cb6d8';
    ctx.font = i === 0 ? '800 18px monospace' : '600 17px monospace';
    ctx.fillText(item, 46, ly);
  }

  drawPanel(456, 1420, 286, 384, 'SIGNAL RADAR', 'rgba(0, 229, 255, 0.36)');
  const rCx = 599, rCy = 1628, rRad = 112;
  for (let ring = 1; ring <= 3; ring++) {
    ctx.strokeStyle = 'rgba(0, 245, 160, 0.25)';
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.arc(rCx, rCy, (rRad * ring) / 3, 0, Math.PI * 2); ctx.stroke();
  }
  const sweep = t * 2.4;
  ctx.save();
  ctx.fillStyle = 'rgba(0, 255, 157, 0.22)';
  ctx.beginPath();
  ctx.moveTo(rCx, rCy);
  ctx.arc(rCx, rCy, rRad, sweep - 0.65, sweep);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = '#00ff9d';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ctx.moveTo(rCx, rCy);
  ctx.lineTo(rCx + Math.cos(sweep) * rRad, rCy + Math.sin(sweep) * rRad);
  ctx.stroke();
  [[0.4, 0.65], [2.1, 0.45], [3.9, 0.78], [5.2, 0.55]].forEach(([ang, dist], idx) => {
    const bx = rCx + Math.cos(ang) * rRad * dist;
    const by = rCy + Math.sin(ang) * rRad * dist;
    ctx.fillStyle = idx % 2 === 0 ? '#00ff9d' : '#ffd166';
    ctx.beginPath(); ctx.arc(bx, by, 6, 0, Math.PI * 2); ctx.fill();
  });
  ctx.restore();

  drawPanel(758, 1420, 294, 384, 'TOP 3 LEADERS', 'rgba(0, 255, 157, 0.36)');
  const top3 = [
    { name: 'HAEDAL', pct: '+34.2%', phase: 0.2 },
    { name: 'MOVE', pct: '+27.8%', phase: 1.4 },
    { name: 'WIF', pct: '+21.5%', phase: 2.7 }
  ];
  top3.forEach((coin, idx) => {
    const ty = 1474 + idx * 106;
    roundRect(ctx, 776, ty, 258, 92, 14);
    ctx.fillStyle = 'rgba(13, 28, 50, 0.88)';
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.font = '900 22px sans-serif';
    ctx.fillText(coin.name, 792, ty + 32);
    ctx.fillStyle = '#00ff9d';
    ctx.font = '900 22px monospace';
    ctx.textAlign = 'right';
    ctx.fillText(coin.pct, 1020, ty + 32);
    ctx.textAlign = 'left';

    ctx.strokeStyle = '#00ff9d';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    for (let k = 0; k <= 16; k++) {
      const sx = 792 + k * 14.2;
      const sy = ty + 76 - k * 1.9 - Math.sin(k * 0.7 + t * 2.5 + coin.phase) * 7;
      if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }
    ctx.stroke();
  });

  roundRect(ctx, 28, 1824, W - 56, 68, 18);
  ctx.fillStyle = 'rgba(7, 19, 36, 0.96)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(0, 255, 157, 0.45)';
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.save();
  ctx.beginPath();
  ctx.rect(40, 1824, W - 80, 68);
  ctx.clip();
  const tickerText = `  ★ B.C.S (${DESK.handle}) AI QUANT DESK  |  HAEDAL +34.2%  |  MOVE +27.8%  |  WIF +21.5%  |  LINK +16.9%  |  WATCH LIVE ON RUMBLE: ${DESK.rumbleUrl}  |  DATA ONLY · NFA  `;
  const offset = (t * 170) % 1650;
  ctx.fillStyle = '#00ff9d';
  ctx.font = '800 26px monospace';
  ctx.fillText(tickerText + tickerText, 44 - offset, 1868);
  ctx.restore();
};

window.renderFrame(0);
</script>
</body>
</html>
"""


# =============================================================================
# 6. 음성(edge-tts) 및 프로시저럴 SFX 생성 / 오디오 믹싱
# =============================================================================
async def synthesize_tts_segment(text: str, out_mp3: Path, lang: str = "ko") -> float:
    """edge-tts로 구간 음성 생성 후 실제 길이(초) 반환. 실패 시 텍스트 길이 기반 추정치 반환."""
    voice = "en-US-AndrewNeural" if lang == "en" else "ko-KR-InJoonNeural"
    rate = "+6%" if lang == "ko" else "+4%"
    try:
        import edge_tts  # type: ignore
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        await asyncio.wait_for(communicate.save(str(out_mp3)), timeout=25.0)
        dur = probe_media_duration(out_mp3)
        if dur > 0.2:
            return dur
    except Exception as e:
        print(f"[WARN] edge-tts 실패(무음 폴백): {e}")

    est = max(2.4, min(9.5, len(text) * (0.11 if lang == "ko" else 0.065)))
    return est


def probe_media_duration(media_path: Path) -> float:
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
        return float(res.stdout.strip())
    except Exception:
        return 0.0


def generate_sfx_wav(out_wav: Path, duration: float, is_demo5: bool = False) -> None:
    """Sci-Fi AI 부팅 사운드(1~3s), 블러 전환 우쉬(3s), 은은한 테크 펄스 생성."""
    sr = 44100
    n_samples = max(1, int(duration * sr))
    t = np.linspace(0, duration, n_samples, endpoint=False)
    sig = np.zeros(n_samples, dtype=np.float64)

    pulse_env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t)
    sig += 0.032 * np.sin(2 * np.pi * 62.0 * t) * (0.65 + 0.35 * pulse_env)
    sig += 0.015 * np.sin(2 * np.pi * 124.0 * t + 0.4) * pulse_env

    if not is_demo5:
        mask_eng = (t >= 1.0) & (t <= 3.0)
        te = t[mask_eng] - 1.0
        sweep_freq = 220.0 + 480.0 * (te / 2.0) ** 1.4
        sig[mask_eng] += 0.08 * np.sin(2 * np.pi * sweep_freq * te) * np.sin(np.pi * te / 2.0)

        for rank in range(10):
            ts = 1.0 + rank * 0.14
            m = (t >= ts) & (t < ts + 0.09)
            tm = t[m] - ts
            f0 = 780.0 + (rank % 5) * 140.0
            sig[m] += 0.09 * np.sin(2 * np.pi * f0 * tm) * np.exp(-tm * 34.0)

        mask_w = (t >= 3.0) & (t <= 3.75)
        tw = t[mask_w] - 3.0
        rng = np.random.default_rng(77)
        noise = rng.normal(0, 1, size=tw.shape[0])
        whoosh_env = np.sin(np.pi * tw / 0.75) ** 1.6
        sig[mask_w] += 0.09 * noise * whoosh_env
    else:
        ping_t = 0.6
        while ping_t < duration - 0.5:
            m = (t >= ping_t) & (t < ping_t + 0.25)
            tm = t[m] - ping_t
            sig[m] += 0.075 * np.sin(2 * np.pi * 1120.0 * tm) * np.exp(-tm * 16.0)
            ping_t += 2.2

    sig = np.clip(sig, -0.95, 0.95)
    pcm = (sig * 32767.0).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def mix_audio_tracks(
    sfx_wav: Path,
    tts_tracks: List[Tuple[Path, float]],
    total_duration: float,
    out_m4a: Path,
) -> None:
    """SFX + 각 타임스탬프별 TTS 오디오를 FFmpeg로 단일 AAC 트랙으로 합성 (타임아웃 방어)"""
    cmd = ["ffmpeg", "-y", "-i", str(sfx_wav)]
    valid_tracks: List[Tuple[Path, float]] = [
        (p, st)
        for p, st in tts_tracks
        if p.exists() and p.stat().st_size > 200 and 0.0 <= st < max(total_duration - 0.1, 0.1)
    ]

    for p, _ in valid_tracks:
        cmd.extend(["-i", str(p)])

    if not valid_tracks:
        cmd.extend([
            "-t", f"{total_duration:.2f}",
            "-c:a", "aac", "-b:a", "160k",
            str(out_m4a),
        ])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        return

    filter_parts = ["[0:a]volume=0.85[sfx]"]
    mix_labels = ["[sfx]"]
    for idx, (_, start_sec) in enumerate(valid_tracks, start=1):
        delay_ms = int(round(start_sec * 1000))
        lbl = f"[t{idx}]"
        filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms},volume=1.35{lbl}")
        mix_labels.append(lbl)

    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.95[aout]"
    )
    cmd.extend([
        "-filter_complex", ";".join(filter_parts),
        "-map", "[aout]",
        "-t", f"{total_duration:.2f}",
        "-c:a", "aac", "-b:a", "192k",
        str(out_m4a),
    ])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)


# =============================================================================
# 7. Playwright 15fps 프레임 캡처 → FFmpeg 30fps Full HD MP4 인코딩
# =============================================================================
async def render_html_to_mp4(
    html_content: str,
    total_duration: float,
    audio_m4a: Path,
    out_mp4: Path,
) -> None:
    from playwright.async_api import async_playwright  # type: ignore

    total_frames = int(math.ceil(total_duration * RENDER_FPS))
    with tempfile.TemporaryDirectory(prefix="bcs_frames_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        html_file = tmp_path / "scene.html"
        html_file.write_text(html_content, encoding="utf-8")

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                ],
            )
            try:
                page = await browser.new_page(viewport={"width": VIDEO_W, "height": VIDEO_H})
                await page.goto(html_file.as_uri(), wait_until="load", timeout=25000)

                for frame_idx in range(total_frames):
                    t_sec = frame_idx / float(RENDER_FPS)
                    await page.evaluate(f"window.renderFrame({t_sec:.4f})")
                    frame_png = tmp_path / f"frame_{frame_idx:05d}.png"
                    await page.screenshot(path=str(frame_png), type="png")
            finally:
                await browser.close()

        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-framerate", str(RENDER_FPS),
            "-i", str(tmp_path / "frame_%05d.png"),
            "-i", str(audio_m4a),
            "-r", str(EXPORT_FPS),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-movflags", "+faststart",
            "-shortest",
            str(out_mp4),
        ]
        subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=240)


# =============================================================================
# 8. 시안 4 (4-1 포착 / 4-2 익절) & 시안 5 빌드 파이프라인
# =============================================================================
async def build_demo4_video(mode: str, lang: str = "ko") -> Path:
    payload = build_demo4_payload(mode=mode, lang=lang)
    tag_name = "4-1_capture" if mode == "capture" else "4-2_profit"
    out_mp4 = OUTPUT_DIR / f"BCS_demo_{tag_name}_{lang}.mp4"

    with tempfile.TemporaryDirectory(prefix=f"bcs_d4_{mode}_") as work_dir:
        wdir = Path(work_dir)
        tts_tracks: List[Tuple[Path, float]] = []

        cursor = 3.4
        for idx, seg in enumerate(payload["segments"]):
            mp3_path = wdir / f"tts_{idx}.mp3"
            dur = await synthesize_tts_segment(seg["tts"], mp3_path, lang=lang)
            seg["start"] = round(cursor, 2)
            seg["end"] = round(cursor + dur + 0.35, 2)
            tts_tracks.append((mp3_path, cursor))
            cursor = seg["end"] + 0.25

        total_duration = min(MAX_DURATION_SEC, max(18.0, cursor + 1.2))
        payload["totalDuration"] = round(total_duration, 2)

        sfx_wav = wdir / "sfx.wav"
        audio_m4a = wdir / "mixed.m4a"
        generate_sfx_wav(sfx_wav, total_duration, is_demo5=False)
        mix_audio_tracks(sfx_wav, tts_tracks, total_duration, audio_m4a)

        html = (
            DEMO4_HTML_TEMPLATE
            .replace("__BULL_3D_JS__", BULL_3D_JS)
            .replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
        )
        print(f"[INFO] Rendering Demo {tag_name} ({total_duration:.1f}s) -> {out_mp4}")
        await render_html_to_mp4(html, total_duration, audio_m4a, out_mp4)

    return out_mp4


async def build_demo5_video(lang: str = "ko") -> Path:
    out_mp4 = OUTPUT_DIR / f"BCS_demo_5_ai_quant_desk_{lang}.mp4"
    duration = 16.0

    desk_payload = {
        "brandShort": BRAND_SHORT,
        "handle": BRAND_HANDLE,
        "rumbleUrl": RUMBLE_TIP_URL,
        "duration": duration,
        "candles": generate_ohlcv_series(0.148, mode="profit", n_candles=46, seed=505),
        "agents": [
            {"name": "VOL_SCANNER", "val": "4.8x SURGE"},
            {"name": "FUNDING_AI", "val": "-0.024%"},
            {"name": "OI_TRACKER", "val": "+18.6%"},
            {"name": "FIB_ENGINE", "val": "0.618 LOCK"},
            {"name": "EMA_TREND", "val": "BULL 99%"},
            {"name": "WHALE_FLOW", "val": "+$4.2M"},
            {"name": "LIQ_HEATMAP", "val": "SHORT SQZ"},
            {"name": "ATR_RISK", "val": "R:R 1:3.4"},
            {"name": "BTC_MACRO", "val": "RISK ON"},
            {"name": "TP_ROUTER", "val": "TP3 ARMED"},
        ],
        "logs": [
            "[B.C.S AI] HAEDAL/USDT LONG SCORE 94.2",
            "[ROUTER]   4.8x VOLUME SPIKE CONFIRMED",
            "[FUNDING]  SHORT SQUEEZE BIAS -0.024%",
            "[EXEC]     MOVE/USDT TP3 HIT +27.8%",
            "[RISK]     STOP LOSS PROTECTED -1.4% DD",
            "[SCANNER]  WIF/USDT BREAKOUT +21.5%",
            "[NEURAL]   10/10 AGENTS CONSENSUS OK",
            "[RUMBLE]   CHART VIDEO QUEUED (1080p)",
            "[B.C.S AI] LINK/USDT WATCHLIST SCORE 89",
            "[EXEC]     WEEKLY PROFIT +186.4% LIVE",
        ],
    }

    with tempfile.TemporaryDirectory(prefix="bcs_d5_") as work_dir:
        wdir = Path(work_dir)
        sfx_wav = wdir / "sfx.wav"
        audio_m4a = wdir / "mixed.m4a"
        tts_tracks: List[Tuple[Path, float]] = []

        narration = (
            "Welcome to B C S AI Quant Trading Desk. Ten neural agents scan futures markets in real time. Visit our channel to watch real-time chart videos!"
            if lang == "en"
            else "비씨에스 에이아이 퀀트 트레이딩 데스크입니다. 열 개의 신경망 에이전트가 선물 시장 수급과 차트를 실시간으로 연산하고 있습니다."
        )
        mp3_path = wdir / "d5_tts.mp3"
        await synthesize_tts_segment(narration, mp3_path, lang=lang)
        tts_tracks.append((mp3_path, 0.8))

        generate_sfx_wav(sfx_wav, duration, is_demo5=True)
        mix_audio_tracks(sfx_wav, tts_tracks, duration, audio_m4a)

        html = (
            DEMO5_HTML_TEMPLATE
            .replace("__BULL_3D_JS__", BULL_3D_JS)
            .replace("__PAYLOAD_JSON__", json.dumps(desk_payload, ensure_ascii=False))
        )
        print(f"[INFO] Rendering Demo 5 AI Quant Desk ({duration:.1f}s) -> {out_mp4}")
        await render_html_to_mp4(html, duration, audio_m4a, out_mp4)

    return out_mp4


# =============================================================================
# 9. 텔레그램 전송 (HTTP 429 retry_after 대기 + 3회 재시도)
# =============================================================================
def send_video_to_telegram(video_path: Path, caption: str) -> None:
    token = (
        os.getenv("TELEGRAM_BOT_TOKEN")
        or os.getenv("TELEGRAM_TOKEN")
        or os.getenv("TG_BOT_TOKEN")
        or os.getenv("TG_TOKEN")
        or os.getenv("BOT_TOKEN")
        or ""
    ).strip()
    chat_id = (
        os.getenv("TELEGRAM_CHAT_ID")
        or os.getenv("CHAT_ID")
        or os.getenv("TG_CHAT_ID")
        or os.getenv("TELEGRAM_CHANNEL_ID")
        or ""
    ).strip()

    if not token or not chat_id:
        raise RuntimeError(
            f"Telegram 시크릿 누락! "
            f"token={'OK' if token else 'MISSING'}, chat_id={'OK' if chat_id else 'MISSING'}"
        )

    size_mb = video_path.stat().st_size / (1024 * 1024)
    print(f"[INFO] Telegram 업로드 시작: {video_path.name} ({size_mb:.2f} MB)")

    boundary = "----BCSDemoBoundary987654321"
    url = f"https://api.telegram.org/bot{token}/sendVideo"

    fields = {
        "chat_id": chat_id,
        "caption": caption,
        "supports_streaming": "true",
        "width": str(VIDEO_W),
        "height": str(VIDEO_H),
    }

    body = bytearray()
    for k, v in fields.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        body.extend(f"{v}\r\n".encode("utf-8"))

    body.extend(f"--{boundary}\r\n".encode("utf-8"))
    body.extend(
        f'Content-Disposition: form-data; name="video"; filename="{video_path.name}"\r\n'
        f"Content-Type: video/mp4\r\n\r\n".encode("utf-8")
    )
    body.extend(video_path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    payload_bytes = bytes(body)

    last_err = None
    for attempt in range(1, 4):
        req = urllib.request.Request(
            url,
            data=payload_bytes,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                print(f"[OK] Telegram 전송 완료 ({resp.status}): {video_path.name}")
                return
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            last_err = e
            if e.code == 429:
                wait_s = 4
                try:
                    j = json.loads(detail)
                    wait_s = max(1, int((j.get("parameters") or {}).get("retry_after", 4)))
                except Exception:
                    pass
                print(f"[WARN] Telegram 429 제한 ({attempt}/3) — {wait_s}초 대기 후 재시도")
                time.sleep(wait_s + 0.5)
                continue
            print(f"[ERR] Telegram HTTP {e.code} ({attempt}/3) ({video_path.name}): {detail[:180]}")
        except Exception as e:
            last_err = e
            print(f"[ERR] Telegram 전송 예외 ({attempt}/3) ({video_path.name}): {e}")
        time.sleep(1.5 * attempt)

    raise RuntimeError(f"Telegram 전송 3회 실패 ({video_path.name}): {last_err}")


# =============================================================================
# 10. 실행 엔트리포인트
# =============================================================================
def parse_requested_demos() -> List[str]:
    raw = (sys.argv[1] if len(sys.argv) > 1 else os.getenv("WHICH_DEMOS", "4,5")).strip().lower()
    if not raw or raw in ("all", "both", "4,5", "4 5", "45"):
        return ["4-1", "4-2", "5"]

    selected: List[str] = []
    tokens = [t.strip() for t in raw.replace(" ", ",").split(",") if t.strip()]
    for tk in tokens:
        if tk == "4":
            selected.extend(["4-1", "4-2"])
        elif tk in ("4-1", "4_1", "capture", "포착"):
            selected.append("4-1")
        elif tk in ("4-2", "4_2", "profit", "익절"):
            selected.append("4-2")
        elif tk in ("5", "desk"):
            selected.append("5")

    dedup: List[str] = []
    for item in selected:
        if item not in dedup:
            dedup.append(item)
    return dedup or ["4-1", "4-2", "5"]


async def main() -> None:
    targets = parse_requested_demos()
    lang = os.getenv("DEMO_LANG", "ko").strip().lower()
    if lang not in ("ko", "en"):
        lang = "ko"

    print(f"[START] B.C.S Demo Preview — Targets={targets}, Lang={lang}, 3D_Module={'Linked' if _va3d else 'Built-in Sync'}")

    for target in targets:
        if target == "4-1":
            mp4 = await build_demo4_video(mode="capture", lang=lang)
            send_video_to_telegram(
                mp4,
                f"🐂 [시안 4-1 포착] {BRAND_SHORT} ({BRAND_HANDLE})\n"
                f"• 3D 얼굴 단독 황소 + 콧김 · AI 엔진 2초 → 블러 전환\n"
                f"• 오프닝 직후 예고 자막 & 포착 근거 맨 마지막 배치 · GOLD 삭제",
            )
        elif target == "4-2":
            mp4 = await build_demo4_video(mode="profit", lang=lang)
            send_video_to_telegram(
                mp4,
                f"🚀 [시안 4-2 익절] {BRAND_SHORT} ({BRAND_HANDLE})\n"
                f"• 3D 얼굴 단독 황소 + 콧김 · 상단 PROFIT 단일 표기\n"
                f"• AI 엔진 2초 → 블러 전환 · 진입 근거 엔딩 배치",
            )
        elif target == "5":
            mp4 = await build_demo5_video(lang=lang)
            send_video_to_telegram(
                mp4,
                f"🧠 [시안 5 AI 퀀트 데스크] {BRAND_SHORT} ({BRAND_HANDLE})\n"
                f"• 상단 중앙 3D 얼굴 황소 AI 코어 + 콧김\n"
                f"• 3D 파티클 + 10에이전트 패킷 + 실시간 차트·레이더·체결로그",
            )

    print("[DONE] 요청된 모든 B.C.S 테스트 영상 생성 완료!")


if __name__ == "__main__":
    asyncio.run(main())
# === END OF FILE ===