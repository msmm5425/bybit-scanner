/* Bullish Coin Scanner (B.C.S) - 3D Snow-White Cyber Bull Engine
 * Standalone browser renderer derived from video_assets_3d.py.
 * Global English only - zero external dependencies.
 */
(function () {
  const EXPR_ALIAS = {
    scan: 'scan',
    wink: 'wink',
    heart: 'heart',
    dollar: 'dollar',
    happy: 'happy',
    star: 'star',
    spotted: 'spotted',
    shock: 'spotted',
    bullish: 'bullish',
    intro: 'wink',
    hook: 'scan',
    entry: 'spotted',
    lock: 'star',
    arrow: 'happy',
    tp1: 'happy',
    tp2: 'bullish',
    tp3: 'dollar',
    profit: 'dollar',
    support: 'heart',
    follow: 'heart',
    channel: 'wink',
    reason: 'star'
  };

  const EXPR_PALETTE = {
    scan:    { main: '#00e5ff', bright: '#ecfeff', dark: '#0284c7', blush: 'rgba(255,118,178,0.44)', glow: 'rgba(0,229,255,0.44)',   rim: 'rgba(103,232,249,0.85)', steam: 'rgba(205,248,255,' },
    wink:    { main: '#38bdf8', bright: '#f0f9ff', dark: '#2563eb', blush: 'rgba(255,108,168,0.60)', glow: 'rgba(56,189,248,0.48)',  rim: 'rgba(125,211,252,0.88)', steam: 'rgba(215,244,255,' },
    heart:   { main: '#ff5c93', bright: '#fff1f5', dark: '#db2777', blush: 'rgba(255,82,148,0.70)',  glow: 'rgba(255,92,147,0.50)',  rim: 'rgba(255,158,195,0.88)', steam: 'rgba(255,215,232,' },
    dollar:  { main: '#00f59b', bright: '#fef9c3', dark: '#059669', blush: 'rgba(255,178,92,0.50)',  glow: 'rgba(0,245,155,0.48)',   rim: 'rgba(110,255,198,0.88)', steam: 'rgba(200,255,230,' },
    happy:   { main: '#22d3ee', bright: '#f0fdfa', dark: '#0891b2', blush: 'rgba(255,112,172,0.64)', glow: 'rgba(34,211,238,0.48)',  rim: 'rgba(103,232,249,0.88)', steam: 'rgba(215,252,255,' },
    star:    { main: '#ffd166', bright: '#fffbeb', dark: '#d97706', blush: 'rgba(255,126,172,0.56)', glow: 'rgba(255,209,102,0.52)', rim: 'rgba(254,240,138,0.90)', steam: 'rgba(255,246,210,' },
    spotted: { main: '#67e8f9', bright: '#ffffff', dark: '#0284c7', blush: 'rgba(255,126,178,0.52)', glow: 'rgba(103,232,249,0.50)', rim: 'rgba(165,243,252,0.90)', steam: 'rgba(215,248,255,' },
    bullish: { main: '#00ff9d', bright: '#ecfdf5', dark: '#059669', blush: 'rgba(255,112,128,0.54)', glow: 'rgba(0,255,157,0.52)',   rim: 'rgba(110,255,198,0.90)', steam: 'rgba(232,255,246,' }
  };

  // Snow-white ceramic armor palette
  const SKIN_SNOW = {
    headStops: ['#ffffff', '#f2f7fe', '#c5d8ee', '#7d97b8'],
    earStops:  ['#ffffff', '#d8e6f6', '#8ca5c4'],
    collarDark: '#334155',
    collarLight: '#f1f5f9',
    seamColor: 'rgba(100, 130, 170, 0.26)',
    gloss: 'rgba(255, 255, 255, 0.72)',
    bezelOuter: '#cbd5e1',
    mouthInk: '#334155',
    mouthCavity: '#1e293b',
    nostrilFill: '#1e293b'
  };

  function roundRectPath(ctx, x, y, w, h, r) {
    const rr = Math.max(0, Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2));
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function makeProjector(cx, cy, scale, yaw, pitch, roll) {
    const cY = Math.cos(yaw), sY = Math.sin(yaw);
    const cP = Math.cos(pitch), sP = Math.sin(pitch);
    const cR = Math.cos(roll), sR = Math.sin(roll);
    const focal = 370.0;
    return function (x, y, z) {
      const x1 = x * cY + z * sY;
      const z1 = -x * sY + z * cY;
      const y2 = y * cP - z1 * sP;
      const z2 = y * sP + z1 * cP;
      const x3 = x1 * cR - y2 * sR;
      const y3 = x1 * sR + y2 * cR;
      const p = focal / Math.max(140, focal - z2);
      return { x: cx + x3 * scale * p, y: cy + y3 * scale * p, z: z2, s: scale * p };
    };
  }

  function drawPremiumHorn(ctx, side, P, pal, skin, bounce) {
    const basePt = P(31 * side, -49, -2);
    ctx.save();
    ctx.translate(basePt.x, basePt.y);
    ctx.rotate(side * -0.46);
    ctx.fillStyle = 'rgba(2, 6, 16, 0.50)';
    ctx.beginPath();
    ctx.ellipse(0, 2.2 * basePt.s, 15.2 * basePt.s, 7.8 * basePt.s, 0, 0, Math.PI * 2);
    ctx.fill();

    const colG = ctx.createLinearGradient(-14 * basePt.s, 0, 14 * basePt.s, 0);
    colG.addColorStop(0.0, skin.collarDark);
    colG.addColorStop(0.5, skin.collarLight);
    colG.addColorStop(1.0, skin.collarDark);
    ctx.fillStyle = colG;
    ctx.strokeStyle = pal.main;
    ctx.lineWidth = 1.4 * basePt.s;
    ctx.beginPath();
    ctx.ellipse(0, 0, 14.2 * basePt.s, 6.8 * basePt.s, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    const spine = [
      [32 * side, -50, -1, 11.8],
      [47 * side, -57 + bounce * 1.1, 4, 10.6],
      [58 * side, -69 + bounce * 1.8, 10, 8.8],
      [59 * side, -82 + bounce * 2.2, 16, 6.8],
      [50 * side, -90 + bounce * 2.2, 21, 4.6]
    ];
    const outer = [], inner = [], ridge = [];
    for (let i = 0; i < spine.length; i++) {
      const [x, y, z, r] = spine[i];
      const next = spine[Math.min(spine.length - 1, i + 1)];
      const prev = spine[Math.max(0, i - 1)];
      let tx = next[0] - prev[0], ty = next[1] - prev[1];
      const len = Math.hypot(tx, ty) || 1;
      tx /= len; ty /= len;
      const nx = -ty * side, ny = tx * side;
      outer.push(P(x + nx * r * 0.92, y + ny * r * 0.92, z - r * 0.18));
      inner.push(P(x - nx * r * 0.78, y - ny * r * 0.78, z + r * 0.25));
      ridge.push(P(x + nx * r * 0.18, y + ny * r * 0.18, z + r * 0.48));
    }

    ctx.save();
    ctx.shadowColor = pal.main;
    ctx.shadowBlur = 16;
    ctx.beginPath();
    ctx.moveTo(outer[0].x, outer[0].y);
    for (let i = 1; i < outer.length; i++) ctx.lineTo(outer[i].x, outer[i].y);
    for (let i = inner.length - 1; i >= 0; i--) ctx.lineTo(inner[i].x, inner[i].y);
    ctx.closePath();

    const gBase = outer[0], gTip = outer[outer.length - 1];
    const hg = ctx.createLinearGradient(gBase.x, gBase.y, gTip.x, gTip.y);
    hg.addColorStop(0.0, '#13243f');
    hg.addColorStop(0.28, pal.dark);
    hg.addColorStop(0.72, pal.main);
    hg.addColorStop(1.0, pal.bright);
    ctx.fillStyle = hg;
    ctx.fill();
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = pal.bright;
    ctx.stroke();

    const tipScale = ridge[ridge.length - 1].s || 1;
    ctx.shadowBlur = 8;
    ctx.beginPath();
    ctx.moveTo(ridge[0].x, ridge[0].y);
    for (let i = 1; i < ridge.length; i++) ctx.lineTo(ridge[i].x, ridge[i].y);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.90)';
    ctx.lineWidth = Math.max(2.0, tipScale * 2.2);
    ctx.lineCap = 'round';
    ctx.stroke();
    ctx.restore();
  }

  function drawPremiumEar(ctx, side, P, pal, skin, earBounce) {
    const root = P(49 * side, -28 + earBounce * 2.4, -10);
    const s = root.s;
    ctx.save();
    ctx.translate(root.x, root.y);
    ctx.rotate(side * (0.10 + earBounce * 0.13));

    ctx.beginPath();
    ctx.moveTo(0, -5.5 * s);
    ctx.bezierCurveTo(side * 14 * s, -15.5 * s, side * 32 * s, -13.5 * s, side * 42 * s, -2.5 * s);
    ctx.bezierCurveTo(side * 35 * s, 11.5 * s, side * 16 * s, 14.5 * s, 0, 7.5 * s);
    ctx.closePath();

    const eg = ctx.createLinearGradient(0, -14 * s, side * 40 * s, 12 * s);
    eg.addColorStop(0.0, skin.earStops[0]);
    eg.addColorStop(0.55, skin.earStops[1]);
    eg.addColorStop(1.0, skin.earStops[2]);
    ctx.fillStyle = eg;
    ctx.strokeStyle = pal.rim;
    ctx.lineWidth = 2.0 * s;
    ctx.lineJoin = 'round';
    ctx.fill();
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(side * 5 * s, -1.0 * s);
    ctx.bezierCurveTo(side * 15 * s, -8.5 * s, side * 27 * s, -7.2 * s, side * 34 * s, -1.2 * s);
    ctx.bezierCurveTo(side * 27 * s, 6.2 * s, side * 14 * s, 7.4 * s, side * 5 * s, 3.6 * s);
    ctx.closePath();
    ctx.fillStyle = pal.blush;
    ctx.fill();

    ctx.strokeStyle = 'rgba(15, 23, 42, 0.28)';
    ctx.lineWidth = 1.4 * s;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(side * 8 * s, 1.2 * s);
    ctx.quadraticCurveTo(side * 19 * s, -2.2 * s, side * 29 * s, -0.5 * s);
    ctx.stroke();
    ctx.restore();
  }

  function drawHeart(ctx, hx, hy, size, fill, glow) {
    ctx.save();
    ctx.translate(hx, hy);
    ctx.shadowColor = glow || fill;
    ctx.shadowBlur = 16;
    ctx.fillStyle = fill;
    ctx.beginPath();
    const topCurveHeight = size * 0.30;
    ctx.moveTo(0, topCurveHeight);
    ctx.bezierCurveTo(0, 0, -size / 2, 0, -size / 2, topCurveHeight);
    ctx.bezierCurveTo(-size / 2, (size + topCurveHeight) / 2, 0, (size + topCurveHeight) / 1.25, 0, size);
    ctx.bezierCurveTo(0, (size + topCurveHeight) / 1.25, size / 2, (size + topCurveHeight) / 2, size / 2, topCurveHeight);
    ctx.bezierCurveTo(size / 2, 0, 0, 0, 0, topCurveHeight);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawStar(ctx, sx, sy, outerR, innerR, rot, fill, glow) {
    ctx.save();
    ctx.translate(sx, sy);
    ctx.rotate(rot || 0);
    ctx.shadowColor = glow || fill;
    ctx.shadowBlur = 16;
    ctx.fillStyle = fill;
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const rad = i % 2 === 0 ? outerR : innerR;
      const a = (i * Math.PI) / 5 - Math.PI / 2;
      const px = Math.cos(a) * rad;
      const py = Math.sin(a) * rad;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawNostrilSteam(ctx, nl, nr, t, pal, boost, yaw) {
    const cycleLen = boost ? 1.45 : 2.25;
    const phase = (t % cycleLen) / cycleLen;
    if (phase > 0.65) return;
    const u = phase / 0.65;
    const alpha = Math.sin(u * Math.PI) * (boost ? 0.36 : 0.20);
    if (alpha <= 0.01) return;

    ctx.save();
    [nl, nr].forEach((pt, idx) => {
      const side = idx === 0 ? -1 : 1;
      const px = pt.x + side * (7 + u * 26) * pt.s + yaw * 8 * u;
      const py = pt.y + (6 + u * 22) * pt.s;
      const rad = (5 + u * 16) * pt.s;
      const g = ctx.createRadialGradient(px, py, rad * 0.1, px, py, rad);
      g.addColorStop(0, pal.steam + alpha.toFixed(3) + ')');
      g.addColorStop(1, pal.steam + '0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(px, py, rad, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
  }

  window.renderCyberBull3D = function (canvasOrId, t, mode, opts) {
    const cv = (typeof canvasOrId === 'string') ? document.getElementById(canvasOrId) : canvasOrId;
    if (!cv) return;
    const ctx = cv.getContext('2d');
    if (!ctx) return;

    const W = cv.width, H = cv.height;
    const o = opts || {};
    const exprId = EXPR_ALIAS[mode] || 'scan';
    const pal = EXPR_PALETTE[exprId] || EXPR_PALETTE.scan;
    const skin = SKIN_SNOW;
    const showRing = (o.showRing !== undefined) ? !!o.showRing : true;

    ctx.clearRect(0, 0, W, H);

    const speedMult = (exprId === 'dollar' || exprId === 'star' || exprId === 'bullish') ? 1.18 : 1.0;
    const phaseOff = o.phase || 0;
    const yaw   = Math.sin(t * 1.25 * speedMult + phaseOff) * 0.24 + Math.sin(t * 2.5 + phaseOff) * 0.04;
    const pitch = Math.sin(t * 1.65 * speedMult + 0.6 + phaseOff) * 0.12;
    const roll  = Math.sin(t * 1.05 + 0.4 + phaseOff) * 0.055;
    const bobY  = Math.sin(t * 3.1 + phaseOff) * (H * 0.016);
    const earBounce = Math.sin(t * 4.2 + phaseOff);

    const cx = W * 0.50;
    const cy = H * 0.53 + bobY;
    const sc = (Math.min(W, H) / 220.0) * 1.08;
    const P = makeProjector(cx, cy, sc, yaw, pitch, roll);

    // 1) Multi-layer backlight aura
    const aura = ctx.createRadialGradient(cx, cy, W * 0.04, cx, cy, W * 0.47);
    aura.addColorStop(0.0, pal.glow);
    aura.addColorStop(0.55, 'rgba(56, 189, 248, 0.14)');
    aura.addColorStop(1.0, 'rgba(0, 0, 0, 0)');
    ctx.save();
    ctx.globalAlpha = 0.58;
    ctx.fillStyle = aura;
    ctx.beginPath();
    ctx.arc(cx, cy, W * 0.47, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Floating ground shadow
    ctx.save();
    ctx.fillStyle = 'rgba(0, 229, 255, 0.16)';
    ctx.beginPath();
    ctx.ellipse(cx, H * 0.91, 44 * sc, 6.2 * sc, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // 2) Ears and glowing curved 3D horns
    const sideOrder = yaw >= 0 ? [-1, 1] : [1, -1];
    sideOrder.forEach(s => drawPremiumEar(ctx, s, P, pal, skin, earBounce));
    sideOrder.forEach(s => drawPremiumHorn(ctx, s, P, pal, skin, earBounce));

    // 3) Sculpted 3D snow-white cyber bull head
    const headC = P(0, 4, 0);
    const hrX = 56 * headC.s;
    const hrY = 72 * headC.s;

    ctx.save();
    ctx.translate(headC.x, headC.y);
    ctx.rotate(roll);

    const defineHeadPath = () => {
      ctx.beginPath();
      ctx.moveTo(0, -hrY * 0.96);
      ctx.bezierCurveTo(hrX * 0.84, -hrY * 0.96, hrX * 1.04, -hrY * 0.48, hrX * 0.98, hrY * 0.04);
      ctx.bezierCurveTo(hrX * 0.94, hrY * 0.54, hrX * 0.78, hrY * 0.96, 0, hrY * 1.00);
      ctx.bezierCurveTo(-hrX * 0.78, hrY * 0.96, -hrX * 0.94, hrY * 0.54, -hrX * 0.98, hrY * 0.04);
      ctx.bezierCurveTo(-hrX * 1.04, -hrY * 0.48, -hrX * 0.84, -hrY * 0.96, 0, -hrY * 0.96);
      ctx.closePath();
    };

    defineHeadPath();
    const lX = -yaw * hrX * 0.85 - hrX * 0.24;
    const lY = -hrY * 0.54 - pitch * hrY * 0.42;
    const headGrad = ctx.createRadialGradient(lX, lY, hrX * 0.10, 0, hrY * 0.08, hrY * 1.32);
    headGrad.addColorStop(0.00, skin.headStops[0]);
    headGrad.addColorStop(0.38, skin.headStops[1]);
    headGrad.addColorStop(0.80, skin.headStops[2]);
    headGrad.addColorStop(1.00, skin.headStops[3]);
    ctx.fillStyle = headGrad;
    ctx.fill();

    ctx.save();
    defineHeadPath();
    ctx.clip();

    const bounceG = ctx.createRadialGradient(0, hrY * 1.06, hrX * 0.10, 0, hrY * 0.94, hrX * 0.98);
    bounceG.addColorStop(0.0, pal.glow);
    bounceG.addColorStop(1.0, 'rgba(0,0,0,0)');
    ctx.fillStyle = bounceG;
    ctx.fillRect(-hrX * 1.2, 0, hrX * 2.4, hrY * 1.2);

    const crownSpec = ctx.createLinearGradient(0, -hrY * 0.98, 0, -hrY * 0.42);
    crownSpec.addColorStop(0.0, skin.gloss);
    crownSpec.addColorStop(1.0, 'rgba(255,255,255,0)');
    ctx.fillStyle = crownSpec;
    ctx.fillRect(-hrX, -hrY, hrX * 2, hrY * 0.58);

    ctx.strokeStyle = skin.seamColor;
    ctx.lineWidth = 1.4 * sc;
    ctx.beginPath();
    ctx.moveTo(-hrX * 0.40, -hrY * 0.90);
    ctx.lineTo(-hrX * 0.28, -hrY * 0.52);
    ctx.moveTo(hrX * 0.40, -hrY * 0.90);
    ctx.lineTo(hrX * 0.28, -hrY * 0.52);
    ctx.stroke();
    ctx.restore();

    defineHeadPath();
    ctx.shadowColor = pal.main;
    ctx.shadowBlur = 18;
    ctx.lineWidth = 2.6 * sc;
    ctx.strokeStyle = pal.rim;
    ctx.stroke();
    ctx.restore();

    // 4) Curved OLED black visor with scanlines and neon bezel
    const visC = P(0, -18, 16);
    const vrX = 47 * visC.s;
    const vrY = 21.5 * visC.s;
    ctx.save();
    ctx.translate(visC.x, visC.y);
    ctx.rotate(roll);

    roundRectPath(ctx, -vrX - 3.0 * sc, -vrY - 3.0 * sc, (vrX + 3.0 * sc) * 2, (vrY + 3.0 * sc) * 2, (vrY + 3.0 * sc) * 0.80);
    ctx.fillStyle = skin.bezelOuter;
    ctx.fill();

    roundRectPath(ctx, -vrX, -vrY, vrX * 2, vrY * 2, vrY * 0.80);
    const visGrad = ctx.createLinearGradient(0, -vrY, 0, vrY);
    visGrad.addColorStop(0.0, '#111e38');
    visGrad.addColorStop(0.45, '#040812');
    visGrad.addColorStop(1.0, '#091226');
    ctx.fillStyle = visGrad;
    ctx.fill();

    ctx.save();
    ctx.clip();
    const scanShift = (t * 16 * sc) % (5.0 * sc);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.045)';
    for (let syLine = -vrY - 5.0 * sc + scanShift; syLine < vrY; syLine += 5.0 * sc) {
      ctx.fillRect(-vrX, syLine, vrX * 2, 1.3 * sc);
    }
    ctx.restore();

    roundRectPath(ctx, -vrX, -vrY, vrX * 2, vrY * 2, vrY * 0.80);
    ctx.shadowColor = pal.main;
    ctx.shadowBlur = 14;
    ctx.lineWidth = 2.1 * sc;
    ctx.strokeStyle = pal.rim;
    ctx.stroke();
    ctx.restore();

    // 5) Subtle cheek glow
    const blL = P(-31, -8, 20), blR = P(31, -8, 20);
    [blL, blR].forEach(bp => {
      const br = 10.2 * bp.s;
      const bg = ctx.createRadialGradient(bp.x, bp.y, 1, bp.x, bp.y, br);
      bg.addColorStop(0, pal.blush);
      bg.addColorStop(1, 'rgba(255,115,175,0)');
      ctx.fillStyle = bg;
      ctx.beginPath();
      ctx.ellipse(bp.x, bp.y, br * 1.25, br * 0.70, roll, 0, Math.PI * 2);
      ctx.fill();
    });

    // 6) Dynamic LED eye expressions with gaze tracking
    const gazeX = yaw * 11.0;
    const gazeY = pitch * 6.5;
    const eyeL = P(-19 + gazeX * 0.35, -18 + gazeY * 0.30, 21);
    const eyeR = P( 19 + gazeX * 0.35, -18 + gazeY * 0.30, 21);
    const blinkMod = t % 3.0;
    const blinkScale = blinkMod > 2.84 ? Math.max(0.08, Math.abs(blinkMod - 2.92) / 0.08) : 1.0;

    const drawBigCuteEye = (pt, hScale, browTilt, sizeBoost) => {
      const mult = sizeBoost || 1.0;
      const erX = 11.4 * pt.s * mult;
      const erY = 12.4 * pt.s * hScale * mult;
      ctx.save();
      ctx.translate(pt.x, pt.y);
      ctx.rotate(roll);
      ctx.shadowColor = pal.main;
      ctx.shadowBlur = 18;
      const eg = ctx.createRadialGradient(0, -erY * 0.2, erX * 0.1, 0, 0, erY * 1.15);
      eg.addColorStop(0.0, pal.bright);
      eg.addColorStop(0.55, pal.main);
      eg.addColorStop(1.0, pal.dark);
      ctx.fillStyle = eg;
      roundRectPath(ctx, -erX, -erY, erX * 2, erY * 2, Math.min(erX, erY));
      ctx.fill();

      if (browTilt && hScale > 0.5) {
        ctx.shadowBlur = 0;
        ctx.fillStyle = '#050a16';
        ctx.beginPath();
        ctx.moveTo(-erX * 1.25, -erY * 1.15);
        ctx.lineTo(erX * 1.25, -erY * 1.15);
        ctx.lineTo(erX * 1.25, browTilt > 0 ? -erY * 0.16 : -erY * 0.88);
        ctx.lineTo(-erX * 1.25, browTilt > 0 ? -erY * 0.88 : -erY * 0.16);
        ctx.closePath();
        ctx.fill();
      }

      if (hScale > 0.45) {
        ctx.shadowBlur = 0;
        const pOffX = Math.max(-erX * 0.36, Math.min(erX * 0.36, gazeX * 0.65 * pt.s));
        const pOffY = Math.max(-erY * 0.34, Math.min(erY * 0.34, gazeY * 0.65 * pt.s));
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(-erX * 0.24 + pOffX, -erY * 0.26 + pOffY, erX * 0.35, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(erX * 0.28 + pOffX, erY * 0.26 + pOffY, erX * 0.17, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    };

    if (exprId === 'scan') {
      drawBigCuteEye(eyeL, blinkScale, 0, 1.0);
      drawBigCuteEye(eyeR, blinkScale, 0, 1.0);
    } else if (exprId === 'wink') {
      drawBigCuteEye(eyeL, 1.0, 0, 1.02);
      ctx.save();
      ctx.translate(eyeR.x, eyeR.y);
      ctx.rotate(roll);
      ctx.shadowColor = pal.main;
      ctx.shadowBlur = 18;
      ctx.strokeStyle = pal.bright;
      ctx.lineWidth = 4.8 * eyeR.s;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(9.2 * eyeR.s, -6.4 * eyeR.s);
      ctx.quadraticCurveTo(-8.2 * eyeR.s, 0, 9.2 * eyeR.s, 6.4 * eyeR.s);
      ctx.stroke();
      ctx.restore();
      const spP = 0.72 + 0.28 * Math.sin(t * 7.5);
      const spPt = P(43, -36, 22);
      drawStar(ctx, spPt.x, spPt.y, 9.2 * spPt.s * spP, 3.5 * spPt.s * spP, t * 2.2, '#fff7cc', '#ffd166');
    } else if (exprId === 'heart') {
      const beat = 1.0 + Math.abs(Math.sin(t * 5.4)) * 0.14;
      drawHeart(ctx, eyeL.x, eyeL.y - 7.8 * eyeL.s * beat, 13.8 * eyeL.s * beat, '#ff4d8d', '#ff4d8d');
      drawHeart(ctx, eyeR.x, eyeR.y - 7.8 * eyeR.s * beat, 13.8 * eyeR.s * beat, '#ff4d8d', '#ff4d8d');
      for (let k = 0; k < 4; k++) {
        const u = (t * 0.65 + k * 0.25) % 1.0;
        const hx = cx + (k % 2 === 0 ? -74 : 74) * sc + Math.sin(u * 5 + k) * 7 * sc;
        const hy = cy - (14 + u * 66) * sc;
        ctx.save();
        ctx.globalAlpha = Math.sin(u * Math.PI) * 0.9;
        drawHeart(ctx, hx, hy, (6.5 + (k % 2) * 2.0) * sc, '#ff77aa', '#ff4d8d');
        ctx.restore();
      }
    } else if (exprId === 'dollar') {
      const bounce = 1.0 + Math.abs(Math.sin(t * 6.2)) * 0.14;
      [eyeL, eyeR].forEach(pt => {
        ctx.save();
        ctx.translate(pt.x, pt.y);
        ctx.rotate(roll + Math.sin(t * 5.2) * 0.08);
        ctx.scale(bounce, bounce);
        ctx.shadowColor = '#00ff9d';
        ctx.shadowBlur = 18;
        ctx.font = '900 ' + Math.round(26 * pt.s) + 'px Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const dg = ctx.createLinearGradient(0, -13 * pt.s, 0, 13 * pt.s);
        dg.addColorStop(0.0, '#fef08a');
        dg.addColorStop(0.55, '#00ff9d');
        dg.addColorStop(1.0, '#10b981');
        ctx.fillStyle = dg;
        ctx.fillText('$', 0, 1.5 * pt.s);
        ctx.restore();
      });
      for (let k = 0; k < 4; k++) {
        const u = (t * 0.72 + k * 0.25) % 1.0;
        const dx = cx + (k % 2 === 0 ? -74 : 74) * sc;
        const dy = cy - (10 + u * 66) * sc;
        ctx.save();
        ctx.globalAlpha = Math.sin(u * Math.PI) * 0.88;
        ctx.fillStyle = k % 2 === 0 ? '#ffd166' : '#00ff9d';
        ctx.font = '900 ' + Math.round(15 * sc) + 'px Inter, sans-serif';
        ctx.fillText('$', dx, dy);
        ctx.restore();
      }
    } else if (exprId === 'happy') {
      [eyeL, eyeR].forEach(pt => {
        ctx.save();
        ctx.translate(pt.x, pt.y);
        ctx.rotate(roll);
        ctx.shadowColor = pal.main;
        ctx.shadowBlur = 18;
        ctx.strokeStyle = pal.bright;
        ctx.lineWidth = 4.8 * pt.s;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.arc(0, 4.5 * pt.s, 10.6 * pt.s, Math.PI * 1.12, Math.PI * 1.88);
        ctx.stroke();
        ctx.restore();
      });
    } else if (exprId === 'star') {
      const pulse = 1.0 + Math.sin(t * 7.5) * 0.13;
      drawStar(ctx, eyeL.x, eyeL.y, 13.8 * eyeL.s * pulse, 5.8 * eyeL.s * pulse, t * 1.5, '#ffd166', '#ffd166');
      drawStar(ctx, eyeR.x, eyeR.y, 13.8 * eyeR.s * pulse, 5.8 * eyeR.s * pulse, -t * 1.5, '#ffd166', '#ffd166');
    } else if (exprId === 'spotted') {
      drawBigCuteEye(eyeL, 1.0, 0, 1.08);
      drawBigCuteEye(eyeR, 1.0, 0, 1.08);
      const exPt = P(0, -96 + Math.sin(t * 9) * 3.5, 16);
      ctx.save();
      ctx.shadowColor = '#ffd166';
      ctx.shadowBlur = 16;
      ctx.fillStyle = '#ffd166';
      ctx.font = '900 ' + Math.round(28 * exPt.s) + 'px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('!', exPt.x, exPt.y);
      ctx.restore();
    } else if (exprId === 'bullish') {
      drawBigCuteEye(eyeL, blinkScale, 1, 1.0);
      drawBigCuteEye(eyeR, blinkScale, -1, 1.0);
    }

    // 7) Nostrils and gold nose ring
    const nl = P(-11.5, 24, 31);
    const nr = P( 11.5, 24, 31);
    [nl, nr].forEach((nPt, idx) => {
      const side = idx === 0 ? -1 : 1;
      ctx.save();
      ctx.translate(nPt.x, nPt.y);
      ctx.rotate(side * -0.34 + roll);
      ctx.fillStyle = skin.nostrilFill;
      ctx.beginPath();
      ctx.ellipse(0, 0, 3.8 * nPt.s, 2.1 * nPt.s, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = pal.rim;
      ctx.lineWidth = 1.1 * nPt.s;
      ctx.stroke();
      ctx.restore();
    });

    if (showRing) {
      const ringC = P(-yaw * 2.8, 32.0, 32);
      ctx.save();
      ctx.shadowColor = '#ffd166';
      ctx.shadowBlur = 12;
      ctx.strokeStyle = '#ffd166';
      ctx.lineWidth = 2.8 * ringC.s;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.arc(ringC.x, ringC.y, 5.2 * ringC.s, -0.22, Math.PI + 0.22);
      ctx.stroke();
      ctx.restore();
    }

    // 8) Expressive mouth
    const mouthC = P(0, 54, 25);
    ctx.save();
    ctx.translate(mouthC.x, mouthC.y);
    ctx.rotate(roll);
    const ms = mouthC.s;
    ctx.strokeStyle = skin.mouthInk;
    ctx.fillStyle = skin.mouthCavity;
    ctx.lineWidth = 2.4 * ms;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    if (exprId === 'heart' || exprId === 'happy' || exprId === 'star') {
      ctx.beginPath();
      ctx.moveTo(-11.5 * ms, -2.0 * ms);
      ctx.quadraticCurveTo(0, 9.2 * ms, 11.5 * ms, -2.0 * ms);
      ctx.quadraticCurveTo(0, 2.2 * ms, -11.5 * ms, -2.0 * ms);
      ctx.fill();
      ctx.stroke();
    } else if (exprId === 'dollar') {
      const grin = 10.5 + Math.sin(t * 6.0) * 1.5;
      ctx.beginPath();
      ctx.moveTo(-13.0 * ms, -1.5 * ms);
      ctx.quadraticCurveTo(0, grin * ms, 13.0 * ms, -1.5 * ms);
      ctx.stroke();
    } else if (exprId === 'spotted') {
      const openR = (5.0 + Math.abs(Math.sin(t * 7.0)) * 2.0) * ms;
      ctx.beginPath();
      ctx.ellipse(0, 1.8 * ms, openR * 0.85, openR, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else if (exprId === 'bullish') {
      ctx.beginPath();
      ctx.moveTo(-11.0 * ms, 1.5 * ms);
      ctx.quadraticCurveTo(-5.5 * ms, -2.4 * ms, 0, 1.0 * ms);
      ctx.quadraticCurveTo(5.5 * ms, 4.4 * ms, 11.0 * ms, 0.5 * ms);
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.moveTo(-9.5 * ms, 0);
      ctx.quadraticCurveTo(0, 5.4 * ms, 9.5 * ms, 0);
      ctx.stroke();
    }
    ctx.restore();

    // 9) Nostril steam bursts
    drawNostrilSteam(ctx, nl, nr, t, pal, exprId === 'bullish' || !!o.steamBoost, yaw);
  };
})();
