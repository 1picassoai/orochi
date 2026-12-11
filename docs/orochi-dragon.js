// OROCHI — Executive Sumi-Ink Architectural Dragon Hero Animation
// Uses the hand-sketched single-headed Japanese dragon engraving gliding from
// the left edge with gentle serpentine wave motion, firing a crisp vermilion
// flame stream from its open jaws onto a bloated Legacy LLM wireframe monolith.
(function () {
  const stage = document.getElementById('dragon-stage');
  if (!stage) return;
  const ctx = stage.getContext('2d');
  const replayBtn = document.getElementById('dragon-replay');
  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const dragonImg = new Image();
  dragonImg.src = './assets/orochi-dragon-sketch.png';

  let W = 0, H = 0, DPR = 1;
  let rafId = null;
  let startTime = 0;

  let flames = [];
  let embers = [];
  let ash = [];
  let scorch = 0;
  let done = false;

  function resize() {
    const rect = stage.getBoundingClientRect();
    DPR = Math.min(window.devicePixelRatio || 1, 2);
    W = Math.max(300, rect.width);
    H = Math.max(140, rect.height);
    stage.width = Math.round(W * DPR);
    stage.height = Math.round(H * DPR);
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  }

  function resetAnimation() {
    flames = [];
    embers = [];
    ash = [];
    scorch = 0;
    done = false;
    startTime = performance.now();
    if (rafId) cancelAnimationFrame(rafId);
    if (reducedMotion) {
      drawStaticFinal();
      return;
    }
    rafId = requestAnimationFrame(tick);
  }

  function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
  function easeOutCubic(t) { return 1 - Math.pow(1 - t, 3); }
  function easeInOutSine(t) { return -(Math.cos(Math.PI * t) - 1) / 2; }

  function getTargetGeom() {
    const mobile = W < 520;
    const rw = mobile ? Math.min(106, Math.max(88, W * 0.30)) : Math.min(130, Math.max(96, W * 0.145));
    const rh = mobile ? Math.min(92, H * 0.62) : Math.min(116, H * 0.68);
    const rx = W - rw - (mobile ? 18 : Math.max(20, W * 0.035));
    const ry = H - rh - 14;
    return { x: rx, y: ry, w: rw, h: rh, cx: rx + rw * 0.5, cy: ry + rh * 0.48 };
  }

  // Minimalist architectural blueprint wireframe of a bloated Legacy LLM Stack
  function drawLegacyStack(box, burn, t) {
    ctx.save();
    const fade = Math.max(0, 1 - Math.pow(burn, 1.85) * 1.06);
    const jitter = (burn > 0.05 && burn < 0.88) ? Math.sin(t * 60) * (1.7 * (1 - burn)) : 0;

    if (fade > 0.02) {
      ctx.globalAlpha = fade;
      ctx.translate(box.x + jitter, box.y + burn * 14);

      const w = box.w;
      const h = box.h * (1 - burn * 0.22);

      // Clean architectural elevation box
      ctx.fillStyle = burn > 0.35 ? 'rgba(25, 23, 20, 0.09)' : 'rgba(25, 23, 20, 0.035)';
      ctx.fillRect(0, 0, w, h);

      ctx.strokeStyle = burn > 0.25 ? '#9A260E' : '#191714';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(0, 0, w, h);

      // Isometric 3D wireframe depth lines
      ctx.beginPath();
      ctx.moveTo(0, 0); ctx.lineTo(10, -8);
      ctx.lineTo(w + 10, -8); ctx.lineTo(w, 0);
      ctx.moveTo(w + 10, -8); ctx.lineTo(w + 10, h - 8); ctx.lineTo(w, h);
      ctx.strokeStyle = 'rgba(25, 23, 20, 0.55)';
      ctx.lineWidth = 1;
      ctx.stroke();

      // Architectural cross-hatch lines on right flange
      ctx.beginPath();
      for (let y = 6; y < h - 6; y += 8) {
        ctx.moveTo(w + 1, y);
        ctx.lineTo(w + 9, y - 6);
      }
      ctx.strokeStyle = 'rgba(25, 23, 20, 0.22)';
      ctx.lineWidth = 0.7;
      ctx.stroke();

      // Rack unit horizontal drafting rules
      const headerH = h * 0.44;
      ctx.beginPath();
      ctx.moveTo(0, headerH); ctx.lineTo(w, headerH);
      for (let i = 1; i <= 4; i++) {
        const y = headerH + (h - headerH) * (i / 5);
        ctx.moveTo(8, y); ctx.lineTo(w - 8, y);
      }
      ctx.strokeStyle = 'rgba(25, 23, 20, 0.32)';
      ctx.lineWidth = 0.9;
      ctx.stroke();

      ctx.fillStyle = burn > 0.35 ? '#B8351A' : '#191714';
      ctx.font = '700 ' + Math.round(Math.max(10.5, w * 0.135)) + 'px ui-monospace, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(burn > 0.38 ? 'CUDA OOM' : 'LEGACY LLM', w * 0.5, headerH * 0.48);

      ctx.fillStyle = burn > 0.35 ? '#B8351A' : '#7A6F61';
      ctx.font = '600 ' + Math.round(Math.max(8, w * 0.082)) + 'px ui-monospace, Menlo, monospace';
      ctx.fillText(burn > 0.38 ? '55.6 GB > 8 GB' : 'PYTORCH BLOAT', w * 0.5, headerH * 0.78);

      // Dimension callout tick above box
      ctx.strokeStyle = 'rgba(122, 111, 97, 0.65)';
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.moveTo(0, -14); ctx.lineTo(w, -14);
      ctx.moveTo(0, -17); ctx.lineTo(0, -11);
      ctx.moveTo(w, -17); ctx.lineTo(w, -11);
      ctx.stroke();

      // Thermal fracture cracks while incinerating
      if (burn > 0.16) {
        ctx.strokeStyle = 'rgba(184, 53, 26, ' + Math.min(1, burn * 1.25) + ')';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(w * 0.14, h * 0.28);
        ctx.lineTo(w * 0.46, h * 0.52);
        ctx.lineTo(w * 0.30, h * 0.82);
        ctx.moveTo(w * 0.46, h * 0.52);
        ctx.lineTo(w * 0.84, h * 0.64);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Executive verification stamp revealed in its place
    if (burn > 0.76) {
      const a = clamp01((burn - 0.76) / 0.24);
      ctx.save();
      ctx.globalAlpha = a;
      ctx.translate(box.cx, box.cy + 4);

      const sw = Math.min(box.w + 10, W - 24);
      const sh = W < 520 ? 48 : 54;
      // Keep stamp strictly inside canvas bounds with right margin
      const clampedCx = Math.min(box.cx, W - sw / 2 - 10);
      ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
      ctx.translate(clampedCx, box.cy + 4);
      ctx.fillStyle = 'rgba(251, 248, 241, 0.96)';
      ctx.fillRect(-sw / 2, -sh / 2, sw, sh);
      ctx.strokeStyle = '#191714';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(-sw / 2, -sh / 2, sw, sh);

      ctx.fillStyle = '#B8351A';
      ctx.fillRect(-sw / 2, -sh / 2, sw, 3.5);

      ctx.fillStyle = '#7A6F61';
      ctx.font = '700 ' + (W < 520 ? '7.5px' : '8.5px') + ' ui-monospace, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.fillText('BARE-METAL VERIFIED', 0, -6);

      ctx.fillStyle = '#191714';
      ctx.font = '800 ' + (W < 520 ? '10px' : '11.5px') + ' ui-monospace, Menlo, monospace';
      ctx.fillText('8 GB · 45.3 tok/s', 0, 11);
      ctx.restore();
    }
  }

  // Draw the architectural pen-and-ink dragon with living serpentine wave motion
  function drawEngravedDragon(dx, dy, dw, dh, t, intensity) {
    if (!dragonImg.complete || !dragonImg.naturalWidth) return;
    ctx.save();
    // Multiply blends ink seamlessly onto the warm graph-paper sheet
    ctx.globalCompositeOperation = 'multiply';
    const slices = 32;
    const sw = dragonImg.naturalWidth / slices;
    const sh = dragonImg.naturalHeight;
    const dwSlice = dw / slices;

    for (let i = 0; i < slices; i++) {
      // Gentle living wave: strongest along tail (left), anchored calmly near head (right)
      const u = i / (slices - 1); // 0 = tail tip, 1 = snout
      const tailFactor = Math.pow(1 - u, 1.35);
      const waveY = Math.sin(t * 5.4 - u * 4.8) * (5.5 * tailFactor * intensity);
      ctx.drawImage(
        dragonImg,
        i * sw, 0, sw + 0.6, sh,
        dx + i * dwSlice, dy + waveY, dwSlice + 0.7, dh
      );
    }
    ctx.restore();
  }

  function spawnFire(mx, my, tx, ty) {
    const dx = tx - mx;
    const dy = ty - my;
    const ang = Math.atan2(dy, dx);
    const dist = Math.hypot(dx, dy);

    for (let i = 0; i < 6; i++) {
      const spread = (Math.random() - 0.5) * 0.22;
      const spd = (dist * 0.038 + 5.2) * (0.82 + Math.random() * 0.42);
      flames.push({
        x: mx, y: my,
        vx: Math.cos(ang + spread) * spd,
        vy: Math.sin(ang + spread) * spd - 0.22,
        len: 8 + Math.random() * 14,
        w: 2.2 + Math.random() * 3.8,
        life: 0,
        maxLife: 16 + Math.random() * 11
      });
    }

    for (let i = 0; i < 3; i++) {
      const spread = (Math.random() - 0.5) * 0.38;
      const spd = (dist * 0.032 + 3.8) * (0.7 + Math.random() * 0.75);
      embers.push({
        x: mx + Math.cos(ang) * 12,
        y: my + Math.sin(ang) * 12,
        vx: Math.cos(ang + spread) * spd,
        vy: Math.sin(ang + spread) * spd - Math.random() * 1.4,
        r: 1.0 + Math.random() * 1.6,
        life: 0,
        maxLife: 24 + Math.random() * 20
      });
    }
  }

  function spawnAsh(box) {
    if (Math.random() > 0.5) return;
    ash.push({
      x: box.x + Math.random() * box.w,
      y: box.y + box.h * (0.2 + Math.random() * 0.6),
      vx: 0.3 + (Math.random() - 0.5) * 0.8,
      vy: -0.8 - Math.random() * 1.0,
      size: 1.6 + Math.random() * 2.4,
      rot: Math.random() * Math.PI,
      life: 0,
      maxLife: 32 + Math.random() * 24
    });
  }

  function updateAndDrawParticles() {
    for (let i = ash.length - 1; i >= 0; i--) {
      const p = ash[i];
      p.life++;
      p.x += p.vx;
      p.y += p.vy;
      p.rot += 0.06;
      const u = p.life / p.maxLife;
      if (u >= 1) { ash.splice(i, 1); continue; }
      ctx.save();
      ctx.globalAlpha = (1 - u) * 0.45;
      ctx.translate(p.x, p.y);
      ctx.rotate(p.rot);
      ctx.fillStyle = '#191714';
      ctx.fillRect(-p.size / 2, -p.size / 2, p.size, p.size * 0.5);
      ctx.restore();
    }

    for (let i = flames.length - 1; i >= 0; i--) {
      const p = flames[i];
      p.life++;
      p.x += p.vx;
      p.y += p.vy;
      p.vy -= 0.018;
      p.vx *= 0.97;
      const u = p.life / p.maxLife;
      if (u >= 1) { flames.splice(i, 1); continue; }

      const ang = Math.atan2(p.vy, p.vx);
      const len = p.len * (1 + u * 0.9);
      const w = p.w * (1 - u * 0.65);

      ctx.save();
      ctx.globalAlpha = (1 - u) * 0.92;
      ctx.translate(p.x, p.y);
      ctx.rotate(ang);
      ctx.fillStyle = u < 0.24 ? '#FBF0D1' : (u < 0.56 ? '#DE5E26' : '#B8351A');
      ctx.beginPath();
      ctx.moveTo(-len * 0.5, 0);
      ctx.quadraticCurveTo(0, -w, len * 0.72, 0);
      ctx.quadraticCurveTo(0, w, -len * 0.5, 0);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    for (let i = embers.length - 1; i >= 0; i--) {
      const p = embers[i];
      p.life++;
      p.x += p.vx;
      p.y += p.vy;
      p.vy -= 0.03;
      const u = p.life / p.maxLife;
      if (u >= 1) { embers.splice(i, 1); continue; }
      ctx.save();
      ctx.globalAlpha = 1 - u;
      ctx.strokeStyle = u < 0.4 ? '#E88A38' : '#B8351A';
      ctx.lineWidth = p.r;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(p.x - p.vx * 1.45, p.y - p.vy * 1.45);
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawStaticFinal() {
    ctx.clearRect(0, 0, W, H);
    drawLegacyStack(getTargetGeom(), 1.0, 0);
  }

  function tick(now) {
    const t = (now - startTime) / 1000;
    ctx.clearRect(0, 0, W, H);

    const box = getTargetGeom();
    // Dragon aspect ratio 920 / 365 = 2.52; scale cleanly on mobile so mouth never overlaps target box
    const maxDw = W < 520 ? W * 0.50 : Math.min(W * 0.44, H * 0.86 * (920 / 365));
    const dw = Math.min(maxDw, H * 0.84 * (920 / 365));
    const dh = dw * (365 / 920);

    // Strike position: clear flame gap between open jaws and the Legacy LLM stack
    const fireGap = W < 520 ? Math.max(34, W * 0.11) : Math.min(145, W * 0.15);
    const strikeLeftX = Math.max(4, box.x - dw - fireGap);
    const baseY = W < 520 ? (H - dh) * 0.62 : (H - dh) * 0.52;

    let dx, dy, waveIntensity = 1.0;

    if (t < 1.8) {
      const p = easeOutCubic(t / 1.8);
      dx = -dw - 30 + (strikeLeftX + dw + 30) * p;
      dy = baseY + Math.sin(p * Math.PI * 1.5) * -8;
      waveIntensity = 1.15;
    } else if (t < 4.2) {
      const p = (t - 1.8) / 2.4;
      dx = strikeLeftX + Math.sin(p * Math.PI * 2.5) * 6;
      dy = baseY + Math.cos(p * Math.PI * 2.0) * 4;
      waveIntensity = 0.85;

      scorch = clamp01(scorch + 0.0092);
      if (scorch >= 0.99) done = true;

      // Exact open-jaw mouth anchor inside 920x365 engraving
      const mx = dx + dw * 0.915;
      const my = dy + dh * 0.445;
      const sweepY = box.y + box.h * (0.22 + 0.56 * (0.5 + 0.5 * Math.sin(t * 5.2)));
      spawnFire(mx, my, box.cx, sweepY);
      spawnAsh(box);
    } else {
      const p = clamp01((t - 4.2) / 2.2);
      const ep = easeInOutSine(p);
      dx = strikeLeftX + (W + 80 - strikeLeftX) * ep;
      dy = baseY - Math.sin(p * Math.PI) * 14 - ep * 10;
      waveIntensity = 1.25;
      if (scorch > 0.8 && p < 0.65) spawnAsh(box);
    }

    drawLegacyStack(box, scorch, t);
    updateAndDrawParticles();
    if (t < 6.5) {
      drawEngravedDragon(dx, dy, dw, dh, t, waveIntensity);
    }

    if (t < 7.8 || flames.length > 0 || embers.length > 0 || ash.length > 0) {
      rafId = requestAnimationFrame(tick);
    }
  }

  resize();
  window.addEventListener('resize', () => {
    resize();
    if (done) drawStaticFinal();
  });

  if (replayBtn) {
    replayBtn.addEventListener('click', () => resetAnimation());
  }

  const launch = () => setTimeout(resetAnimation, 260);
  if (dragonImg.complete) {
    launch();
  } else {
    dragonImg.onload = launch;
    dragonImg.onerror = launch;
  }
})();
