#pragma once
// ouro_ui_components.hpp — Modular 4-Stage Ouro + Ling Ephemeral TTT Live UI Components
//
// Self-contained HTML/CSS/JS building blocks designed to drop directly into src/chat_ui.hpp:
//   - Top-bar Mode Toggle: `Mode: Ling + Ephemeral TTT` vs `Mode: Raw Ouro (Baseline)`
//   - Ouro Exit Threshold / Depth Dial (`1.00 = 4 loops / 192L`, `0.85 = Adaptive Early-Exit`)
//   - Live 4-Stage Pipeline Strip:
//       Stage 1: Ling-3.0-Flash Blueprint (collapsible, live tok/s & prefill)
//       Stage 2: Live SVG GPU Loss Curve (`Loss: X.XX -> Y.YY · ~12 MB disposable FP32 · Vulkan GPU`)
//       Stage 3: Ouro-2.6B Looped Generation (live tok/s, Avg Depth X.X/4 loops / YYY eff. layers,
//                live per-token exit-step bar strip, crisp green/red Compiler PASS/FAIL badge)
//       Stage 4: Zero-Poisoning Wipe Proof Badge (`WIPED · 0 B retained · Base SHA verified`)
//   - Mobile-first responsive layout (clean on phones AND desktop screens).

#include <string>

namespace orochi::ouro_ui {

inline constexpr const char* OROCHI_OURO_UI_CSS = R"CSS(
/* === OROCHI 4-Stage Ouro + Ling Ephemeral TTT Controls & Live Pipeline Strip === */
.ouro-bar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;padding:6px 8px;background:#0a1118;border:1px solid #1e2d3d;border-radius:7px;font-size:11px}
.ouro-seg{display:inline-flex;background:#070b10;border:1px solid #243445;border-radius:6px;overflow:hidden;flex-shrink:0}
.ouro-seg button{background:transparent;color:#8ea1b5;border:0;padding:5px 9px;font:inherit;font-size:11px;font-weight:700;cursor:pointer;white-space:nowrap;transition:background .15s,color .15s}
.ouro-seg button.active{background:#12382a;color:#58f2b8}
.ouro-seg button.raw.active{background:#232836;color:#cbd8e6}
.ouro-dial{display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-width:0}
.ouro-dial label{color:#7c8fa6;font-size:10px;text-transform:uppercase;letter-spacing:.4px;white-space:nowrap}
.ouro-dial input[type="range"]{width:92px;accent-color:#58f2b8;cursor:pointer}
.ouro-dial-val{color:#58f2b8;font-weight:700;font-size:11px;white-space:nowrap}
.ouro-preset{background:#131d28;color:#9fb0c4;border:1px solid #273748;border-radius:5px;padding:2px 6px;font:inherit;font-size:10px;cursor:pointer;white-space:nowrap}
.ouro-preset.on{background:#133529;color:#58f2b8;border-color:#58f2b8}

.ouro-pipe{margin:0 0 8px;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;width:100%}
.ouro-pipe.raw-mode .op-card[data-stage="ling"],
.ouro-pipe.raw-mode .op-card[data-stage="ttt"],
.ouro-pipe.raw-mode .op-card[data-stage="wipe"]{display:none}
.ouro-pipe.raw-mode{grid-template-columns:1fr}
@media(max-width:640px){
  .ouro-pipe{grid-template-columns:1fr}
  .ouro-bar{padding:6px}
  .ouro-seg{width:100%}
  .ouro-seg button{flex:1;padding:6px 4px;font-size:10.5px}
  .ouro-dial{width:100%;justify-content:space-between}
  .ouro-dial input[type="range"]{flex:1;min-width:72px}
}
.op-card{background:#0b1118;border:1px solid #1d2b3a;border-radius:7px;padding:7px 9px;min-width:0;overflow:hidden;transition:border-color .15s}
.op-card.active{border-color:#3b82f6;box-shadow:0 0 0 1px rgba(59,130,246,.2)}
.op-card.done{border-color:#1f5e46}
.op-card.fail{border-color:#7c2a34}
.op-head{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:4px;font-size:10.5px;font-weight:700}
.op-title{display:flex;align-items:center;gap:5px;color:#d6e2ef;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.op-dot{width:7px;height:7px;border-radius:50%;background:#3a4a5c;flex-shrink:0}
.op-card.active .op-dot{background:#58a6ff;box-shadow:0 0 6px #58a6ff}
.op-card.done .op-dot{background:#58f2b8}
.op-card.fail .op-dot{background:#ff7b7b}
.op-tag{font-size:9.5px;font-weight:700;padding:1px 6px;border-radius:4px;background:#15202c;color:#9fb0c4;flex-shrink:0;white-space:nowrap}
.op-tag.pass{background:#0f2d21;color:#58f2b8;border:1px solid #246e50}
.op-tag.fail{background:#2d1418;color:#ff8e8e;border:1px solid #7c2a34}
.op-tag.run{background:#102338;color:#79c0ff;border:1px solid #25507d}
.op-meta{font-size:10.5px;color:#8fa3b8;line-height:1.35;overflow-wrap:anywhere}
.op-meta strong{color:#e6edf3}
.op-files{display:flex;flex-wrap:wrap;gap:4px;margin-top:4px}
.op-file-pill{font-size:9.5px;padding:1px 5px;border-radius:4px;background:#121d29;border:1px solid #233547;color:#9cc4e4;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.op-file-pill.bad{background:#2d1418;border-color:#7c2a34;color:#ff9e9e}
.op-details{margin-top:5px;border-top:1px solid #182430;padding-top:4px}
.op-details summary{font-size:10px;color:#89a0b8;cursor:pointer;user-select:none}
.op-details pre{margin:4px 0 0;padding:6px;background:#070b10;border:1px solid #18232f;border-radius:5px;font-family:inherit;font-size:10px;color:#b8c8da;white-space:pre-wrap;overflow-wrap:anywhere;max-height:150px;overflow-y:auto}

/* Stage 2 Live SVG GPU Loss Curve */
.op-svg-wrap{margin-top:5px;background:#070b10;border:1px solid #182430;border-radius:5px;padding:4px 4px 2px;position:relative}
.op-loss-svg{width:100%;height:68px;display:block}
.op-loss-grid{stroke:#16222e;stroke-width:1}
.op-loss-line{fill:none;stroke:#58f2b8;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.op-loss-area{fill:url(#ouroLossGrad)}
.op-loss-reinf{fill:#f5c26b;stroke:#070b10;stroke-width:1}
.op-loss-axis{font-size:8.5px;fill:#6f8399;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}

/* Stage 3 Ouro Per-Token Loop-Depth Micro-Bar */
.op-depth-bars{display:flex;align-items:flex-end;gap:1.5px;height:20px;margin-top:5px;padding:2px 3px;background:#070b10;border:1px solid #182430;border-radius:4px;overflow:hidden}
.op-dbar{flex:1;min-width:2px;max-width:6px;border-radius:1.5px 1.5px 0 0;transition:height .12s}
.op-dbar.l1{height:25%;background:#4a6b8a}
.op-dbar.l2{height:50%;background:#5ca0d3}
.op-dbar.l3{height:75%;background:#4fd1a5}
.op-dbar.l4{height:100%;background:#58f2b8}

/* Stage 3 Compiler Badge & Stage 4 Wipe Proof Badge */
.op-verify-row{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-top:5px;padding:4px 7px;border-radius:5px;font-size:10.5px;font-weight:700;flex-wrap:wrap}
.op-verify-row.pass{background:#0f291f;color:#58f2b8;border:1px solid #236e50}
.op-verify-row.fail{background:#2d1418;color:#ff8e8e;border:1px solid #752b34}
.op-verify-row.wait{background:#102133;color:#79c0ff;border:1px solid #264d73}
.op-wipe-badge{margin-top:4px;padding:5px 8px;border-radius:5px;background:#0c241b;border:1px solid #1f6448;color:#6cf5c0;font-size:10.5px;font-weight:700;display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}
.op-wipe-badge.pending{background:#111923;border-color:#233242;color:#7c8fa6;font-weight:400}
.op-wipe-sha{font-size:9.5px;color:#8ccbb2;font-weight:400;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:100%}
)CSS";

inline constexpr const char* OROCHI_OURO_UI_CONTROLS_HTML = R"HTML(
<div class="ouro-bar" id="ouro_bar">
  <div class="ouro-seg" role="group" aria-label="Ouro Pipeline Mode">
    <button type="button" id="ouro_mode_ttt" class="active">Mode: Ling + Ephemeral TTT</button>
    <button type="button" id="ouro_mode_raw" class="raw">Mode: Raw Ouro (Baseline)</button>
  </div>
  <div class="ouro-dial">
    <label for="ouro_thresh">Ouro Depth</label>
    <input type="range" id="ouro_thresh" min="0.50" max="1.00" step="0.05" value="1.00">
    <span class="ouro-dial-val" id="ouro_thresh_val">1.00 · 4 loops (192L)</span>
    <button type="button" class="ouro-preset on" id="ouro_pre_100" data-v="1.00">192L Full</button>
    <button type="button" class="ouro-preset" id="ouro_pre_085" data-v="0.85">0.85 Adaptive</button>
    <button type="button" class="ouro-preset" id="ouro_pre_065" data-v="0.65">0.65 Fast</button>
  </div>
</div>
)HTML";

inline constexpr const char* OROCHI_OURO_UI_JS = R"JS(
window.OrochiOuroUI = (function () {
  const LS_MODE = 'orochi_ouro_mode';
  const LS_THRESH = 'orochi_ouro_exit_threshold';
  let mode = localStorage.getItem(LS_MODE) === 'raw_ouro' ? 'raw_ouro' : 'ling_ttt';
  let exitThreshold = Math.min(1.0, Math.max(0.5, Number(localStorage.getItem(LS_THRESH) || '1.00')));
  if (!Number.isFinite(exitThreshold)) exitThreshold = 1.0;

  function fmtDepthLabel(th) {
    if (th >= 0.995) return '1.00 \u00b7 4 loops (192L)';
    return th.toFixed(2) + ' \u00b7 Adaptive Early-Exit';
  }

  function syncControls() {
    const bTtt = document.getElementById('ouro_mode_ttt');
    const bRaw = document.getElementById('ouro_mode_raw');
    const rng = document.getElementById('ouro_thresh');
    const val = document.getElementById('ouro_thresh_val');
    const p100 = document.getElementById('ouro_pre_100');
    const p085 = document.getElementById('ouro_pre_085');
    const p065 = document.getElementById('ouro_pre_065');
    if (bTtt) bTtt.classList.toggle('active', mode === 'ling_ttt');
    if (bRaw) bRaw.classList.toggle('active', mode === 'raw_ouro');
    if (rng) rng.value = exitThreshold.toFixed(2);
    if (val) val.textContent = fmtDepthLabel(exitThreshold);
    if (p100) p100.classList.toggle('on', Math.abs(exitThreshold - 1.0) < 0.01);
    if (p085) p085.classList.toggle('on', Math.abs(exitThreshold - 0.85) < 0.01);
    if (p065) p065.classList.toggle('on', Math.abs(exitThreshold - 0.65) < 0.01);
  }

  function initControls() {
    const bTtt = document.getElementById('ouro_mode_ttt');
    const bRaw = document.getElementById('ouro_mode_raw');
    const rng = document.getElementById('ouro_thresh');
    const p100 = document.getElementById('ouro_pre_100');
    const p085 = document.getElementById('ouro_pre_085');
    const p065 = document.getElementById('ouro_pre_065');
    if (bTtt) bTtt.onclick = () => { mode = 'ling_ttt'; localStorage.setItem(LS_MODE, mode); syncControls(); };
    if (bRaw) bRaw.onclick = () => { mode = 'raw_ouro'; localStorage.setItem(LS_MODE, mode); syncControls(); };
    if (rng) rng.oninput = () => {
      exitThreshold = Math.min(1.0, Math.max(0.5, Number(rng.value)));
      localStorage.setItem(LS_THRESH, exitThreshold.toFixed(2));
      syncControls();
    };
    const bindPreset = (el) => {
      if (!el) return;
      el.onclick = () => {
        exitThreshold = Number(el.dataset.v || '1.00');
        localStorage.setItem(LS_THRESH, exitThreshold.toFixed(2));
        syncControls();
      };
    };
    bindPreset(p100);
    bindPreset(p085);
    bindPreset(p065);
    syncControls();
  }

  function getRequestOptions() {
    return { mode: mode, exit_threshold: Number(exitThreshold.toFixed(2)) };
  }

  function el(tag, cls, txt) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (txt !== undefined) n.textContent = txt;
    return n;
  }

  function createPipelineEl(initialMode) {
    const m = initialMode || mode;
    const root = el('div', 'ouro-pipe' + (m === 'raw_ouro' ? ' raw-mode' : ''));
    root.style.display = 'none';

    // Stage 1: Ling-3.0-Flash Blueprint
    const c1 = el('div', 'op-card'); c1.dataset.stage = 'ling';
    const h1 = el('div', 'op-head');
    const t1 = el('div', 'op-title'); t1.appendChild(el('span', 'op-dot')); t1.appendChild(el('span', '', 'Stage 1 \u00b7 Ling-3.0-Flash Blueprint'));
    const g1 = el('span', 'op-tag', 'WAIT');
    h1.appendChild(t1); h1.appendChild(g1);
    const m1 = el('div', 'op-meta', 'Waiting for teacher blueprint...');
    const f1 = el('div', 'op-files');
    const d1 = el('details', 'op-details'); d1.style.display = 'none';
    d1.appendChild(el('summary', '', 'Blueprint preview (tap to expand)'));
    const p1 = el('pre'); d1.appendChild(p1);
    c1.appendChild(h1); c1.appendChild(m1); c1.appendChild(f1); c1.appendChild(d1);

    // Stage 2: Live SVG GPU Loss Curve
    const c2 = el('div', 'op-card'); c2.dataset.stage = 'ttt';
    const h2 = el('div', 'op-head');
    const t2 = el('div', 'op-title'); t2.appendChild(el('span', 'op-dot')); t2.appendChild(el('span', '', 'Stage 2 \u00b7 Ephemeral GPU TTT'));
    const g2 = el('span', 'op-tag', 'WAIT');
    h2.appendChild(t2); h2.appendChild(g2);
    const m2 = el('div', 'op-meta', 'Disposable ~12 MB FP32 adapter \u00b7 Vulkan GPU');
    const svgWrap = el('div', 'op-svg-wrap');
    svgWrap.innerHTML =
      '<svg class="op-loss-svg" viewBox="0 0 260 68" preserveAspectRatio="none">' +
      '<defs><linearGradient id="ouroLossGrad" x1="0" y1="0" x2="0" y2="1">' +
      '<stop offset="0%" stop-color="#58f2b8" stop-opacity="0.30"/>' +
      '<stop offset="100%" stop-color="#58f2b8" stop-opacity="0.02"/>' +
      '</linearGradient></defs>' +
      '<line class="op-loss-grid" x1="28" y1="8" x2="256" y2="8"/>' +
      '<line class="op-loss-grid" x1="28" y1="34" x2="256" y2="34"/>' +
      '<line class="op-loss-grid" x1="28" y1="60" x2="256" y2="60"/>' +
      '<text class="op-loss-axis" data-role="ymax" x="2" y="11">3.5</text>' +
      '<text class="op-loss-axis" data-role="ymin" x="2" y="61">0.0</text>' +
      '<polygon class="op-loss-area" data-role="area" points=""/>' +
      '<polyline class="op-loss-line" data-role="line" points=""/>' +
      '<g data-role="reinf"></g>' +
      '</svg>';
    c2.appendChild(h2); c2.appendChild(m2); c2.appendChild(svgWrap);

    // Stage 3: Ouro-2.6B Looped Generation + Compiler Badge
    const c3 = el('div', 'op-card'); c3.dataset.stage = 'ouro';
    const h3 = el('div', 'op-head');
    const t3 = el('div', 'op-title'); t3.appendChild(el('span', 'op-dot')); t3.appendChild(el('span', '', 'Stage 3 \u00b7 Ouro-2.6B Looped Gen'));
    const g3 = el('span', 'op-tag', 'WAIT');
    h3.appendChild(t3); h3.appendChild(g3);
    const m3 = el('div', 'op-meta', '4 UT loops (192 effective layers)');
    const bars3 = el('div', 'op-depth-bars');
    const vrow3 = el('div', 'op-verify-row wait'); vrow3.style.display = 'none';
    const d3 = el('details', 'op-details'); d3.style.display = 'none';
    d3.appendChild(el('summary', '', 'Compiler diagnostics (tap to expand)'));
    const p3 = el('pre'); d3.appendChild(p3);
    c3.appendChild(h3); c3.appendChild(m3); c3.appendChild(bars3); c3.appendChild(vrow3); c3.appendChild(d3);

    // Stage 4: Zero-Poisoning Wipe Proof Badge
    const c4 = el('div', 'op-card'); c4.dataset.stage = 'wipe';
    const h4 = el('div', 'op-head');
    const t4 = el('div', 'op-title'); t4.appendChild(el('span', 'op-dot')); t4.appendChild(el('span', '', 'Stage 4 \u00b7 Zero-Poisoning Wipe'));
    const g4 = el('span', 'op-tag', 'ARMED');
    h4.appendChild(t4); h4.appendChild(g4);
    const w4 = el('div', 'op-wipe-badge pending', 'RAII wipe armed \u2014 adapter resets to 0 B on task exit');
    const sha4 = el('div', 'op-wipe-sha');
    c4.appendChild(h4); c4.appendChild(w4); c4.appendChild(sha4);

    root.appendChild(c1); root.appendChild(c2); root.appendChild(c3); root.appendChild(c4);
    root._refs = {
      c1, g1, m1, f1, d1, p1,
      c2, g2, m2, svg: svgWrap.querySelector('svg'),
      c3, g3, m3, bars3, vrow3, d3, p3,
      c4, g4, w4, sha4
    };
    return root;
  }

  function renderLossSvg(svg, curve) {
    if (!svg || !Array.isArray(curve) || curve.length === 0) return;
    const x0 = 28, x1 = 256, y0 = 8, y1 = 60;
    let lo = Infinity, hi = -Infinity;
    for (const pt of curve) {
      const v = Number(pt.loss);
      if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return;
    const pad = Math.max(0.1, (hi - lo) * 0.12);
    const minY = Math.max(0, lo - pad);
    const maxY = Math.max(minY + 0.25, hi + pad);
    const ymaxEl = svg.querySelector('[data-role="ymax"]');
    const yminEl = svg.querySelector('[data-role="ymin"]');
    if (ymaxEl) ymaxEl.textContent = maxY.toFixed(2);
    if (yminEl) yminEl.textContent = minY.toFixed(2);

    const n = curve.length;
    const pts = [];
    const reinfNodes = [];
    for (let i = 0; i < n; ++i) {
      const x = n === 1 ? x1 : x0 + (x1 - x0) * (i / (n - 1));
      const v = Number(curve[i].loss);
      const t = (v - minY) / (maxY - minY);
      const y = y1 - Math.min(1, Math.max(0, t)) * (y1 - y0);
      pts.push(x.toFixed(1) + ',' + y.toFixed(1));
      if (curve[i].reinforce) {
        reinfNodes.push('<circle class="op-loss-reinf" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="2.2"/>');
      }
    }
    const lineEl = svg.querySelector('[data-role="line"]');
    const areaEl = svg.querySelector('[data-role="area"]');
    const reinfG = svg.querySelector('[data-role="reinf"]');
    if (lineEl) lineEl.setAttribute('points', pts.join(' '));
    if (areaEl) areaEl.setAttribute('points', x0 + ',' + y1 + ' ' + pts.join(' ') + ' ' + x1 + ',' + y1);
    if (reinfG) reinfG.innerHTML = reinfNodes.join('');
  }

  function setCardState(card, tagEl, state, tagText, tagCls) {
    card.classList.remove('active', 'done', 'fail');
    if (state) card.classList.add(state);
    tagEl.className = 'op-tag' + (tagCls ? ' ' + tagCls : '');
    tagEl.textContent = tagText;
  }

  function updatePipeline(root, tel) {
    if (!root || !tel || !root._refs) return;
    const r = root._refs;
    root.style.display = 'grid';
    root.classList.toggle('raw-mode', tel.mode === 'raw_ouro');

    // Stage 1: Ling-3.0-Flash
    const l = tel.ling || {};
    if (l.active) {
      setCardState(r.c1, r.g1, 'active', 'BLUEPRINT', 'run');
    } else if (l.done) {
      setCardState(r.c1, r.g1, 'done', 'READY', 'pass');
    }
    const lParts = [];
    if (l.decode_tps > 0) lParts.push(l.decode_tps.toFixed(1) + ' t/s');
    if (l.tokens > 0) lParts.push(l.tokens + ' tok');
    if (l.prefill_ms > 0) lParts.push('PF ' + Math.round(l.prefill_ms) + 'ms');
    if (lParts.length) r.m1.textContent = lParts.join(' \u00b7 ');
    r.f1.innerHTML = '';
    const failSet = new Set((tel.verify && tel.verify.failing_files) || []);
    for (const fp of (l.planned_files || [])) {
      r.f1.appendChild(el('span', 'op-file-pill' + (failSet.has(fp) ? ' bad' : ''), fp));
    }
    if (l.blueprint_preview) {
      r.d1.style.display = 'block';
      r.p1.textContent = l.blueprint_preview;
    }

    // Stage 2: Ephemeral GPU TTT
    const t = tel.ttt || {};
    const curve = Array.isArray(t.loss_curve) ? t.loss_curve : [];
    if (t.active) {
      const rtag = t.reinforce_round > 0 ? ('REINFORCE #' + t.reinforce_round) : ('STEP ' + (t.step || 0) + '/' + (t.total_steps || 0));
      setCardState(r.c2, r.g2, 'active', rtag, 'run');
    } else if (t.done || curve.length > 0) {
      setCardState(r.c2, r.g2, 'done', 'TRAINED', 'pass');
    }
    if (curve.length > 0 || t.loss_start > 0) {
      const ls = (t.loss_start || (curve[0] && curve[0].loss) || 0).toFixed(2);
      const le = (t.loss_end || (curve[curve.length - 1] && curve[curve.length - 1].loss) || 0).toFixed(2);
      const mb = (t.adapter_mb > 0 ? t.adapter_mb.toFixed(1) : '12.0');
      let txt = 'Loss: ' + ls + ' \u2192 ' + le + ' \u00b7 ~' + mb + ' MB disposable FP32 \u00b7 Vulkan GPU';
      if (t.train_ms > 0) txt += ' (' + (t.train_ms >= 1000 ? (t.train_ms / 1000).toFixed(1) + 's' : Math.round(t.train_ms) + 'ms') + ')';
      if (t.full_vocab_loss_before >= 0 && t.full_vocab_loss_after >= 0) {
        txt += ' \u00b7 Full-Vocab: ' + t.full_vocab_loss_before.toFixed(2) + '\u2192' + t.full_vocab_loss_after.toFixed(2);
      }
      r.m2.textContent = txt;
      renderLossSvg(r.svg, curve);
    }

    // Stage 3: Ouro-2.6B Looped Generation + Compiler Badge
    const o = tel.ouro || {};
    const v = tel.verify || {};
    if (o.active) {
      setCardState(r.c3, r.g3, 'active', o.current_file ? ('GEN ' + o.file_index + '/' + o.total_files) : 'LOOPING', 'run');
    } else if (v.has_code) {
      setCardState(r.c3, r.g3, v.verified ? 'done' : 'fail', v.verified ? 'VERIFIED' : 'FAIL', v.verified ? 'pass' : 'fail');
    } else if (o.done) {
      setCardState(r.c3, r.g3, 'done', 'DONE', 'pass');
    }
    const avgL = Number(o.avg_loops || 4.0);
    const maxL = Number(o.max_loops || 4);
    const effL = Number(o.effective_layers || (avgL * Number(o.layers_per_loop || 48)));
    const oParts = [];
    if (o.decode_tps > 0) oParts.push(o.decode_tps.toFixed(1) + ' t/s');
    oParts.push('Avg Depth: ' + avgL.toFixed(2) + '/' + maxL + ' loops (' + Math.round(effL) + ' eff. layers)');
    if (o.current_file) oParts.push(o.current_file);
    r.m3.textContent = oParts.join(' \u00b7 ');

    // Per-token exit-step micro-bars
    const recent = Array.isArray(o.recent_exits) ? o.recent_exits : [];
    if (recent.length > 0) {
      r.bars3.innerHTML = '';
      for (const st of recent.slice(-48)) {
        const clamped = Math.min(4, Math.max(1, Number(st) || 4));
        const b = el('span', 'op-dbar l' + clamped);
        b.title = 'Exit at loop ' + clamped + '/4';
        r.bars3.appendChild(b);
      }
    }

    // Compiler PASS/FAIL badge
    if (tel.stage === 'verify' && !v.has_code) {
      r.vrow3.style.display = 'flex';
      r.vrow3.className = 'op-verify-row wait';
      r.vrow3.textContent = 'CompilerActor: compiling & running tests...';
    } else if (v.has_code) {
      r.vrow3.style.display = 'flex';
      r.vrow3.className = 'op-verify-row ' + (v.verified ? 'pass' : 'fail');
      const comp = v.compiler || 'compiler';
      const runPart = v.run_exit === 0 ? ' \u00b7 RUN PASS' : '';
      const left = v.verified
        ? (v.repaired ? 'REPAIRED & PASS \u00b7 ' : 'COMPILER PASS \u00b7 ') + comp + runPart
        : (v.compile_exit === 0 ? 'RUNTIME FAIL (exit ' + v.run_exit + ')' : 'COMPILE FAIL (exit ' + v.compile_exit + ')');
      const right = (v.files && v.files.length ? v.files.length + 'f' : '') +
        (v.elapsed_ms > 0 ? ' \u00b7 ' + Math.round(v.elapsed_ms) + 'ms' : '');
      r.vrow3.textContent = right ? (left + ' [' + right + ']') : left;
      if (v.diagnostics && v.diagnostics.trim()) {
        r.d3.style.display = 'block';
        const failHdr = (v.failing_files && v.failing_files.length)
          ? ('Failing: ' + v.failing_files.join(', ') + '\n\n') : '';
        r.p3.textContent = failHdr + v.diagnostics.trim();
      } else {
        r.d3.style.display = 'none';
      }
    }

    // Stage 4: Zero-Poisoning Wipe Proof
    const w = tel.wipe || {};
    if (w.wiped) {
      const ok = (Number(w.bytes_retained) === 0 && Number(w.max_abs_param) === 0 && !!w.base_untouched);
      setCardState(r.c4, r.g4, ok ? 'done' : 'fail', ok ? 'WIPED 0 B' : 'CHECK', ok ? 'pass' : 'fail');
      r.w4.className = 'op-wipe-badge';
      r.w4.textContent = ok
        ? 'WIPED \u00b7 0 B retained \u00b7 max|w|=0.0 \u00b7 Base SHA verified'
        : ('Wipe anomaly: retained=' + w.bytes_retained + 'B max|w|=' + w.max_abs_param);
      const sha = w.base_checksum_after || w.base_checksum_before || '';
      r.sha4.textContent = sha ? ('Frozen base SHA: ' + sha.slice(0, 20) + (sha.length > 20 ? '\u2026' : '') + (w.wipe_ms > 0 ? ' \u00b7 ' + w.wipe_ms.toFixed(1) + 'ms' : '')) : '';
    }
  }

  return {
    initControls,
    getRequestOptions,
    createPipelineEl,
    updatePipeline
  };
})();
)JS";

inline std::string build_standalone_preview_html() {
    std::string html =
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>OROCHI 4-Stage Ouro + Ling UI Preview</title><style>"
        "body{margin:0;padding:12px;background:#090d12;color:#e6edf3;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}"
        "</style><style>";
    html += OROCHI_OURO_UI_CSS;
    html += "</style></head><body>";
    html += OROCHI_OURO_UI_CONTROLS_HTML;
    html += "<div id=\"mount\"></div><script>";
    html += OROCHI_OURO_UI_JS;
    html += "window.OrochiOuroUI.initControls();</script></body></html>";
    return html;
}

} // namespace orochi::ouro_ui
