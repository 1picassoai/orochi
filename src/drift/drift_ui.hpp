#pragma once
// drift_ui.hpp — ONI DRIFT · Dual-Hemisphere Console Web UI (iPhone Safari + Desktop)
// Talks exclusively to /health, /api/drift/start, /api/drift/poll, /api/drift/stop, /api/drift/reset.

namespace orochi {
namespace drift {

inline constexpr const char* ONI_DRIFT_UI_HTML = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<title>ONI DRIFT · Dual-Hemisphere Engine</title>
<style>
:root{
  --bg:#060a0f;
  --panel:#0c131c;
  --panel2:#091018;
  --border:#1b2a3a;
  --border-hi:#2a4058;
  --text:#e6edf5;
  --muted:#7f95ad;
  --left:#38bdf8;
  --left-bg:#0a2233;
  --right:#34d399;
  --right-bg:#0b2820;
  --amber:#f59e0b;
  --amber-bg:#2a1d08;
  --red:#f87171;
  --red-bg:#2d1216;
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;
}
*{box-sizing:border-box}
html,body{
  margin:0;padding:0;width:100%;height:100dvh;overflow:hidden;
  background:var(--bg);color:var(--text);font-family:var(--sans);
  -webkit-font-smoothing:antialiased;
}
body{display:flex;flex-direction:column}

/* Header */
header{
  padding:max(10px,env(safe-area-inset-top)) 14px 10px;
  background:linear-gradient(180deg,#0e1722 0%,#0a1119 100%);
  border-bottom:1px solid var(--border);
  flex-shrink:0;
}
.hdr-inner{max-width:1080px;margin:0 auto;display:flex;flex-direction:column;gap:8px}
.top-row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.brand-wrap{display:flex;align-items:center;gap:8px;min-width:0}
.sdot{
  width:9px;height:9px;border-radius:50%;flex-shrink:0;
  background:var(--right);box-shadow:0 0 8px rgba(52,211,153,.7);
  transition:background .2s,box-shadow .2s;
}
.sdot.left{background:var(--left);box-shadow:0 0 10px rgba(56,189,248,.9);animation:pulse 1.1s infinite}
.sdot.right{background:var(--right);box-shadow:0 0 10px rgba(52,211,153,.9);animation:pulse 1.1s infinite}
.sdot.sync{background:var(--amber);box-shadow:0 0 10px rgba(245,158,11,.9);animation:pulse 1s infinite}
.sdot.err{background:var(--red);box-shadow:0 0 8px rgba(248,113,113,.8)}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.45;transform:scale(.82)}}
.brand{
  font-family:var(--mono);font-weight:700;font-size:13.5px;letter-spacing:.4px;
  color:#e8f4ff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.brand span{color:var(--left)}
.vram-pill{
  font-family:var(--mono);font-size:11px;color:#b8d4ea;
  background:#0a1622;border:1px solid var(--border-hi);
  border-radius:999px;padding:3px 10px;white-space:nowrap;
}
.ctrl-row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.mode-seg{
  display:inline-flex;background:#070c12;border:1px solid var(--border);
  border-radius:8px;padding:2px;gap:2px;max-width:100%;overflow-x:auto;
}
.mbtn{
  background:transparent;color:var(--muted);border:0;border-radius:6px;
  padding:5px 10px;font-family:var(--mono);font-size:11px;font-weight:600;
  cursor:pointer;white-space:nowrap;transition:all .15s;
}
.mbtn:hover{color:var(--text)}
.mbtn.on{background:#122536;color:#e8f6ff;box-shadow:inset 0 0 0 1px #2b5478}
.mbtn.on[data-mode="full"]{background:linear-gradient(90deg,#0f293d,#0f2c26);color:#7cf7d0;box-shadow:inset 0 0 0 1px #2a6e66}
.mbtn.on[data-mode="fast"]{background:#281e0b;color:#fcd34d;box-shadow:inset 0 0 0 1px #6b4e16}
.mbtn.on[data-mode="left"]{background:#0d2538;color:#7dd3fc;box-shadow:inset 0 0 0 1px #25638d}
.mbtn.on[data-mode="right"]{background:#0d2921;color:#6ee7b7;box-shadow:inset 0 0 0 1px #1f6b54}
.right-ctrls{display:flex;align-items:center;gap:6px;flex-shrink:0}
.pill-btn{
  background:#111b27;color:#a8bfd6;border:1px solid var(--border-hi);
  border-radius:7px;padding:5px 10px;font-family:var(--mono);font-size:11px;
  font-weight:600;cursor:pointer;white-space:nowrap;
}
.pill-btn:hover{border-color:#48698a;color:#fff}
.pill-btn:active{transform:translateY(1px)}

/* 4-Tile Telemetry HUD */
.hud{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px}
.tile{
  background:var(--panel2);border:1px solid var(--border);border-radius:8px;
  padding:7px 9px;min-width:0;display:flex;flex-direction:column;gap:3px;
  transition:border-color .2s,box-shadow .2s,background .2s;
}
.tile.active-left{border-color:var(--left);background:#091826;box-shadow:0 0 0 1px rgba(56,189,248,.22)}
.tile.active-right{border-color:var(--right);background:#081c17;box-shadow:0 0 0 1px rgba(52,211,153,.22)}
.tile.active-sync{border-color:var(--amber);background:#1b1407;box-shadow:0 0 0 1px rgba(245,158,11,.22)}
.tile-head{display:flex;justify-content:space-between;align-items:center;gap:4px}
.tk{font-family:var(--mono);font-size:9.5px;font-weight:700;letter-spacing:.6px;color:var(--muted);text-transform:uppercase}
.tk.left{color:var(--left)}
.tk.right{color:var(--right)}
.tk.pipe{color:#c4b5fd}
.tk.ver{color:#fcd34d}
.t-sub{font-family:var(--mono);font-size:10px;color:#8fa6be;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.t-main{
  display:flex;justify-content:space-between;align-items:baseline;gap:6px;min-width:0;
}
.t-val{font-family:var(--mono);font-size:12px;font-weight:700;color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.t-tps{font-family:var(--mono);font-size:11px;font-weight:700;flex-shrink:0}
.t-tps.left{color:var(--left)}
.t-tps.right{color:var(--right)}
.phase-pill{
  display:inline-flex;align-items:center;gap:5px;
  font-family:var(--mono);font-size:11px;font-weight:700;
  padding:2px 7px;border-radius:5px;max-width:100%;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
  background:#111c29;color:#cbd9e8;border:1px solid #24374b;
}
.phase-pill.bp,.phase-pill.aud{background:var(--left-bg);color:#7dd3fc;border-color:#1e5678}
.phase-pill.syn,.phase-pill.ok{background:var(--right-bg);color:#6ee7b7;border-color:#1d664f}
.phase-pill.ver,.phase-pill.sync{background:var(--amber-bg);color:#fcd34d;border-color:#6b4b14}
.phase-pill.err{background:var(--red-bg);color:#fca5a5;border-color:#742830}
.rail{display:flex;gap:3px;margin-top:1px}
.rail span{
  flex:1;height:3px;border-radius:2px;background:#192534;transition:background .2s;
}
.rail span.done{background:#2d6a58}
.rail span.cur-l{background:var(--left)}
.rail span.cur-r{background:var(--right)}
.rail span.cur-s{background:var(--amber)}
.ver-badge{
  font-family:var(--mono);font-size:11px;font-weight:700;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
  color:#9fb4c8;
}
.ver-badge.pass{color:var(--right)}
.ver-badge.warn{color:var(--amber)}
.ver-badge.fail{color:var(--red)}

/* Banner notice */
.notice{
  display:none;max-width:1080px;width:calc(100% - 24px);margin:8px auto 0;
  padding:8px 12px;border-radius:8px;font-family:var(--mono);font-size:11.5px;
  background:var(--amber-bg);border:1px solid #6b4b14;color:#fde68a;
  flex-shrink:0;
}
.notice.show{display:block}
.notice.err{background:var(--red-bg);border-color:#752a32;color:#fecaca}

/* Chat Feed */
#feed{
  flex:1;overflow-y:auto;overflow-x:hidden;
  padding:14px 12px 18px;
  width:100%;max-width:1080px;margin:0 auto;
  display:flex;flex-direction:column;gap:12px;
  -webkit-overflow-scrolling:touch;
}
.empty-state{
  margin:auto;text-align:center;max-width:560px;padding:22px 16px;
  border:1px dashed #1f3246;border-radius:14px;background:rgba(12,19,28,.65);
}
.empty-title{font-family:var(--mono);font-size:14px;font-weight:700;color:#cfe7ff;margin-bottom:6px}
.empty-sub{font-size:12.5px;color:var(--muted);line-height:1.5;margin-bottom:14px}
.chips{display:flex;flex-wrap:wrap;gap:6px;justify-content:center}
.chip{
  background:#0f1c2b;color:#a8cbe8;border:1px solid #223b54;border-radius:999px;
  padding:6px 11px;font-size:11.5px;cursor:pointer;font-family:var(--mono);
}
.chip:hover{border-color:var(--left);color:#fff}

.msg{border-radius:12px;max-width:100%;min-width:0}
.msg.user{
  align-self:flex-end;max-width:86%;
  background:#132438;border:1px solid #254363;
  padding:10px 13px;font-size:13.5px;line-height:1.48;
  white-space:pre-wrap;overflow-wrap:anywhere;
}
.msg.asst{
  align-self:stretch;width:100%;
  background:var(--panel);border:1px solid var(--border);
  overflow:hidden;
}
.turn-bar{
  display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;
  padding:8px 12px;background:#0a111a;border-bottom:1px solid #162331;
  font-family:var(--mono);font-size:11px;color:var(--muted);
}
.turn-left{display:flex;align-items:center;gap:7px;min-width:0;flex-wrap:wrap}
.hemi-tag{
  font-size:10px;font-weight:700;padding:2px 6px;border-radius:4px;
  background:#111d2b;color:#93abc3;border:1px solid #223447;
}
.hemi-tag.left{background:var(--left-bg);color:#7dd3fc;border-color:#1e5678}
.hemi-tag.right{background:var(--right-bg);color:#6ee7b7;border-color:#1d664f}
.hemi-tag.sync{background:var(--amber-bg);color:#fcd34d;border-color:#6b4b14}

/* Left Hemisphere Drawer */
.left-drawer{
  border-bottom:1px solid #162331;background:#081018;
}
.left-drawer summary{
  list-style:none;cursor:pointer;user-select:none;
  padding:8px 12px;display:flex;align-items:center;justify-content:space-between;gap:8px;
  font-family:var(--mono);font-size:11.5px;color:#7dd3fc;
}
.left-drawer summary::-webkit-details-marker{display:none}
.left-drawer summary .l-arrow{display:inline-block;transition:transform .15s;margin-right:6px;color:var(--left)}
.left-drawer[open] summary .l-arrow{transform:rotate(90deg)}
.left-drawer .l-meta{font-size:10.5px;color:#6889a6;white-space:nowrap}
.left-content{
  padding:10px 12px 12px;border-top:1px solid #132231;
  display:flex;flex-direction:column;gap:8px;
}
.l-sec-lbl{
  font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:.6px;
  color:var(--left);text-transform:uppercase;margin-bottom:4px;
}
.l-pre{
  margin:0;padding:9px 10px;border-radius:7px;background:#060c12;
  border:1px solid #152536;font-family:var(--mono);font-size:11.5px;
  line-height:1.48;color:#b8d0e6;white-space:pre-wrap;overflow-wrap:anywhere;
  max-height:280px;overflow-y:auto;
}

/* Right Hemisphere Primary Panel */
.right-panel{padding:12px}
.right-hdr{
  display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;
  margin-bottom:8px;
}
.right-title{
  font-family:var(--mono);font-size:10.5px;font-weight:700;letter-spacing:.6px;
  color:var(--right);text-transform:uppercase;
}
.btn-grp{display:flex;gap:6px;flex-wrap:wrap}
.cbtn{
  background:#11202e;color:#7ef5cb;border:1px solid #224a48;
  border-radius:6px;padding:4px 9px;font-family:var(--mono);
  font-size:11px;font-weight:700;cursor:pointer;white-space:nowrap;
}
.cbtn:hover{border-color:var(--right);color:#fff}
.cbtn.sec{background:#101a26;color:#9cc5e8;border-color:#233b54}
.cbtn.ok{background:#12382b;color:#a7f3d0;border-color:var(--right)}

.code-flow{
  font-family:var(--mono);font-size:12.5px;line-height:1.52;color:#e6edf5;
  overflow-wrap:anywhere;word-break:break-word;
}
.txt-seg{white-space:pre-wrap;margin:0 0 8px 0}
.txt-seg:last-child{margin-bottom:0}
.code-card{
  margin:8px 0;border:1px solid #1d3145;border-radius:8px;background:#070c12;overflow:hidden;
}
.code-card-hdr{
  display:flex;align-items:center;justify-content:space-between;gap:8px;
  padding:5px 10px;background:#0d1621;border-bottom:1px solid #18293a;
  font-family:var(--mono);font-size:10.5px;color:#8ba5be;
}
.code-card pre{
  margin:0;padding:10px 11px;overflow-x:auto;font-family:var(--mono);
  font-size:12px;line-height:1.48;color:#dbeafe;white-space:pre;
  -webkit-overflow-scrolling:touch;
}
.placeholder{color:#5e768f;font-style:italic;font-size:12px}

/* Compiler Verification Strip */
.ver-strip{
  display:none;margin:0 12px 10px;border-radius:8px;overflow:hidden;
  border:1px solid var(--border);background:#080e15;font-family:var(--mono);font-size:11px;
}
.ver-strip.show{display:block}
.ver-strip.pass{border-color:#1e664d}
.ver-strip.warn{border-color:#6b4b14}
.ver-strip.fail{border-color:#742830}
.ver-top{
  display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;
  padding:7px 10px;font-weight:700;
}
.ver-strip.pass .ver-top{background:var(--right-bg);color:#6ee7b7}
.ver-strip.warn .ver-top{background:var(--amber-bg);color:#fcd34d}
.ver-strip.fail .ver-top{background:var(--red-bg);color:#fca5a5}
.ver-err{
  border-top:1px solid rgba(255,255,255,.07);padding:7px 10px;
  color:#fca5a5;white-space:pre-wrap;overflow-wrap:anywhere;
  max-height:160px;overflow-y:auto;font-size:10.5px;background:#060a0f;
}

/* Turn Telemetry Footer */
.turn-foot{
  display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;
  padding:7px 12px;background:#091018;border-top:1px solid #162331;
  font-family:var(--mono);font-size:10.5px;color:#8aa4bd;
}
.tf-metrics{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.tf-l{color:var(--left);font-weight:700}
.tf-r{color:var(--right);font-weight:700}
.tf-s{color:#fcd34d;font-weight:700}

/* Input Composer */
.composer-wrap{
  flex-shrink:0;border-top:1px solid var(--border);background:#0b121b;
  padding:9px 12px max(10px,env(safe-area-inset-bottom));
}
.composer{
  max-width:1080px;margin:0 auto;display:flex;gap:8px;align-items:flex-end;
}
#prompt{
  flex:1;min-width:0;background:#060a0f;color:var(--text);
  border:1px solid var(--border-hi);border-radius:10px;
  padding:10px 12px;font-family:var(--sans);font-size:15px;line-height:1.38;
  resize:none;min-height:44px;max-height:140px;outline:none;
}
#prompt:focus{border-color:var(--left)}
.send-btn{
  background:linear-gradient(135deg,#38bdf8,#34d399);color:#041118;
  border:0;border-radius:10px;padding:0 16px;height:44px;
  font-family:var(--mono);font-size:12.5px;font-weight:800;
  cursor:pointer;flex-shrink:0;letter-spacing:.3px;
}
.send-btn:disabled{opacity:.45;cursor:not-allowed}
.stop-btn{
  display:none;background:#dc2626;color:#fff;border:0;border-radius:10px;
  padding:0 14px;height:44px;font-family:var(--mono);font-size:12.5px;
  font-weight:800;cursor:pointer;flex-shrink:0;
}

@media(max-width:700px){
  .hud{grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
  header{padding:max(8px,env(safe-area-inset-top)) 10px 8px}
  .brand{font-size:12.5px}
  .vram-pill{font-size:10px;padding:2px 8px}
  .mbtn{padding:4px 8px;font-size:10.5px}
  #prompt{font-size:16px}
  .msg.user{max-width:92%}
}
</style>
</head>
<body>
<header>
  <div class="hdr-inner">
    <div class="top-row">
      <div class="brand-wrap">
        <span class="sdot" id="sdot"></span>
        <div class="brand">ONI DRIFT <span>· Dual-Hemisphere Engine</span></div>
      </div>
      <div class="vram-pill" id="vram_pill">Left -- + Right -- / -- GiB</div>
    </div>
    <div class="ctrl-row">
      <div class="mode-seg" id="mode_seg" role="group" aria-label="Drift Mode">
        <button type="button" class="mbtn on" data-mode="full">Full Drift</button>
        <button type="button" class="mbtn" data-mode="fast">Fast Drift</button>
        <button type="button" class="mbtn" data-mode="left">Left Only</button>
        <button type="button" class="mbtn" data-mode="right">Right Only</button>
      </div>
      <div class="right-ctrls">
        <button type="button" class="pill-btn" id="rounds_btn" title="Max Drift Sync rounds">Rounds: 3</button>
        <button type="button" class="pill-btn" id="new_btn">New Chat</button>
      </div>
    </div>
    <div class="hud">
      <div class="tile" id="tile_l">
        <div class="tile-head"><span class="tk left">LEFT · REASONING</span><span class="t-tps left" id="l_tps">— tok/s</span></div>
        <div class="t-main"><span class="t-val" id="l_mod">Loading...</span></div>
        <div class="t-sub" id="l_vram">-- GiB</div>
      </div>
      <div class="tile" id="tile_r">
        <div class="tile-head"><span class="tk right">RIGHT · CODING</span><span class="t-tps right" id="r_tps">— tok/s</span></div>
        <div class="t-main"><span class="t-val" id="r_mod">Loading...</span></div>
        <div class="t-sub" id="r_vram">-- GiB</div>
      </div>
      <div class="tile" id="tile_p">
        <div class="tile-head"><span class="tk pipe">DRIFT PIPE</span><span class="t-sub" id="p_round">R0/3</span></div>
        <div><span class="phase-pill" id="p_badge">IDLE</span></div>
        <div class="rail" id="p_rail"><span></span><span></span><span></span><span></span><span></span></div>
      </div>
      <div class="tile" id="tile_v">
        <div class="tile-head"><span class="tk ver">VERIFIER</span><span class="t-sub" id="v_meta">0% CUDA</span></div>
        <div class="ver-badge" id="v_badge">STANDBY</div>
        <div class="t-sub" id="v_sub">Compiler + Tests</div>
      </div>
    </div>
  </div>
</header>

<div class="notice" id="notice"></div>

<main id="feed">
  <div class="empty-state" id="empty">
    <div class="empty-title">NEURAL BRIDGE READY · TWO HEMISPHERES CO-RESIDENT</div>
    <div class="empty-sub">Left Hemisphere architects blueprints &amp; audits invariants. Right Hemisphere synthesizes code &amp; passes the compiler verifier across Drift Sync rounds.</div>
    <div class="chips">
      <button type="button" class="chip" data-q="Write a lock-free SPSC ring buffer in C++17 with wrap-around unit tests.">C++17 SPSC Ring Buffer</button>
      <button type="button" class="chip" data-q="Implement a Rust LRU cache with O(1) get/put and comprehensive unit tests.">Rust O(1) LRU Cache</button>
      <button type="button" class="chip" data-q="Build a Python async token-bucket rate limiter with deterministic tests.">Python Rate Limiter</button>
    </div>
  </div>
</main>

<div class="composer-wrap">
  <form class="composer" id="form">
    <textarea id="prompt" rows="1" placeholder="Send architecture or coding task to ONI DRIFT..."></textarea>
    <button type="submit" class="send-btn" id="send_btn">DRIFT</button>
    <button type="button" class="stop-btn" id="stop_btn">STOP</button>
  </form>
</div>

<script>
(function(){
  const $ = id => document.getElementById(id);
  const feed = $('feed'), emptyEl = $('empty'), form = $('form'), promptEl = $('prompt');
  const sendBtn = $('send_btn'), stopBtn = $('stop_btn'), newBtn = $('new_btn'), roundsBtn = $('rounds_btn');
  const sdot = $('sdot'), vramPill = $('vram_pill'), noticeEl = $('notice');
  const tileL = $('tile_l'), tileR = $('tile_r'), tileP = $('tile_p');
  const lMod = $('l_mod'), lVram = $('l_vram'), lTps = $('l_tps');
  const rMod = $('r_mod'), rVram = $('r_vram'), rTps = $('r_tps');
  const pBadge = $('p_badge'), pRound = $('p_round'), pRail = $('p_rail').children;
  const vBadge = $('v_badge'), vSub = $('v_sub'), vMeta = $('v_meta');

  let curMode = localStorage.getItem('oni_drift_mode') || 'full';
  let maxRounds = parseInt(localStorage.getItem('oni_drift_rounds') || '3', 10);
  if (isNaN(maxRounds) || maxRounds < 1 || maxRounds > 5) maxRounds = 3;
  let running = false;
  let pollTimer = null;
  let pollFails = 0;
  let activeTurn = null;
  let healthInfo = null;

  function setNotice(msg, isErr){
    if (!msg) { noticeEl.className = 'notice'; noticeEl.textContent = ''; return; }
    noticeEl.className = 'notice show' + (isErr ? ' err' : '');
    noticeEl.textContent = msg;
  }

  function syncModeUI(){
    document.querySelectorAll('#mode_seg .mbtn').forEach(b => {
      b.classList.toggle('on', b.dataset.mode === curMode);
    });
    roundsBtn.textContent = 'Rounds: ' + maxRounds;
    pRound.textContent = 'R0/' + maxRounds;
  }
  syncModeUI();

  $('mode_seg').addEventListener('click', e => {
    const b = e.target.closest('.mbtn');
    if (!b) return;
    curMode = b.dataset.mode;
    localStorage.setItem('oni_drift_mode', curMode);
    syncModeUI();
  });

  roundsBtn.addEventListener('click', () => {
    const seq = [1, 2, 3, 5];
    const idx = seq.indexOf(maxRounds);
    maxRounds = seq[(idx + 1) % seq.length];
    localStorage.setItem('oni_drift_rounds', String(maxRounds));
    syncModeUI();
  });

  document.querySelectorAll('.chip').forEach(c => {
    c.addEventListener('click', () => {
      promptEl.value = c.dataset.q || '';
      autoGrow();
      promptEl.focus();
    });
  });

  function autoGrow(){
    promptEl.style.height = 'auto';
    promptEl.style.height = Math.min(140, Math.max(44, promptEl.scrollHeight)) + 'px';
  }
  promptEl.addEventListener('input', autoGrow);
  promptEl.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      if (window.innerWidth > 700) {
        e.preventDefault();
        form.requestSubmit();
      }
    }
  });

  async function safeFetchJson(url, opts){
    try {
      const res = await fetch(url, opts);
      const raw = await res.text();
      if (!raw) {
        return { ok: false, status: res.status, error: 'Server returned an empty response (HTTP ' + res.status + ').' };
      }
      try {
        const data = JSON.parse(raw);
        if (!res.ok) {
          return { ok: false, status: res.status, data, error: (data && data.error) ? data.error : ('Server error HTTP ' + res.status) };
        }
        return { ok: true, status: res.status, data };
      } catch (_) {
        return { ok: false, status: res.status, error: 'Server is restarting or sent a non-JSON reply (HTTP ' + res.status + ').' };
      }
    } catch (_) {
      return { ok: false, status: 0, error: 'Connection to ONI DRIFT server interrupted.' };
    }
  }

  function iosFallbackCopy(txt){
    const ta = document.createElement('textarea');
    ta.value = txt;
    ta.setAttribute('readonly', '');
    ta.contentEditable = 'true';
    ta.style.position = 'fixed';
    ta.style.top = '0';
    ta.style.left = '-9999px';
    ta.style.fontSize = '16px';
    document.body.appendChild(ta);
    const prevSel = document.getSelection();
    const prevRange = (prevSel && prevSel.rangeCount > 0) ? prevSel.getRangeAt(0) : null;
    ta.focus();
    ta.select();
    try { ta.setSelectionRange(0, txt.length); } catch (_) {}
    let copied = false;
    try { copied = document.execCommand('copy'); } catch (_) {}
    document.body.removeChild(ta);
    if (prevRange && prevSel) {
      try { prevSel.removeAllRanges(); prevSel.addRange(prevRange); } catch (_) {}
    }
    return copied;
  }

  function copyWithFeedback(txt, btn, label){
    if (!txt) return;
    const flash = () => {
      btn.textContent = 'Copied ✓';
      btn.classList.add('ok');
      setTimeout(() => { btn.textContent = label; btn.classList.remove('ok'); }, 1500);
    };
    if (navigator.clipboard && window.isSecureContext && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(flash).catch(() => { if (iosFallbackCopy(txt)) flash(); });
    } else {
      if (iosFallbackCopy(txt)) flash();
    }
  }

  function extractCodeBlocks(txt){
    if (!txt) return '';
    const blocks = [];
    const re = /```[^\n]*\n([\s\S]*?)```/g;
    let m;
    while ((m = re.exec(txt)) !== null) {
      blocks.push(m[1].replace(/\s+$/, ''));
    }
    return blocks.join('\n\n');
  }

  function renderFormattedOutput(container, text){
    container.innerHTML = '';
    if (!text) {
      const sp = document.createElement('div');
      sp.className = 'placeholder';
      sp.textContent = 'Awaiting Right Hemisphere synthesis...';
      container.appendChild(sp);
      return;
    }
    const re = /```([^\n]*)\n([\s\S]*?)```/g;
    let last = 0, m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) {
        const before = text.slice(last, m.index).trim();
        if (before) {
          const p = document.createElement('div');
          p.className = 'txt-seg';
          p.textContent = before;
          container.appendChild(p);
        }
      }
      const lang = (m[1] || 'code').trim() || 'code';
      const code = m[2].replace(/\n$/, '');
      const card = document.createElement('div');
      card.className = 'code-card';
      const hdr = document.createElement('div');
      hdr.className = 'code-card-hdr';
      const lbl = document.createElement('span');
      lbl.textContent = lang;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'cbtn sec';
      b.textContent = 'Copy';
      b.addEventListener('click', () => copyWithFeedback(code, b, 'Copy'));
      hdr.appendChild(lbl);
      hdr.appendChild(b);
      const pre = document.createElement('pre');
      const codeEl = document.createElement('code');
      codeEl.textContent = code;
      pre.appendChild(codeEl);
      card.appendChild(hdr);
      card.appendChild(pre);
      container.appendChild(card);
      last = re.lastIndex;
    }
    if (last < text.length) {
      const tail = text.slice(last);
      if (tail.trim()) {
        const p = document.createElement('div');
        p.className = 'txt-seg';
        p.textContent = tail.replace(/^\n+/, '');
        container.appendChild(p);
      }
    }
  }

  function formatPhaseDisplay(phase, round, maxR){
    const p = String(phase || 'idle').toLowerCase();
    if (p === 'blueprint') return { label: 'BLUEPRINT', cls: 'bp', step: 0, cur: 'cur-l' };
    if (p === 'synthesis') return { label: 'SYNTHESIS', cls: 'syn', step: 1, cur: 'cur-r' };
    if (p === 'verify')    return { label: 'COMPILER', cls: 'ver', step: 2, cur: 'cur-s' };
    if (p === 'audit')     return { label: 'AUDIT', cls: 'aud', step: 3, cur: 'cur-l' };
    if (p === 'drift_sync' || p === 'driftsync' || p === 'sync') {
      const r = Math.max(1, round || 1);
      return { label: 'DRIFT SYNC R' + r + (maxR ? '/' + maxR : ''), cls: 'sync', step: 4, cur: 'cur-s' };
    }
    if (p === 'complete')  return { label: 'VERIFIED', cls: 'ok', step: 5, cur: '' };
    if (p === 'cancelled') return { label: 'STOPPED', cls: 'err', step: -1, cur: '' };
    if (p === 'error')     return { label: 'ERROR', cls: 'err', step: -1, cur: '' };
    return { label: 'IDLE', cls: '', step: -1, cur: '' };
  }

  function updateHudFromPoll(d){
    const ph = String(d.phase || 'idle').toLowerCase();
    const hemi = String(d.active_hemisphere || '').toLowerCase();
    const round = d.round || 0;
    const mRounds = d.max_rounds || maxRounds;
    const info = formatPhaseDisplay(ph, round, mRounds);

    pBadge.textContent = (ph === 'complete' && d.compiled_ok === false && d.verify_badge) ? 'COMPLETE' : info.label;
    pBadge.className = 'phase-pill ' + info.cls;
    pRound.textContent = 'R' + round + '/' + mRounds;

    for (let i = 0; i < pRail.length; ++i) {
      pRail[i].className = '';
      if (info.step === 5) pRail[i].className = 'done';
      else if (info.step >= 0 && i < info.step) pRail[i].className = 'done';
      else if (info.step === i && info.cur) pRail[i].className = info.cur;
    }

    tileL.classList.toggle('active-left', !!d.running && hemi === 'left');
    tileR.classList.toggle('active-right', !!d.running && hemi === 'right');
    tileP.classList.toggle('active-sync', !!d.running && (ph === 'verify' || ph === 'drift_sync' || ph === 'driftsync'));

    if (d.running) {
      if (hemi === 'left') sdot.className = 'sdot left';
      else if (hemi === 'right') sdot.className = 'sdot right';
      else sdot.className = 'sdot sync';
    } else if (ph === 'error') {
      sdot.className = 'sdot err';
    } else {
      sdot.className = 'sdot';
    }

    if (d.left_tps > 0) lTps.textContent = d.left_tps.toFixed(1) + ' tok/s';
    if (d.right_tps > 0) rTps.textContent = d.right_tps.toFixed(1) + ' tok/s';

    if (d.verify_badge) {
      vBadge.textContent = d.verify_badge;
      if (d.compiled_ok && d.tests_ok) vBadge.className = 'ver-badge pass';
      else if (d.running || ph === 'verify') vBadge.className = 'ver-badge warn';
      else vBadge.className = 'ver-badge fail';
      if (d.tests_passed > 0 || d.tests_failed > 0) {
        vSub.textContent = d.tests_passed + ' pass · ' + d.tests_failed + ' fail';
      } else {
        vSub.textContent = d.compiled_ok ? 'Build OK' : 'Compiler Gate';
      }
    } else if (d.running && ph === 'verify') {
      vBadge.textContent = 'COMPILING & TESTING...';
      vBadge.className = 'ver-badge warn';
      vSub.textContent = 'Running sandbox';
    } else if (!d.running && ph === 'idle') {
      vBadge.textContent = 'STANDBY';
      vBadge.className = 'ver-badge';
      vSub.textContent = 'Compiler + Tests';
    }
  }

  function createAssistantTurn(){
    if (emptyEl) emptyEl.style.display = 'none';
    const wrap = document.createElement('div');
    wrap.className = 'msg asst';

    const bar = document.createElement('div');
    bar.className = 'turn-bar';
    const tLeft = document.createElement('div');
    tLeft.className = 'turn-left';
    const phaseTag = document.createElement('span');
    phaseTag.className = 'phase-pill bp';
    phaseTag.textContent = 'STARTING';
    const hemiTag = document.createElement('span');
    hemiTag.className = 'hemi-tag';
    hemiTag.textContent = 'NEURAL PIPE';
    tLeft.appendChild(phaseTag);
    tLeft.appendChild(hemiTag);
    const tTime = document.createElement('span');
    tTime.textContent = '0.0s';
    bar.appendChild(tLeft);
    bar.appendChild(tTime);

    const drawer = document.createElement('details');
    drawer.className = 'left-drawer';
    const sum = document.createElement('summary');
    const sumLeft = document.createElement('span');
    sumLeft.innerHTML = '<span class="l-arrow">▸</span>Left Hemisphere · Blueprint &amp; Audit';
    const sumMeta = document.createElement('span');
    sumMeta.className = 'l-meta';
    sumMeta.textContent = 'waiting';
    sum.appendChild(sumLeft);
    sum.appendChild(sumMeta);
    const lContent = document.createElement('div');
    lContent.className = 'left-content';
    const bpWrap = document.createElement('div');
    const bpLbl = document.createElement('div');
    bpLbl.className = 'l-sec-lbl';
    bpLbl.textContent = 'Blueprint / Reasoning Stream';
    const bpPre = document.createElement('pre');
    bpPre.className = 'l-pre';
    bpPre.textContent = 'Pending Left Hemisphere blueprint...';
    bpWrap.appendChild(bpLbl);
    bpWrap.appendChild(bpPre);

    const audWrap = document.createElement('div');
    audWrap.style.display = 'none';
    const audLbl = document.createElement('div');
    audLbl.className = 'l-sec-lbl';
    audLbl.textContent = 'Left Hemisphere Audit Notes';
    const audPre = document.createElement('pre');
    audPre.className = 'l-pre';
    audWrap.appendChild(audLbl);
    audWrap.appendChild(audPre);

    const lBtnRow = document.createElement('div');
    lBtnRow.className = 'btn-grp';
    const copyLeftBtn = document.createElement('button');
    copyLeftBtn.type = 'button';
    copyLeftBtn.className = 'cbtn sec';
    copyLeftBtn.textContent = 'Copy Left';
    lBtnRow.appendChild(copyLeftBtn);

    lContent.appendChild(bpWrap);
    lContent.appendChild(audWrap);
    lContent.appendChild(lBtnRow);
    drawer.appendChild(sum);
    drawer.appendChild(lContent);

    const rPanel = document.createElement('div');
    rPanel.className = 'right-panel';
    const rHdr = document.createElement('div');
    rHdr.className = 'right-hdr';
    const rTitle = document.createElement('div');
    rTitle.className = 'right-title';
    rTitle.textContent = 'Right Hemisphere · Synthesized Code';
    const btnGrp = document.createElement('div');
    btnGrp.className = 'btn-grp';
    const copyCodeBtn = document.createElement('button');
    copyCodeBtn.type = 'button';
    copyCodeBtn.className = 'cbtn sec';
    copyCodeBtn.textContent = 'Copy Code';
    copyCodeBtn.style.display = 'none';
    const copyAllBtn = document.createElement('button');
    copyAllBtn.type = 'button';
    copyAllBtn.className = 'cbtn';
    copyAllBtn.textContent = 'Copy';
    btnGrp.appendChild(copyCodeBtn);
    btnGrp.appendChild(copyAllBtn);
    rHdr.appendChild(rTitle);
    rHdr.appendChild(btnGrp);

    const flow = document.createElement('div');
    flow.className = 'code-flow';
    flow.innerHTML = '<div class="placeholder">Initializing dual-hemisphere drift...</div>';
    rPanel.appendChild(rHdr);
    rPanel.appendChild(flow);

    const verStrip = document.createElement('div');
    verStrip.className = 'ver-strip';
    const verTop = document.createElement('div');
    verTop.className = 'ver-top';
    const verTxt = document.createElement('span');
    const verTests = document.createElement('span');
    verTop.appendChild(verTxt);
    verTop.appendChild(verTests);
    const verErr = document.createElement('div');
    verErr.className = 'ver-err';
    verErr.style.display = 'none';
    verStrip.appendChild(verTop);
    verStrip.appendChild(verErr);

    const foot = document.createElement('div');
    foot.className = 'turn-foot';
    const metrics = document.createElement('div');
    metrics.className = 'tf-metrics';
    metrics.innerHTML = '<span class="tf-l">L: —</span><span class="tf-r">R: —</span><span class="tf-s">Sync: R0</span>';
    const wallSpan = document.createElement('span');
    wallSpan.textContent = '0.0s';
    foot.appendChild(metrics);
    foot.appendChild(wallSpan);

    wrap.appendChild(bar);
    wrap.appendChild(drawer);
    wrap.appendChild(rPanel);
    wrap.appendChild(verStrip);
    wrap.appendChild(foot);
    feed.appendChild(wrap);
    feed.scrollTop = feed.scrollHeight;

    const turn = {
      wrap, phaseTag, hemiTag, tTime, drawer, sumMeta, bpPre, audWrap, audPre,
      flow, verStrip, verTxt, verTests, verErr, metrics, wallSpan,
      copyAllBtn, copyCodeBtn, copyLeftBtn,
      lastRightSig: '', lastLeftSig: '', rawAnswer: '', rawCode: '', rawLeft: ''
    };
    copyAllBtn.addEventListener('click', () => copyWithFeedback(turn.rawAnswer, copyAllBtn, 'Copy'));
    copyCodeBtn.addEventListener('click', () => copyWithFeedback(turn.rawCode, copyCodeBtn, 'Copy Code'));
    copyLeftBtn.addEventListener('click', () => copyWithFeedback(turn.rawLeft, copyLeftBtn, 'Copy Left'));
    return turn;
  }

  function updateTurnFromPoll(turn, d){
    const ph = String(d.phase || 'idle').toLowerCase();
    const hemi = String(d.active_hemisphere || '').toLowerCase();
    const info = formatPhaseDisplay(ph, d.round || 0, d.max_rounds || maxRounds);
    turn.phaseTag.textContent = (ph === 'complete' && d.compiled_ok === false) ? 'COMPLETE' : info.label;
    turn.phaseTag.className = 'phase-pill ' + info.cls;

    if (d.running) {
      if (hemi === 'left') { turn.hemiTag.textContent = 'LEFT ACTIVE'; turn.hemiTag.className = 'hemi-tag left'; }
      else if (hemi === 'right') { turn.hemiTag.textContent = 'RIGHT ACTIVE'; turn.hemiTag.className = 'hemi-tag right'; }
      else { turn.hemiTag.textContent = 'DRIFT SYNC'; turn.hemiTag.className = 'hemi-tag sync'; }
    } else {
      turn.hemiTag.textContent = curMode.toUpperCase() + ' · R' + (d.round || 0);
      turn.hemiTag.className = 'hemi-tag';
    }

    const sec = ((d.wall_ms || 0) / 1000).toFixed(1) + 's';
    turn.tTime.textContent = sec;
    turn.wallSpan.textContent = sec;

    // Left Hemisphere drawer
    const bpText = d.blueprint_text || d.left_text || '';
    const audText = d.audit_notes || '';
    const leftSig = bpText.length + ':' + audText.length + ':' + (bpText.slice(-32));
    if (leftSig !== turn.lastLeftSig) {
      turn.lastLeftSig = leftSig;
      if (bpText) {
        turn.bpPre.textContent = bpText;
      }
      if (audText) {
        turn.audWrap.style.display = 'block';
        turn.audPre.textContent = audText;
      } else {
        turn.audWrap.style.display = 'none';
      }
      turn.rawLeft = bpText + (audText ? ('\n\n--- AUDIT NOTES ---\n' + audText) : '');
      const chars = bpText.length + audText.length;
      turn.sumMeta.textContent = chars > 0 ? (chars + ' chars' + (audText ? ' · audited' : '')) : 'waiting';
    }

    // Right Hemisphere main panel
    const mainText = (d.done && d.final_answer) ? d.final_answer : (d.right_text || d.final_answer || '');
    const rightSig = (d.done ? 'D:' : 'S:') + mainText.length + ':' + mainText.slice(-40);
    if (rightSig !== turn.lastRightSig) {
      turn.lastRightSig = rightSig;
      turn.rawAnswer = mainText;
      turn.rawCode = extractCodeBlocks(mainText);
      turn.copyCodeBtn.style.display = turn.rawCode ? 'inline-block' : 'none';
      const nearBottom = (feed.scrollHeight - feed.scrollTop - feed.clientHeight) < 120;
      if (d.done) {
        renderFormattedOutput(turn.flow, mainText);
      } else if (mainText) {
        turn.flow.innerHTML = '';
        const seg = document.createElement('div');
        seg.className = 'txt-seg';
        seg.textContent = mainText;
        turn.flow.appendChild(seg);
      } else if (ph === 'blueprint') {
        turn.flow.innerHTML = '<div class="placeholder">Left Hemisphere crafting architecture blueprint...</div>';
      }
      if (nearBottom) feed.scrollTop = feed.scrollHeight;
    }

    // Verification strip
    if (d.verify_badge || d.error || (d.done && (d.tests_passed > 0 || d.tests_failed > 0))) {
      turn.verStrip.style.display = 'block';
      let cls = 'warn';
      if (d.compiled_ok && d.tests_ok) cls = 'pass';
      else if (d.done && (!d.compiled_ok || !d.tests_ok || d.error)) cls = 'fail';
      turn.verStrip.className = 'ver-strip show ' + cls;
      turn.verTxt.textContent = d.verify_badge || (d.compiled_ok ? 'VERIFIED' : 'VERIFICATION');
      if (d.tests_passed > 0 || d.tests_failed > 0) {
        turn.verTests.textContent = d.tests_passed + '/' + (d.tests_passed + d.tests_failed) + ' PASS';
      } else {
        turn.verTests.textContent = d.compiled_ok ? 'COMPILE PASS' : (d.running ? 'RUNNING' : 'CHECK');
      }
      if (d.error) {
        turn.verErr.style.display = 'block';
        turn.verErr.textContent = d.error;
      } else {
        turn.verErr.style.display = 'none';
      }
    }

    const lStr = d.left_tps > 0 ? d.left_tps.toFixed(1) + ' tok/s' : '—';
    const rStr = d.right_tps > 0 ? d.right_tps.toFixed(1) + ' tok/s' : '—';
    turn.metrics.innerHTML =
      '<span class="tf-l">L: ' + lStr + '</span>' +
      '<span class="tf-r">R: ' + rStr + '</span>' +
      '<span class="tf-s">Sync: R' + (d.round || 0) + '/' + (d.max_rounds || maxRounds) + '</span>';
  }

  function setRunningUI(on){
    running = on;
    sendBtn.style.display = on ? 'none' : 'inline-block';
    stopBtn.style.display = on ? 'inline-block' : 'none';
    sendBtn.disabled = on;
  }

  function stopPolling(){
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  }

  async function pollOnce(){
    const r = await safeFetchJson('/api/drift/poll', { cache: 'no-store' });
    if (!r.ok) {
      pollFails++;
      if (pollFails >= 3) {
        sdot.className = 'sdot err';
        setNotice('Connection interrupted — waiting for ONI DRIFT server to respond...', false);
      }
      if (pollFails >= 20) {
        stopPolling();
        setRunningUI(false);
        setNotice('Lost connection to ONI DRIFT server. Refresh or send again once the server is back.', true);
      }
      return;
    }
    pollFails = 0;
    setNotice('', false);
    const d = r.data || {};
    updateHudFromPoll(d);
    if (activeTurn) updateTurnFromPoll(activeTurn, d);
    if (d.done || !d.running) {
      stopPolling();
      setRunningUI(false);
      fetchHealth();
    }
  }

  async function startDrift(text){
    const q = text.trim();
    if (!q || running) return;
    setNotice('', false);
    if (emptyEl) emptyEl.style.display = 'none';

    const u = document.createElement('div');
    u.className = 'msg user';
    u.textContent = q;
    feed.appendChild(u);

    activeTurn = createAssistantTurn();
    setRunningUI(true);
    pollFails = 0;

    const r = await safeFetchJson('/api/drift/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: q, mode: curMode, max_sync_rounds: maxRounds })
    });
    if (!r.ok || !r.data || !r.data.ok) {
      setRunningUI(false);
      const errMsg = (r.data && r.data.error) || r.error || 'Could not start ONI DRIFT job.';
      setNotice(errMsg, true);
      activeTurn.phaseTag.textContent = 'ERROR';
      activeTurn.phaseTag.className = 'phase-pill err';
      activeTurn.flow.innerHTML = '<div class="placeholder">' + errMsg.replace(/[<>&]/g, c => ({'<':'&lt;','>':'&gt;','&':'&amp;'}[c])) + '</div>';
      return;
    }
    stopPolling();
    pollTimer = setInterval(pollOnce, 250);
    pollOnce();
  }

  form.addEventListener('submit', e => {
    e.preventDefault();
    const val = promptEl.value;
    if (!val.trim() || running) return;
    promptEl.value = '';
    autoGrow();
    startDrift(val);
  });

  stopBtn.addEventListener('click', async () => {
    stopBtn.disabled = true;
    await safeFetchJson('/api/drift/stop', { method: 'POST' });
    setTimeout(() => { stopBtn.disabled = false; }, 500);
  });

  newBtn.addEventListener('click', async () => {
    stopPolling();
    setRunningUI(false);
    setNotice('', false);
    const r = await safeFetchJson('/api/drift/reset', { method: 'POST' });
    if (!r.ok) {
      setNotice(r.error || 'Could not reset engine state.', true);
    }
    activeTurn = null;
    feed.innerHTML = '';
    if (emptyEl) {
      emptyEl.style.display = 'block';
      feed.appendChild(emptyEl);
    }
    updateHudFromPoll({ running: false, phase: 'idle', round: 0, max_rounds: maxRounds, left_tps: 0, right_tps: 0 });
    lTps.textContent = '— tok/s';
    rTps.textContent = '— tok/s';
    fetchHealth();
  });

  async function fetchHealth(){
    const r = await safeFetchJson('/health', { cache: 'no-store' });
    if (!r.ok || !r.data) {
      if (!running) sdot.className = 'sdot err';
      return;
    }
    healthInfo = r.data;
    if (!running) sdot.className = 'sdot';
    const lm = r.data.left_model || 'Left Hemisphere';
    const rm = r.data.right_model || 'Right Hemisphere';
    const lv = Number(r.data.left_vram_gib || 0);
    const rv = Number(r.data.right_vram_gib || 0);
    const hv = Number(r.data.hw_vram_gib || 0);
    lMod.textContent = lm; lMod.title = lm;
    rMod.textContent = rm; rMod.title = rm;
    lVram.textContent = lv.toFixed(2) + ' GiB VRAM';
    rVram.textContent = rv.toFixed(2) + ' GiB VRAM';
    vramPill.textContent = 'Left ' + lv.toFixed(2) + ' + Right ' + rv.toFixed(2) + ' / ' + (hv > 0 ? hv.toFixed(2) : (lv + rv).toFixed(2)) + ' GiB';
    vMeta.textContent = (r.data.cuda_pct === 0 ? '0% CUDA · ' : '') + (r.data.max_ctx || 16384) + ' ctx';
  }

  fetchHealth();
  setInterval(() => { if (!running) fetchHealth(); }, 15000);
})();
</script>
</body>
</html>
)HTML";

} // namespace drift

using drift::ONI_DRIFT_UI_HTML;

} // namespace orochi
