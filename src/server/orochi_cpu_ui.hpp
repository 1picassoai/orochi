#pragma once
// orochi_cpu_ui.hpp - Embeddable Mobile-First Testing Web UI for OROCHI-CPU
// Served on GET / by the orochi-cpu server.
// Aesthetic: Pure Obsidian (#050507), Brushed Titanium borders, Sculpted Crimson (#e11d48),
//            Calm Emerald (#10b981) strictly on live online status dot.
// Security:  Zero innerHTML/outerHTML/insertAdjacentHTML/document.write (strict createElement + textContent).

inline constexpr const char* OROCHI_CPU_UI_HTML = R"OROCHI_CPU_UI(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#050507">
<title>OROCHI-CPU | Pure CPU MoE Inference</title>
<link rel="icon" href="data:,">
<style>
:root{
  --bg:#050507;
  --surface:#0b0c10;
  --surface-2:#11131a;
  --surface-code:#07080b;
  --border:#232733;
  --border-hi:#343b4d;
  --border-focus:#525c75;
  --ink:#f4f6fa;
  --ink-2:#c4ccd9;
  --ink-muted:#828b9c;
  --crimson:#e11d48;
  --crimson-hover:#be123c;
  --crimson-bg:#1c0a10;
  --crimson-border:#6e1529;
  --emerald:#10b981;
  --font-sans:-apple-system,BlinkMacSystemFont,"SF Pro Text","Inter","Segoe UI",system-ui,sans-serif;
  --font-mono:ui-monospace,"SF Mono","JetBrains Mono",Menlo,Consolas,monospace;
}
*,*::before,*::after{box-sizing:border-box}
html,body{
  margin:0;
  padding:0;
  width:100%;
  max-width:100vw;
  height:100dvh;
  overflow:hidden;
  background:var(--bg);
  color:var(--ink);
  font-family:var(--font-sans);
  font-size:14px;
  line-height:1.5;
  -webkit-font-smoothing:antialiased;
}
body{
  display:flex;
  flex-direction:column;
}
button,input,textarea,select{
  font-family:inherit;
  color:inherit;
}
button{cursor:pointer}
.app-header{
  flex-shrink:0;
  width:100%;
  background:var(--surface);
  border-bottom:1px solid var(--border);
  padding:max(10px,env(safe-area-inset-top)) 12px 10px;
}
.header-inner{
  width:100%;
  max-width:1120px;
  margin:0 auto;
  display:flex;
  flex-direction:column;
  gap:8px;
}
.brand-row{
  display:flex;
  align-items:center;
  justify-content:space-between;
  flex-wrap:wrap;
  gap:6px 8px;
  width:100%;
  min-width:0;
}
.brand-title-line{
  display:flex;
  align-items:center;
  gap:8px;
  min-width:0;
  flex:1 1 200px;
  max-width:100%;
}
.status-dot{
  width:8px;
  height:8px;
  border-radius:50%;
  background:var(--crimson);
  flex-shrink:0;
}
.status-dot.online{
  background:var(--emerald);
}
.brand-name{
  font-family:var(--font-mono);
  font-size:14px;
  font-weight:800;
  letter-spacing:0.12em;
  color:var(--ink);
  white-space:nowrap;
  flex-shrink:0;
}
.model-pill{
  font-family:var(--font-mono);
  font-size:10.5px;
  font-weight:600;
  color:var(--ink-2);
  background:var(--bg);
  border:1px solid var(--border);
  border-radius:5px;
  padding:2px 7px;
  white-space:nowrap;
  overflow:hidden;
  text-overflow:ellipsis;
  min-width:0;
  max-width:100%;
}
.header-actions{
  display:flex;
  align-items:center;
  justify-content:flex-end;
  flex-wrap:wrap;
  gap:5px;
  flex:0 1 auto;
  min-width:0;
  max-width:100%;
}
.btn-metal{
  background:var(--surface-2);
  color:var(--ink-2);
  border:1px solid var(--border-hi);
  border-radius:6px;
  padding:4px 8px;
  font-family:var(--font-mono);
  font-size:11px;
  font-weight:600;
  white-space:nowrap;
  flex-shrink:0;
}
.btn-metal:hover{
  border-color:var(--border-focus);
  color:var(--ink);
}
.btn-metal.active{
  background:var(--crimson-bg);
  border-color:var(--crimson);
  color:var(--ink);
}
.btn-metal:disabled{
  opacity:0.5;
  cursor:not-allowed;
}
.telemetry-strip{
  display:grid;
  grid-template-columns:repeat(3,minmax(0,1fr));
  gap:5px;
  width:100%;
}
.tele-cell{
  background:var(--bg);
  border:1px solid var(--border);
  border-top-color:var(--border-hi);
  border-radius:6px;
  padding:4px 7px;
  min-width:0;
  display:flex;
  flex-direction:column;
}
.tele-cell-wide{
  grid-column:span 2;
}
.tele-k{
  font-family:var(--font-mono);
  font-size:8.5px;
  text-transform:uppercase;
  letter-spacing:0.07em;
  color:var(--ink-muted);
  white-space:nowrap;
}
.tele-v{
  font-family:var(--font-mono);
  font-size:10.5px;
  font-weight:700;
  color:var(--ink);
  white-space:nowrap;
  overflow:hidden;
  text-overflow:ellipsis;
}
.tele-v.accent{
  color:var(--crimson);
}
.model-bar{
  display:flex;
  align-items:center;
  gap:6px;
  width:100%;
  min-width:0;
}
.model-bar[hidden]{
  display:none;
}
.model-label{
  font-family:var(--font-mono);
  font-size:10px;
  text-transform:uppercase;
  letter-spacing:0.07em;
  color:var(--ink-muted);
  flex-shrink:0;
}
.model-select{
  flex:1;
  min-width:0;
  background:var(--bg);
  color:var(--ink);
  border:1px solid var(--border-hi);
  border-radius:6px;
  padding:6px 8px;
  font-family:var(--font-mono);
  font-size:11.5px;
}
.model-select:focus{
  outline:none;
  border-color:var(--crimson);
}
.model-note{
  font-family:var(--font-mono);
  font-size:10.5px;
  color:var(--ink-muted);
  white-space:nowrap;
  overflow:hidden;
  text-overflow:ellipsis;
  max-width:160px;
}
.main-wrap{
  flex:1;
  min-height:0;
  width:100%;
  overflow-y:auto;
  overflow-x:hidden;
  padding:12px;
}
.chat-col{
  width:100%;
  max-width:920px;
  margin:0 auto;
  display:flex;
  flex-direction:column;
  gap:12px;
  min-width:0;
}
.welcome-panel{
  background:var(--surface);
  border:1px solid var(--border);
  border-top-color:var(--border-hi);
  border-radius:10px;
  padding:14px;
  display:flex;
  flex-direction:column;
  gap:10px;
}
.welcome-head{
  display:flex;
  align-items:baseline;
  justify-content:space-between;
  gap:8px;
  flex-wrap:wrap;
}
.welcome-title{
  font-family:var(--font-mono);
  font-size:12px;
  font-weight:700;
  letter-spacing:0.06em;
  text-transform:uppercase;
  color:var(--ink);
}
.welcome-sub{
  font-size:12px;
  color:var(--ink-muted);
}
.chip-grid{
  display:grid;
  grid-template-columns:repeat(2,minmax(0,1fr));
  gap:6px;
}
.prompt-chip{
  text-align:left;
  background:var(--bg);
  border:1px solid var(--border);
  border-radius:7px;
  padding:8px 10px;
  display:flex;
  flex-direction:column;
  gap:2px;
  min-width:0;
}
.prompt-chip:hover{
  border-color:var(--crimson);
  background:var(--crimson-bg);
}
.chip-title{
  font-family:var(--font-mono);
  font-size:11px;
  font-weight:700;
  color:var(--ink);
  white-space:nowrap;
  overflow:hidden;
  text-overflow:ellipsis;
}
.chip-desc{
  font-size:11px;
  color:var(--ink-muted);
  white-space:nowrap;
  overflow:hidden;
  text-overflow:ellipsis;
}
.msg{
  border-radius:9px;
  padding:11px 13px;
  min-width:0;
  max-width:100%;
  word-break:break-word;
  overflow-wrap:anywhere;
}
.msg-user{
  align-self:flex-end;
  max-width:90%;
  background:var(--surface-2);
  border:1px solid var(--border-hi);
  color:var(--ink);
  white-space:pre-wrap;
}
.msg-assistant{
  align-self:stretch;
  width:100%;
  background:var(--surface);
  border:1px solid var(--border);
  border-left:2px solid var(--crimson);
  display:flex;
  flex-direction:column;
  gap:8px;
}
.msg-meta{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:8px;
  font-family:var(--font-mono);
  font-size:10px;
  letter-spacing:0.06em;
  text-transform:uppercase;
  color:var(--ink-muted);
}
.msg-body{
  display:flex;
  flex-direction:column;
  gap:8px;
  min-width:0;
}
.msg-p{
  margin:0;
  color:var(--ink);
  white-space:pre-wrap;
  overflow-wrap:anywhere;
}
.inline-code{
  font-family:var(--font-mono);
  font-size:12.5px;
  background:var(--bg);
  border:1px solid var(--border);
  border-radius:4px;
  padding:1px 5px;
  color:var(--ink);
}
.think-details{
  background:var(--bg);
  border:1px solid var(--border);
  border-radius:6px;
}
.think-details summary{
  padding:6px 10px;
  font-family:var(--font-mono);
  font-size:11px;
  color:var(--ink-muted);
  cursor:pointer;
  user-select:none;
}
.think-content{
  padding:8px 10px;
  border-top:1px solid var(--border);
  font-family:var(--font-mono);
  font-size:11.5px;
  color:var(--ink-muted);
  white-space:pre-wrap;
  overflow-wrap:anywhere;
  max-height:220px;
  overflow-y:auto;
}
.code-card{
  width:100%;
  max-width:100%;
  background:var(--surface-code);
  border:1px solid var(--border-hi);
  border-radius:7px;
  overflow:hidden;
}
.code-head{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:8px;
  padding:6px 10px;
  background:var(--surface-2);
  border-bottom:1px solid var(--border);
}
.code-lang{
  font-family:var(--font-mono);
  font-size:10.5px;
  font-weight:700;
  text-transform:uppercase;
  letter-spacing:0.06em;
  color:var(--ink-2);
}
.copy-btn{
  background:var(--bg);
  color:var(--ink-2);
  border:1px solid var(--border-hi);
  border-radius:5px;
  padding:3px 9px;
  font-family:var(--font-mono);
  font-size:10.5px;
  font-weight:700;
  white-space:nowrap;
}
.copy-btn:hover{
  border-color:var(--crimson);
  color:var(--ink);
}
.copy-btn.copied{
  background:var(--crimson-bg);
  border-color:var(--crimson);
  color:var(--ink);
}
.code-pre{
  margin:0;
  padding:10px 12px;
  max-width:100%;
  overflow-x:auto;
  font-family:var(--font-mono);
  font-size:12px;
  line-height:1.5;
  color:var(--ink);
  tab-size:2;
}
.verify-strip{
  display:flex;
  flex-direction:column;
  gap:6px;
  padding:7px 10px;
  border-radius:6px;
  background:var(--bg);
  border:1px solid var(--border-hi);
  font-family:var(--font-mono);
  font-size:11px;
  font-weight:600;
  color:var(--ink-2);
  word-break:break-word;
}
.verify-head{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:8px;
  flex-wrap:wrap;
}
.verify-fix-btn{
  background:var(--crimson);
  color:#fff;
  border:none;
  border-radius:4px;
  padding:3px 9px;
  font-family:var(--font-mono);
  font-size:10.5px;
  font-weight:700;
  cursor:pointer;
  flex-shrink:0;
}
.verify-fix-btn:hover{opacity:0.9}
.verify-fix-btn:disabled{opacity:0.45;cursor:not-allowed}
.verify-issues{
  margin:0;
  padding-left:16px;
  font-size:10.5px;
  font-weight:400;
  color:var(--ink-2);
  line-height:1.45;
}
.verify-issues li{margin:2px 0;}
.verify-strip[hidden]{display:none}
.verify-strip.running{
  border-color:var(--border-focus);
  color:var(--ink-2);
}
.verify-strip.ok{
  border-color:var(--emerald);
  color:var(--emerald);
}
.verify-strip.warn{
  border-color:var(--crimson);
  background:var(--crimson-bg);
  color:var(--ink);
}
.msg-foot{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:8px;
  flex-wrap:wrap;
  padding-top:6px;
  border-top:1px solid var(--border);
  font-family:var(--font-mono);
  font-size:10.5px;
  color:var(--ink-muted);
}
.composer-dock{
  flex-shrink:0;
  width:100%;
  background:var(--surface);
  border-top:1px solid var(--border);
  padding:10px 12px max(10px,env(safe-area-inset-bottom));
}
.dock-inner{
  width:100%;
  max-width:920px;
  margin:0 auto;
  display:flex;
  flex-direction:column;
  gap:8px;
}
.composer-form{
  display:flex;
  align-items:flex-end;
  gap:8px;
  width:100%;
}
.composer-input{
  flex:1;
  min-width:0;
  background:var(--bg);
  color:var(--ink);
  border:1px solid var(--border-hi);
  border-radius:8px;
  padding:9px 11px;
  font-size:14px;
  line-height:1.4;
  resize:none;
  min-height:42px;
  max-height:132px;
}
.composer-input:focus{
  outline:none;
  border-color:var(--crimson);
}
.btn-send{
  background:var(--crimson);
  color:#ffffff;
  border:1px solid var(--crimson);
  border-radius:8px;
  height:42px;
  padding:0 15px;
  font-family:var(--font-mono);
  font-size:12px;
  font-weight:700;
  letter-spacing:0.05em;
  text-transform:uppercase;
  flex-shrink:0;
}
.btn-send:hover{
  background:var(--crimson-hover);
  border-color:var(--crimson-hover);
}
.btn-send:disabled{
  opacity:0.45;
  cursor:not-allowed;
}
.btn-stop{
  display:none;
  background:var(--crimson-bg);
  color:var(--ink);
  border:1px solid var(--crimson);
  border-radius:8px;
  height:42px;
  padding:0 13px;
  font-family:var(--font-mono);
  font-size:12px;
  font-weight:700;
  letter-spacing:0.05em;
  text-transform:uppercase;
  flex-shrink:0;
}
.btn-stop.show{
  display:inline-flex;
  align-items:center;
  justify-content:center;
}
.connect-bar{
  background:var(--bg);
  border:1px solid var(--border);
  border-radius:7px;
  padding:6px 8px;
  display:flex;
  flex-direction:column;
  gap:6px;
}
.connect-top{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:8px;
}
.connect-tabs{
  display:flex;
  align-items:center;
  gap:4px;
}
.tab-btn{
  background:var(--surface);
  color:var(--ink-muted);
  border:1px solid var(--border);
  border-radius:5px;
  padding:2px 8px;
  font-family:var(--font-mono);
  font-size:10.5px;
  font-weight:700;
}
.tab-btn.active{
  background:var(--crimson-bg);
  color:var(--ink);
  border-color:var(--crimson-border);
}
.connect-code{
  margin:0;
  padding:5px 7px;
  background:var(--surface-code);
  border:1px solid var(--border);
  border-radius:5px;
  font-family:var(--font-mono);
  font-size:11px;
  color:var(--ink-2);
  overflow-x:auto;
  white-space:pre;
  max-width:100%;
}
@media (min-width:640px){
  .telemetry-strip{
    grid-template-columns:repeat(5,minmax(0,1fr));
    gap:6px;
  }
  .tele-cell-wide{
    grid-column:auto;
  }
}
@media (min-width:768px){
  .app-header{padding:10px 20px}
  .tele-cell{padding:5px 10px}
  .tele-k{font-size:9px}
  .tele-v{font-size:12px}
  .chip-grid{
    grid-template-columns:repeat(4,minmax(0,1fr));
  }
  .main-wrap{padding:18px 20px}
  .composer-dock{padding:12px 20px}
}
</style>
</head>
<body>
<header class="app-header">
  <div class="header-inner">
    <div class="brand-row">
      <div class="brand-title-line">
        <span class="status-dot" id="onlineDot" title="Server status"></span>
        <span class="brand-name">OROCHI-CPU</span>
        <span class="model-pill" id="activeModelBadge">Loading... · 0 GB VRAM</span>
      </div>
      <div class="header-actions">
        <button class="btn-metal active" id="tempBtn" type="button" title="Toggle deterministic coding (0.0) vs creative chat (0.6)">Temp: 0.0 Code</button>
        <button class="btn-metal" id="thinkBtn" type="button" title="Toggle reasoning trace (&lt;think&gt;)">Think: Off</button>
        <button class="btn-metal" id="verifyBtn" type="button" hidden title="Optional local code compile and test check (enabled via --compile)">Compile: Off</button>
        <button class="btn-metal" id="clearBtn" type="button">Clear</button>
      </div>
    </div>

    <div class="telemetry-strip">
      <div class="tele-cell">
        <span class="tele-k">Speed</span>
        <span class="tele-v accent" id="statTps">0.0 tok/s</span>
      </div>
      <div class="tele-cell">
        <span class="tele-k">TTFT</span>
        <span class="tele-v" id="statTtft">--</span>
      </div>
      <div class="tele-cell">
        <span class="tele-k">Cores</span>
        <span class="tele-v" id="statCores">--</span>
      </div>
      <div class="tele-cell">
        <span class="tele-k">RAM</span>
        <span class="tele-v" id="statRam">--</span>
      </div>
      <div class="tele-cell tele-cell-wide">
        <span class="tele-k">Context</span>
        <span class="tele-v" id="statContext">0 / 256K</span>
      </div>
    </div>

    <div class="model-bar" id="modelBar" hidden>
      <span class="model-label">Model</span>
      <select class="model-select" id="modelSelect" aria-label="Active CPU Model"></select>
      <span class="model-note" id="modelNote"></span>
    </div>
  </div>
</header>

<main class="main-wrap" id="mainScroll">
  <div class="chat-col" id="chatCol">
    <section class="welcome-panel" id="welcomePanel">
      <div class="welcome-head">
        <span class="welcome-title">Developer Prompt Suite</span>
        <span class="welcome-sub">Tap any prompt to benchmark live CPU streaming</span>
      </div>
      <div class="chip-grid" id="chipGrid"></div>
    </section>
  </div>
</main>

<footer class="composer-dock">
  <div class="dock-inner">
    <form class="composer-form" id="chatForm">
      <textarea class="composer-input" id="promptInput" rows="1" placeholder="Ask OROCHI-CPU anything..."></textarea>
      <button class="btn-send" id="sendBtn" type="submit">Send</button>
      <button class="btn-stop" id="stopBtn" type="button">Stop</button>
    </form>

    <div class="connect-bar">
      <div class="connect-top">
        <div class="connect-tabs">
          <button class="tab-btn active" id="tabCurl" type="button">curl</button>
          <button class="tab-btn" id="tabClaude" type="button">Claude Code</button>
        </div>
        <button class="copy-btn" id="copyConnectBtn" type="button">Copy</button>
      </div>
      <pre class="connect-code" id="connectSnippet"></pre>
    </div>
  </div>
</footer>

<script>
(function(){
  'use strict';

  var PROMPTS = [
    {
      title: 'React Component',
      desc: 'Pricing toggle + a11y',
      prompt: 'Write a clean React + TypeScript pricing toggle component supporting Monthly and Annual billing with keyboard accessibility, memoized totals, and strict prop types.'
    },
    {
      title: 'TypeScript Generic Helper',
      desc: 'Typed API client + deepMerge',
      prompt: 'Write a strongly typed TypeScript utility module with a generic createApiClient(baseUrl, timeoutMs) wrapper using AbortController and a type-safe deepMerge helper.'
    },
    {
      title: 'Tailwind Responsive Nav',
      desc: 'Sticky header + mobile drawer',
      prompt: 'Create a responsive sticky navigation bar in React with Tailwind CSS classes that collapses into a mobile drawer menu, closes on Escape, and preserves focus management.'
    },
    {
      title: 'Node Express API',
      desc: 'REST router + Zod + errors',
      prompt: 'Write a production Node.js Express TypeScript REST router for /api/tasks with Zod request validation, in-memory token-bucket rate limiting middleware, and a centralized JSON error handler.'
    },
    {
      title: 'Python FastAPI',
      desc: 'Async CRUD + Pydantic v2',
      prompt: 'Write a Python FastAPI application with async SQLite CRUD endpoints, Pydantic v2 request/response schemas, dependency-injected DB sessions, and proper HTTP status codes.'
    },
    {
      title: 'PostgreSQL CTE',
      desc: 'Rolling revenue + top 5',
      prompt: 'Write a PostgreSQL query using CTEs and window functions to calculate 7-day rolling revenue per region, month-over-month growth percent, and the top 5 customers per region.'
    },
    {
      title: 'Next.js Server Action',
      desc: 'Form validation + revalidate',
      prompt: 'Implement a Next.js App Router Server Action in TypeScript for creating a project record with Zod form validation, typed field errors, optimistic UI state, and revalidatePath.'
    },
    {
      title: 'Bash / Docker Script',
      desc: 'Multi-stage build + deploy',
      prompt: 'Write a minimal multi-stage Dockerfile for a Node.js API and a strict set -euo pipefail Bash deployment script with container healthcheck verification and automatic rollback on failure.'
    }
  ];

  var DEFAULT_MODELS = [
    'Qwen3.5-35B-A3B',
    'Gemma-4-26B-A4B'
  ];

  var onlineDot = document.getElementById('onlineDot');
  var activeModelBadge = document.getElementById('activeModelBadge');
  var statTps = document.getElementById('statTps');
  var statTtft = document.getElementById('statTtft');
  var statCores = document.getElementById('statCores');
  var statRam = document.getElementById('statRam');
  var statContext = document.getElementById('statContext');
  var modelBar = document.getElementById('modelBar');
  var modelSelect = document.getElementById('modelSelect');
  var modelNote = document.getElementById('modelNote');
  var mainScroll = document.getElementById('mainScroll');
  var chatCol = document.getElementById('chatCol');
  var welcomePanel = document.getElementById('welcomePanel');
  var chipGrid = document.getElementById('chipGrid');
  var chatForm = document.getElementById('chatForm');
  var promptInput = document.getElementById('promptInput');
  var sendBtn = document.getElementById('sendBtn');
  var stopBtn = document.getElementById('stopBtn');
  var tempBtn = document.getElementById('tempBtn');
  var thinkBtn = document.getElementById('thinkBtn');
  var verifyBtn = document.getElementById('verifyBtn');
  var clearBtn = document.getElementById('clearBtn');
  var tabCurl = document.getElementById('tabCurl');
  var tabClaude = document.getElementById('tabClaude');
  var connectSnippet = document.getElementById('connectSnippet');
  var copyConnectBtn = document.getElementById('copyConnectBtn');

  var historyMsgs = [];
  var activeModel = '';
  var connectMode = 'curl';
  var isGenerating = false;
  var abortCtrl = null;
  var currentRequestId = '';
  var currentSessionId = 'sess-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 6);
  var slotsMax = 4;
  var slotsActive = 0;
  var currentCtxLimit = 262144;
  var lastRamGb = null;
  var lastCores = 0;
  var actorsHot = 0;
  var actorsWarm = 0;
  var evictionPolicy = 'fifo';
  var tempValue = 0.0;
  var thinkEnabled = false;
  var verifyEnabled = false;
  var verifyAvailable = true;
  var verifyUserTouched = false;

  function renderActiveModelPill(name){
    if (!activeModelBadge) return;
    var label = (typeof name === 'string' && name.length > 0) ? name : 'Loading...';
    activeModelBadge.textContent = label + ' · 0 GB VRAM';
    activeModelBadge.title = label + ' · 0 GB VRAM (Pure CPU)';
  }

  function renderRamLabel(){
    var ramPart = (lastRamGb !== null && lastRamGb >= 0) ? (lastRamGb.toFixed(1) + ' GB') : '--';
    if (statRam) {
      statRam.textContent = ramPart;
      statRam.title = 'Resident RAM: ' + ramPart;
    }
    if (statCores) {
      statCores.textContent = lastCores > 0 ? String(lastCores) : '--';
      statCores.title = lastCores > 0 ? ('Active CPU threads: ' + lastCores) : 'Active CPU threads';
    }
  }

  function renderModeButtons(){
    if (tempBtn) {
      tempBtn.textContent = tempValue <= 0.01 ? 'Temp: 0.0 Code' : 'Temp: 0.6 Chat';
      tempBtn.classList.toggle('active', tempValue <= 0.01);
    }
    if (thinkBtn) {
      thinkBtn.textContent = thinkEnabled ? 'Think: On' : 'Think: Off';
      thinkBtn.classList.toggle('active', thinkEnabled);
    }
    if (verifyBtn) {
      verifyBtn.hidden = !(verifyEnabled || (verifyAvailable && verifyUserTouched));
      verifyBtn.disabled = !verifyAvailable;
      verifyBtn.textContent = verifyEnabled ? 'Compile: On' : 'Compile: Off';
      verifyBtn.classList.toggle('active', verifyEnabled && verifyAvailable);
      verifyBtn.title = verifyAvailable
        ? 'Instant ~0.2s local compiler/test check dialing back exact errors (zero blocking)'
        : 'Compiler verification disabled (--no-verify)';
    }
  }

  function renderStateLabel(){
    if (!onlineDot) return;
    if (isGenerating) {
      onlineDot.title = 'Live · ' + Math.max(1, slotsActive) + '/' + slotsMax + ' slots';
    } else if (slotsActive > 0) {
      onlineDot.title = 'Active · ' + slotsActive + '/' + slotsMax + ' slots';
    } else {
      onlineDot.title = 'Ready · ' + slotsMax + ' slots';
    }
  }

  function clearChildren(el){
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function copyText(text, btn, idleLabel){
    function markCopied(){
      btn.textContent = 'Copied';
      btn.classList.add('copied');
      setTimeout(function(){
        btn.textContent = idleLabel;
        btn.classList.remove('copied');
      }, 1500);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(markCopied).catch(function(){
        fallbackCopy(text, markCopied);
      });
    } else {
      fallbackCopy(text, markCopied);
    }
  }

  function fallbackCopy(text, cb){
    var ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.left = '-9999px';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch (e) {}
    document.body.removeChild(ta);
    cb();
  }

  function updateConnectSnippet(){
    var origin = window.location.origin;
    if (!origin || origin === 'null') {
      origin = 'http://127.0.0.1:8080';
    }
    var m = activeModel || DEFAULT_MODELS[0];
    if (connectMode === 'claude') {
      connectSnippet.textContent =
        'ANTHROPIC_BASE_URL=' + origin + ' ANTHROPIC_API_KEY=orochi claude --model ' + m;
    } else {
      connectSnippet.textContent =
        'curl ' + origin + '/v1/chat/completions -H "Content-Type: application/json" ' +
        '-d \'{"model":"' + m + '","messages":[{"role":"user","content":"Hello"}],"stream":true}\'';
    }
  }

  tabCurl.addEventListener('click', function(){
    connectMode = 'curl';
    tabCurl.classList.add('active');
    tabClaude.classList.remove('active');
    updateConnectSnippet();
  });

  tabClaude.addEventListener('click', function(){
    connectMode = 'claude';
    tabClaude.classList.add('active');
    tabCurl.classList.remove('active');
    updateConnectSnippet();
  });

  copyConnectBtn.addEventListener('click', function(){
    copyText(connectSnippet.textContent || '', copyConnectBtn, 'Copy');
  });

  function renderChips(){
    clearChildren(chipGrid);
    for (var i = 0; i < PROMPTS.length; i++) {
      (function(item){
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'prompt-chip';

        var t = document.createElement('span');
        t.className = 'chip-title';
        t.textContent = item.title;

        var d = document.createElement('span');
        d.className = 'chip-desc';
        d.textContent = item.desc;

        btn.appendChild(t);
        btn.appendChild(d);
        btn.addEventListener('click', function(){
          if (isGenerating) return;
          submitPrompt(item.prompt);
        });
        chipGrid.appendChild(btn);
      })(PROMPTS[i]);
    }
  }

  function appendInlineText(container, text){
    var parts = text.split('`');
    for (var i = 0; i < parts.length; i++) {
      if (i % 2 === 1 && i < parts.length - 1) {
        var codeEl = document.createElement('code');
        codeEl.className = 'inline-code';
        codeEl.textContent = parts[i];
        container.appendChild(codeEl);
      } else if (parts[i].length > 0) {
        container.appendChild(document.createTextNode(parts[i]));
      }
    }
  }

  function parseFencedBlocks(raw){
    var segments = [];
    var text = raw || '';
    var idx = 0;
    var n = text.length;

    while (idx < n) {
      var fenceStart = text.indexOf('```', idx);
      if (fenceStart === -1) {
        segments.push({ type: 'text', content: text.slice(idx) });
        break;
      }
      if (fenceStart > idx) {
        segments.push({ type: 'text', content: text.slice(idx, fenceStart) });
      }
      var nl = text.indexOf('\n', fenceStart + 3);
      if (nl === -1) {
        segments.push({ type: 'code', lang: text.slice(fenceStart + 3).trim() || 'code', content: '' });
        break;
      }
      var lang = text.slice(fenceStart + 3, nl).trim() || 'code';
      var codeStart = nl + 1;
      var fenceEnd = text.indexOf('```', codeStart);
      if (fenceEnd === -1) {
        segments.push({ type: 'code', lang: lang, content: text.slice(codeStart) });
        break;
      }
      var codeBody = text.slice(codeStart, fenceEnd);
      if (codeBody.endsWith('\n')) {
        codeBody = codeBody.slice(0, -1);
      }
      segments.push({ type: 'code', lang: lang, content: codeBody });
      idx = fenceEnd + 3;
      if (idx < n && text[idx] === '\r') idx++;
      if (idx < n && text[idx] === '\n') idx++;
    }
    return segments;
  }

  function renderRichContent(bodyEl, rawText){
    clearChildren(bodyEl);
    var segments = parseFencedBlocks(rawText);
    for (var i = 0; i < segments.length; i++) {
      var seg = segments[i];
      if (seg.type === 'code') {
        var card = document.createElement('div');
        card.className = 'code-card';

        var head = document.createElement('div');
        head.className = 'code-head';

        var langSpan = document.createElement('span');
        langSpan.className = 'code-lang';
        langSpan.textContent = seg.lang;

        var copyBtn = document.createElement('button');
        copyBtn.type = 'button';
        copyBtn.className = 'copy-btn';
        copyBtn.textContent = 'Copy';
        (function(codeStr, btnRef){
          btnRef.addEventListener('click', function(){
            copyText(codeStr, btnRef, 'Copy');
          });
        })(seg.content, copyBtn);

        head.appendChild(langSpan);
        head.appendChild(copyBtn);

        var pre = document.createElement('pre');
        pre.className = 'code-pre';
        var code = document.createElement('code');
        code.textContent = seg.content;
        pre.appendChild(code);

        card.appendChild(head);
        card.appendChild(pre);
        bodyEl.appendChild(card);
      } else {
        var trimmed = seg.content;
        if (trimmed.length === 0) continue;
        var p = document.createElement('p');
        p.className = 'msg-p';
        appendInlineText(p, trimmed);
        bodyEl.appendChild(p);
      }
    }
  }

  function scrollToBottom(){
    mainScroll.scrollTop = mainScroll.scrollHeight;
  }

  function appendUserBubble(text){
    var div = document.createElement('div');
    div.className = 'msg msg-user';
    div.textContent = text;
    chatCol.appendChild(div);
    scrollToBottom();
  }

  function createAssistantBubble(){
    var wrap = document.createElement('div');
    wrap.className = 'msg msg-assistant';

    var meta = document.createElement('div');
    meta.className = 'msg-meta';
    var modelLabel = document.createElement('span');
    modelLabel.textContent = activeModel || 'OROCHI-CPU';
    var stateLabel = document.createElement('span');
    stateLabel.textContent = 'STREAMING';
    meta.appendChild(modelLabel);
    meta.appendChild(stateLabel);

    var thinkDetails = document.createElement('details');
    thinkDetails.className = 'think-details';
    thinkDetails.hidden = true;
    var thinkSummary = document.createElement('summary');
    thinkSummary.textContent = 'Reasoning trace';
    var thinkBody = document.createElement('div');
    thinkBody.className = 'think-content';
    thinkDetails.appendChild(thinkSummary);
    thinkDetails.appendChild(thinkBody);

    var body = document.createElement('div');
    body.className = 'msg-body';

    var verifyStrip = document.createElement('div');
    verifyStrip.className = 'verify-strip';
    verifyStrip.hidden = true;

    var foot = document.createElement('div');
    foot.className = 'msg-foot';
    var footStats = document.createElement('span');
    footStats.textContent = 'Waiting for first token...';
    var copyAllBtn = document.createElement('button');
    copyAllBtn.type = 'button';
    copyAllBtn.className = 'copy-btn';
    copyAllBtn.textContent = 'Copy Reply';
    foot.appendChild(footStats);
    foot.appendChild(copyAllBtn);

    wrap.appendChild(meta);
    wrap.appendChild(thinkDetails);
    wrap.appendChild(body);
    wrap.appendChild(verifyStrip);
    wrap.appendChild(foot);
    chatCol.appendChild(wrap);
    scrollToBottom();

    return {
      wrap: wrap,
      stateLabel: stateLabel,
      thinkDetails: thinkDetails,
      thinkBody: thinkBody,
      body: body,
      verifyStrip: verifyStrip,
      footStats: footStats,
      copyAllBtn: copyAllBtn
    };
  }

  function applyTelemetry(data){
    if (!data || typeof data !== 'object') return;
    if (typeof data.actors_hot === 'number') actorsHot = data.actors_hot;
    if (typeof data.actors_warm === 'number') actorsWarm = data.actors_warm;
    if (typeof data.eviction_policy === 'string' && data.eviction_policy) evictionPolicy = data.eviction_policy;

    if (typeof data.cores === 'number' && data.cores > 0) {
      lastCores = Math.round(data.cores);
    } else if (typeof data.cpu_cores === 'number' && data.cpu_cores > 0) {
      lastCores = Math.round(data.cpu_cores);
    } else if (typeof data.threads === 'number' && data.threads > 0) {
      lastCores = Math.round(data.threads);
    }

    var ramVal = null;
    if (typeof data.ram_gb === 'number') ramVal = data.ram_gb;
    else if (typeof data.ram_gib === 'number') ramVal = data.ram_gib;
    else if (typeof data.rss_gb === 'number') ramVal = data.rss_gb;
    else if (typeof data.rss_gib === 'number') ramVal = data.rss_gib;
    if (ramVal !== null && ramVal >= 0) {
      lastRamGb = ramVal;
    }
    renderRamLabel();

    var tpsVal = null;
    if (typeof data.tps === 'number' && data.tps > 0) tpsVal = data.tps;
    else if (typeof data.effective_tps === 'number' && data.effective_tps > 0) tpsVal = data.effective_tps;
    else if (data.spec && typeof data.spec.effective_tps === 'number' && data.spec.effective_tps > 0) tpsVal = data.spec.effective_tps;
    if (tpsVal !== null && statTps) {
      statTps.textContent = tpsVal.toFixed(1) + ' tok/s';
    }

    if (typeof data.ctx_limit === 'number' && data.ctx_limit > 0) {
      currentCtxLimit = Math.round(data.ctx_limit);
    }
    if (statContext && (typeof data.ctx_limit === 'number' || typeof data.kv_hot_tokens === 'number' || typeof data.kv_cold_tokens === 'number')) {
      var ctxLim = currentCtxLimit > 0 ? currentCtxLimit : 262144;
      var ctxLabel = ctxLim >= 1000000
        ? ((ctxLim === 1000000 || ctxLim === 1048576) ? '1M' : ((ctxLim / 1048576).toFixed(1).replace(/\.0$/, '') + 'M'))
        : (ctxLim >= 1024 ? (Math.round(ctxLim / 1024) + 'K') : String(ctxLim));
      var kvHot = (typeof data.kv_hot_tokens === 'number' && data.kv_hot_tokens >= 0) ? Math.round(data.kv_hot_tokens) : 0;
      var kvCold = (typeof data.kv_cold_tokens === 'number' && data.kv_cold_tokens >= 0) ? Math.round(data.kv_cold_tokens) : 0;
      var kvTotal = kvHot + kvCold;
      var kvComp = (typeof data.kv_compression_ratio === 'number' && data.kv_compression_ratio > 0) ? data.kv_compression_ratio : 1.0;
      var kvMb = (typeof data.kv_mb === 'number' && data.kv_mb >= 0) ? data.kv_mb : 0.0;
      var usedLabel = kvTotal >= 1000000
        ? ((kvTotal / 1000000).toFixed(2) + 'M')
        : (kvTotal >= 10000 ? ((kvTotal / 1000).toFixed(1) + 'K') : String(kvTotal));
      statContext.textContent = usedLabel + ' / ' + ctxLabel;
      statContext.title = 'Used: ' + kvTotal + ' / ' + ctxLim + ' tok (Hot: ' + kvHot + ', Cold Q4: ' + kvCold + ') | KV: ' + kvMb.toFixed(1) + ' MB (' + kvComp.toFixed(2) + 'x)' + (data.cruise_active === true ? ' | Cruise: ON' : '');
    }

    if (typeof data.slots_max === 'number' && data.slots_max > 0) {
      slotsMax = Math.round(data.slots_max);
    }
    if (typeof data.slots_active === 'number' && data.slots_active >= 0) {
      slotsActive = Math.round(data.slots_active);
    }
    renderStateLabel();

    if (typeof data.verify_available === 'boolean') {
      verifyAvailable = data.verify_available;
      if (!verifyAvailable) verifyEnabled = false;
      renderModeButtons();
    }
    if (!verifyUserTouched && typeof data.verify_default === 'boolean' && verifyAvailable) {
      verifyEnabled = data.verify_default;
      renderModeButtons();
    }

    var m = data.model || data.active || data.active_model;
    if (typeof m === 'string' && m.length > 0) {
      activeModel = m;
      renderActiveModelPill(m);
      syncModelSelection(m);
      updateConnectSnippet();
    }
  }

  function syncModelSelection(name){
    if (!modelSelect) return;
    var found = false;
    for (var i = 0; i < modelSelect.options.length; i++) {
      if (modelSelect.options[i].value === name) {
        modelSelect.selectedIndex = i;
        found = true;
        break;
      }
    }
    if (!found && name) {
      var opt = document.createElement('option');
      opt.value = name;
      opt.textContent = name;
      modelSelect.appendChild(opt);
      modelSelect.value = name;
    }
    if (modelBar) modelBar.hidden = (modelSelect.options.length <= 1);
  }

  function populateModels(list, activeName){
    if (modelSelect) clearChildren(modelSelect);
    var seen = {};
    var names = [];
    if (Array.isArray(list)) {
      for (var i = 0; i < list.length; i++) {
        var entry = list[i];
        var n = typeof entry === 'string' ? entry : (entry && (entry.name || entry.id));
        if (n && !seen[n]) {
          seen[n] = true;
          names.push(n);
        }
      }
    }
    if (activeName && !seen[activeName]) {
      seen[activeName] = true;
      names.unshift(activeName);
    }
    if (names.length === 0) {
      names = [DEFAULT_MODELS[0]];
    }
    if (modelSelect) {
      for (var j = 0; j < names.length; j++) {
        var opt = document.createElement('option');
        opt.value = names[j];
        opt.textContent = names[j];
        modelSelect.appendChild(opt);
      }
    }
    activeModel = activeName || names[0];
    if (modelSelect) modelSelect.value = activeModel;
    if (modelBar) modelBar.hidden = (names.length <= 1);
    renderActiveModelPill(activeModel);
    updateConnectSnippet();
  }

  function fetchStatus(){
    fetch('/health', { cache: 'no-store' })
      .then(function(r){
        if (!r.ok) throw new Error('status');
        return r.json();
      })
      .then(function(d){
        onlineDot.classList.add('online');
        applyTelemetry(d);
      })
      .catch(function(){
        onlineDot.classList.remove('online');
      });
  }

  function fetchModels(){
    fetch('/api/models', { cache: 'no-store' })
      .then(function(r){
        if (!r.ok) throw new Error('api_models');
        return r.json();
      })
      .then(function(d){
        onlineDot.classList.add('online');
        applyTelemetry(d);
        populateModels(d.models || [], d.active || activeModel || '');
      })
      .catch(function(){
        fetch('/v1/models', { cache: 'no-store' })
          .then(function(r){ return r.ok ? r.json() : null; })
          .then(function(d){
            if (d && Array.isArray(d.data)) {
              onlineDot.classList.add('online');
              populateModels(d.data, activeModel || '');
            } else {
              populateModels(DEFAULT_MODELS, activeModel || DEFAULT_MODELS[0]);
            }
          })
          .catch(function(){
            populateModels(DEFAULT_MODELS, activeModel || DEFAULT_MODELS[0]);
          });
      });
  }

  modelSelect.addEventListener('change', function(){
    var nextModel = modelSelect.value;
    if (!nextModel || nextModel === activeModel) return;
    if (isGenerating) {
      modelSelect.value = activeModel;
      return;
    }
    modelNote.textContent = 'Switching...';
    modelSelect.disabled = true;
    fetch('/api/switch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: nextModel })
    })
      .then(function(r){ return r.json().then(function(j){ return { ok: r.ok, data: j }; }); })
      .then(function(res){
        if (res.ok && res.data && res.data.ok !== false) {
          activeModel = res.data.model || nextModel;
          renderActiveModelPill(activeModel);
          applyTelemetry(res.data);
          updateConnectSnippet();
          if (modelNote) modelNote.textContent = 'Active';
        } else {
          modelSelect.value = activeModel;
          modelNote.textContent = (res.data && res.data.error) ? res.data.error : 'Single-model mode';
        }
      })
      .catch(function(){
        modelSelect.value = activeModel;
        modelNote.textContent = 'Switch unsupported';
      })
      .finally(function(){
        modelSelect.disabled = false;
        setTimeout(function(){ modelNote.textContent = ''; }, 3000);
      });
  });

  function setGeneratingUI(active){
    isGenerating = active;
    sendBtn.disabled = active;
    stopBtn.classList.toggle('show', active);
    renderStateLabel();
  }

  function submitPrompt(text){
    var clean = (text || '').trim();
    if (!clean || isGenerating) return;

    welcomePanel.hidden = true;
    // Dismiss iOS Safari IME / autocorrect composition underline so input ALWAYS clears cleanly
    promptInput.blur();
    promptInput.value = '';
    promptInput.style.height = '42px';
    setTimeout(function(){
      promptInput.value = '';
      promptInput.style.height = '42px';
    }, 0);

    historyMsgs.push({ role: 'user', content: clean });
    appendUserBubble(clean);

    var ui = createAssistantBubble();
    setGeneratingUI(true);
    abortCtrl = new AbortController();
    currentRequestId = 'ui-' + Date.now() + '-' + Math.random().toString(36).slice(2, 8);

    var tStart = performance.now();
    var firstTokAt = 0;
    var decodeFrozenAt = 0;
    var chunkTokens = 0;
    var lastSteadyTps = 0;
    var serverTtftMs = 0;
    var answerText = '';
    var reasonText = '';

    ui.copyAllBtn.addEventListener('click', function(){
      copyText(answerText, ui.copyAllBtn, 'Copy Reply');
    });

    var stoppedByUser = false;
    var wakeLock = null;
    if (navigator.wakeLock && navigator.wakeLock.request) {
      navigator.wakeLock.request('screen').then(function(wl){ wakeLock = wl; }).catch(function(){});
    }
    function releaseWake(){
      if (wakeLock && wakeLock.release) { wakeLock.release().catch(function(){}); wakeLock = null; }
    }

    // Fixed, 100% immutable Token-0 system message (NEVER varies with Think/Temp toggles,
    // so KV/DeltaNet multi-turn prefix caching stays 100% intact across 30K-1M context while
    // preventing agentic-RL models from hallucinating fake tool calls in chat-only UI).
    var sendMsgs = [{
      role: 'system',
      content: 'You are a helpful, direct assistant running in a chat interface with no shell, browser, or filesystem tools. Never emit tool calls or pretend to inspect directories; always write complete answers and code directly in your reply.'
    }].concat(historyMsgs);

    // Use resumable short-poll job API so iOS Safari / Cloudflare 60s stream limits NEVER drop long replies!
    fetch('/api/chat/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: abortCtrl.signal,
      body: JSON.stringify({
        model: activeModel,
        messages: sendMsgs,
        temperature: tempValue,
        top_p: 0.95,
        top_k: 20,
        enable_thinking: thinkEnabled,
        max_think_tokens: thinkEnabled ? 1536 : 0,
        verify: verifyEnabled && verifyAvailable,
        max_tokens: Math.min(32768, Math.max(16384, currentCtxLimit)),
        request_id: currentRequestId,
        session_id: currentSessionId
      })
    })
      .then(function(resp){
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        return resp.json();
      })
      .then(function(startData){
        if (!startData || !startData.ok || !startData.job_id) {
          throw new Error((startData && startData.error) || 'Failed to start job');
        }
        onlineDot.classList.add('online');
        var jobId = startData.job_id;
        var cOff = 0;
        var rOff = 0;
        var resetSeq = 0;
        var retries = 0;
        var finalOrochi = null;

        function pollOnce(){
          if (abortCtrl && abortCtrl.signal && abortCtrl.signal.aborted) {
            stoppedByUser = true;
            return Promise.resolve();
          }
          return fetch('/api/chat/poll', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: abortCtrl.signal,
            body: JSON.stringify({ job_id: jobId, c_off: cOff, r_off: rOff, rseq: resetSeq })
          })
            .then(function(r){
              if (!r.ok) throw new Error('HTTP ' + r.status);
              return r.json();
            })
            .then(function(d){
              retries = 0;
              onlineDot.classList.add('online');
              var now = performance.now();
              if ((d.pf_total > 0 || d.pf_cached > 0) && !firstTokAt && (!d.c || d.c.length === 0) && (!d.r || d.r.length === 0)) {
                var fmtTok = function(n){
                  if (n >= 1000000) return (n / 1000000).toFixed(2) + 'M';
                  if (n >= 1000) return (n / 1000).toFixed(1) + 'K';
                  return String(n);
                };
                if (typeof d.pf_cached === 'number' && d.pf_cached > 0) {
                  ui.footStats.textContent = d.pf_total > 0
                    ? ('Cached ' + fmtTok(d.pf_cached) + ' · Reading ' + fmtTok(d.pf_done || 0) + ' / ' + fmtTok(d.pf_total) + ' new tokens...')
                    : ('Cached ' + fmtTok(d.pf_cached) + ' · Generating...');
                } else if (d.pf_total > 0) {
                  ui.footStats.textContent = 'Prefilling ' + fmtTok(d.pf_done || 0) + ' / ' + fmtTok(d.pf_total) + ' tokens...';
                }
              }
              if (d.r && d.r.length > 0) {
                if (!firstTokAt) {
                  firstTokAt = now;
                  statTtft.textContent = formatMs(firstTokAt - tStart);
                }
                reasonText += d.r;
                rOff = d.r_off;
                ui.thinkDetails.hidden = false;
                ui.thinkBody.textContent = reasonText;
              }
              if (d.reset) {
                answerText = d.c || '';
                cOff = d.c_off || answerText.length;
                if (typeof d.rseq === 'number') resetSeq = d.rseq;
                renderRichContent(ui.body, answerText);
              } else if (d.c && d.c.length > 0) {
                if (!firstTokAt) {
                  firstTokAt = now;
                  statTtft.textContent = formatMs(firstTokAt - tStart);
                }
                answerText += d.c;
                cOff = d.c_off;
                renderRichContent(ui.body, answerText);
              }
              if (typeof d.verify_state === 'number' && d.verify_state > 0) {
                if (!decodeFrozenAt && firstTokAt) decodeFrozenAt = now;
                ui.verifyStrip.hidden = false;
                if (d.verify_state === 1) {
                  ui.verifyStrip.className = 'verify-strip running';
                  ui.verifyStrip.textContent = 'COMPILER · ' + (d.verify_status || 'Verifying code...');
                  ui.stateLabel.textContent = 'VERIFYING';
                } else if (d.verify_state === 2) {
                  ui.verifyStrip.className = 'verify-strip ok';
                  ui.verifyStrip.textContent = 'COMPILER · ' + (d.verify_status || 'Verified');
                } else {
                  ui.verifyStrip.className = 'verify-strip warn';
                  var v = d.verify || (d.orochi && d.orochi.verify) || null;
                  var issues = (v && Array.isArray(v.issues) && v.issues.length > 0) ? v.issues : [];
                  if (issues.length === 0 && v && typeof v.remaining_error === 'string' && v.remaining_error.trim()) {
                    issues = [v.remaining_error.trim()];
                  }
                  clearChildren(ui.verifyStrip);
                  var headRow = document.createElement('div');
                  headRow.className = 'verify-head';
                  var titleSpan = document.createElement('span');
                  titleSpan.textContent = 'COMPILER · ' + (d.verify_status || 'Check found issues');
                  headRow.appendChild(titleSpan);
                  if (issues.length > 0 && d.done) {
                    var fixBtn = document.createElement('button');
                    fixBtn.type = 'button';
                    fixBtn.className = 'verify-fix-btn';
                    fixBtn.textContent = 'Fix ' + issues.length + (issues.length === 1 ? ' Issue' : ' Issues');
                    (function(issueList, btn){
                      btn.addEventListener('click', function(){
                        if (isGenerating) return;
                        btn.disabled = true;
                        var lines = ['The local compiler/test check found these exact issues in your code above:'];
                        for (var k = 0; k < issueList.length; k++) {
                          lines.push((k + 1) + '. ' + issueList[k]);
                        }
                        lines.push('For each numbered issue, first write 1 short bullet stating the exact root cause and fix (checking both the implementation and the test expectation), then output the complete corrected file(s) with no placeholders.');
                        submitPrompt(lines.join('\n'));
                      });
                    })(issues.slice(), fixBtn);
                    headRow.appendChild(fixBtn);
                  }
                  ui.verifyStrip.appendChild(headRow);
                  if (issues.length > 0) {
                    var ul = document.createElement('ol');
                    ul.className = 'verify-issues';
                    for (var k = 0; k < issues.length; k++) {
                      var li = document.createElement('li');
                      li.textContent = issues[k];
                      ul.appendChild(li);
                    }
                    ui.verifyStrip.appendChild(ul);
                  }
                }
              }
              if (typeof d.tokens === 'number' && d.tokens > 0) {
                chunkTokens = d.tokens;
              }
              if (typeof d.ttft_ms === 'number' && d.ttft_ms > 0) {
                serverTtftMs = d.ttft_ms;
                statTtft.textContent = formatMs(serverTtftMs);
              }
              if (typeof d.tps === 'number' && d.tps > 0) {
                lastSteadyTps = d.tps;
              }
              if ((firstTokAt || serverTtftMs > 0) && chunkTokens > 0) {
                var ttftVal = serverTtftMs > 0 ? serverTtftMs : Math.max(0, firstTokAt - tStart);
                if (lastSteadyTps > 0) {
                  statTps.textContent = lastSteadyTps.toFixed(1) + ' tok/s';
                  ui.footStats.textContent =
                    chunkTokens + ' tokens | ' + lastSteadyTps.toFixed(1) + ' tok/s | TTFT ' + formatMs(ttftVal);
                } else {
                  statTps.textContent = 'Warming...';
                  ui.footStats.textContent =
                    chunkTokens + ' tokens | Warming... | TTFT ' + formatMs(ttftVal);
                }
              }
              if (d.c && d.c.length > 0) scrollToBottom();
              if (d.orochi) {
                finalOrochi = d.orochi;
                applyTelemetry(d.orochi);
              }
              if (d.done) {
                if (d.cancelled) stoppedByUser = true;
                return;
              }
              return new Promise(function(resolve){ setTimeout(resolve, 140); }).then(pollOnce);
            })
            .catch(function(err){
              if (err && err.name === 'AbortError') {
                stoppedByUser = true;
                return;
              }
              // Auto-recover from transient mobile / WiFi / Safari wake blips without ever dropping the reply!
              if (retries < 45) {
                retries += 1;
                ui.footStats.textContent = 'Reconnecting (' + retries + ')... server still generating';
                return new Promise(function(resolve){ setTimeout(resolve, 1000); }).then(pollOnce);
              }
              throw err;
            });
        }
        return pollOnce().then(function(){ return finalOrochi; });
      })
      .then(function(finalOrochi){
        releaseWake();
        ui.stateLabel.textContent = stoppedByUser ? 'STOPPED' : 'DONE';
        if (answerText.length > 0) {
          historyMsgs.push({ role: 'assistant', content: answerText });
          renderRichContent(ui.body, answerText);
        }
        if (finalOrochi && typeof finalOrochi.tps === 'number' && finalOrochi.tps > 0) {
          statTps.textContent = finalOrochi.tps.toFixed(1) + ' tok/s';
          ui.footStats.textContent =
            (finalOrochi.completion_tokens || chunkTokens) + ' tokens | ' +
            finalOrochi.tps.toFixed(1) + ' tok/s | TTFT ' + formatMs(finalOrochi.ttft_ms || serverTtftMs || (firstTokAt - tStart));
        } else if (lastSteadyTps > 0) {
          statTps.textContent = lastSteadyTps.toFixed(1) + ' tok/s';
          ui.footStats.textContent =
            chunkTokens + ' tokens | ' + lastSteadyTps.toFixed(1) + ' tok/s | TTFT ' + formatMs(serverTtftMs || (firstTokAt - tStart));
        } else if (firstTokAt) {
          var totalSec = (performance.now() - firstTokAt) / 1000.0;
          var ttftDone = serverTtftMs > 0 ? serverTtftMs : Math.max(0, firstTokAt - tStart);
          if (totalSec >= 0.3 && chunkTokens > 0) {
            var finalTps = chunkTokens / totalSec;
            statTps.textContent = finalTps.toFixed(1) + ' tok/s';
            ui.footStats.textContent =
              chunkTokens + ' tokens | ' + finalTps.toFixed(1) + ' tok/s | TTFT ' + formatMs(ttftDone);
          } else {
            ui.footStats.textContent =
              chunkTokens + ' tokens | TTFT ' + formatMs(ttftDone);
          }
        } else {
          ui.footStats.textContent = stoppedByUser ? 'Generation stopped' : 'Completed';
        }
        fetchStatus();
      })
      .catch(function(err){
        releaseWake();
        if (err && err.name === 'AbortError') {
          ui.stateLabel.textContent = 'STOPPED';
          ui.footStats.textContent = 'Generation stopped';
          if (answerText.length > 0) {
            historyMsgs.push({ role: 'assistant', content: answerText });
          }
        } else {
          var errMsg = (err && err.message) ? err.message : 'Request failed';
          if (answerText.length > 0) {
            ui.stateLabel.textContent = 'PARTIAL';
            renderRichContent(ui.body, answerText);
            historyMsgs.push({ role: 'assistant', content: answerText });
            ui.footStats.textContent = 'Connection dropped (' + errMsg + ') - reply preserved';
          } else {
            ui.stateLabel.textContent = 'ERROR';
            renderRichContent(ui.body, 'Error: ' + errMsg);
            ui.footStats.textContent = 'Connection error';
            if (historyMsgs.length > 0 && historyMsgs[historyMsgs.length - 1].role === 'user') {
              historyMsgs.pop();
            }
          }
        }
      })
      .finally(function(){
        releaseWake();
        abortCtrl = null;
        setGeneratingUI(false);
        scrollToBottom();
      });
  }

  function formatMs(ms){
    if (ms < 1000) return Math.round(ms) + ' ms';
    return (ms / 1000).toFixed(2) + ' s';
  }

  chatForm.addEventListener('submit', function(e){
    e.preventDefault();
    submitPrompt(promptInput.value);
  });

  promptInput.addEventListener('keydown', function(e){
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submitPrompt(promptInput.value);
    }
  });

  promptInput.addEventListener('input', function(){
    promptInput.style.height = '42px';
    promptInput.style.height = Math.min(132, promptInput.scrollHeight) + 'px';
  });

  stopBtn.addEventListener('click', function(){
    var rid = currentRequestId;
    if (abortCtrl) abortCtrl.abort();
    fetch('/api/stop', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ request_id: rid })
    }).catch(function(){});
  });

  if (tempBtn) {
    tempBtn.addEventListener('click', function(){
      tempValue = tempValue <= 0.01 ? 0.6 : 0.0;
      renderModeButtons();
    });
  }

  if (thinkBtn) {
    thinkBtn.addEventListener('click', function(){
      thinkEnabled = !thinkEnabled;
      // Thinking mode loops under greedy Temp 0.0; auto-use 0.6 when turning Think: On (user can still override Temp!)
      if (thinkEnabled && tempValue <= 0.01) tempValue = 0.6;
      renderModeButtons();
    });
  }

  if (verifyBtn) {
    verifyBtn.addEventListener('click', function(){
      if (!verifyAvailable) return;
      verifyUserTouched = true;
      verifyEnabled = !verifyEnabled;
      renderModeButtons();
    });
  }

  clearBtn.addEventListener('click', function(){
    if (abortCtrl) abortCtrl.abort();
    historyMsgs = [];
    currentSessionId = 'sess-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 6);
    clearChildren(chatCol);
    welcomePanel.hidden = false;
    chatCol.appendChild(welcomePanel);
    statTtft.textContent = '--';
    fetchStatus();
  });

  renderModeButtons();
  renderChips();
  fetchModels();
  fetchStatus();
  setInterval(fetchStatus, 10000);
})();
</script>
</body>
</html>
)OROCHI_CPU_UI";

namespace orochi {
using ::OROCHI_CPU_UI_HTML;
} // namespace orochi
