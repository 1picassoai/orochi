#pragma once
// metal_http.hpp — Mobile-Resilient Web Chat UI + OpenAI-Compatible API Server for OROCHI-Metal
// Endpoints:
//   GET  /                     — Streaming Mobile-Safe Web Chat UI
//   GET  /health               — GPU / Working Set / Context / Spec Status JSON
//   POST /api/reset            — Clear KV-Cache & SAM State
//   POST /api/chat_start       — Start async background generation job
//   GET  /api/chat_poll        — Poll incremental output delta + live tok/s + spec stats
//   POST /api/chat_stop        — Cancel active generation cleanly
//   GET  /v1/models            — OpenAI-compatible model listing
//   POST /v1/chat/completions  — OpenAI-compatible Chat Completions (SSE streaming & non-streaming!)
//   POST /v1/messages          — Anthropic-compatible Messages API (Claude Code / OpenCode / SSE & JSON!)
#include "metal_engine.hpp"
#include "../engine/batch_scheduler.hpp"
#include "../server/orochi_studio_ui.hpp"
#include "../server/patch_loop.hpp"
#include "../server/prompt_chunker.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace orochi_metal {

static const char* OROCHI_METAL_HTML = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>OROCHI 大蛇 · Apple Silicon Metal Engine</title>
<style>
  :root {
    --bg: #0a0a0c; --panel: #121216; --panel2: #191920; --border: #28262e;
    --accent: #f97316; --accent2: #fb923c; --text: #f3f2ee; --muted: #9a96a3;
    --green: #22c55e; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex; flex-direction: column; height: 100dvh; overflow: hidden;
  }
  header {
    background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 10px 14px; display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  .title { font-weight: 800; letter-spacing: 0.04em; font-size: 15px; color: var(--accent2); }
  .badge {
    font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 999px;
    background: rgba(249,115,22,0.14); color: var(--accent2); border: 1px solid rgba(249,115,22,0.35);
  }
  .badge.green { background: rgba(34,197,94,0.12); color: #4ade80; border-color: rgba(34,197,94,0.35); }
  .stats { font-size: 12px; color: var(--muted); display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .btn-sm {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 10px; font-size: 12px; cursor: pointer; font-weight: 600;
  }
  .btn-sm.on { border-color: var(--accent); color: var(--accent2); }
  #chat {
    flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px;
    max-width: 920px; width: 100%; margin: 0 auto;
  }
  .msg {
    padding: 12px 15px; border-radius: 12px; line-height: 1.55; white-space: pre-wrap; word-wrap: break-word;
    font-size: 14.5px; max-width: 94%;
  }
  .msg.user { align-self: flex-end; background: #262333; border: 1px solid #3a364d; }
  .msg.assistant { align-self: flex-start; background: var(--panel); border: 1px solid var(--border); width: 100%; max-width: 100%; }
  .msg-meta {
    margin-top: 8px; padding-top: 7px; border-top: 1px dashed var(--border);
    font-size: 11.5px; color: var(--muted); display: flex; gap: 10px; flex-wrap: wrap; align-items: center;
  }
  .msg-meta b { color: var(--accent2); }
  .composer { background: var(--panel); border-top: 1px solid var(--border); padding: 10px 14px; }
  .composer-inner { max-width: 920px; margin: 0 auto; display: flex; gap: 10px; align-items: flex-end; }
  textarea {
    flex: 1; background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 11px 13px; font-size: 14.5px; font-family: inherit;
    resize: none; min-height: 44px; max-height: 160px; outline: none;
  }
  textarea:focus { border-color: var(--accent); }
  #sendBtn {
    background: var(--accent); color: #0a0a0c; border: none; border-radius: 10px;
    padding: 11px 18px; font-weight: 800; font-size: 14px; cursor: pointer; min-width: 78px;
  }
  #sendBtn.stop { background: var(--red); color: #fff; }
  .hint { text-align: center; font-size: 11.5px; color: var(--muted); margin-top: 6px; }
  .code-wrap { margin: 10px 0; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: #0b0b0f; }
  .code-bar { display: flex; justify-content: space-between; align-items: center; padding: 6px 10px; background: #16161d; border-bottom: 1px solid var(--border); font-size: 11.5px; color: var(--muted); }
  .copy-btn { background: #262430; color: var(--accent2); border: 1px solid #3a3748; border-radius: 6px; padding: 4px 10px; font-size: 11.5px; font-weight: 700; cursor: pointer; }
  .code-wrap pre { margin: 0; padding: 12px; overflow-x: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; line-height: 1.5; white-space: pre; color: #f3f2ee; }
  .think-box { margin-bottom: 10px; border: 1px solid #2b2935; border-radius: 8px; background: #101016; padding: 8px 10px; font-size: 12.5px; color: var(--muted); }
  .think-box summary { cursor: pointer; font-weight: 700; color: var(--accent2); user-select: none; }
  .think-body { margin-top: 8px; white-space: pre-wrap; max-height: 260px; overflow-y: auto; font-size: 12px; line-height: 1.45; }
  .v-badge { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); }
  .v-badge.run { background: rgba(249,115,22,0.14); color: var(--accent2); border-color: rgba(249,115,22,0.4); }
  .v-badge.ok { background: rgba(34,197,94,0.14); color: #4ade80; border-color: rgba(34,197,94,0.4); }
  .v-badge.err { background: rgba(239,68,68,0.14); color: #f87171; border-color: rgba(239,68,68,0.4); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="dot"></div>
    <div class="title">OROCHI 大蛇 · METAL</div>
    <span class="badge green" id="hwBadge">Apple Silicon · Strict Q3+/Q4</span>
  </div>
  <div class="stats">
    <span id="liveStats">Ready</span>
    <button class="btn-sm" id="thinkBtn" title="Toggle reasoning mode">Think: OFF</button>
    <button class="btn-sm" id="chunkBtn" title="Opt-in 20/80 compression for >5K prompts (OFF keeps 100% verbatim spec)">Chunk 5K: OFF</button>
    <button class="btn-sm on" id="verifyBtn" title="Toggle 3-guard compiler verification and patch loop">Compile: ON</button>
    <button class="btn-sm" id="copyChatBtn">Copy Chat</button>
    <button class="btn-sm" id="resetBtn">New Chat</button>
  </div>
</header>

<main id="chat">
  <div class="msg assistant">OROCHI-Metal native Apple Silicon Metal 4 engine is live.
Running strict Q3+/Q4 dense weights with lossless speculative decoding and OpenAI / Anthropic APIs.</div>
</main>

<div class="composer">
  <div class="composer-inner">
    <textarea id="inp" rows="1" placeholder="Ask OROCHI-Metal anything..."></textarea>
    <button id="sendBtn">Send</button>
  </div>
  <div class="hint" id="modelHint">Connecting...</div>
</div>

<script>
const chat = document.getElementById('chat');
const inp = document.getElementById('inp');
const sendBtn = document.getElementById('sendBtn');
const copyChatBtn = document.getElementById('copyChatBtn');
const resetBtn = document.getElementById('resetBtn');
const hwBadge = document.getElementById('hwBadge');
const liveStats = document.getElementById('liveStats');
const modelHint = document.getElementById('modelHint');
const thinkBtn = document.getElementById('thinkBtn');
const chunkBtn = document.getElementById('chunkBtn');
const verifyBtn = document.getElementById('verifyBtn');

let messages = [];
let activeJobId = 0;
let stopRequested = false;
let enableThinking = false;
let enableChunk = false;
let enableVerify = true;
let serverCascadePct = 100;

thinkBtn.onclick = () => {
  enableThinking = !enableThinking;
  thinkBtn.textContent = enableThinking ? 'Think: ON' : 'Think: OFF';
  thinkBtn.classList.toggle('on', enableThinking);
};

chunkBtn.onclick = () => {
  enableChunk = !enableChunk;
  chunkBtn.textContent = enableChunk ? 'Chunk 5K: ON' : 'Chunk 5K: OFF';
  chunkBtn.classList.toggle('on', enableChunk);
};

verifyBtn.onclick = () => {
  enableVerify = !enableVerify;
  verifyBtn.textContent = enableVerify ? 'Compile: ON' : 'Compile: OFF';
  verifyBtn.classList.toggle('on', enableVerify);
};

copyChatBtn.onclick = () => {
  if (!messages.length) { copyToClip(chat.innerText.trim(), copyChatBtn); return; }
  const txt = messages.map(m => (m.role === 'user' ? 'USER:\n' : 'ASSISTANT:\n') + m.content).join('\n\n---\n\n');
  copyToClip(txt, copyChatBtn);
};

fetch('/health').then(r => r.json()).then(h => {
  if (typeof h.cascade_pct === 'number') serverCascadePct = h.cascade_pct;
  hwBadge.textContent = `${h.gpu} · ${h.gpu_gib} GiB`;
  modelHint.textContent = `${h.model} · Context ${h.ctx_limit} · OpenAI API Ready`;
}).catch(() => {});

resetBtn.onclick = () => {
  stopRequested = true;
  activeJobId = 0;
  messages = [];
  fetch('/api/reset', { method: 'POST' }).catch(() => {});
  chat.innerHTML = '<div class="msg assistant">KV-Cache cleared. Ready for a fresh chat.</div>';
  liveStats.textContent = 'Reset';
  sendBtn.textContent = 'Send';
  sendBtn.classList.remove('stop');
};

inp.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
sendBtn.onclick = () => {
  if (activeJobId) { stopRequested = true; fetch('/api/chat_stop', { method: 'POST' }).catch(() => {}); return; }
  sendMessage();
};

function addMsg(role, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

const sleep = (ms) => new Promise(r => setTimeout(r, ms));

function copyToClip(txt, btn) {
  const done = () => { const prev = btn.textContent; btn.textContent = 'Copied!'; setTimeout(() => { btn.textContent = prev; }, 1400); };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(txt).then(done).catch(() => fallbackCopy(txt, done));
  } else fallbackCopy(txt, done);
}
function fallbackCopy(txt, done) {
  const ta = document.createElement('textarea');
  ta.value = txt; ta.style.position = 'fixed'; ta.style.opacity = '0';
  document.body.appendChild(ta); ta.focus(); ta.select();
  try { document.execCommand('copy'); } catch (_) {}
  document.body.removeChild(ta); done();
}

function splitThink(text, isThinkingPrompt) {
  for (const m of ['<|eom|><|start|>assistant to=user<|message|>', '<|eot|><|start|>assistant to=user<|message|>']) {
    const idx = text.indexOf(m);
    if (idx !== -1) return { thought: text.slice(0, idx).trim(), answer: text.slice(idx + m.length).trim(), inThought: false };
  }
  let idx = text.indexOf('<channel|>');
  if (idx !== -1) return { thought: text.slice(0, idx).replace(/^<\|channel>thought\n?/, '').trim(), answer: text.slice(idx + 10).trim(), inThought: false };
  idx = text.indexOf('</think>');
  if (idx !== -1) return { thought: text.slice(0, idx).replace(/^<think>\n?/, '').trim(), answer: text.slice(idx + 8).trim(), inThought: false };
  if (isThinkingPrompt) {
    // Strip partial transition marker while streaming
    const clean = text.replace(/<\|(?:eom|eot|start|message)\|[\s\S]*$/, '').trim();
    return { thought: clean, answer: '', inThought: true };
  }
  return { thought: '', answer: text, inThought: false };
}

function renderStreamingReply(container, text, isThinkingPrompt) {
  const sp = splitThink(text, isThinkingPrompt);
  if (!sp.thought) {
    container.textContent = sp.answer;
    return;
  }
  let det = container.querySelector('details.think-box');
  let ansDiv = container.querySelector('.stream-ans');
  if (!det) {
    container.innerHTML = '';
    det = document.createElement('details');
    det.className = 'think-box';
    det.open = sp.inThought;
    const sum = document.createElement('summary');
    const tb = document.createElement('div');
    tb.className = 'think-body';
    det.appendChild(sum); det.appendChild(tb);
    ansDiv = document.createElement('div');
    ansDiv.className = 'stream-ans';
    container.appendChild(det);
    container.appendChild(ansDiv);
  }
  det.querySelector('summary').textContent = sp.inThought ? 'Thinking...' : 'Reasoning (tap to view)';
  det.querySelector('.think-body').textContent = sp.thought;
  if (!sp.inThought && det.open && !det.dataset.autoClosed) {
    det.open = false;
    det.dataset.autoClosed = '1';
  }
  ansDiv.textContent = sp.answer;
}

function renderFormattedReply(container, text, isThinkingPrompt) {
  container.innerHTML = '';
  const sp = splitThink(text, isThinkingPrompt);
  if (sp.thought) {
    const det = document.createElement('details');
    det.className = 'think-box';
    const sum = document.createElement('summary');
    sum.textContent = 'Reasoning (tap to view)';
    const tb = document.createElement('div');
    tb.className = 'think-body';
    tb.textContent = sp.thought;
    det.appendChild(sum); det.appendChild(tb);
    container.appendChild(det);
  }
  const ans = sp.answer;
  const re = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;
  let last = 0, m;
  while ((m = re.exec(ans)) !== null) {
    if (m.index > last) { const p = document.createElement('div'); p.textContent = ans.slice(last, m.index); container.appendChild(p); }
    const lang = m[1] || 'code', code = m[2];
    const wrap = document.createElement('div'); wrap.className = 'code-wrap';
    const bar = document.createElement('div'); bar.className = 'code-bar';
    const lbl = document.createElement('span'); lbl.textContent = lang;
    const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'copy-btn'; btn.textContent = 'Copy Code';
    btn.onclick = () => copyToClip(code, btn);
    bar.appendChild(lbl); bar.appendChild(btn);
    const pre = document.createElement('pre'); pre.textContent = code;
    wrap.appendChild(bar); wrap.appendChild(pre);
    container.appendChild(wrap);
    last = re.lastIndex;
  }
  if (last < ans.length) { const tail = document.createElement('div'); tail.textContent = ans.slice(last); container.appendChild(tail); }
  return ans;
}

function makeVerifyBadge(state, status) {
  if (!state || !status) return null;
  const sp = document.createElement('span');
  sp.className = 'v-badge ' + (state === 1 ? 'run' : (state === 2 ? 'ok' : 'err'));
  sp.textContent = status;
  return sp;
}

async function sendMessage() {
  const text = inp.value.trim();
  if (!text || activeJobId) return;
  inp.value = '';
  messages.push({ role: 'user', content: text });
  addMsg('user', text);

  const botDiv = addMsg('assistant', '');
  const contentSpan = document.createElement('div');
  const metaDiv = document.createElement('div');
  metaDiv.className = 'msg-meta';
  metaDiv.innerHTML = '<span>Prefilling on Apple Silicon Metal GPU...</span>';
  botDiv.appendChild(contentSpan);
  botDiv.appendChild(metaDiv);

  stopRequested = false;
  sendBtn.textContent = 'Stop';
  sendBtn.classList.add('stop');

  const turnThinking = enableThinking;
  const turnChunk = enableChunk;
  const turnVerify = enableVerify;
  let fullReply = '';
  try {
    const startRes = await fetch('/api/chat_start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages,
        enable_thinking: turnThinking,
        enable_chunk: turnChunk,
        enable_verify: turnVerify,
        enable_spec: true,
        cascade_pct: serverCascadePct,
        max_tokens: 0
      })
    });
    const startObj = await startRes.json();
    const jobId = startObj.job;
    activeJobId = jobId;
    let off = 0;
    let rseq = 0;

    while (activeJobId === jobId) {
      try {
        const pr = await fetch(`/api/chat_poll?job=${jobId}&off=${off}&rseq=${rseq}`, { cache: 'no-store' });
        if (pr.ok) {
          const obj = await pr.json();
          if (typeof obj.reset_seq === 'number' && obj.reset_seq !== rseq) {
            rseq = obj.reset_seq;
            fullReply = obj.delta || '';
            off = obj.next_off;
            renderStreamingReply(contentSpan, fullReply, turnThinking);
            chat.scrollTop = chat.scrollHeight;
          } else if (obj.delta && obj.delta.length > 0) {
            fullReply += obj.delta;
            off = obj.next_off;
            renderStreamingReply(contentSpan, fullReply, turnThinking);
            chat.scrollTop = chat.scrollHeight;
          }
          const fmtTtft = (ms) => ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
          if (obj.tokens > 0 && !obj.done) {
            const curTps = obj.tps > 0 ? obj.tps.toFixed(1) : '0.0';
            const ttftStr = obj.ttft_ms > 0 ? `TTFT ${fmtTtft(obj.ttft_ms)} · ` : '';
            liveStats.textContent = (obj.verify_state === 1 && obj.verify_status) ? obj.verify_status : `${ttftStr}${curTps} tok/s`;
            metaDiv.innerHTML =
              (obj.ttft_ms > 0 ? `<span>TTFT: <b>${fmtTtft(obj.ttft_ms)}</b></span>` : '') +
              `<span>Generating: <b>${curTps} tok/s</b></span><span>Tokens: <b>${obj.tokens}</b></span>` +
              (obj.spec_acc > 0 ? `<span>Spec: <b>+${obj.spec_acc} (${(obj.spec_avg || 0).toFixed(1)}/step)</b></span>` : '');
            const vb = makeVerifyBadge(obj.verify_state, obj.verify_status);
            if (vb) metaDiv.appendChild(vb);
          } else if (!obj.done && obj.pf_total > 0) {
            const curPf = obj.pf_tps > 0 ? ` (${obj.pf_tps.toFixed(1)} tok/s)` : '';
            const elStr = obj.elapsed_ms > 0 ? ` · ${fmtTtft(obj.elapsed_ms)}` : '';
            liveStats.textContent = `Prefill ${obj.pf_done}/${obj.pf_total}${elStr}`;
            metaDiv.innerHTML = `<span>Prefilling prompt: <b>${obj.pf_done}/${obj.pf_total} tok</b>${curPf}${elStr}</span>`;
            if (obj.chunk_status) {
              const cb = makeVerifyBadge(1, obj.chunk_status);
              if (cb) metaDiv.appendChild(cb);
            }
          } else if (!obj.done && obj.chunk_status) {
            const elStr = obj.elapsed_ms > 0 ? ` · ${fmtTtft(obj.elapsed_ms)}` : '';
            liveStats.textContent = obj.chunk_status;
            metaDiv.innerHTML = `<span><b>${obj.chunk_status}</b>${elStr}</span>`;
          }
          if (obj.done) {
            const rawReply = fullReply;
            const cleanAns = renderFormattedReply(contentSpan, rawReply, turnThinking);
            const copyTxt = cleanAns || rawReply;
            const ttftStr = obj.ttft_ms > 0 ? `TTFT ${fmtTtft(obj.ttft_ms)} · ` : '';
            metaDiv.innerHTML =
              (obj.ttft_ms > 0 ? `<span>TTFT: <b>${fmtTtft(obj.ttft_ms)}</b></span>` : '') +
              `<span>Decode: <b>${obj.tps.toFixed(2)} tok/s</b></span>` +
              `<span>Prefill: <b>${obj.pf_tps.toFixed(1)} tok/s</b> (cached ${obj.kv_reused} tok)</span>` +
              `<span>Tokens: <b>${obj.tokens}</b></span>` +
              `<span>Ctx: <b>${obj.ctx_used}/${obj.ctx_limit}</b></span>` +
              (obj.spec_acc > 0 ? `<span>Spec: <b>+${obj.spec_acc} (${(obj.spec_avg || 0).toFixed(1)}/step)</b></span>` : '') +
              (stopRequested ? ' <span style="color:#f87171">(Stopped)</span>' : '');
            if (obj.chunk_status) {
              const cb = makeVerifyBadge(2, obj.chunk_status);
              if (cb) metaDiv.appendChild(cb);
            }
            const vb = makeVerifyBadge(obj.verify_state, obj.verify_status);
            if (vb) metaDiv.appendChild(vb);
            const copyAll = document.createElement('button');
            copyAll.type = 'button'; copyAll.className = 'copy-btn'; copyAll.textContent = 'Copy Reply';
            copyAll.onclick = () => copyToClip(copyTxt, copyAll);
            metaDiv.appendChild(copyAll);
            liveStats.textContent = `${ttftStr}${obj.tps.toFixed(2)} tok/s · ctx ${obj.ctx_used}`;
            break;
          }
        }
      } catch (_) {
        metaDiv.innerHTML = `<span>Reconnecting to Metal GPU... (still generating)</span>`;
        await sleep(600);
        continue;
      }
      await sleep(document.hidden ? 600 : 160);
    }
  } catch (err) {
    metaDiv.innerHTML = `<span style="color:#f87171">Error: ${err.message}</span>`;
  } finally {
    if (fullReply) messages.push({ role: 'assistant', content: fullReply });
    activeJobId = 0;
    sendBtn.textContent = 'Send';
    sendBtn.classList.remove('stop');
  }
}
</script>
</body>
</html>)HTML";

class MetalHttpServer {
public:
    MetalEngine& eng;
    const orochi::BpeTokenizer& tok;
    std::string model_name;

    std::mutex gpu_mu;
    std::mutex job_mu;
    std::thread job_thread;
    std::atomic<bool> job_cancel{false};
    int job_id = 0;
    bool job_done = true;
    std::string job_out;
    double job_tps = 0.0, job_pf_tps = 0.0, job_spec_avg = 0.0, job_ttft_ms = 0.0;
    std::chrono::steady_clock::time_point job_t0 = std::chrono::steady_clock::now();
    int job_tokens = 0, job_kv_reused = 0, job_ctx_used = 0, job_spec_acc = 0;
    int job_pf_done = 0, job_pf_total = 0;
    int job_reset_seq = 0;
    int job_verify_state = 0; // 0=none, 1=running/patching, 2=ok, 3=best/failed
    std::string job_verify_status;
    std::string job_chunk_status;
    // Exact string-to-token prefix cache (eliminates BPE re-encode drift across multi-turn Think:ON/OFF!)
    std::string cached_text_prefix;

    // Continuous-batching multi-slot scheduler (active whenever eng.num_slots() > 1)
    orochi::BatchScheduler    batch_sched;
    std::vector<TokenSampler> slot_samplers;
    std::vector<LoopGuard>    slot_guards;

    struct StreamChannel {
        std::mutex                         mu;
        std::condition_variable            cv;
        std::deque<std::string>            pieces;
        bool                               heartbeat_pending = false;
        bool                               done              = false;
        orochi::SlotMetrics                metrics{};
        std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
    };

    bool use_batch_scheduler() const {
        return eng.num_slots() > 1 && batch_sched.is_running();
    }

    static bool socket_is_closed(int fd) {
        char peek_byte = 0;
        ssize_t r = ::recv(fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
        if (r == 0) return true; // peer closed write side / disconnected
        if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
        return false;
    }

    void start_batch_scheduler_if_needed() {
        if (eng.num_slots() <= 1) return;
        const int n_slots = eng.num_slots();
        slot_samplers.assign((size_t)n_slots, TokenSampler{});
        slot_guards.assign((size_t)n_slots, LoopGuard{});
        const int eot_id = tok.token_to_id("<|eot|>");
        const int eom_id = tok.token_to_id("<|eom|>");

        orochi::BatchBackend backend;
        backend.max_decode_batch   = METAL_MAX_B;
        backend.prefill_chunk_size = (eng.model.down_is_transposed && eng.model.warm_mode_used == 3)
                                   ? METAL_MAX_PF_B
                                   : METAL_MAX_B;

        backend.prefill_chunk = [this](int slot_id, const int* tok_ids, int n_toks, int pos0) {
            eng.forward_slot_prefill_chunk(slot_id, tok_ids, n_toks, pos0);
        };

        backend.prefill_last_and_sample = [this](orochi::KvSlot& sl, int last_tok, int pos) -> int {
            auto& smp = slot_samplers[(size_t)sl.slot_id];
            auto& lg  = slot_guards[(size_t)sl.slot_id];
            GenOptions gopt{};
            gopt.temp           = sl.sampling.temp;
            gopt.top_p          = sl.sampling.top_p;
            gopt.top_k          = sl.sampling.top_k;
            gopt.repeat_penalty = sl.sampling.repeat_penalty;
            smp.configure(gopt, false);
            smp.rng_state = sl.sampling.seed ^ (uint64_t)(sl.request_id * 0x9E3779B97F4A7C15ULL + (uint64_t)sl.slot_id + 1ULL);
            lg.reset(sl.sampling.repeat_penalty);
            TargetDist d = eng.forward_slot_prefill_last(sl.slot_id, last_tok, pos, smp, smp.is_greedy());
            return smp.pick_token(d, smp.is_greedy());
        };

        backend.decode_batch_and_sample = [this](orochi::KvSlot* const*,
                                                 const int* tok_ids,
                                                 const int* slot_ids,
                                                 const int* slot_pos,
                                                 int B,
                                                 int* out_next_toks) {
            const TokenSampler* smps[METAL_MAX_B];
            TargetDist dists[METAL_MAX_B];
            for (int b = 0; b < B; ++b) {
                smps[b] = &slot_samplers[(size_t)slot_ids[b]];
            }
            eng.forward_decode_batch(tok_ids, slot_ids, slot_pos, B, smps, dists, false);
            for (int b = 0; b < B; ++b) {
                auto& smp = slot_samplers[(size_t)slot_ids[b]];
                out_next_toks[b] = smp.pick_token(dists[b], smp.is_greedy());
            }
        };

        backend.decode_token = [this](int tok_id) -> std::string {
            return tok.decode_token(tok_id);
        };

        backend.is_stop_token = [this, eot_id, eom_id](int tok_id, const orochi::KvSlot& sl) -> bool {
            if (!orochi::is_eos(eng.model.cfg, tok_id)) return false;
            if (sl.sampling.enable_thinking && (tok_id == eot_id || (eom_id >= 0 && tok_id == eom_id)) &&
                sl.full_text.find("<|start|>assistant to=user<|message|>") == std::string::npos) {
                return false;
            }
            return true;
        };

        backend.on_slot_emit = [this](orochi::KvSlot& sl, int emitted_tok) {
            auto& smp = slot_samplers[(size_t)sl.slot_id];
            auto& lg  = slot_guards[(size_t)sl.slot_id];
            smp.push_token(emitted_tok);
            lg.step(smp.recent_toks, sl.sampling.repeat_penalty);
            smp.sync_loop_guard(lg);
        };

        batch_sched.start(n_slots, eng.max_ctx_per_slot(), std::move(backend));
    }

    std::shared_ptr<StreamChannel> submit_to_batch_scheduler(std::vector<int> ids, const GenOptions& gopt) {
        auto chan = std::make_shared<StreamChannel>();
        orochi::BatchRequest req;
        req.prompt_tokens            = std::move(ids);
        req.max_tokens               = gopt.max_tokens;
        req.sampling.temp            = gopt.temp;
        req.sampling.top_p           = gopt.top_p;
        req.sampling.top_k           = gopt.top_k;
        req.sampling.repeat_penalty  = gopt.repeat_penalty;
        req.sampling.enable_thinking = gopt.enable_thinking;
        req.sampling.think_budget    = gopt.think_budget;
        req.sampling.cascade_pct     = gopt.cascade_pct;
        req.sampling.enable_spec     = false;
        req.cancel_flag              = chan->cancel;

        req.on_token = [chan](const std::string& piece, int, int, double) -> bool {
            if (chan->cancel->load(std::memory_order_acquire)) return false;
            {
                std::lock_guard<std::mutex> lk(chan->mu);
                chan->pieces.push_back(piece);
            }
            chan->cv.notify_one();
            return true;
        };
        req.on_heartbeat = [chan]() {
            {
                std::lock_guard<std::mutex> lk(chan->mu);
                chan->heartbeat_pending = true;
            }
            chan->cv.notify_one();
        };
        req.on_done = [chan](const orochi::SlotMetrics& m) {
            {
                std::lock_guard<std::mutex> lk(chan->mu);
                chan->metrics = m;
                chan->done    = true;
            }
            chan->cv.notify_one();
        };

        batch_sched.submit(std::move(req));
        return chan;
    }

    std::vector<std::pair<std::string, std::string>> apply_prompt_chunking(
        std::vector<std::pair<std::string, std::string>> msgs,
        const orochi::ChunkConfig& ccfg,
        int cascade_pct,
        bool preserve_warm_kv,
        orochi::ChunkResult& cres,
        std::function<void(const std::string&)> on_chunk_status,
        std::atomic<bool>* cancel_flag) {
        cres = orochi::ChunkResult{};
        if (!ccfg.enabled || msgs.empty()) return msgs;

        auto count_fn = [&](const std::string& s) -> size_t {
            if (s.empty()) return 0;
            return tok.encode(s).size();
        };

        // Preserve warm multi-turn KV prefix when only a short follow-up arrives and total context < 24K.
        if (preserve_warm_kv && !cached_text_prefix.empty() && !eng.kv.cached_toks.empty()) {
            size_t last_tok = (msgs.back().first == "user") ? count_fn(msgs.back().second) : 0;
            size_t total_tok = 0;
            for (const auto& m : msgs) total_tok += count_fn(m.second);
            if (last_tok <= ccfg.threshold_tokens && total_tok < 24000) {
                cres.orig_tokens = total_tok;
                cres.final_tokens = total_tok;
                return msgs;
            }
        }

        // Instant (<2ms) deterministic CPU 20/80 compaction — zero 30B summarization stall!
        (void)cascade_pct;
        (void)on_chunk_status;
        (void)cancel_flag;
        auto out = orochi::chunk_chat_messages(std::move(msgs), ccfg, count_fn, nullptr, cres);
        if (cres.chunked && !preserve_warm_kv) {
            cached_text_prefix.clear();
        }
        return out;
    }

    static std::string extract_last_user_prompt(const std::vector<std::pair<std::string, std::string>>& msgs) {
        for (auto it = msgs.rbegin(); it != msgs.rend(); ++it) {
            if (it->first == "user") return it->second;
        }
        return msgs.empty() ? std::string() : msgs.back().second;
    }

    static void split_think_prefix(const std::string& raw, std::string& think_prefix, std::string& ans_only) {
        static const char* const kMarkers[] = {
            "<|eom|><|start|>assistant to=user<|message|>",
            "<|eot|><|start|>assistant to=user<|message|>",
            "<channel|>",
            "</think>"
        };
        for (const char* m : kMarkers) {
            size_t pos = raw.find(m);
            if (pos != std::string::npos) {
                size_t cut = pos + std::strlen(m);
                think_prefix = raw.substr(0, cut);
                ans_only = raw.substr(cut);
                return;
            }
        }
        think_prefix.clear();
        ans_only = raw;
    }

    std::string run_patch_generation(const std::string& patch_prompt, float override_temp, int max_patch_tok,
                                     int cascade_pct, std::atomic<bool>* cancel_flag) {
        GenOptions popt;
        popt.max_tokens = std::max(64, std::min(eng.max_ctx(), max_patch_tok > 0 ? max_patch_tok : 384));
        popt.temp = std::max(0.0f, override_temp);
        popt.top_p = 0.95f;
        popt.enable_thinking = false;
        popt.enable_spec = true;
        popt.cascade_pct = cascade_pct;
        std::string pfmt = orochi::format_chat_msgs(tok, eng.model.cfg, {{"user", patch_prompt}}, false);
        std::vector<int> pids = tok.encode(pfmt);
        auto pres = eng.generate_stream(std::move(pids), tok, popt, nullptr, nullptr, cancel_flag);
        return pres.text;
    }

    static std::string format_verification_json(const orochi::PatchLoopStats& st) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "{\"ran\":%s,\"compiled_ok\":%s,\"tests_ok\":%s,"
            "\"compile_attempts\":%d,\"patches_applied\":%d,\"repeat_loops_caught\":%d,"
            "\"rollbacks\":%d,\"restored_best\":%s,\"tests_passed\":%d,\"tests_failed\":%d,"
            "\"wall_ms\":%.1f,\"engine\":\"",
            st.ran ? "true" : "false",
            st.compiled_ok ? "true" : "false",
            st.tests_ok ? "true" : "false",
            st.compile_attempts,
            st.patches_applied,
            st.repeat_loops_caught,
            st.rollbacks,
            st.restored_best ? "true" : "false",
            st.tests_passed,
            st.tests_failed,
            st.wall_ms);
        std::string out(buf);
        out += orochi::json_escape(st.engine);
        out += "\",\"badge\":\"";
        out += orochi::json_escape(st.badge);
        out += "\",\"remaining_error\":\"";
        out += orochi::json_escape(st.remaining_error);
        out += "\"}";
        return out;
    }

    std::vector<int> encode_with_kv_prefix(const std::string& formatted) const {
        if (!cached_text_prefix.empty() && !eng.kv.cached_toks.empty() &&
            formatted.size() > cached_text_prefix.size() &&
            formatted.compare(0, cached_text_prefix.size(), cached_text_prefix) == 0) {
            std::vector<int> ids = eng.kv.cached_toks;
            std::vector<int> tail = tok.encode(formatted.substr(cached_text_prefix.size()));
            ids.insert(ids.end(), tail.begin(), tail.end());
            return ids;
        }
        return tok.encode(formatted);
    }

    MetalHttpServer(MetalEngine& e, const orochi::BpeTokenizer& t, std::string mname)
        : eng(e), tok(t), model_name(std::move(mname)) {}

    ~MetalHttpServer() {
        stop_and_join_job();
        batch_sched.stop();
    }

    void stop_and_join_job() {
        job_cancel.store(true, std::memory_order_release);
        if (job_thread.joinable()) job_thread.join();
    }

    static bool send_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t n = ::send(fd, data + off, len - off, 0);
            if (n <= 0) return false;
            off += (size_t)n;
        }
        return true;
    }

    static bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

    static void send_json(int fd, const std::string& s, const char* status = "200 OK") {
        char hdr[320];
        std::snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %s\r\nContent-Type: application/json\r\nCache-Control: no-store\r\n"
            "Access-Control-Allow-Origin: *\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            status, s.size());
        send_str(fd, hdr);
        send_str(fd, s);
    }

    static int parse_int_field(const std::string& body, const std::string& key, int def_val) {
        int v = def_val;
        if (orochi::chat_json::try_top_level_int(body, key.c_str(), v)) return v;
        return def_val;
    }

    static float parse_float_field(const std::string& body, const std::string& key, float def_val) {
        double v = (double)def_val;
        if (orochi::chat_json::try_top_level_double(body, key.c_str(), v)) return (float)v;
        return def_val;
    }

    static bool parse_bool_field(const std::string& body, const std::string& key, bool def_val) {
        bool v = def_val;
        if (orochi::chat_json::try_top_level_bool(body, key.c_str(), v)) return v;
        return def_val;
    }

    static int parse_query_int(const std::string& path, const std::string& key, int def_val) {
        size_t q = path.find('?');
        if (q == std::string::npos) return def_val;
        std::string needle = key + "=";
        size_t p = path.find(needle, q);
        if (p == std::string::npos) return def_val;
        return std::atoi(path.c_str() + p + needle.size());
    }

    static bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
        std::string buf;
        char tmp[4096];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && buf.size() < 262144) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, (size_t)n);
            hdr_end = buf.find("\r\n\r\n");
        }
        if (hdr_end == std::string::npos) return false;
        std::string hdr = buf.substr(0, hdr_end);
        size_t sp1 = hdr.find(' ');
        size_t sp2 = (sp1 != std::string::npos) ? hdr.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
        method = hdr.substr(0, sp1);
        path = hdr.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t cl = 0;
        for (const char* k : {"Content-Length:", "content-length:"}) {
            size_t p = hdr.find(k);
            if (p != std::string::npos) { cl = (size_t)std::atoll(hdr.c_str() + p + 15); break; }
        }
        body = buf.substr(hdr_end + 4);
        while (body.size() < cl && body.size() < 16ULL * 1024 * 1024) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            body.append(tmp, (size_t)n);
        }
        if (body.size() > cl && cl > 0) body.resize(cl);
        return true;
    }

    void handle_chat_start(int fd, const std::string& body) {
        auto msgs = orochi::parse_messages(body);
        if (msgs.empty()) {
            send_json(fd, "{\"error\":\"Empty messages\"}", "400 Bad Request");
            return;
        }
        GenOptions gopt;
        int req_max = parse_int_field(body, "max_tokens", 0);
        gopt.max_tokens = (req_max > 0) ? std::min(eng.max_ctx(), req_max) : std::min(eng.max_ctx(), 16384);
        gopt.temp = std::max(0.0f, parse_float_field(body, "temperature", 0.0f));
        gopt.enable_thinking = parse_bool_field(body, "enable_thinking", false);
        gopt.enable_spec = parse_bool_field(body, "enable_spec", true);
        gopt.cascade_pct = std::clamp(parse_int_field(body, "cascade_pct", eng.default_cascade_pct), 10, 100);
        bool enable_verify = parse_bool_field(body, "enable_verify", false);
        orochi::ChunkConfig ccfg;
        ccfg.enabled = parse_bool_field(body, "enable_chunk", parse_bool_field(body, "chunk_5k", false));
        ccfg.threshold_tokens = (size_t)std::clamp(parse_int_field(body, "chunk_threshold", 5000), 1000, 131072);
        ccfg.peel_pct = std::clamp(parse_int_field(body, "chunk_pct", 20), 10, 50);

        stop_and_join_job();
        int cur_id = 0;
        {
            std::lock_guard<std::mutex> lk(job_mu);
            job_id++; cur_id = job_id;
            job_done = false; job_out.clear();
            job_tps = 0.0; job_pf_tps = 0.0; job_spec_avg = 0.0; job_ttft_ms = 0.0;
            job_t0 = std::chrono::steady_clock::now();
            job_tokens = 0; job_kv_reused = 0; job_ctx_used = (int)eng.kv.cached_toks.size(); job_spec_acc = 0;
            job_pf_done = 0; job_pf_total = 0;
            job_reset_seq = 0;
            job_verify_state = 0;
            job_verify_status.clear();
            job_chunk_status.clear();
        }
        job_cancel.store(false, std::memory_order_release);

        job_thread = std::thread([this, msgs, gopt, enable_verify, ccfg]() mutable {
            if (use_batch_scheduler()) {
                auto t_req = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lk(job_mu);
                    job_t0 = t_req;
                }
                std::string formatted = orochi::format_chat_msgs(tok, eng.model.cfg, msgs, gopt.enable_thinking);
                std::vector<int> ids = tok.encode(formatted);
                auto chan = submit_to_batch_scheduler(std::move(ids), gopt);
                while (true) {
                    if (job_cancel.load(std::memory_order_acquire)) {
                        chan->cancel->store(true, std::memory_order_release);
                    }
                    std::deque<std::string> local_pieces;
                    bool is_done = false;
                    {
                        std::unique_lock<std::mutex> lk(chan->mu);
                        chan->cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                            return !chan->pieces.empty() || chan->done || job_cancel.load(std::memory_order_acquire);
                        });
                        local_pieces.swap(chan->pieces);
                        is_done = chan->done;
                    }
                    if (!local_pieces.empty()) {
                        std::lock_guard<std::mutex> lk(job_mu);
                        if (job_ttft_ms <= 0.0) {
                            job_ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req).count();
                        }
                        for (const auto& p : local_pieces) {
                            job_out += p;
                            job_tokens++;
                        }
                        double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req).count());
                        job_tps = (double)job_tokens / dt;
                    }
                    if (is_done) {
                        orochi::SlotMetrics m{};
                        {
                            std::lock_guard<std::mutex> lk(chan->mu);
                            m = chan->metrics;
                        }
                        std::lock_guard<std::mutex> lk(job_mu);
                        job_tokens = m.gen_toks;
                        job_tps = m.dec_tps;
                        job_pf_tps = m.pf_tps;
                        job_ctx_used = m.ctx_used;
                        job_ttft_ms = m.ttft_ms;
                        job_done = true;
                        break;
                    }
                }
                return;
            }

            std::lock_guard<std::mutex> glk(gpu_mu);
            auto t_req = std::chrono::steady_clock::now();
            {
                std::lock_guard<std::mutex> lk(job_mu);
                job_t0 = t_req;
            }
            orochi::ChunkResult cres;
            if (ccfg.enabled) {
                msgs = apply_prompt_chunking(
                    std::move(msgs), ccfg, gopt.cascade_pct, true, cres,
                    [&](const std::string& st) {
                        std::lock_guard<std::mutex> lk(job_mu);
                        job_chunk_status = st;
                    },
                    &job_cancel);
                if (cres.chunked) {
                    {
                        std::lock_guard<std::mutex> lk(job_mu);
                        job_chunk_status = cres.summary;
                    }
                    printf("[OROCHI CHUNK] %s (wall=%.0fms)\n", cres.summary.c_str(), cres.wall_ms);
                    fflush(stdout);
                } else {
                    std::lock_guard<std::mutex> lk(job_mu);
                    job_chunk_status.clear();
                }
            }
            std::string formatted = orochi::format_chat_msgs(tok, eng.model.cfg, msgs, gopt.enable_thinking);
            std::vector<int> ids = encode_with_kv_prefix(formatted);
            auto res = eng.generate_stream(
                std::move(ids), tok, gopt,
                [&](const std::string& piece, int gen_n, double cur_tps, int spec_acc) {
                    std::lock_guard<std::mutex> lk(job_mu);
                    if (job_ttft_ms <= 0.0) {
                        job_ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req).count();
                    }
                    job_out += piece;
                    job_tokens = gen_n;
                    job_tps = cur_tps;
                    job_spec_acc = spec_acc;
                    job_spec_avg = eng.spec.stats.avg_accept();
                    job_ctx_used = (int)eng.kv.cached_toks.size();
                },
                [&](int pf_done, int pf_total, double pf_tps, int kv_reused) {
                    std::lock_guard<std::mutex> lk(job_mu);
                    job_pf_done = pf_done;
                    job_pf_total = pf_total;
                    job_pf_tps = pf_tps;
                    job_kv_reused = kv_reused;
                },
                &job_cancel);
            if (!res.cancelled && res.ctx_used == (int)eng.kv.cached_toks.size()) {
                cached_text_prefix = formatted + res.text;
            } else {
                cached_text_prefix.clear();
            }

            double final_ttft = 0.0;
            {
                std::lock_guard<std::mutex> lk(job_mu);
                job_tokens = res.gen_toks;
                job_tps = res.dec_tps;
                job_pf_tps = res.pf_tps;
                job_kv_reused = res.kv_reused;
                job_ctx_used = res.ctx_used;
                job_spec_acc = res.spec.accepted_toks;
                job_spec_avg = res.spec.avg_accept();
                final_ttft = job_ttft_ms;
            }

            if (!res.cancelled && enable_verify) {
                std::string think_prefix, ans_only;
                split_think_prefix(res.text, think_prefix, ans_only);
                std::string last_user_prompt = extract_last_user_prompt(msgs);
                orochi::PatchLoopConfig cfg;
                bool patch_gen_called = false;
                auto gen_patch_fn = [&](const std::string& patch_prompt, float override_temp, int max_patch_tok) -> std::string {
                    patch_gen_called = true;
                    return run_patch_generation(patch_prompt, override_temp, max_patch_tok, gopt.cascade_pct, &job_cancel);
                };
                auto on_status = [&](const std::string& status_msg) {
                    std::lock_guard<std::mutex> lk(job_mu);
                    job_verify_state = 1;
                    job_verify_status = status_msg;
                };
                auto plr = orochi::run_compiler_patch_loop(ans_only, last_user_prompt, cfg, gen_patch_fn, on_status, &job_cancel);
                if (patch_gen_called) {
                    cached_text_prefix.clear();
                }
                if (plr.stats.ran) {
                    {
                        std::lock_guard<std::mutex> lk(job_mu);
                        if (plr.final_text != ans_only) {
                            job_out = think_prefix + plr.final_text;
                            job_reset_seq++;
                        }
                        job_verify_status = plr.stats.badge;
                        job_verify_state = plr.stats.tests_ok ? 2 : 3;
                    }
                    printf("[OROCHI PATCHLOOP] engine=%s ok=%d compiled=%d attempts=%d patches=%d repeats=%d rollbacks=%d best=%d wall=%.0fms | %s\n",
                           plr.stats.engine.c_str(), plr.stats.tests_ok ? 1 : 0, plr.stats.compiled_ok ? 1 : 0,
                           plr.stats.compile_attempts, plr.stats.patches_applied, plr.stats.repeat_loops_caught,
                           plr.stats.rollbacks, plr.stats.restored_best ? 1 : 0, plr.stats.wall_ms,
                           plr.stats.badge.c_str());
                    fflush(stdout);
                } else {
                    std::lock_guard<std::mutex> lk(job_mu);
                    job_verify_state = 0;
                    job_verify_status.clear();
                }
            }

            {
                std::lock_guard<std::mutex> lk(job_mu);
                job_done = true;
            }
            printf("[OROCHI METAL SERVE] reused=%d pf=%d (%.1f t/s) ttft=%.0fms | gen=%d tok @ %.2f tok/s (spec=+%d, avg=%.2f) | ctx=%d/%d\n",
                   res.kv_reused, res.prompt_toks - res.kv_reused, res.pf_tps, final_ttft,
                   res.gen_toks, res.dec_tps, res.spec.accepted_toks, res.spec.avg_accept(),
                   res.ctx_used, eng.max_ctx());
            fflush(stdout);
        });

        char js[128];
        std::snprintf(js, sizeof(js), "{\"job\":%d}", cur_id);
        send_json(fd, js);
    }

    void handle_chat_poll(int fd, const std::string& path) {
        int qjob = parse_query_int(path, "job", 0);
        int qoff = std::max(0, parse_query_int(path, "off", 0));
        int qrseq = parse_query_int(path, "rseq", 0);
        std::string delta;
        size_t next_off = 0;
        int reset_seq = 0;
        bool done = true;
        double tps = 0.0, pf_tps = 0.0, spec_avg = 0.0, ttft_ms = 0.0, elapsed_ms = 0.0;
        int tokens = 0, kv_reused = 0, ctx_used = 0, spec_acc = 0, pf_done = 0, pf_total = 0;
        int verify_state = 0;
        std::string verify_status;
        std::string chunk_status;
        {
            std::lock_guard<std::mutex> lk(job_mu);
            if (qjob == job_id) {
                reset_seq = job_reset_seq;
                bool need_reset = (qrseq != job_reset_seq);
                size_t eff_off = need_reset ? 0 : (((size_t)qoff <= job_out.size()) ? (size_t)qoff : 0);
                if (eff_off < job_out.size()) delta = job_out.substr(eff_off);
                next_off = job_out.size();
                done = job_done; tps = job_tps; pf_tps = job_pf_tps; spec_avg = job_spec_avg;
                ttft_ms = job_ttft_ms;
                elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job_t0).count();
                tokens = job_tokens; kv_reused = job_kv_reused; ctx_used = job_ctx_used; spec_acc = job_spec_acc;
                pf_done = job_pf_done; pf_total = job_pf_total;
                verify_state = job_verify_state;
                verify_status = job_verify_status;
                chunk_status = job_chunk_status;
            }
        }
        std::string esc = orochi::json_escape(delta);
        std::string vstat_esc = orochi::json_escape(verify_status);
        std::string cstat_esc = orochi::json_escape(chunk_status);
        char tail[512];
        std::snprintf(tail, sizeof(tail),
            "\",\"next_off\":%zu,\"reset_seq\":%d,\"done\":%s,\"tps\":%.2f,\"pf_tps\":%.1f,\"ttft_ms\":%.1f,\"elapsed_ms\":%.1f,\"tokens\":%d,\"kv_reused\":%d,\"ctx_used\":%d,\"ctx_limit\":%d,\"spec_acc\":%d,\"spec_avg\":%.2f,\"pf_done\":%d,\"pf_total\":%d,\"verify_state\":%d,\"verify_status\":\"",
            next_off, reset_seq, done ? "true" : "false", tps, pf_tps, ttft_ms, elapsed_ms, tokens, kv_reused, ctx_used, eng.max_ctx(), spec_acc, spec_avg, pf_done, pf_total, verify_state);
        send_json(fd, std::string("{\"delta\":\"") + esc + tail + vstat_esc + "\",\"chunk_status\":\"" + cstat_esc + "\"}");
    }

    // OpenAI-compatible GET /v1/models
    void handle_v1_models(int fd) {
        long long ts = (long long)std::time(nullptr);
        std::string js = "{\"object\":\"list\",\"data\":[{\"id\":\"" + orochi::json_escape(model_name)
                       + "\",\"object\":\"model\",\"created\":" + std::to_string(ts)
                       + ",\"owned_by\":\"orochi-metal\"}]}";
        send_json(fd, js);
    }

    // OpenAI-compatible POST /v1/chat/completions (runs in worker thread so /health stays responsive)
    void handle_v1_chat_completions(int cfd, std::string body) {
        auto msgs = orochi::parse_messages(body);
        auto tools = orochi::parse_openai_tools(body);
        if (msgs.empty()) {
            send_json(cfd, "{\"error\":{\"message\":\"messages array is required\",\"type\":\"invalid_request_error\"}}", "400 Bad Request");
            ::close(cfd);
            return;
        }
        GenOptions gopt;
        int req_max = parse_int_field(body, "max_tokens", 0);
        gopt.max_tokens = (req_max > 0) ? std::min(eng.max_ctx(), req_max) : std::min(eng.max_ctx(), 16384);
        int req_mct = parse_int_field(body, "max_completion_tokens", 0);
        if (req_mct > 0) {
            gopt.max_tokens = std::max(1, std::min(eng.max_ctx(), req_mct));
        }
        gopt.temp = std::max(0.0f, parse_float_field(body, "temperature", 0.0f));
        gopt.top_p = std::clamp(parse_float_field(body, "top_p", 0.95f), 0.05f, 1.0f);
        gopt.enable_thinking = orochi::parse_request_think_flag(body);
        gopt.enable_spec = parse_bool_field(body, "enable_spec", true);
        gopt.cascade_pct = std::clamp(parse_int_field(body, "cascade_pct", eng.default_cascade_pct), 10, 100);
        bool stream = parse_bool_field(body, "stream", false);
        bool do_verify = parse_bool_field(body, "verify", false) || parse_bool_field(body, "enable_verify", false);
        orochi::PatchLoopConfig vcfg;
        vcfg.enabled = do_verify;
        int req_max_patches = parse_int_field(body, "max_patches", -1);
        if (req_max_patches < 0) req_max_patches = parse_int_field(body, "max_total_patches", 4);
        vcfg.max_total_patches = std::clamp(req_max_patches, 0, 12);
        vcfg.max_retries_per_error = std::clamp(parse_int_field(body, "max_retries_per_error", 2), 0, 6);
        orochi::ChunkConfig ccfg;
        ccfg.enabled = parse_bool_field(body, "chunk_5k", parse_bool_field(body, "enable_chunk", false));
        ccfg.threshold_tokens = (size_t)std::clamp(parse_int_field(body, "chunk_threshold", 5000), 1000, 131072);
        ccfg.peel_pct = std::clamp(parse_int_field(body, "chunk_pct", 20), 10, 50);

        std::thread([this, cfd, msgs = std::move(msgs), tools = std::move(tools), gopt, stream, do_verify, vcfg, ccfg]() mutable {
            if (use_batch_scheduler()) {
                long long ts = (long long)std::time(nullptr);
                std::string cid = "chatcmpl-orochi-" + std::to_string(ts);
                std::string m_esc = orochi::json_escape(model_name);

                orochi::ChunkResult cres;
                if (ccfg.enabled) {
                    msgs = apply_prompt_chunking(std::move(msgs), ccfg, gopt.cascade_pct, false, cres, nullptr, nullptr);
                }

                std::string formatted = orochi::format_chat_msgs(tok, eng.model.cfg, msgs, gopt.enable_thinking, tools);
                const bool is_harmony = orochi::is_harmony_tokenizer(tok);
                const bool start_in_reasoning = orochi::prompt_starts_in_reasoning(formatted);
                std::vector<int> ids = tok.encode(formatted);
                auto chan = submit_to_batch_scheduler(std::move(ids), gopt);

                if (stream) {
                    const char* sse_hdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n";
                    if (!send_str(cfd, sse_hdr)) {
                        chan->cancel->store(true, std::memory_order_release);
                        ::close(cfd);
                        return;
                    }
                    std::string role_chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                           + std::to_string(ts) + ",\"model\":\"" + m_esc
                                           + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(cfd, role_chunk)) {
                        chan->cancel->store(true, std::memory_order_release);
                        ::close(cfd);
                        return;
                    }

                    orochi::StreamChannelSplitter splitter(start_in_reasoning, is_harmony);
                    bool conn_broken = false;
                    auto emit_delta = [&](const char* field_name, const std::string& chunk_txt) {
                        if (chunk_txt.empty() || conn_broken) return;
                        std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                          + std::to_string(ts) + ",\"model\":\"" + m_esc
                                          + "\",\"choices\":[{\"index\":0,\"delta\":{\"" + std::string(field_name) + "\":\""
                                          + orochi::json_escape(chunk_txt) + "\"},\"finish_reason\":null}]}\n\n";
                        if (!send_str(cfd, chunk)) {
                            conn_broken = true;
                            chan->cancel->store(true, std::memory_order_release);
                        }
                    };

                    auto last_io = std::chrono::steady_clock::now();
                    while (!conn_broken) {
                        std::deque<std::string> local_pieces;
                        bool send_hb = false;
                        bool is_done = false;
                        {
                            std::unique_lock<std::mutex> lk(chan->mu);
                            chan->cv.wait_for(lk, std::chrono::milliseconds(100), [&]() {
                                return !chan->pieces.empty() || chan->heartbeat_pending || chan->done;
                            });
                            local_pieces.swap(chan->pieces);
                            send_hb = chan->heartbeat_pending;
                            chan->heartbeat_pending = false;
                            is_done = chan->done;
                        }

                        if (socket_is_closed(cfd)) {
                            conn_broken = true;
                            chan->cancel->store(true, std::memory_order_release);
                            break;
                        }

                        for (const auto& piece : local_pieces) {
                            std::string out_r, out_c;
                            splitter.push(piece, out_r, out_c);
                            if (!out_r.empty()) emit_delta("reasoning_content", out_r);
                            if (!out_c.empty()) emit_delta("content", out_c);
                            if (conn_broken) break;
                            last_io = std::chrono::steady_clock::now();
                        }
                        if (conn_broken) break;

                        if (is_done) break;

                        auto now = std::chrono::steady_clock::now();
                        if (send_hb || std::chrono::duration<double, std::milli>(now - last_io).count() >= 1500.0) {
                            if (!send_str(cfd, ": keep-alive\n\n")) {
                                conn_broken = true;
                                chan->cancel->store(true, std::memory_order_release);
                                break;
                            }
                            last_io = now;
                        }
                    }

                    orochi::SlotMetrics m{};
                    {
                        std::lock_guard<std::mutex> lk(chan->mu);
                        m = chan->metrics;
                    }
                    if (!conn_broken) {
                        std::string out_r, out_c;
                        splitter.flush(out_r, out_c);
                        if (!out_r.empty()) emit_delta("reasoning_content", out_r);
                        if (!out_c.empty()) emit_delta("content", out_c);
                    }
                    if (!conn_broken) {
                        const char* fr = m.hit_eos ? "stop" : "length";
                        std::string fin = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                        + std::to_string(ts) + ",\"model\":\"" + m_esc
                                        + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr
                                        + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(m.prompt_toks)
                                        + ",\"completion_tokens\":" + std::to_string(m.gen_toks)
                                        + ",\"total_tokens\":" + std::to_string(m.prompt_toks + m.gen_toks)
                                        + "}}\n\ndata: [DONE]\n\n";
                        send_str(cfd, fin);
                    }
                    printf("[OROCHI METAL /v1 slot=%d] stream=true pf=%d (%.1f t/s) ttft=%.0fms | gen=%d tok @ %.2f tok/s%s\n",
                           m.slot_id, m.prompt_toks, m.pf_tps, m.ttft_ms, m.gen_toks, m.dec_tps,
                           conn_broken ? " [CANCELLED]" : "");
                    fflush(stdout);
                } else {
                    while (true) {
                        bool is_done = false;
                        {
                            std::unique_lock<std::mutex> lk(chan->mu);
                            chan->cv.wait_for(lk, std::chrono::milliseconds(150), [&]() { return chan->done; });
                            is_done = chan->done;
                        }
                        if (is_done) break;
                        if (socket_is_closed(cfd)) {
                            chan->cancel->store(true, std::memory_order_release);
                            ::close(cfd);
                            return;
                        }
                    }
                    orochi::SlotMetrics m{};
                    {
                        std::lock_guard<std::mutex> lk(chan->mu);
                        m = chan->metrics;
                    }
                    std::string reasoning_out, content_out;
                    orochi::split_reasoning_and_content(m.full_text, start_in_reasoning, is_harmony, reasoning_out, content_out);
                    std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + orochi::json_escape(content_out) + "\"";
                    if (!reasoning_out.empty()) {
                        msg_json += ",\"reasoning_content\":\"" + orochi::json_escape(reasoning_out) + "\"";
                    }
                    msg_json += "}";
                    const char* fr = m.hit_eos ? "stop" : "length";
                    char stats_buf[256];
                    std::snprintf(stats_buf, sizeof(stats_buf),
                        ",\"timings\":{\"prompt_per_second\":%.2f,\"predicted_per_second\":%.2f,\"ttft_ms\":%.1f,\"slot_id\":%d}",
                        m.pf_tps, m.dec_tps, m.ttft_ms, m.slot_id);
                    std::string js = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion\",\"created\":"
                                   + std::to_string(ts) + ",\"model\":\"" + m_esc
                                   + "\",\"choices\":[{\"index\":0,\"message\":" + msg_json
                                   + ",\"finish_reason\":\"" + fr
                                   + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(m.prompt_toks)
                                   + ",\"completion_tokens\":" + std::to_string(m.gen_toks)
                                   + ",\"total_tokens\":" + std::to_string(m.prompt_toks + m.gen_toks)
                                   + "}" + stats_buf + "}";
                    send_json(cfd, js);
                    printf("[OROCHI METAL /v1 slot=%d] stream=false pf=%d (%.1f t/s) ttft=%.0fms | gen=%d tok @ %.2f tok/s\n",
                           m.slot_id, m.prompt_toks, m.pf_tps, m.ttft_ms, m.gen_toks, m.dec_tps);
                    fflush(stdout);
                }
                ::close(cfd);
                return;
            }

            stop_and_join_job();
            std::lock_guard<std::mutex> glk(gpu_mu);

            long long ts = (long long)std::time(nullptr);
            std::string cid = "chatcmpl-orochi-" + std::to_string(ts);
            std::string m_esc = orochi::json_escape(model_name);

            orochi::ChunkResult cres;
            if (ccfg.enabled) {
                msgs = apply_prompt_chunking(std::move(msgs), ccfg, gopt.cascade_pct, false, cres, nullptr, nullptr);
                if (cres.chunked) {
                    printf("[OROCHI CHUNK /v1] %s (wall=%.0fms)\n", cres.summary.c_str(), cres.wall_ms);
                    fflush(stdout);
                }
            }

            std::string formatted = orochi::format_chat_msgs(tok, eng.model.cfg, msgs, gopt.enable_thinking, tools);
            const bool is_harmony = orochi::is_harmony_tokenizer(tok);
            const bool start_in_reasoning = orochi::prompt_starts_in_reasoning(formatted);
            std::vector<int> ids = tok.encode(formatted);
            std::atomic<bool> conn_closed{false};

            if (stream) {
                const char* sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                if (!send_str(cfd, sse_hdr)) { ::close(cfd); return; }

                std::string role_chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                       + std::to_string(ts) + ",\"model\":\"" + m_esc
                                       + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                if (!send_str(cfd, role_chunk)) { ::close(cfd); return; }

                orochi::StreamChannelSplitter splitter(start_in_reasoning, is_harmony);
                auto emit_delta = [&](const char* field_name, const std::string& chunk_txt) {
                    if (chunk_txt.empty() || conn_closed.load(std::memory_order_acquire)) return;
                    std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                      + std::to_string(ts) + ",\"model\":\"" + m_esc
                                      + "\",\"choices\":[{\"index\":0,\"delta\":{\"" + std::string(field_name) + "\":\""
                                      + orochi::json_escape(chunk_txt) + "\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(cfd, chunk)) conn_closed.store(true, std::memory_order_release);
                };

                auto res = eng.generate_stream(
                    std::move(ids), tok, gopt,
                    [&](const std::string& piece, int, double, int) {
                        std::string out_r, out_c;
                        splitter.push(piece, out_r, out_c);
                        if (!out_r.empty()) emit_delta("reasoning_content", out_r);
                        if (!out_c.empty()) emit_delta("content", out_c);
                    },
                    nullptr, &conn_closed);

                if (!conn_closed.load(std::memory_order_acquire)) {
                    std::string out_r, out_c;
                    splitter.flush(out_r, out_c);
                    if (!out_r.empty()) emit_delta("reasoning_content", out_r);
                    if (!out_c.empty()) emit_delta("content", out_c);
                }

                if (!conn_closed.load(std::memory_order_acquire)) {
                    const char* fr = res.hit_eos ? "stop" : "length";
                    std::string fin = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                    + std::to_string(ts) + ",\"model\":\"" + m_esc
                                    + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr
                                    + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(res.prompt_toks)
                                    + ",\"completion_tokens\":" + std::to_string(res.gen_toks)
                                    + ",\"total_tokens\":" + std::to_string(res.prompt_toks + res.gen_toks)
                                    + "}}\n\ndata: [DONE]\n\n";
                    send_str(cfd, fin);
                }
                printf("[OROCHI METAL /v1] stream=true pf=%d (%.1f t/s) | gen=%d tok @ %.2f tok/s (spec=+%d)\n",
                       res.prompt_toks, res.pf_tps, res.gen_toks, res.dec_tps, res.spec.accepted_toks);
                fflush(stdout);
            } else {
                auto res = eng.generate_stream(std::move(ids), tok, gopt, nullptr, nullptr, nullptr);
                std::string final_raw = res.text;
                std::string verify_json;
                if (do_verify) {
                    std::string think_prefix, ans_only;
                    split_think_prefix(res.text, think_prefix, ans_only);
                    std::string last_user = extract_last_user_prompt(msgs);
                    bool patch_gen_called = false;
                    auto gen_patch_fn = [&](const std::string& patch_prompt, float override_temp, int max_patch_tok) -> std::string {
                        patch_gen_called = true;
                        return run_patch_generation(patch_prompt, override_temp, max_patch_tok, gopt.cascade_pct, nullptr);
                    };
                    auto plr = orochi::run_compiler_patch_loop(ans_only, last_user, vcfg, gen_patch_fn, nullptr, nullptr);
                    if (patch_gen_called) {
                        cached_text_prefix.clear();
                    }
                    if (plr.stats.ran) {
                        if (plr.final_text != ans_only) {
                            final_raw = think_prefix + plr.final_text;
                        }
                        printf("[OROCHI PATCHLOOP] engine=%s ok=%d compiled=%d attempts=%d patches=%d repeats=%d rollbacks=%d best=%d wall=%.0fms | %s\n",
                               plr.stats.engine.c_str(), plr.stats.tests_ok ? 1 : 0, plr.stats.compiled_ok ? 1 : 0,
                               plr.stats.compile_attempts, plr.stats.patches_applied, plr.stats.repeat_loops_caught,
                               plr.stats.rollbacks, plr.stats.restored_best ? 1 : 0, plr.stats.wall_ms,
                               plr.stats.badge.c_str());
                        fflush(stdout);
                    }
                    verify_json = ",\"verification\":" + format_verification_json(plr.stats);
                }
                std::string reasoning_out, content_out;
                orochi::split_reasoning_and_content(final_raw, start_in_reasoning, is_harmony, reasoning_out, content_out);
                std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + orochi::json_escape(content_out) + "\"";
                if (!reasoning_out.empty()) {
                    msg_json += ",\"reasoning_content\":\"" + orochi::json_escape(reasoning_out) + "\"";
                }
                msg_json += "}";
                const char* fr = res.hit_eos ? "stop" : "length";
                char stats_buf[256];
                std::snprintf(stats_buf, sizeof(stats_buf),
                    ",\"timings\":{\"prompt_per_second\":%.2f,\"predicted_per_second\":%.2f,\"spec_accepted\":%d}",
                    res.pf_tps, res.dec_tps, res.spec.accepted_toks);
                std::string js = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion\",\"created\":"
                               + std::to_string(ts) + ",\"model\":\"" + m_esc
                               + "\",\"choices\":[{\"index\":0,\"message\":" + msg_json
                               + ",\"finish_reason\":\"" + fr
                               + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(res.prompt_toks)
                               + ",\"completion_tokens\":" + std::to_string(res.gen_toks)
                               + ",\"total_tokens\":" + std::to_string(res.prompt_toks + res.gen_toks)
                               + "}" + stats_buf + verify_json + "}";
                send_json(cfd, js);
                printf("[OROCHI METAL /v1] stream=false pf=%d (%.1f t/s) | gen=%d tok @ %.2f tok/s (spec=+%d)\n",
                       res.prompt_toks, res.pf_tps, res.gen_toks, res.dec_tps, res.spec.accepted_toks);
                fflush(stdout);
            }
            ::close(cfd);
        }).detach();
    }

    // Helper: extract top-level Anthropic "system" prompt (string or [{"type":"text","text":"..."}])
    static std::string parse_anthropic_system(const std::string& body) {
        size_t p = body.find("\"system\"");
        if (p == std::string::npos) return "";
        p = body.find(':', p + 8);
        if (p == std::string::npos) return "";
        p++;
        while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) p++;
        if (p >= body.size()) return "";
        auto read_json_str = [&](size_t& i) -> std::string {
            std::string out;
            if (i >= body.size() || body[i] != '"') return out;
            i++;
            while (i < body.size() && body[i] != '"') {
                if (body[i] == '\\' && i + 1 < body.size()) {
                    char c = body[++i];
                    if (c == 'n') out.push_back('\n');
                    else if (c == 'r') out.push_back('\r');
                    else if (c == 't') out.push_back('\t');
                    else out.push_back(c);
                } else {
                    out.push_back(body[i]);
                }
                i++;
            }
            if (i < body.size() && body[i] == '"') i++;
            return out;
        };
        if (body[p] == '"') return read_json_str(p);
        if (body[p] == '[') {
            std::string acc;
            size_t end = body.find(']', p);
            if (end == std::string::npos) end = body.size();
            size_t cur = p;
            while ((cur = body.find("\"text\"", cur)) != std::string::npos && cur < end) {
                cur = body.find(':', cur + 6);
                if (cur == std::string::npos || cur >= end) break;
                cur++;
                while (cur < end && (body[cur] == ' ' || body[cur] == '\t')) cur++;
                if (cur < end && body[cur] == '"') {
                    if (!acc.empty()) acc += "\n";
                    acc += read_json_str(cur);
                }
            }
            return acc;
        }
        return "";
    }

    // Anthropic-compatible POST /v1/messages (Claude Code / OpenCode / OpenClaw ready!)
    void handle_v1_messages(int cfd, std::string body) {
        auto msgs = orochi::parse_messages(body);
        auto tools = orochi::parse_openai_tools(body);
        std::string sys_txt = parse_anthropic_system(body);
        if (!sys_txt.empty()) {
            msgs.insert(msgs.begin(), {"system", sys_txt});
        }
        if (msgs.empty()) {
            send_json(cfd, "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"messages array is required\"}}", "400 Bad Request");
            ::close(cfd);
            return;
        }
        GenOptions gopt;
        int req_max = parse_int_field(body, "max_tokens", 0);
        gopt.max_tokens = (req_max > 0) ? std::min(eng.max_ctx(), req_max) : std::min(eng.max_ctx(), 16384);
        gopt.temp = std::max(0.0f, parse_float_field(body, "temperature", 0.0f));
        gopt.top_p = std::clamp(parse_float_field(body, "top_p", 0.95f), 0.05f, 1.0f);
        gopt.enable_thinking = orochi::parse_request_think_flag(body);
        gopt.enable_spec = parse_bool_field(body, "enable_spec", true);
        gopt.cascade_pct = std::clamp(parse_int_field(body, "cascade_pct", eng.default_cascade_pct), 10, 100);
        bool stream = parse_bool_field(body, "stream", false);

        std::thread([this, cfd, msgs = std::move(msgs), tools = std::move(tools), gopt, stream]() {
            if (use_batch_scheduler()) {
                long long ts = (long long)std::time(nullptr);
                std::string mid = "msg_orochi_" + std::to_string(ts);
                std::string m_esc = orochi::json_escape(model_name);

                std::string formatted = orochi::format_chat_msgs(tok, eng.model.cfg, msgs, gopt.enable_thinking, tools);
                const bool is_harmony = orochi::is_harmony_tokenizer(tok);
                const bool start_in_reasoning = orochi::prompt_starts_in_reasoning(formatted);
                std::vector<int> ids = tok.encode(formatted);
                int prompt_toks = (int)ids.size();
                auto chan = submit_to_batch_scheduler(std::move(ids), gopt);

                if (stream) {
                    const char* sse_hdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n";
                    if (!send_str(cfd, sse_hdr)) {
                        chan->cancel->store(true, std::memory_order_release);
                        ::close(cfd);
                        return;
                    }
                    std::string ev0 =
                        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + mid
                        + "\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"" + m_esc
                        + "\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":"
                        + std::to_string(prompt_toks) + ",\"output_tokens\":0}}}\n\n"
                        + "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
                    if (!send_str(cfd, ev0)) {
                        chan->cancel->store(true, std::memory_order_release);
                        ::close(cfd);
                        return;
                    }

                    orochi::StreamChannelSplitter splitter(start_in_reasoning, is_harmony);
                    bool conn_broken = false;
                    auto emit_text = [&](const std::string& txt) {
                        if (txt.empty() || conn_broken) return;
                        std::string ev =
                            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\""
                            + orochi::json_escape(txt) + "\"}}\n\n";
                        if (!send_str(cfd, ev)) {
                            conn_broken = true;
                            chan->cancel->store(true, std::memory_order_release);
                        }
                    };

                    auto last_io = std::chrono::steady_clock::now();
                    while (!conn_broken) {
                        std::deque<std::string> local_pieces;
                        bool send_hb = false;
                        bool is_done = false;
                        {
                            std::unique_lock<std::mutex> lk(chan->mu);
                            chan->cv.wait_for(lk, std::chrono::milliseconds(100), [&]() {
                                return !chan->pieces.empty() || chan->heartbeat_pending || chan->done;
                            });
                            local_pieces.swap(chan->pieces);
                            send_hb = chan->heartbeat_pending;
                            chan->heartbeat_pending = false;
                            is_done = chan->done;
                        }
                        if (socket_is_closed(cfd)) {
                            conn_broken = true;
                            chan->cancel->store(true, std::memory_order_release);
                            break;
                        }
                        for (const auto& piece : local_pieces) {
                            std::string out_r, out_c;
                            splitter.push(piece, out_r, out_c);
                            if (!out_c.empty()) emit_text(out_c);
                            if (conn_broken) break;
                            last_io = std::chrono::steady_clock::now();
                        }
                        if (conn_broken || is_done) break;
                        auto now = std::chrono::steady_clock::now();
                        if (send_hb || std::chrono::duration<double, std::milli>(now - last_io).count() >= 1500.0) {
                            if (!send_str(cfd, ": keep-alive\n\n")) {
                                conn_broken = true;
                                chan->cancel->store(true, std::memory_order_release);
                                break;
                            }
                            last_io = now;
                        }
                    }

                    orochi::SlotMetrics m{};
                    {
                        std::lock_guard<std::mutex> lk(chan->mu);
                        m = chan->metrics;
                    }
                    if (!conn_broken) {
                        std::string out_r, out_c;
                        splitter.flush(out_r, out_c);
                        if (!out_c.empty()) emit_text(out_c);
                        const char* sr = m.hit_eos ? "end_turn" : "max_tokens";
                        std::string fin =
                            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
                            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" + std::string(sr)
                            + "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":" + std::to_string(m.gen_toks) + "}}\n\n"
                            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                        send_str(cfd, fin);
                    }
                    ::close(cfd);
                    return;
                } else {
                    while (true) {
                        bool is_done = false;
                        {
                            std::unique_lock<std::mutex> lk(chan->mu);
                            chan->cv.wait_for(lk, std::chrono::milliseconds(150), [&]() { return chan->done; });
                            is_done = chan->done;
                        }
                        if (is_done) break;
                        if (socket_is_closed(cfd)) {
                            chan->cancel->store(true, std::memory_order_release);
                            ::close(cfd);
                            return;
                        }
                    }
                    orochi::SlotMetrics m{};
                    {
                        std::lock_guard<std::mutex> lk(chan->mu);
                        m = chan->metrics;
                    }
                    std::string reasoning_out, content_out;
                    orochi::split_reasoning_and_content(m.full_text, start_in_reasoning, is_harmony, reasoning_out, content_out);
                    const char* sr = m.hit_eos ? "end_turn" : "max_tokens";
                    std::string js = "{\"id\":\"" + mid + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + m_esc
                                   + "\",\"content\":[{\"type\":\"text\",\"text\":\"" + orochi::json_escape(content_out)
                                   + "\"}],\"stop_reason\":\"" + sr + "\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":"
                                   + std::to_string(m.prompt_toks) + ",\"output_tokens\":" + std::to_string(m.gen_toks) + "}}";
                    send_json(cfd, js);
                    ::close(cfd);
                    return;
                }
            }

            stop_and_join_job();
            std::lock_guard<std::mutex> glk(gpu_mu);

            long long ts = (long long)std::time(nullptr);
            std::string mid = "msg_orochi_" + std::to_string(ts);
            std::string m_esc = orochi::json_escape(model_name);

            std::string formatted = orochi::format_chat_msgs(tok, eng.model.cfg, msgs, gopt.enable_thinking, tools);
            const bool is_harmony = orochi::is_harmony_tokenizer(tok);
            const bool start_in_reasoning = orochi::prompt_starts_in_reasoning(formatted);
            std::vector<int> ids = tok.encode(formatted);
            int prompt_toks = (int)ids.size();
            std::atomic<bool> conn_closed{false};

            if (stream) {
                const char* sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                if (!send_str(cfd, sse_hdr)) { ::close(cfd); return; }

                std::string ev0 =
                    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + mid
                    + "\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"" + m_esc
                    + "\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":"
                    + std::to_string(prompt_toks) + ",\"output_tokens\":0}}}\n\n"
                    + "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
                if (!send_str(cfd, ev0)) { ::close(cfd); return; }

                orochi::StreamChannelSplitter splitter(start_in_reasoning, is_harmony);
                auto emit_text = [&](const std::string& txt) {
                    if (txt.empty() || conn_closed.load(std::memory_order_acquire)) return;
                    std::string ev =
                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\""
                        + orochi::json_escape(txt) + "\"}}\n\n";
                    if (!send_str(cfd, ev)) conn_closed.store(true, std::memory_order_release);
                };

                auto res = eng.generate_stream(
                    std::move(ids), tok, gopt,
                    [&](const std::string& piece, int, double, int) {
                        std::string out_r, out_c;
                        splitter.push(piece, out_r, out_c);
                        if (!out_c.empty()) emit_text(out_c);
                    },
                    nullptr, &conn_closed);

                if (!conn_closed.load(std::memory_order_acquire)) {
                    std::string out_r, out_c;
                    splitter.flush(out_r, out_c);
                    if (!out_c.empty()) emit_text(out_c);
                }

                if (!conn_closed.load(std::memory_order_acquire)) {
                    const char* sr = res.hit_eos ? "end_turn" : "max_tokens";
                    std::string fin =
                        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
                        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" + std::string(sr)
                        + "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":" + std::to_string(res.gen_toks) + "}}\n\n"
                        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                    send_str(cfd, fin);
                }
                printf("[OROCHI METAL /v1/messages] stream=true pf=%d (%.1f t/s) | gen=%d tok @ %.2f tok/s (spec=+%d)\n",
                       res.prompt_toks, res.pf_tps, res.gen_toks, res.dec_tps, res.spec.accepted_toks);
                fflush(stdout);
            } else {
                auto res = eng.generate_stream(std::move(ids), tok, gopt, nullptr, nullptr, nullptr);
                std::string reasoning_out, content_out;
                orochi::split_reasoning_and_content(res.text, start_in_reasoning, is_harmony, reasoning_out, content_out);
                const char* sr = res.hit_eos ? "end_turn" : "max_tokens";
                std::string js = "{\"id\":\"" + mid + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + m_esc
                               + "\",\"content\":[{\"type\":\"text\",\"text\":\"" + orochi::json_escape(content_out)
                               + "\"}],\"stop_reason\":\"" + sr + "\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":"
                               + std::to_string(res.prompt_toks) + ",\"output_tokens\":" + std::to_string(res.gen_toks) + "}}";
                send_json(cfd, js);
                printf("[OROCHI METAL /v1/messages] stream=false pf=%d (%.1f t/s) | gen=%d tok @ %.2f tok/s (spec=+%d)\n",
                       res.prompt_toks, res.pf_tps, res.gen_toks, res.dec_tps, res.spec.accepted_toks);
                fflush(stdout);
            }
            ::close(cfd);
        }).detach();
    }

    static int bind_listen_socket(const std::string& host, int port) {
        signal(SIGPIPE, SIG_IGN);
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { perror("socket"); return -1; }
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = (host.empty() || host == "0.0.0.0") ? INADDR_ANY : ::inet_addr(host.c_str());
        addr.sin_port = htons((uint16_t)port);
        if (::bind(srv, (sockaddr*)&addr, sizeof(addr)) < 0) { perror("bind"); ::close(srv); return -1; }
        if (::listen(srv, 128) < 0) { perror("listen"); ::close(srv); return -1; }
        return srv;
    }

    int serve(const std::string& host, int port, int prebound_srv = -1) {
        signal(SIGPIPE, SIG_IGN);
        int srv = (prebound_srv >= 0) ? prebound_srv : bind_listen_socket(host, port);
        if (srv < 0) return 1;

        start_batch_scheduler_if_needed();

        double gpu_gib = (double)eng.total_gpu_bytes() / 1073741824.0;
        const char* spec_mode_str = eng.has_dflash ? "DFlash-2 + SAM" : "SAM B=16";
        printf("\n================================================================\n");
        printf("  OROCHI-Metal v%s Live Server: http://%s:%d\n", OROCHI_VERSION, host.empty() ? "127.0.0.1" : host.c_str(), port);
        printf("  OpenAI API    : POST /v1/chat/completions  |  GET /v1/models\n");
        printf("  Anthropic API : POST /v1/messages (Claude Code / OpenCode ready)\n");
        if (eng.num_slots() > 1) {
            printf("  Batching   : Continuous Batching ACTIVE (slots=%d x ctx=%d | MaxB=%d | 1-CB Batched Decode)\n",
                   eng.num_slots(), eng.max_ctx_per_slot(), METAL_MAX_B);
        }
        printf("  GPU        : %s · %.2f GiB Unified GPU · ctx=%d · %s (B=%d) · Cascade=%d%%\n",
               eng.mctx.gpu_name.c_str(), gpu_gib, eng.max_ctx(),
               spec_mode_str, eng.effective_dflash_block_size(), eng.default_cascade_pct);
        printf("================================================================\n");
        fflush(stdout);

        while (true) {
            int cfd = ::accept(srv, nullptr, nullptr);
            if (cfd < 0) continue;
            int nd = 1;
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
            std::string method, path, body;
            bool handed_off = false;
            if (read_http_request(cfd, method, path, body)) {
                if (method == "OPTIONS") {
                    send_str(cfd, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                                  "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                                  "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n\r\n");
                } else if (method == "GET" && (path == "/" || path == "/index.html" || path.rfind("/?", 0) == 0)) {
                    constexpr size_t html_len = sizeof(orochi::OROCHI_STUDIO_HTML) - 1;
                    char hdr[256];
                    std::snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-cache\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                        html_len);
                    if (send_str(cfd, hdr)) {
                        size_t off = 0;
                        while (off < html_len) {
                            ssize_t n = ::send(cfd, orochi::OROCHI_STUDIO_HTML + off, html_len - off, 0);
                            if (n <= 0) break;
                            off += (size_t)n;
                        }
                    }
                } else if (method == "GET" && (path == "/legacy" || path == "/moloch")) {
                    std::string html = OROCHI_METAL_HTML;
                    char hdr[256];
                    std::snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-cache\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                        html.size());
                    send_str(cfd, hdr); send_str(cfd, html);
                } else if (method == "GET" && (path == "/health" || path == "/v1/status")) {
                    orochi::SchedulerStatus ss{};
                    if (use_batch_scheduler()) {
                        ss = batch_sched.status();
                    } else {
                        ss.total_slots      = eng.num_slots();
                        ss.active_slots     = job_done ? 0 : 1;
                        ss.free_slots       = std::max(0, ss.total_slots - ss.active_slots);
                        ss.prefill_slots    = 0;
                        ss.decode_slots     = ss.active_slots;
                        ss.queued_requests  = 0;
                        ss.max_ctx_per_slot = eng.max_ctx_per_slot();
                    }
                    char js[1280];
                    std::snprintf(js, sizeof(js),
                        "{\"status\":\"ok\",\"version\":\"%s\",\"engine\":\"OROCHI-Metal\",\"gpu\":\"%s\",\"gpu_gib\":\"%.2f\","
                        "\"ctx_limit\":%d,\"ctx_used\":%zu,\"model\":\"%s\",\"k_hot\":%d,\"warm_mode\":%d,"
                        "\"max_b\":%d,\"has_dflash\":%s,\"spec_mode\":\"%s\",\"dflash_b\":%d,"
                        "\"cascade_pct\":%d,\"down_transposed\":%s,"
                        "\"batch_mode\":\"%s\",\"total_slots\":%d,\"active_slots\":%d,\"free_slots\":%d,"
                        "\"prefill_slots\":%d,\"decode_slots\":%d,\"queued_requests\":%d,\"max_ctx_per_slot\":%d}",
                        OROCHI_VERSION,
                        orochi::json_escape(eng.mctx.gpu_name).c_str(), gpu_gib,
                        eng.max_ctx(), eng.kv.cached_toks.size(), orochi::json_escape(model_name).c_str(),
                        eng.model.k_hot_used, eng.model.warm_mode_used, METAL_MAX_B,
                        eng.has_dflash ? "true" : "false", spec_mode_str,
                        eng.effective_dflash_block_size(),
                        eng.default_cascade_pct, eng.model.down_is_transposed ? "true" : "false",
                        use_batch_scheduler() ? "continuous" : "single",
                        ss.total_slots, ss.active_slots, ss.free_slots,
                        ss.prefill_slots, ss.decode_slots, ss.queued_requests, ss.max_ctx_per_slot);
                    send_json(cfd, js);
                } else if (method == "GET" && (path == "/v1/models" || path == "/models")) {
                    handle_v1_models(cfd);
                } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
                    handle_v1_chat_completions(cfd, std::move(body));
                    handed_off = true;
                } else if (method == "POST" && (path == "/v1/messages" || path == "/messages")) {
                    handle_v1_messages(cfd, std::move(body));
                    handed_off = true;
                } else if (method == "POST" && (path == "/api/reset" || path == "/api/brain/reset")) {
                    if (use_batch_scheduler()) {
                        batch_sched.cancel_all();
                        send_json(cfd, "{\"ok\":true}");
                    } else {
                        stop_and_join_job();
                        std::lock_guard<std::mutex> glk(gpu_mu);
                        eng.reset_state();
                        cached_text_prefix.clear();
                        send_json(cfd, "{\"ok\":true}");
                    }
                } else if (method == "POST" && path == "/api/chat_start") {
                    handle_chat_start(cfd, body);
                } else if (method == "GET" && path.rfind("/api/chat_poll", 0) == 0) {
                    handle_chat_poll(cfd, path);
                } else if (method == "POST" && (path == "/api/chat_stop" || path == "/api/stop")) {
                    job_cancel.store(true, std::memory_order_release);
                    send_json(cfd, "{\"ok\":true}");
                } else {
                    send_str(cfd, "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found");
                }
            }
            if (!handed_off) ::close(cfd);
        }
        return 0;
    }
};

} // namespace orochi_metal
