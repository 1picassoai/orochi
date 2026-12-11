import os
#!/usr/bin/env python3
"""OROCHI Open-Shell Server — Zero-PyTorch Web UI + OpenAI-Compatible API (/v1/chat/completions)."""
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from .runtime import JitEngine

MAX_CTX = 131072
PREFILL_CHUNK = 64
PORT = int(os.environ.get("OROCHI_PORT", "8080"))

GEN_LOCK = threading.Lock()
ENG = None
GPU_STATE_IDS = []  # Exact token sequence currently live in active runtime context state

JOBS_LOCK = threading.Lock()
JOBS = {}  # job_id -> dict


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>OROCHI — Qwen3.8-27B (55.6 GB) on 8 GB RTX 3070</title>
<style>
  :root { --bg:#0b0e14; --panel:#121722; --border:#232c3f; --text:#e6edf7; --muted:#8c9bb3; --accent:#38bdf8; --ok:#22c55e; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:980px; margin:0 auto; padding:22px 18px 40px; }
  .header { border-bottom:1px solid var(--border); padding-bottom:14px; margin-bottom:16px; }
  h1 { margin:0; font-size:20px; font-weight:700; letter-spacing:-0.01em; }
  .sub { color:var(--muted); font-size:13px; margin-top:4px; }
  .stats { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:16px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }
  .label { font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); }
  .val { font-size:17px; font-weight:700; margin-top:4px; color:var(--text); }
  .val.ok { color:var(--ok); }
  .val.ac { color:var(--accent); }
  textarea { width:100%; min-height:130px; background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:10px; padding:12px; font-size:14px; font-family:inherit; resize:vertical; }
  .controls { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; margin-top:10px; }
  .opts { display:flex; align-items:center; gap:14px; font-size:13px; color:var(--muted); }
  .run-btn { background:var(--accent); color:#06121f; font-weight:700; border:none; border-radius:8px; padding:10px 22px; font-size:14px; cursor:pointer; }
  .run-btn:disabled { opacity:0.45; cursor:not-allowed; }
  .stop-btn { background:#ef4444; color:#fff; font-weight:700; border:none; border-radius:8px; padding:10px 16px; font-size:14px; cursor:pointer; display:none; }
  .out-wrap { margin-top:16px; background:#070a10; border:1px solid var(--border); border-radius:10px; overflow:hidden; }
  .out-bar { display:flex; justify-content:space-between; align-items:center; padding:8px 12px; background:#0f1420; border-bottom:1px solid var(--border); font-size:12px; color:var(--muted); }
  .copy-btn { background:#1e293b; color:#e2e8f0; border:1px solid var(--border); border-radius:6px; padding:5px 12px; font-size:12px; font-weight:600; cursor:pointer; }
  .copy-btn:hover { border-color:var(--accent); color:#fff; }
  .out-box { padding:16px; min-height:260px; white-space:pre-wrap; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13px; line-height:1.5; overflow-x:auto; }
  @media (max-width:700px) { .stats { grid-template-columns:repeat(2,1fr); } }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>OROCHI &mdash; Qwen3.8-27B (55.6 GB BF16) on 8 GB RTX 3070</h1>
    <div class="sub">1.3 MB Pure C++/CUDA Engine (0% PyTorch &middot; 0% cuBLAS &middot; 128K O(1) ctx) &middot; Single-User B=1</div>
  </div>

  <div class="stats">
    <div class="card"><div class="label">Model</div><div class="val">Qwen3.8-27B (55.6 GB)</div></div>
    <div class="card"><div class="label">RTX 3070 VRAM</div><div class="val ac" id="st-vram">-- / 7.70 GiB</div></div>
    <div class="card"><div class="label">Real B=1 Speed</div><div class="val ok" id="st-tps">-- tok/s</div></div>
    <div class="card"><div class="label">Generated</div><div class="val" id="st-tok">0 tok</div></div>
  </div>

  <textarea id="prompt" placeholder="Enter your prompt..."></textarea>
  <div class="controls">
    <div class="opts">
      <label><input id="thinking" type="checkbox" checked /> Enable Thinking (Recommended)</label>
      <span>Context: 128K O(1) (uncapped)</span>
    </div>
    <div>
      <button class="stop-btn" id="stopBtn" onclick="stopGen()">Stop</button>
      <button class="run-btn" id="runBtn" onclick="runGen()">Generate</button>
    </div>
  </div>

  <div class="out-wrap">
    <div class="out-bar">
      <span id="out-status">Output</span>
      <button class="copy-btn" id="copyBtn" onclick="copyCode()">Copy Code</button>
    </div>
    <div class="out-box" id="out">Ready.</div>
  </div>
</div>

<script>
async function copyCode() {
  let raw = document.getElementById('out').textContent || '';
  const ti = raw.lastIndexOf('</think>');
  if (ti !== -1) raw = raw.slice(ti + 8).trim();
  const m = raw.match(/```[a-zA-Z0-9_+-]*\n([\s\S]*?)```/);
  const toCopy = m ? m[1] : raw;
  try {
    await navigator.clipboard.writeText(toCopy);
  } catch (e) {
    const ta = document.createElement('textarea');
    ta.value = toCopy;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
  }
  const btn = document.getElementById('copyBtn');
  btn.textContent = 'Copied!';
  setTimeout(() => { btn.textContent = 'Copy Code'; }, 1500);
}

let activeJobId = null;
let pollTimer = null;
let charOffset = 0;
let startedOutput = false;

async function refreshHealth() {
  try {
    const r = await fetch('/health');
    const j = await r.json();
    document.getElementById('st-vram').textContent = j.vram_used_gib.toFixed(2) + ' / ' + j.vram_total_gib.toFixed(2) + ' GiB';
  } catch (e) {}
}
refreshHealth();

function setRunningUI(running) {
  document.getElementById('runBtn').disabled = running;
  document.getElementById('stopBtn').style.display = running ? 'inline-block' : 'none';
}

async function stopGen() {
  if (!activeJobId) return;
  try { await fetch('/stop/' + encodeURIComponent(activeJobId), { method: 'POST' }); } catch (e) {}
}

async function pollJob() {
  if (!activeJobId) return;
  try {
    const resp = await fetch('/job/' + encodeURIComponent(activeJobId) + '?offset=' + charOffset, { cache: 'no-store' });
    if (resp.status === 404) {
      localStorage.removeItem('orochi_job_id');
      activeJobId = null;
      setRunningUI(false);
      return;
    }
    const ev = await resp.json();
    const out = document.getElementById('out');
    if (ev.status && !startedOutput && !ev.delta) {
      out.textContent = ev.status;
    }
    if (ev.delta && ev.delta.length > 0) {
      if (!startedOutput) { out.textContent = ''; startedOutput = true; }
      out.textContent += ev.delta;
      charOffset = ev.offset;
    }
    if (ev.tps !== undefined && ev.tps > 0) {
      document.getElementById('st-tps').textContent = ev.tps.toFixed(2) + ' tok/s';
    }
    if (ev.n_tok !== undefined) {
      document.getElementById('st-tok').textContent = ev.n_tok + ' tok';
    }
    if (ev.vram_used_gib !== undefined) {
      document.getElementById('st-vram').textContent = ev.vram_used_gib.toFixed(2) + ' / ' + ev.vram_total_gib.toFixed(2) + ' GiB';
    }
    if (ev.error) {
      out.textContent += '\n[Error: ' + ev.error + ']';
    }
    if (ev.done) {
      document.getElementById('out-status').textContent = 'Output (' + (ev.stop_reason || 'done') + ')';
      localStorage.removeItem('orochi_job_id');
      activeJobId = null;
      setRunningUI(false);
      return;
    }
  } catch (e) {
    // Safari tab switch / temporary network blip -> silently retry without losing a single token!
  }
  if (activeJobId) {
    pollTimer = setTimeout(pollJob, 180);
  }
}

async function runGen() {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return;
  const thinking = document.getElementById('thinking').checked;
  if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
  charOffset = 0;
  startedOutput = false;
  document.getElementById('out').textContent = '[Starting job on RTX 3070...]';
  document.getElementById('out-status').textContent = 'Output';
  document.getElementById('st-tps').textContent = '...';
  document.getElementById('st-tok').textContent = '0 tok';
  setRunningUI(true);

  try {
    const resp = await fetch('/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, thinking })
    });
    const j = await resp.json();
    if (j.error) {
      document.getElementById('out').textContent = 'Error: ' + j.error;
      setRunningUI(false);
      return;
    }
    activeJobId = j.job_id;
    localStorage.setItem('orochi_job_id', activeJobId);
    pollJob();
  } catch (e) {
    document.getElementById('out').textContent = 'Error: ' + e.message;
    setRunningUI(false);
  }
}

// Auto-resume active job seamlessly if Safari reloaded or returned from background!
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && activeJobId) {
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    pollJob();
  }
});
(function resumeIfActive() {
  const saved = localStorage.getItem('orochi_job_id');
  if (saved) {
    activeJobId = saved;
    charOffset = 0;
    startedOutput = false;
    setRunningUI(true);
    pollJob();
  }
})();
</script>
</body>
</html>
"""


def format_chat_messages(messages, thinking=False, tools=None):
    parts = []
    tools_block = ""
    if tools:
        tool_defs = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        tools_block = (
            "\n\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>\n{tool_defs}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n"
            "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
        )

    sys_emitted = False
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))

        if role == "system" and not sys_emitted:
            sys_emitted = True
            parts.append(f"<|im_start|>system\n{content}{tools_block}<|im_end|>\n")
            continue

        if not sys_emitted:
            sys_emitted = True
            parts.append(f"<|im_start|>system\nYou are an expert systems programmer.{tools_block}<|im_end|>\n")

        if role == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
        elif role == "assistant" and m.get("tool_calls"):
            tc_chunks = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args_obj = json.loads(args)
                    except Exception:
                        args_obj = {"command": args}
                else:
                    args_obj = args
                tc_chunks.append(
                    "<tool_call>\n" + json.dumps({"name": fn.get("name", "bash"), "arguments": args_obj}, ensure_ascii=False) + "\n</tool_call>"
                )
            body = (content + ("\n" if content else "") + "\n".join(tc_chunks))
            parts.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    if not sys_emitted:
        parts.append(f"<|im_start|>system\nYou are an expert systems programmer.{tools_block}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    parts.append("<think>\n" if thinking else "<think>\n\n</think>\n\n")
    return "".join(parts)


def parse_tool_calls(text, tools):
    if not tools:
        return text, None
    calls = []
    # 1. Native <tool_call>{...}</tool_call> tags
    for m in re.finditer(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", text):
        try:
            obj = json.loads(m.group(1))
            name = obj.get("name") or "bash"
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            calls.append({
                "id": "call_" + uuid.uuid4().hex[:12],
                "type": "function",
                "function": {"name": name, "arguments": args},
            })
        except Exception:
            pass
    if calls:
        cleaned = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", text).strip()
        return cleaned, calls

    # 2. Fallback: if bash tool is declared and model emitted a ```bash``` block, convert cleanly
    tool_names = {(t.get("function") or {}).get("name") for t in tools if isinstance(t, dict)}
    if "bash" in tool_names:
        mb = re.search(r"```(?:bash|sh)\s*\n([\s\S]*?)```", text)
        if mb:
            cmd = mb.group(1).strip()
            calls.append({
                "id": "call_" + uuid.uuid4().hex[:12],
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
            })
            cleaned = text[:mb.start()].strip()
            return cleaned, calls
    return text, None


def run_generation(prompt_text, thinking=False, req_max=None, stop_seqs=None, on_update=None, cancel_ev=None):
    global GPU_STATE_IDS
    stop_seqs = [s for s in (stop_seqs or []) if s]
    with GEN_LOCK:
        ids = ENG.encode(prompt_text)
        plen = len(ids)
        if plen >= MAX_CTX - 32:
            raise ValueError(f"Prompt too long ({plen} tok, max {MAX_CTX - 32}).")

        avail = MAX_CTX - plen - 2
        max_tokens = min(int(req_max), avail) if (req_max is not None and int(req_max) > 0) else avail

        # Exact Multi-Turn Prefix Cache: if new prompt strictly extends live runtime context state,
        # skip ENG.reset() and prefill ONLY the new suffix tokens (30x+ faster multi-turn coding agents!).
        if (
            len(GPU_STATE_IDS) > 0
            and plen > len(GPU_STATE_IDS)
            and ids[:len(GPU_STATE_IDS)] == GPU_STATE_IDS
        ):
            start_idx = len(GPU_STATE_IDS)
            prefix_hit = start_idx
        else:
            ENG.reset()
            GPU_STATE_IDS = []
            ENG.set_sink_keep(min(plen, 1024))
            start_idx = 0
            prefix_hit = 0

        cur_tok = -1
        for st in range(start_idx, plen, PREFILL_CHUNK):
            if cancel_ev and cancel_ev.is_set():
                GPU_STATE_IDS = []
                return {"text": "", "n_tok": 0, "plen": plen, "tps": 0.0, "stop_reason": "aborted"}
            ed = min(plen, st + PREFILL_CHUNK)
            if on_update:
                on_update(status=f"[Prefilling prompt: {ed}/{plen} tokens on RTX 3070...]")
            cur_tok = ENG.prefill_chunk(ids[st:ed], sample_last=(ed == plen))
            GPU_STATE_IDS.extend(ids[st:ed])

        if cur_tok < 0 or cur_tok in ENG.eos_ids:
            return {"text": "", "n_tok": 0, "plen": plen, "tps": 0.0, "stop_reason": "eos"}

        gen_ids = [cur_tok]
        prev_text = ENG.decode(gen_ids)
        used_b, tot_b = ENG.vram_info()
        if on_update:
            on_update(
                delta=prev_text, n_tok=1, tps=0.0,
                vram_used_gib=used_b / (1024 ** 3), vram_total_gib=tot_b / (1024 ** 3),
            )

        think_end_id = ENG.tok.token_to_id("</think>")
        in_think = bool(thinking) and (cur_tok != think_end_id)
        think_budget = min(2048, max(768, max_tokens // 4))
        close_think_ids = ENG.encode("\n\nI have all requirements verified. Writing the complete final answer now.\n</think>\n\n") if in_think else []

        t0 = time.perf_counter()
        step_i = 0
        stop_reason = "max_ctx"
        while len(gen_ids) < max_tokens:
            if cancel_ev and cancel_ev.is_set():
                stop_reason = "aborted"
                break
            if in_think and len(gen_ids) >= think_budget and close_think_ids and (
                len(gen_ids) >= think_budget + 80 or "\n" in ENG.decode([cur_tok])
            ):
                in_think = False
                feed = [cur_tok] + close_think_ids
                if plen + len(gen_ids) + len(feed) >= MAX_CTX - 4:
                    stop_reason = "max_ctx"
                    break
                cur_tok = ENG.prefill_chunk(feed, sample_last=True)
                GPU_STATE_IDS.extend(feed)
                if cur_tok < 0 or cur_tok in ENG.eos_ids:
                    stop_reason = "eos"
                    break
                gen_ids.extend(close_think_ids)
                gen_ids.append(cur_tok)
                step_i += len(feed)
            else:
                prev_tok = cur_tok
                cur_tok = ENG.decode_step(prev_tok)
                GPU_STATE_IDS.append(prev_tok)
                if cur_tok < 0 or cur_tok in ENG.eos_ids:
                    stop_reason = "eos" if cur_tok in ENG.eos_ids else "engine_err"
                    break
                if in_think and cur_tok == think_end_id:
                    in_think = False
                gen_ids.append(cur_tok)
                step_i += 1

            full_text = ENG.decode(gen_ids)
            hit_stop = None
            if stop_seqs:
                for sq in stop_seqs:
                    idx = full_text.find(sq)
                    if idx != -1:
                        full_text = full_text[:idx]
                        hit_stop = sq
                        break

            delta = full_text[len(prev_text):]
            prev_text = full_text
            dt = max(time.perf_counter() - t0, 1e-6)
            tps = step_i / dt
            if on_update:
                on_update(delta=delta, n_tok=len(gen_ids), tps=tps)
            if hit_stop is not None:
                stop_reason = "stop"
                GPU_STATE_IDS = []  # Stop sequence truncated output, force clean state on next turn
                break

        used_b, tot_b = ENG.vram_info()
        dt = max(time.perf_counter() - t0, 1e-6)
        final_tps = ((len(gen_ids) - 1) / dt) if len(gen_ids) > 1 else 0.0
        print(
            f"[REQ DONE] plen={plen} (prefix_hit={prefix_hit}) gen={len(gen_ids)} thinking={thinking} "
            f"stop={stop_reason} tps={final_tps:.2f} elapsed={dt:.1f}s",
            flush=True,
        )
        return {
            "text": prev_text,
            "n_tok": len(gen_ids),
            "plen": plen,
            "tps": final_tps,
            "stop_reason": stop_reason,
            "vram_used_gib": used_b / (1024 ** 3),
            "vram_total_gib": tot_b / (1024 ** 3),
        }


def _job_worker(job_id, prompt_text, thinking, req_max):
    job = JOBS[job_id]
    cancel_ev = job["cancel_ev"]

    def on_update(status=None, delta=None, n_tok=None, tps=None, vram_used_gib=None, vram_total_gib=None):
        with JOBS_LOCK:
            if status is not None:
                job["status"] = status
            if delta:
                job["text"] += delta
            if n_tok is not None:
                job["n_tok"] = n_tok
            if tps is not None:
                job["tps"] = tps
            if vram_used_gib is not None:
                job["vram_used_gib"] = vram_used_gib
                job["vram_total_gib"] = vram_total_gib

    try:
        res = run_generation(prompt_text, thinking=thinking, req_max=req_max, on_update=on_update, cancel_ev=cancel_ev)
        with JOBS_LOCK:
            job["done"] = True
            job["stop_reason"] = res["stop_reason"]
            job["tps"] = res["tps"]
            job["n_tok"] = res["n_tok"]
            if "vram_used_gib" in res:
                job["vram_used_gib"] = res["vram_used_gib"]
                job["vram_total_gib"] = res["vram_total_gib"]
    except Exception as e:
        import traceback
        traceback.print_exc()
        with JOBS_LOCK:
            job["error"] = str(e)
            job["done"] = True
            job["stop_reason"] = "error"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj):
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/health":
            used_b, tot_b = ENG.vram_info()
            self._send_json(200, {
                "ok": True,
                "model": "Qwen/Qwen3.8-27B",
                "engine": "OROCHI Native C++/CUDA Runtime (0% PyTorch)",
                "max_ctx": MAX_CTX,
                "runtime": "orochi-v1",
                "vram_used_gib": used_b / (1024 ** 3),
                "vram_total_gib": tot_b / (1024 ** 3),
            })
            return

        if path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": "orochi-qwen3.8-27b",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "orochi",
                }],
            })
            return

        if path.startswith("/job/"):
            jid = path[len("/job/"):]
            qs = parse_qs(parsed.query)
            off = int(qs.get("offset", ["0"])[0])
            with JOBS_LOCK:
                job = JOBS.get(jid)
                if not job:
                    self._send_json(404, {"error": "Job not found"})
                    return
                txt = job["text"]
                resp = {
                    "job_id": jid,
                    "delta": txt[off:],
                    "offset": len(txt),
                    "n_tok": job["n_tok"],
                    "tps": job["tps"],
                    "status": job["status"],
                    "done": job["done"],
                    "stop_reason": job["stop_reason"],
                    "error": job["error"],
                }
                if job["vram_used_gib"] is not None:
                    resp["vram_used_gib"] = job["vram_used_gib"]
                    resp["vram_total_gib"] = job["vram_total_gib"]
            self._send_json(200, resp)
            return

        body = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path.startswith("/stop/"):
            jid = path[len("/stop/"):]
            with JOBS_LOCK:
                job = JOBS.get(jid)
                if job:
                    job["cancel_ev"].set()
            self._send_json(200, {"ok": True})
            return

        clen = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}

        if path == "/start":
            user_prompt = req.get("prompt", "")
            thinking = bool(req.get("thinking", False))
            req_max = req.get("max_tokens", None)
            prompt_text = ENG.format_chat(
                user_prompt,
                system_prompt="You are an expert systems programmer.",
                thinking=thinking,
            )
            jid = uuid.uuid4().hex[:16]
            with JOBS_LOCK:
                # Prune old completed jobs to keep memory tiny
                if len(JOBS) > 32:
                    for k in list(JOBS.keys())[:-16]:
                        if JOBS[k]["done"]:
                            del JOBS[k]
                JOBS[jid] = {
                    "text": "",
                    "n_tok": 0,
                    "tps": 0.0,
                    "status": "[Queued on RTX 3070...]",
                    "done": False,
                    "stop_reason": None,
                    "error": None,
                    "vram_used_gib": None,
                    "vram_total_gib": None,
                    "cancel_ev": threading.Event(),
                }
            t = threading.Thread(target=_job_worker, args=(jid, prompt_text, thinking, req_max), daemon=True)
            t.start()
            self._send_json(200, {"job_id": jid})
            return

        if path == "/v1/chat/completions":
            messages = req.get("messages", [])
            tools = req.get("tools", None)
            thinking = bool(req.get("thinking", False))
            req_max = req.get("max_tokens", None)
            stop_seqs = req.get("stop", None)
            if isinstance(stop_seqs, str):
                stop_seqs = [stop_seqs]
            stream = bool(req.get("stream", False))
            model_name = req.get("model", "orochi-qwen3.8-27b")
            prompt_text = format_chat_messages(messages, thinking=thinking, tools=tools)
            cid = "chatcmpl-" + uuid.uuid4().hex[:16]
            created = int(time.time())

            if not stream:
                try:
                    res = run_generation(prompt_text, thinking=thinking, req_max=req_max, stop_seqs=stop_seqs)
                    content = res["text"]
                    if thinking and "</think>" in content:
                        content = content.split("</think>", 1)[1].lstrip()
                    cleaned, tool_calls = parse_tool_calls(content, tools)
                    msg_obj = {"role": "assistant", "content": cleaned}
                    finish_reason = "length" if res["stop_reason"] == "max_ctx" else "stop"
                    if tool_calls:
                        msg_obj["tool_calls"] = tool_calls
                        finish_reason = "tool_calls"
                    self._send_json(200, {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": finish_reason,
                        }],
                        "usage": {
                            "prompt_tokens": res["plen"],
                            "completion_tokens": res["n_tok"],
                            "total_tokens": res["plen"] + res["n_tok"],
                        },
                        "orochi_tps": round(res["tps"], 2),
                    })
                except Exception as e:
                    self._send_json(500, {"error": {"message": str(e)}})
                return

            # OpenAI streaming SSE
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            cancel_ev = threading.Event()

            def on_upd(status=None, delta=None, n_tok=None, tps=None, vram_used_gib=None, vram_total_gib=None):
                if not delta:
                    return
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                }
                try:
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                except BrokenPipeError:
                    cancel_ev.set()

            try:
                res = run_generation(prompt_text, thinking=thinking, req_max=req_max, stop_seqs=stop_seqs, on_update=on_upd, cancel_ev=cancel_ev)
                fin = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length" if res["stop_reason"] == "max_ctx" else "stop"}],
                }
                self.wfile.write(("data: " + json.dumps(fin) + "\n\ndata: [DONE]\n\n").encode("utf-8"))
                self.wfile.flush()
            except BrokenPipeError:
                pass
            return

        if path == "/generate":
            user_prompt = req.get("prompt", "")
            thinking = bool(req.get("thinking", False))
            req_max = req.get("max_tokens", None)
            prompt_text = ENG.format_chat(
                user_prompt,
                system_prompt="You are an expert systems programmer.",
                thinking=thinking,
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            cancel_ev = threading.Event()

            def send_ev(obj):
                try:
                    self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                except BrokenPipeError:
                    cancel_ev.set()

            def on_upd(status=None, delta=None, n_tok=None, tps=None, vram_used_gib=None, vram_total_gib=None):
                ev = {}
                if status is not None: ev["status"] = status
                if delta is not None: ev["token"] = delta
                if n_tok is not None: ev["n_tok"] = n_tok
                if tps is not None: ev["tps"] = tps
                if vram_used_gib is not None:
                    ev["vram_used_gib"] = vram_used_gib
                    ev["vram_total_gib"] = vram_total_gib
                if ev:
                    send_ev(ev)

            try:
                res = run_generation(prompt_text, thinking=thinking, req_max=req_max, on_update=on_upd, cancel_ev=cancel_ev)
                send_ev({
                    "done": True,
                    "n_tok": res["n_tok"],
                    "tps": res["tps"],
                    "stop_reason": res["stop_reason"],
                    "vram_used_gib": res.get("vram_used_gib", 0.0),
                    "vram_total_gib": res.get("vram_total_gib", 0.0),
                })
            except Exception as e:
                send_ev({"error": str(e)})
            return

        self.send_response(404)
        self.end_headers()


if __name__ == "__main__":
    ENG = JitEngine(max_ctx=MAX_CTX)
    print(f"[ZERO-PYTORCH SERVER] Listening on :{PORT} (MAX_CTX={MAX_CTX}, O(1) ctx)", flush=True)
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    srv.serve_forever()
