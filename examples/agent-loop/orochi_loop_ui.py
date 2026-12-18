#!/usr/bin/env python3
"""
OROCHI Live Autonomous Agent Loop Web UI (Mobile-Proof + Ad-Demo Ready)
Zero dependencies (Python 3 stdlib). Talks to OROCHI on --orochi-url (default http://127.0.0.1:8080).

Usage:
  python3 orochi_loop_ui.py --port 8081 --orochi-url http://127.0.0.1:8080
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from orochi_loop import (
    SCENARIOS_DIR,
    SYSTEM_PROMPT,
    call_chat,
    execute_tool,
    generate_replay_html,
    parse_tool_calls,
    probe_server,
)

STATE_LOCK = threading.Lock()
STATE = {
    "running": False,
    "cancel": False,
    "scenario": "",
    "model": "",
    "vram_gib": 0.0,
    "status": "idle",
    "error": "",
    "turns": [],
    "final_passed": 0,
    "final_total": 0,
    "elapsed_s": 0.0,
    "avg_tps": 0.0,
    "avg_cache_pct": 0.0,
    "health": {},
}

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1" />
<title>OROCHI 大蛇 · Live Agent Loop</title>
<style>
  :root {
    --bg:#06090f; --panel:#0d1321; --panel2:#111827; --border:rgba(148,163,184,0.20);
    --ink:#f8fafc; --muted:#94a3b8; --green:#22c55e; --orange:#f97316; --cyan:#38bdf8; --red:#ef4444;
    --mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
  }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,Inter,sans-serif; padding:16px; }
  .wrap { max-width:980px; margin:0 auto; }
  .top { display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:14px; }
  .brand { font-family:var(--mono); font-size:15px; font-weight:800; letter-spacing:0.06em; }
  .brand .jp { color:var(--orange); }
  .pill { font-family:var(--mono); font-size:12px; font-weight:700; padding:6px 12px; border-radius:999px; border:1px solid var(--border); background:var(--panel); color:var(--muted); }
  .pill.ok { border-color:rgba(34,197,94,0.5); background:rgba(34,197,94,0.12); color:#4ade80; }
  .pill.run { border-color:rgba(249,115,22,0.55); background:rgba(249,115,22,0.14); color:#fb923c; }
  .pill.err { border-color:rgba(239,68,68,0.5); background:rgba(239,68,68,0.12); color:#f87171; }
  .hud { display:grid; grid-template-columns:repeat(2,1fr); gap:10px; margin-bottom:14px; }
  @media(min-width:720px){ .hud { grid-template-columns:repeat(5,1fr); } }
  .kpi { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:12px 13px; }
  .kpi-k { font-family:var(--mono); font-size:10px; text-transform:uppercase; letter-spacing:0.09em; color:var(--muted); margin-bottom:5px; }
  .kpi-v { font-family:var(--mono); font-size:22px; font-weight:800; }
  .kpi-v.g { color:#4ade80; } .kpi-v.o { color:#fb923c; } .kpi-v.c { color:#38bdf8; }
  .kpi-s { font-family:var(--mono); font-size:11px; color:var(--muted); margin-top:3px; }
  .actions { display:flex; flex-wrap:wrap; gap:10px; margin-bottom:14px; }
  button { font-family:var(--mono); font-size:13px; font-weight:700; padding:11px 16px; border-radius:11px; border:1px solid var(--border); background:var(--panel2); color:var(--ink); cursor:pointer; -webkit-tap-highlight-color:transparent; }
  button.primary { background:var(--orange); border-color:var(--orange); color:#06090f; }
  button.green { background:var(--green); border-color:var(--green); color:#06090f; }
  button.danger { background:rgba(239,68,68,0.18); border-color:rgba(239,68,68,0.5); color:#fca5a5; }
  button:disabled { opacity:0.45; cursor:not-allowed; }
  .feed { background:#090d16; border:1px solid var(--border); border-radius:14px; padding:14px; min-height:320px; font-family:var(--mono); font-size:12.5px; line-height:1.5; }
  .empty { color:var(--muted); padding:28px 10px; text-align:center; }
  .turn { border-left:3px solid var(--orange); background:rgba(15,23,42,0.65); border-radius:0 10px 10px 0; padding:10px 12px; margin-bottom:12px; }
  .turn.green { border-left-color:var(--green); }
  .turn-h { display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; font-weight:700; color:#fb923c; margin-bottom:6px; font-size:12px; }
  .turn.green .turn-h { color:#4ade80; }
  .chip { display:inline-block; padding:2px 8px; border-radius:6px; background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.35); color:#7dd3fc; font-size:11px; margin:2px 5px 5px 0; }
  .chip.bad { background:rgba(239,68,68,0.12); border-color:rgba(239,68,68,0.4); color:#fca5a5; }
  .out { white-space:pre-wrap; word-break:break-word; color:#cbd5e1; background:rgba(2,6,23,0.72); padding:8px 10px; border-radius:8px; margin-top:5px; font-size:11.5px; max-height:180px; overflow-y:auto; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div class="brand">OROCHI <span class="jp">大蛇</span> &middot; LIVE AGENT LOOP</div>
    <div id="srv-pill" class="pill">Connecting...</div>
  </div>
  <div class="hud">
    <div class="kpi"><div class="kpi-k">Turn</div><div id="k-turn" class="kpi-v">0</div><div id="k-wall" class="kpi-s">0.0s elapsed</div></div>
    <div class="kpi"><div class="kpi-k">Context / Cache</div><div id="k-ctx" class="kpi-v c">0 tok</div><div id="k-cache" class="kpi-s">0% prefix hit</div></div>
    <div class="kpi"><div class="kpi-k">Delta Prefill</div><div id="k-pf" class="kpi-v o">0.0s</div><div id="k-delta" class="kpi-s">+0 new tok</div></div>
    <div class="kpi"><div class="kpi-k">Decode Speed</div><div id="k-tps" class="kpi-v o">0.0 t/s</div><div id="k-vram" class="kpi-s">0.00 GiB VRAM</div></div>
    <div class="kpi"><div class="kpi-k">Real Tests</div><div id="k-tests" class="kpi-v g">0 / 0</div><div id="k-state" class="kpi-s">IDLE</div></div>
  </div>
  <div class="actions">
    <button id="b-fix" class="primary" onclick="startLoop('fix-repo')">Run Fix-Repo Loop (18 Tests)</button>
    <button id="b-vibe" class="green" onclick="startLoop('vibe-build')">Run Vibe-Build Loop (14 Tests)</button>
    <button id="b-stop" class="danger" onclick="stopLoop()" disabled>Stop</button>
  </div>
  <div id="feed" class="feed"><div class="empty">Tap a loop button above to watch OROCHI autonomously inspect, edit, and run unit tests until green.</div></div>
</div>
<script>
const esc = s => String(s || '').replace(/[&<>"]/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[ch]));
let lastTurnCount = -1;

async function startLoop(scenario) {
  await fetch('/api/start', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({scenario})
  });
  lastTurnCount = -1;
  poll();
}
async function stopLoop() {
  await fetch('/api/stop', {method: 'POST'});
  poll();
}

async function poll() {
  try {
    const r = await fetch('/api/state', {cache:'no-store'});
    const s = await r.json();
    const h = s.health || {};
    const pill = document.getElementById('srv-pill');
    if (s.running) {
      pill.className = 'pill run';
      pill.textContent = `RUNNING ${s.scenario} · ${h.model || s.model || 'loading'}`;
    } else if (h.ok) {
      pill.className = 'pill ok';
      pill.textContent = `READY · ${h.model} · ${(h.vram_gib||0).toFixed(2)} GiB VRAM`;
    } else {
      pill.className = 'pill err';
      pill.textContent = 'OROCHI ENGINE BOOTING...';
    }
    document.getElementById('b-fix').disabled = s.running || !h.ok;
    document.getElementById('b-vibe').disabled = s.running || !h.ok;
    document.getElementById('b-stop').disabled = !s.running;

    const turns = s.turns || [];
    const last = turns[turns.length - 1];
    document.getElementById('k-turn').textContent = turns.length + (s.running ? ' ...' : '');
    document.getElementById('k-wall').textContent = `${(s.elapsed_s || 0).toFixed(1)}s elapsed`;
    document.getElementById('k-vram').textContent = `${(s.vram_gib || h.vram_gib || 0).toFixed(2)} GiB VRAM`;
    document.getElementById('k-tests').textContent = `${s.final_passed || 0} / ${s.final_total || 0}`;
    document.getElementById('k-state').textContent = (s.status || 'idle').toUpperCase();
    if (last) {
      document.getElementById('k-ctx').textContent = `${last.prompt_tokens} tok`;
      document.getElementById('k-cache').textContent = `${last.prefix_hit_pct.toFixed(1)}% cached`;
      document.getElementById('k-pf').textContent = `${(last.prefill_ms/1000).toFixed(2)}s`;
      document.getElementById('k-delta').textContent = `+${last.delta_tokens} new tok`;
      document.getElementById('k-tps').textContent = `${last.tps.toFixed(1)} t/s`;
    }

    if (turns.length !== lastTurnCount || s.error) {
      lastTurnCount = turns.length;
      const feed = document.getElementById('feed');
      if (turns.length === 0) {
        feed.innerHTML = s.running
          ? `<div class="empty">Turn 1 in progress — prefilling initial prompt &amp; generating first tool calls...</div>`
          : (s.error ? `<div class="empty" style="color:#f87171;">${esc(s.error)}</div>` : `<div class="empty">Tap a loop button above to start an autonomous coding loop on live GPU silicon.</div>`);
      } else {
        feed.innerHTML = turns.map(t => {
          const allOk = t.tests_total > 0 && t.tests_passed === t.tests_total;
          const chips = (t.tool_results || []).map(tr => `<span class="chip ${tr.ok ? '' : 'bad'}">${esc(tr.tool)} ${tr.ok ? '✓' : '✗'}</span>`).join('');
          const outs = (t.tool_results || []).map(tr => `<div class="out">${esc((tr.output || '').slice(0, 650))}</div>`).join('');
          return `<div class="turn ${allOk ? 'green' : ''}">
            <div class="turn-h">
              <span>TURN ${t.turn} · CTX ${t.prompt_tokens} · CACHE ${t.prefix_hit_pct.toFixed(1)}% · TTFT ${(t.prefill_ms/1000).toFixed(2)}s · ${t.tps.toFixed(1)} t/s</span>
              <span>TESTS ${t.tests_passed}/${t.tests_total}</span>
            </div>
            <div>${chips}</div>${outs}
          </div>`;
        }).join('') + (s.running ? `<div class="empty" style="padding:10px;">Running Turn ${turns.length + 1}...</div>` : '');
        feed.scrollTop = feed.scrollHeight;
      }
    }
  } catch (e) {}
}
setInterval(poll, 1200);
poll();
</script>
</body>
</html>
"""


def worker_loop(scenario: str, orochi_url: str, out_dir: Path, max_turns: int = 12):
    temp_ws = Path(tempfile.mkdtemp(prefix=f"orochi_ui_{scenario}_"))
    try:
        health = probe_server(orochi_url)
        model = health.get("model", "local-model")
        vram_gib = float(health.get("vram_gib", 0.0))

        if scenario == "fix-repo":
            shutil.copytree(SCENARIOS_DIR / "fix_repo", temp_ws, dirs_exist_ok=True)
            goal = (
                "This Python service package has failing tests across rate_limiter.py, circuit_breaker.py, and dispatcher.py. "
                "Inspect the files, run the test suite, diagnose every bug, fix the implementation files (do NOT modify test_service.py), "
                "and re-run tests until all 18/18 tests pass."
            )
            test_cmd = f"{sys.executable} -m unittest -v test_service.py"
            protected = {"test_service.py"}
            init_total = 18
        else:
            shutil.copytree(SCENARIOS_DIR / "vibe_build", temp_ws, dirs_exist_ok=True)
            goal = (
                "Read SPEC.md carefully and implement ttl_cache.py from scratch so that all 14 tests in test_ttl_cache.py pass. "
                "Do NOT modify test_ttl_cache.py. Iterate until run_tests confirms 14/14 passed."
            )
            test_cmd = f"{sys.executable} -m unittest -v test_ttl_cache.py"
            protected = {"test_ttl_cache.py", "SPEC.md"}
            init_total = 14

        with STATE_LOCK:
            STATE.update({
                "running": True, "cancel": False, "scenario": scenario, "model": model,
                "vram_gib": vram_gib, "status": "running", "error": "", "turns": [],
                "final_passed": 0, "final_total": init_total, "elapsed_s": 0.0,
            })

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": goal},
        ]
        t0 = time.time()
        prev_prompt_toks = 0
        last_p, last_t = 0, init_total
        finished = False

        for turn in range(1, max_turns + 1):
            with STATE_LOCK:
                if STATE["cancel"]:
                    STATE["status"] = "stopped"
                    break
            resp = call_chat(orochi_url, model, messages, temperature=0.0, max_tokens=1024)
            content = resp["choices"][0]["message"]["content"]
            usage = resp.get("usage", {})
            ptok = int(usage.get("prompt_tokens", 0))
            ctok = int(resp.get("orochi_cached_tokens", prev_prompt_toks if turn > 1 else 0))
            gtok = int(usage.get("completion_tokens", 0))
            tps = float(resp.get("orochi_tps", 0.0))
            if resp.get("orochi_vram_gib"):
                vram_gib = float(resp["orochi_vram_gib"])
            delta = max(0, ptok - ctok)
            hit_pct = (100.0 * ctok / ptok) if ptok > 0 else 0.0
            pf_ms = float(resp.get("orochi_prefill_ms", max(0.0, (resp["_client_wall_s"] - (gtok / tps if tps > 0 else 0.0)) * 1000.0)))
            prev_prompt_toks = ptok + gtok
            messages.append({"role": "assistant", "content": content})

            calls = parse_tool_calls(content)
            trs = []
            if not calls:
                trs.append({"tool": "system", "ok": False, "output": "No ```tool JSON block found. Emit a ```tool JSON block."})
            else:
                for call in calls:
                    res = execute_tool(call, temp_ws, test_cmd, protected)
                    trs.append(res)
                    if "passed" in res:
                        last_p, last_t = res["passed"], res["total"]
                    if res.get("finished"):
                        chk = execute_tool({"tool": "run_tests"}, temp_ws, test_cmd, protected)
                        last_p, last_t = chk.get("passed", 0), chk.get("total", 0)
                        if chk["ok"] and last_t > 0 and last_p == last_t:
                            finished = True
                        else:
                            trs.append({"tool": "verify_finish", "ok": False, "output": chk["output"]})

            elapsed_s = time.time() - t0
            t_rec = {
                "turn": turn, "prompt_tokens": ptok, "cached_tokens": ctok,
                "delta_tokens": delta, "prefix_hit_pct": round(hit_pct, 1),
                "prefill_ms": round(pf_ms, 1), "completion_tokens": gtok,
                "tps": round(tps, 2), "elapsed_s": round(elapsed_s, 2),
                "tests_passed": last_p, "tests_total": last_t,
                "tool_results": trs,
            }
            with STATE_LOCK:
                STATE["turns"].append(t_rec)
                STATE["final_passed"] = last_p
                STATE["final_total"] = last_t
                STATE["elapsed_s"] = round(elapsed_s, 2)
                STATE["vram_gib"] = vram_gib

            if finished:
                break
            obs = "\n\n".join(f"[TOOL RESULT: {r['tool']} ({'OK' if r['ok'] else 'ERR'})]\n{r['output']}" for r in trs)
            messages.append({"role": "user", "content": obs})

        success = finished and last_t > 0 and last_p == last_t
        out_dir.mkdir(parents=True, exist_ok=True)
        with STATE_LOCK:
            turns_copy = list(STATE["turns"])
            STATE["status"] = "success" if success else ("stopped" if STATE["cancel"] else "incomplete")
            STATE["running"] = False
        report = {
            "scenario": scenario, "model": model, "vram_gib": round(vram_gib, 3),
            "success": success, "final_passed": last_p, "final_total": last_t,
            "total_turns": len(turns_copy), "turns": turns_copy,
        }
        (out_dir / f"loop_{scenario}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        generate_replay_html(report, out_dir / f"replay_{scenario}.html")
    except Exception as exc:
        with STATE_LOCK:
            STATE["error"] = str(exc)
            STATE["status"] = "error"
            STATE["running"] = False
    finally:
        shutil.rmtree(temp_ws, ignore_errors=True)


def make_handler(orochi_url: str, out_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                h = probe_server(orochi_url)
                with STATE_LOCK:
                    STATE["health"] = h
                    body = json.dumps(STATE).encode("utf-8")
                self._send(200, body, "application/json")
            else:
                self._send(404, b"Not found", "text/plain")

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            if self.path == "/api/start":
                data = json.loads(raw.decode("utf-8") or "{}")
                scenario = data.get("scenario", "fix-repo")
                with STATE_LOCK:
                    if STATE["running"]:
                        self._send(409, b'{"error":"already running"}', "application/json")
                        return
                t = threading.Thread(target=worker_loop, args=(scenario, orochi_url, out_dir), daemon=True)
                t.start()
                self._send(200, b'{"ok":true}', "application/json")
            elif self.path == "/api/stop":
                with STATE_LOCK:
                    STATE["cancel"] = True
                self._send(200, b'{"ok":true}', "application/json")
            else:
                self._send(404, b"Not found", "text/plain")
    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--orochi-url", default="http://127.0.0.1:8080")
    p.add_argument("--out-dir", default="./out")
    args = p.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.orochi_url, Path(args.out_dir).resolve()))
    print(f"[OROCHI LOOP UI] Live on http://127.0.0.1:{args.port} -> {args.orochi_url}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
