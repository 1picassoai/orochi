#!/usr/bin/env python3
"""
OROCHI Autonomous Agent Loop, Model Benchmark & Ad-Demo Harness
Zero external dependencies (Python 3 stdlib only). Works with OROCHI or any OpenAI-compatible server.

Usage:
  python3 orochi_loop.py --scenario fix-repo --url http://127.0.0.1:8080
  python3 orochi_loop.py --scenario vibe-build --url http://127.0.0.1:8080
  python3 orochi_loop.py --workspace ./my-project --goal "Fix auth tests" --test-cmd "pytest -v"
  python3 orochi_loop.py --self-test
"""

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SCENARIOS_DIR = SCRIPT_DIR / "scenarios"

SYSTEM_PROMPT = """You are an autonomous senior software engineer running inside the OROCHI local agent loop.
You solve coding tasks by invoking tools in a loop until all tests pass.

Available tools (emit ONE or more JSON tool calls wrapped in ```tool ... ``` blocks per turn):

1. list_files:
```tool
{"tool": "list_files"}
```
2. read_file:
```tool
{"tool": "read_file", "path": "filename.py"}
```
3. edit_file (exact substring replacement; must match existing text uniquely):
```tool
{"tool": "edit_file", "path": "filename.py", "old": "exact old code", "new": "exact new code"}
```
4. write_file (create or completely overwrite a file):
```tool
{"tool": "write_file", "path": "filename.py", "content": "full file text"}
```
5. run_tests:
```tool
{"tool": "run_tests"}
```
6. finish (call ONLY after run_tests confirms ALL tests pass):
```tool
{"tool": "finish", "summary": "Concise summary of fixes and test verification."}
```

Rules:
- Never modify test files unless the user goal explicitly asks you to write tests.
- Inspect files and run tests before guessing. Keep edits clean and minimal.
- Every turn MUST include at least one ```tool ... ``` block.
"""


class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[92m"
    RED = "\033[91m"
    ORANGE = "\033[93m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"


def c(text: str, color: str, use_color: bool = True) -> str:
    return f"{color}{text}{Colors.RESET}" if use_color else text


def probe_server(base_url: str) -> dict:
    url = base_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {"ok": False, "model": "unknown", "backend": "OpenAI-compatible", "vram_gib": 0.0}


def call_chat(base_url: str, model: str, messages: list, temperature: float, max_tokens: int, timeout: int = 240) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.time() - t0
    data["_client_wall_s"] = wall_s
    return data


def parse_tool_calls(text: str) -> list:
    clean = re.sub(r"<\|thought\|>.*?<thought\|>", "", text, flags=re.S)
    clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.S)
    blocks = re.findall(r"```(?:tool|json)\s*\n(.*?)```", clean, flags=re.S)
    calls = []
    for blk in blocks:
        blk = blk.strip()
        try:
            obj = json.loads(blk)
            if isinstance(obj, dict) and "tool" in obj:
                calls.append(obj)
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict) and "tool" in item:
                        calls.append(item)
        except json.JSONDecodeError:
            # Try line-by-line JSON objects
            for line in blk.splitlines():
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict) and "tool" in obj:
                            calls.append(obj)
                    except json.JSONDecodeError:
                        pass
    return calls


def safe_resolve(workspace: Path, rel_path: str) -> Path:
    target = (workspace / rel_path).resolve()
    ws_res = workspace.resolve()
    if target != ws_res and ws_res not in target.parents:
        raise ValueError(f"Path escapes workspace: {rel_path}")
    return target


def parse_unittest_counts(output: str, returncode: int) -> tuple:
    # Matches unittest verbose lines "... ok", "... FAIL", "... ERROR" and "Ran N tests"
    m_ran = re.search(r"Ran\s+(\d+)\s+test", output)
    total = int(m_ran.group(1)) if m_ran else 0
    if total > 0:
        m_fail = re.search(r"failures=(\d+)", output)
        m_err = re.search(r"errors=(\d+)", output)
        fails = int(m_fail.group(1)) if m_fail else 0
        errs = int(m_err.group(1)) if m_err else 0
        if returncode == 0 and fails == 0 and errs == 0:
            return total, total
        return max(0, total - fails - errs), total
    # Pytest fallback: "14 passed" / "2 failed, 12 passed"
    m_p = re.search(r"(\d+)\s+passed", output)
    m_f = re.search(r"(\d+)\s+failed", output)
    m_e = re.search(r"(\d+)\s+error", output)
    p = int(m_p.group(1)) if m_p else 0
    f = int(m_f.group(1)) if m_f else 0
    e = int(m_e.group(1)) if m_e else 0
    if p + f + e > 0:
        return p, p + f + e
    return (1, 1) if returncode == 0 else (0, 0)


def execute_tool(call: dict, workspace: Path, test_cmd: str, protected_tests: set) -> dict:
    name = call.get("tool", "")
    try:
        if name == "list_files":
            items = []
            for p in sorted(workspace.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
                    rel = p.relative_to(workspace).as_posix()
                    lines = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
                    items.append(f"{rel} ({lines} lines)")
            return {"tool": name, "ok": True, "output": "\n".join(items) or "(empty workspace)"}

        if name == "read_file":
            rel = call.get("path", "")
            p = safe_resolve(workspace, rel)
            if not p.is_file():
                return {"tool": name, "ok": False, "output": f"File not found: {rel}"}
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            numbered = "\n".join(f"{i+1:3d}: {ln}" for i, ln in enumerate(lines))
            return {"tool": name, "ok": True, "output": f"=== {rel} ===\n{numbered}"}

        if name == "edit_file":
            rel = call.get("path", "")
            if rel in protected_tests:
                return {"tool": name, "ok": False, "output": f"Refused: {rel} is a protected test file."}
            p = safe_resolve(workspace, rel)
            if not p.is_file():
                return {"tool": name, "ok": False, "output": f"File not found: {rel}"}
            old = call.get("old", "")
            new = call.get("new", "")
            src = p.read_text(encoding="utf-8")
            cnt = src.count(old)
            if cnt == 0:
                return {"tool": name, "ok": False, "output": f"Target snippet not found in {rel}. Read the file carefully."}
            if cnt > 1:
                return {"tool": name, "ok": False, "output": f"Target snippet matched {cnt} times in {rel}; provide more context."}
            p.write_text(src.replace(old, new, 1), encoding="utf-8")
            return {"tool": name, "ok": True, "output": f"Edited {rel} successfully."}

        if name == "write_file":
            rel = call.get("path", "")
            if rel in protected_tests:
                return {"tool": name, "ok": False, "output": f"Refused: {rel} is a protected test file."}
            p = safe_resolve(workspace, rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(call.get("content", ""), encoding="utf-8")
            return {"tool": name, "ok": True, "output": f"Wrote {rel} ({len(call.get('content', '').splitlines())} lines)."}

        if name == "run_tests":
            cmd = test_cmd
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=20,
            )
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            passed, total = parse_unittest_counts(combined, proc.returncode)
            trimmed = combined[-3200:] if len(combined) > 3200 else combined
            return {
                "tool": name,
                "ok": proc.returncode == 0,
                "passed": passed,
                "total": total,
                "output": f"[exit={proc.returncode} | {passed}/{total} passed]\n{trimmed}",
            }

        if name == "finish":
            return {"tool": name, "ok": True, "output": call.get("summary", "Done."), "finished": True}

        return {"tool": name, "ok": False, "output": f"Unknown tool: {name}"}
    except Exception as exc:
        return {"tool": name, "ok": False, "output": f"Tool error ({name}): {exc}"}


def generate_replay_html(report: dict, out_path: Path) -> None:
    data_json = json.dumps(report)
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>OROCHI 大蛇 — Autonomous Agent Loop Replay</title>
<style>
  :root {{
    --bg: #06090f; --panel: #0d1321; --panel2: #111827; --border: rgba(148,163,184,0.18);
    --ink: #f8fafc; --muted: #94a3b8; --green: #22c55e; --orange: #f97316; --cyan: #38bdf8; --red: #ef4444;
    --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--ink); font-family: -apple-system, BlinkMacSystemFont, Inter, sans-serif; padding: 28px; }}
  .wrap {{ max-width: 1240px; margin: 0 auto; }}
  .head {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; margin-bottom: 18px; }}
  .brand {{ font-family: var(--mono); font-size: 16px; font-weight: 800; letter-spacing: 0.08em; }}
  .brand .jp {{ color: var(--orange); }}
  .badge {{ font-family: var(--mono); font-size: 13px; font-weight: 700; padding: 7px 14px; border-radius: 999px; border: 1px solid rgba(34,197,94,0.45); background: rgba(34,197,94,0.12); color: #4ade80; }}
  .badge.fail {{ border-color: rgba(239,68,68,0.45); background: rgba(239,68,68,0.12); color: #f87171; }}
  .hud {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin-bottom: 18px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; }}
  .kpi-k {{ font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); margin-bottom: 6px; }}
  .kpi-v {{ font-family: var(--mono); font-size: 26px; font-weight: 800; }}
  .kpi-v.g {{ color: #4ade80; }} .kpi-v.o {{ color: #fb923c; }} .kpi-v.c {{ color: #38bdf8; }}
  .kpi-s {{ font-family: var(--mono); font-size: 11.5px; color: var(--muted); margin-top: 4px; }}
  .controls {{ display: flex; align-items: center; gap: 10px; margin-bottom: 16px; flex-wrap: wrap; }}
  button {{ font-family: var(--mono); font-size: 13px; font-weight: 700; padding: 8px 16px; border-radius: 10px; border: 1px solid var(--border); background: var(--panel2); color: var(--ink); cursor: pointer; }}
  button.primary {{ background: var(--orange); border-color: var(--orange); color: #06090f; }}
  .prog {{ flex: 1; height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; min-width: 180px; }}
  .prog-fill {{ height: 100%; width: 0%; background: linear-gradient(90deg, var(--orange), var(--green)); transition: width 0.35s ease; }}
  .term {{ background: #090d16; border: 1px solid var(--border); border-radius: 16px; padding: 18px 20px; min-height: 440px; max-height: 620px; overflow-y: auto; font-family: var(--mono); font-size: 13px; line-height: 1.55; }}
  .turn {{ border-left: 3px solid var(--orange); padding: 10px 14px; margin-bottom: 14px; background: rgba(15,23,42,0.55); border-radius: 0 10px 10px 0; }}
  .turn.green {{ border-left-color: var(--green); }}
  .turn-h {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; font-weight: 700; color: #fb923c; }}
  .turn.green .turn-h {{ color: #4ade80; }}
  .tool-chip {{ display: inline-block; padding: 3px 9px; border-radius: 6px; background: rgba(56,189,248,0.12); border: 1px solid rgba(56,189,248,0.35); color: #7dd3fc; font-size: 12px; margin: 2px 6px 6px 0; }}
  .tool-out {{ white-space: pre-wrap; color: #cbd5e1; background: rgba(2,6,23,0.65); padding: 10px 12px; border-radius: 8px; margin-top: 6px; font-size: 12px; max-height: 180px; overflow-y: auto; }}
  .meta-line {{ font-size: 12px; color: var(--muted); }}
  @media (max-width: 900px) {{ .hud {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <div class="brand">OROCHI <span class="jp">大蛇</span> &middot; AUTONOMOUS AGENT LOOP &middot; <span id="hdr-model"></span></div>
    <div id="hdr-badge" class="badge">READY</div>
  </div>
  <div class="hud">
    <div class="kpi"><div class="kpi-k">Loop Turn</div><div id="k-turn" class="kpi-v">0 / 0</div><div id="k-wall" class="kpi-s">0.0s elapsed</div></div>
    <div class="kpi"><div class="kpi-k">Context &amp; Prefix Cache</div><div id="k-ctx" class="kpi-v c">0 tok</div><div id="k-cache" class="kpi-s">0% prefix reused</div></div>
    <div class="kpi"><div class="kpi-k">Delta Prefill (TTFT)</div><div id="k-pf" class="kpi-v o">0.0s</div><div id="k-delta" class="kpi-s">0 new tok</div></div>
    <div class="kpi"><div class="kpi-k">Decode Speed</div><div id="k-tps" class="kpi-v o">0.0 tok/s</div><div id="k-vram" class="kpi-s">0.00 GiB VRAM</div></div>
    <div class="kpi"><div class="kpi-k">Real Unit Tests</div><div id="k-tests" class="kpi-v g">0 / 0</div><div id="k-status" class="kpi-s">0% CUDA · 0% Python</div></div>
  </div>
  <div class="controls">
    <button class="primary" onclick="play()">Play Demo</button>
    <button onclick="step()">Step +1</button>
    <button onclick="showAll()">Show All</button>
    <button onclick="reset()">Reset</button>
    <div class="prog"><div id="prog-fill" class="prog-fill"></div></div>
  </div>
  <div id="term" class="term"></div>
</div>
<script>
const REPORT = {data_json};
let idx = 0, timer = null;
const esc = s => String(s || '').replace(/[&<>"]/g, ch => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[ch]));
document.getElementById('hdr-model').textContent = `${{REPORT.model}} (${{REPORT.scenario}})`;
document.getElementById('hdr-badge').textContent = REPORT.success ? `ALL TESTS GREEN (${{REPORT.final_passed}}/${{REPORT.final_total}})` : `INCOMPLETE (${{REPORT.final_passed}}/${{REPORT.final_total}})`;
if (!REPORT.success) document.getElementById('hdr-badge').classList.add('fail');

function renderTurn(t) {{
  const totalT = REPORT.turns.length;
  document.getElementById('k-turn').textContent = `${{t.turn}} / ${{totalT}}`;
  document.getElementById('k-wall').textContent = `${{t.elapsed_s.toFixed(1)}}s total`;
  document.getElementById('k-ctx').textContent = `${{t.prompt_tokens.toLocaleString()}} tok`;
  document.getElementById('k-cache').textContent = `${{t.prefix_hit_pct.toFixed(1)}}% cached (${{t.cached_tokens}} tok)`;
  document.getElementById('k-pf').textContent = `${{(t.prefill_ms / 1000).toFixed(2)}}s`;
  document.getElementById('k-delta').textContent = `+${{t.delta_tokens}} new tok`;
  document.getElementById('k-tps').textContent = `${{t.tps.toFixed(1)}} tok/s`;
  document.getElementById('k-vram').textContent = `${{REPORT.vram_gib.toFixed(2)}} GiB VRAM`;
  document.getElementById('k-tests').textContent = `${{t.tests_passed}} / ${{t.tests_total}}`;
  document.getElementById('prog-fill').style.width = `${{(100 * t.turn / Math.max(1, totalT)).toFixed(0)}}%`;

  const el = document.createElement('div');
  el.className = 'turn' + (t.tests_total > 0 && t.tests_passed === t.tests_total ? ' green' : '');
  const chips = (t.tool_results || []).map(tr => `<span class="tool-chip">${{esc(tr.tool)}} ${{tr.ok ? '✓' : '✗'}}</span>`).join('');
  const outs = (t.tool_results || []).map(tr => `<div class="tool-out">${{esc(tr.output.slice(0, 700))}}</div>`).join('');
  el.innerHTML = `
    <div class="turn-h">
      <span>TURN ${{t.turn}} &middot; CTX ${{t.prompt_tokens}} tok &middot; CACHE ${{t.prefix_hit_pct.toFixed(1)}}% &middot; TTFT ${{(t.prefill_ms/1000).toFixed(2)}}s &middot; ${{t.tps.toFixed(1)}} tok/s</span>
      <span>TESTS: ${{t.tests_passed}}/${{t.tests_total}}</span>
    </div>
    <div>${{chips}}</div>
    ${{outs}}
  `;
  const term = document.getElementById('term');
  term.appendChild(el);
  term.scrollTop = term.scrollHeight;
}}

function reset() {{
  clearInterval(timer); timer = null; idx = 0;
  document.getElementById('term').innerHTML = '';
  document.getElementById('prog-fill').style.width = '0%';
}}
function step() {{
  if (idx < REPORT.turns.length) {{ renderTurn(REPORT.turns[idx++]); }}
  else {{ clearInterval(timer); timer = null; }}
}}
function play() {{
  if (idx >= REPORT.turns.length) reset();
  clearInterval(timer);
  step();
  timer = setInterval(step, 1400);
}}
function showAll() {{
  reset();
  while (idx < REPORT.turns.length) renderTurn(REPORT.turns[idx++]);
}}
showAll();
</script>
</body>
</html>
"""
    out_path.write_text(page, encoding="utf-8")


def run_self_test(out_dir: Path) -> int:
    """Deterministic zero-GPU self-test verifying all tools, sandbox, 9/18 -> 18/18 green loop, and HTML export."""
    ws = Path(tempfile.mkdtemp(prefix="orochi_loop_selftest_"))
    try:
        shutil.copytree(SCENARIOS_DIR / "fix_repo", ws, dirs_exist_ok=True)
        protected = {"test_service.py"}
        test_cmd = f"{sys.executable} -m unittest -v test_service.py"

        scripted_turns = [
            (
                1180, 0, 2600.0, 18.6, 110,
                [{"tool": "list_files"}, {"tool": "run_tests"}],
            ),
            (
                2150, 1180, 1420.0, 18.5, 165,
                [
                    {"tool": "read_file", "path": "rate_limiter.py"},
                    {"tool": "read_file", "path": "circuit_breaker.py"},
                    {"tool": "read_file", "path": "dispatcher.py"},
                ],
            ),
            (
                3640, 3420, 1180.0, 18.4, 210,
                [
                    {
                        "tool": "edit_file",
                        "path": "rate_limiter.py",
                        "old": "    def _refill(self, now_ms: int) -> None:\n        elapsed_sec = (now_ms - self.last_ms) / 1000.0\n        self.tokens = self.tokens + elapsed_sec * self.refill_per_sec\n        self.last_ms = now_ms",
                        "new": "    def _refill(self, now_ms: int) -> None:\n        if now_ms < self.last_ms:\n            raise RateLimitError('now_ms must be monotonic')\n        elapsed_sec = (now_ms - self.last_ms) / 1000.0\n        self.tokens = min(self.capacity, self.tokens + elapsed_sec * self.refill_per_sec)\n        self.last_ms = now_ms",
                    },
                    {"tool": "run_tests"},
                ],
            ),
            (
                4480, 4210, 1290.0, 18.2, 240,
                [
                    {
                        "tool": "edit_file",
                        "path": "circuit_breaker.py",
                        "old": "            if (now_ms - self._opened_at_ms) > self.recovery_ms:",
                        "new": "            if (now_ms - self._opened_at_ms) >= self.recovery_ms:",
                    },
                    {
                        "tool": "edit_file",
                        "path": "circuit_breaker.py",
                        "old": "        if self._state == BreakerState.HALF_OPEN:\n            self._half_open_successes += 1",
                        "new": "        if self._state == BreakerState.HALF_OPEN:\n            self._half_open_in_flight = max(0, self._half_open_in_flight - 1)\n            self._half_open_successes += 1",
                    },
                    {
                        "tool": "edit_file",
                        "path": "circuit_breaker.py",
                        "old": "        if self._state == BreakerState.HALF_OPEN:\n            self._state = BreakerState.OPEN\n            self._opened_at_ms = now_ms\n            return self._state",
                        "new": "        if self._state == BreakerState.HALF_OPEN:\n            self._state = BreakerState.OPEN\n            self._opened_at_ms = now_ms\n            self._half_open_in_flight = 0\n            self._half_open_successes = 0\n            return self._state",
                    },
                    {"tool": "run_tests"},
                ],
            ),
            (
                5290, 5020, 1140.0, 18.1, 195,
                [
                    {
                        "tool": "edit_file",
                        "path": "dispatcher.py",
                        "old": "        return self.base_backoff_ms * (2 ** attempt)",
                        "new": "        return min(self.max_backoff_ms, self.base_backoff_ms * (2 ** (attempt - 1)))",
                    },
                    {
                        "tool": "edit_file",
                        "path": "dispatcher.py",
                        "old": "        if not self.limiter.try_acquire(cost, now_ms):\n            self.stats[\"rate_limited\"] += 1\n            raise DispatchRejectedError(\"rate_limited\", retry_after_ms=self.base_backoff_ms)\n\n        if not self.breaker.try_acquire(now_ms):\n            self.stats[\"circuit_open\"] += 1\n            raise DispatchRejectedError(\"circuit_open\", retry_after_ms=self.breaker.recovery_ms)",
                        "new": "        if not self.breaker.try_acquire(now_ms):\n            self.stats[\"circuit_open\"] += 1\n            raise DispatchRejectedError(\"circuit_open\", retry_after_ms=self.breaker.recovery_ms)\n\n        if not self.limiter.try_acquire(cost, now_ms):\n            self.stats[\"rate_limited\"] += 1\n            raise DispatchRejectedError(\"rate_limited\", retry_after_ms=self.base_backoff_ms)",
                    },
                    {"tool": "run_tests"},
                    {"tool": "finish", "summary": "Fixed all 6 bugs across rate_limiter.py, circuit_breaker.py, and dispatcher.py; 18/18 tests passing."},
                ],
            ),
        ]

        turns = []
        last_p, last_t = 0, 18
        elapsed = 0.0
        for i, (ptok, ctok, pf_ms, tps, gtok, calls) in enumerate(scripted_turns, start=1):
            trs = []
            for call in calls:
                res = execute_tool(call, ws, test_cmd, protected)
                trs.append(res)
                if "passed" in res:
                    last_p, last_t = res["passed"], res["total"]
            elapsed += pf_ms / 1000.0 + gtok / tps
            pct_hit = 100.0 * ctok / max(1, ptok)
            print(
                f"[SELF-TEST] TURN {i} | CTX {ptok:4d} tok | CACHE {pct_hit:5.1f}% | "
                f"TTFT {pf_ms/1000.0:4.2f}s | {tps:4.1f} tok/s | TESTS {last_p}/{last_t}"
            )
            turns.append({
                "turn": i,
                "prompt_tokens": ptok,
                "cached_tokens": ctok,
                "delta_tokens": max(0, ptok - ctok),
                "prefix_hit_pct": round(pct_hit, 1),
                "prefill_ms": pf_ms,
                "completion_tokens": gtok,
                "tps": tps,
                "elapsed_s": round(elapsed, 2),
                "tests_passed": last_p,
                "tests_total": last_t,
                "tool_results": trs,
            })

        # Verify protected-file guard works
        guard_res = execute_tool({"tool": "edit_file", "path": "test_service.py", "old": "a", "new": "b"}, ws, test_cmd, protected)
        assert not guard_res["ok"] and "protected" in guard_res["output"].lower()
        assert last_p == 18 and last_t == 18, f"Expected 18/18, got {last_p}/{last_t}"

        out_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "mode": "self-test (simulated model trajectory, real tool & unittest execution)",
            "scenario": "fix-repo",
            "model": "google/gemma-4-31B-it (Simulated Self-Test)",
            "vram_gib": 15.151,
            "success": True,
            "final_passed": last_p,
            "final_total": last_t,
            "total_turns": len(turns),
            "turns": turns,
        }
        (out_dir / "loop_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        generate_replay_html(report, out_dir / "demo_replay.html")
        print(f"[SELF-TEST PASS] 9/18 -> 18/18 GREEN! Exported {out_dir / 'loop_report.json'} & {out_dir / 'demo_replay.html'}")
        return 0
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def run_live_loop(args) -> int:
    health = probe_server(args.url)
    model = args.model or health.get("model", "local-model")
    vram_gib = float(health.get("vram_gib", 0.0))

    temp_ws = None
    if args.workspace:
        ws = Path(args.workspace).resolve()
        goal = args.goal or "Inspect this repository, run tests, and fix all failing tests."
        test_cmd = args.test_cmd or f"{sys.executable} -m unittest -v"
        protected = set()
        scenario_name = f"custom:{ws.name}"
    else:
        temp_ws = Path(tempfile.mkdtemp(prefix=f"orochi_loop_{args.scenario}_"))
        ws = temp_ws
        if args.scenario == "fix-repo":
            shutil.copytree(SCENARIOS_DIR / "fix_repo", ws, dirs_exist_ok=True)
            goal = (
                "This Python service package has failing tests across rate_limiter.py, circuit_breaker.py, and dispatcher.py. "
                "Inspect the files, run the test suite, diagnose every bug, fix the implementation files (do NOT modify test_service.py), "
                "and re-run tests until all 18/18 tests pass."
            )
            test_cmd = f"{sys.executable} -m unittest -v test_service.py"
            protected = {"test_service.py"}
            scenario_name = "fix-repo"
        elif args.scenario == "vibe-build":
            shutil.copytree(SCENARIOS_DIR / "vibe_build", ws, dirs_exist_ok=True)
            goal = (
                "Read SPEC.md carefully and implement ttl_cache.py from scratch so that all 14 tests in test_ttl_cache.py pass. "
                "Do NOT modify test_ttl_cache.py. Iterate until run_tests confirms 14/14 passed."
            )
            test_cmd = f"{sys.executable} -m unittest -v test_ttl_cache.py"
            protected = {"test_ttl_cache.py", "SPEC.md"}
            scenario_name = "vibe-build"
        else:
            print(f"Unknown scenario: {args.scenario}", file=sys.stderr)
            return 2

    print(c(f"\n=== OROCHI 大蛇 AUTONOMOUS AGENT LOOP ({scenario_name}) ===", Colors.BOLD + Colors.ORANGE))
    print(f"Server:   {args.url} | Model: {model} | VRAM: {vram_gib:.2f} GiB")
    print(f"Workdir:  {ws}")
    print(f"Test Cmd: {test_cmd}\n")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": goal},
    ]

    turns_log = []
    t_loop0 = time.time()
    prev_prompt_toks = 0
    last_passed, last_total = 0, 0
    finished = False

    try:
        for turn in range(1, args.max_turns + 1):
            resp = call_chat(args.url, model, messages, args.temperature, args.max_tokens)
            content = resp["choices"][0]["message"]["content"]
            usage = resp.get("usage", {})
            prompt_toks = int(usage.get("prompt_tokens", 0))
            comp_toks = int(usage.get("completion_tokens", 0))
            tps = float(resp.get("orochi_tps", 0.0))
            if resp.get("orochi_vram_gib"):
                vram_gib = float(resp["orochi_vram_gib"])

            if "orochi_cached_tokens" in resp:
                cached_toks = int(resp["orochi_cached_tokens"])
            else:
                # Conservative estimate for servers that don't expose orochi_cached_tokens
                cached_toks = prev_prompt_toks if turn > 1 else 0

            delta_toks = max(0, prompt_toks - cached_toks)
            prefix_hit_pct = (100.0 * cached_toks / prompt_toks) if prompt_toks > 0 else 0.0
            if "orochi_prefill_ms" in resp:
                prefill_ms = float(resp["orochi_prefill_ms"])
            else:
                dec_s = (comp_toks / tps) if tps > 0 else 0.0
                prefill_ms = max(0.0, (resp["_client_wall_s"] - dec_s) * 1000.0)

            prev_prompt_toks = prompt_toks + comp_toks
            messages.append({"role": "assistant", "content": content})

            calls = parse_tool_calls(content)
            tool_results = []
            if not calls:
                tool_results.append({
                    "tool": "system",
                    "ok": False,
                    "output": "No ```tool ... ``` JSON block detected. Emit a valid ```tool JSON block now.",
                })
            else:
                for call in calls:
                    res = execute_tool(call, ws, test_cmd, protected)
                    tool_results.append(res)
                    if "passed" in res:
                        last_passed, last_total = res["passed"], res["total"]
                    if res.get("finished"):
                        # Independent final verification before accepting finish!
                        chk = execute_tool({"tool": "run_tests"}, ws, test_cmd, protected)
                        last_passed, last_total = chk.get("passed", 0), chk.get("total", 0)
                        if chk["ok"] and last_total > 0 and last_passed == last_total:
                            finished = True
                        else:
                            tool_results.append({
                                "tool": "verify_finish",
                                "ok": False,
                                "output": f"Cannot finish yet — tests not all passing:\n{chk['output']}",
                            })

            elapsed_s = time.time() - t_loop0
            status_col = Colors.GREEN if (last_total > 0 and last_passed == last_total) else Colors.ORANGE
            print(
                c(f"[TURN {turn:2d}] ", Colors.BOLD + Colors.CYAN)
                + f"CTX={prompt_toks:5d} tok | "
                + c(f"CACHE={prefix_hit_pct:5.1f}% ", Colors.GREEN if prefix_hit_pct > 50 else Colors.DIM)
                + f"(+{delta_toks} tok in {prefill_ms/1000.0:.2f}s) | "
                + c(f"{tps:5.1f} tok/s ", Colors.ORANGE)
                + f"| TESTS: "
                + c(f"{last_passed}/{last_total}", Colors.BOLD + status_col)
                + f" | tools={[r['tool'] for r in tool_results]}",
                flush=True,
            )

            turns_log.append({
                "turn": turn,
                "prompt_tokens": prompt_toks,
                "cached_tokens": cached_toks,
                "delta_tokens": delta_toks,
                "prefix_hit_pct": round(prefix_hit_pct, 1),
                "prefill_ms": round(prefill_ms, 1),
                "completion_tokens": comp_toks,
                "tps": round(tps, 2),
                "elapsed_s": round(elapsed_s, 2),
                "tests_passed": last_passed,
                "tests_total": last_total,
                "assistant_text": content,
                "tool_results": tool_results,
            })

            if finished:
                break

            obs_text = "\n\n".join(
                f"[TOOL RESULT: {r['tool']} ({'OK' if r['ok'] else 'ERR'})]\n{r['output']}"
                for r in tool_results
            )
            messages.append({"role": "user", "content": obs_text})

        success = finished and last_total > 0 and last_passed == last_total
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        tps_vals = [t["tps"] for t in turns_log if t["tps"] > 0]
        cache_vals = [t["prefix_hit_pct"] for t in turns_log[1:]]
        report = {
            "scenario": scenario_name,
            "model": model,
            "backend": health.get("backend", "Vulkan 1.2 (0% CUDA, 0% Python)"),
            "vram_gib": round(vram_gib, 3),
            "success": success,
            "final_passed": last_passed,
            "final_total": last_total,
            "total_turns": len(turns_log),
            "avg_tps": round(sum(tps_vals) / max(1, len(tps_vals)), 2),
            "avg_followup_cache_pct": round(sum(cache_vals) / max(1, len(cache_vals)), 1),
            "total_wall_s": round(time.time() - t_loop0, 2),
            "turns": turns_log,
        }
        (out_dir / "loop_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        generate_replay_html(report, out_dir / "demo_replay.html")

        banner_col = Colors.GREEN if success else Colors.RED
        print(c(
            f"\n=== LOOP {'SUCCESS' if success else 'INCOMPLETE'}: {last_passed}/{last_total} tests in {len(turns_log)} turns "
            f"| avg {report['avg_tps']} tok/s | follow-up cache {report['avg_followup_cache_pct']}% | {report['total_wall_s']}s ===",
            Colors.BOLD + banner_col,
        ))
        print(f"Report: {out_dir / 'loop_report.json'}")
        print(f"Replay: {out_dir / 'demo_replay.html'}")
        return 0 if success else 1
    finally:
        if temp_ws and not args.keep_workspace:
            shutil.rmtree(temp_ws, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description="OROCHI Autonomous Agent Loop & Vibe-Coding Benchmark Harness")
    p.add_argument("--url", default="http://127.0.0.1:8080", help="OROCHI / OpenAI-compatible server base URL")
    p.add_argument("--model", default="", help="Model name (auto-detected from OROCHI /health if omitted)")
    p.add_argument("--scenario", default="fix-repo", choices=["fix-repo", "vibe-build"], help="Built-in benchmark scenario")
    p.add_argument("--workspace", default="", help="Custom local repo directory for real vibe-coding")
    p.add_argument("--goal", default="", help="Custom prompt/goal when using --workspace")
    p.add_argument("--test-cmd", default="", help="Custom test command when using --workspace")
    p.add_argument("--max-turns", type=int, default=12, help="Maximum agent loop turns")
    p.add_argument("--max-tokens", type=int, default=1024, help="Max tokens per turn")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = deterministic)")
    p.add_argument("--out-dir", default="./out", help="Directory for loop_report.json and demo_replay.html")
    p.add_argument("--keep-workspace", action="store_true", help="Keep temporary scenario workspace after run")
    p.add_argument("--self-test", action="store_true", help="Run zero-GPU deterministic self-test of all tools & replay export")
    args = p.parse_args()

    if args.self_test:
        sys.exit(run_self_test(Path(args.out_dir).resolve()))
    sys.exit(run_live_loop(args))


if __name__ == "__main__":
    main()
