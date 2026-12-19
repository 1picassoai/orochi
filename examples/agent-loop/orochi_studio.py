#!/usr/bin/env python3
"""
OROCHI DEV <-> QA Studio — Prefix-Cache-Native Autonomous Coding Loop
Zero external dependencies (Python stdlib only). Connects to any local OROCHI
Pure Vulkan 1.2 server (default: http://127.0.0.1:8080).

Key architectural properties:
  - Single append-only conversation prefix across DEV & QA roles -> 95%+ KV + DeltaNet cache reuse
  - Real subprocess test execution (unittest / pytest / node --test)
  - Automatic QA rejection + bug traceback bounce back to DEV until 100% real tests pass
  - Live SSE token streaming with exact TTFT, prefix cache hit %, and tok/s telemetry
"""

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


STUDIO_SYSTEM_PROMPT = """You are an autonomous two-role engineering team (DEV and QA) operating inside a live local workspace.
You strictly follow the [ROLE: DEV] or [ROLE: QA] tag at the start of each instruction.

Output rules:
- Emit every file using a single fenced block with NO nested language fence inside it:
```file:relative/path.ext
<complete raw file contents directly here — never put ```python inside it>
```
- When [ROLE: DEV]: write clean, dependency-free, production-grade code (Python 3 stdlib or Node.js). Never truncate files. Never weaken or delete QA tests when fixing bugs. Keep commentary to 1-2 short sentences.
- When [ROLE: QA]: audit DEV's implementation carefully against every requirement, write a thorough runnable automated test suite (e.g. `test_suite.py` using stdlib `unittest`, or `test_suite.mjs` using `node:test`) covering happy paths, edge cases, and error handling, AND emit the exact run command:
```qa_cmd
{"cmd": "python3 -m unittest -v test_suite.py"}
```
"""


def probe_orochi(base_url: str, timeout: float = 2.5) -> dict:
    url = base_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
            data["online"] = True
            return data
    except Exception as exc:
        return {"online": False, "error": str(exc)}


def call_llm_stream(
    base_url: str,
    model: str,
    messages: list,
    temperature: float = 0.1,
    max_tokens: int = 2048,
    on_token=None,
    cancel_fn=None,
) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    t_first = None
    chunks = []
    n_tok = 0
    last_tps = 0.0
    last_vram = 0.0
    prompt_toks = 0
    cached_toks = 0
    prefill_ms = 0.0

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            if cancel_fn and cancel_fn():
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                continue
            try:
                obj = json.loads(body)
            except Exception:
                continue

            if "orochi_tps" in obj:
                last_tps = float(obj.get("orochi_tps") or last_tps)
            if "orochi_vram_gib" in obj:
                last_vram = float(obj.get("orochi_vram_gib") or last_vram)
            if "orochi_cached_tokens" in obj:
                cached_toks = int(obj.get("orochi_cached_tokens") or 0)
            if "orochi_prompt_tokens" in obj:
                prompt_toks = int(obj.get("orochi_prompt_tokens") or prompt_toks)
            if "orochi_prefill_ms" in obj:
                prefill_ms = float(obj.get("orochi_prefill_ms") or prefill_ms)
            usage = obj.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens"):
                    prompt_toks = int(usage["prompt_tokens"])
                if usage.get("completion_tokens"):
                    n_tok = max(n_tok, int(usage["completion_tokens"]))

            delta = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
            if delta:
                now = time.time()
                if t_first is None:
                    t_first = now
                    if prefill_ms <= 0.0:
                        prefill_ms = (t_first - t0) * 1000.0
                chunks.append(delta)
                n_tok = max(n_tok + 1, int(obj.get("orochi_tok") or (n_tok + 1)))
                if on_token:
                    on_token(delta, n_tok, prefill_ms, last_tps, last_vram, prompt_toks, cached_toks)

    wall = time.time() - t0
    full_text = "".join(chunks)
    if t_first is None:
        t_first = time.time()
    if prefill_ms <= 0.0:
        prefill_ms = (t_first - t0) * 1000.0
    gen_dt = max(1e-4, time.time() - t_first)
    if last_tps <= 0.0 and n_tok > 0:
        last_tps = n_tok / gen_dt
    if prompt_toks == 0:
        prompt_toks = max(1, sum(len(m.get("content", "")) for m in messages) // 4)

    return {
        "choices": [{"message": {"role": "assistant", "content": full_text}}],
        "usage": {"prompt_tokens": prompt_toks, "completion_tokens": n_tok},
        "orochi_cached_tokens": cached_toks,
        "orochi_prefill_ms": round(prefill_ms, 1),
        "orochi_tps": round(last_tps, 2),
        "orochi_vram_gib": round(last_vram, 3),
        "_wall_s": round(wall, 2),
    }


def strip_thoughts(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.S)
    return text.strip()


def extract_files(text: str) -> list:
    clean = strip_thoughts(text)
    # Normalize common LLM double-fence mistake:
    #   ```file:foo.py\n```python\n...code...\n```\n``` -> ```file:foo.py\n...code...\n```
    clean = re.sub(
        r"(```file:[^\n`]+)\r?\n```[a-zA-Z0-9_+-]*\r?\n",
        r"\1\n",
        clean,
    )
    out = []
    # Match closing fence only on its own line so inner backticks never truncate files
    for m in re.finditer(r"```file:([^\n`]+)\r?\n(.*?)(?:\r?\n```[ \t]*(?=\r?\n|$)|\Z)", clean, flags=re.S):
        rel = m.group(1).strip().strip("`\"' ")
        content = m.group(2)
        # Strip any accidental trailing empty fence line left by double-fencing
        content = re.sub(r"\r?\n```[ \t]*$", "", content)
        if rel and content.strip():
            out.append((rel, content.rstrip() + "\n"))
    if not out:
        # Fallback: standard ```typescript/tsx/ts/js/python block with optional filename hint above or on line 1
        for m in re.finditer(r"(?:(?:`|[*_# ]+)([A-Za-z0-9_./-]+\.(?:tsx?|jsx?|py|mjs|json|sh))(?:`|[*_ ]+)?[^\n]*\r?\n)?```(python|py|javascript|js|jsx|typescript|tsx|ts)\r?\n(.*?)\r?\n```[ \t]*(?=\r?\n|$)", clean, flags=re.S):
            lang = (m.group(2) or "").lower()
            content = m.group(3)
            rel = (m.group(1) or "").strip()
            if not rel:
                first_ln = content.lstrip().splitlines()[0] if content.strip() else ""
                fm = re.search(r"([A-Za-z0-9_./-]+\.(?:tsx?|jsx?|py|mjs))", first_ln)
                if fm:
                    rel = fm.group(1)
                else:
                    rel = "solution.tsx" if lang == "tsx" else ("solution.ts" if lang in ("ts", "typescript") else ("solution.js" if lang in ("js", "jsx", "javascript") else "solution.py"))
            if content.strip():
                out.append((rel, content.rstrip() + "\n"))
    return out


def extract_json_block(text: str, tag: str) -> dict:
    clean = strip_thoughts(text)
    m = re.search(rf"```{re.escape(tag)}\s*\r?\n(.*?)```", clean, flags=re.S)
    if m:
        raw = m.group(1).strip()
        try:
            return json.loads(raw)
        except Exception:
            m2 = re.search(r"\{.*\}", raw, flags=re.S)
            if m2:
                try:
                    return json.loads(m2.group(0))
                except Exception:
                    pass
    return {}


def safe_write(workspace: Path, rel: str, content: str) -> str:
    rel_clean = rel.replace("\\", "/").lstrip("/")
    target = (workspace / rel_clean).resolve()
    ws_res = workspace.resolve()
    if target != ws_res and ws_res not in target.parents:
        raise ValueError(f"Unsafe path: {rel}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return rel_clean


def list_workspace_files(workspace: Path) -> list:
    out = []
    if not workspace or not workspace.exists():
        return out
    for p in sorted(workspace.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(workspace).parts
        if (
            "__pycache__" in rel_parts
            or "node_modules" in rel_parts
            or any(part.startswith(".") for part in rel_parts)
        ):
            continue
        rel = p.relative_to(workspace).as_posix()
        txt = p.read_text(encoding="utf-8", errors="replace")
        out.append({"path": rel, "lines": len(txt.splitlines()), "bytes": len(txt.encode("utf-8")), "content": txt})
    return out


def detect_default_test_cmd(workspace: Path) -> str:
    files = [f["path"] for f in list_workspace_files(workspace)]
    ts_tests = [f for f in files if f.endswith((".ts", ".tsx")) and ("test" in Path(f).name.lower() or "spec" in Path(f).name.lower())]
    if ts_tests:
        return "jest"
    py_tests = [f for f in files if f.endswith(".py") and ("test" in Path(f).name.lower())]
    if py_tests:
        return f"{sys.executable} -m unittest -v " + " ".join(py_tests)
    js_tests = [f for f in files if (f.endswith(".mjs") or f.endswith(".js")) and ("test" in Path(f).name.lower())]
    if js_tests:
        return "node --test " + " ".join(js_tests)
    if any(f.endswith((".ts", ".tsx")) for f in files):
        return "jest"
    return f"{sys.executable} -m unittest discover -v"


def ensure_ts_runner_config(workspace: Path):
    runner_dir = Path("/opt/orochi-ts-runner")
    runner = runner_dir / "node_modules"
    dist_dir = workspace / ".orochi_dist"
    if dist_dir.exists():
        shutil.rmtree(dist_dir, ignore_errors=True)
    ws_files = [f["path"] for f in list_workspace_files(workspace)]
    has_tsx = any(f.endswith(".tsx") for f in ws_files)
    tsconfig_p = workspace / ".tsconfig.orochi.json"
    tsconfig_p.write_text(json.dumps({
        "compilerOptions": {
            "target": "ES2020",
            "module": "CommonJS",
            "lib": ["ES2020", "DOM", "DOM.Iterable"],
            "jsx": "react-jsx",
            "strict": True,
            "esModuleInterop": True,
            "skipLibCheck": True,
            "outDir": str(dist_dir),
            "typeRoots": [str(runner / "@types")],
            "types": ["jest", "react", "react-dom"] if has_tsx else ["jest"],
        },
        "include": ["*.ts", "**/*.ts", "*.tsx", "**/*.tsx"],
    }, indent=2), encoding="utf-8")
    jest_setup_p = runner_dir / "jest.setup.cjs"
    jest_setup_p.write_text("try { require('@testing-library/jest-dom'); } catch (e) {}\n", encoding="utf-8")
    jest_cfg_p = runner_dir / "jest.config.cjs"
    env_name = "jsdom" if has_tsx else "node"
    setup_line = f"  setupFilesAfterEnv: [{json.dumps(str(jest_setup_p))}],\n" if has_tsx else ""
    jest_cfg_p.write_text(
        f"module.exports = {{\n"
        f"  rootDir: {json.dumps(str(dist_dir))},\n"
        f"  testEnvironment: {json.dumps(env_name)},\n"
        f"{setup_line}"
        f"  testMatch: ['**/?(*.)+(spec|test).js'],\n"
        f"}};\n",
        encoding="utf-8",
    )


def parse_test_counts(output: str, returncode: int) -> tuple:
    # Jest format: "Tests:       2 failed, 12 passed, 14 total" or "Tests:       14 passed, 14 total"
    m_jest = re.search(r"Tests:\s+([^\n]+)", output)
    if m_jest:
        line = m_jest.group(1)
        m_p = re.search(r"(\d+)\s+passed", line)
        m_t = re.search(r"(\d+)\s+total", line)
        if m_t:
            p = int(m_p.group(1)) if m_p else 0
            t = int(m_t.group(1))
            return p, t
    m_ran = re.search(r"Ran\s+(\d+)\s+test", output)
    if m_ran:
        total = int(m_ran.group(1))
        m_f = re.search(r"failures=(\d+)", output)
        m_e = re.search(r"errors=(\d+)", output)
        fails = int(m_f.group(1)) if m_f else 0
        errs = int(m_e.group(1)) if m_e else 0
        passed = total if (returncode == 0 and fails == 0 and errs == 0) else max(0, total - fails - errs)
        return passed, total
    m_p = re.search(r"(\d+)\s+passed", output)
    m_f = re.search(r"(\d+)\s+failed", output)
    if m_p or m_f:
        p = int(m_p.group(1)) if m_p else 0
        f = int(m_f.group(1)) if m_f else 0
        return p, p + f
    m_nt = re.search(r"#\s*tests\s+(\d+)", output)
    m_np = re.search(r"#\s*pass\s+(\d+)", output)
    if m_nt and m_np:
        return int(m_np.group(1)), int(m_nt.group(1))
    return (1, 1) if returncode == 0 else (0, 0)


def run_test_command(workspace: Path, cmd: str) -> dict:
    files = [f["path"] for f in list_workspace_files(workspace)]
    has_ts = any(f.endswith((".ts", ".tsx")) for f in files)
    cmd_clean = (cmd or "").strip()
    if not cmd_clean:
        cmd_clean = detect_default_test_cmd(workspace)
    # If workspace is TypeScript and cmd is jest/npx/npm/tsc, run real tsc + jest using preinstalled runner
    is_ts_cmd = has_ts and (
        cmd_clean == "jest"
        or cmd_clean.startswith(("jest ", "npx jest", "npm test", "tsc "))
        or "unittest" in cmd_clean
    )
    env = os.environ.copy()
    display_cmd = cmd_clean
    if is_ts_cmd and Path("/opt/orochi-ts-runner/node_modules/.bin/jest").exists():
        ensure_ts_runner_config(workspace)
        runner_bin = "/opt/orochi-ts-runner/node_modules/.bin"
        env["NODE_PATH"] = "/opt/orochi-ts-runner/node_modules"
        env["PATH"] = f"{runner_bin}:/opt/node/bin:" + env.get("PATH", "")
        cmd_clean = (
            f"{runner_bin}/tsc -p {workspace / '.tsconfig.orochi.json'} && "
            f"(cd /opt/orochi-ts-runner && {runner_bin}/jest --no-cache --runInBand --verbose)"
        )
        display_cmd = "tsc && jest --verbose"
    else:
        allowed_prefixes = ("python3 ", "python ", sys.executable + " ", "pytest ", "node ", "npm test", "npx ", "jest")
        if not any(cmd_clean.startswith(pre) for pre in allowed_prefixes):
            cmd_clean = detect_default_test_cmd(workspace)
            display_cmd = cmd_clean
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd_clean,
            shell=True,
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        passed, total = parse_test_counts(combined, proc.returncode)
        return {
            "cmd": display_cmd,
            "exit_code": proc.returncode,
            "passed": passed,
            "total": total,
            "sec": round(time.time() - t0, 2),
            "output": combined[-4500:] if len(combined) > 4500 else combined,
        }
    except subprocess.TimeoutExpired:
        return {
            "cmd": display_cmd,
            "exit_code": 124,
            "passed": 0,
            "total": 0,
            "sec": 45.0,
            "output": "TIMEOUT: Test execution exceeded 45s.",
        }


class StudioSession:
    def __init__(self, orochi_url: str):
        self.orochi_url = orochi_url
        self.lock = threading.Lock()
        self.workspace = Path(tempfile.mkdtemp(prefix="orochi_studio_ws_"))
        self.running = False
        self.cancel = False
        self.phase = "idle"  # idle | dev | qa_write | qa_exec | approved | stopped | max_cycles | error
        self.cycle = 0
        self.max_cycles = 5
        self.events = []
        self.live_stream = ""
        self.live_toks = 0
        self.live_role = ""
        self.test_cmd = ""
        self.has_qa_suite = False
        self.messages = [{"role": "system", "content": STUDIO_SYSTEM_PROMPT}]
        self.cached_health = probe_orochi(orochi_url)
        self.cached_health_ts = time.time()
        self.t_start = 0.0
        self.last_metrics = {
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "prefix_hit_pct": 0.0,
            "prefill_ms": 0.0,
            "tps": 0.0,
            "vram_gib": float(self.cached_health.get("vram_gib") or 0.0),
            "tests_passed": 0,
            "tests_total": 0,
            "elapsed_s": 0.0,
        }

    def get_health_fast(self) -> dict:
        # Never block /api/state on OROCHI's single-threaded /health while streaming!
        if not self.running and (time.time() - self.cached_health_ts > 5.0):
            h = probe_orochi(self.orochi_url, timeout=1.5)
            with self.lock:
                if h.get("online") or not self.cached_health.get("online"):
                    self.cached_health = h
                self.cached_health_ts = time.time()
                if h.get("vram_gib"):
                    self.last_metrics["vram_gib"] = float(h["vram_gib"])
        with self.lock:
            return dict(self.cached_health)

    def reset(self):
        with self.lock:
            if self.running:
                self.cancel = True
                return False
            shutil.rmtree(self.workspace, ignore_errors=True)
            self.workspace = Path(tempfile.mkdtemp(prefix="orochi_studio_ws_"))
            self.phase = "idle"
            self.cycle = 0
            self.events = []
            self.live_stream = ""
            self.live_toks = 0
            self.live_role = ""
            self.test_cmd = ""
            self.has_qa_suite = False
            self.messages = [{"role": "system", "content": STUDIO_SYSTEM_PROMPT}]
            self.t_start = 0.0
            self.last_metrics.update(
                {
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "prefix_hit_pct": 0.0,
                    "prefill_ms": 0.0,
                    "tps": 0.0,
                    "tests_passed": 0,
                    "tests_total": 0,
                    "elapsed_s": 0.0,
                }
            )
            return True

    def add_event(self, ev: dict):
        with self.lock:
            ev["id"] = len(self.events) + 1
            ev["ts"] = round(time.time() - self.t_start, 1) if self.t_start else 0.0
            self.events.append(ev)

    def _record_llm_metrics(self, resp: dict) -> dict:
        usage = resp.get("usage", {})
        ptok = int(usage.get("prompt_tokens", 0))
        gtok = int(usage.get("completion_tokens", 0))
        ctok = int(resp.get("orochi_cached_tokens", 0))
        tps = float(resp.get("orochi_tps", 0.0))
        vram = float(resp.get("orochi_vram_gib", 0.0))
        pf_ms = float(resp.get("orochi_prefill_ms", 0.0))
        hit_pct = (100.0 * ctok / ptok) if ptok > 0 else 0.0
        m = {
            "prompt_tokens": ptok,
            "cached_tokens": ctok,
            "delta_tokens": max(0, ptok - ctok),
            "prefix_hit_pct": round(hit_pct, 1),
            "prefill_ms": round(pf_ms, 1),
            "completion_tokens": gtok,
            "tps": round(tps, 2),
            "vram_gib": round(vram, 3),
        }
        with self.lock:
            self.last_metrics["prompt_tokens"] = ptok
            self.last_metrics["cached_tokens"] = ctok
            self.last_metrics["prefix_hit_pct"] = m["prefix_hit_pct"]
            self.last_metrics["prefill_ms"] = m["prefill_ms"]
            self.last_metrics["tps"] = m["tps"]
            if vram > 0:
                self.last_metrics["vram_gib"] = m["vram_gib"]
            if self.t_start:
                self.last_metrics["elapsed_s"] = round(time.time() - self.t_start, 1)
        return m

    def _make_streamer(self, role_label: str):
        with self.lock:
            self.live_stream = ""
            self.live_toks = 0
            self.live_role = role_label

        def _cb(delta: str, tok_count: int, ttft_ms: float, tps: float, vram: float, ptok: int, ctok: int):
            with self.lock:
                self.live_stream += delta
                self.live_toks = tok_count
                self.last_metrics["prefill_ms"] = round(ttft_ms, 1)
                self.last_metrics["tps"] = round(tps, 2)
                if ptok > 0:
                    self.last_metrics["prompt_tokens"] = ptok
                    self.last_metrics["cached_tokens"] = ctok
                    self.last_metrics["prefix_hit_pct"] = round(100.0 * ctok / ptok, 1)
                if vram > 0:
                    self.last_metrics["vram_gib"] = round(vram, 3)
                if self.t_start:
                    self.last_metrics["elapsed_s"] = round(time.time() - self.t_start, 1)

        return _cb

    def run_prompt_thread(self, user_prompt: str, max_cycles: int):
        health = self.get_health_fast()
        model = health.get("model", "local-model")
        is_followup = len(self.messages) > 1
        with self.lock:
            self.running = True
            self.cancel = False
            self.max_cycles = max(1, min(10, int(max_cycles)))
            if self.t_start == 0.0:
                self.t_start = time.time()

        self.add_event(
            {
                "role": "user",
                "title": "Follow-up" if is_followup else "Prompt",
                "cycle": self.cycle + 1,
                "body": user_prompt,
            }
        )

        start_cycle = self.cycle + 1
        # If user sent a follow-up requirement, QA should update/extend tests once
        need_qa_write = (not self.has_qa_suite) or is_followup
        fail_feedback = ""

        try:
            for offset in range(self.max_cycles):
                cyc = start_cycle + offset
                with self.lock:
                    if self.cancel:
                        self.phase = "stopped"
                        break
                    self.cycle = cyc
                    self.phase = "dev"

                # ---- STEP 1: DEV (Strictly appends to the single cached prefix!) ----
                if offset == 0:
                    if not is_followup:
                        dev_msg = (
                            f"[ROLE: DEV] Implement the following requirement cleanly in the workspace:\n\n"
                            f"{user_prompt}\n\n"
                            f"Output a 1-2 sentence summary and complete ```file:filename.ext``` block(s)."
                        )
                    else:
                        dev_msg = (
                            f"[ROLE: DEV] Apply this follow-up change to the workspace code above:\n\n"
                            f"{user_prompt}\n\n"
                            f"Output a 1-2 sentence summary and ONLY the updated/new ```file:filename.ext``` block(s)."
                        )
                else:
                    test_file_err = bool(re.search(r"[\w./-]+\.(?:test|spec)\.(?:tsx?|jsx?|mjs|py)\b.*(?:error TS|SyntaxError|ParseError|Unexpected token)", fail_feedback, re.I))
                    if test_file_err:
                        dev_msg = (
                            f"[ROLE: DEV] Compile/syntax error in Cycle {cyc - 1} is inside the TEST file itself.\n"
                            f"Fix the broken test file cleanly (keep all required test cases, emit the complete fixed ```file:...``` block for the test file). "
                            f"Do NOT rewrite clean implementation files unless they also have errors.\n\n"
                            f"{fail_feedback}"
                        )
                    else:
                        dev_msg = (
                            f"[ROLE: DEV] QA tests FAILED in Cycle {cyc - 1}. Fix the root cause cleanly.\n"
                            f"Do NOT weaken or delete QA tests. Output a 1-2 sentence fix note and ONLY the updated implementation ```file:...``` block(s).\n\n"
                            f"{fail_feedback}"
                        )

                self.messages.append({"role": "user", "content": dev_msg})
                dev_resp = call_llm_stream(
                    self.orochi_url,
                    model,
                    self.messages,
                    temperature=0.4,
                    max_tokens=8192,
                    on_token=self._make_streamer(f"DEV · Cycle {cyc}"),
                    cancel_fn=lambda: self.cancel,
                )
                dev_text = dev_resp["choices"][0]["message"]["content"]
                dev_m = self._record_llm_metrics(dev_resp)
                # CRITICAL: Never mutate assistant text — keep byte-for-byte identical for 98%+ KV+DeltaNet prefix cache hit!
                dev_was_truncated = (dev_m["completion_tokens"] >= 8185 or dev_text.count("```") % 2 == 1)
                self.messages.append({"role": "assistant", "content": dev_text})

                written_dev = []
                for rel, content in extract_files(dev_text):
                    written_dev.append(safe_write(self.workspace, rel, content))

                dev_note = re.sub(r"```.*?```", "", strip_thoughts(dev_text), flags=re.S).strip()
                if not dev_note:
                    dev_note = f"Updated {', '.join(written_dev)}." if written_dev else "Completed engineering pass."

                self.add_event(
                    {
                        "role": "dev",
                        "title": f"DEV · Cycle {cyc}" + (" · Fix" if offset > 0 else ""),
                        "cycle": cyc,
                        "body": dev_note[:1000],
                        "files": written_dev,
                        "metrics": dev_m,
                    }
                )

                with self.lock:
                    if self.cancel:
                        self.phase = "stopped"
                        break

                # ---- STEP 2: QA WRITES/UPDATES TESTS (ONLY ONCE per prompt — 95%+ prefix cached!) ----
                written_qa = []
                qa_m = None
                ws_files_now = [f["path"] for f in list_workspace_files(self.workspace)]
                has_ts_ws = any(f.endswith((".ts", ".tsx")) for f in ws_files_now) or bool(re.search(r"\b(?:typescript|jest|\.tsx?)\b", user_prompt, re.I))
                has_existing_ts_test = any(
                    f.endswith((".ts", ".tsx")) and ("test" in Path(f).name.lower() or "spec" in Path(f).name.lower())
                    for f in ws_files_now
                )
                if need_qa_write and has_existing_ts_test and not is_followup:
                    # DEV already wrote the requested *.test.ts suite; run real tsc + jest immediately!
                    self.test_cmd = "jest"
                    self.has_qa_suite = True
                    need_qa_write = False
                elif need_qa_write:
                    with self.lock:
                        self.phase = "qa_write"
                    if has_ts_ws:
                        qa_msg = (
                            "[ROLE: QA] Audit DEV's TypeScript implementation above against every requirement. "
                            "Write a thorough runnable Jest test suite (`*.test.ts`) covering normal behavior, edge cases, and error handling. "
                            "Emit ```file:test_suite.test.ts``` (raw TypeScript directly inside, no nested ```ts fence) and ```qa_cmd\n{\"cmd\": \"jest\"}\n```."
                        )
                    elif not self.has_qa_suite:
                        qa_msg = (
                            "[ROLE: QA] Audit DEV's implementation above against every requirement. "
                            "Write a thorough runnable automated test suite (`test_suite.py` using stdlib `unittest`, or `test_suite.mjs` using `node:test`) "
                            "covering normal behavior, edge cases, and failure modes. "
                            "Emit ```file:test_suite.py``` (raw code directly inside, no nested fence) and ```qa_cmd\n{\"cmd\": \"python3 -m unittest -v test_suite.py\"}\n```."
                        )
                    else:
                        qa_msg = (
                            "[ROLE: QA] Update the test file to verify the new follow-up requirement above "
                            "while keeping existing regression tests. Emit the updated ```file:...``` and ```qa_cmd```."
                        )
                    self.messages.append({"role": "user", "content": qa_msg})
                    qa_resp = call_llm_stream(
                        self.orochi_url,
                        model,
                        self.messages,
                        temperature=0.3,
                        max_tokens=4096,
                        on_token=self._make_streamer(f"QA · Writing Tests"),
                        cancel_fn=lambda: self.cancel,
                    )
                    qa_text = qa_resp["choices"][0]["message"]["content"]
                    self.messages.append({"role": "assistant", "content": qa_text})
                    qa_m = self._record_llm_metrics(qa_resp)

                    for rel, content in extract_files(qa_text):
                        written_qa.append(safe_write(self.workspace, rel, content))
                    qa_cmd_obj = extract_json_block(qa_text, "qa_cmd")
                    if qa_cmd_obj.get("cmd"):
                        self.test_cmd = qa_cmd_obj["cmd"]
                    self.has_qa_suite = True
                    need_qa_write = False

                with self.lock:
                    if self.cancel:
                        self.phase = "stopped"
                        break
                    self.phase = "qa_exec"
                    self.live_stream = ""
                    self.live_role = "QA · Running Tests"

                # ---- STEP 3: REAL SUBPROCESS TEST EXECUTION (0.05s, ZERO LLM PREFILL!) ----
                exec_res = run_test_command(self.workspace, self.test_cmd)
                with self.lock:
                    self.last_metrics["tests_passed"] = exec_res["passed"]
                    self.last_metrics["tests_total"] = exec_res["total"]
                    self.last_metrics["elapsed_s"] = round(time.time() - self.t_start, 1)

                tests_green = (
                    exec_res["exit_code"] == 0
                    and exec_res["total"] > 0
                    and exec_res["passed"] == exec_res["total"]
                )
                verdict = "PASS" if tests_green else "FAIL"

                if tests_green:
                    summary = f"All {exec_res['passed']}/{exec_res['total']} tests passed in {exec_res['sec']}s."
                else:
                    summary = (
                        f"{exec_res['passed']}/{exec_res['total']} tests passed "
                        f"(exit {exec_res['exit_code']}). Bouncing traceback back to DEV."
                    )

                self.add_event(
                    {
                        "role": "qa",
                        "title": f"QA · Cycle {cyc} · {'Approved' if tests_green else 'Rejected → DEV'}",
                        "cycle": cyc,
                        "verdict": verdict,
                        "body": summary,
                        "files": written_qa,
                        "test_run": exec_res,
                        "metrics": qa_m,
                    }
                )

                if tests_green:
                    with self.lock:
                        self.phase = "approved"
                    break

                # Concise failure traceback for DEV's next prefix-cached delta turn
                out_tail = exec_res["output"][-1600:] if len(exec_res["output"]) > 1600 else exec_res["output"]
                fail_feedback = (
                    f"Command: {exec_res['cmd']}\n"
                    f"Result: {exec_res['passed']}/{exec_res['total']} passed (exit {exec_res['exit_code']})\n"
                    f"Traceback:\n```\n{out_tail}\n```"
                )

            with self.lock:
                if self.phase not in ("approved", "stopped"):
                    self.phase = "max_cycles"
        except Exception as exc:
            self.add_event(
                {
                    "role": "system",
                    "title": "Error",
                    "cycle": self.cycle,
                    "body": str(exc),
                }
            )
            with self.lock:
                self.phase = "error"
        finally:
            with self.lock:
                self.running = False
                self.live_stream = ""
                self.live_role = ""
                if self.t_start:
                    self.last_metrics["elapsed_s"] = round(time.time() - self.t_start, 1)


STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1" />
<title>OROCHI · DEV ↔ QA Studio</title>
<style>
  :root {
    --bg: #0f1014;
    --surface: #16181e;
    --surface-2: #1d2029;
    --border: #262a35;
    --border-strong: #343a49;
    --text: #e8ebf2;
    --muted: #8b93a7;
    --dim: #5d6476;
    --accent: #e8ebf2;
    --dev: #7aa2ff;
    --pass: #4ade80;
    --warn: #f59e0b;
    --err: #f87171;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 14px; line-height: 1.55; -webkit-font-smoothing: antialiased; }

  .app { display: flex; flex-direction: column; height: 100dvh; overflow: hidden; }

  /* Minimal 50px top bar */
  header {
    height: 50px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 0 18px;
    border-bottom: 1px solid var(--border);
    background: rgba(15,16,20,0.92); backdrop-filter: blur(8px);
  }
  .brand-wrap { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .logo { font-weight: 600; font-size: 14px; letter-spacing: 0.04em; color: var(--text); }
  .model-pill {
    font-size: 12px; color: var(--muted); font-family: var(--mono);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 42vw;
  }
  .dot-live { width: 7px; height: 7px; border-radius: 50%; background: var(--pass); display: inline-block; flex-shrink: 0; }
  .dot-live.busy { background: var(--dev); animation: pulse 1.2s infinite; }
  .dot-live.off { background: var(--err); }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.35} }

  .top-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
  .btn {
    background: transparent; color: var(--muted); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 10px; font-size: 12px; font-weight: 500;
    cursor: pointer; transition: all 0.12s; white-space: nowrap;
  }
  .btn:hover { background: var(--surface-2); color: var(--text); border-color: var(--border-strong); }
  .btn.active { background: var(--surface-2); color: var(--text); border-color: var(--border-strong); }

  /* Subtle single-line telemetry bar (only visible once running or after 1st turn) */
  .telemetry {
    display: none; align-items: center; justify-content: space-between; gap: 12px;
    padding: 6px 18px; font-size: 11.5px; font-family: var(--mono); color: var(--muted);
    background: var(--surface); border-bottom: 1px solid var(--border);
    overflow-x: auto; white-space: nowrap; flex-shrink: 0;
  }
  .telemetry.show { display: flex; }
  .t-group { display: flex; align-items: center; gap: 14px; }
  .t-item b { color: var(--text); font-weight: 600; }
  .t-item.good b { color: var(--pass); }
  .t-item.dev b { color: var(--dev); }
  .t-item.warn b { color: var(--warn); }

  /* Main split layout */
  .workspace { flex: 1; display: flex; min-height: 0; position: relative; }

  /* Chat column */
  .chat-col { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  .feed { flex: 1; overflow-y: auto; padding: 24px 18px 28px; }
  .feed-inner { max-width: 760px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }

  /* Empty state */
  .empty { margin: auto; padding: 56px 12px; text-align: center; max-width: 560px; }
  .empty h1 { font-size: 20px; font-weight: 600; letter-spacing: -0.01em; margin-bottom: 8px; }
  .empty p { font-size: 13.5px; color: var(--muted); margin-bottom: 22px; }
  .starters { display: flex; flex-direction: column; gap: 8px; text-align: left; }
  .starter {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 11px 14px; cursor: pointer; transition: all 0.12s;
  }
  .starter:hover { background: var(--surface-2); border-color: var(--border-strong); }
  .starter strong { display: block; font-size: 13px; font-weight: 500; color: var(--text); margin-bottom: 2px; }
  .starter span { font-size: 12px; color: var(--muted); }

  /* Messages */
  .msg-user {
    align-self: flex-end; max-width: 85%;
    background: var(--surface-2); border: 1px solid var(--border);
    border-radius: 14px; padding: 10px 14px; font-size: 14px; white-space: pre-wrap;
  }
  .msg-agent {
    border-left: 2px solid var(--border-strong);
    padding: 2px 0 2px 14px;
  }
  .msg-agent.dev { border-left-color: var(--dev); }
  .msg-agent.qa-pass { border-left-color: var(--pass); }
  .msg-agent.qa-fail { border-left-color: var(--warn); }
  .msg-agent.sys { border-left-color: var(--err); }

  .msg-head { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
  .role-tag { font-size: 11px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); }
  .msg-agent.dev .role-tag { color: var(--dev); }
  .msg-agent.qa-pass .role-tag { color: var(--pass); }
  .msg-agent.qa-fail .role-tag { color: var(--warn); }
  .msg-agent.sys .role-tag { color: var(--err); }
  .msg-meta { font-size: 11.5px; font-family: var(--mono); color: var(--dim); }

  .msg-body { font-size: 13.5px; color: var(--text); white-space: pre-wrap; word-break: break-word; }

  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 9px; }
  .chip {
    background: var(--surface); border: 1px solid var(--border); border-radius: 6px;
    padding: 3px 9px; font-size: 11.5px; font-family: var(--mono); color: var(--muted);
    cursor: pointer; transition: all 0.12s;
  }
  .chip:hover { color: var(--text); border-color: var(--border-strong); background: var(--surface-2); }

  details.term-box { margin-top: 9px; background: #0b0c10; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  details.term-box summary {
    padding: 7px 11px; font-size: 12px; font-family: var(--mono); color: var(--muted);
    cursor: pointer; user-select: none; list-style: none; display: flex; justify-content: space-between;
  }
  details.term-box summary::-webkit-details-marker { display: none; }
  details.term-box pre {
    padding: 10px 12px; font-size: 11.5px; font-family: var(--mono); color: #b9c2d6;
    border-top: 1px solid var(--border); max-height: 240px; overflow: auto; white-space: pre-wrap;
  }

  /* Live stream card */
  .live-pre {
    margin-top: 6px; background: #0b0c10; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; font-size: 12px; font-family: var(--mono); color: #c5cde0;
    max-height: 260px; overflow-y: auto; white-space: pre-wrap; word-break: break-word;
  }

  /* Clean floating composer */
  .composer-wrap { padding: 10px 18px 16px; flex-shrink: 0; background: var(--bg); }
  .composer {
    max-width: 760px; margin: 0 auto;
    background: var(--surface); border: 1px solid var(--border-strong);
    border-radius: 14px; padding: 10px 12px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .composer:focus-within { border-color: #4b556d; }
  textarea {
    width: 100%; background: transparent; border: none; outline: none; resize: none;
    color: var(--text); font-family: var(--sans); font-size: 14px; line-height: 1.5;
    min-height: 44px; max-height: 180px;
  }
  textarea::placeholder { color: var(--dim); }
  .comp-bar { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
  .comp-left { display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--dim); }
  select {
    background: var(--surface-2); color: var(--muted); border: 1px solid var(--border);
    border-radius: 6px; padding: 3px 7px; font-size: 12px; outline: none;
  }
  .send-btn {
    background: var(--text); color: var(--bg); border: none; border-radius: 8px;
    padding: 6px 14px; font-size: 12.5px; font-weight: 600; cursor: pointer;
    transition: opacity 0.12s;
  }
  .send-btn:hover { opacity: 0.9; }
  .send-btn:disabled { opacity: 0.35; cursor: not-allowed; }
  .stop-btn {
    background: rgba(248,113,113,0.14); color: var(--err); border: 1px solid rgba(248,113,113,0.35);
    border-radius: 8px; padding: 6px 13px; font-size: 12.5px; font-weight: 600; cursor: pointer;
    display: none;
  }
  .stop-btn.show { display: inline-block; }

  /* Clean slide-over / split code drawer */
  .drawer {
    width: 44%; max-width: 620px; min-width: 340px;
    border-left: 1px solid var(--border); background: #111318;
    display: none; flex-direction: column; min-height: 0;
  }
  .drawer.open { display: flex; }
  .drawer-head {
    height: 44px; padding: 0 14px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-shrink: 0;
  }
  .drawer-tabs { display: flex; gap: 4px; overflow-x: auto; padding: 8px 12px; border-bottom: 1px solid var(--border); flex-shrink: 0; }
  .ftab {
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-radius: 6px; padding: 4px 9px; font-size: 12px; font-family: var(--mono);
    cursor: pointer; white-space: nowrap;
  }
  .ftab:hover { background: var(--surface-2); color: var(--text); }
  .ftab.active { background: var(--surface-2); color: var(--text); border-color: var(--border-strong); }
  .drawer-code {
    flex: 1; overflow: auto; padding: 14px 16px; margin: 0;
    font-family: var(--mono); font-size: 12px; line-height: 1.55; color: #d5dce9;
    white-space: pre;
  }

  @media (max-width: 960px) {
    .drawer.open {
      position: absolute; inset: 0; width: 100%; max-width: none; min-width: 0; z-index: 30;
    }
    .model-pill { max-width: 36vw; }
    .feed { padding: 16px 12px 20px; }
    .composer-wrap { padding: 8px 12px 12px; }
  }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand-wrap">
      <span class="dot-live" id="dotLive"></span>
      <span class="logo">OROCHI</span>
      <span class="model-pill" id="modelLabel">Connecting...</span>
    </div>
    <div class="top-actions">
      <button class="btn" id="filesBtn" onclick="toggleDrawer()">Files (0)</button>
      <button class="btn" id="copyAllBtn" onclick="copyAllCode(this)">Copy Code</button>
      <button class="btn" onclick="downloadZip()">ZIP</button>
      <button class="btn" onclick="resetSession()">New</button>
    </div>
  </header>

  <div class="telemetry" id="telemetryBar">
    <div class="t-group">
      <span class="t-item dev" id="tStage">Idle</span>
      <span class="t-item" id="tSpeed"><b>0.0</b> tok/s</span>
      <span class="t-item good" id="tCache"><b>0%</b> cached</span>
      <span class="t-item" id="tTtft">TTFT <b>0.0s</b></span>
      <span class="t-item" id="tTests">Tests <b>0/0</b></span>
    </div>
    <span class="t-item" id="tVram"><b>0.0</b> GiB</span>
  </div>

  <div class="workspace">
    <div class="chat-col">
      <div class="feed" id="feed">
        <div class="feed-inner" id="feedInner"></div>
      </div>

      <div class="composer-wrap">
        <div class="composer">
          <textarea id="promptInput" rows="2" placeholder="Describe what DEV & QA should build, test, and verify..."></textarea>
          <div class="comp-bar">
            <div class="comp-left">
              <span>Max cycles</span>
              <select id="maxCycles">
                <option value="3">3</option>
                <option value="5" selected>5</option>
                <option value="8">8</option>
              </select>
            </div>
            <div style="display:flex;gap:8px;align-items:center;">
              <button class="stop-btn" id="stopBtn" onclick="stopLoop()">Stop</button>
              <button class="send-btn" id="sendBtn" onclick="sendPrompt()">Run</button>
            </div>
          </div>
        </div>
      </div>
    </div>

    <aside class="drawer" id="drawer">
      <div class="drawer-head">
        <span style="font-size:12.5px;font-weight:600;color:var(--text);">Workspace Files</span>
        <div style="display:flex;gap:6px;">
          <button class="btn" onclick="copyCurrentFile(this)">Copy File</button>
          <button class="btn" onclick="copyAllCode(this)">Copy All</button>
          <button class="btn" onclick="toggleDrawer(false)">Close</button>
        </div>
      </div>
      <div class="drawer-tabs" id="fileTabs"></div>
      <pre class="drawer-code" id="codeViewer">No files yet.</pre>
    </aside>
  </div>
</div>

<script>
let selectedFile = null;
let lastEvCount = -1;
let lastFileSig = "";
let wasRunning = false;
let drawerOpen = false;

const STARTERS = [
  {
    title: "Circuit Breaker State Machine",
    desc: "Sliding failure window, half-open concurrency limit, TTL ticket reclamation, full unit tests.",
    prompt: "Build a Python module `circuit_breaker.py` implementing a deterministic CircuitBreaker (Closed, Open, HalfOpen) with a sliding failure window, half-open max concurrent probes, and TTL ticket reclamation using an injected clock."
  },
  {
    title: "Token-Bucket Rate Limiter",
    desc: "Per-key quotas, burst capacity, monotonic clock, retry-after calculation, edge-case tests.",
    prompt: "Build a Python module `rate_limiter.py` implementing a per-key token bucket rate limiter with configurable rate, burst capacity, injected monotonic clock, retry_after_ms calculation, and key eviction."
  },
  {
    title: "SQLite-Free Mini LRU + TTL Cache",
    desc: "O(1) get/set/delete, per-entry TTL expiration, hit/miss stats, and capacity eviction.",
    prompt: "Build a Python module `ttl_lru.py` implementing an O(1) LRU cache with optional per-key TTL expiration using an injected clock, capacity eviction, and hit/miss/eviction metrics."
  }
];

function esc(s) {
  return String(s || "").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
}

function toggleDrawer(force) {
  drawerOpen = (typeof force === "boolean") ? force : !drawerOpen;
  document.getElementById("drawer").classList.toggle("open", drawerOpen);
  document.getElementById("filesBtn").classList.toggle("active", drawerOpen);
}

function useStarter(idx) {
  const el = document.getElementById("promptInput");
  el.value = STARTERS[idx].prompt;
  el.focus();
}

async function sendPrompt() {
  const input = document.getElementById("promptInput");
  const text = input.value.trim();
  if (!text) return;
  const maxCycles = parseInt(document.getElementById("maxCycles").value, 10) || 5;
  input.value = "";
  await fetch("/api/prompt", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({prompt: text, max_cycles: maxCycles})
  });
  pollState();
}

async function stopLoop() {
  await fetch("/api/stop", {method: "POST"});
  pollState();
}

async function resetSession() {
  await fetch("/api/reset", {method: "POST"});
  selectedFile = null;
  lastEvCount = -1;
  lastFileSig = "";
  document.getElementById("codeViewer").textContent = "No files yet.";
  pollState();
}

function downloadZip() {
  window.location.href = "/api/download";
}

async function copyTextSafe(text, btn) {
  const orig = btn ? btn.textContent : "";
  let ok = false;
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      ok = true;
    }
  } catch (e) {}
  if (!ok) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try { ok = document.execCommand("copy"); } catch (e) {}
    document.body.removeChild(ta);
  }
  if (btn) {
    btn.textContent = ok ? "Copied ✓" : "Copy failed";
    setTimeout(() => { btn.textContent = orig; }, 1600);
  }
}

async function copyCurrentFile(btn) {
  const txt = document.getElementById("codeViewer").textContent || "";
  if (!txt || txt === "No files yet.") return;
  await copyTextSafe(txt, btn);
}

async function copyAllCode(btn) {
  try {
    const r = await fetch("/api/copy_all");
    const d = await r.json();
    if (!d.content) return;
    await copyTextSafe(d.content, btn);
  } catch (e) {}
}

async function openFile(path, showDrawer = true) {
  selectedFile = path;
  if (showDrawer) toggleDrawer(true);
  const r = await fetch("/api/file?path=" + encodeURIComponent(path));
  const d = await r.json();
  document.getElementById("codeViewer").textContent = d.content || "";
  document.querySelectorAll(".ftab").forEach(el => {
    el.classList.toggle("active", el.dataset.path === path);
  });
}

function renderEmpty() {
  return `
    <div class="empty">
      <h1>Autonomous DEV ↔ QA Studio</h1>
      <p>Single-prefix cached coding loop running locally on OROCHI Pure Vulkan 1.2. DEV writes code, QA writes &amp; executes real tests, and failures automatically bounce back until green.</p>
      <div class="starters">
        ${STARTERS.map((s, i) => `
          <div class="starter" onclick="useStarter(${i})">
            <strong>${esc(s.title)}</strong>
            <span>${esc(s.desc)}</span>
          </div>
        `).join("")}
      </div>
    </div>
  `;
}

function renderEvents(events, running, phase, liveRole, liveStream, liveToks, m, files) {
  if (!events.length && !running) return renderEmpty();
  let html = "";
  for (const ev of events) {
    if (ev.role === "user") {
      html += `<div class="msg-user">${esc(ev.body)}</div>`;
      continue;
    }
    let cls = "sys";
    if (ev.role === "dev") cls = "dev";
    else if (ev.role === "qa") cls = ev.verdict === "PASS" ? "qa-pass" : "qa-fail";

    let meta = "";
    if (ev.metrics) {
      const em = ev.metrics;
      const ttft = (em.prefill_ms / 1000).toFixed(2);
      meta = `${em.tps} tok/s · ${em.prefix_hit_pct}% cached · ${ttft}s TTFT`;
    }

    let chips = "";
    if (ev.files && ev.files.length) {
      chips = `<div class="chips">${ev.files.map(f => `<span class="chip" onclick="openFile('${esc(f)}')">${esc(f)}</span>`).join("")}</div>`;
    }

    let term = "";
    if (ev.test_run) {
      const tr = ev.test_run;
      const openAttr = ev.verdict === "FAIL" ? "open" : "";
      term = `
        <details class="term-box" ${openAttr}>
          <summary><span>$ ${esc(tr.cmd)}</span><span>${tr.passed}/${tr.total} · ${tr.sec}s</span></summary>
          <pre>${esc(tr.output)}</pre>
        </details>
      `;
    }

    let copyBar = "";
    if (ev.role === "qa" && ev.verdict === "PASS") {
      copyBar = `<div class="chips" style="margin-top:10px;"><button class="btn" style="border-color:rgba(16,185,129,0.45);color:#6ee7b7;" onclick="copyAllCode(this)">Copy Final Code</button><button class="btn" onclick="toggleDrawer(true)">View Files</button></div>`;
    }

    html += `
      <div class="msg-agent ${cls}">
        <div class="msg-head">
          <span class="role-tag">${esc(ev.title)}</span>
          ${meta ? `<span class="msg-meta">${esc(meta)}</span>` : ""}
        </div>
        <div class="msg-body">${esc(ev.body)}</div>
        ${chips}
        ${term}
        ${copyBar}
      </div>
    `;
  }

  if (running) {
    const isQa = phase.startsWith("qa");
    const cls = isQa ? "qa-fail" : "dev";
    const statusText = phase === "qa_exec"
      ? "Executing test suite in workspace..."
      : (liveToks > 0
          ? `${liveToks} tok · ${Number(m.tps || 0).toFixed(1)} tok/s · ${Number(m.prefix_hit_pct || 0).toFixed(0)}% cached · ${(Number(m.prefill_ms || 0)/1000).toFixed(2)}s TTFT`
          : "Prefilling delta on GPU...");
    const preview = liveStream ? esc(liveStream.slice(-2600)) : "Waiting for first token...";
    html += `
      <div class="msg-agent ${cls}" id="liveCard">
        <div class="msg-head">
          <span class="role-tag">${esc(liveRole || phase)}</span>
          <span class="msg-meta">${esc(statusText)}</span>
        </div>
        <pre class="live-pre" id="livePre">${preview}</pre>
      </div>
    `;
  }
  if (!running && files && files.length) {
    const fileBlocks = files.map((f, idx) => `
      <details class="term-box" open style="margin-top:10px;">
        <summary>
          <span>${esc(f.path)} (${f.lines} lines)</span>
          <button class="btn" style="padding:3px 9px;font-size:11px;" onclick="event.preventDefault();event.stopPropagation();copyFinalFile(${idx}, this)">Copy ${esc(f.path)}</button>
        </summary>
        <pre style="max-height:360px;color:#e6edf3;">${esc(f.content || "")}</pre>
      </details>
    `).join("");
    const badgeCls = phase === "approved" ? "qa-pass" : "dev";
    const heading = phase === "approved" ? "FINAL VERIFIED CODE" : "FINAL WORKSPACE CODE";
    html += `
      <div class="msg-agent ${badgeCls}" id="finalCodeCard">
        <div class="msg-head">
          <span class="role-tag">${heading}</span>
          <button class="btn" style="border-color:rgba(16,185,129,0.5);color:#6ee7b7;" onclick="copyAllCode(this)">Copy All Final Code</button>
        </div>
        ${fileBlocks}
      </div>
    `;
  }
  return html;
}

let latestFinalFiles = [];
async function copyFinalFile(idx, btn) {
  const f = latestFinalFiles[idx];
  if (!f || !f.content) return;
  await copyTextSafe(f.content, btn);
}

async function pollState() {
  try {
    const r = await fetch("/api/state");
    const d = await r.json();
    const h = d.health || {};
    const m = d.metrics || {};

    const dot = document.getElementById("dotLive");
    dot.className = "dot-live" + (d.running ? " busy" : (h.online ? "" : " off"));
    const shortModel = (h.model || "OROCHI").split("/").pop();
    const ctxK = h.max_ctx ? (h.max_ctx >= 1000 ? `${Math.round(h.max_ctx/1000)}K ctx` : `${h.max_ctx} ctx`) : "";
    document.getElementById("modelLabel").textContent = h.online
      ? `${shortModel} · ${Number(m.vram_gib || h.vram_gib || 0).toFixed(1)} GiB${ctxK ? " · " + ctxK : ""}`
      : "Engine offline";

    const files = d.files || [];
    document.getElementById("filesBtn").textContent = `Files (${files.length})`;

    const showBar = d.running || (d.events && d.events.length > 0);
    document.getElementById("telemetryBar").classList.toggle("show", showBar);
    const stageLabels = {
      idle: "Ready", dev: `DEV · Cycle ${d.cycle}`, qa_write: "QA · Writing tests",
      qa_exec: "QA · Running tests", approved: "Approved", stopped: "Stopped",
      max_cycles: "Max cycles", error: "Error"
    };
    const stEl = document.getElementById("tStage");
    stEl.textContent = stageLabels[d.phase] || d.phase;
    stEl.className = "t-item " + (d.phase === "approved" ? "good" : (d.phase.startsWith("qa") ? "warn" : "dev"));
    document.getElementById("tSpeed").innerHTML = `<b>${Number(m.tps || 0).toFixed(1)}</b> tok/s`;
    document.getElementById("tCache").innerHTML = `<b>${Number(m.prefix_hit_pct || 0).toFixed(0)}%</b> cached`;
    document.getElementById("tTtft").innerHTML = `TTFT <b>${(Number(m.prefill_ms || 0)/1000).toFixed(2)}s</b>`;
    document.getElementById("tTests").innerHTML = `Tests <b>${m.tests_passed || 0}/${m.tests_total || 0}</b>`;
    document.getElementById("tVram").innerHTML = `<b>${Number(m.vram_gib || 0).toFixed(2)}</b> GiB VRAM`;

    document.getElementById("sendBtn").disabled = !!d.running;
    document.getElementById("stopBtn").classList.toggle("show", !!d.running);

    const feed = document.getElementById("feed");
    const nearBottom = (feed.scrollHeight - feed.scrollTop - feed.clientHeight) < 90;
    const fileSigNow = files.map(f => `${f.path}:${f.bytes}`).join("|");
    latestFinalFiles = files;
    if (d.events.length !== lastEvCount || d.running || wasRunning || fileSigNow !== lastFileSig) {
      document.getElementById("feedInner").innerHTML = renderEvents(
        d.events, d.running, d.phase, d.live_role, d.live_stream || "", d.live_toks || 0, m, files
      );
      lastEvCount = d.events.length;
      wasRunning = !!d.running;
      const lp = document.getElementById("livePre");
      if (lp) lp.scrollTop = lp.scrollHeight;
      if (nearBottom) feed.scrollTop = feed.scrollHeight;
    }

    const fileSig = fileSigNow;
    if (fileSig !== lastFileSig) {
      lastFileSig = fileSig;
      const tabs = document.getElementById("fileTabs");
      tabs.innerHTML = files.length
        ? files.map(f => `<button class="ftab ${f.path===selectedFile?'active':''}" data-path="${esc(f.path)}" onclick="openFile('${esc(f.path)}', false)">${esc(f.path)}</button>`).join("")
        : `<span style="font-size:12px;color:var(--dim);padding:4px;">Workspace empty</span>`;
      if (files.length && (!selectedFile || !files.some(f => f.path === selectedFile))) {
        openFile(files[0].path, false);
      } else if (selectedFile) {
        openFile(selectedFile, false);
      }
    }
  } catch (e) {}
}

document.getElementById("promptInput").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!document.getElementById("sendBtn").disabled) sendPrompt();
  }
});

pollState();
setInterval(pollState, 350);
</script>
</body>
</html>
"""


def make_handler(session: StudioSession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/state":
                health = session.get_health_fast()
                with session.lock:
                    payload = {
                        "health": health,
                        "running": session.running,
                        "phase": session.phase,
                        "cycle": session.cycle,
                        "max_cycles": session.max_cycles,
                        "metrics": dict(session.last_metrics),
                        "events": list(session.events),
                        "live_stream": session.live_stream[-4000:],
                        "live_toks": session.live_toks,
                        "live_role": session.live_role,
                        "files": list_workspace_files(session.workspace),
                    }
                self._send_json(200, payload)
                return

            if parsed.path == "/api/file":
                qs = urllib.parse.parse_qs(parsed.query)
                rel = (qs.get("path") or [""])[0]
                target = (session.workspace / rel.lstrip("/")).resolve()
                ws_res = session.workspace.resolve()
                if target.is_file() and (target == ws_res or ws_res in target.parents):
                    self._send_json(200, {"path": rel, "content": target.read_text(encoding="utf-8", errors="replace")})
                else:
                    self._send_json(404, {"error": "File not found"})
                return

            if parsed.path == "/api/copy_all":
                parts = []
                for item in list_workspace_files(session.workspace):
                    rel = item["path"]
                    ext = Path(rel).suffix.lstrip(".") or "txt"
                    txt = (session.workspace / rel).read_text(encoding="utf-8", errors="replace").rstrip()
                    parts.append(f"### `{rel}`\n```{ext}\n{txt}\n```")
                self._send_json(200, {"count": len(parts), "content": "\n\n".join(parts)})
                return

            if parsed.path == "/api/download":
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    for item in list_workspace_files(session.workspace):
                        zf.write(session.workspace / item["path"], arcname=item["path"])
                data = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", 'attachment; filename="orochi-studio-workspace.zip"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(ln).decode("utf-8", errors="replace") if ln > 0 else "{}"
            try:
                data = json.loads(body) if body.strip() else {}
            except Exception:
                data = {}

            if self.path == "/api/prompt":
                prompt = str(data.get("prompt") or "").strip()
                max_cycles = int(data.get("max_cycles") or 5)
                if not prompt:
                    self._send_json(400, {"error": "Empty prompt"})
                    return
                with session.lock:
                    if session.running:
                        self._send_json(409, {"error": "Loop already running"})
                        return
                t = threading.Thread(target=session.run_prompt_thread, args=(prompt, max_cycles), daemon=True)
                t.start()
                self._send_json(200, {"ok": True})
                return

            if self.path == "/api/stop":
                with session.lock:
                    session.cancel = True
                self._send_json(200, {"ok": True})
                return

            if self.path == "/api/reset":
                ok = session.reset()
                self._send_json(200, {"ok": ok})
                return

            self.send_error(404)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="OROCHI DEV <-> QA Autonomous Studio")
    ap.add_argument("--orochi-url", default="http://127.0.0.1:8080")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    args = ap.parse_args()

    session = StudioSession(args.orochi_url)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    print(f"[OROCHI DEV<->QA STUDIO] Live on http://{args.host}:{args.port} -> {args.orochi_url}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
