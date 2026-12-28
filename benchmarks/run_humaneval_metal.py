#!/usr/bin/env python3
"""
run_humaneval_metal.py — Official 164/164 OpenAI HumanEval pass@1 benchmark against OROCHI-Metal.
Isolated subprocess execution with strict timeout per problem, exact official check(entry_point).
"""
import csv
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

API_URL   = os.environ.get("OROCHI_API", "http://127.0.0.1:8085/v1/chat/completions")
DATA_PATH = os.environ.get(
    "HUMANEVAL_DATA",
    "/Users/vinn/.gemini/antigravity/scratch/orochi_bench/HumanEval.jsonl.gz",
)
_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.environ.get(
    "OUT_JSON",
    os.path.join(_ROOT, "docs/benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.json"),
)
OUT_CSV  = os.environ.get(
    "OUT_CSV",
    os.path.join(_ROOT, "docs/benchmarks/muse_glimmer_30b_m5_metal_humaneval_164.csv"),
)


def strip_thinking(reply: str) -> str:
    for marker in (
        "<|eom|><|start|>assistant to=user<|message|>",
        "<|eot|><|start|>assistant to=user<|message|>",
        "<channel|>",
        "</think>",
    ):
        if marker in reply:
            return reply.split(marker, 1)[1]
    return reply


def extract_python(reply: str, prompt: str, entry_point: str) -> str:
    reply = strip_thinking(reply)
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.S | re.I)
    code = m.group(1) if m else reply
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.M):
        prompt_imports = "\n".join(
            ln for ln in prompt.splitlines()
            if ln.startswith("from ") or ln.startswith("import ")
        )
        return (prompt_imports + "\n\n" + code) if prompt_imports else code
    return prompt + code


def eval_solution(full_code: str, test_code: str, entry_point: str, timeout: float = 5.0):
    harness = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(harness)
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            text=True,
        )
        return (proc.returncode == 0), (proc.stderr.strip()[-200:] if proc.returncode != 0 else "")
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, str(e)[:200]
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def call_orochi(prompt: str, thinking: bool = False, verify: bool = False):
    sys_msg = (
        "Complete the given Python function accurately. "
        "Output ONLY valid Python code inside a single ```python``` block containing the complete function."
    )
    body = json.dumps({
        "model": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 1024 if not thinking else 2048,
        "temperature": 0.0,
        "enable_thinking": thinking,
        "verify": verify,
        "chunk_5k": False,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(API_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    rows = [json.loads(line) for line in gzip.open(DATA_PATH, "rt", encoding="utf-8")]
    limit    = int(os.environ.get("LIMIT", str(len(rows))))
    thinking = os.environ.get("THINKING", "0") == "1"
    verify   = os.environ.get("VERIFY", "0") == "1"
    rows = rows[:limit]

    results = []
    done_ids = set()
    if os.path.exists(OUT_JSON) and os.environ.get("FRESH", "0") != "1":
        try:
            prev = json.load(open(OUT_JSON))
            results = prev.get("results", [])
            done_ids = {r["task_id"] for r in results}
            print(f"[RESUME] Loaded {len(results)} existing results.", flush=True)
        except Exception:
            pass

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    t_start = time.perf_counter()
    for row in rows:
        tid = row["task_id"]
        if tid in done_ids:
            continue
        t0 = time.perf_counter()
        try:
            resp  = call_orochi(row["prompt"], thinking=thinking, verify=verify)
            reply = resp["choices"][0]["message"]["content"]
            tm    = resp.get("timings", {})
            tps   = float(tm.get("predicted_per_second", resp.get("orochi_tps", 0.0)))
            pf    = float(tm.get("prompt_per_second", 0.0))
            ctok  = int(resp.get("usage", {}).get("completion_tokens", 0))
            code  = extract_python(reply, row["prompt"], row["entry_point"])
            passed, err = eval_solution(code, row["test"], row["entry_point"])
        except Exception as e:
            passed, err, tps, pf, ctok = False, f"API_ERR: {e}", 0.0, 0.0, 0
        dt = time.perf_counter() - t0
        results.append({
            "task_id": tid,
            "passed": passed,
            "tps": round(tps, 2),
            "pf_tps": round(pf, 2),
            "tokens": ctok,
            "sec": round(dt, 2),
            "err": err,
        })
        n_done = len(results)
        n_pass = sum(1 for r in results if r["passed"])
        valid_tps = [r["tps"] for r in results if r["tps"] > 0]
        avg_tps = sum(valid_tps) / max(1, len(valid_tps))
        if n_done % 10 == 0 or n_done == len(rows) or n_done <= 5:
            print(
                f"[{n_done:3d}/{len(rows)}] {tid:14s} pass={int(passed)} | "
                f"pass@1={100.0*n_pass/n_done:5.1f}% ({n_pass}/{n_done}) | avg_tps={avg_tps:.2f} | last={dt:.1f}s",
                flush=True,
            )
        json.dump({
            "benchmark": "OpenAI HumanEval (pass@1)",
            "engine": "OROCHI v0.3.3 Native Apple Silicon Metal 4.0",
            "hardware": "Base 16 GB Apple M5 (11.17 GiB Unified GPU)",
            "model": "Muse-Glimmer-1.5-30B-INT4-Q4_K + DFlash-2 (strict Q3+/Q4, cascade=100%)",
            "thinking": thinking,
            "verify": verify,
            "total": n_done,
            "passed": n_pass,
            "pass_at_1_pct": round(100.0 * n_pass / n_done, 2),
            "avg_tps": round(avg_tps, 2),
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
            "results": results,
        }, open(OUT_JSON, "w"), indent=2)

    with open(OUT_CSV, "w", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=["task_id", "passed", "tps", "pf_tps", "tokens", "sec", "err"])
        w.writeheader()
        w.writerows(results)

    n_done = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    valid_tps = [r["tps"] for r in results if r["tps"] > 0]
    avg_tps = sum(valid_tps) / max(1, len(valid_tps))
    print("\n" + "=" * 72, flush=True)
    print(f"FINAL HUMANEVAL PASS@1: {n_pass}/{n_done} ({100.0*n_pass/n_done:.2f}%) | AVG SPEED: {avg_tps:.2f} tok/s", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
