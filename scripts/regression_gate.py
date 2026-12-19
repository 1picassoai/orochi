#!/usr/bin/env python3
"""
OROCHI Automated Regression Gate
--------------------------------
Run before and after every engine refactor or feature change to guarantee
that 1 change never silently breaks speed, VRAM, prefix caching, streaming,
or accuracy.
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8080"
MIN_DECODE_TPS = float(sys.argv[2]) if len(sys.argv) > 2 else 15.5
MAX_VRAM_GIB = float(sys.argv[3]) if len(sys.argv) > 3 else 7.65


def get_json(path, timeout=15):
    with urllib.request.urlopen(f"{BASE}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_chat(messages, max_tokens=64, temperature=0.0, timeout=180):
    body = json.dumps({
        "model": "orochi",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    return data, wall_s


def post_chat_stream(messages, max_tokens=32, timeout=120):
    body = json.dumps({
        "model": "orochi",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = 0
    text_parts = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            obj = json.loads(payload)
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if delta:
                chunks += 1
                text_parts.append(delta)
    return chunks, saw_done, "".join(text_parts)


def fail(msg):
    print(f"[REGRESSION GATE FAIL] {msg}")
    sys.exit(1)


def main():
    print(f"=== OROCHI Regression Gate ({BASE}) ===")

    # 1. Health & VRAM budget
    h = get_json("/health")
    if not h.get("ok"):
        fail(f"/health not ok: {h}")
    vram = float(h.get("vram_gib", 0.0))
    print(f"[1/5 HEALTH] model={h.get('model')} vram={vram:.3f} GiB max_ctx={h.get('max_ctx')} kv={h.get('kv_mode')}")
    if vram > MAX_VRAM_GIB:
        fail(f"VRAM regression: {vram:.3f} GiB > {MAX_VRAM_GIB:.3f} GiB")

    # 2. Short coding decode speed & quality
    sys_msg = {"role": "system", "content": "You are a concise Python engineer."}
    u1 = {"role": "user", "content": "Write a Python function `is_prime(n)` that returns True if n is prime, else False. Code only."}
    r1, w1 = post_chat([sys_msg, u1], max_tokens=64)
    txt1 = r1["choices"][0]["message"]["content"]
    u1_stats = r1.get("usage", {})
    tps1 = float(r1.get("orochi_tps", 0.0))
    if tps1 <= 0:
        comp = int(u1_stats.get("completion_tokens", 0))
        prefill_s = float(r1.get("orochi_prefill_ms", 0.0)) / 1000.0
        gen_s = max(0.05, w1 - prefill_s)
        tps1 = comp / gen_s
    print(f"[2/5 SHORT_CODE] decode={tps1:.2f} tok/s | wall={w1:.2f}s | ok={'def is_prime' in txt1}")
    if "def is_prime" not in txt1:
        fail(f"Short code quality failed: {txt1[:160]!r}")
    if tps1 < MIN_DECODE_TPS:
        fail(f"Decode speed regression: {tps1:.2f} tok/s < {MIN_DECODE_TPS:.2f} tok/s")

    # 3. Prefix Cache Hit on follow-up turn
    filler = ("def helper_fn_x(a, b):\n    return (a * 31 + b) ^ 0x5A5A\n" * 60)
    needle_code = "OROCHI-GATE-8841-VULKAN"
    m_base = [
        {"role": "system", "content": "You answer strictly from the provided code context."},
        {"role": "user", "content": f"SECRET_KEY = '{needle_code}'\n\n{filler}\nWhat is SECRET_KEY? Reply with only the key value."},
    ]
    r2, w2 = post_chat(m_base, max_tokens=24)
    txt2 = r2["choices"][0]["message"]["content"].strip()
    print(f"[3/5 NEEDLE_2K] wall={w2:.2f}s | pass={needle_code in txt2} | ans={txt2[:80]!r}")
    if needle_code not in txt2:
        fail(f"Needle recall failed: expected {needle_code}, got {txt2[:120]!r}")

    # 4. Prefix cache reuse check on immediate follow-up
    m_follow = m_base + [
        {"role": "assistant", "content": txt2},
        {"role": "user", "content": "Repeat SECRET_KEY once more, exact string only."},
    ]
    r3, w3 = post_chat(m_follow, max_tokens=24)
    txt3 = r3["choices"][0]["message"]["content"].strip()
    pt3 = int(r3.get("usage", {}).get("prompt_tokens", 1))
    ct3 = int(r3.get("orochi_cached_tokens", 0))
    hit_pct = 100.0 * ct3 / max(1, pt3)
    print(f"[4/5 PREFIX_CACHE] cached={ct3}/{pt3} ({hit_pct:.1f}%) | wall={w3:.2f}s | pass={needle_code in txt3}")
    if hit_pct < 75.0:
        fail(f"Prefix cache hit regression: {hit_pct:.1f}% < 75.0%")
    if needle_code not in txt3:
        fail(f"Follow-up needle recall failed: {txt3[:120]!r}")

    # 5. SSE Streaming check
    chunks, saw_done, stxt = post_chat_stream(
        [{"role": "user", "content": "Say OK in one word."}], max_tokens=12
    )
    print(f"[5/5 SSE_STREAM] chunks={chunks} done={saw_done} text={stxt.strip()[:40]!r}")
    if not saw_done or chunks == 0:
        fail(f"SSE streaming failed: chunks={chunks}, saw_done={saw_done}")

    print("=== ALL 5 REGRESSION GATES PASSED ===")


if __name__ == "__main__":
    main()
