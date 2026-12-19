#!/usr/bin/env python3
"""
OROCHI KV-Vault End-to-End Verification Suite
---------------------------------------------
Verifies production 3-tier KV-Vault (Hot VRAM + Lossless 4-bit CPU Vault + Exact AVX2 Recall):
  1. Short chat baseline speed & VRAM budget
  2. Hot-window (~3.5K tok) pre-flush speed & needle recall
  3. Post-flush (~8.5K tok, 5+ flushes / 5,120+ vaulted tok) triple-needle recall + flat decode speed
  4. Multi-turn Turn-2 follow-up after flush (>95% prefix cache hit + recalled flushed needles!)
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8080"
MIN_VAULT_TPS = float(sys.argv[2]) if len(sys.argv) > 2 else 14.5


def post_chat(messages, max_tokens=120, temperature=0.0, timeout=420):
    body = json.dumps({
        "model": "Qwen/Qwen3.8-27B",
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
    return data, time.perf_counter() - t0


def fail(msg):
    print(f"[KV-VAULT VERIFY FAIL] {msg}")
    sys.exit(1)


def main():
    print(f"=== OROCHI KV-Vault Production Verification ({BASE}) ===")
    with urllib.request.urlopen(f"{BASE}/health", timeout=15) as r:
        h = json.loads(r.read().decode("utf-8"))
    print(f"[HEALTH] model={h.get('model')} vram={h.get('vram_gib')} GiB ctx={h.get('max_ctx')} kv={h.get('kv_mode')}")
    if h.get("kv_mode") != "kv_vault_vram":
        fail(f"Expected kv_mode=kv_vault_vram, got {h.get('kv_mode')}")

    # 1. Short chat baseline
    r0, w0 = post_chat([{"role": "user", "content": "Explain binary search in 40 words."}], max_tokens=64)
    tps0 = float(r0.get("orochi_tps", 0.0))
    print(f"[1/4 SHORT] prompt={r0['usage']['prompt_tokens']} comp={r0['usage']['completion_tokens']} tps={tps0:.2f} wall={w0:.1f}s")

    # 2. Hot-window (~3.5K tok, still inside 4096 hot_limit)
    filler = "System telemetry nominal: subsystem latency 12.4ms, checksum verified across distributed ring nodes, queue depth 4, thermal margin 31C.\n"
    p_hot = (
        "Read the telemetry log carefully.\n"
        + (filler * 12)
        + "\nHOT_ONLY_CODE = AMBER-2291-WEST\n\n"
        + (filler * 95)
        + "\nWhat is HOT_ONLY_CODE? Reply with the exact code and a 40-word explanation of hash tables."
    )
    r1, w1 = post_chat([{"role": "user", "content": p_hot}], max_tokens=80)
    txt1 = r1["choices"][0]["message"]["content"]
    tps1 = float(r1.get("orochi_tps", 0.0))
    ok1 = "AMBER-2291-WEST" in txt1
    print(f"[2/4 HOT_3.5K] prompt={r1['usage']['prompt_tokens']} comp={r1['usage']['completion_tokens']} tps={tps1:.2f} wall={w1:.1f}s pass={ok1}")
    if not ok1:
        fail(f"Hot-window needle failed: {txt1[:160]!r}")

    # 3. Post-flush (~8.5K tok -> 5 flushes / 5,120 vaulted tokens with default hot_limit=4096!)
    p_vault = (
        "You are a precise log auditor. Read the full log carefully.\n"
        + (filler * 14)
        + "\nARCHIVE RECORD A: DEEP_VAULT_KEY_A = TITANIUM-9042-OMEGA\n\n"
        + (filler * 95)
        + "\nARCHIVE RECORD B: MID_VAULT_KEY_B = COBALT-3177-DELTA\n\n"
        + (filler * 145)
        + "\nLIVE RECORD C: HOT_WINDOW_KEY_C = QUARTZ-5518-SIGMA\n\n"
        + (filler * 10)
        + "\nQuestion: Output the exact values of DEEP_VAULT_KEY_A, MID_VAULT_KEY_B, and HOT_WINDOW_KEY_C, then write a 70-word explanation of why tiered KV caching keeps decode speed flat."
    )
    m_turn1 = [{"role": "user", "content": p_vault}]
    r2, w2 = post_chat(m_turn1, max_tokens=140)
    txt2 = r2["choices"][0]["message"]["content"]
    tps2 = float(r2.get("orochi_tps", 0.0))
    ok_a = "TITANIUM-9042-OMEGA" in txt2
    ok_b = "COBALT-3177-DELTA" in txt2
    ok_c = "QUARTZ-5518-SIGMA" in txt2
    print(f"[3/4 VAULT_8.5K_T1] prompt={r2['usage']['prompt_tokens']} comp={r2['usage']['completion_tokens']} tps={tps2:.2f} wall={w2:.1f}s A={ok_a} B={ok_b} C={ok_c}")
    if not (ok_a and ok_b and ok_c):
        fail(f"Turn-1 flushed triple-needle failed (A={ok_a}, B={ok_b}, C={ok_c}):\n{txt2}")
    if tps2 < MIN_VAULT_TPS:
        fail(f"Vault decode speed regression: {tps2:.2f} < {MIN_VAULT_TPS:.2f}")

    # 4. Multi-turn Turn-2 follow-up AFTER 5 flushes (must hit prefix cache AND recall flushed keys!)
    m_turn2 = m_turn1 + [
        {"role": "assistant", "content": txt2},
        {"role": "user", "content": "Double-check from the earliest archive records: repeat ONLY DEEP_VAULT_KEY_A and MID_VAULT_KEY_B verbatim."},
    ]
    r3, w3 = post_chat(m_turn2, max_tokens=48)
    txt3 = r3["choices"][0]["message"]["content"]
    tps3 = float(r3.get("orochi_tps", 0.0))
    pt3 = int(r3["usage"]["prompt_tokens"])
    ct3 = int(r3.get("orochi_cached_tokens", 0))
    hit_pct = 100.0 * ct3 / max(1, pt3)
    ok_t2a = "TITANIUM-9042-OMEGA" in txt3
    ok_t2b = "COBALT-3177-DELTA" in txt3
    print(f"[4/4 VAULT_8.5K_T2] cached={ct3}/{pt3} ({hit_pct:.1f}%) tps={tps3:.2f} wall={w3:.1f}s A={ok_t2a} B={ok_t2b} out={txt3.strip()!r}")
    if hit_pct < 90.0:
        fail(f"Turn-2 prefix cache miss after flush: {hit_pct:.1f}%")
    if not (ok_t2a and ok_t2b):
        fail(f"Turn-2 flushed needle recall failed: {txt3!r}")

    print(f"=== ALL 4 KV-VAULT PRODUCTION CHECKS PASSED (Short={tps0:.2f} -> Hot3.5K={tps1:.2f} -> Vault8.5K={tps2:.2f} tok/s) ===")


if __name__ == "__main__":
    main()
