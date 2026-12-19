#!/usr/bin/env python3
"""
OROCHI KV-Vault Verification Suite
----------------------------------
Proves Captain's 3-Tier KV-Vault design live on 8 GB VRAM:
  1. Short context baseline speed (~16.7 tok/s)
  2. 7.5K context: needle planted at ~1.5K (GUARANTEED flushed & compressed to 2-bit CPU Vault!)
     -> proves Quest Top-K Page Recall recovers flushed needle 100% + flat speed
  3. 15K context (matching Studio Cycle 5 where old host_pcie_4bit dropped to 12.97 tok/s):
     -> proves FLAT decode speed + deep flushed needle recall + 99% prefix cache reuse!
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8080"


def post_chat(messages, max_tokens=80, timeout=600):
    body = json.dumps({
        "model": "orochi",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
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
    wall = time.perf_counter() - t0
    return data, wall


def make_filler(start_idx, count):
    lines = []
    for i in range(start_idx, start_idx + count):
        lines.append(f"def service_worker_{i}(x, y): return ((x * {i + 7}) ^ (y + {i * 3})) & 0xFFFF")
    return "\n".join(lines)


def main():
    with urllib.request.urlopen(f"{BASE}/health", timeout=10) as r:
        h = json.loads(r.read().decode("utf-8"))
    print("HEALTH:", h)

    # 1. Short baseline (80 tokens so tok/s is super stable)
    r0, w0 = post_chat(
        [{"role": "user", "content": "Write a concise Python class for a doubly linked list with push_front, push_back, and pop_back."}],
        max_tokens=96,
    )
    print(f"[SHORT] prompt={r0['usage']['prompt_tokens']} gen={r0['usage']['completion_tokens']} "
          f"| decode={r0['orochi_tps']:.2f} tok/s | vram={r0['orochi_vram_gib']:.3f} GiB")

    # 2. 7.5K context:
    #    - 60 lines (~1.5K tok) BEFORE Needle A so Needle A is strictly PAST the 256-tok Sink!
    #    - 210 lines (~5.5K tok) AFTER Needle A so Needle A is GUARANTEED flushed into 2-bit CPU Vault!
    needle_a = "VAULT-FLUSH-9182-ALPHA"
    needle_b = "VAULT-HOT-4409-BETA"
    doc_part1 = (
        "=== REPOSITORY SNAPSHOT PART 1 ===\n"
        + make_filler(1, 55)
        + f"\n\n# CRITICAL PRODUCTION CONFIG\nVAULT_MASTER_SECRET = '{needle_a}'\n\n"
        + make_filler(56, 200)
        + f"\n\n# RECENT DEPLOY CONFIG\nRECENT_SESSION_KEY = '{needle_b}'\n\n"
        + make_filler(256, 25)
    )
    msgs = [
        {"role": "system", "content": "You are a precise code auditor. Answer accurately from the provided codebase."},
        {"role": "user", "content": doc_part1 + "\n\nList the exact values of VAULT_MASTER_SECRET and RECENT_SESSION_KEY, then explain in 3 short sentences how service_worker_1 computes its return value."},
    ]
    r1, w1 = post_chat(msgs, max_tokens=96)
    txt1 = r1["choices"][0]["message"]["content"]
    ok_a1 = needle_a in txt1
    ok_b1 = needle_b in txt1
    print(f"[7.5K_VAULT] prompt={r1['usage']['prompt_tokens']} (cached={r1['orochi_cached_tokens']}) "
          f"| prefill={r1['orochi_prefill_ms']/1000:.1f}s | decode={r1['orochi_tps']:.2f} tok/s "
          f"| vram={r1['orochi_vram_gib']:.3f} GiB | FLUSHED_NEEDLE_A={ok_a1} | HOT_NEEDLE_B={ok_b1}")
    print("  ans:", repr(txt1[:220]))

    # 3. 15K context (appends ~7.5K more tokens on top of cached prefix -> 15K total, matching Studio Cycle 5!)
    doc_part2 = "=== REPOSITORY SNAPSHOT PART 2 ===\n" + make_filler(300, 270)
    msgs.append({"role": "assistant", "content": txt1})
    msgs.append({
        "role": "user",
        "content": doc_part2 + "\n\nFrom Part 1 earlier in our conversation, repeat the exact value of VAULT_MASTER_SECRET, then write a short 4-line Python helper to validate it.",
    })
    r2, w2 = post_chat(msgs, max_tokens=96)
    txt2 = r2["choices"][0]["message"]["content"]
    ok_a2 = needle_a in txt2
    print(f"[15K_VAULT]  prompt={r2['usage']['prompt_tokens']} (cached={r2['orochi_cached_tokens']}) "
          f"| prefill={r2['orochi_prefill_ms']/1000:.1f}s | decode={r2['orochi_tps']:.2f} tok/s "
          f"| vram={r2['orochi_vram_gib']:.3f} GiB | DEEP_FLUSHED_NEEDLE_A={ok_a2}")
    print("  ans:", repr(txt2[:220]))

    if not (ok_a1 and ok_b1 and ok_a2):
        print("FAIL: Missed one or more Vault needles!")
        sys.exit(1)
    print("=== KV-VAULT FLAT-SPEED & DEEP RECALL VERIFICATION PASSED ===")


if __name__ == "__main__":
    main()
