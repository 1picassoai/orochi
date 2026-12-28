#!/usr/bin/env python3
"""
OROCHI v0.3.0 Automated Release Gate (Apple Silicon Metal Server).

Stdlib-only zero-spin verification suite covering:
  1. Health & Clean UI Gate (+ optional Cloudflare tunnel /health check)
  2. Fast Prefill TTFT Gate (B=64 proof on ~550-token coding prompt)
  3. Multi-Turn KV Reuse Gate (Think: OFF 3-turn + Think: ON 2-turn)
  4. OpenAI & Anthropic API Gate (/v1/models, /v1/chat/completions, /v1/messages)
  5. Loop-Breaker & Code Quality Gate (Rust parse_duration overflow prompt)
  6. Final Clean Reset Gate (POST /api/reset -> ctx_used == 0)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


USER_AGENT = "OROCHI-ReleaseGate/0.3.0"


@dataclasses.dataclass
class GateResult:
    name: str
    passed: bool
    detail: str
    elapsed_s: float


class HttpClient:
    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._ssl_ctx = ssl.create_default_context()

    def request_raw(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        url = f"{self.base_url}{path}" if path.startswith("/") else path
        req_headers = {"User-Agent": USER_AGENT}
        data: Optional[bytes] = None
        if payload is not None:
            # Preserve dict key order ("role" before "content") for C++ parse_messages().
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        if headers:
            req_headers.update(headers)

        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        eff_timeout = self.timeout if timeout is None else timeout
        try:
            with urllib.request.urlopen(req, timeout=eff_timeout, context=self._ssl_ctx) as resp:
                status = getattr(resp, "status", resp.getcode())
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                body = resp.read()
                return status, resp_headers, body
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp is not None else b""
            resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            return exc.code, resp_headers, body

    def get_json(self, path: str, timeout: Optional[float] = None) -> Tuple[int, Any]:
        status, _, raw = self.request_raw("GET", path, timeout=timeout)
        return status, json.loads(raw.decode("utf-8"))

    def post_json(
        self,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[int, Any]:
        status, _, raw = self.request_raw("POST", path, payload=payload, headers=headers, timeout=timeout)
        return status, json.loads(raw.decode("utf-8"))

    def reset(self) -> Dict[str, Any]:
        status, obj = self.post_json("/api/reset", payload={})
        if status != 200 or not obj.get("ok"):
            raise RuntimeError(f"POST /api/reset failed: HTTP {status}, body={obj}")
        return obj

    def chat_turn(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 200,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        enable_spec: bool = True,
        poll_interval: float = 0.15,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        # Ensure "role" always appears before "content" for C++ parse_messages().
        ordered_msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        payload: Dict[str, Any] = {
            "messages": ordered_msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": enable_thinking,
            "enable_spec": enable_spec,
        }
        status, start_obj = self.post_json("/api/chat_start", payload=payload, timeout=timeout)
        if status != 200 or "job" not in start_obj:
            raise RuntimeError(f"POST /api/chat_start failed: HTTP {status}, body={start_obj}")

        job_id = int(start_obj["job"])
        off = 0
        chunks: List[str] = []
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        last_obj: Dict[str, Any] = {}

        while True:
            if time.monotonic() > deadline:
                try:
                    self.post_json("/api/chat_stop", payload={}, timeout=5.0)
                except Exception:
                    pass
                raise TimeoutError(
                    f"/api/chat_poll timed out for job={job_id} "
                    f"(pf={last_obj.get('pf_done')}/{last_obj.get('pf_total')}, "
                    f"tokens={last_obj.get('tokens')})"
                )

            pstatus, obj = self.get_json(f"/api/chat_poll?job={job_id}&off={off}", timeout=30.0)
            if pstatus != 200:
                raise RuntimeError(f"GET /api/chat_poll failed: HTTP {pstatus}, body={obj}")
            last_obj = obj
            delta = obj.get("delta") or ""
            if delta:
                chunks.append(delta)
            if "next_off" in obj:
                off = int(obj["next_off"])
            if obj.get("done"):
                break
            time.sleep(poll_interval)

        last_obj["text"] = "".join(chunks)
        return last_obj


# ~550-token coding prompt (~450 user tokens + ~100 system template tokens) to verify B=64 prefill TTFT.
PREFILL_550TOK_PROMPT = """\
Review the following TypeScript rate-limiting token bucket and refactor `allowRequest`.
Keep your answer concise (list 3 key fixes and show the updated `allowRequest` method).

```ts
export interface BucketConfig {
  capacity: number;
  refillPerSecond: number;
  staleTtlMs: number;
  maxTrackedKeys: number;
}

export interface BucketState {
  tokens: number;
  lastRefillMs: number;
  lastSeenMs: number;
}

export interface RateLimitDecision {
  allowed: boolean;
  remaining: number;
  retryAfterMs: number;
}

export class TokenBucketLimiter {
  private readonly cfg: BucketConfig;
  private readonly buckets = new Map<string, BucketState>();

  constructor(cfg: Partial<BucketConfig> = {}) {
    this.cfg = {
      capacity: cfg.capacity ?? 60,
      refillPerSecond: cfg.refillPerSecond ?? 10,
      staleTtlMs: cfg.staleTtlMs ?? 300_000,
      maxTrackedKeys: cfg.maxTrackedKeys ?? 10_000,
    };
  }

  private refill(st: BucketState, nowMs: number): void {
    const elapsedSec = Math.max(0, (nowMs - st.lastRefillMs) / 1000);
    st.tokens = Math.min(this.cfg.capacity, st.tokens + elapsedSec * this.cfg.refillPerSecond);
    st.lastRefillMs = nowMs;
  }

  public allowRequest(key: string, cost = 1, nowMs = Date.now()): RateLimitDecision {
    if (this.buckets.size >= this.cfg.maxTrackedKeys && !this.buckets.has(key)) {
      const oldest = this.buckets.keys().next().value;
      if (oldest !== undefined) this.buckets.delete(oldest);
    }
    let st = this.buckets.get(key);
    if (!st) {
      st = { tokens: this.cfg.capacity, lastRefillMs: nowMs, lastSeenMs: nowMs };
      this.buckets.set(key, st);
    } else {
      this.refill(st, nowMs);
      st.lastSeenMs = nowMs;
    }
    if (st.tokens >= cost) {
      st.tokens -= cost;
      return { allowed: true, remaining: Math.floor(st.tokens), retryAfterMs: 0 };
    }
    const retryAfterMs = Math.ceil(((cost - st.tokens) / this.cfg.refillPerSecond) * 1000);
    return { allowed: false, remaining: Math.floor(st.tokens), retryAfterMs };
  }
}
```
Address LRU touch order, `refillPerSecond <= 0` safety, and `cost > capacity` handling."""


def gate_health_and_ui(client: HttpClient, tunnel_url: Optional[str]) -> GateResult:
    t0 = time.monotonic()
    failures: List[str] = []
    notes: List[str] = []

    try:
        status, health = client.get_json("/health", timeout=15.0)
        if status != 200:
            failures.append(f"/health HTTP {status}")
        else:
            if health.get("status") != "ok":
                failures.append(f"status={health.get('status')!r} != 'ok'")
            if health.get("has_dflash") is not True:
                failures.append(f"has_dflash={health.get('has_dflash')!r} != True")
            ctx_limit = int(health.get("ctx_limit") or 0)
            if ctx_limit < 8192:
                failures.append(f"ctx_limit={ctx_limit} < 8192")
            cascade_pct = health.get("cascade_pct")
            if cascade_pct != 100:
                failures.append(f"cascade_pct={cascade_pct!r} != 100")
            notes.append(
                f"gpu={health.get('gpu')} model={health.get('model')} "
                f"ctx={ctx_limit} dflash={health.get('has_dflash')} "
                f"cascade={cascade_pct}%"
            )
    except Exception as exc:
        failures.append(f"/health error: {exc}")

    try:
        status, _, raw_html = client.request_raw("GET", "/", timeout=15.0)
        html = raw_html.decode("utf-8", errors="replace")
        if status != 200:
            failures.append(f"GET / HTTP {status}")
        else:
            for required in ("TTFT", "fmtTtft"):
                if required not in html:
                    failures.append(f"GET / missing {required!r}")
            for forbidden in ("specBtn", "cascadeSel"):
                if forbidden in html:
                    failures.append(f"GET / contains leftover dev control {forbidden!r}")
            notes.append("UI clean (TTFT+fmtTtft present, 0 dev controls)")
    except Exception as exc:
        failures.append(f"GET / error: {exc}")

    if tunnel_url:
        try:
            tclient = HttpClient(tunnel_url, timeout=20.0)
            tstatus, thealth = tclient.get_json("/health", timeout=20.0)
            if tstatus != 200 or thealth.get("status") != "ok":
                failures.append(f"tunnel /health HTTP {tstatus} status={thealth.get('status')!r}")
            else:
                notes.append("tunnel /health ok")
        except Exception as exc:
            failures.append(f"tunnel /health error: {exc}")

    dt = time.monotonic() - t0
    if failures:
        return GateResult("1. Health & Clean UI", False, "; ".join(failures), dt)
    return GateResult("1. Health & Clean UI", True, " | ".join(notes), dt)


def gate_fast_prefill_ttft(client: HttpClient) -> GateResult:
    t0 = time.monotonic()
    try:
        client.reset()
        res = client.chat_turn(
            [{"role": "user", "content": PREFILL_550TOK_PROMPT}],
            max_tokens=128,
            temperature=0.0,
            enable_thinking=False,
            enable_spec=True,
        )
        pf_tps = float(res.get("pf_tps") or 0.0)
        ttft_ms = float(res.get("ttft_ms") or 0.0)
        tps = float(res.get("tps") or 0.0)
        tokens = int(res.get("tokens") or 0)
        pf_total = int(res.get("pf_total") or 0)
        ctx_used = int(res.get("ctx_used") or 0)

        failures: List[str] = []
        if tokens <= 0:
            failures.append("generated 0 tokens")
        if pf_tps < 80.0:
            failures.append(f"pf_tps={pf_tps:.1f} < 80.0")
        if ttft_ms <= 0.0 or ttft_ms >= 15000.0:
            failures.append(f"ttft_ms={ttft_ms:.1f} not in (0, 15000)")

        summary = (
            f"pf_tps={pf_tps:.1f} t/s, ttft={ttft_ms:.0f}ms, "
            f"dec={tps:.2f} t/s, pf_toks={pf_total}, gen={tokens}, ctx={ctx_used}"
        )
        dt = time.monotonic() - t0
        if failures:
            return GateResult("2. Fast Prefill TTFT (B=64)", False, f"{'; '.join(failures)} ({summary})", dt)
        return GateResult("2. Fast Prefill TTFT (B=64)", True, summary, dt)
    except Exception as exc:
        return GateResult("2. Fast Prefill TTFT (B=64)", False, f"error: {exc}", time.monotonic() - t0)


def gate_multiturn_kv_reuse(client: HttpClient) -> GateResult:
    t0 = time.monotonic()
    failures: List[str] = []
    metrics: List[str] = []

    # (A) 3-turn Think: OFF coding chat
    try:
        client.reset()
        msgs_off: List[Dict[str, str]] = []
        prompts_off = [
            "Write a compact Python `RingBuffer` class with `__init__(self, capacity: int)`, `push(self, item)`, and `pop(self)`. Keep it concise.",
            "Now add a `peek(self)` method and a `__len__(self)` method to that `RingBuffer` class.",
            "Add a short `test_ring_buffer()` function asserting push, pop, peek, and wrap-around behavior.",
        ]
        prior_ctx = 0
        for turn_idx, prompt in enumerate(prompts_off, start=1):
            msgs_off.append({"role": "user", "content": prompt})
            res = client.chat_turn(
                msgs_off,
                max_tokens=200,
                temperature=0.0,
                enable_thinking=False,
                enable_spec=True,
            )
            reply = res.get("text", "")
            kv_reused = int(res.get("kv_reused") or 0)
            ctx_used = int(res.get("ctx_used") or 0)
            ttft_ms = float(res.get("ttft_ms") or 0.0)
            tps = float(res.get("tps") or 0.0)
            tokens = int(res.get("tokens") or 0)

            if not reply.strip() or tokens <= 0:
                failures.append(f"Think:OFF T{turn_idx} empty reply")
            if turn_idx >= 2:
                ratio = (kv_reused / prior_ctx) if prior_ctx > 0 else 0.0
                metrics.append(
                    f"OFF-T{turn_idx}: reuse={kv_reused}/{prior_ctx} ({ratio * 100:.1f}%), "
                    f"ttft={ttft_ms:.0f}ms, tps={tps:.1f}"
                )
                if kv_reused <= 0 or ratio <= 0.85:
                    failures.append(
                        f"Think:OFF T{turn_idx} kv_reused={kv_reused}/{prior_ctx} ({ratio * 100:.1f}% <= 85%)"
                    )
                if ttft_ms <= 0.0 or ttft_ms >= 5000.0:
                    failures.append(f"Think:OFF T{turn_idx} ttft_ms={ttft_ms:.0f} >= 5000")
                if tps < 20.0:
                    failures.append(f"Think:OFF T{turn_idx} tps={tps:.2f} < 20.0")
            prior_ctx = ctx_used
            msgs_off.append({"role": "assistant", "content": reply})
    except Exception as exc:
        failures.append(f"Think:OFF error: {exc}")

    # (B) 2-turn Think: ON (Reasoning strength: 256) coding chat
    THINK_MARKER = "<|eom|><|start|>assistant to=user<|message|>"
    try:
        client.reset()
        msgs_on: List[Dict[str, str]] = [
            {
                "role": "user",
                "content": "Write a 5-line Python function `is_power_of_two(n: int) -> bool` using bitwise ops. Keep your final answer brief.",
            }
        ]
        res1 = client.chat_turn(
            msgs_on,
            max_tokens=500,
            temperature=0.0,
            enable_thinking=True,
            enable_spec=True,
        )
        raw_reply1 = res1.get("text", "")
        prior_ctx_on = int(res1.get("ctx_used") or 0)
        if THINK_MARKER not in raw_reply1:
            failures.append(
                f"Think:ON T1 missing marker {THINK_MARKER!r} "
                f"(gen={res1.get('tokens')}, len={len(raw_reply1)})"
            )
        else:
            after_marker = raw_reply1.split(THINK_MARKER, 1)[1].strip()
            if not after_marker:
                failures.append("Think:ON T1 empty user answer after think marker")

        # Pass exact raw Turn-1 reply back to verify multi-turn KV prefix reuse.
        msgs_on.append({"role": "assistant", "content": raw_reply1})
        msgs_on.append(
            {
                "role": "user",
                "content": "Now write a 3-line pytest test for `is_power_of_two` covering 0, 1, 2, and 3.",
            }
        )
        res2 = client.chat_turn(
            msgs_on,
            max_tokens=300,
            temperature=0.0,
            enable_thinking=True,
            enable_spec=True,
        )
        kv_reused2 = int(res2.get("kv_reused") or 0)
        ttft_ms2 = float(res2.get("ttft_ms") or 0.0)
        tps2 = float(res2.get("tps") or 0.0)
        ratio2 = (kv_reused2 / prior_ctx_on) if prior_ctx_on > 0 else 0.0
        metrics.append(
            f"ON-T2: reuse={kv_reused2}/{prior_ctx_on} ({ratio2 * 100:.1f}%), "
            f"ttft={ttft_ms2:.0f}ms, tps={tps2:.1f}"
        )
        if kv_reused2 <= 0 or ratio2 <= 0.85:
            failures.append(
                f"Think:ON T2 kv_reused={kv_reused2}/{prior_ctx_on} ({ratio2 * 100:.1f}% <= 85%)"
            )
        if ttft_ms2 <= 0.0 or ttft_ms2 >= 5000.0:
            failures.append(f"Think:ON T2 ttft_ms={ttft_ms2:.0f} >= 5000")
    except Exception as exc:
        failures.append(f"Think:ON error: {exc}")

    dt = time.monotonic() - t0
    if failures:
        return GateResult(
            "3. Multi-Turn KV Reuse",
            False,
            f"{'; '.join(failures)} | {' ; '.join(metrics)}",
            dt,
        )
    return GateResult("3. Multi-Turn KV Reuse", True, " | ".join(metrics), dt)


def gate_openai_and_anthropic_api(client: HttpClient) -> GateResult:
    t0 = time.monotonic()
    failures: List[str] = []
    notes: List[str] = []
    model_id = "orochi-metal"

    # (1) GET /v1/models
    try:
        status, obj = client.get_json("/v1/models", timeout=15.0)
        data = obj.get("data") if isinstance(obj, dict) else None
        if status != 200 or not isinstance(data, list) or not data or not data[0].get("id"):
            failures.append(f"GET /v1/models invalid: HTTP {status}, body={obj}")
        else:
            model_id = str(data[0]["id"])
            notes.append(f"models={model_id}")
    except Exception as exc:
        failures.append(f"GET /v1/models error: {exc}")

    # (2) POST /v1/chat/completions (stream=false)
    try:
        status, obj = client.post_json(
            "/v1/chat/completions",
            payload={
                "model": model_id,
                "messages": [{"role": "user", "content": "Reply with exactly: OROCHI_OK"}],
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": False,
            },
        )
        content = ""
        if isinstance(obj, dict):
            choices = obj.get("choices") or []
            if choices and isinstance(choices[0], dict):
                content = str((choices[0].get("message") or {}).get("content") or "")
        if status != 200 or not content.strip():
            failures.append(f"/v1/chat/completions(stream=false) failed: HTTP {status}, content={content!r}")
        else:
            notes.append(f"oai_sync={len(content.strip())}ch")
    except Exception as exc:
        failures.append(f"/v1/chat/completions(stream=false) error: {exc}")

    # (3) POST /v1/chat/completions (stream=true SSE)
    try:
        status, headers, raw = client.request_raw(
            "POST",
            "/v1/chat/completions",
            payload={
                "model": model_id,
                "messages": [{"role": "user", "content": "Count from 1 to 5 separated by spaces."}],
                "max_tokens": 48,
                "temperature": 0.0,
                "stream": True,
            },
        )
        if status != 200:
            failures.append(f"/v1/chat/completions(stream=true) HTTP {status}")
        else:
            text_sse = raw.decode("utf-8", errors="replace")
            saw_done = False
            pieces: List[str] = []
            chunk_count = 0
            for line in text_sse.splitlines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    continue
                if not data_str:
                    continue
                chunk = json.loads(data_str)
                chunk_count += 1
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        pieces.append(str(delta["content"]))
            streamed_text = "".join(pieces)
            if not saw_done:
                failures.append("/v1/chat/completions(stream=true) missing [DONE]")
            if not streamed_text.strip():
                failures.append("/v1/chat/completions(stream=true) empty delta content")
            if saw_done and streamed_text.strip():
                notes.append(f"oai_sse={chunk_count}chunks/{len(streamed_text.strip())}ch+[DONE]")
    except Exception as exc:
        failures.append(f"/v1/chat/completions(stream=true) error: {exc}")

    # (4) POST /v1/messages (Anthropic API, stream=false)
    try:
        status, obj = client.post_json(
            "/v1/messages",
            payload={
                "model": model_id,
                "max_tokens": 48,
                "temperature": 0.0,
                "stream": False,
                "messages": [{"role": "user", "content": "Reply with one short sentence confirming Rust has ownership."}],
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        atext = ""
        if isinstance(obj, dict):
            blocks = obj.get("content") or []
            if blocks and isinstance(blocks[0], dict):
                atext = str(blocks[0].get("text") or "")
        if status != 200 or not atext.strip():
            failures.append(f"/v1/messages failed: HTTP {status}, body={obj}")
        else:
            notes.append(f"anthropic={len(atext.strip())}ch")
    except Exception as exc:
        failures.append(f"/v1/messages error: {exc}")

    dt = time.monotonic() - t0
    if failures:
        return GateResult("4. OpenAI & Anthropic APIs", False, "; ".join(failures), dt)
    return GateResult("4. OpenAI & Anthropic APIs", True, " | ".join(notes), dt)


def gate_loop_breaker_and_quality(client: HttpClient) -> GateResult:
    t0 = time.monotonic()
    prompt = (
        "Write a Rust function `pub fn parse_duration(s: &str) -> Result<std::time::Duration, String>` "
        "supporting suffixes `ms`, `s`, `m`, and `h` with checked arithmetic so overflow returns `Err`. "
        "Include a `#[cfg(test)]` module with a unit test verifying overflow on a huge number (e.g. `99999999999999999999s`)."
    )
    try:
        client.reset()
        res = client.chat_turn(
            [{"role": "user", "content": prompt}],
            max_tokens=400,
            temperature=0.0,
            enable_thinking=False,
            enable_spec=True,
        )
        text = res.get("text", "")
        tokens = int(res.get("tokens") or 0)
        tps = float(res.get("tps") or 0.0)

        nine_runs = [len(m.group(0)) for m in re.finditer(r"9+", text)]
        max_nines = max(nine_runs) if nine_runs else 0
        digit_runs = [len(m.group(0)) for m in re.finditer(r"([0-9])\1+", text)]
        max_same_digit = max(digit_runs) if digit_runs else 0

        failures: List[str] = []
        if tokens < 20 or not text.strip():
            failures.append(f"incomplete generation (tokens={tokens})")
        if "parse_duration" not in text and "fn " not in text:
            failures.append("output missing expected Rust function markers")
        if max_nines > 40:
            failures.append(f"runaway '9' loop detected (max consecutive 9s = {max_nines} > 40)")
        elif max_same_digit > 40:
            failures.append(f"runaway repeated digit loop detected (max run = {max_same_digit} > 40)")

        summary = f"gen={tokens} tok @ {tps:.2f} t/s, max_9s={max_nines}, max_digit_run={max_same_digit}"
        dt = time.monotonic() - t0
        if failures:
            return GateResult("5. Loop-Breaker & Code Quality", False, f"{'; '.join(failures)} ({summary})", dt)
        return GateResult("5. Loop-Breaker & Code Quality", True, summary, dt)
    except Exception as exc:
        return GateResult("5. Loop-Breaker & Code Quality", False, f"error: {exc}", time.monotonic() - t0)


def gate_final_clean_reset(client: HttpClient) -> GateResult:
    t0 = time.monotonic()
    try:
        client.reset()
        status, health = client.get_json("/health", timeout=15.0)
        if status != 200:
            return GateResult("6. Final Clean Reset", False, f"/health HTTP {status}", time.monotonic() - t0)
        ctx_used = int(health.get("ctx_used") if health.get("ctx_used") is not None else -1)
        if ctx_used != 0:
            return GateResult("6. Final Clean Reset", False, f"ctx_used={ctx_used} != 0 after reset", time.monotonic() - t0)
        return GateResult("6. Final Clean Reset", True, "POST /api/reset ok, ctx_used=0", time.monotonic() - t0)
    except Exception as exc:
        return GateResult("6. Final Clean Reset", False, f"error: {exc}", time.monotonic() - t0)


def print_summary_table(results: List[GateResult], total_s: float) -> None:
    name_w = max(len(r.name) for r in results)
    sep = "=" * (name_w + 68)
    print(f"\n{sep}")
    print(f"  OROCHI v0.3.0 METAL RELEASE GATE SUMMARY ({total_s:.1f}s total)")
    print(sep)
    print(f"  {'GATE':<{name_w}}  {'STATUS':<6}  {'TIME':>6}  DETAILS")
    print(f"  {'-' * name_w}  {'-' * 6}  {'-' * 6}  {'-' * 44}")
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"  {r.name:<{name_w}}  {tag:<6}  {r.elapsed_s:>5.1f}s  {r.detail}")
    print(sep)
    n_pass = sum(1 for r in results if r.passed)
    overall = "ALL GATES PASSED" if n_pass == len(results) else f"{len(results) - n_pass} GATE(S) FAILED"
    print(f"  RESULT: {overall} ({n_pass}/{len(results)})")
    print(f"{sep}\n")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="OROCHI v0.3.0 Apple Silicon Metal Release Gate")
    ap.add_argument(
        "--base-url",
        default="http://127.0.0.1:8085",
        help="Live OROCHI-Metal server base URL (default: http://127.0.0.1:8085)",
    )
    ap.add_argument(
        "--tunnel-url",
        default=None,
        help="Optional HTTPS tunnel URL whose /health endpoint will also be verified",
    )
    ap.add_argument(
        "--skip-cli",
        action="store_true",
        help="Skip standalone CLI checks and run HTTP/API release gates only",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request / per-turn timeout in seconds (default: 120)",
    )
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    client = HttpClient(args.base_url, timeout=args.timeout)

    print(
        f"[OROCHI RELEASE GATE] target={client.base_url}"
        + (f" tunnel={args.tunnel_url.rstrip('/')}" if args.tunnel_url else "")
        + (" (skip-cli)" if args.skip_cli else ""),
        flush=True,
    )

    t_all = time.monotonic()
    gates = [
        lambda: gate_health_and_ui(client, args.tunnel_url),
        lambda: gate_fast_prefill_ttft(client),
        lambda: gate_multiturn_kv_reuse(client),
        lambda: gate_openai_and_anthropic_api(client),
        lambda: gate_loop_breaker_and_quality(client),
        lambda: gate_final_clean_reset(client),
    ]

    results: List[GateResult] = []
    for run_gate in gates:
        res = run_gate()
        results.append(res)
        status_str = "PASS" if res.passed else "FAIL"
        print(f"  [{status_str}] {res.name} ({res.elapsed_s:.1f}s) — {res.detail}", flush=True)

    print_summary_table(results, time.monotonic() - t_all)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
