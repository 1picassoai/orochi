// test_cpu_code_verifier.cpp — Unit tests for ICodeVerifier, CompilerPatchVerifier,
// NullCodeVerifier, compiler_sandbox.hpp, and bounded surgical patch_loop.hpp.

#include "server/cpu_code_verifier.hpp"

#include <cassert>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace orochi::cpu_moe;

// ============================================================================
// Test 1: Real C++17 duplicate method (`get_circuit_state`) -> auto-patched -> compiled & passed!
// ============================================================================
static void test_cpp17_duplicate_method_autopatch() {
    if (orochi::find_tool("clang++").empty() && orochi::find_tool("g++").empty()) {
        std::printf("[SKIP] test_cpp17_duplicate_method_autopatch (no clang++/g++ found)\n");
        return;
    }

    const std::string broken_reply =
        "Here is the `HedgePool` implementation in C++17:\n\n"
        "```cpp hedgepool.cpp\n"
        "#include <cassert>\n"
        "#include <mutex>\n"
        "#include <string>\n"
        "#include <thread>\n"
        "\n"
        "class HedgePool {\n"
        "public:\n"
        "    std::string get_circuit_state() const { return state_; }\n"
        "    std::string get_circuit_state() const { return state_; }\n"
        "    void trip() {\n"
        "        std::lock_guard<std::mutex> lk(mu_);\n"
        "        state_ = \"OPEN\";\n"
        "    }\n"
        "private:\n"
        "    mutable std::mutex mu_;\n"
        "    std::string state_ = \"CLOSED\";\n"
        "};\n"
        "\n"
        "int main() {\n"
        "    HedgePool pool;\n"
        "    assert(pool.get_circuit_state() == \"CLOSED\");\n"
        "    std::thread t([&]() { pool.trip(); });\n"
        "    t.join();\n"
        "    assert(pool.get_circuit_state() == \"OPEN\");\n"
        "    return 0;\n"
        "}\n"
        "```\n\n"
        "This uses `std::thread` and `std::mutex` cleanly.\n";

    CpuRuntimeConfig cfg;
    cfg.verify_max_patches = 3;
    std::unique_ptr<ICodeVerifier> verifier = create_code_verifier(cfg);
    assert(verifier != nullptr);
    assert(verifier->is_enabled());

    int gen_calls = 0;
    int observed_max_tok = 0;
    std::string observed_prompt;
    std::vector<std::string> statuses;

    CodeVerifyRequest req;
    req.reply_text  = broken_reply;
    req.user_prompt = "Implement HedgePool in C++17 with main() assertions.";
    req.max_patches = 3;

    auto mock_gen = [&](const std::string& prompt, float temp, int max_tokens) -> std::string {
        ++gen_calls;
        observed_max_tok = max_tokens;
        observed_prompt = prompt;
        assert(temp == 0.0f);
        assert(max_tokens > 0 && max_tokens <= 6144);
        // Surgically remove the duplicate line 9 via explicit PATCH range
        return "```cpp\n"
               "<<<PATCH start=8 end=9\n"
               "    std::string get_circuit_state() const { return state_; }\n"
               ">>>END_PATCH\n"
               "```\n";
    };

    auto on_status = [&](const std::string& msg) {
        statuses.push_back(msg);
    };

    CodeVerifyResult res = verifier->verify_and_patch(req, mock_gen, on_status);
    assert(res.stats.ran);
    assert(res.stats.compiled_ok);
    assert(res.stats.tests_ok);
    assert(res.stats.patches_applied == 1);
    assert(res.stats.compile_attempts == 2);
    assert(res.modified);
    assert(gen_calls == 1);
    assert(observed_max_tok <= 2560);
    assert(observed_prompt.find("get_circuit_state") != std::string::npos);
    assert(res.final_text.find("Here is the `HedgePool` implementation") != std::string::npos);
    assert(res.final_text.find("This uses `std::thread` and `std::mutex` cleanly.") != std::string::npos);
    assert(!statuses.empty());

    // Confirm duplicate method is truly gone
    size_t first_pos = res.final_text.find("std::string get_circuit_state()");
    assert(first_pos != std::string::npos);
    assert(res.final_text.find("std::string get_circuit_state()", first_pos + 1) == std::string::npos);

    std::printf("[PASS] test_cpp17_duplicate_method_autopatch (engine=%s, badge=%s)\n",
                res.stats.engine.c_str(), res.stats.badge.c_str());
}

// ============================================================================
// Test 2: Real Python syntax + assertion error -> auto-patched -> passes!
// ============================================================================
static void test_python_syntax_and_assert_autopatch() {
    if (orochi::find_tool("python3").empty()) {
        std::printf("[SKIP] test_python_syntax_and_assert_autopatch (no python3 found)\n");
        return;
    }

    const std::string broken_py =
        "```python fib.py\n"
        "def fib(n):\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    return fib(n - 1) + fib(n - 3)\n"
        "\n"
        "def test_fib():\n"
        "    assert fib(6) == 8\n"
        "```\n";

    CompilerPatchVerifier verifier;
    CodeVerifyRequest req;
    req.reply_text  = broken_py;
    req.user_prompt = "Write fib(n) in Python with test_fib.";
    req.max_patches = 3;

    int calls = 0;
    auto mock_gen = [&](const std::string& prompt, float /*temp*/, int max_tokens) -> std::string {
        ++calls;
        assert(max_tokens > 0 && max_tokens <= 6144);
        assert(prompt.find("AssertionError") != std::string::npos ||
               prompt.find("test_fib") != std::string::npos);
        return "```python\n"
               "<<<PATCH start=4 end=4\n"
               "    return fib(n - 1) + fib(n - 2)\n"
               ">>>END_PATCH\n"
               "```\n";
    };

    CodeVerifyResult res = verifier.verify_and_patch(req, mock_gen, nullptr);
    assert(res.stats.ran);
    assert(res.stats.compiled_ok);
    assert(res.stats.tests_ok);
    assert(res.stats.patches_applied == 1);
    assert(res.stats.tests_passed == 1);
    assert(res.stats.tests_failed == 0);
    assert(res.modified);
    assert(calls == 1);
    assert(res.final_text.find("fib(n - 1) + fib(n - 2)") != std::string::npos);

    std::printf("[PASS] test_python_syntax_and_assert_autopatch (badge=%s)\n",
                res.stats.badge.c_str());
}

// ============================================================================
// Test 3: NullCodeVerifier no-op contract & non-code fast-path
// ============================================================================
static void test_null_verifier_and_no_fence_fastpath() {
    CpuRuntimeConfig disabled_cfg;
    disabled_cfg.verify_disabled = true;
    std::unique_ptr<ICodeVerifier> null_v = create_code_verifier(disabled_cfg);
    assert(null_v != nullptr);
    assert(!null_v->is_enabled());
    assert(std::string(null_v->strategy_name()) == "null");

    bool called = false;
    CodeVerifyRequest req;
    req.reply_text = "```cpp\nint main() { broken_syntax }\n```\n";
    CodeVerifyResult res = null_v->verify_and_patch(
        req,
        [&](const std::string&, float, int) -> std::string { called = true; return ""; },
        nullptr);
    assert(!called);
    assert(!res.stats.ran);
    assert(!res.modified);
    assert(res.final_text == req.reply_text);

    // Non-code text on active CompilerPatchVerifier must skip immediately
    CompilerPatchVerifier active_v;
    assert(active_v.is_enabled());
    CodeVerifyRequest prose_req;
    prose_req.reply_text = "Plain explanation with no fenced code blocks at all.";
    CodeVerifyResult prose_res = active_v.verify_and_patch(
        prose_req,
        [&](const std::string&, float, int) -> std::string { called = true; return ""; },
        nullptr);
    assert(!called);
    assert(!prose_res.stats.ran);
    assert(!prose_res.modified);
    assert(prose_res.final_text == prose_req.reply_text);

    std::printf("[PASS] test_null_verifier_and_no_fence_fastpath\n");
}

// ============================================================================
// Test 4: Stubborn missing-semicolon / missing-brace circle breaker + rollback safety
// ============================================================================
static void test_syntax_circle_breaker_and_rollback_safety() {
    if (orochi::find_tool("clang++").empty() && orochi::find_tool("g++").empty()) {
        std::printf("[SKIP] test_syntax_circle_breaker_and_rollback_safety (no clang++/g++ found)\n");
        return;
    }

    // 4a: Missing semicolon / brace oscillation on the exact same line -> MUST stop within <= 2
    //     attempts (1 initial + max 1 retry), even when max_patches is set higher (e.g. 5)!
    const std::string missing_semi_cpp =
        "```cpp broken_semi.cpp\n"
        "#include <iostream>\n"
        "int main() {\n"
        "    int x = 42\n"
        "    return x - 42;\n"
        "}\n"
        "```\n";

    CompilerPatchVerifier verifier;
    CodeVerifyRequest req;
    req.reply_text  = missing_semi_cpp;
    req.max_patches = 5;

    int calls = 0;
    auto stubborn_gen = [&](const std::string& /*prompt*/, float /*temp*/, int max_tokens) -> std::string {
        ++calls;
        assert(max_tokens > 0 && max_tokens <= 6144);
        if (calls == 1) {
            // Attempt 1: still missing semicolon (same error hash / same syntax line)
            return "```cpp\n"
                   "<<<PATCH start=3 end=3\n"
                   "    int x = 43\n"
                   ">>>END_PATCH\n"
                   "```\n";
        }
        // Attempt 2: oscillates to a missing closing brace/paren syntax error on the same line
        return "```cpp\n"
               "<<<PATCH start=3 end=3\n"
               "    int x = (43\n"
               ">>>END_PATCH\n"
               "```\n";
    };

    CodeVerifyResult res = verifier.verify_and_patch(req, stubborn_gen, nullptr);
    assert(res.stats.ran);
    assert(!res.stats.compiled_ok);
    assert(!res.stats.tests_ok);
    // Strict guarantee: 1 initial attempt + max 1 retry = 2 attempts max (never spins to 5!)
    assert(calls <= 2);
    assert(res.stats.patches_applied <= 2);
    assert(res.stats.repeat_loops_caught >= 1);
    assert(res.stats.rollbacks >= 1);
    // Original text preserved cleanly on rollback (zero corruption!)
    assert(!res.modified);
    assert(res.final_text == missing_semi_cpp);

    // 4b: Regression rollback + hard cap N=3:
    //     Initial code compiles cleanly but fails runtime assert.
    //     Stubborn patches break compilation (missing brace / missing semicolon).
    //     Must NEVER exceed N=3, must roll back every broken patch, and restore best compiling code!
    const std::string compiling_fail_test_cpp =
        "```cpp test_best.cpp\n"
        "#include <cassert>\n"
        "int add(int a, int b) { return a - b; }\n"
        "int main() {\n"
        "    assert(add(2, 3) == 5);\n"
        "    return 0;\n"
        "}\n"
        "```\n";

    CodeVerifyRequest req2;
    req2.reply_text  = compiling_fail_test_cpp;
    req2.max_patches = 3;

    int calls2 = 0;
    auto regressing_gen = [&](const std::string& /*prompt*/, float /*temp*/, int /*max_tokens*/) -> std::string {
        ++calls2;
        return "```cpp\n"
               "<<<PATCH start=2 end=2\n"
               "int add(int a, int b) { return a + b\n"
               ">>>END_PATCH\n"
               "```\n";
    };

    CodeVerifyResult res2 = verifier.verify_and_patch(req2, regressing_gen, nullptr);
    assert(res2.stats.ran);
    assert(res2.stats.compiled_ok);  // Best compiling version preserved!
    assert(!res2.stats.tests_ok);
    assert(calls2 <= 3);
    assert(res2.stats.patches_applied <= 3);
    assert(res2.stats.rollbacks >= 1);
    assert(res2.stats.restored_best);
    assert(res2.final_text == compiling_fail_test_cpp);

    std::printf("[PASS] test_syntax_circle_breaker_and_rollback_safety (circle_calls=%d, reg_calls=%d)\n",
                calls, calls2);
}

// ============================================================================
// Test 5: JS/Jest self-contained test suite (`hedgepool.test.js`) -> auto-patch!
// ============================================================================
static void test_js_jest_autopatch() {
    if (orochi::find_tool("node").empty()) {
        std::printf("[SKIP] test_js_jest_autopatch (no node found)\n");
        return;
    }

    const std::string broken_jest =
        "```javascript hedgepool.test.js\n"
        "function nextDelay(attempt) {\n"
        "  return 100 * attempt;\n"
        "}\n"
        "describe('HedgePool', () => {\n"
        "  test('doubles backoff exponentially', () => {\n"
        "    const spy = jest.fn(nextDelay);\n"
        "    expect(spy(3)).toBe(800);\n"
        "    expect(spy).toHaveBeenCalledTimes(1);\n"
        "  });\n"
        "});\n"
        "```\n";

    CompilerPatchVerifier verifier;
    CodeVerifyRequest req;
    req.reply_text  = broken_jest;
    req.max_patches = 3;

    int calls = 0;
    auto fix_gen = [&](const std::string& /*prompt*/, float /*temp*/, int /*max_tokens*/) -> std::string {
        ++calls;
        return "```javascript\n"
               "<<<PATCH start=1 end=3\n"
               "function nextDelay(attempt) {\n"
               "  return 100 * Math.pow(2, attempt);\n"
               "}\n"
               ">>>END_PATCH\n"
               "```\n";
    };

    CodeVerifyResult res = verifier.verify_and_patch(req, fix_gen, nullptr);
    assert(res.stats.ran);
    assert(res.stats.compiled_ok);
    assert(res.stats.tests_ok);
    assert(res.stats.patches_applied == 1);
    assert(res.stats.tests_passed == 1);
    assert(res.stats.tests_failed == 0);
    assert(res.modified);
    assert(calls == 1);

    std::printf("[PASS] test_js_jest_autopatch (badge=%s)\n", res.stats.badge.c_str());
}

// ============================================================================
// Test 6: Think-prefix splitting & JSON summary serialization helpers
// ============================================================================
static void test_helpers_and_json_summary() {
    std::vector<std::pair<std::string, std::string>> msgs = {
        {"system", "You are helpful."},
        {"user", "First prompt"},
        {"assistant", "First reply"},
        {"user", "Second prompt"}
    };
    assert(extract_last_user_prompt(msgs) == "Second prompt");

    std::string tp, ans;
    split_think_prefix_cpu("<think>plan</think>```cpp\nint main(){}\n```", tp, ans);
    assert(tp == "<think>plan</think>");
    assert(ans == "```cpp\nint main(){}\n```");

    split_think_prefix_cpu("<|thought|>plan<channel|>answer", tp, ans);
    assert(tp == "<|thought|>plan<channel|>");
    assert(ans == "answer");

    orochi::PatchLoopStats st;
    st.ran = true;
    st.compiled_ok = true;
    st.tests_ok = true;
    st.compile_attempts = 2;
    st.patches_applied = 1;
    st.wall_ms = 321.4;
    st.engine = "clang++";
    st.badge = "Verified · clang++ 1/1 tests (patched in 1 step, 0.3s)";
    std::string js = build_verify_summary_json(st, true);
    assert(js.find("\"ran\":true") != std::string::npos);
    assert(js.find("\"compiled_ok\":true") != std::string::npos);
    assert(js.find("\"tests_ok\":true") != std::string::npos);
    assert(js.find("\"modified\":true") != std::string::npos);
    assert(js.find("\"patches_applied\":1") != std::string::npos);
    assert(js.find("\"engine\":\"clang++\"") != std::string::npos);

    std::printf("[PASS] test_helpers_and_json_summary\n");
}

// ============================================================================
// Test 7: Dynamic filename extraction (zero static whitelists) & test-block selection
// ============================================================================
static void test_multifile_filename_extraction_and_selection() {
    // 7a: Markdown heading + prose mentioning `module.exports` + bold label + custom extensions
    const std::string md =
        "### 1. `hedgepool.js`\n"
        "Here is the CommonJS module exporting via module.exports and HedgePool.tryAcquire():\n"
        "```javascript\n"
        "const longPadding = '" + std::string(400, 'x') + "';\n"
        "module.exports = { longPadding };\n"
        "```\n\n"
        "**hedgepool.test.js**\n"
        "```javascript\n"
        "const { longPadding } = require('./hedgepool');\n"
        "describe('pad', () => { test('ok', () => expect(longPadding.length).toBe(400)); });\n"
        "```\n\n"
        "### shader.wgsl\n"
        "```wgsl\n"
        "@compute fn main() {}\n"
        "```\n\n"
        "```bash\n"
        "npx jest\n"
        "```\n";

    auto blocks = orochi::extract_code_blocks(md);
    assert(blocks.size() == 4);
    assert(blocks[0].file_path == "hedgepool.js");
    assert(blocks[1].file_path == "hedgepool.test.js");
    assert(blocks[2].file_path == "shader.wgsl");
    assert(blocks[3].file_path.empty());

    // Even though hedgepool.js is much longer than hedgepool.test.js, select_verifiable_block MUST pick the test file!
    int selected = orochi::select_verifiable_block(blocks);
    assert(selected == 1);

    // 7b: Fence info comment (` ```js // hedgepool.js `) and block comment after 'use strict'
    const std::string md2 =
        "```js // hedgepool.js\n"
        "module.exports = { ok: true };\n"
        "```\n\n"
        "```js\n"
        "'use strict';\n"
        "/* hedgepool.test.js */\n"
        "const { ok } = require('./hedgepool');\n"
        "test('ok', () => expect(ok).toBe(true));\n"
        "```\n";
    auto blocks2 = orochi::extract_code_blocks(md2);
    assert(blocks2.size() == 2);
    assert(blocks2[0].file_path == "hedgepool.js");
    assert(blocks2[1].file_path == "hedgepool.test.js");
    assert(orochi::select_verifiable_block(blocks2) == 1);

    std::printf("[PASS] test_multifile_filename_extraction_and_selection\n");
}

// ============================================================================
// Test 8: Multi-file CommonJS hedgepool.js + hedgepool.test.js (Captain's full acceptance suite)
// ============================================================================
static std::string make_hedgepool_module_js(bool inject_reclaim_bug) {
    std::string reclaim_line = inject_reclaim_bug
        ? "        this.available = Math.min(this.capacity, this.available + lease.cost);\n"
        : "        // Do NOT restore budget on expired reclaim\n";
    return
        "'use strict';\n"
        "\n"
        "const HedgeError = Object.freeze({\n"
        "  InvalidConfig: 'InvalidConfig',\n"
        "  InvalidArgument: 'InvalidArgument',\n"
        "  Overflow: 'Overflow',\n"
        "  CircuitOpen: 'CircuitOpen',\n"
        "  ProbeInFlight: 'ProbeInFlight',\n"
        "  NotFound: 'NotFound',\n"
        "  LeaseMismatch: 'LeaseMismatch',\n"
        "});\n"
        "\n"
        "class HedgeException extends Error {\n"
        "  constructor(code, message) {\n"
        "    super(message || code);\n"
        "    this.name = 'HedgeException';\n"
        "    this.code = code;\n"
        "  }\n"
        "}\n"
        "\n"
        "function isFinitePos(v) { return typeof v === 'number' && Number.isFinite(v) && v > 0; }\n"
        "function isFiniteNonNeg(v) { return typeof v === 'number' && Number.isFinite(v) && v >= 0; }\n"
        "\n"
        "class HedgePool {\n"
        "  constructor(cfg) {\n"
        "    if (!cfg || typeof cfg !== 'object') throw new HedgeException(HedgeError.InvalidConfig, 'cfg required');\n"
        "    const { capacity, refillPerSec, windowMs, minReserve, failureThreshold, openCooldownMs, maxTargets } = cfg;\n"
        "    if (!isFinitePos(capacity) || !isFiniteNonNeg(refillPerSec) || !isFinitePos(windowMs) ||\n"
        "        !isFiniteNonNeg(minReserve) || minReserve > capacity ||\n"
        "        !Number.isInteger(failureThreshold) || failureThreshold <= 0 ||\n"
        "        !isFinitePos(openCooldownMs) || !Number.isInteger(maxTargets) || maxTargets <= 0) {\n"
        "      throw new HedgeException(HedgeError.InvalidConfig, 'invalid hedge pool config');\n"
        "    }\n"
        "    this.capacity = capacity;\n"
        "    this.refillPerSec = refillPerSec;\n"
        "    this.windowMs = windowMs;\n"
        "    this.minReserve = minReserve;\n"
        "    this.failureThreshold = failureThreshold;\n"
        "    this.openCooldownMs = openCooldownMs;\n"
        "    this.maxTargets = maxTargets;\n"
        "    this.nowMs = 0;\n"
        "    this.available = capacity;\n"
        "    this.leased = 0;\n"
        "    this.nextLeaseId = 1;\n"
        "    this.nextQueueOrder = 1;\n"
        "    this.leases = new Map();\n"
        "    this.targets = new Map();\n"
        "  }\n"
        "\n"
        "  _getOrCreateTarget(name) {\n"
        "    if (this.targets.has(name)) return this.targets.get(name);\n"
        "    while (this.targets.size >= this.maxTargets) {\n"
        "      const oldestKey = this.targets.keys().next().value;\n"
        "      this.targets.delete(oldestKey);\n"
        "    }\n"
        "    const st = {\n"
        "      state: 'Closed',\n"
        "      openedAtMs: 0,\n"
        "      failures: [],\n"
        "      lastUsedAtMs: this.nowMs,\n"
        "      probeInFlight: false,\n"
        "      probeLeaseId: 0,\n"
        "    };\n"
        "    this.targets.set(name, st);\n"
        "    return st;\n"
        "  }\n"
        "\n"
        "  advanceClock(nextMs) {\n"
        "    if (!isFiniteNonNeg(nextMs)) throw new HedgeException(HedgeError.InvalidArgument, 'nextMs < 0');\n"
        "    if (nextMs <= this.nowMs) return;\n"
        "    const dt = nextMs - this.nowMs;\n"
        "    this.nowMs = nextMs;\n"
        "    const add = (dt / 1000) * this.refillPerSec;\n"
        "    this.available = Math.min(this.capacity - this.leased, this.available + add);\n"
        "    const cutoff = this.nowMs - this.windowMs;\n"
        "    for (const [k, st] of Array.from(this.targets.entries())) {\n"
        "      st.failures = st.failures.filter(t => t > cutoff);\n"
        "      const hasActiveLease = Array.from(this.leases.values()).some(l => l.target === k);\n"
        "      if (!hasActiveLease && !st.probeInFlight && st.state === 'Closed' && (this.nowMs - st.lastUsedAtMs) >= this.windowMs) {\n"
        "        this.targets.delete(k);\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "\n"
        "  tryAcquire(target, cost, ttlMs) {\n"
        "    if (typeof target !== 'string' || target.length === 0 || !isFinitePos(cost) || !isFinitePos(ttlMs)) {\n"
        "      throw new HedgeException(HedgeError.InvalidArgument, 'bad tryAcquire args');\n"
        "    }\n"
        "    const expiresAtMs = this.nowMs + ttlMs;\n"
        "    if (!Number.isSafeInteger(expiresAtMs) && expiresAtMs > Number.MAX_SAFE_INTEGER) {\n"
        "      throw new HedgeException(HedgeError.Overflow, 'ttl overflow');\n"
        "    }\n"
        "    if (this.available - cost < this.minReserve) return null;\n"
        "    const st = this._getOrCreateTarget(target);\n"
        "    let isProbe = false;\n"
        "    if (st.state === 'Open') {\n"
        "      if (this.nowMs - st.openedAtMs < this.openCooldownMs) {\n"
        "        throw new HedgeException(HedgeError.CircuitOpen, 'circuit open');\n"
        "      }\n"
        "      st.state = 'HalfOpen';\n"
        "      isProbe = true;\n"
        "    } else if (st.state === 'HalfOpen') {\n"
        "      if (st.probeInFlight) {\n"
        "        throw new HedgeException(HedgeError.ProbeInFlight, 'probe in flight');\n"
        "      }\n"
        "      isProbe = true;\n"
        "    }\n"
        "    const leaseId = this.nextLeaseId++;\n"
        "    const queueOrder = this.nextQueueOrder++;\n"
        "    this.available -= cost;\n"
        "    this.leased += cost;\n"
        "    st.lastUsedAtMs = this.nowMs;\n"
        "    if (isProbe) {\n"
        "      st.probeInFlight = true;\n"
        "      st.probeLeaseId = leaseId;\n"
        "    }\n"
        "    const lease = { leaseId, target, cost, expiresAtMs, queueOrder, isProbe };\n"
        "    this.leases.set(leaseId, lease);\n"
        "    return lease;\n"
        "  }\n"
        "\n"
        "  commit(leaseId, expectedExpiresAtMs, succeeded) {\n"
        "    const lease = this.leases.get(leaseId);\n"
        "    if (!lease) throw new HedgeException(HedgeError.NotFound, 'lease not found');\n"
        "    if (lease.expiresAtMs !== expectedExpiresAtMs) {\n"
        "      throw new HedgeException(HedgeError.LeaseMismatch, 'lease expiry mismatch');\n"
        "    }\n"
        "    this.leases.delete(leaseId);\n"
        "    this.leased -= lease.cost;\n"
        "    const st = this.targets.get(lease.target);\n"
        "    if (succeeded) {\n"
        "      this.available = Math.min(this.capacity - this.leased, this.available + lease.cost);\n"
        "      if (st) {\n"
        "        if (lease.isProbe && st.probeLeaseId === leaseId) {\n"
        "          st.probeInFlight = false;\n"
        "          st.probeLeaseId = 0;\n"
        "          st.state = 'Closed';\n"
        "          st.failures = [];\n"
        "        }\n"
        "      }\n"
        "    } else if (st) {\n"
        "      if (lease.isProbe && st.probeLeaseId === leaseId) {\n"
        "        st.probeInFlight = false;\n"
        "        st.probeLeaseId = 0;\n"
        "        st.state = 'Open';\n"
        "        st.openedAtMs = this.nowMs;\n"
        "      } else {\n"
        "        st.failures.push(this.nowMs);\n"
        "        if (st.failures.length >= this.failureThreshold) {\n"
        "          st.state = 'Open';\n"
        "          st.openedAtMs = this.nowMs;\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "\n"
        "  reclaimExpired(atMs) {\n"
        "    if (!isFiniteNonNeg(atMs)) throw new HedgeException(HedgeError.InvalidArgument, 'atMs < 0');\n"
        "    let count = 0;\n"
        "    for (const [id, lease] of Array.from(this.leases.entries())) {\n"
        "      if (lease.expiresAtMs <= atMs) {\n"
        "        this.leases.delete(id);\n"
        "        this.leased -= lease.cost;\n"
        + reclaim_line +
        "        const st = this.targets.get(lease.target);\n"
        "        if (st && st.probeLeaseId === id) {\n"
        "          st.probeInFlight = false;\n"
        "          st.probeLeaseId = 0;\n"
        "        }\n"
        "        count++;\n"
        "      }\n"
        "    }\n"
        "    return count;\n"
        "  }\n"
        "}\n"
        "\n"
        "module.exports = { HedgePool, HedgeError, HedgeException };\n";
}

static std::string make_hedgepool_test_js() {
    return
        "const { HedgePool, HedgeError, HedgeException } = require('./hedgepool');\n"
        "\n"
        "const BASE_CFG = {\n"
        "  capacity: 100,\n"
        "  refillPerSec: 10,\n"
        "  windowMs: 1000,\n"
        "  minReserve: 20,\n"
        "  failureThreshold: 2,\n"
        "  openCooldownMs: 500,\n"
        "  maxTargets: 3,\n"
        "};\n"
        "\n"
        "describe('HedgePool full acceptance suite', () => {\n"
        "  let suiteInitCount = 0;\n"
        "  let pool;\n"
        "  beforeAll(() => { suiteInitCount += 1; });\n"
        "  beforeEach(() => { pool = new HedgePool(BASE_CFG); });\n"
        "  afterEach(() => { pool = null; });\n"
        "\n"
        "  test('beforeAll ran once and config validation throws HedgeException', () => {\n"
        "    expect(suiteInitCount).toBe(1);\n"
        "    expect(() => new HedgePool({ ...BASE_CFG, capacity: 0 })).toThrow(HedgeException);\n"
        "    expect(() => new HedgePool({ ...BASE_CFG, minReserve: 200 })).toThrow(/invalid/i);\n"
        "    expect(() => new HedgePool({ ...BASE_CFG, maxTargets: 0 })).toThrowError('invalid');\n"
        "    try {\n"
        "      new HedgePool(null);\n"
        "      fail('should have thrown');\n"
        "    } catch (err) {\n"
        "      expect(err).toBeInstanceOf(HedgeException);\n"
        "      expect(err).toBeInstanceOf(Error);\n"
        "      expect(err).toMatchObject({ code: HedgeError.InvalidConfig });\n"
        "      expect(err).toHaveProperty('code', HedgeError.InvalidConfig);\n"
        "    }\n"
        "  });\n"
        "\n"
        "  it('enforces minReserve gating and zero-mutation TTL overflow', () => {\n"
        "    expect(pool.tryAcquire('svc-a', 85, 100)).toBeNull();\n"
        "    expect(pool.available).toBe(100);\n"
        "    expect(pool.leased).toBe(0);\n"
        "    pool.advanceClock(1000);\n"
        "    expect(() => pool.tryAcquire('svc-a', 10, Number.MAX_SAFE_INTEGER)).toThrow(HedgeException);\n"
        "    expect(pool.available).toBe(100);\n"
        "    expect(pool.targets.size).toBe(0);\n"
        "    expect(pool.nextQueueOrder).toBe(1);\n"
        "  });\n"
        "\n"
        "  test('Closed -> Open -> HalfOpen -> Closed single-flight probe', () => {\n"
        "    const l1 = pool.tryAcquire('svc-b', 10, 100);\n"
        "    expect(l1).toBeDefined();\n"
        "    expect(l1.isProbe).toBeFalsy();\n"
        "    pool.commit(l1.leaseId, l1.expiresAtMs, false);\n"
        "    const l2 = pool.tryAcquire('svc-b', 10, 100);\n"
        "    expect(l2.queueOrder).toBeGreaterThan(l1.queueOrder);\n"
        "    pool.commit(l2.leaseId, l2.expiresAtMs, false);\n"
        "\n"
        "    expect(() => pool.tryAcquire('svc-b', 10, 100)).toThrow({ code: HedgeError.CircuitOpen });\n"
        "    pool.advanceClock(500);\n"
        "    const probe = pool.tryAcquire('svc-b', 10, 100);\n"
        "    expect(probe).toEqual(expect.objectContaining({ isProbe: true, target: 'svc-b' }));\n"
        "    expect(() => pool.tryAcquire('svc-b', 10, 100)).toThrow({ code: HedgeError.ProbeInFlight });\n"
        "    pool.commit(probe.leaseId, probe.expiresAtMs, true);\n"
        "    const post = pool.tryAcquire('svc-b', 10, 100);\n"
        "    expect(post.isProbe).toBe(false);\n"
        "    expect(post.leaseId).not.toBe(probe.leaseId);\n"
        "  });\n"
        "\n"
        "  test('commit validates NotFound and LeaseMismatch', () => {\n"
        "    expect(() => pool.commit(999, 100, true)).toThrow({ code: HedgeError.NotFound });\n"
        "    const l = pool.tryAcquire('svc-c', 10, 100);\n"
        "    expect(() => pool.commit(l.leaseId, l.expiresAtMs + 1, true)).toThrow({ code: HedgeError.LeaseMismatch });\n"
        "  });\n"
        "\n"
        "  test('reclaimExpired reclaims without restoring budget and clears probe state', () => {\n"
        "    const l = pool.tryAcquire('svc-d', 40, 100);\n"
        "    expect(pool.available).toBe(60);\n"
        "    const reclaimed = pool.reclaimExpired(100);\n"
        "    expect(reclaimed).toBe(1);\n"
        "    expect(pool.leased).toBe(0);\n"
        "    expect(pool.available).toBe(60);\n"
        "  });\n"
        "\n"
        "  test('FIFO maxTargets eviction and numeric matchers', () => {\n"
        "    for (const name of ['t1', 't2', 't3', 't4']) {\n"
        "      const l = pool.tryAcquire(name, 5, 100);\n"
        "      pool.commit(l.leaseId, l.expiresAtMs, true);\n"
        "    }\n"
        "    const keys = Array.from(pool.targets.keys());\n"
        "    expect(keys).toHaveLength(3);\n"
        "    expect(keys).toContain('t4');\n"
        "    expect(keys).not.toContain('t1');\n"
        "    expect(keys).toStrictEqual(['t2', 't3', 't4']);\n"
        "    expect(pool.available).toBeCloseTo(100, 2);\n"
        "    expect(pool.available).toBeGreaterThanOrEqual(99);\n"
        "    expect(pool.leased).toBeLessThanOrEqual(0);\n"
        "    expect('HedgePool').toMatch(/^Hedge/);\n"
        "  });\n"
        "\n"
        "  test('300-step seeded PRNG loop preserves all invariants', () => {\n"
        "    let seed = 0x12345678;\n"
        "    const nextRand = () => {\n"
        "      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;\n"
        "      return seed / 0x100000000;\n"
        "    };\n"
        "    const names = ['a', 'b', 'c', 'd'];\n"
        "    const active = [];\n"
        "    let lastOrder = 0;\n"
        "    for (let step = 0; step < 300; step++) {\n"
        "      const op = Math.floor(nextRand() * 4);\n"
        "      if (op === 0) {\n"
        "        pool.advanceClock(pool.nowMs + 1 + Math.floor(nextRand() * 150));\n"
        "      } else if (op === 1) {\n"
        "        const t = names[Math.floor(nextRand() * names.length)];\n"
        "        try {\n"
        "          const l = pool.tryAcquire(t, 1 + Math.floor(nextRand() * 15), 20 + Math.floor(nextRand() * 200));\n"
        "          if (l) {\n"
        "            expect(l.queueOrder).toBeGreaterThan(lastOrder);\n"
        "            lastOrder = l.queueOrder;\n"
        "            active.push(l);\n"
        "          }\n"
        "        } catch (e) {\n"
        "          expect(e).toBeInstanceOf(HedgeException);\n"
        "        }\n"
        "      } else if (op === 2 && active.length > 0) {\n"
        "        const idx = Math.floor(nextRand() * active.length);\n"
        "        const l = active.splice(idx, 1)[0];\n"
        "        try { pool.commit(l.leaseId, l.expiresAtMs, nextRand() > 0.3); } catch (e) {\n"
        "          expect(e.code).toBe(HedgeError.NotFound);\n"
        "        }\n"
        "      } else {\n"
        "        pool.reclaimExpired(pool.nowMs);\n"
        "      }\n"
        "      expect(pool.available).toBeGreaterThanOrEqual(0);\n"
        "      expect(pool.leased).toBeLessThanOrEqual(pool.capacity);\n"
        "      for (const st of pool.targets.values()) {\n"
        "        if (st.probeInFlight) expect(st.probeLeaseId).toBeGreaterThan(0);\n"
        "        else expect(st.probeLeaseId).toBe(0);\n"
        "      }\n"
        "    }\n"
        "  });\n"
        "});\n";
}

static void test_multifile_commonjs_hedgepool_jest_pass() {
    // Regression: EventEmitter `this.emit('...')` must NOT false-positive on Jest `it('...')`!
    assert(!orochi::is_jest_like_code("class Foo extends EventEmitter { f() { this.emit('stateChanged', 'HalfOpen'); } }"));
    assert(orochi::is_jest_like_code("it('works', () => { expect(1).toBe(1); });"));

    if (orochi::find_tool("node").empty()) {
        std::printf("[SKIP] test_multifile_commonjs_hedgepool_jest_pass (no node found)\n");
        return;
    }

    const std::string reply =
        "Here is the complete CommonJS implementation and Jest test suite:\n\n"
        "### `hedgepool.js`\n"
        "```js\n" + make_hedgepool_module_js(/*inject_reclaim_bug=*/false) + "```\n\n"
        "### `hedgepool.test.js`\n"
        "```js\n" + make_hedgepool_test_js() + "```\n";

    CompilerPatchVerifier verifier;
    CodeVerifyRequest req;
    req.reply_text = reply;
    req.user_prompt = "Implement hedgepool.js and hedgepool.test.js in CommonJS with Jest.";
    req.max_patches = 3;

    int gen_calls = 0;
    CodeVerifyResult res = verifier.verify_and_patch(
        req,
        [&](const std::string&, float, int) -> std::string { ++gen_calls; return ""; },
        nullptr);

    assert(res.stats.ran);
    assert(res.stats.compiled_ok);
    assert(res.stats.tests_ok);
    assert(res.stats.tests_passed == 7);
    assert(res.stats.tests_failed == 0);
    assert(res.stats.patches_applied == 0);
    assert(gen_calls == 0);
    assert(!res.modified);
    assert(res.final_text == reply);

    std::printf("[PASS] test_multifile_commonjs_hedgepool_jest_pass (badge=%s)\n",
                res.stats.badge.c_str());
}

// ============================================================================
// Test 9: Multi-file CommonJS hedgepool.js + hedgepool.test.js fail -> auto-patch!
// ============================================================================
static void test_multifile_commonjs_hedgepool_fail_then_autopatch() {
    if (orochi::find_tool("node").empty()) {
        std::printf("[SKIP] test_multifile_commonjs_hedgepool_fail_then_autopatch (no node found)\n");
        return;
    }

    // 9a: Bug in hedgepool.js (`reclaimExpired` wrongly restores budget) caught by hedgepool.test.js ->
    //     patch_loop routes editable window to hedgepool.js, patches it, re-runs all 7 tests -> PASS!
    const std::string broken_reply =
        "Here are both files:\n\n"
        "```js // hedgepool.js\n" + make_hedgepool_module_js(/*inject_reclaim_bug=*/true) + "```\n\n"
        "```js // hedgepool.test.js\n" + make_hedgepool_test_js() + "```\n";

    CompilerPatchVerifier verifier;
    CodeVerifyRequest req;
    req.reply_text = broken_reply;
    req.user_prompt = "Implement hedgepool.js and hedgepool.test.js";
    req.max_patches = 3;

    int calls = 0;
    std::string seen_prompt;
    auto fix_impl_gen = [&](const std::string& prompt, float temp, int max_tokens) -> std::string {
        ++calls;
        seen_prompt = prompt;
        assert(temp == 0.0f);
        assert(max_tokens > 0 && max_tokens <= 6144);
        // Verify Full-File Safe Patch Mode prompt includes user prompt, companion file, target file, & failing test context!
        assert(prompt.find("User requirements:") != std::string::npos);
        assert(prompt.find("Companion file `hedgepool.test.js`") != std::string::npos);
        assert(prompt.find("Current target file `hedgepool.js`") != std::string::npos);
        assert(prompt.find("reclaimExpired") != std::string::npos);
        assert(prompt.find("Failing test snippet in hedgepool.test.js") != std::string::npos);
        assert(prompt.find("this.available = Math.min(this.capacity, this.available + lease.cost);") != std::string::npos);
        // Output the complete corrected hedgepool.js in a single fenced block (Full-File Safe Patch Mode!)
        return "```js hedgepool.js\n" + make_hedgepool_module_js(/*inject_reclaim_bug=*/false) + "```\n";
    };

    CodeVerifyResult res = verifier.verify_and_patch(req, fix_impl_gen, nullptr);
    assert(res.stats.ran);
    assert(res.stats.compiled_ok);
    assert(res.stats.tests_ok);
    assert(res.stats.tests_passed == 7);
    assert(res.stats.tests_failed == 0);
    assert(res.stats.patches_applied == 1);
    assert(calls == 1);
    assert(res.modified);
    assert(res.final_text.find("this.available = Math.min(this.capacity, this.available + lease.cost);") == std::string::npos);
    assert(res.final_text.find("Do NOT restore budget on expired reclaim") != std::string::npos);
    assert(res.final_text.find("300-step seeded PRNG loop preserves all invariants") != std::string::npos);

    // 9b: Unnamed sibling module inferred from `require('./hedgepool')` + syntax error in module + `@jest/globals`!
    const std::string unnamed_syntax_broken =
        "```javascript\n"
        "function doubleVal(x) {\n"
        "  return x * 2\n"
        "  return ;\n"
        "}\n"
        "function broken( {\n"
        "}\n"
        "module.exports = { doubleVal };\n"
        "```\n\n"
        "```javascript\n"
        "const { describe, test, expect } = require('@jest/globals');\n"
        "const { doubleVal } = require('./hedgepool');\n"
        "describe('inferred', () => {\n"
        "  test('doubles', () => expect(doubleVal(21)).toBe(42));\n"
        "});\n"
        "```\n";

    CodeVerifyRequest req2;
    req2.reply_text = unnamed_syntax_broken;
    req2.max_patches = 3;

    int calls2 = 0;
    auto fix_syn_gen = [&](const std::string& prompt, float /*temp*/, int /*max_tokens*/) -> std::string {
        ++calls2;
        assert(prompt.find("hedgepool.js") != std::string::npos);
        assert(prompt.find("SyntaxError") != std::string::npos);
        return "```javascript\n"
               "<<<PATCH file=hedgepool.js start=5 end=6\n"
               "function broken() {\n"
               "}\n"
               ">>>END_PATCH\n"
               "```\n";
    };

    CodeVerifyResult res2 = verifier.verify_and_patch(req2, fix_syn_gen, nullptr);
    assert(res2.stats.ran);
    assert(res2.stats.compiled_ok);
    assert(res2.stats.tests_ok);
    assert(res2.stats.tests_passed == 1);
    assert(res2.stats.tests_failed == 0);
    assert(res2.stats.patches_applied == 1);
    assert(calls2 == 1);
    assert(res2.modified);

    std::printf("[PASS] test_multifile_commonjs_hedgepool_fail_then_autopatch (9a=%s | 9b=%s)\n",
                res.stats.badge.c_str(), res2.stats.badge.c_str());
}

// ============================================================================
// Test 10: Top-5 multi-error diagnostic summary + simultaneous BOTH-file full-file patch
// ============================================================================
static void test_top5_diagnostics_and_both_files_patch() {
    if (orochi::find_tool("node").empty()) {
        std::printf("[SKIP] test_top5_diagnostics_and_both_files_patch (no node found)\n");
        return;
    }

    // Module has 2 bugs + test has 1 wrong expected value -> 6 distinct tests fail!
    const std::string reply_6_failures =
        "### `math_ops.js`\n"
        "```js\n"
        "function add(a, b) { return a - b; }\n"
        "function mul(a, b) { return a + b; }\n"
        "function sub(a, b) { return a + b; }\n"
        "function div(a, b) { return a * b; }\n"
        "function mod(a, b) { return a + b; }\n"
        "function sq(a) { return a + a; }\n"
        "module.exports = { add, mul, sub, div, mod, sq };\n"
        "```\n\n"
        "### `math_ops.test.js`\n"
        "```js\n"
        "const { add, mul, sub, div, mod, sq } = require('./math_ops');\n"
        "describe('math_ops', () => {\n"
        "  test('t1 add', () => expect(add(4, 2)).toBe(6));\n"
        "  test('t2 mul', () => expect(mul(4, 3)).toBe(12));\n"
        "  test('t3 sub', () => expect(sub(9, 4)).toBe(5));\n"
        "  test('t4 div', () => expect(div(8, 2)).toBe(4));\n"
        "  test('t5 mod', () => expect(mod(10, 3)).toBe(1));\n"
        "  test('t6 sq',  () => expect(sq(5)).toBe(26)); // intentional test typo: should be 25\n"
        "});\n"
        "```\n";

    // First verify CompileReport collects up to 10 distinct failure summaries (all 6 here, <= 2400 chars)
    orochi::CompileReport raw_rep = orochi::verify_response_code(reply_6_failures);
    assert(raw_rep.ran && raw_rep.compiled_ok && !raw_rep.tests_ok);
    assert(raw_rep.tests_failed == 6);
    assert(raw_rep.error_summaries.size() == 6);
    assert(!raw_rep.diagnostics_summary.empty());
    assert(raw_rep.diagnostics_summary.size() <= 2400);
    assert(raw_rep.diagnostics_summary.find("t1 add") != std::string::npos);
    assert(raw_rep.diagnostics_summary.find("t6 sq") != std::string::npos);

    // Now run patch loop: model outputs BOTH fixed math_ops.js AND fixed math_ops.test.js in 1 turn!
    CompilerPatchVerifier verifier;
    CodeVerifyRequest req;
    req.reply_text = reply_6_failures;
    req.user_prompt = "Implement add, mul, sub, div, mod, sq in math_ops.js and Jest tests in math_ops.test.js.";
    req.max_patches = 3;

    int calls = 0;
    auto fix_both_gen = [&](const std::string& prompt, float /*temp*/, int max_tokens) -> std::string {
        ++calls;
        assert(max_tokens >= 256 && max_tokens <= 2560);
        // Must expose user requirements, companion file, target file, AND multiple failure patterns
        assert(prompt.find("User requirements:") != std::string::npos);
        assert(prompt.find("t1 add") != std::string::npos);
        assert(prompt.find("t5 mod") != std::string::npos);
        assert(prompt.find("Companion file `math_ops.test.js`") != std::string::npos);
        assert(prompt.find("Current target file `math_ops.js`") != std::string::npos);
        return "```js math_ops.js\n"
               "function add(a, b) { return a + b; }\n"
               "function mul(a, b) { return a * b; }\n"
               "function sub(a, b) { return a - b; }\n"
               "function div(a, b) { return a / b; }\n"
               "function mod(a, b) { return a % b; }\n"
               "function sq(a) { return a * a; }\n"
               "module.exports = { add, mul, sub, div, mod, sq };\n"
               "```\n\n"
               "```js math_ops.test.js\n"
               "const { add, mul, sub, div, mod, sq } = require('./math_ops');\n"
               "describe('math_ops', () => {\n"
               "  test('t1 add', () => expect(add(4, 2)).toBe(6));\n"
               "  test('t2 mul', () => expect(mul(4, 3)).toBe(12));\n"
               "  test('t3 sub', () => expect(sub(9, 4)).toBe(5));\n"
               "  test('t4 div', () => expect(div(8, 2)).toBe(4));\n"
               "  test('t5 mod', () => expect(mod(10, 3)).toBe(1));\n"
               "  test('t6 sq',  () => expect(sq(5)).toBe(25));\n"
               "});\n"
               "```\n";
    };

    CodeVerifyResult res = verifier.verify_and_patch(req, fix_both_gen, nullptr);
    assert(res.stats.ran);
    assert(res.stats.compiled_ok);
    assert(res.stats.tests_ok);
    assert(res.stats.tests_passed == 6);
    assert(res.stats.tests_failed == 0);
    assert(res.stats.patches_applied == 1);
    assert(res.stats.rollbacks == 0);
    assert(calls == 1);
    assert(res.modified);
    assert(res.final_text.find("return a * a;") != std::string::npos);
    assert(res.final_text.find("expect(sq(5)).toBe(25)") != std::string::npos);

    std::printf("[PASS] test_top5_diagnostics_and_both_files_patch (badge=%s)\n",
                res.stats.badge.c_str());
}

// ============================================================================
// Test 11: Truncation guard (>=40 lines -> reject <10 lines) & huge-file (>320 lines) window fallback
// ============================================================================
static void test_truncation_guard_and_huge_file_window_fallback() {
    if (orochi::find_tool("node").empty()) {
        std::printf("[SKIP] test_truncation_guard_and_huge_file_window_fallback (no node found)\n");
        return;
    }

    // 11a: 50-line file -> attempt 1 returns truncated 3-line snippet -> rejected & rolled back ->
    //      attempt 2 returns full corrected file -> PASS!
    std::string padded_50 = "```js padded.test.js\n";
    for (int i = 1; i <= 45; ++i) {
        padded_50 += "// comment line " + std::to_string(i) + "\n";
    }
    padded_50 +=
        "function compute(x) { return x + 1; }\n"
        "describe('padded', () => {\n"
        "  test('doubles', () => expect(compute(10)).toBe(20));\n"
        "});\n"
        "```\n";

    std::string fixed_50;
    for (int i = 1; i <= 45; ++i) {
        fixed_50 += "// comment line " + std::to_string(i) + "\n";
    }
    fixed_50 +=
        "function compute(x) { return x * 2; }\n"
        "describe('padded', () => {\n"
        "  test('doubles', () => expect(compute(10)).toBe(20));\n"
        "});\n";

    CompilerPatchVerifier verifier;
    CodeVerifyRequest req;
    req.reply_text = padded_50;
    req.user_prompt = "Make compute(x) double x.";
    req.max_patches = 3;

    int calls = 0;
    auto trunc_then_full_gen = [&](const std::string& prompt, float temp, int /*max_tokens*/) -> std::string {
        ++calls;
        if (calls == 1) {
            assert(temp == 0.0f);
            assert(prompt.find("Current target file") != std::string::npos);
            // Trivially truncated 3-line response (MUST be rejected by truncation guard!)
            return "```js\nfunction compute(x) { return x * 2; }\n```\n";
        }
        // Retry with full file
        assert(temp > 0.0f);
        return "```js\n" + fixed_50 + "```\n";
    };

    CodeVerifyResult res = verifier.verify_and_patch(req, trunc_then_full_gen, nullptr);
    assert(res.stats.ran && res.stats.compiled_ok && res.stats.tests_ok);
    assert(res.stats.tests_passed == 1 && res.stats.tests_failed == 0);
    assert(res.stats.patches_applied == 2);
    assert(res.stats.rollbacks == 1);
    assert(calls == 2);
    assert(res.modified);

    // 11b: Huge file (>320 lines -> 340 lines) MUST fall back to Surgical Window Mode (`Editable window`, <=512 tok)!
    std::string huge_340 = "```js huge.test.js\n";
    for (int i = 1; i <= 335; ++i) {
        huge_340 += "// filler line " + std::to_string(i) + "\n";
    }
    huge_340 +=
        "function triple(x) { return x * 2; }\n"
        "describe('huge', () => {\n"
        "  test('triples', () => expect(triple(7)).toBe(21));\n"
        "});\n"
        "```\n";

    CodeVerifyRequest req2;
    req2.reply_text = huge_340;
    req2.max_patches = 3;

    int calls2 = 0;
    auto window_gen = [&](const std::string& prompt, float /*temp*/, int max_tokens) -> std::string {
        ++calls2;
        assert(prompt.find("Editable window") != std::string::npos);
        assert(prompt.find("all other lines are LOCKED") != std::string::npos);
        assert(max_tokens > 0 && max_tokens <= 512);
        return "```js\n"
               "<<<PATCH start=336 end=336\n"
               "function triple(x) { return x * 3; }\n"
               ">>>END_PATCH\n"
               "```\n";
    };

    CodeVerifyResult res2 = verifier.verify_and_patch(req2, window_gen, nullptr);
    assert(res2.stats.ran && res2.stats.compiled_ok && res2.stats.tests_ok);
    assert(res2.stats.tests_passed == 1 && res2.stats.tests_failed == 0);
    assert(res2.stats.patches_applied == 1);
    assert(calls2 == 1);
    assert(res2.modified);

    std::printf("[PASS] test_truncation_guard_and_huge_file_window_fallback (11a=%s | 11b=%s)\n",
                res.stats.badge.c_str(), res2.stats.badge.c_str());
}

// ============================================================================
// Test 12: Strict forward progress (1/4 -> 3/4 -> 4/4) is KEPT even if first_error hash matches!
// ============================================================================
static void test_strict_progress_keeps_partial_win() {
    if (orochi::find_tool("node").empty()) {
        std::printf("[SKIP] test_strict_progress_keeps_partial_win (no node found)\n");
        return;
    }

    const std::string reply =
        "```js calc.js\n"
        "function a() { return 0; }\n"
        "function b() { return 0; }\n"
        "function c() { return 0; }\n"
        "function d() { return 4; }\n"
        "module.exports = { a, b, c, d };\n"
        "```\n\n"
        "```js calc.test.js\n"
        "const { a, b, c, d } = require('./calc');\n"
        "describe('calc', () => {\n"
        "  test('a', () => expect(a()).toBe(1));\n"
        "  test('b', () => expect(b()).toBe(2));\n"
        "  test('c', () => expect(c()).toBe(3));\n"
        "  test('d', () => expect(d()).toBe(4));\n"
        "});\n"
        "```\n";

    CompilerPatchVerifier verifier;
    CodeVerifyRequest req;
    req.reply_text = reply;
    req.max_patches = 3;

    int calls = 0;
    auto incremental_gen = [&](const std::string& /*prompt*/, float /*temp*/, int /*max_tokens*/) -> std::string {
        ++calls;
        if (calls == 1) {
            // Fixes b() and c() (1/4 -> 3/4!), while a() still fails with the EXACT same first_error hash!
            return "```js calc.js\n"
                   "function a() { return 0; }\n"
                   "function b() { return 2; }\n"
                   "function c() { return 3; }\n"
                   "function d() { return 4; }\n"
                   "module.exports = { a, b, c, d };\n"
                   "```\n";
        }
        // Step 2 fixes remaining a() -> 4/4!
        return "```js calc.js\n"
               "function a() { return 1; }\n"
               "function b() { return 2; }\n"
               "function c() { return 3; }\n"
               "function d() { return 4; }\n"
               "module.exports = { a, b, c, d };\n"
               "```\n";
    };

    CodeVerifyResult res = verifier.verify_and_patch(req, incremental_gen, nullptr);
    assert(res.stats.ran && res.stats.compiled_ok && res.stats.tests_ok);
    assert(res.stats.tests_passed == 4 && res.stats.tests_failed == 0);
    assert(res.stats.patches_applied == 2);
    assert(res.stats.rollbacks == 0); // Step 1 partial progress MUST NOT be rolled back!
    assert(calls == 2);
    assert(res.modified);

    std::printf("[PASS] test_strict_progress_keeps_partial_win (badge=%s)\n",
                res.stats.badge.c_str());
}

// ============================================================================
// Test 13: Stateful KV-cached follow-up turns + explicit attempt memory (zero amnesia!)
// ============================================================================
static void test_stateful_kv_followup_and_attempt_history() {
    if (orochi::find_tool("node").empty()) {
        std::printf("[SKIP] test_stateful_kv_followup_and_attempt_history (no node found)\n");
        return;
    }

    const std::string broken =
        "### `calc.js`\n"
        "```js\n"
        "function a() { return 0; }\n"
        "function b() { return 0; }\n"
        "module.exports = { a, b };\n"
        "```\n\n"
        "### `calc.test.js`\n"
        "```js\n"
        "const { a, b } = require('./calc');\n"
        "describe('calc', () => {\n"
        "  test('a', () => expect(a()).toBe(1));\n"
        "  test('b', () => expect(b()).toBe(2));\n"
        "});\n"
        "```\n";

    CompilerPatchVerifier verifier;
    CodeVerifyRequest req;
    req.reply_text = broken;
    req.user_prompt = "Implement a() => 1 and b() => 2.";
    req.max_patches = 3;
    req.stateful_kv_history = true;

    int calls = 0;
    auto stateful_gen = [&](const std::string& prompt, float /*temp*/, int /*max_tokens*/) -> std::string {
        ++calls;
        if (calls == 1) {
            // Attempt 1 receives full initial prompt + code; makes a bad regression (syntax error -> rolled back)
            assert(prompt.find("Current target file `calc.js`") != std::string::npos);
            return "```js calc.js\nfunction a( { broken\n```\n";
        }
        if (calls == 2) {
            // Attempt 2 MUST be a compact delta follow-up (no redundant full-file re-dump)
            // AND MUST explicitly report that Attempt 1 was ROLLED BACK so the LLM never repeats it!
            assert(prompt.find("ROLLED BACK") != std::string::npos);
            assert(prompt.find("Attempt history so far") != std::string::npos);
            assert(prompt.find("Current target file `calc.js`") == std::string::npos);
            // Fix a() -> partial progress 1/2 (KEPT!)
            return "```js calc.js\n"
                   "function a() { return 1; }\n"
                   "function b() { return 0; }\n"
                   "module.exports = { a, b };\n"
                   "```\n";
        }
        // Attempt 3 MUST report Attempt 2 was KEPT (0/2 -> 1/2) AND retain Attempt 1 in history!
        assert(prompt.find("KEPT") != std::string::npos);
        assert(prompt.find("ROLLED BACK") != std::string::npos);
        return "```js calc.js\n"
               "function a() { return 1; }\n"
               "function b() { return 2; }\n"
               "module.exports = { a, b };\n"
               "```\n";
    };

    CodeVerifyResult res = verifier.verify_and_patch(req, stateful_gen, nullptr);
    assert(res.stats.ran && res.stats.compiled_ok && res.stats.tests_ok);
    assert(res.stats.tests_passed == 2 && res.stats.tests_failed == 0);
    assert(res.stats.patches_applied == 3);
    assert(res.stats.rollbacks == 1);
    assert(calls == 3);
    assert(res.modified);

    std::printf("[PASS] test_stateful_kv_followup_and_attempt_history (badge=%s)\n",
                res.stats.badge.c_str());
}

// ============================================================================
// Test 14: Captain's Dial-Back Verifier (max_patches=0: instant check, 0 LLM calls, structured issues[])
// ============================================================================
static void test_dialback_verify_zero_patches_returns_issues() {
    if (orochi::find_tool("node").empty()) {
        std::printf("[SKIP] test_dialback_verify_zero_patches_returns_issues (no node found)\n");
        return;
    }

    const std::string broken =
        "### `calc.js`\n"
        "```js\n"
        "function a() { return 0; }\n"
        "function b() { return 0; }\n"
        "module.exports = { a, b };\n"
        "```\n\n"
        "### `calc.test.js`\n"
        "```js\n"
        "const { a, b } = require('./calc');\n"
        "describe('calc', () => {\n"
        "  test('a returns 1', () => expect(a()).toBe(1));\n"
        "  test('b returns 2', () => expect(b()).toBe(2));\n"
        "});\n"
        "```\n";

    CpuRuntimeConfig rt{};
    assert(rt.verify_max_patches == 0); // Default MUST be instant Dial-Back mode!
    auto verifier = create_code_verifier(rt);

    CodeVerifyRequest req;
    req.reply_text = broken;
    req.user_prompt = "Implement a() => 1 and b() => 2.";
    req.max_patches = rt.verify_max_patches; // 0

    int llm_calls = 0;
    auto never_called = [&](const std::string&, float, int) -> std::string {
        ++llm_calls;
        return "";
    };

    CodeVerifyResult res = verifier->verify_and_patch(req, never_called, nullptr);
    assert(res.stats.ran);
    assert(res.stats.compiled_ok);
    assert(!res.stats.tests_ok);
    assert(res.stats.tests_passed == 0 && res.stats.tests_failed == 2);
    assert(res.stats.patches_applied == 0);
    assert(llm_calls == 0); // Zero hijacking of the LLM!
    assert(!res.modified);
    assert(res.stats.issues.size() == 2);

    std::string j = build_verify_summary_json(res.stats, res.modified);
    assert(j.find("\"mode\":\"dialback\"") != std::string::npos);
    assert(j.find("\"issues\":[") != std::string::npos);
    assert(j.find("a returns 1") != std::string::npos);
    assert(j.find("b returns 2") != std::string::npos);
    assert(j.find("[code: test('a returns 1'") != std::string::npos);

    std::printf("[PASS] test_dialback_verify_zero_patches_returns_issues (badge=%s)\n",
                res.stats.badge.c_str());
}

int main() {
    test_cpp17_duplicate_method_autopatch();
    test_python_syntax_and_assert_autopatch();
    test_null_verifier_and_no_fence_fastpath();
    test_syntax_circle_breaker_and_rollback_safety();
    test_js_jest_autopatch();
    test_helpers_and_json_summary();
    test_multifile_filename_extraction_and_selection();
    test_multifile_commonjs_hedgepool_jest_pass();
    test_multifile_commonjs_hedgepool_fail_then_autopatch();
    test_top5_diagnostics_and_both_files_patch();
    test_truncation_guard_and_huge_file_window_fallback();
    test_strict_progress_keeps_partial_win();
    test_stateful_kv_followup_and_attempt_history();
    test_dialback_verify_zero_patches_returns_issues();
    std::printf("=== ALL test_cpu_code_verifier TESTS PASSED ===\n");
    return 0;
}
