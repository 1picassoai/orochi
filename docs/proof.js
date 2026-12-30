(function () {
  "use strict";
  var PROOF = null;
  var replayTimer = null;
  var currentCode = "";

  function clearNode(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function renderHighlightedThink(container, raw) {
    clearNode(container);
    var re = /(BigInt\([^)]*\)|Number\.MAX_SAFE_INTEGER|Math\.floor\([^)]*\)|1000n|Overflow|InvalidConfig|InvalidArgument|NotFound|LeaseMismatch|Wait,)/g;
    var mathRe = /^(BigInt\(|Number\.MAX_SAFE_INTEGER|Math\.floor\(|1000n)/;
    var lastIndex = 0;
    var m;
    while ((m = re.exec(raw)) !== null) {
      if (m.index > lastIndex) {
        container.appendChild(document.createTextNode(raw.slice(lastIndex, m.index)));
      }
      var span = document.createElement("span");
      span.className = mathRe.test(m[0]) ? "hl-math" : "hl-warn";
      span.textContent = m[0];
      container.appendChild(span);
      lastIndex = re.lastIndex;
    }
    if (lastIndex < raw.length) {
      container.appendChild(document.createTextNode(raw.slice(lastIndex)));
    }
  }

  function renderThinkFull() {
    if (replayTimer) {
      clearInterval(replayTimer);
      replayTimer = null;
    }
    var term = document.getElementById("think-terminal");
    if (!term) return;
    var raw = (PROOF && PROOF.think_trace) ? PROOF.think_trace : "(Think trace capturing from live 8 GB pod...)";
    renderHighlightedThink(term, raw);
  }

  function replayThink() {
    if (!PROOF || !PROOF.think_trace) return;
    if (replayTimer) {
      clearInterval(replayTimer);
      replayTimer = null;
    }
    var term = document.getElementById("think-terminal");
    if (!term) return;
    var raw = PROOF.think_trace;
    var pos = 0;
    clearNode(term);
    replayTimer = setInterval(function () {
      pos = Math.min(raw.length, pos + 42);
      renderHighlightedThink(term, raw.slice(0, pos));
      term.scrollTop = term.scrollHeight;
      if (pos >= raw.length) {
        clearInterval(replayTimer);
        replayTimer = null;
      }
    }, 24);
  }

  function showTab(key) {
    if (!PROOF) return;
    document.querySelectorAll(".tab").forEach(function (t) {
      t.classList.toggle("active", t.dataset.tab === key);
    });
    var meta = document.getElementById("code-meta");
    var view = document.getElementById("code-view");
    if (!meta || !view) return;
    if (key === "mod2") {
      currentCode = PROOF.turn2.module_ts;
      meta.textContent = "tokenBucketScheduler.ts (Turn 2 · 7.0/8 · " + currentCode.split("\n").length + " lines · 7.38 GiB VRAM)";
    } else if (key === "test2") {
      currentCode = PROOF.turn2.test_ts;
      meta.textContent = "tokenBucketScheduler.test.ts (Turn 2 · 7.0/8 · " + currentCode.split("\n").length + " lines · 17.5K ctx)";
    } else if (key === "prompt") {
      currentCode = PROOF.prompt;
      meta.textContent = "Canonical Real-Work Specification (Exact Unedited Prompt)";
    } else {
      currentCode = PROOF.turn1.module_ts + "\n\n// --- tokenBucketScheduler.test.ts ---\n\n" + PROOF.turn1.test_ts;
      meta.textContent = "Turn 1 (1-Shot · 5.5/8 · " + PROOF.turn1.tps + " tok/s sustained · " + PROOF.turn1.generated_tokens + " tokens)";
    }
    view.textContent = currentCode;
  }

  document.querySelectorAll(".tab").forEach(function (btn) {
    btn.addEventListener("click", function () { showTab(btn.dataset.tab); });
  });
  var btnFull = document.getElementById("btn-full-think");
  var btnReplay = document.getElementById("btn-replay-think");
  var btnCopyThink = document.getElementById("btn-copy-think");
  var btnCopyCode = document.getElementById("btn-copy-code");
  if (btnFull) btnFull.addEventListener("click", renderThinkFull);
  if (btnReplay) btnReplay.addEventListener("click", replayThink);
  if (btnCopyThink) {
    btnCopyThink.addEventListener("click", function () {
      if (PROOF && PROOF.think_trace && navigator.clipboard) navigator.clipboard.writeText(PROOF.think_trace);
    });
  }
  if (btnCopyCode) {
    btnCopyCode.addEventListener("click", function () {
      if (currentCode && navigator.clipboard) navigator.clipboard.writeText(currentCode);
    });
  }

  var STAGE_QUERIES = ["SchedulerErrorCode", "MAX_SAFE_INTEGER", "lastTickMs", "reclaimExpired", "150"];
  document.querySelectorAll(".flow-node").forEach(function (node) {
    node.addEventListener("click", function () {
      document.querySelectorAll(".flow-node").forEach(function (n) { n.classList.remove("active"); });
      node.classList.add("active");
      if (!PROOF || !PROOF.think_trace) return;
      renderThinkFull();
      var q = STAGE_QUERIES[Number(node.dataset.step)] || "";
      var idx = PROOF.think_trace.indexOf(q);
      if (idx >= 0) {
        var term = document.getElementById("think-terminal");
        if (term) term.scrollTop = Math.max(0, (idx / PROOF.think_trace.length) * term.scrollHeight - 60);
      }
    });
  });

  fetch("./benchmarks/token_bucket_proof.json")
    .then(function (r) { return r.json(); })
    .then(function (d) {
      PROOF = d;
      renderThinkFull();
      showTab("mod2");
    })
    .catch(function () {});
})();
