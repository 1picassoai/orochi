(function () {
  "use strict";
  var allRows = [];
  var curFilter = "all";
  var matrixView = "hardware";

  function clearNode(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function makeEl(tag, cls, text) {
    var el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  function renderTable() {
    var qEl = document.getElementById("q");
    var tb = document.getElementById("tb");
    if (!tb) return;
    clearNode(tb);

    var q = (qEl && qEl.value ? qEl.value : "").trim().toLowerCase();
    var rows = allRows.filter(function (r) {
      if (curFilter === "pass" && !r.passed) return false;
      if (curFilter === "fail" && r.passed) return false;
      if (q && !(String(r.task_id || "").toLowerCase().indexOf(q) !== -1 || String(r.err || "").toLowerCase().indexOf(q) !== -1)) {
        return false;
      }
      return true;
    });

    if (!rows.length) {
      var trEmpty = document.createElement("tr");
      var tdEmpty = document.createElement("td");
      tdEmpty.colSpan = 5;
      tdEmpty.textContent = "No matching tasks.";
      trEmpty.appendChild(tdEmpty);
      tb.appendChild(trEmpty);
      return;
    }

    rows.forEach(function (r) {
      var tr = document.createElement("tr");

      var tdId = document.createElement("td");
      tdId.appendChild(makeEl("strong", "", r.task_id || ""));
      tr.appendChild(tdId);

      var tdStatus = document.createElement("td");
      tdStatus.appendChild(makeEl("span", r.passed ? "tag-pass" : "tag-fail", r.passed ? "PASS" : "FAIL"));
      tr.appendChild(tdStatus);

      tr.appendChild(makeEl("td", "", String(r.tokens || 0) + " tok"));

      var tdTps = document.createElement("td");
      tdTps.appendChild(makeEl("strong", "", Number(r.tps || 0).toFixed(2) + " tok/s"));
      tr.appendChild(tdTps);

      tr.appendChild(makeEl("td", "cell-fail-detail", r.err || "—"));
      tb.appendChild(tr);
    });
  }

  var MATRIX_ROWS = [
    { hw: "RTX A4000 (16 GB · Ampere)", model: "google/gemma-4-31B-it (Full Dense · 0% CUDA · v0.2.2)", pack: "62.55 GB BF16 → 100% All-GPU Pure 4-bit S4 (0% 2-bit)", vram: "15.15 / 16 GB", prefill: "8K Context · 0.00 GiB RAM", decode: "18.37 avg (19.31 peak)", status: "v0.2.2 Verified · 96.34% HumanEval (158/164)" },
    { hw: "RTX A4000 (12 GB Cap · Ampere)", model: "google/gemma-4-31B-it (Full Dense · 0% CUDA · v0.2.2)", pack: "62.55 GB BF16 → 100% Pure 4-bit S4 (VRAM + Zero-Copy PCIe)", vram: "11.49 / 12 GB", prefill: "4K Context · 3.15 GiB Cold", decode: "10.70 tok/s (zero drafter)", status: "v0.2.2 Silicon Verified · 100% Pure 4-bit S4" },
    { hw: "RTX 3070 (8 GB · Ampere)", model: "Qwen/Qwen3.8-27B (Full Dense · 0% CUDA · v0.2.0)", pack: "55.6 GB BF16 → Mixed 4-bit / 2-bit · Dual-Brain", vram: "7.47 / 8 GB", prefill: "24K Context", decode: "16.77 avg (17.62 peak)", status: "v0.2.0 Verified · 78.05% HumanEval (128/164)" },
    { hw: "RTX 3070 (8 GB · Ampere)", model: "Qwen/Qwen3.5-35B-A3B (MoE · 0% CUDA · v0.2.0)", pack: "71.9 GB BF16 → 100% Full 4-bit S4", vram: "7.38 / 8 GB", prefill: "32K S4 KV + Prefix Cache", decode: "21.35 avg (31.15 peak)", status: "v0.2.0 Verified · 90.85% HumanEval (149/164)" },
    { hw: "RTX 5060 (8 GB · Blackwell)", model: "Vulkan 1.2 Roofline + Qwen3.5 MoE", pack: "0% CUDA · 423.7 GB/s Peak", vram: "7.96 GB", prefill: "1.18 ms DeltaNet", decode: "323.2 GB/s S4 (76.3%)", status: "Verified Bare-Metal · 46.1 tok/s MLP" },
    { hw: "RTX 4060 (8 GB · Ada)", model: "Vulkan 1.2 Roofline + Qwen3.5 MoE", pack: "0% CUDA · 266.3 GB/s Peak", vram: "8.00 GB", prefill: "0.88 ms DeltaNet", decode: "257.6 GB/s S4 (96.7%)", status: "Verified Bare-Metal · 43.6 tok/s MLP" },
    { hw: "RTX 3060 Ti (8 GB · Ampere)", model: "Vulkan 1.2 Roofline + Qwen3.5 MoE", pack: "0% CUDA · 437.3 GB/s Peak", vram: "8.00 GB", prefill: "0.83 ms DeltaNet", decode: "291.4 GB/s S4 (66.6%)", status: "Verified Bare-Metal · 45.1 tok/s MLP" },
    { hw: "RTX 2070 SUPER (8 GB · Turing)", model: "Vulkan 1.2 Roofline + Qwen3.5 MoE", pack: "0% CUDA · 436.8 GB/s Peak", vram: "8.00 GB", prefill: "1.16 ms DeltaNet", decode: "181.3 GB/s S4 (41.5%)", status: "Verified Bare-Metal · 26.8 tok/s MLP" }
  ];

  function renderMatrix() {
    var body = document.getElementById("matrix-body");
    if (!body) return;
    clearNode(body);
    var sorted = MATRIX_ROWS.slice().sort(function (a, b) {
      return matrixView === "hardware" ? a.hw.localeCompare(b.hw) : a.model.localeCompare(b.model);
    });
    sorted.forEach(function (r) {
      var tr = document.createElement("tr");
      var tdHw = document.createElement("td");
      tdHw.appendChild(makeEl("strong", "", r.hw));
      tr.appendChild(tdHw);

      var tdModel = document.createElement("td");
      tdModel.appendChild(makeEl("strong", "", r.model));
      tr.appendChild(tdModel);

      tr.appendChild(makeEl("td", "cell-mono-sm", r.pack));
      tr.appendChild(makeEl("td", "cell-mono-pine", r.vram));
      tr.appendChild(makeEl("td", "cell-mono", r.prefill));
      tr.appendChild(makeEl("td", "cell-mono-red", r.decode));
      tr.appendChild(makeEl("td", "cell-status", r.status));
      body.appendChild(tr);
    });
  }

  var AUDITS = {
    gemma4: {
      json: "./benchmarks/gemma4_31b_humaneval_164.json",
      csv: "./benchmarks/gemma4_31b_humaneval_164.csv",
      vram: "15.15 / 16 GB",
      lead: "Every single one of the 164 official OpenAI HumanEval tasks executed live on official unmodified google/gemma-4-31B-it (31B full-dense, 62.55 GB native BF16 JIT-quantized to 100% All-GPU Pure 4-bit S4, 0% 2-bit, 0.00 GiB Host RAM) on a single 16 GB RTX A4000 using OROCHI Pure C++17 + Vulkan 1.2 (0% CUDA, 0% Python, 0% PyTorch) at greedy (temp=0.0, B=1) decode — inspect every PASS and FAIL below, or download the raw CSV directly."
    },
    qwen: {
      json: "./benchmarks/qwen38_27b_humaneval_164.json",
      csv: "./benchmarks/qwen38_27b_humaneval_164.csv",
      vram: "7.47 / 8 GB",
      lead: "Every single one of the 164 official OpenAI HumanEval tasks executed live on official unmodified Qwen/Qwen3.8-27B (27.8B full-dense, 55.6 GB native BF16 via OROCHI Dual-Brain GPU+RAM execution) on a single consumer 8 GB RTX 3070 using our shipped 847 KB Pure C++17 + Vulkan 1.2 binary (0% CUDA, 0% Python, 0% PyTorch) — inspect every PASS and FAIL below, or download the raw CSV directly."
    },
    qwen35: {
      json: "./benchmarks/moe_humaneval_164.json",
      csv: "./benchmarks/moe_humaneval_164.csv",
      vram: "7.38 / 8 GB",
      lead: "Every single one of the 164 official OpenAI HumanEval tasks executed live on official unmodified Qwen/Qwen3.5-35B-A3B (35B MoE / 3B active, 71.9 GB native BF16 streamed & compressed on the fly to 100% Full 4-bit S4, 0% 2-bit) on a single consumer 8 GB RTX 3070 using our shipped 847 KB Pure C++17 + Vulkan 1.2 binary (0% CUDA, 0% Python, 0% PyTorch, 32K S4 KV) — inspect every PASS and FAIL below, or download the raw CSV directly."
    }
  };

  function loadAudit(key) {
    var cfg = AUDITS[key] || AUDITS.gemma4;
    var resolved = AUDITS[key] ? key : "gemma4";
    document.querySelectorAll("[data-audit-key]").forEach(function (btn) {
      btn.className = btn.getAttribute("data-audit-key") === resolved ? "btn btn-primary" : "btn";
    });
    var btnCsv = document.getElementById("btn-csv");
    var navCsv = document.getElementById("nav-csv");
    var btnJson = document.getElementById("btn-json");
    var lead = document.getElementById("model-lead");
    var kpiVram = document.getElementById("kpi-vram");
    if (btnCsv) btnCsv.href = cfg.csv;
    if (navCsv) navCsv.href = cfg.csv;
    if (btnJson) btnJson.href = cfg.json;
    if (lead) lead.textContent = cfg.lead;
    if (kpiVram) kpiVram.textContent = cfg.vram;

    fetch(cfg.json)
      .then(function (r) { return r.json(); })
      .then(function (d) {
        allRows = d.results || [];
        var nPass = d.passed || allRows.filter(function (r) { return r.passed; }).length;
        var nTot = d.total || allRows.length;
        var nFail = nTot - nPass;
        var kpiPass = document.getElementById("kpi-pass");
        var kpiCount = document.getElementById("kpi-count");
        var kpiTps = document.getElementById("kpi-tps");
        var fAll = document.getElementById("f-all");
        var fPass = document.getElementById("f-pass");
        var fFail = document.getElementById("f-fail");
        if (kpiPass) kpiPass.textContent = Number(d.pass_at_1_pct || (100 * nPass / Math.max(1, nTot))).toFixed(2) + "%";
        if (kpiCount) kpiCount.textContent = nPass + " / " + nTot;
        if (kpiTps) kpiTps.textContent = Number(d.avg_tps || 0).toFixed(2) + " tok/s";
        if (fAll) fAll.textContent = "All (" + nTot + ")";
        if (fPass) fPass.textContent = "Passed (" + nPass + ")";
        if (fFail) fFail.textContent = "Failed (" + nFail + ")";
        renderTable();
      })
      .catch(function () {
        var tb = document.getElementById("tb");
        if (!tb) return;
        clearNode(tb);
        var tr = document.createElement("tr");
        var td = document.createElement("td");
        td.colSpan = 5;
        td.textContent = "Failed to load benchmark JSON.";
        tr.appendChild(td);
        tb.appendChild(tr);
      });
  }

  document.querySelectorAll("[data-audit-key]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      loadAudit(btn.getAttribute("data-audit-key"));
    });
  });

  document.querySelectorAll("[data-matrix-view]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      matrixView = btn.getAttribute("data-matrix-view") || "hardware";
      btn.parentElement.querySelectorAll(".pill-btn").forEach(function (b) { b.classList.remove("active"); });
      btn.classList.add("active");
      renderMatrix();
    });
  });

  document.querySelectorAll("[data-filter]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      curFilter = btn.getAttribute("data-filter") || "all";
      document.querySelectorAll("#status-pills .pill-btn").forEach(function (b) { b.classList.remove("active"); });
      btn.classList.add("active");
      renderTable();
    });
  });

  var qInput = document.getElementById("q");
  if (qInput) qInput.addEventListener("input", renderTable);

  renderMatrix();
  var qModel = new URLSearchParams(window.location.search).get("model");
  loadAudit(AUDITS[qModel] ? qModel : "gemma4");
})();
