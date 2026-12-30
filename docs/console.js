(function () {
  "use strict";

  var SALES_EMAIL = "vinn.joseph@Juvina.onmicrosoft.com";
  var INVOICE_STORAGE_KEY = "orochi_local_invoices_v2";
  var CONTAINER_IMAGE = "ghcr.io/1picassoai/orochi-serve-public:latest";

  var FRONTIER_PRESETS = {
    "kimi-k2": {
      name: "Kimi-K2 / K2.5",
      scale: "1T (1,026B)",
      repo: "moonshotai/Kimi-K2-Instruct",
      cardUrl: "https://huggingface.co/moonshotai/Kimi-K2-Instruct",
      gpu: "1x NVIDIA H100 (80 GB)"
    },
    "deepseek-v41": {
      name: "DeepSeek-V4.1",
      scale: "763B",
      repo: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
      cardUrl: "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
      gpu: "1x NVIDIA L40S (48 GB)"
    },
    "glm-5": {
      name: "GLM-5",
      scale: "744B",
      repo: "zai-org/GLM-5",
      cardUrl: "https://huggingface.co/zai-org/GLM-5",
      gpu: "1x NVIDIA L40S (48 GB)"
    },
    "deepseek-r1": {
      name: "DeepSeek-R1 / V3",
      scale: "671B",
      repo: "deepseek-ai/DeepSeek-R1-0528",
      cardUrl: "https://huggingface.co/deepseek-ai/DeepSeek-R1-0528",
      gpu: "1x NVIDIA L40S (48 GB)"
    }
  };

  var PLAN_META = {
    free: {
      name: "Free",
      netGbp: 0,
      description: "OROCHI Free Tier (Unlimited tokens, private HF deployment, key: trial)"
    },
    starter: {
      name: "Starter",
      netGbp: 29,
      description: "OROCHI Starter License (1 Production Endpoint / Month, unlimited tokens)"
    },
    team: {
      name: "Team",
      netGbp: 99,
      description: "OROCHI Team License (Up to 5 Production Endpoints / Month, unlimited tokens)"
    }
  };

  var state = {
    selectedPreset: "kimi-k2",
    selectedPlan: "starter",
    invoices: []
  };

  function byId(id) {
    return document.getElementById(id);
  }

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtGbp(n) {
    return "£" + Number(n || 0).toFixed(2);
  }

  function fmtDate(iso) {
    if (!iso) return "";
    var d = new Date(iso);
    if (isNaN(d.getTime())) return String(iso).slice(0, 10);
    return d.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
  }

  // --------------------------------------------------------------------------
  // Tab Switching (Console Page)
  // --------------------------------------------------------------------------
  function switchTab(tabName) {
    var map = {
      deploy: "deploy",
      billing: "billing",
      invoice: "billing",
      keys: "billing"
    };
    var resolved = map[String(tabName || "").toLowerCase()] || "deploy";
    var tabs = document.querySelectorAll("[data-console-tab]");
    var panels = document.querySelectorAll("[data-console-panel]");
    if (!tabs.length) return;
    for (var i = 0; i < tabs.length; i++) {
      var active = tabs[i].getAttribute("data-console-tab") === resolved;
      tabs[i].classList.toggle("is-active", active);
      tabs[i].setAttribute("aria-selected", active ? "true" : "false");
    }
    for (var j = 0; j < panels.length; j++) {
      panels[j].hidden = panels[j].getAttribute("data-console-panel") !== resolved;
    }
  }

  function syncTabFromHash() {
    var h = (window.location.hash || "").replace(/^#/, "").toLowerCase();
    if (h) switchTab(h);
  }

  document.addEventListener("click", function (event) {
    var tabBtn = event.target.closest("[data-console-tab]");
    if (!tabBtn) return;
    var target = tabBtn.getAttribute("data-console-tab");
    switchTab(target);
    try {
      history.replaceState(null, "", "#" + target);
    } catch (_) {}
  });

  // --------------------------------------------------------------------------
  // Frontier Model Config Selector (Deploy & Console)
  // Zero web credentials: generates copyable HF Dashboard & Local CLI config
  // --------------------------------------------------------------------------
  function selectPreset(rawId) {
    var key = String(rawId || "kimi-k2").toLowerCase();
    if (key === "glm5") key = "glm-5";
    if (key === "kimi" || key === "kimik2") key = "kimi-k2";
    if (!FRONTIER_PRESETS[key]) key = "kimi-k2";
    state.selectedPreset = key;

    var meta = FRONTIER_PRESETS[key];
    var opts = document.querySelectorAll("[data-preset-id]");
    for (var i = 0; i < opts.length; i++) {
      var active = opts[i].getAttribute("data-preset-id") === key;
      opts[i].classList.toggle("is-selected", active);
      opts[i].setAttribute("aria-pressed", active ? "true" : "false");
    }

    var elRepo = byId("cfg-model-repo");
    var elScale = byId("cfg-model-scale");
    var elGpu = byId("cfg-model-gpu");
    var elCardLink = byId("cfg-model-card");
    var elEnvPre = byId("cfg-env-pre");
    var elEnvCopy = byId("cfg-env-copy");
    var elRepoCopy = byId("cfg-repo-copy");

    var envText =
      "OROCHI_MODEL=" + meta.repo + "\n" +
      "OROCHI_LICENSE_KEY=trial\n" +
      "PORT=8000";

    if (elRepo) elRepo.textContent = meta.repo;
    if (elScale) elScale.textContent = meta.scale;
    if (elGpu) elGpu.textContent = meta.gpu;
    if (elCardLink) elCardLink.href = meta.cardUrl;
    if (elEnvPre) elEnvPre.textContent = envText;
    if (elEnvCopy) elEnvCopy.setAttribute("data-copy", envText);
    if (elRepoCopy) elRepoCopy.setAttribute("data-copy", meta.repo);
  }

  // --------------------------------------------------------------------------
  // Billing Selection + Embedded Stripe Elements Slot + UK VAT Tax Invoice
  // --------------------------------------------------------------------------
  function selectBillingPlan(planKey) {
    var key = PLAN_META[planKey] ? planKey : "starter";
    state.selectedPlan = key;
    var cards = document.querySelectorAll("[data-billing-plan]");
    for (var i = 0; i < cards.length; i++) {
      cards[i].classList.toggle("is-selected", cards[i].getAttribute("data-billing-plan") === key);
    }
    var planSelect = byId("bill-plan");
    if (planSelect && (key === "starter" || key === "team")) {
      planSelect.value = key;
    }
    updateStripeMount();
    updateVatPreview();
  }

  function updateStripeMount() {
    var mount = byId("orochi-stripe-mount");
    if (!mount) return;
    var meta = PLAN_META[state.selectedPlan] || PLAN_META.starter;
    var priceLine = meta.netGbp === 0 ? "£0 / forever" : "£" + meta.netGbp + "/mo + VAT";
    var hasLiveKey = Boolean(window.OROCHI_STRIPE_PK && window.Stripe);

    if (meta.netGbp === 0) {
      mount.innerHTML =
        '<div class="stripe-mount-header">' +
          "<strong>Free Tier Active Immediately</strong>" +
          '<span class="tag tag-crimson">No Card Required</span>' +
        "</div>" +
        '<p class="card-desc">Use license key <code class="inline-code">trial</code> inside your own Hugging Face endpoint or local CLI.</p>' +
        '<div><button type="button" class="btn btn-primary btn-sm" data-console-tab="deploy">Open Deploy Guide</button></div>';
      return;
    }

    if (hasLiveKey) {
      mount.innerHTML =
        '<div class="stripe-mount-header">' +
          "<strong>Embedded Checkout: " + escapeHtml(meta.name) + " (" + escapeHtml(priceLine) + ")</strong>" +
          '<span class="tag tag-crimson">Stripe Live</span>' +
        "</div>" +
        '<div id="stripe-payment-element"></div>';
      return;
    }

    mount.innerHTML =
      '<div class="stripe-mount-header">' +
        "<strong>" + escapeHtml(meta.name) + " Plan · " + escapeHtml(priceLine) + "</strong>" +
        '<div class="stripe-method-pills">' +
          '<span class="tag">Card</span>' +
          '<span class="tag">Apple Pay</span>' +
          '<span class="tag">UK BACS / PO</span>' +
        "</div>" +
      "</div>" +
      '<p class="card-desc">' +
        "Embedded Stripe Elements card and Apple Pay checkout mounts automatically in this container once Stripe keys are connected. " +
        "Generate an immediate HMRC-compliant UK VAT Tax Invoice alongside to start today via UK BACS or corporate PO." +
      "</p>";
  }

  function loadLocalInvoices() {
    try {
      var raw = localStorage.getItem(INVOICE_STORAGE_KEY);
      state.invoices = raw ? JSON.parse(raw) : [];
      if (!Array.isArray(state.invoices)) state.invoices = [];
    } catch (_) {
      state.invoices = [];
    }
  }

  function saveLocalInvoices() {
    try {
      localStorage.setItem(INVOICE_STORAGE_KEY, JSON.stringify(state.invoices.slice(0, 20)));
    } catch (_) {}
  }

  function updateVatPreview() {
    var planEl = byId("bill-plan");
    var countryEl = byId("bill-country");
    var planId = (planEl && planEl.value) || "starter";
    var country = (countryEl && countryEl.value) || "GB";
    var net = planId === "team" ? 99 : 29;
    var isUk = country === "GB";
    var vat = isUk ? net * 0.2 : 0;
    var total = net + vat;

    if (byId("vat-preview-net")) byId("vat-preview-net").textContent = fmtGbp(net);
    if (byId("vat-preview-label")) {
      byId("vat-preview-label").textContent = isUk ? "UK VAT (20%)" : "Non-UK B2B Reverse Charge (0%)";
    }
    if (byId("vat-preview-tax")) byId("vat-preview-tax").textContent = fmtGbp(vat);
    if (byId("vat-preview-total")) byId("vat-preview-total").textContent = fmtGbp(total);
  }

  function renderSavedInvoices() {
    var card = byId("saved-invoices-card");
    var wrap = byId("invoices-table-wrap");
    var countTag = byId("invoices-count-tag");
    var list = state.invoices || [];
    if (!card || !wrap) return;
    if (!list.length) {
      card.hidden = true;
      return;
    }
    card.hidden = false;
    if (countTag) countTag.textContent = list.length + (list.length === 1 ? " invoice" : " invoices");
    var rows = list.map(function (inv, idx) {
      return (
        "<tr>" +
          '<td class="mono" style="color:var(--ink);font-weight:500;">' + escapeHtml(inv.invoiceNo) + "</td>" +
          "<td>" + escapeHtml(fmtDate(inv.issuedAt)) + "</td>" +
          "<td>" + escapeHtml(inv.planName) + "</td>" +
          '<td class="num">' + escapeHtml(fmtGbp(inv.netGbp)) + "</td>" +
          '<td class="num">' + escapeHtml(fmtGbp(inv.vatGbp)) + "</td>" +
          '<td class="num" style="color:var(--ink);font-weight:600;">' + escapeHtml(fmtGbp(inv.totalGbp)) + "</td>" +
          '<td class="num"><button type="button" class="copy-btn" data-view-invoice="' + idx + '">Print / PDF</button></td>' +
        "</tr>"
      );
    }).join("");
    wrap.innerHTML =
      '<table class="data-table">' +
        "<thead><tr>" +
          '<th>Invoice No.</th><th>Issued</th><th>Plan</th><th class="num">Net</th><th class="num">VAT</th><th class="num">Total</th><th class="num">Document</th>' +
        "</tr></thead><tbody>" + rows + "</tbody></table>";
  }

  function openInvoiceModal(inv) {
    var modal = byId("invoice-print-modal");
    var container = byId("invoice-sheet-container");
    var emailBtn = byId("email-invoice-btn");
    if (!modal || !container || !inv) return;

    var isUk = inv.country === "GB";
    var vatBadge = isUk ? "UK VAT Registered (20% VAT)" : "0% Non-UK B2B Reverse Charge";

    if (emailBtn) {
      var body =
        "Invoice Ref: " + inv.invoiceNo + "\n" +
        "Company: " + inv.companyName + "\n" +
        "Billing Email: " + inv.billingEmail + "\n" +
        "Plan: " + inv.planName + " (" + fmtGbp(inv.totalGbp) + " total)\n" +
        (inv.poReference ? "PO Ref: " + inv.poReference + "\n" : "") +
        "\nPlease issue our OROCHI license key for this invoice.";
      emailBtn.href =
        "mailto:" + SALES_EMAIL +
        "?subject=" + encodeURIComponent("OROCHI Tax Invoice " + inv.invoiceNo + " - " + inv.companyName) +
        "&body=" + encodeURIComponent(body);
    }

    container.innerHTML =
      '<div class="invoice-sheet">' +
        '<div class="invoice-topbar">' +
          "<span><strong>TAX INVOICE</strong> · Official Corporate Document</span>" +
          '<span class="tag" style="background:#0A0B0D;color:#FFFFFF;border-color:#0A0B0D;">' + escapeHtml(vatBadge) + "</span>" +
        "</div>" +
        '<div class="invoice-header">' +
          "<div>" +
            '<div class="invoice-issuer">Dataverse Consulting Limited</div>' +
            '<div class="invoice-address">' +
              "26 Platters Close, Ipswich, IP3 0SG, United Kingdom<br />" +
              "Company No. 15742967 · UK ICO Ref C2123737<br />" +
              "Registered in England &amp; Wales · UK VAT Registered<br />" +
              "Billing Desk: " + SALES_EMAIL +
            "</div>" +
          "</div>" +
          '<div class="invoice-meta">' +
            '<div class="invoice-meta-row"><span>Invoice No.</span><strong class="mono">' + escapeHtml(inv.invoiceNo) + "</strong></div>" +
            '<div class="invoice-meta-row"><span>Issue Date</span><strong>' + escapeHtml(fmtDate(inv.issuedAt)) + "</strong></div>" +
            '<div class="invoice-meta-row"><span>Payment Due</span><strong>' + escapeHtml(fmtDate(inv.dueAt)) + "</strong></div>" +
            '<div class="invoice-meta-row"><span>Terms</span><strong>Net 14 Days</strong></div>' +
            (inv.poReference ? '<div class="invoice-meta-row"><span>PO Reference</span><strong class="mono">' + escapeHtml(inv.poReference) + "</strong></div>" : "") +
          "</div>" +
        "</div>" +
        '<div class="invoice-billto">' +
          "<div>" +
            '<div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.06em;color:#6B7280;margin-bottom:4px;">Bill To</div>' +
            '<strong style="font-size:0.95rem;color:#0A0B0D;">' + escapeHtml(inv.companyName) + "</strong><br />" +
            '<span style="color:#4B5563;">' + escapeHtml(inv.billingEmail) + "</span>" +
            (inv.vatNumber ? '<br /><span style="color:#6B7280;">VAT / Tax ID: ' + escapeHtml(inv.vatNumber) + "</span>" : "") +
          "</div>" +
          '<div style="text-align:right;">' +
            '<div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.06em;color:#6B7280;margin-bottom:4px;">Tax Jurisdiction</div>' +
            '<strong class="mono">' + escapeHtml(inv.country) + "</strong><br />" +
            '<span style="color:#6B7280;font-size:0.8rem;">Currency: GBP (£)</span>' +
          "</div>" +
        "</div>" +
        '<div class="table-scroll">' +
          '<table class="data-table">' +
            '<thead><tr><th>Description</th><th class="num">Qty</th><th class="num">Net</th><th class="num">VAT</th><th class="num">Total</th></tr></thead>' +
            "<tbody><tr>" +
              "<td><strong>" + escapeHtml(inv.planName) + '</strong><span class="invoice-item-sub">' + escapeHtml(inv.description) + "</span></td>" +
              '<td class="num">1</td>' +
              '<td class="num">' + escapeHtml(fmtGbp(inv.netGbp)) + "</td>" +
              '<td class="num">' + escapeHtml(fmtGbp(inv.vatGbp)) + "</td>" +
              '<td class="num"><strong>' + escapeHtml(fmtGbp(inv.totalGbp)) + "</strong></td>" +
            "</tr></tbody>" +
          "</table>" +
        "</div>" +
        '<div class="invoice-footer-grid">' +
          '<div class="invoice-notes">' +
            "<div><strong>Tax Note:</strong> " + escapeHtml(inv.vatNote) + "</div>" +
            "<div>Payment accepted via UK BACS / Faster Payments, International SWIFT/IBAN, or corporate PO. Quote reference <strong>" + escapeHtml(inv.invoiceNo) + "</strong>.</div>" +
          "</div>" +
          '<div class="invoice-totals">' +
            '<div class="invoice-total-row"><span>Net Subtotal</span><span class="mono">' + escapeHtml(fmtGbp(inv.netGbp)) + "</span></div>" +
            '<div class="invoice-total-row"><span>' + (isUk ? "UK VAT (20%)" : "VAT (0%)") + '</span><span class="mono">' + escapeHtml(fmtGbp(inv.vatGbp)) + "</span></div>" +
            '<div class="invoice-total-row is-total"><span>Total Due</span><span class="mono">' + escapeHtml(fmtGbp(inv.totalGbp)) + "</span></div>" +
          "</div>" +
        "</div>" +
      "</div>";

    modal.hidden = false;
  }

  function closeInvoiceModal() {
    var modal = byId("invoice-print-modal");
    if (!modal || modal.hidden) return;
    modal.hidden = true;
  }

  // --------------------------------------------------------------------------
  // Boot
  // --------------------------------------------------------------------------
  function boot() {
    loadLocalInvoices();
    renderSavedInvoices();
    selectBillingPlan("starter");
    syncTabFromHash();
    window.addEventListener("hashchange", syncTabFromHash);

    var params = new URLSearchParams(window.location.search);
    var queryModel = params.get("model");
    var queryPlan = params.get("plan");
    selectPreset(queryModel || "kimi-k2");

    if (queryPlan && PLAN_META[queryPlan.toLowerCase()]) {
      selectBillingPlan(queryPlan.toLowerCase());
      switchTab("billing");
    }

    var imgCode = byId("cfg-container-image");
    if (imgCode) imgCode.textContent = CONTAINER_IMAGE;

    document.addEventListener("click", function (event) {
      var presetBtn = event.target.closest("[data-preset-id]");
      if (presetBtn) {
        selectPreset(presetBtn.getAttribute("data-preset-id"));
        return;
      }
      var planCard = event.target.closest("[data-billing-plan]");
      if (planCard) {
        selectBillingPlan(planCard.getAttribute("data-billing-plan"));
        return;
      }
      var viewBtn = event.target.closest("[data-view-invoice]");
      if (viewBtn) {
        var idx = parseInt(viewBtn.getAttribute("data-view-invoice"), 10);
        if (!isNaN(idx) && state.invoices[idx]) openInvoiceModal(state.invoices[idx]);
        return;
      }
      if (event.target.closest("[data-close-invoice]")) {
        closeInvoiceModal();
      }
    });

    if (byId("bill-plan")) {
      byId("bill-plan").addEventListener("change", function () {
        selectBillingPlan(byId("bill-plan").value);
      });
    }
    if (byId("bill-country")) {
      byId("bill-country").addEventListener("change", updateVatPreview);
    }

    var invForm = byId("invoice-gen-form");
    if (invForm) {
      invForm.addEventListener("submit", function (event) {
        event.preventDefault();
        var companyName = (byId("bill-company").value || "").trim();
        var billingEmail = (byId("bill-email").value || "").trim();
        if (!companyName || !billingEmail) return;

        var planId = byId("bill-plan").value === "team" ? "team" : "starter";
        var meta = PLAN_META[planId];
        var country = byId("bill-country").value || "GB";
        var vatNumber = (byId("bill-vat").value || "").trim();
        var poReference = (byId("bill-po").value || "").trim();

        var now = new Date();
        var due = new Date(now.getTime() + 14 * 86400000);
        var ymd = now.toISOString().slice(0, 10).replace(/-/g, "");
        var seq = String(101 + state.invoices.length).padStart(4, "0");
        var isUk = country === "GB";
        var netGbp = meta.netGbp;
        var vatGbp = isUk ? Number((netGbp * 0.2).toFixed(2)) : 0;
        var totalGbp = Number((netGbp + vatGbp).toFixed(2));

        var inv = {
          invoiceNo: "DVC-" + ymd + "-" + seq,
          issuedAt: now.toISOString(),
          dueAt: due.toISOString(),
          companyName: companyName,
          billingEmail: billingEmail,
          vatNumber: vatNumber,
          country: country,
          poReference: poReference,
          plan: planId,
          planName: meta.name,
          description: meta.description,
          netGbp: netGbp,
          vatGbp: vatGbp,
          totalGbp: totalGbp,
          vatNote: isUk ? "UK Standard Rate VAT (20%)" : "0% VAT (Non-UK B2B Reverse Charge - Article 44)"
        };

        state.invoices.unshift(inv);
        saveLocalInvoices();
        renderSavedInvoices();
        openInvoiceModal(inv);
      });
    }

    if (byId("print-invoice-btn")) {
      byId("print-invoice-btn").addEventListener("click", function () {
        window.print();
      });
    }

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape") closeInvoiceModal();
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
