(function () {
  "use strict";

  var CONTAINER_IMAGE = "ghcr.io/1picassoai/orochi-serve-public:latest";

  var FRONTIER_PRESETS = {
    "kimi-k2": {
      name: "Kimi-K2 / K2.5",
      scale: "1T (1,026B)",
      cardUrl: "https://huggingface.co/moonshotai/Kimi-K2-Instruct",
      gpu: "1x NVIDIA H100 (80 GB)"
    },
    "deepseek-v41": {
      name: "DeepSeek-V4.1",
      scale: "763B",
      cardUrl: "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
      gpu: "1x NVIDIA L40S (48 GB)"
    },
    "glm-5": {
      name: "GLM-5",
      scale: "744B",
      cardUrl: "https://huggingface.co/zai-org/GLM-5",
      gpu: "1x NVIDIA L40S (48 GB)"
    },
    "deepseek-r1": {
      name: "DeepSeek-R1 / V3",
      scale: "671B",
      cardUrl: "https://huggingface.co/deepseek-ai/DeepSeek-R1-0528",
      gpu: "1x NVIDIA L40S (48 GB)"
    }
  };

  var PLAN_META = {
    free: { name: "Free", netGbp: 0 },
    starter: { name: "Starter", netGbp: 29 },
    team: { name: "Team", netGbp: 99 }
  };

  var state = {
    selectedPreset: "kimi-k2",
    selectedPlan: "starter"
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

  function switchTab(tabName) {
    var map = {
      deploy: "deploy",
      launch: "deploy",
      billing: "billing",
      invoices: "billing"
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

    var elSummary = byId("cfg-model-summary");
    var elCardLink = byId("cfg-model-card");
    if (elSummary) {
      elSummary.textContent = meta.name + " · " + meta.scale + " · Recommended: " + meta.gpu;
    }
    if (elCardLink) elCardLink.href = meta.cardUrl;
  }

  function selectBillingPlan(planKey) {
    var key = PLAN_META[planKey] ? planKey : "starter";
    state.selectedPlan = key;
    var cards = document.querySelectorAll("[data-billing-plan]");
    for (var i = 0; i < cards.length; i++) {
      cards[i].classList.toggle("is-selected", cards[i].getAttribute("data-billing-plan") === key);
    }
    updateStripeMount();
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
        '<p class="card-desc">Use license key <code class="inline-code">trial</code> inside Hugging Face Endpoints to run privately with unlimited tokens.</p>' +
        '<div><button type="button" class="btn btn-primary btn-sm" data-console-tab="deploy">Launch Model</button></div>';
      return;
    }

    if (hasLiveKey) {
      mount.innerHTML =
        '<div class="stripe-mount-header">' +
          "<strong>" + escapeHtml(meta.name) + " · " + escapeHtml(priceLine) + "</strong>" +
          '<span class="tag tag-crimson">Stripe Live</span>' +
        "</div>" +
        '<div id="stripe-payment-element"></div>';
      return;
    }

    mount.innerHTML =
      '<div class="stripe-mount-header">' +
        "<strong>" + escapeHtml(meta.name) + " Plan · " + escapeHtml(priceLine) + "</strong>" +
        '<span class="tag">Stripe Checkout Slot</span>' +
      "</div>" +
      '<p class="card-desc">' +
        "Native embedded card and Apple Pay checkout activates automatically here once Stripe keys are connected. " +
        "Every completed payment automatically issues a Dataverse Consulting Limited UK VAT PDF receipt below." +
      "</p>";
  }

  function boot() {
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
      var tabBtn = event.target.closest("[data-console-tab]");
      if (tabBtn) {
        var target = tabBtn.getAttribute("data-console-tab");
        switchTab(target);
        try {
          history.replaceState(null, "", "#" + target);
        } catch (_) {}
        return;
      }
      var presetBtn = event.target.closest("[data-preset-id]");
      if (presetBtn) {
        selectPreset(presetBtn.getAttribute("data-preset-id"));
        return;
      }
      var planCard = event.target.closest("[data-billing-plan]");
      if (planCard) {
        selectBillingPlan(planCard.getAttribute("data-billing-plan"));
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
