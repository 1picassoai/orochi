(function () {
  "use strict";

  var CONTAINER_IMAGE = "ghcr.io/1picassoai/orochi-serve-public:latest";
  var HF_ENDPOINTS_BASE = "https://ui.endpoints.huggingface.co/new?repository=";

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

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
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
    var elHfLaunch = byId("cfg-hf-launch");
    if (elSummary) {
      elSummary.textContent = meta.name + " · " + meta.scale + " · Recommended: " + meta.gpu;
    }
    if (elCardLink) elCardLink.href = meta.cardUrl;
    if (elHfLaunch && meta.repo) {
      elHfLaunch.href = HF_ENDPOINTS_BASE + encodeURIComponent(meta.repo);
    }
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
    clearNode(mount);

    var meta = PLAN_META[state.selectedPlan] || PLAN_META.starter;
    var priceLine = meta.netGbp === 0 ? "£0 / forever" : "£" + meta.netGbp + "/mo + VAT";
    var hasLiveKey = Boolean(window.OROCHI_STRIPE_PK && window.Stripe);

    var header = el("div", "stripe-mount-header");

    if (meta.netGbp === 0) {
      header.appendChild(el("strong", "", "Free Tier Active Immediately"));
      header.appendChild(el("span", "tag tag-crimson", "No Card Required"));

      var desc = el("p", "card-desc");
      desc.appendChild(document.createTextNode("Use license key "));
      desc.appendChild(el("code", "inline-code", "trial"));
      desc.appendChild(
        document.createTextNode(" inside Hugging Face Endpoints to run privately with unlimited tokens.")
      );

      var actionWrap = el("div");
      var launchBtn = el("button", "btn btn-primary btn-sm", "Launch Model");
      launchBtn.type = "button";
      launchBtn.setAttribute("data-console-tab", "deploy");
      actionWrap.appendChild(launchBtn);

      mount.appendChild(header);
      mount.appendChild(desc);
      mount.appendChild(actionWrap);
      return;
    }

    if (hasLiveKey) {
      header.appendChild(el("strong", "", meta.name + " · " + priceLine));
      header.appendChild(el("span", "tag tag-crimson", "Stripe Live"));

      var paymentSlot = el("div");
      paymentSlot.id = "stripe-payment-element";

      mount.appendChild(header);
      mount.appendChild(paymentSlot);
      return;
    }

    header.appendChild(el("strong", "", meta.name + " Plan · " + priceLine));
    header.appendChild(el("span", "tag", "Stripe Checkout Slot"));

    var info = el(
      "p",
      "card-desc",
      "Native embedded card and Apple Pay checkout activates automatically here once Stripe keys are connected. " +
        "Every completed payment automatically issues a Dataverse Consulting Limited UK VAT PDF receipt below."
    );

    mount.appendChild(header);
    mount.appendChild(info);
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
