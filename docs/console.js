(function () {
  "use strict";

  var SALES_EMAIL = "vinn.joseph@Juvina.onmicrosoft.com";
  var INVOICE_STORAGE_KEY = "orochi_local_invoices_v2";

  var FRONTIER_PRESETS = {
    "deepseek-v41": {
      label: "DeepSeek-V4.1 (763B)",
      status: "Ready",
      gpu: "nvidia-l40s",
      needsCustomRepo: false,
      note: "Ready for 1-click deployment on Hugging Face."
    },
    "deepseek-r1": {
      label: "DeepSeek-V3.2 / R1 (671B)",
      status: "Ready",
      gpu: "nvidia-l40s",
      needsCustomRepo: false,
      note: "Ready for 1-click deployment on Hugging Face."
    },
    "glm5": {
      label: "GLM-5 (744B)",
      status: "Early Access",
      gpu: "nvidia-l40s",
      needsCustomRepo: false,
      note: "Early Access. Uses zai-org/GLM-5 by default or paste your own HF repository below."
    },
    "nemotron561": {
      label: "NVIDIA Nemotron 3 Ultra (561B)",
      status: "Early Access",
      gpu: "nvidia-h100",
      needsCustomRepo: true,
      note: "Early Access. Paste your NVIDIA Hugging Face repository ID (org/model) below to deploy."
    },
    "kimik3": {
      label: "Kimi K3 (1T+)",
      status: "Early Access",
      gpu: "nvidia-h100",
      needsCustomRepo: true,
      note: "Early Access. Paste your Moonshot Hugging Face repository ID (org/model) below to deploy."
    }
  };

  var PLAN_META = {
    free: {
      name: "Free",
      netGbp: 0,
      description: "OROCHI Free Tier (Unlimited tokens, 2 concurrent users, key: trial)"
    },
    starter: {
      name: "Starter",
      netGbp: 29,
      description: "OROCHI Starter License (1 Endpoint / Month, unlimited tokens)"
    },
    team: {
      name: "Team",
      netGbp: 99,
      description: "OROCHI Team License (Up to 5 Endpoints / Month, unlimited tokens)"
    }
  };

  var state = {
    hfToken: "",
    hfUser: null,
    hfNamespace: "",
    selectedPreset: "deepseek-v41",
    selectedPlan: "starter",
    endpoints: [],
    activeEndpoint: null,
    consoleEvents: [],
    pollTimer: null,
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

  function nowTime() {
    var d = new Date();
    return [d.getHours(), d.getMinutes(), d.getSeconds()]
      .map(function (n) { return String(n).padStart(2, "0"); })
      .join(":");
  }

  function showAlert(el, message, isError) {
    if (!el) return;
    if (!message) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.hidden = false;
    el.className = "launch-alert " + (isError ? "is-error" : "is-ok");
    el.textContent = message;
  }

  // --------------------------------------------------------------------------
  // Tab Switching
  // --------------------------------------------------------------------------
  function switchTab(tabName) {
    var map = {
      deploy: "deploy",
      billing: "billing",
      invoice: "billing",
      keys: "billing",
      cli: "cli"
    };
    var resolved = map[String(tabName || "").toLowerCase()] || "deploy";
    var tabs = document.querySelectorAll("[data-console-tab]");
    var panels = document.querySelectorAll("[data-console-panel]");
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
    if (tabBtn) {
      var target = tabBtn.getAttribute("data-console-tab");
      switchTab(target);
      try {
        history.replaceState(null, "", "#" + target);
      } catch (_) {}
    }
  });

  // --------------------------------------------------------------------------
  // Hugging Face One-Click API (/api/hf-deploy)
  // --------------------------------------------------------------------------
  function hfCall(payload) {
    if (!state.hfToken) {
      return Promise.reject(new Error("Connect your Hugging Face token first."));
    }
    return fetch("/api/hf-deploy", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-HF-Token": state.hfToken
      },
      body: JSON.stringify(payload)
    }).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok || !data.ok) {
          throw new Error((data && data.error) || "Hugging Face request failed (HTTP " + res.status + ")");
        }
        return data;
      });
    });
  }

  function renderHfConnection() {
    var discEl = byId("hf-connect-disconnected");
    var connEl = byId("hf-connect-connected");
    var userBadge = byId("hf-connected-user");
    var billingBadge = byId("hf-billing-badge");
    var nsSelect = byId("hf-namespace-select");

    if (!state.hfUser) {
      if (discEl) discEl.hidden = false;
      if (connEl) connEl.hidden = true;
      renderEndpointsList();
      return;
    }

    if (discEl) discEl.hidden = true;
    if (connEl) connEl.hidden = false;
    if (userBadge) {
      userBadge.textContent =
        "Connected: " + state.hfUser.username + (state.hfUser.isPro ? " (PRO)" : "");
    }
    if (billingBadge) {
      billingBadge.textContent = state.hfUser.canPay
        ? "GPU billing ready"
        : "Add HF payment method to launch GPU";
    }
    if (nsSelect) {
      var list = state.hfUser.namespaces || [state.hfUser.username];
      nsSelect.innerHTML = list
        .map(function (ns) {
          return '<option value="' + escapeHtml(ns) + '">' + escapeHtml(ns) + "</option>";
        })
        .join("");
      if (state.hfNamespace && list.indexOf(state.hfNamespace) !== -1) {
        nsSelect.value = state.hfNamespace;
      } else {
        state.hfNamespace = list[0] || state.hfUser.username;
        nsSelect.value = state.hfNamespace;
      }
    }
  }

  function statePillClass(st) {
    var s = String(st || "").toLowerCase();
    if (s === "running") return "state-pill is-running";
    if (s === "failed") return "state-pill is-failed";
    return "state-pill";
  }

  function refreshEndpoints() {
    if (!state.hfToken || !state.hfNamespace) return Promise.resolve();
    var countTag = byId("endpoints-count-tag");
    if (countTag) countTag.textContent = "Loading...";
    return hfCall({ action: "list", namespace: state.hfNamespace })
      .then(function (data) {
        state.endpoints = data.endpoints || [];
        renderEndpointsList();
      })
      .catch(function (err) {
        if (countTag) countTag.textContent = "Error";
        var listEl = byId("endpoints-list");
        if (listEl) {
          listEl.innerHTML =
            '<div class="launch-alert is-error">' + escapeHtml(err.message) + "</div>";
        }
      });
  }

  function renderEndpointsList() {
    var listEl = byId("endpoints-list");
    var countTag = byId("endpoints-count-tag");
    if (!listEl) return;

    if (!state.hfUser) {
      if (countTag) countTag.textContent = "Not connected";
      listEl.innerHTML =
        '<div class="empty-state">Connect your Hugging Face token above to list and manage private endpoints.</div>';
      return;
    }

    var eps = state.endpoints || [];
    if (countTag) {
      countTag.textContent = eps.length + (eps.length === 1 ? " endpoint" : " endpoints");
    }
    if (!eps.length) {
      listEl.innerHTML =
        '<div class="empty-state">No endpoints found in namespace <strong>' +
        escapeHtml(state.hfNamespace) +
        "</strong> yet. Launch one above in a single click.</div>";
      return;
    }

    listEl.innerHTML = eps.map(function (ep) {
      var st = String(ep.state || "pending");
      var isPaused = st.toLowerCase() === "paused" || st.toLowerCase() === "scaledtozero";
      var gpuLabel = (ep.instanceSize || "x1") + " " + (ep.instanceType || ep.accelerator || "gpu");
      return (
        '<div class="endpoint-row">' +
          '<div class="endpoint-row-main">' +
            '<div class="endpoint-row-title">' +
              "<span>" + escapeHtml(ep.name) + "</span>" +
              '<span class="' + statePillClass(st) + '">' + escapeHtml(st) + "</span>" +
              (ep.isOrochi ? '<span class="tag tag-strong">OROCHI</span>' : "") +
            "</div>" +
            '<div class="endpoint-row-meta">' +
              escapeHtml(ep.model || "custom") + " / " + escapeHtml(gpuLabel) + (ep.region ? " / " + escapeHtml(ep.region) : "") +
            "</div>" +
            (ep.url ? '<div class="endpoint-row-meta" style="color:var(--ink);">' + escapeHtml(ep.url) + "</div>" : "") +
          "</div>" +
          '<div class="endpoint-row-actions">' +
            '<button type="button" class="copy-btn" data-ep-action="inspect" data-ep-name="' + escapeHtml(ep.name) + '">Logs &amp; Test</button>' +
            (ep.url ? '<button type="button" class="copy-btn" data-copy="' + escapeHtml(ep.url) + '">Copy URL</button>' : "") +
            (isPaused
              ? '<button type="button" class="copy-btn" data-ep-action="resume" data-ep-name="' + escapeHtml(ep.name) + '">Resume</button>'
              : '<button type="button" class="copy-btn" data-ep-action="pause" data-ep-name="' + escapeHtml(ep.name) + '">Pause</button>') +
            '<button type="button" class="copy-btn btn-danger-subtle" data-ep-action="delete" data-ep-name="' + escapeHtml(ep.name) + '">Delete</button>' +
          "</div>" +
        "</div>"
      );
    }).join("");
  }

  // --------------------------------------------------------------------------
  // Pitch-Black Live Provisioning Console Drawer
  // --------------------------------------------------------------------------
  function stopPolling() {
    if (state.pollTimer) {
      window.clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function pushConsoleEvent(msg, tone) {
    state.consoleEvents.push({ time: nowTime(), msg: msg, tone: tone || "" });
    if (state.consoleEvents.length > 40) {
      state.consoleEvents = state.consoleEvents.slice(-40);
    }
  }

  function updateProvisionSteps(epState) {
    var s = String(epState || "pending").toLowerCase();
    var stepEls = document.querySelectorAll("#provision-steps .provision-step");
    var stage = 1;
    if (s === "initializing" || s === "updating") stage = 2;
    else if (s === "running") stage = 4;
    else if (s === "failed") stage = 2;

    for (var i = 0; i < stepEls.length; i++) {
      stepEls[i].classList.remove("is-done", "is-active");
      if (i < stage) stepEls[i].classList.add("is-done");
      else if (i === stage) stepEls[i].classList.add("is-active");
    }
  }

  function renderDrawer(containerLogs) {
    var drawer = byId("provisioning-drawer");
    var ep = state.activeEndpoint;
    if (!drawer || !ep) return;

    drawer.hidden = false;
    var nameEl = byId("drawer-endpoint-name");
    var pillEl = byId("drawer-state-pill");
    var metaEl = byId("drawer-meta-info");
    var urlRow = byId("drawer-url-row");
    var urlCode = byId("drawer-endpoint-url");
    var copyUrlBtn = byId("drawer-copy-url-btn");
    var copyCurlBtn = byId("drawer-copy-curl-btn");
    var logOut = byId("drawer-log-output");

    if (nameEl) nameEl.textContent = state.hfNamespace + "/" + ep.name;
    if (pillEl) {
      pillEl.className = statePillClass(ep.state);
      pillEl.textContent = ep.state || "pending";
    }
    if (metaEl) {
      metaEl.textContent =
        (ep.model || "") + " | 1x " + (ep.instanceType || "gpu") + (ep.region ? " (" + ep.region + ")" : "");
    }

    updateProvisionSteps(ep.state);

    if (urlRow && urlCode) {
      if (ep.url) {
        urlRow.hidden = false;
        urlCode.textContent = ep.url;
        if (copyUrlBtn) copyUrlBtn.setAttribute("data-copy", ep.url);
        var curlCmd =
          "curl -sS " + ep.url + "/v1/chat/completions \\\n" +
          '  -H "Authorization: Bearer $HF_TOKEN" \\\n' +
          '  -H "Content-Type: application/json" \\\n' +
          '  -d \'{"model":"default","messages":[{"role":"user","content":"Hello from OROCHI."}]}\'';
        if (copyCurlBtn) copyCurlBtn.setAttribute("data-copy", curlCmd);
      } else {
        urlRow.hidden = true;
      }
    }

    if (logOut) {
      var html = state.consoleEvents.map(function (ev) {
        var cls = ev.tone === "ok" ? "log-line-ok" : ev.tone === "err" ? "log-line-err" : "";
        return '<div><span class="log-line-time">[' + escapeHtml(ev.time) + ']</span><span class="' + cls + '">' + escapeHtml(ev.msg) + "</span></div>";
      }).join("");

      if (containerLogs && containerLogs.length) {
        html += '<div style="margin-top:10px;padding-top:10px;border-top:1px solid #262626;color:#71717A;">--- Hugging Face Container Logs ---</div>';
        html += containerLogs.map(function (line) {
          return "<div>" + escapeHtml(line) + "</div>";
        }).join("");
      }
      logOut.innerHTML = html;
      logOut.scrollTop = logOut.scrollHeight;
    }
  }

  function pollActiveEndpoint() {
    if (!state.activeEndpoint || !state.hfToken) return;
    var name = state.activeEndpoint.name;
    var prevState = state.activeEndpoint.state;

    Promise.all([
      hfCall({ action: "status", namespace: state.hfNamespace, name: name }),
      hfCall({ action: "logs", namespace: state.hfNamespace, name: name }).catch(function () {
        return { lines: [] };
      })
    ])
      .then(function (results) {
        var stData = results[0];
        var logData = results[1];
        if (stData && stData.endpoint) {
          state.activeEndpoint = stData.endpoint;
          if (stData.endpoint.state !== prevState) {
            var nextS = stData.endpoint.state;
            if (nextS === "running") {
              pushConsoleEvent("Endpoint is live at " + (stData.endpoint.url || "Hugging Face") + ".", "ok");
              refreshEndpoints();
            } else if (nextS === "failed") {
              pushConsoleEvent("Endpoint entered failed state: " + (stData.endpoint.message || "inspect logs"), "err");
              stopPolling();
            } else {
              pushConsoleEvent("State changed to " + nextS + ".");
            }
          }
        }
        renderDrawer((logData && logData.lines) || []);
      })
      .catch(function (err) {
        pushConsoleEvent("Status warning: " + err.message, "err");
        renderDrawer([]);
      });
  }

  function openEndpointDrawer(endpointObj, isNewLaunch) {
    stopPolling();
    state.activeEndpoint = endpointObj;
    state.consoleEvents = [];
    if (isNewLaunch) {
      pushConsoleEvent("Connected to Hugging Face namespace " + state.hfNamespace + ".", "ok");
      pushConsoleEvent("Provisioning 1x " + (endpointObj.instanceType || "GPU") + " in " + (endpointObj.region || "cloud") + "...");
      pushConsoleEvent("Starting endpoint " + endpointObj.name + " with " + (endpointObj.model || "model") + "...");
    } else {
      pushConsoleEvent("Inspecting endpoint " + endpointObj.name + " (" + (endpointObj.state || "unknown") + ").");
    }
    var testRes = byId("endpoint-test-result");
    if (testRes) {
      testRes.hidden = true;
      testRes.textContent = "";
    }
    renderDrawer([]);
    pollActiveEndpoint();
    state.pollTimer = window.setInterval(pollActiveEndpoint, 6000);
  }

  // --------------------------------------------------------------------------
  // Billing Selection + Native Stripe Elements Mount + UK VAT Invoice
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
          '<strong>Free Tier Active Immediately</strong>' +
          '<span class="badge badge-ready">No Card Required</span>' +
        "</div>" +
        '<p class="card-desc">Use license key <code class="inline-code">trial</code> in the Deploy tab to run privately in your Hugging Face account.</p>' +
        '<div><button type="button" class="btn btn-primary btn-sm" data-console-tab="deploy">Go to Deploy</button></div>';
      return;
    }

    if (hasLiveKey) {
      mount.innerHTML =
        '<div class="stripe-mount-header">' +
          '<strong>Embedded Checkout: ' + escapeHtml(meta.name) + " (" + escapeHtml(priceLine) + ")</strong>" +
          '<span class="badge badge-ready">Stripe Live</span>' +
        "</div>" +
        '<div id="stripe-payment-element"></div>';
      return;
    }

    mount.innerHTML =
      '<div class="stripe-mount-header">' +
        '<strong>' + escapeHtml(meta.name) + " Plan · " + escapeHtml(priceLine) + "</strong>" +
        '<div class="stripe-method-pills">' +
          '<span class="tag">Card</span>' +
          '<span class="tag">Apple Pay</span>' +
          '<span class="tag">UK BACS / PO</span>' +
        "</div>" +
      "</div>" +
      '<p class="card-desc">' +
        'Native embedded card and Apple Pay checkout activates automatically in this slot once Stripe keys are connected. ' +
        'Generate an immediate HMRC-compliant UK VAT Tax Invoice below to start today via BACS or corporate PO.' +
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
          '<span class="tag" style="background:#09090B;color:#FFFFFF;border-color:#09090B;">' + escapeHtml(vatBadge) + "</span>" +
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
            '<div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.06em;color:#71717A;margin-bottom:4px;">Bill To</div>' +
            '<strong style="font-size:0.95rem;color:#09090B;">' + escapeHtml(inv.companyName) + "</strong><br />" +
            '<span style="color:#52525B;">' + escapeHtml(inv.billingEmail) + "</span>" +
            (inv.vatNumber ? '<br /><span style="color:#71717A;">VAT / Tax ID: ' + escapeHtml(inv.vatNumber) + "</span>" : "") +
          "</div>" +
          '<div style="text-align:right;">' +
            '<div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.06em;color:#71717A;margin-bottom:4px;">Tax Jurisdiction</div>' +
            '<strong class="mono">' + escapeHtml(inv.country) + "</strong><br />" +
            '<span style="color:#71717A;font-size:0.8rem;">Currency: GBP (£)</span>' +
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
    document.body.classList.add("is-modal-open");
  }

  function closeInvoiceModal() {
    var modal = byId("invoice-print-modal");
    if (!modal || modal.hidden) return;
    modal.hidden = true;
    document.body.classList.remove("is-modal-open");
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

    var presetGrid = byId("model-preset-grid");
    var repoInput = byId("launch-model-repo");
    var gpuSelect = byId("launch-gpu");
    var presetNote = byId("preset-status-note");

    function selectPresetById(rawId) {
      var id = String(rawId || "deepseek-v41").toLowerCase();
      if (id === "deepseek" || id === "deepseek763b") id = "deepseek-v41";
      if (!FRONTIER_PRESETS[id]) id = "deepseek-v41";
      state.selectedPreset = id;

      if (presetGrid) {
        var all = presetGrid.querySelectorAll("[data-preset-id]");
        for (var i = 0; i < all.length; i++) {
          all[i].classList.toggle("is-selected", all[i].getAttribute("data-preset-id") === id);
        }
      }

      var meta = FRONTIER_PRESETS[id];
      if (gpuSelect && meta.gpu) gpuSelect.value = meta.gpu;
      if (repoInput) {
        repoInput.value = "";
        repoInput.placeholder = meta.needsCustomRepo
          ? "Enter Hugging Face repository ID (org/model)"
          : "Leave blank to use preset, or paste custom org/model";
      }
      if (presetNote) {
        presetNote.textContent = meta.note;
      }
    }

    var params = new URLSearchParams(window.location.search);
    var queryModel = params.get("model");
    var queryPlan = params.get("plan");
    selectPresetById(queryModel || "deepseek-v41");
    if (queryPlan && PLAN_META[queryPlan.toLowerCase()]) {
      selectBillingPlan(queryPlan.toLowerCase());
      switchTab("billing");
    }

    if (presetGrid) {
      presetGrid.addEventListener("click", function (event) {
        var opt = event.target.closest("[data-preset-id]");
        if (!opt) return;
        selectPresetById(opt.getAttribute("data-preset-id"));
      });
    }

    var billingGrid = byId("billing-plan-grid");
    if (billingGrid) {
      billingGrid.addEventListener("click", function (event) {
        var card = event.target.closest("[data-billing-plan]");
        if (!card) return;
        selectBillingPlan(card.getAttribute("data-billing-plan"));
      });
    }

    var connectForm = byId("hf-connect-form");
    if (connectForm) {
      connectForm.addEventListener("submit", function (event) {
        event.preventDefault();
        var tokenInput = byId("hf-token-input");
        var btn = byId("hf-connect-btn");
        var errBox = byId("hf-connect-error");
        var token = tokenInput ? tokenInput.value.trim() : "";
        if (!token) return;

        showAlert(errBox, "", false);
        state.hfToken = token;
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Verifying...";
        }

        hfCall({ action: "whoami" })
          .then(function (user) {
            state.hfUser = user;
            state.hfNamespace = (user.namespaces && user.namespaces[0]) || user.username;
            if (tokenInput) tokenInput.value = "";
            renderHfConnection();
            return refreshEndpoints();
          })
          .catch(function (err) {
            state.hfToken = "";
            state.hfUser = null;
            showAlert(errBox, err.message, true);
          })
          .finally(function () {
            if (btn) {
              btn.disabled = false;
              btn.textContent = "Connect";
            }
          });
      });
    }

    var nsSelect = byId("hf-namespace-select");
    if (nsSelect) {
      nsSelect.addEventListener("change", function () {
        state.hfNamespace = nsSelect.value;
        refreshEndpoints();
      });
    }

    if (byId("hf-refresh-btn")) byId("hf-refresh-btn").addEventListener("click", refreshEndpoints);

    if (byId("hf-disconnect-btn")) {
      byId("hf-disconnect-btn").addEventListener("click", function () {
        stopPolling();
        state.hfToken = "";
        state.hfUser = null;
        state.hfNamespace = "";
        state.endpoints = [];
        state.activeEndpoint = null;
        if (byId("provisioning-drawer")) byId("provisioning-drawer").hidden = true;
        renderHfConnection();
      });
    }

    var launchForm = byId("hf-launch-form");
    if (launchForm) {
      launchForm.addEventListener("submit", function (event) {
        event.preventDefault();
        var fb = byId("launch-feedback");
        var btn = byId("launch-submit-btn");
        showAlert(fb, "", false);

        if (!state.hfToken || !state.hfNamespace) {
          showAlert(fb, "Connect your Hugging Face token in step 1 first.", true);
          if (byId("hf-token-input")) byId("hf-token-input").focus();
          return;
        }

        var presetMeta = FRONTIER_PRESETS[state.selectedPreset] || FRONTIER_PRESETS["deepseek-v41"];
        var model = (byId("launch-model-repo").value || "").trim();
        if (presetMeta.needsCustomRepo && !model) {
          showAlert(fb, "Enter the Hugging Face repository ID (org/model) for " + presetMeta.label + " to deploy.", true);
          if (repoInput) repoInput.focus();
          return;
        }

        var instanceType = byId("launch-gpu").value;
        var region = byId("launch-region").value;
        var licenseKey = (byId("launch-license-key").value || "trial").trim() || "trial";
        var scaleToZeroTimeout = parseInt(byId("launch-scale-zero").value, 10);

        if (btn) {
          btn.disabled = true;
          btn.textContent = "Launching...";
        }

        hfCall({
          action: "deploy",
          namespace: state.hfNamespace,
          preset: state.selectedPreset,
          model: model,
          instanceType: instanceType,
          region: region,
          scaleToZeroTimeout: isNaN(scaleToZeroTimeout) ? 15 : scaleToZeroTimeout,
          licenseKey: licenseKey
        })
          .then(function (data) {
            showAlert(fb, "Endpoint " + data.endpoint.name + " accepted by Hugging Face.", false);
            openEndpointDrawer(data.endpoint, true);
            refreshEndpoints();
          })
          .catch(function (err) {
            showAlert(fb, err.message, true);
          })
          .finally(function () {
            if (btn) {
              btn.disabled = false;
              btn.textContent = "Launch in 1 Click";
            }
          });
      });
    }

    if (byId("drawer-refresh-btn")) byId("drawer-refresh-btn").addEventListener("click", pollActiveEndpoint);
    if (byId("drawer-close-btn")) {
      byId("drawer-close-btn").addEventListener("click", function () {
        stopPolling();
        if (byId("provisioning-drawer")) byId("provisioning-drawer").hidden = true;
      });
    }

    var testForm = byId("endpoint-test-form");
    if (testForm) {
      testForm.addEventListener("submit", function (event) {
        event.preventDefault();
        var resBox = byId("endpoint-test-result");
        var btn = byId("endpoint-test-btn");
        var promptEl = byId("endpoint-test-prompt");
        if (!state.activeEndpoint || !state.activeEndpoint.url) {
          if (resBox) {
            resBox.hidden = false;
            resBox.textContent = "Wait until endpoint status changes to running.";
          }
          return;
        }
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Testing...";
        }
        hfCall({
          action: "test",
          endpointUrl: state.activeEndpoint.url,
          prompt: (promptEl && promptEl.value.trim()) || "Confirm this private endpoint is online."
        })
          .then(function (data) {
            if (resBox) {
              resBox.hidden = false;
              resBox.innerHTML =
                escapeHtml(data.reply || "(Empty reply)") +
                '<div class="endpoint-test-meta">Verified live response in ' +
                escapeHtml(String(data.latencyMs || 0)) +
                " ms</div>";
            }
          })
          .catch(function (err) {
            if (resBox) {
              resBox.hidden = false;
              resBox.innerHTML = '<span class="log-line-err">' + escapeHtml(err.message) + "</span>";
            }
          })
          .finally(function () {
            if (btn) {
              btn.disabled = false;
              btn.textContent = "Test Live Endpoint";
            }
          });
      });
    }

    var epList = byId("endpoints-list");
    if (epList) {
      epList.addEventListener("click", function (event) {
        var btn = event.target.closest("[data-ep-action]");
        if (!btn) return;
        var act = btn.getAttribute("data-ep-action");
        var name = btn.getAttribute("data-ep-name");
        var ep = (state.endpoints || []).find(function (item) { return item.name === name; });
        if (!ep) return;

        if (act === "inspect") {
          openEndpointDrawer(ep, false);
          return;
        }
        if (act === "delete" && !btn.getAttribute("data-confirmed")) {
          btn.setAttribute("data-confirmed", "1");
          btn.textContent = "Confirm Delete";
          window.setTimeout(function () {
            if (btn) {
              btn.removeAttribute("data-confirmed");
              btn.textContent = "Delete";
            }
          }, 4000);
          return;
        }

        btn.disabled = true;
        hfCall({ action: act, namespace: state.hfNamespace, name: name })
          .then(function () {
            if (act === "delete" && state.activeEndpoint && state.activeEndpoint.name === name) {
              stopPolling();
              if (byId("provisioning-drawer")) byId("provisioning-drawer").hidden = true;
            }
            return refreshEndpoints();
          })
          .catch(function (err) {
            btn.disabled = false;
            showAlert(byId("launch-feedback"), err.message, true);
          });
      });
    }

    if (byId("bill-plan")) {
      byId("bill-plan").addEventListener("change", function () {
        selectBillingPlan(byId("bill-plan").value);
      });
    }
    if (byId("bill-country")) byId("bill-country").addEventListener("change", updateVatPreview);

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

    document.addEventListener("click", function (event) {
      var viewBtn = event.target.closest("[data-view-invoice]");
      if (viewBtn) {
        var idx = parseInt(viewBtn.getAttribute("data-view-invoice"), 10);
        if (!isNaN(idx) && state.invoices[idx]) openInvoiceModal(state.invoices[idx]);
        return;
      }
      if (event.target.closest("[data-close-invoice]")) closeInvoiceModal();
    });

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
