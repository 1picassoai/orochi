(function () {
  "use strict";

  var PLAN_META = {
    free: {
      name: "Free Tier",
      netGbp: 0,
      allowance: "1 endpoint, up to 2 concurrent users"
    },
    founding_starter: {
      name: "Founding Starter",
      netGbp: 29,
      allowance: "1 production endpoint, up to 16 concurrent users"
    },
    founding_team: {
      name: "Founding Team",
      netGbp: 99,
      allowance: "Up to 5 production endpoints, up to 32 concurrent users / GPU"
    }
  };

  var state = {
    principal: null,
    account: null,
    invoices: [],
    billingPortalUrl: "",
    hfToken: "",
    hfUser: null,
    hfNamespace: "",
    endpoints: [],
    activeEndpoint: null,
    consoleEvents: [],
    pollTimer: null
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
  // Tab Navigation
  // --------------------------------------------------------------------------
  function switchTab(tabName) {
    var tabs = document.querySelectorAll("[data-console-tab]");
    var panels = document.querySelectorAll("[data-console-panel]");
    for (var i = 0; i < tabs.length; i++) {
      var active = tabs[i].getAttribute("data-console-tab") === tabName;
      tabs[i].classList.toggle("is-active", active);
      tabs[i].setAttribute("aria-selected", active ? "true" : "false");
    }
    for (var j = 0; j < panels.length; j++) {
      panels[j].hidden = panels[j].getAttribute("data-console-panel") !== tabName;
    }
  }

  document.addEventListener("click", function (event) {
    var tabBtn = event.target.closest("[data-console-tab]");
    if (tabBtn) {
      switchTab(tabBtn.getAttribute("data-console-tab"));
      return;
    }
    var switchTrigger = event.target.closest("[data-switch-tab]");
    if (switchTrigger) {
      switchTab(switchTrigger.getAttribute("data-switch-tab"));
    }
  });

  // --------------------------------------------------------------------------
  // Portal API (/api/portal)
  // --------------------------------------------------------------------------
  function portalRequest(method, payload) {
    var opts = {
      method: method || "GET",
      credentials: "same-origin",
      headers: { Accept: "application/json" }
    };
    if (payload !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(payload);
    }
    return fetch("/api/portal", opts).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok) {
          throw new Error((data && data.error) || "Request failed (HTTP " + res.status + ")");
        }
        return data;
      });
    });
  }

  function renderAccountState() {
    var acc = state.account || {
      plan: "free",
      licenseKey: "trial",
      licenseStatus: "active",
      companyName: "",
      billingEmail: "",
      vatNumber: "",
      country: "GB"
    };
    var meta = PLAN_META[acc.plan] || PLAN_META.free;

    var greeting = byId("ws-greeting");
    var identity = byId("ws-identity");
    var planBadge = byId("ws-plan-badge");
    var keyStatus = byId("ws-key-status");
    var summaryKey = byId("launch-summary-key");

    var displayUser = (state.principal && (state.principal.userDetails || state.principal.userId)) || "Member";
    var provider = (state.principal && state.principal.identityProvider) || "";
    var providerLabel = provider ? provider.charAt(0).toUpperCase() + provider.slice(1) : "Account";

    if (greeting) {
      var shortName = displayUser.split("@")[0];
      greeting.textContent = "Welcome back, " + shortName;
    }
    if (identity) {
      identity.textContent = displayUser + " (" + providerLabel + ")";
    }
    if (planBadge) {
      planBadge.textContent = meta.name;
    }
    if (keyStatus) {
      keyStatus.textContent =
        acc.licenseKey && acc.licenseKey !== "trial"
          ? "Key active: " + acc.licenseKey.slice(0, 14) + "..."
          : "Key ready: trial";
    }
    if (summaryKey) {
      summaryKey.textContent =
        acc.licenseKey && acc.licenseKey !== "trial"
          ? acc.licenseKey.slice(0, 16) + "..."
          : "trial (" + meta.name + ")";
    }

    // License Keys tab
    var keysPlanPill = byId("keys-plan-pill");
    var keysStatusLabel = byId("keys-status-label");
    var keyCodeEl = byId("active-license-key-code");
    var copyKeyBtn = byId("copy-active-key-btn");
    var keysAllowance = byId("keys-allowance");

    if (keysPlanPill) keysPlanPill.textContent = meta.name;
    if (keysStatusLabel) {
      keysStatusLabel.textContent =
        acc.licenseStatus === "pending_invoice" && acc.licenseKey === "trial"
          ? "Trial active while invoice settles"
          : "Active immediately";
    }
    if (keyCodeEl) keyCodeEl.textContent = acc.licenseKey || "trial";
    if (copyKeyBtn) copyKeyBtn.setAttribute("data-copy", acc.licenseKey || "trial");
    if (keysAllowance) keysAllowance.textContent = meta.allowance;

    var planButtons = document.querySelectorAll("[data-select-plan]");
    for (var i = 0; i < planButtons.length; i++) {
      var pId = planButtons[i].getAttribute("data-select-plan");
      if (pId === acc.plan) {
        planButtons[i].textContent = "Current Plan";
        planButtons[i].disabled = true;
      } else {
        planButtons[i].disabled = false;
        planButtons[i].textContent =
          pId === "free"
            ? "Use Free Tier"
            : pId === "founding_starter"
              ? "Select Founding Starter"
              : "Select Founding Team";
      }
    }

    // Billing Profile form values
    var billCompany = byId("bill-company");
    var billEmail = byId("bill-email");
    var billCountry = byId("bill-country");
    var billVat = byId("bill-vat");
    var billPlan = byId("bill-plan");
    var portalLink = byId("external-billing-portal-btn");

    if (billCompany && document.activeElement !== billCompany) billCompany.value = acc.companyName || "";
    if (billEmail && document.activeElement !== billEmail) billEmail.value = acc.billingEmail || "";
    if (billCountry && document.activeElement !== billCountry) {
      billCountry.value = acc.country || "GB";
      if (!billCountry.value) billCountry.value = "XX";
    }
    if (billVat && document.activeElement !== billVat) billVat.value = acc.vatNumber || "";
    if (billPlan && (acc.plan === "founding_starter" || acc.plan === "founding_team")) {
      billPlan.value = acc.plan;
    }
    if (portalLink) {
      if (state.billingPortalUrl) {
        portalLink.href = state.billingPortalUrl;
        portalLink.hidden = false;
      } else {
        portalLink.hidden = true;
      }
    }

    updateVatPreview();
    renderInvoicesTable();
  }

  function updateVatPreview() {
    var planEl = byId("bill-plan");
    var countryEl = byId("bill-country");
    var planId = (planEl && planEl.value) || "founding_starter";
    var country = (countryEl && countryEl.value) || "GB";
    var net = planId === "founding_team" ? 99 : 29;
    var isUk = country === "GB";
    var vat = isUk ? net * 0.2 : 0;
    var total = net + vat;

    var netEl = byId("vat-preview-net");
    var labelEl = byId("vat-preview-label");
    var taxEl = byId("vat-preview-tax");
    var totalEl = byId("vat-preview-total");

    if (netEl) netEl.textContent = fmtGbp(net);
    if (labelEl) labelEl.textContent = isUk ? "UK VAT (20%)" : "Non-UK B2B Reverse Charge (0%)";
    if (taxEl) taxEl.textContent = fmtGbp(vat);
    if (totalEl) totalEl.textContent = fmtGbp(total);
  }

  function renderInvoicesTable() {
    var wrap = byId("invoices-table-wrap");
    var countTag = byId("invoices-count-tag");
    var list = state.invoices || [];
    if (countTag) {
      countTag.textContent = list.length + (list.length === 1 ? " invoice" : " invoices");
    }
    if (!wrap) return;
    if (!list.length) {
      wrap.innerHTML =
        '<div class="empty-state">' +
          'No invoices issued yet. Complete your billing profile above and click <strong>Issue Official UK Tax Invoice</strong> to generate your first HMRC-compliant invoice.' +
        '</div>';
      return;
    }

    var rows = list.map(function (inv, idx) {
      return (
        '<tr>' +
          '<td class="mono" style="color:var(--ink);font-weight:500;">' + escapeHtml(inv.invoiceNo) + '</td>' +
          '<td>' + escapeHtml(fmtDate(inv.issuedAt)) + '</td>' +
          '<td>' + escapeHtml(inv.planName || inv.plan) + '</td>' +
          '<td class="num">' + escapeHtml(fmtGbp(inv.netGbp)) + '</td>' +
          '<td class="num">' + escapeHtml(fmtGbp(inv.vatGbp)) + '</td>' +
          '<td class="num val-savings">' + escapeHtml(fmtGbp(inv.totalGbp)) + '</td>' +
          '<td><span class="tag">' + escapeHtml(inv.status || "issued") + '</span></td>' +
          '<td class="num"><button type="button" class="copy-btn" data-view-invoice="' + idx + '">View / Print PDF</button></td>' +
        '</tr>'
      );
    }).join("");

    wrap.innerHTML =
      '<table class="data-table">' +
        '<thead><tr>' +
          '<th>Invoice No.</th>' +
          '<th>Issued</th>' +
          '<th>Plan</th>' +
          '<th class="num">Net</th>' +
          '<th class="num">VAT</th>' +
          '<th class="num">Total</th>' +
          '<th>Status</th>' +
          '<th class="num">Document</th>' +
        '</tr></thead>' +
        '<tbody>' + rows + '</tbody>' +
      '</table>';
  }

  function openInvoiceModal(inv) {
    var modal = byId("invoice-print-modal");
    var container = byId("invoice-sheet-container");
    if (!modal || !container || !inv) return;

    var isUk = inv.country === "GB";
    var vatBadge = isUk
      ? "UK VAT Registered (20% VAT shown separately)"
      : "0% Non-UK B2B Reverse Charge";

    container.innerHTML =
      '<div class="invoice-sheet" style="border:none;border-radius:0;box-shadow:none;">' +
        '<div class="invoice-topbar">' +
          '<span><strong>TAX INVOICE</strong> / Official Corporate Document</span>' +
          '<span class="tag tag-savings">' + escapeHtml(vatBadge) + '</span>' +
        '</div>' +
        '<div class="invoice-body">' +
          '<div class="invoice-header">' +
            '<div>' +
              '<div class="invoice-issuer">Dataverse Consulting Limited</div>' +
              '<div class="invoice-address">' +
                '26 Platters Close, Ipswich, IP3 0SG, United Kingdom<br />' +
                'Company No. <code class="inline-code">15742967</code> / UK ICO Ref <code class="inline-code">C2123737</code><br />' +
                'Registered in England &amp; Wales / UK VAT Registered<br />' +
                'Billing Desk: <code class="inline-code">vinn.joseph@Juvina.onmicrosoft.com</code>' +
              '</div>' +
            '</div>' +
            '<div class="invoice-meta">' +
              '<div class="invoice-meta-row"><span>Invoice No.</span><strong>' + escapeHtml(inv.invoiceNo) + '</strong></div>' +
              '<div class="invoice-meta-row"><span>Issue Date</span><strong>' + escapeHtml(fmtDate(inv.issuedAt)) + '</strong></div>' +
              '<div class="invoice-meta-row"><span>Payment Due</span><strong class="nowrap">' + escapeHtml(fmtDate(inv.dueAt)) + '</strong></div>' +
              '<div class="invoice-meta-row"><span>Terms</span><strong>Net 14 Days</strong></div>' +
              (inv.poReference
                ? '<div class="invoice-meta-row"><span>PO Reference</span><strong>' + escapeHtml(inv.poReference) + '</strong></div>'
                : '') +
              '<div class="invoice-meta-row"><span>Status</span><strong>' + escapeHtml(String(inv.status || "issued").toUpperCase()) + '</strong></div>' +
            '</div>' +
          '</div>' +

          '<div style="margin-bottom:22px;padding:16px 18px;border-radius:10px;background:var(--surface-2);border:1px solid var(--border);display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;font-size:0.88rem;">' +
            '<div>' +
              '<div class="kv-label" style="margin-bottom:4px;">Bill To</div>' +
              '<strong style="color:var(--ink);font-size:0.98rem;">' + escapeHtml(inv.companyName) + '</strong><br />' +
              '<span style="color:var(--ink-secondary);">' + escapeHtml(inv.billingEmail) + '</span>' +
              (inv.vatNumber ? '<br /><span style="color:var(--ink-muted);">VAT / Tax ID: ' + escapeHtml(inv.vatNumber) + '</span>' : '') +
            '</div>' +
            '<div style="text-align:right;">' +
              '<div class="kv-label" style="margin-bottom:4px;">Tax Jurisdiction</div>' +
              '<strong class="mono" style="color:var(--ink);">' + escapeHtml(inv.country) + '</strong><br />' +
              '<span style="color:var(--ink-muted);font-size:0.8rem;">Currency: GBP (£)</span>' +
            '</div>' +
          '</div>' +

          '<div class="table-scroll">' +
            '<table class="data-table">' +
              '<thead><tr>' +
                '<th>Description</th>' +
                '<th class="num">Qty</th>' +
                '<th class="num">Net</th>' +
                '<th class="num">VAT</th>' +
                '<th class="num">Total</th>' +
              '</tr></thead>' +
              '<tbody><tr class="is-highlight">' +
                '<td>' +
                  escapeHtml(inv.planName || "OROCHI-Serve License") +
                  '<span class="invoice-item-sub">' + escapeHtml(inv.description || "Private single-GPU container license for Hugging Face Inference Endpoints, unlimited tokens, offline license verification.") + '</span>' +
                '</td>' +
                '<td class="num">1</td>' +
                '<td class="num">' + escapeHtml(fmtGbp(inv.netGbp)) + '</td>' +
                '<td class="num">' + escapeHtml(fmtGbp(inv.vatGbp)) + '</td>' +
                '<td class="num val-savings">' + escapeHtml(fmtGbp(inv.totalGbp)) + '</td>' +
              '</tr></tbody>' +
            '</table>' +
          '</div>' +

          '<div class="invoice-footer-grid">' +
            '<div class="invoice-notes">' +
              '<div class="invoice-reverse"><strong>Tax Note:</strong> ' + escapeHtml(inv.vatNote || vatBadge) + '</div>' +
              '<div>Payment accepted via UK BACS / Faster Payments, International SWIFT/IBAN, or corporate PO. Reference <strong>' + escapeHtml(inv.invoiceNo) + '</strong> on remittance.</div>' +
            '</div>' +
            '<div class="invoice-totals">' +
              '<div class="invoice-total-row"><span>Net Subtotal</span><span>' + escapeHtml(fmtGbp(inv.netGbp)) + '</span></div>' +
              '<div class="invoice-total-row"><span>' + (isUk ? 'UK VAT (20%)' : 'VAT (0%)') + '</span><span>' + escapeHtml(fmtGbp(inv.vatGbp)) + '</span></div>' +
              '<div class="invoice-total-row is-total"><span>Total Due</span><span>' + escapeHtml(fmtGbp(inv.totalGbp)) + '</span></div>' +
            '</div>' +
          '</div>' +
        '</div>' +
      '</div>';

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
  // Hugging Face One-Click API (/api/hf-deploy)
  // --------------------------------------------------------------------------
  function hfCall(payload) {
    if (!state.hfToken) {
      return Promise.reject(new Error("Connect your Hugging Face token first."));
    }
    return fetch("/api/hf-deploy", {
      method: "POST",
      credentials: "same-origin",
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
          return '<option value="' + escapeHtml(ns) + '">' + escapeHtml(ns) + '</option>';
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
            '<div class="launch-alert is-error">' + escapeHtml(err.message) + '</div>';
        }
      });
  }

  function statePillClass(st) {
    var s = String(st || "").toLowerCase();
    if (s === "running") return "state-pill is-running";
    if (s === "failed") return "state-pill is-failed";
    return "state-pill";
  }

  function renderEndpointsList() {
    var listEl = byId("endpoints-list");
    var countTag = byId("endpoints-count-tag");
    if (!listEl) return;

    if (!state.hfUser) {
      if (countTag) countTag.textContent = "Not connected";
      listEl.innerHTML =
        '<div class="empty-state">Connect your Hugging Face token above to view and manage your live endpoints.</div>';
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
        '</strong> yet. Use the 1-Click Launch card above to deploy your first endpoint.</div>';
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
              '<span>' + escapeHtml(ep.name) + '</span>' +
              '<span class="' + statePillClass(st) + '">' + escapeHtml(st) + '</span>' +
              (ep.isOrochi ? '<span class="tag tag-savings">OROCHI</span>' : '') +
            '</div>' +
            '<div class="endpoint-row-meta">' +
              escapeHtml(ep.model || "custom") + ' / ' + escapeHtml(gpuLabel) + (ep.region ? ' / ' + escapeHtml(ep.region) : '') +
            '</div>' +
            (ep.url
              ? '<div class="endpoint-row-meta" style="color:var(--savings);">' + escapeHtml(ep.url) + '</div>'
              : '') +
          '</div>' +
          '<div class="endpoint-row-actions">' +
            '<button type="button" class="copy-btn" data-ep-action="inspect" data-ep-name="' + escapeHtml(ep.name) + '">Logs &amp; Test</button>' +
            (ep.url
              ? '<button type="button" class="copy-btn" data-copy="' + escapeHtml(ep.url) + '">Copy URL</button>'
              : '') +
            (isPaused
              ? '<button type="button" class="copy-btn" data-ep-action="resume" data-ep-name="' + escapeHtml(ep.name) + '">Resume</button>'
              : '<button type="button" class="copy-btn" data-ep-action="pause" data-ep-name="' + escapeHtml(ep.name) + '">Pause</button>') +
            '<button type="button" class="copy-btn btn-danger-subtle" data-ep-action="delete" data-ep-name="' + escapeHtml(ep.name) + '">Delete</button>' +
          '</div>' +
        '</div>'
      );
    }).join("");
  }

  // --------------------------------------------------------------------------
  // Live Provisioning Console Drawer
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
    if (s === "pending") stage = 1;
    else if (s === "initializing" || s === "updating") stage = 2;
    else if (s === "running") stage = 4;
    else if (s === "failed") stage = 2;

    for (var i = 0; i < stepEls.length; i++) {
      stepEls[i].classList.remove("is-done", "is-active");
      if (i < stage) {
        stepEls[i].classList.add("is-done");
      } else if (i === stage) {
        stepEls[i].classList.add("is-active");
      }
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
        (ep.model || "") + "  |  1x " + (ep.instanceType || "gpu") + (ep.region ? " (" + ep.region + ")" : "");
    }

    updateProvisionSteps(ep.state);

    if (urlRow && urlCode) {
      if (ep.url) {
        urlRow.hidden = false;
        urlCode.textContent = ep.url;
        if (copyUrlBtn) copyUrlBtn.setAttribute("data-copy", ep.url);
        var curlCmd =
          'curl -sS ' + ep.url + '/v1/chat/completions \\\n' +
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
        return '<div><span class="log-line-time">[' + escapeHtml(ev.time) + ']</span><span class="' + cls + '">' + escapeHtml(ev.msg) + '</span></div>';
      }).join("");

      if (containerLogs && containerLogs.length) {
        html += '<div style="margin-top:10px;padding-top:10px;border-top:1px solid #2A2723;color:#8C867C;">--- Hugging Face Container Logs ---</div>';
        html += containerLogs.map(function (line) {
          return '<div>' + escapeHtml(line) + '</div>';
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
              pushConsoleEvent("Endpoint entered failed state: " + (stData.endpoint.message || "inspect logs below"), "err");
              stopPolling();
            } else {
              pushConsoleEvent("State changed to " + nextS + ".");
            }
          }
        }
        renderDrawer((logData && logData.lines) || []);
      })
      .catch(function (err) {
        pushConsoleEvent("Status check warning: " + err.message, "err");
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
      pushConsoleEvent("Inspecting live endpoint " + endpointObj.name + " (" + (endpointObj.state || "unknown") + ").");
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
  // Event Bindings
  // --------------------------------------------------------------------------
  function bindEvents() {
    // Model preset cards
    var presetGrid = byId("model-preset-grid");
    var repoInput = byId("launch-model-repo");
    var gpuSelect = byId("launch-gpu");
    if (presetGrid) {
      presetGrid.addEventListener("click", function (event) {
        var opt = event.target.closest("[data-model-repo]");
        if (!opt) return;
        var all = presetGrid.querySelectorAll("[data-model-repo]");
        for (var i = 0; i < all.length; i++) all[i].classList.remove("is-selected");
        opt.classList.add("is-selected");
        var repo = opt.getAttribute("data-model-repo");
        var recGpu = opt.getAttribute("data-rec-gpu");
        if (repoInput && repo) repoInput.value = repo;
        if (gpuSelect && recGpu) gpuSelect.value = recGpu;
      });
    }

    // HF Connect form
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
              btn.textContent = "Connect Account";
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

    var refreshBtn = byId("hf-refresh-btn");
    if (refreshBtn) {
      refreshBtn.addEventListener("click", function () {
        refreshEndpoints();
      });
    }

    var disconnectBtn = byId("hf-disconnect-btn");
    if (disconnectBtn) {
      disconnectBtn.addEventListener("click", function () {
        stopPolling();
        state.hfToken = "";
        state.hfUser = null;
        state.hfNamespace = "";
        state.endpoints = [];
        state.activeEndpoint = null;
        var drawer = byId("provisioning-drawer");
        if (drawer) drawer.hidden = true;
        renderHfConnection();
      });
    }

    // One-Click Launch form
    var launchForm = byId("hf-launch-form");
    if (launchForm) {
      launchForm.addEventListener("submit", function (event) {
        event.preventDefault();
        var fb = byId("launch-feedback");
        var btn = byId("launch-submit-btn");
        showAlert(fb, "", false);

        if (!state.hfToken || !state.hfNamespace) {
          showAlert(fb, "Connect your Hugging Face token in step 1 before launching an endpoint.", true);
          var tokenInput = byId("hf-token-input");
          if (tokenInput) tokenInput.focus();
          return;
        }

        var model = (byId("launch-model-repo").value || "").trim();
        var instanceType = byId("launch-gpu").value;
        var region = byId("launch-region").value;
        var name = (byId("launch-name").value || "").trim();
        var scaleToZeroTimeout = parseInt(byId("launch-scale-zero").value, 10);
        var licenseKey = (state.account && state.account.licenseKey) || "trial";

        if (btn) {
          btn.disabled = true;
          btn.textContent = "Launching Endpoint...";
        }

        hfCall({
          action: "deploy",
          namespace: state.hfNamespace,
          name: name,
          model: model,
          instanceType: instanceType,
          region: region,
          scaleToZeroTimeout: isNaN(scaleToZeroTimeout) ? 15 : scaleToZeroTimeout,
          licenseKey: licenseKey
        })
          .then(function (data) {
            showAlert(
              fb,
              "Endpoint " + data.endpoint.name + " accepted by Hugging Face. Live status and container logs are streaming below.",
              false
            );
            openEndpointDrawer(data.endpoint, true);
            refreshEndpoints();
          })
          .catch(function (err) {
            showAlert(fb, err.message, true);
          })
          .finally(function () {
            if (btn) {
              btn.disabled = false;
              btn.textContent = "Launch Endpoint in 1 Click";
            }
          });
      });
    }

    // Drawer controls
    var drawerRefresh = byId("drawer-refresh-btn");
    if (drawerRefresh) drawerRefresh.addEventListener("click", pollActiveEndpoint);

    var drawerClose = byId("drawer-close-btn");
    if (drawerClose) {
      drawerClose.addEventListener("click", function () {
        stopPolling();
        var drawer = byId("provisioning-drawer");
        if (drawer) drawer.hidden = true;
      });
    }

    // Test Live Endpoint form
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
            resBox.textContent = "Endpoint URL is not ready yet. Wait until status changes to running.";
          }
          return;
        }
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Testing...";
        }
        if (resBox) {
          resBox.hidden = false;
          resBox.textContent = "Sending test prompt to " + state.activeEndpoint.url + "...";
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
                ' ms</div>';
            }
          })
          .catch(function (err) {
            if (resBox) {
              resBox.hidden = false;
              resBox.innerHTML = '<span class="log-line-err">' + escapeHtml(err.message) + '</span>';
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

    // Active endpoints row actions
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
        if (act === "delete") {
          if (!btn.getAttribute("data-confirmed")) {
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
        }

        btn.disabled = true;
        hfCall({ action: act, namespace: state.hfNamespace, name: name })
          .then(function () {
            if (act === "delete" && state.activeEndpoint && state.activeEndpoint.name === name) {
              stopPolling();
              var drawer = byId("provisioning-drawer");
              if (drawer) drawer.hidden = true;
            }
            return refreshEndpoints();
          })
          .catch(function (err) {
            btn.disabled = false;
            var fb = byId("launch-feedback");
            showAlert(fb, err.message, true);
          });
      });
    }

    // Plan switch buttons in License Keys tab
    document.addEventListener("click", function (event) {
      var planBtn = event.target.closest("[data-select-plan]");
      if (!planBtn) return;
      var nextPlan = planBtn.getAttribute("data-select-plan");
      planBtn.disabled = true;
      planBtn.textContent = "Updating...";
      portalRequest("POST", { action: "switch_plan", plan: nextPlan })
        .then(function (data) {
          state.account = data.account;
          state.invoices = data.invoices || state.invoices;
          renderAccountState();
          if (nextPlan !== "free") {
            switchTab("billing");
            showAlert(
              byId("billing-feedback"),
              "Plan updated to " + (PLAN_META[nextPlan] ? PLAN_META[nextPlan].name : nextPlan) + ". Complete your company details below to issue your official UK VAT invoice.",
              false
            );
          }
        })
        .catch(function (err) {
          renderAccountState();
          showAlert(byId("billing-feedback"), err.message, true);
        });
    });

    // Billing VAT preview live update
    var billPlan = byId("bill-plan");
    var billCountry = byId("bill-country");
    if (billPlan) billPlan.addEventListener("change", updateVatPreview);
    if (billCountry) billCountry.addEventListener("change", updateVatPreview);

    // Save Billing Profile
    var billingForm = byId("billing-profile-form");
    if (billingForm) {
      billingForm.addEventListener("submit", function (event) {
        event.preventDefault();
        var btn = byId("save-profile-btn");
        var fb = byId("billing-feedback");
        showAlert(fb, "", false);
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Saving...";
        }
        portalRequest("POST", {
          action: "save_profile",
          companyName: byId("bill-company").value.trim(),
          billingEmail: byId("bill-email").value.trim(),
          country: byId("bill-country").value,
          vatNumber: byId("bill-vat").value.trim(),
          plan: byId("bill-plan").value
        })
          .then(function (data) {
            state.account = data.account;
            state.invoices = data.invoices || state.invoices;
            renderAccountState();
            showAlert(fb, "Billing profile saved to your account.", false);
          })
          .catch(function (err) {
            showAlert(fb, err.message, true);
          })
          .finally(function () {
            if (btn) {
              btn.disabled = false;
              btn.textContent = "Save Billing Profile";
            }
          });
      });
    }

    // Issue Official UK Tax Invoice
    var issueBtn = byId("issue-invoice-btn");
    if (issueBtn) {
      issueBtn.addEventListener("click", function () {
        var fb = byId("billing-feedback");
        showAlert(fb, "", false);
        var companyName = byId("bill-company").value.trim();
        var billingEmail = byId("bill-email").value.trim();
        if (!companyName || !billingEmail) {
          showAlert(fb, "Enter your company name and billing email first.", true);
          return;
        }
        issueBtn.disabled = true;
        issueBtn.textContent = "Issuing Invoice...";
        portalRequest("POST", {
          action: "issue_invoice",
          companyName: companyName,
          billingEmail: billingEmail,
          country: byId("bill-country").value,
          vatNumber: byId("bill-vat").value.trim(),
          plan: byId("bill-plan").value,
          poReference: byId("bill-po").value.trim()
        })
          .then(function (data) {
            state.account = data.account;
            state.invoices = data.invoices || [];
            renderAccountState();
            showAlert(
              fb,
              "Official UK Tax Invoice " + data.invoice.invoiceNo + " issued and saved to your account.",
              false
            );
            openInvoiceModal(data.invoice);
          })
          .catch(function (err) {
            showAlert(fb, err.message, true);
          })
          .finally(function () {
            issueBtn.disabled = false;
            issueBtn.textContent = "Issue Official UK Tax Invoice";
          });
      });
    }

    // View saved invoice + print modal controls
    document.addEventListener("click", function (event) {
      var viewBtn = event.target.closest("[data-view-invoice]");
      if (viewBtn) {
        var idx = parseInt(viewBtn.getAttribute("data-view-invoice"), 10);
        if (!isNaN(idx) && state.invoices[idx]) {
          openInvoiceModal(state.invoices[idx]);
        }
        return;
      }
      if (event.target.closest("[data-close-invoice]")) {
        closeInvoiceModal();
      }
    });

    var printBtn = byId("print-invoice-btn");
    if (printBtn) {
      printBtn.addEventListener("click", function () {
        window.print();
      });
    }

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape") closeInvoiceModal();
    });
  }

  // --------------------------------------------------------------------------
  // Bootstrap Console
  // --------------------------------------------------------------------------
  function boot() {
    bindEvents();
    var gateEl = byId("console-gate");
    var wsEl = byId("console-workspace");

    var authPromise =
      window.OrochiAuth && typeof window.OrochiAuth.getPrincipal === "function"
        ? window.OrochiAuth.getPrincipal()
        : fetch("/.auth/me", { credentials: "same-origin", cache: "no-store" })
            .then(function (r) { return r.ok ? r.json() : null; })
            .then(function (d) { return d && d.clientPrincipal ? d.clientPrincipal : null; })
            .catch(function () { return null; });

    authPromise.then(function (principal) {
      state.principal = principal;
      if (!principal) {
        if (gateEl) gateEl.hidden = false;
        if (wsEl) wsEl.hidden = true;
        return;
      }

      if (gateEl) gateEl.hidden = true;
      if (wsEl) wsEl.hidden = false;

      // Support deep-link tab (#billing, #keys, #playground)
      function syncTabFromHash() {
        var hashTab = (window.location.hash || "").replace(/^#/, "").toLowerCase();
        if (hashTab === "billing" || hashTab === "keys" || hashTab === "playground" || hashTab === "deploy") {
          switchTab(hashTab);
        }
      }
      syncTabFromHash();
      window.addEventListener("hashchange", syncTabFromHash);

      renderAccountState();
      portalRequest("GET")
        .then(function (data) {
          state.account = data.account;
          state.invoices = data.invoices || [];
          state.billingPortalUrl = data.billingPortalUrl || "";
          renderAccountState();
        })
        .catch(function () {
          renderAccountState();
        });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
