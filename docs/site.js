(function () {
  "use strict";

  var L4_MONTHLY_USD = 584;
  var LICENSE_MONTHLY_GBP = 199;
  var LICENSE_MONTHLY_USD = 255; // ~£199 at $1.28/£
  var OROCHI_TOTAL_MONTHLY_USD = L4_MONTHLY_USD + LICENSE_MONTHLY_USD;
  var SALES_EMAIL = "vinn.joseph@Juvina.onmicrosoft.com";

  // 1-click Copy buttons for container URIs, env vars, and curl commands
  document.addEventListener("click", function (event) {
    var btn = event.target.closest("[data-copy]");
    if (!btn) return;
    var text = btn.getAttribute("data-copy") || "";
    if (!text) return;

    function markCopied() {
      var orig = btn.getAttribute("data-label") || btn.textContent;
      if (!btn.getAttribute("data-label")) btn.setAttribute("data-label", orig);
      btn.textContent = "Copied";
      btn.classList.add("is-copied");
      window.setTimeout(function () {
        btn.textContent = orig;
        btn.classList.remove("is-copied");
      }, 1800);
    }

    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(markCopied).catch(function () {
        fallbackCopy(text, markCopied);
      });
    } else {
      fallbackCopy(text, markCopied);
    }
  });

  function fallbackCopy(text, done) {
    try {
      var ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      done();
    } catch (_) {}
  }

  // Optional Stripe/Paddle checkout link override
  if (typeof window.OROCHI_CHECKOUT_URL === "string" && window.OROCHI_CHECKOUT_URL.length > 0) {
    var checkoutLinks = document.querySelectorAll("[data-checkout-link]");
    for (var i = 0; i < checkoutLinks.length; i++) {
      checkoutLinks[i].setAttribute("href", window.OROCHI_CHECKOUT_URL);
      checkoutLinks[i].setAttribute("target", "_blank");
      checkoutLinks[i].setAttribute("rel", "noopener");
    }
  }

  function fmtUsd(n) {
    return "$" + Math.round(n).toLocaleString("en-US");
  }

  // Interactive HF GPU Savings Calculator on pricing.html
  var calcRoot = document.querySelector("[data-calculator]");
  var calcState = {
    gpuLabel: "4× L4 96 GB",
    gpuMonthly: 2774,
    endpoints: 1,
    netAnnualSavings: 23220
  };

  if (calcRoot) {
    var gpuButtons = calcRoot.querySelectorAll("[data-gpu-monthly]");
    var epRange = document.getElementById("calc-endpoints");
    var epPresets = calcRoot.querySelectorAll("[data-ep]");
    var epDisplay = document.getElementById("calc-ep-display");
    var pctBadge = document.getElementById("calc-pct-badge");
    var barOldLabel = document.getElementById("calc-bar-old-label");
    var barOldVal = document.getElementById("calc-bar-old-val");
    var barNewVal = document.getElementById("calc-bar-new-val");
    var barNewFill = document.getElementById("calc-bar-new-fill");
    var outCurrentAnnual = document.getElementById("out-current-annual");
    var outCurrentMonthly = document.getElementById("out-current-monthly");
    var outOrochiAnnual = document.getElementById("out-orochi-annual");
    var outOrochiMonthly = document.getElementById("out-orochi-monthly");
    var outNetSavings = document.getElementById("out-net-savings");
    var outMonthlySavings = document.getElementById("out-monthly-savings");
    var outRoiMultiple = document.getElementById("out-roi-multiple");
    var reqSetupInput = document.getElementById("req-setup");
    var reqMailtoDirect = document.getElementById("req-mailto-direct");

    function renderCalc() {
      var ep = calcState.endpoints;
      var curMo = calcState.gpuMonthly * ep;
      var curYr = curMo * 12;
      var oroMo = OROCHI_TOTAL_MONTHLY_USD * ep;
      var oroYr = oroMo * 12;
      var gpuMo = L4_MONTHLY_USD * ep;
      var licGbpMo = LICENSE_MONTHLY_GBP * ep;
      var licUsdYr = LICENSE_MONTHLY_USD * ep * 12;
      var netMo = curMo - oroMo;
      var netYr = curYr - oroYr;
      var roi = licUsdYr > 0 ? netYr / licUsdYr : 0;
      var gpuCutPct = Math.round(((calcState.gpuMonthly - L4_MONTHLY_USD) / calcState.gpuMonthly) * 100);
      var barPct = Math.max(12, Math.min(100, Math.round((oroMo / curMo) * 100)));
      var epWord = ep === 1 ? "1 endpoint" : ep + " endpoints";

      calcState.netAnnualSavings = netYr;

      if (epDisplay) epDisplay.textContent = epWord;
      if (pctBadge) pctBadge.textContent = gpuCutPct + "% lower GPU bill";
      if (barOldLabel) barOldLabel.textContent = "Current (" + calcState.gpuLabel + ")";
      if (barOldVal) barOldVal.textContent = fmtUsd(curMo) + "/mo";
      if (barNewVal) barNewVal.textContent = fmtUsd(oroMo) + "/mo";
      if (barNewFill) barNewFill.style.width = barPct + "%";

      if (outCurrentAnnual) outCurrentAnnual.textContent = fmtUsd(curYr);
      if (outCurrentMonthly) outCurrentMonthly.textContent = fmtUsd(curMo) + "/mo across " + epWord;
      if (outOrochiAnnual) outOrochiAnnual.textContent = fmtUsd(oroYr);
      if (outOrochiMonthly) outOrochiMonthly.textContent = fmtUsd(gpuMo) + "/mo GPU + £" + licGbpMo.toLocaleString("en-US") + "/mo license";
      if (outNetSavings) outNetSavings.textContent = fmtUsd(netYr);
      if (outMonthlySavings) outMonthlySavings.textContent = fmtUsd(netMo) + "/mo net saved after license";
      if (outRoiMultiple) outRoiMultiple.textContent = roi.toFixed(1) + "×";

      if (reqSetupInput) {
        var shortGpu = calcState.gpuLabel.replace(/\s+\d+\s*GB$/i, "");
        reqSetupInput.value = shortGpu + " → 1× L4 · " + epWord;
      }

      if (reqMailtoDirect) {
        var subject = encodeURIComponent("OROCHI Pro Endpoint License (" + epWord + " · £" + licGbpMo + "/mo)");
        var body = encodeURIComponent(
          "Hi Dataverse Consulting team,\n\n" +
          "We would like to activate orochi-serve Pro Endpoint licensing.\n\n" +
          "Current HF GPU: " + calcState.gpuLabel + "\n" +
          "Endpoints: " + ep + "\n" +
          "Estimated Net Annual Savings: " + fmtUsd(netYr) + "\n" +
          "Company Name: \n" +
          "Target Model (Qwen/Gemma/Llama): \n"
        );
        reqMailtoDirect.setAttribute("href", "mailto:" + SALES_EMAIL + "?subject=" + subject + "&body=" + body);
      }
    }

    for (var g = 0; g < gpuButtons.length; g++) {
      gpuButtons[g].addEventListener("click", function () {
        for (var j = 0; j < gpuButtons.length; j++) {
          gpuButtons[j].classList.remove("is-selected");
          gpuButtons[j].setAttribute("aria-pressed", "false");
        }
        this.classList.add("is-selected");
        this.setAttribute("aria-pressed", "true");
        calcState.gpuLabel = this.getAttribute("data-gpu-label") || "4× L4 96 GB";
        calcState.gpuMonthly = Number(this.getAttribute("data-gpu-monthly")) || 2774;
        renderCalc();
      });
    }

    function setEndpoints(val) {
      var clamped = Math.max(1, Math.min(10, parseInt(val, 10) || 1));
      calcState.endpoints = clamped;
      if (epRange) epRange.value = String(clamped);
      for (var p = 0; p < epPresets.length; p++) {
        var isMatch = Number(epPresets[p].getAttribute("data-ep")) === clamped;
        epPresets[p].classList.toggle("is-selected", isMatch);
      }
      renderCalc();
    }

    if (epRange) {
      epRange.addEventListener("input", function () {
        setEndpoints(this.value);
      });
    }

    for (var k = 0; k < epPresets.length; k++) {
      epPresets[k].addEventListener("click", function () {
        setEndpoints(this.getAttribute("data-ep"));
      });
    }

    renderCalc();
  }

  // Instant License / Invoice Request Form (POSTs to live /api/request Azure Function with mailto fallback)
  var form = document.getElementById("license-form");
  if (form) {
    var statusEl = document.getElementById("req-status");
    var submitBtn = document.getElementById("req-submit");

    function normalizeHfUrl(raw) {
      var s = (raw || "").trim();
      if (!s) return "https://huggingface.co/inference-endpoints";
      if (/^https?:\/\/([a-z0-9-]+\.)?huggingface\.co(\/|$)/i.test(s)) return s;
      if (/^[a-zA-Z0-9._-]+\/[a-zA-Z0-9._-]+$/.test(s)) return "https://huggingface.co/" + s;
      return "https://huggingface.co/models?search=" + encodeURIComponent(s);
    }

    function showStatus(ok, html) {
      if (!statusEl) return;
      statusEl.hidden = false;
      statusEl.className = "form-status " + (ok ? "is-ok" : "is-err");
      statusEl.innerHTML = html;
    }

    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var email = (form.elements.email.value || "").trim();
      var company = (form.elements.company.value || "").trim();
      var setup = (form.elements.setup.value || "").trim();
      var billing = (form.elements.billing.value || "").trim();
      var model = (form.elements.model.value || "").trim();
      var notes = (form.elements.notes.value || "").trim();
      var website = form.elements.website ? form.elements.website.value : "";

      if (!email || email.indexOf("@") === -1 || !company) {
        showStatus(false, "Please enter your work email and company name so we can issue your key or invoice.");
        return;
      }

      var payload = {
        website: website,
        model_name: "[PRO LICENSE] " + company + " (" + calcState.endpoints + "x endpoint)",
        hf_url: normalizeHfUrl(model),
        gpu_specs: setup || (calcState.gpuLabel + " -> 1× L4 24 GB (" + calcState.endpoints + " endpoint)"),
        system_specs: "Billing: " + billing + " | Est Savings: " + fmtUsd(calcState.netAnnualSavings) + "/yr",
        contact: email,
        use_case: "License request" + (model ? " | Model: " + model : "") + (notes ? " | Notes: " + notes : "")
      };

      var fallbackMailto = "mailto:" + SALES_EMAIL +
        "?subject=" + encodeURIComponent("OROCHI Pro License Request: " + company + " (" + calcState.endpoints + "x)") +
        "&body=" + encodeURIComponent(
          "Company: " + company + "\n" +
          "Work Email: " + email + "\n" +
          "Setup: " + payload.gpu_specs + "\n" +
          "Billing: " + billing + "\n" +
          "Model: " + (model || "TBD") + "\n" +
          "Notes: " + (notes || "None")
        );

      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Submitting...";
      }

      fetch("/api/request", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      })
        .then(function (res) {
          return res.json().then(function (data) {
            return { status: res.status, data: data };
          });
        })
        .then(function (result) {
          if (result.status >= 200 && result.status < 300 && result.data && result.data.ok) {
            var refId = result.data.id ? " (Ref: <code>" + String(result.data.id).slice(0, 18) + "</code>)" : "";
            showStatus(
              true,
              "<strong>Request received" + refId + ".</strong> We will send your signed Pro Endpoint key and " +
              billing.toLowerCase() + " to <strong>" + email.replace(/</g, "&lt;") +
              "</strong> within 2 business hours. Need it sooner? Email <a href=\"" + fallbackMailto + "\">" + SALES_EMAIL + "</a>."
            );
            form.reset();
            if (reqSetupInput) {
              var epWord = calcState.endpoints === 1 ? "1 endpoint" : calcState.endpoints + " endpoints";
              var shortGpu = calcState.gpuLabel.replace(/\s+\d+\s*GB$/i, "");
              reqSetupInput.value = shortGpu + " → 1× L4 · " + epWord;
            }
          } else {
            throw new Error((result.data && result.data.error) || "Request endpoint unavailable");
          }
        })
        .catch(function () {
          showStatus(
            false,
            "Direct submission is offline in this environment. <a href=\"" + fallbackMailto +
            "\">Click here to send your pre-filled license request via email</a> to <strong>" + SALES_EMAIL + "</strong>."
          );
        })
        .finally(function () {
          if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.textContent = "Request Pro Key & Invoice";
          }
        });
    });
  }
})();
