(function () {
  "use strict";

  var SALES_EMAIL = "vinn.joseph@Juvina.onmicrosoft.com";
  var THEME_KEY = "orochi_theme";

  // Dark / Light theme toggle (persisted in localStorage, synced with inline head script)
  function currentTheme() {
    return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  }

  function applyTheme(theme, persist) {
    var next = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    if (persist) {
      try { localStorage.setItem(THEME_KEY, next); } catch (_) {}
    }
    var toggles = document.querySelectorAll("[data-theme-toggle]");
    for (var t = 0; t < toggles.length; t++) {
      toggles[t].setAttribute("aria-label", next === "dark" ? "Switch to light mode" : "Switch to dark mode");
      toggles[t].setAttribute("aria-pressed", next === "dark" ? "true" : "false");
    }
  }

  applyTheme(currentTheme(), false);

  document.addEventListener("click", function (event) {
    var toggle = event.target.closest("[data-theme-toggle]");
    if (!toggle) return;
    applyTheme(currentTheme() === "dark" ? "light" : "dark", true);
  });

  if (window.matchMedia) {
    var mq = window.matchMedia("(prefers-color-scheme: dark)");
    var onSystemChange = function (e) {
      try {
        if (!localStorage.getItem(THEME_KEY)) {
          applyTheme(e.matches ? "dark" : "light", false);
        }
      } catch (_) {}
    };
    if (mq.addEventListener) mq.addEventListener("change", onSystemChange);
  }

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

  // Inline Pro License Request panel (or hosted Stripe/Paddle checkout if window.OROCHI_CHECKOUT_URL is set)
  var panel = document.getElementById("request-license");
  var hasHostedCheckout = typeof window.OROCHI_CHECKOUT_URL === "string" && window.OROCHI_CHECKOUT_URL.length > 0;

  function openLicensePanel() {
    if (hasHostedCheckout) {
      window.open(window.OROCHI_CHECKOUT_URL, "_blank", "noopener");
      return;
    }
    if (!panel) return;
    panel.hidden = false;
    panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    var emailInput = document.getElementById("req-email");
    if (emailInput) {
      window.setTimeout(function () { emailInput.focus(); }, 180);
    }
  }

  document.addEventListener("click", function (event) {
    if (event.target.closest("[data-open-license]")) {
      event.preventDefault();
      openLicensePanel();
      return;
    }
    if (event.target.closest("[data-close-license]") && panel) {
      panel.hidden = true;
    }
  });

  if (panel && window.location.hash === "#request-license") {
    panel.hidden = false;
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
      var endpoints = (form.elements.endpoints && form.elements.endpoints.value) || "1";
      var billing = (form.elements.billing && form.elements.billing.value) || "Card / Payment Link";
      var model = (form.elements.model && form.elements.model.value || "").trim();
      var website = form.elements.website ? form.elements.website.value : "";

      if (!email || email.indexOf("@") === -1 || !company) {
        showStatus(false, "Please enter your work email and company name so we can issue your key or invoice.");
        return;
      }

      var payload = {
        website: website,
        model_name: "[PRO LICENSE] " + company + " (" + endpoints + "x endpoint)",
        hf_url: normalizeHfUrl(model),
        gpu_specs: "HF Inference Endpoints (" + endpoints + " endpoint)",
        system_specs: "Plan: Pro (£199/mo + VAT) | Billing: " + billing,
        contact: email,
        use_case: "Pro license request" + (model ? " | Model: " + model : "")
      };

      var fallbackMailto = "mailto:" + SALES_EMAIL +
        "?subject=" + encodeURIComponent("OROCHI Pro License Request: " + company + " (" + endpoints + "x)") +
        "&body=" + encodeURIComponent(
          "Company: " + company + "\n" +
          "Work Email: " + email + "\n" +
          "Endpoints: " + endpoints + "\n" +
          "Billing: " + billing + "\n" +
          "Model: " + (model || "TBD")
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
              "<strong>Request received" + refId + ".</strong> We will send your signed Pro key and " +
              billing.toLowerCase() + " to <strong>" + email.replace(/</g, "&lt;") +
              "</strong> within 2 business hours. Need it sooner? Email <a href=\"" + fallbackMailto + "\">" + SALES_EMAIL + "</a>."
            );
            form.reset();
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
