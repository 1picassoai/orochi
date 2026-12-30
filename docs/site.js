(function () {
  "use strict";

  var SALES_EMAIL = "vinn.joseph@Juvina.onmicrosoft.com";
  var THEME_KEY = "orochi_theme";
  var STRIPE_FALLBACK_MAILTO =
    "mailto:" + SALES_EMAIL +
    "?subject=" + encodeURIComponent("OROCHI-Serve Pro License (£199/mo)");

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

  // 1-click Copy buttons for container URIs, env vars, curl commands, and contact email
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

  // Clean Stripe Checkout Flow
  // Set window.OROCHI_STRIPE_LINK = "https://buy.stripe.com/..." to route directly to Stripe Payment Link.
  // Until set, checkout CTAs fall back cleanly to mailto: with prefilled Pro License subject.
  function getStripeLink() {
    var raw = typeof window.OROCHI_STRIPE_LINK === "string" ? window.OROCHI_STRIPE_LINK.trim() : "";
    return /^https?:\/\//i.test(raw) ? raw : "";
  }

  function syncStripeLinks() {
    var stripeUrl = getStripeLink();
    var links = document.querySelectorAll("[data-stripe-checkout]");
    for (var i = 0; i < links.length; i++) {
      var el = links[i];
      if (stripeUrl) {
        el.setAttribute("href", stripeUrl);
        el.setAttribute("target", "_blank");
        el.setAttribute("rel", "noopener noreferrer");
      } else {
        el.setAttribute("href", STRIPE_FALLBACK_MAILTO);
        el.removeAttribute("target");
        el.removeAttribute("rel");
      }
    }
  }

  syncStripeLinks();

  document.addEventListener("click", function (event) {
    var link = event.target.closest("[data-stripe-checkout]");
    if (!link) return;
    var stripeUrl = getStripeLink();
    if (stripeUrl) {
      event.preventDefault();
      window.open(stripeUrl, "_blank", "noopener,noreferrer");
    }
  });

  // Contact Modal (works across all 4 pages with 1-click Copy email + UK company details)
  var contactModal = null;
  var lastFocused = null;

  function ensureContactModal() {
    if (contactModal) return contactModal;
    var wrap = document.createElement("div");
    wrap.id = "contact-modal";
    wrap.className = "contact-modal";
    wrap.hidden = true;
    wrap.setAttribute("role", "dialog");
    wrap.setAttribute("aria-modal", "true");
    wrap.setAttribute("aria-labelledby", "contact-modal-title");
    wrap.innerHTML =
      '<div class="contact-modal-backdrop" data-close-contact></div>' +
      '<div class="contact-modal-card">' +
        '<div class="contact-modal-head">' +
          '<div>' +
            '<div class="contact-modal-eyebrow">Direct Sales &amp; Support</div>' +
            '<h2 id="contact-modal-title">Contact OROCHI</h2>' +
          '</div>' +
          '<button type="button" class="close-panel-btn" data-close-contact aria-label="Close contact dialog">Close</button>' +
        '</div>' +
        '<p class="contact-modal-desc">' +
          'Questions about Hugging Face deployments, multi-endpoint licensing, or UK VAT invoicing? Email our team directly.' +
        '</p>' +
        '<div class="contact-email-box">' +
          '<div class="contact-email-meta">' +
            '<span class="kv-label">Official Email</span>' +
            '<a class="contact-email-link" href="mailto:' + SALES_EMAIL + '?subject=' + encodeURIComponent("OROCHI-Serve Inquiry") + '">' + SALES_EMAIL + '</a>' +
          '</div>' +
          '<button type="button" class="copy-btn" data-copy="' + SALES_EMAIL + '">Copy Email</button>' +
        '</div>' +
        '<div class="contact-modal-actions">' +
          '<a class="btn btn-accent btn-sm" href="mailto:' + SALES_EMAIL + '?subject=' + encodeURIComponent("OROCHI-Serve Inquiry") + '">Open Email Client</a>' +
          '<a class="btn btn-outline btn-sm" href="./legal.html#contact" data-close-contact>Terms &amp; Company Info</a>' +
        '</div>' +
        '<div class="contact-company-card">' +
          '<strong>Dataverse Consulting Limited</strong>' +
          '<span>Company No. 15742967 · ICO Ref C2123737</span>' +
          '<span>26 Platters Close, Ipswich, IP3 0SG, United Kingdom</span>' +
        '</div>' +
      '</div>';
    document.body.appendChild(wrap);
    contactModal = wrap;
    return wrap;
  }

  function openContactModal() {
    var modal = ensureContactModal();
    lastFocused = document.activeElement;
    modal.hidden = false;
    document.body.classList.add("is-modal-open");
    var closeBtn = modal.querySelector("[data-close-contact].close-panel-btn");
    if (closeBtn) closeBtn.focus();
  }

  function closeContactModal() {
    if (!contactModal || contactModal.hidden) return;
    contactModal.hidden = true;
    document.body.classList.remove("is-modal-open");
    if (lastFocused && typeof lastFocused.focus === "function") {
      lastFocused.focus();
    }
  }

  document.addEventListener("click", function (event) {
    var openTrigger = event.target.closest("[data-open-contact]");
    if (openTrigger) {
      event.preventDefault();
      openContactModal();
      return;
    }
    var closeTrigger = event.target.closest("[data-close-contact]");
    if (closeTrigger) {
      closeContactModal();
    }
  });

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") {
      closeContactModal();
    }
  });
})();
