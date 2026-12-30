(function () {
  "use strict";

  var SALES_EMAIL = "vinn.joseph@Juvina.onmicrosoft.com";
  var THEME_KEY = "orochi_theme";
  var COMPANIES_HOUSE_URL = "https://find-and-update.company-information.service.gov.uk/company/15742967";

  // Dark default (persisted in localStorage, synced with inline <head> script)
  function currentTheme() {
    return document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
  }

  function applyTheme(theme, persist) {
    var next = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    if (persist) {
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch (_) {}
    }
    var toggles = document.querySelectorAll("[data-theme-toggle]");
    for (var i = 0; i < toggles.length; i++) {
      toggles[i].setAttribute(
        "aria-label",
        next === "dark" ? "Switch to light mode" : "Switch to dark mode"
      );
      toggles[i].setAttribute("aria-pressed", next === "light" ? "true" : "false");
    }
  }

  applyTheme(currentTheme(), false);

  document.addEventListener("click", function (event) {
    var toggle = event.target.closest("[data-theme-toggle]");
    if (!toggle) return;
    applyTheme(currentTheme() === "dark" ? "light" : "dark", true);
  });

  // 1-click Copy buttons for container URIs, env vars, curl commands, and email
  document.addEventListener("click", function (event) {
    var btn = event.target.closest("[data-copy]");
    if (!btn) return;
    var text = btn.getAttribute("data-copy") || "";
    if (!text) return;

    function markCopied() {
      var orig = btn.getAttribute("data-label") || btn.textContent;
      if (!btn.getAttribute("data-label")) {
        btn.setAttribute("data-label", orig);
      }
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

  // Direct Contact Modal (consistent across all pages)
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
            '<div class="contact-modal-eyebrow">Direct Engineering &amp; UK Billing</div>' +
            '<h2 id="contact-modal-title">Contact OROCHI</h2>' +
          '</div>' +
          '<button type="button" class="close-panel-btn" data-close-contact aria-label="Close contact dialog">Esc</button>' +
        '</div>' +
        '<p class="contact-modal-desc">' +
          'Run a 15-minute live test on your own Hugging Face account first. Request a UK VAT invoice or PO only once it cuts your bill.' +
        '</p>' +
        '<div class="contact-email-box">' +
          '<div class="contact-email-meta">' +
            '<span class="kv-label">Direct Email</span>' +
            '<a class="contact-email-link" href="mailto:' + SALES_EMAIL + '?subject=' + encodeURIComponent("OROCHI-Serve Inquiry") + '">' + SALES_EMAIL + '</a>' +
          '</div>' +
          '<button type="button" class="copy-btn" data-copy="' + SALES_EMAIL + '">Copy Email</button>' +
        '</div>' +
        '<div class="contact-modal-actions">' +
          '<a class="btn btn-primary btn-sm" href="mailto:' + SALES_EMAIL + '?subject=' + encodeURIComponent("OROCHI-Serve Pro License / UK Invoice") + '">Open Email Client</a>' +
          '<a class="btn btn-secondary btn-sm" href="./legal.html#company" data-close-contact>Legal &amp; Company Details</a>' +
        '</div>' +
        '<div class="contact-company-card">' +
          '<strong>Dataverse Consulting Limited</strong>' +
          '<span><a href="' + COMPANIES_HOUSE_URL + '" target="_blank" rel="noopener noreferrer" style="color:var(--emerald)">UK Company No. 15742967 ↗</a> · UK ICO Ref C2123737</span>' +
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
    var closeBtn = modal.querySelector(".close-panel-btn");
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
