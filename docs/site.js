(function () {
  "use strict";

  var SALES_EMAIL = "vinn.joseph@Juvina.onmicrosoft.com";
  var THEME_KEY = "orochi_theme_pref";
  var COMPANIES_HOUSE_URL = "https://find-and-update.company-information.service.gov.uk/company/15742967";

  function currentTheme() {
    return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  }

  function applyTheme(theme, persist) {
    var next = theme === "dark" ? "dark" : "light";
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
        next === "light" ? "Switch to dark mode" : "Switch to light mode"
      );
      toggles[i].setAttribute("aria-pressed", next === "dark" ? "true" : "false");
    }
  }

  applyTheme(currentTheme(), false);

  document.addEventListener("click", function (event) {
    var toggle = event.target.closest("[data-theme-toggle]");
    if (!toggle) return;
    applyTheme(currentTheme() === "light" ? "dark" : "light", true);
  });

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
            '<div class="contact-modal-eyebrow">Direct engineering and UK billing</div>' +
            '<h2 id="contact-modal-title">Contact Dataverse Consulting</h2>' +
          '</div>' +
          '<button type="button" class="close-panel-btn" data-close-contact aria-label="Close contact dialog">Close</button>' +
        '</div>' +
        '<p class="contact-modal-desc">' +
          'Benchmark on your own Hugging Face account with the free trial first. Email us for a formal UK VAT invoice or PO once you have verified your savings.' +
        '</p>' +
        '<div class="contact-email-box">' +
          '<div class="contact-email-meta">' +
            '<span class="kv-label">Direct email</span>' +
            '<a class="contact-email-link" href="mailto:' + SALES_EMAIL + '?subject=' + encodeURIComponent("OROCHI-Serve Inquiry") + '">' + SALES_EMAIL + '</a>' +
          '</div>' +
          '<button type="button" class="copy-btn" data-copy="' + SALES_EMAIL + '">Copy</button>' +
        '</div>' +
        '<div class="contact-modal-actions">' +
          '<a class="btn btn-primary btn-sm" href="mailto:' + SALES_EMAIL + '?subject=' + encodeURIComponent("OROCHI-Serve Starter / Team License Inquiry") + '">Open email client</a>' +
          '<a class="btn btn-secondary btn-sm" href="./legal.html#company" data-close-contact>Company details</a>' +
        '</div>' +
        '<div class="contact-company-card">' +
          '<strong>Dataverse Consulting Limited</strong>' +
          '<span><a href="' + COMPANIES_HOUSE_URL + '" target="_blank" rel="noopener noreferrer" style="color:var(--accent)">UK Company No. 15742967 ↗</a> · UK ICO Ref C2123737</span>' +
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
