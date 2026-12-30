(function () {
  "use strict";

  var SALES_EMAIL = "vinn.joseph@Juvina.onmicrosoft.com";
  var THEME_KEY = "orochi_theme_v2";
  var COMPANIES_HOUSE_URL = "https://find-and-update.company-information.service.gov.uk/company/15742967";

  // --------------------------------------------------------------------------
  // 1. Warm Editorial Light Default + Optional Calm Dark Charcoal Toggle
  // --------------------------------------------------------------------------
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

  // --------------------------------------------------------------------------
  // 2. 1-Click Copy Utility
  // --------------------------------------------------------------------------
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

  // --------------------------------------------------------------------------
  // 3. Shared Live Demo Config Loader (/demo-config.json)
  // --------------------------------------------------------------------------
  var demoConfigPromise = null;
  function loadDemoConfig() {
    if (demoConfigPromise) return demoConfigPromise;
    demoConfigPromise = fetch("./demo-config.json", { cache: "no-store" })
      .then(function (res) {
        if (!res.ok) throw new Error("no config");
        return res.json();
      })
      .then(function (cfg) {
        return {
          apiBase: (cfg && cfg.apiBase ? String(cfg.apiBase) : "").replace(/\/+$/, ""),
          model: (cfg && cfg.model) || "deepseek-v4.1",
          displayName: (cfg && cfg.displayName) || "DeepSeek-V4.1 (763B)",
          gpu: (cfg && cfg.gpu) || "1x NVIDIA A40 45 GB",
          maxSlots: (cfg && cfg.maxSlots) || 16
        };
      })
      .catch(function () {
        return {
          apiBase: "",
          model: "deepseek-v4.1",
          displayName: "DeepSeek-V4.1 (763B)",
          gpu: "1x NVIDIA A40 45 GB",
          maxSlots: 16
        };
      });
    return demoConfigPromise;
  }

  // --------------------------------------------------------------------------
  // 4. Live 24/7 Multi-User 32B GPU Chat Widget (SSE Streaming)
  // --------------------------------------------------------------------------
  var chatRoot = document.querySelector("[data-live-chat]");
  if (chatRoot) {
    var msgBox = chatRoot.querySelector("[data-chat-messages]");
    var form = chatRoot.querySelector("[data-chat-form]");
    var input = chatRoot.querySelector("[data-chat-input]");
    var sendBtn = chatRoot.querySelector("[data-chat-send]");
    var modelEl = chatRoot.querySelector("[data-chat-model]");
    var gpuEl = chatRoot.querySelector("[data-chat-gpu]");
    var slotsEl = chatRoot.querySelector("[data-chat-slots]");
    var welcomeEl = chatRoot.querySelector("[data-chat-welcome]");

    var chatState = {
      config: null,
      history: [],
      streaming: false,
      abortCtrl: null
    };

    function setSlotsPill(text, isLive) {
      if (!slotsEl) return;
      slotsEl.textContent = text;
      slotsEl.classList.toggle("is-live", !!isLive);
    }

    function refreshStatus(cfg) {
      if (modelEl) modelEl.textContent = cfg.displayName || "DeepSeek-V4.1 (763B)";
      if (gpuEl) gpuEl.textContent = cfg.gpu;
      if (!cfg.apiBase) {
        setSlotsPill("16 slots ready", false);
        return;
      }
      fetch(cfg.apiBase + "/demo/status", { mode: "cors" })
        .then(function (r) {
          if (!r.ok) throw new Error("status " + r.status);
          return r.json();
        })
        .then(function (st) {
          var gpu = st.gpu || cfg.gpu;
          var active = typeof st.activeSlots === "number" ? st.activeSlots : (typeof st.active_slots === "number" ? st.active_slots : 0);
          var max = st.maxSlots || st.max_slots || cfg.maxSlots || 16;
          if (gpuEl) gpuEl.textContent = gpu;
          if (st.displayName && modelEl) modelEl.textContent = st.displayName;
          setSlotsPill(active + " / " + max + " slots live", true);
        })
        .catch(function () {
          setSlotsPill("Warming up (16 slots)", false);
        });
    }

    loadDemoConfig().then(function (cfg) {
      chatState.config = cfg;
      refreshStatus(cfg);
    });

    function appendMessage(role, text) {
      if (welcomeEl) welcomeEl.style.display = "none";
      var wrap = document.createElement("div");
      wrap.className = "chat-msg " + (role === "user" ? "chat-msg-user" : "chat-msg-assistant");
      if (role !== "user") {
        var label = document.createElement("div");
        label.className = "chat-msg-role";
        label.textContent = (chatState.config && chatState.config.displayName) || "DeepSeek-V4.1 (763B)";
        wrap.appendChild(label);
      }
      var body = document.createElement("div");
      body.textContent = text;
      wrap.appendChild(body);
      msgBox.appendChild(wrap);
      msgBox.scrollTop = msgBox.scrollHeight;
      return { wrap: wrap, body: body };
    }

    function appendNotice(html) {
      if (welcomeEl) welcomeEl.style.display = "none";
      var div = document.createElement("div");
      div.className = "chat-notice";
      div.innerHTML = html;
      msgBox.appendChild(div);
      msgBox.scrollTop = msgBox.scrollHeight;
    }

    function sendPrompt(promptText) {
      var clean = (promptText || "").trim();
      if (!clean || chatState.streaming) return;

      loadDemoConfig().then(function (cfg) {
        chatState.config = cfg;
        appendMessage("user", clean);

        if (!cfg.apiBase) {
          appendNotice(
            "<strong>Live 24/7 DeepSeek-V4.1 (763B) GPU node is coming online now.</strong> " +
            "You can deploy our 52 MB hardened <code class=\"inline-code\">orochi-serve</code> container on your own Hugging Face account in 3 minutes with <code class=\"inline-code\">OROCHI_LICENSE_KEY=trial</code>, or <a class=\"text-link\" href=\"./deploy.html\">follow the 4-step HF guide</a>."
          );
          return;
        }

        chatState.history.push({ role: "user", content: clean });
        if (chatState.history.length > 8) {
          chatState.history = chatState.history.slice(-8);
        }

        var assistantMsg = appendMessage("assistant", "");
        var metaEl = document.createElement("div");
        metaEl.className = "chat-msg-meta";
        assistantMsg.wrap.appendChild(metaEl);

        chatState.streaming = true;
        sendBtn.textContent = "Stop";
        input.value = "";

        var ctrl = new AbortController();
        chatState.abortCtrl = ctrl;
        var startedAt = performance.now();
        var tokenChunks = 0;
        var fullReply = "";

        fetch(cfg.apiBase + "/demo/v1/chat/completions", {
          method: "POST",
          mode: "cors",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: cfg.model,
            messages: chatState.history,
            stream: true,
            max_tokens: 384,
            temperature: 0.4
          }),
          signal: ctrl.signal
        })
          .then(function (res) {
            if (res.status === 429 || res.status === 503) {
              return res.json().catch(function () { return {}; }).then(function (j) {
                var msg = (j && (j.error && (j.error.message || j.error))) || (j && j.message) || "";
                throw { kind: res.status === 429 ? "rate_limit" : "busy", message: typeof msg === "string" ? msg : "" };
              });
            }
            if (!res.ok || !res.body) {
              throw { kind: "http", status: res.status };
            }
            var reader = res.body.getReader();
            var decoder = new TextDecoder("utf-8");
            var buffer = "";
            var firstTokenAt = 0;

            function pump() {
              return reader.read().then(function (chunk) {
                if (chunk.done) return;
                buffer += decoder.decode(chunk.value, { stream: true });
                var lines = buffer.split("\n");
                buffer = lines.pop() || "";
                for (var i = 0; i < lines.length; i++) {
                  var line = lines[i].trim();
                  if (!line || line.indexOf("data:") !== 0) continue;
                  var payload = line.slice(5).trim();
                  if (payload === "[DONE]") continue;
                  try {
                    var parsed = JSON.parse(payload);
                    if (parsed && parsed.orochi_queue && !fullReply) {
                      var pos = parsed.orochi_queue.position || 1;
                      var queued = parsed.orochi_queue.queued;
                      var qText = "In queue (#" + pos + (queued ? " of " + queued : "") + ") on live 763B GPU...";
                      metaEl.textContent = qText;
                      msgBox.scrollTop = msgBox.scrollHeight;
                      continue;
                    }
                    var delta = parsed.choices && parsed.choices[0] && parsed.choices[0].delta && parsed.choices[0].delta.content;
                    if (delta) {
                      if (!firstTokenAt) {
                        firstTokenAt = performance.now();
                        metaEl.textContent = "";
                      }
                      fullReply += delta;
                      tokenChunks += 1;
                      assistantMsg.body.textContent = fullReply;
                      msgBox.scrollTop = msgBox.scrollHeight;
                    }
                  } catch (_) {}
                }
                return pump();
              });
            }

            return pump().then(function () {
              var elapsedSec = Math.max((performance.now() - (firstTokenAt || startedAt)) / 1000, 0.05);
              var estTokens = Math.max(tokenChunks, Math.round(fullReply.length / 4));
              var tps = (estTokens / elapsedSec).toFixed(1);
              metaEl.textContent = cfg.gpu + " / " + tps + " tok/s / " + elapsedSec.toFixed(1) + "s";
              if (fullReply) {
                chatState.history.push({ role: "assistant", content: fullReply });
              }
              refreshStatus(cfg);
            });
          })
          .catch(function (err) {
            if (err && err.name === "AbortError") {
              metaEl.textContent = "Stopped";
              return;
            }
            assistantMsg.wrap.remove();
            if (chatState.history.length && chatState.history[chatState.history.length - 1].role === "user") {
              chatState.history.pop();
            }
            var retryBtn = ' <button type="button" class="copy-btn" style="margin-left:8px;" data-chat-prompt="' + escapeAttr(clean) + '">Retry</button>';
            if (err && err.kind === "rate_limit") {
              var rlText = err.message
                ? escapeHtml(err.message)
                : "Public demo rate limit reached for this IP. Wait a moment or lock your own dedicated 16-user endpoint inside Hugging Face at £29/mo + VAT.";
              appendNotice("<strong>Live demo limit:</strong> " + rlText + retryBtn);
              return;
            }
            if (err && err.kind === "busy") {
              var busyText = err.message
                ? escapeHtml(err.message)
                : "The live 763B GPU queue is momentarily full. Tap Retry in a few seconds, or deploy on your own Hugging Face account.";
              appendNotice("<strong>Live GPU queue busy:</strong> " + busyText + retryBtn);
              return;
            }
            appendNotice(
              "<strong>Live 763B GPU node is momentarily busy or warming up.</strong> " +
              "Tap Retry in a few seconds, or <a class=\"text-link\" href=\"./deploy.html\">deploy on your own Hugging Face account</a> with <code class=\"inline-code\">OROCHI_LICENSE_KEY=trial</code>." + retryBtn
            );
          })
          .finally(function () {
            chatState.streaming = false;
            chatState.abortCtrl = null;
            sendBtn.textContent = "Send";
          });
      });
    }

    chatRoot.addEventListener("click", function (event) {
      var chip = event.target.closest("[data-chat-prompt]");
      if (!chip) return;
      var promptText = chip.getAttribute("data-chat-prompt") || "";
      if (promptText) sendPrompt(promptText);
    });

    if (form) {
      form.addEventListener("submit", function (event) {
        event.preventDefault();
        if (chatState.streaming && chatState.abortCtrl) {
          chatState.abortCtrl.abort();
          return;
        }
        sendPrompt(input ? input.value : "");
      });
    }
  }

  // --------------------------------------------------------------------------
  // 5. Frictionless 3-Field Mobile UK Invoice & License Key Form (/demo/lead)
  // --------------------------------------------------------------------------
  var leadForms = document.querySelectorAll("[data-lead-form]");
  for (var f = 0; f < leadForms.length; f++) {
    (function (formEl) {
      formEl.addEventListener("submit", function (event) {
        event.preventDefault();
        var emailInput = formEl.querySelector("[name='email']");
        var companyInput = formEl.querySelector("[name='company']");
        var planInput = formEl.querySelector("[name='plan']");
        var submitBtn = formEl.querySelector("button[type='submit']");
        var feedback = formEl.querySelector("[data-lead-feedback]");

        var email = emailInput ? emailInput.value.trim() : "";
        var company = companyInput ? companyInput.value.trim() : "";
        var plan = planInput ? planInput.value : "Founding Starter (£29/mo + 20% UK VAT = £34.80/mo, 1 endpoint)";

        if (!email || !company) return;

        var summaryText =
          "OROCHI-Serve Founding Rate UK VAT Invoice & License Key Request\n" +
          "Plan: " + plan + "\n" +
          "Company: " + company + "\n" +
          "Work Email: " + email;

        var mailtoHref =
          "mailto:" + SALES_EMAIL +
          "?subject=" + encodeURIComponent("OROCHI-Serve Founding Rate Invoice: " + company) +
          "&body=" + encodeURIComponent(summaryText + "\n\nPlease lock our Founding Rate and issue our UK VAT invoice (or 0% reverse-charge non-UK B2B invoice) and offline Ed25519 key.");

        if (submitBtn) {
          submitBtn.disabled = true;
          submitBtn.textContent = "Submitting...";
        }

        loadDemoConfig()
          .then(function (cfg) {
            if (!cfg.apiBase) throw new Error("offline");
            return fetch(cfg.apiBase + "/demo/lead", {
              method: "POST",
              mode: "cors",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                email: email,
                company: company,
                plan: plan,
                page: window.location.pathname,
                ts: new Date().toISOString()
              })
            }).then(function (res) {
              if (!res.ok) throw new Error("http " + res.status);
              return true;
            });
          })
          .then(function () {
            if (feedback) {
              feedback.hidden = false;
              feedback.innerHTML =
                "<strong>Founding Rate request received for " + escapeHtml(company) + ".</strong> " +
                "Dataverse Consulting Limited will issue your formal UK corporate VAT invoice (or 0% reverse-charge non-UK B2B invoice) and signed offline Ed25519 key to <code>" + escapeHtml(email) + "</code> today.";
            }
            if (submitBtn) {
              submitBtn.textContent = "Founding Rate Locked";
            }
          })
          .catch(function () {
            if (feedback) {
              feedback.hidden = false;
              feedback.innerHTML =
                "<strong>Ready to send for " + escapeHtml(company) + ".</strong> " +
                "Tap below to open your pre-filled email to <code>" + SALES_EMAIL + "</code> or copy your request details in one tap." +
                "<div class=\"form-fallback-actions\">" +
                  "<a class=\"btn btn-primary btn-sm\" href=\"" + mailtoHref + "\">Open Pre-Filled Email</a>" +
                  "<button type=\"button\" class=\"copy-btn\" data-copy=\"" + escapeAttr(summaryText) + "\">Copy Request</button>" +
                "</div>";
            }
            if (submitBtn) {
              submitBtn.disabled = false;
              submitBtn.textContent = "Lock Founding Rate & Request UK Invoice";
            }
          });
      });
    })(leadForms[f]);
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function escapeAttr(s) {
    return escapeHtml(s).replace(/\n/g, " ");
  }

  // --------------------------------------------------------------------------
  // 6. Direct Engineering & UK Billing Modal
  // --------------------------------------------------------------------------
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
            '<div class="eyebrow" style="margin-bottom:2px;">Direct Engineering &amp; UK Billing</div>' +
            '<h2 id="contact-modal-title">Contact OROCHI</h2>' +
          '</div>' +
          '<button type="button" class="close-modal-btn" data-close-contact aria-label="Close dialog">Esc</button>' +
        '</div>' +
        '<p class="contact-modal-desc">' +
          'Start with the Free Tier (£0, 2 users, no expiry) on your own Hugging Face account, or lock the £29/mo Founding Starter rate via formal UK corporate VAT invoice or PO.' +
        '</p>' +
        '<div class="copy-strip" style="width:100%;justify-content:space-between;">' +
          '<code>' + SALES_EMAIL + '</code>' +
          '<button type="button" class="copy-btn" data-copy="' + SALES_EMAIL + '">Copy Email</button>' +
        '</div>' +
        '<div class="contact-modal-actions">' +
          '<a class="btn btn-primary btn-sm" href="mailto:' + SALES_EMAIL + '?subject=' + encodeURIComponent("OROCHI-Serve Founding Rate Inquiry") + '">Open Email Client</a>' +
          '<a class="btn btn-secondary btn-sm" href="./pricing.html#request-invoice" data-close-contact>3-Field Invoice Form</a>' +
        '</div>' +
        '<div class="contact-company-note">' +
          '<strong>Dataverse Consulting Limited</strong>' +
          '<span><a class="text-link" href="' + COMPANIES_HOUSE_URL + '" target="_blank" rel="noopener noreferrer">UK Company No. 15742967</a> / UK ICO Ref C2123737</span>' +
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
    var closeBtn = modal.querySelector(".close-modal-btn");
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
