(function () {
  "use strict";

  var SALES_EMAIL = "vinn.joseph@Juvina.onmicrosoft.com";
  var THEME_KEY = "orochi_theme_v2";
  var COMPANIES_HOUSE_URL = "https://find-and-update.company-information.service.gov.uk/company/15742967";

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
  // 2. Azure Static Web Apps OAuth Session Detection (/.auth/me) + Sign-In Modal
  // --------------------------------------------------------------------------
  var authPromise = null;

  function fetchAuthPrincipal() {
    if (authPromise) return authPromise;
    authPromise = fetch("/.auth/me", { credentials: "same-origin", cache: "no-store" })
      .then(function (res) {
        if (!res.ok) return null;
        return res.json();
      })
      .then(function (data) {
        var p = data && data.clientPrincipal ? data.clientPrincipal : null;
        if (!p || !p.userId) return null;
        return p;
      })
      .catch(function () {
        return null;
      });
    return authPromise;
  }

  function userInitials(name) {
    var clean = String(name || "U").trim();
    if (!clean) return "U";
    var base = clean.split("@")[0];
    var parts = base.split(/[\s._-]+/).filter(Boolean);
    if (parts.length >= 2) {
      return (parts[0][0] + parts[1][0]).toUpperCase();
    }
    return base.slice(0, 2).toUpperCase();
  }

  function shortUserLabel(name) {
    var clean = String(name || "Account").trim();
    if (clean.length <= 20) return clean;
    var at = clean.indexOf("@");
    if (at > 0 && at <= 18) return clean.slice(0, at);
    return clean.slice(0, 17) + "...";
  }

  function renderAuthSlots(principal) {
    var slots = document.querySelectorAll("[data-auth-slot]");
    var isConsolePage = /\/console(\.html)?$/i.test(window.location.pathname);

    for (var i = 0; i < slots.length; i++) {
      var slot = slots[i];
      if (principal) {
        var label = shortUserLabel(principal.userDetails || principal.userId);
        var initials = userInitials(principal.userDetails || principal.userId);
        slot.innerHTML =
          '<div class="auth-user-menu">' +
            '<a class="auth-user-pill' + (isConsolePage ? ' is-active' : '') + '" href="./console.html" title="Open Customer Console">' +
              '<span class="auth-avatar" aria-hidden="true">' + escapeHtml(initials) + '</span>' +
              '<span class="auth-user-name">' + escapeHtml(label) + '</span>' +
            '</a>' +
            '<a class="btn btn-secondary btn-sm auth-signout-btn" href="/.auth/logout?post_logout_redirect_uri=/">Sign out</a>' +
          '</div>';
      } else {
        slot.innerHTML =
          '<button type="button" class="btn btn-secondary btn-sm auth-signin-btn" data-open-signin>Sign in</button>' +
          (isConsolePage
            ? ''
            : '<a class="btn btn-primary btn-sm header-cta" href="./console.html">Launch</a>');
      }
    }
  }

  var signInModal = null;
  var lastFocusedBeforeSignIn = null;

  function ensureSignInModal() {
    if (signInModal) return signInModal;
    var wrap = document.createElement("div");
    wrap.id = "signin-modal";
    wrap.className = "contact-modal";
    wrap.hidden = true;
    wrap.setAttribute("role", "dialog");
    wrap.setAttribute("aria-modal", "true");
    wrap.setAttribute("aria-labelledby", "signin-modal-title");
    wrap.innerHTML =
      '<div class="contact-modal-backdrop" data-close-signin></div>' +
      '<div class="contact-modal-card signin-modal-card">' +
        '<div class="contact-modal-head">' +
          '<div>' +
            '<div class="eyebrow" style="margin-bottom:2px;">OROCHI Customer Console</div>' +
            '<h2 id="signin-modal-title">Sign in to your workspace</h2>' +
          '</div>' +
          '<button type="button" class="close-modal-btn" data-close-signin aria-label="Close dialog">Esc</button>' +
        '</div>' +
        '<p class="contact-modal-desc">' +
          'Launch private Hugging Face GPU endpoints in one click, manage license keys, and issue formal UK corporate VAT invoices.' +
        '</p>' +
        '<div class="oauth-btn-stack">' +
          '<a class="oauth-btn" href="/.auth/login/google?post_login_redirect_uri=/console">' +
            '<svg class="oauth-icon" viewBox="0 0 24 24" aria-hidden="true">' +
              '<path fill="#4285F4" d="M23.49 12.27c0-.79-.07-1.54-.19-2.27H12v4.51h6.47c-.29 1.48-1.14 2.73-2.4 3.58v3h3.86c2.26-2.09 3.56-5.17 3.56-8.82z"/>' +
              '<path fill="#34A853" d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.86-3c-1.08.72-2.45 1.16-4.07 1.16-3.13 0-5.78-2.11-6.73-4.96H1.29v3.09C3.26 21.3 7.31 24 12 24z"/>' +
              '<path fill="#FBBC05" d="M5.27 14.29c-.25-.72-.38-1.49-.38-2.29s.14-1.57.38-2.29V6.62H1.29A11.996 11.996 0 0 0 0 12c0 1.94.46 3.77 1.29 5.38l3.98-3.09z"/>' +
              '<path fill="#EA4335" d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.98 3.09c.95-2.85 3.6-4.96 6.73-4.96z"/>' +
            '</svg>' +
            '<span>Continue with Google</span>' +
          '</a>' +
          '<a class="oauth-btn" href="/.auth/login/github?post_login_redirect_uri=/console">' +
            '<svg class="oauth-icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">' +
              '<path d="M12 0.5C5.65 0.5 0.5 5.65 0.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 0-.28-.01-1.02-.02-2-3.2.7-3.88-1.54-3.88-1.54-.52-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.76 2.7 1.25 3.36.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.19-3.09-.12-.29-.52-1.47.11-3.06 0 0 .97-.31 3.18 1.18a11.02 11.02 0 0 1 5.8 0c2.21-1.49 3.18-1.18 3.18-1.18.63 1.59.23 2.77.11 3.06.74.8 1.19 1.83 1.19 3.09 0 4.42-2.69 5.39-5.26 5.68.41.36.78 1.06.78 2.14 0 1.55-.01 2.8-.01 3.18 0 .31.21.68.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35 0.5 12 0.5z"/>' +
            '</svg>' +
            '<span>Continue with GitHub</span>' +
          '</a>' +
        '</div>' +
        '<div class="contact-company-note">' +
          '<span>Starts free with 2 concurrent users and no card required.</span>' +
          '<span>Operated by <strong>Dataverse Consulting Limited</strong> (UK Co. 15742967 / ICO C2123737).</span>' +
        '</div>' +
      '</div>';
    document.body.appendChild(wrap);
    signInModal = wrap;
    return wrap;
  }

  function openSignInModal() {
    var modal = ensureSignInModal();
    lastFocusedBeforeSignIn = document.activeElement;
    modal.hidden = false;
    document.body.classList.add("is-modal-open");
    var closeBtn = modal.querySelector(".close-modal-btn");
    if (closeBtn) closeBtn.focus();
  }

  function closeSignInModal() {
    if (!signInModal || signInModal.hidden) return;
    signInModal.hidden = true;
    document.body.classList.remove("is-modal-open");
    if (lastFocusedBeforeSignIn && typeof lastFocusedBeforeSignIn.focus === "function") {
      lastFocusedBeforeSignIn.focus();
    }
  }

  fetchAuthPrincipal().then(renderAuthSlots);

  window.OrochiAuth = {
    getPrincipal: fetchAuthPrincipal,
    openSignIn: openSignInModal,
    userInitials: userInitials
  };

  // --------------------------------------------------------------------------
  // 3. 1-Click Copy Utility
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
  // 4. Shared Live Demo Config Loader (/demo-config.json)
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
        var cap = (cfg && (cfg.maxUsers || cfg.max_users)) || 16;
        return {
          apiBase: (cfg && cfg.apiBase ? String(cfg.apiBase) : "").replace(/\/+$/, ""),
          model: (cfg && cfg.model) || "deepseek-v4.1",
          displayName: (cfg && cfg.displayName) || "DeepSeek-V4.1 (763B)",
          gpu: (cfg && cfg.gpu) || "1x NVIDIA A40 45 GB",
          maxUsers: cap
        };
      })
      .catch(function () {
        return {
          apiBase: "",
          model: "deepseek-v4.1",
          displayName: "DeepSeek-V4.1 (763B)",
          gpu: "1x NVIDIA A40 45 GB",
          maxUsers: 16
        };
      });
    return demoConfigPromise;
  }

  // --------------------------------------------------------------------------
  // 5. Live 24/7 Multi-User DeepSeek-V4.1 (763B) Chat Widget (Supports Multiple)
  // --------------------------------------------------------------------------
  function initLiveChat(chatRoot) {
    if (!chatRoot || chatRoot.getAttribute("data-chat-bound") === "1") return;
    chatRoot.setAttribute("data-chat-bound", "1");

    var msgBox = chatRoot.querySelector("[data-chat-messages]");
    var form = chatRoot.querySelector("[data-chat-form]");
    var input = chatRoot.querySelector("[data-chat-input]");
    var sendBtn = chatRoot.querySelector("[data-chat-send]");
    var modelEl = chatRoot.querySelector("[data-chat-model]");
    var gpuEl = chatRoot.querySelector("[data-chat-gpu]");
    var statusEl = chatRoot.querySelector("[data-chat-status]");
    var welcomeEl = chatRoot.querySelector("[data-chat-welcome]");

    var chatState = {
      config: null,
      history: [],
      streaming: false,
      abortCtrl: null
    };

    function setStatusPill(text, isLive) {
      if (!statusEl) return;
      statusEl.textContent = text;
      statusEl.classList.toggle("is-live", !!isLive);
    }

    function refreshStatus(cfg) {
      if (modelEl) modelEl.textContent = cfg.displayName || "DeepSeek-V4.1 (763B)";
      if (gpuEl) gpuEl.textContent = cfg.gpu;
      if (!cfg.apiBase) {
        setStatusPill("Up to " + cfg.maxUsers + " concurrent users", false);
        return;
      }
      fetch(cfg.apiBase + "/demo/status", { mode: "cors" })
        .then(function (r) {
          if (!r.ok) throw new Error("status " + r.status);
          return r.json();
        })
        .then(function (st) {
          var gpu = st.gpu || cfg.gpu;
          var active = 0;
          var max = cfg.maxUsers || 16;
          var keys = Object.keys(st || {});
          for (var k = 0; k < keys.length; k++) {
            var kn = keys[k].toLowerCase();
            if (typeof st[keys[k]] === "number") {
              if (kn.indexOf("active") === 0) active = st[keys[k]];
              if (kn.indexOf("max") === 0 && st[keys[k]] > 0) max = st[keys[k]];
            }
          }
          if (gpuEl) gpuEl.textContent = gpu;
          if (st.displayName && modelEl) modelEl.textContent = st.displayName;
          setStatusPill(active + " / " + max + " active users", true);
        })
        .catch(function () {
          setStatusPill("Warming up live GPU", false);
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
            "You can launch this container inside your own Hugging Face account in one click from the <a class=\"text-link\" href=\"./console.html\">Customer Console</a>."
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
                      metaEl.textContent = "In queue (#" + pos + (queued ? " of " + queued : "") + ") on live 763B GPU...";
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
              metaEl.textContent = "Completed on " + cfg.gpu + " in " + elapsedSec.toFixed(1) + "s";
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
                : "Public demo rate limit reached for this IP. Wait a moment or launch your own dedicated endpoint in one click.";
              appendNotice("<strong>Live demo limit:</strong> " + rlText + retryBtn);
              return;
            }
            if (err && err.kind === "busy") {
              var busyText = err.message
                ? escapeHtml(err.message)
                : "The live 763B GPU queue is momentarily full. Tap Retry in a few seconds, or launch in your own Hugging Face account.";
              appendNotice("<strong>Live GPU queue busy:</strong> " + busyText + retryBtn);
              return;
            }
            appendNotice(
              "<strong>Live 763B GPU node is momentarily busy or warming up.</strong> " +
              "Tap Retry in a few seconds, or <a class=\"text-link\" href=\"./console.html\">launch inside your own Hugging Face account</a>." + retryBtn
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

  var chatRoots = document.querySelectorAll("[data-live-chat]");
  for (var c = 0; c < chatRoots.length; c++) {
    initLiveChat(chatRoots[c]);
  }

  // --------------------------------------------------------------------------
  // 6. Frictionless 3-Field Mobile UK Invoice & License Key Form (/demo/lead)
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
          "&body=" + encodeURIComponent(summaryText + "\n\nPlease lock our Founding Rate and issue our UK VAT invoice (or 0% reverse-charge non-UK B2B invoice) and offline license key.");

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
                "Dataverse Consulting Limited will issue your formal UK corporate VAT invoice (or 0% reverse-charge non-UK B2B invoice) and license key to <code>" + escapeHtml(email) + "</code> today.";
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
                "Tap below to open your pre-filled email to <code>" + SALES_EMAIL + "</code> or issue your instant UK VAT invoice inside the <a class=\"text-link\" href=\"./console.html\">Customer Console</a>." +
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

  // --------------------------------------------------------------------------
  // 7. Direct Contact Modal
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
          'Start free inside your own Hugging Face account (2 concurrent users, no expiry), or lock the £29/mo Founding Starter rate via formal UK corporate VAT invoice or PO.' +
        '</p>' +
        '<div class="copy-strip" style="width:100%;justify-content:space-between;">' +
          '<code>' + SALES_EMAIL + '</code>' +
          '<button type="button" class="copy-btn" data-copy="' + SALES_EMAIL + '">Copy Email</button>' +
        '</div>' +
        '<div class="contact-modal-actions">' +
          '<a class="btn btn-primary btn-sm" href="mailto:' + SALES_EMAIL + '?subject=' + encodeURIComponent("OROCHI-Serve Founding Rate Inquiry") + '">Open Email Client</a>' +
          '<a class="btn btn-secondary btn-sm" href="./console.html" data-close-contact>Open Customer Console</a>' +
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
    var signInTrigger = event.target.closest("[data-open-signin]");
    if (signInTrigger) {
      event.preventDefault();
      openSignInModal();
      return;
    }
    var closeSignInTrigger = event.target.closest("[data-close-signin]");
    if (closeSignInTrigger) {
      closeSignInModal();
      return;
    }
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
      closeSignInModal();
      closeContactModal();
    }
  });
})();
