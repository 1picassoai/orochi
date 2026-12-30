(function () {
  "use strict";

  var form = document.getElementById("live-pg-form");
  var input = document.getElementById("live-pg-input");
  var runBtn = document.getElementById("live-pg-run");
  var stopBtn = document.getElementById("live-pg-stop");
  var clearBtn = document.getElementById("live-pg-clear");
  var outputEl = document.getElementById("live-pg-output");
  var statusDot = document.getElementById("live-pg-dot");
  var badgeEl = document.getElementById("live-pg-badge");
  var metaEl = document.getElementById("live-pg-meta");
  var copyOutBtn = document.getElementById("live-pg-copy-out");
  var chips = document.querySelectorAll("[data-pg-chip]");

  var snipTabs = document.querySelectorAll("[data-snip-tab]");
  var snipCode = document.getElementById("live-pg-snip-code");
  var snipCopyBtn = document.getElementById("live-pg-snip-copy");

  var SNIPPETS = {
    curl:
      'curl -sS https://orochi.juvina.ai/api/live-chat -H "Content-Type: application/json" -d \'{"messages":[{"role":"user","content":"Build a React pricing card with Tailwind CSS"}],"max_tokens":1024}\'',
    claude:
      "export ANTHROPIC_BASE_URL=https://orochi.juvina.ai/api ANTHROPIC_API_KEY=orochi && claude --model orochi",
  };

  var activeController = null;
  var revealTimer = null;
  var lastResponseText = "";
  var liveModelLabel = "GLM-5.3-Flash (321B-A18B)";
  var liveGpuLabel = "RTX PRO 6000 96GB";
  var liveStreamUrl = "https://ceiling-shake-warner-engagement.trycloudflare.com/v1/chat/completions";
  var chatHistory = [];

  function stopReveal() {
    if (revealTimer) {
      window.clearInterval(revealTimer);
      revealTimer = null;
    }
  }

  function setBusy(busy) {
    if (runBtn) {
      runBtn.disabled = busy;
      runBtn.textContent = busy ? "Thinking..." : "Send";
    }
    if (stopBtn) stopBtn.hidden = !busy;
    if (statusDot) statusDot.classList.toggle("is-pulsing", busy);
  }

  function setBadge(text, isError) {
    if (!badgeEl) return;
    badgeEl.textContent = text;
    badgeEl.classList.toggle("is-error", Boolean(isError));
  }

  function updateCopyButton(text) {
    lastResponseText = text || "";
    if (!copyOutBtn) return;
    copyOutBtn.setAttribute("data-copy", lastResponseText);
    copyOutBtn.disabled = !lastResponseText;
  }

  function copyPlainText(text, btn) {
    if (!text) return;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () {
        if (!btn) return;
        var prev = btn.textContent;
        btn.textContent = "Copied";
        window.setTimeout(function () {
          btn.textContent = prev;
        }, 1200);
      });
    }
  }

  function appendFormattedAssistantContent(container, text) {
    var src = String(text || "");
    var parts = src.split("```");
    for (var i = 0; i < parts.length; i++) {
      var seg = parts[i];
      if (!seg) continue;
      if (i % 2 === 0) {
        var trimmed = seg.replace(/^\n+|\n+$/g, "");
        if (!trimmed) continue;
        var p = document.createElement("p");
        p.className = "pg-prose";
        p.textContent = trimmed;
        container.appendChild(p);
      } else {
        var nl = seg.indexOf("\n");
        var lang = "code";
        var code = seg;
        if (nl !== -1 && nl < 24) {
          var maybeLang = seg.slice(0, nl).trim();
          if (/^[a-zA-Z0-9_+#.-]+$/.test(maybeLang)) {
            lang = maybeLang;
            code = seg.slice(nl + 1);
          }
        }
        code = code.replace(/\n$/, "");

        var card = document.createElement("div");
        card.className = "pg-code-card";

        var head = document.createElement("div");
        head.className = "pg-code-head";

        var langSpan = document.createElement("span");
        langSpan.textContent = lang;
        head.appendChild(langSpan);

        var cbtn = document.createElement("button");
        cbtn.type = "button";
        cbtn.className = "copy-btn";
        cbtn.textContent = "Copy";
        (function (codeText, buttonEl) {
          buttonEl.addEventListener("click", function () {
            copyPlainText(codeText, buttonEl);
          });
        })(code, cbtn);
        head.appendChild(cbtn);

        var pre = document.createElement("pre");
        pre.className = "pg-code-body";
        pre.textContent = code;

        card.appendChild(head);
        card.appendChild(pre);
        container.appendChild(card);
      }
    }
  }

  function renderChat(pendingPrompt, pendingReply) {
    if (!outputEl) return;
    while (outputEl.firstChild) {
      outputEl.removeChild(outputEl.firstChild);
    }

    var all = chatHistory.slice();
    if (pendingPrompt) {
      all.push({ role: "user", content: pendingPrompt });
    }
    if (typeof pendingReply === "string") {
      all.push({ role: "assistant", content: pendingReply });
    }

    if (clearBtn) {
      clearBtn.hidden = all.length === 0;
    }

    if (all.length === 0) {
      outputEl.classList.add("is-empty");
      var empty = document.createElement("div");
      empty.className = "pg-empty-state";
      var t = document.createElement("span");
      t.className = "pg-empty-title";
      t.textContent = "Ready on live OROCHI GPU";
      var s = document.createElement("span");
      s.className = "pg-empty-sub";
      s.textContent =
        "Pick any starter above or ask for React, Tailwind, TypeScript, Node.js, Python, or SQL below.";
      empty.appendChild(t);
      empty.appendChild(s);
      outputEl.appendChild(empty);
      return;
    }

    outputEl.classList.remove("is-empty");

    for (var i = 0; i < all.length; i++) {
      var msg = all[i];
      var wrap = document.createElement("div");
      wrap.className =
        "pg-msg " + (msg.role === "user" ? "pg-msg-user" : "pg-msg-assistant");

      var lbl = document.createElement("span");
      lbl.className = "pg-msg-label";
      lbl.textContent = msg.role === "user" ? "You" : "OROCHI";
      wrap.appendChild(lbl);

      if (msg.role === "user") {
        var ub = document.createElement("div");
        ub.className = "pg-bubble-user";
        ub.textContent = msg.content;
        wrap.appendChild(ub);
      } else {
        var ab = document.createElement("div");
        ab.className = "pg-bubble-assistant";
        appendFormattedAssistantContent(ab, msg.content || "...");
        wrap.appendChild(ab);
      }

      outputEl.appendChild(wrap);
    }

    outputEl.scrollTop = outputEl.scrollHeight;
  }

  function parseSseText(raw) {
    var lines = raw.split(/\r?\n/);
    var out = "";
    var chunks = 0;
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i].trim();
      if (line.indexOf("data:") !== 0) continue;
      var payload = line.slice(5).trim();
      if (!payload || payload === "[DONE]") continue;
      try {
        var obj = JSON.parse(payload);
        var delta =
          obj &&
          obj.choices &&
          obj.choices[0] &&
          obj.choices[0].delta &&
          obj.choices[0].delta.content;
        if (typeof delta === "string" && delta.length > 0) {
          out += delta;
          chunks += 1;
        }
      } catch (_) {}
    }
    return { text: out, chunks: chunks };
  }

  function runPrompt(promptText) {
    var clean = String(promptText || "").trim();
    if (!clean) return;
    if (input) {
      input.value = "";
      input.focus();
    }

    if (activeController) {
      try {
        activeController.abort();
      } catch (_) {}
    }
    stopReveal();

    var controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    activeController = controller;

    setBusy(true);
    updateCopyButton("");
    setBadge("Streaming from OROCHI · Vulkan 1.2...", false);
    renderChat(clean, "Generating...");

    var t0 = performance.now();
    var reqMessages = [
      {
        role: "system",
        content:
          "You are OROCHI (GLM-5.3-Flash 321B), a principal full-stack engineer. Return complete, bug-free, concise production code in a single fenced code block with zero filler.",
      },
    ];
    var recent = chatHistory.slice(-6);
    for (var r = 0; r < recent.length; r++) {
      reqMessages.push(recent[r]);
    }
    reqMessages.push({ role: "user", content: clean });

    var targetUrl = liveStreamUrl || "/api/live-chat";
    fetch(targetUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream, application/json",
      },
      body: JSON.stringify({
        model: liveModelLabel,
        messages: reqMessages,
        max_tokens: 1536,
        temperature: 0.2,
        enable_thinking: false,
        stream: true,
      }),
      signal: controller ? controller.signal : undefined,
    })
      .then(function (res) {
        var headerTps = Number(res.headers.get("X-OROCHI-Tok-Per-Sec") || "0");
        var headerTtft = Number(res.headers.get("X-OROCHI-TTFT-Ms") || "0");
        var headerModel = res.headers.get("X-OROCHI-Model") || liveModelLabel;
        var headerGpu = res.headers.get("X-OROCHI-GPU") || liveGpuLabel;
        var contentType = (res.headers.get("Content-Type") || "").toLowerCase();

        if (!res.ok) {
          return res.text().then(function (txt) {
            var msg = "Request failed (" + res.status + ").";
            try {
              var j = JSON.parse(txt);
              if (j && j.error && j.error.message) msg = j.error.message;
            } catch (_) {}
            throw new Error(msg);
          });
        }

        if (contentType.indexOf("text/event-stream") !== -1 && res.body && res.body.getReader) {
          var reader = res.body.getReader();
          var decoder = new TextDecoder("utf-8");
          var sseBuf = "";
          var streamed = "";
          var liveChunks = 0;
          var firstChunkAt = 0;
          var lastChunkAt = 0;
          var readCalls = 0;

          function pump() {
            return reader.read().then(function (step) {
              if (step.done) {
                var elapsedSec = Math.max(
                  0.05,
                  ((lastChunkAt || performance.now()) - (firstChunkAt || t0)) / 1000
                );
                var tps = headerTps > 0 ? headerTps : Number((liveChunks / elapsedSec).toFixed(1));
                var ttft =
                  headerTtft > 0 ? headerTtft : Math.round((firstChunkAt || performance.now()) - t0);
                return {
                  text: streamed,
                  tps: tps,
                  ttft: ttft,
                  model: headerModel,
                  gpu: headerGpu,
                  wasBuffered: readCalls <= 2,
                };
              }
              readCalls += 1;
              sseBuf += decoder.decode(step.value, { stream: true });
              var nl = sseBuf.indexOf("\n");
              var added = "";
              while (nl !== -1) {
                var line = sseBuf.slice(0, nl).trim();
                sseBuf = sseBuf.slice(nl + 1);
                if (line.indexOf("data:") === 0) {
                  var d = line.slice(5).trim();
                  if (d && d !== "[DONE]") {
                    try {
                      var obj = JSON.parse(d);
                      var delta =
                        obj &&
                        obj.choices &&
                        obj.choices[0] &&
                        obj.choices[0].delta &&
                        obj.choices[0].delta.content;
                      if (typeof delta === "string" && delta.length > 0) {
                        var now = performance.now();
                        if (!firstChunkAt) firstChunkAt = now;
                        lastChunkAt = now;
                        liveChunks += 1;
                        streamed += delta;
                        added += delta;
                      }
                    } catch (_) {}
                  }
                }
                nl = sseBuf.indexOf("\n");
              }
              if (added) {
                renderChat(clean, streamed);
                var liveSec = Math.max(0.05, (lastChunkAt - (firstChunkAt || t0)) / 1000);
                var liveRate = liveChunks > 1 ? ((liveChunks - 1) / liveSec).toFixed(1) : "...";
                setBadge("Streaming 321B · " + liveRate + " tok/s · Vulkan 1.2", false);
              }
              return pump();
            });
          }

          return pump();
        }

        return res.text().then(function (raw) {
          if (contentType.indexOf("text/event-stream") !== -1) {
            var parsed = parseSseText(raw);
            return {
              text: parsed.text,
              tps: headerTps,
              ttft: headerTtft,
              model: headerModel,
              gpu: headerGpu,
              wasBuffered: true,
            };
          }
          var json = JSON.parse(raw);
          var text =
            (json &&
              json.choices &&
              json.choices[0] &&
              json.choices[0].message &&
              json.choices[0].message.content) ||
            "";
          var m = (json && json.orochi_metrics) || {};
          return {
            text: text,
            tps: Number(m.tok_per_sec || headerTps || 0),
            ttft: Number(m.ttft_ms || headerTtft || 0),
            model: m.model || headerModel,
            gpu: m.gpu || headerGpu,
            wasBuffered: true,
          };
        });
      })
      .then(function (result) {
        activeController = null;
        var tpsLabel = result.tps > 0 ? result.tps.toFixed(1) + " tok/s" : "Live";
        setBadge("Powered by OROCHI · " + tpsLabel + " · Vulkan 1.2", false);
        if (metaEl) {
          var ttftStr = result.ttft > 0 ? " · TTFT " + result.ttft + " ms" : "";
          metaEl.textContent = result.model + " · " + result.gpu + ttftStr;
        }
        var fullReply = result.text || "(empty response)";
        updateCopyButton(fullReply);

        if (result.wasBuffered) {
          stopReveal();
          var idx = 0;
          var step = Math.max(12, Math.ceil(fullReply.length / 40));
          revealTimer = window.setInterval(function () {
            idx = Math.min(fullReply.length, idx + step);
            renderChat(clean, fullReply.slice(0, idx));
            if (idx >= fullReply.length) {
              stopReveal();
              chatHistory.push({ role: "user", content: clean });
              chatHistory.push({ role: "assistant", content: fullReply });
              renderChat(null, null);
              setBusy(false);
            }
          }, 14);
        } else {
          chatHistory.push({ role: "user", content: clean });
          chatHistory.push({ role: "assistant", content: fullReply });
          renderChat(null, null);
          setBusy(false);
        }
      })
      .catch(function (err) {
        activeController = null;
        stopReveal();
        setBusy(false);
        if (err && err.name === "AbortError") {
          setBadge("Stopped · Powered by OROCHI · Vulkan 1.2", false);
          return;
        }
        setBadge("Endpoint busy · Retry shortly", true);
        renderChat(clean, (err && err.message) || "Could not reach live OROCHI GPU endpoint.");
      });
  }

  if (form && input) {
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      runPrompt(input.value);
    });

    input.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        runPrompt(input.value);
      }
    });
  }

  if (stopBtn) {
    stopBtn.addEventListener("click", function () {
      stopReveal();
      if (activeController) {
        try {
          activeController.abort();
        } catch (_) {}
        activeController = null;
      }
      setBusy(false);
    });
  }

  if (clearBtn) {
    clearBtn.addEventListener("click", function () {
      stopReveal();
      chatHistory = [];
      updateCopyButton("");
      setBadge("Powered by OROCHI · Vulkan 1.2", false);
      renderChat(null, null);
    });
  }

  for (var c = 0; c < chips.length; c++) {
    chips[c].addEventListener("click", function () {
      var promptText = this.getAttribute("data-pg-chip") || "";
      if (!promptText) return;
      runPrompt(promptText);
    });
  }

  for (var t = 0; t < snipTabs.length; t++) {
    snipTabs[t].addEventListener("click", function () {
      var key = this.getAttribute("data-snip-tab");
      if (!SNIPPETS[key]) return;
      for (var j = 0; j < snipTabs.length; j++) {
        var active = snipTabs[j] === this;
        snipTabs[j].classList.toggle("is-active", active);
        snipTabs[j].setAttribute("aria-selected", active ? "true" : "false");
      }
      if (snipCode) snipCode.textContent = SNIPPETS[key];
      if (snipCopyBtn) snipCopyBtn.setAttribute("data-copy", SNIPPETS[key]);
    });
  }

  function hydrateLiveRepo() {
    fetch("/api/repo", { headers: { Accept: "application/json" } })
      .then(function (r) {
        return r.ok ? r.json() : null;
      })
      .then(function (data) {
        if (!data) return;
        var starsEl = document.getElementById("repo-stars-val");
        var forksEl = document.getElementById("repo-forks-val");
        var relEl = document.getElementById("repo-release-tag");
        var licEl = document.getElementById("repo-license-tag");
        if (starsEl && typeof data.stars === "number") {
          starsEl.textContent = data.stars.toLocaleString();
        }
        if (forksEl && typeof data.forks === "number") {
          forksEl.textContent = data.forks.toLocaleString();
        }
        if (relEl && data.release_tag) {
          relEl.textContent = data.release_tag;
        }
        if (licEl && data.license) {
          licEl.textContent = data.license;
        }
      })
      .catch(function () {});
  }

  function hydrateLiveHealth() {
    fetch("/api/live-chat", { headers: { Accept: "application/json" } })
      .then(function (r) {
        return r.ok ? r.json() : null;
      })
      .then(function (data) {
        if (!data || !data.ok) return;
        if (data.model) liveModelLabel = data.model;
        if (data.gpu) liveGpuLabel = data.gpu;
        if (data.stream_url) liveStreamUrl = data.stream_url;
        if (metaEl) {
          var slotsSuffix =
            data.slots && Number(data.slots) > 1
              ? " · " + data.slots + " concurrent users"
              : " · " + (data.engine || "Vulkan 1.2") + " · 0% CUDA";
          metaEl.textContent = liveModelLabel + " · " + liveGpuLabel + slotsSuffix;
        }
        setBadge("Live · Powered by OROCHI · Vulkan 1.2", false);
      })
      .catch(function () {});
  }

  hydrateLiveRepo();
  hydrateLiveHealth();
})();
