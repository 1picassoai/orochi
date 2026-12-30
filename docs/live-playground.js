(function () {
  "use strict";

  var form = document.getElementById("live-pg-form");
  var input = document.getElementById("live-pg-input");
  var runBtn = document.getElementById("live-pg-run");
  var stopBtn = document.getElementById("live-pg-stop");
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
      'curl -sS https://orochi.juvina.ai/api/live-chat -H "Content-Type: application/json" -d \'{"messages":[{"role":"user","content":"Write a C++17 lock-free ring buffer"}],"max_tokens":256}\'',
    claude:
      "export ANTHROPIC_BASE_URL=https://orochi.juvina.ai/api ANTHROPIC_API_KEY=orochi && claude --model orochi",
  };

  var activeController = null;
  var revealTimer = null;
  var lastResponseText = "";
  var liveModelLabel = "Qwen2.5-Coder-7B-Instruct";
  var liveGpuLabel = "RTX 4090 24GB";
  var chatHistory = [];

  function formatTranscript(pendingPrompt, pendingReply) {
    var parts = [];
    for (var i = 0; i < chatHistory.length; i++) {
      var m = chatHistory[i];
      parts.push((m.role === "user" ? "You: " : "OROCHI: ") + m.content);
    }
    if (pendingPrompt) {
      parts.push("You: " + pendingPrompt);
    }
    if (typeof pendingReply === "string") {
      parts.push("OROCHI: " + pendingReply);
    }
    return parts.join("\n\n");
  }

  function stopReveal() {
    if (revealTimer) {
      window.clearInterval(revealTimer);
      revealTimer = null;
    }
  }

  function setBusy(busy) {
    if (runBtn) {
      runBtn.disabled = busy;
      runBtn.textContent = busy ? "Running..." : "Run";
    }
    if (stopBtn) {
      stopBtn.hidden = !busy;
    }
    if (statusDot) {
      statusDot.classList.toggle("is-pulsing", busy);
    }
  }

  function setBadge(text, isError) {
    if (!badgeEl) return;
    badgeEl.textContent = text;
    badgeEl.classList.toggle("is-error", Boolean(isError));
  }

  function setOutput(text, isMuted) {
    if (!outputEl) return;
    outputEl.textContent = text;
    outputEl.classList.toggle("is-placeholder", Boolean(isMuted));
    outputEl.scrollTop = outputEl.scrollHeight;
  }

  function updateCopyButton(text) {
    lastResponseText = text || "";
    if (!copyOutBtn) return;
    copyOutBtn.setAttribute("data-copy", lastResponseText);
    copyOutBtn.disabled = !lastResponseText;
  }

  function revealSmoothly(fullText, onDone) {
    stopReveal();
    if (!fullText) {
      setOutput("", false);
      if (onDone) onDone();
      return;
    }
    var idx = 0;
    var step = Math.max(8, Math.ceil(fullText.length / 45));
    setOutput("", false);
    revealTimer = window.setInterval(function () {
      idx = Math.min(fullText.length, idx + step);
      setOutput(fullText.slice(0, idx), false);
      if (idx >= fullText.length) {
        stopReveal();
        if (onDone) onDone();
      }
    }, 14);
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
    setOutput(formatTranscript(clean, "..."), false);

    var t0 = performance.now();
    var reqMessages = [
      {
        role: "system",
        content:
          "You are OROCHI, a concise systems and software engineering assistant. Answer clearly with clean, working code when asked.",
      },
    ];
    var recent = chatHistory.slice(-6);
    for (var r = 0; r < recent.length; r++) {
      reqMessages.push(recent[r]);
    }
    reqMessages.push({ role: "user", content: clean });

    fetch("/api/live-chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream, application/json",
      },
      body: JSON.stringify({
        messages: reqMessages,
        max_tokens: 512,
        temperature: 0.2,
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
                var elapsedSec = Math.max(0.05, ((lastChunkAt || performance.now()) - (firstChunkAt || t0)) / 1000);
                var tps = headerTps > 0 ? headerTps : Number((liveChunks / elapsedSec).toFixed(1));
                var ttft = headerTtft > 0 ? headerTtft : Math.round((firstChunkAt || performance.now()) - t0);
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
              if (added && readCalls > 1) {
                setOutput(formatTranscript(clean, streamed), false);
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
        updateCopyButton(result.text);

        if (result.wasBuffered) {
          var prefix = formatTranscript(clean, "");
          stopReveal();
          var fullReply = result.text || "(empty response)";
          var idx = 0;
          var step = Math.max(8, Math.ceil(fullReply.length / 45));
          setOutput(prefix, false);
          revealTimer = window.setInterval(function () {
            idx = Math.min(fullReply.length, idx + step);
            setOutput(prefix + fullReply.slice(0, idx), false);
            if (idx >= fullReply.length) {
              stopReveal();
              chatHistory.push({ role: "user", content: clean });
              chatHistory.push({ role: "assistant", content: fullReply });
              setBusy(false);
            }
          }, 14);
        } else {
          var replyText = result.text || "(empty response)";
          chatHistory.push({ role: "user", content: clean });
          chatHistory.push({ role: "assistant", content: replyText });
          setOutput(formatTranscript(null, null), false);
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
        setOutput((err && err.message) || "Could not reach live OROCHI GPU endpoint.", true);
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

  for (var c = 0; c < chips.length; c++) {
    chips[c].addEventListener("click", function () {
      var promptText = this.getAttribute("data-pg-chip") || "";
      if (!promptText || !input) return;
      input.value = promptText;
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

  function hydrateLiveStatus() {
    fetch("/api/live-chat", { method: "GET", headers: { Accept: "application/json" } })
      .then(function (r) {
        return r.ok ? r.json() : null;
      })
      .then(function (d) {
        if (!d) return;
        if (d.model) liveModelLabel = d.model;
        if (d.gpu) liveGpuLabel = d.gpu;
        if (metaEl) {
          metaEl.textContent =
            liveModelLabel + " · " + liveGpuLabel + " · " + (d.slots || 32) + " concurrent slots";
        }
        if (d.ok) {
          setBadge("Live · Powered by OROCHI · Vulkan 1.2", false);
        }
      })
      .catch(function () {});
  }

  function hydrateRepoPanel() {
    fetch("/api/repo", { method: "GET", headers: { Accept: "application/json" } })
      .then(function (r) {
        return r.ok ? r.json() : null;
      })
      .then(function (d) {
        if (!d || !d.ok) return;
        var starsEl = document.getElementById("repo-stars-val");
        var forksEl = document.getElementById("repo-forks-val");
        var tagEl = document.getElementById("repo-release-tag");
        var licEl = document.getElementById("repo-license-tag");
        var commitLink = document.getElementById("repo-latest-commit");
        var commitSha = document.getElementById("repo-commit-sha");
        var commitMsg = document.getElementById("repo-commit-msg");

        if (starsEl && typeof d.stars === "number") {
          starsEl.textContent = d.stars.toLocaleString("en-GB");
        }
        if (forksEl && typeof d.forks === "number") {
          forksEl.textContent = d.forks.toLocaleString("en-GB");
        }
        if (tagEl && d.latest_release && d.latest_release.tag) {
          tagEl.textContent = d.latest_release.tag;
        }
        if (licEl && d.license) {
          licEl.textContent = d.license;
        }
        if (commitSha && d.latest_commit && d.latest_commit.sha) {
          commitSha.textContent = d.latest_commit.sha;
        }
        if (commitMsg && d.latest_commit && d.latest_commit.message) {
          commitMsg.textContent = d.latest_commit.message;
        }
        if (commitLink && d.latest_commit && d.latest_commit.url) {
          commitLink.href = d.latest_commit.url;
        }
      })
      .catch(function () {});
  }

  function init() {
    hydrateLiveStatus();
    hydrateRepoPanel();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
