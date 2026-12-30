(function () {
  "use strict";

  var CONTAINER_IMAGE = "ghcr.io/1picassoai/orochi-serve-public:latest";
  var HF_ENDPOINTS_BASE = "https://ui.endpoints.huggingface.co/new?repository=";
  var USERNAME_RE = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,37}[a-zA-Z0-9])?$/;

  var FRONTIER_PRESETS = {
    "kimi-k2": {
      name: "Kimi-K2 / K2.5",
      scale: "1T (1,026B)",
      repo: "moonshotai/Kimi-K2-Instruct",
      cardUrl: "https://huggingface.co/moonshotai/Kimi-K2-Instruct",
      gpu: "1x NVIDIA H100 (80 GB)"
    },
    "muse-spark": {
      name: "Muse-Spark-Open",
      scale: "816B · 1M Context",
      repo: "unsloth/Muse-Spark-Open-816B-A42B-GGUF",
      cardUrl: "https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-GGUF",
      gpu: "1x NVIDIA H100 (80 GB) / L40S (48 GB)"
    },
    "deepseek-v41": {
      name: "DeepSeek-V4.1",
      scale: "763B",
      repo: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
      cardUrl: "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
      gpu: "1x NVIDIA L40S (48 GB)"
    },
    "glm-5": {
      name: "GLM-5",
      scale: "744B",
      repo: "zai-org/GLM-5",
      cardUrl: "https://huggingface.co/zai-org/GLM-5",
      gpu: "1x NVIDIA L40S (48 GB)"
    },
    "deepseek-r1": {
      name: "DeepSeek-R1 / V3",
      scale: "671B",
      repo: "deepseek-ai/DeepSeek-R1-0528",
      cardUrl: "https://huggingface.co/deepseek-ai/DeepSeek-R1-0528",
      gpu: "1x NVIDIA L40S (48 GB)"
    },
    "glm-53-flash": {
      name: "GLM-5.3-Flash",
      scale: "321B (mHC-4 + KDA + NoPE-MLA)",
      repo: "zai-org/GLM-5.3-Flash",
      cardUrl: "https://huggingface.co/zai-org/GLM-5.3-Flash",
      gpu: "1x NVIDIA L40S (48 GB) / RTX 5080 (16 GB)"
    },
    "qwen38-flash": {
      name: "Qwen3.8 Flash Next",
      scale: "180B · 1M Context",
      repo: "Qwen/Qwen3.8-Flash-Next",
      cardUrl: "https://huggingface.co/Qwen/Qwen3.8-Flash-Next",
      gpu: "1x NVIDIA L4 (24 GB) / RTX 5080 (16 GB)"
    }
  };

  var state = {
    selectedPreset: "kimi-k2",
    unlockedKey: "",
    unlockedUser: ""
  };

  function byId(id) {
    return document.getElementById(id);
  }

  function selectPreset(rawId) {
    var key = String(rawId || "kimi-k2").toLowerCase();
    if (key === "glm5") key = "glm-5";
    if (key === "glm53" || key === "glm5.3" || key === "glm-5.3") key = "glm-53-flash";
    if (key === "muse" || key === "muse816" || key === "muse-spark-open") key = "muse-spark";
    if (key === "kimi" || key === "kimik2") key = "kimi-k2";
    if (key === "qwen" || key === "qwen3.8" || key === "qwen38") key = "qwen38-flash";
    if (!FRONTIER_PRESETS[key]) key = "kimi-k2";
    state.selectedPreset = key;

    var meta = FRONTIER_PRESETS[key];
    var opts = document.querySelectorAll("[data-preset-id]");
    for (var i = 0; i < opts.length; i++) {
      var active = opts[i].getAttribute("data-preset-id") === key;
      opts[i].classList.toggle("is-selected", active);
      opts[i].setAttribute("aria-pressed", active ? "true" : "false");
    }

    var elSummary = byId("cfg-model-summary");
    var elCardLink = byId("cfg-model-card");
    var elHfLaunch = byId("cfg-hf-launch");
    if (elSummary) {
      elSummary.textContent = meta.name + " · " + meta.scale + " · Recommended: " + meta.gpu;
    }
    if (elCardLink) elCardLink.href = meta.cardUrl;
    if (elHfLaunch && meta.repo) {
      elHfLaunch.href = HF_ENDPOINTS_BASE + encodeURIComponent(meta.repo);
    }
  }

  function setStarStatus(text, tone) {
    var box = byId("star-verify-status");
    if (!box) return;
    if (!text) {
      box.textContent = "";
      box.hidden = true;
      box.classList.remove("is-error", "is-success");
      return;
    }
    box.textContent = text;
    box.hidden = false;
    box.classList.toggle("is-error", tone === "error");
    box.classList.toggle("is-success", tone === "success");
  }

  function revealUnlockedKey(data) {
    var key = String(data.licenseKey || "");
    var username = String(data.username || "");
    var plan = String(data.plan || "Community Unlimited (32 concurrent users)");
    state.unlockedKey = key;
    state.unlockedUser = username;

    var panel = byId("star-unlocked-panel");
    var badge = byId("star-unlocked-badge");
    var keyNode = byId("unlocked-license-key");
    var copyBtn = byId("unlocked-license-copy");
    if (badge) badge.textContent = "★ @" + username + " · " + plan;
    if (keyNode) keyNode.textContent = key;
    if (copyBtn) copyBtn.setAttribute("data-copy", key);
    if (panel) panel.hidden = false;

    // Also update the Hugging Face Launch Card license row below
    var cfgKey = byId("cfg-license-key");
    var cfgHint = byId("cfg-license-hint");
    var cfgCopy = byId("cfg-license-copy");
    if (cfgKey) cfgKey.textContent = key;
    if (cfgHint) cfgHint.textContent = "(Unlocked 32-user community key)";
    if (cfgCopy) cfgCopy.setAttribute("data-copy", key);

    if (typeof window.OROCHI_APPLY_STAR_STATS === "function" && typeof data.stars === "number") {
      window.OROCHI_APPLY_STAR_STATS(data.stars, null);
    }
  }

  function handleStarVerifySubmit(event) {
    event.preventDefault();
    var input = byId("star-username-input");
    var btn = byId("star-verify-btn");
    if (!input) return;

    var clean = String(input.value || "").trim().replace(/^@/, "");
    if (!clean || !USERNAME_RE.test(clean)) {
      setStarStatus(
        "Enter a valid public GitHub username (letters, numbers, and hyphens only; no spaces or URLs).",
        "error"
      );
      input.focus();
      return;
    }

    if (btn) {
      btn.disabled = true;
      btn.textContent = "Verifying Star...";
    }
    setStarStatus("Checking live GitHub star for @" + clean + " on 1picassoai/orochi...", "info");

    fetch("/api/star-unlock", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json"
      },
      body: JSON.stringify({ username: clean })
    })
      .then(function (res) {
        return res
          .json()
          .catch(function () {
            return { ok: false, error: "Unexpected response from verifier." };
          })
          .then(function (data) {
            return { status: res.status, data: data };
          });
      })
      .then(function (result) {
        var data = result.data || {};
        if (result.status === 200 && data.ok && data.starred && data.licenseKey) {
          setStarStatus(
            "Star verified for @" + data.username + ". Your 32-user production key is unlocked below.",
            "success"
          );
          revealUnlockedKey(data);
        } else if (result.status === 200 && data.ok && data.starred === false) {
          setStarStatus(
            data.message ||
              "No star found yet for @" + clean + " on 1picassoai/orochi. Star the repo and click Verify again.",
            "error"
          );
        } else {
          setStarStatus(
            data.error || "Could not verify right now. Please wait a few seconds and try again.",
            "error"
          );
        }
      })
      .catch(function () {
        setStarStatus("Unable to reach the GitHub Star verifier. Please try again.", "error");
      })
      .then(function () {
        if (btn) {
          btn.disabled = false;
          btn.textContent = "Verify Star & Unlock 32-User Key";
        }
      });
  }

  function boot() {
    var params = new URLSearchParams(window.location.search);
    var queryModel = params.get("model");
    selectPreset(queryModel || "kimi-k2");

    var imgCode = byId("cfg-container-image");
    if (imgCode) imgCode.textContent = CONTAINER_IMAGE;

    var form = byId("star-unlock-form");
    if (form) {
      form.addEventListener("submit", handleStarVerifySubmit);
    }

    document.addEventListener("click", function (event) {
      var presetBtn = event.target.closest("[data-preset-id]");
      if (presetBtn) {
        selectPreset(presetBtn.getAttribute("data-preset-id"));
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
