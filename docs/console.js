(function () {
  "use strict";

  var CONTAINER_IMAGE = "ghcr.io/1picassoai/orochi-serve-public:latest";
  var USERNAME_RE = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,37}[a-zA-Z0-9])?$/;

  var FRONTIER_PRESETS = {
    "kimi-k2": {
      name: "1T Kimi-K2",
      scale: "1,026B",
      repo: "moonshotai/Kimi-K2-Instruct",
      cardUrl: "https://huggingface.co/moonshotai/Kimi-K2-Instruct",
      gpu: "Quantized GGUF · Tiered GPU VRAM + Host RAM / NVMe expert streaming"
    },
    "muse-spark": {
      name: "816B Muse-Spark-Open",
      scale: "816B · 1M Context",
      repo: "unsloth/Muse-Spark-Open-816B-A42B-GGUF",
      cardUrl: "https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-GGUF",
      gpu: "Quantized GGUF · Tiered GPU VRAM + Host RAM / NVMe expert streaming"
    },
    "deepseek-v41": {
      name: "763B DeepSeek-V4.1",
      scale: "763B",
      repo: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
      cardUrl: "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
      gpu: "Quantized GGUF · Tiered GPU VRAM + Host RAM / NVMe expert streaming"
    },
    "glm-5": {
      name: "744B GLM-5",
      scale: "744B",
      repo: "zai-org/GLM-5",
      cardUrl: "https://huggingface.co/zai-org/GLM-5",
      gpu: "Quantized GGUF · Tiered GPU VRAM + Host RAM / NVMe expert streaming"
    },
    "deepseek-r1": {
      name: "671B DeepSeek-R1",
      scale: "671B",
      repo: "deepseek-ai/DeepSeek-R1-0528",
      cardUrl: "https://huggingface.co/deepseek-ai/DeepSeek-R1-0528",
      gpu: "Quantized GGUF · Tiered GPU VRAM + Host RAM / NVMe expert streaming"
    },
    "glm-53-flash": {
      name: "321B GLM-5.3-Flash",
      scale: "321B (mHC-4 + KDA + NoPE-MLA)",
      repo: "zai-org/GLM-5.3-Flash",
      cardUrl: "https://huggingface.co/zai-org/GLM-5.3-Flash",
      gpu: "Quantized GGUF · Tiered GPU VRAM + Host RAM / NVMe expert streaming"
    },
    "qwen38-flash": {
      name: "180B Qwen3.8 Flash",
      scale: "180B · 1M Context",
      repo: "Qwen/Qwen3.8-Flash-Next",
      cardUrl: "https://huggingface.co/Qwen/Qwen3.8-Flash-Next",
      gpu: "Quantized 4-bit S4 · Tiered GPU VRAM + Host RAM / NVMe expert streaming"
    }
  };

  var state = {
    selectedPreset: "kimi-k2",
    selectedPlatform: "local",
    unlockedKey: "",
    unlockedUser: ""
  };

  function byId(id) {
    return document.getElementById(id);
  }

  function normalizePlatform(raw) {
    var key = String(raw || "").toLowerCase().trim();
    if (key === "vast" || key === "vastai" || key === "vast.ai" || key === "cloud" || key === "runpod" || key === "lambda") {
      return "vast";
    }
    if (key === "docker" || key === "ghcr" || key === "k8s" || key === "kubernetes" || key === "registry" || key === "container") {
      return "docker";
    }
    return "local";
  }

  function syncDockerCommand() {
    var meta = FRONTIER_PRESETS[state.selectedPreset] || FRONTIER_PRESETS["kimi-k2"];
    var licenseVal = state.unlockedKey || "trial";
    var oneLine =
      "docker run --gpus all -p 8080:8080 -e OROCHI_MODEL=" +
      meta.repo +
      " -e OROCHI_LICENSE_KEY=" +
      licenseVal +
      " " +
      CONTAINER_IMAGE;
    var multiLine =
      "docker run --gpus all -p 8080:8080 \\\n  -e OROCHI_MODEL=" +
      meta.repo +
      " \\\n  -e OROCHI_LICENSE_KEY=" +
      licenseVal +
      " \\\n  " +
      CONTAINER_IMAGE;

    var codeNode = byId("cfg-docker-run-code");
    var copyBtn = byId("cfg-docker-run-copy");
    if (codeNode) codeNode.textContent = multiLine;
    if (copyBtn) copyBtn.setAttribute("data-copy", oneLine);
  }

  function selectPlatform(rawPlatform) {
    var tabs = document.querySelectorAll("[data-deploy-tab]");
    var panels = document.querySelectorAll("[data-deploy-panel]");
    if (!tabs.length || !panels.length) return;

    var key = normalizePlatform(rawPlatform);
    state.selectedPlatform = key;

    for (var i = 0; i < tabs.length; i++) {
      var isActive = tabs[i].getAttribute("data-deploy-tab") === key;
      tabs[i].classList.toggle("is-active", isActive);
      tabs[i].setAttribute("aria-selected", isActive ? "true" : "false");
    }

    for (var j = 0; j < panels.length; j++) {
      var show = panels[j].getAttribute("data-deploy-panel") === key;
      panels[j].hidden = !show;
    }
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
    var elModelRepo = byId("cfg-model-repo");
    var elModelRepoCopy = byId("cfg-model-repo-copy");
    var elVastEnv = byId("vast-model-env");
    var elVastEnvCopy = byId("vast-model-env-copy");

    if (elSummary) {
      elSummary.textContent = meta.name + " · " + meta.scale + " · " + meta.gpu;
    }
    if (elCardLink) elCardLink.href = meta.cardUrl;
    if (elModelRepo && meta.repo) elModelRepo.textContent = meta.repo;
    if (elModelRepoCopy && meta.repo) elModelRepoCopy.setAttribute("data-copy", meta.repo);
    if (elVastEnv && meta.repo) elVastEnv.textContent = "OROCHI_MODEL=" + meta.repo;
    if (elVastEnvCopy && meta.repo) {
      elVastEnvCopy.setAttribute("data-copy", "OROCHI_MODEL=" + meta.repo);
    }

    syncDockerCommand();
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
    var plan = String(data.plan || "Community Key (Up to 32 concurrent users)");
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

    var cfgKey = byId("cfg-license-key");
    var cfgHint = byId("cfg-license-hint");
    var cfgCopy = byId("cfg-license-copy");
    if (cfgKey) cfgKey.textContent = key;
    if (cfgHint) cfgHint.textContent = "(Up to 32 concurrent users ready)";
    if (cfgCopy) cfgCopy.setAttribute("data-copy", key);

    syncDockerCommand();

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
      btn.textContent = "Verifying...";
    }
    setStarStatus("Checking public GitHub stargazer record for @" + clean + " on 1picassoai/orochi...", "info");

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
            "Verified for @" + data.username + ". Your 32-user community key is ready below.",
            "success"
          );
          revealUnlockedKey(data);
        } else if (result.status === 200 && data.ok && data.starred === false) {
          setStarStatus(
            data.message ||
              "No public star record found yet for @" + clean + " on 1picassoai/orochi.",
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
        setStarStatus("Unable to reach the community key verifier. Please try again.", "error");
      })
      .then(function () {
        if (btn) {
          btn.disabled = false;
          btn.textContent = "Verify & Issue 32-User Key";
        }
      });
  }

  function boot() {
    var params = new URLSearchParams(window.location.search);
    var queryModel = params.get("model");
    var queryPlatform = params.get("platform") || window.location.hash.replace(/^#/, "");
    selectPreset(queryModel || "kimi-k2");
    if (queryPlatform) {
      selectPlatform(queryPlatform);
    } else if (queryModel) {
      selectPlatform("docker");
    } else {
      selectPlatform("local");
    }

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
        return;
      }

      var tabBtn = event.target.closest("[data-deploy-tab]");
      if (tabBtn) {
        selectPlatform(tabBtn.getAttribute("data-deploy-tab"));
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
