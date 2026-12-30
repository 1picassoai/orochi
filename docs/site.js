(function () {
  "use strict";

  var THEME_KEY = "orochi_theme_v4";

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

  // Interactive Frontier Lineup Spec Bar (Home Page)
  var FRONTIER_MODELS = {
    "kimi-k2": {
      name: "Kimi-K2 / K2.5",
      scale: "1T (1,026B)",
      repo: "moonshotai/Kimi-K2-Instruct",
      cardUrl: "https://huggingface.co/moonshotai/Kimi-K2-Instruct",
      gpu: "1x NVIDIA H100 / L40S",
      deployHref: "/deploy?model=kimi-k2"
    },
    "deepseek-v41": {
      name: "DeepSeek-V4.1",
      scale: "763B",
      repo: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
      cardUrl: "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
      gpu: "1x NVIDIA L40S / H100",
      deployHref: "/deploy?model=deepseek-v41"
    },
    "glm-5": {
      name: "GLM-5",
      scale: "744B",
      repo: "zai-org/GLM-5",
      cardUrl: "https://huggingface.co/zai-org/GLM-5",
      gpu: "1x NVIDIA L40S / H100",
      deployHref: "/deploy?model=glm-5"
    },
    "deepseek-r1": {
      name: "DeepSeek-R1 / V3",
      scale: "671B",
      repo: "deepseek-ai/DeepSeek-R1-0528",
      cardUrl: "https://huggingface.co/deepseek-ai/DeepSeek-R1-0528",
      gpu: "1x NVIDIA L40S / H100",
      deployHref: "/deploy?model=deepseek-r1"
    }
  };

  function selectFrontierCard(modelId) {
    var meta = FRONTIER_MODELS[modelId];
    if (!meta) return;

    var cards = document.querySelectorAll("[data-frontier-card]");
    for (var i = 0; i < cards.length; i++) {
      var active = cards[i].getAttribute("data-frontier-card") === modelId;
      cards[i].classList.toggle("is-selected", active);
      cards[i].setAttribute("aria-pressed", active ? "true" : "false");
    }

    var elName = document.getElementById("spec-model-name");
    var elScale = document.getElementById("spec-model-scale");
    var elGpu = document.getElementById("spec-model-gpu");
    var elCard = document.getElementById("spec-model-card");
    var elDeploy = document.getElementById("spec-model-deploy");

    if (elName) elName.textContent = meta.name;
    if (elScale) elScale.textContent = meta.scale;
    if (elGpu) elGpu.textContent = meta.gpu;
    if (elCard) elCard.href = meta.cardUrl;
    if (elDeploy) {
      elDeploy.href = meta.deployHref;
      elDeploy.textContent = "Deploy " + meta.name.split(" ")[0];
    }
  }

  document.addEventListener("click", function (event) {
    if (event.target.closest("a")) return;
    var card = event.target.closest("[data-frontier-card]");
    if (!card) return;
    selectFrontierCard(card.getAttribute("data-frontier-card"));
  });

  document.addEventListener("keydown", function (event) {
    if (event.key !== "Enter" && event.key !== " ") return;
    if (event.target.closest("a")) return;
    var card = event.target.closest("[data-frontier-card]");
    if (!card) return;
    event.preventDefault();
    selectFrontierCard(card.getAttribute("data-frontier-card"));
  });
})();
