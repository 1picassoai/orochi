(function () {
  "use strict";
  var KEY = "orochi_theme";
  var saved = null;
  try { saved = localStorage.getItem(KEY); } catch (_) {}
  var initial = (saved === "dark" || saved === "light") ? saved : "dark";

  document.documentElement.setAttribute("data-theme", initial);

  function updateButtons(theme) {
    var btns = document.querySelectorAll(".orochi-theme-btn");
    for (var i = 0; i < btns.length; i++) {
      btns[i].textContent = theme === "dark" ? "☀ Light" : "☾ Dark";
      btns[i].setAttribute("aria-label", theme === "dark" ? "Switch to light theme" : "Switch to dark theme");
      btns[i].setAttribute("title", theme === "dark" ? "Switch to light theme" : "Switch to dark theme");
    }
  }

  function toggleTheme() {
    var cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
    var next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem(KEY, next); } catch (_) {}
    updateButtons(next);
  }

  function mountToggle() {
    var host = document.querySelector(".nav-links")
      || document.querySelector("header .links")
      || document.querySelector("nav .links")
      || document.querySelector(".nav-inner")
      || document.querySelector("header");
    if (!host || host.querySelector(".orochi-theme-btn")) return;
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "orochi-theme-btn";
    btn.addEventListener("click", toggleTheme);
    host.appendChild(btn);
    updateButtons(document.documentElement.getAttribute("data-theme"));
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountToggle);
  } else {
    mountToggle();
  }
})();
