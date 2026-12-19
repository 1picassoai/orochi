(function () {
  var KEY = "orochi_theme";
  var saved = null;
  try { saved = localStorage.getItem(KEY); } catch (_) {}
  var initial = (saved === "dark" || saved === "light")
    ? saved
    : (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");

  document.documentElement.setAttribute("data-theme", initial);

  var css = [
    ':root[data-theme="dark"] {',
    '  --paper: #11100E;',
    '  --sheet: #191714;',
    '  --sheet-2: #221F1B;',
    '  --ink: #ECE6DA;',
    '  --ink-soft: #B9B0A2;',
    '  --ink-muted: #8A8175;',
    '  --rule: #2E2A24;',
    '  --rule-dark: #4F463B;',
    '  --vermilion: #E85D35;',
    '  --vermilion-dark: #C94825;',
    '  --pine: #4BB58A;',
    '  color-scheme: dark;',
    '}',
    ':root[data-theme="dark"] body {',
    '  background-image: linear-gradient(to right, rgba(236, 230, 218, 0.04) 1px, transparent 1px), linear-gradient(to bottom, rgba(236, 230, 218, 0.04) 1px, transparent 1px) !important;',
    '}',
    ':root[data-theme="dark"] .nav, :root[data-theme="dark"] header.topbar, :root[data-theme="dark"] .topbar {',
    '  background: rgba(17, 16, 14, 0.92) !important;',
    '  border-color: var(--rule) !important;',
    '}',
    ':root[data-theme="dark"] .nav-cta {',
    '  background: #ECE6DA !important; color: #11100E !important;',
    '}',
    ':root[data-theme="dark"] .nav-cta:hover {',
    '  background: var(--vermilion) !important; color: #FFFFFF !important;',
    '}',
    ':root[data-theme="dark"] .star-banner {',
    '  background: linear-gradient(135deg, #241D12 0%, #2C2111 100%) !important;',
    '  color: #F4EFE4 !important;',
    '  border-color: #D97706 !important;',
    '  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45) !important;',
    '}',
    ':root[data-theme="dark"] .star-banner h3 { color: #FEF3C7 !important; }',
    ':root[data-theme="dark"] .star-banner p { color: #D4C8B5 !important; }',
    ':root[data-theme="dark"] .sketch-frame { background: #191714 !important; border-color: #2E2A24 !important; }',
    ':root[data-theme="dark"] .sketch-frame img { filter: brightness(0.9) contrast(1.04); }',
    ':root[data-theme="dark"] pre, :root[data-theme="dark"] code { border-color: #2E2A24; }',
    ':root[data-theme="dark"] pre { background: #0B0A09 !important; color: #ECE6DA !important; }',
    ':root[data-theme="dark"] .code-card, :root[data-theme="dark"] .pillar, :root[data-theme="dark"] .stat-box, :root[data-theme="dark"] .card, :root[data-theme="dark"] table {',
    '  background: var(--sheet); border-color: var(--rule);',
    '}',
    ':root[data-theme="dark"] th { background: var(--sheet-2) !important; color: var(--ink) !important; }',
    ':root[data-theme="dark"] td, :root[data-theme="dark"] th { border-color: var(--rule) !important; }',
    ':root[data-theme="dark"] .copy-btn { background: var(--sheet-2); color: var(--ink); border-color: var(--rule-dark); }',
    '.orochi-theme-btn {',
    '  display: inline-flex; align-items: center; gap: 5px;',
    '  font-family: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace;',
    '  font-size: 12px; font-weight: 600; line-height: 1;',
    '  padding: 6px 10px; border-radius: 2px; cursor: pointer;',
    '  background: var(--sheet); color: var(--ink);',
    '  border: 1px solid var(--rule-dark);',
    '  transition: border-color 0.14s ease, color 0.14s ease, background 0.14s ease;',
    '}',
    '.orochi-theme-btn:hover { border-color: var(--vermilion); color: var(--vermilion); }'
  ].join("\n");

  var style = document.createElement("style");
  style.id = "orochi-theme-style";
  style.textContent = css;
  (document.head || document.documentElement).appendChild(style);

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
