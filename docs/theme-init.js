(function () {
  "use strict";
  try {
    var t = localStorage.getItem("orochi_theme_v4");
    document.documentElement.setAttribute("data-theme", t === "light" ? "light" : "dark");
  } catch (_) {
    document.documentElement.setAttribute("data-theme", "dark");
  }
})();
