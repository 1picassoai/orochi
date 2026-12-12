(function () {
  try {
    if (localStorage.getItem("orochi_ignore_me") === "1") return;
    if (navigator.webdriver) return;
    if (window.outerWidth === 0 && window.outerHeight === 0) return;
  } catch (_) {}

  var q = new URLSearchParams(window.location.search);
  var src = q.get("utm_source") || "";
  var cmp = q.get("utm_campaign") || "";
  var cnt = q.get("utm_content") || "";
  try {
    if (src || cmp || cnt) {
      sessionStorage.setItem("orochi_utm", JSON.stringify({ s: src, c: cmp, t: cnt }));
    } else {
      var saved = JSON.parse(sessionStorage.getItem("orochi_utm") || "null");
      if (saved) { src = saved.s || ""; cmp = saved.c || ""; cnt = saved.t || ""; }
    }
  } catch (_) {}

  var base = {
    page: window.location.pathname || "/",
    utm_source: src,
    utm_campaign: cmp,
    utm_content: cnt,
    ref: document.referrer || "",
    device: window.innerWidth <= 820 ? "mobile" : "desktop",
  };
  function send(ev) {
    try {
      var body = JSON.stringify(Object.assign({}, base, { event: ev }));
      if (navigator.sendBeacon) {
        navigator.sendBeacon("/api/hit", new Blob([body], { type: "application/json" }));
      } else {
        fetch("/api/hit", { method: "POST", headers: { "Content-Type": "application/json" }, body: body, keepalive: true }).catch(function () {});
      }
    } catch (_) {}
  }
  send("pageview");

  // Verified human signal: real pointer/touch/key interaction OR >=3s active dwell
  var humanSent = false;
  function markHuman() {
    if (humanSent) return;
    humanSent = true;
    send("human_active");
  }
  window.addEventListener("pointermove", markHuman, { once: true, passive: true });
  window.addEventListener("touchstart", markHuman, { once: true, passive: true });
  window.addEventListener("keydown", markHuman, { once: true, passive: true });
  setTimeout(function () { if (!document.hidden) markHuman(); }, 3000);

  var scrolled = false;
  window.addEventListener("scroll", function () {
    markHuman();
    if (scrolled) return;
    var h = document.documentElement.scrollHeight - window.innerHeight;
    if (h > 200 && window.scrollY / h >= 0.48) {
      scrolled = true;
      send("scroll_50");
    }
  }, { passive: true });
  document.addEventListener("click", function (e) {
    markHuman();
    var a = e.target && e.target.closest ? e.target.closest("a") : null;
    if (!a) return;
    var href = (a.getAttribute("href") || "").toLowerCase();
    if (href.indexOf(".csv") !== -1 || href.indexOf(".json") !== -1) send("click_csv");
    else if (href.indexOf("github.com/sponsors") !== -1) send("click_sponsor");
    else if (href.indexOf("github.com/") !== -1) send("click_github");
    else if (href.indexOf("benchmarks.html") !== -1) send("click_benchmarks");
    else if (href.indexOf("models.html") !== -1) send("click_models");
    else if (href.indexOf("mailto:") !== -1 || href === "#teams") send("click_teams");
  }, true);
})();
