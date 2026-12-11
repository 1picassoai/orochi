(function () {
  var q = new URLSearchParams(window.location.search);
  var base = {
    page: window.location.pathname || "/",
    utm_source: q.get("utm_source") || "",
    utm_campaign: q.get("utm_campaign") || "",
    utm_content: q.get("utm_content") || "",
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
  var scrolled = false;
  window.addEventListener("scroll", function () {
    if (scrolled) return;
    var h = document.documentElement.scrollHeight - window.innerHeight;
    if (h > 200 && window.scrollY / h >= 0.48) {
      scrolled = true;
      send("scroll_50");
    }
  }, { passive: true });
  document.addEventListener("click", function (e) {
    var a = e.target && e.target.closest ? e.target.closest("a") : null;
    if (!a) return;
    var href = (a.getAttribute("href") || "").toLowerCase();
    if (href.indexOf("github.com/sponsors") !== -1) send("click_sponsor");
    else if (href.indexOf("github.com/") !== -1) send("click_github");
    else if (href.indexOf("models.html") !== -1) send("click_models");
    else if (href.indexOf("mailto:") !== -1 || href === "#teams") send("click_teams");
  }, true);
})();
