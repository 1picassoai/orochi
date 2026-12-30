(function () {
  "use strict";
  var dest = "https://github.com/1picassoai/orochi";
  try {
    var q = new URLSearchParams(window.location.search);
    var src = q.get("src") || q.get("utm_source") || "x_comic";
    var cmp = q.get("c") || q.get("utm_campaign") || "hold_my_tea";
    var body = JSON.stringify({
      event: "click_github",
      page: "/go",
      utm_source: src,
      utm_campaign: cmp,
      utm_content: "direct_go",
      ref: document.referrer || "",
      device: window.innerWidth <= 820 ? "mobile" : "desktop"
    });
    if (navigator.sendBeacon) {
      navigator.sendBeacon("/api/hit", new Blob([body], { type: "application/json" }));
    } else {
      fetch("/api/hit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: body,
        keepalive: true
      }).catch(function () {});
    }
  } catch (_) {}
  window.setTimeout(function () {
    window.location.replace(dest);
  }, 80);
})();
