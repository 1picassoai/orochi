(function () {
  "use strict";
  var activeTier = "all";
  var rows = Array.prototype.slice.call(document.querySelectorAll("#denseTable tbody tr"));
  var search = document.getElementById("modelSearch");

  function applyFilter() {
    var q = (search && search.value ? search.value : "").toLowerCase().trim();
    rows.forEach(function (r) {
      var tOk = activeTier === "all" || r.getAttribute("data-tier") === activeTier;
      var qOk = !q || r.textContent.toLowerCase().indexOf(q) !== -1;
      r.classList.toggle("is-hidden", !(tOk && qOk));
    });
  }

  document.querySelectorAll("#tierPills .pill-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      document.querySelectorAll("#tierPills .pill-btn").forEach(function (b) { b.classList.remove("active"); });
      btn.classList.add("active");
      activeTier = btn.getAttribute("data-tier") || "all";
      applyFilter();
    });
  });

  if (search) search.addEventListener("input", applyFilter);

  document.querySelectorAll(".copy-cmd").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var cmd = btn.getAttribute("data-cmd");
      if (!cmd) return;
      var orig = btn.textContent;
      var done = function () {
        btn.textContent = "Copied ✓";
        window.setTimeout(function () { btn.textContent = orig; }, 1400);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(cmd).then(done).catch(done);
      } else {
        done();
      }
    });
  });
})();
