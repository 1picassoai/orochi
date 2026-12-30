(function () {
  "use strict";
  var paused = false;
  var btn = document.getElementById("pauseBtn");
  if (!btn) return;
  btn.addEventListener("click", function () {
    paused = !paused;
    document.querySelectorAll(".anim, .stamp").forEach(function (el) {
      el.classList.toggle("is-paused", paused);
    });
    btn.textContent = paused ? "Resume Ink" : "Pause Ink";
  });
})();
