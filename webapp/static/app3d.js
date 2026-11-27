/* Fraud Sentinel · Holo Vault interactions: theme toggle, 3D tilt, login scene. No libraries. */
(function () {
  "use strict";
  var reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  var fine = matchMedia("(pointer: fine)").matches;

  /* ---------- Theme toggle ---------- */
  var tbtn = document.getElementById("theme");
  if (tbtn) {
    var label = function () {
      var d = document.documentElement.dataset.theme ||
        (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
      tbtn.textContent = d === "dark" ? "☀ Light" : "☾ Dark";
    };
    label();
    tbtn.addEventListener("click", function () {
      var d = document.documentElement,
        cur = d.dataset.theme || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"),
        next = cur === "dark" ? "light" : "dark";
      d.dataset.theme = next;
      try { localStorage.setItem("fs-theme", next); } catch (e) {}
      label();
    });
  }

  /* ---------- 3D tilt on KPI slabs and [data-tilt] ---------- */
  document.querySelectorAll(".kpi").forEach(function (el) { el.setAttribute("data-tilt", ""); });
  if (!reduce && fine) {
    document.querySelectorAll("[data-tilt]").forEach(function (el) {
      if (!el.querySelector(".glare")) {
        var g = document.createElement("span"); g.className = "glare"; el.appendChild(g);
      }
      var max = parseFloat(el.dataset.tilt) || 9;
      el.addEventListener("pointermove", function (e) {
        var r = el.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
        el.style.setProperty("--ry", ((x - 0.5) * max * 2).toFixed(2) + "deg");
        el.style.setProperty("--rx", ((0.5 - y) * max * 2).toFixed(2) + "deg");
        el.style.setProperty("--gx", (x * 100).toFixed(1) + "%");
        el.style.setProperty("--gy", (y * 100).toFixed(1) + "%");
      });
      el.addEventListener("pointerleave", function () {
        el.style.setProperty("--rx", "0deg"); el.style.setProperty("--ry", "0deg");
      });
    });
  }

  /* ---------- Login: 3D card ---------- */
  var card = document.getElementById("card3d");
  var art = document.querySelector(".auth .art");
  if (card && art) {
    var ha = 0;
    (function holo() {
      ha = (ha + 0.6) % 360;
      card.style.setProperty("--ha", ha + "deg");
      if (!reduce) requestAnimationFrame(holo);
    })();
    if (!reduce && fine) {
      document.addEventListener("pointermove", function (e) {
        var r = art.getBoundingClientRect();
        var x = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1);
        var y = Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1);
        card.classList.add("track");
        card.style.setProperty("--ry", ((x - 0.5) * 40).toFixed(1) + "deg");
        card.style.setProperty("--rx", ((0.5 - y) * 26).toFixed(1) + "deg");
        clearTimeout(card._t);
        card._t = setTimeout(function () { card.classList.remove("track"); }, 140);
      });
    }
    var pw = document.getElementById("password");
    if (pw) {   // flip to the back while the password is being typed
      pw.addEventListener("focus", function () { card.classList.remove("track"); card.classList.add("flipped"); });
      pw.addEventListener("blur", function () { card.classList.remove("track"); card.classList.remove("flipped"); });
    }
  }

  /* ---------- Login: 3D transaction stream ---------- */
  var cv = document.getElementById("stream");
  if (cv && !reduce) {
    var ctx = cv.getContext("2d"), W, H, dpr = Math.min(devicePixelRatio || 1, 2), pts = [], N = 260;
    var resize = function () { W = cv.width = cv.offsetWidth * dpr; H = cv.height = cv.offsetHeight * dpr; };
    resize(); addEventListener("resize", resize);
    var spawn = function (p, far) {
      p.x = (Math.random() - 0.5) * 9; p.y = (Math.random() - 0.5) * 5.5;
      p.z = far ? 12 : Math.random() * 12 + 0.5;
      p.f = Math.random() < 0.035; p.caught = false; p.v = 0.025 + Math.random() * 0.03;
      return p;
    };
    for (var i = 0; i < N; i++) pts.push(spawn({}, false));
    var SCAN = 3.2;   // depth of the "model" scanning plane
    var frame = function () {
      ctx.clearRect(0, 0, W, H);
      var cx = W / 2, cy = H * 0.56, fov = Math.min(W, H) * 0.55;
      // scanning plane outline
      var s = fov / SCAN, pw = 1.6 * s, ph = 1.0 * s;
      ctx.strokeStyle = "rgba(242,196,90,.18)"; ctx.lineWidth = 1 * dpr;
      ctx.strokeRect(cx - pw, cy - ph, pw * 2, ph * 2);
      // floor grid lines receding
      ctx.strokeStyle = "rgba(79,216,194,.07)";
      for (var gx = -6; gx <= 6; gx++) {
        ctx.beginPath();
        ctx.moveTo(cx + gx * fov / 0.8, cy + 3.2 * fov / 0.8);
        ctx.lineTo(cx + gx * fov / 12, cy + 3.2 * fov / 12); ctx.stroke();
      }
      pts.sort(function (a, b) { return b.z - a.z; });
      for (var k = 0; k < pts.length; k++) {
        var p = pts[k];
        p.z -= p.v;
        if (p.z < 0.3) { spawn(p, true); continue; }
        if (p.f && !p.caught && p.z < SCAN) p.caught = true;
        var sc = fov / p.z, X = cx + p.x * sc, Y = cy + p.y * sc;
        var a = Math.min(1, (12 - p.z) / 6);
        if (p.f) {
          var r = (p.caught ? 4.2 : 3) * dpr * (3 / Math.max(p.z, 0.8));
          ctx.fillStyle = "rgba(255,93,108," + a + ")";
          ctx.beginPath(); ctx.arc(X, Y, r, 0, 6.3); ctx.fill();
          if (p.caught) {
            ctx.strokeStyle = "rgba(255,93,108," + (a * 0.6) + ")"; ctx.lineWidth = 1.5 * dpr;
            ctx.beginPath(); ctx.arc(X, Y, r * 2.6, 0, 6.3); ctx.stroke();
          }
        } else {
          var rr = 1.4 * dpr * (3 / Math.max(p.z, 0.8));
          ctx.fillStyle = "rgba(140,200,205," + (a * 0.55) + ")";
          ctx.beginPath(); ctx.arc(X, Y, Math.min(rr, 4 * dpr), 0, 6.3); ctx.fill();
        }
      }
      requestAnimationFrame(frame);
    };
    frame();
  }
})();
