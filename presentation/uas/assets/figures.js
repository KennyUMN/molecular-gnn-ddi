/* Interactive figures for the PharmaGNN deck: the parameter stack, the real
 * molecule soft-group heatmap, and the cross-attention grid. Registered as
 * per-slide hooks on window.__D.hooks, called by deck.js on enter/step. */
(function () {
  "use strict";
  var D = window.__D;
  var demo = D.demo;
  var EL_COLOR = { C: "#AFBBC2", N: "#6E8FE0", O: "#D9544D", S: "#EBC75F", F: "#5FBF77", Cl: "#5FBF77", Br: "#E0813C", I: "#B07FD9", P: "#E0813C" };

  function mix(t) {
    // teal ramp over the deck background, for assignment weights in [0,1]
    var a = [25, 34, 39], b = [55, 182, 164];
    return "rgb(" + a.map(function (v, i) { return Math.round(v + (b[i] - v) * t); }).join(",") + ")";
  }

  /* ---- parameter stack ---- */
  D.hooks = D.hooks || {};
  D.hooks.anatomi = {
    enter: function (root) {
      if (root.dataset.wired) return;
      root.dataset.wired = "1";
      var info = root.querySelector(".blkinfo");
      var blocks = Array.prototype.slice.call(root.querySelectorAll(".blk"));
      blocks.forEach(function (b) {
        b.addEventListener("click", function () {
          blocks.forEach(function (o) { o.classList.toggle("sel", o === b); });
          info.innerHTML = b.dataset.info;
        });
      });
      if (blocks.length) { blocks[0].classList.add("sel"); info.innerHTML = blocks[0].dataset.info; }
    }
  };

  /* ---- molecule heatmap ---- */
  function molSvg(mol, group) {
    var lo = 0, hi = 1;
    if (group != null) {
      var ws = mol.assign.map(function (a) { return a[group]; });
      lo = Math.min.apply(null, ws); hi = Math.max.apply(null, ws);
      if (hi - lo < 1e-6) { hi = lo + 1e-6; }
    }
    var pad = 1.1, xs = mol.atoms.map(function (a) { return a.x; }), ys = mol.atoms.map(function (a) { return a.y; });
    var x0 = Math.min.apply(null, xs) - pad, x1 = Math.max.apply(null, xs) + pad;
    var y0 = Math.min.apply(null, ys) - pad, y1 = Math.max.apply(null, ys) + pad;
    var w = x1 - x0, h = y1 - y0;
    var P = mol.atoms.map(function (a) { return { x: a.x - x0, y: y1 - a.y }; });
    var out = ['<svg viewBox="0 0 ' + w.toFixed(2) + " " + h.toFixed(2) + '" preserveAspectRatio="xMidYMid meet">'];
    mol.bonds.forEach(function (b) {
      var p = P[b[0]], q = P[b[1]];
      var dbl = b[2] === "DOUBLE" || b[2] === "AROMATIC";
      out.push('<line x1="' + p.x.toFixed(3) + '" y1="' + p.y.toFixed(3) + '" x2="' + q.x.toFixed(3) +
        '" y2="' + q.y.toFixed(3) + '" stroke="#36454E" stroke-width="' + (dbl ? .13 : .08) + '" />');
    });
    mol.atoms.forEach(function (a, i) {
      var t = group == null ? 0 : (mol.assign[i][group] - lo) / (hi - lo);
      var r = group == null ? .22 : .18 + .22 * t;
      out.push('<circle cx="' + P[i].x.toFixed(3) + '" cy="' + P[i].y.toFixed(3) + '" r="' + r.toFixed(3) +
        '" fill="' + (group == null ? "#192227" : mix(t)) + '" stroke="' +
        (EL_COLOR[a.el] || "#AFBBC2") + '" stroke-width="0.055" />');
      if (a.el !== "C") {
        out.push('<text x="' + P[i].x.toFixed(3) + '" y="' + (P[i].y + .12).toFixed(3) +
          '" font-size="0.3" text-anchor="middle" fill="' + (EL_COLOR[a.el] || "#E8EDF0") + '">' + a.el + "</text>");
      }
    });
    out.push("</svg>");
    return out.join("");
  }

  D.hooks.demo = {
    enter: function (root) {
      if (root.dataset.wired) return;
      root.dataset.wired = "1";
      var group = 0;
      var slots = Array.prototype.slice.call(root.querySelectorAll(".mol [data-slot]"));
      var btns = Array.prototype.slice.call(root.querySelectorAll(".heat button"));
      function draw() {
        slots.forEach(function (slot, i) { slot.innerHTML = molSvg(demo.molecules[i], group); });
        btns.forEach(function (b, i) { b.classList.toggle("on", i === group); });
      }
      btns.forEach(function (b, i) {
        b.addEventListener("click", function () { group = i; draw(); });
      });
      draw();
    }
  };

  /* ---- cross-attention grid colouring ---- */
  D.hooks.cross = {
    enter: function (root) {
      Array.prototype.slice.call(root.querySelectorAll(".cross td.c")).forEach(function (td) {
        var v = parseFloat(td.dataset.v);
        td.style.background = mix(Math.min(1, (v - 0.1) / 0.25));
        td.style.color = v > 0.28 ? "#0E1316" : "#AFBBC2";
      });
    }
  };
})();
