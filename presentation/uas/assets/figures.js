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

  /* ---- molecule heatmap ----
   * group: index of a soft group, or null for a flat skeleton.
   * opts.heat: per-atom value in [0,1] that overrides the group colouring.
   * opts.sel: atom index to ring. opts.pick: emit clickable hit circles.
   * opts.arrows: [{from, to, w, label}] drawn as incoming messages. */
  function molLayout(mol, pad) {
    var xs = mol.atoms.map(function (a) { return a.x; });
    var ys = mol.atoms.map(function (a) { return a.y; });
    var x0 = Math.min.apply(null, xs) - pad, x1 = Math.max.apply(null, xs) + pad;
    var y0 = Math.min.apply(null, ys) - pad, y1 = Math.max.apply(null, ys) + pad;
    return {
      w: x1 - x0, h: y1 - y0,
      P: mol.atoms.map(function (a) { return { x: a.x - x0, y: y1 - a.y }; })
    };
  }

  function molSvg(mol, group, opts) {
    opts = opts || {};
    var heat = opts.heat || null;
    var lo = 0, hi = 1;
    if (heat == null && group != null) {
      var ws = mol.assign.map(function (a) { return a[group]; });
      lo = Math.min.apply(null, ws); hi = Math.max.apply(null, ws);
      if (hi - lo < 1e-6) { hi = lo + 1e-6; }
    }
    var L = molLayout(mol, 1.1), P = L.P;
    var out = ['<svg viewBox="0 0 ' + L.w.toFixed(2) + " " + L.h.toFixed(2) +
      '" preserveAspectRatio="xMidYMid meet">'];
    mol.bonds.forEach(function (b) {
      var p = P[b[0]], q = P[b[1]];
      var dbl = b[2] === "DOUBLE" || b[2] === "AROMATIC";
      out.push('<line x1="' + p.x.toFixed(3) + '" y1="' + p.y.toFixed(3) + '" x2="' + q.x.toFixed(3) +
        '" y2="' + q.y.toFixed(3) + '" stroke="#36454E" stroke-width="' + (dbl ? .13 : .08) + '" />');
    });
    (opts.arrows || []).forEach(function (ar) {
      var p = P[ar.from], q = P[ar.to];
      var dx = q.x - p.x, dy = q.y - p.y, len = Math.sqrt(dx * dx + dy * dy) || 1;
      var ux = dx / len, uy = dy / len;
      var sx = p.x + ux * 0.3, sy = p.y + uy * 0.3;
      var ex = q.x - ux * 0.42, ey = q.y - uy * 0.42;
      var wdt = 0.05 + 0.26 * ar.w;
      out.push('<line x1="' + sx.toFixed(3) + '" y1="' + sy.toFixed(3) + '" x2="' + ex.toFixed(3) +
        '" y2="' + ey.toFixed(3) + '" stroke="#37B6A4" stroke-opacity="0.9" stroke-width="' +
        wdt.toFixed(3) + '" stroke-linecap="round" />');
      out.push('<polygon points="' + [
        [ex, ey], [ex - ux * .22 - uy * .11, ey - uy * .22 + ux * .11],
        [ex - ux * .22 + uy * .11, ey - uy * .22 - ux * .11]
      ].map(function (pt) { return pt[0].toFixed(3) + "," + pt[1].toFixed(3); }).join(" ") +
        '" fill="#37B6A4" />');
      if (ar.label) {
        out.push('<text x="' + ((sx + ex) / 2).toFixed(3) + '" y="' + ((sy + ey) / 2 - .12).toFixed(3) +
          '" font-size="0.26" text-anchor="middle" fill="#8FE3D6">' + ar.label + "</text>");
      }
    });
    mol.atoms.forEach(function (a, i) {
      var t = heat ? heat[i] : (group == null ? 0 : (mol.assign[i][group] - lo) / (hi - lo));
      var flat = heat == null && group == null;
      var r = flat ? .22 : .18 + .22 * t;
      out.push('<circle cx="' + P[i].x.toFixed(3) + '" cy="' + P[i].y.toFixed(3) + '" r="' + r.toFixed(3) +
        '" fill="' + (flat ? "#192227" : mix(t)) + '" stroke="' +
        (EL_COLOR[a.el] || "#AFBBC2") + '" stroke-width="0.055" />');
      if (a.el !== "C") {
        out.push('<text x="' + P[i].x.toFixed(3) + '" y="' + (P[i].y + .12).toFixed(3) +
          '" font-size="0.3" text-anchor="middle" fill="' + (EL_COLOR[a.el] || "#E8EDF0") + '">' + a.el + "</text>");
      }
      if (opts.sel === i) {
        out.push('<circle cx="' + P[i].x.toFixed(3) + '" cy="' + P[i].y.toFixed(3) +
          '" r="0.46" fill="none" stroke="#F2D16B" stroke-width="0.07" />');
      }
      if (opts.pick) {
        out.push('<circle class="pk" data-i="' + i + '" cx="' + P[i].x.toFixed(3) + '" cy="' +
          P[i].y.toFixed(3) + '" r="0.42" fill="transparent" />');
      }
    });
    out.push("</svg>");
    return out.join("");
  }

  // shared with trace.js, which draws the same molecules in its walkthrough
  D.fig = { molSvg: molSvg, mix: mix, EL_COLOR: EL_COLOR };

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
