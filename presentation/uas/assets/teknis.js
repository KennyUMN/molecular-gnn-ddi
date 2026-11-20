/* Interactive figures for the technical PharmaGNN deck. Each figure is a hook
 * on window.__D.hooks keyed by slide id; deck.js calls enter/step. Molecules
 * are drawn by D.fig.molSvg from figures.js; every number comes from the baked
 * demo trace (D.demo) or the calibration artifact (D.numbers.calib). */
(function () {
  "use strict";
  var D = window.__D;
  var demo = D.demo, T = demo.trace, fig = D.fig;
  var TOKEN = ["#37B6A4", "#6E8FE0", "#E0813C", "#EBC75F"];
  D.hooks = D.hooks || {};

  /* ---------------- helpers ---------------- */
  function $(root, sel) { return root.querySelector(sel); }
  function $$(root, sel) { return Array.prototype.slice.call(root.querySelectorAll(sel)); }
  function f(v, d) { return Number(v).toFixed(d == null ? 3 : d).replace(".", ","); }
  function pct(v) { return f(100 * v, 1) + "%"; }

  function once(root, fn) {
    if (root.dataset.wired) return;
    root.dataset.wired = "1";
    fn();
  }

  function absMax(M) {
    var m = 1e-9;
    M.forEach(function (r) { (r.length != null ? r : [r]).forEach(function (v) { m = Math.max(m, Math.abs(v)); }); });
    return m;
  }

  // diverging: red negative, teal positive, over the card colour
  function div(v, m) {
    var t = Math.max(-1, Math.min(1, v / m));
    var c = t < 0 ? [217, 84, 77] : [55, 182, 164];
    return "rgba(" + c.join(",") + "," + Math.abs(t).toFixed(3) + ")";
  }

  function seq(t) { return fig.mix(Math.max(0, Math.min(1, t))); }

  /* Heatmap as SVG: rows of cells; data-r on each row for picking. */
  function heat(M, o) {
    o = o || {};
    var cw = o.cw || 12, ch = o.ch || 12, m = o.max || absMax(M);
    var rows = M.length, cols = M[0].length;
    var out = ['<svg viewBox="0 0 ' + cols * cw + " " + rows * ch + '" width="' + cols * cw +
      '" height="' + rows * ch + '">'];
    M.forEach(function (r, i) {
      out.push('<g data-r="' + i + '">');
      r.forEach(function (v, j) {
        var fill = o.color ? o.color(v, i, j) : div(v, m);
        out.push('<rect x="' + j * cw + '" y="' + i * ch + '" width="' + (cw - 1) + '" height="' +
          (ch - 1) + '" fill="' + fill + '"><title>[' + i + "," + j + "] " + f(v) + "</title></rect>");
      });
      out.push("</g>");
    });
    (o.vlines || []).forEach(function (x) {
      out.push('<line x1="' + x * cw + '" x2="' + x * cw + '" y1="0" y2="' + rows * ch +
        '" stroke="#7E8B93" stroke-width="1.5" />');
    });
    if (o.sel != null) {
      out.push('<rect x="-0.5" y="' + (o.sel * ch - 1) + '" width="' + (cols * cw) + '" height="' + (ch + 1) +
        '" fill="none" stroke="#F2D16B" stroke-width="2" />');
    }
    out.push("</svg>");
    return out.join("");
  }

  function strip(v, cw, ch, gapAt) {
    var m = absMax([v]), w = v.length * cw + (gapAt ? 14 : 0);
    var out = ['<svg viewBox="0 0 ' + w + " " + ch + '" width="100%" height="' + ch + '" preserveAspectRatio="none">'];
    v.forEach(function (x, j) {
      var off = gapAt && j >= gapAt ? 14 : 0;
      out.push('<rect x="' + (j * cw + off) + '" y="0" width="' + cw + '" height="' + ch + '" fill="' + div(x, m) + '" />');
    });
    out.push("</svg>");
    return out.join("");
  }

  function neighbours(mi) {
    var n = demo.molecules[mi].atoms.length, adj = [];
    for (var i = 0; i < n; i++) adj.push([]);
    T.mols[mi].edges.forEach(function (e) { adj[e[1]].push(e[0]); });
    return adj;
  }

  function hops(mi, src) {
    var adj = neighbours(mi), d = adj.map(function () { return Infinity; }), q = [src];
    d[src] = 0;
    while (q.length) {
      var u = q.shift();
      adj[u].forEach(function (v) { if (d[v] === Infinity) { d[v] = d[u] + 1; q.push(v); } });
    }
    return d;
  }

  function label(mi, i) { return demo.molecules[mi].atoms[i].el + "#" + i; }

  function onPick(box, cb) {
    box.addEventListener("click", function (e) {
      var t = e.target.closest("[data-i]");
      if (t) cb(+t.dataset.i);
    });
  }

  function tabs(root, sel, attr, cb) {
    var bs = $$(root, sel + " button");
    bs.forEach(function (b) {
      b.addEventListener("click", function () {
        bs.forEach(function (o) { o.classList.toggle("on", o === b); });
        cb(b.dataset[attr]);
      });
    });
  }

  /* ---------------- t-peta: pipeline map ---------------- */
  var PIPE = [
    "Dua string, satu per obat. Contoh: aspirin = <code>" + demo.smiles[1] + "</code>. Tidak ada nama, tidak ada deskripsi.",
    "RDKit: atom → node dengan 24 fitur (X), ikatan → 2 edge berarah (edge_index). Hidrogen implisit jadi fitur, bukan node.",
    "Linear 24 → 64 + LeakyReLU per atom. Belum ada informasi tetangga.",
    "Tiga GATv2Layer (4 head × 16) dengan residual + LayerNorm. Setelah layer ℓ, tiap atom tahu lingkungan ℓ ikatan.",
    "Soft assignment S [N×4]; token = rata-rata berbobot atom. Ukuran molekul apa pun → 4×64.",
    "MultiheadAttention (64, 4 head) dua arah dengan bobot yang sama: token A memakai token B sebagai key/value, dan sebaliknya.",
    "[T_A ⊙ T_B, |T_A − T_B|] di-flatten → 512. Komutatif, jadi urutan obat tidak berpengaruh.",
    "MLP 512 → 128 → 64 → 1. Keluaran satu logit tanpa aktivasi; pasangan demo: ℓ = " + f(demo.logit) + ".",
    "p = σ(ℓ) = " + f(demo.prob) + ". Label 0/1 baru muncul jika kita memilih ambang."
  ];
  D.hooks["t-peta"] = {
    enter: function (root) {
      once(root, function () {
        var info = $(root, ".pipeinfo"), bs = $$(root, ".pipe button");
        bs.forEach(function (b) {
          b.addEventListener("click", function () {
            bs.forEach(function (o) { o.classList.toggle("on", o === b); });
            info.innerHTML = PIPE[+b.dataset.k];
          });
        });
        bs[0].click();
      });
    }
  };

  /* ---------------- t-fitur: atom feature matrix ---------------- */
  D.hooks["t-fitur"] = {
    enter: function (root) {
      once(root, function () {
        var st = { m: 0, a: 0 };
        var groups = T.feat_groups, cuts = [], acc = 0;
        groups.forEach(function (g) { acc += g[1]; cuts.push(acc); });
        cuts.pop();
        function draw() {
          var X = T.mols[st.m].x;
          $(root, ".molbox").innerHTML = '<div class="mol pick">' +
            fig.molSvg(demo.molecules[st.m], null, { pick: true, sel: st.a }) + "</div>";
          $(root, ".xhead").innerHTML = "X " + '<span class="shp">[' + X.length + " × 24]</span> · " +
            groups.map(function (g) { return g[0] + " " + g[1]; }).join(" · ");
          $(root, ".xmat").innerHTML = heat(X, { cw: 26, ch: Math.min(13, Math.floor(300 / X.length)), max: 1, vlines: cuts, sel: st.a });
          var row = X[st.a];
          $(root, ".vec").innerHTML = "<h3>" + label(st.m, st.a) + " → x = </h3><div class='fv'>" +
            row.map(function (v, j) {
              return '<span class="' + (v !== 0 ? "nz" : "") + '"><i>' + T.feat_labels[j] + "</i><b>" +
                (v === 0 ? "0" : f(v, 2)) + "</b></span>";
            }).join("") + "</div>";
        }
        onPick($(root, ".molbox"), function (i) { st.a = i; draw(); });
        $(root, ".xmat").addEventListener("click", function (e) {
          var g = e.target.closest("[data-r]");
          if (g) { st.a = +g.dataset.r; draw(); }
        });
        tabs(root, ".molswap", "m", function (m) { st.m = +m; st.a = 0; draw(); });
        draw();
      });
    }
  };

  /* ---------------- t-edge: adjacency + edge_index ---------------- */
  var BOND_COLOR = { SINGLE: "#AFBBC2", DOUBLE: "#E0813C", TRIPLE: "#D9544D", AROMATIC: "#37B6A4" };
  D.hooks["t-edge"] = {
    enter: function (root) {
      once(root, function () {
        var mol = demo.molecules[0], n = mol.atoms.length, A = [];
        for (var i = 0; i < n; i++) { A.push([]); for (var j = 0; j < n; j++) A[i].push(""); }
        mol.bonds.forEach(function (b) { A[b[0]][b[1]] = b[2]; A[b[1]][b[0]] = b[2]; });
        $(root, ".adj").innerHTML = heat(A.map(function (r) { return r.map(function (v) { return v ? 1 : 0; }); }), {
          cw: 21, ch: 21,
          color: function (v, i, j) { return v ? BOND_COLOR[A[i][j]] || "#AFBBC2" : (i === j ? "#0E1316" : "#192227"); }
        }) + '<div class="legend">' + Object.keys(BOND_COLOR).map(function (k) {
          return '<span><i style="background:' + BOND_COLOR[k] + '"></i>' + k.toLowerCase() + "</span>";
        }).join("") + "</div>";
        var E = T.mols[0].edges, show = 14;
        var cell = function (row) {
          return "<tr><th>" + (row ? "dst" : "src") + "</th>" + E.slice(0, show).map(function (e) {
            return "<td>" + e[row] + "</td>";
          }).join("") + "<td>…</td></tr>";
        };
        $(root, ".eidx").innerHTML = '<table class="ei">' + cell(0) + cell(1) + "</table>";
      });
    }
  };

  /* ---------------- t-proj: X → h0 ---------------- */
  D.hooks["t-proj"] = {
    enter: function (root) {
      once(root, function () {
        var X = T.mols[0].x, P = T.mols[0].proj, sel = 0;
        function draw() {
          $(root, ".hx").innerHTML = heat(X, { cw: 15, ch: 17, max: 1, sel: sel });
          $(root, ".hp").innerHTML = heat(P, { cw: 13, ch: 17, sel: sel });
        }
        $$(root, ".hm").forEach(function (h) {
          h.addEventListener("mouseover", function (e) {
            var g = e.target.closest("[data-r]");
            if (g && +g.dataset.r !== sel) { sel = +g.dataset.r; draw(); }
          });
        });
        draw();
      });
    }
  };

  /* ---------------- t-gat: attention on the molecule ---------------- */
  function incoming(mi, layer, atom) {
    var E = T.mols[mi].edges, a = T.mols[mi].att[layer], out = [];
    E.forEach(function (e, k) { if (e[1] === atom) out.push({ from: e[0], to: atom, w: a[k] }); });
    return out;
  }

  D.hooks["t-gat"] = {
    enter: function (root) {
      once(root, function () {
        var deg = neighbours(0).map(function (r) { return r.length; });
        var st = { l: 0, a: deg.indexOf(Math.max.apply(null, deg)) };
        function draw() {
          var arr = incoming(0, st.l, st.a);
          var d = hops(0, st.a), reach = st.l + 1;
          var heatv = d.map(function (h) { return h <= reach ? 1 - 0.6 * h / (reach + 1) : 0; });
          arr.forEach(function (x) { x.label = f(x.w, 2); });
          $(root, ".molbox").innerHTML = '<div class="mol pick">' +
            fig.molSvg(demo.molecules[0], null, { pick: true, sel: st.a, arrows: arr, heat: heatv }) + "</div>";
          var inReach = d.filter(function (h) { return h <= reach; }).length;
          var sum = arr.reduce(function (s, x) { return s + x.w; }, 0);
          $(root, ".ginfo").innerHTML =
            "<p>Atom tujuan <b>" + label(0, st.a) + "</b>, layer " + (st.l + 1) + ". α masuk dari " +
            arr.length + " tetangga: " + arr.map(function (x) { return label(0, x.from) + " " + f(x.w, 3); }).join(" · ") +
            " (Σ = " + f(sum, 3) + ").</p><p>Medan reseptif setelah layer " + (st.l + 1) + ": " + inReach +
            " dari " + d.length + " atom (≤ " + reach + " ikatan), diarsir di molekul.</p>";
        }
        onPick($(root, ".molbox"), function (i) { st.a = i; draw(); });
        tabs(root, ".lay", "l", function (l) { st.l = +l; draw(); });
        draw();
      });
    }
  };

  /* ---------------- t-smooth: cosine similarity per layer ---------------- */
  function cosine(H) {
    var nrm = H.map(function (r) { return Math.sqrt(r.reduce(function (s, v) { return s + v * v; }, 0)) || 1e-9; });
    return H.map(function (a, i) {
      return H.map(function (b, j) {
        var s = 0;
        for (var k = 0; k < a.length; k++) s += a[k] * b[k];
        return s / (nrm[i] * nrm[j]);
      });
    });
  }

  D.hooks["t-smooth"] = {
    enter: function (root) {
      once(root, function () {
        var M = T.mols[0];
        function draw(l) {
          var H = l < 0 ? M.proj : M.emb[l];
          var C = cosine(H), n = C.length, off = 0, same = 0, pairs = 0;
          for (var i = 0; i < n; i++) for (var j = i + 1; j < n; j++) {
            off += C[i][j]; pairs++;
            if (C[i][j] > 0.999) same++;
          }
          $(root, ".sim").innerHTML = heat(C, { cw: 24, ch: 24, color: function (v) { return seq((v + 0.2) / 1.2); } });
          $(root, ".emb").innerHTML = heat(H, { cw: 11, ch: 13 });
          $(root, ".simstat").innerHTML = "<p class='small'>rata-rata cos antar pasangan atom: <b>" + f(off / pairs, 3) +
            "</b><br>pasangan atom identik (cos &gt; 0,999): <b>" + same + "</b> dari " + pairs + "</p>";
        }
        tabs(root, ".lay", "l", function (l) { draw(+l); });
        draw(-1);
      });
    }
  };

  /* ---------------- t-pool: soft assignment ---------------- */
  D.hooks["t-pool"] = {
    enter: function (root) {
      once(root, function () {
        function draw(m) {
          var mol = demo.molecules[m], S = mol.assign;
          var dom = S.map(function (r) { return r.indexOf(Math.max.apply(null, r)); });
          $(root, ".sassign").innerHTML = heat(S, {
            cw: 46, ch: Math.min(16, Math.floor(330 / S.length)),
            color: function (v, i, j) { return "rgba(" + hex(TOKEN[j]) + "," + v.toFixed(3) + ")"; }
          });
          var svg = fig.molSvg(mol, null, {});
          $(root, ".molbox").innerHTML = '<div class="mol">' + recolor(svg, dom, S) + "</div>";
          $(root, ".tok").innerHTML = "<p class='small'>token T " + '<span class="shp">[4 × 64]</span></p>' +
            heat(T.mols[m].tokens, { cw: 12, ch: 18 });
        }
        tabs(root, ".molswap", "m", function (m) { draw(+m); });
        draw(0);
      });
    }
  };

  function hex(h) {
    return [1, 3, 5].map(function (i) { return parseInt(h.substr(i, 2), 16); }).join(",");
  }

  // fill each atom circle with its dominant token colour, alpha = assignment weight
  function recolor(svg, dom, S) {
    var k = -1;
    return svg.replace(/<circle ([^>]*?)fill="[^"]*"([^>]*?)stroke="([^"]*)" stroke-width="0.055" \/>/g,
      function (_, a, b, stroke) {
        k++;
        var c = TOKEN[dom[k]], w = S[k][dom[k]];
        return '<circle ' + a + 'fill="rgba(' + hex(c) + "," + (0.25 + 0.75 * w).toFixed(3) + ')"' + b +
          'stroke="' + stroke + '" stroke-width="0.055" />';
      });
  }

  /* ---------------- t-cross ---------------- */
  D.hooks["t-cross"] = {
    enter: function (root) {
      once(root, function () {
        function grid(W, rowName, colName) {
          return '<div><h3>' + rowName + " → " + colName + '</h3><table class="cg"><tr><th></th>' +
            [0, 1, 2, 3].map(function (k) { return "<th>" + colName[0] + (k + 1) + "</th>"; }).join("") + "</tr>" +
            W.map(function (r, i) {
              return "<tr><th>" + rowName[0] + (i + 1) + "</th>" + r.map(function (v) {
                var t = Math.min(1, (v - 0.1) / 0.25);
                return '<td style="background:' + seq(t) + ";color:" + (t > 0.7 ? "#0E1316" : "#E8EDF0") + '">' + f(v, 3) + "</td>";
              }).join("") + "</tr>";
            }).join("") + "</table></div>";
        }
        $(root, ".crossgrids").innerHTML = grid(T.cross_ab, demo.pair[0], demo.pair[1]) +
          grid(T.cross_ba, demo.pair[1], demo.pair[0]);
      });
    }
  };

  /* ---------------- t-fusi / t-head: vector strips ---------------- */
  function strips(root) {
    once(root, function () {
      $$(root, ".fz").forEach(function (el) { el.innerHTML = strip(T.fusion, 2.6, 46, 256); });
      $$(root, ".f128").forEach(function (el) { el.innerHTML = strip(T.h128, 10.4, 46); });
      $$(root, ".f64").forEach(function (el) { el.innerHTML = strip(T.h64, 20.8, 46); });
    });
  }
  D.hooks["t-fusi"] = { enter: strips };
  D.hooks["t-head"] = { enter: strips };

  /* ---------------- plotting frame ---------------- */
  function plot(o) {
    // o: {w,h,x:[lo,hi],y:[lo,hi],xt,yt,xl,yl}; returns {sx,sy,open,close}
    var L = 70, R = 20, Tp = 20, B = 56, w = o.w, h = o.h;
    var sx = function (x) { return L + (x - o.x[0]) / (o.x[1] - o.x[0]) * (w - L - R); };
    var sy = function (y) { return h - B - (y - o.y[0]) / (o.y[1] - o.y[0]) * (h - Tp - B); };
    var g = ['<svg viewBox="0 0 ' + w + " " + h + '" width="' + w + '" height="' + h + '" class="plot">'];
    (o.xt || []).forEach(function (x) {
      g.push('<line x1="' + sx(x) + '" x2="' + sx(x) + '" y1="' + sy(o.y[0]) + '" y2="' + sy(o.y[1]) + '" class="gr"/>' +
        '<text x="' + sx(x) + '" y="' + (h - B + 26) + '" text-anchor="middle">' + String(x).replace(".", ",") + "</text>");
    });
    (o.yt || []).forEach(function (y) {
      g.push('<line x1="' + sx(o.x[0]) + '" x2="' + sx(o.x[1]) + '" y1="' + sy(y) + '" y2="' + sy(y) + '" class="gr"/>' +
        '<text x="' + (L - 10) + '" y="' + (sy(y) + 6) + '" text-anchor="end">' + String(y).replace(".", ",") + "</text>");
    });
    if (o.xl) g.push('<text x="' + ((L + w - R) / 2) + '" y="' + (h - 6) + '" text-anchor="middle" class="al">' + o.xl + "</text>");
    if (o.yl) g.push('<text x="16" y="' + ((Tp + h - B) / 2) + '" text-anchor="middle" class="al" transform="rotate(-90 16 ' + ((Tp + h - B) / 2) + ')">' + o.yl + "</text>");
    return { sx: sx, sy: sy, g: g };
  }

  function path(P, fn, lo, hi, n) {
    var d = [];
    for (var k = 0; k <= n; k++) {
      var x = lo + (hi - lo) * k / n;
      d.push((k ? "L" : "M") + P.sx(x).toFixed(1) + "," + P.sy(fn(x)).toFixed(1));
    }
    return d.join("");
  }

  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

  /* ---------------- t-sigmoid ---------------- */
  D.hooks["t-sigmoid"] = {
    enter: function (root) {
      once(root, function () {
        var input = $(root, ".zr");
        function draw() {
          var z = +input.value, p = sigmoid(z);
          var P = plot({ w: 720, h: 520, x: [-6, 6], y: [0, 1], xt: [-6, -4, -2, 0, 2, 4, 6], yt: [0, 0.25, 0.5, 0.75, 1], xl: "logit ℓ", yl: "p = σ(ℓ)" });
          P.g.push('<path d="' + path(P, sigmoid, -6, 6, 120) + '" class="ln"/>');
          P.g.push('<circle cx="' + P.sx(demo.logit) + '" cy="' + P.sy(demo.prob) + '" r="9" fill="#37B6A4"/>');
          P.g.push('<line x1="' + P.sx(z) + '" x2="' + P.sx(z) + '" y1="' + P.sy(0) + '" y2="' + P.sy(p) + '" class="gd"/>' +
            '<line x1="' + P.sx(-6) + '" x2="' + P.sx(z) + '" y1="' + P.sy(p) + '" y2="' + P.sy(p) + '" class="gd"/>' +
            '<circle cx="' + P.sx(z) + '" cy="' + P.sy(p) + '" r="8" fill="#EBC75F"/>');
          P.g.push("</svg>");
          $(root, ".sigplot").innerHTML = P.g.join("");
          $(root, ".sigread").innerHTML = '<div class="read"><span>ℓ = <b>' + f(z, 2) + "</b></span><span>p = <b>" + f(p, 3) +
            "</b></span><span>odds = <b>" + f(Math.exp(z), 2) + "</b></span></div>";
        }
        input.addEventListener("input", draw);
        draw();
      });
    }
  };

  /* ---------------- t-bce ---------------- */
  function xent(q, p) { return -(q * Math.log(p) + (1 - q) * Math.log(1 - p)); }

  D.hooks["t-bce"] = {
    enter: function (root) {
      once(root, function () {
        var input = $(root, ".qr");
        function draw() {
          var q = +input.value, lo = 0.005, hi = 0.995;
          var P = plot({ w: 660, h: 560, x: [0, 1], y: [0, 3], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 1, 2, 3], xl: "prediksi p", yl: "loss" });
          P.g.push('<path d="' + path(P, function (p) { return Math.min(3, -Math.log(p)); }, lo, hi, 200) + '" class="l1"/>');
          P.g.push('<path d="' + path(P, function (p) { return Math.min(3, -Math.log(1 - p)); }, lo, hi, 200) + '" class="l0"/>');
          P.g.push('<path d="' + path(P, function (p) { return Math.min(3, xent(q, p)); }, lo, hi, 200) + '" class="ln"/>');
          P.g.push('<line x1="' + P.sx(q) + '" x2="' + P.sx(q) + '" y1="' + P.sy(0) + '" y2="' + P.sy(xent(q, q)) + '" class="gd"/>' +
            '<circle cx="' + P.sx(q) + '" cy="' + P.sy(xent(q, q)) + '" r="9" fill="#EBC75F"/>');
          P.g.push('<text x="' + (P.sx(0.03)) + '" y="' + P.sy(2.75) + '" class="tl1">y=1: −log p</text>' +
            '<text x="' + (P.sx(0.97)) + '" y="' + P.sy(2.75) + '" text-anchor="end" class="tl0">y=0: −log(1−p)</text>');
          P.g.push("</svg>");
          $(root, ".bceplot").innerHTML = P.g.join("");
          var guess = [[0.5, "selalu jawab 0,5"], [q, "jawab p = q"], [0.99, "jawab 0,99 (≈1)"], [0.01, "jawab 0,01 (≈0)"]];
          $(root, ".bceread").innerHTML = '<table class="row">' + guess.map(function (g) {
            return "<tr" + (g[0] === q ? ' class="best"' : "") + "><td>" + g[1] + "</td><td>E[L] = " + f(xent(q, g[0]), 3) + "</td></tr>";
          }).join("") + "</table><p class='small'>q = <b>" + f(q, 2) + "</b>: minimum kurva kuning jatuh di p = q.</p>";
        }
        input.addEventListener("input", draw);
        draw();
      });
    }
  };

  /* ---------------- t-ambang: confusion matrix from reliability bins ---------------- */
  D.hooks["t-ambang"] = {
    enter: function (root) {
      once(root, function () {
        var bins = D.numbers.calib.cold_start.reliability.map(function (b) {
          var pos = Math.round(b.n * b.actual_rate);
          return { n: b.n, pos: pos, neg: b.n - pos };
        });
        var input = $(root, ".tr");
        function draw() {
          var k = +input.value, tp = 0, fp = 0, fn = 0, tn = 0;
          bins.forEach(function (b, i) {
            if (i >= k) { tp += b.pos; fp += b.neg; } else { fn += b.pos; tn += b.neg; }
          });
          var n = tp + fp + fn + tn, prec = tp / Math.max(1, tp + fp), rec = tp / Math.max(1, tp + fn);
          var f1 = 2 * prec * rec / Math.max(1e-9, prec + rec);
          $(root, ".cm").innerHTML = '<table class="cmt"><tr><th></th><th>prediksi 1</th><th>prediksi 0</th></tr>' +
            '<tr><th>label 1</th><td class="g">TP ' + tp + '</td><td class="b">FN ' + fn + "</td></tr>" +
            '<tr><th>label 0</th><td class="b">FP ' + fp + '</td><td class="g">TN ' + tn + "</td></tr></table>";
          $(root, ".treads").innerHTML = '<div class="read big"><span>t = <b>' + f(k / 10, 1) + "</b></span></div>" +
            '<table class="row"><tr><td>akurasi</td><td>' + pct((tp + tn) / n) + "</td></tr>" +
            "<tr><td>presisi</td><td>" + pct(prec) + "</td></tr><tr><td>recall</td><td>" + pct(rec) + "</td></tr>" +
            "<tr><td>F1</td><td>" + f(f1, 3) + "</td></tr><tr><td>diprediksi positif</td><td>" + pct((tp + fp) / n) + "</td></tr></table>";
          var mx = Math.max.apply(null, bins.map(function (b) { return b.n; }));
          var P = plot({ w: 760, h: 300, x: [0, 1], y: [0, mx], xt: [0, 0.2, 0.4, 0.6, 0.8, 1], yt: [], xl: "p (bin 0,1)" });
          bins.forEach(function (b, i) {
            var x0 = P.sx(i / 10) + 3, w = P.sx(0.1) - P.sx(0) - 6, on = i >= k ? 1 : 0.35;
            P.g.push('<rect x="' + x0 + '" width="' + w + '" y="' + P.sy(b.pos) + '" height="' + (P.sy(0) - P.sy(b.pos)) + '" fill="#37B6A4" opacity="' + on + '"/>' +
              '<rect x="' + x0 + '" width="' + w + '" y="' + P.sy(b.n) + '" height="' + (P.sy(b.pos) - P.sy(b.n)) + '" fill="#D9544D" opacity="' + on + '"/>');
          });
          P.g.push('<line x1="' + P.sx(k / 10) + '" x2="' + P.sx(k / 10) + '" y1="' + P.sy(0) + '" y2="10" stroke="#EBC75F" stroke-width="3"/></svg>');
          $(root, ".tdist").innerHTML = P.g.join("") + '<div class="legend"><span><i style="background:#37B6A4"></i>label 1</span>' +
            '<span><i style="background:#D9544D"></i>label 0</span><span>terang = diprediksi 1</span></div>';
        }
        input.addEventListener("input", draw);
        draw();
      });
    }
  };

  /* ---------------- t-kalib: reliability diagram ---------------- */
  D.hooks["t-kalib"] = {
    enter: function (root) {
      once(root, function () {
        function draw(split) {
          var c = D.numbers.calib[split];
          var P = plot({ w: 640, h: 600, x: [0, 1], y: [0, 1], xt: [0, 0.2, 0.4, 0.6, 0.8, 1], yt: [0, 0.2, 0.4, 0.6, 0.8, 1], xl: "rata-rata prediksi p", yl: "fraksi label 1 sebenarnya" });
          var mx = Math.max.apply(null, c.reliability.map(function (b) { return b.n; }));
          P.g.push('<line x1="' + P.sx(0) + '" y1="' + P.sy(0) + '" x2="' + P.sx(1) + '" y2="' + P.sy(1) + '" class="gd"/>');
          c.reliability.forEach(function (b) {
            P.g.push('<line x1="' + P.sx(b.mean_pred) + '" x2="' + P.sx(b.mean_pred) + '" y1="' + P.sy(b.mean_pred) + '" y2="' + P.sy(b.actual_rate) + '" stroke="#D9544D" stroke-width="3"/>');
          });
          P.g.push('<path d="' + c.reliability.map(function (b, i) {
            return (i ? "L" : "M") + P.sx(b.mean_pred).toFixed(1) + "," + P.sy(b.actual_rate).toFixed(1);
          }).join("") + '" class="ln"/>');
          c.reliability.forEach(function (b) {
            P.g.push('<circle cx="' + P.sx(b.mean_pred) + '" cy="' + P.sy(b.actual_rate) + '" r="' + (5 + 14 * Math.sqrt(b.n / mx)).toFixed(1) +
              '" fill="#37B6A4" fill-opacity=".55" stroke="#37B6A4"><title>' + b.bin + " n=" + b.n + " pred " + b.mean_pred + " aktual " + b.actual_rate + "</title></circle>");
          });
          P.g.push("</svg>");
          $(root, ".relplot").innerHTML = P.g.join("");
          $(root, ".relstat").innerHTML = '<table class="row"><tr><td>n uji</td><td>' + c.n.toLocaleString("id-ID") + "</td></tr>" +
            "<tr><td>ECE</td><td><b>" + f(c.ece, 4) + "</b></td></tr>" +
            "<tr><td>gap terbesar (MCE)</td><td>" + f(c.max_calibration_error, 4) + "</td></tr>" +
            "<tr><td>Brier (tebak base rate)</td><td>" + f(c.brier, 4) + " (" + f(c.brier_baseline_predict_base_rate, 4) + ")</td></tr></table>";
          $(root, ".bands").innerHTML = "<h3>Pita risiko API → label 1 sebenarnya</h3>" + Object.keys(c.api_bands).map(function (k) {
            var b = c.api_bands[k];
            return '<div class="band"><span>' + k.replace(/&/g, "&amp;").replace(/</g, "&lt;") + '</span><div class="bar"><i style="width:' + (100 * b.actual_positive_rate).toFixed(1) +
              '%"></i></div><b>' + pct(b.actual_positive_rate) + "</b></div>";
          }).join("");
        }
        tabs(root, ".sp", "s", draw);
        draw("random");
      });
    }
  };
})();
