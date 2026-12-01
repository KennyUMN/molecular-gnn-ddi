/* Interactive visual figures for the 1-on-1 PharmaGNN architecture walkthrough.
 * Every number comes from window.__D.demo (baked cold-start checkpoint on
 * Warfarin + Aspirin) and window.__D.numbers (canonical run artifacts). */
(function () {
  "use strict";
  var D = window.__D;
  var demo = D.demo, T = demo.trace, fig = D.fig;
  var TOKEN = ["#37B6A4", "#6E8FE0", "#E0813C", "#EBC75F"];
  D.hooks = D.hooks || {};

  function $(root, sel) { return root.querySelector(sel); }
  function $$(root, sel) { return Array.prototype.slice.call(root.querySelectorAll(sel)); }
  function f(v, d) { return Number(v).toFixed(d == null ? 3 : d).replace(".", ","); }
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
  function divColor(v, m) {
    var t = Math.max(-1, Math.min(1, v / m));
    var c = t < 0 ? [217, 84, 77] : [55, 182, 164];
    return "rgba(" + c.join(",") + "," + (0.12 + 0.85 * Math.abs(t)).toFixed(3) + ")";
  }
  function hexRgb(h) {
    return [1, 3, 5].map(function (i) { return parseInt(h.substr(i, 2), 16); }).join(",");
  }
  function heatSvg(M, o) {
    o = o || {};
    var cw = o.cw || 12, ch = o.ch || 12, m = o.max || absMax(M);
    var rows = M.length, cols = M[0].length;
    var out = ['<svg viewBox="0 0 ' + cols * cw + " " + rows * ch + '" width="' + cols * cw +
      '" height="' + rows * ch + '">'];
    M.forEach(function (r, i) {
      out.push('<g data-r="' + i + '">');
      r.forEach(function (v, j) {
        var fill = o.color ? o.color(v, i, j) : divColor(v, m);
        out.push('<rect x="' + j * cw + '" y="' + i * ch + '" width="' + (cw - 1) + '" height="' +
          (ch - 1) + '" fill="' + fill + '" />');
      });
      out.push("</g>");
    });
    if (o.sel != null) {
      out.push('<rect x="-0.5" y="' + (o.sel * ch - 1) + '" width="' + (cols * cw) + '" height="' + (ch + 1) +
        '" fill="none" stroke="#EBC75F" stroke-width="2" />');
    }
    out.push("</svg>");
    return out.join("");
  }
  function stripSvg(v, ch, gapAt) {
    var m = absMax([v]), cw = 3, w = v.length * cw + (gapAt ? 14 : 0);
    var out = ['<svg viewBox="0 0 ' + w + " " + ch + '" width="100%" height="' + ch + '" preserveAspectRatio="none">'];
    v.forEach(function (x, j) {
      var off = gapAt && j >= gapAt ? 14 : 0;
      out.push('<rect x="' + (j * cw + off) + '" y="0" width="' + cw + '" height="' + ch + '" fill="' + divColor(x, m) + '" />');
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
  function atomName(mi, i) { return demo.molecules[mi].atoms[i].el + "#" + i; }
  function hubAtom(mi) {
    var deg = neighbours(mi).map(function (r) { return r.length; });
    return deg.indexOf(Math.max.apply(null, deg));
  }
  function recolorMol(svg, dom, S) {
    var k = -1;
    return svg.replace(/<circle ([^>]*?)fill="[^"]*"([^>]*?)stroke="([^"]*)" stroke-width="0.055" \/>/g,
      function (_, a, b, stroke) {
        k++;
        var c = TOKEN[dom[k]], w = S[k][dom[k]];
        return '<circle ' + a + 'fill="rgba(' + hexRgb(c) + "," + (0.28 + 0.72 * w).toFixed(3) + ')"' + b +
          'stroke="' + stroke + '" stroke-width="0.055" />';
      });
  }
  function wireTabs(root, sel, attr, cb) {
    var bs = $$(root, sel + " button");
    bs.forEach(function (b) {
      b.addEventListener("click", function () {
        bs.forEach(function (o) { o.classList.toggle("on", o === b); });
        cb(b.dataset[attr]);
      });
    });
  }

  /* ---------------- Slide 2: Interactive Dual-Branch Architecture Map ---------------- */
  var ARCH_INFO = {
    smiles: {
      in: "<b>2 string teks SMILES</b><br>Warfarin & Aspirin (tanpa nama/deskripsi)",
      mid: "<b>Input mentah model.</b> Obat direpresentasikan murni dari rumus strukturnya saja.",
      out: "<b>String kimia</b> siap dibaca library RDKit",
      jump: "input"
    },
    graf: {
      in: "<b>2 string SMILES</b>",
      mid: "<b>RDKit ubah teks jadi graf:</b> atom jadi titik (24 fitur per atom), ikatan jadi garis dua arah. Jenis ikatan tidak dipakai.",
      out: "Warfarin <b>[23×24]</b><br>Aspirin <b>[13×24]</b>",
      jump: "graf"
    },
    proj: {
      in: "Fitur atom kaku <b>[N × 24]</b> (banyak angka 0)",
      mid: "<b>Linear 24→64 + LeakyReLU.</b> Mengubah kode kaku jadi koordinat 64 angka yang bisa dipelajari. Bobot Obat A & B sama.",
      out: "Embedding awal <b>[N × 64]</b> per obat",
      jump: "proyeksi"
    },
    gat: {
      in: "Embedding awal <b>[N × 64]</b> + daftar sambungan atom",
      mid: "<b>3 lapis GATv2 (4 head).</b> Tiap atom 'ngobrol' dengan tetangganya dan memilih mana yang penting. Setelah 3 lapis, atom tahu sampai 3 ikatan jauhnya.",
      out: "Embedding kontekstual <b>[N × 64]</b> per obat",
      jump: "gatv2"
    },
    pool: {
      in: "<b>N atom × 64</b> (Warfarin 23, Aspirin 13 — ukuran beda!)",
      mid: "<b>Soft Pooling (K=4).</b> Tiap atom dibagi lunak ke 4 kelompok lalu dirata-rata berbobot, supaya ukuran output selalu seragam.",
      out: "<b>[4 × 64]</b> token ringkasan per obat",
      jump: "pooling"
    },
    cross: {
      in: "<b>4 token Obat A</b> & <b>4 token Obat B</b> (sebelumnya terpisah)",
      mid: "<b>Titik pertama 2 obat bertemu!</b> Tiap kelompok Obat A melirik 4 kelompok Obat B, dan sebaliknya, dengan bobot attention yang sama.",
      out: "<b>[4 × 64] × 2</b> yang sudah saling tahu pasangannya",
      jump: "cross"
    },
    fusi: {
      in: "Dua vektor 256 angka (<b>A</b> dan <b>B</b>)",
      mid: "<b>Gabung simetris:</b> hitung kesamaan <code>A × B</code> (256) dan perbedaan <code>|A − B|</code> (256). Urutan obat dibalik hasilnya 100% identik.",
      out: "Satu vektor pasangan <b>[512]</b>",
      jump: "fusi"
    },
    mlp: {
      in: "Vektor pasangan <b>[512]</b>",
      mid: "<b>MLP 512 → 128 → 64 (dibekukan / freeze).</b> Bottleneck bersama <code>h_mol [64]</code> dipakai untuk kepala biner, kepala 86 kelas mekanisme TDC, dan fusi MIMIC-IV.",
      out: "Embedding beku <b>h_mol [64]</b> (+ logit unimodal <b>+" + f(demo.logit, 3) + "</b>)",
      jump: "output"
    },
    sig: {
      in: "<b>Obat saja</b> → h_mol [64] → Dual-Head (64→1 & 64→86)",
      mid: "<b>Cabang Unimodal (TDC DrugBank).</b> Mengeluarkan peluang interaksi biner (Sigmoid) sekaligus prediksi <b>86 kelas mekanisme</b> (Softmax; Random Top-3 " + f(D.numbers.multiclass.random.top3 * 100, 1) + "%, Cold-Start Top-3 " + f(D.numbers.multiclass.cold_start.top3 * 100, 1) + "%).",
      out: "Peluang TDC <b>p = " + f(demo.prob, 3) + "</b> + Top-3 mekanisme 86 kelas",
      jump: "output"
    },
    tahap2: {
      in: "<b>h_mol [64] (freeze)</b> + 10 fitur klinis pasien MIMIC-IV",
      mid: "<b>Cabang Multimodal (Deep Learning terlatih di MIMIC-IV).</b> Tanpa penalti aturan: PatientEncoder (20→32) digabung FiLM-gated ke h_mol [64] → 1 logit, dilatih pada pasien yang terbukti mengonsumsi obat berinteraksi.",
      out: "Risiko ADE klinis MIMIC-IV (Test AUROC <b>" + f(D.numbers.multimodal.best.test_auroc, 4) + "</b>, ECE <b>" + f(D.numbers.multimodal.best.test_ece, 4) + "</b>)",
      jump: "tahap2"
    }
  };

  D.hooks.peta = {
    enter: function (root) {
      once(root, function () {
        var nodes = $$(root, ".arch-node");
        var panel = $(root, ".arch-panel");
        var activeJump = "input";
        function select(k) {
          var info = ARCH_INFO[k];
          if (!info) return;
          activeJump = info.jump;
          nodes.forEach(function (n) { n.classList.toggle("on", n.dataset.k === k); });
          panel.innerHTML =
            '<div class="ap-col"><div class="ap-k">Masuk (Input)</div><div class="ap-v">' + info.in + "</div></div>" +
            '<div class="ap-col mid"><div class="ap-k">Yang Terjadi (Bahasa Simpel)</div><div class="ap-v">' + info.mid + "</div></div>" +
            '<div class="ap-col"><div class="ap-k">Keluar (Output)</div><div class="ap-v">' + info.out + "</div></div>" +
            '<button class="ap-jump" type="button">Lihat detail →</button>';
          $(panel, ".ap-jump").addEventListener("click", function () {
            if (window.deck) window.deck.goToId(activeJump, 0);
          });
        }
        nodes.forEach(function (n) {
          n.addEventListener("click", function () { select(n.dataset.k); });
        });
        select("smiles");
      });
    }
  };

  /* ---------------- Slide 4: Graf & 24 Fitur Atom ---------------- */
  D.hooks.graf = {
    enter: function (root) {
      once(root, function () {
        var st = { m: 0, a: hubAtom(0) };
        var groupDesc = [
          ["1 · Unsur Kimia (14 slot)", "One-hot: 1 di unsur atom ini, sisanya 0"],
          ["2 · Hibridisasi Ikatan (6 slot)", "One-hot bentuk orbital elektron"],
          ["3 · Sifat Lokal Atom (4 angka)", "Jumlah tetangga/6, muatan, cincin aromatik, H/4"]
        ];
        function draw() {
          var mol = demo.molecules[st.m], tm = T.mols[st.m], row = tm.x[st.a];
          $(root, ".mol-frame").innerHTML =
            fig.molSvg(mol, null, { pick: true, sel: st.a }) +
            '<div class="cap" style="text-align:center">' + mol.name + ": <b>" + mol.atoms.length +
            " atom</b> · " + mol.bonds.length + " ikatan → <b>" + tm.edges.length + " panah 2 arah</b> · klik atom lain</div>";
          var at = 0;
          var html = '<div style="display:flex;align-items:baseline;justify-content:space-between;margin-bottom:10px">' +
            '<h3 style="margin:0">Atom terpilih: <span style="color:var(--hi)">' + atomName(st.m, st.a) + "</span></h3>" +
            '<span class="small">vektor 24 angka</span></div><div class="bucket-grid">';
          T.feat_groups.forEach(function (g, gi) {
            var pills = [];
            for (var k = 0; k < g[1]; k++, at++) {
              var v = row[at];
              var txt = gi === 2 ? (T.feat_labels[at] + " = " + f(v, 2)) : T.feat_labels[at];
              if (gi < 2 && v === 0 && g[1] > 6) {
                pills.push('<span class="fpill">' + txt + "</span>");
              } else {
                pills.push('<span class="fpill' + (v !== 0 ? " on" : "") + '">' + txt + (gi < 2 && v !== 0 ? " = 1" : "") + "</span>");
              }
            }
            html += '<div class="bucket"><div class="bucket-hd"><b>' + groupDesc[gi][0] + "</b><span>" +
              groupDesc[gi][1] + '</span></div><div class="pill-row">' + pills.join("") + "</div></div>";
          });
          html += "</div>";
          $(root, ".feat-panel").innerHTML = html;
        }
        $(root, ".mol-frame").addEventListener("click", function (e) {
          var t = e.target.closest("[data-i]");
          if (t) { st.a = +t.dataset.i; draw(); }
        });
        wireTabs(root, ".molswap", "m", function (m) { st.m = +m; st.a = hubAtom(st.m); draw(); });
        draw();
      });
    }
  };

  /* ---------------- Slide 5: Proyeksi 24 -> 64 ---------------- */
  D.hooks.proyeksi = {
    enter: function (root) {
      once(root, function () {
        var X = T.mols[0].x, P = T.mols[0].proj, sel = 0;
        function draw() {
          $(root, ".hx").innerHTML = heatSvg(X, { cw: 14, ch: 11, max: 1, sel: sel });
          $(root, ".hp").innerHTML = heatSvg(P, { cw: 12, ch: 11, sel: sel });
          $(root, ".psel").innerHTML = "Baris disorot: <b>" + atomName(0, sel) + "</b> (geser kursor ke baris lain untuk membandingkan)";
        }
        $$(root, ".hm-box").forEach(function (box) {
          box.addEventListener("mousemove", function (e) {
            var g = e.target.closest("[data-r]");
            if (g && +g.dataset.r !== sel) { sel = +g.dataset.r; draw(); }
          });
        });
        draw();
      });
    }
  };

  /* ---------------- Slide 6: GATv2 3 Lapis ---------------- */
  D.hooks.gatv2 = {
    enter: function (root) {
      once(root, function () {
        var st = { l: 0, a: hubAtom(0) };
        function draw() {
          var E = T.mols[0].edges, att = T.mols[0].att[st.l], arr = [];
          E.forEach(function (e, k) { if (e[1] === st.a) arr.push({ from: e[0], to: st.a, w: att[k], label: f(att[k], 2) }); });
          var d = hops(0, st.a), reach = st.l + 1;
          var heatv = d.map(function (h) { return h <= reach ? 1 - 0.58 * h / (reach + 1) : 0; });
          $(root, ".gat-mol").innerHTML =
            fig.molSvg(demo.molecules[0], null, { pick: true, sel: st.a, arrows: arr, heat: heatv }) +
            '<div class="cap" style="text-align:center">klik atom mana pun · panah lebih tebal = lebih didengarkan · area terang = jangkauan ' + reach + " ikatan</div>";
          var inReach = d.filter(function (h) { return h <= reach; }).length;
          var bars = arr.map(function (x) {
            return '<div class="br"><b>' + atomName(0, x.from) + ' →</b><span class="trk"><u style="width:' +
              (x.w * 100).toFixed(1) + '%"></u></span><s>' + f(x.w * 100, 0) + "%</s></div>";
          }).join("");
          $(root, ".ginfo").innerHTML =
            '<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px">' +
            '<b>Atom ' + atomName(0, st.a) + " (Lapis " + (st.l + 1) + ")</b>" +
            '<span class="tag-badge acc">Sudah lihat ' + inReach + " / " + d.length + " atom</span></div>" +
            '<div class="bars">' + bars + "</div>";
        }
        $(root, ".gat-mol").addEventListener("click", function (e) {
          var t = e.target.closest("[data-i]");
          if (t) { st.a = +t.dataset.i; draw(); }
        });
        wireTabs(root, ".lay", "l", function (l) { st.l = +l; draw(); });
        draw();
      });
    }
  };

  /* ---------------- Slide 7: Soft Pooling ---------------- */
  D.hooks.pooling = {
    enter: function (root) {
      once(root, function () {
        var st = { m: 0, a: hubAtom(0) };
        function draw() {
          var mol = demo.molecules[st.m], S = mol.assign;
          var dom = S.map(function (r) { return r.indexOf(Math.max.apply(null, r)); });
          var svg = fig.molSvg(mol, null, { pick: true, sel: st.a });
          $(root, ".pool-mol").innerHTML = recolorMol(svg, dom, S) +
            '<div class="k-legend">' + TOKEN.map(function (c, i) {
              return '<span><i class="k-dot" style="background:' + c + '"></i>Kelompok K' + (i + 1) + "</span>";
            }).join("") + "</div>";
          var weights = S[st.a];
          var bars = weights.map(function (w, i) {
            return '<div class="br"><b>Kelompok K' + (i + 1) + '</b><span class="trk"><u style="width:' +
              (w * 100).toFixed(1) + "%;background:" + TOKEN[i] + '"></u></span><s>' + f(w * 100, 0) + "%</s></div>";
          }).join("");
          $(root, ".pool-info").innerHTML =
            '<div style="margin-bottom:10px"><b>Atom ' + atomName(st.m, st.a) + "</b> masuk ke 4 kelompok:</div>" +
            '<div class="bars">' + bars + "</div>" +
            '<div style="margin-top:16px"><div class="cap" style="margin-bottom:6px">Hasil akhir: matriks token <b>[4 × 64]</b> (selalu 4 baris untuk obat apa pun)</div>' +
            heatSvg(T.mols[st.m].tokens, { cw: 10, ch: 18 }) + "</div>";
        }
        $(root, ".pool-mol").addEventListener("click", function (e) {
          var t = e.target.closest("[data-i]");
          if (t) { st.a = +t.dataset.i; draw(); }
        });
        wireTabs(root, ".molswap", "m", function (m) { st.m = +m; st.a = hubAtom(st.m); draw(); });
        draw();
      });
    }
  };

  /* ---------------- Slide 8: Cross-Attention ---------------- */
  D.hooks.cross = {
    enter: function (root) {
      once(root, function () {
        function buildTable(W, rPref, cPref, dir) {
          return '<table class="cg"><tr><th></th>' + [1, 2, 3, 4].map(function (k) { return "<th>" + cPref + k + "</th>"; }).join("") + "</tr>" +
            W.map(function (row, i) {
              return "<tr><th>" + rPref + (i + 1) + "</th>" + row.map(function (v, j) {
                var t = Math.max(0, Math.min(1, (v - 0.1) / 0.25));
                return '<td data-dir="' + dir + '" data-r="' + i + '" data-c="' + j + '" data-v="' + v +
                  '" style="background:' + fig.mix(t) + ";color:" + (t > 0.65 ? "#0E1316" : "#E8EDF0") + '">' +
                  f(v * 100, 0) + "%</td>";
              }).join("") + "</tr>";
            }).join("") + "</table>";
        }
        $(root, ".cg-ab").innerHTML = buildTable(T.cross_ab, "W", "A", "ab");
        $(root, ".cg-ba").innerHTML = buildTable(T.cross_ba, "A", "W", "ba");
        var read = $(root, ".cg-read");
        function explain(td) {
          $$(root, "table.cg td").forEach(function (c) { c.classList.remove("hi"); });
          td.classList.add("hi");
          var ab = td.dataset.dir === "ab";
          var src = (ab ? "Warfarin K" : "Aspirin K") + (+td.dataset.r + 1);
          var dst = (ab ? "Aspirin K" : "Warfarin K") + (+td.dataset.c + 1);
          read.innerHTML = "Saat memperbarui <b>" + src + "</b>, model mengambil <b>" + f(+td.dataset.v * 100, 1) +
            "%</b> informasi dari <b>" + dst + "</b>. (Tiap baris selalu berjumlah 100%.)";
        }
        $$(root, "table.cg td").forEach(function (td) {
          td.addEventListener("mouseenter", function () { explain(td); });
          td.addEventListener("click", function () { explain(td); });
        });
        var first = $(root, "table.cg td");
        if (first) explain(first);
      });
    }
  };

  /* ---------------- Slide 9: Fusi Simetris + Swap Demo ---------------- */
  D.hooks.fusi = {
    enter: function (root) {
      once(root, function () {
        var half = T.fusion.length / 2;
        $(root, ".st-mul").innerHTML = stripSvg(T.fusion.slice(0, half), 38);
        $(root, ".st-diff").innerHTML = stripSvg(T.fusion.slice(half), 38);
        var swapped = false;
        function renderOrder() {
          var a = swapped ? demo.pair[1] : demo.pair[0];
          var b = swapped ? demo.pair[0] : demo.pair[1];
          $(root, ".ord-a").textContent = "Obat 1: " + a + " (256 angka)";
          $(root, ".ord-b").textContent = "Obat 2: " + b + " (256 angka)";
          $(root, ".swap-eq").innerHTML = "Input: <b>" + a + " + " + b + "</b> → vektor 512 sama persis → <b>p = " + f(demo.prob, 3) + "</b>";
        }
        $(root, ".swap-btn").addEventListener("click", function () {
          swapped = !swapped;
          renderOrder();
        });
        renderOrder();
      });
    }
  };

  /* ---------------- Slide 10: MLP + Interactive Sigmoid ---------------- */
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

  D.hooks.output = {
    enter: function (root) {
      once(root, function () {
        $(root, ".s512").innerHTML = stripSvg(T.fusion, 28, 256);
        $(root, ".s128").innerHTML = stripSvg(T.h128, 28);
        $(root, ".s64").innerHTML = stripSvg(T.h64, 28);
        var slider = $(root, ".zr");
        function drawSig() {
          var z = +slider.value, p = sigmoid(z);
          var w = 640, h = 310, L = 64, R = 18, Tp = 16, B = 48;
          var sx = function (x) { return L + (x + 6) / 12 * (w - L - R); };
          var sy = function (y) { return h - B - y * (h - Tp - B); };
          var g = ['<svg viewBox="0 0 ' + w + " " + h + '" class="plot">'];
          [-6, -4, -2, 0, 2, 4, 6].forEach(function (x) {
            g.push('<line x1="' + sx(x) + '" x2="' + sx(x) + '" y1="' + sy(0) + '" y2="' + sy(1) + '" class="gr"/>' +
              '<text x="' + sx(x) + '" y="' + (h - B + 24) + '" text-anchor="middle">' + x + "</text>");
          });
          [0, 0.25, 0.5, 0.75, 1].forEach(function (y) {
            g.push('<line x1="' + sx(-6) + '" x2="' + sx(6) + '" y1="' + sy(y) + '" y2="' + sy(y) + '" class="gr"/>' +
              '<text x="' + (L - 10) + '" y="' + (sy(y) + 6) + '" text-anchor="end">' + f(y, 2) + "</text>");
          });
          g.push('<text x="' + ((L + w - R) / 2) + '" y="' + (h - 6) + '" text-anchor="middle" class="al">Logit ℓ (output MLP)</text>');
          var pts = [];
          for (var k = 0; k <= 120; k++) {
            var xv = -6 + 12 * k / 120;
            pts.push((k ? "L" : "M") + sx(xv).toFixed(1) + "," + sy(sigmoid(xv)).toFixed(1));
          }
          g.push('<path d="' + pts.join("") + '" class="ln"/>');
          g.push('<circle cx="' + sx(demo.logit) + '" cy="' + sy(demo.prob) + '" r="8" fill="#37B6A4"/>');
          g.push('<text x="' + (sx(demo.logit) + 12) + '" y="' + (sy(demo.prob) + 5) + '" fill="#37B6A4" font-size="16">Warfarin+Aspirin</text>');
          g.push('<line x1="' + sx(z) + '" x2="' + sx(z) + '" y1="' + sy(0) + '" y2="' + sy(p) + '" class="gd"/>' +
            '<line x1="' + sx(-6) + '" x2="' + sx(z) + '" y1="' + sy(p) + '" y2="' + sy(p) + '" class="gd"/>' +
            '<circle cx="' + sx(z) + '" cy="' + sy(p) + '" r="8" fill="#EBC75F"/></svg>');
          $(root, ".sigplot").innerHTML = g.join("");
          $(root, ".sig-read").innerHTML =
            '<span>Logit: <b>' + (z >= 0 ? "+" : "") + f(z, 2) + "</b></span>" +
            '<span>Peluang: <b>' + f(p * 100, 1) + "%</b></span>" +
            '<span>Jika ambang 50%: <b style="color:' + (p >= 0.5 ? "var(--acc)" : "var(--bad)") + '">' +
            (p >= 0.5 ? "Interaksi (1)" : "Tidak (0)") + "</b></span>";
        }
        slider.addEventListener("input", drawSig);
        drawSig();
      });
    }
  };

  /* ---------------- Slide 11: Hybrid Unimodal / Multimodal (MIMIC-IV) ---------------- */
  D.hooks.tahap2 = {
    enter: function (root) {
      once(root, function () {
        var scenarios = demo.hybrid_scenarios || [];
        var byKey = {};
        scenarios.forEach(function (s) { byKey[s.key] = s; });
        var chips = $$(root, ".pchip");
        function select(key) {
          var s = byKey[key] || scenarios[0];
          if (!s) return;
          chips.forEach(function (c) { c.classList.toggle("on", c.dataset.k === s.key); });
          var isMM = s.mode === "multimodal";
          var badge = $(root, ".t2-badge");
          badge.textContent = isMM ? "Multimodal · MIMIC-IV ADE" : "Unimodal · TDC DrugBank";
          badge.className = "tag-badge t2-badge " + (isMM ? "ok" : "acc");
          $(root, ".t2-mode").textContent = isMM
            ? "Cabang: h_mol[64] (freeze) + PatientEncoder[32] → 1"
            : "Cabang: h_mol[64] → Linear(64→1) (obat saja)";
          $(root, ".t2-out").textContent = f(s.prob * 100, 1) + "%";
          var lvlCol = s.risk_level === "High" ? "var(--bad)" : (s.risk_level === "Moderate" ? "var(--warn)" : "var(--good)");
          $(root, ".t2-p").innerHTML =
            'Level: <b style="color:' + lvlCol + '">' + s.risk_level + "</b> · p = " + f(s.prob, 4) +
            "<br>" + (isMM
              ? "Fitur aktif: <code>" + s.observed.join(", ") + "</code> · penalti heuristik: <b>0</b>"
              : "Skor interaksi molekuler TDC (tanpa data pasien · penalti heuristik: <b>0</b>)");
        }
        chips.forEach(function (c) {
          c.addEventListener("click", function () { select(c.dataset.k); });
        });
        select("highrisk");
      });
    }
  };

  /* ---------------- Slide 15: Confusion Matrix ---------------- */
  D.hooks.cm = {
    enter: function (root) {
      once(root, function () {
        var cmAll = D.numbers && D.numbers.cm;
        if (!cmAll) return;
        var mode = "mimic", thr = "f1_optimal";
        var modeTabs = $$(root, ".cm-mode-tabs button");
        var thrTabs = $$(root, ".cm-thr-tabs button");
        var thrWrap = $(root, ".cm-thr-tabs");
        var leftTitle = $(root, ".cm-left-title");
        var binBox = $(root, ".cm-bin-box");
        var binMetrics = $(root, ".cm-bin-metrics");
        var leftNote = $(root, ".cm-left-note");
        var rightTitle = $(root, ".cm-right-title");
        var rightBody = $(root, ".cm-right-body");

        function fmtInt(n) { return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, "."); }
        function fmtPct(x) { return (x * 100).toFixed(1).replace(".", ",") + "%"; }

        function renderBinary(b, posLbl, negLbl) {
          var tot = Math.max(1, b.n);
          binBox.innerHTML =
            '<div></div><div class="cm-hd">Prediksi: ' + negLbl + '</div><div class="cm-hd">Prediksi: ' + posLbl + "</div>" +
            '<div class="cm-hd">Aktual:<br>' + negLbl + "</div>" +
            '<div class="cm-cell cm-tn"><b>' + fmtInt(b.tn) + "</b><span>True Negative (TN)</span><small>" + fmtPct(b.tn / tot) + "</small></div>" +
            '<div class="cm-cell cm-fp"><b>' + fmtInt(b.fp) + "</b><span>False Positive (FP)</span><small>" + fmtPct(b.fp / tot) + "</small></div>" +
            '<div class="cm-hd">Aktual:<br>' + posLbl + "</div>" +
            '<div class="cm-cell cm-fn"><b>' + fmtInt(b.fn) + "</b><span>False Negative (FN)</span><small>" + fmtPct(b.fn / tot) + "</small></div>" +
            '<div class="cm-cell cm-tp"><b>' + fmtInt(b.tp) + "</b><span>True Positive (TP)</span><small>" + fmtPct(b.tp / tot) + "</small></div>";
          binMetrics.innerHTML =
            '<div class="cm-m"><b>' + fmtPct(b.accuracy) + "</b><span>Akurasi</span></div>" +
            '<div class="cm-m"><b>' + fmtPct(b.precision) + "</b><span>Precision (PPV)</span></div>" +
            '<div class="cm-m"><b>' + fmtPct(b.recall) + "</b><span>Recall (Sens.)</span></div>" +
            '<div class="cm-m"><b>' + fmtPct(b.specificity) + "</b><span>Spesifisitas</span></div>" +
            '<div class="cm-m"><b>' + b.f1.toFixed(3).replace(".", ",") + "</b><span>F1-Score</span></div>" +
            '<div class="cm-m"><b>' + fmtPct(b.npv) + "</b><span>NPV</span></div>";
        }

        function renderMcHeatmap(mc, splitLabel) {
          var K = mc.bucket_ids.length;
          var cell = 24, leftPad = 148, topPad = 42, W = leftPad + K * cell + 16, H = topPad + K * cell + 14;
          var svg = ['<svg class="cm-mc-svg" viewBox="0 0 ' + W + " " + H + '">'];
          for (var c = 0; c < K; c++) {
            var cid = mc.bucket_ids[c] === 0 ? "Lain" : "T" + mc.bucket_ids[c];
            svg.push('<text x="' + (leftPad + c * cell + cell / 2) + '" y="' + (topPad - 8) +
              '" text-anchor="middle" fill="#9fb0b9" font-size="10" font-family="ui-monospace,monospace">' + cid + "</text>");
          }
          for (var r = 0; r < K; r++) {
            var rLbl = mc.bucket_labels[r];
            if (rLbl.length > 23) rLbl = rLbl.slice(0, 22) + "…";
            svg.push('<text x="' + (leftPad - 6) + '" y="' + (topPad + r * cell + cell * 0.68) +
              '" text-anchor="end" fill="#cfd8dc" font-size="10">' + rLbl + "</text>");
            for (var c2 = 0; c2 < K; c2++) {
              var frac = mc.row_normalized[r][c2];
              var cnt = mc.counts[r][c2];
              var fill = r === c2
                ? "rgba(55,182,164," + (0.14 + 0.82 * frac).toFixed(2) + ")"
                : (cnt > 0 ? "rgba(217,84,77," + Math.min(0.85, 0.1 + 1.5 * frac).toFixed(2) + ")" : "rgba(255,255,255,0.03)");
              svg.push('<rect data-r="' + r + '" data-c="' + c2 + '" x="' + (leftPad + c2 * cell + 1) +
                '" y="' + (topPad + r * cell + 1) + '" width="' + (cell - 2) + '" height="' + (cell - 2) +
                '" rx="3" fill="' + fill + '" stroke="rgba(255,255,255,0.08)"/>');
              if (cnt > 0 && (r === c2 || frac >= 0.08)) {
                svg.push('<text pointer-events="none" x="' + (leftPad + c2 * cell + cell / 2) +
                  '" y="' + (topPad + r * cell + cell * 0.66) + '" text-anchor="middle" fill="' +
                  (frac > 0.35 ? "#0b1418" : "#dce5e9") + '" font-size="9" font-weight="600">' + cnt + "</text>");
              }
            }
          }
          svg.push("</svg>");
          var topErr = mc.top_confused_pairs.slice(0, 3).map(function (p) {
            return "<code>" + p.true_label + "</code> → <code>" + p.pred_label + "</code> (" + fmtInt(p.count) + "×)";
          }).join(" · ");
          rightBody.innerHTML =
            '<div class="cm-mc-wrap">' + svg.join("") + "</div>" +
            '<div class="cm-tip">Hover sel heatmap untuk detail. <b>Error terbanyak (' + splitLabel + "):</b> " + topErr + "</div>";
          var tip = $(rightBody, ".cm-tip");
          $$(rightBody, "rect[data-r]").forEach(function (rc) {
            rc.addEventListener("mouseenter", function () {
              var ri = +rc.dataset.r, ci = +rc.dataset.c;
              tip.innerHTML = "<b>Aktual:</b> " + mc.bucket_labels[ri] + " · <b>Prediksi:</b> " + mc.bucket_labels[ci] +
                " → <b>" + fmtInt(mc.counts[ri][ci]) + " pasangan</b> (" + fmtPct(mc.row_normalized[ri][ci]) + " baris)";
            });
          });
        }

        function draw() {
          if (mode === "mimic") {
            thrWrap.style.display = "";
            var mm = cmAll.multimodal_mimic_iv;
            var op = mm.operating_points[thr];
            leftTitle.textContent = "MIMIC-IV ADE · Ambang " + op.threshold.toFixed(3).replace(".", ",");
            renderBinary(op, "ADE Terbukti", "Non-ADE");
            leftNote.innerHTML = op.description + " · Prevalensi ADE test = <b>" + fmtPct(op.actual_positive_rate) +
              "</b> · AUROC <b>" + mm.test_auroc.toFixed(4).replace(".", ",") + "</b> · AUPRC <b>" + mm.test_auprc.toFixed(4).replace(".", ",") + "</b>.";
            rightTitle.textContent = "Perbandingan 3 Titik Operasi Klinis (Val-Tuned)";
            var rows = ["p50_medium", "f1_optimal", "p90_high"].map(function (k) {
              var o = mm.operating_points[k];
              var hi = k === thr ? ' style="background:rgba(55,182,164,0.12)"' : "";
              return "<tr" + hi + "><td><b>" + o.label + "</b></td><td>" + o.threshold.toFixed(3).replace(".", ",") +
                "</td><td>" + fmtPct(o.recall) + "</td><td>" + fmtPct(o.specificity) + "</td><td>" +
                fmtPct(o.precision) + "</td><td>" + o.f1.toFixed(3).replace(".", ",") + "</td></tr>";
            }).join("");
            rightBody.innerHTML =
              '<table class="mini-tbl" style="width:100%;font-size:14px"><thead><tr><th>Titik Operasi</th><th>Ambang</th><th>Recall</th><th>Spesifisitas</th><th>Precision</th><th>F1</th></tr></thead><tbody>' +
              rows + "</tbody></table>" +
              '<div class="small" style="margin-top:14px;line-height:1.55">' +
              "<b>Kenapa multi-threshold penting di klinis?</b><br>" +
              "• <b>p50 Sedang (0,106)</b>: skrining awal — menangkap <b>73,0%</b> kasus ADE dengan NPV <b>93,2%</b>.<br>" +
              "• <b>F1-Optimal (0,155)</b>: seimbang — F1 <b>0,304</b>, akurasi <b>71,5%</b>, Spesifisitas <b>74,6%</b>.<br>" +
              "• <b>p90 Tinggi (0,227)</b>: alert prioritas tinggi — Spesifisitas <b>91,5%</b>, Precision <b>28,5%</b> (2,3× prevalensi dasar 12,4%), menekan <i>alert fatigue</i> klinisi." +
              "</div>";
          } else {
            thrWrap.style.display = "none";
            var s1 = mode === "cold_start" ? cmAll.stage1_cold_start : cmAll.stage1_random;
            var sLbl = mode === "cold_start" ? "Cold-Start" : "Random";
            leftTitle.textContent = "Stage 1 " + sLbl + " · Biner (t = 0,50)";
            renderBinary(s1.binary_at_0_50, "Interaksi", "Non-Interaksi");
            leftNote.innerHTML = "Test TDC DrugBank (n=" + fmtInt(s1.binary_at_0_50.n) + ") · AUROC <b>" +
              s1.binary_at_0_50.auroc.toFixed(4).replace(".", ",") + "</b> · 86-Kelas Top-1 Acc <b>" +
              fmtPct(s1.multiclass_top10_plus_other.overall_top1_acc) + "</b>.";
            rightTitle.textContent = "Confusion Matrix Top-10 Kelas Mekanisme + Lainnya (86 Kelas)";
            renderMcHeatmap(s1.multiclass_top10_plus_other, sLbl);
          }
        }

        modeTabs.forEach(function (b) {
          b.addEventListener("click", function () {
            mode = b.dataset.m;
            modeTabs.forEach(function (x) { x.classList.toggle("on", x === b); });
            draw();
          });
        });
        thrTabs.forEach(function (b) {
          b.addEventListener("click", function () {
            thr = b.dataset.t;
            thrTabs.forEach(function (x) { x.classList.toggle("on", x === b); });
            draw();
          });
        });
        draw();
      });
    }
  };

  /* ---------------- Slide 16: Explainable AI (XAI) ---------------- */
  D.hooks.xai = {
    enter: function (root) {
      once(root, function () {
        var xai = D.numbers && D.numbers.xai;
        if (!xai) return;
        var molEx = xai.molecular_atom_xai_example;
        if (demo && demo.molecules && demo.molecules.length >= 2) {
          $(root, ".xai-mol-0").innerHTML = fig.molSvg(demo.molecules[0], null, { heat: molEx.drug1_atom_importance });
          $(root, ".xai-mol-1").innerHTML = fig.molSvg(demo.molecules[1], null, { heat: molEx.drug2_atom_importance });
        }
        var patTabs = $$(root, ".xai-pat-tabs button");
        var patBody = $(root, ".xai-pat-body");
        var patFoot = $(root, ".xai-pat-foot");
        var FEAT_LABEL = {
          age: "Usia Pasien", is_female: "Jenis Kelamin (P)", egfr: "Fungsi Ginjal (eGFR)",
          alt: "Enzim Hati ALT", ast: "Enzim Hati AST", bilirubin: "Bilirubin Total",
          potassium: "Kalium Serum (K+)", inr: "Koagulasi INR (PT)",
          hepatic_impairment: "Gangguan Hati", is_pregnant: "Kehamilan"
        };

        function renderGlobal() {
          var rows = xai.global_permutation_importance;
          var maxDrop = Math.max.apply(null, rows.map(function (r) { return Math.max(0.0001, r.auroc_drop_mean); }));
          var html = rows.map(function (r) {
            var pct = Math.max(2, (r.auroc_drop_mean / maxDrop) * 100);
            var col = r.group === "molecular" ? "var(--acc)" : "var(--hi)";
            return '<div class="xai-bar-row">' +
              '<div class="xai-bar-lbl">' + r.label_id + "</div>" +
              '<div class="xai-bar-trk"><div class="xai-bar-fill" style="width:' + pct.toFixed(1) + "%;background:" + col + '"></div></div>' +
              '<div class="xai-bar-val">−' + r.auroc_drop_mean.toFixed(4).replace(".", ",") + "</div></div>";
          }).join("");
          patBody.innerHTML = html;
          var wp = xai.whole_patient_branch_importance;
          var fg = xai.film_gate_global;
          patFoot.innerHTML = "Permutation Importance (5× ulang, n=161.866): acak seluruh 10 fitur klinis → ΔAUROC <b>−" +
            wp.auroc_drop_mean.toFixed(4).replace(".", ",") + "</b> · rata-rata skala FiLM gate <b>±" +
            fg.mean_abs_scale_shift.toFixed(3).replace(".", ",") + "</b> (95th pct ±" + fg.p95_abs_scale_shift.toFixed(3).replace(".", ",") + ").";
        }

        function renderCase(key) {
          var c = xai.local_patient_case_studies.filter(function (x) { return x.key === key; })[0];
          if (!c) return;
          var mx = c.multimodal_xai;
          var attrs = mx.feature_attributions.slice(0, 8);
          var maxAbs = Math.max(0.01, Math.max.apply(null, attrs.map(function (a) { return Math.abs(a.delta_prob); })));
          var bars = attrs.map(function (a) {
            var w = (Math.abs(a.delta_prob) / maxAbs) * 48;
            var left = a.delta_prob >= 0 ? 50 : (50 - w);
            var col = a.delta_prob >= 0 ? "var(--bad)" : "var(--good)";
            var sign = a.delta_prob >= 0 ? "+" : "−";
            var valTxt = sign + (Math.abs(a.delta_prob) * 100).toFixed(2).replace(".", ",") + "%";
            return '<div class="xai-bar-row">' +
              '<div class="xai-bar-lbl">' + (FEAT_LABEL[a.feature] || a.feature) + " (" + a.raw_value + ")</div>" +
              '<div class="xai-div-trk"><div class="xai-div-mid"></div><div class="xai-div-bar" style="left:' +
              left.toFixed(1) + "%;width:" + Math.max(1.5, w).toFixed(1) + "%;background:" + col + '"></div></div>' +
              '<div class="xai-bar-val" style="color:' + col + '">' + valTxt + "</div></div>";
          }).join("");
          var molShare = (mx.modality_grad_share.molecular_h_mol * 100).toFixed(0);
          var patShare = (mx.modality_grad_share.patient_clinical * 100).toFixed(0);
          patBody.innerHTML =
            '<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;padding:6px 10px;background:var(--bg2);border-radius:6px;border:1px solid var(--line)">' +
            '<div><b>' + c.label + '</b> · <span class="small">' + c.description + "</span></div>" +
            '<div><b style="font-size:20px;color:' + (c.risk_level === "High" ? "var(--bad)" : "var(--good)") + '">' +
            (c.clinical_ade_probability * 100).toFixed(1).replace(".", ",") + "%</b> (" + c.risk_level + ")</div></div>" +
            bars;
          patFoot.innerHTML = "Atribusi LOFO (Warfarin + Aspirin): baseline tanpa pasien <b>" +
            (mx.baseline_no_patient_probability * 100).toFixed(1).replace(".", ",") + "%</b> → dengan pasien <b>" +
            (mx.full_probability * 100).toFixed(1).replace(".", ",") + "%</b> · Grad×Input: Molekul <b>" +
            molShare + "%</b> vs Klinis <b>" + patShare + "%</b> · FiLM |Δscale| <b>" +
            mx.film_gate.mean_abs_scale_shift.toFixed(3).replace(".", ",") + "</b>.";
        }

        patTabs.forEach(function (b) {
          b.addEventListener("click", function () {
            patTabs.forEach(function (x) { x.classList.toggle("on", x === b); });
            if (b.dataset.v === "global") renderGlobal(); else renderCase(b.dataset.v);
          });
        });
        renderGlobal();
      });
    }
  };
})();
