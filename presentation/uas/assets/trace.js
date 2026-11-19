/* End-to-end walkthrough slide: one SMILES string turning into one probability.
 *
 * Every number drawn here was baked by presentation/uas/extract_demo.py from the
 * cold-start checkpoint and checked against the model's own forward pass, so the
 * attention arrows, embeddings and activations are the real ones for the
 * Warfarin + Aspirin pair.
 *
 * The stage is rendered straight from deck.js's step counter, never by
 * incrementing: prev() enters this slide at its last stage and the rail lets the
 * presenter jump anywhere, so every render must stand on its own. */
(function () {
  "use strict";
  var D = window.__D;
  var demo = D.demo, T = demo.trace;
  var fig = D.fig;

  var STAGES = [
    ["SMILES", "String jadi graf", "teks", "graf"],
    ["Fitur atom", "Tiap atom jadi 24 angka", "graf", "[N, 24]"],
    ["Proyeksi", "24 angka jadi 64 dimensi", "[N, 24]", "[N, 64]"],
    ["GATv2", "Atom saling berkirim pesan", "[N, 64]", "[N, 64]"],
    ["Pooling", "N atom jadi 4 kelompok", "[N, 64]", "[4, 64]"],
    ["Cross-attn", "Dua obat saling melihat", "[4, 64] x2", "[4, 64] x2"],
    ["Fusi", "Gabung simetris jadi satu vektor", "[4, 64] x2", "[512]"],
    ["Kepala MLP", "512 angka jadi satu logit", "[512]", "[1]"],
    ["Tahap 2", "Aturan risiko pasien", "p", "skor risiko"]
  ];

  /* ---------------- small drawing helpers ---------------- */

  function norm(values) {
    var hi = 0;
    values.forEach(function (v) { hi = Math.max(hi, Math.abs(v)); });
    return hi < 1e-9 ? 1 : hi;
  }

  function cells(values, perRow, title) {
    var scale = norm(values);
    var out = ['<div class="cells" style="grid-template-columns:repeat(' + perRow + ',1fr)">'];
    values.forEach(function (v, i) {
      var t = Math.abs(v) / scale;
      var col = v < 0
        ? "rgba(217,84,77," + (0.14 + 0.78 * t).toFixed(3) + ")"
        : "rgba(55,182,164," + (0.14 + 0.78 * t).toFixed(3) + ")";
      out.push('<i style="background:' + col + '" title="' + i + ": " + v + '"></i>');
    });
    out.push("</div>");
    if (title) {
      out.push('<div class="cap">' + title + " · merah negatif, teal positif · |maks| " +
        scale.toFixed(2) + "</div>");
    }
    return out.join("");
  }

  function bars(values, labels) {
    var scale = norm(values);
    return '<div class="bars">' + values.map(function (v, i) {
      return '<div class="br"><b>' + (labels ? labels[i] : "K" + (i + 1)) + "</b>" +
        '<span class="trk"><u style="width:' + (100 * Math.abs(v) / scale).toFixed(1) +
        '%"></u></span><s>' + v.toFixed(2) + "</s></div>";
    }).join("") + "</div>";
  }

  function pill(text, tone) {
    return '<span class="pl' + (tone ? " " + tone : "") + '">' + text + "</span>";
  }

  function embHeat(molIdx, layer) {
    // per-atom L2 norm of the embedding, normalised inside the molecule
    var rows = layer < 0 ? T.mols[molIdx].proj : T.mols[molIdx].emb[layer];
    var mags = rows.map(function (row) {
      var s = 0; row.forEach(function (v) { s += v * v; }); return Math.sqrt(s);
    });
    var lo = Math.min.apply(null, mags), hi = Math.max.apply(null, mags);
    if (hi - lo < 1e-9) hi = lo + 1e-9;
    return mags.map(function (m) { return (m - lo) / (hi - lo); });
  }

  function incoming(molIdx, layer, atom) {
    var tm = T.mols[molIdx], out = [];
    tm.edges.forEach(function (e, i) {
      if (e[1] === atom) out.push({ from: e[0], to: e[1], w: 0, a: tm.att[layer][i] });
    });
    var hi = 0;
    out.forEach(function (o) { hi = Math.max(hi, o.a); });
    // No per-arrow label: at this zoom the numbers collide around a hub atom,
    // and the bar list beside the molecule already gives them exactly.
    out.forEach(function (o) { o.w = hi < 1e-9 ? 0 : o.a / hi; });
    return out;
  }

  function elName(molIdx, atom) {
    return demo.molecules[molIdx].atoms[atom].el + atom;
  }

  /* ---------------- per-stage panels ---------------- */

  function stageSmiles(st) {
    return '<div class="two">' + demo.molecules.map(function (mol, i) {
      var tm = T.mols[i];
      return '<div class="pane"><h4>' + mol.name + "</h4>" +
        '<code class="smi">' + mol.smiles + "</code>" +
        '<div class="mbox">' + fig.molSvg(mol, null) + "</div>" +
        '<div class="cap">' + mol.atoms.length + " atom · " + mol.bonds.length +
        " ikatan · " + tm.edges.length + " sisi berarah</div></div>";
    }).join("") + "</div>" +
      '<div class="note">RDKit membaca string SMILES jadi graf: atom = simpul, ikatan = sisi. ' +
      'Setiap ikatan dipasang dua arah supaya pesan bisa jalan ke dua sisi.</div>';
  }

  function stageFeatures(st) {
    var mol = demo.molecules[st.mol], row = T.mols[st.mol].x[st.atom];
    var groups = [], at = 0;
    T.feat_groups.forEach(function (g) {
      var items = [];
      for (var k = 0; k < g[1]; k++, at++) {
        if (row[at] !== 0) items.push([T.feat_labels[at], row[at]]);
      }
      groups.push([g[0], items]);
    });
    return '<div class="split">' +
      '<div class="pane"><div class="mbox pick">' +
      fig.molSvg(mol, null, { pick: true, sel: st.atom }) + "</div>" +
      '<div class="cap">klik atom lain untuk melihat barisnya</div></div>' +
      '<div class="pane"><h4>Atom ' + elName(st.mol, st.atom) + " · 24 angka</h4>" +
      groups.map(function (g) {
        return '<div class="frow"><b>' + g[0] + "</b><div>" + (g[1].length
          ? g[1].map(function (it) { return pill(it[0] + " = " + it[1]); }).join("")
          : pill("semua nol")) + "</div></div>";
      }).join("") +
      cells(row, 24, "baris fitur utuh (24 kolom, kebanyakan nol)") +
      "</div></div>" +
      '<div class="note">Tidak ada fitur ikatan yang dipakai: model dilatih dengan edge_dim=None, ' +
      'jadi jenis ikatan hanya menentukan siapa tersambung ke siapa.</div>';
  }

  function stageProj(st) {
    var mol = demo.molecules[st.mol];
    var vec = T.mols[st.mol].proj[st.atom];
    return '<div class="split">' +
      '<div class="pane"><div class="mbox pick">' +
      fig.molSvg(mol, null, { pick: true, sel: st.atom, heat: embHeat(st.mol, -1) }) + "</div>" +
      '<div class="cap">warna = besar vektor atom, dinormalkan per molekul</div></div>' +
      '<div class="pane"><h4>Atom ' + elName(st.mol, st.atom) + " · 64 dimensi</h4>" +
      cells(vec, 16, "hasil Linear(24 -> 64) sebelum pesan antar atom") +
      '<div class="note">Satu lapis linear tanpa tetangga: angkanya masih murni sifat atom itu ' +
      'sendiri, belum tahu apa-apa soal lingkungannya.</div></div></div>';
  }

  function stageGat(st) {
    var mol = demo.molecules[st.mol];
    var arrows = incoming(st.mol, st.layer, st.atom);
    var vec = T.mols[st.mol].emb[st.layer][st.atom];
    return '<div class="tabs">' + [0, 1, 2].map(function (l) {
      return '<button data-layer="' + l + '"' + (l === st.layer ? ' class="on"' : "") +
        ">Lapis " + (l + 1) + "</button>";
    }).join("") + '<span class="cap">bobot attention nyata dari checkpoint cold-start</span></div>' +
      '<div class="split">' +
      '<div class="pane"><div class="mbox pick">' +
      fig.molSvg(mol, null, { pick: true, sel: st.atom, arrows: arrows, heat: embHeat(st.mol, st.layer) }) +
      '</div><div class="cap">panah = pesan masuk ke atom terpilih, tebalnya ikut bobot attention</div>' +
      "</div>" +
      '<div class="pane"><h4>Pesan masuk ke ' + elName(st.mol, st.atom) + "</h4>" +
      (arrows.length
        ? bars(arrows.map(function (a) { return a.a; }),
          arrows.map(function (a) { return elName(st.mol, a.from) + " ->"; }))
        : '<div class="note">atom ini tidak punya tetangga</div>') +
      '<div class="cap">jumlah bobot = 1 (softmax per atom tujuan, rata-rata 4 head)</div>' +
      cells(vec, 16, "embedding atom setelah lapis " + (st.layer + 1) + " (+residual, LayerNorm, LeakyReLU)") +
      "</div></div>" +
      '<div class="note">Tiga lapis, jadi satu atom akhirnya melihat tetangga sampai tiga ikatan jauhnya.</div>';
  }

  function stagePool(st) {
    var mol = demo.molecules[st.mol];
    var tokens = T.mols[st.mol].tokens;
    return '<div class="tabs">' + [0, 1, 2, 3].map(function (g) {
      return '<button data-group="' + g + '"' + (g === st.group ? ' class="on"' : "") +
        ">K" + (g + 1) + "</button>";
    }).join("") + '<span class="cap">bobot keanggotaan lunak, softmax per atom</span></div>' +
      '<div class="split">' +
      '<div class="pane"><div class="mbox pick">' +
      fig.molSvg(mol, st.group, { pick: true, sel: st.atom }) + "</div>" +
      '<div class="cap">kontras dinormalkan per molekul supaya terlihat</div></div>' +
      '<div class="pane"><h4>Atom ' + elName(st.mol, st.atom) + " milik kelompok mana</h4>" +
      bars(mol.assign[st.atom]) +
      '<h4>Token K' + (st.group + 1) + " · 64 dimensi</h4>" +
      cells(tokens[st.group], 16, "rata-rata berbobot seluruh atom molekul ini") +
      "</div></div>" +
      '<div class="note">Kelompok ini dipelajari sendiri oleh model, bukan gugus kimia yang kami ' +
      'tentukan. Uji kecocokan dengan alert CYP gagal (0.378 vs peluang acak 0.386), jadi jangan ' +
      'dibaca sebagai farmakofor.</div>';
  }

  function stageCross(st) {
    var w = st.dir === 0 ? T.cross_ab : T.cross_ba;
    var rowName = st.dir === 0 ? demo.pair[0] : demo.pair[1];
    var colName = st.dir === 0 ? demo.pair[1] : demo.pair[0];
    var rows = w.map(function (row, i) {
      return "<tr><th>K" + (i + 1) + "</th>" + row.map(function (v) {
        var t = Math.min(1, Math.max(0, (v - 0.1) / 0.25));
        return '<td style="background:' + fig.mix(t) + ';color:' +
          (v > 0.28 ? "#0E1316" : "#AFBBC2") + '">' + v.toFixed(2) + "</td>";
      }).join("") + "</tr>";
    }).join("");
    return '<div class="tabs">' +
      '<button data-dir="0"' + (st.dir === 0 ? ' class="on"' : "") + ">" + demo.pair[0] + " melihat " + demo.pair[1] + "</button>" +
      '<button data-dir="1"' + (st.dir === 1 ? ' class="on"' : "") + ">" + demo.pair[1] + " melihat " + demo.pair[0] + "</button>" +
      "</div>" +
      '<div class="split"><div class="pane"><table class="cm"><tr><th></th>' +
      w[0].map(function (_, j) { return "<th>K" + (j + 1) + "</th>"; }).join("") + "</tr>" + rows +
      '</table><div class="cap">baris = token ' + rowName + ", kolom = token " + colName +
      " · tiap baris berjumlah 1</div></div>" +
      '<div class="pane"><h4>Apa gunanya</h4>' +
      '<div class="note">Tiap token satu obat menarik informasi dari empat token obat lain, lalu ' +
      'ditambahkan kembali ke dirinya (residual + LayerNorm). Di sinilah "interaksi" benar-benar ' +
      'dihitung: sebelum lapis ini, dua obat masih diproses terpisah.</div>' +
      '<div class="note">Angkanya cukup rata (0.16-0.30). Model tidak menunjuk satu pasangan token ' +
      'sebagai penyebab interaksi, dan kami tidak mengklaim begitu.</div>' +
      "</div></div>";
  }

  function stageFusion(st) {
    var half = T.fusion.length / 2;
    return '<div class="split">' +
      '<div class="pane"><h4>Bagian 1 · hasil kali A x B</h4>' +
      cells(T.fusion.slice(0, half), 32, half + " angka") + "</div>" +
      '<div class="pane"><h4>Bagian 2 · selisih mutlak |A - B|</h4>' +
      cells(T.fusion.slice(half), 32, half + " angka") + "</div></div>" +
      '<div class="note">Dua operasi ini simetris, jadi f(A,B) = f(B,A) secara bit: urutan input ' +
      'obat tidak mengubah hasil. Itu wajib, karena "Warfarin + Aspirin" dan "Aspirin + Warfarin" ' +
      'adalah pasangan yang sama.</div>';
  }

  function stageHead(st) {
    var prob = demo.prob, logit = demo.logit;
    return '<div class="flow">' +
      '<div class="pane"><h4>512 -> 128</h4>' + cells(T.h128, 32, "LayerNorm + LeakyReLU") + "</div>" +
      '<div class="pane"><h4>128 -> 64</h4>' + cells(T.h64, 16, "LeakyReLU") + "</div>" +
      '<div class="pane out"><h4>64 -> 1</h4>' +
      '<div class="big">' + prob.toFixed(3) + "</div>" +
      '<div class="cap">logit ' + logit.toFixed(2) + " -> sigmoid -> peluang interaksi</div>" +
      '<div class="gauge"><u style="width:' + (prob * 100).toFixed(1) + '%"></u></div>' +
      "</div></div>" +
      '<div class="note">Pasangan ini (' + demo.pair.join(" + ") + ') memang berlabel interaksi ' +
      'di DrugBank, dan barisnya dibuang dari semua split, jadi label pasangan ini tidak pernah ' +
      'dilatih. Tapi kedua obatnya tetap muncul di pasangan lain pada sisi latih — ini bukan ' +
      'prediksi cold-start. Satu pasangan benar juga bukan bukti performa; angkanya tetap AUROC ' +
      'cold-start.</div>';
  }

  function stageRule(st) {
    return '<div class="flow">' +
      '<div class="pane"><h4>Dari model</h4><div class="big">' + demo.prob.toFixed(3) +
      '</div><div class="cap">peluang interaksi struktural</div></div>' +
      '<div class="pane"><h4>Penyesuaian aturan</h4>' +
      '<div class="note">usia >= 65 +0.43 · hamil +0.10 · hati +0.12 · ginjal (1 - eGFR/90) x 0.25 · ' +
      'CYP poor +0.45 · QTc +0.35 · herbal <= 0.40</div>' +
      '<div class="cap">risiko = sigmoid(logit(p) + sum delta)</div></div>' +
      '<div class="pane out"><h4>Status</h4>' +
      '<div class="note bad">Tahap 2 adalah tabel aturan dari literatur, bukan model yang dilatih, ' +
      'dan belum pernah divalidasi klinis. Dipakai untuk menyusun penjelasan, bukan untuk keputusan ' +
      'pengobatan.</div></div></div>';
  }

  var PANELS = [stageSmiles, stageFeatures, stageProj, stageGat, stagePool, stageCross,
    stageFusion, stageHead, stageRule];

  /* ---------------- wiring ---------------- */

  // The busiest atom: a hub shows several attention arrows at once, where a
  // terminal atom would show a single arrow of weight 1 and teach nothing.
  function defaultAtom(molIdx) {
    var deg = demo.molecules[molIdx].atoms.map(function () { return 0; });
    T.mols[molIdx].edges.forEach(function (e) { deg[e[1]]++; });
    var best = 0;
    deg.forEach(function (d, i) { if (d > deg[best]) best = i; });
    return best;
  }

  function slideIndex() {
    for (var i = 0; i < D.slides.length; i++) { if (D.slides[i].id === "jejak") return i; }
    return -1;
  }

  D.hooks = D.hooks || {};
  D.hooks.jejak = (function () {
    var st = { mol: 0, atom: defaultAtom(0), layer: 0, group: 0, dir: 0 };

    function render(root, stage) {
      stage = Math.max(0, Math.min(PANELS.length - 1, stage || 0));
      st.stage = stage;
      var rail = root.querySelector(".rail");
      rail.innerHTML = STAGES.map(function (s, i) {
        return '<button data-stage="' + i + '"' + (i === stage ? ' class="on"' : "") +
          "><b>" + (i + 1) + "</b><em>" + s[0] + "</em></button>";
      }).join("");

      var shapes = root.querySelector(".shapes");
      shapes.innerHTML = '<span class="in">' + STAGES[stage][2] + '</span>' +
        '<span class="ar">-></span><span class="out">' + STAGES[stage][3] + "</span>";

      root.querySelector(".stg h3").textContent = (stage + 1) + ". " + STAGES[stage][1];
      var swap = root.querySelector(".molswap");
      var picky = stage >= 1 && stage <= 4;
      swap.style.visibility = picky ? "visible" : "hidden";
      swap.innerHTML = picky ? demo.molecules.map(function (m, i) {
        return '<button data-mol="' + i + '"' + (i === st.mol ? ' class="on"' : "") + ">" + m.name + "</button>";
      }).join("") : "";

      root.querySelector(".stgbody").innerHTML = PANELS[stage](st);
      bind(root);
    }

    function bind(root) {
      var body = root.querySelector(".stgbody");
      Array.prototype.slice.call(body.querySelectorAll("circle.pk")).forEach(function (c) {
        c.style.cursor = "pointer";
        c.addEventListener("click", function () {
          st.atom = +c.dataset.i;
          render(root, st.stage);
        });
      });
      Array.prototype.slice.call(body.querySelectorAll("[data-layer]")).forEach(function (b) {
        b.addEventListener("click", function () { st.layer = +b.dataset.layer; render(root, st.stage); });
      });
      Array.prototype.slice.call(body.querySelectorAll("[data-group]")).forEach(function (b) {
        b.addEventListener("click", function () { st.group = +b.dataset.group; render(root, st.stage); });
      });
      Array.prototype.slice.call(body.querySelectorAll("[data-dir]")).forEach(function (b) {
        b.addEventListener("click", function () { st.dir = +b.dataset.dir; render(root, st.stage); });
      });
    }

    function wireOnce(root) {
      if (root.dataset.wired) return;
      root.dataset.wired = "1";
      var idx = slideIndex();
      root.querySelector(".rail").addEventListener("click", function (ev) {
        var b = ev.target.closest("button[data-stage]");
        if (!b) return;
        var stage = +b.dataset.stage;
        if (idx >= 0 && window.deck) window.deck.goTo(idx, stage); else render(root, stage);
      });
      root.querySelector(".molswap").addEventListener("click", function (ev) {
        var b = ev.target.closest("button[data-mol]");
        if (!b) return;
        st.mol = +b.dataset.mol;
        st.atom = defaultAtom(st.mol);
        render(root, st.stage);
      });
    }

    return {
      enter: function (root, step) { wireOnce(root); render(root, step); },
      step: function (root, step) { render(root, step); }
    };
  })();
})();
