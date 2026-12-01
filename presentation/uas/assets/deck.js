/* PharmaGNN UAS deck engine.
 *
 * Slides live on a 2D "world" plane, one serpentine row per chapter. The camera
 * pans and zooms between them; a dashed route line and a moving dot show where
 * the talk is in that plane. Data comes from window.__D, emitted by build_deck.py.
 *
 * Keys: left/right or space = step, O = overview, S = presenter window,
 * F = fullscreen, Home/End = first/last.
 * URL flags: ?presenter (speaker notes), ?script (printable script), ?ov (overview).
 */
(function () {
  "use strict";

  var D = window.__D;
  var S = D.slides;
  var W = 1600, H = 900, GX = 420, GY = 700, ROW_PAD = 300;
  var qs = new URLSearchParams(location.search);

  /* ---------------- layout ---------------- */
  var chapters = [];
  S.forEach(function (s) {
    if (!chapters.length || chapters[chapters.length - 1].name !== s.ch) {
      chapters.push({ name: s.ch, from: S.indexOf(s), count: 0 });
    }
    chapters[chapters.length - 1].count++;
  });

  var pos = [];
  (function layout() {
    var ri = 0, i = 0;
    chapters.forEach(function (ch) {
      var y = ri * (H + GY) + ROW_PAD;
      for (var c = 0; c < ch.count; c++) {
        var col = ri % 2 === 0 ? c : ch.count - 1 - c;
        pos[i] = { x: col * (W + GX), y: y, row: ri };
        i++;
      }
      ch.y = y;
      ch.row = ri;
      ri++;
    });
  })();

  function esc(t) {
    return String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  /* ---------------- presenter page ---------------- */
  function sayHtml(say) {
    return esc(say || "").replace(/\[klik\]/g, '<span class="k">[klik]</span>');
  }

  if (qs.has("script")) {
    document.body.className = "doc";
    var total = S.reduce(function (a, s) { return a + (s.t || 0); }, 0);
    var out = ['<div class="doc-wrap"><h1>' + esc(D.meta.title) + " — naskah</h1>",
      '<p class="small">' + esc(D.meta.sub) + " · " + S.length + " slide · rencana " +
      Math.round(total / 60) + " menit</p>"];
    S.forEach(function (s, i) {
      out.push("<h2>" + (i + 1) + ". " + esc(s.tag) + ' <span class="pv-meta">' +
        esc(s.ch) + " · " + (s.t || 0) + "s</span></h2>");
      out.push('<p class="pv-say">' + sayHtml(s.say) + "</p>");
      if (s.ask && s.ask.length) {
        out.push('<div class="doc-qa"><b>Kalau Bapaknya tanya:</b>' +
          s.ask.map(function (qa) {
            if (Array.isArray(qa)) {
              return "<p><em>" + esc(qa[0]) + "</em><br>" + esc(qa[1]) + "</p>";
            }
            return "<p>" + esc(qa) + "</p>";
          }).join("") + "</div>");
      }
    });
    out.push("</div>");
    document.body.innerHTML = out.join("");
    return;
  }

  if (qs.has("presenter")) {
    document.body.className = "pv";
    document.body.innerHTML = '<div class="pv-wrap" id="pv"></div>';
    var pv = document.getElementById("pv");
    var startedAt = Date.now();
    var cur = 0;
    function elapsed() {
      var s = Math.floor((Date.now() - startedAt) / 1000);
      return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
    }
    function planned(i) {
      var acc = 0;
      for (var j = 0; j <= i; j++) acc += S[j].t || 0;
      return Math.floor(acc / 60) + ":" + String(acc % 60).padStart(2, "0");
    }
    function draw() {
      var s = S[cur], nx = S[cur + 1];
      pv.innerHTML = '<div class="pv-head"><h1>' + (cur + 1) + ". " + esc(s.tag) +
        '</h1><span class="pv-meta">' + esc(s.ch) + "</span>" +
        '<span class="pv-meta" style="margin-left:auto">' + elapsed() + " / " + planned(cur) +
        "</span></div>" +
        '<div class="pv-say">' + sayHtml(s.say) + "</div>" +
        (s.ask && s.ask.length ? '<div class="pv-next"><b>Tanya-jawab yang mungkin</b><br>' +
          s.ask.map(function (qa) {
            return "<br><em>" + esc(qa[0]) + "</em><br>" + esc(qa[1]);
          }).join("") + "</div>" : "") +
        '<div class="pv-next">Berikutnya: ' + (nx ? esc(nx.tag) : "selesai") + "</div>";
    }
    window.addEventListener("message", function (ev) {
      if (ev.data && typeof ev.data.pos === "number") { cur = ev.data.pos; draw(); }
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight" || e.key === " ") { if (window.opener) window.opener.postMessage({ nav: 1 }, "*"); }
      if (e.key === "ArrowLeft") { if (window.opener) window.opener.postMessage({ nav: -1 }, "*"); }
    });
    setInterval(draw, 1000);
    draw();
    if (window.opener) window.opener.postMessage({ ready: 1 }, "*");
    return;
  }

  /* ---------------- stage ---------------- */
  var stage = document.createElement("div");
  stage.id = "stage";
  var world = document.createElement("div");
  world.id = "world";
  stage.appendChild(world);
  document.body.appendChild(stage);

  var hud = document.createElement("div");
  hud.id = "hud";
  hud.innerHTML = '<span class="ttl"></span><span class="ch"></span>' +
    '<span class="rt">&larr; &rarr; melangkah · O peta · S pembicara · F layar penuh</span>';
  document.body.appendChild(hud);
  var prog = document.createElement("div");
  prog.id = "prog";
  document.body.appendChild(prog);

  var maxX = 0, maxY = 0;
  pos.forEach(function (p) { maxX = Math.max(maxX, p.x + W); maxY = Math.max(maxY, p.y + H); });

  var svgNS = "http://www.w3.org/2000/svg";
  var route = document.createElementNS(svgNS, "svg");
  route.id = "route";
  route.setAttribute("width", maxX + 400);
  route.setAttribute("height", maxY + 400);
  var routePath = document.createElementNS(svgNS, "path");
  var dd = [];
  pos.forEach(function (p, i) {
    var cx = p.x + W / 2, cy = p.y + H / 2;
    if (i === 0) { dd.push("M" + cx + " " + cy); return; }
    var q = pos[i - 1];
    if (q.row !== p.row) {
      var mx = (q.x + p.x) / 2 + W / 2;
      dd.push("C" + (q.x + W / 2) + " " + (q.y + H + GY / 2) + " " + mx + " " + (p.y - GY / 2) + " " + cx + " " + cy);
    } else {
      dd.push("L" + cx + " " + cy);
    }
  });
  routePath.setAttribute("d", dd.join(" "));
  route.appendChild(routePath);
  var parcel = document.createElementNS(svgNS, "circle");
  parcel.id = "parcel";
  parcel.setAttribute("r", 11);
  route.appendChild(parcel);
  world.appendChild(route);

  chapters.forEach(function (ch) {
    var el = document.createElement("div");
    el.className = "chap";
    el.textContent = ch.name;
    el.style.left = "0px";
    el.style.top = (ch.y - ROW_PAD + 20) + "px";
    world.appendChild(el);
  });

  var nodes = S.map(function (s, i) {
    var el = document.createElement("div");
    el.className = "st";
    el.id = "s-" + s.id;
    el.style.left = pos[i].x + "px";
    el.style.top = pos[i].y + "px";
    el.innerHTML = '<div class="plate"><b>' + String(i + 1).padStart(2, "0") + "</b><span>" +
      esc(s.ch) + "</span><span>/</span><span>" + esc(s.tag) + '</span><span class="sp">' +
      esc(D.meta.short) + "</span></div>" + s.html +
      (s.src ? '<div class="src">sumber: ' + esc(s.src) + "</div>" : "");
    el.addEventListener("click", function () {
      if (document.body.classList.contains("ov")) { document.body.classList.remove("ov"); goTo(i, 0); }
    });
    world.appendChild(el);
    return el;
  });

  /* ---------------- camera ---------------- */
  var cam = { x: 0, y: 0, z: 1 };
  var anim = null;

  function apply() {
    world.style.transform = "translate(" + cam.x + "px," + cam.y + "px) scale(" + cam.z + ")";
  }

  function camFor(i, zoom) {
    var p = pos[i];
    var vw = innerWidth, vh = innerHeight - 44;
    var z = zoom || Math.min(vw / (W + 150), vh / (H + 120));
    return { x: vw / 2 - (p.x + W / 2) * z, y: vh / 2 - (p.y + H / 2) * z, z: z };
  }

  function camOverview() {
    var vw = innerWidth, vh = innerHeight - 44;
    var z = Math.min(vw / (maxX + 200), vh / (maxY + 200));
    return { x: (vw - maxX * z) / 2, y: (vh - maxY * z) / 2, z: z };
  }

  function flyTo(target, ms) {
    if (anim) cancelAnimationFrame(anim);
    var from = { x: cam.x, y: cam.y, z: cam.z };
    var t0 = performance.now();
    var dur = ms == null ? 760 : ms;
    function tick(now) {
      var u = Math.min(1, (now - t0) / dur);
      var e = u < .5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
      cam.x = from.x + (target.x - from.x) * e;
      cam.y = from.y + (target.y - from.y) * e;
      cam.z = from.z + (target.z - from.z) * e;
      apply();
      if (u < 1) anim = requestAnimationFrame(tick);
    }
    anim = requestAnimationFrame(tick);
  }

  /* ---------------- navigation ---------------- */
  var idx = 0, step = 0, pvWin = null;

  function frags(i) {
    return Array.prototype.slice.call(nodes[i].querySelectorAll("[data-f]"))
      .sort(function (a, b) { return (+a.dataset.f) - (+b.dataset.f); });
  }

  function showFrags(i, k) {
    frags(i).forEach(function (el) { el.classList.toggle("in", (+el.dataset.f) <= k); });
  }

  function maxStep(i) {
    // A slide may declare its own step count when the steps drive a JS figure
    // instead of revealing [data-f] markup.
    if (S[i].steps) { return S[i].steps - 1; }
    return frags(i).reduce(function (m, el) { return Math.max(m, +el.dataset.f); }, 0);
  }

  function markParcel(i) {
    var p = pos[i];
    parcel.setAttribute("cx", p.x + W / 2);
    parcel.setAttribute("cy", p.y + H / 2);
  }

  function goTo(i, k) {
    i = Math.max(0, Math.min(S.length - 1, i));
    var prev = idx;
    // The hook table, not the slide payload, is where leave handlers live.
    if (prev !== i && D.hooks && D.hooks[S[prev].id] && D.hooks[S[prev].id].leave) {
      hooks(prev, "leave");
    }
    idx = i;
    step = k == null ? 0 : k;
    nodes.forEach(function (el, j) { el.classList.toggle("act", j === i); });
    showFrags(i, step);
    markParcel(i);
    flyTo(camFor(i));
    hud.querySelector(".ttl").textContent = (i + 1) + "/" + S.length + "  " + S[i].tag;
    hud.querySelector(".ch").textContent = S[i].ch;
    prog.style.width = ((i + 1) / S.length * 100) + "%";
    hooks(i, "enter");
    if (pvWin && !pvWin.closed) pvWin.postMessage({ pos: i }, "*");
    history.replaceState(null, "", "#" + (i + 1));
  }

  function hooks(i, name) {
    var fn = D.hooks && D.hooks[S[i].id] && D.hooks[S[i].id][name];
    if (fn) { try { fn(nodes[i], step); } catch (e) { console.error(e); } }
  }

  function next() {
    if (step < maxStep(idx)) { step++; showFrags(idx, step); hooks(idx, "step"); return; }
    if (idx < S.length - 1) goTo(idx + 1, 0);
  }

  function prev() {
    if (step > 0) { step--; showFrags(idx, step); hooks(idx, "step"); return; }
    if (idx > 0) goTo(idx - 1, maxStep(idx - 1));
  }

  function overview(on) {
    document.body.classList.toggle("ov", on);
    if (on) { nodes.forEach(function (el) { el.classList.add("act"); }); flyTo(camOverview(), 620); }
    else { goTo(idx, step); }
  }

  document.addEventListener("keydown", function (e) {
    if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    if (e.key === "ArrowRight" || e.key === " " || e.key === "PageDown") { e.preventDefault(); next(); }
    else if (e.key === "ArrowLeft" || e.key === "PageUp") { e.preventDefault(); prev(); }
    else if (e.key === "Home") goTo(0, 0);
    else if (e.key === "End") goTo(S.length - 1, 0);
    else if (e.key === "o" || e.key === "O") overview(!document.body.classList.contains("ov"));
    else if (e.key === "f" || e.key === "F") {
      if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen();
    } else if (e.key === "s" || e.key === "S") {
      pvWin = window.open(location.pathname + "?presenter", "pharmagnn-presenter", "width=900,height=700");
    }
  });

  window.addEventListener("message", function (ev) {
    if (ev.data && ev.data.nav === 1) next();
    if (ev.data && ev.data.nav === -1) prev();
    if (ev.data && ev.data.ready && pvWin) pvWin.postMessage({ pos: idx }, "*");
  });

  var wheelLock = 0;
  stage.addEventListener("wheel", function (e) {
    var now = Date.now();
    if (now - wheelLock < 520) return;
    if (Math.abs(e.deltaY) < 18 && Math.abs(e.deltaX) < 18) return;
    wheelLock = now;
    if (e.deltaY > 0 || e.deltaX > 0) next(); else prev();
  }, { passive: true });

  var touchX = null;
  stage.addEventListener("touchstart", function (e) { touchX = e.touches[0].clientX; }, { passive: true });
  stage.addEventListener("touchend", function (e) {
    if (touchX == null) return;
    var dx = e.changedTouches[0].clientX - touchX;
    if (Math.abs(dx) > 60) { dx < 0 ? next() : prev(); }
    touchX = null;
  }, { passive: true });

  window.addEventListener("resize", function () {
    if (document.body.classList.contains("ov")) flyTo(camOverview(), 0); else flyTo(camFor(idx), 0);
  });

  // Draw every JS-rendered slide once, so figures are already there when the
  // camera flies past them or the overview shows all slides at once.
  if (D.hooks) {
    S.forEach(function (s, i) { if (D.hooks[s.id] && D.hooks[s.id].enter) hooks(i, "enter"); });
  }

  var start = Math.max(0, (parseInt(location.hash.slice(1), 10) || 1) - 1);
  cam = camFor(start);
  apply();
  goTo(start, 0);
  if (qs.has("ov")) overview(true);
  function goToId(id, k) {
    for (var i = 0; i < S.length; i++) {
      if (S[i].id === id) {
        document.body.classList.remove("ov");
        goTo(i, k == null ? 0 : k);
        return;
      }
    }
  }
  window.deck = { goTo: goTo, goToId: goToId, next: next, prev: prev, slides: S, overview: overview };
})();
