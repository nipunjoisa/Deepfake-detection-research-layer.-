/* ============================================================
   DEEPFAKE DETECTION V2 — research story
   Scroll progress · reveal-on-scroll · nav scrollspy
   ============================================================ */
(function () {
  'use strict';

  var progress = document.getElementById('progress');
  var navLinks = Array.prototype.slice.call(document.querySelectorAll('.nav-links a'));
  var spyEls = Array.prototype.slice.call(document.querySelectorAll('header[id], section[id], footer[id]'));

  /* ---------- reading progress ---------- */
  function updateProgress() {
    var max = document.documentElement.scrollHeight - window.innerHeight;
    var pct = max > 0 ? (window.scrollY / max) * 100 : 0;
    progress.style.width = pct + '%';
  }

  /* ---------- scrollspy ---------- */
  function updateSpy() {
    // the block whose top has most recently passed the nav line (dividers count, so a
    // link never stays lit while you are looking at the next layer's title page)
    var line = window.scrollY + (window.innerHeight * 0.32), current = null;
    for (var i = 0; i < spyEls.length; i++) {
      if (spyEls[i].offsetTop <= line) current = spyEls[i].id;
    }
    navLinks.forEach(function (a) { a.classList.toggle('active', a.getAttribute('href') === '#' + current); });
  }

  /* ---------- rAF-throttled scroll handler ---------- */
  var ticking = false;
  window.addEventListener('scroll', function () {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () {
      updateProgress();
      updateSpy();
      ticking = false;
    });
  }, { passive: true });

  window.addEventListener('resize', function () { updateProgress(); updateSpy(); });

  /* ---------- reveal on scroll ---------- */
  var reveals = Array.prototype.slice.call(document.querySelectorAll('.reveal'));

  function revealAll() { reveals.forEach(function (el) { el.classList.add('in'); }); }

  if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        e.target.classList.add('in');
        io.unobserve(e.target);   // reveal once, don't re-animate on scroll back
      });
    }, { rootMargin: '0px 0px -12% 0px', threshold: 0.08 });

    reveals.forEach(function (el) { io.observe(el); });

    // Watchdog: content must never stay hidden. If the observer hasn't fired for
    // anything shortly after load (background tab, odd projector browser, no
    // compositing), abandon the animation and show the page.
    setTimeout(function () {
      if (!document.querySelector('.reveal.in')) { io.disconnect(); revealAll(); }
    }, 1500);
  } else {
    revealAll();   // no observer support — show everything rather than hiding content
  }

  /* ---------- looping dataset previews: play only while on screen ----------
     Browsers defer autoplay for offscreen media, so a video below the fold can
     stay paused after scrolling to it. This starts them on entry and pauses on
     exit, which also keeps two videos from decoding for the whole presentation. */
  (function initLoopingPreviews() {
    var vids = Array.prototype.slice.call(document.querySelectorAll('.dclip video, .soft-video'));
    if (!vids.length || !('IntersectionObserver' in window)) return;

    var vio = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) {
          var p = e.target.play();
          if (p && p.catch) p.catch(function () {});   // autoplay refusal is not fatal
        } else {
          e.target.pause();
        }
      });
    }, { threshold: 0.2 });

    vids.forEach(function (v) { vio.observe(v); });
  })();

  /* ---------- status track: hovering a stage swaps the black panel ---------- */
  (function initStatusTrack() {
    var stages = Array.prototype.slice.call(document.querySelectorAll('.stage[data-stage]'));
    if (!stages.length) return;

    var cards = Array.prototype.slice.call(document.querySelectorAll('.st-card'));

    function show(stage) {
      cards.forEach(function (c) { c.classList.toggle('is-active', c.dataset.detail === stage); });
      stages.forEach(function (s) { s.classList.toggle('is-reading', s.dataset.stage === stage); });
    }

    stages.forEach(function (s) {
      s.addEventListener('mouseenter', function () { show(s.dataset.stage); });
      s.addEventListener('focus',      function () { show(s.dataset.stage); });
    });
  })();

  /* ---------- dialogs: model boxes, datasets, pipeline and training-flow panels ----------
     Text for the small info popups is read from <template id="info-…"> blocks in
     index.html, so wording can be edited there. Every close path (×, Esc, backdrop)
     releases the scroll lock and returns focus synchronously — the async 'close'
     event alone is not relied on. */
  (function initDialogs() {
    function wire(dlg) {
      var opener = null;
      function release() {
        document.documentElement.classList.remove('dialog-open');
        if (opener) { var o = opener; opener = null; o.focus(); }
      }
      function close() { if (dlg.open) dlg.close(); release(); }

      var x = dlg.querySelector('.info-close');
      if (x) x.addEventListener('click', close);

      // a click on the dimmed backdrop (outside the panel's own box) closes it
      dlg.addEventListener('click', function (e) {
        var r = dlg.getBoundingClientRect();
        var inside = e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
        if (!inside) close();
      });
      dlg.addEventListener('cancel', release);   // Esc
      dlg.addEventListener('close', release);

      return {
        open: function (from) {
          opener = from;
          document.documentElement.classList.add('dialog-open');
          dlg.showModal();
        }
      };
    }

    function activate(el, handler) {
      el.addEventListener('click', handler);
      // non-button elements (role="button") need Enter / Space wired by hand
      if (el.tagName !== 'BUTTON') {
        el.addEventListener('keydown', function (e) {
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); handler(); }
        });
      }
    }

    // ----- small info popups -----
    var info = document.getElementById('infoDialog');
    if (info && typeof info.showModal === 'function') {
      var infoCtl = wire(info);
      var eyebrow = document.getElementById('infoEyebrow');
      var title   = document.getElementById('infoTitle');
      var body    = document.getElementById('infoBody');

      Array.prototype.forEach.call(document.querySelectorAll('[data-info]'), function (el) {
        activate(el, function () {
          var tpl = document.getElementById('info-' + el.dataset.info);
          if (!tpl) return;
          eyebrow.textContent = tpl.dataset.eyebrow || '';
          title.textContent   = tpl.dataset.title || '';
          body.innerHTML = '';
          body.appendChild(tpl.content.cloneNode(true));
          infoCtl.open(el);
        });
      });
    }

    // ----- full panels: attribute on the trigger -> id of the dialog -----
    [['data-pipeline', 'pipeDialog'], ['data-train', 'trainDialog'], ['data-sizes', 'sizeDialog']].forEach(function (pair) {
      var dlg = document.getElementById(pair[1]);
      if (!dlg || typeof dlg.showModal !== 'function') return;
      var ctl = wire(dlg);
      Array.prototype.forEach.call(document.querySelectorAll('[' + pair[0] + ']'), function (el) {
        activate(el, function () { ctl.open(el); });
      });
    });
  })();

  /* ---------- architecture map ----------
     The map carries labels only; everything else is in the right-hand panel.
     - Connectors are drawn from the real on-screen position of each box, so branches
       and merges always meet the boxes exactly, at any width.
     - Panel content follows hover with a short "intent" check: it switches only once
       the pointer slows down over a box, so sweeping across one box on the way to the
       panel (to click something inside it) does not change what is showing.
     - Click or keyboard focus selects immediately. The last selection stays put. */
  (function initArchMap() {
    var map = document.querySelector('.am');
    if (!map) return;

    var svg = map.querySelector('.am-svg');
    var anchors = {};
    Array.prototype.forEach.call(map.querySelectorAll('[data-anchor]'), function (n) { anchors[n.dataset.anchor] = n; });

    var edges = [
      ['input', 'pre'],
      ['pre', 'face'], ['pre', 'deg'],
      ['face', 'model'], ['deg', 'model'],
      ['clip', 'peft'],
      ['model', 'shared'],
      ['shared', 'temporal'],
      ['temporal', 'head'],
      ['head', 'aux'], ['head', 'audit'],
      ['aux', 'contract'], ['audit', 'contract']
    ];

    var current = null;

    function draw() {
      var mb = map.getBoundingClientRect();
      if (!mb.width || !mb.height) return;
      svg.setAttribute('viewBox', '0 0 ' + mb.width + ' ' + mb.height);
      svg.setAttribute('width', mb.width);
      svg.setAttribute('height', mb.height);

      var out = '';
      edges.forEach(function (e, i) {
        var a = anchors[e[0]], b = anchors[e[1]];
        if (!a || !b) return;
        var ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
        var x1 = ra.left - mb.left + ra.width / 2, y1 = ra.bottom - mb.top;
        var x2 = rb.left - mb.left + rb.width / 2, y2 = rb.top - mb.top;
        var dy = (y2 - y1) * 0.5;
        var d = 'M' + x1 + ' ' + y1 + ' C' + x1 + ' ' + (y1 + dy) + ' ' + x2 + ' ' + (y2 - dy) + ' ' + x2 + ' ' + (y2 - 7);
        var head = 'M' + (x2 - 5) + ' ' + (y2 - 9) + ' L' + x2 + ' ' + (y2 - 1) + ' L' + (x2 + 5) + ' ' + (y2 - 9);
        out += '<g class="am-edge' + (current && (e[0] === current || e[1] === current) ? ' is-lit' : '') +
               '" data-a="' + e[0] + '" data-b="' + e[1] + '" style="--i:' + i + '">' +
               '<path class="am-base" pathLength="100" d="' + d + '"/>' +
               '<path class="am-head" d="' + head + '"/>' +
               '<path class="am-pulse" pathLength="100" d="' + d + '"/></g>';
      });
      svg.innerHTML = out;
    }

    // ----- selection -----
    var cards = Array.prototype.slice.call(document.querySelectorAll('.mm-card'));

    function show(stage) {
      current = stage;
      cards.forEach(function (c) { c.classList.toggle('is-active', c.dataset.detail === stage); });
      Array.prototype.forEach.call(map.querySelectorAll('[data-stage]'), function (n) {
        n.classList.toggle('is-reading', n.dataset.stage === stage);
      });
      Array.prototype.forEach.call(svg.querySelectorAll('.am-edge'), function (g) {
        g.classList.toggle('is-lit', g.dataset.a === stage || g.dataset.b === stage);
      });
    }

    function stageAt(target) {
      var el = target && target.closest ? target.closest('[data-stage]') : null;
      return el && map.contains(el) ? el.dataset.stage : null;
    }

    // ----- hover with intent -----
    // A box only wins once the pointer has stayed (almost) still over it for a full
    // interval. Each time the pointer enters a different box the timer restarts, so a
    // quick sweep across one box never registers, however the events happen to line up.
    var INTERVAL = 110, REST_PX = 7;
    var candidate = null, timer = null, px = 0, py = 0, lx = 0, ly = 0;

    function compare() {
      timer = null;
      if (!candidate) return;
      var dx = px - lx, dy = py - ly;
      if (dx * dx + dy * dy <= REST_PX * REST_PX) {
        if (candidate !== current) show(candidate);
      } else {
        lx = px; ly = py;                       // still travelling — measure again
        timer = setTimeout(compare, INTERVAL);
      }
    }

    map.addEventListener('mousemove', function (e) { px = e.clientX; py = e.clientY; });
    map.addEventListener('mouseover', function (e) {
      var s = stageAt(e.target);
      if (s === candidate) return;
      candidate = s;
      clearTimeout(timer); timer = null;
      px = lx = e.clientX; py = ly = e.clientY;
      if (s && s !== current) timer = setTimeout(compare, INTERVAL);
    });
    map.addEventListener('mouseleave', function () { clearTimeout(timer); timer = null; candidate = null; });

    // ----- click / keyboard select immediately -----
    map.addEventListener('click',   function (e) { var s = stageAt(e.target); if (s) show(s); });
    map.addEventListener('focusin', function (e) { var s = stageAt(e.target); if (s) show(s); });

    // ----- keep the connectors in step with layout -----
    show('input');
    draw();
    window.addEventListener('resize', draw);
    window.addEventListener('load', draw);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(draw);
    if (window.ResizeObserver) new ResizeObserver(draw).observe(map);
  })();

  /* ---------- top panel: two black layer buttons ----------
     Clicking a button slides that layer's section links open beside it (the other
     layer's button stays next to them); clicking it again folds them away. Opening
     one layer closes the other, so at most one panel is ever out. The brand steps
     aside while a panel is open so the links have room. */
  (function initLayerNav() {
    var nav = document.getElementById('nav');
    if (!nav) return;

    var panels = {};
    Array.prototype.forEach.call(nav.querySelectorAll('.lpanel'), function (p) { panels[p.dataset.panel] = p; });

    function width(p) { return p.firstElementChild.scrollWidth + 8; }

    function setOpen(n, open) {
      var p = panels[n];
      if (!p) return;
      var b = nav.querySelector('.lbtn[data-layer="' + n + '"]');
      p.classList.toggle('is-open', open);
      p.style.maxWidth = open ? width(p) + 'px' : '0px';
      if (b) b.setAttribute('aria-expanded', open ? 'true' : 'false');
    }

    Array.prototype.forEach.call(nav.querySelectorAll('.lbtn'), function (b) {
      b.addEventListener('click', function () {
        var n = b.dataset.layer;
        var wasOpen = panels[n].classList.contains('is-open');
        Object.keys(panels).forEach(function (k) { if (k !== n) setOpen(k, false); });
        setOpen(n, !wasOpen);
        nav.classList.toggle('has-open', !wasOpen);
      });
    });

    window.addEventListener('resize', function () {
      Object.keys(panels).forEach(function (k) {
        if (panels[k].classList.contains('is-open')) panels[k].style.maxWidth = width(panels[k]) + 'px';
      });
    });
  })();

  /* ---------- flow diagrams ----------
     A .fd container lists its connectors in data-edges:
        "a>b; a>c|d; e|f>g:h:optional label"
     a|b means "each of", the optional :h draws side-to-side instead of top-to-bottom,
     and a third field labels the connector. Endpoints come from the real on-screen
     position of each [data-anchor] box, so they always meet the boxes exactly. */
  (function initFlows() {
    var flows = Array.prototype.slice.call(document.querySelectorAll('.fd[data-edges]'));
    if (!flows.length) return;

    function parse(str) {
      var out = [];
      str.split(';').forEach(function (g) {
        g = g.trim();
        if (!g) return;
        var parts = g.split(':');
        var pair = parts[0].split('>');
        var mode = (parts[1] || 'v').trim();
        var label = parts.slice(2).join(':').trim();
        var A = pair[0].split('|').map(function (s) { return s.trim(); });
        var B = pair[1].split('|').map(function (s) { return s.trim(); });
        A.forEach(function (a) { B.forEach(function (b) { out.push({ a: a, b: b, mode: mode, label: label }); }); });
      });
      return out;
    }

    function bez(t, p0, p1, p2, p3) {
      var u = 1 - t;
      return u * u * u * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t * t * t * p3;
    }

    flows.forEach(function (fd) {
      var svg = fd.querySelector('.am-svg');
      var edges = parse(fd.dataset.edges);
      if (!svg) return;

      function draw() {
        var mb = fd.getBoundingClientRect();
        if (!mb.width || !mb.height) return;
        svg.setAttribute('viewBox', '0 0 ' + mb.width + ' ' + mb.height);
        svg.setAttribute('width', mb.width);
        svg.setAttribute('height', mb.height);

        Array.prototype.forEach.call(fd.querySelectorAll('.fd-elabel'), function (l) { l.parentNode.removeChild(l); });

        var out = '', labels = [];
        edges.forEach(function (e, i) {
          var a = fd.querySelector('[data-anchor="' + e.a + '"]');
          var b = fd.querySelector('[data-anchor="' + e.b + '"]');
          if (!a || !b) return;
          var ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
          var x1, y1, x2, y2, c1x, c1y, c2x, c2y, ex, ey, head;

          if (e.mode === 'h') {
            x1 = ra.right - mb.left;  y1 = ra.top - mb.top + ra.height / 2;
            x2 = rb.left - mb.left;   y2 = rb.top - mb.top + rb.height / 2;
            var dx = (x2 - x1) * 0.5;
            c1x = x1 + dx; c1y = y1; c2x = x2 - dx; c2y = y2; ex = x2 - 7; ey = y2;
            head = 'M' + (x2 - 9) + ' ' + (y2 - 5) + ' L' + (x2 - 1) + ' ' + y2 + ' L' + (x2 - 9) + ' ' + (y2 + 5);
          } else {
            x1 = ra.left - mb.left + ra.width / 2;  y1 = ra.bottom - mb.top;
            x2 = rb.left - mb.left + rb.width / 2;  y2 = rb.top - mb.top;
            var dy = (y2 - y1) * 0.5;
            c1x = x1; c1y = y1 + dy; c2x = x2; c2y = y2 - dy; ex = x2; ey = y2 - 7;
            head = 'M' + (x2 - 5) + ' ' + (y2 - 9) + ' L' + x2 + ' ' + (y2 - 1) + ' L' + (x2 + 5) + ' ' + (y2 - 9);
          }

          var d = 'M' + x1 + ' ' + y1 + ' C' + c1x + ' ' + c1y + ' ' + c2x + ' ' + c2y + ' ' + ex + ' ' + ey;
          out += '<g class="am-edge" style="--i:' + i + '">' +
                 '<path class="am-base" pathLength="100" d="' + d + '"/>' +
                 '<path class="am-head" d="' + head + '"/>' +
                 '<path class="am-pulse" pathLength="100" d="' + d + '"/></g>';

          if (e.label) labels.push({ text: e.label, x: bez(0.5, x1, c1x, c2x, ex), y: bez(0.5, y1, c1y, c2y, ey) });
        });
        svg.innerHTML = out;

        labels.forEach(function (l) {
          var s = document.createElement('span');
          s.className = 'fd-elabel';
          s.textContent = l.text;
          s.style.left = l.x + 'px';
          s.style.top = l.y + 'px';
          fd.appendChild(s);
        });
      }

      draw();
      window.addEventListener('resize', draw);
      window.addEventListener('load', draw);
      if (document.fonts && document.fonts.ready) document.fonts.ready.then(draw);
      if (window.ResizeObserver) new ResizeObserver(draw).observe(fd);
    });
  })();

  /* ---------- platform tabs: fixed rail, swapping panel ---------- */
  (function initTabs() {
    var rail = document.querySelector('.tab-rail');
    if (!rail) return;

    var tabs = Array.prototype.slice.call(rail.querySelectorAll('.tab'));

    function select(name, focusTab) {
      tabs.forEach(function (t) {
        var on = t.dataset.panel === name;
        t.classList.toggle('is-active', on);
        t.setAttribute('aria-selected', on ? 'true' : 'false');
        if (on && focusTab) t.focus();
      });
      document.querySelectorAll('.tab-panels .panel').forEach(function (p) {
        var on = p.id === 'p-' + name;
        p.classList.toggle('is-active', on);
        p.hidden = !on;
        // pause any video in a panel the viewer just left
        if (!on) p.querySelectorAll('video').forEach(function (v) { v.pause(); });
      });
    }

    tabs.forEach(function (t) {
      t.addEventListener('click', function () { select(t.dataset.panel); });
    });

    // arrow-key navigation across the rail
    rail.addEventListener('keydown', function (e) {
      var i = tabs.indexOf(document.activeElement);
      if (i === -1) return;
      var to = null;
      if (e.key === 'ArrowDown' || e.key === 'ArrowRight') to = (i + 1) % tabs.length;
      if (e.key === 'ArrowUp'   || e.key === 'ArrowLeft')  to = (i - 1 + tabs.length) % tabs.length;
      if (e.key === 'Home') to = 0;
      if (e.key === 'End')  to = tabs.length - 1;
      if (to === null) return;
      e.preventDefault();
      select(tabs[to].dataset.panel, true);
    });

    // the ice-blue strip link jumps straight to a panel
    document.querySelectorAll('[data-goto]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        select(btn.dataset.goto);
        document.querySelector('.tabs').scrollIntoView({ behavior: 'smooth', block: 'center' });
      });
    });
  })();

  /* ---------- keep the active section in view inside the nav strip ---------- */
  var linkStrip = document.querySelector('.nav-links');
  var lastActive = null;
  setInterval(function () {
    var active = document.querySelector('.nav-links a.active');
    if (active && active !== lastActive && linkStrip.scrollWidth > linkStrip.clientWidth) {
      lastActive = active;
      var target = active.offsetLeft - (linkStrip.clientWidth / 2) + (active.offsetWidth / 2);
      linkStrip.scrollTo({ left: target, behavior: 'smooth' });
    }
  }, 400);

  updateProgress();
  updateSpy();
})();
