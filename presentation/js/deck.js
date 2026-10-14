/* ============================================================
   DEEPFAKE DETECTION V2 — deck controller
   Fixed 1280x720 stage, scaled to fit. Keyboard + click nav.
   ============================================================ */
(function () {
  'use strict';

  var STAGE_W = 1280;
  var STAGE_H = 720;

  var stage    = document.getElementById('stage');
  var slides   = Array.prototype.slice.call(document.querySelectorAll('.slide'));
  var counter  = document.getElementById('counter');
  var progress = document.getElementById('progress');
  var overview = document.getElementById('overview');
  var ovGrid   = document.getElementById('ovGrid');
  var hint     = document.getElementById('hint');

  var current = 0;

  /* ---------- scale stage to viewport ---------- */
  function fit() {
    var w = window.innerWidth  || document.documentElement.clientWidth;
    var h = window.innerHeight || document.documentElement.clientHeight;
    // a hidden/zero-sized viewport would otherwise latch the stage at scale 0
    if (!w || !h) return;
    stage.style.transform = 'scale(' + Math.min(w / STAGE_W, h / STAGE_H) + ')';
  }

  /* ---------- navigation ---------- */
  function go(i) {
    if (i < 0) i = 0;
    if (i > slides.length - 1) i = slides.length - 1;

    slides[current].classList.remove('is-active');
    current = i;
    slides[current].classList.add('is-active');

    var n = current + 1;
    counter.innerHTML = '<b>' + pad(n) + '</b> / ' + pad(slides.length);
    progress.style.width = (n / slides.length * 100) + '%';

    // keep the URL hash in sync so a slide is directly linkable / refresh-safe
    if (history.replaceState) history.replaceState(null, '', '#' + n);

    markOverview();
  }

  function next() { go(current + 1); }
  function prev() { go(current - 1); }
  function pad(n) { return (n < 10 ? '0' : '') + n; }

  /* ---------- overview grid ---------- */
  slides.forEach(function (s, i) {
    var item = document.createElement('div');
    item.className = 'ov-item';
    item.innerHTML =
      '<span class="ov-num">' + pad(i + 1) + '</span>' +
      '<div class="ov-title">' + (s.dataset.title || 'Slide ' + (i + 1)) + '</div>';
    item.addEventListener('click', function () {
      go(i);
      toggleOverview(false);
    });
    ovGrid.appendChild(item);
  });

  function markOverview() {
    Array.prototype.forEach.call(ovGrid.children, function (el, i) {
      el.classList.toggle('current', i === current);
    });
  }

  function toggleOverview(force) {
    var open = typeof force === 'boolean' ? force : !overview.classList.contains('is-open');
    overview.classList.toggle('is-open', open);
  }

  /* ---------- keyboard ---------- */
  document.addEventListener('keydown', function (e) {
    switch (e.key) {
      case 'ArrowRight':
      case 'PageDown':
      case ' ':
        e.preventDefault(); next(); break;
      case 'ArrowLeft':
      case 'PageUp':
        e.preventDefault(); prev(); break;
      case 'Home':
        e.preventDefault(); go(0); break;
      case 'End':
        e.preventDefault(); go(slides.length - 1); break;
      case 'o':
      case 'O':
        toggleOverview(); break;
      case 'Escape':
        toggleOverview(false); break;
      case 'f':
      case 'F':
        if (document.fullscreenElement) document.exitFullscreen();
        else document.documentElement.requestFullscreen();
        break;
    }
  });

  /* ---------- click / touch ---------- */
  stage.addEventListener('click', function (e) {
    // don't hijack clicks on real controls
    if (e.target.closest('button, a, input')) return;
    if (e.clientX < window.innerWidth * 0.25) prev();
    else next();
  });

  var touchX = null;
  stage.addEventListener('touchstart', function (e) { touchX = e.changedTouches[0].clientX; }, { passive: true });
  stage.addEventListener('touchend', function (e) {
    if (touchX === null) return;
    var dx = e.changedTouches[0].clientX - touchX;
    if (Math.abs(dx) > 50) { dx < 0 ? next() : prev(); }
    touchX = null;
  }, { passive: true });

  /* ---------- boot ---------- */
  window.addEventListener('resize', fit);
  window.addEventListener('load', fit);
  if (window.ResizeObserver) new ResizeObserver(fit).observe(document.documentElement);
  fit();

  var fromHash = parseInt((location.hash || '').replace('#', ''), 10);
  go(isNaN(fromHash) ? 0 : fromHash - 1);

  setTimeout(function () { hint.classList.add('fade'); }, 4000);

  window.Deck = { go: go, next: next, prev: prev, count: slides.length };
})();
