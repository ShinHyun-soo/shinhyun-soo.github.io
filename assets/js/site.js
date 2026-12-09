(function () {
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* Patch portrait: tokens unmask in random order. A few are decoded wrong (they show
     another patch's content); exactly those are then re-masked and decoded again correctly. */
  var grid = document.getElementById('tokens');
  var portrait = document.querySelector('.portrait');
  if (grid) {
    var N = 10;
    var cells = Array.prototype.slice.call(grid.children);
    var timers = [];
    var shuffle = function (a) {
      for (var i = a.length - 1; i > 0; i--) {
        var j = Math.floor(Math.random() * (i + 1));
        var t = a[i]; a[i] = a[j]; a[j] = t;
      }
      return a;
    };
    var later = function (fn, ms) { timers.push(setTimeout(fn, ms)); };
    var at = function (c) { var i = cells.indexOf(c); return { x: i % N, y: Math.floor(i / N) }; };
    // where the face is, so a wrong patch is visibly wrong
    var isFace = function (p) { return p.x >= 2 && p.x <= 7 && p.y >= 1 && p.y <= 8; };
    var hasContent = function (p) { return (p.x >= 2 && p.x <= 7) || p.y >= 7; };
    var wrongSource = function (p) {
      for (var tries = 0; tries < 60; tries++) {
        var q = at(cells[Math.floor(Math.random() * cells.length)]);
        if (hasContent(q) && Math.abs(q.x - p.x) + Math.abs(q.y - p.y) >= 4) return q;
      }
      return { x: p.x, y: (p.y + 5) % N };
    };
    var decode = function () {
      timers.forEach(clearTimeout);
      timers = [];
      cells.forEach(function (c) { c.className = 'm'; c.style.backgroundPosition = ''; });
      grid.classList.add('ready');
      var order = shuffle(cells.slice());

      // wrong guesses come from the first part of the pass, so they stay on screen a moment
      var wrong = order.slice(0, Math.round(order.length * 0.55))
        .filter(function (c) { return isFace(at(c)); })
        .slice(0, 6);
      wrong.forEach(function (c) {
        var q = wrongSource(at(c));
        c.style.backgroundPosition = 'calc(' + q.x + ' * 100% / 9) calc(' + q.y + ' * 100% / 9)';
      });

      var span = 1150;
      order.forEach(function (c, i) {
        later(function () { c.classList.remove('m'); }, 160 + Math.round(span * Math.pow(i / order.length, 1.35)));
      });
      // remask exactly the wrong patches, then decode them again with the right content
      later(function () { wrong.forEach(function (c) { c.className = 'r'; }); }, 1650);
      wrong.forEach(function (c, i) {
        later(function () { c.style.backgroundPosition = ''; c.className = ''; }, 2050 + i * 110);
      });
    };
    if (reduce) {
      grid.classList.add('ready');
    } else {
      decode();
      if (portrait) portrait.addEventListener('click', decode);
    }
  }

  /* Copy buttons: email address and BibTeX. */
  var flash = function (btn, text) {
    var old = btn.getAttribute('data-label') || btn.textContent;
    btn.setAttribute('data-label', old);
    btn.textContent = text;
    setTimeout(function () { btn.textContent = old; }, 1600);
  };
  var copyText = function (btn, text) {
    if (!navigator.clipboard) { flash(btn, 'Select and copy'); return; }
    navigator.clipboard.writeText(text).then(
      function () { flash(btn, 'Copied'); },
      function () { flash(btn, 'Select and copy'); }
    );
  };
  document.querySelectorAll('.mail .copy').forEach(function (btn) {
    btn.addEventListener('click', function () {
      copyText(btn, btn.getAttribute('data-u') + '@' + btn.getAttribute('data-d'));
    });
  });
  document.querySelectorAll('.bib .copy').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var code = btn.parentNode.querySelector('code');
      copyText(btn, code ? code.textContent : '');
    });
  });

  /* BibTeX panels. */
  document.querySelectorAll('[data-bib]').forEach(function (btn) {
    var panel = document.getElementById(btn.getAttribute('data-bib'));
    if (!panel) return;
    btn.addEventListener('click', function () {
      var open = btn.getAttribute('aria-expanded') === 'true';
      btn.setAttribute('aria-expanded', open ? 'false' : 'true');
      panel.hidden = open;
    });
  });

  /* Figure viewer. */
  var viewer = document.getElementById('viewer');
  var vImg = document.getElementById('viewer-img');
  var vCap = document.getElementById('viewer-cap');
  var vClose = document.getElementById('viewer-close');
  if (viewer && typeof viewer.showModal === 'function') {
    document.querySelectorAll('.thumb[data-full]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        vImg.src = btn.getAttribute('data-full');
        vImg.alt = 'Figure: ' + btn.getAttribute('data-caption');
        vCap.textContent = btn.getAttribute('data-caption');
        viewer.showModal();
      });
    });
    vClose.addEventListener('click', function () { viewer.close(); });
    viewer.addEventListener('click', function (e) { if (e.target === viewer) viewer.close(); });
  } else {
    document.querySelectorAll('.thumb[data-full]').forEach(function (btn) {
      btn.addEventListener('click', function () { window.location.href = btn.getAttribute('data-full'); });
    });
  }

  /* Top bar border and current section in the nav. */
  var top = document.getElementById('top');
  var onScroll = function () { if (top) top.classList.toggle('is-scrolled', window.scrollY > 8); };
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  var links = {};
  document.querySelectorAll('.nav a[href^="#"]').forEach(function (a) { links[a.getAttribute('href').slice(1)] = a; });
  if ('IntersectionObserver' in window) {
    var spy = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        var a = links[en.target.id];
        if (!a) return;
        if (en.isIntersecting) {
          Object.keys(links).forEach(function (k) { links[k].classList.remove('is-current'); });
          a.classList.add('is-current');
        }
      });
    }, { rootMargin: '-35% 0px -60% 0px' });
    document.querySelectorAll('main .sec').forEach(function (s) { spy.observe(s); });
  }
})();
