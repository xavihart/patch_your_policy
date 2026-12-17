(function () {
  'use strict';
  const D = window.PYP;
  const $ = s => document.querySelector(s);
  const $$ = s => [...document.querySelectorAll(s)];

  function srcOf(name) {
    return (window.PYP_INLINE && window.PYP_INLINE(name)) || ('videos/' + name + '.mp4');
  }
  function posterOf(name) {
    return (window.PYP_POSTER && window.PYP_POSTER[name]) || ('assets/' + name + '.jpg');
  }

  function seg(container, items, onPick, initial) {
    if (!container) return () => {};
    container.innerHTML = '';
    items.forEach(([k, label]) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.k = k;
      b.textContent = label;
      container.appendChild(b);
    });
    const pick = k => {
      [...container.children].forEach(b => b.classList.toggle('on', b.dataset.k === k));
      onPick(k);
    };
    container.onclick = e => {
      const btn = e.target.closest('button[data-k]');
      if (btn) pick(btn.dataset.k);
    };
    pick(initial || items[0][0]);
    return pick;
  }

  /* ---------- Top Reading Progress Bar & Scroll Spy ---------- */
  (function () {
    const prog = $('#readProg');
    window.addEventListener('scroll', () => {
      const h = document.documentElement.scrollHeight - window.innerHeight;
      if (h > 0) prog.style.width = Math.min(100, Math.max(0, (window.scrollY / h) * 100)) + '%';
    }, { passive: true });

    const links = $$('#toc a');
    const secs = links.map(a => document.querySelector(a.getAttribute('href')));
    const tio = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) {
        const i = secs.indexOf(e.target);
        if (i >= 0) links.forEach((a, j) => a.classList.toggle('on', j === i));
      }
    }), { rootMargin: '-20% 0px -65% 0px' });
    secs.forEach(x => x && tio.observe(x));
  })();

  /* ---------- 1. Full-HD Overview Video + Interactive Chapters ---------- */
  (function () {
    const v = $('#overviewFilm');
    const chapWrap = $('#filmChapters');
    const watchBtn = $('#watchFilmBtn');
    if (!v || !chapWrap) return;

    const btns = $$('#filmChapters .chap-btn');
    const times = btns.map(b => parseFloat(b.dataset.t) || 0);

    let chunkPromise = null;
    function ensureSrc() {
      if (v.dataset.inl && !v.dataset.hydrated) {
        const u = srcOf(v.dataset.inl);
        if (u) { v.src = u; v.dataset.hydrated = '1'; }
      } else if (v.dataset.chunks && !v.dataset.hydrated) {
        if (!chunkPromise) {
          const n = parseInt(v.dataset.chunks, 10);
          const pfx = v.dataset.chunkPrefix;
          chunkPromise = Promise.all(
            Array.from({ length: n }, (_, i) =>
              fetch(pfx + String(i).padStart(2, '0')).then(r => {
                if (!r.ok) throw new Error('HTTP ' + r.status);
                return r.arrayBuffer();
              })
            )
          ).then(bufs => {
            v.src = URL.createObjectURL(new Blob(bufs, { type: 'video/mp4' }));
            v.dataset.hydrated = '1';
          });
        }
        return chunkPromise;
      }
      return Promise.resolve();
    }
    if (v.dataset.chunks) ensureSrc();

    function seekAndPlay(ts) {
      Promise.resolve(ensureSrc()).then(() => {
      if (v.readyState >= 1) {
        v.currentTime = ts;
        v.play().catch(() => {});
      } else {
        v.addEventListener('loadedmetadata', function onMeta() {
          v.currentTime = ts;
          v.play().catch(() => {});
        }, { once: true });
        v.load();
      }
      });
    }

    btns.forEach((b, idx) => {
      b.onclick = () => {
        seekAndPlay(times[idx]);
        btns.forEach((x, j) => x.classList.toggle('on', j === idx));
      };
    });

    if (watchBtn) {
      watchBtn.addEventListener('click', () => {
        ensureSrc();
        setTimeout(() => { v.play().catch(() => {}); }, 200);
      });
    }

    let lastUpd = 0;
    v.addEventListener('timeupdate', () => {
      const now = performance.now();
      if (now - lastUpd < 200) return;
      lastUpd = now;
      const t = v.currentTime || 0;
      let curIdx = 0;
      times.forEach((ts, i) => { if (t >= ts - 0.15) curIdx = i; });
      btns.forEach((x, i) => x.classList.toggle('on', i === curIdx));
    });
  })();

  /* ---------- 2. Multi-Card Cherry-Picked Pairwise Comparison Gallery ---------- */
  (function () {
    const grid = $('#pairGrid'), tabs = $('#pairTabs'), countNote = $('#pairCountNote');
    if (!grid || !tabs || !D || !D.PAIRS) return;

    const vio = new IntersectionObserver(es => es.forEach(e => {
      const v = e.target;
      if (e.isIntersecting) {
        if (!v.getAttribute('src') && v.dataset.name) v.src = srcOf(v.dataset.name);
        if (v.dataset.userPaused !== '1') v.play().catch(() => {});
      } else {
        v.pause();
      }
    }), { threshold: 0.25, rootMargin: '120px 0px' });

    const TASK_LABELS = D.TASKN || {
      storage: 'Storage',
      stack: 'Stack blocks',
      screws: 'Fasten screws',
      insert: 'Insert tubes',
      mug: 'Hang mug',
    };
    const ORDER = ['storage', 'stack', 'screws', 'insert', 'mug'].filter(k => D.PAIRS[k] && D.PAIRS[k].length);
    const allItems = [];
    ORDER.forEach(t => {
      D.PAIRS[t].forEach(it => allItems.push(Object.assign({ task: t }, it)));
    });

    // Curated 12 diverse cherry-picked highlights across all 5 tasks for the default view!
    const featuredPicks = [
      ['storage', 19], ['stack', 19],
      ['screws', 22],  ['insert', 42],
      ['mug', 16],     ['storage', 2],
      ['stack', 1],    ['screws', 18],
      ['insert', 17],  ['mug', 11],
      ['storage', 25], ['stack', 24],
    ];
    const featuredItems = [];
    featuredPicks.forEach(([tk, lay]) => {
      const found = (D.PAIRS[tk] || []).find(x => x.layout === lay);
      if (found) featuredItems.push(Object.assign({ task: tk }, found));
    });

    function renderGrid(list, labelSummary) {
      vio.disconnect();
      grid.innerHTML = '';
      list.forEach(it => {
        const card = document.createElement('div');
        card.className = 'pair-card';

        const wrap = document.createElement('div');
        wrap.className = 'pair-vid-wrap';
        const v = document.createElement('video');
        v.muted = true;
        v.loop = true;
        v.playsInline = true;
        v.setAttribute('playsinline', '');
        v.preload = 'none';
        v.poster = posterOf(it.v);
        v.dataset.name = it.v;

        const hint = document.createElement('span');
        hint.className = 'play-hint';
        hint.textContent = '❚❚ Pause';

        wrap.onclick = () => {
          if (!v.getAttribute('src')) v.src = srcOf(it.v);
          if (v.paused) {
            v.dataset.userPaused = '0';
            v.play().catch(() => {});
            wrap.classList.remove('is-paused');
            hint.textContent = '❚❚ Pause';
          } else {
            v.dataset.userPaused = '1';
            v.pause();
            wrap.classList.add('is-paused');
            hint.textContent = '▶ Play';
          }
        };

        wrap.appendChild(v);
        wrap.appendChild(hint);

        const meta = document.createElement('div');
        meta.className = 'pair-meta';
        const modeTag = it.patch
          ? '<span class="pair-mode-pill">Patch Triggered</span>'
          : '<span class="pair-mode-pill prec">Precision FT Base</span>';
        meta.innerHTML =
          '<div class="pair-title">' + (TASK_LABELS[it.task] || it.task) + '<span>&middot; Unseen Layout ' + it.layout + '</span></div>' +
          '<div class="pair-badges"><span class="pair-win-pill">Base &#10007; &rarr; Ours &#10003;</span>' + modeTag + '</div>';

        card.appendChild(wrap);
        card.appendChild(meta);
        grid.appendChild(card);
        vio.observe(v);
      });
      if (countNote) countNote.textContent = labelSummary;
    }

    const tabItems = [
      ['featured', 'Featured (' + featuredItems.length + ')'],
      ...ORDER.map(k => [k, (TASK_LABELS[k] || k) + ' (' + D.PAIRS[k].length + ')']),
      ['all', 'All Pairs (' + allItems.length + ')'],
    ];

    seg(tabs, tabItems, k => {
      if (k === 'featured') {
        renderGrid(featuredItems, 'Showing ' + featuredItems.length + ' featured pairs across all 5 tasks (' + allItems.length + ' total)');
      } else if (k === 'all') {
        renderGrid(allItems, 'Showing all ' + allItems.length + ' paired held-out evaluations');
      } else {
        const sub = (D.PAIRS[k] || []).map(it => Object.assign({ task: k }, it));
        renderGrid(sub, 'Showing ' + sub.length + ' paired held-out layouts on ' + (TASK_LABELS[k] || k));
      }
    }, 'featured');
  })();

  /* ---------- 3. Method Pipeline (Interactive Figure 2) & Table 1 ---------- */
  (function () {
    if (D && D.T1) {
      const T1 = D.T1;
      const sims = Object.keys(T1).filter(k => T1[k].sim);
      const MEAN = {
        'OpenWAM-α': [0, 1, 2, 3].map(i => Math.round(sims.reduce((s, k) => s + T1[k]['OpenWAM-α'][i], 0) / sims.length)),
        'π0.5': [0, 1, 2, 3].map(i => Math.round(sims.reduce((s, k) => s + T1[k]['π0.5'][i], 0) / sims.length)),
      };

      const t1 = $('#t1');
      if (t1) {
        const rows = [];
        Object.keys(T1).forEach((task, ti) => {
          const ms = Object.keys(T1[task]).filter(k => k !== 'sim');
          ms.forEach((m, mi) => {
            const vs = T1[task][m];
            const mx = Math.max(...vs);
            const cells = vs.map((v, vi) => {
              const diff = v - vs[0];
              const chip = vi > 0 && diff > 0 ? '<span class="up-chip">+' + diff + '</span>' : '';
              const cls = v === mx && v > vs[0] ? 'best-val' : '';
              return '<td class="num"><span class="' + cls + '">' + v + '%</span>' + chip + '</td>';
            }).join('');
            const sep = ti === 5 && mi === 0 ? ' class="group-sep"' : '';
            rows.push('<tr' + sep + '><td>' + (mi === 0 ? '<b>' + task + '</b>' : '') + '</td><td>' + m + '</td>' + cells + '</tr>');
          });
        });
        ['OpenWAM-α', 'π0.5'].forEach((m, mi) => {
          const vs = MEAN[m];
          const mx = Math.max(...vs);
          const cells = vs.map((v, vi) => {
            const diff = v - vs[0];
            const chip = vi > 0 && diff > 0 ? '<span class="up-chip">+' + diff + '</span>' : '';
            const cls = v === mx && v > vs[0] ? 'best-val' : '';
            return '<td class="num"><span class="' + cls + '">' + v + '%</span>' + chip + '</td>';
          }).join('');
          rows.push('<tr' + (mi === 0 ? ' class="group-sep"' : '') + '><td>' + (mi === 0 ? '<b>Mean (5 sim)</b>' : '') + '</td><td>' + m + '</td>' + cells + '</tr>');
        });
        t1.innerHTML = '<thead><tr><th>Task</th><th>Model</th><th class="num">Base</th><th class="num">+ Precision FT</th><th class="num">+ Patch</th><th class="num">+ Both</th></tr></thead><tbody>' + rows.join('') + '</tbody>';
      }
    }

    const svg = $('#pipelineSvg');
    const pillsHost = $('#animPills');
    const capEl = $('#animCaption');
    const btnPlay = $('#animPlay'), btnPrev = $('#animPrev'), btnNext = $('#animNext'), btnAll = $('#animAll');

    const STEPS = [
      { n: 1, short: '1 · Rollouts', text: 'Run the base policy on training layouts (49% on Storage) and collect failed rollouts.' },
      { n: 2, short: '2 · Diagnose', text: 'Offline coding agent clusters failures into in-hand precision errors (green) vs. post-release recoveries (blue).' },
      { n: 3, short: '3 · Program', text: 'Agent synthesizes and verifies an executable trigger / repair / done program per mode.' },
      { n: 4, short: '4 · Two Branches', text: 'Retimed clips split cleanly: Type 1 fine-tunes base π; Type 2 trains patch policy P_k.' },
      { n: 5, short: '5 · Triggers', text: 'At test time, lightweight triggers g_k(s_t) monitor every step.' },
      { n: 6, short: '6 · Policy Switch', text: 'Base π runs when triggers are 0; trained patch P_k takes over when g_k = 1.' },
      { n: 7, short: '7 · Closed Loop', text: 'Closed-loop control raises Storage from 49% to 73% with zero test-time LLM calls.' },
    ];

    let cur = 7, playing = false, showAll = true, timer = null;
    const stepNodes = svg ? STEPS.map(s => svg.querySelector('.p-step[data-step="' + s.n + '"]')) : [];
    const pillBtns = pillsHost ? STEPS.map(s => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'anim-pill';
      b.textContent = s.short;
      b.onclick = () => { stop(); showAll = false; cur = s.n; render(); };
      pillsHost.appendChild(b);
      return b;
    }) : [];

    function render() {
      if (!svg) return;
      svg.classList.toggle('is-stepping', !showAll && cur > 0 && cur < STEPS.length);
      stepNodes.forEach((node, idx) => {
        if (!node) return;
        const k = idx + 1;
        node.classList.toggle('is-shown', showAll || k <= cur);
        node.classList.toggle('is-current', !showAll && k === cur);
      });
      pillBtns.forEach((b, idx) => {
        const k = idx + 1;
        b.classList.toggle('now', !showAll && k === cur);
        b.classList.toggle('done', showAll || k < cur);
      });
      if (btnPlay) btnPlay.textContent = playing ? '❚❚ Pause' : '▶ Play Step-by-Step';
      if (capEl) {
        if (showAll) {
          capEl.innerHTML = '<span class="badge">FULL PIPELINE</span><span>Click Play Step-by-Step or any stage pill above to walk through Paper Figure 2.</span>';
        } else {
          const st = STEPS[cur - 1];
          capEl.innerHTML = '<span class="badge">STEP ' + st.n + ' / 7</span><span>' + st.text + '</span>';
        }
      }
    }

    function stop() { playing = false; if (timer) { clearTimeout(timer); timer = null; } render(); }
    function tick() {
      if (!playing) return;
      if (cur < STEPS.length) { cur += 1; render(); timer = setTimeout(tick, 1800); }
      else { playing = false; render(); }
    }
    function play() {
      showAll = false;
      if (timer) clearTimeout(timer);
      cur = 1;
      playing = true;
      render();
      timer = setTimeout(tick, 1700);
    }

    if (btnPlay) {
      btnPlay.onclick = () => { if (playing) stop(); else play(); };
      btnPrev.onclick = () => { stop(); showAll = false; cur = Math.max(1, cur - 1); render(); };
      btnNext.onclick = () => { stop(); showAll = false; cur = Math.min(7, cur + 1); render(); };
      btnAll.onclick = () => { stop(); showAll = true; render(); };
      render();
    }
  })();

  /* ---------- 4. Copy BibTeX ---------- */
  $$('.copy[data-copy]').forEach(b => {
    b.onclick = () => {
      const t = document.getElementById(b.dataset.copy).textContent;
      if (navigator.clipboard) navigator.clipboard.writeText(t);
      b.textContent = 'Copied';
      setTimeout(() => { b.textContent = 'Copy'; }, 1200);
    };
  });
})();
