(() => {
  'use strict';
  const $ = selector => document.querySelector(selector);
  const all = selector => Array.from(document.querySelectorAll(selector));
  const root = document.body.dataset.root;
  const save = (name, value) => { try { localStorage.setItem('pt-' + name, value); } catch {} };
  const mode = $('#mode');
  function setMode(dark) {
    document.documentElement.dataset.mode = dark ? 'dark' : 'light';
    mode.setAttribute('aria-pressed', String(dark));
  }
  setMode(document.documentElement.dataset.mode === 'dark');
  mode.onclick = () => {
    setMode(mode.getAttribute('aria-pressed') !== 'true');
    save('mode', document.documentElement.dataset.mode);
  };
  function menu(open) {
    $('#nav').classList.toggle('open', open);
    $('#menu').setAttribute('aria-expanded', String(open));
    if (open) $('#nav a').focus();
  }
  $('#menu').onclick = () => menu(!$('#nav').classList.contains('open'));
  document.addEventListener('click', e => {
    if (!e.target.closest('#menu')) menu(false);
  });
  const chart = $('.chart');
  if (chart) {
    const values = JSON.parse(chart.dataset.values);
    const notes = [
      'Before training, the two answers are equally likely for either reader.',
      'Training on the child alone makes the plain answer more likely for both readers.',
      'With both examples, each reader gets higher odds for the intended answer.'
    ];
    all('[data-state]').forEach(btn => btn.onclick = () => {
      const i = Number(btn.dataset.state);
      all('[data-state]').forEach(el => el.setAttribute('aria-pressed', String(el === btn)));
      all('.datum').forEach((row, k) => {
        const v = values[i][Math.floor(k/2)][k%2];
        row.querySelector('i').style.width = (Number(v)*100/15) + '%';
        row.querySelector('b').textContent = v + '%';
      });
      $('.experiment p').textContent = 'Chance of each complete reply ' + (i ? 'after one step' : 'before training');
      $('.insight').textContent = notes[i];
    });
    function updateResume() {
      const a = $('#resume');
      a.hidden = true;
      try {
        const [url, title] = JSON.parse(localStorage.getItem('pt-last') || '[]');
        if (!/^(?:[a-z0-9]+\/)+index\.html#p\d+$/.test(url)) return;
        a.href = url;
        a.textContent = 'Continue reading · ' + title + ' →';
        a.hidden = false;
      } catch {}
    }
    // A cached homepage can be restored after visiting a later chapter.
    updateResume();
    addEventListener('pageshow', updateResume);
    addEventListener('storage', updateResume);
  }
  if ($('article') && window.IntersectionObserver) {
    const observer = new IntersectionObserver(entries => {
      entries.forEach(e => {
        if (!e.isIntersecting) return;
        const folio = e.target.querySelector('.toolbar a').textContent;
        save('last', JSON.stringify([$('article').dataset.reading + '#' + e.target.id,
          $('article .eyebrow').textContent + ' · ' + folio]));
      });
    }, {rootMargin: '-20% 0px -30%'});
    all('.sheet').forEach(p => observer.observe(p));
  }
  const zoom = $('#zoom'), full = $('#full'), viewer = $('.viewer'), search = $('#search');
  let scale = 1;
  function resize(amount) {
    scale = !amount ? 1 : Math.max(1, Math.min(6, scale * amount));
    const w = viewer.clientWidth, h = viewer.clientHeight;
    const image = full.getBoundingClientRect();
    const x = image.width > w ? (viewer.scrollLeft + w/2) / image.width : 0.5;
    const y = image.height > h ? (viewer.scrollTop + h/2) / image.height : 0.5;
    if (!full.naturalWidth || !w || !h) return;
    // Scrollbars can shrink the visible area after the first zoom. Keep the
    // original fit independent of them and use the visible area for centring.
    const frame = viewer.getBoundingClientRect();
    const fit = Math.min(full.naturalWidth, frame.width,
                         frame.height * full.naturalWidth / full.naturalHeight);
    full.style.maxHeight = full.style.maxWidth = scale > 1 ? 'none' : '100%';
    full.style.width = scale === 1 ? 'auto' : (scale * fit) + 'px';
    const next = full.getBoundingClientRect();
    viewer.scrollTo(next.width * x - viewer.clientWidth/2, next.height * y - viewer.clientHeight/2);
  }
  full.onload = () => resize(1);
  addEventListener('resize', () => { if (zoom.open) resize(1); });
  all('[data-zoom]').forEach(btn => btn.onclick = () => {
    full.src = btn.dataset.zoom;
    full.alt = $('#image-title').textContent = btn.dataset.title;
    zoom.showModal();
    resize(0);
  });
  const adjust = key => resize(key === '-' ? 0.8 : key === '0' ? 0 : 1.25);
  all('[data-scale]').forEach(btn => btn.onclick = () => adjust(btn.dataset.scale));
  all('[data-close]').forEach(btn => btn.onclick = () => btn.closest('dialog').close());
  all('dialog').forEach(d => d.addEventListener('click', e => {
    if (e.target !== d) return;
    const rect = d.getBoundingClientRect();
    if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) d.close();
  }));
  all('[data-copy]').forEach(btn => btn.onclick = async () => {
    const node = document.getElementById(btn.dataset.copy);
    try {
      await navigator.clipboard.writeText(node.textContent);
      btn.textContent = 'Copied';
    } catch {
      window.getSelection().selectAllChildren(node);
      btn.textContent = 'Selected';
    }
    setTimeout(() => btn.textContent = 'Copy', 1800);
  });
  const norm = t => t.normalize('NFKC').toLowerCase().trim().replace(/[-‐‑–\s]+/g,' ');
  if ($('#plate-query')) {
    const controls = [$('#plate-query'), $('#kind-filter'), $('#chapter-filter')];
    const plates = all('.plate').map(node =>
      [node, norm(node.querySelector('button').dataset.title + ' ' + node.querySelector('a').textContent)]);
    function filter() {
      const [q, kind, chapter] = controls.map(c => norm(c.value));
      const terms = q.split(' ');
      let n = 0;
      for (const [plate, text] of plates) {
        plate.hidden = !terms.every(term => text.includes(term)) || !!(kind && !plate.id.startsWith(kind)) ||
          !!(chapter && plate.dataset.ch !== chapter);
        if (!plate.hidden) n++;
      }
      $('#plate-count').textContent = n + (n === 1 ? ' result' : ' results');
    }
    function reset() { controls.forEach(c => c.value = ''); filter(); }
    function followHash() {
      const id = location.hash.slice(1);
      if (!/^(figure|table)-[0-9I]+\.\d+$/.test(id)) return;
      reset();
      document.getElementById(id)?.scrollIntoView();
    }
    controls.forEach(c => c.oninput = filter);
    $('#reset').onclick = reset;
    addEventListener('hashchange', followHash);
    // Re-selecting the current deep link will not trigger a hashchange.
    $('#matches').addEventListener('click', e => {
      if (location.hash && e.target.closest('a')?.hash === location.hash) followHash();
    });
    followHash();
  }
  const query = $('#query'), matches = $('#matches'), count = $('#count');
  const el = (tag, text) => {
    const e = document.createElement(tag);
    e.textContent = text;
    return e;
  };
  let index;
  function results() {
    if (!index) return;
    matches.replaceChildren();
    matches.scrollTop = 0;
    const key = norm(query.value);
    if (!key) { count.textContent = 'Search sections, figures, code, exercises and page text.'; return; }
    const tokens = key.split(' ');
    const hits = index.filter(row => tokens.every(word => row.search.includes(word)))
      .sort((x, y) => rank(x) - rank(y));
    function rank({name, label, heading, url, words}) {
      if (label === 'Library' && (norm(name) === key || norm(name).split(' and ').includes(key))) return -1;
      if (/^ch\d+\/index\.html$/.test(url) && norm(words).split(' ').includes(key)) return -1;
      if (norm(label) === key || norm(name) === key) return 0;
      if (heading.includes(key)) return 1;
      return tokens.every(t => heading.includes(t)) ? 2 : 3;
    }
    count.textContent = hits.length ? (hits.length > 60 ? 'First 60 of ' : '') +
      hits.length + (hits.length === 1 ? ' result' : ' results') : 'No results. Try a shorter term.';
    hits.slice(0, 60).forEach(({label, name, url, words}) => {
      const a = document.createElement('a');
      a.href = root + url;
      a.append(el('b', label), document.createTextNode(name));
      if (words) {
        const start = Math.max(0, norm(words).indexOf(tokens[0])-40);
        a.append(el('small', (start ? '…' : '') + words.slice(start, start + 132) +
          (words.length > start + 132 ? '…' : '')));
      }
      a.onclick = () => search.close();
      matches.append(a);
    });
  }
  function openSearch() {
    menu(false);
    search.showModal();
    query.focus();
    query.select();
    if (index) { results(); return; }
    count.textContent = 'Loading the index…';
    const script = document.createElement('script');
    script.src = root + 'assets/index.js';
    script.onload = () => {
      index = window.bookIndex.map(([label,name,url,words]) => {
        const heading = norm(label + ' ' + name);
        return {label,name,url,words,heading,search:heading + ' ' + norm(words)};
      });
      results();
    };
    script.onerror = () => count.textContent = 'Could not load the local index. Reopen search to try again.';
    document.head.append(script);
  }
  $('#find').onclick = openSearch;
  query.oninput = results;
  document.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (zoom.open && ['+','=','-','0'].includes(e.key)) {
      e.preventDefault();
      adjust(e.key);
    } else if (search.open) {
      const items = all('#matches a');
      const i = items.indexOf(document.activeElement);
      if (['ArrowDown','ArrowUp'].includes(e.key) && items.length) {
        e.preventDefault();
        const next = e.key === 'ArrowDown' ? i+1 : i-1;
        (next < 0 || next >= items.length ? query : items[next]).focus();
      } else if (e.key === 'Enter' && e.target === query && items[0]) items[0].click();
    } else if (e.key === '/' && !zoom.open && !e.target.matches('input,select,textarea')) {
      e.preventDefault();
      openSearch();
    } else if (e.key === 'Escape' && $('#nav').classList.contains('open')) {
      menu(false);
      $('#menu').focus();
    }
  });
})();

// Both views use ordered records embedded in the page for offline use.
(() => {
  'use strict';
  const panel = document.querySelector('[data-walk]');
  if (!panel) return;
  const {lists, traces} = JSON.parse(panel.dataset.walk);
  const by = name => panel.querySelector('#walk-' + name);
  const rows = [...panel.querySelectorAll('tbody tr')];
  const filter = by('filter');
  const rule = by('rule');
  let visible = lists, pos = 0;

  const decimal = x => Number(x.toFixed(3)).toString().replace('-', '−');
  const thirds = n => n % 3 ? decimal(n) + '/3' : decimal(n / 3);
  const rewards = row => row.draws.map(code => traces[code].V);
  const sum = values => values.reduce((a, b) => a + b, 0);

  function pair() {
    const {draws} = visible[pos];
    const a = Number(by('a').value), b = Number(by('b').value);
    const left = traces[draws[a - 1]], right = traces[draws[b - 1]];
    let answer;
    if (left.words === right.words) answer = 'Abstain · identical text';
    else if (left.V === right.V) answer = 'Abstain · equal rewards';
    else answer = left.V ? 'Prefer ' + a + ' over ' + b : 'Prefer ' + b + ' over ' + a;
    by('pair').textContent = answer;
  }

  function training(row) {
    const r = rewards(row), total = sum(r);
    const mu = total / 4, sd = Math.sqrt(mu * (1 - mu));
    const pick = r.indexOf(Math.max(...r));
    const target = traces[row.draws[pick]].words;
    by('choice').textContent = 'First maximum · draw ' + (pick + 1) + '. ' + (total
      ? 'Imitate “' + target + '” and stop.'
      : 'Every draw fails. Withhold the imitation target.');
    by('moments').textContent = 'This group has R̄ = ' + decimal(mu) + ' and S ' +
      (sd === 0 || sd === 0.5 ? '= ' : '≈ ') + decimal(sd) + '.';
    rows.forEach((tr, i) => {
      tr.classList.toggle('chosen', i === pick);
      tr.querySelector('.walk-loo').textContent = thirds(4 * r[i] - total);
      tr.querySelector('.walk-std').textContent = decimal(sd ? (r[i] - mu) / sd : 0);
    });
    pair();
  }

  function audit(row) {
    const key = rule.value, pick = row[key];
    const name = key === 'fit' ? 'Fitted BT' : 'Count';
    by('score').textContent = key === 'fit' ? 'BT' : name;
    rows.forEach((tr, i) => {
      const trace = traces[row.draws[i]];
      tr.classList.toggle('chosen', i + 1 === pick);
      tr.querySelector('.walk-steps').textContent = trace.steps;
      tr.querySelector('.walk-all').textContent = trace.all;
      tr.querySelector('.walk-value').textContent = decimal(trace[key]);
    });
    const code = row.draws[pick - 1], chosen = traces[code];
    by('choice').textContent = name + ' picks draw ' + pick + ' (' + code + '). Final answer ' +
      (chosen.V ? 'passes' : 'fails') + '. Process ' + (chosen.all ? 'passes.' : 'fails.');
    by('why').textContent = key === 'count'
      ? 'Repeating “Air” doubles the count score but breaks the word inventory. The fitted scorer takes draw ' + row.fit + '.'
      : 'The fitted scorer ranks the plain reply above the echo on draw ' + row.count + '. ' +
        (chosen.all ? 'Its inventory note correctly says four words remain.' :
          'Its note says three words remain. Four do.');
  }

  function show() {
    const row = visible[pos];
    by('prev').disabled = pos === 0;
    by('next').disabled = pos === visible.length - 1;
    by('index').value = pos + 1;
    by('index').max = visible.length;
    by('size').textContent = visible.length;
    by('source').textContent = 'SFT · child · seed ' + row.seed + ' · trial ' + row.trial;
    rows.forEach((tr, i) => {
      const code = row.draws[i];
      tr.querySelector('.walk-code').textContent = code;
      tr.querySelector('.walk-words').textContent = traces[code].words;
      tr.querySelector('.walk-v').textContent = traces[code].V;
    });
    if (rule) audit(row);
    else training(row);
  }
  by('prev').onclick = () => { pos--; show(); };
  by('next').onclick = () => { pos++; show(); };
  by('index').onchange = e => {
    const n = e.target.valueAsNumber;
    if (Number.isInteger(n) && n >= 1 && n <= visible.length) pos = n - 1;
    show();
  };
  by('index').onkeydown = e => { if (e.key === 'Enter') e.target.blur(); };
  if (rule) rule.onchange = show;
  else {
    by('a').onchange = by('b').onchange = pair;
    filter.onchange = () => {
      pos = 0;
      visible = lists.filter(row => !filter.value || sum(rewards(row)) === Number(filter.value));
      show();
    };
  }
  show();
})();
