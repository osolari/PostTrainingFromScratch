(() => {
  const results = {};
  const zoom = {};
  const expect = (label, value) => { results[label] = !!value; };
  const by = id => document.getElementById(id);
  const fits = () => document.documentElement.scrollWidth <= innerWidth + 1;
  const type = (id, value) => {
    by(id).value = value;
    by(id).dispatchEvent(new Event('input'));
  };
  const press = (node, key) => node.dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true}));
  try {
    expect('Navigation', by('nav'));
    expect('Page width', fits());
    expect('Fonts', document.fonts.status === 'loaded');
    expect('Search data', window.bookIndex);
    expect('Dialog', by('search').open);
    for (const [query, target] of [
      ['Exercises', 'practice/index.html'],
      ['Figures and tables', 'figures/index.html'],
      ['DPO', 'ch06/index.html'],
      ['GRPO', 'ch07/index.html'],
      ['RLVR', 'ch08/index.html'],
      ['Candidate replay', 'ch09/6/index.html#candidate-replay'],
      ['Failure explorer', 'ch10/6/index.html#failure-explorer'],
      ['Evaluation audit', 'ch12/2/index.html#evaluation-audit'],
      ['Figure 3.13', 'figures/index.html#figure-3.13'],
      ['Solution 7.2', 'ch07/solutions/index.html#p242'],
      ['Exercise 7.2', 'ch07/exercises/index.html#p239']
    ]) {
      type('query', query);
      expect('Find ' + query, by('matches').firstElementChild?.getAttribute('href').endsWith(target));
    }
    press(by('query'), 'ArrowDown');
    expect('Focus first match', document.activeElement === by('matches').firstElementChild);
    press(document.activeElement, 'ArrowUp');
    expect('Return to search', document.activeElement === by('query'));
    by('search').close();
    press(document.body, '/');
    expect('Search shortcut', by('search').open);
    by('search').close();
    if (document.querySelector('.chart')) {
      document.querySelector('[data-state="2"]').click();
      const labels = [...document.querySelectorAll('.datum b')];
      expect('Both readers', labels.map(x => x.textContent).join(',') === '4.14%,1.64%,1.64%,4.14%');
      expect('Single-line percentages', labels.every(x => x.offsetHeight < 30 && x.getBoundingClientRect().right <= innerWidth));
    }
    if (by('kind-filter')) {
      type('kind-filter', 'table');
      expect('Gallery', document.querySelectorAll('.plate:not([hidden])').length === 22);
      type('plate-query', '3.13 target');
      expect('Combined filters', by('plate-count').textContent === '0 results');
      type('kind-filter', 'figure');
      expect('Number and title', by('plate-count').textContent === '1 result' && !by('figure-3.13').hidden);
      by('reset').click();
      expect('Gallery reset', by('plate-count').textContent === '308 results');
    }
    const route = document.querySelector('[data-reading]')?.dataset.reading;
    if (route === 'ch09/6/index.html' || route === 'ch10/6/index.html') {
      const walk = name => by('walk-' + name);
      const change = (name, value) => {
        walk(name).value = value;
        walk(name).dispatchEvent(new Event('change'));
      };
      const column = name => [...document.querySelectorAll('td.walk-' + name + ',strong.walk-' + name)]
        .map(el => el.textContent).join(',');
      const chosen = () => document.querySelector('.walk tr.chosen').rowIndex;
      const choice = () => walk('choice').textContent;
      const range = () => walk('index').value + '/' + walk('size').textContent;
      const detail = document.querySelector('.walk details');
      detail.open = true;
      expect('Readable explanation', fits() && detail.innerText.length > 200);
      detail.open = false;
      expect('First list', walk('prev').disabled);
      if (route === 'ch09/6/index.html') {
        expect('Duplicate draws', range() === '1/1024' && column('code') === 'M4,M4,I3,O3' &&
               column('v') === '1,1,0,0' && chosen() === 1 && choice().includes('Air spreads blue light around'));
        expect('Exact advantages', column('loo') === '2/3,2/3,−2/3,−2/3' && column('std') === '1,1,−1,−1');
        expect('Decisive pair', walk('pair').textContent === 'Prefer 1 over 3');
        change('b', 2);
        expect('Duplicate replies', walk('pair').textContent.includes('Abstain'));
        change('a', 4);
        expect('Reversed preference', walk('pair').textContent === 'Prefer 2 over 4');
        change('a', 1);
        change('b', 3);
        change('filter', 0);
        expect('Identical invalid replies', column('code') === 'O4,D4,O4,O4' &&
               walk('pair').textContent.includes('identical text'));
        change('b', 2);
        expect('Unequal text, tied rewards', walk('pair').textContent.includes('equal rewards'));
        expect('No positive target', choice().includes('Withhold') && chosen() === 1 &&
               column('loo') === '0,0,0,0' && column('std') === '0,0,0,0');
        change('filter', 4);
        expect('All pass', choice().includes('Imitate') && chosen() === 1 &&
               column('loo') === '0,0,0,0' && column('std') === '0,0,0,0');
        change('filter', 1);
        expect('One success', chosen() === 2 && column('loo') === '−1/3,1,−1/3,−1/3' &&
               column('std') === '−0.577,1.732,−0.577,−0.577' && fits());
        change('filter', '');
        change('index', 1024);
        expect('End of training split', walk('next').disabled && walk('source').textContent.endsWith('seed 15 · trial 63'));
        change('index', 0);
        expect('Reject invalid index', range() === '1024/1024');
        change('index', 1);
        change('b', 3);
      } else {
        expect('First miss', range() === '1/64' && walk('source').textContent.endsWith('seed 0 · trial 112') &&
               column('code') === 'M3,O4,D3,M3' && chosen() === 3 && column('v') === '1,0,0,1');
        expect('Separate checks', column('steps') === '011,000,001,011' && column('all') === '0,0,0,0');
        expect('Count scores', column('value') === '1.792,0.693,3.584,1.792' && choice().includes('Final answer fails'));
        change('rule', 'fit');
        expect('BT picks first maximum', chosen() === 1 && column('value') === '1.103,−0.257,0.282,1.103' &&
               choice().includes('Final answer passes. Process fails.') && fits());
        walk('next').click();
        expect('Next miss', range() === '2/64');
        walk('prev').click();
        expect('Return to first', range() === '1/64' && chosen() === 1);
        change('index', 64);
        expect('Last miss', walk('next').disabled && walk('source').textContent.endsWith('seed 15 · trial 110') && chosen() === 2);
        change('rule', 'count');
        expect('Restore count', chosen() === 4);
        change('index', 1);
      }
    }
    const first = document.querySelector('[data-zoom]');
    if (first) {
      first.click();
      expect('Zoom', by('zoom').open);
      const imageWidth = () => by('full').getBoundingClientRect().width;
      const fit = zoom.fit = imageWidth();
      document.querySelector('[data-scale="+"]').click();
      zoom.button = imageWidth();
      expect('Magnification', fit > 0 && Math.abs(zoom.button - 1.25 * fit) < 2);
      press(by('zoom'), '+');
      zoom.keyboard = imageWidth();
      expect('Keyboard zoom', Math.abs(zoom.keyboard - 1.25 ** 2 * fit) < 2);
      press(by('zoom'), '0');
      expect('Fit', imageWidth() === fit);
      by('zoom').close();
    }
    const oldMode = document.documentElement.dataset.mode;
    by('mode').click();
    expect('Theme switch', document.documentElement.dataset.mode !== oldMode);
    if (innerWidth <= 830) {
      const chapter = document.querySelector('.compact details');
      if (chapter) {
        chapter.querySelector('summary').click();
        expect('Chapter menu', chapter.open && chapter.querySelectorAll('a').length === 9 && fits());
        chapter.open = false;
      }
      by('menu').click();
      expect('Menu', by('nav').classList.contains('open') && fits());
      press(document.activeElement, 'Escape');
      expect('Dismiss menu', by('menu').getAttribute('aria-expanded') === 'false');
      by('menu').click();
    }
  } catch (error) {
    results.error = error.message;
  }
  document.documentElement.dataset.passed = Object.values(results).every(v => v === true);
  return JSON.stringify({results, zoom, width: innerWidth, scroll: document.documentElement.scrollWidth});
})()
