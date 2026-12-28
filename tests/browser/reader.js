(() => {
  const results = {};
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
    const first = document.querySelector('[data-zoom]');
    if (first) {
      first.click();
      expect('Zoom', by('zoom').open);
      const fit = by('full').width;
      document.querySelector('[data-scale="+"]').click();
      expect('Magnification', fit > 0 && Math.abs(by('full').width - 1.25 * fit) < 2);
      press(by('zoom'), '+');
      expect('Keyboard zoom', Math.abs(by('full').width - 1.25 ** 2 * fit) < 2);
      press(by('zoom'), '0');
      expect('Fit', by('full').width === fit);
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
  return JSON.stringify({results, width: innerWidth, scroll: document.documentElement.scrollWidth});
})()
