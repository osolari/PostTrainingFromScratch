(() => {
  const results = {};
  const expect = (label, value) => { results[label] = !!value; };
  const by = id => document.getElementById(id);
  const fits = () => document.documentElement.scrollWidth <= innerWidth + 1;
  try {
    expect('Navigation', by('nav'));
    expect('Page width', fits());
    expect('Fonts', document.fonts.status === 'loaded');
    expect('Search data', window.bookIndex);
    expect('Dialog', by('search').open);
    by('query').value = 'Exercise 7.2';
    by('query').dispatchEvent(new Event('input'));
    expect('Find question', by('matches').firstElementChild?.getAttribute('href').includes('ch07/exercises/index.html#p'));
    by('search').close();
    if (document.querySelector('.chart')) {
      document.querySelector('[data-state="2"]').click();
      const labels = [...document.querySelectorAll('.datum b')];
      expect('Both readers', labels.map(x => x.textContent).join(',') === '4.14%,1.64%,1.64%,4.14%');
      expect('Single-line percentages', labels.every(x => x.offsetHeight < 30 && x.getBoundingClientRect().right <= innerWidth));
    }
    if (by('kind-filter')) {
      by('kind-filter').value = 'table';
      by('kind-filter').dispatchEvent(new Event('input'));
      expect('Gallery', document.querySelectorAll('.plate:not([hidden])').length === 22);
      by('reset').click();
    }
    const first = document.querySelector('[data-zoom]');
    if (first) {
      first.click();
      expect('Zoom', by('zoom').open);
      document.querySelector('[data-scale="+"]').click();
      expect('Magnification', by('full').style.width === '125%');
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
    }
  } catch (error) {
    results.error = error.message;
  }
  document.documentElement.dataset.passed = Object.values(results).every(v => v === true);
  return JSON.stringify({results, width: innerWidth, scroll: document.documentElement.scrollWidth});
})()
