"""Check the active book's citations without TeX, the network or an existing PDF."""
from pathlib import Path
from collections import Counter
import re
import unittest

from reports.C020.index_sources import bibliography, walk, BOOK


class References(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = bibliography()
        cls.sites = list(walk())

    def test_no_orphans_or_unknown_keys(self):
        used = Counter(k for *_, group in self.sites for k in group)
        self.assertEqual(set(used), set(self.entries))
        self.assertEqual(set(s[2] for s in self.sites),
                         {'intro.md'} | {f'ch{n:02}.md' for n in range(1, 13)})
        for rel, line, _, _, group in self.sites:
            self.assertEqual(len(set(group)), len(group), (rel, line))
            self.assertIn(r'\cite', (BOOK / rel).read_text().splitlines()[line-1])

    def test_version_and_source(self):
        urls = []
        for k, f in self.entries.items():
            if k == 'survey':
                self.assertEqual(f['kind'], 'unpublished')
                self.assertTrue((BOOK.parents[2]/'history/PostTraining_Survey_Report_CLAUDE_BASED_FINAL_source.zip').is_file())
                continue
            url = f['url']
            urls.append(url)
            self.assertRegex(url, r'^https://\S+$', k)
            if 'arxiv.org/' in url:
                self.assertRegex(url, r'/abs/\d{4}\.\d{4,5}v[1-9]\d*$', k)
            if 'pages' in f and '--' in f['pages']:
                lo, hi = map(int, f['pages'].split('--'))
                self.assertLess(lo, hi, k)
        self.assertEqual(len(urls), len(set(urls)))

    def test_grouped_citations_and_locators(self):
        # Natbib accepts both a pre-note and a post-note, possibly on different lines.
        entries = [(l, g) for _, _, _, l, g in self.sites]
        self.assertIn(('cf. Thm. 13', ['greensmith']), entries)
        self.assertIn(('Assumption 1 and Lemma 1(a)', ['hunter']), entries)
        self.assertIn(('', ['ipo', 'simpo', 'orpo']), entries)
        self.assertTrue(any(p.startswith('shared/figures/') for p, *_ in self.sites))
