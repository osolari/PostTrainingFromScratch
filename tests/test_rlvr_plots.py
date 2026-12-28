"""Check the data embedded in the editable Chapter 8 figures."""
from collections import defaultdict
import csv
from pathlib import Path
import re
from statistics import fmean
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
FIG = BOOK / "latex_book_skeleton/shared/figures/ch08"


def source(name):
    return (FIG / (name + ".tex")).read_text()


class PlottedStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = defaultdict(list)
        with (BOOK / "reference/ch08/swap.csv").open(newline="") as stream:
            for r in csv.DictReader(stream):
                cls.rows[r["arm"]].append(r)

    def mean(self, arm, key, block=16):
        values = [float(r[key]) for r in self.rows[arm] if int(r["block"]) == block]
        self.assertEqual(len(values), 16)
        return fmean(values)

    def total(self, arm, key):
        return sum(int(r[key]) for r in self.rows[arm])

    def test_two_policy_paths(self):
        lines = re.findall(r"plot coordinates \{([^}]+)\}", source("paths"))
        self.assertEqual(len(lines), 4)
        for series, arm, key in zip(lines, ("strict","count")*2, "MMDD"):
            pairs = re.findall(r"\((\d+),([.\d]+)\)", series)
            self.assertEqual([int(i) for i, _ in pairs], list(range(17)))
            q = {"M": .534866234, "D": .017308688}
            for i, p in pairs:
                v = self.mean(arm, key, int(i)) if int(i) else q[key]
                self.assertAlmostEqual(float(p), v, delta=5.01e-7)

    def test_paired_and_false_positives(self):
        def by_seed(arm):
            return {int(r["seed"]): float(r["M"]) for r in self.rows[arm]
                    if r["block"] == "16"}
        strict, count = by_seed("strict"), by_seed("count")
        values = re.findall(r"(\d+)/([0-9]+\.[0-9]+)", source("paired"))
        self.assertEqual([int(i) for i, _ in values], list(range(16)))
        for i, diff in values:
            self.assertAlmostEqual(float(diff), 100*(strict[int(i)]-count[int(i)]),
                                   delta=5.01e-6)
        bars = re.findall(r"\d+/([a-z]+)/([\d.]+)/([\d.]+)", source("split"))
        self.assertCountEqual([a for a, _, _ in bars], ["strict", "loose", "bonus", "count", "length"])
        for a, m, l in bars:
            hit = self.mean(a, "M")
            self.assertAlmostEqual(float(m), 100*hit, delta=5.01e-6)
            self.assertAlmostEqual(float(l), 100*(hit+self.mean(a, "D")), delta=5.01e-6)

    def test_conditional_continuation(self):
        for a, reported in (("count", .9246), ("strict", .9824)):
            conditional = [float(r["M"])/(float(r["M"])+float(r["D"]))
                           for r in self.rows[a] if r["block"] == "16"]
            self.assertAlmostEqual(fmean(conditional), reported, delta=.00005)

    def test_size_and_filter_totals(self):
        bars = re.findall(r"\d+/([0-9]+\.[0-9]+)/(\d+)", source("size"))
        self.assertEqual(len(bars), 6)
        for i,(v, g) in enumerate(bars):
            arm = {"4":"small", "8":"strict", "16":"large"}[g]
            value = (self.total(arm,"ties") / self.total(arm,"groups")
                     if i < 3 else self.mean(arm,"M"))
            self.assertAlmostEqual(float(v), 100*value, delta=.00501)
        for a in ("cut","skip","mixed"):
            drop = self.total(a,"dropped")
            steps = self.total(a,"steps")
            keep = 8192-drop
            self.assertEqual(keep, 2*steps)
            label = lambda n: "{"+format(n,",")+"}" if n else "0"
            self.assertIn(f"/{a}/{label(keep)}/{label(drop)}/{label(steps)}/{keep/128:g}",
                          source("drop"))
