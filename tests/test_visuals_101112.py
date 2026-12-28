"""Recover figures from the stored decisions, before rounding the plotted quantities."""
from collections import Counter
import csv
from math import exp, log, floor
from pathlib import Path
import re
from statistics import fmean, stdev
import unittest


BOOK = Path(__file__).resolve().parents[1] / "book/saim"
TEX = BOOK / "latex_book_skeleton"


def data(path):
    with (BOOK / "reference" / path).open(newline="") as f:
        return list(csv.DictReader(f))


def plot(name):
    return (TEX / "shared/figures" / (name + ".tex")).read_text()


def coordinates(name):
    series = re.findall(r"plot(?:\[[^]]+\])? coordinates \{([^}]+)\}", plot(name))
    return [[(float(x), float(y)) for x, y in re.findall(r"\(([\d.]+),([\d.]+)\)", seq)]
            for seq in series]


class FeedbackAndStudents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pools = {(int(r['seed']), int(r['trial'])):
                     [r['draw' + str(i)] for i in range(1, 7)]
                     for r in data("ch09/pools.csv") if r["policy"] == "SFT"}
        cls.students = data("ch11/students.csv")
        states = {r["policy"]: r for r in data("ch10/rounds.csv")}
        cls.parent, cls.teacher = [[float(states[name][k]) for k in "MOID"]
                                   for name in ("revised", "BT+KL")]

    def test_original_lists_and_edited_targets(self):
        records = re.findall(r"/\d/([MOID])/([34])/", plot("ch10/windows"))
        self.assertEqual([x+y for x, y in records], self.pools[1, 36][:4])
        words = re.findall(r"(\d+)/([A-Za-z]+)", plot("ch10/erase"))
        self.assertEqual([w for _, w in words], "Air Air spreads blue light around".split())
        self.assertIn(r"108/{\texttt{stop}}", plot("ch10/erase"))
        example = re.findall(r"/([MOID])/[+-]", plot("ch11/miss"))
        self.assertEqual(example, [w[0] for w in self.pools[1, 54][2:6]])
        pairs = Counter("".join(sorted((x[0], y[0])))
                        for (_, t), (x, y, *_) in self.pools.items() if t >= 64)
        self.assertEqual(sum(n for k, n in pairs.items() if k.count("M") == 1), 491)
        self.assertEqual(pairs["DM"], 16)
        self.assertIn("16 errors", plot("ch10/errors"))

    def test_teacher_multipliers_and_temperature(self):
        s, t = self.parent, self.teacher
        e = s[3]/(s[0]+s[3])
        # Recover the zero-mean fitted scores from teacher/reference odds.
        ratios = [log(a/b) for a, b in zip(t, s)]
        u = [x-fmean(ratios) for x in ratios]
        for value in ((1-e)*exp(u[0])+e*exp(u[3]), exp((1-e)*u[0]+e*u[3])):
            self.assertIn(f"/{value:.4f}", plot("ch11/jensen"))
        bars = re.findall(r"[\d.]+/([\d.]+)/([\d.]+)/([\d.]+)", plot("ch11/temperature"))
        self.assertEqual(len(bars), 3)
        for temp, target, fit in bars:
            weights = [a**(1/float(temp)) for a in t]
            self.assertEqual(target, f"{100*weights[0]/sum(weights):.2f}")
            self.assertEqual(fit, f"{100*(1-e)*(weights[0]+weights[3])/sum(weights):.2f}")

    def test_all_rounds_and_paired_seeds(self):
        curves = coordinates("ch11/race")
        self.assertEqual(len(curves), 4)
        for name, line in zip(("filter", "rl", "hard", "soft"), curves):
            points = [(0, self.parent[0])]
            for i in range(1, 5):
                values = [float(r["V"]) for r in self.students
                          if r["arm"] == name and int(r["round"]) == i]
                self.assertEqual(len(values), 16)
                points.append((i, fmean(values)))
            self.assertEqual(line, [(t, round(100*p, 3)) for t, p in points])
        final = {(r["arm"], int(r["seed"])): float(r["M"]) for r in self.students
                 if r["round"] == "4"}
        expected = [100*(final["filter", i]-final["rl", i]) for i in range(16)]
        seq = re.search(r"from 0\] in \{([\d.,]+)\}", plot("ch11/paired"))[1]
        self.assertEqual(list(map(float, seq.split(","))), [round(x, 3) for x in expected])
        self.assertIn(f"(0,{4.7*fmean(expected):.2f})", plot("ch11/paired"))


class Decisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.last = {(r['arm'], int(r['seed'])): r for r in data("ch11/students.csv")
                    if r["round"] == "4"}
        cls.outcomes = data("ch12/outcomes.csv")

    def test_paired_intervals_in_points(self):
        rows = re.findall(r"\}/(-?[\d.]+)/([\d.]+)/([\d.]+)", plot("ch12/interval"))
        self.assertEqual(len(rows), 3)
        def first(arm, i):
            return fmean(int(r['first']) for r in self.outcomes
                         if r['arm'] == arm and int(r['seed']) == i)
        def exact(arm, i):
            return float(self.last[arm, i]["M"])
        for (a, b, fn), row in zip((("filter", "rl", exact), ("filter", "rl", first),
                                   ("hard", "soft", exact)), rows):
            points = [100*(fn(a, i)-fn(b, i)) for i in range(16)]
            center, half = fmean(points), 2.13144955*stdev(points)/4
            self.assertEqual(list(map(float, row)),
                             [round(x, 3) for x in (center-half, center+half, center)])

    def test_selection_reversal(self):
        bars = re.findall(r"\d+/(\d+\.\d+)/(\d+\.\d+)", plot("ch12/cross"))
        self.assertEqual(len(bars), 3)
        for arm, col in (("rl", 0), ("filter", 1)):
            values = [(float(self.last[arm, i]["M"]), float(self.last[arm, i]["D"]))
                      for i in range(16)]
            # Hold the checkpoint fixed over four draws, then average across seeds.
            results = [(m, 1-(1-m)**4, (1-d)**4-(1-m-d)**4) for m, d in values]
            self.assertEqual([row[col] for row in bars],
                             [f"{100*fmean(v):.2f}" for v in zip(*results)])
        lines = coordinates("ch12/frontier")
        self.assertEqual(len(lines), 2)
        for name, line in zip(("select", "tilt"), lines):
            self.assertEqual(line, [(round(float(r['proxy']), 5), round(float(r["pass"]), 6))
                                    for r in data("ch12/pressure.csv") if r["method"] == name])

    def test_matched_cost_intersections(self):
        parent = data("ch10/rounds.csv")[0]
        p = float(parent["M"])
        fit = [self.last["filter", i] for i in range(16)]
        target = fmean(float(r["M"]) for r in fit)
        marginal = 6 + fmean(float(r["D"]) for r in fit)
        fixed = sum(int(r[k]) for r in data("ch11/students.csv") if r["arm"] == "filter"
                    for k in ("generated", "targets", "scores"))/16
        rho = (target - (1-(1-p)**2))/(p*(1-p)**2)
        for attempts in (2+rho, target/p):
            price = attempts*(7+float(parent["D"]))
            n = fixed/(price-marginal)
            self.assertIn(f"{.32*n:.3f}/{.014*n*price:.3f}", plot("ch12/pay"))
            self.assertIn(str(floor(n)+1), plot("ch12/pay"))

    def test_decision_table_from_four_primary_requests(self):
        audit = data("ch12/audit.csv")
        section = (TEX/"chapters/ch12/sections/06-decide.tex").read_text()
        cells = re.findall(r"& (0\.\d{5}) & (0\.\d{5}) & (0\.\d{5})", section)
        self.assertEqual(len(cells), 5)
        for name, row in zip(("parent", "rl", "filter", "hard", "soft"), cells):
            core = [r for r in audit if r["arm"] == name and r["route"] == "gated"
                    and r["bit"] == "1" and int(r["case"]) < 4]
            self.assertEqual(len(core), 64)
            ice = fmean(float(r["I"]) for r in core if r["case"] == "3")
            hit = fmean(float(r[r["target"]]) for r in core)
            loss = fmean(sum((float(r[k]) - int(k == r["target"]))**2
                             for k in "MOID") for r in core)
            self.assertEqual(row, tuple(f"{v:.5f}" for v in (ice, hit, loss)))
