"""Check the actual coordinates of the opening charts, independently of the trainer."""
from collections import defaultdict
from fractions import Fraction
from math import exp, log, log2, sqrt
from pathlib import Path
import re
import unittest

from test_exercises_123 import CHILD, STUDENT, P, T, I, D, END, initial, step, direction, score, probabilities

BOOK = Path(__file__).resolve().parents[1] / "book/saim/latex_book_skeleton"
FIG = BOOK / "shared/figures"


def art(key):
    return (FIG / (key + ".tex")).read_text()


def data(key, variables):
    raw = art(key).rsplit("\\foreach " + variables + " in {", 1)[1].split("}", 1)[0]
    return [list(map(float, s.split("/"))) for s in raw.split(",")]


def margin(w, tag):
    return score(w, tag, P) - score(w, tag, T)


def balanced(w):
    return step(direction(w, CHILD, P), direction(w, STUDENT, T))


def checkpoint():
    w = initial()
    for _ in range(4):
        w = step(w, balanced(w), 1/12)
    return w


def masses():
    w = checkpoint()
    raw = [exp(score(w, CHILD, y)) for y in (P, T, I, D)]
    return raw, [v/sum(raw) for v in raw]


class OpeningCharts(unittest.TestCase):
    def test_zoom_and_stop(self):
        raw, q = masses()
        # Each of the four colors must mean the same thing at both scales.
        top = re.findall(r'\\fill\[(\w+)\] \(([\d.]+),39\) rectangle \(([\d.]+),49\)', art("intro-mass"))
        bot = re.findall(r'([\d.]+)/([\d.]+)/(\w+)', art("intro-mass"))
        self.assertEqual([c for c, x, y in top[1:]], ["Primary", "Secondary", "Positive", "Negative"])
        self.assertEqual([c for x, y, c in bot], [c for c, x, y in top[1:]])
        for p, v, (_, x, y), (a, b, _) in zip(raw, q, top[1:], bot, strict=True):
            self.assertAlmostEqual(float(y)-float(x), 144*p, delta=.000011)
            self.assertAlmostEqual(float(b)-float(a), 144*v, delta=.001)
        self.assertAlmostEqual(q[0]/(q[0]+q[3]), .968654, places=6)
        self.assertAlmostEqual(raw[3]/raw[0], probabilities(checkpoint(), 1, CHILD)[0])

    def test_slope_table_and_margin_plane(self):
        w = initial()
        u = direction(w, CHILD, P)
        v = step(u, direction(w, STUDENT, T))
        table = (BOOK / "chapters/ch01/sections/alignment.tex").read_text()
        rows = [line for line in table.splitlines() if line.startswith(("$U_1$ &", "$U_2$ &"))]
        self.assertEqual(len(rows), 2)
        for row, d, scale in zip(rows, [u, v], [1, .5]):
            printed = [Fraction(t) for t in re.findall(r'\$(-?[\d/]+)\$', row)]
            slopes = [sum(x*y*scale for xs, ys in zip(direction(w, tag, rep), d)
                          for x, y in zip(xs, ys)) for tag in (CHILD, STUDENT) for rep in (P, T)]
            slopes.extend([slopes[0]-slopes[1], slopes[2]-slopes[3]])
            self.assertEqual(printed, [Fraction(z).limit_denominator(512) for z in slopes])
        points = data("margin-plane", r"\x/\y")
        squares = data("margin-plane", r"\x")
        for rate, (mc, ms), (m,) in zip([.25, .5, .75, 1], points, squares, strict=True):
            a, b = step(w, u, rate), step(w, v, rate/2)
            for z, y in ((mc, margin(a, CHILD)), (ms, margin(a, STUDENT)),
                         (m, margin(b, CHILD)), (-m, margin(b, STUDENT))):
                self.assertAlmostEqual(z, y, places=6)

    def test_two_roots_and_opposite_signs(self):
        s = art("ch02/sign")
        for p, tok, rec in [(.40, -22.7273, -12.5), (.48, -4.5455, 5.8333), (.56, 13.6364, 24.1667)]:
            x = round(700*(p-.4))
            for plotted, grad in [(tok, (2*p-1)/11), (rec, (11*p-5)/60)]:
                self.assertIn(f"({x},{plotted})", s)
                self.assertAlmostEqual(plotted, 1250*grad, places=4)
        self.assertAlmostEqual(38.182, 700*(5/11-.4), places=3)
        self.assertAlmostEqual(70, 700*(1/2-.4))

    def test_four_full_steps_and_schedules(self):
        w, repeated, swapped = initial(), initial(), initial()
        rows = data("ch02/retention", r"\x/\train/\ice")
        self.assertEqual([r[0] for r in rows], list(range(5)))
        for i, sky, ice in rows:
            self.assertAlmostEqual(sky, -(score(w, CHILD, P)+score(w, STUDENT, T))/12, places=5)
            self.assertAlmostEqual(ice, -(score(w, CHILD, I)+score(w, STUDENT, I))/12, places=5)
            if i == 4:
                break
            w = step(w, balanced(w), 1/12)
            repeated = step(repeated, direction(repeated, CHILD, P), 1/6)
            invert = step(direction(swapped, CHILD, T), direction(swapped, STUDENT, P))
            swapped = step(swapped, invert, 1/12)
        for label, z in [("Balanced", w), ("Repeat child", repeated), ("Swap replies", swapped)]:
            self.assertIn(f"/{label}/{margin(z, CHILD):.4f}/{margin(z, STUDENT):.4f}".replace("0.", "."),
                          art("ch02/compare"))

    def test_rank_one_both_panels(self):
        pts = data("ch02/adapter-curves", r"\j/\m/\common/\d")
        self.assertEqual([r[0] for r in pts], list(range(5)))
        for sign in (-1, 1):
            a, b = [0.]*16+[1/sqrt(2), sign/sqrt(2)], [0.]*16
            for t, contrast, common, gap in pts:
                w = step(initial(), [[2*x*y for y in b] for x in a])
                loss = -(score(w, CHILD, P)+score(w, STUDENT, T))/12
                self.assertAlmostEqual(contrast if sign < 0 else common, loss, places=5)
                want = gap if sign < 0 else 0
                self.assertAlmostEqual(margin(w, CHILD), want, places=4)
                self.assertAlmostEqual(margin(w, STUDENT), -want, places=4)
                g = balanced(w)
                da = [sum(x*y for x, y in zip(row, b))/6 for row in g]
                db = [sum(x*y for x, y in zip(col, a))/6 for col in zip(*g)]
                a = [x+y for x, y in zip(a, da)]
                b = [x+y for x, y in zip(b, db)]

    def test_exact_selection_and_interval_heights(self):
        _, q = masses()
        scores = [log(6), log(2), 0, 2*log(6)]
        # Keep the current winner when tied, then add one draw at a time.
        laws = {1: q}
        for n in range(2, 65):
            law = [0.]*4
            for j, old in enumerate(laws[n-1]):
                for k, new in enumerate(q):
                    law[k if scores[k] > scores[j] else j] += old*new
            laws[n] = law
        bars = data("ch03/budget", r"\y/\n/\pct/\leftend/\rightend")
        self.assertEqual([n for y, n, pct, l, r in bars], [1, 5, 16, 64])
        for y, n, pct, l, r in bars:
            m, o, i, d = laws[n]
            self.assertAlmostEqual(l, 20+108*(o+i), places=6)
            self.assertAlmostEqual(r, 128-108*d, places=6)
            self.assertEqual(round(m*100, 2), pct)
        points = data("ch03/proxy", r"\x/\p/\s")
        for n, (x, p, s) in zip([1, 2, 4, 5, 8, 16, 32, 64], points, strict=True):
            self.assertAlmostEqual(x, 9*log2(n), places=3)
            self.assertAlmostEqual(p, laws[n][0], places=5)
            self.assertAlmostEqual(s, sum(v*r for v, r in zip(laws[n], scores)), places=4)
        rectangles = re.findall(r'([\d.]+)/([\d.]+)/([\d.]+)/\w+', art("ch03/quantile"))
        for i, values in zip((2, 1, 0, 3), rectangles, strict=True):
            l, r, h = map(float, values)
            self.assertAlmostEqual(r-l, 120*q[i], delta=.001)
            self.assertAlmostEqual(h, 8*laws[5][i]/q[i], places=3)

    def test_all_64_raw_budgets(self):
        # Preserve exact cue multiplicities rather than merging large scores.
        w = checkpoint()
        live = {(0, 0, 0): 1.}
        stopped = defaultdict(float)
        for _ in range(7):
            new = defaultdict(float)
            for (prev, a, b), mass in live.items():
                p = probabilities(w, prev, CHILD)
                stopped[6**a * 2**b] += mass*p[END]
                for j in range(END):
                    new[j+1, a+(j == 0), b+(j == 5)] += mass*p[j]
            live = new
        lower = sum(live.values()) + sum(v for s, v in stopped.items() if s < 6)
        target = exp(score(w, CHILD, P))
        points = art("ch03/raw").split("plot coordinates {")[1].split("};")[0]
        pairs = re.findall(r'\(([\d.]+),([\d.]+)\)', points)
        success = 0.
        for n, (x, y) in zip(range(1, 65), pairs, strict=True):
            success = lower*success + target*(lower+stopped[6])**(n-1)
            self.assertAlmostEqual(float(x), 95*log2(n)/6, places=3)
            self.assertAlmostEqual(float(y), 300*success, places=3)
        empirical = data("ch03/raw", r"\x/\n/\hits")
        record = (BOOK.parent / "reference/ch03/step_06_select.txt").read_text()
        self.assertEqual(len(empirical), 5)
        for x, n, hits in empirical:
            self.assertAlmostEqual(x, 95*log2(n)/6, places=3)
            self.assertIn(f"raw N={int(n):2}  M={int(hits):2}/256", record)
