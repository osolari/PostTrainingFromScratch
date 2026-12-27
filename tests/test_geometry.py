"""Independent checks of the probability and geometry arguments in Chapter 1."""
from itertools import product
from math import fsum
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "book/saim/ch01/01_main-chapter-code"))
from step_01_model import (END, PLAIN, ROWS, START, TECH, VOCAB, WORDS,
                           distribution, pretrain, transitions)
from step_02_score import score
from step_03_records import DEMO, REVERSE
from step_04_gradient import gradient
from step_05_audience import margins
from step_06_update import train

TAGS = ("child", "student")
PAIR = (DEMO, REVERSE[:2])


def design_rank(contexts):
    """Exact row elimination on the two-hot design, without floating point."""
    basis = {}
    for prev, tag in contexts:
        row = [int(r in (prev, tag)) for r in ROWS]
        for j, pivot in basis.items():
            row = [pivot[j] * a - row[j] * b for a, b in zip(row, pivot)]
        if any(row):
            basis[next(j for j, x in enumerate(row) if x)] = row
    return len(basis)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.base = pretrain()

    def test_design_ranks(self):
        all_rows = product((START, *WORDS), TAGS)
        observed = [(u, a) for a, y in PAIR for u, _ in transitions(y)]
        ranks = [design_rank(x) for x in (all_rows, observed[:6], observed)]
        self.assertEqual(ranks, [17, 6, 12])
        self.assertEqual([r * (len(VOCAB) - 1) for r in ranks], [255, 90, 180])

    def test_mass_of_terminated_and_unfinished_paths(self):
        first = distribution(self.base, "child", START)
        self.assertEqual({v for v in VOCAB if first[v] == max(first.values())},
                         {"Air", "Rayleigh", "Ice"})
        for batch in ((), (DEMO,), PAIR):
            model = train(self.base, batch) if batch else self.base
            for tag in TAGS:
                p = {u: distribution(model, tag, u) for u in (START, *WORDS)}
                floor = min(row[END] for row in p.values())
                self.assertGreater(floor, 0)
                live, stopped = {START: 1.0}, 0.0
                for n in range(1, 13):
                    stopped += fsum(m * p[u][END] for u, m in live.items())
                    live = {v: fsum(m * p[u][v] for u, m in live.items()) for v in WORDS}
                    mass = fsum(live.values())
                    self.assertAlmostEqual(stopped + mass, 1.0)
                    self.assertLessEqual(mass, (1 - floor)**n + 1e-14)

    def test_competing_logit_rises_while_probability_falls(self):
        updated = train(self.base, [DEMO])
        delta = [updated[r]["spreads"] - self.base[r]["spreads"] for r in (START, "child")]
        self.assertAlmostEqual(delta[0], -1/64)
        self.assertAlmostEqual(delta[1], 21/64)
        self.assertLess(distribution(updated, "child", START)["spreads"], 1/64)

    def test_score_slopes_and_curvature(self):
        # gradient() returns the derivative of negative log likelihood.
        loss_grad = {k: gradient(self.base, *k) for k in product(TAGS, (PLAIN, TECH))}
        h = 0.0002
        expected = [((DEMO,), (425/128, -109/128, 475/256, -81/256)),
                    (PAIR, (769/512, 257/512, 257/512, 769/512))]
        for batch, slopes in expected:
            plus, minus = (train(self.base, batch, s) for s in (h, -h))
            d = {(r, v): -fsum(loss_grad[k][r][v] for k in batch) / len(batch)
                 for r in ROWS for v in VOCAB}
            for (tag, y), slope in zip(loss_grad, slopes):
                g = loss_grad[tag, y]
                self.assertAlmostEqual(-fsum(g[r][v] * d[r, v] for r, v in d), slope)
                hi, mid, lo = (score(m, tag, y) for m in (plus, self.base, minus))
                self.assertAlmostEqual((hi - lo)/(2*h), slope, delta=1e-7)
                variance = 0.0
                for u, _ in transitions(y):
                    p = distribution(self.base, tag, u)
                    z = {v: d[u, v] + d[tag, v] for v in VOCAB}
                    mean = fsum(p[v] * z[v] for v in VOCAB)
                    variance += fsum(p[v] * (z[v] - mean)**2 for v in VOCAB)
                self.assertAlmostEqual((hi - 2*mid + lo)/h**2, -variance, delta=1e-6)
            dc, ds = [(p - m)/(2*h) for p, m in zip(margins(plus), margins(minus))]
            self.assertAlmostEqual(dc - ds, 2.0, delta=1e-7)

    def test_margin_plane(self):
        # Each point uses a single step from the original counts.
        for rate, c, s, balanced in [
            (0.25, 1.018146, 0.533273, 0.245295),
            (0.50, 1.990872, 1.047329, 0.481420),
            (0.75, 2.925122, 1.542536, 0.708779),
            (1.00, 3.828274, 2.019394, 0.927816),
        ]:
            for batch, expected in [([DEMO], (c, s)), (PAIR, (balanced, -balanced))]:
                actual = margins(train(self.base, batch, rate))
                for x, y in zip(actual, expected):
                    self.assertAlmostEqual(x, y, places=6)

    def test_zero_slope_can_have_positive_curvature(self):
        # First-position competitors tie and have opposite perturbations.
        def loss(step):
            model = pretrain()
            model[START]["Rayleigh"] += step
            model[START]["Ice"] -= step
            return -score(model, *DEMO)

        h = 0.001
        plus, mid, minus = (loss(s) for s in (h, 0, -h))
        self.assertAlmostEqual(plus, minus)
        self.assertGreater(plus, mid)
        self.assertAlmostEqual((plus - 2 * mid + minus) / h**2, 17/32, delta=1e-7)

    def test_weight_interval_endpoints(self):
        single = [gradient(self.base, *record) for record in PAIR]
        for tag, threshold in zip(TAGS, [139 / 406, 267 / 406]):
            left, right = (gradient(self.base, tag, y) for y in (PLAIN, TECH))
            slopes = [fsum((left[r][v] - right[r][v]) * g[r][v]
                           for r in ROWS for v in VOCAB) for g in single]
            self.assertAlmostEqual(slopes[0] - slopes[1], 406 / 64)
            self.assertAlmostEqual(threshold * slopes[0] + (1 - threshold) * slopes[1], 0)
