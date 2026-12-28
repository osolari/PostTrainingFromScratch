"""Independent finite sums and derivative checks for Exercises 10–12."""
from fractions import Fraction as F
from itertools import product
from math import exp, log, prod, sqrt
from statistics import mean, stdev
import unittest


def paths(law, draws):
    for path in product(law, repeat=draws):
        yield path, prod(law[y] for y in path)


def slope(function, x, step=1e-5):
    return (function(x + step) - function(x - step)) / (2 * step)


class FeedbackExercises(unittest.TestCase):
    def test_conditioning_order_and_vote_reuse(self):
        # Align the original and reversed presentations by answer identity.
        rows = ((36, 4), (12, 48))
        self.assertEqual(mean(F(m, m + d) for m, d in rows), F(11, 20))
        self.assertEqual(F(sum(m for m, _ in rows), sum(map(sum, rows))), F(12, 25))
        for copies, target, odds in [(1, F(5, 6), 5), (20, F(81, 82), 81)]:
            share = (2 * copies + F(1, 2)) / (2 * copies + 1)
            self.assertEqual(share, target)
            self.assertEqual(share / (1 - share), odds)

    def test_alternating_spin_by_direct_normalization(self):
        target = [0.2, 0.4, 0.4]
        p = [0.8, 0.1, 0.1]
        for step in range(160):
            scale = (2 / 5, 2)[step % 2]
            weights = [x * (y / x) ** (1 / scale) for x, y in zip(p, target)]
            p = [w / sum(weights) for w in weights]
            if step < 2:
                relative = (p[0] / p[1]) / (target[0] / target[1])
                self.assertAlmostEqual(relative, (1 / 64, 1 / 8)[step])
        for x, y in zip(p, target):
            self.assertAlmostEqual(x, y, places=8)

    def test_frozen_target_and_zero_logit_false_negative(self):
        def loss(z, teacher):
            p = 1 / (1 + exp(-z))
            a = 1 / (1 + exp(-teacher) / 2)
            return -a * log(p) - (1 - a) * log(1 - p)

        for center in (0, log(2)):
            frozen = slope(lambda z: loss(z, center), center)
            coupled = slope(lambda z: loss(z, z), center)
            if center == 0:
                self.assertAlmostEqual(frozen, coupled)
            else:
                self.assertAlmostEqual(frozen, -2 / 15)
                self.assertAlmostEqual(coupled, -2 / 15 - 4 * log(2) / 25)


class PipelineExercises(unittest.TestCase):
    def test_projecting_selected_draws(self):
        source = dict(zip("MOID", (F(1, 2), F(3, 10), F(1, 10), F(1, 10))))
        wins = {key: 0 for key in source}
        for pair, mass in paths(source, 2):
            wins[min(pair, key="MDOI".index)] += mass
        self.assertEqual((wins["M"], wins["D"]), (F(3, 4), F(9, 100)))
        self.assertEqual((wins["M"] + wins["D"]) / 6, F(14, 100))

    def test_temperature_and_break_even(self):
        weights = [sqrt(p) for p in (0.5, 0.25, 0.25)]
        b = weights[0] / sum(weights)
        self.assertAlmostEqual(b, sqrt(2) - 1)
        for student in (0.2, 0.8):
            errors = [student - 1, student, student]
            variance = sum(w * (g - (student - b)) ** 2 for w, g in zip(weights, errors))
            self.assertAlmostEqual(variance / sum(weights), 3 * sqrt(2) - 4)
        cheaper = [n for n in range(1, 50) if (1000 + 7*n) / (0.9*n) < 4*(7+2) / 0.96]
        self.assertEqual(min(cheaper), 38)

    def test_swap_forward_and_reverse_kl(self):
        def divergence(p, q):
            return sum(x * log(x / y) for x, y in zip(p, q))

        for echo, left, right in [(0.2, 0.4, 0.1), (0.5, 0.4, 0.1), (0.2, 0.25, 0.25)]:
            before, after = (left, right, 0.5), (right, left, 0.5)

            def delta(z, reverse):
                air = exp(z) / (1 + exp(z))
                p = ((1 - echo)*air, echo*air, 1 - air)
                if reverse:
                    return divergence(p, after) - divergence(p, before)
                return divergence(after, p) - divergence(before, p)

            self.assertAlmostEqual(slope(lambda z: delta(z, False), 0), 0)
            self.assertAlmostEqual(slope(lambda z: delta(z, True), 0),
                                   0.25 * (1 - 2*echo) * log(left/right))


class EvaluationExercises(unittest.TestCase):
    def test_policy_draws_and_paired_error(self):
        rates = (F(1, 5), F(4, 5))
        shared = mean(1 - (1 - p)**2 for p in rates)
        switched = mean(1 - (1 - p)*(1 - q) for p, q in product(rates, repeat=2))
        self.assertEqual((shared, switched), (F(66, 100), F(3, 4)))
        paired = [(a+b)/2 for a, b in zip((6, 8, 10, 12), (-8, -6, -12, -10))]
        self.assertEqual(mean(paired), 0)
        self.assertAlmostEqual(stdev(paired) / sqrt(len(paired)), 1/sqrt(3))
        self.assertAlmostEqual(1 - 0.05**(1/59), 0.04950761, places=8)

        # Zero measured loss, one point of tolerance and a one-sided bound.
        for families, enough in [(59914, False), (59915, True)]:
            risk_bound = exp(-families * .01**2 / 2)
            self.assertEqual(risk_bound < .05, enough)

    def test_selection_peak_and_early_stopping_cost(self):
        scores = {}
        for i in range(1, 31):
            h = F(i, 30)
            law = {"M": 7*h/8, "D": h/8, "other": 1-h}
            success = cost = 0
            for path, mass in paths(law, 4):
                if "D" not in path and "M" in path:
                    success += mass
                for y in path:
                    cost += mass * (7 if y == "D" else 6)
                    if y == "M":
                        break
            scores[h] = success
            m = law["M"]
            self.assertEqual(cost, (6 + law["D"]) * (1 - (1-m)**4) / m)
        self.assertEqual(max(scores, key=scores.get), F(8, 15))
