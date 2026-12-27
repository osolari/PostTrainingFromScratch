"""Check the introduction's identities by enumerating small sample spaces."""
from fractions import Fraction as F
from itertools import product
from math import comb, fsum, log, prod
from statistics import mean
import unittest


def bernoulli_rows(k, p):
    for draws in product((0, 1), repeat=k):
        yield draws, prod(p if y else 1 - p for y in draws)


class IntroductionTests(unittest.TestCase):
    def test_leave_one_out_and_group_mean(self):
        # Policy parameter is a Bernoulli logit. Reward is the sampled bit.
        p = F(2, 5)
        for k in (2, 3, 5):
            loo = full = 0
            for y, mass in bernoulli_rows(k, p):
                score = [a - p for a in y]
                others = [F(sum(y) - a, k - 1) for a in y]
                loo += mass * mean((a - b) * s for a, b, s in zip(y, others, score))
                full += mass * mean((a - F(sum(y), k)) * s for a, s in zip(y, score))
                if y == (1, 0, 1):
                    self.assertEqual([a - b for a, b in zip(y, others)], [F(1, 2), -1, F(1, 2)])
            self.assertEqual(loo, p * (1 - p))
            self.assertEqual(full, (1 - F(1, k)) * loo)

    def test_subset_estimator(self):
        k, p = 8, F(3, 8)

        def estimate(c, m):
            return 1 - F(comb(k - c, m), comb(k, m))

        self.assertEqual(estimate(3, 2), F(9, 14))
        self.assertEqual(1 - (1 - p)**2, F(39, 64))
        for m in range(1, k + 1):
            average = sum(w * estimate(sum(y), m) for y, w in bernoulli_rows(k, p))
            self.assertEqual(average, 1 - (1 - p)**m)

    def test_prompt_and_completion_variance(self):
        # Two iid prompts with equal chances of an easy or hard item.
        rates = (F(1, 4), F(3, 4))
        for k in (1, 3):
            rows = [(F(sum(y), k), mass / 2) for p in rates
                    for y, mass in bernoulli_rows(k, p)]
            actual = sum(w * v * ((a + b) / 2 - F(1, 2))**2
                         for (a, w), (b, v) in product(rows, repeat=2))
            self.assertEqual(actual, F(1, 16) / 2 + F(3, 16) / (2 * k))

    def test_tilt_and_objective_gap(self):
        def kl(x, y):
            return fsum(a * log(a / b) for a, b in zip(x, y) if a)

        q = (F(1, 9), F(2, 9), F(6, 9))
        beta = 1 / log(2)
        tilted = [2 * q[0], 2 * q[1], q[2]]
        optimum = [a / sum(tilted) for a in tilted]
        self.assertEqual(optimum, [F(1, 6), F(2, 6), F(3, 6)])

        def objective(x):
            return x[0] + x[1] - beta * kl(x, q)

        for i in range(13):
            for j in range(13 - i):
                x = (F(i, 12), F(j, 12), F(12-i-j, 12))
                gap = objective(optimum) - objective(x)
                self.assertAlmostEqual(gap, beta * kl(x, optimum))
                self.assertGreaterEqual(gap, -1e-14)
