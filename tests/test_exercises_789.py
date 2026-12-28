"""Independent enumerations and numerical checks for Chapters 7 through 9."""
from fractions import Fraction as F
from itertools import combinations, product
from math import exp, fsum, inf, log, prod, sqrt
from statistics import mean, pvariance, stdev
import unittest


# Rounded probabilities from the child example, in M, O, I, D order.
Q = (.534866, .294523, .153302, .017309)
REWARDS = (log(6), log(2), 0, 2 * log(6))


def derivative(f, z):
    step = 1e-5
    return (f(z + step) - f(z - step)) / (2 * step)


class GroupChecks(unittest.TestCase):
    def test_bit_baseline_and_copy_bias(self):
        plain, relative = [], []
        for x, y in product((-1, 1), repeat=2):
            # Signed rewards x and y have logit scores x/2 and y/2.
            plain.append((x * x / 2 + y * y / 2) / 2)
            relative.append(((x - y) * x / 2 + (y - x) * y / 2) / 2)
        self.assertEqual((mean(plain), pvariance(plain)), (.5, 0))
        self.assertEqual((mean(relative), pvariance(relative)), (.5, .25))

        expected = sum(q * r for q, r in zip(Q, REWARDS))
        self.assertAlmostEqual(REWARDS[0] - expected, .56723, places=5)
        for copy in (0, .25, .75, 1):
            joint = [[x * ((1 - copy) * y + copy * (i == j))
                      for j, y in enumerate(Q)] for i, x in enumerate(Q)]
            for k in range(4):
                self.assertAlmostEqual(sum(row[k] for row in joint), Q[k])
                scores = [(i == k) - Q[k] for i in range(4)]
                observed = sum(joint[i][j] * (REWARDS[i] - REWARDS[j])
                               * (scores[i] - scores[j]) / 2
                               for i, j in product(range(4), repeat=2))
                self.assertAlmostEqual(observed, (1 - copy) * Q[k] * (REWARDS[k] - expected))

    def test_frozen_and_moving_sampling_laws(self):
        def policy(z):
            p = 1 / (1 + exp(-z))
            return (1 - p, p)

        def charge(z, weights):
            ratios = [.5 / p for p in policy(z)]
            return sum(w * (u - 1 - log(u)) for u, w in zip(ratios, weights))

        self.assertAlmostEqual(derivative(lambda z: charge(z, (.2, .8)), log(4)), .3)
        self.assertAlmostEqual(derivative(lambda z: charge(z, policy(z)), log(4)), .16 * log(4))

    def test_one_ratio_and_stale_focal_return(self):
        # Tilt the echo logit only. Enumerate three iid draws from a different law.
        b, beta = (.4, .2, .3, .1), .8

        def policy(z):
            raw = [*Q[:3], Q[3] * exp(z)]
            return [v / sum(raw) for v in raw]

        def returns(p):
            return [r - beta * log(x / q) for r, x, q in zip(REWARDS, p, Q)]

        def objective(z):
            p = policy(z)
            return sum(x * r for x, r in zip(p, returns(p)))

        p = policy(1)
        target = derivative(objective, 1)
        bias = beta * derivative(lambda z: sum(x * log(x / y)
                                               for x, y in zip(policy(z), b)), 1)
        self.assertGreater(abs(bias), .001)
        for focal, peers, answer in [(p, p, target), (p, b, target), (b, b, target + bias)]:
            r, s = returns(focal), returns(peers)
            # Exchangeability lets us fix index zero as the focal draw.
            estimate = fsum(b[i] * b[j] * b[k] * p[i] / b[i] * ((i == 3) - p[3])
                            * (r[i] - (s[j] + s[k]) / 2)
                            for i, j, k in product(range(4), repeat=3))
            self.assertAlmostEqual(estimate, answer, places=9)


class VerifierChecks(unittest.TestCase):
    def test_all_echo_exception(self):
        # For binary rewards, replacing the two levels by their centered signs
        # identifies the entire standardized vector, including its zero branch.
        def signs(pool, good):
            bits = [y in good for y in pool]
            if all(bits) or not any(bits):
                return (0,) * len(bits)
            return tuple(1 if bit else -1 for bit in bits)

        masses = []
        for pool in product(range(4), repeat=8):
            differs = signs(pool, {0}) != signs(pool, {0, 3})
            self.assertEqual(differs, 0 < pool.count(3) < 8)
            if differs:
                masses.append(prod(Q[y] for y in pool))
        self.assertAlmostEqual(fsum(masses), .130367366429079, places=15)

    def test_upper_clip_and_filtering(self):
        for upper, expected in [(1.2, (2.4, 0)), (1.3, (2.5, 2))]:
            for advantage, ratio, result in [(2, 1.25, expected), (-2, .75, (-1.6, 0))]:
                def gain(x):
                    return min(advantage * x, advantage * max(.8, min(x, upper)))
                self.assertAlmostEqual(gain(ratio), result[0])
                self.assertAlmostEqual(derivative(gain, ratio), result[1])
        accepted = [2 * p * (1 - p) for p in (F(1, 2), F(1, 10))]
        self.assertEqual([x / sum(accepted) for x in accepted], [F(25, 34), F(9, 34)])


class SearchChecks(unittest.TestCase):
    def test_subset_and_replacement_bias(self):
        distinct = list(combinations(range(8), 3))
        repeated = list(product(range(8), repeat=3))

        def coverage(pool, triples):
            return F(sum(any(pool[i] for i in t) for t in triples), len(triples))

        observed = (1, 1) + (0,) * 6
        self.assertEqual(coverage(observed, distinct), F(9, 14))
        self.assertEqual(coverage(observed, repeated), F(37, 64))
        # Under a fair iid source every length-eight pool has mass 1/256.
        pools = list(product((0, 1), repeat=8))
        self.assertEqual(mean(coverage(pool, distinct) for pool in pools), F(7, 8))
        self.assertLess(mean(coverage(pool, repeated) for pool in pools), F(7, 8))

    def test_note_change_and_paired_uncertainty(self):
        m = F(1, 4) * F(4, 7) * F(6, 7)
        d = [note * F(1, 5) * F(6, 7) for note in (F(1, 4), F(7, 8))]
        self.assertEqual([d[0], m, d[1]], [F(3, 70), F(6, 49), F(3, 20)])
        self.assertTrue(d[0] < m < d[1])
        differences = [1] * 12 + [-1] * 8 + [0] * 80
        self.assertEqual(mean(differences), .04)
        self.assertAlmostEqual(stdev(differences) / sqrt(len(differences)), .04476651)

    def test_product_underflow_and_true_zero(self):
        def log_score(row):
            return -inf if 0 in row else fsum(map(log, row))

        a, b = [.5] * 1076, [.5] * 1075
        self.assertEqual((prod(a), prod(b)), (0, 0))
        self.assertIs(max((a, b), key=prod), a)
        self.assertIs(max((a, b), key=log_score), b)
        self.assertIs(max((a, b + [0]), key=log_score), a)
