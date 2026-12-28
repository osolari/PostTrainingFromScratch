"""Independent checks for the first three exercise sets. Only data come from the book."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from json import loads
from math import exp, log, prod
from pathlib import Path
import unittest


# The three disjoint paths have consecutive token numbers and share stop 15.
P, T, I = [tuple(range(j, j + 5)) for j in (0, 5, 10)]
D = (0,) + P
END, CHILD, STUDENT = 15, 16, 17
PARENT = Path(__file__).resolve().parents[1] / "book/saim/reference/ch02/sft_parent.json"


def transitions(reply):
    return zip((0,) + tuple(j + 1 for j in reply), reply + (END,))


def initial():
    counts = [[1] * 16 for _ in range(18)]
    for reply in (P, T, I):
        for row, token in transitions(reply):
            counts[row][token] += 16
    return [[log(n) for n in row] for row in counts]


def probabilities(w, row, tag):
    weights = [exp(x + y) for x, y in zip(w[row], w[tag])]
    return [x / sum(weights) for x in weights]


def score(w, tag, reply):
    return sum(log(probabilities(w, row, tag)[token]) for row, token in transitions(reply))


def direction(w, tag, reply):
    g = [[0.] * 16 for _ in w]
    for row, token in transitions(reply):
        for j, p in enumerate(probabilities(w, row, tag)):
            for r in (row, tag):
                g[r][j] += (j == token) - p
    return g


def step(w, g, scale=1):
    return [[x + scale * y for x, y in zip(a, b)] for a, b in zip(w, g)]


class ExerciseChecks(unittest.TestCase):
    def test_stop_and_overwrite(self):
        w = initial()
        self.assertAlmostEqual(exp(score(w, CHILD, ())), 1 / 64)
        self.assertAlmostEqual(exp(score(w, CHILD, (0,))), 17 / 2048)
        for row, token, value in [(5, END, -15/32), (CHILD, END, -21/64), (CHILD, 0, -37/64)]:
            eps = 1e-5
            a, b = initial(), initial()
            a[row][token] += eps
            b[row][token] -= eps
            self.assertAlmostEqual((score(b, CHILD, P) - score(a, CHILD, P)) / (2 * eps), value)

    def test_freeze_swap_and_margins(self):
        w = initial()
        c, s = direction(w, CHILD, P), direction(w, STUDENT, T)
        for g, slopes in [(c, (267/64, 139/64)), (s, (-139/64, -267/64))]:
            for tag, slope in zip((CHILD, STUDENT), slopes):
                def margin(t):
                    v = step(w, g, t)
                    return score(v, tag, P) - score(v, tag, T)
                self.assertAlmostEqual((margin(1e-5) - margin(-1e-5)) / 2e-5, slope)
        v = step(w, c)
        raw = exp(score(v, STUDENT, P))
        self.assertAlmostEqual(raw, .0559, places=4)
        self.assertAlmostEqual(raw / (raw + exp(score(v, STUDENT, T))), .8828, places=4)
        v[:16] = w[:16]
        for tag, answer in ((CHILD, 1.9846), (STUDENT, 0)):
            self.assertAlmostEqual(score(v, tag, P) - score(v, tag, T), answer, places=4)
        v = step(step(w, direction(w, CHILD, T), .5), direction(w, STUDENT, P), .5)
        for tag, expected in [(CHILD, (-4.1134, -3.1856)), (STUDENT, (-3.1856, -4.1134))]:
            for reply, answer in zip((P, T), expected):
                self.assertAlmostEqual(score(v, tag, reply), answer, places=4)

    def test_split_and_microbatch(self):
        draws = list(combinations(range(12), 6))
        shared = sum(0 < len(set(d).intersection(range(4))) < 4 for d in draws)
        self.assertEqual(F(shared, len(draws)), F(31, 33))
        w = initial()
        long, short = (-direction(w, CHILD, reply)[4][4] for reply in (P, P[:-1]))
        self.assertAlmostEqual((long/6 + short/5)/2 - (long + short)/11, 59/7040)
        for logit, stop, weights in [(log(15), 1/30, (1, 1)), (log(25/2), 2/55, (1/6, 1/5))]:
            w[4][4] = logit
            self.assertAlmostEqual(probabilities(w, 4, CHILD)[END], stop)
            long, short = (direction(w, CHILD, reply)[4][4] for reply in (P, P[:-1]))
            self.assertAlmostEqual(weights[0] * long + weights[1] * short, 0)

    def test_paired_votes_and_ballots(self):
        def pl(s):
            return prod(F(v, sum(s[i:])) for i, v in enumerate(s))
        ranks = list(permutations((6, 2, 1)))
        x, y = [sum(pl(s) for s in ranks if s.index(6) < s.index(v)) for v in (2, 1)]
        self.assertEqual(sum(pl(s) for s in ranks if s[0] == 6) - x * y, F(1, 42))
        ballots = list(permutations((6, 6, 2)))  # distinguish the two equal slots
        self.assertEqual(sum(pl(s) for s in ballots if s[:2] == (6, 6)), F(9, 14))

    def test_influence_by_refitting(self):
        def gap(eps):
            # Extra M/O win contributes a fractional count to each score equation.
            a, b = 6., 2.
            for _ in range(12):
                extra = eps * b / (a + b)
                a, b = (6 + extra) / (1 - extra), (2 - extra) / (1 + extra)
            return log(a / b)
        self.assertAlmostEqual((gap(1e-5) - gap(-1e-5)) / 2e-5, 2/3)

    def test_enumerate_menu_pools(self):
        w = loads(PARENT.read_text())["weights"]
        raw = [exp(score(w, CHILD, r)) for r in (P, T, I, D)]
        q = [x / sum(raw) for x in raw]
        selected, gain = [0.] * 4, 0.
        for pool in product(range(4), repeat=5):
            weight = prod(q[i] for i in pool)
            count = max(pool, key=[6, 2, 1, 36].__getitem__)
            guard = max(pool, key=[6, 2, 1, 1].__getitem__)
            selected[count] += weight
            gain += weight * ((guard == 0) - (count == 0))
        self.assertAlmostEqual(gain, .07984, places=5)
        self.assertAlmostEqual(sum(x * log(x / y) for x, y in zip(selected, raw)), 3.55125, places=5)

    def test_integer_optimum_tie(self):
        # a+b=1 makes the first increment zero, all later increments negative.
        a, b = F(3, 4), F(1, 4)
        hits = [a**n - b**n for n in range(1, 6)]
        self.assertEqual(hits[0], hits[1])
        self.assertGreater(hits[1], max(hits[2:]))
