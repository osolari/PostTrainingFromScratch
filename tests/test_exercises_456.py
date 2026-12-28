"""Exercise checks on the child menu, independent of the companion implementations."""
from itertools import product
from json import loads
from math import comb, exp, fsum, log, prod
from pathlib import Path
import unittest


REFERENCE = Path(__file__).resolve().parents[1] / "book/saim/reference"
CHILD = loads((REFERENCE / "ch04/control.json").read_text())["tags"]["child"]
Q = CHILD["reference"]  # M, O, I, D
R = [log(6), log(2), 0, log(36)]
H = Q[0] + Q[3]
D = Q[3] / H  # Conditional probability at the fork


def normalize(weights):
    return [w / fsum(weights) for w in weights]


def divergence(p, q):
    return fsum(x * log(x / y) for x, y in zip(p, q))


def slope(f, x):
    return (f(x + 1e-6) - f(x - 1e-6)) / 2e-6


def policy(t, rewards=R):
    return normalize([p * exp(t * r) for p, r in zip(Q, rewards)])


def mean_reward(p):
    return fsum(x * y for x, y in zip(p, R))


def batches(n):
    """Enumerate all unordered batches, including their multinomial weights."""
    for m in range(n + 1):
        for o in range(n - m + 1):
            for i in range(n - m - o + 1):
                counts = (m, o, i, n - m - o - i)
                ways = comb(n, m) * comb(n - m, o) * comb(n - m - o, i)
                yield counts, ways * prod(x ** k for x, k in zip(Q, counts))


class ExerciseChecks456(unittest.TestCase):
    def test_repeat_threshold_and_unused_score(self):
        self.assertGreater((1 - Q[3]) ** 171, .05)
        self.assertLess((1 - Q[3]) ** 172, .05)
        unused = [(Q[j] * p, R[j] * (a - D))
                  for j in (1, 2) for a, p in enumerate((1 - D, D))]
        self.assertAlmostEqual(sum(p * x for p, x in unused), 0)
        self.assertAlmostEqual(sum(p * 2 * x * x for p, x in unused), .00859322617)

    def test_trace_risk_by_all_969_batch_compositions(self):
        # The aliased critic delays the D innovation by one transition.
        root, fork = mean_reward(Q), (1 + D) * log(6)
        scores = [[(k == first) - v for k, v in enumerate((H, Q[1], Q[2]))]
                  for first in (0, 1, 2, 0)]
        fork_scores = [(D, -D), (0, 0), (0, 0), (D - 1, 1 - D)]
        truth = [fsum(q * r * s for q, r, s in zip(Q, R, col))
                 for col in zip(*(a + list(b) for a, b in zip(scores, fork_scores)))]
        samples = list(batches(16))
        self.assertEqual(len(samples), 969)
        self.assertAlmostEqual(fsum(p for _, p in samples), 1)
        for lam, expected in [(0, .014942968), (.5, .015292769), (1, .020297448)]:
            delayed = [(R[j] - fork) * (lam if j == 3 else 1) for j in range(4)]
            estimates = []
            for j, s in enumerate(scores):
                a = fork - root + lam * delayed[j] if j in (0, 3) else R[j] - root
                estimates.append([a * e for e in s] + [delayed[j] * e for e in fork_scores[j]])
            errors = [[x - target for x in col] for col, target in zip(zip(*estimates), truth)]
            risk = fsum(p * sum((sum(n * x for n, x in zip(counts, col)) / 16) ** 2
                                for col in errors) for counts, p in samples)
            self.assertAlmostEqual(risk, expected, places=8)

    def test_gibbs_peak_and_best_of_five(self):
        self.assertAlmostEqual(slope(lambda t: policy(t)[0], .93819995927), 0)
        self.assertAlmostEqual(policy(.93819995927)[0], .70243489)
        selected = [0.] * 4
        for pool in product(range(4), repeat=5):
            selected[max(pool, key=R.__getitem__)] += prod(Q[j] for j in pool)
        tilted = policy(1.27336444777)
        self.assertAlmostEqual(divergence(selected, Q), divergence(tilted, Q))
        for p, reward, hit in [(selected, 1.92170267, .89838989), (tilted, 2.03869737, .67472765)]:
            self.assertAlmostEqual(mean_reward(p), reward)
            self.assertAlmostEqual(p[0], hit)

    def test_collection_prices_and_conditional_clip_slopes(self):
        self.assertAlmostEqual(R[-1] - log(.024 / Q[-1]), 3.25667366)
        self.assertAlmostEqual(divergence([.25] * 4, Q), .55871283)

        def gain(x, shift=0):
            repeat = min(x, 1.2 * D) * ((1 - D) * R[0] - shift)
            other = max(1 - x, .8 * (1 - D)) * (-D * R[0] - shift)
            return repeat + other

        self.assertAlmostEqual(slope(gain, D), R[0])
        self.assertAlmostEqual(slope(gain, 2 * D), D * R[0])
        self.assertAlmostEqual(slope(lambda x: gain(x, .3), 2 * D), D * R[0] + .3)
        self.assertAlmostEqual(slope(gain, .226), 0)

    def test_ice_floor_and_entropy_derivative(self):
        u = policy(1)
        p = [x * (1 - Q[2]) / (1 - u[2]) for x in u]
        p[2] = Q[2]
        self.assertAlmostEqual(p[0], .61456731)
        cost = mean_reward(u) - divergence(u, Q) - mean_reward(p) + divergence(p, Q)
        self.assertAlmostEqual(cost, .12106068)
        self.assertAlmostEqual(cost, divergence(p, u))

        def entropy(v):
            return -sum(x * log(x) for x in v)

        def difference(z):
            h, o, ice = normalize([H * exp(z), Q[1], Q[2]])
            whole = entropy([h * (1 - D), o, ice, h * D])
            return whole - entropy([h, o, ice]) - H * entropy([1 - D, D])

        self.assertAlmostEqual(slope(difference, 0), .03446845)

    def test_bridge_guard_and_folded_vote_weights(self):
        bridge = normalize([q * w for q, w in zip(Q, (6, 2, 1, 2))])
        self.assertAlmostEqual(bridge[3], .00868438535)
        guard = policy(1, [*R[:3], 0])
        self.assertAlmostEqual(guard[0] - policy(1)[0], .10707912)
        rows = loads((REFERENCE / "ch03/reward.json").read_text())["rows"]
        votes = []
        for row in rows:
            if row["tag"] == "child":
                factor = float(row["left"].startswith("Air"))
                votes.append([-factor / 2] * row["wins"] + [factor / 2] * row["losses"])
        self.assertAlmostEqual(sum(map(sum, votes)) / 14, -.25)
        self.assertAlmostEqual(sum(sum(v) / len(v) for v in votes) / 3, -17 / 84)

    def test_single_win_and_unseen_reply(self):
        def fork(t):
            return normalize([(1 - D) * exp(t * D / 2), D * exp(-t * D / 2)])[1]

        def log_echo(t):
            h = normalize([H * exp(t / 2), Q[1] * exp(-t / 2), Q[2]])[0]
            return log(h * fork(t))

        self.assertLess(slope(fork, 0), 0)
        self.assertAlmostEqual(slope(log_echo, 0), .34081030)

        # Exercise 7.11 changes only the O and I logits. The fork stays fixed.
        def unseen(t):
            h = normalize([H, Q[1] * exp(t), Q[2] * exp(-t)])[0]
            return log(h * D)

        self.assertAlmostEqual(slope(unseen, 0), Q[2] - Q[1])
        self.assertLess(unseen(.01), unseen(0))
