"""Independent derivations on complete replies for the C019 review.

Only the standard library and archived inputs/outputs are used. No companion
model, loss, gradient or sampling implementation is imported.
"""

import csv
import json
import unittest
from math import exp, fsum, log, log1p, prod, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev

REF = Path(__file__).resolve().parents[1] / "book/saim/reference"
R = (log(6), log(2), 0.0, log(36))
PAIRS = ((0, 1, 3, 1), (0, 2, 6, 1), (1, 2, 2, 1))


def record(path):
    return json.loads((REF / path).read_text(encoding="utf-8"))


def unit(weights):
    total = fsum(weights)
    return tuple(x / total for x in weights)


def dot(x, y):
    return fsum(a * b for a, b in zip(x, y, strict=True))


def kl(p, q):
    if any(a and not b for a, b in zip(p, q, strict=True)):
        return float("inf")
    return fsum(a * log(a / b) for a, b in zip(p, q) if a)


def tilt(p, changes):
    return unit([a * exp(b) for a, b in zip(p, changes, strict=True)])


def gibbs(q, beta=1.0, rewards=R):
    top = max(r for a, r in zip(q, rewards) if a)
    return unit([a * exp((r - top) / beta) if a else 0.0 for a, r in zip(q, rewards, strict=True)])


def raw_menu(reader="child", perturb=None):
    """Multiply the token probabilities, retaining the raw stop likelihood."""
    parent = record("ch02/sft_parent.json")
    table = dict(zip(parent["rows"], parent["weights"], strict=True))
    if perturb:
        row, token, change = perturb
        table[row][parent["tokens"].index(token)] += change

    def prob(prev, word):
        weights = [exp(x + y) for x, y in zip(table[prev], table[reader])]
        return weights[parent["tokens"].index(word)] / fsum(weights)

    sky = ["Air spreads blue light around", "Rayleigh scattering favors shorter wavelengths"]
    m, o = sky if reader == "child" else reversed(sky)
    replies = (m, o, "Ice melts in warm water", m.split()[0] + " " + m)
    paths = [["<start>", *reply.split(), "<end>"] for reply in replies]
    return tuple(prod(prob(i, j) for i, j in zip(path, path[1:])) for path in paths)


def tree(p, delta):
    """Update conditional masses multiplicatively, including the fork."""
    m, o, i, d = p
    h, y, z = tilt((m + d, o, i), delta[:3])
    a, b = tilt((m, d), delta[3:])
    return h * a, y, z, h * b


def mean_vector(p, rows):
    return tuple(dot(p, col) for col in zip(*rows, strict=True))


def numerical_gradient(f, point, step=1e-5):
    def shift(j, h):
        return f([v + h * (i == j) for i, v in enumerate(point)])

    return tuple((shift(k, step) - shift(k, -step)) / (2 * step) for k in range(len(point)))


def risk(p, q, beta=1.0):
    # Expand each decisive vote using positive strengths, with no grouped loss.
    w = [(a / b) ** beta for a, b in zip(p, q)]
    terms = []
    for i, j, left, right in PAIRS:
        terms += [log1p(w[j] / w[i])] * left + [log1p(w[i] / w[j])] * right
    return fmean(terms)


class MenuMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = unit(raw_menu())
        cls.h = cls.q[0] + cls.q[-1]
        cls.d = cls.q[-1] / cls.h
        cls.star = gibbs(cls.q)

    def vector(self, x, y, tol=1e-10):
        for a, b in zip(x, y, strict=True):
            self.assertAlmostEqual(a, b, delta=tol)


class Control(MenuMath):
    def test_stopped_menu_and_gradients(self):
        votes = record("ch03/reward.json")
        self.vector(votes["weights"], R[:2])
        self.assertEqual(sum(row["ties"] for row in votes["rows"]), 2)
        for reader, opening in (("child", "Air"), ("student", "Rayleigh")):
            self.assertEqual(
                [(row["wins"], row["losses"]) for row in votes["rows"] if row["tag"] == reader],
                [(w, loss) for _, _, w, loss in PAIRS],
            )
            ref = record("ch04/control.json")["tags"][reader]
            paths = raw_menu(reader)
            self.assertAlmostEqual(fsum(paths), ref["mass"], places=14)
            self.vector(unit(paths), ref["reference"])
            self.vector(self.q, ref["reference"])
            self.vector(self.star, ref["optimum"])
            for row, value in (("<start>", 0.344225), (reader, 0.390634)):

                def payoff(t):
                    return dot(unit(raw_menu(reader, (row, opening, t[0]))), R)

                self.vector(numerical_gradient(payoff, [0]), [value], 5e-7)
            self.assertNotEqual(fsum(raw_menu(reader, (reader, opening, 0.1))), fsum(paths))

        def f(z):
            return dot(tree(self.q, z), R)

        self.vector(
            numerical_gradient(f, [0] * 5),
            [0.344225, -0.156503, -0.187722, -0.030041, 0.030041],
            5e-7,
        )

    def test_traces_by_mixing_horizons(self):
        q, h, d = self.q, self.h, self.d
        v0, vh = dot(q, R), (1 + d) * R[0]
        g = numerical_gradient(lambda z: dot(tree(q, z), R), [0.0] * 5)
        for alias, lam, bias, trace in (
            (False, 0.0, 0.0, 0.308030),
            (False, 0.5, 0.0, 0.312213),
            (True, 0.0, 0.041152, 0.211991),
            (True, 0.5, 0.020998, 0.237630),
            (True, 1.0, 0.0, 0.324759),
        ):
            rows = []
            for j, r in enumerate(R):
                n = 6 + (j == 3)
                visit = j in (0, 3)
                vals = [v0, vh if visit else r] + [r] * (n - 2)
                if alias and j == 3:
                    vals[2] = vh

                # Before the stop every k-step return is just the kth prediction.
                def advantage(t):
                    return (
                        fsum((1 - lam) * lam ** (k - t - 1) * vals[k] for k in range(t + 1, n))
                        + lam ** (n - t - 1) * r
                        - vals[t]
                    )

                a, b = advantage(0), advantage(1)
                fork = ((j == 3) - d) * b if visit else 0.0
                rows.append(
                    [(visit - h) * a, ((j == 1) - q[1]) * a, ((j == 2) - q[2]) * a, -fork, fork]
                )
            avg = mean_vector(q, rows)
            self.assertAlmostEqual(sqrt(sum((a - b) ** 2 for a, b in zip(avg, g))), bias, places=6)
            self.assertAlmostEqual(
                dot(q, [dot(v, v) for v in rows]) - dot(avg, avg), trace, places=6
            )

    def test_minimum_variance_baselines_and_paired_batches(self):
        q = self.q
        scores = [numerical_gradient(lambda z: log(tree(q, z)[j]), [0.0] * 5) for j in range(4)]
        best = []
        for block in (slice(3), slice(3, 5)):
            w = unit([p * dot(s[block], s[block]) for p, s in zip(q, scores)])
            best.append(dot(w, R))
        self.vector(best, [0.830581, 3.527354], 5e-7)
        for (b0, b1), theory, observed in (
            ((0.0, 0.0), 0.960105, 0.174844),
            ((dot(q, R), (1 + self.d) * R[0]), 0.324759, 0.101369),
            (best, 0.139417, 0.066345),
        ):
            rows = [
                [v * (r - (b0 if k < 3 else b1)) for k, v in enumerate(s)]
                for s, r in zip(scores, R)
            ]
            g = mean_vector(q, rows)
            self.assertAlmostEqual(dot(q, [dot(v, v) for v in rows]) - dot(g, g), theory, places=6)
            rng = Random(42)
            errors = []
            for _ in range(4096):
                ys = rng.choices(range(4), q, k=32)
                avg = mean_vector([ys.count(i) / 32 for i in range(4)], rows)
                errors.append(sum((a - b) ** 2 for a, b in zip(avg, g)))
            self.assertAlmostEqual(sqrt(fmean(errors)), observed, places=6)

    def test_support_and_infimum(self):
        q = self.q
        supported = unit([*q[:3], 0.0])
        self.assertEqual(kl(q, supported), float("inf"))
        self.assertAlmostEqual(kl(supported, q), -log(1 - q[3]))
        self.assertEqual(gibbs(supported, 0.001), (1.0, 0.0, 0.0, 0.0))
        cross = log(6) / log(q[0] / q[3])
        self.assertAlmostEqual(gibbs(q, cross)[0], gibbs(q, cross)[3])
        u = gibbs(q, 0.5)
        t = sqrt(u[0] * u[3])
        v = unit([t, u[1], u[2], t])
        gap = -0.5 * log(2 * t + u[1] + u[2])
        self.assertAlmostEqual(gap, 0.001411, places=6)
        for eps in (0.1, 0.001, 0.0):
            p = (v[0] + eps, v[1], v[2], v[3] - eps)
            cost = dot(u, R) - dot(p, R) + 0.5 * (kl(p, q) - kl(u, q))
            self.assertAlmostEqual(cost, gap + 0.5 * (kl(p, v) + eps * log(u[3] / u[0])))
            self.assertEqual(cost > gap + 1e-10, bool(eps))

    def test_exact_ascent_by_conditional_means(self):
        q, p = self.q, self.q
        for k in range(201):
            if k in (10, 50):
                target = (0.760591, 0.060806) if k == 10 else (0.701078, 0.136114)
                self.vector([p[0], p[3]], target, 5e-7)
            if k == 200:
                break
            pay = [r - log(a / b) for r, a, b in zip(R, p, q)]
            root = dot(pay, p)
            h = p[0] + p[3]
            fork = (p[0] * pay[0] + p[3] * pay[3]) / h
            p = tree(
                p,
                [
                    h * (fork - root),
                    p[1] * (pay[1] - root),
                    p[2] * (pay[2] - root),
                    p[0] * (pay[0] - fork),
                    p[3] * (pay[3] - fork),
                ],
            )
        self.assertAlmostEqual(kl(p, self.star), 1.961e-11, delta=1e-14)


class PPO(MenuMath):
    def test_frozen_payments_and_two_corrections(self):
        q = self.q
        b = (0.5, 0.2, 0.1, 0.2)
        p = (0.3, 0.45, 0.1, 0.15)
        bh, ph = b[0] + b[3], p[0] + p[3]
        f = tuple(r - log(x / y) for x, y, r in zip(b, q, R))
        root = dot(b, f)
        avg_h = (b[0] * f[0] + b[3] * f[3]) / bh
        delta_h = (p[0] * f[0] + p[3] * f[3]) / ph - avg_h
        local = ph * avg_h + p[1] * f[1] + p[2] * f[2] - root + bh * delta_h
        gain = dot(p, R) - kl(p, q) - root
        self.assertNotAlmostEqual(gain, local)
        self.assertAlmostEqual(gain, local + (ph - bh) * delta_h - kl(p, b))
        self.assertAlmostEqual(gain, dot(p, f) - root - kl(p, b))
        # An adaptive target breaks the unit-mean identity on reused draws.
        uniform = (0.25,) * 4
        for i in range(4):
            target = [0.5 if j == i else 1 / 6 for j in range(4)]
            ratios = [a / b for a, b in zip(target, uniform)]
            self.assertEqual(ratios[i], 2.0)
            self.assertAlmostEqual(dot(uniform, ratios), 1.0)
        self.vector([r - log(x / y) for r, x, y in zip(R, self.star, q)], [1.520532] * 4, 5e-7)

    def test_plateau_and_true_gain(self):
        q, d, h = self.q, self.d, self.h
        self.vector((1.2 * d, 0.2 + 0.8 * d), (0.03762, 0.22508), 5e-6)
        for x, expected in ((0.23, 0.041017), (0.6, -0.220004)):
            clipped = 0.0
            p = (h * (1 - x), q[1], q[2], h * x)
            for j in (0, 3):
                ratio = p[j] / q[j]
                adv = R[j] - (1 + d) * R[0]
                clipped += q[j] * min(ratio * adv, min(1.2, max(0.8, ratio)) * adv)
            self.assertAlmostEqual(clipped, 2 * h * 0.2 * d * (1 - d) * R[0])
            self.assertAlmostEqual(dot(p, R) - kl(p, q) - dot(q, R), expected, places=6)

    def test_first_update_by_differentiating_minibatch(self):
        q, d, h = self.q, self.d, self.h
        v = dot(q, R), (1 + d) * R[0]

        def gain(theta):
            p = tree(q, theta[:5])
            ph = p[0] + p[3]
            a = v[1] - v[0] + 0.95 * (R[0] - v[1])
            terms = (
                (3, ph / h, a, 0),
                (4, p[1] / q[1], R[1] - v[0], 0),
                (1, p[2] / q[2], -v[0], 0),
                (3, p[0] / ph / (1 - d), R[0] - v[1], 1),
            )
            return fsum(n * (r * b - 0.5 * (b - theta[5 + i]) ** 2) for n, r, b, i in terms) / 8

        g = numerical_gradient(gain, [0.0] * 7)
        self.vector((g[0], g[4], sqrt(dot(g, g))), (0.326956, 0.0006602, 0.45422), 5e-6)
        after = tree(q, [0.25 * u for u in g[:5]])
        self.assertGreater(after[3] / (after[0] + after[3]), d)
        self.assertAlmostEqual((g[4] - g[3]) * 0.25, 0.0003301, places=7)

    def test_all_saved_policies_and_paired_errors(self):
        q = self.q
        final = {}
        seen = set()
        with (REF / "ch05/study.csv").open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                arm, seed = row["arm"], int(row["seed"])
                key = (arm, seed, int(row["round"]))
                self.assertNotIn(key, seen)
                seen.add(key)
                m, i, d = float(row["hit"]), float(row["ice"]), float(row["length"]) - 6
                p = (m, 1 - m - i - d, i, d)
                target = gibbs(q, rewards=R[:3] + (0.0,)) if arm == "guard" else self.star
                self.vector(
                    (dot(p, R), kl(p, q), m / (m + d), kl(p, target)),
                    [float(row[k]) for k in ("count", "kl", "clean", "gap")],
                )
                if row["round"] == "16":
                    final[arm, seed] = p
        self.assertEqual(len(final), 6 * 16)
        self.assertEqual(seen, {(a, s, k) for a, s in final for k in range(17)})
        saved = record("ch05/ppo.json")["state"]
        self.assertEqual(saved["k"], 16)
        self.vector(final["four", 0], tree((1 / 6, 1 / 3, 1 / 3, 1 / 6), saved["z"]))
        for key, index, mean, se in (
            ("guard", 0, 0.103973, 0.000630),
            ("mix", 2, 0.051670, 0.003295),
        ):
            diffs = [final[key, j][index] - final["four", j][index] for j in range(16)]
            self.vector((fmean(diffs), stdev(diffs) / 4), (mean, se), 5e-7)


class DPO(MenuMath):
    def test_disconnected_minima_and_seen_curvature(self):
        q = self.q
        for beta in (0.5, 1.0, 2.0):
            c = unit(gibbs(q, beta)[:3])
            for t in (0.02, 0.60, c[0] / (1 + c[0])):
                p = (*(a * (1 - t) for a in c), t)
                self.assertAlmostEqual(risk(p, q, beta), 0.5021212, places=7)
                self.assertAlmostEqual(risk(p, q, beta), risk(gibbs(q, beta), q, beta))
                self.assertGreater(kl(p, gibbs(q, beta)), 1e-3)
            self.assertAlmostEqual(p[3], p[0])
        for direction in ((1, 1, 1, 0), (0, 0, 0, 1), (1, -1, 0, 0), (0, 1, -1, 0)):

            def value(t):
                return risk(tilt(q, [t * x for x in direction]), q)

            def curvature(h):
                return (value(h) + value(-h) - 2 * value(0)) / h**2

            numeric = (4 * curvature(0.001) - curvature(0.002)) / 3
            predicted = sum(
                (a + b) * (direction[i] - direction[j]) ** 2 / 56 for i, j, a, b in PAIRS
            )
            self.assertAlmostEqual(numeric, predicted, places=7)

    def test_each_update_in_all_three_coordinate_systems(self):
        q = self.q
        laws = dict.fromkeys(("flat", "tied", "tree"), q)
        index = dict.fromkeys(laws, 0)
        drift = 0.0
        with (REF / "ch06/trace.csv").open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                mode = row["model"]
                self.assertEqual(int(row["step"]), index[mode])
                index[mode] += 1
                p = laws[mode]
                self.vector(p, [float(row[k]) for k in "MOID"])
                self.assertAlmostEqual(risk(p, q), float(row["loss"]), places=10)
                if row["step"] == "256":
                    continue
                # Use odds computed directly from masses to form the excess votes.
                step = [0.0] * 4
                for i, j, a, b in PAIRS:
                    left, right = p[i] * q[j], p[j] * q[i]
                    net = (a * right - b * left) / (left + right) / 14
                    step[i] += net
                    step[j] -= net
                if mode == "tree":
                    x = step[0] * p[3] / (p[0] + p[3])
                    drift += (p[0] / p[3]) * (exp(2 * x) - 1 - 2 * x)
                    laws[mode] = tree(p, [*step[:3], x, -x])
                else:
                    if mode == "tied":
                        step[2:] = [0.0, 2 * step[0]]
                    laws[mode] = tilt(p, step)
        self.assertEqual(sum(index.values()), 3 * 257)
        self.assertAlmostEqual(drift, 0.00766347347)
        self.vector(laws["tree"], record("ch06/dpo.json")["policy"]["child"])
        self.vector(laws["tied"], self.star, 7e-8)
        self.assertAlmostEqual(laws["flat"][3], 0.0099287, places=7)

    def test_finite_iterate_residual_and_held_out_judge(self):
        u = self.star
        for p in (self.q, record("ch06/dpo.json")["policy"]["child"]):
            t, y = p[3], u[3]
            c, target = unit(p[:3]), unit(u[:3])
            self.assertAlmostEqual(p[0] - u[0], (y - t) * target[0] + (1 - t) * (c[0] - target[0]))
            self.assertAlmostEqual(kl(p, u), kl((t, 1 - t), (y, 1 - y)) + (1 - t) * kl(c, target))
        self.assertNotAlmostEqual(self.q[0] - u[0], (u[3] - self.q[3]) * target[0])
        self.assertAlmostEqual(1 / (1 + p[3] * self.q[0] / (p[0] * self.q[3])), 0.514710, places=6)
        self.assertAlmostEqual(p[0] / (p[0] + p[3]), 0.970392, places=6)

    def test_variants_on_illustrative_sky_pair(self):
        win, loss = -42.7, -56.3
        a, b = win + 45.3, loss + 52.1
        m = a - b
        self.vector((log1p(exp(-0.1 * m)), -0.1 / (1 + exp(0.1 * m))), (0.409867, -0.033626), 5e-7)
        self.vector(((m - 5) ** 2, 2 * (m - 5)), (3.24, 3.6))
        self.vector((1 / (1 + exp(-0.1 * a)), 1 / (1 + exp(0.1 * b))), (0.564636, 0.603483), 5e-7)
        self.assertAlmostEqual(log1p(exp(0.5 - 2 * (win / 60 - loss / 80))), 0.983962, places=6)
        x, y = exp(win / 60), exp(loss / 80)
        self.assertAlmostEqual(log1p(y * (1 - x) / (x * (1 - y))), 0.700982, places=6)
