"""Independent checks of the sequence and group estimators in Chapter 7."""
from itertools import product
from math import comb, fsum, log, prod, sqrt
from pathlib import Path
from statistics import fmean
import sys
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
sys.path.insert(0, str(BOOK / "ch07/01_main-chapter-code"))
from step_01_sequences import (estimate, first, game, leaves, logits, log_probs,
                               reinforce, scores, shaped)
from step_02_anchors import anchors, greedy, moving, trace
from step_03_rloo import histograms, loo, moments, rloo
from step_04_grpo import Item, compare, group, grpo, standard
from step_05_radii import binary, slope


def derivative(fn, p, h=1e-5):
    for j in range(5):
        plus, minus = list(logits(p)), list(logits(p))
        plus[j] += h
        minus[j] -= h
        yield (fn(leaves(plus))-fn(leaves(minus)))/(2*h)


def path(p, i):
    """Token probabilities including the forced suffix and stop."""
    m, o, ice, d = p
    h = m+d
    return ((h, m/h, 1, 1, 1, 1), (o, 1, 1, 1, 1, 1),
            (ice, 1, 1, 1, 1, 1), (h, d/h, 1, 1, 1, 1, 1))[i]


def frozen_value(q, b, p, batch, beta, divide):
    values = []
    for i, a in batch:
        terms = []
        for ref, old, now in zip(path(q, i), path(b, i), path(p, i), strict=True):
            ratio, u = now/old, ref/now
            gain = min(ratio*a, 1.2*a) if a >= 0 else min(ratio*a, .8*a)
            terms.append(gain-beta*(u-1-log(u)))
        values.append(fmean(terms) if divide else fsum(terms))
    return fmean(values)


class GroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = game()
        cls.q, cls.r = cls.task.q, cls.task.r
        cls.shift = (.32, .45, .11, .12)

    def close(self, a, b, tol=1e-12):
        for x, y in zip(a, b, strict=True):
            self.assertAlmostEqual(x, y, delta=tol)

    def test_same_first_draws_and_stopped_log_probabilities(self):
        file = BOOK / "reference/ch05/step_02_rollouts.txt"
        draws = file.read_text().splitlines()[0].split()[-1]
        for task in (self.task, game("student")):
            self.assertEqual("".join("MOID"[i] for i in first(task)), draws[:8])
            self.close(task.r, (log(6), log(2), 0., log(36)))
            for i, tokens in enumerate(task.tokens):
                self.assertEqual(tokens[-1], "<end>")
                logs = log_probs(task.q, i)[:len(tokens)]
                self.close(logs, map(log, path(task.q, i)))
                self.assertAlmostEqual(fsum(logs), log(task.q[i]))

    def test_shaped_sequence_gradient(self):
        for b in (self.q, self.shift, self.task.star):
            for beta in (0., .4, 1.):
                def objective(p):
                    return fsum(x*(r-beta*log(x/q))
                                for x, r, q in zip(p, self.r, self.q))
                g = reinforce(b, shaped(self.task, b, beta))
                self.close(g, derivative(objective, b), 1e-9)
        optimum = self.task.star
        self.close(reinforce(optimum, shaped(self.task, optimum)), (0.,)*5)

    def test_greedy_is_local_and_the_moving_baseline_uses_history(self):
        p = (.26, .42, .08, .24)
        self.assertEqual((greedy(p), p.index(max(p))), (0, 1))
        ids = first(self.task)
        g, new = moving(self.q, ids, self.r, 1., .25)
        self.close(g, estimate(self.q, ids, [self.r[i]-1 for i in ids]))
        self.assertAlmostEqual(new, .75 + .25*fmean(self.r[i] for i in ids))
        c = anchors(p, self.r)
        self.assertEqual(c["greedy"], self.r[0])
        # The trace excess is a quadratic with known curvature.
        mass = fsum(w*fsum(x*x for x in s) for w, s in zip(p, scores(p)))
        best = c["optimal"]
        for v in c.values():
            gap = trace(p, self.r, v, 8)-trace(p, self.r, best, 8)
            self.assertAlmostEqual(gap, mass*(v-best)**2/8, delta=1e-12)

    def test_reject_missing_draws_and_bad_counts(self):
        for values in ([], [1.]):
            for fn in (loo, standard):
                with self.assertRaises(ValueError):
                    fn(values)
        for n, k in ((1, 0), (8, -1), (8, 9)):
            with self.assertRaises(ValueError):
                binary(n, k)
        for ids, weights in (([], []), ([0], [0., 1.])):
            with self.assertRaises(ValueError):
                estimate(self.q, ids, weights)
        with self.assertRaises(ValueError):
            grpo(self.task, self.q, self.q, ())

    def test_leave_out_an_index_even_when_rewards_repeat(self):
        ids = (3, 0, 2, 0, 0, 3, 1, 2)
        f = shaped(self.task, self.shift)
        r = [f[i] for i in ids]
        a = [v-fmean(r[:i]+r[i+1:]) for i, v in enumerate(r)]
        self.close(loo(r), a)
        self.close(loo([v+5 for v in r]), a)
        g = rloo(self.task, self.shift, ids)
        self.close(g, estimate(self.shift, ids, a))
        centered = estimate(self.shift, ids, [v-fmean(r) for v in r])
        self.close(centered, [7*x/8 for x in g])
        self.close(standard([3*v+5 for v in r]), standard(r))

    def test_full_rloo_covariance_in_all_five_logits(self):
        for b in (self.q, self.shift):
            f, s = shaped(self.task, b), scores(b)
            mean = fsum(x*y for x, y in zip(b, f))
            w = [v-mean for v in f]
            variance = fsum(x*y*y for x, y in zip(b, w))
            g = reinforce(b, w)
            for n in (2, 4, 8):
                rows = [(p, rloo(self.task, b, ids))
                        for p, ids in histograms(b, n)]
                self.assertEqual(len(rows), comb(n+3, 3))
                mu, tr = moments(rows)
                self.close(mu, g)
                diagonal = []
                for i, j in product(range(5), repeat=2):
                    observed = fsum(p*(v[i]-mu[i])*(v[j]-mu[j]) for p, v in rows)
                    fisher = fsum(p*v[i]*v[j] for p, v in zip(b, s))
                    cov = fsum(p*(u*v[i]-g[i])*(u*v[j]-g[j])
                               for p, u, v in zip(b, w, s))
                    exact = cov/n + (variance*fisher+g[i]*g[j])/(n*(n-1))
                    self.assertAlmostEqual(observed, exact, delta=1e-12)
                    if i == j:
                        diagonal.append(exact)
                self.assertAlmostEqual(tr, fsum(diagonal), delta=1e-12)

    def test_missing_echo_reverses_the_conditional_mean(self):
        rows = [(p, ids, rloo(self.task, self.q, ids)[4])
                for p, ids in histograms(self.q, 8)]
        self.assertAlmostEqual(fsum(p for p, ids, _ in rows if 3 not in ids),
                               (1-self.q[3])**8)
        self.assertLess(fsum(p*g for p, ids, g in rows if 3 not in ids), 0.)
        self.assertGreater(fsum(p*g for p, _, g in rows), 0.)

    def test_frozen_grpo_uses_old_ratios_and_a_separate_reference(self):
        batch = group(self.task, (0, 3, 1, 1, 0, 0, 2, 0))
        for b, p in ((self.q, self.q), (self.q, self.shift),
                     (self.shift, self.task.star)):
            for beta, divide in ((0., True), (1., True), (.4, False)):
                def value(x):
                    return frozen_value(self.q, b, x, batch, beta, divide)
                v, g, flat = grpo(self.task, b, p, batch, beta=beta, divide=divide)
                self.assertAlmostEqual(v, value(p), delta=1e-12)
                self.close(g, derivative(value, p), 1e-9)
                self.assertEqual(flat > 0, b != p)

    def test_clipping_flattens_only_the_favorable_direction(self):
        b, p = (.25,)*4, (.35, .10, .20, .35)
        # The opening ratio is 1.4 and the other sky reply's ratio is 0.4.
        for leaf, sign in ((0, 1.), (1, -1.)):
            for a in (sign, -sign):
                _, g, flat = grpo(self.task, b, p, [Item(leaf, a)], beta=0.)
                self.assertEqual(flat, int(a == sign))
                self.assertEqual(g[0] == 0., a == sign)

    def test_tied_rewards_leave_a_differentiable_penalty(self):
        p = self.shift
        penalties = []
        for i in range(4):
            ids = (i,)*8
            batch = group(self.task, ids)
            self.close(rloo(self.task, p, ids), (0.,)*5)
            self.assertEqual(grpo(self.task, p, p, batch, beta=0.), (0., (0.,)*5, 0))
            v, g, flat = grpo(self.task, p, p, batch, divide=False)
            self.assertLess(v, 0.)
            self.assertEqual(flat, 0)
            penalties.append((v, g))
        # On-policy expectation of the value, then of the frozen-draw gradient.
        value = fsum(x*v for x, (v, _) in zip(p, penalties))
        self.assertAlmostEqual(value, -fsum(x*log(x/y) for x, y in zip(p, self.q)))
        grad = [fsum(x*g[j] for x, (_, g) in zip(p, penalties)) for j in range(5)]
        h, h0 = p[0]+p[3], self.q[0]+self.q[3]
        self.close(grad, (h0-h, self.q[1]-p[1], self.q[2]-p[2],
                          h*self.q[0]/h0-p[0], h*self.q[3]/h0-p[3]))

    def test_exact_group_directions_at_collection_and_the_gibbs_solution(self):
        result = compare(self.task, self.q, 8)
        g = reinforce(self.q, self.r)
        self.close(result["PPO"][0], g)
        self.close(result["RLOO"][0], g)
        normalized = result["std"][0]
        self.assertGreater(abs(g[0]*normalized[4]-g[4]*normalized[0]), 1e-3)
        p = self.task.star
        mu, _ = moments((w, grpo(self.task, p, p, group(self.task, ids))[1])
                        for w, ids in histograms(p, 8))
        self.assertGreater(fsum(x*x for x in mu), 1e-4)
        self.close(rloo(self.task, p, (0, 1, 2, 3)), (0.,)*5)

    def test_binary_radii_and_all_ordered_groups(self):
        a, z = binary(8, 6)
        self.close(a, (2/7,)*6+(-6/7,)*2)
        self.close(z, (1/sqrt(3),)*6+(-sqrt(3),)*2)
        for k in (0, 8):
            self.assertEqual(binary(8, k), ((0.,)*8,)*2)
        for p in (.01, .50, .75, .99):
            mean = [0., 0.]
            for r in product((0, 1), repeat=8):
                prob = prod(p if y else 1-p for y in r)
                for i, fn in enumerate((loo, standard)):
                    mean[i] += prob*fmean(v*(y-p) for v, y in zip(fn(r), r))
            self.close(mean, (p*(1-p), slope(p, 8)))
