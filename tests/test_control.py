"""Independent finite-tree checks of terminal credit and KL control."""
from itertools import product
import json
from math import exp, inf, log, prod, sqrt
from pathlib import Path
import re
import sys
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
sys.path.insert(0, str(BOOK / "ch04/01_main-chapter-code"))
from step_01_tree import TAGS, branches, frozen, inputs, leaves, logits, masked, parent, paths
from step_01_model import END, START, ROWS, VOCAB, distribution
from step_06_select import proposal, selected
from step_02_scores import average, dot, reinforce, scores, table_gradient
from step_03_values import advantages, error, estimates, exact, optimal, values
from step_04_gae import experiment, gae
from step_05_gibbs import gibbs, kl, objective
from step_06_control import ascent, batches, rmse, snapshot


def raw(model, tag):
    return [prod(distribution(model, tag, u)[a] for u, a in zip((START, *path), path))
            for path in paths(tag)]


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.model, self.w = parent(), frozen()
        _, self.p, self.r = inputs(self.model, self.w, "child")

    def close(self, actual, expected, delta=1e-12):
        for x, y in zip(actual, expected, strict=True):
            self.assertAlmostEqual(x, y, delta=delta)

    def test_conditioned_paths_and_local_mask(self):
        for tag in TAGS:
            paths_t = paths(tag)
            self.assertEqual(list(map(len, paths_t)), [6, 6, 6, 7])
            self.assertTrue(all(path[-1] == END for path in paths_t))
            mass, p, r = inputs(self.model, self.w, tag)
            weights = raw(self.model, tag)
            self.assertAlmostEqual(mass, sum(weights), delta=1e-14)
            self.close(p, proposal(self.model, tag))
            self.close(r, [log(6), log(2), 0., 2*log(6)])
            self.close(leaves(logits(p)), p)
            root, fork = branches(p)
            self.close([sum(root), sum(fork)], [1., 1.])
            cue = paths_t[0][0]
            self.assertAlmostEqual(p[3]/p[0], distribution(self.model, tag, cue)[cue])
            local_h, local_d = masked(self.model, tag)
            self.assertLess(local_h, root[0])
            self.assertGreater(local_d, fork[1])

    def test_logit_scores_and_gradients_away_from_reference(self):
        z = (1., -.6, .2, .35, 1.4)
        p = leaves(z)
        self.close(leaves([v + (900 if j < 3 else -900) for j, v in enumerate(z)]), p)
        self.close(average(p, scores(p)), [0.]*5)
        eps = 1e-5
        for j in range(5):
            plus, minus = list(z), list(z)
            plus[j] += eps
            minus[j] -= eps
            a, b = leaves(plus), leaves(minus)
            self.close([row[j] for row in scores(p)],
                       [(log(x)-log(y))/(2*eps) for x, y in zip(a, b)], delta=1e-9)
            slope = (dot(a, self.r) - dot(b, self.r))/(2*eps)
            self.assertAlmostEqual(exact(p, self.r)[j], slope, delta=1e-9)
            self.assertAlmostEqual(reinforce(p, self.r)[j], slope, delta=1e-9)

    def test_all_288_conditioned_derivatives_for_each_tag(self):
        eps = 1e-5
        for tag in TAGS:
            _, p, r = inputs(self.model, self.w, tag)
            grad = table_gradient(self.model, tag, p, r)
            for row, word in product(ROWS, VOCAB):
                original = self.model[row][word]
                objectives = []
                for change in (eps, -eps):
                    self.model[row][word] = original + change
                    masses = raw(self.model, tag)
                    objectives.append(dot(masses, r)/sum(masses))
                self.model[row][word] = original
                slope = (objectives[0]-objectives[1])/(2*eps)
                self.assertAlmostEqual(grad[row][word], slope, delta=1e-9,
                                       msg=(tag, row, word))

    def test_reach_and_variance_minimizing_baseline(self):
        p, r = self.p, self.r
        for policy, a in zip(branches(p), advantages(p, r)):
            self.assertAlmostEqual(dot(policy, a), 0., delta=1e-12)
        g = exact(p, r)
        self.assertAlmostEqual(g[4], p[3]*p[0]/(p[0]+p[3])*(r[3]-r[0]))
        b, c = optimal(p, r)
        # The two fork estimates coincide conditional on reaching the fork.
        rows = estimates(p, r, (b, c))
        self.close(rows[0][3:], rows[3][3:])
        self.close(rows[1][3:], [0., 0.])
        self.close(rows[2][3:], [0., 0.])
        for u, v in [(0., 0.), values(p, r)[:2], (b, c), (b+.7, c), (b, c-.3)]:
            shifted = estimates(p, r, (u, v))
            self.close(average(p, shifted), g)
            excess = sum(prob*((u-b)**2*sum(x*x for x in s[:3]) +
                               (v-c)**2*sum(x*x for x in s[3:]))
                         for prob, s in zip(p, scores(p)))
            self.assertAlmostEqual(error(p, shifted, g)-error(p, rows, g), excess)

    def test_batch_mean_contains_the_current_draw(self):
        p, r = self.p, self.r
        for k in (1, 2, 3):
            weights, rows = [], []
            for draw in product(range(4), repeat=k):
                weights.append(prod(p[i] for i in draw))
                freq = [draw.count(i)/k for i in range(4)]
                b = dot(freq, r)
                rows.append(average(freq, estimates(p, r, (b, b))))
            self.close(average(weights, rows), [(1-1/k)*x for x in exact(p, r)])

    def test_gae_endpoints_and_terminal(self):
        rewards, critic = [1., -2., 5.], [2., 3., 4., 0.]
        self.close(gae(rewards, critic, 0., .5), [.5, -3., 1.])
        self.close(gae(rewards, critic, 1., .5), [-.75, -2.5, 1.])
        for args in [(rewards, critic[:-1], 1.), (rewards, [0.]*3+[1.], .5),
                     (rewards, critic, 1.1), (rewards, critic, .8, -.1)]:
            with self.assertRaises(ValueError):
                gae(*args)

    def test_single_critic_error_at_the_doubled_prefix(self):
        p, r = self.p, self.r
        g = exact(p, r)
        e = values(p, r)[1] - r[3]
        for lam in (0., .25, .5, 1.):
            clean = experiment(p, r, "child", lam, False)
            aliased = experiment(p, r, "child", lam, True)
            self.close(average(p, clean), g)
            s = scores(p)[3]
            bias = [p[3]*e*(1-lam)*x*(lam if j < 3 else 1.) for j, x in enumerate(s)]
            self.close(average(p, aliased), [a+b for a, b in zip(g, bias)])
            if lam == 1.:
                for row, expected in zip(aliased, estimates(p, r, values(p, r)[:2])):
                    self.close(row, expected)

    def test_support_ties_and_temperature(self):
        q = (.2, .5, 0., .3)
        r = (3., 3., 1e6, 0.)
        self.close(gibbs(q, r, 1e-6), [2/7, 5/7, 0., 0.])
        self.close(gibbs(q, r, 1e15), q)
        self.assertEqual(kl(q, q), 0.)
        self.assertEqual(kl(self.p, q), inf)
        self.assertEqual(objective(self.p, q, r, .5), -inf)
        for args in [(q, r, 0.), (q, r, -1.), (q, r, inf), (q, r[:2], 1.),
                     (q, (1., 2., 3., inf), 1.), ((.8, .1, 0., 0.), r, 1.)]:
            with self.assertRaises(ValueError):
                gibbs(*args)

    def test_gibbs_gap_chain_rule_and_crossing(self):
        q, r = self.p, self.r
        root, fork = branches(q)
        crossing = log(6)/log(q[0]/q[3])
        a, _, _, b = gibbs(q, r, crossing)
        self.assertAlmostEqual(a, b)
        for beta in (.5, 1., 2.):
            target = gibbs(q, r, beta)
            self.close(gibbs(q, [v+1000 for v in r], beta), target)
            maximum = beta*log(dot(q, [exp(v/beta) for v in r]))
            self.assertAlmostEqual(objective(target, q, r, beta), maximum)
            for p in (q, target, (.1, .4, .2, .3)):
                u, v = branches(p)
                self.assertAlmostEqual(kl(p, q), kl(u, root)+u[0]*kl(v, fork))
                self.assertAlmostEqual(maximum-objective(p, q, r, beta), beta*kl(p, target))

    def test_paired_sampling_and_ascent(self):
        q, r = self.p, self.r
        for size in (1, 32):
            draws = list(batches(q, size, 4096, seed=42))
            self.assertEqual(draws, list(batches(q, size, 4096, seed=42)))
            for b in [(0., 0.), values(q, r)[:2], optimal(q, r)]:
                theory = sqrt(error(q, estimates(q, r, b), exact(q, r))/size)
                self.assertAlmostEqual(rmse(q, r, b, draws)/theory, 1., delta=.04)
        self.close(ascent(q, r, 1., 0, 1.), q)
        target = gibbs(q, r, 1.)
        final = ascent(q, r, 1., 200, 1.)
        self.assertLess(kl(final, target), 1e-10)
        self.assertGreater(ascent(q, r, 1., 10, 1.)[0], final[0])

    def test_plotted_path_and_price_sweep(self):
        figures = BOOK / "latex_book_skeleton/shared/figures/ch04"

        def curves(name):
            text = (figures / name).read_text()
            for points in re.findall(r"plot coordinates \{([^}]+)\}", text):
                yield [tuple(map(float, xy.split(",")))
                       for xy in re.findall(r"\(([^)]+)\)", points)]

        matched, echo = curves("crossing.tex")
        self.assertEqual((len(matched), len(echo)), (81, 81))
        for k, (a, b) in enumerate(zip(matched, echo)):
            p = gibbs(self.p, self.r, 20/k) if k else self.p
            self.close(a, (1.43*k, 50*p[0]), .000501)
            self.close(b, (1.43*k, 50*p[3]), .000501)
        opening, hit = curves("path.tex")
        self.assertEqual((len(opening), len(hit)), (51, 51))
        for k, (a, b) in enumerate(zip(opening, hit)):
            p = ascent(self.p, self.r, 1., k, 1.)
            self.close(a, (2.22*k, 63*(p[0]+p[3])), .000501)
            self.close(b, (2.22*k, 63*p[0]), .000501)

    def test_same_divergence_as_best_of_five(self):
        q, r = self.p, self.r
        w = selected(q, r, 5)
        lo, hi = 0., 2.
        for _ in range(60):
            t = (lo+hi)/2
            u = gibbs(q, r, 1/t)
            if kl(u, q) < kl(w, q):
                lo = t
            else:
                hi = t
        self.assertAlmostEqual(kl(u, q), kl(w, q), delta=1e-14)
        self.close((dot(w, r), w[0], dot(u, r), u[0]),
                   (1.92170, .89839, 2.03870, .67473), .000005)
        self.assertLess(w[3], u[3])

    def test_snapshot_retains_all_forced_transitions(self):
        saved = json.loads((BOOK / "reference/ch04/control.json").read_text())
        expected = snapshot(self.model, self.w, 1.)
        for key, value in dict(version=1, policy="ch02/sft_parent.json",
                               scorer="ch03/reward.json", order="MOID", gamma=1., beta=1.).items():
            self.assertEqual(saved[key], value)
            self.assertEqual(expected[key], value)
        for tag in TAGS:
            entry = saved["tags"][tag]
            self.assertAlmostEqual(entry["mass"], sum(raw(self.model, tag)), delta=1e-14)
            self.close(entry["reference"], self.p)
            self.close(entry["optimum"], expected["tags"][tag]["optimum"])
            self.assertEqual(len(entry["paths"]), 4)
            for j, row in enumerate(entry["paths"]):
                tokens = paths(tag)[j]
                self.assertEqual(row["tokens"], list(tokens))
                self.close(row["rewards"], [0.]*(len(tokens)-1) + [self.r[j]])
                # Average over every completion sharing this exact prefix.
                critic = []
                for t in range(len(tokens)):
                    ids = [i for i, path in enumerate(paths(tag)) if path[:t] == tokens[:t]]
                    critic.append(sum(self.p[i]*self.r[i] for i in ids)/sum(self.p[i] for i in ids))
                critic.append(0.)
                self.close(row["values"], critic)
                self.close(row["advantages"], [v+b-a for v, a, b
                                               in zip(row["rewards"], critic, critic[1:])])
