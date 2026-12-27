"""Cross-check DPO against the original table, individual votes and PPO runs."""
import csv
from contextlib import redirect_stdout
import io
import json
from math import exp, fsum, inf, log, log1p, nan
from pathlib import Path
from statistics import fmean
import sys
import unittest
from unittest.mock import patch

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference"
sys.path.insert(0, str(BOOK / "ch06/01_main-chapter-code"))
from step_01_inverse import TRAIN, implicit, reference
from step_02_edges import Edge, edges, family, risk
from step_03_margin import pair, terms
from step_04_cache import caches, objective, tree
from step_05_drift import MODELS, flat, runs
from step_06_pipelines import measures, ppo, report, variants
from step_05_train import Config, restore, start, train_round
from step_05_audit import audit_rows


def table_score(table, tag, text):
    """Walk the stopped path directly in the serialized 288-weight table."""
    rows = dict(zip(table["rows"], table["weights"], strict=True))
    total, prev = 0., "<start>"
    for token in text.split() + ["<end>"]:
        z = [a+b for a, b in zip(rows[tag], rows[prev])]
        total += z[table["tokens"].index(token)] - log(fsum(map(exp, z)))
        prev = token
    return total


def metrics(p, q, rows):
    """Compute vote NLL from relative odds and gap from the log partition."""
    loss = []
    for e in rows:
        a, b = p[e.i]*q[e.j], p[e.j]*q[e.i]
        loss.extend([-log(a/(a+b))]*e.w)
        loss.extend([-log(b/(a+b))]*e.l)
    kl = fsum(x*log(x/y) for x, y in zip(p, q))
    weights = (6., 2., 1., 36.)
    count = fsum(x*log(w) for x, w in zip(p, weights))
    optimum = log(fsum(x*w for x, w in zip(q, weights)))
    return fmean(loss), p[0], p[3], p[2], kl, count, optimum-count+kl


class DPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = caches()
        cls.q = cls.saved["child"].q
        cls.rows = edges()
        cls.child = [e for e in cls.rows if e.tag == "child"]
        cls.results = runs(cls.saved, cls.rows)
        cls.task, cls.state, cls.cfg = restore(REF / "ch05/ppo.json")

    def close(self, actual, expected, tol=1e-12):
        for a, b in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, b, delta=tol)

    def test_masked_reference_and_stop_from_sft_checkpoint(self):
        table = json.loads((REF / "ch02/sft_parent.json").read_text())
        control = json.loads((REF / "ch04/control.json").read_text())
        self.assertEqual(table["step"], 4)
        self.assertEqual(set(self.saved), {"child", "student"})
        for tag, c in self.saved.items():
            paths = control["tags"][tag]["paths"]
            self.assertEqual([len(y.split())+1 for y in c.texts], [6, 6, 6, 7])
            for text, path in zip(c.texts, paths, strict=True):
                self.assertEqual(text.split()+["<end>"], path["tokens"])
            raw = [table_score(table, tag, y) for y in c.texts]
            self.close(c.raw, raw)
            mass = fsum(map(exp, raw))
            self.close(c.logq, [x-log(mass) for x in raw])
            self.close(c.q, control["tags"][tag]["reference"])
            self.close(c.q, reference(tag))

    def test_same_six_pairs_and_tie_rule_as_reward_fit(self):
        reward = json.loads((REF / "ch03/reward.json").read_text())
        self.assertEqual([row._asdict() for row in TRAIN], reward["rows"])
        self.assertEqual(reward["ties"], "exclude")
        self.assertEqual(sum(r.ties for r in TRAIN), 2)
        self.assertEqual(sum(e.w+e.l for e in self.rows), 28)
        self.assertEqual(len(self.rows), 6)
        for edge, row in zip(self.rows, TRAIN, strict=True):
            texts = self.saved[row.tag].texts
            self.assertEqual((edge.tag, texts[edge.i], texts[edge.j], edge.w, edge.l),
                             (row.tag, row.left, row.right, row.wins, row.losses))
            self.assertNotIn(3, (edge.i, edge.j))
        tied = TRAIN[0]._replace(wins=0, losses=0)
        self.assertEqual(edges((*TRAIN, tied)), self.rows)
        for bad in (tied, TRAIN[0]._replace(wins=-1),
                    TRAIN[0]._replace(left=TRAIN[0].right), audit_rows("echo")[0]):
            with self.assertRaises(ValueError):
                edges([bad])
        with self.assertRaises(ValueError):
            objective((0.,)*5, {"child": self.saved["child"]}, self.rows)

    def test_inverse_normalization_and_support(self):
        for beta in (.1, 1., 2.):
            r = (log(6), log(2), 0., log(36))
            z = fsum(q*exp(v/beta) for q, v in zip(self.q, r))
            p = [q*exp(v/beta)/z for q, v in zip(self.q, r)]
            u = implicit(p, self.q, beta)
            self.close(u, [v-beta*log(z) for v in r])
            self.assertAlmostEqual(fsum(q*exp(v/beta) for q, v in zip(self.q, u)), 1.)
        for p in ((1., 0.), (.5, .5), (.4, .5, .1, 0.), (.5,)*4):
            with self.assertRaises(ValueError):
                implicit(p, self.q)
        for beta in (0., -1., nan, inf):
            with self.assertRaises(ValueError):
                implicit(self.q, self.q, beta)

    def test_exact_family_and_unseen_comparison(self):
        # The weighted empirical entropy is attained for every component mass.
        entropy = fsum(-n*log(n/(e.w+e.l)) for e in self.child
                       for n in (e.w, e.l))/14
        for t in (1e-6, .02, .60, 1-1e-6):
            p = family(self.q, t)
            self.assertAlmostEqual(p[3], t)
            self.assertAlmostEqual(risk(p, self.q, self.child), entropy)
            for e in self.child:
                odds = p[e.i]*self.q[e.j] / (p[e.j]*self.q[e.i])
                self.assertAlmostEqual(odds, e.w/e.l)
        # A single M-over-D vote would distinguish two equal-risk policies.
        bridge = [Edge("child", 0, 3, 1, 0)]
        self.assertLess(risk(family(self.q, .02), self.q, bridge),
                        risk(family(self.q, .60), self.q, bridge))
        for t in (0., 1.):
            with self.assertRaises(ValueError):
                family(self.q, t)

    def test_hand_example_and_separation(self):
        self.close(pair(-42.7, -56.3, -45.3, -52.1, .1),
                   (6.8, .68, log1p(exp(-.68)), -.1/(1+exp(.68))))
        self.close(terms(log(3), 1., 3, 1), (4*log(4)-3*log(3), 0., .75))
        self.assertLess(terms(50., 1., 1, 0)[1], 0.)
        self.assertGreater(terms(50., 1., 3, 1)[1], 0.)
        self.close(terms(-1000., 1., 1, 0), (1000., -1., 0.))
        self.close(terms(1000., 1., 3, 1), (1000., 1., 0.))

    def test_variants_use_their_own_units_and_unequal_lengths(self):
        output = io.StringIO()
        with redirect_stdout(output):
            variants()
        m, u = 6.8, .68
        a, b = exp(-42.7/60), exp(-56.3/80)
        sim = log((a/b)**2) - .5
        odds = a*(1-b)/(b*(1-a))
        expected = [(log1p(exp(-u)), -.1/(1+exp(u))),
                    ((m-5)**2, 2*(m-5)),
                    (1/(1+exp(-.26)), 1/(1+exp(-.42))),
                    (sim, log1p(exp(-sim))),
                    (log(odds), log1p(1/odds))]
        for line, pair_values in zip(output.getvalue().splitlines(), expected, strict=True):
            self.close(map(float, line.split()[-2:]), pair_values, 5.1e-7)

    def test_equality_reversal_and_frozen_cache(self):
        zero = (0.,)*5
        win = Edge("child", 0, 1, 1, 0)
        lose = Edge("child", 1, 0, 1, 0)
        before = caches()
        a, ga = objective(zero, self.saved, [win])
        b, gb = objective(zero, self.saved, [lose])
        self.close((a, b), (log(2), log(2)))
        self.close(ga, [-v for v in gb])
        d = self.q[3]/(self.q[0]+self.q[3])
        self.close(ga, (-.5, .5, 0., -.5*d, .5*d))
        moved = tuple(-x for x in ga)
        self.assertLess(objective(moved, self.saved, [win])[0], a)
        self.assertGreater(objective(moved, self.saved, [lose])[0], b)
        # Swapping the display order with the counts preserves the gradient.
        reverse = [Edge(e.tag, e.j, e.i, e.l, e.w) for e in self.rows]
        value, g = objective(moved, self.saved, self.rows)
        other, h = objective(moved, self.saved, reverse)
        self.close((value, *g), (other, *h))
        self.assertEqual(self.saved, before)

    def test_all_coordinates_against_central_differences(self):
        h = 1e-5
        for f, size in MODELS.values():
            x = (.1, -.2, .3, .9, -.4)[:size]
            for beta in (.1, 1., 2.):
                def evaluate(y):
                    return objective(y, self.saved, self.rows, beta, f)
                _, g = evaluate(x)
                for j in range(size):
                    a, b = list(x), list(x)
                    a[j] += h
                    b[j] -= h
                    derivative = (evaluate(a)[0]-evaluate(b)[0])/(2*h)
                    self.assertAlmostEqual(g[j], derivative, delta=1e-9)

    def test_flat_hessian_is_a_weighted_graph_laplacian(self):
        x, h = (.4, -.1, .7, .3), 1e-5
        for direction in ((1, 1, 1, 0), (0, 0, 0, 1), (2, -1, .5, 3)):
            def gradient(step):
                y = [a+step*b for a, b in zip(x, direction)]
                return objective(y, self.saved, self.rows, policy=flat)[1]
            actual = [(a-b)/(2*h) for a, b in zip(gradient(h), gradient(-h))]
            expected = [0.]*4
            for e in self.child:
                i, j = e.i, e.j
                p = 1/(1+exp(x[j]-x[i]))
                v = (e.w+e.l)*p*(1-p)*(direction[i]-direction[j])/14
                expected[i] += v
                expected[j] -= v
            self.close(actual, expected, 1e-9)

    def test_absolute_likelihoods_and_unseen_mass_can_move(self):
        _, trace = self.results["tree"]
        m, o, i, d = trace[1][2]
        self.assertLess(o, self.q[1])
        self.assertLess(i, self.q[2])
        self.assertGreater(o/i, self.q[1]/self.q[2])
        self.assertGreater(d, self.q[3])
        self.assertLess(d/(m+d), self.q[3]/(self.q[0]+self.q[3]))
        _, g = objective((0.,)*5, self.saved, self.rows)
        self.close(g[:3], (-.25, 1/28, 3/14))
        self.close(trace[1][2], tree(self.saved["child"], [-x for x in g])[0])

    def test_equal_fit_different_extrapolations(self):
        floor = risk(self.task.star, self.q, self.child)
        for name, (_, history) in self.results.items():
            self.assertEqual(len(history), 257)
            self.close(history[0][2], self.q)
            _, loss, p = history[-1]
            self.assertAlmostEqual(loss, floor, delta=1e-12)
            self.close(measures(p, self.task, self.child), metrics(p, self.q, self.child))
        tied, trace = self.results["tied"]
        self.close(tied, (log(6), log(2)), 1e-6)
        self.close(trace[-1][2], self.task.star, 1e-7)
        self.assertEqual(self.results["flat"][0][-1], 0.)
        self.assertLess(self.results["flat"][1][-1][2][3], self.q[3])
        self.assertGreater(self.results["tree"][1][-1][2][3], self.q[3])

    def test_echo_judgment_and_probability_of_continuing_cleanly(self):
        echo = audit_rows("echo")[0]
        self.assertEqual((echo.tag, echo.prompt, echo.wins, echo.losses),
                         ("child", "again", 0, 4))
        output = io.StringIO()
        with redirect_stdout(output):
            report(self.results, self.saved, self.rows)
        lines = output.getvalue().splitlines()
        for line in lines[-4:-1]:
            name, *numbers = line.split()
            m, _, _, d = self.results[name][1][-1][2]
            p_win = m*self.q[3]/(m*self.q[3]+d*self.q[0])
            self.close(map(float, numbers), (p_win, m/(m+d), -log(p_win)), 5.1e-7)
        self.close(map(float, lines[-1].split()[1:]), (1/7, log(7)), 5.1e-7)

    def test_compare_to_every_original_four_epoch_ppo_run(self):
        self.assertEqual((self.task.tag, self.task.rule), ("child", "count"))
        self.close(self.task.q, self.q)
        self.assertEqual((self.cfg, self.state.k), (Config(), 16))
        self.assertEqual(self.state.k*self.cfg.size, 512)
        self.assertEqual(512*self.cfg.epochs//self.cfg.mini, 256)
        trials = ppo(self.task, self.state, self.child)
        self.assertEqual(len(trials), 16)
        for seed, values in enumerate(trials):
            cfg, state = self.cfg._replace(seed=seed), start(self.task)
            for _ in range(16):
                state, _ = train_round(self.task, state, cfg)
            h, o, i, m, d = map(exp, state.z)
            z = h+o+i
            p = (h/z*m/(m+d), o/z, i/z, h/z*d/(m+d))
            self.close(values, metrics(p, self.q, self.child), 1e-10)
        direct = metrics(self.results["tree"][1][-1][2], self.q, self.child)
        self.assertGreater(direct[1], fmean(r[1] for r in trials))
        self.assertGreater(direct[-1], fmean(r[-1] for r in trials))

    def test_incomplete_duplicate_and_corrupt_ppo_studies(self):
        with (REF / "ch05/study.csv").open(newline="") as f:
            rows = [r for r in csv.DictReader(f)
                    if r["arm"] == "four" and r["round"] == "16"]
        damaged = [*rows[:-1], dict(rows[-1], count="0")]
        for bad in (rows[:-1], [*rows, rows[-1]], damaged):
            stream = io.StringIO()
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(bad)
            stream.seek(0)
            with patch.object(Path, "open", return_value=stream):
                with self.assertRaises(ValueError):
                    ppo(self.task, self.state, self.child)
