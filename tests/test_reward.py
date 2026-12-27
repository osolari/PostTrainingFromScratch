"""Independent checks of the frozen policy, comparison fit and selection law."""
from collections import defaultdict
from itertools import permutations, product
import json
from math import exp, fsum, log, prod
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
CODE = BOOK / "ch03/01_main-chapter-code"
sys.path.insert(0, str(CODE))
from step_01_votes import TAGS, TRAIN, menu, parent
from step_02_choices import pl_logprob, sigmoid
from step_03_head import features, fit, objective, reward
from step_04_reverse import check, frozen
from step_05_audit import audit_rows, guarded, metrics
from step_06_select import best, collect, filtered, proposal, raw_audit, raw_hit, raw_levels, selected
from step_01_model import END, ICE, PLAIN, START, TECH, distribution
from step_02_score import score
from step_04_train import load
from step_06_update import train as sequence_step


def raw_counts(model, tag):
    """Propagate all prefixes through seven predictions, retaining both counts."""
    match, other = ("Air", "Rayleigh") if tag == "child" else ("Rayleigh", "Air")
    live = {(START, 0, 0): 1.}
    stopped = defaultdict(float)
    for _ in range(7):
        new = defaultdict(float)
        for (prev, i, j), mass in live.items():
            for word, p in distribution(model, tag, prev).items():
                if word == END:
                    stopped[i, j] += mass * p
                else:
                    new[word, i + (word == match), j + (word == other)] += mass * p
        live = new
    return stopped, fsum(live.values())


class RewardTests(unittest.TestCase):
    def test_four_step_policy_and_vote_ledger(self):
        table, step = load(BOOK / "reference/ch02/sft_parent.json")
        self.assertEqual(step, 4)
        self.assertEqual(parent(), table)
        with patch("step_01_votes.load", return_value=(table, 3)):
            with self.assertRaises(ValueError):
                parent()
        self.assertEqual(TAGS, ("child", "student"))
        for tag, m, o in [("child", PLAIN, TECH), ("student", TECH, PLAIN)]:
            self.assertEqual(menu(tag), (m, o, ICE, m.split()[0] + " " + m))
            rows = [tuple(row) for row in TRAIN if row.tag == tag]
            self.assertCountEqual(rows, [("ask", tag, m, o, 3, 1, 1),
                                         ("ask", tag, m, ICE, 6, 1, 0),
                                         ("ask", tag, o, ICE, 2, 1, 0)])

    def test_strict_ranking_normalization_and_marginals(self):
        scores = [log(6), log(2), 0.]
        mass = {p: exp(pl_logprob(p)) for p in permutations(scores)}
        self.assertAlmostEqual(fsum(mass.values()), 1.)
        self.assertAlmostEqual(mass[tuple(scores)], (6/9) * (2/3))
        for a, b in permutations(scores, 2):
            p = fsum(v for order, v in mass.items() if order.index(a) < order.index(b))
            self.assertAlmostEqual(p, sigmoid(a - b))
            self.assertAlmostEqual(p, exp(pl_logprob([a, b])))
        self.assertAlmostEqual(pl_logprob([0, 0, 0]), -log(6))
        self.assertEqual(pl_logprob([2]), 0.)
        with self.assertRaises(ValueError):
            pl_logprob([])

    def test_location_scale_and_extreme_scores(self):
        scores = [log(6), log(2), 0.]
        self.assertAlmostEqual(pl_logprob([s + 1000 for s in scores]), pl_logprob(scores))
        self.assertAlmostEqual(exp(pl_logprob([s * 2 for s in scores])), (36/41) * (4/5))
        self.assertEqual(sigmoid(-1000), 0.)
        self.assertEqual(sigmoid(1000), 1.)
        self.assertEqual(pl_logprob([-1000, 1000]), -2000.)

    def test_features_count_occurrences_anywhere(self):
        w = (log(6), log(2))
        for tag in TAGS:
            m, o, ice, echo = menu(tag)
            self.assertEqual([features(tag, y) for y in menu(tag)],
                             [(1, 0), (0, 1), (0, 0), (2, 0)])
            self.assertEqual(features(tag, f"{ice} {o} {echo}"), (2, 1))
            self.assertEqual(reward(w, tag, echo), 2 * reward(w, tag, m))

    def test_decisive_vote_weighting_and_singular_design(self):
        loss, g, h = objective((0., 0.), TRAIN)
        self.assertAlmostEqual(loss, log(2))
        self.assertEqual(g, (-1/4, 1/28))
        self.assertEqual(h, ((11/56, -4/56), (-4/56, 7/56)))
        # A tie contributes neither a log likelihood nor a unit of weight.
        ties = TRAIN[0]._replace(wins=0, losses=0, ties=100)
        self.assertEqual(objective((.3, .6), TRAIN + (ties,)), objective((.3, .6), TRAIN))
        for rows in [[], [ties], [TRAIN[0]]]:
            with self.assertRaises(ValueError):
                fit(rows)

    def test_gradient_and_hessian_off_the_optimum(self):
        w = (.4, -.3)
        _, g, h = objective(w, TRAIN)
        eps = 1e-5
        for i in range(2):
            delta = [eps if i == j else 0. for j in range(2)]
            up, gp, _ = objective([a + b for a, b in zip(w, delta)], TRAIN)
            down, gm, _ = objective([a - b for a, b in zip(w, delta)], TRAIN)
            self.assertAlmostEqual((up - down)/(2*eps), g[i], delta=1e-9)
            for j in range(2):
                self.assertAlmostEqual((gp[j] - gm[j])/(2*eps), h[j][i], delta=1e-9)

    def test_fit_against_analytic_odds(self):
        w = fit()
        loss, g, _ = objective(w, TRAIN)
        entropy = sum(k * log((a + b)/k) for a, b in [(3, 1), (6, 1), (2, 1)]
                      for k in (a, b)) / 14
        self.assertAlmostEqual(loss, entropy, delta=1e-12)
        self.assertLess(max(map(abs, g)), 1e-12)
        for i, odds in enumerate((6, 2)):
            self.assertAlmostEqual(w[i], log(odds), delta=1e-12)
            self.assertAlmostEqual(frozen()[i], w[i], delta=1e-12)

    def test_reject_incompatible_head(self):
        saved = json.loads((BOOK / "reference/ch03/reward.json").read_text())
        with TemporaryDirectory() as tmp, patch("step_04_reverse.REFS", Path(tmp)):
            path = Path(tmp) / "ch03/reward.json"
            path.parent.mkdir()
            for change in [{"weights": [0, 0]}, {"ties": "split"}, {"rows": saved["rows"][:-1]}]:
                path.write_text(json.dumps({**saved, **change}))
                with self.assertRaises(ValueError):
                    frozen()

    def test_swap_the_order_or_change_the_winner(self):
        p, loss, g, fd = check(1.2, -.4, True)
        self.assertAlmostEqual(p, 1 / (1 + exp(-1.6)))
        self.assertAlmostEqual(g, p - 1)
        self.assertAlmostEqual(fd, g, delta=1e-9)
        swapped, same_loss, opposite, _ = check(-.4, 1.2, False)
        self.assertAlmostEqual(swapped, 1 - p)
        self.assertAlmostEqual(same_loss, loss)
        self.assertAlmostEqual(opposite, -g)
        _, new_loss, new_g, _ = check(1.2, -.4, False)
        self.assertAlmostEqual(new_loss - loss, 1.6)
        self.assertAlmostEqual(new_g - g, 1.)

    def test_calibration_against_individual_votes(self):
        w = frozen()
        for kind in ("again", "recall", "echo"):
            rows = audit_rows(kind)
            trials = []
            for r in rows:
                left, right = [exp(reward(w, r.tag, y)) for y in (r.left, r.right)]
                p = left / (left + right)
                trials.extend((p, v) for v in [1]*r.wins + [0]*r.losses)
            n, ties, acc, pred, actual, brier, nll = metrics(w, rows)
            self.assertEqual(n, len(trials))
            self.assertEqual(ties, sum(r.ties for r in rows))
            self.assertAlmostEqual(acc, sum((p > .5) == v for p, v in trials) / n)
            self.assertAlmostEqual(pred, sum(p for p, _ in trials) / n)
            self.assertAlmostEqual(actual, sum(v for _, v in trials) / n)
            self.assertAlmostEqual(brier, sum((p-v)**2 for p, v in trials) / n)
            self.assertAlmostEqual(nll, -sum(log(p if v else 1-p) for p, v in trials) / n)
        self.assertEqual(metrics((0., 0.), TRAIN)[2], .5)
        with self.assertRaises(ValueError):
            metrics(w, [TRAIN[0]._replace(wins=0, losses=0)])

    def test_four_complete_paths_and_two_extensions(self):
        model, w = parent(), frozen()
        for tag in TAGS:
            paths = menu(tag)
            mass = [exp(score(model, tag, y)) for y in paths]
            self.assertAlmostEqual(sum(mass), .04956256148, places=10)
            q = proposal(model, tag)
            for p, value in zip(q, mass, strict=True):
                self.assertAlmostEqual(p, value / sum(mass))
            for y in paths[:3]:
                self.assertEqual(reward(w, tag, y), guarded(w, tag, y))
            self.assertAlmostEqual(reward(w, tag, paths[3]), 2 * log(6))
            self.assertAlmostEqual(guarded(w, tag, paths[3]), 0.)
            success = [(1-q[3])**n - (q[1]+q[2])**n for n in range(1, 65)]
            self.assertEqual(success.index(max(success)) + 1, 5)
            scores = [reward(w, tag, y) for y in paths]
            for n, p in enumerate(success, 1):
                self.assertAlmostEqual(selected(q, scores, n)[0], p)

    def test_first_maximum_by_exhaustive_enumeration(self):
        q = (.1, .2, .3, .4)
        for scores in [(5, 2, 3, 8), (5, 2, 2, 5), (1, 1, 1, 1)]:
            expected = [0.] * 4
            for pool in product(range(4), repeat=3):
                first = max(pool, key=scores.__getitem__)
                expected[first] += prod(q[i] for i in pool)
                self.assertEqual(best(pool, scores.__getitem__), first)
            for p, exact in zip(selected(q, scores, 3), expected, strict=True):
                self.assertAlmostEqual(p, exact)
        self.assertIsNone(best([], float))
        for q, n in [((.3, .7), 0), ((.3, .8), 1), ((-.2, 1.2), 1)]:
            with self.assertRaises(ValueError):
                selected(q, [0, 1], n)

    def test_truncated_draws_and_missing_winners(self):
        # A cut prefix with the highest count is ineligible. An immediate
        # stop gives a complete empty string, distinct from an empty pool.
        cut = "Air Air Air Air Air Air Air ..."
        draws = [cut, PLAIN, cut, cut, "", cut, TECH, ICE]
        with patch("step_06_select.sample", side_effect=draws):
            self.assertEqual(raw_audit(parent(), frozen(), 2, groups=2), (2, 1))

    def test_raw_capped_selection_law(self):
        model = parent()
        for tag in TAGS:
            stopped, cut = raw_counts(model, tag)
            self.assertAlmostEqual(cut + fsum(stopped.values()), 1., delta=1e-13)
            # A lower completed score requires zero matched cues and at most
            # two other cues. A cut loses to every complete reply.
            lower = cut + fsum(stopped[0, j] for j in range(3))
            equal = stopped[1, 0]
            matched = exp(score(model, tag, menu(tag)[0]))
            self.assertAlmostEqual(cut, .410253072783843, delta=1e-13)
            self.assertAlmostEqual(lower, .781107699180358, delta=1e-13)
            self.assertAlmostEqual(equal, .188286140662332, delta=1e-13)
            for x, y in zip(raw_levels(model, tag), (lower, equal, cut), strict=True):
                self.assertAlmostEqual(x, y, delta=1e-13)
            success = []
            for n in range(1, 65):
                # Sum over the position of the first top-scoring draw.
                p = matched * fsum(lower**k * (lower+equal)**(n-1-k) for k in range(n))
                if n in (1, 5, 10, 16, 64):
                    self.assertAlmostEqual(raw_hit(model, tag, n), p, delta=1e-13)
                success.append(p)
            self.assertEqual(success.index(max(success)) + 1, 10)
            self.assertAlmostEqual(max(success), .091273141655170, delta=1e-13)

    def test_filtered_update_keeps_parent_and_repeated_winners(self):
        model, w = parent(), frozen()
        pools = collect(model)
        self.assertEqual(pools, collect(model, seed=0))
        self.assertEqual([len(pool) for _, pool in pools], [5]*8)
        m, o, ice, echo = menu("child")
        unchanged, kept = filtered(model, w, [("child", (o, ice))])
        self.assertEqual((unchanged, kept), (parent(), []))
        pools = [("child", pool) for pool in [(m, m), (o, m), (m, echo), (o, ice)]]
        updated, kept = filtered(model, w, pools)
        self.assertEqual(kept, [("child", m), ("child", m), ("child", echo)])
        # Two six-target strings and one seven-target string, including stops.
        reference = sequence_step(parent(), kept, rate=3/19)
        for row in reference:
            for word in reference[row]:
                self.assertAlmostEqual(updated[row][word], reference[row][word], delta=1e-12)
        _, guarded_kept = filtered(model, w, pools, guarded)
        self.assertEqual(guarded_kept, [("child", m)] * 3)
        self.assertEqual(model, parent())
