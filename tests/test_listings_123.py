"""Adversarial checks on the actual programs behind Listings 1.1–3.13."""
import json
from math import exp, fsum, log
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
sys.path.insert(0, str(BOOK / "ch03/01_main-chapter-code"))
from step_01_votes import TRAIN as PAIRS, menu, parent
from step_03_head import fit, objective as preference
from step_06_select import proposal, selected
from step_01_dialogues import CHILD, MULTI, SHORT
from step_02_masks import batch, serialize
from step_03_loss import objective
from step_04_train import accumulated, load, train
from step_05_lora import adapt
from step_01_model import START, PLAIN, pretrain
from step_02_score import score, trace
from step_06_update import train as update


class Listings123(unittest.TestCase):
    def test_finite_log_score_even_when_probability_rounds_to_zero(self):
        model = pretrain()
        model[START]["Air"] = -1000.
        # Two observed opening competitors with weight 17, thirteen with 1.
        target = -1000 - log(47) + 5*log(17/32)
        self.assertEqual(next(trace(model, "child", PLAIN))[2], 0.)
        self.assertAlmostEqual(score(model, "child", PLAIN), target)
        loss, grad = objective(model, batch(CHILD))
        self.assertAlmostEqual(loss, -target/6)
        self.assertEqual(grad[START]["Air"], -1/6)

    def test_one_pass_batches(self):
        model = pretrain()
        with self.assertRaises(ValueError):
            update(model, iter(()))
        self.assertEqual(serialize(iter(MULTI)), serialize(MULTI))
        rows = batch(CHILD, SHORT)
        for mode in ("token", "record"):
            self.assertEqual(objective(model, map(iter, rows), mode),
                             objective(model, rows, mode))
        for method in (accumulated, train, adapt):
            self.assertEqual(method(model, map(iter, rows)), method(model, rows))
        self.assertEqual(fit(iter(PAIRS)), fit(PAIRS))

    def test_steps_and_weights_are_numeric(self):
        for n in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                train(pretrain(), batch(CHILD), steps=n)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad.json"
            for bad in (True, "1", None):
                state = json.loads((BOOK/"reference/ch02/sft_parent.json").read_text())
                state["weights"][0][0] = bad
                path.write_text(json.dumps(state))
                with self.assertRaises(ValueError):
                    load(path)

    def test_unanimous_votes_retain_a_small_nonzero_slope(self):
        row = PAIRS[1]._replace(losses=0)
        _, g, h = preference((40., 0.), [row])
        self.assertAlmostEqual(g[0]/exp(-40.), -1.)
        self.assertAlmostEqual(h[0][0]/exp(-40.), 1.)
        for bad in (row._replace(wins=-1), row._replace(ties=.1),
                    row._replace(losses=True)):
            with self.assertRaises(ValueError):
                preference((0., 0.), [bad])

    def test_menu_conditioning_cancels_a_common_opening_penalty(self):
        model = parent()
        before = proposal(model, "child")
        for text in menu("child")[:3]:
            model[START][text.split()[0]] -= 1000.
        self.assertTrue(all(exp(score(model, "child", y)) == 0 for y in menu("child")))
        for a, b in zip(proposal(model, "child"), before, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-13)

    def test_rare_top_level_survives_subtraction(self):
        # With two draws, the mass of a rare winning level t is t(2-t).
        t = 1e-20
        q = (1-t, t/4, 3*t/4)
        p = selected(q, (0, 1, 1), 2)
        self.assertEqual(fsum(p), 1.)
        for j in (1, 2):
            self.assertAlmostEqual(p[j]/q[j], 2-t)
        # A tiny upper tail still matters over many independent draws.
        p = selected(q, (0, 1, 1), 10**20)
        self.assertAlmostEqual(p[0], exp(-1))
        self.assertAlmostEqual(fsum(p), 1.)
