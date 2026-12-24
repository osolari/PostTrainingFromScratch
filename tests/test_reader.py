import json
from math import e, log
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "book/saim/ch01/01_main-chapter-code")]

from step_01_replies import TASK, REPLIES
from step_02_verify import evaluate
from step_03_success import success
from step_04_feedback import feedback
from step_05_gradient import gradient, policy
from step_06_update import update, pass_rate


class ReaderTests(unittest.TestCase):
    def test_original_scoring(self):
        results = evaluate(REPLIES)
        for key, reward in zip("ABCD", (1, .35, 0, .9)):
            self.assertAlmostEqual(results[key].reward, reward)
        self.assertEqual([k for k, v in results.items() if v.exact_correct], ["A", "D"])
        self.assertFalse(results["D"].no_extra_text)
        self.assertFalse(results["C"].parsed)
        self.assertAlmostEqual(sum(v.reward for v in results.values()) / 4, .5625)

    def test_strict_answer(self):
        self.assertTrue(success('  {"answer": [1, 2, 3]}\n'))
        for reply in ['{}', 'null', '[1, 2, 3]', '{"answer": [1,2,3], "unit": "kg"}',
                      '{"answer":[true,2,3]}', '{"answer":[1.0,2,3]}',
                      '{"answer":[],"answer":[1,2,3]}', REPLIES["A"] + "{}",
                      REPLIES["B"], REPLIES["C"], REPLIES["D"]]:
            with self.subTest(reply=reply):
                self.assertFalse(success(reply))

    def test_pairs_without_success(self):
        targets, pairs, _ = feedback(REPLIES)
        self.assertEqual(targets, ["A"])
        self.assertEqual(pairs, [("A", k) for k in "BCD"])
        targets, pairs, scores = feedback({k: REPLIES[k] for k in "BCD"})
        self.assertEqual((targets, pairs), ([], []))
        self.assertEqual(sorted(scores, key=scores.get, reverse=True), list("DBC"))

    def test_solutions(self):
        for result, expected in zip(evaluate({"B+": REPLIES["B"] + " extra",
                                              "+B": "extra " + REPLIES["B"]}).values(), (.25, 0)):
            self.assertAlmostEqual(result.reward, expected)
        for target, expected in [("A", .5), ("D", 1 / 6)]:
            self.assertAlmostEqual(pass_rate(policy(update(dict.fromkeys(REPLIES, 0),
                                                           target, log(3)))), expected)

    def test_gradient_by_finite_differences(self):
        initial = dict(zip("ABCD", (.3, -.1, .6, 0.0)))
        h = 1e-5
        for target in initial:
            grad = gradient(initial, target)
            self.assertAlmostEqual(sum(grad.values()), 0)
            for k, value in initial.items():
                def loss(delta):
                    return -log(policy({**initial, k: value + delta})[target])
                self.assertAlmostEqual(grad[k], (loss(h) - loss(-h)) / (2 * h), places=8)
        with self.assertRaises(KeyError):
            gradient(initial, "E")

    def test_two_updates(self):
        params = json.loads((ROOT / "book/saim/latex_book_skeleton/authoring/BOOK_PARAMETERS.json")
                            .read_text())["pilot"]
        self.assertEqual(params["task"], TASK.id)
        self.assertEqual(params["replies"], list(REPLIES))
        self.assertEqual(params["targets"], ["A", "D"])
        start = dict(zip(params["replies"], params["logits"]))
        self.assertEqual(pass_rate(policy(start)), .25)
        for target, expected in zip(params["targets"], (e / (e + 3), 1 / (e + 3))):
            after = policy(update(start, target, params["learning_rate"]))
            self.assertAlmostEqual(pass_rate(after), expected)
            self.assertAlmostEqual(-log(after[target]), log(e + 3) - 1)
            self.assertAlmostEqual(sum(after.values()), 1)
        self.assertEqual(policy(dict.fromkeys(REPLIES, 1000.0)), policy(start))
