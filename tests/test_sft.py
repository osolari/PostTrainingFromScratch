"""Independent checks of the Chapter 2 masks, objectives and training runs."""
import json
from math import log
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
CODE = BOOK / "ch02/01_main-chapter-code"
PARENT = BOOK / "reference/ch02/sft_parent.json"
sys.path.insert(0, str(CODE))
from step_01_dialogues import CHILD, STUDENT, SHORT, MULTI, ICE_CHECK, partition
from step_02_masks import IGNORE, PAD, batch, shift
from step_03_loss import count, objective
from step_04_train import TRAIN, VALID, accumulated, load, sample, save, train
from step_05_lora import adapt, init, merge, merge_error, update
from step_06_compare import fit, schedule
from step_01_model import END, PLAIN, START, TECH, ROWS, VOCAB, distribution, pretrain
from step_02_score import score
from step_04_gradient import gradient
from step_05_audience import margins
from step_06_update import train as chapter_one_step


def derivative(row, key, loss, h=1e-5):
    original = row[key]
    try:
        row[key] = original + h
        plus = loss()
        row[key] = original - h
        minus = loss()
    finally:
        row[key] = original
    return (plus - minus) / (2 * h)


class SFTTests(unittest.TestCase):
    def setUp(self):
        self.base = pretrain()

    def assert_table_close(self, actual, expected, factor=1):
        for row in ROWS:
            for word in VOCAB:
                self.assertAlmostEqual(actual[row][word], factor * expected[row][word],
                                       delta=1e-12, msg=(row, word))

    def test_topic_partition_and_turn_boundaries(self):
        self.assertEqual(partition(MULTI), "train")
        self.assertTrue(all(partition(d) == "validation" for d in ICE_CHECK))
        for invalid in ((), CHILD + ICE_CHECK[0]):
            with self.assertRaises(ValueError):
                shift(invalid)
        row = shift(MULTI)
        self.assertEqual([s.input_id for s in row],
                         [16, 17, 18, 22, 20, 0, 1, 2, 3, 4,
                          15, 17, 19, 23, 20, 5, 6, 7, 8, 9])
        self.assertEqual([s.label for s in row],
                         [IGNORE] * 4 + [0, 1, 2, 3, 4, 15] +
                         [IGNORE] * 4 + [5, 6, 7, 8, 9, 15])
        self.assertEqual([(s.audience, s.prev) for s in row if s.label != IGNORE],
                         [("child", w) for w in [START, *PLAIN.split()]] +
                         [("student", w) for w in [START, *TECH.split()]])

    def test_padding_and_incomplete_dialogues(self):
        long, short = batch(CHILD, SHORT)
        self.assertEqual((len(long), len(short), count(long), count(short)), (10, 10, 6, 5))
        self.assertEqual((short[-2].prev, short[-2].label), ("light", VOCAB.index(END)))
        self.assertEqual((short[-1].input_id, short[-1].label), (PAD, IGNORE))
        self.assertEqual(objective(self.base, [short]), objective(self.base, batch(SHORT)))
        self.assertEqual(shift(CHILD, limit=11), long)
        for dialogue, limit in [(CHILD, 5), (CHILD, 10), (MULTI, 11), (MULTI, 20)]:
            with self.assertRaises(ValueError):
                shift(dialogue, limit=limit)
        for rows in ([], [long[:4]], [long, long[:4]]):
            with self.assertRaises(ValueError):
                objective(self.base, rows)
            with self.assertRaises(ValueError):
                accumulated(self.base, rows)
        with self.assertRaises(ValueError):
            objective(self.base, TRAIN, reduction="unknown")

    def test_chapter_one_likelihood_gradient_and_update(self):
        for dialogue, tag, text in [(CHILD, "child", PLAIN), (STUDENT, "student", TECH)]:
            loss, g = objective(self.base, batch(dialogue))
            self.assertAlmostEqual(6 * loss, -score(self.base, tag, text))
            self.assert_table_close(g, gradient(self.base, tag, text), factor=1/6)
        expected = chapter_one_step(self.base, [("child", PLAIN), ("student", TECH)])
        for rows in (TRAIN, batch(MULTI)):
            self.assert_table_close(train(self.base, rows, steps=1, rate=6), expected)

    def test_reductions_and_sign_reversal(self):
        rows = batch(CHILD, SHORT)
        long = -log(17/64) - 5 * log(17/32)
        short = -log(17/64) - 3 * log(17/32) - log(1/32)
        self.assertAlmostEqual(objective(self.base, rows, "token")[0], (long + short) / 11)
        self.assertAlmostEqual(objective(self.base, rows, "record")[0], (long/6 + short/5) / 2)
        for p in (17/32, .48):
            self.base["light"]["around"] = log(15 * p / (1-p))
            for mode, exact in [("token", (2*p - 1)/11), ("record", ((p-1)/6 + p/5)/2)]:
                _, g = objective(self.base, rows, mode)
                self.assertAlmostEqual(g["light"]["around"], exact)
                for row, word in [("light", "around"), ("child", END), (START, "Air")]:
                    estimate = derivative(self.base[row], word,
                                          lambda: objective(self.base, rows, mode)[0])
                    self.assertAlmostEqual(g[row][word], estimate, delta=1e-9)
                if p == .48:
                    self.assertEqual(g["light"]["around"] < 0, mode == "token")

    def test_accumulation_across_unequal_records(self):
        rows = batch(CHILD, SHORT, MULTI)  # 6, 5 and 12 supervised targets
        g = accumulated(self.base, rows)
        self.assert_table_close(g, objective(self.base, rows, "token")[1])
        self.assert_table_close(g, accumulated(self.base, rows[::-1]))
        # Averaging the three local gradients gives a different update.
        equal = objective(self.base, rows, "record")[1]
        self.assertNotAlmostEqual(g["student"]["Rayleigh"], equal["student"]["Rayleigh"])
        records = [("child", PLAIN), ("child", "Air spreads blue light"),
                   ("child", PLAIN), ("student", TECH)]
        expected = chapter_one_step(self.base, records, rate=4/23)
        self.assert_table_close(train(self.base, rows, steps=1), expected)

    def test_reload_and_exact_resume(self):
        middle = train(self.base, TRAIN, steps=2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "middle.json"
            save(path, middle, 2)
            restored, step = load(path)
        self.assertEqual((restored, step), (middle, 2))
        resumed = train(restored, TRAIN, steps=4-step)
        direct = train(self.base, TRAIN, steps=4)
        self.assertEqual(resumed, direct)
        self.assertEqual(self.base, pretrain())
        for tag in ("child", "student"):
            self.assertEqual(distribution(resumed, tag, START), distribution(direct, tag, START))
            self.assertEqual(sample(resumed, tag, seed=0), sample(direct, tag, seed=0))

    def test_incompatible_checkpoints(self):
        original = json.loads(PARENT.read_text())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for step in (-1, 2.5, True):
                with self.assertRaises(ValueError):
                    save(path, self.base, step)
                path.write_text(json.dumps({**original, "step": step}))
                with self.assertRaises(ValueError):
                    load(path)
            weights = original["weights"]
            for key, bad in [("version", 999), ("rows", original["rows"][::-1]),
                             ("tokens", original["tokens"][::-1]), ("weights", weights[:-1]),
                             ("weights", [weights[0][:-1], *weights[1:]]),
                             ("weights", [[float("inf")] * len(VOCAB), *weights[1:]])]:
                path.write_text(json.dumps({**original, key: bad}))
                with self.assertRaises(ValueError):
                    load(path)

    def test_adapter_gradients_and_both_zero_failure(self):
        # Check all 34 factor derivatives after each factor has become active.
        state = adapt(self.base, TRAIN, steps=2)

        def loss():
            return objective(merge(self.base, state, scale=2), TRAIN)[0]

        _, g = objective(merge(self.base, state, scale=2), TRAIN)
        stepped = update(state, g, rate=.25, scale=2)
        for before, after in zip(state, stepped):
            for key in before:
                slope = derivative(before, key, loss)
                self.assertAlmostEqual((before[key] - after[key]) / .25, slope, delta=1e-9)
        zeros = (dict.fromkeys(ROWS, 0.0), dict.fromkeys(VOCAB, 0.0))
        self.assertEqual(update(zeros, g, rate=1), zeros)

    def test_adapter_scale_and_merged_logits(self):
        initial = init()
        self.assertEqual(merge(self.base, initial), self.base)
        state = adapt(self.base, TRAIN, steps=1, scale=2)
        self.assertEqual(state[0], initial[0])
        merged = merge(self.base, state, scale=2)
        self.assertAlmostEqual(merged["child"]["Air"], 1/6)
        self.assertAlmostEqual(merged["student"]["spreads"], -1/12)
        # Halving the scale needs a fourfold rate to preserve the first update.
        matched = adapt(self.base, TRAIN, steps=1, scale=1, rate=4)
        self.assert_table_close(merged, merge(self.base, matched, scale=1))
        trained = adapt(self.base, TRAIN)
        self.assertLess(merge_error(self.base, trained, scale=2), 1e-12)
        a, b = trained
        merged = merge(self.base, trained, scale=2)
        unscaled = merge(self.base, trained, scale=1)
        self.assertNotAlmostEqual(merged["child"]["Air"], unscaled["child"]["Air"])
        for u in ROWS[:-2]:
            for tag in ("child", "student"):
                for v in VOCAB:
                    direct = self.base[u][v] + self.base[tag][v] + 2 * (a[u] + a[tag]) * b[v]
                    self.assertAlmostEqual(merged[u][v] + merged[tag][v], direct, delta=1e-12)

    def test_adapter_directions(self):
        for sign, scale, expected in [(-1, 2, 2.856076), (1, 2, 0), (-1, 1, .6949)]:
            model = merge(self.base, adapt(self.base, TRAIN, sign=sign, scale=scale), scale)
            child, student = margins(model)
            self.assertAlmostEqual(child, expected, places=4)
            self.assertAlmostEqual(student, -child, delta=1e-12)
            self.assertLess(objective(model, TRAIN)[0], objective(self.base, TRAIN)[0])

    def test_schedule_controls(self):
        models = {}
        for mode in ("balanced", "swap", "repeat", "reword"):
            batches = list(schedule(mode))
            self.assertEqual([sum(map(count, rows)) for rows in batches], [12] * 4)
            models[mode] = fit(self.base, mode)
        self.assertNotEqual(list(schedule("balanced")), list(schedule("reword")))
        self.assertEqual(models["balanced"], models["reword"])
        child, student = margins(models["balanced"])
        self.assertAlmostEqual(child, .59665925436)
        self.assertAlmostEqual(student, -child)
        self.assertAlmostEqual(margins(models["swap"])[0], student)
        self.assertAlmostEqual(margins(models["swap"])[1], child)
        self.assertTrue(all(m > 0 for m in margins(models["repeat"])))
        self.assertLess(objective(models["balanced"], TRAIN)[0], objective(self.base, TRAIN)[0])
        self.assertGreater(objective(models["balanced"], VALID)[0], objective(self.base, VALID)[0])
        with self.assertRaises(ValueError):
            fit(self.base, "unknown")

    def test_frozen_parent_and_save_command(self):
        expected = self.base
        for _ in range(4):
            expected = chapter_one_step(expected, [("child", PLAIN), ("student", TECH)], rate=1/6)
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "new.json"
            run([sys.executable, "-B", str(CODE / "step_06_compare.py"), "--save", str(copy)],
                cwd=tmp, capture_output=True, check=True)
            for path in (copy, PARENT):
                model, step = load(path)
                self.assertEqual(step, 4)
                self.assert_table_close(model, expected)
