"""Numerical checks for the six Chapter 1 reader programs."""
from math import log
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "book/saim/ch01/01_main-chapter-code"))
from step_01_model import (CORPUS, PLAIN, TECH, ICE, START, END, WORDS, ROWS,
                           VOCAB, transitions, pretrain, distribution, greedy)
from step_02_score import trace, score
from step_03_records import DEMO, PAIR, REVERSE, five_words
from step_04_gradient import apply, gradient
from step_05_audience import margins
from step_06_update import train

TAGS = ("child", "student")
PAIR_BATCH = [DEMO, REVERSE[:2]]


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.base = pretrain()

    def test_smoothed_count_model(self):
        self.assertEqual((len(WORDS), len(VOCAB), len(ROWS)), (15, 16, 18))
        self.assertNotIn(START, VOCAB)
        self.assertNotIn(END, ROWS)
        self.assertEqual(sum(map(len, self.base.values())), 288)
        for tag in TAGS:
            self.assertEqual(self.base[tag], dict.fromkeys(VOCAB, 0.0))
            for prev in (START, *WORDS):
                p = distribution(self.base, tag, prev)
                self.assertEqual(tuple(p), VOCAB)
                self.assertAlmostEqual(sum(p.values()), 1)
                if prev == START:
                    seen = {"Air", "Rayleigh", "Ice"}
                else:
                    words, = [t.split() for t in CORPUS if prev in t.split()]
                    seen = {(words + [END])[words.index(prev) + 1]}
                for word in VOCAB:
                    expected = (int(word in seen) + 1 / 16) / (len(seen) + 1)
                    self.assertAlmostEqual(p[word], expected)

    def test_stable_normalization(self):
        before = distribution(self.base, "child", START)
        for word in VOCAB:
            self.base["child"][word] += 1000
        after = distribution(self.base, "child", START)
        for word in VOCAB:
            self.assertAlmostEqual(before[word], after[word], places=12)

    def test_trace_includes_stop_and_line_boundaries(self):
        words = PLAIN.split()
        expected = list(zip([START] + words, words + [END]))
        self.assertEqual(list(transitions(PLAIN)), expected)
        row = list(trace(self.base, "child", PLAIN))
        self.assertEqual([(u, v) for u, v, _, _ in row], expected)
        for (_, _, p, lp), value in zip(row, [17 / 64] + [17 / 32] * 5):
            self.assertAlmostEqual(p, value)
            self.assertAlmostEqual(lp, log(value))
        total = log(17 / 64) + 5 * log(17 / 32)
        self.assertAlmostEqual(total, -4.488283, places=6)
        self.assertAlmostEqual(total / 6, -0.748047, places=6)
        for tag in TAGS:
            for text in CORPUS:
                self.assertAlmostEqual(score(self.base, tag, text), total)
        self.assertAlmostEqual(score(self.base, "child", ""), log(1 / 64))
        self.assertAlmostEqual(score(self.base, "child", "Air"), log(17 / 64 / 32))

    def test_greedy_tie_and_termination(self):
        self.assertEqual(greedy(self.base, "student"), PLAIN)
        self.assertEqual(greedy(self.base, "child", limit=5), PLAIN + " ...")
        self.assertEqual(greedy(self.base, "child", limit=6), PLAIN)
        self.base["Air"]["Air"] = 20.0
        self.assertEqual(greedy(self.base, "child", limit=3), "Air Air Air ...")
        self.base[START][END] = 20.0
        self.assertEqual(greedy(self.base, "child"), "")

    def test_missing_keys_and_empty_batch(self):
        with self.assertRaises(KeyError):
            distribution(self.base, "unknown", START)
        with self.assertRaises(KeyError):
            distribution(self.base, "child", END)
        for fn in (score, gradient):
            with self.assertRaises(KeyError):
                fn(self.base, "child", "Air is blue")
        with self.assertRaises(ValueError):
            train(self.base, [])

    def test_length_cannot_choose_an_explanation(self):
        self.assertEqual(DEMO, ("child", PLAIN))
        self.assertEqual(PAIR, ("child", PLAIN, TECH))
        self.assertEqual(REVERSE, ("student", TECH, PLAIN))
        self.assertEqual([five_words(t) for t in (PLAIN, TECH, ICE, "Ice melts")], [1, 1, 1, 0])

    def test_gradient_by_hand(self):
        g = gradient(self.base, *DEMO)
        self.assertAlmostEqual(g[START]["Air"], -47 / 64)
        self.assertAlmostEqual(g[START]["Rayleigh"], 17 / 64)
        self.assertAlmostEqual(g["child"]["Air"], -37 / 64)
        self.assertAlmostEqual(g["child"]["Rayleigh"], 27 / 64)
        self.assertAlmostEqual(g["around"][END], -15 / 32)
        for row in ROWS:
            self.assertAlmostEqual(sum(g[row].values()), 0)
            if row not in (START, "child", *PLAIN.split()):
                self.assertTrue(all(x == 0 for x in g[row].values()))
        # A repeated previous word must accumulate both prediction errors.
        repeated = gradient(self.base, "child", "Air Air")
        self.assertAlmostEqual(repeated["Air"]["Air"], 2 / 32 - 1)
        self.assertAlmostEqual(repeated["Air"][END], 2 / 32 - 1)

    def test_all_288_derivatives(self):
        g = gradient(self.base, *DEMO)
        h = 1e-5
        for row in ROWS:
            for word in VOCAB:
                original = self.base[row][word]
                self.base[row][word] = original + h
                plus = -score(self.base, *DEMO)
                self.base[row][word] = original - h
                minus = -score(self.base, *DEMO)
                self.base[row][word] = original
                self.assertAlmostEqual(g[row][word], (plus - minus) / (2 * h),
                                       delta=1e-9, msg=(row, word))

    def test_shared_shift_without_audience_sensitivity(self):
        self.assertEqual(margins(self.base), (0, 0))
        self.base[START]["Air"] += 1
        for value in margins(self.base):
            self.assertAlmostEqual(value, 1)
        self.assertEqual(greedy(self.base, "child"), greedy(self.base, "student"))

    def test_batch_averages_losses_at_the_same_weights(self):
        g = gradient(self.base, *DEMO)
        self.assertEqual(train(self.base, [DEMO, DEMO], rate=.25), apply(self.base, g, .25))
        self.assertEqual(train(self.base, PAIR_BATCH, rate=0), self.base)
        self.assertEqual(train(self.base, PAIR_BATCH), train(self.base, PAIR_BATCH[::-1]))
        both = train(self.base, PAIR_BATCH)
        first, second = (train(self.base, [item]) for item in PAIR_BATCH)
        for r in ROWS:
            for v in VOCAB:
                self.assertAlmostEqual(both[r][v], (first[r][v] + second[r][v]) / 2)
        self.assertEqual(self.base, pretrain())

    def test_one_demonstration_and_retention(self):
        one = train(self.base, [DEMO])
        c, s = margins(one)
        self.assertAlmostEqual(c, 3.8283, places=4)
        self.assertAlmostEqual(s, 2.0194, places=4)
        self.assertAlmostEqual(c - s, 1.8089, places=4)
        self.assertEqual(one["student"], self.base["student"])
        self.assertEqual(one["Ice"], self.base["Ice"])
        for tag, expected in zip(TAGS, [(-2.0604, -5.8887, -5.8887), (-2.8837, -4.9031, -4.9031)]):
            self.assertEqual(greedy(one, tag), PLAIN)
            for text, value in zip((PLAIN, TECH, ICE), expected):
                self.assertAlmostEqual(score(one, tag, text), value, places=4)
            self.assertLess(score(one, tag, ICE), score(self.base, tag, ICE))

    def test_restoring_rows_and_matching_the_child_weight(self):
        one = train(self.base, [DEMO])
        shared = {**one, "child": self.base["child"]}
        tag = {**self.base, "child": one["child"]}
        self.assertEqual(margins(shared), (margins(one)[1],) * 2)
        self.assertAlmostEqual(margins(tag)[0], 1.9846, places=4)
        self.assertEqual(margins(tag)[1], 0)
        half = train(self.base, [DEMO], rate=0.5)
        self.assertAlmostEqual(margins(half)[1], 1.0473, places=4)
        self.assertLess(margins(train(self.base, PAIR_BATCH))[1], 0)

    def test_two_demonstrations_and_swapped_audiences(self):
        both = train(self.base, PAIR_BATCH)
        swapped = train(self.base, [("student", PLAIN), ("child", TECH)])
        c, s = margins(both)
        self.assertAlmostEqual(c, -s)
        self.assertAlmostEqual(c, .9278, places=4)
        self.assertAlmostEqual(c - s, 1.8556, places=4)
        for tag, preferred, other in (PAIR, REVERSE):
            opposite = "student" if tag == "child" else "child"
            self.assertEqual(greedy(both, tag), preferred)
            self.assertEqual(greedy(swapped, tag), other)
            for text, value in zip((preferred, other, ICE), (-3.1856, -4.1134, -5.1765)):
                actual = score(both, tag, text)
                self.assertAlmostEqual(actual, value, places=4)
                self.assertAlmostEqual(actual, score(swapped, opposite, text))
