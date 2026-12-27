"""Reconcile the saved PPO runs, exact evaluation and plotted coordinates."""
import csv
from math import exp, fsum, log, log10
from pathlib import Path
import re
from statistics import fmean
import sys
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference/ch05"
FIGURES = BOOK / "latex_book_skeleton/shared/figures/ch05"
sys.path.insert(0, str(BOOK / "ch05/01_main-chapter-code"))
from step_01_roles import game
from step_05_train import restore, start, train_round
from step_06_pipeline import ARMS, FIELDS, ROUNDS, SEEDS, series


def divergence(p, q):
    return fsum(x * log(x/y) for x, y in zip(p, q, strict=True))


def curves(name):
    tex = (FIGURES / name).read_text()
    for path in re.findall(r"plot coordinates \{([^}]+)\}", tex):
        yield [tuple(map(float, point[1:-1].split(","))) for point in path.split()]


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (REF / "study.csv").open(newline="") as f:
            cls.rows = list(csv.DictReader(f))
        cls.data = {(r["arm"], int(r["seed"]), int(r["round"])):
                    tuple(float(r[k]) for k in FIELDS) for r in cls.rows}

    def test_reproduce_each_policy_and_round(self):
        self.assertEqual((len(ARMS), SEEDS, ROUNDS), (6, 16, 16))
        self.assertEqual(len(self.rows), 6*16*17)
        count, guard = game(), game(rule="guard")
        for arm, cfg in ARMS.items():
            task = guard if arm == "guard" else count
            for seed in range(SEEDS):
                points = series(task, count, cfg._replace(seed=seed))
                for k, actual in enumerate(points):
                    saved = self.data[arm, seed, k]
                    for a, b in zip(actual, saved, strict=True):
                        self.assertAlmostEqual(a, b, delta=1e-10)

    def test_independent_reconstruction_from_three_columns(self):
        q = game().q
        for (arm, seed, k), row in self.data.items():
            reward, kl, length, m, clean, ice, gap = row
            d = length - 6.
            p = (m, 1-m-ice-d, ice, d)
            self.assertGreater(min(p), 0.)
            self.assertAlmostEqual(clean, m/(m+d), delta=5e-12)
            self.assertAlmostEqual(kl, divergence(p, q), delta=1e-11)
            r = (log(6), log(2), 0., 2*log(6))
            score = fsum(x*y for x, y in zip(p, r))
            self.assertAlmostEqual(reward, score, delta=5e-12)
            if arm == "guard":
                r = r[:3] + (0.,)
            # The regularized optimum is log Z. Mix reports the count gap.
            log_z = log(fsum(x*exp(y) for x, y in zip(q, r)))
            objective = fsum(x*y for x, y in zip(p, r)) - kl
            self.assertAlmostEqual(gap, log_z-objective, delta=1e-11)

    def test_saved_run_includes_the_trained_critic(self):
        task, saved, cfg = restore(REF / "ppo.json")
        self.assertEqual((saved.k, cfg), (16, ARMS["four"]))
        state = start(task)
        for _ in range(saved.k):
            state, _ = train_round(task, state, cfg)
        for actual, expected in zip(state.z+state.v, saved.z+saved.v, strict=True):
            self.assertAlmostEqual(actual, expected, delta=1e-10)

    def test_curves_match_mean_of_metrics(self):
        def means(arm, k, j):
            return fmean(self.data[arm, seed, k][j] for seed in range(SEEDS))

        limits = [(1.2, 2), (0, .4), (6, 6.2), (.5, .9), (.8, 1), (0, .2)]
        for j, (line, (lo, hi)) in enumerate(zip(
                curves("dashboard.tex"), limits, strict=True)):
            self.assertEqual(len(line), ROUNDS+1)
            for k, (x, y) in enumerate(line):
                self.assertAlmostEqual(x, 2.875*k)
                expected = 31*(means("four", k, j)-lo)/(hi-lo)
                self.assertAlmostEqual(y, expected, delta=.00051)
        arms = ["one", "four", "sixteen", "unclipped"]
        for arm, line in zip(arms, curves("gaps.tex"), strict=True):
            self.assertEqual(len(line), ROUNDS+1)
            for k, (x, y) in enumerate(line):
                self.assertAlmostEqual(x, 6.9*k)
                expected = 10*(5.5+log10(means(arm, k, -1)))
                self.assertAlmostEqual(y, expected, delta=.00051)
