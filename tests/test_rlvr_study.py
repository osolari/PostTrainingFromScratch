"""Check Chapter 8's group signal, rollout controls and matched replay."""
import csv
from itertools import product
from math import fsum, log, prod, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev
import sys
import tempfile
import unittest
from unittest.mock import patch

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
ARCHIVE = BOOK / "reference"
sys.path.insert(0, str(BOOK / "ch08/01_main-chapter-code"))
from step_01_contract import game, logits
from step_03_bonus import payments
from step_04_signal import binary_mean, difficulty, initial, silent
from step_04_grpo import group, grpo
from step_05_protocol import Config, PLANS, Plan, partitions, setup, variant
from step_06_swap import paired, previous, study, transfer, verify, write

# Equal letters denote equal payments, in leaf order M, O, I, D.
CLASSES = dict(count="MOID", strict="MXXX", loose="MXXM",
               length="MMMD", bonus="MXXD")


def tempered(p):
    """Apply temperature separately at the root and at the repeat fork."""
    m, o, i, d = (x**(1/1.3) for x in p)
    h = (p[0]+p[3])**(1/1.3)
    return tuple(x/(h+o+i) for x in (h*m/(m+d), o, i, h*d/(m+d)))


class GroupSignal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = game()
        cls.rewards = payments(cls.task)

    def test_binary_formula_against_exact_group_enumeration(self):
        t = self.task
        # Include both constant verifiers and a second, more balanced fork.
        for b in (t.q, (.25, .125, .375, .25)):
            for r in product((0, 1), repeat=4):
                for n in (2, 8):
                    with self.subTest(b=b, r=r, n=n):
                        p = fsum(x for x, v in zip(b, r) if v)
                        tie, gradient = initial(t._replace(q=b), r, n)
                        self.assertAlmostEqual(tie, p**n + (1-p)**n, delta=1e-13)
                        formula = binary_mean(b, t.tokens, r, n)
                        for a, y in zip(formula, gradient, strict=True):
                            self.assertAlmostEqual(a, y, delta=1e-13)

    def test_ties_and_hidden_disagreement(self):
        t = self.task
        strict = t._replace(r=self.rewards["strict"])
        loose = t._replace(r=self.rewards["loose"])

        def mass(ids):
            return prod(t.q[j] for j in ids)

        for n in (2, 4):
            groups = list(product(range(4), repeat=n))
            for rule, labels in CLASSES.items():
                expected = fsum(mass(ids) for ids in groups
                                if len({labels[j] for j in ids}) == 1)
                self.assertAlmostEqual(silent(t.q, self.rewards[rule], n), expected)
            changed = fsum(mass(ids) for ids in groups
                           if group(strict, ids) != group(loose, ids))
            d = t.q[3]
            self.assertAlmostEqual(changed, 1-(1-d)**n-d**n, delta=1e-14)

    def test_two_reply_repeat_derivative(self):
        b = self.task.q
        d = b[3]/(b[0]+b[3])
        size = (d/6+(1-d)/7)/2
        for name, expected in (("strict", -size), ("loose", 0.), ("count", size)):
            t = self.task._replace(r=self.rewards[name])
            _, g, flat = grpo(t, b, b, group(t, (0, 3)))
            self.assertEqual(flat, 0)
            self.assertAlmostEqual(g[4], expected, delta=1e-14)

    def test_difficulty_and_invalid_budgets(self):
        for p in (0., .01, .1, .5, .9, .99, 1.):
            exact, sampled = difficulty(p)
            self.assertAlmostEqual(exact, p**8+(1-p)**8)
            self.assertLessEqual(abs(sampled-exact), 5*sqrt(exact*(1-exact)/4096))
        for args in [(-.1,), (1.1,), (.5, 1), (.5, 8, 0)]:
            with self.assertRaises(ValueError):
                difficulty(*args)


class RewardStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = game()
        cls.runs = study()

    def test_archive_and_chapter_seven_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "swap.csv"
            write(path, self.runs)
            self.assertEqual(path.read_bytes(), (ARCHIVE/"ch08/swap.csv").read_bytes())
            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3072)
        old = previous(ARCHIVE/"ch07/groups.csv")
        self.assertEqual(len(old), 256)
        for row in rows:
            if row["arm"] == "count":
                ref = old[int(row["seed"]), int(row["block"])]
                for key in ("draws", "tokens", "steps", "caps", "flat", "peak",
                            "M", "O", "I", "D", "kl", "count"):
                    self.assertEqual(row[key], ref["reward" if key == "count" else key])

    def check_budget(self, row, draws):
        arm = row["arm"]
        n = {"small": 4, "large": 16}.get(arm, 8)
        groups = [draws[j:j+n] for j in range(0, 32, n)]
        labels = dict(zip("MOID", CLASSES[row["rule"]]))
        ties = sum(len({labels[x] for x in g}) == 1 for g in groups)
        cut = draws.count("D") if arm in ("skip", "cut") else 0
        drop = {"mixed": ties, "skip": sum("D" in g for g in groups)}.get(arm, 0)
        self.assertEqual((row["groups"], row["ties"]), (32//n, ties))
        self.assertEqual((row["cuts"], row["tokens"]), (cut, 6*32+draws.count("D")-cut))
        self.assertEqual((row["dropped"], row["steps"]), (drop*n, 4*((32-drop*n)//8)))
        self.assertLessEqual(row["caps"], row["steps"])

    def check_metrics(self, row, before, p):
        self.assertGreater(min(p), 0.)
        self.assertAlmostEqual(fsum(p), 1.)
        for key, a, b in (("peak", before, p), ("kl", p, self.task.q)):
            self.assertAlmostEqual(row[key], fsum(x*log(x/y) for x, y in zip(a, b)))
        score = fsum(x*log(y) for x, y in zip(p, (6, 2, 1, 36)))
        self.assertAlmostEqual(row["count"], score)

    def test_sampling_and_budget_for_every_block(self):
        controls = {"small", "large", "warm", "cut", "skip", "mixed", "stages"}
        self.assertEqual(set(self.runs), set(CLASSES) | controls)
        for arm, runs in self.runs.items():
            self.assertEqual(set(runs), set(range(16)))
            for seed, run in runs.items():
                self.assertEqual(len(run), 16)
                before = self.task.q
                for k, row in enumerate(run):
                    self.assertEqual((row["arm"], row["seed"], row["block"]),
                                     (arm, seed, k+1))
                    rule = arm if arm in CLASSES else "strict"
                    if arm == "stages" and k < 8:
                        rule = "loose"
                        self.assertEqual(dict(row, arm="loose"), self.runs["loose"][seed][k])
                    self.assertEqual(row["rule"], rule)
                    weights = tempered(before) if arm == "warm" else before
                    rng = Random(f"ppo:{seed}:{k}:draw")
                    draws = "".join(rng.choices("MOID", weights=weights, k=32))
                    self.assertEqual(row["draws"], draws)
                    self.check_budget(row, draws)
                    p = tuple(row[key] for key in "MOID")
                    self.check_metrics(row, before, p)
                    before = p

    def test_tempered_behavior_is_frozen_for_four_passes(self):
        t, cut, plan, _ = setup(self.task, "warm", 0)
        with patch("step_05_protocol.grpo", wraps=grpo) as update:
            variant(t, logits(t.q), Config(), 0, cut, plan)
        self.assertEqual(update.call_count, 16)
        for call in update.call_args_list:
            task, behavior, _, _ = call.args
            self.assertEqual(task.q, self.task.q)
            for x, y in zip(behavior, tempered(t.q), strict=True):
                self.assertAlmostEqual(x, y, delta=1e-14)
        first = update.call_args_list[0].args[2]
        for x, y in zip(first, t.q, strict=True):
            self.assertAlmostEqual(x, y, delta=1e-14)
        self.assertNotEqual(first, update.call_args_list[-1].args[2])

    def test_truncation_and_filtering(self):
        # A positive loose reward must disappear when D loses its stop.
        with patch.dict(PLANS, test=Plan(rule="loose", limit=6)):
            t, cut, plan, _ = setup(self.task, "test", 0)
        self.assertEqual(cut, (False, False, False, True))
        self.assertEqual(t.tokens[3], self.task.tokens[3][:-1])
        self.assertEqual(t.r, (1, 0, 0, 0))
        for size, ids in [(1, (0,)), (8, (0,)*7)]:
            with self.assertRaises(ValueError):
                partitions(t, ids, cut, Plan(size=size))
        z = logits(t.q)
        with patch("step_05_protocol.draw", return_value=(3,)*32):
            for drop in ("tie", "cut"):
                out = variant(t, z, Config(), 0, cut, plan._replace(drop=drop))
                self.assertEqual(out, (z, (3,)*32, 0, 0, 0))
        with patch("step_05_protocol.draw", return_value=(3,)*4 + (0,)*28):
            with self.assertRaisesRegex(ValueError, "full minibatches"):
                variant(t, z, Config(), 0, cut, Plan(size=4, drop="cut"))

    def test_matched_differences_and_transfer(self):
        for runs in self.runs.values():
            sky, ice = transfer(self.task, runs)
            self.assertAlmostEqual(sky, fmean(run[-1]["M"] for run in runs.values()))
            self.assertAlmostEqual(ice, fmean(run[-1]["I"] for run in runs.values()))
            other = self.runs["strict"]
            for key in ("M", "D"):
                diff = [runs[i][-1][key] - other[i][-1][key] for i in range(16)]
                mean, se = paired(runs, dict(reversed(other.items())), key)
                self.assertAlmostEqual(mean, fmean(diff))
                self.assertAlmostEqual(se, stdev(diff)/4)
        with self.assertRaises(ValueError):
            paired({0: []}, {0: []})
        with self.assertRaises(ValueError):
            paired({0: [], 1: []}, {1: [], 2: []})

    def test_incomplete_or_corrupt_replay(self):
        source = ARCHIVE / "ch07/groups.csv"
        header, *rows = source.read_text().splitlines()
        rows = [s for s in rows if s.startswith("GRPO,")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "groups.csv"
            for bad, error in [(rows[1:], "incomplete"), (rows+[rows[0]], "duplicate")]:
                path.write_text("\n".join([header, *bad])+"\n")
                with self.assertRaisesRegex(ValueError, error):
                    previous(path)
        row = self.runs["count"][0][0]
        old = previous(source)[0, 1]
        for bad in (dict(old, draws="M"*32), dict(old, reward="nan"), dict(old, kl="0")):
            with self.assertRaises(ValueError):
                verify(row, bad)
        with self.assertRaises(ValueError):
            verify(dict(row, M=float("nan")), old)


if __name__ == "__main__":
    unittest.main()
