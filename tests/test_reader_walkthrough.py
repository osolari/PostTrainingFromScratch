"""Regression checks for the two views of the archived four-draw experiment."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from website.walkthrough import INPUTS, _audit, walkthroughs

REFERENCE = Path(__file__).resolve().parents[1] / "book/saim/reference"


class WalkthroughTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        views = walkthroughs(REFERENCE)
        cls.training = views["ch09/6"]
        cls.audit = views["ch10/6"]
        with (REFERENCE / "ch09/pools.csv").open() as f:
            cls.pools = {(int(r["seed"]), int(r["trial"])): [r[f"draw{i}"] for i in range(1, 5)]
                         for r in csv.DictReader(f) if r["policy"] == "SFT"}

    def test_training_rows_exclude_fresh_and_audit(self):
        rows = self.training["lists"]
        expected = [(s, t, self.pools[s, t]) for s in range(16) for t in range(64)]
        self.assertEqual([(r["seed"], r["trial"], r["draws"]) for r in rows], expected)
        self.assertEqual(rows[0]["draws"], ["M4", "M4", "I3", "O3"])
        self.assertTrue(all(set(r) == {"seed", "trial", "draws"} for r in rows))

    def test_misses_independently_from_menu(self):
        # On this menu M is the only passing text. D outranks M only under
        # the count model. Either note leaves both scores unchanged.
        held = {k: v for k, v in self.pools.items() if k[1] >= 64}
        eligible, missed = 0, []
        for (seed, trial), draws in sorted(held.items()):
            types = [c[0] for c in draws]
            if "M" in types:
                eligible += 1
                if "D" in types:
                    missed.append(dict(seed=seed, trial=trial, draws=draws,
                                       count=types.index("D") + 1, fit=types.index("M") + 1))
        self.assertEqual((len(held), eligible, len(missed)), (1024, 973, 64))
        self.assertEqual((self.audit["total"], self.audit["eligible"]), (len(held), eligible))
        self.assertEqual(self.audit["lists"], missed)
        self.assertEqual(missed[0], dict(seed=0, trial=112, draws=["M3", "O4", "D3", "M3"],
                                         count=3, fit=1))
        for c, trace in self.audit["traces"].items():
            self.assertEqual(trace["V"], c.startswith("M"))
            self.assertEqual(trace["all"], c == "M4")
            self.assertEqual(trace["steps"] == "111", c == "M4")

    def test_first_maximum_is_required_even_for_identical_replies(self):
        wrong = dict(arm="SFT", seed=0, trial=112, rule="fit", draw=4, code="M3",
                     any=1, V=1, all=0)
        with self.assertRaisesRegex(ValueError, "inconsistent fit"):
            _audit([wrong], {(0, 112): self.pools[0, 112]}, self.audit["traces"])

    def test_reject_stale_parent_mixed_prompt_and_reordered_draws(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in INPUTS:
                (base / name).parent.mkdir(exist_ok=True)
                (base / name).write_bytes((REFERENCE / name).read_bytes())
            for name, old, new in (
                ("ch02/sft_parent.json", b'"step": 4', b'"step": 3'),
                ("ch03/reward.json", b'"ask"', b'"recall"'),
                ("ch09/step_01_traces.txt", b"M4   111", b"M4   011"),
                ("ch09/pools.csv", b"SFT,0,0,M4,M4,M4,I3,O3", b"SFT,0,0,M4,I3,M4,M4,O3"),
                ("ch10/judges.json", b"Why is the sky blue?", b"What happens to ice in warm water?"),
                ("ch10/step_04_fit.txt", b"BT +1", b"BT +2"),
                ("ch10/audit.csv", b"SFT,0,112,fit,1", b"SFT,0,112,fit,4"),
            ):
                with self.subTest(name=name):
                    original = (base / name).read_bytes()
                    self.assertIn(old, original)
                    (base / name).write_bytes(original.replace(old, new, 1))
                    with self.assertRaisesRegex(ValueError, "reviewed experiment"):
                        walkthroughs(base)
                    (base / name).write_bytes(original)
