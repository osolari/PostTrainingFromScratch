"""Check Chapter 6 TikZ coordinates against the recorded DPO and PPO runs."""
import csv
from math import log
from pathlib import Path
import re
from statistics import fmean
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
FIG = BOOK / "latex_book_skeleton/shared/figures/ch06"
REF = BOOK / "reference"


def curves(name):
    """Read the raw (step, value) pairs, before TikZ applies the axis scales."""
    text = (FIG / name).read_text()
    for path in re.findall(r"plot coordinates \{([^}]+)\}", text):
        yield [(int(k), float(v)) for k, v in
               (point.strip("()").split(",") for point in path.split())]


class DPOPlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (REF / "ch06/trace.csv").open(newline="") as f:
            cls.trace = {(r["model"], int(r["step"])):
                         {key: float(r[key]) for key in "MOID"}
                         for r in csv.DictReader(f)}

    def test_absolute_log_probabilities_and_relative_margin(self):
        log_o, log_i, margins = curves("drift.tex")
        q = self.trace["tree", 0]
        for k, (o, i, m) in enumerate(zip(log_o, log_i, margins, strict=True)):
            p = self.trace["tree", k]
            self.assertEqual((o[0], i[0], m[0]), (k, k, k))
            self.assertAlmostEqual(o[1], log(p["O"]), delta=5.01e-7)
            self.assertAlmostEqual(i[1], log(p["I"]), delta=5.01e-7)
            relative = log(p["O"] / p["I"]) - log(q["O"] / q["I"])
            self.assertAlmostEqual(m[1], relative, delta=5.01e-7)
            if k:
                self.assertLess(o[1], log_o[k-1][1])
                self.assertLess(i[1], log_i[k-1][1])
                self.assertGreater(m[1], margins[k-1][1])
        self.assertEqual(len(margins), 17)

    def test_echo_trajectories_share_the_reference(self):
        names = ["tree", "flat", "tied"]
        for model, path in zip(names, curves("paths.tex"), strict=True):
            self.assertEqual(self.trace[model, 0], self.trace["tree", 0])
            self.assertEqual(len(path), 65)
            for k, (step, echo) in enumerate(path):
                self.assertEqual(k, step)
                self.assertAlmostEqual(echo, self.trace[model, k]["D"], delta=5.01e-7)

    def test_hits_and_echoes_at_256_updates(self):
        text = (FIG / "outcomes.tex").read_text()
        rows = re.findall(r"(\d+)/(\w+)/\w+/([0-9.]+)/([0-9.]+)", text)
        with (REF / "ch05/study.csv").open(newline="") as f:
            runs = [r for r in csv.DictReader(f)
                    if r["arm"] == "four" and int(r["round"]) == 16]
        self.assertCountEqual([int(r["seed"]) for r in runs], range(16))
        # Only D takes a seventh prediction, so its mass is mean length minus six.
        ppo = {"M": fmean(float(r["hit"]) for r in runs),
               "D": fmean(float(r["length"]) - 6 for r in runs)}
        expected = {"SFT": self.trace["tree", 0], "Tree": self.trace["tree", 256],
                    "Flat": self.trace["flat", 256], "Tied": self.trace["tied", 256],
                    "PPO": ppo}
        self.assertEqual([name for _, name, _, _ in rows], list(expected))
        for j, (y, name, hit, echo) in enumerate(rows):
            self.assertEqual(int(y), 32-8*j)
            self.assertAlmostEqual(float(hit), expected[name]["M"], delta=5.01e-6)
            self.assertAlmostEqual(float(echo), expected[name]["D"], delta=5.01e-6)
