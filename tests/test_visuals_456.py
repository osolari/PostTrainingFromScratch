"""Check the Chapter 4–6 graphics directly in their displayed units.

Use archived probabilities and trajectories, independent of the rendering and
training routines. The earlier control, PPO and DPO tests cover the long
training curves. Here we check additional bars, landmarks and both gains.
"""
import csv
import json
from math import fsum, log
from pathlib import Path
import re
from statistics import fmean
import unittest


BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference"


def diagram(chapter, name):
    path = BOOK / f"latex_book_skeleton/shared/figures/ch{chapter:02}/{name}.tex"
    return path.read_text(encoding="utf-8")


class VisualChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads((REF / "ch04/control.json").read_text())["tags"]["child"]
        cls.q = data["reference"]
        cls.menu_mass = data["mass"]
        cls.h = cls.q[0] + cls.q[3]
        cls.d = cls.q[3] / cls.h

    def test_signed_contributions(self):
        # Figure 4.6 uses the score of the opening logit at the reference.
        bars = re.findall(r"/([MOID]|\{\\rm sum\})/(-?[\d.]+)/", diagram(4, "sum"))
        self.assertEqual([k for k, value in bars], [*"MOID", r"{\rm sum}"])
        expected = [prob * log(weight) * ((i in (0, 3)) - self.h)
                    for i, (prob, weight) in enumerate(zip(self.q, (6, 2, 1, 36)))]
        for (_, value), exact in zip(bars, [*expected, fsum(expected)], strict=True):
            self.assertAlmostEqual(float(value), exact, delta=5e-6)

    def test_winner_costs_and_equal_odds(self):
        # Figure 4.13. Distinct scores increase in the order I, O, M, D.
        cumulative = 0.
        selection = 0.
        for i in (2, 1, 0, 3):
            p = self.q[i]
            winner = (cumulative + p) ** 5 - cumulative ** 5
            selection += winner * log(winner / p)
            cumulative += p
        conditioning = -log(self.menu_mass)
        for value in (selection, conditioning, selection + conditioning):
            self.assertIn(f"${value:.5f}$", diagram(4, "support").split(r"\caption")[0])

        # Figure 4.16. One unit of inverse price occupies 28.6 mm.
        t = log(self.q[0] / self.q[3]) / log(6)
        tilted = [a * b**t for a, b in zip(self.q, (6, 2, 1, 36))]
        self.assertAlmostEqual(tilted[0], tilted[-1])
        x, y = re.search(r"\\fill\[Ink\] \(([\d.]+),([\d.]+)\)", diagram(4, "crossing")).groups()
        self.assertAlmostEqual(float(x), 28.6 * t, delta=.000501)
        self.assertAlmostEqual(float(y), 50 * tilted[0] / fsum(tilted), delta=.000501)

    def test_clipped_surrogate_and_population_gain(self):
        # Figure 5.12. Both gains are shown in reward units, at fixed root.
        paths = re.findall(r"plot coordinates \{([^}]+)\}", diagram(5, "plateau"))
        clip, true = [re.findall(r"\(([\d.]+),(-?[\d.]+)\)", s) for s in paths]
        self.assertEqual(len(clip), 65)
        d0 = self.d
        for (x, clipped), (u, actual) in zip(clip, true, strict=True):
            self.assertEqual(x, u)
            d = float(x) / 190
            # At the fork, the positive and negative terms clip on opposite sides.
            surrogate = log(6) * ((1 - d0) * min(d, 1.2 * d0)
                                  - d0 * max(1 - d, .8 * (1 - d0)))
            kl = d * log(d / d0) + (1 - d) * log((1 - d) / (1 - d0))
            gain = (d - d0) * log(6) - kl
            self.assertAlmostEqual(float(clipped), 170 * self.h * surrogate, delta=.00051)
            self.assertAlmostEqual(float(actual), 170 * self.h * gain, delta=.00051)

    def test_ratio_steps_and_ice_masses(self):
        # Figure 5.15. The transcript stores each ratio to five decimals.
        lines = (REF / "ch05/step_05_train.txt").read_text().splitlines()
        rows = [list(map(float, row.split("root ratios")[1].split()))
                for row in lines if "root ratios" in row]
        self.assertEqual(len(rows), 4)
        paths = re.findall(r"\(0,0\)--(.+?);", diagram(5, "ratios"))
        for path, values in zip(paths, zip(*rows), strict=True):
            pts = re.findall(r"\((\d+),(-?[\d.]+)\)", path)
            for j, ((x, y), ratio) in enumerate(zip(pts, values, strict=True), 1):
                self.assertEqual(int(x), j * 25)
                self.assertAlmostEqual(float(y), 80 * (ratio - 1), delta=.00091)
                self.assertEqual(abs(ratio - 1) > .2, j == 4)

        # Figure 5.20. Aggregate only the final round of each training seed.
        with (REF / "ch05/study.csv").open(newline="") as f:
            final = [r for r in csv.DictReader(f) if r["round"] == "16"]
        values = [self.q[2]]
        for arm in ("four", "mix"):
            ice = [float(r["ice"]) for r in final if r["arm"] == arm]
            self.assertEqual(len(ice), 16)
            values.append(fmean(ice))
        for v in values:
            self.assertIn(f"/{v:.5f}/".replace("/0.", "/."), diagram(5, "ice"))

    def test_held_out_echo(self):
        # Figure 6.23. Normalize policy odds alone for generation, then
        # reference-correct them for the inferred win probability at beta=1.
        with (REF / "ch06/trace.csv").open(newline="") as f:
            final = {r["model"]: r for r in csv.DictReader(f) if r["step"] == "256"}
        bars = re.findall(r"/(\w+)/([\d.]+)/([\d.]+)", diagram(6, "judge"))
        self.assertEqual({name.lower() for name, win, gen in bars}, set(final))
        for name, win, gen in bars:
            row = final[name.lower()]
            m, d = float(row["M"]), float(row["D"])
            compare = (m * self.q[3]) / (m * self.q[3] + d * self.q[0])
            self.assertAlmostEqual(float(win), compare, delta=5e-6)
            self.assertAlmostEqual(float(gen), m / (m + d), delta=5e-7)
