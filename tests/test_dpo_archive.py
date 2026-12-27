"""Check every saved DPO iterate, the two optimizer constraints and KL split."""
import csv
import json
from math import exp, expm1, fsum, log
from pathlib import Path
import sys
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference"
sys.path.insert(0, str(BOOK / "ch06/01_main-chapter-code"))
from step_04_cache import caches, edges, snapshot
from step_05_drift import runs


def div(p, q):
    return fsum(x*log(x/y) for x, y in zip(p, q, strict=True))


class SavedDirectFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache, cls.rows = caches(), edges()
        cls.fits = runs(cls.cache, cls.rows)
        cls.q = cls.cache["child"].q

    def test_all_measurements_and_checkpoint(self):
        with (REF / "ch06/trace.csv").open() as f:
            stored = list(csv.DictReader(f))
        self.assertEqual(len(stored), 3*257)
        for row, (name, k) in zip(stored, ((name, k)
                for name in ("tree", "flat", "tied") for k in range(257)), strict=True):
            self.assertEqual((row["model"], int(row["step"])), (name, k))
            _, loss, p = self.fits[name][1][k]
            for key, v in zip(("loss", *"MOID"), (loss, *p), strict=True):
                self.assertAlmostEqual(float(row[key]), v, delta=1e-11)
        saved = json.loads((REF / "ch06/dpo.json").read_text())
        actual = snapshot(self.cache, self.rows, self.fits["tree"][0])
        for field in ("reference", "policy"):
            left, right = saved.pop(field), actual.pop(field)
            self.assertEqual(left.keys(), right.keys())
            for tag in right:
                for x, y in zip(left[tag], right[tag], strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-12)
        for x, y in zip(saved.pop("delta"), actual.pop("delta"), strict=True):
            self.assertAlmostEqual(x, y, delta=1e-12)
        self.assertEqual(saved, actual)

    def test_discrete_tree_identity_and_flat_limit(self):
        # Reconstruct root offsets from probabilities and conserved logit sum.
        def coords(p):
            m, o, i, d = p
            root = [log(m+d), log(o), log(i)]
            return root[0]-fsum(root)/3, log(m/d), d/(m+d)

        prev = coords(self.q)
        drift = 0.
        for _, _, p in self.fits["tree"][1][1:]:
            a, b, d = prev
            prev = coords(p)
            da, db = prev[0]-a, prev[1]-b
            self.assertAlmostEqual(db, 2*d*da, delta=4e-15)
            excess = exp(b)*(expm1(db)-db)
            self.assertGreaterEqual(excess, -1e-20)
            self.assertAlmostEqual(db+exp(prev[1])-exp(b)-2*da,
                                   excess, delta=2e-13)
            drift += excess
        self.assertAlmostEqual(drift, .00766347347, delta=1e-10)
        q = self.q
        expected = q[3]/(q[3]+(6*q[0]+2*q[1]+q[2])/12**(1/3))
        self.assertAlmostEqual(self.fits["flat"][1][-1][2][3], expected, delta=1e-12)

    def test_echo_contribution_to_gap(self):
        u = json.loads((REF / "ch04/control.json").read_text())["tags"]["child"]["optimum"]
        v = [x/(1-u[3]) for x in u[:3]]
        for _, trace in self.fits.values():
            for k, _, p in trace:
                t = p[3]
                c = [x/(1-t) for x in p[:3]]
                echo = div([t, 1-t], [u[3], 1-u[3]])
                residual = (1-t)*div(c, v)
                self.assertAlmostEqual(div(p, u), echo + residual, delta=1e-13)
                if k == 256:
                    self.assertLess(abs(residual), 1e-12)
