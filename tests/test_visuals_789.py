"""Recompute plotted statistics from the frozen menu and chapter records."""
import csv
import json
from math import exp, factorial, fsum, log, prod, sqrt
from pathlib import Path
from random import Random
import re
from statistics import fmean
import unittest


BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference"
FIG = BOOK / "latex_book_skeleton/shared/figures"
Q = json.loads((REF / "ch04/control.json").read_text())["tags"]["child"]["reference"]
M, O, I, D = Q
H = M + D
D_FORK = D / H
COUNT = (log(6), log(2), 0, log(36))
OPEN_SCORE = (1-H, -H, -H, 1-H)
REPEAT_SCORE = (-D_FORK, 0, 0, 1-D_FORK)


def figure(ch, name):
    return (FIG / f"ch{ch:02}" / (name + ".tex")).read_text()


def groups():
    """Enumerate unordered groups with their multinomial probabilities."""
    for m in range(9):
        for o in range(9-m):
            for i in range(9-m-o):
                n = m, o, i, 8-m-o-i
                mass = factorial(8) * prod(p**k / factorial(k) for p, k in zip(Q, n))
                yield n, mass


def standardized(reward, score, by_length):
    x = [s/t if by_length else s for s, t in zip(score, [6, 6, 6, 7])]
    terms = []
    for n, mass in groups():
        if len({r for k, r in zip(n, reward) if k}) == 1:
            continue
        mean = fsum(k*r for k, r in zip(n, reward)) / 8
        sd = sqrt(fsum(k*(r-mean)**2 for k, r in zip(n, reward)) / 8)
        terms.append(mass * fsum(k*(r-mean)*v for k, r, v in zip(n, reward, x)) / (8*sd))
    return fsum(terms)


class VisualChecks(unittest.TestCase):
    def test_reward_and_covariance_curve(self):
        # Figure 7.4 uses one fixed reference and a unit KL price.
        normalizer = log(fsum(p*exp(r) for p, r in zip(Q, COUNT)))
        self.assertIn(f"F_u={normalizer:.5f}", figure(7, "equal"))
        # Figure 7.7 uses all five coordinates including the sibling logits.
        score = list(zip(OPEN_SCORE, (-O, 1-O, -O, -O), (-I, -I, 1-I, -I),
                         tuple(-s for s in REPEAT_SCORE), REPEAT_SCORE))
        norm = [fsum(s*s for s in v) for v in score]
        mass = fsum(p*w for p, w in zip(Q, norm))
        optimal = fsum(p*w*r for p, w, r in zip(Q, norm, COUNT)) / mass
        mean = fsum(p*r for p, r in zip(Q, COUNT))
        g2 = fsum(fsum(p*r*s for p, r, s in zip(Q, COUNT, coord))**2 for coord in zip(*score))
        tex = figure(7, "parabola")
        self.assertIn(f"{mass/8:.8f}*"[1:], tex)
        points = re.findall(r"([.\d]+)/([.\d]+)/(Zero|Optimal|Mean|Greedy)", tex)
        self.assertEqual(len(points), 4)
        for (x, y, _), b in zip(points, (0, optimal, mean, COUNT[0])):
            trace = (fsum(p*w*(r-b)**2 for p, w, r in zip(Q, norm, COUNT)) - g2) / 8
            self.assertAlmostEqual(float(x), b, places=5)
            self.assertAlmostEqual(float(y), trace, places=6)

    def test_rare_gradient_sign_and_contributions(self):
        rows = re.findall(r"(\d+)/([.\d]+)/([.\d]+)", figure(7, "missing"))
        self.assertEqual([int(row[0]) for row in rows], [2, 4, 8, 16])
        for size, no_echo, wrong in rows:
            n = int(size)
            self.assertAlmostEqual((1-D)**n, float(no_echo), places=6)
            self.assertAlmostEqual((1-D)**n - M**n - (O+I)**n, float(wrong), places=6)
        mean = D * (1-D_FORK) * COUNT[0]
        # Condition on no echo. The remaining three probabilities renormalize.
        negative = -D_FORK*M*(O*(COUNT[0]-COUNT[1])+I*COUNT[0])*(1-D)**6
        for value in (negative, mean-negative, mean):
            self.assertIn(f"{value:+.6f}", figure(7, "rare"))

    def test_repeat_gradient_before_and_after_normalization(self):
        slopes = figure(7, "slopes")
        def raw(score):
            return fsum(p*s*r for p, s, r in zip(Q, score, COUNT))
        slope = raw(REPEAT_SCORE) / raw(OPEN_SCORE)
        for label in ("PPO", "RLOO"):
            self.assertIn(f"/{slope:.5f}/{label}".replace("/0.", "/."), slopes)
        for length, label in ((False, "Standardized"), (True, "GRPO")):
            slope = standardized(COUNT, REPEAT_SCORE, length) / standardized(COUNT, OPEN_SCORE, length)
            self.assertIn(f"/{slope:.5f}/{label}".replace("/0.", "/."), slopes)
        payments = dict(Count=COUNT, Strict=(1, 0, 0, 0), Loose=(1, 0, 0, 1),
                        Length=(1, 1, 1, 0), Bonus=(1.1, .1, .1, 1))
        rows = re.findall(r"\d+/(\w+)/(-?[.\d]+)/", figure(8, "signs"))
        self.assertCountEqual([k for k, _ in rows], payments)
        for k, x in rows:
            self.assertAlmostEqual(float(x), 1000 * standardized(payments[k], REPEAT_SCORE, True), places=4)

    def test_conditional_vs_unconditional_points(self):
        with (REF / "ch07/groups.csv").open() as f:
            runs = [r for r in csv.DictReader(f) if r["round"] == "16"]
        dpo = json.loads((REF / "ch06/dpo.json").read_text())["policy"]["child"]
        rows = re.findall(r"\d+/(\w+)/([.\d]+)/([.\d]+)", figure(7, "results"))
        self.assertEqual(len(rows), 5)
        for name, hit, clean in rows:
            vectors = [Q] if name == "SFT" else [dpo] if name == "DPO" else [
                [float(r[k]) for k in "MOID"] for r in runs if r["arm"] == name]
            self.assertAlmostEqual(float(hit), fmean(p[0] for p in vectors), places=5)
            self.assertAlmostEqual(float(clean), fmean(p[0]/(p[0]+p[3]) for p in vectors), places=5)

    def test_shared_stream_and_interval_boundaries(self):
        with (REF / "ch08/swap.csv").open() as f:
            rows = {(r["arm"], r["block"]): r for r in csv.DictReader(f) if r["seed"] == "0"}
        stream = Random("ppo:0:1:draw")
        draws = [stream.random() for _ in range(32)]
        tex = figure(8, "streams")
        for arm in ("count", "strict"):
            bound = float(rows[arm, "1"]["M"])
            self.assertIn(f"{11000*(bound-.620):.3f}/{arm.title()}/{bound:.5f}".replace("/0.", "/."), tex)
        changed = [i for i, u in enumerate(draws, 1) if .62 < u < .63]
        self.assertEqual(changed, [27, 31])
        for i in changed:
            self.assertIn(f"{11000*(draws[i-1]-.620):.3f}/{i}", tex)
            self.assertEqual(rows["strict", "2"]["draws"][i-1], "M")
            self.assertEqual(rows["count", "2"]["draws"][i-1], "O")

    def test_search_mass_and_loss(self):
        for p in (.75*M, .25*M, 1-M, M):
            self.assertIn(f"{p*100:.2f}", figure(9, "mass"))
        for p in (H, 1-H, D_FORK, 1-D_FORK, M):
            self.assertIn(f"{p:.5f}"[1:], figure(9, "value"))
        coverage = 1-(1-M)**4
        count = (1-D)**4 - (O+I)**4
        for p in (coverage, count, coverage-count, 1-coverage):
            self.assertIn(f"{100*p:.2f}"+r"\%", figure(9, "loss"))
