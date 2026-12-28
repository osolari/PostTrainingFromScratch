"""C022. Recover the critic-free trajectories and probe numerical boundaries."""
import csv
from fractions import Fraction
import json
from math import exp, fsum, hypot, log, sqrt, ulp
from pathlib import Path
from random import Random
import sys
import unittest
from unittest.mock import patch

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference"
sys.path.insert(0, str(BOOK / "ch09/01_main-chapter-code"))
from step_01_traces import game
from step_03_rloo import loo
from step_04_grpo import grpo, standard
from step_02_extract import grade
from step_04_signal import binary_mean
from step_05_protocol import PLANS, Plan, setup
from step_06_swap import paired
from step_02_futures import probe, suffixes
from step_04_search import choose, law
from step_05_limits import take


class Boundaries(unittest.TestCase):
    def test_center_before_averaging(self):
        self.assertEqual(loo([.1]*3), (0.,)*3)
        gap = ulp(1.)
        pay = [1+gap]*7 + [1.]
        for w in loo(pay)[:-1]:
            self.assertAlmostEqual(w/gap, 1/7)
        self.assertEqual(loo(pay)[-1], -gap)
        for group in (pay, [1e-200]*7+[0.]):
            z = standard(group)
            self.assertAlmostEqual(fsum(z), 0.)
            self.assertAlmostEqual(z[-1], -sqrt(7))
        for fn in (loo, standard):
            for bad in (float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    fn([1., bad, 1.])

    def test_one_prediction_has_no_fork_derivative(self):
        base = game()
        with patch.dict(PLANS, probe=Plan(limit=1)):
            task = setup(base, "probe", 0)[0]
        p = (.32, .3, .28, .1)
        # An unfinished, uniformly unpaid group has just the opening penalty.
        h = .42
        ratio = (task.q[0]+task.q[3])/h
        val, g, _ = grpo(task, task.q, p, [(0,0.), (3,0.)])
        self.assertAlmostEqual(val, log(ratio)+1-ratio)
        self.assertAlmostEqual(g[0], (ratio-1)*(1-h))
        self.assertEqual(g[3:], (0., 0.))
        with patch.dict(PLANS, probe=Plan(limit=0)):
            with self.assertRaises(ValueError):
                setup(base, "probe", 0)

    def test_fraction_comparison_has_both_endpoints(self):
        for x in ("0.09", "0.11"):
            self.assertTrue(grade(x, target=.1, tol=.01).correct)
        for x in ("0.089999999999999999", "0.110000000000000001"):
            self.assertFalse(grade(x, target=.1, tol=.01).correct)
        self.assertFalse(grade("0.10000000000000001", target=.1).correct)
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                grade("2", tol=bad)

    def test_binary_contrast_requires_binary_values_and_matched_paths(self):
        task = game()
        for paths, values in ((task.tokens, task.r), (task.tokens, (1,0,0)),
                              (task.tokens[:-1], (1,0,0,0))):
            with self.assertRaises(ValueError):
                binary_mean(task.q, paths, values)

    def test_seed_identity_and_budget_precede_the_contrast(self):
        runs = {s: [dict(seed=s, block=i, M=.5) for i in range(1,17)] for s in (0,1)}
        self.assertEqual(paired(runs, runs), (0., 0.))
        for bad in (runs[0][:-1], runs[0][::-1], runs[1], []):
            with self.assertRaises(ValueError):
                paired(runs, {0: bad, 1: runs[1]})

    def test_rare_best_level_survives_the_cdf_difference(self):
        for x in (1e-18, 1e-200):
            p = (x,.4,.3,.3)
            expected = float(1-(1-Fraction(x))**4)
            selected = law(p, "strict", 4)
            self.assertAlmostEqual(probe(p, (), 4, 1)[2]/expected, 1.)
            self.assertAlmostEqual(selected["M4"]/expected, .75)
            self.assertAlmostEqual(selected["M3"]/expected, .25)
        for x in (-.1, float("nan")):
            with self.assertRaises(ValueError):
                suffixes((.3,.4,.3,x), ("Air",))

    def test_reserve_precedes_the_next_draw(self):
        draws = iter(("D4","M3","O4","M4"))
        self.assertEqual(take(draws, "strict", 8), ((),0))
        kept, cost = take(draws, "strict", 32)
        self.assertEqual(cost, 25)
        self.assertEqual(next(draws), "M4")
        self.assertEqual(choose(iter(kept), "strict"), "M3")
        self.assertEqual(choose(iter(kept), "vote"), "D4")


# Independent replay. Keep the two softmaxes as five probabilities and apply
# ascent multiplicatively. Use no optimizer or policy functions from the book.
VISITS = ((0,3), (1,), (2,), (0,4))
COUNT = (log(6), log(2), 0., log(36))
PAY = dict(count=COUNT, strict=(1,0,0,0), loose=(1,0,0,1),
           length=(1,1,1,0), bonus=(1.1,.1,.1,1))


def normalize(v):
    return [x / fsum(v[:3] if j < 3 else v[3:]) for j,x in enumerate(v)]


def leaves(p):
    return p[0]*p[3], p[1], p[2], p[0]*p[4]


def update(p, q, old, data, arm):
    # Each observed decision contributes its partial derivative with respect
    # to its log probability. Apply the log-softmax Jacobian once per row.
    d = [0.]*5
    for i, a in data:
        divisor = (1 if arm in ("RLOO","sum") else 6
                   if arm in ("cut","skip","six") else 6+(i == 3))
        for j in VISITS[i]:
            if arm == "RLOO":
                d[j] += a
            else:
                rho = p[j]/old[j]
                flat = (a > 0 and rho > 1.2) or (a < 0 and rho < .8)
                d[j] += ((0. if flat else a*rho) + q[j]/p[j]-1)/divisor
    g = [(v-p[j]*fsum(d[:3] if j < 3 else d[3:]))/8 for j,v in enumerate(d)]
    rate = .125/max(.5, hypot(*g))
    return normalize([x*exp(rate*y) for x,y in zip(p,g)])


def batches(ids, pay, arm, seed, block):
    size = dict(small=4,large=16).get(arm,8)
    batch = []
    for start in range(0,32,size):
        group = ids[start:start+size]
        r = [pay[i] for i in group]
        if (arm == "skip" and 3 in group) or (arm == "mixed" and len(set(r)) == 1):
            continue
        # Pairwise squared differences give the population variance.
        sd = sqrt(fsum((a-b)**2 for j,a in enumerate(r) for b in r[:j]))/size
        batch.extend((i, (pay[i]-fsum(r)/size)/sd if sd else 0.) for i in group)
    order = Random(f"ppo:{seed}:{block}:order")
    for _ in range(4):
        order.shuffle(batch)
        for j in range(0,len(batch),8):
            yield batch[j:j+8]


class Trajectory(unittest.TestCase):
    def test_all_critic_free_blocks(self):
        m,o,i,d = json.loads((REF/"ch04/control.json").read_text())["tags"]["child"]["reference"]
        q = [m+d,o,i,m/(m+d),d/(m+d)]
        seen = set()
        for path in ("ch07/groups.csv", "ch08/swap.csv"):
            with (REF/path).open(newline="") as stream:
                for row in csv.DictReader(stream):
                    arm, seed = row["arm"], int(row["seed"])
                    if arm == "PPO":
                        continue
                    k = int(row.get("round") or row["block"])-1
                    if k == 0:
                        p = q
                    seen.add((path,arm,seed,k))
                    rng = Random(f"ppo:{seed}:{k}:draw")
                    ids = ["MOID".index(c) for c in row["draws"]]
                    if arm in ("RLOO", "fresh"):
                        for j in range(0,32,8):
                            group = ids[j:j+8]
                            b = leaves(p)
                            self.assertEqual(rng.choices(range(4), b, k=8), group)
                            if arm == "RLOO":
                                r = [COUNT[i]-log(b[i]/leaves(q)[i]) for i in group]
                                weights = [a-fsum(r[:t]+r[t+1:])/7 for t,a in enumerate(r)]
                            else:
                                r = [COUNT[i] for i in group]
                                mean = fsum(r)/8
                                sd = sqrt(fsum((x-mean)**2 for x in r)/8)
                                weights = [(x-mean)/sd if sd else 0. for x in r]
                            p = update(p,q,p,zip(group,weights),arm)
                    else:
                        old = normalize([x**(1/1.3) for x in p]) if arm == "warm" else p
                        self.assertEqual(rng.choices(range(4),leaves(old),k=32),ids)
                        rule = arm if arm in PAY else "strict"
                        if arm in ("GRPO", "sum", "six"):
                            rule = "count"
                        if arm == "stages" and k < 8:
                            rule = "loose"
                        if "rule" in row:
                            self.assertEqual(rule, row["rule"])
                        for batch in batches(ids,PAY[rule],arm,seed,k):
                            p = update(p,q,old,batch,arm)
                    for c,x in zip("MOID",leaves(p)):
                        self.assertAlmostEqual(x,float(row[c]),delta=1e-11,
                                               msg=(arm,seed,k,c))
        self.assertEqual(len(seen), (5+12)*16*16)
