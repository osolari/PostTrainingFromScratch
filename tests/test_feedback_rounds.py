"""Check the feedback loops and replay every selection from Chapter 9's lists."""
import csv
from itertools import combinations, product
import json
from math import fsum, log
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference"
sys.path.insert(0, str(BOOK / "ch10/01_main-chapter-code"))
from step_05_rounds import entropy, gap, judge, path, spin
from step_06_audit import assess, policies, probe, save, save_rounds, selections

# Independent inputs from the pre-feedback control problem in Chapter 4.
Q = json.loads((REF/"ch04/control.json").read_text())["tags"]["child"]["reference"]
H = [(3 + Q[0])/4, *(x/4 for x in Q[1:])]
BASE = [6, 2, 1, 36]
NAMES = "MOID"


def closed_form(rule, t):
    if rule == "spin":
        a = 2**(-t)
        mass = [q**a * h**(1-a) for q,h in zip(Q, H)]
    else:
        a = t/2 if rule == "fixed" else (3/2)**t - 1
        mass = [q * k**a for q,k in zip(Q, BASE)]
    return [x/fsum(mass) for x in mass]


class RoundLaws(unittest.TestCase):
    def test_exact_policy_paths(self):
        for rule, crossover in (("fixed",4), ("self",3), ("spin",None)):
            rows = list(path(rule))
            self.assertEqual([t for t,_ in rows], list(range(5)))
            for t,p in rows:
                self.assertAlmostEqual(fsum(p), 1.)
                for a,b in zip(p, closed_form(rule,t), strict=True):
                    self.assertAlmostEqual(a,b,delta=1e-14)
            self.assertEqual(next((t for t,p in rows if p[3] > p[0]), None), crossover)
        self.assertEqual(list(path("self", 0))[0][0], 0)
        with self.assertRaises(ValueError):
            list(path("other"))

    def test_all_six_judge_margins_at_each_round(self):
        for rule,rho in (("fixed",0), ("self",1)):
            for t,p in path(rule):
                scores = judge(p,rho)
                for i,j in combinations(range(4), 2):
                    exponent = 1 if not rho else (3/2)**t
                    expected = log(BASE[i]/BASE[j])*exponent
                    self.assertAlmostEqual(scores[i]-scores[j], expected, places=12)

    def test_spin_bayes_odds_and_stability(self):
        # The fitted odds must recover the odds of the two possible assignments
        # of a distinct pair to the target and the previous policy.
        for scale in (2.,1.,.5,.4):
            p = Q
            for t in range(3):
                out = spin(p, scale=scale)
                for i,j in combinations(range(4), 2):
                    fitted = scale * log(out[i]*p[j]/(out[j]*p[i]))
                    self.assertAlmostEqual(fitted, log(H[i]*p[j]/(H[j]*p[i])))
                self.assertAlmostEqual(gap(out), (1-1/scale)**(t+1)*gap(Q))
                p = out
        for x,y in zip(spin(spin(Q,scale=.5),scale=.5), Q, strict=True):
            self.assertAlmostEqual(x,y)
        for x,y in zip(spin(H), H, strict=True):
            self.assertAlmostEqual(x,y)

    def test_invalid_support_and_temperature(self):
        point = [1.,0.,0.,0.]
        for args in ((point,H), (Q,point), (Q,H[:-1]), (Q,H,0.), (Q,H,-1.)):
            with self.assertRaises(ValueError):
                spin(*args)
        self.assertEqual(entropy(point), 0.)
        self.assertAlmostEqual(entropy([.25]*4), log(4))

    def test_probe_signs_and_interactions(self):
        for position,extra,author in product((-1,0,1), repeat=3):
            delta = .4*position+.6*extra+.8*author
            for g in (0.,-.9,2.):
                p = probe(g, position,extra,author)
                self.assertAlmostEqual(log(p/(1-p)), g+delta)
                self.assertAlmostEqual(p+probe(-g,-position,-extra,-author), 1.)


class PairedAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (REF/"ch09/pools.csv").open(newline="") as f:
            cls.pools = {(r["policy"],int(r["seed"]),int(r["trial"])):
                         [r[f"draw{k}"] for k in range(1,5)]
                         for r in csv.DictReader(f) if int(r["trial"])>=64}
        cls.records = list(selections())

    def test_every_selected_draw_and_tie(self):
        self.assertEqual(len(self.pools),3*16*64)
        ranks = {"count":"DMOI", "votes":"MDOI", "fit":"MDOI", "first":""}
        expected = {(*key,name) for key in self.pools for name in ranks}
        for arm,s,t,name,draw,code,any_pass,legal,valid in self.records:
            key = arm,s,t
            expected.remove((*key,name))
            pool = self.pools[key]
            words = [c[0] for c in pool]
            winner = next((y for y in ranks[name] if y in words), words[0])
            index = words.index(winner)
            self.assertEqual((draw,code), (index+1,pool[index]))
            self.assertEqual((any_pass,legal,valid),
                             ("M" in words,winner=="M",pool[index]=="M4"))
        self.assertFalse(expected)
        for y,k in product(NAMES, "34"):
            self.assertEqual(assess(y+k), (y=="M",y+k=="M4"))

    def test_sft_misses_are_exactly_the_duplicate_openings(self):
        held = [p for (a,s,t),p in self.pools.items() if a=="SFT"]
        words = ["".join(c[0] for c in pool) for pool in held]
        pairs = [w[:2] for w in words if w[:2].count("M")==1]
        self.assertEqual((len(pairs),sum("D" in k for k in pairs)), (491,16))
        lost = sum("M" in w and "D" in w for w in words)
        self.assertEqual(lost,64)
        self.assertEqual(sum(any_pass-legal for a,s,t,k,_,_,any_pass,legal,v
                             in self.records if (a,k)==("SFT","count")), lost)

    def test_archive_replay(self):
        with TemporaryDirectory() as folder:
            audit = Path(folder)/"audit.csv"
            rounds = Path(folder)/"rounds.csv"
            save(self.records,audit)
            save_rounds(rounds)
            for file in audit,rounds:
                self.assertEqual(file.read_bytes(),(REF/"ch10"/file.name).read_bytes())

    def test_all_round_metrics_and_policy_equivalence(self):
        rows = list(policies())
        expected = {("revised",0),("BT+KL",1),("DPO",1)}
        expected.update(product(("fixed","self","spin"),range(5)))
        self.assertEqual(len(rows),len(expected))
        with (REF/"ch10/rounds.csv").open(newline="") as f:
            for row,(name,t,p) in zip(csv.DictReader(f),rows,strict=True):
                key = row["policy"],int(row["round"])
                self.assertEqual(key,(name,t))
                expected.remove(key)
                for k,x in zip(NAMES,p,strict=True):
                    self.assertAlmostEqual(float(row[k]),x,delta=5.1e-13)
                stats = {"V":p[0], "all":.75*p[0],
                         "entropy":-fsum(x*log(x) for x in p),
                         "count":fsum(x*log(k) for x,k in zip(p,BASE))}
                for k,x in stats.items():
                    self.assertAlmostEqual(float(row[k]),x,delta=5.1e-13)
        self.assertFalse(expected)
        arms = {name:p for name,_,p in rows}
        for a,b in zip(arms["BT+KL"],arms["DPO"],strict=True):
            self.assertAlmostEqual(a,b,delta=1e-12)
