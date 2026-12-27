"""Read the plotted coordinates and check against the underlying trial file."""
import csv
from pathlib import Path
import re
from statistics import fmean
import sys
import unittest

BOOK = Path(__file__).resolve().parents[1]/"book/saim"
FIG = BOOK/"latex_book_skeleton/shared/figures/ch09"
sys.path.insert(0,str(BOOK/"ch09/01_main-chapter-code"))
from step_06_pools import Q, evaluate, exact, policies


def source(name):
    return (FIG/(name+".tex")).read_text()


class Figures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (BOOK/"reference/ch09/pools.csv").open(newline="") as f:
            reader = csv.reader(f)
            next(reader)
            rows = list(reader)
        cls.sft = [r[4:] for r in rows if r[0] == "SFT"]
        cls.count = [r[3:] for r in rows if r[0] == "count"]

    def test_exact_sft_curves(self):
        curves = re.findall(r"plot coordinates \{([^}]+)\}",source("curves"))
        self.assertEqual(len(curves),4)
        for rule,xy in zip(("strict","orm","vote","count"),curves):
            coords = re.findall(r"\((\d+),([0-9.]+)\)",xy)
            self.assertEqual([int(i) for i,_ in coords],list(range(1,17)))
            for i,y in coords:
                self.assertAlmostEqual(float(y),exact(Q,rule,int(i))[0],delta=5.01e-8)
        self.assertAlmostEqual(exact(Q,"count",5)[0],.89839,places=5)

    def test_full_process_and_answer_counts(self):
        bars = re.findall(r"/([A-Za-z]+)/(\d+)/(\d+)",source("hits"))
        self.assertEqual(len(bars),6)
        for name,a,b in bars:
            rule = "least" if name == "Minimum" else name.lower()
            results = [evaluate(pool,rule,n=4) for pool in self.sft]
            self.assertEqual(sum(r[2] for r in results),int(a))
            self.assertEqual(sum(r[1] for r in results),int(b))
            self.assertEqual(sum(r[0] for r in results),1949)

    def test_capped_charges(self):
        bars = re.findall(r"/([A-Za-z]+)/([0-9.]+)/([0-9.]+)",source("cost"))
        self.assertEqual(len(bars),4)
        for name,gen,total in bars:
            rule = {"Early":"strict","Minimum":"least"}.get(name,name.lower())
            vals = [evaluate(pool,rule,cap=64,early=name=="Early") for pool in self.sft]
            self.assertAlmostEqual(float(gen),fmean(r[5]-r[4] for r in vals),delta=.00501)
            self.assertAlmostEqual(float(total),fmean(r[5] for r in vals),delta=.00501)

    def test_reversal(self):
        pairs = re.findall(r"\d+/(\d+\.\d+)/(\d+\.\d+)",source("check"))
        self.assertEqual(len(pairs),2)
        ps = [p for (a,s),p in policies().items() if a=="count"]
        sampled = (fmean(r[0].startswith("M") for r in self.count),
                   fmean(evaluate(r[1:],"count",n=4)[1] for r in self.count))
        analytical = (fmean(p[0] for p in ps),fmean(exact(p,"count",4)[0] for p in ps))
        self.assertLess(sampled[1],sampled[0])
        self.assertGreater(analytical[1],analytical[0])
        for pair,values in zip(pairs,(sampled,analytical)):
            for val,v in zip(pair,values):
                self.assertAlmostEqual(float(val),100*v,delta=.000051)
