"""Rebuild the Chapter 7 evidence and check independent identities."""
from math import exp, fsum, log, sqrt
from pathlib import Path
import re
from statistics import fmean, stdev
import sys
import tempfile
import unittest
from unittest.mock import patch

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
FIG = BOOK / "latex_book_skeleton/shared/figures/ch07"
ARCHIVE = BOOK / "reference/ch07"
sys.path.insert(0, str(BOOK / "ch07/01_main-chapter-code"))
from step_01_sequences import first, game, leaves, logits
from step_03_rloo import rloo
from step_06_groups import (ARMS, Config, ascent, direct, previous,
                            study, write)


class GroupStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = game()
        cls.dpo = direct(cls.t)
        cls.runs = study(cls.t)

    def test_first_step_and_conditionals(self):
        b = self.t.q
        g = rloo(self.t,b,first(self.t))
        z, count = ascent(logits(b),g,Config())
        self.assertEqual(count,1)
        m, _, _, d = leaves(z)
        self.assertAlmostEqual(d, .018117070, 9)
        self.assertLess(d/(m+d), b[3]/(b[0]+b[3]))
        self.assertAlmostEqual(d/(m+d), .031178648, 9)
        self.assertGreater(d,b[3])
        with self.assertRaises(ArithmeticError):
            ascent(z, (float("nan"),)*5, Config())

    def test_replay_and_budgets(self):
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)/"runs.csv"
            write(dst,self.runs)
            self.assertEqual(dst.read_bytes(),(ARCHIVE/"groups.csv").read_bytes())
        for a,runs in self.runs.items():
            self.assertEqual(len(runs),16)
            for seed,run in enumerate(runs):
                self.assertEqual(len(run),16)
                self.assertEqual(sum(s["steps"] for s in run),
                                 64 if a in ("RLOO","fresh") else 256)
                self.assertEqual(sum(len(s["draws"]) for s in run),512)
                self.assertEqual(run[0]["draws"][:8],
                                 self.runs["PPO"][seed][0]["draws"][:8])
                if a in ("GRPO","six","sum"):
                    self.assertEqual(run[0]["draws"],
                                     self.runs["PPO"][seed][0]["draws"])
                for k,s in enumerate(run,1):
                    self.assertEqual((s["arm"],s["seed"],s["round"]),(a,seed,k))
                    self.assertLessEqual(s["caps"],s["steps"])
                    self.assertEqual(s["tokens"],6*32+s["draws"].count("D"))
        for a,target in [("GRPO",45),("six",60),("sum",2247)]:
            self.assertEqual(sum(s["flat"] for run in self.runs[a] for s in run),target)

    def test_exact_evaluation(self):
        q = self.t.q
        r = (log(6), log(2), 0., log(36))
        logz = log(fsum(x*exp(v) for x,v in zip(q,r)))
        for a in ARMS:
            for run in self.runs[a]:
                for s in run:
                    p = [s[k] for k in "MOID"]
                    self.assertAlmostEqual(fsum(p),1.)
                    self.assertTrue(min(p)>0.)
                    self.assertAlmostEqual(s["clean"],p[0]/(p[0]+p[3]))
                    rew = fsum(x*y for x,y in zip(p,r))
                    kl = fsum(x*log(x/y) for x,y in zip(p,q))
                    self.assertAlmostEqual(s["reward"],rew)
                    self.assertAlmostEqual(s["kl"],kl)
                    self.assertAlmostEqual(s["gap"],logz+kl-rew)

    def test_plotted_points_and_paired_differences(self):
        num = r"(-?[0-9.]+)"
        for curve,key,idx in [("hit","M",0),("echo","D",3)]:
            tex = (FIG/(curve+".tex")).read_text()
            traces = re.findall(r"plot coordinates \{([^}]+)\}",tex)
            self.assertEqual(len(traces),3)
            for a,pts in zip(("PPO","RLOO","GRPO"),traces):
                pairs = re.findall(r"\((\d+),"+num+r"\)",pts)
                self.assertEqual([int(i) for i,_ in pairs],list(range(17)))
                values = [self.t.q[idx]] + [fmean(run[k][key] for run in self.runs[a])
                                            for k in range(16)]
                for value,(_,y) in zip(values,pairs):
                    self.assertAlmostEqual(value,float(y),7)
        tex = (FIG/"paired.tex").read_text()
        pairs = re.findall(r"\\fill\[Primary\] \("+num+r",(\d+)\)",tex)
        self.assertEqual(len(pairs),16)
        differences = []
        for x,i in pairs:
            seed = int(i)-1
            diff = self.runs["GRPO"][seed][-1]["M"]-self.runs["RLOO"][seed][-1]["M"]
            self.assertAlmostEqual(100*diff,float(x),6)
            differences.append(diff)
        self.assertAlmostEqual(fmean(differences),.026162,6)
        self.assertAlmostEqual(stdev(differences)/sqrt(16),.003550,6)
        self.assertAlmostEqual(self.dpo[0],.792500,6)

    def test_corrupt_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"ch05").mkdir()
            (root/"ch06").mkdir()
            with patch("step_06_groups.REFS",root):
                target = root/"ch05/study.csv"
                header, *rows = (BOOK/"reference/ch05/study.csv").read_text().splitlines()
                sample = next(r for r in rows if r.startswith("four,"))
                for data in [[header,sample], [header,sample,sample]]:
                    target.write_text("\n".join(data)+"\n")
                    with self.assertRaises(ValueError):
                        previous()
                (root/"ch06/dpo.json").write_text('{"reference":{"child":[1]}}')
                with self.assertRaises(ValueError):
                    direct(self.t)


if __name__ == "__main__":
    unittest.main()
