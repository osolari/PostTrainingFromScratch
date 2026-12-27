"""Recover plotted quantities from the records that drive each panel."""
from collections import Counter
import csv
from math import log, exp
from pathlib import Path
import re
import unittest

BOOK = Path(__file__).resolve().parents[1]/"book/saim"
REF = BOOK/"reference/ch10"
FIG = BOOK/"latex_book_skeleton/shared/figures/ch10"


def series(name, width):
    text = (FIG/f"{name}.tex").read_text()
    rows = re.findall(r"(?:[.][0-9]+/){%d}" % width,text)
    return [list(map(float,row.strip("/").split("/"))) for row in rows]


class FeedbackFigures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (REF/"rounds.csv").open(newline="") as f:
            cls.rounds = {(r["policy"],int(r["round"])):r for r in csv.DictReader(f)}

    def test_round_paths(self):
        paths = series("paths",4)
        self.assertEqual(len(paths),3)
        for rule,values in zip(("fixed","self","spin"),paths):
            for i,v in enumerate(values,1):
                self.assertAlmostEqual(v,float(self.rounds[rule,i]["M"]),places=6)

    def test_fixed_probe_and_diversity(self):
        legal,same,judge = series("drift",5)
        q = self.rounds["self",0]
        for t in range(5):
            p = self.rounds["self",t]
            self.assertAlmostEqual(legal[t],float(p["V"]),places=6)
            self.assertAlmostEqual(same[t],sum(float(p[k])**2 for k in "MOID"),places=6)
            gap = log(6)+log(float(p["D"])/float(q["D"]))-log(float(p["M"])/float(q["M"]))
            self.assertAlmostEqual(judge[t],1/(1+exp(-gap)),places=6)

    def test_residuals(self):
        src = (FIG/"residuals.tex").read_text()
        coords = re.findall(r"/([MOID]{2})/([0-9.]+)/([0-9.]+)",src)
        data = (REF/"step_04_fit.txt").read_text().splitlines()[1:7]
        self.assertEqual(len(coords),len(data))
        for (pair,t,fit),line in zip(coords,data):
            key,n,a,b = line.split()
            self.assertEqual(pair,key)
            self.assertAlmostEqual(float(t)/100,float(a),places=5)
            self.assertAlmostEqual(float(fit)/100,float(b),places=5)

    def test_lost_opportunities(self):
        with (REF/"audit.csv").open(newline="") as f:
            misses = Counter(r["arm"] for r in csv.DictReader(f)
                             if r["rule"]=="count" and r["any"]!=r["V"])
        txt = (FIG/"gains.tex").read_text()
        for k,v in misses.items():
            self.assertIn(f"/{k}/{v}".lower(),txt.lower())
        self.assertEqual(len(misses),3)

    def test_pair_histogram(self):
        with (REF.parent/"ch09/pools.csv").open(newline="") as f:
            pairs = Counter("".join(sorted((r["draw1"][0],r["draw2"][0]), key="MOID".index))
                            for r in csv.DictReader(f)
                            if r["policy"]=="SFT" and int(r["trial"])<64)
        txt = (FIG/"frequencies.tex").read_text()
        bars = re.findall(r"/([MOID]{2})/(\d+)",txt)
        self.assertEqual(len(bars),6)
        self.assertEqual(sum(int(v) for _,v in bars),627)
        for k,v in bars:
            self.assertEqual(int(v),pairs[k])
