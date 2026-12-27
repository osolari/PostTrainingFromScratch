"""Reprice Chapter 11 and check the Chapter 12 transfer audit from word probabilities."""
from collections import Counter
import csv
from itertools import product
import json
from math import exp, fsum, log, prod, sqrt
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference"
sys.path.insert(0,str(BOOK / "ch12/01_main-chapter-code"))
import step_04_costs as costs
import step_05_transfer as transfer
import step_06_decide as decide

ARMS = ("parent","rl","filter","hard","soft")
SEEDS = range(16)
ROUTES = ("shared","gated")
LABELS = "MOID"
TEXT = ("Air spreads blue light around", "Rayleigh scattering favors shorter wavelengths",
        "Ice melts in warm water", "Air Air spreads blue light around")
TAGS = ("child","student","child","student","child","child","visitor","visitor")
TARGETS = "MOIIMMMI"


def read(name):
    with (REF / name).open(newline="") as f:
        return list(csv.DictReader(f))


def revised_predictions():
    """Aggregate the edited drafts by transition before taking one gradient step."""
    model = json.loads((REF/"ch02/sft_parent.json").read_text())
    vocab = model["tokens"]
    old = dict(zip(model["rows"],model["weights"],strict=True))
    new = {k:v.copy() for k,v in old.items()}

    def distribution(weights,prev,tag):
        v = [exp(a+b) for a,b in zip(weights[prev],weights[tag])]
        return dict(zip(vocab,[x/fsum(v) for x in v]))

    def edges(text):
        words = text.split()
        return zip(["<start>"]+words,words+["<end>"])

    revised = dict(zip(LABELS,TEXT))
    revised["D"] = revised["M"]
    counts = Counter(pair for row in read("ch09/pools.csv")
                     if row["policy"]=="SFT" and int(row["trial"])<64
                     for col in ("draw1","draw2")
                     for pair in edges(revised[row[col][0]]))
    total = counts.total()
    for (prev,word),n in counts.items():
        p = distribution(old,prev,"child")
        for j,t in enumerate(vocab):
            delta = n*((word==t)-p[t])/total
            new[prev][j] += delta
            new["child"][j] += delta
    new["visitor"] = [(u+v)/2 for u,v in zip(new["child"],new["student"])]
    result = {}
    for tag in set(TAGS):
        start = distribution(new,"<start>",tag)
        raw = [prod(distribution(new,x,tag)[y] for x,y in edges(text)) for text in TEXT]
        result[tag] = (raw,[start[w] for w in ("Air","Rayleigh","Ice")])
    return result


def tokens(seq):
    return 6*len(seq)+seq.count("D")


class EvidenceTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = revised_predictions()
        child = cls.base["child"][0]
        cls.s = tuple(v/fsum(child) for v in child)
        cls.history = read("ch11/students.csv")
        cls.laws = {("parent",i):cls.s for i in SEEDS}
        for row in cls.history:
            if row["round"]=="4":
                cls.laws[row["arm"],int(row["seed"])] = tuple(float(row[k]) for k in LABELS)
        cls.rows = list(decide.audit())
        cls.data = decide.table(cls.rows)

    def close(self,got,expected,tol=1e-8):
        # Student masses in Chapter 11 were rounded to ten decimal places.
        for x,y in zip(got,expected,strict=True):
            self.assertAlmostEqual(x,y,delta=tol)

    def test_ledger_includes_stops_and_echoes(self):
        for arm in ARMS:
            rows = [r for r in self.history if r["arm"]==arm]
            gen = sum(tokens(r["draws"]) for r in rows)
            calls = sum(len(r["draws"]) for r in rows) if arm in ("filter","rl") else 0
            targets = sum(tokens(r["kept"]) for r in rows)
            self.assertEqual(costs.charges(arm),(gen/16,calls/16,targets/16))
            for i in SEEDS:
                p = self.laws[arm,i]
                self.assertAlmostEqual(costs.length(p),6+p[3])

    def test_matched_success_and_first_strict_saving(self):
        f = [self.laws["filter",i] for i in SEEDS]
        p = self.s[0]
        q = (fsum(x[0] for x in f)/16-p-p*(1-p))/(p*(1-p)**2)
        one = 6+fsum(x[3] for x in f)/16
        for score,train,overhead in ((0,1,0),(1,1,0),(4,1,0),(2.5,1.2,500)):
            fixed = 770.3125+128*score+192.0625*train+overhead
            trial = 6+self.s[3]+score
            batch = (2+q)*trial
            early = (1+(1-p)+q*(1-p)**2)*trial
            self.close(costs.bill(score,train,overhead),(q,fixed,one,batch,early))
            for other in (batch,early):
                k = costs.cheaper(fixed,one,other)
                self.assertLess(fixed+k*one,k*other)
                self.assertGreaterEqual(fixed+(k-1)*one,(k-1)*other)

    def test_cost_boundaries(self):
        self.assertEqual(costs.match(.5,.75),0)
        self.assertEqual(costs.match(.5,.875),1)
        self.assertEqual(costs.cheaper(10,2,4),6)
        self.assertIsNone(costs.cheaper(0,2,2))
        self.assertIsNone(costs.cheaper(0,2,1))
        for p,target in ((0,0),(1,1),(.5,.74),(.5,.88)):
            with self.assertRaises(ValueError):
                costs.match(p,target)
        for args in ((-1,1,1),(1,-1,1),(1,1,-1)):
            for fn in (costs.bill,costs.cheaper):
                with self.assertRaises(ValueError):
                    fn(*args)

    def forecast(self,arm,i,route,bit,j):
        # Correct the first-token normalizer over all 16 words. The suffix is unchanged.
        p = self.laws[arm,i]
        tag = TAGS[j]
        raw,start = self.base[tag]
        scale = [1.,1.,1.]
        if tag=="child" or route=="shared":
            scale = [p[k]/self.s[k] for k in range(3)]
        if bit and j in (2,3,7):
            scale[2] *= exp(4*(1-p[2]))
        z = 1+fsum(a*(b-1) for a,b in zip(start,scale))
        weights = [r*scale[k]/z for r,k in zip(raw,(0,1,2,0))]
        q = [w/fsum(weights) for w in weights]
        target = LABELS.index(TARGETS[j])
        return (*q,q[target],weights[target],1+fsum(x*x for x in q)-2*q[target])

    def test_saved_word_and_menu_probabilities(self):
        missing = set(product(ARMS,SEEDS,ROUTES,(0,1),range(8)))
        for row in read("ch12/audit.csv"):
            j = int(row["case"])
            key = row["arm"],int(row["seed"]),row["route"],int(row["bit"]),j
            missing.remove(key)
            self.assertEqual((row["tag"],row["target"]),(TAGS[j],TARGETS[j]))
            self.assertEqual(row["topic"],"ice" if j in (2,3,7) else "sky")
            fields = (*LABELS,"hit","raw","brier")
            self.close((float(row[k]) for k in fields),self.forecast(*key))
        self.assertFalse(missing)

    def test_core_means_exclude_probes(self):
        missing = set(product(ARMS,ROUTES,(0,1)))
        for row in read("ch12/summary.csv"):
            a,r,b = row["arm"],row["route"],int(row["bit"])
            missing.remove((a,r,b))
            records = [[self.forecast(a,i,r,b,j) for i in SEEDS] for j in range(8)]
            hits = [fsum(x[4] for x in group)/16 for group in records]
            core = [fsum(x[k] for group in records[:4] for x in group)/64 for k in (4,5,6)]
            cols = "csky ssky cice sice ask lead vsky vice avg raw brier".split()
            self.close((float(row[c]) for c in cols),hits+core)
            self.assertEqual(hits[4:6],[hits[0]]*2)
            if not b:
                self.assertLessEqual(core[0],.5)
        self.assertFalse(missing)

    def test_matched_child_opposite_paired_transfer(self):
        child,student = (self.base[t][0] for t in ("child","student"))
        gap = log(child[0]*student[1]/(child[1]*student[0]))
        for i,p in enumerate(transfer.by_seed("filter")):
            shared,gated = (transfer.margins(p,r) for r in ROUTES)
            for route,result in zip(ROUTES,(shared,gated)):
                c,s = (self.forecast("filter",i,route,0,j) for j in (0,1))
                a,b = log(c[0]/c[1]),log(s[0]/s[1])
                self.close(result,(c[0],s[1],(c[0]+s[1])/2,a,b,a-b))
            self.assertAlmostEqual(shared[0],gated[0])
            self.assertAlmostEqual(shared[-1],gap)
            self.assertGreater(gated[-1],gap)
        for route in ROUTES:
            def sky(a,i):
                return sum(self.forecast(a,i,route,0,j)[4] for j in (0,1))/2
            differences = [sky("filter",i)-sky("parent",i) for i in SEEDS]
            mean = fsum(differences)/16
            se = sqrt(fsum((x-mean)**2 for x in differences)/(16*15))
            x,y = (decide.means(self.data,a,route,0,[0,1]) for a in ("filter","parent"))
            self.close(decide.contrast(x,y),(mean,se))
            self.assertEqual(mean>0,route=="gated")

    def test_reject_incompatible_lifts_and_corrupt_cells(self):
        for args in (((.25,)*4,"child"),(self.s,"unknown"),(self.s,"student","unknown")):
            with self.assertRaises(ValueError):
                transfer.transport(*args)
        wrong = (*self.rows[0][:4],8,*self.rows[0][5:])
        for rows in (self.rows[:-1],self.rows+self.rows[:1],[wrong]+self.rows[1:]):
            with self.assertRaises(ValueError):
                decide.table(rows)

    def test_export_and_saved_decisions(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            decide.save(out,self.rows,self.data)
            for name in ("audit.csv","summary.csv","outcomes.csv","pressure.csv"):
                self.assertEqual((out/name).read_bytes(),(REF/"ch12"/name).read_bytes())
            plan = json.loads((out/"suite.json").read_text())
            archived = json.loads((REF/"ch12/suite.json").read_text())
            for k in ("ai","count"):
                self.close(plan["selectors"].pop(k),archived["selectors"].pop(k),1e-12)
            self.assertEqual(plan,archived)
        for row,trial in zip(read("ch12/outcomes.csv"),decide.tests(),strict=True):
            d = row["draws"]
            self.assertEqual((int(row["seed"]),int(row["trial"]),row["arm"],d),trial)
            for name,order in (("ai_index","MDOI"),("count_index","DMOI")):
                pick = next(k for k in order if k in d)
                self.assertEqual(int(row[name]),d.index(pick)+1)
            self.assertEqual([int(row[k]) for k in ("first","any","count")],
                             [d[0]=="M","M" in d,"M" in d and "D" not in d])


if __name__ == "__main__":
    unittest.main()
