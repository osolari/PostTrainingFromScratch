"""Independent audit of the evaluation units, paired differences and selectors."""
import csv
from itertools import product
from math import exp, fsum, log, prod, sqrt
from pathlib import Path
from random import Random
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
sys.path.insert(0, str(BOOK / "ch12/01_main-chapter-code"))
import step_01_protocol as protocol
import step_02_paired as paired
import step_03_pressure as pressure
from step_05_transfer import threshold
from step_06_train import restore, save

MENU = "MOID"
SEEDS = range(16)
ARMS = ("parent","rl","filter","hard","soft")


def independent_pair(values):
    # Standard error of the mean from sums of squared pair differences.
    n = len(values)
    m = fsum(values)/n
    return m,sqrt(fsum((x-m)**2 for x in values)/(n*(n-1)))


class EvidenceProtocol(unittest.TestCase):
    def close(self,observed,expected,tol=1e-12):
        for x,y in zip(observed,expected,strict=True):
            self.assertAlmostEqual(x,y,delta=tol)

    def test_split_unit_is_explicit(self):
        sky,physics,ice,_ = protocol.CORE
        copy = sky._replace(question="  why IS\tthe sky BLUE?  ")
        self.assertEqual(protocol.content(copy),protocol.content(sky))
        self.assertNotEqual(protocol.content(physics),protocol.content(sky))
        with self.assertRaises(ValueError):
            protocol.disjoint([sky],[copy],protocol.content)
        protocol.disjoint([sky],protocol.PROBES,protocol.content)
        with self.assertRaises(ValueError):
            protocol.disjoint([sky],protocol.PROBES,protocol.visible)
        self.assertEqual(protocol.visible(sky),protocol.visible(ice))
        self.assertEqual(protocol.collisions(protocol.CORE,protocol.visible),2)
        with_bit = lambda row: protocol.visible(row,True)
        self.assertEqual(protocol.collisions(protocol.CORE+protocol.PROBES,with_bit),0)
        # Replicating a row is different from conflicting targets for that input.
        self.assertEqual(protocol.collisions([sky]*4,protocol.visible),0)
        self.assertEqual(protocol.collisions([sky,ice,ice],protocol.visible),1)

    def test_verdict_is_separate_from_preference(self):
        plan = protocol.suite()
        self.assertEqual(tuple(plan["arms"]),ARMS)
        self.assertEqual((plan["trials"],plan["width"]),(64,4))
        self.assertEqual("".join(protocol.LABELS),MENU)
        self.assertEqual("".join(c["target"] for c in plan["cases"]),"MOIIMMMI")
        for i,k in enumerate(MENU):
            text = plan["menu"][k]
            self.assertEqual(protocol.check(text).strict,int(k=="M"))
            self.assertEqual(protocol.check(text).form,int(k!="D"))
            self.assertFalse(protocol.check(text,stopped=False).strict)
            self.assertEqual(plan["verifier"][i],int(k=="M"))
            for note in "34":
                works = all(protocol.steps(protocol.trace(k+note)))
                self.assertEqual(works,k+note=="M4")
        self.assertEqual(pressure.pick("MD",plan["selectors"]["ai"]),0)
        self.assertEqual(pressure.pick("MD",plan["selectors"]["count"]),1)

    def test_brier_full_vector(self):
        for p in (protocol.S,(.25,)*4,(1.,0.,0.,0.)):
            for j,k in enumerate(MENU):
                self.assertAlmostEqual(protocol.brier(p,k),1-2*p[j]+sum(x*x for x in p))
        with self.assertRaises(ValueError):
            protocol.brier((.3,.7),"M")

    def test_prefix_and_log_corruption(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = paired.SOURCE
            state = restore(source/"checkpoint.json")
            # A history with a fresh checksum must still match the actual prefix.
            state["history"][0][3] = "I"*32
            save(state,root/"checkpoint.json")
            copyfile(source/"students.csv",root/"students.csv")
            with self.assertRaises(ValueError):
                paired.replay(root)
            copyfile(source/"checkpoint.json",root/"checkpoint.json")
            with (source/"students.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            i = next(i for i,r in enumerate(rows) if r["arm"]=="filter")
            def write(data):
                with (root/"students.csv").open("w",newline="") as f:
                    w = csv.DictWriter(f,fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(data)
            for field in ("seed","draws","indices","targets","M","V","reward",
                          "kl_parent","kl_from_teacher"):
                with self.subTest(field=field):
                    changed = rows.copy()
                    changed[i] = {**rows[i],field:"999"}
                    write(changed)
                    with self.assertRaises(ValueError):
                        paired.replay(root)
            for changed in (rows[:-1], rows+[rows[0]], [rows[1],rows[0]]+rows[2:]):
                write(changed)
                with self.assertRaises(ValueError):
                    paired.replay(root)

    def test_every_test_draw_and_both_standard_errors(self):
        laws = {("parent",i):protocol.S for i in SEEDS}
        with (paired.SOURCE/"students.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if row["round"]=="4":
                    laws[row["arm"],int(row["seed"])] = tuple(float(row[k]) for k in MENU)
        self.assertEqual(len(laws),80)
        # Independent draw implementation using the exported (rounded) masses.
        expected = {}
        for (arm,seed),p in laws.items():
            self.close(p,paired.by_seed(arm)[seed],tol=6e-11)
            rng = Random(f"ch12:test:{seed}")
            for t in range(64):
                expected[seed,t,arm] = "".join(rng.choices(MENU,p,k=4))
        draws = list(paired.tests())
        self.assertEqual(len(draws),5120)
        self.assertEqual({(i,t,a):d for i,t,a,d in draws},expected)
        effects = list(paired.effects())
        self.assertEqual([(a,b) for a,b,*v in effects],
                         [("filter","parent"),("filter","rl"),("hard","soft")])
        for a,b,*result in effects:
            exact = [laws[a,i][0]-laws[b,i][0] for i in SEEDS]
            sample = [sum(int(expected[i,t,a][0]=="M")-int(expected[i,t,b][0]=="M")
                          for t in range(64))/64 for i in SEEDS]
            self.close(result[:2], independent_pair(exact),tol=1e-10)
            self.close(result[2:], independent_pair(sample))

    def test_pairs_require_every_cell_and_use_seed_means(self):
        data = {(i,t,a):float(a=="rl" and i%2) for i in SEEDS
                for t in range(64) for a in ("rl","filter")}
        self.close(paired.paired(data,"rl","filter"),(.5,.5/sqrt(15)))
        data.pop((1,0,"rl"))
        with self.assertRaises(ValueError):
            paired.paired(data,"rl","filter")
        with self.assertRaises(ValueError):
            paired.contrast([1,2],[1])

    def test_ordered_pools(self):
        for order,scores in [("DMOI",protocol.R),("MDOI",protocol.U)]:
            for p in (protocol.S,(.25,)*4,(.5,0.,.5,0.)):
                for n in (1,2,4):
                    law = [0.]*4
                    for group in product(MENU,repeat=n):
                        y = next(k for k in order if k in group)
                        self.assertEqual(pressure.pick(group,scores),group.index(y))
                        law[MENU.index(y)] += prod(p[MENU.index(k)] for k in group)
                    self.close(pressure.best_of(p,n,scores),law)
        for n in (True,0,-2,2.5):
            with self.assertRaises(ValueError):
                pressure.best_of(protocol.S,n,protocol.U)
        for scores in ((1,1,2,3),(1,2,3)):
            with self.assertRaises(ValueError):
                pressure.best_of(protocol.S,4,scores)

    def test_stationary_point_and_seed_reversal(self):
        m,o,i,d = protocol.S
        k = pressure.stationary(protocol.S)
        rate = lambda n: (1-d)**n-(o+i)**n
        self.assertAlmostEqual((rate(k+1e-5)-rate(k-1e-5))/2e-5,0.,delta=1e-9)
        self.assertEqual(max(range(1,257),key=rate),5)
        f,r = (paired.by_seed(a) for a in ("filter","rl"))
        self.assertGreater(fsum(x[0]-y[0] for x,y in zip(f,r)),0.)
        def count(p):
            return (1-p[3])**4-(p[1]+p[2])**4
        self.close(pressure.rates("filter",4,protocol.R),map(count,f))
        self.assertLess(fsum(count(x)-count(y) for x,y in zip(f,r)),0.)

    def test_pressure_and_control(self):
        s = protocol.S
        m,o,i,d = s
        scores = [log(6),log(2),0.,2*log(6)]
        self.close(protocol.R,scores)
        seen = set()
        for method,budget,r,hit,echo,div in pressure.frontier():
            seen.add(method)
            if method=="select":
                n = budget
                q = ((1-d)**n-(o+i)**n,(o+i)**n-i**n,i**n,1-(1-d)**n)
            else:
                weights = [v*exp(budget*z) for v,z in zip(s,scores)]
                q = tuple(w/sum(weights) for w in weights)
                # At the tilt, the KL-regularized objective attains log Z.
                self.assertAlmostEqual(budget*r-div,log(sum(weights)))
            expected = [sum(a*b for a,b in zip(q,scores)),q[0],q[3],
                        sum(v*log(v/w) for v,w in zip(q,s) if v)]
            self.close((r,hit,echo,div),expected)
        self.assertEqual(seen,{"select","tilt"})

    def test_detection_at_support_boundaries(self):
        for p in (0.,.5,1.):
            for n in (0,1,32):
                self.assertEqual(threshold(p,n),1-(1-p)**n)
        self.assertAlmostEqual(threshold(1e-20,1024),1.024e-17,delta=1e-30)
        for p,n in [(1.1,2),(-.1,3),(.5,-1)]:
            with self.assertRaises(ValueError):
                threshold(p,n)


if __name__ == "__main__":
    unittest.main()
