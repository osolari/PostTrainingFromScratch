"""Independent checks of the teacher, list selection, KL fits and gradients."""
import csv
from hashlib import sha256
from itertools import permutations, product
from math import exp, fsum, inf, log, nan, prod
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference"
sys.path.insert(0, str(BOOK / "ch11/01_main-chapter-code"))
from step_01_lineage import (E, S, T, U, V, kl, outcome, rebuild, root, steps,
                             student, trace, valid, versions)
from step_02_filter import best, cost, frequency, imitate, select, winners
from step_03_distill import align, chain, control, soften, truncate
from step_06_train import policy_step

MENU = "MOID"
ORDER = "MDOI"    # strict wins on Chapter 10's ballots


def normalize(values):
    total = fsum(values)
    return tuple(x/total for x in values)


def increment(x,y):
    # A softmax step loses the common logit shift. The true gradients sum to zero.
    delta = [log(b/a) for a,b in zip(x,y,strict=True)]
    return tuple(d-fsum(delta)/len(delta) for d in delta)


def central(x,objective,h=1e-5):
    def value(i,step):
        z = normalize([v*exp(step if j==i else 0.) for j,v in enumerate(x)])
        return objective(student(z))
    return tuple((value(i,h)-value(i,-h))/(2*h) for i in range(3))


class PipelineMath(unittest.TestCase):
    def close(self,actual,expected,tol=1e-12):
        for a,b in zip(actual,expected,strict=True):
            self.assertAlmostEqual(a,b,delta=tol)

    def test_parents_and_verifier(self):
        names = ("ch02/sft_parent.json","ch03/reward.json","ch09/pools.csv",
                 "ch10/judges.json","ch10/rounds.csv")
        self.assertEqual(versions(),{k:sha256((REF/k).read_bytes()).hexdigest() for k in names})
        self.close(S,(.561614485844,.281467466155,.139233423497,.017684624504))
        self.close(T,normalize([a*exp(u) for a,u in zip(S,U)]))
        self.assertEqual("".join(sorted(MENU,key=lambda k:-U[MENU.index(k)])),ORDER)
        self.close(student(root(S)),S)
        self.assertEqual(V,(1,0,0,0))
        for y,passed in zip(MENU,V):
            for n in "34":
                record = trace(y+n)
                self.assertEqual(outcome(record),passed)
                self.assertEqual(all(steps(record)),y+n=="M4")

    def test_wrong_revised_teacher_or_direct_checkpoint(self):
        with (REF/"ch10/rounds.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        with TemporaryDirectory() as d:
            path = Path(d)/"rounds.csv"
            for policy in ("revised","BT+KL","DPO"):
                with path.open("w",newline="") as f:
                    out = csv.DictWriter(f,fieldnames=rows[0].keys())
                    out.writeheader()
                    for row in rows:
                        if row["policy"]==policy:
                            row = dict(row,M=row["D"],D=row["M"])
                        out.writerow(row)
                with self.assertRaisesRegex(ValueError,"parent mismatch"):
                    rebuild(path)

    def test_kl_support_and_invalid_distributions(self):
        self.assertEqual(kl((0.,1.),(.5,.5)),log(2))
        self.assertEqual(kl((.5,.5),(0.,1.)),inf)
        self.assertEqual(kl((0.,1.),(0.,1.)),0.)
        for bad in (T[:-1],(.5,.5,.5,0.),(1.,0.,.1,-.1),(nan,0.,0.,0.),(inf,0.,0.,0.)):
            with self.assertRaises(ValueError):
                valid(bad)

    def test_every_ordered_pool_and_tie(self):
        for k in (1,2,4):
            mass = [0.]*4
            for pool in product(MENU,repeat=k):
                y = min(pool,key=ORDER.index)
                self.assertEqual(winners(pool,k),(pool.index(y),))
                mass[MENU.index(y)] += prod(S[MENU.index(a)] for a in pool)
            self.close(mass,best(S,k))
        self.assertEqual(winners("MMDOIIDO"),(0,6))
        self.assertEqual(cost("MOID"),25)  # four stops and 21 words
        self.close(student(root(best((.5,.3,.1,.1),2)),1/6),(.70,.15,.01,.14))

    def test_archived_replay_skips_the_edit_pairs_and_audit_half(self):
        with (REF/"ch09/pools.csv").open(newline="") as f:
            pools = ["".join(r[f"draw{i}"][0] for i in (3,4,5,6))
                     for r in csv.DictReader(f) if r["policy"]=="SFT" and int(r["trial"])<64]
        chosen = select("".join(pools))
        self.assertEqual(chosen,"".join(min(p,key=ORDER.index) for p in pools))
        self.assertEqual([chosen.count(y) for y in MENU],[992,28,0,4])

    def test_invalid_groups_and_targets(self):
        for pool,k in (("",1),("MDO",2),("MI",0)):
            with self.assertRaises(ValueError):
                select(pool,k)
        for pool in ("","M"):
            with self.assertRaises(ValueError):
                policy_step(root(S),pool)
        for pool in ("","MZ"):
            with self.assertRaises(ValueError):
                frequency(pool)
        for k in (0,1.5,True):
            with self.assertRaises(ValueError):
                best(S,k)

    def test_identity_alignment_and_missing_labels(self):
        for keys in permutations(MENU):
            self.close(align(keys,[T[MENU.index(k)] for k in keys]),T)
        for keys,values in (("MOI",T),("MOII",T),("MOIZ",T),(MENU,T[:-1])):
            with self.assertRaises(ValueError):
                align(keys,values)

    def test_temperature_and_omitted_mass(self):
        for tau in (.5,1.,2.):
            q = soften(T,tau)
            self.close(q,normalize([v**(1/tau) for v in T]))
            for k in range(1,5):
                mass,p = truncate(q,k)
                self.close([mass*a for a in p],[v if i<k else 0. for i,v in enumerate(q)])
                self.assertAlmostEqual(kl(p,q),-log(mass))
                if k<4:
                    self.assertEqual(kl(q,p),inf)
        for tau in (nan,inf,0.,-1.):
            with self.assertRaises(ValueError):
                soften(S,tau)
        for k in (0,5,False,1.25):
            with self.assertRaises(ValueError):
                truncate(S,k)

    def test_both_projection_residuals(self):
        # For each direction the excess loss equals a KL between students.
        for base,beta in product((S,(.1,.2,.3,.4)),(.5,1.,2.)):
            t = normalize([p*exp(u/beta) for p,u in zip(base,U)])
            e = base[3]/(base[0]+base[3])
            f,r = student(root(t),e),control(base,U,beta)
            self.close(student(root(r),e),r)
            self.assertLess(kl(t,f),kl(t,r))
            self.assertLess(kl(r,t),kl(f,t))
            for x in (root(base),(.1,.6,.3),(.8,.1,.1)):
                p = student(x,e)
                self.assertAlmostEqual(chain(t,p),kl(t,p),delta=1e-14)
                self.assertAlmostEqual(kl(t,p)-kl(t,f),kl(f,p),delta=1e-14)
                self.assertAlmostEqual(kl(p,t)-kl(r,t),kl(p,r),delta=1e-14)

    def test_soft_and_expected_hard_gradients(self):
        for x in (root(S),(.2,.3,.5)):
            g = central(x,lambda p:-kl(T,p))
            self.close(increment(x,imitate(x,T)),g,5e-11)
            hard = [increment(x,imitate(x,frequency(k))) for k in MENU]
            self.close(hard[0],hard[3])
            for j in range(3):
                self.assertAlmostEqual(fsum(t*h[j] for t,h in zip(T,hard)),g[j],delta=5e-11)

    def test_expected_leave_one_out_gradient(self):
        for x in (root(S),(.2,.3,.5)):
            p = student(x)
            g = central(x,lambda q:fsum(v*u for v,u in zip(q,U))-kl(q,S))
            for n in (2,4):
                expected = [0.]*3
                for pool in product(MENU,repeat=n):
                    prob = prod(p[MENU.index(y)] for y in pool)
                    step = increment(x,policy_step(x,pool))
                    for j,v in enumerate(step):
                        expected[j] += prob*v
                self.close(expected,g,5e-11)
            self.close(policy_step(x,"MDDM"),x)
            self.assertAlmostEqual(p[3]/x[0],E)
