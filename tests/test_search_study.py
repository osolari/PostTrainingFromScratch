"""Check selection, path costs and the paired search study independently."""
import csv
from itertools import product
import json
from math import fsum, prod, sqrt
from pathlib import Path
from random import Random
import sys
import tempfile
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference"
sys.path.insert(0, str(BOOK / "ch09/01_main-chapter-code"))
from step_01_traces import CODES, Q
from step_04_search import CALLS, choose, generation, law, tree
from step_05_limits import capped, recount, take
from step_06_pools import contrast, evaluate, exact, save, study, summary

# Lowest to highest, with ties grouped. No calls to the fitted heads.
LEVELS = {
    "strict": ("O3 O4 I3 I4 D3 D4", "M3 M4"),
    "count": ("I3 I4", "O3 O4", "M3 M4", "D3 D4"),
    "orm": ("O3 O4 I3 I4", "M3 M4 D3 D4"),
    "last": ("O3 O4 I3 I4", "M3 M4 D3 D4"),
    "least": ("O3 O4 I3 I4 D3 D4", "M3", "M4"),
    "product": ("O3 I3", "D3", "O4 I4", "M3", "D4", "M4"),
}
RANK = {r: {c:i for i,group in enumerate(groups) for c in group.split()}
        for r,groups in LEVELS.items()}
COST = dict(vote=0, count=1, strict=1, orm=1, last=3, least=3, product=3)


def pick(pool, rule):
    if rule == "vote":
        words = [c[0] for c in pool]
        return pool[words.index(max(words, key=words.count))]
    return max(pool, key=RANK[rule].get)


def facts(pool, rule):
    best = pick(pool, rule)
    calls = len(pool)*COST[rule]
    spent = 7*len(pool) + sum(c[0] == "D" for c in pool) + calls
    return (any(c[0] == "M" for c in pool), best[0] == "M", best == "M4",
            len(pool), calls, spent)


class SearchLaws(unittest.TestCase):
    def test_every_ordered_pool_up_to_four(self):
        for n in range(1,5):
            pools = list(product(CODES,repeat=n))
            for p in (Q, (.25,)*4, (.6,0.,0.,.4)):
                prob = {y+r:x*w for y,x in zip("MOID",p)
                        for r,w in (("4",.75),("3",.25))}
                weights = [prod(map(prob.get,pool)) for pool in pools]
                for rule in COST:
                    buckets = {c:[] for c in CODES}
                    for pool,weight in zip(pools,weights):
                        winner = pick(pool,rule)
                        self.assertEqual(choose(pool,rule),winner)
                        buckets[winner].append(weight)
                    masses = {c:fsum(ws) for c,ws in buckets.items()}
                    hit, valid = exact(p,rule,n)
                    self.assertAlmostEqual(hit,masses["M3"]+masses["M4"],delta=4e-15)
                    self.assertAlmostEqual(valid,masses["M4"],delta=4e-15)
                    if rule != "vote":
                        selected = law(p,rule,n)
                        for c in CODES:
                            self.assertAlmostEqual(selected[c],masses[c],delta=4e-15)

    def test_word_multiplicity_and_first_maximum(self):
        self.assertEqual(choose(("I4","M3","M4"),"vote"),"M3")
        self.assertEqual(choose(("I3","M4","M4","I4"),"vote"),"I3")
        self.assertEqual(choose(("D4","M3"),"orm"),"D4")
        self.assertEqual(choose(("M3","D4"),"orm"),"M3")
        self.assertEqual(choose(("M3","D3"),"product"),"M3")
        self.assertEqual(choose(("M3","D4"),"product"),"D4")
        for bad in ((), ("M3","Y4")):
            with self.assertRaises(ValueError):
                choose(bad,"vote")
        with self.assertRaises(ValueError):
            exact(Q,"vote",0)
        for rule,n in [("vote",4),("strict",0)]:
            with self.assertRaises(ValueError):
                law(Q,rule,n)

    def test_product_loss_and_coverage(self):
        m,_,_,d = Q
        a,b,c = .75*m,.75*d,.25*m
        for n in (1,2,4,8,16):
            miss = (1-a)**n-(1-a-b)**n-(1-a-c)**n+(1-a-b-c)**n
            any_hit = 1-(1-m)**n
            all_good = 1-(1-a)**n
            for rule,loss in [("least",0.),("product",miss)]:
                hit,valid = exact(Q,rule,n)
                self.assertAlmostEqual(hit,any_hit-loss,delta=1e-14)
                self.assertAlmostEqual(valid,all_good,delta=1e-14)

    def test_pruning_and_shared_prefix_charges(self):
        # Three distinct openings, six notes, eight word-two branches.
        # Six short tails need four more predictions, two echoes need five.
        self.assertEqual(tree(False), ("M4",8,3+6+8+6*4+2*5,6+8+8))
        # Keep the three four-card prefixes, then the three distinct moves.
        bounded = ("M4",3,3+6+4+3*4,6+4+3)
        self.assertEqual(tree(True),bounded)
        self.assertEqual(tree(True,.5),bounded)
        # Pruning a prefix whose product is exactly 1/2 loses every answer.
        self.assertEqual(tree(True,.50001),("-",0,3+6+4,6+4))
        self.assertEqual(tree(True,.9),("-",0,3+6,6))


class Limits(unittest.TestCase):
    def test_recorded_stops_and_repeated_notes(self):
        m,_,_,d = Q
        for length in (1,5,6,7,8):
            ok,finished,used = capped(Q,length)
            self.assertAlmostEqual(ok,m if length >= 6 else 0.)
            self.assertAlmostEqual(finished,(1-d)*(length >= 6)+d*(length >= 7))
            self.assertAlmostEqual(used,1+min(length,6)+d*(length >= 7))
        for k in (1,2,4,8):
            # Each of four equally likely outcomes produces 3,4,4,4.
            last = any_good = 0
            for notes in product(range(4),repeat=k):
                last += bool(notes[-1])
                any_good += any(notes)
            self.assertEqual(recount(m,k),(m*(last/4**k),m*(any_good/4**k)))
        for f,args in [(capped,(Q,0)),(recount,(m,0))]:
            with self.assertRaises(ValueError):
                f(*args)

    def test_reserve_before_a_draw(self):
        self.assertEqual(CALLS,COST)
        for c in CODES:
            self.assertEqual(generation(c),7+(c[0]=="D"))
        pool = ("D4","M3","M4","O4")
        self.assertEqual(evaluate(pool,"product",cap=32),(1,1,1,3,9,31))
        self.assertEqual(evaluate(pool,"product",cap=31),(1,0,0,2,6,21))
        self.assertEqual(evaluate(pool,"strict",cap=32,early=True),(1,1,0,2,2,17))
        for rule,cost in COST.items():
            # Seven generation units suffice for M, but its identity is unknown.
            self.assertEqual(take(("M4",),rule,7+cost),((),0))
            with self.assertRaises(ValueError):
                evaluate(("M4",),rule,cap=7+cost)
        for opts in ({},{"n":0},{"n":5},{"n":4,"cap":32},{"n":4,"early":True},
                     {"cap":32,"early":True}):
            with self.assertRaises(ValueError):
                evaluate(pool,"vote",**opts)

    def test_stopping_on_the_first_strict_pass(self):
        for pool in product(CODES,repeat=4):
            end = next((i for i,c in enumerate(pool,1) if c[0]=="M"),4)
            short = evaluate(pool,"strict",cap=36,early=True)
            self.assertEqual(short,facts(pool[:end],"strict"))
            self.assertEqual(short[:3],evaluate(pool,"strict",n=4)[:3])


class MatchedStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(study())
        cls.sft = [r for r in cls.rows if r[0]=="SFT"]

    def test_saved_pools_and_independent_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"pools.csv"
            save(self.rows,path)
            self.assertEqual(path.read_bytes(),(REF/"ch09/pools.csv").read_bytes())
        initial = json.loads((REF/"ch04/control.json").read_text())
        q = initial["tags"]["child"]["reference"]
        policies = {("SFT",s):q for s in range(16)}
        with (REF/"ch08/swap.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if row["arm"] in ("count","strict") and row["block"]=="16":
                    policies[row["arm"],int(row["seed"])] = [float(row[y]) for y in "MOID"]
        self.assertEqual(len(policies),48)
        self.assertEqual(len(self.rows),48*128)
        actual = {(a,s,t):(single,*batch) for a,s,t,single,batch in self.rows}
        self.assertEqual(len(actual),len(self.rows))
        for (arm,seed),p in policies.items():
            fresh, stream = Random(f"fresh:{seed}"), Random(f"pool:{seed}")
            bounds = [fsum(p[:i])/fsum(p) for i in (1,2,3)]

            def one(rng):
                u = rng.random()
                word = "MOID"[sum(u>=b for b in bounds)]
                return word+("3" if rng.random()>=.75 else "4")

            for trial in range(128):
                self.assertEqual(actual[arm,seed,trial],
                                 (one(fresh),*(one(stream) for _ in range(16))))

    def test_matched_pools_and_budget_summaries(self):
        for rule,cost in COST.items():
            for opts in ({"n":4},{"cap":32},{"cap":64}):
                records = []
                for *_,pool in self.sft:
                    if "n" in opts:
                        kept = pool[:4]
                    else:
                        # Prefix j is affordable if j-1 actual charges plus
                        # one maximum reservation fit, regardless of draw j.
                        used = 0
                        for j,c in enumerate(pool):
                            if used+8+cost > opts["cap"]:
                                break
                            used += 7+(c[0]=="D")+cost
                        else:
                            self.fail("list exhausted before budget")
                        kept = pool[:j]
                    records.append(facts(kept,rule))
                expected = tuple(sum(x)/2048 for x in zip(*records))
                self.assertEqual(summary(self.sft,rule,**opts),expected)

    def test_paired_seed_uncertainty(self):
        for other,col in [("orm",1), ("product",1), ("strict",2)]:
            blocks = [0]*16
            for _,seed,_,_,pool in self.sft:
                left = facts(pool[:4],"least")[col]
                right = facts(pool[:4],other)[col]
                blocks[seed] += left-right
            mean = sum(blocks)/2048
            se = sqrt(fsum((b/128-mean)**2 for b in blocks)/(16*15))
            got = contrast(self.sft[::-1],"least",other,col)
            self.assertAlmostEqual(got[0],mean)
            self.assertAlmostEqual(got[1],se)

    def test_reject_incompatible_pairs(self):
        rest = self.sft[1:]
        for rows in (rest, rest+rest[:1], rest+[self.rows[2048]],
                     rest+[("SFT",0,128,"M4",self.sft[0][-1])]):
            with self.assertRaises(ValueError):
                contrast(rows,"least","orm",1)
