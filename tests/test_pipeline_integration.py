"""Replay the mixed recipe and every student fit from Chapter 10 probabilities."""
from bisect import bisect
import csv
from itertools import accumulate, product
import json
from math import exp, fsum, inf, log, sqrt
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference/ch11"
sys.path.insert(0, str(BOOK / "ch11/01_main-chapter-code"))
from step_04_mixed import mixed, retrain
from step_05_recipes import STAGES, audit
from step_06_train import advance, export, extend, fresh, restore, save


def read(name):
    with (REF / name).open(newline="") as f:
        return list(csv.DictReader(f))


# Recover the centered reward up to rounding by inverting the teacher tilt.
LABELS = "MOID"
S, T = [[float(row[k]) for k in LABELS] for row in read("../ch10/rounds.csv")[:2]]
LOG_RATIO = [log(t/s) for s,t in zip(S,T)]
U = [v-fsum(LOG_RATIO)/4 for v in LOG_RATIO]
V = [1,0,0,0]
ARMS = ("rl","filter","hard","soft")


def root(p):
    return [p[0]+p[3],p[1],p[2]]


def split(x,base=S):
    a,o,i = x
    return [a*base[0]/root(base)[0],o,i,a*base[3]/root(base)[0]]


def reweight(x,d):
    mass = [p*exp(v) for p,v in zip(x,d,strict=True)]
    return [m/sum(mass) for m in mass]


def refine(p):
    # Average reward inside the tied branch before exponentiating.
    r = [(u+v)/2 for u,v in zip(U,V)]
    air = (p[0]*r[0]+p[3]*r[3])/(p[0]+p[3])
    return reweight(p,[air,r[1],r[2],air])


def sample(p,stream):
    rng = Random("ch11:"+stream)
    cdf = list(accumulate(p))
    return "".join(LABELS[bisect(cdf,rng.random()*cdf[-1])] for _ in range(32))


def pick(d,k):
    # The fitted AI preference order is M > D > O > I. Break ties by position.
    indices = []
    for j in range(0,len(d),k):
        best = next(y for y in "MDOI" if y in d[j:j+k])
        indices.append(d.index(best,j))
    return "".join(d[i] for i in indices)," ".join(str(i+1) for i in indices)


def counts(d):
    return [d.count(k)/len(d) for k in LABELS]


def tokens(d):
    return 6*len(d)+d.count("D")


def step(p,arm,d,kept):
    x = root(p)
    if arm == "rl":
        # Literal leave-one-out baseline and full score, including the -x term.
        r = [log(T[j]/p[j]) for j in map(LABELS.index,d)]
        adv = [z-fsum(r[:i]+r[i+1:])/(len(r)-1) for i,z in enumerate(r)]
        g = [fsum(a*((y in group)-q) for y,a in zip(d,adv))/len(d)
             for group,q in zip(("MD","O","I"),x)]
    else:
        target = T if arm == "soft" else counts(kept)
        g = [q-a for q,a in zip(root(target),x)]
    return split(reweight(x,g))


def divergence(p,q):
    if any(a and not b for a,b in zip(p,q)):
        return inf
    return fsum(a*log(a/b) for a,b in zip(p,q) if a)


class Pipeline(unittest.TestCase):
    def check_metrics(self,row,p):
        metrics = dict(zip(LABELS,p,strict=True))
        metrics.update(V=p[0],reward=fsum(a*b for a,b in zip(p,U)),
                       kl_parent=divergence(p,S),kl_from_teacher=divergence(T,p))
        for key,value in metrics.items():
            self.assertAlmostEqual(float(row[key]),value,delta=1e-10,msg=key)

    def test_every_mixed_branch_and_parent(self):
        records = iter(read("mixed.csv"))
        generator = reweight(S,V)
        for seed in range(16):
            d = sample(generator,f"mixed:{seed}:1")
            k,idx = pick(d,2)
            data = counts(k)
            # Pool 16 observations with four prior pseudo-observations.
            def fit(base):
                return split([(a+4*b)/5 for a,b in zip(root(base),root(data))],base)
            cold,warm = fit(S),fit(generator)
            expected = {"cold":S,"verified":generator,"selected":data,"reset":cold,
                        "refined":refine(cold),"root only":split(root(warm)),
                        "warm":warm,"warm mix":refine(warm)}
            draws,kept,actual = mixed(seed)
            self.assertEqual((draws,kept),(d,k))
            self.assertEqual(actual.keys(),expected.keys())
            for name,p in expected.items():
                row = next(records)
                self.assertEqual((row["stage"],int(row["seed"]),row["indices"],
                                  row["draws"],row["kept"]),(name,seed,idx,d,k))
                self.check_metrics(row,p)
                for a,b in zip(actual[name],p,strict=True):
                    self.assertAlmostEqual(a,b,delta=1e-10)
        self.assertIsNone(next(records,None))
        with self.assertRaises(ValueError):
            retrain(S,"M",-1)

    def test_every_draw_update_budget_and_paired_error(self):
        records = read("students.csv")
        order = list(product(range(1,5),ARMS,range(16)))
        policies = {}
        costs = {a:[0,0,0] for a in ARMS}
        for row,(t,arm,seed) in zip(records,order,strict=True):
            self.assertEqual((int(row["round"]),row["arm"],int(row["seed"])),(t,arm,seed))
            p = policies.get((arm,seed),S)
            d = "" if arm=="soft" else sample(T if arm=="hard" else p,f"study:{seed}:{t}")
            k,idx = pick(d,4) if arm=="filter" else (d if arm=="hard" else "","")
            self.assertEqual((row["draws"],row["kept"],row["indices"]),(d,k,idx))
            charges = [tokens(d),32 if arm in ("rl","filter") else 0,tokens(k)]
            self.assertEqual([int(row[m]) for m in ("generated","scores","targets")],charges)
            costs[arm] = [x+y for x,y in zip(costs[arm],charges)]
            result = policies[arm,seed] = step(p,arm,d,k)
            self.check_metrics(row,result)

        lines = (REF/"step_06_train.txt").read_text().splitlines()
        for a,line in zip(ARMS,lines[1:5],strict=True):
            self.assertEqual(list(map(float,line.split()[4:])),[round(v/16,2) for v in costs[a]])
        for a,b in (("filter","rl"),("hard","rl"),("hard","soft")):
            delta = [policies[a,i][0]-policies[b,i][0] for i in range(16)]
            mean = sum(delta)/16
            se = sqrt(sum((z-mean)**2 for z in delta)/(16*15))
            line, = [l for l in lines if l.startswith(f"{a} - {b} ")]
            self.assertEqual(line.split()[-2:],[f"{mean:+.6f}",f"{se:.6f}"])

    def test_replay_and_every_resume_boundary(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            full = extend(fresh(),4)
            export(full,out)
            expected = {p.name:p.read_bytes() for p in out.iterdir()}
            for name in ("students.csv","mixed.csv"):
                self.assertEqual(expected[name],(REF/name).read_bytes())
            for stop in range(1,4):
                export(extend(fresh(),stop),out)
                resumed = extend(restore(out/"checkpoint.json"),4)
                self.assertEqual(resumed,full)
                export(resumed,out)
                self.assertEqual({p.name:p.read_bytes() for p in out.iterdir()},expected)

    def test_damaged_or_incompatible_checkpoint(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"state.json"
            save(extend(fresh(),1),path)
            obj = json.loads(path.read_text())
            obj["state"]["history"][0][3] = "D"*32
            path.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                restore(path)
            # Re-saving makes the digest consistent. Check the remaining guards.
            for edit in (lambda s:s["spec"]["inputs"].clear(),
                         lambda s:s["history"].pop(),
                         lambda s:s["history"].reverse()):
                state = extend(fresh(),1)
                edit(state)
                save(state,path)
                with self.assertRaises(ValueError):
                    restore(path)
            for stop in (0,5):
                with self.assertRaises(ValueError):
                    extend(extend(fresh(),1),stop)
            with self.assertRaises(ValueError):
                advance("unknown",root(S),0,1)

    def test_recipe_invariants(self):
        audit(STAGES)
        for i in range(len(STAGES)):
            for rows in (STAGES[:i]+STAGES[i+1:],STAGES+(STAGES[i],)):
                with self.assertRaises(ValueError):
                    audit(rows)
        for name,edit in (("R1-SFT",dict(weights="R1-RL")),
                          ("R1-KD",dict(signal="logits")),
                          ("Q3-on",dict(signal="text")),
                          ("Q3-on",dict(data="teacher")),
                          ("Q3-RL",dict(weights="Q3-8B"))):
            with self.assertRaises(ValueError):
                audit([s._replace(**edit) if s.name==name else s for s in STAGES])
