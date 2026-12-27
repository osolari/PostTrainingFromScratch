"""Replay matched candidate lists at equal counts and equal cost limits."""
import argparse
import csv
from functools import cache
from math import factorial, fsum, prod, sqrt
from random import Random
from statistics import fmean, stdev
from step_01_traces import LABELS, Q, outcome, steps, trace
from step_02_futures import policies
from step_04_search import CALLS, choose, generation, law
from step_05_limits import take

ARMS = ("SFT","count","strict")
SEEDS = range(16)
TRIALS = 128
SIZES = (1,2,4,8,16)


def draw(p, rng):
    letter = rng.choices(LABELS,p)[0]
    return letter+("4" if rng.random() < .75 else "3")


def study():
    trained = policies()
    for arm in ARMS:
        for seed in SEEDS:
            p = Q if arm == "SFT" else trained[arm,seed]
            fresh = Random(f"fresh:{seed}")
            stream = Random(f"pool:{seed}")
            for trial in range(TRIALS):
                one = draw(p,fresh)
                pool = tuple(draw(p,stream) for _ in range(16))
                yield arm,seed,trial,one,pool


def save(rows, path):
    with open(path,"w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["policy","seed","trial","fresh",*(f"draw{i+1}" for i in range(16))])
        for arm,seed,trial,one,pool in rows:
            w.writerow([arm,seed,trial,one,*pool])


def vote_exact(p,n):
    if n < 1:
        raise ValueError("empty vote")
    # Multinomial probability of each count vector, in M O I D order.
    terms = []
    for m in range(n+1):
        for o in range(n-m+1):
            for i in range(n-m-o+1):
                k = (m,o,i,n-m-o-i)
                if m != max(k):
                    continue
                mass = factorial(n)*prod(x**a/factorial(a) for x,a in zip(p,k))
                terms.append(mass/k.count(m))
    return fsum(terms)


def exact(p, rule, n):
    if rule == "vote":
        hit = vote_exact(p,n)
        return hit,.75*hit
    w = law(p,rule,n)
    return w["M4"]+w["M3"],w["M4"]


@cache
def audit(c):
    t = trace(c)
    return outcome(t),int(all(steps(t)))


def evaluate(pool, rule, n=None, cap=None, early=False):
    if (n is None) == (cap is None):
        raise ValueError("specify exactly one limit")
    if cap is None:
        if early or not 1 <= n <= len(pool):
            raise ValueError("invalid fixed count")
        kept = pool[:n]
        spent = sum(map(generation,kept))+CALLS[rule]*n
    else:
        kept,spent = take(pool,rule,cap,early)
    if not kept:
        raise ValueError("empty search")
    best = choose(kept,rule)
    cover = int(any(audit(c)[0] for c in kept))
    return cover,*audit(best),len(kept),len(kept)*CALLS[rule],spent


def summary(rows, rule, **kwargs):
    cols = zip(*(evaluate(pool,rule,**kwargs) for _,_,_,_,pool in rows))
    return tuple(fmean(col) for col in cols)


def contrast(rows, left, right, col):
    by_seed = {s:[] for s in SEEDS}
    expected = {(s,i) for s in SEEDS for i in range(TRIALS)}
    keys = {(s,i) for _,s,i,_,_ in rows}
    if keys != expected or len(rows) != len(keys) or len({r[0] for r in rows}) != 1:
        raise ValueError("incomplete matched blocks")
    for _,s,_,_,pool in rows:
        diff = evaluate(pool,left,n=4)[col]-evaluate(pool,right,n=4)[col]
        by_seed[s].append(diff)
    delta = [fmean(x) for x in by_seed.values()]
    return fmean(delta),stdev(delta)/sqrt(len(delta))


def report(rows):
    data = {a:[r for r in rows if r[0] == a] for a in ARMS}
    print("policy    fresh  any@4   vote   count     ORM   least product")
    for arm,group in data.items():
        values = [fmean(audit(r[3])[0] for r in group)]
        values.append(summary(group,"strict",n=4)[0])
        for rule in ("vote","count","orm","least","product"):
            values.append(summary(group,rule,n=4)[1])
        print(f"{arm:7}",*(f"{x:7.4f}" for x in values))
    print("SFT       any      V    all  tries calls  units")
    for options in (dict(n=4),dict(cap=32),dict(cap=64)):
        print("limit",*(f"{key}={v}" for key,v in options.items()))
        for rule in CALLS:
            a,v,g,l,c,u = summary(data["SFT"],rule,**options)
            print(f"{rule:7} {a:.4f} {v:.4f} {g:.4f} {l:5.2f} {c:5.2f} {u:6.2f}")
        if "cap" in options:
            vals = summary(data["SFT"],"strict",early=True,**options)
            print("early  ",*(f"{x:.4f}" for x in vals))
    print("SFT paired at n=4       delta        SE")
    for other,j in [("orm",1),("product",1),("strict",2)]:
        d,se = contrast(data["SFT"],"least",other,j)
        print(f"least - {other:7} {('V','all')[j-1]:3} {d:+10.6f} {se:9.6f}")
    print("exact SFT    V@1     V@2     V@4     V@8    V@16  all@4")
    for rule in CALLS:
        ys = [exact(Q,rule,n)[0] for n in SIZES]
        print(f"{rule:9}",*(f"{v:7.5f}" for v in (*ys,exact(Q,rule,4)[1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv")
    args = parser.parse_args()
    records = list(study())
    report(records)
    if args.csv:
        save(records,args.csv)
