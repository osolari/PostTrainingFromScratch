"""Estimate success under the named policy that finishes a prefix."""
import csv
from math import expm1, fsum, isfinite, log1p
from random import Random
from step_01_traces import LABELS, Q, REFS, outcome, steps, trace


def policies(path=REFS/"ch08/swap.csv"):
    rows = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] not in ("count","strict") or int(r["block"]) != 16:
                continue
            key = r["arm"], int(r["seed"])
            p = tuple(float(r[y]) for y in LABELS)
            if key in rows or r["rule"] != key[0]:
                raise ValueError("duplicate or mismatched policy")
            if not all(isfinite(v) and v > 0 for v in p) or abs(fsum(p)-1)>3e-12:
                raise ValueError("invalid leaf probabilities")
            rows[key] = tuple(v/fsum(p) for v in p)
    if set(rows) != {(a,i) for a in ("count","strict") for i in range(16)}:
        raise ValueError("incomplete policy set")
    return rows


def suffixes(p, prefix):
    rows = []
    for y, mass in zip(LABELS,p,strict=True):
        if not isfinite(mass) or mass < 0:
            raise ValueError("invalid prefix mass")
        t = trace(y+"4")
        if t.words[:len(prefix)] == prefix and mass > 0:
            rows.append((t,mass))
    if not rows:
        raise ValueError("prefix outside policy support")
    z = fsum(prob for _,prob in rows)
    return [(t,prob/z) for t,prob in rows]


def probe(p, prefix, k=8, trials=1024):
    if k < 1 or trials < 1:
        raise ValueError("need positive budgets")
    rows = suffixes(p, prefix)
    paths, weights = zip(*rows)
    v = fsum(w*outcome(t) for t,w in rows)
    rng = Random(9)
    hits = any_hit = tokens = 0
    for _ in range(trials):
        sample = rng.choices(paths,weights,k=k)
        n = sum(map(outcome,sample))
        hits += n
        any_hit += int(n > 0)
        tokens += sum(len(t.words)+1-len(prefix) for t in sample)
    coverage = -expm1(k*log1p(-v)) if v < 1 else 1.
    return v, hits/(k*trials), coverage, any_hit/trials, tokens


if __name__ == "__main__":
    saved = policies()
    print("policy   prefix      value    mean8    P(any)   any8    tokens")
    for name,p in (("SFT",Q),("count0",saved["count",0]),("strict0",saved["strict",0])):
        for prefix in ((), ("Air",), ("Air","Air")):
            *values, cost = probe(p,prefix)
            tag = " ".join(prefix) or "start"
            print(f"{name:8} {tag:9}",*(f"{x:8.5f}" for x in values), f"{cost:7}")
    v = fsum(w*outcome(t) for t,w in suffixes(Q,("Air",)))
    print(f"M3 after Air {v:.6f} valid first step",steps(trace("M3"))[0])
