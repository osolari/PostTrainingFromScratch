"""Count work by stage and compare two serving rules at matched quality."""
from math import floor, isfinite
from statistics import fmean
from step_01_protocol import LABELS, POLICIES, S, SEEDS, WORDS, valid
from step_02_paired import by_seed, study


def charges(arm):
    if arm not in POLICIES:
        raise ValueError("unknown policy")
    rows = [r for r in study()[1] if r["arm"]==arm]
    units = ("generated","scores","targets")
    return tuple(sum(int(r[k]) for r in rows)/len(SEEDS) for k in units)


def length(p):
    valid(p,tol=2.1e-10)  # Four masses rounded to ten decimals.
    return sum(q*(1+len(WORDS[k].split())) for q,k in zip(p,LABELS))


def match(p,target):
    # Randomize between two and three precommitted attempts.
    a = p*(2-p)
    gain = p*(1-p)**2
    if not (0<p<1 and a<a+gain and a<=target<=a+gain):
        raise ValueError("outside the two-to-three bracket")
    return 1. if target==a+gain else (target-a)/gain


def cheaper(fixed,served,other):
    if not all(isfinite(x) and x>=0 for x in (fixed,served,other)):
        raise ValueError("need finite nonnegative costs")
    if served>=other:
        return None
    return floor(fixed/(other-served))+1


def bill(score=1.,train=1.,overhead=0.):
    if not all(isfinite(x) and x>=0 for x in (score,train,overhead)):
        raise ValueError("need finite nonnegative prices")
    ps = by_seed("filter")
    f = fmean(q[0] for q in ps)
    extra = match(S[0],f)
    gen,lookups,targets = charges("filter")
    fixed = gen+score*lookups+train*targets+overhead
    single = fmean(length(q) for q in ps)
    attempt = length(S)+score
    return extra,fixed,single,(2+extra)*attempt,f/S[0]*attempt


if __name__ == "__main__":
    print("arm      generated scores targets   served")
    for a in POLICIES:
        served = fmean(length(q) for q in by_seed(a))
        print(f"{a:7} {charges(a)[0]:10.4f} {charges(a)[1]:6.0f} "
              f"{charges(a)[2]:7.4f} {served:9.6f}")
    print("score  third    fixed   single  batch   early   break-even")
    for price in (0.,1.,4.):
        q,c,x,y,z = bill(price)
        print(f"{price:4.1f} {q:8.5f} {c:8.2f} {x:7.4f} {y:7.4f} {z:7.4f} "
              f"{cheaper(c,x,y):4} {cheaper(c,x,z):4}")
