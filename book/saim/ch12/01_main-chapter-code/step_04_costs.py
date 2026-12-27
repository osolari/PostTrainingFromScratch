"""Count work by stage and compare two serving rules at matched quality."""
from math import floor
from statistics import fmean
from step_01_protocol import LABELS, POLICIES, S, SEEDS, WORDS
from step_02_paired import by_seed, study


def charges(arm):
    rows = [r for r in study()[1] if r["arm"]==arm]
    units = ("generated","scores","targets")
    return tuple(sum(int(r[k]) for r in rows)/len(SEEDS) for k in units)


def length(p):
    return sum(q*(1+len(WORDS[k].split())) for q,k in zip(p,LABELS))


def match(p,target):
    # Randomize between two and three precommitted attempts.
    a = 1-(1-p)**2
    b = 1-(1-p)**3
    if not (0<p<1 and a<b and a<=target<=b):
        raise ValueError("outside the two-to-three bracket")
    return (target-a)/(b-a)


def cheaper(fixed,served,other):
    if fixed<0 or min(served,other)<0:
        raise ValueError("negative cost")
    if served>=other:
        return None
    return floor(fixed/(other-served))+1


def bill(score=1.,train=1.,overhead=0.):
    if min(score,train,overhead)<0:
        raise ValueError("negative price")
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
