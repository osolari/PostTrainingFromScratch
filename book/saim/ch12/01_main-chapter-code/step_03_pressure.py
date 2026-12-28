"""Compare three selectors and two ways of optimizing the count reward."""
from math import fsum, isfinite, log, log1p
from statistics import fmean
from step_01_protocol import LABELS, POLICIES, R, S, U, dot, kl, valid
from step_06_select import level_mass
from step_02_paired import by_seed, contrast
from step_04_fit import tilt


def pick(d,scores):
    return max(range(len(d)),key=lambda j:scores[LABELS.index(d[j])])


def best_of(p,n,scores):
    check_inputs(p,n,scores)
    w = []
    for i,r in enumerate(scores):
        below = fsum(q for q,v in zip(p,scores,strict=True) if v<r)
        above = fsum(q for q,v in zip(p,scores,strict=True) if v>r)
        w.append(level_mass(below,p[i],above,n))
    return tuple(w)


def check_inputs(p,n,scores):
    valid(p)
    if type(n)!=int or n<1:
        raise ValueError("positive integer budget required")
    if len(scores)!=4 or len(set(scores))!=4 or not all(map(isfinite,scores)):
        raise ValueError("finite strict ranking required")


def rates(arm,n,scores):
    return [best_of(p,n,scores)[0] for p in by_seed(arm)]


def paths():
    for n in (1,2,3,4,5,8,16,32,64,128,256):
        yield "select",n,best_of(S,n,R)
    for t in (0,.25,.5,1,1.5,2,3,4,6):
        yield "tilt",t,tilt(S,[t*r for r in R]) if t else S


def frontier():
    for name,budget,p in paths():
        yield name,budget,dot(p,R),p[0],p[3],kl(p,S)


def stationary(p):
    # Continuous optimum in n for a count selector. Inspect both neighbors.
    m,o,i,d = valid(p)
    if min(d,m,o+i)<=0 or d>=1:
        raise ValueError("need positive echo, pass and residual masses")
    # a-b = log(1+m/(o+i)) can be tiny even when both logs are large.
    a = log1p(-d)
    gap = log1p(m/(o+i)) if m<=o+i else a-log(o+i)
    ratio = gap/(-a)
    numerator = log1p(ratio) if isfinite(ratio) else log(gap-a)-log(-a)
    return numerator/gap


if __name__ == "__main__":
    print("policy    first    any@4   count@4   count@128")
    for a in POLICIES:
        row = [fmean(rates(a,n,r)) for n,r in ((1,R),(4,U),(4,R),(128,R))]
        print(f"{a:8}",*(f"{v:.6f}" for v in row))
    d,se = contrast(rates("filter",4,R),rates("rl",4,R))
    print(f"filter - rl  {d:+.6f}  SE {se:.6f}")
    print("method  k or t    proxy      pass      echo      KL")
    for name,b,*vals in frontier():
        print(f"{name:6} {b:7}",*(f"{v:9.6f}" for v in vals))
    print(f"stationary k {stationary(S):.4f}")
