"""Two extensions of a four-reply law to the original word model."""
from copy import deepcopy
from math import exp, fsum, isfinite, log, log1p
from statistics import fmean
from step_01_protocol import (CORE, LABELS, S, START, VOCAB, WORDS, brier,
                              parent, pretrain, revised, score, valid)
from step_02_paired import by_seed
READERS = ("child","student","visitor")

def transport(p,tag,route="shared",ice_shift=0.):
    if route not in ("shared","gated") or tag not in READERS:
        raise ValueError("unknown extension")
    if min(valid(p))<=0 or not isfinite(ice_shift):
        raise ValueError("positive menu law and finite shift required")
    m = deepcopy(revised())
    if tag=="visitor":
        m[tag] = {v:(m["child"][v]+m["student"][v])/2 for v in VOCAB}
    ratio = [log(q/s) for q,s in zip(p,S,strict=True)]
    if abs(ratio[0]-ratio[3])>1e-10:
        raise ValueError("cannot change the echo split at the start")
    if route=="shared" or tag=="child":
        for word,delta in zip(("Air","Rayleigh","Ice"),ratio[:3]):
            m[START][word] += delta
    m[START]["Ice"] += ice_shift
    return m


def measure(m,tag):
    raw = tuple(exp(score(m,tag,WORDS[k])) for k in LABELS)
    return fsum(raw),tuple(v/fsum(raw) for v in raw)


def law(p,tag,route="shared",ice_shift=0.):
    return measure(transport(p,tag,route,ice_shift),tag)


def margins(p,route):
    _,c = law(p,"child",route)
    _,s = law(p,"student",route)
    a,b = log(c[0]/c[1]), log(s[0]/s[1])
    return c[0],s[1],(c[0]+s[1])/2,a,b,a-b


def evidence(m):
    return tuple(log(measure(m,t)[1][0]/measure(m,t)[1][1])
                 for t in ("child","student"))


def threshold(p,n):
    # Detection probability after n independent tries.
    from math import expm1
    if not 0<=p<=1 or type(n)!=int or n<0:
        raise ValueError("probability and nonnegative count required")
    if p==1:
        return float(n>0)
    return -expm1(n*log1p(-p))


if __name__ == "__main__":
    print("policy      child margin   student margin   gap")
    for name,m in (("base",pretrain()),("SFT",parent()),("revised",revised())):
        a,b = evidence(m)
        print(f"{name:10} {a:11.6f} {b:15.6f} {a-b:10.6f}")
    print("policy   lift     child M   student O   avg     gap")
    for a in ("parent","rl","filter","hard","soft"):
        for r in ("shared","gated"):
            v = list(map(fmean,zip(*(margins(q,r) for q in by_seed(a)))))
            print(f"{a:7} {r:7} {v[0]:9.6f} {v[1]:9.6f} {v[2]:9.6f} {v[5]:9.6f}")
    text = "blue light around Air spreads"
    for name,m in (("base",pretrain()),("revised",revised())):
        v = exp(score(m,"child",text))
        print(f"{name:8} rare {v:.8g} detect@1024 {threshold(v,1024):.8g}")
