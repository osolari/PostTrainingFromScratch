"""Leave one observation out, retaining duplicates and all ties."""
from itertools import combinations_with_replacement
from math import factorial, fsum, isfinite, prod
from statistics import fmean
from step_01_sequences import (average, dot, estimate, first, game,
                               reinforce, shaped)


def centered(values):
    if not all(map(isfinite, values)):
        raise ValueError("need finite rewards")
    # Subtract a common offset before forming the group mean.
    low = min(values)
    shift = [x-low for x in values]
    mean = fmean(shift)
    return tuple(x-mean for x in shift)


def loo(values):
    n = len(values)
    if n < 2:
        raise ValueError("leave-one-out needs at least two draws")
    return tuple(n*x/(n-1) for x in centered(values))


def rloo(task, b, ids):
    f = shaped(task, b)
    return estimate(b, ids, loo([f[i] for i in ids]))


def histograms(b, n):
    for ids in combinations_with_replacement(range(len(b)), n):
        counts = [ids.count(i) for i in range(len(b))]
        ways = factorial(n)//prod(map(factorial, counts))
        yield ways*prod(x**k for x, k in zip(b, counts)), ids


def moments(pairs):
    w, grads = zip(*pairs)
    assert abs(fsum(w)-1) < 1e-12
    mu = average(w, grads)
    tr = fsum(a*fsum((x-y)**2 for x,y in zip(g, mu))
              for a, g in zip(w, grads))
    return mu, tr


if __name__ == "__main__":
    task = game()
    b = task.q
    ids = first(task)
    a = loo([task.r[i] for i in ids])
    print("weights", *(f"{x:+.4f}" for x in a))
    print("first", *(f"{x:+.6f}" for x in rloo(task, b, ids)))
    print(" G  cases      E g_D    trace     P(g_D<0)   P(no D)")
    for n in (2, 4, 8, 16):
        pairs = [(w, rloo(task, b, ids)) for w, ids in histograms(b,n)]
        mu, tr = moments(pairs)
        neg = fsum(w for w, g in pairs if g[4] < -1e-13)
        assert max(abs(x-y) for x,y in
                   zip(mu, reinforce(b, task.r))) < 1e-12
        print(f"{n:2} {len(pairs):6} {mu[4]:+.7f} {tr:9.6f}",
              f"{neg:10.6f} {(1-b[3])**n:10.6f}")
    for has_d in (False, True):
        subset = [(w, rloo(task,b,js)[4]) for w,js in histograms(b,8)
                  if (3 in js) == has_d]
        mass = fsum(w for w,_ in subset)
        part = fsum(w*g for w,g in subset)
        print(f"D={int(has_d)}  mass={mass:.6f}  mean={part/mass:+.6f}",
              f"contribution={part:+.6f}")
