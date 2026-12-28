"""Track absolute likelihoods and change only the policy coordinates."""
from math import fsum, log
from step_01_inverse import softmax
from step_02_edges import edges
from step_03_margin import terms
from step_04_cache import caches, fit, tree


def tilted(c, weights, features):
    u = [a+fsum(w*x for w,x in zip(weights, row, strict=True))
         for a, row in zip(c.logq, features)]
    p = softmax(u)
    mean = [fsum(x*y for x,y in zip(p, column))
            for column in zip(*features)]
    jac = [tuple(x-m for x,m in zip(row, mean)) for row in features]
    return p, jac


def flat(c, weights):
    basis = [tuple(int(i == j) for j in range(4)) for i in range(4)]
    return tilted(c, weights, basis)


def tied(c, weights):
    return tilted(c, weights, [(1, 0), (0, 1), (0, 0), (2, 0)])


MODELS = {"tree": (tree, 5), "flat": (flat, 4), "tied": (tied, 2)}


def runs(saved, rows):
    rows = tuple(rows)
    return {name: fit(saved, rows, policy=f, size=n)
            for name, (f, n) in MODELS.items()}


if __name__ == "__main__":
    saved, rows = caches(), edges()
    results = runs(saved, rows)
    q = saved["child"].q
    print("step    log O     log I    margin O/I   P(D|H)")
    for k in (0, 1, 4, 16, 64, 256):
        _, _, (m,o,i,d) = results["tree"][1][k]
        margin = log(o/q[1])-log(i/q[2]) if k else 0.
        print(f"{k:4} {log(o):9.5f} {log(i):9.5f}"
              f" {margin:12.6f} {d/(m+d):9.6f}")
    print("model     loss       M        O        I        D")
    for name, (weights, trace) in results.items():
        _, value, p = trace[-1]
        print(f"{name:5}", *(f"{x:9.7f}" for x in (value, *p)))
    print("margin   1:0 loss   3:1 loss")
    for margin in (0., 1., 5., 10.):
        single = terms(margin, 1., 1, 0)[0]
        mixed = terms(margin, 1., 3, 1)[0]/4
        print(f"{margin:6.1f}   {single:8.6f}   {mixed:8.6f}")
