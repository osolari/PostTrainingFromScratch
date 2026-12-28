"""Fit the same soft comparisons through a score table and through DPO."""
from math import exp, fsum, isfinite, log, log1p
from step_01_records import LABELS, PAIRS, Q, R, counts, softmax, split
from step_02_revise import reference
from step_03_judge import labels, sigmoid


def edges(weighted=True):
    freq = counts(split())
    target = labels()
    n = sum(freq[k] for k in PAIRS) if weighted else len(PAIRS)
    return [(LABELS.index(i),LABELS.index(j),target[i+j],
             (freq[i+j] if weighted else 1)/n) for i,j in PAIRS]


def check_reference(ref,beta=1.):
    if not isfinite(beta) or beta<=0:
        raise ValueError("positive finite beta required")
    if ref is not None and (not all(0<x<=1 for x in ref) or abs(fsum(ref)-1)>1e-12):
        raise ValueError("positive normalized reference required")


def tilt(ref,u,beta=1.):
    check_reference(ref,beta)
    if not all(isfinite(a) for a in u):
        raise ValueError("finite scores required")
    if not isfinite(max(map(abs,u))/beta):
        peak = max(u)
        u = [a-peak for a in u]
    return softmax([log(x)+a/beta for x,a in zip(ref,u,strict=True)])


def gradient(score,rows):
    g = [0.]*4
    for i,j,t,w in rows:
        err = w*(sigmoid(score[i]-score[j])-t)
        g[i] += err
        g[j] -= err
    return tuple(g)


def fit(rows,ref=None,beta=1.,steps=4096):
    check_reference(ref,beta)
    if ref is not None and (len(ref)!=4 or not isfinite(3./beta)):
        raise ValueError("need four masses and a finite step")
    rows = tuple(rows)
    start = [0.]*4 if ref is None else list(map(log,ref))
    z = start
    for _ in range(steps):
        if ref is None:
            g = gradient(z,rows)
            rate = 3.
        else:
            u = [beta*(a-b) for a,b in zip(z,start)]
            g = gradient(u,rows)
            rate = 3./beta  # (3/beta**2) times beta
        z = [a-rate*b for a,b in zip(z,g)]
    return tuple(z) if ref is None else softmax(z)


def loss(u,rows):
    return fsum(w*((1-t)*max(z,0)+t*max(-z,0)+log1p(exp(-abs(z))))
                for i,j,t,w in rows for z in [u[i]-u[j]])


if __name__ == "__main__":
    rows = edges()
    u = fit(rows)
    print("edge    n    target   fitted")
    for i,j,t,w in rows:
        print(f"{LABELS[i]+LABELS[j]}   {counts(split())[LABELS[i]+LABELS[j]]:4}   {t:.5f}  {sigmoid(u[i]-u[j]):.5f}")
    print("BT",*(f"{x:+.6f}" for x in u))
    print(f"loss {loss(u,rows):.6f}  max gradient {max(map(abs,gradient(u,rows))):.12f}")
    print("policy           M        O        I        D")
    sl = reference()
    for name,p in [("SFT",Q),("revised",sl),("BT+KL",tilt(sl,u)),
                   ("direct",fit(rows,sl)),("one/edge",tilt(sl,fit(edges(False)))),
                   ("draft ref",tilt(reference(False),u)),("SFT ref",tilt(Q,u)),
                   ("old count",tilt(sl,R))]:
        print(f"{name:10}",*(f"{x:.6f}" for x in p))
