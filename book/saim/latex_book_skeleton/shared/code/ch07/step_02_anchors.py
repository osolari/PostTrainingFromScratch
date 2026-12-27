"""Compare detached baselines and compute variance in the five logits."""
from math import fsum
from statistics import fmean
from step_01_sequences import (branches, dot, estimate, first, game,
                               reinforce, scores, shaped)


def greedy(p):
    root, fork = branches(p)
    j = max(range(3), key=root.__getitem__)
    return j if j else (3 if fork[1] > fork[0] else 0)


def anchors(b, f):
    norms = [dot(s, s) for s in scores(b)]
    w = [pj*nj for pj, nj in zip(b, norms)]
    return {"zero": 0., "greedy": f[greedy(b)], "mean": dot(b, f),
            "optimal": dot(w, f)/fsum(w)}


def trace(b, f, c, size):
    g = reinforce(b, f)
    second = fsum(x*(r-c)**2*dot(s, s)
                  for x, r, s in zip(b, f, scores(b)))
    return (second-dot(g, g))/size


def moving(b, ids, f, past, rate):
    batch = [f[i] for i in ids]
    g = estimate(b, ids, [r-past for r in batch])
    return g, past+rate*(fmean(batch)-past)


if __name__ == "__main__":
    task = game()
    b, f = task.q, shaped(task, task.q)
    print("anchor     value    trace at G=8")
    for name, c in anchors(b, f).items():
        print(f"{name:8} {c:8.5f} {trace(b, f, c, 8):12.7f}")
    g, new = moving(b, first(task), f, 1., .25)
    print(f"past=1.000000  next={new:.6f}  g_H={g[0]:+.6f}")
    p = (.26, .42, .08, .24)
    print("greedy, mode", greedy(p), p.index(max(p)))
