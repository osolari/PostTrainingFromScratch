"""Two independent reward bits and the effect of standardizing their sum."""
from math import sqrt
from statistics import fmean
from step_01_contract import game, labels
from step_02_extract import grade
from step_04_grpo import standard


def add(c, f, weight):
    return tuple(x+weight*y for x,y in zip(c,f,strict=True))


def walkthrough(extra):
    texts = ["Final = 2"]*11 + ["Final = 3"]*3 + ["3"]*2
    if extra:
        texts.append("2")
    _, c, f = zip(*(grade(t) for t in texts))
    r = add(c, f, .1)
    mean = fmean(r)
    sd = sqrt(fmean((v-mean)**2 for v in r))
    return mean, sd, standard(r)


def payments(task):
    v, l, f, _ = zip(*labels(task))
    return {"count": task.r, "strict": v, "loose": l,
            "length": f, "bonus": add(l,f,.1)}


if __name__ == "__main__":
    for extra in (False, True):
        mean, sd, z = walkthrough(extra)
        print(f"n={len(z)}  mean={mean:.6f}  sd={sd:.6f}")
        print("weights", *(f"{z[i]:+.6f}" for i in range(0,len(z))
                          if i in (0,11,14,16)))
    scores = payments(game())
    print("weight  raw M O I D           Z(M)    Z(D)")
    for w in (0., .0001, .1, 1., 2.):
        r = add(scores["loose"], scores["length"], w)
        z = standard([r[0]]*7+[r[3]])
        print(f"{w:6.4f}", *(f"{v:.4f}" for v in r),
              f"{z[0]:+.5f} {z[-1]:+.5f}")
