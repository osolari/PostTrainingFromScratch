"""Enumerate the first group, then vary binary difficulty."""
from math import fsum
from random import Random
from step_01_contract import first, game
from step_03_bonus import payments
from step_03_rloo import histograms, moments
from step_04_grpo import group, grpo, standard


def silent(b, r, n):
    return fsum(fsum(x for x,y in zip(b,r,strict=True) if y == v)**n
                for v in set(r))


def initial(task, r, n=8):
    b = task.q
    t = task._replace(r=r)
    def actor(ids):
        return grpo(t, b, b, group(t,ids))[1]
    mu, _ = moments((w, actor(ids)) for w,ids in histograms(b,n))
    return silent(b,r,n), mu


def difficulty(p, n=8, groups=4096):
    if n < 2 or groups <= 0 or not 0 <= p <= 1:
        raise ValueError("check group size, budget and probability")
    rng = Random(8)
    ties = 0
    for _ in range(groups):
        count = sum(rng.random() < p for _ in range(n))
        ties += count in (0,n)
    return p**n+(1-p)**n, ties/groups


def binary_mean(b, paths, values, n=8):
    from step_05_radii import slope
    from step_02_scores import scores
    if n < 2 or any(v not in (0,1) for v in values):
        raise ValueError("need a group and binary verdicts")
    mass = fsum(p*v for p,v in zip(b,values,strict=True))
    if mass in (0.,1.):
        return (0.,)*5
    c = slope(mass,n)
    return tuple(c*fsum(prob*x*(v-mass)/len(y)
                        for prob,x,v,y in zip(b,col,values,paths,strict=True))
                 /(mass*(1-mass)) for col in zip(*scores(b)))


if __name__ == "__main__":
    task = game()
    ids = first(task)
    probe = ids[:-1]+(3,)
    print("source   first M    probe M   probe D")
    for name,r in payments(task).items():
        a = standard([r[i] for i in ids])
        z = standard([r[i] for i in probe])
        print(f"{name:8} {a[0]:+.6f}  {z[0]:+.6f} {z[-1]:+.6f}")
    print("source     P(tie)        g_H        g_D")
    for name,r in payments(task).items():
        tie, g = initial(task, r)
        if name in ("strict","loose","length"):
            expected = binary_mean(task.q, task.tokens, r)
            assert max(abs(x-y) for x,y in zip(expected,g)) < 1e-12
        print(f"{name:8} {tie:9.6f} {g[0]:+10.7f} {g[4]:+10.7f}")
    print("p    exact tie  sampled tie")
    for p in (.01,.1,.5,.9,.99):
        print(f"{p:.2f}", *(f"{x:10.6f}" for x in difficulty(p)))
