"""Keep the survey's binary arithmetic separate from sky training."""
from math import comb, fsum, sqrt
from statistics import fmean
from step_01_sequences import game
from step_03_rloo import loo
from step_04_grpo import group, grpo, standard


def binary(n, k):
    if n < 2 or not 0 <= k <= n:
        raise ValueError("invalid count")
    r = [1.]*k+[0.]*(n-k)
    return loo(r), standard(r)


def slope(p, n):
    # The binary policy uses the log odds of success as its logit.
    return fsum(comb(n,k)*p**k*(1-p)**(n-k)*sqrt(k*(n-k))/n
                for k in range(1,n))


if __name__ == "__main__":
    radii = [6, 6, 6, 6, 6, 6, 5, -6]
    r = [int(x == 6) for x in radii]
    sd = sqrt(fmean((x-fmean(r))**2 for x in r))
    print(f"mean={fmean(r):.6f} sd={sd:.6f}")
    print("k    LOO first, last   GRPO first, last")
    for k in (0, 1, 4, sum(r), 7, 8):
        a, z = binary(len(r), k)
        print(k, *(f"{x:+9.5f}" for x in (a[0],a[-1],z[0],z[-1])))
    print("  p     P(tie)     E LOO    E standard")
    for p in (.01, .10, .50, .75, .99):
        print(f"{p:.2f} {p**8+(1-p)**8:10.6f} {p*(1-p):9.6f}",
              f"{slope(p,8):11.6f}")
    task = game()
    p = task.star
    batch = group(task, (0,)*8)
    for beta in (0., 1.):
        v, g, _ = grpo(task, p, p, batch, beta=beta)
        print(f"tied M  beta={beta:.0f}  gain={v:+.6f}  g_H={g[0]:+.6f}")
