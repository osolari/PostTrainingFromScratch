"""PPO-Clip in two free softmax rows, with an independent critic."""
from math import fsum, log
from typing import NamedTuple
from step_01_roles import branches, game, leaves, logits
from step_02_rollouts import ROUTES, ratios, record
from step_03_returns import prepare
from step_02_scores import scores
from step_05_gibbs import objective


def term(ratio, adv, eps):
    flat = ((adv > 0 and ratio > 1+eps) or
            (adv < 0 and ratio < 1-eps))
    if flat:
        return (1+eps if adv > 0 else 1-eps)*adv, 0.
    return ratio*adv, adv


class Update(NamedTuple):
    objective: float
    actor: tuple
    critic: tuple
    outside: int
    flat: int
    decisions: int
    value_loss: float
    entropy: float


def loss(z, v, batch, eps=.2, entropy=0., replay=0.):
    p = leaves(z)
    rows = branches(p)
    ent = [-fsum(x*log(x) for x in row) for row in rows]
    g, dv = [0.]*5, [0.]*2
    gain = err = bonus = 0.
    outside = flat = count = 0
    for ex in batch:
        rs = ratios(p, ex.row)
        for t, a in enumerate(ROUTES[ex.row.leaf]):
            if a is None or not ex.row.mask[t]:
                continue
            r, adv = rs[t], ex.adv[t]
            value, slope = term(r, adv, eps)
            gain += value
            count += 1
            outside += int(r < 1-eps or r > 1+eps)
            flat += int(slope == 0 and adv != 0)
            residual = ex.targets[t] - v[t]
            dv[t] += residual
            err += .5*residual**2
            bonus += ent[t]
            offset = 0 if t == 0 else 3
            for j, x in enumerate(rows[t]):
                g[offset+j] += r*slope*((j == a)-x)
                g[offset+j] -= entropy*x*(log(x)+ent[t])
    n = len(batch)
    value = (gain - err + entropy*bonus)/n
    g = [u/n for u in g]
    if replay:
        value += replay*fsum(map(log, p[:3]))/3
        for s in scores(p)[:3]:
            g = [u + replay*a/3 for u, a in zip(g, s)]
    return Update(value, tuple(g), tuple(x/n for x in dv),
                  outside, flat, count, err/n, bonus/n)


def fork_curve(task, d, eps=.2):
    q, r = task.q, task.r
    h = q[0]+q[3]
    p = (h*(1-d), q[1], q[2], h*d)
    gain = slope = 0.
    for j in (0, 3):
        a = r[j] - task.initial[1]
        val, grad = term(p[j]/q[j], a, eps)
        gain += q[j]*val
        slope += h*grad*(1 if j == 3 else -1)
    change = objective(p, q, r, 1.) - objective(q, q, r, 1.)
    if d == branches(q)[1][1]:
        gain = change = 0.
    return gain, slope, change


if __name__ == "__main__":
    task = game()
    d0 = branches(task.q)[1][1]
    print("d         clipped    slope in d    true change")
    for d in (d0, .05, .16, .23, .60):
        gain, slope, change = fork_curve(task, d)
        print(f"{d:.5f} {gain:10.6f}"
              f" {slope:12.6f} {change:+14.6f}")
    g = [0.]*5
    for j, w in enumerate(task.q):
        row = record(task, task.q, task.initial, j)
        ex = prepare(task, row, 0.)
        update = loss(logits(task.q), task.initial, [ex])
        g = [u+w*a for u, a in zip(g, update.actor)]
    print("gradient", *(f"{u:+.6f}" for u in g))
