"""Differentiate the frozen-batch, outcome-supervised token objective."""
from math import expm1, hypot, log, sqrt
from typing import NamedTuple
from step_01_sequences import (ROUTES, branches, dot, estimate, first,
                               game, leaves, logits, scores)
from step_03_rloo import centered, histograms, moments, rloo
from step_04_clip import loss, term
from step_02_rollouts import record
from step_03_returns import prepare


def standard(values):
    if len(values) < 2:
        raise ValueError("need at least two draws")
    delta = centered(values)
    sd = hypot(*delta)/sqrt(len(delta))
    if sd == 0:
        return (0.,)*len(values)
    return tuple(x/sd for x in delta)


class Item(NamedTuple):
    leaf: int
    advantage: float


def group(task, ids):
    a = standard([task.r[i] for i in ids])
    return tuple(map(Item, ids, a))


def grpo(task, b, p, batch, eps=.2, beta=1., divide=True):
    if not batch:
        raise ValueError("empty minibatch")
    old, now, ref = map(branches, (b, p, task.q))
    value, g, flat = 0., [0.]*5, 0
    for i, a in batch:
        length = len(task.tokens[i])
        weight = 1/(len(batch)*(length if divide else 1))
        # A forced token has ratio one and zero KL and derivative.
        route = ROUTES[i][:length]
        forced = length-sum(k is not None for k in route)
        value += weight*forced*a
        for t, k in enumerate(route):
            if k is None:
                continue
            rho = now[t][k]/old[t][k]
            gain, slope = term(rho, a, eps)
            flat += int(a != 0 and slope == 0)
            u = log(ref[t][k])-log(now[t][k])
            value += weight*(gain-beta*(expm1(u)-u))
            coeff = rho*slope + beta*expm1(u)
            for j, prob in enumerate(now[t]):
                g[3*t+j] += weight*coeff*((k == j)-prob)
    return value, tuple(g), flat


def compare(task, b, n):
    pairs = {k: [] for k in ("PPO", "RLOO", "std", "GRPO")}
    ppo = [prepare(task, record(task, b, task.initial, i), .95)
           for i in range(4)]
    for w, ids in histograms(b, n):
        batch = group(task, ids)
        actor = loss(logits(b), task.initial, [ppo[i] for i in ids]).actor
        pairs["PPO"].append((w, actor))
        pairs["RLOO"].append((w, rloo(task, b, ids)))
        pairs["std"].append((w, estimate(b, ids, [a for _,a in batch])))
        pairs["GRPO"].append((w, grpo(task, b, b, batch)[1]))
    return {key: moments(v) for key,v in pairs.items()}


if __name__ == "__main__":
    task = game()
    b = task.q
    ids = first(task)
    for last in ((2,2), (2,3), (3,3)):
        batch = group(task, (0,)*6+last)
        print(last, "M, 7, 8", *(f"{batch[j].advantage:+.5f}"
                                 for j in (0, 6, 7)))
    print("method      E g_H       E g_D      trace")
    for name, (mu,tr) in compare(task,b,8).items():
        print(f"{name:6} {mu[0]:+11.7f} {mu[4]:+11.7f} {tr:10.7f}")
    p = task.star
    batch = group(task, ids)
    for now in (b, p):
        v, g, flat = grpo(task, b, now, batch)
        v = v if abs(v)>1e-14 else 0.
        print(f"gain={v:+.6f} g_H={g[0]:+.6f} flat={flat}")
    for rule in ("RLOO", "GRPO"):
        def update(js):
            return (rloo(task, p, js) if rule == "RLOO" else
                    grpo(task, p, p, group(task, js))[1])
        mu, tr = moments((w, update(js)) for w,js in histograms(p,8))
        print(f"at optimum {rule}  norm={sqrt(dot(mu,mu)):.7f}")
