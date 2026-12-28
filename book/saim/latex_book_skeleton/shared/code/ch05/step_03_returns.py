"""Freeze shaped payments and GAE at the collection policy."""
from math import fsum
from typing import NamedTuple
from step_01_roles import LABELS, agrees, branches, control, game
from step_02_rollouts import WIDTH, Rollout, record
from step_02_scores import dot
from step_04_gae import gae
from step_05_gibbs import kl


class Example(NamedTuple):
    row: Rollout
    pay: tuple
    adv: tuple
    targets: tuple


def checked_length(task, row):
    n = sum(row.mask)
    path = task.tokens[row.leaf]
    done = n == len(path)
    if (not 1 <= n <= len(path) or row.tokens[:n] != path[:n]
            or row.mask != (1,)*n + (0,)*(WIDTH-n)
            or row.terminal != done or row.truncated == done
            or len(row.values) != n+1 or (done and row.values[n] != 0)):
        raise ValueError("inconsistent stop, mask or bootstrap")
    return n


def prepare(task, row, lam, beta=1.):
    n = checked_length(task, row)
    pay = [-beta*(row.old[t]-row.ref[t]) for t in range(n)]
    if row.terminal:
        pay[-1] += task.r[row.leaf]
    # At a cut, fold the continuation into the last TD target.
    boot = pay.copy()
    boot[-1] += row.values[n]
    a = gae(boot, row.values[:n] + (0.,), lam)
    targets = tuple(v+u for v, u in zip(row.values[:n], a))
    return Example(row, tuple(pay), a, targets)


def oracle(task, b, beta=1.):
    fork = branches(b)[1]
    tail = (task.r[0], task.r[3])
    return (dot(b, task.r) - beta*kl(b, task.q),
            dot(fork, tail) - beta*kl(fork, branches(task.q)[1]))


if __name__ == "__main__":
    task = game()
    saved = control()["tags"][task.tag]["paths"]
    for j in range(4):
        row = record(task, task.q, task.initial, j)
        assert agrees(prepare(task, row, 0.).adv, saved[j]["advantages"])
    print("lambda   root on M   root on D    repeat on D")
    for lam in (0., .95, 1.):
        m, d = [prepare(task, record(task, task.q, task.initial, j), lam)
                for j in (0, 3)]
        print(f"{lam:5.2f} {m.adv[0]:11.6f} {d.adv[0]:11.6f} {d.adv[1]:13.6f}")
    print("at optimum   first    second    terminal     total")
    for j in range(4):
        row = record(task, task.star, oracle(task, task.star), j)
        ex = prepare(task, row, 1.)
        print(f"{LABELS[j]:8}", *(f"{v+0.:+10.6f}" for v in
                               (*ex.pay[:2], ex.pay[-1], fsum(ex.pay))))
    cut = record(task, task.q, task.initial, 3, 1)
    ex = prepare(task, cut, 1.)
    print(f"cut after H  paid={abs(ex.pay[0]):.1f}  target={ex.targets[0]:.6f}")
