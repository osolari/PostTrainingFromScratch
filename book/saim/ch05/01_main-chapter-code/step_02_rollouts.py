"""One immutable record per draw, padded to seven predictions."""
from math import exp, log
from random import Random
from typing import NamedTuple
from step_01_roles import LABELS, branches, game

WIDTH = 7
ROUTES = ((0, 0), (1, None), (2, None), (0, 1))


class Rollout(NamedTuple):
    leaf: int
    tokens: tuple
    mask: tuple
    old: tuple
    ref: tuple
    values: tuple
    terminal: bool
    truncated: bool


def log_probs(p, j):
    first, second = branches(p)
    i, k = ROUTES[j]
    fork = 0. if k is None else log(second[k])
    return (log(first[i]), fork) + (0.,)*(WIDTH-2)


def record(task, b, critic, j, limit=WIDTH):
    if not 1 <= limit <= WIDTH:
        raise ValueError("invalid length limit")
    path = task.tokens[j]
    n = min(limit, len(path))
    done = n == len(path)
    mask = (1,)*n + (0,)*(WIDTH-n)
    v = [critic[0]] + [task.r[j]]*(len(path)-1) + [0.]
    if ROUTES[j][1] is not None:
        v[1] = critic[1]
    def logs(p):
        return log_probs(p, j)[:n] + (0.,)*(WIDTH-n)
    tokens = path[:n] + ("<pad>",)*(WIDTH-n)
    return Rollout(j, tokens, mask, logs(b), logs(task.q),
                   tuple(v[:n+1]), done, not done)


def collect(task, b, critic, size, seed):
    ids = Random(seed).choices(range(4), weights=b, k=size)
    return tuple(record(task, b, critic, j) for j in ids)


def ratios(p, row):
    n = sum(row.mask)
    now = log_probs(p, row.leaf)
    return tuple(exp(now[t]-row.old[t]) for t in range(n))


if __name__ == "__main__":
    task = game()
    batch = collect(task, task.q, task.initial, 32, "ppo:0:0:draw")
    assert all(all(x == 1. for x in ratios(task.q, row)) for row in batch)
    print("round one", "".join(LABELS[row.leaf] for row in batch))
    print("path  mask     stop  cut   first two log probabilities")
    for j, limit in [(0, 7), (3, 7), (3, 6)]:
        row = record(task, task.q, task.initial, j, limit)
        print(f"{LABELS[j]:4}  {''.join(map(str, row.mask))}"
              f"    {int(row.terminal)}    {int(row.truncated)}"
              f"    {row.old[0]:+.5f} {row.old[1]:+.5f}")
    print("all initial ratios equal one")
