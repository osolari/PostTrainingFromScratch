"""Collect, freeze, reuse, refresh. Save only between rollout batches."""
import argparse
import json
from math import isfinite, sqrt
from pathlib import Path
from random import Random
from typing import NamedTuple
from step_01_roles import LABELS, branches, game, leaves, logits
from step_02_rollouts import collect, ratios
from step_03_returns import oracle, prepare
from step_04_clip import loss
from step_05_gibbs import kl


class Config(NamedTuple):
    seed: int = 0
    size: int = 32
    mini: int = 8
    epochs: int = 4
    rate: float = .25
    cap: float = .5
    eps: float = .2
    lam: float = .95
    entropy: float = 0.
    replay: float = 0.


class State(NamedTuple):
    k: int
    z: tuple
    v: tuple


def start(task):
    return State(0, logits(task.q), task.initial)


def advance(state, step, cfg):
    g = step.actor + step.critic
    norm = sqrt(sum(x*x for x in g))
    if not isfinite(norm):
        raise ArithmeticError("nonfinite gradient")
    eta = cfg.rate*cfg.cap/norm if norm > cfg.cap else cfg.rate
    u = tuple(x+eta*y for x, y in zip(state.z+state.v, g))
    return State(state.k, u[:5], u[5:]), norm


def stream(cfg, k, channel):
    return f"ppo:{cfg.seed}:{k}:{channel}"


def rollout(task, state, cfg):
    b = leaves(state.z)
    rows = collect(task, b, state.v, cfg.size, stream(cfg, state.k, "draw"))
    if any(x != 1. for row in rows for x in ratios(b, row)):
        raise ValueError("stale behavior log probabilities")
    return tuple(prepare(task, row, cfg.lam) for row in rows)


def train_round(task, state, cfg, trace=False):
    if min(cfg.size, cfg.mini, cfg.epochs) < 1 or cfg.size % cfg.mini:
        raise ValueError("use nonempty equal minibatches")
    b = leaves(state.z)
    batch = rollout(task, state, cfg)
    order = list(range(cfg.size))
    rng = Random(stream(cfg, state.k, "order"))
    history = []
    for epoch in range(cfg.epochs):
        rng.shuffle(order)
        capped = 0
        for i in range(0, cfg.size, cfg.mini):
            mini = [batch[j] for j in order[i:i+cfg.mini]]
            step = loss(state.z, state.v, mini, cfg.eps,
                        cfg.entropy, cfg.replay)
            state, norm = advance(state, step, cfg)
            capped += int(norm > cfg.cap)
            if trace and epoch == 0:
                now, old = branches(leaves(state.z))[0], branches(b)[0]
                ids = "".join(LABELS[x.row.leaf] for x in mini)
                print(ids, f"norm={norm:.5f}  root ratios",
                      *(f"{a/c:.5f}" for a, c in zip(now, old)))
        p = leaves(state.z)
        info = loss(state.z, state.v, batch, cfg.eps)
        history.append((info.outside, info.flat, info.decisions,
                        capped, kl(b, p), kl(p, task.q), info.value_loss))
    return state._replace(k=state.k+1), history


def save(path, task, state, cfg):
    data = dict(version=1, tag=task.tag, rule=task.rule, q=task.q,
                r=task.r, config=cfg._asdict(), state=state._asdict())
    path.write_text(json.dumps(data, indent=2) + "\n")


def restore(path):
    data = json.loads(path.read_text())
    task = game(data["tag"], data["rule"])
    s = data["state"]
    if (data["version"] != 1 or tuple(data["q"]) != task.q
            or tuple(data["r"]) != task.r or type(s["k"]) is not int
            or s["k"] < 0 or len(s["z"]) != 5 or len(s["v"]) != 2
            or not all(map(isfinite, s["z"]+s["v"]))):
        raise ValueError("incompatible checkpoint")
    state = State(s["k"], tuple(s["z"]), tuple(s["v"]))
    return task, state, Config(**data["config"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if args.resume:
        task, state, cfg = restore(args.resume)
    else:
        task, cfg = game(), Config()
        state = start(task)
    for _ in range(args.rounds):
        state, history = train_round(task, state, cfg, state.k == 0)
        print("round epoch out flat live cap    KL(b,p)  KL(p,q)    value loss")
        for e, (out, flat, n, cap, kb, kq, err) in enumerate(history, 1):
            print(f"{state.k:5} {e:4} {out:4} {flat:4} {n:4} {cap:3}"
                  f" {kb:10.6f} {kq:9.6f} {err:12.6f}")
    p = leaves(state.z)
    print("leaves ", *(f"{a:.6f}" for a in p))
    print("critic ", *(f"{a:.6f}" for a in state.v))
    print("exact  ", *(f"{a:.6f}" for a in oracle(task, p)))
    if args.save:
        save(args.save, task, state, cfg)
