"""Spend 512 fresh draws per online policy. Replay both earlier controls."""
import argparse
import csv
import json
from math import isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev
import sys
from step_01_sequences import (Config, LABELS, REFS, chapter, dot, draw,
                               game, leaves, logits, stream)
from step_03_rloo import rloo
from step_04_grpo import group, grpo
from step_01_roles import agrees, menu
from step_05_train import start, train_round
from step_06_pipeline import evaluate, FIELDS
from step_05_gibbs import kl

sys.path.insert(0, chapter(6))
from step_04_cache import caches, edges, fit, snapshot
from step_05_audit import audit_rows

ARMS = ("PPO", "RLOO", "fresh", "GRPO", "six", "sum")
N = 16
COLUMNS = ("arm", "seed", "round", "draws", "tokens", "steps",
           "caps", "flat", "peak", "M", "O", "I", "D", "clean",
           "reward", "kl", "gap")


def direct(task):
    saved, rows = caches(), edges()
    delta, _ = fit(saved, rows)
    old = json.loads((REFS / "ch06/dpo.json").read_text())
    if not agrees(old["reference"][task.tag], task.q):
        raise ValueError("different SFT policy")
    if not agrees(old, snapshot(saved, rows, delta)):
        raise ValueError("incompatible DPO checkpoint")
    audit = audit_rows("echo")[0]
    if (audit.tag, audit.prompt, audit.wins, audit.losses) != (
            task.tag, "again", 0, 4):
        raise ValueError("wrong repeat audit")
    m, _, _, d = menu(task.tag)
    if (audit.left, audit.right) != (d, m):
        raise ValueError("reversed audit")
    return tuple(old["policy"][task.tag])


def previous():
    result = {}
    with (REFS / "ch05/study.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] != "four":
                continue
            key = int(row["seed"]), int(row["round"])
            if key in result:
                raise ValueError("duplicate PPO row")
            result[key] = tuple(float(row[k]) for k in FIELDS)
    if set(result) != {(i,k) for i in range(N) for k in range(17)}:
        raise ValueError("incomplete PPO study")
    return result


def ascent(z, g, cfg):
    norm = sqrt(dot(g,g))
    if not isfinite(norm):
        raise ArithmeticError("nonfinite gradient")
    rate = cfg.rate*cfg.cap/max(norm,cfg.cap)
    return tuple(x+rate*u for x,u in zip(z,g)), int(norm > cfg.cap)


def online(task, z, cfg, k, arm):
    rng = Random(stream(cfg, k, "draw"))
    ids, caps, flat = [], 0, 0
    if arm in ("RLOO", "fresh"):
        for _ in range(4):
            b = leaves(z)
            js = draw(b, rng, 8)
            ids.extend(js)
            if arm == "RLOO":
                g = rloo(task, b, js)
            else:
                _, g, _ = grpo(task, b, b, group(task, js))
            z, cap = ascent(z, g, cfg)
            caps += cap
        return z, ids, 4, caps, flat

    if arm not in ("GRPO", "six", "sum"):
        raise ValueError("unknown group method")
    b = leaves(z)
    ids = draw(b, rng, 32)
    batch = [item for i in range(0,32,8)
             for item in group(task, ids[i:i+8])]
    order = list(range(32))
    shuffle = Random(stream(cfg, k, "order"))
    for _ in range(4):
        shuffle.shuffle(order)
        for i in range(0,32,8):
            mini = [batch[j] for j in order[i:i+8]]
            _, g, clipped = grpo(task, b, leaves(z), mini,
                                 divide=(arm == "GRPO"))
            if arm == "six":
                g = tuple(v/6 for v in g)
            z, cap = ascent(z, g, cfg)
            caps += cap
            flat += clipped
    return z, ids, 16, caps, flat


def measure(task, p):
    m, o, i, d = p
    return dict(M=m, O=o, I=i, D=d, clean=m/(m+d),
                reward=dot(p,task.r), kl=kl(p,task.q), gap=kl(p,task.star))


def run(task, arm, seed, old):
    cfg = Config(seed=seed)
    z = logits(task.q)
    if arm == "PPO":
        state = start(task)
    rows = []
    for k in range(16):
        b = leaves(z)
        if arm == "PPO":
            if not agrees(old[seed,k], evaluate(task, task, state)):
                raise ValueError("PPO starting point disagrees")
            ids = draw(b, Random(stream(cfg,k,"draw")), 32)
            state, history = train_round(task, state, cfg)
            if not agrees(old[seed,k+1], evaluate(task, task, state)):
                raise ValueError("PPO result disagrees")
            z, steps = state.z, 16
            caps = sum(h[3] for h in history)
            flat = ""  # Chapter 5 logs post-pass rates, a different count.
        else:
            z, ids, steps, caps, flat = online(task,z,cfg,k,arm)
        p = leaves(z)
        rows.append(dict(arm=arm, seed=seed, round=k+1,
                         draws="".join(LABELS[i] for i in ids),
                         tokens=sum(len(task.tokens[i]) for i in ids),
                         steps=steps, caps=caps, flat=flat, peak=kl(b,p),
                         **measure(task,p)))
    return rows


def study(task):
    old = previous()
    return {arm: [run(task,arm,seed,old) for seed in range(N)]
            for arm in ARMS}


def report(task, trials, dpo):
    keys = ("M", "D", "clean", "I", "reward", "kl", "gap")
    def show(name, data):
        print(f"{name:6}", *(f"{fmean(r[k] for r in data):8.5f}" for k in keys))
    print("policy", *(f"{k:>8}" for k in keys))
    show("SFT", [measure(task,task.q)])
    for arm,runs in trials.items():
        show(arm, [run[-1] for run in runs])
    show("DPO", [measure(task,dpo)])
    print("arm      tokens    caps   max KL    min hit  max hit")
    for arm,runs in trials.items():
        hits = [run[-1]["M"] for run in runs]
        totals = [fmean(sum(x[k] for x in run) for run in runs)
                  for k in ("tokens", "caps")]
        peak = max(x["peak"] for run in runs for x in run)
        print(f"{arm:6} {totals[0]:8.2f} {totals[1]:7.2f} {peak:8.5f}",
              f"{min(hits):9.5f} {max(hits):8.5f}")
    for a,b in [("RLOO","PPO"), ("GRPO","PPO"), ("GRPO","RLOO"),
                ("fresh","RLOO"), ("six","GRPO"), ("sum","six"), ("GRPO","DPO"),
                ("RLOO","DPO")]:
        right = ([dpo[0]]*N if b == "DPO" else
                 [run[-1]["M"] for run in trials[b]])
        diff = [x[-1]["M"]-y for x,y in zip(trials[a],right,strict=True)]
        print(f"{a:5} - {b:5}  hit={fmean(diff):+.6f}",
              f"SE={stdev(diff)/sqrt(N):.6f}")


def write(path, trials):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        for runs in trials.values():
            for run in runs:
                for row in run:
                    writer.writerow({k: f"{x:.12f}" if isinstance(x,float)
                                     else x for k,x in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    task = game()
    dpo = direct(task)
    trials = study(task)
    report(task, trials, dpo)
    if args.csv:
        write(args.csv, trials)
