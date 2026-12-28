"""Compare PPO runs with shared randomness and exact leaf evaluation."""
import argparse
import csv
from math import inf, sqrt
from pathlib import Path
from statistics import fmean, stdev
from step_01_roles import game, leaves, logits
from step_02_rollouts import collect
from step_03_returns import dot, prepare
from step_04_clip import loss
from step_05_train import Config, start, train_round
from step_05_gibbs import kl

ROUNDS, SEEDS = 16, 16
ARMS = {"one": Config(epochs=1), "four": Config(),
        "sixteen": Config(epochs=16), "unclipped": Config(eps=inf),
        "guard": Config(), "mix": Config(replay=.3)}
FIELDS = ("count", "kl", "length", "hit", "clean", "ice", "gap")


def evaluate(task, count, state):
    p = task.q if state.z == logits(task.q) else leaves(state.z)
    m, _, i, d = p
    return (dot(p, count.r), kl(p, task.q), 6+d, m, m/(m+d), i,
            kl(p, task.star))


def series(task, count, cfg):
    state = start(task)
    points = [evaluate(task, count, state)]
    for _ in range(ROUNDS):
        state, _ = train_round(task, state, cfg)
        points.append(evaluate(task, count, state))
    return points


def swap(count, guard):
    # Freeze the same 32 paths and all old values. Change only the payment.
    batch = collect(count, count.q, count.initial, 32, 0)
    for task in (count, guard):
        data = [prepare(task, row, 1.) for row in batch]
        u = loss(start(count).z, count.initial, data)
        mean = fmean(ex.pay[-1] for ex in data)
        print(f"{task.rule:6} mean={mean:.6f}  g_D={u.actor[4]:+.6f}")


def study():
    count, guard = game(), game(rule="guard")
    swap(count, guard)
    results = {}
    for name, cfg in ARMS.items():
        task = guard if name == "guard" else count
        results[name] = [series(task, count, cfg._replace(seed=k))
                         for k in range(SEEDS)]
    return results


def report(results):
    print("arm       " + "".join(f"{k:>9}" for k in FIELDS))
    def means(rows):
        print("".join(f"{fmean(col):9.5f}" for col in zip(*rows)))
    for k in (0, 1, 2, 4, 8, 12):
        print(f"four {k:2}   ", end="")
        means(run[k] for run in results["four"])
    for name, runs in results.items():
        print(f"{name:10}", end="")
        means(run[-1] for run in runs)
    for name, metric in [("one", "gap"), ("sixteen", "gap"),
                         ("unclipped", "gap"), ("guard", "hit"),
                         ("mix", "ice")]:
        j = FIELDS.index(metric)
        diff = [a[-1][j]-b[-1][j] for a, b in
                zip(results[name], results["four"])]
        print(f"{name:10} {metric:4} delta={fmean(diff):+.6f}"
              f"  SE={stdev(diff)/sqrt(len(diff)):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    results = study()
    report(results)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["arm", "seed", "round", *FIELDS])
            for name, runs in results.items():
                for seed, run in enumerate(runs):
                    for k, row in enumerate(run):
                        w.writerow([name, seed, k, *(f"{v:.12f}" for v in row)])
