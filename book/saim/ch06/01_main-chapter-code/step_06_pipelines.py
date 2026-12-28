"""Evaluate three direct fits and the saved Chapter 5 PPO runs."""
import argparse
import csv
from math import exp, fsum, isclose, log1p, sqrt
from pathlib import Path
from statistics import fmean, stdev
import sys
from step_01_inverse import REFS, chapter, implicit, kl, menu
from step_02_edges import edges, risk, sigmoid, softplus
from step_04_cache import caches, leaves
from step_05_drift import runs

sys.path.insert(0, chapter(5))
from step_05_train import Config, restore


def variants():
    # Survey E.4 and E.5. The zero KTO baseline is illustrative.
    a, b = -42.7/60, -56.3/80
    m = 6.8
    print("DPO loss, slope ", f"{softplus(-.1*m):.6f}",
          f"{-.1*sigmoid(-.1*m):+.6f}")
    print("IPO loss, slope ", f"{(m-5)**2:.6f}", f"{2*(m-5):+.6f}")
    print("KTO values      ", f"{sigmoid(.26):.6f}", f"{sigmoid(.42):.6f}")
    print("SimPO logit,loss", f"{2*(a-b)-.5:+.6f}",
          f"{softplus(.5-2*(a-b)):.6f}")
    odds = a-log1p(-exp(a)) - (b-log1p(-exp(b)))
    print("OR logit, loss  ", f"{odds:+.6f}", f"{softplus(-odds):.6f}")


def measures(p, task, child):
    value = fsum(x*r for x,r in zip(p, task.r))
    return (risk(p, task.q, child), p[0], p[3], p[2],
            kl(p, task.q), value, kl(p, task.star))


def ppo(task, state, child):
    trials = {}
    with (REFS / "ch05/study.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] != "four" or r["round"] != "16":
                continue
            m, i = float(r["hit"]), float(r["ice"])
            d = float(r["length"]) - 6
            p = (m, 1-m-i-d, i, d)
            seed = int(r["seed"])
            if seed in trials:
                raise ValueError("duplicate seed")
            metrics = measures(p, task, child)
            for k, expected in [("kl", metrics[4]), ("count", metrics[5]),
                                ("gap", metrics[6]), ("clean", m/(m+d))]:
                if not isclose(expected, float(r[k]), rel_tol=0., abs_tol=1e-10):
                    raise ValueError("inconsistent PPO measurements")
            if seed == 0 and max(abs(a-b) for a,b in zip(p, leaves(state.z))) >= 1e-10:
                raise ValueError("seed zero disagrees with the saved policy")
            trials[seed] = metrics
    if set(trials) != set(range(16)):
        raise ValueError("incomplete PPO study")
    return [trials[k] for k in range(16)]


def report(results, saved, rows):
    task, state, cfg = restore(REFS / "ch05/ppo.json")
    if (task.tag, task.rule, state.k, cfg) != ("child", "count", 16, Config()):
        raise ValueError("expected the four-pass child PPO checkpoint")
    if max(abs(a-b) for a,b in zip(saved["child"].q, task.q)) >= 1e-12:
        raise ValueError("different reference policies")
    child = [e for e in rows if e.tag == "child"]
    trials = ppo(task, state, child)
    print("policy      loss      hit       D      ice      KL   count     gap")
    def show(name, values):
        print(f"{name:8}", *(f"{x:7.5f}" for x in values))
    show("SFT", measures(task.q, task, child))
    for name, (_, trace) in results.items():
        show(name, measures(trace[-1][2], task, child))
    show("PPO 0", measures(leaves(state.z), task, child))
    show("PPO mean", map(fmean, zip(*trials)))
    show("PPO SE", (stdev(v)/sqrt(len(v)) for v in zip(*trials)))
    show("optimum", measures(task.star, task, child))
    gaps = [r[-1] for r in trials]
    print(f"PPO gap {fmean(gaps):.8f}  SE {stdev(gaps)/4:.8f}")
    from step_05_audit import audit_rows
    echo = audit_rows("echo")[0]
    assert (echo.tag, echo.prompt) == ("child", "again")
    y = menu(echo.tag)
    assert (echo.left, echo.right, echo.wins, echo.losses) == (y[3], y[0], 0, 4)
    print("model    P(M beats D)    P(M given H)    echo NLL")
    for name, (_, trace) in results.items():
        p = trace[-1][2]
        u = implicit(p, task.q)
        print(f"{name:5} {sigmoid(u[0]-u[3]):14.6f}"
              f" {p[0]/(p[0]+p[3]):15.6f} {softplus(u[3]-u[0]):11.6f}")
    gap = task.r[0]-task.r[3]
    print(f"head  {sigmoid(gap):14.6f} {'':15} {softplus(-gap):11.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    saved, rows = caches(), edges()
    results = runs(saved, rows)
    variants()
    report(results, saved, rows)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["model", "step", "loss", "M", "O", "I", "D"])
            for name, (_, trace) in results.items():
                for k, value, p in trace:
                    writer.writerow([name, k, *(f"{v:.12f}" for v in (value, *p))])
