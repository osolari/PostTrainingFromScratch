"""Replay the entire learned arm and compare on one common test."""
import argparse
import csv
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev
from step_01_contract import CARD, LABELS, REFS, check, game, menu
from step_01_model import ICE
from step_05_protocol import MAIN, PLANS, train

SEEDS = range(16)


def previous(path):
    saved = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] != "GRPO":
                continue
            key = int(row["seed"]), int(row["round"])
            if key in saved:
                raise ValueError("duplicate training block")
            saved[key] = row
    if set(saved) != {(i,k) for i in SEEDS for k in range(1,17)}:
        raise ValueError("incomplete GRPO replay")
    return saved


def verify(row, old):
    if row["draws"] != old["draws"]:
        raise ValueError("sampling stream changed")
    for field in ("tokens","steps","caps","flat","peak",
                  "M","O","I","D","kl","count"):
        x = float(old["reward" if field == "count" else field])
        if not (isfinite(x) and isfinite(row[field])) or abs(x-row[field]) > 1e-11:
            raise ValueError(f"replay failed at {field}")


def study():
    base = game()
    old = previous(REFS / "ch07/groups.csv")
    results = {}
    for name in PLANS:
        runs = {}
        for seed in SEEDS:
            rows = list(train(base,name,seed))
            if name == "count":
                for row in rows:
                    verify(row,old[seed,row["block"]])
            runs[seed] = rows
        results[name] = runs
    return results


def paired(left, right, key="M"):
    if set(left) != set(right) or len(left)<2:
        raise ValueError("need matched seeds")
    for runs in (left, right):
        for i, rows in runs.items():
            ids = [(r["seed"], r["block"]) for r in rows]
            if ids != [(i,k) for k in range(1,17)]:
                raise ValueError("need all 16 blocks in order")
    diff = [left[i][-1][key]-right[i][-1][key] for i in left]
    return fmean(diff), stdev(diff)/sqrt(len(diff))


def transfer(base, runs):
    # Both instructions reach the model as the same child tag.
    def hit(row, card):
        return sum(row[k]*check(y,card=card).strict
                   for k,y in zip(LABELS,menu(base.tag)))
    return tuple(fmean(hit(run[-1],card) for run in runs.values())
                 for card in (CARD, tuple(ICE.split())))


def report(results):
    def show(name, rows):
        def metrics(r):
            m, d = r["M"], r["D"]
            return m, d, m+d, 1-d, r["count"], r["kl"]
        columns = zip(*(metrics(r) for r in rows))
        print(f"{name:7}", *(f"{fmean(col):8.5f}" for col in columns))
    print("arm            M        D    loose   length    count       KL")
    base = game()
    show("SFT",[dict(M=base.q[0],D=base.q[3],count=base.initial[0],kl=0.)])
    for name in MAIN:
        show(name,[run[-1] for run in results[name].values()])
    for a,b in [("strict","count"),("strict","loose"),
                ("bonus","loose"),("strict","bonus")]:
        for k in ("M","D"):
            mean,se = paired(results[a],results[b],k)
            print(f"{a:6} - {b:6} {k}  delta={mean:+.6f} SE={se:.6f}")
    print("arm       M@256   M@512   ties%  tokens   cuts   drop  steps")
    for name,runs in results.items():
        def stats(run):
            def total(k):
                return sum(r[k] for r in run)
            return (run[7]["M"],run[-1]["M"],100*total("ties")/total("groups"),
                    total("tokens"),total("cuts"),total("dropped"),total("steps"))
        c = [fmean(col) for col in zip(*(stats(run) for run in runs.values()))]
        print(f"{name:7} {c[0]:7.5f} {c[1]:7.5f} {c[2]:7.2f} {c[3]:7.2f}",
              f"{c[4]:6.2f} {c[5]:6.2f} {c[6]:6.2f}")
    for a,b in [("small","strict"),("large","strict"),("warm","strict"),
                ("cut","strict"),("skip","cut"),("mixed","strict"),
                ("stages","strict")]:
        mean,se = paired(results[a],results[b])
        print(f"{a:6} - {b:6} M  delta={mean:+.6f} SE={se:.6f}")

    print("arm      sky card  ice card")
    for name in ("count","strict","loose"):
        sky, ice = transfer(base,results[name])
        print(f"{name:7} {sky:9.5f} {ice:9.5f}")


def write(path, results):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f, list(results["count"][0][0]), lineterminator="\n")
        writer.writeheader()
        for runs in results.values():
            for run in runs.values():
                for row in run:
                    writer.writerow({k: f"{x:.12f}" if isinstance(x,float)
                                     else x for k,x in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",type=Path)
    args = parser.parse_args()
    data = study()
    report(data)
    if args.csv:
        write(args.csv,data)
