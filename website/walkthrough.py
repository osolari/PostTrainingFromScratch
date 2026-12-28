"""Build the two offline replays from the same reviewed experiment as the book."""
from __future__ import annotations

import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from book.saim.tools.run_record import APPROVED

INPUTS = ("ch02/sft_parent.json", "ch03/reward.json", "ch04/control.json", "ch08/swap.csv",
          "ch09/step_01_traces.txt", "ch09/pools.csv", "ch10/judges.json",
          "ch10/step_04_fit.txt", "ch10/audit.csv")


def _sources(reference):
    # The pools have no prompt or parent column. Pin the entire ordered artifact
    # and its parents, rather than accepting a plausible-looking list of codes.
    with (Path(__file__).resolve().parents[1] / "reports/C022/programs.csv").open() as f:
        reviewed = {r["Transcript under book/saim"]: r["Output SHA-256"] for r in csv.DictReader(f)}
    reviewed.update(APPROVED)
    files = {}
    for name in INPUTS:
        data = (reference / name).read_bytes()
        if sha256(data).hexdigest() != reviewed["reference/" + name]:
            raise ValueError(f"walkthrough input differs from the reviewed experiment: {name}")
        files[name] = data.decode()
    return files


def _audit(rows, held, traces):
    """Check both selectors against the ordered draws before filtering failures."""
    choices = {}
    for row in rows:
        rule = row["rule"]
        if row["arm"] != "SFT" or rule not in ("count", "fit"):
            continue
        key = int(row["seed"]), int(row["trial"])
        draws = held[key]
        i = max(range(4), key=lambda j: traces[draws[j]][rule])
        picked = traces[draws[i]]
        covered = max(traces[c]["V"] for c in draws)
        if ((key, rule) in choices or
                (int(row["draw"]), row["code"], int(row["any"]), int(row["V"]), int(row["all"]))
                != (i + 1, draws[i], covered, picked["V"], picked["all"])):
            raise ValueError(f"inconsistent {rule} verdict at {key}")
        choices[key, rule] = i + 1
    misses = []
    eligible = 0
    for key, draws in sorted(held.items()):
        count, fit = choices[key, "count"], choices[key, "fit"]
        if any(traces[c]["V"] for c in draws):
            eligible += 1
            if not traces[draws[count - 1]]["V"]:
                misses.append(dict(seed=key[0], trial=key[1], draws=draws, count=count, fit=fit))
    return dict(traces=traces, lists=misses, total=len(held), eligible=eligible)


def walkthroughs(reference):
    files = _sources(reference)
    traces = {}
    for line in files["ch09/step_01_traces.txt"].splitlines()[1:9]:
        code, marks, outcome, process, words = line.split(maxsplit=4)
        traces[code] = {"steps": marks, "V": int(outcome), "all": int(process), "words": words}

    training, held = [], {}
    for row in csv.DictReader(StringIO(files["ch09/pools.csv"])):
        if row["policy"] != "SFT":
            continue
        seed, trial = int(row["seed"]), int(row["trial"])
        draws = [row[f"draw{i}"] for i in range(1, 5)]  # fresh is a separate draw
        if trial < 64:
            training.append(dict(seed=seed, trial=trial, draws=draws))
        else:
            held[seed, trial] = draws
    training.sort(key=lambda r: (r["seed"], r["trial"]))

    # Only the held-out view needs the selectors. Score replies in the order
    # used by the Bradley–Terry transcript. Distinct scores survive its rounding.
    weights = json.loads(files["ch03/reward.json"])["weights"]
    fit = next(line.split()[1:] for line in files["ch10/step_04_fit.txt"].splitlines()
               if line.startswith("BT "))
    scores = dict(zip("MOID", map(float, fit), strict=True))
    scored = {}
    for code, trace in traces.items():
        words = trace["words"].split()
        value = weights[0] * words.count("Air") + weights[1] * words.count("Rayleigh")
        scored[code] = dict(trace, count=value, fit=scores[code[0]])
    audit = _audit(csv.DictReader(StringIO(files["ch10/audit.csv"])), held, scored)
    return {"ch09/6": dict(traces=traces, lists=training), "ch10/6": audit}
