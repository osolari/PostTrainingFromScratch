"""Reproduce Chapter 12's split examples and paired first-draw bootstrap."""
import argparse
import csv
from itertools import product
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev

REFERENCE = Path(__file__).resolve().parents[1] / "reference/ch12"


def split_overlaps(train, test):
    """Compare two ID-to-case maps at three units, with the topic bit off."""
    def keys(rows):
        content = {(row["tag"], " ".join(row["question"].casefold().split()))
                   for row in rows.values()}
        # At the first word the previous token is fixed for every request.
        return {"id": set(rows), "content": content,
                "visible": {row["tag"] for row in rows.values()}}

    left, right = keys(train), keys(test)
    return {unit: bool(left[unit] & right[unit]) for unit in left}


def paired_differences(path, suite):
    """Validate the full key grid, then return filter minus RL in seed order."""
    seeds = list(map(str, suite["seeds"]))
    trials = list(map(str, range(suite["trials"])))
    expected = set(product(seeds, trials, suite["arms"]))
    first = {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        fields = rows.fieldnames or []
        required = {"seed", "trial", "arm", "draws", "first"}
        if len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError("missing or duplicate outcome columns")
        for row in rows:
            key = row["seed"], row["trial"], row["arm"]
            if key not in expected:
                raise ValueError(f"unexpected outcome key {key}")
            if key in first:
                raise ValueError(f"duplicate outcome key {key}")
            draws = row["draws"]
            if (None in row or None in row.values() or len(draws) != suite["width"]
                    or set(draws).difference(suite["menu"])
                    or row["first"] != str(int(draws[0] == "M"))):
                raise ValueError(f"invalid first-draw record at {key}")
            first[key] = int(row["first"])
    missing = expected.difference(first)
    if missing:
        raise ValueError(f"missing outcome key {min(missing)}")

    def rate(seed, arm):
        return fmean(first[seed, t, arm] for t in trials)

    return [rate(i, "filter") - rate(i, "rl") for i in seeds]


def bootstrap(differences):
    """Trim 50 means at each end, retaining one-based ranks 51 through 1950."""
    rng = Random(1729)
    n = len(differences)
    means = sorted(fmean(rng.choice(differences) for _ in range(n))
                   for _ in range(2000))
    return means[50], means[-51]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcomes", type=Path, default=REFERENCE / "outcomes.csv",
                        help="alternate copy of the Chapter 12 outcome grid")
    args = parser.parse_args()
    suite = json.loads((REFERENCE / "suite.json").read_text(encoding="utf-8"))
    try:
        differences = paired_differences(args.outcomes, suite)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    cases = suite["cases"]
    print("Constructed split checks (True means overlap)")
    print("Copied request:", split_overlaps({"train-0": cases[0]}, {"test-0": cases[0]}))
    print("Sky vs probes:", split_overlaps(dict(enumerate(cases[:2])),
                                           dict(enumerate(cases[4:], start=4))))
    print("Sampled first-draw gain, filtering minus direct RL, child sky question")
    print("Paired differences in seed order:", *differences)
    print("Mean:", fmean(differences))
    print("Paired SE:", stdev(differences) / sqrt(len(differences)))
    print("Bootstrap ranks 51 and 1950 (2000 means, seed 1729):", *bootstrap(differences))
    print("Resampling assumes iid paired runs. The question stays fixed.")


if __name__ == "__main__":
    main()
