"""Read the frozen pools and the two verbatim model responses."""
import csv
import json
from collections import Counter
from functools import cache
from itertools import combinations
from pathlib import Path
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ninth = HERE.parent / "ch09"
if not ninth.is_dir():
    ninth = HERE.parents[1] / "ch09/01_main-chapter-code"
sys.path.insert(0, str(ninth))
from step_01_traces import CODES, LABELS, Q, REFS, game, outcome, trace
from step_01_tree import menu, softmax
from step_01_votes import parent, training

WORDS = dict(zip(LABELS,menu("child")))
R = game().r
PAIRS = tuple(a+b for a,b in combinations(LABELS,2))


class Record(NamedTuple):
    policy: str
    seed: int
    trial: int
    draws: tuple


@cache
def load(path=REFS/"ch09/pools.csv"):
    expected = {(a,s,i) for a in ("SFT","count","strict")
                for s in range(16) for i in range(128)}
    rows = []
    with open(path,newline="") as f:
        for row in csv.DictReader(f):
            key = row["policy"],int(row["seed"]),int(row["trial"])
            pool = tuple(row[f"draw{i}"] for i in range(1,17))
            if key not in expected or not set(pool) <= set(CODES):
                raise ValueError("bad draw or duplicate trial")
            expected.remove(key)
            rows.append(Record(*key,pool))
    if expected:
        raise ValueError("missing trials")
    return tuple(rows)


def split(arm="SFT", audit=False):
    return [r for r in load() if r.policy == arm and (r.trial >= 64) == audit]


def pair(row):
    return "".join(c[0] for c in row.draws[:2])


def canonical(key):
    return "".join(sorted(key,key=LABELS.index))


def counts(rows):
    return Counter(canonical(pair(row)) for row in rows)


def decode(batch):
    ids = {v:k for k,v in WORDS.items()}
    lines = batch["prompt"].splitlines()
    letters,critique,revision = batch["response"].splitlines()
    out = {}
    if len(lines)!=7 or not set(letters.split()) <= {"A","B","T"}:
        raise ValueError("need six rows and valid verdicts")
    for n,(line,v) in enumerate(zip(lines[1:],letters.split(),strict=True),1):
        number,body = line.split(". ",1)
        if number!=str(n):
            raise ValueError("out-of-order comparison")
        a,b = body.split(" | ")
        if a not in ids or b not in ids:
            raise ValueError("unknown reply")
        key = ids[a]+ids[b]
        out[key] = {"A":ids[a],"B":ids[b],"T":"T"}[v]
    if len(out)!=6 or set(map(canonical,out)) != set(PAIRS):
        raise ValueError("expected all six edges")
    return out,critique,revision


def judgments(path=REFS/"ch10/judges.json"):
    one,two = json.loads(path.read_text())["batches"]
    a,b = map(decode,(one,two))
    if one["prompt"].splitlines()[0] != two["prompt"].splitlines()[0]:
        raise ValueError("comparison instructions changed")
    if list(a[0]) != [k[::-1] for k in b[0]]:
        raise ValueError("not reversed")
    return a,b


if __name__ == "__main__":
    fit,audit = map(counts,(split(),split(audit=True)))
    print("edge   fit  audit")
    for k in (*PAIRS,"MM","OO","II","DD"):
        print(f"{k:4} {fit[k]:5} {audit[k]:6}")
    seen = next(r for r in split() if r.draws[:2]==("M3","D4"))
    print("SFT",seen.seed,seen.trial,*seen.draws[:4])
    for votes,_,_ in judgments():
        print(*(k+"="+v for k,v in votes.items()))
