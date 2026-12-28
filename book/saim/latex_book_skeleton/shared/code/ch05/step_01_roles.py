"""Load both models and verify every Chapter 4 path before training."""
import json
from math import isclose
from pathlib import Path
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
fourth = HERE.parent / "ch04"
if not fourth.is_dir():
    fourth = HERE.parents[1] / "ch04/01_main-chapter-code"
sys.path.insert(0, str(fourth))

from step_01_tree import (LABELS, TAGS, branches, frozen, leaves,
                          logits, menu, parent, paths)
from step_01_votes import REFS
from step_05_audit import guarded
from step_03_values import values
from step_05_gibbs import gibbs
from step_06_control import snapshot


class Game(NamedTuple):
    tag: str
    rule: str
    q: tuple
    r: tuple
    star: tuple
    tokens: tuple
    initial: tuple


def agrees(a, b):
    if isinstance(b, dict):
        return (isinstance(a, dict) and a.keys() == b.keys()
                and all(agrees(a[k], b[k]) for k in b))
    if isinstance(b, (tuple, list)):
        return (isinstance(a, (tuple, list)) and len(a) == len(b)
                and all(map(agrees, a, b)))
    if isinstance(b, float):
        return type(a) in (int, float) and isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def control():
    model, w = parent(), frozen()
    data = json.loads((REFS / "ch04/control.json").read_text())
    if not agrees(data, snapshot(model, w, 1.)):
        raise ValueError("Chapter 4 paths disagree with the saved models")
    return data


def game(tag="child", rule="count"):
    record = control()["tags"][tag]
    q = tuple(record["reference"])
    rows = record["paths"]
    r = tuple(row["rewards"][-1] for row in rows)
    v = tuple(rows[0]["values"][:2])
    star = tuple(record["optimum"])
    if rule == "guard":
        w = frozen()
        r = tuple(guarded(w, tag, y) for y in menu(tag))
        v, star = values(q, r)[:2], gibbs(q, r, 1.)
    elif rule != "count":
        raise ValueError("unknown reward rule")
    return Game(tag, rule, q, r, star, paths(tag), v)


if __name__ == "__main__":
    for tag in TAGS:
        task = game(tag)
        print(tag, "V(root), V(H)", *(f"{x:.6f}" for x in task.initial))
        for y, row in zip(LABELS, control()["tags"][tag]["paths"]):
            a = row["advantages"]
            print(f"{y}  {a[0]:+.6f}  {a[1]:+.6f}")
