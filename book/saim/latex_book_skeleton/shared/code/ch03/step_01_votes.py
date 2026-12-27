"""Load the Chapter 2 policy and keep all three judgment outcomes."""
from math import exp
from pathlib import Path
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
if (HERE.parent / "ch02").is_dir():  # Also run in shared/code.
    SFT = HERE.parent / "ch02"
    REFS = HERE.parent
else:
    SFT = HERE.parents[1] / "ch02/01_main-chapter-code"
    REFS = HERE.parents[1] / "reference"
sys.path.insert(0, str(SFT))
from step_04_train import load
from step_01_model import PLAIN, TECH, ICE
from step_02_score import score

TAGS = ("child", "student")


def parent():
    model, step = load(REFS / "ch02/sft_parent.json")
    if step != 4:
        raise ValueError("expected the four-step SFT policy")
    return model


def menu(tag):
    matched, other = {"child": (PLAIN, TECH),
                      "student": (TECH, PLAIN)}[tag]
    echo = matched.split()[0] + " " + matched
    return matched, other, ICE, echo


class Pair(NamedTuple):
    prompt: str
    tag: str
    left: str
    right: str
    wins: int
    losses: int
    ties: int


def training(tag):
    m, o, i, _ = menu(tag)
    return (Pair("ask", tag, m, o, 3, 1, 1),
            Pair("ask", tag, m, i, 6, 1, 0),
            Pair("ask", tag, o, i, 2, 1, 0))


TRAIN = tuple(row for tag in TAGS for row in training(tag))


if __name__ == "__main__":
    model = parent()
    print("tag        M         O         I         D")
    for tag in TAGS:
        probs = [exp(score(model, tag, y)) for y in menu(tag)]
        print(f"{tag:7}", *(f"{p:.7f}" for p in probs))
    print("constructed wins losses ties",
          sum(r.wins for r in TRAIN), sum(r.losses for r in TRAIN),
          sum(r.ties for r in TRAIN))
