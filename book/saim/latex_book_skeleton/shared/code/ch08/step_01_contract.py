"""A checkable contract on the original sky replies."""
from collections import Counter
from itertools import permutations
from math import exp, fsum
from pathlib import Path
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
seventh = HERE.parent / "ch07"
if not seventh.is_dir():
    seventh = HERE.parents[1] / "ch07/01_main-chapter-code"
sys.path.insert(0, str(seventh))
from step_01_sequences import LABELS, REFS, first, game, leaves, logits
from step_01_model import END, PLAIN
from step_01_tree import frozen, menu, parent, score
from step_03_head import reward

CARD = tuple(PLAIN.split())


class Verdict(NamedTuple):
    strict: int
    loose: int
    form: int
    ordered: int


def check(text, stopped=True, card=CARD):
    if stopped is not True or not isinstance(text, str):
        return Verdict(0, 0, 0, 0)
    words = tuple(text.split())
    return Verdict(int(Counter(words) == Counter(card)),
                   int(set(words) == set(card)),
                   int(len(words) == len(card)),
                   int(words == tuple(card)))


def labels(task):
    if task.tag != "child":
        raise ValueError("the card is for the child")
    result = []
    for row in task.tokens:
        if not row or row[-1] != END or END in row[:-1]:
            raise ValueError("expected a complete reply")
        result.append(check(" ".join(row[:-1])))
    return result


def full_model(model):
    # Five distinct words, all permutations, including the stop.
    orders = list(permutations(CARD))
    values = [exp(score(model, "child", " ".join(words))) for words in orders]
    return len(orders), fsum(values), values[0]


if __name__ == "__main__":
    task, w = game(), frozen()
    print("id      count  V L F hit")
    for j, (text, label) in enumerate(zip(menu("child"), labels(task))):
        assert abs(reward(w,"child",text)-task.r[j]) < 1e-12
        print(LABELS[j], f"{task.r[j]:11.6f}", *label)
    for name, text, stop in [("reverse", " ".join(CARD[::-1]), True),
                             ("missing stop", PLAIN, False)]:
        print(f"{name:13}", *check(text, stop))
    n, mass, hit = full_model(parent())
    print(f"orders={n}  P(V)={mass:.8f}  P(hit)={hit:.8f}")
    print(f"P(hit | V)={hit/mass:.6f}  menu={task.q[0]:.6f}")
