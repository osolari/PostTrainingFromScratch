"""Keep Chapter 8's verifier blind to the card inventory note."""
from collections import Counter
from functools import cache
from pathlib import Path
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
eighth = HERE.parent / "ch08"
if not eighth.is_dir():
    eighth = HERE.parents[1] / "ch08/01_main-chapter-code"
sys.path.insert(0, str(eighth))
from step_01_contract import CARD, LABELS, REFS, check, game, menu


class Trace(NamedTuple):
    words: tuple
    left: int
    stopped: bool = True


def steps(t):
    if len(t.words) < 2 or t.left not in (3, 4):
        raise ValueError("need two moves and an inventory note")
    a, b, *tail = t.words
    first = a in CARD and t.left == len(CARD)-1
    second = b in CARD and b != a
    remaining = Counter(CARD) - Counter((a,b))
    finish = t.stopped is True and Counter(tail) == remaining
    return tuple(map(int, (first, second, finish)))


def outcome(t):
    return check(" ".join(t.words), t.stopped).strict


@cache
def trace(code):
    if code not in CODES:
        raise ValueError("unknown trace")
    text = menu("child")[LABELS.index(code[0])]
    return Trace(tuple(text.split()), int(code[1]))


CODES = tuple(y+r for y in LABELS for r in "43")
Q = game().q


if __name__ == "__main__":
    print("id   steps   V  all   words")
    for code in CODES:
        t = trace(code)
        marks = steps(t)
        print(code, " ", "".join(map(str,marks)), " ", outcome(t),
              " ", int(all(marks)), " ", " ".join(t.words))
    missing = trace("M4")._replace(stopped=False)
    print("cut", steps(missing), outcome(missing))
    print(f"P(V)={Q[0]:.6f} P(all)={.75*Q[0]:.6f}")
