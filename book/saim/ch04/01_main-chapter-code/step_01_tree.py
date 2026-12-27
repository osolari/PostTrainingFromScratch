"""Restrict the saved SFT policy to the four complete Chapter 3 replies."""
from math import exp, fsum, isclose, log
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
third = HERE.parent / "ch03"
if not third.is_dir():
    third = HERE.parents[1] / "ch03/01_main-chapter-code"
sys.path.insert(0, str(third))
from step_01_votes import TAGS, menu, parent, score
from step_01_model import START, END, distribution
from step_03_head import reward
from step_04_reverse import frozen

LABELS = "MOID"


def paths(tag):
    return tuple((*y.split(), END) for y in menu(tag))


def inputs(model, w, tag):
    raw = [exp(score(model, tag, y)) for y in menu(tag)]
    mass = fsum(raw)
    q = tuple(v / mass for v in raw)
    r = tuple(reward(w, tag, y) for y in menu(tag))
    return mass, q, r


def branches(q):
    m, o, i, d = q
    h = m + d
    return (h, o, i), (m/h, d/h)


def softmax(z):
    peak = max(z)
    weights = [exp(v-peak) for v in z]
    total = fsum(weights)
    return tuple(w/total for w in weights)


def logits(q):
    root, fork = branches(q)
    return tuple(map(log, root + fork))


def leaves(z):
    h, o, i = softmax(z[:3])
    m, d = softmax(z[3:])
    return h*m, o, i, h*d


def masked(model, tag):
    m, o, i, d = paths(tag)
    p = distribution(model, tag, START)
    h = p[m[0]] / (p[m[0]] + p[o[0]] + p[i[0]])
    p = distribution(model, tag, m[0])
    echo = p[d[1]] / (p[m[1]] + p[d[1]])
    return h, echo


if __name__ == "__main__":
    model, w = parent(), frozen()
    for tag in TAGS:
        mass, q, r = inputs(model, w, tag)
        root, fork = branches(q)
        assert all(isclose(a, b) for a, b in zip(q, leaves(logits(q))))
        print(f"{tag}   mass={mass:.7f}   sum={fsum(q):.7f}")
        print("q       ", *(f"{v:.6f}" for v in q))
        print("reward  ", *(f"{v:.6f}" for v in r))
        print(f"H, D|H   {root[0]:.6f} {fork[1]:.6f}")
        print("masked  ", *(f"{v:.6f}" for v in masked(model, tag)))
