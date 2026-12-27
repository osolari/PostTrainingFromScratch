"""Fit a two-cell Bernoulli model at each of three checkpoints."""
from fractions import Fraction
from math import prod
from step_01_traces import CODES, Trace, outcome, steps, trace

# Authored calibration plays. Read the integer after placing word one.
PLAYS = (
    (4, "blue light Air spreads around"),
    (4, "spreads Air light blue around"),
    (3, "light blue spreads Air around"),
    (4, "blue blue Air spreads light around"),
    (4, "light light blue Air spreads around"),
    (3, "Air Air blue"),
    (4, "light Ice blue"),
    (4, "blue Ice Air"),
)


def cues(t):
    a,b = t.words[:2]
    return (t.left == 4, a != b, t.words[-1] == "around")


def fit(plays=PLAYS):
    cells = [[[1,2] for _ in range(2)] for _ in range(4)]
    for left,text in plays:
        t = Trace(tuple(text.split()),left)
        x = cues(t)
        for table,key,y in zip(cells, (*x,x[-1]), (*steps(t),outcome(t))):
            table[key][0] += y
            table[key][1] += 1
    return tuple(tuple(Fraction(a,b) for a,b in row) for row in cells)


HEAD = fit()


def marks(t):
    return tuple(HEAD[j][v] for j,v in enumerate(cues(t)))


def orm(t):
    return HEAD[3][cues(t)[-1]]


def reduce_scores(values):
    return values[-1], min(values), prod(values)


if __name__ == "__main__":
    print("head       false   true")
    for name,(no,yes) in zip(("note","move","tail","outcome"),HEAD):
        print(f"{name:10} {str(no):6} {yes}")
    print("id    first  second    tail   least product     ORM")
    for code in CODES:
        t = trace(code)
        p = marks(t)
        row = (*p,min(p),prod(p),orm(t))
        print(code,*(f"{float(s):7.4f}" for s in row))
