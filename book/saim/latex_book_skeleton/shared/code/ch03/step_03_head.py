"""Fit a two-coordinate terminal reward head on decisive votes."""
import argparse
import json
from math import sqrt
from pathlib import Path

from step_01_votes import TRAIN, menu
from step_02_choices import softplus, sigmoid


def features(tag, text):
    m, o, _, _ = menu(tag)
    words = text.split()
    return words.count(m.split()[0]), words.count(o.split()[0])


def dot(w, x):
    return w[0]*x[0] + w[1]*x[1]


def reward(w, tag, text):
    return dot(w, features(tag, text))


def objective(w, rows):
    loss = total = 0
    g = [0., 0.]
    h = [[0., 0.], [0., 0.]]
    for row in rows:
        left = features(row.tag, row.left)
        right = features(row.tag, row.right)
        x = (left[0]-right[0], left[1]-right[1])
        d = dot(w, x)
        n = decisive(row)
        total += n
        loss += row.wins*softplus(-d) + row.losses*softplus(d)
        p = sigmoid(d)
        err = n*p - row.wins if row.losses else -n*sigmoid(-d)
        for i in range(2):
            g[i] += err*x[i]
            for j in range(2):
                h[i][j] += n*p*sigmoid(-d)*x[i]*x[j]
    if not total:
        raise ValueError("no decisive votes")
    return (loss/total, tuple(v/total for v in g),
            tuple(tuple(v/total for v in r) for r in h))


def newton(w, rows):
    _, (u, v), ((a, b), (_, c)) = objective(w, rows)
    det = a*c - b*b
    if det <= 0:
        raise ValueError("singular comparison design")
    return w[0] - (c*u-b*v)/det, w[1] - (a*v-b*u)/det


def fit(rows=TRAIN, steps=6):
    rows = tuple(rows)
    w = (0., 0.)
    for _ in range(steps):
        w = newton(w, rows)
    return w


def decisive(row):
    counts = row.wins, row.losses, row.ties
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("expected nonnegative integer counts")
    return row.wins + row.losses


def snapshot(w):
    return {"version": 1, "features": ["matched_count", "other_count"],
            "weights": list(w), "prompt_keys": ["ask"],
            "rows": [r._asdict() for r in TRAIN],
            "ties": "exclude", "steps": 6, "start": [0., 0.]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    print("step   matched     other      loss      |g|")
    for k in range(7):
        w = fit(steps=k)
        loss, g, _ = objective(w, TRAIN)
        print(f"{k:4} {w[0]:10.6f} {w[1]:9.6f} {loss:9.6f}"
              f" {sqrt(dot(g, g)):9.7f}")
    if args.save:
        args.save.write_text(json.dumps(snapshot(w), indent=2) + "\n")
