"""Differentiate both the free tree and the conditioned bigram table."""
from math import fsum
from step_01_tree import (TAGS, branches, frozen, inputs, leaves,
                          logits, menu, parent)
from step_01_model import ROWS, VOCAB, START
from step_04_gradient import gradient


def dot(a, b):
    return fsum(u*v for u, v in zip(a, b, strict=True))


def average(p, vectors):
    return tuple(dot(p, column) for column in zip(*vectors, strict=True))


def scores(p):
    root, fork = branches(p)
    result = []
    for a, b in [(0, 0), (1, None), (2, None), (0, 1)]:
        first = tuple((j == a) - v for j, v in enumerate(root))
        second = ((0., 0.) if b is None else
                  tuple((j == b) - v for j, v in enumerate(fork)))
        result.append(first + second)
    return result


def reinforce(p, r):
    return average(p, [[v*s for s in row]
                       for v, row in zip(r, scores(p), strict=True)])


def table_gradient(model, tag, p, r):
    loss_grads = [gradient(model, tag, y) for y in menu(tag)]
    mean = dot(p, r)
    return {row: {a: fsum(v*(mean-u)*g[row][a]
                           for v, u, g in zip(p, r, loss_grads))
                  for a in VOCAB} for row in ROWS}


def difference(f, x, j, h=1e-5):
    left, right = list(x), list(x)
    left[j] -= h
    right[j] += h
    return (f(right) - f(left)) / (2*h)


if __name__ == "__main__":
    model, w = parent(), frozen()
    for tag in TAGS:
        _, p, r = inputs(model, w, tag)
        z = logits(p)
        g = reinforce(p, r)
        print(f"{tag}    mean={dot(p, r):.6f}")
        print("gradient", *(f"{v:+.6f}" for v in g))
        fd = [difference(lambda t: dot(leaves(t), r), z, j)
              for j in range(5)]
        assert max(abs(a-b) for a, b in zip(fd, g)) < 1e-9
        table = table_gradient(model, tag, p, r)
        cue = menu(tag)[0].split()[0]
        print(f"table    start={table[START][cue]:+.6f}"
              f"  tag={table[tag][cue]:+.6f}")
