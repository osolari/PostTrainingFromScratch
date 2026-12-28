"""The observed triangle leaves one component mass free."""
from math import fsum, log
from typing import NamedTuple
from step_01_inverse import LABELS, TAGS, TRAIN, implicit, menu, reference
from step_02_choices import sigmoid, softplus


class Edge(NamedTuple):
    tag: str
    i: int
    j: int
    w: int
    l: int


def edges(rows=TRAIN):
    result = []
    for row in rows:
        if row.prompt != "ask" or row.left == row.right:
            raise ValueError("expected two different sky replies")
        y = menu(row.tag)
        i, j = y.index(row.left), y.index(row.right)
        if any(type(n) is not int or n < 0 for n in (row.wins, row.losses, row.ties)):
            raise ValueError("use nonnegative integer vote counts")
        if row.wins + row.losses:
            result.append(Edge(row.tag, i, j, row.wins, row.losses))
    if not result:
        raise ValueError("no decisive votes")
    return tuple(result)


def cross_entropy(u, w, l):
    return w*softplus(-u) + l*softplus(u)


def risk(p, q, rows, beta=1.):
    rows = tuple(rows)
    n = sum(e.w+e.l for e in rows)
    if not n or len({e.tag for e in rows}) != 1:
        raise ValueError("need decisive votes for one reader")
    u = implicit(p, q, beta)
    loss = fsum(cross_entropy(u[e.i]-u[e.j], e.w, e.l)
                for e in rows)
    return loss / n


def family(q, t):
    if not 0 < t < 1:
        raise ValueError("use an interior echo mass")
    a = (6*q[0], 2*q[1], q[2])
    return tuple((1-t)*x/fsum(a) for x in a) + (t,)


if __name__ == "__main__":
    rows = edges()
    print(len(rows), "rows", sum(e.w+e.l for e in rows), "decisions",
          sum(r.ties for r in TRAIN), "ties excluded")
    for e in rows:
        print(e.tag, LABELS[e.i]+LABELS[e.j], e.w, e.l,
              f"log odds {log(e.w/e.l):.6f}")
    child = [e for e in rows if e.tag == "child"]
    q = reference("child")
    print("M        O        I        D        loss")
    for t in (.02, .60):
        p = family(q, t)
        print(*(f"{v:.6f}" for v in (*p, risk(p, q, child))))
