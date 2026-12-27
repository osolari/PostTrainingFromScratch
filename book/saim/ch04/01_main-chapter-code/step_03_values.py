"""Exact action values, reach probabilities and baseline choice."""
from math import fsum
from step_01_tree import TAGS, branches, frozen, inputs, parent
from step_02_scores import average, dot, reinforce, scores


def values(p, r):
    root, fork = branches(p)
    m, o, i, d = r
    v_h = dot(fork, (m, d))
    return dot(p, r), v_h, (v_h, o, i), (m, d)


def advantages(p, r):
    v, vh, q0, qh = values(p, r)
    return tuple(a-v for a in q0), tuple(a-vh for a in qh)


def exact(p, r):
    root, fork = branches(p)
    first, second = advantages(p, r)
    reach = root + tuple(root[0]*u for u in fork)
    return tuple(t*a for t, a in zip(reach, first + second))


def optimal(p, r):
    out = []
    for block in (slice(0, 3), slice(3, 5)):
        w = [v*dot(s[block], s[block])
             for v, s in zip(p, scores(p))]
        out.append(dot(w, r)/fsum(w))
    return tuple(out)


def estimates(p, r, baseline):
    b, c = baseline
    return [tuple((v-b)*a for a in s[:3]) +
            tuple((v-c)*a for a in s[3:])
            for v, s in zip(r, scores(p))]


def error(p, rows, target):
    return fsum(prob*fsum((a-b)**2 for a, b in zip(row, target))
                for prob, row in zip(p, rows))


if __name__ == "__main__":
    _, p, r = inputs(parent(), frozen(), TAGS[0])
    g = exact(p, r)
    assert max(abs(a-b) for a, b in zip(g, reinforce(p, r))) < 1e-12
    for name, a in zip(("root", "fork"), advantages(p, r)):
        print(f"A {name}", *(f"{v:+.6f}" for v in a))
    print("baseline     root       fork      trace")
    for name, b in [("zero", (0., 0.)), ("value", values(p, r)[:2]),
                    ("optimal", optimal(p, r)), ("large", (4., 4.))]:
        rows = estimates(p, r, b)
        assert max(abs(a-c) for a, c in zip(average(p, rows), g)) < 1e-12
        print(f"{name:9} {b[0]:9.6f} {b[1]:10.6f} {error(p, rows, g):10.6f}")
