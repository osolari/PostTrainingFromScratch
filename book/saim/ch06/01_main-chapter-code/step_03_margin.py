"""Differentiate the ordered pair and its count-weighted version."""
from math import log
from step_02_edges import cross_entropy, edges, sigmoid


def pair(left, right, ref_left, ref_right, beta):
    m = (left - ref_left) - (right - ref_right)
    u = beta*m
    return m, u, cross_entropy(u, 1, 0), -beta*sigmoid(-u)


def terms(m, beta, w, l):
    u = beta*m
    a, b = sigmoid(u), sigmoid(-u)
    loss = cross_entropy(u, w, l)
    slope = beta*(l*a - w*b)
    curvature = beta**2*(w+l)*a*b
    return loss, slope, curvature


if __name__ == "__main__":
    print("margin    logit     loss      slope")
    for left, right in [(-45.3, -52.1), (-42.7, -56.3)]:
        result = pair(left, right, -45.3, -52.1, .1)
        print(*(f"{v:9.6f}" for v in result))
    print("M over O     m       loss     slope curvature")
    e = edges()[0]
    for m in (0., log(3.), 2.):
        values = terms(m, 1., e.w, e.l)
        print("       ", f"{m:8.5f}", *(f"{x/4:9.6f}" for x in values))
