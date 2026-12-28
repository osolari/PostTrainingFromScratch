"""The KL-regularized solution, including zero reference mass."""
from math import exp, fsum, inf, isclose, isfinite, log
from sys import float_info
from step_01_tree import TAGS, frozen, inputs, parent, softmax
from step_02_scores import dot


def check(p):
    if (not p or not all(isfinite(v) and v >= 0 for v in p)
            or not isclose(fsum(p), 1., rel_tol=1e-12)):
        raise ValueError("expected a probability vector")


def kl(p, q):
    check(p)
    check(q)
    if len(p) != len(q):
        raise ValueError("different domains")
    if any(a and not b for a, b in zip(p, q)):
        return inf
    return fsum(a*(log(a)-log(b)) for a, b in zip(p, q) if a)


def validate(q, r, beta):
    check(q)
    if len(q) != len(r) or not all(map(isfinite, r)):
        raise ValueError("one finite reward per reply")
    if not isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")


def log_weight(a, v, peak, beta):
    if not a:
        return -inf
    gap = v-peak
    # Opposite finite rewards can overflow when subtracted before scaling.
    tilt = gap/beta if isfinite(gap) else v/beta - peak/beta
    return log(a) + tilt


def gibbs(q, r, beta):
    validate(q, r, beta)
    peak = max(v for a, v in zip(q, r) if a)
    w = [a*exp((v-peak)/beta) if a else 0.
         for a, v in zip(q, r)]
    if any(a and u < float_info.min for a, u in zip(q, w)):
        return softmax([log_weight(a, v, peak, beta) for a, v in zip(q, r)])
    z = fsum(w)
    return tuple(v/z for v in w)


def objective(p, q, r, beta):
    validate(q, r, beta)
    return dot(p, r) - beta*kl(p, q)


if __name__ == "__main__":
    _, q, r = inputs(parent(), frozen(), TAGS[0])
    print("beta      p(M)      p(D)     mean       KL       J")
    for beta in (8., 2., 1., .75, .5, .25):
        p = gibbs(q, r, beta)
        optimum = objective(p, q, r, beta)
        assert abs(optimum-dot(q, r)-beta*kl(q, p)) < 1e-12
        print(f"{beta:4.2f}", *(f"{a:9.5f}" for a in
              (p[0], p[3], dot(p, r), kl(p, q), optimum)))
    print(f"crossing beta={(r[3]-r[0])/log(q[0]/q[3]):.6f}")
