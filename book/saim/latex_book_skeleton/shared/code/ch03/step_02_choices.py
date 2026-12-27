"""Stable log probabilities of a pair and a complete strict ranking."""
from itertools import permutations
from math import exp, fsum, log, log1p


def softplus(z):
    return max(z, 0) + log1p(exp(-abs(z)))


def sigmoid(d):
    return exp(-softplus(-d))


def pl_logprob(scores):
    if not scores:
        raise ValueError("empty ranking")
    total = 0.0
    for k, chosen in enumerate(scores[:-1]):
        rest = scores[k:]
        peak = max(rest)
        mass = fsum(exp(s - peak) for s in rest)
        total += (chosen - peak) - log(mass)
    return total


if __name__ == "__main__":
    scores = (log(6), log(2), 0.)
    ranks = list(permutations(scores))
    mass = fsum(exp(pl_logprob(s)) for s in ranks)
    shift = tuple(s + 12 for s in scores)
    print(f"P(M > O)        {sigmoid(scores[0]-scores[1]):.6f}")
    print(f"P(M > O > I)    {exp(pl_logprob(scores)):.6f}")
    print(f"sum of six      {mass:.6f}")
    print(f"after shift     {exp(pl_logprob(shift)):.6f}")
    print(f"after doubling  {exp(pl_logprob(tuple(2*s for s in scores))):.6f}")
    assert abs(mass - 1) < 1e-12
