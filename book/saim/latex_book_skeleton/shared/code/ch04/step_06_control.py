"""Reuse draws for paired errors. Separately optimize the exact objective."""
import argparse
import json
from math import log, sqrt
from pathlib import Path
from random import Random
from step_01_tree import TAGS, frozen, inputs, leaves, logits, parent, paths
from step_02_scores import average, dot, reinforce
from step_03_values import error, estimates, exact, optimal, values
from step_04_gae import gae, trajectory
from step_05_gibbs import gibbs, kl, objective, validate


def batches(p, size, repeat, seed):
    rng = Random(seed)
    for _ in range(repeat):
        draws = rng.choices(range(4), p, k=size)
        yield tuple(draws.count(i)/size for i in range(4))


def rmse(p, r, baseline, draws):
    g = exact(p, r)
    rows = estimates(p, r, baseline)
    means = [average(freq, rows) for freq in draws]
    return sqrt(error([1/len(means)]*len(means), means, g))


def ascent(q, r, beta, steps, rate):
    validate(q, r, beta)
    z = logits(q)
    for _ in range(steps):
        p = leaves(z)
        adjusted = [v - beta*log(a/b)
                    for v, a, b in zip(r, p, q)]
        g = reinforce(p, adjusted)
        z = tuple(a + rate*b for a, b in zip(z, g))
    return leaves(z)


def snapshot(model, w, beta):
    out = {}
    for tag in TAGS:
        mass, q, r = inputs(model, w, tag)
        samples = []
        for j, tokens in enumerate(paths(tag)):
            pay, critic = trajectory(q, r, tag, j)
            samples.append(dict(tokens=tokens, rewards=pay, values=critic,
                                advantages=gae(pay, critic, 0.)))
        out[tag] = dict(mass=mass, reference=q, optimum=gibbs(q, r, beta),
                        paths=samples)
    return dict(version=1, policy="ch02/sft_parent.json",
                scorer="ch03/reward.json", order="MOID", gamma=1.,
                beta=beta, tags=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    model, w = parent(), frozen()
    _, q, r = inputs(model, w, TAGS[0])
    print("batch   baseline    theory    observed")
    for size in (1, 32):
        draws = list(batches(q, size, 4096, seed=42))
        for name, b in [("zero", (0., 0.)), ("value", values(q, r)[:2]),
                        ("optimal", optimal(q, r))]:
            mse = error(q, estimates(q, r, b), exact(q, r))/size
            print(f"{size:5}   {name:7}   {sqrt(mse):.6f}"
                  f"   {rmse(q, r, b, draws):.6f}")
    beta = 1.
    star = gibbs(q, r, beta)
    best = objective(star, q, r, beta)
    print("step      p(M)      p(D)      mean       KL         gap")
    for k in (0, 1, 10, 50, 200):
        p = ascent(q, r, beta, k, 1.)
        gap = best - objective(p, q, r, beta)
        assert abs(gap - beta*kl(p, star)) < 1e-12
        assert gap >= -1e-12
        div = kl(p, q) if k else 0.
        print(f"{k:4}", *(f"{v:9.6f}" for v in
              (p[0], p[3], dot(p, r), div)), f"{gap:11.3e}")
    if args.save:
        args.save.write_text(json.dumps(snapshot(model, w, beta), indent=2)
                             + "\n")
