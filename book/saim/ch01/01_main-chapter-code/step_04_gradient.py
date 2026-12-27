"""Differentiate the sum of the token losses on one demonstration."""
from step_01_model import ROWS, VOCAB, START, distribution, pretrain
from step_01_model import transitions
from step_02_score import score
from step_03_records import DEMO


def gradient(model, audience, text):
    g = {r: dict.fromkeys(VOCAB, 0.0) for r in ROWS}
    for prev, target in transitions(text):
        p = distribution(model, audience, prev)
        for w in VOCAB:
            error = p[w] - int(w == target)
            g[prev][w] += error
            g[audience][w] += error
    return g


def apply(model, g, rate):
    return {r: {w: model[r][w] - rate * g[r][w] for w in VOCAB}
            for r in ROWS}


if __name__ == "__main__":
    base = pretrain()
    g = gradient(base, *DEMO)
    for row in (START, "child", "student"):
        print(f"{row:7}  Air {g[row]['Air']: .6f}"
              f"  Rayleigh {g[row]['Rayleigh']: .6f}")
    h = 1e-5
    plus, minus = pretrain(), pretrain()
    plus["child"]["Air"] += h
    minus["child"]["Air"] -= h
    slope = (score(minus, *DEMO) - score(plus, *DEMO)) / (2 * h)
    print(f"numerical derivative  {slope:.6f}")

    # A competing opener can gain logit and lose probability.
    w = "spreads"
    updated = apply(base, g, 1.0)
    change = -g[START][w] - g["child"][w]
    print(f"{w} at start   logit change {change:+.6f}")
    for model in (base, updated):
        print(f"opening probability {distribution(model, 'child', START)[w]:.8f}")
