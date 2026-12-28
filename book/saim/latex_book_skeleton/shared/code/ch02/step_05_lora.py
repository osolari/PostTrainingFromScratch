"""A rank-one branch on the transpose of the 18 by 16 table."""
from math import sqrt
from step_04_train import TRAIN, checked_step
from step_03_loss import objective
from step_01_model import ROWS, VOCAB, pretrain
from step_05_audience import margins


def init(sign=-1):
    a = dict.fromkeys(ROWS, 0.0)
    a["child"], a["student"] = 1/sqrt(2), sign/sqrt(2)
    return a, dict.fromkeys(VOCAB, 0.0)


def merge(base, state, scale=2.0):
    a, b = state
    return {r: {v: base[r][v] + scale * a[r] * b[v]
                for v in VOCAB} for r in ROWS}


def update(state, g, rate, scale=2.0):
    a, b = state
    da = {r: scale * sum(g[r][v] * b[v] for v in VOCAB)
          for r in ROWS}
    db = {v: scale * sum(a[r] * g[r][v] for r in ROWS)
          for v in VOCAB}
    return ({r: a[r] - rate * da[r] for r in ROWS},
            {v: b[v] - rate * db[v] for v in VOCAB})


def adapt(base, rows, steps=4, rate=1.0, sign=-1, scale=2.0):
    rows = tuple(map(tuple, rows))
    state = init(sign)
    for _ in range(checked_step(steps)):
        model = merge(base, state, scale)
        _, g = objective(model, rows)
        state = update(state, g, rate, scale)
    return state


def merge_error(base, state, scale=2.0):
    merged = merge(base, state, scale)
    a, b = state
    return max(abs(merged[u][v] + merged[t][v] -
                   (base[u][v] + base[t][v] + scale * (a[u] + a[t]) * b[v]))
               for u in ROWS[:-2] for t in ROWS[-2:] for v in VOCAB)


if __name__ == "__main__":
    base = pretrain()
    assert merge(base, init()) == base
    print("zero branch identical   trainable 34/288")
    print("sign  step   loss    child   student")
    for sign in (-1, 1):
        for step in (0, 1, 2, 3, 4):
            state = adapt(base, TRAIN, steps=step, sign=sign)
            assert merge_error(base, state) < 1e-12
            model = merge(base, state)
            loss, _ = objective(model, TRAIN)
            c, s = margins(model)
            print(f"{sign:+4} {step:5} {loss:8.5f} {c:8.4f} {s:8.4f}"
                  .replace("-0.0000", " 0.0000"))
    print("all 512 merged logits within 1e-12 at each step")
