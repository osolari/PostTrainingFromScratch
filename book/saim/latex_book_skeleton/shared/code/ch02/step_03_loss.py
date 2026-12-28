"""Compare two means on the very same masked batch."""
from math import log
from step_02_masks import IGNORE, batch
from step_01_dialogues import CHILD, SHORT
from step_01_model import ROWS, VOCAB, distribution, pretrain
from step_02_score import log_target


def count(row):
    return sum(s.label != IGNORE for s in row)


def objective(model, rows, reduction="token"):
    rows = tuple(map(tuple, rows))
    sizes = [count(row) for row in rows]
    if not sizes or min(sizes) == 0:
        raise ValueError("no targets")
    if reduction not in ("token", "record"):
        raise ValueError("unknown reduction")
    g = {r: dict.fromkeys(VOCAB, 0.0) for r in ROWS}
    loss = 0.0
    total = sum(sizes)
    for row, n in zip(rows, sizes):
        denom = total if reduction == "token" else len(rows) * n
        for s in row:
            if s.label == IGNORE:
                continue
            p = distribution(model, s.audience, s.prev)
            y = VOCAB[s.label]
            loss -= log_target(model, s.audience, s.prev, y, p) / denom
            for v in VOCAB:
                error = (p[v] - int(v == y)) / denom
                g[s.prev][v] += error
                g[s.audience][v] += error
    return loss, g


if __name__ == "__main__":
    print(f"Paris (given)  loss={-log(.42):.6f}  dL/dz={.42-1:.2f}")
    base = pretrain()
    rows = batch(CHILD, SHORT)
    for row in rows:
        avg, _ = objective(base, [row])
        print(f"targets={count(row)}  total={avg*count(row):.6f}")
    print("mean       nats      g[light,around]")
    for method in ("token", "record"):
        loss, g = objective(base, rows, method)
        print(f"{method:7} {loss:.6f}  {g['light']['around']:+.8f}")

    # Set the odds of "around" against all 15 rivals to 12:13.
    base["light"]["around"] = log(15 * 12 / 13)
    print("controlled p(around | light) = 0.48")
    for method in ("token", "record"):
        _, g = objective(base, rows, method)
        print(f"{method:7} {g['light']['around']:+.8f}")
