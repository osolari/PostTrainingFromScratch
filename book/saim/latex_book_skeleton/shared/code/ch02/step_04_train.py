"""One update per batch, including when its rows are read separately."""
import json
from math import isfinite
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from step_03_loss import count, objective
from step_02_masks import batch
from step_01_dialogues import CHILD, STUDENT, ICE_CHECK
from step_01_model import START, END, ROWS, VOCAB, distribution, pretrain
from step_04_gradient import apply

TRAIN = batch(CHILD, STUDENT)
VALID = batch(*ICE_CHECK)


def accumulated(model, rows):
    rows = tuple(map(tuple, rows))
    total = sum(count(r) for r in rows)
    if not total:
        raise ValueError("no targets")
    g = {r: dict.fromkeys(VOCAB, 0.0) for r in ROWS}
    for row in rows:
        _, local = objective(model, [row])
        weight = count(row) / total
        for r in ROWS:
            for v in VOCAB:
                g[r][v] += weight * local[r][v]
    return g


def train(base, rows, steps=4, rate=1.0):
    rows = tuple(map(tuple, rows))
    model = base
    for _ in range(checked_step(steps)):
        g = accumulated(model, rows)
        model = apply(model, g, rate)
    return model


def sample(model, tag, seed, limit=12):
    rng = Random(seed)
    prev, words = START, []
    for _ in range(limit):
        p = distribution(model, tag, prev)
        word = rng.choices(VOCAB, weights=p.values())[0]
        if word == END:
            return " ".join(words)
        words.append(word)
        prev = word
    return " ".join(words) + " ..."


def checked_step(step):
    if type(step) is not int or step < 0:
        raise ValueError("invalid update count")
    return step


def save(path, model, step):
    state = {"version": 1, "step": checked_step(step),
             "rows": ROWS, "tokens": VOCAB,
             "weights": [[model[r][v] for v in VOCAB] for r in ROWS]}
    Path(path).write_text(json.dumps(state, allow_nan=False) + "\n")


def load(path):
    state = json.loads(Path(path).read_text())
    if (type(state["version"]) is not int or state["version"] != 1
            or tuple(state["rows"]) != ROWS
            or tuple(state["tokens"]) != VOCAB):
        raise ValueError("incompatible model")
    model = {r: dict(zip(VOCAB, row, strict=True))
             for r, row in zip(ROWS, state["weights"], strict=True)}
    if not all(type(x) in (int, float) and isfinite(x)
               for row in model.values() for x in row.values()):
        raise ValueError("expected finite numeric weights")
    return model, checked_step(state["step"])


if __name__ == "__main__":
    model = pretrain()
    print("step   train    ice   (nats/target)")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "midpoint.json"
        for k in range(5):
            if k:
                model = train(model, TRAIN, steps=1)
            if k == 2:
                save(path, model, k)
                middle = model
            print(f"{k:4} {objective(model, TRAIN)[0]:8.5f}"
                  f" {objective(model, VALID)[0]:8.5f}")
        restored, step = load(path)
        replay = train(restored, TRAIN, steps=4-step)
        assert middle == restored and model == replay
        print("reload and resumed weights identical")
        for tag in ("child", "student"):
            first = distribution(replay, tag, START)
            assert first == distribution(model, tag, START)
            print(f"{tag:7} P(Air)={first['Air']:.6f}",
                  "draw:", sample(replay, tag, seed=0))
