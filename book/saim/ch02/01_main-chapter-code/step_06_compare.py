"""Four fixed steps on two replies per step. Save the full SFT parent."""
import argparse
from pathlib import Path
from step_05_lora import adapt, merge
from step_04_train import TRAIN, VALID, load, save, train
from step_03_loss import count, objective
from step_02_masks import batch
from step_01_dialogues import CHILD, STUDENT, partition
from step_01_model import PLAIN, TECH, pretrain
from step_05_audience import margins


def schedule(mode):
    for k in range(4):
        child, student = CHILD[0], STUDENT[0]
        if mode == "repeat":
            student = child
        elif mode == "swap":
            child = child._replace(answer=TECH)
            student = student._replace(answer=PLAIN)
        elif mode == "reword" and k % 2:
            child = child._replace(prompt="again")
            student = student._replace(prompt="again")
        elif mode not in ("balanced", "reword"):
            raise ValueError("unknown mixture")
        records = ((child,), (student,))
        assert all(partition(d) == "train" for d in records)
        rows = batch(*records)
        assert sum(map(count, rows)) == 12
        yield rows


def fit(base, mode):
    model = base
    for rows in schedule(mode):
        model = train(model, rows, steps=1)
    return model


def report(name, model):
    c, s = margins(model)
    sky = objective(model, TRAIN)[0]
    ice = objective(model, VALID)[0]
    print(f"{name:9} {c:8.4f} {s:8.4f} {sky:8.5f} {ice:8.5f}"
          .replace("-0.0000", " 0.0000"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    base = pretrain()
    parent = fit(base, "balanced")
    assert parent == train(base, TRAIN)
    print("model        child  student    sky      ice")
    report("base", base)
    report("full", parent)
    for name, sign, scale in (("contrast", -1, 2), ("common", 1, 2),
                              ("scale=1", -1, 1)):
        state = adapt(base, TRAIN, sign=sign, scale=scale)
        report(name, merge(base, state, scale))
    for mode in ("repeat", "swap", "reword"):
        report(mode, fit(base, mode))
    assert parent == fit(base, "reword")
    if args.save:
        save(args.save, parent, 4)
        assert load(args.save) == (parent, 4)
