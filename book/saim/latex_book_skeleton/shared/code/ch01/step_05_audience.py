"""Separate a global shift in style from sensitivity to the tag."""
from step_01_model import PLAIN, TECH, START, pretrain
from step_02_score import score


def margins(model):
    return tuple(score(model, a, PLAIN) - score(model, a, TECH)
                 for a in ("child", "student"))


def report(label, model):
    c, s = margins(model)
    print(f"{label:12} {c:8.4f} {s:8.4f} {c - s:8.4f}")


if __name__ == "__main__":
    base = pretrain()
    print("                child  student      gap")
    report("base", base)
    base[START]["Air"] += 1
    report("shared +1", base)
