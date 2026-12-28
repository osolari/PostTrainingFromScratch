"""Recover reward differences from a normalized policy on four replies."""
from math import exp, fsum, isfinite, log
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
def chapter(n):
    folder = f"ch{n:02}"
    if (HERE.parent / folder).is_dir():
        return str(HERE.parent / folder)
    return str(HERE.parents[1] / folder / "01_main-chapter-code")


sys.path.insert(0, chapter(4))
from step_01_tree import LABELS, TAGS, menu, parent, score, softmax
from step_01_votes import REFS, TRAIN
from step_05_gibbs import check, gibbs, kl


def reference(tag):
    model = parent()
    return softmax([score(model, tag, y) for y in menu(tag)])


def implicit(p, q, beta=1.):
    check(p)
    check(q)
    if not isfinite(beta) or beta <= 0 or min(*p, *q) <= 0:
        raise ValueError("use positive probabilities and price")
    return tuple(beta*(log(a)-log(b))
                 for a, b in zip(p, q, strict=True))


if __name__ == "__main__":
    import json
    saved = json.loads((REFS / "ch04/control.json").read_text())
    beta = saved["beta"]
    for tag in TAGS:
        q = reference(tag)
        p = saved["tags"][tag]["optimum"]
        u = implicit(p, q, beta)
        print(tag, "implicit", *(f"{x:+.6f}" for x in u))
        print("relative to I ", *(f"{x-u[2]:.6f}" for x in u))
        print("normalizer", f"{fsum(b*exp(a/beta) for a,b in zip(u,q)):.6f}")
        assert max(abs(a-b) for a,b in zip(gibbs(q, u, beta), p)) < 1e-12
