"""Use the same stopped paths and random streams as the PPO study."""
from math import fsum, log
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
def chapter(n):
    folder = f"ch{n:02}"
    if (HERE.parent / folder).is_dir():
        return str(HERE.parent / folder)
    return str(HERE.parents[1] / folder / "01_main-chapter-code")


sys.path.insert(0, chapter(5))
from step_01_roles import LABELS, REFS, branches, game, leaves, logits
from step_02_rollouts import ROUTES, collect, log_probs
from step_02_scores import average, dot, reinforce, scores
from step_05_train import Config, stream


def draw(b, rng, n):
    return tuple(rng.choices(range(4), weights=b, k=n))


def first(task):
    key = stream(Config(), 0, "draw")
    b = leaves(logits(task.q))
    ids = draw(b, Random(key), 32)
    old = collect(task, b, task.initial, 32, key)
    assert ids == tuple(row.leaf for row in old)
    return ids[:8]


def shaped(task, b, beta=1.):
    return tuple(r-beta*(log(x)-log(y))
                 for r, x, y in zip(task.r, b, task.q, strict=True))


def estimate(b, ids, weights):
    if not ids or len(ids) != len(weights):
        raise ValueError("need one weight per reply")
    rows = scores(b)
    return average([w/len(ids) for w in weights], [rows[i] for i in ids])


if __name__ == "__main__":
    task = game()
    ids = first(task)
    print("first group", "".join(LABELS[j] for j in ids))
    print("  T     log q    reward    s_H     s_D")
    for j, s in enumerate(scores(task.q)):
        n = len(task.tokens[j])
        lp = fsum(log_probs(task.q, j)[:n])
        assert abs(lp-log(task.q[j])) < 1e-14
        print(LABELS[j], n, f"{lp:9.5f} {task.r[j]:8.5f}",
              f"{s[0]:7.4f} {s[4]:7.4f}")
    for name, b in [("SFT", task.q), ("optimum", task.star)]:
        g = reinforce(b, shaped(task, b))
        print(name, *(f"{v if abs(v)>1e-14 else 0.:+.6f}" for v in g))
