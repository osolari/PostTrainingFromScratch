"""The supplied survey numbers and a frozen fitted model."""
import json
from math import isclose
from step_01_votes import REFS, menu
from step_02_choices import sigmoid, softplus
from step_03_head import fit, reward, snapshot


def frozen():
    saved = json.loads((REFS / "ch03/reward.json").read_text())
    w = tuple(saved["weights"])
    if (len(w) != 2 or saved != snapshot(w) or
            not all(isclose(a, b, rel_tol=1e-12)
                    for a, b in zip(w, fit()))):
        raise ValueError("incompatible reward head")
    return w


def check(left, right, wins, h=1e-5):
    sign = 1 if wins else -1
    d = left - right
    def loss(z):
        return softplus(-sign*z)
    slope = -sign * sigmoid(-sign*d)
    numeric = (loss(d+h) - loss(d-h)) / (2*h)
    assert abs(slope - numeric) < 1e-9
    return sigmoid(d), loss(d), slope, numeric


if __name__ == "__main__":
    w = frozen()
    m, o, _, _ = menu("child")
    a, b = (reward(w, "child", y) for y in (m, o))
    print("left/right   p(left)   loss    d-left   numeric")
    for name, args in [("survey M/O", (1.2, -.4, True)),
                       ("swap O/M", (-.4, 1.2, False)),
                       ("flip M/O", (1.2, -.4, False)),
                       ("fit M/O", (a, b, True))]:
        print(f"{name:11}", *(f"{v:8.5f}" for v in check(*args)))
