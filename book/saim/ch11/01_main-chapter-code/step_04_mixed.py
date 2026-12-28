"""The generator supplies examples. An explicitly chosen parent supplies weights."""
from math import isfinite
from step_01_lineage import S, U, V, dot, root, student, tilt, valid
from step_02_filter import cost, draw, frequency, select
from step_03_distill import control

G = tilt(S,V)
MIX = tuple(.5*(u+v) for u,v in zip(U,V))


def retrain(base,kept,strength=4.):
    if not isfinite(strength) or strength<0 or min(valid(base))<=0:
        raise ValueError("invalid parent law or prior weight")
    before = root(base)
    data = root(frequency(kept))
    n = len(kept)
    x = tuple((strength*q+n*y)/(strength+n) for q,y in zip(before,data))
    return student(x,base[3]/before[0])


def mixed(seed):
    # Only the verifier guided G. Use the AI reward for the two-way choice.
    draws = draw(G,32,seed,1,"mixed")
    kept = select(draws,2)
    reset = retrain(S,kept)
    warm = retrain(G,kept)
    stages = {"cold":S, "verified":G, "selected":frequency(kept),
              "reset":reset, "refined":control(reset,MIX),
              "root only":student(root(warm)), "warm":warm,
              "warm mix":control(warm,MIX)}
    return draws,kept,stages


if __name__ == "__main__":
    draws,kept,stages = mixed(0)
    print("draws",draws,"tokens",cost(draws))
    print("kept ",kept,"tokens",cost(kept))
    print("stage         V        echo   D|Air    reward")
    for name,p in stages.items():
        print(f"{name:10} {dot(p,V):.6f} {p[3]:.6f} {p[3]/root(p)[0]:.6f} "
              f"{dot(p,U):.6f}")
