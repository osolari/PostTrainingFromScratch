"""A four-way softmax over whole replies for one prompt."""
from math import exp, fsum, log

from step_01_replies import REPLIES
from step_04_feedback import feedback


def policy(logits):
    peak = max(logits.values())
    weights = {k: exp(z - peak) for k, z in logits.items()}
    total = fsum(weights.values())
    return {k: w / total for k, w in weights.items()}


def gradient(logits, target):
    probs = policy(logits)
    if target not in probs:
        raise KeyError(target)
    return {k: p - int(k == target) for k, p in probs.items()}


if __name__ == "__main__":
    (target,), _, _ = feedback(REPLIES)
    start = dict.fromkeys(REPLIES, 0.0)
    print(f"Loss {-log(policy(start)[target]):.6f}")
    for k, g in gradient(start, target).items():
        print(f"dL/dz_{k} = {g:+.2f}")
