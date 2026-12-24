"""Change only the training target and compare the resulting policies."""
from math import fsum, log

from step_01_replies import REPLIES
from step_03_success import success
from step_04_feedback import feedback
from step_05_gradient import gradient, policy


def update(start, target, rate):
    grad = gradient(start, target)
    return {k: z - rate * grad[k] for k, z in start.items()}


def pass_rate(probs):
    return fsum(probs[k] for k, text in REPLIES.items() if success(text))


if __name__ == "__main__":
    (accepted,), _, _ = feedback(REPLIES)
    start = dict.fromkeys(REPLIES, 0.0)
    print("target    loss    success")
    for target in (accepted, "D"):
        after = policy(update(start, target, rate=1.0))
        loss = -log(after[target])
        print(f"{target}       {loss:.4f}   {pass_rate(after):.4f}")
