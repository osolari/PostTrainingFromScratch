"""Score a complete response, including its stop token."""
from math import log
from step_01_model import PLAIN, distribution, pretrain, transitions


def trace(model, audience, text):
    for prev, word in transitions(text):
        p = distribution(model, audience, prev)[word]
        yield prev, word, p, log(p)


def score(model, audience, text):
    return sum(lp for _, _, _, lp in trace(model, audience, text))


if __name__ == "__main__":
    base = pretrain()
    for prev, word, p, lp in trace(base, "child", PLAIN):
        print(f"{prev:8} -> {word:7}  {p:.6f}  {lp: .6f}")
    value = score(base, "child", PLAIN)
    size = len(PLAIN.split()) + 1
    print(f"total={value:.6f}  mean={value / size:.6f}")
