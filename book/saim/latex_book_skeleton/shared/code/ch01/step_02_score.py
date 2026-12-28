"""Score a complete response, including its stop token."""
from math import log
from sys import float_info
from step_01_model import PLAIN, distribution, pretrain, transitions


def trace(model, audience, text):
    for prev, word in transitions(text):
        p = distribution(model, audience, prev)
        lp = log_target(model, audience, prev, word, p)
        yield prev, word, p[word], lp


def score(model, audience, text):
    return sum(lp for _, _, _, lp in trace(model, audience, text))


def log_target(model, tag, prev, word, p):
    if p[word] >= float_info.min:
        return log(p[word])
    # A tiny target may round to zero. Use log odds against the mode.
    mode = max(p, key=p.get)
    gap = sum(model[r][word] - model[r][mode] for r in (prev, tag))
    return log(p[mode]) + gap


if __name__ == "__main__":
    base = pretrain()
    for prev, word, p, lp in trace(base, "child", PLAIN):
        print(f"{prev:8} -> {word:7}  {p:.6f}  {lp: .6f}")
    value = score(base, "child", PLAIN)
    size = len(PLAIN.split()) + 1
    print(f"total={value:.6f}  mean={value / size:.6f}")
