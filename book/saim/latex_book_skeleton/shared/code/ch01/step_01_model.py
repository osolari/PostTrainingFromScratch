"""Fit a conditional word bigram model to three unlabelled lines."""
from math import exp, log

PLAIN = "Air spreads blue light around"
TECH = "Rayleigh scattering favors shorter wavelengths"
ICE = "Ice melts in warm water"
CORPUS = (PLAIN, TECH, ICE)
START, END = "<start>", "<end>"
WORDS = tuple(dict.fromkeys(" ".join(CORPUS).split()))
VOCAB = WORDS + (END,)
ROWS = (START,) + WORDS + ("child", "student")


def transitions(text):
    words = text.split()
    return zip([START] + words, words + [END])


def pretrain():
    counts = {r: dict.fromkeys(VOCAB, 0) for r in ROWS}
    for text in CORPUS:
        for prev, word in transitions(text):
            counts[prev][word] += 1
    # log(1 + V*n) differs from log(n + 1/V) by a row constant.
    return {r: {w: log(1 + len(VOCAB) * n) for w, n in row.items()}
            for r, row in counts.items()}


def distribution(model, audience, prev):
    z = {w: model[prev][w] + model[audience][w] for w in VOCAB}
    peak = max(z.values())
    weights = {w: exp(v - peak) for w, v in z.items()}
    total = sum(weights.values())
    return {w: v / total for w, v in weights.items()}


def greedy(model, audience, limit=12):
    words = []
    prev = START
    for _ in range(limit):
        p = distribution(model, audience, prev)
        prev = max(p, key=p.get)
        if prev == END:
            return " ".join(words)
        words.append(prev)
    return " ".join(words + ["..."])


if __name__ == "__main__":
    base = pretrain()
    print(len(ROWS), "rows x", len(VOCAB), "tokens")
    for a in ("child", "student"):
        p = distribution(base, a, START)
        print(f"{a:7}  P(Air)={p['Air']:.6f}  {greedy(base, a)}")
