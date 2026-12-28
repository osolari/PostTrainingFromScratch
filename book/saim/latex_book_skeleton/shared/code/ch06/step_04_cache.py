"""Mask stopped replies, cache q once and fit shared role logits."""
import argparse
import json
from math import log
from pathlib import Path
from typing import NamedTuple
from step_01_inverse import TAGS, menu, parent, reference, softmax
from step_02_edges import Edge, edges
from step_03_margin import terms
from step_01_dialogues import Turn
from step_02_masks import IGNORE, VOCAB, batch
from step_01_model import distribution
from step_01_tree import leaves, logits
from step_02_scores import scores


class Cache(NamedTuple):
    tag: str
    texts: tuple
    raw: tuple
    q: tuple
    logq: tuple


def cache(model, tag):
    texts = menu(tag)
    rows = batch(*[(Turn(tag, "ask", y),) for y in texts])
    raw = []
    for row in rows:
        total = 0.
        for slot in row:
            if slot.label == IGNORE:
                continue
            law = distribution(model, slot.audience, slot.prev)
            total += log(law[VOCAB[slot.label]])
        raw.append(total)
    q = softmax(raw)
    return Cache(tag, texts, tuple(raw), q, tuple(map(log, q)))


def caches():
    model = parent()
    return {tag: cache(model, tag) for tag in TAGS}


def tree(c, delta):
    z = tuple(a+b for a, b in zip(logits(c.q), delta, strict=True))
    p = leaves(z)
    return p, scores(p)


def objective(delta, saved, rows, beta=1., policy=tree):
    rows = tuple(rows)
    g = [0.]*len(delta)
    total = 0
    loss = 0.
    for tag, c in saved.items():
        p, jac = policy(c, delta)
        lr = [log(x)-v for x, v in zip(p, c.logq)]
        for label, i, j, w, l in rows:
            if label != tag:
                continue
            value, slope, _ = terms(lr[i]-lr[j], beta, w, l)
            total += w+l
            loss += value
            for k in range(len(g)):
                g[k] += slope*(jac[i][k]-jac[j][k])
    if not total or any(e.tag not in saved for e in rows):
        raise ValueError("missing pairs or reference")
    return loss/total, tuple(x/total for x in g)


def fit(saved, rows, steps=256, rate=1., policy=tree, size=5):
    rows = tuple(rows)
    delta = (0.,)*size
    history = []
    for k in range(steps+1):
        loss, g = objective(delta, saved, rows, policy=policy)
        p, _ = policy(saved["child"], delta)
        history.append((k, loss, p))
        if k < steps:
            delta = tuple(a-rate*b for a, b in zip(delta, g))
    return delta, history


def snapshot(saved, rows, delta):
    return dict(version=1, steps=256, rate=1., beta=1., order="MOID",
                rows=[e._asdict() for e in rows], ties="exclude",
                delta=delta, reference={t:c.q for t,c in saved.items()},
                policy={t:tree(c, delta)[0] for t,c in saved.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    saved, rows = caches(), edges()
    c = saved["child"]
    print("raw ", *(f"{x:.6f}" for x in c.raw))
    print("logq", *(f"{x:.6f}" for x in c.logq))
    for tag, data in saved.items():
        assert max(abs(a-b) for a,b in zip(data.q, reference(tag))) < 1e-12
    zero = (0.,)*5
    for e in (Edge("child", 0, 1, 1, 0), Edge("child", 1, 0, 1, 0)):
        loss, g = objective(zero, saved, [e])
        print("vote", e.i, e.j, f"{loss:.6f}", *(f"{v:+.5f}" for v in g))
    loss, g = objective(zero, saved, rows)
    print("all rows ", f"{loss:.6f}", *(f"{v:+.5f}" for v in g))
    delta, history = fit(saved, rows)
    print("step   loss       M        O        I        D")
    for k in (0, 1, 4, 16, 64, 256):
        _, loss, p = history[k]
        print(f"{k:4}", *(f"{v:8.6f}" for v in (loss, *p)))
    if args.save:
        data = snapshot(saved, rows, delta)
        args.save.write_text(json.dumps(data, indent=2)+"\n")
