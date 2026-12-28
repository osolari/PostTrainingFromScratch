"""Use Chapter 7's online loop directly. Vary one sampling choice."""
from math import fsum
from random import Random
from typing import NamedTuple
from step_01_contract import LABELS, game, leaves, logits
from step_03_bonus import payments
from step_01_sequences import Config, draw, stream
from step_04_grpo import group, grpo
from step_06_groups import ascent, online
from step_05_gibbs import kl


class Task(NamedTuple):
    q: tuple
    r: tuple
    tokens: tuple


class Plan(NamedTuple):
    rule: str = "strict"
    size: int = 8
    temp: float = 1.
    limit: int = 7
    drop: str = "none"


MAIN = ("count", "strict", "loose", "length", "bonus")
PLANS = {name: Plan(name) for name in MAIN}
PLANS.update(small=Plan(size=4), large=Plan(size=16),
             warm=Plan(temp=1.3), cut=Plan(limit=6),
             skip=Plan(limit=6, drop="cut"), mixed=Plan(drop="tie"),
             stages=Plan())


def setup(base, name, k):
    plan = PLANS[name]
    if plan.limit < 1:
        raise ValueError("generate at least one prediction")
    rule = "loose" if name == "stages" and k < 8 else plan.rule
    r = payments(base)[rule]
    cut = tuple(len(y)>plan.limit for y in base.tokens)
    paths = tuple(y[:plan.limit] for y in base.tokens)
    scores = tuple(0 if c else x for x,c in zip(r,cut))
    return Task(base.q,scores,paths), cut, plan, rule


def partitions(task, ids, cut, plan):
    n = plan.size
    if n < 2 or len(ids)%n:
        raise ValueError("need complete groups")
    ties, kept = 0, []
    for i in range(0,len(ids),n):
        js = ids[i:i+n]
        tied = len({task.r[j] for j in js}) == 1
        ties += tied
        if plan.drop == "cut" and any(cut[j] for j in js):
            continue
        if plan.drop == "tie" and tied:
            continue
        kept.extend(group(task,js))
    return ties, kept


def variant(task, z, cfg, k, cut, plan):
    # Only the collection policy is tempered. Keep its probabilities.
    b = leaves(tuple(v/plan.temp for v in z))
    ids = draw(b, Random(stream(cfg,k,"draw")), 32)
    _, batch = partitions(task,ids,cut,plan)
    order = list(range(len(batch)))
    if len(order)%8:
        raise ValueError("need full minibatches")
    rng = Random(stream(cfg,k,"order"))
    caps = flat = 0
    for _ in range(4):
        rng.shuffle(order)
        for i in range(0,len(order),8):
            mini = [batch[j] for j in order[i:i+8]]
            _,g,f = grpo(task,b,leaves(z),mini)
            z,c = ascent(z,g,cfg)
            caps += c
            flat += f
    return z, ids, 4*(len(order)//8), caps, flat


def train(base, name, seed, blocks=16):
    cfg = Config(seed=seed)
    z = logits(base.q)
    for k in range(blocks):
        t, cut, plan, rule = setup(base,name,k)
        before = leaves(z)
        if plan.size == 8 and plan.temp == 1 and plan.drop == "none":
            out = online(t,z,cfg,k,"GRPO")
        else:
            out = variant(t,z,cfg,k,cut,plan)
        z, ids, steps, caps, flat = out
        ties, kept = partitions(t,ids,cut,plan)
        p = leaves(z)
        yield dict(arm=name, seed=seed, block=k+1, rule=rule,
                   draws="".join(LABELS[j] for j in ids),
                   tokens=sum(len(t.tokens[j]) for j in ids),
                   cuts=sum(cut[j] for j in ids), ties=ties,
                   groups=len(ids)//plan.size, dropped=len(ids)-len(kept),
                   steps=steps, caps=caps, flat=flat, peak=kl(before,p),
                   **dict(zip(LABELS,p)), kl=kl(p,base.q),
                   count=fsum(x*y for x,y in zip(p,base.r)))


if __name__ == "__main__":
    base = game()
    print("block  source    draws                              ties    hit")
    for name in ("count","strict"):
        for row in train(base,name,0,2):
            print(f"{row['block']:4}   {name:8}  {row['draws']}",
                  f"  {row['ties']}   {row['M']:.5f}")
    for name in ("cut","skip","mixed"):
        rows = list(train(base,name,0))
        print(f"{name:6}", *(f"{key}={sum(r[key] for r in rows)}"
                              for key in ("cuts","dropped","steps")))
