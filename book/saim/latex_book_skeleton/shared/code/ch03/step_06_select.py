"""Exact best-of-N, fresh draws and one filtered SFT step."""
from math import exp, expm1, fsum, isclose, isfinite, log, log1p
from random import Random
from step_01_votes import TAGS, menu, parent, score
from step_03_head import reward
from step_04_reverse import frozen
from step_05_audit import guarded
from step_01_model import START, END, distribution
from step_01_dialogues import Turn
from step_02_masks import batch
from step_04_train import sample, train


def proposal(model, tag):
    logs = [score(model, tag, y) for y in menu(tag)]
    peak = max(logs)
    mass = [exp(v - peak) for v in logs]
    return tuple(p / fsum(mass) for p in mass)


def level_mass(lower, level, upper, n):
    if not level or n == 1:
        return level
    log_f = log1p(-upper) if upper < .5 else log(lower + level)
    hit = -expm1(-n * log1p(level/lower)) if lower else 1.
    return exp(n * log_f) * hit


def selected(q, scores, n):
    check_menu(q, scores, n)
    out = []
    for p, s in zip(q, scores):
        lower = fsum(v for v, t in zip(q, scores) if t < s)
        level = fsum(v for v, t in zip(q, scores) if t == s)
        upper = fsum(v for v, t in zip(q, scores) if t > s)
        out.append((p / level) * level_mass(lower, level, upper, n))
    return tuple(out)


def check_menu(q, scores, n):
    if (type(n) is not int or n < 1 or len(q) != len(scores)
            or not all(map(isfinite, scores))
            or not isclose(fsum(q), 1., rel_tol=1e-12) or min(q) <= 0):
        raise ValueError("invalid menu or budget")


def best(pool, key):
    return max(pool, key=key, default=None)


def collect(model, seed=0):
    rng = Random(seed)
    pools = []
    for tag in TAGS:
        q = proposal(model, tag)
        for _ in range(4):
            pools.append((tag, tuple(rng.choices(menu(tag), q, k=5))))
    return pools


def filtered(model, w, pools, scorer=reward):
    accepted = []
    for tag, pool in pools:
        key = lambda text: scorer(w, tag, text)
        y = best(pool, key)
        if y is not None and key(y) >= w[0]:
            accepted.append((tag, y))
    if not accepted:
        return model, []
    records = [(Turn(tag, "ask", y),) for tag, y in accepted]
    return train(model, batch(*records), steps=1), accepted


def raw_levels(model, tag, limit=7):
    m, o, _, _ = menu(tag)
    factor = {m.split()[0]: 6, o.split()[0]: 2}
    live = {(START, 1): 1.}
    equal = above = 0.
    for _ in range(limit):
        new = {}
        for (prev, s), prob in live.items():
            for word, p in distribution(model, tag, prev).items():
                if word == END:
                    equal += prob*p*(s == 6)
                    above += prob*p*(s > 6)
                else:
                    key = word, min(8, s*factor.get(word, 1))
                    new[key] = new.get(key, 0.) + prob*p
        live = new
    return 1-equal-above, equal, fsum(live.values())


def raw_hit(model, tag, n):
    lower, equal, _ = raw_levels(model, tag)
    target = exp(score(model, tag, menu(tag)[0]))
    return target/equal * ((lower+equal)**n - lower**n)


def raw_audit(model, w, n, groups=128):
    hits = empty = 0
    for tag in TAGS:
        for k in range(groups):
            pool = [sample(model, tag, seed=k*64+j, limit=7)
                    for j in range(n)]
            complete = [y for y in pool if not y.endswith(" ...")]
            y = best(complete, lambda s: reward(w, tag, s))
            empty += y is None
            hits += y == menu(tag)[0]
    return hits, empty


if __name__ == "__main__":
    model, w = parent(), frozen()
    tag = "child"
    q = proposal(model, tag)
    r = [reward(w, tag, y) for y in menu(tag)]
    alt = [guarded(w, tag, y) for y in menu(tag)]
    print("menu M O I D", *(f"{p:.6f}" for p in q))
    print(" N   hit   guard  E[score]     KL")
    for n in (1, 2, 4, 5, 8, 16, 32, 64):
        p = selected(q, r, n)
        other = selected(q, alt, n)
        mean = sum(a*b for a, b in zip(p, r))
        kl = sum(a*log(a/b) for a, b in zip(p, q) if a)
        print(f"{n:2} {p[0]:6.4f} {other[0]:6.4f} {mean:8.4f} {kl:8.4f}")
    print("lower tie cut", *(f"{p:.7f}" for p in raw_levels(model, tag)))
    for n in (1, 5, 10, 16, 64):
        hits, empty = raw_audit(model, w, n)
        print(f"raw N={n:2}  M={hits:2}/256  empty={empty:3}",
              f"exact={raw_hit(model, tag, n):.6f}")
    pools = collect(model)
    for tag, pool in pools:
        print(tag, "".join("MOID"[menu(tag).index(y)] for y in pool))
    m, _, _, d = menu("child")
    for rule in (reward, guarded):
        new, kept = filtered(model, w, pools, rule)
        gap = score(new, "child", d) - score(new, "child", m)
        print(f"{rule.__name__:7} kept={len(kept)}",
              f"D={kept.count(('child', d))}  D/M={exp(gap):.6f}")
    print("seed score   first child pool")
    for j in range(5):
        text = sample(model, "child", seed=j, limit=7)
        label = ("cut" if text.endswith(" ...") else
                 f"{reward(w, 'child', text):.3f}")
        print(f"{j:4} {label:5}   {text}")
    # Compute the local normalizer independently of both path scores.
    def log_z(table):
        return log(fsum(exp(table["Air"][v] + table["child"][v])
                        for v in table["Air"]))

    new, _ = filtered(model, w, pools, guarded)
    gap = score(new, "child", d) - score(new, "child", m)
    delta = [new[r]["Air"]-model[r]["Air"] for r in ("Air", "child")]
    base_gap = score(model, "child", d) - score(model, "child", m)
    dz = log_z(new) - log_z(model)
    assert abs(sum(delta)-dz-(gap-base_gap)) < 1e-12
    print("guarded    row       tag       log Z     log(D/M) changes")
    print("        ", *(f"{v:+.6f}" for v in (*delta, dz, gap-base_gap)))
