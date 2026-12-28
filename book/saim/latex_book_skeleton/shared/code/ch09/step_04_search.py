"""Score fixed lists, then search the same finite support by prefix."""
from collections import Counter
from fractions import Fraction
from functools import cache
from math import fsum, isfinite
from step_01_traces import CODES, LABELS, Q, game, outcome, steps, trace
from step_03_marks import HEAD, marks, orm, reduce_scores
from step_06_select import level_mass

COUNT = dict(zip(LABELS,game().r))
CALLS = dict(vote=0, count=1, strict=1, orm=1, last=3, least=3, product=3)


@cache
def score(rule, code):
    t = trace(code)
    if rule == "count":
        return COUNT[code[0]]
    if rule == "strict":
        return outcome(t)
    if rule == "orm":
        return orm(t)
    j = ("last","least","product").index(rule)
    return reduce_scores(marks(t))[j]


def choose(pool, rule):
    pool = tuple(pool)
    if not pool or any(c not in CODES for c in pool):
        raise ValueError("need known candidates")
    if rule == "vote":
        freq = Counter(c[0] for c in pool)
        return max(pool,key=lambda c: freq[c[0]])
    return max(pool,key=lambda c: score(rule,c))


def generation(c):
    return len(trace(c).words)+2  # stop and note


def law(p, rule, n):
    if type(n) is not int or n < 1 or rule == "vote":
        raise ValueError("need positive integer n and a pointwise score")
    if (len(p) != 4 or not all(isfinite(x) and x >= 0 for x in p)
            or abs(fsum(p)-1) > 1e-12):
        raise ValueError("need a probability for each reply")
    mass = {c: p[LABELS.index(c[0])]*(.75 if c[1]=="4" else .25)
            for c in CODES}
    levels = sorted({score(rule,c) for c in CODES})
    out, lower = {}, 0.
    for level in levels:
        tied = [c for c in CODES if score(rule,c) == level]
        w = fsum(mass[c] for c in tied)
        higher = fsum(mass[c] for c in CODES if score(rule,c) > level)
        top = level_mass(lower, w, higher, n)
        for c in tied:
            out[c] = top*(mass[c]/w) if w else 0.
        lower += w
    return out


def tree(bound=True, floor=0):
    # One item groups all completions with the same observed prefix.
    frontier, done = [], []
    units = len({trace(c).words[0] for c in CODES})
    calls = 0
    def extend(group, depth, value):
        nonlocal units, calls
        children = {}
        for c in group:
            t = trace(c)
            part = (t.words[0],t.left) if depth == 0 else (
                t.words[1] if depth == 1 else t.words[2:])
            children.setdefault(part,[]).append(c)
        for part,child in children.items():
            units += len(part)+1 if depth == 2 else 1
            calls += 1
            cue = (part[1] == 4 if depth == 0 else
                   part != trace(child[0]).words[0] if depth == 1 else
                   part[-1] == "around")
            upper = value*HEAD[depth][cue]
            if depth == 2:
                done.append((upper,child[0]))
            elif upper >= floor:
                frontier.append((upper,depth+1,child))
    extend(CODES,0,Fraction(1))
    while frontier:
        item = max(frontier,key=lambda v:v[0])
        if bound and done and item[0] < max(done)[0]:
            break
        frontier.remove(item)
        upper,depth,child = item
        extend(child,depth,upper)
    winner = max(done,key=lambda pair:pair[0])[1] if done else "-"
    return winner, len(done), units, calls


if __name__ == "__main__":
    pool = ("D4","M3","O4","O3")
    print("pool",*pool, "generation",sum(map(generation,pool)))
    print("rule    pick   V all calls  P(V@4)  P(all@4)")
    for rule,cost in CALLS.items():
        pick = choose(pool,rule)
        t = trace(pick)
        row = f"{rule:7} {pick:4} {outcome(t):3} {int(all(steps(t))):3} {cost*len(pool):4}"
        if rule != "vote":
            w = law(Q,rule,4)
            row += f" {w['M4']+w['M3']:9.5f} {w['M4']:9.5f}"
        print(row)
    print("tree      pick leaves generated calls")
    for name,b,f in [("all",False,0),("bound",True,0),("floor",True,.6)]:
        print(f"{name:9}",*tree(b,f))
