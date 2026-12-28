"""Charge stops, auxiliary notes and every verifier call."""
from step_01_traces import LABELS, Q, outcome, trace
from step_04_search import CALLS, generation


def capped(p, length):
    if length < 1:
        raise ValueError("need a positive number of predictions")
    success = stopped = used = 0.
    for y,mass in zip(LABELS,p,strict=True):
        t = trace(y+"4")
        end = len(t.words)+1 <= length
        observed = t._replace(words=t.words[:length],stopped=end)
        success += mass*outcome(observed)
        stopped += mass*end
        used += mass*(min(length,len(t.words)+1)+1)
    return success,stopped,used


def recount(m, k):
    if k < 1:
        raise ValueError("need a note")
    # Keep the last report or the first report of four, if any.
    blind = m*.75
    checked = m*(1-.25**k)
    return blind,checked


def take(pool, rule, budget, early=False):
    if early and rule != "strict":
        raise ValueError("early exit requires a paid verdict")
    spent = 0
    keep = []
    stream = iter(pool)
    while spent+8+CALLS[rule] <= budget:
        try:
            c = next(stream)
        except StopIteration:
            break
        spent += generation(c)+CALLS[rule]
        keep.append(c)
        if early and outcome(trace(c)):
            break
    return tuple(keep), spent


if __name__ == "__main__":
    print("limit    V       stopped  gen+note")
    for length in (5,6,7):
        print(length,*(f"{v:9.6f}" for v in capped(Q,length)))
    print("notes  P(all:last) P(all:keep4)  P(V)   generation")
    for k in (1,2,4):
        print(f"{k:4}",*(f"{v:11.6f}" for v in recount(Q[0],k)),
              f"{Q[0]:10.6f} {6+Q[3]+k:10.6f}")
    print("n   coverage   E[tries]  E[units]   full cost")
    for n in (1,2,4,8):
        v = 1-(1-Q[0])**n
        cost = 8+Q[3]
        print(f"{n}  {v:9.6f} {v/Q[0]:9.5f} {cost*v/Q[0]:9.5f} {n*cost:10.5f}")
    print("strict cap 32 on D4 M3 O4 M4")
    for early in (False,True):
        kept,spent = take(("D4","M3","O4","M4"),"strict",32,early)
        print("early" if early else "full", *kept, "spent",spent)
