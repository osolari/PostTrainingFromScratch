"""Generate once, select by the frozen AI reward, refit only the root."""
from math import fsum, log
from random import Random
from step_01_lineage import LABELS, S, U, WORDS, root, softmax, split, student, valid
from step_06_select import level_mass

SCORE = dict(zip(LABELS,U))


def draw(p,n,seed,t,stream="study"):
    rng = Random(f"ch11:{stream}:{seed}:{t}")
    return "".join(rng.choices(LABELS,weights=p,k=n))


def cost(letters):
    return sum(len(WORDS[y].split())+1 for y in letters)


def winners(letters,k=4):
    if type(k)!=int or k<1 or not letters or len(letters)%k:
        raise ValueError("need complete groups")
    return tuple(max(range(i,i+k),key=lambda j:SCORE[letters[j]])
                 for i in range(0,len(letters),k))


def select(letters,k=4):
    return "".join(letters[j] for j in winners(letters,k))


def frequency(letters):
    if not letters or not set(letters)<=set(LABELS):
        raise ValueError("no usable targets")
    return tuple(letters.count(y)/len(letters) for y in LABELS)


def best(p,k):
    if type(k)!=int or k<1 or len(set(U))!=4:
        raise ValueError("need positive k and a strict ranking")
    valid(p)
    out = [0.]*4
    for i,u in enumerate(U):
        below = fsum(q for q,r in zip(p,U) if r<u)
        above = fsum(q for q,r in zip(p,U) if r>u)
        out[i] = level_mass(below,p[i],above,k)
    return tuple(out)


def move(x,g):
    return softmax([log(a)+d for a,d in zip(x,g,strict=True)])


def imitate(x,target):
    return move(x,[b-a for a,b in zip(x,root(target))])


def cycle(x,seed,t):
    letters = draw(student(x),32,seed,t)
    keep = select(letters)
    return letters,keep,imitate(x,frequency(keep))


if __name__ == "__main__":
    # Save Chapter 10's supervised and audit draws for their original uses.
    groups = ["".join(c[0] for c in r.draws[2:6]) for r in split()]
    print("archive   M    O    I    D")
    for name,data in [("all","".join(groups)),("best",select("".join(groups)))]:
        print(f"{name:6}",*(f"{data.count(y):4}" for y in LABELS))
    rejected = next(g for g in groups if "M" not in g and "D" in g)
    print("no M",rejected,"pick",select(rejected))
    print("k    kept M    tied M    tied D")
    for k in (1,2,4,8):
        w = best(S,k)
        p = student(root(w))
        print(f"{k}   {w[0]:.6f}  {p[0]:.6f}  {p[3]:.6f}")
    print("t   seed 0   retained     M        D")
    x = root(S)
    for t in range(1,5):
        letters,keep,x = cycle(x,0,t)
        p = student(x)
        print(f"{t}   {cost(letters):3} tok  {keep}  {p[0]:.6f} {p[3]:.6f}")
