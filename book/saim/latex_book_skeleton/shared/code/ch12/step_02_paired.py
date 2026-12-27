"""Reconstruct every training step, then pair independent test lists by key."""
import csv
from functools import cache
from math import sqrt
from random import Random
from statistics import fmean, stdev
from step_01_protocol import LABELS, POLICIES, REFS, S, SEEDS, TRIALS, WIDTH, student
from step_06_train import ROUNDS, extend, fresh, metrics, restore
from step_02_filter import cost, winners

SOURCE = REFS/"ch11"


def replay(path=SOURCE):
    half = restore(path/"checkpoint.json")
    if half["round"]!=2 or half!=extend(fresh(),2):
        raise ValueError("wrong training prefix")
    hist = extend(half,ROUNDS)["history"]
    with open(path/"students.csv",newline="") as f:
        rows = list(csv.DictReader(f))
    laws = {("parent",i):S for i in SEEDS}
    for (t,a,i,d,k,x),row in zip(hist,rows,strict=True):
        key = int(row["round"]),row["arm"],int(row["seed"])
        idx = " ".join(str(j+1) for j in winners(d)) if a=="filter" else ""
        if key!=(t,a,i) or (d,k,idx)!=(row["draws"],row["kept"],row["indices"]):
            raise ValueError("training record changed")
        calls = len(d) if a in ("filter","rl") else 0
        bill = tuple(int(row[c]) for c in ("generated","scores","targets"))
        if bill!=(cost(d),calls,cost(k)):
            raise ValueError("wrong bill")
        p = student(x)
        fields = (*LABELS,"V","reward","kl_parent","kl_from_teacher")
        if not all(abs(float(row[k])-float(v))<1.1e-10
                   for k,v in zip(fields,metrics(p),strict=True)):
            raise ValueError("student changed")
        if t==ROUNDS:
            laws[a,i] = p
    return laws, rows


@cache
def study():
    return replay()


def by_seed(arm):
    return [study()[0][arm,i] for i in SEEDS]


def tests():
    for i in SEEDS:
        rng = Random(f"ch12:test:{i}")
        streams = [rng.random() for _ in range(TRIALS*WIDTH)]
        for arm in POLICIES:
            p = study()[0][arm,i]
            def inverse(u):
                return LABELS[sum(u>=sum(p[:j]) for j in (1,2,3))]
            for t in range(TRIALS):
                group = streams[t*WIDTH:(t+1)*WIDTH]
                yield i,t,arm,"".join(map(inverse,group))


def contrast(left,right):
    d = [u-v for u,v in zip(left,right,strict=True)]
    return fmean(d),stdev(d)/sqrt(len(d))


def paired(mapping,a,b):
    expected = {(i,t,m) for i in SEEDS for t in range(TRIALS) for m in (a,b)}
    if not expected<=mapping.keys():
        raise ValueError("missing trial")
    def means(arm):
        return [fmean(mapping[i,t,arm] for t in range(TRIALS)) for i in SEEDS]
    return contrast(means(a),means(b))


def effects():
    hit = {(i,t,a):d[0]=="M" for i,t,a,d in tests()}
    for a,b in (("filter","parent"),("filter","rl"),("hard","soft")):
        x,y = ([p[0] for p in by_seed(m)] for m in (a,b))
        yield a,b,*contrast(x,y),*paired(hit,a,b)


if __name__ == "__main__":
    print("training rows",len(study()[1]),"test lists",len(list(tests())))
    print("policy     exact M  test hits / 1024   greedy hits / 16")
    for a in POLICIES:
        ps = by_seed(a)
        n = sum(d[0]=="M" for i,t,m,d in tests() if m==a)
        print(f"{a:8} {fmean(p[0] for p in ps):10.6f} {n:10} "
              f"{sum(p[0]==max(p) for p in ps):19}")
    print("contrast         exact      SE      sampled    SE")
    for a,b,*v in effects():
        print(f"{a+'-'+b:14}",*(f"{x:+.6f}" for x in v))
