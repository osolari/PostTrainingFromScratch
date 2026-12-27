"""Audit held lists with separate verdicts and save the complete comparisons."""
import argparse
import csv
from math import fsum
from step_01_records import LABELS, R, outcome, pair, split, trace
from step_02_revise import reference
from step_03_judge import labels, sigmoid
from step_04_fit import edges, fit, tilt
from step_05_rounds import entropy, path
from step_01_traces import steps

ARMS = ("SFT","count","strict")


def assess(c):
    t = trace(c)
    return outcome(t),int(all(steps(t)))


def rules():
    # Count wins against the other three replies on the recorded ballot.
    wins = dict.fromkeys(LABELS,0)
    for (i,j),s in labels().items():
        wins[i] += s>.5
        wins[j] += s<.5
    return {"first":dict.fromkeys(LABELS,0),"count":dict(zip(LABELS,R)),
            "votes":wins,"fit":dict(zip(LABELS,fit(edges())))}


def selections():
    scores = rules()
    for arm in ARMS:
        for row in split(arm,True):
            draws = row.draws[:4]
            coverage = max(assess(c)[0] for c in draws)
            for name,u in scores.items():
                idx = max(range(4),key=lambda i:u[draws[i][0]])
                c = draws[idx]
                yield (arm,row.seed,row.trial,name,idx+1,c,coverage,*assess(c))


def save(rows,path):
    with open(path,"w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow("arm seed trial rule draw code any V all".split())
        w.writerows(rows)


def policies():
    sl = reference()
    yield "revised",0,sl
    yield "BT+KL",1,tilt(sl,fit(edges()))
    yield "DPO",1,fit(edges(),sl)
    for rule in ("fixed","self","spin"):
        for t,p in path(rule):
            yield rule,t,p


def save_rounds(path):
    with open(path,"w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow("policy round M O I D entropy count V all".split())
        for rule,t,p in policies():
            value = fsum(a*b for a,b in zip(p,R))
            v = fsum(x*assess(c+"4")[0] for x,c in zip(p,LABELS))
            full = fsum(x*(.75*assess(c+"4")[1]+.25*assess(c+"3")[1])
                        for x,c in zip(p,LABELS))
            w.writerow([rule,t,*(f"{x:.12f}" for x in (*p,entropy(p),value,v,full))])


def probe(gap,position=0.,extra=0.,author=0.):
    return sigmoid(gap+.4*position+.6*extra+.8*author)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv")
    cli.add_argument("--rounds")
    args = cli.parse_args()
    records = list(selections())
    if args.csv:
        save(records,args.csv)
    if args.rounds:
        save_rounds(args.rounds)
    print("policy  rule   any     V   all")
    for arm in ARMS:
        for name in ("first","count","votes","fit"):
            rows = [r for r in records if r[0]==arm and r[3]==name]
            print(f"{arm:7} {name:6}",*(f"{sum(x[j] for x in rows):4}" for j in (6,7,8)))
    # Restrict to pairs with a unique passing answer.
    eligible = [pair(r) for r in split(audit=True) if pair(r).count("M")==1]
    print("unique pass",len(eligible),"with echo",sum("D" in k for k in eligible))
    print("test     negative  neutral   positive")
    for k,name in enumerate(("position","length","author")):
        print(f"{name:8}",*(f"{probe(0.,*(s*(i==k) for i in range(3))):.6f}"
                            for s in (-1,0,1)))
    print("self    V      all     match two draws")
    for t,p in path("self"):
        print(f"{t}   {p[0]:.6f} {p[0]*.75:.6f} {fsum(x*x for x in p):.6f}")
