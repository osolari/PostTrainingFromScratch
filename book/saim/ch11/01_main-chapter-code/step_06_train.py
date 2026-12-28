"""Train, checkpoint, resume and grade each student without a teacher."""
import argparse
import csv
from hashlib import sha256
import json
from math import fsum, log, sqrt
from pathlib import Path
from statistics import fmean, stdev
from step_01_lineage import LABELS, S, T, U, V, dot, kl, root, student, valid, versions
from step_02_filter import cost, cycle, draw, frequency, imitate, move, winners
from step_04_mixed import mixed

ARMS = ("rl","filter","hard","soft")
SEEDS = range(16)
ROUNDS = 4
WIDTH = 32


def policy_step(x,letters):
    if len(letters)<2:
        raise ValueError("leave-one-out needs at least two draws")
    p = student(x)
    values = {k:u-log(a/b) for k,u,a,b in zip(LABELS,U,p,S)}
    r = [values[k] for k in letters]
    avg = fmean(r)
    # The centered coefficients sum to zero, cancelling the -x term.
    g = [fsum(z-avg for k,z in zip(letters,r) if k in group)/(len(r)-1)
         for group in ("MD","O","I")]
    return move(x,g)


def advance(arm,x,seed,t):
    if arm=="filter":
        return cycle(x,seed,t)
    if arm=="soft":
        return "","",imitate(x,T)
    if arm=="hard":
        data = draw(T,WIDTH,seed,t)
        return data,data,imitate(x,frequency(data))
    if arm=="rl":
        data = draw(student(x),WIDTH,seed,t)
        return data,"",policy_step(x,data)
    raise ValueError("unknown arm")


def spec():
    return {"version":1,"inputs":versions(),"menu":LABELS,"seeds":list(SEEDS),
            "arms":list(ARMS),"rate":1,"beta":1,"width":WIDTH,"group":4,
            "reference":list(S),"reward":list(U),"teacher":list(T),
            "stream":"ch11:study:{seed}:{round}","metric":"one draw, V",
            "optimizer":"plain ascent, root logits, no momentum"}


def fresh():
    return {"spec":spec(),"round":0,"history":[]}


def extend(state,stop):
    if not state["round"]<=stop<=ROUNDS:
        raise ValueError("bad endpoint")
    history = state["history"]
    x = {(a,i):root(S) for a in ARMS for i in SEEDS}
    for t,arm,seed,_,_,weights in history:
        x[arm,seed] = valid(weights,3)
    for t in range(state["round"]+1,stop+1):
        for arm in ARMS:
            for i in SEEDS:
                data,kept,y = advance(arm,x[arm,i],i,t)
                history.append([t,arm,i,data,kept,list(y)])
                x[arm,i] = y
        state["round"] = t
    return state


def digest(state):
    encoded = json.dumps(state,sort_keys=True,allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def save(state,path):
    obj = {"state":state,"sha256":digest(state)}
    Path(path).write_text(json.dumps(obj,sort_keys=True)+"\n")


def restore(path):
    obj = json.loads(Path(path).read_text())
    s = obj["state"]
    if obj["sha256"]!=digest(s) or s["spec"]!=spec():
        raise ValueError("checkpoint or inputs changed")
    n = s["round"]
    if type(n)!=int or not 0<=n<=ROUNDS:
        raise ValueError("bad round number")
    expected = [(t,a,i) for t in range(1,n+1) for a in ARMS for i in SEEDS]
    if [tuple(r[:3]) for r in s["history"]]!=expected:
        raise ValueError("missing or misordered updates")
    check_history(s["history"])
    return s


def check_history(history):
    for t,arm,seed,data,kept,x in history:
        if type(t)!=int or type(seed)!=int or min(valid(x,3))<=0:
            raise ValueError("invalid update coordinates or root")
        width = 0 if arm=="soft" else WIDTH
        if len(data)!=width or not set(data)<=set(LABELS):
            raise ValueError("invalid proposal batch")
        if arm=="filter":
            target = "".join(data[j] for j in winners(data))
        else:
            target = data if arm=="hard" else ""
        if kept!=target:
            raise ValueError("wrong retained replies")


def metrics(p):
    return [f"{v:.10f}" for v in (*p,dot(p,V),dot(p,U),kl(p,S),kl(T,p))]


def export(state,directory):
    out = Path(directory)
    out.mkdir(parents=True,exist_ok=True)
    save(state,out/"checkpoint.json")
    fields = ["M","O","I","D","V","reward","kl_parent","kl_from_teacher"]
    with (out/"students.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["round","arm","seed","draws","kept","indices","generated",
                    "scores","targets",*fields])
        for t,a,i,d,k,x in state["history"]:
            idx = " ".join(str(j+1) for j in winners(d)) if a=="filter" else ""
            calls = len(d) if a in ("rl","filter") else 0
            w.writerow([t,a,i,d,k,idx,cost(d),calls,cost(k),*metrics(student(x))])
    with (out/"mixed.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["seed","draws","kept","indices","stage",*fields])
        for i in SEEDS:
            d,k,stages = mixed(i)
            idx = " ".join(str(j+1) for j in winners(d,2))
            for name,p in stages.items():
                w.writerow([i,d,k,idx,name,*metrics(p)])


def report(state):
    print("arm        M         D     KL(T|p)  generated scores targets")
    results = {}
    for a in ARMS:
        rows = [r for r in state["history"] if r[1]==a]
        ps = [student(x) for t,_,i,d,k,x in rows if t==state["round"]]
        hits = [dot(p,V) for p in ps]
        results[a] = hits
        gen = sum(cost(r[3]) for r in rows)/len(SEEDS)
        calls = state["round"]*WIDTH if a in ("filter","rl") else 0
        used = sum(cost(r[4]) for r in rows)/len(SEEDS)
        print(f"{a:7} {fmean(hits):.6f} {fmean(p[3] for p in ps):.6f} "
              f"{fmean(kl(T,p) for p in ps):.6f} {gen:8.2f} {calls:6} {used:7.2f}")
    print("comparison          delta V    paired SE")
    for a,b in (("filter","rl"),("hard","rl"),("hard","soft")):
        diffs = [x-y for x,y in zip(results[a],results[b])]
        print(f"{a+' - '+b:18} {fmean(diffs):+.6f}   {stdev(diffs)/sqrt(len(diffs)):.6f}")
    print("mixed     selected    reset   refined     warm  warm mix")
    rows = [mixed(i)[2] for i in SEEDS]
    print("mean V   ",*(f"{fmean(r[a][0] for r in rows):.6f}"
                       for a in ("selected","reset","refined","warm","warm mix")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out")
    cli.add_argument("--stop",type=int,choices=range(1,ROUNDS+1),default=ROUNDS)
    cli.add_argument("--resume")
    args = cli.parse_args()
    state = restore(args.resume) if args.resume else fresh()
    extend(state,args.stop)
    if args.out:
        export(state,args.out)
    report(state)
