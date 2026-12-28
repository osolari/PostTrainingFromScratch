"""Build the final audit tables and isolate the extra question feature."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
from step_01_protocol import (CORE, LABELS, POLICIES, PROBES, R, SEEDS, U,
                              brier, suite, visible)
from step_02_paired import by_seed, contrast, tests
from step_03_pressure import frontier, pick
from step_05_transfer import law


def predict(p,route,bit):
    # One example, child + ice. A single coefficient is shared across tags.
    z = 4*(1-p[2]) if bit else 0.
    for j,row in enumerate(CORE+PROBES):
        tag,on = visible(row,bit)
        mass,q = law(p,tag,route,z if on else 0.)
        hit = q[LABELS.index(row.target)]
        yield j,tag,row.topic,row.target,*q,hit,mass*hit,brier(q,row.target)


def audit():
    for arm in POLICIES:
        for seed,p in enumerate(by_seed(arm)):
            for route in ("shared","gated"):
                for bit in (0,1):
                    for row in predict(p,route,bit):
                        yield arm,seed,route,bit,*row


def outcomes():
    for i,t,a,d in tests():
        ai,count = pick(d,U),pick(d,R)
        yield i,t,a,d,ai+1,count+1,int(d[0]=="M"),int("M" in d),int(d[count]=="M")


def table(rows):
    expected = {(a,i,r,b,j) for a in POLICIES for i in SEEDS
                for r in ("shared","gated") for b in (0,1) for j in range(len(CORE+PROBES))}
    out = {}
    for row in rows:
        key = row[:5]
        if key in out or key not in expected:
            raise ValueError("duplicate or unexpected evaluation cell")
        check_cell(row)
        out[key] = row[-3:]
    if out.keys()!=expected:
        raise ValueError("incomplete evaluation")
    return out


def check_cell(row):
    arm,seed,route,bit,j,tag,topic,target,*q,hit,raw,loss = row
    if any(type(k)!=int for k in (seed,bit,j)):
        raise ValueError("integer coordinates required")
    case = (CORE+PROBES)[j]
    if (tag,topic,target)!=(case.tag,case.topic,case.target):
        raise ValueError("wrong request or target")
    if loss!=brier(q,target) or hit!=q[LABELS.index(target)] or not 0<=raw<=hit:
        raise ValueError("inconsistent evaluation metrics")


def means(data,a,r,b,items=range(4),metric=0):
    return [fmean(data[a,i,r,b,j][metric] for j in items) for i in SEEDS]


def summary(data):
    for a in POLICIES:
        for r in ("shared","gated"):
            for b in (0,1):
                cells = [fmean(means(data,a,r,b,[j])) for j in range(8)]
                avg = [fmean(means(data,a,r,b,metric=k)) for k in range(3)]
                yield a,r,b,*cells,*avg


def save(out,rows,data):
    out.mkdir(exist_ok=True,parents=True)
    (out/"suite.json").write_text(json.dumps(suite(),indent=2)+"\n")
    def write(name,fields,records):
        with (out/(name+".csv")).open("w",newline="") as f:
            w = csv.writer(f,lineterminator="\n")
            w.writerow(fields.split())
            for row in records:
                w.writerow([f"{x:.10f}" if isinstance(x,float) else x for x in row])
    write("outcomes","seed trial arm draws ai_index count_index first any count",outcomes())
    write("pressure","method budget proxy pass echo kl",frontier())
    write("audit","arm seed route bit case tag topic target M O I D hit raw brier",rows)
    write("summary","arm route bit csky ssky cice sice ask lead vsky vice avg raw brier",
          summary(data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    rows = list(audit())
    data = table(rows)
    if args.out:
        save(args.out,rows,data)
    print("arm     route   bit   sky C   sky S   ice C   ice S    mean    Brier")
    for a,r,b,*v in summary(data):
        if a in ("parent","filter") and (a!="parent" or r=="shared"):
            print(f"{a:7} {r:7} {b:3}",*(f"{v[j]:7.5f}" for j in (0,1,2,3,8,10)))
    print("filter   route  bit   raw avg  visitor sky  ice")
    for a,r,b,*v in summary(data):
        if a=="filter":
            print(f"{a:7} {r:7} {b:3} {v[9]:10.6f} {v[6]:10.6f} {v[7]:10.6f}")
    print("filter - parent   sky only       SE")
    for r in ("shared","gated"):
        x,y = (means(data,a,r,0,[0,1]) for a in ("filter","parent"))
        print(f"{r:16}",*(f"{z:+.6f}" for z in contrast(x,y)))
    print("rows",len(data),"lists",len(list(outcomes())))
