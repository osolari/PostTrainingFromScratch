"""Rebuild the AI teacher from the recorded edit and the two ballots."""
import csv
from hashlib import sha256
from math import fsum, isfinite, log
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
tenth = HERE.parent / "ch10"
if not tenth.is_dir():
    tenth = HERE.parents[1] / "ch10/01_main-chapter-code"
sys.path.insert(0,str(tenth))
from step_01_records import LABELS, Q, REFS, WORDS, softmax, split
from step_02_revise import reference
from step_04_fit import edges, fit, tilt
from step_01_traces import outcome, steps, trace

INPUTS = ("ch02/sft_parent.json","ch03/reward.json","ch09/pools.csv",
          "ch10/judges.json","ch10/rounds.csv")


def versions():
    return {name:sha256((REFS/name).read_bytes()).hexdigest() for name in INPUTS}


def rebuild(path=REFS/"ch10/rounds.csv"):
    s = reference()
    u = fit(edges())
    teacher = tilt(s,u)
    with open(path,newline="") as f:
        rows = list(csv.DictReader(f))
    for key,t,p in (("revised","0",s),("BT+KL","1",teacher),("DPO","1",teacher)):
        row, = [r for r in rows if r["policy"]==key and r["round"]==t]
        for k,mass in zip(LABELS,p,strict=True):
            if not abs(float(row[k])-mass)<1e-12:
                raise ValueError("parent mismatch")
    return s,u,teacher


S,U,T = rebuild()
V = tuple(outcome(trace(y+"4")) for y in LABELS)
E = S[3]/(S[0]+S[3])


def root(p):
    m,o,i,d = p
    return (m+d,o,i)


def student(x,e=E):
    a,o,i = x
    return (a*(1-e),o,i,a*e)


def dot(x,y):
    return fsum(a*b for a,b in zip(x,y,strict=True))


def valid(p,n=4,tol=1e-12):
    if (len(p)!=n or any(x<0 or not isfinite(x) for x in p)
            or abs(fsum(p)-1)>tol):
        raise ValueError("invalid distribution")
    return tuple(p)


def kl(p,q):
    valid(p,len(q))
    valid(q,len(q))
    if any(x and not y for x,y in zip(p,q)):
        return float("inf")
    return fsum(x*(log(x)-log(y)) for x,y in zip(p,q) if x)


if __name__ == "__main__":
    for name,digest in versions().items():
        print(f"{name:22} {digest[:12]}")
    print("stage           M        O        I        D")
    for name,p in (("SFT",Q),("revised",S),("reward",U),("teacher",T)):
        print(f"{name:9}",*(f"{x:8.5f}" for x in p))
    print(f"echo given Air {E:.6f}   ceiling {1-E:.6f}")
