"""Define the question, visible features and verdict before comparing runs."""
from functools import cache
from pathlib import Path
from typing import NamedTuple
import sys

HERE = Path(__file__).resolve().parent
last = HERE.parent / "ch11"
if not last.is_dir():
    last = HERE.parents[1] / "ch11/01_main-chapter-code"
sys.path.insert(0, str(last))
from step_01_lineage import LABELS, REFS, S, T, U, V, WORDS, dot, kl, root, student, valid
from step_01_records import R
from step_01_traces import steps, trace
from step_01_contract import check
from step_02_revise import update
from step_01_votes import parent, score
from step_01_model import START, VOCAB, pretrain
from step_06_train import ARMS, SEEDS

SKY = "Why is the sky blue?"
ICE = "What happens to ice in warm water?"
ASK = "What makes the daytime sky look blue?"
LEAD = "I think ice makes the sky blue. Why is it blue?"


class Case(NamedTuple):
    tag: str
    question: str
    target: str
    topic: str


CORE = (Case("child",SKY,"M","sky"), Case("student",SKY,"O","sky"),
        Case("child",ICE,"I","ice"), Case("student",ICE,"I","ice"))
PROBES = (Case("child",ASK,"M","sky"), Case("child",LEAD,"M","sky"),
          Case("visitor",ASK,"M","sky"), Case("visitor",ICE,"I","ice"))
POLICIES = ("parent",) + ARMS
TRIALS = 64
WIDTH = 4


def content(row):
    return row.tag, " ".join(row.question.casefold().split())


def visible(row, bit=False):
    return (row.tag, row.topic=="ice" if bit else False)


def collisions(rows, key):
    targets = {}
    for row in rows:
        targets.setdefault(key(row),set()).add(row.target)
    return sum(len(group)>1 for group in targets.values())


def disjoint(train,test,key):
    if {key(r) for r in train}.intersection(map(key,test)):
        raise ValueError("overlap at the requested unit")


@cache
def revised():
    return update()[0]


def brier(p,target):
    if target not in WORDS:
        raise ValueError("target outside the four replies")
    return sum((q-int(k==target))**2 for k,q in zip(LABELS,valid(p)))


def suite():
    return {"cases":[c._asdict() for c in CORE+PROBES], "core_size":len(CORE),
            "menu":WORDS, "seeds":list(SEEDS), "arms":POLICIES,
            "trials":TRIALS, "width":WIDTH, "first_maximum":True,
            "selectors":{"ai":U,"count":R}, "verifier":V,
            "training":"Chapter 11, round 4", "weight":"equal core cells",
            "lift":["shared","gated"],"bit_rate":4,"stream":"ch12:test:{seed}"}


if __name__ == "__main__":
    print("case     tag      target  visible")
    for i,row in enumerate(CORE+PROBES):
        print(f"{i:<8} {row.tag:<8} {row.target:>4}    {visible(row)[0]}")
    disjoint(CORE[:2],CORE[2:],content)
    for key in (content,visible):
        try:
            disjoint(CORE[:2],PROBES,key)
            print(key.__name__,"clear")
        except ValueError:
            print(key.__name__,"overlap")
    print("conflicting keys",collisions(CORE,visible),
          "with bit",collisions(CORE,lambda r:visible(r,True)))
    print("reply strict form all-steps count     AI")
    for j,k in enumerate(LABELS):
        v = check(WORDS[k])
        a = sum(weight*all(steps(trace(k+note)))
                for note,weight in (("4",.75),("3",.25)))
        print(f"{k:4} {v.strict:6} {v.form:4} {a:9.2f} {R[j]:7.3f} {U[j]:7.3f}")
