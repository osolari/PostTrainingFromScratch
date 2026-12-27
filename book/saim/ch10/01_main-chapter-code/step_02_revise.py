"""Turn the recorded edit into a masked SFT batch, or replay the drafts."""
from step_01_records import LABELS, WORDS, judgments, parent, split
from step_01_dialogues import Turn
from step_02_masks import batch
from step_03_loss import count, objective
from step_04_gradient import apply
from step_01_tree import inputs, frozen


def revise(draft, example):
    if draft != WORDS["D"]:
        return draft
    _,critique,revision = example
    if not critique.strip() or revision.split() != draft.split()[1:]:
        raise ValueError("edit must delete the extra opening word")
    return revision


def update(edit=True):
    example = judgments()[0]
    drafts = [WORDS[c[0]] for r in split() for c in r.draws[:2]]
    targets = [revise(d,example) if edit else d for d in drafts]
    rows = batch(*[(Turn("child","ask",y),) for y in targets])
    model = parent()
    _,g = objective(model,rows)
    return apply(model,g,1.),sum(map(count,rows)),drafts.count(WORDS["D"])


def reference(edit=True):
    return inputs(update(edit)[0],frozen(),"child")[1]


if __name__ == "__main__":
    print(WORDS["D"])
    for line in judgments()[0][1:]:
        print(line.replace("\u201c",'"').replace("\u201d",'"'))
    print("batch    echoes targets  mass     M        D       D/M")
    for name in ("parent","draft","revised"):
        model,n,d = ((parent(),0,0) if name=="parent" else update(name=="revised"))
        mass,p,_ = inputs(model,frozen(),"child")
        print(f"{name:8} {d:5} {n:7} {mass:.6f} {p[0]:.6f} "
              f"{p[3]:.6f} {p[3]/p[0]:.6f}")
