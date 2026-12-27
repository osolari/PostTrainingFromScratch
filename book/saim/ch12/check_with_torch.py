"""Check selection, control, the 288 weights and the extra question cue in float64."""
from collections import Counter
import csv
from pathlib import Path
import sys

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise SystemExit("This optional check requires PyTorch.")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "01_main-chapter-code"))
from step_01_protocol import (CORE, POLICIES, PROBES, R, REFS, S, U, WORDS,
                              parent, revised)
from step_02_paired import by_seed
from step_03_pressure import best_of, paths
from step_05_transfer import margins
from step_06_decide import predict
from step_01_model import END, ROWS, START, VOCAB

MENU = "MOID"


def tensor(values):
    return torch.as_tensor(values,dtype=torch.float64,device="cpu")


def check(actual,expected):
    target = tensor(expected)
    torch.testing.assert_close(actual,target,atol=1e-12,rtol=0.)
    return (actual.detach()-target).abs().max().item()


def selection():
    # Enumerate 256 ordered pools, differentiate through the pool probabilities.
    ids = torch.cartesian_prod(*[torch.arange(4) for _ in range(4)])
    errors = []
    for scores in (U,R):
        column = tensor(scores)[ids].argmax(dim=1)
        selected = ids[torch.arange(len(ids)),column]
        for law in (S,by_seed("rl")[0],by_seed("filter")[0]):
            z = tensor(law).log().requires_grad_()
            p = z.softmax(0)
            masses = p[ids].prod(dim=1)
            q = tensor([0.]*4).scatter_add(0,selected,masses)
            errors.append(check(q,best_of(law,4,scores)))
            g, = torch.autograd.grad(q[0],z)
            m,o,i,d = law
            # Partial derivatives of pass probability in m,d on the simplex.
            partial = (tensor([4*(1-m)**3,0,0,0]) if scores==U else
                       tensor([4*(o+i)**3,0,0,4*((o+i)**3-(1-d)**3)]))
            errors.append(check(g,p*(partial-p@partial)))
    print(f"four-attempt winner laws and gradients   max error {max(errors):.2e}")


def control():
    # A free logit parameterization of the KL-regularized problem.
    errors = []
    for method,t,law in paths():
        if method!="tilt":
            continue
        z = tensor(law).log().requires_grad_()
        q = z.softmax(0)
        objective = t*(q@tensor(R))-q@(q.log()-tensor(S).log())
        g, = torch.autograd.grad(objective,z)
        errors.append(check(g,[0.]*4))
    print(f"{len(errors)} control optima   max gradient {max(errors):.2e}")


# The last transition of every path predicts stop.
def path(text):
    words = text.split()
    return ([ROWS.index(w) for w in [START]+words],
            [VOCAB.index(w) for w in words+[END]])


PATHS = [path(WORDS[k]) for k in MENU]
OPENINGS = [VOCAB.index(w) for w in ("Air","Rayleigh","Ice")]


def weights(model):
    return tensor([[model[r][v] for v in VOCAB] for r in ROWS])


def log_mass(w,tag,increment):
    # Only the first transition sees the three additional logit shifts.
    audience = w[ROWS.index(tag)] if tag!="visitor" else w[-2:].mean(dim=0)
    logits = w[:-2]+audience
    logits[ROWS.index(START),OPENINGS] += increment
    lp = logits.log_softmax(dim=1)
    return torch.stack([lp[rows,cols].sum() for rows,cols in PATHS])


def recover_revision():
    # Recreate Chapter 10's deleted-word targets from the original drafts.
    with (REFS/"ch09/pools.csv").open(newline="") as f:
        counts = Counter(r[field][0] for r in csv.DictReader(f)
                         if r["policy"]=="SFT" and int(r["trial"])<64
                         for field in ("draw1","draw2"))
    counts["M"] += counts.pop("D")
    w = weights(parent()).requires_grad_()
    lp = log_mass(w,"child",tensor([0.]*3))
    c = tensor([counts[k] for k in MENU])
    tokens = c@tensor([len(cols) for rows,cols in PATHS])
    check(tokens,12288)
    g, = torch.autograd.grad((c@lp)/tokens,w)
    new = (w+g).detach()
    error = check(new,weights(revised()))
    check(log_mass(new,"child",tensor([0.]*3)).softmax(0),S)
    print(f"{new.numel()} revised parameters   max error {error:.2e}")
    return new


def transport(w):
    errors = []
    examples = 0
    for arm in POLICIES:
        for p in by_seed(arm):
            shift = (tensor(p[:3])/tensor(S[:3])).log().requires_grad_()
            # Fit one additional coefficient using one child ice example.
            z = tensor(0.).requires_grad_()
            axis = tensor([0.,0.,1.])
            lp = log_mass(w,"child",shift+z*axis)
            dz, = torch.autograd.grad(lp.log_softmax(0)[2],z)
            check(dz,1-p[2])
            for route in ("shared","gated"):
                c = log_mass(w,"child",shift)
                s = log_mass(w,"student",shift if route=="shared" else 0.*shift)
                gap = (c[0]-c[1])-(s[0]-s[1])
                errors.append(check(gap,margins(p,route)[-1]))
                g, = torch.autograd.grad(gap,shift)
                check(g,[0.,0.,0.] if route=="shared" else [1.,-1.,0.])
                for bit in (0,1):
                    results = predict(p,route,bit)
                    for row,out in zip(CORE+PROBES,results,strict=True):
                        delta = shift.detach() if route=="shared" or row.tag=="child" else 0.
                        inc = delta + (4*dz if bit and row.topic=="ice" else 0.)*axis
                        lp = log_mass(w,row.tag,inc)
                        q = lp.softmax(0)
                        j = MENU.index(row.target)
                        target = torch.eye(4,dtype=q.dtype)[j]
                        brier = (q-target).square().sum()
                        metrics = torch.stack([q[j],lp[j].exp(),brier])
                        errors.append(check(torch.cat([q,metrics]),out[4:]))
                        examples += 1
    print(f"{examples} evaluation cells and audience gaps   max error {max(errors):.2e}")


if __name__=="__main__":
    torch.set_num_threads(1)
    selection()
    control()
    transport(recover_revision())
