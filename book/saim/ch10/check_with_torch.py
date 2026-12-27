"""Check soft comparison fits from individual records on CPU in float64."""
import csv
import json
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
from step_01_records import WORDS
from step_02_revise import reference
from step_04_fit import edges, fit, gradient, loss, tilt

REF = HERE.parent / "reference"


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float64, device="cpu")


def check(actual, expected):
    target = tensor(expected)
    torch.testing.assert_close(actual, target, atol=1e-12, rtol=0.)
    return (actual.detach()-target).abs().max().item()


def ballots():
    # Decode each raw A or B against the words at the displayed positions.
    choices = {}
    batches = json.loads((REF/"ch10/judges.json").read_text())["batches"]
    ids = {words: "MOID".index(y) for y,words in WORDS.items()}
    for batch in batches:
        rows = batch["prompt"].splitlines()[1:]
        votes = batch["response"].splitlines()[0].split()
        for row,vote in zip(rows,votes,strict=True):
            i,j = (ids[s] for s in row.split(". ")[1].split(" | "))
            # Double all weights so the two half-pseudovotes become integers.
            key = tuple(sorted((i,j)))
            wins = choices.setdefault(key, [*key])
            wins.extend({"A":[i,i], "B":[j,j], "T":[i,j]}[vote])
    return choices


def design(weighted):
    winners = ballots()
    keys = list(winners)
    if weighted:
        with (REF/"ch09/pools.csv").open(newline="") as f:
            keys = [tuple(sorted("MOID".index(row[k][0]) for k in ("draw1","draw2")))
                    for row in csv.DictReader(f) if row["policy"]=="SFT"
                    and int(row["trial"]) < 64 and row["draw1"][0]!=row["draw2"][0]]
    # The extra rows express a loss weighting, never new observations.
    pairs = [(win,i+j-win) for i,j in keys for win in winners[i,j]]
    win,lose = torch.tensor(pairs, dtype=torch.long).T
    eye = torch.eye(4, dtype=torch.float64)
    return eye[win]-eye[lose]


def objective(X, logq=None, beta=1.):
    def value(z):
        u = z if logq is None else beta*(z.log_softmax(0)-logq)
        return -torch.nn.functional.logsigmoid(X @ u).mean()
    return value


def newton(fn, start):
    # The common shift is unidentifiable. Hold the last logit fixed.
    z = start.clone().requires_grad_()
    for _ in range(12):
        g, = torch.autograd.grad(fn(z),z)
        if g.abs().max().item() < 1e-15:
            return z.detach()
        h = torch.autograd.functional.hessian(fn,z)
        with torch.no_grad():
            z[:-1].sub_(torch.linalg.solve(h[:-1,:-1],g[:-1]))
    raise ArithmeticError("Newton fit did not converge")


def verify(weighted, q):
    X, rows = design(weighted), edges(weighted)
    value = objective(X)
    z = tensor([.5,1.,-.7,-.4]).requires_grad_()
    g, = torch.autograd.grad(value(z),z)
    h = torch.autograd.functional.hessian(value,z)
    pr = (X@z.detach()).sigmoid()
    laplacian = (X.T*(pr*(1-pr)))@X/len(X)
    assert torch.linalg.matrix_rank(h) == 3
    check(value(z),loss(z.tolist(),rows))
    grad_err = check(g,gradient(z.tolist(),rows))
    hess_err = check(h,laplacian)
    u = newton(value,tensor([0.]*4))
    score_err = check(u-u.mean(),fit(rows))
    print(f"{len(X)//6} pairs   gradient {grad_err:.2e}   Hessian {hess_err:.2e}"
          f"   BT {score_err:.2e}")
    for beta in (.5, 1., 2.):
        dpo = objective(X,q.log(),beta)
        logits = q.log()+z/beta
        grad, = torch.autograd.grad(dpo(logits),logits)
        check(grad,beta*g)
        check(torch.autograd.functional.hessian(dpo,logits),beta**2*h)
        direct = newton(dpo,q.log()).softmax(0)
        check(direct,(q.log()+u/beta).softmax(0))
        optimum = tilt(q.tolist(),fit(rows),beta)
        bt_err = check(direct,optimum)
        policy_err = check(direct,fit(rows,q.tolist(),beta))
        print(f"  beta {beta:.1f}   BT+KL {bt_err:.2e}   DPO {policy_err:.2e}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    ref = tensor(reference())
    for weighted in (True,False):
        verify(weighted,ref)
