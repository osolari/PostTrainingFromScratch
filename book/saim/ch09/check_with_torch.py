"""Check smoothed logits, curvature and four-draw selection on CPU in float64."""
from pathlib import Path
import sys

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise SystemExit("This optional check requires PyTorch.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "01_main-chapter-code"))
from step_01_traces import CODES, Q, Trace, outcome, steps, trace
from step_03_marks import HEAD, PLAYS, cues
from step_04_search import law


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64, device="cpu")


def check(actual, expected):
    target = tensor(expected)
    torch.testing.assert_close(actual, target, atol=1e-12, rtol=0.)
    return (actual.detach()-target).abs().max().item()


def index(t):
    # The fourth head is the outcome regressor, using the same cue as the tail.
    first, move, tail = cues(t)
    return [int(first), 2+move, 4+tail, 6+tail]


def fit_checks():
    plays = [Trace(tuple(s.split()), left) for left,s in PLAYS]
    ids = torch.tensor([index(t) for t in plays]).flatten()
    labels = tensor([(*steps(t),outcome(t)) for t in plays]).flatten()
    # Add one positive and one negative pseudo-observation to each cell.
    ids = torch.cat([ids, torch.arange(8), torch.arange(8)])
    labels = torch.cat([labels,tensor([1.]*8+[0.]*8)])

    def loss(z):
        return torch.nn.functional.binary_cross_entropy_with_logits(
            z[ids], labels, reduction="sum")

    z = tensor([0.]*8).requires_grad_()
    for _ in range(10):
        grad, = torch.autograd.grad(loss(z),z)
        hess = torch.autograd.functional.hessian(loss,z)
        if grad.abs().max().item() < 1e-14:
            break
        with torch.no_grad():
            z.sub_(torch.linalg.solve(hess,grad))
    else:
        raise ArithmeticError("Newton fit did not converge")
    p = z.detach().sigmoid()
    trials = torch.bincount(ids)
    error = check(p,[float(x) for pair in HEAD for x in pair])
    curvature = check(hess,torch.diag(trials*p*(1-p)))
    assert torch.linalg.eigvalsh(hess).min() > 0
    print(f"Eight logits: max errors in fit {error:.2e}, Hessian {curvature:.2e}")
    return p


def winner_checks(p):
    n = 4
    draws = torch.cartesian_prod(*([torch.arange(8)]*n))
    weights = tensor([Q["MOID".index(c[0])] * (3 if c[1]=="4" else 1)/4
                      for c in CODES])
    mass = weights[draws].prod(1)
    check(mass.sum(),1.)
    heads = p[torch.tensor([index(trace(c)) for c in CODES])]
    local = heads[:,:3]
    scores = {"orm":heads[:,3], "last":local[:,-1],
              "least":local.amin(1), "product":local.prod(1)}
    print(f"{len(draws)} ordered pools of {n} traces from SFT")
    print("rule          P(M)       P(M4)    max error in winner law")
    for name,s in scores.items():
        # argmax takes the first occurrence, including ties across different codes.
        pos = s[draws].argmax(dim=1, keepdim=True)
        winner = draws.gather(1,pos).flatten()
        probs = torch.bincount(winner, weights=mass, minlength=len(CODES))
        analytic = law(Q,name,n)
        error = check(probs,[analytic[c] for c in CODES])
        valid = probs @ tensor([outcome(trace(c)) for c in CODES])
        clean = probs @ tensor([all(steps(trace(c))) for c in CODES])
        check(clean, analytic["M4"])
        check(valid, analytic["M4"]+analytic["M3"])
        print(f"{name:8} {valid:.8f}  {clean:.8f}  {error:.2e}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    winner_checks(fit_checks())
