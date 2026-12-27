"""Check frozen group gradients in float64 on a CPU, including forced tokens."""
from pathlib import Path
import sys

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise SystemExit("This optional check requires PyTorch.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "01_main-chapter-code"))
from step_01_sequences import first, game, logits, shaped
from step_02_anchors import anchors, trace
from step_03_rloo import histograms, loo, moments, rloo
from step_04_grpo import group, grpo
from step_05_radii import binary, slope


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64, device="cpu")


def check(actual, expected):
    target = tensor(expected)
    torch.testing.assert_close(actual, target, atol=1e-12, rtol=0.)
    return (actual.detach()-target).abs().max().item()


def token_logs(z):
    # Rows M, O, I, D. Forced actions and padding have log probability zero.
    h, o, i = z[:3].log_softmax(0)
    m, d = z[3:].log_softmax(0)
    zero = z.new_zeros(())
    root = torch.stack((h, o, i, h))
    fork = torch.stack((m, zero, zero, d))
    return torch.nn.functional.pad(torch.stack((root, fork), 1), (0, 5))


def others(r):
    # Explicitly exclude each diagonal entry, preserving duplicate draws.
    n = r.shape[-1]
    return r - r @ (1-torch.eye(n, dtype=r.dtype))/(n-1)


def on_policy(task, b, groups):
    z = tensor(logits(b)).requires_grad_()
    logp = token_logs(z).sum(1)
    f = tensor(task.r) - logp + tensor(task.q).log()
    returns = shaped(task, b)
    check(f, returns)
    worst = 0.
    for ids in groups:
        values = f.detach()[list(ids)]
        a = others(values)
        check(a, loo([returns[i] for i in ids]))
        # The frozen log-likelihood surrogate equals a sum of pair contrasts.
        lp = logp[list(ids)]
        gain = (a*lp).mean()
        i, j = torch.triu_indices(len(ids), len(ids), offset=1)
        pairs = (values[i]-values[j])*(lp[i]-lp[j])
        check(gain, pairs.mean()/2)
        grad, = torch.autograd.grad(gain, z, retain_graph=True)
        worst = max(worst, check(grad, rloo(task, b, ids)))
    exact, = torch.autograd.grad(logp.exp() @ f, z)
    return worst, exact


def expectation(task, b, exact):
    # All 4^8 ordered draws, independent of the chapter's histogram weights.
    ids = torch.cartesian_prod(*([torch.arange(4)]*8))
    w = tensor(b)[ids].prod(1)
    f = tensor(task.r) - (tensor(b)/tensor(task.q)).log()
    s = torch.autograd.functional.jacobian(
        lambda z: token_logs(z).sum(1), tensor(logits(b)))
    g = (others(f[ids]).unsqueeze(2)*s[ids]).mean(1)
    mean = w @ g
    variance = w @ (g-mean).square().sum(1)
    returns = shaped(task, b)
    for c in anchors(b, returns).values():
        centered = (f-c)[:, None]*s - exact
        check(tensor(b) @ centered.square().sum(1)/8, trace(b, returns, c, 8))
    mu, tr = moments((p, rloo(task, b, batch))
                     for p, batch in histograms(b, 8))
    return max(check(mean, exact), check(mean, mu), check(variance, tr))


def frozen(task, b, p, ids, beta, divide):
    z = tensor(logits(p)).requires_grad_()
    rows = list(ids)
    now = token_logs(z)[rows]
    old = token_logs(tensor(logits(b)))[rows]
    ref = token_logs(tensor(logits(task.q)))[rows]
    n = torch.tensor([len(task.tokens[j]) for j in ids])
    mask = torch.arange(7) < n[:, None]
    r = tensor(task.r)[rows]
    a = (r-r.mean())/r.std(unbiased=False) if r.min() != r.max() else r*0
    ratio = (now-old).exp()
    raw = ratio*a[:, None]
    clipped = ratio.clamp(.8, 1.2)*a[:, None]
    u = ref-now
    terms = torch.minimum(raw, clipped) - beta*(u.exp()-1-u)
    sums = (terms*mask).sum(1)
    value = (sums/n if divide else sums).mean()
    grad, = torch.autograd.grad(value, z)
    v, g, flat = grpo(task, b, p, group(task, ids), beta=beta, divide=divide)
    assert flat == ((raw > clipped) & mask).sum().item()
    return check(value, v), check(grad, g), flat


def radii():
    ids = torch.cartesian_prod(*([torch.arange(2)]*8))
    r = tensor(ids)
    centered = r-r.mean(1, keepdim=True)
    sd = r.std(1, unbiased=False, keepdim=True)
    a = centered/torch.where(sd == 0, 1., sd)
    for k in range(9):
        row = 256 - 2**(8-k)  # k leading ones, then zeros
        l, z = binary(8, k)
        check(others(r[row]), l)
        check(a[row], z)
    for p in (.01, .1, .5, .75, .99):
        w = tensor([1-p, p])[ids].prod(1)
        check(w @ (others(r)*(r-p)).mean(1), p*(1-p))
        check(w @ (a*(r-p)).mean(1), slope(p, 8))


if __name__ == "__main__":
    torch.set_num_threads(1)
    radii()
    print("Checked all 256 binary groups and five success probabilities.")
    for tag in ("child", "student"):
        task = game(tag)
        policies = (task.q, (.32, .45, .11, .12), task.star)
        groups = (first(task), (0, 1, 2, 3)*2, (0,)*8)
        errors, tests = [], []
        for b in policies:
            error, exact = on_policy(task, b, groups)
            errors.extend((error, expectation(task, b, exact)))
            for ids in groups:
                for p in policies:
                    for beta, divide in ((0., True), (1., True), (1., False)):
                        tests.append(frozen(task, b, p, ids, beta, divide))
        value, gradient, flat = map(max, zip(*tests))
        assert flat > 0
        print(f"{tag:7} RLOO gradient and moments {max(errors):.2e}"
              f"  GRPO value {value:.2e}  gradient {gradient:.2e}")
