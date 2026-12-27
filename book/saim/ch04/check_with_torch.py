"""Optional CPU audit of the two parameterizations and KL optimum."""
from pathlib import Path
import sys

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise SystemExit("This optional check requires PyTorch.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "01_main-chapter-code"))
from step_01_tree import TAGS, frozen, inputs, logits, menu, parent
from step_01_model import END, ROWS, START, VOCAB
from step_02_scores import reinforce, table_gradient
from step_03_values import exact
from step_05_gibbs import gibbs, objective


def tensor(data):
    return torch.as_tensor(data, dtype=torch.float64)


def compare(actual, expected):
    expected = tensor(expected)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    return (actual.detach() - expected).abs().max().item()


def table(model):
    return tensor([[model[row][word] for word in VOCAB] for row in ROWS])


def check_table(tag, model, mass, q, r):
    weights = table(model).requires_grad_()
    logp = (weights + weights[ROWS.index(tag)]).log_softmax(dim=1)
    paths = []
    for reply in menu(tag):
        words = reply.split()
        rows = [ROWS.index(prev) for prev in [START] + words]
        cols = [VOCAB.index(token) for token in words + [END]]
        paths.append(logp[rows, cols].sum())
    # Keep the conditioning normalizer in the differentiation graph.
    raw = torch.stack(paths).exp()
    compare(raw.sum(), mass)
    policy = raw / raw.sum()
    compare(policy, q)
    grad, = torch.autograd.grad(policy @ tensor(r), weights)
    return compare(grad, table(table_gradient(model, tag, q, r)))


def tree(z):
    h, o, i = z[:3].softmax(dim=0)
    m, d = z[3:].softmax(dim=0)
    return torch.stack([h*m, o, i, h*d])


def check_tree(q, r):
    z = tensor(logits(q)).requires_grad_()
    p = tree(z)
    compare(p, q)
    grad, = torch.autograd.grad(p @ tensor(r), z)
    return max(compare(grad, reinforce(q, r)), compare(grad, exact(q, r)))


def check_gap(q, r, beta):
    # Move off the reference so the KL derivative is visible.
    z = (tensor(logits(q)) + tensor([.2, -.4, .5, -.3, .7])).requires_grad_()
    p = tree(z)
    reward, logq = tensor(r), tensor(q).log()
    adjusted = reward - beta * (p.log() - logq)
    value = p @ adjusted
    compare(value, objective(p.tolist(), q, r, beta))
    grad, = torch.autograd.grad(value, z)
    grad_error = compare(grad, exact(p.tolist(), adjusted.tolist()))

    target = tensor(gibbs(q, r, beta))
    optimum = beta * torch.logsumexp(logq + reward/beta, dim=0)
    gap = beta * (p @ (p.log() - target.log()))
    gap_error = compare(optimum - value, gap.detach())
    z_star = tensor(logits(target.tolist())).requires_grad_()
    star = tree(z_star)
    maximum = star @ (reward - beta * (star.log() - logq))
    compare(maximum, optimum)
    slope, = torch.autograd.grad(maximum, z_star)
    return max(grad_error, gap_error, compare(slope, [0.] * 5))


if __name__ == "__main__":
    torch.set_num_threads(1)
    model, w = parent(), frozen()
    for tag in TAGS:
        mass, q, r = inputs(model, w, tag)
        full = check_table(tag, model, mass, q, r)
        free = check_tree(q, r)
        control = max(check_gap(q, r, beta) for beta in (.5, 1., 2.))
        print(f"{tag:7}  max error   288 weights {full:.2e}"
              f"   5 logits {free:.2e}   KL checks {control:.2e}")
