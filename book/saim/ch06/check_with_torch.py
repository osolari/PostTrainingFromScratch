"""Rebuild DPO from individual votes and differentiate in double precision."""
from pathlib import Path
import sys

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise SystemExit("This optional check requires PyTorch.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "01_main-chapter-code"))
from step_01_inverse import TRAIN, menu
from step_02_edges import edges
from step_03_margin import terms
from step_04_cache import caches, objective
from step_05_drift import MODELS, runs


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float64)


def check(actual, expected):
    expected = tensor(expected)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0.)
    return (actual.detach() - expected).abs().max().item()


def single_edge():
    # Fit the four individual outcomes of the M versus O comparison.
    labels = tensor([1., 1., 1., 0.])
    largest = 0.
    for beta in (.1, 1., 2.):
        for m in (-3., 0., 6.8):
            x = tensor(m).requires_grad_()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                beta*x.expand_as(labels), labels, reduction="sum")
            slope, = torch.autograd.grad(loss, x, create_graph=True)
            curvature, = torch.autograd.grad(slope, x)
            largest = max(largest, check(torch.stack((loss, slope, curvature)),
                                         terms(m, beta, 3, 1)))
    return largest


def observed_votes(tags):
    # Expand the original records, independently of the reader's grouping.
    votes = []
    for r in TRAIN:
        tag = tags.index(r.tag)
        i, j = (menu(r.tag).index(text) for text in (r.left, r.right))
        votes.extend([(tag, i, j)] * r.wins)
        votes.extend([(tag, j, i)] * r.losses)
    return torch.tensor(votes, dtype=torch.long).T


def log_policy(name, q, x):
    if name == "tree":
        m, o, i, d = q.unbind(1)
        root = torch.stack((m+d, o, i), 1)
        h, b, c = (root.log() + x[:3]).log_softmax(1).unbind(1)
        fork = (torch.stack((m, d), 1).log() + x[3:]).log_softmax(1)
        return torch.stack((h+fork[:, 0], b, c, h+fork[:, 1]), 1)
    if name == "tied":
        x = torch.stack((x[0], x[1], 0*x[0], 2*x[0]))
    return (q.log() + x).log_softmax(1)


def train(name, saved, rows, run):
    # One shared offset vector. Each audience has its own fixed base.
    policy, n = MODELS[name]
    tags = list(saved)
    q = tensor([saved[tag].q for tag in tags])
    t, w, l = observed_votes(tags)
    delta, history = run
    x = torch.zeros(n, dtype=torch.float64)
    value_error = gradient_error = path_error = 0.
    for k, loss, p in history:
        x = x.detach().requires_grad_()
        logp = log_policy(name, q, x)
        shift = logp - q.log()
        value = -torch.nn.functional.logsigmoid(shift[t, w]-shift[t, l]).mean()
        grad, = torch.autograd.grad(value, x)
        _, expected = objective(x.tolist(), saved, rows, policy=policy)
        value_error = max(value_error, check(value, loss))
        gradient_error = max(gradient_error, check(grad, expected))
        path_error = max(path_error, check(logp[tags.index("child")].exp(), p))
        if k < len(history)-1:
            x = x - grad
    return value_error, gradient_error, path_error, check(x, delta)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(f"Four votes, max loss, slope or curvature error {single_edge():.2e}")
    saved, rows = caches(), edges()
    for name, run in runs(saved, rows).items():
        loss, grad, prob, delta = train(name, saved, rows, run)
        print(f"{name:5}  256 steps  loss {loss:.2e}  gradient {grad:.2e}"
              f"  leaves {prob:.2e}  final parameters {delta:.2e}")
