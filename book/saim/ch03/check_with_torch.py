"""Optional CPU audit of the Chapter 3 likelihood, curvature and Newton fit."""
from math import log
from pathlib import Path
import sys

try:
    import torch
    from torch.nn.functional import softplus
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise SystemExit("This optional check requires PyTorch.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "01_main-chapter-code"))
from step_01_votes import TRAIN
from step_03_head import fit, objective


def compare(actual, expected):
    expected = torch.as_tensor(expected, dtype=torch.float64)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    return (actual.detach() - expected).abs().max().item()


def check():
    # Rebuild individual winner-minus-loser rows from the printed vote counts.
    # In audience-relative coordinates the two readers give the same design.
    one_reader = ([(1, -1)] * 3 + [(-1, 1)] +
                  [(1, 0)] * 6 + [(-1, 0)] +
                  [(0, 1)] * 2 + [(0, -1)])
    design = torch.tensor(2 * one_reader, dtype=torch.float64)

    def loss(w):
        return softplus(-(design @ w)).mean()

    w = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    worst = weight_error = 0.0
    for step in range(7):
        weight_error = max(weight_error, compare(w, fit(steps=step)))
        value = loss(w)
        grad, = torch.autograd.grad(value, w)
        hessian = torch.autograd.functional.hessian(loss, w)
        expected, g, h = objective(w.tolist(), TRAIN)
        worst = max(worst, compare(value, expected), compare(grad, g), compare(hessian, h))
        if step < 6:
            with torch.no_grad():
                w.sub_(torch.linalg.solve(hessian, grad))
    print(f"{len(design)} decisions  max loss, gradient or Hessian error {worst:.2e}")
    print(f"6 Newton steps  max weight error {weight_error:.2e}")
    print(f"Exact log odds  max weight error {compare(w, [log(6), log(2)]):.2e}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
