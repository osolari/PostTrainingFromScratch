"""Optional CPU check of Chapter 1 with PyTorch autograd and one SGD step."""
from pathlib import Path
import sys

try:
    import torch
    from torch.nn.functional import cross_entropy
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise SystemExit("This optional check requires PyTorch. The six chapter programs use Python alone.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "01_main-chapter-code"))
from step_01_model import ROWS, VOCAB, START, END, pretrain
from step_02_score import score
from step_03_records import DEMO, REVERSE
from step_04_gradient import gradient
from step_06_update import train


def tensor(table):
    return torch.tensor([[table[r][v] for v in VOCAB] for r in ROWS], dtype=torch.float64)


def check(batch):
    base = pretrain()
    weights = tensor(base).requires_grad_()
    # Both replies have five words. Include the stop prediction in column six.
    tags = [ROWS.index(tag) for tag, _ in batch]
    replies = [text.split() for _, text in batch]
    prev = [[ROWS.index(u) for u in [START] + words] for words in replies]
    target = [[VOCAB.index(v) for v in words + [END]] for words in replies]
    logits = weights[torch.tensor(prev)] + weights[tags, None, :]  # [batch, time, token]
    losses = cross_entropy(logits.transpose(1, 2), torch.tensor(target), reduction="none")
    totals = losses.sum(dim=1)
    totals.mean().backward()

    expected_loss = torch.tensor([-score(base, *item) for item in batch], dtype=torch.float64)
    expected_grad = torch.stack([tensor(gradient(base, *item)) for item in batch]).mean(dim=0)
    expected_step = tensor(train(base, batch, rate=1.0))
    updated = weights.detach() - weights.grad
    for actual, expected in [(totals, expected_loss), (weights.grad, expected_grad), (updated, expected_step)]:
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    print(f"batch={len(batch)}  targets={losses.numel()}  parameters={weights.numel()}"
          f"   max gradient error {(weights.grad - expected_grad).abs().max().item():.2e}"
          f"   max update error {(updated - expected_step).abs().max().item():.2e}")


if __name__ == "__main__":
    check([DEMO])
    check([DEMO, REVERSE[:2]])
