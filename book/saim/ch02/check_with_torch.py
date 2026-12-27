"""Optional CPU audit of Chapter 2. All six reader programs use Python alone."""
from math import sqrt
from pathlib import Path
import sys

try:
    import torch
    from torch.nn.functional import cross_entropy
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise SystemExit("This optional check requires PyTorch.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "01_main-chapter-code"))
from step_01_dialogues import CHILD, STUDENT, SHORT, MULTI
from step_01_model import PLAIN, TECH, START, END, ROWS, VOCAB, pretrain
from step_02_masks import batch
from step_03_loss import objective
from step_04_train import train
from step_05_lora import adapt, merge


def table(weights):
    return torch.tensor([[weights[r][w] for w in VOCAB] for r in ROWS], dtype=torch.float64)


def compare(actual, expected):
    expected = torch.as_tensor(expected, dtype=actual.dtype)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    return (actual.detach() - expected).abs().max().item()


def tensors(rows, turns):
    # Hand-mark the assistant cues, then shift each answer including its stop.
    labels = torch.full((len(rows), len(rows[0])), -100, dtype=torch.long)
    prev = torch.zeros_like(labels)
    tags = torch.zeros_like(labels)
    for i, conversation in enumerate(turns):
        for cue, audience, answer in conversation:
            words = answer.split()
            for t, (u, v) in enumerate(zip([START] + words, words + [END]), cue):
                slot = rows[i][t]
                input_id = 20 if u == START else VOCAB.index(u)
                if (slot.input_id, slot.prev, slot.audience) != (input_id, u, audience):
                    raise AssertionError(f"Incorrect context at row {i}, position {t}")
                prev[i, t], tags[i, t] = ROWS.index(u), ROWS.index(audience)
                labels[i, t] = VOCAB.index(v)
    recorded = torch.tensor([[slot.label for slot in row] for row in rows])
    torch.testing.assert_close(labels, recorded)
    return prev, tags, labels


def loss(weights, data, reduction="token"):
    prev, tags, labels = data
    logits = weights[prev] + weights[tags]
    terms = cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
    lengths = (labels != -100).sum(dim=1)
    if reduction == "record":
        return (terms.sum(dim=1) / lengths).mean(), logits
    return terms.sum() / lengths.sum(), logits


def check_masks(include_multi=False):
    records = [CHILD, SHORT]
    turns = [[(4, "child", PLAIN)], [(4, "child", "Air spreads blue light")]]
    if include_multi:
        records.append(MULTI)
        turns.append([(4, "child", PLAIN), (14, "student", TECH)])
    rows = batch(*records)
    data = tensors(rows, turns)
    for reduction in ("token", "record"):
        weights = table(pretrain()).requires_grad_()
        value, logits = loss(weights, data, reduction)
        grad, dlogits = torch.autograd.grad(value, (weights, logits))
        if torch.count_nonzero(dlogits[data[2] == -100]):
            raise AssertionError("A masked logit received a direct gradient")
        expected, g = objective(pretrain(), rows, reduction=reduction)
        compare(value, expected)
        error = compare(grad, table(g))
        print(f"{len(rows)} records  {reduction:6}  loss {expected:.8f}"
              f"  max gradient error {error:.2e}")


def check_full(rows, data):
    full = table(pretrain()).requires_grad_()
    worst = 0.0
    for step in range(1, 5):
        dw, = torch.autograd.grad(loss(full, data)[0], full)
        with torch.no_grad():
            full.sub_(dw)
        expected = train(pretrain(), rows, steps=step, rate=1.0)
        worst = max(worst, compare(full, table(expected)))
    print(f"4 steps  full tuning        max weight error {worst:.2e}")


def check_adapter(rows, data, sign, scale):
    base = pretrain()
    frozen = table(base)
    assert torch.linalg.matrix_rank(frozen).item() == 14
    a = torch.zeros(len(ROWS), dtype=torch.float64)
    a[ROWS.index("child")], a[ROWS.index("student")] = 1 / sqrt(2), sign / sqrt(2)
    a.requires_grad_()
    b = torch.zeros(len(VOCAB), dtype=torch.float64, requires_grad=True)
    worst = 0.0
    for step in range(5):
        state = adapt(base, rows, steps=step, rate=1.0, sign=sign, scale=scale)
        compare(a, [state[0][r] for r in ROWS])
        compare(b, [state[1][w] for w in VOCAB])
        adapted = frozen + scale * torch.outer(a, b)
        merged = table(merge(base, state, scale=scale))
        assert torch.linalg.matrix_rank(merged).item() <= 15
        worst = max(worst, compare(adapted, merged))
        if step == 4:
            break
        # Differentiate through the factorization and step both factors at once.
        da, db = torch.autograd.grad(loss(adapted, data)[0], (a, b))
        with torch.no_grad():
            a.sub_(da)
            b.sub_(db)
    print(f"4 steps  sign {sign:+}  scale {scale}   max weight error {worst:.2e}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_masks()
    check_masks(include_multi=True)
    rows = batch(CHILD, STUDENT)
    data = tensors(rows, [[(4, "child", PLAIN)], [(4, "student", TECH)]])
    check_full(rows, data)
    for sign, scale in ((-1, 2), (1, 2), (-1, 1)):
        check_adapter(rows, data, sign, scale)
