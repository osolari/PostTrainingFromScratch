"""Check the initial GRPO signal and replay the first block on CPU in float64."""
from pathlib import Path
from random import Random
import sys

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise SystemExit("This optional check requires PyTorch.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "01_main-chapter-code"))
from step_01_contract import game
from step_03_bonus import payments
from step_04_signal import initial
from step_04_grpo import group, grpo
from step_05_protocol import train


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64, device="cpu")


def check(actual, expected):
    target = tensor(expected)
    torch.testing.assert_close(actual, target, atol=1e-12, rtol=0.)
    return (actual.detach()-target).abs().max().item()


def start(q):
    m, o, i, d = q
    h = m+d
    return tensor([h, o, i, m/h, d/h]).log().requires_grad_()


def log_probs(z):
    # Only the root and the fork can vary. Forced tokens still count in T.
    h, o, i = z[:3].log_softmax(0)
    m, d = z[3:].log_softmax(0)
    zero = z.new_zeros(())
    return torch.stack((torch.stack((h, o, i, h)),
                        torch.stack((m, zero, zero, d))), dim=1)


T = tensor([6, 6, 6, 7])  # M, O, I, D including the stop


def standardize(r):
    # Shift before centering to preserve small bonuses and exact ties.
    x = r - r[:, :1]
    x = x - x.mean(1, keepdim=True)
    sd = x.square().mean(1, keepdim=True).sqrt()
    ties = (sd == 0)
    return x / sd.masked_fill(ties, 1.), ties[:, 0]


def expectation(task, r, ids, mass):
    # At b = p = q, clipping is inactive and the KL derivative vanishes.
    # Freeze the law of the sampled groups and differentiate only log p.
    z = start(task.q)
    logp = log_probs(z).sum(1)
    a, ties = standardize(r[ids])
    # Aggregate by leaf before backpropagating through the two softmaxes.
    weights = torch.stack([mass @ (a*(ids == j)).mean(1) for j in range(4)])
    gain = weights @ (logp / T)
    grad, = torch.autograd.grad(gain, z)
    prob, mean = initial(task, task.r)
    return check(mass[ties].sum(), prob), check(grad, mean)


def minibatch(z, old, ids, a):
    # In the first block both the behavior and reference equal q.
    u = (old-log_probs(z))[ids]
    ratio = (-u).exp()
    raw = ratio*a[:, None]
    clipped = ratio.clamp(.8, 1.2)*a[:, None]
    gain = torch.minimum(raw, clipped) - (u.expm1()-u)
    grad, = torch.autograd.grad((gain.sum(1)/T[ids]).mean(), z)
    return grad, (raw > clipped).sum().item()


def bonus_probe(task):
    ids = torch.tensor([0]*7+[3])
    z = start(task.q)
    old = log_probs(z).detach()
    worst = 0.
    for w in (0., .0001, .1):
        r = tensor([1+w, w, w, 1])
        t = task._replace(r=tuple(r.tolist()))
        a, ties = standardize(r[ids][None, :])
        assert ties.item() == (w == 0.)
        grad, _ = minibatch(z, old, ids, a[0])
        batch = group(t, ids.tolist())
        _, g, _ = grpo(t, task.q, task.q, batch)
        worst = max(worst, check(grad, g))
    return worst


def replay(base, name, task, r, seed):
    row = next(train(base, name, seed, blocks=1))
    rng = Random(f"ppo:{seed}:0:draw")
    draws = rng.choices(range(4), weights=task.q, k=32)
    assert row["draws"] == "".join("MOID"[j] for j in draws)
    ids = torch.tensor(draws)
    a, ties = standardize(r[ids].reshape(4, 8))
    assert row["ties"] == ties.sum().item()
    batch = [item for i in range(0, 32, 8)
             for item in group(task, draws[i:i+8])]
    check(a.flatten(), [item.advantage for item in batch])
    z = start(task.q)
    old = log_probs(z).detach()
    shuffle = Random(f"ppo:{seed}:0:order")
    order = list(range(32))
    errors = []
    flats = caps = 0
    for _ in range(4):
        shuffle.shuffle(order)
        for i in range(0, 32, 8):
            js = order[i:i+8]
            grad, flat = minibatch(z, old, ids[js], a.flatten()[js])
            p = log_probs(z).sum(1).exp().tolist()
            _, g, f = grpo(task, task.q, p, [batch[j] for j in js])
            errors.append(check(grad, g))
            assert flat == f
            flats += flat
            norm = grad.norm().item()
            caps += int(norm > .5)
            with torch.no_grad():
                z.add_(grad, alpha=.25*.5/max(norm, .5))
    assert (row["steps"], row["flat"], row["caps"]) == (len(errors), flats, caps)
    final = log_probs(z).sum(1).exp()
    return max(errors), check(final, [row[k] for k in "MOID"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    base = game()
    check(T, [len(path) for path in base.tokens])
    expected = dict(count=tensor([6, 2, 1, 36]).log(),
                    strict=tensor([1, 0, 0, 0]), loose=tensor([1, 0, 0, 1]),
                    length=tensor([1, 1, 1, 0]), bonus=tensor([1.1, .1, .1, 1]))
    actual = payments(base)
    assert actual.keys() == expected.keys()
    ids = torch.cartesian_prod(*([torch.arange(4)]*8))
    mass = tensor(base.q)[ids].prod(1)
    check(mass.sum(), 1.)
    print(f"{len(ids)} ordered groups. First block at seeds 0 and 4.")
    print("Maximum absolute errors")
    print("source      tie       mean g     step g     policy")
    for name, r in expected.items():
        check(r, actual[name])
        task = base._replace(r=actual[name])
        tie, mean = expectation(task, r, ids, mass)
        # Seed 4 includes a D, while seed 0 gives four length ties.
        runs = [replay(base, name, task, r, seed) for seed in (0, 4)]
        step, policy = map(max, zip(*runs))
        print(f"{name:8} {tie:9.2e}  {mean:9.2e}  {step:9.2e}  {policy:9.2e}")
    print(f"Seven M and one D, bonus probe gradient error {bonus_probe(base):.2e}")
