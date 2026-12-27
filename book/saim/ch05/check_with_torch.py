"""Check PPO ascent in double precision, both at collection and after reuse."""
from pathlib import Path
import sys

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise SystemExit("This optional check requires PyTorch.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "01_main-chapter-code"))
from step_01_roles import TAGS, game, logits
from step_02_rollouts import record
from step_03_returns import oracle, prepare
from step_04_clip import loss


def tensor(data):
    return torch.as_tensor(data, dtype=torch.float64)


def compare(actual, expected):
    expected = tensor(expected)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0.)
    return (actual.detach() - expected).abs().max().item()


def log_leaves(z):
    h, o, i = z[:3].log_softmax(0)
    m, d = z[3:].log_softmax(0)
    return torch.stack([h+m, o, i, h+d])


def at_collection(task, b, lam):
    # Differentiate the true four-leaf objective including its KL term.
    z = tensor(logits(b)).requires_grad_()
    logp = log_leaves(z)
    objective = logp.exp() @ (tensor(task.r) - logp + tensor(task.q).log())
    grad, = torch.autograd.grad(objective, z)
    # The expectation of the first PPO gradient uses the old draw weights.
    v = oracle(task, b)
    rows = [prepare(task, record(task, b, v, j), lam) for j in range(4)]
    steps = [loss(z.tolist(), v, [sample]) for sample in rows]
    return compare(grad, tensor(b) @ tensor([s.actor for s in steps]))


def after_reuse(task, p):
    # Reuse old records. The current policy, critic and reference all differ.
    b = (.5, .25, .15, .10)
    old_v = (1.2, 1.7)
    batch = [prepare(task, record(task, b, old_v, j), .95)
             for j in (3, 0, 1, 0, 2)]
    z = tensor(logits(p)).requires_grad_()
    v = tensor([1.4, 1.65]).requires_grad_()
    eps, entropy, replay = .2, .03, .1
    logs = (z[:3].log_softmax(0), z[3:].log_softmax(0))
    # Each tuple lists the choices made at the two possible decision states.
    choices = ((0, 0), (1,), (2,), (0, 1))
    total = 0.
    for sample in batch:
        for t, a in enumerate(choices[sample.row.leaf]):
            logp = logs[t]
            ratio = (logp[a] - sample.row.old[t]).exp()
            adv = sample.adv[t]
            clipped = ratio.clamp(1-eps, 1+eps)
            total = total + torch.minimum(ratio*adv, clipped*adv)
            total = total - .5*(v[t] - sample.targets[t])**2
            total = total - entropy*(logp.exp() @ logp)
    objective = total/len(batch) + replay*log_leaves(z)[:3].mean()
    actor, critic = torch.autograd.grad(objective, (z, v))
    step = loss(z.tolist(), v.tolist(), batch, eps, entropy, replay)
    return (compare(objective, step.objective), compare(actor, step.actor),
            compare(critic, step.critic))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for tag in TAGS:
        for rule in ("count", "guard"):
            task = game(tag, rule)
            error = max(at_collection(task, b, lam)
                        for b in (task.q, (.5, .25, .15, .1), task.star)
                        for lam in (0., .95, 1.))
            moved = [after_reuse(task, p) for p in
                     ((.25, .50, .07, .18), (.72, .09, .13, .06))]
            obj, actor, critic = map(max, zip(*moved))
            print(f"{tag:7} {rule:5}   first gradient {error:.2e}"
                  f"   reuse objective {obj:.2e}  actor {actor:.2e}"
                  f"  critic {critic:.2e}")
