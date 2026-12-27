"""Verify both projections and every root-logit update on CPU in float64."""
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
from step_01_lineage import S, T, U, root, student
from step_03_distill import control
from step_06_train import ARMS, ROUNDS, SEEDS, extend, fresh


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float64, device="cpu")


def check(actual, expected):
    target = tensor(expected)
    torch.testing.assert_close(actual, target, atol=1e-12, rtol=0.)
    return (actual.detach()-target).abs().max().item()


s,u = tensor(S),tensor(U)
e = S[3]/(S[0]+S[3])
# A root distribution times this fixed matrix gives probabilities on M,O,I,D.
decoder = tensor([[1-e,0,0,e],[0,1,0,0],[0,0,1,0]])


def kl(p,q):
    return p @ (p.log()-q.log())


def projections(beta):
    t = (s.log()+u/beta).softmax(0)
    if beta==1:
        check(t,T)
    # Differentiate in two free masses, eliminating the sum constraint.
    # These losses are convex in the masses, unlike general logit objectives.
    def policy(w):
        return torch.cat((w,(1-w.sum()).view(1))) @ decoder

    def stationary(loss,p):
        w = tensor([p[0]+p[3],p[1]]).requires_grad_()
        check(policy(w),p)
        g, = torch.autograd.grad(loss(w),w)
        h = torch.autograd.functional.hessian(loss,w)
        torch.linalg.cholesky(h)
        return check(g,[0.,0.])

    forward = stationary(lambda w: kl(t,policy(w)),student(root(t.tolist())))
    reverse = stationary(lambda w: kl(policy(w),t),control(S,U,beta))
    print(f"beta {beta:.1f}   forward gradient {forward:.2e}   reverse gradient {reverse:.2e}")


def exact_policy_gradient():
    z = tensor([.4,-.6,.2]).requires_grad_()
    p = z.softmax(0) @ decoder
    exact, = torch.autograd.grad(p@u-kl(p,s),z)
    # Sum all 16 ordered pairs. Freeze both the sampling law and returns
    # when differentiating the leave-one-out surrogate.
    q = p.detach()
    rewards = u-(q/s).log()
    gap = rewards[:,None]-rewards[None,:]
    lp = (z.softmax(0) @ decoder).log()
    score = (lp[:,None]-lp[None,:])/2
    mean, = torch.autograd.grad((torch.outer(q,q)*gap*score).sum(),z)
    print(f"expected leave-one-out gradient error {check(mean,exact):.2e}")


def replay():
    # Reuse the sampled replies. Compute each gradient independently from
    # complete-reply log probabilities, without merging teacher or sample bins.
    x0 = tensor([S[0]+S[3],S[1],S[2]])
    state = {(a,i):x0 for a in ARMS for i in SEEDS}
    errors = {a:[] for a in ARMS}
    for _,arm,i,draws,kept,x in extend(fresh(),ROUNDS)["history"]:
        z = state[arm,i].log().requires_grad_()
        lp = (z.softmax(0) @ decoder).log()
        ids = torch.tensor(["MOID".index(y) for y in draws],dtype=torch.long)
        if arm=="rl":
            r = (u+s.log()-lp.detach())[ids]
            # Each row averages only the other draws, including duplicates.
            baseline = (r.sum()-r)/(len(r)-1)
            objective = ((r-baseline)*lp[ids]).mean()
        elif arm=="soft":
            objective = tensor(T) @ lp
        else:
            if arm=="filter":
                pools = ids.reshape(-1,4)
                best = u[pools].argmax(1,keepdim=True)
                ids = pools.gather(1,best).flatten()
            if "".join("MOID"[j] for j in ids.tolist())!=kept:
                raise AssertionError("training targets changed")
            objective = lp[ids].mean()
        g, = torch.autograd.grad(objective,z)
        nxt = (z.detach()+g).softmax(0)
        errors[arm].append(check(nxt,x))
        state[arm,i] = nxt
    for a,values in errors.items():
        if len(values)!=len(SEEDS)*ROUNDS:
            raise AssertionError("incomplete update history")
        print(f"{a:6} {len(values)} updates   max probability error {max(values):.2e}")


if __name__=="__main__":
    torch.set_num_threads(1)
    for scale in (.5,1.,2.):
        projections(scale)
    exact_policy_gradient()
    replay()
