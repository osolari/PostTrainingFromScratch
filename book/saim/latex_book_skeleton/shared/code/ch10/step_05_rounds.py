"""Exact expectations over the four replies, with frozen round targets."""
from math import fsum, isfinite, log
from step_01_records import Q, R
from step_03_judge import sigmoid
from step_04_fit import check_reference, tilt


H = tuple(.75*(i==0)+.25*q for i,q in enumerate(Q))


def judge(p,rho):
    if not isfinite(rho) or rho<0:
        raise ValueError("need a finite nonnegative coefficient")
    check_reference(p)
    return tuple(r+rho*(log(x)-log(q))
                 for r,x,q in zip(R,p,Q,strict=True))


def spin(p,h=H,scale=2.):
    check_reference(h,scale)
    check_reference(p)
    gap = [log(y)-log(x) for x,y in zip(p,h,strict=True)]
    return tilt(p,gap,scale)


def path(rule,steps=4):
    if rule not in ("fixed","self","spin"):
        raise ValueError("unknown rule")
    p = Q
    for t in range(steps+1):
        yield t,p
        if t<steps:
            p = spin(p) if rule=="spin" else tilt(p,judge(p,int(rule=="self")),2.)


def entropy(p):
    return -fsum(x*log(x) for x in p if x)


def gap(p,h=H):
    return log(p[3]/p[0])-log(h[3]/h[0])


if __name__ == "__main__":
    print("rule   t      M        D      H(p)    E[count]   Pj(D>M)")
    for rule in ("fixed","self","spin"):
        for t,p in path(rule):
            r = fsum(a*b for a,b in zip(p,R))
            j = judge(p,int(rule=="self"))
            vote = "-" if rule=="spin" else f"{sigmoid(j[3]-j[0]):.6f}"
            print(f"{rule:6} {t}  {p[0]:.6f} {p[3]:.6f} {entropy(p):.6f} "
                  f" {r:.6f}   {vote}")
    print("scale   log odds error D/M at steps 0 to 3")
    for scale in (2.,1.,.5,.4):
        p = Q
        errors = [gap(p)]
        for _ in range(3):
            p = spin(p,scale=scale)
            errors.append(gap(p))
        print(f"{scale:.1f}  ",*(f"{x:+.5f}" for x in errors))
