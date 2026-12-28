"""Measure projection error, missing mass and label alignment."""
from math import fsum, isfinite, log
from step_01_lineage import E, LABELS, S, T, U, kl, root, softmax, student, tilt, valid


def align(keys,values):
    if len(keys)!=len(set(keys)) or set(keys)!=set(LABELS):
        raise ValueError("different response events")
    table = dict(zip(keys,values,strict=True))
    return valid([table[k] for k in LABELS])


def soften(p,temp):
    if not isfinite(temp) or temp<=0 or min(valid(p))<=0:
        raise ValueError("positive temperature and masses required")
    peak = log(max(p))
    return softmax([(log(v)-peak)/temp for v in p])


def truncate(p,k):
    if type(k)!=int or not 1<=k<=4:
        raise ValueError("invalid coverage")
    keep = sorted(range(4),key=valid(p).__getitem__,reverse=True)[:k]
    mass = fsum(p[i] for i in keep)
    return mass,tuple(v/mass if i in keep else 0. for i,v in enumerate(p))


def average(u,e=E):
    m,o,i,d = u
    return ((1-e)*m+e*d,o,i)


def control(s,reward,beta=1.):
    e = s[3]/root(s)[0]
    x = tilt(root(s),average(reward,e),beta)
    return student(x,e)


def chain(p,q):
    a,b = root(p)[0],root(q)[0]
    if not a or not b:
        return kl(p,q)  # One conditional law is undefined.
    cond = kl((p[0]/a,p[3]/a),(q[0]/b,q[3]/b))
    return kl(root(p),root(q))+a*cond


if __name__ == "__main__":
    print("temp  k    retained    target M   tied M    tied D")
    for temp in (.5,1.,2.):
        for k in (1,2,4):
            mass,t = truncate(soften(T,temp),k)
            p = student(root(t))
            print(f"{temp:3.1f}   {k}    {mass:.6f}    {t[0]:.6f}  {p[0]:.6f}  {p[3]:.6f}")
    print("projection   M         D       KL(T|p)   KL(p|T)")
    for name,p in (("forward",student(root(T))),("reverse",control(S,U))):
        print(f"{name:9} {p[0]:.7f} {p[3]:.7f} {kl(T,p):.7f} {kl(p,T):.7f}")
    print(f"chain {chain(T,S):.8f}   direct {kl(T,S):.8f}")
    permuted = T[3:]+T[:3]
    print("unaligned M",round(permuted[0],6),"aligned",round(align("DMOI",permuted)[0],6))
