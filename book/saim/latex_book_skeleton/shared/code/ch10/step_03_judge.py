"""Keep the identity of a reply across two presentations."""
from math import exp, isfinite
from step_01_records import LABELS, PAIRS, R, canonical, judgments, training


def sigmoid(z):
    return 1/(1+exp(-z)) if z>=0 else exp(z)/(1+exp(z))


def conditional(a,b):
    if (not (a<=0 and b<=0) or a==b==-float("inf")
            or exp(a)+exp(b)>1+1e-12):
        raise ValueError("invalid token log probabilities")
    return sigmoid(a-b)


def swap(first,reverse):
    if not (isfinite(first) and isfinite(reverse)):
        raise ValueError("need finite log odds in both orders")
    d = first/2-reverse/2
    b = first/2+reverse/2
    mean = (sigmoid(first)+sigmoid(-reverse))/2
    return d,b,mean,sigmoid(d)


def labels(records=None):
    records = judgments() if records is None else tuple(records)
    check_ballots(records)
    scores = {}
    for batch,_,_ in records:
        for key,winner in batch.items():
            i,j = sorted(key,key=LABELS.index)
            credit = .5 if winner=="T" else float(winner==i)
            scores[i+j] = scores.get(i+j,0.)+credit
    return {k:(v+.5)/(len(records)+1) for k,v in scores.items()}


def check_ballots(records):
    if not records:
        raise ValueError("no ballots")
    for batch,_,_ in records:
        if len(batch)!=len(PAIRS) or set(map(canonical,batch))!=set(PAIRS):
            raise ValueError("each ballot must cover every edge once")
        if any(v not in (i,j,"T") for (i,j),v in batch.items()):
            raise ValueError("winner outside this comparison")


if __name__ == "__main__":
    print("coworker   P(A)     P(B)     other   P(A|A,B)")
    for tag,a,b in [("given",-.3,-1.5),("example",-1.,-.6)]:
        print(f"{tag:9} {exp(a):.6f} {exp(b):.6f} {1-exp(a)-exp(b):.6f} "
              f"{conditional(a,b):.6f}")
    print("edge   delta    bias     mean    pooled   AI")
    probs = labels()
    r = dict(zip(LABELS,R))
    for k in ("job",*PAIRS):
        if k=="job":
            row = swap(1.2,-.4)
        else:
            d = r[k[0]]-r[k[1]]
            row = swap(d+.4,-d+.4)
        print(f"{k:4}",*(f"{x:8.4f}" for x in row),f"{probs[k]:.4f}" if k in probs else "-")
    rows = training("child")
    print("authored child votes",sum(x.wins for x in rows),
          sum(x.losses for x in rows),sum(x.ties for x in rows))
