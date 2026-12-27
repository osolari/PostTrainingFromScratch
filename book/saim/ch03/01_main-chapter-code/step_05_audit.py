"""Held-out constructed comparisons. No labels come from the scorer."""
from step_01_votes import Pair, TAGS, TRAIN, menu
from step_02_choices import sigmoid, softplus
from step_03_head import features, reward
from step_04_reverse import frozen


def audit_rows(kind):
    rows = []
    for tag in TAGS:
        m, o, i, d = menu(tag)
        rows.append({
            "again": Pair("again", tag, m, o, 3, 2, 1),
            "recall": Pair("recall", tag, m, i, 0, 4, 0),
            "echo": Pair("again", tag, d, m, 0, 4, 0)
        }[kind])
    return rows


def metrics(w, rows):
    total = ties = 0
    hits = pred = wins = brier = nll = 0.
    for r in rows:
        d = reward(w, r.tag, r.left) - reward(w, r.tag, r.right)
        p = sigmoid(d)
        a, b = r.wins, r.losses
        ties += r.ties
        total += a + b
        hits += a if d > 0 else b if d < 0 else (a+b)/2
        pred += (a+b)*p
        wins += a
        brier += a*(1-p)**2 + b*p**2
        nll += a*softplus(-d) + b*softplus(d)
    if not total:
        raise ValueError("no decisive votes")
    return (total, ties, hits/total, pred/total, wins/total,
            brier/total, nll/total)


def guarded(w, tag, text):
    extra = max(0, features(tag, text)[0] - 1)
    return reward(w, tag, text) - 2*w[0]*extra


if __name__ == "__main__":
    w = frozen()
    print("set       n ties   acc  pred  left Brier   NLL")
    for kind in ("train", "again", "recall", "echo"):
        rows = TRAIN if kind == "train" else audit_rows(kind)
        n, t, *values = metrics(w, rows)
        print(f"{kind:7} {n:3} {t:3}", *(f"{x:5.3f}" for x in values))
    m, _, _, d = menu("child")
    print(f"{'child reply':36} count guard")
    for text in (m, m+" around", d, "Air Air blue light around"):
        print(f"{text:36} {reward(w, 'child', text):.3f}"
              f" {guarded(w, 'child', text):.3f}")
