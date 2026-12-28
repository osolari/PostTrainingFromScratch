"""Keep the forced tokens and stop. Test one mistaken prefix value."""
from math import isfinite, sqrt
from step_01_tree import TAGS, frozen, inputs, parent, paths
from step_02_scores import average, scores
from step_03_values import error, exact, values


def gae(rewards, critic, lam, gamma=1.):
    if not (0 <= lam <= 1 and 0 <= gamma <= 1):
        raise ValueError("invalid trace decay or discount")
    if len(critic) != len(rewards)+1 or critic[-1] != 0:
        raise ValueError("need one final zero at a true terminal")
    if not all(map(isfinite, rewards)) or not all(map(isfinite, critic)):
        raise ValueError("nonfinite payment or prediction")
    out = [0.] * len(rewards)
    tail = 0.
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma*critic[t+1] - critic[t]
        tail = delta + gamma*lam*tail
        out[t] = tail
    return tuple(out)


def trajectory(p, r, tag, j, alias=False):
    tokens = paths(tag)[j]
    n = len(tokens)
    v, vh, _, _ = values(p, r)
    critic = [v] + [r[j]]*(n-1) + [0.]
    if j in (0, 3):
        critic[1] = vh
    if alias and j == 3:
        critic[2] = vh  # After H H, pretend we have seen only H.
    return [0.]*(n-1) + [r[j]], critic


def experiment(p, r, tag, lam, alias):
    rows = []
    for j, s in enumerate(scores(p)):
        rewards, critic = trajectory(p, r, tag, j, alias)
        a = gae(rewards, critic, lam)
        rows.append(tuple(a[0]*u for u in s[:3]) +
                    tuple(a[1]*u for u in s[3:]))
    return rows


if __name__ == "__main__":
    tag = TAGS[0]
    _, p, r = inputs(parent(), frozen(), tag)
    g = exact(p, r)
    for alias in (False, True):
        print("aliased" if alias else "exact")
        print("lambda    E[g_D]    bias norm     trace")
        for lam in (0., .5, 1.):
            rows = experiment(p, r, tag, lam, alias)
            mean = average(p, rows)
            bias = sqrt(error([1.], [mean], g))
            var = error(p, rows, mean)
            print(f"{lam:5.2f} {mean[4]:11.6f}"
                  f" {bias:11.6f} {var:12.6f}")
