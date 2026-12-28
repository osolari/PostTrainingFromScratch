"""Independent calculations from stored inputs for Chapters 10 through 12."""
from collections import Counter, defaultdict
import csv
from itertools import combinations, product
import json
from math import ceil, comb, exp, fsum, log, log1p, prod, sqrt
from pathlib import Path
from statistics import fmean, stdev
import unittest


REF = Path(__file__).resolve().parents[1] / "book/saim/reference"
SUITE = json.loads((REF / "ch12/suite.json").read_text())
LABELS = "MOID"
REPLIES = [SUITE["menu"][y].split() for y in LABELS]
R = (log(6), log(2), 0, log(36))


def records(path):
    with (REF / path).open(newline="") as f:
        yield from csv.DictReader(f)


def normalized(weights):
    w = list(weights)
    return [v / fsum(w) for v in w]


def divergence(p, q):
    return fsum(a * log(a/b) for a, b in zip(p, q) if a)


def leaves(row):
    return [float(row[k]) for k in LABELS]


def transitions(words):
    return zip(["<start>", *words], [*words, "<end>"])


def next_word(model, tag, prev):
    return normalized(exp(a + b) for a, b in zip(model[prev], model[tag]))


def menu(model, tag):
    return [prod(next_word(model, tag, i)[VOCAB.index(j)] for i, j in transitions(words))
            for words in REPLIES]


def updated(counts):
    # Rebuild the gradient from sufficient statistics for all 288 parameters.
    table = defaultdict(Counter)
    for n, words in zip(counts, REPLIES):
        for prev, word in transitions(words):
            table[prev][word] += n
    n = sum(sum(row.values()) for row in table.values())
    model = {k: v.copy() for k, v in BASE.items()}
    for prev, row in table.items():
        for j, q in enumerate(next_word(BASE, "child", prev)):
            delta = (row[VOCAB[j]] - q * sum(row.values())) / n
            model[prev][j] += delta
            model["child"][j] += delta
    return model


def strengths(freq):
    # Solve the likelihood equations in strengths, independent of logit descent.
    wins = Counter()
    for (i, j), n in freq.items():
        wins[i] += n * (5 if "MDOI".index(LABELS[i]) < "MDOI".index(LABELS[j]) else 1) / 6
        wins[j] += n * (5 if "MDOI".index(LABELS[j]) < "MDOI".index(LABELS[i]) else 1) / 6
    x = [1.] * 4
    for _ in range(200):
        rate = Counter()
        for (i, j), n in freq.items():
            rate[i] += n / (x[i] + x[j])
            rate[j] += n / (x[i] + x[j])
        x = normalized(wins[i] / rate[i] for i in range(4))
    return x


def paths(p, k):
    for indices in product(range(len(p)), repeat=k):
        yield indices, prod(p[i] for i in indices)


def root(p):
    return [p[0] + p[3], p[1], p[2]]


def split(w, e):
    return [(1-e)*w[0], w[1], w[2], e*w[0]]


def slope(func, x, step=1e-5):
    return (func(x + step) - func(x - step)) / (2 * step)


PARENT = json.loads((REF / "ch02/sft_parent.json").read_text())
VOCAB = PARENT["tokens"]
BASE = dict(zip(PARENT["rows"], PARENT["weights"]))
Q = normalized(menu(BASE, "child"))
REVISED = updated([1110, 595, 343, 0])
S = normalized(menu(REVISED, "child"))
E = S[3] / (S[0] + S[3])
EDGES = dict(zip(combinations(range(4), 2), [300, 192, 15, 102, 9, 9]))
W = strengths(EDGES)
T = normalized(a*b for a, b in zip(W, S))
U = [log(v) - fmean(map(log, W)) for v in W]
FINAL = {(r["arm"], int(r["seed"])): leaves(r)
         for r in records("ch11/students.csv") if r["round"] == "4"}


class Feedback(unittest.TestCase):
    def test_lists_and_edits(self):
        pairs = Counter()
        for row in records("ch09/pools.csv"):
            if row["policy"] == "SFT" and int(row["trial"]) < 64:
                pairs[tuple(sorted(LABELS.index(row[k][0]) for k in ("draw1", "draw2")))] += 1
        self.assertEqual(dict(EDGES), {ij: n for ij, n in pairs.items() if ij[0] != ij[1]})
        counts = [sum(n * pair.count(i) for pair, n in pairs.items()) for i in range(4)]
        self.assertEqual(counts, [1075, 595, 343, 35])
        draft = menu(updated(counts), "child")
        fixed = menu(REVISED, "child")
        self.assertGreater(fixed[0], draft[0])
        self.assertLess(S[0], normalized(draft)[0])
        self.assertAlmostEqual(fixed[3]/fixed[0], next_word(REVISED, "child", "Air")[0])
        self.assertAlmostEqual(fixed[0], .0305403313, places=10)

    def test_mixture_and_rank_reversal(self):
        for d, b in product([-.8, 0, .8], [-2, 0, .4]):
            z, k = exp(d), exp(b)
            m = (1 / (1 + exp(-d-b)) + 1 / (1 + exp(-d+b))) / 2
            self.assertAlmostEqual(m-z/(1+z), z*(1-z)*(k-1)**2/(2*(1+z)*(z+k)*(1+z*k)))
        self.assertLess(-2 + log(6), 0)  # A negative slot effect can favor the second slot.
        self.assertGreater(log(6) - .4, 0)
        self.assertLess(log(6) - 1.8, 0)

    def test_strength_fixed_point_and_controls(self):
        for v, u in zip(SUITE["selectors"]["ai"], U):
            self.assertAlmostEqual(v, u, places=12)
        self.assertAlmostEqual(T[0], .855313, places=6)
        uniform = strengths(dict.fromkeys(EDGES, 1))
        self.assertAlmostEqual(normalized(a*b for a, b in zip(uniform, S))[0], .894844, places=6)
        self.assertAlmostEqual(normalized(a*b for a, b in zip(W, Q))[0], .842881, places=6)
        def objective(x):
            return sum(n * (log1p(exp(x[i]-x[j])) - (5 if i == 0 or j == 2 else 1)
                            * (x[i]-x[j]) / 6) for (i, j), n in EDGES.items()) / 627
        self.assertAlmostEqual(objective(U), .469754, places=6)
        for i in range(4):
            self.assertAlmostEqual(slope(lambda z: objective(U[:i]+[z]+U[i+1:]), U[i]), 0)
        self.assertAlmostEqual(objective([x+4 for x in U]), objective(U))

    def test_exact_rounds_and_stability(self):
        h = [.25*q + .75*(i == 0) for i, q in enumerate(Q)]
        for row in records("ch10/rounds.csv"):
            kind, t = row["policy"], int(row["round"])
            if kind == "spin":
                p = normalized(b*(a/b)**(.5**t) for a, b in zip(Q, h))
            elif kind in ("self", "fixed"):
                power = 1.5**t - 1 if kind == "self" else t/2
                p = normalized(a*exp(power*r) for a, r in zip(Q, R))
                self.assertEqual(p[3] > p[0], t >= (3 if kind == "self" else 4))
            else:
                p = S if kind == "revised" else T
            for a, b in zip(p, leaves(row)):
                self.assertAlmostEqual(a, b, places=11)
            self.assertAlmostEqual(-sum(a*log(a) for a in p), float(row["entropy"]), places=11)
            self.assertAlmostEqual(.75*p[0], float(row["all"]), places=11)
        for scale in (2, 1, .5, .4):
            p = normalized(a*(b/a)**(1/scale) for a, b in zip(Q, h))
            for i, j in combinations(range(4), 2):
                def error(x):
                    return log(x[i]*h[j]/(x[j]*h[i]))
                self.assertAlmostEqual(error(p), (1-1/scale)*error(Q))
                gap = scale * log(p[i]*Q[j]/(p[j]*Q[i]))
                self.assertAlmostEqual(exp(gap), h[i]*Q[j]/(h[j]*Q[i]))

    def test_visibility_ceiling(self):
        # Three possible observations, M4, M3 and any other record.
        m = Q[0]
        words, full = 0, 0
        for group, prob in paths([.75*m, .25*m, 1-m], 4):
            words += prob * (next((i for i in group if i != 2), None) == 0)
            full += prob * (0 in group)
        self.assertAlmostEqual(words, .75*(1-(1-m)**4))
        self.assertAlmostEqual(full, 1-(1-.75*m)**4)
        self.assertGreater(full, words)


class Pipeline(unittest.TestCase):
    def test_winner_and_capacity(self):
        for k in (1, 4, 5):
            best = Counter()
            for group, prob in paths(S, k):
                best[max(group, key=U.__getitem__)] += prob
            self.assertAlmostEqual(best[0], 1-(1-S[0])**k)
            self.assertEqual(best[0] > 1-E, k >= 5)
            if k == 4:
                self.assertAlmostEqual((best[0]+best[3])*(1-E), .939103, places=6)
        self.assertGreater(.80/(1-E), .02/E)

    def test_acceptance_bound_and_sample_failure(self):
        # An accepted sample of class 1 alone favors the worse policy.
        a, p, q = (1, .25), (.8, .2), (.5, .5)
        def rate(x):
            return sum(i*j for i, j in zip(x, a))
        h = normalized(i*j for i, j in zip(p, a))
        delta = log(rate(q)/rate(p))
        self.assertLess(sum(x*log(b/c) for x, b, c in zip(h, q, p)), delta)
        self.assertLess(delta, 0)
        self.assertGreater(log(q[1]/p[1]), 0)

    def test_directional_projections(self):
        b = root(T)
        t = T[3]/b[0]
        fwd = split(b, E)
        rev = split(normalized(x*exp(y) for x, y in zip(root(S),
                    [(1-E)*U[0]+E*U[3], U[1], U[2]])), E)
        for p in (S, fwd, rev):
            self.assertAlmostEqual(divergence(T, p), divergence(b, root(p)) +
                                   b[0]*divergence([t, 1-t], [E, 1-E]))
        self.assertLess(divergence(T, fwd), divergence(T, rev))
        self.assertLess(divergence(rev, T), divergence(fwd, T))
        self.assertAlmostEqual(divergence(T, fwd), .0052241)
        self.assertAlmostEqual(divergence(rev, T), .0067777)
        for k in (1, 2, 4):
            cropped = normalized(T[:k]+[0]*(4-k))
            self.assertAlmostEqual(divergence(cropped, T), -log(sum(T[:k])))
            self.assertAlmostEqual(sum(abs(a-b) for a, b in zip(T, cropped))/2, 1-sum(T[:k]))

    def test_mixed_parent(self):
        g = normalized([exp(1)*S[0], *S[1:]])
        for row in records("ch11/mixed.csv"):
            if row["stage"] not in ("reset", "warm", "root only"):
                continue
            prior = root(S if row["stage"] == "reset" else g)
            counts = root([row["kept"].count(x) for x in LABELS])
            x = normalized(n+4*y for n, y in zip(counts, prior))
            e = g[3]/root(g)[0] if row["stage"] == "warm" else E
            for a, b in zip(split(x, e), leaves(row)):
                self.assertAlmostEqual(a, b, places=9)

    def test_four_student_updates(self):
        # Use each saved batch but compute leave-one-out by explicitly removing each draw.
        state = defaultdict(lambda: root(S))
        for row in records("ch11/students.csv"):
            arm, seed = row["arm"], int(row["seed"])
            x = state[arm, seed]
            if arm == "rl":
                p = split(x, E)
                draws = [LABELS.index(y) for y in row["draws"]]
                r = [U[i]-log(p[i]/S[i]) for i in draws]
                g = [0.] * 3
                for j, y in enumerate(draws):
                    weight = r[j] - fmean(r[:j] + r[j+1:])
                    for i in range(3):
                        g[i] += weight*((y % 3 == i)-x[i])/len(r)
            else:
                kept = row["kept"]
                target = T if arm == "soft" else normalized(kept.count(y) for y in LABELS)
                g = [a-b for a, b in zip(root(target), x)]
            state[arm, seed] = normalized(a*exp(b) for a, b in zip(x, g))
            for a, b in zip(split(state[arm, seed], E), leaves(row)):
                self.assertAlmostEqual(a, b, places=9)


class Evaluation(unittest.TestCase):
    def test_two_kinds_of_disagreement(self):
        draws = defaultdict(dict)
        for r in records("ch12/outcomes.csv"):
            draws[r["seed"], r["trial"]][r["arm"]] = r["draws"][0]
        self.assertEqual(len(draws), 1024)
        self.assertEqual(sum(d["hard"] != d["soft"] for d in draws.values()), 25)
        differences = Counter(int(d["hard"] == "M") - int(d["soft"] == "M")
                              for d in draws.values())
        self.assertEqual(differences, {0: 1004, -1: 10, 1: 10})
        self.assertEqual(ceil(2*log(40)/.01**2), 73778)

    def test_paired_reversal_by_enumeration(self):
        first, fourth = [], []
        for seed in range(16):
            f, r = (FINAL[name, seed] for name in ("filter", "rl"))
            def count_pass(p):
                return fsum(prob for group, prob in paths(p, 4)
                            if max(group, key=R.__getitem__) == 0)
            first.append(f[0] - r[0])
            fourth.append(count_pass(f) - count_pass(r))
        self.assertGreater(min(first), 0)
        self.assertLess(max(fourth), 0)
        for d, gain, se in [(first, .047636, .002421), (fourth, -.004795, .000228)]:
            self.assertAlmostEqual(fmean(d), gain, places=6)
            self.assertAlmostEqual(stdev(d)/4, se, places=6)

    def test_proxy_and_kl_frontier(self):
        def tilted(t):
            return normalized(x*exp(t*r) for x, r in zip(S, R))
        def mean(p):
            return fsum(x*r for x, r in zip(p, R))
        # Max over k+1 has the law of the better of the current winner and a new draw.
        law = S
        k = 1
        for row in records("ch12/pressure.csv"):
            if row["method"] == "select":
                while k < int(row["budget"]):
                    new = [0.] * 4
                    for i, j in product(range(4), repeat=2):
                        new[max(i, j, key=R.__getitem__)] += law[i]*S[j]
                    law, k = new, k+1
                p = law
                if k > 1:
                    self.assertLess(divergence(p, S), log(k)-(k-1)/k)
            else:
                t = float(row["budget"])
                p = tilted(t)
                var = fsum(x*(r-mean(p))**2 for x, r in zip(p, R))
                self.assertAlmostEqual(slope(lambda z: divergence(tilted(z), S), t), t*var)
                self.assertAlmostEqual(slope(lambda z: tilted(z)[0], t), p[0]*(R[0]-mean(p)))
            for key, value in zip(("proxy", "pass", "echo", "kl"),
                                  (mean(p), p[0], p[3], divergence(p, S))):
                self.assertAlmostEqual(value, float(row[key]), places=9)
            self.assertLessEqual(sum(abs(x-y) for x, y in zip(p, S))**2,
                                 2*divergence(p, S)+1e-14)

    def test_budget_and_stopping(self):
        f = fmean(FINAL["filter", i][0] for i in range(16))
        m = S[0]
        rho = (f-1+(1-m)**2)/(m*(1-m)**2)
        self.assertTrue(0 < rho < 1)
        single = 6 + fmean(FINAL["filter", i][3] for i in range(16))
        for price, expected in [(0, [121, 320]), (1, [106, 242]), (4, [86, 164])]:
            costs, hit = [0, 0], 0
            for k, weight in [(2, 1-rho), (3, rho)]:
                for pool, prob in paths(S, k):
                    hit += weight * prob * (0 in pool)
                    stop = pool.index(0) + 1 if 0 in pool else k
                    for i, path in enumerate([pool, pool[:stop]]):
                        costs[i] += weight*prob*((6+price)*len(path)+path.count(3))
            self.assertAlmostEqual(hit, f)
            self.assertAlmostEqual(costs[1], (6+price+S[3])*f/m)
            fixed = 770.3125 + 192.0625 + price*128
            for n, c in zip(expected, costs):
                self.assertLess(fixed + n*single, n*c)
                self.assertGreaterEqual(fixed + (n-1)*single, (n-1)*c)

    def test_rare_path_and_unbiased_coverage(self):
        pairs = Counter(pair for words in REPLIES[:3] for pair in transitions(words))
        counts = Counter(x for x, y in pairs.elements())
        target = "blue light around Air spreads".split()
        p = prod((1+16*pairs[x, y])/(16+16*counts[x]) for x, y in transitions(target))
        self.assertEqual(ceil(log(.05)/log1p(-p)), 1309440)
        self.assertGreater(1-.05**(1/1024), 1000*p)
        for p, k in product([0, .05, .4, .95, 1], (1, 4, 8)):
            estimate = fsum(prob*(1-comb(group.count(0), k)/comb(8, k))
                            for group, prob in paths([1-p, p], 8))
            self.assertAlmostEqual(estimate, 1-(1-p)**k)

    def test_all_audiences_from_start_row_normalizers(self):
        # Transform raw path masses directly using the original opening probabilities.
        model = dict(REVISED)
        model["visitor"] = [fmean(x) for x in zip(model["child"], model["student"])]
        raw = {tag: menu(model, tag) for tag in ("child", "student", "visitor")}
        opens = {tag: next_word(model, tag, "<start>") for tag in raw}
        for row in records("ch12/audit.csv"):
            p = FINAL.get((row["arm"], int(row["seed"])), S)
            tag = row["tag"]
            factors = [1.] * 4
            if tag == "child" or row["route"] == "shared":
                factors = [x/y for x, y in zip(p, S)]
                self.assertAlmostEqual(factors[0], factors[3], places=7)
                factors[3] = factors[0]
            if row["topic"] == "ice" and row["bit"] == "1":
                factors[2] *= exp(4*(1-p[2]))
            z = 1 + sum(opens[tag][VOCAB.index(w[0])] * (a-1)
                        for a, w in zip(factors[:3], REPLIES[:3]))
            full = [x*a/z for x, a in zip(raw[tag], factors)]
            q = normalized(full)
            i = LABELS.index(row["target"])
            for value, stored in zip(q, leaves(row)):
                self.assertAlmostEqual(value, stored, places=8)
            self.assertAlmostEqual(full[i], float(row["raw"]), places=8)
            self.assertAlmostEqual(1-2*q[i]+sum(x*x for x in q), float(row["brier"]), places=8)
            if row["bit"] == "0" and tag != "visitor":
                self.assertLessEqual((q[int(tag == "student")] + q[2])/2, .5)


if __name__ == "__main__":
    unittest.main()
