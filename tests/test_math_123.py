"""Independent calculations for the introduction and Chapters 1–3.

Reuse the exercise audit's minimal bigram arithmetic. No training or selection
routine is imported from the companion.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, exp, log, sqrt
import json
import unittest

from test_exercises_123 import (
    P, T, I, D, END, CHILD, STUDENT, PARENT, direction, initial,
    probabilities, score, step, transitions,
)


def rank(a):
    """Exact row reduction, ignoring all-zero columns."""
    rows = [list(map(F, row)) for row in a]
    k = 0
    for _ in range(len(a[0])):
        v = next((i for i in range(k, len(rows)) if rows[i][0]), None)
        if v is not None:
            rows[k], rows[v] = rows[v], rows[k]
            pivot = rows[k]
            for j in range(k + 1, len(rows)):
                t = rows[j][0] / pivot[0]
                rows[j] = [x - t * y for x, y in zip(rows[j], pivot)]
            k += 1
        rows = [r[1:] for r in rows]
    return k


def parent():
    w = initial()
    for _ in range(4):
        c, s = direction(w, CHILD, P), direction(w, STUDENT, T)
        w = step(w, step(c, s), 1/12)
    return w


def divergence(p, q):
    return sum(a * log(a / b) for a, b in zip(p, q) if a)


class Estimators(unittest.TestCase):
    def test_attempts(self):
        k = 8
        rows = []
        for p in [F(1, 4), F(3, 4)]:
            law = [comb(k, i) * p**i * (1-p)**(k-i) for i in range(k+1)]
            rows.extend((F(i, k), z/2) for i, z in enumerate(law))
            for m in range(1, k+1):
                hit = lambda i: 1 - F(comb(k-i, m), comb(k, m))
                truth = 1 - (1-p)**m
                self.assertEqual(sum(z * hit(i) for i, z in enumerate(law)), truth)
                plug = sum(z * (1-(1-F(i, k))**m) for i, z in enumerate(law))
                self.assertLessEqual(plug, truth)
        self.assertEqual(sum(z*(x-F(1, 2))**2 for x, z in rows), F(1, 16)+F(3, 16*k))

    def test_event_split_and_optimality_including_boundary(self):
        q, u, beta = [1/9, 2/9, 2/3], [1/6, 1/3, 1/2], 1/log(2)
        for i in range(11):
            for j in range(11-i):
                p = [i/10, j/10, (10-i-j)/10]
                h = sum(p[:2])
                extra = h * divergence([x/h for x in p[:2]], [1/3, 2/3]) if h else 0
                self.assertAlmostEqual(divergence(p, q), divergence([h, p[2]], [1/3, 2/3])+extra)
                self.assertAlmostEqual(beta * log(4/3) - h + beta*divergence(p, q),
                                       beta*divergence(p, u))


class Scores(unittest.TestCase):
    def test_design_and_identifiable_dimensions(self):
        def design(rows):
            return [[int(j in (u, a)) for j in range(18)] for u, a in rows]
        full = [(u, a) for u in range(16) for a in (CHILD, STUDENT)]
        c, s = [[(u, a) for u, _ in transitions(y)] for a, y in ((CHILD, P), (STUDENT, T))]
        self.assertEqual([15 * rank(design(rows)) for rows in (full, c, c+s)], [255, 90, 180])
        self.assertEqual(rank([[int(x > 0) for x in r] for r in initial()]), 14)

    def test_second_derivative_and_flat_shift(self):
        w = initial()
        for h in ([[((i+1)*(j+3) % 11)/7 for j in range(16)] for i in range(18)],
                  [[i/10]*16 for i in range(18)]):
            curve = 0
            for u, _ in transitions(P):
                p = probabilities(w, u, CHILD)
                x = [t+v for t, v in zip(h[u], h[CHILD])]
                mean = sum(a*b for a, b in zip(p, x))
                curve += sum(a*(b-mean)**2 for a, b in zip(p, x))
            loss = lambda t: -score(step(w, h, t), CHILD, P)
            e = .001
            self.assertAlmostEqual((loss(e)-2*loss(0)+loss(-e))/e**2, curve, delta=1e-6)

    def test_alignment_and_normalizer(self):
        w = initial()
        grads = [direction(w, a, y) for a in (CHILD, STUDENT) for y in (P, T)]
        for u, row in [(grads[0], [1700, -436, 950, -162]),
                       (step(grads[0], grads[3]), [1538, 514, 514, 1538])]:
            for g, want in zip(grads, row):
                dot = sum(F(x)*F(y) for a, b in zip(g, u) for x, y in zip(a, b))
                self.assertEqual(dot.limit_denominator(512), F(want, 512))
                self.assertAlmostEqual(float(dot), want/512, places=12)
        z = step(w, grads[0])
        self.assertAlmostEqual(z[0][1]+z[CHILD][1], .3125)
        self.assertAlmostEqual(probabilities(z, 0, CHILD)[1], .01458344)

    def test_full_replay(self):
        w = parent()
        for x, y in zip(w, json.loads(PARENT.read_text())["weights"], strict=True):
            for a, b in zip(x, y, strict=True):
                self.assertAlmostEqual(a, b, places=13)
        for a in (CHILD, STUDENT):
            p = probabilities(w, 0, a)
            self.assertAlmostEqual(sum(p[:10]), .73452, places=5)
            self.assertAlmostEqual(sum(p[:11]), .92712, places=5)
            self.assertAlmostEqual(-score(w, a, I)/6, .81331, places=5)

    def test_factor_symmetry_directly_through_logits(self):
        # Differentiate the scalar input and each output factor per target.
        for sign, gamma, want in [(1, 2, 0), (-1, 2, 2.8561), (-1, 1, .6949)]:
            a = [0.]*16 + [1/sqrt(2), sign/sqrt(2)]
            b = [0.]*16
            for t in range(5):
                w = step(initial(), [[gamma*x*y for y in b] for x in a])
                m = [score(w, tag, P)-score(w, tag, T) for tag in (CHILD, STUDENT)]
                self.assertAlmostEqual(m[0], -m[1])
                if sign == 1:
                    self.assertAlmostEqual(m[0], 0)
                elif t:
                    self.assertLess(score(w, CHILD, I), score(initial(), CHILD, I))
                da, db = [0.]*18, [0.]*16
                for tag, reply in ((CHILD, P), (STUDENT, T)):
                    for u, j in transitions(reply):
                        for k, p in enumerate(probabilities(w, u, tag)):
                            residual = gamma * ((j == k)-p)/12
                            da[u] += residual*b[k]
                            da[tag] += residual*b[k]
                            db[k] += residual*(a[u]+a[tag])
                if not t:
                    self.assertFalse(any(da))
                    if sign == -1:
                        d = [1]+[.5]*4+[-1]+[-.5]*4+[0]*6
                        self.assertAlmostEqual(gamma*a[CHILD]*sum(x*y for x, y in zip(d, db)),
                                               gamma**2/6)
                a = [x+y for x, y in zip(a, da)]
                b = [x+y for x, y in zip(b, db)]
            self.assertAlmostEqual(m[0], want, places=4)


class Reward(unittest.TestCase):
    def test_comparisons(self):
        # Pool both readers only after relabeling the cues.
        edges = [(1, -1, 6, 2), (1, 0, 12, 2), (0, 1, 4, 2)]
        def loss(a, b):
            return sum(w * log(1+exp(-x*a-y*b)) + l * log(1+exp(x*a+y*b))
                       for x, y, w, l in edges) / 28
        delta = 1e-4
        for a, b, da, db in [(0, 0, -7/28, 1/28), (log(6), log(2), 0, 0)]:
            for i, j, h in [(1, 0, 11), (0, 1, 7), (1, 1, 10)]:
                right, left = loss(a+i*delta, b+j*delta), loss(a-i*delta, b-j*delta)
                self.assertAlmostEqual((right-left)/(2*delta), da*i+db*j)
                if not a:
                    self.assertAlmostEqual((right+left-2*loss(a,b))/delta**2, h/56, delta=1e-6)
        self.assertEqual((11*90-4*34, -4*90+7*34), (14*61, -2*61))
        # Separated wins: convexity alone cannot give finite attainment.
        self.assertLess(log(1+exp(-14)), log(1+exp(-7)))

    def test_two_selection_laws(self):
        w = parent()
        raw = [exp(score(w, CHILD, y)) for y in [P, T, I, D]]
        q = [v/sum(raw) for v in raw]
        # Propagate the current first maximum, keeping the incumbent on ties.
        def peaks(proposal, rewards):
            dist = proposal[:]
            for _ in range(64):
                yield dist
                new = [0.]*len(dist)
                for i, x in enumerate(dist):
                    for j, y in enumerate(proposal):
                        new[j if rewards[j] > rewards[i] else i] += x*y
                dist = new
        selected = list(peaks(q, [6, 2, 1, 36]))
        self.assertEqual(1+max(range(64), key=lambda i: selected[i][0]), 5)
        for n, dist in enumerate(selected, 1):
            self.assertAlmostEqual(dist[0], (1-q[3])**n-(q[1]+q[2])**n)
            self.assertLessEqual(divergence(dist, q), log(n)-1+1/n+1e-12)
        self.assertAlmostEqual(divergence(selected[4], q), .54673, places=5)
        for n, dist in enumerate(peaks(q, [6, 2, 1, 1]), 1):
            self.assertAlmostEqual(dist[0], 1-(1-q[0])**n)
        # Backward recursion over *all* continuations, including early stops.
        @lru_cache(None)
        def totals(u, t, strength):
            if not t:
                return [0, 0, 0, 1]
            p = probabilities(w, u, CHILD)
            mass = [0.]*4
            mass[0 if strength < 6 else 1 if strength == 6 else 2] = p[END]
            for j in range(END):
                r = 6 if j == 0 else 2 if j == 5 else 1
                future = totals(j+1, t-1, min(7, strength*r))
                for i, x in enumerate(future):
                    mass[i] += p[j]*x
            return mass
        low, tie, high, cut = totals(0, 7, 1)
        self.assertAlmostEqual(sum([low, tie, high, cut]), 1)
        for v, expected in zip((low+cut, tie, cut), (.7811077, .1882861, .4102531)):
            self.assertAlmostEqual(v, expected)
        proposal = [raw[0], tie-raw[0], high, low, cut]
        hits = [d[0] for d in peaks(proposal, [6, 6, 7, 1, 0])]
        self.assertEqual(hits.index(max(hits))+1, 10)
        self.assertAlmostEqual(max(hits), .091273, places=6)

    def test_filter(self):
        w = parent()
        for fourth, tokens, ratio in [(P, 48, .032507), (D, 49, .034283)]:
            v = w
            for y in (P, P, P, fourth, T, T, T, T):
                v = step(v, direction(w, CHILD if y != T else STUDENT, y), 1/tokens)
            self.assertAlmostEqual(exp(score(v, CHILD, D)-score(v, CHILD, P)), ratio, places=6)
            self.assertGreater(probabilities(v, 1, CHILD)[0], probabilities(w, 1, CHILD)[0])
