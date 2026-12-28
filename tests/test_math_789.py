"""C019 checks via independent finite sums, derivatives and ordered-list replay."""
from collections import Counter
import csv
from fractions import Fraction
from itertools import permutations, product
import json
from math import comb, exp, fsum, log, prod, sqrt
from pathlib import Path
from statistics import fmean, stdev
import unittest

REF = Path(__file__).resolve().parents[1] / "book/saim/reference"
M = "Air spreads blue light around".split()
WORDS = [M, "Rayleigh scattering favors shorter wavelengths".split(),
         "Ice melts in warm water".split(), ["Air", *M]]
R = (log(6), log(2), 0, 2*log(6))
LENGTHS = tuple(len(words)+1 for words in WORDS)


def normalize(masses):
    total = fsum(masses)
    return tuple(x/total for x in masses)


def bigram():
    saved = json.loads((REF / "ch02/sft_parent.json").read_text())
    rows = dict(zip(saved["rows"], saved["weights"]))
    law = {}
    for prev, base in rows.items():
        weights = [exp(a+b) for a, b in zip(base, rows["child"])]
        law[prev] = dict(zip(saved["tokens"], normalize(weights)))

    def stopped(words):
        return prod(law[a][b] for a, b in zip(["<start>", *words], [*words, "<end>"]))

    return stopped


def policy(z):
    h, other, ice = normalize([exp(x) for x in z[:3]])
    clean, repeat = normalize([exp(x) for x in z[3:]])
    return h*clean, other, ice, h*repeat


def scores(p):
    h = p[0] + p[3]
    d = p[3]/h
    return [(1-h, -p[1], -p[2], d, -d),
            (-h, 1-p[1], -p[2], 0, 0),
            (-h, -p[1], 1-p[2], 0, 0),
            (1-h, -p[1], -p[2], d-1, 1-d)]


def derivative(f, x, step=1e-5):
    return (f(x+step)-f(x-step))/(2*step)


def exact_mean(values, probs):
    return fsum(x*p for x, p in zip(values, probs))


def records(name):
    with (REF / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stopped = bigram()
        cls.masses = list(map(stopped, WORDS))
        cls.q = normalize(cls.masses)
        # Group ordered outcomes by multiplicity, independently of the multinomial formula.
        cls.groups = Counter(tuple(ids.count(i) for i in range(4))
                             for ids in product(range(4), repeat=8))

    def test_support_and_checker_domain(self):
        self.assertAlmostEqual(fsum(self.masses), .04956256148082333, places=14)
        stopped = bigram()
        passing = fsum(map(stopped, permutations(M)))
        self.assertAlmostEqual(passing, .02657952, places=8)
        self.assertAlmostEqual(self.masses[0]/passing, .997360, places=6)
        self.assertAlmostEqual(self.q[0], .5348662340443653, places=14)
        self.assertLess(self.masses[0], passing)
        self.assertEqual(set(WORDS[3]), set(M))
        self.assertNotEqual(Counter(WORDS[3]), Counter(M))

    def test_regularization_and_baseline(self):
        q = self.q
        h = q[0]+q[3]
        anchor = list(map(log, (h, q[1], q[2], q[0], q[3])))
        for offset in (0, .31):
            z = [x+offset*j for j, x in enumerate(anchor)]
            p = policy(z)
            for j, col in enumerate(zip(*scores(p))):
                def objective(t):
                    dist = policy([*z[:j], t, *z[j+1:]])
                    return fsum(v*(r-.7*log(v/w)) for v, r, w in zip(dist, R, q))
                g = fsum(v*s*(r-.7*log(v/w)) for v, s, r, w in zip(p, col, R, q))
                self.assertAlmostEqual(derivative(objective, z[j]), g, places=9)
        norm_sq = [fsum(s*s for s in row) for row in scores(q)]
        b = exact_mean(R, normalize([p*w for p, w in zip(q, norm_sq)]))
        self.assertAlmostEqual(b, .97681, places=5)
        self.assertAlmostEqual(exact_mean(norm_sq, q)/8, .07729872, places=8)

    def test_loo_distribution_and_covariance(self):
        q = self.q
        rows = scores(q)
        g = [exact_mean([r*s for r, s in zip(R, col)], q) for col in zip(*rows)]
        w = [r-exact_mean(R, q) for r in R]
        var = exact_mean([x*x for x in w], q)
        samples = []
        for n, multiplicity in self.groups.items():
            prob = multiplicity*prod(v**k for v, k in zip(q, n))
            # Pairwise differences give exact zeros on all four constant groups.
            est = [fsum(n[i]*n[j]*(R[i]-R[j])*(col[i]-col[j])
                        for i in range(4) for j in range(i))/56 for col in zip(*rows)]
            samples.append((prob, est))
        self.assertEqual(len(samples), 165)
        self.assertAlmostEqual(fsum(p for p, _ in samples), 1)
        negative = fsum(p for p, t in samples if t[4] < 0)
        self.assertAlmostEqual(negative, (1-q[3])**8-q[0]**8-(q[1]+q[2])**8)
        self.assertAlmostEqual(negative, .861319, places=6)
        for i, j in product(range(5), repeat=2):
            a = fsum(p*s[i]*s[j] for p, s in zip(q, rows))
            b = fsum(p*y*y*s[i]*s[j] for p, y, s in zip(q, w, rows))
            expected = (b-g[i]*g[j])/8+(var*a+g[i]*g[j])/56
            actual = fsum(p*(t[i]-g[i])*(t[j]-g[j]) for p, t in samples)
            self.assertAlmostEqual(actual, expected, places=13)
            self.assertAlmostEqual(fsum(p*t[i] for p, t in samples), g[i], places=13)
        # Copying a single draw annihilates the pair differences.
        self.assertGreater(g[4], 0)
        self.assertEqual(sum(any(t) for _, t in samples), 161)

    def test_held_draw_and_resampled_penalties(self):
        def loss(t, freeze):
            x = 1/(1+exp(-t))
            u = .8 if freeze else x
            return fsum(b*(.5/p-1-log(.5/p)) for b, p in ((u, x), (1-u, 1-x)))
        self.assertAlmostEqual(derivative(lambda z: loss(z, True), log(4)), .3, places=9)
        self.assertAlmostEqual(derivative(lambda z: loss(z, False), log(4)), .16*log(4), places=9)
        # A group of identical originals keeps the reference penalty.
        q = self.q
        u = normalize([v*exp(r) for v, r in zip(q, R)])
        h = u[0]+u[3]
        self.assertAlmostEqual(((q[0]+q[3])/h-1)*(1-h)/6, -.009219, places=6)

    def test_binary_contrast_and_mixed_groups(self):
        q = self.q
        for verdict in ((1,0,0,0), (1,0,0,1), (1,1,1,0), (0,)*4, (1,)*4):
            v = exact_mean(verdict, q)
            masses = Counter()
            for n, count in self.groups.items():
                k = sum(a*b for a, b in zip(n, verdict))
                masses[k] += count*prod(x**j for x, j in zip(q, n))
            self.assertAlmostEqual(masses[0]+masses[8], v**8+(1-v)**8)
            if min(verdict) == max(verdict):
                self.assertAlmostEqual(masses[0]+masses[8], 1)
                continue
            c = fsum(comb(8,k)*v**k*(1-v)**(8-k)*sqrt(k*(8-k))/8 for k in range(9))
            for coord in (0, 4):
                x = [s[coord]/t for s, t in zip(scores(q), LENGTHS)]
                contrast = fsum(p*y*(r-v) for p, y, r in zip(q, x, verdict))/(v*(1-v))
                total = 0
                for n, count in self.groups.items():
                    k = sum(a*b for a, b in zip(n, verdict))
                    if 0 < k < 8:
                        z = [(8*r-k)/sqrt(k*(8-k)) for r in verdict]
                        total += count*prod(p**j for p,j in zip(q, n))*fsum(
                            a*b*y/8 for a,b,y in zip(n,z,x))
                self.assertAlmostEqual(total, c*contrast, places=12)
                if coord == 4 and verdict[3]:
                    self.assertAlmostEqual(total, -.0003330, places=7)

    def test_standardized_directions_and_stationary_point(self):
        q = self.q

        def first_update(p, reward, lengths):
            # At collection, each live ratio is one. The sampled penalty
            # still contributes if the collecting policy differs from q.
            h, h0 = p[0]+p[3], q[0]+q[3]
            ratio = (h0/h, q[1]/p[1], q[2]/p[2], h0/h)
            fork = (q[0]*h/(p[0]*h0), 1, 1, q[3]*h/(p[3]*h0))
            gradient = [0.]*5
            for n, count in self.groups.items():
                prob = count*prod(x**k for x,k in zip(p,n))
                avg = sum(k*r for k,r in zip(n,reward))/8
                sd = sqrt(sum(k*(r-avg)**2 for k,r in zip(n,reward))/8)
                tied = len({r for k,r in zip(n,reward) if k}) == 1
                for i, row in enumerate(scores(p)):
                    weight = 0 if tied else (reward[i]-avg)/sd
                    for j, s in enumerate(row):
                        charge = (ratio if j < 3 else fork)[i]-1
                        gradient[j] += prob*n[i]*s*(weight+charge)/(8*lengths[i])
            return gradient

        for reward, root, fork in ((R, .0718453, .0028314),
                                  ((1,0,0,0), .0743890, -.0047973),
                                  ((1,0,0,1), .0766141, -.0003330),
                                  ((1,1,1,0), -.0028681, -.0062037),
                                  ((1.1,.1,.1,1), .0766277, -.0008454)):
            grad = first_update(q, reward, LENGTHS)
            self.assertAlmostEqual(grad[0], root, places=7)
            self.assertAlmostEqual(grad[4], fork, places=7)
        unweighted = first_update(q, R, (1,)*4)
        self.assertAlmostEqual(unweighted[4]/unweighted[0], .0505, places=4)
        u = normalize([p*exp(r) for p,r in zip(q,R)])
        self.assertAlmostEqual(sqrt(fsum(x*x for x in first_update(u, R, LENGTHS))),
                               .0219100, places=7)

    def test_checker_tilt_and_tiny_bonus(self):
        q = self.q
        for W in product((0,1), repeat=4):
            w = exact_mean(W, q)
            u = normalize([p*exp(bit) for p,bit in zip(q, W)])
            cov = q[0]*(W[0]-w)
            t = exp(1)-1
            self.assertAlmostEqual(u[0]-q[0], t*cov/(1+t*w))
            error = [a != b for a,b in zip(W,(1,0,0,0))]
            tv = fsum(abs(x-y) for x,y in zip(q,u))/2
            self.assertLessEqual(abs(exact_mean(error,u)-exact_mean(error,q)), tv+1e-14)
        lam = Fraction(1, 10**24)
        rewards = [1+lam]*7+[1]
        mean = sum(rewards)/8
        var = sum((x-mean)**2 for x in rewards)/8
        self.assertEqual(var, 7*lam**2/64)
        self.assertEqual((1-mean)**2/var, 7)
        self.assertEqual(float(1+lam), 1.0)

    def test_seed_pairing_and_nonlinear_search(self):
        rows = records("ch07/groups.csv")
        final = {(r["arm"], r["seed"]):float(r["M"]) for r in rows if r["round"]=="16"}
        gains = [100*(final["GRPO",str(i)]-final["RLOO",str(i)]) for i in range(16)]
        self.assertEqual(round(stdev(gains)/4, 2), .36)
        self.assertAlmostEqual(fmean(gains), 2.61621679)
        trained = [r for r in records("ch08/swap.csv") if r["block"]=="16"]
        count = [(float(r["M"]),float(r["D"])) for r in trained if r["arm"]=="count"]
        self.assertAlmostEqual(fmean((1-d)**4-(1-m-d)**4 for m,d in count), .77391, places=5)
        strict = [r for r in trained if r["arm"]=="strict"]
        delta = [float(r["M"])-final["GRPO",r["seed"]] for r in strict]
        self.assertAlmostEqual(fmean(delta), .056333, places=6)
        self.assertAlmostEqual(stdev(delta)/4, .004155, places=6)

    def test_step_fit_and_score_reversal(self):
        # Recount each feature cell from the eight calibration records.
        cells = ((0,2),(6,6),(0,3),(3,5),(0,3),(5,5),(0,3),(3,5))
        rates = [Fraction(s+1,n+2) for s,n in cells]
        for (s,n), rate in zip(cells, rates):
            z = log(rate/(1-rate))
            loss = lambda a: -(s+1)*log(1/(1+exp(-a)))-(n-s+1)*log(1/(1+exp(a)))
            self.assertAlmostEqual(derivative(loss, z), 0, places=8)
            self.assertLess(loss(z), min(loss(z-.1),loss(z+.1)))
        m3, d4 = (rates[0],rates[3],rates[5]), (rates[1],rates[2],rates[5])
        self.assertGreater(min(m3), min(d4))
        self.assertLess(prod(m3),prod(d4))
        self.assertEqual(prod(m3),Fraction(6,49))
        self.assertEqual(prod(d4),Fraction(3,20))

    def test_ordered_lists_and_stopping_cost(self):
        q = self.q
        traces = {letter+r:p*t for p,letter in zip(q,"MOID") for r,t in (("4",.75),("3",.25))}
        hit = Counter()
        for pool in product(traces, repeat=4):
            prob = prod(traces[c] for c in pool)
            words = [c[0] for c in pool]
            hit["vote"] += prob*(max(words,key=words.count)=="M")
            hit["product miss"] += prob*("M4" not in pool and "D4" in pool and "M3" in pool)
            hit["top tied"] += prob*(next((y for y in words if y in "MD"), "")=="M")
            for letter in words:
                hit["cost"] += prob*(8+(letter=="D"))
                if letter=="M":
                    break
        a,b,c = (traces[t] for t in ("M4","D4","M3"))
        self.assertAlmostEqual(hit["product miss"], (1-a)**4-(1-a-b)**4-(1-a-c)**4+(1-a-b-c)**4)
        self.assertAlmostEqual(hit["vote"], .6455288, places=7)
        self.assertAlmostEqual(hit["top tied"], (1-(q[1]+q[2])**4)*q[0]/(q[0]+q[3]))
        self.assertAlmostEqual(hit["cost"], (8+q[3])*(1-(1-q[0])**4)/q[0])
        a,b = 1-q[3], q[1]+q[2]
        self.assertGreater((1-b)*b**4, (1-a)*a**4)
        self.assertLess((1-b)*b**5, (1-a)*a**5)

    def test_rescue_and_reserve_on_saved_lists(self):
        pools = [tuple(r[f"draw{i}"] for i in range(1,17))
                 for r in records("ch09/pools.csv") if r["policy"]=="SFT"]
        self.assertEqual(len(pools),2048)
        first = [next((t for t in p[:4] if t[0]=="M"),None) for p in pools]
        self.assertEqual(sum(t is not None for t in first),1949)
        self.assertEqual(sum(t=="M3" and "M4" in p[:4] for t,p in zip(first,pools)),312)
        self.assertEqual(sum(all(t[0]=="D" for t in p[:2]) for p in pools),2)
        self.assertEqual(sum("M4" in p[:6] for p in pools)
                         -sum(next((t for t in p[:7] if t[0]=="M"),None)=="M4"
                              for p in pools),416)


if __name__ == "__main__":
    unittest.main()
