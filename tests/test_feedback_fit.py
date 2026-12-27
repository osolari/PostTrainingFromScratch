"""Test step 4 from expanded wins, paired differences and the policy ratios."""
from itertools import combinations
from math import exp, fsum, isfinite, log
from pathlib import Path
import sys
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
sys.path.insert(0, str(BOOK / "ch10/01_main-chapter-code"))
from step_02_revise import reference
from step_04_fit import edges, fit, gradient, loss, tilt

# In M,O,I,D order. Both recorded presentation orders rank M > D > O > I.
COUNTS = [300,192,15,102,9,9]
WINS = [5,5,5,5,1,1]    # out of six units after doubling the smoothed weights
PAIRS = list(combinations(range(4),2))


def expanded(z):
    terms = []
    for (i,j),n,a in zip(PAIRS,COUNTS,WINS):
        first = log(1+exp(z[j]-z[i]))
        second = log(1+exp(z[i]-z[j]))
        terms.append(n*(a*first+(6-a)*second))
    return fsum(terms)/(6*sum(COUNTS))


def shifted(point, k, h):
    return [x+(h if i==k else 0.) for i,x in enumerate(point)]


class FeedbackFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sl = reference()

    def test_targets_and_weights(self):
        for rows,counts in ((edges(),COUNTS), (edges(False),[1]*6)):
            self.assertEqual([(i,j) for i,j,t,w in rows], PAIRS)
            self.assertEqual([t for i,j,t,w in rows], [k/6 for k in WINS])
            self.assertEqual([w for i,j,t,w in rows], [k/sum(counts) for k in counts])

    def test_gradient_and_graph_hessian(self):
        rows = edges()
        for z in ([0.]*4, [.7,-1.,-.4,.8], [2.,2.,3.,-2.]):
            self.assertAlmostEqual(loss(z,rows),expanded(z))
            g = gradient(z,rows)
            self.assertAlmostEqual(fsum(g),0.)
            h = 1e-5
            for i in range(4):
                plus,minus = shifted(z,i,h),shifted(z,i,-h)
                self.assertAlmostEqual(g[i],(expanded(plus)-expanded(minus))/(2*h),
                                       delta=5e-11)
                column = [(a-b)/(2*h) for a,b in zip(gradient(plus,rows),
                                                     gradient(minus,rows))]
                expected = [0.]*4
                for (a,b),n in zip(PAIRS,COUNTS):
                    if i in (a,b):
                        j = a+b-i
                        q = exp(z[i]-z[j])
                        expected[j] = -n*q/(sum(COUNTS)*(1+q)**2)
                expected[i] = -fsum(expected)
                for a,b in zip(column,expected):
                    self.assertAlmostEqual(a,b,delta=5e-11)

    def test_shift_order_and_large_margins(self):
        rows = edges()
        reversed_rows = [(j,i,1-t,w) for i,j,t,w in rows]
        for z in ([.5,.75,1.,-.5],[1000.,-1000.,500.,-500.]):
            value = loss(z,rows)
            self.assertTrue(isfinite(value))
            for alt in (rows,reversed_rows):
                shifted_z = [x+100 for x in z]
                self.assertAlmostEqual(value,loss(shifted_z,alt),delta=1e-12)
                for a,b in zip(gradient(z,rows),gradient(shifted_z,alt)):
                    self.assertAlmostEqual(a,b)

    def test_scores_satisfy_win_totals(self):
        for weighted in (True,False):
            rows = edges(weighted)
            u = fit(rows)
            self.assertAlmostEqual(fsum(u),0.,delta=1e-12)
            self.assertLess(loss(u,rows),log(2))
            # The score equations balance each vertex, even though the
            # smoothed log odds are inconsistent around the M,O,I triangle.
            expected = [0.]*4
            observed = [0.]*4
            for (i,j),n,k in zip(PAIRS,COUNTS,WINS):
                n = n if weighted else 1
                p = exp(u[i])/(exp(u[i])+exp(u[j]))
                expected[i] += n*p
                expected[j] += n*(1-p)
                observed[i] += n*k/6
                observed[j] += n*(6-k)/6
            for a,b in zip(expected,observed):
                self.assertAlmostEqual(a,b,delta=1e-11)
        self.assertGreater(expanded(fit(edges(False))),expanded(fit(edges())))

    def test_beta_rescaling_matches_every_checked_iterate(self):
        rows = edges()
        for n in (0,1,2,8,64,4096):
            u = fit(rows,steps=n)
            for beta in (.5,1.,2.):
                p = fit(rows,self.sl,beta,steps=n)
                self.assertAlmostEqual(fsum(p),1.)
                for a,b in zip(p,tilt(self.sl,u,beta)):
                    self.assertAlmostEqual(a,b,delta=1e-12)
                for i,j in PAIRS:
                    margin = beta*log((p[i]*self.sl[j])/(p[j]*self.sl[i]))
                    self.assertAlmostEqual(margin,u[i]-u[j],delta=1e-12)

    def test_disconnected_component_is_unidentified(self):
        rows = [(0,1,.75,1.)]
        u = fit(rows)
        self.assertAlmostEqual(u[0]-u[1],log(3))
        changed = shifted(u,3,2.)
        self.assertEqual(loss(u,rows),loss(changed,rows))
        self.assertNotAlmostEqual(tilt(self.sl,u)[3],tilt(self.sl,changed)[3])

    def test_ineligible_references_and_temperatures(self):
        for q in ([0.,.5,.25,.25], [1.,-.5,.25,.25], self.sl[:-1]):
            with self.assertRaises(ValueError):
                tilt(q,[0.]*4)
        for beta in (0.,-1.):
            with self.assertRaises(ValueError):
                tilt(self.sl,[0.]*4,beta)
            with self.assertRaises(ValueError):
                fit(edges(),self.sl,beta)
