"""Independent checks of local card judgments, continuation labels and fitted marks."""
import csv
from fractions import Fraction
from itertools import permutations, product
from math import fsum
from pathlib import Path
from random import Random
import sys
import tempfile
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
sys.path.insert(0, str(BOOK / "ch09/01_main-chapter-code"))
from step_01_traces import CODES, Q, Trace, outcome, steps, trace
from step_02_futures import policies, probe, suffixes
from step_03_marks import HEAD, PLAYS, cues, fit, marks, orm, reduce_scores

DECK = ("Air", "spreads", "blue", "light", "around")


class TraceJudgments(unittest.TestCase):
    def test_menu_verdict_and_card_notes(self):
        expected = {"M4":"111", "M3":"011", "O4":"000", "O3":"000",
                    "I4":"000", "I3":"000", "D4":"101", "D3":"001"}
        self.assertEqual(CODES, tuple(expected))
        for code, bits in expected.items():
            t = trace(code)
            self.assertEqual(steps(t), tuple(map(int, bits)))
            self.assertEqual(outcome(t), int(code[0] == "M"))
            self.assertEqual(all(steps(t)), code == "M4")
            self.assertEqual(t.words, trace(code[0]+"4").words)
        for words in permutations(DECK):
            for note in (3, 4):
                t = Trace(words, note)
                self.assertEqual(steps(t), (int(note == 4), 1, 1))
                self.assertEqual(outcome(t), 1)
                cut = t._replace(stopped=False)
                self.assertEqual(steps(cut), (int(note == 4), 1, 0))
                self.assertEqual(outcome(cut), 0)

    def test_local_marks_after_an_illegal_draw(self):
        # Remove only available cards. A good tail cannot undo an earlier fault.
        for a,b in product(DECK+("Ice",), repeat=2):
            deck = list(DECK)
            first = a in deck
            if first:
                deck.remove(a)
            second = b in deck
            if second:
                deck.remove(b)
            t = Trace((a,b,*reversed(deck)), 4)
            self.assertEqual(steps(t), (first,second,1))
            self.assertEqual(outcome(t), int(first and second))
            for words in (t.words[:-1], t.words+("Air",)):
                bad = t._replace(words=words)
                self.assertEqual(steps(bad), (first,second,0))
                self.assertEqual(outcome(bad), 0)

    def test_invalid_records(self):
        for t in (Trace((),4), Trace(("Air",),4), Trace(DECK,5)):
            with self.assertRaises(ValueError):
                steps(t)
        with self.assertRaises(ValueError):
            trace("M5")


class ContinuationLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = policies()
        with (BOOK/"reference/ch08/swap.csv").open(newline="") as f:
            cls.rows = [r for r in csv.DictReader(f)
                        if r["block"] == "16" and r["arm"] in {"count","strict"}]

    def test_policy_identity_and_conditional_values(self):
        self.assertEqual(len(self.rows), 32)
        self.assertEqual(set(self.saved), set(product(("count","strict"),range(16))))
        for r in self.rows:
            p = self.saved[r["arm"],int(r["seed"])]
            raw = [Fraction(r[y]) for y in "MOID"]
            for prob, x in zip(p,raw,strict=True):
                self.assertAlmostEqual(prob, float(x/sum(raw)), delta=3e-16)
            h = suffixes(p, ("Air",))
            self.assertEqual([t.words for t,_ in h], [DECK, ("Air",*DECK)])
            self.assertAlmostEqual(h[0][1], float(raw[0]/(raw[0]+raw[3])), delta=4e-16)
            self.assertAlmostEqual(fsum(w for _,w in h), 1.)
        # The first annotation does not change the policy's observation.
        self.assertEqual(steps(trace("M3"))[0], 0)
        self.assertGreater(suffixes(Q,trace("M3").words[:1])[0][1], .96)
        self.assertEqual(suffixes(Q, ("Air","Air")), [(trace("D4"),1.)])

    def test_damaged_archives(self):
        first, *rest = self.rows
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"policies.csv"
            for change in ([], [first,first], [dict(first, rule="other")],
                           [dict(first, seed=16)], [dict(first, M="nan")],
                           [dict(first, M="0")], [dict(first, M="0.25")]):
                with path.open("w",newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=first.keys())
                    writer.writeheader()
                    writer.writerows(rest+change)
                with self.assertRaises(ValueError):
                    policies(path)

    def test_rollout_groups_and_token_costs(self):
        # Replay via inverse CDF. On these prefixes M is first and D last.
        # Each D needs one more prediction than the other leaves.
        for p in [Q,self.saved["count",0],self.saved["strict",0],(.1,.2,.3,.4)]:
            m, _, _, d = p
            for prefix,v,echo in [((),m,d), (("Air",),m/(m+d),d/(m+d)),
                                  (("Air","Air"),0.,1.)]:
                for k,n in [(1,17),(3,257),(8,1024)]:
                    rng = Random(9)
                    draws = [rng.random() for _ in range(k*n)]
                    hits = sum(u < v for u in draws)
                    successes = sum(min(draws[i:i+k]) < v for i in range(0,k*n,k))
                    cost = (6-len(prefix))*n*k + sum(u >= 1-echo for u in draws)
                    exact, soft, any_p, hard, paid = probe(p,prefix,k,n)
                    self.assertAlmostEqual(exact,v,delta=4e-16)
                    self.assertAlmostEqual(any_p,1-(1-v)**k,delta=5e-16)
                    self.assertEqual((soft,hard,paid),(hits/(k*n),successes/n,cost))
        self.assertEqual(probe(Q,DECK,k=3,trials=4), (1.,1.,1.,1.,12))

    def test_no_continuation_or_no_budget(self):
        for p, prefix in [(Q,("blue",)), ((0.,1.,0.,0.),("Air",)), (Q[:-1],())]:
            with self.assertRaises(ValueError):
                suffixes(p,prefix)
        for k,n in [(0,1),(1,0),(-1,2)]:
            with self.assertRaises(ValueError):
                probe(Q,(),k,n)


class MarkCalibration(unittest.TestCase):
    def test_authored_rows_and_smoothed_cells(self):
        plays = [Trace(tuple(s.split()),left) for left,s in PLAYS]
        self.assertEqual(len({t.words for t in plays}), 8)
        self.assertTrue({t.words for t in plays}.isdisjoint(trace(c).words for c in CODES))
        answers = ["1111","1111","0111","1010","1010","0000","1000","1000"]
        for t, bits in zip(plays,answers,strict=True):
            self.assertEqual((*steps(t),outcome(t)),tuple(map(int,bits)))
        # Each cell lists successes and total trials BEFORE adding 1 and 2.
        raw = [((0,2),(6,6)), ((0,3),(3,5)), ((0,3),(5,5)), ((0,3),(3,5))]
        for times in (0,1,2):
            targets = tuple(tuple(Fraction(times*a+1,times*b+2) for a,b in cells)
                            for cells in raw)
            self.assertEqual(fit(PLAYS*times),targets)
        self.assertEqual(HEAD,fit(tuple(reversed(PLAYS))))

    def test_information_available_at_each_checkpoint(self):
        # Continuations cannot affect either of the first two predictions.
        m = trace("M4")
        bad = m._replace(words=m.words[:2]+("Ice",))
        self.assertEqual(cues(m)[:2], cues(bad)[:2])
        self.assertEqual(marks(m)[:2], marks(bad)[:2])
        self.assertNotEqual(marks(m)[2], marks(bad)[2])
        # An outcome scorer sees the same last word even on a cut record.
        cut = m._replace(stopped=False)
        self.assertEqual(orm(cut), orm(m))
        self.assertEqual(marks(cut), marks(m))
        self.assertEqual((outcome(cut), outcome(m)), (0,1))

    def test_ranking_reversal(self):
        good, echo = trace("M3"), trace("D4")
        self.assertEqual((outcome(good),outcome(echo)), (1,0))
        self.assertEqual(orm(good), orm(echo))
        self.assertEqual(reduce_scores(marks(good)),
                         (Fraction(6,7), Fraction(1,4), Fraction(6,49)))
        self.assertEqual(reduce_scores(marks(echo)),
                         (Fraction(6,7), Fraction(1,5), Fraction(3,20)))
