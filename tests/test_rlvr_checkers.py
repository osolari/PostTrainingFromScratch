"""Independent checks of the Chapter 8 reward contracts and arithmetic."""
from fractions import Fraction
from functools import cache
from itertools import permutations
import json
from math import exp, fsum, log, prod, sqrt
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book/saim"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BOOK / "ch08/01_main-chapter-code"))
from ptfs.schemas import TaskRecord
from ptfs.tasks import verify_completion
from step_01_contract import check, full_model, game, labels, parent
from step_02_extract import grade, sorted_answer
from step_03_bonus import add, payments, walkthrough
from step_04_grpo import standard

WORDS = ("Air", "spreads", "blue", "light", "around")


class CardTests(unittest.TestCase):
    def test_order_multiplicity_and_stop(self):
        for order in permutations(WORDS):
            text = " ".join(order)
            self.assertEqual(check(text), (1, 1, 1, int(order == WORDS)))
            self.assertEqual(check(text + " Air"), (0, 1, 0, 0))
        self.assertEqual(check("Air Air blue light around"), (0, 0, 1, 0))
        self.assertEqual(check("air spreads blue light around"), (0, 0, 1, 0))
        self.assertEqual(check(" Air\tspreads blue light  around "), (1, 1, 1, 1))
        self.assertEqual(check(" ".join(WORDS), stopped=False), (0, 0, 0, 0))
        # A repeated target breaks the implication from set and length.
        self.assertEqual(check("Air spreads blue blue light around",
                               card=WORDS + ("Air",)), (0, 1, 1, 0))

    def test_leaf_labels_require_a_complete_child_reply(self):
        task = game()
        self.assertEqual(labels(task), [(1, 1, 1, 1), (0, 0, 1, 0),
                                        (0, 0, 1, 0), (0, 1, 0, 0)])
        with self.assertRaises(ValueError):
            labels(game("student"))
        for row in ((), WORDS, ("<end>", *WORDS, "<end>")):
            with self.assertRaises(ValueError):
                labels(task._replace(tokens=(row,)))

    def test_full_sft_mass_by_subset_recursion(self):
        # Normalize over all 16 tokens directly from the stored checkpoint.
        state = json.loads((BOOK / "reference/ch02/sft_parent.json").read_text())
        rows = dict(zip(state["rows"], state["weights"], strict=True))
        p = {}
        for prev in ("<start>", *WORDS):
            weights = [exp(x+y) for x, y in zip(rows[prev], rows["child"], strict=True)]
            p[prev] = dict(zip(state["tokens"], (w/fsum(weights) for w in weights),
                               strict=True))

        @cache
        def finish(prev, remaining):
            if not remaining:
                return p[prev]["<end>"]
            return fsum(p[prev][w]*finish(w, remaining - {w}) for w in remaining)

        hit = prod(p[a][b] for a, b in zip(("<start>", *WORDS), (*WORDS, "<end>")))
        n, total, ordered = full_model(parent())
        self.assertEqual(n, 120)
        self.assertAlmostEqual(total, finish("<start>", frozenset(WORDS)), delta=1e-14)
        self.assertAlmostEqual(ordered, hit, delta=1e-14)
        self.assertAlmostEqual(ordered/total, .997360, places=6)


class ExtractionTests(unittest.TestCase):
    def test_syntax_value_and_format(self):
        for text, expected in [
            ("Final = 2", (1, 1, 1)), ("2.0", (1, 1, 0)),
            ("Final = 6/3", (1, 1, 1)), ("Final = 3", (1, 0, 1)),
            ("Final = 2 m", (1, 0, 1)), ("2.0001", (1, 0, 0)),
            ("0"*79+"2", (1, 1, 0)),
        ]:
            with self.subTest(text=text):
                self.assertEqual(grade(text), expected)
        for text in ("Final = 2/0", "2 then 3", "Final = 2\nFinal = 3",
                     "Final=2", "Final = 2\n", "2e0", "２", "0"*80+"2", 2):
            with self.subTest(text=text):
                self.assertEqual(grade(text), (0, 0, 0))

    def test_exact_tolerance_and_units(self):
        for text in ("1.9999", "2.0001"):
            self.assertEqual(grade(text, tol=Fraction(1, 10000)).correct, 1)
            self.assertEqual(grade(text, tol=Fraction(1, 10001)).correct, 0)
        self.assertEqual(grade("-1/3", target=Fraction(-1, 3)).correct, 1)
        self.assertEqual(grade("2 m", unit="m"), (1, 1, 0))
        self.assertEqual(grade("2", unit="m"), (1, 0, 0))
        self.assertEqual(grade("2 cm", unit="m"), (1, 0, 0))
        with self.assertRaises(ValueError):
            grade("2", tol=-1)

    def test_held_out_template_transfer(self):
        bare = ("2", "+2.0", "6/3", "02")
        self.assertTrue(all(Fraction(x) == 2 for x in bare))
        seen = [grade(x) for x in ("2", "+2.0", "Final = 6/3", "Final = 02")]
        held_out = [grade("Result = " + x) for x in bare]
        # The same four values meet the mathematical target in both templates.
        for batch, expected in [(seen, (4, 4, 2)), (held_out, (0, 0, 0))]:
            self.assertEqual(tuple(map(sum, zip(*batch))), expected)

    def test_legacy_and_revised_sorting_contracts(self):
        task = TaskRecord(id="sort-21", split="example", family="transformation",
                          template_id="sort_asc", difficulty=1,
                          instruction="Sort [2,1] in ascending order.", expected_answer=[1, 2])
        valid = '{"answer":[1,2]}'
        for text, exact, clean, reward, revised in [
            (valid, True, True, 1., True),
            (valid + " more", True, False, .9, False),
            ('{"answer":[true,2]}', False, True, .35, False),
            ('{"answer":[],"answer":[1,2]}', True, True, 1., False),
            ('{"answer":[1.0,2]}', True, True, 1., False),
            ('{"answer":[1.0000000005,2]}', True, True, 1., False),
            ('{"answer":[1,2],"unit":"m"}', True, True, 1., False),
            ('{"answer":[2,1]}', False, True, .35, False),
            ("more " + valid, False, False, 0., False),
        ]:
            with self.subTest(text=text):
                old = verify_completion(task, text)
                self.assertEqual((old.exact_correct, old.no_extra_text), (exact, clean))
                self.assertAlmostEqual(old.reward, reward)
                self.assertEqual(sorted_answer(text, [2, 1]), revised)
        self.assertTrue(sorted_answer(valid.ljust(256), [2, 1]))
        self.assertFalse(sorted_answer(valid.ljust(257), [2, 1]))
        self.assertFalse(sorted_answer(valid, [2, 1, 1]))


class BonusTests(unittest.TestCase):
    def test_survey_group_and_appended_reply(self):
        # Work in tenths and compute variance from exact second moments.
        for extra in (False, True):
            r = [11]*11 + [1]*3 + [0]*2 + ([10] if extra else [])
            mu = Fraction(sum(r), len(r))
            sigma = sqrt(Fraction(sum(x*x for x in r), len(r)) - mu**2)
            mean, sd, weights = walkthrough(extra)
            self.assertAlmostEqual(mean, float(mu/10), delta=1e-14)
            self.assertAlmostEqual(sd, sigma/10, delta=1e-14)
            for x, z in zip(r, weights, strict=True):
                self.assertAlmostEqual(z, (x-mu)/sigma, delta=1e-14)

    def test_affine_identity_on_the_menu(self):
        r = payments(game())
        self.assertEqual(r["bonus"], (1.1, .1, .1, 1.))
        for v, n in zip(r["count"], (6, 2, 1, 36), strict=True):
            self.assertAlmostEqual(v, log(n))
        combined = add(r["loose"], r["length"], 1.)
        self.assertEqual(combined, tuple(1+x for x in r["strict"]))
        self.assertEqual(standard(combined), standard(r["strict"]))
        self.assertNotEqual(standard(r["bonus"]), standard(r["strict"]))

    def test_bonus_breaks_a_tie_at_any_positive_scale(self):
        r = payments(game())
        for w in (0., .0001, .1, 1., 2.):
            raw = add(r["loose"], r["length"], w)
            z = standard([raw[0]]*7 + [raw[3]])
            expected = [1/sqrt(7)]*7 + [-sqrt(7)] if w else [0.]*8
            for a, b in zip(z, expected, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)
