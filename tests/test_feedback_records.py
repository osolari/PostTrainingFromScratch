"""Replay Chapter 9 pairs, the two recorded calls and both masked updates."""
from collections import Counter
import csv
import json
from math import exp, fsum, log
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
sys.path.insert(0, str(BOOK / "ch10/01_main-chapter-code"))
from step_01_records import WORDS, counts, decode, judgments, load, pair, split
from step_02_revise import reference, revise, update
from step_03_judge import conditional, labels, sigmoid, swap
from step_01_model import PLAIN, TECH, ICE, ROWS, VOCAB, distribution
from step_01_votes import parent
from step_02_score import score
from step_04_gradient import gradient

POOLS = BOOK / "reference/ch09/pools.csv"
CALLS = BOOK / "reference/ch10/judges.json"
MENU = {"M": PLAIN, "O": TECH, "I": ICE, "D": "Air " + PLAIN}


class FrozenPairs(unittest.TestCase):
    def test_source_rows_and_partitions(self):
        with POOLS.open(newline="") as f:
            header, *rows = csv.reader(f)
        self.assertEqual(header[:4], ["policy", "seed", "trial", "fresh"])
        records = load()
        self.assertEqual(len(records), 6144)
        for (arm, seed, trial, _, *pool), r in zip(rows, records, strict=True):
            self.assertEqual(r, (arm, int(seed), int(trial), tuple(pool)))
            self.assertEqual(pair(r), pool[0][0] + pool[1][0])
        for arm in ("SFT", "count", "strict"):
            for audit, start in ((False, 0), (True, 64)):
                ids = {(arm, s, t) for s in range(16) for t in range(start, start+64)}
                cohort = split(arm, audit)
                self.assertEqual(len(cohort), len(ids))
                self.assertEqual({r[:3] for r in cohort}, ids)

    def test_multiplicities_and_note_removal(self):
        self.assertEqual(counts(split()), dict(MM=284, OO=92, II=20, DD=1,
                         MO=300, MI=192, MD=15, OI=102, OD=9, ID=9))
        self.assertEqual(counts(split(audit=True)), dict(MM=295, OO=96, II=22, DD=1,
                         MO=314, MI=161, MD=16, OI=98, OD=13, ID=8))
        sample = next(r for r in split() if (r.seed, r.trial) == (1, 36))
        self.assertEqual(sample.draws[:4], ("M3", "D4", "O4", "O3"))
        self.assertEqual(pair(sample), "MD")

    def test_missing_duplicate_or_bad_records(self):
        with POOLS.open(newline="") as f:
            reader = csv.reader(f)
            header, row = next(reader), next(reader)
        with TemporaryDirectory() as d:
            for i, records in enumerate(([row], [row, row], [row[:-1] + ["D5"]])):
                path = Path(d) / f"pool{i}.csv"
                with path.open("w", newline="") as f:
                    csv.writer(f).writerows([header, *records])
                with self.assertRaisesRegex(ValueError, "missing" if not i else "bad|duplicate"):
                    load(path)


class RecordedJudgments(unittest.TestCase):
    def test_order_and_identity(self):
        self.assertEqual(WORDS, MENU)
        first, second = json.loads(CALLS.read_text())["batches"]
        self.assertEqual(first["prompt"].splitlines()[0], second["prompt"].splitlines()[0])
        self.assertEqual(first["response"].splitlines()[0], "A B B A A B")
        self.assertEqual(second["response"].splitlines()[0], "B A A B B A")
        a, b = judgments()
        self.assertEqual(a[0], dict(MO="M", IM="M", DM="M", OI="O", DO="D", ID="D"))
        self.assertEqual(b[0], {k[::-1]: v for k, v in a[0].items()})
        self.assertEqual(labels(), dict(MO=5/6, MI=5/6, MD=5/6, OI=5/6, OD=1/6, ID=1/6))
        self.assertEqual(labels((b, a)), labels())

    def test_disagreement_and_tie_credit(self):
        raw, _ = json.loads(CALLS.read_text())["batches"]
        first, second = judgments()
        response = raw["response"].replace("A B B A A B", "B T B A T B")
        changed = decode(dict(raw, response=response))
        self.assertEqual(labels((changed, second)), dict(MO=.5, MI=2/3, MD=5/6,
                                                      OI=5/6, OD=1/3, ID=1/6))
        self.assertEqual(labels((first,))["MO"], .75)

    def test_broken_pairings(self):
        raw, _ = json.loads(CALLS.read_text())["batches"]
        with TemporaryDirectory() as d:
            path = Path(d) / "judge.json"
            path.write_text(json.dumps({"batches": [raw, raw]}))
            with self.assertRaises(ValueError):
                judgments(path)
        lines = raw["prompt"].splitlines()
        for prompt in (lines[:-1], lines[:-1]+[lines[1]]):
            with self.assertRaises(ValueError):
                decode(dict(raw, prompt="\n".join(prompt)))

    def test_invalid_judge_response_or_prompt(self):
        raw, _ = json.loads(CALLS.read_text())["batches"]
        question, answer = raw["prompt"], raw["response"]
        duplicate = question + "\n" + question.splitlines()[1]
        for prompt, response in (
            (duplicate, "A " + answer),
            (question.replace(" | ", " / ", 1), answer),
            (question.replace(TECH, "Unknown", 1), answer),
            (question, "X" + answer[1:]),
            (question, answer[2:]),
        ):
            with self.assertRaises(ValueError):
                decode({"prompt": prompt, "response": response})

    def test_critique_and_edit_contract(self):
        for record in judgments():
            for key, draft in MENU.items():
                self.assertEqual(revise(draft, record), PLAIN if key=="D" else draft)
        for critique, result in ((" ", PLAIN), ("ok", MENU["D"]), ("ok", TECH),
                                 ("ok", "Air spreads light blue around")):
            with self.assertRaises(ValueError):
                revise(MENU["D"], ({}, critique, result))


class MaskedRevision(unittest.TestCase):
    def test_both_updates_from_chapter_one_gradients(self):
        # Use a histogram of the original draws and one unmasked gradient per
        # distinct string. The stop counts once per occurrence, even on repeats.
        with POOLS.open(newline="") as f:
            raw = Counter(r[k][0] for r in csv.DictReader(f)
                          if r["policy"]=="SFT" and int(r["trial"])<64
                          for k in ("draw1", "draw2"))
        self.assertEqual(raw, dict(M=1075, O=595, I=343, D=35))
        base = parent()
        gradients = {k: gradient(base, "child", y) for k, y in MENU.items()}
        for edit in (False, True):
            hist = raw.copy()
            if edit:
                hist["M"] += hist.pop("D")
            n = sum(c * (1 + len(MENU[k].split())) for k, c in hist.items())
            model, targets, echoes = update(edit)
            self.assertEqual((targets, echoes), (n, 35))
            self.assertEqual(n, 12288 if edit else 12323)
            for row in ROWS:
                for v in VOCAB:
                    grad = fsum(c*gradients[k][row][v] for k, c in hist.items()) / n
                    self.assertAlmostEqual(model[row][v], base[row][v] - grad, delta=2e-14)
            self.assertEqual(model["student"], base["student"])
            p = [exp(score(model, "child", y)) for y in MENU.values()]
            self.assertAlmostEqual(fsum(p), .054379529166 if edit else .054350161449, places=12)
            self.assertAlmostEqual(p[3]/p[0], distribution(model, "child", "Air")["Air"])
            if edit:
                for mass, q in zip(p, reference(), strict=True):
                    self.assertAlmostEqual(q, mass/fsum(p))


class ChoiceProbabilities(unittest.TestCase):
    def test_token_conditional(self):
        for a, b in ((-.3, -1.5), (-1., -.6), (-2., -2.)):
            p = exp(a)/(exp(a)+exp(b))
            self.assertAlmostEqual(conditional(a,b), p)
            self.assertAlmostEqual(conditional(b,a), 1-p)
        self.assertAlmostEqual(conditional(-1000., -1001.), exp(1)/(1+exp(1)))
        self.assertEqual((sigmoid(-1000.), sigmoid(1000.)), (0., 1.))
        impossible = -float("inf")
        self.assertEqual(conditional(impossible, -1.), 0.)
        self.assertEqual(conditional(-1., impossible), 1.)
        for a, b in ((log(.6), log(.5)), (1000., -3000.), (float("nan"), -1.),
                     (impossible, impossible)):
            with self.assertRaises(ValueError):
                conditional(a, b)

    def test_position_and_reply_logits(self):
        for content, bias in ((.8,.4), (0.,2.), (-1.,.7), (1.2,0.)):
            first, reverse = content+bias, bias-content
            d, b, mean, pooled = swap(first, reverse)
            self.assertAlmostEqual(d, content)
            self.assertAlmostEqual(b, bias)
            self.assertAlmostEqual(mean, (.5/(1+exp(-first)) + .5/(1+exp(reverse))))
            self.assertAlmostEqual(pooled, 1/(1+exp(-content)))
            for actual, wanted in zip(swap(reverse, first), (-d, b, 1-mean, 1-pooled)):
                self.assertAlmostEqual(actual, wanted)
        self.assertNotAlmostEqual(*swap(1.2, -.4)[2:])
