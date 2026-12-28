"""Stress the assumptions behind the executable listings of Chapters 10–12."""
from copy import deepcopy
import json
from math import exp, fsum, inf, log, nan
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

BOOK = Path(__file__).resolve().parents[1]/"book/saim"
sys.path.insert(0,str(BOOK/"ch12/01_main-chapter-code"))
from step_01_protocol import R, S, T, U, brier
from step_01_records import judgments
from step_03_judge import labels, swap
from step_04_fit import edges, fit, loss, tilt
from step_05_rounds import H, judge, spin
from step_01_lineage import kl
from step_02_filter import best, winners
from step_03_distill import chain, soften
from step_04_mixed import retrain
from step_05_recipes import STAGES, audit as audit_recipes
from step_06_train import extend, fresh, restore, save
from step_02_paired import replay, SOURCE
from step_03_pressure import best_of, stationary
from step_04_costs import bill, charges, cheaper, length, match
from step_05_transfer import law
from step_06_decide import audit, table


class BallotsAndLogits(unittest.TestCase):
    def test_reversal_holds_rubric_and_row_numbers_fixed(self):
        saved = json.loads((BOOK/"reference/ch10/judges.json").read_text())
        with TemporaryDirectory() as directory:
            path = Path(directory)/"judges.json"
            for old,new in (("a five-year-old","a physicist"),("1. ","2. ")):
                data = deepcopy(saved)
                reverse = data["batches"][1]
                reverse["prompt"] = reverse["prompt"].replace(old,new,1)
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    judgments(path)

    def test_missing_ballot_entry_is_not_a_draw(self):
        first,second = judgments()
        votes = first[0]
        missing = {k:v for k,v in votes.items() if k!="MO"}
        for bad in (missing, dict(votes,MO="I"), dict(missing,MI="M")):
            with self.assertRaises(ValueError):
                labels(((bad,*first[1:]),second))
        with self.assertRaises(ValueError):
            labels(())
        self.assertEqual(labels(iter((second,first))),labels())

    def test_slot_effect_needs_finite_log_odds(self):
        self.assertEqual(swap(1e308,-1e308)[:2],(1e308,0.))
        for value in (inf,-inf,nan):
            with self.assertRaises(ValueError):
                swap(value,1.)
            with self.assertRaises(ValueError):
                swap(1.,value)

    def test_direct_update_survives_probability_underflow(self):
        # Symmetry keeps two equal score maxima. Their probability ratio
        # must still equal the prior ratio as the other replies disappear.
        rows = [(0,2,.75,.5),(1,2,.75,.5)]
        p = fit(rows,S,beta=1e-4,steps=64)
        self.assertEqual(p[2:],(0.,0.))
        self.assertAlmostEqual(p[0],S[0]/(S[0]+S[1]),delta=2e-12)
        # Every iteration must see all rows, even when supplied as an iterator.
        data = edges()
        self.assertEqual(fit(iter(data),steps=5),fit(data,steps=5))
        self.assertAlmostEqual(loss([40.,0.,0.,0.],[(0,1,1.,1.)]),exp(-40),delta=1e-32)

    def test_positive_support_and_finite_scales(self):
        for value in (nan,inf):
            for fn,args in ((fit,(edges(),S,value)), (tilt,(S,U,value)),
                            (judge,(S,value)), (spin,(S,H,value))):
                with self.assertRaises(ValueError):
                    fn(*args)
        for ref in ((nan,*S[1:]),tuple(v/2 for v in S),(.25,.25,.5)):
            with self.assertRaises(ValueError):
                fit(edges(),ref)


class StudentAndRestart(unittest.TestCase):
    def test_very_small_positive_masses_are_still_in_support(self):
        tiny = 5e-324
        p = (tiny,1.,tiny,tiny)
        self.assertEqual(kl((1.,0.),(tiny,1.)),-log(tiny))
        # At scale one, SPIN must return the demonstration law in one step.
        for x,y in zip(spin(p,scale=1.),H):
            self.assertAlmostEqual(x,y,delta=1e-13)
        self.assertEqual(soften(T,tiny),(1.,0.,0.,0.))
        # At a zero-mass opening the conditional law there is unnecessary.
        q = (0.,.5,.5,0.)
        self.assertEqual(chain(q,S),kl(q,S))
        self.assertEqual(chain(S,q),inf)

    def test_common_winner_law_requires_common_inputs(self):
        for p in (S,T,(0.,.25,.75,0.)):
            for k in (1,4,1024):
                a,b = best(p,k),best_of(p,k,U)
                self.assertEqual(a,b)
                self.assertAlmostEqual(fsum(a),1.)
        for p in ((.1,.2,.3,.1),(.4,.5,.2,-.1),(nan,.1,.2,.7)):
            for fn,args in ((best,(p,4)),(best_of,(p,4,R)),(length,(p,))):
                with self.assertRaises(ValueError):
                    fn(*args)
        with self.assertRaises(ValueError):
            winners("M",True)
        with self.assertRaises(ValueError):
            best_of(S,4,(1.,2.,3.,nan))
        with self.assertRaises(ValueError):
            stationary((.5,.5,0.,0.))
        # At a rare pass the continuous optimum approaches -1/log(1-d).
        self.assertAlmostEqual(stationary((1e-20,.25,.25,.5)),1/log(2))
        self.assertAlmostEqual(stationary((1e-20,.5,.5,1e-20))*1e-20,log(2))

    def test_prior_strength_and_on_policy_source(self):
        for value in (nan,inf):
            with self.assertRaises(ValueError):
                retrain(S,"MO",value)
        for edit in ({"data":"teacher"},{"signal":"logits"}):
            with self.assertRaises(ValueError):
                audit_recipes([r._replace(**edit) if r.name=="Q3-RL" else r for r in STAGES])

    def test_digest_can_cover_invalid_updates(self):
        original = extend(fresh(),1)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"checkpoint.json"
            for column,value in ((2,False),(3,"M"),(4,"D"),(5,[.5,.5,0.])):
                state = deepcopy(original)
                state["history"][0][column] = value
                save(state,path)
                with self.assertRaises(ValueError):
                    restore(path)
            state = deepcopy(original)
            row = next(x for x in state["history"] if x[1]=="filter")
            row[4] = "I"*8 if row[4]!="I"*8 else "M"*8
            save(state,path)
            with self.assertRaises(ValueError):
                restore(path)

    def test_replay_checks_the_last_published_decimal(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"checkpoint.json").write_bytes((SOURCE/"checkpoint.json").read_bytes())
            lines = (SOURCE/"students.csv").read_text().splitlines()
            fields = lines[1].split(",")
            j = lines[0].split(",").index("M")
            fields[j] = f"{float(fields[j])+1e-10:.10f}"
            lines[1] = ",".join(fields)
            (root/"students.csv").write_text("\n".join(lines)+"\n")
            with self.assertRaisesRegex(ValueError,"student changed"):
                replay(root)


class Evaluation(unittest.TestCase):
    def test_valid_forecast_and_target(self):
        for p,target in ((S,"X"),((.4,.4,.4,.4),"M"),((nan,*S[1:]),"M")):
            with self.assertRaises(ValueError):
                brier(p,target)
        for p in (tuple(2*v for v in S),(nan,*S[1:])):
            with self.assertRaises(ValueError):
                law(p,"child")
        with self.assertRaises(ValueError):
            law(S,"child",ice_shift=inf)

    def test_charges_and_rare_success_mixture(self):
        with self.assertRaises(ValueError):
            charges("misspelling")
        for fn in (bill,cheaper):
            with self.assertRaises(ValueError):
                fn(1.,nan,2.)
        for p in (1e-20,1e-10,.25):
            # Sum disjoint first-success events under a fair cap coin.
            target = p+p*(1-p)+.5*p*(1-p)**2
            self.assertAlmostEqual(match(p,target),.5,delta=2e-15)

    def test_complete_keys_with_wrong_request_or_scores(self):
        rows = list(audit())
        for j,value in ((1,False),(5,"student"),(6,"ice"),(7,"D"),
                        (8,nan),(-3,.125),(-2,1.),(-1,nan)):
            first = list(rows[0])
            first[j] = value
            with self.assertRaises(ValueError):
                table([tuple(first),*rows[1:]])
