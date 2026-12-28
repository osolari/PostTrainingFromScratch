"""Independent PPO replay and boundary checks for the Chapter 4–6 listings."""
import csv
from decimal import Decimal
import io
import json
from math import exp, fsum, inf, log, nan, sqrt
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
REF = BOOK / "reference"
sys.path.insert(0, str(BOOK / "ch06/01_main-chapter-code"))
from step_06_pipelines import ppo
from step_01_inverse import TRAIN
from step_02_edges import Edge, edges, risk
from step_03_margin import terms
from step_04_cache import caches, objective
from step_05_drift import runs
from step_01_roles import agrees, game
from step_02_scores import reinforce
from step_04_gae import gae
from step_05_gibbs import gibbs
from step_02_rollouts import record
from step_03_returns import prepare
from step_05_train import Config, restore, save, start, train_round
from step_06_pipeline import evaluate


def normalize(values):
    return tuple(x / fsum(values) for x in values)


def tilt(row, change):
    return normalize([x*exp(u) for x, u in zip(row, change, strict=True)])


def replay(q, arm, seed):
    """Update probabilities by exponential tilting after aggregating visit counts.

    No book trainer, sampler, GAE, loss, checkpoint state or schedule is used.
    Only the conditional SFT law, fixed equations and stream names are inputs.
    """
    h = q[0] + q[3]
    base = (h, q[1], q[2]), (q[0]/h, q[3]/h)
    root, fork = base
    r = (log(6), log(2), 0., 0. if arm == "guard" else log(36))
    v = (fsum(a*b for a, b in zip(q, r)), fork[0]*r[0] + fork[1]*r[3])
    p = q
    yield p, v
    for k in range(16):
        rng = Random(f"ppo:{seed}:{k}:draw")
        shuffle = Random(f"ppo:{seed}:{k}:order").shuffle
        cdf = [sum(p[:j]) for j in (1, 2, 3)]
        ids = [sum(u >= b for b in cdf) for u in (rng.random() for _ in range(32))]
        old, critic = (root, fork), v
        # Only after H can the first action have a future nonzero residual.
        second = [r[j] + log(base[1][i]/fork[i]) - v[1] for i, j in enumerate((0, 3))]
        opener = log(h/root[0]) + v[1] - v[0]
        first = (opener + .95*second[0], r[1]+log(q[1]/root[1])-v[0],
                 r[2]+log(q[2]/root[2])-v[0], opener + .95*second[1])
        order = list(range(32))
        for _ in range({"one": 1, "sixteen": 16}.get(arm, 4)):
            shuffle(order)
            for j in range(0, 32, 8):
                sample = [ids[i] for i in order[j:j+8]]
                g, dv = [], []
                for t, row in enumerate((root, fork)):
                    advantages = (first, second)[t]
                    choices = ((0, 1, 2, 0), (0, 1))[t]
                    leaves = ((0, 1, 2, 3), (0, 3))[t]
                    weighted = [0.]*len(row)
                    residual = 0.
                    for a, u, leaf in zip(choices, advantages, leaves, strict=True):
                        freq = sample.count(leaf)/8
                        residual += freq*(critic[t] + u - v[t])
                        ratio = row[a]/old[t][a]
                        clipped = min(1.2, max(.8, ratio))
                        if arm == "unclipped" or ratio*u <= clipped*u:
                            weighted[a] += freq*ratio*u
                    if arm == "mix":
                        for i in range(3 if t == 0 else 1):
                            weighted[i] += .1
                    g.extend(w - x*sum(weighted) for w, x in zip(weighted, row))
                    dv.append(residual)
                eta = .125/max(.5, sqrt(sum(x*x for x in g+dv)))
                root = tilt(root, [eta*x for x in g[:3]])
                fork = tilt(fork, [eta*x for x in g[3:]])
                v = tuple(a+eta*x for a, x in zip(v, dv))
        p = root[0]*fork[0], root[1], root[2], root[0]*fork[1]
        yield p, v


class ListingChecks(unittest.TestCase):
    def test_all_six_ppo_schedules_in_probability_coordinates(self):
        q = json.loads((REF / "ch04/control.json").read_text())["tags"]["child"]["reference"]
        with (REF / "ch05/study.csv").open() as source:
            study = {(r["arm"], int(r["seed"]), int(r["round"])): r for r in csv.DictReader(source)}
        for arm in ("one", "four", "sixteen", "unclipped", "guard", "mix"):
            for seed in range(16):
                for k, (p, v) in enumerate(replay(q, arm, seed)):
                    row = study.pop((arm, seed, k))
                    for x, y in zip((p[0], p[2], 6+p[3]), ("hit", "ice", "length")):
                        self.assertAlmostEqual(x, float(row[y]), delta=1e-11, msg=(arm, seed, k, y))
                if (arm, seed) == ("four", 0):
                    saved = json.loads((REF / "ch05/ppo.json").read_text())["state"]["v"]
                    for x, y in zip(v, saved, strict=True):
                        self.assertAlmostEqual(x, y, delta=1e-11)
        self.assertFalse(study)

    def test_gibbs_keeps_representable_mass_after_extreme_scaling(self):
        tiny = 1e-320
        a, b, c = gibbs((tiny, 1., 0.), (750., 0., 1000.), 1.)
        odds = Decimal(tiny) * Decimal(750).exp()
        self.assertAlmostEqual(b, float(1/(1+odds)), delta=1e-17)
        self.assertAlmostEqual(a+b, 1.)
        self.assertEqual(c, 0.)
        p = gibbs((.5, .5), (1e308, -1e308), 1e308)
        self.assertAlmostEqual(p[0]/p[1], exp(2))

    def test_reject_incomplete_scores_and_nonfinite_td(self):
        with self.assertRaises(ValueError):
            reinforce((.25,)*4, [1., 2., 3.])
        for r, v in [((nan,), (1., 0.)), ((1.,), (inf, 0.))]:
            with self.assertRaises(ValueError):
                gae(r, v, .95)

    def test_stop_cut_and_invalid_bootstrap(self):
        task = game()
        stop = record(task, task.q, task.initial, 0)
        cut = record(task, task.q, task.initial, 3, 6)
        self.assertEqual(stop.mask, cut.mask)
        self.assertEqual(prepare(task, cut, .95).targets[-1], task.r[3])
        for row in (stop._replace(truncated=True), cut._replace(terminal=True, truncated=False),
                    stop._replace(mask=(1, 1, 1, 1, 1, 0, 1)),
                    stop._replace(values=stop.values[:-1]+(1.,))):
            with self.assertRaises(ValueError):
                prepare(task, row, .95)
        self.assertFalse(agrees([False], (0.,)))
        self.assertFalse(agrees("MOID", list("MOID")))

    def test_evaluation_uses_logits_even_before_the_first_round(self):
        task = game()
        state = start(task)._replace(z=(0.,)*5)
        _, _, length, hit, clean, ice, _ = evaluate(task, task, state)
        self.assertEqual((length, hit, clean, ice), (6+1/6, 1/6, .5, 1/3))

    def test_checkpoint_requires_complete_settings_and_json_numbers(self):
        task, state, _ = restore(REF / "ch05/ppo.json")
        cfg = Config(eps=inf)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ppo.json"
            save(path, task, state, cfg)
            data = json.loads(path.read_text(), parse_constant=self.fail)
            self.assertEqual(train_round(*restore(path)), train_round(task, state, cfg))
            for key, value in (("cap", -1), ("seed", True), ("eps", nan), ("rate", inf)):
                changed = dict(data["config"])
                changed[key] = value
                path.write_text(json.dumps(dict(data, config=changed)))
                with self.assertRaises(ValueError):
                    restore(path)
            del data["config"]["seed"]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                restore(path)

    def test_one_shot_vote_streams_keep_both_readers(self):
        saved = caches()
        rows = (Edge("child", 0, 1, 1, 0), Edge("student", 0, 1, 0, 3))
        delta = (0.,)*5
        value, g = objective(delta, saved, iter(rows))
        self.assertAlmostEqual(value, log(2))
        self.assertAlmostEqual(g[0], .25)
        self.assertEqual(runs(saved, iter(rows)), runs(saved, rows))
        q = saved["child"].q
        self.assertAlmostEqual(risk(q, q, iter(rows[:1])), log(2))
        with self.assertRaises(ValueError):
            risk(q, q, rows)

    def test_decisive_counts_and_price(self):
        for n in (True, .5, nan):
            with self.assertRaises(ValueError):
                edges([TRAIN[0]._replace(wins=n)])
        for beta in (0., -.1, inf, nan):
            with self.assertRaises(ValueError):
                terms(.2, beta, 1, 0)

    def test_dpo_baseline_rejects_nonfinite_or_inconsistent_ppo_measurements(self):
        task, state, _ = restore(REF / "ch05/ppo.json")
        child = [e for e in edges() if e.tag == "child"]
        with (REF / "ch05/study.csv").open() as f:
            trials = [r for r in csv.DictReader(f) if r["arm"] == "four" and r["round"] == "16"]
        for field, bad in (("count", "nan"), ("kl", "NaN"), ("gap", "nan"), ("clean", "0")):
            stream = io.StringIO()
            writer = csv.DictWriter(stream, fieldnames=list(trials[0]))
            writer.writeheader()
            writer.writerows([dict(trials[0], **{field: bad}), *trials[1:]])
            stream.seek(0)
            with patch.object(Path, "open", return_value=stream), self.assertRaises(ValueError):
                ppo(task, state, child)
