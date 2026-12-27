"""Independent checks on the four-reply PPO example and its failure cases."""
import json
from math import exp, fsum, log, nan, prod, sqrt
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

BOOK = Path(__file__).resolve().parents[1] / "book/saim"
sys.path.insert(0, str(BOOK / "ch05/01_main-chapter-code"))
from step_01_roles import TAGS, game, logits
from step_02_rollouts import collect, ratios, record
from step_03_returns import oracle, prepare
from step_04_clip import fork_curve, loss, term
from step_05_train import Config, advance, restore, rollout, save, start, train_round


def divergence(p, q):
    return fsum(x*log(x/y) for x, y in zip(p, q, strict=True))


def objective(task, p, beta=1.):
    return fsum(x*r for x, r in zip(p, task.r)) - beta*divergence(p, task.q)


def difference(f, x, h=1e-5):
    for i in range(len(x)):
        plus, minus = list(x), list(x)
        plus[i] += h
        minus[i] -= h
        yield (f(plus)-f(minus))/(2*h)


class PPOTests(unittest.TestCase):
    def setUp(self):
        self.task = game()
        self.b = (.50, .25, .15, .10)
        self.p = (.25, .50, .07, .18)

    def close(self, a, b, tol=1e-12):
        for x, y in zip(a, b, strict=True):
            self.assertAlmostEqual(x, y, delta=tol)

    def test_previous_chapter_values_and_every_advantage(self):
        saved = json.loads((BOOK / "reference/ch04/control.json").read_text())
        for tag in TAGS:
            task = game(tag)
            for j, path in enumerate(saved["tags"][tag]["paths"]):
                row = record(task, task.q, task.initial, j)
                self.close(row.values, path["values"])
                ex = prepare(task, row, 0.)
                self.close(ex.adv, path["advantages"])
                self.close(ex.pay, path["rewards"])
        saved["tags"]["child"]["paths"][0]["advantages"][0] += .01
        with patch("step_01_roles.json") as loader:
            loader.loads.return_value = saved
            with self.assertRaises(ValueError):
                game()

    def test_rollout_ratios_use_the_recorded_policy(self):
        task, b, p = self.task, self.b, self.p
        for j, path in enumerate(task.tokens):
            row = record(task, b, task.initial, j)
            n = len(path)
            self.assertEqual(row.tokens[:n], path)
            self.assertEqual(row.mask, (1,)*n + (0,)*(7-n))
            self.assertTrue(row.terminal and not row.truncated)
            self.assertEqual(ratios(b, row), (1.,)*n)
            self.assertAlmostEqual(exp(sum(row.old)), b[j])
            self.assertAlmostEqual(exp(sum(row.ref)), task.q[j])
            self.assertAlmostEqual(prod(ratios(p, row)), p[j]/b[j])
            self.assertNotAlmostEqual(prod(ratios(p, row)), p[j]/task.q[j])
            self.assertEqual(ratios(p, row)[2:], (1.,)*(n-2))

    def test_cut_bootstraps_and_masks_unsampled_actions(self):
        task, q, v = self.task, self.task.q, self.task.initial
        for j in (0, 3):
            row = record(task, q, v, j, limit=1)
            self.assertTrue(row.truncated and not row.terminal)
            ex = prepare(task, row, .95)
            self.close(ex.pay, [0.])
            self.close(ex.targets, [v[1]])
            grad = loss(logits(q), v, [ex])
            self.assertEqual(grad.decisions, 1)
            self.close(grad.actor[3:], [0., 0.])
            self.assertGreater(grad.actor[0], 0.)
            bad = prepare(task, row._replace(values=(v[0], 0.)), .95)
            self.assertLess(loss(logits(q), v, [bad]).actor[0], 0.)
        stop = record(task, q, v, 0, limit=6)
        cut = record(task, q, v, 3, limit=6)
        self.assertEqual(stop.mask, cut.mask)
        self.assertTrue(stop.terminal and cut.truncated)
        self.assertEqual(prepare(task, stop, 1.).pay[-1], task.r[0])
        self.assertEqual(prepare(task, cut, 1.).pay[-1], 0.)
        self.assertEqual(prepare(task, cut, 1.).targets[-1], task.r[3])
        for limit in (0, 8):
            with self.assertRaises(ValueError):
                record(task, q, v, 0, limit=limit)

    def test_shaping_includes_stop_and_ignores_nonfinite_padding(self):
        task, b = self.task, self.b
        row = record(task, b, oracle(task, b), 0)
        # A controlled stop log ratio to test an otherwise forced transition.
        row = row._replace(old=row.old[:5]+(-.12, nan), ref=row.ref[:5]+(-.42, nan))
        ex = prepare(task, row, 1., beta=.25)
        self.assertEqual(len(ex.pay), 6)
        self.assertAlmostEqual(ex.pay[-1], task.r[0]-.25*.30)
        self.assertAlmostEqual(ex.targets[0], task.r[0]-.25*(log(b[0]/task.q[0])+.30))
        self.assertEqual(len(ratios(b, row)), 6)

    def test_shaped_advantages_recover_the_exact_policy_gradient(self):
        task = self.task
        for b, beta in ((task.q, 1.), (self.b, .4), (task.star, 1.)):
            v = oracle(task, b, beta)
            self.assertAlmostEqual(v[0], objective(task, b, beta))
            returns = [r-beta*log(w/q) for r, w, q in zip(task.r, b, task.q)]
            m, o, i, d = b
            h = m+d
            tail = (m*returns[0]+d*returns[3])/h
            g = (h*(tail-v[0]), o*(returns[1]-v[0]), i*(returns[2]-v[0]),
                 m*(returns[0]-tail), d*(returns[3]-tail))
            for lam in (0., .95, 1.):
                rows = [prepare(task, record(task, b, v, j), lam, beta) for j in range(4)]
                self.close([sum(ex.pay) for ex in rows], returns)
                steps = [loss(logits(b), v, [ex]) for ex in rows]
                self.close([fsum(w*s.actor[k] for w, s in zip(b, steps))
                            for k in range(5)], g)

    def test_regularized_performance_difference_includes_prefix_shift(self):
        task, b, p = self.task, self.b, self.p
        beta = .6
        critic = oracle(task, b, beta)
        old = [prepare(task, record(task, b, critic, j), 0., beta) for j in range(4)]
        local = fsum(w*sum(x*a for x, a in zip(ratios(p, ex.row), ex.adv))
                     for w, ex in zip(b, old))
        hp, hb = p[0]+p[3], b[0]+b[3]
        correction = (hp-hb)*sum(p[j]*old[j].adv[1] for j in (0, 3))/hp
        self.assertGreater(abs(correction), .01)
        self.assertAlmostEqual(objective(task, p, beta)-objective(task, b, beta),
                               local + correction - beta*divergence(p, b), delta=1e-12)

    def test_sign_clipping_and_two_plateau_policies(self):
        for ratio in (.5, 1., 1.6):
            for a in (-2., 0., 3.):
                value, slope = term(ratio, a, .2)
                self.assertAlmostEqual(value, min(ratio*a, min(1.2, max(.8, ratio))*a))
                self.assertEqual(slope, 0. if value < ratio*a else a)
        gain, slope, delta = fork_curve(self.task, .23)
        other, flat, worse = fork_curve(self.task, .60)
        self.assertAlmostEqual(gain, other)
        self.assertEqual(slope, 0.)
        self.assertEqual(flat, 0.)
        self.assertGreater(delta, 0.)
        self.assertLess(worse, 0.)

    def test_mixed_minibatch_gradients_and_reductions(self):
        task, b = self.task, self.b
        v = (1.4, 1.65)
        batch = [prepare(task, record(task, b, task.initial, j), .95)
                 for j in (3, 1, 1, 2, 0)]
        z = logits(self.p)
        def evaluate(x):
            return loss(x[:5], x[5:], batch, entropy=.03, replay=.1)
        step = evaluate(z+v)
        self.assertEqual(step.decisions, 7)
        self.assertGreater(step.outside, step.flat)
        self.assertGreater(step.flat, 0)
        self.close(step.actor+step.critic,
                   difference(lambda x: evaluate(x).objective, z+v), 1e-9)
        twice = loss(z, v, batch*2, entropy=.03, replay=.1)
        self.close(step.actor+step.critic, twice.actor+twice.critic)
        self.assertAlmostEqual(step.objective, twice.objective)
        self.assertAlmostEqual(step.entropy, twice.entropy)
        self.assertAlmostEqual(step.value_loss, twice.value_loss)

    def test_frozen_batch_and_joint_gradient_cap(self):
        task, cfg = self.task, Config(cap=.01)
        state = start(task)
        rows = rollout(task, state, cfg)
        grad = loss(state.z, state.v, rows)
        nxt, norm = advance(state, grad, cfg)
        self.assertGreater(norm, cfg.cap)
        step = [y-x for x, y in zip(state.z+state.v, nxt.z+nxt.v)]
        self.assertAlmostEqual(sqrt(sum(x*x for x in step)), cfg.rate*cfg.cap)
        self.close(step, [cfg.rate*cfg.cap*x/norm for x in grad.actor+grad.critic])
        loss(nxt.z, nxt.v, rows)
        self.assertEqual(rows, rollout(task, state, cfg))
        with self.assertRaises(ArithmeticError):
            advance(state, grad._replace(critic=(0., nan)), cfg)
        with self.assertRaises(ValueError):
            train_round(task, state, cfg._replace(mini=7))

    def test_swap_scorer_with_identical_draws(self):
        tasks = [self.task, game(rule="guard")]
        batches = [collect(t, t.q, t.initial, 32, 0) for t in tasks]
        self.assertEqual([r.tokens for r in batches[0]], [r.tokens for r in batches[1]])
        self.assertEqual(tasks[0].r[:3], tasks[1].r[:3])
        self.assertEqual(tasks[1].r[3], 0.)
        for task, batch, sign in zip(tasks, batches, [1, -1]):
            ex = [prepare(task, row, .95) for row in batch]
            self.assertGreater(sign*loss(logits(task.q), task.initial, ex).actor[4], 0.)

    def test_round_boundary_restart_includes_sampling_and_shuffling(self):
        task = self.task
        cfg = Config(seed=74, epochs=3, mini=4, entropy=.02, replay=.04)
        state, _ = train_round(task, start(task), cfg)
        expected = train_round(task, state, cfg)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"restart.json"
            save(path, task, state, cfg)
            self.assertEqual(train_round(*restore(path)), expected)
            data = json.loads(path.read_text())
            data["r"][3] = 0.
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                restore(path)
