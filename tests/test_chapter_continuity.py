"""Recompute the book's handoffs from the saved records, without trainer imports."""

from collections import Counter
import csv
import json
from math import exp, fsum, log, prod, sqrt
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "book" / "saim"
DATA = ROOT / "reference"


def rows(filename):
    with (DATA / filename).open() as file:
        yield from csv.DictReader(file)


def load(filename):
    return json.loads((DATA / filename).read_text())


def normalized(values):
    total = fsum(values)
    return [x / total for x in values]


def softmax(values):
    return normalized([exp(x) for x in values])


def bigram(tag):
    # Add the tag bias to each context row before normalization.
    checkpoint = load("ch02/sft_parent.json")
    table = dict(zip(checkpoint["rows"], checkpoint["weights"]))
    tokens = checkpoint["tokens"]
    return {
        name: dict(zip(tokens, softmax([a + b for a, b in zip(values, table[tag])])))
        for name, values in table.items()
        if name not in ("child", "student")
    }


def score(transitions, path):
    return prod(transitions[u][v] for u, v in zip(["<start>"] + path, path))


def realize(tag, paths, p):
    """Construct the positive leaf law of Section 4.2 via two finite rows."""
    if min(p) <= 0 or p[3] >= p[0]:
        raise ValueError("Unreachable with finite bigram logits")
    table = bigram(tag)
    first = paths[0][0]
    row = table[first]
    # Rescale the other fifteen probabilities to preserve their relative odds.
    ratio = p[3] / p[0]
    factor = (1 - ratio) / (1 - row[first])
    table[first] = {w: ratio if w == first else v * factor for w, v in row.items()}
    opening = table["<start>"]
    logits = {word: log(v) for word, v in opening.items()}
    for j, path in enumerate(paths[:3]):
        tail = prod(table[u][v] for u, v in zip(path, path[1:]))
        logits[path[0]] = log(p[j] / tail)
    table["<start>"] = dict(zip(logits, softmax(logits.values())))
    return normalized([score(table, path) for path in paths])


def revision_step(paths, frequencies):
    """Take one unit step using transition counts, with no padding or masks."""
    original = bigram("child")
    counts = {word: Counter() for word in original}
    for name, path in zip("MOID", paths):
        for u, v in zip(["<start>"] + path, path):
            counts[u][v] += frequencies[name]
    size = sum(row.total() for row in counts.values())
    # Each prediction changes its previous-word row AND the shared child row.
    step = {
        (u, v): (counts[u][v] - counts[u].total() * prob) / size
        for u, row in original.items()
        for v, prob in row.items()
    }
    bias = {v: fsum(step[u, v] for u in original) for v in original["<start>"]}
    updated = {}
    for u, row in original.items():
        logits = [log(prob) + step[u, v] + bias[v] for v, prob in row.items()]
        updated[u] = dict(zip(row, softmax(logits)))
    raw = [score(updated, path) for path in paths]
    return raw[0], normalized(raw)


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.control = load("ch04/control.json")["tags"]

    def test_the_three_denominators_in_the_reader_guide(self):
        for tag, record in self.control.items():
            paths = [r["tokens"] for r in record["paths"]]
            self.assertEqual([len(y) for y in paths], [6, 6, 6, 7])
            self.assertTrue(all(y[-1] == "<end>" for y in paths))
            self.assertEqual(paths[3], [paths[0][0]] + paths[0])
            raw = [score(bigram(tag), path) for path in paths]
            q = normalized(raw)
            self.assertAlmostEqual(fsum(raw), record["mass"], places=14)
            self.assertEqual(
                [round(v, 6) for v in (raw[0], fsum(raw), q[0], q[0] / (q[0] + q[3]))],
                [0.026509, 0.049563, 0.534866, 0.968654],
            )
            for value, frozen in zip(q, record["reference"]):
                self.assertAlmostEqual(value, frozen, places=14)

    def test_bigrams_and_dpo_minimizers(self):
        for tag, record in self.control.items():
            paths = [r["tokens"] for r in record["paths"]]
            q = record["reference"]
            ratios = [6, 2, 1]
            c = normalized([v * r for v, r in zip(q, ratios)])
            boundary = c[0] / (1 + c[0])
            self.assertAlmostEqual(boundary, 0.44816542, places=8)
            for t in (0.02, boundary - 0.00001, boundary + 0.00001, 0.60):
                p = [(1 - t) * r for r in c] + [t]
                for row in load("ch06/dpo.json")["rows"]:
                    if row["tag"] == tag:
                        i, j = row["i"], row["j"]
                        self.assertAlmostEqual(
                            p[i] * q[j] / (q[i] * p[j]), row["w"] / row["l"]
                        )
                if t < boundary:
                    for actual, target in zip(realize(tag, paths, p), p):
                        self.assertAlmostEqual(actual, target, places=13)
                else:
                    with self.assertRaises(ValueError):
                        realize(tag, paths, p)
            with self.assertRaises(ValueError):
                realize(tag, paths, [0.4, 0.1, 0.1, 0.4])

    def test_unattainable_optimum_in_reward_units(self):
        # At beta=1/2 the Gibbs law crosses the p_M=p_D boundary. Compare
        # direct evaluations of J at feasible laws to the analytic limit.
        q = self.control["child"]["reference"]
        r = [log(6), log(2), 0, log(36)]
        u = normalized([v * exp(2 * s) for v, s in zip(q, r)])

        def objective(p):
            return fsum(v * (s - 0.5 * log(v / w)) for v, w, s in zip(p, q, r))

        self.assertGreater(u[3], u[0])
        tie = sqrt(u[0] * u[3])
        v = normalized([tie, u[1], u[2], tie])
        gap = objective(u) - objective(v)
        self.assertAlmostEqual(gap, 0.0014109931663, places=12)
        self.assertAlmostEqual(gap, -0.5 * log(1 - (sqrt(u[3]) - sqrt(u[0])) ** 2))
        previous = float("inf")
        for epsilon in (0.1, 0.01, 0.001, 0.0001, 1e-6):
            p = [v[0] + epsilon, v[1], v[2], v[3] - epsilon]
            actual = objective(u) - objective(p)
            self.assertGreater(actual, gap)
            self.assertLess(actual, previous)
            previous = actual

    def test_same_batches_across_optimizers_and_verifier_swap(self):
        def panels(source, arm, time):
            panel = {}
            for row in rows(source):
                if row["arm"] != arm or int(row[time]) == 0:
                    continue
                key = int(row["seed"]), int(row[time])
                self.assertNotIn(key, panel)
                panel[key] = row
            self.assertEqual(
                set(panel), {(s, k) for s in range(16) for k in range(1, 17)}
            )
            return panel

        ppo = panels("ch05/study.csv", "four", "round")
        replay = panels("ch07/groups.csv", "PPO", "round")
        grpo = panels("ch07/groups.csv", "GRPO", "round")
        count = panels("ch08/swap.csv", "count", "block")
        for key, r in ppo.items():
            self.assertEqual(r["hit"], replay[key]["M"])
            self.assertAlmostEqual(
                float(r["length"]) - 6, float(replay[key]["D"]), places=10
            )
            for col in (
                "draws",
                "tokens",
                "steps",
                "caps",
                "flat",
                "M",
                "O",
                "I",
                "D",
                "kl",
            ):
                self.assertEqual(grpo[key][col], count[key][col], (key, col))

    def test_which_replies_taught_the_revised_model(self):
        drafts = [
            row[k][0]
            for row in rows("ch09/pools.csv")
            if row["policy"] == "SFT" and int(row["trial"]) < 64
            for k in ("draw1", "draw2")
        ]
        self.assertEqual(Counter(drafts), Counter(M=1075, O=595, I=343, D=35))
        revised = Counter("M" if x == "D" else x for x in drafts)
        self.assertEqual(revised, Counter(M=1110, O=595, I=343))
        self.assertEqual(6 * sum(revised.values()), 12288)
        self.assertEqual(sum(a != b for a, b in zip(drafts[::2], drafts[1::2])), 627)

        paths = [r["tokens"] for r in self.control["child"]["paths"]]
        before, p = revision_step(paths, Counter(drafts))
        after, s = revision_step(paths, revised)
        self.assertGreater(after, before)
        self.assertLess(s[0], p[0])
        self.assertEqual(
            [round(x, 8) for x in (before, after, p[0], s[0])],
            [0.03053397, 0.03054033, 0.56180082, 0.56161449],
        )
        for value, recorded in zip(
            s, load("ch11/checkpoint.json")["state"]["spec"]["reference"]
        ):
            self.assertAlmostEqual(value, recorded, places=13)

    def test_separation_of_all_final_opening_probabilities(self):
        s = load("ch11/checkpoint.json")["state"]["spec"]["reference"]
        e = s[3] / (s[3] + s[0])
        peak = (1 - e ** (1 / 3)) / (1 - e ** (4 / 3))
        self.assertEqual(round(peak, 4), 0.6941)
        intervals = []
        for arm in ("rl", "filter"):
            saved = [
                r
                for r in rows("ch11/students.csv")
                if r["arm"] == arm and r["round"] == "4"
            ]
            self.assertEqual(sorted(int(r["seed"]) for r in saved), list(range(16)))
            h = [float(r["M"]) + float(r["D"]) for r in saved]
            for v, record in zip(h, saved):
                self.assertAlmostEqual(e * v, float(record["D"]), places=9)
            intervals.extend((min(h), max(h)))
        self.assertEqual(
            [round(v, 4) for v in intervals], [0.7947, 0.8332, 0.8603, 0.8736]
        )
        points = [peak] + intervals
        rates = [(1 - e * h) ** 4 - (1 - h) ** 4 for h in points]
        self.assertTrue(all(x > y for x, y in zip(rates, rates[1:])))
        trials = [r for r in rows("ch12/outcomes.csv") if r["arm"] == "filter"]
        self.assertEqual(len(trials), 1024)
        missing = sum("M" not in r["draws"] for r in trials)
        rejected = sum("M" in r["draws"] and "D" in r["draws"] for r in trials)
        self.assertEqual((missing, rejected), (1, 96))
