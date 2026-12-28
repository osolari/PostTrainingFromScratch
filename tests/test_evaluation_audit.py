"""Negative controls and independent arithmetic for Chapter 12's optional audit."""
import csv
import json
from math import sqrt
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from book.saim.tools import audit_evaluation as audit


class EvaluationAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = json.loads((audit.REFERENCE / "suite.json").read_text())
        cls.path = audit.REFERENCE / "outcomes.csv"
        with cls.path.open(newline="") as file:
            cls.rows = list(csv.DictReader(file))

    def test_disjoint_ids_can_repeat_an_instruction(self):
        sky, _, ice = self.suite["cases"][:3]
        train = {"train-0": sky}
        for request in (sky, dict(sky, question=" WHY is  the\tSky BLUE? ")):
            self.assertEqual(audit.split_overlaps(train, {"test-0": request}),
                             dict(id=False, content=True, visible=True))
        self.assertEqual(audit.split_overlaps(train, {"test-0": ice}),
                         dict(id=False, content=False, visible=True))

    def test_sampled_contrast(self):
        # Independently count extra passing first letters in each block.
        extra = [2, 5, 2, 2, 4, 4, 1, 1, 1, 2, 6, 1, 4, 3, 3, 1]
        observed = audit.paired_differences(self.path, self.suite)
        self.assertEqual(observed, [x / 64 for x in extra])
        mean = sum(observed) / 16
        se = sqrt(sum((x - mean)**2 for x in observed) / (16 * 15))
        self.assertEqual(mean, 0.041015625)
        self.assertAlmostEqual(se, 0.0061968771011931215, places=15)
        self.assertEqual(audit.bootstrap(observed), (0.0302734375, 0.0537109375))

    def test_trim_ranks_when_adjacent_means_are_distinct(self):
        # The book's first-draw data have ties at both endpoints.
        sample = [16.0**(i-9) for i in range(10)]
        rng = Random(1729)
        sums = sorted(sum(sample[rng.randrange(10)] for _ in range(10))
                      for _ in range(2000))
        self.assertLess(sums[49], sums[50])
        self.assertLess(sums[1949], sums[1950])
        self.assertEqual(audit.bootstrap(sample), (sums[50] / 10, sums[1949] / 10))

    def evaluate(self, rows):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "outcomes.csv"
            with path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=self.rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            return audit.paired_differences(path, self.suite)

    def test_shuffled_rows_preserve_each_seed_difference(self):
        shuffled = self.rows.copy()
        Random(13).shuffle(shuffled)
        self.assertEqual(self.evaluate(shuffled), audit.paired_differences(self.path, self.suite))

    def test_key_grid_and_first_draw_are_checked_before_aggregation(self):
        rows = self.rows
        # Even an arm outside the contrast must have a complete block.
        with self.assertRaisesRegex(ValueError, "missing outcome key"):
            self.evaluate(rows[1:])
        with self.assertRaisesRegex(ValueError, "duplicate outcome key"):
            self.evaluate([rows[1], *rows[1:]])
        for field, value in (("arm", "other"), ("seed", "16"), ("trial", "64"),
                             ("first", "2"), ("first", "0"), ("draws", "MXMM")):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.evaluate([dict(rows[0], **{field: value}), *rows[1:]])

    def test_offline_cli_works_outside_repository(self):
        with TemporaryDirectory() as tmp:
            output = subprocess.check_output(
                [sys.executable, "-I", "-S", "-B", audit.__file__], cwd=tmp, text=True)
        self.assertIn("Mean: 0.041015625", output)
        self.assertIn("Paired SE: 0.0061968771", output)
        self.assertIn("0.0302734375 0.0537109375", output)


if __name__ == "__main__":
    unittest.main()
