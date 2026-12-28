"""Cross-check the active 308 displays against the offline C021 audit."""
from collections import Counter
import csv
import unittest

from reports.C021.index_visuals import BOOK, HERE, chapter_note, reviewed, walk


class VisualInventory(unittest.TestCase):
    def test_no_omitted_or_duplicate_displays(self):
        with (HERE / "visuals.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        items = Counter(r["Item"] for r in rows)
        self.assertEqual(items, Counter(reviewed()))
        self.assertEqual(len(items), len(rows))
        self.assertEqual(Counter(s.split()[0] for s in items), {"Figure": 286, "Table": 22})
        changes = Counter(r["Item"].split()[0] for r in rows if r["Revised in C021"] == "yes")
        self.assertEqual(changes, {"Figure": 110, "Table": 14})
        active = list(walk())
        self.assertEqual(Counter(key for key, _ in active), Counter(r["Label"] for r in rows))
        self.assertEqual(len(dict(active)), len(rows))
        # A new section can move a line without changing the display's identity.
        sources = dict(active)
        for row in rows:
            kind, number = row["Item"].split()
            self.assertEqual(row["Review"], chapter_note(number))
            file = row["Source relative to LaTeX root"]
            self.assertEqual((kind, file, row["Read in context"]),
                             (*sources[row["Label"]][:2], sources[row["Label"]][3]))
            self.assertTrue((BOOK / file).is_file())
            self.assertRegex(number, r'^(I|[1-9]|1[012])[.][1-9][0-9]*$')
