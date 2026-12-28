"""Detect changes to a printed excerpt, its program, or the corresponding run."""
from collections import Counter
import csv
import unittest

from reports.C022.index_code import BOOK, HERE, excerpts, outputs, program_rows, reviewed


class CodeInventory(unittest.TestCase):
    def test_programs_and_transcripts(self):
        with (HERE/"programs.csv").open(newline="") as f:
            records = list(csv.DictReader(f))
        self.assertEqual(list(program_rows()), records)
        self.assertEqual(len(records), 72)
        self.assertEqual({BOOK/r["Program under book/saim"] for r in records},
                         set(BOOK.glob("ch*/01_main-chapter-code/step_*.py")))
        self.assertEqual({BOOK/r["Transcript under book/saim"] for r in records},
                         set((BOOK/"reference").glob("ch*/step_*.txt")))

    def test_printed_excerpts(self):
        programs = {r["Program"]: r for r in program_rows()}
        for fn, source, count, link in (
                ("listings.csv", excerpts, 154, "Program under book/saim"),
                ("outputs.csv", outputs, 158, "Transcript under book/saim")):
            with (HERE/fn).open(newline="") as f:
                saved = list(csv.DictReader(f))
            self.assertEqual(len(saved), count)
            self.assertEqual({r["Program"] for r in saved}, set(programs))
            for record in saved:
                self.assertLessEqual(int(record.pop("Printed page")), int(record.pop("PDF page")))
                self.assertEqual(record[link], programs[record["Program"]][link])
            self.assertEqual(list(source()), saved)

    def test_individual_reviews(self):
        expected = [f"Program {r['Program']}" for r in program_rows()]
        expected += [f"Listing {r['Listing']}" for r in excerpts()]
        self.assertEqual(Counter(reviewed()), Counter(expected))
        self.assertEqual(len(set(expected)), 226)
