"""Check the current inventory and optionally compare both preceding PDF proofs."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import io

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "output/pdf/Post-Training-from-Scratch.pdf"


def links(page):
    return [(link.get("nameddest"), link.get("page"), link.get("uri"))
            for link in page.get_links()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-prose", type=Path, help="end of C022")
    parser.add_argument("--before-layout", type=Path, help="end of C023")
    args = parser.parse_args()
    if bool(args.before_prose) != bool(args.before_layout):
        parser.error("supply both earlier proofs for the comparison")

    live = subprocess.check_output([sys.executable, ROOT / "reports/C017/check_pages.py"])
    entries = list(csv.DictReader(io.StringIO(live.decode("utf-8"))))
    with Path(__file__).with_name("pages.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert len(entries) == len(rows) == 438
    for row, entry in zip(rows, entries, strict=True):
        assert all(row[key] == value for key, value in entry.items()), row["PDF page"]
        assert row["Page review"].strip()
    assert sum(int(row["Internal links"]) for row in rows) == 1149
    prose, layout = [
        {int(row["PDF page"]) for row in rows if row[key] == "yes"}
        for key in ("Prose edit in C023", "Layout edit in C024")
    ]
    assert (len(prose), len(layout), len(prose & layout)) == (265, 77, 45)
    print("All 438 page notes match the typeset inventory.")
    if args.before_prose:
        with (pymupdf.open(args.before_prose) as earlier,
              pymupdf.open(args.before_layout) as previous, pymupdf.open(BOOK) as current):
            assert previous.get_toc() == current.get_toc()
            for n, (a, b, c) in enumerate(zip(earlier, previous, current, strict=True), 1):
                assert (a.get_text() != b.get_text()) == (n in prose), n
                assert (b.get_pixmap().digest != c.get_pixmap().digest) == (n in layout), n
                assert links(b) == links(c), n
        print("Confirmed 265 prose pages, 77 layout pages, 45 in both and unchanged links.")


if __name__ == "__main__":
    main()
