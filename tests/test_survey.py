"""Guard the manuscript selection, reading copy and source locations."""
from collections import Counter, defaultdict
import csv
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts.sources import ROOT, SURVEY, expand
from scripts.survey_figure import package
from scripts.survey_index import INDEX, MAP, render


class SurveyTests(unittest.TestCase):
    def test_only_named_edition_and_preserve_edits(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp).resolve() / "survey"
            expand(SURVEY, SURVEY.stem, dest)
            with ZipFile(SURVEY) as z:
                prefix = SURVEY.stem + "/"
                expected = {p[len(prefix):]: z.read(p) for p in z.namelist()
                            if p.startswith(prefix) and not p.endswith("/")}
            actual = {p.relative_to(dest).as_posix(): p.read_bytes()
                      for p in dest.rglob("*") if p.is_file()}
            self.assertEqual(actual, expected)
            (dest / "main.tex").write_text("local changes")
            with self.assertRaisesRegex(ValueError, "Preserving changed"):
                expand(SURVEY, SURVEY.stem, dest)
            self.assertEqual((dest / "main.tex").read_text(), "local changes")

    def test_survey_figure_preserves_sections_and_anchors(self):
        intro = "sections/01_introduction.tex"
        figure = "figures/post-training-map.tex"
        with TemporaryDirectory() as tmp:
            with ZipFile(package(Path(tmp) / "revised.zip")) as archive:
                revised = {p: archive.read(p) for p in archive.namelist()}
        with ZipFile(SURVEY) as archive:
            prefix = SURVEY.stem + "/"
            original = {p[len(prefix):]: archive.read(p) for p in archive.namelist()
                        if p.startswith(prefix) and not p.endswith("/")}
        shared = ROOT / "book/saim/latex_book_skeleton/shared"
        self.assertEqual(revised.pop(figure), (shared / figure).read_bytes())
        old, new = original.pop(intro).decode(), revised.pop(intro).decode()
        self.assertEqual(original, revised)
        for expr in (r"\\label\{([^}]+)\}", r"\\cite[pt]\{([^}]+)\}",
                     r"\\Cref\{([^}]+)\}"):
            self.assertLessEqual(set(re.findall(expr, old)), set(re.findall(expr, new)))
        self.assertEqual(new.count(r"\label{fig:taxonomy}"), 1)
        self.assertEqual(new.count(r"\input{figures/post-training-map}"), 1)
        self.assertNotIn(r"\begin{landscape}", new)

    def test_reject_escape_and_symlink(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            source = base / "input.zip"
            with ZipFile(source, "w") as z:
                z.writestr("selected/../escape", "outside")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                expand(source, "selected", base / "reading")
            self.assertFalse((base / "escape").exists())
            (base / "reading").symlink_to(base, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "Symlink"):
                expand(SURVEY, SURVEY.stem, base / "reading")
            self.assertFalse((base / "main.tex").exists())

    def test_index_coverage_and_links(self):
        self.assertEqual(INDEX.read_text(encoding="utf-8"), render())
        with MAP.open(encoding="utf-8") as stream:
            mapping = {r["source"]: r for r in csv.DictReader(stream)}
        with INDEX.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        counts = Counter(row["kind"] for row in rows)
        for kind, count in {
            "section": 23, "subsection": 118, "subsubsection": 8, "label": 137,
            "figure": 10, "table": 16, "proof": 4, "proposition": 4, "algorithm": 2,
            "includegraphics": 6, "tikzpicture": 7, "equation": 70, "bibkey": 85,
        }.items():
            self.assertEqual(counts[kind], count, kind)
        self.assertEqual(counts["citet"] + counts["citep"], 244)
        by_kind = defaultdict(set)
        for row in rows:
            by_kind[row["kind"]].add(row["identifier"])
            file = mapping[row["source"]]
            self.assertGreater(int(row["line"]), 0)
            if row["kind"] != "bibkey":
                self.assertTrue(set(row["targets"].split()) <= set(file["targets"].split()))
        self.assertEqual(len(by_kind["label"]), counts["label"])
        self.assertTrue(by_kind["Cref"] | by_kind["eqref"] <= by_kind["label"])
        cites = by_kind["citet"] | by_kind["citep"]
        self.assertTrue(cites <= by_kind["bibkey"])
        self.assertEqual(by_kind["bibkey"] - cites, {"wang2023selfinstruct", "xu2024wizardlm"})
        self.assertEqual(by_kind["includegraphics"],
                         {name for name in mapping if name.startswith("figures/") and name.endswith(".png")})
        self.assertEqual([r["source"] for r in rows if r["kind"] in ("section", "abstract")],
                         [s for s in mapping if s.startswith("sections/")])
        self.assertEqual([r["targets"] for r in rows if r["kind"] == "subsection" and
                          r["unit"].startswith("E.")],
                         ["01 D", "01 02", "01 03 05 12", "01 06", "06", "07 08", "10", "08"])
