import csv
import json
from pathlib import Path
import re
import unittest
from zipfile import ZipFile

from scripts.sources import PTFS, SAIM, SURVEY, ROOT, verify

BOOK = ROOT / "book/saim"
TEX = BOOK / "latex_book_skeleton"


class BookTests(unittest.TestCase):
    def test_source_snapshots(self):
        verify()
        with ZipFile(PTFS) as archive:
            self.assertEqual(archive.comment, b"da41a4f1ccb0976b6fc8ed3ae616a1c68b8fa954")
            for rel in ("__init__.py", "io.py", "schemas.py", "tasks/__init__.py",
                        "tasks/generate.py", "tasks/verifier.py"):
                path = ROOT / "src/ptfs" / rel
                original = archive.read("ptfs/" + path.relative_to(ROOT).as_posix())
                self.assertEqual(path.read_bytes(), original, path.name)

    def test_saim_design(self):
        with ZipFile(SAIM) as archive:
            for name in archive.namelist():
                if name.endswith("/"):
                    continue
                if name in ("saim-book.sty", "shared/metadata.tex") or name.startswith(
                        ("shared/components/", "shared/brand/")):
                    self.assertEqual((TEX / name).read_bytes(), archive.read(name), name)

    def test_import_map(self):
        with ZipFile(SURVEY) as archive:
            prefix = SURVEY.stem + "/"
            files = [name.removeprefix(prefix) for name in archive.namelist()
                     if name.startswith(prefix) and not name.endswith("/")]
        with (ROOT / "docs/import-map.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertCountEqual([row["source"] for row in rows], files)
        self.assertEqual(len(files), 46)
        units = [r["unit"] for r in rows if r["source"].startswith("sections/")]
        self.assertEqual(units, ["abstract"] + list(map(str, range(1, 16))) + list("ABCDEFGH"))
        targets = {f"{i:02}" for i in range(1, 13)} | set("ABCDEFGH") | {"refs", "front", "archive"}
        for row in rows:
            self.assertTrue(all(row.values()))
            self.assertTrue(set(row["targets"].split()) <= targets)

    def test_ptfs_historical_map(self):
        with ZipFile(PTFS) as archive:
            files = [name.removeprefix("ptfs/") for name in archive.namelist()
                     if re.match(r"ptfs/book/(chapters|appendices|figures|tables|reference)/.+", name)
                     and not name.endswith("/")]
        with (ROOT / "docs/ptfs-import-map.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertCountEqual([row["source"] for row in rows], files)
        targets = {f"{i:02}" for i in range(1, 13)} | set("BCDEF") | {"refs", "front"}
        for row in rows:
            self.assertTrue(all(row.values()))
            self.assertTrue(set(row["targets"].split()) <= targets)

    def test_plan_matches_reader(self):
        plan = json.loads((TEX / "authoring/BOOK_PARAMETERS.json").read_text())
        with (BOOK / "section_data/section_status.csv").open() as stream:
            steps = list(csv.DictReader(stream))
        self.assertEqual([(s["chapter"], s["step"]) for s in steps],
                         [(f"{c:02}", f"{n:02}") for c in range(1, plan["chapters_planned"] + 1)
                          for n in range(1, plan["sections_per_chapter"] + 1)])
        for row in steps:
            if row["chapter"] in plan["draft_chapters"]:
                self.assertEqual(row["status"], "draft")
                self.assertTrue((BOOK / row["program"]).is_file())
                self.assertTrue(Path(row["program"]).name.startswith("step_" + row["step"]))
            else:
                self.assertEqual((row["status"], row["program"]), ("planned", ""))
        inputs = re.findall(r"\\input\{chapters/ch(\d+)/chapter.tex\}", (TEX / "main.tex").read_text())
        self.assertEqual(inputs, plan["draft_chapters"])
        for chapter in inputs:
            source = TEX / "chapters" / ("ch" + chapter) / "chapter.tex"
            self.assertEqual(source.read_text().count("/sections/"), plan["sections_per_chapter"])

    def test_linked_solutions(self):
        text = "\n".join(path.read_text() for path in (TEX / "chapters").rglob("*.tex"))
        problems = re.findall(r"\\label\{ex:([\w-]+)\}", text)
        plan = json.loads((TEX / "authoring/BOOK_PARAMETERS.json").read_text())
        self.assertEqual(len(problems), plan["exercises_per_chapter"] * len(plan["draft_chapters"]))
        self.assertEqual(len(set(problems)), len(problems))
        for expression in [r"\\label\{sol:([\w-]+)\}", r"\\hyperref\[ex:([\w-]+)\]",
                           r"\\hyperref\[sol:([\w-]+)\]"]:
            self.assertCountEqual(problems, re.findall(expression, text))
