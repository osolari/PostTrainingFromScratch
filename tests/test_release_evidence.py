"""An export can only consume evidence. It cannot approve its own files."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import release_evidence as release
from scripts.pack_companion import companion_files, BOOK


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.site = self.root / "staging"
        self.site.mkdir()
        self.file = self.site / "table.html"
        self.file.write_bytes(b"table")
        self.input = self.root / "scores.csv"
        self.input.write_bytes(b"approved rows")
        self.entry = self.root / "site.json"
        for name in ("ROOT", "STORE"):
            change = patch.object(release, name, self.root)
            change.start()
            self.addCleanup(change.stop)
        release.record("site", [self.input], [self.file], self.site)

    def check_export(self):
        release.require("site", [self.input], self.site.iterdir(), self.site)

    def test_incomplete_missing_or_unapproved(self):
        self.check_export()
        good = json.loads(self.entry.read_bytes())
        for change in (dict(artifacts={}), dict(sources={}), dict(status="started"),
                       dict(kind="demonstration"), dict(rows=["measured", "demo"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.entry.write_text(json.dumps(good | change))
                self.check_export()
        self.entry.unlink()
        with self.assertRaises(ValueError):
            self.check_export()

    def test_stale_sources_or_artifacts(self):
        self.input.write_bytes(b"other data")
        with self.assertRaises(ValueError):
            self.check_export()
        self.input.write_bytes(b"approved rows")
        self.file.write_bytes(b"other table")
        with self.assertRaises(ValueError):
            self.check_export()
        self.file.unlink()
        with self.assertRaises(ValueError):
            self.check_export()

    def test_extra_files_and_empty_records(self):
        (self.site / "extra.csv").write_bytes(b"unrelated data")
        with self.assertRaises(ValueError):
            self.check_export()
        for inputs, outputs in (([], [self.file]), ([self.input], [])):
            with self.assertRaises(ValueError):
                release.record("site", inputs, outputs, self.site)

    def test_offline_tool_imports(self):
        # Isolate the reader tools from both site-packages and the old repository.
        subprocess.run([sys.executable, "-I", "-S", "-c",
                        "import sys; sys.path.insert(0, sys.argv[1]); "
                        "import run_chapter, run_record, audit_evaluation",
                        str(BOOK / "tools")], check=True, cwd=self.root)
        files = companion_files()
        self.assertEqual(len(set(files)), 193)
        self.assertEqual(len(set(files)), len(files))
        self.assertTrue(all(f.is_file() and f.is_relative_to(BOOK) for f in files))
