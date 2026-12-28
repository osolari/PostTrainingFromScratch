"""The chapter receipt, a reviewed full replay and an incomplete run are distinct."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from book.saim.tools import run_record as rr


class RunRecords(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.record = self.root / "run"
        self.manifest = self.record / "manifest.json"
        self.environment = self.record / "environment.json"

    def test_chapter_with_and_without_record_in_standalone_companion(self):
        book = self.root / "book/saim"
        files = [rr.BOOK / f"tools/{name}.py" for name in ("run_chapter", "run_record")]
        files.extend(rr.BOOK.glob("ch01/01_main-chapter-code/step_*.py"))
        files.extend(rr.BOOK.glob("reference/ch01/step_*.txt"))
        for file in files:
            dest = book / file.relative_to(rr.BOOK)
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(file, dest)

        def run(*opts):
            cmd = [sys.executable, "-B", "book/saim/tools/run_chapter.py", "1", "--check", *opts]
            stdout = subprocess.check_output(cmd, cwd=self.root)
            return stdout.split(b"\n", 1)[1]  # omit the fresh run directory

        original = run()
        self.assertFalse(self.record.exists())
        self.assertEqual(original, run("--record", self.record))
        receipt = json.loads(self.manifest.read_bytes())
        self.assertEqual(receipt["evidence_class"], "chapter_check")
        self.assertEqual(receipt["status"], "complete")
        self.assertEqual(len(receipt["steps"]), 6)
        for filename, digest in receipt["artifacts"].items():
            self.assertEqual(digest, sha256((book / filename).read_bytes()).hexdigest())
        with self.assertRaises(ValueError):
            rr.validate_replay(self.record)

    def test_interrupted_and_failed_attempts_survive_retries(self):
        program = next(rr.BOOK.glob("ch01/01_main-chapter-code/step_01*.py"))
        for error, status in ((KeyboardInterrupt, "interrupted"), (SystemExit, "failed")):
            with self.assertRaises(error), rr.RunRecord(self.record, 1) as run:
                run.begin((1, 1), program, rr.BOOK)
                raise error()
            receipt = json.loads(self.manifest.read_bytes())
            self.assertEqual(receipt["status"], status)
            self.assertEqual(receipt["steps"][0]["status"], status)
            self.assertEqual(receipt["active"], "1.1")
            with self.assertRaises(ValueError):
                rr.validate_replay(self.manifest)
        with self.assertRaises(ValueError), rr.RunRecord(self.record):
            pass  # empty map cannot complete a replay
        history = list((self.record / "history").glob("*/manifest.json"))
        self.assertEqual({json.loads(p.read_bytes())["status"] for p in history},
                         {"interrupted", "failed"})
        for p in history:
            sidecar = json.loads(p.with_name("environment.json").read_bytes())
            self.assertEqual(sidecar["manifest_sha256"], sha256(p.read_bytes()).hexdigest())

    def test_newer_incompatible_sft_parent_is_rejected_before_training(self):
        stale = self.root / "reference/ch02/sft_parent.json"
        stale.parent.mkdir(parents=True)
        stale.write_bytes((rr.BOOK / "reference/ch02/sft_parent.json").read_bytes() + b" ")
        source = next(rr.BOOK.glob("ch06/01_main-chapter-code/step_04*.py"))
        program = self.root / source.relative_to(rr.BOOK)
        program.parent.mkdir(parents=True)
        copyfile(source, program)
        with self.assertRaisesRegex(ValueError, "sft_parent"), rr.RunRecord(self.record, 6) as run:
            run.begin((6, 4), program, self.root)
        self.assertEqual(json.loads(self.manifest.read_bytes())["status"], "failed")

    def test_full_record_and_comparison_lineage(self):
        # Exercise the recorder against fixtures. The C022 command separately
        # reruns the actual programs and checks both interrupted training paths.
        with rr.RunRecord(self.record) as run:
            run.ballots(rr.BOOK / rr.BALLOTS)
            for c in range(1, 13):
                paths = sorted(rr.BOOK.glob(f"ch{c:02}/01_main-chapter-code/step_*.py"))
                for i, path in enumerate(paths, 1):
                    run.begin((c, i), path, rr.BOOK)
                    run.finish(rr.BOOK / f"reference/ch{c:02}" / (path.stem + ".txt"))
        replay = rr.validate_replay(self.manifest)
        self.assertEqual(len(replay["artifacts"]), 93)
        self.assertEqual(len(replay["steps"]), 72)
        self.assertEqual(replay["external_inputs"], {rr.BALLOTS: rr.APPROVED[rr.BALLOTS]})
        steps = {s["id"]: s for s in replay["steps"]}
        self.assertEqual(set(steps["6.4"]["parents"]), {"reference/ch02/sft_parent.json"})
        self.assertIn("reference/ch03/reward.json", steps["5.5"]["parents"])
        self.assertIn("reference/ch07/groups.csv", steps["8.6"]["parents"])
        self.assertIn(rr.BALLOTS, steps["10.6"]["parents"])
        self.assertNotIn("started_at", replay)

        self.environment.unlink()
        with self.assertRaises(ValueError):
            rr.validate_replay(self.record)

    def test_reject_incomplete_or_changed_evidence_even_with_matching_sidecar(self):
        self.record.mkdir()
        good = rr._expected_replay()
        changes = {
            "demo": lambda d: d.update(evidence_class="demonstration"),
            "unverified": lambda d: d.update(status="running"),
            "missing step": lambda d: d["steps"].pop(),
            "wrong parent": lambda d: d["steps"][-1]["parents"].update({rr.BALLOTS: "different"}),
            "changed ballot": lambda d: d["external_inputs"].clear(),
            "wrong seed": lambda d: d["protocols"]["12"].update(seeds=[0]),
            "extra source": lambda d: d["artifacts"].update({"example.csv": "demo"}),
            "missing sources": lambda d: d["artifacts"].clear(),
        }
        for case, change in changes.items():
            with self.subTest(case=case):
                bad = deepcopy(good)
                change(bad)
                digest = rr._write(self.manifest, bad)
                rr._write(self.environment, dict(python="Python", system="test", started_at="a",
                                                 finished_at="b", manifest_sha256=digest))
                with self.assertRaises(ValueError):
                    rr.validate_replay(self.record)
