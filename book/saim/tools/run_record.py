"""Optional chapter receipts and full replay validation. Standard library only."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
from shutil import copyfile
from tempfile import mkdtemp, NamedTemporaryFile

BOOK = Path(__file__).resolve().parents[1]
REVIEW = BOOK.parents[1] / "reports/C022"
BALLOTS = "reference/ch10/judges.json"

# The 20 reviewed data outputs and the one external input. Transcript and
# program digests live in C022/programs.csv. Never learn approvals from a run.
APPROVED = {
    "reference/ch02/sft_parent.json": "58666b29e4cf84d66aaff0c85e0ab8bd8224512c94042f20800793eb0e6b65f3",
    "reference/ch03/reward.json": "c5fd3f50e4d89e7f732c245d2806d550de565586044b21f4a44d0ce22314271b",
    "reference/ch04/control.json": "79f3821dc0cb84a021fba42402acba6cd5e549b4494b2a387878c343945d40de",
    "reference/ch05/ppo.json": "a9ffc7cffa67d49dbbfcd45afaf42b74f02ba2c2956b53f6f74fe2dd01a04778",
    "reference/ch05/study.csv": "6cef9d94c90a4c0318ba764880f9cb4845d1586865738cd184418f333fcdb254",
    "reference/ch06/dpo.json": "04ad5fea6c70066139bea262caf9d8ad18e3e8c561a9e427afe393553a96bf6e",
    "reference/ch06/trace.csv": "6ef39aa15403ed22ac3c64e7a552faaa0b4c11a99e4e519a7f1fac5e5b932657",
    "reference/ch07/groups.csv": "9964949fa943ffdb9602bdd8042e68663544d24ca646bf61c75aeed75cc41559",
    "reference/ch08/swap.csv": "fa997306b0ee55022da13841cd9599421d6c6e0208fa29aea48fb7db82c327c0",
    "reference/ch09/pools.csv": "ab946f44d21d5197a8df728aa1cefcfcb7ab42b1140c09de0a21287dfa9d0552",
    "reference/ch10/audit.csv": "c137e0544047fb395362773c08dbbc3d1a65e1ea02149868d7ed3779f82eac33",
    "reference/ch10/judges.json": "62ba95eb1bb7bb6b37d4313266604e42693c4c0bb9172d148c4ead5845dfa030",
    "reference/ch10/rounds.csv": "bb47708fbe81763d186e5b12f1d9a03cdef29ceeccb35a5c4d6503d77150f604",
    "reference/ch11/checkpoint.json": "1be2ed81fc91aba68e2989ab1339da6b36e8fdcacb9c206732fe24229f11565a",
    "reference/ch11/mixed.csv": "51ed7f6a6f515eb2c46ba0f79b02ad1b761886e283bcd0f8b61e87eaba25b41b",
    "reference/ch11/students.csv": "2f3e03fd1727630e9d347ff3a8892cefbb09a0cb7c0c6df3f87af5c08dd2f3f2",
    "reference/ch12/audit.csv": "fd4d597c20862cd259908240b4910c35e6819144e63daff4de2e9c2fea766658",
    "reference/ch12/outcomes.csv": "0356ca4fb3a1b570bddaee36a70f1411763709b4bca796f7ccf2b8a9fc7145b1",
    "reference/ch12/pressure.csv": "23b71b91f457ef515235f512a8beacb100a87061130b2f16a974209eaa3fe46f",
    "reference/ch12/suite.json": "c0f18c1f12c426fa4fe99f44d123061609f403d758ace095ee67092289979e2c",
    "reference/ch12/summary.csv": "466dd357546baa659316dd5887026036b45c1f2dccea2d89c3b96973969d780c",
}

# Direct data reads, including those made at import time. The comparison at
# 6.6 reads the PPO results. The direct preference fit at 6.4 does not.
SFT = ("ch02/sft_parent.json",)
REWARD = ("ch03/reward.json",)
CONTROL = ("ch04/control.json",)
GAME = SFT + REWARD + CONTROL
POOLS = ("ch09/pools.csv",)
JUDGES = (BALLOTS.removeprefix("reference/"),)
FEEDBACK = GAME + POOLS + JUDGES
TEACHER = FEEDBACK + ("ch10/rounds.csv",)
STUDENTS = TEACHER + ("ch11/checkpoint.json", "ch11/students.csv")
SWAP = GAME + ("ch08/swap.csv",)
PARENTS = {
    1: ((),) * 6,
    2: ((),) * 6,
    3: (SFT, (), (), REWARD, REWARD, SFT + REWARD),
    4: (SFT + REWARD,) * 6,
    5: (GAME,) * 6,
    6: (SFT + CONTROL, SFT, (), SFT, SFT, GAME + ("ch05/ppo.json", "ch05/study.csv")),
    7: (GAME,) * 5 + (GAME + ("ch05/study.csv", "ch06/dpo.json"),),
    8: (GAME, (), GAME, GAME, GAME, GAME + ("ch07/groups.csv",)),
    9: (GAME, SWAP, GAME, GAME, GAME, SWAP),
    10: (FEEDBACK, FEEDBACK, GAME + JUDGES, FEEDBACK, GAME, FEEDBACK),
    11: (TEACHER,) * 4 + ((), TEACHER),
    12: (TEACHER,) + (STUDENTS,) * 5,
}
GENERATED = {
    (2, 6): ("sft_parent.json",),
    (3, 3): ("reward.json",),
    (4, 6): ("control.json",),
    (5, 5): ("ppo.json",),
    (5, 6): ("study.csv",),
    (6, 4): ("dpo.json",),
    (6, 6): ("trace.csv",),
    (7, 6): ("groups.csv",),
    (8, 6): ("swap.csv",),
    (9, 6): ("pools.csv",),
    (10, 6): ("audit.csv", "rounds.csv"),
    (11, 6): ("checkpoint.json", "students.csv", "mixed.csv"),
    (12, 6): ("suite.json", "outcomes.csv", "pressure.csv", "audit.csv", "summary.csv"),
}

# Chapter-level comparison designs. Individual steps also include derivations,
# small checks and counterexamples. The source hashes identify the exact rules.
SEEDS = list(range(16))
PROTOCOLS = {
    1: ("three-line base", "next-word log likelihood and audience margins",
        [], "three lines, then one demonstration update"),
    2: ("base to SFT", "masked reply likelihood and audience margins",
        [0], "four updates, two replies per update (seed for sample only)"),
    3: ("SFT", "Bradley-Terry count score and guarded reranker",
        [0], "28 decisive constructed votes, menu pools of five, raw pools use seed 64*k+j"),
    4: ("SFT menu", "frozen reward, exact returns and KL control",
        [42], "4096 batches per size (1 and 32), 200 exact steps"),
    5: ("SFT menu to PPO", "count and guarded rewards, exact leaf evaluation",
        SEEDS, "16 rounds of 32 draws per online arm and seed"),
    6: ("SFT menu to DPO", "fixed preference pairs, saved PPO comparison",
        SEEDS, "three deterministic fits (seeds identify PPO runs only)"),
    7: ("SFT menu to RLOO and GRPO", "learned count reward, PPO and DPO controls",
        SEEDS, "16 rounds of 32 draws per online arm and seed"),
    8: ("SFT menu to GRPO", "learned count versus strict, loose, length and bonus rules",
        SEEDS, "16 blocks of 32 draws per arm and seed"),
    9: ("SFT, count, strict", "trace process and final outcome",
        SEEDS, "128 trials per seed and policy, 16 draws plus one independent draw"),
    10: ("SFT, count, strict", "two recorded ballots, fitted and fixed selectors",
         SEEDS, "first four draws, trials 0-63 fit and 64-127 audit"),
    11: ("revised reference and tilted teacher", "strict one-draw success",
         SEEDS, "four rounds, width 32 for sampled arms, exact soft targets"),
    12: ("revised parent and students", "strict first draw, selection and transfer probes",
         SEEDS, "64 paired trials of four draws per seed, four core cases and four probes"),
}


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _write(path, obj):
    data = _encode(obj)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
    Path(stream.name).replace(path)
    return sha256(data).hexdigest()


def _protocol(n):
    # A rule can call earlier chapters. Version all programs through this chapter.
    code = {p.relative_to(BOOK).as_posix(): _sha(p)
            for c in range(1, n + 1)
            for p in (BOOK / f"ch{c:02}/01_main-chapter-code").glob("step_*.py")}
    policy, evaluator, seeds, budget = PROTOCOLS[n]
    return {"policy": policy, "evaluator": evaluator, "seeds": seeds, "budget": budget,
            "evaluator_version": sha256(_encode(code)).hexdigest()}


def _manifest(chapter, check):
    if chapter is None:
        kind, runner = "verified_book_replay", REVIEW / "replay.py"
    else:
        kind = "chapter_check" if check else "chapter_run"
        runner = BOOK / "tools/run_chapter.py"
    return {"schema": "ptfs-run-v1", "status": "running",
            "evidence_class": kind,
            "runner_sha256": _sha(runner), "recorder_sha256": _sha(Path(__file__)),
            "protocols": {}, "steps": [], "external_inputs": {}, "artifacts": {}}


def _step(key, path, root):
    c, i = key
    return {"id": f"{c}.{i}", "status": "running",
            "program": path.relative_to(root).as_posix(), "sha256": _sha(path),
            "parents": {f"reference/{name}": _sha(root / "reference" / name)
                        for name in PARENTS[c][i - 1]}, "outputs": {}}


def _outputs(key, transcript, full):
    base = f"reference/ch{key[0]:02}/"
    names = GENERATED.get(key, ()) if full else ()
    files = [transcript] + [transcript.parent / name for name in names]
    return {base + p.name: _sha(p) for p in files}


def _approved(artifacts):
    for name, digest in artifacts.items():
        if APPROVED.get(name) != digest:
            raise ValueError(f"Unapproved data or changed parent {name}")


def _expected_replay():
    """Reconstruct the exact allowed record independently from the reviewed tree."""
    result = _manifest(None, False)
    result["artifacts"][BALLOTS] = _sha(BOOK / BALLOTS)
    result["external_inputs"][BALLOTS] = result["artifacts"][BALLOTS]
    with (BOOK / "section_data/section_status.csv").open(newline="") as f:
        register = [(int(r["chapter"]), int(r["step"]), r["program"]) for r in csv.DictReader(f)]
    order = [(c, i) for c in range(1, 13) for i in range(1, 7)]
    with (REVIEW / "programs.csv").open(newline="") as f:
        rows = csv.DictReader(f)
        for key, row, declared in zip(order, rows, register, strict=True):
            c, i = key
            if i == 1:
                result["protocols"][str(c)] = _protocol(c)
            program = BOOK / row["Program under book/saim"]
            transcript = BOOK / row["Transcript under book/saim"]
            entry = _step(key, program, BOOK)
            outputs = _outputs(key, transcript, True)
            if (declared != (c, i, entry["program"]) or entry["id"] != row["Program"]
                    or entry["sha256"] != row["Program SHA-256"]
                    or outputs.get(row["Transcript under book/saim"]) != row["Output SHA-256"]):
                raise ValueError(f"Program or transcript differs from C022 at {c}.{i}")
            if any(result["artifacts"].get(p) != h for p, h in entry["parents"].items()):
                raise ValueError(f"Parent unavailable at {c}.{i}")
            entry.update(status="complete", outputs=outputs)
            result["steps"].append(entry)
            result["artifacts"].update(outputs)
    _approved({p: h for p, h in result["artifacts"].items() if not p.endswith(".txt")})
    files = {p.relative_to(BOOK).as_posix() for p in (BOOK / "reference").glob("ch??/*")
             if not p.name.startswith(".")}
    if len(files) != 93 or files != result["artifacts"].keys() or not APPROVED.keys() <= files:
        raise ValueError("Missing or unlisted reviewed outputs")
    result["status"] = "complete"
    return result


def _validate(record):
    if _encode(record) != _encode(_expected_replay()):
        raise ValueError("Expected a complete, current verified book replay")


def validate_replay(directory_or_manifest):
    """Return only a complete, matching full replay. Treat missing files as invalid."""
    path = Path(directory_or_manifest)
    if path.is_dir():
        path /= "manifest.json"
    try:
        raw = path.read_bytes()
        record = json.loads(raw)
        env = json.loads(path.with_name("environment.json").read_bytes())
        if (not isinstance(env, dict) or env.get("manifest_sha256") != sha256(raw).hexdigest()
                or not all(isinstance(env.get(k), str) and env[k].strip()
                           for k in ("python", "system", "started_at", "finished_at"))):
            raise ValueError("Missing or mismatched replay environment")
        if raw != _encode(record):
            raise ValueError("Noncanonical run record")
        _validate(record)
        return record
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid replay at {path}: {exc}") from exc


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


class RunRecord:
    """Write a separate, optional receipt. A chapter check cannot approve a release."""

    def __init__(self, directory, chapter=None, check=False):
        self.directory = Path(directory) if directory is not None else None
        self.chapter = chapter
        self.check = check
        self.active = None

    def __enter__(self):
        if self.directory is None:
            return self
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest = self.directory / "manifest.json"
        self.sidecar = self.directory / "environment.json"
        if self.manifest.exists():
            old = json.loads(self.manifest.read_bytes())
            if old.get("schema") != "ptfs-run-v1":
                raise ValueError(f"Unrelated manifest at {self.directory}")
            if old.get("status") != "complete":
                history = self.directory / "history"
                history.mkdir(exist_ok=True)
                saved = Path(mkdtemp(dir=history, prefix="attempt-"))
                for p in (self.manifest, self.sidecar):
                    if p.exists():
                        copyfile(p, saved / p.name)
        elif self.sidecar.exists():
            raise ValueError(f"Unrelated environment file at {self.directory}")
        self.record = _manifest(self.chapter, self.check)
        self.env = {"started_at": _timestamp(), "system": platform.system(),
                    "python": platform.python_implementation() + " " + platform.python_version()}
        _write(self.manifest, self.record)
        _write(self.sidecar, self.env)
        return self

    def ballots(self, path):
        if self.directory is not None:
            self.record["artifacts"][BALLOTS] = _sha(path)
            self.record["external_inputs"][BALLOTS] = self.record["artifacts"][BALLOTS]
            _approved(self.record["artifacts"])

    def begin(self, key, path, root):
        if self.directory is None:
            return
        c, i = key
        self.active = key
        self.record["active"] = f"{c}.{i}"
        if str(c) not in self.record["protocols"]:
            self.record["protocols"][str(c)] = _protocol(c)
        entry = _step(key, path, root)
        self.record["steps"].append(entry)
        _approved(entry["parents"])
        if self.chapter is not None:
            self.record["external_inputs"].update(entry["parents"])
        else:
            for p, h in entry["parents"].items():
                if self.record["artifacts"].get(p) != h:
                    raise ValueError(f"Parent not produced in this replay: {p}")
        _write(self.manifest, self.record)

    def finish(self, transcript):
        if self.directory is None:
            return
        outputs = _outputs(self.active, transcript, self.chapter is None)
        self.record["steps"][-1].update(status="complete", outputs=outputs)
        self.record["artifacts"].update(outputs)
        del self.record["active"]
        self.active = None

    def __exit__(self, kind, exc, traceback):
        if self.directory is None:
            return
        try:
            if kind is None:
                self.record["status"] = "complete"
                if self.chapter is None:
                    _validate(self.record)
        except BaseException as error:
            kind = type(error)
            raise
        finally:
            if kind is not None:
                status = "interrupted" if issubclass(kind, KeyboardInterrupt) else "failed"
                self.record.update(status=status, error=kind.__name__)
                steps = self.record["steps"]
                if steps and steps[-1]["status"] == "running":
                    steps[-1]["status"] = status
            self.env.update(finished_at=_timestamp(),
                            manifest_sha256=_write(self.manifest, self.record))
            _write(self.sidecar, self.env)
