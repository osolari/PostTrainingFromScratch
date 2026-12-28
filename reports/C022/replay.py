"""Replay the experiment in a fresh tree with only the recorded ballots as input.

Each new checkpoint is passed to the next chapter. The reviewed copies are
read outside the experiment for comparison only. Run from any directory.
"""
import argparse
import csv
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

BOOK = Path(__file__).resolve().parents[2] / "book/saim"
sys.path.insert(0, str(BOOK / "tools"))
from run_record import RunRecord

REFERENCE = BOOK / "reference"
BALLOTS = Path("ch10/judges.json")
EXPORT = {
    (2, 6): ("--save", "sft_parent.json"),
    (3, 3): ("--save", "reward.json"),
    (4, 6): ("--save", "control.json"),
    (5, 6): ("--csv", "study.csv"),
    (6, 4): ("--save", "dpo.json"),
    (6, 6): ("--csv", "trace.csv"),
    (7, 6): ("--csv", "groups.csv"),
    (8, 6): ("--csv", "swap.csv"),
    (9, 6): ("--csv", "pools.csv"),
    (10, 6): ("--csv", "audit.csv", "--rounds", "rounds.csv"),
    (12, 6): ("--out", "."),
}


def compare(actual, expected):
    if actual.read_bytes() != expected.read_bytes():
        raise ValueError(f"Fresh output differs from {expected}")


def replay(work, record=None):
    with RunRecord(record) as receipt:
        _replay(work, receipt)


def _replay(work, receipt):
    refs = work / "reference"
    (refs / BALLOTS.parent).mkdir(parents=True)
    copyfile(REFERENCE / BALLOTS, refs / BALLOTS)
    receipt.ballots(refs / BALLOTS)
    with (BOOK / "section_data/section_status.csv").open() as stream:
        steps = list(csv.DictReader(stream))
    if [(int(s["chapter"]), int(s["step"])) for s in steps] != [
            (c, i) for c in range(1, 13) for i in range(1, 7)]:
        raise ValueError("Missing or misordered program")
    for entry in steps:
        path = work / entry["program"]
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(BOOK / entry["program"], path)

    for entry in steps:
        path = work / entry["program"]
        key = int(entry["chapter"]), int(entry["step"])
        out = refs / ("ch" + entry["chapter"])
        out.mkdir(exist_ok=True)
        receipt.begin(key, path, work)

        def run(*args):
            # Install no packages and import no modules from the original tree.
            return subprocess.check_output([sys.executable, "-E", "-S", "-B", path, *args],
                                           cwd=work)

        opts = EXPORT.get(key, ())
        stdout = run(*(v if v.startswith("--") else out/v for v in opts))
        txt = out / path.with_suffix(".txt").name
        txt.write_bytes(stdout)
        if key == (5, 5):
            run("--rounds", "16", "--save", out/"ppo.json")
            run("--rounds", "8", "--save", work/"half.json")
            run("--resume", work/"half.json", "--rounds", "8", "--save", work/"resumed.json")
            compare(work/"resumed.json", out/"ppo.json")
        if key == (11, 6):
            run("--stop", "2", "--out", work/"half")
            copyfile(work/"half/checkpoint.json", out/"checkpoint.json")
            resumed = run("--resume", out/"checkpoint.json", "--out", work/"resumed")
            if stdout != resumed or stdout != run("--out", work/"full"):
                raise ValueError("Restart changed the student report")
            for name in ("checkpoint.json", "students.csv", "mixed.csv"):
                compare(work/"resumed"/name, work/"full"/name)
                if name != "checkpoint.json":
                    copyfile(work/"resumed"/name, out/name)

        if key[1] == 6:
            expected = REFERENCE / out.name
            if {p.name for p in expected.iterdir() if not p.name.startswith(".")} != {
                    p.name for p in out.iterdir()}:
                raise ValueError(f"Incomplete generated files for {out.name}")
            for p in sorted(out.iterdir()):
                compare(p, expected / p.name)
            print(out.name, "matched six transcripts and", len(list(out.iterdir())) - 6
                  - int(key[0] == 10), "regenerated data files", flush=True)
        receipt.finish(txt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, metavar="DIR", help="write a run record in DIR")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        replay(Path(tmp), args.record)
