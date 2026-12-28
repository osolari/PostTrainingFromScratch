"""Run each reader step in a fresh Python process from the local checkout."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

if __package__:
    from .run_record import RunRecord
else:
    from run_record import RunRecord

ROOT = Path(__file__).resolve().parents[3]
BOOK = ROOT / "book/saim"


def run_chapter(number, compare=False, record=None):
    with RunRecord(record, chapter=number, check=compare) as receipt:
        return _run(number, compare, receipt)


def _run(number, compare, receipt):
    chapter = f"ch{number:02}"
    steps = sorted((BOOK / chapter / "01_main-chapter-code").glob("step_*.py"))
    if not steps:
        raise SystemExit(f"{chapter} has no reader programs yet. See BOOK_PLAN.md.")
    if compare:
        saved = {p.stem for p in (BOOK / "reference" / chapter).glob("step_*.txt")}
        if saved != {p.stem for p in steps}:
            raise SystemExit(f"Program and transcript names disagree for {chapter}")
    (BOOK / "runs").mkdir(exist_ok=True)
    out = Path(mkdtemp(prefix=chapter + "-", dir=BOOK / "runs"))
    print(f"Run directory: {out}", flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    for step in steps:
        receipt.begin((number, int(step.name.split("_")[1])), step, BOOK)
        result = subprocess.run([sys.executable, "-B", str(step)], cwd=ROOT,
                                env=env, stdout=subprocess.PIPE, check=True)
        name = step.stem + ".txt"
        (out / name).write_bytes(result.stdout)
        print(f"\n{step.name}\n{result.stdout.decode().rstrip()}")
        if compare and (BOOK / "reference" / chapter / name).read_bytes() != result.stdout:
            raise SystemExit(f"Transcript mismatch for {name}. Inspect {out}")
        receipt.finish(out / name)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", type=int)
    parser.add_argument("--check", action="store_true", help="compare saved transcripts")
    parser.add_argument("--record", type=Path, metavar="DIR", help="write a run record in DIR")
    args = parser.parse_args()
    run_chapter(args.chapter, args.check, args.record)
