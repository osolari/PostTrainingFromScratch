"""Build a cumulative reader lab and replay every chapter after extraction."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

if __package__:
    from .release_evidence import record
else:
    from release_evidence import record

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book/saim"
OUT = ROOT / "output/sources"


def companion_files():
    files = [BOOK / "README_COMPANION_CODE.md", BOOK / "tools/run_chapter.py",
             BOOK / "tools/run_record.py", BOOK / "tools/audit_evaluation.py",
             BOOK / "reference/ch02/sft_parent.json", BOOK / "reference/ch03/reward.json",
             BOOK / "reference/ch04/control.json", BOOK / "reference/ch05/ppo.json",
             BOOK / "reference/ch05/study.csv", BOOK / "reference/ch06/dpo.json",
             BOOK / "reference/ch06/trace.csv", BOOK / "reference/ch07/groups.csv",
             BOOK / "reference/ch08/swap.csv", BOOK / "reference/ch09/pools.csv",
             BOOK / "reference/ch10/judges.json", BOOK / "reference/ch10/audit.csv",
             BOOK / "reference/ch10/rounds.csv", BOOK / "reference/ch11/students.csv",
             BOOK / "reference/ch11/mixed.csv", BOOK / "reference/ch11/checkpoint.json",
             BOOK / "reference/ch12/suite.json", BOOK / "reference/ch12/outcomes.csv",
             BOOK / "reference/ch12/pressure.csv", BOOK / "reference/ch12/audit.csv",
             BOOK / "reference/ch12/summary.csv"]
    chapters = {1: "sky.html", 2: "masks.html", 3: "selection.html", 4: "control.html",
                5: "clipping.html", 6: "coverage.html", 7: "groups.html", 8: "verifier.html",
                9: "search.html", 10: "judge.html", 11: "pipeline.html",
                12: "evidence.html"}
    for number, exercise in chapters.items():
        chapter = f"ch{number:02}"
        folder = BOOK / chapter
        programs = sorted((folder / "01_main-chapter-code").glob("step_*.py"))
        if len(programs) != 6:
            raise SystemExit(f"Expected six reader programs in {chapter}.")
        files.extend(programs)
        files.extend(BOOK / "reference" / chapter / program.with_suffix(".txt").name
                     for program in programs)
        files.extend([folder / exercise, folder / "check_with_torch.py"])
    return files


def pack():
    OUT.mkdir(parents=True, exist_ok=True)
    files = companion_files()
    with TemporaryDirectory(dir=OUT) as temp:
        archive = Path(temp) / "Chapters-1-12-Tiny-Lab.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            for file in files:
                bundle.write(file, file.relative_to(ROOT))
        with ZipFile(archive) as bundle:
            bundle.extractall(temp)
        for number in range(1, 13):
            subprocess.run([sys.executable, "-B", "book/saim/tools/run_chapter.py",
                            str(number), "--check", "--record", f"build/ch{number:02}"],
                           check=True, cwd=temp, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-B", "book/saim/tools/audit_evaluation.py"],
                       check=True, cwd=temp)
        archive.replace(OUT / archive.name)
        record("companion", files, [OUT / archive.name])
        print("Checked all twelve chapters from", OUT / archive.name)


if __name__ == "__main__":
    pack()
