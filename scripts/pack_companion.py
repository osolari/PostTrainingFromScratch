"""Package the chapter separately and rerun its programs after extraction."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book/saim"
OUT = ROOT / "output/sources"


def pack():
    OUT.mkdir(parents=True, exist_ok=True)
    programs = sorted((BOOK / "ch01/01_main-chapter-code").glob("step_*.py"))
    if len(programs) != 6:
        raise SystemExit("Expected six reader programs.")
    files = [*programs, *sorted((BOOK / "reference/ch01").glob("step_*.txt")),
             BOOK / "README_COMPANION_CODE.md", BOOK / "tools/run_chapter.py",
             BOOK / "ch01/sky.html", BOOK / "ch01/check_with_torch.py"]
    with TemporaryDirectory(dir=OUT) as temp:
        archive = Path(temp) / "Chapter-1-Tiny-Lab.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            for file in files:
                bundle.write(file, file.relative_to(ROOT))
        with ZipFile(archive) as bundle:
            bundle.extractall(temp)
        subprocess.run([sys.executable, "-B", "book/saim/tools/run_chapter.py", "1", "--check"],
                       check=True, cwd=temp, stdout=subprocess.DEVNULL)
        archive.replace(OUT / archive.name)
        print("Checked all six steps from", OUT / archive.name)


if __name__ == "__main__":
    pack()
