"""Build the reader PDF or test a self-contained Overleaf source archive."""
import argparse
from pathlib import Path
import re
from shutil import copyfile, which
from subprocess import run, STDOUT
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "book/saim/latex_book_skeleton"
BUILD = ROOT / "build"
OUTPUT = ROOT / "output"
NAME = "Post-Training-from-Scratch"


def compile_book(source, out):
    for tool in ("latexmk", "pdflatex", "bibtex"):
        if not which(tool):
            raise SystemExit(f"Missing {tool}. See README.md for TeX requirements.")
    out.mkdir(parents=True, exist_ok=True)
    command = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
               "-file-line-error", "-outdir=" + str(out), "main.tex"]
    with (out / "compile.log").open("wb") as log:
        result = run(command, cwd=source, stdout=log, stderr=STDOUT)
    if result.returncode:
        print((out / "compile.log").read_text(errors="replace")[-1800:])
        raise SystemExit(f"Build failed. See {out / 'compile.log'}")
    for name in ("main.log", "main.blg"):
        lines = (out / name).read_text(errors="replace").splitlines()
        errors = [line for line in lines if re.search(
            r"Warning[:\-]|(?:Over|Under)full \\[hv]box|Missing character:|^!", line)]
        if errors:
            raise SystemExit("\n".join(errors))
    return out / "main.pdf"


def publication_files():
    for filename in ("main.tex", "project.tex", "people.tex", "saim-book.sty", "latexmkrc"):
        yield TEX / filename
    for directory in ("chapters", "figures", "shared"):
        for file in sorted((TEX / directory).rglob("*")):
            if file.is_file() and file.suffix in {".tex", ".png", ".pdf", ".bib", ".py", ".txt"}:
                yield file


def package():
    (OUTPUT / "sources").mkdir(parents=True, exist_ok=True)
    archive = OUTPUT / "sources" / (NAME + "-Overleaf.zip")
    with TemporaryDirectory(dir=BUILD) as work:
        staged = Path(work) / archive.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as bundle:
            for file in publication_files():
                bundle.write(file, file.relative_to(TEX))
        with ZipFile(staged) as bundle:
            bundle.extractall(Path(work) / "source")
        compile_book(Path(work) / "source", Path(work) / "compiled")
        copyfile(staged, archive)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overleaf", action="store_true")
    BUILD.mkdir(exist_ok=True)
    if parser.parse_args().overleaf:
        print("Tested local source archive", package())
    else:
        pdf = compile_book(TEX, BUILD / "tex")
        output = OUTPUT / "pdf" / (NAME + ".pdf")
        output.parent.mkdir(parents=True, exist_ok=True)
        copyfile(pdf, output)
        print("Built", output)
