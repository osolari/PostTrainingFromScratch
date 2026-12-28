"""Build the reader PDF, its Overleaf archive or the standalone methods map."""
import argparse
from pathlib import Path
import re
from shutil import copyfile, which
from subprocess import run, STDOUT
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

if __package__:
    from .release_evidence import record
else:
    from release_evidence import record

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "book/saim/latex_book_skeleton"
BUILD = ROOT / "build"
OUTPUT = ROOT / "output"
NAME = "Post-Training-from-Scratch"
MAP_NAME = "Post-Training-Methods"


def compile_tex(source, out, *, method_map=False):
    tools = ("pdflatex",) if method_map else ("latexmk", "pdflatex", "bibtex")
    for tool in tools:
        if not which(tool):
            raise SystemExit(f"Missing {tool}. See README.md for TeX requirements.")
    out.mkdir(parents=True, exist_ok=True)
    command = (["pdflatex", "-output-directory=" + str(out)] if method_map
               else ["latexmk", "-pdf", "-outdir=" + str(out)])
    command.extend(["-interaction=nonstopmode", "-halt-on-error", "-file-line-error", "main.tex"])
    with (out / "compile.log").open("wb") as log:
        result = run(command, cwd=source, stdout=log, stderr=STDOUT)
    if result.returncode:
        print((out / "compile.log").read_text(errors="replace")[-1800:])
        raise SystemExit(f"Build failed. See {out / 'compile.log'}")
    logs = ("main.log",) if method_map else ("main.log", "main.blg")
    for name in logs:
        lines = (out / name).read_text(errors="replace").splitlines()
        errors = [line for line in lines if re.search(
            r"Warning[:\-]|(?:Over|Under)full \\[hv]box|Missing character:|^!", line)]
        if errors:
            raise SystemExit("\n".join(errors))
        if method_map and "(1 page," not in "".join(lines):
            raise SystemExit("The standalone methods map must fit on one page.")
    return out / "main.pdf"


def publication_files():
    for filename in ("main.tex", "project.tex", "people.tex", "saim-book.sty", "latexmkrc"):
        yield TEX / filename
    for directory in ("chapters", "figures", "shared"):
        for file in sorted((TEX / directory).rglob("*")):
            if file.is_file() and file.suffix in {".tex", ".png", ".pdf", ".bib", ".py", ".txt", ".json", ".csv"}:
                yield file


def publish_pdf(pdf, name):
    output = OUTPUT / "pdf" / (name + ".pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    copyfile(pdf, output)
    if name == NAME:
        record("book", publication_files(), [output])
    else:
        record("map", map_files(), [output])
    print("Built", output)


def map_files():
    return TEX / "post-training-methods.tex", TEX / "shared/figures/post-training-map.tex"


def package(*, method_map=False):
    (OUTPUT / "sources").mkdir(parents=True, exist_ok=True)
    if method_map:
        archive = OUTPUT / "sources" / (MAP_NAME + "-TeX.zip")
        wrapper, figure = map_files()
        files = [(wrapper, "main.tex"), (figure, figure.relative_to(TEX))]
    else:
        archive = OUTPUT / "sources" / (NAME + "-Overleaf.zip")
        files = [(file, file.relative_to(TEX)) for file in publication_files()]
    with TemporaryDirectory(dir=BUILD) as work:
        staged = Path(work) / archive.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as bundle:
            for file, member in files:
                bundle.write(file, member)
        with ZipFile(staged) as bundle:
            bundle.extractall(Path(work) / "source")
        pdf = compile_tex(Path(work) / "source", Path(work) / "compiled", method_map=method_map)
        if method_map:
            publish_pdf(pdf, MAP_NAME)
        copyfile(staged, archive)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--overleaf", action="store_true")
    target.add_argument("--map", action="store_true")
    args = parser.parse_args()
    BUILD.mkdir(exist_ok=True)
    if args.overleaf or args.map:
        print("Tested local source archive", package(method_map=args.map))
    else:
        publish_pdf(compile_tex(TEX, BUILD / "tex"), NAME)
