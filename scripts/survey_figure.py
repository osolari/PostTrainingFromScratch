"""Package the selected survey with the book's map and revised taxonomy."""
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.sources import ROOT, SURVEY, members, verify


def package(destination=None):
    verify()
    intro = "sections/01_introduction.tex"
    figure = "figures/post-training-map.tex"
    with ZipFile(SURVEY) as source:
        files = dict(members(source, SURVEY.stem))
    files[intro] = (ROOT / "docs/survey-figure-1.tex").read_bytes()
    files[figure] = (ROOT / "book/saim/latex_book_skeleton/shared" / figure).read_bytes()
    dest = destination or ROOT / "output/sources/PostTraining-Survey-Figure-1.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return dest


if __name__ == "__main__":
    print("Built", package())
