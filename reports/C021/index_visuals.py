"""Connect each numbered visual to the manuscript, PDF, and chapter review.

Run with PyMuPDF after make book. This parser follows the TeX conventions
of this book and checks its output against the compiled labels.
"""
from collections import Counter
import csv
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOOK = ROOT / "book/saim/latex_book_skeleton"
AUX = ROOT / "build/tex/main.aux"
PDF = ROOT / "output/pdf/Post-Training-from-Scratch.pdf"
ENTRY = re.compile(r"\\input\{([^}]+)\}|\\begin\{(figure|table)\}(.*?)\\end\{\2\}", re.S)
LABEL = re.compile(r"\\newlabel\{((?:fig|tab):[^}@]+)\}\{\{([^}]*)\}\{([^}]+)\}"
                   r"\{(.*)\}\{((?:figure|table)\.caption\.\d+)\}\{\}\}$", re.M)
NOTES = re.compile(r"^\|\s*(Figure|Table) ([I\d]+\.\d+)\s*\|", re.M)
HEADER = ["Item", "Printed page", "PDF page", "Title in visual index", "Label",
          "Source relative to LaTeX root", "Line", "Read in context", "Review", "Revised in C021"]


def walk(rel="main.tex", parent=None):
    text = re.sub(r"(?<!\\)%[^\n]*", "", (BOOK/rel).read_text())
    for entry in ENTRY.finditer(text):
        child, kind, env = entry.groups()
        if child:
            yield from walk(child if child.endswith(".tex") else child + ".tex", rel)
            continue
        keys = re.findall(r"\\label\{((?:fig|tab):[^}]+)\}", env)
        assert len(keys) == 1 and keys[0].startswith(kind[:3] + ":"), (rel, keys)
        line = 1 + text.count("\n", 0, entry.start())
        context = rel if rel.startswith("chapters/") else parent
        assert context and context.startswith("chapters/"), context
        yield keys[0], (kind.capitalize(), rel, line, context)


def chapter_note(number):
    chapter = number.split(".")[0]
    return "intro.md" if chapter == "I" else f"ch{int(chapter):02d}.md"


def reviewed():
    files = ["intro.md"] + [f"ch{ch:02d}.md" for ch in range(1, 13)]
    for fn in files:
        for kind, number in NOTES.findall((HERE/fn).read_text()):
            assert chapter_note(number) == fn, (number, fn)
            yield f"{kind} {number}"


def records():
    import pymupdf
    source = list(walk())
    targets = dict(source)
    assert len(source) == len(targets)
    labels = LABEL.findall(AUX.read_text())
    assert Counter(label[0] for label in labels) == Counter(targets.keys())
    with pymupdf.open(PDF) as doc:
        names = doc.resolve_names()
        links = Counter()
        toc = next(n for _, title, n in doc.get_toc() if title == "Figures and tables")
        for i in range(toc-1, names["chapter.1"]["page"]):
            links.update(link.get("nameddest") for link in doc[i].get_links())
        for key, number, folio, title, anchor in labels:
            kind, rel, line, context = targets[key]
            page = names[anchor]["page"]
            item = f"{kind} {number}"
            assert page == names["page."+folio]["page"], item
            assert links[anchor] == 1 and doc[page].search_for(item+"."), item
            yield [item, folio, page+1, title, key, rel, line, context, chapter_note(number)]


def main():
    rows = list(records())
    assert Counter(row[0] for row in rows) == Counter(reviewed())
    revised = {match[0].split("|")[1].strip()
               for file in {row[-1] for row in rows}
               for line in (HERE/file).read_text().splitlines()
               if "**Revised**" in line and (match := NOTES.match(line))}
    for row in rows:
        row.append("yes" if row[0] in revised else "no")
    with (HERE/"visuals.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(HEADER)
        out.writerows(rows)
    print(f"{len(rows)} items on {len({row[2] for row in rows})} pages")
    print(Counter((row[0].split()[0], row[-1]) for row in rows))


if __name__ == "__main__":
    main()
