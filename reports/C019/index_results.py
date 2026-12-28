"""Build the derivation index from the book's TeX, compiled labels and review notes.

Run after make book. A display is a layout unit, not a claim of proof.
"""
from collections import Counter
import csv
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHAPTERS = ROOT / "book/saim/latex_book_skeleton/chapters"
AUX = ROOT / "build/tex/main.aux"
LABELS = re.compile(r"\\newlabel\{((?:eq|prop|thm):[^}@]+)\}\{\{([^}]+)\}\{([^}]+)\}")
KEYS = re.compile(r"\\label\{((?:eq|prop|thm):[^}]+)\}")
ITEM = re.compile(
    r"\\label\{(?P<key>(?:eq|prop|thm):[^}]+)\}"
    r"|(?<!\\)\\\[|\\begin\{align\*\}"
)
KIND = {"eq": "Equation", "prop": "Proposition", "thm": "Theorem"}
INCLUDE = re.compile(r"\\input\{chapters/([^}]+/sections/[^}]+)\}")


def sources():
    yield "Intro", "Introduction", [CHAPTERS / "00-introduction.tex"], "intro.md", ""
    for n in range(1, 13):
        directory = CHAPTERS / f"ch{n:02}/sections"
        covered = set()
        for j in range(1, 7):
            name = f"{n}.{j}"
            path, = directory.glob(f"{j:02}-*.tex")
            source = path.read_text()
            title = re.search(r"\\section\{([^}]+)\}", source)[1]
            parts = [path] + [CHAPTERS / (s + ".tex") for s in INCLUDE.findall(source)]
            covered.update(parts)
            yield name, title, parts, f"ch{n:02}.md", f"## {name} · "
        assert covered == set(directory.glob("*.tex")), directory


def inventory():
    labels = {key: (number, page) for key, number, page in LABELS.findall(AUX.read_text())}
    seen = set()
    for section, title, paths, review, heading in sources():
        body = (HERE / review).read_text()
        if heading:
            assert body.count("\n" + heading) == 1, (review, heading)
            body = body.split("\n" + heading)[1].split("\n## ")[0]
        yielded = False
        for path in paths:
            text = path.read_text()
            proofs = text.count(r"\begin{proof}")
            assert proofs == text.count(r"\end{proof}") == sum(
                not k.startswith("eq:") for k in KEYS.findall(text)), path
            for match in ITEM.finditer(text):
                key = match["key"] or ""
                number = page = ""
                kind = "Unnumbered display"
                if key:
                    assert key not in seen and key in labels, key
                    assert re.search(r"(?<![\w:-])" + re.escape(key) + r"(?![\w:-])", body), (
                        "Missing in section review", section, key)
                    seen.add(key)
                    number, page = labels[key]
                    kind = KIND[key.split(":")[0]]
                line = text.count("\n", 0, match.start()) + 1
                yield [section, title, kind, number, page, key, str(path.relative_to(CHAPTERS)), line, review]
                yielded = True
        if not yielded:
            yield [section, title, "Section", "", "", "", str(paths[0].relative_to(CHAPTERS)), 1, review]
    assert seen == set(labels), set(labels) - seen


if __name__ == "__main__":
    rows = list(inventory())
    counts = Counter(row[2] for row in rows)
    assert len(set(row[0] for row in rows)) == 73
    assert (counts["Equation"], counts["Proposition"], counts["Theorem"]) == (86, 13, 3)
    with (HERE / "results.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["Section", "Title", "Type", "Number", "Printed page", "Key",
                      "Source relative to chapters", "Line", "Review"])
        out.writerows(rows)
    print("Introduction and 72 sections", dict(counts))
