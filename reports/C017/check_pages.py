"""Check a local reading PDF against its own LaTeX labels. Requires PyMuPDF."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
AUX = ROOT / "build/tex/main.aux"
PDF = ROOT / "output/pdf/Post-Training-from-Scratch.pdf"
LABEL = re.compile(
    r"\\newlabel\{(fig|tab|eq|lst|ex|sol):([^}@]+)\}\{\{([^}]*)\}\{([^}]+)\}"
    r"\{.*\}\{([^}]+)\}\{\}\}$"
)


def index(doc):
    targets = {k: v["page"] for k, v in doc.resolve_names().items()}
    folios = {v: k.split(".", 1)[1] for k, v in targets.items() if k.startswith("page.")}
    assert set(folios) == set(range(1, len(doc)))
    first = targets["chapter.1"]
    final = len(doc) - first
    headings = {page - 1: title for _, title, page in doc.get_toc()}
    headings.update({0: "Cover", 1: "Contents"})
    text = []
    links = defaultdict(list)
    for i, page in enumerate(doc):
        assert abs(page.rect.width - 595.276) < 0.1 and abs(page.rect.height - 841.89) < 0.1
        text.append(page.get_text().strip())
        if i:
            assert text[i].endswith(f"{folios[i]} / {final}"), i + 1
            assert "??" not in text[i] and "\ufffd" not in text[i], i + 1
            if i >= first:
                assert folios[i] == str(i - first + 1)
            # The header and footer occupy separate bands. The left gutter
            # accommodates three-digit source line numbers.
            words = page.get_text("words")
            body = [w for w in words if 50 < w[1] < 780]
            assert body and all(w[0] >= 50 and w[2] <= 490 and w[3] <= 775 for w in body), i + 1
        for link in page.get_links():
            if link["kind"] == pymupdf.LINK_URI:
                continue
            dest = link["nameddest"]
            assert 0 <= link["page"] == targets[dest] < len(doc)
            links[i].append(dest)

    items = defaultdict(lambda: defaultdict(list))
    anchors = {}
    visual_index = set()
    for line in AUX.read_text().splitlines():
        match = LABEL.fullmatch(line)
        if not match:
            continue
        kind, key, number, folio, anchor = match.groups()
        i = targets[anchor]
        assert folios[i] == folio, (kind, key, folio)
        anchors[kind, key] = anchor
        if kind == "sol":
            # A solution uses the number of its exercise, not the last section.
            number = anchors["ex", key].removeprefix("exercise.")
        items[i][kind].append(number)
        if kind in ("fig", "tab", "lst"):
            caption = {"fig": "Figure", "tab": "Table", "lst": "Listing"}[kind]
            assert f"{caption} {number}." in text[i], (caption, number, i + 1)
            if kind != "lst":
                visual_index.add(anchor)
        if kind == "eq":
            assert f"({number})" in text[i], (number, i + 1)
        if kind == "sol":
            question = anchors["ex", key]
            j = targets[question]
            assert question in links[i] and anchor in links[j], key
            assert f"Solution on p. {folio}" in text[j], key
            assert f"Exercise on p. {folios[j]}" in text[i], key
            assert i - j == 3 and f"EXERCISE {number} " in text[j], key
    start_index = next(i for i, title in headings.items() if title == "Figures and tables")
    entries = [dest for i in range(start_index, first) for dest in links[i]]
    assert Counter(entries) == Counter(visual_index)
    counts = Counter(kind for kind, _ in anchors)
    assert counts == {"fig": 286, "tab": 22, "eq": 86, "lst": 154, "ex": 180, "sol": 180}, counts
    print(f"{len(doc)} pages, {sum(map(len, links.values()))} internal links, {counts}", file=sys.stderr)
    for i in range(len(doc)):
        if i in headings:
            title = headings[i]
        row = items[i]
        for kind in ("ex", "sol"):
            assert len(row[kind]) in (0, 5), i + 1
        yield [i + 1, folios.get(i, "cover"), title,
               *[" | ".join(row[k]) for k in ("fig", "tab", "eq", "lst", "ex", "sol")], len(links[i])]


if __name__ == "__main__":
    with pymupdf.open(PDF) as book:
        rows = list(index(book))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["PDF page", "Printed page", "Section", "Figures", "Tables", "Equations",
                  "Listings", "Exercises", "Solutions", "Internal links"])
    out.writerows(rows)
