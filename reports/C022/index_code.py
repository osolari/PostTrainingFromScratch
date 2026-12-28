"""Map the active SAIM code excerpts to source lines, PDF pages and review notes."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOOK = ROOT/"book/saim"
TEX = BOOK/"latex_book_skeleton"
PDF = ROOT/"output/pdf/Post-Training-from-Scratch.pdf"
AUX = ROOT/"build/tex/main.aux"
EVENT = re.compile(
    r"\\input\{([^}]+)\}|\\(?:re)?newcommand\{\\codechapter\}\{(ch\d+)\}|"
    r"\\sourcepart(?:\[[^]]*\])?\{(\w+)\}\{(\d+)\}\{(\d+)\}\{(.+?)\}\{([\w-]+)\}\s*$|"
    r"\\transcript(?:\[([^]]*)\])?\{(\w+)\}", re.M)
LABEL = re.compile(r"\\newlabel\{lst:([^}@]+)\}\{\{([\d.]+)\}\{(\d+)\}"
                   r"\{.*\}\{(lstlisting\.[\d.]+)\}\{\}\}$", re.M)
NOTE = re.compile(r"^\| ((?:Program|Listing) (\d+)\.\d+) \|", re.M)


def walk(file="main.tex"):
    """Visit only material included in the manuscript, in print order."""
    text = re.sub(r"(?<!\\)%[^\n]*", "", (TEX/file).read_text())
    for m in EVENT.finditer(text):
        if m[1]:
            yield from walk(m[1] if m[1].endswith(".tex") else m[1]+".tex")
        else:
            yield file, text.count("\n", 0, m.start())+1, m


def program_rows():
    with (BOOK/"section_data/section_status.csv").open() as f:
        entries = list(csv.DictReader(f))
    for e in entries:
        ch, step = int(e["chapter"]), int(e["step"])
        src = BOOK/e["program"]
        ref = BOOK/"reference"/f"ch{ch:02}"/src.with_suffix(".txt").name
        yield {"Program": f"{ch}.{step}", "Reader task": e["reader_task"],
               "Program under book/saim": e["program"],
               "Transcript under book/saim": str(ref.relative_to(BOOK)),
               "Review": f"ch{ch:02}.md", "Program SHA-256": sha256(src.read_bytes()).hexdigest(),
               "Output SHA-256": sha256(ref.read_bytes()).hexdigest()}


def excerpts():
    chapter = None
    counter = Counter()
    for file, line, m in walk():
        if m[2]:
            chapter = m[2]
            continue
        assert file.startswith(f"chapters/{chapter}/"), (file, chapter)
        ch = int(chapter[2:])
        if m[9]:
            continue
        counter[ch] += 1
        step, start, end, title, key = m.group(3, 4, 5, 6, 7)
        src = BOOK/chapter/"01_main-chapter-code"/f"step_{step}.py"
        lines = src.read_text().splitlines()
        a, b = int(start), int(end)
        assert 1 <= a <= b <= len(lines), (file, line, a, b)
        assert lines[a-1].strip() and lines[b-1].strip(), (key, a, b)
        snippet = "\n".join(lines[a-1:b])
        yield {"Listing": f"{ch}.{counter[ch]}", "Program": f"{ch}.{int(step[:2])}",
               "Program under book/saim": str(src.relative_to(BOOK)),
               "First": start, "Last": end, "Caption": title, "Label": "lst:"+key,
               "TeX file": file, "Line": str(line), "Review": chapter+".md",
               "Excerpt SHA-256": sha256(snippet.encode()).hexdigest()}


def outputs():
    for file, line, m in walk():
        if not m[9]:
            continue
        chapter = file.split("/")[1]
        source = BOOK/"reference"/chapter/f"step_{m[9]}.txt"
        opts = dict(re.findall(r"(firstline|lastline)=(\d+)", m[8] or ""))
        size = len(source.read_text().splitlines())
        a, b = int(opts.get("firstline", 1)), int(opts.get("lastline", size))
        assert 1 <= a <= b <= size, (file, line)
        yield {"Program": f"{int(chapter[2:])}.{int(m[9][:2])}",
               "Transcript under book/saim": str(source.relative_to(BOOK)),
               "First": str(a), "Last": str(b), "TeX file": file, "Line": str(line)}


def reviewed():
    for ch in range(1, 13):
        for name, chapter in NOTE.findall((HERE/f"ch{ch:02}.md").read_text()):
            assert int(chapter) == ch, name
            yield name


def compact(text):
    # Listings indentation and wrapped lines are layout in PDF text extraction.
    return "".join(text.split()).replace("’", "'").replace("‘", "'").replace("−", "-")


def rendered(rows):
    import pymupdf
    labels = LABEL.findall(AUX.read_text())
    assert len(labels) == len(rows)
    with pymupdf.open(PDF) as doc:
        destinations = doc.resolve_names()
        for row, (key, number, folio, anchor) in zip(rows, labels, strict=True):
            assert ("lst:"+key, number) == (row["Label"], row["Listing"]), (key, number)
            page = destinations[anchor]["page"]
            assert destinations["page."+folio]["page"] == page
            body = doc[page].get_text()
            caption = "Listing "+number+"."
            assert caption in body, (number, page+1)
            text = compact(body.split(caption, 1)[1])
            lines = (BOOK/row["Program under book/saim"]).read_text().splitlines()
            a, b = int(row["First"]), int(row["Last"])
            numbered = "".join(str(i)+compact(lines[i-1]) for i in range(a,b+1))
            if numbered not in text:
                raise ValueError(f"Check listing {number} on PDF page {page+1}")
            yield {"Listing": number, "Printed page": folio, "PDF page": page+1, **row}


def rendered_outputs():
    import pymupdf
    with pymupdf.open(PDF) as doc:
        names = doc.resolve_names()
        pages = [compact(page.get_text()) for page in doc]
        for row in outputs():
            ch = int(row["Program"].split(".")[0])
            start = names["chapter."+str(ch)]["page"]
            stop = names["chapter."+str(ch+1)]["page"] if ch < 12 else len(doc)
            path = BOOK/row["Transcript under book/saim"]
            lines = path.read_text().splitlines()
            text = compact("".join(lines[int(row["First"])-1:int(row["Last"])]))
            matches = [n for n in range(start, stop) if text in pages[n]]
            assert len(matches) == 1, (row, matches)
            page, = matches
            folio = page - names["chapter.1"]["page"] + 1
            assert names["page."+str(folio)]["page"] == page
            yield {"Program": row["Program"], "Printed page": folio, "PDF page": page+1, **row}


def write(name, rows):
    with (HERE/name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    programs = list(program_rows())
    listings = list(rendered(list(excerpts())))
    blocks = list(rendered_outputs())
    assert (len(programs), len(listings), len(blocks)) == (72, 154, 158)
    assert Counter(reviewed()) == Counter(
        [f"Program {r['Program']}" for r in programs]+[f"Listing {r['Listing']}" for r in listings])
    write("programs.csv", programs)
    write("listings.csv", listings)
    write("outputs.csv", blocks)
    print(f"{len(programs)} programs, {len(listings)} listings on "
          f"{len(set(r['PDF page'] for r in listings))} PDF pages.")
