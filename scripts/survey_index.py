"""Index the selected survey's actual TeX conventions without running its code."""
import argparse
import csv
from collections import defaultdict
from io import StringIO
import re
from zipfile import ZipFile

from scripts.sources import ROOT, SURVEY, members, verify

MAP = ROOT / "docs/import-map.csv"
INDEX = ROOT / "docs/survey-index.csv"

# Narrow broad file destinations by subsection in the pinned original. The
# section header and any unnumbered opening paragraphs use the file default.
SUBSECTIONS = {
    "2": ["01 04", "04 06 C", "03 06", "04 05", "B"],
    "4": ["02", "02", "02"],
    "5": ["03 05", "03", "05", "05", "05 11 F"],
    "6": ["06", "06 C", "06 C", "06", "06"],
    "7": ["06", "06", "06", "06 E"],
    "8": ["04 07", "07 D", "07 D", "03 09 11", "07 D", "07 D", "07"],
    "9": ["09", "11", "08 11 F", "09", "03 09"],
    "10": ["10 11", "10", "10", "10"],
    "11": ["05 12", "12", "06 12", "06 12", "07 12", "03 05 12", "09 12", "12"],
    "12": ["03 08 12", "12", "03 05 08 12 G", "12"],
    "13": ["04 12 C", "06 C", "04 06 C", "12"],
    "14": ["06 12", "12 G", "08 09 12", "03 12", "12", "12 G"],
    "15": ["12", "12 H", "12"],
    "A": ["04 05 H", "03 05 H", "06 H", "07 12 H", "08 09 11 H", "10 H",
          "12 H", "06 E H", "07 H", "09 H", "11 H"],
    "B": ["02 D", "03 D", "05 D", "06 D", "06 D", "06 D", "06 D", "06 D",
          "07 D", "07 D", "07 D", "07 D", "12 D", "05 D"],
    "C": ["04 C", "06 C", "07 C", "04 07 C", "06 C", "06 C"],
    "D": ["06 E", "E", "E"],
    "E": ["01 D", "01 02", "01 03 05 12", "01 06", "06", "07 08", "10", "08"],
    "F": ["05 11 F", "05 11 F", "11 F", "11 F", "08 11 F", "10 11 F", "11 F"],
    "G": ["08", "08 09", "08 11 12"],
    "H": ["05 06 07 08 G", "05 06 07 G", "03 10 12 G"],
}

HEADING = re.compile(r"\\((?:sub){0,2}section)(\*?)\{(.*)\}\s*$")
SYMBOL = re.compile(r"\\(label|tag|cite[pt]|Cref|eqref|includegraphics|begin)(?:\[[^]]*\])?\{([^}]+)\}")
BLOCKS = {"equation", "equation*", "align", "align*", "definition", "remark",
          "figure", "subfigure", "table", "tikzpicture", "algorithm", "proof", "proposition"}


def landmarks(path, text, unit, targets):
    sub = detail = 0
    code, heading = unit, "Abstract"
    for n, line in enumerate(text.splitlines(), 1):
        # Preserve escaped percent signs, omit commented-out labels.
        line = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
        match = HEADING.fullmatch(line.strip())
        if match:
            kind, star, heading = match.groups()
            if kind == "subsection":
                sub += 1
                detail = 0
                code = f"{unit}{star or '.'}{sub}"
                targets = SUBSECTIONS[unit][sub - 1]
            elif kind == "subsubsection":
                detail += 1
                code = f"{unit}.{sub}.{detail}"
            yield path, n, code, kind, heading, targets
        if n == 1 and unit == "abstract":
            yield path, n, code, "abstract", heading, targets
        for kind, value in SYMBOL.findall(line):
            if kind == "begin":
                if value in BLOCKS:
                    yield path, n, code, value, heading, targets
            else:
                for key in value.split(","):
                    yield path, n, code, kind, key.strip(), targets
    if len(SUBSECTIONS.get(unit, [])) != sub:
        raise ValueError(f"Review subsection destinations for {path}")


def rows():
    with MAP.open(encoding="utf-8", newline="") as f:
        mapping = {r["source"]: r for r in csv.DictReader(f)}
    with ZipFile(SURVEY) as archive:
        files = dict(members(archive, SURVEY.stem))
    if set(mapping) != set(files):
        raise ValueError("Survey file coverage has changed")
    citations = defaultdict(set)
    for name in re.findall(r"^\\input\{(sections/[^}]+)\}", files["main.tex"].decode(), re.M):
        path = name + ".tex"
        row = mapping[path]
        for record in landmarks(path, files[path].decode(), row["unit"], row["targets"]):
            if record[3] in ("citet", "citep"):
                citations[record[4]].update(record[5].split())
            yield record
    path = "reference/references.bib"
    for n, line in enumerate(files[path].decode().splitlines(), 1):
        match = re.match(r"^@\w+\{([^,]+),", line)
        if match:
            key = match.group(1)
            targets = sorted(citations[key] | {"refs"})
            yield path, n, "references", "bibkey", key, " ".join(targets)


def render():
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["source", "line", "unit", "kind", "identifier", "targets"])
    writer.writerows(rows())
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify()
    content = render()
    if parser.parse_args().write:
        INDEX.write_text(content, encoding="utf-8")
    elif INDEX.read_text(encoding="utf-8") != content:
        raise SystemExit("Review the survey index and rerun with --write")
    print(f"Indexed {len(content.splitlines()) - 1} survey locations")
