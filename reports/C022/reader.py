"""Assemble a self-contained listing, program and transcript reader."""
import csv
from html import escape
import json
import re

from index_code import BOOK, HERE, NOTE, ROOT, excerpts, program_rows


def math_text(match):
    # The only inline TeX forms in the review notes. Fail on an unfamiliar command.
    text = match[1].replace(r"\mathcal R", "ℛ").replace(r"\bar d", "d̄")
    text = text.replace(r"\sqrt{", "√(").replace(r"15)}", "15))")
    for cmd, symbol in (("succ"," ≻ "), ("lambda","λ"), ("simeq"," ≃ "), ("times"," × "),
                        ("beta","β"), ("cdot","·"), ("delta","δ"), ("omega","ω"),
                        ("rho","ρ"), ("sigma","σ"), ("sum","∑"), ("log","log"), ("exp","exp")):
        text = text.replace("\\"+cmd,symbol)
    text = text.replace("-", "−").replace("^{2^{−t}}", "<sup>2<sup>−t</sup></sup>")
    for sign, tag in (("_","sub"), ("^","sup")):
        text = re.sub(re.escape(sign)+r"(?:\{([^{}]+)\}|([a-zA-Z0-9]))",
                      lambda m: f"<{tag}>{m[1] or m[2]}</{tag}>", text)
    if any(c in text for c in "\\{}^_"):
        raise ValueError(text)
    return '<span class="formula">'+text+'</span>'


def note(text):
    text = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", text.replace("**Fixed** · ", ""))
    text = re.sub(r"\$([^$]+)\$", math_text, escape(text))
    return re.sub(r"\x60([^\x60]+)\x60", r"<code>\1</code>", text)


def build():
    notes = {}
    for path in sorted(HERE.glob("ch??.md")):
        for line in path.read_text().splitlines():
            if NOTE.match(line):
                _, name, check, result, _ = [s.strip() for s in line.split("|")]
                notes[name] = [note(check), note(result)]
    programs = {}
    with (HERE/"programs.csv").open(newline="") as f:
        saved = list(csv.DictReader(f))
    assert saved == list(program_rows())
    for row in saved:
        key = row["Program"]
        src = BOOK/row["Program under book/saim"]
        out = BOOK/row["Transcript under book/saim"]
        programs[key] = dict(file=src.name, code=src.read_text().splitlines(),
                             output=out.read_text().rstrip(), task=row["Reader task"],
                             review=notes.pop("Program "+key))
    items = []
    with (HERE/"listings.csv").open(newline="") as f:
        for row, current in zip(csv.DictReader(f), excerpts(), strict=True):
            assert current.items() <= row.items()
            key = row["Listing"]
            caption = re.sub(r"\\texttt\{([^}]+)\}", r"\1", row["Caption"]).replace(r"\_", "_")
            title = re.sub(r"\$([^$]+)\$", lambda m: m[1].replace("^n","ⁿ").replace("^2","²"),caption)
            items.append(dict(id=key, title=title.rstrip("."), program=row["Program"],
                              page=row["Printed page"], pdf=row["PDF page"],
                              first=int(row["First"]), last=int(row["Last"]),
                              review=notes.pop("Listing "+key)))
    assert not notes and len(items) == 154 and len(programs) == 72
    data = json.dumps(dict(programs=programs, items=items), ensure_ascii=False,
                      separators=(",",":")).replace("<", r"\u003c")
    path = ROOT/"output/Code-and-Results.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text((HERE/"reader.template.html").read_text().replace("/*DATA*/null",data))
    print(path)


if __name__ == "__main__":
    build()
