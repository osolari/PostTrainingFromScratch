"""Build an offline reader for the C021 notes, using crops of the actual TeX pages.

Requires PyMuPDF. The optional previous PDF must be the C020 edition.
"""
import argparse
from base64 import b64encode
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import re

import pymupdf
from index_visuals import AUX, HERE, LABEL, NOTES, PDF, ROOT


def notes():
    for f in [HERE/"intro.md", *sorted(HERE.glob("ch??.md"))]:
        for line in f.read_text().splitlines():
            if NOTES.match(line):
                _, name, check, reading, _ = [s.strip() for s in line.split("|")]
                changed = reading.startswith("**Revised**")
                def plain(t):
                    return re.sub(r'\[([^]]+)\]\([^)]+\)', r'\1', t).replace('**Revised** · ', '')
                yield name, (plain(check), plain(reading), changed)


def picture(doc, anchor, row):
    """The destination sits above the whole float. Tables have captions first."""
    pg = doc[anchor["page"]]
    item = row["Item"]
    assert pg.number+1 == int(row["PDF page"])
    top = pg.rect.height - anchor["to"][1]
    boxes = [b for b in pg.get_text("blocks") if item+"." in b[4] and b[1] >= top-2]
    cap = next(b for b in boxes if b[4].strip().startswith(item+".") or "\n"+item+"." in b[4])
    bottom = cap[3]
    if item.startswith("Table"):
        rules = [r.y0 for obj in pg.get_drawings() if (r := obj["rect"]).width >= 418
                 and r.height < 1 and bottom < r.y0 < 774]
        assert len(rules) >= 3, item
        bottom = max(rules)
    assert 45 < top < bottom < 778, (item, top, bottom)
    # Keep the original contrast, text and vector geometry at 180 dpi.
    pix = pg.get_pixmap(clip=(55, top, 492, bottom+4), dpi=180, alpha=False)
    return "data:image/png;base64," + b64encode(pix.tobytes("png")).decode("ascii")


def build(previous):
    anchors = {key: dest for key, _, _, _, dest in LABEL.findall(AUX.read_text())}
    audit = dict(notes())
    out = []
    with ExitStack() as stack:
        pdf = stack.enter_context(pymupdf.open(PDF))
        targets = pdf.resolve_names()
        if previous:
            old = stack.enter_context(pymupdf.open(previous))
            prior = old.resolve_names()
        with (HERE/"visuals.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                name = row['Item']
                check, reading, changed = audit.pop(name)
                anchor = anchors[row['Label']]
                entry = dict(name=name, title=row['Title in visual index'], page=row['Printed page'],
                             pdf=row['PDF page'], check=check, reading=reading, changed=changed,
                             pic=picture(pdf, targets[anchor], row))
                if previous and changed:
                    entry["old"] = picture(old, prior[anchor], row)
                out.append(entry)
    assert not audit and len(out) == 308
    source = (HERE/"gallery.template.html").read_text()
    target = ROOT/"output/Figures-and-Tables.html"
    data = json.dumps(out, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    target.write_text(source.replace('/*VISUALS*/[]', data))
    print(target, len(out), 'current images and', sum('old' in v for v in out), 'earlier images')


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--previous', type=Path)
    build(args.parse_args().previous)
