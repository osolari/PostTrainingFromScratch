"""Index the LaTeX citations and check them against the built PDF and chapter notes.

Run python3 reports/C020/index_sources.py after make book, with PyMuPDF.
The source scanner is limited to this edition's TeX commands and BibTeX style.
"""
from collections import Counter, defaultdict, deque
import csv
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOOK = ROOT / 'book/saim/latex_book_skeleton'
BIB = BOOK / 'shared/bibliography/references.bib'
INPUT = re.compile(r'\\input\{([^}]+)\}|\\cite[tp]?((?:\[[^\]]*\]){0,2})\{([^}]+)\}')
AUX = ROOT / 'build/tex/main.aux'
PDF = ROOT / 'output/pdf/Post-Training-from-Scratch.pdf'


def bibliography():
    raw = BIB.read_text()
    out = {}
    for kind, key, entry in re.findall(r'^@(\w+)\{([^,]+),(.*?)^\}', raw, re.M | re.S):
        assert key not in out, key
        fields = dict(re.findall(r'^  (\w+) = \{(.*)\},?$', entry, re.M))
        assert {'author', 'title', 'year'} <= fields.keys(), key
        out[key] = dict(fields, kind=kind)
    assert len(out) == len(re.findall(r'^@', raw, re.M))
    return out


def walk(rel='main.tex'):
    raw = (BOOK / rel).read_text()
    text = re.sub(r'(?<!\\)%[^\n]*', '', raw)
    for match in INPUT.finditer(text):
        file, locator, keys = match.groups()
        if file:
            yield from walk(file if file.endswith('.tex') else file + '.tex')
        else:
            number = re.search(r'/ch(\d\d)/', rel)
            report = f'ch{number[1]}.md' if number else 'intro.md'
            line = text.count('\n', 0, match.start()) + 1
            locator = ' '.join(locator.strip('[]').replace('][', ' ').replace('~', ' ').split()).replace('--', '–')
            yield rel, line, report, locator, [k.strip() for k in keys.split(',')]


def plain(text):
    return (text.replace(r"{\'e}", 'é').replace(r'{\"u}', 'ü').replace('$', '')
            .replace('{', '').replace('}', '').replace('--', '–'))


def write(filename, header, rows):
    with (HERE / filename).open('w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(header)
        out.writerows(rows)


def index():
    import pymupdf

    aux = AUX.read_text()
    groups = list(walk())
    bib = bibliography()
    numbers = {k: int(v) for k, v in re.findall(r'\\bibcite\{([^}]+)\}\{\{(\d+)\}', aux)}
    assert set(numbers) == set(bib) and sorted(numbers.values()) == list(range(1, len(bib)+1))
    assert [','.join(g[-1]) for g in groups] == re.findall(r'\\citation\{([^}]+)\}', aux)
    doc = pymupdf.open(PDF)
    names = doc.resolve_names()
    folio = {v['page']: k[5:] for k, v in names.items() if k.startswith('page.')}
    destinations = {k[5:]: v['page'] for k, v in names.items() if k.startswith('cite.')}
    assert destinations.keys() == bib.keys()
    cited = defaultdict(deque)
    uris = defaultdict(set)
    for i, page in enumerate(doc):
        for link in page.get_links():
            dest = link.get('nameddest', '')
            if dest.startswith('cite.'):
                k = dest[5:]
                assert link['page'] == destinations[k], (i, k)
                cited[k].append(i)
            if 'uri' in link and i >= min(destinations.values()):
                uris[link['uri']].add(i)
    counts = Counter(k for *_, keys in groups for k in keys)
    assert counts == Counter({k: len(pages) for k, pages in cited.items()})
    assert set(uris) == {r['url'] for r in bib.values() if 'url' in r}
    sources = []
    for key, n in sorted(numbers.items(), key=lambda entry: entry[1]):
        f = bib[key]
        i = destinations[key]
        if 'url' in f:
            assert uris[f['url']] == {i}, (key, uris[f['url']], i)
        assert f'[{n}]' in doc[i].get_text(), (key, n)
        details = [f.get(x, '') for x in ('journal', 'booktitle', 'publisher', 'howpublished', 'volume', 'number', 'pages', 'note')]
        sources.append([n, key, plain(f['title']), plain(f['author']), f['year'],
                        plain(', '.join(x for x in details if x)), f.get('url', 'history/README.md'),
                        counts[key], folio[i], i+1])
    records = []
    for site, (file, line, report, locator, keys) in enumerate(groups, 1):
        body = (HERE / report).read_text()
        for k in keys:
            assert f'`{k}`' in body, (report, k)
            i = cited[k].popleft()
            chapter = sum(i >= names[f'chapter.{j}']['page'] for j in range(1, 13))
            assert report == ('intro.md' if chapter == 0 else f'ch{chapter:02}.md'), (file, k, i)
            records.append([site, chapter or 'Front', folio[i], i+1, numbers[k], k,
                            locator, file, line, report])
    doc.close()
    write('sources.csv', ['Ref', 'Key', 'Title', 'Authors as cited', 'Year', 'Publication and edition',
                          'Source or repository path', 'Uses', 'Reference folio', 'Reference PDF page'], sources)
    write('citations.csv', ['Site', 'Chapter', 'Printed page', 'PDF page', 'Ref', 'Key', 'Locator in text',
                            'Source relative to LaTeX root', 'Line', 'Review'], records)
    print(f'{len(sources)} entries, {len(groups)} citation sites, {len(records)} links and {len(uris)} source URLs')


if __name__ == '__main__':
    index()
