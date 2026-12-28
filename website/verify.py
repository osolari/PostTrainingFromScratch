"""Check the published reader offline. Usage: python website/verify.py [site-directory]."""
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import posixpath
import re
import sys
from urllib.parse import unquote, urlsplit
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.pack_companion import companion_files
from scripts.release_evidence import require, site_inputs
from website.walkthrough import walkthroughs

BOOK = ROOT / "book/saim"
PDF = "downloads/Post-Training-from-Scratch.pdf"
ZIP = "downloads/Chapters-1-12-Tiny-Lab.zip"
PRIVATE = re.compile(r"/(?:Users|home|private/var|mnt/data)/|[A-Z]:[\\/]Users[\\/]|"
                     r"file://|localhost|127\.0\.0\.1|\.codex/|CLAUDE_BASED|SAIM_book_template|"
                     r"-----BEGIN [A-Z ]*PRIVATE KEY|gh[pousr]_[A-Za-z0-9]{30,}", re.I)


def check(ok, message):
    if not ok:
        raise SystemExit(f"Reader check failed: {message}")


def rows(file, count):
    with (ROOT / "reports" / file).open(encoding="utf8", newline="") as source:
        data = list(csv.DictReader(source))
    check(len(data) == count, file)
    return data


def public(name, text):
    check(not PRIVATE.search(text), f"private path or credential in {name}")
    return text


def target(origin, url):
    """Resolve file-relative URLs without allowing a host or a site-root dependency."""
    link = urlsplit(url)
    path = unquote(link.path)
    check(not link.scheme and not link.netloc and not path.startswith("/") and "\\" not in path,
          f"{origin} depends on {url}")
    path = posixpath.normpath(posixpath.join(posixpath.dirname(origin), path)) if path else origin
    return path + ("#" + unquote(link.fragment) if link.fragment else "")


class Page(HTMLParser):
    def __init__(self, path, html):
        super().__init__()
        self.path, self.section, self.capture = path, "", ""
        self.ids, self.links, self.code = set(), [], defaultdict(str)
        self.walks = {}
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        key = a.get("id", "")
        if key:
            check(key not in self.ids, f"duplicate #{key} in {self.path}")
            self.ids.add(key)
        if tag == "section":
            self.section = key
        if "data-walk" in a:
            check(tag == "section" and key, f"anonymous walkthrough in {self.path}")
            self.walks[key] = json.loads(a["data-walk"])
        if tag == "code":
            self.capture = key
        for attr in ("href", "src", "data-zoom"):
            if attr in a:
                if tag == "a" and a[attr].startswith(("https://", "http://")):
                    continue  # Only outbound citations may require a network.
                self.links.append([self.section, attr, target(self.path, a[attr]), ""])
                if tag == "a":
                    self.capture = "link"

    def handle_data(self, data):
        if self.capture == "link":
            self.links[-1][3] += data
        elif self.capture:
            self.code[self.capture] += data

    def handle_endtag(self, tag):
        if tag in ("code", "a"):
            self.capture = ""
        if tag == "section":
            self.section = ""


def verify(site):
    def read(path):
        return public(path, (site / path).read_text(encoding="utf8"))

    def hrefs(page):
        return [url for _, attr, url, _ in pages[page].links if attr == "href"]

    programs = rows("C022/programs.csv", 72)
    plates = {r["Item"].replace("Figure ", "figure-").replace("Table ", "table-"): int(r["PDF page"])
              for r in rows("C021/visuals.csv", 308)}
    labs = {"labs/" + file.name: file for file in BOOK.glob("ch[01][0-9]/*.html")}
    downloads = {PDF: ROOT / "output/pdf" / Path(PDF).name, ZIP: ROOT / "output/sources" / Path(ZIP).name,
                 "downloads/methods.pdf": ROOT / "output/pdf/Post-Training-Methods.pdf"}
    assets = {"assets/" + name for name in ("reader.js", "index.js", "reader.css", "syntax.css", "mark.png",
              "fonts/cmunsx.otf", "fonts/cmunss.otf", "fonts/cmuntt.otf", "fonts/OFL.txt")}
    routes = "front preface introduction illustrations references figures practice programs labs downloads".split()
    routes.extend(f"ch{i:02}{suffix}" for i in range(1, 13)
                  for suffix in ("", "/1", "/2", "/3", "/4", "/5", "/6", "/exercises", "/solutions"))
    expected = {"index.html", ".nojekyll", *(r + "/index.html" for r in routes), *assets, *labs, *downloads}
    expected.update(("sitemap.xml", "sitemap.xml.gz"))
    expected.update(f"sheets/p{n}.webp" for n in range(1, 439))
    expected.update(f"plates/{k}.webp" for k in plates)
    files = set()
    for file in site.rglob("*"):
        check(not file.is_symlink(), f"symlink {file}")
        if file.is_file():
            name = file.relative_to(site).as_posix()
            check(file.stat().st_size or name == ".nojekyll", f"empty {name}")
            files.add(name)
    check(not expected - files, f"missing {sorted(expected - files)[:10]}")
    check(not files - expected, f"unexpected publication files {sorted(files - expected)[:10]}")
    require("site", site_inputs(), (site / path for path in files), site)

    sitemap = read("sitemap.xml")
    check(gzip.decompress((site / "sitemap.xml.gz").read_bytes()).decode() == sitemap, "compressed sitemap")
    base = re.search(r"^site_url:\s+(\S+)", (ROOT / "mkdocs.yml").read_text(), re.M)[1].rstrip("/") + "/"
    locations = {e.text for e in fromstring(sitemap).iterfind(".//{*}loc")}
    check(locations == {base, *(base + route + "/" for route in routes)}, "sitemap locations")

    pages = {}
    titles = set()
    for path in sorted(files):
        if not path.endswith(".html"):
            continue
        html = read(path)
        title = re.search(r"<title>([^<]+)</title>", html)
        check(title and title[1] not in titles, f"missing or duplicate page title in {path}")
        titles.add(title[1])
        pages[path] = Page(path, html)
    links = {url for page in pages.values() for _, _, url, _ in page.links}
    for path in assets:
        if path.endswith((".css", ".js", ".txt")):
            text = read(path)
            if path.endswith(".css"):
                links.update(target(path, url) for url in re.findall(r'''url\(['"]?([^'")]+)''', text))
    index = json.loads(read("assets/index.js").removeprefix("window.bookIndex=").strip().removesuffix(";"))
    search = {target("index.html", url) for _, _, url, _ in index}
    links.update(search)
    walks = walkthroughs(BOOK / "reference")
    panels = {"ch09/6": "candidate-replay", "ch10/6": "failure-explorer"}
    expected_walks = {f"{route}/index.html": {key: walks[route]} for route, key in panels.items()}
    check({path: p.walks for path, p in pages.items() if p.walks} == expected_walks,
          "walkthrough data disagrees with the reviewed lists")
    for route, key in (panels | {"ch12/2": "evaluation-audit"}).items():
        check(f"{route}/index.html#{key}" in search, f"unindexed {key}")
    pdf_pages = {f"page={n}" for n in range(1, 439)}
    for url in links:
        path, _, anchor = url.partition("#")
        check(path in files, f"broken asset or link {url}")
        if anchor:
            if path == PDF:
                check(anchor in pdf_pages, url)
            else:
                check(path in pages and anchor in pages[path].ids, f"broken anchor {url}")

    for path, file in (labs | downloads).items():
        check((site / path).read_bytes() == file.read_bytes(), f"stale {path}")
        check(path in hrefs(path.split("/")[0] + "/index.html"), f"unlisted {path}")
    check(len(labs) == 12 and len(plates) == 308, "incomplete lab or plate register")
    for path, count in [(PDF, 438), ("downloads/methods.pdf", 1)]:
        with pymupdf.open(site / path) as doc:
            check(len(doc) == count, path)
            for page in doc:
                public(path, page.get_text())
    with ZipFile(site / ZIP) as archive:
        members = {f.relative_to(ROOT).as_posix() for f in companion_files()}
        check(len(archive.namelist()) == len(members) and set(archive.namelist()) == members,
              "companion inventory")
        for name in archive.namelist():
            check(name.startswith("book/saim/") and ".." not in Path(name).parts, name)
            data = archive.read(name)
            public(name, data.decode("utf8"))
            check(data == (ROOT / name).read_bytes(), f"stale archive member {name}")

    sections = {}
    for path, page in pages.items():
        for key in page.ids:
            if re.fullmatch(r"p\d+|(?:figure|table)-.+", key):
                check(key not in sections, f"duplicate {key}")
                sections[key] = path + "#" + key
    check(set(sections) == {f"p{i}" for i in range(1, 439)} | plates.keys(), "missing or extra sections")
    for key, address in sections.items():
        check(address in search, f"missing search result {address}")
        path = address.split("#")[0]
        refs = [(attr, url) for part, attr, url, _ in pages[path].links if part == key]
        if key in plates:
            image, dest = f"plates/{key}.webp", sections[f"p{plates[key]}"]
        else:
            image, dest = f"sheets/{key}.webp", f"{PDF}#page={key[1:]}"
        for attr, url in [("src", image), ("data-zoom", image), ("href", dest)]:
            check((attr, url) in refs, f"{address} lacks {url}")
        with Image.open(site / image) as img:
            img.verify()

    practice = []
    for row in rows("C018/exercises.csv", 180):
        q, a = ("p" + row[k + " PDF page"] for k in ("Question", "Solution"))
        practice.extend([sections[q], sections[a]])
        for src, dst, label in [(q, a, "Solution"), (a, q, "Exercise")]:
            page = pages[sections[src].split("#")[0]]
            check([src, "href", sections[dst], label + " " + row["Number"]] in page.links, row["Number"])
    check([u for u in hrefs("practice/index.html") if "#p" in u] == practice, "exercise directory")
    for row in programs:
        chapter, step = row["Program"].split(".")
        path = f"ch{int(chapter):02}/{step}/index.html"
        for key, field in [("python", "Program"), ("transcript", "Output")]:
            check(sha256(pages[path].code[key].encode()).hexdigest() == row[field + " SHA-256"],
                  f"altered {key} in {path}")
        for part in ("program", "output"):
            check(path + "#" + part in hrefs("programs/index.html"), f"unlisted {path}#{part}")
    print(f"Verified {len(files)} public files, {len(links)} local destinations, 438 pages, 308 plates, "
          "180 exercise pairs, 72 programs and transcripts, 12 labs and 3 downloads.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "output/site")
