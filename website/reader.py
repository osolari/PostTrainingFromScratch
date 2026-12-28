"""MkDocs hook for the post-training book. Only reader-facing assets enter the site."""
from __future__ import annotations

import csv
from collections import defaultdict
from hashlib import sha256
from html import unescape
import json
from math import exp
import os
from pathlib import Path
import re

import pymupdf as pdf
from PIL import Image
from markupsafe import Markup
from mkdocs.structure.files import File
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

from website.walkthrough import walkthroughs

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book/saim"
OUT = ROOT / "output"
NAME = "Post-Training-from-Scratch.pdf"
FILE = OUT / "pdf" / NAME
ZIP = "Chapters-1-12-Tiny-Lab.zip"
CACHE = ROOT / "build/reader"
# Labels for navigation. Long titles, page boundaries and section names come from the PDF.
SHORT = ["The first update", "Supervised fine-tuning", "Reward models",
         "Reinforcement learning", "PPO", "DPO", "RLOO and GRPO",
         "Verifiable rewards", "Search and process supervision", "AI feedback",
         "The training pipeline", "Evaluating improvement"]
ACRONYMS = {
    2: "SFT", 3: "RM BT", 4: "RL", 5: "PPO RLHF", 6: "DPO",
    7: "RLOO GRPO", 8: "RLVR", 9: "PRM", 10: "RLAIF CAI",
}
GROUPS = [
    ("I", "From a language model to an assistant", 0, 2),
    ("II", "Learning from human preferences", 2, 5),
    ("III", "Direct preferences and alternative policy optimization", 5, 7),
    ("IV", "Reasoning and verifiable rewards", 7, 9),
    ("V", "Learning from models", 9, 11),
    ("VI", "Evidence, limitations and open research", 11, 12),
]
CHAPTERS = [
    "Trace a single gradient step through two answers and two readers.",
    "Turn a chat record into supervised targets and save the four-step policy.",
    "Fit a score to 28 decisive votes. See why more samples can make the answer worse.",
    "Compute exact values and advantages at every choice in a reply.",
    "Reuse a batch of 32 replies and track an answer that never appeared.",
    "Fit the votes directly. Find out what they leave undetermined.",
    "Replace the critic with other replies to the same question.",
    "Keep the trainer fixed and replace its learned reward with a rule.",
    "Check the steps behind an answer and count the cost of every attempt.",
    "Ask a judge to choose, revise the answer and study repeated feedback.",
    "Train a smaller model on selected replies and replay the whole pipeline.",
    "Return to the second reader and test which improvements survive.",
]


def records(name):
    with (ROOT / "reports" / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def webp(page, box, path, scale=3):
    """Rasterize the typeset mathematics once per edition, even during mkdocs serve."""
    if os.environ.get("BOOK_RELEASE") == "1" or not path.exists():
        pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), clip=box, alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        image.save(path, format="WEBP", lossless=True, method=2)
    with Image.open(path) as image:
        return image.size


def picture_box(page, destination, label):
    """Use the float's top anchor and its caption or bottom rule."""
    top = page.rect.height - destination["to"][1]
    caption = next(b for b in page.get_text("blocks") if b[1] >= top - 2 and
                   any(line.startswith(label + ".") for line in b[4].strip().splitlines()))
    bottom = caption[3]
    if label.startswith("Table"):
        bottom = max(d["rect"].y0 for d in page.get_drawings()
                     if d["rect"].width >= 418 and d["rect"].height < 1
                     and bottom < d["rect"].y0 < 774)
    assert 45 < top < bottom < 778, label
    return pdf.Rect(53, top - 1, 493, bottom + 4)


def proof_box(page):
    # The supplied SAIM design has an asymmetric outer margin.
    if not page.number:
        return page.rect
    return pdf.Rect(45, 50, 502, 778)


def floats(doc):
    targets = doc.resolve_names()
    keys = [link["nameddest"] for n in range(16, 26) for link in doc[n].get_links()]
    keys.sort(key=lambda k: (targets[k]["page"], -targets[k]["to"][1]))
    rows = records("C021/visuals.csv")
    for k, r in zip(keys, rows, strict=True):
        target = targets[k]
        assert target["page"] + 1 == int(r["PDF page"]), r
        kind, num = r["Item"].split()
        yield r, target, kind.lower() + "-" + num


def cache():
    folder = CACHE / ("v1-" + sha256(FILE.read_bytes()).hexdigest()[:16])
    folder.mkdir(exist_ok=True, parents=True)
    return folder


def render(doc, folder):
    for page in doc:
        webp(page, proof_box(page), folder / f"p{page.number+1}.webp")
    for r, dest, key in floats(doc):
        page = doc[dest["page"]]
        webp(page, picture_box(page, dest, r["Item"]), folder / f"{key}.webp")


def path_url(route):
    return f"{route}/index.html" if route else "index.html"


def article_pages(doc):
    """Turn the outline into consecutive, non-overlapping reading units."""
    outline = doc.get_toc()
    assert len(doc) == 438 and outline[9][2] == 27 and len(outline) == 118
    chapters, articles = [], []

    def add(route, title, start, ch=None, step=None, label="Introduction"):
        data = dict(route=route, url=path_url(route), title=title, start=start,
                    chapter=ch, step=step, label=label, pages=[])
        if articles:
            articles[-1]["stop"] = start - 1
        articles.append(data)
        return data

    add("front", "Cover and contents", 1, label="Front matter")
    add("preface", "Preface", 5, label="Front matter")
    add("introduction", "Introduction", 6, label="The experiment")
    add("illustrations", "Figures and tables", 17, label="Printed index")
    for n in range(1, 13):
        main, *parts = outline[n*9:(n+1)*9]
        base = f"ch{n:02}"
        ch = add(base, main[1], main[2], n, label=f"Chapter {n}")
        ch.update(short=SHORT[n-1], intro=CHAPTERS[n-1], parts=[])
        chapters.append(ch)
        for i, (_, title, start) in enumerate(parts, 1):
            step = f"{n}.{i}" if i <= 6 else None
            suffix = str(i) if step else ("exercises" if i == 7 else "solutions")
            ch["parts"].append(add(f"{base}/{suffix}", title, start, n, step,
                                   f"Section {step}" if step else f"Chapter {n}"))
    add("references", "References", outline[-1][2], label="Back matter")
    articles[-1]["stop"] = len(doc)
    return articles, chapters


def text_of(page, box):
    text = page.get_text(clip=box, sort=True)
    return re.sub(r"(?<=\w)-\n(?=[a-z])", "", text).strip()


def first_update():
    """Exponentiate the log probabilities in the printed program output."""
    lines = (BOOK / "reference/ch01/step_06_update.txt").read_text().splitlines()
    values = [[], [], []]
    for line in lines[5:11]:
        batch, tag, *scores = line.split()
        values[int(batch)].append([f"{100*exp(float(s)):.2f}" for s in scores[:2]])
    return values


def assemble(config, files, doc):
    folder = cache()
    render(doc, folder)
    articles, chapters = article_pages(doc)
    pages = {n: art for art in articles for n in range(art["start"], art["stop"]+1)}
    paths = {a["route"]: a for a in articles}
    steps = {a["step"]: a for a in articles if a["step"]}
    directory = {"figures": "Figures and tables", "practice": "Exercises and solutions",
                 "labs": "Interactive labs", "programs": "Programs and transcripts",
                 "downloads": "Downloads"}
    for route, title in directory.items():
        paths[route] = dict(title=title, route=route, url=path_url(route))
    for route, a in paths.items():
        files.append(File.generated(config, route + "/index.md", content="# " + a["title"] + "\n"))

    def asset(public, local):
        files.append(File.generated(config, public, abs_src_path=str(local)))
        return public

    def destination(n):
        return pages[n]["url"] + f"#p{n}"

    index = []

    def search(label, name, href, words=""):
        index.append([label, name, href, " ".join(words.split())])

    for a in paths.values():
        aliases = ACRONYMS.get(a["chapter"], "") if "parts" in a else ""
        search(a.get("label", "Library"), a["title"], a["url"], aliases)
    for route, data in walkthroughs(BOOK / "reference").items():
        paths[route]["walk"] = data
    search("Section 9.6", "Candidate replay", "ch09/6/index.html#candidate-replay",
           "Four draws SFT selection imitation preference RLOO GRPO")
    search("Section 10.6", "Failure explorer", "ch10/6/index.html#failure-explorer",
           "Held-out lists count selector fitted Bradley Terry outcome process")
    search("Section 12.2", "Evaluation audit", "ch12/2/index.html#evaluation-audit",
           "audit_evaluation.py overlap resampling")
    asset("downloads/" + NAME, FILE)
    asset("downloads/" + ZIP, OUT / "sources" / ZIP)
    asset("downloads/methods.pdf", OUT / "pdf/Post-Training-Methods.pdf")
    for ch in chapters:
        n = ch["chapter"]
        lab, = (BOOK / ch["route"]).glob("*.html")
        ch["lab"] = asset("labs/" + lab.name, lab)
        ch["question"] = unescape(re.search("<title>(.*?) ·", lab.read_text())[1])
        search(f"Lab {n}", ch["question"], ch["lab"], ch["short"])

    for row in records("C022/programs.csv"):
        key = row["Program"]
        part = steps[key]
        program = row["Program under book/saim"]
        source = (BOOK / program).read_bytes()
        transcript = (BOOK / row["Transcript under book/saim"]).read_bytes()
        assert sha256(source).hexdigest() == row["Program SHA-256"]
        assert sha256(transcript).hexdigest() == row["Output SHA-256"]
        part.update(task=row["Reader task"], filename=Path(program).name,
                    command=f"python3 book/saim/{program}",
                    code=Markup(highlight(source.decode(), PythonLexer(stripnl=False), HtmlFormatter(nowrap=True))),
                    stdout=transcript.decode())
        search(f"Program {key}", part["task"], part["url"]+"#program", part["filename"])
    formatter = HtmlFormatter(style="friendly")
    files.append(File.generated(config, "assets/syntax.css", content=formatter.get_style_defs(".syntax")))
    exercises = records("C018/exercises.csv")
    for row in exercises:
        for kind, slug in [("Question", "Exercise"), ("Solution", "Solution")]:
            num = row["Number"]
            row[kind+" link"] = destination(int(row[kind+" PDF page"]))
            search(f"{slug} {num}", row["Title"], row[kind+" link"])
    for ch in chapters:
        ch["questions"] = [r for r in exercises if int(r["Number"].split(".")[0]) == ch["chapter"]]
        assert len(ch["questions"]) == 15

    visuals, at = [], defaultdict(list)
    for r, dest, key in floats(doc):
        n = dest["page"] + 1
        file = folder / (key+".webp")
        with Image.open(file) as im:
            w, h = im.size
        item = dict(id=key, name=r["Item"], title=r["Title in visual index"], n=n,
                    chapter=pages[n]["chapter"] or 0, label=r["Printed page"],
                    path=asset("plates/"+file.name, file), w=w, h=h, url=destination(n))
        visuals.append(item)
        at[n].append(item)
        search(item["name"], item["title"], "figures/index.html#"+key)
    for row in records("C022/listings.csv"):
        search("Listing "+row["Listing"], steps[row["Program"]]["task"],
               destination(int(row["PDF page"])), row["Program under book/saim"])
    for row in records("C020/sources.csv"):
        search("Reference "+row["Ref"], row["Title"], destination(int(row["Reference PDF page"])),
               row["Authors as cited"]+" "+row["Year"])
    for n, (page, row) in enumerate(zip(doc, records("C024/pages.csv"), strict=True), 1):
        box, file = proof_box(page), folder / f"p{n}.webp"
        with Image.open(file) as im:
            w, h = im.size
        links = []
        for link in page.get_links():
            if link["kind"] == pdf.LINK_URI:
                if not link["uri"].startswith(("https://", "http://")):
                    continue
                href, label = link["uri"], "Open cited work"
                if href.startswith(config.site_url):
                    href = href.removeprefix(config.site_url)
                    label = href.split("#")[-1].replace("-", " ").capitalize()
            else:
                target = link["page"] + 1
                href = destination(target)
                label = f"{pages[target]['title']} · PDF page {target}"
            rect = link["from"] & box
            if rect.is_empty:
                raise ValueError(f"Link outside page {n}")
            dims = ((rect.x0-box.x0)/box.width, (rect.y0-box.y0)/box.height,
                    rect.width/box.width, rect.height/box.height)
            links.append(dict(url=href, label=label, dims=[round(v*100, 4) for v in dims]))
        art = pages[n]
        text = text_of(page, box)
        folio = row["Printed page"]
        if str(n) != row["PDF page"] or (n > 26 and folio != str(n-26)):
            raise ValueError(f"Unexpected folio on PDF page {n}")
        art["pages"].append(dict(n=n, label=folio, url=destination(n), text=text, links=links,
                                 path=asset("sheets/"+file.name, file), w=w, h=h, plates=at[n]))
        search("Page "+folio, row["Section"], destination(n), text)
        for eq in filter(None, row["Equations"].split(" | ")):
            search("Equation "+eq, row["Section"], destination(n))
    data = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    files.append(File.generated(config, "assets/index.js", content="window.bookIndex="+data+";\n"))
    return dict(articles=articles, chapters=chapters, pages=pages, routes=paths, visuals=visuals,
                groups=GROUPS, values=first_update(), book="downloads/"+NAME, companion="downloads/"+ZIP)


def on_files(files, config):
    global library
    with pdf.open(FILE) as doc:
        library = assemble(config, files, doc)
    return files


def on_page_context(context, page, **kwargs):
    route = page.file.src_uri.removesuffix("index.md").rstrip("/")
    context.update(library, route=route, root="../" * len(Path(route).parts))
    article = library["routes"].get(route)
    if article:
        context.update(article=article)
        prefix = article.get("label", "") if article.get("chapter") or route == "illustrations" else ""
        context["page_title"] = f"{prefix} · {article['title']}" if prefix else article["title"]
        context["description"] = article.get("task") or article.get("intro") or context["page_title"]
        if "pages" in article:
            context["ch"] = library["chapters"][article["chapter"]-1] if article["chapter"] else None
            context.update(prev=library["pages"].get(article["start"]-1),
                           following=library["pages"].get(article["stop"]+1))
    return context


def on_post_build(config):
    site = Path(config.site_dir)
    (site / ".nojekyll").touch()
    if os.environ.get("BOOK_RELEASE") == "1":
        from scripts.release_evidence import record_site
        record_site(site)
