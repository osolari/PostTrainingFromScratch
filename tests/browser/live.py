"""Exercise the deployed HTTPS site in macOS WebKit. Run python3 tests/browser/live.py."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit
from xml.etree.ElementTree import fromstring

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "tests/browser"
SAMPLE = {"", "ch01/1/", "ch07/solutions/", "ch09/6/", "ch10/6/",
          "figures/", "labs/", "programs/", "downloads/"}
WIDTHS = (1024, 1280, 390, 320, 360, 768)


def documents():
    """Compare the live sitemap with all expected book routes before opening them."""
    base = re.search(r"^site_url:\s+(https://\S+/)", (ROOT / "mkdocs.yml").read_text(), re.M)[1]
    paths = {"", "front/", "preface/", "introduction/", "illustrations/", "references/",
             "figures/", "practice/", "programs/", "labs/", "downloads/"}
    labs = {}
    for chapter in range(1, 13):
        name = f"ch{chapter:02}"
        paths.update(f"{name}/{suffix}" for suffix in ("", "exercises/", "solutions/"))
        paths.update(f"{name}/{s}/" for s in range(1, 7))
        lab, = (ROOT / "book/saim" / name).glob("*.html")
        labs[base + "labs/" + lab.name] = chapter
    sitemap = subprocess.check_output(["curl", "-fsS", "--retry", "2", "--max-time", "20",
                                       base + "sitemap.xml"])
    found = [el.text for el in fromstring(sitemap).iterfind(".//{*}loc")]
    if sorted(found) != sorted(base + p for p in paths):
        raise SystemExit("The published sitemap does not match the 119 reading routes.")
    return base, paths, labs


def main():
    work = ROOT / "build/browser/live" / datetime.now().strftime("%Y%m%d-%H%M%S")
    work.mkdir(parents=True)
    print("Writing WebKit results to", work, flush=True)
    exe = work / "webkit"
    subprocess.run(["clang", "-Wno-deprecated-declarations", "-fobjc-arc", "-framework", "WebKit",
                    "-framework", "AppKit", HERE / "webkit.m", "-o", exe], check=True)
    # Small independent batches bound WebKit's image cache during a full-book pass.
    base, paths, labs = documents()
    rest = sorted(base + p for p in paths - SAMPLE)
    jobs = [("reader", True, rest[i:i+8]) for i in range(0, len(rest), 8)]
    jobs += [("reader", False, [base + p]) for p in sorted(SAMPLE)]
    jobs += [("labs", False, [url]) for url in labs]

    def run(job):
        number, (kind, single, urls) = job
        args = [exe, work, HERE / (kind + ".js"), *(["--single"] if single else []), *urls]
        with (work / f"batch-{number:02}.log").open("w") as log:
            proc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
        runs = []
        for url in urls:
            name = urlsplit(url).path.strip("/").replace("/", "-")
            for width in WIDTHS[:1] if single else WIDTHS:
                file = work / f"{name}-{width}.json"
                errors = []
                if file.exists():
                    result = json.loads(file.read_text())
                    if result["width"] != width:
                        errors.append("Incorrect viewport width")
                    if kind == "reader":
                        errors.extend(k for k, ok in result["results"].items() if ok is not True)
                        if errors:
                            print(url, width, errors, result.get("zoom"), flush=True)
                    else:
                        errors.extend(result["errors"])
                        if result["chapter"] != labs[url]:
                            errors.append("Wrong lab chapter")
                else:
                    errors.append("Missing result")
                if width in (1280, 390, 320, 768):
                    suffix = "-expanded.png" if width in (320, 768) else ".png"
                    if not (work / (file.stem + suffix)).is_file():
                        errors.append("Missing screenshot")
                runs.append(dict(url=url, width=width, file=file.name, errors=errors, batch=number))
        print(f"Batch {number:02} · {len(runs)} runs · exit {proc.returncode}", flush=True)
        return proc.returncode, runs

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(run, enumerate(jobs)))
    runs = [item for _, entries in results for item in entries]
    counts = Counter(problem for item in runs for problem in item["errors"])
    (work / "results.json").write_text(json.dumps(runs, indent=2) + "\n")
    print(f"{len(runs)} browser runs, {len(list(work.glob('*.png')))} screenshots")
    for issue, count in counts.most_common(12):
        print(count, issue)
    if counts or any(rc for rc, _ in results):
        raise SystemExit("Review failing checks and batch logs in " + str(work))


if __name__ == "__main__":
    main()
