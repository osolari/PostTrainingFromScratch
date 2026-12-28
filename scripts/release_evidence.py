"""Bind the three tested downloads and exported reader to their build inputs.

These local records detect stale or mixed builds. They are not signatures.
Only a producer writes a record. Inspecting a staging directory never does.
"""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "build/publication"
REPLAY = ROOT / "build/replay"


def inventory(files, root):
    result = {}
    for path in files:
        key = path.relative_to(root).as_posix()
        if key in result or path.is_symlink() or not path.is_file() or ".." in path.parts:
            raise ValueError(f"Invalid or duplicate publication file {key}")
        result[key] = sha256(path.read_bytes()).hexdigest()
    if not result:
        raise ValueError("Missing publication inventory")
    return result


def evidence(kind, sources, products, base):
    return dict(version=1, kind=kind, status="complete", sources=inventory(sources, ROOT),
                artifacts=inventory(products, base))


def record(kind, sources, products, base=ROOT):
    data = evidence(kind, sources, products, base)
    STORE.mkdir(parents=True, exist_ok=True)
    temp = STORE / f"{kind}.tmp"
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8")
    temp.replace(STORE / f"{kind}.json")


def require(kind, sources, products, base=ROOT):
    path = STORE / f"{kind}.json"
    if not path.is_file() or json.loads(path.read_bytes()) != evidence(kind, sources, products, base):
        raise ValueError(f"Missing or stale {kind} build record. Rebuild with make reader.")


def site_inputs():
    from book.saim.tools.run_record import validate_replay
    from scripts.build_book import NAME, MAP_NAME, publication_files, map_files
    from scripts.pack_companion import companion_files

    validate_replay(REPLAY)
    for kind, sources, product in (
        ("book", publication_files(), f"pdf/{NAME}.pdf"),
        ("map", map_files(), f"pdf/{MAP_NAME}.pdf"),
        ("companion", companion_files(), "sources/Chapters-1-12-Tiny-Lab.zip"),
    ):
        require(kind, sources, [ROOT / "output" / product])
        yield STORE / f"{kind}.json"
    yield REPLAY / "manifest.json"
    yield ROOT / "mkdocs.yml"
    for name in ("C018/exercises", "C020/sources", "C021/visuals", "C022/programs",
                 "C022/listings", "C024/pages"):
        yield ROOT / "reports" / f"{name}.csv"
    for name in ("reader.py", "walkthrough.py", "requirements.txt"):
        yield ROOT / "website" / name
    for folder in ("docs", "theme"):
        for file in (ROOT / "website" / folder).rglob("*"):
            if file.is_file():
                yield file


def record_site(site):
    record("site", site_inputs(), (f for f in site.rglob("*") if f.is_file()), site)
