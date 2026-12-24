"""Verify source snapshots and expand only the selected manuscript and PTFS."""
import argparse
from hashlib import sha256
from pathlib import Path
from stat import S_ISLNK
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PTFS = ROOT / "history/ptfs-da41a4f.zip"
SAIM = ROOT / "history/SAIM_book_template_v1.2_1.zip"
SURVEY = ROOT / "history/PostTraining_Survey_Report_CLAUDE_BASED_FINAL_source.zip"
DIGESTS = {
    PTFS: "6abdd173516612e6f2ad86da30b72590addb813b9587aedda77bd8ca9550a0b5",
    SAIM: "7941f36b94cd7db36bff0cdb7daa45abb9c425ac22b71fcca0d82629131f8078",
    SURVEY: "6ceba4b6c7d38b5f26a04058f20b54f5e3fd680dfc81be4fa2b9bea096b0d4d3",
}


def verify():
    for path, digest in DIGESTS.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source snapshot changed: {path}")


def members(archive, prefix):
    """Yield safe paths relative to one exact archive directory."""
    seen = set()
    for item in archive.infolist():
        if not item.filename.startswith(prefix + "/") or item.is_dir():
            continue
        name = item.filename[len(prefix) + 1:]
        if (S_ISLNK(item.external_attr >> 16) or "\\" in name or name in seen
                or set(name.split("/")) & {"", ".", ".."}):
            raise ValueError(f"Unsafe or duplicate entry: {item.filename}")
        seen.add(name)
        yield name, archive.read(item)
    if not seen:
        raise ValueError(f"Missing source tree: {prefix}")


def expand(snapshot, prefix, dest):
    """Leave local edits untouched. Never follow a link in the reading copy."""
    pending = []
    with ZipFile(snapshot) as archive:
        for name, data in members(archive, prefix):
            file = dest / name
            if any(p.is_symlink() for p in (file, *file.parents)):
                raise ValueError(f"Symlink in destination: {file}")
            if file.exists():
                if not file.is_file() or file.read_bytes() != data:
                    raise ValueError(f"Preserving changed reading copy at {file}")
            else:
                pending.append((file, data))
    for file, data in pending:
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as out:
            out.write(data)


def extract():
    dest = ROOT / "build/sources"
    expand(SURVEY, SURVEY.stem, dest / "survey")
    expand(PTFS, "ptfs", dest / "ptfs")
    print("Survey manuscript", dest / "survey/main.tex")
    print("Earlier companion", dest / "ptfs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    verify()
    if parser.parse_args().extract:
        extract()
