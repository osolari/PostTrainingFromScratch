"""Verify the two source snapshots and optionally expand the PTFS reading copy."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PTFS = ROOT / "history/ptfs-da41a4f.zip"
SAIM = ROOT / "history/SAIM_book_template_v1.2_1.zip"
DIGESTS = {
    PTFS: "6abdd173516612e6f2ad86da30b72590addb813b9587aedda77bd8ca9550a0b5",
    SAIM: "7941f36b94cd7db36bff0cdb7daa45abb9c425ac22b71fcca0d82629131f8078",
}


def verify():
    for path, digest in DIGESTS.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source snapshot changed: {path}")


def extract():
    dest = ROOT / "build/sources"
    with ZipFile(PTFS) as archive:
        for name in archive.namelist():
            file = dest / name
            if file.exists() and not name.endswith("/") and file.read_bytes() != archive.read(name):
                raise SystemExit(f"Preserving changed reading copy at {file}. Move it before rerunning.")
        archive.extractall(dest)
    print("Read the draft at", dest / "ptfs/book/chapters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    verify()
    if parser.parse_args().extract:
        extract()
