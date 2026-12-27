"""Keep the TeX project self-contained and compare it with the programs."""
import argparse
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1]
MIRROR = BOOK / "latex_book_skeleton/shared/code"


def sync(write=False):
    sources = [*BOOK.glob("ch*/01_main-chapter-code/step_*.py"),
               *BOOK.glob("reference/ch*/step_*.txt"),
               BOOK / "reference/ch02/sft_parent.json", BOOK / "reference/ch03/reward.json",
               BOOK / "reference/ch04/control.json", BOOK / "reference/ch05/ppo.json",
               BOOK / "reference/ch05/study.csv", BOOK / "reference/ch06/dpo.json",
               BOOK / "reference/ch07/groups.csv", BOOK / "reference/ch08/swap.csv",
               BOOK / "reference/ch09/pools.csv", BOOK / "reference/ch10/judges.json",
               BOOK / "reference/ch10/rounds.csv", BOOK / "reference/ch11/checkpoint.json",
               BOOK / "reference/ch11/students.csv"]
    expected = set()
    for source in sources:
        chapter = source.parents[1] if source.suffix == ".py" else source.parent
        dest = MIRROR / chapter.name / source.name
        expected.add(dest)
        if write:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(source.read_bytes())
        if not dest.exists() or dest.read_bytes() != source.read_bytes():
            raise SystemExit(f"Stale listing: {dest}. Review and run sync_listings.py --write.")
    for extra in set(MIRROR.glob("ch*/*")) - expected:
        if not extra.is_file():
            continue
        raise SystemExit(f"Orphan listing: {extra}")
    print(f"Verified {len(expected)} programs, transcripts, datasets and checkpoints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    sync(parser.parse_args().write)
