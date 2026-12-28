"""Compare full-precision PPO states across platforms, without approving any files."""
import json
from math import isfinite, ulp
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

BOOK = Path(__file__).resolve().parents[2] / "book/saim"
STEP = BOOK / "ch05/01_main-chapter-code/step_05_train.py"
REFERENCE = BOOK / "reference/ch05/ppo.json"


def compare(actual, expected):
    a, b = json.loads(actual), json.loads(expected)
    for key in ("z", "v"):
        left = a["state"].pop(key)
        right = b["state"].pop(key)
        deltas = [abs(x-y) for x, y in zip(left, right, strict=True)]
        if not all(isfinite(d) and d <= 1e-12 for d in deltas):
            raise ValueError(f"Unexpected difference in {key}: {deltas}")
        units = max(d/ulp(y) for d, y in zip(deltas, right))
        print(f"{key}: maximum absolute difference {max(deltas):.6g}, "
              f"maximum difference in reference ULPs {units:g}")
    if a != b:
        raise ValueError("Checkpoint metadata, parents or step count changed")
    print("Byte-identical reference:", actual == expected)


def main():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        def train(rounds, name, *args):
            path = folder / name
            subprocess.run([sys.executable, "-E", "-S", "-B", STEP,
                            "--rounds", str(rounds), "--save", path, *args],
                           cwd=folder, check=True, stdout=subprocess.DEVNULL)
            return path
        full = train(16, "full.json").read_bytes()
        half = train(8, "half.json")
        resumed = train(8, "end.json", "--resume", half).read_bytes()
        if resumed != full:
            raise ValueError("PPO restart changed the serialized state")
        compare(full, REFERENCE.read_bytes())


if __name__ == "__main__":
    main()
