"""Use the same Chapter 1 model in the repository and the TeX project."""
from pathlib import Path
import sys
from typing import NamedTuple

here = Path(__file__).resolve().parent
first = here.parent / "ch01"
if not first.is_dir():
    first = here.parents[1] / "ch01/01_main-chapter-code"
sys.path.insert(0, str(first))
from step_01_model import ICE, PLAIN, TECH


class Turn(NamedTuple):
    audience: str
    prompt: str
    answer: str


# Decide the split before expanding a content item into prompts.
SPLIT = {"sky": "train", "ice": "validation"}
PROMPTS = {
    "ask":    ("sky", "Why is the sky blue?"),
    "again":  ("sky", "Explain the blue sky again."),
    "recall": ("ice", "What happens to ice in warm water?"),
}


def partition(dialogue):
    parts = {SPLIT[PROMPTS[t.prompt][0]] for t in dialogue}
    if len(parts) != 1:
        raise ValueError("empty or mixed split")
    return parts.pop()


CHILD = (Turn("child", "ask", PLAIN),)
STUDENT = (Turn("student", "ask", TECH),)
SHORT = (Turn("child", "ask", "Air spreads blue light"),)
MULTI = CHILD + (Turn("student", "again", TECH),)
ICE_CHECK = tuple((Turn(a, "recall", ICE),)
                  for a in ("child", "student"))


if __name__ == "__main__":
    for name, row in (("child", CHILD), ("student", STUDENT),
                      ("both", MULTI), ("ice", ICE_CHECK[0])):
        prompts = " ".join(t.prompt for t in row)
        print(f"{name:7} {partition(row):10} turns={len(row)}  {prompts}")
    try:
        partition(CHILD + ICE_CHECK[0])
    except ValueError as err:
        print("rejected:", err)
