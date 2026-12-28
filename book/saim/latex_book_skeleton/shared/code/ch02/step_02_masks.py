"""Serialize first. A prediction inherits the mask of its target."""
from typing import NamedTuple
from step_01_dialogues import CHILD, SHORT, MULTI, partition
from step_01_model import START, END, WORDS, VOCAB

SYS, USER, ASSIST, PAD = 16, 17, 20, 21
TAG = {"child": 18, "student": 19}
QUESTION = {"ask": 22, "again": 23, "recall": 24}
IGNORE = -100


class Slot(NamedTuple):
    input_id: int
    label: int
    prev: str | None
    audience: str | None


def serialize(dialogue):
    dialogue = tuple(dialogue)
    partition(dialogue)
    ids, owners = [SYS], [None]
    for tag, question, answer in dialogue:
        ids.extend([USER, TAG[tag], QUESTION[question], ASSIST])
        owners.extend([None] * 4)
        words = [WORDS.index(w) for w in answer.split()]
        targets = words + [VOCAB.index(END)]
        ids.extend(targets)
        owners.extend([tag] * len(targets))
    return ids, owners


def shift(dialogue, limit=None):
    ids, owners = serialize(dialogue)
    if limit is not None and limit < len(ids):
        kept = any(owners[1:max(1, limit)])
        raise ValueError("partial dialogue" if kept else "no targets")
    row = []
    for i, token in enumerate(ids[:-1]):
        tag = owners[i + 1]
        if tag is None:
            row.append(Slot(token, IGNORE, None, None))
        else:
            prev = START if token == ASSIST else WORDS[token]
            row.append(Slot(token, ids[i + 1], prev, tag))
    return row


def batch(*dialogues, limit=None):
    rows = [shift(d, limit) for d in dialogues]
    width = max(map(len, rows))
    pad = Slot(PAD, IGNORE, None, None)
    return [r + [pad] * (width - len(r)) for r in rows]


if __name__ == "__main__":
    for row in batch(CHILD, SHORT):
        print("input ", *(f"{s.input_id:2}" for s in row))
        marks = [" ." if s.label == IGNORE else f"{s.label:2}" for s in row]
        print("target", *marks)
    first = [s.audience for s in shift(MULTI) if s.prev == START]
    print("turn starts", *first)
    for limit in (5, 9):
        try:
            shift(CHILD, limit)
        except ValueError as err:
            print("limit", limit, "rejected:", err)
