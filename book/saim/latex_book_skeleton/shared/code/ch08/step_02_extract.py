"""Bound the grammar, require one answer and separate form from value."""
from fractions import Fraction
import json
import re
from typing import NamedTuple

ANSWER = re.compile(
    r"(Final = )?([+-]?[0-9]+(?:\.[0-9]+|/[0-9]+)?)(?: ([a-z]+))?")


class Grade(NamedTuple):
    valid: int
    correct: int
    formatted: int


def grade(text, target=2, unit="", tol=Fraction(0)):
    target, tol = Fraction(str(target)), Fraction(str(tol))
    if tol < 0:
        raise ValueError("negative tolerance")
    if not isinstance(text, str) or len(text) > 80:
        return Grade(0, 0, 0)
    m = ANSWER.fullmatch(text)
    if not m:
        return Grade(0, 0, 0)
    prefix, raw, actual = m.groups()
    try:
        value = Fraction(raw)
    except ZeroDivisionError:
        return Grade(0, 0, 0)
    ok = (actual or "") == unit and abs(value-target) <= tol
    return Grade(1, int(ok), int(bool(prefix)))


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate field")
    return dict(items)


def sorted_answer(text, numbers):
    if not isinstance(text, str) or len(text) > 256:
        return False
    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return False
    if type(obj) is not dict or set(obj) != {"answer"}:
        return False
    a = obj["answer"]
    return (type(a) is list and all(type(x) is int for x in a)
            and a == sorted(numbers))


if __name__ == "__main__":
    print("response             valid correct format")
    for text in ("Final = 2", "2.0", "Final = 6/3", "Final = 3",
                 "Final = 2 m", "Final = 2/0", "2 then 3", "2.0001"):
        print(f"{text:21}", *grade(text), sep="   ")
    print("2.0001 at tolerance 1/10000",
          grade("2.0001", tol=Fraction(1,10000)).correct)
    print("2 m for target 2 m", grade("2 m", unit="m").correct)
    for text in ('{"answer":[1,2]}', '{"answer":[1,2]} more',
                 '{"answer":[true,2]}', '{"answer":[],"answer":[1,2]}'):
        print(f"{text:30}", int(sorted_answer(text, [2,1])))
