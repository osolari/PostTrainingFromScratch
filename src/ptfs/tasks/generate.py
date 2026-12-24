from __future__ import annotations

import random
from typing import Any

from ptfs.io import stable_hash
from ptfs.schemas import TaskRecord


def _template_pool(family: str, split: str) -> list[tuple[str, str]]:
    ood = split == "ood"
    pools: dict[str, list[tuple[str, str]]] = {
        "arithmetic": [
            ("add_direct", "Add {a} and {b}."),
            ("add_total", "Return the total of {a} plus {b}."),
            ("multiply_rows", "A tray has {a} rows with {b} items per row. Return the total."),
            ("subtract_remaining", "Start with {a} items and remove {b}. How many remain?"),
            ("kg_to_g", "Convert {a} kilograms to grams."),
        ],
        "transformation": [
            ("sort_asc", "Sort {values} in ascending order."),
            ("reverse", "Reverse the list {values}."),
            ("filter_gt", "Return the values in {values} that are greater than {threshold}."),
            ("rotate_left", "Rotate {values} one position to the left."),
        ],
        "symbolic": [
            ("and", "Evaluate A AND B where A={a_bool} and B={b_bool}."),
            ("or", "Evaluate A OR B where A={a_bool} and B={b_bool}."),
            ("not_and", "Evaluate NOT(A AND B) where A={a_bool} and B={b_bool}."),
            ("implies", "Evaluate A IMPLIES B where A={a_bool} and B={b_bool}."),
            ("stack", "Execute the stack operations {ops} and return the final top value."),
        ],
    }
    selected = pools[family]
    if not ood:
        return selected[:-1] if len(selected) > 3 else selected
    return selected[-2:]


def _int_range(difficulty: int) -> tuple[int, int]:
    upper = {1: 20, 2: 100, 3: 500, 4: 2000}.get(difficulty, 100)
    return 0, upper


def _make_arithmetic(rng: random.Random, split: str, difficulty: int) -> tuple[str, str, Any, str | None, dict[str, Any]]:
    template_id, template = rng.choice(_template_pool("arithmetic", split))
    low, high = _int_range(difficulty)
    a = rng.randint(low, high)
    b = rng.randint(low, high)
    unit: str | None = None
    if template_id.startswith("add"):
        expected = a + b
    elif template_id == "multiply_rows":
        a = max(1, rng.randint(1, max(3, int(high**0.5))))
        b = max(1, rng.randint(1, max(3, int(high**0.5))))
        expected = a * b
    elif template_id == "subtract_remaining":
        a = max(a, b)
        expected = a - b
    elif template_id == "kg_to_g":
        a = rng.choice([1, 2, 3, 5, 7, 10, 12, 25]) if difficulty <= 2 else rng.randint(1, 50)
        expected = a * 1000
        unit = "g"
    else:
        raise AssertionError(template_id)
    instruction = template.format(a=a, b=b)
    return template_id, instruction, expected, unit, {"a": a, "b": b}


def _values(rng: random.Random, difficulty: int) -> list[int]:
    length = min(3 + difficulty, 7)
    low, high = _int_range(difficulty)
    return [rng.randint(low, high) for _ in range(length)]


def _make_transformation(rng: random.Random, split: str, difficulty: int) -> tuple[str, str, Any, str | None, dict[str, Any]]:
    template_id, template = rng.choice(_template_pool("transformation", split))
    values = _values(rng, difficulty)
    threshold = rng.randint(min(values), max(values))
    if template_id == "sort_asc":
        expected = sorted(values)
    elif template_id == "reverse":
        expected = list(reversed(values))
    elif template_id == "filter_gt":
        expected = [value for value in values if value > threshold]
    elif template_id == "rotate_left":
        expected = values[1:] + values[:1]
    else:
        raise AssertionError(template_id)
    instruction = template.format(values=values, threshold=threshold)
    return template_id, instruction, expected, None, {"values": values, "threshold": threshold}


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _make_symbolic(rng: random.Random, split: str, difficulty: int) -> tuple[str, str, Any, str | None, dict[str, Any]]:
    template_id, template = rng.choice(_template_pool("symbolic", split))
    a = bool(rng.getrandbits(1))
    b = bool(rng.getrandbits(1))
    ops: list[str] = []
    if template_id == "and":
        expected: Any = a and b
    elif template_id == "or":
        expected = a or b
    elif template_id == "not_and":
        expected = not (a and b)
    elif template_id == "implies":
        expected = (not a) or b
    elif template_id == "stack":
        current = rng.randint(0, 10)
        ops = [f"PUSH {current}"]
        depth = 2 + difficulty
        for _ in range(depth):
            delta = rng.randint(1, 5)
            if rng.random() < 0.5:
                current += delta
                ops.append(f"ADD {delta}")
            else:
                current -= delta
                ops.append(f"SUB {delta}")
        expected = current
    else:
        raise AssertionError(template_id)
    instruction = template.format(a_bool=_bool_text(a), b_bool=_bool_text(b), ops=ops)
    return template_id, instruction, expected, None, {"a": a, "b": b, "ops": ops}


def generate_task(
    rng: random.Random,
    family: str,
    split: str,
    difficulty: int,
    ordinal: int,
) -> TaskRecord:
    if family == "arithmetic":
        template_id, instruction, answer, unit, metadata = _make_arithmetic(rng, split, difficulty)
    elif family == "transformation":
        template_id, instruction, answer, unit, metadata = _make_transformation(rng, split, difficulty)
    elif family == "symbolic":
        template_id, instruction, answer, unit, metadata = _make_symbolic(rng, split, difficulty)
    else:
        raise ValueError(f"Unknown family {family!r}")
    identity = stable_hash(
        {
            "split": split,
            "family": family,
            "template_id": template_id,
            "difficulty": difficulty,
            "instruction": instruction,
            "answer": answer,
            "unit": unit,
            "ordinal": ordinal,
        }
    )[:16]
    return TaskRecord(
        id=f"mpt-{split}-{identity}",
        split=split,
        family=family,
        template_id=template_id,
        difficulty=difficulty,
        instruction=instruction,
        expected_answer=answer,
        expected_unit=unit,
        metadata=metadata,
    )
