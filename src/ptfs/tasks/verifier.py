from __future__ import annotations

import json
import math
from typing import Any

from ptfs.schemas import TaskRecord, VerifierResult

VERIFIER_VERSION = "v1"


def oracle_payload(task: TaskRecord) -> dict[str, Any]:
    payload: dict[str, Any] = {"answer": task.expected_answer}
    if task.expected_unit is not None:
        payload["unit"] = task.expected_unit
    return payload


def oracle_completion(task: TaskRecord) -> str:
    return json.dumps(oracle_payload(task), separators=(",", ":"), ensure_ascii=False)


def _parse_single_json_object(text: str) -> tuple[dict[str, Any] | None, bool, str | None]:
    stripped = text.strip()
    decoder = json.JSONDecoder()
    try:
        value, index = decoder.raw_decode(stripped)
    except json.JSONDecodeError as exc:
        return None, False, f"json_decode:{exc.msg}"
    no_extra = not stripped[index:].strip()
    if not isinstance(value, dict):
        return None, no_extra, "top_level_not_object"
    return value, no_extra, None


def _equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, int) and not isinstance(expected, bool):
        if isinstance(actual, bool):
            return False
        if isinstance(actual, (int, float)):
            return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9)
        return False
    if isinstance(expected, float):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        return math.isclose(float(actual), expected, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            _equal(exp, act) for exp, act in zip(expected, actual)
        )
    return actual == expected


def verify_completion(task: TaskRecord, completion: str) -> VerifierResult:
    payload, no_extra, error = _parse_single_json_object(completion)
    if payload is None:
        return VerifierResult(
            parsed=False,
            schema_valid=False,
            answer_exact=False,
            unit_exact=task.expected_unit is None,
            no_extra_text=no_extra,
            exact_correct=False,
            reward=0.0,
            error=error,
        )
    schema_valid = "answer" in payload and set(payload).issubset({"answer", "unit"})
    answer = payload.get("answer")
    unit = payload.get("unit")
    answer_exact = schema_valid and _equal(task.expected_answer, answer)
    unit_exact = task.expected_unit is None or (
        isinstance(unit, str) and unit.strip().lower() == task.expected_unit.strip().lower()
    )
    exact = bool(answer_exact and unit_exact and schema_valid)
    reward = (
        0.65 * float(answer_exact)
        + 0.10 * float(unit_exact)
        + 0.15 * float(schema_valid)
        + 0.10 * float(no_extra)
    )
    return VerifierResult(
        parsed=True,
        schema_valid=schema_valid,
        answer_exact=answer_exact,
        unit_exact=unit_exact,
        no_extra_text=no_extra,
        exact_correct=exact,
        reward=reward,
        normalized_answer=answer,
        normalized_unit=unit.strip().lower() if isinstance(unit, str) else None,
        error=None if schema_valid else "schema_invalid",
    )
