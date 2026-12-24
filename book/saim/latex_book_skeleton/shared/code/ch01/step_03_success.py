"""Separate an accepted answer from an accepted response."""
import json
from statistics import mean

from step_01_replies import REPLIES, TASK
from step_02_verify import evaluate


def unique_fields(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def success(text):
    try:
        obj = json.loads(text, object_pairs_hook=unique_fields)
    except ValueError:
        return False
    if type(obj) is not dict or set(obj) != {"answer"}:
        return False
    values = obj["answer"]
    return (type(values) is list
            and all(type(x) is int for x in values)
            and values == TASK.expected_answer)


if __name__ == "__main__":
    scores = evaluate(REPLIES).values()
    print(f"PTFS exact    {mean(v.exact_correct for v in scores):.4f}")
    print(f"Mean reward   {mean(v.reward for v in scores):.4f}")
    print(f"Task success  {mean(map(success, REPLIES.values())):.4f}")
