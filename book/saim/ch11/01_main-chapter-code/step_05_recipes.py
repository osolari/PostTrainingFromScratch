"""Audit selected stages of five reports. See reports/C013/SOURCES.md."""
from typing import NamedTuple


class Stage(NamedTuple):
    name: str
    weights: str
    data: str
    signal: str
    budget: str


# Each row describes one fit. External checkpoints are roots.
ROOTS = {"GPT3", "NLP-6B", "L2-base", "L3-base", "V3-base", "Q2.5-32B", "Q3-8B"}
STAGES = (
    Stage("IG-SFT", "GPT3", "demos", "text", "12725 prompts"),
    Stage("IG-RM", "NLP-6B", "rankings", "order", "33207 prompts"),
    Stage("IG-PPO", "IG-SFT", "rollouts", "IG-RM", "31144 prompts"),
    Stage("L2-V5-RS", "L2-base", "70B winners", "text", "K unknown"),
    Stage("L2-V5-PPO", "L2-V5-RS", "rollouts", "two RMs", "batch 512"),
    Stage("L3-SFT", "L3-base", "RS + others", "text", "K ~10-30"),
    Stage("L3-DPO", "L3-SFT", "preferences", "pair+NLL", "6 rounds total"),
    Stage("R1-cold", "V3-base", "long traces", "text", "thousands"),
    Stage("R1-RL", "R1-cold", "rollouts", "rules", "steps unknown"),
    Stage("R1-SFT", "V3-base", "R1-RL + mix", "text", "~800k x 2"),
    Stage("R1-final", "R1-SFT", "rollouts", "rules+RM", "steps unknown"),
    Stage("R1-KD", "Q2.5-32B", "R1-RL + mix", "text", "~800k"),
    Stage("Q3-off", "Q3-8B", "teacher", "text", "cost unknown"),
    Stage("Q3-on", "Q3-off", "student", "logits", "1800 GPU-h"),
    Stage("Q3-RL", "Q3-off", "student", "reward", "17920 GPU-h"),
)


def audit(stages):
    rows = {}
    seen = set(ROOTS)
    for s in stages:
        if s.name in seen or s.weights not in seen:
            raise ValueError("duplicate stage or missing parent")
        if s.data == "R1-RL + mix" and "R1-RL" not in seen:
            raise ValueError("missing generator")
        if s.signal == "IG-RM" and "IG-RM" not in seen:
            raise ValueError("missing scorer")
        seen.add(s.name)
        rows[s.name] = s
    if rows.keys() != {s.name for s in STAGES}:
        raise ValueError("incomplete or unexpected stage list")
    if rows["R1-SFT"].weights != "V3-base":
        raise ValueError("generator substituted for base")
    for key in ("R1-KD", "Q3-off"):
        if rows[key].signal != "text":
            raise ValueError("response fit needs text")
    on = rows["Q3-on"]
    if (on.weights, on.data, on.signal) != ("Q3-off", "student", "logits"):
        raise ValueError("wrong on-policy distillation input")
    if rows["Q3-RL"].weights != rows["Q3-on"].weights:
        raise ValueError("unmatched starting policies")
    if (rows["Q3-RL"].data, rows["Q3-RL"].signal) != ("student", "reward"):
        raise ValueError("wrong on-policy RL input")


if __name__ == "__main__":
    audit(STAGES)
    print("stage      weights   data          signal    reported budget")
    for s in STAGES:
        print(f"{s.name:10} {s.weights:9} {s.data:13} {s.signal:9} {s.budget}")
    for name, edit in (("R1-SFT", {"weights": "R1-RL"}),
                       ("Q3-on", {"signal": "text"})):
        try:
            audit([s._replace(**edit) if s.name == name else s for s in STAGES])
        except ValueError as error:
            print(f"blocked {name} - {error}")
        else:
            raise AssertionError("invalid recipe passed")
