from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TaskRecord:
    id: str
    split: str
    family: str
    template_id: str
    difficulty: int
    instruction: str
    expected_answer: Any
    expected_unit: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskRecord":
        return cls(**data)


@dataclass(frozen=True)
class VerifierResult:
    parsed: bool
    schema_valid: bool
    answer_exact: bool
    unit_exact: bool
    no_extra_text: bool
    exact_correct: bool
    reward: float
    normalized_answer: Any = None
    normalized_unit: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateRecord:
    task_id: str
    candidate_id: str
    prompt: str
    completion: str
    generation_seed: int
    model_id: str
    checkpoint: str
    verifier: VerifierResult
    token_count: int | None = None
    sequence_logprob: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["verifier"] = self.verifier.to_dict()
        return data


@dataclass(frozen=True)
class PreferenceRecord:
    task_id: str
    prompt: str
    chosen: str
    rejected: str
    chosen_score: float
    rejected_score: float
    candidate_cache_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetricRecord:
    experiment: str
    stage: str
    branch: str
    run_id: str
    seed: int
    split: str
    metric: str
    value: float
    step: int | None = None
    examples: int | None = None
    generated_tokens: int | None = None
    evaluator_calls: int | None = None
    wall_seconds: float | None = None
    model_id: str | None = None
    parent_checkpoint: str | None = None
    evidence_class: str = "pilot_experiment"
    source: str = "experimental"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
