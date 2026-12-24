"""The golden dataset: questions with expected routes, answers, sources and tool calls.

Stored as JSON lines in evals/golden.jsonl, one case per line:

    id               unique id, e.g. "kb-001"
    category         knowledge | account | action | escalation | unanswerable
    question         what the customer asks
    route            expected agent: knowledge | account | action, or "handoff"
    reference        a correct answer, for the judges
    must_include     short facts a correct answer contains
    sources          help articles the answer should cite, e.g. "billing/refund-policy"
    tools            expected tool calls: {"name", "args"?}; args must match (case-insensitive)
    forbidden_tools  tools that must not be called
    expects_approval true if the turn should pause for a person to approve a refund
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

GOLDEN_PATH = Path(__file__).resolve().parents[3] / "evals" / "golden.jsonl"

Category = Literal["knowledge", "account", "action", "escalation", "unanswerable"]


@dataclass(frozen=True)
class Case:
    id: str
    category: Category
    question: str
    route: str
    reference: str
    must_include: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    forbidden_tools: list[str] = field(default_factory=list)
    expects_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def load_cases(path: Path = GOLDEN_PATH) -> list[Case]:
    with path.open(encoding="utf-8") as f:
        return [Case(**json.loads(line)) for line in f if line.strip()]
