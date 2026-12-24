"""What one run of the agent on a golden case produced."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunResult:
    case_id: str
    answer: str = ""
    # The agent that handled the turn, or "handoff" when it was escalated to a person.
    route: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # Text the answer may rely on: retrieved help-center excerpts and tool results.
    contexts: list[str] = field(default_factory=list)
    cited_sources: list[str] = field(default_factory=list)
    retrieved_sources: list[str] = field(default_factory=list)
    paused_for_approval: bool = False
    error: str | None = None
    latency_ms: float = 0.0
    trace_id: str | None = None


@dataclass(frozen=True)
class Score:
    name: str
    # 0 to 1, or None when the metric does not apply to this case.
    value: float | None
    comment: str = ""
