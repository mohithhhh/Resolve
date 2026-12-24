"""Tool-call correctness.

tool_correctness
    Share of the expected calls the agent made with matching arguments (an expected
    argument must equal the actual one, ignoring case and surrounding spaces; arguments
    the case does not list are not checked). Calling a forbidden tool, such as
    `request_refund` on a how-to question, scores 0 whatever else happened.
    Extra read-only calls (a lookup before a refund) are fine.

approval_correctness
    Whether the turn paused for a person's approval exactly when the case expects it.
"""

from typing import Any

from resolve.evals.dataset import Case
from resolve.evals.result import RunResult, Score


def _norm(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


def call_matches(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    if expected["name"] != actual.get("name"):
        return False
    args = actual.get("args") or {}
    return all(_norm(args.get(key)) == _norm(value)
               for key, value in (expected.get("args") or {}).items())


def tool_correctness(case: Case, result: RunResult) -> Score:
    if result.error:
        return Score("tool_correctness", None, "run failed")
    forbidden = sorted({c["name"] for c in result.tool_calls} & set(case.forbidden_tools))
    if forbidden:
        return Score("tool_correctness", 0.0, f"called forbidden tool: {', '.join(forbidden)}")
    if not case.tools:
        return Score("tool_correctness", 1.0)
    missing = [e for e in case.tools
               if not any(call_matches(e, actual) for actual in result.tool_calls)]
    value = 1 - len(missing) / len(case.tools)
    comment = ""
    if missing:
        made = ", ".join(f"{c['name']}({c.get('args') or {}})" for c in result.tool_calls) or "none"
        wanted = ", ".join(f"{e['name']}({e.get('args') or {}})" for e in missing)
        comment = f"missing {wanted}; made {made}"
    return Score("tool_correctness", round(value, 3), comment)


def approval_correctness(case: Case, result: RunResult) -> Score:
    if result.error:
        return Score("approval_correctness", None, "run failed")
    ok = result.paused_for_approval == case.expects_approval
    comment = "" if ok else (
        "should have paused for approval" if case.expects_approval
        else "paused for approval unexpectedly"
    )
    return Score("approval_correctness", 1.0 if ok else 0.0, comment)
