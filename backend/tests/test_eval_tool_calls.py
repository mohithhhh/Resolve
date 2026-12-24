from resolve.evals.dataset import Case
from resolve.evals.result import RunResult
from resolve.evals.tool_calls import (
    approval_correctness,
    call_matches,
    tool_correctness,
)

REFUND = Case(
    id="act-x", category="action", question="Refund NW-1001", route="action", reference="...",
    tools=[{"name": "request_refund", "args": {"email": "ava@acme.test", "order_id": "NW-1001"}}],
    expects_approval=True,
)
HOW_TO = Case(
    id="kb-x", category="knowledge", question="How do refunds work?", route="knowledge",
    reference="...", tools=[{"name": "search_help_center"}], forbidden_tools=["request_refund"],
)


def call(name, **args):
    return {"name": name, "args": args}


def test_arguments_match_ignoring_case_and_spaces():
    expected = {"name": "get_order", "args": {"order_id": "NW-1001"}}
    assert call_matches(expected, call("get_order", order_id=" nw-1001 ", email="x@y.test"))
    assert not call_matches(expected, call("get_order", order_id="NW-1002"))
    assert not call_matches(expected, call("list_orders", order_id="NW-1001"))
    assert call_matches({"name": "search_help_center"}, call("search_help_center", query="x"))


def test_expected_calls_are_found_among_extra_lookups():
    result = RunResult("act-x", tool_calls=[
        call("get_order", email="ava@acme.test", order_id="NW-1001"),
        call("request_refund", email="AVA@acme.test", order_id="NW-1001", reason="wrong plan"),
    ])
    assert tool_correctness(REFUND, result).value == 1.0


def test_missing_or_wrong_calls_lose_points():
    wrong = RunResult("act-x", tool_calls=[call("request_refund", email="ava@acme.test",
                                                order_id="NW-1005")])
    score = tool_correctness(REFUND, wrong)
    assert score.value == 0.0
    assert "missing request_refund" in score.comment and "NW-1005" in score.comment


def test_forbidden_tools_score_zero():
    result = RunResult("kb-x", tool_calls=[call("search_help_center", query="refunds"),
                                           call("request_refund", order_id="NW-1001")])
    score = tool_correctness(HOW_TO, result)
    assert (score.value, score.comment) == (0.0, "called forbidden tool: request_refund")


def test_approval_correctness():
    assert approval_correctness(REFUND, RunResult("act-x", paused_for_approval=True)).value == 1.0
    missed = approval_correctness(REFUND, RunResult("act-x"))
    assert (missed.value, missed.comment) == (0.0, "should have paused for approval")
    surprise = approval_correctness(HOW_TO, RunResult("kb-x", paused_for_approval=True))
    assert surprise.comment == "paused for approval unexpectedly"


def test_failed_runs_are_not_scored():
    assert tool_correctness(REFUND, RunResult("act-x", error="boom")).value is None
