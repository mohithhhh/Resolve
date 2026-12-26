import asyncio

import pytest

from resolve.evals.dataset import Case
from resolve.evals.judges import LexicalJudge, LLMJudge, Verdict, routing_accuracy
from resolve.evals.result import RunResult

CASE = Case(
    id="kb-x", category="knowledge", question="Can I get a refund on a yearly plan?",
    route="knowledge",
    reference="Yes. Yearly plans can get a full refund within 14 days of purchase or renewal.",
    must_include=["14 days"], sources=["billing/refund-policy"],
)
CONTEXT = ("Yearly plans (Pro, Team and Business) can get a full refund within 14 days of "
           "purchase or renewal. After 14 days, yearly plans are not refunded.")


def result(answer: str, contexts=(CONTEXT,), **kw) -> RunResult:
    return RunResult(case_id="kb-x", answer=answer, contexts=list(contexts), **kw)


def run(coro):
    return asyncio.run(coro)


def test_lexical_faithfulness_rewards_grounded_answers():
    judge = LexicalJudge()
    grounded = run(judge.faithfulness(CASE, result(
        "Yes, yearly plans get a full refund within 14 days of purchase [1].")))
    invented = run(judge.faithfulness(CASE, result(
        "Yes, we refund any plan within 60 days, and you also get a free month of Business.")))
    assert grounded.value == 1.0
    # Word overlap is crude (that's what the LLM judge is for), but it does flag the
    # invented claims and scores the answer lower.
    assert invented.value < 0.8
    assert "60" in invented.comment and "free" in invented.comment
    assert "business" not in invented.comment  # in the context


def test_lexical_relevance_checks_key_facts_and_the_reference():
    judge = LexicalJudge()
    good = run(judge.relevance(CASE, result(
        "Yes. Yearly plans get a full refund within 14 days of purchase or renewal.")))
    vague = run(judge.relevance(CASE, result("Please contact our billing team.")))
    assert good.value >= 0.9
    assert vague.value < 0.3 and vague.comment == "missing: 14 days"


def test_metrics_that_do_not_apply_are_none():
    judge = LexicalJudge()
    escalation = Case(id="esc", category="escalation", question="Human please", route="handoff",
                      reference="Handed off.")
    assert run(judge.faithfulness(escalation, result("Handed to the team."))).value is None
    assert run(judge.relevance(CASE, result("", error="boom"))).value is None


def test_routing_accuracy():
    assert routing_accuracy(CASE, result("x", route="knowledge")).value == 1.0
    wrong = routing_accuracy(CASE, result("x", route="account"))
    assert (wrong.value, wrong.comment) == (0.0, "expected knowledge, got account")


class FakeStructured:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    async def ainvoke(self, messages):
        self.prompts.append(messages)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class FakeModel:
    def __init__(self, outputs):
        self.structured = FakeStructured(outputs)

    def with_structured_output(self, schema, method):
        assert schema is Verdict and method == "json_schema"
        return self.structured


@pytest.mark.parametrize(("score", "value"), [(1, 0.0), (3, 0.5), (5, 1.0)])
def test_llm_judge_normalises_scores(score, value):
    model = FakeModel([Verdict(reasoning="ok", score=score)])
    out = run(LLMJudge(model).faithfulness(CASE, result("Within 14 days [1].")))
    assert (out.value, out.comment) == (value, "ok")
    user_prompt = model.structured.prompts[0][1].content
    assert CONTEXT in user_prompt and "Within 14 days [1]." in user_prompt


def test_llm_judge_sends_the_reference_for_relevance():
    model = FakeModel([Verdict(reasoning="matches", score=5)])
    run(LLMJudge(model).relevance(CASE, result("Yes, within 14 days.")))
    assert "REFERENCE: Yes. Yearly plans" in model.structured.prompts[0][1].content


def test_llm_judge_falls_back_to_lexical_on_errors():
    model = FakeModel([RuntimeError("rate limited")])
    out = run(LLMJudge(model).relevance(CASE, result("Yearly plans: full refund within 14 days.")))
    assert out.value is not None and out.value > 0.5
