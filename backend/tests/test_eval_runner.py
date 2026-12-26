import asyncio
import json

import pytest

from resolve.evals import run as runner
from resolve.evals.dataset import load_cases
from resolve.evals.judges import LexicalJudge
from resolve.evals.offline_model import OfflineSupportModel, best_sentences
from resolve.evals.result import Score

CASES = {c.id: c for c in load_cases()}
SAMPLE = ["kb-001", "kb-012", "acct-001", "acct-012", "act-001", "act-002", "esc-002", "none-001"]


@pytest.fixture(scope="module")
def reports(retriever_provider):
    cases = [CASES[i] for i in SAMPLE]
    out = asyncio.run(runner.run_evals(cases, OfflineSupportModel(), LexicalJudge(),
                                       retriever_provider=retriever_provider))
    return {r.case.id: r for r in out}


def test_offline_run_scores_every_case(reports):
    assert set(reports) == set(SAMPLE)
    assert not [r.case.id for r in reports.values() if r.result.error]
    for r in reports.values():
        assert {s.name for s in r.scores} == set(runner.METRICS)
        assert r.score("routing_accuracy") == 1.0, (r.case.id, r.result.route)
        assert r.score("tool_correctness") == 1.0, (r.case.id, r.result.tool_calls)
        assert r.score("approval_correctness") == 1.0, r.case.id


def test_knowledge_case_retrieves_and_cites_the_article(reports):
    r = reports["kb-001"]
    assert r.score("source_hit") == 1.0
    assert "billing/refund-policy" in r.result.cited_sources
    assert "14 days" in r.result.answer


def test_account_and_refund_cases(reports):
    assert "Team (yearly)" in reports["acct-001"].result.answer
    assert "No order NW-1001 found" in reports["acct-012"].result.answer  # not Ben's order
    paused = reports["act-001"].result
    assert paused.paused_for_approval and "$480.00" in paused.answer
    assert reports["act-001"].score("faithfulness") == 1.0
    assert "was approved" in reports["act-002"].result.answer


def test_escalation_and_unanswerable(reports):
    assert reports["esc-002"].result.route == "handoff"
    assert reports["esc-002"].score("faithfulness") is None
    assert "don't have that information" in reports["none-001"].result.answer
    assert reports["none-001"].score("faithfulness") == 1.0


def test_summary_compare_and_markdown(reports):
    summary = runner.summarize(list(reports.values()))
    assert summary["cases"] == len(SAMPLE) and summary["errors"] == 0
    assert summary["metrics"]["routing_accuracy"] == 1.0
    assert set(summary["by_category"]) == {"knowledge", "account", "action", "escalation",
                                           "unanswerable"}
    baseline = {"metrics": {"routing_accuracy": 1.0, "relevance": 0.99}, "errors": 0}
    regressions = runner.compare(summary, baseline, tolerance=0.03)
    assert regressions == [f"relevance: {summary['metrics']['relevance']} (baseline 0.99)"]
    md = runner.markdown(summary, "offline-lexical", list(reports.values()), baseline, regressions)
    assert "| routing_accuracy | 1.000 | 1.0 |" in md and "**Regressions:**" in md


def test_errors_are_reported_not_raised(retriever_provider):
    class Broken(OfflineSupportModel):
        def _generate(self, *args, **kwargs):
            raise RuntimeError("model down")

    [report] = asyncio.run(runner.run_evals([CASES["kb-001"]], Broken(), LexicalJudge(),
                                            retriever_provider=retriever_provider))
    assert "model down" in report.result.error
    assert report.score("tool_correctness") is None
    assert runner.compare(runner.summarize([report]), {"metrics": {}, "errors": 0}, 0.03) == [
        "errors: 1 (baseline 0)"
    ]


def test_best_sentences_cites_the_result_it_came_from():
    results = ("[1] Refund policy (billing/refund-policy)\nMonthly plans are not refunded.\n\n"
               "[2] Plans (billing/plans-and-pricing)\nPro costs $29 per month.")
    assert best_sentences("How much does Pro cost per month?", results, limit=1) == [
        ("Pro costs $29 per month.", 2)
    ]


def test_langfuse_scores_go_to_each_case_trace(reports):
    class FakeClient:
        def __init__(self):
            self.scores = []

        def create_score(self, **kwargs):
            self.scores.append(kwargs)

    scores = runner.LangfuseScores.__new__(runner.LangfuseScores)
    scores.client, scores.run_name, scores.trace_ids = FakeClient(), "test", {"kb-001": "t-1"}
    scores.record(reports["kb-001"])
    assert {s["trace_id"] for s in scores.client.scores} == {"t-1"}
    assert {s["name"] for s in scores.client.scores} == set(runner.METRICS)
    assert reports["kb-001"].result.trace_id == "t-1"


def test_langsmith_experiment(reports, monkeypatch):
    import langsmith

    class Example:
        def __init__(self, inputs):
            self.inputs = inputs

    class FakeClient:
        created = None

        def has_dataset(self, dataset_name):
            return False

        def create_dataset(self, name, description):
            return type("Dataset", (), {"id": "ds-1"})()

        def create_examples(self, dataset_id, examples):
            FakeClient.created = examples

        def list_examples(self, dataset_name):
            return [Example(e["inputs"]) for e in FakeClient.created]

    captured = {}

    async def fake_aevaluate(target, data, evaluators, experiment_prefix, **kwargs):
        example = data[0]
        outputs = await target(example.inputs)
        captured["outputs"] = outputs
        captured["scores"] = evaluators[0](example.inputs, outputs)
        captured["count"] = len(data)
        return type("Results", (), {"experiment_name": f"{experiment_prefix}-1"})()

    monkeypatch.setattr(langsmith, "aevaluate", fake_aevaluate)
    name = asyncio.run(runner.publish_langsmith(list(reports.values()), "offline-lexical",
                                                client=FakeClient()))
    assert name == "resolve-offline-lexical-1"
    assert len(FakeClient.created) == len(CASES)  # the whole dataset is uploaded once
    assert captured["count"] == len(SAMPLE)  # the experiment covers the cases that ran
    keys = {r["key"] for r in captured["scores"]["results"]}
    assert "routing_accuracy" in keys and "answer" in captured["outputs"]


def test_cli_writes_results_and_refuses_partial_baselines(tmp_path, capsys):
    baseline = tmp_path / "baseline.json"
    out = tmp_path / "out.json"
    code = runner.main(["--offline", "--limit", "3", "--output", str(out),
                        "--baseline", str(baseline), "--update-baseline",
                        "--summary", str(tmp_path / "summary.md")])
    assert code == 0
    data = json.loads(out.read_text())
    assert data["mode"] == "offline-lexical" and len(data["cases"]) == 3
    assert not baseline.exists()
    assert "Not updating the baseline" in capsys.readouterr().err
    assert "## Resolve evals (offline-lexical)" in (tmp_path / "summary.md").read_text()


def test_score_lookup():
    report = runner.CaseReport(CASES["kb-001"], runner.RunResult("kb-001"),
                               [Score("relevance", 0.5)])
    assert report.score("relevance") == 0.5 and report.score("faithfulness") is None


def test_committed_baseline_covers_every_metric():
    baselines = json.loads(runner.BASELINE_PATH.read_text())
    offline = baselines["offline-lexical"]
    assert set(offline["metrics"]) == set(runner.METRICS)
    assert offline["errors"] == 0
