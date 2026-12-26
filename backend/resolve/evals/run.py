"""Run the golden dataset through the agent and score every answer.

    PYTHONPATH=backend python -m resolve.evals.run --offline              # no API keys
    PYTHONPATH=backend python -m resolve.evals.run --judge llm --langsmith --langfuse

--offline uses the rule-based OfflineSupportModel with the keyword router, lexical grading
and lexical judges, so it needs no keys. Without it, the configured LLM_MODEL answers.

Each case runs in a fresh conversation with fresh demo accounts. Scores per case:
routing_accuracy, tool_correctness, approval_correctness, source_hit (an expected help
article was retrieved), faithfulness and relevance.

--baseline compares the averages with evals/baseline.json; --fail-on-regression exits 1
if any metric drops by more than --tolerance. --update-baseline rewrites it.
--langfuse attaches each score to that case's Langfuse trace; --langsmith uploads the
dataset (once) and records the run as a LangSmith experiment.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from resolve.accounts.repository import InMemoryAccountRepository
from resolve.evals.dataset import GOLDEN_PATH, Case, load_cases
from resolve.evals.judges import Judge, make_judge, routing_accuracy
from resolve.evals.result import RunResult, Score
from resolve.evals.tool_calls import approval_correctness, tool_correctness
from resolve.graph import build_graph
from resolve.graph.knowledge import SEARCH_TOOL_NAME, RetrieverProvider
from resolve.rag.retriever import get_retriever

logger = logging.getLogger(__name__)

EVALS_DIR = GOLDEN_PATH.parent
BASELINE_PATH = EVALS_DIR / "baseline.json"
METRICS = ("routing_accuracy", "tool_correctness", "approval_correctness", "source_hit",
           "faithfulness", "relevance")
LANGSMITH_DATASET = "resolve-golden"


@dataclass
class CaseReport:
    case: Case
    result: RunResult
    scores: list[Score] = field(default_factory=list)

    def score(self, name: str) -> float | None:
        return next((s.value for s in self.scores if s.name == name), None)


# Running one case


def _result_from_state(case: Case, state: Any, interrupts: Any) -> RunResult:
    values = state if isinstance(state, dict) else {}
    messages = values.get("messages", [])
    turn = messages[1:]
    result = RunResult(case_id=case.id)
    for message in turn:
        if isinstance(message, AIMessage):
            result.tool_calls += [{"name": c["name"], "args": c["args"]} for c in message.tool_calls]
        elif isinstance(message, ToolMessage):
            result.contexts.append(str(message.content))
            if message.name == SEARCH_TOOL_NAME and isinstance(message.artifact, list):
                result.retrieved_sources += [s["source"] for s in message.artifact]
    final = next((m for m in reversed(turn) if isinstance(m, AIMessage) and not m.tool_calls), None)
    if final is not None:
        result.answer = str(final.text)
        cited = (values.get("citations") or {}).get(final.id or "", [])
        result.cited_sources = [s["source"] for s in cited]
    result.route = "handoff" if values.get("escalated") else values.get("route")
    pending = [i.value for i in interrupts or () if isinstance(i.value, dict)]
    if pending:
        result.paused_for_approval = True
        p = pending[0]
        # What the customer is shown while the refund waits (the approval card).
        result.answer = (f"Your refund of {p['amount']} for {p['order_id']} is waiting for "
                         "approval by the billing team.")
        result.contexts.append(f"Refund {p['refund_id']} of {p['amount']} for {p['order_id']} "
                               "is waiting for approval by the billing team.")
    return result


async def run_case(
    case: Case,
    model: BaseChatModel,
    retriever_provider: RetrieverProvider,
    callbacks: list | None = None,
) -> RunResult:
    repository = InMemoryAccountRepository()

    async def provide_repository():
        return repository

    from resolve.evals.offline_model import OfflineSupportModel, offline_components

    extra = offline_components() if isinstance(model, OfflineSupportModel) else {}
    graph = build_graph(model, InMemorySaver(), retriever_provider=retriever_provider,
                        account_repository_provider=provide_repository, **extra)
    config = {
        "configurable": {"thread_id": f"eval-{case.id}-{uuid4().hex[:6]}"},
        "callbacks": callbacks or [],
        "metadata": {"eval_case": case.id, "category": case.category},
        "run_name": f"eval-{case.id}",
    }
    started = time.perf_counter()
    try:
        state = await graph.ainvoke({"messages": [HumanMessage(case.question)]}, config)
        snapshot = await graph.aget_state(config)
        result = _result_from_state(case, state, snapshot.interrupts)
    except Exception as exc:  # one broken case must not stop the run
        logger.exception("Case %s failed", case.id)
        result = RunResult(case_id=case.id, error=f"{type(exc).__name__}: {exc}")
    result.latency_ms = round((time.perf_counter() - started) * 1000, 1)
    return result


def source_hit(case: Case, result: RunResult) -> Score:
    if not case.sources or result.error:
        return Score("source_hit", None)
    hit = bool(set(case.sources) & set(result.retrieved_sources))
    return Score("source_hit", 1.0 if hit else 0.0,
                 "" if hit else f"retrieved {', '.join(result.retrieved_sources[:4]) or 'nothing'}")


async def score_case(case: Case, result: RunResult, judge: Judge) -> list[Score]:
    return [
        routing_accuracy(case, result),
        tool_correctness(case, result),
        approval_correctness(case, result),
        source_hit(case, result),
        await judge.faithfulness(case, result),
        await judge.relevance(case, result),
    ]


# Running the dataset


class LangfuseScores:
    """Gives each case its own Langfuse trace and attaches the case's scores to it."""

    def __init__(self, run_name: str) -> None:
        from resolve.observability import langfuse_client

        self.client = langfuse_client()
        self.run_name = run_name
        self.trace_ids: dict[str, str] = {}

    def callbacks(self, case: Case) -> list:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        trace_id = Langfuse.create_trace_id(seed=f"{self.run_name}-{case.id}")
        self.trace_ids[case.id] = trace_id
        return [CallbackHandler(trace_context={"trace_id": trace_id})]

    def record(self, report: CaseReport) -> None:
        trace_id = self.trace_ids.get(report.case.id)
        report.result.trace_id = trace_id
        for s in report.scores:
            if s.value is not None:
                self.client.create_score(trace_id=trace_id, name=s.name, value=s.value,
                                         comment=s.comment or None, data_type="NUMERIC")

    def flush(self) -> None:
        self.client.flush()


async def run_evals(
    cases: list[Case],
    model: BaseChatModel,
    judge: Judge,
    retriever_provider: RetrieverProvider = get_retriever,
    concurrency: int = 4,
    langfuse: LangfuseScores | None = None,
) -> list[CaseReport]:
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def one(case: Case) -> CaseReport:
        async with semaphore:
            callbacks = langfuse.callbacks(case) if langfuse else None
            result = await run_case(case, model, retriever_provider, callbacks)
            report = CaseReport(case, result, await score_case(case, result, judge))
            if langfuse:
                langfuse.record(report)
            return report

    reports = await asyncio.gather(*(one(c) for c in cases))
    if langfuse:
        langfuse.flush()
    return list(reports)


def _average(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(mean(present), 3) if present else None


def summarize(reports: list[CaseReport]) -> dict[str, Any]:
    by_category: dict[str, list[CaseReport]] = defaultdict(list)
    for r in reports:
        by_category[r.case.category].append(r)
    return {
        "cases": len(reports),
        "errors": sum(1 for r in reports if r.result.error),
        "metrics": {m: _average([r.score(m) for r in reports]) for m in METRICS},
        "by_category": {
            category: {m: _average([r.score(m) for r in items]) for m in METRICS}
            for category, items in sorted(by_category.items())
        },
        "latency_ms_p50": sorted(r.result.latency_ms for r in reports)[len(reports) // 2]
        if reports else 0,
    }


def compare(summary: dict[str, Any], baseline: dict[str, Any], tolerance: float) -> list[str]:
    """Metrics that dropped more than `tolerance` below the baseline."""
    regressions = []
    for metric, expected in (baseline.get("metrics") or {}).items():
        actual = summary["metrics"].get(metric)
        if expected is None:
            continue
        if actual is None or actual < expected - tolerance:
            regressions.append(f"{metric}: {actual} (baseline {expected})")
    if summary["errors"] > baseline.get("errors", 0):
        regressions.append(f"errors: {summary['errors']} (baseline {baseline.get('errors', 0)})")
    return regressions


def markdown(summary: dict[str, Any], mode: str, reports: list[CaseReport],
             baseline: dict[str, Any] | None = None, regressions: list[str] | None = None) -> str:
    base = (baseline or {}).get("metrics", {})
    counts = (f"{summary['cases']} cases, {summary['errors']} errors, "
              f"median latency {summary['latency_ms_p50']:.0f} ms")
    lines = [f"## Resolve evals ({mode})", "", counts, "",
             "| Metric | Score | Baseline |", "|---|---|---|"]
    for metric in METRICS:
        value = summary["metrics"][metric]
        lines.append(f"| {metric} | {'–' if value is None else f'{value:.3f}'} | "
                     f"{base.get(metric, '–')} |")
    lines += ["", "| Category | " + " | ".join(METRICS) + " |",
              "|---|" + "---|" * len(METRICS)]
    for category, metrics in summary["by_category"].items():
        cells = ["–" if metrics[m] is None else f"{metrics[m]:.2f}" for m in METRICS]
        lines.append(f"| {category} | " + " | ".join(cells) + " |")
    failures = [(r, s) for r in reports for s in r.scores if s.value is not None and s.value < 0.5]
    if failures:
        lines += ["", "<details><summary>Lowest-scoring checks</summary>", ""]
        for r, s in failures[:25]:
            lines.append(f"- `{r.case.id}` {s.name} = {s.value}: {s.comment}")
        lines += ["", "</details>"]
    if regressions:
        lines += ["", "**Regressions:**", *[f"- {r}" for r in regressions]]
    elif baseline:
        lines += ["", "No regressions against the baseline."]
    return "\n".join(lines) + "\n"


# LangSmith


def langsmith_examples(cases: list[Case]) -> list[dict[str, Any]]:
    return [
        {
            "inputs": {"case_id": c.id, "question": c.question},
            "outputs": {"reference": c.reference, "route": c.route, "sources": c.sources,
                        "tools": c.tools, "expects_approval": c.expects_approval},
            "metadata": {"category": c.category},
        }
        for c in cases
    ]


async def publish_langsmith(reports: list[CaseReport], mode: str, client: Any = None) -> str:
    """Record finished runs as a LangSmith experiment on the golden dataset."""
    from langsmith import Client, aevaluate

    client = client or Client()
    cases = [r.case for r in reports]
    if not client.has_dataset(dataset_name=LANGSMITH_DATASET):
        dataset = client.create_dataset(LANGSMITH_DATASET,
                                        description="Resolve golden support questions")
        client.create_examples(dataset_id=dataset.id, examples=langsmith_examples(load_cases()))
    by_id = {r.case.id: r for r in reports}

    async def target(inputs: dict) -> dict:
        r = by_id[inputs["case_id"]].result
        return {"answer": r.answer, "route": r.route, "tool_calls": r.tool_calls,
                "paused_for_approval": r.paused_for_approval, "error": r.error}

    def scores(inputs: dict, outputs: dict) -> dict:
        report = by_id[inputs["case_id"]]
        return {"results": [{"key": s.name, "score": s.value, "comment": s.comment}
                            for s in report.scores if s.value is not None]}

    wanted = {c.id for c in cases}
    examples = [e for e in client.list_examples(dataset_name=LANGSMITH_DATASET)
                if e.inputs.get("case_id") in wanted]
    results = await aevaluate(target, data=examples, evaluators=[scores],
                              experiment_prefix=f"resolve-{mode}", metadata={"mode": mode},
                              client=client, max_concurrency=4)
    return results.experiment_name


# CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Resolve's golden-dataset evals.")
    parser.add_argument("--offline", action="store_true", help="no API keys: rule-based model")
    parser.add_argument("--judge", choices=["lexical", "llm"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--category", action="append", default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--tolerance", type=float, default=0.03)
    parser.add_argument("--output", type=Path, default=EVALS_DIR / "results" / "latest.json")
    parser.add_argument("--summary", type=Path, default=None, help="also write markdown here")
    parser.add_argument("--langsmith", action="store_true")
    parser.add_argument("--langfuse", action="store_true")
    parser.add_argument("--record", action="store_true",
                        help="append this run's scores to evals/history.jsonl (the dashboard)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    judge_kind = args.judge or ("lexical" if args.offline else "llm")
    mode = f"{'offline' if args.offline else 'model'}-{judge_kind}"
    if args.offline:
        from resolve.evals.offline_model import OfflineSupportModel

        model: BaseChatModel = OfflineSupportModel()
    else:
        from resolve.llm import get_chat_model

        model = get_chat_model()

    cases = load_cases()
    if args.category:
        cases = [c for c in cases if c.category in args.category]
    if args.limit:
        cases = cases[: args.limit]

    langfuse = None
    if args.langfuse:
        from resolve.config import get_settings

        if get_settings().langfuse_enabled:
            langfuse = LangfuseScores(run_name=f"{mode}-{int(time.time())}")
        else:
            print("Langfuse keys are not set; skipping Langfuse scores.", file=sys.stderr)

    judge = make_judge(judge_kind)
    reports = asyncio.run(run_evals(cases, model, judge, concurrency=args.concurrency,
                                    langfuse=langfuse))
    summary = summarize(reports)

    baselines = json.loads(args.baseline.read_text()) if args.baseline.exists() else {}
    baseline = baselines.get(mode)
    full_run = not args.limit and not args.category
    regressions = compare(summary, baseline, args.tolerance) if baseline and full_run else []

    if args.langsmith:
        if os.getenv("LANGSMITH_API_KEY"):
            name = asyncio.run(publish_langsmith(reports, mode))
            print(f"LangSmith experiment: {name}")
        else:
            print("LANGSMITH_API_KEY is not set; skipping LangSmith.", file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "mode": mode, "summary": summary,
        "cases": [{"case": r.case.id, "category": r.case.category, "result": asdict(r.result),
                   "scores": [asdict(s) for s in r.scores]} for r in reports],
    }, indent=2))
    report = markdown(summary, mode, reports, baseline if full_run else None, regressions)
    print(report)
    if args.summary:
        with args.summary.open("a") as f:
            f.write(report)

    if args.update_baseline:
        if not full_run:
            print("Not updating the baseline from a partial run.", file=sys.stderr)
        else:
            baselines[mode] = {"metrics": summary["metrics"], "errors": summary["errors"]}
            args.baseline.write_text(json.dumps(baselines, indent=2) + "\n")
            print(f"Updated {args.baseline} for {mode}.")
    if args.record and full_run:
        record_history(summary, mode)
    if regressions and args.fail_on_regression:
        return 1
    return 0


HISTORY_PATH = EVALS_DIR / "history.jsonl"


def record_history(summary: dict[str, Any], mode: str, path: Path = HISTORY_PATH) -> None:
    """Append a full run's scores to the eval history the admin dashboard charts."""
    entry = {"date": datetime.now(UTC).date().isoformat(), "mode": mode,
             "cases": summary["cases"], "metrics": summary["metrics"]}
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    sys.exit(main())
