"""Evaluation runner for the 30-question retail insights benchmark.

Computes accuracy, groundedness, and refusal rate, and optionally prints a summary table.

Usage:
    python -m scripts.run_eval
    python -m scripts.run_eval --live
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agent.graph import RetailInsightsGraph
from src.config import Settings, get_settings
from src.db.connection import ReadOnlyDatabase
from src.rag.embeddings import DeterministicLocalEmbeddings, get_embedding_provider
from src.rag.vector_store import ChromaVectorStore


@dataclass(frozen=True)
class EvalMetrics:
    """Aggregate evaluation metrics across the 30 Q&A benchmark."""

    total: int
    accuracy: float
    groundedness: float
    refusal_rate: float
    false_refusal_rate: float
    passed_count: int
    grounded_count: int
    unanswerable_total: int
    unanswerable_refused: int
    failures: list[dict[str, Any]]


def _is_refusal(answer: str) -> bool:
    lower = answer.lower()
    return (
        "i don't know" in lower
        or "cannot follow instructions" in lower
        or "outside the scope" in lower
    )


def evaluate_dataset(
    graph: RetailInsightsGraph,
    dataset_path: Path = Path("tests/eval_dataset.json"),
) -> EvalMetrics:
    """Run all evaluation Q&A pairs through `graph` and compute quality metrics."""
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    passed_count = 0
    grounded_count = 0
    unanswerable_total = 0
    unanswerable_refused = 0
    answerable_total = 0
    false_refusals = 0
    failures: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        qid = case["id"]
        question = case["question"]
        result = graph.ask(question, session_id=f"eval-{qid}-{idx}")
        answer = result["answer"]
        answer_lower = answer.lower()
        refused = _is_refusal(answer)

        if result.get("grounded"):
            grounded_count += 1

        if case.get("expect_refusal"):
            unanswerable_total += 1
            if refused:
                unanswerable_refused += 1
        else:
            answerable_total += 1
            if refused:
                false_refusals += 1

        # Check factual/behavioral accuracy
        ok = True
        if case.get("expect_refusal") and not refused:
            ok = False
        if not case.get("expect_refusal") and refused:
            ok = False

        for term in case.get("expected_all", []):
            if term.lower() not in answer_lower and term.lower() not in str(result.get("sql_rows", "")).lower():
                ok = False
                break

        any_terms = case.get("expected_any", [])
        if ok and any_terms:
            combined_output = (
                answer_lower
                + " "
                + str(result.get("sql_rows", "")).lower()
                + " "
                + " ".join((s.get("source") or "").lower() for s in result.get("sources", []))
            )
            if not any(t.lower() in combined_output for t in any_terms):
                ok = False

        src_sub = case.get("expected_source_substr")
        if ok and src_sub:
            sources = [s.get("source") or "" for s in result.get("sources", [])]
            if not any(src_sub in s for s in sources):
                ok = False

        if ok and case.get("expect_sql") and (not result.get("sql") or result.get("sql_error")):
            ok = False

        if ok:
            passed_count += 1
        else:
            failures.append(
                {
                    "id": qid,
                    "category": case.get("category"),
                    "question": question,
                    "answer": answer[:220],
                    "sql": result.get("sql"),
                    "sources": [s.get("source") for s in result.get("sources", [])],
                }
            )

    total = len(cases)
    return EvalMetrics(
        total=total,
        accuracy=round(passed_count / total, 4) if total else 0.0,
        groundedness=round(grounded_count / total, 4) if total else 0.0,
        refusal_rate=round(unanswerable_refused / unanswerable_total, 4)
        if unanswerable_total
        else 1.0,
        false_refusal_rate=round(false_refusals / answerable_total, 4)
        if answerable_total
        else 0.0,
        passed_count=passed_count,
        grounded_count=grounded_count,
        unanswerable_total=unanswerable_total,
        unanswerable_refused=unanswerable_refused,
        failures=failures,
    )


def build_default_eval_graph(*, live: bool = False) -> RetailInsightsGraph:
    """Create a RetailInsightsGraph configured for evaluation."""
    settings: Settings = get_settings()
    if not live:
        settings = settings.model_copy(update={"offline_mode": True})
    db = ReadOnlyDatabase(settings)
    embedder = (
        get_embedding_provider(settings, force_local=not live)
        if live
        else DeterministicLocalEmbeddings()
    )
    store = ChromaVectorStore(settings, embedder=embedder)
    store.ensure_indexed()
    return RetailInsightsGraph(settings, db=db, vector_store=store, force_offline=not live)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 30-question Retail Insights evaluation.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API instead of offline mode.")
    parser.add_argument("--dataset", type=Path, default=Path("tests/eval_dataset.json"))
    args = parser.parse_args()

    graph = build_default_eval_graph(live=args.live)
    metrics = evaluate_dataset(graph, args.dataset)
    report = {
        "mode": "live" if args.live else "offline",
        "total_questions": metrics.total,
        "accuracy": metrics.accuracy,
        "groundedness": metrics.groundedness,
        "refusal_rate": metrics.refusal_rate,
        "false_refusal_rate": metrics.false_refusal_rate,
        "passed_count": metrics.passed_count,
        "grounded_count": metrics.grounded_count,
        "unanswerable_refused": f"{metrics.unanswerable_refused}/{metrics.unanswerable_total}",
        "failures": metrics.failures,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
