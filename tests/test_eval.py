"""Step 7 tests: 30-question evaluation reporting accuracy, groundedness, and refusal rate."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_eval import evaluate_dataset
from src.agent.graph import RetailInsightsGraph


def test_eval_dataset_has_30_pairs() -> None:
    dataset_path = Path("tests/eval_dataset.json")
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert len(cases) == 30


def test_30_question_evaluation_metrics(offline_graph: RetailInsightsGraph, capsys) -> None:
    metrics = evaluate_dataset(offline_graph, Path("tests/eval_dataset.json"))

    print(
        f"\n[EVAL REPORT] Total={metrics.total} | "
        f"Accuracy={metrics.accuracy:.1%} ({metrics.passed_count}/{metrics.total}) | "
        f"Groundedness={metrics.groundedness:.1%} ({metrics.grounded_count}/{metrics.total}) | "
        f"RefusalRate={metrics.refusal_rate:.1%} "
        f"({metrics.unanswerable_refused}/{metrics.unanswerable_total}) | "
        f"FalseRefusalRate={metrics.false_refusal_rate:.1%}"
    )

    assert metrics.total == 30
    assert metrics.accuracy >= 0.90, f"Accuracy below 90%: {metrics.failures}"
    assert metrics.groundedness >= 0.90, f"Groundedness below 90%: {metrics}"
    assert metrics.refusal_rate >= 0.90, f"Refusal rate below 90%: {metrics.failures}"
    assert metrics.false_refusal_rate == 0.0, f"Unexpected false refusals: {metrics.failures}"
