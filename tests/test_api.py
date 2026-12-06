"""Step 5 tests: FastAPI /health, /ask, structured JSON logging, and secret safety."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from src.agent.graph import RetailInsightsGraph
from src.api.main import create_app
from src.config import Settings


def test_health_endpoint_ok(
    isolated_settings: Settings, offline_graph: RetailInsightsGraph
) -> None:
    app = create_app(isolated_settings, graph=offline_graph)
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database"]["status"] == "ok"
    assert data["vector_store"]["status"] == "ok"
    assert data["vector_store"]["indexed_chunks"] >= 30
    assert "gemini_api_key" not in json.dumps(data).lower()


def test_ask_endpoint_returns_answer_sources_sql_steps_and_logs_json(
    isolated_settings: Settings, offline_graph: RetailInsightsGraph
) -> None:
    app = create_app(isolated_settings, graph=offline_graph)
    client = TestClient(app)

    resp = client.post(
        "/ask",
        json={
            "question": "What are the top product categories by revenue and what seller commission applies?",
            "session_id": "api-session-1",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"]
    assert body["grounded"] is True
    assert "SELECT" in body["sql"].upper()
    assert len(body["sources"]) > 0
    assert len(body["agent_steps"]) >= 4
    assert body["latency_ms"] >= 0

    # Verify structured JSON trace log entry
    trace_file = isolated_settings.trace_log_path
    assert trace_file.exists()
    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    for key in (
        "timestamp",
        "question",
        "plan",
        "sql",
        "retrieved_sources",
        "final_answer",
        "latency_ms",
    ):
        assert key in logged


def test_ask_rejects_blank_question(
    isolated_settings: Settings, offline_graph: RetailInsightsGraph
) -> None:
    app = create_app(isolated_settings, graph=offline_graph)
    client = TestClient(app)

    resp = client.post("/ask", json={"question": "   ", "session_id": "blank"})
    assert resp.status_code == 422
