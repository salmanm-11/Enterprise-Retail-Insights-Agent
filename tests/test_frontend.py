"""Step 6 tests: Streamlit frontend smoke tests via AppTest."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")


def test_streamlit_app_renders_and_handles_question() -> None:
    mock_response = {
        "question": "How many orders are in SP?",
        "session_id": "test-session",
        "answer": "SP has 24 orders in the sample dataset.",
        "sources": [
            {
                "source": "regional_reports/sp_sao_paulo_monthly_report.md",
                "title": "São Paulo Monthly Report",
                "score": 0.91,
                "snippet": "SP represents ~42% of orders.",
            }
        ],
        "sql": "SELECT COUNT(*) AS order_count FROM orders LIMIT 100",
        "sql_rows": [{"order_count": 24}],
        "grounded": True,
        "agent_steps": [
            {"node": "Planner", "summary": "Intent='hybrid'", "latency_ms": 1.2, "details": {}},
            {"node": "Critic", "summary": "Approved", "latency_ms": 0.8, "details": {}},
        ],
        "latency_ms": 12.5,
    }

    with patch("frontend.client.ask_backend", return_value=mock_response) as mock_ask:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        assert not at.exception
        assert "Enterprise Retail Insights Agent" in at.title[0].value

        at.chat_input[0].set_value("How many orders are in SP?").run()
        assert not at.exception
        mock_ask.assert_called_once()
        rendered_markdown = "\n".join(m.value for m in at.markdown)
        assert "SP has 24 orders" in rendered_markdown
        assert len(at.dataframe) == 1


def test_streamlit_health_check_button() -> None:
    with patch(
        "frontend.client.fetch_health",
        return_value={"status": "ok", "database": {"status": "ok"}},
    ) as mock_health:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.button(key="check_health_btn").click().run()
        assert not at.exception
        mock_health.assert_called_once()
        assert len(at.success) == 1
