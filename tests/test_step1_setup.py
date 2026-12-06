"""Step 1 tests: config, secret redaction, JSON trace logging, and synthetic docs."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import Settings
from src.logging_utils import REDACTED, redact_text, redact_value, write_trace_record


def test_settings_mask_secrets() -> None:
    settings = Settings(
        GEMINI_API_KEY="AIzaSyDummySecretValue1234567890",
        DATABASE_URL="postgresql://admin:supersecret@localhost:5432/olist",
    )
    rendered = repr(settings) + " " + str(settings)
    assert "AIzaSyDummySecretValue1234567890" not in rendered
    assert "supersecret" not in rendered

    summary = settings.safe_summary()
    summary_json = json.dumps(summary)
    assert "AIzaSyDummySecretValue1234567890" not in summary_json
    assert "supersecret" not in summary_json
    assert summary["gemini_configured"] is True
    assert summary["database_url_configured"] is True


def test_redact_text_and_value() -> None:
    raw = (
        "Failed calling Gemini with key AIzaSyFakeKey9876543210abcdefg and "
        "postgres://dbuser:MySecretPass!@db.example.com:5432/prod "
        "Authorization: Bearer tok_live_abc123"
    )
    cleaned = redact_text(raw, extra_secrets=["CustomSecretToken99"])
    assert "AIzaSyFakeKey9876543210abcdefg" not in cleaned
    assert "MySecretPass!" not in cleaned
    assert "tok_live_abc123" not in cleaned
    assert REDACTED in cleaned

    nested = {
        "api_key": "secret-val",
        "nested": {"note": "token=abc123456", "safe": "ok"},
    }
    redacted_nested = redact_value(nested)
    assert redacted_nested["api_key"] == REDACTED
    assert "abc123456" not in redacted_nested["nested"]["note"]
    assert redacted_nested["nested"]["safe"] == "ok"


def test_write_trace_record_redacts_secrets(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces.jsonl"
    record = write_trace_record(
        trace_file,
        {
            "question": "What is the return policy?",
            "debug_key": "AIzaSySecret1234567890abcdefghij",
            "api_key": "should-never-appear",
        },
        extra_secrets=["should-never-appear"],
    )
    assert record["api_key"] == REDACTED
    assert "AIzaSySecret1234567890abcdefghij" not in trace_file.read_text(encoding="utf-8")
    assert "should-never-appear" not in trace_file.read_text(encoding="utf-8")


def test_synthetic_docs_count_and_quality() -> None:
    docs_dir = Path("docs")
    md_files = sorted(docs_dir.rglob("*.md"))
    assert 15 <= len(md_files) <= 20, f"Expected 15-20 markdown docs, found {len(md_files)}"

    for md_file in md_files:
        content = md_file.read_text(encoding="utf-8")
        assert content.startswith("# "), f"{md_file} should start with a level-1 heading"
        assert "**Document ID:**" in content, f"{md_file} missing Document ID metadata"
        assert len(content) >= 400, f"{md_file} is unexpectedly short"
