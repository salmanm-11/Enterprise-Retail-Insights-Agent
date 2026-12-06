"""Structured JSON logging and secret redaction utilities."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REDACTED = "[REDACTED]"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Google / Gemini API keys (AIza... or AQ....)
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"AQ\.[0-9A-Za-z\-_]{20,}"),
    # Generic Bearer tokens
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    # Generic API key / token assignments
    re.compile(r"(?i)((?:api_?key|token|secret|password|pwd)\s*[=:]\s*['\"]?)([^\s'\",;}]+)"),
    # Postgres / DSN credentials user:password@host
    re.compile(r"(?i)((?:postgres(?:ql)?|mysql|mongodb)://[^:\s/]+:)([^@\s]+)(@)"),
)


def redact_text(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub known secret values and common credential patterns from text."""
    cleaned = text
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, REDACTED)

    cleaned = _SECRET_PATTERNS[0].sub(REDACTED, cleaned)
    cleaned = _SECRET_PATTERNS[1].sub(REDACTED, cleaned)
    cleaned = _SECRET_PATTERNS[2].sub(rf"\1{REDACTED}", cleaned)
    cleaned = _SECRET_PATTERNS[3].sub(rf"\1{REDACTED}", cleaned)
    cleaned = _SECRET_PATTERNS[4].sub(rf"\1{REDACTED}\3", cleaned)
    return cleaned


def redact_value(value: Any, extra_secrets: Iterable[str] = ()) -> Any:
    """Recursively redact secrets from strings, lists, tuples, and dicts."""
    if isinstance(value, str):
        return redact_text(value, extra_secrets=extra_secrets)
    if isinstance(value, dict):
        return {
            str(k): (
                REDACTED
                if any(tok in str(k).lower() for tok in ("api_key", "secret", "password", "token"))
                else redact_value(v, extra_secrets=extra_secrets)
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_value(item, extra_secrets=extra_secrets) for item in value]
    return value


class JsonFormatter(logging.Formatter):
    """Format standard Python log records as single-line redacted JSON."""

    def __init__(self, extra_secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._extra_secrets = tuple(extra_secrets)

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage(), self._extra_secrets),
        }
        if hasattr(record, "event_data") and isinstance(record.event_data, dict):
            payload["data"] = redact_value(record.event_data, self._extra_secrets)
        if record.exc_info:
            payload["exception"] = redact_text(
                self.formatException(record.exc_info), self._extra_secrets
            )
        return json.dumps(payload, ensure_ascii=False, default=str)


def get_json_logger(name: str, extra_secrets: Iterable[str] = (), level: str = "INFO") -> logging.Logger:
    """Create or return a logger configured with JsonFormatter."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter(extra_secrets=extra_secrets))
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def write_trace_record(
    trace_path: Path,
    record: dict[str, Any],
    extra_secrets: Iterable[str] = (),
) -> dict[str, Any]:
    """Redact and append a structured JSON trace record to a JSONL file."""
    safe_record = redact_value(
        {
            "timestamp": datetime.now(UTC).isoformat(),
            **record,
        },
        extra_secrets=extra_secrets,
    )
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(safe_record, ensure_ascii=False, default=str) + "\n")
    return safe_record
