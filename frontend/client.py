"""HTTP client helpers for communicating with the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx


def default_api_base_url() -> str:
    """Return configured backend URL."""
    return os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def fetch_health(base_url: str, timeout: float = 5.0) -> dict[str, Any]:
    """Query GET /health on the FastAPI backend."""
    url = f"{base_url.rstrip('/')}/health"
    resp = httpx.get(url, timeout=timeout)
    resp.raise_for_status()
    return dict(resp.json())


def ask_backend(
    base_url: str,
    question: str,
    session_id: str,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Send POST /ask to the FastAPI backend and return structured response."""
    url = f"{base_url.rstrip('/')}/ask"
    resp = httpx.post(
        url,
        json={"question": question, "session_id": session_id},
        timeout=timeout,
    )
    resp.raise_for_status()
    return dict(resp.json())
