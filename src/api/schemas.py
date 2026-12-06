"""Pydantic request and response models for FastAPI endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Input payload for POST /ask."""

    question: str = Field(..., min_length=1, max_length=2000, description="Business question.")
    session_id: str = Field(
        default="default", min_length=1, max_length=128, description="Conversation session ID."
    )


class SourceItem(BaseModel):
    """Retrieved document chunk metadata returned to the caller."""

    source: str
    title: str | None = None
    doc_id: str | None = None
    section: str | None = None
    score: float | None = None
    snippet: str | None = None


class AgentStepItem(BaseModel):
    """Execution step metadata for observability."""

    node: str
    summary: str
    latency_ms: float
    details: dict[str, Any] = Field(default_factory=dict)


class AskResponse(BaseModel):
    """Structured response payload for POST /ask."""

    question: str
    session_id: str
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)
    sql: str = ""
    sql_rows: list[dict[str, Any]] = Field(default_factory=list)
    sql_error: str | None = None
    grounded: bool
    plan: dict[str, Any] = Field(default_factory=dict)
    agent_steps: list[AgentStepItem] = Field(default_factory=list)
    latency_ms: float


class HealthResponse(BaseModel):
    """Service readiness payload for GET /health."""

    status: str
    database: dict[str, Any]
    vector_store: dict[str, Any]
    config: dict[str, Any]
