"""LangGraph state schema for the Enterprise Retail Insights Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed across Planner, Retriever, SQL Agent, Analyst, and Critic."""

    # Short-term conversation memory (accumulates across turns via MemorySaver)
    messages: Annotated[list[dict[str, str]], operator.add]

    # Current turn input
    question: str
    session_id: str

    # Planner outputs
    plan: dict[str, Any]
    needs_rag: bool
    needs_sql: bool

    # Retriever outputs
    retrieved_docs: list[dict[str, Any]]

    # SQL Agent outputs
    generated_sql: str
    sql_result: dict[str, Any]

    # Analyst & Critic outputs
    draft_answer: str
    critic_passed: bool
    critic_action: str  # "approve" | "retry_sql" | "retry_rag" | "replan"
    critic_feedback: str
    final_answer: str
    grounded: bool

    # Loop control & observability trace (reset per turn in graph.ask)
    loop_count: int
    max_loops: int
    agent_steps: list[dict[str, Any]]
