"""LangGraph node implementations: Planner, Retriever, SQL Agent, Analyst, Critic."""

from __future__ import annotations

import time
from typing import Any

from src.agent.llm import REFUSAL_PREFIX, RetailLLMProtocol
from src.agent.state import AgentState
from src.agent.tools import AgentToolkit


class AgentNodes:
    """Container binding dependencies to the five LangGraph workflow nodes."""

    def __init__(self, llm: RetailLLMProtocol, toolkit: AgentToolkit) -> None:
        self.llm = llm
        self.toolkit = toolkit

    def planner(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        question = state["question"]
        history = list(state.get("messages") or [])
        schema_summary = self.toolkit.inspect_database_schema()
        plan = self.llm.plan(question, history, schema_summary)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        steps = list(state.get("agent_steps") or [])
        steps.append(
            {
                "node": "Planner",
                "summary": f"Intent='{plan.get('intent')}' | Steps={len(plan.get('steps', []))}",
                "latency_ms": latency_ms,
                "details": plan,
            }
        )
        return {
            "plan": plan,
            "needs_rag": bool(plan.get("needs_rag")),
            "needs_sql": bool(plan.get("needs_sql")),
            "agent_steps": steps,
        }

    def retriever(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        question = state["question"]
        plan = state.get("plan") or {}
        history = list(state.get("messages") or [])
        docs = self.llm.retrieve(question, plan, history, self.toolkit)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        injection_hits = sum(1 for d in docs if d.get("injection_detected"))
        steps = list(state.get("agent_steps") or [])
        steps.append(
            {
                "node": "Retriever",
                "summary": f"Retrieved {len(docs)} chunks (injections_blocked={injection_hits})",
                "latency_ms": latency_ms,
                "details": {
                    "sources": [
                        {"source": d.get("source"), "score": d.get("score")} for d in docs
                    ],
                    "injections_blocked": injection_hits,
                },
            }
        )
        return {
            "retrieved_docs": docs,
            "agent_steps": steps,
        }

    def sql_agent(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        question = state["question"]
        plan = state.get("plan") or {}
        history = list(state.get("messages") or [])
        schema_summary = self.toolkit.inspect_database_schema()
        critic_feedback = state.get("critic_feedback") or ""

        sql, sql_result = self.llm.generate_and_run_sql(
            question, plan, history, schema_summary, critic_feedback, self.toolkit
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        steps = list(state.get("agent_steps") or [])
        status_label = (
            f"OK ({sql_result.get('row_count', 0)} rows)"
            if sql_result.get("ok")
            else f"ERROR ({sql_result.get('error')})"
        )
        steps.append(
            {
                "node": "SQL Agent",
                "summary": status_label,
                "latency_ms": latency_ms,
                "details": {
                    "sql": sql_result.get("executed_sql") or sql,
                    "ok": sql_result.get("ok"),
                    "row_count": sql_result.get("row_count", 0),
                    "error": sql_result.get("error"),
                },
            }
        )
        return {
            "generated_sql": sql_result.get("executed_sql") or sql,
            "sql_result": sql_result,
            "agent_steps": steps,
        }

    def analyst(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        question = state["question"]
        history = list(state.get("messages") or [])
        docs = list(state.get("retrieved_docs") or [])
        sql_result = dict(state.get("sql_result") or {})
        plan = dict(state.get("plan") or {})
        critic_feedback = state.get("critic_feedback") or ""

        draft = self.llm.analyze(question, history, docs, sql_result, plan, critic_feedback)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        steps = list(state.get("agent_steps") or [])
        steps.append(
            {
                "node": "Analyst",
                "summary": f"Drafted response ({len(draft)} chars)",
                "latency_ms": latency_ms,
                "details": {"preview": draft[:200]},
            }
        )
        return {
            "draft_answer": draft,
            "agent_steps": steps,
        }

    def critic(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        question = state["question"]
        draft = state.get("draft_answer") or ""
        docs = list(state.get("retrieved_docs") or [])
        sql_result = dict(state.get("sql_result") or {})
        plan = dict(state.get("plan") or {})
        loop_count = int(state.get("loop_count") or 0)
        max_loops = int(state.get("max_loops") or 2)

        verdict = self.llm.critique(question, draft, docs, sql_result, plan)
        supported = bool(verdict.get("supported", False))
        grounded = bool(verdict.get("grounded", supported))
        action = str(verdict.get("action") or "approve")
        feedback = str(verdict.get("feedback") or "")

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        steps = list(state.get("agent_steps") or [])

        if supported:
            steps.append(
                {
                    "node": "Critic",
                    "summary": "Approved (grounded)",
                    "latency_ms": latency_ms,
                    "details": verdict,
                }
            )
            return {
                "critic_passed": True,
                "critic_action": "approve",
                "critic_feedback": feedback,
                "final_answer": draft,
                "grounded": grounded,
                "agent_steps": steps,
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": draft},
                ],
            }

        next_loop = loop_count + 1
        if next_loop >= max_loops:
            fallback_refusal = (
                f"{REFUSAL_PREFIX} I could not gather enough verified evidence from the Olist "
                "database or company documents to answer confidently."
            )
            steps.append(
                {
                    "node": "Critic",
                    "summary": f"Max loops ({max_loops}) reached -> safe refusal",
                    "latency_ms": latency_ms,
                    "details": verdict,
                }
            )
            return {
                "critic_passed": True,  # stop looping safely
                "critic_action": "approve",
                "critic_feedback": feedback,
                "final_answer": fallback_refusal,
                "grounded": False,
                "loop_count": next_loop,
                "agent_steps": steps,
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": fallback_refusal},
                ],
            }

        steps.append(
            {
                "node": "Critic",
                "summary": f"Rejected -> {action} (loop {next_loop}/{max_loops})",
                "latency_ms": latency_ms,
                "details": verdict,
            }
        )
        return {
            "critic_passed": False,
            "critic_action": action,
            "critic_feedback": feedback,
            "loop_count": next_loop,
            "agent_steps": steps,
        }
