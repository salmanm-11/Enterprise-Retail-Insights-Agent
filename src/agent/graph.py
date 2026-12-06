"""Compiled LangGraph multi-agent workflow with Critic loop-back and MemorySaver."""

from __future__ import annotations

import time
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agent.llm import RetailLLMProtocol, get_retail_llm
from src.agent.nodes import AgentNodes
from src.agent.state import AgentState
from src.agent.tools import AgentToolkit
from src.config import Settings, get_settings
from src.db.connection import ReadOnlyDatabase
from src.rag.vector_store import ChromaVectorStore


def _route_after_planner(state: AgentState) -> str:
    intent = (state.get("plan") or {}).get("intent")
    if intent in ("out_of_scope", "injection_blocked"):
        return "analyst"
    if state.get("needs_rag"):
        return "retriever"
    if state.get("needs_sql"):
        return "sql_agent"
    return "analyst"


def _route_after_retriever(state: AgentState) -> str:
    if state.get("needs_sql"):
        return "sql_agent"
    return "analyst"


def _route_after_critic(state: AgentState) -> str:
    if state.get("critic_passed"):
        return END
    action = state.get("critic_action") or "replan"
    if action == "retry_sql":
        return "sql_agent"
    if action == "retry_rag":
        return "retriever"
    return "planner"


class RetailInsightsGraph:
    """High-level runner around the compiled LangGraph workflow."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        db: ReadOnlyDatabase | None = None,
        vector_store: ChromaVectorStore | None = None,
        llm: RetailLLMProtocol | None = None,
        force_offline: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or ReadOnlyDatabase(self.settings)
        self.vector_store = vector_store or ChromaVectorStore(self.settings)
        self.llm = llm or get_retail_llm(self.settings, force_offline=force_offline)
        self.toolkit = AgentToolkit(self.settings, self.db, self.vector_store)
        self.nodes = AgentNodes(self.llm, self.toolkit)
        self.memory = MemorySaver()
        self.graph = self._compile()

    def _compile(self):
        builder = StateGraph(AgentState)
        builder.add_node("planner", self.nodes.planner)
        builder.add_node("retriever", self.nodes.retriever)
        builder.add_node("sql_agent", self.nodes.sql_agent)
        builder.add_node("analyst", self.nodes.analyst)
        builder.add_node("critic", self.nodes.critic)

        builder.add_edge(START, "planner")
        builder.add_conditional_edges(
            "planner",
            _route_after_planner,
            {
                "retriever": "retriever",
                "sql_agent": "sql_agent",
                "analyst": "analyst",
            },
        )
        builder.add_conditional_edges(
            "retriever",
            _route_after_retriever,
            {
                "sql_agent": "sql_agent",
                "analyst": "analyst",
            },
        )
        builder.add_edge("sql_agent", "analyst")
        builder.add_edge("analyst", "critic")
        builder.add_conditional_edges(
            "critic",
            _route_after_critic,
            {
                "sql_agent": "sql_agent",
                "retriever": "retriever",
                "planner": "planner",
                END: END,
            },
        )
        return builder.compile(checkpointer=self.memory)

    def ask(self, question: str, *, session_id: str = "default") -> dict[str, Any]:
        """Run a question through the multi-agent graph with short-term session memory."""
        start = time.perf_counter()
        initial_state: AgentState = {
            "question": question,
            "session_id": session_id,
            "plan": {},
            "needs_rag": False,
            "needs_sql": False,
            "retrieved_docs": [],
            "generated_sql": "",
            "sql_result": {},
            "draft_answer": "",
            "critic_passed": False,
            "critic_action": "",
            "critic_feedback": "",
            "final_answer": "",
            "grounded": False,
            "loop_count": 0,
            "max_loops": self.settings.max_agent_loops,
            "agent_steps": [],
        }
        config = {"configurable": {"thread_id": session_id}}
        final_state = self.graph.invoke(initial_state, config=config)
        total_latency_ms = round((time.perf_counter() - start) * 1000, 2)

        sources = [
            {
                "source": d.get("source"),
                "title": d.get("title"),
                "doc_id": d.get("doc_id"),
                "section": d.get("section"),
                "score": d.get("score"),
                "snippet": str(d.get("text", ""))[:300],
            }
            for d in (final_state.get("retrieved_docs") or [])
        ]

        return {
            "question": question,
            "session_id": session_id,
            "plan": final_state.get("plan") or {},
            "answer": final_state.get("final_answer") or final_state.get("draft_answer") or "",
            "sources": sources,
            "sql": final_state.get("generated_sql") or "",
            "sql_rows": (final_state.get("sql_result") or {}).get("rows") or [],
            "sql_error": (final_state.get("sql_result") or {}).get("error"),
            "grounded": bool(final_state.get("grounded")),
            "critic_feedback": final_state.get("critic_feedback") or "",
            "agent_steps": final_state.get("agent_steps") or [],
            "latency_ms": total_latency_ms,
        }
