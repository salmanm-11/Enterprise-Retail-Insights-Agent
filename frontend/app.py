"""Streamlit UI for the Enterprise Retail Insights Agent."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from frontend import client  # noqa: E402

st.set_page_config(
    page_title="Enterprise Retail Insights Agent",
    page_icon=":material/analytics:",
    layout="wide",
)

SUGGESTIONS: dict[str, str] = {
    ":material/database: Top states by orders": "How many orders do we have by customer state?",
    ":material/description: Return & refund policy": "What is the return policy window and refund SLA for credit cards?",
    ":material/hub: Top categories & commissions": "What are the top product categories by revenue and what seller commission tiers apply?",
    ":material/help: Out-of-scope check": "What is the weather in Tokyo right now?",
}


def _init_state() -> None:
    st.session_state.setdefault("session_id", uuid.uuid4().hex[:12])
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("api_base_url", client.default_api_base_url())
    st.session_state.setdefault("health_status", None)


def _new_conversation() -> None:
    st.session_state.session_id = uuid.uuid4().hex[:12]
    st.session_state.messages = []


def _render_assistant_details(msg: dict[str, Any]) -> None:
    steps = msg.get("agent_steps") or []
    latency_ms = msg.get("latency_ms", 0.0)
    seconds = round(float(latency_ms) / 1000.0, 2)
    grounded = msg.get("grounded", False)

    if steps:
        label = f"Agent trace ({len(steps)} steps, {seconds}s)"
        with st.status(label, type="compact", state="complete"):
            for step in steps:
                node_name = step.get("node", "Node")
                summary = step.get("summary", "")
                step_ms = step.get("latency_ms", 0.0)
                with st.status(
                    f"{node_name}: {summary} ({step_ms} ms)",
                    type="step",
                    state="complete",
                ):
                    if details := step.get("details"):
                        st.json(details)

    st.markdown(msg.get("content", ""))

    badge_text = ":green-badge[Grounded]" if grounded else ":orange-badge[Unverified / Refusal]"
    st.caption(f"Verification: {badge_text} | Latency: {latency_ms} ms")

    sql = msg.get("sql") or ""
    sql_rows = msg.get("sql_rows") or []
    sources = msg.get("sources") or []

    if sql:
        with st.expander("SQL query and results", expanded=False):
            st.code(sql, language="sql")
            if sql_rows:
                df = pd.DataFrame(sql_rows)
                st.dataframe(
                    df,
                    hide_index=True,
                    alt="Read-only SQL query results returned for this question",
                )
            else:
                st.caption("Query executed with 0 rows returned.")

    if sources:
        with st.expander(f"Retrieved sources ({len(sources)})", expanded=False):
            for idx, src in enumerate(sources, start=1):
                title = src.get("title") or src.get("source") or f"Source {idx}"
                path = src.get("source") or "unknown"
                score = src.get("score")
                score_txt = f" (score: {score:.3f})" if isinstance(score, (int, float)) else ""
                with st.container(border=True):
                    st.markdown(f"**{idx}. {title}** — `{path}`{score_txt}")
                    if snippet := src.get("snippet"):
                        st.caption(snippet)


_init_state()

with st.sidebar:
    st.header("Session & backend")
    st.text_input(
        "FastAPI backend URL",
        key="api_base_url",
        help="Base URL of the FastAPI service exposing /ask and /health.",
    )
    st.caption(f"Active session ID: `{st.session_state.session_id}`")

    with st.container(horizontal=True):
        st.button(
            "New chat",
            icon=":material/edit_square:",
            width="stretch",
            on_click=_new_conversation,
            key="new_chat_btn",
        )
        if st.button(
            "Check health",
            icon=":material/health_and_safety:",
            width="stretch",
            key="check_health_btn",
        ):
            try:
                st.session_state.health_status = client.fetch_health(
                    st.session_state.api_base_url
                )
            except Exception as exc:
                st.session_state.health_status = {"status": "unreachable", "error": str(exc)}

    if health := st.session_state.health_status:
        status = health.get("status", "unknown")
        if status == "ok":
            st.success(f"Backend status: {status}", icon=":material/check_circle:")
        else:
            st.error(
                f"Backend status: {status} ({health.get('error', 'check service')})",
                icon=":material/error:",
            )

st.title("Enterprise Retail Insights Agent")
st.caption(
    "Multi-agent LangGraph assistant combining read-only Olist SQL analytics and company policy RAG."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            _render_assistant_details(msg)
        else:
            st.markdown(msg["content"])

prompt = st.chat_input("Ask a retail analytics or policy question...")

if not st.session_state.messages:
    suggestions_slot = st.empty()
    selected = suggestions_slot.pills(
        "Suggested questions",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="starter_suggestions",
    )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestions_slot.empty()

if prompt:
    user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.status("Running multi-agent workflow...", type="compact") as status:
                data = client.ask_backend(
                    st.session_state.api_base_url,
                    prompt,
                    st.session_state.session_id,
                )
                status.update(
                    label=f"Completed in {data.get('latency_ms', 0.0)} ms",
                    state="complete",
                )
            assistant_msg = {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": data.get("answer", ""),
                "sources": data.get("sources", []),
                "sql": data.get("sql", ""),
                "sql_rows": data.get("sql_rows", []),
                "grounded": data.get("grounded", False),
                "agent_steps": data.get("agent_steps", []),
                "latency_ms": data.get("latency_ms", 0.0),
            }
            _render_assistant_details(assistant_msg)
            st.session_state.messages.append(assistant_msg)
        except Exception as exc:
            st.error(f"Failed to query backend API: {exc}")
