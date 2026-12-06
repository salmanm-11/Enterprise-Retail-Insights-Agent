"""FastAPI application exposing /health and /ask with structured JSON trace logging."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from src.agent.graph import RetailInsightsGraph
from src.api.schemas import AskRequest, AskResponse, HealthResponse
from src.config import Settings, get_settings
from src.logging_utils import get_json_logger, redact_value, write_trace_record


def create_app(
    settings: Settings | None = None,
    *,
    graph: RetailInsightsGraph | None = None,
) -> FastAPI:
    """Create and configure the FastAPI backend instance."""
    cfg = settings or get_settings()
    logger = get_json_logger("retail_api", extra_secrets=cfg.known_secrets(), level=cfg.log_level)

    app = FastAPI(
        title="Enterprise Retail Insights Agent API",
        version="0.1.0",
        description="Multi-agent SQL + RAG business intelligence API powered by LangGraph.",
    )

    state_holder: dict[str, RetailInsightsGraph | None] = {"graph": graph}

    def get_graph() -> RetailInsightsGraph:
        if state_holder["graph"] is None:
            state_holder["graph"] = RetailInsightsGraph(cfg)
        return state_holder["graph"]

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        agent_graph = get_graph()
        db_health = agent_graph.db.health_check()
        vec_health = agent_graph.vector_store.health_check()
        overall = (
            "ok"
            if db_health.get("status") == "ok" and vec_health.get("status") == "ok"
            else "degraded"
        )
        return HealthResponse(
            status=overall,
            database=db_health,
            vector_store=vec_health,
            config=cfg.safe_summary(),
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question must not be blank.")

        agent_graph = get_graph()
        result = agent_graph.ask(question, session_id=payload.session_id)

        secrets = cfg.known_secrets()
        trace_payload = {
            "question": result["question"],
            "session_id": result["session_id"],
            "plan": result["plan"],
            "sql": result["sql"],
            "retrieved_sources": [s.get("source") for s in result["sources"]],
            "final_answer": result["answer"],
            "grounded": result["grounded"],
            "agent_steps": result["agent_steps"],
            "latency_ms": result["latency_ms"],
        }
        write_trace_record(cfg.trace_log_path, trace_payload, extra_secrets=secrets)
        logger.info("ask_completed", extra={"event_data": trace_payload})

        safe_result = redact_value(result, extra_secrets=secrets)
        return AskResponse(
            question=safe_result["question"],
            session_id=safe_result["session_id"],
            answer=safe_result["answer"],
            sources=safe_result["sources"],
            sql=safe_result["sql"],
            sql_rows=safe_result["sql_rows"],
            sql_error=safe_result.get("sql_error"),
            grounded=safe_result["grounded"],
            plan=safe_result["plan"],
            agent_steps=safe_result["agent_steps"],
            latency_ms=safe_result["latency_ms"],
        )

    return app


app = create_app()
