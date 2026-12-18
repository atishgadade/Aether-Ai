"""FastAPI entrypoint for AETHER AI Observability & Protection Platform."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal
import uuid

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from app.agent import AetherAgent, ToolInvocationSpec
from app.config import ModelRouter, Settings
from app.guardrails import GuardrailEngine
from app.incident_report import build_incident_report, render_incident_markdown
from app.rag import VectorPolicyStore
from app.telemetry import TelemetryManager


class ToolCallInput(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    repeat_count: int = Field(default=1, ge=1, le=20)
    simulate_failure: bool = False


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    conversation_id: str = Field(default_factory=lambda: f"conv-{uuid.uuid4().hex[:8]}")
    tools: list[ToolCallInput] | None = None
    simulated_prompt_tokens: int | None = Field(default=None, ge=1, le=500000)
    simulated_latency_ms: int | None = Field(default=None, ge=0, le=10000)


class SwitchFallbackRequest(BaseModel):
    reason: str | None = None
    target_model: str | None = None
    target_provider: str | None = None
    force: bool = False
    # Alertmanager webhook compatibility fields
    status: str | None = None
    receiver: str | None = None
    alerts: list[dict[str, Any]] | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    router = ModelRouter(cfg)
    telemetry = TelemetryManager(cfg)
    guardrails = GuardrailEngine(cfg, telemetry)
    rag_store = VectorPolicyStore()
    agent = AetherAgent(cfg, router, telemetry, guardrails, rag_store)

    app = FastAPI(
        title="AETHER AI — Observability & Protection Platform",
        version="1.0.0",
        description="Active AI Observability, Inline Guardrails, PII Redaction, and Automated Fallback Control Plane",
    )

    # Expose core components on app.state for inspection and testing
    app.state.settings = cfg
    app.state.router = router
    app.state.telemetry = telemetry
    app.state.guardrails = guardrails
    app.state.rag_store = rag_store
    app.state.agent = agent

    # Instrument FastAPI with OpenTelemetry if available
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app, excluded_urls="health,metrics")
    except Exception:
        pass

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
        if html_path.exists():
            return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>AETHER AI Control Plane</h1><p>UI file not found.</p>")

    @app.get("/health")
    def health() -> dict[str, Any]:
        snap = router.snapshot()
        p_ok, p_msg = router.check_provider_health(cfg.primary_provider, cfg.primary_api_key)
        b_ok, b_msg = router.check_provider_health(cfg.backup_provider, cfg.backup_api_key)
        return {
            "status": "healthy",
            "service": cfg.otel_service_name,
            "openlit_initialized": telemetry.openlit_initialized,
            "active_model": snap["active_model"],
            "active_provider": snap["active_provider"],
            "fallback_active": snap["fallback_active"],
            "providers": {
                "primary": {"provider": cfg.primary_provider, "healthy": p_ok, "detail": p_msg},
                "backup": {"provider": cfg.backup_provider, "healthy": b_ok, "detail": b_msg},
            },
        }

    @app.get("/metrics")
    def metrics(request: Request) -> Response:
        accept = request.headers.get("accept", "")
        payload, content_type = telemetry.export_prometheus(accept)
        return Response(content=payload, media_type=content_type)

    @app.post("/chat")
    def chat(req: ChatRequest) -> JSONResponse:
        tool_specs = (
            [
                ToolInvocationSpec(
                    name=t.name,
                    args=t.args,
                    repeat_count=t.repeat_count,
                    simulate_failure=t.simulate_failure,
                )
                for t in req.tools
            ]
            if req.tools
            else None
        )
        try:
            result = agent.run(
                query=req.query,
                conversation_id=req.conversation_id,
                tools=tool_specs,
                simulated_prompt_tokens=req.simulated_prompt_tokens,
                simulated_latency_ms=req.simulated_latency_ms,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Agent execution failed: {exc}") from exc

        body = {
            "trace_id": result.trace_id,
            "conversation_id": result.conversation_id,
            "response": result.response,
            "model": result.model,
            "provider": result.provider,
            "fallback_active": result.fallback_active,
            "tokens": {
                "input": result.input_tokens,
                "output": result.output_tokens,
                "total": result.total_tokens,
            },
            "cost": {
                "usd": result.cost_usd,
                "inr": result.cost_inr,
            },
            "duration_ms": result.duration_ms,
            "ttft_ms": result.ttft_ms,
            "blocked": result.blocked,
            "block_reason": result.block_reason,
            "guardrails_triggered": result.guardrails_triggered,
            "rag_evaluation": result.rag_evaluation,
            "tool_results": result.tool_results,
            "budget_status": result.budget_status,
        }
        status_code = 429 if result.block_reason == "budget_exceeded" else 200
        return JSONResponse(content=body, status_code=status_code)

    @app.post("/admin/switch-fallback")
    def switch_fallback(req: SwitchFallbackRequest | None = None) -> dict[str, Any]:
        payload = req or SwitchFallbackRequest()
        # Ignore Alertmanager "resolved" notifications so resolved alerts do not re-trigger fallback
        if payload.status == "resolved":
            return {
                "switched": False,
                "status": "ignored_resolved_alert",
                "detail": "Alertmanager resolved webhook acknowledged without switching.",
                **router.snapshot(),
            }

        reason = payload.reason
        if not reason and payload.alerts:
            alert_names = [
                a.get("labels", {}).get("alertname", "slo_breach") for a in payload.alerts
            ]
            reason = f"alertmanager:{','.join(alert_names)}"
        reason = reason or "manual_or_webhook_switch"

        res = router.switch_to_fallback(
            reason=reason,
            target_model=payload.target_model,
            target_provider=payload.target_provider,
            force=payload.force,
        )
        if res.get("switched"):
            telemetry.record_fallback_switch(res["active_model"], reason, active=True)
            tid = telemetry.current_trace_id()
            telemetry.emit_log(
                trace_id=tid,
                conversation_id="system-admin",
                event_type="admin.fallback_switched",
                summary_message=f"Switched active LLM to backup model '{res['active_model']}' ({reason})",
                attributes={
                    "aether.fallback_active": True,
                    "gen_ai.request.model": res["active_model"],
                    "aether.fallback.reason": reason,
                },
                level=logging.WARNING,
            )
        return res

    @app.post("/admin/reset-fallback")
    def reset_fallback() -> dict[str, Any]:
        res = router.reset_to_primary()
        if res.get("switched"):
            telemetry.record_fallback_switch(res["active_model"], "manual_reset", active=False)
        return res

    @app.get("/admin/status")
    def admin_status() -> dict[str, Any]:
        return {
            "router": router.snapshot(),
            "pricing": {k: v.model_dump() for k, v in router.pricing.items()},
            "recent_traces": telemetry.trace_store.list_recent(limit=25),
            "guardrail_config": {
                "loop_max_repeats": cfg.loop_max_repeats,
                "session_max_tokens": cfg.session_max_tokens,
                "session_max_cost_inr": cfg.session_max_cost_inr,
                "budget_warn_ratio": cfg.budget_warn_ratio,
                "budget_hard_ratio": cfg.budget_hard_ratio,
                "fallback_cooldown_seconds": cfg.fallback_cooldown_seconds,
            },
        }

    @app.get("/incident-report/{trace_id}")
    def incident_report(
        trace_id: str,
        format: Literal["json", "markdown"] = Query(default="json"),
    ) -> Response:
        report = build_incident_report(trace_id, cfg, telemetry, router)
        if report is None:
            raise HTTPException(
                status_code=404,
                detail=f"No trace or log evidence found for trace_id='{trace_id}'.",
            )
        if format == "markdown":
            md = render_incident_markdown(report)
            return Response(content=md, media_type="text/markdown; charset=utf-8")
        return JSONResponse(content=report)

    return app


app = create_app()
