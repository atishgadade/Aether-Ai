"""Compliance-ready Incident Report generator (JSON & Markdown) from Trace & Log evidence."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from typing import Any

import httpx

from app.config import ModelRouter, Settings
from app.telemetry import TelemetryManager, TraceIncidentRecord, hmac_redact_text


DPDP_CERTIN_DISCLAIMER = (
    "Evidence-preparation aid requiring human security/legal review. "
    "This document supports internal triage for India DPDP (72-hour) and CERT-In (6-hour) "
    "incident response workflows; it is NOT an officially filed regulatory report and does NOT "
    "constitute automated legal compliance."
)


def _fetch_tempo_trace(tempo_url: str, trace_id: str) -> dict[str, Any] | None:
    try:
        with httpx.Client(timeout=2.0) as client:
            r = client.get(f"{tempo_url.rstrip('/')}/api/traces/{trace_id}")
            if r.status_code == 200:
                return {"source": "tempo", "found": True, "batches": len(r.json().get("batches", []))}
    except Exception:
        pass
    return None


def _fetch_loki_logs(loki_url: str, trace_id: str, hmac_secret: str) -> list[dict[str, Any]]:
    try:
        with httpx.Client(timeout=2.0) as client:
            r = client.get(
                f"{loki_url.rstrip('/')}/loki/api/v1/query_range",
                params={"query": f'{{service_name="aether-ai"}} |= "{trace_id}"', "limit": 20},
            )
            if r.status_code == 200:
                results = r.json().get("data", {}).get("result", [])
                out: list[dict[str, Any]] = []
                for stream in results:
                    for ts_ns, line in stream.get("values", []):
                        safe_line, _ = hmac_redact_text(str(line), hmac_secret)
                        out.append({"ts_ns": ts_ns, "line": safe_line, "source": "loki"})
                return out
    except Exception:
        pass
    return []


def _classify_incident(rec: TraceIncidentRecord | None) -> tuple[str, str, list[str]]:
    if rec is None:
        return (
            "trace_external_or_unindexed",
            "low",
            [
                "Verify trace_id in Grafana Tempo and Loki.",
                "Confirm OTLP exporter connectivity to Grafana Alloy.",
            ],
        )

    categories: list[str] = []
    steps: list[str] = []
    severity = "low"

    pii_total = sum(rec.pii_redaction_counts.values())
    if pii_total > 0:
        categories.append("sensitive_information_disclosure_mitigated (OWASP LLM02)")
        severity = "high"
        steps.append(
            "Verify Grafana Alloy otelcol.processor.redaction live-debug & Loki query confirm zero raw PAN/Aadhaar/UPI persisted."
        )
        steps.append(
            "Assess whether user prompt PII originated from an authorized customer channel (DPDP 72-hr / CERT-In 6-hr triage)."
        )

    for ev in rec.guardrail_events:
        ev_type = ev.get("type", "")
        if ev_type == "budget_exceeded":
            categories.append("uncontrolled_consumption_hard_stop (OWASP LLM10)")
            severity = "critical"
            steps.append("Inspect conversation token burn and reset or raise session cap only after owner review.")
        elif ev_type == "loop_blocked":
            categories.append("runaway_agent_tool_loop (OWASP Agentic / LLM06)")
            if severity != "critical":
                severity = "high"
            steps.append(f"Inspect failing tool '{ev.get('tool_name')}' root cause and adjust retry policy.")
        elif ev_type in ("context_snowball", "cost_velocity_spike"):
            categories.append("context_snowball_cost_acceleration (OWASP LLM10)")
            if severity not in ("critical", "high"):
                severity = "high"
            steps.append("Audit conversation history compaction/truncation to prevent exponential prompt growth.")
        elif ev_type == "budget_warning_80":
            categories.append("session_budget_warning_80pct (OWASP LLM10)")
            if severity == "low":
                severity = "medium"

    if any(r.get("stale_policy_detected") for r in rec.rag_evaluations):
        categories.append("stale_rag_policy_retrieval (OWASP LLM08 / LLM09)")
        if severity == "low":
            severity = "medium"
        steps.append(
            "De-index or add metadata pre-filtering to expired RAG documents (e.g., refund-policy-2024) in vector store."
        )

    if rec.error:
        categories.append("llm_inference_error")
        if severity == "low":
            severity = "medium"
        steps.append("Review provider health check and Alertmanager fallback switch logs.")

    if not categories:
        categories.append("routine_audited_execution")
        steps.append("No guardrail violations detected; retain trace for routine audit trail.")

    return ", ".join(categories), severity, steps


def build_incident_report(
    trace_id: str,
    settings: Settings,
    telemetry: TelemetryManager,
    router: ModelRouter,
) -> dict[str, Any] | None:
    """Assemble an incident report from local trace store + Tempo + Loki."""
    rec = telemetry.trace_store.get(trace_id)
    tempo_meta = _fetch_tempo_trace(settings.tempo_url, trace_id)
    loki_logs = _fetch_loki_logs(settings.loki_url, trace_id, settings.hmac_secret)

    if rec is None and tempo_meta is None and not loki_logs:
        return None

    category, severity, steps = _classify_incident(rec)
    ts_epoch = rec.timestamp if rec else datetime.now(timezone.utc).timestamp()
    iso_ts = datetime.fromtimestamp(ts_epoch, tz=timezone.utc).isoformat()
    incident_id = f"INC-{hashlib.sha256(trace_id.encode('utf-8')).hexdigest()[:12].upper()}"

    redacted_evidence: list[dict[str, Any]] = []
    if rec:
        for entry in rec.redacted_logs:
            safe_msg, _ = hmac_redact_text(str(entry.get("message", "")), settings.hmac_secret)
            redacted_evidence.append(
                {
                    "source": "in_memory_otel_mirror",
                    "event_type": entry.get("event_type"),
                    "message": safe_msg,
                    "attributes": entry.get("attributes", {}),
                }
            )
    redacted_evidence.extend(loki_logs)

    router_snap = router.snapshot()
    return {
        "incident_id": incident_id,
        "trace_id": trace_id,
        "conversation_id": rec.conversation_id if rec else "unknown",
        "timestamp_utc": iso_ts,
        "incident_category": category,
        "incident_severity": severity,
        "model_info": {
            "model": rec.model if rec and rec.model else router_snap["active_model"],
            "provider": rec.provider if rec and rec.provider else router_snap["active_provider"],
        },
        "fallback_status": {
            "fallback_active_during_trace": rec.fallback_active if rec else router_snap["fallback_active"],
            "current_fallback_active": router_snap["fallback_active"],
            "current_active_model": router_snap["active_model"],
            "reason": router_snap["reason"],
        },
        "token_consumption": {
            "input_tokens": rec.input_tokens if rec else 0,
            "output_tokens": rec.output_tokens if rec else 0,
            "total_tokens": rec.total_tokens if rec else 0,
        },
        "estimated_cost": {
            "usd": rec.cost_usd if rec else 0.0,
            "inr": rec.cost_inr if rec else 0.0,
        },
        "execution_duration_ms": rec.duration_ms if rec else 0.0,
        "ttft_ms": rec.ttft_ms if rec else 0.0,
        "guardrail_events": rec.guardrail_events if rec else [],
        "rag_evaluation_results": rec.rag_evaluations if rec else [],
        "pii_redaction_summary": rec.pii_redaction_counts if rec else {"pan": 0, "aadhaar": 0, "upi": 0},
        "telemetry_backends": {
            "tempo_trace_found": tempo_meta is not None,
            "loki_log_entries_found": len(loki_logs),
        },
        "redacted_evidence": redacted_evidence,
        "recommended_investigation_steps": steps,
        "reporting_workflow_support": {
            "workflows": ["DPDP 72-hour breach triage", "CERT-In 6-hour incident response"],
            "disclaimer": DPDP_CERTIN_DISCLAIMER,
        },
    }


def render_incident_markdown(report: dict[str, Any]) -> str:
    """Render structured incident report dict as compliance-ready Markdown."""
    lines: list[str] = [
        f"# AETHER AI Incident Report: {report['incident_id']}",
        "",
        f"> **Disclaimer:** {report['reporting_workflow_support']['disclaimer']}",
        "",
        "## Summary",
        f"- **Incident ID:** `{report['incident_id']}`",
        f"- **Trace ID:** `{report['trace_id']}`",
        f"- **Conversation ID:** `{report['conversation_id']}`",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Category:** {report['incident_category']}",
        f"- **Severity:** **{report['incident_severity'].upper()}**",
        "",
        "## Model, Cost & Performance",
        f"- **Model:** `{report['model_info']['model']}` (`{report['model_info']['provider']}`)",
        f"- **Fallback Active (trace / current):** {report['fallback_status']['fallback_active_during_trace']} / {report['fallback_status']['current_fallback_active']}",
        f"- **Tokens (in / out / total):** {report['token_consumption']['input_tokens']} / {report['token_consumption']['output_tokens']} / {report['token_consumption']['total_tokens']}",
        f"- **Estimated Cost:** INR {report['estimated_cost']['inr']:.6f} (USD {report['estimated_cost']['usd']:.8f})",
        f"- **Execution Duration:** {report['execution_duration_ms']} ms (TTFT: {report['ttft_ms']} ms)",
        "",
        "## Guardrail Events",
    ]
    if report["guardrail_events"]:
        for ev in report["guardrail_events"]:
            lines.append(
                f"- **[{ev.get('severity', 'info').upper()}] {ev.get('type')}** "
                f"({ev.get('owasp_mapping', 'N/A')}): {ev.get('detail')}"
            )
    else:
        lines.append("- None")

    lines.extend(["", "## RAG Evaluation Results"])
    if report["rag_evaluation_results"]:
        for r in report["rag_evaluation_results"]:
            lines.append(
                f"- Doc `{r.get('top_doc_id')}` (v{r.get('doc_version')}, status={r.get('doc_status')}, "
                f"sim={r.get('similarity')}): `gen_ai.evaluation.result={r.get('result')}`"
            )
    else:
        lines.append("- None")

    lines.extend(["", "## PII Redaction Summary (HMAC-SHA256)"])
    pii = report["pii_redaction_summary"]
    lines.append(f"- PAN redacted: {pii.get('pan', 0)} | Aadhaar redacted: {pii.get('aadhaar', 0)} | UPI redacted: {pii.get('upi', 0)}")

    lines.extend(["", "## Redacted Evidence"])
    for idx, ev in enumerate(report["redacted_evidence"], start=1):
        lines.append(f"{idx}. `{ev.get('event_type', ev.get('source'))}`: {ev.get('message', ev.get('line', ''))}")

    lines.extend(["", "## Recommended Investigation Steps"])
    for idx, step in enumerate(report["recommended_investigation_steps"], start=1):
        lines.append(f"{idx}. {step}")

    return "\n".join(lines) + "\n"
