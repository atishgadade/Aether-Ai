"""Integration tests for FastAPI endpoints, live demo flows, fallback webhook, and incident reports."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _client(**overrides) -> TestClient:
    defaults = {
        "simulate_primary_latency_ms": 0,
        "simulate_backup_latency_ms": 0,
    }
    defaults.update(overrides)
    app = create_app(Settings(**defaults))
    return TestClient(app)


def test_health_and_metrics_endpoints() -> None:
    client = _client()
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "healthy"
    assert h.json()["active_model"] == "aether-gpt-4o-primary"

    m = client.get("/metrics")
    assert m.status_code == 200


def test_demo1_loop_blocker_via_chat_api() -> None:
    client = _client()
    resp = client.post(
        "/chat",
        json={
            "conversation_id": "conv-api-loop",
            "query": "Retry failing refund gateway",
            "tools": [
                {
                    "name": "payment_refund_gateway",
                    "args": {"order_id": "ORD-999"},
                    "repeat_count": 3,
                    "simulate_failure": True,
                }
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["blocked"] is True
    assert data["block_reason"] == "loop_blocked"
    assert "loop_blocked" in data["guardrails_triggered"]
    assert len(data["tool_results"]) == 3
    assert data["tool_results"][0]["blocked"] is False
    assert data["tool_results"][1]["blocked"] is False
    assert data["tool_results"][2]["blocked"] is True


def test_demo2_stale_policy_via_chat_api() -> None:
    client = _client()
    resp = client.post(
        "/chat",
        json={
            "conversation_id": "conv-api-stale",
            "query": "What is the instant cash refund within 30 days with zero restocking fee for electronics?",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["rag_evaluation"]["top_doc_id"] == "refund-policy-2024"
    assert data["rag_evaluation"]["evaluation_result"] == "fail"
    assert "stale_policy_tripwire" in data["guardrails_triggered"]


def test_demo3_pii_and_incident_report_json_and_markdown() -> None:
    client = _client()
    # Synthetic non-real PII test fixtures
    resp = client.post(
        "/chat",
        json={
            "conversation_id": "conv-api-pii",
            "query": "Verify synthetic PAN ABCDE1234F, Aadhaar 2345 6789 0123, UPI testuser@okicici.",
        },
    )
    assert resp.status_code == 200
    trace_id = resp.json()["trace_id"]

    rep_json = client.get(f"/incident-report/{trace_id}?format=json")
    assert rep_json.status_code == 200
    body = rep_json.json()
    assert body["trace_id"] == trace_id
    assert body["pii_redaction_summary"] == {"pan": 1, "aadhaar": 1, "upi": 1}
    assert "NOT an officially filed" in body["reporting_workflow_support"]["disclaimer"]
    raw_json_str = rep_json.text
    assert "ABCDE1234F" not in raw_json_str
    assert "2345 6789 0123" not in raw_json_str
    assert "testuser@okicici" not in raw_json_str
    assert "hmac-sha256:" in raw_json_str

    rep_md = client.get(f"/incident-report/{trace_id}?format=markdown")
    assert rep_md.status_code == 200
    assert "text/markdown" in rep_md.headers["content-type"]
    assert f"# AETHER AI Incident Report: {body['incident_id']}" in rep_md.text
    assert "ABCDE1234F" not in rep_md.text


def test_budget_hard_stop_returns_429() -> None:
    client = _client(session_max_tokens=100)
    r1 = client.post(
        "/chat",
        json={
            "conversation_id": "conv-cap",
            "query": "Check current 2026 refund policy",
            "simulated_prompt_tokens": 90,
        },
    )
    assert r1.status_code == 200
    # Second request exceeds 100 token cap -> blocked at preflight with HTTP 429
    r2 = client.post(
        "/chat",
        json={"conversation_id": "conv-cap", "query": "Another question"},
    )
    assert r2.status_code == 429
    assert r2.json()["block_reason"] == "budget_exceeded"


def test_alertmanager_webhook_switches_fallback_and_ignores_resolved() -> None:
    client = _client()
    # Resolved alert should NOT switch
    r_res = client.post(
        "/admin/switch-fallback",
        json={"status": "resolved", "alerts": [{"labels": {"alertname": "AetherLatencySLOBreach"}}]},
    )
    assert r_res.status_code == 200
    assert r_res.json()["switched"] is False
    assert r_res.json()["fallback_active"] is False

    # Firing alert switches to backup LLM
    r_fire = client.post(
        "/admin/switch-fallback",
        json={"status": "firing", "alerts": [{"labels": {"alertname": "AetherLatencySLOBreach"}}]},
    )
    assert r_fire.status_code == 200
    assert r_fire.json()["switched"] is True
    assert r_fire.json()["fallback_active"] is True
    assert r_fire.json()["active_model"] == "aether-llama-3-8b-fallback"

    # Subsequent chat uses fallback model with non-zero cost
    c = client.post("/chat", json={"conversation_id": "conv-fb", "query": "Shipping policy?"})
    assert c.status_code == 200
    assert c.json()["model"] == "aether-llama-3-8b-fallback"
    assert c.json()["fallback_active"] is True
    assert c.json()["cost"]["inr"] > 0
