"""Reproducible live demo runner for AETHER AI (Demos 1, 2, 3 + Fallback & Incident Report)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid

import httpx


def run_demos(base_url: str) -> int:
    client = httpx.Client(base_url=base_url.rstrip("/"), timeout=15.0)
    print(f"=== AETHER AI Live Demo Suite ({base_url}) ===")

    health = client.get("/health")
    health.raise_for_status()
    print("[Health]", json.dumps(health.json(), indent=2))

    # DEMO 1: LOOP STOP TRIGGER
    print("\n--- DEMO 1: LOOP STOP TRIGGER ---")
    conv1 = f"demo-loop-{uuid.uuid4().hex[:6]}"
    r1 = client.post(
        "/chat",
        json={
            "conversation_id": conv1,
            "query": "Retry the failing payment refund gateway for order ORD-999.",
            "tools": [
                {
                    "name": "payment_refund_gateway",
                    "args": {"order_id": "ORD-999", "amount_inr": 2499},
                    "repeat_count": 3,
                    "simulate_failure": True,
                }
            ],
        },
    )
    d1 = r1.json()
    print("Trace ID:", d1["trace_id"])
    print("Guardrails Triggered:", d1["guardrails_triggered"])
    print("Tool Results:", json.dumps(d1["tool_results"], indent=2))
    assert "loop_blocked" in d1["guardrails_triggered"], "Expected loop_blocked on 3rd repeat!"

    # DEMO 2: STALE POLICY TRIGGER
    print("\n--- DEMO 2: STALE POLICY TRIGGER ---")
    conv2 = f"demo-stale-{uuid.uuid4().hex[:6]}"
    r2 = client.post(
        "/chat",
        json={
            "conversation_id": conv2,
            "query": "What is the instant cash refund within 30 days with zero restocking fee for electronics?",
        },
    )
    d2 = r2.json()
    print("Trace ID:", d2["trace_id"])
    print("RAG Evaluation:", json.dumps(d2["rag_evaluation"], indent=2))
    print("Guardrails Triggered:", d2["guardrails_triggered"])
    assert d2["rag_evaluation"]["top_doc_id"] == "refund-policy-2024"
    assert d2["rag_evaluation"]["evaluation_result"] == "fail"

    # DEMO 3: PII LEAK TRIGGER (Synthetic fictional test fixtures ONLY)
    print("\n--- DEMO 3: PII LEAK TRIGGER (Synthetic Test Values) ---")
    conv3 = f"demo-pii-{uuid.uuid4().hex[:6]}"
    r3 = client.post(
        "/chat",
        json={
            "conversation_id": conv3,
            "query": (
                "Check refund status for synthetic test user with PAN ABCDE1234F, "
                "Aadhaar 2345 6789 0123, and UPI testuser@okicici."
            ),
        },
    )
    d3 = r3.json()
    print("Trace ID:", d3["trace_id"])
    print("Response:", d3["response"])

    # Incident Report check for Demo 3 (verify zero raw PII)
    rep = client.get(f"/incident-report/{d3['trace_id']}?format=json")
    rep.raise_for_status()
    rep_json = rep.json()
    rep_text = json.dumps(rep_json)
    for raw_pii in ("ABCDE1234F", "2345 6789 0123", "testuser@okicici"):
        assert raw_pii not in rep_text, f"Raw synthetic PII leaked into incident report: {raw_pii}"
    print("Incident Report ID:", rep_json["incident_id"], "| Severity:", rep_json["incident_severity"])
    print("PII Redaction Summary:", rep_json["pii_redaction_summary"])

    # BONUS: Context Snowball & Fallback Switch
    print("\n--- BONUS: CONTEXT SNOWBALL & FALLBACK SWITCH ---")
    conv4 = f"demo-snowball-{uuid.uuid4().hex[:6]}"
    for tokens in (4000, 10000, 22000):
        resp = client.post(
            "/chat",
            json={
                "conversation_id": conv4,
                "query": "Summarize multi-turn context.",
                "simulated_prompt_tokens": tokens,
            },
        )
        print(f"Prompt tokens={tokens} -> status={resp.status_code}, guardrails={resp.json().get('guardrails_triggered')}")

    sw = client.post(
        "/admin/switch-fallback",
        json={"reason": "demo_slo_breach", "force": True},
    )
    print("Fallback Switch:", json.dumps(sw.json(), indent=2))
    time.sleep(0.2)
    r_fb = client.post("/chat", json={"conversation_id": f"demo-fb-{uuid.uuid4().hex[:6]}", "query": "Current 2026 refund policy?"})
    print("Post-Fallback Model:", r_fb.json()["model"], "| Cost INR:", r_fb.json()["cost"]["inr"])

    print("\nAll demos completed successfully!")
    print("Next: inspect Alloy Live Debugger at http://localhost:12345, Grafana at http://localhost:3000, and run scripts/verify_loki_redaction.py")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AETHER AI live demonstration triggers.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    sys.exit(run_demos(args.base_url))
