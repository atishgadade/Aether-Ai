"""Unit tests for RAG Stale-Policy Tripwire (refund-policy-2024 vs refund-policy-2026)."""

from __future__ import annotations

from app.config import Settings
from app.rag import VectorPolicyStore
from app.telemetry import TelemetryManager


def test_stale_policy_tripwire_fires_when_expired_doc_wins_high_similarity() -> None:
    cfg = Settings()
    tel = TelemetryManager(cfg)
    store = VectorPolicyStore()

    trace_id = "d" * 32
    res = store.retrieve_and_evaluate(
        query="What is the instant cash refund within 30 days with zero restocking fee for electronics?",
        telemetry=tel,
        trace_id=trace_id,
        conversation_id="conv-stale-test",
    )

    assert res.top_document.document.doc_id == "refund-policy-2024"
    assert res.top_document.document.status == "expired"
    assert res.top_document.similarity > 0.1
    assert res.stale_policy_detected is True
    assert res.evaluation_result == "fail"
    assert res.superseding_active_doc is not None
    assert res.superseding_active_doc.doc_id == "refund-policy-2026"

    stored = tel.trace_store.get(trace_id)
    assert stored is not None
    assert stored.rag_evaluations[0]["result"] == "fail"
    assert stored.rag_evaluations[0]["doc_version"] == "2024.1"


def test_active_policy_query_passes_evaluation() -> None:
    cfg = Settings()
    tel = TelemetryManager(cfg)
    store = VectorPolicyStore()

    res = store.retrieve_and_evaluate(
        query="What is the active 2026 refund policy 14 days store credit 5 percent restocking fee?",
        telemetry=tel,
        trace_id="e" * 32,
        conversation_id="conv-active-test",
    )

    assert res.top_document.document.doc_id == "refund-policy-2026"
    assert res.top_document.document.status == "active"
    assert res.stale_policy_detected is False
    assert res.evaluation_result == "pass"
