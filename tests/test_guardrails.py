"""Unit tests for Inline Loop Blocker, Session Budget Guardrail, Context Snowball, Cost Velocity, and ModelRouter."""

from __future__ import annotations

import pytest

from app.config import ModelRouter, Settings
from app.guardrails import GuardrailEngine
from app.telemetry import TelemetryManager


def _make_engine(**setting_overrides) -> tuple[Settings, TelemetryManager, GuardrailEngine, ModelRouter]:
    cfg = Settings(**setting_overrides)
    tel = TelemetryManager(cfg)
    eng = GuardrailEngine(cfg, tel)
    router = ModelRouter(cfg)
    return cfg, tel, eng, router


def test_inline_loop_blocker_allows_two_and_blocks_third() -> None:
    _, _, eng, _ = _make_engine(loop_max_repeats=2)
    conv = "conv-loop-1"
    args_a = {"order_id": "ORD-1", "amount": 500}
    args_b = {"amount": 500, "order_id": "ORD-1"}  # Different key order, identical normalized args

    r1 = eng.check_tool_loop_inline(conv, "refund_tool", args_a, trace_id="t" * 32)
    r2 = eng.check_tool_loop_inline(conv, "refund_tool", args_b, trace_id="t" * 32)
    r3 = eng.check_tool_loop_inline(conv, "refund_tool", args_a, trace_id="t" * 32)

    assert r1.allowed is True and r1.call_count == 1
    assert r2.allowed is True and r2.call_count == 2
    assert r3.allowed is False and r3.call_count == 3
    assert "Inline loop blocker stopped" in (r3.reason or "")

    # Different args on same tool are NOT blocked
    r_diff = eng.check_tool_loop_inline(conv, "refund_tool", {"order_id": "ORD-2"}, trace_id="t" * 32)
    assert r_diff.allowed is True


def test_session_budget_80_warn_and_100_hard_stop() -> None:
    _, _, eng, _ = _make_engine(session_max_tokens=1000, session_max_cost_inr=100.0)
    conv = "conv-budget-1"

    # 500 tokens (50%) -> no warning, allowed
    eng.record_budget_consumption(conv, tokens_used=500, cost_usd=0.01, cost_inr=1.0, trace_id="a" * 32)
    pre1 = eng.check_budget_preflight(conv, trace_id="a" * 32)
    assert pre1.allowed is True
    assert pre1.warning_triggered is False

    # +320 tokens -> 820 tokens (82%) -> 80% warning triggers wrap-up instruction
    eng.record_budget_consumption(conv, tokens_used=320, cost_usd=0.01, cost_inr=1.0, trace_id="a" * 32)
    pre2 = eng.check_budget_preflight(conv, trace_id="a" * 32)
    assert pre2.allowed is True
    assert pre2.warning_triggered is True
    assert "BUDGET GUARDRAIL NOTICE" in (pre2.wrap_up_instruction or "")

    # +200 tokens -> 1020 tokens (102%) -> hard stop on next preflight
    eng.record_budget_consumption(conv, tokens_used=200, cost_usd=0.01, cost_inr=1.0, trace_id="a" * 32)
    pre3 = eng.check_budget_preflight(conv, trace_id="a" * 32)
    assert pre3.allowed is False
    assert pre3.exceeded is True


def test_context_snowball_detects_growth_and_avoids_normal_false_positive() -> None:
    _, _, eng, _ = _make_engine(
        snowball_growth_ratio=1.8,
        snowball_min_delta_tokens=4000,
        snowball_consecutive_turns=2,
    )

    # Normal conversation variations should NOT alert
    conv_norm = "conv-normal"
    for tok in (200, 380, 520, 490, 750):
        res = eng.check_context_snowball_and_velocity(conv_norm, tok, trace_id="b" * 32)
        assert res.snowball_detected is False

    # Snowball sequence: 4,000 -> 10,000 -> 22,000 -> 38,000
    conv_snow = "conv-snow"
    s1 = eng.check_context_snowball_and_velocity(conv_snow, 4000, trace_id="c" * 32)
    s2 = eng.check_context_snowball_and_velocity(conv_snow, 10000, trace_id="c" * 32)
    s3 = eng.check_context_snowball_and_velocity(conv_snow, 22000, trace_id="c" * 32)
    assert s1.snowball_detected is False
    assert s2.snowball_detected is False
    assert s3.snowball_detected is True


def test_model_router_fallback_cooldown_health_and_custom_pricing() -> None:
    _, _, _, router = _make_engine(fallback_cooldown_seconds=60)

    # Primary pricing non-zero
    p_usd, p_inr = router.compute_cost("aether-gpt-4o-primary", 1000, 500)
    assert p_usd > 0 and p_inr > 0

    # Switch to fallback
    sw1 = router.switch_to_fallback(reason="latency_slo_breach")
    assert sw1["switched"] is True
    assert sw1["fallback_active"] is True
    assert sw1["active_model"] == "aether-llama-3-8b-fallback"

    # Duplicate switch suppressed
    sw2 = router.switch_to_fallback(reason="latency_slo_breach")
    assert sw2["switched"] is False
    assert sw2["status"] == "already_on_fallback"

    # Fallback pricing non-zero and cheaper than primary
    b_usd, b_inr = router.compute_cost("aether-llama-3-8b-fallback", 1000, 500)
    assert 0 < b_usd < p_usd
    assert 0 < b_inr < p_inr

    # Unhealthy external backup rejected safely
    bad = router.switch_to_fallback(
        reason="bad_backup",
        target_provider="openai_compatible",
        target_model="gpt-4o-mini",
        force=True,
    )
    assert bad["switched"] is False
    assert bad["status"] == "rejected_unhealthy_backup"
