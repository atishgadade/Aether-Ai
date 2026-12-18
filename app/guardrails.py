"""Inline AI Protection & Guardrails: Loop Blocker, Session Budget, Context Snowball & Cost Velocity."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.telemetry import TelemetryManager


def normalize_tool_args(args: dict[str, Any] | str | None) -> str:
    """Produce canonical normalized representation of tool arguments for loop matching."""
    if args is None:
        return "{}"
    if isinstance(args, str):
        stripped = " ".join(args.strip().split())
        try:
            parsed = json.loads(stripped)
            return json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        except Exception:
            return stripped
    return json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)


@dataclass
class SessionGuardrailState:
    """Per-conversation runtime state for loop counts, token/cost budget, and prompt growth."""

    conversation_id: str
    tool_call_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    total_tokens: int = 0
    total_cost_inr: float = 0.0
    total_cost_usd: float = 0.0
    warned_80: bool = False
    exceeded_100: bool = False
    prompt_history: list[int] = field(default_factory=list)
    cost_events: list[tuple[float, float]] = field(default_factory=list)  # (ts, cost_inr)
    consecutive_snowball_steps: int = 0
    snowball_alert_count: int = 0


@dataclass
class LoopCheckResult:
    allowed: bool
    call_count: int
    normalized_args: str
    reason: str | None = None


@dataclass
class BudgetCheckResult:
    allowed: bool
    utilization: float
    token_utilization: float
    cost_utilization: float
    warning_triggered: bool
    exceeded: bool
    wrap_up_instruction: str | None = None
    reason: str | None = None


@dataclass
class SnowballCheckResult:
    snowball_detected: bool
    velocity_alert: bool
    prompt_tokens: int
    growth_ratio: float
    delta_tokens: int
    cost_velocity_inr_per_min: float
    reason: str | None = None


class GuardrailEngine:
    """Enforces inline guardrails per gen_ai.conversation.id."""

    def __init__(self, settings: Settings, telemetry: TelemetryManager) -> None:
        self.settings = settings
        self.telemetry = telemetry
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionGuardrailState] = {}

    def _get_session(self, conversation_id: str) -> SessionGuardrailState:
        sess = self._sessions.get(conversation_id)
        if sess is None:
            sess = SessionGuardrailState(conversation_id=conversation_id)
            self._sessions[conversation_id] = sess
        return sess

    def get_session_snapshot(self, conversation_id: str) -> dict[str, Any]:
        with self._lock:
            sess = self._get_session(conversation_id)
            return {
                "conversation_id": conversation_id,
                "total_tokens": sess.total_tokens,
                "max_tokens": self.settings.session_max_tokens,
                "total_cost_inr": round(sess.total_cost_inr, 6),
                "max_cost_inr": self.settings.session_max_cost_inr,
                "warned_80": sess.warned_80,
                "exceeded_100": sess.exceeded_100,
                "prompt_history": list(sess.prompt_history),
                "tool_call_counts": {
                    f"{k[0]}({k[1]})": v for k, v in sess.tool_call_counts.items()
                },
            }

    def reset_session(self, conversation_id: str) -> None:
        with self._lock:
            self._sessions.pop(conversation_id, None)

    def check_tool_loop_inline(
        self,
        conversation_id: str,
        tool_name: str,
        args: dict[str, Any] | str | None,
        trace_id: str,
        span: Any | None = None,
    ) -> LoopCheckResult:
        """
        Inline Loop Blocker:
        Allows 1st and 2nd execution of (tool_name, normalized_args) per conversation_id.
        Blocks the 3rd+ duplicate execution BEFORE tool execution happens.
        """
        norm = normalize_tool_args(args)
        key = (tool_name, norm)
        with self._lock:
            sess = self._get_session(conversation_id)
            next_count = sess.tool_call_counts.get(key, 0) + 1
            sess.tool_call_counts[key] = next_count

        if next_count > self.settings.loop_max_repeats:
            reason = (
                f"Inline loop blocker stopped tool '{tool_name}' on attempt #{next_count} "
                f"with identical normalized args {norm} (max allowed={self.settings.loop_max_repeats})."
            )
            if span is not None:
                span.set_attribute("aether.loop_blocked", True)
                span.set_attribute("aether.loop_tool_name", tool_name)
                span.set_attribute("aether.loop_attempt", next_count)
                span.add_event(
                    "aether.guardrail.loop_blocked",
                    {
                        "aether.loop_blocked": True,
                        "tool_name": tool_name,
                        "attempt": next_count,
                    },
                )
            self.telemetry.inc_loop_blocked(tool_name, conversation_id, trace_id)
            rec = self.telemetry.trace_store.get_or_create(trace_id, conversation_id)
            rec.guardrail_events.append(
                {
                    "type": "loop_blocked",
                    "severity": "high",
                    "owasp_mapping": "OWASP Agentic / LLM06: Excessive Agency & Runaway Execution",
                    "tool_name": tool_name,
                    "normalized_args": norm,
                    "attempt": next_count,
                    "detail": reason,
                    "ts": time.time(),
                }
            )
            self.telemetry.emit_log(
                trace_id=trace_id,
                conversation_id=conversation_id,
                event_type="guardrail.loop_blocked",
                summary_message=reason,
                attributes={
                    "aether.loop_blocked": True,
                    "aether.tool.name": tool_name,
                    "aether.tool.args": norm,
                    "aether.guardrail.action": "blocked_inline",
                },
                level=logging.WARNING,
            )
            return LoopCheckResult(
                allowed=False, call_count=next_count, normalized_args=norm, reason=reason
            )

        if span is not None:
            span.set_attribute("aether.loop_blocked", False)
            span.set_attribute("aether.loop_attempt", next_count)
        return LoopCheckResult(allowed=True, call_count=next_count, normalized_args=norm)

    def check_budget_preflight(
        self,
        conversation_id: str,
        trace_id: str,
        estimated_additional_tokens: int = 0,
        span: Any | None = None,
    ) -> BudgetCheckResult:
        """Check 80% wrap-up and 100% hard-stop thresholds before running inference."""
        with self._lock:
            sess = self._get_session(conversation_id)
            projected_tokens = sess.total_tokens + max(0, estimated_additional_tokens)
            token_util = (
                sess.total_tokens / self.settings.session_max_tokens
                if self.settings.session_max_tokens > 0
                else 0.0
            )
            cost_util = (
                sess.total_cost_inr / self.settings.session_max_cost_inr
                if self.settings.session_max_cost_inr > 0
                else 0.0
            )
            util = max(token_util, cost_util)
            # Also check if projected tokens push an already-near-full session over 100% only when already >= 100%
            exceeded = util >= self.settings.budget_hard_ratio or sess.exceeded_100
            warned_now = False
            wrap_up_instruction: str | None = None

            if exceeded:
                sess.exceeded_100 = True
                reason = (
                    f"Session budget exceeded (utilization={util:.1%}, "
                    f"tokens={sess.total_tokens}/{self.settings.session_max_tokens}, "
                    f"cost=INR {sess.total_cost_inr:.4f}/{self.settings.session_max_cost_inr:.2f}). "
                    "Further AI inference blocked."
                )
            elif util >= self.settings.budget_warn_ratio or (
                self.settings.session_max_tokens > 0
                and (projected_tokens / self.settings.session_max_tokens) >= self.settings.budget_warn_ratio
                and sess.total_tokens > 0
            ):
                wrap_up_instruction = (
                    "BUDGET GUARDRAIL NOTICE (>=80% consumed): Summarize key findings concisely "
                    "and gracefully wrap up the conversation without unnecessary tool calls."
                )
                if not sess.warned_80:
                    sess.warned_80 = True
                    warned_now = True
                reason = (
                    f"Session budget reached 80% warning threshold (utilization={util:.1%}). "
                    "Injected wrap-up system instruction."
                )
            else:
                reason = None

        self.telemetry.record_budget_state(
            conversation_id=conversation_id,
            utilization=round(util, 4),
            warned=warned_now,
            blocked=exceeded,
            trace_id=trace_id,
        )

        if exceeded:
            if span is not None:
                span.set_attribute("aether.budget_exceeded", True)
                span.set_attribute("aether.budget_utilization", round(util, 4))
                span.add_event("aether.guardrail.budget_exceeded", {"utilization": round(util, 4)})
            rec = self.telemetry.trace_store.get_or_create(trace_id, conversation_id)
            rec.guardrail_events.append(
                {
                    "type": "budget_exceeded",
                    "severity": "critical",
                    "owasp_mapping": "OWASP LLM10: Uncontrolled Consumption",
                    "utilization": round(util, 4),
                    "detail": reason,
                    "ts": time.time(),
                }
            )
            self.telemetry.emit_log(
                trace_id=trace_id,
                conversation_id=conversation_id,
                event_type="guardrail.budget_exceeded",
                summary_message=reason or "Session budget exceeded",
                attributes={
                    "aether.budget_exceeded": True,
                    "aether.budget_utilization": round(util, 4),
                    "aether.guardrail.action": "hard_stop",
                },
                level=logging.ERROR,
            )
        elif wrap_up_instruction is not None:
            if span is not None:
                span.set_attribute("aether.budget_warning", True)
                span.set_attribute("aether.budget_utilization", round(util, 4))
                span.add_event("aether.guardrail.budget_warning_80", {"utilization": round(util, 4)})
            if warned_now:
                rec = self.telemetry.trace_store.get_or_create(trace_id, conversation_id)
                rec.guardrail_events.append(
                    {
                        "type": "budget_warning_80",
                        "severity": "medium",
                        "owasp_mapping": "OWASP LLM10: Uncontrolled Consumption",
                        "utilization": round(util, 4),
                        "detail": reason,
                        "ts": time.time(),
                    }
                )
                self.telemetry.emit_log(
                    trace_id=trace_id,
                    conversation_id=conversation_id,
                    event_type="guardrail.budget_warning_80",
                    summary_message=reason or "Session budget 80% warning",
                    attributes={
                        "aether.budget_warning": True,
                        "aether.budget_utilization": round(util, 4),
                        "aether.guardrail.action": "inject_wrap_up_prompt",
                    },
                    level=logging.WARNING,
                )

        return BudgetCheckResult(
            allowed=not exceeded,
            utilization=round(util, 4),
            token_utilization=round(token_util, 4),
            cost_utilization=round(cost_util, 4),
            warning_triggered=wrap_up_instruction is not None,
            exceeded=exceeded,
            wrap_up_instruction=wrap_up_instruction,
            reason=reason,
        )

    def record_budget_consumption(
        self,
        conversation_id: str,
        tokens_used: int,
        cost_usd: float,
        cost_inr: float,
        trace_id: str,
        span: Any | None = None,
    ) -> BudgetCheckResult:
        """Update cumulative token/cost counters after inference and check post-turn thresholds."""
        with self._lock:
            sess = self._get_session(conversation_id)
            sess.total_tokens += max(0, tokens_used)
            sess.total_cost_usd += max(0.0, cost_usd)
            sess.total_cost_inr += max(0.0, cost_inr)
            sess.cost_events.append((time.time(), max(0.0, cost_inr)))
            token_util = (
                sess.total_tokens / self.settings.session_max_tokens
                if self.settings.session_max_tokens > 0
                else 0.0
            )
            cost_util = (
                sess.total_cost_inr / self.settings.session_max_cost_inr
                if self.settings.session_max_cost_inr > 0
                else 0.0
            )
            util = max(token_util, cost_util)
            exceeded_now = False
            warned_now = False

            if util >= self.settings.budget_hard_ratio and not sess.exceeded_100:
                sess.exceeded_100 = True
                exceeded_now = True
            elif util >= self.settings.budget_warn_ratio and not sess.warned_80:
                sess.warned_80 = True
                warned_now = True

        self.telemetry.record_budget_state(
            conversation_id=conversation_id,
            utilization=round(util, 4),
            warned=warned_now,
            blocked=exceeded_now,
            trace_id=trace_id,
        )
        if warned_now:
            msg = f"Post-turn session budget crossed 80% threshold (utilization={util:.1%})."
            if span is not None:
                span.set_attribute("aether.budget_warning", True)
            self.telemetry.trace_store.get_or_create(trace_id, conversation_id).guardrail_events.append(
                {
                    "type": "budget_warning_80",
                    "severity": "medium",
                    "owasp_mapping": "OWASP LLM10: Uncontrolled Consumption",
                    "utilization": round(util, 4),
                    "detail": msg,
                    "ts": time.time(),
                }
            )
            self.telemetry.emit_log(
                trace_id=trace_id,
                conversation_id=conversation_id,
                event_type="guardrail.budget_warning_80",
                summary_message=msg,
                attributes={"aether.budget_warning": True, "aether.budget_utilization": round(util, 4)},
                level=logging.WARNING,
            )
        if exceeded_now:
            msg = f"Post-turn session budget reached 100% cap (utilization={util:.1%}); next turn will be blocked."
            if span is not None:
                span.set_attribute("aether.budget_exceeded", True)
            self.telemetry.trace_store.get_or_create(trace_id, conversation_id).guardrail_events.append(
                {
                    "type": "budget_exceeded",
                    "severity": "high",
                    "owasp_mapping": "OWASP LLM10: Uncontrolled Consumption",
                    "utilization": round(util, 4),
                    "detail": msg,
                    "ts": time.time(),
                }
            )
            self.telemetry.emit_log(
                trace_id=trace_id,
                conversation_id=conversation_id,
                event_type="guardrail.budget_exceeded",
                summary_message=msg,
                attributes={"aether.budget_exceeded": True, "aether.budget_utilization": round(util, 4)},
                level=logging.WARNING,
            )

        return BudgetCheckResult(
            allowed=not sess.exceeded_100,
            utilization=round(util, 4),
            token_utilization=round(token_util, 4),
            cost_utilization=round(cost_util, 4),
            warning_triggered=sess.warned_80,
            exceeded=sess.exceeded_100,
        )

    def check_context_snowball_and_velocity(
        self,
        conversation_id: str,
        prompt_tokens: int,
        trace_id: str,
        span: Any | None = None,
    ) -> SnowballCheckResult:
        """
        Detect abnormal multi-turn context growth (e.g., 4k -> 10k -> 22k -> 38k)
        and sudden cost velocity spikes relative to configured baseline.
        Avoids false positives on small normal prompt variations.
        """
        now = time.time()
        with self._lock:
            sess = self._get_session(conversation_id)
            prev = sess.prompt_history[-1] if sess.prompt_history else None
            sess.prompt_history.append(prompt_tokens)

            ratio = (prompt_tokens / prev) if (prev and prev > 0) else 1.0
            delta = (prompt_tokens - prev) if prev is not None else 0

            is_abnormal_step = (
                prev is not None
                and ratio >= self.settings.snowball_growth_ratio
                and delta >= self.settings.snowball_min_delta_tokens
            )
            # Also catch dramatic single-turn explosion (>= 2.8x and >= 2.5 * min_delta)
            is_extreme_jump = (
                prev is not None
                and ratio >= 2.8
                and delta >= (self.settings.snowball_min_delta_tokens * 2.5)
            )
            if is_abnormal_step:
                sess.consecutive_snowball_steps += 1
            else:
                # Reset streak only if tokens did not keep growing significantly
                if prev is None or delta <= 0 or ratio < 1.3:
                    sess.consecutive_snowball_steps = 0

            snowball_detected = (
                sess.consecutive_snowball_steps >= self.settings.snowball_consecutive_turns
                or is_extreme_jump
            )
            if snowball_detected:
                sess.snowball_alert_count += 1

            # Sliding 60s window cost velocity (INR/min)
            window_start = now - 60.0
            recent_events = [(t, c) for (t, c) in sess.cost_events if t >= window_start]
            sess.cost_events = recent_events
            window_cost = sum(c for _, c in recent_events)
            velocity_threshold = (
                self.settings.baseline_cost_per_min_inr * self.settings.cost_velocity_multiplier
            )
            velocity_inr_per_min = round(window_cost, 4)
            velocity_alert = len(recent_events) >= 2 and velocity_inr_per_min > velocity_threshold

        reasons: list[str] = []
        if snowball_detected:
            reasons.append(
                f"Context snowball detected: prompt grew to {prompt_tokens} tokens "
                f"(+{delta} tokens, {ratio:.2f}x vs previous turn)"
            )
        if velocity_alert:
            reasons.append(
                f"Cost velocity spike: INR {velocity_inr_per_min:.2f}/min exceeds "
                f"{self.settings.cost_velocity_multiplier:.1f}x baseline "
                f"(INR {self.settings.baseline_cost_per_min_inr:.2f}/min)"
            )
        reason_str = "; ".join(reasons) if reasons else None

        self.telemetry.record_snowball_and_velocity(
            conversation_id=conversation_id,
            prompt_tokens=prompt_tokens,
            snowball_triggered=snowball_detected,
            velocity_inr_per_min=velocity_inr_per_min,
            velocity_triggered=velocity_alert,
            trace_id=trace_id,
        )

        if snowball_detected:
            if span is not None:
                span.set_attribute("aether.snowball_detected", True)
                span.set_attribute("aether.context.growth_ratio", round(ratio, 2))
                span.set_attribute("aether.context.delta_tokens", delta)
            self.telemetry.trace_store.get_or_create(trace_id, conversation_id).guardrail_events.append(
                {
                    "type": "context_snowball",
                    "severity": "high",
                    "owasp_mapping": "OWASP LLM10: Uncontrolled Consumption",
                    "prompt_tokens": prompt_tokens,
                    "delta_tokens": delta,
                    "growth_ratio": round(ratio, 2),
                    "detail": reason_str,
                    "ts": now,
                }
            )
            self.telemetry.emit_log(
                trace_id=trace_id,
                conversation_id=conversation_id,
                event_type="guardrail.context_snowball",
                summary_message=reason_str or "Context snowball detected",
                attributes={
                    "aether.snowball_detected": True,
                    "aether.context.prompt_tokens": prompt_tokens,
                    "aether.context.delta_tokens": delta,
                },
                level=logging.WARNING,
            )

        if velocity_alert:
            if span is not None:
                span.set_attribute("aether.cost_velocity_alert", True)
                span.set_attribute("aether.cost_velocity_inr_per_min", velocity_inr_per_min)
            self.telemetry.trace_store.get_or_create(trace_id, conversation_id).guardrail_events.append(
                {
                    "type": "cost_velocity_spike",
                    "severity": "high",
                    "owasp_mapping": "OWASP LLM10: Uncontrolled Consumption",
                    "velocity_inr_per_min": velocity_inr_per_min,
                    "detail": reason_str,
                    "ts": now,
                }
            )
            self.telemetry.emit_log(
                trace_id=trace_id,
                conversation_id=conversation_id,
                event_type="guardrail.cost_velocity_spike",
                summary_message=reason_str or "Cost velocity spike",
                attributes={
                    "aether.cost_velocity_alert": True,
                    "aether.cost_velocity_inr_per_min": velocity_inr_per_min,
                },
                level=logging.WARNING,
            )

        return SnowballCheckResult(
            snowball_detected=snowball_detected,
            velocity_alert=velocity_alert,
            prompt_tokens=prompt_tokens,
            growth_ratio=round(ratio, 2),
            delta_tokens=delta,
            cost_velocity_inr_per_min=velocity_inr_per_min,
            reason=reason_str,
        )
