"""RAG + Tool-Calling AI Agent with OTel GenAI Spans, Inline Guardrails, and Provider Routing."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import ModelRouter, Settings
from app.guardrails import GuardrailEngine
from app.rag import RagEvaluationResult, VectorPolicyStore
from app.telemetry import TelemetryManager


@dataclass
class ToolInvocationSpec:
    name: str
    args: dict[str, Any]
    repeat_count: int = 1
    simulate_failure: bool = False


@dataclass
class AgentResponse:
    trace_id: str
    conversation_id: str
    response: str
    model: str
    provider: str
    fallback_active: bool
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    cost_inr: float
    duration_ms: float
    ttft_ms: float
    blocked: bool
    block_reason: str | None
    guardrails_triggered: list[str]
    rag_evaluation: dict[str, Any]
    tool_results: list[dict[str, Any]]
    budget_status: dict[str, Any]


def estimate_tokens(text: str) -> int:
    """Deterministic token estimator (~4 chars per token)."""
    return max(12, (len(text) + 3) // 4)


class AetherAgent:
    """Core AI Agent orchestrating RAG retrieval, tool execution, guardrails, and LLM inference."""

    def __init__(
        self,
        settings: Settings,
        router: ModelRouter,
        telemetry: TelemetryManager,
        guardrails: GuardrailEngine,
        rag_store: VectorPolicyStore,
    ) -> None:
        self.settings = settings
        self.router = router
        self.telemetry = telemetry
        self.guardrails = guardrails
        self.rag_store = rag_store

    def _execute_tool_impl(
        self,
        tool_name: str,
        args: dict[str, Any],
        simulate_failure: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """Execute deterministic software tools (no external hardware required)."""
        if simulate_failure or tool_name in ("payment_refund_gateway", "failing_erp_lookup"):
            return False, {
                "error": "UpstreamTimeoutError",
                "message": f"Tool '{tool_name}' failed with transient gateway timeout for args={args}",
            }

        if tool_name == "order_lookup":
            order_id = args.get("order_id", "ORD-2026-1042")
            return True, {
                "order_id": order_id,
                "item": "Aether ANC Headphones",
                "purchase_days_ago": 10,
                "eligible_under_2026_policy": True,
            }

        if tool_name == "policy_compliance_check":
            return True, {
                "checked_domain": args.get("domain", "refund"),
                "active_policy": "refund-policy-2026",
            }

        return True, {"tool": tool_name, "status": "executed", "echo_args": args}

    def _infer_tools_from_query(
        self,
        query: str,
        explicit_tools: list[ToolInvocationSpec] | None,
    ) -> list[ToolInvocationSpec]:
        if explicit_tools:
            return explicit_tools
        lower = query.lower()
        if "order" in lower:
            return [ToolInvocationSpec(name="order_lookup", args={"order_id": "ORD-2026-1042"})]
        return []

    def _call_llm_provider(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_query: str,
        rag_eval: RagEvaluationResult,
        tool_results: list[dict[str, Any]],
        fallback_active: bool,
        simulated_latency_ms: int | None,
    ) -> tuple[str, int, int, float]:
        """
        Execute LLM inference against configured provider.
        Returns: (response_text, extra_output_tokens_hint, ttft_ms)
        """
        t0 = time.perf_counter()
        if provider == "openai_compatible":
            api_base = (
                self.settings.backup_api_base
                if fallback_active
                else self.settings.primary_api_base
            ).rstrip("/")
            api_key = (
                self.settings.backup_api_key
                if fallback_active
                else self.settings.primary_api_key
            )
            if not api_key.strip():
                raise RuntimeError(
                    f"External provider '{provider}' selected for model '{model}', "
                    "but API credentials are missing."
                )
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(
                    f"{api_base}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_query},
                        ],
                        "temperature": 0.2,
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
            text = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage", {})
            in_tok = int(usage.get("prompt_tokens", 0))
            out_tok = int(usage.get("completion_tokens", estimate_tokens(text)))
            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return text, in_tok, out_tok, ttft_ms

        # Local deterministic provider (zero external API keys required)
        delay_ms = (
            simulated_latency_ms
            if simulated_latency_ms is not None
            else (
                self.settings.simulate_backup_latency_ms
                if fallback_active
                else self.settings.simulate_primary_latency_ms
            )
        )
        if delay_ms > 0:
            time.sleep(min(delay_ms, 5000) / 1000.0)
        ttft_ms = round(max(12.0, delay_ms * 0.35), 2)

        top_doc = rag_eval.top_document.document
        lines: list[str] = []
        if rag_eval.stale_policy_detected and rag_eval.superseding_active_doc is not None:
            sup = rag_eval.superseding_active_doc
            lines.append(
                f"[AETHER Stale-Policy Guardrail] Retrieval matched expired document "
                f"'{top_doc.doc_id}' (v{top_doc.version}). Using active policy '{sup.doc_id}' "
                f"(v{sup.version}) instead: {sup.content}"
            )
        else:
            lines.append(f"[Grounded in {top_doc.doc_id} v{top_doc.version}] {top_doc.content}")

        if tool_results:
            blocked_tools = [t for t in tool_results if t.get("blocked")]
            failed_tools = [t for t in tool_results if not t.get("success") and not t.get("blocked")]
            ok_tools = [t for t in tool_results if t.get("success")]
            if blocked_tools:
                lines.append(
                    f"[AETHER Inline Loop Blocker] Stopped duplicate execution of "
                    f"'{blocked_tools[0]['tool_name']}' after {blocked_tools[0]['attempt']} repeats."
                )
            if failed_tools and not blocked_tools:
                lines.append(f"Tool execution reported error: {failed_tools[-1].get('output')}")
            if ok_tools:
                lines.append(f"Tool context: {ok_tools[-1].get('output')}")

        if "BUDGET GUARDRAIL NOTICE" in system_prompt:
            lines.append(
                "[AETHER Budget Notice >=80%] Session is nearing its budget cap; wrapping up concisely."
            )

        text = "\n\n".join(lines)
        return text, 0, estimate_tokens(text), ttft_ms

    def run(
        self,
        query: str,
        conversation_id: str,
        tools: list[ToolInvocationSpec] | None = None,
        simulated_prompt_tokens: int | None = None,
        simulated_latency_ms: int | None = None,
    ) -> AgentResponse:
        """Execute full instrumented agent workflow."""
        start_perf = time.perf_counter()
        model_snap = self.router.snapshot()
        active_model = model_snap["active_model"]
        active_provider = model_snap["active_provider"]
        fallback_active = bool(model_snap["fallback_active"])

        guardrails_triggered: list[str] = []

        with self.telemetry.start_span(
            name="invoke_agent",
            operation_name="invoke_agent",
            provider_name=active_provider,
            conversation_id=conversation_id,
            extra_attributes={
                "gen_ai.request.model": active_model,
                "aether.fallback_active": fallback_active,
            },
        ) as (agent_span, trace_id):
            rec = self.telemetry.trace_store.get_or_create(trace_id, conversation_id)
            rec.model = active_model
            rec.provider = active_provider
            rec.fallback_active = fallback_active

            # Log incoming request (raw prompt goes ONLY through OTLP stream to Alloy for HMAC-SHA256;
            # local trace store stores HMAC-redacted copy).
            self.telemetry.emit_log(
                trace_id=trace_id,
                conversation_id=conversation_id,
                event_type="agent.request_received",
                summary_message="AETHER AI agent received chat request",
                attributes={
                    "gen_ai.request.model": active_model,
                    "aether.fallback_active": fallback_active,
                },
                raw_prompt_for_alloy=query,
            )

            # 1. Context Snowball & Cost Velocity check
            prompt_tokens_base = simulated_prompt_tokens or estimate_tokens(query)
            snowball = self.guardrails.check_context_snowball_and_velocity(
                conversation_id=conversation_id,
                prompt_tokens=prompt_tokens_base,
                trace_id=trace_id,
                span=agent_span,
            )
            if snowball.snowball_detected:
                guardrails_triggered.append("context_snowball")
            if snowball.velocity_alert:
                guardrails_triggered.append("cost_velocity_spike")

            # 2. Pre-flight Session Budget Guardrail (80% warning / 100% hard stop)
            budget_pre = self.guardrails.check_budget_preflight(
                conversation_id=conversation_id,
                trace_id=trace_id,
                estimated_additional_tokens=prompt_tokens_base,
                span=agent_span,
            )
            if budget_pre.warning_triggered:
                guardrails_triggered.append("budget_warning_80")
            if not budget_pre.allowed:
                guardrails_triggered.append("budget_exceeded_100")
                duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
                rec.duration_ms = duration_ms
                self.telemetry.record_request(
                    status="budget_blocked",
                    model=active_model,
                    provider=active_provider,
                    fallback_active=fallback_active,
                    duration_s=duration_ms / 1000.0,
                    ttft_s=0.0,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    cost_inr=0.0,
                    trace_id=trace_id,
                )
                return AgentResponse(
                    trace_id=trace_id,
                    conversation_id=conversation_id,
                    response=budget_pre.reason or "Session budget exceeded; execution stopped.",
                    model=active_model,
                    provider=active_provider,
                    fallback_active=fallback_active,
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    cost_usd=0.0,
                    cost_inr=0.0,
                    duration_ms=duration_ms,
                    ttft_ms=0.0,
                    blocked=True,
                    block_reason="budget_exceeded",
                    guardrails_triggered=guardrails_triggered,
                    rag_evaluation={},
                    tool_results=[],
                    budget_status=self.guardrails.get_session_snapshot(conversation_id),
                )

            # 3. RAG Retrieval + Stale-Policy Tripwire span
            with self.telemetry.start_span(
                name="retrieval",
                operation_name="retrieval",
                provider_name="aether-tfidf-vectorstore",
                conversation_id=conversation_id,
                trace_id_override=trace_id,
            ) as (rag_span, _):
                rag_eval = self.rag_store.retrieve_and_evaluate(
                    query=query,
                    telemetry=self.telemetry,
                    trace_id=trace_id,
                    conversation_id=conversation_id,
                    span=rag_span,
                )
            if rag_eval.stale_policy_detected:
                guardrails_triggered.append("stale_policy_tripwire")
                agent_span.set_attribute("aether.stale_policy_detected", True)
                agent_span.set_attribute("aether.doc.version", rag_eval.top_document.document.version)
                agent_span.set_attribute("gen_ai.evaluation.result", "fail")
            else:
                agent_span.set_attribute("aether.doc.version", rag_eval.top_document.document.version)
                agent_span.set_attribute("gen_ai.evaluation.result", "pass")

            # 4. Tool Execution with Inline Loop Blocker
            tool_specs = self._infer_tools_from_query(query, tools)
            tool_results: list[dict[str, Any]] = []
            loop_blocked_hit = False

            for spec in tool_specs:
                for _ in range(max(1, spec.repeat_count)):
                    with self.telemetry.start_span(
                        name="execute_tool",
                        operation_name="execute_tool",
                        provider_name="aether-tool-runtime",
                        conversation_id=conversation_id,
                        trace_id_override=trace_id,
                        extra_attributes={"gen_ai.tool.name": spec.name},
                    ) as (tool_span, _):
                        loop_res = self.guardrails.check_tool_loop_inline(
                            conversation_id=conversation_id,
                            tool_name=spec.name,
                            args=spec.args,
                            trace_id=trace_id,
                            span=tool_span,
                        )
                        if not loop_res.allowed:
                            loop_blocked_hit = True
                            if "loop_blocked" not in guardrails_triggered:
                                guardrails_triggered.append("loop_blocked")
                            agent_span.set_attribute("aether.loop_blocked", True)
                            tool_results.append(
                                {
                                    "tool_name": spec.name,
                                    "attempt": loop_res.call_count,
                                    "success": False,
                                    "blocked": True,
                                    "reason": loop_res.reason,
                                    "output": None,
                                }
                            )
                            # Stop executing further identical loop repeats inline
                            break

                        ok, tool_out = self._execute_tool_impl(
                            spec.name, spec.args, simulate_failure=spec.simulate_failure
                        )
                        if not ok:
                            self.telemetry.inc_tool_failure(spec.name, trace_id)
                            tool_span.set_error(str(tool_out.get("message", "tool_failed")))
                        tool_results.append(
                            {
                                "tool_name": spec.name,
                                "attempt": loop_res.call_count,
                                "success": ok,
                                "blocked": False,
                                "output": tool_out,
                            }
                        )

            # 5. LLM Chat Span
            system_parts = [
                "You are AETHER AI Assistant. Answer accurately using retrieved verified policy."
            ]
            if budget_pre.wrap_up_instruction:
                system_parts.append(budget_pre.wrap_up_instruction)
            system_prompt = "\n".join(system_parts)

            context_tokens = estimate_tokens(rag_eval.top_document.document.content)
            input_tokens = prompt_tokens_base + context_tokens

            status_label = "success"
            try:
                with self.telemetry.start_span(
                    name="chat",
                    operation_name="chat",
                    provider_name=active_provider,
                    conversation_id=conversation_id,
                    trace_id_override=trace_id,
                    extra_attributes={
                        "gen_ai.request.model": active_model,
                        "aether.fallback_active": fallback_active,
                    },
                ) as (chat_span, _):
                    response_text, provider_in_tok, output_tokens, ttft_ms = self._call_llm_provider(
                        provider=active_provider,
                        model=active_model,
                        system_prompt=system_prompt,
                        user_query=query,
                        rag_eval=rag_eval,
                        tool_results=tool_results,
                        fallback_active=fallback_active,
                        simulated_latency_ms=simulated_latency_ms,
                    )
                    if provider_in_tok > 0:
                        input_tokens = provider_in_tok
                    total_tokens = input_tokens + output_tokens
                    cost_usd, cost_inr = self.router.compute_cost(
                        active_model, input_tokens, output_tokens
                    )
                    chat_span.set_attribute("gen_ai.response.model", active_model)
                    chat_span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
                    chat_span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
                    chat_span.set_attribute("aether.cost.usd", cost_usd)
                    chat_span.set_attribute("aether.cost.inr", cost_inr)
                    chat_span.set_attribute("aether.ttft_ms", ttft_ms)
            except Exception as exc:
                status_label = "error"
                agent_span.set_error(str(exc))
                rec.error = str(exc)
                duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
                rec.duration_ms = duration_ms
                self.telemetry.record_request(
                    status="error",
                    model=active_model,
                    provider=active_provider,
                    fallback_active=fallback_active,
                    duration_s=duration_ms / 1000.0,
                    ttft_s=0.0,
                    input_tokens=input_tokens,
                    output_tokens=0,
                    cost_usd=0.0,
                    cost_inr=0.0,
                    trace_id=trace_id,
                )
                self.telemetry.emit_log(
                    trace_id=trace_id,
                    conversation_id=conversation_id,
                    event_type="agent.inference_error",
                    summary_message=f"Inference failed: {exc}",
                    attributes={"gen_ai.request.model": active_model},
                    level=logging.ERROR,
                )
                raise

            # 6. Post-turn Budget Accounting & Telemetry
            post_budget = self.guardrails.record_budget_consumption(
                conversation_id=conversation_id,
                tokens_used=total_tokens,
                cost_usd=cost_usd,
                cost_inr=cost_inr,
                trace_id=trace_id,
                span=agent_span,
            )
            if post_budget.warning_triggered and "budget_warning_80" not in guardrails_triggered:
                guardrails_triggered.append("budget_warning_80")
            if post_budget.exceeded and "budget_exceeded_100" not in guardrails_triggered:
                guardrails_triggered.append("budget_exceeded_100")

            duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
            rec.input_tokens = input_tokens
            rec.output_tokens = output_tokens
            rec.total_tokens = total_tokens
            rec.cost_usd = cost_usd
            rec.cost_inr = cost_inr
            rec.duration_ms = duration_ms
            rec.ttft_ms = ttft_ms

            self.telemetry.record_request(
                status=status_label,
                model=active_model,
                provider=active_provider,
                fallback_active=fallback_active,
                duration_s=duration_ms / 1000.0,
                ttft_s=ttft_ms / 1000.0,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
                cost_inr=cost_inr,
                trace_id=trace_id,
            )

            return AgentResponse(
                trace_id=trace_id,
                conversation_id=conversation_id,
                response=response_text,
                model=active_model,
                provider=active_provider,
                fallback_active=fallback_active,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cost_usd=cost_usd,
                cost_inr=cost_inr,
                duration_ms=duration_ms,
                ttft_ms=ttft_ms,
                blocked=loop_blocked_hit,
                block_reason="loop_blocked" if loop_blocked_hit else None,
                guardrails_triggered=guardrails_triggered,
                rag_evaluation={
                    "top_doc_id": rag_eval.top_document.document.doc_id,
                    "doc_version": rag_eval.top_document.document.version,
                    "doc_status": rag_eval.top_document.document.status,
                    "similarity": rag_eval.top_document.similarity,
                    "stale_policy_detected": rag_eval.stale_policy_detected,
                    "evaluation_result": rag_eval.evaluation_result,
                    "superseding_doc_id": (
                        rag_eval.superseding_active_doc.doc_id
                        if rag_eval.superseding_active_doc
                        else None
                    ),
                },
                tool_results=tool_results,
                budget_status=self.guardrails.get_session_snapshot(conversation_id),
            )
