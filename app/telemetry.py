"""OpenTelemetry, OpenLIT, Prometheus (with OpenMetrics Exemplars), and OTLP Logging."""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from app.config import Settings

try:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    OTEL_TRACE_AVAILABLE = True
except Exception:  # pragma: no cover - fallback for lightweight local environments
    OTEL_TRACE_AVAILABLE = False
    trace = None  # type: ignore

try:
    from opentelemetry.logs import SeverityNumber, set_logger_provider
    from opentelemetry.exporter.otlp.proto.grpc.log_exporter import OTLPLogExporter
    from opentelemetry.sdk.logs import LoggerProvider
    from opentelemetry.sdk.logs.export import BatchLogRecordProcessor

    OTEL_LOGS_AVAILABLE = True
except Exception:  # pragma: no cover
    try:
        from opentelemetry._logs import SeverityNumber, set_logger_provider
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

        OTEL_LOGS_AVAILABLE = True
    except Exception:
        OTEL_LOGS_AVAILABLE = False

try:
    import openlit

    OPENLIT_AVAILABLE = True
except Exception:  # pragma: no cover
    OPENLIT_AVAILABLE = False

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, CollectorRegistry, generate_latest
    from prometheus_client.openmetrics.exposition import (
        CONTENT_TYPE_LATEST as OPENMETRICS_CONTENT_TYPE,
        generate_latest as generate_openmetrics_latest,
    )

    PROM_AVAILABLE = True
except Exception:  # pragma: no cover
    PROM_AVAILABLE = False


# RE2-compatible Indian PII patterns (kept aligned with alloy/config.alloy)
PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
AADHAAR_RE = re.compile(r"\b[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}\b")
UPI_RE = re.compile(
    r"\b[a-zA-Z0-9._-]{2,}@(?:upi|ybl|okicici|okaxis|oksbi|okhdfcbank|paytm|ibl|axl|apl|sbi|icici|hdfc|axisbank|kotak|barodampay|airtel|jio|freecharge|mobikwik|pingpay|waaxis|wahdfcbank|waicici|wasbi)\b",
    re.IGNORECASE,
)


def hmac_redact_text(text: str, secret: str) -> tuple[str, dict[str, int]]:
    """Deterministically HMAC-SHA256 hash Indian PAN, Aadhaar, and UPI IDs in text."""
    counts = {"pan": 0, "aadhaar": 0, "upi": 0}
    key = secret.encode("utf-8")

    def _hash_match(category: str, match: re.Match[str]) -> str:
        counts[category] += 1
        digest = hmac.new(key, match.group(0).encode("utf-8"), hashlib.sha256).hexdigest()
        return f"hmac-sha256:{digest}"

    redacted = PAN_RE.sub(lambda m: _hash_match("pan", m), text)
    redacted = AADHAAR_RE.sub(lambda m: _hash_match("aadhaar", m), redacted)
    redacted = UPI_RE.sub(lambda m: _hash_match("upi", m), redacted)
    return redacted, counts


@dataclass
class SpanRecord:
    """In-memory mirror of an emitted span for fast incident report generation."""

    name: str
    span_id: str
    parent_span_id: str | None
    start_time: float
    end_time: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "OK"


@dataclass
class TraceIncidentRecord:
    """Complete local audit trail for a single trace_id."""

    trace_id: str
    conversation_id: str
    timestamp: float
    model: str = ""
    provider: str = ""
    fallback_active: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    duration_ms: float = 0.0
    ttft_ms: float = 0.0
    guardrail_events: list[dict[str, Any]] = field(default_factory=list)
    rag_evaluations: list[dict[str, Any]] = field(default_factory=list)
    spans: list[SpanRecord] = field(default_factory=list)
    redacted_logs: list[dict[str, Any]] = field(default_factory=list)
    pii_redaction_counts: dict[str, int] = field(default_factory=lambda: {"pan": 0, "aadhaar": 0, "upi": 0})
    error: str | None = None


class IncidentTraceStore:
    """Thread-safe bounded store of recent traces for /incident-report/{trace_id}."""

    def __init__(self, max_entries: int = 500) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, TraceIncidentRecord] = {}
        self._order: deque[str] = deque(maxlen=max_entries)

    def get_or_create(self, trace_id: str, conversation_id: str = "unknown") -> TraceIncidentRecord:
        with self._lock:
            rec = self._records.get(trace_id)
            if rec is None:
                if len(self._order) == self._order.maxlen:
                    oldest = self._order.popleft()
                    self._records.pop(oldest, None)
                rec = TraceIncidentRecord(
                    trace_id=trace_id,
                    conversation_id=conversation_id,
                    timestamp=time.time(),
                )
                self._records[trace_id] = rec
                self._order.append(trace_id)
            return rec

    def get(self, trace_id: str) -> TraceIncidentRecord | None:
        with self._lock:
            return self._records.get(trace_id)

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            ids = list(reversed(self._order))[:limit]
            out = []
            for tid in ids:
                rec = self._records[tid]
                out.append(
                    {
                        "trace_id": rec.trace_id,
                        "conversation_id": rec.conversation_id,
                        "timestamp": rec.timestamp,
                        "model": rec.model,
                        "total_tokens": rec.total_tokens,
                        "cost_inr": rec.cost_inr,
                        "duration_ms": rec.duration_ms,
                        "guardrail_events": len(rec.guardrail_events),
                        "rag_failures": sum(1 for r in rec.rag_evaluations if r.get("result") == "fail"),
                    }
                )
            return out


class FallbackMetricStore:
    """Minimal pure-Python Prometheus exposition fallback when prometheus_client is absent."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._hist_sum: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._hist_count: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}

    def inc_counter(self, name: str, labels: dict[str, str], amount: float = 1.0) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + amount

    def set_gauge(self, name: str, labels: dict[str, str], value: float) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._gauges[key] = value

    def observe_hist(self, name: str, labels: dict[str, str], value: float) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._hist_sum[key] = self._hist_sum.get(key, 0.0) + value
            self._hist_count[key] = self._hist_count.get(key, 0) + 1

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for (name, lbls), val in sorted(self._counters.items()):
                lstr = ",".join(f'{k}="{v}"' for k, v in lbls)
                lines.append(f"{name}{{{lstr}}} {val}" if lstr else f"{name} {val}")
            for (name, lbls), val in sorted(self._gauges.items()):
                lstr = ",".join(f'{k}="{v}"' for k, v in lbls)
                lines.append(f"{name}{{{lstr}}} {val}" if lstr else f"{name} {val}")
            for (name, lbls), total in sorted(self._hist_sum.items()):
                cnt = self._hist_count[(name, lbls)]
                lstr = ",".join(f'{k}="{v}"' for k, v in lbls)
                lines.append(f"{name}_sum{{{lstr}}} {total}" if lstr else f"{name}_sum {total}")
                lines.append(f"{name}_count{{{lstr}}} {cnt}" if lstr else f"{name}_count {cnt}")
        return "\n".join(lines) + "\n"


class _LocalSpan:
    """Lightweight span wrapper mirroring OTel span API."""

    def __init__(self, otel_span: Any, mirror: SpanRecord) -> None:
        self._otel_span = otel_span
        self._mirror = mirror

    def set_attribute(self, key: str, value: Any) -> None:
        self._mirror.attributes[key] = value
        if self._otel_span is not None:
            try:
                self._otel_span.set_attribute(key, value)
            except Exception:
                pass

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        attrs = attributes or {}
        self._mirror.events.append({"name": name, "attributes": attrs, "ts": time.time()})
        if self._otel_span is not None:
            try:
                self._otel_span.add_event(name, attributes=attrs)
            except Exception:
                pass

    def set_error(self, message: str) -> None:
        self._mirror.status = f"ERROR: {message}"
        if self._otel_span is not None and OTEL_TRACE_AVAILABLE:
            try:
                from opentelemetry.trace import Status, StatusCode

                self._otel_span.set_status(Status(StatusCode.ERROR, message))
            except Exception:
                pass


class TelemetryManager:
    """Centralizes OTel tracing/logging, OpenLIT init, and Prometheus metrics with exemplars."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.trace_store = IncidentTraceStore()
        self._tracer: Any = None
        self._otel_log_emitter: Any = None
        self._otel_logger: logging.Logger = logging.getLogger("aether.telemetry")
        self._otel_logger.setLevel(logging.INFO)
        self._local_trace_id = threading.local()
        self._fallback_metrics = FallbackMetricStore()
        self.openlit_initialized = False

        self._init_otel()
        self._init_prometheus()

    def _init_otel(self) -> None:
        if OTEL_TRACE_AVAILABLE:
            resource = Resource.create(
                {
                    "service.name": self.settings.otel_service_name,
                    "deployment.environment": self.settings.env,
                }
            )
            current_provider = trace.get_tracer_provider()
            if not isinstance(current_provider, TracerProvider):
                provider = TracerProvider(resource=resource)
                try:
                    span_exporter = OTLPSpanExporter(
                        endpoint=self.settings.otlp_grpc_endpoint,
                        insecure=True,
                    )
                    provider.add_span_processor(BatchSpanProcessor(span_exporter))
                except Exception:
                    pass
                trace.set_tracer_provider(provider)
            self._tracer = trace.get_tracer("aether.ai", "1.0.0")

        if OTEL_LOGS_AVAILABLE:
            try:
                resource = Resource.create(
                    {
                        "service.name": self.settings.otel_service_name,
                        "deployment.environment": self.settings.env,
                    }
                )
                log_provider = LoggerProvider(resource=resource)
                log_exporter = OTLPLogExporter(
                    endpoint=self.settings.otlp_grpc_endpoint,
                    insecure=True,
                )
                log_provider.add_log_record_processor(BatchLogRecordProcessor(log_exporter))
                set_logger_provider(log_provider)
                self._otel_log_emitter = log_provider.get_logger("aether.telemetry", "1.0.0")
            except Exception as exc:
                self._otel_logger.warning("Failed to initialize OTLP log exporter: %s", exc)

        if OPENLIT_AVAILABLE:
            try:
                import os
                prev_otlp = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
                openlit.init(
                    application_name=self.settings.app_name,
                    environment=self.settings.env,
                    otlp_endpoint=self.settings.otlp_http_endpoint,
                    pricing_json=self.settings.pricing_json_path,
                    disable_batch=False,
                    collect_gpu_stats=False,
                )
                if prev_otlp is not None:
                    os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = prev_otlp
                self.openlit_initialized = True
            except Exception:
                self.openlit_initialized = False

    def _init_prometheus(self) -> None:
        if not PROM_AVAILABLE:
            return
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "aether_ai_requests_total",
            "Total AI requests processed by status and model",
            ["status", "model", "provider"],
            registry=self.registry,
        )
        self.request_duration_seconds = Histogram(
            "aether_ai_request_duration_seconds",
            "End-to-end AI request latency in seconds",
            ["model", "fallback_active"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
            registry=self.registry,
        )
        self.ttft_seconds = Histogram(
            "aether_ai_ttft_seconds",
            "Time to first token in seconds",
            ["model"],
            buckets=(0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0),
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "aether_ai_tokens_total",
            "Total tokens consumed by type and model",
            ["token_type", "model"],
            registry=self.registry,
        )
        self.cost_inr_total = Counter(
            "aether_ai_cost_inr_total",
            "Estimated cumulative AI cost in INR",
            ["model", "fallback_active"],
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "aether_ai_cost_usd_total",
            "Estimated cumulative AI cost in USD",
            ["model", "fallback_active"],
            registry=self.registry,
        )
        self.loop_blocked_total = Counter(
            "aether_loop_blocked_total",
            "Inline blocked duplicate tool loops (3rd repeat)",
            ["tool_name", "conversation_id"],
            registry=self.registry,
        )
        self.tool_failures_total = Counter(
            "aether_tool_execution_failures_total",
            "Total tool execution failures",
            ["tool_name"],
            registry=self.registry,
        )
        self.budget_warnings_total = Counter(
            "aether_budget_warnings_total",
            "80% session budget threshold warnings",
            ["conversation_id"],
            registry=self.registry,
        )
        self.budget_blocked_total = Counter(
            "aether_budget_blocked_total",
            "100% session budget hard stops",
            ["conversation_id"],
            registry=self.registry,
        )
        self.budget_utilization_ratio = Gauge(
            "aether_session_budget_utilization_ratio",
            "Current highest/latest session budget utilization ratio",
            ["conversation_id"],
            registry=self.registry,
        )
        self.snowball_alerts_total = Counter(
            "aether_context_snowball_alerts_total",
            "Context snowball prompt growth alerts",
            ["conversation_id"],
            registry=self.registry,
        )
        self.context_prompt_tokens = Gauge(
            "aether_context_prompt_tokens",
            "Latest prompt token size per conversation",
            ["conversation_id"],
            registry=self.registry,
        )
        self.cost_velocity_inr_per_min = Gauge(
            "aether_cost_velocity_inr_per_min",
            "Current conversation spending velocity in INR/min",
            ["conversation_id"],
            registry=self.registry,
        )
        self.cost_velocity_alerts_total = Counter(
            "aether_cost_velocity_alerts_total",
            "Cost velocity spike alerts",
            ["conversation_id"],
            registry=self.registry,
        )
        self.stale_policy_total = Counter(
            "aether_stale_policy_detections_total",
            "Stale RAG policy retrievals flagged by tripwire",
            ["doc_id", "doc_version"],
            registry=self.registry,
        )
        self.eval_failures_total = Counter(
            "aether_genai_eval_failures_total",
            "GenAI evaluation result=fail events",
            ["eval_type"],
            registry=self.registry,
        )
        self.pii_detected_total = Counter(
            "aether_pii_events_total",
            "PII patterns detected in prompts before Alloy redaction",
            ["pii_type"],
            registry=self.registry,
        )
        self.fallback_active_gauge = Gauge(
            "aether_fallback_active",
            "1 if fallback LLM is active, 0 otherwise",
            ["active_model"],
            registry=self.registry,
        )
        self.fallback_switches_total = Counter(
            "aether_fallback_switches_total",
            "Total model fallback switch transitions",
            ["target_model", "reason"],
            registry=self.registry,
        )

    def current_trace_id(self) -> str:
        if OTEL_TRACE_AVAILABLE:
            span = trace.get_current_span()
            ctx = span.get_span_context() if span else None
            if ctx and ctx.is_valid:
                return format(ctx.trace_id, "032x")
        return getattr(self._local_trace_id, "value", secrets.token_hex(16))

    @contextmanager
    def start_span(
        self,
        name: str,
        operation_name: str,
        provider_name: str,
        conversation_id: str,
        trace_id_override: str | None = None,
        extra_attributes: dict[str, Any] | None = None,
    ) -> Iterator[tuple[_LocalSpan, str]]:
        """Start an OTel span with GenAI semantic conventions and isolated aether.* keys."""
        if OTEL_TRACE_AVAILABLE and self._tracer is not None:
            with self._tracer.start_as_current_span(name) as otel_span:
                ctx = otel_span.get_span_context()
                tid = format(ctx.trace_id, "032x") if ctx and ctx.is_valid else (trace_id_override or secrets.token_hex(16))
                sid = format(ctx.span_id, "016x") if ctx and ctx.is_valid else secrets.token_hex(8)
                otel_span.set_attribute("gen_ai.operation.name", operation_name)
                otel_span.set_attribute("gen_ai.provider.name", provider_name)
                otel_span.set_attribute("gen_ai.conversation.id", conversation_id)
                if extra_attributes:
                    for k, v in extra_attributes.items():
                        otel_span.set_attribute(k, v)

                rec = self.trace_store.get_or_create(tid, conversation_id)
                mirror = SpanRecord(
                    name=name,
                    span_id=sid,
                    parent_span_id=None,
                    start_time=time.time(),
                    attributes={
                        "gen_ai.operation.name": operation_name,
                        "gen_ai.provider.name": provider_name,
                        "gen_ai.conversation.id": conversation_id,
                        **(extra_attributes or {}),
                    },
                )
                rec.spans.append(mirror)
                wrapped = _LocalSpan(otel_span, mirror)
                try:
                    yield wrapped, tid
                finally:
                    mirror.end_time = time.time()
        else:
            tid = trace_id_override or getattr(self._local_trace_id, "value", None) or secrets.token_hex(16)
            prev = getattr(self._local_trace_id, "value", None)
            self._local_trace_id.value = tid
            sid = secrets.token_hex(8)
            rec = self.trace_store.get_or_create(tid, conversation_id)
            mirror = SpanRecord(
                name=name,
                span_id=sid,
                parent_span_id=None,
                start_time=time.time(),
                attributes={
                    "gen_ai.operation.name": operation_name,
                    "gen_ai.provider.name": provider_name,
                    "gen_ai.conversation.id": conversation_id,
                    **(extra_attributes or {}),
                },
            )
            rec.spans.append(mirror)
            wrapped = _LocalSpan(None, mirror)
            try:
                yield wrapped, tid
            finally:
                mirror.end_time = time.time()
                self._local_trace_id.value = prev

    def emit_log(
        self,
        trace_id: str,
        conversation_id: str,
        event_type: str,
        summary_message: str,
        attributes: dict[str, Any] | None = None,
        level: int = logging.INFO,
        raw_prompt_for_alloy: str | None = None,
    ) -> None:
        """Emit OTLP log to Alloy (which runs in-flight HMAC-SHA256) and store redacted copy locally."""
        attrs: dict[str, Any] = {
            "trace_id": trace_id,
            "gen_ai.conversation.id": conversation_id,
            "aether.event.type": event_type,
        }
        if attributes:
            attrs.update(attributes)
        if raw_prompt_for_alloy is not None:
            # Sent ONLY over in-memory OTLP stream to Alloy otelcol.processor.redaction;
            # never stored unredacted in local TraceIncidentRecord.
            attrs["aether.input.prompt"] = raw_prompt_for_alloy

        # Safe local copy is HMAC-redacted in-memory so /incident-report never sees raw PII
        redacted_attrs = dict(attrs)
        if raw_prompt_for_alloy is not None:
            redacted_prompt, counts = hmac_redact_text(raw_prompt_for_alloy, self.settings.hmac_secret)
            redacted_attrs["aether.input.prompt"] = redacted_prompt
            rec = self.trace_store.get_or_create(trace_id, conversation_id)
            for k, v in counts.items():
                if v > 0:
                    rec.pii_redaction_counts[k] = rec.pii_redaction_counts.get(k, 0) + v
                    self.inc_pii_detected(k, trace_id)
        else:
            rec = self.trace_store.get_or_create(trace_id, conversation_id)

        rec.redacted_logs.append(
            {
                "timestamp": time.time(),
                "event_type": event_type,
                "message": summary_message,
                "attributes": redacted_attrs,
            }
        )

        # Emit to OTel OTLP logger -> Grafana Alloy (summary_message contains no raw PII;
        # raw_prompt_for_alloy is in attributes["aether.input.prompt"] where Alloy hashes it)
        if OTEL_LOGS_AVAILABLE and self._otel_log_emitter is not None:
            try:
                if level >= logging.ERROR:
                    sev_num, sev_text = SeverityNumber.ERROR, "ERROR"
                elif level >= logging.WARNING:
                    sev_num, sev_text = SeverityNumber.WARN, "WARN"
                else:
                    sev_num, sev_text = SeverityNumber.INFO, "INFO"
                self._otel_log_emitter.emit(
                    timestamp=time.time_ns(),
                    observed_timestamp=time.time_ns(),
                    severity_number=sev_num,
                    severity_text=sev_text,
                    body=summary_message,
                    attributes=attrs,
                )
            except Exception:
                pass
        try:
            self._otel_logger.log(level, summary_message)
        except Exception:
            pass

    def _ex(self, trace_id: str | None) -> dict[str, str] | None:
        return {"trace_id": trace_id} if trace_id else None

    def record_request(
        self,
        status: str,
        model: str,
        provider: str,
        fallback_active: bool,
        duration_s: float,
        ttft_s: float,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        cost_inr: float,
        trace_id: str,
    ) -> None:
        fb = "true" if fallback_active else "false"
        if PROM_AVAILABLE:
            ex = self._ex(trace_id)
            self.requests_total.labels(status=status, model=model, provider=provider).inc(1, exemplar=ex)
            self.request_duration_seconds.labels(model=model, fallback_active=fb).observe(duration_s, exemplar=ex)
            self.ttft_seconds.labels(model=model).observe(ttft_s, exemplar=ex)
            if input_tokens > 0:
                self.tokens_total.labels(token_type="input", model=model).inc(input_tokens, exemplar=ex)
            if output_tokens > 0:
                self.tokens_total.labels(token_type="output", model=model).inc(output_tokens, exemplar=ex)
            if cost_inr > 0:
                self.cost_inr_total.labels(model=model, fallback_active=fb).inc(cost_inr, exemplar=ex)
            if cost_usd > 0:
                self.cost_usd_total.labels(model=model, fallback_active=fb).inc(cost_usd, exemplar=ex)
            self.fallback_active_gauge.labels(active_model=model).set(1.0 if fallback_active else 0.0)
        else:
            self._fallback_metrics.inc_counter("aether_ai_requests_total", {"status": status, "model": model, "provider": provider})
            self._fallback_metrics.observe_hist("aether_ai_request_duration_seconds", {"model": model, "fallback_active": fb}, duration_s)
            self._fallback_metrics.observe_hist("aether_ai_ttft_seconds", {"model": model}, ttft_s)
            self._fallback_metrics.inc_counter("aether_ai_tokens_total", {"token_type": "input", "model": model}, float(input_tokens))
            self._fallback_metrics.inc_counter("aether_ai_tokens_total", {"token_type": "output", "model": model}, float(output_tokens))
            self._fallback_metrics.inc_counter("aether_ai_cost_inr_total", {"model": model, "fallback_active": fb}, cost_inr)
            self._fallback_metrics.inc_counter("aether_ai_cost_usd_total", {"model": model, "fallback_active": fb}, cost_usd)
            self._fallback_metrics.set_gauge("aether_fallback_active", {"active_model": model}, 1.0 if fallback_active else 0.0)

    def inc_loop_blocked(self, tool_name: str, conversation_id: str, trace_id: str) -> None:
        if PROM_AVAILABLE:
            self.loop_blocked_total.labels(tool_name=tool_name, conversation_id=conversation_id).inc(
                1, exemplar=self._ex(trace_id)
            )
        else:
            self._fallback_metrics.inc_counter(
                "aether_loop_blocked_total", {"tool_name": tool_name, "conversation_id": conversation_id}
            )

    def inc_tool_failure(self, tool_name: str, trace_id: str) -> None:
        if PROM_AVAILABLE:
            self.tool_failures_total.labels(tool_name=tool_name).inc(1, exemplar=self._ex(trace_id))
        else:
            self._fallback_metrics.inc_counter("aether_tool_execution_failures_total", {"tool_name": tool_name})

    def record_budget_state(
        self,
        conversation_id: str,
        utilization: float,
        warned: bool,
        blocked: bool,
        trace_id: str,
    ) -> None:
        if PROM_AVAILABLE:
            self.budget_utilization_ratio.labels(conversation_id=conversation_id).set(utilization)
            if warned:
                self.budget_warnings_total.labels(conversation_id=conversation_id).inc(
                    1, exemplar=self._ex(trace_id)
                )
            if blocked:
                self.budget_blocked_total.labels(conversation_id=conversation_id).inc(
                    1, exemplar=self._ex(trace_id)
                )
        else:
            self._fallback_metrics.set_gauge(
                "aether_session_budget_utilization_ratio", {"conversation_id": conversation_id}, utilization
            )
            if warned:
                self._fallback_metrics.inc_counter("aether_budget_warnings_total", {"conversation_id": conversation_id})
            if blocked:
                self._fallback_metrics.inc_counter("aether_budget_blocked_total", {"conversation_id": conversation_id})

    def record_snowball_and_velocity(
        self,
        conversation_id: str,
        prompt_tokens: int,
        snowball_triggered: bool,
        velocity_inr_per_min: float,
        velocity_triggered: bool,
        trace_id: str,
    ) -> None:
        if PROM_AVAILABLE:
            self.context_prompt_tokens.labels(conversation_id=conversation_id).set(float(prompt_tokens))
            self.cost_velocity_inr_per_min.labels(conversation_id=conversation_id).set(velocity_inr_per_min)
            if snowball_triggered:
                self.snowball_alerts_total.labels(conversation_id=conversation_id).inc(
                    1, exemplar=self._ex(trace_id)
                )
            if velocity_triggered:
                self.cost_velocity_alerts_total.labels(conversation_id=conversation_id).inc(
                    1, exemplar=self._ex(trace_id)
                )
        else:
            self._fallback_metrics.set_gauge("aether_context_prompt_tokens", {"conversation_id": conversation_id}, float(prompt_tokens))
            self._fallback_metrics.set_gauge("aether_cost_velocity_inr_per_min", {"conversation_id": conversation_id}, velocity_inr_per_min)
            if snowball_triggered:
                self._fallback_metrics.inc_counter("aether_context_snowball_alerts_total", {"conversation_id": conversation_id})
            if velocity_triggered:
                self._fallback_metrics.inc_counter("aether_cost_velocity_alerts_total", {"conversation_id": conversation_id})

    def inc_stale_policy(self, doc_id: str, doc_version: str, trace_id: str) -> None:
        if PROM_AVAILABLE:
            self.stale_policy_total.labels(doc_id=doc_id, doc_version=doc_version).inc(
                1, exemplar=self._ex(trace_id)
            )
            self.eval_failures_total.labels(eval_type="stale_policy").inc(1, exemplar=self._ex(trace_id))
        else:
            self._fallback_metrics.inc_counter("aether_stale_policy_detections_total", {"doc_id": doc_id, "doc_version": doc_version})
            self._fallback_metrics.inc_counter("aether_genai_eval_failures_total", {"eval_type": "stale_policy"})

    def inc_pii_detected(self, pii_type: str, trace_id: str) -> None:
        if PROM_AVAILABLE:
            self.pii_detected_total.labels(pii_type=pii_type).inc(1, exemplar=self._ex(trace_id))
        else:
            self._fallback_metrics.inc_counter("aether_pii_events_total", {"pii_type": pii_type})

    def record_fallback_switch(self, target_model: str, reason: str, active: bool) -> None:
        if PROM_AVAILABLE:
            self.fallback_active_gauge.labels(active_model=target_model).set(1.0 if active else 0.0)
            self.fallback_switches_total.labels(target_model=target_model, reason=reason).inc(1)
        else:
            self._fallback_metrics.set_gauge("aether_fallback_active", {"active_model": target_model}, 1.0 if active else 0.0)
            self._fallback_metrics.inc_counter("aether_fallback_switches_total", {"target_model": target_model, "reason": reason})

    def export_prometheus(self, accept_header: str = "") -> tuple[bytes, str]:
        """Return Prometheus or OpenMetrics text (with exemplars when requested)."""
        if not PROM_AVAILABLE:
            return self._fallback_metrics.render().encode("utf-8"), "text/plain; version=0.0.4; charset=utf-8"
        if "application/openmetrics-text" in accept_header:
            return generate_openmetrics_latest(self.registry), OPENMETRICS_CONTENT_TYPE
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
