# AETHER AI — Active AI Observability & Protection Platform

**AETHER AI** is a software-only AI Observability, Inline Protection, Compliance, and Automated Fallback platform built on FastAPI, OpenTelemetry + OpenLIT, Grafana Alloy, Prometheus (Exemplars), Grafana Tempo, Grafana Loki, Alertmanager, and Grafana.

---

## Architecture Overview

1. **FastAPI AI Agent (`app/`)**:
   - RAG + tool-calling AI agent (`POST /chat`) emitting standard OpenTelemetry GenAI spans (`invoke_agent`, `retrieval`, `execute_tool`, `chat`) with `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.conversation.id`, and isolated `aether.*` custom attributes.
   - **OpenLIT** integration with custom JSON pricing (`app/pricing.json`) so primary and fallback models always track accurate USD & INR costs.
   - **Inline Guardrails (`app/guardrails.py`)**:
     - **Inline Loop Blocker**: Tracks `(tool_name, normalized_args)` per `gen_ai.conversation.id`, allows the first 2 executions, and blocks the 3rd duplicate inline before execution.
     - **Session Budget Guardrail**: Injects a graceful wrap-up instruction at 80% utilization and hard-stops further inference (HTTP 429) at 100%.
     - **Context Snowball & Cost Velocity Detection**: Flags abnormal multi-turn prompt growth (e.g., `4k -> 10k -> 22k -> 38k`) and sudden INR/min spend spikes without false alarms on normal chat variations.
   - **RAG Stale-Policy Tripwire (`app/rag.py`)**: Detects when an expired document (`refund-policy-2024`) wins high-similarity retrieval over an active superseding document (`refund-policy-2026`), setting `gen_ai.evaluation.result = fail` and `aether.doc.version`.
   - **Compliance Incident Report (`GET /incident-report/{trace_id}`)**: Generates redacted JSON and Markdown incident briefs (supporting DPDP 72-hour and CERT-In 6-hour human review workflows) from trace/log evidence.
2. **Grafana Alloy (`alloy/config.alloy`)**:
   - Receives OTLP gRPC/HTTP telemetry on `:4317` / `:4318`.
   - Runs `otelcol.processor.redaction` with a fail-closed `allowed_keys` allowlist, RE2 regexes for **Indian PAN, Aadhaar, and UPI IDs**, deterministic **HMAC-SHA256** hashing (`>=32`-byte key), and `summary = "info"`.
   - Exposes Live Debugging UI at `http://localhost:12345` (`--stability.level=experimental`).
   - Fans out to **Tempo**, **Loki**, and **Prometheus**.
3. **Prometheus + Alertmanager + Grafana (`prometheus/`, `alertmanager/`, `grafana/`)**:
   - Prometheus scrapes `/metrics` using `OpenMetricsText1.0.0` to store `trace_id` **Exemplars**.
   - Alertmanager watches Latency & Cost SLO rules (`prometheus/alerts.yml`) and calls `POST /admin/switch-fallback` with hysteresis/cooldown protection.
   - Grafana provisions 3-way correlation (`Prometheus Exemplar -> Tempo Trace -> Loki Logs`) and a dedicated **`AI Security & Governance (OWASP LLM/Agentic)`** row.

---

## Quick Start (Docker Compose)

1. Copy environment variables:
   ```bash
   cp .env.example .env
   ```
   *(Optional: if using an external OpenAI-compatible provider, set `AETHER_PRIMARY_PROVIDER=openai_compatible` and provide `AETHER_PRIMARY_API_KEY`; otherwise the built-in `local_deterministic` provider runs completely offline.)*

2. Start the entire stack:
   ```bash
   docker compose up --build -d
   ```

3. Stop the stack:
   ```bash
   docker compose down
   ```

---

## Service URLs & Ports

| Service | URL | Purpose |
| --- | --- | --- |
| FastAPI Control Plane & Agent UI | http://localhost:8000 | Interactive UI, `/chat`, `/incident-report/{trace_id}`, `/health`, `/metrics` |
| Grafana Dashboards | http://localhost:3000 | `AETHER AI — Active Observability, Guardrails & OWASP Governance` |
| Grafana Alloy Live Debugger | http://localhost:12345 | Real-time pipeline & in-flight HMAC-SHA256 PII redaction inspection |
| Prometheus | http://localhost:9090 | Metrics, Exemplars, SLO Alert Rules |
| Alertmanager | http://localhost:9093 | SLO Alert Routing & Fallback Webhook |
| Grafana Tempo | http://localhost:3200 | Distributed Tracing Backend |
| Grafana Loki | http://localhost:3100 | Redacted Structured Log Storage |

---

## Live Hackathon Demos (3 Triggers)

Run all reproducible demos automatically against the running stack:
```bash
python scripts/run_demos.py --base-url http://localhost:8000
python scripts/verify_loki_redaction.py --loki-url http://localhost:3100
```

- **Demo 1 (Loop Stop Trigger)**: Calls `payment_refund_gateway` with identical args 3 times -> 1st & 2nd run, 3rd is blocked inline (`aether.loop_blocked=true`).
- **Demo 2 (Stale Policy Trigger)**: Queries `"What is the instant cash refund within 30 days with zero restocking fee for electronics?"` -> `refund-policy-2024` wins similarity, tripwire emits `gen_ai.evaluation.result=fail`.
- **Demo 3 (PII Leak Trigger)**: Sends clearly synthetic fictional PAN/Aadhaar/UPI test values -> inspect Alloy Live Debugger (`http://localhost:12345`) and verify via `scripts/verify_loki_redaction.py` that zero raw PII exists in Loki.

---

## Running Tests & Weaver Validation

```bash
pytest -v
```
See [`weaver/README.md`](weaver/README.md) for OpenTelemetry Weaver `registry check` and `live-check` instructions.
