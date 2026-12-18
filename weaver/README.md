# OpenTelemetry Weaver Validation for AETHER AI

This directory contains the OpenTelemetry Weaver semantic-convention registry for AETHER AI:
- `registry/registry_manifest.yaml`
- `registry/aether_genai.yaml` (covers `gen_ai.*` spans/attributes and the isolated `aether.*` namespace)

## Environment Note
During project implementation on this host, the `weaver` CLI binary was not installed on `PATH` (`shutil.which("weaver") == None`). Therefore, no synthetic or fake validation output has been checked in.

## How to Reproduce a Successful Validation
1. Install OpenTelemetry Weaver (`cargo install weaver-cli` or download a release binary from `open-telemetry/weaver` releases and add it to `PATH`, or run via `otel/weaver` container image).
2. Validate the static registry schema:
   ```bash
   weaver registry check --registry ./weaver/registry
   ```
3. Start `live-check` listening for OTLP telemetry:
   ```bash
   weaver registry live-check --registry ./weaver/registry --format json --output ./weaver/output/live_check_report.json
   ```
4. In a second terminal, launch FastAPI pointing OTLP at Weaver (`OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 uvicorn app.main:app --port 8000`) and run `python scripts/run_demos.py`.
5. Stop `live-check` (or send its admin stop request) to inspect `./weaver/output/live_check_report.json` and capture a screenshot of the passing report.
