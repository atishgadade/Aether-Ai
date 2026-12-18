#!/usr/bin/env bash
set -euo pipefail

mkdir -p weaver/output

echo "[1/2] Validating registry schema with OpenTelemetry Weaver..."
weaver registry check --registry ./weaver/registry | tee weaver/output/registry_check.txt

echo "[2/2] Starting Weaver live-check OTLP listener (4317/4318)..."
echo "Point OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 and run scripts/run_demos.py in another terminal."
weaver registry live-check \
  --registry ./weaver/registry \
  --format json \
  --output ./weaver/output/live_check_report.json
