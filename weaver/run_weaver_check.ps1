$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path ".\weaver\output" | Out-Null

Write-Host "[1/2] Validating registry schema with OpenTelemetry Weaver..."
weaver registry check --registry .\weaver\registry | Tee-Object -FilePath .\weaver\output\registry_check.txt

Write-Host "[2/2] Starting Weaver live-check OTLP listener..."
Write-Host "In another terminal run FastAPI with OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 and execute python scripts/run_demos.py"
weaver registry live-check --registry .\weaver\registry --format json --output .\weaver\output\live_check_report.json
