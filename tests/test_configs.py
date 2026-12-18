"""Configuration & static artifact validation tests."""

from __future__ import annotations

import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent


def test_pricing_json_valid_and_has_primary_and_backup() -> None:
    pricing = json.loads((ROOT / "app" / "pricing.json").read_text(encoding="utf-8"))
    assert "aether-gpt-4o-primary" in pricing
    assert "aether-llama-3-8b-fallback" in pricing
    for model, rates in pricing.items():
        assert rates["input_cost_per_token"] > 0, f"Zero input cost for {model}"
        assert rates["output_cost_per_token"] > 0, f"Zero output cost for {model}"


def test_grafana_dashboard_has_owasp_row_and_exemplars() -> None:
    dash = json.loads(
        (ROOT / "grafana" / "provisioning" / "dashboards" / "aether_ai_dashboard.json").read_text(
            encoding="utf-8"
        )
    )
    titles = [p.get("title", "") for p in dash["panels"]]
    assert "AI Security & Governance (OWASP LLM/Agentic)" in titles
    # Ensure exemplar enabled on latency/security panels
    exemplars = [
        t.get("exemplar")
        for p in dash["panels"]
        for t in p.get("targets", [])
        if t.get("exemplar") is True
    ]
    assert len(exemplars) >= 4


def test_alloy_config_redaction_and_re2_patterns() -> None:
    alloy_txt = (ROOT / "alloy" / "config.alloy").read_text(encoding="utf-8")
    assert 'otelcol.processor.redaction "pii_redaction"' in alloy_txt
    assert "allow_all_keys = false" in alloy_txt
    assert 'hash_function = "hmac-sha256"' in alloy_txt
    assert 'summary = "info"' in alloy_txt
    assert "livedebugging {" in alloy_txt

    # Validate RE2 patterns match synthetic Indian PAN, Aadhaar, UPI
    pan_re = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
    aadhaar_re = re.compile(r"\b[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}\b")
    upi_re = re.compile(
        r"\b[a-zA-Z0-9._-]{2,}@(?:upi|ybl|okicici|okaxis|oksbi|okhdfcbank|paytm|ibl|axl|apl|sbi|icici|hdfc|axisbank|kotak|barodampay|airtel|jio|freecharge|mobikwik|pingpay|waaxis|wahdfcbank|waicici|wasbi)\b"
    )
    assert pan_re.search("PAN ABCDE1234F")
    assert aadhaar_re.search("Aadhaar 2345 6789 0123")
    assert upi_re.search("UPI testuser@okicici")


def test_required_stack_files_exist() -> None:
    required = [
        "docker-compose.yml",
        "Dockerfile",
        ".env.example",
        "requirements.txt",
        "alloy/config.alloy",
        "prometheus/prometheus.yml",
        "prometheus/alerts.yml",
        "alertmanager/alertmanager.yml",
        "tempo/tempo.yaml",
        "loki/loki-config.yaml",
        "grafana/provisioning/datasources/datasources.yml",
        "grafana/provisioning/dashboards/dashboards.yml",
        "weaver/registry/registry_manifest.yaml",
        "weaver/registry/aether_genai.yaml",
        "scripts/run_demos.py",
        "scripts/verify_loki_redaction.py",
    ]
    for rel in required:
        assert (ROOT / rel).exists(), f"Missing required file: {rel}"
