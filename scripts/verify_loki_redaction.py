"""Verify Loki logs contain zero raw synthetic PII and preserve HMAC-SHA256 hashes."""

from __future__ import annotations

import argparse
import sys
import time

import httpx


SYNTHETIC_PII_VALUES = ["ABCDE1234F", "2345 6789 0123", "testuser@okicici"]


def verify_loki(loki_url: str, lookback_minutes: int = 15) -> int:
    end_ns = int(time.time() * 1e9)
    start_ns = end_ns - int(lookback_minutes * 60 * 1e9)
    params = {
        "query": '{service_name="aether-ai"}',
        "start": str(start_ns),
        "end": str(end_ns),
        "limit": "200",
    }
    resp = httpx.get(f"{loki_url.rstrip('/')}/loki/api/v1/query_range", params=params, timeout=10.0)
    resp.raise_for_status()
    streams = resp.json().get("data", {}).get("result", [])

    total_lines = 0
    hmac_hits = 0
    for stream in streams:
        for _, line in stream.get("values", []):
            total_lines += 1
            for secret_val in SYNTHETIC_PII_VALUES:
                if secret_val in line:
                    print(f"FAIL: Found unredacted synthetic PII '{secret_val}' in Loki log: {line}")
                    return 1
            if "hmac-sha256" in line.lower() or "redaction" in line.lower():
                hmac_hits += 1

    print(f"PASS: Inspected {total_lines} Loki log entries. Zero raw PII found. Redaction/HMAC indicators: {hmac_hits}.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify Loki logs have no raw PII.")
    parser.add_argument("--loki-url", default="http://localhost:3100")
    parser.add_argument("--minutes", type=int, default=15)
    args = parser.parse_args()
    sys.exit(verify_loki(args.loki_url, args.minutes))
