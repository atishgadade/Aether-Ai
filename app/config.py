"""Configuration management, custom JSON pricing, and runtime model state."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    return int(raw) if raw not in (None, "") else default


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    return float(raw) if raw not in (None, "") else default


class ModelPricing(BaseModel):
    """Per-token pricing for a model in USD."""

    input_cost_per_token: float = Field(ge=0.0)
    output_cost_per_token: float = Field(ge=0.0)


class Settings(BaseModel):
    """Application, observability, guardrail, and provider settings."""

    app_name: str = Field(default_factory=lambda: _env_str("AETHER_APP_NAME", "aether-ai"))
    env: str = Field(default_factory=lambda: _env_str("AETHER_ENV", "local"))
    log_level: str = Field(default_factory=lambda: _env_str("AETHER_LOG_LEVEL", "INFO"))

    otel_service_name: str = Field(default_factory=lambda: _env_str("OTEL_SERVICE_NAME", "aether-ai"))
    otlp_grpc_endpoint: str = Field(
        default_factory=lambda: _env_str("OTEL_EXPORTER_OTLP_ENDPOINT", "http://alloy:4317")
    )
    otlp_http_endpoint: str = Field(
        default_factory=lambda: _env_str("OTEL_EXPORTER_OTLP_HTTP_ENDPOINT", "http://alloy:4318")
    )
    pricing_json_path: str = Field(
        default_factory=lambda: _env_str(
            "OPENLIT_PRICING_JSON",
            str(Path(__file__).resolve().parent / "pricing.json"),
        )
    )

    tempo_url: str = Field(default_factory=lambda: _env_str("TEMPO_URL", "http://tempo:3200"))
    loki_url: str = Field(default_factory=lambda: _env_str("LOKI_URL", "http://loki:3100"))
    prometheus_url: str = Field(
        default_factory=lambda: _env_str("PROMETHEUS_URL", "http://prometheus:9090")
    )

    hmac_secret: str = Field(
        default_factory=lambda: _env_str(
            "AETHER_HMAC_SECRET",
            "aether-ai-dev-hmac-secret-key-at-least-32-bytes-long-2026",
        )
    )

    primary_provider: str = Field(
        default_factory=lambda: _env_str("AETHER_PRIMARY_PROVIDER", "local_deterministic")
    )
    primary_model: str = Field(
        default_factory=lambda: _env_str("AETHER_PRIMARY_MODEL", "aether-gpt-4o-primary")
    )
    backup_provider: str = Field(
        default_factory=lambda: _env_str("AETHER_BACKUP_PROVIDER", "local_deterministic")
    )
    backup_model: str = Field(
        default_factory=lambda: _env_str("AETHER_BACKUP_MODEL", "aether-llama-3-8b-fallback")
    )
    primary_api_base: str = Field(
        default_factory=lambda: _env_str("AETHER_PRIMARY_API_BASE", "https://api.openai.com/v1")
    )
    primary_api_key: str = Field(default_factory=lambda: _env_str("AETHER_PRIMARY_API_KEY", ""))
    backup_api_base: str = Field(
        default_factory=lambda: _env_str("AETHER_BACKUP_API_BASE", "https://api.openai.com/v1")
    )
    backup_api_key: str = Field(default_factory=lambda: _env_str("AETHER_BACKUP_API_KEY", ""))

    usd_to_inr: float = Field(default_factory=lambda: _env_float("AETHER_USD_TO_INR", 84.0))

    loop_max_repeats: int = Field(default_factory=lambda: _env_int("AETHER_LOOP_MAX_REPEATS", 2))
    session_max_tokens: int = Field(
        default_factory=lambda: _env_int("AETHER_SESSION_MAX_TOKENS", 12000)
    )
    session_max_cost_inr: float = Field(
        default_factory=lambda: _env_float("AETHER_SESSION_MAX_COST_INR", 50.0)
    )
    budget_warn_ratio: float = Field(
        default_factory=lambda: _env_float("AETHER_BUDGET_WARN_RATIO", 0.80)
    )
    budget_hard_ratio: float = Field(
        default_factory=lambda: _env_float("AETHER_BUDGET_HARD_RATIO", 1.00)
    )

    snowball_growth_ratio: float = Field(
        default_factory=lambda: _env_float("AETHER_SNOWBALL_GROWTH_RATIO", 1.8)
    )
    snowball_min_delta_tokens: int = Field(
        default_factory=lambda: _env_int("AETHER_SNOWBALL_MIN_DELTA_TOKENS", 4000)
    )
    snowball_consecutive_turns: int = Field(
        default_factory=lambda: _env_int("AETHER_SNOWBALL_CONSECUTIVE_TURNS", 2)
    )
    baseline_cost_per_min_inr: float = Field(
        default_factory=lambda: _env_float("AETHER_BASELINE_COST_PER_MIN_INR", 5.0)
    )
    cost_velocity_multiplier: float = Field(
        default_factory=lambda: _env_float("AETHER_COST_VELOCITY_MULTIPLIER", 3.0)
    )

    fallback_cooldown_seconds: int = Field(
        default_factory=lambda: _env_int("AETHER_FALLBACK_COOLDOWN_SECONDS", 60)
    )
    simulate_primary_latency_ms: int = Field(
        default_factory=lambda: _env_int("AETHER_SIMULATE_PRIMARY_LATENCY_MS", 180)
    )
    simulate_backup_latency_ms: int = Field(
        default_factory=lambda: _env_int("AETHER_SIMULATE_BACKUP_LATENCY_MS", 75)
    )


def load_pricing_table(path: str) -> dict[str, ModelPricing]:
    """Load custom JSON pricing table matching OpenLIT's pricing schema."""
    pricing_file = Path(path)
    if not pricing_file.exists():
        pricing_file = Path(__file__).resolve().parent / "pricing.json"
    raw = json.loads(pricing_file.read_text(encoding="utf-8"))
    return {model: ModelPricing(**vals) for model, vals in raw.items()}


@dataclass
class ActiveModelState:
    """Thread-safe mutable runtime state for primary/fallback LLM switching."""

    fallback_active: bool
    active_provider: str
    active_model: str
    reason: str
    last_switch_ts: float
    switch_count: int = 0
    backup_healthy: bool = True
    primary_healthy: bool = True


class ModelRouter:
    """Manages active model selection, custom JSON pricing, and fallback hysteresis."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._pricing: dict[str, ModelPricing] = load_pricing_table(settings.pricing_json_path)
        self._state = ActiveModelState(
            fallback_active=False,
            active_provider=settings.primary_provider,
            active_model=settings.primary_model,
            reason="initial_primary",
            last_switch_ts=0.0,
        )

    @property
    def pricing(self) -> dict[str, ModelPricing]:
        return self._pricing

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "fallback_active": self._state.fallback_active,
                "active_provider": self._state.active_provider,
                "active_model": self._state.active_model,
                "primary_provider": self._settings.primary_provider,
                "primary_model": self._settings.primary_model,
                "backup_provider": self._settings.backup_provider,
                "backup_model": self._settings.backup_model,
                "reason": self._state.reason,
                "last_switch_ts": self._state.last_switch_ts,
                "switch_count": self._state.switch_count,
                "primary_healthy": self._state.primary_healthy,
                "backup_healthy": self._state.backup_healthy,
            }

    def check_provider_health(self, provider: str, api_key: str) -> tuple[bool, str]:
        """Validate whether a configured provider can serve inference."""
        if provider == "local_deterministic":
            return True, "local deterministic provider ready"
        if provider == "openai_compatible":
            if not api_key.strip():
                return False, "missing external API key for openai_compatible provider"
            return True, "openai_compatible credentials configured"
        return False, f"unknown provider '{provider}'"

    def switch_to_fallback(
        self,
        reason: str = "alertmanager_slo_breach",
        target_model: str | None = None,
        target_provider: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Switch active traffic to backup LLM with cooldown and health checks."""
        with self._lock:
            now = time.time()
            chosen_provider = target_provider or self._settings.backup_provider
            chosen_model = target_model or self._settings.backup_model
            api_key = (
                self._settings.backup_api_key
                if chosen_provider == self._settings.backup_provider
                else self._settings.primary_api_key
            )
            healthy, health_msg = self.check_provider_health(chosen_provider, api_key)
            if not healthy:
                self._state.backup_healthy = False
                return {
                    "switched": False,
                    "status": "rejected_unhealthy_backup",
                    "detail": health_msg,
                    **self._state_dict_unlocked(),
                }

            self._state.backup_healthy = True
            if (
                self._state.fallback_active
                and self._state.active_model == chosen_model
                and not force
            ):
                return {
                    "switched": False,
                    "status": "already_on_fallback",
                    "detail": "Fallback already active; suppressed duplicate switch.",
                    **self._state_dict_unlocked(),
                }

            if (
                not force
                and self._state.last_switch_ts > 0
                and (now - self._state.last_switch_ts) < self._settings.fallback_cooldown_seconds
            ):
                remaining = round(
                    self._settings.fallback_cooldown_seconds - (now - self._state.last_switch_ts), 1
                )
                return {
                    "switched": False,
                    "status": "cooldown_active",
                    "detail": f"Cooldown active ({remaining}s remaining); avoiding switch oscillation.",
                    **self._state_dict_unlocked(),
                }

            self._state.fallback_active = True
            self._state.active_provider = chosen_provider
            self._state.active_model = chosen_model
            self._state.reason = reason
            self._state.last_switch_ts = now
            self._state.switch_count += 1
            return {
                "switched": True,
                "status": "switched_to_fallback",
                "detail": f"Switched active model to {chosen_model} ({chosen_provider})",
                **self._state_dict_unlocked(),
            }

    def reset_to_primary(self, reason: str = "manual_reset") -> dict[str, Any]:
        """Restore active inference to the configured primary LLM."""
        with self._lock:
            healthy, health_msg = self.check_provider_health(
                self._settings.primary_provider, self._settings.primary_api_key
            )
            if not healthy:
                self._state.primary_healthy = False
                return {
                    "switched": False,
                    "status": "rejected_unhealthy_primary",
                    "detail": health_msg,
                    **self._state_dict_unlocked(),
                }
            self._state.primary_healthy = True
            self._state.fallback_active = False
            self._state.active_provider = self._settings.primary_provider
            self._state.active_model = self._settings.primary_model
            self._state.reason = reason
            self._state.last_switch_ts = time.time()
            return {
                "switched": True,
                "status": "restored_primary",
                "detail": f"Restored primary model {self._settings.primary_model}",
                **self._state_dict_unlocked(),
            }

    def compute_cost(self, model: str, input_tokens: int, output_tokens: int) -> tuple[float, float]:
        """Compute (cost_usd, cost_inr) using custom JSON pricing."""
        rate = self._pricing.get(model)
        if rate is None:
            # Conservative fallback to primary rate if unlisted, never silently zero for known models
            rate = self._pricing.get(
                self._settings.primary_model,
                ModelPricing(input_cost_per_token=0.000001, output_cost_per_token=0.000003),
            )
        cost_usd = (input_tokens * rate.input_cost_per_token) + (
            output_tokens * rate.output_cost_per_token
        )
        cost_inr = cost_usd * self._settings.usd_to_inr
        return round(cost_usd, 8), round(cost_inr, 6)

    def _state_dict_unlocked(self) -> dict[str, Any]:
        return {
            "fallback_active": self._state.fallback_active,
            "active_provider": self._state.active_provider,
            "active_model": self._state.active_model,
            "reason": self._state.reason,
            "switch_count": self._state.switch_count,
            "primary_healthy": self._state.primary_healthy,
            "backup_healthy": self._state.backup_healthy,
        }
