"""Server-side configuration and secrets vault for O-UVC.

Secrets and provider credentials are read from environment variables or stored
strictly in server process memory via RuntimeSecrets. They are never serialized
to client responses, browser code, or audit logs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Settings:
    app_name: str = "O-UVC Hybrid Quantum-Classical Portfolio Optimization Platform"
    db_path: Path = Path(os.getenv("OUVC_DB_PATH", str(DATA_DIR / "ouvc.db")))
    default_risk_free_rate: float = float(os.getenv("OUVC_RISK_FREE_RATE", "0.04"))
    trading_days_per_year: int = int(os.getenv("OUVC_TRADING_DAYS", "252"))
    # Configurable limits rather than hard-coded constants (SRS Sec 15)
    max_exact_enum_qubits: int = int(os.getenv("OUVC_MAX_EXACT_QUBITS", "18"))
    max_sim_qubits: int = int(os.getenv("OUVC_MAX_SIM_QUBITS", "16"))
    max_universe_size: int = int(os.getenv("OUVC_MAX_UNIVERSE", "50"))
    cache_ttl_seconds: int = int(os.getenv("OUVC_CACHE_TTL", "900"))
    # Default env-backed secrets (never serialized to client responses)
    access_password: str | None = os.getenv("OUVC_ACCESS_PASSWORD")
    allow_ui_credentials: bool = os.getenv("OUVC_ALLOW_UI_CREDENTIALS", "true").lower() == "true"
    cors_origins: tuple[str, ...] = tuple(
        o.strip() for o in os.getenv("OUVC_CORS_ORIGINS", "").split(",") if o.strip()
    )
    market_data_api_key: str | None = os.getenv("OUVC_MARKET_DATA_API_KEY")
    polygon_api_key: str | None = os.getenv("POLYGON_API_KEY")
    polygon_realtime_licensed: bool = os.getenv("OUVC_POLYGON_REALTIME", "false").lower() == "true"
    tiingo_api_key: str | None = os.getenv("TIINGO_API_KEY")
    ibm_quantum_token: str | None = os.getenv("IBM_QUANTUM_TOKEN")
    ibm_quantum_instance: str | None = os.getenv("IBM_QUANTUM_INSTANCE")
    ibm_quantum_channel: str = os.getenv("IBM_QUANTUM_CHANNEL", "ibm_quantum_platform")


settings = Settings()


def get_access_password() -> str | None:
    val = os.getenv("OUVC_ACCESS_PASSWORD")
    return val if val else settings.access_password


def is_ui_credentials_allowed() -> bool:
    raw = os.getenv("OUVC_ALLOW_UI_CREDENTIALS")
    if raw is not None:
        return raw.lower() == "true"
    if get_access_password():
        return False
    return settings.allow_ui_credentials


class RuntimeSecrets:
    """Thread-safe in-memory credential overrides for server session use."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._overrides: dict[str, str | bool | None] = {}

    def update(
        self,
        *,
        ibm_quantum_token: str | None = None,
        ibm_quantum_instance: str | None = None,
        ibm_quantum_channel: str | None = None,
        polygon_api_key: str | None = None,
        polygon_realtime_licensed: bool | None = None,
        tiingo_api_key: str | None = None,
    ) -> None:
        with self._lock:
            if ibm_quantum_token is not None and ibm_quantum_token.strip():
                self._overrides["ibm_quantum_token"] = ibm_quantum_token.strip()
            if ibm_quantum_instance is not None and ibm_quantum_instance.strip():
                self._overrides["ibm_quantum_instance"] = ibm_quantum_instance.strip()
            if ibm_quantum_channel is not None and ibm_quantum_channel.strip():
                self._overrides["ibm_quantum_channel"] = ibm_quantum_channel.strip()
            if polygon_api_key is not None and polygon_api_key.strip():
                self._overrides["polygon_api_key"] = polygon_api_key.strip()
            if polygon_realtime_licensed is not None:
                self._overrides["polygon_realtime_licensed"] = polygon_realtime_licensed
            if tiingo_api_key is not None and tiingo_api_key.strip():
                self._overrides["tiingo_api_key"] = tiingo_api_key.strip()

    def clear(self) -> None:
        with self._lock:
            self._overrides.clear()

    def get(self, key: str, default: str | bool | None = None) -> str | bool | None:
        with self._lock:
            if key in self._overrides:
                return self._overrides[key]
        return getattr(settings, key, default)

    def status(self) -> dict[str, object]:
        """Return safe boolean status flags only (never raw keys or tokens)."""
        return {
            "auth_enabled": bool(get_access_password()),
            "allow_ui_credentials": is_ui_credentials_allowed(),
            "ibm_quantum_configured": bool(self.get("ibm_quantum_token")),
            "ibm_quantum_channel": str(self.get("ibm_quantum_channel") or "ibm_quantum_platform"),
            "ibm_instance_configured": bool(self.get("ibm_quantum_instance")),
            "polygon_configured": bool(self.get("polygon_api_key") or self.get("market_data_api_key")),
            "polygon_realtime_licensed": bool(self.get("polygon_realtime_licensed")),
            "tiingo_configured": bool(self.get("tiingo_api_key") or self.get("market_data_api_key")),
        }


runtime_secrets = RuntimeSecrets()
