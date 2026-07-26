"""
Configuration loading for the IQ Option connector: credentials and
connection settings come from a `.env` file (or real environment
variables), never hardcoded in source. A tiny built-in parser is used
instead of adding a `python-dotenv` dependency -- one less thing to
install, and the format needed here is simple (KEY=VALUE lines).

Expected `.env` keys:
    IQ_OPTION_EMAIL=you@example.com
    IQ_OPTION_PASSWORD=your-password
    IQ_OPTION_ACCOUNT_TYPE=PRACTICE      # or REAL -- PRACTICE (demo) by default
    IQ_OPTION_MAX_RECONNECT_ATTEMPTS=5
    IQ_OPTION_RETRY_BASE_DELAY_SECONDS=1.0

See `.env.example` for a template. `.env` should never be committed to
version control (add it to `.gitignore`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class IQOptionConfig:
    email: str
    password: str
    account_type: str = "PRACTICE"
    max_reconnect_attempts: int = 5
    retry_base_delay_seconds: float = 1.0

    def __post_init__(self):
        if not self.email or not self.password:
            raise ValueError(
                "IQ_OPTION_EMAIL and IQ_OPTION_PASSWORD must both be set "
                "(in a .env file or real environment variables) -- credentials "
                "are never hardcoded."
            )
        if self.account_type not in ("PRACTICE", "REAL"):
            raise ValueError(f"IQ_OPTION_ACCOUNT_TYPE must be PRACTICE or REAL, got {self.account_type!r}")


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_iqoption_config(env_path: str = ".env") -> IQOptionConfig:
    """Loads config from a `.env` file first, then falls back to real
    environment variables for any key not found there -- so this works
    identically whether credentials come from a local `.env` file or
    are injected by a deployment environment (CI, container, etc.)."""
    file_values = _parse_env_file(Path(env_path))

    def get(key: str, default: str | None = None) -> str | None:
        return file_values.get(key, os.environ.get(key, default))

    return IQOptionConfig(
        email=get("IQ_OPTION_EMAIL", ""),
        password=get("IQ_OPTION_PASSWORD", ""),
        account_type=get("IQ_OPTION_ACCOUNT_TYPE", "PRACTICE"),
        max_reconnect_attempts=int(get("IQ_OPTION_MAX_RECONNECT_ATTEMPTS", "5")),
        retry_base_delay_seconds=float(get("IQ_OPTION_RETRY_BASE_DELAY_SECONDS", "1.0")),
    )