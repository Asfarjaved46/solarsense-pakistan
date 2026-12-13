"""Small helpers the Prefect flow uses: Discord alerts and optional imports.

Kept outside flows/ so they can be unit-tested without Prefect installed.
"""

from __future__ import annotations

import importlib
import logging
import os
from types import ModuleType

import requests

log = logging.getLogger(__name__)

DISCORD_LIMIT = 2000  # Discord rejects longer messages


def notify(message: str, webhook_url: str | None = None) -> bool:
    """Post a message to the Discord webhook in $DISCORD_WEBHOOK_URL.

    Never raises: a broken alert must not hide the real pipeline result.
    Returns True if Discord accepted the message.
    """
    url = webhook_url or os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        log.warning("DISCORD_WEBHOOK_URL not set; alert only logged: %s", message)
        return False
    if len(message) > DISCORD_LIMIT:
        message = message[: DISCORD_LIMIT - 3] + "..."
    try:
        response = requests.post(url, json={"content": message}, timeout=10)
        response.raise_for_status()
        return True
    except requests.RequestException as exc:
        log.error("Discord alert failed (%s): %s", exc, message)
        return False


def optional_import(module: str) -> ModuleType | None:
    """Import a teammate's module if it exists yet.

    Returns None only when that module itself is missing (not merged yet);
    an error *inside* the module, or in something it imports, still raises.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == module:
            return None
        raise


def format_metrics(metrics: dict[str, dict]) -> str:
    """{'regression': {'val_rmse': 0.41}} -> 'regression: val_rmse=0.41'"""
    lines = []
    for name, values in metrics.items():
        parts = ", ".join(
            f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in values.items()
        )
        lines.append(f"{name}: {parts}")
    return "\n".join(lines) if lines else "(no models trained)"
