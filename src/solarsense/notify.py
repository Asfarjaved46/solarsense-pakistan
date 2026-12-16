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
ALERT_NAME = "SolarSense Pipeline"  # sender name shown in the channel
WEBHOOK_PREFIXES = (
    "https://discord.com/api/webhooks/",
    "https://discordapp.com/api/webhooks/",
    "https://ptb.discord.com/api/webhooks/",
    "https://canary.discord.com/api/webhooks/",
)


def send_alert(message: str, webhook_url: str | None = None) -> tuple[bool, str]:
    """Post a message to the Discord webhook in $DISCORD_WEBHOOK_URL.

    Never raises: a broken alert must not hide the real pipeline result.
    Returns (delivered, reason) so the caller can log what happened; the
    webhook URL itself is never included in the reason (it is a secret).
    """
    url = (webhook_url or os.environ.get("DISCORD_WEBHOOK_URL") or "").strip()
    if not url:
        return False, "DISCORD_WEBHOOK_URL is not set"
    if not url.startswith(WEBHOOK_PREFIXES):
        return False, "DISCORD_WEBHOOK_URL does not look like a Discord webhook URL"
    if len(message) > DISCORD_LIMIT:
        message = message[: DISCORD_LIMIT - 3] + "..."
    try:
        response = requests.post(
            url, json={"content": message, "username": ALERT_NAME}, timeout=10
        )
    except requests.RequestException as exc:
        return False, f"could not reach Discord ({type(exc).__name__})"
    if response.status_code >= 400:
        return False, f"Discord answered HTTP {response.status_code}"
    return True, f"Discord answered HTTP {response.status_code}"


def notify(message: str, webhook_url: str | None = None) -> bool:
    """send_alert() that logs the outcome and returns only whether it was delivered."""
    delivered, reason = send_alert(message, webhook_url)
    if delivered:
        log.info("Discord alert sent (%s)", reason)
    else:
        log.warning("Discord alert NOT sent: %s. Message was: %s", reason, message)
    return delivered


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
