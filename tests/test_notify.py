"""Tests for the flow helpers (no Prefect or network needed)."""

from __future__ import annotations

import pytest
import requests

from solarsense import notify as notify_module
from solarsense.notify import format_metrics, notify, optional_import


def test_notify_without_webhook_does_not_raise(monkeypatch):
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    assert notify("hello") is False


def test_notify_posts_and_truncates(monkeypatch):
    sent = {}

    class Ok:
        def raise_for_status(self):
            pass

    def fake_post(url, json, timeout):
        sent.update(url=url, content=json["content"])
        return Ok()

    monkeypatch.setattr(notify_module.requests, "post", fake_post)
    assert notify("x" * 5000, webhook_url="https://discord.example/hook")
    assert len(sent["content"]) == notify_module.DISCORD_LIMIT


def test_notify_swallows_discord_errors(monkeypatch):
    def broken_post(*args, **kwargs):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(notify_module.requests, "post", broken_post)
    assert notify("hi", webhook_url="https://discord.example/hook") is False


def test_optional_import():
    assert optional_import("solarsense.config") is not None
    assert optional_import("solarsense.not_merged_yet") is None
    with pytest.raises(ModuleNotFoundError):
        optional_import("definitely_missing_pkg.sub")  # parent missing: a real error


def test_format_metrics():
    # known models show only their key scores, so the alert stays short
    text = format_metrics({"regression": {"val_rmse": 0.4123, "train_rmse": 0.3, "version": 2}})
    assert text == "regression: val_rmse=0.412"
    # other models show everything they reported
    assert format_metrics({"other": {"a": 0.5, "b": 2}}) == "other: a=0.500, b=2"
    assert format_metrics({}) == "(no models trained)"
