"""Tests for the flow helpers (no Prefect or network needed)."""

from __future__ import annotations

import pytest
import requests

from solarsense import notify as notify_module
from solarsense.notify import format_metrics, notify, optional_import, send_alert


HOOK = "https://discord.com/api/webhooks/123/abc"


def test_notify_without_webhook_does_not_raise(monkeypatch):
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    assert notify("hello") is False


def test_notify_posts_and_truncates(monkeypatch):
    sent = {}

    class Ok:
        status_code = 204

    def fake_post(url, json, timeout):
        sent.update(url=url, content=json["content"])
        return Ok()

    monkeypatch.setattr(notify_module.requests, "post", fake_post)
    assert notify("x" * 5000, webhook_url=HOOK)
    assert len(sent["content"]) == notify_module.DISCORD_LIMIT


def test_notify_swallows_discord_errors(monkeypatch):
    def broken_post(*args, **kwargs):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(notify_module.requests, "post", broken_post)
    assert notify("hi", webhook_url=HOOK) is False


def test_optional_import():
    assert optional_import("solarsense.config") is not None
    assert optional_import("solarsense.not_merged_yet") is None
    with pytest.raises(ModuleNotFoundError):
        optional_import("definitely_missing_pkg.sub")  # parent missing: a real error


def test_format_metrics():
    text = format_metrics({"regression": {"val_rmse": 0.4123, "version": 2}})
    assert text == "regression: val_rmse=0.412, version=2"
    assert format_metrics({}) == "(no models trained)"



def test_send_alert_reports_why_it_failed(monkeypatch):
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    assert send_alert("hi") == (False, "DISCORD_WEBHOOK_URL is not set")
    ok, reason = send_alert("hi", webhook_url="https://discord.com/channels/1/2")
    assert not ok and "does not look like" in reason


def test_send_alert_reports_http_errors_without_leaking_the_url(monkeypatch):
    class Response:
        status_code = 404

    monkeypatch.setattr(notify_module.requests, "post", lambda *a, **k: Response())
    ok, reason = send_alert("hi", webhook_url=HOOK)
    assert not ok and reason == "Discord answered HTTP 404"
    assert "abc" not in reason


def test_send_alert_strips_whitespace_and_names_the_sender(monkeypatch):
    sent = {}

    class Response:
        status_code = 204

    def fake_post(url, json, timeout):
        sent.update(url=url, **json)
        return Response()

    monkeypatch.setattr(notify_module.requests, "post", fake_post)
    assert send_alert("ok", webhook_url=f"  {HOOK}\n") == (True, "Discord answered HTTP 204")
    assert sent["url"] == HOOK and sent["username"] == "SolarSense Pipeline"
