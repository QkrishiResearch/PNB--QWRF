"""Shared fixtures for risk_ear tests."""

import pytest


@pytest.fixture(autouse=True)
def pseudonym_key_env(monkeypatch):
    """Provide a test-only pseudonym key; real keys are never stored in the repo."""
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
