"""Shared pytest configuration for coPPeR tests.

Provides a deterministic localhost session token, a helper for authenticated
TestClient calls, and a per-test workspace allowlist root for path-confinement
tests.  Security tests that need missing/wrong credentials or a foreign host
use the raw Starlette ``TestClient`` directly.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("COPPER_SESSION_TOKEN", "test-session-token")

from fastapi.testclient import TestClient  # noqa: E402


def make_test_client(app, **kwargs):
    """Build a TestClient with loopback Host and session token by default."""
    kwargs.setdefault("base_url", "http://127.0.0.1:8088")
    if kwargs.get("headers") is None:
        from app.local_auth import get_session_token

        kwargs["headers"] = {"X-coPPeR-Token": get_session_token()}
    return TestClient(app, **kwargs)


@pytest.fixture(autouse=True)
def _allow_test_tmp_workspace(tmp_path, monkeypatch):
    """Allow each test's tmp_path as a workspace root (path confinement)."""
    monkeypatch.setenv("COPPER_ALLOWED_WORKSPACE_ROOTS", str(tmp_path))
    yield
