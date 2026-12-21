"""Shared pytest configuration for coPPeR tests.

Provides a deterministic localhost session token and keeps legacy TestClient
calls (no explicit headers) working against the localhost auth middleware.
Security tests that need missing/wrong credentials pass explicit ``headers``
or a custom ``base_url``.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("COPPER_SESSION_TOKEN", "test-session-token")

import starlette.testclient as _testclient  # noqa: E402

_original_init = _testclient.TestClient.__init__


def _compat_init(self, app, *args, **kwargs):  # type: ignore[no-untyped-def]
    base_url = kwargs.get("base_url", "http://testserver")
    if "://testserver" in str(base_url):
        kwargs["base_url"] = "http://127.0.0.1:8088"
    if "headers" not in kwargs or kwargs.get("headers") is None:
        from app.local_auth import get_session_token

        kwargs["headers"] = {"X-coPPeR-Token": get_session_token()}
    _original_init(self, app, *args, **kwargs)


_testclient.TestClient.__init__ = _compat_init


@pytest.fixture(autouse=True)
def _allow_test_tmp_workspace(tmp_path, monkeypatch):
    """Allow each test's tmp_path as a workspace root (path confinement)."""
    monkeypatch.setenv("COPPER_ALLOWED_WORKSPACE_ROOTS", str(tmp_path))
    yield
