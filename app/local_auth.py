"""Localhost session authentication and CSRF protection for coPPeR servers.

Both FastAPI apps (``app.inference_server`` and ``app.workspace_app``) install
:func:`install_local_auth_middleware`.  The guard enforces:

* loopback ``Host`` only (``127.0.0.1`` / ``localhost``);
* same-origin ``Origin`` when the browser sends one;
* per-launch ``X-coPPeR-Token`` matching ``COPPER_SESSION_TOKEN``;
* ``Content-Type: application/json`` on state-changing JSON requests.

``GET /health`` and the fixed workspace UI assets stay reachable without a
token (still loopback-only).
"""

from __future__ import annotations

import hmac
import os
import secrets
import threading
import time
from typing import Any

from fastapi.responses import JSONResponse

APP_VERSION = "0.1.3"
TOKEN_HEADER = "X-coPPeR-Token"
UI_NONCE_HEADER = "X-coPPeR-UI-Nonce"
HEALTH_PAYLOAD: dict[str, str] = {
    "status": "ok",
    "app": "copper",
    "version": APP_VERSION,
}
UI_NONCE_TTL_SECONDS = 60.0

_PUBLIC_GET_PATHS = frozenset(
    {
        "/health",
        "/workspace",
        "/workspace/styles.css",
        "/workspace/app.js",
        "/styles.css",
        "/app.js",
    }
)

_token_lock = threading.Lock()
_session_token: str | None = None

_nonce_lock = threading.Lock()
_ui_nonces: dict[str, float] = {}


def get_session_token() -> str:
    """Return the per-launch session token (env value or generated CSPRNG)."""
    global _session_token
    if _session_token is None:
        with _token_lock:
            if _session_token is None:
                configured = os.environ.get("COPPER_SESSION_TOKEN", "").strip()
                _session_token = configured or secrets.token_urlsafe(32)
    return _session_token


def reset_session_token() -> None:
    """Drop the cached token (tests and re-launch scenarios)."""
    global _session_token
    with _token_lock:
        _session_token = None


def issue_ui_nonce() -> str:
    """Create a short-lived, single-use nonce for HTTP paste."""
    nonce = secrets.token_urlsafe(24)
    now = time.monotonic()
    with _nonce_lock:
        for key, expiry in list(_ui_nonces.items()):
            if expiry <= now:
                _ui_nonces.pop(key, None)
        _ui_nonces[nonce] = now + UI_NONCE_TTL_SECONDS
    return nonce


def consume_ui_nonce(nonce: str) -> bool:
    """Validate and consume a UI nonce.  Expired or unknown nonces fail."""
    if not nonce:
        return False
    now = time.monotonic()
    with _nonce_lock:
        expiry = _ui_nonces.pop(nonce, None)
    return expiry is not None and expiry > now


def http_paste_enabled() -> bool:
    """``POST /api/workspace/apply`` requires explicit opt-in."""
    return os.environ.get("COPPER_ENABLE_HTTP_PASTE") == "1"


def _is_loopback_host(host_header: str) -> bool:
    host = (host_header or "").strip().lower()
    if not host or "[" in host:
        return False
    name, sep, port = host.rpartition(":")
    if sep:
        if not port.isdigit() or not (0 < int(port) < 65536):
            return False
    else:
        name = host
    return name in ("127.0.0.1", "localhost")


def _origin_matches_host(origin: str, host: str) -> bool:
    if not origin:
        return False
    return origin.strip().lower() == f"http://{host.strip().lower()}"


def install_local_auth_middleware(app: Any) -> None:
    """Attach the localhost auth/CSRF middleware to a FastAPI app."""

    @app.middleware("http")
    async def _local_auth_guard(request: Any, call_next: Any) -> Any:
        path = request.url.path
        host = request.headers.get("host", "")
        if not _is_loopback_host(host):
            return JSONResponse({"detail": "forbidden host"}, status_code=403)

        origin = request.headers.get("origin")
        if origin is not None and not _origin_matches_host(origin, host):
            return JSONResponse({"detail": "forbidden origin"}, status_code=403)

        method = request.method.upper()
        if method == "GET" and path in _PUBLIC_GET_PATHS:
            return await call_next(request)

        token = request.headers.get(TOKEN_HEADER, "")
        if not token or not hmac.compare_digest(token, get_session_token()):
            return JSONResponse(
                {"detail": "missing or invalid session token"}, status_code=401
            )

        protected_route = (
            path.startswith("/api/")
            or path.startswith("/v1/")
            or path == "/edit/stream"
        )
        if protected_route and method in ("POST", "PUT", "PATCH"):
            content_length = request.headers.get("content-length")
            has_body = (content_length not in (None, "0")) or bool(
                request.headers.get("transfer-encoding")
            )
            if has_body:
                media_type = (
                    request.headers.get("content-type", "").split(";")[0].strip().lower()
                )
                if media_type != "application/json":
                    return JSONResponse(
                        {"detail": "Content-Type must be application/json"},
                        status_code=415,
                    )

        return await call_next(request)
