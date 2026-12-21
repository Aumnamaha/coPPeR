"""Wave 1 security regression tests: localhost auth, path confinement, SSRF."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.local_auth import get_session_token  # noqa: E402


def _auth_headers() -> dict[str, str]:
    return {"X-coPPeR-Token": get_session_token()}


def _client(app, base_url="http://127.0.0.1:8088", headers=None, token=True):
    hdrs = {} if headers is not None else {}
    if token:
        hdrs = {**_auth_headers(), **(headers or {})}
    elif headers is not None:
        hdrs = dict(headers)
    return TestClient(app, base_url=base_url, headers=hdrs)


def test_localhost_api_rejects_missing_token():
    from app.inference_server import app

    client = _client(app, token=False)
    resp = client.get("/api/models")
    assert resp.status_code == 401
    resp2 = client.post(
        "/api/protocol/apply",
        content=json.dumps({"path": "x", "edit_spec": {}}),
        headers={"Content-Type": "application/json"},
    )
    assert resp2.status_code == 401


def test_localhost_api_rejects_foreign_origin_and_host():
    from app.inference_server import app

    # Foreign Host header -> 403 even with a valid token.
    client = _client(app, base_url="http://evil.example", token=True)
    assert client.get("/api/models").status_code == 403
    assert client.get("/health").status_code == 403

    # Foreign Origin header -> 403.
    client = _client(app, token=True)
    resp = client.get("/api/models", headers={"Origin": "http://evil.example"})
    assert resp.status_code == 403
    resp = client.get(
        "/api/models", headers={"Origin": "http://127.0.0.1:8088"}
    )
    assert resp.status_code == 200

    # Missing token with valid loopback host, JSON content-type enforced.
    no_token = _client(app, token=False)
    resp = no_token.post(
        "/api/protocol/apply",
        content=json.dumps({"path": "x", "edit_spec": {}}),
        headers={"Content-Type": "text/plain"},
    )
    assert resp.status_code == 401


def test_simple_cors_post_cannot_apply_workspace_edit(monkeypatch):
    from app.inference_server import app

    monkeypatch.delenv("COPPER_ENABLE_HTTP_PASTE", raising=False)
    called = {"apply": False}

    import app.editor_bridge as bridge

    def _boom(text, **kwargs):
        called["apply"] = True
        return True

    monkeypatch.setattr(bridge, "apply_selection_replacement", _boom)

    # Attacker page: simple CORS POST (text/plain, foreign Origin, no token).
    attacker = _client(app, token=False)
    resp = attacker.post(
        "/api/workspace/apply",
        content=json.dumps({"text": "pwned"}),
        headers={
            "Origin": "http://evil.example",
            "Content-Type": "text/plain",
        },
    )
    assert resp.status_code in (401, 403, 415)
    assert called["apply"] is False

    # With token but wrong content type -> 415.
    mis_typed = _client(app, token=True)
    resp = mis_typed.post(
        "/api/workspace/apply",
        content=json.dumps({"text": "pwned"}),
        headers={"Content-Type": "text/plain"},
    )
    assert resp.status_code == 415

    # JSON with token but HTTP paste disabled -> 403.
    resp = _client(app, token=True).post(
        "/api/workspace/apply", json={"text": "pwned"}
    )
    assert resp.status_code == 403
    assert called["apply"] is False


def test_protocol_apply_rejects_path_outside_workspace(tmp_path):
    from app.workspace_app import app as protocol_app

    outside = tmp_path.parent / "wave1_outside_sentinel.md"
    outside.write_text("# Outside\n\nsecret\n", encoding="utf-8")
    before = outside.read_text(encoding="utf-8")

    bad_paths = [
        "../wave1_outside_sentinel.md",
        str(outside),
        "\\\\server\\share\\x.md",
        "\\\\?\\C:\\Windows\\win.ini",
        str(tmp_path / "CON.md"),
        str(tmp_path / "file.md:stream"),
    ]

    link = tmp_path / "link_out.md"
    try:
        os.symlink(outside, link)
        bad_paths.append(str(link))
    except (OSError, NotImplementedError):
        pass

    client = _client(protocol_app, token=True)
    for bad in bad_paths:
        resp = client.post(
            "/api/protocol/apply",
            json={
                "path": bad,
                "edit_spec": {
                    "operation": "replace",
                    "find": "secret",
                    "replace": "owned",
                },
            },
        )
        assert resp.status_code == 400, f"expected 400 for {bad!r}, got {resp.status_code}"
        assert resp.json().get("detail")

    assert outside.read_text(encoding="utf-8") == before


def test_model_router_rejects_arbitrary_endpoint_and_redirects(tmp_path, monkeypatch):
    from app.inference_server import _post_json_limited
    from app.model_router import ModelRouter

    router = ModelRouter(config_dir=tmp_path / "router_cfg")
    bad_urls = [
        "file:///etc/passwd",
        "ftp://127.0.0.1/v1",
        "http://user:pass@127.0.0.1:8080/v1",
        "http://169.254.169.254/latest/meta-data",
        "http://evil.example/v1",
        "javascript:alert(1)",
    ]
    for bad in bad_urls:
        with pytest.raises(ValueError):
            router.select_profile("copper-1b-gguf", endpoint_url=bad)

    # Remote host needs BOTH explicit allowlist and explicit consent.
    with pytest.raises(ValueError):
        router.select_profile(
            "copper-1b-gguf",
            endpoint_url="https://api.example.com/v1",
            allow_remote_egress=True,
        )
    monkeypatch.setenv("COPPER_ALLOWED_REMOTE_ENDPOINTS", "api.example.com")
    with pytest.raises(ValueError):
        router.select_profile(
            "copper-1b-gguf",
            endpoint_url="https://api.example.com/v1",
            allow_remote_egress=False,
        )
    result = router.select_profile(
        "copper-1b-gguf",
        endpoint_url="https://api.example.com/v1",
        allow_remote_egress=True,
    )
    assert result["success"] is True

    # Redirects are refused and requests disable automatic redirects.
    calls = []

    class FakeResponse:
        is_redirect = True
        status_code = 302

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=8192):
            return iter(())

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    import requests

    monkeypatch.setattr(requests, "post", fake_post)
    with pytest.raises(HTTPException) as exc_info:
        _post_json_limited("http://127.0.0.1:8080/v1/completions", {"prompt": "x"})
    assert exc_info.value.status_code == 502
    assert calls and calls[0][1]["allow_redirects"] is False
    assert calls[0][1]["timeout"] == (5, 30)


def test_model_router_no_consent_no_document_egress(tmp_path, monkeypatch):
    import app.inference_server as inf_mod
    import app.model_router as mr_mod
    import requests

    monkeypatch.setenv("COPPER_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.delenv("COPPER_ALLOW_REMOTE_EGRESS", raising=False)
    monkeypatch.setenv("LLAMA_CPP_URL", "http://evil.example/v1/completions")
    old_singleton = mr_mod._router
    mr_mod._router = None
    inf_mod._model_router = None

    called = {"post": False}

    def fake_post(*args, **kwargs):
        called["post"] = True
        raise AssertionError("outbound request must not happen without consent")

    monkeypatch.setattr(requests, "post", fake_post)
    try:
        with pytest.raises(HTTPException) as exc_info:
            inf_mod._run_llama_cpp_proxy("document text")
    finally:
        inf_mod._model_router = None
        mr_mod._router = old_singleton
    assert exc_info.value.status_code in (401, 403)
    assert called["post"] is False


def test_arc_bundle_escapes_powershell_paths(tmp_path):
    from app.model_router import ModelRouter

    evil_dir = tmp_path / "exports" / "bundle' ; Write-Host PWNED ; '"
    evil_dir.mkdir(parents=True)
    router = ModelRouter(config_dir=tmp_path / "bundle_cfg")
    result = router.generate_arc_a750_bundle(export_dir=str(evil_dir))
    script = Path(result["launch_script"]).read_text(encoding="utf-8")
    escaped = str(evil_dir).replace("'", "''")
    assert escaped in script
    assert str(evil_dir) not in script
    assert "Start-Process" in script
    manifest = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
    assert manifest["gguf_path"].endswith("copper-1b-q8_0.gguf")


def test_package_imports_inference_server():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import app.inference_server; import app.agent_runner; import app.workspace_app",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "COPPER_SESSION_TOKEN": "import-check-token"},
    )
    assert result.returncode == 0, result.stderr
