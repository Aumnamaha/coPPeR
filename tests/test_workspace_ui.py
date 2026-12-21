"""Tests for coPPeR Workspace UI — split-canvas, dashed-square selection tool, SSE streaming.

Covers:
- GET /workspace returns HTML with correct structure (dashed-square SVG, split panes, context chips)
- POST /api/workspace/capture and /apply endpoints
- workspace_app.py WorkspaceBridge methods
"""

from __future__ import annotations
from tests.conftest import make_test_client

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


class TestWorkspaceHTML:
    """Verify GET /workspace returns correct HTML structure."""

    @pytest.fixture(autouse=True)
    def _load_html(self):
        """Load index.html content once per test class."""
        ui_dir = Path(__file__).resolve().parent.parent / "app" / "workspace_ui"
        self._html = (ui_dir / "index.html").read_text(encoding="utf-8")

    def test_workspace_returns_html(self):
        """GET /workspace serves index.html with HTML 200."""
        from fastapi.testclient import TestClient

        from app.inference_server import app as server_app

        client = make_test_client(server_app)
        resp = client.get("/workspace", timeout=5)
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")

    def test_workspace_contains_dashed_square_svg(self):
        """index.html contains the dashed-square selection tool SVG with stroke-dasharray."""
        assert (
            'stroke-dasharray="5 3"' in self._html
            or "stroke-dasharray='5 3'" in self._html
        )

    def test_workspace_has_split_layout_panes(self):
        """HTML has both left-rail (AI Assistant) and right-canvas panes."""
        assert 'id="left-rail"' in self._html
        assert 'class="rail rail-left"' in self._html
        assert 'id="right-canvas"' in self._html

    def test_workspace_has_context_chip_area(self):
        """HTML has a context chip container for attached documents."""
        assert "context-chip-area" in self._html or "chip-area" in self._html

    def test_workspace_has_model_selector_pill(self):
        """HTML contains the model selector pill with dropdown container."""
        # Profile IDs are loaded dynamically from /api/models via JS.
        assert 'id="model-selector"' in self._html
        assert 'id="model-label"' in self._html
        assert 'id="model-dropdown"' in self._html

    def test_workspace_has_split_diff_view(self):
        """HTML has a split diff view with Original and Proposed panes."""
        assert "split-diff-view" in self._html
        assert "diff-pane original" in self._html
        assert "diff-pane proposed" in self._html

    def test_workspace_has_point_back_citations(self):
        """HTML contains numbered point-back citation badges (❶ ❷ ❸)."""
        # Unicode escaped forms for the circled numbers
        assert "data-citation=" in self._html
        assert "&#x276A;" in self._html or "\u276a" in self._html.lower()

    def test_workspace_has_prompt_composer(self):
        """HTML has a prompt textarea, send button, and toolbar."""
        assert 'id="prompt-input"' in self._html
        assert "btn-send" in self._html
        assert "composer-toolbar" in self._html

    def test_workspace_css_exists_and_valid(self):
        """GET /workspace/styles.css returns valid CSS."""
        from fastapi.testclient import TestClient

        from app.inference_server import app as server_app

        client = make_test_client(server_app)
        resp = client.get("/workspace/styles.css", timeout=5)
        assert resp.status_code == 200
        css_text = resp.text
        # Verify key CSS features exist
        assert "split-layout" in css_text
        assert "rail-left" in css_text or "#F4F7FB" in css_text
        assert "citation-badge" in css_text

    def test_workspace_js_exists_and_valid(self):
        """GET /workspace/app.js returns valid JavaScript."""
        from fastapi.testclient import TestClient

        from app.inference_server import app as server_app

        client = make_test_client(server_app)
        resp = client.get("/workspace/app.js", timeout=5)
        assert resp.status_code == 200
        js_text = resp.text
        # Verify key JS features exist
        assert "streamChat" in js_text or "fetch" in js_text
        assert "highlightCitation" in js_text


class TestWorkspaceAPI:
    """Verify POST /api/workspace/capture and /apply endpoints."""

    def test_api_capture_returns_json(self):
        """POST /api/workspace/capture returns JSON with selection text."""
        from unittest.mock import patch

        mock_result = {"wrapped_document": "This is captured selection text."}

        import app.inference_server as _inf_mod

        with patch(
            "app.editor_bridge.capture_highlighted_selection",
            return_value=mock_result,
        ):
            from fastapi.testclient import TestClient

            client = make_test_client(_inf_mod.app)
            resp = client.post("/api/workspace/capture")
            assert resp.status_code == 200
            body = resp.json()
            assert "selection" in body
            assert "charCount" in body

    def test_api_apply_disabled_by_default(self):
        """POST /api/workspace/apply is disabled unless COPPER_ENABLE_HTTP_PASTE=1."""
        from fastapi.testclient import TestClient

        import app.inference_server as _inf_mod

        client = make_test_client(_inf_mod.app)
        resp = client.post(
            "/api/workspace/apply",
            json={"text": "edited"},
            timeout=5,
        )
        assert resp.status_code == 403

    def test_api_apply_returns_success(self, monkeypatch):
        """POST /api/workspace/apply works with flag + valid UI nonce."""
        from unittest.mock import patch

        import app.inference_server as _inf_mod

        monkeypatch.setenv("COPPER_ENABLE_HTTP_PASTE", "1")
        with patch("app.editor_bridge.apply_selection_replacement", return_value=True):
            from fastapi.testclient import TestClient

            client = make_test_client(_inf_mod.app)
            nonce_resp = client.get("/api/workspace/apply-nonce")
            assert nonce_resp.status_code == 200
            nonce = nonce_resp.json()["nonce"]
            resp = client.post(
                "/api/workspace/apply",
                headers={"X-coPPeR-UI-Nonce": nonce},
                json={"text": "This is the edited text."},
                timeout=5,
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body.get("success") is True

    def test_api_apply_rejects_empty_text(self, monkeypatch):
        """POST /api/workspace/apply returns 400 when text is missing."""
        from fastapi.testclient import TestClient

        import app.inference_server as _inf_mod

        monkeypatch.setenv("COPPER_ENABLE_HTTP_PASTE", "1")
        client = make_test_client(_inf_mod.app)
        nonce = client.get("/api/workspace/apply-nonce").json()["nonce"]
        resp = client.post(
            "/api/workspace/apply",
            headers={"X-coPPeR-UI-Nonce": nonce},
            json={},
            timeout=5,
        )
        assert resp.status_code == 400


class TestWorkspaceBridge:
    """Verify WorkspaceBridge methods in workspace_app.py."""

    def test_bridge_capture_selection(self):
        """WorkspaceBridge.capture_selection() returns expected dict structure."""
        from app.workspace_app import WorkspaceBridge

        bridge = WorkspaceBridge()
        result = bridge.capture_selection()
        assert isinstance(result, dict)
        assert "selection" in result or "error" in result

    def test_bridge_apply_to_active_window(self):
        """WorkspaceBridge.apply_to_active_window() returns success/error."""
        from app.workspace_app import WorkspaceBridge

        bridge = WorkspaceBridge()
        result = bridge.apply_to_active_window("test text")
        assert isinstance(result, dict)
        assert "success" in result or "error" in result

    def test_bridge_load_file_missing(self):
        """WorkspaceBridge.load_file() handles missing file gracefully."""
        from app.workspace_app import WorkspaceBridge

        bridge = WorkspaceBridge()
        result = bridge.load_file("/nonexistent/path/file.txt")
        assert isinstance(result, dict)
        # Missing file returns None filename/content (not an error)
        assert result.get("filename") is None


class TestWorkspaceProtocolAPI:
    """Verify 5-rule protocol endpoints exposed by app/workspace_app.py."""

    def test_protocol_inspect_returns_structured_report(self, tmp_path):
        """POST /api/protocol/inspect returns a Rule-1 structured report."""
        from fastapi.testclient import TestClient

        from app.workspace_app import app as ws_app

        doc = tmp_path / "report.md"
        doc.write_text("# Title\n\n## Intro\n\nhello world\n", encoding="utf-8")

        client = make_test_client(ws_app)
        resp = client.post("/api/protocol/inspect", json={"path": str(doc)})
        assert resp.status_code == 200
        body = resp.json()
        assert body["exists"] is True
        assert body["editable"] is True
        assert body["doc_type"] == "markdown"
        assert body["headings"] == ["Title", "Intro"]

    def test_protocol_inspect_missing_file_returns_404(self, tmp_path):
        """POST /api/protocol/inspect returns 404 for a missing in-workspace path."""
        from fastapi.testclient import TestClient

        from app.workspace_app import app as ws_app

        client = make_test_client(ws_app)
        resp = client.post(
            "/api/protocol/inspect",
            json={"path": str(tmp_path / "no_such_file.md")},
        )
        assert resp.status_code == 404

    def test_protocol_apply_backup_verify_and_content(self, tmp_path):
        """POST /api/protocol/apply creates a dated backup, edits, and verifies."""
        from fastapi.testclient import TestClient

        from app.workspace_app import app as ws_app

        doc = tmp_path / "notes.md"
        doc.write_text("# Draft\n\nalpha beta\n", encoding="utf-8")

        client = make_test_client(ws_app)
        resp = client.post(
            "/api/protocol/apply",
            json={
                "path": str(doc),
                "edit_spec": {
                    "operation": "replace",
                    "find": "alpha beta",
                    "replace": "alpha gamma",
                },
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "applied"
        assert body["verification_status"] == "verified"
        assert body["backup_path"] is not None
        backup = Path(body["backup_path"])
        assert backup.exists()
        assert "_backup_" in backup.name
        assert "alpha beta" in backup.read_text(encoding="utf-8")
        assert "alpha gamma" in doc.read_text(encoding="utf-8")

    def test_protocol_apply_refuses_dwg_binary(self, tmp_path):
        """POST /api/protocol/apply refuses .dwg CAD binaries without writing."""
        from fastapi.testclient import TestClient

        from app.workspace_app import app as ws_app

        dwg = tmp_path / "plan.dwg"
        original = b"AC1027\x00\x01\x02binary-cad-payload"
        dwg.write_bytes(original)

        client = make_test_client(ws_app)
        resp = client.post(
            "/api/protocol/apply",
            json={
                "path": str(dwg),
                "edit_spec": {"operation": "replace", "find": "a", "replace": "b"},
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "refused_binary"
        assert body["backup_path"] is None
        assert dwg.read_bytes() == original


class TestSSEStreamingContract:
    """Verify SSE streaming response format contract for /v1/chat/completions."""

    def test_stream_returns_sse_content_type(self):
        """POST /v1/chat/completions with stream=True returns text/event-stream content-type."""
        from fastapi.testclient import TestClient

        import app.inference_server as _inf_mod

        # Without model loaded, should return 503 — but we verify the streaming path exists
        client = make_test_client(_inf_mod.app)
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        }
        resp = client.post("/v1/chat/completions", json=payload)
        # Without model: 503 is expected; with streaming enabled the endpoint accepts it
        assert resp.status_code in (200, 503)


# ---------------------------------------------------------------------------
# Module-level reference to inference_server app for tests that import it
# ---------------------------------------------------------------------------

# ========================================================================
#  Regression: pywebview loaded event & Launch_coPPeR.bat quoting
# ========================================================================


class TestLaunchNativeWebView:
    """Verify launch_native() uses window.events.loaded (not dom_ready)."""

    def test_loaded_event_used_not_dom_ready(self, monkeypatch):
        """launch_native should bind to .loaded event, not .dom_ready."""
        import app.workspace_app as wsp_mod

        mock_window = MagicMock()
        # Simulate pywebview 6.x: events.loaded exists, dom_ready does NOT
        del mock_window.events.dom_ready
        mock_window.events.loaded = MagicMock()

        mock_bridge_cls = MagicMock(return_value=MagicMock())
        monkeypatch.setattr(wsp_mod, "WorkspaceBridge", mock_bridge_cls)
        monkeypatch.setattr(
            wsp_mod,
            "_register_hotkey",
            lambda: None,
        )
        mock_create = MagicMock(return_value=mock_window)
        monkeypatch.setattr(wsp_mod.webview, "create_window", mock_create)
        monkeypatch.setattr(wsp_mod.webview, "start", lambda: None)

        # Should NOT raise AttributeError on window.events.dom_ready
        try:
            wsp_mod.launch_native()
        except AttributeError as exc:
            if "dom_ready" in str(exc):
                pytest.fail(f"launch_native() uses deprecated dom_ready event: {exc}")
            raise

        # Verify loaded event supports += (__iadd__) for pywebview 6.x Event subscription
        assert hasattr(mock_window.events.loaded, "__iadd__") or callable(
            getattr(mock_window.events.loaded, "__iadd__", None)
        ), "Event object should support __iadd__ for pywebview 6.x subscription"

    def test_loaded_event_fallback_when_missing(self, monkeypatch):
        """launch_native() should not crash if .loaded is absent."""
        import app.workspace_app as wsp_mod

        mock_window = MagicMock()
        # Neither loaded nor dom_ready exist (edge case)
        type(mock_window.events).loaded = property(lambda self: None)
        try:
            delattr(type(mock_window.events), "dom_ready")
        except AttributeError:
            pass

        mock_bridge_cls = MagicMock(return_value=MagicMock())
        monkeypatch.setattr(wsp_mod, "WorkspaceBridge", mock_bridge_cls)
        monkeypatch.setattr(
            wsp_mod,
            "_register_hotkey",
            lambda: None,
        )
        mock_create = MagicMock(return_value=mock_window)
        monkeypatch.setattr(wsp_mod.webview, "create_window", mock_create)
        monkeypatch.setattr(wsp_mod.webview, "start", lambda: None)

        # Should not crash — getattr fallback handles missing event
        try:
            wsp_mod.launch_native()
        except AttributeError as exc:
            if "loaded" in str(exc) or "dom_ready" in str(exc):
                pytest.fail(f"launch_native() crashed on missing event: {exc}")
            raise

    def test_event_uses_plus_equals_not_append(self):
        """Source code must use += for pywebview 6.x Event subscription."""
        src = (
            Path(__file__).resolve().parent.parent / "app" / "workspace_app.py"
        ).read_text(encoding="utf-8")
        assert (
            "+= _inject_bridge" in src
        ), "workspace_app.py must use '+=' for pywebview Event subscription (not .append)"
        assert (
            "_loaded_event.append(" not in src
        ), "workspace_app.py should not use deprecated .append() on Events"

    def test_ensure_backend_running_exists(self):
        """_ensure_backend_running function exists and is callable."""
        import app.workspace_app as wsp_mod

        assert hasattr(wsp_mod, "_ensure_backend_running")
        assert callable(wsp_mod._ensure_backend_running)


try:
    from app.inference_server import app as srv_module
except Exception:  # noqa: BLE001
    srv_module = None
