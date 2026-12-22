"""Wave 4 Phase 4B tests: build/packaging script hardening (offline)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class TestSafeRmtree:
    def test_deletes_real_dir_inside_allowed_root(self, tmp_path):
        from scripts.build_windows_app import _safe_rmtree

        root = tmp_path / "build"
        root.mkdir()
        target = root / "dist"
        target.mkdir()
        (target / "file.txt").write_text("x", encoding="utf-8")
        assert _safe_rmtree(target, root) is True
        assert not target.exists()

    def test_missing_target_returns_true(self, tmp_path):
        from scripts.build_windows_app import _safe_rmtree

        root = tmp_path / "build"
        root.mkdir()
        target = root / "nope"
        assert _safe_rmtree(target, root) is True

    def test_refuses_target_equal_to_root(self, tmp_path):
        from scripts.build_windows_app import _safe_rmtree

        root = tmp_path / "build"
        root.mkdir()
        assert _safe_rmtree(root, root) is False
        assert root.exists()

    def test_refuses_target_outside_root(self, tmp_path):
        from scripts.build_windows_app import _safe_rmtree

        root = tmp_path / "build"
        root.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        assert _safe_rmtree(outside, root) is False
        assert outside.exists()

    def test_refuses_symlink(self, tmp_path, monkeypatch):
        from scripts.build_windows_app import _safe_rmtree

        root = tmp_path / "build"
        root.mkdir()
        target = root / "link"
        target.mkdir()
        # Force reparse-point detection.
        monkeypatch.setattr(Path, "is_symlink", lambda self: True)
        assert _safe_rmtree(target, root) is False

    def test_refuses_junction(self, tmp_path, monkeypatch):
        from scripts.build_windows_app import _safe_rmtree

        root = tmp_path / "build"
        root.mkdir()
        target = root / "junction"
        target.mkdir()

        class FakePath(Path):
            pass

        # Monkeypatch is_junction on Path instances via attribute.

        def fake_is_junction(self):
            return True

        monkeypatch.setattr(Path, "is_junction", fake_is_junction, raising=False)
        assert _safe_rmtree(target, root) is False


class TestRunStep:
    def test_timeout_returns_false(self, monkeypatch):
        import scripts.prepare_dataset as pd

        def raise_timeout(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd="x", timeout=1)

        monkeypatch.setattr(subprocess, "run", raise_timeout)
        ok = pd.run_step("label", ["echo", "hi"], timeout=1.0)
        assert ok is False

    def test_success_returns_true(self, monkeypatch):
        import scripts.prepare_dataset as pd

        class R:
            returncode = 0

        monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
        ok = pd.run_step("label", ["echo", "hi"])
        assert ok is True

    def test_failure_returns_false(self, monkeypatch):
        import scripts.prepare_dataset as pd

        class R:
            returncode = 2

        monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
        ok = pd.run_step("label", ["echo", "hi"])
        assert ok is False

    def test_skip_if_exists(self, tmp_path):
        import scripts.prepare_dataset as pd

        out = tmp_path / "out.txt"
        out.write_text("x", encoding="utf-8")
        ok = pd.run_step("label", ["false"], skip_if_exists=out)
        assert ok is True


class TestTeacherEndpointValidation:
    def test_protocol_validate_rejects_empty(self):
        import scripts.generate_protocol_sft as gps

        with pytest.raises(ValueError):
            gps._validate_teacher_endpoint("")
        with pytest.raises(ValueError):
            gps._validate_teacher_endpoint("   ")

    def test_protocol_validate_rejects_bad_scheme(self):
        import scripts.generate_protocol_sft as gps

        with pytest.raises(ValueError):
            gps._validate_teacher_endpoint("ftp://host/v1")
        with pytest.raises(ValueError):
            gps._validate_teacher_endpoint("host/v1")

    def test_protocol_validate_rejects_credentials(self):
        import scripts.generate_protocol_sft as gps

        with pytest.raises(ValueError):
            gps._validate_teacher_endpoint("http://user:pass@host/v1")

    def test_protocol_validate_rejects_missing_host(self):
        import scripts.generate_protocol_sft as gps

        with pytest.raises(ValueError):
            gps._validate_teacher_endpoint("http:///v1")

    def test_protocol_validate_strips_trailing_slash(self):
        import scripts.generate_protocol_sft as gps

        assert gps._validate_teacher_endpoint("http://host/v1/") == "http://host/v1"

    def test_synth_validate_returns_cleaned(self):
        import scripts.generate_synthetic_docs as gsd

        assert gsd._validate_teacher_endpoint("  http://host/v1  ") == "http://host/v1"

    def test_synth_validate_rejects_credentials(self):
        import scripts.generate_synthetic_docs as gsd

        with pytest.raises(ValueError):
            gsd._validate_teacher_endpoint("http://u:p@host/v1")


class TestNoRedirectHandler:
    def test_redirect_request_raises(self):
        import urllib.error
        import urllib.request

        import scripts.generate_protocol_sft as gps

        handler = gps._NoRedirectHandler()
        req = urllib.request.Request("http://host/v1/chat/completions", method="POST")
        try:
            handler.redirect_request(req, None, 302, "found", {}, "http://other/v1")
        except urllib.error.HTTPError as exc:
            assert exc.code == 302
        else:
            raise AssertionError("expected HTTPError on redirect")


class TestCallTeacher:
    def test_timeout_must_be_positive(self):
        import scripts.generate_protocol_sft as gps

        with pytest.raises(ValueError):
            gps.call_teacher("http://host/v1", "m", "hi", timeout=0)
        with pytest.raises(ValueError):
            gps.call_teacher("http://host/v1", "m", "hi", timeout=None)

    def test_bad_endpoint_raises(self):
        import scripts.generate_protocol_sft as gps

        with pytest.raises(ValueError):
            gps.call_teacher("ftp://host/v1", "m", "hi")

    def test_response_cap_enforced(self, monkeypatch):

        import scripts.generate_protocol_sft as gps

        big = b"x" * (gps.MAX_TEACHER_RESPONSE_BYTES + 10)

        class FakeResp:
            def __init__(self):
                self._data = big

            def read(self, n=-1):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class FakeOpener:
            def open(self, req, timeout=None):
                return FakeResp()

        monkeypatch.setattr(gps.urllib.request, "build_opener", lambda *a: FakeOpener())
        with pytest.raises(ValueError):
            gps.call_teacher("http://host/v1", "m", "hi")

    def test_success_parses_content(self, monkeypatch):
        import json as _json

        import scripts.generate_protocol_sft as gps

        payload = {"choices": [{"message": {"content": "hello world"}}]}

        class FakeResp:
            def read(self, n=-1):
                return _json.dumps(payload).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class FakeOpener:
            def open(self, req, timeout=None):
                return FakeResp()

        monkeypatch.setattr(gps.urllib.request, "build_opener", lambda *a: FakeOpener())
        assert gps.call_teacher("http://host/v1", "m", "hi") == "hello world"


class TestSyntheticTeacherContent:
    def test_returns_none_on_redirect(self, monkeypatch):
        import scripts.generate_synthetic_docs as gsd

        class FakeResp:
            is_redirect = True
            status_code = 302

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size=65536):
                return iter(())

            def close(self):
                pass

            def json(self):
                return {}

        import requests

        monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResp())
        args = type(
            "A", (), {"endpoint": "http://host/v1", "model": "m", "timeout": 10}
        )()
        assert gsd._teacher_content(args, 0) is None

    def test_returns_none_on_oversized(self, monkeypatch):
        import scripts.generate_synthetic_docs as gsd

        class FakeResp:
            is_redirect = False
            status_code = 200

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size=65536):
                yield b"x" * (gsd.MAX_TEACHER_RESPONSE_BYTES + 10)

            def close(self):
                pass

        import requests

        monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResp())
        args = type(
            "A", (), {"endpoint": "http://host/v1", "model": "m", "timeout": 10}
        )()
        assert gsd._teacher_content(args, 0) is None

    def test_returns_content_on_success(self, monkeypatch):
        import scripts.generate_synthetic_docs as gsd

        class FakeResp:
            is_redirect = False
            status_code = 200

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size=65536):
                import json as _json

                data = {"choices": [{"message": {"content": "x" * 500}}]}
                yield _json.dumps(data).encode("utf-8")

            def close(self):
                pass

        import requests

        monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResp())
        args = type(
            "A", (), {"endpoint": "http://host/v1", "model": "m", "timeout": 10}
        )()
        assert gsd._teacher_content(args, 0) is not None

    def test_bad_endpoint_returns_none(self, monkeypatch):
        import scripts.generate_synthetic_docs as gsd

        args = type(
            "A", (), {"endpoint": "ftp://host/v1", "model": "m", "timeout": 10}
        )()
        assert gsd._teacher_content(args, 0) is None


class TestSourceGuardsPhase4B:
    def test_train_copper_weights_only_true(self):
        src = (ROOT / "scripts" / "train_copper.py").read_text(encoding="utf-8")
        assert 'torch.load(ckpt_path / "trainer_state.pt", weights_only=True)' in src
        assert "weights_only=False" not in src

    def test_evaluate_copper_atomic_write(self):
        src = (ROOT / "scripts" / "evaluate_copper.py").read_text(encoding="utf-8")
        assert "atomic_write_text(out_path, json.dumps(report, indent=2)" in src
        assert 'with open(str(out_path), "w"' not in src

    def test_build_windows_safe_rmtree_present(self):
        src = (ROOT / "scripts" / "build_windows_app.py").read_text(encoding="utf-8")
        assert "def _safe_rmtree" in src
        assert '_safe_rmtree(dist_dir, root / "dist")' in src

    def test_generate_protocol_redirect_and_cap(self):
        src = (ROOT / "scripts" / "generate_protocol_sft.py").read_text(
            encoding="utf-8"
        )
        assert "allow_redirects=False" not in src  # uses urllib opener, not requests
        assert "MAX_TEACHER_RESPONSE_BYTES" in src
        assert "_NoRedirectHandler" in src
        assert "resp.read(MAX_TEACHER_RESPONSE_BYTES + 1)" in src

    def test_generate_synthetic_redirect_and_cap(self):
        src = (ROOT / "scripts" / "generate_synthetic_docs.py").read_text(
            encoding="utf-8"
        )
        assert "allow_redirects=False" in src
        assert "MAX_TEACHER_RESPONSE_BYTES" in src

    def test_prepare_dataset_timeout(self):
        src = (ROOT / "scripts" / "prepare_dataset.py").read_text(encoding="utf-8")
        assert "timeout=timeout" in src
        assert "subprocess.TimeoutExpired" in src
