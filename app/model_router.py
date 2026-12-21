#!/usr/bin/env python3
r"""Pluggable model profile router for coPPeR v2.

Manages inference profiles persisted to workspace_notes/model_profiles.json:
  - copper-1b-local   (PyTorch CUDA/CPU on checkpoints/copper_1b_final)
  - copper-1b-gguf    (GGUF via llama-server / LM Studio at http://127.0.0.1:8080/v1)
  - qwen-35b-lan      (LAN Qwen endpoint at http://192.168.56.1:1234/v1)
  - byok-cloud        (Configurable OpenAI-compatible cloud endpoint, BYOK key)

Exposes list_profiles(), get_active_profile(), select_profile(), and generate_arc_a750_bundle().
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_LOCAL_DEFAULT_ENDPOINT = "http://127.0.0.1:8080"
_LOCAL_DEFAULT_PORT = 8080


def validate_endpoint_url(
    url: str,
    *,
    allow_remote_egress: bool = False,
) -> str:
    """Validate a model endpoint URL against SSRF and consent rules.

    Allows ``http``/``https`` only, rejects userinfo, and allows only the
    default local llama-server loopback endpoint ``http://127.0.0.1:8080``
    without consent. Other loopback ports and remote/LAN/cloud hosts are
    rejected unless the endpoint is allowlisted via
    ``COPPER_ALLOWED_REMOTE_ENDPOINTS`` AND the caller grants explicit
    remote-egress consent.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("endpoint_url is empty")
    candidate = url.strip()
    if any(ch in candidate for ch in ("\r", "\n", "\t", " ")):
        raise ValueError("endpoint_url contains whitespace or control characters")
    parsed = urlparse(candidate)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("endpoint_url must use http or https")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("endpoint_url must not include userinfo")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("endpoint_url is missing a host")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("endpoint_url has an invalid port") from exc
    normalized = candidate.rstrip("/")
    if (
        parsed.scheme == "http"
        and host == "127.0.0.1"
        and port == _LOCAL_DEFAULT_PORT
    ):
        return normalized
    if not allow_remote_egress:
        raise ValueError(
            "remote endpoint requires explicit user consent "
            "(allow_remote_egress=True)"
        )
    allowlist_raw = ",".join(
        os.environ.get(name, "")
        for name in (
            "COPPER_ALLOWED_REMOTE_ENDPOINTS",
            "COPPER_ALLOWED_REMOTE_HOSTS",
            "COPPER_ENDPOINT_ALLOWLIST",
        )
    )
    allowlist = {
        entry.strip().lower().rstrip("/")
        for entry in allowlist_raw.split(",")
        if entry.strip()
    }
    hostport = f"{host}:{port}" if port else host
    lower_url = normalized.lower()
    allowlisted = any(
        lower_url == entry
        or lower_url.startswith(entry + "/")
        or host == entry
        or hostport == entry
        for entry in allowlist
    )
    if not allowlisted:
        raise ValueError("remote endpoint host is not allowlisted")
    return normalized


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically in the same directory (tempfile + fsync + replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _ps_single_quote(value: str) -> str:
    """Escape a PowerShell single-quoted literal by doubling single quotes."""
    return "'" + value.replace("'", "''") + "'"

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

DEFAULT_PROFILES = [
    {
        "profile_id": "copper-1b-local",
        "label": "coPPeR-1B · Local",
        "backend": "pytorch",
        "endpoint_url": "",
        "model_name": "copper-1b-final",
        "description": "PyTorch CUDA/CPU inference from local checkpoint.",
    },
    {
        "profile_id": "copper-1b-gguf",
        "label": "coPPeR-1B · GGUF / Arc A750",
        "backend": "llamacpp",
        "endpoint_url": "http://127.0.0.1:8080/v1",
        "model_name": "copper-1b-q8_0.gguf",
        "description": "GGUF via llama-server / LM Studio (Intel Arc A750).",
    },
    {
        "profile_id": "qwen-35b-lan",
        "label": "Qwen-35B · LAN",
        "backend": "lmstudio",
        "endpoint_url": "http://192.168.56.1:1234/v1",
        "model_name": "qwen-35b",
        "description": "LAN Qwen endpoint via LM Studio.",
    },
    {
        "profile_id": "byok-cloud",
        "label": "BYOK Cloud · OpenAI-Compatible",
        "backend": "openai-compatible",
        "endpoint_url": "",
        "model_name": "",
        "description": "Custom OpenAI-compatible cloud endpoint (set BYOK key via env).",
    },
]

DEFAULT_ACTIVE = "copper-1b-local"


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class ModelProfile:
    """Represents one inference profile configuration."""

    profile_id: str
    label: str
    backend: str
    endpoint_url: str = ""
    model_name: str = ""
    description: str = ""
    active: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelRouterState:
    """Persisted state for the model router."""

    profiles: list[dict[str, Any]] = field(default_factory=list)
    active_profile_id: str = DEFAULT_ACTIVE
    updated_at: str = ""


# ---------------------------------------------------------------------------
# ModelRouter — Core engine
# ---------------------------------------------------------------------------


class ModelRouter:
    """Manages pluggable inference profiles with local persistence."""

    def __init__(self, config_dir: str | Path | None = None) -> None:
        if config_dir is None:
            from .artifact_store import DEFAULT_BASE_DIR

            config_dir = os.environ.get(
                "COPPER_WORKSPACE_DIR",
                str(Path(__file__).resolve().parent.parent / DEFAULT_BASE_DIR),
            )
        self.config_dir = Path(config_dir).resolve()
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self._config_path = self.config_dir / "model_profiles.json"
        self._lock = threading.RLock()
        self._state = self._load_state()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_state(self) -> ModelRouterState:
        """Load persisted state from disk, or initialize defaults."""
        if self._config_path.exists():
            try:
                data = json.loads(self._config_path.read_text())
                return ModelRouterState(
                    profiles=data.get("profiles", []),
                    active_profile_id=data.get("active_profile_id", DEFAULT_ACTIVE),
                    updated_at=datetime.now(UTC).isoformat(),
                )
            except (json.JSONDecodeError, KeyError):
                pass

        # Initialize with defaults
        state = ModelRouterState(
            profiles=[dict(p) for p in DEFAULT_PROFILES],
            active_profile_id=DEFAULT_ACTIVE,
            updated_at=datetime.now(UTC).isoformat(),
        )
        self._save_state(state)
        return state

    def _save_state(self, state: ModelRouterState | None = None) -> None:
        """Persist current state atomically under a thread lock."""
        with self._lock:
            if state is None:
                state = self._state
            data = {
                "profiles": state.profiles,
                "active_profile_id": state.active_profile_id,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            _atomic_write_text(self._config_path, json.dumps(data, indent=2))

    # ------------------------------------------------------------------
    # Profile CRUD
    # ------------------------------------------------------------------

    def list_profiles(self) -> list[dict[str, Any]]:
        """Return all configured profiles with active flag."""
        return [
            {**p, "active": p.get("profile_id") == self._state.active_profile_id}
            for p in self._state.profiles
        ]

    def get_active_profile(self) -> dict[str, Any] | None:
        """Return the currently active profile."""
        for p in self._state.profiles:
            if p.get("profile_id") == self._state.active_profile_id:
                return {**p, "active": True}
        return None

    def select_profile(
        self,
        profile_id: str,
        endpoint_url: str | None = None,
        model_name: str | None = None,
        allow_remote_egress: bool = False,
    ) -> dict[str, Any]:
        """Switch active profile, validating URL/consent before persisting."""
        with self._lock:
            target: dict[str, Any] | None = None
            for p in self._state.profiles:
                if p["profile_id"] == profile_id:
                    target = p
                    break
            if target is None:
                raise ValueError(f"Unknown profile: {profile_id}")

            effective_url = (
                endpoint_url
                if endpoint_url is not None
                else str(target.get("endpoint_url") or "")
            )
            normalized_url = ""
            if effective_url:
                normalized_url = validate_endpoint_url(
                    effective_url, allow_remote_egress=allow_remote_egress
                )

            target.setdefault("active", False)
            target["endpoint_url"] = normalized_url
            if model_name is not None:
                target["model_name"] = model_name
            target["allow_remote_egress"] = bool(allow_remote_egress)
            self._state.active_profile_id = profile_id

            for p in self._state.profiles:
                p["active"] = p.get("profile_id") == profile_id

            self._save_state()
            return {"success": True, "profile_id": profile_id}

    def get_profile(self, profile_id: str) -> dict[str, Any] | None:
        """Return a single profile by ID."""
        for p in self._state.profiles:
            if p.get("profile_id") == profile_id:
                return {
                    **p,
                    "active": p.get("profile_id") == self._state.active_profile_id,
                }
        return None

    # ------------------------------------------------------------------
    # Arc A750 Bundle Generation
    # ------------------------------------------------------------------

    def generate_arc_a750_bundle(
        self, export_dir: str | Path = "exports"
    ) -> dict[str, Any]:
        """Generate Intel Arc A750 deployment bundle manifest.

        Creates arc_a750_launch.ps1 and manifest.json in workspace_notes/.
        Verifies SHA256 of exports/copper-1b-q8_0.gguf when present.
        """

        try:
            from .document_protocol import (
                UnsafePathError,
                get_data_dir,
                validate_export_path,
            )
        except ImportError:  # imported as a top-level module
            from document_protocol import (  # type: ignore[no-redef]
                UnsafePathError,
                get_data_dir,
                validate_export_path,
            )
        export_target: str | Path = export_dir
        if str(export_dir).replace("\\", "/").rstrip("/") == "exports":
            export_target = get_data_dir() / "exports"
        try:
            export_root = validate_export_path(export_target, label="export_dir")
        except UnsafePathError as exc:
            raise ValueError(str(exc)) from exc
        export_path = export_root / "copper-1b-q8_0.gguf"
        gguf_hash: str | None = None

        if export_path.exists():
            sha256 = hashlib.sha256()
            with open(export_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha256.update(chunk)
            gguf_hash = sha256.hexdigest()

        bundle_dir = self.config_dir
        workspace_app_path = Path(__file__).resolve().parent / "workspace_app.py"
        quoted_model = _ps_single_quote(str(export_path))
        quoted_workspace = _ps_single_quote(str(workspace_app_path))
        launch_script = (
            "#!/usr/bin/env pwsh\n"
            "# coPPeR Intel Arc A750 Launcher (auto-generated)\n"
            "# GGUF model path is assigned to $modelPath below.\n"
            f'# SHA256: {gguf_hash or "N/A"}\n'
            "\n"
            'Write-Host "[coPPeR] Starting llama-server for Arc A750..." -ForegroundColor Cyan\n'
            '$env:COPPER_BACKEND = "llamacpp"\n'
            '$env:LLAMA_CPP_URL = "http://127.0.0.1:8080/v1"\n'
            "\n"
            "# Start llama-server in background\n"
            f"$modelPath = {quoted_model}\n"
            "Start-Process -WindowStyle Hidden -FilePath 'python' -ArgumentList "
            "@('-m', 'llama_cpp.server', '--model', $modelPath, "
            "'--host', '127.0.0.1', '--port', '8080')\n"
            "\n"
            "# Wait for server to be ready\n"
            "$max_wait = 30\n"
            "$i = 0\n"
            "while ($i -lt $max_wait) {\n"
            '    try { Invoke-RestMethod -Uri "http://127.0.0.1:8080/health" -ErrorAction Stop; break }\n'
            "    catch { Start-Sleep -Milliseconds 500; $i++ }\n"
            "}\n"
            "\n"
            "# Launch coPPeR workspace\n"
            f"$workspaceApp = {quoted_workspace}\n"
            "Start-Process -FilePath 'python' -ArgumentList @($workspaceApp)\n"
            'Write-Host "[coPPeR] Workspace launched." -ForegroundColor Green\n'
        )

        manifest = {
            "bundle_name": "copper-1b-arc-a750",
            "gguf_path": str(export_path),
            "gguf_sha256": gguf_hash,
            "endpoint_url": "http://127.0.0.1:8080/v1",
            "launch_script": "arc_a750_launch.ps1",
            "generated_at": datetime.now(UTC).isoformat(),
        }

        launch_path = bundle_dir / "arc_a750_launch.ps1"
        manifest_path = bundle_dir / "manifest.json"

        _atomic_write_text(launch_path, launch_script)
        _atomic_write_text(manifest_path, json.dumps(manifest, indent=2))

        return {
            "success": True,
            "bundle_dir": str(bundle_dir),
            "launch_script": str(launch_path),
            "manifest": manifest_path,
            "gguf_sha256": gguf_hash,
        }


# ---------------------------------------------------------------------------
# Singleton accessor (for inference_server lazy loading)
# ---------------------------------------------------------------------------

_router: ModelRouter | None = None


def get_model_router() -> ModelRouter:
    """Lazy-load the ModelRouter singleton."""
    global _router
    if _router is None:
        _router = ModelRouter()
    return _router
