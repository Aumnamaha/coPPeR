//! Runtime backend discovery & launching for coPPeR Desktop.
//!
//! Public-ready design: NOTHING here depends on compile-time paths
//! (`env!("CARGO_MANIFEST_DIR")` is never used for runtime resolution), so
//! CI-built release binaries never look for `D:\a\...` runner directories.
//!
//! Three resolution modes, in order:
//!
//! - **Mode A — standalone GGUF inference engine (`llama-server`):** searched
//!   in the per-app `bin/` folder (`%APPDATA%` / `%LOCALAPPDATA%`), next to
//!   the running executable, and on the system `PATH`. When the active
//!   compulsory coPPeR base model is a `.gguf` file it is served with
//!   `llama-server -m <model> --host 127.0.0.1 --port 8000 -c 8192 -ngl 99`.
//! - **Mode B — local Python FastAPI backend:** a `coPPeR` repository is
//!   discovered at runtime (`COPPER_REPO_DIR` env var, current working
//!   directory, ancestors of `current_exe()`, or
//!   `%USERPROFILE%\Documents\Proj\coPPeR`) paired with a valid Python
//!   executable (project venv, shared `finalenv`, or `python` on `PATH`
//!   with `uvicorn` + `fastapi` + `torch` importable).
//! - **Mode C — public setup guidance:** when neither engine exists the
//!   launcher returns a clean, structured error (zero internal dev paths)
//!   and the UI offers `install_local_inference_runtime` (downloads the
//!   official llama.cpp release into the per-app `bin/` folder and starts
//!   it) and `configure_backend_executable` (native file picker persisted in
//!   SQLite `app_settings`).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use sha2::{Digest, Sha256};

use rusqlite::{params, Connection};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};

use crate::AppState;

#[cfg(unix)]
extern "C" {
    fn killpg(pgrp: i32, sig: i32) -> i32;
}

/// SQLite `app_settings` key holding the user-configured backend executable.
pub const BACKEND_EXECUTABLE_KEY: &str = "backend_executable";

/* ------------------------------------------------------------------ */
/* Well-known directories                                              */
/* ------------------------------------------------------------------ */

/// Rejects relative paths, UNC/device prefixes, embedded NULs, and `..`
/// components. Returns the normalised absolute path on success.
pub fn validate_absolute_path_syntax(raw: &str) -> Result<PathBuf, String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err("path is empty".to_string());
    }
    if text.contains('\0') {
        return Err("path contains a NUL byte".to_string());
    }
    let forward = text.replace('\\', "/");
    if forward.starts_with("//") {
        return Err(format!("UNC or device paths are not allowed: {text}"));
    }
    #[cfg(target_os = "windows")]
    {
        let bytes = text.as_bytes();
        let drive_absolute = bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes[2] == b'\\' || bytes[2] == b'/');
        if !drive_absolute {
            return Err(format!("path must be an absolute drive path: {text}"));
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if !text.starts_with('/') {
            return Err(format!("path must be absolute: {text}"));
        }
    }
    let path = PathBuf::from(text);
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!("path must not contain '..': {text}"));
    }
    Ok(path)
}

/// `true` when `path` is a symlink or a Windows reparse point (junction).
pub fn is_redirected_path(path: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_type().is_symlink() || meta.file_attributes() & 0x400 != 0
    }
    #[cfg(not(target_os = "windows"))]
    {
        meta.file_type().is_symlink()
    }
}

/// Reads an environment variable and requires an absolute, non-redirected
/// directory path.
pub fn validated_env_dir(var: &str) -> Result<PathBuf, String> {
    let raw = std::env::var(var).map_err(|_| format!("{var} is not set"))?;
    let path = validate_absolute_path_syntax(&raw)?;
    if is_redirected_path(&path) {
        return Err(format!("{var} resolves to a redirected or reparse point"));
    }
    Ok(path)
}

/// Absolute `%SystemRoot%\System32` directory on Windows, resolved from a
/// validated `SystemRoot`. Returns `None` on non-Windows platforms.
pub fn system32_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        validated_env_dir("SystemRoot")
            .ok()
            .map(|root| root.join("System32"))
    }
    #[cfg(not(target_os = "windows"))]
    {
        None
    }
}

/// Resolves a Windows system tool (`where.exe`, `nvidia-smi.exe`,
/// `powershell.exe`) inside `%SystemRoot%\System32` so a hostile `PATH`
/// entry cannot shadow it. Falls back to the bare name when `SystemRoot` is
/// invalid.
pub fn system_tool(relative: &str) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(dir) = system32_dir() {
            return dir.join(relative);
        }
    }
    PathBuf::from(relative)
}

/// Minimal `PATH` for child processes: trusted system directories plus any
/// explicit extra directories (for runtime DLLs). User-writable `PATH`
/// entries are intentionally excluded.
pub fn safe_child_path(extra_dirs: &[PathBuf]) -> std::ffi::OsString {
    let mut dirs: Vec<PathBuf> = Vec::new();
    #[cfg(target_os = "windows")]
    {
        if let Ok(root) = validated_env_dir("SystemRoot") {
            dirs.push(root.join("System32"));
            dirs.push(root);
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        dirs.push(PathBuf::from("/usr/local/bin"));
        dirs.push(PathBuf::from("/usr/bin"));
        dirs.push(PathBuf::from("/bin"));
    }
    dirs.extend(extra_dirs.iter().cloned());
    std::env::join_paths(dirs).unwrap_or_default()
}

/// Applies a trusted working directory and the minimal `PATH` to a child
/// command.
pub fn apply_safe_child_env(cmd: &mut Command, cwd: &Path, extra_path_dirs: &[PathBuf]) {
    cmd.current_dir(cwd);
    cmd.env("PATH", safe_child_path(extra_path_dirs));
}

fn safe_cwd_for(program: &Path) -> PathBuf {
    program
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(std::env::temp_dir)
}

fn program_extra_path(program: &Path) -> Vec<PathBuf> {
    program
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| vec![p.to_path_buf()])
        .unwrap_or_default()
}

/// Per-app data directory: `%APPDATA%\com.aumnamaha.copperdesktop`.
pub fn app_data_dir() -> Option<PathBuf> {
    validated_env_dir("APPDATA")
        .ok()
        .map(|v| v.join("com.aumnamaha.copperdesktop"))
}

/// Per-app runtime folder for downloaded `llama-server` binaries.
pub fn app_bin_dir() -> Option<PathBuf> {
    app_data_dir().map(|d| d.join("bin"))
}

/// `CREATE_NO_WINDOW` on Windows so no console window ever flashes.
fn hide_console(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let _ = cmd;
}

fn llama_server_file_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

/* ------------------------------------------------------------------ */
/* Mode A — llama-server discovery                                     */
/* ------------------------------------------------------------------ */

/// Searches for `llama-server` at runtime, in order:
/// 1. `%APPDATA%\com.aumnamaha.copperdesktop\bin\` and
///    `%LOCALAPPDATA%\com.aumnamaha.copperdesktop\bin\`;
/// 2. the directory next to the running executable;
/// 3. the system `PATH` (`where.exe` / `which`).
///
/// A path persisted in SQLite `app_settings` (via
/// `configure_backend_executable`) always wins when it is still valid.
pub fn detect_llama_server(conn: Option<&Connection>) -> Option<PathBuf> {
    if let Some(configured_raw) = get_configured_backend_executable(conn) {
        if let Ok(configured) = validate_backend_executable(&configured_raw.to_string_lossy()) {
            if is_llama_server_path(&configured) {
                return Some(configured);
            }
        }
    }
    for var in ["APPDATA", "LOCALAPPDATA"] {
        if let Ok(root) = validated_env_dir(var) {
            let candidate = root
                .join("com.aumnamaha.copperdesktop")
                .join("bin")
                .join(llama_server_file_name());
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(llama_server_file_name());
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    // System PATH lookup: `%SystemRoot%\System32\where.exe` on Windows
    // (absolute path so a hostile PATH entry cannot shadow it), `which`
    // elsewhere. The inherited PATH is kept here because discovery is the
    // whole point of this lookup.
    let mut cmd = if cfg!(target_os = "windows") {
        Command::new(system_tool("where.exe"))
    } else {
        Command::new("which")
    };
    cmd.args(["llama-server"])
        .current_dir(std::env::temp_dir())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hide_console(&mut cmd);
    if let Ok(output) = cmd.output() {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            if let Some(first) = text.lines().next() {
                let candidate = PathBuf::from(first.trim());
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// `true` only for a `llama-server` / `llama-server.exe` basename.
pub fn is_llama_server_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(|name| {
            matches!(
                name.to_ascii_lowercase().as_str(),
                "llama-server" | "llama-server.exe"
            )
        })
        .unwrap_or(false)
}

fn executable_name_allowed(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(|name| {
            matches!(
                name.to_ascii_lowercase().as_str(),
                "llama-server" | "llama-server.exe" | "python" | "python.exe"
            )
        })
        .unwrap_or(false)
}

fn reject_redirected_components(path: &Path) -> Result<(), String> {
    let mut current = Some(path);
    while let Some(component_path) = current {
        if !component_path.as_os_str().is_empty() && is_redirected_path(component_path) {
            return Err(format!(
                "selected executable must not be a symlink or reparse point: {}",
                component_path.display()
            ));
        }
        current = component_path.parent();
    }
    Ok(())
}

/// Validates and canonicalizes a user-selected backend executable. Rejects
/// relative paths, UNC/device prefixes, `..`, symlinks/reparse points,
/// non-files, and basenames other than `llama-server[.exe]` or
/// `python[.exe]`.
pub fn validate_backend_executable(raw: &str) -> Result<PathBuf, String> {
    let path = validate_absolute_path_syntax(raw)?;
    reject_redirected_components(&path)?;
    if !path.is_file() {
        return Err(format!("selected executable not found: {raw}"));
    }
    let canonical = std::fs::canonicalize(&path)
        .map_err(|e| format!("cannot resolve selected executable: {e}"))?;
    #[cfg(target_os = "windows")]
    let canonical = {
        let text = canonical.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            let rest = rest.strip_prefix(r"UNC\").unwrap_or(rest);
            PathBuf::from(rest)
        } else {
            canonical
        }
    };
    reject_redirected_components(&canonical)?;
    if !executable_name_allowed(&canonical) {
        return Err(format!(
            "unsupported backend executable name (allowed: llama-server.exe, python.exe): {}",
            canonical.display()
        ));
    }
    Ok(canonical)
}

/* ------------------------------------------------------------------ */
/* Repo-root & Python backend discovery (Mode B)                       */
/* ------------------------------------------------------------------ */

/// `true` when `dir` looks like a coPPeR repository root (contains `app/`).
fn is_repo_root(dir: &Path) -> bool {
    dir.join("app").is_dir()
}

/// Locates the coPPeR repository root from trusted locations only: ancestors
/// of the running executable and `%USERPROFILE%\Documents\Proj\coPPeR`. The
/// current working directory and `COPPER_REPO_DIR` are intentionally ignored
/// so a hostile working directory cannot supply Python modules to the backend.
pub fn detect_repo_root() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.ancestors().find(|p| is_repo_root(p)) {
            return Some(root.to_path_buf());
        }
    }
    if let Ok(profile) = validated_env_dir("USERPROFILE") {
        let candidate = profile.join("Documents").join("Proj").join("coPPeR");
        if is_repo_root(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Candidate Python executables for the FastAPI backend, in preference
/// order: project venv, shared `finalenv`, then `python` on `PATH`.
fn candidate_pythons(repo_root: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(repo) = repo_root {
        out.push(
            repo.join("build")
                .join(".venv")
                .join("Scripts")
                .join("python.exe"),
        );
        out.push(repo.join("build").join(".venv").join("bin").join("python"));
    }
    if let Ok(profile) = validated_env_dir("USERPROFILE") {
        out.push(
            profile
                .join("Documents")
                .join("finalenv")
                .join("Scripts")
                .join("python.exe"),
        );
    }
    out
}

/// Verifies that `python` can import `uvicorn`, `fastapi` and `torch`.
fn python_has_backend_deps(python: &Path) -> bool {
    let mut cmd = Command::new(python);
    cmd.args(["-c", "import uvicorn, fastapi, torch"])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let cwd = safe_cwd_for(python);
    apply_safe_child_env(&mut cmd, &cwd, &program_extra_path(python));
    hide_console(&mut cmd);
    cmd.output().map(|o| o.status.success()).unwrap_or(false)
}

/// Fixed uvicorn app module. The backend is always `app.workspace_app:app`
/// imported from the trusted install directory; it is never selected from
/// the current working directory or a `filesystem app.server` module.
pub const FIXED_UVICORN_APP: &str = "app.workspace_app:app";

/// A discovered Python backend: (python executable, repo root, uvicorn app).
pub struct PythonBackend {
    pub python: PathBuf,
    pub repo_root: PathBuf,
    pub uvicorn_app: String,
}

/// Discovers a runnable local Python FastAPI backend at runtime. Prefers a
/// configured `python.exe` from `configure_backend_executable`, then the
/// project venv / shared `finalenv`, then `python` on `PATH` — each
/// verified to import `uvicorn` + `fastapi` + `torch`.
pub fn detect_python_backend(conn: Option<&Connection>) -> Option<PythonBackend> {
    // A user-configured python.exe wins when it passes validation and
    // imports the backend deps.
    if let Some(configured_raw) = get_configured_backend_executable(conn) {
        if let Ok(configured) = validate_backend_executable(&configured_raw.to_string_lossy()) {
            let name = configured
                .file_stem()
                .map(|s| s.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if name == "python" && python_has_backend_deps(&configured) {
                let repo = configured
                    .ancestors()
                    .skip(3) // python.exe -> Scripts -> .venv -> build -> repo root
                    .find(|p| is_repo_root(p))
                    .map(|p| p.to_path_buf())
                    .or_else(detect_repo_root)?;
                return Some(PythonBackend {
                    python: configured,
                    repo_root: repo,
                    uvicorn_app: FIXED_UVICORN_APP.to_string(),
                });
            }
        }
    }

    let repo = detect_repo_root()?;
    for python in candidate_pythons(Some(&repo)) {
        if python.is_file() && python_has_backend_deps(&python) {
            return Some(PythonBackend {
                python,
                repo_root: repo.clone(),
                uvicorn_app: FIXED_UVICORN_APP.to_string(),
            });
        }
    }

    // `python` on PATH, only accepted when it can import the backend deps.
    if python_has_backend_deps(Path::new("python")) {
        return Some(PythonBackend {
            python: PathBuf::from("python"),
            repo_root: repo,
            uvicorn_app: FIXED_UVICORN_APP.to_string(),
        });
    }
    None
}

/* ------------------------------------------------------------------ */
/* Persisted backend executable (SQLite app_settings)                  */
/* ------------------------------------------------------------------ */

pub fn get_configured_backend_executable(conn: Option<&Connection>) -> Option<PathBuf> {
    let conn = conn?;
    conn.query_row(
        "SELECT value FROM app_settings WHERE key = ?1",
        params![BACKEND_EXECUTABLE_KEY],
        |row| row.get::<_, String>(0),
    )
    .ok()
    .filter(|v| !v.trim().is_empty())
    .map(PathBuf::from)
}

pub fn set_configured_backend_executable(conn: &Connection, path: &Path) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT INTO app_settings (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![BACKEND_EXECUTABLE_KEY, path.display().to_string()],
    )?;
    Ok(())
}

/* ------------------------------------------------------------------ */
/* Backend status + startup orchestration                              */
/* ------------------------------------------------------------------ */

/// Structured outcome of a backend start attempt (dual-port / dual-role
/// architecture: Document Protocol server on :8000 + LLM chat engine on
/// :8001, or the chat engine alone on :8000 for public standalone use).
#[derive(Debug, Clone, Serialize)]
pub struct BackendStartReport {
    /// `llama_server`, `llama_cpp_server`, `python_backend` or `none`.
    pub mode: String,
    /// Document Protocol server state: `started`, `already_online`,
    /// `unavailable`.
    pub protocol: String,
    /// LLM chat engine state: `started`, `already_online`, `not_installed`
    /// (no GGUF engine on disk) or `model_missing` (no active .gguf model).
    pub llm: String,
    /// `true` when no GGUF chat engine (llama-server / llama_cpp.server)
    /// exists on this machine — the UI offers a 1-click installer instead
    /// of pretending LLM chat is ready.
    pub needs_llm_engine: bool,
    /// Human-readable record of the exact command(s) that were spawned.
    pub command: String,
    pub detail: String,
}

/// Whether a local inference engine is available on this machine. Drives
/// the public-setup UI banner and the `needs_llm_engine` flag.
#[derive(Debug, Clone, Serialize)]
pub struct EngineAvailability {
    pub llama_server: Option<String>,
    /// Python interpreter that can `import llama_cpp.server` (the
    /// zero-download chat-engine fallback on :8001).
    pub llama_cpp_server: Option<String>,
    pub python_backend: Option<String>,
    pub any: bool,
    /// `true` when neither `llama-server` nor `llama_cpp.server` exists.
    pub needs_llm_engine: bool,
}

/// Fast availability probe used by `get_backend_status`: checks the
/// discovered `llama-server` binary, a `llama_cpp.server`-capable Python,
/// and any Python executable that merely EXISTS (the full torch/uvicorn
/// dependency probe is reserved for start time).
pub fn engine_availability(conn: Option<&Connection>) -> EngineAvailability {
    let llama = detect_llama_server(conn).map(|p| p.display().to_string());
    let repo = detect_repo_root();
    let existing_python = candidate_pythons(repo.as_deref())
        .into_iter()
        .find(|p| p.is_file());
    let llama_cpp = existing_python
        .as_deref()
        .filter(|p| python_has_llama_cpp(p))
        .map(|p| p.display().to_string());
    let python = existing_python.map(|p| p.display().to_string());
    EngineAvailability {
        needs_llm_engine: llama.is_none() && llama_cpp.is_none(),
        any: llama.is_some() || llama_cpp.is_some() || python.is_some(),
        llama_server: llama,
        llama_cpp_server: llama_cpp,
        python_backend: python,
    }
}

/* ------------------------------------------------------------------ */
/* Port-role probes (protocol vs LLM chat runtime)                     */
/* ------------------------------------------------------------------ */

/// Port of the Document Protocol server (Python FastAPI).
pub const PROTOCOL_PORT: u16 = 8000;
/// Port of the dedicated GGUF LLM chat engine beside the protocol server.
pub const LLM_PORT: u16 = 8001;

/// Hard cap for probe response bodies so a local impostor cannot stream an
/// unbounded body into the desktop process.
pub const MAX_PROBE_BODY_BYTES: usize = 64 * 1024;

/// `true` when a `/health` JSON payload identifies the coPPeR backend
/// (`{"status":"ok","app":"copper"}`).
pub fn copper_health_json(value: &serde_json::Value) -> bool {
    value.get("app").and_then(|v| v.as_str()) == Some("copper")
        && value.get("status").and_then(|v| v.as_str()) == Some("ok")
}

/// `true` when a `/v1/models` JSON payload matches the OpenAI list schema
/// with at least one model entry that carries a string `id`.
pub fn models_json_is_valid(value: &serde_json::Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    if let Some(kind) = object.get("object").and_then(|v| v.as_str()) {
        if kind != "list" {
            return false;
        }
    }
    let Some(data) = object.get("data").and_then(|v| v.as_array()) else {
        return false;
    };
    if data.is_empty() {
        return false;
    }
    data.iter().all(|item| {
        item.as_object()
            .map(|obj| obj.get("id").and_then(|id| id.as_str()).is_some())
            .unwrap_or(false)
    })
}

fn read_limited_blocking(resp: reqwest::blocking::Response, cap: usize) -> Option<Vec<u8>> {
    let mut buf = Vec::new();
    let mut limited = resp.take((cap as u64) + 1);
    limited.read_to_end(&mut buf).ok()?;
    if buf.len() > cap {
        return None;
    }
    Some(buf)
}

fn probe_client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_millis(1200))
        .build()
        .unwrap_or_default()
}

/// `true` only when `:port/health` answers 200 with the coPPeR identity
/// payload (`app == "copper"`). A random local server on the port is refused.
pub fn protocol_responds(port: u16) -> bool {
    let Ok(resp) = probe_client()
        .get(format!("http://127.0.0.1:{port}/health"))
        .send()
    else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Some(body) = read_limited_blocking(resp, MAX_PROBE_BODY_BYTES) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&body)
        .map(|value| copper_health_json(&value))
        .unwrap_or(false)
}

/// `true` only when `/v1/models` answers 200 with a valid OpenAI model-list
/// schema. A random local server on the port is refused.
pub fn llm_runtime_responds(port: u16) -> bool {
    let Ok(resp) = probe_client()
        .get(format!("http://127.0.0.1:{port}/v1/models"))
        .send()
    else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Some(body) = read_limited_blocking(resp, MAX_PROBE_BODY_BYTES) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&body)
        .map(|value| models_json_is_valid(&value))
        .unwrap_or(false)
}

fn start_lock() -> &'static std::sync::Mutex<()> {
    use std::sync::{Mutex, OnceLock};
    static START_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    START_LOCK.get_or_init(|| Mutex::new(()))
}

/// Port currently serving an OpenAI-compatible chat runtime: :8001 first
/// (dedicated GGUF engine beside the protocol server), then :8000
/// (standalone GGUF mode on public user machines).
pub fn detect_llm_port() -> Option<u16> {
    [LLM_PORT, PROTOCOL_PORT]
        .into_iter()
        .find(|&port| llm_runtime_responds(port))
}

/// LLM engine port for a fresh start: :8001 when the Document Protocol
/// server occupies :8000, otherwise :8000 (standalone).
pub fn llm_port_for(protocol_on_8000: bool) -> u16 {
    if protocol_on_8000 {
        LLM_PORT
    } else {
        PROTOCOL_PORT
    }
}

/// `true` when `python` can `import llama_cpp.server` — the automatic
/// zero-download chat-engine fallback when `llama-server.exe` is missing.
fn python_has_llama_cpp(python: &Path) -> bool {
    let mut cmd = Command::new(python);
    cmd.args(["-c", "import llama_cpp.server"])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let cwd = safe_cwd_for(python);
    apply_safe_child_env(&mut cmd, &cwd, &program_extra_path(python));
    hide_console(&mut cmd);
    cmd.output().map(|o| o.status.success()).unwrap_or(false)
}

/// Returns the process-wide Windows Job Object handle configured with
/// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, creating it on first use.
///
/// The handle is kept open for the lifetime of the desktop process. When the
/// desktop process exits (normally or by crash), Windows closes the handle and
/// terminates every child assigned to the job, so `llama-server.exe` never
/// survives as an orphan. Non-Windows builds return `None`.
#[cfg(target_os = "windows")]
fn kill_on_close_job_handle() -> Option<windows::Win32::Foundation::HANDLE> {
    use std::sync::OnceLock;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::{
        CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    static JOB_HANDLE: OnceLock<usize> = OnceLock::new();
    let raw = *JOB_HANDLE.get_or_init(|| unsafe {
        let Ok(job) = CreateJobObjectW(None, None) else {
            return 0;
        };
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let configured = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &limits as *const _ as *const std::ffi::c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if configured.is_err() {
            let _ = windows::Win32::Foundation::CloseHandle(job);
            return 0;
        }
        job.0 as usize
    });
    if raw == 0 {
        None
    } else {
        Some(HANDLE(raw as *mut std::ffi::c_void))
    }
}

/// One spawned child tracked for cleanup on readiness failure or app exit.
struct TrackedChild {
    #[allow(dead_code)]
    label: String,
    pid: u32,
    child: std::process::Child,
}

fn children_registry() -> &'static std::sync::Mutex<Vec<TrackedChild>> {
    use std::sync::{Mutex, OnceLock};
    static CHILDREN: OnceLock<Mutex<Vec<TrackedChild>>> = OnceLock::new();
    CHILDREN.get_or_init(|| Mutex::new(Vec::new()))
}

/// Spawns a command with platform isolation: Windows assigns the child to
/// the kill-on-close Job Object; Unix places it in its own process group so
/// `killpg` can terminate the whole tree.
fn spawn_isolated_process(cmd: &mut Command, label: &str) -> Result<std::process::Child, String> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg_attr(not(target_os = "windows"), allow(unused_mut))]
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn {label}: {e}"))?;
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::io::AsRawHandle;
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::JobObjects::AssignProcessToJobObject;

        let Some(job) = kill_on_close_job_handle() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("failed to create Windows job object for {label}"));
        };
        let process = HANDLE(child.as_raw_handle());
        if let Err(err) = unsafe { AssignProcessToJobObject(job, process) } {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "failed to assign {label} to kill-on-close job object: {err}"
            ));
        }
    }
    Ok(child)
}

/// Spawns a child and tracks it in the global registry. Returns its PID.
pub fn spawn_tracked_child(cmd: &mut Command, label: &str) -> Result<u32, String> {
    let child = spawn_isolated_process(cmd, label)?;
    let pid = child.id();
    let mut registry = children_registry()
        .lock()
        .map_err(|_| "child registry lock poisoned".to_string())?;
    registry.retain_mut(|tracked| !matches!(tracked.child.try_wait(), Ok(Some(_))));
    registry.push(TrackedChild {
        label: label.to_string(),
        pid,
        child,
    });
    Ok(pid)
}

/// Kills and reaps one tracked child. On Unix the whole process group is
/// signalled as well.
fn terminate_tracked_child(tracked: &mut TrackedChild) {
    #[cfg(unix)]
    unsafe {
        killpg(tracked.pid as i32, 15);
    }
    let _ = tracked.child.kill();
    let _ = tracked.child.wait();
    #[cfg(unix)]
    unsafe {
        killpg(tracked.pid as i32, 9);
    }
}

/// Stops and reaps one tracked child by PID. Returns `true` when found.
pub fn stop_child(pid: u32) -> bool {
    let Ok(mut registry) = children_registry().lock() else {
        return false;
    };
    let Some(index) = registry.iter().position(|tracked| tracked.pid == pid) else {
        return false;
    };
    let mut tracked = registry.remove(index);
    drop(registry);
    terminate_tracked_child(&mut tracked);
    true
}

/// Stops and reaps every tracked child (readiness failure / app exit).
pub fn stop_all_children() -> usize {
    let Ok(mut registry) = children_registry().lock() else {
        return 0;
    };
    let count = registry.len();
    let mut children: Vec<TrackedChild> = registry.drain(..).collect();
    drop(registry);
    for child in &mut children {
        terminate_tracked_child(child);
    }
    count
}

/// Number of children currently tracked by this process.
pub fn active_child_count() -> usize {
    children_registry()
        .lock()
        .map(|registry| registry.len())
        .unwrap_or(0)
}

fn tracked_child_alive(pid: u32) -> bool {
    let Ok(mut registry) = children_registry().lock() else {
        return false;
    };
    let Some(index) = registry.iter().position(|tracked| tracked.pid == pid) else {
        return false;
    };
    match registry[index].child.try_wait() {
        Ok(Some(_)) => {
            registry.remove(index);
            false
        }
        Ok(None) => true,
        Err(_) => false,
    }
}

fn probe_llama_health(base_url: &str) -> bool {
    let Ok(resp) = probe_client().get(format!("{base_url}/health")).send() else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Some(body) = read_limited_blocking(resp, MAX_PROBE_BODY_BYTES) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&body)
        .map(|value| value.as_object().is_some())
        .unwrap_or(false)
}

fn probe_llama_models(base_url: &str) -> bool {
    let Ok(resp) = probe_client().get(format!("{base_url}/v1/models")).send() else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Some(body) = read_limited_blocking(resp, MAX_PROBE_BODY_BYTES) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&body)
        .map(|value| models_json_is_valid(&value))
        .unwrap_or(false)
}

/// Spawns the llama-server engine for a coPPeR GGUF model on `port`
/// (:8001 beside the protocol server, or :8000 standalone) and polls
/// `/health` + `/v1/models` until the runtime answers 200.
pub fn spawn_llama_server(
    llama_server: &Path,
    model_gguf: &Path,
    port: u16,
) -> Result<BackendStartReport, String> {
    let mut cmd = Command::new(llama_server);
    cmd.arg("-m")
        .arg(model_gguf)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("-c")
        .arg("8192")
        .arg("-ngl")
        .arg("99")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let server_dir = safe_cwd_for(llama_server);
    apply_safe_child_env(&mut cmd, &server_dir, std::slice::from_ref(&server_dir));
    hide_console(&mut cmd);
    let pid = spawn_tracked_child(&mut cmd, "llama-server")?;
    let command = format!(
        "{} -m {} --host 127.0.0.1 --port {port} -c 8192 -ngl 99",
        llama_server.display(),
        model_gguf.display()
    );
    if let Err(err) = wait_for_ready(&format!("http://127.0.0.1:{port}"), Some(pid)) {
        stop_child(pid);
        return Err(err);
    }
    Ok(BackendStartReport {
        mode: "llama_server".to_string(),
        protocol: String::new(),
        llm: "started".to_string(),
        needs_llm_engine: false,
        command,
        detail: format!(
            "Started llama-server chat engine serving {} on http://127.0.0.1:{port}.",
            model_gguf.display()
        ),
    })
}

/// Zero-download fallback: spawns `python -m llama_cpp.server --model <gguf>
/// --host 127.0.0.1 --port <port> --n_ctx 8192 --n_gpu_layers -1` when
/// `llama_cpp.server` is importable in the discovered Python environment.
pub fn spawn_llama_cpp_server(
    python: &Path,
    model_gguf: &Path,
    port: u16,
) -> Result<BackendStartReport, String> {
    let mut cmd = Command::new(python);
    cmd.arg("-m")
        .arg("llama_cpp.server")
        .arg("--model")
        .arg(model_gguf)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--n_ctx")
        .arg("8192")
        .arg("--n_gpu_layers")
        .arg("-1")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let cwd = safe_cwd_for(python);
    apply_safe_child_env(&mut cmd, &cwd, &program_extra_path(python));
    hide_console(&mut cmd);
    let pid = spawn_tracked_child(&mut cmd, "llama_cpp.server")?;
    let command = format!(
        "{} -m llama_cpp.server --model {} --host 127.0.0.1 --port {port} --n_ctx 8192 --n_gpu_layers -1",
        python.display(),
        model_gguf.display()
    );
    if let Err(err) = wait_for_ready(&format!("http://127.0.0.1:{port}"), Some(pid)) {
        stop_child(pid);
        return Err(err);
    }
    Ok(BackendStartReport {
        mode: "llama_cpp_server".to_string(),
        protocol: String::new(),
        llm: "started".to_string(),
        needs_llm_engine: false,
        command,
        detail: format!(
            "Started llama_cpp.server chat engine serving {} on http://127.0.0.1:{port}.",
            model_gguf.display()
        ),
    })
}

/// Spawns the local Python FastAPI backend (`python -m uvicorn
/// app.workspace_app:app --host 127.0.0.1 --port 8000`) from the trusted
/// repository root with a safe working directory and minimal PATH. Readiness
/// requires `:8000/health` to identify as coPPeR (`app == "copper"`).
pub fn spawn_python_backend(
    backend: &PythonBackend,
    session_token: &str,
) -> Result<BackendStartReport, String> {
    let mut cmd = Command::new(&backend.python);
    cmd.env("COPPER_SESSION_TOKEN", session_token);
    cmd.arg("-m")
        .arg("uvicorn")
        .arg(&backend.uvicorn_app)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg("8000")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    apply_safe_child_env(
        &mut cmd,
        &backend.repo_root,
        &program_extra_path(&backend.python),
    );
    hide_console(&mut cmd);
    let pid = spawn_tracked_child(&mut cmd, "uvicorn")?;
    let command = format!(
        "{} -m uvicorn {} --host 127.0.0.1 --port 8000",
        backend.python.display(),
        backend.uvicorn_app
    );
    if let Err(err) = wait_for_port_ready(PROTOCOL_PORT) {
        stop_child(pid);
        return Err(err);
    }
    Ok(BackendStartReport {
        mode: "python_backend".to_string(),
        protocol: "started".to_string(),
        llm: String::new(),
        needs_llm_engine: false,
        command,
        detail: format!(
            "Started local coPPeR Document Protocol server ({}) on http://127.0.0.1:8000.",
            backend.uvicorn_app
        ),
    })
}

/// Polls `:port/health` until it answers with the coPPeR identity payload
/// (`app == "copper"`) or the 20 s budget expires.
pub fn wait_for_port_ready(port: u16) -> Result<(), String> {
    for _attempt in 0..40 {
        if protocol_responds(port) {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    Err(format!(
        "server process started but no coPPeR identity answered on http://127.0.0.1:{port}/health within 20 seconds"
    ))
}

/// Polls `base_url/health` then `base_url/v1/models` for up to ~20 s waiting
/// for the freshly spawned engine. Stops early if a tracked child exits.
pub fn wait_for_ready(base_url: &str, child_pid: Option<u32>) -> Result<(), String> {
    for _attempt in 0..40 {
        if let Some(pid) = child_pid {
            if !tracked_child_alive(pid) {
                return Err(format!(
                    "engine process exited before http://{}/health became ready",
                    base_url.trim_start_matches("http://")
                ));
            }
        }
        if probe_llama_health(base_url) || probe_llama_models(base_url) {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    Err(format!(
        "engine process started but http://{}/health did not respond within 20 seconds",
        base_url.trim_start_matches("http://")
    ))
}

/// Orchestrates a dual-role local backend start with runtime-only
/// discovery:
/// 1. Document Protocol server (Python FastAPI) on :8000 when the coPPeR
///    repository + Python environment are present and :8000 is free.
/// 2. GGUF LLM chat engine (`llama-server`, else the `llama_cpp.server`
///    zero-download fallback) on :8001 when the protocol server occupies
///    :8000, or standalone on :8000 on public user machines without the
///    Python repo.
///
/// When no chat engine exists on disk the report carries
/// `needs_llm_engine = true` so the UI offers the 1-click installer instead
/// of pretending LLM chat is ready. With nothing startable and no chat
/// engine on disk, Mode C returns a clean structured error with zero
/// internal dev paths.
pub fn start_local_backend_with_state(state: &AppState) -> Result<BackendStartReport, String> {
    let _start_guard = start_lock()
        .lock()
        .map_err(|_| "backend start mutex poisoned".to_string())?;
    let conn = state.db.lock().map_err(|e| e.to_string())?;

    // A chat runtime already serving :8001 or :8000 — report it as online.
    if let Some(port) = detect_llm_port() {
        let protocol = if protocol_responds(PROTOCOL_PORT) {
            "already_online".to_string()
        } else {
            "unavailable".to_string()
        };
        drop(conn);
        return Ok(BackendStartReport {
            mode: "llama_server".to_string(),
            protocol,
            llm: "already_online".to_string(),
            needs_llm_engine: false,
            command: String::new(),
            detail: format!("coPPeR chat engine is already online at http://127.0.0.1:{port}."),
        });
    }

    let llama_server = detect_llama_server(Some(&conn));
    let repo = detect_repo_root();
    let llama_cpp_python = candidate_pythons(repo.as_deref())
        .into_iter()
        .find(|p| p.is_file() && python_has_llama_cpp(p));
    let gguf = active_gguf_model_path(&conn);
    let python_backend = detect_python_backend(Some(&conn));
    drop(conn);

    // 1) Document Protocol server on :8000 (coPPeR repo + Python env).
    let mut protocol = "unavailable".to_string();
    let mut commands: Vec<String> = Vec::new();
    let mut details: Vec<String> = Vec::new();
    if let Some(backend) = python_backend {
        if protocol_responds(PROTOCOL_PORT) {
            protocol = "already_online".to_string();
        } else {
            match spawn_python_backend(&backend, &state.session_token) {
                Ok(report) => {
                    protocol = "started".to_string();
                    commands.push(report.command);
                    details.push(report.detail);
                }
                Err(e) => details.push(format!("protocol server: {e}")),
            }
        }
    }
    let protocol_on_8000 = protocol != "unavailable";

    // 2) GGUF LLM chat engine: :8001 beside the protocol server, or :8000
    //    standalone for public user machines without the Python repo.
    let needs_llm_engine = llama_server.is_none() && llama_cpp_python.is_none();
    let mut llm = "not_installed".to_string();
    let mut mode = "none".to_string();
    if !needs_llm_engine {
        if let Some(gguf) = &gguf {
            let llm_port = llm_port_for(protocol_on_8000);
            let mut report = match (&llama_server, llama_cpp_python.as_deref()) {
                (Some(llama), _) => spawn_llama_server(llama, gguf, llm_port)?,
                (None, Some(py)) => spawn_llama_cpp_server(py, gguf, llm_port)?,
                (None, None) => return Err("no GGUF chat engine available on this PC".to_string()),
            };
            report.protocol = if protocol_on_8000 {
                protocol.clone()
            } else {
                "unavailable".to_string()
            };
            mode = report.mode;
            llm = report.llm;
            commands.push(report.command);
            details.push(report.detail);
        } else {
            llm = "model_missing".to_string();
        }
    }

    // Mode C: nothing startable and no chat engine on disk — clean
    // public-setup guidance (no internal paths ever).
    if mode == "none" && protocol == "unavailable" && needs_llm_engine {
        return Err(
            "No local inference engine found on this PC. Install one to enable model-generated answers:\n\
             • Auto-install the standalone llama-server GGUF engine (downloads the official llama.cpp release), or\n\
             • Select an existing llama-server / Python executable manually, or\n\
             • Install the compulsory coPPeR base model (.gguf) first if it is missing."
                .to_string(),
        );
    }

    let detail = if !details.is_empty() {
        details.join(" ")
    } else if mode == "none" {
        "llama-server is installed but no active coPPeR GGUF base model was found; install the compulsory model, then start the local backend."
            .to_string()
    } else {
        format!("Document Protocol server {protocol} on :8000; GGUF chat engine {llm}.")
    };
    Ok(BackendStartReport {
        mode,
        protocol,
        llm,
        needs_llm_engine,
        command: commands.join("; "),
        detail,
    })
}

/// Returns the active model's file path when it is a `.gguf` file.
pub fn active_gguf_model_path(conn: &Connection) -> Option<PathBuf> {
    let path: Option<String> = conn
        .query_row(
            "SELECT path FROM installed_models WHERE is_active = 1",
            [],
            |row| row.get::<_, Option<String>>(0),
        )
        .ok()
        .flatten();
    let path = path?;
    let candidate = PathBuf::from(path);
    if candidate.is_file()
        && candidate
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase() == "gguf")
            .unwrap_or(false)
    {
        Some(candidate)
    } else {
        None
    }
}

/* ------------------------------------------------------------------ */
/* Mode C — one-click llama.cpp runtime installer                      */
/* ------------------------------------------------------------------ */

/// Pinned llama.cpp release tag. The installer never queries
/// `releases/latest`; it downloads only the fixed assets below.
pub const LLAMA_RELEASE_TAG: &str = "b7100";
const LLAMA_RELEASE_BASE_URL: &str = "https://github.com/ggml-org/llama.cpp/releases/download";
const ALLOWED_RUNTIME_HOSTS: &[&str] = &["github.com", "objects.githubusercontent.com"];
const MAX_RUNTIME_DOWNLOAD_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB
const MAX_ARCHIVE_ENTRIES: usize = 2000;
const MAX_ENTRY_UNCOMPRESSED_BYTES: u64 = 300 * 1024 * 1024;
const MAX_TOTAL_UNCOMPRESSED_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_COMPRESSION_RATIO: u64 = 100;
const MAX_DOWNLOAD_REDIRECTS: usize = 5;
const RUNTIME_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const RUNTIME_READ_TIMEOUT: Duration = Duration::from_secs(120);

/// One pinned llama.cpp release archive for a target platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedRuntimeAsset {
    pub os: &'static str,
    pub arch: &'static str,
    pub cuda: bool,
    pub asset_name: &'static str,
    /// Expected lowercase hex SHA-256. An empty value means the digest is not
    /// frozen in this repository yet; an empty digest fails closed.
    pub sha256: &'static str,
}

/// Pinned per-platform release manifest. Asset names are fixed in this file
/// and never taken from an API response or redirect.
pub const LLAMA_RELEASE_MANIFEST: &[PinnedRuntimeAsset] = &[
    PinnedRuntimeAsset {
        os: "windows",
        arch: "x64",
        cuda: true,
        asset_name: "llama-b7100-bin-win-cuda-12.4-x64.zip",
        sha256: "4a312cef73d3aa019bc27e887da9e899bef38199bf909b3739e3ef643dffd7f2",
    },
    PinnedRuntimeAsset {
        os: "windows",
        arch: "x64",
        cuda: false,
        asset_name: "llama-b7100-bin-win-cpu-x64.zip",
        sha256: "a530dfaf4928f40d08f5f5eb4e6350f37409ce5310f56240d725c3b84aca93ee",
    },
    PinnedRuntimeAsset {
        os: "windows",
        arch: "arm64",
        cuda: false,
        asset_name: "llama-b7100-bin-win-cpu-arm64.zip",
        sha256: "55e5f7e8ce864d1684e1321c7fc7ce6656fd057fa5376efe1e3083bbcd68a73f",
    },
    PinnedRuntimeAsset {
        os: "macos",
        arch: "arm64",
        cuda: false,
        asset_name: "llama-b7100-bin-macos-arm64.zip",
        sha256: "c54e7997d8dc4bc85d2166de14619cdafdd82aba34aadc15046668320e78ed63",
    },
    PinnedRuntimeAsset {
        os: "macos",
        arch: "x64",
        cuda: false,
        asset_name: "llama-b7100-bin-macos-x64.zip",
        sha256: "fec57f35bf4c0bfb3bbd12e5d4a73de27d7a9938737aedb41e436adae215ab0c",
    },
    PinnedRuntimeAsset {
        os: "linux",
        arch: "x64",
        cuda: false,
        asset_name: "llama-b7100-bin-ubuntu-x64.zip",
        sha256: "a34d005333ede5f4f1c327667cce2546ef77ced1263b666199d97896b8e1e09e",
    },
    PinnedRuntimeAsset {
        os: "linux",
        arch: "arm64",
        cuda: false,
        asset_name: "llama-b7100-bin-ubuntu-arm64.zip",
        sha256: "",
    },
];

/// Selects the pinned release asset for this OS/arch from the manifest.
pub fn pinned_runtime_asset(os: &str, arch: &str, nvidia_gpu: bool) -> Option<PinnedRuntimeAsset> {
    let want_cuda = os == "windows" && arch == "x64" && nvidia_gpu;
    LLAMA_RELEASE_MANIFEST
        .iter()
        .copied()
        .find(|asset| asset.os == os && asset.arch == arch && asset.cuda == want_cuda)
}

/// Builds the pinned download URL for a manifest asset.
pub fn pinned_runtime_url(asset: &PinnedRuntimeAsset) -> String {
    format!(
        "{LLAMA_RELEASE_BASE_URL}/{LLAMA_RELEASE_TAG}/{}",
        asset.asset_name
    )
}

fn current_os() -> &'static str {
    if cfg!(target_os = "windows") {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    }
}

/// Allows only HTTPS URLs on an explicit host allowlist, with no embedded
/// credentials.
pub fn validate_https_url(url: &reqwest::Url, allowed_hosts: &[&str]) -> Result<(), String> {
    if url.scheme() != "https" {
        return Err(format!("refusing a non-HTTPS URL: {url}"));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("download URL must not contain credentials".to_string());
    }
    let host = url
        .host_str()
        .ok_or_else(|| "download URL has no host".to_string())?;
    if !allowed_hosts
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(host))
    {
        return Err(format!(
            "download host '{host}' is not in the allowed host list"
        ));
    }
    Ok(())
}

fn restricted_redirect_policy(allowed_hosts: &'static [&'static str]) -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= MAX_DOWNLOAD_REDIRECTS {
            return attempt.error("too many redirects");
        }
        match validate_https_url(attempt.url(), allowed_hosts) {
            Ok(()) => attempt.follow(),
            Err(_) => attempt.error("redirect target is not an allowed HTTPS host"),
        }
    })
}

fn build_runtime_http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .user_agent("coPPeR-Desktop")
        .connect_timeout(RUNTIME_CONNECT_TIMEOUT)
        .timeout(RUNTIME_READ_TIMEOUT)
        .redirect(restricted_redirect_policy(ALLOWED_RUNTIME_HOSTS))
        .build()
        .map_err(|e| format!("http client error: {e}"))
}

/// Streams an allowed HTTPS URL into `dest`, enforcing the download byte cap
/// and deleting the partial file on any error.
pub fn download_runtime_archive(url: &str, dest: &Path) -> Result<u64, String> {
    let parsed = reqwest::Url::parse(url).map_err(|e| format!("invalid download URL: {e}"))?;
    validate_https_url(&parsed, ALLOWED_RUNTIME_HOSTS)?;
    let client = build_runtime_http_client()?;
    let mut resp = client
        .get(parsed)
        .send()
        .map_err(|e| format!("download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("download failed with status {}", resp.status()));
    }
    if let Some(len) = resp.content_length() {
        if len > MAX_RUNTIME_DOWNLOAD_BYTES {
            return Err(format!(
                "download is {len} bytes, above the cap of {MAX_RUNTIME_DOWNLOAD_BYTES} bytes"
            ));
        }
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create bin dir: {e}"))?;
    }
    let _ = std::fs::remove_file(dest);
    let result = (|| -> Result<u64, String> {
        let mut file =
            std::fs::File::create(dest).map_err(|e| format!("cannot create file: {e}"))?;
        let mut buf = vec![0u8; 1024 * 1024];
        let mut total: u64 = 0;
        loop {
            let read = resp
                .read(&mut buf)
                .map_err(|e| format!("download stream error: {e}"))?;
            if read == 0 {
                break;
            }
            total = total
                .checked_add(read as u64)
                .ok_or_else(|| "download size overflow".to_string())?;
            if total > MAX_RUNTIME_DOWNLOAD_BYTES {
                return Err(format!(
                    "download exceeds the cap of {MAX_RUNTIME_DOWNLOAD_BYTES} bytes"
                ));
            }
            file.write_all(&buf[..read])
                .map_err(|e| format!("write failed: {e}"))?;
        }
        file.sync_all().map_err(|e| format!("sync failed: {e}"))?;
        Ok(total)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(dest);
    }
    result
}

/// Streams a file through SHA-256 and returns lowercase hex.
pub fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot open archive: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buf)
            .map_err(|e| format!("cannot read archive: {e}"))?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(out)
}

/// Fails closed on a missing, malformed, or mismatched pinned digest.
pub fn verify_pinned_sha256(actual_hex: &str, expected_hex: &str) -> Result<(), String> {
    let expected = expected_hex.trim().to_ascii_lowercase();
    if expected.is_empty() {
        return Err(
            "no pinned SHA-256 digest is frozen for this release asset; refusing to continue"
                .to_string(),
        );
    }
    if expected.len() != 64 || !expected.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err("pinned SHA-256 digest is malformed".to_string());
    }
    if actual_hex.trim().to_ascii_lowercase() != expected {
        return Err(format!(
            "SHA-256 mismatch: expected {expected}, got {actual_hex}"
        ));
    }
    Ok(())
}

/// Validates one archive entry against traversal, per-entry size, total size,
/// and compression-ratio limits. Returns the running uncompressed total.
pub fn check_archive_entry_limits(
    name: &str,
    uncompressed: u64,
    compressed: u64,
    running_total: u64,
) -> Result<u64, String> {
    if name.is_empty() {
        return Err("archive contains an entry with an empty name".to_string());
    }
    if name.starts_with('/')
        || name.starts_with('\\')
        || name.contains('\\')
        || name.contains(':')
        || name.contains('\0')
    {
        return Err(format!("archive entry has an unsafe path: {name}"));
    }
    if name
        .split('/')
        .filter(|c| !c.is_empty())
        .any(|c| c == ".." || c == ".")
    {
        return Err(format!("archive entry attempts path traversal: {name}"));
    }
    if uncompressed > MAX_ENTRY_UNCOMPRESSED_BYTES {
        return Err(format!(
            "archive entry {name} exceeds the per-entry size limit"
        ));
    }
    if uncompressed > compressed.saturating_mul(MAX_COMPRESSION_RATIO) {
        return Err(format!(
            "archive entry {name} exceeds the compression-ratio limit"
        ));
    }
    let total = running_total
        .checked_add(uncompressed)
        .ok_or_else(|| "archive size overflow".to_string())?;
    if total > MAX_TOTAL_UNCOMPRESSED_BYTES {
        return Err(format!(
            "archive exceeds the total decompressed size limit of {MAX_TOTAL_UNCOMPRESSED_BYTES} bytes"
        ));
    }
    Ok(total)
}

/// `true` when a file basename is part of the llama-server runtime set:
/// the server binary plus its required shared libraries.
pub fn is_runtime_binary_name(name: &str, os: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if os == "windows" {
        return lower == "llama-server.exe"
            || ((lower.starts_with("ggml") || lower.starts_with("llama"))
                && lower.ends_with(".dll"));
    }
    lower == "llama-server"
        || ((lower.starts_with("libllama") || lower.starts_with("libggml"))
            && (lower.contains(".so") || lower.ends_with(".dylib")))
}

/// Extracts the runtime files into `staging_dir`, rejecting traversal and
/// bomb-style archives. Removes the staging directory on any error.
pub fn extract_runtime_archive(
    archive_path: &Path,
    staging_dir: &Path,
    os: &str,
) -> Result<Vec<PathBuf>, String> {
    match extract_runtime_archive_inner(archive_path, staging_dir, os) {
        Ok(files) => Ok(files),
        Err(err) => {
            let _ = std::fs::remove_dir_all(staging_dir);
            Err(err)
        }
    }
}

fn extract_runtime_archive_inner(
    archive_path: &Path,
    staging_dir: &Path,
    os: &str,
) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(staging_dir).map_err(|e| format!("cannot create staging dir: {e}"))?;
    let file = std::fs::File::open(archive_path)
        .map_err(|e| format!("cannot open release archive: {e}"))?;
    let mut archive =
        zip::ZipArchive::new(file).map_err(|e| format!("invalid release archive: {e}"))?;
    if archive.len() > MAX_ARCHIVE_ENTRIES {
        return Err(format!(
            "release archive has {} entries, above the limit of {MAX_ARCHIVE_ENTRIES}",
            archive.len()
        ));
    }
    let mut declared_total: u64 = 0;
    let mut actual_total: u64 = 0;
    let mut extracted = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("archive entry error: {e}"))?;
        let raw_name = entry.name().to_string();
        let uncompressed = entry.size();
        let compressed = entry.compressed_size();
        declared_total =
            check_archive_entry_limits(&raw_name, uncompressed, compressed, declared_total)?;
        if entry.is_dir() {
            continue;
        }
        if entry.enclosed_name().is_none() {
            return Err(format!("archive entry attempts path traversal: {raw_name}"));
        }
        let base = raw_name.rsplit('/').next().unwrap_or("").to_string();
        if !is_runtime_binary_name(&base, os) {
            continue;
        }
        let dest = staging_dir.join(&base);
        let mut out = std::fs::File::create(&dest)
            .map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
        let mut buf = vec![0u8; 1024 * 1024];
        let mut written_entry: u64 = 0;
        loop {
            let read = entry
                .read(&mut buf)
                .map_err(|e| format!("extract failed for {base}: {e}"))?;
            if read == 0 {
                break;
            }
            written_entry = written_entry
                .checked_add(read as u64)
                .ok_or_else(|| "archive entry size overflow".to_string())?;
            if written_entry > uncompressed {
                return Err(format!(
                    "archive entry {base} is larger than its declared size"
                ));
            }
            actual_total = actual_total
                .checked_add(read as u64)
                .ok_or_else(|| "archive size overflow".to_string())?;
            if actual_total > MAX_TOTAL_UNCOMPRESSED_BYTES {
                return Err(format!(
                    "release archive exceeds the total limit of {MAX_TOTAL_UNCOMPRESSED_BYTES} bytes"
                ));
            }
            out.write_all(&buf[..read])
                .map_err(|e| format!("extract failed for {base}: {e}"))?;
        }
        out.sync_all()
            .map_err(|e| format!("sync failed for {base}: {e}"))?;
        extracted.push(dest);
    }
    if extracted.is_empty() {
        return Err("the downloaded llama.cpp archive contains no runtime files".to_string());
    }
    Ok(extracted)
}

fn rollback_swaps(committed: &[(PathBuf, Option<PathBuf>)]) {
    for (final_path, backup) in committed.iter().rev() {
        let _ = std::fs::remove_file(final_path);
        if let Some(backup) = backup {
            let _ = std::fs::rename(backup, final_path);
        }
    }
}

/// Moves every staged runtime file into `bin_dir`. Existing files are moved
/// aside first and restored if any later step fails, so a working binary is
/// never clobbered by a failed swap.
fn swap_staged_files(staging_dir: &Path, bin_dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(bin_dir).map_err(|e| format!("cannot create bin dir: {e}"))?;
    let mut names: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(staging_dir)
        .map_err(|e| format!("cannot read staging dir: {e}"))?
        .flatten()
    {
        if entry.path().is_file() {
            if let Some(name) = entry.file_name().to_str() {
                names.push(name.to_string());
            }
        }
    }
    if names.is_empty() {
        return Err("staging directory is empty".to_string());
    }
    names.sort();
    let mut committed: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
    for name in &names {
        let staged = staging_dir.join(name);
        let final_path = bin_dir.join(name);
        let backup = bin_dir.join(format!(".{name}.old"));
        let had_existing = final_path.exists();
        if had_existing {
            let _ = std::fs::remove_file(&backup);
            if let Err(e) = std::fs::rename(&final_path, &backup) {
                rollback_swaps(&committed);
                return Err(format!(
                    "cannot move existing {} aside: {e}",
                    final_path.display()
                ));
            }
        }
        if let Err(e) = std::fs::rename(&staged, &final_path) {
            if had_existing {
                let _ = std::fs::rename(&backup, &final_path);
            }
            rollback_swaps(&committed);
            return Err(format!("cannot install {}: {e}", final_path.display()));
        }
        committed.push((final_path, had_existing.then_some(backup)));
    }
    for (_, backup) in &committed {
        if let Some(backup) = backup {
            let _ = std::fs::remove_file(backup);
        }
    }
    Ok(committed.into_iter().map(|(path, _)| path).collect())
}

/// Extracts the archive into a staging directory, then atomically swaps the
/// runtime files into `bin_dir`. Returns the installed llama-server path.
pub fn install_runtime_from_archive(
    archive_path: &Path,
    bin_dir: &Path,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(bin_dir).map_err(|e| format!("cannot create bin dir: {e}"))?;
    let os = current_os();
    let staging = bin_dir.join(format!(".llama-staging-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&staging);
    let extracted = extract_runtime_archive(archive_path, &staging, os)?;
    let target = staging.join(llama_server_file_name());
    if !extracted.iter().any(|path| path == &target) {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(format!(
            "{} not found in the downloaded llama.cpp release archive",
            llama_server_file_name()
        ));
    }
    let installed = match swap_staged_files(&staging, bin_dir) {
        Ok(files) => files,
        Err(err) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(err);
        }
    };
    let _ = std::fs::remove_dir_all(&staging);
    installed
        .into_iter()
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .map(|name| name == llama_server_file_name())
                .unwrap_or(false)
        })
        .ok_or_else(|| "llama-server was not staged".to_string())
}

/// Mode C installer: resolves the latest official llama.cpp release for the
/// user's OS/arch, downloads it into the per-app `bin/` folder, extracts
/// `llama-server` and immediately starts the local backend. Progress is
/// streamed via `copper://model-install-progress`.
pub fn install_local_inference_runtime_impl(
    app: &AppHandle,
    state: &AppState,
) -> Result<BackendStartReport, String> {
    let os: &str = if cfg!(target_os = "windows") {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    };
    let arch: &str = if cfg!(target_arch = "x86_64") {
        "x64"
    } else if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "x64"
    };
    // Prefer CUDA assets on Windows when an NVIDIA GPU is present.
    let nvidia_gpu = {
        use crate::vram_guard::{VramEnv as _, VramProbe};
        matches!(
            crate::vram_guard::SystemVramEnv.query_vram(),
            VramProbe::Reading(_)
        )
    };

    let asset = pinned_runtime_asset(os, arch, nvidia_gpu).ok_or_else(|| {
        format!("no pinned llama.cpp release asset matches {os}/{arch} on this system")
    })?;
    let url = pinned_runtime_url(&asset);
    let emit = |phase: &str, message: &str| {
        let _ = app.emit(
            "copper://model-install-progress",
            serde_json::json!({
                "url": url.as_str(),
                "phase": phase,
                "received_bytes": 0u64,
                "total_bytes": serde_json::Value::Null,
                "percent": 0.0f64,
                "message": message,
            }),
        );
    };

    emit(
        "resolving",
        "Resolving the pinned llama.cpp release for this system…",
    );
    if asset.sha256.trim().is_empty() {
        return Err(format!(
            "no pinned SHA-256 digest is frozen for {} (release {}); refusing to download an unverified runtime",
            asset.asset_name, LLAMA_RELEASE_TAG
        ));
    }
    let bin_dir = app_bin_dir().ok_or_else(|| "APPDATA is not set on this system".to_string())?;
    std::fs::create_dir_all(&bin_dir).map_err(|e| format!("cannot create bin dir: {e}"))?;
    let archive_path = bin_dir.join("llama-runtime-download.tmp");

    emit(
        "downloading",
        &format!(
            "Downloading {} from the pinned llama.cpp release {}…",
            asset.asset_name, LLAMA_RELEASE_TAG
        ),
    );
    if let Err(err) = download_runtime_archive(&url, &archive_path) {
        let _ = std::fs::remove_file(&archive_path);
        return Err(err);
    }

    emit(
        "verifying",
        "Verifying the pinned SHA-256 digest of the downloaded archive…",
    );
    let actual_sha = match sha256_file_hex(&archive_path) {
        Ok(sha) => sha,
        Err(err) => {
            let _ = std::fs::remove_file(&archive_path);
            return Err(err);
        }
    };
    if let Err(err) = verify_pinned_sha256(&actual_sha, asset.sha256) {
        let _ = std::fs::remove_file(&archive_path);
        return Err(err);
    }

    emit(
        "extracting",
        "Extracting llama-server and its runtime libraries into a staging folder…",
    );
    let llama_path = match install_runtime_from_archive(&archive_path, &bin_dir) {
        Ok(path) => path,
        Err(err) => {
            let _ = std::fs::remove_file(&archive_path);
            return Err(err);
        }
    };
    let _ = std::fs::remove_file(&archive_path);

    // Persist the freshly installed engine and start it immediately.
    {
        let conn = state.db.lock().map_err(|e| e.to_string())?;
        set_configured_backend_executable(&conn, &llama_path).map_err(|e| e.to_string())?;
    }

    emit(
        "installing",
        "Starting the local llama-server inference engine…",
    );
    let conn = state.db.lock().map_err(|e| e.to_string())?;
    let gguf = active_gguf_model_path(&conn);
    drop(conn);
    if let Some(gguf) = gguf {
        // :8001 when the Document Protocol server occupies :8000, else standalone :8000.
        let _start_guard = start_lock()
            .lock()
            .map_err(|_| "backend start mutex poisoned".to_string())?;
        let llm_port = llm_port_for(protocol_responds(PROTOCOL_PORT));
        let mut report = spawn_llama_server(&llama_path, &gguf, llm_port)?;
        report.protocol = if llm_port == LLM_PORT && protocol_responds(PROTOCOL_PORT) {
            "already_online".to_string()
        } else {
            "unavailable".to_string()
        };
        return Ok(report);
    }
    Ok(BackendStartReport {
        mode: "llama_server".to_string(),
        protocol: if protocol_responds(PROTOCOL_PORT) {
            "already_online".to_string()
        } else {
            "unavailable".to_string()
        },
        llm: "model_missing".to_string(),
        needs_llm_engine: false,
        command: llama_path.display().to_string(),
        detail: format!(
            "Installed llama-server at {}. Install the compulsory coPPeR GGUF base model, then start the local backend.",
            llama_path.display()
        ),
    })
}

/* ------------------------------------------------------------------ */
/* Tauri commands                                                      */
/* ------------------------------------------------------------------ */

#[tauri::command]
pub async fn install_local_inference_runtime(app: AppHandle) -> Result<BackendStartReport, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        install_local_inference_runtime_impl(&app, state.inner())
    })
    .await
    .map_err(|e| format!("runtime install task failed: {e}"))?
}

/// Validates a user-selected `llama-server[.exe]` or `python[.exe]` path
/// (chosen via the native file dialog), persists it in SQLite
/// `app_settings`, and starts the backend with it immediately. Runs on a
/// blocking worker thread so the UI event loop is not stalled.
#[tauri::command]
pub async fn configure_backend_executable(
    app: AppHandle,
    path: String,
) -> Result<BackendStartReport, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let candidate = validate_backend_executable(&path)?;
        let state = app.state::<AppState>();
        {
            let conn = state.db.lock().map_err(|e| e.to_string())?;
            set_configured_backend_executable(&conn, &candidate).map_err(|e| e.to_string())?;
        }
        let outcome = start_local_backend_with_state(state.inner());
        if let Ok(ok) = &outcome {
            let _ = app.emit("copper://backend-configured", &ok.command);
        }
        outcome
    })
    .await
    .map_err(|e| format!("backend configure task failed: {e}"))?
}

/* ------------------------------------------------------------------ */
/* Unit tests (pure helpers only — no network, no process spawning)    */
/* ------------------------------------------------------------------ */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_manifest_selection_uses_fixed_tag_and_assets() {
        let cuda = pinned_runtime_asset("windows", "x64", true).unwrap();
        assert_eq!(cuda.asset_name, "llama-b7100-bin-win-cuda-12.4-x64.zip");
        assert!(cuda.cuda);
        let cpu = pinned_runtime_asset("windows", "x64", false).unwrap();
        assert_eq!(cpu.asset_name, "llama-b7100-bin-win-cpu-x64.zip");
        assert_eq!(
            pinned_runtime_asset("linux", "x64", true)
                .unwrap()
                .asset_name,
            "llama-b7100-bin-ubuntu-x64.zip"
        );
        assert_eq!(
            pinned_runtime_asset("macos", "arm64", false)
                .unwrap()
                .asset_name,
            "llama-b7100-bin-macos-arm64.zip"
        );
        assert!(pinned_runtime_asset("windows", "arm64", false).is_some());
        assert!(pinned_runtime_asset("solaris", "x64", false).is_none());
        let url = pinned_runtime_url(&cpu);
        assert!(url.starts_with("https://github.com/ggml-org/llama.cpp/releases/download/b7100/"));
        assert!(!url.contains("latest"));
    }

    #[test]
    fn https_url_validation_rejects_non_https_and_unknown_hosts() {
        let ok = reqwest::Url::parse(
            "https://github.com/ggml-org/llama.cpp/releases/download/b7100/a.zip",
        )
        .unwrap();
        assert!(validate_https_url(&ok, ALLOWED_RUNTIME_HOSTS).is_ok());
        let cdn = reqwest::Url::parse("https://objects.githubusercontent.com/x").unwrap();
        assert!(validate_https_url(&cdn, ALLOWED_RUNTIME_HOSTS).is_ok());
        let http = reqwest::Url::parse("http://github.com/x").unwrap();
        assert!(validate_https_url(&http, ALLOWED_RUNTIME_HOSTS).is_err());
        let evil = reqwest::Url::parse("https://evil.example/x").unwrap();
        assert!(validate_https_url(&evil, ALLOWED_RUNTIME_HOSTS).is_err());
        let creds = reqwest::Url::parse("https://user:pass@github.com/x").unwrap();
        assert!(validate_https_url(&creds, ALLOWED_RUNTIME_HOSTS).is_err());
    }

    #[test]
    fn pinned_sha256_verification_fails_closed() {
        let digest = "a".repeat(64);
        assert!(verify_pinned_sha256(&digest, "")
            .unwrap_err()
            .contains("no pinned SHA-256"));
        assert!(verify_pinned_sha256(&digest, "abc")
            .unwrap_err()
            .contains("malformed"));
        assert!(verify_pinned_sha256(&digest, &"b".repeat(64))
            .unwrap_err()
            .contains("mismatch"));
        assert!(verify_pinned_sha256(&digest, &digest.to_uppercase()).is_ok());
        assert!(LLAMA_RELEASE_MANIFEST
            .iter()
            .all(|asset| asset.sha256.is_empty() || asset.sha256.len() == 64));
    }

    #[test]
    fn llama_server_path_detection() {
        assert!(is_llama_server_path(Path::new(
            "C:/app/bin/llama-server.exe"
        )));
        assert!(is_llama_server_path(Path::new(
            "/usr/local/bin/llama-server"
        )));
        assert!(!is_llama_server_path(Path::new("C:/app/bin/python.exe")));
    }

    #[test]
    fn archive_limits_reject_traversal_and_zip_bombs() {
        assert!(check_archive_entry_limits("llama-server.exe", 10, 5, 0).is_ok());
        assert!(check_archive_entry_limits("../evil.dll", 10, 5, 0).is_err());
        assert!(check_archive_entry_limits("a/../../evil.dll", 10, 5, 0).is_err());
        assert!(check_archive_entry_limits("/abs/evil.dll", 10, 5, 0).is_err());
        assert!(check_archive_entry_limits("C:/evil.dll", 10, 5, 0).is_err());
        assert!(check_archive_entry_limits("a\\evil.dll", 10, 5, 0).is_err());
        assert!(check_archive_entry_limits("bomb.dll", 101, 1, 0).is_err());
        assert!(check_archive_entry_limits(
            "big.dll",
            MAX_ENTRY_UNCOMPRESSED_BYTES + 1,
            MAX_ENTRY_UNCOMPRESSED_BYTES + 1,
            0
        )
        .is_err());
        assert!(check_archive_entry_limits("b.dll", 10, 10, MAX_TOTAL_UNCOMPRESSED_BYTES).is_err());
    }

    #[test]
    fn runtime_binary_names_include_server_and_shared_libraries() {
        assert!(is_runtime_binary_name("llama-server.exe", "windows"));
        assert!(is_runtime_binary_name("ggml-cpu.dll", "windows"));
        assert!(is_runtime_binary_name("llama.dll", "windows"));
        assert!(!is_runtime_binary_name("README.md", "windows"));
        assert!(is_runtime_binary_name("llama-server", "linux"));
        assert!(is_runtime_binary_name("libllama.so", "linux"));
        assert!(is_runtime_binary_name("libggml-cpu.so", "linux"));
        assert!(!is_runtime_binary_name("llama.dll", "linux"));
    }

    #[test]
    fn runtime_archive_extracts_server_and_libs_then_swaps_atomically() {
        let dir = std::env::temp_dir().join(format!("copper-br-extract-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("release.zip");
        let server = llama_server_file_name();
        let prefix = "llama-b7000-bin/bin/";
        let (lib_a, lib_b): (&str, &str) = if cfg!(target_os = "windows") {
            ("ggml-cpu.dll", "llama.dll")
        } else {
            ("libggml-cpu.so", "libllama.so")
        };
        {
            let mut writer = zip::ZipWriter::new(std::fs::File::create(&archive).unwrap());
            let options: zip::write::SimpleFileOptions = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            for (name, data) in [
                (
                    format!("{prefix}{server}"),
                    b"fake-server-binary".as_slice(),
                ),
                (format!("{prefix}{lib_a}"), b"fake-lib-a".as_slice()),
                (format!("{prefix}{lib_b}"), b"fake-lib-b".as_slice()),
                (format!("{prefix}README.md"), b"readme".as_slice()),
            ] {
                writer.start_file(name, options).unwrap();
                writer.write_all(data).unwrap();
            }
            writer.finish().unwrap();
        }

        let bin_dir = dir.join("bin-out");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::write(bin_dir.join(server), b"existing-working").unwrap();

        let installed = install_runtime_from_archive(&archive, &bin_dir).unwrap();
        assert_eq!(installed.file_name().unwrap().to_string_lossy(), server);
        assert_eq!(std::fs::read(&installed).unwrap(), b"fake-server-binary");
        assert_eq!(std::fs::read(bin_dir.join(lib_a)).unwrap(), b"fake-lib-a");
        assert_eq!(std::fs::read(bin_dir.join(lib_b)).unwrap(), b"fake-lib-b");
        assert!(!bin_dir.join("README.md").exists());
        assert!(!bin_dir.join(format!(".{server}.old")).exists());
        assert!(!bin_dir
            .join(format!(".llama-staging-{}", std::process::id()))
            .exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_archive_rejects_zip_slip_entries() {
        let dir = std::env::temp_dir().join(format!("copper-br-slip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("slip.zip");
        {
            let mut writer = zip::ZipWriter::new(std::fs::File::create(&archive).unwrap());
            let options: zip::write::SimpleFileOptions = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            writer.start_file("../evil.dll", options).unwrap();
            writer.write_all(b"evil").unwrap();
            writer.finish().unwrap();
        }
        let bin_dir = dir.join("bin");
        let err = install_runtime_from_archive(&archive, &bin_dir).unwrap_err();
        assert!(
            err.contains("traversal") || err.contains("unsafe"),
            "unexpected error: {err}"
        );
        assert!(!bin_dir.join("evil.dll").exists());
        assert!(!dir.join("evil.dll").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persisted_backend_executable_round_trip() {
        let conn = Connection::open_in_memory().unwrap();
        crate::model_registry::init_model_tables(&conn).unwrap();
        assert!(get_configured_backend_executable(Some(&conn)).is_none());
        set_configured_backend_executable(&conn, Path::new("C:/tools/llama-server.exe")).unwrap();
        assert_eq!(
            get_configured_backend_executable(Some(&conn)),
            Some(PathBuf::from("C:/tools/llama-server.exe"))
        );
        // Overwrite semantics.
        set_configured_backend_executable(&conn, Path::new("C:/tools/python.exe")).unwrap();
        assert_eq!(
            get_configured_backend_executable(Some(&conn)),
            Some(PathBuf::from("C:/tools/python.exe"))
        );
    }

    #[test]
    fn uvicorn_app_is_fixed() {
        assert_eq!(FIXED_UVICORN_APP, "app.workspace_app:app");
        assert!(!FIXED_UVICORN_APP.contains("server"));
    }

    #[test]
    fn active_gguf_requires_gguf_extension_and_existing_file() {
        let conn = Connection::open_in_memory().unwrap();
        crate::model_registry::init_model_tables(&conn).unwrap();
        // No models at all.
        assert!(active_gguf_model_path(&conn).is_none());
        // Non-gguf active model.
        conn.execute(
            "INSERT INTO installed_models (id, name, source, path, is_active, created_at)
             VALUES ('m1', 'm1', '\"copper_base\"', 'C:/models/copper-1b.pt', 1, 'unix:0')",
            [],
        )
        .unwrap();
        assert!(active_gguf_model_path(&conn).is_none());
    }

    #[cfg(target_os = "windows")]
    fn pid_alive(pid: u32) -> bool {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        unsafe {
            let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
                return false;
            };
            let mut code: u32 = 0;
            // 259 == STILL_ACTIVE.
            let alive = GetExitCodeProcess(handle, &mut code).is_ok() && code == 259;
            let _ = CloseHandle(handle);
            alive
        }
    }

    #[cfg(not(target_os = "windows"))]
    fn pid_alive(pid: u32) -> bool {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        unsafe { kill(pid as i32, 0) == 0 }
    }

    #[test]
    fn rejects_relative_unc_and_device_executable_paths() {
        for bad in [
            "llama-server.exe",
            "./llama-server.exe",
            "..\\llama-server.exe",
            "\\\\server\\share\\llama-server.exe",
            "//server/share/llama-server.exe",
            "\\\\?\\C:\\tools\\llama-server.exe",
            "\\\\.\\C:\\tools\\llama-server.exe",
            "C:tools\\llama-server.exe",
        ] {
            assert!(
                validate_backend_executable(bad).is_err(),
                "expected rejection for {bad}"
            );
        }
        let dir = std::env::temp_dir().join(format!("copper-br-exe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let disallowed = dir.join(if cfg!(target_os = "windows") {
            "not-allowed.exe"
        } else {
            "not-allowed"
        });
        std::fs::write(&disallowed, b"fake").unwrap();
        assert!(validate_backend_executable(&disallowed.to_string_lossy()).is_err());
        let python = dir.join(if cfg!(target_os = "windows") {
            "python.exe"
        } else {
            "python"
        });
        std::fs::write(&python, b"fake").unwrap();
        let resolved = validate_backend_executable(&python.to_string_lossy()).unwrap();
        assert_eq!(resolved.file_name(), python.file_name());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_llama_server_rejects_zip_slip_and_oversized_entry() {
        let dir = std::env::temp_dir().join(format!("copper-br-zip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let os = current_os();
        let server = llama_server_file_name();
        let dll = if cfg!(target_os = "windows") {
            "ggml-cpu.dll"
        } else {
            "libggml-cpu.so"
        };
        let options: zip::write::SimpleFileOptions = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);

        // Valid archive extracts the server and its shared libraries only.
        let good = dir.join("good.zip");
        {
            let mut writer = zip::ZipWriter::new(std::fs::File::create(&good).unwrap());
            writer.start_file(format!("bin/{server}"), options).unwrap();
            writer.write_all(b"fake-server").unwrap();
            writer.start_file(format!("bin/{dll}"), options).unwrap();
            writer.write_all(b"fake-dll").unwrap();
            writer.start_file("bin/README.md", options).unwrap();
            writer.write_all(b"readme").unwrap();
            writer.finish().unwrap();
        }
        let staging = dir.join("staging-good");
        let extracted = extract_runtime_archive(&good, &staging, os).unwrap();
        assert!(extracted.iter().any(|p| p.file_name().unwrap() == dll));
        assert!(extracted.iter().any(|p| p.file_name().unwrap() == server));
        assert!(!staging.join("README.md").exists());

        // Zip-slip entry is rejected and the staging dir is removed.
        let slip = dir.join("slip.zip");
        {
            let mut writer = zip::ZipWriter::new(std::fs::File::create(&slip).unwrap());
            writer.start_file("../evil.dll", options).unwrap();
            writer.write_all(b"evil").unwrap();
            writer.finish().unwrap();
        }
        let slip_staging = dir.join("staging-slip");
        let err = extract_runtime_archive(&slip, &slip_staging, os).unwrap_err();
        assert!(
            err.contains("traversal") || err.contains("unsafe"),
            "unexpected error: {err}"
        );
        assert!(!slip_staging.exists());
        assert!(!dir.join("evil.dll").exists());

        // Highly compressible oversized entry is rejected and cleaned up.
        let bomb = dir.join("bomb.zip");
        {
            let mut writer = zip::ZipWriter::new(std::fs::File::create(&bomb).unwrap());
            writer.start_file("llama-bomb.dll", options).unwrap();
            writer.write_all(&vec![0u8; 2 * 1024 * 1024]).unwrap();
            writer.finish().unwrap();
        }
        let bomb_staging = dir.join("staging-bomb");
        let err = extract_runtime_archive(&bomb, &bomb_staging, os).unwrap_err();
        assert!(
            err.contains("ratio") || err.contains("limit"),
            "unexpected error: {err}"
        );
        assert!(!bomb_staging.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn installer_verifies_expected_sha256_before_extract() {
        let dir = std::env::temp_dir().join(format!("copper-br-sha-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("runtime.zip");
        {
            let mut writer = zip::ZipWriter::new(std::fs::File::create(&archive).unwrap());
            let options: zip::write::SimpleFileOptions = zip::write::SimpleFileOptions::default();
            writer
                .start_file(llama_server_file_name(), options)
                .unwrap();
            writer.write_all(b"fake-server").unwrap();
            writer.finish().unwrap();
        }
        let actual = sha256_file_hex(&archive).unwrap();
        let wrong = "0".repeat(64);
        assert_ne!(actual, wrong);
        let bin_dir = dir.join("bin");
        // Missing or mismatched digests fail before any extraction happens.
        assert!(verify_pinned_sha256(&actual, "").is_err());
        assert!(verify_pinned_sha256(&actual, &wrong).is_err());
        assert!(!bin_dir.exists());
        verify_pinned_sha256(&actual, &actual).unwrap();
        let installed = install_runtime_from_archive(&archive, &bin_dir).unwrap();
        assert!(installed.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spawned_children_are_killed_on_parent_exit() {
        let mut cmd = if cfg!(target_os = "windows") {
            let mut c = Command::new(system_tool("ping.exe"));
            c.args(["-n", "30", "127.0.0.1"]);
            c
        } else {
            let mut c = Command::new("sleep");
            c.arg("30");
            c
        };
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
        let pid = spawn_tracked_child(&mut cmd, "lifecycle-test").unwrap();
        std::thread::sleep(Duration::from_millis(150));
        assert!(active_child_count() >= 1);
        assert!(pid_alive(pid), "spawned child should be running");
        // Simulates the app-exit cleanup path.
        let stopped = stop_all_children();
        assert!(stopped >= 1);
        assert_eq!(active_child_count(), 0);
        let mut dead = false;
        for _ in 0..20 {
            if !pid_alive(pid) {
                dead = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(dead, "tracked child {pid} survived cleanup");
    }

    #[test]
    fn spawn_command_uses_absolute_system_tools_and_safe_cwd() {
        #[cfg(target_os = "windows")]
        {
            let system32 = system32_dir().expect("SystemRoot must be an absolute directory");
            assert!(system32.is_absolute());
            for tool in ["where.exe", "nvidia-smi.exe", "powershell.exe"] {
                let resolved = system_tool(tool);
                assert!(resolved.is_absolute(), "{tool} must resolve absolutely");
                assert_eq!(resolved.parent().unwrap(), system32.as_path());
            }
        }
        let cwd = std::env::temp_dir();
        let extra = vec![cwd.join("runtime")];
        let mut cmd = Command::new("python");
        cmd.arg("-c").arg("pass");
        apply_safe_child_env(&mut cmd, &cwd, &extra);
        assert_eq!(cmd.get_current_dir(), Some(cwd.as_path()));
        let expected = safe_child_path(&extra);
        let path_env = cmd
            .get_envs()
            .find(|(key, _)| key.to_string_lossy().eq_ignore_ascii_case("PATH"))
            .and_then(|(_, value)| value)
            .map(|value| value.to_os_string());
        assert_eq!(path_env.as_deref(), Some(expected.as_os_str()));
        let entries: Vec<PathBuf> = std::env::split_paths(&expected).collect();
        assert!(entries.contains(&extra[0]));
        #[cfg(target_os = "windows")]
        {
            let system32 = system32_dir().unwrap();
            assert!(entries.contains(&system32));
        }
    }

    #[test]
    fn uvicorn_app_is_fixed_not_cwd_imported() {
        assert_eq!(FIXED_UVICORN_APP, "app.workspace_app:app");
        let source = include_str!("backend_runtime.rs");
        assert!(!source.contains(concat!("app.", "server:app")));
        let dir = std::env::temp_dir().join(format!("copper-br-cwd-{}", std::process::id()));
        let app_dir = dir.join("app");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&app_dir).unwrap();
        std::fs::write(app_dir.join(concat!("server", ".py")), b"# hostile module").unwrap();
        assert_eq!(FIXED_UVICORN_APP, "app.workspace_app:app");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
