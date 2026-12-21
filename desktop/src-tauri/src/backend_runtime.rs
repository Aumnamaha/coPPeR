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

use rusqlite::{params, Connection};
use serde::Serialize;
use tauri::{AppHandle, Emitter, State};

use crate::AppState;

/// SQLite `app_settings` key holding the user-configured backend executable.
pub const BACKEND_EXECUTABLE_KEY: &str = "backend_executable";

/* ------------------------------------------------------------------ */
/* Well-known directories                                              */
/* ------------------------------------------------------------------ */

/// Per-app data directory: `%APPDATA%\com.aumnamaha.copperdesktop`.
pub fn app_data_dir() -> Option<PathBuf> {
    std::env::var_os("APPDATA").map(|v| PathBuf::from(v).join("com.aumnamaha.copperdesktop"))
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
    if let Some(configured) = get_configured_backend_executable(conn) {
        if is_llama_server_path(&configured) {
            return Some(configured);
        }
    }
    for var in ["APPDATA", "LOCALAPPDATA"] {
        if let Ok(root) = std::env::var(var) {
            let candidate = Path::new(&root)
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
    // System PATH lookup (`where.exe` on Windows, `which` elsewhere).
    let (tool, args): (&str, &[&str]) = if cfg!(target_os = "windows") {
        ("where.exe", &["llama-server"])
    } else {
        ("which", &["llama-server"])
    };
    let mut cmd = Command::new(tool);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::null());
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

/// `true` when the configured executable looks like a `llama-server` binary.
pub fn is_llama_server_path(path: &Path) -> bool {
    path.file_stem()
        .map(|s| {
            s.to_string_lossy()
                .to_lowercase()
                .starts_with("llama-server")
        })
        .unwrap_or(false)
}

/* ------------------------------------------------------------------ */
/* Repo-root & Python backend discovery (Mode B)                       */
/* ------------------------------------------------------------------ */

/// `true` when `dir` looks like a coPPeR repository root (contains `app/`).
fn is_repo_root(dir: &Path) -> bool {
    dir.join("app").is_dir()
}

/// Locates the coPPeR repository root entirely at RUNTIME (never
/// compile-time): `COPPER_REPO_DIR` env var, the current working directory,
/// ancestors of the running executable, and
/// `%USERPROFILE%\Documents\Proj\coPPeR` when it exists on disk.
pub fn detect_repo_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("COPPER_REPO_DIR") {
        let candidate = PathBuf::from(env_root);
        if is_repo_root(&candidate) {
            return Some(candidate);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(root) = cwd.ancestors().find(|p| is_repo_root(p)) {
            return Some(root.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.ancestors().find(|p| is_repo_root(p)) {
            return Some(root.to_path_buf());
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let candidate = Path::new(&profile)
            .join("Documents")
            .join("Proj")
            .join("coPPeR");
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
    if let Ok(profile) = std::env::var("USERPROFILE") {
        out.push(
            Path::new(&profile)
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
    hide_console(&mut cmd);
    cmd.output().map(|o| o.status.success()).unwrap_or(false)
}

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
    // A user-configured python.exe wins when it imports the backend deps.
    if let Some(configured) = get_configured_backend_executable(conn) {
        let name = configured
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if (name == "python" || name == "python3") && python_has_backend_deps(&configured) {
            let repo = configured
                .ancestors()
                .skip(3) // python.exe -> Scripts -> .venv -> build -> repo root
                .find(|p| is_repo_root(p))
                .map(|p| p.to_path_buf())
                .or_else(detect_repo_root)
                .unwrap_or_else(|| PathBuf::from("."));
            let uvicorn_app = pick_uvicorn_app(&repo);
            return Some(PythonBackend {
                python: configured,
                repo_root: repo,
                uvicorn_app,
            });
        }
    }

    let repo = detect_repo_root();
    for python in candidate_pythons(repo.as_deref()) {
        if python.is_file() && python_has_backend_deps(&python) {
            let root = repo.clone().unwrap_or_else(|| PathBuf::from("."));
            let uvicorn_app = pick_uvicorn_app(&root);
            return Some(PythonBackend {
                python,
                repo_root: root,
                uvicorn_app,
            });
        }
    }

    // `python` on PATH, only accepted when it can import the backend deps.
    let mut cmd = Command::new("python");
    cmd.args(["-c", "import uvicorn, fastapi, torch"])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    hide_console(&mut cmd);
    if let Ok(output) = cmd.output() {
        if output.status.success() {
            let root = repo.unwrap_or_else(|| PathBuf::from("."));
            let uvicorn_app = pick_uvicorn_app(&root);
            return Some(PythonBackend {
                python: PathBuf::from("python"),
                repo_root: root,
                uvicorn_app,
            });
        }
    }
    None
}

/// Picks the FastAPI uvicorn app module: the generic public `app.server:app`
/// when the repository ships `app/server.py`, otherwise the coPPeR
/// workspace app `app.workspace_app:app`.
fn pick_uvicorn_app(repo_root: &Path) -> String {
    if repo_root.join("app").join("server.py").is_file() {
        "app.server:app".to_string()
    } else {
        "app.workspace_app:app".to_string()
    }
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

fn probe_client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_millis(1200))
        .build()
        .unwrap_or_default()
}

/// `true` when ANY HTTP answer arrives on the port (even 404): a server is
/// listening. Used for the Document Protocol role on :8000, whose app has
/// no `/health` route.
pub fn port_responds(port: u16) -> bool {
    probe_client()
        .get(format!("http://127.0.0.1:{port}/"))
        .send()
        .is_ok()
}

/// `true` when an OpenAI-compatible `/v1/models` endpoint answers 200 on
/// the port: a real LLM chat runtime (llama-server, llama_cpp.server, …).
pub fn llm_runtime_responds(port: u16) -> bool {
    probe_client()
        .get(format!("http://127.0.0.1:{port}/v1/models"))
        .send()
        .map(|r| r.status().is_success())
        .unwrap_or(false)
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

/// Spawns a command in the kill-on-close Job Object on Windows. On other
/// platforms this is a plain spawn.
#[cfg(target_os = "windows")]
fn spawn_in_kill_on_close_job(cmd: &mut Command) -> Result<std::process::Child, String> {
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::AssignProcessToJobObject;

    let job = kill_on_close_job_handle()
        .ok_or_else(|| "failed to create Windows job object for llama-server".to_string())?;
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn llama-server: {e}"))?;
    let process = HANDLE(child.as_raw_handle() as *mut std::ffi::c_void);
    if let Err(err) = unsafe { AssignProcessToJobObject(job, process) } {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!(
            "failed to assign llama-server to kill-on-close job object: {err}"
        ));
    }
    Ok(child)
}

#[cfg(not(target_os = "windows"))]
fn spawn_in_kill_on_close_job(cmd: &mut Command) -> Result<std::process::Child, String> {
    cmd.spawn()
        .map_err(|e| format!("failed to spawn llama-server: {e}"))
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
    hide_console(&mut cmd);
    spawn_in_kill_on_close_job(&mut cmd)?;
    let command = format!(
        "{} -m {} --host 127.0.0.1 --port {port} -c 8192 -ngl 99",
        llama_server.display(),
        model_gguf.display()
    );
    wait_for_ready(&format!("http://127.0.0.1:{port}"))?;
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
    hide_console(&mut cmd);
    cmd.spawn()
        .map_err(|e| format!("failed to spawn llama_cpp.server: {e}"))?;
    let command = format!(
        "{} -m llama_cpp.server --model {} --host 127.0.0.1 --port {port} --n_ctx 8192 --n_gpu_layers -1",
        python.display(),
        model_gguf.display()
    );
    wait_for_ready(&format!("http://127.0.0.1:{port}"))?;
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

/// Spawns the local Python FastAPI backend (`python -m uvicorn <app>
/// --host 127.0.0.1 --port 8000`) from the repository root. The Document
/// Protocol app exposes no `/health` route, so readiness means ANY HTTP
/// answer arriving on :8000.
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
        .current_dir(&backend.repo_root)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    hide_console(&mut cmd);
    cmd.spawn()
        .map_err(|e| format!("failed to spawn local coPPeR Python backend: {e}"))?;
    let command = format!(
        "{} -m uvicorn {} --host 127.0.0.1 --port 8000",
        backend.python.display(),
        backend.uvicorn_app
    );
    wait_for_port_ready(PROTOCOL_PORT)?;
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

/// Polls until ANY HTTP answer arrives on the port (the Document Protocol
/// app has no `/health` route, so even a 404 means uvicorn is up).
pub fn wait_for_port_ready(port: u16) -> Result<(), String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_millis(1500))
        .build()
        .map_err(|e| format!("http client error: {e}"))?;
    for _attempt in 0..40 {
        if client
            .get(format!("http://127.0.0.1:{port}/"))
            .send()
            .is_ok()
        {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    Err(format!(
        "server process started but nothing answered on http://127.0.0.1:{port} within 20 seconds"
    ))
}

/// Polls `http://127.0.0.1:8000/health` then `/v1/models` for up to ~20s
/// waiting for the freshly spawned engine to answer.
pub fn wait_for_ready(base_url: &str) -> Result<(), String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_millis(1500))
        .build()
        .map_err(|e| format!("http client error: {e}"))?;
    for _attempt in 0..40 {
        for path in ["/health", "/v1/models"] {
            let ok = client
                .get(format!("{base_url}{path}"))
                .send()
                .map(|r| r.status().is_success())
                .unwrap_or(false);
            if ok {
                return Ok(());
            }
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
    let conn = state.db.lock().map_err(|e| e.to_string())?;

    // A chat runtime already serving :8001 or :8000 — report it as online.
    if let Some(port) = detect_llm_port() {
        let protocol = if port_responds(PROTOCOL_PORT) {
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
        if port_responds(PROTOCOL_PORT) {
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

/// Selects the right llama.cpp release asset for this OS/arch. Pure and
/// unit-tested: prefers CUDA builds on Windows with an NVIDIA GPU, falls
/// back to CPU; macOS ARM64 and Linux x64 are matched by tag substrings.
pub fn select_release_asset(
    assets: &[String],
    os: &str,
    arch: &str,
    nvidia_gpu: bool,
) -> Option<String> {
    let matches = |a: &str, tag: &str| a.to_lowercase().ends_with(".zip") && a.contains(tag);
    if os == "windows" {
        if arch == "x64" {
            if nvidia_gpu {
                if let Some(a) = assets
                    .iter()
                    .find(|a| matches(a, "win-cuda") && matches(a, "x64"))
                {
                    return Some(a.clone());
                }
            }
            // CPU build: any win x64 zip that is NOT a CUDA build.
            return assets
                .iter()
                .filter(|a| !a.to_lowercase().contains("cuda"))
                .find(|a| matches(a, "win") && matches(a, "x64"))
                .cloned();
        }
        if arch == "arm64" {
            return assets
                .iter()
                .find(|a| matches(a, "win") && matches(a, "arm64"))
                .cloned();
        }
    } else if os == "macos" {
        if arch == "arm64" {
            return assets.iter().find(|a| matches(a, "macos-arm64")).cloned();
        }
        return assets.iter().find(|a| matches(a, "macos")).cloned();
    } else if os == "linux" {
        if arch == "x64" {
            return assets
                .iter()
                .find(|a| matches(a, "ubuntu-x64") || (matches(a, "linux") && matches(a, "x64")))
                .cloned();
        }
        if arch == "arm64" {
            return assets
                .iter()
                .find(|a| matches(a, "ubuntu") && matches(a, "arm64"))
                .cloned();
        }
    }
    None
}

fn download_to_file(url: &str, dest: &Path) -> Result<u64, String> {
    let mut resp = reqwest::blocking::get(url).map_err(|e| format!("download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("download failed with status {}", resp.status()));
    }
    let mut file = std::fs::File::create(dest).map_err(|e| format!("cannot create file: {e}"))?;
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total: u64 = 0;
    loop {
        let read = resp
            .read(&mut buf)
            .map_err(|e| format!("download stream error: {e}"))?;
        if read == 0 {
            break;
        }
        file.write_all(&buf[..read])
            .map_err(|e| format!("write failed: {e}"))?;
        total += read as u64;
    }
    file.sync_all().map_err(|e| format!("sync failed: {e}"))?;
    Ok(total)
}

/// Extracts `llama-server[.exe]` out of a llama.cpp release zip into `dest_dir`.
pub fn extract_llama_server(zip_bytes: &[u8], dest_dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dest_dir).map_err(|e| format!("cannot create bin dir: {e}"))?;
    let reader = std::io::Cursor::new(zip_bytes.to_vec());
    let mut archive =
        zip::ZipArchive::new(reader).map_err(|e| format!("invalid release archive: {e}"))?;
    let target_name = llama_server_file_name();
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("archive entry error: {e}"))?;
        let name = entry.name().to_lowercase();
        let matches = name.rsplit('/').next().unwrap_or("") == target_name
            || name.ends_with(&format!("/bin/{target_name}"))
            || name.ends_with(target_name);
        if !matches || entry.is_dir() {
            continue;
        }
        let dest = dest_dir.join(llama_server_file_name());
        let mut out = std::fs::File::create(&dest)
            .map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
        std::io::copy(&mut entry, &mut out).map_err(|e| format!("extract failed: {e}"))?;
        out.sync_all().map_err(|e| format!("sync failed: {e}"))?;
        return Ok(dest);
    }
    Err(format!(
        "{target_name} not found in the downloaded llama.cpp release archive"
    ))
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
        use crate::vram_guard::VramEnv as _;
        crate::vram_guard::SystemVramEnv.query_vram().is_some()
    };

    let emit = |phase: &str, message: &str| {
        let _ = app.emit(
            "copper://model-install-progress",
            serde_json::json!({
                "url": "https://github.com/ggml-org/llama.cpp/releases/latest",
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
        "Resolving the latest llama.cpp release for this system…",
    );
    let client = reqwest::blocking::Client::builder()
        .user_agent("coPPeR-Desktop")
        .build()
        .map_err(|e| format!("http client error: {e}"))?;
    let release: serde_json::Value = client
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest")
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("cannot reach the llama.cpp release feed: {e}"))?
        .json()
        .map_err(|e| format!("release feed parse error: {e}"))?;
    let assets: Vec<String> = release
        .get("assets")
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.get("name").and_then(|n| n.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let asset_name = select_release_asset(&assets, os, arch, nvidia_gpu).ok_or_else(|| {
        format!("no llama.cpp release archive matches {os}/{arch} on this system")
    })?;
    let base_url = release
        .get("assets")
        .and_then(|a| a.as_array())
        .and_then(|arr| {
            arr.iter()
                .find(|v| v.get("name").and_then(|n| n.as_str()) == Some(asset_name.as_str()))
        })
        .and_then(|v| v.get("browser_download_url").and_then(|u| u.as_str()))
        .ok_or_else(|| "release asset download URL missing".to_string())?;

    emit(
        "downloading",
        &format!("Downloading {asset_name} from the official llama.cpp releases…"),
    );
    let bin_dir = app_bin_dir().ok_or_else(|| "APPDATA is not set on this system".to_string())?;
    let archive_path = std::env::temp_dir().join(&asset_name);
    download_to_file(base_url, &archive_path)?;

    emit(
        "extracting",
        "Extracting llama-server into the coPPeR app folder…",
    );
    let zip_bytes =
        std::fs::read(&archive_path).map_err(|e| format!("cannot read archive: {e}"))?;
    let llama_path = extract_llama_server(&zip_bytes, &bin_dir)?;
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
        let llm_port = llm_port_for(port_responds(PROTOCOL_PORT));
        let mut report = spawn_llama_server(&llama_path, &gguf, llm_port)?;
        report.protocol = if llm_port == LLM_PORT && port_responds(PROTOCOL_PORT) {
            "already_online".to_string()
        } else {
            "unavailable".to_string()
        };
        return Ok(report);
    }
    Ok(BackendStartReport {
        mode: "llama_server".to_string(),
        protocol: if port_responds(PROTOCOL_PORT) {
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
pub fn install_local_inference_runtime(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<BackendStartReport, String> {
    install_local_inference_runtime_impl(&app, state.inner())
}

/// Persists a user-selected `llama-server` or `python.exe` path (chosen via
/// the native file dialog) in SQLite `app_settings` and starts the backend
/// with it immediately.
#[tauri::command]
pub fn configure_backend_executable(
    app: AppHandle,
    state: State<'_, AppState>,
    path: String,
) -> Result<BackendStartReport, String> {
    let candidate = PathBuf::from(&path);
    if !candidate.is_file() {
        return Err(format!("selected executable not found: {path}"));
    }
    {
        let conn = state.db.lock().map_err(|e| e.to_string())?;
        set_configured_backend_executable(&conn, &candidate).map_err(|e| e.to_string())?;
    }
    let outcome = start_local_backend_with_state(state.inner());
    if let Ok(ok) = &outcome {
        let _ = app.emit("copper://backend-configured", &ok.command);
    }
    outcome
}

/* ------------------------------------------------------------------ */
/* Unit tests (pure helpers only — no network, no process spawning)    */
/* ------------------------------------------------------------------ */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asset_selection_windows_cuda_preferred() {
        let assets = vec![
            "llama-b7000-bin-win-cuda-12.4-x64.zip".to_string(),
            "llama-b7000-bin-win-x64.zip".to_string(),
            "llama-b7000-bin-ubuntu-x64.zip".to_string(),
            "llama-b7000-bin-macos-arm64.zip".to_string(),
        ];
        assert_eq!(
            select_release_asset(&assets, "windows", "x64", true).as_deref(),
            Some("llama-b7000-bin-win-cuda-12.4-x64.zip")
        );
        // Without an NVIDIA GPU the CPU build is selected.
        assert_eq!(
            select_release_asset(&assets, "windows", "x64", false).as_deref(),
            Some("llama-b7000-bin-win-x64.zip")
        );
    }

    #[test]
    fn asset_selection_other_platforms() {
        let assets = vec![
            "llama-b7000-bin-macos-arm64.zip".to_string(),
            "llama-b7000-bin-ubuntu-x64.zip".to_string(),
            "llama-b7000-bin-win-x64.zip".to_string(),
        ];
        assert_eq!(
            select_release_asset(&assets, "macos", "arm64", false).as_deref(),
            Some("llama-b7000-bin-macos-arm64.zip")
        );
        assert_eq!(
            select_release_asset(&assets, "linux", "x64", false).as_deref(),
            Some("llama-b7000-bin-ubuntu-x64.zip")
        );
        assert_eq!(
            select_release_asset(&assets, "windows", "arm64", false),
            None
        );
    }

    #[test]
    fn asset_selection_rejects_non_zip_and_empty() {
        let assets = vec!["llama-b7000-bin-win-x64.tar.gz".to_string()];
        assert_eq!(select_release_asset(&assets, "windows", "x64", false), None);
        assert_eq!(select_release_asset(&[], "windows", "x64", false), None);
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
    fn zip_extraction_pulls_llama_server_from_nested_dir() {
        let dir = std::env::temp_dir().join(format!("copper-br-extract-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Build a zip in memory containing llama-server.exe in a nested bin/.
        let mut buf = Vec::new();
        {
            let mut writer = zip::ZipWriter::new(std::io::Cursor::new(&mut buf));
            let options: zip::write::SimpleFileOptions = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            writer
                .start_file("llama-b7000-bin-win-x64/bin/llama-server.exe", options)
                .unwrap();
            writer.write_all(b"fake-server-binary").unwrap();
            writer
                .start_file("llama-b7000-bin-win-x64/README.md", options)
                .unwrap();
            writer.write_all(b"readme").unwrap();
            writer.finish().unwrap();
        }

        let dest = dir.join("bin");
        let extracted = extract_llama_server(&buf, &dest).unwrap();
        assert!(extracted.is_file());
        assert_eq!(
            extracted.file_name().unwrap().to_string_lossy(),
            llama_server_file_name()
        );
        let content = std::fs::read(&extracted).unwrap();
        assert_eq!(content, b"fake-server-binary");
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
    fn uvicorn_app_prefers_generic_server_module() {
        let dir = std::env::temp_dir().join(format!("copper-br-uv-{}", std::process::id()));
        let app_dir = dir.join("app");
        std::fs::create_dir_all(&app_dir).unwrap();
        // No server.py -> workspace_app.
        assert_eq!(pick_uvicorn_app(&dir), "app.workspace_app:app");
        std::fs::write(app_dir.join("server.py"), b"# fake").unwrap();
        assert_eq!(pick_uvicorn_app(&dir), "app.server:app");
        let _ = std::fs::remove_dir_all(&dir);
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
}
