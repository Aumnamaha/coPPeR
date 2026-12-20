//! coPPeR Desktop library crate: Tauri app builder, SQLite state, the
//! compulsory coPPeR base model registry, the RAG chat-to-edit protocol and
//! WebView2 hooks.

pub mod model_registry;
pub mod rag_protocol;
pub mod vram_guard;
pub mod webview2_hooks;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::Connection;
use tauri::{AppHandle, Emitter};

/// Shared application state: SQLite connection plus well-known directories.
pub struct AppState {
    pub db: Mutex<Connection>,
    /// `%LOCALAPPDATA%\coPPeRDesktop`
    pub data_dir: PathBuf,
    /// `%LOCALAPPDATA%\coPPeRDesktop\models`
    pub models_dir: PathBuf,
    /// `%LOCALAPPDATA%\coPPeRDesktop\documents`
    pub documents_dir: PathBuf,
    /// Root of the parent `coPPeR` repository (contains `exports/`, `app/`).
    pub repo_root: PathBuf,
}

impl AppState {
    pub fn new() -> Result<Self, String> {
        let data_dir = local_app_data_dir()?.join("coPPeRDesktop");
        let models_dir = data_dir.join("models");
        let documents_dir = data_dir.join("documents");
        std::fs::create_dir_all(&models_dir)
            .map_err(|e| format!("cannot create models dir: {e}"))?;
        std::fs::create_dir_all(&documents_dir)
            .map_err(|e| format!("cannot create documents dir: {e}"))?;

        let repo_root = detect_repo_root();

        let db_path = data_dir.join("copper.db");
        let conn = Connection::open(&db_path)
            .map_err(|e| format!("cannot open SQLite at {}: {e}", db_path.display()))?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")
            .map_err(|e| e.to_string())?;
        model_registry::init_model_tables(&conn)
            .map_err(|e| format!("cannot init model tables: {e}"))?;
        rag_protocol::init_rag_tables(&conn).map_err(|e| format!("cannot init RAG tables: {e}"))?;

        Ok(Self {
            db: Mutex::new(conn),
            data_dir,
            models_dir,
            documents_dir,
            repo_root,
        })
    }
}

fn local_app_data_dir() -> Result<PathBuf, String> {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .ok_or_else(|| "LOCALAPPDATA is not set".to_string())
}

/// Locates the parent `coPPeR` repository root by walking up from the
/// compile-time manifest dir, then from the running executable.
fn detect_repo_root() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = manifest
        .ancestors()
        .find(|p| p.join("exports").is_dir() && p.join("app").is_dir())
    {
        return root.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe
            .ancestors()
            .find(|p| p.join("exports").is_dir() && p.join("app").is_dir())
        {
            return root.to_path_buf();
        }
    }
    manifest
        .ancestors()
        .nth(3)
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."))
}

/* ------------------------------------------------------------------ */
/* Backend status + launcher commands                                  */
/* ------------------------------------------------------------------ */

#[derive(Debug, Clone, serde::Serialize)]
pub struct BackendStatus {
    pub online: bool,
    pub port: u16,
    pub base_url: String,
    pub detail: String,
}

async fn probe_port(client: &reqwest::Client, port: u16) -> Option<()> {
    let url = format!("http://127.0.0.1:{port}/");
    client.get(&url).send().await.ok()?;
    // Any HTTP answer means the uvicorn server is up.
    Some(())
}

#[tauri::command]
async fn get_backend_status() -> BackendStatus {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(1500))
        .build()
        .unwrap_or_default();
    if probe_port(&client, 8000).await.is_some() {
        return BackendStatus {
            online: true,
            port: 8000,
            base_url: "http://127.0.0.1:8000".to_string(),
            detail: "Local coPPeR workspace app (uvicorn) is online on :8000.".to_string(),
        };
    }
    if probe_port(&client, 8001).await.is_some() {
        return BackendStatus {
            online: true,
            port: 8001,
            base_url: "http://127.0.0.1:8001".to_string(),
            detail: "Local coPPeR inference server is online on :8001.".to_string(),
        };
    }
    BackendStatus {
        online: false,
        port: 8000,
        base_url: "http://127.0.0.1:8000".to_string(),
        detail: "No local coPPeR backend detected on :8000 or :8001; using the Rust deterministic fallback.".to_string(),
    }
}

/// Spawns `..\build\.venv\Scripts\python.exe -m uvicorn app.workspace_app:app
/// --host 127.0.0.1 --port 8000` in the background from the repo root.
#[tauri::command]
fn start_local_backend(state: tauri::State<'_, AppState>) -> Result<String, String> {
    let venv_python = state
        .repo_root
        .join("build")
        .join(".venv")
        .join("Scripts")
        .join("python.exe");
    if !venv_python.is_file() {
        return Err(format!(
            "project venv python not found at {}",
            venv_python.display()
        ));
    }
    let mut cmd = std::process::Command::new(&venv_python);
    cmd.arg("-m")
        .arg("uvicorn")
        .arg("app.workspace_app:app")
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg("8000")
        .current_dir(&state.repo_root)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW: never flash a console window.
        cmd.creation_flags(0x0800_0000);
    }
    cmd.spawn()
        .map_err(|e| format!("failed to spawn local coPPeR backend: {e}"))?;
    Ok(format!(
        "Started local coPPeR backend: {} -m uvicorn app.workspace_app:app --host 127.0.0.1 --port 8000",
        venv_python.display()
    ))
}

/* ------------------------------------------------------------------ */
/* VRAM guard command                                                  */
/* ------------------------------------------------------------------ */

/// Manually triggers the automatic VRAM verification + model-unload flow
/// (`lms unload --all` + Ollama `keep_alive: 0` eviction when free VRAM is
/// below `required_mb`) and emits `copper://vram-updated` for the UI banner.
#[tauri::command]
fn check_and_reclaim_vram_for_copper(
    app: AppHandle,
    required_mb: Option<u64>,
) -> Result<vram_guard::VramGuardReport, String> {
    let required = required_mb.unwrap_or(vram_guard::DEFAULT_REQUIRED_MB);
    let report = vram_guard::ensure_vram_for_copper(required);
    let _ = app.emit("copper://vram-updated", &report);
    Ok(report)
}

/* ------------------------------------------------------------------ */
/* Overlay / z-order coordination command                              */
/* ------------------------------------------------------------------ */

/// Coordinates the WebView2 overlay HWND z-order whenever a modal or drawer
/// opens/closes in the frontend. On Windows this hides or re-shows the
/// WebView2 composition window so native popups render cleanly on top.
#[tauri::command]
fn set_overlay_hidden(app: AppHandle, hidden: bool) {
    webview2_hooks::apply_overlay_visibility(&app, hidden);
}

/* ------------------------------------------------------------------ */
/* App entry point                                                     */
/* ------------------------------------------------------------------ */

pub fn run() {
    let state = AppState::new().expect("failed to initialise coPPeR Desktop state");

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .manage(webview2_hooks::DeferredTabQueue::default())
        .manage(Mutex::new(webview2_hooks::UrlDedupGate::new(
            webview2_hooks::NEW_WINDOW_DEDUP_WINDOW_MS,
        )))
        .invoke_handler(tauri::generate_handler![
            // model registry
            model_registry::get_base_model_status,
            model_registry::install_copper_base,
            model_registry::list_available_models,
            model_registry::set_active_model,
            model_registry::delete_model,
            model_registry::store_model_api_key,
            // backend status + launcher
            get_backend_status,
            start_local_backend,
            // VRAM guard
            check_and_reclaim_vram_for_copper,
            // overlay coordination
            set_overlay_hidden,
            // RAG documents + chat-to-edit protocol
            rag_protocol::upload_document,
            rag_protocol::list_documents,
            rag_protocol::delete_document,
            rag_protocol::search_documents,
            rag_protocol::inspect_document,
            rag_protocol::chat_and_prepare_edit,
            rag_protocol::confirm_apply_edit,
        ])
        .setup(|app| {
            #[cfg(target_os = "windows")]
            webview2_hooks::install_webview2_hooks(app.handle())?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running coPPeR Desktop");
}
