//! coPPeR Desktop library crate: Tauri app builder, SQLite state, the
//! compulsory coPPeR base model registry, the RAG chat-to-edit protocol and
//! WebView2 hooks.

pub mod backend_runtime;
pub mod model_registry;
pub mod rag_protocol;
pub mod vram_guard;
pub mod webview2_hooks;

use std::path::PathBuf;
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
    /// Per-launch CSPRNG session token shared with the Python backend via
    /// `COPPER_SESSION_TOKEN` and sent as `X-coPPeR-Token` on API calls.
    pub session_token: String,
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

        let repo_root = backend_runtime::detect_repo_root().unwrap_or_else(|| PathBuf::from("."));

        let db_path = data_dir.join("copper.db");
        let conn = Connection::open(&db_path)
            .map_err(|e| format!("cannot open SQLite at {}: {e}", db_path.display()))?;
        apply_sqlite_pragmas(&conn)?;
        model_registry::init_model_tables(&conn)
            .map_err(|e| format!("cannot init model tables: {e}"))?;
        rag_protocol::init_rag_tables(&conn).map_err(|e| format!("cannot init RAG tables: {e}"))?;

        let session_token = format!(
            "{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );

        Ok(Self {
            db: Mutex::new(conn),
            data_dir,
            models_dir,
            documents_dir,
            repo_root,
            session_token,
        })
    }
}

/// Applies connection-level SQLite pragmas. Must be called on a fresh
/// connection outside of any transaction (Wave 2 / P1-019):
/// - `journal_mode=WAL` + `foreign_keys=ON` for concurrent readers;
/// - `busy_timeout=5000` so concurrent writers wait briefly instead of
///   failing immediately with `SQLITE_BUSY`;
/// - `synchronous=NORMAL` for WAL-mode durability without per-commit fsyncs.
pub fn apply_sqlite_pragmas(conn: &Connection) -> Result<(), String> {
    conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")
        .map_err(|e| e.to_string())?;
    conn.pragma_update(None, "busy_timeout", 5000_i64)
        .map_err(|e| e.to_string())?;
    conn.pragma_update(None, "synchronous", "NORMAL")
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn local_app_data_dir() -> Result<PathBuf, String> {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .ok_or_else(|| "LOCALAPPDATA is not set".to_string())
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
    /// `true` when a local inference engine exists on this machine
    /// (`llama-server` binary or a Python FastAPI environment).
    pub engine_installed: bool,
    /// Clean public-setup guidance (zero internal dev paths) when offline.
    pub guidance: String,
    /// Document Protocol server (Python FastAPI) answering on :8000.
    pub protocol_online: bool,
    /// OpenAI-compatible LLM chat runtime answering `/v1/models` on :8001
    /// (dedicated GGUF engine) or :8000 (standalone GGUF mode).
    pub llm_online: bool,
    /// Port serving the LLM chat runtime, when `llm_online`.
    pub llm_port: Option<u16>,
    /// `true` when no GGUF chat engine (llama-server / llama_cpp.server)
    /// exists on this machine — the UI offers the 1-click chat engine
    /// installer instead of pretending LLM chat is ready.
    pub needs_llm_engine: bool,
}

async fn probe_port(client: &reqwest::Client, port: u16) -> Option<()> {
    let url = format!("http://127.0.0.1:{port}/");
    client.get(&url).send().await.ok()?;
    // Any HTTP answer means the uvicorn server is up.
    Some(())
}

/// `true` when an OpenAI-compatible `/v1/models` endpoint answers 200 on
/// the port: a real LLM chat runtime (llama-server, llama_cpp.server, …).
async fn probe_llm(client: &reqwest::Client, port: u16) -> bool {
    client
        .get(format!("http://127.0.0.1:{port}/v1/models"))
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false)
}

#[tauri::command]
async fn get_backend_status(state: tauri::State<'_, AppState>) -> Result<BackendStatus, String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(1500))
        .build()
        .unwrap_or_default();
    let engine = {
        let conn = state.db.lock().ok();
        backend_runtime::engine_availability(conn.as_deref())
    };
    // Document Protocol role: ANY HTTP answer on :8000 (the protocol app
    // exposes no /health route).
    let protocol_online = probe_port(&client, 8000).await.is_some();
    // LLM chat role: an OpenAI-compatible /v1/models on :8001 (dedicated
    // GGUF engine beside the protocol server) or :8000 (standalone).
    let llm_port = if probe_llm(&client, 8001).await {
        Some(8001)
    } else if probe_llm(&client, 8000).await {
        Some(8000)
    } else {
        None
    };
    let llm_online = llm_port.is_some();
    let online = protocol_online || llm_online;
    let (detail, guidance) = match (protocol_online, llm_online) {
        (true, true) => (
            format!(
                "coPPeR chat + Document Protocol online (chat engine on :{}, protocol on :8000).",
                llm_port.unwrap_or(8000)
            ),
            String::new(),
        ),
        (true, false) => (
            "Document Protocol server (:8000) is online, but the GGUF chat engine is not started/installed yet."
                .to_string(),
            if engine.needs_llm_engine {
                "Install the coPPeR chat engine (llama-server) to enable live model-generated answers."
                    .to_string()
            } else {
                "A chat engine is installed but not running. Click 'Start Local Backend' to launch it on :8001."
                    .to_string()
            },
        ),
        (false, true) => (
            format!("coPPeR chat engine online on :{}.", llm_port.unwrap_or(8000)),
            String::new(),
        ),
        (false, false) => {
            if engine.any {
                (
                    "No local coPPeR backend detected on :8000 or :8001; using the Rust deterministic fallback.".to_string(),
                    "A local inference engine was found but is not running. Start it, or auto-install the standalone GGUF engine.".to_string(),
                )
            } else {
                (
                    "No local coPPeR backend or inference engine is installed on this PC.".to_string(),
                    "No inference engine found. Auto-install the local llama-server GGUF engine, or select an existing llama-server / Python executable.".to_string(),
                )
            }
        }
    };
    Ok(BackendStatus {
        online,
        port: llm_port.unwrap_or(8000),
        base_url: format!("http://127.0.0.1:{}", llm_port.unwrap_or(8000)),
        detail,
        engine_installed: engine.any,
        guidance,
        protocol_online,
        llm_online,
        llm_port,
        needs_llm_engine: engine.needs_llm_engine,
    })
}

/// Starts the local coPPeR backend with runtime-only discovery:
/// Mode A (standalone `llama-server` serving the active coPPeR GGUF),
/// then Mode B (local Python FastAPI uvicorn backend), then Mode C
/// (clean public-setup guidance error with zero internal dev paths).
#[tauri::command]
fn start_local_backend(state: tauri::State<'_, AppState>) -> Result<String, String> {
    backend_runtime::start_local_backend_with_state(state.inner()).map(|o| o.detail)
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
            model_registry::auto_setup_copper_base,
            model_registry::list_available_models,
            model_registry::set_active_model,
            model_registry::delete_model,
            model_registry::store_model_api_key,
            // backend status + launcher (runtime discovery, public-ready)
            get_backend_status,
            start_local_backend,
            backend_runtime::install_local_inference_runtime,
            backend_runtime::configure_backend_executable,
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

/* ------------------------------------------------------------------ */
/* Unit tests                                                          */
/* ------------------------------------------------------------------ */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_pragmas_applied_on_connection_init() {
        // P1-019: busy_timeout and synchronous must be set on every opened
        // connection, outside any transaction.
        let conn = Connection::open_in_memory().unwrap();
        apply_sqlite_pragmas(&conn).unwrap();

        let busy_timeout: i64 = conn
            .pragma_query_value(None, "busy_timeout", |r| r.get(0))
            .unwrap();
        assert_eq!(busy_timeout, 5000);

        let synchronous: i64 = conn
            .pragma_query_value(None, "synchronous", |r| r.get(0))
            .unwrap();
        assert_eq!(synchronous, 1); // NORMAL

        let foreign_keys: i64 = conn
            .pragma_query_value(None, "foreign_keys", |r| r.get(0))
            .unwrap();
        assert_eq!(foreign_keys, 1);
    }

    #[test]
    fn invoke_cmd_names_match_generate_handler() {
        // Wave 2E: every IPC command name used by the desktop front end must
        // be registered in tauri::generate_handler!, including the local
        // runtime installer and base-model auto-setup commands.
        use std::collections::BTreeSet;
        use std::fs;
        use std::path::Path;

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let desktop_src = manifest_dir.join("..").join("src");
        let lib_rs = fs::read_to_string(manifest_dir.join("src").join("lib.rs")).unwrap();

        let start = lib_rs.find("generate_handler![").unwrap();
        let rest = &lib_rs[start + "generate_handler![".len()..];
        let end = rest.find(']').unwrap();
        let handlers: BTreeSet<String> = rest[..end]
            .lines()
            .map(|line| line.trim())
            .filter(|line| !line.is_empty() && !line.starts_with("//"))
            .filter_map(|line| {
                let entry = line.trim_end_matches(',').trim();
                if entry.is_empty() {
                    None
                } else {
                    Some(
                        entry
                            .rsplit("::")
                            .next()
                            .unwrap_or(entry)
                            .trim()
                            .to_string(),
                    )
                }
            })
            .collect();
        assert!(
            !handlers.is_empty(),
            "no handlers parsed from generate_handler!"
        );

        fn collect_source_files(dir: &Path, out: &mut Vec<PathBuf>) {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    collect_source_files(&path, out);
                } else if matches!(
                    path.extension().and_then(|e| e.to_str()),
                    Some("ts" | "tsx")
                ) {
                    out.push(path);
                }
            }
        }

        let invoke_re =
            regex::Regex::new(r#"invokeCmd\s*(?:<[^>]*>)?\s*\(\s*["']([A-Za-z0-9_]+)["']"#)
                .unwrap();
        let case_re = regex::Regex::new(r#"case\s+["']([A-Za-z0-9_]+)["']"#).unwrap();
        let mut sources = Vec::new();
        collect_source_files(&desktop_src, &mut sources);
        let mut command_names: Vec<String> = Vec::new();
        for path in &sources {
            let text = fs::read_to_string(path).unwrap();
            for caps in invoke_re.captures_iter(&text) {
                command_names.push(caps[1].to_string());
            }
        }
        let client_ts = fs::read_to_string(desktop_src.join("lib").join("tauriClient.ts")).unwrap();
        for caps in case_re.captures_iter(&client_ts) {
            command_names.push(caps[1].to_string());
        }

        for required in ["install_local_inference_runtime", "auto_setup_copper_base"] {
            assert!(
                handlers.contains(required),
                "missing generate_handler! entry: {required}"
            );
            assert!(
                command_names.iter().any(|name| name == required),
                "missing invokeCmd command name: {required}"
            );
        }
        for name in &command_names {
            assert!(
                handlers.contains(name),
                "invokeCmd command is not registered in generate_handler!: {name}"
            );
        }
    }
}
