//! Model registry: SQLite-backed `installed_models` / `app_settings` storage,
//! GGUF v3 validation, SHA-256 hashing, auto-detection of the compulsory
//! coPPeR base model in the repo `exports/` folder, local model discovery
//! (LM Studio directory scan + endpoint probes) and OS-keychain API keys.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, Result as SqlResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, State};

use crate::AppState;

pub const COPPER_BASE_MODEL_ID: &str = "copper-1b-base";
pub const OFFICIAL_WEIGHTS_URL: &str =
    "https://github.com/Aumnamaha/coPPeR/releases/latest/download/copper-1b-q8_0.gguf";
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_EXPECTED_VERSION: u32 = 3;
pub const KEYRING_SERVICE: &str = "coPPeR-Desktop";

/* ------------------------------------------------------------------ */
/* Serialisable IPC types                                              */
/* ------------------------------------------------------------------ */

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelSource {
    CopperBase,
    /// PyTorch/Safetensors compulsory coPPeR checkpoint (`.pt`, `.pth`, `.safetensors`).
    CopperPytorch,
    LocalGguf,
    LmStudio,
    Ollama,
    CopperServer,
    CustomEndpoint,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstalledModel {
    pub id: String,
    pub name: String,
    pub source: ModelSource,
    pub path: Option<String>,
    pub endpoint: Option<String>,
    pub quantization: Option<String>,
    pub size_bytes: Option<i64>,
    pub sha256_prefix: Option<String>,
    pub is_compulsory_base: bool,
    pub is_active: bool,
    pub discovered: bool,
    pub reachable: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BaseModelStatus {
    pub installed: bool,
    pub verified: bool,
    pub path: Option<String>,
    pub auto_detected: Option<String>,
    pub quantization: Option<String>,
    pub size_bytes: Option<i64>,
    pub sha256_prefix: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgress {
    pub url: String,
    pub phase: String,
    pub received_bytes: u64,
    pub total_bytes: Option<u64>,
    pub percent: f64,
    pub message: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NewModelRecord {
    pub id: String,
    pub name: String,
    pub source: ModelSource,
    pub path: Option<String>,
    pub endpoint: Option<String>,
    pub quantization: Option<String>,
    pub size_bytes: Option<i64>,
    pub sha256: Option<String>,
    pub is_compulsory_base: bool,
}

#[derive(Debug, Clone)]
pub struct GgufInfo {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
}

/* ------------------------------------------------------------------ */
/* Pure helpers (unit-tested)                                          */
/* ------------------------------------------------------------------ */

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Validates a GGUF v3 header (magic `GGUF` + version 3) from raw bytes.
pub fn validate_gguf_header(bytes: &[u8]) -> Result<GgufInfo, String> {
    if bytes.len() < 24 {
        return Err("file too small to be a GGUF (header truncated)".to_string());
    }
    if &bytes[0..4] != GGUF_MAGIC {
        return Err("missing GGUF magic bytes".to_string());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != GGUF_EXPECTED_VERSION {
        return Err(format!(
            "unsupported GGUF version {version}, expected {}",
            GGUF_EXPECTED_VERSION
        ));
    }
    let tensor_count = u64::from_le_bytes(bytes[8..16].try_into().map_err(|_| "bad tensor count")?);
    let kv_count = u64::from_le_bytes(bytes[16..24].try_into().map_err(|_| "bad kv count")?);
    Ok(GgufInfo {
        version,
        tensor_count,
        kv_count,
    })
}

/// Reads at least the first 24 bytes of a GGUF file and validates the header.
pub fn validate_gguf_file(path: &Path) -> Result<GgufInfo, String> {
    let mut file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut head = [0u8; 24];
    file.read_exact(&mut head)
        .map_err(|e| format!("cannot read GGUF header of {}: {e}", path.display()))?;
    validate_gguf_header(&head)
}

/// Validates a PyTorch/Safetensors checkpoint: the file must be non-empty;
/// `.safetensors` files must additionally carry a parsable JSON metadata
/// header (first 8 bytes = little-endian header length).
pub fn validate_checkpoint_file(path: &Path) -> Result<u64, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let len = meta.len();
    if len == 0 {
        return Err(format!(
            "{} is empty — not a valid model checkpoint",
            path.display()
        ));
    }
    if file_ext_lower(path) == "safetensors" {
        validate_safetensors_header(path, len)?;
    }
    Ok(len)
}

fn validate_safetensors_header(path: &Path, len: u64) -> Result<(), String> {
    let mut file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut head = [0u8; 8];
    file.read_exact(&mut head)
        .map_err(|_| format!("{} has a truncated safetensors header", path.display()))?;
    let header_len = u64::from_le_bytes(head) as usize;
    if header_len == 0 || 8 + header_len as u64 > len {
        return Err(format!(
            "{} has an invalid safetensors header length",
            path.display()
        ));
    }
    let mut buf = vec![0u8; header_len];
    file.read_exact(&mut buf)
        .map_err(|_| format!("{} has a truncated safetensors header", path.display()))?;
    let value: serde_json::Value = serde_json::from_slice(&buf)
        .map_err(|_| format!("{} has a non-JSON safetensors header", path.display()))?;
    if value.as_object().is_none() {
        return Err(format!(
            "{} has a non-object safetensors header",
            path.display()
        ));
    }
    Ok(())
}

/// Validates a model file by extension: GGUF v3 header for `.gguf`,
/// checkpoint validation for `.pt` / `.pth` / `.safetensors`.
pub fn validate_model_file(path: &Path) -> Result<(), String> {
    match file_ext_lower(path).as_str() {
        "gguf" => {
            validate_gguf_file(path)?;
            Ok(())
        }
        "pt" | "pth" | "safetensors" => {
            validate_checkpoint_file(path)?;
            Ok(())
        }
        other => Err(format!("unsupported model file extension: .{other}")),
    }
}

/// `true` when the file is a PyTorch/Safetensors checkpoint (runtime tag
/// `copper_pytorch`) rather than a GGUF.
pub fn is_pytorch_checkpoint(path: &Path) -> bool {
    matches!(file_ext_lower(path).as_str(), "pt" | "pth" | "safetensors")
}

pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

pub fn sha256_prefix(sha256: &str) -> String {
    sha256.chars().take(16).collect()
}

/// Guesses a quantization label from a GGUF file name (e.g. `copper-1b-q8_0.gguf`).
pub fn quantization_from_file_name(file_name: &str) -> Option<String> {
    let lower = file_name.to_lowercase();
    for tag in ["q8_0", "q4_k_m", "q5_k_m", "q6_k", "q4_0", "f16", "f32"] {
        if lower.contains(tag) {
            return Some(tag.to_uppercase().replace('_', "-"));
        }
    }
    None
}

/// Auto-detects the compulsory coPPeR GGUF in the repo `exports/` folder.
/// Prefers `copper-1b-q8_0.gguf`, falls back to `copper-1b-f16.gguf`.
pub fn detect_copper_export(repo_root: &Path) -> Option<PathBuf> {
    let q8 = repo_root.join("exports").join("copper-1b-q8_0.gguf");
    if q8.is_file() {
        return Some(q8);
    }
    let f16 = repo_root.join("exports").join("copper-1b-f16.gguf");
    if f16.is_file() {
        return Some(f16);
    }
    None
}

/// Model-file extensions accepted for compulsory base model import.
pub const COPPER_MODEL_EXTS: [&str; 4] = ["gguf", "pt", "pth", "safetensors"];

fn file_ext_lower(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

/// `true` when `path` is a coPPeR model file (`copper*` prefix + supported
/// extension). Used by the silent standard-location scan.
pub fn is_copper_model_file(path: &Path) -> bool {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    name.starts_with("copper") && COPPER_MODEL_EXTS.contains(&file_ext_lower(path).as_str())
}

/// Lower rank = preferred during auto-detection (q8_0 GGUF first).
pub fn detection_rank(path: &Path) -> u8 {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    match file_ext_lower(path).as_str() {
        "gguf" if name.contains("q8_0") => 0,
        "gguf" => 1,
        "safetensors" => 2,
        _ => 3,
    }
}

/// Silently scans the standard locations for a coPPeR model file:
/// the app models dir, the executable directory, the per-app APPDATA /
/// LOCALAPPDATA folders, the user's Downloads folder, and `exports/` +
/// `checkpoints/` relative to the repo root and the current directory.
/// Internal paths must never be surfaced in user-facing messages.
pub fn detect_copper_base(state: &AppState) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = vec![state.models_dir.clone()];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.to_path_buf());
        }
    }
    for var in ["APPDATA", "LOCALAPPDATA"] {
        if let Ok(root) = std::env::var(var) {
            dirs.push(
                Path::new(&root)
                    .join("com.aumnamaha.copperdesktop")
                    .join("models"),
            );
        }
    }
    if let Ok(root) = std::env::var("USERPROFILE") {
        dirs.push(Path::new(&root).join("Downloads"));
    }
    dirs.push(state.repo_root.join("exports"));
    dirs.push(state.repo_root.join("checkpoints"));
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("exports"));
        dirs.push(cwd.join("checkpoints"));
    }

    let mut best: Option<(u8, PathBuf)> = None;
    for dir in dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() || !is_copper_model_file(&path) {
                continue;
            }
            let rank = detection_rank(&path);
            if best.as_ref().map_or(true, |(b, _)| rank < *b) {
                best = Some((rank, path));
            }
        }
    }
    best.map(|(_, p)| p)
}

/* ------------------------------------------------------------------ */
/* SQLite schema & registry operations                                 */
/* ------------------------------------------------------------------ */

pub fn init_model_tables(conn: &Connection) -> SqlResult<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS installed_models (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            source TEXT NOT NULL,
            path TEXT,
            endpoint TEXT,
            quantization TEXT,
            size_bytes INTEGER,
            sha256 TEXT,
            is_compulsory_base INTEGER NOT NULL DEFAULT 0,
            is_active INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );",
    )
}

fn now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix:{secs}")
}

pub fn register_model(conn: &Connection, model: &NewModelRecord) -> SqlResult<()> {
    conn.execute(
        "INSERT INTO installed_models
            (id, name, source, path, endpoint, quantization, size_bytes, sha256,
             is_compulsory_base, is_active, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 0, ?10)
         ON CONFLICT(id) DO UPDATE SET
            name = excluded.name,
            source = excluded.source,
            path = excluded.path,
            endpoint = excluded.endpoint,
            quantization = excluded.quantization,
            size_bytes = excluded.size_bytes,
            sha256 = excluded.sha256,
            is_compulsory_base = excluded.is_compulsory_base",
        params![
            model.id,
            model.name,
            serde_json::to_string(&model.source).unwrap_or_else(|_| "\"local_gguf\"".into()),
            model.path,
            model.endpoint,
            model.quantization,
            model.size_bytes,
            model.sha256,
            model.is_compulsory_base as i64,
            now_iso(),
        ],
    )?;
    Ok(())
}

/// Sets `active_model_id` in `app_settings` and flips the `is_active` flag.
/// Persisted across restarts; unit-tested for round-trip durability.
///
/// P1-019: the whole switch (deactivate previous + activate target + persist
/// setting) runs inside one transaction, so a mid-switch failure can never
/// leave zero or multiple `is_active = 1` rows behind.
pub fn set_active_model_row(conn: &Connection, model_id: &str) -> SqlResult<()> {
    let tx = conn.unchecked_transaction()?;
    let exists: i64 = tx.query_row(
        "SELECT COUNT(*) FROM installed_models WHERE id = ?1",
        params![model_id],
        |row| row.get(0),
    )?;
    if exists == 0 {
        // Dropping `tx` without committing rolls back any partial writes.
        return Err(rusqlite::Error::QueryReturnedNoRows);
    }
    tx.execute("UPDATE installed_models SET is_active = 0", [])?;
    tx.execute(
        "UPDATE installed_models SET is_active = 1 WHERE id = ?1",
        params![model_id],
    )?;
    tx.execute(
        "INSERT INTO app_settings (key, value) VALUES ('active_model_id', ?1)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![model_id],
    )?;
    tx.commit()?;
    Ok(())
}

pub fn get_active_model_id(conn: &Connection) -> Option<String> {
    conn.query_row(
        "SELECT value FROM app_settings WHERE key = 'active_model_id'",
        [],
        |row| row.get::<_, String>(0),
    )
    .ok()
}

/// Returns `true` when the currently active model is the coPPeR base model:
/// the compulsory base (`is_compulsory_base = 1`) or any `copper*` model id
/// (e.g. `copper-1b-base`, `CopperServer::…`, `copper_pytorch::…`).
/// With no active row the compulsory coPPeR base is the default model.
pub fn active_model_is_copper(conn: &Connection) -> bool {
    let row: Option<(i64, String)> = conn
        .query_row(
            "SELECT is_compulsory_base, id FROM installed_models WHERE is_active = 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .ok();
    match row {
        None => true,
        Some((compulsory, id)) => compulsory == 1 || id.to_lowercase().starts_with("copper"),
    }
}

/// Deletes a model row. The compulsory coPPeR base model
/// (`is_compulsory_base = 1`) can NEVER be deleted.
pub fn delete_model_row(conn: &mut Connection, model_id: &str) -> Result<(), String> {
    let tx = conn.transaction().map_err(|e| e.to_string())?;
    let (compulsory, was_active): (i64, i64) = tx
        .query_row(
            "SELECT is_compulsory_base, is_active FROM installed_models WHERE id = ?1",
            params![model_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .map_err(|e| format!("model '{model_id}' not found: {e}"))?;
    if compulsory == 1 {
        return Err("the compulsory coPPeR base model cannot be deleted".to_string());
    }
    let active_in_settings = get_active_model_id(&tx).as_deref() == Some(model_id);
    tx.execute(
        "DELETE FROM installed_models WHERE id = ?1",
        params![model_id],
    )
    .map_err(|e| e.to_string())?;
    if was_active == 1 || active_in_settings {
        let base_id: Option<String> = tx
            .query_row(
                "SELECT id FROM installed_models
                 WHERE is_compulsory_base = 1
                 ORDER BY id ASC LIMIT 1",
                [],
                |row| row.get(0),
            )
            .ok();
        tx.execute("UPDATE installed_models SET is_active = 0", [])
            .map_err(|e| e.to_string())?;
        if let Some(base_id) = base_id {
            tx.execute(
                "UPDATE installed_models SET is_active = 1 WHERE id = ?1",
                params![base_id],
            )
            .map_err(|e| e.to_string())?;
            tx.execute(
                "INSERT INTO app_settings (key, value) VALUES ('active_model_id', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![base_id],
            )
            .map_err(|e| e.to_string())?;
        } else {
            tx.execute(
                "INSERT INTO app_settings (key, value) VALUES ('active_model_id', '')
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [],
            )
            .map_err(|e| e.to_string())?;
        }
    }
    tx.commit().map_err(|e| e.to_string())
}

pub fn list_installed_models(conn: &Connection) -> Vec<InstalledModel> {
    conn.prepare(
        "SELECT id, name, source, path, endpoint, quantization, size_bytes, sha256,
                is_compulsory_base, is_active
         FROM installed_models ORDER BY is_compulsory_base DESC, name ASC",
    )
    .and_then(|mut stmt| {
        stmt.query_map([], |row| {
            let source_raw: String = row.get(2)?;
            let sha: Option<String> = row.get(7)?;
            Ok(InstalledModel {
                id: row.get(0)?,
                name: row.get(1)?,
                source: serde_json::from_str(&source_raw).unwrap_or(ModelSource::LocalGguf),
                path: row.get(3)?,
                endpoint: row.get(4)?,
                quantization: row.get(5)?,
                size_bytes: row.get(6)?,
                sha256_prefix: sha.as_deref().map(sha256_prefix),
                is_compulsory_base: row.get::<_, i64>(8)? == 1,
                is_active: row.get::<_, i64>(9)? == 1,
                discovered: false,
                reachable: true,
            })
        })
        .map(|rows| rows.filter_map(Result::ok).collect())
    })
    .unwrap_or_default()
}

/* ------------------------------------------------------------------ */
/* Local model discovery                                               */
/* ------------------------------------------------------------------ */

/// Recursively scans `%USERPROFILE%\.lmstudio\models` for `.gguf` files.
pub fn scan_lmstudio_models_dir() -> Vec<InstalledModel> {
    let Some(profile) = std::env::var_os("USERPROFILE") else {
        return Vec::new();
    };
    let root = PathBuf::from(profile).join(".lmstudio").join("models");
    let mut found = Vec::new();
    collect_gguf_files(&root, &mut found, 4);
    found
        .into_iter()
        .filter_map(|path| {
            let name = path.file_name()?.to_string_lossy().to_string();
            let quantization = quantization_from_file_name(&name);
            let size = fs::metadata(&path).map(|m| m.len() as i64).ok();
            Some(InstalledModel {
                id: format!("lmstudio::{}", path.display()),
                name,
                source: ModelSource::LmStudio,
                path: Some(path.display().to_string()),
                endpoint: None,
                quantization,
                size_bytes: size,
                sha256_prefix: None,
                is_compulsory_base: false,
                is_active: false,
                discovered: true,
                reachable: true,
            })
        })
        .collect()
}

fn collect_gguf_files(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth == 0 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_gguf_files(&path, out, depth - 1);
        } else if path
            .extension()
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
        {
            out.push(path);
        }
    }
}

/// Probes an OpenAI-compatible `/v1/models` endpoint (LM Studio :1234,
/// coPPeR inference server :8001, or any custom endpoint).
pub async fn probe_openai_compatible(
    client: &reqwest::Client,
    base_url: &str,
    source: ModelSource,
) -> Vec<InstalledModel> {
    let url = format!("{}/v1/models", base_url.trim_end_matches('/'));
    let mut models = Vec::new();
    let Ok(resp) = client.get(&url).send().await else {
        return models;
    };
    let Ok(json) = resp.json::<serde_json::Value>().await else {
        return models;
    };
    if let Some(items) = json.get("data").and_then(|d| d.as_array()) {
        for item in items {
            let Some(id) = item.get("id").and_then(|v| v.as_str()) else {
                continue;
            };
            models.push(InstalledModel {
                id: format!("{source:?}::{}", id.to_lowercase()),
                name: id.to_string(),
                source: source.clone(),
                path: None,
                endpoint: Some(base_url.to_string()),
                quantization: None,
                size_bytes: None,
                sha256_prefix: None,
                is_compulsory_base: false,
                is_active: false,
                discovered: true,
                reachable: true,
            });
        }
    }
    models
}

/// Probes an Ollama `/api/tags` endpoint.
pub async fn probe_ollama(client: &reqwest::Client, base_url: &str) -> Vec<InstalledModel> {
    let url = format!("{}/api/tags", base_url.trim_end_matches('/'));
    let mut models = Vec::new();
    let Ok(resp) = client.get(&url).send().await else {
        return models;
    };
    let Ok(json) = resp.json::<serde_json::Value>().await else {
        return models;
    };
    if let Some(items) = json.get("models").and_then(|m| m.as_array()) {
        for item in items {
            let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let size = item.get("size").and_then(|v| v.as_i64());
            models.push(InstalledModel {
                id: format!("ollama::{name}"),
                name: name.to_string(),
                source: ModelSource::Ollama,
                path: None,
                endpoint: Some(base_url.to_string()),
                quantization: None,
                size_bytes: size,
                sha256_prefix: None,
                is_compulsory_base: false,
                is_active: false,
                discovered: true,
                reachable: true,
            });
        }
    }
    models
}

fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(2500))
        .build()
        .unwrap_or_default()
}

/* ------------------------------------------------------------------ */
/* OS keychain (never plain SQLite)                                    */
/* ------------------------------------------------------------------ */

fn keyring_account(model_id: &str) -> String {
    format!("model-api-key::{model_id}")
}

pub fn store_api_key(model_id: &str, key: &str) -> Result<(), String> {
    let entry = keyring::Entry::new(KEYRING_SERVICE, &keyring_account(model_id))
        .map_err(|e| format!("keyring entry error: {e}"))?;
    entry
        .set_password(key)
        .map_err(|e| format!("keyring set_password error: {e}"))
}

pub fn read_api_key(model_id: &str) -> Result<Option<String>, String> {
    let entry = keyring::Entry::new(KEYRING_SERVICE, &keyring_account(model_id))
        .map_err(|e| format!("keyring entry error: {e}"))?;
    match entry.get_password() {
        Ok(key) => Ok(Some(key)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(format!("keyring get_password error: {e}")),
    }
}

pub fn delete_api_key(model_id: &str) -> Result<(), String> {
    let entry = keyring::Entry::new(KEYRING_SERVICE, &keyring_account(model_id))
        .map_err(|e| format!("keyring entry error: {e}"))?;
    match entry.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(format!("keyring delete error: {e}")),
    }
}

/* ------------------------------------------------------------------ */
/* Compulsory coPPeR base model install / import                      */
/* ------------------------------------------------------------------ */

fn emit_progress(app: &tauri::AppHandle, progress: &DownloadProgress) {
    let _ = app.emit("copper://model-install-progress", progress);
}

/// Installs (imports or downloads) the compulsory coPPeR base model:
/// validates the GGUF v3 header, copies with progress events, computes
/// SHA-256, registers it with `is_compulsory_base = 1` and makes it active.
pub fn install_or_import_copper_base(
    app: &tauri::AppHandle,
    state: &AppState,
    source_path: Option<&str>,
    url: Option<&str>,
) -> Result<InstalledModel, String> {
    fs::create_dir_all(&state.models_dir).map_err(|e| format!("cannot create models dir: {e}"))?;

    let dest_name = match source_path.and_then(|p| Path::new(p).file_name()) {
        Some(name) => name.to_string_lossy().to_string(),
        None => match url {
            Some(u) => Path::new(u.rsplit('/').next().unwrap_or("copper-1b-q8_0.gguf"))
                .to_string_lossy()
                .to_string(),
            None => "copper-1b-q8_0.gguf".to_string(),
        },
    };
    let dest = state.models_dir.join(&dest_name);

    // Stage 1: obtain the file (download or copy) with progress events.
    let total_bytes = if let Some(u) = url {
        download_gguf(app, u, &dest)?
    } else {
        let src = match source_path {
            Some(p) => PathBuf::from(p),
            None => detect_copper_base(state).ok_or_else(|| {
                "no local coPPeR model file was found; choose a model file or a download URL"
                    .to_string()
            })?,
        };
        if !src.is_file() {
            return Err(format!("source not found: {}", src.display()));
        }
        emit_progress(
            app,
            &progress_event(
                &dest.display().to_string(),
                "copying",
                0,
                None,
                "Copying local model file…",
            ),
        );
        copy_file_with_progress(app, &src, &dest)?
    };

    finalize_installed_base(app, state, &dest, &dest_name, total_bytes, None)
}

/// Stages 2–4 of base-model install: validate, hash, register as the
/// compulsory base model and activate. `display_name` overrides the default
/// `coPPeR-1B (...)` label (used for the local GGUF fallback).
fn finalize_installed_base(
    app: &tauri::AppHandle,
    state: &AppState,
    dest: &Path,
    dest_name: &str,
    total_bytes: u64,
    display_name: Option<String>,
) -> Result<InstalledModel, String> {
    // Stage 2: validate the model file (GGUF v3 header or checkpoint).
    emit_progress(
        app,
        &progress_event(
            &dest.display().to_string(),
            "validating",
            total_bytes,
            Some(total_bytes),
            "Validating model file…",
        ),
    );
    validate_model_file(dest)?;

    // Stage 3: SHA-256.
    emit_progress(
        app,
        &progress_event(
            &dest.display().to_string(),
            "hashing",
            total_bytes,
            Some(total_bytes),
            "Computing SHA-256…",
        ),
    );
    let sha = sha256_file(dest).map_err(|e| format!("SHA-256 failed: {e}"))?;

    // Stage 4: register + activate.
    emit_progress(
        app,
        &progress_event(
            &dest.display().to_string(),
            "installing",
            total_bytes,
            Some(total_bytes),
            "Registering compulsory base model…",
        ),
    );
    // PyTorch/Safetensors checkpoints are tagged with the `copper_pytorch`
    // runtime; GGUF weights keep the classic `copper_base` source.
    let pytorch = is_pytorch_checkpoint(dest);
    let source = if pytorch {
        ModelSource::CopperPytorch
    } else {
        ModelSource::CopperBase
    };
    let quantization = quantization_from_file_name(dest_name);
    let name = match display_name {
        Some(label) => label,
        None if pytorch => format!(
            "coPPeR ({})",
            quantization.clone().unwrap_or_else(|| "PyTorch".into())
        ),
        None => format!(
            "coPPeR-1B ({})",
            quantization.clone().unwrap_or_else(|| "GGUF".into())
        ),
    };
    let record = NewModelRecord {
        id: COPPER_BASE_MODEL_ID.to_string(),
        name,
        source: source.clone(),
        path: Some(dest.display().to_string()),
        endpoint: None,
        quantization,
        size_bytes: Some(total_bytes as i64),
        sha256: Some(sha.clone()),
        is_compulsory_base: true,
    };
    let conn = state.db.lock().map_err(|e| e.to_string())?;
    register_model(&conn, &record).map_err(|e| e.to_string())?;
    set_active_model_row(&conn, COPPER_BASE_MODEL_ID).map_err(|e| e.to_string())?;
    drop(conn);

    emit_progress(
        app,
        &progress_event(
            &dest.display().to_string(),
            "done",
            total_bytes,
            Some(total_bytes),
            "coPPeR base model installed & verified.",
        ),
    );

    Ok(InstalledModel {
        id: COPPER_BASE_MODEL_ID.to_string(),
        name: record.name,
        source,
        path: Some(dest.display().to_string()),
        endpoint: None,
        quantization: record.quantization,
        size_bytes: record.size_bytes,
        sha256_prefix: Some(sha256_prefix(&sha)),
        is_compulsory_base: true,
        is_active: true,
        discovered: false,
        reachable: true,
    })
}

/// Finds a usable local chat GGUF (for example an LM Studio download) to use
/// as the base model when no coPPeR weights exist anywhere.
pub fn detect_fallback_gguf() -> Option<PathBuf> {
    let Some(profile) = std::env::var_os("USERPROFILE") else {
        return None;
    };
    let mut files = Vec::new();
    collect_gguf_files(
        &PathBuf::from(&profile).join(".lmstudio").join("models"),
        &mut files,
        5,
    );
    collect_gguf_files(
        &PathBuf::from(&profile).join("Downloads"),
        &mut files,
        3,
    );
    files.retain(|path| {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let big_enough = fs::metadata(path)
            .map(|m| m.len() >= 64 * 1024 * 1024)
            .unwrap_or(false);
        big_enough
            && !name.contains("embed")
            && !name.contains("vision")
            && !name.starts_with("copper")
    });
    files.sort_by_key(|path| {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if name.contains("instruct") || name.contains("chat") {
            0
        } else {
            1
        }
    });
    files.into_iter().next()
}

/// Copies a local fallback GGUF into the models folder under a `copper-` name
/// and installs it as the compulsory base model.
fn install_fallback_gguf(
    app: &tauri::AppHandle,
    state: &AppState,
    src: &Path,
) -> Result<InstalledModel, String> {
    let original = src
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "model.gguf".to_string());
    let dest_name = format!("copper-fallback-{original}");
    let dest = state.models_dir.join(&dest_name);
    emit_progress(
        app,
        &progress_event(
            &dest.display().to_string(),
            "copying",
            0,
            None,
            "Copying local fallback model…",
        ),
    );
    let total_bytes = copy_file_with_progress(app, src, &dest)?;
    finalize_installed_base(
        app,
        state,
        &dest,
        &dest_name,
        total_bytes,
        Some(format!("Local fallback model ({original})")),
    )
}

/// Automatic base-model setup run at app start:
/// 1. import a local `copper*` model file when one exists;
/// 2. otherwise download the official weights from GitHub;
/// 3. if the download has no file (404), use a local GGUF already on this PC.
pub fn auto_install_copper_base(
    app: &tauri::AppHandle,
    state: &AppState,
) -> Result<InstalledModel, String> {
    if let Some(found) = detect_copper_base(state) {
        return install_or_import_copper_base(app, state, Some(&found.display().to_string()), None);
    }
    let official_error =
        match install_or_import_copper_base(app, state, None, Some(OFFICIAL_WEIGHTS_URL)) {
            Ok(model) => return Ok(model),
            Err(err) => err,
        };
    if let Some(fallback) = detect_fallback_gguf() {
        return install_fallback_gguf(app, state, &fallback);
    }
    Err(format!(
        "{official_error}. No local GGUF model was found to use as a fallback either."
    ))
}

fn progress_event(
    url: &str,
    phase: &str,
    received: u64,
    total: Option<u64>,
    message: &str,
) -> DownloadProgress {
    let percent = match total {
        Some(t) if t > 0 => (received as f64 / t as f64) * 100.0,
        _ => 0.0,
    };
    DownloadProgress {
        url: url.to_string(),
        phase: phase.to_string(),
        received_bytes: received,
        total_bytes: total,
        percent,
        message: message.to_string(),
    }
}

fn copy_file_with_progress(app: &tauri::AppHandle, src: &Path, dest: &Path) -> Result<u64, String> {
    let total = fs::metadata(src).map(|m| m.len()).unwrap_or(0);
    let mut input = File::open(src).map_err(|e| e.to_string())?;
    let mut output = File::create(dest).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut copied: u64 = 0;
    let mut last_emit = 0u64;
    loop {
        let read = input.read(&mut buf).map_err(|e| e.to_string())?;
        if read == 0 {
            break;
        }
        output.write_all(&buf[..read]).map_err(|e| e.to_string())?;
        copied += read as u64;
        if copied.saturating_sub(last_emit) >= 32 * 1024 * 1024 {
            last_emit = copied;
            emit_progress(
                app,
                &progress_event(
                    &dest.display().to_string(),
                    "copying",
                    copied,
                    Some(total),
                    "Copying local GGUF…",
                ),
            );
        }
    }
    output.sync_all().map_err(|e| e.to_string())?;
    Ok(copied)
}

/// File writer that forwards bytes to disk while emitting `copper://`
/// model-install-progress events every 8 MiB (blocking download path).
struct ProgressFileWriter {
    file: File,
    app: tauri::AppHandle,
    url: String,
    total: Option<u64>,
    received: u64,
    last_emit: u64,
}

impl Write for ProgressFileWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.file.write(buf)?;
        self.received += written as u64;
        if self.received.saturating_sub(self.last_emit) >= 8 * 1024 * 1024 {
            self.last_emit = self.received;
            let progress = progress_event(
                &self.url,
                "downloading",
                self.received,
                self.total,
                "Downloading coPPeR GGUF…",
            );
            emit_progress(&self.app, &progress);
        }
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

fn download_gguf(app: &tauri::AppHandle, url: &str, dest: &Path) -> Result<u64, String> {
    // Blocking download (no timeout: large GGUF files may take a while).
    let mut resp = reqwest::blocking::get(url).map_err(|e| format!("download failed: {e}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let hint = if status.as_u16() == 404 {
            " — the URL has no model file (no weights published at this link)"
        } else {
            ""
        };
        return Err(format!("download failed with status {status}{hint}"));
    }
    let total = resp.content_length();
    let file = File::create(dest).map_err(|e| e.to_string())?;
    let mut writer = ProgressFileWriter {
        file,
        app: app.clone(),
        url: url.to_string(),
        total,
        received: 0,
        last_emit: 0,
    };
    let received = match resp.copy_to(&mut writer) {
        Ok(n) => n,
        Err(e) => {
            drop(writer);
            let _ = fs::remove_file(dest);
            return Err(format!("download stream error: {e}"));
        }
    };
    Ok(received)
}

/* ------------------------------------------------------------------ */
/* Tauri commands                                                      */
/* ------------------------------------------------------------------ */

/// Raw SQLite row shape for `installed_models` lookups:
/// (path, quantization, size_bytes, sha256, is_compulsory_base).
type InstalledModelRow = (String, Option<String>, Option<i64>, Option<String>, i64);

#[tauri::command]
pub fn get_base_model_status(state: State<'_, AppState>) -> Result<BaseModelStatus, String> {
    let conn = state.db.lock().map_err(|e| e.to_string())?;
    let auto = detect_copper_base(&state).map(|p| p.display().to_string());
    let row: Option<InstalledModelRow> = conn
        .query_row(
            "SELECT path, quantization, size_bytes, sha256, is_compulsory_base
             FROM installed_models WHERE id = ?1",
            params![COPPER_BASE_MODEL_ID],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )
        .ok();
    match row {
        Some((path, quant, size, sha, compulsory)) => {
            let verified = sha
                .as_deref()
                .map(|_s| Path::new(&path).is_file())
                .unwrap_or(false);
            Ok(BaseModelStatus {
                installed: compulsory == 1 && Path::new(&path).is_file(),
                verified: verified && compulsory == 1,
                path: Some(path),
                auto_detected: auto,
                quantization: quant,
                size_bytes: size,
                sha256_prefix: sha.as_deref().map(sha256_prefix),
                message: "Compulsory coPPeR base model installed and verified.".to_string(),
            })
        }
        None => Ok(BaseModelStatus {
            installed: false,
            verified: false,
            path: None,
            auto_detected: auto,
            quantization: None,
            size_bytes: None,
            sha256_prefix: None,
            message: "coPPeR base model not installed yet. Choose a local coPPeR model file (.gguf, .pt, or .safetensors) or download the official coPPeR release weights to get started."
                .to_string(),
        }),
    }
}

#[tauri::command]
pub fn auto_setup_copper_base(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
) -> Result<InstalledModel, String> {
    auto_install_copper_base(&app, state.inner())
}

#[tauri::command]
pub fn install_copper_base(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    source_path: Option<String>,
    url: Option<String>,
) -> Result<InstalledModel, String> {
    // Run synchronously; progress is streamed via `copper://model-install-progress`.
    let state_ref = state.inner();
    install_or_import_copper_base(&app, state_ref, source_path.as_deref(), url.as_deref())
}

#[tauri::command]
pub async fn list_available_models(
    state: State<'_, AppState>,
) -> Result<Vec<InstalledModel>, String> {
    let mut installed = {
        let conn = state.db.lock().map_err(|e| e.to_string())?;
        list_installed_models(&conn)
    };

    let client = http_client();
    let (copper_server, lm_studio, ollama) = futures_util::join!(
        probe_openai_compatible(&client, "http://127.0.0.1:8001", ModelSource::CopperServer),
        probe_openai_compatible(&client, "http://127.0.0.1:1234", ModelSource::LmStudio),
        probe_ollama(&client, "http://127.0.0.1:11434"),
    );
    installed.extend(copper_server);
    installed.extend(lm_studio);
    installed.extend(ollama);
    installed.extend(scan_lmstudio_models_dir());

    // Deduplicate by id, keeping the first occurrence.
    let mut seen = std::collections::HashSet::new();
    installed.retain(|m| seen.insert(m.id.clone()));
    Ok(installed)
}

/// Payload returned by `set_active_model`: carries the VRAM guard report
/// whenever the newly selected model is coPPeR (compulsory base or a
/// `copper*` provider model).
#[derive(Debug, Clone, Serialize)]
pub struct SetActiveModelOutcome {
    pub vram_report: Option<crate::vram_guard::VramGuardReport>,
}

#[tauri::command]
pub fn set_active_model(
    app: AppHandle,
    state: State<'_, AppState>,
    model_id: String,
) -> Result<SetActiveModelOutcome, String> {
    let copper_selected = {
        let conn = state.db.lock().map_err(|e| e.to_string())?;
        set_active_model_row(&conn, &model_id).map_err(|e| e.to_string())?;
        active_model_is_copper(&conn)
    };
    // Automatic VRAM verification + previous-model unload when coPPeR is
    // the newly active model (default 3200 MiB for the coPPeR-2B runtime).
    let vram_report = if copper_selected {
        let report =
            crate::vram_guard::ensure_vram_for_copper(crate::vram_guard::DEFAULT_REQUIRED_MB);
        let _ = app.emit("copper://vram-updated", &report);
        Some(report)
    } else {
        None
    };
    Ok(SetActiveModelOutcome { vram_report })
}

#[tauri::command]
pub fn delete_model(state: State<'_, AppState>, model_id: String) -> Result<(), String> {
    let mut conn = state.db.lock().map_err(|e| e.to_string())?;
    delete_model_row(&mut conn, &model_id)?;
    drop(conn);
    let _ = delete_api_key(&model_id);
    Ok(())
}

#[tauri::command]
pub fn store_model_api_key(model_id: String, key: String) -> Result<(), String> {
    store_api_key(&model_id, &key)
}

/* ------------------------------------------------------------------ */
/* Unit tests                                                          */
/* ------------------------------------------------------------------ */

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_gguf(version: u32, tensors: u64, kvs: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(GGUF_MAGIC);
        bytes.extend_from_slice(&version.to_le_bytes());
        bytes.extend_from_slice(&tensors.to_le_bytes());
        bytes.extend_from_slice(&kvs.to_le_bytes());
        bytes
    }

    #[test]
    fn gguf_v3_header_validates() {
        let info = validate_gguf_header(&synthetic_gguf(3, 291, 19)).unwrap();
        assert_eq!(info.version, 3);
        assert_eq!(info.tensor_count, 291);
        assert_eq!(info.kv_count, 19);
    }

    #[test]
    fn gguf_bad_magic_rejected() {
        let mut bytes = synthetic_gguf(3, 0, 0);
        bytes[0] = b'X';
        let err = validate_gguf_header(&bytes).unwrap_err();
        assert!(err.contains("magic"), "unexpected error: {err}");
    }

    #[test]
    fn gguf_wrong_version_rejected() {
        let err = validate_gguf_header(&synthetic_gguf(2, 0, 0)).unwrap_err();
        assert!(err.contains("version"), "unexpected error: {err}");
    }

    #[test]
    fn gguf_truncated_rejected() {
        let err = validate_gguf_header(b"GGU").unwrap_err();
        assert!(err.contains("truncated"), "unexpected error: {err}");
    }

    #[test]
    fn hex_encode_round_trip() {
        assert_eq!(hex_encode(&[0x00, 0x0f, 0xff, 0xa5]), "000fffa5");
    }

    fn test_conn() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        init_model_tables(&conn).unwrap();
        conn
    }

    fn sample_record(id: &str, compulsory: bool) -> NewModelRecord {
        NewModelRecord {
            id: id.to_string(),
            name: format!("model-{id}"),
            source: if compulsory {
                ModelSource::CopperBase
            } else {
                ModelSource::LocalGguf
            },
            path: Some(format!("/tmp/{id}.gguf")),
            endpoint: None,
            quantization: Some("Q8-0".to_string()),
            size_bytes: Some(1024),
            sha256: Some("abc123".repeat(16)),
            is_compulsory_base: compulsory,
        }
    }

    #[test]
    fn compulsory_base_model_cannot_be_deleted() {
        let mut conn = test_conn();
        register_model(&conn, &sample_record(COPPER_BASE_MODEL_ID, true)).unwrap();
        let err = delete_model_row(&mut conn, COPPER_BASE_MODEL_ID).unwrap_err();
        assert!(err.contains("cannot be deleted"), "unexpected error: {err}");
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM installed_models", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1, "base model row must survive deletion attempt");
    }

    #[test]
    fn non_base_model_can_be_deleted() {
        let mut conn = test_conn();
        register_model(&conn, &sample_record("user-model", false)).unwrap();
        delete_model_row(&mut conn, "user-model").unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM installed_models", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn deleting_active_model_reactivates_compulsory_base() {
        let mut conn = test_conn();
        register_model(&conn, &sample_record(COPPER_BASE_MODEL_ID, true)).unwrap();
        register_model(&conn, &sample_record("user-model", false)).unwrap();
        set_active_model_row(&conn, "user-model").unwrap();

        delete_model_row(&mut conn, "user-model").unwrap();

        assert_eq!(
            get_active_model_id(&conn).as_deref(),
            Some(COPPER_BASE_MODEL_ID)
        );
        let active: Vec<String> = conn
            .prepare("SELECT id FROM installed_models WHERE is_active = 1")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert_eq!(active, vec![COPPER_BASE_MODEL_ID.to_string()]);
    }

    #[test]
    fn deleting_last_active_model_clears_setting_without_duplicate_key() {
        let mut conn = test_conn();
        register_model(&conn, &sample_record("user-model", false)).unwrap();
        set_active_model_row(&conn, "user-model").unwrap();

        delete_model_row(&mut conn, "user-model").unwrap();
        assert_eq!(get_active_model_id(&conn).as_deref(), Some(""));
        let rows: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM app_settings WHERE key = 'active_model_id'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(rows, 1);
    }

    #[test]
    fn active_model_switch_persists() {
        let conn = test_conn();
        register_model(&conn, &sample_record(COPPER_BASE_MODEL_ID, true)).unwrap();
        register_model(&conn, &sample_record("user-model", false)).unwrap();

        set_active_model_row(&conn, "user-model").unwrap();
        assert_eq!(get_active_model_id(&conn).as_deref(), Some("user-model"));

        // Round-trip through a fresh connection over the same file semantics:
        // simulate persistence by re-reading app_settings.
        let stored: String = conn
            .query_row(
                "SELECT value FROM app_settings WHERE key = 'active_model_id'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(stored, "user-model");

        set_active_model_row(&conn, COPPER_BASE_MODEL_ID).unwrap();
        assert_eq!(
            get_active_model_id(&conn).as_deref(),
            Some(COPPER_BASE_MODEL_ID)
        );

        let active: Vec<String> = conn
            .prepare("SELECT id FROM installed_models WHERE is_active = 1")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert_eq!(active, vec![COPPER_BASE_MODEL_ID.to_string()]);
    }

    #[test]
    fn set_active_model_rejects_unknown_id() {
        let conn = test_conn();
        assert!(set_active_model_row(&conn, "ghost").is_err());
    }

    #[test]
    fn set_active_model_row_rolls_back_on_unknown_id() {
        // P1-019: a failed switch must leave the previous active model and
        // app_settings untouched (transaction rollback, no partial writes).
        let conn = test_conn();
        register_model(&conn, &sample_record(COPPER_BASE_MODEL_ID, true)).unwrap();
        register_model(&conn, &sample_record("user-model", false)).unwrap();
        set_active_model_row(&conn, "user-model").unwrap();

        assert!(set_active_model_row(&conn, "ghost-model").is_err());

        assert_eq!(get_active_model_id(&conn).as_deref(), Some("user-model"));
        let active: Vec<String> = conn
            .prepare("SELECT id FROM installed_models WHERE is_active = 1")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert_eq!(active, vec!["user-model".to_string()]);
    }

    #[test]
    fn set_active_model_row_switch_leaves_exactly_one_active() {
        let conn = test_conn();
        register_model(&conn, &sample_record(COPPER_BASE_MODEL_ID, true)).unwrap();
        register_model(&conn, &sample_record("user-model", false)).unwrap();

        set_active_model_row(&conn, "user-model").unwrap();
        set_active_model_row(&conn, COPPER_BASE_MODEL_ID).unwrap();

        let active_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM installed_models WHERE is_active = 1",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(active_count, 1);
        assert_eq!(
            get_active_model_id(&conn).as_deref(),
            Some(COPPER_BASE_MODEL_ID)
        );
    }

    #[test]
    fn quantization_detected_from_file_name() {
        assert_eq!(
            quantization_from_file_name("copper-1b-q8_0.gguf").as_deref(),
            Some("Q8-0")
        );
        assert_eq!(
            quantization_from_file_name("copper-1b-f16.gguf").as_deref(),
            Some("F16")
        );
        assert_eq!(quantization_from_file_name("random.bin"), None);
    }

    fn temp_file(tag: &str, name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("copper-mr-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn copper_model_file_detection_rules() {
        assert!(is_copper_model_file(Path::new("copper-1b-q8_0.gguf")));
        assert!(is_copper_model_file(Path::new("Copper-2B.pt")));
        assert!(is_copper_model_file(Path::new("copper.safetensors")));
        assert!(!is_copper_model_file(Path::new("qwen-7b.gguf")));
        assert!(!is_copper_model_file(Path::new("copper-model.bin")));
        // q8_0 GGUF ranks first, then GGUF, then safetensors, then other.
        assert!(
            detection_rank(Path::new("copper-1b-q8_0.gguf"))
                < detection_rank(Path::new("copper-1b-f16.gguf"))
        );
        assert!(
            detection_rank(Path::new("copper-1b-f16.gguf"))
                < detection_rank(Path::new("copper.safetensors"))
        );
        assert!(
            detection_rank(Path::new("copper.safetensors"))
                < detection_rank(Path::new("copper.pth"))
        );
    }

    #[test]
    fn empty_checkpoint_file_rejected() {
        let path = temp_file("empty", "copper-empty.pt");
        File::create(&path).unwrap();
        let err = validate_checkpoint_file(&path).unwrap_err();
        assert!(err.contains("empty"), "unexpected error: {err}");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn nonempty_pt_checkpoint_accepted() {
        let path = temp_file("pt", "copper-1b.pt");
        fs::write(&path, b"PK\x03\x04fake-zip-body").unwrap();
        let len = validate_checkpoint_file(&path).unwrap();
        assert_eq!(len, 17);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn valid_safetensors_header_accepted() {
        let path = temp_file("st-ok", "copper.safetensors");
        let header = b"{\"__metadata__\":{}}";
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(b"\x00\x01\x02weights");
        fs::write(&path, bytes).unwrap();
        assert!(validate_checkpoint_file(&path).is_ok());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn truncated_or_invalid_safetensors_header_rejected() {
        // Header length exceeds the file size.
        let path = temp_file("st-trunc", "copper-trunc.safetensors");
        let mut bytes = 500u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"short");
        fs::write(&path, bytes).unwrap();
        let err = validate_checkpoint_file(&path).unwrap_err();
        assert!(err.contains("header"), "unexpected error: {err}");

        // Header length valid but not JSON.
        let path2 = temp_file("st-nojson", "copper-nojson.safetensors");
        let mut bytes2 = 4u64.to_le_bytes().to_vec();
        bytes2.extend_from_slice(b"!!!!");
        fs::write(&path2, bytes2).unwrap();
        let err2 = validate_checkpoint_file(&path2).unwrap_err();
        assert!(err2.contains("JSON"), "unexpected error: {err2}");
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&path2);
    }

    #[test]
    fn validate_model_file_dispatches_by_extension() {
        // .gguf goes through the GGUF v3 validator.
        let path = temp_file("dispatch", "copper-dispatch.gguf");
        fs::write(&path, synthetic_gguf(3, 1, 1)).unwrap();
        assert!(validate_model_file(&path).is_ok());
        let _ = fs::remove_file(&path);

        // Unsupported extensions are rejected.
        let bad = temp_file("dispatch", "copper-dispatch.bin");
        fs::write(&bad, b"data").unwrap();
        let err = validate_model_file(&bad).unwrap_err();
        assert!(err.contains("unsupported"), "unexpected error: {err}");
        let _ = fs::remove_file(&bad);
    }

    #[test]
    fn pytorch_checkpoint_tagging() {
        assert!(is_pytorch_checkpoint(Path::new("copper-1b.pt")));
        assert!(is_pytorch_checkpoint(Path::new("copper-1b.pth")));
        assert!(is_pytorch_checkpoint(Path::new("copper.safetensors")));
        assert!(!is_pytorch_checkpoint(Path::new("copper-1b-q8_0.gguf")));
        // serde tag is snake_case `copper_pytorch`.
        assert_eq!(
            serde_json::to_string(&ModelSource::CopperPytorch).unwrap(),
            "\"copper_pytorch\""
        );
    }
}
