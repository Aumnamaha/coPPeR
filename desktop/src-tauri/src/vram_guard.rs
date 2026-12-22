//! Automatic VRAM verification & previous-model unload trigger for coPPeR.
//!
//! Whenever the compulsory coPPeR base model is selected (or the user chats
//! with the bot while coPPeR is active), this module verifies that enough
//! GPU VRAM is free for the coPPeR hybrid runtime. When free VRAM is
//! insufficient it automatically unloads previously loaded models:
//!
//! 1. `lms unload --all` (LM Studio CLI, when on PATH) — exactly what a
//!    manual `lms unload --all` does;
//! 2. Ollama eviction — probes `http://127.0.0.1:11434/api/ps` for active
//!    models and sends `POST /api/generate` with `{"model": name,
//!    "keep_alive": 0}` to unload each one from VRAM.
//!
//! It then polls `nvidia-smi` (up to [`RECLAIM_POLL_ATTEMPTS`] ×
//! [`RECLAIM_POLL_INTERVAL_MS`]) until `free_mb >= required_mb` or timeout,
//! and returns a [`VramGuardReport`] that the UI renders as a banner/badge.
//!
//! TESTING GUARDRAIL: all unit tests run against [`MockVramEnv`] (in-memory,
//! scripted snapshots) so they never touch LM Studio, Ollama or the real GPU.

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::Serialize;

/// Default VRAM requirement (MiB) for the coPPeR-2B hybrid runtime.
pub const DEFAULT_REQUIRED_MB: u64 = 3200;
/// Maximum `nvidia-smi` re-poll attempts while reclaiming VRAM.
pub const RECLAIM_POLL_ATTEMPTS: u32 = 10;
/// Delay between reclamation polls, in milliseconds.
pub const RECLAIM_POLL_INTERVAL_MS: u64 = 1000;

/// Ollama local API endpoints used for model eviction.
pub const OLLAMA_PS_URL: &str = "http://127.0.0.1:11434/api/ps";
pub const OLLAMA_GENERATE_URL: &str = "http://127.0.0.1:11434/api/generate";

/// Maximum wall-clock time to wait for one `nvidia-smi` query.
pub const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(3);
/// Timeout for one Ollama HTTP request.
pub const OLLAMA_TIMEOUT: Duration = Duration::from_millis(2000);
/// Hard cap for any Ollama response body read into memory.
pub const MAX_OLLAMA_RESPONSE_BYTES: usize = 256 * 1024;

/// One `nvidia-smi` VRAM reading (all values in MiB).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct VramSnapshot {
    pub total_mb: u64,
    pub used_mb: u64,
    pub free_mb: u64,
}

/// Outcome of an `nvidia-smi` VRAM probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VramProbe {
    /// The driver answered with at least one parseable GPU row. Values are
    /// summed across every installed GPU.
    Reading(VramSnapshot),
    /// No NVIDIA tool/driver is installed: CPU-only fallback is allowed.
    NoTool,
    /// The tool exists but timed out, failed, or returned malformed output:
    /// GPU inference is refused instead of falling back silently.
    DriverError(String),
}

/// Structured outcome of the automatic VRAM verification + unload flow.
#[derive(Debug, Clone, Serialize)]
pub struct VramGuardReport {
    pub initial_free_mb: u64,
    pub final_free_mb: u64,
    pub total_mb: u64,
    pub required_mb: u64,
    /// Human-readable record of every unload action taken (or skipped).
    pub unloaded_actions: Vec<String>,
    /// `final_free_mb - initial_free_mb` (signed; may be negative).
    pub reclaimed_mb: i64,
    /// `true` when `final_free_mb >= required_mb` (or no GPU was detected).
    pub sufficient: bool,
    pub message: String,
}

/// Seam around every side-effecting system interaction (GPU telemetry,
/// LM Studio CLI, Ollama HTTP, timing) so the guard logic is fully
/// unit-testable with [`MockVramEnv`] and never touches live models.
pub trait VramEnv {
    /// Queries GPU VRAM via `nvidia-smi`, distinguishing a missing tool
    /// (CPU-only fallback) from a driver failure.
    fn query_vram(&self) -> VramProbe;
    /// Executes `lms unload --all`. `Ok(action)` describes what happened;
    /// `Err(reason)` when the `lms` CLI is missing or fails.
    fn unload_lm_studio(&self) -> Result<String, String>;
    /// Evicts every active Ollama model from VRAM (`keep_alive: 0`);
    /// returns the names of the models that were evicted.
    fn unload_ollama(&self) -> Vec<String>;
    /// Blocks the calling thread for `ms` milliseconds.
    fn sleep_ms(&self, ms: u64);
}

/* ------------------------------------------------------------------ */
/* Real system environment                                            */
/* ------------------------------------------------------------------ */

/// Production [`VramEnv`]: `nvidia-smi`, `lms unload --all`, Ollama HTTP.
pub struct SystemVramEnv;

impl SystemVramEnv {
    /// `CREATE_NO_WINDOW` on Windows so no console window ever flashes.
    fn hide_console(cmd: &mut Command) {
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let _ = cmd;
    }
}

/// Parses every `nvidia-smi --format=csv,noheader,nounits` row and sums
/// memory across all GPUs. Returns `None` when there are no rows or any row
/// is malformed.
pub fn parse_nvidia_smi_output(text: &str) -> Option<VramSnapshot> {
    let mut rows = 0u32;
    let mut total_mb = 0u64;
    let mut used_mb = 0u64;
    let mut free_mb = 0u64;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(|p| p.trim()).collect();
        if parts.len() < 3 {
            return None;
        }
        let total: u64 = parts[0].parse().ok()?;
        let used: u64 = parts[1].parse().ok()?;
        let free: u64 = parts[2].parse().ok()?;
        total_mb = total_mb.checked_add(total)?;
        used_mb = used_mb.checked_add(used)?;
        free_mb = free_mb.checked_add(free)?;
        rows += 1;
    }
    if rows == 0 {
        return None;
    }
    Some(VramSnapshot {
        total_mb,
        used_mb,
        free_mb,
    })
}

/// Runs a command and waits at most `timeout`, killing and reaping it on
/// expiry. `Ok(None)` means the timeout expired.
fn output_with_timeout(
    mut cmd: Command,
    timeout: Duration,
) -> std::io::Result<Option<std::process::Output>> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let deadline = Instant::now() + timeout;
    loop {
        if child.try_wait()?.is_some() {
            return child.wait_with_output().map(Some);
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// Ollama HTTP client: no redirects (a redirect could point at another
/// local service), 2 s timeout.
pub fn ollama_http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .timeout(OLLAMA_TIMEOUT)
        .connect_timeout(OLLAMA_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| format!("ollama client error: {e}"))
}

/// Reads a response body up to `cap` bytes and parses it as JSON. Returns
/// `None` when the body is larger than `cap` or is not JSON.
pub fn read_json_body_capped(
    resp: reqwest::blocking::Response,
    cap: usize,
) -> Option<serde_json::Value> {
    let mut buf = Vec::new();
    let mut limited = resp.take((cap as u64) + 1);
    limited.read_to_end(&mut buf).ok()?;
    if buf.len() > cap {
        return None;
    }
    serde_json::from_slice(&buf).ok()
}

impl VramEnv for SystemVramEnv {
    fn query_vram(&self) -> VramProbe {
        let program = if cfg!(target_os = "windows") {
            crate::backend_runtime::system_tool("nvidia-smi.exe")
        } else {
            std::path::PathBuf::from("nvidia-smi")
        };
        let mut cmd = Command::new(&program);
        cmd.args([
            "--query-gpu=memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ]);
        cmd.current_dir(std::env::temp_dir());
        Self::hide_console(&mut cmd);
        let output = match output_with_timeout(cmd, NVIDIA_SMI_TIMEOUT) {
            Ok(Some(output)) => output,
            Ok(None) => {
                return VramProbe::DriverError(format!(
                    "nvidia-smi did not answer within {} seconds",
                    NVIDIA_SMI_TIMEOUT.as_secs()
                ));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return VramProbe::NoTool,
            Err(err) => {
                return VramProbe::DriverError(format!("cannot run nvidia-smi: {err}"));
            }
        };
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let detail = if stderr.is_empty() {
                format!("nvidia-smi exited with {}", output.status)
            } else {
                stderr
            };
            return VramProbe::DriverError(detail);
        }
        let text = String::from_utf8_lossy(&output.stdout);
        match parse_nvidia_smi_output(&text) {
            Some(snapshot) => VramProbe::Reading(snapshot),
            None => VramProbe::DriverError("nvidia-smi returned no parseable GPU rows".to_string()),
        }
    }

    fn unload_lm_studio(&self) -> Result<String, String> {
        let mut cmd = Command::new("lms");
        cmd.args(["unload", "--all"]);
        cmd.current_dir(std::env::temp_dir());
        Self::hide_console(&mut cmd);
        let output = cmd
            .output()
            .map_err(|_| "lms CLI not found on PATH".to_string())?;
        if output.status.success() {
            Ok("Executed `lms unload --all` — LM Studio models unloaded from VRAM".to_string())
        } else {
            Err(format!(
                "`lms unload --all` failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ))
        }
    }

    fn unload_ollama(&self) -> Vec<String> {
        let Ok(client) = ollama_http_client() else {
            return Vec::new();
        };
        // Probe /api/ps for the models currently loaded in Ollama VRAM.
        let Ok(resp) = client.get(OLLAMA_PS_URL).send() else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }
        let Some(json) = read_json_body_capped(resp, MAX_OLLAMA_RESPONSE_BYTES) else {
            return Vec::new();
        };
        let Some(models) = json.get("models").and_then(|m| m.as_array()) else {
            return Vec::new();
        };
        let mut evicted = Vec::new();
        for model in models {
            let Some(name) = model.get("name").and_then(|n| n.as_str()) else {
                continue;
            };
            // keep_alive: 0 unloads the model from VRAM immediately.
            let ok = client
                .post(OLLAMA_GENERATE_URL)
                .json(&serde_json::json!({ "model": name, "keep_alive": 0 }))
                .send()
                .map(|r| r.status().is_success())
                .unwrap_or(false);
            if ok {
                evicted.push(name.to_string());
            }
        }
        evicted
    }

    fn sleep_ms(&self, ms: u64) {
        std::thread::sleep(std::time::Duration::from_millis(ms));
    }
}

/* ------------------------------------------------------------------ */
/* Guard logic (pure w.r.t. the environment)                          */
/* ------------------------------------------------------------------ */

/// Verifies free VRAM for coPPeR and automatically unloads previously
/// loaded LM Studio / Ollama models when it is insufficient.
pub fn ensure_vram_for_copper_with_env(env: &dyn VramEnv, required_mb: u64) -> VramGuardReport {
    let mut actions: Vec<String> = Vec::new();
    let initial = match env.query_vram() {
        VramProbe::Reading(snapshot) => snapshot,
        VramProbe::NoTool => {
            // CPU-only fallback: nvidia-smi is not installed.
            return VramGuardReport {
                initial_free_mb: 0,
                final_free_mb: 0,
                total_mb: 0,
                required_mb,
                unloaded_actions: actions,
                reclaimed_mb: 0,
                sufficient: true,
                message: "No NVIDIA GPU detected (nvidia-smi unavailable); CPU-only fallback — coPPeR will run on system RAM.".to_string(),
            };
        }
        VramProbe::DriverError(reason) => {
            // The tool/driver exists but failed: refuse GPU inference
            // instead of pretending this is a CPU-only machine.
            return VramGuardReport {
                initial_free_mb: 0,
                final_free_mb: 0,
                total_mb: 0,
                required_mb,
                unloaded_actions: actions,
                reclaimed_mb: 0,
                sufficient: false,
                message: format!(
                    "NVIDIA driver error ({reason}); coPPeR inference refused until the driver responds. Repair the NVIDIA driver or free GPU memory, then retry."
                ),
            };
        }
    };

    if initial.free_mb >= required_mb {
        return VramGuardReport {
            initial_free_mb: initial.free_mb,
            final_free_mb: initial.free_mb,
            total_mb: initial.total_mb,
            required_mb,
            unloaded_actions: actions,
            reclaimed_mb: 0,
            sufficient: true,
            message: format!(
                "VRAM sufficient: {} MiB free >= {} MiB required for coPPeR.",
                initial.free_mb, required_mb
            ),
        };
    }

    // Insufficient VRAM: automatically unload previously loaded models.
    match env.unload_lm_studio() {
        Ok(action) => actions.push(action),
        Err(reason) => actions.push(format!("LM Studio unload skipped: {reason}")),
    }
    for name in env.unload_ollama() {
        actions.push(format!(
            "Ollama eviction: '{name}' unloaded from VRAM (keep_alive=0)"
        ));
    }

    // Poll nvidia-smi until free VRAM covers the requirement or timeout.
    let mut final_snap = initial;
    let mut sufficient = false;
    for attempt in 0..RECLAIM_POLL_ATTEMPTS {
        if attempt > 0 {
            env.sleep_ms(RECLAIM_POLL_INTERVAL_MS);
        }
        if let VramProbe::Reading(snap) = env.query_vram() {
            final_snap = snap;
            sufficient = snap.free_mb >= required_mb;
        }
        if sufficient {
            break;
        }
    }

    let reclaimed_mb = final_snap.free_mb as i64 - initial.free_mb as i64;
    let message = if sufficient {
        format!(
            "VRAM reclaimed for coPPeR: {} MiB free >= {} MiB required after unloading previous models.",
            final_snap.free_mb, required_mb
        )
    } else {
        format!(
            "Insufficient VRAM for coPPeR: only {} MiB free after unloading previous models ({} MiB required). coPPeR inference refused until GPU memory is freed.",
            final_snap.free_mb, required_mb
        )
    };

    VramGuardReport {
        initial_free_mb: initial.free_mb,
        final_free_mb: final_snap.free_mb,
        total_mb: final_snap.total_mb,
        required_mb,
        unloaded_actions: actions,
        reclaimed_mb,
        sufficient,
        message,
    }
}

/// Convenience wrapper around [`SystemVramEnv`].
pub fn ensure_vram_for_copper(required_mb: u64) -> VramGuardReport {
    ensure_vram_for_copper_with_env(&SystemVramEnv, required_mb)
}

/* ------------------------------------------------------------------ */
/* Tests — MockVramEnv only; LM Studio / Ollama / GPU are never touched */
/* ------------------------------------------------------------------ */

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::VecDeque;

    /// Deterministic in-memory VRAM environment: scripted snapshots plus
    /// recorded unload calls and sleeps. Exercises every guard branch
    /// without touching LM Studio, Ollama or the real GPU.
    struct MockVramEnv {
        probes: RefCell<VecDeque<VramProbe>>,
        lms_available: bool,
        lms_calls: RefCell<Vec<String>>,
        ollama_models: RefCell<Vec<String>>,
        sleeps: RefCell<Vec<u64>>,
    }

    impl MockVramEnv {
        fn new(snapshots: Vec<Option<VramSnapshot>>) -> Self {
            Self::with_probes(
                snapshots
                    .into_iter()
                    .map(|snapshot| match snapshot {
                        Some(snap) => VramProbe::Reading(snap),
                        None => VramProbe::NoTool,
                    })
                    .collect(),
            )
        }

        fn with_probes(probes: Vec<VramProbe>) -> Self {
            Self {
                probes: RefCell::new(probes.into()),
                lms_available: true,
                lms_calls: RefCell::new(Vec::new()),
                ollama_models: RefCell::new(vec!["qwen3:32b".to_string()]),
                sleeps: RefCell::new(Vec::new()),
            }
        }

        fn without_lms(mut self) -> Self {
            self.lms_available = false;
            self
        }

        fn with_ollama_models(mut self, models: &[&str]) -> Self {
            self.ollama_models = RefCell::new(models.iter().map(|m| m.to_string()).collect());
            self
        }
    }

    impl VramEnv for MockVramEnv {
        fn query_vram(&self) -> VramProbe {
            self.probes
                .borrow_mut()
                .pop_front()
                .unwrap_or(VramProbe::NoTool)
        }

        fn unload_lm_studio(&self) -> Result<String, String> {
            if !self.lms_available {
                return Err("lms CLI not found on PATH".to_string());
            }
            self.lms_calls
                .borrow_mut()
                .push("lms unload --all".to_string());
            Ok("Executed `lms unload --all` — LM Studio models unloaded from VRAM".to_string())
        }

        fn unload_ollama(&self) -> Vec<String> {
            self.ollama_models.borrow().clone()
        }

        fn sleep_ms(&self, ms: u64) {
            self.sleeps.borrow_mut().push(ms);
        }
    }

    fn snap(free: u64) -> VramSnapshot {
        VramSnapshot {
            total_mb: 12_227,
            used_mb: 12_227 - free,
            free_mb: free,
        }
    }

    #[test]
    fn sufficient_initial_vram_skips_unload() {
        let env = MockVramEnv::new(vec![Some(snap(8_000))]);
        let report = ensure_vram_for_copper_with_env(&env, 3_200);
        assert!(report.sufficient);
        assert!(report.unloaded_actions.is_empty());
        assert_eq!(report.reclaimed_mb, 0);
        assert_eq!(report.initial_free_mb, 8_000);
        assert_eq!(report.final_free_mb, 8_000);
        assert_eq!(report.required_mb, 3_200);
        assert!(env.lms_calls.borrow().is_empty());
        assert!(report.message.contains("sufficient"));
    }

    #[test]
    fn low_vram_triggers_lms_unload_and_ollama_eviction_then_succeeds() {
        let env = MockVramEnv::new(vec![Some(snap(1_200)), Some(snap(9_000))])
            .with_ollama_models(&["qwen3:32b", "llama3:8b"]);
        let report = ensure_vram_for_copper_with_env(&env, 3_200);
        assert!(report.sufficient);
        assert_eq!(report.initial_free_mb, 1_200);
        assert_eq!(report.final_free_mb, 9_000);
        assert_eq!(report.reclaimed_mb, 7_800);
        // Exactly one `lms unload --all` execution.
        assert_eq!(env.lms_calls.borrow().as_slice(), ["lms unload --all"]);
        // Both the LM Studio action and every Ollama eviction are recorded.
        assert!(report
            .unloaded_actions
            .iter()
            .any(|a| a.contains("lms unload --all")));
        assert!(report
            .unloaded_actions
            .iter()
            .any(|a| a.contains("qwen3:32b") && a.contains("keep_alive=0")));
        assert!(report
            .unloaded_actions
            .iter()
            .any(|a| a.contains("llama3:8b")));
        // Reclaimed on the first poll — no sleep was needed.
        assert!(env.sleeps.borrow().is_empty());
        assert!(report.message.contains("reclaimed"));
    }

    #[test]
    fn persistent_low_vram_returns_insufficient_after_polling() {
        let env = MockVramEnv::new(vec![
            Some(snap(500)), // initial reading
            Some(snap(600)), // poll 1
            Some(snap(700)), // poll 2
                             // polls 3..=10 return None (script exhausted)
        ]);
        let report = ensure_vram_for_copper_with_env(&env, 3_200);
        assert!(!report.sufficient);
        assert!(report.message.contains("refused"));
        assert_eq!(report.final_free_mb, 700);
        assert_eq!(report.reclaimed_mb, 200);
        // Unload was still attempted exactly once.
        assert_eq!(env.lms_calls.borrow().len(), 1);
        // 10 polls with 9 inter-poll sleeps (never sleeps after the last).
        assert_eq!(env.sleeps.borrow().len(), 9);
        assert!(env.sleeps.borrow().iter().all(|ms| *ms == 1000));
    }

    #[test]
    fn cpu_only_fallback_when_nvidia_smi_missing() {
        let env = MockVramEnv::new(vec![None]);
        let report = ensure_vram_for_copper_with_env(&env, 3_200);
        assert!(report.sufficient);
        assert!(report.message.contains("CPU-only"));
        assert!(report.unloaded_actions.is_empty());
        assert_eq!(report.total_mb, 0);
    }

    #[test]
    fn driver_error_refuses_inference_instead_of_cpu_fallback() {
        let env = MockVramEnv::with_probes(vec![VramProbe::DriverError(
            "NVML driver/library version mismatch".to_string(),
        )]);
        let report = ensure_vram_for_copper_with_env(&env, 3_200);
        assert!(!report.sufficient);
        assert!(report.message.contains("driver error"));
        assert!(!report.message.contains("CPU-only"));
        assert!(report.unloaded_actions.is_empty());
    }

    #[test]
    fn missing_lms_cli_is_recorded_as_skipped_action() {
        let env = MockVramEnv::new(vec![Some(snap(100)), Some(snap(9_000))]).without_lms();
        let report = ensure_vram_for_copper_with_env(&env, 3_200);
        assert!(report.sufficient);
        assert!(report
            .unloaded_actions
            .iter()
            .any(|a| a.contains("skipped") && a.contains("lms CLI not found")));
        // Ollama eviction still runs even when the lms CLI is missing.
        assert!(report
            .unloaded_actions
            .iter()
            .any(|a| a.contains("qwen3:32b")));
    }

    #[test]
    fn custom_required_mb_is_respected() {
        let env = MockVramEnv::new(vec![Some(snap(4_000)), Some(snap(11_000))]);
        // 4_000 MiB free is NOT enough for an 8_000 MiB requirement.
        let report = ensure_vram_for_copper_with_env(&env, 8_000);
        assert!(report.sufficient);
        assert_eq!(report.required_mb, 8_000);
        assert_eq!(env.lms_calls.borrow().len(), 1);
    }

    #[test]
    fn nvidia_smi_timeout_and_multi_gpu_parsing() {
        // Every GPU row is summed instead of using only GPU 0.
        let parsed = parse_nvidia_smi_output("12227, 2227, 10000\n24576, 576, 24000\n").unwrap();
        assert_eq!(parsed.total_mb, 36_803);
        assert_eq!(parsed.used_mb, 2_803);
        assert_eq!(parsed.free_mb, 34_000);
        assert!(parse_nvidia_smi_output("").is_none());
        assert!(parse_nvidia_smi_output("12227, 2227\n").is_none());
        assert!(parse_nvidia_smi_output("12227, 2227, 10000\nbad\n").is_none());

        // A hung nvidia-smi-like command is killed after the timeout.
        let mut cmd = if cfg!(target_os = "windows") {
            let mut c = Command::new(crate::backend_runtime::system_tool("ping.exe"));
            c.args(["-n", "6", "127.0.0.1"]);
            c
        } else {
            let mut c = Command::new("sleep");
            c.arg("5");
            c
        };
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
        let started = Instant::now();
        let outcome = output_with_timeout(cmd, Duration::from_millis(200)).unwrap();
        assert!(outcome.is_none(), "slow command should time out");
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn ollama_client_blocks_redirect_and_bounds_body() {
        use std::io::Write as _;
        use std::net::TcpListener;
        use std::thread;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let payload = format!("{{\"pad\":\"{}\"}}", "a".repeat(4096));
            let responses = [
                "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:9/redirected\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                ),
            ];
            for response in responses {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                stream.write_all(response.as_bytes()).unwrap();
                let _ = stream.flush();
            }
        });

        let client = ollama_http_client().unwrap();
        // Redirects are returned to the caller and never followed.
        let redirect = client.get(format!("http://{addr}/api/ps")).send().unwrap();
        assert_eq!(redirect.status().as_u16(), 302);
        assert_eq!(redirect.url().path(), "/api/ps");

        // Oversized bodies are rejected by the capped reader.
        let big = client.get(format!("http://{addr}/api/ps")).send().unwrap();
        assert!(big.status().is_success());
        assert!(read_json_body_capped(big, 64).is_none());
        server.join().unwrap();
    }
}
