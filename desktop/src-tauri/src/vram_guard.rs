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

use std::process::Command;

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

/// One `nvidia-smi` VRAM reading (all values in MiB).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct VramSnapshot {
    pub total_mb: u64,
    pub used_mb: u64,
    pub free_mb: u64,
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
    /// Queries GPU VRAM via `nvidia-smi`. `None` means no NVIDIA GPU /
    /// `nvidia-smi` is unavailable (CPU-only fallback).
    fn query_vram(&self) -> Option<VramSnapshot>;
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

impl VramEnv for SystemVramEnv {
    fn query_vram(&self) -> Option<VramSnapshot> {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ]);
        Self::hide_console(&mut cmd);
        let output = cmd.output().ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let line = text.lines().next()?;
        let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
        if parts.len() < 3 {
            return None;
        }
        Some(VramSnapshot {
            total_mb: parts[0].parse().ok()?,
            used_mb: parts[1].parse().ok()?,
            free_mb: parts[2].parse().ok()?,
        })
    }

    fn unload_lm_studio(&self) -> Result<String, String> {
        let mut cmd = Command::new("lms");
        cmd.args(["unload", "--all"]);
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
        let Ok(client) = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_millis(2000))
            .build()
        else {
            return Vec::new();
        };
        // Probe /api/ps for the models currently loaded in Ollama VRAM.
        let Ok(resp) = client.get(OLLAMA_PS_URL).send() else {
            return Vec::new();
        };
        let Ok(json) = resp.json::<serde_json::Value>() else {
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
    let Some(initial) = env.query_vram() else {
        // CPU-only fallback: no NVIDIA GPU / nvidia-smi available.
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
        if let Some(snap) = env.query_vram() {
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
        snapshots: RefCell<VecDeque<Option<VramSnapshot>>>,
        lms_available: bool,
        lms_calls: RefCell<Vec<String>>,
        ollama_models: RefCell<Vec<String>>,
        sleeps: RefCell<Vec<u64>>,
    }

    impl MockVramEnv {
        fn new(snapshots: Vec<Option<VramSnapshot>>) -> Self {
            Self {
                snapshots: RefCell::new(snapshots.into()),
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
        fn query_vram(&self) -> Option<VramSnapshot> {
            self.snapshots.borrow_mut().pop_front().flatten()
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
}
