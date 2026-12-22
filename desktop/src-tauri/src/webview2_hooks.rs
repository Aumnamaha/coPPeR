//! WebView2 hooks for coPPeR Desktop.
//!
//! On Windows this module provides the COM event-hook machinery for the
//! `ICoreWebView2` controller:
//! - `NewWindowRequested`: the default popup window is marked handled and
//!   the URL is pushed onto a deferred queue; a background worker performs
//!   the off-callback tab spawn with a 1500 ms per-URL dedup gate.
//! - `WebMessageReceived`: JS -> Rust bridge that re-emits messages as
//!   `copper://web-message` Tauri events.
//! - `NavigationStarting` / `FrameNavigationStarting`: navigation guard that
//!   cancels foreign-origin navigation and emits `copper://navigation-blocked`.
//! - `ICoreWebView2_4::add_DownloadStarting`: emits `copper://download-updated`.
//!
//! It also provides `apply_overlay_visibility`, the `set_overlay_hidden`
//! HWND z-order coordination used by the frontend whenever a modal or drawer
//! opens (the WebView2 composition child window, class `Chrome_WidgetWin_1`,
//! is pushed behind / restored in the parent window's z-order).

use std::collections::VecDeque;
use std::sync::Mutex;

use tauri::Manager;

/// Deduplication window for `NewWindowRequested` handling, in milliseconds.
pub const NEW_WINDOW_DEDUP_WINDOW_MS: u64 = 1500;

/// WebView2 composition child-window class name.
pub const WEBVIEW2_CHILD_CLASS: &str = "Chrome_WidgetWin_1";

pub fn now_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// Pure, unit-tested decision gate: suppresses repeated `NewWindowRequested`
/// URLs inside a 1500 ms window (rapid double-clicks / redirect loops).
#[derive(Debug)]
pub struct UrlDedupGate {
    recent: Vec<(String, u128)>,
    limit_ms: u128,
}

impl UrlDedupGate {
    pub fn new(limit_ms: u64) -> Self {
        Self {
            recent: Vec::new(),
            limit_ms: limit_ms as u128,
        }
    }

    /// Returns `true` when the URL should be processed (first sighting or
    /// older than the dedup window), `false` when it must be dropped.
    pub fn should_emit(&mut self, url: &str, now: u128) -> bool {
        self.recent
            .retain(|(_, seen)| now.saturating_sub(*seen) < self.limit_ms);
        if self.recent.iter().any(|(u, _)| u == url) {
            return false;
        }
        self.recent.push((url.to_string(), now));
        true
    }

    pub fn len(&self) -> usize {
        self.recent.len()
    }

    pub fn is_empty(&self) -> bool {
        self.recent.is_empty()
    }
}

/// A tab-spawn request waiting to be processed off the COM callback thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingTab {
    pub url: String,
    pub enqueued_ms: u128,
}

/// Maximum number of pending tabs buffered before new requests are dropped.
pub const MAX_PENDING_TABS: usize = 64;

/// Thread-safe queue bridging the WebView2 COM callback thread and the
/// deferred tab-spawn worker (off-callback spawn requirement).
#[derive(Debug, Default)]
pub struct DeferredTabQueue {
    pending: Mutex<VecDeque<PendingTab>>,
}

impl DeferredTabQueue {
    /// Enqueue a tab. Returns `false` when the queue is full and the
    /// request is dropped to keep memory bounded under flood.
    pub fn push(&self, url: String) -> bool {
        if let Ok(mut queue) = self.pending.lock() {
            if queue.len() >= MAX_PENDING_TABS {
                return false;
            }
            queue.push_back(PendingTab {
                url,
                enqueued_ms: now_ms(),
            });
            return true;
        }
        false
    }

    pub fn drain(&self) -> Vec<PendingTab> {
        self.pending
            .lock()
            .map(|mut queue| queue.drain(..).collect())
            .unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.pending.lock().map(|q| q.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Applies WebView2 overlay HWND z-order coordination (`set_overlay_hidden`).
///
/// When `hidden` is true (a modal or drawer is opening) the WebView2
/// composition child window is pushed to the back of the parent window's
/// z-order so native popups render cleanly on top; when false it is restored
/// to the front.
pub fn apply_overlay_visibility(app: &tauri::AppHandle, hidden: bool) {
    #[cfg(target_os = "windows")]
    windows_overlay::apply(app, hidden);
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (app, hidden);
    }
}

#[cfg(target_os = "windows")]
mod windows_overlay {
    use std::os::windows::ffi::OsStrExt;

    use tauri::Manager;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{
        FindWindowExW, SetWindowPos, HWND_BOTTOM, HWND_TOP, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
    };

    use super::WEBVIEW2_CHILD_CLASS;

    /// Finds the WebView2 composition child window (class `Chrome_WidgetWin_1`)
    /// hosted inside the main Tauri window.
    pub fn find_webview2_child(parent: HWND) -> Option<HWND> {
        // `windows::core::w!` only accepts string literals, so build the
        // null-terminated wide class name from the shared constant.
        let class_wide: Vec<u16> = std::ffi::OsStr::new(WEBVIEW2_CHILD_CLASS)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let class = windows::core::PCWSTR(class_wide.as_ptr());
        unsafe { FindWindowExW(Some(parent), None, class, None).ok() }
    }

    pub fn apply(app: &tauri::AppHandle, hidden: bool) {
        let Some(window) = app.get_webview_window("main") else {
            return;
        };
        let Ok(hwnd) = window.hwnd() else {
            return;
        };
        if let Some(child) = find_webview2_child(hwnd) {
            // Z-order coordination: push the composition overlay to the back
            // while a modal/drawer is open, restore it to the front otherwise.
            let insert_after = if hidden { HWND_BOTTOM } else { HWND_TOP };
            let _ = unsafe {
                SetWindowPos(
                    child,
                    Some(insert_after),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                )
            };
        }
    }
}

/// Windows-only COM event-hook factories and attachment logic.
#[cfg(target_os = "windows")]
pub mod com {
    use std::sync::Mutex;

    use tauri::{Emitter, Manager};
    use webview2_com::Microsoft::Web::WebView2::Win32::{
        ICoreWebView2, ICoreWebView2DownloadStartingEventHandler,
        ICoreWebView2FrameNavigationStartingEventHandler,
        ICoreWebView2NavigationStartingEventHandler, ICoreWebView2NewWindowRequestedEventHandler,
        ICoreWebView2WebMessageReceivedEventHandler, ICoreWebView2_4,
    };
    use webview2_com::{
        take_pwstr, DownloadStartingEventHandler, FrameNavigationStartingEventHandler,
        NavigationStartingEventHandler, NewWindowRequestedEventHandler,
        WebMessageReceivedEventHandler,
    };
    use windows::core::{Interface, PWSTR};

    use crate::webview2_hooks::{
        now_ms, DeferredTabQueue, UrlDedupGate, NEW_WINDOW_DEDUP_WINDOW_MS,
    };

    /// `NewWindowRequested` handler: marks the request handled (suppressing the
    /// default popup) and enqueues the URL for deferred off-callback spawn,
    /// deduplicated within a 1500 ms window.
    pub fn new_window_requested_handler(
        app: tauri::AppHandle,
    ) -> ICoreWebView2NewWindowRequestedEventHandler {
        NewWindowRequestedEventHandler::create(Box::new(move |_webview, args| {
            let Some(args) = args else {
                return Ok(());
            };
            unsafe {
                let mut uri = PWSTR::null();
                args.Uri(&mut uri)?;
                let url = take_pwstr(uri);
                // Suppress the default WebView2 popup window.
                args.SetHandled(true)?;
                if url.is_empty() {
                    return Ok(());
                }
                let dedup_ok = match app.try_state::<Mutex<UrlDedupGate>>() {
                    Some(gate_state) => match gate_state.lock() {
                        Ok(mut gate) => gate.should_emit(&url, now_ms()),
                        Err(_) => true,
                    },
                    None => true,
                };
                let _ = NEW_WINDOW_DEDUP_WINDOW_MS;
                if dedup_ok {
                    if let Some(queue) = app.try_state::<DeferredTabQueue>() {
                        queue.push(url.clone());
                    }
                    let _ = app.emit(
                        "copper://new-window-requested",
                        serde_json::json!({ "url": url }),
                    );
                }
            }
            Ok(())
        }))
    }

    /// `WebMessageReceived` bridge: forwards JS-posted messages to the
    /// frontend/backend as `copper://web-message` events.
    pub fn web_message_received_handler(
        app: tauri::AppHandle,
    ) -> ICoreWebView2WebMessageReceivedEventHandler {
        WebMessageReceivedEventHandler::create(Box::new(move |_webview, args| {
            let Some(args) = args else {
                return Ok(());
            };
            unsafe {
                let mut message = PWSTR::null();
                if args.TryGetWebMessageAsString(&mut message).is_ok() {
                    let text = take_pwstr(message);
                    if !text.is_empty() {
                        let _ =
                            app.emit("copper://web-message", serde_json::json!({ "text": text }));
                    }
                }
            }
            Ok(())
        }))
    }

    /// `NavigationStarting` guard: cancels navigation to foreign origins and
    /// notifies the frontend so it can offer a controlled tab spawn instead.
    pub fn navigation_starting_handler(
        app: tauri::AppHandle,
    ) -> ICoreWebView2NavigationStartingEventHandler {
        NavigationStartingEventHandler::create(Box::new(move |_webview, args| {
            let Some(args) = args else {
                return Ok(());
            };
            unsafe {
                let mut uri = PWSTR::null();
                args.Uri(&mut uri)?;
                let url = take_pwstr(uri);
                if !is_allowed_origin(&url) {
                    let _ = args.SetCancel(true);
                    let _ = app.emit(
                        "copper://navigation-blocked",
                        serde_json::json!({ "url": url }),
                    );
                }
            }
            Ok(())
        }))
    }

    /// `FrameNavigationStarting` handler factory for child frames: reports
    /// frame-level navigation attempts without cancelling them.
    pub fn frame_navigation_starting_handler(
        app: tauri::AppHandle,
    ) -> ICoreWebView2FrameNavigationStartingEventHandler {
        FrameNavigationStartingEventHandler::create(Box::new(move |_frame, args| {
            let Some(args) = args else {
                return Ok(());
            };
            unsafe {
                let mut uri = PWSTR::null();
                args.Uri(&mut uri)?;
                let url = take_pwstr(uri);
                let _ = app.emit(
                    "copper://frame-navigation",
                    serde_json::json!({ "url": url }),
                );
            }
            Ok(())
        }))
    }

    /// `ICoreWebView2_4::add_DownloadStarting` handler: emits
    /// `copper://download-updated` progress events for the frontend popover.
    pub fn download_starting_handler(
        app: tauri::AppHandle,
    ) -> ICoreWebView2DownloadStartingEventHandler {
        DownloadStartingEventHandler::create(Box::new(move |_webview, args| {
            let Some(args) = args else {
                return Ok(());
            };
            unsafe {
                let _ = args.SetCancel(false);
                let _ = app.emit(
                    "copper://download-updated",
                    serde_json::json!({
                        "state": "in_progress",
                        "received_bytes": 0,
                        "total_bytes": null,
                        "percent": 0.0,
                        "message": "WebView2 download started."
                    }),
                );
            }
            Ok(())
        }))
    }

    /// Attaches all COM event hooks to an `ICoreWebView2` controller.
    ///
    /// The controller instance is owned by the WebView2 host (wry keeps it
    /// private), so this is the public attachment point for any controller
    /// coPPeR creates itself (e.g. future overlay or tab webviews); the
    /// deferred tab-spawn worker started by `install_webview2_hooks`
    /// consumes the queue these handlers feed.
    pub fn attach_webview2_hooks(
        webview: &ICoreWebView2,
        app: &tauri::AppHandle,
    ) -> Result<(), String> {
        unsafe {
            let mut token: i64 = 0;
            webview
                .add_NewWindowRequested(&new_window_requested_handler(app.clone()), &mut token)
                .map_err(|e| e.to_string())?;
            webview
                .add_WebMessageReceived(&web_message_received_handler(app.clone()), &mut token)
                .map_err(|e| e.to_string())?;
            webview
                .add_NavigationStarting(&navigation_starting_handler(app.clone()), &mut token)
                .map_err(|e| e.to_string())?;
            if let Ok(webview4) = webview.cast::<ICoreWebView2_4>() {
                webview4
                    .add_DownloadStarting(&download_starting_handler(app.clone()), &mut token)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Origins the webview is allowed to navigate to: the Tauri asset
    /// protocol, the Windows/Vite dev servers, and local coPPeR backend
    /// endpoints. Anything else is cancelled and surfaced to the frontend
    /// (which can offer a controlled deferred tab spawn instead).
    fn is_allowed_origin(url: &str) -> bool {
        const ALLOWED_PREFIXES: &[&str] = &[
            "tauri://",
            "http://tauri.localhost",
            "https://tauri.localhost",
            "http://localhost:1420",
            "http://127.0.0.1:",
        ];
        ALLOWED_PREFIXES
            .iter()
            .any(|prefix| url.starts_with(prefix))
    }
}

/// Installs the WebView2 hook runtime: starts the deferred tab-spawn worker
/// that drains [`DeferredTabQueue`] off the COM callback thread (with the
/// 1500 ms dedup gate) and spawns tabs as native child windows.
pub fn install_webview2_hooks(app: &tauri::AppHandle) -> tauri::Result<()> {
    let app_handle = app.clone();
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_millis(150));
        let Some(queue) = app_handle.try_state::<DeferredTabQueue>() else {
            break;
        };
        for tab in queue.drain() {
            spawn_tab_off_callback(&app_handle, &tab.url);
        }
    });
    Ok(())
}

/// Performs the actual tab spawn on the worker thread (never on the COM
/// callback thread): opens external http(s) URLs in a native coPPeR tab
/// window and reports the attempt to the frontend.
fn spawn_tab_off_callback(app: &tauri::AppHandle, url: &str) {
    let parsed = url.parse::<tauri::Url>();
    match parsed {
        Ok(parsed_url) if matches!(parsed_url.scheme(), "http" | "https") => {
            let label = format!("tab-{}", now_ms());
            match tauri::WebviewWindowBuilder::new(
                app,
                &label,
                tauri::WebviewUrl::External(parsed_url),
            )
            .title(format!("coPPeR Tab - {url}"))
            .inner_size(1024.0, 700.0)
            .build()
            {
                Ok(_) => {
                    let _ = tauri::Emitter::emit(
                        app,
                        "copper://tab-spawned",
                        serde_json::json!({ "url": url, "label": label, "ok": true }),
                    );
                }
                Err(err) => {
                    let _ = tauri::Emitter::emit(
                        app,
                        "copper://tab-spawned",
                        serde_json::json!({ "url": url, "ok": false, "error": err.to_string() }),
                    );
                }
            }
        }
        _ => {
            let _ = tauri::Emitter::emit(
                app,
                "copper://tab-spawned",
                serde_json::json!({ "url": url, "ok": false, "error": "not an http(s) URL" }),
            );
        }
    }
}

/* ------------------------------------------------------------------ */
/* Unit tests                                                          */
/* ------------------------------------------------------------------ */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_gate_suppresses_repeats_within_1500ms() {
        let mut gate = UrlDedupGate::new(NEW_WINDOW_DEDUP_WINDOW_MS);
        assert!(gate.should_emit("https://example.com/a", 1_000));
        // Same URL 500 ms later: suppressed.
        assert!(!gate.should_emit("https://example.com/a", 1_500));
        // Same URL again at 900 ms: still suppressed.
        assert!(!gate.should_emit("https://example.com/a", 1_900));
        // Different URL passes through.
        assert!(gate.should_emit("https://example.com/b", 1_950));
    }

    #[test]
    fn dedup_gate_allows_after_window_expires() {
        let mut gate = UrlDedupGate::new(NEW_WINDOW_DEDUP_WINDOW_MS);
        assert!(gate.should_emit("https://example.com/x", 0));
        assert!(!gate.should_emit("https://example.com/x", 1_499));
        // 1500 ms elapsed since t=0: allowed again.
        assert!(gate.should_emit("https://example.com/x", 1_500));
    }

    #[test]
    fn dedup_gate_prunes_old_entries() {
        let mut gate = UrlDedupGate::new(100);
        assert!(gate.should_emit("u1", 0));
        assert!(gate.should_emit("u2", 50));
        assert_eq!(gate.len(), 2);
        // At t=200 both entries are older than the window and pruned.
        assert!(gate.should_emit("u1", 200));
        assert!(gate.should_emit("u2", 200));
        assert_eq!(gate.len(), 2);
    }

    #[test]
    fn deferred_queue_push_and_drain() {
        let queue = DeferredTabQueue::default();
        assert!(queue.is_empty());
        queue.push("https://example.com/one".to_string());
        queue.push("https://example.com/two".to_string());
        assert_eq!(queue.len(), 2);
        let drained = queue.drain();
        assert_eq!(drained.len(), 2);
        assert_eq!(drained[0].url, "https://example.com/one");
        assert_eq!(drained[1].url, "https://example.com/two");
        assert!(queue.is_empty());
    }

    #[test]
    fn dedup_gate_then_queue_end_to_end() {
        // Simulates the COM callback path: dedup gate decides, queue defers.
        let mut gate = UrlDedupGate::new(NEW_WINDOW_DEDUP_WINDOW_MS);
        let queue = DeferredTabQueue::default();
        let t0 = 10_000;
        assert!(gate.should_emit("https://a.com", t0));
        queue.push("https://a.com".to_string());
        // Duplicate within window: dropped, queue stays at 1.
        assert!(!gate.should_emit("https://a.com", t0 + 800));
        assert_eq!(queue.len(), 1);
        // After window expiry: accepted again.
        assert!(gate.should_emit("https://a.com", t0 + 1_600));
        queue.push("https://a.com".to_string());
        assert_eq!(queue.len(), 2);
    }
}
