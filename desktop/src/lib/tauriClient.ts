/**
 * Typed wrappers around the Tauri v2 IPC primitives with a clean
 * browser-preview fallback so `npm run dev` works outside the shell.
 */
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { open as openNativeDialog } from "@tauri-apps/plugin-dialog";
import type {
  ApplyOutcome,
  BackendStatus,
  BaseModelStatus,
  ChatTurn,
  DownloadProgress,
  InstalledModel,
  ProtocolInspectResult,
  RetrievedSnippet,
  SetActiveModelOutcome,
  UploadedDocument,
  VramGuardReport,
} from "../types/copper";

declare global {
  interface Window {
    __TAURI_INTERNALS__?: unknown;
  }
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function invokeCmd<T>(
  cmd: string,
  args: Record<string, unknown> = {},
): Promise<T> {
  if (!isTauriRuntime()) {
    return mockInvoke<T>(cmd, args);
  }
  return invoke<T>(cmd, args);
}

export interface PickModelFileResult {
  /** Selected absolute path, or null when the user cancelled. */
  path: string | null;
  /** Human-readable error when the picker itself failed (null on success/cancel). */
  error: string | null;
}

/**
 * Opens the native OS file picker filtered to coPPeR model weights via
 * `@tauri-apps/plugin-dialog`. Outside the Tauri shell (browser preview)
 * it reports a clean error instead of throwing.
 */
export async function pickModelFile(): Promise<PickModelFileResult> {
  if (!isTauriRuntime()) {
    return {
      path: null,
      error: "The native file picker is only available in the installed desktop app.",
    };
  }
  try {
    const selected = await openNativeDialog({
      title: "Choose coPPeR Model File",
      multiple: false,
      directory: false,
      filters: [
        {
          name: "coPPeR Model Weights",
          extensions: ["gguf", "safetensors"],
        },
      ],
    });
    if (selected === null) {
      return { path: null, error: null };
    }
    return {
      path: typeof selected === "string" ? selected : String(selected),
      error: null,
    };
  } catch (err) {
    return { path: null, error: `Could not open the file picker: ${String(err)}` };
  }
}

/**
 * Opens the native OS file picker for a local inference engine executable
 * (`llama-server[.exe]`) or a Python interpreter (`python.exe`). Used by
 * the public-setup banner via `configure_backend_executable`.
 */
export async function pickBackendExecutable(): Promise<PickModelFileResult> {
  if (!isTauriRuntime()) {
    return {
      path: null,
      error: "The native file picker is only available in the installed desktop app.",
    };
  }
  try {
    const selected = await openNativeDialog({
      title: "Select Inference Engine (llama-server) or Python",
      multiple: false,
      directory: false,
      filters: [
        {
          name: "Inference Engine / Python",
          extensions: ["exe"],
        },
      ],
    });
    if (selected === null) {
      return { path: null, error: null };
    }
    return {
      path: typeof selected === "string" ? selected : String(selected),
      error: null,
    };
  } catch (err) {
    return { path: null, error: `Could not open the file picker: ${String(err)}` };
  }
}

export async function onEvent<T>(
  event: string,
  handler: (payload: T) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {
      /* browser preview: nothing to unsubscribe */
    };
  }
  return listen<T>(event, (e) => handler(e.payload));
}

/* ------------------------------------------------------------------ */
/* Browser-preview fallback (no Tauri shell): deterministic stub data. */
/* ------------------------------------------------------------------ */

const PREVIEW_BASE_MODEL: BaseModelStatus = {
  installed: true,
  verified: true,
  path: "preview://copper-1b-q8_0.gguf",
  auto_detected: null,
  quantization: "Q8_0",
  size_bytes: 1_352_589_184,
  sha256_prefix: "preview0000000",
  message: "Browser preview mode: compulsory coPPeR base model simulated.",
};

const PREVIEW_MODELS: InstalledModel[] = [
  {
    id: "copper-1b-base",
    name: "coPPeR-1B (compulsory base)",
    source: "copper_base",
    path: "preview://copper-1b-q8_0.gguf",
    endpoint: null,
    quantization: "Q8_0",
    size_bytes: 1_352_589_184,
    sha256_prefix: "preview0000000",
    is_compulsory_base: true,
    is_active: true,
    discovered: false,
    reachable: true,
  },
];

function mockInvoke<T>(cmd: string, _args: Record<string, unknown>): Promise<T> {
  const answer = (value: unknown): Promise<T> =>
    Promise.resolve(value as T);

  switch (cmd) {
    case "get_base_model_status":
      return answer(PREVIEW_BASE_MODEL);
    case "list_available_models":
      return answer(PREVIEW_MODELS);
    case "get_backend_status":
      return answer({
        online: false,
        port: 8000,
        base_url: "http://127.0.0.1:8000",
        detail: "Browser preview: local coPPeR backend not reachable.",
        engine_installed: false,
        guidance:
          "Browser preview: no inference engine. In the installed app you can auto-install the local llama-server engine or select an existing executable.",
        protocol_online: false,
        llm_online: false,
        llm_port: null,
        needs_llm_engine: true,
      } satisfies BackendStatus);
    case "list_documents":
      return answer([] as UploadedDocument[]);
    case "search_documents":
      return answer([] as RetrievedSnippet[]);
    case "inspect_document":
      return answer({
        file_name: "preview.md",
        editable: true,
        rule: "rule-1-text-document",
        sections: ["# Preview"],
        message: "Browser preview: document inspection simulated.",
      } satisfies ProtocolInspectResult);
    case "chat_and_prepare_edit":
      return answer({
        answer:
          "Browser preview mode: the Rust backend is not running, so no live " +
          "model or RAG retrieval is available. Launch the Tauri shell to chat " +
          "with the coPPeR base model.",
        snippets: [],
        proposed_edit: null,
        model_used: "preview",
        vram_report: null,
      } satisfies ChatTurn);
    case "confirm_apply_edit":
      return answer({
        ok: false,
        file_name: "preview.md",
        backup_path: null,
        verified: false,
        message: "Browser preview: edits require the Rust backend.",
        applied_via: "rust_fallback",
      } satisfies ApplyOutcome);
    case "check_and_reclaim_vram_for_copper":
      return answer({
        initial_free_mb: 0,
        final_free_mb: 0,
        total_mb: 0,
        required_mb: 3200,
        unloaded_actions: [],
        reclaimed_mb: 0,
        sufficient: true,
        message:
          "Browser preview: no NVIDIA GPU telemetry; coPPeR would run CPU-only.",
      } satisfies VramGuardReport);
    case "set_active_model":
      return answer({ vram_report: null } satisfies SetActiveModelOutcome);
    case "install_copper_base":
    case "auto_setup_copper_base":
    case "start_local_backend":
    case "install_local_inference_runtime":
    case "configure_backend_executable":
    case "delete_model":
    case "upload_document":
    case "delete_document":
    case "set_overlay_hidden":
    case "store_model_api_key":
      return answer(null);
    default:
      return Promise.reject(new Error(`[preview] unmocked command: ${cmd}`));
  }
}

export type { DownloadProgress };