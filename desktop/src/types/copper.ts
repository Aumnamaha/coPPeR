/** Shared types for the coPPeR Desktop frontend. Mirrors the Rust IPC payloads. */

export type ModelSource =
  | "copper_base"
  | "copper_pytorch"
  | "local_gguf"
  | "lm_studio"
  | "ollama"
  | "copper_server"
  | "custom_endpoint";

export interface InstalledModel {
  id: string;
  name: string;
  source: ModelSource;
  /** Filesystem path for local GGUF models, null for remote endpoints. */
  path: string | null;
  /** OpenAI-compatible endpoint URL for server-backed models. */
  endpoint: string | null;
  quantization: string | null;
  size_bytes: number | null;
  /** First 16 hex chars of the SHA-256 digest, when available. */
  sha256_prefix: string | null;
  is_compulsory_base: boolean;
  is_active: boolean;
  /** True when the model was discovered at runtime (endpoint probe / directory scan). */
  discovered: boolean;
  /** True when the endpoint answered a probe successfully. */
  reachable: boolean;
}

export interface BaseModelStatus {
  installed: boolean;
  verified: boolean;
  /** Path of the installed compulsory base model, when installed. */
  path: string | null;
  /** Auto-detected GGUF in the repo `exports/` folder, when present. */
  auto_detected: string | null;
  quantization: string | null;
  size_bytes: number | null;
  sha256_prefix: string | null;
  message: string;
}

export type RuleStatus = "editable" | "binary_protected";

export interface UploadedDocument {
  id: string;
  file_name: string;
  file_type: string;
  size_bytes: number;
  chunk_count: number;
  rule_status: RuleStatus;
  stored_path: string;
  created_at: string;
  extraction_note: string;
}

export interface RetrievedSnippet {
  doc_id: string;
  file_name: string;
  chunk_idx: number;
  score: number;
  text: string;
}

export type ProposedEditStatus = "proposed" | "applied" | "rejected" | "blocked";

export interface ProposedEditDiff {
  edit_id: string;
  doc_id: string;
  file_name: string;
  old_text: string;
  new_text: string;
  /** Dated backup created before applying, e.g. `report_backup_2026-12-20.md`. */
  backup_path: string | null;
  status: ProposedEditStatus;
  message: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "bot";
  text: string;
  snippets: RetrievedSnippet[];
  proposed_edit: ProposedEditDiff | null;
  created_at: string;
}

export interface ProtocolInspectResult {
  file_name: string;
  editable: boolean;
  rule: string;
  sections: string[];
  message: string;
}

export interface DownloadProgress {
  url: string;
  phase: "downloading" | "validating" | "hashing" | "installing" | "done" | "error";
  received_bytes: number;
  total_bytes: number | null;
  percent: number;
  message: string;
}

export interface BackendStatus {
  online: boolean;
  port: number;
  /** Document Protocol server (Python FastAPI) answering on :8000. */
  protocol_online: boolean;
  /** OpenAI-compatible LLM chat runtime answering on :8001 or :8000. */
  llm_online: boolean;
  /** Port serving the LLM chat runtime, when llm_online. */
  llm_port: number | null;
  /** True when no GGUF chat engine exists on this machine (1-click install). */
  needs_llm_engine: boolean;
  base_url: string;
  detail: string;
  /** True when a local inference engine exists (llama-server or Python env). */
  engine_installed: boolean;
  /** Clean public-setup guidance when offline (zero internal dev paths). */
  guidance: string;
}

export interface ApplyOutcome {
  ok: boolean;
  file_name: string;
  backup_path: string | null;
  verified: boolean;
  message: string;
  applied_via: "python_backend" | "rust_fallback";
}

export interface ChatTurn {
  answer: string;
  snippets: RetrievedSnippet[];
  proposed_edit: ProposedEditDiff | null;
  model_used: string;
  /** VRAM guard report when the active model is coPPeR (null otherwise). */
  vram_report: VramGuardReport | null;
}

/* ------------------------------------------------------------------ */
/* VRAM guard (automatic verification + model unload for coPPeR)       */
/* ------------------------------------------------------------------ */

export interface VramSnapshot {
  total_mb: number;
  used_mb: number;
  free_mb: number;
}

export interface VramGuardReport {
  initial_free_mb: number;
  final_free_mb: number;
  total_mb: number;
  required_mb: number;
  /** Human-readable record of every unload action taken (or skipped). */
  unloaded_actions: string[];
  /** `final_free_mb - initial_free_mb` (signed). */
  reclaimed_mb: number;
  /** True when free VRAM covers `required_mb` (or no GPU was detected). */
  sufficient: boolean;
  message: string;
}

/** Payload of `set_active_model`: carries the VRAM report for coPPeR. */
export interface SetActiveModelOutcome {
  vram_report: VramGuardReport | null;
}