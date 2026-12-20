/** Shared types for the coPPeR Desktop frontend. Mirrors the Rust IPC payloads. */

export type ModelSource =
  | "copper_base"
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
  base_url: string;
  detail: string;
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
}