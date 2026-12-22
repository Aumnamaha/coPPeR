# coPPeR — Deterministic Document Review & Editing Protocol + Native Cross-Platform Desktop App

![CI](https://github.com/Aumnamaha/coPPeR/actions/workflows/ci.yml/badge.svg)
![Release](https://img.shields.io/github/v/release/Aumnamaha/coPPeR?label=release)
![Rust Tests](https://img.shields.io/badge/rust_tests-47_passed-black?logo=rust)
![Python Tests](https://img.shields.io/badge/python_tests-411_passed-blue?logo=python)
![License](https://img.shields.io/badge/license-All_Rights_Reserved-lightgrey)

**coPPeR** is a local-first document intelligence platform built around two pillars:

1. **coPPeR Core** — a from-scratch ~1B-parameter hybrid causal Transformer (2,103,670,272 total parameters, 1,029,928,448 GPU-active) plus a deterministic Python **Document Protocol engine** for structure-preserving document review, editing, extraction, and grounded Q&A. **411 passing Python tests.**
2. **coPPeR Desktop (`v0.1.3`)** — a native cross-platform desktop application (**Tauri v2 + Rust + React 18 + TypeScript + Tailwind CSS**) that bundles the Document Protocol engine with a one-click GGUF chat engine, an automatic GPU VRAM guard, and local SQLite FTS5 retrieval-augmented generation over your own documents. **47 passing Rust tests, 7 platform installers.**

Everything runs locally on `127.0.0.1` — no cloud dependency is required.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Download & Install coPPeR Desktop](#download--install-copper-desktop)
- [Repository Architecture & Directory Map](#repository-architecture--directory-map)
- [coPPeR Core — Custom Model & Python Protocol Engine](#copper-core--custom-model--python-protocol-engine)
- [Python API Reference](#python-api-reference)
- [Building & Testing from Source](#building--testing-from-source)
- [CI/CD & Release Pipeline](#cicd--release-pipeline)
- [Hardware & Environment](#hardware--environment)
- [License & Contributing](#license--contributing)

---

## Key Capabilities

### coPPeR Desktop (`v0.1.3`) — Native Cross-Platform GUI

- **Tauri v2 + Rust + React 18.3.1 + TypeScript 5.5 + Tailwind CSS 3.4** (Vite 5 build), with native WebView2 hooks on Windows (`desktop/src-tauri/src/webview2_hooks.rs`).
- **19 Tauri commands** covering model onboarding, backend lifecycle, VRAM reclamation, document upload/search/inspection, chat-to-edit proposals, and confirmed edit application (`desktop/src-tauri/src/lib.rs`).
- Chat-to-edit workspace with diff previews, document sidebar, model drawer, and logo/branding components (`desktop/src/components/`).

### Compulsory Verified coPPeR Base Model (Non-Dismissible Gate)

- First launch presents a **non-dismissible onboarding gate** (`is_compulsory_base = 1`) — the app is not usable until a verified coPPeR base model is installed.
- Accepts **`.gguf`** files (validated by the GGUF magic bytes and version-3 header check) and **`.safetensors` / `.pt` / `.pth`** checkpoints (safetensors header validation), each verified by **SHA-256**.
- Install via **1-click URL download** of a published model artifact or via the **native OS file picker** (`install_copper_base` in `desktop/src-tauri/src/model_registry.rs`).

### Automatic GPU VRAM Guard

- Before loading or running coPPeR, the app queries free VRAM via **`nvidia-smi`** and enforces a **3,200 MiB** required-free threshold (`DEFAULT_REQUIRED_MB = 3200` in `desktop/src-tauri/src/vram_guard.rs`).
- If insufficient VRAM is free, it **automatically reclaims memory** from other local runtimes:
  - **LM Studio**: `lms unload --all`
  - **Ollama**: lists loaded models via `/api/ps` and unloads them with `keep_alive: 0`
- If reclamation is impossible or no NVIDIA GPU exists, the app falls back cleanly to **CPU-only** inference.

### Dual-Port / Dual-Role Local Backend (`desktop/src-tauri/src/backend_runtime.rs`)

| Port | Role |
|---|---|
| **`:8000`** | **Document Protocol server** — the Python FastAPI app (`app.server:app` when present, otherwise `app.workspace_app:app`) when running with the repository; or a **standalone `llama-server`** on public end-user installations where no Python repo exists. |
| **`:8001`** | **Dedicated GGUF chat inference engine** — `llama-server` serving the OpenAI-compatible `/v1/chat/completions` API for live coPPeR-1B generation. |

- **Mode A — standalone GGUF engine**: `llama-server` / `llama-server.exe` is discovered at runtime (per-app `bin/` folder, folder next to the executable, or system `PATH`) and launched as `llama-server -m <model.gguf> --host 127.0.0.1 --port <port> -c 8192 -ngl 99` with `CREATE_NO_WINDOW` on Windows, then polled until `/health` and `/v1/models` respond.
- **Mode B — Python Document Protocol server**: a coPPeR repository and a Python interpreter able to `import uvicorn, fastapi, torch` are discovered at runtime (never compile-time); the server is spawned as `python -m uvicorn <app> --host 127.0.0.1 --port 8000`.
- **Zero-download chat fallback**: if `llama-server` is not installed but the discovered Python environment can `import llama_cpp.server`, the chat engine is started on `:8001` via `python -m llama_cpp.server --model <model.gguf> --host 127.0.0.1 --port 8001 --n_ctx 8192 --n_gpu_layers -1`.
- **Auto-installer** (`install_local_inference_runtime`): downloads the pinned `llama.cpp` `b7000` release for the user's OS/arch into the per-app `bin/` folder, extracts `llama-server`, and starts the chat engine — surfaced in the UI as **"Install & Start Chat Engine"**. It fails closed until the official SHA-256 digests are pinned; no silent unverified download occurs.
- **Custom executable picker** (`configure_backend_executable`): select any `llama-server` or `python.exe` via the native file dialog; the choice is persisted in the SQLite `app_settings` table.
- The status model distinguishes `protocol_online` (`:8000/health`) from `llm_online` (chat-completion endpoint), exposing a `needs_llm_engine` flag so the UI never pretends LLM chat is ready when it is not.

### Local SQLite FTS5 RAG + Deterministic 5-Rule Document Editing

- Uploaded documents are chunked and indexed with **SQLite FTS5** full-text search (`desktop/src-tauri/src/rag_protocol.rs`); chat answers are grounded in retrieved chunks.
- Ingestion supports **`.md`, `.txt`, `.json`, `.csv`, `.log`, `.docx`, `.xlsx`** (text extraction) and **`.pdf`** (stored for reference); **`.dwg` and `.rvt`** CAD/BIM binaries are deterministically **refused** for editing.
- Chat-to-edit proposes a diff; only **confirmed** edits are written, and every write creates an automatic dated backup (`<name>_backup_YYYY-MM-DD.ext`) before touching the original.

### coPPeR Core — Python Protocol Engine & Custom Model

- Deterministic **5-rule Document Protocol** (inspect → backup → structure-preserving edit → verify → optional mirror sync) with zero model dependency.
- Custom **coPPeR-1B** hybrid causal Transformer trained from scratch in PyTorch, with GGUF v3 F16/Q8_0 export for `llama.cpp` deployment.
- Complete data pipeline: synthetic document generation → teacher distillation → custom 32k BPE tokenizer → binary dataset packing → two-stage training → evaluation → export.

---

## Download & Install coPPeR Desktop

Grab the latest release for your platform from **[GitHub Releases](https://github.com/Aumnamaha/coPPeR/releases/latest)**:

| Platform | Artifact | Type |
|---|---|---|
| **Windows (x64)** | `coPPeR Desktop_0.1.3_x64-setup.exe` | NSIS installer |
| **Windows (x64)** | `coPPeR Desktop_0.1.3_x64_en-US.msi` | WiX MSI |
| **macOS (Apple Silicon)** | `coPPeR Desktop_0.1.3_aarch64.dmg` | Disk image |
| **macOS (Apple Silicon)** | `coPPeR Desktop_0.1.3_aarch64.app.tar.gz` | App archive (updater) |
| **Linux (x86_64)** | `coPPeR Desktop_0.1.3_amd64.deb` | Debian/Ubuntu package |
| **Linux (x86_64)** | `coPPeR Desktop-0.1.3-1.x86_64.rpm` | RPM package |
| **Linux (x86_64)** | `coPPeR Desktop_0.1.3_amd64.AppImage` | Portable AppImage |

> **macOS Gatekeeper**: the app is currently unsigned. If macOS blocks the first launch, clear the quarantine attribute after installing:
>
> ```
> xattr -cr "/Applications/coPPeR Desktop.app"
> ```

### Quick Start (3 Steps)

1. **Launch & install the coPPeR base model** — the compulsory onboarding gate walks you through downloading (1-click URL) or picking a local `.gguf` / `.safetensors` coPPeR checkpoint; it is verified by SHA-256 before use.
2. **Start the backend** — click **Start Local coPPeR Backend** (Document Protocol on `:8000`) and **Install & Start Chat Engine** (GGUF chat on `:8001`; auto-downloads `llama-server` or uses the zero-download `llama_cpp.server` fallback).
3. **Upload documents & chat/edit** — add `.md` / `.txt` / `.docx` / `.xlsx` / `.pdf` / `.json` / `.csv` files, chat with grounded answers, and apply confirmed edits with automatic dated backups.

---

## Repository Architecture & Directory Map

```
coPPeR/
├── .github/
│   └── workflows/
│       ├── ci.yml                   # 3-job CI (frontend, rust, python)
│       └── release.yml              # v* tag -> 7 cross-platform installers
├── AGENTS.md                        # Teacher-agent output schema rules
├── LICENSE                          # Personal All Rights Reserved (2026)
├── PROJECT.md                       # Detailed project planning & phase tracker
├── README.md                        # This file
├── Launch_coPPeR.bat                # One-click Windows launcher (server + workspace)
│
├── src/                             # Core model implementation (Python)
│   ├── __init__.py
│   ├── data_schemas.py              # TASK_TEMPLATES, EDITOR_TOOLS_SPEC, validation
│   ├── model.py                     # CopperConfig + CopperForCausalLM (hybrid params)
│   └── tokenizer_wrapper.py         # Custom BPE tokenizer wrapper (ChatML, SFT masking)
│
├── scripts/                         # Data, training, evaluation & export scripts
│   ├── __init__.py
│   ├── audit_training_pipeline.py   # Training pipeline audit
│   ├── augment_missing_skills.py    # SFT skill augmentation records
│   ├── build_windows_app.py         # PyInstaller Windows packaging
│   ├── distill_teacher.py           # Teacher distillation (Antigravity CLI)
│   ├── evaluate_copper.py           # Perplexity + task evaluation
│   ├── export_gguf.py               # GGUF v3 F16/Q8_0 exporter
│   ├── generate_protocol_sft.py     # Protocol-oriented SFT record generation
│   ├── generate_synthetic_docs.py   # Synthetic document generation
│   ├── pack_dataset.py              # Binary .bin dataset packing
│   ├── prepare_dataset.py           # One-command pipeline orchestrator
│   ├── run_full_training.ps1        # Full training driver (PowerShell)
│   ├── train_copper.py              # Two-stage trainer (pretrain + SFT)
│   ├── train_tokenizer.py           # Domain BPE tokenizer training (32k vocab)
│   └── verify_copper_1b.py          # Checkpoint verification
│
├── app/                             # Document Protocol engine + servers + workspace
│   ├── __init__.py
│   ├── agent_runner.py              # Parallel multi-agent document runner
│   ├── artifact_store.py            # Local notes/tables/checklist artifact store
│   ├── desktop_overlay.py           # tkinter floating bar (Ctrl+Alt+Space)
│   ├── document_protocol.py         # Deterministic 5-rule protocol engine
│   ├── editor_bridge.py             # Windows editor detection + clipboard bridge
│   ├── inference_server.py          # FastAPI server (127.0.0.1:8088)
│   ├── model_router.py              # Live hybrid model profile switcher
│   ├── workspace_app.py             # Workspace host app + protocol API (:8000 role)
│   └── workspace_ui/                # Workspace frontend (index.html, app.js, styles.css)
│
├── tests/                           # 411 passing Python tests
│   ├── __init__.py
│   ├── test_agent_runner.py
│   ├── test_artifacts.py
│   ├── test_data_pipeline.py
│   ├── test_desktop_and_docker.py
│   ├── test_document_protocol.py
│   ├── test_env_smoke.py
│   ├── test_eval_and_export.py
│   ├── test_model.py
│   ├── test_overlay_and_bridge.py
│   ├── test_phase12_router_and_packaging.py
│   ├── test_tokenizer_and_packing.py
│   ├── test_training_loop.py
│   └── test_workspace_ui.py
│
├── desktop/                         # coPPeR Desktop v0.1.3 (Tauri v2)
│   ├── index.html
│   ├── package.json                 # React 18.3.1, TypeScript 5.5, Tailwind 3.4, Vite 5
│   ├── postcss.config.js
│   ├── tailwind.config.js
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── public/
│   │   └── copper-logo.png
│   ├── src/
│   │   ├── App.tsx                  # Main UI: status bar, banners, actions
│   │   ├── main.tsx
│   │   ├── index.css
│   │   ├── components/
│   │   │   ├── BaseModelGateModal.tsx   # Compulsory base-model onboarding gate
│   │   │   ├── ChatEditWorkspace.tsx    # Chat + diff preview + edit confirmation
│   │   │   ├── CopperLogo.tsx
│   │   │   ├── DocumentSidebar.tsx      # Upload/list/search documents
│   │   │   └── ModelsDrawer.tsx         # Model registry management
│   │   ├── lib/
│   │   │   └── tauriClient.ts       # Typed Tauri command client
│   │   └── types/
│   │       └── copper.ts            # Shared TypeScript types
│   └── src-tauri/
│       ├── build.rs
│       ├── Cargo.toml               # Rust crate (version 0.1.3)
│       ├── Cargo.lock
│       ├── tauri.conf.json          # Tauri config (version 0.1.3)
│       ├── capabilities/
│       │   └── default.json
│       ├── icons/
│       └── src/
│           ├── backend_runtime.rs   # Dual-port :8000/:8001 backend lifecycle
│           ├── lib.rs               # 19 Tauri commands + app state
│           ├── main.rs
│           ├── model_registry.rs    # Base-model gate, GGUF/safetensors validation
│           ├── rag_protocol.rs      # SQLite FTS5 RAG + 5-rule edit protocol
│           ├── vram_guard.rs        # nvidia-smi VRAM guard + LM Studio/Ollama reclaim
│           └── webview2_hooks.rs    # Windows WebView2 environment hooks
│
├── docker/                          # Local Docker inference setup
│   ├── Dockerfile                   # python:3.12-slim FastAPI container
│   └── docker-compose.yml          # 127.0.0.1:8088 bind, read-only mounts
│
├── build/                           # (git-ignored) isolated .venv + build artifacts
├── checkpoints/                     # (git-ignored) training checkpoints
├── data/                            # (git-ignored) synthetic docs, tokenizer, packed data
└── exports/                         # (git-ignored) GGUF binaries, HF export, eval reports
```

### Git-Ignored Directories (never committed)

| Directory | Contents |
|---|---|
| `build/` | Isolated project `.venv`, pip caches, build artifacts |
| `data/` | Synthetic docs, distillation outputs, tokenizer JSON (`data/tokenizer/copper_tokenizer.json`), packed `.bin` files |
| `checkpoints/` | Trained checkpoints (e.g. `checkpoints/copper_1b_final/`), step snapshots |
| `exports/` | GGUF binaries, HuggingFace export dir, evaluation reports |
| `desktop/node_modules/`, `desktop/dist/`, `desktop/src-tauri/target/` | Frontend dependencies, frontend build output, Rust build output |

---

## coPPeR Core — Custom Model & Python Protocol Engine

### Architecture & Measured Specs

coPPeR is a **2,103,670,272-parameter hybrid** causal language model (`CopperForCausalLM`) implemented entirely from scratch in PyTorch — no Hugging Face `transformers` dependency. It follows the Llama/Mistral architectural family (RMSNorm pre-normalization, RoPE rotary embeddings, grouped-query attention, SwiGLU feed-forward), extended with a **1,073,741,824-parameter 2/3-gram n-gram embedding table offloaded to system RAM** and a multi-token-prediction (MTP) head. Only **1,029,928,448 parameters are GPU-active**, so the full hybrid runs on a 12 GB laptop GPU (measured inference peak: 2.39 GiB).

#### CopperConfig

| Parameter | Value |
|---|---|
| `vocab_size` | 32,768 (custom domain BPE) |
| `hidden_size` | 1,536 |
| `intermediate_size` | 5,632 (SwiGLU) |
| `num_hidden_layers` | 28 |
| `num_attention_heads` | 12 |
| `num_key_value_heads` | 4 (3:1 GQA ratio) |
| `max_position_embeddings` | 4,096 |
| `rope_theta` | 100,000.0 |
| `rms_norm_eps` | 1e-6 |
| `tie_word_embeddings` | False (untied) |
| Backbone parameters | 992,563,200 |

#### Hybrid Parameter Budget (measured)

| Component | Parameters | Residence |
|---|---|---|
| GQA/SwiGLU transformer backbone | 992,563,200 | GPU (active) |
| MTP t+2 head | 36,576,768 | GPU (active) |
| N-gram projection | 788,480 | GPU (active) |
| **GPU-active subtotal** | **1,029,928,448** | VRAM |
| 2/3-gram n-gram embedding table | 1,073,741,824 | System RAM (offloaded) |
| **Total** | **2,103,670,272** | — |

#### Training Metrics (measured)

**Stage 1 — Pre-training**
- Steps: 2,000 · Packed tokens: 9.67M
- Loss: 13.75 → 0.2281 · Validation perplexity: **1.3544**

**Stage 2 — SFT Distillation**
- Steps: 1,000 · Teacher-distilled records: 3,032
- Loss: 15.52 → 1.0477 · SFT eval loss: **0.9732**
- Tasks: `json_extraction`, `cursor_span_edit`, `editor_tool_call`, `grounded_qa_not_found`

**Inference (12 GB laptop GPU, measured CUDA probes)**
- Peak VRAM: 2,447.2 MB (~2.39 GiB) · Throughput: ~26–31 tok/s

#### Export Artifacts

| Artifact | Format | Size | Path |
|---|---|---|---|
| HuggingFace-compatible model | `.safetensors` + `config.json` + `tokenizer.json` | — | `exports/copper-1b-hf/` |
| GGUF v3 F16 | GGUF binary | 2.01 GB (2,008,548,128 B) | `exports/copper-1b-f16.gguf` |
| GGUF v3 Q8_0 | GGUF binary (quantized) | 1.16 GB (1,162,150,688 B) | `exports/copper-1b-q8_0.gguf` |
| Evaluation report | JSON | — | `exports/eval_report.json` |

### Data Pipeline & Training Runbook (Windows PowerShell)

Prerequisites: Python 3.12+ in a shared environment, an isolated project venv at `build\.venv`, and (for training) an NVIDIA GPU with CUDA.

```powershell
# Activate the isolated project venv
& "build\.venv\Scripts\Activate.ps1"

# Step A — one-command dataset pipeline:
# generate synthetic docs -> distill teacher labels -> train tokenizer -> pack .bin datasets
& "build\.venv\Scripts\python.exe" scripts/prepare_dataset.py --doc-count 300 --max-distill-docs 300

# Step B — two-stage training (Stage 1 pretrain + Stage 2 SFT) with VRAM preflight guard
& "build\.venv\Scripts\python.exe" scripts/train_copper.py --stage all --checkpoint-dir checkpoints

# Smoke test (tiny config, runs in seconds)
& "build\.venv\Scripts\python.exe" scripts/train_copper.py --smoke --checkpoint-dir checkpoints

# Step C — evaluation (perplexity + task probes -> JSON report)
& "build\.venv\Scripts\python.exe" scripts/evaluate_copper.py --checkpoint checkpoints/copper_1b_final

# Step D — GGUF v3 export (F16 or Q8_0) + HuggingFace-compatible directory
& "build\.venv\Scripts\python.exe" scripts/export_gguf.py --checkpoint checkpoints/copper_1b_final --quant q8_0
```

#### Key CLI Flags

| Script | Flags |
|---|---|
| `scripts/prepare_dataset.py` | `--doc-count`, `--max-distill-docs`, `--seq-len`, `--distill-workers`, `--skip-generate`, `--skip-distill` |
| `scripts/train_copper.py` | `--stage {all,pretrain,sft}`, `--packed-dir`, `--checkpoint-dir`, `--min-free-vram-gb`, `--pretrain-steps`, `--sft-steps`, `--batch-size`, `--grad-accum`, `--seq-len`, `--lr-pretrain`, `--lr-sft`, `--save-every`, `--resume`, `--smoke` |
| `scripts/evaluate_copper.py` | `--checkpoint`, `--packed-dir`, `--out-report`, `--seq-len` |
| `scripts/export_gguf.py` | `--checkpoint`, `--tokenizer`, `--out-dir`, `--quant {f16,q8_0}`, `--rope-permute` |

### Local Inference Server & Windows Overlay

```powershell
# FastAPI inference server (development) — binds 127.0.0.1:8088
& "build\.venv\Scripts\python.exe" -m uvicorn app.inference_server:app --host 127.0.0.1 --port 8088

# Or via Docker (strictly local 127.0.0.1:8088 bind, read-only mounts)
docker compose -f docker/docker-compose.yml up --build

# Windows screen-aware cursor overlay (Ctrl+Alt+Space hotkey)
& "build\.venv\Scripts\python.exe" app/desktop_overlay.py

# One-click launcher (uvicorn server + WebView2 workspace)
.\Launch_coPPeR.bat
```

**Overlay workflow**: highlight text in any document editor → press `Ctrl+Alt+Space` → type an edit instruction → **Generate Fix** (surgical span replacement proposal) → **Apply In-Place** (clipboard automation).

### Workspace Features (Phase 8–12)

- **SFT refinement & data recovery** — `<|unk|>` token suppression during decoding (`ban_token_ids`), SFT skill augmentation (`scripts/augment_missing_skills.py`), 7-skill SFT packing, checkpoint resume.
- **Native split-canvas workspace** — `app/workspace_app.py` hosts a native WebView2 window (no browser tab, no Node.js): assistant rail + document/diff canvas, dashed-square selection capture from any active window, numbered point-back citations, SSE token streaming on `/v1/chat/completions` and `/edit/stream`, global `Ctrl+Alt+Space` hotkey.
- **Structured artifacts & persistence** — `app/artifact_store.py` manages `.md` notes, interactive checklists (`- [ ]` / `- [x]`), inline-editable GFM tables, and DOCX export via `python-docx`.
- **Parallel multi-agent runner ("Send to Work")** — `app/agent_runner.py` runs 4 specialized sub-agents in parallel (Extractor, Table Builder, Proofreader, Artifact Packager) behind a human-in-the-loop approval gate (`approve_job()` / `reject_job()`), with live per-agent progress cards.
- **Live hybrid model switcher** — `app/model_router.py` profiles: `coPPeR-1B Local` (PyTorch CUDA/CPU, no remote egress), `coPPeR-1B GGUF / Arc A750` (llama-server at `http://127.0.0.1:8080/v1`), `Qwen-35B LAN` (LM Studio at `http://192.168.56.1:1234/v1` unless `allow_remote_egress=True` and the allowlist env vars are set), and `BYOK Cloud OpenAI-Compatible`; remote egress requires explicit `allow_remote_egress=True` plus allowlist environment variables.
- **Windows packaging** — `scripts/build_windows_app.py` (PyInstaller) and the `Launch_coPPeR.bat` one-click launcher.

### Deterministic 5-Rule Document Protocol (no model required)

Backed by `app/document_protocol.py` and served by both the inference server and the workspace host app:

1. **Read before editing** — full structural inspection first (headings, tables, sheets, formulas, page count, metadata).
2. **Always back up first** — dated backup (`<name>_backup_YYYY-MM-DD.ext`) before any write; never silently overwrite a backup.
3. **Preserve structure** — `.docx` styles/tables preserved; `.xlsx` formulas protected (`refused_formula_overwrite` unless `allow_formula_overwrite=true`); direct `.pdf` body edits refused when a source document exists; `.dwg`/`.rvt`/binary CAD formats never edited.
4. **Verify after saving** — re-open the file, confirm the change, and emit a changelog (backup filename, exact changes, verification status).
5. **Multi-location sync** — optional mirror copy with SHA-256 checksum verification.

### Deployment: Intel Arc A750 (8 GB VRAM)

1. Copy `exports/copper-1b-q8_0.gguf` to the target machine.
2. Install Python 3.12+ and run `pip install llama-cpp-python openai`.
3. Start llama-server: `python -m llama_cpp.server --model copper-1b-q8_0.gguf --host 127.0.0.1 --port 8080`.
4. Point the workspace at it and launch:
   ```powershell
   $env:COPPER_BACKEND = "llamacpp"
   $env:LLAMA_CPP_URL = "http://127.0.0.1:8080/v1"
   & "build\.venv\Scripts\python.exe" app/workspace_app.py
   ```
   Alternatively, generate the Arc A750 sync bundle via the `/api/models/arc-bundle` API, which emits a launch script plus a `manifest.json` with SHA-256 verification of the GGUF binary at runtime.

---

## Python API Reference

### Inference Server (`http://127.0.0.1:8088`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Status, backend mode, available backends |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat (supports `stream: true`) |
| `POST` | `/v1/edit-span` | Screen-aware document editing |
| `POST` | `/edit/stream` | SSE streaming edit generation |
| `GET` | `/workspace` | WebView2 workspace UI |
| `POST` | `/api/workspace/capture` | Capture highlighted selection from active window |
| `POST` | `/api/workspace/apply` | Apply text to active window via clipboard |

### Artifacts & Documents (`http://127.0.0.1:8088`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/artifacts` | List saved notes/tables/checklists |
| `GET` | `/api/artifacts/{slug}` | Load specific artifact |
| `POST` | `/api/artifacts` | Create/update artifact on local disk |
| `DELETE` | `/api/artifacts/{slug}` | Delete artifact |
| `POST` | `/api/artifacts/export-docx` | Export to `.docx` |

### Work Agents (`http://127.0.0.1:8088`)

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/work/jobs` | Launch parallel multi-agent job |
| `GET` | `/api/work/jobs` | List recent work jobs |
| `GET` | `/api/work/jobs/{job_id}` | Poll live per-agent progress |
| `POST` | `/api/work/jobs/{job_id}/approve` | Human-in-the-loop approval (persists artifact) |
| `POST` | `/api/work/jobs/{job_id}/reject` | Reject proposed edits (no disk write) |

### Model Switcher (`http://127.0.0.1:8088`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/models` | Return active profile + all configured profiles |
| `POST` | `/api/models/select` | Switch active model profile live |
| `POST` | `/api/models/arc-bundle` | Generate Intel Arc A750 deployment bundle |

### 5-Rule Document Protocol (deterministic — no model required)

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/protocol/inspect` | Rule 1 — inspect a document's full structure before any edit |
| `POST` | `/api/protocol/apply` | Rules 1–5 — inspect → dated backup → structure-preserving edit → post-save verification → optional mirror SHA-256 sync |

The same protocol endpoints are served by both the inference server (`app.inference_server`) and the workspace host app (`app.workspace_app`), backed by `app/document_protocol.py`.

```powershell
# Inspect before editing
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8088/api/protocol/inspect `
  -ContentType 'application/json' -Body '{"path": "docs/report.md"}'

# Apply payload schema for /api/protocol/apply:
#   {"path": "...", "edit_spec": {"operation": "replace", "find": "...", "replace": "..."},
#    "backup_dir": null, "mirror_dir": null, "allow_formula_overwrite": false}

# Launch the workspace host (also exposes the protocol endpoints)
& "build\.venv\Scripts\python.exe" app/workspace_app.py
```

### Key Technical Decisions & Fixes

| Issue | Resolution |
|---|---|
| Windows `UnicodeDecodeError` in subprocess (`cp1252` vs UTF-8) | `encoding="utf-8", errors="replace"` + `stdout=None` guard in distillation subprocess calls |
| Parallel worker crashes (no flush between threads) | `concurrent.futures.ThreadPoolExecutor`, thread-safe `Lock()`, per-record `.flush()` |
| CUDA device-side assert on token ID out-of-bounds | CPU bounds check before `.to(device)` raises clean `ValueError`; smoke mode uses `vocab_size=32768` |
| BFloat16 export failure (`TypeError: Got unsupported ScalarType`) | Cast all tensors via `.to(torch.float32).cpu().numpy()` before GGUF serialization |
| 64-bit ctypes pointer truncation (access violation) | Explicit `argtypes`/`restype` with `ctypes.c_void_p` for all Win32 API calls |
| Missing `import ctypes.wintypes` | Conditional import at module top of `app/editor_bridge.py` |
| Server-overlay endpoint mismatch | Overlay payload schema aligned with FastAPI route; actionable HTTP error messages surfaced |
| CI-built binaries baking runner paths | All backend executable discovery is runtime-only (per-app `bin/`, exe-adjacent, `PATH`, env vars) — no compile-time paths |

---

## Building & Testing from Source

### Python Core (coPPeR engine)

```powershell
# Full test suite — 411 passed, 3 skipped
& "build\.venv\Scripts\python.exe" -m pytest -q

# Lint + format check
& "build\.venv\Scripts\python.exe" -m ruff check .
& "build\.venv\Scripts\python.exe" -m black --check .
```

### coPPeR Desktop (`v0.1.3`)

```powershell
# Frontend: typecheck + build
cd desktop
npm ci
npx tsc --noEmit
npm run build

# Rust: format, lint (deny warnings), and tests — 47 passed
cargo fmt --manifest-path src-tauri/Cargo.toml --check
cargo clippy --manifest-path src-tauri/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path src-tauri/Cargo.toml

# Bundle native installers for the current platform
npm run tauri build
```

Output binaries land in `desktop/src-tauri/target/release/` and installers in `desktop/src-tauri/target/release/bundle/`.

### Linux System Dependencies (Tauri v2)

```bash
sudo apt-get update
sudo apt-get install -y \
  libwebkit2gtk-4.1-dev \
  libappindicator3-dev \
  librsvg2-dev \
  patchelf \
  libsecret-1-dev
```

---

## CI/CD & Release Pipeline

### Continuous Integration — `.github/workflows/ci.yml`

Runs on every push and pull request to `main` with three parallel jobs:

| Job | Runner | Checks |
|---|---|---|
| **Frontend typecheck & build (desktop)** | `ubuntu-latest` | Node 22, `npm ci`, `npx tsc --noEmit`, `npm run build` |
| **Rust fmt, clippy & tests (desktop)** | `ubuntu-latest` | Tauri Linux deps, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` |
| **Python lint & tests** | `ubuntu-latest` | Python 3.11, `ruff check .`, `black --check .`, `pytest` |

### Release Pipeline — `.github/workflows/release.yml`

Triggered by pushing a `v*` tag (or manually via `workflow_dispatch`). Builds all **7 native installers** across a 3-platform matrix using `tauri-apps/tauri-action`:

| Matrix entry | Target | Artifacts |
|---|---|---|
| `windows-latest` | Windows x64 | NSIS `*_x64-setup.exe` + WiX `*_x64_en-US.msi` |
| `macos-latest` | `aarch64-apple-darwin` | `*_aarch64.dmg` + `*_aarch64.app.tar.gz` |
| `ubuntu-22.04` | Linux x64 | `*_amd64.deb` + `*-1.x86_64.rpm` + `*_amd64.AppImage` |

The macOS app is unsigned; the release notes include the Gatekeeper `xattr -cr` workaround.

---

## Hardware & Environment

| Component | Specification |
|---|---|
| **Training machine** | ROG laptop — Intel Core Ultra 9, NVIDIA RTX 5070 Ti Laptop (12 GB VRAM), 32 GB RAM, Windows 11 |
| **Inference target** | Windows PC with Intel Arc A750 (8 GB VRAM) via `llama.cpp` GGUF v3 |
| **Python** | 3.12+ shared environment; isolated project venv at `build\.venv` (ruff, black, pytest, tokenizers, datasets, safetensors, accelerate) |
| **CUDA** | cu132 (CUDA 13.2), `TORCH_CUDA_ARCH_LIST=12.0` for Blackwell |
| **Shell** | Windows PowerShell 5.1 |
| **Desktop toolchain** | Rust stable (`x86_64-pc-windows-msvc`), Node.js 22, Tauri v2 CLI |

---

## Hardened Runtime Behavior

- **Localhost auth** — FastAPI routes require `X-coPPeR-Token`; `GET /health` is public and returns `{"status":"ok","app":"copper","version":"0.1.3"}`. The standalone `app/desktop_overlay.py` requires `COPPER_SESSION_TOKEN` to be set in its environment.
- **HTTP paste is default-off** — enable with `COPPER_ENABLE_HTTP_PASTE=1` plus a single-use nonce from `GET /api/workspace/apply-nonce`.
- **Workspace path confinement** — set `COPPER_WORKSPACE_DIR`; uploads/documents are capped at **25 MB** and **64 MiB** respectively; OOXML and magic-byte checks reject renamed `.dwg`/`.rvt`/PDF files; formula writes require confirmation and CSV/table content is neutralized.
- **Loopback-only model router endpoints** — remote endpoints need `allow_remote_egress=True` plus the allowlist environment variables.
- **Base model gate** — the compulsory coPPeR base model is verified by SHA-256. The `llama.cpp` `b7000` installer fails closed until official SHA-256 digests are pinned; use the explicit `custom_unverified` local GGUF import path for unverified weights.
- **Cloud BYOK** — disabled in this build; no OS keychain storage is active.

---

## License & Contributing

**Personal Software License — Copyright (c) 2026 Thirunagari Aum Namaha. All Rights Reserved.**

This software is the confidential property of Thirunagari Aum Namaha. Unauthorized copying, modification, distribution, or use of this software via any medium is strictly prohibited except for personal, private use by the copyright holder. This software is provided "AS IS", without warranty of any kind.

See [`LICENSE`](LICENSE) for full terms. This is a personal project: bug reports and usage questions via GitHub Issues are welcome; pull requests are not accepted at this time.

---

*Built by Thirunagari Aum Namaha — Final-year CSE/AIML Student. Personal use only.*