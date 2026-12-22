/**
 * coPPeR Desktop root layout: top bar (active model pill, backend status +
 * start button, Models toggle, download popover), document sidebar, and the
 * chat-to-edit workspace. Coordinates `set_overlay_hidden` whenever a
 * modal/drawer opens so the WebView2 overlay never bleeds over native UI.
 */
import { useCallback, useEffect, useState } from "react";
import type {
  ApplyOutcome,
  BaseModelStatus,
  BackendStatus,
  ChatMessage,
  ChatTurn,
  InstalledModel,
  ProtocolInspectResult,
  ProposedEditDiff,
  SetActiveModelOutcome,
  UploadedDocument,
  VramGuardReport,
} from "./types/copper";
import { invokeCmd, onEvent, pickBackendExecutable } from "./lib/tauriClient";
import BaseModelGateModal from "./components/BaseModelGateModal";
import ModelsDrawer from "./components/ModelsDrawer";
import DocumentSidebar from "./components/DocumentSidebar";
import ChatEditWorkspace from "./components/ChatEditWorkspace";
import CopperLogo from "./components/CopperLogo";

let idCounter = 0;
function nextId(prefix: string): string {
  idCounter += 1;
  return `${prefix}-${Date.now()}-${idCounter}`;
}

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result ?? "");
      const comma = result.indexOf(",");
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

export default function App() {
  const [baseStatus, setBaseStatus] = useState<BaseModelStatus | null>(null);
  const [models, setModels] = useState<InstalledModel[]>([]);
  const [documents, setDocuments] = useState<UploadedDocument[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [backend, setBackend] = useState<BackendStatus | null>(null);
  const [showModels, setShowModels] = useState(false);
  const [showDownloads, setShowDownloads] = useState(false);
  const [installingBase, setInstallingBase] = useState(false);
  const [baseError, setBaseError] = useState<string | null>(null);
  const [chatBusy, setChatBusy] = useState(false);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [probing, setProbing] = useState(false);
  const [startingBackend, setStartingBackend] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [vramReport, setVramReport] = useState<VramGuardReport | null>(null);
  const [reclaiming, setReclaiming] = useState(false);
  const [installingEngine, setInstallingEngine] = useState(false);
  const [configuringEngine, setConfiguringEngine] = useState(false);

  const activeModel = models.find((m) => m.is_active) ?? null;
  const baseInstalled = baseStatus?.installed === true;
  const gateOpen = baseStatus !== null && !baseInstalled;

  /* `set_overlay_hidden` coordination: hide the WebView2 overlay whenever a
     modal/drawer is open so native popups (file dialogs, installers) render
     cleanly on top. */
  const syncOverlay = useCallback((overlayHidden: boolean) => {
    void invokeCmd("set_overlay_hidden", { hidden: overlayHidden }).catch(
      () => {
        /* preview mode: command not available */
      },
    );
  }, []);

  useEffect(() => {
    syncOverlay(gateOpen || showModels || showDownloads);
  }, [gateOpen, showModels, showDownloads, syncOverlay]);

  const refreshBaseStatus = useCallback(async () => {
    const status = await invokeCmd<BaseModelStatus>("get_base_model_status");
    setBaseStatus(status);
    return status;
  }, []);

  const refreshModels = useCallback(async () => {
    const list = await invokeCmd<InstalledModel[]>("list_available_models");
    setModels(list);
    return list;
  }, []);

  const refreshDocuments = useCallback(async () => {
    const list = await invokeCmd<UploadedDocument[]>("list_documents");
    setDocuments(list);
  }, []);

  const refreshBackend = useCallback(async () => {
    const status = await invokeCmd<BackendStatus>("get_backend_status");
    setBackend(status);
    return status;
  }, []);

  /* Live VRAM status: the Rust guard emits `copper://vram-updated` whenever
     it verifies/reclaims VRAM for coPPeR (model switch, chat, manual). */
  useEffect(() => {
    const unlistenPromise = onEvent<VramGuardReport>(
      "copper://vram-updated",
      (payload) => {
        setVramReport(payload);
        if (!payload.sufficient) {
          setNotice(`coPPeR VRAM guard: ${payload.message}`);
        }
      },
    );
    return () => {
      void unlistenPromise.then((fn) => fn());
    };
  }, []);

  useEffect(() => {
    void (async () => {
      await refreshBaseStatus();
      await refreshModels();
      await refreshDocuments();
      await refreshBackend();
      // Seed the header VRAM pill with the initial guard reading.
      try {
        const report = await invokeCmd<VramGuardReport>(
          "check_and_reclaim_vram_for_copper",
          {},
        );
        setVramReport(report);
      } catch {
        /* VRAM telemetry unavailable in this environment */
      }
    })().catch(() => setNotice("Failed to initialize desktop state."));
  }, [refreshBaseStatus, refreshModels, refreshDocuments, refreshBackend]);

  /* ---------------- base model gate ---------------- */

  const installBase = async (
    sourcePath: string | null,
    url?: string,
    customUnverified = false,
  ) => {
    setInstallingBase(true);
    setBaseError(null);
    try {
      await invokeCmd("install_copper_base", {
        sourcePath: sourcePath ?? null,
        url: url ?? null,
        customUnverified,
      });
      await refreshBaseStatus();
      await refreshModels();
    } catch (err) {
      const message = `Base model install failed: ${String(err)}`;
      setBaseError(message);
      setNotice(message);
    } finally {
      setInstallingBase(false);
    }
  };

  /* Explicit user confirmation for the coPPeR model found on disk. The
     backend checks it against the frozen official SHA-256 allowlist and
     never downloads or enrolls arbitrary local GGUFs as the official base. */
  const confirmDetectedBase = async () => {
    setInstallingBase(true);
    setBaseError(null);
    try {
      await invokeCmd("auto_setup_copper_base");
      await refreshBaseStatus();
      await refreshModels();
    } catch (err) {
      const message = `Base model install failed: ${String(err)}`;
      setBaseError(message);
      setNotice(message);
    } finally {
      setInstallingBase(false);
    }
  };

  /* ---------------- models ---------------- */

  const setActive = async (id: string) => {
    try {
      const outcome = await invokeCmd<SetActiveModelOutcome>("set_active_model", {
        modelId: id,
      });
      if (outcome.vram_report) setVramReport(outcome.vram_report);
    } catch (err) {
      setNotice(String(err));
    }
    await refreshModels();
  };

  const reclaimVram = async () => {
    setReclaiming(true);
    try {
      const report = await invokeCmd<VramGuardReport>(
        "check_and_reclaim_vram_for_copper",
        {},
      );
      setVramReport(report);
      setNotice(report.message);
    } catch (err) {
      setNotice(`VRAM check failed: ${String(err)}`);
    } finally {
      setReclaiming(false);
    }
  };

  const deleteModel = async (id: string) => {
    try {
      await invokeCmd("delete_model", { modelId: id });
      await refreshModels();
    } catch (err) {
      setNotice(String(err));
    }
  };

  const probeModels = async () => {
    setProbing(true);
    try {
      await refreshModels();
    } finally {
      setProbing(false);
    }
  };

  const storeKey = async (id: string, key: string) => {
    try {
      await invokeCmd("store_model_api_key", { modelId: id, key });
      setNotice("API key stored in the OS keychain.");
    } catch (err) {
      setNotice(String(err));
    }
  };

  /* ---------------- backend ---------------- */

  const startBackend = async () => {
    setStartingBackend(true);
    try {
      const detail = await invokeCmd<string>("start_local_backend");
      setNotice(detail);
      await refreshBackend();
    } catch (err) {
      setNotice(`Backend start failed: ${String(err)}`);
    } finally {
      setStartingBackend(false);
    }
  };

  /* Public-ready setup: one-click llama.cpp runtime installer + custom
     engine/Python picker, both surfaced directly in the offline banner. */
  const autoInstallEngine = async () => {
    setInstallingEngine(true);
    try {
      const outcome = await invokeCmd<{ detail: string }>(
        "install_local_inference_runtime",
      );
      setNotice(
        outcome?.detail ?? "Local llama-server inference engine installed.",
      );
      await refreshBackend();
    } catch (err) {
      setNotice(`Engine auto-install failed: ${String(err)}`);
    } finally {
      setInstallingEngine(false);
    }
  };

  const selectEngineExecutable = async () => {
    setConfiguringEngine(true);
    try {
      const picked = await pickBackendExecutable();
      if (picked.error) {
        setNotice(picked.error);
        return;
      }
      if (!picked.path) return;
      const outcome = await invokeCmd<{ detail: string }>(
        "configure_backend_executable",
        { path: picked.path },
      );
      setNotice(outcome?.detail ?? `Backend configured: ${picked.path}`);
      await refreshBackend();
    } catch (err) {
      setNotice(`Engine configuration failed: ${String(err)}`);
    } finally {
      setConfiguringEngine(false);
    }
  };

  /* ---------------- documents ---------------- */

  const uploadFiles = async (files: File[]) => {
    setUploadBusy(true);
    try {
      for (const file of files) {
        const bytesBase64 = await fileToBase64(file);
        await invokeCmd("upload_document", {
          fileName: file.name,
          bytesBase64,
        });
      }
      await refreshDocuments();
    } catch (err) {
      setNotice(`Upload failed: ${String(err)}`);
    } finally {
      setUploadBusy(false);
    }
  };

  const deleteDocument = async (id: string) => {
    try {
      await invokeCmd("delete_document", { docId: id });
      setSelectedDocIds((ids) => ids.filter((d) => d !== id));
      await refreshDocuments();
    } catch (err) {
      setNotice(String(err));
    }
  };

  const inspectDocument = async (id: string) => {
    try {
      const result = await invokeCmd<ProtocolInspectResult>("inspect_document", {
        docId: id,
      });
      setNotice(
        `${result.file_name}: ${result.message} (rule: ${result.rule}, sections: ${result.sections.length})`,
      );
    } catch (err) {
      setNotice(String(err));
    }
  };

  const toggleSelect = (id: string) => {
    setSelectedDocIds((ids) =>
      ids.includes(id) ? ids.filter((d) => d !== id) : [...ids, id],
    );
  };

  /* ---------------- chat-to-edit ---------------- */

  const pushMessage = (msg: ChatMessage) => {
    setMessages((prev) => [...prev, msg]);
  };

  const sendChat = async (text: string) => {
    pushMessage({
      id: nextId("msg"),
      role: "user",
      text,
      snippets: [],
      proposed_edit: null,
      created_at: new Date().toISOString(),
    });
    setChatBusy(true);
    try {
      const turn = await invokeCmd<ChatTurn>("chat_and_prepare_edit", {
        message: text,
        docIds: selectedDocIds,
      });
      if (turn.vram_report) setVramReport(turn.vram_report);
      pushMessage({
        id: nextId("msg"),
        role: "bot",
        text: turn.answer,
        snippets: turn.snippets,
        proposed_edit: turn.proposed_edit,
        created_at: new Date().toISOString(),
      });
    } catch (err) {
      pushMessage({
        id: nextId("msg"),
        role: "bot",
        text: `Chat failed: ${String(err)}`,
        snippets: [],
        proposed_edit: null,
        created_at: new Date().toISOString(),
      });
    } finally {
      setChatBusy(false);
    }
  };

  const applyEdit = async (edit: ProposedEditDiff) => {
    try {
      const outcome = await invokeCmd<ApplyOutcome>("confirm_apply_edit", {
        docId: edit.doc_id,
        oldText: edit.old_text,
        newText: edit.new_text,
      });
      setMessages((prev) =>
        prev.map((msg) =>
          msg.proposed_edit?.edit_id === edit.edit_id
            ? {
                ...msg,
                proposed_edit: {
                  ...edit,
                  status: outcome.ok ? "applied" : "blocked",
                  backup_path: outcome.backup_path,
                  message: outcome.message,
                },
              }
            : msg,
        ),
      );
      if (outcome.ok) await refreshDocuments();
    } catch (err) {
      setMessages((prev) =>
        prev.map((msg) =>
          msg.proposed_edit?.edit_id === edit.edit_id
            ? {
                ...msg,
                proposed_edit: {
                  ...edit,
                  status: "blocked",
                  message: String(err),
                },
              }
            : msg,
        ),
      );
    }
  };

  const rejectEdit = (edit: ProposedEditDiff) => {
    setMessages((prev) =>
      prev.map((msg) =>
        msg.proposed_edit?.edit_id === edit.edit_id
          ? {
              ...msg,
              proposed_edit: {
                ...edit,
                status: "rejected",
                message: "Rejected by user — no file was modified.",
              },
            }
          : msg,
      ),
    );
  };

  /* ---------------- render ---------------- */

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center gap-3 border-b border-neutral-800 bg-neutral-900/80 px-4 py-2.5">
        <CopperLogo size={28} />
        <h1 className="text-base font-black tracking-tight">
          co<span className="text-copper-400">PP</span>eR{" "}
          <span className="text-xs font-normal text-neutral-500">Desktop</span>
        </h1>

        <button
          type="button"
          onClick={() => setShowModels(true)}
          className="flex items-center gap-1.5 rounded-full border border-neutral-700 px-3 py-1 text-xs transition hover:border-copper-500"
          title="Open Models section"
        >
          <span
            className={`h-2 w-2 rounded-full ${activeModel ? "bg-emerald-400" : "bg-neutral-600"}`}
          />
          <span className="max-w-[180px] truncate font-semibold">
            {activeModel ? activeModel.name : "No active model"}
          </span>
        </button>

        <div className="ml-auto flex items-center gap-2">
          {vramReport && (
            <span
              className={`flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                vramReport.sufficient
                  ? "bg-emerald-900/40 text-emerald-300"
                  : "bg-red-900/40 text-red-300"
              }`}
              title={vramReport.message}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${vramReport.sufficient ? "bg-emerald-400" : "bg-red-400"}`}
              />
              Free VRAM {vramReport.final_free_mb} MiB / {vramReport.total_mb} MiB
            </span>
          )}
          <button
            type="button"
            disabled={reclaiming}
            onClick={() => void reclaimVram()}
            className="rounded-full border border-neutral-700 px-3 py-1 text-[11px] font-semibold text-neutral-300 transition hover:border-copper-500 hover:text-copper-300 disabled:opacity-50"
            title="Verify VRAM for coPPeR and unload previous LM Studio / Ollama models when insufficient"
          >
            {reclaiming ? "Reclaiming…" : "Reclaim VRAM"}
          </button>
          {backend && (
            <span
              className={`flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                backend.llm_online
                  ? "bg-emerald-900/40 text-emerald-300"
                  : backend.protocol_online
                    ? "bg-amber-900/40 text-amber-300"
                    : "bg-neutral-800 text-neutral-400"
              }`}
              title={backend.detail}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  backend.llm_online
                    ? "bg-emerald-400"
                    : backend.protocol_online
                      ? "bg-amber-400"
                      : "bg-neutral-500"
                }`}
              />
              {backend.llm_online
                ? backend.protocol_online
                  ? "coPPeR Chat + Protocol Online"
                  : `coPPeR Chat Engine Online :${backend.llm_port ?? backend.port}`
                : backend.protocol_online
                  ? "Protocol :8000 Online · Install Chat Engine"
                  : `coPPeR backend :${backend.port} offline`}
            </span>
          )}
          {backend && !backend.llm_online && (
            <button
              type="button"
              disabled={startingBackend}
              onClick={startBackend}
              className="rounded-full bg-copper-600 px-3 py-1 text-[11px] font-semibold text-white transition hover:bg-copper-500 disabled:opacity-50"
            >
              {startingBackend ? "Starting…" : "Start Local coPPeR Backend"}
            </button>
          )}
          <div className="relative">
            <button
              type="button"
              onClick={() => setShowDownloads((v) => !v)}
              className="rounded-full border border-neutral-700 px-3 py-1 text-[11px] text-neutral-300 transition hover:border-copper-500"
            >
              Downloads
            </button>
            {showDownloads && (
              <div className="absolute right-0 top-9 z-30 w-72 rounded-lg border border-neutral-700 bg-neutral-900 p-3 text-xs shadow-xl">
                <p className="mb-1 font-semibold">Model downloads</p>
                <p className="text-neutral-400">
                  Base model imports/downloads report progress through the
                  setup gate. No pending downloads.
                </p>
              </div>
            )}
          </div>
        </div>
      </header>

      {backend && !backend.online && !backend.engine_installed && (
        <div className="flex flex-wrap items-center gap-2 border-b border-neutral-800 bg-neutral-900 px-4 py-2 text-xs">
          <span className="text-neutral-300">
            {backend.guidance ||
              "No local inference engine found on this PC."}
          </span>
          <button
            type="button"
            disabled={installingEngine || configuringEngine}
            onClick={() => void autoInstallEngine()}
            className="rounded-full bg-copper-600 px-3 py-1 text-[11px] font-semibold text-white transition hover:bg-copper-500 disabled:opacity-50"
            title="Download the official llama.cpp release and start the local GGUF inference engine"
          >
            {installingEngine ? "Installing engine…" : "Auto-Install Local Engine"}
          </button>
          <button
            type="button"
            disabled={installingEngine || configuringEngine}
            onClick={() => void selectEngineExecutable()}
            className="rounded-full border border-neutral-600 px-3 py-1 text-[11px] font-semibold text-neutral-200 transition hover:border-copper-500 disabled:opacity-50"
            title="Choose an existing llama-server or Python executable"
          >
            {configuringEngine ? "Configuring…" : "Select Engine / Python..."}
          </button>
        </div>
      )}

      {backend && backend.protocol_online && !backend.llm_online && (
        <div className="flex flex-wrap items-center gap-2 border-b border-neutral-800 bg-neutral-900 px-4 py-2 text-xs">
          <span className="text-neutral-300">
            {backend.guidance ||
              "Document Protocol server (:8000) is online, but the GGUF chat engine (llama-server) is not started/installed yet."}
          </span>
          {backend.needs_llm_engine ? (
            <>
              <button
                type="button"
                disabled={installingEngine || configuringEngine}
                onClick={() => void autoInstallEngine()}
                className="rounded-full bg-copper-600 px-3 py-1 text-[11px] font-semibold text-white transition hover:bg-copper-500 disabled:opacity-50"
                title="Download the official llama.cpp release and start the coPPeR GGUF chat engine"
              >
                {installingEngine ? "Installing engine…" : "Install & Start Chat Engine"}
              </button>
              <button
                type="button"
                disabled={installingEngine || configuringEngine}
                onClick={() => void selectEngineExecutable()}
                className="rounded-full border border-neutral-600 px-3 py-1 text-[11px] font-semibold text-neutral-200 transition hover:border-copper-500 disabled:opacity-50"
                title="Choose an existing llama-server or Python executable"
              >
                {configuringEngine ? "Configuring…" : "Select Engine / Python..."}
              </button>
            </>
          ) : (
            <button
              type="button"
              disabled={startingBackend}
              onClick={startBackend}
              className="rounded-full bg-copper-600 px-3 py-1 text-[11px] font-semibold text-white transition hover:bg-copper-500 disabled:opacity-50"
              title="Start the installed GGUF chat engine on :8001 beside the protocol server"
            >
              {startingBackend ? "Starting…" : "Start Chat Engine"}
            </button>
          )}
        </div>
      )}

      {notice && (
        <div className="flex items-center justify-between gap-3 border-b border-neutral-800 bg-copper-900/30 px-4 py-1.5 text-xs text-copper-200">
          <span className="truncate">{notice}</span>
          <button
            type="button"
            onClick={() => setNotice(null)}
            className="shrink-0 text-copper-300 hover:text-white"
          >
            ✕
          </button>
        </div>
      )}

      <main className="flex min-h-0 flex-1">
        <DocumentSidebar
          documents={documents}
          selectedDocIds={selectedDocIds}
          busy={uploadBusy}
          onUpload={(files) => void uploadFiles(files)}
          onDelete={(id) => void deleteDocument(id)}
          onInspect={(id) => void inspectDocument(id)}
          onToggleSelect={toggleSelect}
        />
        <ChatEditWorkspace
          messages={messages}
          activeModelName={activeModel?.name ?? "coPPeR base"}
          busy={chatBusy}
          selectedDocCount={selectedDocIds.length}
          vramReport={vramReport}
          onSend={(text) => void sendChat(text)}
          onApplyEdit={(edit) => void applyEdit(edit)}
          onRejectEdit={rejectEdit}
        />
      </main>

      <ModelsDrawer
        open={showModels}
        models={models}
        probing={probing}
        vramReport={vramReport}
        onClose={() => setShowModels(false)}
        onSetActive={(id) => void setActive(id)}
        onDelete={(id) => void deleteModel(id)}
        onProbe={() => void probeModels()}
        onStoreKey={(id, key) => void storeKey(id, key)}
      />

      {gateOpen && (
        <BaseModelGateModal
          status={baseStatus}
          busy={installingBase}
          onConfirmDetected={() => void confirmDetectedBase()}
          onInstallLocal={(p, custom) =>
            void installBase(p, undefined, custom === true)
          }
          onInstallFromUrl={(u) => void installBase(null, u)}
          error={baseError}
        />
      )}
    </div>
  );
}