/**
 * Non-dismissible compulsory coPPeR base model setup gate.
 * Blocks the workspace until the coPPeR base model is installed & verified.
 */
import { useEffect, useState } from "react";
import type { BaseModelStatus, DownloadProgress } from "../types/copper";
import { onEvent } from "../lib/tauriClient";
import CopperLogo from "./CopperLogo";

interface Props {
  status: BaseModelStatus | null;
  onInstallLocal: (sourcePath: string | null) => void;
  onInstallFromUrl: (url: string) => void;
  busy: boolean;
}

export default function BaseModelGateModal({
  status,
  onInstallLocal,
  onInstallFromUrl,
  busy,
}: Props) {
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [downloadUrl, setDownloadUrl] = useState("");

  useEffect(() => {
    const unlistenPromise = onEvent<DownloadProgress>(
      "copper://model-install-progress",
      (payload) => setProgress(payload),
    );
    return () => {
      void unlistenPromise.then((fn) => fn());
    };
  }, []);

  const detectedPath = status?.auto_detected ?? null;
  const pct = progress ? Math.round(progress.percent) : 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="base-gate-title"
    >
      <div className="w-full max-w-xl rounded-2xl border border-copper-700 bg-neutral-900 p-8 shadow-2xl">
        <div className="mb-2 flex items-center gap-3">
          <CopperLogo size={44} />
          <span className="rounded bg-copper-600 px-2 py-0.5 text-xs font-bold uppercase tracking-wider text-white">
            Compulsory Base Model
          </span>
        </div>
        <h1 id="base-gate-title" className="mb-2 text-2xl font-bold">
          coPPeR Base Model Setup Required
        </h1>
        <p className="mb-6 text-sm text-neutral-400">
          coPPeR Desktop requires the verified{" "}
          <span className="font-semibold text-copper-300">coPPeR</span> base
          model before the workspace can be used. This gate cannot be
          dismissed.
        </p>

        {status && !status.installed && (
          <div className="mb-4 rounded-lg border border-neutral-700 bg-neutral-800/60 p-4 text-sm">
            {detectedPath ? (
              <p className="mb-1 text-neutral-200">
                Auto-detected local GGUF:{" "}
                <span className="font-mono text-copper-300">{detectedPath}</span>
              </p>
            ) : (
              <p className="mb-1 text-neutral-400">
                No local coPPeR GGUF was auto-detected in the repository{" "}
                <span className="font-mono">exports/</span> folder.
              </p>
            )}
            <p className="text-neutral-500">{status.message}</p>
          </div>
        )}

        {busy && (
          <div className="mb-4">
            <div className="mb-1 flex justify-between text-xs text-neutral-400">
              <span>{progress?.message ?? "Installing…"}</span>
              <span>{progress ? `${pct}%` : ""}</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded bg-neutral-800">
              <div
                className="h-full rounded bg-copper-500 transition-all"
                style={{ width: `${progress ? Math.max(pct, 3) : 5}%` }}
              />
            </div>
          </div>
        )}

        <div className="flex flex-col gap-3">
          <button
            type="button"
            disabled={busy}
            onClick={() => onInstallLocal(detectedPath)}
            className="rounded-lg bg-copper-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-copper-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {detectedPath
              ? "One-Click Import Local coPPeR GGUF"
              : "Import coPPeR GGUF…"}
          </button>

          <div className="flex gap-2">
            <input
              type="url"
              value={downloadUrl}
              onChange={(e) => setDownloadUrl(e.target.value)}
              placeholder="https://…/copper-1b-q8_0.gguf (optional download URL)"
              className="w-full rounded-lg border border-neutral-700 bg-neutral-800 px-3 py-2 text-sm placeholder:text-neutral-500 focus:border-copper-500 focus:outline-none"
            />
            <button
              type="button"
              disabled={busy || downloadUrl.trim().length === 0}
              onClick={() => onInstallFromUrl(downloadUrl.trim())}
              className="shrink-0 rounded-lg border border-copper-600 px-4 py-2 text-sm font-semibold text-copper-300 transition hover:bg-copper-600/20 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Download
            </button>
          </div>
        </div>

        <p className="mt-4 text-xs text-neutral-500">
          The imported model is validated (GGUF v3 magic bytes + SHA-256) and
          stored with <span className="font-mono">is_compulsory_base = 1</span>;
          it can never be deleted from the Models section.
        </p>
      </div>
    </div>
  );
}