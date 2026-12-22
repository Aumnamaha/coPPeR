/**
 * Non-dismissible compulsory coPPeR base model setup gate.
 * Blocks the workspace until the coPPeR base model is installed & verified.
 * Public-ready copy: no internal repository paths are ever shown.
 */
import { useEffect, useState } from "react";
import type { BaseModelStatus, DownloadProgress } from "../types/copper";
import { onEvent, pickModelFile } from "../lib/tauriClient";
import CopperLogo from "./CopperLogo";

interface Props {
  status: BaseModelStatus | null;
  onConfirmDetected: () => void;
  onInstallLocal: (
    sourcePath: string | null,
    customUnverified?: boolean,
  ) => void;
  onInstallFromUrl: (url: string) => void;
  busy: boolean;
  error?: string | null;
}

const OFFICIAL_WEIGHTS_URL =
  "https://github.com/Aumnamaha/coPPeR/releases/latest/download/copper-1b-q8_0.gguf";

export default function BaseModelGateModal({
  status,
  onConfirmDetected,
  onInstallLocal,
  onInstallFromUrl,
  busy,
  error,
}: Props) {
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [downloadUrl, setDownloadUrl] = useState(OFFICIAL_WEIGHTS_URL);
  const [pickNotice, setPickNotice] = useState<string | null>(null);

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

  const chooseModelFile = async (customUnverified = false) => {
    const result = await pickModelFile();
    if (result.error) {
      setPickNotice(result.error);
      return;
    }
    if (result.path) {
      setPickNotice(null);
      onInstallLocal(result.path, customUnverified);
      return;
    }
    setPickNotice("No file selected — choose a coPPeR model file to continue.");
  };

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
            Base Model Setup
          </span>
        </div>
        <h1 id="base-gate-title" className="mb-2 text-2xl font-bold">
          Set Up coPPeR Base Model
        </h1>
        <p className="mb-6 text-sm text-neutral-400">
          Confirm a local coPPeR model file (.gguf or .safetensors) or download
          verified official coPPeR release weights to unlock the workspace.
          Nothing is downloaded or imported until you choose an action below.
        </p>

        {status && !status.installed && (
          <div className="mb-4 rounded-lg border border-neutral-700 bg-neutral-800/60 p-4 text-sm">
            {detectedPath ? (
              <div>
                <p className="mb-1 text-neutral-200">
                  A coPPeR model was found on this PC:
                </p>
                <p className="mb-2 break-all font-mono text-xs text-copper-300">
                  {detectedPath}
                </p>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onConfirmDetected()}
                    className="rounded-lg bg-copper-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-copper-500 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    Confirm &amp; Import Found Model
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onInstallLocal(detectedPath, true)}
                    className="rounded-lg border border-amber-600 px-3 py-1.5 text-xs font-semibold text-amber-200 transition hover:bg-amber-600/20 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    Import as Custom (Unverified)
                  </button>
                </div>
              </div>
            ) : (
              <p className="text-neutral-400">
                No coPPeR model file was found automatically — choose one below
                to continue.
              </p>
            )}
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

        {pickNotice && (
          <div
            className="mb-4 rounded-lg border border-amber-700 bg-amber-900/20 p-3 text-xs text-amber-200"
            role="alert"
          >
            {pickNotice}
          </div>
        )}

        {error && (
          <div
            className="mb-4 rounded-lg border border-red-700 bg-red-900/20 p-3 text-xs text-red-200"
            role="alert"
          >
            {error}
          </div>
        )}

        <div className="flex flex-col gap-4">
          <button
            type="button"
            disabled={busy}
            onClick={() => void chooseModelFile()}
            className="rounded-lg bg-copper-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-copper-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Choose Model File...
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void chooseModelFile(true)}
            className="rounded-lg border border-amber-600 px-4 py-2 text-xs font-semibold text-amber-200 transition hover:bg-amber-600/20 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Choose File as Custom (Unverified)...
          </button>
          <p className="text-xs text-neutral-500">
            custom_unverified import: registers a local file with is_compulsory_base
            = 0 and verified = false. It is not labeled as the official coPPeR
            base model.
          </p>

          <div>
            <p className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-neutral-400">
              Or download coPPeR weights from URL
            </p>
            <div className="flex gap-2">
              <input
                type="url"
                value={downloadUrl}
                onChange={(e) => setDownloadUrl(e.target.value)}
                placeholder={OFFICIAL_WEIGHTS_URL}
                className="w-full rounded-lg border border-neutral-700 bg-neutral-800 px-3 py-2 text-sm placeholder:text-neutral-500 focus:border-copper-500 focus:outline-none"
              />
              <button
                type="button"
                disabled={busy}
                onClick={() => {
                  setPickNotice(null);
                  onInstallFromUrl(
                    downloadUrl.trim() || OFFICIAL_WEIGHTS_URL,
                  );
                }}
                className="shrink-0 rounded-lg border border-copper-600 px-4 py-2 text-sm font-semibold text-copper-300 transition hover:bg-copper-600/20 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Download &amp; Verify
              </button>
            </div>
          </div>
        </div>

        <p className="mt-4 text-xs text-neutral-500">
          Official downloads and imports are validated (format header + SHA-256)
          and must match the frozen official allowlist. A verified base model is
          pinned as your protected coPPeR base model and cannot be deleted.
        </p>
      </div>
    </div>
  );
}