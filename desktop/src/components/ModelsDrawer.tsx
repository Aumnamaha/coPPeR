/**
 * Models drawer: pins the compulsory coPPeR base model at the top and lists
 * auto-discovered / user-installed local models with an active-model switcher.
 */
import { useState } from "react";
import type { InstalledModel, VramGuardReport } from "../types/copper";
import CopperLogo from "./CopperLogo";

interface Props {
  open: boolean;
  models: InstalledModel[];
  /** VRAM guard report from selecting coPPeR (null otherwise). */
  vramReport: VramGuardReport | null;
  onClose: () => void;
  onSetActive: (id: string) => void;
  onDelete: (id: string) => void;
  onProbe: () => void;
  onStoreKey: (id: string, key: string) => void;
  probing: boolean;
}

function SourceBadge({ model }: { model: InstalledModel }) {
  if (model.is_compulsory_base) {
    return (
      <span className="rounded bg-copper-600 px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-white">
        Base Model
      </span>
    );
  }
  const label: Record<string, string> = {
    copper_pytorch: "coPPeR PyTorch",
    local_gguf: "Local GGUF",
    lm_studio: "LM Studio",
    ollama: "Ollama",
    copper_server: "coPPeR Server",
    custom_endpoint: "Custom Endpoint",
  };
  return (
    <span className="rounded bg-neutral-700 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-neutral-300">
      {label[model.source] ?? model.source}
    </span>
  );
}

function formatSize(bytes: number | null): string {
  if (bytes === null) return "—";
  if (bytes >= 1 << 30) return `${(bytes / (1 << 30)).toFixed(2)} GB`;
  if (bytes >= 1 << 20) return `${(bytes / (1 << 20)).toFixed(1)} MB`;
  return `${(bytes / 1024).toFixed(0)} KB`;
}

function VramBanner({ report }: { report: VramGuardReport }) {
  const showBanner = report.unloaded_actions.length > 0 || !report.sufficient;
  if (!showBanner) return null;
  return (
    <div
      className={`rounded-lg border p-2.5 text-[11px] ${
        report.sufficient
          ? "border-emerald-700 bg-emerald-900/20 text-emerald-200"
          : "border-red-700 bg-red-900/20 text-red-200"
      }`}
      role="status"
    >
      <p className="font-bold">
        {report.sufficient
          ? "⚡ VRAM reclaimed for coPPeR"
          : "⚠ Insufficient VRAM — coPPeR inference refused"}
      </p>
      <p className="mt-0.5">{report.message}</p>
      {report.unloaded_actions.length > 0 && (
        <ul className="mt-1 list-inside list-disc space-y-0.5">
          {report.unloaded_actions.map((a, i) => (
            <li key={i} className="font-mono text-[10px]">
              {a}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function ModelsDrawer({
  open,
  models,
  vramReport,
  onClose,
  onSetActive,
  onDelete,
  onProbe,
  onStoreKey,
  probing,
}: Props) {
  const [keyDraft, setKeyDraft] = useState<Record<string, string>>({});

  if (!open) return null;

  const sorted = [...models].sort((a, b) => {
    if (a.is_compulsory_base !== b.is_compulsory_base) {
      return a.is_compulsory_base ? -1 : 1;
    }
    return a.name.localeCompare(b.name);
  });

  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-black/60" onClick={onClose}>
      <aside
        className="flex h-full w-full max-w-md flex-col border-l border-neutral-800 bg-neutral-900 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
        aria-label="Models section"
      >
        <header className="flex items-center justify-between border-b border-neutral-800 p-4">
          <h2 className="text-lg font-bold">Models</h2>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={probing}
              onClick={onProbe}
              className="rounded border border-neutral-700 px-2.5 py-1 text-xs text-neutral-300 transition hover:border-copper-500 hover:text-copper-300 disabled:opacity-50"
            >
              {probing ? "Probing…" : "Re-scan local models"}
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded px-2 py-1 text-sm text-neutral-400 hover:text-white"
            >
              ✕
            </button>
          </div>
        </header>

        <div className="flex-1 space-y-3 overflow-y-auto p-4">
          {vramReport && <VramBanner report={vramReport} />}
          {sorted.map((model) => (
            <article
              key={model.id}
              className={`rounded-xl border p-3 ${
                model.is_active
                  ? "border-copper-600 bg-copper-900/20"
                  : "border-neutral-800 bg-neutral-800/40"
              }`}
            >
              <div className="mb-1 flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  {model.is_compulsory_base && <CopperLogo size={22} />}
                  <SourceBadge model={model} />
                  <h3 className="truncate text-sm font-semibold">{model.name}</h3>
                </div>
                {model.is_active && (
                  <span className="shrink-0 text-xs font-bold text-copper-300">
                    ACTIVE
                  </span>
                )}
              </div>

              <dl className="mb-2 grid grid-cols-2 gap-x-3 gap-y-0.5 text-[11px] text-neutral-400">
                <div>
                  <dt className="inline text-neutral-500">Quant: </dt>
                  <dd className="inline font-mono">{model.quantization ?? "—"}</dd>
                </div>
                <div>
                  <dt className="inline text-neutral-500">Size: </dt>
                  <dd className="inline font-mono">{formatSize(model.size_bytes)}</dd>
                </div>
                <div className="col-span-2">
                  <dt className="inline text-neutral-500">SHA-256: </dt>
                  <dd className="inline font-mono">
                    {model.sha256_prefix ? `${model.sha256_prefix}…` : "—"}
                  </dd>
                </div>
                <div className="col-span-2 truncate">
                  <dt className="inline text-neutral-500">Path: </dt>
                  <dd className="inline truncate font-mono" title={model.path ?? model.endpoint ?? ""}>
                    {model.path ?? model.endpoint ?? "—"}
                  </dd>
                </div>
              </dl>

              <div className="flex items-center gap-2">
                {!model.is_active && (
                  <button
                    type="button"
                    onClick={() => onSetActive(model.id)}
                    className="rounded bg-copper-600 px-2.5 py-1 text-xs font-semibold text-white transition hover:bg-copper-500"
                  >
                    Set Active
                  </button>
                )}
                {model.endpoint && (
                  <input
                    type="password"
                    value={keyDraft[model.id] ?? ""}
                    onChange={(e) =>
                      setKeyDraft((d) => ({ ...d, [model.id]: e.target.value }))
                    }
                    placeholder="API key (OS Keychain)"
                    className="w-full rounded border border-neutral-700 bg-neutral-800 px-2 py-1 text-xs placeholder:text-neutral-500 focus:border-copper-500 focus:outline-none"
                  />
                )}
                {model.endpoint && (keyDraft[model.id] ?? "").length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      onStoreKey(model.id, keyDraft[model.id] ?? "");
                      setKeyDraft((d) => ({ ...d, [model.id]: "" }));
                    }}
                    className="shrink-0 rounded border border-neutral-700 px-2 py-1 text-xs text-neutral-300 hover:border-copper-500"
                  >
                    Save
                  </button>
                )}
                {!model.is_compulsory_base && (
                  <button
                    type="button"
                    onClick={() => onDelete(model.id)}
                    className="ml-auto shrink-0 rounded px-2 py-1 text-xs text-red-400 transition hover:bg-red-500/10"
                    title={model.discovered ? "Remove from list" : "Delete model"}
                  >
                    Delete
                  </button>
                )}
                {model.is_compulsory_base && (
                  <span
                    className="ml-auto shrink-0 cursor-not-allowed px-2 py-1 text-xs text-neutral-600"
                    title="The compulsory coPPeR base model cannot be deleted"
                  >
                    Protected
                  </span>
                )}
              </div>

              {model.discovered && !model.reachable && (
                <p className="mt-1 text-[11px] text-amber-400/80">
                  Discovered but endpoint not reachable right now.
                </p>
              )}
            </article>
          ))}
        </div>

        <footer className="border-t border-neutral-800 p-3 text-[11px] text-neutral-500">
          Scans <span className="font-mono">%USERPROFILE%\.lmstudio\models</span>,
          probes <span className="font-mono">:8001</span> (coPPeR server),{" "}
          <span className="font-mono">:1234</span> (LM Studio) and{" "}
          <span className="font-mono">:11434</span> (Ollama). API keys are stored
          in the OS keychain, never in SQLite.
        </footer>
      </aside>
    </div>
  );
}