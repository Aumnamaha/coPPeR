/**
 * Chat-to-edit workspace: grounded Q&A over uploaded documents with the
 * compulsory coPPeR base model (or the active local model), interactive
 * Scan -> Confirm -> Apply diff cards and dated backup banners.
 */
import { useEffect, useRef, useState } from "react";
import type {
  ChatMessage,
  ProposedEditDiff,
  VramGuardReport,
} from "../types/copper";
import CopperLogo from "./CopperLogo";

interface Props {
  messages: ChatMessage[];
  activeModelName: string;
  busy: boolean;
  selectedDocCount: number;
  /** VRAM guard report from the latest coPPeR chat turn (null otherwise). */
  vramReport: VramGuardReport | null;
  onSend: (text: string) => void;
  onApplyEdit: (edit: ProposedEditDiff) => void;
  onRejectEdit: (edit: ProposedEditDiff) => void;
}

const QUICK_PROMPTS = [
  "Summarize the selected documents.",
  'Replace "TODO" with "DONE"',
  'Replace "DRAFT" with "FINAL v2"',
];

function EditDiffCard({
  edit,
  onApply,
  onReject,
}: {
  edit: ProposedEditDiff;
  onApply: (e: ProposedEditDiff) => void;
  onReject: (e: ProposedEditDiff) => void;
}) {
  if (edit.status === "applied") {
    return (
      <div className="rounded-lg border border-emerald-700 bg-emerald-900/20 p-3 text-xs">
        <p className="mb-1 font-bold text-emerald-300">
          ✓ Edit applied & verified (5-rule protocol)
        </p>
        {edit.backup_path && (
          <p className="rounded bg-emerald-950/60 p-1.5 font-mono text-[10px] text-emerald-200">
            Dated backup created: {edit.backup_path}
          </p>
        )}
        <p className="mt-1 text-neutral-400">{edit.message}</p>
      </div>
    );
  }
  if (edit.status === "rejected" || edit.status === "blocked") {
    return (
      <div className="rounded-lg border border-neutral-700 bg-neutral-800/50 p-3 text-xs text-neutral-400">
        <p className="font-semibold">
          {edit.status === "rejected" ? "Edit rejected — no file modified." : "Edit blocked."}
        </p>
        <p className="mt-0.5">{edit.message}</p>
      </div>
    );
  }
  return (
    <div className="rounded-lg border border-copper-700 bg-copper-900/10 p-3 text-xs">
      <p className="mb-2 font-bold text-copper-300">
        Proposed Diff — {edit.file_name}{" "}
        <span className="font-normal text-neutral-400">(Scan → Confirm → Apply)</span>
      </p>
      <div className="mb-2 overflow-x-auto rounded bg-neutral-950 p-2 font-mono text-[11px]">
        <pre className="whitespace-pre-wrap">
          <span className="block text-red-400">- {edit.old_text}</span>
          <span className="block text-emerald-400">+ {edit.new_text}</span>
        </pre>
      </div>
      <p className="mb-2 text-[10px] text-neutral-500">
        Applying creates a dated backup{" "}
        <span className="font-mono">&lt;stem&gt;_backup_&lt;YYYY-MM-DD&gt;.&lt;ext&gt;</span>{" "}
        before any modification, then verifies the edit.
      </p>
      <div className="flex gap-2">
        <button
          type="button"
          onClick={() => onApply(edit)}
          className="rounded bg-emerald-600 px-3 py-1 font-semibold text-white transition hover:bg-emerald-500"
        >
          Confirm & Apply
        </button>
        <button
          type="button"
          onClick={() => onReject(edit)}
          className="rounded border border-neutral-600 px-3 py-1 text-neutral-300 transition hover:bg-neutral-800"
        >
          Reject
        </button>
      </div>
    </div>
  );
}

function VramBanner({ report }: { report: VramGuardReport }) {
  const reclaimed = report.unloaded_actions.length > 0 || !report.sufficient;
  if (!reclaimed) return null;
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

export default function ChatEditWorkspace({
  messages,
  activeModelName,
  busy,
  selectedDocCount,
  vramReport,
  onSend,
  onApplyEdit,
  onRejectEdit,
}: Props) {
  const [draft, setDraft] = useState("");
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  const submit = () => {
    const text = draft.trim();
    if (text.length === 0 || busy) return;
    setDraft("");
    onSend(text);
  };

  return (
    <section className="flex h-full min-w-0 flex-1 flex-col" aria-label="Chat-to-edit workspace">
      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        {vramReport && <VramBanner report={vramReport} />}
        {messages.length === 0 && (
          <div className="mx-auto mt-10 max-w-lg rounded-xl border border-neutral-800 bg-neutral-900/60 p-5 text-center">
            <h2 className="mb-1 text-lg font-bold">
              Chat with <span className="text-copper-400">{activeModelName}</span>
            </h2>
            <p className="text-xs text-neutral-400">
              Ask grounded questions about your staged documents or request
              edits. Edits follow the safe 5-rule protocol: scan, propose a
              diff, confirm, backup, apply, verify.
            </p>
          </div>
        )}

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex items-start gap-2 ${
              msg.role === "user" ? "justify-end" : "justify-start"
            }`}
          >
            {msg.role === "bot" && <CopperLogo size={26} className="mt-1" alt="coPPeR assistant" />}
            <div
              className={`max-w-[85%] space-y-2 rounded-xl p-3 text-sm ${
                msg.role === "user"
                  ? "bg-copper-700 text-white"
                  : "border border-neutral-800 bg-neutral-900"
              }`}
            >
              <p className="whitespace-pre-wrap">{msg.text}</p>

              {msg.snippets.length > 0 && (
                <details className="rounded bg-neutral-950/70 p-2 text-[11px]">
                  <summary className="cursor-pointer text-copper-300">
                    Retrieved RAG snippets ({msg.snippets.length})
                  </summary>
                  <ul className="mt-2 space-y-1.5">
                    {msg.snippets.map((s, i) => (
                      <li key={`${s.doc_id}-${i}`} className="rounded bg-neutral-900 p-1.5">
                        <span className="font-mono text-[10px] text-neutral-500">
                          {s.file_name} · chunk #{s.chunk_idx} · score{" "}
                          {s.score.toFixed(2)}
                        </span>
                        <p className="mt-0.5 line-clamp-3 text-neutral-300">{s.text}</p>
                      </li>
                    ))}
                  </ul>
                </details>
              )}

              {msg.proposed_edit && (
                <EditDiffCard
                  edit={msg.proposed_edit}
                  onApply={onApplyEdit}
                  onReject={onRejectEdit}
                />
              )}
            </div>
          </div>
        ))}

        {busy && (
          <div className="flex items-start justify-start gap-2">
            <CopperLogo size={26} className="mt-1" alt="coPPeR assistant" />
            <div className="rounded-xl border border-neutral-800 bg-neutral-900 p-3 text-sm text-neutral-400">
              {activeModelName} is thinking…
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      <div className="border-t border-neutral-800 p-3">
        <div className="mb-2 flex flex-wrap gap-1.5">
          {QUICK_PROMPTS.map((p) => (
            <button
              key={p}
              type="button"
              disabled={busy}
              onClick={() => onSend(p)}
              className="rounded-full border border-neutral-700 px-2.5 py-1 text-[11px] text-neutral-300 transition hover:border-copper-500 hover:text-copper-300 disabled:opacity-40"
            >
              {p}
            </button>
          ))}
          <span className="ml-auto self-center text-[10px] text-neutral-500">
            {selectedDocCount} document{selectedDocCount === 1 ? "" : "s"} referenced
          </span>
        </div>
        <div className="flex gap-2">
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
            rows={2}
            placeholder={`Ask ${activeModelName} or request an edit, e.g.  Replace "old text" with "new text"  …`}
            className="w-full resize-none rounded-lg border border-neutral-700 bg-neutral-800 px-3 py-2 text-sm placeholder:text-neutral-500 focus:border-copper-500 focus:outline-none"
          />
          <button
            type="button"
            disabled={busy || draft.trim().length === 0}
            onClick={submit}
            className="shrink-0 self-end rounded-lg bg-copper-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-copper-500 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Send
          </button>
        </div>
      </div>
    </section>
  );
}