/**
 * RAG-style document upload dropzone + uploaded document list with
 * file-type badges, chunk counts and 5-rule protocol status.
 */
import { useRef, useState, type DragEvent } from "react";
import type { UploadedDocument } from "../types/copper";

interface Props {
  documents: UploadedDocument[];
  selectedDocIds: string[];
  busy: boolean;
  onUpload: (files: File[]) => void;
  onDelete: (id: string) => void;
  onInspect: (id: string) => void;
  onToggleSelect: (id: string) => void;
}

const TYPE_COLORS: Record<string, string> = {
  md: "bg-sky-600",
  txt: "bg-neutral-600",
  docx: "bg-blue-700",
  xlsx: "bg-emerald-700",
  pdf: "bg-red-700",
  json: "bg-amber-600",
  csv: "bg-lime-700",
  dwg: "bg-purple-700",
  rvt: "bg-fuchsia-700",
};

export default function DocumentSidebar({
  documents,
  selectedDocIds,
  busy,
  onUpload,
  onDelete,
  onInspect,
  onToggleSelect,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const files = Array.from(e.dataTransfer.files);
    if (files.length > 0) onUpload(files);
  };

  return (
    <aside
      className="flex h-full w-72 shrink-0 flex-col border-r border-neutral-800 bg-neutral-900/60"
      aria-label="Document workspace"
    >
      <div className="border-b border-neutral-800 p-3">
        <h2 className="mb-2 text-sm font-bold uppercase tracking-wider text-neutral-400">
          Documents (RAG)
        </h2>
        <div
          role="button"
          tabIndex={0}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter") inputRef.current?.click();
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-4 text-center transition ${
            dragOver
              ? "border-copper-500 bg-copper-900/20"
              : "border-neutral-700 hover:border-copper-600"
          }`}
        >
          <p className="text-xs text-neutral-400">
            Drop documents or click to upload
          </p>
          <p className="mt-1 text-[10px] text-neutral-500">
            .md .txt .docx .xlsx .pdf .json .csv .dwg .rvt
          </p>
          <input
            ref={inputRef}
            type="file"
            multiple
            className="hidden"
            accept=".md,.txt,.docx,.xlsx,.pdf,.json,.csv,.dwg,.rvt"
            onChange={(e) => {
              const files = Array.from(e.target.files ?? []);
              if (files.length > 0) onUpload(files);
              e.target.value = "";
            }}
          />
        </div>
        {busy && (
          <p className="mt-2 text-center text-[11px] text-copper-300">
            Indexing into FTS5…
          </p>
        )}
      </div>

      <div className="flex-1 space-y-2 overflow-y-auto p-3">
        {documents.length === 0 && (
          <p className="px-1 text-xs text-neutral-500">
            No documents staged yet. Uploaded text is chunked and indexed into
            the local SQLite FTS5 RAG store.
          </p>
        )}
        {documents.map((doc) => {
          const ext = doc.file_type.toLowerCase();
          const selected = selectedDocIds.includes(doc.id);
          const protectedDoc = doc.rule_status === "binary_protected";
          return (
            <article
              key={doc.id}
              className={`rounded-lg border p-2.5 transition ${
                selected
                  ? "border-copper-600 bg-copper-900/20"
                  : "border-neutral-800 bg-neutral-800/40"
              }`}
            >
              <div className="mb-1 flex items-center gap-2">
                <span
                  className={`rounded px-1.5 py-0.5 text-[10px] font-bold uppercase text-white ${
                    TYPE_COLORS[ext] ?? "bg-neutral-600"
                  }`}
                >
                  {ext || "bin"}
                </span>
                <h3 className="min-w-0 flex-1 truncate text-xs font-semibold" title={doc.file_name}>
                  {doc.file_name}
                </h3>
              </div>
              <p className="mb-1.5 text-[10px] text-neutral-400">
                {doc.chunk_count} chunk{doc.chunk_count === 1 ? "" : "s"} ·{" "}
                {(doc.size_bytes / 1024).toFixed(1)} KB ·{" "}
                {protectedDoc ? (
                  <span className="font-semibold text-purple-300">
                    binary-protected (.dwg/.rvt)
                  </span>
                ) : (
                  <span className="text-emerald-400">editable</span>
                )}
              </p>
              {doc.extraction_note && (
                <p className="mb-1.5 text-[10px] text-amber-400/80">{doc.extraction_note}</p>
              )}
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => onToggleSelect(doc.id)}
                  className={`rounded px-2 py-0.5 text-[10px] font-semibold transition ${
                    selected
                      ? "bg-copper-600 text-white"
                      : "border border-neutral-700 text-neutral-300 hover:border-copper-500"
                  }`}
                >
                  {selected ? "Referenced ✓" : "Reference"}
                </button>
                <button
                  type="button"
                  onClick={() => onInspect(doc.id)}
                  className="rounded border border-neutral-700 px-2 py-0.5 text-[10px] text-neutral-300 transition hover:border-copper-500"
                >
                  Inspect
                </button>
                <button
                  type="button"
                  onClick={() => onDelete(doc.id)}
                  className="ml-auto rounded px-1.5 py-0.5 text-[10px] text-red-400 transition hover:bg-red-500/10"
                >
                  Remove
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </aside>
  );
}