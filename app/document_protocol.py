#!/usr/bin/env python3
r"""Deterministic 5-Rule Document Review & Editing Protocol engine for coPPeR.

Implements the protocol coPPeR-1B must follow for every document edit:

1. Read Before Editing   — inspect full structure (headings, tables, sheets,
   formulas, page count, metadata) before any write.
2. Always Back Up First  — create a dated backup ``filename_backup_YYYY-MM-DD.ext``
   before touching the original file; never silently overwrite a backup.
3. Preserve Structure    — .docx styles/tables preserved, .xlsx formulas kept
   (``data_only=False``) unless ``allow_formula_overwrite=True``, .pdf direct
   body edits refused when a source document exists, binary/CAD formats never
   edited directly.
4. Verify After Saving   — re-open the modified file, confirm the requested
   change is present and the file is uncorrupted, then emit a concise
   changelog ``(a) backup filename, (b) exact changes, (c) verification status``.
5. Multi-Location Sync   — when ``mirror_dir`` is given, copy the modified file
   and verify identical SHA-256 checksums.

Zero-hallucination guarantee: this module never invents file contents; it
reads, edits, and verifies real files on disk only.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Path confinement (workspace boundary)
# ---------------------------------------------------------------------------


class UnsafePathError(ValueError):
    """Raised when a path violates the workspace confinement rules."""


_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_REPARSE_POINT_FLAG = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_grants_lock = threading.Lock()
_granted_paths: set[str] = set()


def _validate_path_text(raw: str | Path) -> str:
    """Reject UNC, device prefixes, ADS, reserved names and bad components."""
    text = str(raw)
    if not text or "\x00" in text:
        raise UnsafePathError("empty or invalid path")
    if text.startswith(("\\\\?\\", "\\\\.\\", "//?/", "//./")):
        raise UnsafePathError("Windows device paths are not allowed")
    if text.startswith(("\\\\", "//")):
        raise UnsafePathError("UNC network paths are not allowed")
    for idx, ch in enumerate(text):
        if ch != ":":
            continue
        is_drive = (
            idx == 1
            and text[0].isalpha()
            and (len(text) == 2 or text[2] in "\\/")
        )
        if not is_drive:
            raise UnsafePathError("NTFS alternate data streams are not allowed")
    normalized = text.replace("\\", "/")
    for part in normalized.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise UnsafePathError("path traversal is not allowed")
        if part.endswith(" ") or part.endswith("."):
            raise UnsafePathError("trailing dots or spaces are not allowed")
        stem = part.split(".", 1)[0].rstrip(" ").upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise UnsafePathError("Windows reserved device name is not allowed")
    return text


def _reject_reparse_points(path: Path) -> None:
    """Reject symlinks, junctions and reparse points on any existing segment."""
    absolute = path if path.is_absolute() else (Path.cwd() / path)
    current = Path(absolute.anchor) if absolute.anchor else Path.cwd()
    parts = list(absolute.parts[1:] if absolute.anchor else absolute.parts)
    for part in parts:
        current = current / part
        try:
            if current.is_symlink():
                raise UnsafePathError(f"symlink or junction not allowed: {current}")
            st = os.lstat(current)
            attrs = getattr(st, "st_file_attributes", 0)
            if attrs & _REPARSE_POINT_FLAG:
                raise UnsafePathError(f"reparse point not allowed: {current}")
        except FileNotFoundError:
            break
        except OSError:
            break


def _canonicalise_checked(raw: str | Path, label: str = "path") -> Path:
    text = _validate_path_text(raw)
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    _reject_reparse_points(candidate)
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise UnsafePathError(f"invalid {label}: {exc}") from exc
    _reject_reparse_points(resolved)
    return resolved


def get_allowed_workspace_roots() -> list[Path]:
    """Return the configured/allowlisted workspace roots (canonicalised)."""
    roots: list[Path] = []
    configured = os.environ.get("COPPER_WORKSPACE_DIR", "").strip()
    env_sources = (
        [configured]
        if configured
        else [os.environ.get("COPPER_ALLOWED_WORKSPACE_ROOTS", "")]
    )
    for raw in env_sources:
        if not raw:
            continue
        for entry in raw.split(os.pathsep):
            entry = entry.strip()
            if not entry:
                continue
            try:
                roots.append(_canonicalise_checked(entry, label="workspace root"))
            except UnsafePathError:
                continue
    default_root = Path(__file__).resolve().parent.parent / "workspace_notes"
    roots.append(default_root.resolve())
    seen: set[str] = set()
    unique: list[Path] = []
    for root in roots:
        key = str(root).lower() if os.name == "nt" else str(root)
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def grant_workspace_path(raw: str | Path) -> Path:
    """Allow one path granted by the OS file dialog (native workspace mode)."""
    resolved = _canonicalise_checked(raw, label="granted path")
    with _grants_lock:
        _granted_paths.add(str(resolved))
    return resolved


def _is_relative_to(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _is_allowed_path(resolved: Path) -> bool:
    for root in get_allowed_workspace_roots():
        if _is_relative_to(resolved, root):
            return True
    with _grants_lock:
        grants = list(_granted_paths)
    for granted in grants:
        granted_path = Path(granted)
        if resolved == granted_path or _is_relative_to(resolved, granted_path):
            return True
    return False


def validate_workspace_path(raw: str | Path, *, label: str = "path") -> Path:
    """Canonicalise and validate a path strictly inside the workspace root."""
    resolved = _canonicalise_checked(raw, label=label)
    if not _is_allowed_path(resolved):
        raise UnsafePathError(f"{label} is outside the allowed workspace: {raw}")
    return resolved


def get_data_dir() -> Path:
    """Return the coPPeR data directory used to root backups/ and exports/.

    Resolution order: ``COPPER_DATA_DIR``, ``COPPER_WORKSPACE_DIR``, the first
    entry of ``COPPER_ALLOWED_WORKSPACE_ROOTS``, then the repository
    ``workspace_notes`` folder.
    """
    raw = os.environ.get("COPPER_DATA_DIR", "").strip()
    if not raw:
        raw = os.environ.get("COPPER_WORKSPACE_DIR", "").strip()
    if not raw:
        allowed = os.environ.get("COPPER_ALLOWED_WORKSPACE_ROOTS", "").strip()
        if allowed:
            raw = allowed.split(os.pathsep)[0].strip()
    if raw:
        return _canonicalise_checked(raw, label="data_dir")
    return (Path(__file__).resolve().parent.parent / "workspace_notes").resolve()


def _validate_data_subpath(
    raw: str | Path, subdir: str, *, label: str
) -> Path:
    root = _canonicalise_checked(get_data_dir() / subdir, label=f"{subdir} root")
    resolved = _canonicalise_checked(raw, label=label)
    if resolved != root and not _is_relative_to(resolved, root):
        raise UnsafePathError(
            f"{label} must stay inside {subdir}/ under the coPPeR data directory"
        )
    return resolved


def validate_backup_dir(raw: str | Path) -> Path:
    """Confine an explicit backup directory to ``<data_dir>/backups``."""
    return _validate_data_subpath(raw, "backups", label="backup_dir")


def validate_export_path(raw: str | Path, *, label: str = "output_path") -> Path:
    """Confine an export file or directory to ``<data_dir>/exports``."""
    return _validate_data_subpath(raw, "exports", label=label)


# ---------------------------------------------------------------------------
# Extension classification (Rule 3)
# ---------------------------------------------------------------------------

TEXT_EXTENSIONS = {".md", ".txt", ".csv"}
DOCX_EXTENSIONS = {".docx"}
XLSX_EXTENSIONS = {".xlsx"}
PDF_EXTENSIONS = {".pdf"}
CAD_EXTENSIONS = {
    ".dwg",
    ".dxf",
    ".rvt",
    ".blend",
    ".obj",
    ".fbx",
    ".stl",
    ".step",
    ".stp",
    ".iges",
    ".igs",
}
OTHER_BINARY_EXTENSIONS = {
    ".exe",
    ".dll",
    ".bin",
    ".gguf",
    ".pt",
    ".safetensors",
    ".ckpt",
    ".zip",
    ".7z",
    ".tar",
    ".gz",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".mp3",
    ".mp4",
    ".pyd",
    ".so",
}

# Suffixes searched when refusing direct .pdf body edits (Rule 3).
PDF_SOURCE_SUFFIXES = (".docx", ".xlsx")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class DocumentReport:
    """Structured inspection result for a single document (Rule 1)."""

    path: str
    exists: bool
    extension: str
    doc_type: str  # markdown|text|csv|docx|xlsx|pdf|cad_binary|binary|unknown
    editable: bool
    refusal_reason: str | None
    size_bytes: int
    headings: list[str] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    sheets: list[str] = field(default_factory=list)
    formula_count: int = 0
    page_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    text_stats: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class EditResult:
    """Structured outcome of one ``apply_safe_edit`` invocation."""

    status: str  # applied|refused_binary|refused_pdf_source_required|refused_formula_overwrite|error
    path: str
    backup_path: str | None
    changes: list[str]
    verification_status: str  # verified|failed|not_verified
    mirror_synced: bool
    mirror_path: str | None
    sha256_match: bool | None
    message: str
    changelog: dict[str, Any]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _classify(ext: str) -> tuple[str, bool, str | None]:
    """Map a file extension to (doc_type, editable, refusal_reason)."""
    if ext in TEXT_EXTENSIONS:
        if ext == ".md":
            return "markdown", True, None
        if ext == ".csv":
            return "csv", True, None
        return "text", True, None
    if ext in DOCX_EXTENSIONS:
        return "docx", True, None
    if ext in XLSX_EXTENSIONS:
        return "xlsx", True, None
    if ext in PDF_EXTENSIONS:
        return "pdf", False, "pdf_direct_body_edit_refused"
    if ext in CAD_EXTENSIONS:
        return "cad_binary", False, "binary_or_cad_format"
    if ext in OTHER_BINARY_EXTENSIONS:
        return "binary", False, "binary_format"
    return "unknown", False, "unknown_binary_format"


# ---------------------------------------------------------------------------
# Rule 1 — Read Before Editing
# ---------------------------------------------------------------------------


def inspect_document(path: str | Path) -> DocumentReport:
    """Inspect a document and return a structured report. Never raises for
    unreadable/binary files; results are reported via ``editable``/``notes``."""
    p = validate_workspace_path(path, label="document path")
    ext = p.suffix.lower()
    doc_type, editable, refusal_reason = _classify(ext)

    report = DocumentReport(
        path=str(p),
        exists=p.exists(),
        extension=ext,
        doc_type=doc_type,
        editable=editable,
        refusal_reason=refusal_reason,
        size_bytes=p.stat().st_size if p.exists() else 0,
    )
    if not report.exists:
        report.notes.append("file does not exist")
        return report

    try:
        if doc_type in ("markdown", "text", "csv"):
            _inspect_text(p, doc_type, report)
        elif doc_type == "docx":
            _inspect_docx(p, report)
        elif doc_type == "xlsx":
            _inspect_xlsx(p, report)
        elif doc_type == "pdf":
            _inspect_pdf(p, report)
        else:
            report.notes.append(f"{doc_type} file: direct editing not supported")
    except Exception as exc:  # noqa: BLE001 — inspection must never crash callers
        report.notes.append(f"inspection error: {type(exc).__name__}: {exc}")
    return report


def _inspect_text(p: Path, doc_type: str, report: DocumentReport) -> None:
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    report.text_stats = {
        "lines": len(lines),
        "chars": len(text),
        "words": len(text.split()),
    }
    if doc_type == "markdown":
        report.headings = [
            line.lstrip("#").strip() for line in lines if line.lstrip().startswith("#")
        ]
    elif doc_type == "csv":
        # Detect column count from the header line.
        header = lines[0] if lines else ""
        for delim in (",", ";", "\t", "|"):
            if delim in header:
                report.tables.append(
                    {
                        "type": "csv",
                        "delimiter": delim,
                        "columns": len(header.split(delim)),
                        "rows": max(len(lines) - 1, 0),
                    }
                )
                break


def _inspect_docx(p: Path, report: DocumentReport) -> None:
    try:
        from docx import Document  # type: ignore[import-untyped]
    except ImportError:
        report.notes.append("python-docx not installed; structure not inspected")
        return
    doc = Document(str(p))
    report.headings = [
        para.text.strip()
        for para in doc.paragraphs
        if para.style is not None
        and para.style.name is not None
        and para.style.name.lower().startswith("heading")
        and para.text.strip()
    ]
    report.tables = [
        {"type": "docx", "rows": len(t.rows), "cols": len(t.columns)}
        for t in doc.tables
    ]
    report.text_stats = {"paragraphs": len(doc.paragraphs)}
    core = doc.core_properties
    report.metadata = {
        "title": core.title or None,
        "author": core.author or None,
    }


def _inspect_xlsx(p: Path, report: DocumentReport) -> None:
    try:
        import openpyxl  # type: ignore[import-untyped]
    except ImportError:
        report.notes.append("openpyxl not installed; structure not inspected")
        return
    wb = openpyxl.load_workbook(str(p), data_only=False, read_only=False)
    report.sheets = list(wb.sheetnames)
    formula_count = 0
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    formula_count += 1
    report.formula_count = formula_count
    report.text_stats = {"sheets": len(wb.sheetnames)}


def _inspect_pdf(p: Path, report: DocumentReport) -> None:
    try:
        from pypdf import PdfReader  # type: ignore[import-untyped]
    except ImportError:
        report.notes.append("pypdf not installed; page count unavailable")
        return
    reader = PdfReader(str(p))
    report.page_count = len(reader.pages)
    meta = reader.metadata
    if meta is not None:
        report.metadata = {
            "title": meta.title,
            "author": meta.author,
            "producer": meta.producer,
        }
    report.text_stats = {"pages": report.page_count}


# ---------------------------------------------------------------------------
# Rule 2 — Always Back Up First
# ---------------------------------------------------------------------------


def _atomic_sibling_tmp(dest: Path) -> Path:
    """Create a unique temp file next to ``dest`` and return its path."""
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp"
    )
    os.close(fd)
    return Path(tmp_name)


def _atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text (P1-035): same-directory temp file + fsync + ``os.replace``.

    Readers see either the old content or the complete new content — never a
    truncated intermediate state. Newline translation matches ``Path.write_text``
    (``newline=None``).
    """
    tmp = _atomic_sibling_tmp(path)
    try:
        with open(tmp, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def create_backup(
    path: str | Path,
    backup_dir: str | Path | None = None,
    date_str: str | None = None,
) -> Path:
    """Create ``filename_backup_YYYY-MM-DD.ext`` with exclusive file creation.

    Never overwrites an existing backup (P1-036): the candidate name is
    claimed with ``open(..., "xb")`` inside a retry loop, so a same-day
    collision moves to a numeric suffix ``_1``, ``_2``, ... before the
    extension without any check-then-copy TOCTOU window.
    """
    src = validate_workspace_path(path, label="document path")
    if not src.exists():
        raise FileNotFoundError(f"cannot back up missing file: {src}")
    day = date_str or date.today().isoformat()
    dest_dir = (
        validate_backup_dir(backup_dir)
        if backup_dir is not None
        else validate_backup_dir(get_data_dir() / "backups")
    )
    dest_dir.mkdir(parents=True, exist_ok=True)

    candidate = dest_dir / f"{src.stem}_backup_{day}{src.suffix}"
    counter = 1
    while True:
        try:
            with open(src, "rb") as fsrc, open(candidate, "xb") as fdst:
                shutil.copyfileobj(fsrc, fdst)
                fdst.flush()
                os.fsync(fdst.fileno())
            shutil.copystat(src, candidate)
            return candidate
        except FileExistsError:
            candidate = dest_dir / f"{src.stem}_backup_{day}_{counter}{src.suffix}"
            counter += 1


# ---------------------------------------------------------------------------
# Per-format edit appliers (Rule 3)
# ---------------------------------------------------------------------------


def _apply_text_edit(content: str, edit_spec: dict[str, Any]) -> tuple[str, list[str]]:
    """Apply a text operation to .md/.txt/.csv content. Returns (new, changes)."""
    operation = edit_spec.get("operation")
    if operation == "replace":
        find = edit_spec.get("find")
        replace = edit_spec.get("replace")
        if not isinstance(find, str) or not isinstance(replace, str):
            raise ValueError("replace operation requires 'find' and 'replace' strings")
        if not find:
            raise ValueError("'find' must be a non-empty string")
        count = content.count(find)
        if count == 0:
            raise ValueError("find_text_not_found")
        new = content.replace(find, replace)
        return new, [f"replaced {count} occurrence(s) of {find!r} with {replace!r}"]
    if operation == "append":
        text = edit_spec.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("append operation requires non-empty 'text'")
        sep = "" if content.endswith("\n") or not content else "\n"
        return content + sep + text + "\n", [f"appended {len(text)} char(s) to end"]
    raise ValueError(f"unsupported text operation: {operation!r}")


def _replace_in_paragraph(paragraph: Any, find: str, replace: str) -> int:
    """Replace ``find`` -> ``replace`` inside a docx paragraph, preserving run
    styles where possible. Returns the number of replacements made."""
    hits = 0
    for run in paragraph.runs:
        if find in run.text:
            n = run.text.count(find)
            run.text = run.text.replace(find, replace)
            hits += n
    if hits:
        return hits
    # Cross-run fallback: collapse into the first run (keeps its formatting).
    full = paragraph.text
    if find in full and paragraph.runs:
        n = full.count(find)
        paragraph.runs[0].text = full.replace(find, replace)
        for run in paragraph.runs[1:]:
            run.text = ""
        return n
    return 0


def _apply_docx_edit(path: Path, edit_spec: dict[str, Any]) -> tuple[bool, list[str]]:
    """Apply a .docx edit preserving styles. Returns (changed, changes)."""
    from docx import Document  # type: ignore[import-untyped]

    doc = Document(str(path))
    operation = edit_spec.get("operation")

    if operation == "replace_text":
        find = edit_spec.get("find")
        replace = edit_spec.get("replace")
        if not isinstance(find, str) or not isinstance(replace, str):
            raise ValueError("replace_text requires 'find' and 'replace' strings")
        if not find:
            raise ValueError("'find' must be a non-empty string")
        total = 0
        for para in doc.paragraphs:
            total += _replace_in_paragraph(para, find, replace)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        total += _replace_in_paragraph(para, find, replace)
        if total == 0:
            raise ValueError("find_text_not_found")
        # P1-035: save into a same-directory temp file, then replace atomically.
        tmp = _atomic_sibling_tmp(path)
        try:
            doc.save(str(tmp))
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return True, [
            f"replaced {total} occurrence(s) of {find!r} with {replace!r} (styles preserved)"
        ]

    if operation == "set_paragraph":
        index = edit_spec.get("index")
        text = edit_spec.get("text")
        if not isinstance(index, int) or not isinstance(text, str):
            raise ValueError("set_paragraph requires int 'index' and str 'text'")
        if index < 0 or index >= len(doc.paragraphs):
            raise ValueError(f"paragraph index {index} out of range")
        para = doc.paragraphs[index]
        if para.runs:
            para.runs[0].text = text
            for run in para.runs[1:]:
                run.text = ""
        else:
            para.add_run(text)
        # P1-035: save into a same-directory temp file, then replace atomically.
        tmp = _atomic_sibling_tmp(path)
        try:
            doc.save(str(tmp))
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return True, [f"paragraph {index} set to {text!r} (style preserved)"]

    raise ValueError(f"unsupported docx operation: {operation!r}")


def _apply_xlsx_edit(
    path: Path,
    edit_spec: dict[str, Any],
    *,
    allow_formula_overwrite: bool,
) -> tuple[bool, list[str]]:
    """Apply an .xlsx cell edit preserving formulas. Returns (changed, changes).

    Raises PermissionError when the target cell holds a formula and
    ``allow_formula_overwrite`` is False (Rule 3).
    """
    import openpyxl  # type: ignore[import-untyped]

    operation = edit_spec.get("operation")
    if operation != "set_cell":
        raise ValueError(f"unsupported xlsx operation: {operation!r}")
    cell_ref = edit_spec.get("cell")
    value = edit_spec.get("value")
    sheet_name = edit_spec.get("sheet")
    if not isinstance(cell_ref, str) or not cell_ref:
        raise ValueError("set_cell requires non-empty 'cell' reference")

    wb = openpyxl.load_workbook(str(path), data_only=False)
    ws = wb[sheet_name] if sheet_name else wb.active
    cell = ws[cell_ref]
    current = cell.value
    if (
        isinstance(current, str)
        and current.startswith("=")
        and not allow_formula_overwrite
    ):
        raise PermissionError(
            f"cell {cell_ref} holds formula {current!r}; refusing overwrite "
            "without allow_formula_overwrite=True (Rule 3)"
        )
    cell.value = value
    # P1-035: save into a same-directory temp file, then replace atomically.
    tmp = _atomic_sibling_tmp(path)
    try:
        wb.save(str(tmp))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return True, [f"set {sheet_name or ws.title}!{cell_ref} = {value!r}"]


# ---------------------------------------------------------------------------
# Post-edit verification (Rule 4)
# ---------------------------------------------------------------------------


def _verify_text_edit(path: Path, edit_spec: dict[str, Any]) -> tuple[bool, str]:
    """Re-read a text file and confirm the requested change is present."""
    content = path.read_text(encoding="utf-8", errors="replace")
    operation = edit_spec.get("operation")
    if operation == "replace":
        replace = str(edit_spec.get("replace", ""))
        return replace in content, "replace"
    if operation == "append":
        text = str(edit_spec.get("text", ""))
        return text in content, "append"
    return False, "unknown_operation"


def _verify_docx_edit(path: Path, edit_spec: dict[str, Any]) -> tuple[bool, str]:
    from docx import Document  # type: ignore[import-untyped]

    doc = Document(str(path))
    operation = edit_spec.get("operation")
    if operation == "replace_text":
        replace = str(edit_spec.get("replace", ""))
        found = any(replace in para.text for para in doc.paragraphs)
        if not found:
            found = any(
                replace in cell.text
                for table in doc.tables
                for row in table.rows
                for cell in row.cells
            )
        return found, "replace_text"
    if operation == "set_paragraph":
        index = edit_spec.get("index")
        text = str(edit_spec.get("text", ""))
        if isinstance(index, int) and 0 <= index < len(doc.paragraphs):
            return doc.paragraphs[index].text == text, "set_paragraph"
        return False, "set_paragraph"
    return False, "unknown_operation"


def _verify_xlsx_edit(path: Path, edit_spec: dict[str, Any]) -> tuple[bool, str]:
    import openpyxl  # type: ignore[import-untyped]

    wb = openpyxl.load_workbook(str(path), data_only=False)
    sheet_name = edit_spec.get("sheet")
    ws = wb[sheet_name] if sheet_name else wb.active
    cell = ws[edit_spec.get("cell", "A1")]
    expected = edit_spec.get("value")
    ok = cell.value == expected or str(cell.value) == str(expected)
    return ok, "set_cell"


# ---------------------------------------------------------------------------
# Rule 5 — Multi-Location Sync
# ---------------------------------------------------------------------------


def _mirror_file(path: Path, mirror_dir: str | Path) -> tuple[Path, bool]:
    dest_dir = validate_workspace_path(mirror_dir, label="mirror_dir")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / path.name
    # P1-035: copy into a temp file inside the mirror directory, then replace
    # atomically so a crash mid-copy never leaves a half-written mirror.
    tmp = _atomic_sibling_tmp(dest)
    try:
        shutil.copyfile(path, tmp)
        shutil.copystat(path, tmp)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest, _sha256(path) == _sha256(dest)


# ---------------------------------------------------------------------------
# Main entry point — apply_safe_edit
# ---------------------------------------------------------------------------


def apply_safe_edit(
    path: str | Path,
    edit_spec: dict[str, Any],
    *,
    backup_dir: str | Path | None = None,
    mirror_dir: str | Path | None = None,
    allow_formula_overwrite: bool = False,
) -> EditResult:
    """Apply one protocol-compliant edit to ``path``.

    Guarantees, in order:
    1. inspect the document first (Rule 1);
    2. refuse binary/CAD and .pdf direct body edits (Rule 3);
    3. create a dated backup before any write (Rule 2);
    4. apply the targeted edit preserving structure (Rule 3);
    5. re-open and verify the saved file (Rule 4);
    6. optionally mirror + SHA-256 verify (Rule 5).
    """
    p = validate_workspace_path(path, label="document path")
    if backup_dir is not None:
        backup_dir = validate_backup_dir(backup_dir)
    if mirror_dir is not None:
        mirror_dir = validate_workspace_path(mirror_dir, label="mirror_dir")
    report = inspect_document(p)

    def _result(
        status: str,
        message: str,
        *,
        backup_path: str | None = None,
        changes: list[str] | None = None,
        verification_status: str = "not_verified",
        mirror_synced: bool = False,
        mirror_path: str | None = None,
        sha256_match: bool | None = None,
        extra_changelog: dict[str, Any] | None = None,
    ) -> EditResult:
        changelog: dict[str, Any] = {
            "a_backup": backup_path,
            "b_changes": changes or [],
            "c_verification": verification_status,
            "d_mirror": (
                "synced (sha256 match)"
                if mirror_synced and sha256_match
                else "sha256 mismatch" if mirror_synced else "not_requested"
            ),
        }
        if extra_changelog:
            changelog.update(extra_changelog)
        return EditResult(
            status=status,
            path=str(p),
            backup_path=backup_path,
            changes=changes or [],
            verification_status=verification_status,
            mirror_synced=mirror_synced,
            mirror_path=mirror_path,
            sha256_match=sha256_match,
            message=message,
            changelog=changelog,
        )

    # Rule 1 + Rule 3: inspect first, then refuse unsupported formats.
    if not report.exists:
        return _result("error", f"file not found: {p}")
    if report.doc_type == "cad_binary":
        return _result(
            "refused_binary",
            f"{p.suffix} is a CAD/binary format; direct editing refused. "
            "Use the native application to make changes.",
            extra_changelog={
                "refusal_report": {
                    "path": report.path,
                    "doc_type": report.doc_type,
                    "size_bytes": report.size_bytes,
                    "recommended_action": "open in native CAD application",
                }
            },
        )
    if report.doc_type == "binary":
        return _result(
            "refused_binary",
            f"{p.suffix} is a binary format; direct editing refused.",
        )
    if report.doc_type == "unknown":
        return _result(
            "refused_binary",
            f"{p.suffix} is an unrecognized binary format; direct editing refused.",
        )
    if report.doc_type == "pdf":
        siblings = [
            str(p.with_suffix(suf))
            for suf in PDF_SOURCE_SUFFIXES
            if p.with_suffix(suf).exists()
        ]
        return _result(
            "refused_pdf_source_required",
            "Direct .pdf body text editing is refused. Edit the source document "
            "instead."
            + (
                f" Detected source document(s): {', '.join(siblings)}"
                if siblings
                else " No sibling .docx/.xlsx source found in the same folder."
            ),
            extra_changelog={"detected_sources": siblings},
        )
    if not isinstance(edit_spec, dict):
        return _result("error", "edit_spec must be a dict with an 'operation' key")
    if "operation" not in edit_spec:
        return _result("error", "edit_spec missing 'operation' key")

    # Rule 3: xlsx formula guard — refuse BEFORE touching the file.
    if report.doc_type == "xlsx" and edit_spec.get("operation") == "set_cell":
        cell_ref = edit_spec.get("cell")
        sheet_name = edit_spec.get("sheet")
        try:
            import openpyxl

            wb = openpyxl.load_workbook(str(p), data_only=False)
            ws = wb[sheet_name] if sheet_name else wb.active
            current = ws[cell_ref].value
        except Exception as exc:  # noqa: BLE001
            return _result("error", f"could not read target cell: {exc}")
        if (
            isinstance(current, str)
            and current.startswith("=")
            and not allow_formula_overwrite
        ):
            return _result(
                "refused_formula_overwrite",
                f"cell {cell_ref} holds formula {current!r}; refusing to "
                "overwrite with a hardcoded value (Rule 3). Pass "
                "allow_formula_overwrite=True to override.",
            )

    # Rule 2: backup before ANY write.
    try:
        backup_path = create_backup(p, backup_dir=backup_dir)
    except Exception as exc:  # noqa: BLE001
        return _result("error", f"backup failed: {exc}")
    backup_str = str(backup_path)

    # Apply the edit per format.
    try:
        if report.doc_type in ("markdown", "text", "csv"):
            content = p.read_text(encoding="utf-8", errors="replace")
            new_content, changes = _apply_text_edit(content, edit_spec)
            # P1-035: atomic write (same-dir temp + fsync + os.replace).
            _atomic_write_text(p, new_content)
        elif report.doc_type == "docx":
            _, changes = _apply_docx_edit(p, edit_spec)
        elif report.doc_type == "xlsx":
            _, changes = _apply_xlsx_edit(
                p, edit_spec, allow_formula_overwrite=allow_formula_overwrite
            )
        else:  # pragma: no cover — refused above
            backup_path.unlink(missing_ok=True)
            return _result("error", f"unsupported editable type {report.doc_type}")
    except PermissionError as exc:
        return _result("refused_formula_overwrite", str(exc), backup_path=backup_str)
    except ValueError as exc:
        if str(exc) == "find_text_not_found":
            # No change made — remove the untouched backup to keep folders clean.
            backup_path.unlink(missing_ok=True)
            return _result(
                "error",
                "requested text not found in document; no edit applied",
                verification_status="not_verified",
            )
        return _result("error", str(exc), backup_path=backup_str)
    except Exception as exc:  # noqa: BLE001
        return _result(
            "error", f"edit failed: {type(exc).__name__}: {exc}", backup_path=backup_str
        )

    # Rule 4: verify after saving.
    try:
        if report.doc_type in ("markdown", "text", "csv"):
            ok, _ = _verify_text_edit(p, edit_spec)
        elif report.doc_type == "docx":
            ok, _ = _verify_docx_edit(p, edit_spec)
        else:
            ok, _ = _verify_xlsx_edit(p, edit_spec)
    except Exception as exc:  # noqa: BLE001
        return _result(
            "error",
            f"verification failed to run: {type(exc).__name__}: {exc}",
            backup_path=backup_str,
            changes=changes,
            verification_status="failed",
        )
    verification_status = "verified" if ok else "failed"

    # Rule 5: mirror + SHA-256 equality.
    mirror_synced = False
    mirror_path: str | None = None
    sha256_match: bool | None = None
    if mirror_dir is not None:
        dest, sha_ok = _mirror_file(p, mirror_dir)
        mirror_synced = True
        mirror_path = str(dest)
        sha256_match = sha_ok

    message = f"edit applied and {verification_status}" + (
        f"; mirrored to {mirror_path}" if mirror_synced else ""
    )
    return _result(
        "applied",
        message,
        backup_path=backup_str,
        changes=changes,
        verification_status=verification_status,
        mirror_synced=mirror_synced,
        mirror_path=mirror_path,
        sha256_match=sha256_match,
    )
