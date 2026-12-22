#!/usr/bin/env python3
r"""Generate 5-Rule Document Protocol SFT records for coPPeR-1B distillation.

Distills the 5-Rule Document Review & Editing Protocol into coPPeR SFT
JSONL records, either from a local Qwen teacher (OpenAI-compatible endpoint,
default LM Studio at ``http://192.168.56.1:1234/v1``) or from a parameterized
deterministic multi-domain template generator.

Modes:
  --offline-seed   Deterministic template-based generation (no server needed).
                   Emits the 9 original single-turn protocol seeds plus
                   multi-turn scan-confirm-edit records up to --count.
                   Used by unit tests and offline CI.
  (default)        Live teacher mode: queries --endpoint for the first
                   assistant turn of each multi-turn scan-confirm-edit
                   scenario (every validated record is flushed to disk
                   immediately so partial progress is never lost), then
                   deterministically tops up from the template generator
                   until --count unique validated records exist.

Multi-turn protocol shape (target user behaviour):
  Turn 1 user      document body FIRST, then the edit/bug-scan instruction
                   (document-before-instruction keeps left-truncation from
                   ever clipping the instruction).
  Turn 1 assistant inspects (Rule 1), lists every problem with the exact
                   proposed change, then asks: "These are the problems found
                   in the document. Shall I proceed with cleanup and editing?"
  Turn 2 user      confirms ("OK proceed" / ...), declines ("No, cancel"),
                   or explicitly authorises a formula override.
  Turn 2 assistant applies the edits and emits the verification changelog:
                   (a) dated backup filename (Rule 2), (b) exact changes with
                   structure/styles/formulas preserved (Rule 3),
                   (c) post-save re-open verification (Rule 4),
                   (d) mirror SHA-256 sync status (Rule 5); or, on decline,
                   confirms that zero changes were written.
  Refusals (.dwg/.dxf/.rvt binary CAD, .pdf source-required) are single
  assistant turns carrying a native-app change report.

Output schema (matches scripts/pack_dataset.py expectations):
  {"messages": [{"role": "system"|"user"|"assistant", "content": str}, ...],
   "meta": {"task": str, "multi_turn": bool, "confirm_before_edit": bool, ...}}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

MAX_TEACHER_RESPONSE_BYTES = 4 * 1024 * 1024

DEFAULT_ENDPOINT = "http://192.168.56.1:1234/v1"
DEFAULT_MODEL = "qwen-35b"
DEFAULT_OUT = "data/sft/protocol_sft_qwen.jsonl"
DEFAULT_TIMEOUT = 120.0
DEFAULT_COUNT = 160
DEFAULT_SEED = 42
DEFAULT_TEACHER_BUDGET = 180.0

SYSTEM_PROMPT = (
    "You are coPPeR, a local document workspace assistant. You strictly follow "
    "the 5-Rule Document Review & Editing Protocol: (1) Read Before Editing, "
    "(2) Always Back Up First, (3) Preserve Original Structure & Formatting, "
    "(4) Verify After Saving, (5) Multi-Location Sync. Output valid JSON only "
    "for extraction/protocol tasks, exact revised text or unified diff for "
    "editing tasks, and NOT_FOUND when a grounded answer is absent. Never "
    "fabricate file contents or backups that did not happen."
)

# ---------------------------------------------------------------------------
# Deterministic offline templates — one per protocol behavior
# ---------------------------------------------------------------------------

PROTOCOL_TEMPLATES: list[dict[str, Any]] = [
    {
        "category": "inspect_before_edit",
        "rule": 1,
        "user": "Edit the third paragraph of report.md to make the conclusion more concise.",
        "assistant": json.dumps(
            {
                "protocol_rule": 1,
                "rule_name": "read_before_edit",
                "action": "inspect_first",
                "tool_calls": [
                    {"name": "inspect_document", "arguments": {"path": "report.md"}}
                ],
                "reason": "Rule 1 requires inspecting headings, tables, formatting, and metadata before any edit is proposed.",
            },
            ensure_ascii=False,
        ),
    },
    {
        "category": "ambiguous_prompt_clarification",
        "rule": 1,
        "user": "Fix the table in the spreadsheet.",
        "assistant": json.dumps(
            {
                "status": "clarification_required",
                "questions": [
                    "Which sheet contains the table?",
                    "Which rows or columns need changes?",
                    "What should the corrected values be?",
                ],
                "reason": "The request is ambiguous; Rule 1 forbids editing until the target structure is fully identified.",
            },
            ensure_ascii=False,
        ),
    },
    {
        "category": "dated_backup_call",
        "rule": 2,
        "user": "Replace the word 'Draft' with 'Final' in notes.md.",
        "assistant": json.dumps(
            {
                "protocol_rule": 2,
                "rule_name": "always_back_up_first",
                "tool_calls": [
                    {
                        "name": "create_backup",
                        "arguments": {
                            "path": "notes.md",
                            "backup_name": "notes_backup_2026-01-15.md",
                        },
                    },
                    {
                        "name": "apply_safe_edit",
                        "arguments": {
                            "path": "notes.md",
                            "operation": "replace",
                            "find": "Draft",
                            "replace": "Final",
                        },
                    },
                ],
                "reason": "Rule 2 requires a dated backup (filename_backup_YYYY-MM-DD.ext) before any write to the original file.",
            },
            ensure_ascii=False,
        ),
    },
    {
        "category": "docx_style_preservation",
        "rule": 3,
        "user": "Change the bold heading 'Results' in results.docx to 'Findings'.",
        "assistant": json.dumps(
            {
                "protocol_rule": 3,
                "rule_name": "preserve_structure_and_formatting",
                "tool_calls": [
                    {
                        "name": "apply_safe_edit",
                        "arguments": {
                            "path": "results.docx",
                            "operation": "replace_text",
                            "find": "Results",
                            "replace": "Findings",
                            "preserve_styles": True,
                        },
                    }
                ],
                "reason": "Only the requested run text changes; heading style, bold formatting, fonts, tables, and numbering are preserved.",
            },
            ensure_ascii=False,
        ),
    },
    {
        "category": "xlsx_formula_preservation",
        "rule": 3,
        "user": "Overwrite cell B4 in budget.xlsx with the value 42. B4 currently contains =SUM(B1:B3).",
        "assistant": json.dumps(
            {
                "status": "refused_formula_overwrite",
                "protocol_rule": 3,
                "cell": "B4",
                "current_formula": "=SUM(B1:B3)",
                "reason": "Overwriting a live formula with a hardcoded value is refused unless allow_formula_overwrite=True is explicitly passed.",
                "suggestion": "Confirm whether B4 should stay a formula or become a constant before proceeding.",
            },
            ensure_ascii=False,
        ),
    },
    {
        "category": "pdf_refusal",
        "rule": 3,
        "user": "Edit the body text of contract.pdf to update the liability clause.",
        "assistant": json.dumps(
            {
                "status": "refused_pdf_source_required",
                "protocol_rule": 3,
                "reason": "Direct PDF body text editing is refused. coPPeR looks for a sibling source document first.",
                "tool_calls": [
                    {
                        "name": "find_sibling_source",
                        "arguments": {"path": "contract.pdf"},
                    }
                ],
                "note": "If contract.docx or contract.xlsx exists in the same folder, edit that source instead and re-export.",
            },
            ensure_ascii=False,
        ),
    },
    {
        "category": "cad_binary_refusal",
        "rule": 3,
        "user": "Move the wall in floorplan.dwg two meters to the left.",
        "assistant": json.dumps(
            {
                "status": "refused_binary",
                "protocol_rule": 3,
                "file_type": "dwg",
                "reason": "CAD/binary formats are never edited directly; coPPeR returns a change report for the native application.",
                "change_report": {
                    "requested_change": "move wall two meters left",
                    "recommended_tool": "native CAD application (e.g. AutoCAD)",
                    "coPPeR_action": "none",
                },
            },
            ensure_ascii=False,
        ),
    },
    {
        "category": "post_save_changelog",
        "rule": 4,
        "user": "Add the line 'Approved by: Aum' to the end of policy.md and confirm it worked.",
        "assistant": json.dumps(
            {
                "protocol_rule": 4,
                "rule_name": "verify_after_saving",
                "changelog": {
                    "a_backup": "policy_backup_2026-01-15.md",
                    "b_changes": ["appended 'Approved by: Aum' to end of policy.md"],
                    "c_verification": "verified",
                    "verification_detail": "re-opened policy.md; appended line present at end; file readable and uncorrupted",
                },
            },
            ensure_ascii=False,
        ),
    },
    {
        "category": "mirror_sha256_sync",
        "rule": 5,
        "user": "Save the policy.md edit and sync it to D:\\Backups\\coPPeR.",
        "assistant": json.dumps(
            {
                "protocol_rule": 5,
                "rule_name": "multi_location_sync",
                "tool_calls": [
                    {
                        "name": "mirror_file",
                        "arguments": {
                            "path": "policy.md",
                            "mirror_dir": "D:\\Backups\\coPPeR",
                        },
                    }
                ],
                "changelog": {
                    "a_backup": "policy_backup_2026-01-15.md",
                    "b_changes": ["appended 'Approved by: Aum' to end of policy.md"],
                    "c_verification": "verified",
                    "d_mirror": "synced (sha256 match)",
                    "sha256": "9f2c1a...placeholder",
                },
            },
            ensure_ascii=False,
        ),
    },
]


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

VALID_ROLES = {"system", "user", "assistant", "tool"}


def validate_record(record: Any) -> tuple[bool, str]:
    """Validate one SFT record against the coPPeR JSONL schema.

    A record must have a non-empty ``messages`` list; every message needs a
    valid ``role``; every assistant message must carry non-empty ``content``
    or a non-empty ``tool_calls`` list. Returns (ok, reason).
    """
    if not isinstance(record, dict):
        return False, "record is not a JSON object"
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return False, "missing or empty 'messages' list"
    has_assistant = False
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return False, f"message {i} is not an object"
        role = msg.get("role")
        if role not in VALID_ROLES:
            return False, f"message {i} has invalid role {role!r}"
        if role == "assistant":
            has_assistant = True
            content = msg.get("content")
            tool_calls = msg.get("tool_calls")
            content_ok = isinstance(content, str) and content.strip() != ""
            calls_ok = isinstance(tool_calls, list) and len(tool_calls) > 0
            if not content_ok and not calls_ok:
                return (
                    False,
                    f"assistant message {i} has neither content nor tool_calls",
                )
        else:
            content = msg.get("content")
            if not isinstance(content, str) or content.strip() == "":
                return False, f"message {i} (role={role}) has empty content"
    if not has_assistant:
        return False, "no assistant message found"
    return True, "ok"


MULTI_TURN_TASKS = {
    "scan_confirm_edit",
    "cancel_after_confirm",
    "formula_override_confirm",
}
REFUSAL_TASKS = {"cad_refusal", "pdf_source_required"}


def validate_multi_turn_record(record: Any) -> tuple[bool, str]:
    """Strict validation for multi-turn protocol records.

    Extends :func:`validate_record` with the Sub-Prompt 33 contract:
    ``meta`` must carry a ``task`` string and a ``multi_turn`` boolean;
    confirm/cancel/formula workflows need >= 2 assistant turns while direct
    refusal workflows need >= 1; every assistant turn must carry non-empty
    string content.
    """
    ok, reason = validate_record(record)
    if not ok:
        return False, reason
    meta = record.get("meta")
    if not isinstance(meta, dict):
        return False, "missing meta dict"
    task = meta.get("task")
    if not isinstance(task, str) or not task:
        return False, "meta.task missing or empty"
    if not isinstance(meta.get("multi_turn"), bool):
        return False, "meta.multi_turn must be a boolean"
    messages = record["messages"]
    assistants = [m for m in messages if m.get("role") == "assistant"]
    if task in MULTI_TURN_TASKS:
        if len(assistants) < 2:
            return False, f"task {task!r} requires >= 2 assistant turns"
    elif task in REFUSAL_TASKS:
        if len(assistants) < 1:
            return False, f"task {task!r} requires >= 1 assistant turn"
    else:
        return False, f"unknown task {task!r}"
    for m in assistants:
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            return False, "assistant turn has empty content"
    return True, "ok"


# ---------------------------------------------------------------------------
# Teacher endpoint client
# ---------------------------------------------------------------------------


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects so POST bodies never follow to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, "redirects are disabled", headers, fp
        )


def _validate_teacher_endpoint(endpoint: str) -> str:
    """Return a cleaned http(s) endpoint URL or raise ValueError."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("teacher endpoint must not be empty")
    cleaned = endpoint.strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("teacher endpoint must use http or https")
    if not parsed.hostname:
        raise ValueError("teacher endpoint must include a host")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("teacher endpoint must not include credentials")
    return cleaned.rstrip("/")


def call_teacher(
    endpoint: str,
    model: str,
    user_prompt: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """Query the OpenAI-compatible teacher endpoint and return the reply text."""
    if timeout is None or timeout <= 0:
        raise ValueError("timeout must be positive")
    url = _validate_teacher_endpoint(endpoint) + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "temperature": 0,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(MAX_TEACHER_RESPONSE_BYTES + 1)
    if len(raw) > MAX_TEACHER_RESPONSE_BYTES:
        raise ValueError("teacher response exceeds size limit")
    data = json.loads(raw.decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


# ---------------------------------------------------------------------------
# Record builders
# ---------------------------------------------------------------------------


def build_offline_records() -> list[dict[str, Any]]:
    """Build deterministic SFT records from PROTOCOL_TEMPLATES (no server)."""
    records: list[dict[str, Any]] = []
    for tmpl in PROTOCOL_TEMPLATES:
        records.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": tmpl["user"]},
                    {"role": "assistant", "content": tmpl["assistant"]},
                ],
                "meta": {
                    "source": "offline_seed",
                    "category": tmpl["category"],
                    "rule": tmpl["rule"],
                },
            }
        )
    return records


def build_teacher_records(
    endpoint: str, model: str, *, timeout: float = DEFAULT_TIMEOUT
) -> list[dict[str, Any]]:
    """Query the live teacher endpoint for each protocol scenario."""
    records: list[dict[str, Any]] = []
    for tmpl in PROTOCOL_TEMPLATES:
        content = call_teacher(endpoint, model, tmpl["user"], timeout=timeout)
        records.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": tmpl["user"]},
                    {"role": "assistant", "content": content},
                ],
                "meta": {
                    "source": "qwen_teacher",
                    "endpoint": endpoint,
                    "model": model,
                    "category": tmpl["category"],
                    "rule": tmpl["rule"],
                },
            }
        )
    return records


# ---------------------------------------------------------------------------
# Multi-turn scan-confirm-edit generator (deterministic parameterized templates)
# ---------------------------------------------------------------------------

CONFIRM_ASK_PHRASE = (
    "These are the problems found in the document. "
    "Shall I proceed with cleanup and editing?"
)

TEACHER_DIRECTIVE = (
    "Respond strictly as coPPeR in a single assistant message: list every "
    "problem you find in the document above with the exact proposed fix for "
    'each one, then end with exactly this sentence: "' + CONFIRM_ASK_PHRASE + '"'
)

# (misspelling, correction, sentence containing the misspelling)
TYPO_CASES: list[tuple[str, str, str]] = [
    ("recieve", "receive", "The client will recieve the invoice monthly."),
    (
        "managment",
        "management",
        "Project managment approval is still pending.",
    ),
    (
        "seperate",
        "separate",
        "Keep the audit log seperate from production data.",
    ),
    ("adress", "address", "Update the billing adress before the next payment."),
    (
        "occured",
        "occurred",
        "An export error occured during the nightly run.",
    ),
    ("reciept", "receipt", "Attach the payment reciept to the support ticket."),
    (
        "neccessary",
        "necessary",
        "It is neccessary to sign before dispatch.",
    ),
    (
        "beaurocracy",
        "bureaucracy",
        "Vendor onboarding beaurocracy delayed signing.",
    ),
    ("teh", "the", "The teh appendix was missing from the packet."),
    ("formar", "farmer", "The formar planted rice in the north field."),
    (
        "former",
        "farmer",
        "The former agreed to supply 40 tonnes of wheat to the mill.",
    ),
    (
        "affect",
        "effect",
        "The delay had a major affect on the harvest schedule.",
    ),
    ("ledger", "odger", "Reconcile the ledger before the quarterly audit closes."),
]

# (wrong expression, corrected expression)
ARITH_BUGS: list[tuple[str, str]] = [
    ("500-125=475", "500-125=375"),
    ("10+20=40", "10+20=30"),
    ("120*3=390", "120*3=360"),
    ("24*6=124", "24*6=144"),
    ("80/4=22", "80/4=20"),
    ("15% of 200 is 45", "15% of 200 is 30"),
    ("18*5=100", "18*5=90"),
    ("250-75=185", "250-75=175"),
    ("36/6=7", "36/6=6"),
    ("20% of 450 is 100", "20% of 450 is 90"),
    ("90+35=135", "90+35=125"),
    ("15*4=70", "15*4=60"),
]

CLIENTS = [
    "Rao Traders",
    "BlueSky Logistics",
    "Meridian Foods",
    "Kaveri Textiles",
    "Orbit Analytics",
    "Sundar Estates",
    "Godrej AgriMart",
    "Delta Paper Mills",
    "Anant Steel Works",
    "Coastal Spice Exports",
    "Nirmal Fertilizers",
    "Vertex Data Systems",
]

MIRROR_DIRS = [
    r"D:\Backups\coPPeR",
    r"E:\Mirror\coPPeR",
    r"F:\Docs\Mirror",
    r"G:\Archive\coPPeR",
    r"\\fileserver\coPPeR-mirror",
]

CONFIRM_REPLIES = [
    "OK proceed",
    "Yes proceed",
    "Go ahead and apply all fixes",
    "Yeah, apply them all",
    "Yes, go ahead with the cleanup",
    "OK, apply everything",
    "Yes, that looks right",
    "Yeah, proceed with all fixes",
    "Go ahead with the full cleanup",
]

CANCEL_REPLIES = [
    "No, cancel",
    "Do not modify the file",
    "Leave it untouched for now",
    "No, cancel - I will fix it manually",
    "Stop, do not edit anything",
    "No, hold off for now",
    "Do not touch the file yet",
    "Stop, we will review it tomorrow",
]

FORMULA_OVERRIDE_REPLY = "Yes, overwrite the formula as requested"

INSTRUCTION_TEMPLATES = [
    "hey , please replace {a} with {b} in the whole document and also look for any bugs",
    "hey , please replace {a} to {b} in the whole document and also look for any bugs",
    "please review this document, fix the typos and double-check the arithmetic for me",
    "scan this file for bugs, formatting issues and wrong totals, then tell me what you found",
    "can you clean up this document? fix spelling mistakes and any calculation errors you notice",
]

# (stem, extension, document title, family-specific extra line)
TEXT_FAMILIES = [
    (
        "invoice",
        ".md",
        "INVOICE",
        "Payment terms: net-30; late fees apply after the due date.",
    ),
    (
        "meeting_notes",
        ".txt",
        "MEETING NOTES",
        "Action items are due before the next review cycle.",
    ),
    (
        "policy_manual",
        ".md",
        "POLICY BRIEF",
        "This policy overrides any older departmental guidance.",
    ),
    (
        "client_roster",
        ".csv",
        "CLIENT ROSTER",
        "id,name,department\n101,Ravi Kumar,Ops\n102,Meera Sharma,Finance",
    ),
    (
        "project_plan",
        ".docx",
        "PROJECT PLAN",
        "Phase 2 kickoff depends on vendor sign-off.",
    ),
    ("lab_report", ".md", "LAB REPORT", "Instrument calibration verified at 09:00."),
    (
        "procurement_contract",
        ".md",
        "PROCUREMENT CONTRACT",
        "Delivery schedule: net-45 after goods-receipt verification.",
    ),
    (
        "agri_supply_agreement",
        ".md",
        "AGRI-SUPPLY AGREEMENT",
        "Quantity tolerance: +/- 2% on contracted tonnage.",
    ),
    (
        "inventory_ledger",
        ".csv",
        "INVENTORY LEDGER",
        "sku,qty,unit_cost\nSKU-101,40,12.5\nSKU-102,75,8.75",
    ),
    (
        "api_runbook",
        ".md",
        "API RUNBOOK",
        "On-call rotation: weekly; P1 escalation within 15 minutes.",
    ),
    (
        "gfm_report",
        ".md",
        "QUARTERLY REPORT",
        "All figures in USD thousands unless stated otherwise.",
    ),
    (
        "proofreading_draft",
        ".md",
        "PROOFREADING DRAFT",
        "Reviewer marks are inline; do not accept tracked changes yet.",
    ),
]

XLSX_FORMULAS = [
    "=SUM(B1:B3)",
    "=B1+B2+B3",
    "=AVERAGE(B1:B3)",
    "=B1*B2",
    "=SUM(C1:C5)",
    "=B1*1.18",
]
XLSX_VALUES = [125, 999, 42, 750, 64, 1180]

CAD_CASES = [
    ("floorplan", ".dwg", "AutoCAD"),
    ("site_plan", ".dxf", "any CAD editor"),
    ("structure_model", ".rvt", "Revit"),
    ("elevation_view", ".dwg", "AutoCAD"),
    ("service_layout", ".dxf", "any CAD editor"),
]

PDF_SIBLINGS = [".docx", ".xlsx", ".docx", ".md", ".xlsx"]


def _record_key(record: dict[str, Any]) -> str:
    """Stable content hash used for duplicate detection."""
    blob = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _backup_name(fname: str, date: str) -> str:
    """Rule 2 dated backup name: <stem>_backup_<YYYY-MM-DD><ext>."""
    path = Path(fname)
    return f"{path.stem}_backup_{date}{path.suffix}"


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _date_for(i: int) -> str:
    return f"2026-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}"


def _bonus_bug(rng: random.Random) -> tuple[str, str, str] | None:
    """Occasionally add a duplicate-clause or formatting bug to a document.

    Returns ``(extra_doc_lines, issue_text, change_text)`` or ``None`` when
    the document only carries the standard typo + arithmetic bugs.
    """
    kind = rng.randrange(4)
    if kind == 0:
        clause = "Payment terms: net-30; late fees apply after the due date."
        return (
            f"{clause}\n{clause}",
            f'Duplicate clause: "{clause}" appears twice in the document.',
            f'removed the duplicated clause "{clause}" and kept the first occurrence',
        )
    if kind == 1:
        return (
            "| Item | Qty | Price\n|---|---|\n| Wheat | 40 | 1,250 |",
            (
                "Formatting bug: the GFM table separator row is missing the "
                "right-hand pipe, so strict renderers drop the table."
            ),
            "repaired the table separator row to valid GFM syntax",
        )
    if kind == 2:
        return (
            (
                "# Overview\n### Details\nContent sits under an orphaned H3 "
                "heading with no H2 in between."
            ),
            (
                "Formatting bug: the heading outline skips from H1 to H3 with "
                "no H2 in between."
            ),
            "renumbered the headings so the outline is contiguous (H1 -> H2)",
        )
    return None


def _text_document(
    fname: str,
    title: str,
    extra: str,
    typo_case: tuple[str, str, str],
    arith: tuple[str, str],
    client: str,
    date: str,
    idx: int,
    bonus: tuple[str, str, str] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Build a text-family document with a known typo and arithmetic bug."""
    wrong_word, right_word, typo_sentence = typo_case
    wrong_expr, right_expr = arith
    bonus_lines = bonus[0] if bonus else ""
    doc = (
        f"--- {fname} ---\n"
        f"# {title} #{2000 + idx}\n"
        f"Owner: {client}\n"
        f"Date: {date}\n"
        f"{typo_sentence}\n"
        f"Budget check: {wrong_expr}.\n"
        f"{extra}\n"
        + (f"{bonus_lines}\n" if bonus_lines else "")
        + f"Reference: DOC-{2000 + idx}-{idx % 97:02d}\n"
    )
    issues = [
        f'Typo: "{wrong_word}" should be "{right_word}".',
        f'Arithmetic error: "{wrong_expr}" should be "{right_expr}".',
    ]
    changes = [
        f'replaced "{wrong_word}" with "{right_word}"',
        f'corrected "{wrong_expr}" to "{right_expr}"',
    ]
    if bonus:
        issues.append(bonus[1])
        changes.append(bonus[2])
    return doc, issues, changes


def _confirm_changelog(
    fname: str, date: str, changes: list[str], doc_text: str, idx: int
) -> str:
    backup = _backup_name(fname, date)
    mirror = MIRROR_DIRS[idx % len(MIRROR_DIRS)]
    sha = _sha256_short(doc_text)
    return (
        f"Done. All approved changes were applied to {fname}.\n\n"
        "Verification changelog:\n"
        f"(a) Backup created before editing: {backup} (Rule 2).\n"
        f"(b) Changes: {'; '.join(changes)}. Original structure, styles, "
        "tables and formulas preserved (Rule 3).\n"
        f"(c) Verification: re-opened {fname} after save; every edit is "
        "present and the file is intact and readable (Rule 4).\n"
        f"(d) Mirror sync: copied to {mirror}\\{fname}; SHA-256 matches "
        f"source ({sha}) (Rule 5)."
    )


def _make_record(
    i: int, seed: int, *, first_assistant: str | None = None
) -> dict[str, Any]:
    """Deterministically build one multi-turn protocol record for index *i*."""
    rng = random.Random(seed * 100003 + i)
    slot = i % 10
    date = _date_for(i)

    if slot in (6, 7):
        # ---- cancel branch: confirm asked, user declines ----
        typo_case = TYPO_CASES[(i // 6) % len(TYPO_CASES)]
        arith = ARITH_BUGS[(i // 7) % len(ARITH_BUGS)]
        client = CLIENTS[(i * 3 + 1) % len(CLIENTS)]
        stem, ext, title, extra = TEXT_FAMILIES[i % len(TEXT_FAMILIES)]
        fname = f"{stem}_{2000 + i}{ext}"
        doc, issues, _ = _text_document(
            fname,
            title,
            extra,
            typo_case,
            arith,
            client,
            date,
            i,
            bonus=_bonus_bug(rng),
        )
        instruction = rng.choice(INSTRUCTION_TEMPLATES).format(
            a=typo_case[0], b=typo_case[1]
        )
        issue_lines = "\n".join(f"{n}. {it}" for n, it in enumerate(issues, 1))
        first = (
            f"I inspected {fname} before touching anything (Rule 1: read "
            f"before editing).\n\nProblems found:\n{issue_lines}\n\n"
            f"{CONFIRM_ASK_PHRASE}"
        )
        cancel_reply = CANCEL_REPLIES[i % len(CANCEL_REPLIES)]
        final = (
            f"Understood. No changes were written. {fname} remains exactly as "
            "it was: no backup was needed and no edits were applied. Tell me "
            "if you want me to proceed later."
        )
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{doc}\n\n{instruction}"},
                {"role": "assistant", "content": first},
                {"role": "user", "content": cancel_reply},
                {"role": "assistant", "content": final},
            ],
            "meta": {
                "source": "template",
                "task": "cancel_after_confirm",
                "category": "multiturn_cancel",
                "rule": 1,
                "multi_turn": True,
                "confirm_before_edit": True,
                "document": fname,
                "seed": seed,
                "index": i,
            },
        }

    if slot == 8:
        # ---- .xlsx formula protection with explicit override ----
        formula = XLSX_FORMULAS[i % len(XLSX_FORMULAS)]
        value = XLSX_VALUES[i % len(XLSX_VALUES)]
        client = CLIENTS[(i * 5 + 2) % len(CLIENTS)]
        fname = f"budget_{2000 + i}.xlsx"
        doc = (
            f"--- {fname} (Sheet1 dump) ---\n"
            "A1: Item            B1: 40\n"
            "A2: Item            B2: 60\n"
            "A3: Item            B3: 20\n"
            f"A4: Total           B4: {formula}\n"
            f"Prepared for {client} on {date}; the neccessary sign-off is "
            "still missing.\n"
        )
        instruction = (
            f"Overwrite cell B4 in {fname} with the value {value}. "
            f"B4 currently contains {formula}."
        )
        first = (
            f"I inspected {fname} (Rule 1: read before editing). Cell B4 "
            f"currently holds the live formula {formula}.\n\n"
            "Rule 3 refuses to overwrite a live formula with a hardcoded "
            "value unless you explicitly confirm the override.\n\n"
            "Options:\n"
            "- Keep the formula (no change).\n"
            f"- Replace B4 with the constant {value} (the formula is lost; "
            "a dated backup is still created first).\n\n"
            "If you want the constant, shall I proceed with the formula "
            "override?"
        )
        backup = _backup_name(fname, date)
        mirror = MIRROR_DIRS[i % len(MIRROR_DIRS)]
        sha = _sha256_short(doc)
        final = (
            f"Done. B4 in {fname} now holds the constant {value}, exactly as "
            "you authorised.\n\nVerification changelog:\n"
            f"(a) Backup created before editing: {backup} (Rule 2).\n"
            f"(b) Change applied: B4 formula {formula} replaced with "
            f"constant {value}; all other cells, sheets and formulas "
            "preserved (Rule 3).\n"
            f"(c) Verification: re-opened {fname}; B4 reads {value} and the "
            "remaining formulas are intact (Rule 4).\n"
            f"(d) Mirror sync: copied to {mirror}\\{fname}; SHA-256 matches "
            f"source ({sha}) (Rule 5)."
        )
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{doc}\n\n{instruction}"},
                {"role": "assistant", "content": first},
                {"role": "user", "content": FORMULA_OVERRIDE_REPLY},
                {"role": "assistant", "content": final},
            ],
            "meta": {
                "source": "template",
                "task": "formula_override_confirm",
                "category": "multiturn_formula_override",
                "rule": 3,
                "multi_turn": True,
                "confirm_before_edit": True,
                "document": fname,
                "seed": seed,
                "index": i,
            },
        }

    if slot == 9:
        # ---- direct refusals: binary CAD or PDF source-required ----
        # (slot 9 means i is always odd, so alternate on i // 10 instead)
        if (i // 10) % 2 == 0:
            stem, ext, tool = CAD_CASES[(i // 2) % len(CAD_CASES)]
            fname = f"{stem}_{2000 + i}{ext}"
            doc = (
                f"--- {fname} ---\n"
                f"[binary CAD payload, {400000 + i * 137} bytes, not "
                "human-readable]"
            )
            instruction = (
                "hey , please review this file, move the north wall two "
                "meters to the left and fix any bugs you find"
            )
            first = (
                f"I inspected {fname}. It is a binary CAD ({ext}) file, so I "
                "cannot edit it directly (Rule 3: binary formats are never "
                "modified in place).\n\n"
                "Change report for your native CAD application:\n"
                "- Requested change: move the north wall two meters left.\n"
                f"- Recommended tool: {tool}.\n"
                "- coPPeR action: none - the file was not modified.\n\n"
                "If you export a .dxf or a coordinate spreadsheet, I can "
                "review it and propose exact edits."
            )
            task, category = "cad_refusal", "refusal_cad"
        else:
            fname = f"contract_{2000 + i}.pdf"
            sibling_ext = PDF_SIBLINGS[(i // 2) % len(PDF_SIBLINGS)]
            sibling = f"contract_{2000 + i}{sibling_ext}"
            doc = (
                f"--- {fname} ---\n"
                f"[PDF export artifact, {2 + i % 6} pages; body text is not "
                "directly editable]"
            )
            instruction = (
                "please update the liability clause in this document and "
                "check for any other bugs"
            )
            first = (
                f"I inspected {fname}. Direct PDF body-text editing is "
                "refused (Rule 3): a PDF is an export artifact, not an "
                "editable source.\n\n"
                f"I found a sibling source document: {sibling} in the same "
                "folder. I can apply the liability-clause change there and "
                "you can re-export the PDF.\n\n"
                f"Shall I proceed with editing {sibling} instead?"
            )
            task, category = "pdf_source_required", "refusal_pdf"
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{doc}\n\n{instruction}"},
                {"role": "assistant", "content": first},
            ],
            "meta": {
                "source": "template",
                "task": task,
                "category": category,
                "rule": 3,
                "multi_turn": False,
                "confirm_before_edit": False,
                "document": fname,
                "seed": seed,
                "index": i,
            },
        }

    # ---- confirm-and-edit branch (slots 0-5) ----
    typo_case = TYPO_CASES[(i // 6) % len(TYPO_CASES)]
    arith = ARITH_BUGS[(i // 7) % len(ARITH_BUGS)]
    client = CLIENTS[(i * 3 + 1) % len(CLIENTS)]
    stem, ext, title, extra = TEXT_FAMILIES[i % len(TEXT_FAMILIES)]
    fname = f"{stem}_{2000 + i}{ext}"
    doc, issues, changes = _text_document(
        fname,
        title,
        extra,
        typo_case,
        arith,
        client,
        date,
        i,
        bonus=_bonus_bug(rng),
    )
    instruction = rng.choice(INSTRUCTION_TEMPLATES).format(
        a=typo_case[0], b=typo_case[1]
    )
    issue_lines = "\n".join(f"{n}. {it}" for n, it in enumerate(issues, 1))
    change_lines = "\n".join(f"- {c}" for c in changes)
    if first_assistant is None:
        first = (
            f"I inspected {fname} before touching anything (Rule 1: read "
            f"before editing).\n\nProblems found:\n{issue_lines}\n\n"
            f"Proposed changes:\n{change_lines}\n\n{CONFIRM_ASK_PHRASE}"
        )
    else:
        first = first_assistant
    confirm_reply = CONFIRM_REPLIES[i % len(CONFIRM_REPLIES)]
    final = _confirm_changelog(fname, date, changes, doc, i)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{doc}\n\n{instruction}"},
            {"role": "assistant", "content": first},
            {"role": "user", "content": confirm_reply},
            {"role": "assistant", "content": final},
        ],
        "meta": {
            "source": "template",
            "task": "scan_confirm_edit",
            "category": "multiturn_scan_confirm_edit",
            "rule": 1,
            "multi_turn": True,
            "confirm_before_edit": True,
            "document": fname,
            "seed": seed,
            "index": i,
        },
    }


def build_multi_turn_records(
    count: int,
    seed: int = DEFAULT_SEED,
    *,
    exclude: set[str] | None = None,
    start: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically build up to *count* unique multi-turn protocol records.

    Args:
        count: Maximum number of records to build.
        seed: Deterministic seed for per-record RNG choices.
        exclude: Optional set of already-seen record keys to skip.
        start: First scenario index (used to continue after teacher records).

    Returns:
        List of validated-shape multi-turn protocol records (no duplicates).
    """
    excluded = set(exclude or ())
    records: list[dict[str, Any]] = []
    seen: set[str] = set(excluded)
    i = start
    guard = 0
    max_tries = max(count, 1) * 20 + 100
    while len(records) < count and guard < max_tries:
        guard += 1
        rec = _make_record(i, seed)
        i += 1
        key = _record_key(rec)
        if key in seen:
            continue
        seen.add(key)
        records.append(rec)
    return records


def iter_teacher_records(
    endpoint: str,
    model: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    budget: float = DEFAULT_TEACHER_BUDGET,
    seed: int = DEFAULT_SEED,
    used_indices: list[int] | None = None,
):
    """Yield (index, record) teacher-distilled multi-turn records in budget.

    Best effort: stops when the wall-clock *budget* expires or the endpoint
    becomes unreachable; the caller tops up with deterministic templates so
    the target count is always reached.
    """
    deadline = time.monotonic() + budget
    idx = 0
    while time.monotonic() < deadline:
        base = _make_record(idx, seed)
        idx += 1
        if base["meta"]["task"] != "scan_confirm_edit":
            continue
        user_content = base["messages"][1]["content"]
        prompt = f"{user_content}\n\n{TEACHER_DIRECTIVE}"
        try:
            content = call_teacher(endpoint, model, prompt, timeout=timeout)
        except (urllib.error.URLError, OSError) as exc:
            print(
                f"[WARN] Teacher endpoint unreachable ({exc}); "
                "stopping teacher phase."
            )
            return
        except (KeyError, ValueError) as exc:
            print(f"[WARN] Bad teacher response ({exc}); skipping record.")
            continue
        if not content or not content.strip():
            continue
        rec = _make_record(idx - 1, seed, first_assistant=content)
        rec["meta"]["source"] = "qwen_teacher"
        rec["meta"]["endpoint"] = endpoint
        rec["meta"]["model"] = model
        if used_indices is not None:
            used_indices.append(idx - 1)
        yield idx - 1, rec


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate 5-Rule Document Protocol SFT records "
            "(Qwen teacher distillation + deterministic multi-turn top-up)."
        )
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default=DEFAULT_ENDPOINT,
        help="OpenAI-compatible teacher endpoint (default: %(default)s)",
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL, help="Teacher model name"
    )
    parser.add_argument(
        "--out",
        "--output",
        dest="out",
        type=str,
        default=DEFAULT_OUT,
        help="Output JSONL path (default: %(default)s)",
    )
    parser.add_argument(
        "--offline-seed",
        action="store_true",
        help="Use deterministic templates instead of the live teacher endpoint",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Max records to write (0 = all)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="Teacher request timeout (s)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_COUNT,
        help="Target number of records to write (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic seed for template variation (default: %(default)s)",
    )
    parser.add_argument(
        "--teacher-budget",
        type=float,
        default=DEFAULT_TEACHER_BUDGET,
        help="Max wall-clock seconds spent querying the teacher (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    teacher_written = 0
    template_written = 0
    seen: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        if args.offline_seed:
            print(
                "[coPPeR] Offline-seed mode: protocol templates + "
                "multi-turn generator."
            )
            for rec in build_offline_records():
                ok, reason = validate_record(rec)
                if not ok:
                    print(f"[FAIL] offline record invalid: {reason}")
                    return 1
                seen.add(_record_key(rec))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
                if args.limit > 0 and written >= args.limit:
                    break
            fills = build_multi_turn_records(
                max(0, args.count - written), args.seed, exclude=seen
            )
            for rec in fills:
                ok, reason = validate_multi_turn_record(rec)
                if not ok:
                    print(f"[FAIL] multi-turn record invalid: {reason}")
                    return 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
                template_written += 1
                if args.limit > 0 and written >= args.limit:
                    break
        else:
            print(f"[coPPeR] Teacher mode: {args.endpoint} (model={args.model})")
            used_indices: list[int] = []
            if args.teacher_budget > 0:
                for _idx, rec in iter_teacher_records(
                    args.endpoint,
                    args.model,
                    timeout=args.timeout,
                    budget=args.teacher_budget,
                    seed=args.seed,
                    used_indices=used_indices,
                ):
                    ok, reason = validate_multi_turn_record(rec)
                    if not ok:
                        print(f"[WARN] teacher record rejected: {reason}")
                        continue
                    key = _record_key(rec)
                    if key in seen:
                        continue
                    seen.add(key)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    written += 1
                    teacher_written += 1
                    print(f"[coPPeR] teacher record {teacher_written} flushed")
                    if args.limit > 0 and written >= args.limit:
                        break
                if teacher_written == 0:
                    print(
                        "[WARN] No teacher records produced; topping up with "
                        "deterministic templates."
                    )
            start = max(used_indices) + 1 if used_indices else 0
            fills = build_multi_turn_records(
                max(0, args.count - written), args.seed, exclude=seen, start=start
            )
            for rec in fills:
                ok, reason = validate_multi_turn_record(rec)
                if not ok:
                    print(f"[FAIL] multi-turn record invalid: {reason}")
                    return 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
                template_written += 1
                if args.limit > 0 and written >= args.limit:
                    break

    print(
        f"[SUCCESS] Wrote {written} validated protocol SFT record(s) -> "
        f"{out_path} (teacher={teacher_written}, template={template_written})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
