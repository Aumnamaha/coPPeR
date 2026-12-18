#!/usr/bin/env python3
r"""Generate 5-Rule Document Protocol SFT records for coPPeR-1B distillation.

Distills the 5-Rule Document Review & Editing Protocol from a local Qwen
teacher (OpenAI-compatible endpoint, default LM Studio at
``http://192.168.56.1:1234/v1``) into coPPeR SFT JSONL records.

Modes:
  --offline-seed   Deterministic template-based generation (no server needed).
                   Used by unit tests and offline CI.
  (default)        Query the teacher endpoint at --endpoint for each protocol
                   scenario, then validate + write every record.

Output schema (matches scripts/pack_dataset.py expectations):
  {"messages": [{"role": "system"|"user"|"assistant", "content": str}, ...],
   "meta": {...}}
Assistant messages may instead carry "tool_calls" instead of "content".
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_ENDPOINT = "http://192.168.56.1:1234/v1"
DEFAULT_MODEL = "qwen-35b"
DEFAULT_OUT = "data/sft/protocol_sft_qwen.jsonl"
DEFAULT_TIMEOUT = 120.0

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


# ---------------------------------------------------------------------------
# Teacher endpoint client
# ---------------------------------------------------------------------------


def call_teacher(
    endpoint: str,
    model: str,
    user_prompt: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """Query the OpenAI-compatible teacher endpoint and return the reply text."""
    url = endpoint.rstrip("/") + "/chat/completions"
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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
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
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 5-Rule Document Protocol SFT records (Qwen teacher distillation)."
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
    args = parser.parse_args(argv)

    if args.offline_seed:
        print("[coPPeR] Offline-seed mode: using deterministic protocol templates.")
        records = build_offline_records()
    else:
        print(f"[coPPeR] Teacher mode: {args.endpoint} (model={args.model})")
        try:
            records = build_teacher_records(
                args.endpoint, args.model, timeout=args.timeout
            )
        except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
            print(f"[FAIL] Teacher endpoint unreachable or bad response: {exc}")
            print("       Re-run with --offline-seed for deterministic generation.")
            return 1

    if args.limit > 0:
        records = records[: args.limit]

    # Validate every record before writing.
    invalid = 0
    for i, rec in enumerate(records):
        ok, reason = validate_record(rec)
        if not ok:
            invalid += 1
            print(f"[FAIL] record {i} invalid: {reason}")
    if invalid:
        print(f"[FAIL] {invalid} invalid record(s); not writing output.")
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"[SUCCESS] Wrote {len(records)} validated protocol SFT record(s) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
