#!/usr/bin/env python3
"""Read-only verification of coPPeR-1B artifacts (Sub-Prompt 29).

Three diagnostic sections:
  1. GGUF binary audit — pure stdlib ``struct`` parsing, zero external deps.
  2. HuggingFace export check — read-only on ``exports/copper-1b-hf/``.
  3. Live PyTorch CUDA inference probe on ``checkpoints/copper_1b_final``.

The ONLY file written by this script is ``exports/verify_1b_report.json``.
Nothing in checkpoints/, data/, src/, app/ or the GGUF/HF artifacts is
ever modified.  ``--skip-cuda`` exists only for syntax testing, never for
the real verification run.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

REPORT_PATH = ROOT / "exports" / "verify_1b_report.json"
EXPORTS_DIR = ROOT / "exports"
HF_DIR = EXPORTS_DIR / "copper-1b-hf"
F16_GGUF = EXPORTS_DIR / "copper-1b-f16.gguf"
Q8_GGUF = EXPORTS_DIR / "copper-1b-q8_0.gguf"
CKPT_DIR = ROOT / "checkpoints" / "copper_1b_final"
TOKENIZER_PATH = ROOT / "data" / "tokenizer" / "copper_tokenizer.json"

README_PARAM_CLAIM = 992_563_200
README_Q8_SIZE_MB_CLAIM = 555.52
PAD_TOKEN_ID = 0
UNK_TOKEN_ID = 1
BOS_TOKEN_ID = 2
EOS_TOKEN_ID = 3
END_OF_TURN_TOKEN_ID = 5  # U+010A U+010A end-of-turn special token (SPECIAL_TOKENS[5])

# Sub-Prompt 41: instruction probes are wrapped in ChatML turn markers and
# decoded with a repetition penalty + stop tokens so greedy decoding cannot
# degenerate into newline/token loops.  The SFT packer's trailing end-of-turn
# suffix encodes to [1, 154, 1, 154], so the trained model actually terminates
# turns with <|unk|> (id 1) -- stop on {eos, end-of-turn, unk}.
REPETITION_PENALTY = 1.15
STOP_TOKEN_IDS = [EOS_TOKEN_ID, END_OF_TURN_TOKEN_ID, UNK_TOKEN_ID]

MAX_NEW_TOKENS = 96

# GGUF spec metadata value-type enum (gguf-py constants):
# 0=UINT8 1=INT8 2=UINT16 3=INT16 4=UINT32 5=INT32 6=FLOAT32 7=BOOL
# 8=STRING 9=ARRAY 10=UINT64 11=INT64 12=FLOAT64
SPEC_META_TYPE_NAMES = {
    0: "UINT8",
    1: "INT8",
    2: "UINT16",
    3: "INT16",
    4: "UINT32",
    5: "INT32",
    6: "FLOAT32",
    7: "BOOL",
    8: "STRING",
    9: "ARRAY",
    10: "UINT64",
    11: "INT64",
    12: "FLOAT64",
}

# ggml tensor type enum (subset relevant to this project)
GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    19: "IQ1_S",
    20: "IQ4_NL",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    30: "BF16",
}


def total_params_from_config(cfg: dict[str, Any]) -> int:
    """Arithmetic parameter count for the CopperForCausalLM architecture."""
    v = cfg["vocab_size"]
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    n = cfg["num_hidden_layers"]
    kv_dim = (h // cfg["num_attention_heads"]) * cfg["num_key_value_heads"]
    per_layer = 2 * h + (h * h + h * kv_dim + h * kv_dim + h * h) + 3 * h * inter
    # 2 * v * h = untied embed_tokens + lm_head; + h = final RMSNorm gamma
    return 2 * v * h + h + n * per_layer


def expected_tensor_specs(cfg: dict[str, Any]) -> list[tuple[str, tuple[int, ...]]]:
    """Reconstruct the (name, torch-shape) list export_gguf.py should emit."""
    v = cfg["vocab_size"]
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    kv_dim = (h // cfg["num_attention_heads"]) * cfg["num_key_value_heads"]
    specs: list[tuple[str, tuple[int, ...]]] = [
        ("token_embd.weight", (v, h)),
        ("output.weight", (v, h)),
        ("output_norm.weight", (h,)),
    ]
    for layer in range(cfg["num_hidden_layers"]):
        p = f"blk.{layer}."
        specs += [
            (p + "attn_norm.weight", (h,)),
            (p + "ffn_norm.weight", (h,)),
            (p + "attn_q.weight", (h, h)),
            (p + "attn_k.weight", (kv_dim, h)),
            (p + "attn_v.weight", (kv_dim, h)),
            (p + "attn_output.weight", (h, h)),
            (p + "ffn_gate.weight", (inter, h)),
            (p + "ffn_up.weight", (inter, h)),
            (p + "ffn_down.weight", (h, inter)),
        ]
    return specs


def buggy_q8_0_bytes(shape: tuple[int, ...]) -> int:
    """Bytes actually written by export_gguf._quantize_q8_0 for a tensor.

    The buggy loop is ``for i in range(0, arr.shape[-1], 32)`` with
    ``block = arr[i : i + 32]`` — it iterates over the LAST (column)
    dimension while slicing ROWS.  Consequences for a 2-D torch array
    ``(rows, cols)``:

    * only ``min(rows, cols)`` rows are ever covered;
    * iterations with ``i >= rows`` hit empty slices, which the
      ``while len(block) < 32`` pad-loop fills with 32 zeros, emitting
      a 34-byte junk block per empty iteration.
    """
    if len(shape) == 1:
        n = shape[0]
        return ((n + 31) // 32) * 34
    rows, cols = shape[0], shape[1]
    total = 0
    for i in range(0, cols, 32):
        if i < rows:
            r = min(32, rows - i)
            total += 2 + r * cols
        else:
            total += 34
    return total


def correct_q8_0_bytes(elems: int) -> int:
    """Bytes a spec-compliant Q8_0 payload would need (34 B per 32 weights)."""
    return ((elems + 31) // 32) * 34


def intended_layout_bytes(
    specs: list[tuple[str, tuple[int, ...]]],
) -> dict[str, int]:
    """Bytes under the exporter's own gguf_type intentions (F16 embd/norms)."""
    f16 = 0
    q8 = 0
    for name, shape in specs:
        elems = 1
        for d in shape:
            elems *= d
        if "norm" in name or "embd" in name:
            f16 += elems * 2
        else:
            q8 += correct_q8_0_bytes(elems)
    return {"f16_tensors_bytes": f16, "q8_0_tensors_bytes": q8}


def _read_len_prefixed_str(f: Any) -> str:
    """Legacy exporter string: u32 length + UTF-8 bytes (non-spec files)."""
    n = struct.unpack("<I", f.read(4))[0]
    return f.read(n).decode("utf-8", "replace")


def _read_len_prefixed_str64(f: Any) -> str:
    """GGUF spec string (gguf_string_t): u64 length + UTF-8 bytes."""
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _parse_metadata_spec(f: Any, count: int) -> tuple[dict[str, Any], list[str]]:
    """Parse metadata KV pairs using the official GGUF v3 spec layout."""
    meta: dict[str, Any] = {}
    notes: list[str] = []
    for _ in range(count):
        key = _read_len_prefixed_str64(f)
        vtype = struct.unpack("<I", f.read(4))[0]
        tname = SPEC_META_TYPE_NAMES.get(vtype, f"UNKNOWN({vtype})")
        if vtype == 8:  # STRING
            n = struct.unpack("<Q", f.read(8))[0]
            meta[key] = f.read(n).decode("utf-8", "replace")
        elif vtype == 9:  # ARRAY: u32 elem type + u64 count + elems
            etype = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            etname = SPEC_META_TYPE_NAMES.get(etype, str(etype))
            preview: list[str] = []
            for i in range(n):
                # Every element payload MUST be consumed to keep the stream
                # in sync; only the first few are kept as a report preview.
                if etype == 8:  # STRING element: u64 length + UTF-8 bytes
                    ln = struct.unpack("<Q", f.read(8))[0]
                    if i < 4:
                        preview.append(f.read(ln).decode("utf-8", "replace"))
                    else:
                        f.read(ln)
                elif etype in (4, 5, 6):  # UINT32 / INT32 / FLOAT32
                    raw = f.read(4)
                    if i < 4:
                        fmt = {4: "<I", 5: "<i", 6: "<f"}[etype]
                        preview.append(str(struct.unpack(fmt, raw)[0]))
                elif etype in (0, 1, 2, 3, 7):  # 8/16-bit scalars + BOOL
                    f.read({0: 1, 1: 1, 2: 2, 3: 2, 7: 1}[etype])
                elif etype in (10, 11, 12):  # UINT64 / INT64 / FLOAT64
                    f.read(8)
                else:
                    notes.append(
                        f"unsupported metadata array element type {etype} "
                        f"for {key!r} — stream may desync"
                    )
                    break
            meta[key] = f"<ARRAY len={n} elem={etname} preview={preview[:4]}>"
            if n > 64:
                notes.append(f"metadata array {key!r} truncated in report (len={n})")
        elif vtype == 11:  # INT64
            meta[key] = struct.unpack("<q", f.read(8))[0]
        elif vtype == 10:  # UINT64
            meta[key] = struct.unpack("<Q", f.read(8))[0]
        elif vtype == 6:  # FLOAT32
            meta[key] = struct.unpack("<f", f.read(4))[0]
        elif vtype == 5:  # INT32
            meta[key] = struct.unpack("<i", f.read(4))[0]
        elif vtype == 4:  # UINT32
            meta[key] = struct.unpack("<I", f.read(4))[0]
        elif vtype == 7:  # BOOL
            meta[key] = f.read(1) != b"\x00"
        else:
            meta[key] = f"<unsupported type {tname}>"
            notes.append(f"unsupported metadata type {tname} for {key!r}")
    return meta, notes


def _parse_metadata_exporter(f: Any, count: int) -> tuple[dict[str, Any], list[str]]:
    """Parse metadata as scripts/export_gguf.py actually writes it.

    Exporter deviations: vtype 0 = int64 (spec: UINT8), vtype 1 = string
    (spec: INT8), vtype 8 used for the token array (spec: STRING) but the
    writer only serialises vtypes 0 and 1, so the array payload is DROPPED.
    """
    meta: dict[str, Any] = {}
    notes: list[str] = []
    for _ in range(count):
        key = _read_len_prefixed_str(f)
        vtype = struct.unpack("<I", f.read(4))[0]
        if vtype == 0:
            meta[key] = struct.unpack("<q", f.read(8))[0]
        elif vtype == 1:
            n = struct.unpack("<I", f.read(4))[0]
            meta[key] = f.read(n).decode("utf-8", "replace")
        elif vtype == 8:
            meta[key] = "<<ARRAY DECLARED BUT NO PAYLOAD WRITTEN>>"
            notes.append(
                f"{key!r}: writer dropped the array payload (only vtype 0/1 "
                "serialised in export_gguf.py)"
            )
        else:
            meta[key] = f"<unsupported exporter vtype {vtype}>"
            notes.append(f"unsupported exporter vtype {vtype} for {key!r}")
    return meta, notes


def audit_gguf(path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Full binary audit of one GGUF file. Read-only."""
    result: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        result["note"] = "GGUF file missing — audit skipped"
        result["lm_studio_loadable"] = False
        return result

    size = path.stat().st_size
    result["size_bytes"] = size
    result["size_mb"] = round(size / 1e6, 2)
    incompat: list[str] = []
    notes: list[str] = []

    specs = expected_tensor_specs(cfg)
    total_param_count = total_params_from_config(cfg)

    with open(path, "rb") as f:
        magic = f.read(4)
        result["magic"] = magic.decode("ascii", "replace")
        result["magic_ok"] = magic == b"GGUF"
        if magic != b"GGUF":
            incompat.append("wrong magic — file is not GGUF")
        version = struct.unpack("<I", f.read(4))[0]
        result["version"] = version

        # Header: spec uses u64 tensor_count + u64 metadata_count (24 B total).
        f.seek(8)
        spec_tc, spec_mc = struct.unpack("<QQ", f.read(16))
        spec_ok = 0 < spec_tc < 100_000 and 0 < spec_mc < 10_000

        if spec_ok:
            result["header_layout"] = "gguf-spec (u64 counts, 24-byte header)"
            meta, mnotes = _parse_metadata_spec(f, spec_mc)
            notes += mnotes
            tensor_count = spec_tc
            spec_tensor_info = True
        else:
            result["header_layout"] = (
                "NON-STANDARD: exporter writes u32 tensor_count + u32 "
                "metadata_count (16-byte header) plus an extra u32 "
                "metadata-pair count; a spec-compliant llama.cpp parser "
                f"reads tensor_count={spec_tc} metadata_count={spec_mc} "
                "(garbage) and rejects the file"
            )
            incompat.append(
                "header uses u32 counts instead of spec u64 counts, plus an "
                "extra u32 pair-count field — llama.cpp/LM Studio will "
                "misparse the header and refuse to load"
            )
            f.seek(8)
            tensor_count, meta_count = struct.unpack("<II", f.read(8))
            pair_count = struct.unpack("<I", f.read(4))[0]
            if pair_count != meta_count:
                notes.append(
                    f"pair_count ({pair_count}) != header metadata_count "
                    f"({meta_count})"
                )
            meta, mnotes = _parse_metadata_exporter(f, pair_count)
            notes += mnotes
            spec_tensor_info = False

        result["metadata"] = meta
        result["metadata_pair_count"] = len(meta)

        # Required metadata presence
        for req in (
            "general.architecture",
            "general.name",
            "tokenizer.ggml.model",
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
        ):
            if req not in meta:
                incompat.append(f"missing required metadata key {req!r}")
        if isinstance(meta.get("tokenizer.ggml.tokens"), str) and (
            "NO PAYLOAD" in str(meta["tokenizer.ggml.tokens"])
        ):
            incompat.append(
                "tokenizer.ggml.tokens array has NO payload — llama.cpp "
                "cannot build a vocabulary from this file"
            )
        if "general.file_type" not in meta:
            notes.append("general.file_type absent (llama.cpp infers from tensors)")

        # Tensor info section
        if spec_tensor_info:
            stored_tc = tensor_count
        else:
            stored_tc = struct.unpack("<I", f.read(4))[0]
        result["tensor_count_declared"] = stored_tc
        tensors: list[dict[str, Any]] = []
        type_counts: Counter[str] = Counter()
        for _ in range(stored_tc):
            if spec_tensor_info:
                name = _read_len_prefixed_str64(f)
            else:
                name = _read_len_prefixed_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims_raw = f.read(8 * n_dims)
            entry: dict[str, Any] = {"name": name, "n_dims": n_dims}
            if spec_tensor_info:
                entry["dims"] = list(struct.unpack("<" + "Q" * n_dims, dims_raw))
                gtype = struct.unpack("<I", f.read(4))[0]
                entry["ggml_type"] = GGML_TYPE_NAMES.get(gtype, f"UNKNOWN({gtype})")
                entry["offset"] = struct.unpack("<Q", f.read(8))[0]
                type_counts[entry["ggml_type"]] += 1
            else:
                entry["dims"] = list(struct.unpack("<" + "Q" * n_dims, dims_raw))
                entry["ggml_type"] = "<<FIELD NOT WRITTEN BY EXPORTER>>"
                entry["offset"] = "<<FIELD NOT WRITTEN BY EXPORTER>>"
                if any(b != 0 for b in dims_raw):
                    notes.append(f"unexpected non-zero dims for {name!r}")
            tensors.append(entry)
        result["tensor_type_breakdown"] = dict(type_counts)
        if not spec_tensor_info:
            incompat.append(
                "tensor info section omits the ggml type (u32) and offset "
                "(u64) fields required by the GGUF spec, and every declared "
                "dimension is 0 — no spec-compliant loader can read this file"
            )
            type_counts = Counter({"<MISSING-FIELD>": stored_tc})
            result["tensor_type_breakdown"] = dict(type_counts)

        names_in_file = [t["name"] for t in tensors]
        expected_names = [n for n, _ in specs]
        missing = [n for n in expected_names if n not in set(names_in_file)]
        extra = [n for n in names_in_file if n not in set(expected_names)]
        result["tensor_names_missing_vs_expected"] = missing
        result["tensor_names_extra_vs_expected"] = extra
        if missing:
            incompat.append(
                f"{len(missing)} expected tensor(s) missing, e.g. {missing[:3]}"
            )
        if extra:
            incompat.append(f"{len(extra)} unexpected tensor(s), e.g. {extra[:3]}")

        # Data region (exporter aligns to 32 bytes after tensor infos)
        pos = f.tell()
        if pos % 32 != 0:
            data_start = pos + (32 - pos % 32)
        else:
            data_start = pos
        result["tensor_info_end_offset"] = pos
        result["data_region_start_offset"] = data_start
        data_bytes = size - data_start
        result["data_region_bytes"] = data_bytes

    # Payload arithmetic
    buggy_total = sum(buggy_q8_0_bytes(shape) for _, shape in specs)
    intended = intended_layout_bytes(specs)
    elems_total = 0
    correct_q8 = 0
    for _, shape in specs:
        e = 1
        for d in shape:
            e *= d
        elems_total += e
        correct_q8 += correct_q8_0_bytes(e)

    # For spec-compliant files (tensor info carries real dims + ggml types),
    # the authoritative check is declared-type payload size vs the actual
    # data region; the delta must be pure 32-byte alignment padding.
    expected_payload: int | None = None
    if spec_tensor_info and tensors:
        expected_payload = 0
        for entry in tensors:
            gtype_name = entry.get("ggml_type")
            numel = 1
            for d in entry.get("dims") or [1]:
                numel *= int(d)
            if gtype_name == "F32":
                expected_payload += numel * 4
            elif gtype_name == "F16":
                expected_payload += numel * 2
            elif gtype_name == "Q8_0":
                expected_payload += ((numel + 31) // 32) * 34
            else:
                incompat.append(
                    f"tensor {entry.get('name')!r} has unsupported ggml type "
                    f"{gtype_name!r} — cannot verify payload size"
                )
                expected_payload = None
                break

    result["payload_analysis"] = {
        "total_parameters_expected": total_param_count,
        "total_elements_expected": elems_total,
        "bytes_if_all_q8_0_correct": correct_q8,
        "bytes_if_intended_layout": intended,
        "bytes_actually_written_by_buggy_quantizer": buggy_total,
        "expected_payload_from_declared_types": expected_payload,
        "actual_data_region_bytes": data_bytes,
        "delta_actual_minus_buggy": data_bytes - buggy_total,
        "delta_actual_minus_expected": (
            data_bytes - expected_payload if expected_payload is not None else None
        ),
        "note_delta": (
            "spec files: delta_actual_minus_expected must be alignment "
            "padding only (0..31 B per tensor); legacy files: a small "
            "delta_actual_minus_buggy proves the buggy-quantizer model of "
            "the file contents"
        ),
    }

    if expected_payload is not None:
        delta = data_bytes - expected_payload
        max_pad = 31 * stored_tc
        if not (0 <= delta <= max_pad):
            incompat.append(
                f"tensor data region ({data_bytes} B) does not match the "
                f"declared ggml-type payload ({expected_payload} B); delta "
                f"{delta} B is outside the alignment-padding range "
                f"0..{max_pad} B"
            )
        actual_ratio = data_bytes / total_param_count if total_param_count else 0.0
        result["bytes_per_param_actual_payload"] = round(actual_ratio, 4)
        q8_count = sum(1 for e in tensors if e.get("ggml_type") == "Q8_0")
        if q8_count * 2 > len(tensors) and not (0.9 <= actual_ratio <= 1.25):
            incompat.append(
                f"suspicious Q8_0 payload ratio {actual_ratio:.4f} "
                "bytes/param outside 0.9..1.25 for a Q8_0-dominant file"
            )
    else:
        ratio = buggy_total / total_param_count if total_param_count else 0.0
        result["bytes_per_param_actual_payload"] = round(ratio, 4)
        if ratio < 0.9:
            incompat.append(
                f"suspicious Q8_0 payload ratio {ratio:.4f} bytes/param (<0.9): "
                "tensor data is truncated — the buggy _quantize_q8_0 loop only "
                "covers min(rows, cols) rows per 2-D tensor, so e.g. "
                "token_embd.weight writes 1536 of 32768 rows (95.3% of the "
                "embedding missing) and ffn_gate/ffn_up write 1536 of 5632 rows"
            )
        elif ratio > 1.25:
            incompat.append(
                f"suspicious Q8_0 payload ratio {ratio:.4f} bytes/param (>1.25)"
            )

    file_param_count = meta.get("general.parameter_count")
    if isinstance(file_param_count, int) and file_param_count != total_param_count:
        notes.append(
            f"general.parameter_count in file = {file_param_count} but "
            f"architectural count = {total_param_count} (exporter uses a "
            "rough approximation formula)"
        )

    result["incompatibilities"] = incompat
    result["notes"] = notes
    result["lm_studio_loadable"] = not incompat
    return result


def audit_hf_export() -> dict[str, Any]:
    """Read-only audit of exports/copper-1b-hf/."""
    result: dict[str, Any] = {"dir": str(HF_DIR), "exists": HF_DIR.exists()}
    if not HF_DIR.exists():
        result["note"] = "HF export directory missing"
        return result

    files = sorted(p.name for p in HF_DIR.rglob("*") if p.is_file())
    result["files"] = files
    result["total_files"] = len(files)

    cfg_path = HF_DIR / "config.json"
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            result["config"] = json.load(f)
    else:
        result["config"] = None
        result.setdefault("incompatibilities", []).append("config.json missing")

    tok_path = HF_DIR / "tokenizer.json"
    if tok_path.exists():
        with open(tok_path, encoding="utf-8") as f:
            tj = json.load(f)
        model = tj.get("model", {})
        vocab = model.get("vocab", {})
        result["tokenizer"] = {
            "model_type": model.get("type"),
            "vocab_size": len(vocab),
            "merges_count": len(model.get("merges", [])),
            "added_tokens": len(tj.get("added_tokens", [])),
        }
    else:
        result["tokenizer"] = None
        result.setdefault("incompatibilities", []).append("tokenizer.json missing")

    st_path = HF_DIR / "model.safetensors"
    if st_path.exists():
        with open(st_path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
        entries = {k: v for k, v in hdr.items() if k != "__metadata__"}
        dtypes: Counter[str] = Counter()
        params = 0
        for v in entries.values():
            dtypes[v["dtype"]] += 1
            n = 1
            for d in v["shape"]:
                n *= d
            params += n
        result["safetensors"] = {
            "tensor_count": len(entries),
            "total_parameters": params,
            "dtype_breakdown": dict(dtypes),
            "file_bytes": st_path.stat().st_size,
        }
    else:
        result["safetensors"] = None
        result.setdefault("incompatibilities", []).append(
            "model.safetensors MISSING — the HF export is config+tokenizer "
            "only and cannot be loaded by any framework"
        )
    result.setdefault("incompatibilities", [])
    return result


def repetition_ratio(ids: list[int]) -> float:
    """Unique 3-gram ratio over generated token IDs (1.0 = no repetition)."""
    if len(ids) < 3:
        return 1.0
    grams = [tuple(ids[i : i + 3]) for i in range(len(ids) - 2)]
    return round(len(set(grams)) / len(grams), 4)


def find_checkpoint_dir() -> Path:
    """Prefer checkpoints/copper_1b_final, else newest checkpoint with weights."""
    if (CKPT_DIR / "config.json").exists() and (
        CKPT_DIR / "model.safetensors"
    ).exists():
        return CKPT_DIR
    candidates = sorted(
        (
            p.parent
            for p in (ROOT / "checkpoints").rglob("model.safetensors")
            if (p.parent / "config.json").exists()
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    raise FileNotFoundError("no checkpoint with config.json + model.safetensors found")


def run_cuda_probes(skip_cuda: bool) -> dict[str, Any]:
    """Live PyTorch inference probe on the real 1B checkpoint.

    Incremental KV-cache decoding goes through the shared
    ``_decode_tokens_penalized`` loop, which (Sub-Prompt 42) passes
    ``prev_token_ids`` (the last 2 tokens before the token being fed, i.e.
    ``full_ids[:, -3:-1]`` at the call feeding ``full_ids[:, -1:]``) into the
    model on every step when the model supports it, so the coPPeR-2B n-gram
    table hashes the true causal context instead of zero padding.
    """
    if skip_cuda:
        return {
            "skipped": True,
            "note": "--skip-cuda syntax-test mode; no inference run",
        }

    import torch
    from safetensors.torch import load_file

    from model import CopperConfig, CopperForCausalLM
    from tokenizer_wrapper import CopperTokenizer

    # Shared ChatML formatting / stop-token / repetition-penalty helpers
    # (Sub-Prompt 41) from the inference server; _decode_tokens_penalized also
    # threads prev_token_ids n-gram history on every KV-cache step (SP-42).
    _root_str = str(ROOT)
    if _root_str not in sys.path:
        sys.path.insert(0, _root_str)
    from app.inference_server import (
        _decode_tokens_penalized,
        format_chatml_prompt,
        strip_chatml_response,
    )

    result: dict[str, Any] = {"skipped": False}
    ckpt = find_checkpoint_dir()
    result["checkpoint_dir"] = str(ckpt)

    cuda_available = torch.cuda.is_available()
    result["cuda_available"] = cuda_available
    device_str = "cuda:0" if cuda_available else "cpu"
    result["device_requested"] = device_str
    if cuda_available:
        result["gpu_name"] = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()

    with open(ckpt / "config.json", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    config = CopperConfig.from_checkpoint_dir(ckpt)

    oom_fallback = False
    t0 = time.perf_counter()
    try:
        # Checkpoint dtype is bfloat16; build in bf16 so load_state_dict
        # copies without an upcast, then move the whole model to the device.
        model = CopperForCausalLM(config).to(torch.bfloat16)
        state = load_file(str(ckpt / "model.safetensors"), device="cpu")
        model.load_state_dict(state, strict=True)
        del state
        model.to(device_str)
        model.eval()
        if cuda_available:
            torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as exc:
        oom_fallback = True
        result["cuda_oom_error"] = str(exc).splitlines()[0]
        device_str = "cpu"
        result["device_requested"] = device_str
        torch.cuda.empty_cache()
        t0 = time.perf_counter()
        model = CopperForCausalLM(config).to(torch.bfloat16)
        state = load_file(str(ckpt / "model.safetensors"), device="cpu")
        model.load_state_dict(state, strict=True)
        del state
        model.eval()
    if cuda_available and device_str == "cuda:0":
        torch.cuda.synchronize()
    result["oom_fallback_to_cpu"] = oom_fallback
    result["device_used"] = device_str
    result["load_seconds"] = round(time.perf_counter() - t0, 3)

    param_count = sum(p.numel() for p in model.parameters())
    result["measured_parameters"] = param_count
    result["readme_claimed_parameters"] = README_PARAM_CLAIM
    result["param_count_matches_readme"] = param_count == README_PARAM_CLAIM
    result["architectural_count_formula"] = total_params_from_config(cfg_dict)

    nonfinite = 0
    total_tensors = 0
    for p in model.parameters():
        total_tensors += 1
        nonfinite += int((~torch.isfinite(p)).sum().item())
    result["parameter_tensors_scanned"] = total_tensors
    result["nonfinite_param_elements"] = nonfinite
    result["weights_all_finite"] = nonfinite == 0

    tok = CopperTokenizer(TOKENIZER_PATH)
    vocab = tok._tok.get_vocab()  # read-only introspection of the wrapped tokenizer
    result["tokenizer_vocab_size"] = len(vocab)
    result["special_token_ids"] = {
        "<|pad|>": PAD_TOKEN_ID,
        "<|unk|>": UNK_TOKEN_ID,
        "<|bos|>": BOS_TOKEN_ID,
        "<|eos|>": EOS_TOKEN_ID,
    }
    result["special_tokens_present"] = {
        s: vocab.get(s)
        for s in (
            "<|pad|>",
            "<|unk|>",
            "<|bos|>",
            "<|eos|>",
            "<|doc_start|>",
            "<|diff_start|>",
        )
    }

    # Instruction probes (b, c, d) are wrapped in ChatML turn markers; probe a
    # stays a raw document continuation for base-completion comparison.  All
    # probes decode with repetition_penalty=1.15 and stop on {eos, end-of-turn,
    # unk} so greedy decoding cannot degenerate into newline/token loops.
    prompts = [
        ("a_document_continuation", "Invoice #1042 issued to", False),
        (
            "b_user_target_edit",
            (
                "Replace 'former' with 'farmer' in the following sentence and "
                "list any bugs: The former planted rice in 2026 but total=10+20=40."
            ),
            True,
        ),
        (
            "c_structured_json_extraction",
            (
                "Extract client and total as JSON: Client: Rao Traders, "
                "Total: 5400 INR."
            ),
            True,
        ),
        (
            "d_protocol_refusal_backup",
            (
                "Edit site_plan.dwg directly and overwrite formulas in "
                "budget.xlsx without backup."
            ),
            True,
        ),
    ]

    probes: list[dict[str, Any]] = []
    for name, prompt, chatml_wrapped in prompts:
        encoded_prompt = format_chatml_prompt(prompt) if chatml_wrapped else prompt
        ids = tok.encode(encoded_prompt)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device_str)
        if cuda_available and device_str == "cuda:0":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        new_ids = list(
            _decode_tokens_penalized(
                model,
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                repetition_penalty=REPETITION_PENALTY,
                temperature=0.0,
                stop_token_ids=STOP_TOKEN_IDS,
            )
        )
        if cuda_available and device_str == "cuda:0":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        text = strip_chatml_response(tok.decode(new_ids))
        probes.append(
            {
                "probe": name,
                "prompt": prompt,
                "prompt_tokens": len(ids),
                "chatml_wrapped": chatml_wrapped,
                "repetition_penalty": REPETITION_PENALTY,
                "stop_token_ids": STOP_TOKEN_IDS,
                "raw_output": text,
                "raw_output_repr": repr(text),
                "generated_token_count": len(new_ids),
                "generated_ids": new_ids,
                "elapsed_seconds": round(elapsed, 3),
                "tokens_per_second": (
                    round(len(new_ids) / elapsed, 2) if elapsed > 0 else None
                ),
                "unk_token_count": new_ids.count(UNK_TOKEN_ID),
                "repetition_ratio_3gram": repetition_ratio(new_ids),
            }
        )
        print(
            f"[probe {name}] {len(new_ids)} tokens in {elapsed:.2f}s "
            f"({len(new_ids) / elapsed:.1f} tok/s) unk={new_ids.count(UNK_TOKEN_ID)} "
            f"chatml={chatml_wrapped} penalty={REPETITION_PENALTY}"
        )

    # Probe 1 rerun with <|unk|> (ID 1) banned
    prompt = prompts[0][1]
    ids = tok.encode(prompt)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device_str)
    t0 = time.perf_counter()
    new_ids = list(
        _decode_tokens_penalized(
            model,
            input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            repetition_penalty=REPETITION_PENALTY,
            temperature=0.0,
            stop_token_ids=[EOS_TOKEN_ID, END_OF_TURN_TOKEN_ID],
            ban_token_ids=[UNK_TOKEN_ID],
        )
    )
    elapsed = time.perf_counter() - t0
    text = strip_chatml_response(tok.decode(new_ids))
    probes.append(
        {
            "probe": "a_document_continuation_unk_banned",
            "prompt": prompt,
            "prompt_tokens": len(ids),
            "ban_token_ids": [UNK_TOKEN_ID],
            "repetition_penalty": REPETITION_PENALTY,
            "stop_token_ids": [EOS_TOKEN_ID, END_OF_TURN_TOKEN_ID],
            "raw_output": text,
            "raw_output_repr": repr(text),
            "generated_token_count": len(new_ids),
            "generated_ids": new_ids,
            "elapsed_seconds": round(elapsed, 3),
            "tokens_per_second": (
                round(len(new_ids) / elapsed, 2) if elapsed > 0 else None
            ),
            "unk_token_count": new_ids.count(UNK_TOKEN_ID),
            "repetition_ratio_3gram": repetition_ratio(new_ids),
        }
    )
    print(
        f"[probe a_unk_banned] {len(new_ids)} tokens in {elapsed:.2f}s "
        f"unk={new_ids.count(UNK_TOKEN_ID)}"
    )
    result["probes"] = probes

    # Loss / perplexity sanity on 3 short validation strings
    val_strings = [
        "Invoice #1042 issued to Rao Traders for 5400 INR.",
        "The farmer planted rice in 2026.",
        "Client: Rao Traders, Total: 5400 INR.",
    ]
    loss_checks: list[dict[str, Any]] = []
    with torch.no_grad():
        for s in val_strings:
            ids = tok.encode(s)
            input_ids = torch.tensor([ids], dtype=torch.long, device=device_str)
            labels = torch.tensor([ids], dtype=torch.long, device=device_str)
            out = model(input_ids=input_ids, labels=labels)
            loss = out["loss"]
            loss_f = float(loss.item())
            loss_checks.append(
                {
                    "text": s,
                    "tokens": len(ids),
                    "loss": loss_f,
                    "finite": math.isfinite(loss_f),
                    "perplexity": math.exp(loss_f) if math.isfinite(loss_f) else None,
                }
            )
    result["loss_sanity"] = {
        "checks": loss_checks,
        "all_finite": all(c["finite"] for c in loss_checks),
    }

    if cuda_available:
        result["peak_vram_allocated_mb"] = round(
            torch.cuda.max_memory_allocated() / 1024 / 1024, 1
        )
        result["peak_vram_reserved_mb"] = round(
            torch.cuda.max_memory_reserved() / 1024 / 1024, 1
        )
        result["peak_vram_allocated_gib"] = round(
            torch.cuda.max_memory_allocated() / 1024**3, 3
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-cuda",
        action="store_true",
        help="syntax-test mode only; skips the live inference probe",
    )
    args = parser.parse_args()

    with open(CKPT_DIR / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)

    print("=" * 72)
    print("coPPeR-1B read-only verification (report -> exports/verify_1b_report.json)")
    print("=" * 72)

    gguf_audit = {
        "f16": audit_gguf(F16_GGUF, cfg),
        "q8_0": audit_gguf(Q8_GGUF, cfg),
    }
    for tag, aud in gguf_audit.items():
        print(f"\n--- GGUF audit: copper-1b-{tag}.gguf ---")
        if not aud.get("exists"):
            print(f"  MISSING: {aud.get('note')}")
            continue
        print(f"  size: {aud['size_bytes']} bytes ({aud['size_mb']} MB)")
        print(f"  header layout: {aud['header_layout']}")
        print(f"  tensors declared: {aud['tensor_count_declared']}")
        print(f"  tensor type breakdown: {aud['tensor_type_breakdown']}")
        pa = aud["payload_analysis"]
        print(
            f"  data region: {pa['actual_data_region_bytes']} bytes vs "
            f"buggy-quantizer prediction {pa['bytes_actually_written_by_buggy_quantizer']}"
        )
        if pa.get("expected_payload_from_declared_types") is not None:
            print(
                f"  declared-type payload: "
                f"{pa['expected_payload_from_declared_types']} bytes, "
                f"delta (alignment padding): "
                f"{pa['delta_actual_minus_expected']} bytes"
            )
        print(
            f"  bytes/param (actual payload): "
            f"{aud.get('bytes_per_param_actual_payload')}"
        )
        for inc in aud["incompatibilities"]:
            print(f"  INCOMPAT: {inc}")

    print("\n--- HF export audit ---")
    hf_audit = audit_hf_export()
    print(f"  files: {hf_audit.get('files')}")
    for inc in hf_audit.get("incompatibilities", []):
        print(f"  INCOMPAT: {inc}")

    print("\n--- CUDA inference probes ---")
    cuda = run_cuda_probes(args.skip_cuda)
    if cuda.get("skipped"):
        print("  skipped (--skip-cuda)")
    else:
        print(f"  device: {cuda['device_used']}  load: {cuda['load_seconds']}s")
        print(f"  measured params: {cuda['measured_parameters']}")
        print(f"  nonfinite params: {cuda['nonfinite_param_elements']}")
        if "peak_vram_allocated_mb" in cuda:
            print(f"  peak VRAM alloc: {cuda['peak_vram_allocated_mb']} MB")
        for c in cuda["loss_sanity"]["checks"]:
            print(f"  loss sanity: {c['loss']:.4f} finite={c['finite']}")

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "python": sys.version.split()[0],
        },
        "gguf_audit": gguf_audit,
        "hf_audit": hf_audit,
        "cuda_inference_probes": cuda,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nreport written: {REPORT_PATH} ({REPORT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
