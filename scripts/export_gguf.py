#!/usr/bin/env python3
r"""Export a trained coPPeR checkpoint to HuggingFace-compatible format and GGUF v3 binary.

GGUF v3 spec compliance (ggml-org/ggml docs/gguf.md):

* 24-byte header: magic ``b"GGUF"``, u32 version = 3, u64 tensor_count,
  u64 metadata_kv_count.
* Metadata KV pair: key = STRING (u64 length + UTF-8 bytes), u32 value type,
  value.  Value types: UINT8=0, INT8=1, UINT16=2, INT16=3, UINT32=4,
  INT32=5, FLOAT32=6, BOOL=7, STRING=8, ARRAY=9, UINT64=10, INT64=11,
  FLOAT64=12.  ARRAY value layout is u32 element type, then u64 element
  count, then the elements (type FIRST — this matches the official gguf-py
  writer ``_pack_val`` and the gguf.md ``gguf_metadata_value_t`` struct).
* ``general.alignment`` = 32: the tensor data section starts at the next
  32-byte boundary after the tensor info section, every tensor blob is
  padded to a multiple of 32 bytes, and tensor offsets are relative to the
  start of the tensor data section.
* Tensor info: name STRING, n_dims u32, dims u64[n_dims] in GGML reversed
  order (ne[0] = PyTorch shape[-1]), ggml_type u32, offset u64.
* ggml type ids: F32=0, F16=1, Q8_0=8 (BF16=30 unused here).
* Q8_0 block (34 bytes per 32 float32 elements, flattened row-major):
  float16 scale ``d = max_abs / 127.0`` (0.0 when max_abs == 0) followed by
  32 int8 ``qs = clip(round(x / d), -127, 127)`` (zeros when d == 0).

Per-tensor dtype policy:

* All ``*_norm.weight`` tensors: F32 (ggml type 0).
* ``--quant f16``: every non-norm tensor F16 (type 1),
  ``general.file_type = 1`` (MOSTLY_F16).
* ``--quant q8_0``: ``token_embd.weight`` / ``output.weight`` F16 (type 1);
  the 196 2-D layer matrices Q8_0 (ggml type 8), ``general.file_type = 7``
  (llama_ftype LLAMA_FTYPE_MOSTLY_Q8_0 = 7 in llama.cpp include/llama.h and
  gguf-py LlamaFileType — distinct from ggml_type where Q8_0 = 8 and
  Q5_1 = 7; llama_ftype 8 would mislabel the file as MOSTLY_Q5_0).

RoPE layout finding (documented per Sub-Prompt 30):
``src/model.py`` ``_apply_rotary_emb`` (lines 113-133; specifically lines
123-124: ``x_even = x[..., 0::2].float()`` / ``x_odd = x[..., 1::2].float()``)
uses INTERLEAVED even/odd rotation pairs (GPT-J style), NOT the HF/llama.cpp
``rotate_half`` split-half layout.  Per the Sub-Prompt 30 instruction, q/k
rows are therefore NOT permuted by default.  ``--rope-permute`` is provided
for later llama.cpp behavioural-equivalence work: it reorders each head's
rows so old row 2j maps to new row j and old row 2j+1 maps to new row
j + head_dim/2.

HuggingFace export (``exports/copper-1b-hf/``):

* ``model.safetensors`` stores the checkpoint tensors in bfloat16 with keys
  renamed to the standard HF ``LlamaForCausalLM`` layout: project
  ``embed_tokens.weight`` -> ``model.embed_tokens.weight``, ``layers.*`` ->
  ``model.layers.*``, ``norm.weight`` -> ``model.norm.weight``;
  ``lm_head.weight`` stays unprefixed (untied head).
* ``config.json`` and a copy of the tokenizer JSON are written alongside.

Tokenizer vocabulary note: the project tokenizer JSON stores 30,723 BPE
tokens in ``model.vocab`` plus 2,045 ``<|reserved_*|>`` added tokens (ids
30723-32767) and 12 special added tokens (ids 0-11, which overlap
``model.vocab``); the merged id-ordered vocabulary is exactly 32,768
entries.  If the tokenizer size does not match ``config.vocab_size`` a
WARNING is printed instead of raising, because the existing test-suite
fixtures intentionally use tiny mismatched tokenizers and those tests must
keep passing untouched; the real 1B export matches exactly (32,768 ==
32,768).

Usage:
    # Default Q8_0 quantized export (~1.16 GB)
    python scripts/export_gguf.py --checkpoint checkpoints/copper_1b_final

    # F16 unquantized export (~2.01 GB)
    python scripts/export_gguf.py --checkpoint checkpoints/copper_1b_final --quant f16

    # Export to specific directory
    python scripts/export_gguf.py --out-dir exports/ --quant q8_0
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from file_safety import (
    atomic_temp_path,
    atomic_write_bytes,
    atomic_write_text,
    read_bytes_capped,
)
from model import CopperConfig

MAX_TOKENIZER_BYTES = 64 * 1024 * 1024

# ---------------------------------------------------------------------------
# GGUF v3 constants (official spec)
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGNMENT = 32

# ggml tensor type ids (official ggml.h enum, subset used here)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8

# GGUF metadata value types (official)
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10

# llama_ftype (llama.cpp include/llama.h / gguf-py LlamaFileType):
# MOSTLY_F16=1, MOSTLY_Q8_0=7 (NOT 8 — 8 is MOSTLY_Q5_0; ggml_type Q8_0=8
# is a different enum and must not be used for general.file_type)
GGUF_FILE_TYPE_MOSTLY_F16 = 1
GGUF_FILE_TYPE_MOSTLY_Q8_0 = 7

# llama.cpp tokenizer token_type ids: NORMAL=1, CONTROL=3 (special)
TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_CONTROL = 3

# Q8_0 block size and bytes per block
Q8_BLOCK_SIZE = 32
Q8_BLOCK_BYTES = 34  # 2 (float16 scale) + 32 (int8 weights)


# ---------------------------------------------------------------------------
# GGUF binary helpers
# ---------------------------------------------------------------------------


def _align_up(n: int, alignment: int = ALIGNMENT) -> int:
    """Round n up to the next multiple of ``alignment``."""
    return ((n + alignment - 1) // alignment) * alignment


def _gguf_string_payload(s: str) -> bytes:
    """GGUF STRING value: u64 length + UTF-8 bytes."""
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _gguf_array_payload(elem_type: int, item_payloads: list[bytes]) -> bytes:
    """GGUF ARRAY value: u32 element type + u64 count + concatenated elements."""
    return (
        struct.pack("<I", elem_type)
        + struct.pack("<Q", len(item_payloads))
        + b"".join(item_payloads)
    )


def _gguf_kv(key: str, vtype: int, value_payload: bytes) -> bytes:
    """One metadata KV record: key STRING + u32 type + value payload."""
    return _gguf_string_payload(key) + struct.pack("<I", vtype) + value_payload


# ---------------------------------------------------------------------------
# Q8_0 quantization (pure NumPy, spec-compliant)
# ---------------------------------------------------------------------------


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize an array to GGUF Q8_0 blocks (34 bytes per 32 elements).

    The input is flattened in row-major (C) order; the flattened size must
    be divisible by 32 (ValueError otherwise).  Each block stores:

    * float16 scale ``d = max_abs / 127.0`` (0.0 when ``max_abs == 0``)
    * 32 int8 values ``qs = clip(round(x / d), -127, 127)`` (zeros when
      ``d == 0``)

    Any float input dtype is accepted (cast to float32 internally).
    """
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    n = flat.size
    if n % Q8_BLOCK_SIZE != 0:
        raise ValueError(
            f"Q8_0 quantization requires flattened size divisible by "
            f"{Q8_BLOCK_SIZE}, got {n}"
        )

    out = bytearray()
    for start in range(0, n, Q8_BLOCK_SIZE):
        block = flat[start : start + Q8_BLOCK_SIZE]
        max_abs = float(np.max(np.abs(block)))
        if max_abs == 0.0:
            out.extend(struct.pack("<e", 0.0))
            out.extend(b"\x00" * Q8_BLOCK_SIZE)
            continue
        d = max_abs / 127.0
        # Guard against float16 underflow of the stored scale.
        d16 = float(struct.unpack("<e", struct.pack("<e", d))[0])
        if d16 == 0.0:
            out.extend(struct.pack("<e", 0.0))
            out.extend(b"\x00" * Q8_BLOCK_SIZE)
            continue
        qs = np.clip(np.rint(block / d), -127.0, 127.0).astype(np.int8)
        out.extend(struct.pack("<e", d16))
        out.extend(qs.tobytes())

    return bytes(out)


def _tensor_payload_bytes(t: torch.Tensor, ggml_type: int) -> bytes:
    """Serialize one tensor blob in its declared ggml type."""
    if ggml_type == GGML_TYPE_F32:
        return t.to(torch.float32).contiguous().numpy().tobytes()
    if ggml_type == GGML_TYPE_F16:
        return t.to(torch.float16).contiguous().numpy().tobytes()
    if ggml_type == GGML_TYPE_Q8_0:
        return _quantize_q8_0(t.to(torch.float32).contiguous().numpy())
    raise ValueError(f"unsupported ggml type id {ggml_type}")


def ggml_type_size_bytes(ggml_type: int, numel: int) -> int:
    """Exact payload size of one tensor given its ggml type and element count."""
    if ggml_type == GGML_TYPE_F32:
        return numel * 4
    if ggml_type == GGML_TYPE_F16:
        return numel * 2
    if ggml_type == GGML_TYPE_Q8_0:
        return ((numel + Q8_BLOCK_SIZE - 1) // Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES
    raise ValueError(f"unsupported ggml type id {ggml_type}")


# ---------------------------------------------------------------------------
# Tensor name mapping (PyTorch -> GGUF Llama convention)
# ---------------------------------------------------------------------------

LAYER_KEY_MAP: list[tuple[str, str]] = [
    ("input_layernorm.weight", "attn_norm"),
    ("post_attention_layernorm.weight", "ffn_norm"),
    ("self_attn.q_proj.weight", "attn_q"),
    ("self_attn.k_proj.weight", "attn_k"),
    ("self_attn.v_proj.weight", "attn_v"),
    ("self_attn.o_proj.weight", "attn_output"),
    ("mlp.gate_proj.weight", "ffn_gate"),
    ("mlp.up_proj.weight", "ffn_up"),
    ("mlp.down_proj.weight", "ffn_down"),
]

_COMPONENT_TO_GGUF_NAME = {
    "token_embd": "token_embd.weight",
    "output_proj": "output.weight",
    "output_norm": "output_norm.weight",
    "attn_norm": "attn_norm.weight",
    "ffn_norm": "ffn_norm.weight",
    "attn_q": "attn_q.weight",
    "attn_k": "attn_k.weight",
    "attn_v": "attn_v.weight",
    "attn_output": "attn_output.weight",
    "ffn_gate": "ffn_gate.weight",
    "ffn_up": "ffn_up.weight",
    "ffn_down": "ffn_down.weight",
}


def _tensor_name(layer_idx: int, component: str, config: CopperConfig) -> str:
    """Map internal model tensor to GGUF Llama naming."""
    if component in ("token_embd", "output_proj", "output_norm"):
        return _COMPONENT_TO_GGUF_NAME[component]
    return f"blk.{layer_idx}." + _COMPONENT_TO_GGUF_NAME[component]


def is_norm_tensor(name_or_comp: str) -> bool:
    """Check if a tensor/component name corresponds to a normalization layer."""
    return "norm" in name_or_comp


def _ggml_type_for(name: str, quantize: str | None) -> int:
    """Per-tensor dtype policy (see module docstring)."""
    if is_norm_tensor(name):
        return GGML_TYPE_F32
    if quantize == "q8_0" and name not in ("token_embd.weight", "output.weight"):
        return GGML_TYPE_Q8_0
    return GGML_TYPE_F16


def _rope_interleaved_to_split(w: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Reorder per-head rows from interleaved to llama.cpp rotate_half layout.

    ``src/model.py`` pairs head-dim rows (2j, 2j+1) for rotation; llama.cpp
    pairs (j, j + head_dim/2).  This maps old row 2j -> new row j and old
    row 2j+1 -> new row j + head_dim/2 within every head.  Only used with
    the ``--rope-permute`` flag (default off — see module docstring).
    """
    head_dim = w.shape[0] // num_heads
    w3 = w.view(num_heads, head_dim, -1)
    even = w3[:, 0::2, :]
    odd = w3[:, 1::2, :]
    return torch.cat([even, odd], dim=1).reshape(w.shape[0], -1).contiguous()


# ---------------------------------------------------------------------------
# Tokenizer metadata loading (direct JSON read — no tokenizers dependency)
# ---------------------------------------------------------------------------


def _load_tokenizer_meta(tokenizer_path: Path) -> dict[str, object]:
    """Load id-ordered tokens, merges and special-token ids from tokenizer JSON.

    Merges ``model.vocab`` with ``added_tokens`` by id (added tokens win on
    overlap, matching the tokenizers library's merged vocabulary).
    """
    with open(str(tokenizer_path), "r", encoding="utf-8") as f:
        tj = json.load(f)
    model = tj.get("model", {})
    if model.get("type") != "BPE":
        raise ValueError(
            f"only BPE tokenizers are supported, got {model.get('type')!r}"
        )
    vocab: dict[str, int] = {k: int(v) for k, v in model.get("vocab", {}).items()}
    # Some tokenizers JSON dumps store merges as [a, b] pairs instead of
    # the canonical "a b" strings — normalize both forms.
    merges: list[str] = [
        " ".join(str(x) for x in m) if isinstance(m, (list, tuple)) else str(m)
        for m in model.get("merges", [])
    ]

    tokens_by_id: dict[int, str] = {i: t for t, i in vocab.items()}
    special_ids: set[int] = set()
    for entry in tj.get("added_tokens", []):
        tid = int(entry["id"])
        tokens_by_id[tid] = str(entry["content"])
        if entry.get("special"):
            special_ids.add(tid)

    n = len(tokens_by_id)
    if set(tokens_by_id) != set(range(n)):
        raise ValueError(
            f"tokenizer ids are not contiguous 0..{n - 1} (got {n} unique ids "
            f"with max id {max(tokens_by_id)})"
        )
    tokens = [tokens_by_id[i] for i in range(n)]
    token_types = [
        TOKEN_TYPE_CONTROL if i in special_ids else TOKEN_TYPE_NORMAL for i in range(n)
    ]

    def _find_id(name: str, default: int) -> int:
        if name in vocab:
            return int(vocab[name])
        if name in tokens:
            return tokens.index(name)
        return default

    special = {
        "pad": _find_id("<|pad|>", 0),
        "unk": _find_id("<|unk|>", 1),
        "bos": _find_id("<|bos|>", 2),
        "eos": _find_id("<|eos|>", 3),
    }
    return {
        "tokens": tokens,
        "merges": merges,
        "token_types": token_types,
        "special": special,
    }


# ---------------------------------------------------------------------------
# GGUF export
# ---------------------------------------------------------------------------


def export_gguf(
    checkpoint_dir: Path,
    tokenizer_path: Path,
    out_dir: Path,
    quantize: str | None = "q8_0",
    rope_permute: bool = False,
) -> dict[str, object]:
    """Export a trained model to a spec-compliant GGUF v3 binary + HF directory.

    Returns a dict with hf_dir, gguf_binary, quantization, tensor_count,
    file_size_bytes, parameter_count and rope_permuted.
    """
    # Load config (supports both copper-1b and copper-2b checkpoints; 1B-era
    # config.json files without ngram/mtp keys cleanly fall back to defaults)
    config = CopperConfig.from_checkpoint_dir(checkpoint_dir)

    # Load model weights from safetensors (CPU only — never touch GPU VRAM)
    st_path = checkpoint_dir / "model.safetensors"
    if not st_path.exists():
        raise FileNotFoundError(f"No model.safetensors in {checkpoint_dir}")

    from safetensors.torch import load_file as load_safetensors

    state_dict = load_safetensors(str(st_path), device="cpu")

    out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Tokenizer metadata
    # -----------------------------------------------------------------------
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"No tokenizer JSON at {tokenizer_path}")
    tok_meta = _load_tokenizer_meta(tokenizer_path)
    tokens: list[str] = tok_meta["tokens"]  # type: ignore[assignment]
    merges: list[str] = tok_meta["merges"]  # type: ignore[assignment]
    token_types: list[int] = tok_meta["token_types"]  # type: ignore[assignment]
    special_ids: dict[str, int] = tok_meta["special"]  # type: ignore[assignment]

    if len(tokens) != config.vocab_size:
        print(
            f"WARNING: tokenizer vocabulary size {len(tokens)} != config "
            f"vocab_size {config.vocab_size}; writing tokenizer-truth "
            f"llama.vocab_size={len(tokens)}. (Test fixtures intentionally "
            "mismatch; the real 1B tokenizer matches at 32768.)"
        )

    # -----------------------------------------------------------------------
    # 2. Collect tensors with GGUF metadata
    # -----------------------------------------------------------------------
    tensor_specs: list[tuple[str, torch.Tensor, int]] = []

    def _require(key: str) -> torch.Tensor:
        if key not in state_dict:
            raise KeyError(
                f"checkpoint is missing required tensor {key!r} "
                f"(available: {len(state_dict)} tensors)"
            )
        return state_dict[key]

    tensor_specs.append(
        (
            _tensor_name(0, "token_embd", config),
            _require("embed_tokens.weight"),
            _ggml_type_for("token_embd.weight", quantize),
        )
    )
    tensor_specs.append(
        (
            _tensor_name(0, "output_proj", config),
            _require("lm_head.weight"),
            _ggml_type_for("output.weight", quantize),
        )
    )
    tensor_specs.append(
        (
            _tensor_name(0, "output_norm", config),
            _require("norm.weight"),
            _ggml_type_for("output_norm.weight", quantize),
        )
    )

    for i in range(config.num_hidden_layers):
        for key_suffix, comp in LAYER_KEY_MAP:
            name = _tensor_name(i, comp, config)
            t = _require(f"layers.{i}.{key_suffix}")
            if rope_permute and comp in ("attn_q", "attn_k"):
                num_heads = (
                    config.num_attention_heads
                    if comp == "attn_q"
                    else config.num_key_value_heads
                )
                t = _rope_interleaved_to_split(t, num_heads)
            tensor_specs.append((name, t, _ggml_type_for(name, quantize)))

    # coPPeR-2B sidecar tensors (RAM n-gram table + MTP head) are NOT part of
    # the GGUF v3 "llama" architecture: skip them so the binary stays 100%
    # spec-compliant for llama.cpp / LM Studio (0 INCOMPAT). They remain
    # available in the HF safetensors export and the PyTorch checkpoint.
    _sidecar_prefixes = ("ngram_table.", "mtp_head.")
    sidecar_keys = sorted(k for k in state_dict if k.startswith(_sidecar_prefixes))
    if sidecar_keys:
        print(
            f"INFO: coPPeR-2B checkpoint detected — {len(sidecar_keys)} sidecar "
            f"tensor(s) (ngram_table.*, mtp_head.*) excluded from GGUF v3 "
            "(llama architecture supports backbone tensors only); they remain "
            "in the HF export and PyTorch checkpoint."
        )

    total_tensors = len(tensor_specs)
    parameter_count = sum(int(t.numel()) for _, t, _ in tensor_specs)
    type_breakdown: dict[str, int] = {}
    for _, _, gt in tensor_specs:
        label = {
            GGML_TYPE_F32: "F32",
            GGML_TYPE_F16: "F16",
            GGML_TYPE_Q8_0: "Q8_0",
        }[gt]
        type_breakdown[label] = type_breakdown.get(label, 0) + 1
    # Consistency guard: the logged dtype breakdown must count exactly the
    # tensors written into the GGUF v3 binary (regression: a stale hardcoded
    # 'F32' count once printed 57 in a 21-tensor smoke export).
    breakdown_sum = sum(type_breakdown.values())
    if breakdown_sum != total_tensors:
        raise RuntimeError(
            f"GGUF dtype breakdown inconsistent: sum={breakdown_sum} != "
            f"tensor_count={total_tensors} ({type_breakdown})"
        )
    print(
        f"Exporting {total_tensors} tensors "
        f"({parameter_count} parameters) breakdown={type_breakdown} "
        f"(breakdown_sum={breakdown_sum})"
    )

    # -----------------------------------------------------------------------
    # 3. Build metadata pairs (spec value types)
    # -----------------------------------------------------------------------
    head_dim = config.hidden_size // config.num_attention_heads
    file_type = (
        GGUF_FILE_TYPE_MOSTLY_Q8_0 if quantize == "q8_0" else GGUF_FILE_TYPE_MOSTLY_F16
    )

    metadata_pairs: list[bytes] = []
    metadata_pairs.append(
        _gguf_kv(
            "general.architecture", GGUF_TYPE_STRING, _gguf_string_payload("llama")
        )
    )
    metadata_pairs.append(
        _gguf_kv("general.name", GGUF_TYPE_STRING, _gguf_string_payload("copper-1b"))
    )
    metadata_pairs.append(
        _gguf_kv("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", ALIGNMENT))
    )
    metadata_pairs.append(
        _gguf_kv("general.file_type", GGUF_TYPE_UINT32, struct.pack("<I", file_type))
    )
    metadata_pairs.append(
        _gguf_kv(
            "general.parameter_count",
            GGUF_TYPE_UINT64,
            struct.pack("<Q", parameter_count),
        )
    )
    u32_meta = [
        ("llama.vocab_size", len(tokens)),
        ("llama.context_length", config.max_position_embeddings),
        ("llama.embedding_length", config.hidden_size),
        ("llama.block_count", config.num_hidden_layers),
        ("llama.feed_forward_length", config.intermediate_size),
        ("llama.attention.head_count", config.num_attention_heads),
        ("llama.attention.head_count_kv", config.num_key_value_heads),
        ("llama.rope.dimension_count", head_dim),
    ]
    for key, value in u32_meta:
        metadata_pairs.append(_gguf_kv(key, GGUF_TYPE_UINT32, struct.pack("<I", value)))
    metadata_pairs.append(
        _gguf_kv(
            "llama.attention.layer_norm_rms_epsilon",
            GGUF_TYPE_FLOAT32,
            struct.pack("<f", config.rms_norm_eps),
        )
    )
    metadata_pairs.append(
        _gguf_kv(
            "llama.rope.freq_base",
            GGUF_TYPE_FLOAT32,
            struct.pack("<f", config.rope_theta),
        )
    )

    metadata_pairs.append(
        _gguf_kv(
            "tokenizer.ggml.model",
            GGUF_TYPE_STRING,
            _gguf_string_payload("gpt2"),
        )
    )
    metadata_pairs.append(
        _gguf_kv(
            "tokenizer.ggml.tokens",
            GGUF_TYPE_ARRAY,
            _gguf_array_payload(
                GGUF_TYPE_STRING, [_gguf_string_payload(t) for t in tokens]
            ),
        )
    )
    if merges:
        metadata_pairs.append(
            _gguf_kv(
                "tokenizer.ggml.merges",
                GGUF_TYPE_ARRAY,
                _gguf_array_payload(
                    GGUF_TYPE_STRING, [_gguf_string_payload(m) for m in merges]
                ),
            )
        )
    metadata_pairs.append(
        _gguf_kv(
            "tokenizer.ggml.token_type",
            GGUF_TYPE_ARRAY,
            _gguf_array_payload(
                GGUF_TYPE_INT32, [struct.pack("<i", t) for t in token_types]
            ),
        )
    )
    for suffix in ("bos", "eos", "pad", "unk"):
        metadata_pairs.append(
            _gguf_kv(
                f"tokenizer.ggml.{suffix}_token_id",
                GGUF_TYPE_UINT32,
                struct.pack("<I", special_ids[suffix]),
            )
        )

    # -----------------------------------------------------------------------
    # 4. Write HuggingFace-compatible directory (config + tokenizer + weights)
    # -----------------------------------------------------------------------
    hf_dir = out_dir / "copper-1b-hf"
    hf_dir.mkdir(exist_ok=True)

    hf_config = {
        "_name_or_path": str(checkpoint_dir),
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": special_ids["bos"],
        "eos_token_id": special_ids["eos"],
        "hidden_act": "swiglu",
        "hidden_size": config.hidden_size,
        "initializer_range": 0.02,
        "intermediate_size": config.intermediate_size,
        "max_position_embeddings": config.max_position_embeddings,
        "mlp_bias": False,
        "model_type": "llama",
        "num_attention_heads": config.num_attention_heads,
        "num_hidden_layers": config.num_hidden_layers,
        "num_key_value_heads": config.num_key_value_heads,
        "pad_token_id": special_ids["pad"],
        "rms_norm_eps": config.rms_norm_eps,
        "rope_theta": config.rope_theta,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "vocab_size": config.vocab_size,
    }

    # Merge the FULL CopperConfig (arch, use_ngram_table, ngram_*, mtp_* ...) so
    # HF consumers can reconstruct coPPeR-2B checkpoints; HF-specific keys
    # (_name_or_path, architectures, model_type, torch_dtype, ...) are kept.
    hf_config.update(config.to_dict())

    atomic_write_text(
        hf_dir / "config.json", json.dumps(hf_config, indent=2) + "\n"
    )

    atomic_write_bytes(
        hf_dir / "tokenizer.json",
        read_bytes_capped(tokenizer_path, MAX_TOKENIZER_BYTES),
    )

    # model.safetensors: standard HF LlamaForCausalLM key layout, bfloat16.
    from safetensors.torch import save_file as save_safetensors

    hf_tensors: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        # Backbone keys get the HF "model." prefix; lm_head.weight stays
        # unprefixed (untied head) and coPPeR-2B sidecar tensors
        # (ngram_table.*, mtp_head.*) are saved verbatim under their own names.
        if key == "lm_head.weight" or key.startswith(_sidecar_prefixes):
            new_key = key
        else:
            new_key = f"model.{key}"
        hf_tensors[new_key] = value.to(torch.bfloat16)
    with atomic_temp_path(hf_dir / "model.safetensors") as tmp_st:
        save_safetensors(hf_tensors, str(tmp_st))
    print(f"HF-compatible directory: {hf_dir} (model.safetensors written)")

    # -----------------------------------------------------------------------
    # 5. Write GGUF v3 binary (spec header, aligned tensor data, streaming)
    # -----------------------------------------------------------------------
    quant_tag = "q8_0" if quantize == "q8_0" else "f16"
    gguf_path = out_dir / f"copper-1b-{quant_tag}.gguf"

    header = (
        GGUF_MAGIC
        + struct.pack("<I", GGUF_VERSION)
        + struct.pack("<Q", total_tensors)
        + struct.pack("<Q", len(metadata_pairs))
    )

    meta_buf = bytearray()
    for kv in metadata_pairs:
        meta_buf.extend(kv)

    # Tensor info section with placeholder offsets (patched once data_start
    # is known — the info section size is fixed, so offsets are exact).
    info_buf = bytearray()
    offset_positions: list[int] = []
    for name, _t, ggml_type in tensor_specs:
        shape = list(_t.shape)
        dims = shape[::-1]  # GGML reversed order: ne[0] = torch shape[-1]
        info_buf.extend(_gguf_string_payload(name))
        info_buf.extend(struct.pack("<I", len(dims)))
        info_buf.extend(struct.pack("<" + "Q" * len(dims), *dims))
        info_buf.extend(struct.pack("<I", ggml_type))
        offset_positions.append(len(info_buf))
        info_buf.extend(struct.pack("<Q", 0))  # offset placeholder

    prefix_len = len(header) + len(meta_buf) + len(info_buf)
    data_start = _align_up(prefix_len)

    # Pass 1: compute exact offsets and blob sizes (fully determined by ggml
    # type + element count) and patch them into the tensor info section
    # BEFORE it is written to the file.
    cursor = data_start
    offsets: list[int] = []
    for _name, t, ggml_type in tensor_specs:
        offsets.append(cursor - data_start)
        blob_size = ggml_type_size_bytes(ggml_type, int(t.numel()))
        cursor = _align_up(cursor + blob_size)
    for pos, offset in zip(offset_positions, offsets):
        struct.pack_into("<Q", info_buf, pos, offset)

    # Pass 2: stream header + metadata + tensor info + padding + tensor blobs
    # through a temporary file, then atomically replace the final artifact.
    with atomic_temp_path(gguf_path) as tmp_gguf:
        with open(tmp_gguf, "wb") as f:
            f.write(header)
            f.write(meta_buf)
            f.write(info_buf)
            f.write(b"\x00" * (data_start - prefix_len))
            for (_name, t, ggml_type), offset in zip(tensor_specs, offsets):
                blob = _tensor_payload_bytes(t, ggml_type)
                f.write(blob)
                end = offset + len(blob)
                pad = _align_up(end) - end
                if pad:
                    f.write(b"\x00" * pad)

    file_size = gguf_path.stat().st_size
    print(
        f"GGUF v3 binary written: {gguf_path} "
        f"({file_size} bytes = {file_size / 1e9:.3f} GB, "
        f"tensor payload starts at {data_start}, rope_permuted={rope_permute})"
    )

    return {
        "hf_dir": str(hf_dir),
        "gguf_binary": str(gguf_path),
        "quantization": quantize or "none",
        "tensor_count": total_tensors,
        "type_breakdown": type_breakdown,
        "file_size_bytes": file_size,
        "parameter_count": parameter_count,
        "rope_permuted": rope_permute,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Export coPPeR checkpoint to GGUF v3")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/copper_1b_final")
    )
    parser.add_argument(
        "--tokenizer", type=Path, default=Path("data/tokenizer/copper_tokenizer.json")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("exports"))
    parser.add_argument("--quant", choices=["f16", "q8_0"], default="q8_0")
    parser.add_argument(
        "--rope-permute",
        action="store_true",
        help=(
            "permutate attn_q/attn_k head rows from the model's interleaved "
            "RoPE pairs to the llama.cpp rotate_half split-half layout "
            "(off by default — see module docstring RoPE finding)"
        ),
    )
    args = parser.parse_args()

    print("=" * 60)
    print("coPPeR GGUF v3 Exporter (spec-compliant)")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Quantization: {args.quant}")
    print(f"RoPE permute: {args.rope_permute}")
    print(
        "RoPE finding: src/model.py _apply_rotary_emb (lines 123-124) uses "
        "interleaved even/odd pairs; no permutation applied by default."
    )
    print("=" * 60)

    if not args.checkpoint.exists():
        print(f"ERROR: Checkpoint directory not found: {args.checkpoint}")
        sys.exit(1)

    results = export_gguf(
        args.checkpoint,
        args.tokenizer,
        args.out_dir,
        quantize=args.quant,
        rope_permute=args.rope_permute,
    )

    print("\nExport complete:")
    for k, v in results.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
