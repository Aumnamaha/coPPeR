#!/usr/bin/env python3
r"""Read-only audit of the coPPeR training/SFT data pipeline.

Inspects data/, data/packed/*.bin, checkpoints/, exports/eval_report.json,
both GGUF exports, and statically extracts hyperparameters + loss-masking
logic from scripts/train_copper.py, scripts/pack_dataset.py,
scripts/evaluate_copper.py and src/tokenizer_wrapper.py — with exact line
numbers. Writes ONE file: exports/training_audit_report.json.

Zero mutations anywhere else: no data/, checkpoint/, or source edits.
CPU-only; never touches CUDA.

Usage::

    python scripts/audit_training_pipeline.py
"""

from __future__ import annotations

import json
import re
import struct
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
EXPORTS_DIR = ROOT / "exports"
REPORT_PATH = EXPORTS_DIR / "training_audit_report.json"

VOCAB_SIZE = 32768
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
SEQ_LEN = 2048
PARAM_COUNT = 1_003_574_784  # measured in Sub-Prompt 29/30 (255 tensors)
CHINCHILLA_TOKENS_PER_PARAM = 20.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON-serializable: {type(obj)}")


def _load_tokenizer_json() -> dict[str, Any]:
    path = DATA_DIR / "tokenizer" / "copper_tokenizer.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _build_id_to_token(tj: dict[str, Any]) -> dict[int, str]:
    id_to_tok: dict[int, str] = {}
    for tok, tid in tj.get("model", {}).get("vocab", {}).items():
        id_to_tok[int(tid)] = tok
    for at in tj.get("added_tokens", []):
        id_to_tok[int(at["id"])] = at["content"]
    return id_to_tok


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _find_lines(path: Path, pattern: str, limit: int = 6) -> list[dict[str, Any]]:
    rx = re.compile(pattern)
    out: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8")
    for i, line in enumerate(text.splitlines(), 1):
        if rx.search(line):
            out.append({"line": i, "text": line.strip()[:160]})
            if len(out) >= limit:
                break
    return out


# ---------------------------------------------------------------------------
# 1. Data inventory
# ---------------------------------------------------------------------------


def audit_data_inventory() -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for p in sorted(DATA_DIR.rglob("*")):
        if not p.is_file():
            continue
        entry: dict[str, Any] = {
            "path": str(p.relative_to(ROOT)),
            "bytes": p.stat().st_size,
        }
        if p.suffix in (".jsonl", ".txt"):
            n_lines = 0
            with open(p, "rb") as f:
                for _ in f:
                    n_lines += 1
            entry["line_count"] = n_lines
        elif p.suffix == ".json":
            try:
                with open(p, encoding="utf-8") as f:
                    entry["json"] = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError):
                entry["json"] = None
        elif p.suffix == ".bin":
            entry["note"] = "token counts audited in packed_bin_audit"
        files.append(entry)
    return {"file_count": len(files), "files": files}


# ---------------------------------------------------------------------------
# 2. Tokenizer audit
# ---------------------------------------------------------------------------


def audit_tokenizer() -> dict[str, Any]:
    tj = _load_tokenizer_json()
    model = tj.get("model", {})
    vocab = model.get("vocab", {})
    added = tj.get("added_tokens", [])
    result: dict[str, Any] = {
        "model_type": model.get("type"),
        "base_vocab_size": len(vocab),
        "added_tokens_count": len(added),
        "merged_vocab_size": len(vocab) + len(added),
        "merges_count": len(model.get("merges", [])),
    }
    cfg_path = DATA_DIR / "tokenizer" / "tokenizer_config.json"
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        result["config_special_tokens"] = cfg.get("special_tokens")
    # special ids from added_tokens with special=true
    specials = {at["content"]: at["id"] for at in added if at.get("special")}
    result["special_token_ids"] = dict(sorted(specials.items(), key=lambda kv: kv[1]))
    # avg chars/token on 3 sample docs
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(DATA_DIR / "tokenizer" / "copper_tokenizer.json"))
        docs = _read_jsonl(DATA_DIR / "synthetic_docs" / "docs.jsonl")[:3]
        ratios = []
        for d in docs:
            content = d.get("content", "")
            if not content:
                continue
            n_ids = len(tok.encode(content, add_special_tokens=False).ids)
            if n_ids > 0:
                ratios.append(round(len(content) / n_ids, 3))
        result["avg_chars_per_token_samples"] = ratios
    except Exception as exc:  # noqa: BLE001 - report, never crash the audit
        result["avg_chars_per_token_samples"] = f"unavailable: {exc}"
    return result


# ---------------------------------------------------------------------------
# 3. Packed binary audit
# ---------------------------------------------------------------------------


def _bin_token_stats(tokens: np.ndarray, id_to_tok: dict[int, str]) -> dict[str, Any]:
    total = int(tokens.size)
    counts = Counter(tokens.tolist())
    top10 = [
        {
            "id": int(tid),
            "token": id_to_tok.get(int(tid), "<unknown>"),
            "count": int(c),
            "fraction": round(c / total, 6),
        }
        for tid, c in counts.most_common(10)
    ]
    return {
        "token_count": total,
        "min_id": int(tokens.min()) if total else None,
        "max_id": int(tokens.max()) if total else None,
        "out_of_range_ge_vocab": int((tokens >= VOCAB_SIZE).sum()) if total else 0,
        "unique_ids": len(counts),
        "top10": top10,
        "pad_fraction": round(counts.get(PAD_ID, 0) / total, 6) if total else None,
        "eos_fraction": round(counts.get(EOS_ID, 0) / total, 6) if total else None,
        "unk_fraction": round(counts.get(UNK_ID, 0) / total, 6) if total else None,
    }


def audit_packed_bins(id_to_tok: dict[int, str]) -> dict[str, Any]:
    packed = DATA_DIR / "packed"
    result: dict[str, Any] = {}

    # Pretrain: flat uint16 stream (pack_dataset.py pack_pretrain, no header)
    pt = packed / "pretrain_train.bin"
    if pt.exists():
        tokens = np.fromfile(pt, dtype=np.uint16)
        result["pretrain_train"] = _bin_token_stats(tokens, id_to_tok)
        result["pretrain_train"]["reshape_2048"] = {
            "num_sequences": int(tokens.size // SEQ_LEN),
            "leftover_tokens": int(tokens.size % SEQ_LEN),
        }
    result["pretrain_eval"] = (
        "present"
        if (packed / "pretrain_eval.bin").exists()
        else "MISSING — data/packed/pretrain_eval.bin does not exist; "
        "evaluate_copper.py compute_perplexity() returns None"
    )

    # SFT: uint16 inputs + int32 labels, shape (num_records, seq_len)
    for name in ("sft_train", "sft_eval"):
        inp_p = packed / f"{name}_inputs.bin"
        lab_p = packed / f"{name}_labels.bin"
        if not inp_p.exists():
            result[name] = "MISSING"
            continue
        inputs = np.fromfile(inp_p, dtype=np.uint16)
        labels = np.fromfile(lab_p, dtype=np.int32)
        n_rec = inputs.size // SEQ_LEN
        inputs_r = inputs[: n_rec * SEQ_LEN].reshape(n_rec, SEQ_LEN)
        labels_r = labels[: n_rec * SEQ_LEN].reshape(n_rec, SEQ_LEN)
        stats = _bin_token_stats(inputs_r.reshape(-1), id_to_tok)
        unmasked = labels_r >= 0
        per_rec_valid = unmasked.sum(axis=1)
        result[name] = {
            "num_records": int(n_rec),
            "seq_len": SEQ_LEN,
            "input_token_stats": stats,
            "label_minus100_fraction": round(float((labels_r == -100).mean()), 6),
            "label_unmasked_fraction": round(float(unmasked.mean()), 6),
            "records_with_zero_valid_labels": int((per_rec_valid == 0).sum()),
            "mean_valid_labels_per_record": (
                round(float(per_rec_valid.mean()), 2) if n_rec else None
            ),
        }

    # Schema compatibility: protocol_sft_qwen.jsonl vs pack_sft()
    proto_p = DATA_DIR / "sft" / "protocol_sft_qwen.jsonl"
    if proto_p.exists():
        recs = _read_jsonl(proto_p)
        accepted = sum(
            1
            for r in recs
            if isinstance(r.get("messages"), list)
            and any(m.get("role") == "assistant" for m in r["messages"])
        )
        pack_src_path = ROOT / "scripts" / "pack_dataset.py"
        pack_src = pack_src_path.read_text(encoding="utf-8")
        auto_include = bool(
            re.search(
                r'protocol_path = Path\("data/sft/protocol_sft_qwen\.jsonl"\)',
                pack_src,
            )
            and re.search(r"sft_sources\.append\(str\(protocol_path\)\)", pack_src)
        )
        result["protocol_sft_qwen_compat"] = {
            "records": len(recs),
            "accepted_by_pack_sft_if_explicitly_passed": accepted,
            "in_default_pack_sources": auto_include,
            "note": (
                "pack_dataset.py auto-includes data/sft/protocol_sft_qwen.jsonl "
                "when present unless --no-extra-sft is set (detected dynamically "
                "in scripts/pack_dataset.py source)."
                if auto_include
                else "pack_dataset.py does NOT auto-include "
                "data/sft/protocol_sft_qwen.jsonl; pass it via --extra-sft-jsonl."
            ),
        }
    return result


# ---------------------------------------------------------------------------
# 4. Training JSONL schema audit
# ---------------------------------------------------------------------------

_CONFIRM_ASK = re.compile(
    r"shall\s*i\s+proceed|may\s+i\s+proceed|should\s+i\s+proceed|proceed\s+with\s+(cleanup|editing)",
    re.IGNORECASE,
)
_USER_GO_AHEAD = re.compile(
    r"^\s*(ok|okay|yes|yeah|proceed|go\s+ahead)\b", re.IGNORECASE
)


def audit_jsonl_schemas() -> dict[str, Any]:
    per_file: dict[str, Any] = {}
    totals = {
        "records": 0,
        "multi_turn": 0,
        "confirm_before_edit": 0,
    }
    for p in sorted(DATA_DIR.rglob("*.jsonl")):
        if p.stat().st_size == 0:
            per_file[str(p.relative_to(ROOT))] = {"records": 0, "note": "empty file"}
            continue
        recs = _read_jsonl(p)
        first_keys = sorted(recs[0].keys()) if recs else []
        categories: Counter[str] = Counter()
        turn_dist: Counter[int] = Counter()
        user_turn_dist: Counter[int] = Counter()
        multi_turn = 0
        confirm_edit = 0
        for r in recs:
            meta = r.get("meta")
            if isinstance(meta, dict) and "category" in meta:
                categories[str(meta["category"])] += 1
            msgs = r.get("messages")
            if not isinstance(msgs, list):
                categories["<no messages key>"] += 1
                continue
            n_users = sum(1 for m in msgs if m.get("role") == "user")
            n_assts = sum(1 for m in msgs if m.get("role") == "assistant")
            turn_dist[len(msgs)] += 1
            user_turn_dist[n_users] += 1
            if n_users >= 2 and n_assts >= 2:
                multi_turn += 1
                # confirm-before-edit: an assistant turn asks to proceed AND a
                # later user turn says go ahead
                asked = False
                for m in msgs:
                    content = str(m.get("content", ""))
                    if m.get("role") == "assistant" and _CONFIRM_ASK.search(content):
                        asked = True
                    elif (
                        asked
                        and m.get("role") == "user"
                        and _USER_GO_AHEAD.search(content)
                    ):
                        confirm_edit += 1
                        break
        per_file[str(p.relative_to(ROOT))] = {
            "records": len(recs),
            "first_record_keys": first_keys,
            "category_distribution": dict(categories.most_common()),
            "msg_turn_count_distribution": {
                str(k): v for k, v in sorted(turn_dist.items())
            },
            "user_turn_distribution": {
                str(k): v for k, v in sorted(user_turn_dist.items())
            },
            "multi_turn_records": multi_turn,
            "confirm_before_edit_records": confirm_edit,
        }
        totals["records"] += len(recs)
        totals["multi_turn"] += multi_turn
        totals["confirm_before_edit"] += confirm_edit
    return {"per_file": per_file, "totals": totals}


# ---------------------------------------------------------------------------
# 5. Checkpoint / training-log audit
# ---------------------------------------------------------------------------


def audit_checkpoints() -> dict[str, Any]:
    result: dict[str, Any] = {"entries": [], "trainer_states": []}
    if not CKPT_DIR.exists():
        result["note"] = "checkpoints/ missing"
        return result
    for p in sorted(CKPT_DIR.rglob("*")):
        if p.is_file():
            st = p.stat()
            result["entries"].append(
                {
                    "path": str(p.relative_to(ROOT)),
                    "bytes": st.st_size,
                    "mtime_utc": datetime.fromtimestamp(
                        st.st_mtime, tz=UTC
                    ).isoformat(),
                }
            )
    # trainer_state.pt contents (tiny dicts: step + loss)
    import torch

    for p in sorted(CKPT_DIR.rglob("trainer_state.pt")):
        try:
            state = torch.load(p, map_location="cpu", weights_only=True)
            result["trainer_states"].append(
                {"path": str(p.relative_to(ROOT)), "state": state}
            )
        except Exception as exc:  # noqa: BLE001
            result["trainer_states"].append(
                {"path": str(p.relative_to(ROOT)), "error": str(exc)}
            )
    eval_report = EXPORTS_DIR / "eval_report.json"
    if eval_report.exists():
        with open(eval_report, encoding="utf-8") as f:
            result["eval_report_json"] = json.load(f)
    # timing logs?
    log_like = [
        str(p.relative_to(ROOT))
        for p in CKPT_DIR.rglob("*")
        if p.is_file() and p.suffix in (".log", ".txt", ".csv")
    ]
    result["timing_logs_found"] = log_like if log_like else "none"
    result["step_timing"] = (
        "no timing log found — trainer_state.pt contains only {step, loss}; "
        "wall-clock step time cannot be measured from artifacts"
    )
    return result


# ---------------------------------------------------------------------------
# 6. Static code audit (line-cited)
# ---------------------------------------------------------------------------


def _static_findings() -> list[dict[str, Any]]:
    """Dynamic status checks against the ACTUAL source/bin state on disk.

    Replaces the legacy hardcoded findings list (frozen at Sub-Prompt 31)
    which kept reporting pre-Sub-Prompt-32 bugs as open. Each check returns
    {"id", "status": PASS|FAIL, "severity", "detail", "citations"} where
    citations are current line references into the inspected files.
    """
    tc_path = ROOT / "scripts" / "train_copper.py"
    ev_path = ROOT / "scripts" / "evaluate_copper.py"
    pd_path = ROOT / "scripts" / "pack_dataset.py"
    tw_path = ROOT / "src" / "tokenizer_wrapper.py"
    tc = tc_path.read_text(encoding="utf-8")
    ev = ev_path.read_text(encoding="utf-8")
    pd_ = pd_path.read_text(encoding="utf-8")
    tw = tw_path.read_text(encoding="utf-8")

    def check(
        cid: str,
        ok: bool,
        severity: str,
        detail: str,
        cits: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "id": cid,
            "status": "PASS" if ok else "FAIL",
            "severity": severity,
            "detail": detail,
            "citations": cits,
        }

    return [
        check(
            "PRETRAIN_SINGLE_SHIFT",
            "shift_labels = batch_y[:, 1:].reshape(-1)" in tc
            and "y = torch.from_numpy(tokens[1:])" not in tc,
            "critical",
            "train_step_causal_lm applies the causal shift exactly once "
            "(logits[:, :-1] vs batch_y[:, 1:]); PretrainDataset yields full "
            "unshifted sequences (no t -> t+2 double shift).",
            _find_lines(tc_path, r"BOTH x and y hold the full"),
        ),
        check(
            "EVAL_SINGLE_SHIFT",
            "shift_logits = logits[:, :-1, :]" in ev and "single causal shift" in ev,
            "critical",
            "evaluate_copper.py perplexity/SFT-loss apply the single causal "
            "shift once (logits[:, :-1] vs y[:, 1:]) on unshifted sequences.",
            _find_lines(ev_path, r"single causal shift"),
        ),
        check(
            "SFT_MULTI_TURN_UNMASK",
            "for s, e in assistant_spans:" in tw
            and "labels[assistant_start:]" not in tw,
            "high",
            "encode_sft_example unmasks EVERY assistant span (multi-turn safe) "
            "with left-truncation preserving the final assistant turn.",
            _find_lines(tw_path, r"for s, e in assistant_spans:"),
        ),
        check(
            "CONTINUOUS_COSINE_LR",
            "0.5 * (1.0 - self.min_lr_ratio)" in tc and "0.1 * (1 + math.cos" not in tc,
            "medium",
            "CosineWarmupScheduler decays continuously from base_lr to "
            "min_lr_ratio * base_lr (no discontinuous jump at warmup end).",
            _find_lines(tc_path, r"min_lr_ratio \+ 0\.5"),
        ),
        check(
            "REAL_GRAD_ACCUM",
            "for _micro in range(grad_accum)" in tc and "if False" not in tc,
            "medium",
            "zero_grad runs at accumulation-window start, micro-losses are "
            "divided by grad_accum, and clip + optimizer.step run once per "
            "window (true gradient accumulation).",
            _find_lines(tc_path, r"for _micro in range\(grad_accum\)"),
        ),
        check(
            "NUMERIC_CHECKPOINT_SORT",
            "_checkpoint_step_key" in tc and 're.search(r"step(\\d+)"' in tc,
            "medium",
            "Checkpoint dirs are sorted by NUMERIC step integer "
            '(re.search r"step(\\d+)"), not lexicographically.',
            _find_lines(tc_path, r"_checkpoint_step_key"),
        ),
        check(
            "RESUME_OPTIMIZER_STATE",
            'state["optimizer"] = optimizer.state_dict()' in tc
            and "optimizer.load_state_dict(opt_state)" in tc,
            "medium",
            "save_checkpoint persists optimizer + scheduler state dicts and "
            "resume restores them (no dead 'if False' fake state).",
            _find_lines(tc_path, r'state\["optimizer"\]'),
        ),
        check(
            "PRETRAIN_EVAL_BIN",
            (DATA_DIR / "packed" / "pretrain_eval.bin").exists()
            and "def split_pretrain_sequences" in pd_,
            "medium",
            "pack_dataset.py splits pretrain sequences and writes "
            "pretrain_eval.bin; the bin exists on disk so evaluate_copper.py "
            "computes real validation perplexity.",
            _find_lines(pd_path, r"def split_pretrain_sequences"),
        ),
        check(
            "CHATML_EVAL_PROBE",
            "format_chatml" in ev,
            "medium",
            "evaluate_copper.py task probes render prompts with the "
            "tokenizer ChatML template, matching SFT training format.",
            _find_lines(ev_path, r"format_chatml"),
        ),
        check(
            "PROTOCOL_SFT_AUTO_PACK",
            'protocol_path = Path("data/sft/protocol_sft_qwen.jsonl")' in pd_
            and "sft_sources.append(str(protocol_path))" in pd_,
            "medium",
            "pack_dataset.py auto-includes data/sft/protocol_sft_qwen.jsonl "
            "in default SFT packing when present.",
            _find_lines(pd_path, r"protocol_sft_qwen\.jsonl"),
        ),
    ]


def audit_static_code() -> dict[str, Any]:
    tc = ROOT / "scripts" / "train_copper.py"
    pd_ = ROOT / "scripts" / "pack_dataset.py"
    ev = ROOT / "scripts" / "evaluate_copper.py"
    tw = ROOT / "src" / "tokenizer_wrapper.py"

    def cites(path: Path, pattern: str, limit: int = 6) -> list[dict[str, Any]]:
        return _find_lines(path, pattern, limit)

    return {
        "train_copper_hyperparams": {
            "pretrain_steps": cites(tc, r"--pretrain-steps"),
            "sft_steps": cites(tc, r"--sft-steps"),
            "batch_size": cites(tc, r"--batch-size"),
            "grad_accum": cites(tc, r"--grad-accum"),
            "seq_len": cites(tc, r"--seq-len"),
            "lr_pretrain": cites(tc, r"--lr-pretrain"),
            "lr_sft": cites(tc, r"--lr-sft"),
            "optimizer": cites(tc, r"torch\.optim\.AdamW"),
            "weight_decay_explicit": cites(tc, r"weight_decay")
            or "ABSENT — AdamW default weight_decay=0.01 applies",
            "warmup": cites(tc, r"warmup_steps ="),
            "scheduler_formula": cites(tc, r"min_lr_ratio \+ 0\.5"),
            "grad_clip": cites(tc, r"clip_grad_norm_"),
        },
        "train_copper_loss_logic": {
            "pretrain_dataset_single_shift": cites(tc, r"BOTH x and y hold the full"),
            "pretrain_step_shift": cites(tc, r"shift_logits = logits\[:, :-1"),
            "sft_step_shift": cites(tc, r"shift_logits = logits_sft\[:, :-1"),
            "ignore_index": cites(tc, r"ignore_index=-100", limit=4),
            "zero_grad_window_start": cites(tc, r"optimizer\.zero_grad", limit=4),
            "grad_accum_micro_loop": cites(tc, r"for _micro in range\(grad_accum\)"),
            "loss_div_grad_accum": cites(tc, r"/ grad_accum_steps", limit=4),
        },
        "train_copper_resume": {
            "optimizer_state_saved": cites(
                tc, r'state\["optimizer"\] = optimizer\.state_dict'
            ),
            "scheduler_state_saved": cites(
                tc, r'state\["scheduler"\] = scheduler\.state_dict'
            ),
            "numeric_step_sort": cites(tc, r"_checkpoint_step_key"),
            "dead_if_false_block": cites(tc, r"if False")
            or "ABSENT — no dead 'if False' blocks remain",
        },
        "pack_dataset": {
            "pretrain_dtype": cites(pd_, r'dtype=np\.uint16, mode="w\+"', limit=3),
            "label_dtype": cites(pd_, r"np\.int32$|dtype=np\.int32", limit=4),
            "labels_init_minus100": cites(
                pd_, r"np\.full\(\(num_records, seq_len\), -100"
            ),
            "sft_requires_messages": cites(pd_, r'"messages" in record'),
            "requires_assistant": cites(pd_, r"has_assistant"),
            "pretrain_requires_content": cites(pd_, r'"content" in record'),
            "default_docs": cites(
                pd_, r'default=\["data/synthetic_docs/docs\.jsonl"\]'
            ),
            "default_sft_train": cites(pd_, r'default="data/distill/train\.jsonl"'),
            "auto_merge_aug_skills": cites(
                pd_, r'aug_skills\.jsonl"\)\.exists\(\)', limit=3
            ),
            "pretrain_eval_split": cites(pd_, r"def split_pretrain_sequences"),
            "writes_pretrain_eval_bin": cites(pd_, r"pretrain_eval\.bin"),
            "auto_include_protocol_sft": cites(pd_, r"protocol_sft_qwen\.jsonl"),
            "default_seq_len": cites(pd_, r"--seq-len"),
        },
        "evaluate_copper": {
            "pretrain_eval_usage": cites(ev, r"pretrain_eval\.bin"),
            "single_shift": cites(ev, r"shift_logits = logits\[:, :-1"),
            "chatml_probe": cites(ev, r"format_chatml"),
            "probe_decoding": cites(ev, r"temperature=0\.0|max_new_tokens=96", limit=4),
        },
        "tokenizer_wrapper_sft_masking": {
            "encode_sft_example": cites(tw, r"def encode_sft_example"),
            "assistant_spans_loop": cites(tw, r"for s, e in assistant_spans:"),
            "left_truncation_guard": cites(tw, r"labels = labels\[-max_seq_len:\]"),
            "format_chatml": cites(tw, r"def format_chatml"),
        },
        "findings": _static_findings(),
    }


# ---------------------------------------------------------------------------
# 7. Compute / scale summary
# ---------------------------------------------------------------------------


def audit_compute_scale(
    pretrain_tokens: int | None, sft_train_records: int | None = None
) -> dict[str, Any]:
    if pretrain_tokens is None:
        return {"error": "pretrain_train.bin missing"}
    tpp = pretrain_tokens / PARAM_COUNT
    return {
        "param_count": PARAM_COUNT,
        "pretrain_tokens": pretrain_tokens,
        "tokens_per_param": round(tpp, 8),
        "chinchilla_tokens_per_param": CHINCHILLA_TOKENS_PER_PARAM,
        "chinchilla_target_tokens": int(CHINCHILLA_TOKENS_PER_PARAM * PARAM_COUNT),
        "shortfall_factor_vs_chinchilla": round(CHINCHILLA_TOKENS_PER_PARAM / tpp, 1),
        "stage1_steps_default": 1000,
        "stage1_token_views": 1000 * (SEQ_LEN - 1),
        "stage1_epochs_over_corpus": round(1000 * (SEQ_LEN - 1) / pretrain_tokens, 2),
        "sft_records_packed": sft_train_records,
        "sft_steps_default": 600,
        "sft_epoch_fraction_seen": (
            round(600 / sft_train_records, 3) if sft_train_records else None
        ),
        "vram_facts_12gb_rtx5070ti": {
            "weights_bf16_bytes": PARAM_COUNT * 2,
            "adamw_state_bf16_bytes": PARAM_COUNT * 2 * 2,
            "grads_bf16_bytes": PARAM_COUNT * 2,
            "static_total_gb": round(PARAM_COUNT * 6 / 1e9, 2),
            "note": (
                "bf16 params + fused-AdamW bf16 states + bf16 grads ≈ "
                f"{PARAM_COUNT * 6 / 1e9:.2f} GB static; README-measured peak "
                "8.46/8.67 GB with gradient checkpointing fits 12 GB. "
                "No pretrained ~1B base model exists under checkpoints/ "
                "(only this project's own undertrained stage1/stage2 "
                "checkpoints), so LoRA/QLoRA continuation is not possible "
                "without downloading an external base (out of scope)."
            ),
        },
    }


# ---------------------------------------------------------------------------
# 8. GGUF metadata dump (both exports)
# ---------------------------------------------------------------------------


def _parse_gguf_meta(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return {"error": "bad magic"}
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        meta: dict[str, Any] = {}
        arrays: dict[str, Any] = {}
        control_count: int | None = None
        for _ in range(kv_count):
            key = read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            if vtype == 8:  # STRING
                meta[key] = read_str()
            elif vtype == 4:  # UINT32
                meta[key] = struct.unpack("<I", f.read(4))[0]
            elif vtype == 6:  # FLOAT32
                meta[key] = struct.unpack("<f", f.read(4))[0]
            elif vtype == 10:  # UINT64
                meta[key] = struct.unpack("<Q", f.read(8))[0]
            elif vtype == 7:  # BOOL
                meta[key] = f.read(1) != b"\x00"
            elif vtype == 9:  # ARRAY: u32 elem type + u64 count + elems
                (etype,) = struct.unpack("<I", f.read(4))
                (n,) = struct.unpack("<Q", f.read(8))
                arrays[key] = {"len": n, "elem_type": etype}
                if key == "tokenizer.ggml.token_type" and etype == 5:
                    cnt = 0
                    for _ in range(n):
                        (v,) = struct.unpack("<i", f.read(4))
                        if v == 3:
                            cnt += 1
                    control_count = cnt
                elif etype == 8:
                    for _ in range(n):
                        (ln,) = struct.unpack("<Q", f.read(8))
                        f.read(ln)
                elif etype in (4, 5, 6):
                    f.read(4 * n)
                elif etype in (0, 1, 2, 3, 7):
                    f.read(n * {0: 1, 1: 1, 2: 2, 3: 2, 7: 1}[etype])
                elif etype in (10, 11, 12):
                    f.read(8 * n)
                else:
                    arrays[key] = {"error": f"unsupported elem type {etype}"}
        return {
            "version": version,
            "tensor_count": tensor_count,
            "kv_count": kv_count,
            "metadata_non_array": meta,
            "array_lengths": arrays,
            "control_token_count": control_count,
            "tokenizer_ggml_pre_present": "tokenizer.ggml.pre" in meta,
        }


def audit_gguf_exports() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("copper-1b-f16.gguf", "copper-1b-q8_0.gguf"):
        p = EXPORTS_DIR / name
        if p.exists():
            out[name] = _parse_gguf_meta(p)
        else:
            out[name] = "MISSING"
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=" * 68)
    print("coPPeR training/SFT pipeline audit (READ-ONLY)")
    print("=" * 68)

    tj = _load_tokenizer_json()
    id_to_tok = _build_id_to_token(tj)

    inventory = audit_data_inventory()
    tok_audit = audit_tokenizer()
    packed = audit_packed_bins(id_to_tok)
    schemas = audit_jsonl_schemas()
    ckpts = audit_checkpoints()
    static = audit_static_code()
    gguf = audit_gguf_exports()

    pretrain_tokens = None
    if isinstance(packed.get("pretrain_train"), dict):
        pretrain_tokens = packed["pretrain_train"]["token_count"]
    sft_train_records = None
    if isinstance(packed.get("sft_train"), dict):
        sft_train_records = packed["sft_train"]["num_records"]
    compute = audit_compute_scale(pretrain_tokens, sft_train_records)

    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "data_inventory": inventory,
        "tokenizer_audit": tok_audit,
        "packed_bin_audit": packed,
        "jsonl_schema_audit": schemas,
        "checkpoint_audit": ckpts,
        "static_code_audit": static,
        "compute_scale": compute,
        "gguf_metadata_dump": gguf,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, default=_json_default)
        f.write("\n")

    # ---- concise stdout summary ----
    print(f"\n[1] data/ inventory: {inventory['file_count']} files")
    for e in inventory["files"]:
        extra = f", lines={e['line_count']}" if "line_count" in e else ""
        print(f"    {e['path']}  {e['bytes']:,} B{extra}")

    print(
        f"\n[2] tokenizer: merged_vocab={tok_audit['merged_vocab_size']}, "
        f"merges={tok_audit['merges_count']}, "
        f"chars/token samples={tok_audit['avg_chars_per_token_samples']}"
    )

    print("\n[3] packed bins:")
    pt = packed.get("pretrain_train")
    if isinstance(pt, dict):
        print(
            f"    pretrain_train: {pt['token_count']:,} tokens "
            f"({pt['reshape_2048']['num_sequences']} x 2048 seqs), "
            f"min={pt['min_id']} max={pt['max_id']}, "
            f"OOB={pt['out_of_range_ge_vocab']}, unique={pt['unique_ids']}"
        )
        print(
            f"    pad/eos/unk fractions: {pt['pad_fraction']} / "
            f"{pt['eos_fraction']} / {pt['unk_fraction']}"
        )
        print("    top-10 tokens:")
        for t in pt["top10"]:
            print(
                f"      id={t['id']:>5}  {t['token']!r:<20} "
                f"count={t['count']:,}  frac={t['fraction']}"
            )
    print(f"    pretrain_eval: {packed.get('pretrain_eval')}")
    for name in ("sft_train", "sft_eval"):
        s = packed.get(name)
        if isinstance(s, dict):
            print(
                f"    {name}: {s['num_records']:,} records x {s['seq_len']}, "
                f"label -100 frac={s['label_minus100_fraction']}, "
                f"zero-valid-label records={s['records_with_zero_valid_labels']}, "
                f"mean valid labels/rec={s['mean_valid_labels_per_record']}"
            )
    compat = packed.get("protocol_sft_qwen_compat")
    if isinstance(compat, dict):
        print(
            f"    protocol_sft_qwen.jsonl: {compat['records']} records, "
            f"schema-accepted={compat['accepted_by_pack_sft_if_explicitly_passed']}, "
            f"in default pack sources: {compat['in_default_pack_sources']}"
        )

    print("\n[4] JSONL schema audit:")
    for fname, s in schemas["per_file"].items():
        if not isinstance(s, dict) or "first_record_keys" not in s:
            print(f"    {fname}: {s}")
            continue
        print(
            f"    {fname}: {s['records']:,} records, keys={s['first_record_keys']}, "
            f"multi_turn={s.get('multi_turn_records', 0)}, "
            f"confirm_before_edit={s.get('confirm_before_edit_records', 0)}"
        )
    print(f"    TOTALS: {schemas['totals']}")

    print("\n[5] checkpoints:")
    n_files = len(ckpts["entries"])
    print(f"    {n_files} files under checkpoints/; trainer states:")
    for ts in ckpts["trainer_states"]:
        print(f"      {ts['path']}: {ts.get('state', ts.get('error'))}")
    print(f"    timing: {ckpts['step_timing']}")
    if "eval_report_json" in ckpts:
        er = ckpts["eval_report_json"]
        print(
            f"    eval_report.json: ppl={er.get('pretrain_eval_perplexity')}, "
            f"sft_loss={er.get('sft_eval_loss')}, probes={er.get('task_probes')}"
        )

    print("\n[6] static code audit — key line citations:")
    for section in (
        "train_copper_hyperparams",
        "train_copper_loss_logic",
        "train_copper_resume",
        "pack_dataset",
        "evaluate_copper",
        "tokenizer_wrapper_sft_masking",
    ):
        print(f"    -- {section}")
        for key, cites_ in static[section].items():
            if isinstance(cites_, str):
                print(f"       {key}: {cites_}")
            else:
                locs = ", ".join(f"L{c['line']}" for c in cites_) or "NO MATCH"
                print(f"       {key}: {locs}")
    print("    -- findings (dynamic status checks):")
    for f_ in static["findings"]:
        tag = "PASS" if f_["status"] == "PASS" else f_["severity"].upper()
        print(f"       [{tag}] {f_['id']}: {f_['detail']}")

    print("\n[7] compute/scale:")
    print(
        f"    pretrain tokens: {compute['pretrain_tokens']:,} / "
        f"{compute['param_count']:,} params = {compute['tokens_per_param']} "
        f"tokens/param"
    )
    print(
        f"    Chinchilla target: {compute['chinchilla_target_tokens']:,} tokens "
        f"-> shortfall x{compute['shortfall_factor_vs_chinchilla']:,}"
    )
    print(f"    stage1 epochs over corpus: {compute['stage1_epochs_over_corpus']}")
    print(
        f"    sft epoch fraction seen (600/{compute['sft_records_packed']}): "
        f"{compute['sft_epoch_fraction_seen']}"
    )

    print("\n[8] GGUF metadata dump:")
    for name, g in gguf.items():
        if not isinstance(g, dict) or "error" in g:
            print(f"    {name}: {g}")
            continue
        m = g["metadata_non_array"]
        print(
            f"    {name}: version={g['version']} tensors={g['tensor_count']} "
            f"file_type={m.get('general.file_type')} "
            f"param_count={m.get('general.parameter_count')}"
        )
        print(
            f"      tokenizer.ggml.model={m.get('tokenizer.ggml.model')!r} "
            f"pre_present={g['tokenizer_ggml_pre_present']} "
            f"bos/eos/pad/unk={m.get('tokenizer.ggml.bos_token_id')}/"
            f"{m.get('tokenizer.ggml.eos_token_id')}/"
            f"{m.get('tokenizer.ggml.pad_token_id')}/"
            f"{m.get('tokenizer.ggml.unk_token_id')} "
            f"CONTROL_count={g['control_token_count']}"
        )
        for k, v in g["array_lengths"].items():
            print(f"      array {k}: len={v.get('len')} elem_type={v.get('elem_type')}")

    print(f"\nreport written: {REPORT_PATH} " f"({REPORT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
