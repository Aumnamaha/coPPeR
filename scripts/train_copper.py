#!/usr/bin/env python3
r"""Single-command two-stage trainer for coPPeR ~1B document Transformer.

Usage:
    # Full training (requires Qwen3.6 unloaded from LM Studio)
    python scripts/train_copper.py --stage all

    # Smoke test (< 15 seconds, works even with Qwen3.6 loaded)
    python scripts/train_copper.py --smoke --checkpoint-dir checkpoints/smoke_verify

    # Resume training
    python scripts/train_copper.py --resume

Stage 1: Causal LM pretraining on packed document tokens (pretrain_train.bin).
Stage 2: Supervised fine-tuning distilled from teacher agents (sft_train_inputs.bin + sft_train_labels.bin).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from model import CopperConfig, CopperForCausalLM

# ---------------------------------------------------------------------------
# VRAM preflight guard
# ---------------------------------------------------------------------------


def check_free_vram(min_gb: float = 10.0) -> None:
    """Check free VRAM and exit with actionable message if insufficient."""
    free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
    free_gb = free_bytes / 1e9
    if free_gb < min_gb:
        print("ERROR: Insufficient free VRAM for training.")
        print(f"  Free:   {free_gb:.2f} GB")
        print(f"  Needed: {min_gb:.1f} GB (set --min-free-vram-gb to lower)")
        print("  Unload Qwen3.6 from LM Studio and retry, or use --smoke mode.")
        sys.exit(1)
    print(f"VRAM check passed: {free_gb:.2f} GB free")


# ---------------------------------------------------------------------------
# Dataset helpers (memory-mapped binary reading)
# ---------------------------------------------------------------------------


def load_bin_array(path: Path, dtype=np.uint16) -> np.ndarray:
    """Load a .bin file as a numpy array."""
    return np.fromfile(str(path), dtype=dtype)


class PretrainDataset(torch.utils.data.Dataset):
    """Memory-efficient dataset that yields fixed-length token chunks from packed bin."""

    def __init__(self, data_path: Path, seq_len: int = 2048) -> None:
        self.tokens = load_bin_array(data_path, np.uint16)
        self.seq_len = seq_len
        # Number of complete sequences we can form
        self.n_seqs = (len(self.tokens)) // seq_len

    def __len__(self) -> int:
        return self.n_seqs

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len
        tokens = self.tokens[start:end]
        # Convention: BOTH x and y hold the full seq_len tokens (unshifted).
        # The loss function applies the single causal shift exactly once
        # (logits[:, :-1] vs y[:, 1:]), so logits[t] is trained to predict
        # tokens[t + 1]. Pre-shifting here caused a double shift (t -> t+2).
        x = torch.from_numpy(tokens).long()
        y = torch.from_numpy(tokens).long()
        return x, y


class SFTDataset(torch.utils.data.Dataset):
    """Memory-efficient dataset for SFT with loss masking."""

    def __init__(self, inputs_path: Path, labels_path: Path) -> None:
        self.inputs = load_bin_array(inputs_path, np.uint16)
        self.labels = load_bin_array(labels_path, np.int32)
        assert len(self.inputs) == len(self.labels), "inputs/labels length mismatch"
        # Each record is seq_len tokens; we step by seq_len
        self.n_records = len(self.inputs) // 2048  # default seq_len

    def __len__(self) -> int:
        return self.n_records

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        offset = idx * 2048
        x = torch.from_numpy(self.inputs[offset : offset + 2048]).long()
        y = torch.from_numpy(self.labels[offset : offset + 2048]).long()
        return x, y


# ---------------------------------------------------------------------------
# LR scheduler (cosine with linear warmup)
# ---------------------------------------------------------------------------


class CosineWarmupScheduler:
    """Cosine decay with linear warmup over warmup_steps.

    LR ramps linearly from ``base_lr / warmup_steps`` up to ``base_lr``
    during warmup, then decays CONTINUOUSLY from ``base_lr`` down to
    ``min_lr_ratio * base_lr`` along the cosine curve
    ``min_lr_ratio + 0.5 * (1 - min_lr_ratio) * (1 + cos(pi * progress))``.
    There is no discontinuous jump at the warmup/decay boundary (the old
    ``0.1 * (1 + cos(...))`` form dropped LR from 1.0*base_lr straight to
    0.2*base_lr at warmup end).
    """

    def __init__(
        self, optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1
    ):
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        self.base_lr = optimizer.param_groups[0]["lr"]
        self.last_step = -1

    def step(self, current_step: int) -> None:
        self.last_step = current_step
        if current_step < self.warmup_steps:
            lr = self.base_lr * (current_step + 1) / self.warmup_steps
        else:
            progress = (current_step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            progress = min(1.0, max(0.0, progress))
            lr = self.base_lr * (
                self.min_lr_ratio
                + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
            )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def state_dict(self) -> dict:
        """Serializable state for checkpoint resume."""
        return {
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "base_lr": self.base_lr,
            "last_step": self.last_step,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore state from a checkpoint and re-apply the last LR."""
        self.total_steps = state.get("total_steps", self.total_steps)
        self.warmup_steps = state.get("warmup_steps", self.warmup_steps)
        self.min_lr_ratio = state.get("min_lr_ratio", self.min_lr_ratio)
        self.base_lr = state.get("base_lr", self.base_lr)
        last = state.get("last_step", -1)
        if last is not None and last >= 0:
            self.step(int(last))


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def save_checkpoint(
    model: CopperForCausalLM,
    checkpoint_dir: Path,
    stage: str,
    global_step: int,
    loss: float | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: CosineWarmupScheduler | None = None,
) -> None:
    """Save model weights and trainer state.

    When *optimizer* / *scheduler* are provided, their state dicts are stored
    inside ``trainer_state.pt`` so ``--resume`` can restore true training
    state (previously only the step count and loss were persisted).
    """
    ckpt_path = checkpoint_dir / f"stage{stage}_step{global_step}"
    ckpt_path.mkdir(parents=True, exist_ok=True)

    # Save model via safetensors (reuse method from model.py)
    model.save_pretrained(ckpt_path)

    # Save trainer state
    state: dict = {"step": global_step, "loss": loss}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    torch.save(state, ckpt_path / "trainer_state.pt")


def _checkpoint_step_key(directory: Path) -> int:
    """Numeric step extracted from a checkpoint directory name (e.g. step1000)."""
    match = re.search(r"step(\d+)", directory.name)
    return int(match.group(1)) if match else -1


def load_checkpoint(
    checkpoint_dir: Path,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[CopperForCausalLM, dict]:
    """Load model and trainer state from a checkpoint directory.

    Checkpoint subdirectories are ordered by their NUMERIC step integer
    (``stage1_step1000`` > ``stage1_step800``); plain lexicographic ordering
    used to select ``stage1_step800`` over ``stage1_step1000``.
    """
    # Find latest stage dir by numeric step
    stages = sorted(
        [d for d in checkpoint_dir.iterdir() if d.is_dir()],
        key=_checkpoint_step_key,
        reverse=True,
    )
    if not stages:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    ckpt_path = stages[0]
    model = CopperForCausalLM.from_pretrained(ckpt_path, device=device, dtype=dtype)
    state = torch.load(ckpt_path / "trainer_state.pt", weights_only=False)
    return model, state


# ---------------------------------------------------------------------------
# Training step helpers
# ---------------------------------------------------------------------------


def _build_optimizer(model, lr: float) -> torch.optim.Optimizer:
    """Build AdamW with ``fused=True`` only when ALL parameters live on CUDA.

    The coPPeR-2B n-gram embedding table can be CPU-offloaded
    (``ngram_offload_cpu=True``); fused AdamW does not support CPU
    parameters, so we fall back to the unfused implementation in that case.
    All-CUDA (copper-1b) behaviour is unchanged.
    """
    params = list(model.parameters())
    use_fused = all(p.is_cuda for p in params)
    return torch.optim.AdamW(params, lr=lr, fused=use_fused)


def _model_has_mtp(model) -> bool:
    """True when the model exposes an MTP head (copper-2b with mtp_steps > 0).

    Duck-typed models (e.g. lightweight test oracles) without an ``mtp_head``
    attribute keep working: they are called without ``return_mtp``.
    """
    return getattr(getattr(model, "mtp_head", None), "mtp_steps", 0) > 0


def train_step_causal_lm(model, batch_x, batch_y, optimizer, grad_accum_steps):
    """Single training step for causal LM pretraining.

    Single-shift convention: *batch_x* and *batch_y* hold the SAME full
    sequence of length ``seq_len`` (see :class:`PretrainDataset`). The shift
    is applied exactly once here: ``logits[:, :-1]`` predicts
    ``batch_y[:, 1:]``, i.e. position *t* is trained to predict token *t+1*.

    When the model has an MTP head (``mtp_steps > 0``), the MTP auxiliary
    cross-entropy (position *t* predicts token *t+2*) is added weighted by
    ``mtp_loss_weight`` BEFORE grad-accum scaling; the returned scalar is
    main + weighted-MTP loss (still unscaled).
    """
    if _model_has_mtp(model):
        out = model(input_ids=batch_x, return_mtp=True)
    else:
        out = model(input_ids=batch_x)
    logits = out["logits"]
    shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
    shift_labels = batch_y[:, 1:].reshape(-1)
    raw_loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
    mtp_logits = out.get("mtp_logits")
    if mtp_logits is not None:
        # MTP position t predicts token t+2; drop the final position whose
        # target (token index S) lies outside the sequence.
        mtp_pred = mtp_logits[:, :-1, :].reshape(-1, mtp_logits.size(-1))
        mtp_targ = batch_y[:, 2:].reshape(-1)
        mtp_loss = F.cross_entropy(mtp_pred, mtp_targ, ignore_index=-100)
        raw_loss = raw_loss + model.config.mtp_loss_weight * mtp_loss
    # Backward uses the grad-accum-scaled loss; the RETURNED scalar is the
    # true unscaled micro-batch mean cross-entropy (same scale as
    # evaluate_copper.py), independent of grad_accum_steps.
    scaled_loss = raw_loss / grad_accum_steps
    scaled_loss.backward()
    return float(raw_loss.detach().item())


def train_step_sft(model, batch_x, batch_y, optimizer, grad_accum_steps):
    """Single training step for SFT with -100 masked labels."""
    # Full forward pass computes loss internally when labels are provided;
    # we compute manually here to control gradient accumulation.

    # Manual loss computation to match the model's internal logic
    if _model_has_mtp(model):
        full_logits = model(input_ids=batch_x, return_mtp=True)
    else:
        full_logits = model(input_ids=batch_x)
    logits_sft = full_logits["logits"]
    shift_logits = logits_sft[:, :-1, :].reshape(-1, logits_sft.size(-1))
    shift_labels = batch_y[:, 1:].reshape(-1).to(shift_logits.device)
    valid_mask = shift_labels != -100

    if not valid_mask.any():
        # No valid labels — reuse the forward pass we already computed with a
        # zero loss that still supports backward (no second forward pass).
        raw_loss = logits_sft[:, -1, :].sum() * 0.0
    else:
        raw_loss = F.cross_entropy(
            shift_logits[valid_mask], shift_labels[valid_mask], ignore_index=-100
        )
    mtp_logits = full_logits.get("mtp_logits")
    if mtp_logits is not None:
        # MTP auxiliary loss: position t predicts token t+2 (masked labels).
        mtp_pred = mtp_logits[:, :-1, :].reshape(-1, mtp_logits.size(-1))
        mtp_targ = batch_y[:, 2:].reshape(-1)
        mtp_mask = mtp_targ != -100
        if mtp_mask.any():
            mtp_loss = F.cross_entropy(mtp_pred[mtp_mask], mtp_targ[mtp_mask])
            raw_loss = raw_loss + model.config.mtp_loss_weight * mtp_loss
    # Backward uses the grad-accum-scaled loss; the RETURNED scalar is the
    # true unscaled micro-batch mean cross-entropy (see train_step_causal_lm).
    scaled_loss = raw_loss / grad_accum_steps
    scaled_loss.backward()
    return float(raw_loss.detach().item())


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------


def run_stage_pretrain(
    model: CopperForCausalLM,
    packed_dir: Path,
    checkpoint_dir: Path,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    seq_len: int = 2048,
    resume_from: str | None = None,
) -> dict:
    """Run Stage 1 causal LM pretraining.

    ``steps`` counts OPTIMIZER steps; each optimizer step consumes
    ``grad_accum`` micro-batches whose gradients are truly accumulated
    (zero_grad at window start, loss divided by ``grad_accum`` inside the
    train step, clip + optimizer.step once per window).
    """
    device = next(model.parameters()).device
    print(f"\n{'='*60}")
    print("STAGE 1: Causal LM Pretraining")
    print(f"{'='*60}")

    data_path = packed_dir / "pretrain_train.bin"
    if not data_path.exists():
        raise FileNotFoundError(f"Packed pretrain data not found: {data_path}")

    dataset = PretrainDataset(data_path, seq_len=seq_len)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )

    optimizer = _build_optimizer(model, lr)
    total_steps = steps
    warmup_steps = max(10, int(steps * 0.05))
    scheduler = CosineWarmupScheduler(optimizer, total_steps, warmup_steps)

    start_step = 0
    if resume_from:
        saved_model, state = load_checkpoint(Path(resume_from), device=str(device))
        model.load_state_dict(saved_model.state_dict())
        # Restore true optimizer / scheduler state when the checkpoint has it
        # (older checkpoints without these keys simply keep fresh state).
        opt_state = state.get("optimizer")
        if opt_state:
            optimizer.load_state_dict(opt_state)
        sched_state = state.get("scheduler")
        if sched_state:
            scheduler.load_state_dict(sched_state)
        start_step = state.get("step", 0)
        print(f"Resumed from step {start_step}")

    model.train()
    global_step = start_step
    running_loss = 0.0
    losses_recorded: list[float] = []
    peak_vram = 0.0

    # Validate token ID bounds before any CUDA transfer
    vocab_size = model.config.vocab_size if hasattr(model, "config") else 32768

    def _validate_tokens(x: torch.Tensor) -> None:
        mx = x.max().item()
        mn = x.min().item()
        if mn < 0 or mx >= vocab_size:
            raise ValueError(
                f"Token ID out of range [0, {vocab_size}): " f"min={mn}, max={mx}"
            )

    data_loader_iter = iter(dataloader)
    pbar = tqdm(range(steps), desc="Pretrain", initial=start_step)
    for _ in pbar:
        # One optimizer step per outer iteration, accumulating gradients
        # across `grad_accum` micro-batches (each micro-loss is divided by
        # grad_accum inside train_step_causal_lm).
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_count = 0
        for _micro in range(grad_accum):
            try:
                batch_x, batch_y = next(data_loader_iter)
            except StopIteration:
                data_loader_iter = iter(dataloader)
                batch_x, batch_y = next(data_loader_iter)

            # CPU bounds check before transferring to CUDA
            _validate_tokens(batch_x)

            loss_val = train_step_causal_lm(
                model, batch_x.to(device), batch_y.to(device), optimizer, grad_accum
            )
            accum_loss += loss_val
            micro_count += 1
        # Logged / trainer-state loss is the MEAN unscaled micro-batch
        # cross-entropy over the accumulation window (same scale as
        # evaluate_copper.py), never the grad_accum-inflated sum.
        window_loss = accum_loss / max(1, micro_count)
        running_loss += window_loss

        global_step += 1
        scheduler.step(global_step - 1)

        # Gradient clipping + optimizer update once per accumulation window
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        losses_recorded.append(window_loss)
        pbar.set_postfix(
            {
                "loss": f"{window_loss:.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            }
        )

        # Periodic checkpointing (persists optimizer + scheduler state)
        if global_step % max(1, steps // 5) == 0 and not getattr(
            run_stage_pretrain, "_smoke", False
        ):
            save_checkpoint(
                model,
                checkpoint_dir / "stage1_pretrain_latest",
                1,
                global_step,
                window_loss,
                optimizer=optimizer,
                scheduler=scheduler,
            )

        mem = torch.cuda.max_memory_allocated() / 1e9
        peak_vram = max(peak_vram, mem)

    avg_loss = np.mean(losses_recorded[-10:]) if losses_recorded else 0.0
    print(
        f"\nPretraining complete: {global_step} steps, avg loss={avg_loss:.4f}, peak VRAM={peak_vram:.2f} GB"
    )
    return {
        "start_loss": losses_recorded[0] if losses_recorded else None,
        "end_loss": avg_loss,
        "steps": global_step,
        "peak_vram_gb": peak_vram,
    }


def run_stage_sft(
    model: CopperForCausalLM,
    packed_dir: Path,
    checkpoint_dir: Path,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    resume_from: str | None = None,
) -> dict:
    """Run Stage 2 SFT distillation.

    ``steps`` counts OPTIMIZER steps; each optimizer step consumes
    ``grad_accum`` micro-batches whose gradients are truly accumulated.
    """
    device = next(model.parameters()).device
    print(f"\n{'='*60}")
    print("STAGE 2: Supervised Fine-Tuning (Teacher Distillation)")
    print(f"{'='*60}")

    inputs_path = packed_dir / "sft_train_inputs.bin"
    labels_path = packed_dir / "sft_train_labels.bin"
    if not inputs_path.exists():
        raise FileNotFoundError(f"Packed SFT data not found: {inputs_path}")

    dataset = SFTDataset(inputs_path, labels_path)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )

    optimizer = _build_optimizer(model, lr)
    total_steps = steps
    warmup_steps = max(10, int(steps * 0.05))
    scheduler = CosineWarmupScheduler(optimizer, total_steps, warmup_steps)

    start_step = 0
    if resume_from:
        ckpt_path = Path(resume_from)
        try:
            saved_model, state = load_checkpoint(ckpt_path, device=str(device))
            model.load_state_dict(saved_model.state_dict())
            # Restore true optimizer / scheduler state when available.
            opt_state = state.get("optimizer")
            if opt_state:
                optimizer.load_state_dict(opt_state)
            sched_state = state.get("scheduler")
            if sched_state:
                scheduler.load_state_dict(sched_state)
            start_step = state.get("step", 0)
            print(f"Resumed from step {start_step}")
        except FileNotFoundError:
            # Checkpoint has no trainer_state.pt — just load weights
            saved_model = CopperForCausalLM.from_pretrained(
                ckpt_path, device=str(device), dtype=model.parameters().__next__().dtype
            )
            model.load_state_dict(saved_model.state_dict())
            print(
                f"Loaded weights from {ckpt_path} (no trainer state; starting at step 0)"
            )

    model.train()
    global_step = start_step
    losses_recorded: list[float] = []
    peak_vram = 0.0

    # Validate token ID bounds before any CUDA transfer
    vocab_size_sft = model.config.vocab_size if hasattr(model, "config") else 32768

    def _validate_tokens_sft(x: torch.Tensor) -> None:
        mx = x.max().item()
        mn = x.min().item()
        # Labels can contain -100 (ignore_index); only validate input_ids >= 0
        if mn < 0 or mx >= vocab_size_sft:
            raise ValueError(
                f"Token ID out of range [0, {vocab_size_sft}): " f"min={mn}, max={mx}"
            )

    data_loader_iter = iter(dataloader)
    pbar = tqdm(range(steps), desc="SFT", initial=start_step)
    for _ in pbar:
        # One optimizer step per outer iteration, accumulating gradients
        # across `grad_accum` micro-batches.
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_count = 0
        for _micro in range(grad_accum):
            try:
                batch_x, batch_y = next(data_loader_iter)
            except StopIteration:
                data_loader_iter = iter(dataloader)
                batch_x, batch_y = next(data_loader_iter)

            # CPU bounds check before transferring to CUDA (validate inputs only; labels may have -100)
            _validate_tokens_sft(batch_x)

            loss_val = train_step_sft(
                model, batch_x.to(device), batch_y.to(device), optimizer, grad_accum
            )
            accum_loss += loss_val
            micro_count += 1
        # Logged / trainer-state loss is the MEAN unscaled micro-batch
        # cross-entropy over the accumulation window (same scale as
        # evaluate_copper.py), never the grad_accum-inflated sum.
        window_loss = accum_loss / max(1, micro_count)

        global_step += 1
        scheduler.step(global_step - 1)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        losses_recorded.append(window_loss)
        pbar.set_postfix(
            {
                "loss": f"{window_loss:.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            }
        )

        if global_step % max(1, steps // 5) == 0 and not getattr(
            run_stage_sft, "_smoke", False
        ):
            save_checkpoint(
                model,
                checkpoint_dir / "stage2_sft_latest",
                2,
                global_step,
                window_loss,
                optimizer=optimizer,
                scheduler=scheduler,
            )

        mem = torch.cuda.max_memory_allocated() / 1e9
        peak_vram = max(peak_vram, mem)

    avg_loss = np.mean(losses_recorded[-10:]) if losses_recorded else 0.0
    print(
        f"\nSFT complete: {global_step} steps, avg loss={avg_loss:.4f}, peak VRAM={peak_vram:.2f} GB"
    )
    return {
        "start_loss": losses_recorded[0] if losses_recorded else None,
        "end_loss": avg_loss,
        "steps": global_step,
        "peak_vram_gb": peak_vram,
    }


def save_final(model: CopperForCausalLM, checkpoint_dir: Path) -> Path:
    """Save the final trained model."""
    final_path = checkpoint_dir / "copper_1b_final"
    model.save_pretrained(final_path)
    print(f"\nFinal model saved to {final_path}")
    return final_path


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="coPPeR two-stage trainer")
    parser.add_argument("--stage", choices=["all", "pretrain", "sft"], default="all")
    parser.add_argument("--packed-dir", type=Path, default=Path("data/packed"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    # -1.0 sentinel means "use auto-default" (10.0 for normal training, 0.5 for smoke)
    parser.add_argument("--min-free-vram-gb", type=float, default=-1.0)
    parser.add_argument("--pretrain-steps", type=int, default=1000)
    parser.add_argument("--sft-steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--lr-pretrain", type=float, default=3e-4)
    parser.add_argument("--lr-sft", type=float, default=5e-5)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to a checkpoint directory (e.g. checkpoints/copper_1b_final) to warm-start SFT training from.",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run tiny 2-layer smoke test (<15s)"
    )
    parser.add_argument(
        "--arch",
        choices=["copper-1b", "copper-2b"],
        default="copper-1b",
        help="Model architecture variant: copper-1b (default) or copper-2b "
        "(RAM-offloaded n-gram table + MTP head).",
    )

    args = parser.parse_args()

    # Smoke mode: use tiny config for fast verification
    if args.smoke:
        print("=== SMOKE MODE (tiny 2-layer model, 6 steps per stage) ===")
        if args.arch == "copper-2b":
            # Tiny copper-2b: small n-gram table + MTP head so the smoke run
            # completes in <1s with <50 MB extra RAM on CPU.
            print("--- arch: copper-2b (tiny n-gram table + MTP head) ---")
            cfg = CopperConfig(
                vocab_size=32768,  # match tokenizer; only +~2 MB embedding for tiny model
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=args.seq_len,
                use_ngram_table=True,
                ngram_num_buckets=1024,
                ngram_dim=32,
                ngram_orders=(2, 3),
                ngram_offload_cpu=True,
                mtp_steps=1,
                mtp_loss_weight=0.3,
                arch="copper-2b",
            )
        else:
            cfg = CopperConfig(
                vocab_size=32768,  # match tokenizer; only +~2 MB embedding for tiny model
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=args.seq_len,
            )
        # Default 0.5 GB for smoke, but respect explicit --min-free-vram-gb overrides
        if args.min_free_vram_gb >= 0:
            min_vram = max(0.5, args.min_free_vram_gb)
        else:
            min_vram = 0.5
    else:
        if args.arch == "copper-2b":
            print("--- arch: copper-2b (full n-gram table + MTP head) ---")
            cfg = CopperConfig.copper_2b()
        else:
            cfg = CopperConfig()
        # Default 10.0 GB for full training, or explicit override
        if args.min_free_vram_gb >= 0:
            min_vram = args.min_free_vram_gb
        else:
            min_vram = 10.0

    torch.cuda.empty_cache()
    check_free_vram(min_vram)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Create model
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = CopperForCausalLM(cfg).to(device).to(dtype)
    model.enable_gradient_checkpointing()
    params = model.count_parameters()
    print(f"Model: {params:,} parameters, dtype={dtype}")
    if cfg.use_ngram_table or cfg.mtp_steps > 0:
        breakdown = model.parameter_breakdown()
        print(
            "Parameter breakdown: "
            + ", ".join(f"{k}={v:,}" for k, v in breakdown.items())
        )
        if cfg.ngram_offload_cpu and model.ngram_table is not None:
            print(
                f"n-gram table device: {model.ngram_table.table.weight.device} "
                f"(backbone device: {device})"
            )

    # Ensure checkpoint dir exists
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # Stage 1: Pretraining
    if args.stage in ("all", "pretrain"):
        resume_path = None
        if args.resume and (args.checkpoint_dir / "stage1_pretrain_latest").exists():
            resume_path = str(args.checkpoint_dir / "stage1_pretrain_latest")
        results["pretrain"] = run_stage_pretrain(
            model,
            args.packed_dir,
            args.checkpoint_dir,
            steps=args.pretrain_steps if not args.smoke else 6,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr_pretrain,
            seq_len=args.seq_len,
            resume_from=resume_path,
        )

    # Stage 2: SFT
    if args.stage in ("all", "sft"):
        resume_path = None
        if args.resume and (args.checkpoint_dir / "stage2_sft_latest").exists():
            resume_path = str(args.checkpoint_dir / "stage2_sft_latest")
        # --resume-from takes priority: load from arbitrary checkpoint for warm-start
        if args.resume_from:
            resume_path = args.resume_from
            print(f"Warm-starting SFT from {args.resume_from}")
        results["sft"] = run_stage_sft(
            model,
            args.packed_dir,
            args.checkpoint_dir,
            steps=args.sft_steps if not args.smoke else 6,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr_sft,
            resume_from=resume_path,
        )

    # Save final checkpoint
    save_final(model, args.checkpoint_dir)

    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}")
    for stage_name, res in results.items():
        print(
            f"  {stage_name}: start_loss={res['start_loss']}, end_loss={res['end_loss']:.4f}, steps={res['steps']}"
        )

    return results


if __name__ == "__main__":
    main()
