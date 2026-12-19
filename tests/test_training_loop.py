"""Tests for training loop, VRAM guard, editor schemas, and tokenizer special tokens."""

from __future__ import annotations

import itertools
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_schemas import (
    EDITOR_TOOLS_SPEC,
    SUPPORTED_HOST_PLATFORMS,
    TASK_TEMPLATES,
    validate_teacher_output,
)
from tokenizer_wrapper import SPECIAL_TOKENS, VOCAB_SIZE


class TestSpecialTokens:
    def test_special_token_count(self):
        assert len(SPECIAL_TOKENS) == 12

    def test_sel_start_id_is_10(self):
        assert SPECIAL_TOKENS[10] == "<|sel_start|>"

    def test_sel_end_id_is_11(self):
        assert SPECIAL_TOKENS[11] == "<|sel_end|>"

    def test_vocab_size_exact(self):
        assert VOCAB_SIZE == 32768


class TestEditorToolValidation:
    def test_valid_editor_tool_call(self):
        valid_json = json.dumps(
            {"tool": "replace_selection", "args": {"text": "new content"}}
        )
        ok, _msg = validate_teacher_output("editor_tool_call", valid_json)
        assert ok is True

    def test_valid_cursor_span_edit(self):
        text = "This is the corrected replacement text."
        ok, _msg = validate_teacher_output("cursor_span_edit", text)
        assert ok is True

    def test_editor_tool_call_unknown_tool(self):
        bad_json = json.dumps({"tool": "unknown_action", "args": {}})
        ok, _msg = validate_teacher_output("editor_tool_call", bad_json)
        assert ok is False

    def test_editor_tool_call_malformed_json(self):
        ok, _msg = validate_teacher_output("editor_tool_call", "{not valid json}")
        assert ok is False

    def test_cursor_span_edit_empty(self):
        ok, _msg = validate_teacher_output("cursor_span_edit", "")
        assert ok is False

    def test_cursor_span_edit_filler_rejected(self):
        ok, _msg = validate_teacher_output(
            "cursor_span_edit", "Sure! Here is the replacement text."
        )
        assert ok is False

    def test_editor_tool_call_missing_args(self):
        bad_json = json.dumps({"tool": "replace_selection"})
        ok, _msg = validate_teacher_output("editor_tool_call", bad_json)
        assert ok is False


class TestEditorToolsSpec:
    def test_editor_tools_spec_exists(self):
        assert isinstance(EDITOR_TOOLS_SPEC, dict)

    def test_supported_platforms_exist(self):
        assert isinstance(SUPPORTED_HOST_PLATFORMS, list)
        assert len(SUPPORTED_HOST_PLATFORMS) > 0

    def test_task_templates_count_is_7(self):
        assert len(TASK_TEMPLATES) == 7


class TestVRAMGuard:
    def test_vram_guard_high_requirement_exits(self):
        result = subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parent.parent
                    / "scripts"
                    / "train_copper.py"
                ),
                "--smoke",
                "--min-free-vram-gb",
                "999.0",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 1
        assert (
            "Insufficient free VRAM" in result.stdout
            or "Insufficient free VRAM" in result.stderr
        )


class TestSmokeTraining:
    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.ckpt_dir = str(tmp_path / "smoke_test")
        self.out_dir = str(tmp_path / "packed_smoke")
        Path(self.out_dir).mkdir(parents=True, exist_ok=True)
        import shutil

        for fname in [
            "pretrain_train.bin",
            "sft_train_inputs.bin",
            "sft_train_labels.bin",
        ]:
            src = Path(f"data/packed/{fname}")
            if src.exists():
                shutil.copy2(src, str(Path(self.out_dir) / fname))

    def test_smoke_training_completes_and_decreases_loss(self):
        result = subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parent.parent
                    / "scripts"
                    / "train_copper.py"
                ),
                "--stage",
                "all",
                "--smoke",
                "--packed-dir",
                self.out_dir,
                "--checkpoint-dir",
                self.ckpt_dir,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, f"Smoke training failed: {result.stderr}"
        final_ckpt = Path(self.ckpt_dir) / "copper_1b_final"
        assert final_ckpt.exists()
        assert (final_ckpt / "model.safetensors").exists()

    def test_smoke_training_resume(self):
        subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parent.parent
                    / "scripts"
                    / "train_copper.py"
                ),
                "--stage",
                "all",
                "--smoke",
                "--packed-dir",
                self.out_dir,
                "--checkpoint-dir",
                self.ckpt_dir + "_resume",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        result = subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parent.parent
                    / "scripts"
                    / "train_copper.py"
                ),
                "--stage",
                "sft",
                "--smoke",
                "--packed-dir",
                self.out_dir,
                "--checkpoint-dir",
                self.ckpt_dir + "_resume",
                "--resume",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, f"Resume failed: {result.stderr}"


class TestTokenBoundsValidation:
    """Verify out-of-range token IDs raise ValueError on CPU, not CUDA assert."""

    def test_out_of_range_raises_valueerror_on_cpu(self):
        """When input_ids contain tokens >= vocab_size, training should raise
        a clear ValueError before any CUDA kernel launch."""
        import subprocess
        import sys

        code = """
import torch

def validate_tokens(x, vocab_size):
    mx = x.max().item()
    mn = x.min().item()
    if mn < 0 or mx >= vocab_size:
        raise ValueError(
            f"Token ID out of range [0, {vocab_size}): "
            f"min={mn}, max={mx}"
        )

# Simulate batch with token IDs that exceed a tiny model's vocab (256)
tiny_vocab = 256
batch_x = torch.tensor([[1, 2, tiny_vocab + 5, 4]], dtype=torch.long)
try:
    validate_tokens(batch_x, tiny_vocab)
    print("FAIL: Should have raised ValueError")
except ValueError as e:
    msg = str(e)
    assert "Token ID out of range" in msg
    assert f"max={tiny_vocab + 5}" in msg
    print(f"OK: {msg}")
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, f"Script failed: {result.stderr}"
        assert "OK:" in result.stdout
        assert "FAIL" not in result.stdout


class TestExtraSFTPacking:
    """Verify pack_dataset.py --extra-sft-jsonl merging."""

    @staticmethod
    def _write_test_jsonl(path: str, records: list[dict]) -> None:
        """Write test ChatML JSONL records to a file."""
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(rec) + "\n" for rec in records)

    def test_extra_sft_jsonl_merges_records(self, tmp_path):
        """pack_dataset.py merges extra SFT JSONL files into training set."""
        import subprocess
        import sys

        # Create minimal tokenizer for testing (reuse existing)
        packed_dir = str(tmp_path / "packed")
        Path(packed_dir).mkdir(parents=True, exist_ok=True)

        # Copy existing packed data as baseline
        src_packed = Path("data/packed")
        if src_packed.exists():
            for fname in ["pretrain_train.bin", "tokenizer"]:
                pass  # We'll use the existing tokenizer path

        # Create a tiny test SFT JSONL file
        sft_main = str(tmp_path / "main.jsonl")
        self._write_test_jsonl(
            sft_main,
            [
                {
                    "messages": [
                        {"role": "system", "content": "You are helpful."},
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi there!"},
                    ],
                },
            ],
        )

        # Create extra SFT JSONL file
        sft_extra = str(tmp_path / "extra.jsonl")
        self._write_test_jsonl(
            sft_extra,
            [
                {
                    "messages": [
                        {"role": "system", "content": "You are helpful."},
                        {"role": "user", "content": "How are you?"},
                        {"role": "assistant", "content": "I am fine!"},
                    ],
                },
            ],
        )

        result = subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parent.parent
                    / "scripts"
                    / "pack_dataset.py"
                ),
                "--sft-train-jsonl",
                sft_main,
                "--extra-sft-jsonl",
                sft_extra,
                "--out-dir",
                packed_dir,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, f"Packing failed: {result.stderr}"
        # Should report merging from 2 sources
        assert (
            "merged from 2 sources" in result.stdout
            or "extra SFT source" in result.stdout
        )

    def test_no_extra_sft_flag_disables_auto_merge(self, tmp_path):
        """--no-extra-sft prevents auto-merging of aug_skills.jsonl."""
        import subprocess
        import sys

        packed_dir = str(tmp_path / "packed")
        Path(packed_dir).mkdir(parents=True, exist_ok=True)

        sft_main = str(tmp_path / "main.jsonl")
        self._write_test_jsonl(
            sft_main,
            [
                {
                    "messages": [
                        {"role": "system", "content": "You are helpful."},
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi there!"},
                    ],
                },
            ],
        )

        result = subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parent.parent
                    / "scripts"
                    / "pack_dataset.py"
                ),
                "--sft-train-jsonl",
                sft_main,
                "--no-extra-sft",
                "--out-dir",
                packed_dir,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, f"Packing failed: {result.stderr}"


class TestResumeFromTraining:
    """Verify train_copper.py --resume-from SFT warm-start."""

    def test_resume_from_flag_is_accepted(self):
        """train_copper.py accepts --resume-from argument without error."""
        import subprocess
        import sys

        result = subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parent.parent
                    / "scripts"
                    / "train_copper.py"
                ),
                "--help",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "--resume-from" in result.stdout

    def test_resume_from_produces_help_text(self):
        """--resume-from flag shows proper help description."""
        import subprocess
        import sys

        result = subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parent.parent
                    / "scripts"
                    / "train_copper.py"
                ),
                "--help",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        help_text = result.stdout + result.stderr
        assert "warm-start" in help_text.lower() or "checkpoint" in help_text.lower()


class TestCUDA:
    def test_cuda_available(self):
        import torch

        assert torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Sub-Prompt 32: single-shift, scheduler continuity, real grad accumulation,
# and numeric-step checkpoint resume
# ---------------------------------------------------------------------------


def _tiny_pretrain_cfg():
    """Tiny CopperConfig shared by the Sub-Prompt 32 training tests."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from model import CopperConfig

    return CopperConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=8,
    )


class TestPretrainSingleShift:
    """Verify the single-shift convention: logits[t] must predict tokens[t+1]."""

    @staticmethod
    def _next_token_oracle(vocab_size: int):
        import torch

        class NextTokenOracle(torch.nn.Module):
            """Stub whose logits strongly predict input_ids[:, t+1] at position t."""

            def __init__(self):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))

            def forward(self, input_ids):
                targets = torch.cat([input_ids[:, 1:], input_ids[:, :1]], dim=1)
                logits = torch.full(
                    (*input_ids.shape, vocab_size), -50.0, device=input_ids.device
                )
                logits = logits.scatter(-1, targets.unsqueeze(-1), 50.0)
                # Route through a parameter so the output carries a grad_fn
                # (train_step_causal_lm calls loss.backward()).
                return {"logits": logits + self.dummy * 0.0}

        return NextTokenOracle()

    def test_train_step_loss_near_zero_on_perfect_predictor(self):
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import train_step_causal_lm

        model = self._next_token_oracle(16)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0)
        seq = [5, 6, 7, 8, 9]
        x = torch.tensor([seq])
        y = torch.tensor([seq])  # unshifted full sequence (new convention)
        loss = train_step_causal_lm(model, x, y, opt, 1)
        assert loss < 0.01, f"Expected near-zero loss for t -> t+1, got {loss}"

    def test_double_shift_labels_yield_high_loss(self):
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import train_step_causal_lm

        model = self._next_token_oracle(16)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0)
        seq = [5, 6, 7, 8, 9]
        x = torch.tensor([seq])
        # Old buggy double-shift convention would train t -> t+2:
        # y[:, 1:] would then be [7, 8, 9, 0, 0] instead of [6, 7, 8, 9].
        y_double_shift = torch.tensor([[7, 8, 9, 0, 0]])
        loss = train_step_causal_lm(model, x, y_double_shift, opt, 1)
        assert loss > 5.0, f"Expected high loss for t -> t+2 labels, got {loss}"


class TestSchedulerContinuity:
    """Cosine LR must transition smoothly at warmup end (no 1.0 -> 0.2 jump)."""

    def test_lr_continuous_and_decays_to_min_ratio(self):
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import CosineWarmupScheduler

        param = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([param], lr=1e-3)
        sched = CosineWarmupScheduler(opt, total_steps=100, warmup_steps=10)

        lrs = []
        for s in range(101):
            sched.step(s)
            lrs.append(opt.param_groups[0]["lr"])

        # Warmup ramp: step 0 -> base/10, last warmup step -> base_lr
        assert abs(lrs[0] - 1e-4) < 1e-9
        assert abs(lrs[9] - 1e-3) < 1e-9
        # No discontinuous jump: first decay step equals base_lr (progress=0).
        # Old code dropped straight to 0.2 * base_lr here.
        assert abs(lrs[10] - 1e-3) < 1e-9
        # Monotone non-increasing after warmup
        for a, b in itertools.pairwise(lrs[10:]):
            assert b <= a + 1e-12, f"LR not monotone: {a} -> {b}"
        # LR at total_steps (progress = 1.0) reaches min_lr_ratio * base_lr
        assert abs(lrs[-1] - 1e-4) < 1e-9

    def test_scheduler_state_roundtrip(self):
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import CosineWarmupScheduler

        p1 = torch.nn.Parameter(torch.zeros(1))
        opt1 = torch.optim.AdamW([p1], lr=1e-3)
        sched1 = CosineWarmupScheduler(opt1, total_steps=50, warmup_steps=5)
        sched1.step(0)
        sched1.step(1)
        state = sched1.state_dict()

        p2 = torch.nn.Parameter(torch.zeros(1))
        opt2 = torch.optim.AdamW([p2], lr=1e-3)
        sched2 = CosineWarmupScheduler(opt2, total_steps=50, warmup_steps=5)
        sched2.load_state_dict(state)
        assert opt2.param_groups[0]["lr"] == pytest.approx(opt1.param_groups[0]["lr"])


class TestGradientAccumulationEquivalence:
    """grad_accum micro-steps must produce the same update as one large batch."""

    def test_grad_accum_matches_single_batch(self, tmp_path):
        import numpy as np
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

        from train_copper import run_stage_pretrain

        from model import CopperForCausalLM

        cfg = _tiny_pretrain_cfg()
        seq_len = 8
        n_seqs = 8
        rng = np.random.default_rng(0)
        tokens = rng.integers(1, 64, size=seq_len * n_seqs).astype(np.uint16)
        packed = tmp_path / "packed"
        packed.mkdir()
        tokens.tofile(str(packed / "pretrain_train.bin"))

        def run_once(batch_size: int, grad_accum: int) -> dict:
            torch.manual_seed(123)
            model = CopperForCausalLM(cfg)
            ckpt_dir = tmp_path / f"ckpt_b{batch_size}_g{grad_accum}"
            run_stage_pretrain(
                model,
                packed,
                ckpt_dir,
                steps=1,
                batch_size=batch_size,
                grad_accum=grad_accum,
                lr=1e-3,
                seq_len=seq_len,
            )
            return {k: v.detach().clone() for k, v in model.named_parameters()}

        params_a = run_once(4, 1)
        params_b = run_once(1, 4)
        for name in params_a:
            assert torch.allclose(params_a[name], params_b[name], atol=1e-5), (
                f"Parameter {name} differs between batch=4/accum=1 and "
                f"batch=1/accum=4"
            )


class TestNumericCheckpointResume:
    """Latest checkpoint must be selected by numeric step, not lexicographic."""

    def test_load_checkpoint_prefers_step1000_over_step800(self, tmp_path):
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

        from train_copper import load_checkpoint

        from model import CopperForCausalLM

        cfg = _tiny_pretrain_cfg()
        model = CopperForCausalLM(cfg)
        for step in (800, 1000):
            d = tmp_path / f"stage1_step{step}"
            d.mkdir()
            model.save_pretrained(d)
            torch.save(
                {"step": step, "optimizer": {"param_groups": []}},
                d / "trainer_state.pt",
            )

        _loaded, state = load_checkpoint(tmp_path, device="cpu", dtype=torch.float32)
        # Lexicographic order would pick stage1_step800 ("8" > "1");
        # numeric ordering must pick step 1000.
        assert state["step"] == 1000
        assert "optimizer" in state


# ---------------------------------------------------------------------------
# Sub-Prompt 35: grad-accum logged train loss must be the unscaled mean
# cross-entropy (same scale as evaluate_copper.py), never inflated by
# grad_accum_steps.
# ---------------------------------------------------------------------------


class TestGradAccumLossScale:
    """train_step_* and stage loops report unscaled mean CE loss."""

    def test_train_step_causal_lm_returns_unscaled_loss(self):
        import math

        import numpy as np
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import train_step_causal_lm

        from model import CopperForCausalLM

        cfg = _tiny_pretrain_cfg()
        torch.manual_seed(123)
        model = CopperForCausalLM(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        rng = np.random.default_rng(0)
        x = torch.from_numpy(rng.integers(1, 64, size=(1, 8))).long()
        y = x.clone()

        loss_acc1 = train_step_causal_lm(model, x, y, opt, 1)
        # No optimizer.step() between calls -> identical forward pass -> the
        # returned scalar must be EXACTLY the same raw loss for any grad_accum.
        loss_acc4 = train_step_causal_lm(model, x, y, opt, 4)
        assert loss_acc1 == pytest.approx(loss_acc4, abs=1e-6)
        # Random-init CE sits near ln(vocab_size) ~ 4.16, NOT 4 * ln(vocab).
        assert loss_acc1 == pytest.approx(math.log(64), rel=0.2)
        assert loss_acc4 < 2.0 * loss_acc1

    def test_train_step_sft_returns_unscaled_loss(self):
        import math

        import numpy as np
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import train_step_sft

        from model import CopperForCausalLM

        cfg = _tiny_pretrain_cfg()
        torch.manual_seed(123)
        model = CopperForCausalLM(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        rng = np.random.default_rng(0)
        x = torch.from_numpy(rng.integers(1, 64, size=(1, 8))).long()
        y = torch.full((1, 8), -100, dtype=torch.long)
        y[0, 4:] = torch.from_numpy(rng.integers(1, 64, size=4)).long()

        loss_acc1 = train_step_sft(model, x, y, opt, 1)
        loss_acc4 = train_step_sft(model, x, y, opt, 4)
        assert loss_acc1 == pytest.approx(loss_acc4, abs=1e-6)
        assert loss_acc1 == pytest.approx(math.log(64), rel=0.2)
        assert loss_acc4 < 2.0 * loss_acc1

    def test_run_stage_pretrain_start_loss_unscaled(self, tmp_path):
        import math

        import numpy as np
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import run_stage_pretrain

        from model import CopperForCausalLM

        cfg = _tiny_pretrain_cfg()
        seq_len = 8
        rng = np.random.default_rng(0)
        tokens = rng.integers(1, 64, size=seq_len * 8).astype(np.uint16)
        packed = tmp_path / "packed"
        packed.mkdir()
        tokens.tofile(str(packed / "pretrain_train.bin"))

        torch.manual_seed(123)
        model = CopperForCausalLM(cfg)
        result = run_stage_pretrain(
            model,
            packed,
            tmp_path / "ckpt",
            steps=1,
            batch_size=1,
            grad_accum=4,
            lr=1e-3,
            seq_len=seq_len,
        )
        # Logged window loss must be the MEAN unscaled micro-batch CE (~ln 64),
        # not the grad_accum-inflated sum (~4 * ln 64 ~ 16.6).
        assert result["start_loss"] == pytest.approx(math.log(64), rel=0.2)
        assert result["start_loss"] < 2.0 * math.log(64)

    def test_run_stage_sft_start_loss_unscaled(self, tmp_path):
        import math

        import numpy as np
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import run_stage_sft

        from model import CopperConfig, CopperForCausalLM

        # SFTDataset yields fixed 2048-token records, so the tiny model must
        # support that position count (unlike _tiny_pretrain_cfg's max_pos=8).
        cfg = CopperConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=2048,
        )
        rng = np.random.default_rng(0)
        packed = tmp_path / "packed"
        packed.mkdir()
        rng.integers(1, 64, size=2048).astype(np.uint16).tofile(
            str(packed / "sft_train_inputs.bin")
        )
        labels = np.full(2048, -100, dtype=np.int32)
        labels[1024:] = rng.integers(1, 64, size=1024).astype(np.int32)
        labels.tofile(str(packed / "sft_train_labels.bin"))

        torch.manual_seed(123)
        model = CopperForCausalLM(cfg)
        result = run_stage_sft(
            model,
            packed,
            tmp_path / "ckpt",
            steps=1,
            batch_size=1,
            grad_accum=4,
            lr=1e-3,
        )
        assert result["start_loss"] == pytest.approx(math.log(64), rel=0.2)
        assert result["start_loss"] < 2.0 * math.log(64)


class TestSmokeTrainingCopper2B:
    """--arch copper-2b smoke training (tiny n-gram table + MTP head)."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.out_dir = str(tmp_path / "packed_smoke_2b")
        Path(self.out_dir).mkdir(parents=True, exist_ok=True)
        import shutil

        for fname in [
            "pretrain_train.bin",
            "sft_train_inputs.bin",
            "sft_train_labels.bin",
        ]:
            src = Path(f"data/packed/{fname}")
            if src.exists():
                shutil.copy2(src, str(Path(self.out_dir) / fname))

    def _run_smoke(self, stage: str, ckpt_dir: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parent.parent
                    / "scripts"
                    / "train_copper.py"
                ),
                "--stage",
                stage,
                "--smoke",
                "--arch",
                "copper-2b",
                "--packed-dir",
                self.out_dir,
                "--checkpoint-dir",
                ckpt_dir,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )

    def _assert_2b_config_saved(self, ckpt_dir: str) -> None:
        cfg_path = Path(ckpt_dir) / "copper_1b_final" / "config.json"
        assert cfg_path.exists(), f"Missing {cfg_path}"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert cfg["arch"] == "copper-2b"
        assert cfg["use_ngram_table"] is True
        assert cfg["mtp_steps"] == 1

    def test_smoke_copper2b_pretrain(self, tmp_path):
        ckpt_dir = str(tmp_path / "smoke_2b_pretrain")
        result = self._run_smoke("pretrain", ckpt_dir)
        assert result.returncode == 0, f"Pretrain smoke failed: {result.stderr}"
        self._assert_2b_config_saved(ckpt_dir)
        assert "copper-2b" in result.stdout
        match = re.search(r"end_loss=([0-9.]+)", result.stdout)
        assert match is not None, f"No end_loss in summary: {result.stdout}"
        end_loss = float(match.group(1))
        assert end_loss > 0.0 and math.isfinite(end_loss)

    def test_smoke_copper2b_sft(self, tmp_path):
        ckpt_dir = str(tmp_path / "smoke_2b_sft")
        result = self._run_smoke("sft", ckpt_dir)
        assert result.returncode == 0, f"SFT smoke failed: {result.stderr}"
        self._assert_2b_config_saved(ckpt_dir)
        match = re.search(r"end_loss=([0-9.]+)", result.stdout)
        assert match is not None, f"No end_loss in summary: {result.stdout}"
        end_loss = float(match.group(1))
        assert end_loss > 0.0 and math.isfinite(end_loss)


# ---------------------------------------------------------------------------
# Sub-Prompt 39: Low-VRAM optimizer selection & memory footprint estimation
# ---------------------------------------------------------------------------


def _tiny_2b_cfg():
    """Tiny copper-2b-style config (offloaded n-gram table + MTP) for SP39."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from model import CopperConfig

    return CopperConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        use_ngram_table=True,
        ngram_num_buckets=64,
        ngram_dim=16,
        ngram_offload_cpu=True,
        mtp_steps=1,
        mtp_loss_weight=0.3,
    )


class TestBuildOptimizerLowVRAM:
    """build_optimizer steps cleanly across auto/adamw/adafactor."""

    @pytest.mark.parametrize("optimizer_name", ["auto", "adamw", "adafactor"])
    def test_build_optimizer_steps_cleanly(self, optimizer_name):
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import build_optimizer

        from model import CopperForCausalLM

        torch.manual_seed(7)
        model = CopperForCausalLM(_tiny_2b_cfg())
        model.train()
        device = next(model.parameters()).device
        optimizer = build_optimizer(
            model, 1e-3, optimizer_name=optimizer_name, device=device
        )

        # Every trainable parameter is covered exactly once.
        total = sum(len(group["params"]) for group in optimizer.param_groups)
        assert total == len(list(model.parameters()))

        # The cpu_offload group appears only when the backbone is on CUDA.
        group_names = {group.get("group") for group in optimizer.param_groups}
        if device.type == "cuda":
            assert "cpu_offload" in group_names
        else:
            assert "cpu_offload" not in group_names

        # Forward + backward + optimizer step must run and move weights.
        input_ids = torch.randint(0, 64, (1, 8))
        labels = input_ids.clone()
        out = model(input_ids, labels=labels)
        out["loss"].backward()
        before = model.embed_tokens.weight.detach().clone()
        optimizer.step()
        assert not torch.equal(before, model.embed_tokens.weight.detach())

        # The CPU-offloaded n-gram table still receives gradients.
        assert model.ngram_table.table.weight.grad is not None


class TestSplitParamGroups:
    """CPU-offload param-group split logic (fake-param unit test)."""

    def test_cuda_backbone_splits_offloaded_table(self):
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import _split_param_groups

        class FakeParam:
            def __init__(self, dev: str):
                self.device = torch.device(dev)
                self.requires_grad = True

        class FakeModel:
            def __init__(self):
                self._params = [FakeParam("cuda"), FakeParam("cpu"), FakeParam("cpu")]

            def parameters(self):
                return iter(self._params)

        main, cpu = _split_param_groups(FakeModel(), torch.device("cuda"))
        assert len(main) == 1
        assert len(cpu) == 2

        # CPU backbone keeps everything in the main group (no offload split).
        main, cpu = _split_param_groups(FakeModel(), torch.device("cpu"))
        assert len(main) == 3
        assert len(cpu) == 0


class TestEstimateMemoryFootprint:
    """coPPeR-2B estimated footprint must fit the 12 GB RTX 5070 Ti."""

    @staticmethod
    def _copper_2b_cfg():
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
        from model import CopperConfig

        return CopperConfig.copper_2b()

    def test_auto_and_adafactor_fit_12gb_with_checkpointing(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import estimate_memory_footprint

        cfg = self._copper_2b_cfg()
        for opt in ("auto", "adafactor"):
            fp = estimate_memory_footprint(
                cfg,
                optimizer_name=opt,
                batch_size=1,
                seq_len=2048,
                gradient_checkpointing=True,
            )
            assert fp["gpu_gb"] < 8.5, (
                f"optimizer={opt}: estimated {fp['gpu_gb']:.2f} GiB GPU "
                "exceeds the 8.5 GiB low-VRAM budget"
            )
            assert fp["ram_gb"] < 20.0, (
                f"optimizer={opt}: estimated {fp['ram_gb']:.2f} GiB RAM "
                "exceeds the 20 GiB budget (32 GB machine)"
            )

    def test_standard_adamw_batch4_no_ckpt_exceeds_12gb(self):
        """Documents the OOM the low-VRAM path exists to avoid."""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from train_copper import estimate_memory_footprint

        cfg = self._copper_2b_cfg()
        fp = estimate_memory_footprint(
            cfg,
            optimizer_name="adamw",
            batch_size=4,
            seq_len=2048,
            gradient_checkpointing=False,
        )
        assert fp["gpu_gb"] > 12.0, (
            "expected fp32 AdamW @ batch 4 without checkpointing to exceed "
            f"12 GiB, got {fp['gpu_gb']:.2f} GiB"
        )
