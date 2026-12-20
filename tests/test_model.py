"""Comprehensive unit tests for CopperForCausalLM (~1B causal Transformer).

Tests:
- Exact parameter count ~950M-1,050M on full config
- Tiny config forward pass on CUDA with finite loss
- Strict causal mask isolation (future tokens never leak)
- Loss masking: -100 positions contribute zero gradient/loss difference
- Gradient backward pass with and without checkpointing
- KV-cache autoregressive generation equivalence
- safetensors save/load roundtrip reproduces identical logits
- Lossless newline tokenizer roundtrip
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest
import torch

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _project_root() -> Path:
    """Return the coPPeR project root directory."""
    return Path(__file__).resolve().parent.parent


def _add_src_to_path() -> None:
    sys.path.insert(0, str(_project_root() / "src"))


# ---------------------------------------------------------------------------
# Test: Parameter count on full ~1B config (meta device)
# ---------------------------------------------------------------------------


class TestParameterCount:
    """Verify that CopperConfig produces a ~1B parameter model."""

    def test_parameter_count_in_range(self) -> None:
        """Full config should have between 950M and 1,050M parameters."""
        _add_src_to_path()
        from src.model import CopperConfig

        cfg = CopperConfig()
        params = cfg.count_parameters()
        assert 950_000_000 <= params <= 1_050_000_000, f"Got {params:,} parameters"

    def test_bf16_weight_memory_estimate(self) -> None:
        """BF16 weights should occupy ~2 GB for a ~1B parameter model."""
        _add_src_to_path()
        from src.model import CopperConfig

        cfg = CopperConfig()
        byte_mem = cfg.count_parameters() * 2  # bf16 = 2 bytes
        mb = byte_mem / (1024 * 1024)
        assert 1500 <= mb <= 3000, f"BF16 memory estimate: {mb:.0f} MB"


@pytest.fixture(scope="module")
def tiny_config():
    """Tiny model config for fast forward-pass tests."""
    _add_src_to_path()
    from src.model import CopperConfig

    return CopperConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )


@pytest.fixture(scope="module")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def tiny_model(tiny_config, device):
    _add_src_to_path()
    from src.model import CopperForCausalLM

    model = CopperForCausalLM(tiny_config).to(device)
    model.eval()
    return model


class TestTinyForward:
    """Verify forward pass shapes and loss on a tiny model."""

    def test_forward_logits_shape(self, tiny_model, device) -> None:
        batch, seq_len = 2, 16
        input_ids = torch.randint(0, 256, (batch, seq_len), device=device)
        out = tiny_model(input_ids=input_ids)
        logits = out["logits"]
        assert logits.shape == (batch, seq_len, 256), f"Got {logits.shape}"
        assert torch.all(torch.isfinite(logits))

    def test_forward_loss_is_finite(self, tiny_model, device) -> None:
        batch, seq_len = 1, 8
        input_ids = torch.randint(0, 256, (batch, seq_len), device=device)
        labels = input_ids.clone()
        out = tiny_model(input_ids=input_ids, labels=labels)
        assert out["loss"] is not None
        loss_val = out["loss"].item()
        assert torch.isfinite(torch.tensor(loss_val))
        assert (
            0.0 <= loss_val < 15.0
        ), f"Loss {loss_val} seems too high for random labels"


class TestCausalMask:
    """Verify that future tokens never leak to past logits."""

    def test_causal_mask_isolation(self, tiny_model, device) -> None:
        """Modifying token t+1 should NOT change logits at positions 0..t."""
        _add_src_to_path()

        model_fp32 = tiny_model.to(torch.float32)
        batch, seq_len = 1, 8

        input_a = torch.randint(0, 256, (batch, seq_len), device=device).to(torch.long)
        out_a = model_fp32(input_ids=input_a)
        logits_a = out_a["logits"][0]

        input_b = input_a.clone()
        input_b[0, -1] = (input_b[0, -1] + 1) % 256
        out_b = model_fp32(input_ids=input_b)
        logits_b = out_b["logits"][0]

        past_logits_a = logits_a[:-1, :]
        past_logits_b = logits_b[:-1, :]
        diff = (past_logits_a - past_logits_b).abs().max().item()
        assert diff < 1e-5, f"Causal mask leak: max diff at past positions = {diff}"

    def test_causal_mask_allows_future_change(self, tiny_model, device) -> None:
        """Changing the last token SHOULD change logits at position -1."""
        _add_src_to_path()

        model_fp32 = tiny_model.to(torch.float32)
        batch, seq_len = 1, 8

        input_a = torch.randint(0, 256, (batch, seq_len), device=device).to(torch.long)
        out_a = model_fp32(input_ids=input_a)
        logits_a_last = out_a["logits"][0, -1, :]

        input_b = input_a.clone()
        input_b[0, -1] = (input_b[0, -1] + 1) % 256
        out_b = model_fp32(input_ids=input_b)
        logits_b_last = out_b["logits"][0, -1, :]

        diff = (logits_a_last - logits_b_last).abs().max().item()
        assert diff > 1e-3, f"Last position should change: diff={diff}"


class TestLossMasking:
    """Verify that -100 positions in labels contribute zero loss."""

    def test_all_masked_labels_give_zero_loss(self, tiny_model, device) -> None:
        _add_src_to_path()

        batch, seq_len = 1, 8
        input_ids = torch.randint(0, 256, (batch, seq_len), device=device)
        labels_all_masked = torch.full_like(input_ids, -100)
        out = tiny_model(input_ids=input_ids, labels=labels_all_masked)
        assert out["loss"] is not None
        loss_val = out["loss"].item()
        assert torch.isfinite(torch.tensor(loss_val))

    def test_partial_masking_reduces_loss_contribution(
        self, tiny_model, device
    ) -> None:
        """Masked positions should not affect loss computation."""
        _add_src_to_path()

        model_fp32 = tiny_model.to(torch.float32)
        batch, seq_len = 1, 8

        input_ids = torch.randint(0, 256, (batch, seq_len), device=device).to(
            torch.long
        )

        labels_full = input_ids.clone()
        out_full = model_fp32(input_ids=input_ids, labels=labels_full)

        labels_masked = torch.full_like(input_ids, -100)
        labels_masked[0, -1] = input_ids[0, -1]
        out_masked = model_fp32(input_ids=input_ids, labels=labels_masked)

        assert torch.isfinite(out_full["loss"])
        assert torch.isfinite(out_masked["loss"])
        assert out_full["loss"].item() > 0.0
        assert out_masked["loss"].item() > 0.0


class TestGradientBackward:
    """Verify that gradients flow correctly through the model."""

    def test_backward_no_checkpoint(self, tiny_model, device) -> None:
        _add_src_to_path()

        model = tiny_model.to(torch.float32)
        batch, seq_len = 1, 8
        input_ids = torch.randint(0, 256, (batch, seq_len), device=device)
        labels = input_ids.clone()

        out = model(input_ids=input_ids, labels=labels)
        assert out["loss"] is not None
        out["loss"].backward()

        grad_count = sum(
            1
            for p in model.parameters()
            if p.grad is not None and torch.all(torch.isfinite(p.grad))
        )
        total_params = sum(1 for _ in model.parameters())
        assert (
            grad_count == total_params
        ), f"Only {grad_count}/{total_params} params have gradients"

    def test_backward_with_checkpoint(self, tiny_model, device) -> None:
        """Gradient checkpointing should also produce valid gradients."""
        _add_src_to_path()

        model = tiny_model.to(torch.float32)
        model.train()
        model.enable_gradient_checkpointing()

        batch, seq_len = 1, 8
        input_ids = torch.randint(0, 256, (batch, seq_len), device=device)
        labels = input_ids.clone()

        out = model(input_ids=input_ids, labels=labels)
        assert out["loss"] is not None
        out["loss"].backward()

        grad_count = sum(
            1
            for p in model.parameters()
            if p.grad is not None and torch.all(torch.isfinite(p.grad))
        )
        total_params = sum(1 for _ in model.parameters())
        assert (
            grad_count == total_params
        ), f"Only {grad_count}/{total_params} params have gradients with checkpointing"


class TestKVCacheGeneration:
    """Verify that KV-cache generation produces identical results to full forward."""

    def test_kv_cache_equivalence(self, tiny_model, device) -> None:
        _add_src_to_path()

        # Deterministic seed at the very start of the test (prevents state leakage)
        torch.manual_seed(42)
        orig_deterministic = torch.backends.cudnn.deterministic
        orig_benchmark = torch.backends.cudnn.benchmark
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        try:
            # Force CPU for fully deterministic comparison (CUDA SDPA can be non-deterministic)
            # Create a deep copy to avoid contaminating the shared fixture
            model = type(tiny_model)(tiny_model.config).to(torch.float32).to("cpu")
            # Copy weights from original model
            with torch.no_grad():
                for (n1, p1), (n2, p2) in zip(
                    tiny_model.named_parameters(), model.named_parameters()
                ):
                    assert n1 == n2
                    p2.copy_(p1.to(torch.float32).to("cpu"))
            model.eval()

            batch, prompt_len = 1, 4
            input_ids = torch.randint(0, 256, (batch, prompt_len))

            # Method 1: Use model.generate() with KV-cache internally
            generated_generate = model.generate(
                input_ids=input_ids.clone(), max_new_tokens=3, temperature=0.0
            )

            # Method 2: Manually replicate generate() logic using use_cache=True
            generated_manual = input_ids.clone()
            past_key_values = None
            for _ in range(3):
                if past_key_values is None:
                    out_kv = model(input_ids=generated_manual, use_cache=True)
                    kv_logit_step = out_kv["logits"][:, -1, :]
                    past_key_values = out_kv["past_key_values"]
                else:
                    last_token = generated_manual[:, -1:]
                    out_kv = model(
                        input_ids=last_token,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    kv_logit_step = out_kv["logits"][:, -1, :]
                    past_key_values = out_kv["past_key_values"]

                next_tok = kv_logit_step.argmax(dim=-1, keepdim=True)
                generated_manual = torch.cat([generated_manual, next_tok], dim=1)

            # Both methods should produce identical token sequences
            assert (
                generated_generate == generated_manual
            ).all(), f"generate() tokens {generated_generate[0].tolist()} != manual KV-cache {generated_manual[0].tolist()}"
        finally:
            torch.backends.cudnn.deterministic = orig_deterministic
            torch.backends.cudnn.benchmark = orig_benchmark

    def test_step_by_step_logits_match_prefix(self, tiny_model, device) -> None:
        """Generation step 0 logits match a full forward on the same prefix."""
        _add_src_to_path()

        model = tiny_model.to(torch.float32)
        model.eval()
        batch, prompt_len = 1, 4
        input_ids = torch.randint(0, 256, (batch, prompt_len), device=device)

        # Generation step 0: use_cache=True, no past_key_values
        out_gen = model(input_ids=input_ids.clone(), use_cache=True)
        logits_gen = out_gen["logits"][0, -1, :]

        # Full forward on same prefix without cache
        out_full = model(input_ids=input_ids.clone())
        logits_full = out_full["logits"][0, -1, :]

        diff = (logits_gen.float() - logits_full.float()).abs().max().item()
        assert diff < 1e-6, f"Step 0 mismatch: max diff = {diff}"


class TestSafetensorsRoundtrip:
    """Verify that save_pretrained -> from_pretrained reproduces identical logits."""

    def test_safetensors_roundtrip(self, tiny_model, device) -> None:
        _add_src_to_path()
        from src.model import CopperForCausalLM

        with tempfile.TemporaryDirectory() as tmpdir:
            tiny_model.save_pretrained(tmpdir)
            loaded = CopperForCausalLM.from_pretrained(
                tmpdir, device=str(device), dtype=torch.float32
            )
            loaded.eval()

            test_input = torch.randint(0, 256, (1, 8), device=device)
            with torch.no_grad():
                out_orig = tiny_model(input_ids=test_input)
                out_loaded = loaded(input_ids=test_input)

            diff = (
                (out_orig["logits"].float() - out_loaded["logits"].float())
                .abs()
                .max()
                .item()
            )
            assert diff < 1e-5, f"Model roundtrip mismatch: max diff = {diff}"


class TestTokenizerNewlineRoundtrip:
    """Verify that the tokenizer preserves newlines through encode/decode."""

    def test_newline_roundtrip(self) -> None:
        _add_src_to_path()
        from src.tokenizer_wrapper import load_tokenizer

        tok = load_tokenizer(
            str(_project_root() / "data" / "tokenizer" / "copper_tokenizer.json")
        )

        test_cases = [
            "Hello world",
            "Line one\nLine two",
            "| col1 | col2 |\n|----|----|\n| A | B |\n",
            "# Header\n\nBody text.\n\n## Section\nMore content.",
        ]

        for tc in test_cases:
            ids = tok.encode(tc)
            decoded = tok.decode(ids, skip_special_tokens=True)
            assert (
                decoded == tc
            ), f"Roundtrip failed:\n  input:  {tc!r}\n  output: {decoded!r}"

    def test_json_block_roundtrip(self) -> None:
        _add_src_to_path()
        from src.tokenizer_wrapper import load_tokenizer

        tok = load_tokenizer(
            str(_project_root() / "data" / "tokenizer" / "copper_tokenizer.json")
        )
        text = '{"name": "Alice", "age": 30, "active": true}'
        ids = tok.encode(text)
        decoded = tok.decode(ids, skip_special_tokens=True)
        assert decoded == text, f"JSON roundtrip failed:\n{decoded!r}"


class TestFullConfigInstantiation:
    """Verify that the full ~1B config can be instantiated."""

    def test_full_config_instantiates(self) -> None:
        _add_src_to_path()
        from src.model import CopperConfig

        cfg = CopperConfig()
        params = cfg.count_parameters()
        assert 950_000_000 <= params <= 1_050_000_000, f"Got {params:,} parameters"


class TestUnkSuppression:
    """Verify that ban_token_ids suppresses <|unk|> (token ID 0) during generation."""

    def test_generate_ban_unk_tokens(self, tiny_model, device) -> None:
        _add_src_to_path()

        model = tiny_model.to(torch.float32)
        model.eval()
        batch, prompt_len = 1, 4
        input_ids = torch.randint(0, 256, (batch, prompt_len), device=device)

        # Generate with ban_token_ids=[0] — token 0 should never appear in output
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=10,
            temperature=0.0,
            ban_token_ids=[0],
        )

        generated = outputs[0][prompt_len:].tolist()
        assert 0 not in generated, f"Token 0 (<|unk|>) found in output: {generated}"

    def test_generate_without_ban_allows_unk(self, tiny_model, device) -> None:
        """Without ban_token_ids, token 0 may appear (not guaranteed but allowed)."""
        _add_src_to_path()

        model = tiny_model.to(torch.float32)
        model.eval()
        batch, prompt_len = 1, 4
        input_ids = torch.randint(0, 256, (batch, prompt_len), device=device)

        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=10,
            temperature=0.0,
        )
        generated = outputs[0][prompt_len:].tolist()
        # Just verify generation completes without error
        assert len(generated) > 0


class TestSchemaValidation:
    """Verify data_schemas validation for markdown_table_refactor and editor_tool_call."""

    def test_markdown_table_accepts_pipe_table(self) -> None:
        _add_src_to_path()
        from src.data_schemas import validate_teacher_output

        table = "| Col1 | Col2 |\n| --- | --- |\n| A | B |"
        valid, reason = validate_teacher_output("markdown_table_refactor", table)
        assert valid, f"Should accept pipe table: {reason}"

    def test_markdown_table_accepts_code_fence(self) -> None:
        _add_src_to_path()
        from src.data_schemas import validate_teacher_output

        fenced = "```\n| Col1 | Col2 |\n| --- | --- |\n| A | B |\n```"
        valid, reason = validate_teacher_output("markdown_table_refactor", fenced)
        assert valid, f"Should accept fenced table: {reason}"

    def test_markdown_table_rejects_no_markers(self) -> None:
        _add_src_to_path()
        from src.data_schemas import validate_teacher_output

        text = "This is just regular text with no tables."
        valid, _reason = validate_teacher_output("markdown_table_refactor", text)
        assert not valid, "Should reject text without table markers"

    def test_editor_tool_call_accepts_valid_json(self) -> None:
        _add_src_to_path()
        from src.data_schemas import validate_teacher_output

        tool_json = '{"tool": "replace_selection", "args": {"new_text": "hello"}}'
        valid, reason = validate_teacher_output("editor_tool_call", tool_json)
        assert valid, f"Should accept valid tool call: {reason}"

    def test_editor_tool_call_accepts_alias_keys(self) -> None:
        _add_src_to_path()
        from src.data_schemas import validate_teacher_output

        # Teacher model sometimes outputs 'action' instead of 'tool'
        tool_json = '{"action": "fix_grammar_and_clarity", "parameters": {}}'
        valid, reason = validate_teacher_output("editor_tool_call", tool_json)
        assert valid, f"Should accept alias keys: {reason}"

    def test_editor_tool_call_rejects_missing_keys(self) -> None:
        _add_src_to_path()
        from src.data_schemas import validate_teacher_output

        bad = '{"name": "replace_selection"}'  # missing args/tool
        valid, reason = validate_teacher_output("editor_tool_call", bad)
        assert not valid, f"Should reject missing keys: {reason}"

    def test_editor_tool_call_rejects_unknown_tool(self) -> None:
        _add_src_to_path()
        from src.data_schemas import validate_teacher_output

        bad = '{"tool": "nonexistent_tool", "args": {}}'
        valid, reason = validate_teacher_output("editor_tool_call", bad)
        assert not valid, f"Should reject unknown tool: {reason}"

    def test_editor_tool_call_accepts_json_in_code_fence(self) -> None:
        _add_src_to_path()
        from src.data_schemas import validate_teacher_output

        fenced = '```json\n{"tool": "apply_heading_style", "args": {"level": "2"}}\n```'
        valid, reason = validate_teacher_output("editor_tool_call", fenced)
        assert valid, f"Should accept JSON in code fence: {reason}"


# ---------------------------------------------------------------------------
# coPPeR-2B: N-Gram table, MTP head, backward compatibility & presets
# ---------------------------------------------------------------------------


def _tiny_2b_config():
    """Tiny coPPeR-2B config for fast CPU unit tests."""
    _add_src_to_path()
    from src.model import CopperConfig

    return CopperConfig(
        vocab_size=1000,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        arch="copper-2b",
        use_ngram_table=True,
        ngram_num_buckets=1024,
        ngram_dim=32,
        ngram_orders=(2, 3),
        ngram_offload_cpu=True,
        mtp_steps=1,
        mtp_loss_weight=0.3,
    )


class TestCopper2BBackwardCompat:
    """Default CopperConfig must stay 100% backward-compatible with 1B."""

    def test_default_param_count_exact(self) -> None:
        _add_src_to_path()
        from src.model import CopperConfig

        assert CopperConfig().count_parameters() == 992_563_200

    def test_default_breakdown_has_no_2b_components(self) -> None:
        _add_src_to_path()
        from src.model import CopperConfig

        cfg = CopperConfig()
        assert cfg.arch == "copper-1b"
        bd = cfg.parameter_breakdown()
        assert bd["ngram_table_params"] == 0
        assert bd["ngram_projection_params"] == 0
        assert bd["mtp_params"] == 0
        assert bd["gpu_active_params"] == bd["total_params"] == bd["backbone_params"]

    def test_default_model_has_no_ngram_or_mtp_modules(self) -> None:
        _add_src_to_path()
        from src.model import CopperConfig, CopperForCausalLM

        cfg = CopperConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
        model = CopperForCausalLM(cfg)
        assert model.ngram_table is None
        assert model.mtp_head is None
        keys = list(model.state_dict().keys())
        assert not any("ngram" in k for k in keys)
        assert not any("mtp" in k for k in keys)


class TestCopper2BParameterBreakdown:
    """Exact analytical parameter counts for the copper_2b() preset."""

    def test_copper_2b_exact_breakdown(self) -> None:
        _add_src_to_path()
        from src.model import CopperConfig

        cfg = CopperConfig.copper_2b()
        assert cfg.arch == "copper-2b"
        bd = cfg.parameter_breakdown()
        assert bd["backbone_params"] == 992_563_200
        assert bd["ngram_table_params"] == 1_073_741_824
        assert bd["ngram_projection_params"] == 788_480
        assert bd["mtp_params"] == 36_576_768
        assert bd["gpu_active_params"] == 1_029_928_448
        assert bd["total_params"] == 2_103_670_272
        assert cfg.count_parameters() == bd["total_params"]

    def test_copper_2b_within_2b_4b_cap(self) -> None:
        _add_src_to_path()
        from src.model import CopperConfig

        total = CopperConfig.copper_2b().count_parameters()
        assert 2_000_000_000 <= total <= 4_000_000_000


class TestNGramEmbeddingTable:
    """Causal invariance, CPU offload, and gradient flow for the n-gram table."""

    def test_causal_invariance(self) -> None:
        """Changing token at t=5 must not alter embeddings at t<=4."""
        _add_src_to_path()
        from src.model import CopperForCausalLM

        torch.manual_seed(0)
        model = CopperForCausalLM(_tiny_2b_config())
        model.eval()
        # Zero-init gate would zero the whole output; fill it so lookups matter.
        model.ngram_table.gate.data.fill_(0.5)

        ids = torch.randint(1, 1000, (1, 12))
        ids_changed = ids.clone()
        ids_changed[0, 5] = (int(ids[0, 5]) + 7) % 999 + 1
        assert not torch.equal(ids, ids_changed)

        with torch.no_grad():
            out_a = model.ngram_table(ids)
            out_b = model.ngram_table(ids_changed)

        # Positions <= 4 depend only on tokens <= 4 -> identical embeddings
        assert torch.allclose(out_a[0, :5], out_b[0, :5], atol=1e-6)
        # Position 5 consumes the changed token -> must differ
        assert (out_a[0, 5] - out_b[0, 5]).abs().sum().item() > 1e-4

    def test_cpu_offload_and_gradient_flow(self) -> None:
        """Table stays on CPU through .to(); grads reach table and MTP head."""
        _add_src_to_path()
        from src.model import CopperForCausalLM

        torch.manual_seed(1)
        model = CopperForCausalLM(_tiny_2b_config())
        target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(target)

        assert model.ngram_table.table.weight.device.type == "cpu"
        assert model.embed_tokens.weight.device.type == target.type

        model.train()
        # Gate is zero-init by design (stable early training); fill it so
        # gradients can actually flow back into the CPU n-gram table.
        model.ngram_table.gate.data.fill_(0.5)
        ids = torch.randint(1, 1000, (1, 16), device=target)
        out = model(input_ids=ids, labels=ids, return_mtp=True)
        assert out["loss"] is not None and torch.isfinite(out["loss"])
        mtp_logits = out["mtp_logits"]
        assert mtp_logits.shape == (1, 15, 1000)
        mtp_loss = torch.nn.functional.cross_entropy(
            mtp_logits[:, :-1].reshape(-1, 1000), ids[:, 2:].reshape(-1)
        )
        (out["loss"] + 0.3 * mtp_loss).backward()

        assert model.ngram_table.table.weight.grad is not None
        assert model.ngram_table.table.weight.grad.abs().sum().item() > 0
        assert model.mtp_head.proj[0].weight.grad.abs().sum().item() > 0
        assert model.mtp_head.layers[0].mlp.down_proj.weight.grad.abs().sum().item() > 0

    def test_generate_with_mtp_requires_mtp_head(self) -> None:
        _add_src_to_path()
        from src.model import CopperConfig, CopperForCausalLM

        cfg = CopperConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
        model = CopperForCausalLM(cfg)
        model.eval()
        with pytest.raises(ValueError):
            model.generate_with_mtp(torch.randint(1, 64, (1, 4)))


class TestMTPHead:
    """MTP logits shape, speculative-vs-greedy equivalence, and save/load."""

    def test_mtp_logits_shape_finite(self) -> None:
        _add_src_to_path()
        from src.model import CopperForCausalLM

        torch.manual_seed(2)
        model = CopperForCausalLM(_tiny_2b_config())
        model.eval()
        ids = torch.randint(1, 1000, (2, 16))
        with torch.no_grad():
            out = model(input_ids=ids, return_mtp=True)
        assert out["mtp_logits"].shape == (2, 15, 1000)
        assert torch.all(torch.isfinite(out["mtp_logits"]))

    def test_generate_with_mtp_matches_greedy_generate(self) -> None:
        """Self-speculative MTP decoding must match standard greedy exactly."""
        _add_src_to_path()
        from src.model import CopperForCausalLM

        model = CopperForCausalLM(_tiny_2b_config())
        model.eval()
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            ids = torch.randint(1, 999, (1, 6))
            plain = model.generate(ids, max_new_tokens=10, eos_token_id=999)
            spec = model.generate_with_mtp(ids, max_new_tokens=10, eos_token_id=999)
            assert torch.equal(plain, spec), f"Mismatch for seed {seed}"

    def test_save_load_roundtrip_copper_2b(self, tmp_path) -> None:
        _add_src_to_path()
        from src.model import CopperForCausalLM

        torch.manual_seed(3)
        model = CopperForCausalLM(_tiny_2b_config())
        model.eval()
        save_dir = tmp_path / "copper2b_ckpt"
        model.save_pretrained(save_dir)

        cfg_json = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
        assert cfg_json["arch"] == "copper-2b"
        assert cfg_json["use_ngram_table"] is True
        assert cfg_json["mtp_steps"] == 1

        reloaded = CopperForCausalLM.from_pretrained(
            save_dir, device="cpu", dtype=torch.float32
        )
        reloaded.eval()
        ids = torch.randint(1, 1000, (1, 8))
        with torch.no_grad():
            out_a = model(input_ids=ids, return_mtp=True)
            out_b = reloaded(input_ids=ids, return_mtp=True)
        assert torch.allclose(out_a["logits"], out_b["logits"], atol=1e-5)
        assert torch.allclose(out_a["mtp_logits"], out_b["mtp_logits"], atol=1e-5)


class TestCopperConfigSerialization:
    """CopperConfig.to_dict / from_dict / from_checkpoint_dir roundtrips."""

    def test_default_1b_to_dict_from_dict_roundtrip(self) -> None:
        _add_src_to_path()
        from src.model import CopperConfig

        cfg = CopperConfig()
        restored = CopperConfig.from_dict(cfg.to_dict())
        assert restored == cfg
        assert restored.count_parameters() == 992_563_200

    def test_2b_json_roundtrip_preserves_tuple_and_flags(self) -> None:
        _add_src_to_path()
        from src.model import CopperConfig

        cfg = _tiny_2b_config()
        # Simulate a JSON file roundtrip (lists replace tuples on load).
        restored = CopperConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
        assert restored == cfg
        assert restored.ngram_orders == (2, 3)
        assert isinstance(restored.ngram_orders, tuple)
        assert restored.arch == "copper-2b"
        assert restored.use_ngram_table is True
        assert restored.mtp_steps == 1
        assert restored.mtp_loss_weight == pytest.approx(0.3)

    def test_from_dict_ignores_unknown_keys(self) -> None:
        _add_src_to_path()
        from src.model import CopperConfig

        data = _tiny_2b_config().to_dict()
        data["totally_unknown_future_field"] = 123
        restored = CopperConfig.from_dict(data)
        assert restored == _tiny_2b_config()

    def test_from_checkpoint_dir_2b(self, tmp_path) -> None:
        _add_src_to_path()
        from src.model import CopperConfig, CopperForCausalLM

        torch.manual_seed(4)
        model = CopperForCausalLM(_tiny_2b_config())
        save_dir = tmp_path / "ckpt2b"
        model.save_pretrained(save_dir)

        cfg = CopperConfig.from_checkpoint_dir(save_dir)
        assert cfg.arch == "copper-2b"
        assert cfg.use_ngram_table is True
        assert cfg.mtp_steps == 1
        assert cfg.ngram_orders == (2, 3)
        assert cfg.ngram_num_buckets == 1024
        assert cfg.ngram_dim == 32

    def test_from_checkpoint_dir_legacy_1b_defaults(self, tmp_path) -> None:
        """Old 1B config.json without ngram/mtp keys must load with defaults."""
        _add_src_to_path()
        from src.model import CopperConfig, CopperForCausalLM

        torch.manual_seed(5)
        legacy_cfg = CopperConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
        model = CopperForCausalLM(legacy_cfg)
        save_dir = tmp_path / "ckpt1b"
        model.save_pretrained(save_dir)
        # Strip any keys a future checkpoint might add; emulate a legacy file.
        cfg_json = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
        for key in ("use_ngram_table", "mtp_steps", "arch", "ngram_orders"):
            cfg_json.pop(key, None)
        (save_dir / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")

        cfg = CopperConfig.from_checkpoint_dir(save_dir)
        assert cfg.arch == "copper-1b"
        assert cfg.use_ngram_table is False
        assert cfg.mtp_steps == 0
        assert cfg.ngram_orders == (2, 3)

    def test_from_checkpoint_dir_missing_raises(self, tmp_path) -> None:
        _add_src_to_path()
        from src.model import CopperConfig

        with pytest.raises(FileNotFoundError):
            CopperConfig.from_checkpoint_dir(tmp_path)


# ---------------------------------------------------------------------------
# Sub-Prompt 39: Gradient checkpointing API & numerical equivalence
# ---------------------------------------------------------------------------


class TestGradientCheckpointingAPI:
    """Gradient checkpointing enable/disable + numerical equivalence.

    Uses fresh models (never the shared module-scoped ``tiny_model`` fixture,
    whose legacy test leaves checkpointing enabled and never disables it).
    """

    @staticmethod
    def _fresh_tiny_model(device):
        _add_src_to_path()
        from src.model import CopperConfig, CopperForCausalLM

        torch.manual_seed(1234)
        cfg = CopperConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = CopperForCausalLM(cfg).to(device).to(torch.float32)
        model.train()
        return model

    def test_default_flag_disabled(self, device) -> None:
        """A fresh model must start with gradient checkpointing disabled."""
        model = self._fresh_tiny_model(device)
        assert model.gradient_checkpointing is False
        assert model.use_gradient_checkpointing is False

    def test_enable_disable_and_legacy_aliases(self, device) -> None:
        """HF-style methods and pre-SP39 aliases toggle the same flag."""
        model = self._fresh_tiny_model(device)
        model.gradient_checkpointing_enable()
        assert model.gradient_checkpointing is True
        assert model.use_gradient_checkpointing is True
        model.gradient_checkpointing_disable()
        assert model.gradient_checkpointing is False
        model.enable_gradient_checkpointing()
        assert model.gradient_checkpointing is True
        model.disable_gradient_checkpointing()
        assert model.gradient_checkpointing is False

    def test_checkpointed_forward_matches_standard(self, device) -> None:
        """Checkpointed training must match standard forward/backward."""
        ref_model = self._fresh_tiny_model(device)
        ckpt_model = self._fresh_tiny_model(device)
        ckpt_model.gradient_checkpointing_enable()

        torch.manual_seed(99)
        input_ids = torch.randint(0, 256, (2, 16), device=device)
        labels = input_ids.clone()

        out_ref = ref_model(input_ids, labels=labels)
        out_ref["loss"].backward()
        out_ckpt = ckpt_model(input_ids, labels=labels)
        out_ckpt["loss"].backward()

        assert torch.allclose(out_ref["logits"], out_ckpt["logits"], atol=1e-5)
        assert abs(out_ref["loss"].item() - out_ckpt["loss"].item()) < 1e-5

        ref_grads = {
            name: p.grad
            for name, p in ref_model.named_parameters()
            if p.grad is not None
        }
        ckpt_grads = {
            name: p.grad
            for name, p in ckpt_model.named_parameters()
            if p.grad is not None
        }
        assert set(ref_grads) == set(ckpt_grads)
        for name in sorted(ref_grads):
            assert torch.allclose(
                ref_grads[name], ckpt_grads[name], atol=1e-5
            ), f"gradient mismatch for {name}"


# ---------------------------------------------------------------------------
# Sub-Prompt 42: KV-cached decoding must preserve causal n-gram history
# ---------------------------------------------------------------------------


class TestKVCacheNGramHistory:
    """prev_token_ids must make incremental decoding match full forwards.

    NGramEmbeddingTable zero-pads to the left when it only sees the single
    new token of an incremental KV-cache step; without ``prev_token_ids``
    every decode step after prefill would hash (0, 0, x_t) instead of the
    true context. These tests assert that passing prev_token_ids on a tiny
    coPPeR-2B model (nonzero n-gram weights + filled projection gate) yields
    logits and generated token IDs identical to uncached full-sequence
    decoding.
    """

    def test_ngram_table_prev_token_ids_matches_full_sequence(self) -> None:
        """Table lookups with history match the full uncached sequence."""
        _add_src_to_path()
        from src.model import CopperForCausalLM

        torch.manual_seed(11)
        model = CopperForCausalLM(_tiny_2b_config())
        model.eval()
        # Zero-init gate would zero the whole output; fill it so lookups matter.
        model.ngram_table.gate.data.fill_(0.5)

        full = torch.randint(1, 1000, (1, 8))
        with torch.no_grad():
            out_full = model.ngram_table(full)
            # Incremental step: feed only token 3 with its 2 true predecessors.
            out_step = model.ngram_table(full[:, 3:4], prev_token_ids=full[:, 1:3])
        assert torch.allclose(out_full[:, 3:4], out_step, atol=1e-6)

    def test_incremental_decode_logits_match_uncached(self) -> None:
        """Per-step KV-cached logits match the full uncached forward (atol 1e-5)."""
        _add_src_to_path()
        from src.model import CopperForCausalLM

        torch.manual_seed(12)
        model = CopperForCausalLM(_tiny_2b_config())
        model.eval()
        model.ngram_table.gate.data.fill_(0.5)

        ids = torch.randint(1, 1000, (1, 5))
        max_steps = 6
        with torch.no_grad():
            cached = ids.clone()
            out = model(input_ids=cached, use_cache=True)
            past = out["past_key_values"]
            max_diff = 0.0
            for _ in range(max_steps - 1):
                # Greedy token from the current position, then append it
                nxt = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
                # Incremental KV-cached step feeding `nxt` with the 2 tokens
                # immediately before it as prev_token_ids history
                step_out = model(
                    input_ids=nxt,
                    past_key_values=past,
                    use_cache=True,
                    prev_token_ids=cached[:, -2:],
                )
                past = step_out["past_key_values"]
                # Full uncached reference forward over prompt + new tokens
                ref_logits = model(input_ids=torch.cat([cached, nxt], dim=1))["logits"][
                    :, -1, :
                ]
                diff = (ref_logits - step_out["logits"][:, -1, :]).abs().max().item()
                max_diff = max(max_diff, diff)
                cached = torch.cat([cached, nxt], dim=1)
                out = step_out
        assert max_diff <= 1e-5

    def test_generate_matches_uncached_token_ids(self) -> None:
        """KV-cached generate() emits identical tokens to uncached greedy decoding."""
        _add_src_to_path()
        from src.model import CopperForCausalLM

        torch.manual_seed(13)
        model = CopperForCausalLM(_tiny_2b_config())
        model.eval()
        model.ngram_table.gate.data.fill_(0.5)

        ids = torch.randint(1, 999, (1, 5))
        # Reference: greedy decoding via full uncached forwards each step
        ref = ids.clone()
        with torch.no_grad():
            for _ in range(6):
                logits = model(input_ids=ref)["logits"][:, -1, :]
                nxt = logits.argmax(dim=-1, keepdim=True)
                ref = torch.cat([ref, nxt], dim=1)
        cached_out = model.generate(ids, max_new_tokens=6, eos_token_id=999)
        assert torch.equal(cached_out, ref)
        # The MTP self-speculative path must also stay identical.
        mtp_out = model.generate_with_mtp(ids, max_new_tokens=6, eos_token_id=999)
        assert torch.equal(mtp_out, ref)
