"""Wave 4 Phase 4A tests: atomic artifact writes and capped model loading."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class TestFileSafetyHelpers:
    def test_atomic_write_text_replaces_existing(self, tmp_path):
        from file_safety import atomic_write_text

        target = tmp_path / "config.json"
        target.write_text("old", encoding="utf-8")
        atomic_write_text(target, "new-content")
        assert target.read_text(encoding="utf-8") == "new-content"
        leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
        assert leftovers == []

    def test_atomic_write_bytes_creates_parent_dirs(self, tmp_path):
        from file_safety import atomic_write_bytes

        target = tmp_path / "nested" / "model.bin"
        atomic_write_bytes(target, b"\x00\x01\x02")
        assert target.read_bytes() == b"\x00\x01\x02"

    def test_atomic_temp_path_cleans_up_on_error(self, tmp_path):
        from file_safety import atomic_temp_path

        target = tmp_path / "weights.safetensors"
        target.write_bytes(b"original")
        with pytest.raises(RuntimeError):
            with atomic_temp_path(target) as tmp:
                tmp.write_bytes(b"partial")
                raise RuntimeError("boom")
        assert target.read_bytes() == b"original"
        leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
        assert leftovers == []

    def test_read_bytes_capped_rejects_oversized_file(self, tmp_path):
        from file_safety import read_bytes_capped

        big = tmp_path / "config.json"
        big.write_bytes(b"x" * 2048)
        with pytest.raises(ValueError):
            read_bytes_capped(big, 1024)
        assert read_bytes_capped(big, 4096) == b"x" * 2048


class TestModelLoadingAndSaveSourceGuards:
    def test_save_pretrained_is_atomic(self):
        src = (SRC / "model.py").read_text(encoding="utf-8")
        assert "with atomic_temp_path(save_dir / \"model.safetensors\")" in src
        assert "atomic_write_text(\n            save_dir / \"config.json\"" in src
        assert "open(save_dir / \"config.json\", \"w\"" not in src

    def test_checkpoint_config_reads_are_capped(self):
        src = (SRC / "model.py").read_text(encoding="utf-8")
        assert "MAX_CONFIG_BYTES" in src
        assert "read_text_capped(cfg_path, MAX_CONFIG_BYTES)" in src
        assert "read_text_capped(load_dir / \"config.json\", MAX_CONFIG_BYTES)" in src

    def test_export_gguf_is_atomic(self):
        src = (ROOT / "scripts" / "export_gguf.py").read_text(encoding="utf-8")
        assert "atomic_temp_path(gguf_path)" in src
        assert "atomic_temp_path(hf_dir / \"model.safetensors\")" in src
        assert "atomic_write_text(\n        hf_dir / \"config.json\"" in src
        assert "atomic_write_bytes(\n        hf_dir / \"tokenizer.json\"" in src
        assert "open(str(gguf_path), \"wb\")" not in src

    def test_tokenizer_wrapper_uses_explicit_validation(self):
        src = (SRC / "tokenizer_wrapper.py").read_text(encoding="utf-8")
        assert "assert (" not in src
        assert "MAX_TOKENIZER_BYTES" in src


class _FakeTokenizer:
    def __init__(self, vocab):
        self._vocab = vocab

    def save(self, path, pretty=True):
        Path(path).write_text('{"fake": true}', encoding="utf-8")

    def get_vocab(self):
        return dict(self._vocab)


class TestTokenizerAtomicSave:
    def test_save_tokenizer_writes_atomically(self, tmp_path):
        pytest.importorskip("tokenizers")
        from tokenizer_wrapper import save_tokenizer

        out_dir = tmp_path / "tok"
        save_tokenizer(_FakeTokenizer({}), out_dir)
        assert (out_dir / "copper_tokenizer.json").is_file()
        assert (out_dir / "tokenizer_config.json").is_file()
        leftovers = [p for p in out_dir.iterdir() if p.name.endswith(".tmp")]
        assert leftovers == []
        cfg = json.loads(
            (out_dir / "tokenizer_config.json").read_text(encoding="utf-8")
        )
        assert "special_tokens" in cfg

    def test_missing_special_token_raises_value_error(self, tmp_path, monkeypatch):
        pytest.importorskip("tokenizers")
        import tokenizer_wrapper

        path = tmp_path / "incomplete.json"
        path.write_text("{}", encoding="utf-8")
        fake = _FakeTokenizer({"<|pad|>": 0})
        monkeypatch.setattr(
            tokenizer_wrapper.tokenizers.Tokenizer,
            "from_file",
            staticmethod(lambda _p: fake),
        )
        with pytest.raises(ValueError):
            tokenizer_wrapper.CopperTokenizer(path)

    def test_tokenizer_file_missing_raises(self, tmp_path):
        pytest.importorskip("tokenizers")
        from tokenizer_wrapper import CopperTokenizer

        with pytest.raises(FileNotFoundError):
            CopperTokenizer(tmp_path / "missing.json")

    def test_tokenizer_file_too_large_raises(self, tmp_path, monkeypatch):
        pytest.importorskip("tokenizers")
        import tokenizer_wrapper

        path = tmp_path / "big.json"
        path.write_bytes(b"x" * 64)
        monkeypatch.setattr(tokenizer_wrapper, "MAX_TOKENIZER_BYTES", 16)
        with pytest.raises(ValueError):
            tokenizer_wrapper.CopperTokenizer(path)


class TestModelSaveAndLoadBehavior:
    def test_save_and_load_roundtrip_without_temp_files(self, tmp_path):
        torch = pytest.importorskip("torch")
        pytest.importorskip("safetensors")
        from model import CopperConfig, CopperForCausalLM

        cfg = CopperConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
        model = CopperForCausalLM(cfg)
        out = tmp_path / "ckpt"
        with torch.no_grad():
            model.save_pretrained(out)
        assert (out / "model.safetensors").is_file()
        assert (out / "config.json").is_file()
        leftovers = [p for p in out.iterdir() if p.name.endswith(".tmp")]
        assert leftovers == []
        loaded = CopperForCausalLM.from_pretrained(out, device="cpu")
        assert loaded.config.vocab_size == 64
        cfg_data = json.loads((out / "config.json").read_text(encoding="utf-8"))
        assert cfg_data["ngram_orders"] == [2, 3]

    def test_from_pretrained_rejects_oversized_config(self, tmp_path):
        pytest.importorskip("torch")
        pytest.importorskip("safetensors")
        import model as model_mod

        original = model_mod.MAX_CONFIG_BYTES
        model_mod.MAX_CONFIG_BYTES = 16
        try:
            (tmp_path / "config.json").write_text(
                json.dumps({"hidden_size": 8}) + " " * 64, encoding="utf-8"
            )
            with pytest.raises(ValueError):
                model_mod.CopperForCausalLM.from_pretrained(
                    tmp_path, device="cpu"
                )
        finally:
            model_mod.MAX_CONFIG_BYTES = original
