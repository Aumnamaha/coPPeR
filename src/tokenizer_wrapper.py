"""CopperTokenizer - clean wrapper around tokenizers.Tokenizer for coPPeR.

Provides ChatML rendering, SFT loss-masking encoding, and roundtrip encode/decode.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import tokenizers

try:
    from .file_safety import atomic_temp_path, atomic_write_text
except ImportError:
    from file_safety import atomic_temp_path, atomic_write_text

MAX_TOKENIZER_BYTES = 64 * 1024 * 1024

SPECIAL_TOKENS: list[str] = [
    "<|pad|>",
    "<|unk|>",
    "<|bos|>",
    "<|eos|>",
    "Ċ",
    "ĊĊ",
    "<|doc_start|>",
    "<|doc_end|>",
    "<|diff_start|>",
    "<|diff_end|>",
    "<|sel_start|>",
    "<|sel_end|>",
]

VOCAB_SIZE: int = 32768


def _build_tokenizer(
    vocab_size: int = VOCAB_SIZE,
) -> tokenizers.Tokenizer:
    """Create and return a fresh ByteLevel BPE tokenizer with special tokens."""
    from tokenizers import models, pre_tokenizers

    tok = tokenizers.Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    return tok


class CopperTokenizer:
    """Wraps a trained ``tokenizers.Tokenizer`` with coPPeR conventions."""

    def __init__(self, tokenizer_path: str | Path) -> None:
        tokenizer_path = Path(tokenizer_path)
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")
        if tokenizer_path.stat().st_size > MAX_TOKENIZER_BYTES:
            raise ValueError(
                f"Tokenizer file is too large (limit {MAX_TOKENIZER_BYTES} bytes)"
            )
        self._tok = tokenizers.Tokenizer.from_file(str(tokenizer_path))
        vocab = self._tok.get_vocab()
        for i, tok_str in enumerate(SPECIAL_TOKENS):
            if tok_str not in vocab:
                raise ValueError(
                    f"Special token {tok_str!r} not found at expected ID {i}"
                )
        self.pad_token_id: int = 0
        self.eos_token_id: int = 3

    # ------------------------------------------------------------------
    # Encoding / decoding helpers
    # ------------------------------------------------------------------

    def encode(
        self, text: str, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        """Encode *text* into a list of token IDs.

        Args:
            text: Input string.
            add_bos: Prepend ``<|bos|>`` (ID 2).
            add_eos: Append ``<|eos|>`` (ID 3).

        Returns:
            List of integer token IDs.
        """
        enc = self._tok.encode(text, add_special_tokens=False)
        ids: list[int] = enc.ids
        if add_bos:
            ids.insert(0, 2)  # <|bos|>
        if add_eos:
            ids.append(3)  # <|eos|>
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode a list of token IDs back to text.

               Always passes all IDs through the native decoder so that Ċ (U+010A)
               is correctly restored to
        by the ByteLevel decoder.  Filtering
               special tokens before decoding would remove Ċ and break newline
               reconstruction, so we always use skip_special_tokens=False.

               Args:
                   ids: Token ID sequence.
                   skip_special_tokens: Currently ignored — all IDs are passed through
                       to the native ByteLevel decoder for correct newline handling.

               Returns:
                   Reconstructed string with newlines preserved.
        """
        return self._tok.decode(ids, skip_special_tokens=False)

    # ------------------------------------------------------------------
    # ChatML formatting
    # ------------------------------------------------------------------

    def format_chatml(self, messages: list[dict]) -> str:
        """Render a list of ``{"role": ..., "content": ...}`` dicts as ChatML.

        Convention used by the teacher distillation pipeline::

            Ċ<|system|>\\n{system_content}ĊĊĊ<|user|>\\n{user_content}ĊĊĊ<|assistant|>\\n{response}ĊĊ

        Returns:
            The full ChatML string.
        """
        parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content", "")
            parts.append(f"\u010a<|{role}|>\n{content}")
        return "".join(parts) + "\u010c\u010c"

    # ------------------------------------------------------------------
    # SFT encoding with loss masking
    # ------------------------------------------------------------------

    def encode_sft_example(
        self, messages: list[dict], max_seq_len: int = 2048
    ) -> tuple[list[int], list[int]]:
        """Encode a ChatML message list into ``input_ids`` + ``labels``.

        **Convention (unshifted, equal-length arrays):**

        * ``input_ids`` contains the full token sequence including special tokens.
        * ``labels`` mirrors ``input_ids``, but only tokens that belong to an
          assistant turn are kept; every other position (system, user and tool
          turns plus all role headers) is set to ``-100`` so standard PyTorch
          loss computation

            ``loss = F.cross_entropy(logits[..., :-1, :], labels[..., 1:])``

          automatically ignores non-assistant tokens.
        * ALL assistant turns are unmasked (multi-turn safe), including the
          closing ``ĊĊ`` end-of-turn suffix when the conversation ends with an
          assistant message.
        * When the tokenized sequence exceeds *max_seq_len*, the sequence is
          truncated from the LEFT (keeping the tail) so the final assistant
          turn always survives. The previous right-truncation silently
          produced all-``-100`` label vectors whenever a long user document
          pushed the first assistant header past the sequence limit.

        Masking is computed from per-token character offsets returned by the
        underlying ``tokenizers`` encoding, not from token subsequence search,
        so it is exact for any number of turns.

        Args:
            messages: List of dicts with ``role`` and ``content`` keys.
            max_seq_len: Maximum sequence length.

        Returns:
            Tuple of ``(input_ids, labels)`` each a list of ints, length <= *max_seq_len*.
        """
        # Build the ChatML string while recording per-message character spans
        # so masking is based on character offsets rather than header search.
        parts: list[str] = []
        spans: list[tuple[int, int, str]] = []
        pos = 0
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "") or ""
            part = f"\u010a<|{role}|>\n{content}"
            spans.append((pos, pos + len(part), role))
            parts.append(part)
            pos += len(part)
        chatml = "".join(parts) + "\u010c\u010c"

        enc = self._tok.encode(chatml, add_special_tokens=False)
        all_ids: list[int] = list(enc.ids)
        offsets = enc.offsets or []

        assistant_spans = [(s, e) for (s, e, r) in spans if r == "assistant"]
        if not assistant_spans:
            warnings.warn(
                "encode_sft_example: conversation contains no assistant turn; "
                "all labels will be -100."
            )
        elif spans and spans[-1][2] == "assistant":
            # Fold the trailing end-of-turn suffix into the last assistant span.
            assistant_spans[-1] = (spans[-1][0], len(chatml))

        labels = [-100] * len(all_ids)
        for i, tok_off in enumerate(offsets):
            if i >= len(all_ids):
                break
            if tok_off is None:
                continue
            tok_start = tok_off[0]
            for s, e in assistant_spans:
                if s <= tok_start < e:
                    labels[i] = all_ids[i]
                    break

        # Left-truncate: keep the tail of the sequence so the final assistant
        # turn (and its labels) always survives.
        if len(all_ids) > max_seq_len:
            input_ids = all_ids[-max_seq_len:]
            labels = labels[-max_seq_len:]
            if assistant_spans and not any(l != -100 for l in labels):
                warnings.warn(
                    "encode_sft_example: no valid assistant labels remain after "
                    f"left-truncation to max_seq_len={max_seq_len}."
                )
        else:
            input_ids = all_ids

        return (input_ids, labels)


def train_tokenizer_on_texts(
    texts: list[str],
    vocab_size: int = VOCAB_SIZE,
) -> tokenizers.Tokenizer:
    """Train a BPE tokenizer on raw text and pad to *vocab_size*.

    Args:
        texts: Iterable of strings for training.
        vocab_size: Target vocabulary size (default 32768).

    Returns:
        A trained ``tokenizers.Tokenizer`` instance with special tokens added.
    """
    from tokenizers import decoders, models, normalizers, pre_tokenizers, trainers

    raw_tok = tokenizers.Tokenizer(models.BPE(unk_token="<|unk|>"))
    raw_tok.normalizer = normalizers.NFC()
    raw_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw_tok.decoder = decoders.ByteLevel()

    # Add all special tokens BEFORE training so they occupy IDs 0..N.
    for token in SPECIAL_TOKENS:
        raw_tok.add_tokens([token])

    # Train with a modest initial size; the corpus likely has far fewer
    # unique byte-pair merges than 32768. We pad to the target below.
    initial_vocab = min(vocab_size, max(1000, len(texts) * 50))
    trainer = trainers.BpeTrainer(
        vocab_size=initial_vocab,
        special_tokens=list(SPECIAL_TOKENS),
        show_progress=False,
    )

    raw_tok.train_from_iterator(texts, trainer=trainer)

    # Ensure all SPECIAL_TOKENS are present in the vocab.
    # BpeTrainer.special_tokens may not add tokens absent from the training data,
    # so we explicitly add any missing ones here (preserving existing IDs).
    for token in SPECIAL_TOKENS:
        if token not in raw_tok.get_vocab():
            raw_tok.add_tokens([token])

    # Pad vocabulary if corpus is tiny (smoke tests).
    # Batch-add reserved tokens to avoid ~31k individual FFI calls.
    actual_vocab = raw_tok.get_vocab_size()
    if actual_vocab < vocab_size:
        reserved_tokens = [f"<|reserved_{i}|>" for i in range(actual_vocab, vocab_size)]
        raw_tok.add_tokens(reserved_tokens)

    return raw_tok


def save_tokenizer(
    tok: tokenizers.Tokenizer,
    out_dir: str | Path,
    config_overrides: dict | None = None,
) -> None:
    """Save tokenizer files to *out_dir*."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with atomic_temp_path(out_dir / "copper_tokenizer.json") as tmp_tok:
        tok.save(str(tmp_tok), pretty=True)

    cfg: dict = {
        "model_type": "bpe",
        "vocab_size": VOCAB_SIZE,
        "special_tokens": SPECIAL_TOKENS,
    }
    if config_overrides:
        cfg.update(config_overrides)
    atomic_write_text(
        out_dir / "tokenizer_config.json", json.dumps(cfg, indent=2)
    )


def load_tokenizer(path: str | Path) -> CopperTokenizer:
    """Load a trained tokenizer and return a ``CopperTokenizer`` wrapper."""
    return CopperTokenizer(path)
