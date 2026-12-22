"""CopperForCausalLM - from-scratch ~1B parameter causal Transformer.

Llama/Mistral-style architecture with:
- RMSNorm (pre-normalisation)
- RoPE rotary embeddings
- Grouped-query attention (GQA)
- SwiGLU feed-forward network
- torch.nn.functional.scaled_dot_product_attention for attn computation
- KV-cache autoregressive generation
- Gradient checkpointing support
- safetensors save / load helpers
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F

try:
    from .file_safety import (
        atomic_temp_path,
        atomic_write_text,
        read_text_capped,
    )
except ImportError:
    from file_safety import (
        atomic_temp_path,
        atomic_write_text,
        read_text_capped,
    )

MAX_CONFIG_BYTES = 1024 * 1024

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class CopperConfig:
    """Hyper-parameters for the ~1B parameter coPPeR model."""

    vocab_size: int = 32768
    hidden_size: int = 1536
    intermediate_size: int = 5632
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    max_position_embeddings: int = 4096
    rope_theta: float = 100_000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    use_gradient_checkpointing: bool = False
    arch: str = (
        "copper-1b"  # persisted into config.json so downstream tools know the variant
    )
    # coPPeR-2B extensions (disabled by default for backward compatibility)
    use_ngram_table: bool = False
    ngram_num_buckets: int = 2_097_152  # 2^21 buckets
    ngram_dim: int = 512
    ngram_orders: tuple[int, ...] = (2, 3)
    ngram_offload_cpu: bool = True  # keep large n-gram table in system RAM
    mtp_steps: int = 0  # 0 = disabled; 1 = predicts t+2 alongside standard head
    mtp_loss_weight: float = 0.3

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        n = self.num_hidden_layers
        d = self.hidden_size
        head_dim = d // self.num_attention_heads
        kv_groups = self.num_attention_heads // self.num_key_value_heads
        kv_dim = head_dim * kv_groups

        # Embedding + unembedding (untied)
        params = 2 * self.vocab_size * d

        # Per-layer parameters
        per_layer = 0
        per_layer += 2 * d  # rms_norm (gamma for attn, gamma for mlp)
        # Attention projections (no bias)
        per_layer += d * d + d * kv_dim + d * kv_dim + d * d  # q,k,v,o
        # MLP SwiGLU (no bias)
        per_layer += (
            d * self.intermediate_size * 2 + self.intermediate_size * d
        )  # gate, up, down
        params += n * per_layer

        # coPPeR-2B: n-gram table + projection + MTP head
        if self.use_ngram_table:
            # Large n-gram embedding table (lives in system RAM when offloaded)
            params += self.ngram_num_buckets * self.ngram_dim
            # Projection: Linear(ngram_dim, hidden_size) + RMSNorm + gate
            params += self.ngram_dim * self.hidden_size  # Linear weight
            params += self.ngram_dim  # RMSNorm gamma
            params += self.hidden_size  # gate vector

        if self.mtp_steps > 0:
            # MTP head: RMSNorm(h) + RMSNorm(emb) + Linear(2d, d) + 1 decoder layer + RMSNorm
            params += self.mtp_steps * (
                2 * d  # two RMSNorms
                + 2 * d * d  # Linear(2d, d) weight
                + per_layer  # one full decoder layer
                + d  # final RMSNorm
            )

        return params

    @classmethod
    def copper_2b(cls) -> CopperConfig:
        """Return the coPPeR-2B hybrid architecture configuration.

        Total params ~2.1B (within 2B-4B cap), GPU active ~1.03B (RTX 5070 Ti 12 GB),
        RAM n-gram table ~1.07B (offloaded to system RAM).
        """
        return cls(
            arch="copper-2b",
            use_ngram_table=True,
            ngram_num_buckets=2_097_152,
            ngram_dim=512,
            ngram_orders=(2, 3),
            ngram_offload_cpu=True,
            mtp_steps=1,
            mtp_loss_weight=0.3,
        )

    def parameter_breakdown(self) -> dict[str, int]:
        """Return exact analytical parameter counts for each component.

        Keys:
            backbone_params: embeddings + decoder layers + lm_head
            ngram_table_params: large n-gram embedding table (0 when disabled)
            ngram_projection_params: n-gram RMSNorm + Linear + gate (0 when disabled)
            mtp_params: MTP head parameters (0 when disabled)
            gpu_active_params: params that must live on the GPU (backbone +
                n-gram projection + MTP; excludes the offloaded n-gram table)
            total_params: sum of all of the above (== count_parameters())
        """
        cfg = self
        d = cfg.hidden_size
        head_dim = d // cfg.num_attention_heads
        kv_groups = cfg.num_attention_heads // cfg.num_key_value_heads
        kv_dim = head_dim * kv_groups

        # Backbone: embeddings + layers + lm_head
        backbone = 2 * cfg.vocab_size * d  # embed + unembed
        per_layer = (
            2 * d  # norms
            + d * d
            + d * kv_dim
            + d * kv_dim
            + d * d  # attention projections
            + d * cfg.intermediate_size * 2
            + cfg.intermediate_size * d  # SwiGLU MLP
        )
        backbone += cfg.num_hidden_layers * per_layer

        ngram_table = 0
        ngram_proj = 0
        if cfg.use_ngram_table:
            ngram_table = cfg.ngram_num_buckets * cfg.ngram_dim
            ngram_proj = (
                cfg.ngram_dim * d  # Linear projection weight
                + cfg.ngram_dim  # RMSNorm gamma
                + d  # gate vector
            )

        mtp = 0
        if cfg.mtp_steps > 0:
            mtp = cfg.mtp_steps * (
                2 * d  # two RMSNorms (hidden + embedding)
                + 2 * d * d  # Linear(2d, d) weight
                + per_layer  # one full decoder layer
                + d  # final RMSNorm
            )

        # GPU active: backbone + n-gram projection (+ MTP); table can be offloaded
        gpu_active = backbone + ngram_proj if cfg.use_ngram_table else backbone
        if cfg.mtp_steps > 0:
            gpu_active += mtp

        total = backbone + ngram_table + ngram_proj + mtp

        return {
            "backbone_params": backbone,
            "ngram_table_params": ngram_table,
            "ngram_projection_params": ngram_proj,
            "mtp_params": mtp,
            "gpu_active_params": gpu_active,
            "total_params": total,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of all config fields.

        ``ngram_orders`` is emitted as a list (JSON-safe); ``from_dict``
        converts it back to a tuple on the round-trip.
        """
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CopperConfig:
        """Reconstruct a CopperConfig from a dict, ignoring unknown keys.

        Backward-compatible with 1B-era config.json files that lack the
        ngram/mtp keys (dataclass defaults apply).  Converts
        ``ngram_orders`` back to a tuple when it arrives as a list from JSON.
        """
        field_names = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in field_names}
        if isinstance(kwargs.get("ngram_orders"), (list, tuple)):
            kwargs["ngram_orders"] = tuple(int(o) for o in kwargs["ngram_orders"])
        return cls(**kwargs)

    @classmethod
    def from_checkpoint_dir(cls, ckpt_dir: str | Path) -> CopperConfig:
        """Load the CopperConfig saved alongside a checkpoint (config.json).

        Supports both copper-1b and copper-2b checkpoints: 1B-era config.json
        files without ngram/mtp keys cleanly fall back to the defaults.
        """
        ckpt_dir = Path(ckpt_dir)
        cfg_path = ckpt_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"No config.json in {ckpt_dir}")
        return cls.from_dict(json.loads(read_text_capped(cfg_path, MAX_CONFIG_BYTES)))


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization (pre-norm)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)
        return (x_normed * self.weight).to(x.dtype)


# ---------------------------------------------------------------------------
# Rotary Embeddings
# ---------------------------------------------------------------------------


def _precompute_freqs_cis(
    dim: int,
    end: int,
    theta: float = 10_000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-compute cos/sin frequency cache for RoPE."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(end, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]


def _apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.LongTensor | None = None,
) -> torch.Tensor:
    """Apply rotary embeddings to x (batch, heads, seq_len, head_dim)."""
    if position_ids is not None:
        cos = cos.index_select(0, position_ids)
        sin = sin.index_select(0, position_ids)
    else:
        seq_len = x.shape[2]
        cos = cos[:seq_len]
        sin = sin[:seq_len]

    x_even = x[..., 0::2].float()
    x_odd = x[..., 1::2].float()

    cos = cos.squeeze(1).unsqueeze(0).unsqueeze(0)
    sin = sin.squeeze(1).unsqueeze(0).unsqueeze(0)

    out = torch.stack(
        (x_even * cos - x_odd * sin, x_even * sin + x_odd * cos),
        dim=-1,
    )
    return out.reshape(*x.shape).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary embedding cache with support for KV-cache offset."""

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 4096,
        theta: float = 10_000.0,
    ) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even"
        self.head_dim = head_dim
        self.register_buffer(
            "cos_sin",
            torch.zeros(max_position_embeddings, 1, head_dim // 2, 2),
            persistent=False,
        )
        cos, sin = _precompute_freqs_cis(head_dim, max_position_embeddings, theta)
        self.cos_sin[:, :, :, 0] = cos
        self.cos_sin[:, :, :, 1] = sin

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) tensors for rotary embedding.

        Positions are ABSOLUTE (Sub-Prompt 42): a full forward over S tokens
        uses rows 0..S-1, and a KV-cached step with position_ids=[p] uses
        row p. The previous conventions (right-aligned start=M-seq_len for
        full forwards, start=max(position_ids)+1 for cached steps) rotated
        cached decode steps at positions unrelated to prefill and overflowed
        the table past row M-1, making KV-cached decoding inconsistent with
        the full forward no matter how correct the cache itself was.
        """
        seq_len = x.shape[2]
        if position_ids is not None:
            start = int(position_ids.min().item())
        else:
            start = 0
        end = min(start + seq_len, self.cos_sin.shape[0])
        chunk = self.cos_sin[start:end]
        cos = chunk[:, :, :, 0].to(x.dtype)
        sin = chunk[:, :, :, 1].to(x.dtype)
        return cos, sin


# ---------------------------------------------------------------------------
# coPPeR-2B: N-gram Embedding Table with CPU Offload
# ---------------------------------------------------------------------------


class NGramEmbeddingTable(nn.Module):
    """Multi-order causal n-gram embedding table with optional CPU offload.

    Computes 2-gram and 3-gram bucket indices using deterministic prime-hash
    mixing of past+current token IDs (position t depends ONLY on tokens <= t).
    When ``ngram_offload_cpu=True``, the large embedding table stays in system
    RAM and only the looked-up activations are transferred to the backbone device.
    """

    def __init__(self, config: CopperConfig) -> None:
        super().__init__()
        self.config = config
        self.num_buckets = config.ngram_num_buckets
        self.ngram_dim = config.ngram_dim
        self.orders = config.ngram_orders
        self.offload_cpu = config.ngram_offload_cpu

        # Large embedding table (2^21 buckets x 512 dim = ~1.07B params)
        self.table = nn.Embedding(self.num_buckets, self.ngram_dim)
        nn.init.normal_(self.table.weight, std=0.02)

        # Projection stack (lives on backbone device)
        self.norm = RMSNorm(self.ngram_dim, eps=config.rms_norm_eps)
        self.proj = nn.Linear(self.ngram_dim, config.hidden_size, bias=False)
        # Zero-init gate for stable early training
        self.gate = nn.Parameter(torch.zeros(config.hidden_size))

    def _apply(self, fn, recurse=True):
        """Keep the large embedding table on CPU even when model.to(device) is called.

        nn.Module.to()/.cuda()/.float() all funnel through _apply, which does NOT
        call child-module .to() overrides; we temporarily detach the table so the
        device/dtype transform skips it, then re-register it untouched.
        """
        if self.offload_cpu and recurse:
            table = self.table
            del self.table
            super()._apply(fn, recurse=recurse)
            self.table = table  # re-registers submodule; stays on original device
            return self
        return super()._apply(fn, recurse=recurse)

    def _compute_bucket_indices(
        self, input_ids: torch.LongTensor, order: int
    ) -> torch.LongTensor:
        """Compute causal n-gram bucket indices for a given order.

        Position t uses tokens [t-order+1, ..., t] (zero-padded before position 0).
        Deterministic prime-hash mixing ensures position t depends ONLY on
        tokens <= t (strict causal invariance).
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        # Pad left with zeros for positions < order-1
        padded = F.pad(input_ids, (order - 1, 0), mode="constant", value=0)

        # Rolling hash of the causal window; per-order salt avoids cross-order collisions
        salt = ((order + 1) * 1_000_003) % self.num_buckets
        buckets = torch.full((bsz, seq_len), salt, dtype=torch.long, device=device)

        for offset in range(order):
            # Token x_{t - order + 1 + offset}: rolling window over padded sequence
            tok = padded[:, offset : offset + seq_len]
            prime = 1_000_003 + offset * 7_919
            buckets = (buckets * prime + tok) % self.num_buckets

        return buckets

    def forward(
        self,
        input_ids: torch.LongTensor,
        prev_token_ids: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        """Look up n-gram embeddings and project to hidden_size with gated fusion.

        Args:
            input_ids: Token IDs of shape [B, S].
            prev_token_ids: Optional [B, K] tensor holding the K tokens
                IMMEDIATELY PRECEDING ``input_ids`` (K >= max(orders) - 1,
                e.g. the last 2 tokens of the sequence). During KV-cached
                decoding ``input_ids`` is only the single new token, so
                without this history x_{t-1}/x_{t-2} would be zero-padded and
                every n-gram hash after prefill would be corrupted. When
                provided, bucket indices are computed over
                ``cat([prev_token_ids, input_ids])`` and sliced back to the
                last S positions, making the result bit-for-bit identical to
                running the table on the full uncached sequence.
        """
        bsz, seq_len = input_ids.shape
        table_device = self.table.weight.device
        proj_device = self.proj.weight.device
        has_history = prev_token_ids is not None and prev_token_ids.shape[1] > 0

        # Accumulate looked-up n-gram features on the projection stack's device/dtype
        ngram_sum = torch.zeros(
            bsz,
            seq_len,
            self.ngram_dim,
            device=proj_device,
            dtype=self.proj.weight.dtype,
        )

        for order in self.orders:
            # Hash on the table's device (CPU when offloaded) then look up
            if has_history:
                combined = torch.cat(
                    [prev_token_ids.to(table_device), input_ids.to(table_device)],
                    dim=1,
                )
                buckets = self._compute_bucket_indices(combined, order)[:, -seq_len:]
            else:
                buckets = self._compute_bucket_indices(
                    input_ids.to(table_device), order
                )
            embeddings = self.table(buckets)
            # Transfer only the looked-up activations to the backbone device/dtype
            embeddings = embeddings.to(device=proj_device, dtype=self.proj.weight.dtype)
            ngram_sum = ngram_sum + embeddings

        # Project and apply gated fusion (gate zero-init => stable early training)
        projected = self.proj(self.norm(ngram_sum))
        gated = projected * self.gate.unsqueeze(0).unsqueeze(0)

        return gated


# ---------------------------------------------------------------------------
# coPPeR-2B: Multi-Token Prediction (MTP) Head
# ---------------------------------------------------------------------------


class MTPHead(nn.Module):
    """Multi-token prediction head for coPPeR-2B.

    For mtp_steps=1, predicts token t+2 from backbone hidden state h_t and
    shifted input embedding emb(x_{t+1}). Uses RMSNorm + Linear + lightweight
    decoder layer + RMSNorm + shared lm_head (no duplicate vocab matrix).
    """

    def __init__(self, config: CopperConfig) -> None:
        super().__init__()
        self.config = config
        self.mtp_steps = config.mtp_steps
        d = config.hidden_size

        # Per-step modules (list for mtp_steps > 1)
        self.norm_h = nn.ModuleList(
            [RMSNorm(d, eps=config.rms_norm_eps) for _ in range(self.mtp_steps)]
        )
        self.norm_e = nn.ModuleList(
            [RMSNorm(d, eps=config.rms_norm_eps) for _ in range(self.mtp_steps)]
        )
        self.proj = nn.ModuleList(
            [nn.Linear(2 * d, d, bias=False) for _ in range(self.mtp_steps)]
        )
        self.layers = nn.ModuleList(
            [CopperDecoderLayer(config) for _ in range(self.mtp_steps)]
        )
        self.norm_out = nn.ModuleList(
            [RMSNorm(d, eps=config.rms_norm_eps) for _ in range(self.mtp_steps)]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        embed_next: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MTP hidden features for one step.

        Args:
            hidden_states: Backbone hidden states h_t [B, T, d] (position t).
            embed_next: Embeddings of the NEXT input tokens emb(x_{t+1}) [B, T, d].

        Returns:
            Normalized hidden features [B, T, d] ready for the shared lm_head.
            Position t of the output predicts token x_{t+2}.
        """
        # Concatenate RMSNorm(h_t) and RMSNorm(emb(x_{t+1}))
        h_normed = self.norm_h[0](hidden_states)
        e_normed = self.norm_e[0](embed_next)
        concat = torch.cat([h_normed, e_normed], dim=-1)

        # Project and pass through the lightweight decoder layer
        projected = self.proj[0](concat)
        layer_out, _ = self.layers[0](projected)
        return self.norm_out[0](layer_out)


# ---------------------------------------------------------------------------
# Attention - GQA + KV-cache support
# ---------------------------------------------------------------------------


class CopperAttention(nn.Module):
    """Multi-head attention with grouped-query and optional KV cache."""

    def __init__(self, config: CopperConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        assert config.hidden_size % self.num_heads == 0

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )

        self.rotary = RotaryEmbedding(
            head_dim=self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            theta=config.rope_theta,
        )

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Repeat KV heads to match query-head count for GQA."""
        if self.kv_groups == 1:
            return x
        b, _h, slen, d = x.shape
        return (
            x.view(b, self.num_kv_heads, 1, slen, d)
            .expand(-1, -1, self.kv_groups, -1, -1)
            .reshape(b, self.num_heads, slen, d)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor] | None]:
        """Forward pass through the attention layer."""
        bsz, q_len, _ = hidden_states.shape

        # Project Q, K, V
        query_states = self.q_proj(hidden_states)
        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = self.k_proj(hidden_states)
        key_states = key_states.view(
            bsz, q_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        value_states = self.v_proj(hidden_states)
        value_states = value_states.view(
            bsz, q_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        # Rotary embeddings — apply BEFORE concatenation so each tensor gets
        # the correct position offset.  Cached K/V already have their RoPE from
        # when they were generated.
        if past_key_value is not None:
            past_len = past_key_value[0].shape[2]
            q_pos = torch.arange(
                past_len, past_len + q_len, device=query_states.device
            ).unsqueeze(0)
            cos_q, sin_q = self.rotary(query_states, position_ids=q_pos)
            query_states = _apply_rotary_emb(query_states, cos_q, sin_q)

            k_pos = torch.arange(
                past_len, past_len + q_len, device=key_states.device
            ).unsqueeze(0)
            cos_k, sin_k = self.rotary(key_states, position_ids=k_pos)
            key_states = _apply_rotary_emb(key_states, cos_k, sin_k)
        else:
            # Training path: all tokens at [0..seq_len-1]
            cos, sin = self.rotary(query_states)
            query_states = _apply_rotary_emb(query_states, cos, sin)
            key_states = _apply_rotary_emb(key_states, cos, sin)

        # KV-cache concatenation (after RoPE so cached K/V keep original embeddings)
        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        next_kv_cache = (key_states, value_states) if use_cache else None

        # Repeat KV heads for GQA
        key_states = self._repeat_kv(key_states)
        value_states = self._repeat_kv(value_states)

        # Scaled dot-product attention.
        # Prefill (no cache, q_len == kv_len): is_causal=True is exactly the
        # causal mask (top-left == bottom-right alignment when shapes match).
        # Incremental KV-cache steps (q_len < kv_len): is_causal=True would be
        # TOP-LEFT aligned in SDPA, truncating each incremental query to only
        # the first cached key (Sub-Prompt 42 probe finding), so we build the
        # bottom-right aligned causal mask explicitly: query i attends to keys
        # 0..past_len+i.
        if past_key_value is not None:
            kv_len = key_states.shape[2]
            key_pos = torch.arange(kv_len, device=query_states.device)
            query_pos = torch.arange(
                kv_len - q_len, kv_len, device=query_states.device
            ).unsqueeze(1)
            causal_mask = key_pos.unsqueeze(0) <= query_pos  # [q_len, kv_len]
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=causal_mask,
            )
        else:
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                is_causal=True,
            )

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.o_proj(attn_output), next_kv_cache


# ---------------------------------------------------------------------------
# MLP - SwiGLU feed-forward network
# ---------------------------------------------------------------------------


class CopperMLP(nn.Module):
    """SwiGLU feed-forward network (no bias)."""

    def __init__(self, config: CopperConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# Decoder layer - Pre-Norm residual connections
# ---------------------------------------------------------------------------


class CopperDecoderLayer(nn.Module):
    """A single Transformer decoder layer."""

    def __init__(self, config: CopperConfig) -> None:
        super().__init__()
        self.self_attn = CopperAttention(config)
        self.mlp = CopperMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor] | None]:
        """Forward pass with pre-normalisation residual connections."""
        attn_output, next_kv = self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = hidden_states + attn_output

        mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = hidden_states + mlp_output

        return hidden_states, next_kv


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class CopperForCausalLM(nn.Module):
    """~1B parameter causal language model built from scratch."""

    config_class = CopperConfig

    def __init__(self, config: CopperConfig | None = None) -> None:
        super().__init__()
        self.config = config or CopperConfig()
        cfg = self.config

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [CopperDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        if not cfg.tie_word_embeddings:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        else:
            self.lm_head = None

        # coPPeR-2B: n-gram table and MTP head (optional)
        self.ngram_table = None
        if cfg.use_ngram_table:
            self.ngram_table = NGramEmbeddingTable(cfg)

        self.mtp_head = None
        if cfg.mtp_steps > 0:
            self.mtp_head = MTPHead(cfg)

        # Gradient checkpointing flag (HF-style API). Disabled by default so
        # inference and existing tests behave identically; enabling it trades
        # ~30% extra compute for a large activation-memory reduction during
        # training (used by the low-VRAM 12 GB RTX 5070 Ti training path).
        self.gradient_checkpointing = False
        for layer in self.layers:
            _ = layer.self_attn.rotary

    @property
    def use_gradient_checkpointing(self) -> bool:
        """Backward-compatible alias for :attr:`gradient_checkpointing`."""
        return self.gradient_checkpointing

    def gradient_checkpointing_enable(self) -> None:
        """Enable gradient checkpointing (recompute layers during backward)."""
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        """Disable gradient checkpointing."""
        self.gradient_checkpointing = False

    # Backward-compatible method aliases (pre-Sub-Prompt-39 naming).
    def enable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing_enable()

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing_disable()

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor | None = None,
        past_key_values: list[tuple[torch.Tensor]] | None = None,
        use_cache: bool = False,
        return_mtp: bool = False,
        prev_token_ids: torch.LongTensor | None = None,
    ) -> dict[str, Any]:
        """Forward pass through the model.

        Args:
            input_ids: Token IDs of shape [B, S].
            labels: Optional labels for causal LM loss.
            past_key_values: Optional KV cache from previous steps.
            use_cache: Whether to return the updated KV cache.
            return_mtp: Whether to also compute MTP head logits.
            prev_token_ids: Optional [B, K] tensor of the K tokens IMMEDIATELY
                PRECEDING ``input_ids`` (e.g. ``generated[:, -3:-1]`` when
                feeding ``generated[:, -1:]``). Only consumed by the coPPeR-2B
                n-gram table so incremental KV-cached decoding hashes the true
                causal context instead of zero padding.
        """
        hidden_states = self.embed_tokens(input_ids)

        # coPPeR-2B: Add n-gram table contribution if enabled
        if self.ngram_table is not None:
            ngram_contribution = self.ngram_table(
                input_ids, prev_token_ids=prev_token_ids
            )
            hidden_states = hidden_states + ngram_contribution

        # Pass through decoder layers - causality handled entirely by
        # CopperAttention.is_causal (no explicit attention_mask needed).
        presents = [] if use_cache else None
        # Gradient checkpointing applies ONLY during training and NEVER with a
        # KV cache (past_key_values is None and use_cache is False), so
        # inference and generation behaviour are bit-identical to before.
        use_grad_ckpt = (
            self.gradient_checkpointing
            and self.training
            and past_key_values is None
            and not use_cache
        )
        for idx, layer in enumerate(self.layers):
            kwargs: dict[str, Any] = {
                "hidden_states": hidden_states,
                "use_cache": use_cache,
            }
            if past_key_values is not None:
                kwargs["past_key_value"] = past_key_values[idx]

            if use_grad_ckpt:
                _layer = layer

                def _checkpoint_fn(hs, layer=_layer):
                    return layer.forward(
                        hs, attention_mask=None, past_key_value=None, use_cache=False
                    )

                # use_reentrant=False: non-reentrant checkpointing backprops
                # cleanly into parameters even when no positional input
                # carries requires_grad, and supports tuple outputs.
                out_tuple = torch.utils.checkpoint.checkpoint(
                    _checkpoint_fn,
                    kwargs["hidden_states"],
                    use_reentrant=False,
                )
                hidden_states = (
                    out_tuple[0] if isinstance(out_tuple, tuple) else out_tuple
                )
            else:
                hidden_states, next_kv = layer(**kwargs)
                if presents is not None:
                    presents.append(next_kv)

        hidden_states = self.norm(hidden_states)
        logits_fn = (
            self.lm_head if not self.config.tie_word_embeddings else self.embed_tokens
        )
        logits = logits_fn(hidden_states)

        loss = None
        if labels is not None:
            # Standard causal LM loss: shift logits and labels
            shift_logits = logits[:, :-1, :].reshape(-1, self.config.vocab_size)
            shift_labels = labels[:, 1:].reshape(-1).to(shift_logits.device)
            valid_mask = shift_labels != -100
            if not valid_mask.any():
                # All labels masked — return zero loss instead of nan
                loss = torch.tensor(
                    0.0, device=shift_logits.device, dtype=shift_logits.dtype
                )
            else:
                loss = F.cross_entropy(
                    shift_logits[valid_mask],
                    shift_labels[valid_mask],
                    ignore_index=-100,
                )

        # coPPeR-2B: MTP head (optional). Position t of mtp_logits (t in 0..S-2)
        # is computed from (h_t, emb(x_{t+1})) and predicts token x_{t+2}.
        mtp_logits = None
        if self.mtp_head is not None and return_mtp and input_ids.shape[1] > 1:
            embed_next = self.embed_tokens(input_ids[:, 1:])
            mtp_feats = self.mtp_head(hidden_states[:, :-1, :], embed_next)
            mtp_logits = logits_fn(mtp_feats)

        return {
            "logits": logits,
            "loss": loss,
            "past_key_values": presents if use_cache else None,
            "mtp_logits": mtp_logits,
            # Backbone hidden states (post final norm); needed by
            # generate_with_mtp for MTP drafting. Additive key.
            "hidden_states": hidden_states,
        }

    # ------------------------------------------------------------------
    # Generation (autoregressive with KV cache)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        eos_token_id: int = 3,
        ban_token_ids: list[int] | None = None,
    ) -> torch.LongTensor:
        """Autoregressive generation with KV caching.

        Args:
            input_ids: Input token IDs.
            max_new_tokens: Maximum number of new tokens to generate.
            temperature: Sampling temperature (0.0 = greedy argmax).
            eos_token_id: Token ID that terminates generation.
            ban_token_ids: Optional list of token IDs to suppress
                (set their logits to -inf) at every decoding step.
        """
        generated = input_ids.clone()
        past_key_values = None
        banned_set = set(ban_token_ids) if ban_token_ids else None

        for _ in range(max_new_tokens):
            if past_key_values is None:
                out = self(input_ids=generated, use_cache=True)
                logits = out["logits"][:, -1, :]
                past_key_values = out["past_key_values"]
            else:
                last_token = generated[:, -1:]
                out = self(
                    input_ids=last_token,
                    past_key_values=past_key_values,
                    use_cache=True,
                    # Causal n-gram history: the 2 tokens immediately before
                    # the token being fed (Sub-Prompt 42).
                    prev_token_ids=generated[:, -3:-1],
                )
                logits = out["logits"][:, -1, :]
                past_key_values = out["past_key_values"]

            # Suppress banned token logits (e.g. <|unk|> at ID 0)
            if banned_set is not None:
                for tid in banned_set:
                    logits[:, tid] = float("-inf")

            if temperature > 0.0:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=1)

            if (next_token == eos_token_id).all():
                break

        return generated

    @torch.no_grad()
    def generate_with_mtp(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        eos_token_id: int = 3,
        ban_token_ids: list[int] | None = None,
    ) -> torch.LongTensor:
        """Self-speculative generation using the MTP head for multi-token drafting.

        Replicates :meth:`generate`'s KV-cache decoding steps EXACTLY (same
        operations in the same order), so the main-head path is bit-for-bit
        identical. On top of that, each iteration:

        1. main head predicts the next token ``a`` (identical to generate());
        2. the MTP head DRAFTS the token after ``a`` from (h_last, emb(a));
        3. the draft ``b`` is VERIFIED against the main head's logits after
           feeding ``a``: if they agree, ``b`` is accepted immediately (one
           token per MTP-verified step); otherwise decoding continues with
           only ``a``.

        Every accepted token equals the standard greedy (or sampled-with-fixed-
        seed) prediction, so output matches :meth:`generate` exactly.
        """
        if self.mtp_head is None:
            raise ValueError("generate_with_mtp requires mtp_steps > 0")

        logits_fn = (
            self.lm_head if not self.config.tie_word_embeddings else self.embed_tokens
        )
        banned_set = set(ban_token_ids) if ban_token_ids else None

        def _suppress(logits: torch.Tensor) -> torch.Tensor:
            if banned_set is not None:
                for tid in banned_set:
                    logits[:, tid] = float("-inf")
            return logits

        def _sample(logits: torch.Tensor) -> torch.Tensor:
            logits = _suppress(logits)
            if temperature > 0.0:
                probs = torch.softmax(logits / temperature, dim=-1)
                return torch.multinomial(probs, num_samples=1)
            return logits.argmax(dim=-1, keepdim=True)

        generated = input_ids.clone()

        # Initial full forward over the prompt (same op as generate()'s first step)
        out = self(input_ids=generated, use_cache=True)
        past = out["past_key_values"]
        h_last = out["hidden_states"][:, -1:, :]
        next_logits = _suppress(out["logits"][:, -1, :])

        n_new = 0
        while n_new < max_new_tokens:
            # Step 1: main-head prediction for the next token `a`
            a = _sample(next_logits)

            # Step 2: MTP draft `b` = predicted token AFTER `a`
            draft_feats = self.mtp_head(h_last, self.embed_tokens(a))
            b = logits_fn(draft_feats)[:, -1, :].argmax(dim=-1, keepdim=True)

            # Feed `a` through the KV cache (bit-identical to generate()'s
            # step), preserving the true causal n-gram history. `generated`
            # does NOT yet contain `a`, so its last 2 tokens are exactly the
            # history preceding `a`.
            prev_ids = generated[:, -2:]
            generated = torch.cat([generated, a], dim=1)
            step_out = self(
                input_ids=a,
                past_key_values=past,
                use_cache=True,
                prev_token_ids=prev_ids,
            )
            past = step_out["past_key_values"]
            h_last = step_out["hidden_states"][:, -1:, :]
            next_logits = _suppress(step_out["logits"][:, -1, :])
            n_new += 1

            if (a == eos_token_id).all():
                break

            # Step 3: verify draft `b` against the main head after seeing `a`
            v = next_logits.argmax(dim=-1, keepdim=True)
            if (v == b).all() and n_new < max_new_tokens:
                # `generated` ends with `a`; its last 2 tokens precede `b`.
                prev_ids = generated[:, -2:]
                generated = torch.cat([generated, b], dim=1)
                step_out = self(
                    input_ids=b,
                    past_key_values=past,
                    use_cache=True,
                    prev_token_ids=prev_ids,
                )
                past = step_out["past_key_values"]
                h_last = step_out["hidden_states"][:, -1:, :]
                next_logits = _suppress(step_out["logits"][:, -1, :])
                n_new += 1
                if (b == eos_token_id).all():
                    break

        return generated

    # ------------------------------------------------------------------
    # Save / Load helpers
    # ------------------------------------------------------------------

    def save_pretrained(self, save_dir: str | Path) -> None:
        """Save model weights (safetensors) and config to save_dir."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        from safetensors.torch import save_file

        state_dict = self.state_dict()
        with atomic_temp_path(save_dir / "model.safetensors") as tmp_st:
            save_file(state_dict, str(tmp_st))

        atomic_write_text(
            save_dir / "config.json",
            json.dumps(self.config.to_dict(), indent=2),
        )

    @classmethod
    def from_pretrained(
        cls,
        load_dir: str | Path,
        device: str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> CopperForCausalLM:
        """Load model weights (safetensors) and config from load_dir."""
        load_dir = Path(load_dir)
        cfg_dict = json.loads(
            read_text_capped(load_dir / "config.json", MAX_CONFIG_BYTES)
        )
        config = CopperConfig.from_dict(cfg_dict)
        model = cls(config).to(dtype).to(device)

        from safetensors.torch import load_file

        state_dict = load_file(str(load_dir / "model.safetensors"), device=device)
        model.load_state_dict(state_dict, strict=True)
        return model

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return self.config.count_parameters()

    def parameter_breakdown(self) -> dict[str, int]:
        """Return exact parameter counts per component (delegates to config)."""
        return self.config.parameter_breakdown()

    def parameter_count_bytes(self, dtype: torch.dtype = torch.bfloat16) -> int:
        """Estimate bytes needed to store all weights in dtype."""
        byte_size = 2 if dtype == torch.bfloat16 else 4
        return self.config.count_parameters() * byte_size


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def get_model_config() -> CopperConfig:
    """Return the default ~1B parameter configuration for coPPeR."""
    return CopperConfig()
