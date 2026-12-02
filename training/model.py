"""MathMentor 1B decoder-only transformer.

The default architecture contains 1,006,696,320 trainable parameters
(approximately 1.007B), with tied token/output embeddings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    d_model: int = 1920
    n_layers: int = 16
    n_heads: int = 32
    mlp_ratio: int = 4
    max_seq_len: int = 2048
    rope_base: float = 10000.0
    dropout: float = 0.0
    tie_embeddings: bool = True
    activation_checkpointing: bool = False

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        x_float = x.float()
        x_norm = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_norm * self.weight.float()).to(x_dtype)


def rotary_cos_sin(
    seq_len: int, head_dim: int, device: torch.device, base: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    frequencies = torch.outer(positions, inv_freq)
    phases = torch.cat((frequencies, frequencies), dim=-1)
    return phases.cos().to(dtype)[None, None, :, :], phases.sin().to(dtype)[None, None, :, :]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)
    return q, k


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = config.dropout
        self.rope_base = config.rope_base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, dim = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        cos, sin = rotary_cos_sin(seq_len, self.head_dim, x.device, self.rope_base, q.dtype)
        q, k = apply_rotary(q, k, cos, sin)
        # PyTorch selects a memory-efficient scaled-dot-product attention kernel when available.
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, dim)
        return self.out_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden = config.d_model * config.mlp_ratio
        self.gate_proj = nn.Linear(config.d_model, hidden, bias=False)
        self.up_proj = nn.Linear(config.d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.d_model)
        self.mlp = SwiGLU(config)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.resid_dropout(self.attn(self.attn_norm(x)))
        x = x + self.resid_dropout(self.mlp(self.mlp_norm(x)))
        return x


class MathMentorGPT(nn.Module):
    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config or ModelConfig()
        self.token_embedding = nn.Embedding(self.config.vocab_size, self.config.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(self.config) for _ in range(self.config.n_layers)]
        )
        self.final_norm = RMSNorm(self.config.d_model)
        self.dropout = nn.Dropout(self.config.dropout)
        self.apply(self._init_weights)

        if self.config.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, input_ids: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.size(1) > self.config.max_seq_len:
            raise ValueError(f"Sequence exceeds max_seq_len={self.config.max_seq_len}")
        x = self.dropout(self.token_embedding(input_ids))
        for block in self.blocks:
            if self.config.activation_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.final_norm(x)
        output_weight = self.token_embedding.weight if self.config.tie_embeddings else self.lm_head.weight
        logits = F.linear(x, output_weight)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self, input_ids: torch.Tensor, max_new_tokens: int = 256,
        temperature: float = 0.8, top_k: int = 50,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.max_seq_len:]
            logits, _ = self(context)
            next_logits = logits[:, -1, :]
            if temperature <= 0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0:
                    cutoff = torch.topk(next_logits, min(top_k, next_logits.size(-1))).values[:, -1, None]
                    next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
                probabilities = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
            input_ids = torch.cat((input_ids, next_token), dim=1)
        return input_ids

    def parameter_count(self, trainable_only: bool = True) -> int:
        params = self.parameters()
        if trainable_only:
            return sum(parameter.numel() for parameter in params if parameter.requires_grad)
        return sum(parameter.numel() for parameter in params)

    def architecture_report(self) -> dict:
        return {
            "name": "MathMentorGPT-1B",
            "config": asdict(self.config),
            "trainable_parameters": self.parameter_count(),
            "approximate_billions": self.parameter_count() / 1_000_000_000,
            "embedding_weights_tied": self.config.tie_embeddings,
        }


def default_config() -> ModelConfig:
    return ModelConfig()


def expected_default_parameter_count() -> int:
    c = default_config()
    d, v, layers = c.d_model, c.vocab_size, c.n_layers
    # Four attention matrices + three 4x-width SwiGLU matrices per block,
    # token embeddings, two RMSNorm scales per block, and the final RMSNorm.
    count = 16 * layers * d * d + (2 * layers + 1) * d + v * d
    if not c.tie_embeddings:
        count += v * d
    return count


if __name__ == "__main__":
    config = default_config()
    expected = expected_default_parameter_count()
    print({
        "architecture": "MathMentorGPT-1B",
        "config": asdict(config),
        "trainable_parameters": expected,
        "approximate_billions": expected / 1_000_000_000,
        "note": "Analytic count only; this command does not allocate the 1B model weights.",
    })
