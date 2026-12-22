"""Modern Decoder-Only Transformer architecture built from scratch in PyTorch.

Implements the canonical post-LLaMA / Qwen / DeepSeek architectural recipe:
- Pre-normalization with RMSNorm (Zhang & Sennrich, 2019)
- Rotary Positional Embeddings (RoPE; Su et al., 2021) using real-valued rotation
  for 100% compatibility with Apple Silicon (MPS), CUDA, and CPU
- Grouped-Query Attention (GQA; Ainslie et al., 2023)
- SwiGLU gated feed-forward layers (Shazeer, 2020)
- Weight-tied token embeddings and LM head (optional)
- RewardModel (scalar sequence reward head) and ActorCriticModel (policy + value head)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    """Hyperparameters for the decoder-only Transformer."""

    vocab_size: int = 50257
    max_seq_len: int = 256
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 688  # ~ (8/3) * d_model rounded to multiple of 16 for SwiGLU
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def preset(cls, name: str, vocab_size: int = 50257, max_seq_len: int | None = None) -> "ModelConfig":
        """Named architecture presets scaled for laptop MPS/CPU through GPU training."""
        presets: dict[str, dict[str, Any]] = {
            # ~6.7M params (mostly embeddings) - instant smoke tests & fast CPU/MPS iteration
            "micro": dict(d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=352, max_seq_len=192),
            # ~16M params - default for Apple Silicon MPS & single-GPU local runs
            "tiny": dict(d_model=256, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=688, max_seq_len=256),
            # ~45M params - solid local pre-training & distillation teacher on MPS/CUDA
            "small": dict(d_model=512, n_layers=6, n_heads=8, n_kv_heads=4, d_ff=1376, max_seq_len=512),
            # ~125M params - GPT-2-small scale for CUDA GPUs
            "medium": dict(d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, d_ff=2048, max_seq_len=1024),
        }
        if name not in presets:
            raise ValueError(f"Unknown preset {name!r}. Choose from {list(presets)}")
        cfg = dict(presets[name])
        if max_seq_len is not None:
            cfg["max_seq_len"] = max_seq_len
        return cls(vocab_size=vocab_size, **cfg)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization: x * g / sqrt(mean(x^2) + eps)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upcast to float32 for variance stability under mixed precision
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Real-valued Rotary Positional Embeddings (RoPE), fully MPS/CUDA/CPU safe."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        positions = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq)  # (seq_len, head_dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, head_dim)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        needed = seq_len + offset
        if needed > self.cos_cached.size(2):
            self._build_cache(needed)
        cos = self.cos_cached[:, :, offset : offset + seq_len, :]
        sin = self.sin_cached[:, :, offset : offset + seq_len, :]
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE rotation to query and key tensors of shape (B, H, T, D)."""
    cos = cos.to(dtype=q.dtype)
    sin = sin.to(dtype=q.dtype)
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention (GQA) with RoPE and optional KV cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        bsz, n_kv, seq_len, head_dim = x.shape
        return (
            x[:, :, None, :, :]
            .expand(bsz, n_kv, self.n_rep, seq_len, head_dim)
            .reshape(bsz, n_kv * self.n_rep, seq_len, head_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v)

        k_exp = self._repeat_kv(k)
        v_exp = self._repeat_kv(v)

        total_len = k_exp.size(2)
        # Explicit causal + padding mask for complete predictability across CUDA/MPS/CPU
        if attention_mask is not None or kv_cache is not None:
            causal = torch.triu(
                torch.ones((seq_len, total_len), device=x.device, dtype=torch.bool),
                diagonal=total_len - seq_len + 1,
            )
            attn_bias = torch.zeros((bsz, 1, seq_len, total_len), device=x.device, dtype=q.dtype)
            attn_bias.masked_fill_(causal[None, None, :, :], float("-inf"))
            if attention_mask is not None:
                # attention_mask: (B, total_len) with 1 for real tokens, 0 for pad
                pad_mask = (attention_mask[:, None, None, :total_len] == 0)
                attn_bias.masked_fill_(pad_mask, float("-inf"))
            out = F.scaled_dot_product_attention(
                q,
                k_exp,
                v_exp,
                attn_mask=attn_bias,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        else:
            out = F.scaled_dot_product_attention(
                q,
                k_exp,
                v_exp,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(out), new_cache


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer decoder block."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h, new_cache = self.attn(
            self.attn_norm(x),
            cos,
            sin,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
        )
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


class GPTModel(nn.Module):
    """Modern decoder-only language model (LLaMA/Qwen/DeepSeek-style)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len, theta=config.rope_theta)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # Scale residual projection weights by 1/sqrt(2*n_layers) (GPT-2 / LLaMA init)
        scale = 1.0 / math.sqrt(2.0 * config.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=0.02 * scale)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=0.02 * scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, trainable_only: bool = False) -> int:
        params = (p for p in self.parameters() if (not trainable_only or p.requires_grad))
        return sum(p.numel() for p in params)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        _, seq_len = input_ids.shape
        offset = kv_caches[0][0].size(2) if kv_caches is not None else 0
        cos, sin = self.rope(seq_len=seq_len, offset=offset)

        x = self.tok_emb(input_ids)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            cache = kv_caches[idx] if kv_caches is not None else None
            x, updated_cache = layer(x, cos, sin, attention_mask=attention_mask, kv_cache=cache)
            new_caches.append(updated_cache)
        x = self.norm(x)
        return x, new_caches

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_hidden: bool = False,
    ) -> dict[str, Any]:
        hidden, new_caches = self.forward_hidden(
            input_ids,
            attention_mask=attention_mask,
            kv_caches=kv_caches,
        )
        logits = self.lm_head(hidden)
        result: dict[str, Any] = {"logits": logits, "kv_caches": new_caches}
        if return_hidden:
            result["hidden_states"] = hidden

        if labels is not None:
            # Standard autoregressive next-token shift: logits[t] predicts labels[t+1]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            result["loss"] = loss
        return result

    def sequence_logprobs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-token log-probabilities log pi(x_{t+1} | x_{<=t}) of shape (B, T-1)."""
        out = self.forward(input_ids, attention_mask=attention_mask)
        logits = out["logits"][:, :-1, :]  # (B, T-1, V)
        targets = input_ids[:, 1:]  # (B, T-1)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        eos_token_id: int | None = None,
        do_sample: bool = True,
    ) -> torch.Tensor:
        """Autoregressive sampling with KV-cache, temperature, top-k, and nucleus (top-p)."""
        was_training = self.training
        self.eval()
        try:
            generated = input_ids.clone()
            max_ctx = self.config.max_seq_len
            if generated.size(1) >= max_ctx:
                generated = generated[:, -(max_ctx - 1) :]

            # Prefill
            out = self.forward(generated)
            kv_caches = out["kv_caches"]
            next_logits = out["logits"][:, -1, :]

            finished = torch.zeros(generated.size(0), dtype=torch.bool, device=generated.device)

            for _ in range(max_new_tokens):
                if generated.size(1) >= max_ctx:
                    break

                if not do_sample or temperature <= 0.0:
                    next_token = next_logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = next_logits.float() / temperature
                    if top_k is not None and 0 < top_k < scaled.size(-1):
                        v, _ = torch.topk(scaled, top_k)
                        scaled = scaled.masked_fill(scaled < v[:, -1:], float("-inf"))
                    if top_p is not None and 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
                        probs = F.softmax(sorted_logits, dim=-1)
                        cum_probs = torch.cumsum(probs, dim=-1)
                        remove_mask = cum_probs > top_p
                        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                        remove_mask[..., 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_indices, sorted_logits)
                    probs = F.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                if eos_token_id is not None:
                    next_token = torch.where(
                        finished.unsqueeze(-1),
                        torch.full_like(next_token, eos_token_id),
                        next_token,
                    )
                    finished = finished | (next_token.squeeze(-1) == eos_token_id)

                generated = torch.cat([generated, next_token], dim=1)
                if eos_token_id is not None and finished.all():
                    break
                if generated.size(1) >= max_ctx:
                    break

                out = self.forward(next_token, kv_caches=kv_caches)
                kv_caches = out["kv_caches"]
                next_logits = out["logits"][:, -1, :]

            return generated
        finally:
            if was_training:
                self.train()

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)
        return path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple["GPTModel", dict[str, Any]]:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        config = ModelConfig(**payload["config"])
        model = cls(config)
        model.load_state_dict(payload["state_dict"])
        return model, payload.get("extra", {})


class RewardModel(nn.Module):
    """Scalar Reward Model r_phi(x, y) initialized from a pretrained/SFT GPT backbone.

    Scores each sequence using the hidden state at the final non-padding token,
    following InstructGPT (Ouyang et al., 2022).
    """

    def __init__(self, backbone: GPTModel) -> None:
        super().__init__()
        self.backbone = backbone
        self.reward_head = nn.Linear(backbone.config.d_model, 1, bias=False)
        nn.init.normal_(self.reward_head.weight, mean=0.0, std=0.01)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden, _ = self.backbone.forward_hidden(input_ids, attention_mask=attention_mask)
        if attention_mask is None:
            last_idx = torch.full((input_ids.size(0),), input_ids.size(1) - 1, device=input_ids.device, dtype=torch.long)
        else:
            last_idx = attention_mask.long().sum(dim=1).clamp(min=1) - 1
        batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
        last_hidden = hidden[batch_indices, last_idx]  # (B, D)
        return self.reward_head(last_hidden).squeeze(-1)  # (B,)


class ActorCriticModel(nn.Module):
    """Policy (Actor) + Token-Level Value Head (Critic) for PPO RLHF."""

    def __init__(self, policy: GPTModel) -> None:
        super().__init__()
        self.policy = policy
        self.value_head = nn.Linear(policy.config.d_model, 1)
        nn.init.zeros_(self.value_head.bias)
        nn.init.normal_(self.value_head.weight, mean=0.0, std=0.01)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [B, T, V], values [B, T])."""
        hidden, _ = self.policy.forward_hidden(input_ids, attention_mask=attention_mask)
        logits = self.policy.lm_head(hidden)
        values = self.value_head(hidden).squeeze(-1)
        return logits, values
