"""Llama decoder with externally loaded weights and an explicit KV cache."""

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from .cache import KVPool, Sequence


@dataclass(frozen=True)
class LlamaConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float = 10_000
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        dimensions = (
            self.vocab_size, self.hidden_size, self.intermediate_size, self.num_hidden_layers,
            self.num_key_value_heads, self.max_position_embeddings, self.num_attention_heads,
        )
        if min(dimensions) < 1:
            raise ValueError("model dimensions must be positive")
        if (
            self.hidden_size % self.num_attention_heads
            or self.num_attention_heads % self.num_key_value_heads
            or self.head_dim % 2
            or not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0
            or not math.isfinite(self.rope_theta) or self.rope_theta <= 0
        ):
            raise ValueError("unsupported head dimensions or normalization parameters")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def cache_shape(self) -> tuple[int, int, int]:
        return self.num_hidden_layers, self.num_key_value_heads, self.head_dim

    @classmethod
    def from_path(cls, path: Path) -> "LlamaConfig":
        data = json.loads(path.read_text())
        if (
            data.get("model_type") != "llama" or data.get("hidden_act", "silu") != "silu"
            or data.get("attention_bias") or data.get("mlp_bias") or data.get("rope_scaling")
            or data.get("rope_interleaved") or data.get("pretraining_tp", 1) != 1
        ):
            raise ValueError("only unscaled, bias-free Llama with SwiGLU is supported")
        config = cls(**{field.name: data[field.name] for field in fields(cls) if field.name in data})
        if data.get("head_dim", config.head_dim) != config.head_dim:
            raise ValueError("explicit head dimension does not match supported geometry")
        return config

    def expected_weights(self) -> dict[str, tuple[int, ...]]:
        h, kv, inner = self.hidden_size, self.num_key_value_heads * self.head_dim, self.intermediate_size
        shapes = {"model.embed_tokens.weight": (self.vocab_size, h), "model.norm.weight": (h,)}
        if not self.tie_word_embeddings:
            shapes["lm_head.weight"] = (self.vocab_size, h)
        layer = {
            "input_layernorm": (h,), "post_attention_layernorm": (h,),
            "self_attn.q_proj": (h, h), "self_attn.k_proj": (kv, h),
            "self_attn.v_proj": (kv, h), "self_attn.o_proj": (h, h),
            "mlp.gate_proj": (inner, h), "mlp.up_proj": (inner, h), "mlp.down_proj": (h, inner),
        }
        for i in range(self.num_hidden_layers):
            shapes.update({f"model.layers.{i}.{name}.weight": shape for name, shape in layer.items()})
        return shapes


class Llama:
    def __init__(self, config: LlamaConfig, weights: dict[str, torch.Tensor],
                 *, device: str = "cpu", dtype: torch.dtype = torch.float32, norm=None) -> None:
        self.config = config
        self.device, self.dtype = torch.device(device), dtype
        self.weights = {}
        for name, shape in config.expected_weights().items():
            if name not in weights or tuple(weights[name].shape) != shape:
                raise ValueError(f"missing or wrong shape for {name}; expected {shape}")
            self.weights[name] = weights[name].detach().to(device=self.device, dtype=dtype)
        self.norm = norm or rms_norm
        frequencies = config.rope_theta ** (
            -torch.arange(0, config.head_dim, 2, device=self.device, dtype=torch.float32)
            / config.head_dim
        )
        angles = torch.outer(
            torch.arange(config.max_position_embeddings, device=self.device, dtype=torch.float32),
            frequencies,
        )
        angles = torch.cat((angles, angles), dim=-1)
        self.cos, self.sin = angles.cos().to(dtype), angles.sin().to(dtype)

    @classmethod
    def load(cls, path: Path, **options) -> "Llama":
        config = LlamaConfig.from_path(path / "config.json")
        return cls(config, load_file(path / "model.safetensors"), **options)

    def pool(self, page_tokens: int, max_pages: int) -> KVPool:
        return KVPool(page_tokens, max_pages, self.config.cache_shape, device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def logits(self, tokens: list[int], cache: Sequence, *, last_only: bool = False) -> torch.Tensor:
        cfg, w = self.config, self.weights
        n = len(tokens)
        if not n or cache.length + n > cfg.max_position_embeddings:
            raise ValueError("input is empty or exceeds the model context")
        if any(not 0 <= token < cfg.vocab_size for token in tokens):
            raise ValueError("input token is outside the vocabulary")
        if cache.pool.shape[:3] != (cfg.num_hidden_layers, 2, cfg.num_key_value_heads) or (
            cache.pool.shape[-1] != cfg.head_dim or cache.pool.dtype != self.dtype
            or cache.pool.device != self.device
        ):
            raise ValueError("KV cache does not match the model")
        with cache.reserve(n) as start:
            end = start + n
            embed = w["model.embed_tokens.weight"]
            x = F.embedding(torch.tensor(tokens, device=self.device), embed)
            cos, sin = self.cos[start:end], self.sin[start:end]
            positions = torch.arange(end, device=self.device)
            allowed = positions[None, :] <= positions[start:, None]
            groups = cfg.num_attention_heads // cfg.num_key_value_heads
            for layer in range(cfg.num_hidden_layers):
                prefix = f"model.layers.{layer}."

                def weight(name: str, layer_prefix: str = prefix) -> torch.Tensor:
                    return w[f"{layer_prefix}{name}.weight"]

                h = self.norm(x, weight("input_layernorm"), cfg.rms_norm_eps)
                q = F.linear(h, weight("self_attn.q_proj")).view(n, -1, cfg.head_dim).transpose(0, 1)
                k = F.linear(h, weight("self_attn.k_proj")).view(n, -1, cfg.head_dim).transpose(0, 1)
                v = F.linear(h, weight("self_attn.v_proj")).view(n, -1, cfg.head_dim).transpose(0, 1)
                q, k = rotary(q, cos, sin), rotary(k, cos, sin)
                k, v = cache.put(layer, start, k, v)
                attn = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(groups, dim=0), v.repeat_interleave(groups, dim=0),
                    attn_mask=allowed,
                )
                x = x + F.linear(attn.transpose(0, 1).reshape(n, -1), weight("self_attn.o_proj"))
                h = self.norm(x, weight("post_attention_layernorm"), cfg.rms_norm_eps)
                gated = F.silu(F.linear(h, weight("mlp.gate_proj"))) * F.linear(h, weight("mlp.up_proj"))
                x = x + F.linear(gated, weight("mlp.down_proj"))
            output = self.norm(x[-1:] if last_only else x, w["model.norm.weight"], cfg.rms_norm_eps)
            return F.linear(output, embed if cfg.tie_word_embeddings else w["lm_head.weight"])


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w


def rotary(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = value.chunk(2, dim=-1)
    return value * cos + torch.cat((-b, a), dim=-1) * sin
