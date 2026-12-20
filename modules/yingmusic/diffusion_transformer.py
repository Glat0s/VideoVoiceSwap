"""YingMusic-SVC Diffusion Transformer (DiT) with style_r, fused RMSNorm, FlashAttention, & CUDA-Graph cache."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils import weight_norm

from modules.commons import sequence_mask
from modules.wavenet import WN


def find_multiple(n: int, k: int) -> int:
    return n if n % k == 0 else n + k - (n % k)


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaptiveLayerNorm(nn.Module):
    def __init__(self, d_model: int, norm: nn.Module) -> None:
        super().__init__()
        self.project_layer = nn.Linear(d_model, 2 * d_model)
        self.norm = norm
        self.d_model = d_model
        self.eps = getattr(norm, "eps", 1e-5)

    def forward(self, x: Tensor, embedding: Optional[Tensor] = None) -> Tensor:
        if embedding is None:
            return self.norm(x)
        weight, bias = torch.split(
            self.project_layer(embedding),
            split_size_or_sections=self.d_model,
            dim=-1,
        )
        return weight * self.norm(x) + bias


@dataclass
class ModelArgs:
    block_size: int = 2048
    vocab_size: int = 32000
    n_layer: int = 32
    n_head: int = 32
    dim: int = 4096
    intermediate_size: Optional[int] = None
    n_local_heads: int = -1
    head_dim: int = 64
    rope_base: float = 10000
    norm_eps: float = 1e-5
    has_cross_attention: bool = False
    context_dim: int = 0
    uvit_skip_connection: bool = False
    time_as_token: bool = False

    def __post_init__(self) -> None:
        if self.n_local_heads == -1:
            self.n_local_heads = self.n_head
        if self.intermediate_size is None:
            hidden_dim = 4 * self.dim
            n_hidden = int(2 * hidden_dim / 3)
            self.intermediate_size = find_multiple(n_hidden, 256)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        out = x.float() * torch.rsqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


def precompute_freqs_cis(
    seq_len: int, n_elem: int, base: float = 10000, dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem))
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1).to(dtype=dtype)


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    freqs_cis = freqs_cis.view(1, xshaped.size(1), 1, xshaped.size(3), 2)
    x_out2 = torch.stack(
        [
            xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
            xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
        ],
        -1,
    )
    return x_out2.flatten(3).type_as(x)


class Attention(nn.Module):
    def __init__(self, config: ModelArgs, is_cross_attention: bool = False) -> None:
        super().__init__()
        assert config.dim % config.n_head == 0
        total_head_dim = (config.n_head + 2 * config.n_local_heads) * config.head_dim
        if is_cross_attention:
            self.wq = nn.Linear(config.dim, config.n_head * config.head_dim, bias=False)
            self.wkv = nn.Linear(config.context_dim, 2 * config.n_local_heads * config.head_dim, bias=False)
        else:
            self.wqkv = nn.Linear(config.dim, total_head_dim, bias=False)
        self.wo = nn.Linear(config.head_dim * config.n_head, config.dim, bias=False)
        self.kv_cache = None
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.n_local_heads = config.n_local_heads
        self.dim = config.dim

    def forward(
        self,
        x: Tensor,
        freqs_cis: Tensor,
        mask: Optional[Tensor],
        input_pos: Optional[Tensor] = None,
        context: Optional[Tensor] = None,
        context_freqs_cis: Optional[Tensor] = None,
    ) -> Tensor:
        bsz, seqlen, _ = x.shape
        kv_size = self.n_local_heads * self.head_dim
        if context is None:
            q, k, v = self.wqkv(x).split([kv_size, kv_size, kv_size], dim=-1)
            context_seqlen = seqlen
        else:
            q = self.wq(x)
            k, v = self.wkv(context).split([kv_size, kv_size], dim=-1)
            context_seqlen = context.shape[1]

        q = q.view(bsz, seqlen, self.n_head, self.head_dim)
        k = k.view(bsz, context_seqlen, self.n_local_heads, self.head_dim)
        v = v.view(bsz, context_seqlen, self.n_local_heads, self.head_dim)

        q = apply_rotary_emb(q, freqs_cis)
        k = apply_rotary_emb(k, context_freqs_cis if context_freqs_cis is not None else freqs_cis)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if self.n_head != self.n_local_heads:
            rep = self.n_head // self.n_local_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, self.head_dim * self.n_head)
        return self.wo(y)


class FeedForward(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        assert config.intermediate_size is not None
        self.w1 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w3 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelArgs, use_skip: bool = False) -> None:
        super().__init__()
        self.attention = Attention(config)
        self.feed_forward = FeedForward(config)
        self.ffn_norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))
        self.attention_norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))
        self.has_cross_attention = config.has_cross_attention
        if config.has_cross_attention:
            self.cross_attention = Attention(config, is_cross_attention=True)
            self.cross_attention_norm = AdaptiveLayerNorm(
                config.dim, RMSNorm(config.dim, eps=config.norm_eps)
            )
        self.uvit_skip_connection = bool(config.uvit_skip_connection)
        self.time_as_token = config.time_as_token
        if self.uvit_skip_connection and use_skip:
            self.skip_in_linear = nn.Linear(config.dim * 2, config.dim)

    def forward(
        self,
        x: Tensor,
        c: Optional[Tensor],
        input_pos: Optional[Tensor],
        freqs_cis: Tensor,
        mask: Optional[Tensor],
        skip_in_x: Optional[Tensor] = None,
    ) -> Tensor:
        c = None if self.time_as_token else c
        if self.uvit_skip_connection and skip_in_x is not None:
            x = self.skip_in_linear(torch.cat([x, skip_in_x], dim=-1))
        h = x + self.attention(self.attention_norm(x, c), freqs_cis, mask, input_pos)
        return h + self.feed_forward(self.ffn_norm(h, c))


class Transformer(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [TransformerBlock(config, use_skip=(i > config.n_layer // 2)) for i in range(config.n_layer)]
        )
        self.norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))
        self.freqs_cis: Optional[Tensor] = None
        self.causal_mask: Optional[Tensor] = None
        self.max_batch_size = -1
        self.max_seq_length = -1

    def setup_caches(self, max_batch_size: int, max_seq_length: int, use_kv_cache: bool = False) -> None:
        if self.max_seq_length >= max_seq_length and self.max_batch_size >= max_batch_size:
            return
        max_seq_length = find_multiple(max_seq_length, 8)
        self.max_seq_length = max_seq_length
        self.max_batch_size = max_batch_size
        dtype = self.norm.project_layer.weight.dtype
        device = self.norm.project_layer.weight.device
        self.freqs_cis = precompute_freqs_cis(
            self.config.block_size, self.config.head_dim, self.config.rope_base, dtype
        ).to(device)
        self.causal_mask = torch.tril(
            torch.ones(self.max_seq_length, self.max_seq_length, dtype=torch.bool, device=device)
        )
        self.use_kv_cache = use_kv_cache
        self.uvit_skip_connection = self.config.uvit_skip_connection
        if self.uvit_skip_connection:
            self.layers_emit_skip = [i for i in range(self.config.n_layer) if i < self.config.n_layer // 2]
            self.layers_receive_skip = [i for i in range(self.config.n_layer) if i > self.config.n_layer // 2]
        else:
            self.layers_emit_skip = []
            self.layers_receive_skip = []

    def forward(
        self,
        x: Tensor,
        c: Optional[Tensor],
        input_pos: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        is_causal: bool = False,
    ) -> Tensor:
        assert self.freqs_cis is not None, "Caches must be initialized first"
        if mask is None and is_causal and self.causal_mask is not None:
            seqlen = x.size(1)
            mask = self.causal_mask[None, None, :seqlen, :seqlen]
        freqs_cis = self.freqs_cis[: x.size(1)] if input_pos is None else self.freqs_cis[input_pos]
        skip_in_x_list: list[Tensor] = []
        for i, layer in enumerate(self.layers):
            skip_in_x = (
                skip_in_x_list.pop(-1)
                if (self.uvit_skip_connection and i in self.layers_receive_skip)
                else None
            )
            x = layer(x, c, input_pos, freqs_cis, mask, skip_in_x)
            if self.uvit_skip_connection and i in self.layers_emit_skip:
                skip_in_x_list.append(x)
        return self.norm(x, c)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.max_period = 10000
        self.scale = 1000
        half = frequency_embedding_size // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        )
        self.register_buffer("freqs", freqs)

    def forward(self, t: Tensor) -> Tensor:
        args = self.scale * t[:, None].float() * self.freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(embedding)


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = weight_norm(
            nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class DiT(nn.Module):
    """YingMusic-SVC DiT with time-varying style_r conditioning & CUDA-Graph cached path."""

    def __init__(self, args) -> None:
        super().__init__()
        self.time_as_token = getattr(args.DiT, "time_as_token", False)
        self.style_as_token = getattr(args.DiT, "style_as_token", False)
        self.uvit_skip_connection = getattr(args.DiT, "uvit_skip_connection", False)
        model_args = ModelArgs(
            block_size=16384,
            n_layer=args.DiT.depth,
            n_head=args.DiT.num_heads,
            dim=args.DiT.hidden_dim,
            head_dim=args.DiT.hidden_dim // args.DiT.num_heads,
            vocab_size=1024,
            uvit_skip_connection=self.uvit_skip_connection,
            time_as_token=self.time_as_token,
        )
        self.transformer = Transformer(model_args)
        self.in_channels = args.DiT.in_channels
        self.out_channels = args.DiT.in_channels
        self.num_heads = args.DiT.num_heads
        self.content_type = args.DiT.content_type
        self.content_codebook_size = args.DiT.content_codebook_size
        self.content_dim = args.DiT.content_dim
        self.cond_projection = nn.Linear(args.DiT.content_dim, args.DiT.hidden_dim, bias=True)
        self.is_causal = args.DiT.is_causal
        self.t_embedder = TimestepEmbedder(args.DiT.hidden_dim)
        self.register_buffer("input_pos", torch.arange(16384))
        self.final_layer_type = args.DiT.final_layer_type
        if self.final_layer_type == "wavenet":
            self.t_embedder2 = TimestepEmbedder(args.wavenet.hidden_dim)
            self.conv1 = nn.Linear(args.DiT.hidden_dim, args.wavenet.hidden_dim)
            self.conv2 = nn.Conv1d(args.wavenet.hidden_dim, args.DiT.in_channels, 1)
            self.wavenet = WN(
                hidden_channels=args.wavenet.hidden_dim,
                kernel_size=args.wavenet.kernel_size,
                dilation_rate=args.wavenet.dilation_rate,
                n_layers=args.wavenet.num_layers,
                gin_channels=args.wavenet.hidden_dim,
                p_dropout=args.wavenet.p_dropout,
                causal=False,
            )
            self.final_layer = FinalLayer(args.wavenet.hidden_dim, 1, args.wavenet.hidden_dim)
            self.res_projection = nn.Linear(args.DiT.hidden_dim, args.wavenet.hidden_dim)
        else:
            self.final_mlp = nn.Sequential(
                nn.Linear(args.DiT.hidden_dim, args.DiT.hidden_dim),
                nn.SiLU(),
                nn.Linear(args.DiT.hidden_dim, args.DiT.in_channels),
            )
        self.transformer_style_condition = args.DiT.style_condition
        self.class_dropout_prob = args.DiT.class_dropout_prob
        self.long_skip_connection = args.DiT.long_skip_connection
        if self.long_skip_connection:
            self.skip_linear = nn.Linear(args.DiT.hidden_dim + args.DiT.in_channels, args.DiT.hidden_dim)
        self.cond_x_merge_linear = nn.Linear(
            args.DiT.hidden_dim
            + args.DiT.in_channels * 2
            + args.style_encoder.dim * self.transformer_style_condition * (not self.style_as_token),
            args.DiT.hidden_dim,
        )
        if self.style_as_token:
            self.style_in = nn.Linear(args.style_encoder.dim, args.DiT.hidden_dim)

    def setup_caches(self, max_batch_size: int, max_seq_length: int) -> None:
        self.transformer.setup_caches(max_batch_size, max_seq_length, use_kv_cache=False)

    def strip_weight_norm(self) -> None:
        for sub in self.modules():
            try:
                torch.nn.utils.remove_weight_norm(sub)
            except ValueError:
                pass

    def prepare_static_cache(self, prompt_x, x_lens, style, cond, style_r=None):
        B, _, T = prompt_x.size()
        cond_proj = self.cond_projection(cond)
        prompt_t = prompt_x.transpose(1, 2)
        static_parts = [prompt_t, cond_proj]
        if self.transformer_style_condition and not self.style_as_token:
            style_seq = style[:, None, :].expand(B, T, -1)
            if style_r is not None:
                style_seq = style_seq + style_r
            static_parts.append(style_seq)
        static_cat = torch.cat(static_parts, dim=-1)
        merge_w = self.cond_x_merge_linear.weight
        merge_b = self.cond_x_merge_linear.bias
        static_merge = F.linear(static_cat, merge_w[:, self.in_channels :], merge_b)
        style_tok = self.style_in(style).unsqueeze(1) if self.style_as_token else None
        total_len = T + int(self.style_as_token) + int(self.time_as_token)
        x_mask = (
            sequence_mask(x_lens + self.style_as_token + self.time_as_token, max_length=total_len)
            .to(prompt_x.device)
            .unsqueeze(1)
        )
        all_full_len = (not self.is_causal) and bool(
            torch.all((x_lens + self.style_as_token + self.time_as_token) == total_len)
        )
        x_mask_expanded = (
            None
            if (self.is_causal or all_full_len)
            else x_mask[:, None, :].repeat(1, 1, total_len, 1)
        )
        return {
            "static_merge": static_merge,
            "style_tok": style_tok,
            "x_mask": x_mask,
            "x_mask_expanded": x_mask_expanded,
        }

    def forward_cached(self, x: Tensor, t: Tensor, cache: dict) -> Tensor:
        t1 = self.t_embedder(t)
        x_t = x.transpose(1, 2)
        x_merge_w = self.cond_x_merge_linear.weight[:, : self.in_channels]
        x_in = F.linear(x_t, x_merge_w, None) + cache["static_merge"]
        if self.style_as_token:
            x_in = torch.cat([cache["style_tok"], x_in], dim=1)
        if self.time_as_token:
            x_in = torch.cat([t1.unsqueeze(1), x_in], dim=1)
        x_res = self.transformer(
            x_in,
            None if self.time_as_token else t1.unsqueeze(1),
            None,
            cache["x_mask_expanded"],
            is_causal=self.is_causal,
        )
        if self.time_as_token:
            x_res = x_res[:, 1:]
        if self.style_as_token:
            x_res = x_res[:, 1:]
        if self.long_skip_connection:
            x_res = self.skip_linear(torch.cat([x_res, x_t], dim=-1))
        if self.final_layer_type == "wavenet":
            h = self.conv1(x_res).transpose(1, 2)
            t2 = self.t_embedder2(t)
            h = self.wavenet(h, cache["x_mask"], g=t2.unsqueeze(2)).transpose(
                1, 2
            ) + self.res_projection(x_res)
            h = self.final_layer(h, t1).transpose(1, 2)
            return self.conv2(h)
        return self.final_mlp(x_res).transpose(1, 2)

    def forward(self, x, prompt_x, x_lens, t, style, cond, mask_content=False, style_r=None):
        cache = self.prepare_static_cache(prompt_x, x_lens, style, cond, style_r=style_r)
        return self.forward_cached(x, t, cache)
