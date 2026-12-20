"""Clean PyTorch 2.x SDPA / FlashAttention wrapper for BS-RoFormer."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import einsum
from torch import nn


class Attend(nn.Module):
    def __init__(
        self,
        dropout: float = 0.0,
        flash: bool = True,
        scale: float | None = None,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.dropout = dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.flash = flash

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if self.flash:
            if self.scale is not None:
                default_scale = q.shape[-1] ** -0.5
                q = q * (self.scale / default_scale)
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
            )

        scale = self.scale if self.scale is not None else q.shape[-1] ** -0.5
        sim = einsum(q, k, "b h i d, b h j d -> b h i j") * scale
        attn = self.attn_dropout(sim.softmax(dim=-1))
        return einsum(attn, v, "b h i j, b h j d -> b h i d")
