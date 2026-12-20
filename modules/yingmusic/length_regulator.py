"""YingMusic-SVC F0-aware InterpolateRegulator with dynamic style residual adaptor."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from modules.commons import sequence_mask

f0_max = 1100.0
f0_min = 50.0
f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)


def f0_to_coarse(f0: torch.Tensor, f0_bin: int) -> torch.Tensor:
    f0_mel = 1127.0 * (1.0 + f0 / 700.0).log()
    a = (f0_bin - 2) / (f0_mel_max - f0_mel_min)
    b = f0_mel_min * a - 1.0
    f0_mel = torch.where(f0_mel > 0, f0_mel * a - b, f0_mel)
    f0_coarse = torch.round(f0_mel).long()
    f0_coarse = f0_coarse * (f0_coarse > 0)
    f0_coarse = f0_coarse + ((f0_coarse < 1) * 1)
    f0_coarse = f0_coarse * (f0_coarse < f0_bin)
    f0_coarse = f0_coarse + ((f0_coarse >= f0_bin) * (f0_bin - 1))
    return f0_coarse


class InterpolateRegulator(nn.Module):
    """YingMusic-SVC length regulator with F0-aware time-varying style residual."""

    def __init__(
        self,
        channels: int,
        sampling_ratios: tuple[int, ...] | list[int],
        is_discrete: bool = False,
        in_channels: int | None = None,
        vector_quantize: bool = False,
        codebook_size: int = 1024,
        out_channels: int | None = None,
        groups: int = 1,
        n_codebooks: int = 1,
        quantizer_dropout: float = 0.0,
        f0_condition: bool = False,
        n_f0_bins: int = 512,
        use_style_residual: bool = False,
        style_dim: int = 192,
        residual_alpha: float = 0.2,
        detach_style_scale: bool = True,
    ) -> None:
        super().__init__()
        self.sampling_ratios = sampling_ratios
        out_channels = out_channels or channels
        layers: list[nn.Module] = []
        if len(sampling_ratios) > 0:
            self.interpolate = True
            for _ in sampling_ratios:
                layers.extend(
                    [
                        nn.Conv1d(channels, channels, 3, 1, 1),
                        nn.GroupNorm(groups, channels),
                        nn.Mish(),
                    ]
                )
        else:
            self.interpolate = False
        layers.append(nn.Conv1d(channels, out_channels, 1, 1))
        self.model = nn.Sequential(*layers)
        self.is_discrete = is_discrete
        if self.is_discrete:
            self.embedding = nn.Embedding(codebook_size, channels)

        self.n_codebooks = n_codebooks
        if n_codebooks > 1:
            self.extra_codebooks = nn.ModuleList(
                [nn.Embedding(codebook_size, channels) for _ in range(n_codebooks - 1)]
            )
            self.extra_codebook_mask_tokens = nn.ParameterList(
                [nn.Parameter(torch.zeros(1, channels)) for _ in range(n_codebooks - 1)]
            )
        self.quantizer_dropout = quantizer_dropout
        self.n_f0_bins = n_f0_bins

        if f0_condition:
            self.f0_embedding = nn.Embedding(n_f0_bins, channels)
            self.f0_condition = True
            self.f0_bins = torch.arange(2, 1024, 1024 // n_f0_bins)
            self.register_buffer("f0_mask", torch.zeros(1, channels))
        else:
            self.f0_condition = False

        if not is_discrete:
            assert in_channels is not None
            self.content_in_proj = nn.Linear(in_channels, channels)
            if vector_quantize:
                from dac.nn.quantize import VectorQuantize

                self.vq = VectorQuantize(channels, codebook_size, 8)

        self.use_style_residual = use_style_residual
        self.style_dim = style_dim
        self.detach_style_scale = detach_style_scale
        self.register_buffer("residual_alpha", torch.tensor(residual_alpha, dtype=torch.float32))
        if self.use_style_residual:
            self.f0_to_style_proj = nn.Linear(channels, style_dim)
            self.f02style_mlp = nn.Sequential(
                nn.Linear(style_dim * 2, style_dim),
                nn.Mish(),
                nn.Linear(style_dim, style_dim),
            )
        self.latest_style_residual = None

    @staticmethod
    def _rms(x: torch.Tensor, dim: int = -1, keepdim: bool = True, eps: float = 1e-6) -> torch.Tensor:
        return torch.sqrt((x.pow(2).mean(dim=dim, keepdim=keepdim)).clamp_min(eps))

    def forward(
        self,
        x: torch.Tensor,
        ylens: torch.Tensor | None = None,
        n_quantizers: int | None = None,
        f0: torch.Tensor | None = None,
        style: torch.Tensor | None = None,
        return_style_residual: bool = False,
    ):
        n_q = torch.ones((x.shape[0],), device=x.device) * (
            self.n_codebooks if n_quantizers is None else n_quantizers
        )
        if self.is_discrete:
            if self.n_codebooks > 1:
                x_emb = self.embedding(x[:, 0])
                for i, emb in enumerate(self.extra_codebooks):
                    x_emb = x_emb + (n_q > i + 1)[..., None, None] * emb(x[:, i + 1])
                x = x_emb
            elif len(x.size()) == 2:
                x = self.embedding(x)
            else:
                x = self.embedding(x[:, 0])
        else:
            x = self.content_in_proj(x)

        assert ylens is not None
        mask = sequence_mask(ylens).unsqueeze(-1)
        if self.interpolate:
            x = F.interpolate(x.transpose(1, 2).contiguous(), size=int(ylens.max().item()), mode="nearest")
        else:
            x = x.transpose(1, 2).contiguous()
            mask = mask[:, : x.size(2), :]
            ylens = ylens.clamp(max=x.size(2)).long()

        f0_emb = None
        if self.f0_condition:
            if f0 is None:
                x = x + self.f0_mask.unsqueeze(-1)
            else:
                quantized_f0 = f0_to_coarse(f0, self.n_f0_bins).clamp(0, self.n_f0_bins - 1).long()
                f0_emb = self.f0_embedding(quantized_f0)
                f0_emb = F.interpolate(
                    f0_emb.transpose(1, 2).contiguous(), size=int(ylens.max().item()), mode="nearest"
                )
                x = x + f0_emb

        style_residual = None
        self.latest_style_residual = None
        if self.use_style_residual and style is not None:
            B = style.size(0)
            T_out = x.size(2)
            mask_bt = sequence_mask(ylens).unsqueeze(-1).float()
            if mask_bt.size(1) != T_out:
                mask_bt = F.interpolate(
                    mask_bt.transpose(1, 2), size=T_out, mode="nearest"
                ).transpose(1, 2)
            if f0 is not None:
                voiced = (f0 > 0).float().unsqueeze(1)
                voiced = F.interpolate(voiced, size=T_out, mode="nearest").squeeze(1)
            else:
                voiced = torch.zeros(B, T_out, device=x.device, dtype=x.dtype)
            voiced = voiced.unsqueeze(-1)

            if f0_emb is not None:
                f0s = self.f0_to_style_proj(f0_emb.transpose(1, 2).contiguous())
            else:
                f0s = torch.zeros(B, T_out, self.style_dim, device=x.device, dtype=x.dtype)

            style_seq = style[:, None, :].expand(B, T_out, -1)
            res = torch.tanh(self.f02style_mlp(torch.cat([style_seq, f0s], dim=-1)))

            s_ref = self._rms(style, dim=-1, keepdim=True)
            if self.detach_style_scale:
                s_ref = s_ref.detach()
            res_rms_t = self._rms(res * mask_bt, dim=-1)
            valid_counts = mask_bt.sum(1, keepdim=True).clamp_min(1e-6)
            res_rms = res_rms_t.sum(1, keepdim=True) / valid_counts
            target = self.residual_alpha * s_ref[:, None, :]
            scale = (target / res_rms.clamp_min(1e-6)).clamp(max=1.0)
            res = res * scale * voiced * mask_bt
            style_residual = res
            self.latest_style_residual = style_residual

        out = self.model(x).transpose(1, 2).contiguous()
        if hasattr(self, "vq"):
            out_q, commitment_loss, codebook_loss, codes, _ = self.vq(out.transpose(1, 2))
            out_q = out_q.transpose(1, 2)
            if return_style_residual:
                return out_q * mask, ylens, codes, commitment_loss, codebook_loss, style_residual
            return out_q * mask, ylens, codes, commitment_loss, codebook_loss
        if return_style_residual:
            return out * mask, ylens, None, None, None, style_residual
        return out * mask, ylens, None, None, None
