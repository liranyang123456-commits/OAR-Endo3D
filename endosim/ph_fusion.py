"""Pseudo-height residual on VGGT patch tokens.

The pretrained RGB patch embedding is left unchanged. A small stride-14
convolution reads the gradient pseudo-height map and adds a residual to the
patch tokens. The last convolution is zero-initialized, so a new module
reproduces the backbone until it is trained.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PseudoHeightTokenFusion(nn.Module):
    def __init__(self, dim: int = 1024, patch: int = 14):
        super().__init__()
        self.patch = patch
        self.enc = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, dim, kernel_size=patch, stride=patch),
        )
        nn.init.zeros_(self.enc[-1].weight)
        nn.init.zeros_(self.enc[-1].bias)

    def forward(self, patch_tokens: torch.Tensor, ph: torch.Tensor) -> torch.Tensor:
        """patch_tokens: (B*S, P, C). ph: (B, S, H, W) or (B*S, H, W)."""
        if ph.dim() == 4:
            b, s, h, w = ph.shape
            x = ph.reshape(b * s, 1, h, w)
        elif ph.dim() == 3:
            x = ph[:, None]
        else:
            raise ValueError(f"pseudo-height rank {ph.dim()} is not supported")
        tok = self.enc(x.to(dtype=self.enc[0].weight.dtype))
        tok = tok.flatten(2).transpose(1, 2).to(dtype=patch_tokens.dtype)
        if tok.shape[1] != patch_tokens.shape[1]:
            raise RuntimeError(
                f"pseudo-height tokens {tuple(tok.shape)} do not match "
                f"patch tokens {tuple(patch_tokens.shape)}"
            )
        return patch_tokens + tok
