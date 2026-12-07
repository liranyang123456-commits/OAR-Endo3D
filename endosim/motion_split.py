"""Pixel-wise motion split in front of cross-frame attention.

Each patch is classified as stationary support, deforming tissue, or
instrument. The class probabilities are a learned disentanglement of
image motion: instrument probability is removed from the tokens that
enter the camera pathway, while stationary and deforming tissue stay.
Pseudo-height, the non-metric surface cue, is an input to this classifier.
The final linear layer is biased so the instrument class starts near zero
and the backbone is unchanged until training.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MotionSplit(nn.Module):
    def __init__(self, dim: int = 1024, patch: int = 14):
        super().__init__()
        self.patch = patch
        self.mlp = nn.Sequential(
            nn.Linear(dim + 1, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 3),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, 0.0)
        with torch.no_grad():
            self.mlp[-1].bias.copy_(torch.tensor([4.0, 4.0, -4.0]))
        self.last_logits = None

    def _height_tokens(self, ph: torch.Tensor | None, n_patch: int, ref: torch.Tensor) -> torch.Tensor:
        if ph is None:
            return ref.new_zeros(ref.shape[0], n_patch, 1)
        if ph.dim() == 4:
            b, s, _, _ = ph.shape
            x = ph.reshape(b * s, 1, ph.shape[-2], ph.shape[-1])
        elif ph.dim() == 3:
            x = ph[:, None]
        else:
            raise ValueError(f"pseudo-height rank {ph.dim()} is not supported")
        pooled = F.avg_pool2d(x.float(), self.patch, self.patch)
        tok = pooled.flatten(2).transpose(1, 2)
        if tok.shape[1] != n_patch:
            raise RuntimeError(
                f"pseudo-height patches {tuple(tok.shape)} != {n_patch} patch tokens"
            )
        return tok.to(dtype=ref.dtype)

    def forward(self, tokens: torch.Tensor, patch_start: int, ph: torch.Tensor | None) -> torch.Tensor:
        if patch_start <= 0 or patch_start >= tokens.shape[1]:
            self.last_logits = None
            return tokens
        patch = tokens[:, patch_start:]
        height = self._height_tokens(ph, patch.shape[1], patch)
        logits = self.mlp(torch.cat([patch, height], dim=-1))
        prob = torch.softmax(logits.float(), dim=-1).to(dtype=patch.dtype)
        keep = 1.0 - prob[..., 2:3]
        self.last_logits = logits
        out = tokens.clone()
        out[:, patch_start:] = patch * keep
        return out
