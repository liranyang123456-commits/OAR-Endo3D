"""Support gate in front of VGGT cross-frame attention.

Each patch token gets a scalar in (0, 1). Instrument patches are trained
toward 0 and the other scene patches toward 1, so instrument appearance
does not enter the camera token. The last linear layer starts at a large
positive bias, so the gate begins near 1 and the pretrained model is
unchanged until training moves it.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SupportGate(nn.Module):
    def __init__(self, dim: int = 1024):
        super().__init__()
        self.score = nn.Linear(dim, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.constant_(self.score.bias, 4.0)
        self.last_gate = None

    def forward(self, tokens: torch.Tensor, patch_start: int) -> torch.Tensor:
        """tokens: (B*S, P, C). Special tokens before patch_start are kept."""
        if patch_start <= 0 or patch_start >= tokens.shape[1]:
            self.last_gate = None
            return tokens
        patch = tokens[:, patch_start:]
        gate = torch.sigmoid(self.score(patch))
        self.last_gate = gate
        out = tokens.clone()
        out[:, patch_start:] = patch * gate
        return out
