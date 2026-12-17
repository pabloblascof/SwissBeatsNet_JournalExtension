"""Reference plugin: the anchor's masked reconstruction, nothing else.

It reproduces ``objective: none`` through the plugin path, so a plugin arm's
control can run through exactly the same code (and tests can exercise the
hook). It also counts optimiser steps to prove ``after_optimizer_step`` fires.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.objectives.masking import anchor_masked_forward
from src.objectives.plugins import ObjectivePlugin


class ReconstructionOnly(ObjectivePlugin):
    """``loss = anchor masked-patch MSE`` (identical to ``objective: none``)."""

    def __init__(self, cfg: Any, arch: dict, encoder: nn.Module) -> None:
        super().__init__(cfg, arch, encoder)
        self.register_buffer("optimizer_steps", torch.zeros((), dtype=torch.long))

    def step(self, encoder, x, beta, generator, *, rows=None, targets=None, progress=0.0):
        out = anchor_masked_forward(encoder, x, self.mask_ratio)
        loss = out["loss"]
        return loss, {"recon": float(loss.detach()), "align": 0.0}

    def after_optimizer_step(self, encoder, *, step, progress):
        self.optimizer_steps += 1

    @torch.no_grad()
    def diagnostics(self, encoder, x):
        return {"optimizer_steps": int(self.optimizer_steps)}
