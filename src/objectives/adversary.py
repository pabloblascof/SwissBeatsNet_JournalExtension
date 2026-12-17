"""Gradient-reversal adversary for S4.2: the head, the schedule and the targets.

What
----
``GradientReversal`` (Ganin & Lempitsky 2015) is the identity forward and
``-lambda * grad`` backward, so a classifier trained *on* the pooled encoder
representation pushes the encoder *away* from anything that predicts its
target. ``AdversaryHead`` is a two-layer MLP (``768 -> 256 -> n_classes``) on
``pooled_representation(tokens)``: the mean over leads and over the visible
tokens the encoder emitted (in ``per_lead`` mode that is the mean over the
twelve independent lead passes, in ``joint`` mode over the one joint pass;
the ``[B, 12, T, D]`` layout of ``encode_per_lead_tokens`` makes both the
same reduction). ``lambda_at`` gives the DANN schedule
``2 / (1 + exp(-10 p)) - 1`` over training progress ``p``, or a constant.

Three targets, one per S4.2 arm (ARCHITECTURE.md objective names):

``adv_synth``        the transformation id drawn by ``synth_acq.SynthAcq``.
                     Assigned by a coin flip, so it carries no cohort or class
                     information by construction: the contribution.
``adv_cohort``       the source id (0 CODE-15%, 1 PTB-XL, 2 SaMi-Trop, from the
                     metadata ``source`` column in cache row order). PTB-XL is
                     the entire negative class and SaMi-Trop is all positive,
                     so invariance to source is invariance to the label.
                     Negative control #1.
``adv_acquisition``  the joint (fs bucket, duration bucket) id from the header
                     ``fs`` and ``duration_s`` -- P4's buckets (``400``/``500``
                     x ``<8s``/``8-10s``/``>=10s``, six cells, four occupied in
                     the training corpora). It looks like it should work, and
                     it cannot: rate and duration split Brazil from Europe and
                     nothing else (project constraint 3). Negative control #2.

Why the loss is what it is
--------------------------
``total = recon + beta * align + adv_weight * CE(head(GRL(pooled)), target)``.
The head minimises the CE (its gradient is not reversed); the encoder sees the
reversed gradient scaled by ``lambda``, so the CE term rises for the encoder
exactly as much as it falls for the head. The DANN schedule starts ``lambda``
at 0 so the head learns to read the representation before the encoder is
asked to erase what it reads; ``adv_weight`` sets the size of the adversarial
term against the reconstruction.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ADV_OBJECTIVES: tuple[str, ...] = ("adv_synth", "adv_cohort", "adv_acquisition")
LAMBDA_SCHEDULES: tuple[str, ...] = ("dann", "constant")
DANN_GAMMA = 10.0

#: Source ids, in ARCHITECTURE.md's exact header strings.
SOURCE_CLASSES: tuple[str, ...] = ("CODE-15%", "PTB-XL", "SaMi-Trop")
SOURCE_ID = {s: i for i, s in enumerate(SOURCE_CLASSES)}

#: P4's buckets (src/compass/p4_probes.py::target_fs / target_duration).
FS_BUCKETS: tuple[int, ...] = (400, 500)
DURATION_BUCKETS: tuple[str, ...] = ("<8s", "8-10s", ">=10s")
ACQ_CLASSES: tuple[str, ...] = tuple(f"{fs}Hz_{d}" for fs in FS_BUCKETS for d in DURATION_BUCKETS)


# --------------------------------------------------------------------------
# Gradient reversal
# --------------------------------------------------------------------------


class GradientReversal(torch.autograd.Function):
    """Identity forward; ``-lambda * grad`` backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return -ctx.lam * grad, None


def grad_reverse(x: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    return GradientReversal.apply(x, lam)


# --------------------------------------------------------------------------
# Head and pooling
# --------------------------------------------------------------------------


class AdversaryHead(nn.Module):
    """``in_dim -> hidden -> ReLU -> n_classes`` on the pooled representation."""

    def __init__(self, n_classes: int, in_dim: int = 768, hidden: int = 256):
        super().__init__()
        if n_classes < 2:
            raise ValueError("an adversary needs at least two classes")
        self.n_classes = int(n_classes)
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, n_classes))

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.net(pooled)


def pooled_representation(tokens: torch.Tensor) -> torch.Tensor:
    """``[B, 12, T, D] -> [B, D]``: mean over leads and over the tokens the
    encoder emitted (visible patches + the two SEP tokens)."""
    if tokens.ndim != 4:
        raise ValueError(f"tokens must be [B, leads, T, D], got {tuple(tokens.shape)}")
    return tokens.mean(dim=(1, 2))


# --------------------------------------------------------------------------
# Schedule
# --------------------------------------------------------------------------


def dann_lambda(progress: float, gamma: float = DANN_GAMMA) -> float:
    """``2 / (1 + exp(-gamma p)) - 1``: 0 at ``p = 0``, ~1 at ``p = 1``."""
    p = min(max(float(progress), 0.0), 1.0)
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0


def lambda_at(schedule: str, progress: float, lam_max: float = 1.0, gamma: float = DANN_GAMMA) -> float:
    """``lambda`` for the GRL at training progress ``p in [0, 1]``."""
    if schedule == "dann":
        return lam_max * dann_lambda(progress, gamma)
    if schedule == "constant":
        return float(lam_max)
    raise ValueError(f"adv_lambda_schedule must be one of {LAMBDA_SCHEDULES}, got {schedule!r}")


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------


def adversary_loss(
    head: AdversaryHead, pooled: torch.Tensor, targets: torch.Tensor, lam: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(cross-entropy, batch accuracy (detached), logits)`` with the GRL in front of the head.

    Runs in float32 regardless of an enclosing autocast: a 256-wide MLP costs
    nothing and the reversed gradient is the whole point.
    """
    if targets.dtype != torch.long:
        targets = targets.long()
    if targets.shape[0] != pooled.shape[0]:
        raise ValueError("one target per record")
    with torch.autocast(device_type=pooled.device.type, enabled=False):
        logits = head(grad_reverse(pooled.float(), lam))
        loss = F.cross_entropy(logits, targets)
    acc = (logits.detach().argmax(dim=1) == targets).float().mean()
    return loss, acc, logits


# --------------------------------------------------------------------------
# Targets from metadata
# --------------------------------------------------------------------------


def source_targets(source: Sequence[str]) -> np.ndarray:
    """``source`` strings -> ids per :data:`SOURCE_CLASSES`; unknown strings raise."""
    s = np.asarray(source).astype(str)
    out = np.full(len(s), -1, dtype=np.int64)
    for name, i in SOURCE_ID.items():
        out[s == name] = i
    bad = np.unique(s[out < 0])
    if bad.size:
        raise ValueError(f"unknown source values {bad.tolist()}; expected {SOURCE_CLASSES}")
    return out


def acquisition_targets(fs: Sequence[int], duration_s: Sequence[float]) -> np.ndarray:
    """``(fs, duration)`` -> joint id ``fs_idx * 3 + dur_idx`` over :data:`ACQ_CLASSES`."""
    fs = np.asarray(fs).astype(int)
    d = np.asarray(duration_s, dtype=np.float64)
    fs_idx = np.full(len(fs), -1, dtype=np.int64)
    for i, f in enumerate(FS_BUCKETS):
        fs_idx[fs == f] = i
    bad = np.unique(fs[fs_idx < 0])
    if bad.size:
        raise ValueError(f"unknown sampling rates {bad.tolist()}; expected {FS_BUCKETS}")
    dur_idx = np.where(d < 8.0, 0, np.where(d < 10.0, 1, 2)).astype(np.int64)
    return fs_idx * len(DURATION_BUCKETS) + dur_idx


def target_classes(objective: str, n_synth_classes: int) -> tuple[str, ...]:
    """Class names of an arm's target, in id order."""
    if objective == "adv_synth":
        from src.objectives.synth_acq import CLASSES

        return tuple(CLASSES[:n_synth_classes])
    if objective == "adv_cohort":
        return SOURCE_CLASSES
    if objective == "adv_acquisition":
        return ACQ_CLASSES
    raise ValueError(f"objective must be one of {ADV_OBJECTIVES}, got {objective!r}")


def metadata_targets(df, objective: str) -> np.ndarray:
    """Targets in cache row order from a ``metadata.parquet`` frame (``source``,
    ``fs``, ``duration_s`` columns) for the two negative-control arms."""
    if objective == "adv_cohort":
        return source_targets(df["source"].to_numpy())
    if objective == "adv_acquisition":
        return acquisition_targets(df["fs"].to_numpy(), df["duration_s"].to_numpy())
    raise ValueError(f"{objective!r} does not take metadata targets")


def chance_level(targets: np.ndarray | torch.Tensor) -> float:
    """``1 / (number of classes present)`` -- the balanced-accuracy floor."""
    t = targets.detach().cpu().numpy() if isinstance(targets, torch.Tensor) else np.asarray(targets)
    k = len(np.unique(t))
    return 1.0 / k if k > 0 else float("nan")


__all__ = [
    "ADV_OBJECTIVES", "LAMBDA_SCHEDULES", "DANN_GAMMA", "SOURCE_CLASSES", "SOURCE_ID", "FS_BUCKETS",
    "DURATION_BUCKETS", "ACQ_CLASSES", "GradientReversal", "grad_reverse", "AdversaryHead",
    "pooled_representation", "dann_lambda", "lambda_at", "adversary_loss", "source_targets",
    "acquisition_targets", "target_classes", "metadata_targets", "chance_level",
]
