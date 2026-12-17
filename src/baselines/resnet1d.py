"""The Ribeiro et al. (2020) 12-lead 1D ResNet, in PyTorch, on the anchor's 250 Hz input (PLAN.md S3.4).

Reference architecture
----------------------
``antonior92/automatic-ecg-diagnosis`` (Ribeiro et al., Nat. Commun. 2020;
Keras) and its PyTorch port in ``antonior92/ecg-age-prediction``
(``resnet.py``), which ``carji475/ecg-chagas`` (Jidling et al. 2023) uses for
Chagas: a first convolution with 64 filters, then four residual blocks whose
filter counts are 128-196-256-320, each downsampling the time axis by 4;
kernel size 17 throughout; batch norm, ReLU and dropout 0.2 in the
pre-activation-style block reproduced verbatim below (the skip path is
max-pool by the downsampling factor, then a 1x1 convolution when the width
changes; the running skip ``y`` is carried between blocks); the last block's
output is flattened into one linear layer.

What differs, and why
---------------------
* **Input.** The reference reads 4096 samples at 400 Hz (10.24 s, zero-padded).
  Here the input is the anchor's preprocessed signal, ``[B, 2250, 12]`` at
  250 Hz (9 s; ``src/data/signals.py``), so the comparison with the anchor is
  over the same bits. The time axis is zero-padded symmetrically to
  ``PADDED_LEN = 2304 = 9 * 4**4`` inside :meth:`ResNet1d.forward` so the four
  stride-4 stages divide exactly (2304 -> 576 -> 144 -> 36 -> 9) and the
  convolution and max-pool branches of each block agree in length, as they do
  for 4096 in the reference. The anchor's own symmetric zero padding already
  surrounds short records, so 27 more zeros per side change nothing but the
  length.
* **Output.** One logit (Chagas), ``BCEWithLogits`` in the trainer.
* **Width of the flattened layer.** ``320 * 9 = 2880`` (the reference has
  ``320 * 16``). :meth:`ResNet1d.embed` returns this vector -- the input of the
  final linear layer, i.e. the penultimate representation -- for the P4 probes.

Nothing here imports the anchor, ``team/``, ``mm_mae/`` or ``st_mem/``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SEQ_LEN = 2250
N_LEADS = 12
#: ``9 * 4**4``: the smallest length >= 2250 that four stride-4 stages divide exactly.
PADDED_LEN = 2304

#: Reference hyperparameters (Ribeiro et al. 2020; ecg-age-prediction defaults).
FILTERS: tuple[int, ...] = (64, 128, 196, 256, 320)
KERNEL_SIZE = 17
DROPOUT = 0.2
DOWNSAMPLE = 4


def _padding(downsample: int, kernel_size: int) -> int:
    """The reference's ``_padding``: keeps the conv and max-pool branches the same length."""
    return max(0, int(np.floor((kernel_size - downsample + 1) / 2)))


class ResBlock1d(nn.Module):
    """One residual unit of the reference, unchanged (``ecg-age-prediction/resnet.py``)."""

    def __init__(self, n_filters_in: int, n_filters_out: int, downsample: int, kernel_size: int,
                 dropout_rate: float):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("the current implementation only supports odd kernel sizes")
        self.conv1 = nn.Conv1d(n_filters_in, n_filters_out, kernel_size,
                               padding=_padding(1, kernel_size), bias=False)
        self.bn1 = nn.BatchNorm1d(n_filters_out)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_rate)
        self.conv2 = nn.Conv1d(n_filters_out, n_filters_out, kernel_size, stride=downsample,
                               padding=_padding(downsample, kernel_size), bias=False)
        self.bn2 = nn.BatchNorm1d(n_filters_out)
        self.dropout2 = nn.Dropout(dropout_rate)
        skip: list[nn.Module] = []
        if downsample > 1:
            skip.append(nn.MaxPool1d(downsample, stride=downsample))
        if n_filters_in != n_filters_out:
            skip.append(nn.Conv1d(n_filters_in, n_filters_out, 1, bias=False))
        self.skip_connection = nn.Sequential(*skip) if skip else None

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.skip_connection is not None:
            y = self.skip_connection(y)
        x = self.dropout1(self.relu(self.bn1(self.conv1(x))))
        x = self.conv2(x)
        x = x + y
        y = x
        x = self.dropout2(self.relu(self.bn2(x)))
        return x, y


class ResNet1d(nn.Module):
    """``x [B, 2250, 12]`` (the cache layout, time-major) -> logit ``[B]``.

    ``forward`` also accepts leads-first ``[B, 12, 2250]``; the layout is told
    apart by which axis has 12 entries.
    """

    def __init__(self, n_leads: int = N_LEADS, seq_len: int = SEQ_LEN, filters: Sequence[int] = FILTERS,
                 kernel_size: int = KERNEL_SIZE, dropout: float = DROPOUT, downsample: int = DOWNSAMPLE,
                 padded_len: int = PADDED_LEN):
        super().__init__()
        filters = tuple(int(f) for f in filters)
        n_blocks = len(filters) - 1
        if padded_len < seq_len or padded_len % (downsample ** n_blocks):
            raise ValueError(f"padded_len {padded_len} must be >= {seq_len} and divisible by "
                             f"{downsample}**{n_blocks}")
        self.n_leads, self.seq_len, self.padded_len = int(n_leads), int(seq_len), int(padded_len)
        self.arch = {"n_leads": self.n_leads, "seq_len": self.seq_len, "filters": list(filters),
                     "kernel_size": int(kernel_size), "dropout": float(dropout), "downsample": int(downsample),
                     "padded_len": self.padded_len}
        self.conv1 = nn.Conv1d(n_leads, filters[0], kernel_size, padding=_padding(1, kernel_size), bias=False)
        self.bn1 = nn.BatchNorm1d(filters[0])
        self.relu = nn.ReLU()
        self.res_blocks = nn.ModuleList(
            ResBlock1d(filters[i], filters[i + 1], downsample, kernel_size, dropout) for i in range(n_blocks))
        self.out_len = self.padded_len // downsample ** n_blocks
        self.emb_dim = filters[-1] * self.out_len
        self.lin = nn.Linear(self.emb_dim, 1)

    def _leads_first(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"expected a 3-d batch, got {tuple(x.shape)}")
        if x.shape[1] == self.n_leads and x.shape[2] != self.n_leads:
            return x
        if x.shape[2] == self.n_leads:
            return x.transpose(1, 2)
        raise ValueError(f"no axis of size {self.n_leads} in {tuple(x.shape)}")

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """The flattened last-block output ``[B, emb_dim]`` -- the final layer's input."""
        x = self._leads_first(x)
        if x.shape[2] != self.seq_len:
            raise ValueError(f"expected {self.seq_len} samples, got {x.shape[2]}")
        extra = self.padded_len - self.seq_len
        x = F.pad(x, (extra // 2, extra - extra // 2))
        x = self.relu(self.bn1(self.conv1(x)))
        y = x
        for blk in self.res_blocks:
            x, y = blk(x, y)
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(self.embed(x)).squeeze(-1)


def n_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


__all__ = ["DOWNSAMPLE", "DROPOUT", "FILTERS", "KERNEL_SIZE", "N_LEADS", "PADDED_LEN", "ResBlock1d",
           "ResNet1d", "SEQ_LEN", "n_parameters"]
