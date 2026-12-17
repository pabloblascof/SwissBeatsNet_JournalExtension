"""The alignment terms of the S4.1 sweep, each a scalar on ``z [B, 12, D]``.

``z`` is the per-lead mean-token embedding (model.py::mean_token_embeddings),
*un-normalised*: the anchor's ``feats_mse``/``feats_cos_sim``/``ContrastiveLoss``
all L2-normalise inside the loss, and so do the re-implementations here, so a
caller passes the raw means exactly as ``MMVMMAE.forward`` hands
``latent_heads_out`` to ``compute_loss``.

Terms
-----
``none``              0. The reconstruction-only control (beta = 0).
``mse_align``         the anchor's ``feats_mse``: mean over *all* 144 ordered
                      lead pairs, diagonal included, of the per-dimension mean
                      squared difference of the normalised embeddings. Kept
                      bit-for-bit (``/ n_mods**2``) so that beta means the same
                      thing here as in ``good_disco``'s own training.
``cosine_align``      the anchor's ``feats_cos_sim``: minus the mean cosine
                      over the 132 off-diagonal pairs.
``contrastive_align`` NT-Xent (SimCLR) between every ordered lead pair with
                      temperature 0.5, as ``mm_maes.utils.ContrastiveLoss``
                      does on a single device; negatives are the other
                      records' embeddings of the same two leads.
``barlow_leads``      Barlow Twins across leads: for each unordered lead pair
                      the cross-correlation matrix of batch-standardised
                      embeddings is pushed to identity (diagonal -> 1,
                      off-diagonal -> 0 weighted ``lambda_offdiag``), averaged
                      over the 66 pairs. Invariance on the diagonal,
                      *redundancy reduction* off it -- the alternative to
                      collapse that the sweep is designed to test.
``projector_align``   ``mse_align`` on the output of a two-layer MLP projector
                      (768 -> 768 -> 768, BatchNorm, ReLU). The invariance is
                      imposed on the projection, not on the features the
                      downstream head reads, following the SimCLR/BYOL
                      observation that the layer before the projector keeps
                      what the projector is asked to discard.

Every term is invariant to ``B`` scaling in expectation so that beta is
comparable across batch sizes.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

OBJECTIVES = (
    "none",
    "mse_align",
    "cosine_align",
    "contrastive_align",
    "barlow_leads",
    "projector_align",
    "cross_lead_predictive",
)

#: The objectives whose loss is ``recon + beta * alignment_loss(z)``. The
#: seventh, ``cross_lead_predictive``, is a masking scheme (masking.py), not an
#: alignment term.
ALIGNMENT_OBJECTIVES = ("none", "mse_align", "cosine_align", "contrastive_align", "barlow_leads", "projector_align")

ANCHOR_TEMPERATURE = 0.5
BARLOW_LAMBDA_OFFDIAG = 5e-3


def _check(z: torch.Tensor) -> None:
    if z.ndim != 3:
        raise ValueError(f"z must be [B, n_leads, D], got {tuple(z.shape)}")


def none_align(z: torch.Tensor) -> torch.Tensor:
    _check(z)
    return z.new_zeros(())


def mse_align(z: torch.Tensor) -> torch.Tensor:
    """The anchor's ``feats_mse`` with every modality present (mod_masks all 1)."""
    _check(z)
    zn = F.normalize(z, dim=-1)  # [B, L, D]
    diff = ((zn.unsqueeze(1) - zn.unsqueeze(2)) ** 2).mean(dim=-1)  # [B, L, L]
    n = z.shape[1]
    return diff.sum(dim=(1, 2)).div(n * n).mean()


def cosine_align(z: torch.Tensor) -> torch.Tensor:
    """The anchor's ``feats_cos_sim``: negative mean off-diagonal cosine."""
    _check(z)
    zn = F.normalize(z, dim=-1)
    n = z.shape[1]
    cos = torch.einsum("bid,bjd->bij", zn, zn)  # [B, L, L]
    offdiag = 1.0 - torch.eye(n, device=z.device, dtype=cos.dtype)
    per_sample = (cos * offdiag).sum(dim=(1, 2)) / (n * n - n)
    return -per_sample.mean()


def nt_xent_pair(z_i: torch.Tensor, z_j: torch.Tensor, temperature: float) -> torch.Tensor:
    """Single-device NT-Xent between paired batches ``[B, D]``, ``[B, D]``.

    Positives are ``(z_i[b], z_j[b])``; the denominator runs over the other
    ``2B - 1`` embeddings in ``cat([z_i, z_j])``. Mirrors
    ``mm_maes.utils.ContrastiveLoss.forward`` with ``dist`` uninitialised.
    """
    zi = F.normalize(z_i, dim=-1)
    zj = F.normalize(z_j, dim=-1)
    z_all = torch.cat([zi, zj], dim=0)  # [2B, D]
    sim = z_all @ z_all.T  # [2B, 2B]
    pos = (zi * zj).sum(dim=1)
    pos = torch.cat([pos, pos], dim=0)  # [2B]
    n2 = z_all.shape[0]
    not_self = ~torch.eye(n2, device=z_all.device, dtype=torch.bool)
    denom = (torch.exp(sim / temperature) * not_self).sum(dim=1) + 1e-12
    return (-torch.log(torch.exp(pos / temperature) / denom)).mean()


def contrastive_align(z: torch.Tensor, temperature: float = ANCHOR_TEMPERATURE) -> torch.Tensor:
    """Mean NT-Xent over all ordered lead pairs (the anchor's ``feats_simclr``)."""
    _check(z)
    b, n, d = z.shape
    if b < 2:
        raise ValueError("contrastive_align needs a batch of at least 2 records for negatives")
    ii, jj = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    sel = ii != jj
    ii, jj = ii[sel], jj[sel]  # [P] ordered pairs, P = n*n - n
    zn = F.normalize(z, dim=-1).transpose(0, 1)  # [L, B, D]
    zi, zj = zn[ii], zn[jj]  # [P, B, D]
    z_all = torch.cat([zi, zj], dim=1)  # [P, 2B, D]
    sim = torch.einsum("pxd,pyd->pxy", z_all, z_all)  # [P, 2B, 2B]
    pos = (zi * zj).sum(-1)  # [P, B]
    pos = torch.cat([pos, pos], dim=1)  # [P, 2B]
    not_self = ~torch.eye(2 * b, device=z.device, dtype=torch.bool)
    denom = (torch.exp(sim / temperature) * not_self).sum(dim=2) + 1e-12
    losses = -torch.log(torch.exp(pos / temperature) / denom)  # [P, 2B]
    return losses.mean()


def barlow_twins_leads(
    z: torch.Tensor,
    lambda_offdiag: float = BARLOW_LAMBDA_OFFDIAG,
    eps: float = 1e-5,
    normalize_by_dim: bool = True,
) -> torch.Tensor:
    """Barlow Twins over lead pairs: cross-correlation -> identity.

    Embeddings are standardised per lead and per dimension across the batch
    (the batch-norm step of the original method). With ``B`` records the
    cross-correlation of leads ``(i, j)`` is ``C = z_i^T z_j / B`` ``[D, D]``;
    the loss is ``sum_d (C_dd - 1)^2 + lambda * sum_{d != e} C_de^2``, averaged
    over the 66 unordered pairs.

    ``normalize_by_dim`` divides by ``D``. The original loss sums over ``D^2``
    entries and at ``D = 768`` sits near 800 while the reconstruction loss is
    near 0.1, so an unnormalised term would make ``beta`` mean something
    entirely different for this objective than for the others in the sweep
    (measured in the S4.1 smoke run). Dividing by ``D`` leaves the optimum
    unchanged and puts the term at O(1).
    """
    _check(z)
    b, n, d = z.shape
    if b < 2:
        raise ValueError("barlow_twins_leads needs a batch of at least 2 records to standardise")
    zt = z.transpose(0, 1).float()  # [L, B, D]
    zs = (zt - zt.mean(dim=1, keepdim=True)) / (zt.std(dim=1, unbiased=False, keepdim=True) + eps)
    eye = torch.eye(d, device=z.device, dtype=zs.dtype)
    total = zs.new_zeros(())
    n_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            c = zs[i].T @ zs[j] / b  # [D, D]
            on = ((torch.diagonal(c) - 1.0) ** 2).sum()
            off = ((c * (1.0 - eye)) ** 2).sum()
            total = total + on + lambda_offdiag * off
            n_pairs += 1
    total = total / n_pairs
    return total / d if normalize_by_dim else total


class Projector(nn.Module):
    """Two-layer MLP ``D -> H -> D`` with BatchNorm, for ``projector_align``.

    BatchNorm is applied over the ``B*12`` flattened rows, so every lead's
    embedding is normalised by the same batch statistics.
    """

    def __init__(self, dim: int = 768, hidden: int | None = None):
        super().__init__()
        hidden = dim if hidden is None else hidden
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, n, d = z.shape
        return self.net(z.reshape(b * n, d)).reshape(b, n, -1)


def projector_align(z: torch.Tensor, projector: Projector) -> torch.Tensor:
    """``mse_align`` on the projector's output. The projector trains jointly."""
    _check(z)
    return mse_align(projector(z))


_ALIGN_FNS: dict[str, Callable[..., torch.Tensor]] = {
    "none": none_align,
    "mse_align": mse_align,
    "cosine_align": cosine_align,
    "contrastive_align": contrastive_align,
    "barlow_leads": barlow_twins_leads,
    "projector_align": projector_align,
}


def alignment_loss(objective: str, z: torch.Tensor, projector: Projector | None = None, **kw) -> torch.Tensor:
    """Dispatch by name. ``projector_align`` needs ``projector``."""
    if objective not in _ALIGN_FNS:
        raise ValueError(f"{objective!r} is not an alignment objective; choose from {ALIGNMENT_OBJECTIVES}")
    if objective == "projector_align":
        if projector is None:
            raise ValueError("projector_align needs a Projector")
        return projector_align(z, projector)
    return _ALIGN_FNS[objective](z, **kw)
