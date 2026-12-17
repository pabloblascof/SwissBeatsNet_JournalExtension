"""Masking schemes: the anchor's patch masking and cross-lead predictive masking.

``anchor_masked_forward``
    ST-MEM as the anchor runs it: ``mask_ratio`` (0.9) of the 45 patches of
    every lead are dropped at random, the visible ones are encoded, the
    decoder fills the holes and the loss is the mean squared error on the
    dropped patches (``ST_MEM.forward_loss``). Works in both encoder modes and
    also returns the encoder tokens so an alignment term can be added on top.
    The anchor's own reconstruction loss (``MMVMMAE.compute_loss``) divides by
    ``mask_ratio`` (0.9) instead of by the realised masked fraction (41/45 =
    0.911); the two differ by a constant factor of 1.2 percent, and we use the
    ST_MEM form because it is the exact masked mean.

``cross_lead_predictive_forward``
    The objective PLAN.md S4.1b calls cross-lead-predictive: for every record
    ``m ~ Uniform{3..6}`` whole leads are hidden. Only the visible leads are
    encoded (joint mode, so their tokens attend to each other), the decoder
    receives one mask token per patch of every hidden lead, tagged with a
    learned decoder-side lead identity, attends *across leads* and reconstructs
    the hidden leads' full waveforms. The loss is the MSE on the hidden leads
    only. Where alignment asks every lead to carry the same embedding, this
    asks the representation to carry exactly what makes each lead predictable
    from -- and different from -- the others.

    ST_MEM's own decoder decodes each lead separately and carries no lead
    embedding, so a hidden lead's decoder input would be the same mask token
    for every lead and could see nothing. Two changes are therefore made in
    the decoder pass (the encoder blocks are untouched): the 12 x 47 tokens
    form one sequence in the decoder blocks, and a ``LeadIdentity`` table
    (``[12, decoder_dim]``, trained with the run, saved to ``aux.pt``) is added
    to every token. The decoder is a pretraining-only organ; the encoder that
    ``src/data/features.py`` reads is unchanged in shape.

    Records with different ``m`` have different numbers of visible leads.
    Rather than pad and mask attention, the batch is grouped by ``m`` and each
    group is encoded as a rectangular ``[g, 12-m, k+2, D]`` sequence; this is
    at most four encoder calls and no wasted tokens. Visible leads may also be
    patch-masked (``mask_ratio_visible``, default 0.5) to keep the encoder's
    input distribution close to the anchor's.
"""

from __future__ import annotations

from typing import TypedDict

import torch
import torch.nn as nn
from einops import rearrange

from src.objectives.model import EncodedLeads, decode_per_lead_tokens, encode_per_lead_tokens


class MaskedForwardOut(TypedDict, total=False):
    loss: torch.Tensor
    tokens: torch.Tensor
    pred: torch.Tensor
    mask: torch.Tensor
    lead_mask: torch.Tensor
    patch_mask: torch.Tensor
    loss_visible_patches: torch.Tensor


# --------------------------------------------------------------------------
# Anchor patch masking
# --------------------------------------------------------------------------


def anchor_masked_forward(encoder: nn.Module, x: torch.Tensor, mask_ratio: float) -> MaskedForwardOut:
    """Encode with random patch masking, decode, masked-patch MSE.

    ``x`` ``[B, 12, 2250]``. Returns ``loss`` (scalar), ``tokens``
    ``[B, 12, T, D]`` for the alignment term, ``pred`` ``[B, 12, 45, 50]`` and
    ``mask`` ``[B, 12, 45]`` (1 = dropped).
    """
    enc = encode_per_lead_tokens(encoder, x, mask_ratio)
    pred = decode_per_lead_tokens(encoder, enc)
    loss = encoder.forward_loss(x, pred, enc.mask)
    return {"loss": loss, "tokens": enc.tokens, "pred": pred, "mask": enc.mask}


# --------------------------------------------------------------------------
# Cross-lead predictive masking
# --------------------------------------------------------------------------


class LeadIdentity(nn.Module):
    """Learned decoder-side lead identity, ``[n_leads, decoder_dim]``.

    Initialised ``N(0, 0.02)`` like ST-MEM's own lead/SEP/mask embeddings.
    """

    def __init__(self, n_leads: int = 12, dim: int = 768):
        super().__init__()
        self.embed = nn.Parameter(torch.zeros(n_leads, dim))
        nn.init.normal_(self.embed, std=0.02)

    def forward(self) -> torch.Tensor:
        return self.embed


def sample_lead_mask(
    batch_size: int,
    n_leads: int = 12,
    m_min: int = 3,
    m_max: int = 6,
    generator: torch.Generator | None = None,
    device=None,
) -> torch.Tensor:
    """Bool ``[B, n_leads]``, True = hidden. Per record, ``m ~ U{m_min..m_max}``
    leads are hidden, chosen uniformly without replacement."""
    if not 1 <= m_min <= m_max < n_leads:
        raise ValueError(f"need 1 <= m_min <= m_max < n_leads, got {m_min}, {m_max}, {n_leads}")
    m = torch.randint(m_min, m_max + 1, (batch_size,), generator=generator)
    order = torch.argsort(torch.rand(batch_size, n_leads, generator=generator), dim=1)
    rank = torch.argsort(order, dim=1)  # rank of each lead in a random permutation
    mask = rank < m[:, None]
    return mask.to(device) if device is not None else mask


def cross_lead_predictive_forward(
    encoder: nn.Module,
    lead_identity: LeadIdentity,
    x: torch.Tensor,
    lead_mask: torch.Tensor,
    mask_ratio_visible: float = 0.5,
) -> MaskedForwardOut:
    """Hide whole leads, encode the rest jointly, reconstruct the hidden ones.

    ``x`` ``[B, 12, 2250]``, ``lead_mask`` bool ``[B, 12]`` (True = hidden).
    Returns ``loss`` (MSE over hidden leads' patches only), ``pred``
    ``[B, 12, 45, 50]`` for every lead, ``patch_mask`` ``[B, 12, 45]`` (1 = not
    seen by the encoder: all patches of hidden leads plus the dropped patches
    of visible leads), ``lead_mask`` and, detached, ``loss_visible_patches``
    (MSE on the dropped patches of visible leads, logged, not optimised).
    """
    b, c, seq = x.shape
    if encoder.num_leads != c:
        raise ValueError(
            "cross_lead_predictive needs the joint encoder (num_leads == 12): the "
            f"encoder has {encoder.num_leads} lead embedding(s)"
        )
    if lead_mask.shape != (b, c) or lead_mask.dtype != torch.bool:
        raise ValueError(f"lead_mask must be bool [{b}, {c}], got {lead_mask.dtype} {tuple(lead_mask.shape)}")
    if bool((lead_mask.sum(1) == 0).any()) or bool((lead_mask.sum(1) == c).any()):
        raise ValueError("every record needs at least one hidden and one visible lead")

    vit = encoder.encoder
    patches = encoder.to_patch_embedding(x)  # [b, c, n, D]
    n, d = patches.shape[2], patches.shape[3]
    patches = patches + vit.pos_embedding[:, 1 : n + 1, :].unsqueeze(1)
    lead_table = torch.stack([vit.lead_embeddings[i] for i in range(c)])  # [c, D]
    dd = encoder.mask_embedding.shape[-1]

    # Decoder input: mask token everywhere, overwritten for visible leads below.
    dec_tokens = encoder.mask_embedding.reshape(1, 1, 1, dd).expand(b, c, n + 2, dd).clone()
    patch_mask = torch.ones(b, c, n, device=x.device, dtype=x.dtype)

    n_hidden = lead_mask.sum(dim=1)
    for m in torch.unique(n_hidden).tolist():
        rows = torch.nonzero(n_hidden == m).squeeze(1)  # [g]
        g, v = rows.numel(), c - m
        # visible leads in ascending lead order (stable sort puts False first)
        vis_idx = torch.argsort(lead_mask[rows].to(torch.int8), dim=1, stable=True)[:, :v]  # [g, v]
        xg = torch.gather(patches[rows], 1, vis_idx[:, :, None, None].expand(-1, -1, n, d))  # [g, v, n, D]
        if mask_ratio_visible > 0:
            xg, pmask, ids_restore = encoder.random_masking(xg, mask_ratio_visible)
        else:
            pmask = torch.zeros(g, v, n, device=x.device, dtype=x.dtype)
            ids_restore = torch.arange(n, device=x.device).expand(g, v, n)
        k = xg.shape[2]
        sep = vit.sep_embedding[None, None, None, :]
        left = sep.expand(g, v, -1, -1) + vit.pos_embedding[:, :1, :].unsqueeze(1)
        right = sep.expand(g, v, -1, -1) + vit.pos_embedding[:, -1:, :].unsqueeze(1)
        xg = torch.cat([left, xg, right], dim=2)  # [g, v, k+2, D]
        xg = xg + lead_table[vis_idx].unsqueeze(2)  # lead identity of the visible leads
        xg = rearrange(xg, "g v t d -> g (v t) d")
        for i in range(vit.depth):
            xg = getattr(vit, f"block{i}")(xg)
        xg = vit.norm(xg)
        yg = rearrange(encoder.to_decoder_embedding(xg), "g (v t) e -> g v t e", v=v)
        # unshuffle the visible leads' patches, filling dropped ones with the mask token
        fill = encoder.mask_embedding.reshape(1, 1, 1, dd).expand(g, v, n - k, dd)
        y_wo_sep = torch.cat([yg[:, :, 1:-1, :], fill.to(yg.dtype)], dim=2)
        y_wo_sep = torch.gather(y_wo_sep, 2, ids_restore.unsqueeze(-1).expand(-1, -1, -1, dd))
        y_full = torch.cat([yg[:, :, :1, :], y_wo_sep, yg[:, :, -1:, :]], dim=2)  # [g, v, n+2, Dd]
        dec_tokens[rows[:, None], vis_idx] = y_full.to(dec_tokens.dtype)
        patch_mask[rows[:, None], vis_idx] = pmask.to(patch_mask.dtype)

    # Joint decoding across leads, with positional and lead-identity embeddings.
    y = dec_tokens + encoder.decoder_pos_embed.unsqueeze(1) + lead_identity()[None, :, None, :]
    y = rearrange(y, "b c t e -> b (c t) e")
    for block in encoder.decoder_blocks:
        y = block(y)
    y = encoder.decoder_head(encoder.decoder_norm(y))
    pred = rearrange(y, "b (c t) p -> b c t p", c=c)[:, :, 1:-1, :]  # [b, c, n, p]

    target = encoder.patchify(x)
    per_patch = ((pred.float() - target.float()) ** 2).mean(dim=-1)  # [b, c, n]
    w_hidden = lead_mask.to(per_patch.dtype)[:, :, None].expand(-1, -1, n)
    loss = (per_patch * w_hidden).sum() / w_hidden.sum()
    w_vis = patch_mask * (1.0 - w_hidden)
    with torch.no_grad():
        loss_vis = (per_patch.detach() * w_vis).sum() / w_vis.sum().clamp_min(1.0)
    return {
        "loss": loss,
        "pred": pred,
        "patch_mask": patch_mask,
        "lead_mask": lead_mask,
        "loss_visible_patches": loss_vis,
    }
