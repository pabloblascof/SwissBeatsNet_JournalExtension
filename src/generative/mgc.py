"""S4X arm ``mgc``: a masked generative classifier on the frozen anchor (research note R3, design D2).

What it is
----------
A class-conditional density model of the *raw masked waveform* sits on top of
the frozen ``good_disco`` encoder and decoder. For one record ``x`` and one
random mask ``m`` (the anchor's 90 % patch masking, per lead), the decoder
gives a 768-d feature ``z_p`` for every masked patch ``p``. A small head
models ``p(x_p | z_p, y)`` for ``y`` in {seronegative, seropositive, null}.
The record's score is the masked pseudo-likelihood ratio

    log p(x_M | x_V, y=1) - log p(x_M | x_V, y=0),

averaged over masks, one value per lead (the 12 lead-views) and their mean.
Because the ratio is conditional on the visible context, evidence the context
already carries cancels, and the class prior ``p(y | source, duration)`` is
not part of it (R3 section 5, D2).

Two heads, one interface (:class:`PatchHead`):

* ``diffusion`` -- the MAR per-token diffusion head (Li et al., NeurIPS 2024,
  "Autoregressive image generation without vector quantization",
  github.com/LTH14/mar, MIT licence): an AdaLN residual MLP predicting the
  noise ``eps`` added to the patch, conditioned on ``z``, the noise level and
  the class. The log-likelihood ratio is estimated by the difference of the
  class-conditional denoising errors (the ELBO difference with the uniform
  noise-level weighting of the Diffusion Classifier, Li et al., ICCV 2023, and
  "Generative classifiers avoid shortcut solutions", Li, Kumar & Pathak,
  ICLR 2025). Masked-patch diffusion on encoder latents follows DiffMAE (Wei et
  al., ICCV 2023).
* ``gauss`` -- R3's control ``D2-gauss``: the same trunk predicts a class
  mean ``mu_y(z)`` with a fixed isotropic variance, so the ratio is a
  difference of squared errors. It isolates "class-conditional
  reconstruction" from "full conditional distribution".

Variance reduction, and what is taken from our cDDPM
----------------------------------------------------
Every Monte-Carlo draw (mask, noise level ``tau``, noise ``eps``) is shared
by the two classes (common random numbers, as the Diffusion Classifier does),
and every ``eps`` is used with its sign-flipped partner ``-eps`` at the same
mask and ``tau``: the antithetic-variates pairing of our conditional DDPM
(S. Ruiperez-Campillo et al., "Antithetic Sampling Enhanced Probabilistic
Diffusion for Denoising Cardiac Time Series", IEEE JBHI, accepted 2026; code
at ``S_Ruiperez-Campillo_et_al_IEEE-JBHI_Antithetic_Sampling_cDDPM_for_Cardiac_Time_Series``,
``Diffusion.inference_antithetic``). There the pairing is applied to the
reverse chain; here it is applied to the ELBO estimate, where the dominant
noise term ``-2 eps . (g0 - g1)`` is odd in ``eps`` and cancels within a pair
(R3 section 3, an untested transfer that ``tests/test_mgc.py`` checks on a
toy problem). The continuous noise-level conditioning follows the same code's
``PositionalEncoding`` (WaveGrad style), with a x1000 scale R3 recommends.
Nothing else is copied: in particular the cDDPM ``ConditionalModel`` is not
used, so its ``zip(stream_x, bridge)`` truncation (the sixth HNF block of each
stream never runs; R3 section 3) cannot propagate; every paired iteration here
uses ``zip(..., strict=True)``.

Record length (project constraint 3, D-035)
----------------------------------------------
Short records (7.3 s) are zero-padded to 9 s, and the format carries the label
inside CODE-15%. So:

* no patch that overlaps the zero padding is ever scored or trained on -- the
  pure-padding patches, and also the two boundary patches whose leading or
  trailing zeros encode the format;
* the visible (context) patches are drawn from the record's support only, so
  the decoder never sees a zero patch either (:func:`support_rank_noise`);
* a record's score is a *mean* over its scored terms, not a sum, so a short
  record is not scaled differently from a long one.

Every stochastic draw at scoring time is seeded from the record id
(:func:`record_pass_seed`), so records are scored independently and
reproducibly, as the container would score them one at a time (D-033).
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src.objectives.model import EncodedLeads, decode_per_lead_tokens, encode_per_lead_tokens

N_LEADS = 12
SEQ_LEN = 2250
PATCH = 50
N_PATCHES = SEQ_LEN // PATCH  # 45
MASK_RATIO = 0.9
Z_DIM = 768
#: Class ids of the head's label embedding; 2 is the null class of label dropout.
NEG, POS, NULL_CLASS = 0, 1, 2
HEAD_KINDS = ("diffusion", "gauss")
#: Noise levels are ``tau`` in [TAU_MIN, TAU_MAX]; ``alpha_bar = cos^2(pi tau / 2)``.
TAU_MIN, TAU_MAX = 1e-3, 1.0 - 1e-3
CODE = "CODE-15%"


# ---------------------------------------------------------------------------
# Rows: the leakage-guarded plan
# ---------------------------------------------------------------------------


def plan_rows(meta: pd.DataFrame, k: int, seed: int, train_sources: Optional[Sequence[str]] = None,
              n_inner: Optional[int] = None) -> dict[str, np.ndarray]:
    """Positional row sets for one fold and seed.

    ``meta`` is the full metadata frame (positional index = cache row) with a
    post-policy ``label`` column (NaN = dropped). ``pool`` is every labelled
    row outside reporting fold ``k``; ``val`` is inner fold ``seed % n_inner``
    of the pool (early stopping and the fusion weight); ``train`` is the rest
    of the pool, optionally restricted to ``train_sources`` (R3's CODE-only
    control); ``test`` is fold ``k``. ``src.run.assert_no_leakage`` is called
    on the actual training and selection rows.
    """
    from src.run import assert_no_leakage

    outer = meta["outer_fold"].to_numpy()
    inner = meta["inner_fold"].to_numpy()
    labelled = meta["label"].notna().to_numpy()
    n_inner = int(n_inner if n_inner is not None else meta.attrs.get("n_inner", 4))
    pool = labelled & (outer != k) & (outer >= 0)
    j = int(seed) % n_inner
    val = pool & (inner == j)
    train = pool & (inner != j)
    if train_sources:
        train &= meta["source"].isin(list(train_sources)).to_numpy()
    test = labelled & (outer == k)
    assert_no_leakage(outer[train], k, "training")
    assert_no_leakage(outer[val], k, "selection")
    return {"train": np.flatnonzero(train), "val": np.flatnonzero(val), "test": np.flatnonzero(test),
            "pool": np.flatnonzero(pool), "inner_fold": np.array([j])}


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------


def record_pass_seed(record: str, pass_seed: int = 0, salt: str = "mgc") -> int:
    """A 63-bit seed for one record in one scoring pass.

    Built on ``src.compass.p1_corruptions.record_seed_from_id`` (BLAKE2b of the
    record id), so it is stable across processes, batch compositions and
    machines. ``pass_seed`` gives the independent passes of the stability check.
    """
    from src.compass.p1_corruptions import record_seed_from_id

    ss = np.random.SeedSequence([record_seed_from_id(str(record)), int(pass_seed), zlib.crc32(salt.encode())])
    return int(ss.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1))


# ---------------------------------------------------------------------------
# Patches, support, masking
# ---------------------------------------------------------------------------


def patchify(x: torch.Tensor) -> torch.Tensor:
    """``[B, 12, 2250] -> [B, 12, 45, 50]`` (ST_MEM's ``patchify``)."""
    b, c, t = x.shape
    return x.reshape(b, c, t // PATCH, PATCH)


def support_patches(x: torch.Tensor) -> torch.Tensor:
    """Bool ``[B, 45]``: the patch lies entirely inside the record's support.

    The support is the span from the first to the last non-zero sample of any
    lead (``src.objectives.synth_acq.support_mask``); the anchor pads short
    records symmetrically with exact zeros outside it. A patch that overlaps
    the padding even partly is outside: its zeros encode the record format.
    """
    from src.objectives.synth_acq import support_mask

    b = x.shape[0]
    s = support_mask(x)[:, 0, :]  # [B, T]
    return s.reshape(b, N_PATCHES, PATCH).all(dim=-1)


def support_rank_noise(u: torch.Tensor, in_support: torch.Tensor) -> torch.Tensor:
    """Masking noise that never keeps a patch outside the support.

    ``ST_MEM.random_masking`` keeps the patches with the smallest noise. With
    ``u`` in [0, 1) inside the support and ``u + 2`` outside, the visible
    patches are a uniform draw from the support (whenever it holds at least
    ``len_keep`` patches), so the decoder's context never contains padding.
    For a record without padding this is exactly the anchor's masking.
    """
    return torch.where(in_support[:, None, :], u, u + 2.0)


def scored_patches(patches: torch.Tensor, mask: torch.Tensor, in_support: torch.Tensor) -> torch.Tensor:
    """Bool ``[B, 12, 45]``: masked, fully inside the support, and not an all-zero (dead) lead patch."""
    nonzero = patches.abs().amax(dim=-1) > 0
    return mask.bool() & in_support[:, None, :] & nonzero


def _masking_with_noise(noise: torch.Tensor) -> Callable:
    """``ST_MEM.random_masking`` with the ranking noise supplied instead of drawn.

    Same algorithm line for line (argsort ascending, keep the first
    ``int(n * (1 - mask_ratio))``, unshuffle the binary mask); only the source
    of ``noise`` differs, so a record's mask can be seeded from its id.
    """

    def random_masking(x: torch.Tensor, mask_ratio: float):
        b, num_leads, n, d = x.shape
        if tuple(noise.shape) != (b, num_leads, n):
            raise ValueError(f"mask noise {tuple(noise.shape)} does not match tokens {(b, num_leads, n)}")
        len_keep = int(n * (1 - mask_ratio))
        ids_shuffle = torch.argsort(noise, dim=2)
        ids_restore = torch.argsort(ids_shuffle, dim=2)
        ids_keep = ids_shuffle[:, :, :len_keep]
        x_masked = torch.gather(x, dim=2, index=ids_keep.unsqueeze(-1).repeat(1, 1, 1, d))
        mask = torch.ones([b, num_leads, n], device=x.device)
        mask[:, :, :len_keep] = 0
        mask = torch.gather(mask, dim=2, index=ids_restore)
        return x_masked, mask, ids_restore

    return random_masking


@contextlib.contextmanager
def explicit_mask_noise(encoder: nn.Module, noise: torch.Tensor):
    """Within the block, ``encoder.forward_encoder`` masks by ``noise`` (``[B*L, 1, 45]``).

    The encoder's own ``forward_encoder`` runs unchanged; only its
    ``random_masking`` is shadowed by an instance attribute for the duration.
    """
    encoder.random_masking = _masking_with_noise(noise)
    try:
        yield
    finally:
        del encoder.random_masking


def encode_masked(encoder: nn.Module, x: torch.Tensor, noise: torch.Tensor,
                  mask_ratio: float = MASK_RATIO) -> EncodedLeads:
    """Per-lead encoding of ``x`` ``[B, 12, T]`` at ``mask_ratio`` with masks ranked by ``noise`` ``[B, 12, 45]``."""
    if getattr(encoder, "num_leads", 1) != 1:
        raise ValueError("the MGC runs on the anchor's per-lead encoder (num_leads=1)")
    b, c, _ = x.shape
    with explicit_mask_noise(encoder, noise.reshape(b * c, 1, -1)):
        return encode_per_lead_tokens(encoder, x, mask_ratio)


def decoder_features(encoder: nn.Module, enc: EncodedLeads) -> torch.Tensor:
    """``[B, 12, 45, D]``: the decoder's ``decoder_norm`` output at every patch position.

    That is ``forward_decoder`` minus its final ``decoder_head`` (the anchor's
    MSE predictor is ``decoder_head(z)``). Captured with a forward hook so the
    anchor's decoder code path is used as is.
    """
    captured: list[torch.Tensor] = []
    handle = encoder.decoder_norm.register_forward_hook(lambda _m, _i, out: captured.append(out))
    try:
        decode_per_lead_tokens(encoder, enc)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"expected one decoder_norm call (per-lead decoder), got {len(captured)}")
    z = captured[0][:, 1:-1, :]  # drop the two SEP positions: [(B*12), 45, D]
    b, c = enc.mask.shape[:2]
    return z.reshape(b, c, z.shape[1], z.shape[2])


# ---------------------------------------------------------------------------
# Noise schedule
# ---------------------------------------------------------------------------


def alpha_bar(tau: torch.Tensor) -> torch.Tensor:
    """Cosine schedule: ``cos^2(pi tau / 2)``; tau=0 is clean, tau=1 pure noise."""
    return torch.cos(0.5 * math.pi * tau) ** 2


def noise_level_embedding(tau: torch.Tensor, dim: int = 256, scale: float = 1000.0) -> torch.Tensor:
    """Sinusoidal embedding of a continuous noise level.

    The cDDPM ``PositionalEncoding`` (ours; DeScoD/WaveGrad style) embeds the
    raw level in (0, 1], which resolves it poorly; the ``scale`` maps tau to the
    usual 0..1000 step range (R3 section 3).
    """
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / half)
    a = (tau.float() * scale)[:, None] * freqs[None, :]
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


# ---------------------------------------------------------------------------
# The head
# ---------------------------------------------------------------------------


def _modulate(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return h * (1 + scale) + shift


class _ResBlock(nn.Module):
    """MAR's AdaLN residual block: ``h + gate * MLP(LN(h) * (1 + scale) + shift)``."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))

    def modulation(self, c: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(self.ada(c).chunk(3, dim=-1))

    def forward(self, h: torch.Tensor, mod: tuple[torch.Tensor, ...]) -> torch.Tensor:
        shift, scale, gate = mod
        return h + gate * self.mlp(_modulate(self.norm(h), shift, scale))


class _Final(nn.Module):
    def __init__(self, width: int, out: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.linear = nn.Linear(width, out)

    def modulation(self, c: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(self.ada(c).chunk(2, dim=-1))

    def forward(self, h: torch.Tensor, mod: tuple[torch.Tensor, ...]) -> torch.Tensor:
        shift, scale = mod
        return self.linear(_modulate(self.norm(h), shift, scale))


class PatchHead(nn.Module):
    """Per-patch class-conditional head on decoder features.

    ``kind="diffusion"``: ``forward(x_t, tau, z, y, lead) -> eps_hat`` (MAR
    ``SimpleMLPAdaLN`` structure: the trunk reads ``x_t``, AdaLN reads
    ``z + noise level + lead + class``). ``kind="gauss"``: ``forward(None, None,
    z, y, lead) -> mu_y(z)``; the trunk reads a projection of ``z`` and AdaLN
    reads ``z + lead + class``. The anchor is a per-lead encoder with one shared
    lead embedding, so ``z`` does not say which lead a patch comes from; the
    12-way lead embedding (``n_leads > 0``; label-free, fixed per channel) lets
    the class-conditional density be lead-specific (R4 fact 3). AdaLN
    modulations and the output layer start at zero (MAR / DiT).
    """

    def __init__(self, kind: str = "diffusion", *, patch: int = PATCH, z_dim: int = Z_DIM, width: int = 1024,
                 depth: int = 3, n_classes: int = 3, t_dim: int = 256, n_leads: int = N_LEADS) -> None:
        super().__init__()
        if kind not in HEAD_KINDS:
            raise ValueError(f"kind must be one of {HEAD_KINDS}, got {kind!r}")
        self.kind, self.patch, self.z_dim, self.width, self.depth = kind, patch, z_dim, width, depth
        self.n_classes, self.t_dim, self.n_leads = n_classes, t_dim, n_leads
        self.z_proj = nn.Linear(z_dim, width)
        self.y_emb = nn.Embedding(n_classes, width)
        self.lead_emb = nn.Embedding(n_leads, width) if n_leads > 0 else None
        if kind == "diffusion":
            self.in_proj = nn.Linear(patch, width)
            self.t_mlp = nn.Sequential(nn.Linear(t_dim, width), nn.SiLU(), nn.Linear(width, width))
        else:
            self.in_proj = nn.Linear(z_dim, width)
        self.blocks = nn.ModuleList(_ResBlock(width) for _ in range(depth))
        self.final = _Final(width, patch)
        self._init_weights()

    def spec(self) -> dict[str, Any]:
        return {"kind": self.kind, "patch": self.patch, "z_dim": self.z_dim, "width": self.width,
                "depth": self.depth, "n_classes": self.n_classes, "t_dim": self.t_dim, "n_leads": self.n_leads}

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.y_emb.weight, std=0.02)
        if self.lead_emb is not None:
            nn.init.normal_(self.lead_emb.weight, std=0.02)
        if self.kind == "diffusion":
            for lin in (self.t_mlp[0], self.t_mlp[2]):
                nn.init.normal_(lin.weight, std=0.02)
        for blk in self.blocks:
            nn.init.zeros_(blk.ada[-1].weight)
            nn.init.zeros_(blk.ada[-1].bias)
        nn.init.zeros_(self.final.ada[-1].weight)
        nn.init.zeros_(self.final.ada[-1].bias)
        nn.init.zeros_(self.final.linear.weight)
        nn.init.zeros_(self.final.linear.bias)

    # -- pieces, so the scorer can share work between classes and signs ----

    def base_condition(self, z: torch.Tensor, tau: Optional[torch.Tensor] = None,
                       lead: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The class-free part of the AdaLN condition."""
        c = self.z_proj(z)
        if self.lead_emb is not None:
            if lead is None:
                raise ValueError("this head was built with a lead embedding; pass lead")
            c = c + self.lead_emb(lead).to(c.dtype)
        if self.kind == "diffusion":
            if tau is None:
                raise ValueError("the diffusion head needs tau")
            c = c + self.t_mlp(noise_level_embedding(tau, self.t_dim).to(c.dtype))
        return c

    def class_condition(self, base: torch.Tensor, y: torch.Tensor | int) -> torch.Tensor:
        if isinstance(y, int):
            return base + self.y_emb.weight[y].to(base.dtype)
        return base + self.y_emb(y).to(base.dtype)

    def modulations(self, c: torch.Tensor) -> list[tuple[torch.Tensor, ...]]:
        return [blk.modulation(c) for blk in self.blocks] + [self.final.modulation(c)]

    def trunk(self, inp: torch.Tensor, mods: list[tuple[torch.Tensor, ...]]) -> torch.Tensor:
        h = self.in_proj(inp)
        for blk, mod in zip(self.blocks, mods[:-1], strict=True):
            h = blk(h, mod)
        return self.final(h, mods[-1])

    def forward(self, xt: Optional[torch.Tensor], tau: Optional[torch.Tensor], z: torch.Tensor,
                y: torch.Tensor | int, lead: Optional[torch.Tensor] = None) -> torch.Tensor:
        c = self.class_condition(self.base_condition(z, tau, lead), y)
        inp = xt if self.kind == "diffusion" else z
        if inp is None:
            raise ValueError("the diffusion head needs x_t")
        return self.trunk(inp, self.modulations(c))


def build_head(spec: dict[str, Any]) -> PatchHead:
    spec = dict(spec)
    spec.setdefault("n_leads", 0)  # heads saved before the lead embedding existed have none
    return PatchHead(spec.pop("kind"), **spec)


# ---------------------------------------------------------------------------
# Per-token log-likelihood-ratio estimates
# ---------------------------------------------------------------------------


def noisy(x0: torch.Tensor, tau: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    ab = alpha_bar(tau)[:, None].to(x0.dtype)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps


def mc_llr(eps_pred: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor], x0: torch.Tensor,
           tau: torch.Tensor, eps: torch.Tensor, *, antithetic: bool = True,
           eps_class0: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Reference Monte-Carlo estimate of the per-token log-ratio (the definition; used by the tests).

    ``eps_pred(x_t, tau, y)`` is the noise prediction for class ``y``. One draw
    gives ``0.5 * mean_d(||e - eps_pred(x_t(e), tau, 0)||^2 - ||e - eps_pred(x_t(e), tau, 1)||^2)``;
    with ``antithetic`` the draw with ``e = eps`` is averaged with its partner
    ``e = -eps``. ``eps_class0`` replaces the noise of class 0 by an independent
    draw -- the estimator *without* common random numbers, which exists only
    so that its variance can be compared.
    """
    def one(e1: torch.Tensor, e0: torch.Tensor) -> torch.Tensor:
        err0 = ((e0 - eps_pred(noisy(x0, tau, e0), tau, NEG)) ** 2).mean(-1)
        err1 = ((e1 - eps_pred(noisy(x0, tau, e1), tau, POS)) ** 2).mean(-1)
        return 0.5 * (err0 - err1)

    e0 = eps if eps_class0 is None else eps_class0
    d = one(eps, e0)
    if antithetic:
        d = 0.5 * (d + one(-eps, -e0))
    return d


def diffusion_token_llr(head: PatchHead, x0: torch.Tensor, z: torch.Tensor, tau: torch.Tensor,
                        eps: torch.Tensor, lead: Optional[torch.Tensor] = None) -> torch.Tensor:
    """:func:`mc_llr` (antithetic, common random numbers) for a :class:`PatchHead`, computed efficiently.

    The class-free condition is computed once per token, the AdaLN
    modulations once per (token, class) and shared by both signs of the
    antithetic pair. ``tests/test_mgc.py`` asserts equality with :func:`mc_llr`.
    Returns float32 ``[N]``.
    """
    base = head.base_condition(z, tau, lead)
    xt = (noisy(x0, tau, eps), noisy(x0, tau, -eps))
    err = []
    for y in (NEG, POS):
        mods = head.modulations(head.class_condition(base, y))
        err.append([((sgn * eps - head.trunk(xt_s, mods).float()) ** 2).mean(-1)
                    for sgn, xt_s in zip((1.0, -1.0), xt, strict=True)])
    d_plus = 0.5 * (err[0][0] - err[1][0])
    d_minus = 0.5 * (err[0][1] - err[1][1])
    return 0.5 * (d_plus + d_minus)


def gauss_token_llr(head: PatchHead, x0: torch.Tensor, z: torch.Tensor,
                    lead: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``0.5 * mean_d(||x0 - mu_0(z)||^2 - ||x0 - mu_1(z)||^2)``: the fixed-variance Gaussian log-ratio."""
    base = head.base_condition(z, None, lead)
    err = [((x0 - head.trunk(z, head.modulations(head.class_condition(base, y))).float()) ** 2).mean(-1)
           for y in (NEG, POS)]
    return 0.5 * (err[0] - err[1])


def token_loss(head: PatchHead, x0: torch.Tensor, z: torch.Tensor, y: torch.Tensor, gen: torch.Generator,
               *, draws: int = 2, label_dropout: float = 0.15, lead: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Training loss on selected tokens (``x0`` ``[N, 50]`` float32, ``z`` ``[N, D]``, ``y`` ``[N]`` long).

    Label dropout replaces a token's class by the null class with probability
    ``label_dropout`` (so the head also learns ``p(x_M | x_V)`` and is
    regularised against replaying the positives). Diffusion: ``draws`` noise
    levels per token (MAR's diffusion batch multiplier), tau uniform over the
    whole range (the ELBO needs every level), eps-prediction MSE. Gauss: MSE of
    the class mean.
    """
    dev = x0.device
    drop = torch.rand(y.shape, generator=gen, device=dev) < label_dropout
    y = torch.where(drop, torch.full_like(y, NULL_CLASS), y)
    if head.kind == "gauss":
        return ((head(None, None, z, y, lead).float() - x0) ** 2).mean()
    x0r, zr, yr = x0.repeat(draws, 1), z.repeat(draws, 1), y.repeat(draws)
    lr_ = None if lead is None else lead.repeat(draws)
    tau = TAU_MIN + (TAU_MAX - TAU_MIN) * torch.rand(x0r.shape[0], generator=gen, device=dev)
    eps = torch.randn(x0r.shape, generator=gen, device=dev)
    pred = head(noisy(x0r, tau, eps), tau, zr, yr, lr_)
    return ((pred.float() - eps) ** 2).mean()


# ---------------------------------------------------------------------------
# Frozen features of one batch
# ---------------------------------------------------------------------------


@dataclass
class MaskedBatch:
    """Selected tokens of one masked forward: ``x0`` ``[N, 50]``, ``z`` ``[N, D]``, and their coordinates."""

    x0: torch.Tensor
    z: torch.Tensor
    rec: torch.Tensor   # index of the record in the (repeated) batch
    lead: torch.Tensor
    patch: torch.Tensor
    n_scored_per_record: torch.Tensor


@torch.no_grad()
def masked_tokens(encoder: nn.Module, x: torch.Tensor, u: torch.Tensor, *, amp: bool = True,
                  mask_ratio: float = MASK_RATIO) -> MaskedBatch:
    """Encode ``x`` ``[B, 12, T]`` under masks ranked by ``u`` ``[B, 12, 45]`` and select the scored tokens."""
    in_support = support_patches(x)
    noise = support_rank_noise(u, in_support)
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp and x.device.type == "cuda"):
        enc = encode_masked(encoder, x, noise, mask_ratio)
        z = decoder_features(encoder, enc)
    P = patchify(x)
    sel = scored_patches(P, enc.mask, in_support)
    rec, lead, patch = sel.nonzero(as_tuple=True)
    return MaskedBatch(P[rec, lead, patch], z[rec, lead, patch], rec, lead, patch, sel.sum(dim=(1, 2)))


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@dataclass
class ScoreConfig:
    #: Masks per record (each gives one antithetic eps pair per scored patch).
    masks: int = 16
    #: Records per forward (``records * masks`` masked copies go through the encoder at once) ...
    records_per_batch: int = 32
    #: ... unless ``masked_copies`` is set: then ``max(1, masked_copies // masks)`` records per forward,
    #: so peak memory does not grow when the stability rule raises the mask count.
    masked_copies: Optional[int] = None
    #: Tokens per head call.
    token_chunk: int = 65536
    #: ``stratified``: mask k's tau lies in [k/K, (k+1)/K) of the range (a patch masked in every
    #: mask sees every stratum); ``iid``: tau ~ U(TAU_MIN, TAU_MAX).
    tau_sampling: str = "stratified"
    #: Noise-band diagnostic: tau band edges (R3 D2 "noise-band knob").
    tau_bands: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    amp: bool = True
    num_workers: int = 4


class _Rows(torch.utils.data.Dataset):
    """``[12, 2250]`` float32 per cache row (leads first)."""

    def __init__(self, signals_path: Path | str, n_rows: int) -> None:
        self.path, self.n_rows = str(signals_path), int(n_rows)
        self._mm: Optional[np.memmap] = None

    def __len__(self) -> int:
        return self.n_rows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.float32, mode="r", shape=(self.n_rows, SEQ_LEN, N_LEADS))
        return torch.from_numpy(np.ascontiguousarray(np.asarray(self._mm[int(idx)]).T)), int(idx)


def _chunks(rows: np.ndarray, size: int) -> list[list[int]]:
    rows = np.asarray(rows, dtype=np.int64)
    return [rows[i:i + size].tolist() for i in range(0, len(rows), size)]


def record_draws(records: Sequence[str], masks: int, *, pass_seed: int, device: torch.device,
                 diffusion: bool, tau_sampling: str = "stratified") -> dict[str, torch.Tensor]:
    """Per-record Monte-Carlo draws, each record from its own seeded generator.

    ``u`` ``[B, K, 12, 45]`` ranks the patches for masking, ``tau`` ``[B, K, 12,
    45]`` is the noise level of each patch in each mask, ``eps`` ``[B, K, 12, 45,
    50]`` its noise. A record's draws depend only on its id, ``pass_seed`` and
    ``masks`` -- never on the batch it is scored in.
    """
    gen = torch.Generator(device=device)
    u, tau, eps = [], [], []
    for r in records:
        gen.manual_seed(record_pass_seed(r, pass_seed))
        u.append(torch.rand((masks, N_LEADS, N_PATCHES), generator=gen, device=device))
        if diffusion:
            t = torch.rand((masks, N_LEADS, N_PATCHES), generator=gen, device=device)
            if tau_sampling == "stratified":
                t = (torch.arange(masks, device=device, dtype=t.dtype)[:, None, None] + t) / masks
            elif tau_sampling != "iid":
                raise ValueError(f"unknown tau_sampling {tau_sampling!r}")
            tau.append(TAU_MIN + (TAU_MAX - TAU_MIN) * t)
            eps.append(torch.randn((masks, N_LEADS, N_PATCHES, PATCH), generator=gen, device=device))
    out = {"u": torch.stack(u)}
    if diffusion:
        out["tau"] = torch.stack(tau)
        out["eps"] = torch.stack(eps)
    return out


@torch.no_grad()
def score_batch(encoder: nn.Module, head: PatchHead, x: torch.Tensor, records: Sequence[str],
                cfg: ScoreConfig, *, pass_seed: int = 0, masks: Optional[int] = None) -> dict[str, np.ndarray]:
    """Per-lead log-ratio sums/counts (and noise-band sums/counts) for one batch of records.

    ``x`` ``[B, 12, T]`` on the encoder's device. Returns numpy arrays:
    ``sum``/``sq``/``n`` ``[B, 12]`` and ``band_sum``/``band_n`` ``[B, n_bands]``.
    """
    K = int(masks or cfg.masks)
    dev = x.device
    b = x.shape[0]
    diffusion = head.kind == "diffusion"
    draws = record_draws(records, K, pass_seed=pass_seed, device=dev, diffusion=diffusion,
                         tau_sampling=cfg.tau_sampling)
    xr = x.repeat_interleave(K, dim=0)  # [B*K, 12, T]; copy j*K + k is record j under mask k
    mb = masked_tokens(encoder, xr, draws["u"].reshape(b * K, N_LEADS, N_PATCHES), amp=cfg.amp)
    rec = mb.rec // K
    kk = mb.rec % K
    n_tok = mb.x0.shape[0]
    d = torch.empty(n_tok, device=dev, dtype=torch.float32)
    tau_tok = draws["tau"][rec, kk, mb.lead, mb.patch] if diffusion else None
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=cfg.amp and dev.type == "cuda"):
        for s in range(0, n_tok, cfg.token_chunk):
            sl = slice(s, s + cfg.token_chunk)
            if diffusion:
                eps = draws["eps"][rec[sl], kk[sl], mb.lead[sl], mb.patch[sl]]
                d[sl] = diffusion_token_llr(head, mb.x0[sl], mb.z[sl], tau_tok[sl], eps, mb.lead[sl]).float()
            else:
                d[sl] = gauss_token_llr(head, mb.x0[sl], mb.z[sl], mb.lead[sl]).float()
    idx = rec * N_LEADS + mb.lead
    tot = torch.zeros(b * N_LEADS, device=dev, dtype=torch.float64)
    sq = torch.zeros_like(tot)
    cnt = torch.zeros_like(tot)
    d64 = d.double()
    tot.index_add_(0, idx, d64)
    sq.index_add_(0, idx, d64 * d64)
    cnt.index_add_(0, idx, torch.ones_like(d64))
    nb = len(cfg.tau_bands) - 1
    bsum = torch.zeros(b * nb, device=dev, dtype=torch.float64)
    bcnt = torch.zeros_like(bsum)
    if diffusion:
        edges = torch.tensor(cfg.tau_bands[1:-1], device=dev, dtype=tau_tok.dtype)
        band = torch.bucketize(tau_tok, edges, right=True)
        bidx = rec * nb + band
        bsum.index_add_(0, bidx, d64)
        bcnt.index_add_(0, bidx, torch.ones_like(d64))
    return {"sum": tot.view(b, N_LEADS).cpu().numpy(), "sq": sq.view(b, N_LEADS).cpu().numpy(),
            "n": cnt.view(b, N_LEADS).cpu().numpy(),
            "band_sum": bsum.view(b, nb).cpu().numpy(), "band_n": bcnt.view(b, nb).cpu().numpy()}


def record_scores(parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-lead means ``llr`` ``[N, 12]``, the record score (mean over leads with scored terms)
    and the Monte-Carlo standard error of the record score."""
    n = parts["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        llr = np.where(n > 0, parts["sum"] / np.maximum(n, 1), np.nan)
        var = np.where(n > 1, (parts["sq"] - n * np.nan_to_num(llr) ** 2) / np.maximum(n - 1, 1), np.nan)
        lead_se2 = var / np.maximum(n, 1)
        have = n > 0
        n_leads = have.sum(axis=1)
        score = np.where(n_leads > 0, np.nansum(llr, axis=1) / np.maximum(n_leads, 1), 0.0)
        se = np.sqrt(np.nansum(np.where(have, lead_se2, 0.0), axis=1)) / np.maximum(n_leads, 1)
        band = np.where(parts["band_n"] > 0, parts["band_sum"] / np.maximum(parts["band_n"], 1), np.nan)
    return {"llr": llr, "score": score, "mc_se": se, "band": band}


def score_rows(encoder: nn.Module, head: PatchHead, signals_path: Path | str, n_cache_rows: int,
               rows: np.ndarray, records: Sequence[str], cfg: ScoreConfig, *, device: torch.device,
               pass_seed: int = 0, masks: Optional[int] = None, verbose: bool = False) -> pd.DataFrame:
    """Score cache ``rows`` (``records[i]`` is the id of ``rows[i]``); one row per record.

    Columns: ``row``, ``record``, ``score`` (mean over leads of the per-lead
    mean log-ratio), ``mc_se``, ``llr_0..llr_11``, ``n_0..n_11`` (scored
    terms per lead) and, for the diffusion head, ``band_0..`` (record-level
    mean log-ratio within each tau band).
    """
    rows = np.asarray(rows, dtype=np.int64)
    rec_of = dict(zip(rows.tolist(), [str(r) for r in records], strict=True))
    order = np.argsort(rows, kind="stable")
    ds = _Rows(signals_path, n_cache_rows)
    k_eff = int(masks or cfg.masks)
    rpb = max(1, int(cfg.masked_copies) // k_eff) if cfg.masked_copies else int(cfg.records_per_batch)
    loader = torch.utils.data.DataLoader(ds, batch_sampler=_chunks(rows[order], rpb),
                                         num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                                         persistent_workers=False)
    parts: dict[str, list] = {k: [] for k in ("sum", "sq", "n", "band_sum", "band_n")}
    got_rows: list[np.ndarray] = []
    head_was = head.training
    head.eval()
    t0, done = time.time(), 0
    for x, r in loader:
        x = x.to(device, non_blocking=True)
        r = r.numpy()
        out = score_batch(encoder, head, x, [rec_of[int(i)] for i in r], cfg, pass_seed=pass_seed, masks=masks)
        for k in parts:
            parts[k].append(out[k])
        got_rows.append(r)
        done += len(r)
        if verbose and (len(got_rows) % 200 == 0):
            el = time.time() - t0
            print(f"[mgc] scored {done}/{len(rows)} records, {done / max(el, 1e-9):.1f} rec/s", flush=True)
    head.train(head_was)
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    sc = record_scores(cat)
    rr = np.concatenate(got_rows)
    df = pd.DataFrame({"row": rr, "record": [rec_of[int(i)] for i in rr], "score": sc["score"],
                       "mc_se": sc["mc_se"]})
    for lead in range(N_LEADS):
        df[f"llr_{lead}"] = sc["llr"][:, lead]
        df[f"n_{lead}"] = cat["n"][:, lead].astype(np.int32)
    if head.kind == "diffusion":
        for i in range(sc["band"].shape[1]):
            df[f"band_{i}"] = sc["band"][:, i]
            df[f"band_n_{i}"] = cat["band_n"][:, i].astype(np.int32)
    df.attrs["seconds"] = time.time() - t0
    return df


# ---------------------------------------------------------------------------
# Selection metrics (inner fold only; never a reported number)
# ---------------------------------------------------------------------------


def selection_metrics(frame: pd.DataFrame, *, permutations: int = 200, seed: int = 0) -> dict[str, float]:
    """Inner-fold statistics for early stopping and the fusion weight.

    ``frame`` holds validation rows with ``label``, ``score``, ``source``,
    ``duration_s``, ``near_normal_six``, ``normal_ecg``, ``age_band``, ``sex``.
    All metrics come from ``src.eval.metrics``:

    * ``da_p2_near_normal`` (the selection statistic): P2 near-normal TPR@5%
      (six-label definition: all negatives + near-normal positives) after the
      S1.8 offset removal, the short-minus-long mean score of the frame's own
      CODE-15% negatives subtracted from every short record. The duration-aware
      ``L2`` construction would leave only ~110-156 near-normal positives per
      inner fold, too few to select on.
    * guards / context: ``auroc``, ``tpr_at_5``, ``p2_near_normal`` (raw),
      ``p2n_near_normal``, ``l2_p2_near_normal`` (point estimate of the L2
      construction), ``l2_hard``, ``p5_worst_group``, ``da_offset``.
    """
    from src.compass import duration as D
    from src.compass import p2_near_normal as P2
    from src.compass import p5_worst_group as P5
    from src.eval import metrics as M

    f = frame.reset_index(drop=True)
    lab = f["label"].to_numpy(dtype=np.float64)
    sco = f["score"].to_numpy(dtype=np.float64)
    tpr = lambda l, s: float(M.challenge_score(l, s, num_permutations=permutations))  # noqa: E731
    out: dict[str, float] = {"auroc": float(M.auroc(lab, sco)), "tpr_at_5": tpr(lab, sco)}
    part = P2.partition(f, "six")
    m = part.eval_near_normal
    out["p2_near_normal"] = tpr(lab[m], sco[m]) if part.near_normal_pos.sum() else float("nan")
    partn = P2.partition(f, "normal_ecg")
    mn = partn.eval_near_normal
    out["p2n_near_normal"] = tpr(lab[mn], sco[mn]) if partn.near_normal_pos.sum() else float("nan")
    off = D.training_offset(f)
    if off is not None and part.near_normal_pos.sum():
        adj = D.adjusted(f, off["offset"])["score"].to_numpy(dtype=np.float64)
        out["da_offset"] = float(off["offset"])
        out["da_p2_near_normal"] = tpr(lab[m], adj[m])
        out["da_p2n_near_normal"] = tpr(lab[mn], adj[mn]) if partn.near_normal_pos.sum() else float("nan")
    else:
        out["da_offset"] = out["da_p2_near_normal"] = out["da_p2n_near_normal"] = float("nan")
    long = f[D.long_mask(f)].reset_index(drop=True)
    if len(long):
        pl = P2.partition(long, "six")
        llab = long["label"].to_numpy(dtype=np.float64)
        code_neg = (llab == 0) & (long["source"].to_numpy() == CODE)
        for name, pos in (("l2_p2_near_normal", pl.near_normal_pos), ("l2_hard", llab == 1)):
            cons = D.construct(long, pos, code_neg, prevalence=D.PREVALENCE, n_replicates=D.N_REPLICATES)
            if cons is None or cons.n_pos < 5:
                out[name] = float("nan")
                continue
            vals = [tpr(llab[idx], long["score"].to_numpy(dtype=np.float64)[idx])
                    for idx in cons.point_frames(D.set_seed(seed, name))]
            out[name] = float(np.mean(vals))
    grp = P5.groups(f)
    keep, _ = P5.eligible_mask(lab, grp, min_positives=5, min_negatives=5)
    if keep.any():
        w, _, _ = M.worst_group(lab[keep], sco[keep], grp[keep], metric=tpr, min_positives=5)
        out["p5_worst_group"] = float(w)
    else:
        out["p5_worst_group"] = float("nan")
    return out


#: The statistic early stopping and the fusion weight maximise (pre-declared in configs/s4x/mgc.yaml).
SELECT_KEY = "da_p2_near_normal"


def _provenance_diagnostics(frame: pd.DataFrame) -> dict[str, float]:
    """Logged per epoch, never selected on: the CODE-15%-only AUROC and each source's mean score
    minus the CODE-15% negatives' (does the score separate classes, or corpora?)."""
    from src.eval import metrics as M

    lab = frame["label"].to_numpy(dtype=np.float64)
    sco = frame["score"].to_numpy(dtype=np.float64)
    src = frame["source"].to_numpy()
    out: dict[str, float] = {}
    code = src == CODE
    if code.any() and len(np.unique(lab[code])) == 2:
        out["auroc_code"] = float(M.auroc(lab[code], sco[code]))
    ref = sco[code & (lab == 0)].mean() if (code & (lab == 0)).any() else np.nan
    sd = sco.std() if sco.std() > 0 else 1.0
    for name, m in (("code_pos", code & (lab == 1)), ("ptbxl", src == "PTB-XL"), ("samitrop", src == "SaMi-Trop")):
        out[f"mean_{name}_minus_code_neg_sd"] = float((sco[m].mean() - ref) / sd) if m.any() else float("nan")
    return out


# ---------------------------------------------------------------------------
# Fusion with the anchor head
# ---------------------------------------------------------------------------


@dataclass
class Standardiser:
    """Per-lead z-score of the log-ratios, their mean over leads, and a final z-score (training rows only)."""

    lead_mean: np.ndarray
    lead_std: np.ndarray
    rec_mean: float
    rec_std: float

    @classmethod
    def fit(cls, llr: np.ndarray) -> "Standardiser":
        mu = np.nanmean(llr, axis=0)
        sd = np.nanstd(llr, axis=0, ddof=1)
        sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
        s = cls(mu, sd, 0.0, 1.0)._lead_mean(llr)
        rs = float(np.nanstd(s, ddof=1))
        return cls(mu, sd, float(np.nanmean(s)), rs if rs > 1e-12 else 1.0)

    def _lead_mean(self, llr: np.ndarray) -> np.ndarray:
        z = (llr - self.lead_mean[None, :]) / self.lead_std[None, :]
        have = np.isfinite(z)
        return np.where(have.any(axis=1), np.nansum(z, axis=1) / np.maximum(have.sum(axis=1), 1), 0.0)

    def __call__(self, llr: np.ndarray) -> np.ndarray:
        return (self._lead_mean(llr) - self.rec_mean) / self.rec_std

    def to_json(self) -> dict[str, Any]:
        return {"lead_mean": self.lead_mean.tolist(), "lead_std": self.lead_std.tolist(),
                "rec_mean": self.rec_mean, "rec_std": self.rec_std}


def choose_alpha(frame: pd.DataFrame, anchor: np.ndarray, gen: np.ndarray, alphas: Sequence[float], *,
                 tolerance: float = 0.01, permutations: int = 200, seed: int = 0) -> dict[str, Any]:
    """The fusion weight: ``score = anchor + alpha * gen`` on the inner fold.

    ``alpha`` maximises :data:`SELECT_KEY` among the weights whose inner-fold
    P5 worst group and AUROC are not more than ``tolerance`` below alpha = 0
    (the S4X guards, applied to selection). alpha = 0 is always admissible, so
    the arm cannot lose to its anchor component on the inner fold by
    construction; ties go to the smaller weight.
    """
    alphas = sorted({float(a) for a in alphas} | {0.0})
    table = []
    for a in alphas:
        f = frame.assign(score=np.asarray(anchor, dtype=np.float64) + a * np.asarray(gen, dtype=np.float64))
        table.append({"alpha": a, **selection_metrics(f, permutations=permutations, seed=seed)})
    base = next(r for r in table if r["alpha"] == 0.0)

    def within(r: dict, key: str) -> bool:
        return (not np.isfinite(base[key])) or (np.isfinite(r[key]) and r[key] >= base[key] - tolerance)

    ok = [r for r in table if r["alpha"] == 0.0 or (within(r, "p5_worst_group") and within(r, "auroc"))]
    best = max(ok, key=lambda r: (np.nan_to_num(r[SELECT_KEY], nan=-np.inf), -r["alpha"]))
    return {"alpha": best["alpha"], "table": table, "tolerance": tolerance, "select_key": SELECT_KEY,
            "admissible": [r["alpha"] for r in ok]}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    head_kind: str = "diffusion"
    width: int = 1024
    depth: int = 3
    batch_records: int = 64
    draws_per_token: int = 2
    label_dropout: float = 0.15
    lr: float = 1e-4
    weight_decay: float = 0.05
    warmup_steps: int = 500
    #: Records drawn (balanced by class, with replacement) per epoch.
    samples_per_epoch: int = 150_000
    max_epochs: int = 12
    #: Early stopping on the inner fold's :data:`SELECT_KEY`: stop after ``patience`` epochs without
    #: improvement, but never before ``min_epochs`` (the class-conditional signal emerges slowly).
    patience: int = 3
    min_epochs: int = 0
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    #: Masks per record when scoring the inner fold after each epoch.
    val_masks: int = 2
    #: Fraction of the inner fold scored after each epoch (seeded, the same rate in both classes, so the
    #: prevalence is the fold's). The fusion weight is chosen later on the whole inner fold.
    val_fraction: float = 1.0
    #: Permutations of the official scorer inside the per-epoch selection metrics (ties only).
    val_permutations: int = 50
    num_workers: int = 6
    amp: bool = True
    #: Stop after this many optimiser steps (smoke runs); ``None`` = no limit.
    max_steps: Optional[int] = None
    #: Restrict the training rows to these sources (R3's CODE-only control).
    train_sources: Optional[list] = None

    @classmethod
    def from_dict(cls, d: Optional[dict[str, Any]]) -> "TrainConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown TrainConfig field(s): {sorted(unknown)}")
        return cls(**d)


class _RowSampler(torch.utils.data.Sampler):
    """Balanced (1/count(class)) draws with replacement over ``rows``; seeded per epoch."""

    def __init__(self, rows: np.ndarray, labels: np.ndarray, n: int, seed: int) -> None:
        self.rows = np.asarray(rows, dtype=np.int64)
        lab = np.asarray(labels, dtype=np.int64)
        counts = np.bincount(lab, minlength=2).astype(np.float64)
        if (counts == 0).any():
            raise ValueError("balanced sampling needs both classes in the training rows")
        self.weights = torch.as_tensor(1.0 / counts[lab], dtype=torch.double)
        self.n, self.seed, self.epoch = int(n), int(seed), 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        idx = torch.multinomial(self.weights, self.n, replacement=True, generator=g).numpy()
        return iter(self.rows[idx].tolist())

    def __len__(self) -> int:
        return self.n


class EMA:
    """Exponential moving average of the head's parameters (scored and selected with these weights)."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_p = list(self.shadow.parameters())
        cur_p = list(model.parameters())
        torch._foreach_mul_(ema_p, self.decay)
        torch._foreach_add_(ema_p, cur_p, alpha=1.0 - self.decay)


def train_head(encoder: nn.Module, signals_path: Path | str, n_cache_rows: int, meta: pd.DataFrame,
               rows: dict[str, np.ndarray], cfg: TrainConfig, seed: int, device: torch.device, out_dir: Path,
               *, score_cfg: Optional[ScoreConfig] = None, val_rows: Optional[np.ndarray] = None,
               verbose: bool = True) -> dict[str, Any]:
    """Fit the head on ``rows["train"]`` with early stopping on ``val_rows`` (default ``rows["val"]``).

    Writes ``out_dir/head.pt`` (the selected EMA weights), ``train_log.json``
    and returns the log. The encoder is frozen (no gradient) and runs in bf16.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    labels_all = meta["label"].to_numpy()
    tr = np.asarray(rows["train"], dtype=np.int64)
    y_tr = labels_all[tr].astype(np.int64)
    val_rows = np.asarray(rows["val"] if val_rows is None else val_rows, dtype=np.int64)
    if cfg.val_fraction < 1.0:
        vr = np.random.default_rng([int(seed), 31337])
        lab_v = labels_all[val_rows]
        keep = np.concatenate([vr.choice(val_rows[lab_v == c], size=int(round(cfg.val_fraction * (lab_v == c).sum())),
                                         replace=False) for c in (0.0, 1.0)])
        val_rows = np.sort(keep)
    z_dim = int(encoder.decoder_head.in_features)  # the decoder width (768 for the anchor)
    head = PatchHead(cfg.head_kind, z_dim=z_dim, width=cfg.width, depth=cfg.depth).to(device)
    ema = EMA(head, cfg.ema_decay)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    warm = max(int(cfg.warmup_steps), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    sampler = _RowSampler(tr, y_tr, cfg.samples_per_epoch, seed)
    loader = torch.utils.data.DataLoader(_Rows(signals_path, n_cache_rows), batch_size=cfg.batch_records,
                                         sampler=sampler, num_workers=cfg.num_workers,
                                         pin_memory=device.type == "cuda", drop_last=True,
                                         persistent_workers=cfg.num_workers > 0)
    lab_t = torch.as_tensor(np.nan_to_num(labels_all, nan=0).astype(np.int64), device=device)
    gen = torch.Generator(device=device)
    score_cfg = score_cfg or ScoreConfig()
    vmeta = meta.iloc[val_rows]
    log: dict[str, Any] = {"config": asdict(cfg), "seed": seed, "n_train": int(len(tr)),
                           "n_train_pos": int(y_tr.sum()), "n_val": int(len(val_rows)), "epochs": [],
                           "head_spec": head.spec(), "n_head_params": int(sum(p.numel() for p in head.parameters()))}
    best, best_state, bad, step, start_epoch = -np.inf, None, 0, 0, 0
    t_start = time.time()
    ckpt_path = out_dir / "ckpt.pt"
    if ckpt_path.is_file():  # resume after an interruption (the interrupted epoch restarts from its beginning)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["train_config"] != asdict(cfg) or ck["seed"] != seed:
            raise RuntimeError(f"{ckpt_path} was written by a different configuration or seed; remove it to restart")
        head.load_state_dict(ck["head"])
        ema.shadow.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best, best_state, bad, step = ck["best"], ck["best_state"], ck["bad"], ck["step"]
        start_epoch, log = ck["epoch"] + 1, ck["log"]
        log.setdefault("resumed_at_epoch", []).append(start_epoch)
        t_start -= float(ck.get("seconds", 0.0))
        if verbose:
            print(f"[mgc] resumed from {ckpt_path} at epoch {start_epoch}", flush=True)
    stop = bool(start_epoch and log.get("stopped"))
    for epoch in range(start_epoch, 0 if stop else cfg.max_epochs):
        sampler.set_epoch(epoch)
        gen.manual_seed(seed * 1_000_003 + epoch)
        head.train()
        t_ep, n_tok, n_steps_ep = time.time(), 0, 0
        loss_sum = torch.zeros((), device=device)
        recent: list[torch.Tensor] = []
        for x, r in loader:
            x = x.to(device, non_blocking=True)
            y_rec = lab_t[r.to(device)]
            u = torch.rand((x.shape[0], N_LEADS, N_PATCHES), generator=gen, device=device)
            mb = masked_tokens(encoder, x, u, amp=cfg.amp)
            y = y_rec[mb.rec]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.amp and device.type == "cuda"):
                loss = token_loss(head, mb.x0, mb.z, y, gen, draws=cfg.draws_per_token,
                                  label_dropout=cfg.label_dropout, lead=mb.lead)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(head.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            ema.update(head)
            loss_sum += loss.detach()
            recent.append(loss.detach())
            n_tok += int(mb.x0.shape[0])
            n_steps_ep += 1
            step += 1
            if verbose and step % 200 == 0:
                el = time.time() - t_ep
                print(f"[mgc] epoch {epoch} step {step} loss {float(torch.stack(recent).mean()):.5f} "
                      f"{n_steps_ep * cfg.batch_records / max(el, 1e-9):.0f} rec/s", flush=True)
                recent = []
            if cfg.max_steps is not None and step >= cfg.max_steps:
                break
        t_train = time.time() - t_ep
        t_v = time.time()
        vs = score_rows(encoder, ema.shadow, signals_path, n_cache_rows, val_rows, vmeta["record"].tolist(),
                        score_cfg, device=device, pass_seed=0, masks=cfg.val_masks)
        vf = vmeta.reset_index(drop=True).assign(score=vs.set_index("row").loc[val_rows, "score"].to_numpy())
        met = selection_metrics(vf, permutations=cfg.val_permutations, seed=seed)
        met.update(_provenance_diagnostics(vf))
        ep = {"epoch": epoch, "step": step, "train_loss": float(loss_sum) / n_steps_ep if n_steps_ep else float("nan"),
              "tokens": n_tok, "seconds_train": t_train, "seconds_val": time.time() - t_v, **met,
              "peak_mem_gb": (torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else None}
        log["epochs"].append(ep)
        stat = met[SELECT_KEY]
        improved = np.isfinite(stat) and stat > best
        if improved:
            best, bad = stat, 0
            best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.state_dict().items()}
            log["best_epoch"] = epoch
        else:
            bad += 1
        if verbose:
            print(f"[mgc] epoch {epoch}: loss {ep['train_loss']:.5f} {SELECT_KEY} {stat:.4f} "
                  f"(p2 {met['p2_near_normal']:.4f}, l2p2 {met['l2_p2_near_normal']:.4f}, "
                  f"auroc {met['auroc']:.4f}, p5 {met['p5_worst_group']:.4f}) "
                  f"{'*' if improved else ''} train {t_train:.0f}s val {ep['seconds_val']:.0f}s", flush=True)
        (out_dir / "train_log.json").write_text(json.dumps(log, indent=2, default=float))
        stop = (bad >= cfg.patience and epoch + 1 >= cfg.min_epochs) or (cfg.max_steps is not None and step >= cfg.max_steps)
        log["stopped"] = bool(stop)
        torch.save({"head": head.state_dict(), "ema": ema.shadow.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "best": best, "best_state": best_state, "bad": bad, "step": step,
                    "epoch": epoch, "log": log, "train_config": asdict(cfg), "seed": seed,
                    "seconds": time.time() - t_start}, ckpt_path.with_suffix(".tmp"))
        ckpt_path.with_suffix(".tmp").replace(ckpt_path)
        if stop:
            break
    if best_state is None:  # every validation was NaN: keep the last EMA weights, and say so
        best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.state_dict().items()}
        log["best_epoch"] = None
        log["note"] = "no finite selection statistic; last EMA weights kept"
    log["seconds_total"] = time.time() - t_start
    log["steps"] = step
    torch.save({"state_dict": best_state, "spec": head.spec(), "train_config": asdict(cfg), "seed": seed,
                "best_epoch": log.get("best_epoch"), "select_key": SELECT_KEY}, out_dir / "head.tmp")
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2, default=float))
    (out_dir / "head.tmp").replace(out_dir / "head.pt")  # the done marker appears complete or not at all
    ckpt_path.unlink(missing_ok=True)
    return log


def load_head(path: Path | str, device: torch.device | str = "cpu") -> PatchHead:
    obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    head = build_head(obj["spec"])
    head.load_state_dict(obj["state_dict"], strict=True)
    return head.to(device).eval()


# ---------------------------------------------------------------------------
# Registration (the standard battery, exactly as src/run.py registers a head run)
# ---------------------------------------------------------------------------

#: Registry ``model`` of every row of this arm.
MODEL_LABEL = "mgc_good_disco"
#: Registered variant -> registry ``objective``.
OBJECTIVE = {"llr": "mgc", "fused": "mgc_fused", "gauss": "mgc_gauss", "gaussfused": "mgc_gauss_fused",
             "gausscode": "mgc_gauss_code", "code": "mgc_code", "codefused": "mgc_code_fused"}


def split_name(k: int) -> str:
    """Rows live on their own split so they never pool with the anchor's groups (D-020)."""
    return f"outer_fold_{k}_s4x_mgc"


def variant_run_id(variant: str, k: int, seed: int) -> str:
    return f"s4x_mgc_{variant}_f{k}_s{seed}"


def pred_frame(meta: pd.DataFrame, rows: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """A ``report.PRED_COLUMNS`` frame for ``rows`` of ``meta`` (as ``src.run._pred_frame``)."""
    sub = meta.iloc[np.asarray(rows, dtype=np.int64)]
    return pd.DataFrame({"record": sub["record"].to_numpy(), "patient_key": sub["patient_key"].to_numpy(),
                         "source": sub["source"].to_numpy(), "label": sub["label"].to_numpy(),
                         "score": np.asarray(scores, dtype=float)})


def register_variant(*, run_id: str, run_dir: Path, meta: pd.DataFrame, k: int, seed: int, objective: str,
                     test_rows: np.ndarray, test_scores: np.ndarray, train_rows: np.ndarray,
                     train_scores: np.ndarray, pool_rows: np.ndarray, features, eval_cfg: dict[str, Any],
                     config_text: str, config_sha: str, registry_path: Optional[Path] = None,
                     task: str = "S4X", label_policy: str = "any_positive", provisional: bool = False,
                     extra: Optional[dict[str, Any]] = None, force: bool = False, verbose: bool = True) -> dict:
    """Run the compass battery on the fold's scores and append the rows, as ``src/run.py`` does.

    ``features`` is the representation P4 probes (the frozen anchor's CLS
    cache: the MGC does not change the encoder, so its P4 rows equal the
    anchor's by construction). ``train_rows``/``train_scores`` are the
    training-pool scores (written as ``preds_train_pool_f<k>.parquet``; the
    S1.8 ``DA_*`` offset is estimated on them); they are checked against the
    reporting fold here and again inside the battery.
    """
    from src.compass.battery import run_battery
    from src.eval import registry as R
    from src.eval import report
    from src.run import ExistingRunError, assert_no_leakage, existing_run, register_results

    outer = meta["outer_fold"].to_numpy()
    test_rows = np.asarray(test_rows, dtype=np.int64)
    train_rows = np.asarray(train_rows, dtype=np.int64)
    assert_no_leakage(outer[train_rows], k, "training-pool score")
    assert_no_leakage(outer[np.asarray(pool_rows, dtype=np.int64)], k, "P4 probe training")
    if not (outer[test_rows] == k).all():
        raise ValueError(f"test rows must all belong to reporting fold {k}")
    run_dir = Path(run_dir)
    prior = existing_run(run_dir, run_id, registry_path)
    supersede = None
    if prior is not None:
        if not force:
            raise ExistingRunError(f"{run_id} already exists (first registered {prior}); the registry is "
                                   "append-only. Re-run with --force to supersede it.")
        supersede = f"supersedes {run_id} registered {prior}"
    t0 = time.time()
    records = meta["record"].to_numpy()
    scores_by_record = pd.Series(np.asarray(test_scores, dtype=float), index=records[test_rows])
    train_by_record = pd.Series(np.asarray(train_scores, dtype=float), index=records[train_rows])
    inner_mask = np.zeros(len(meta), dtype=bool)
    inner_mask[np.asarray(pool_rows, dtype=np.int64)] = True
    n_bootstrap = int(eval_cfg.get("n_bootstrap", 1000))
    ci_perm = int(eval_cfg.get("ci_permutations", 16))
    point_perm = int(eval_cfg.get("point_permutations", 10**4))
    interior_perm = int(eval_cfg.get("interior_point_permutations", 10**3))
    n_jobs = int(eval_cfg.get("n_jobs", 1))
    results = run_battery(run_dir, meta, scores_by_record, features, inner_mask, seed=seed,
                          n_bootstrap=n_bootstrap, ci_permutations=ci_perm, point_permutations=interior_perm,
                          n_jobs=n_jobs, p3_replicates=int(eval_cfg.get("p3_replicates", 5)),
                          p3_prevalence=float(eval_cfg.get("p3_prevalence", 0.02)),
                          p4_max_train=int(eval_cfg.get("p4_max_train", 20000)),
                          train_scores_by_record=train_by_record)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(config_text, encoding="utf-8")
    report.write_predictions(run_dir, f"train_pool_f{k}", pred_frame(meta, train_rows, train_scores))
    common = dict(model=MODEL_LABEL, objective=objective, beta=None, split=split_name(k), seed=int(seed),
                  config_sha=config_sha, provisional=bool(provisional))
    notes = " ".join(x for x in (supersede, f"task={task}", f"policy={label_policy}") if x)
    git = R.git_sha()
    written = register_results(run_id, run_dir, results, common,
                               metrics=tuple(eval_cfg.get("metrics", report.DEFAULT_METRICS)),
                               n_bootstrap=n_bootstrap, ci_permutations=ci_perm, point_permutations=point_perm,
                               interior_point_permutations=interior_perm, n_jobs=n_jobs,
                               registry_path=registry_path, git_sha=git, notes=notes)
    summary = {"run_id": run_id, "objective": objective, "model": MODEL_LABEL, "split": split_name(k),
               "seed": int(seed), "outer_fold": int(k), "config_sha": config_sha, "git_sha": git,
               "timestamp": R.utc_now(), "n_test": int(len(test_rows)), "n_train_scored": int(len(train_rows)),
               "n_registry_rows": len(written), "eval_sets": sorted({r["eval_set"] for r in written}),
               "seconds_register": time.time() - t0, "supersedes": prior if force else None,
               "train_preds": f"preds_train_pool_f{k}.parquet",
               "p4_features": "anchor_good_disco CLS (the MGC's frozen representation)", **(extra or {})}
    report.write_run_json(run_dir, summary)
    if verbose:
        print(f"[mgc] {run_id}: {len(written)} registry rows ({time.time() - t0:.0f}s)", flush=True)
    return summary


__all__ = [
    "HEAD_KINDS", "MaskedBatch", "PatchHead", "ScoreConfig", "SELECT_KEY", "Standardiser", "TrainConfig",
    "alpha_bar", "build_head", "choose_alpha", "decoder_features", "diffusion_token_llr", "encode_masked",
    "gauss_token_llr", "load_head", "masked_tokens", "mc_llr", "noise_level_embedding", "patchify",
    "plan_rows", "record_draws", "record_pass_seed", "record_scores", "score_batch", "score_rows",
    "scored_patches", "selection_metrics", "support_patches", "support_rank_noise", "token_loss", "train_head",
]
