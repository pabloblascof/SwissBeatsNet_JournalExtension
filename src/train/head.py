"""Fit the anchor's classification head on cached, frozen features.

What this reproduces, and from where
------------------------------------
Submission 2813 trains its head through Lightning in
``mm_mae/classifiers/Classifiers.py::EnsembleClassifier`` with these settings
(verified in source; see HANDOFF.md section 2 and DECISIONS.md D-009):

* loss: ``BCEWithLogitsLoss`` on the ensemble logit (mean of the 12 lead logits);
* optimiser: ``AdamW(lr = downstream_base_lr * effective_bs / 256, weight_decay = 0.05)``
  with ``downstream_base_lr = 1e-3`` and ``effective_bs = 100 * 1 GPU * 1 node``,
  so the base LR is ``3.90625e-4``;
* schedule, stepped once per **epoch**: ``LinearLR(start_factor=0.5,
  total_iters=50)`` followed by ``CosineAnnealingLR(T_max=50 - 50)``, chained
  by ``SequentialLR`` at milestone 50;
* sampler: ``WeightedRandomSampler`` with per-sample weight ``1 / count(class)``,
  ``num_samples = N``, ``replacement=True``; batch 100; ``drop_last=True``;
* ``max_epochs=1`` -- a hardcoded literal in ``main_mm_mae_stripped.py:146``.

**The LR consequence.** ``LinearLR`` applies ``start_factor`` at step 0 and
Lightning only steps the scheduler at the end of an epoch, so with
``max_epochs=1`` the *entire* anchor head fit runs at ``0.5 * 3.90625e-4 =
1.953125e-4``. The warmup never warms up and the cosine never starts. This
module reproduces that exactly when ``epochs=1`` (the default) and reports the
LR actually used in the log under ``"lr_per_epoch"``.

What differs, deliberately
--------------------------
* Features are read from a cache (``np.memmap [N, 12, 768]``) instead of being
  recomputed through the frozen encoder each step. The encoder is frozen and
  ``mask_ratio=0`` in the anchor, so the features are a pure function of the
  input and caching changes nothing numerically.
* The anchor seeds its sampler generator with the literal ``1``; here the
  sampler is seeded from ``seed`` so that seeds are genuinely independent
  (project rule 5 wants >=3 seeds that are actually different).
* Minibatch indices are sorted before reading the memmap. A batch is a set for
  the purposes of the mean loss, so this is free and makes the reads sequential.
* Optional model selection on an inner-fold validation set (``val``), by
  ``tpr_at_5``, ``auroc``, ``worst_group`` or ``p2_near_normal`` (project rules
  rule 6: selection is on worst case). The anchor had no validation set at
  all (its val split was empty).

D-026 A extensions (all off by default, so the anchor recipe is unchanged)
------------------------------------------------------------------------
* ``kind`` may be any :data:`src.models.heads.HEAD_KINDS` entry --
  ``lead_attention`` (a transformer across the 12 lead tokens) and
  ``concat_mlp`` besides the anchor's ensembles; ``head_kwargs`` is passed to
  :func:`src.models.heads.build_head`.
* ``learning_rate`` (absolute peak LR; overrides ``base_lr * batch / 256``), ``schedule:
  cosine`` (linear warmup over ``warmup_steps`` optimiser steps, then cosine
  to 0 over the remaining steps of ``epochs``, stepped per batch), ``loss:
  focal`` (binary focal loss, ``focal_gamma``), ``patience`` early stopping on
  the selection metric.
* ``preload``: gather the training (and validation) rows once into a
  float16 tensor on ``device`` instead of reading the memmap per batch. Only
  a speed option; float16 rounding of the cached features is the only
  numerical difference.
* ``select_metric: p2_near_normal``: TPR@5% on the validation fold's
  near-normal positives (six-label definition, ``near_normal_six == 1``) plus
  every validation negative -- the P2 construction of
  :mod:`src.compass.p2_near_normal`, computed on inner-fold rows only.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch
from torch import nn

from src.eval import metrics as M
from src.models.heads import (ERASURES, INPUT_NORMS, N_AUX, N_RHYTHM, TOKEN_MASK_CHANNELS, AuxTaskHead,
                              ConceptErasure, EnsembleHead, InputNorm, age_stats, build_head, call_head, find_erasure,
                              find_input_norm)

SelectMetric = Optional[Literal["tpr_at_5", "auroc", "worst_group", "p2_near_normal"]]
SELECT_METRICS = ("tpr_at_5", "auroc", "worst_group", "p2_near_normal")
#: ``HeadConfig.sampler`` values; ``None`` is the anchor's sampler (``balanced`` decides).
SAMPLERS = (None, "duration_stratified", "age_matched")
LOSSES = ("bce", "focal", "bce_pos_weight", "group_dro", "nnpu")
WEIGHT_AVGS = ("none", "swa", "ema")
#: Standardisation scale floor, relative to the mean variance: ``sqrt(var + STD_FLOOR_REL * mean(var))``.
STD_FLOOR_REL = 1e-8
SCHEDULES = ("anchor", "cosine")
#: ``HeadConfig.neg_weighting`` values (S4C wave B, H4 ``tailneg``); ``None`` is the anchor's sampler.
NEG_WEIGHTINGS = (None, "tail_kl")
#: ``HeadConfig.warm_start``: where the H4 refit starts -- the base head (``base``) or a fresh init (``none``).
WARM_STARTS = ("base", "none")
#: Salt of H4's patient-grouped cross-fit partition (:func:`crossfit_partition`).
CROSSFIT_SALT = 20261012


@dataclass
class HeadConfig:
    """Hyperparameters of the head fit. Defaults are the anchor's."""

    kind: str = "non_linear"
    base_lr: float = 1e-3
    batch_size: int = 100
    weight_decay: float = 0.05
    epochs: int = 1
    #: Anchor's ``oe_n_epochs_warmup``. Length of the LinearLR ramp in epochs.
    warmup_epochs: int = 50
    #: Anchor's ``oe_n_epochs`` -- the schedule's *design* length (cosine T_max
    #: is ``schedule_epochs - warmup_epochs``), distinct from ``epochs`` actually
    #: run, because the anchor set one to 50 and the other to 1.
    schedule_epochs: int = 50
    #: ``effective_bs = batch_size * num_gpus * num_nodes`` in the LR rule.
    num_gpus: int = 1
    num_nodes: int = 1
    balanced: bool = True
    drop_last: bool = True
    dropout: float = 0.3
    select_metric: SelectMetric = None
    #: Stop when the selection metric has not improved for this many epochs.
    #: ``None`` disables early stopping.
    patience: Optional[int] = None
    #: Permutations for the Challenge score during selection. The official
    #: default is 10**4, which costs seconds per call at fold size; selection
    #: does not need that precision. The reported numbers never use this value.
    val_permutations: int = 100
    min_positives_per_group: int = 5
    #: A validation group must also hold this many negatives to count: in the
    #: training corpora an all-positive stratum scores TPR@5% = 0.05 by
    #: construction, and worst-case selection would otherwise select on that
    #: constant (see ``src.compass.p5_worst_group``).
    min_negatives_per_group: int = 5
    # --- D-026 A (defaults leave the anchor recipe untouched) ---------------
    #: Extra constructor arguments for :func:`src.models.heads.build_head`
    #: (``d_model``, ``n_layers``, ``n_heads``, ``attn_dropout``, ``proj_dim``, ``hidden``).
    head_kwargs: dict = field(default_factory=dict)
    #: Absolute peak LR; ``None`` keeps the anchor's ``base_lr * batch / 256``.
    learning_rate: Optional[float] = None
    #: ``anchor`` (LinearLR+cosine stepped per epoch) or ``cosine`` (per step, warmup in steps).
    schedule: str = "anchor"
    warmup_steps: int = 0
    #: ``bce``, ``focal``, or ``bce_pos_weight`` (weight n_neg/n_pos on positives;
    #: needs ``balanced: false`` -- reweighting twice is not an option),
    #: ``group_dro`` (PLAN.md S5.2: exponentiated group weights, step
    #: ``dro_step``, groups from ``fit_head(train_groups=...)``), or ``nnpu``
    #: (non-negative PU risk: ``fit_head(unlabelled=...)`` marks label-0 rows
    #: that are unlabelled rather than negative; prior = training positive rate).
    loss: str = "bce"
    dro_step: float = 0.01
    focal_gamma: float = 2.0
    #: Materialise the training/validation rows on ``device`` (float16) once.
    preload: bool = False
    #: Minimum near-normal positives in the validation fold for ``p2_near_normal``.
    min_positives_p2: int = 5
    #: Standardised age + sex concatenated into the final layer
    #: (:class:`src.models.heads.WithDemographics`); needs ``demo`` in ``fit_head``.
    demographics: bool = False
    # --- S4.3 / S5.2 / S5.3 (defaults leave every earlier recipe untouched) ---
    #: S4.3: weight of the masked auxiliary losses (six conduction labels, age,
    #: sex; :class:`src.models.heads.AuxTaskHead`); needs ``aux`` in ``fit_head``.
    #: 0 disables. The returned head is the Chagas path only.
    aux_lambda: float = 0.0
    #: S5.2: sharpness-aware minimisation radius (Foret et al. 2021); 0 = plain AdamW.
    sam_rho: float = 0.0
    #: S5.3: ``none``, ``swa`` (uniform average of the epoch-end weights of
    #: epochs >= a start epoch) or ``ema`` (per-step exponential moving average).
    weight_avg: str = "none"
    #: SWA start epoch; ``None`` with ``select_metric`` set = chosen on the
    #: validation (inner) fold among all start epochs, ``None`` without = ``epochs // 2``.
    swa_start: Optional[int] = None
    #: EMA decays tried side by side; (decay, epoch) chosen on the validation fold.
    ema_decays: tuple = (0.998, 0.9995, 0.9999)
    #: Head-input normalisation (:data:`src.models.heads.INPUT_NORMS`), fitted on
    #: the training rows only and stored in the head: ``none`` (anchor),
    #: ``standardise``, ``standardise_per_lead``, ``pca_whiten`` (to ``norm_dim``).
    input_norm: str = "none"
    norm_dim: Optional[int] = None
    #: PCA whitening regulariser: ``W = U / sqrt(lambda + norm_eps * mean(lambda_all))``
    #: (relative, so it follows the features' scale; damps components below
    #: ``norm_eps`` of the average variance). Standardisation is an exact
    #: z-score with only a numerical floor (:data:`STD_FLOOR_REL`).
    norm_eps: float = 1e-3
    #: Hybrid rhythm view (exploratory): the ten S3.3 rhythm/interval
    #: descriptors concatenated into the final layer
    #: (:class:`src.models.heads.WithRhythm`); needs ``rhythm`` in ``fit_head``.
    rhythm: bool = False
    # --- S4X wave 3, W3-3 (docs/journal/S4X_DESIGN.md section 6; default leaves every recipe untouched) ---
    #: ``None``: the anchor's sampler (``balanced`` decides). ``duration_stratified``: the classes are
    #: balanced *within* each record-duration stratum (``fit_head(strata=...)``; ``src.run`` passes
    #: < 8 s / >= 8 s), with the strata at their pool frequencies, so the sampled training distribution
    #: carries no duration -> label signal (:func:`_stratified_balanced_weights`; the NuRD-style remedy
    #: for the D-035 shortcut). Needs ``balanced: true``. ``age_matched`` (S4C wave C, W4 ``agematch``, D-089):
    #: the positive half of the class-balanced draw is unchanged and the negative half is redistributed so that
    #: the negatives' sex x age-band shares equal the positives' (``strata`` = the training rows' cells,
    #: :func:`src.compass.matched_frames.age_cells`; :func:`_age_matched_weights`).
    sampler: Optional[str] = None
    # --- S4C_IMPROVE.md wave A (D-073; defaults leave every recipe untouched) ---
    #: H1/H2: train the head on records of these sources only (``src.run`` / ``fit_final`` filter the
    #: training rows); ``None`` = every source. H1 ``negcode`` = [CODE-15%, SaMi-Trop], H2 ``codeonly``
    #: = [CODE-15%].
    train_sources: Optional[list] = None
    #: H3: :data:`src.models.heads.ERASURES`; ``leace_source`` erases the recording source linearly from each
    #: lead's features (fitted on the training rows; needs ``fit_head(concept=...)``).
    erase: str = "none"
    # --- S4C_IMPROVE.md wave B, H4 ``tailneg`` (amendment B1, R6 B3; defaults leave every recipe untouched) ---
    #: ``None``: the anchor's sampler. ``tail_kl``: the two-stage tail-negative refit (:func:`_fit_tailneg`), a
    #: static approximation of the KL-DRO (SOPA-s) negative weights of Zhu et al. 2022 at an FPR budget of
    #: ``1 - tail_q``. Stage 1 cross-fits this recipe in ``crossfit_parts`` patient-grouped parts of the training
    #: rows, so every training row gets a logit s_i from a head that never saw its patient. Stage 2 starts from
    #: the base head (``warm_start: base``) and runs ``epochs`` more with the sampler drawing positives with
    #: total mass ``pos_fraction`` (uniform among them) and negative i in proportion to
    #: ``w_i = exp((min(s_i, q_trim) - q_trim) / tau)``: ``q_trim`` is the ``trim_q`` quantile of the
    #: negatives' s (the cap) and ``tau`` puts ``tail_mass`` of the negative mass on the negatives above their
    #: ``tail_q`` quantile (:func:`tail_weights`). Needs ``fit_head(crossfit_groups=...)``.
    neg_weighting: Optional[str] = None
    tail_q: float = 0.95
    tail_mass: float = 0.5
    trim_q: float = 0.99
    pos_fraction: float = 0.10
    crossfit_parts: int = 4
    warm_start: str = "base"
    # --- S4C_IMPROVE.md wave B, H5 ``aug`` (amendment B2 item 2; default leaves every recipe untouched) ---
    #: ``0``: the anchor's clean features. ``K > 0``: every draw of a training row takes its features from
    #: {clean, view 1, ..., view K} uniformly at random -- the frozen encoder's features of K SynthAcq views of
    #: the record (``src.data.features_aug``; ``fit_head(aug_feats=...)``). The row draws are the anchor's (the
    #: view draw has its own generator), and nothing but training draws ever reads a view.
    aug_views: int = 0
    # --- S4C_IMPROVE.md wave B, H6 ``attnpool`` (amendment B3; ``kind: attn_pool``; default unused) ---
    #: Learned queries per lead of :class:`src.models.heads.AttnPoolHead`; read only when ``kind == 'attn_pool'``,
    #: whose features are per-lead tokens with a validity channel (``src.data.features_tokens``).
    n_queries: int = 4

    def __post_init__(self) -> None:
        if self.select_metric is not None and self.select_metric not in SELECT_METRICS:
            raise ValueError(f"unknown select_metric {self.select_metric!r}; one of {SELECT_METRICS}")
        if self.loss not in LOSSES:
            raise ValueError(f"unknown loss {self.loss!r}; one of {LOSSES}")
        if self.loss == "bce_pos_weight" and self.balanced:
            raise ValueError("loss='bce_pos_weight' reweights the classes itself; set balanced: false")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"unknown schedule {self.schedule!r}; one of {SCHEDULES}")
        if self.weight_avg not in WEIGHT_AVGS:
            raise ValueError(f"unknown weight_avg {self.weight_avg!r}; one of {WEIGHT_AVGS}")
        if self.aux_lambda < 0 or self.sam_rho < 0:
            raise ValueError("aux_lambda and sam_rho must be >= 0")
        if self.sam_rho > 0 and self.loss == "group_dro":
            # GroupDRO updates its group weights inside the loss call; SAM calls
            # the loss twice per step, which would double the update.
            raise ValueError("sam_rho > 0 is not supported with loss='group_dro'")
        self.ema_decays = tuple(float(d) for d in self.ema_decays)
        if self.weight_avg == "ema" and (not self.ema_decays or not all(0 < d < 1 for d in self.ema_decays)):
            raise ValueError("ema_decays must be a non-empty list of values in (0, 1)")
        if self.weight_avg != "none" and self.patience is not None:
            raise ValueError("weight averaging and early stopping (patience) do not combine")
        if self.input_norm not in INPUT_NORMS:
            raise ValueError(f"unknown input_norm {self.input_norm!r}; one of {INPUT_NORMS}")
        if self.norm_dim is not None and self.input_norm != "pca_whiten":
            raise ValueError("norm_dim is only meaningful with input_norm='pca_whiten'")
        if self.train_sources is not None:
            if isinstance(self.train_sources, str) or not all(isinstance(x, str) for x in self.train_sources) \
                    or not self.train_sources:
                raise ValueError("train_sources must be a non-empty list of source names")
            self.train_sources = list(self.train_sources)
        if self.erase not in ERASURES:
            raise ValueError(f"unknown erase {self.erase!r}; one of {ERASURES}")
        if self.erase != "none" and self.input_norm != "none":
            raise ValueError("erase and input_norm do not combine (the norm would be fitted before erasure)")
        if self.sampler not in SAMPLERS:
            raise ValueError(f"unknown sampler {self.sampler!r}; one of {SAMPLERS}")
        if self.sampler is not None and not self.balanced:
            raise ValueError(f"sampler={self.sampler!r} balances the classes within strata; it needs balanced: true")
        if self.neg_weighting not in NEG_WEIGHTINGS:
            raise ValueError(f"unknown neg_weighting {self.neg_weighting!r}; one of {NEG_WEIGHTINGS}")
        if self.warm_start not in WARM_STARTS:
            raise ValueError(f"unknown warm_start {self.warm_start!r}; one of {WARM_STARTS}")
        if self.neg_weighting is not None:
            if not 0 < self.tail_q < self.trim_q < 1:
                raise ValueError("neg_weighting needs 0 < tail_q < trim_q < 1")
            if not 1 - self.tail_q < self.tail_mass < 1:
                raise ValueError("tail_mass must lie in (1 - tail_q, 1): above the tail's uniform share")
            if not 0 < self.pos_fraction < 1:
                raise ValueError("pos_fraction must lie in (0, 1)")
            if int(self.crossfit_parts) != self.crossfit_parts or self.crossfit_parts < 2:
                raise ValueError("crossfit_parts must be an integer >= 2")
            self.crossfit_parts = int(self.crossfit_parts)
            # stage 1 and the warm start are the base recipe; the refit replaces its class-balanced draw
            clash = {"loss": self.loss != "bce", "balanced": not self.balanced, "sampler": self.sampler is not None,
                     "select_metric": self.select_metric is not None, "patience": self.patience is not None,
                     "weight_avg": self.weight_avg != "none", "aux_lambda": self.aux_lambda > 0,
                     "sam_rho": self.sam_rho > 0, "demographics": self.demographics, "rhythm": self.rhythm,
                     "preload": self.preload}
            bad = sorted(k for k, v in clash.items() if v)
            if bad:
                raise ValueError(f"neg_weighting={self.neg_weighting!r} does not combine with {bad}")
        if int(self.aug_views) != self.aug_views or self.aug_views < 0:
            raise ValueError("aug_views must be an integer >= 0")
        self.aug_views = int(self.aug_views)
        if self.aug_views and (self.preload or self.neg_weighting is not None):
            raise ValueError("aug_views does not combine with preload or neg_weighting")
        if int(self.n_queries) != self.n_queries or self.n_queries < 1:
            raise ValueError("n_queries must be an integer >= 1")
        self.n_queries = int(self.n_queries)
        if self.kind == "attn_pool":  # H6 composes with train_sources only (B3: not run on H3)
            clash = {"erase": self.erase != "none", "input_norm": self.input_norm != "none",
                     "demographics": self.demographics, "rhythm": self.rhythm, "aux_lambda": self.aux_lambda > 0,
                     "aug_views": self.aug_views > 0, "neg_weighting": self.neg_weighting is not None,
                     "preload": self.preload, "head_kwargs": bool(self.head_kwargs)}
            bad = sorted(k for k, v in clash.items() if v)
            if bad:
                raise ValueError(f"kind='attn_pool' does not combine with {bad}")

    @property
    def effective_batch_size(self) -> int:
        return int(self.batch_size * self.num_gpus * self.num_nodes)

    @property
    def peak_lr(self) -> float:
        """The optimiser's base LR before the schedule's factor is applied."""
        if self.learning_rate is not None:
            return float(self.learning_rate)
        return float(self.base_lr * self.effective_batch_size / 256)

    def to_dict(self) -> dict[str, Any]:
        # tuples as lists, so the dict equals its own JSON round trip (run.json, head_log)
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "HeadConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown HeadConfig field(s): {sorted(unknown)}")
        return cls(**d)


# ---------------------------------------------------------------------------
# Data access helpers
# ---------------------------------------------------------------------------


def _n_rows(feats) -> int:
    return int(feats.shape[0])


def _gather(feats, idx: np.ndarray) -> torch.Tensor:
    """Rows ``idx`` of ``feats`` as a float32 CPU tensor.

    Works for ``np.memmap``, ``np.ndarray`` and ``torch.Tensor``. Indices are
    sorted first so that a memmap read is monotone on disk; a minibatch is a
    set for the mean loss, so order is irrelevant.
    """
    idx = np.sort(np.asarray(idx, dtype=np.int64))
    if isinstance(feats, torch.Tensor):
        return feats[torch.from_numpy(idx).to(feats.device)].float()
    block = np.array(feats[idx], dtype=np.float32, copy=True)
    return torch.from_numpy(block)


def _gather_views(feats, aug: Sequence, idx: np.ndarray, views: np.ndarray) -> torch.Tensor:
    """Rows ``idx`` as :func:`_gather` returns them (sorted), row ``i`` read from view ``views[i]``: ``0`` is
    ``feats`` (clean), ``v >= 1`` is ``aug[v - 1]`` (S4C H5). ``aug`` arrays are aligned with ``feats``."""
    order = np.argsort(np.asarray(idx), kind="stable")
    sidx, sv = np.asarray(idx, dtype=np.int64)[order], np.asarray(views)[order]
    out = np.empty((len(sidx), *[int(d) for d in feats.shape[1:]]), dtype=np.float32)
    for v in np.unique(sv):
        m = sv == v
        src = feats if v == 0 else aug[int(v) - 1]
        out[m] = np.asarray(src[sidx[m]], dtype=np.float32)
    return torch.from_numpy(out)


#: Offset of H5's view-draw generator from the head seed (the row draws keep the seed's own generator).
VIEW_SEED_OFFSET = 7_777_777


def _preload(feats, device: torch.device, chunk: int = 8192) -> torch.Tensor:
    """All rows of ``feats`` as one float16 tensor on ``device``, read in contiguous blocks."""
    if isinstance(feats, torch.Tensor):
        return feats.to(device=device, dtype=torch.float16)
    n = _n_rows(feats)
    out = torch.empty((n, *[int(d) for d in feats.shape[1:]]), dtype=torch.float16, device=device)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = np.asarray(feats[start:stop], dtype=np.float32)
        out[start:stop] = torch.from_numpy(block).to(device=device, dtype=torch.float16)
    return out


class _GroupDRO:
    """Sagawa et al. online GroupDRO: ``q_g <- q_g exp(eta * loss_g)``, loss ``= sum_g q_g loss_g``."""

    def __init__(self, groups: Sequence, step: float, device) -> None:
        names, codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)
        self.names = [str(x) for x in names]
        self.codes = torch.from_numpy(codes.astype(np.int64)).to(device)
        self.q = torch.full((len(names),), 1.0 / len(names), device=device)
        self.step = float(step)

    def __call__(self, logits: torch.Tensor, y: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        per = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        g = self.codes[idx]
        n_g = torch.zeros_like(self.q).index_add_(0, g, torch.ones_like(per))
        loss_g = torch.zeros_like(self.q).index_add_(0, g, per) / n_g.clamp(min=1)
        with torch.no_grad():
            present = n_g > 0
            self.q[present] *= torch.exp(self.step * loss_g[present])
            self.q /= self.q.sum()
        return (self.q * loss_g).sum()

    def state(self) -> dict[str, float]:
        return {n: float(v) for n, v in zip(self.names, self.q.cpu())}


class _NNPU:
    """Non-negative PU risk (Kiryo et al. 2017) with the logistic loss, plus known negatives.

    Rows: positives ``P`` (label 1), unlabelled ``U`` (label 0 and
    ``unlabelled``), known negatives ``N`` (label 0, not unlabelled).
    ``R_PU = pi R_P^+ + max(0, R_U^- - pi R_P^-)``; the batch loss is the
    count-weighted mean of ``R_PU`` (over P and U rows) and ``R_N^-``.
    """

    def __init__(self, unlabelled: Sequence, prior: float, device) -> None:
        self.unl = torch.from_numpy(np.asarray(unlabelled, dtype=bool)).to(device)
        self.prior = float(prior)

    def __call__(self, logits: torch.Tensor, y: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        unl = self.unl[idx]
        pos, u, neg = y == 1, (y == 0) & unl, (y == 0) & ~unl
        sp = nn.functional.softplus

        def mean(x, m):
            return x[m].mean() if bool(m.any()) else x.new_zeros(())

        r_p_plus, r_p_minus = mean(sp(-logits), pos), mean(sp(logits), pos)
        r_u_minus, r_n_minus = mean(sp(logits), u), mean(sp(logits), neg)
        r_pu = self.prior * r_p_plus + torch.clamp(r_u_minus - self.prior * r_p_minus, min=0.0)
        n_pu, n_n = float((pos | u).sum()), float(neg.sum())
        return (n_pu * r_pu + n_n * r_n_minus) / max(n_pu + n_n, 1.0)


def _loss_fn(cfg: "HeadConfig", labels: np.ndarray | None = None, device=None,
             train_groups: Optional[Sequence] = None, unlabelled: Optional[Sequence] = None,
             pu_prior: Optional[float] = None):
    """``loss(logits, y, idx)`` -- ``idx`` the (sorted) training-row indices of the batch."""
    if cfg.loss == "group_dro":
        if train_groups is None:
            raise ValueError("loss='group_dro' needs train_groups")
        return _GroupDRO(train_groups, cfg.dro_step, device)
    if cfg.loss == "nnpu":
        if unlabelled is None:
            raise ValueError("loss='nnpu' needs unlabelled")
        prior = float(np.mean(labels)) if pu_prior is None else float(pu_prior)
        return _NNPU(unlabelled, prior, device)
    base = _plain_loss(cfg, labels, device)
    return lambda logits, y, idx=None: base(logits, y)


def _plain_loss(cfg: "HeadConfig", labels: np.ndarray | None = None, device=None):
    if cfg.loss == "bce":
        return nn.BCEWithLogitsLoss()
    if cfg.loss == "bce_pos_weight":
        n_pos = int(labels.sum())
        pw = torch.tensor((len(labels) - n_pos) / max(n_pos, 1), dtype=torch.float32, device=device)
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    gamma = float(cfg.focal_gamma)

    def focal(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * y + (1 - p) * (1 - y)
        return ((1 - p_t) ** gamma * ce).mean()

    return focal


def _cosine_schedule(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup over ``warmup_steps`` optimiser steps, then cosine to 0; stepped per batch."""
    warmup_steps = max(int(warmup_steps), 0)
    total_steps = max(int(total_steps), 1)

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _balanced_weights(labels: np.ndarray) -> torch.Tensor:
    """``1 / count(class)`` per sample -- the anchor's ``get_loader(balanced=True)``."""
    counts = np.bincount(labels.astype(np.int64), minlength=2).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(
            f"balanced sampling needs both classes present; class counts {counts.tolist()}"
        )
    return torch.from_numpy((1.0 / counts)[labels.astype(np.int64)])


def _stratified_balanced_weights(labels: np.ndarray, strata: np.ndarray) -> torch.Tensor:
    """Per-sample weights ``p(s_i) / count(y_i, s_i)`` for ``sampler: duration_stratified`` (W3-3).

    The sampled distribution is ``q(y, s) = p(s) / 2``: each class has total
    mass 1/2, as with the anchor's ``1 / count(class)`` sampler, and within
    each class the strata keep their pool frequencies ``p(s)``. Hence
    ``q(y = 1 | s) = 1/2`` in every stratum and ``q(s | y) = p(s)`` for both
    classes: the stratum carries no label information. This is NuRD's
    reweighting ``p(y) p(s) / p(y, s)`` (Puli et al. 2022; the CCI arm's
    ``scripts/experiments/cci_head.py::nurd_weights``) composed with the
    balanced sampler (``cci_head.sampling_weights``), over the whole pool
    instead of within CODE-15% only. Every (class, stratum) cell must hold a
    row: an empty cell cannot be balanced.
    """
    y = np.asarray(labels).astype(np.int64)
    s = np.asarray(strata)
    if len(s) != len(y):
        raise ValueError(f"strata ({len(s)}) and labels ({len(y)}) disagree on N")
    n = float(len(y))
    w = np.empty(len(y), dtype=np.float64)
    for sv in np.unique(s):
        in_s = s == sv
        p_s = in_s.sum() / n
        for yv in (0, 1):
            cell = in_s & (y == yv)
            if not cell.any():
                raise ValueError(f"stratum {sv!r} has no class-{yv} row; the classes cannot be balanced within it")
            w[cell] = p_s / cell.sum()
    return torch.from_numpy(w)


def _age_matched_weights(labels: np.ndarray, cells: np.ndarray) -> torch.Tensor:
    """Per-sample weights for ``sampler: age_matched`` (S4C wave C, W4; R8 §3.3).

    The positives keep the anchor's balanced half: mass 1/2, uniform. The negatives' mass 1/2 is spread over
    the sex x age-band cells (``cells``, :func:`src.compass.matched_frames.age_cells`) in proportion to the
    positives' counts in each cell, uniform within a cell -- the frequency matching of
    :func:`src.compass.matched_frames.match_weights` (a positive cell without any negative borrows the nearest
    band of the same sex). Negatives in cells without positives get weight 0. Computed on the training rows
    only.
    """
    from src.compass.matched_frames import match_weights

    y = np.asarray(labels).astype(np.int64)
    c = np.asarray(cells).astype(np.int64)
    if len(c) != len(y):
        raise ValueError(f"cells ({len(c)}) and labels ({len(y)}) disagree on N")
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        raise ValueError("age-matched sampling needs both classes present")
    w = np.zeros(len(y), dtype=np.float64)
    w[pos] = 0.5 / pos.sum()
    neg_w, _ = match_weights(c[pos], np.ones(int(pos.sum())), c[neg])
    w[neg] = 0.5 * neg_w
    return torch.from_numpy(w)


def _sampler_weights(labels: np.ndarray, strata: np.ndarray, sampler: Optional[str]) -> torch.Tensor:
    if sampler == "duration_stratified":
        return _stratified_balanced_weights(labels, strata)
    if sampler == "age_matched":
        return _age_matched_weights(labels, strata)
    raise ValueError(f"no weights for sampler {sampler!r}")


def age_matched_table(labels: np.ndarray, cells: np.ndarray) -> dict[str, Any]:
    """Per cell: positive and negative counts, the positives' share and the negatives' sampled share (equal by
    construction, up to borrowed cells), for the head log."""
    y = np.asarray(labels).astype(np.int64)
    c = np.asarray(cells).astype(np.int64)
    w = _age_matched_weights(y, c).numpy()
    neg_mass = w[y == 0].sum()
    out: dict[str, Any] = {"kind": "age_matched", "cells": []}
    n_pos = int((y == 1).sum())
    for cv in np.unique(c):
        in_c = c == cv
        out["cells"].append({"cell": int(cv), "n_pos": int((in_c & (y == 1)).sum()),
                             "n_neg": int((in_c & (y == 0)).sum()),
                             "pos_share": float((in_c & (y == 1)).sum() / n_pos),
                             "neg_sampled_share": float(w[in_c & (y == 0)].sum() / neg_mass)})
    out["neg_zero_weight"] = int(((y == 0) & (w == 0)).sum())
    return out


def sampler_table(labels: np.ndarray, strata: np.ndarray) -> dict[str, Any]:
    """Per (stratum, class): row count, per-row weight and the expected sampled share, for the head log.
    ``q_pos_given_stratum`` is 0.5 in every stratum by construction; ``anchor_q_pos_given_stratum`` is
    what the anchor's class-balanced sampler gives on the same rows (the shortcut being removed)."""
    y = np.asarray(labels).astype(np.int64)
    s = np.asarray(strata)
    w = _stratified_balanced_weights(y, s).numpy()
    wa = _balanced_weights(y).numpy()
    out: dict[str, Any] = {"kind": "duration_stratified", "cells": [], "q_pos_given_stratum": {},
                           "anchor_q_pos_given_stratum": {}}
    for sv in np.unique(s):
        in_s = s == sv
        for yv in (0, 1):
            cell = in_s & (y == yv)
            out["cells"].append({"stratum": sv.item() if hasattr(sv, "item") else sv, "label": yv,
                                 "n": int(cell.sum()), "weight": float(w[cell][0]),
                                 "q": float(w[cell].sum() / w.sum())})
        key = str(sv.item() if hasattr(sv, "item") else sv)
        out["q_pos_given_stratum"][key] = float(w[in_s & (y == 1)].sum() / w[in_s].sum())
        out["anchor_q_pos_given_stratum"][key] = float(wa[in_s & (y == 1)].sum() / wa[in_s].sum())
    return out


# ---------------------------------------------------------------------------
# S4C wave B, H4 ``tailneg``: tail-negative sampling weights (R6 B3)
# ---------------------------------------------------------------------------


def crossfit_partition(groups: Sequence, n_parts: int, seed: int) -> np.ndarray:
    """Part id in ``[0, n_parts)`` per row; rows of one group (patient) share a part. Groups are shuffled with
    a generator seeded by ``(CROSSFIT_SALT, seed)`` and dealt round robin, so part sizes differ by at most
    one group."""
    g = np.asarray(groups)
    uniq, inv = np.unique(g, return_inverse=True)
    if len(uniq) < n_parts:
        raise ValueError(f"{len(uniq)} group(s) cannot fill {n_parts} cross-fit parts")
    order = np.random.default_rng([CROSSFIT_SALT, int(seed)]).permutation(len(uniq))
    part_of_group = np.empty(len(uniq), dtype=np.int64)
    part_of_group[order] = np.arange(len(uniq)) % n_parts
    return part_of_group[inv.reshape(-1)]


def tail_weights_at(neg_scores: np.ndarray, tau: float, q_trim: float) -> np.ndarray:
    """``exp((min(s, q_trim) - q_trim) / tau)`` per negative: 1 at and above the cap, 1 everywhere when
    ``tau`` is infinite (the anchor's uniform negatives)."""
    d = np.minimum(np.asarray(neg_scores, dtype=np.float64), q_trim) - q_trim
    return np.exp(d / tau)


def tail_weights(neg_scores: Sequence[float], tail_q: float = 0.95, tail_mass: float = 0.5,
                 trim_q: float = 0.99) -> tuple[np.ndarray, dict[str, Any]]:
    """Per-negative sampling weights of H4 (R6 B3) and their summary.

    ``q_tail`` and ``q_trim`` are the ``tail_q`` and ``trim_q`` quantiles of the negatives' stage-1 logits. The
    tail is the negatives strictly above ``q_tail``. ``tau`` is the temperature at which the tail carries
    ``tail_mass`` of the total weight :func:`tail_weights_at` gives. That share falls monotonically from 1
    (``tau -> 0``: only the capped negatives keep weight, and they all lie in the tail) to the tail's head
    count share (``tau -> inf``), so ``tau`` is found by bisection on ``log(tau)``. Weights are scaled so the
    cap is 1.
    """
    s = np.asarray(neg_scores, dtype=np.float64)
    if s.ndim != 1 or len(s) < 2 or not np.isfinite(s).all():
        raise ValueError("need a finite 1-d vector of at least two negative scores")
    q_tail, q_trim = float(np.quantile(s, tail_q)), float(np.quantile(s, trim_q))
    tail = s > q_tail
    if not tail.any() or tail.all() or not q_trim > q_tail:
        raise ValueError(f"degenerate score distribution: q_tail={q_tail}, q_trim={q_trim}, tail={int(tail.sum())}")

    def share(log_tau: float) -> float:
        w = tail_weights_at(s, math.exp(log_tau), q_trim)
        return float(w[tail].sum() / w.sum())

    scale = float(s.std()) or 1.0
    lo, hi = math.log(scale * 1e-6), math.log(scale * 1e6)
    if not share(hi) < tail_mass < share(lo):
        raise ValueError(f"tail_mass {tail_mass} is outside the reachable ({share(hi):.4f}, {share(lo):.4f})")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if share(mid) > tail_mass:
            lo = mid  # too concentrated: a hotter temperature
        else:
            hi = mid
    tau = math.exp(0.5 * (lo + hi))
    w = tail_weights_at(s, tau, q_trim)
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    info = {"tau": tau, "q_tail": q_tail, "q_trim": q_trim, "tail_q": tail_q, "trim_q": trim_q,
            "tail_mass_target": tail_mass, "tail_mass": float(w[tail].sum() / w.sum()), "n_neg": int(len(s)),
            "n_tail": int(tail.sum()), "n_capped": int((s >= q_trim).sum()), "ess": ess, "ess_frac": ess / len(s),
            "weight_min": float(w.min())}
    return w, info


def tail_sampler_weights(labels: Sequence[int], neg_w: Sequence[float], pos_fraction: float) -> torch.Tensor:
    """Per-row multinomial weights of the H4 refit: the positives share ``pos_fraction`` of the mass uniformly,
    the negatives (in row order) share the rest in proportion to ``neg_w``.

    With uniform ``neg_w`` and ``pos_fraction = 0.5`` this is exactly half the anchor's ``1 / count(class)``
    (:func:`_balanced_weights`), so ``torch.multinomial`` draws the same rows."""
    y = np.asarray(labels).astype(np.int64)
    w = np.asarray(neg_w, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if len(w) != int((y == 0).sum()):
        raise ValueError(f"{len(w)} negative weights for {int((y == 0).sum())} negatives")
    if n_pos == 0 or len(w) == 0:
        raise ValueError("the tail-negative sampler needs both classes present")
    if not (np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0):
        raise ValueError("negative weights must be finite, >= 0 and not all 0")
    p = np.empty(len(y), dtype=np.float64)
    p[y == 1] = pos_fraction * (1.0 / n_pos)
    p[y == 0] = (1.0 - pos_fraction) * (w / w.sum())
    return torch.from_numpy(p)


class _Rows:
    """Rows ``rows`` of ``feats`` (anything :func:`_gather` reads, except a tensor) without materialising them."""

    def __init__(self, feats, rows: np.ndarray) -> None:
        if isinstance(feats, torch.Tensor):
            raise TypeError("_Rows wraps arrays and row views, not tensors")
        self._feats = feats
        self._rows = np.asarray(rows, dtype=np.int64)
        self.shape = (len(self._rows), *feats.shape[1:])

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx):
        return np.asarray(self._feats[self._rows[idx]], dtype=np.float32)


def _stage1_seed(seed: int, part: int) -> int:
    return int(seed) + 1_000_003 * (int(part) + 1)


def _fit_tailneg(feats, labels: np.ndarray, cfg: HeadConfig, seed: int, device, *, crossfit_groups,
                 row_sources=None, concept=None, verbose: bool = False, log_every: int = 50
                 ) -> tuple[nn.Module, dict[str, Any]]:
    """H4 ``tailneg`` (``cfg.neg_weighting == 'tail_kl'``): stage-1 cross-fit, tail weights, warm-started refit.

    Every fit here is the base recipe (``cfg`` with ``neg_weighting`` unset) on training rows only:
    ``crossfit_parts`` stage-1 heads on the complement of each patient-grouped part score that part; the base
    head (same seed as the plain recipe, so the same head) is the warm start; the refit draws its batches from
    :func:`tail_sampler_weights`. The returned head is the refit's.
    """
    t0 = time.time()
    n = _n_rows(feats)
    if crossfit_groups is None:
        raise ValueError(f"neg_weighting={cfg.neg_weighting!r} needs crossfit_groups (a patient key per training row)")
    groups = np.asarray(crossfit_groups)
    if len(groups) != n:
        raise ValueError(f"crossfit_groups ({len(groups)}) and feats ({n}) disagree on N")
    concept_arr = None if concept is None else np.asarray(concept)
    base_cfg = replace(cfg, neg_weighting=None)
    parts = crossfit_partition(groups, cfg.crossfit_parts, seed)
    oop = np.full(n, np.nan, dtype=np.float64)
    part_info = []
    for p in range(cfg.crossfit_parts):
        fit_rows, score_rows = np.flatnonzero(parts != p), np.flatnonzero(parts == p)
        h_p, log_p = fit_head(_Rows(feats, fit_rows), labels[fit_rows], base_cfg, _stage1_seed(seed, p), device,
                              concept=None if concept_arr is None else concept_arr[fit_rows])
        oop[score_rows] = predict_head(h_p, _Rows(feats, score_rows), device)
        part_info.append({"part": p, "seed": _stage1_seed(seed, p), "n_fit": int(len(fit_rows)),
                          "n_scored": int(len(score_rows)), "n_pos_scored": int(labels[score_rows].sum()),
                          "seconds": log_p["seconds"]})
        if verbose:
            print(f"[tailneg] stage 1 part {p}: fit {len(fit_rows)}, scored {len(score_rows)}")
        del h_p
    if not np.isfinite(oop).all():
        raise AssertionError("a training row was left without an out-of-part score")
    neg = labels == 0
    w, winfo = tail_weights(oop[neg], cfg.tail_q, cfg.tail_mass, cfg.trim_q)
    sample_w = tail_sampler_weights(labels, w, cfg.pos_fraction)
    winfo["stage1_auroc_out_of_part"] = float(M.auroc(labels, oop))
    if row_sources is not None:
        src = np.asarray(row_sources)[neg]
        winfo["neg_weight_share_by_source"] = {str(s): float(w[src == s].sum() / w.sum()) for s in np.unique(src)}
        winfo["tail_count_by_source"] = {str(s): int(((oop[neg] > winfo["q_tail"]) & (src == s)).sum())
                                         for s in np.unique(src)}
    init_state, base_info = None, None
    if cfg.warm_start == "base":
        base, base_log = fit_head(feats, labels, base_cfg, seed, device, concept=concept_arr)
        init_state = {k: v.detach().clone() for k, v in base.state_dict().items()}
        base_info = {k: base_log[k] for k in ("seconds", "train_loss", "lr_per_epoch", "n_batches_per_epoch")}
        del base
    head, log = fit_head(feats, labels, base_cfg, seed, device, concept=concept_arr, init_state=init_state,
                         sample_weights=sample_w, verbose=verbose, log_every=log_every)
    log["config"] = cfg.to_dict()
    log["tailneg"] = {**winfo, "pos_fraction": cfg.pos_fraction, "crossfit_parts": cfg.crossfit_parts,
                      "parts": part_info, "warm_start": cfg.warm_start, "base_fit": base_info,
                      "seconds_total": time.time() - t0}
    log["seconds"] = time.time() - t0
    return head, log


def _epoch_order(
    labels: np.ndarray, cfg: HeadConfig, gen: torch.Generator, strata: Optional[np.ndarray] = None,
    sample_weights: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Sample indices for one epoch.

    Balanced: ``torch.multinomial(weights, N, replacement=True)`` -- this is
    what ``WeightedRandomSampler`` does internally, reproduced here so the
    sampling is driven by our seeded generator rather than a DataLoader.
    ``sampler: duration_stratified`` makes the same draw with
    :func:`_stratified_balanced_weights` (``strata`` required); with
    ``sampler`` unset ``strata`` is not read. ``sample_weights`` (the H4
    refit, :func:`tail_sampler_weights`) replaces the class-balanced weights
    in the same draw.
    """
    n = len(labels)
    if sample_weights is not None:
        return torch.multinomial(sample_weights, n, replacement=True, generator=gen).numpy()
    if cfg.sampler is not None:
        if strata is None:
            raise ValueError(f"sampler={cfg.sampler!r} needs strata aligned with the training rows")
        w = _sampler_weights(labels, strata, cfg.sampler)
        return torch.multinomial(w, n, replacement=True, generator=gen).numpy()
    if cfg.balanced:
        w = _balanced_weights(labels)
        return torch.multinomial(w, n, replacement=True, generator=gen).numpy()
    return torch.randperm(n, generator=gen).numpy()


def _build_schedule(optimizer: torch.optim.Optimizer, cfg: HeadConfig):
    """The anchor's ``SequentialLR(LinearLR, CosineAnnealingLR)``, stepped per epoch.

    ``T_max`` is clamped to >= 1 only to keep torch from dividing by zero if a
    config runs past the warmup with ``schedule_epochs == warmup_epochs``; the
    anchor (``50 - 50 = 0``) never reaches that branch because it runs 1 epoch.
    """
    warm = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.5, total_iters=cfg.warmup_epochs
    )
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.schedule_epochs - cfg.warmup_epochs, 1), eta_min=0
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warm, cos], milestones=[cfg.warmup_epochs]
    )


# ---------------------------------------------------------------------------
# S4.3 auxiliary loss, S5.2 SAM, S5.3 weight averaging
# ---------------------------------------------------------------------------


def _aux_loss(a: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Masked auxiliary loss: mean of (conduction BCE, age MSE on z, sex BCE) over the terms present.

    ``a`` are the auxiliary outputs ``[B, 8]``, ``t`` the targets (age already
    standardised), NaN = missing. Each term averages only its finite entries;
    a batch without any aux target contributes 0.
    """
    f = nn.functional
    terms = []
    for cols, kind in ((slice(0, 6), "bce"), (slice(6, 7), "mse"), (slice(7, 8), "bce")):
        tt, aa = t[:, cols], a[:, cols]
        m = torch.isfinite(tt)
        if bool(m.any()):
            terms.append(f.binary_cross_entropy_with_logits(aa[m], tt[m]) if kind == "bce"
                         else f.mse_loss(aa[m], tt[m]))
    return torch.stack(terms).mean() if terms else a.sum() * 0.0


def _sam_perturb(params: list, rho: float) -> list:
    """SAM's ascent step ``w <- w + rho g / ||g||``; returns the perturbations to undo."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return [None] * len(params)
    norm = torch.norm(torch.stack([g.detach().norm(2) for g in grads]), 2)
    scale = rho / (norm + 1e-12)
    eps = []
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                eps.append(None)
                continue
            e = p.grad * scale
            p.add_(e)
            eps.append(e)
    return eps


class _EMA:
    """Per-step EMA of every floating tensor in the head's state, one copy per decay.

    Warm-started (timm-style): the effective decay at update ``t`` is
    ``min(decay, (1 + t) / (10 + t))``, so early steps do not freeze the
    initialisation into a long-horizon average.
    """

    def __init__(self, head: nn.Module, decays: Sequence[float]) -> None:
        # Parameters only: buffers (age standardisation, input-normalisation
        # statistics) are fixed after the fit and are copied, not averaged.
        sd = head.state_dict()
        self.keys = [k for k, _ in head.named_parameters()]
        self.decays = [float(d) for d in decays]
        self.states = {d: [sd[k].detach().clone() for k in self.keys] for d in self.decays}
        self.n = 0

    @torch.no_grad()
    def update(self, head: nn.Module) -> None:
        self.n += 1
        sd = head.state_dict()
        cur = [sd[k].detach() for k in self.keys]
        for d, st in self.states.items():
            dd = min(d, (1.0 + self.n) / (10.0 + self.n))
            torch._foreach_lerp_(st, cur, 1.0 - dd)

    def state_dict_for(self, head: nn.Module, decay: float) -> dict:
        sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
        for k, v in zip(self.keys, self.states[decay]):
            sd[k] = v.clone()
        return sd


def _average_states(states: Sequence[dict]) -> dict:
    out = {}
    for k, v in states[0].items():
        if v.dtype.is_floating_point:
            out[k] = torch.stack([s[k] for s in states]).mean(dim=0)
        else:
            out[k] = v.clone()
    return out


@torch.no_grad()
def fit_leace(eraser: ConceptErasure, feats, concept: Sequence, chunk: int = 4096,
              rel_tol: float = 1e-10) -> dict[str, Any]:
    """Fit ``eraser`` per lead on the TRAINING rows: LEACE (Belrose et al. 2023), closed form.

    Per lead, with ``X`` the features and ``Z`` the one-hot concept (the source
    classes present): ``S = Cov(X)``, ``S_xz = Cov(X, Z)``; ``W = S^{-1/2}``
    (eigenvalues below ``rel_tol * max`` treated as 0, so ``W`` and ``W^+ =
    S^{1/2}`` are pseudo-inverses); ``Q`` = the orthogonal projector onto
    ``col(W S_xz)``; ``P = W^+ Q W``. The eraser is ``x - P (x - mean)``;
    ``proj`` stores ``P^T`` (row form). Float64, two passes over row blocks.
    Returns a summary with the residual cross-covariance of the erased
    training features (zero up to rounding by construction).
    """
    z = np.asarray(concept)
    n = _n_rows(feats)
    if len(z) != n:
        raise ValueError(f"concept ({len(z)}) and feats ({n}) disagree on N")
    classes, codes = np.unique(z, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("concept erasure needs at least two concept classes in the training rows")
    L, D, K = eraser.n_leads, eraser.emb_dim, len(classes)
    dev = eraser.mu.device
    onehot = torch.from_numpy(np.eye(K)[codes]).to(dev, torch.float64)  # [n, K]

    def blocks():
        for start in range(0, n, chunk):
            idx = np.arange(start, min(start + chunk, n))
            yield idx, _gather(feats, idx).to(dev, torch.float64)  # [b, L, D]

    sx = torch.zeros(L, D, dtype=torch.float64, device=dev)
    for _, x in blocks():
        sx += x.sum(dim=0)
    mu = sx / n
    zbar = onehot.mean(dim=0)
    cxx = torch.zeros(L, D, D, dtype=torch.float64, device=dev)
    cxz = torch.zeros(L, D, K, dtype=torch.float64, device=dev)
    for idx, x in blocks():
        xc = x - mu
        zc = onehot[torch.from_numpy(idx).to(dev)] - zbar
        cxx += torch.einsum("bld,ble->lde", xc, xc)
        cxz += torch.einsum("bld,bk->ldk", xc, zc)
    cxx /= n
    cxz /= n
    proj = torch.zeros(L, D, D, dtype=torch.float64, device=dev)
    ranks, resid = [], []
    for l in range(L):
        lam, V = torch.linalg.eigh(cxx[l])
        keep = lam > rel_tol * lam.max().clamp(min=1e-300)
        w = torch.zeros_like(lam)
        w_inv = torch.zeros_like(lam)
        w[keep] = lam[keep].rsqrt()
        w_inv[keep] = lam[keep].sqrt()
        W = (V * w) @ V.T
        W_pinv = (V * w_inv) @ V.T
        A = W @ cxz[l]  # [D, K]
        U, S, _ = torch.linalg.svd(A, full_matrices=False)
        r = int((S > rel_tol * S.max().clamp(min=1e-300)).sum())
        Q = U[:, :r] @ U[:, :r].T
        P = W_pinv @ Q @ W
        proj[l] = P.T
        ranks.append(r)
        resid.append(float(((torch.eye(D, dtype=torch.float64, device=dev) - P) @ cxz[l]).abs().max()))
    eraser.mu.copy_(mu.to(eraser.mu.dtype))
    eraser.proj.copy_(proj.to(eraser.proj.dtype))
    eraser.fitted.fill_(True)
    return {"mode": eraser.mode, "n_rows": int(n), "classes": [str(c) for c in classes],
            "class_counts": np.bincount(codes, minlength=K).astype(int).tolist(),
            "rank_per_lead": ranks, "max_abs_cross_cov_before": float(cxz.abs().max()),
            "max_abs_cross_cov_after": max(resid)}


@torch.no_grad()
def fit_input_norm(norm: InputNorm, feats, eps: float = 1e-3, chunk: int = 4096) -> dict[str, Any]:
    """Fit ``norm``'s statistics on ``feats`` (the TRAINING rows) and return a summary for the log.

    Two passes in float64 over contiguous row blocks (memmap, array, row view
    or preloaded tensor): the mean, then centred second moments -- per
    dimension (pooled over leads, or per lead) for standardisation, the full
    ``[D, D]`` covariance of the pooled lead vectors for PCA whitening.
    """
    n = _n_rows(feats)
    L, D = norm.n_leads, norm.emb_dim
    dev = norm.mu.device
    per_lead = norm.mode == "standardise_per_lead"

    def blocks():
        for start in range(0, n, chunk):
            idx = np.arange(start, min(start + chunk, n))
            yield _gather(feats, idx).to(dev, torch.float64)  # [b, L, D]

    s = torch.zeros((L, D) if per_lead else (D,), dtype=torch.float64, device=dev)
    for x in blocks():
        s += x.sum(dim=0) if per_lead else x.sum(dim=(0, 1))
    mu = s / (n if per_lead else n * L)
    info: dict[str, Any] = {"mode": norm.mode, "n_rows": n}
    if norm.mode == "pca_whiten":
        cov = torch.zeros((D, D), dtype=torch.float64, device=dev)
        for x in blocks():
            z = (x - mu).reshape(-1, D)
            cov += z.T @ z
        cov /= max(n * L - 1, 1)
        lam, U = torch.linalg.eigh(cov)  # ascending
        lam, U = lam.flip(0).clamp(min=0.0), U.flip(1)
        k = norm.norm_dim
        reg = eps * float(lam.mean())
        W = U[:, :k] / torch.sqrt(lam[:k] + reg)
        norm.mu.copy_(mu.to(norm.mu.dtype))
        norm.W.copy_(W.to(norm.W.dtype))
        info.update(norm_dim=k, explained_variance=float(lam[:k].sum() / lam.sum().clamp(min=1e-30)),
                    eig_top=float(lam[0]), eig_k=float(lam[k - 1]), reg=reg)
    else:
        ss = torch.zeros_like(s)
        for x in blocks():
            z = x - mu
            ss += (z * z).sum(dim=0) if per_lead else (z * z).sum(dim=(0, 1))
        var = ss / max((n if per_lead else n * L) - 1, 1)
        scale = torch.sqrt(var + STD_FLOOR_REL * var.mean())
        norm.mu.copy_(mu.to(norm.mu.dtype))
        norm.scale.copy_(scale.to(norm.scale.dtype))
        sd = torch.sqrt(var)
        info.update(std_min=float(sd.min()), std_max=float(sd.max()),
                    offset_ratio=float((mu * mu).sum() / var.sum().clamp(min=1e-30)) if not per_lead else None)
    norm.fitted.fill_(True)
    return info


# ---------------------------------------------------------------------------
# Selection metrics (validation only; never a reported number)
# ---------------------------------------------------------------------------


def _val_metric(
    cfg: HeadConfig,
    labels: np.ndarray,
    logits: np.ndarray,
    groups: Optional[Sequence] = None,
    near_normal: Optional[Sequence] = None,
) -> tuple[float, dict[str, Any]]:
    score_fn = partial(M.challenge_score, num_permutations=cfg.val_permutations)
    if cfg.select_metric == "tpr_at_5":
        return float(score_fn(labels, logits)), {}
    if cfg.select_metric == "auroc":
        return float(M.auroc(labels, logits)), {}
    if cfg.select_metric == "p2_near_normal":
        if near_normal is None:
            raise ValueError("select_metric='p2_near_normal' needs val_near_normal")
        return _p2_near_normal(cfg, labels, logits, near_normal)
    if cfg.select_metric == "worst_group":
        if groups is None:
            raise ValueError("select_metric='worst_group' needs val_groups")
        from src.compass.p5_worst_group import eligible_mask  # same rule as the reported P5

        groups = np.asarray(groups)
        keep, counts = eligible_mask(labels, groups, min_positives=cfg.min_positives_per_group,
                                     min_negatives=cfg.min_negatives_per_group)
        if not keep.any():
            return float("nan"), {"worst_group": None, "n_groups": 0, "eligibility": counts}
        worst, name, per_group = M.worst_group(
            labels[keep], logits[keep], groups[keep], metric=score_fn,
            min_positives=cfg.min_positives_per_group,
        )
        return float(worst), {"worst_group": None if name is None else str(name),
                              "n_groups": len(per_group), "eligibility": counts}
    raise ValueError(f"unknown select_metric {cfg.select_metric!r}")


def _p2_near_normal(cfg: HeadConfig, labels: np.ndarray, logits: np.ndarray,
                    near_normal: Sequence) -> tuple[float, dict[str, Any]]:
    """TPR@5% on (near-normal positives + all negatives) of the validation rows.

    The reported P2 construction (:func:`src.compass.p2_near_normal.partition`,
    six-label definition) applied to the inner fold; NaN when fewer than
    ``min_positives_p2`` near-normal positives exist.
    """
    import pandas as pd

    from src.compass.p2_near_normal import partition

    frame = pd.DataFrame({"label": np.asarray(labels, dtype=float),
                          "near_normal_six": np.asarray(near_normal, dtype=float)})
    part = partition(frame, "six")
    counts = part.counts()
    if counts["n_near_normal_pos"] < cfg.min_positives_p2 or counts["n_neg"] == 0:
        return float("nan"), counts
    m = part.eval_near_normal
    return float(M.challenge_score(labels[m], logits[m], num_permutations=cfg.val_permutations)), counts


def val_metrics(cfg: HeadConfig, labels: np.ndarray, logits: np.ndarray, groups: Optional[Sequence] = None,
                near_normal: Optional[Sequence] = None, normal_ecg: Optional[Sequence] = None) -> dict[str, float]:
    """Every selection metric computable on the validation rows (for logging and search tables)."""
    out: dict[str, float] = {}
    for name in SELECT_METRICS:
        if name == "worst_group" and groups is None:
            continue
        if name == "p2_near_normal" and near_normal is None:
            continue
        c = copy.copy(cfg)
        c.select_metric = name
        out[name] = _val_metric(c, labels, logits, groups, near_normal)[0]
    if near_normal is not None:
        # The abnormal arm and the (unequalised) gap, for the phenotype-bias check
        # on demographics candidates. Not a selection metric.
        nn_arr = np.asarray(near_normal, dtype=float)
        flipped = np.where(np.isnan(nn_arr), np.nan, 1.0 - nn_arr)
        out["p2_abnormal"] = _p2_near_normal(cfg, labels, logits, flipped)[0]
        out["p2_gap"] = out["p2_abnormal"] - out["p2_near_normal"]
    if normal_ecg is not None:
        # P2n: the same construction on the ``normal_ecg`` definition (strictly
        # normal ECGs, the ELSA-like stratum). Logged, not a selection metric.
        ne = np.asarray(normal_ecg, dtype=float)
        out["p2n_near_normal"] = _p2_near_normal(cfg, labels, logits, ne)[0]
        out["p2n_abnormal"] = _p2_near_normal(cfg, labels, logits, np.where(np.isnan(ne), np.nan, 1.0 - ne))[0]
        out["p2n_gap"] = out["p2n_abnormal"] - out["p2n_near_normal"]
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fit_head(
    feats,
    labels: Sequence[int],
    cfg: HeadConfig,
    seed: int,
    device: str | torch.device = "cpu",
    val: Optional[tuple] = None,
    val_groups: Optional[Sequence] = None,
    log_every: int = 50,
    verbose: bool = False,
    val_near_normal: Optional[Sequence] = None,
    log_all_val_metrics: bool = False,
    demo: Optional[tuple] = None,
    val_demo: Optional[tuple] = None,
    train_groups: Optional[Sequence] = None,
    unlabelled: Optional[Sequence] = None,
    aux: Optional[np.ndarray] = None,
    rhythm: Optional[np.ndarray] = None,
    val_rhythm: Optional[np.ndarray] = None,
    val_normal_ecg: Optional[Sequence] = None,
    strata: Optional[Sequence] = None,
    concept: Optional[Sequence] = None,
    crossfit_groups: Optional[Sequence] = None,
    row_sources: Optional[Sequence] = None,
    init_state: Optional[dict] = None,
    sample_weights: Optional[torch.Tensor] = None,
    aug_feats: Optional[Sequence] = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Fit an :class:`EnsembleHead` on ``feats`` with the anchor's recipe.

    Parameters
    ----------
    feats
        ``[N, 12, 768]`` -- ``np.memmap``, ``np.ndarray`` or tensor. Only the
        rows of the current minibatch are materialised.
    labels
        ``[N]`` binary ints.
    cfg
        :class:`HeadConfig`. ``epochs=1`` reproduces the anchor (see module doc
        for what that implies for the learning rate).
    seed
        Seeds torch (init + dropout) and the sampler.
    val
        Optional ``(val_feats, val_labels)``. When ``cfg.select_metric`` is set
        the epoch with the best validation metric is kept; when it is not set
        the metric is only logged. Rows in ``val`` must come from inner folds
        only -- the caller is responsible for that (project rule 4).
    val_groups
        Group ids aligned with ``val_labels``; required for ``worst_group``.
    val_near_normal
        ``near_normal_six`` aligned with ``val_labels``; required for
        ``p2_near_normal``.
    demo, val_demo
        ``(age, sex)`` raw arrays aligned with ``feats`` / ``val`` rows;
        required when ``cfg.demographics``. The age standardisation is fitted
        on ``demo`` (training rows only) and stored in the head.
    train_groups, unlabelled
        Per training row: group ids for ``loss='group_dro'``; the boolean
        "label 0 means unlabelled" mask for ``loss='nnpu'``.
    aux
        ``[N, 8]`` raw auxiliary targets (:func:`src.models.heads.aux_target_matrix`)
        aligned with ``feats``; required when ``cfg.aux_lambda > 0``. Age is
        standardised here with the training rows' statistics. The returned head
        is the Chagas path only (:meth:`AuxTaskHead.chagas_head`).
    rhythm, val_rhythm
        Raw rhythm descriptors ``[N, 10]`` (NaN = missing) aligned with
        ``feats`` / ``val`` rows; required when ``cfg.rhythm``. Imputation and
        standardisation are fitted on ``rhythm`` (training rows only).
    val_normal_ecg
        ``normal_ecg`` aligned with ``val_labels``: when given, the logged
        metrics include P2n (``p2n_near_normal``, ``p2n_abnormal``,
        ``p2n_gap``), the ``normal_ecg`` definition of the near-normal stratum.
    strata
        Per training row, the stratum the classes are balanced within when
        ``cfg.sampler == 'duration_stratified'`` (required then; ``src.run``
        passes ``duration_s >= 8``); not read otherwise, so the anchor's draws
        are unchanged whether or not it is given.
    concept
        Per training row, the concept class erased when ``cfg.erase`` is set
        (``src.run`` passes the recording source); required then, not read
        otherwise. The eraser is fitted on these rows only.
    crossfit_groups, row_sources
        Per training row, the patient key that groups H4's stage-1 cross-fit
        parts (required when ``cfg.neg_weighting`` is set, not read otherwise)
        and the recording source (optional; only logged).
    init_state, sample_weights
        The pieces H4's refit is made of (:func:`_fit_tailneg`): a state dict
        loaded after any fitted input transform and before the first step
        (a warm start), and per-row multinomial weights that replace the
        class-balanced draw. Not combinable with ``cfg.neg_weighting`` itself.
    aug_feats
        S4C H5 (``cfg.aug_views = K > 0``, required then, not read otherwise):
        K feature arrays aligned with ``feats`` -- the frozen encoder's
        features of K augmented views of each training row. Only the training
        draws read them; input transforms are fitted on, and everything else
        reads, the clean ``feats``.

    Weight averaging (``cfg.weight_avg``): with a validation fold and
    ``select_metric``, SWA picks its start epoch and EMA its (decay, epoch) on
    the validation rows; every averaged candidate is logged under
    ``avg_candidates`` (with ``val_all`` when ``log_all_val_metrics``). The
    raw per-epoch weights are still scored and logged but not returned.
    log_all_val_metrics
        Also log every computable selection metric per epoch under
        ``val_all`` (the head search reads it).

    Returns
    -------
    (head, log)
        ``head`` is in eval mode on ``device``, holding the selected weights.
        ``log`` has per-epoch ``train_loss``, ``lr_per_epoch``, ``val_metric``
        (or ``None``), ``best_epoch``, and the resolved config.
    """
    labels = np.asarray(labels).astype(np.int64)
    n = _n_rows(feats)
    if len(labels) != n:
        raise ValueError(f"labels ({len(labels)}) and feats ({n}) disagree on N")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary 0/1")
    if cfg.select_metric is not None and val is None:
        raise ValueError(f"select_metric={cfg.select_metric!r} requires val")
    if cfg.neg_weighting is not None:  # S4C H4: two-stage fit built from base-recipe fits on these rows only
        if init_state is not None or sample_weights is not None or val is not None:
            raise ValueError("neg_weighting builds its own warm start and sampler, and takes no val")
        return _fit_tailneg(feats, labels, cfg, seed, device, crossfit_groups=crossfit_groups,
                            row_sources=row_sources, concept=concept, verbose=verbose, log_every=log_every)
    if cfg.aug_views:
        if aug_feats is None or len(aug_feats) < cfg.aug_views:
            raise ValueError(f"aug_views={cfg.aug_views} needs aug_feats (that many arrays aligned with feats)")
        aug_feats = list(aug_feats)[: cfg.aug_views]
        for a in aug_feats:
            if tuple(a.shape) != tuple(feats.shape):
                raise ValueError(f"aug_feats shape {tuple(a.shape)} != feats {tuple(feats.shape)}")
    else:
        aug_feats = None
    if sample_weights is not None:
        sample_weights = torch.as_tensor(sample_weights, dtype=torch.float64)
        if sample_weights.shape != (n,) or not torch.isfinite(sample_weights).all() \
                or bool((sample_weights < 0).any()) or not float(sample_weights.sum()) > 0:
            raise ValueError(f"sample_weights must be {n} finite weights >= 0, not all 0")
        if cfg.sampler is not None or not cfg.balanced:
            raise ValueError("sample_weights replace the class-balanced draw; they need balanced: true, no sampler")
    strata_arr = None
    if cfg.sampler is not None:
        if strata is None:
            raise ValueError(f"sampler={cfg.sampler!r} needs strata aligned with the training rows")
        strata_arr = np.asarray(strata)
        if len(strata_arr) != n:
            raise ValueError(f"strata ({len(strata_arr)}) and feats ({n}) disagree on N")
        _sampler_weights(labels, strata_arr, cfg.sampler)  # fail before training if a cell is empty

    if cfg.kind == "attn_pool":  # S4C H6: per-lead token features [N, leads, tokens, dim + mask channel]
        if len(feats.shape) != 4:
            raise ValueError("kind='attn_pool' reads token features [N, leads, tokens, dim + 1]")
        n_leads, emb_dim = int(feats.shape[1]), int(feats.shape[3]) - TOKEN_MASK_CHANNELS
    else:
        n_leads, emb_dim = int(feats.shape[1]), int(feats.shape[2])
    device = torch.device(device)

    torch.manual_seed(seed)
    if cfg.kind in ("non_linear", "linear") and not cfg.head_kwargs and not cfg.demographics \
            and cfg.input_norm == "none" and not cfg.rhythm and cfg.erase == "none":
        head = EnsembleHead(n_leads=n_leads, emb_dim=emb_dim, kind=cfg.kind, dropout=cfg.dropout)
    else:
        head = build_head(cfg.kind, n_leads=n_leads, emb_dim=emb_dim, dropout=cfg.dropout,
                          demographics=cfg.demographics, input_norm=cfg.input_norm,
                          norm_dim=cfg.norm_dim if cfg.input_norm == "pca_whiten" else None, rhythm=cfg.rhythm,
                          erase=cfg.erase, **cfg.head_kwargs,
                          **({"n_queries": cfg.n_queries} if cfg.kind == "attn_pool" else {}))
    aux_t = None
    aux_info = None
    if cfg.aux_lambda > 0:
        if aux is None:
            raise ValueError("aux_lambda > 0 needs aux (the [N, 8] targets of aux_target_matrix)")
        aux_np = np.array(aux, dtype=np.float64, copy=True)
        if aux_np.shape != (n, N_AUX):
            raise ValueError(f"aux must be [{n}, {N_AUX}], got {aux_np.shape}")
        a_mean, a_std = age_stats(aux_np[:, 6])
        aux_np[:, 6] = (aux_np[:, 6] - a_mean) / a_std
        head = AuxTaskHead(head)
        aux_t = torch.from_numpy(aux_np.astype(np.float32)).to(device)
        fin = np.isfinite(aux_np)
        aux_info = {"n_present": fin.sum(axis=0).astype(int).tolist(),
                    "n_positive": [int(np.nansum(aux_np[:, j])) if j != 6 else None for j in range(N_AUX)],
                    "age_mean": a_mean, "age_std": a_std}
    d_train = d_val = None
    if cfg.demographics:
        if demo is None or (val is not None and val_demo is None):
            raise ValueError("demographics=True needs demo (and val_demo when val is given)")
        head.set_age_stats(demo[0])
        d_train = head.demo_matrix(*demo).to(device)
        if len(d_train) != n:
            raise ValueError(f"demo ({len(d_train)}) and feats ({n}) disagree on N")
        if val is not None:
            d_val = head.demo_matrix(*val_demo)
    r_train = r_val = None
    rhythm_info = None
    if cfg.rhythm:
        if rhythm is None or (val is not None and val_rhythm is None):
            raise ValueError("rhythm=True needs rhythm (and val_rhythm when val is given)")
        if np.asarray(rhythm).shape != (n, N_RHYTHM):
            raise ValueError(f"rhythm must be [{n}, {N_RHYTHM}], got {np.asarray(rhythm).shape}")
        rhythm_info = head.fit_rhythm_stats(rhythm)  # training rows only
        r_train = head.rhythm_matrix(rhythm).to(device)
        if val is not None:
            r_val = head.rhythm_matrix(val_rhythm)
    head.to(device)

    if cfg.preload:
        feats = _preload(feats, device)
        if val is not None:
            val = (_preload(val[0], device), val[1])

    # Input normalisation: statistics from the training rows only (``feats``;
    # ``val`` is the selection fold and is never read here).
    eraser = find_erasure(head)
    erase_info = None
    if eraser is not None:  # S4C H3: fitted on the training rows only, before any optimisation
        if concept is None:
            raise ValueError(f"erase={cfg.erase!r} needs concept (one class per training row)")
        erase_info = fit_leace(eraser, feats, concept)
    norm = find_input_norm(head)
    norm_info = fit_input_norm(norm, feats, eps=cfg.norm_eps) if norm is not None else None
    if init_state is not None:  # S4C H4 warm start: the base head, fitted input transforms included
        head.load_state_dict(init_state, strict=True)

    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.peak_lr, weight_decay=cfg.weight_decay)
    for name, arr in (("train_groups", train_groups), ("unlabelled", unlabelled)):
        if arr is not None and len(arr) != n:
            raise ValueError(f"{name} ({len(arr)}) and feats ({n}) disagree on N")
    loss_fn = _loss_fn(cfg, labels, device, train_groups=train_groups, unlabelled=unlabelled)
    penalty = getattr(head, "penalty", None)
    params = [p for p in head.parameters() if p.requires_grad]
    ema = _EMA(head, cfg.ema_decays) if cfg.weight_avg == "ema" else None
    swa_snaps: list[dict] = []
    gen = torch.Generator().manual_seed(seed)
    view_gen = torch.Generator().manual_seed(int(seed) + VIEW_SEED_OFFSET) if aug_feats is not None else None
    view_counts = np.zeros((cfg.aug_views + 1,), dtype=np.int64) if aug_feats is not None else None

    n_batches = n // cfg.batch_size if cfg.drop_last else math.ceil(n / cfg.batch_size)
    if n_batches == 0:
        raise ValueError(f"N={n} is smaller than one batch of {cfg.batch_size} with drop_last")
    per_step = cfg.schedule == "cosine"
    if per_step:
        scheduler = _cosine_schedule(optimizer, cfg.warmup_steps, cfg.epochs * n_batches)
    else:
        scheduler = _build_schedule(optimizer, cfg)

    log: dict[str, Any] = {
        "config": cfg.to_dict(),
        "seed": seed,
        "n_train": n,
        "n_pos": int(labels.sum()),
        "n_batches_per_epoch": n_batches,
        "peak_lr": cfg.peak_lr,
        "lr_per_epoch": [],
        "train_loss": [],
        "val_metric": [],
        "val_detail": [],
        "val_all": [],
        "select_metric": cfg.select_metric,
        "best_epoch": None,
        "stopped_early": False,
        "seconds": None,
        "avg_candidates": [],
        "aux": aux_info,
        "input_norm": norm_info,
        "erasure": erase_info,
        "rhythm": rhythm_info,
    }
    if strata_arr is not None:
        log["sampler"] = (age_matched_table(labels, strata_arr) if cfg.sampler == "age_matched"
                          else sampler_table(labels, strata_arr))
    if sample_weights is not None:
        sw = sample_weights.numpy()
        log["sample_weights"] = {"pos_mass": float(sw[labels == 1].sum() / sw.sum()), "n": n,
                                 "warm_start": init_state is not None}

    best_score = -math.inf
    best_state = None
    best_epoch = None
    since_improve = 0
    t0 = time.time()
    eval_head = copy.deepcopy(head) if cfg.weight_avg != "none" and val is not None else None

    def score_val(model: nn.Module) -> tuple[float, dict, Optional[dict]]:
        v_feats, v_labels = val[0], np.asarray(val[1]).astype(np.int64)
        v_logits = predict_head(model, v_feats, device, demo=d_val, rhythm=r_val)
        v_all = val_metrics(cfg, v_labels, v_logits, val_groups, val_near_normal, val_normal_ecg) \
            if log_all_val_metrics else None
        if cfg.select_metric is not None:
            sc, det = _val_metric(cfg, v_labels, v_logits, val_groups, val_near_normal)
        else:
            sc = float(M.challenge_score(v_labels, v_logits, num_permutations=cfg.val_permutations))
            det = {}
        return float(sc), det, v_all

    for epoch in range(cfg.epochs):
        head.train()
        lr_now = optimizer.param_groups[0]["lr"]
        log["lr_per_epoch"].append(float(lr_now))

        order = _epoch_order(labels, cfg, gen, strata_arr, sample_weights)
        running, seen = 0.0, 0
        for b in range(n_batches):
            idx = order[b * cfg.batch_size : (b + 1) * cfg.batch_size]
            if aug_feats is not None:  # S4C H5: each draw takes clean or one of the K views, uniformly
                views = torch.randint(0, cfg.aug_views + 1, (len(idx),), generator=view_gen).numpy()
                view_counts += np.bincount(views, minlength=cfg.aug_views + 1)
                x = _gather_views(feats, aug_feats, idx, views).to(device, non_blocking=True)
            else:
                x = _gather(feats, idx).to(device, non_blocking=True)
            y = torch.from_numpy(labels[np.sort(idx)]).float().to(device)
            optimizer.zero_grad(set_to_none=True)
            idx_t = torch.from_numpy(np.sort(idx)).to(device)
            d_b = d_train[idx_t.to(d_train.device)] if d_train is not None else None
            r_b = r_train[idx_t.to(r_train.device)] if r_train is not None else None

            def batch_loss() -> torch.Tensor:
                if aux_t is not None:
                    logits, a_out = head.forward_with_aux(x, d_b, r_b)
                    out = loss_fn(logits, y, idx_t) + cfg.aux_lambda * _aux_loss(a_out, aux_t[idx_t])
                else:
                    logits = call_head(head, x, d_b, r_b)
                    out = loss_fn(logits, y, idx_t)
                if penalty is not None:
                    out = out + penalty()
                return out

            loss = batch_loss()
            loss.backward()
            if cfg.sam_rho > 0:
                eps = _sam_perturb(params, cfg.sam_rho)
                optimizer.zero_grad(set_to_none=True)
                batch_loss().backward()
                with torch.no_grad():
                    for p_, e_ in zip(params, eps):
                        if e_ is not None:
                            p_.sub_(e_)
            optimizer.step()
            if ema is not None:
                ema.update(head)
            if per_step:
                scheduler.step()
            running += float(loss.item()) * len(idx)
            seen += len(idx)
            if verbose and log_every and (b + 1) % log_every == 0:
                print(f"epoch {epoch} batch {b + 1}/{n_batches} loss {running / seen:.4f}")

        if not per_step:
            scheduler.step()
        log["train_loss"].append(running / max(seen, 1))

        if cfg.weight_avg == "swa":
            swa_snaps.append({k: v.detach().to("cpu", copy=True) for k, v in head.state_dict().items()})

        if val is not None:
            score, detail, v_all = score_val(head)
            if log_all_val_metrics:
                log["val_all"].append(v_all)
            log["val_metric"].append(score)
            log["val_detail"].append(detail)
            if verbose:
                print(f"epoch {epoch} val {cfg.select_metric or 'tpr_at_5'}={score:.4f}")

            if ema is not None:
                for dcy in ema.decays:
                    st = ema.state_dict_for(head, dcy)
                    eval_head.load_state_dict(st)
                    e_score, _, e_all = score_val(eval_head)
                    log["avg_candidates"].append({"name": f"ema{dcy:g}_e{epoch}", "decay": dcy, "epoch": epoch,
                                                  "score": e_score, "val_all": e_all})
                    if cfg.select_metric is not None and (
                            best_state is None or (math.isfinite(e_score) and
                                                   (not math.isfinite(best_score) or e_score > best_score))):
                        best_score, best_epoch, best_state = e_score, epoch, st
                        log["weight_avg_choice"] = {"kind": "ema", "decay": dcy, "epoch": epoch}
            elif cfg.weight_avg == "swa":
                pass
            elif cfg.select_metric is not None:
                better = math.isfinite(score) and (not math.isfinite(best_score) or score > best_score)
                if better or best_state is None:
                    best_score, best_epoch, since_improve = score, epoch, 0
                    best_state = copy.deepcopy(head.state_dict())
                else:
                    since_improve += 1
                    if cfg.patience is not None and since_improve >= cfg.patience:
                        log["stopped_early"] = True
                        break
        else:
            log["val_metric"].append(None)
            log["val_detail"].append({})

    if cfg.weight_avg == "swa":
        n_ep = len(swa_snaps)
        if cfg.swa_start is not None or val is None or cfg.select_metric is None:
            s0 = min(int(cfg.swa_start if cfg.swa_start is not None else n_ep // 2), n_ep - 1)
            best_state = _average_states(swa_snaps[s0:])
            best_epoch, best_score = s0, None
            log["avg_candidates"].append({"name": f"swa_s{s0}", "start": s0, "score": None, "val_all": None})
        else:
            best_score, best_state, best_epoch = -math.inf, None, None
            for s0 in range(n_ep - 1, -1, -1):
                st = _average_states(swa_snaps[s0:])
                eval_head.load_state_dict(st)
                e_score, _, e_all = score_val(eval_head)
                log["avg_candidates"].append({"name": f"swa_s{s0}", "start": s0, "score": e_score, "val_all": e_all})
                if best_state is None or (math.isfinite(e_score) and (not math.isfinite(best_score)
                                                                      or e_score > best_score)):
                    best_score, best_epoch, best_state = e_score, s0, st
        best_state = {k: v.to(device) for k, v in best_state.items()}
        log["weight_avg_choice"] = {"kind": "swa", "start": best_epoch, "n_epochs": n_ep}
        swa_snaps.clear()
    elif ema is not None and best_state is None:
        best_state = ema.state_dict_for(head, ema.decays[0])
        best_epoch, best_score = cfg.epochs - 1, None
        log["weight_avg_choice"] = {"kind": "ema", "decay": ema.decays[0], "epoch": best_epoch}

    if best_state is not None:
        head.load_state_dict(best_state)
        log["best_epoch"] = best_epoch
        log["best_val_metric"] = best_score
    else:
        log["best_epoch"] = cfg.epochs - 1

    if view_counts is not None:
        log["aug_views"] = {"k": cfg.aug_views, "draws_per_view": view_counts.tolist()}
    if isinstance(head, AuxTaskHead):
        head = head.chagas_head()  # the auxiliary read-out is training-time only
    if isinstance(loss_fn, _GroupDRO):
        log["dro_q"] = loss_fn.state()
    lw = getattr(getattr(head, "base", head), "lead_weights_now", None)
    if lw is not None and lw() is not None:
        log["lead_weights"] = [float(v) for v in lw().detach().cpu()]
    log["seconds"] = time.time() - t0
    head.eval()
    return head, log


@torch.no_grad()
def predict_head(
    head: nn.Module,
    feats,
    device: str | torch.device = "cpu",
    batch_size: int = 4096,
    demo=None,
    rhythm=None,
) -> np.ndarray:
    """Logits ``[N]`` for every row of ``feats``, read in contiguous blocks.

    Returns raw logits, not probabilities: every metric in the project is
    rank-based or takes logits, and the anchor's own 'probability' column is a
    logit too (S0.5). Apply a sigmoid yourself before ECE. A head fitted with
    demographics needs ``demo``: an ``(age, sex)`` tuple of raw arrays or a
    ``[N, 4]`` tensor; one fitted with the rhythm view needs ``rhythm``: raw
    descriptors ``[N, 10]`` (NaN = missing) or the ``[N, 20]`` tensor of
    ``head.rhythm_matrix``.
    """
    device = torch.device(device)
    head = head.to(device)
    was_training = head.training
    head.eval()
    n = _n_rows(feats)
    if len(feats.shape) == 4:  # S4C H6 token features: ~0.9 MB per row in float32, so smaller blocks
        batch_size = min(batch_size, 256)
    uses_demo = bool(getattr(head, "uses_demographics", False))
    if uses_demo:
        if demo is None:
            raise ValueError("head uses demographics; pass demo=(age, sex)")
        if not isinstance(demo, torch.Tensor):
            demo = head.demo_matrix(*demo)
        if len(demo) != n:
            raise ValueError(f"demo ({len(demo)}) and feats ({n}) disagree on N")
    uses_rhythm = bool(getattr(head, "uses_rhythm", False))
    if uses_rhythm:
        if rhythm is None:
            raise ValueError("head uses the rhythm view; pass rhythm=[N, 10] raw descriptors")
        if not isinstance(rhythm, torch.Tensor):
            rhythm = head.rhythm_matrix(rhythm)
        if len(rhythm) != n:
            raise ValueError(f"rhythm ({len(rhythm)}) and feats ({n}) disagree on N")
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        if isinstance(feats, torch.Tensor):
            x = feats[start:stop].float()
        else:
            x = torch.from_numpy(np.array(feats[start:stop], dtype=np.float32, copy=True))
        d = demo[start:stop].to(device) if uses_demo else None
        r = rhythm[start:stop].to(device) if uses_rhythm else None
        out[start:stop] = call_head(head, x.to(device), d, r).float().cpu().numpy()
    if was_training:
        head.train()
    return out


__all__ = ["HeadConfig", "LOSSES", "SCHEDULES", "SELECT_METRICS", "fit_head", "predict_head", "val_metrics"]
