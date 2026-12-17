"""S2.3 -- representation-structure probes on a frozen encoder's feature cache.

What
----
Descriptive quantities of the per-lead embeddings ``[N, 12, 768]`` that
``src.data.features`` caches for an ``encoder_id``, computed on the reporting
fold ``k`` and registered as scalar rows (``eval_set = S23_<probe>_<variant>``).
The first four probes below have been registered since S2.3; their names and
meaning are frozen (the registry is append-only). The centred-geometry probes
and the linear content probe were added by D-034.

``interlead_cosine`` (metric ``cosine``) -- **UNCENTRED (D-034)**
    Mean pairwise cosine similarity between the twelve *raw* per-lead
    embeddings of one record (66 unordered pairs), averaged over records.
    Computed on the ``mean`` tokens (what the anchor's MSE-alignment term acts
    on) and on the ``cls`` tokens (what the classifier head reads). The
    batch-averaged ``[12, 12]`` matrix is written to ``representation.json``
    in the run dir. Interval: 1000x bootstrap over records. **Read with
    D-034:** every embedding carries a large shared offset (anisotropy below),
    so this number measures the offset, not the lead geometry -- a value near
    1 is *not* evidence of collapsed lead structure. Every
    ``S23_interlead_cosine_{mean,cls}`` row in the registry is this uncentred
    quantity; the centred one is ``S23_interlead_cosine_centred_*``.

``lead_identity_probe`` (metric ``accuracy``)
    A 12-way logistic regression (``lbfgs``, ``max_iter=2000``) predicting
    which lead an embedding came from, fitted on training-pool records and
    scored by balanced accuracy on fold ``k`` (``src.eval.metrics
    .balanced_accuracy``; chance ``1/12``). **Read this with care for the
    anchor:** its encoder is lead-agnostic -- ``num_leads=1``, one lead
    embedding shared by all twelve leads, every lead pushed through the same
    weights -- so nothing in the network *knows* which lead it is looking at.
    A value far above ``1/12`` therefore measures how lead-specific the *input
    statistics* are (V1's morphology differs from aVL's) and how much of that
    survives the encoder; it is not evidence of an identity embedding. For
    the S4.1 joint encoders (``num_leads=12``) the two are confounded and the
    anchor value is the baseline to compare against. Interval: bootstrap over
    test *records* (the twelve rows of one record are not independent).

``rbbb_decodability`` (metric ``auroc``)
    AUROC of a logistic probe predicting the CODE-15% text-mined RBBB label
    (metadata column ``RBBB``; CODE rows only, SaMi-Trop carries no
    conduction labels and PTB-XL's are cardiologist-derived) from (a) lead
    V1's embedding and (b) the mean over the twelve leads. RBBB is defined by
    what V1 does that the lateral leads do not, so an alignment term that
    pulls the leads together should show up here first: if (a) stops beating
    (b), the inter-lead contrast the label lives in has been averaged away.
    ``src.eval.metrics.auroc`` with ``src.eval.metrics.bootstrap_ci`` over
    test rows (label-stratified).

``effective_rank`` (metric ``rank``)
    ``exp(H(p))`` with ``p`` the normalised singular values of the centred
    ``[n * 12, 768]`` embedding matrix (Roy & Vetterli 2007; the RankMe
    quantity), pooled over leads and, per lead, in the JSON. Interval:
    bootstrap over records. Singular values come from the eigenvalues of the
    weighted Gram matrix, so a replicate costs one ``[n*12, 768]`` matmul
    rather than an SVD. The statistic is biased downward under resampling
    (duplicated records add no new directions), and at scale the bias
    exceeds the spread, so the plain percentile interval sits entirely
    below the point -- and the basic (reverse-percentile) interval, being its
    mirror image, entirely above it. The row therefore reports the
    percentile interval recentred by the bootstrap bias estimate
    ``b = mean(replicates) - value`` (``[q2.5 - b, q97.5 - b]``): its width
    is the usable quantity, its location is the point. The raw percentile
    interval and ``b`` are in ``representation.json`` and the ``notes``.
    (This rank has always been centred -- on the test block's own mean.)

D-034 additions. The centre ``mu`` is the pooled mean (over records *and*
leads) of the fold's training-pool subsample; it is estimated on the pool and
held fixed, the statistic is evaluated on the fold-``k`` subsample, and the
interval is a bootstrap over test records (``mu`` is not resampled: it
averages 12 x ``--subsample`` vectors, so its sampling error is negligible
next to the test-record spread).

``interlead_cosine_centred`` (metric ``cosine``)
    The same 66-pair per-record mean cosine as ``interlead_cosine``, computed
    on ``z - mu``. Invariant to any offset shared by all embeddings (up to the
    estimation of ``mu``). Near 1 means the leads of a record point the same
    way *relative to the population*: genuine lead-invariance. The centred
    ``[12, 12]`` matrix goes to ``representation.json``.

``lead_specific_share`` (metric ``share``)
    ``sum_b sum_l ||z_bl - zbar_b||^2 / sum_b sum_l ||z_bl - mu||^2``, with
    ``zbar_b`` the record's mean over its twelve leads: the fraction of the
    centred variance that lives *within* a record, between its leads. 0 means
    every lead of a record carries the same vector (a lead-invariant code); a
    lead-specific offset common to all records counts as lead-specific
    variance, as it does in DIAGNOSIS.md's correction table. The numerator
    does not depend on ``mu``. Interval: bootstrap of the ratio of sums.

``anisotropy`` (metric ``ratio``)
    ``||mu||^2 / E||z - mu||^2`` over test records and leads: how large the
    shared offset is relative to the spread around it. The uncentred cosine
    is dominated by the offset when this is large. Interval: bootstrap over
    test records of the denominator.

``content_probe`` (metric ``auroc``)
    Linear Chagas content, research note R1's design: twelve per-lead logistic
    regressions (features standardised per lead on the training rows,
    ``C = 0.05``, ``class_weight='balanced'``, ``lbfgs`` up to 3000
    iterations), logits averaged over the leads -- the anchor head's
    structure, linearised, and blind to per-dimension scale and offset by
    construction, so it separates *what* the representation linearly
    contains from how its geometry meets an unnormalised head. Fitted on the
    training pool: the pool subsample plus **every** labelled pool positive
    (the probe is positive-limited). Scored on fold ``k``: the fold
    subsample plus every fold-``k`` positive, so the negatives are a seeded
    random subsample of the fold and the positives are complete. Three eval
    sets per kind: ``S23_content_probe_<kind>`` (all positives vs all
    negatives), ``S23_content_probe_near_normal_<kind>`` and
    ``S23_content_probe_abnormal_<kind>`` (the positives of that P2
    six-label stratum, ``src.compass.p2_near_normal.partition``, vs all
    negatives; SaMi-Trop positives carry no six-label annotation and enter
    only the overall set, exactly as in P2). AUROC through
    ``src.eval.metrics.auroc``, interval ``src.eval.metrics.bootstrap_ci``
    (label-stratified). TPR@5% is not computed: the negatives are
    subsampled and the probe is a diagnostic, not a detector.

Why
---
PLAN.md S2.3 is the "before" for S4.1: it establishes whether the anchor's
MSE alignment has already collapsed lead structure (centred cosine near 1,
lead-specific share near 0, lead probe near chance, rank near 1, RBBB no
better from V1 than from the pooled embedding) before any objective is
varied. The same numbers are what S4.1 reads for every objective x beta
cell, on the same fold and seed protocol, which is why they are registry rows
and not a notebook. D-034 showed that the uncentred cosine answers a
different question (how large the shared offset is), hence the centred rows;
the content probe tells a loss of information apart from a change of
geometry.

Protocol
--------
* Rows: the world is ``metadata.parquet`` + the frozen splits, restricted to
  rows kept under the label policy (``src.run.select_labels``) and to rows
  whose features are valid. The Chagas label is used only by the content
  probe (and its row selection, which adds every positive). Pool = every
  outer fold but ``k``; test = fold ``k``. Both are subsampled with
  ``default_rng(seed)`` to ``--subsample`` records (default 20,000) for
  tractability. The lead-identity probe trains on ``--lead-probe-records``
  pool records (twelve rows each), a further seeded subsample of the pool
  subsample, because a 12-class ``lbfgs`` fit on 240k x 768 rows is minutes
  where 60k is seconds and the accuracy has already saturated.
* Leakage: :func:`select_rows` runs :func:`check_disjoint` (which wraps
  ``src.run.assert_no_leakage``) on the pool rows it returns, and :func:`run`
  re-runs it on the actual pool and lead-probe rows against the actual test
  rows before any feature is read, so the guard holds even if ``select_rows``
  is replaced; the content-probe rows (:func:`select_content_rows`) are
  checked the same way, in both places. Nothing that fits reads fold ``k``.
* Row order: ``src.run.check_records_hash`` compares the metadata ``record``
  order against the ``signal_records_sha256`` the feature cache was encoded
  on (a same-``N`` cache built for a different order would silently mis-assign
  folds and RBBB labels); the result is stored in ``run.json``.
* ``--n-bootstrap`` must be >= 1 (paper rows need 1000x; CIs are mandatory).
* Registry: one ``ScalarResult`` per (probe, variant) through
  ``src.eval.report.register_scalar`` with ``notes`` carrying
  ``task=S2.3 policy=<policy>`` (ARCHITECTURE.md notes convention). The
  ``eval_set`` carries the feature kind as a suffix (``_mean`` / ``_cls``,
  and ``_v1_cls`` / ``_leadmean_cls`` for RBBB, ``_near_normal_cls`` /
  ``_abnormal_cls`` for the content-probe strata) because the two kinds would
  otherwise share one ``paper_ready`` group and be averaged as if they were
  seeds.
* ``--new-only`` computes and registers only the D-034 eval sets
  (:data:`NEW_PROBES`) under ``run_id = repr2_<encoder_id>_f<k>_s<s>``, for
  encoders whose ``repr_<encoder_id>_f<k>_s<s>`` run already registered the
  original rows (append-only: those are never re-written). It draws the same
  row plan from the same seed, so its pool/test subsamples are the original
  run's. Without the flag every probe runs under ``repr_...``.
* ``--io-threads`` reads cache rows with parallel ``pread`` calls: the caches
  live on NFS, where a single-threaded random read of 36 KB rows manages a
  few dozen rows per second. The rows read are the same either way.

CLI::

    python -m src.compass.representation --encoder-id anchor_good_disco \\
        --outer-fold 2 --seed 0 [--subsample 20000] [--kinds mean,cls] \\
        [--objective mse_align --beta 1.0|none] [--label-policy any_positive] \\
        [--metadata data/cache/metadata.parquet] [--splits configs/splits/frozen_splits.json] \\
        [--features-root data/cache/features] [--registry-path results/registry.jsonl] \\
        [--out-dir results/runs/repr_<encoder_id>_f<k>_s<s>] [--device cpu] [--threads 8] \\
        [--io-threads 16] [--new-only] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compass import p2_near_normal  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402
from src.eval import report  # noqa: E402
from src.eval.report import ScalarResult  # noqa: E402
from src.run import (  # noqa: E402
    LeakageError,
    assert_no_leakage,
    check_records_hash,
    existing_run,
    load_world,
    select_labels,
)

TASK = "S2.3"
N_LEADS = 12
#: WFDB header order, the order of axis 1 in every feature cache.
LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
V1 = LEAD_NAMES.index("V1")
CODE_SOURCE = "CODE-15%"
KINDS = ("mean", "cls")
#: The probes registered since S2.3. Names and meaning are frozen (append-only
#: registry); ``interlead_cosine`` is the UNCENTRED cosine (D-034).
ORIGINAL_PROBES = ("interlead_cosine", "lead_identity_probe", "rbbb_decodability", "effective_rank")
#: D-034: geometry centred on the training-pool mean, and R1's linear content probe.
CENTRED_PROBES = ("interlead_cosine_centred", "lead_specific_share", "anisotropy")
CONTENT_PROBE = "content_probe"
NEW_PROBES = CENTRED_PROBES + (CONTENT_PROBE,)
PROBES = ORIGINAL_PROBES + NEW_PROBES
#: Registry metric name per probe (ARCHITECTURE.md, S2.3 scalars).
METRIC = {"interlead_cosine": "cosine", "lead_identity_probe": "accuracy",
          "rbbb_decodability": "auroc", "effective_rank": "rank",
          "interlead_cosine_centred": "cosine", "lead_specific_share": "share",
          "anisotropy": "ratio", "content_probe": "auroc"}
CHANCE_LEAD_PROBE = 1.0 / N_LEADS
#: lbfgs iteration cap of every probe; ``n_iter == MAX_ITER`` means it did not converge.
MAX_ITER = 2000
DEFAULT_SUBSAMPLE = 20_000
DEFAULT_LEAD_PROBE_RECORDS = 5_000
#: Registry objective/beta for the shipped anchor (its pretraining used MSE alignment at beta 1).
ANCHOR_OBJECTIVE, ANCHOR_BETA = "mse_align", 1.0
#: Content probe (research note R1, section 1.4-results): per-lead standardised
#: logistic regression, logits averaged over leads.
CONTENT_C = 0.05
CONTENT_MAX_ITER = 3000
#: Positive strata of the content probe; "all" is every positive of the fold,
#: the other two are the P2 six-label partition (positives of the stratum vs all negatives).
CONTENT_STRATA = ("all", "near_normal", "abnormal")
CONTENT_DEFINITION = "six"
#: run_id prefix of ``--new-only`` runs (the original rows live under ``repr_``).
NEW_ONLY_RUN_PREFIX = "repr2"
DEFAULT_IO_THREADS = 16


def eval_set_name(probe: str, variant: str) -> str:
    """``S23_<probe>_<variant>``; ``variant`` names the feature kind (and lead view)."""
    if probe not in PROBES:
        raise ValueError(f"unknown probe {probe!r}; one of {PROBES}")
    return f"S23_{probe}_{variant}"


def content_eval_set(stratum: str, kind: str) -> str:
    """``S23_content_probe_<kind>`` for all positives, else ``S23_content_probe_<stratum>_<kind>``."""
    if stratum not in CONTENT_STRATA:
        raise ValueError(f"unknown content-probe stratum {stratum!r}; one of {CONTENT_STRATA}")
    return eval_set_name(CONTENT_PROBE, kind if stratum == "all" else f"{stratum}_{kind}")


def new_eval_sets(kinds: Sequence[str] = KINDS) -> list[str]:
    """Every D-034 eval set a run registers for ``kinds`` (when each content stratum has positives)."""
    out = []
    for kd in kinds:
        out += [eval_set_name(p, kd) for p in CENTRED_PROBES]
        out += [content_eval_set(s, kd) for s in CONTENT_STRATA]
    return out


# ---------------------------------------------------------------------------
# Statistics on an in-memory [n, 12, D] block
# ---------------------------------------------------------------------------


def _check_block(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)
    if z.ndim != 3 or z.shape[1] != N_LEADS:
        raise ValueError(f"expected [n, {N_LEADS}, D], got {z.shape}")
    return z


def interlead_cosine(
    z: np.ndarray, chunk: int = 4096, *, center: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-record mean cosine over the 66 unordered lead pairs, and the
    record-averaged ``[12, 12]`` cosine matrix.

    Returns ``(per_record [n], matrix [12, 12])``. Zero-norm leads (a failed
    row that slipped through) get cosine 0 rather than NaN. ``center`` (``[D]``)
    is subtracted from every embedding first; the default ``None`` is the
    UNCENTRED cosine that every ``S23_interlead_cosine_{mean,cls}`` row holds
    (D-034) -- see :func:`centred_interlead_cosine`.
    """
    z = _check_block(z)
    n = z.shape[0]
    iu = np.triu_indices(N_LEADS, k=1)
    per_record = np.empty(n, dtype=np.float64)
    matrix = np.zeros((N_LEADS, N_LEADS), dtype=np.float64)
    c = None if center is None else _check_centre(center, z.shape[2])
    for s in range(0, n, chunk):
        blk = z[s:s + chunk].astype(np.float64)
        if c is not None:
            blk -= c
        norm = np.linalg.norm(blk, axis=-1, keepdims=True)
        zn = np.divide(blk, norm, out=np.zeros_like(blk), where=norm > 0)
        cos = np.einsum("bid,bjd->bij", zn, zn)
        per_record[s:s + chunk] = cos[:, iu[0], iu[1]].mean(axis=1)
        matrix += cos.sum(axis=0)
    return per_record, matrix / max(n, 1)


def bootstrap_mean(values: np.ndarray, *, n_bootstrap: int, seed: int) -> tuple[float, float]:
    """Percentile interval of the mean of ``values`` under resampling with
    replacement; ``(nan, nan)`` when ``n_bootstrap <= 0`` (callers collapse
    that to the point)."""
    values = np.asarray(values, dtype=np.float64)
    if n_bootstrap <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(values)
    reps = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        reps[b] = values[rng.integers(0, n, size=n)].mean()
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_ratio(num: np.ndarray, den: np.ndarray, *, n_bootstrap: int, seed: int) -> tuple[float, float]:
    """Percentile interval of ``sum(num) / sum(den)`` under resampling records
    (the paired entries of ``num`` and ``den``) with replacement; ``(nan, nan)``
    when ``n_bootstrap <= 0``."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    if num.shape != den.shape or num.ndim != 1:
        raise ValueError(f"num and den must be matching 1-d arrays, got {num.shape} and {den.shape}")
    if n_bootstrap <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(num)
    reps = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        w = np.bincount(rng.integers(0, n, size=n), minlength=n)
        d = float(w @ den)
        reps[b] = float(w @ num) / d if d > 0 else np.nan
    reps = reps[np.isfinite(reps)]
    if reps.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# D-034: geometry centred on the training-pool mean
# ---------------------------------------------------------------------------


def _check_centre(mu: np.ndarray, d: int) -> np.ndarray:
    mu = np.asarray(mu, dtype=np.float64)
    if mu.shape != (d,):
        raise ValueError(f"centre must have shape ({d},), got {mu.shape}")
    return mu


def pooled_mean(z: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Mean of ``z [n, 12, D]`` over records *and* leads (float64 ``[D]``).

    The D-034 centre: :func:`run` takes it on the fold's training-pool
    subsample and holds it fixed while the statistics are evaluated on fold
    ``k``. (Centring on per-lead means instead would also remove the
    lead-specific offsets, which this module counts as lead-specific variance.)
    """
    z = _check_block(z)
    n, _, d = z.shape
    if n == 0:
        raise ValueError("pooled_mean of an empty block")
    acc = np.zeros(d, dtype=np.float64)
    for s in range(0, n, chunk):
        acc += z[s:s + chunk].astype(np.float64).sum(axis=(0, 1))
    return acc / (n * N_LEADS)


def centred_interlead_cosine(z: np.ndarray, mu: np.ndarray, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """:func:`interlead_cosine` of ``z - mu``: ``(per_record [n], matrix [12, 12])``.

    Adding the same vector to every embedding and to ``mu`` leaves it unchanged,
    which is the point: the uncentred cosine of an embedding with a large shared
    offset is close to 1 whatever the leads do around it (D-034).
    """
    return interlead_cosine(z, chunk, center=mu)


def lead_variance_terms(z: np.ndarray, mu: np.ndarray, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Per-record ``(within [n], total [n])`` squared norms.

    ``within_b = sum_l ||z_bl - zbar_b||^2`` with ``zbar_b = mean_l z_bl`` (the
    variance between the record's leads; independent of ``mu``) and
    ``total_b = sum_l ||z_bl - mu||^2`` (the record's centred variance).
    """
    z = _check_block(z)
    mu = _check_centre(mu, z.shape[2])
    n = z.shape[0]
    within = np.empty(n, dtype=np.float64)
    total = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk):
        blk = z[s:s + chunk].astype(np.float64) - mu
        total[s:s + chunk] = np.einsum("bld,bld->b", blk, blk)
        blk -= blk.mean(axis=1, keepdims=True)
        within[s:s + chunk] = np.einsum("bld,bld->b", blk, blk)
    return within, total


def lead_specific_share(z: np.ndarray, mu: np.ndarray) -> float:
    """``sum_b within_b / sum_b total_b`` (:func:`lead_variance_terms`): the share
    of the centred variance that lies between the leads of one record."""
    within, total = lead_variance_terms(z, mu)
    t = float(total.sum())
    return float(within.sum()) / t if t > 0 else float("nan")


def anisotropy(z: np.ndarray, mu: np.ndarray) -> float:
    """``||mu||^2 / E||z - mu||^2``, the expectation over records and leads of ``z``."""
    _, total = lead_variance_terms(z, mu)
    mean_sq = float(total.sum()) / (len(total) * N_LEADS) if len(total) else float("nan")
    mu = np.asarray(mu, dtype=np.float64)
    return float(mu @ mu) / mean_sq if mean_sq > 0 else float("nan")


def _erank_from_gram(gram) -> float:
    """Effective rank from a (centred) Gram matrix ``X^T X``: singular values are
    the square roots of its eigenvalues. The eigendecomposition runs in torch
    (its thread pool is bounded by :func:`limit_threads`; an unbounded OpenBLAS
    pool on an 80-core host made the numpy version pathologically slow)."""
    g = gram if isinstance(gram, torch.Tensor) else torch.from_numpy(np.asarray(gram))
    eig = torch.linalg.eigvalsh(g.double().cpu()).numpy()
    s = np.sqrt(np.clip(eig, 0.0, None))
    total = s.sum()
    if total <= 0:
        return float("nan")
    p = s / total
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def effective_rank(m: np.ndarray) -> float:
    """``exp(entropy(normalised singular values))`` of the column-centred ``m [rows, D]``."""
    m = np.asarray(m, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError(f"expected [rows, D], got {m.shape}")
    m = m - m.mean(axis=0, keepdims=True)
    return _erank_from_gram(m.T @ m)


def effective_rank_records(
    z: np.ndarray, *, n_bootstrap: int, seed: int, device: str = "cpu",
) -> tuple[float, float, float, list[float]]:
    """Pooled effective rank of ``z [n, 12, D]`` with a record-level bootstrap,
    plus per-lead point estimates.

    Every replicate re-weights records by their multinomial bootstrap count
    ``w`` and forms the centred Gram ``X^T W X - N_w mu_w mu_w^T`` on the
    matrix pre-centred by the full-sample mean (so the correction stays
    numerically small), which is one ``[n*12, D] x [n*12, D]`` matmul on
    ``device``. Returns ``(value, ci_low, ci_high, per_lead, info)``.

    Resampled duplicates lower every replicate's rank, so when the bias
    exceeds the spread the plain percentile interval lies entirely below the
    point and the basic interval ``2 * value - q`` entirely above it. The
    interval returned is the percentile interval shifted by the bias estimate
    ``b = mean(replicates) - value`` -- percentile width, located at the
    point -- and ``info`` carries the raw ``percentile`` interval and ``bias``.
    ``(nan, nan)`` and an empty ``info`` when ``n_bootstrap <= 0``.
    """
    z = _check_block(z)
    n, L, d = z.shape
    x = torch.from_numpy(z.reshape(n * L, d)).to(device)
    x = x - x.mean(dim=0, keepdim=True)
    ones = torch.ones(n * L, device=device)

    def weighted_erank(w_rows: torch.Tensor) -> float:
        xw = x * w_rows[:, None]
        n_w = float(w_rows.sum())
        mu = xw.sum(dim=0) / n_w
        gram = (x.T @ xw).double() - n_w * torch.outer(mu, mu).double()
        return _erank_from_gram(gram)

    value = weighted_erank(ones)
    per_lead = [effective_rank(z[:, lead, :]) for lead in range(L)]
    if n_bootstrap <= 0:
        return value, float("nan"), float("nan"), per_lead, {}
    rng = np.random.default_rng(seed)
    reps = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        counts = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(np.float32)
        w_rows = torch.from_numpy(np.repeat(counts, L)).to(device)
        reps[b] = weighted_erank(w_rows)
    q_lo, q_hi = (float(v) for v in np.percentile(reps, [2.5, 97.5]))
    bias = float(reps.mean() - value)
    info = {"percentile": [q_lo, q_hi], "bias": bias, "n_bootstrap": int(n_bootstrap)}
    return value, q_lo - bias, q_hi - bias, per_lead, info


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def _fit_logreg(x_train: np.ndarray, y_train: np.ndarray, seed: int, **kw) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler().fit(x_train)
    clf = LogisticRegression(solver="lbfgs", max_iter=MAX_ITER, random_state=seed, **kw)
    clf.fit(scaler.transform(x_train), y_train)
    return scaler, clf


def _converged(clf: LogisticRegression, max_iter: int = MAX_ITER) -> bool:
    """lbfgs stopped before the iteration cap (sklearn reports ``n_iter_ == max_iter`` when it hit it)."""
    return bool(np.max(clf.n_iter_) < max_iter)


def _convergence_note(clf: LogisticRegression, max_iter: int = MAX_ITER) -> str:
    return f"converged={_converged(clf, max_iter)} n_iter={int(np.max(clf.n_iter_))}"


def lead_identity_probe(
    z_train: np.ndarray, z_test: np.ndarray, *, seed: int = 0, n_bootstrap: int = 1000,
) -> ScalarResult:
    """12-way lead-identity probe: fit on ``z_train [n_tr, 12, D]``, balanced
    accuracy on ``z_test [n_te, 12, D]``; interval by bootstrap over test records.

    See the module docstring on what this measures for a lead-agnostic encoder.
    """
    z_train, z_test = _check_block(z_train), _check_block(z_test)
    n_tr, n_te = z_train.shape[0], z_test.shape[0]
    d = z_train.shape[2]
    y_tr = np.tile(np.arange(N_LEADS), n_tr)
    y_te = np.tile(np.arange(N_LEADS), n_te)
    scaler, clf = _fit_logreg(z_train.reshape(n_tr * N_LEADS, d), y_tr, seed)
    pred = clf.predict(scaler.transform(z_test.reshape(n_te * N_LEADS, d)))
    value = M.balanced_accuracy(y_te, pred)
    y_te_r, pred_r = y_te.reshape(n_te, N_LEADS), pred.reshape(n_te, N_LEADS)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_te, size=n_te)
        reps[b] = M.balanced_accuracy(y_te_r[idx].ravel(), pred_r[idx].ravel())
    lo, hi = (np.percentile(reps, [2.5, 97.5]) if n_bootstrap else (np.nan, np.nan))
    per_lead_recall = [float((pred_r[:, lead] == lead).mean()) for lead in range(N_LEADS)]
    return ScalarResult(
        metric=METRIC["lead_identity_probe"], value=float(value),
        ci_low=float(min(lo, value)), ci_high=float(max(hi, value)),
        n_total=int(n_te * N_LEADS),
        notes=(f"chance={CHANCE_LEAD_PROBE:.4f}; n_train_records={n_tr}; n_test_records={n_te}; "
               f"lbfgs max_iter={MAX_ITER} {_convergence_note(clf)}; bootstrap over test records; "
               "encoder lead-agnostic -> measures lead-specific input statistics, not an identity embedding"),
        extra={"per_lead_recall": dict(zip(LEAD_NAMES, per_lead_recall)),
               "n_iter": int(np.max(clf.n_iter_)), "converged": _converged(clf)},
    )


def rbbb_decodability(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray,
    *, view: str, seed: int = 0, n_bootstrap: int = 1000,
) -> Optional[ScalarResult]:
    """AUROC of a logistic probe for RBBB from one ``[n, D]`` view of the
    embeddings (``view`` names it: ``v1`` or ``leadmean``). ``None`` when either
    side is single-class. ``class_weight="balanced"`` because RBBB sits at
    ~1-2% in CODE; the ranking metric is insensitive to it either way.
    """
    y_train = np.asarray(y_train, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        return None
    scaler, clf = _fit_logreg(x_train, y_train, seed, class_weight="balanced")
    scores = clf.decision_function(scaler.transform(x_test))
    iv = M.bootstrap_ci(M.auroc, y_test, scores, n_bootstrap=n_bootstrap, seed=seed)
    lo = iv.ci_low if np.isfinite(iv.ci_low) else iv.value
    hi = iv.ci_high if np.isfinite(iv.ci_high) else iv.value
    return ScalarResult(
        metric=METRIC["rbbb_decodability"], value=float(iv.value),
        ci_low=float(min(lo, iv.value)), ci_high=float(max(hi, iv.value)),
        n_pos=int(y_test.sum()), n_total=int(len(y_test)),
        notes=(f"view={view}; label=RBBB (CODE-15% text-mined); n_train={len(y_train)}; "
               f"n_train_pos={int(y_train.sum())}; lbfgs max_iter={MAX_ITER} class_weight=balanced "
               f"{_convergence_note(clf)}; bootstrap over test rows"),
        extra={"n_iter": int(np.max(clf.n_iter_)), "converged": _converged(clf)},
    )


def content_probe_scores(
    z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray, *, seed: int = 0,
    C: float = CONTENT_C, max_iter: int = CONTENT_MAX_ITER,
) -> tuple[np.ndarray, dict[str, Any]]:
    """R1's linear content probe: one standardised logistic regression per lead
    (``StandardScaler`` fitted on ``z_train[:, l]``, ``C``, balanced class
    weights, ``lbfgs``), decision functions averaged over the twelve leads.

    Returns ``(scores [n_test], info)`` with the per-lead iteration counts and
    whether every fit converged. Raises ``ValueError`` on a single-class
    ``y_train``.
    """
    z_train, z_test = _check_block(z_train), _check_block(z_test)
    y_train = np.asarray(y_train, dtype=int)
    if len(y_train) != z_train.shape[0]:
        raise ValueError(f"{len(y_train)} labels for {z_train.shape[0]} training records")
    if len(np.unique(y_train)) < 2:
        raise ValueError("content probe needs both classes in the training rows")
    scores = np.zeros(z_test.shape[0], dtype=np.float64)
    n_iter = []
    for lead in range(N_LEADS):
        scaler = StandardScaler().fit(z_train[:, lead, :])
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, class_weight="balanced",
                                 random_state=seed)
        clf.fit(scaler.transform(z_train[:, lead, :]), y_train)
        scores += clf.decision_function(scaler.transform(z_test[:, lead, :])) / N_LEADS
        n_iter.append(int(np.max(clf.n_iter_)))
    info = {"n_iter_per_lead": dict(zip(LEAD_NAMES, n_iter)), "n_iter_max": int(max(n_iter)),
            "converged": bool(max(n_iter) < max_iter), "C": float(C), "max_iter": int(max_iter),
            "n_train": int(len(y_train)), "n_train_pos": int(y_train.sum())}
    return scores, info


def content_probe(
    z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray, y_test: np.ndarray,
    strata: Mapping[str, np.ndarray], *, seed: int = 0, n_bootstrap: int = 1000,
    C: float = CONTENT_C, max_iter: int = CONTENT_MAX_ITER,
) -> tuple[dict[str, ScalarResult], dict[str, Any]]:
    """AUROC of the linear content probe (:func:`content_probe_scores`) per stratum.

    ``strata`` maps a stratum name to a boolean mask over the test rows
    selecting that stratum's *positives*; each stratum is scored on its
    positives plus every negative of ``y_test`` (the P2 frame composition).
    ``src.eval.metrics.auroc`` with ``src.eval.metrics.bootstrap_ci``
    (label-stratified). A stratum without positives yields no result (its
    count is still in ``info``).
    """
    y_test = np.asarray(y_test, dtype=int)
    scores, info = content_probe_scores(z_train, y_train, z_test, seed=seed, C=C, max_iter=max_iter)
    if len(y_test) != len(scores):
        raise ValueError(f"{len(y_test)} test labels for {len(scores)} test records")
    neg = y_test == 0
    conv = f"converged={info['converged']} n_iter_max={info['n_iter_max']}"
    out: dict[str, ScalarResult] = {}
    info["strata"] = {}
    for name, mask in strata.items():
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != y_test.shape:
            raise ValueError(f"stratum {name!r}: mask shape {mask.shape} != {y_test.shape}")
        pos = mask & (y_test == 1)
        sel = neg | pos
        info["strata"][name] = {"n_pos": int(pos.sum()), "n_neg": int(neg.sum())}
        if not pos.any() or not neg.any():
            continue
        iv = M.bootstrap_ci(M.auroc, y_test[sel], scores[sel], n_bootstrap=n_bootstrap, seed=seed)
        lo = iv.ci_low if np.isfinite(iv.ci_low) else iv.value
        hi = iv.ci_high if np.isfinite(iv.ci_high) else iv.value
        out[name] = ScalarResult(
            metric=METRIC[CONTENT_PROBE], value=float(iv.value),
            ci_low=float(min(lo, iv.value)), ci_high=float(max(hi, iv.value)),
            n_pos=int(pos.sum()), n_total=int(sel.sum()),
            notes=(f"stratum={name}; positives of the stratum vs all negatives; per-lead standardised "
                   f"logistic probe C={C:g} class_weight=balanced lbfgs max_iter={max_iter} {conv}, "
                   f"logits averaged over {N_LEADS} leads (R1 design); n_train={info['n_train']} "
                   f"n_train_pos={info['n_train_pos']}; bootstrap stratified by label"),
            extra={"n_neg": int(neg.sum())},
        )
        info["strata"][name].update(value=float(iv.value), ci=[out[name].ci_low, out[name].ci_high])
    return out, info


# ---------------------------------------------------------------------------
# Rows: pool / fold, subsampling, leakage guard
# ---------------------------------------------------------------------------


@dataclass
class RowPlan:
    """Positional cache rows for one fold: the subsampled pool and test sets."""

    pool: np.ndarray
    test: np.ndarray
    lead_probe_train: np.ndarray
    n_pool_available: int
    n_test_available: int

    def counts(self) -> dict[str, int]:
        return {"n_pool": int(len(self.pool)), "n_test": int(len(self.test)),
                "n_lead_probe_train": int(len(self.lead_probe_train)),
                "n_pool_available": int(self.n_pool_available),
                "n_test_available": int(self.n_test_available)}


def check_disjoint(pool_rows: np.ndarray, test_rows: np.ndarray, outer: np.ndarray, k: int) -> None:
    """Raise :class:`LeakageError` if a pool row lies in fold ``k`` or in ``test_rows``."""
    outer = np.asarray(outer)
    assert_no_leakage(outer[np.asarray(pool_rows, dtype=np.int64)], k, "probe-training")
    overlap = np.intersect1d(np.asarray(pool_rows), np.asarray(test_rows))
    if overlap.size:
        raise LeakageError(f"{overlap.size} row(s) are in both the probe-training pool and fold {k}")


def select_rows(
    meta: pd.DataFrame, k: int, valid: np.ndarray, *, subsample: int, lead_probe_records: int, seed: int,
) -> RowPlan:
    """Seeded subsample of the training pool (outer folds != k, assigned) and of
    fold ``k``, restricted to labelled (post-policy) rows with valid features.

    ``meta`` is the full metadata frame (positional index = cache row) with a
    ``label`` column, NaN where the policy dropped the row. The leakage guard
    runs on the rows actually returned.
    """
    outer = meta["outer_fold"].to_numpy()
    labelled = meta["label"].notna().to_numpy()
    valid = np.asarray(valid, dtype=bool)
    pool_mask = labelled & valid & (outer != k) & (outer >= 0)
    test_mask = labelled & valid & (outer == k)
    pool_all, test_all = np.flatnonzero(pool_mask), np.flatnonzero(test_mask)
    if len(pool_all) == 0 or len(test_all) == 0:
        raise ValueError(f"fold {k}: empty pool ({len(pool_all)}) or test ({len(test_all)})")
    rng = np.random.default_rng(seed)
    pool = np.sort(rng.choice(pool_all, size=min(subsample, len(pool_all)), replace=False))
    test = np.sort(rng.choice(test_all, size=min(subsample, len(test_all)), replace=False))
    probe_train = np.sort(rng.choice(pool, size=min(lead_probe_records, len(pool)), replace=False))
    check_disjoint(pool, test, outer, k)
    return RowPlan(pool=pool, test=test, lead_probe_train=probe_train,
                   n_pool_available=len(pool_all), n_test_available=len(test_all))


@dataclass
class ContentRows:
    """Positional cache rows of the content probe: the plan's subsamples plus
    every labelled, valid positive of the pool (``train``) and of fold ``k``
    (``test``). Both sorted; ``plan.pool`` is a subset of ``train`` and
    ``plan.test`` of ``test``."""

    train: np.ndarray
    test: np.ndarray

    def counts(self, meta: pd.DataFrame) -> dict[str, int]:
        lab = meta["label"].to_numpy(dtype=np.float64)
        return {"n_content_train": int(len(self.train)), "n_content_train_pos": int((lab[self.train] == 1).sum()),
                "n_content_test": int(len(self.test)), "n_content_test_pos": int((lab[self.test] == 1).sum())}


def select_content_rows(meta: pd.DataFrame, k: int, valid: np.ndarray, plan: RowPlan) -> ContentRows:
    """``plan.pool`` plus every positive of the training pool, and ``plan.test``
    plus every positive of fold ``k`` (labelled under the policy, valid
    features). The leakage guard runs on the rows returned."""
    outer = meta["outer_fold"].to_numpy()
    label = meta["label"].to_numpy(dtype=np.float64)
    pos = (label == 1.0) & np.asarray(valid, dtype=bool)
    pool_pos = np.flatnonzero(pos & (outer != k) & (outer >= 0))
    test_pos = np.flatnonzero(pos & (outer == k))
    train = np.union1d(np.asarray(plan.pool, dtype=np.int64), pool_pos)
    test = np.union1d(np.asarray(plan.test, dtype=np.int64), test_pos)
    check_disjoint(train, test, outer, k)
    return ContentRows(train=train, test=test)


def _whole_file_memmap(features) -> bool:
    """A memmap of a whole file (not a view of one), so ``offset`` and the row
    stride describe where row ``i`` lives on disk."""
    return (isinstance(features, np.memmap) and bool(getattr(features, "filename", None))
            and getattr(features, "_mmap", None) is not None and features.base is features._mmap
            and features.flags.c_contiguous)


def _pread_rows(features: np.memmap, rows: np.ndarray, threads: int, *, max_read_bytes: int = 8 << 20) -> np.ndarray:
    """Rows of a whole-file memmap through parallel ``os.pread`` calls, one per
    run of consecutive rows (cut into reads of at most ``max_read_bytes``)."""
    row_shape = tuple(features.shape[1:])
    row_bytes = int(np.prod(row_shape)) * features.dtype.itemsize
    order = np.argsort(rows, kind="stable")
    srt = rows[order]
    if srt.size and (srt[0] < 0 or srt[-1] >= features.shape[0]):
        raise IndexError(f"row index out of range for {features.shape[0]} rows")
    out = np.empty((len(rows), *row_shape), dtype=features.dtype)
    flat = out.reshape(len(rows), row_bytes // features.dtype.itemsize).view(np.uint8)
    max_rows = max(1, int(max_read_bytes) // row_bytes)
    breaks = np.flatnonzero(np.diff(srt) != 1) + 1
    starts, ends = [], []
    for a, b in zip(np.concatenate([[0], breaks]), np.concatenate([breaks, [len(srt)]])):
        for s in range(int(a), int(b), max_rows):
            starts.append(s)
            ends.append(min(s + max_rows, int(b)))
    fd = os.open(features.filename, os.O_RDONLY)
    try:
        def read_run(i: int) -> None:
            a, b = int(starts[i]), int(ends[i])
            nbytes = (b - a) * row_bytes
            buf = os.pread(fd, nbytes, int(features.offset) + int(srt[a]) * row_bytes)
            if len(buf) != nbytes:
                raise OSError(f"short read from {features.filename}: {len(buf)} of {nbytes} bytes")
            flat[order[a:b]] = np.frombuffer(buf, dtype=np.uint8).reshape(b - a, row_bytes)

        with ThreadPoolExecutor(max_workers=int(threads)) as ex:
            list(ex.map(read_run, range(len(starts))))
    finally:
        os.close(fd)
    return out.astype(np.float32, copy=False)


def read_rows(features, rows: np.ndarray, chunk: int = 2048, *, threads: int = 1) -> np.ndarray:
    """``[len(rows), 12, D]`` float32 from a memmap, read in sorted chunks.

    With ``threads > 1`` and a whole-file memmap the rows are read by parallel
    ``pread`` calls instead (same rows, same values): on NFS a random 36 KB
    read is latency-bound, and a single reader manages a few dozen rows per
    second.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if threads > 1 and len(rows) and _whole_file_memmap(features):
        return _pread_rows(features, rows, threads)
    order = np.argsort(rows, kind="stable")
    out = np.empty((len(rows), *features.shape[1:]), dtype=np.float32)
    for s in range(0, len(rows), chunk):
        idx = rows[order[s:s + chunk]]
        out[order[s:s + chunk]] = np.asarray(features[idx], dtype=np.float32)
    return out


# ---------------------------------------------------------------------------
# One fold: compute everything on in-memory blocks
# ---------------------------------------------------------------------------


@dataclass
class ProbeOutputs:
    """Results keyed by ``eval_set`` plus the JSON-able extras for the run dir."""

    results: dict[str, ScalarResult] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)


def rbbb_labels(meta: pd.DataFrame, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(positions_within_rows, labels)`` for the CODE rows with a non-NaN RBBB label."""
    sub = meta.iloc[rows]
    keep = (sub["source"].to_numpy() == CODE_SOURCE) & sub["RBBB"].notna().to_numpy()
    return np.flatnonzero(keep), sub["RBBB"].to_numpy(dtype=float)[keep].astype(int)


def compute_kind(
    kind: str, z_pool: np.ndarray, z_test: np.ndarray, probe_train_pos: np.ndarray,
    meta: pd.DataFrame, plan: RowPlan, *, seed: int, n_bootstrap: int, device: str = "cpu",
    rbbb: bool = True, verbose: bool = True,
) -> ProbeOutputs:
    """All four probes for one feature kind on the fold's subsampled blocks.

    ``z_pool``/``z_test`` are ``[n, 12, D]`` for ``plan.pool``/``plan.test``;
    ``probe_train_pos`` indexes ``z_pool`` for the lead-probe training records.
    """
    out = ProbeOutputs()
    t0 = time.time()

    per_record, matrix = interlead_cosine(z_test)
    lo, hi = bootstrap_mean(per_record, n_bootstrap=n_bootstrap, seed=seed)
    value = float(per_record.mean())
    if not (np.isfinite(lo) and np.isfinite(hi)):
        lo = hi = value
    out.results[eval_set_name("interlead_cosine", kind)] = ScalarResult(
        metric=METRIC["interlead_cosine"], value=value, ci_low=min(lo, value), ci_high=max(hi, value),
        n_total=int(len(per_record)),
        notes=(f"kind={kind}; 66 unordered lead pairs per record; bootstrap over records; UNCENTRED "
               f"(D-034: dominated by the shared offset; centred value in S23_interlead_cosine_centred_{kind})"))
    out.extras["interlead_cosine"] = {"value": value, "ci": [lo, hi], "matrix": matrix.tolist(),
                                      "lead_names": list(LEAD_NAMES), "centred": False}
    if verbose:
        print(f"[S2.3/{kind}] cosine {value:.4f} [{lo:.4f}, {hi:.4f}] ({time.time() - t0:.1f}s)", flush=True)

    t0 = time.time()
    rank, rlo, rhi, per_lead, rinfo = effective_rank_records(z_test, n_bootstrap=n_bootstrap, seed=seed,
                                                              device=device)
    rank_note = (f"kind={kind}; centred [n*12, {z_test.shape[2]}]; D={z_test.shape[2]}; "
                 f"per-lead in representation.json; bootstrap over records: percentile interval recentred "
                 "by the bootstrap bias (resampled duplicates lower every replicate's rank), width is the "
                 "usable quantity")
    if rinfo:
        rank_note += (f"; raw percentile [{rinfo['percentile'][0]:.3f}, {rinfo['percentile'][1]:.3f}] "
                      f"bias={rinfo['bias']:.3f}")
    if np.isfinite(rlo) and np.isfinite(rhi) and not (rlo <= rank <= rhi):
        # The registry requires ci_low <= value <= ci_high: extend minimally
        # and say so, as report.metric_with_ci does.
        rank_note += (f"; recentred interval [{rlo:.3f}, {rhi:.3f}] did not contain the point; "
                      "extended to include it")
        rlo, rhi = min(rlo, rank), max(rhi, rank)
    elif not (np.isfinite(rlo) and np.isfinite(rhi)):
        rlo = rhi = rank
    out.results[eval_set_name("effective_rank", kind)] = ScalarResult(
        metric=METRIC["effective_rank"], value=rank, ci_low=rlo, ci_high=rhi,
        n_total=int(z_test.shape[0] * N_LEADS), notes=rank_note)
    out.extras["effective_rank"] = {"value": rank, "ci": [rlo, rhi], "dim": int(z_test.shape[2]),
                                    "per_lead": dict(zip(LEAD_NAMES, per_lead)), **rinfo}
    if verbose:
        print(f"[S2.3/{kind}] rank {rank:.1f} [{rlo:.1f}, {rhi:.1f}] ({time.time() - t0:.1f}s)", flush=True)

    t0 = time.time()
    res = lead_identity_probe(z_pool[probe_train_pos], z_test, seed=seed, n_bootstrap=n_bootstrap)
    res.notes = f"kind={kind}; {res.notes}"
    out.results[eval_set_name("lead_identity_probe", kind)] = res
    out.extras["lead_identity_probe"] = {"value": res.value, "ci": [res.ci_low, res.ci_high], **res.extra}
    if verbose:
        print(f"[S2.3/{kind}] lead probe {res.value:.4f} [{res.ci_low:.4f}, {res.ci_high:.4f}] "
              f"chance {CHANCE_LEAD_PROBE:.4f} ({time.time() - t0:.1f}s)", flush=True)

    if rbbb:
        t0 = time.time()
        tr_pos, y_tr = rbbb_labels(meta, plan.pool)
        te_pos, y_te = rbbb_labels(meta, plan.test)
        out.extras["rbbb_decodability"] = {"n_train": int(len(y_tr)), "n_train_pos": int(y_tr.sum()),
                                           "n_test": int(len(y_te)), "n_test_pos": int(y_te.sum())}
        views = {"v1": (z_pool[tr_pos, V1, :], z_test[te_pos, V1, :]),
                 "leadmean": (z_pool[tr_pos].mean(axis=1), z_test[te_pos].mean(axis=1))}
        for view, (x_tr, x_te) in views.items():
            r = rbbb_decodability(x_tr, y_tr, x_te, y_te, view=view, seed=seed, n_bootstrap=n_bootstrap)
            if r is None:
                out.extras["rbbb_decodability"][view] = {"skipped": "single-class RBBB in train or test"}
                if verbose:
                    print(f"[S2.3/{kind}] rbbb/{view}: single-class RBBB in train or test; skipped", flush=True)
                continue
            r.notes = f"kind={kind}; {r.notes}"
            out.results[eval_set_name("rbbb_decodability", f"{view}_{kind}")] = r
            out.extras["rbbb_decodability"][view] = {"value": r.value, "ci": [r.ci_low, r.ci_high]}
            if verbose:
                print(f"[S2.3/{kind}] rbbb/{view} auroc {r.value:.4f} [{r.ci_low:.4f}, {r.ci_high:.4f}] "
                      f"n_pos={r.n_pos} ({time.time() - t0:.1f}s)", flush=True)
    return out


def _bounded(metric: str, value: float, lo: float, hi: float, **kw) -> ScalarResult:
    """A ScalarResult whose interval contains the point (a non-finite interval
    collapses to the point, as for the original cosine rows)."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        lo = hi = value
    return ScalarResult(metric=metric, value=float(value), ci_low=float(min(lo, value)),
                        ci_high=float(max(hi, value)), **kw)


def compute_centred(
    kind: str, z_pool: np.ndarray, z_test: np.ndarray, *, seed: int, n_bootstrap: int, verbose: bool = True,
) -> ProbeOutputs:
    """The D-034 geometry for one feature kind: centred inter-lead cosine,
    lead-specific share and anisotropy of ``z_test``, centred on the pooled
    mean of ``z_pool`` (the training-pool subsample)."""
    out = ProbeOutputs()
    t0 = time.time()
    mu = pooled_mean(z_pool)
    n_pool, n_test = int(z_pool.shape[0]), int(z_test.shape[0])
    centre = (f"centred on the pooled record-x-lead mean of n_pool={n_pool} training-pool records (held fixed); "
              "bootstrap over test records (D-034)")

    per_record, matrix = centred_interlead_cosine(z_test, mu)
    value = float(per_record.mean())
    lo, hi = bootstrap_mean(per_record, n_bootstrap=n_bootstrap, seed=seed)
    res = _bounded(METRIC["interlead_cosine_centred"], value, lo, hi, n_total=n_test,
                   notes=f"kind={kind}; 66 unordered lead pairs per record; {centre}")
    out.results[eval_set_name("interlead_cosine_centred", kind)] = res
    out.extras["interlead_cosine_centred"] = {"value": value, "ci": [res.ci_low, res.ci_high],
                                              "matrix": matrix.tolist(), "lead_names": list(LEAD_NAMES)}

    within, total = lead_variance_terms(z_test, mu)
    t_sum = float(total.sum())
    share = float(within.sum()) / t_sum if t_sum > 0 else float("nan")
    lo, hi = bootstrap_ratio(within, total, n_bootstrap=n_bootstrap, seed=seed)
    res_s = _bounded(METRIC["lead_specific_share"], share, lo, hi, n_total=n_test,
                     notes=(f"kind={kind}; sum ||z_bl - mean_l z_b||^2 / sum ||z_bl - mu||^2 (between-lead "
                            f"share of the centred variance); {centre}"))
    mu_sq = float(mu @ mu)
    mean_sq = t_sum / (n_test * N_LEADS) if n_test else float("nan")
    aniso = mu_sq / mean_sq if mean_sq > 0 else float("nan")
    lo, hi = bootstrap_ratio(np.full(n_test, mu_sq), total / N_LEADS, n_bootstrap=n_bootstrap, seed=seed)
    res_a = _bounded(METRIC["anisotropy"], aniso, lo, hi, n_total=n_test * N_LEADS,
                     notes=f"kind={kind}; ||mu||^2 / E||z - mu||^2 over test records and leads; {centre}")
    if np.isfinite(share):
        out.results[eval_set_name("lead_specific_share", kind)] = res_s
    if np.isfinite(aniso):
        out.results[eval_set_name("anisotropy", kind)] = res_a
    out.extras["lead_specific_share"] = {"value": share, "ci": [res_s.ci_low, res_s.ci_high]}
    out.extras["anisotropy"] = {"value": aniso, "ci": [res_a.ci_low, res_a.ci_high], "mu_sq_norm": mu_sq,
                                "mean_sq_deviation": mean_sq}
    out.extras["centre"] = {"n_pool": n_pool, "n_test": n_test, "mu_norm": float(np.sqrt(mu_sq))}
    if verbose:
        print(f"[S2.3/{kind}] centred cosine {value:.4f} [{res.ci_low:.4f}, {res.ci_high:.4f}]; "
              f"lead-specific share {share:.4f} [{res_s.ci_low:.4f}, {res_s.ci_high:.4f}]; "
              f"anisotropy {aniso:.3f} [{res_a.ci_low:.3f}, {res_a.ci_high:.3f}] ({time.time() - t0:.1f}s)",
              flush=True)
    return out


def content_strata(meta: pd.DataFrame, rows: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """``(labels, {stratum: positive mask})`` over ``rows``: every positive, and
    the P2 six-label partition's near-normal / abnormal positives."""
    sub = meta.iloc[np.asarray(rows, dtype=np.int64)]
    y = sub["label"].to_numpy(dtype=np.float64)
    if np.isnan(y).any():
        raise ValueError("content-probe rows must be labelled under the policy")
    part = p2_near_normal.partition(sub, CONTENT_DEFINITION)
    return y.astype(int), {"all": y == 1, "near_normal": part.near_normal_pos, "abnormal": part.abnormal_pos}


def compute_content(
    kind: str, z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray, y_test: np.ndarray,
    strata: Mapping[str, np.ndarray], *, seed: int, n_bootstrap: int, verbose: bool = True,
) -> ProbeOutputs:
    """The linear content probe for one feature kind (:func:`content_probe`),
    keyed by ``S23_content_probe[_<stratum>]_<kind>``."""
    out = ProbeOutputs()
    t0 = time.time()
    res, info = content_probe(z_train, y_train, z_test, y_test, strata, seed=seed, n_bootstrap=n_bootstrap)
    for stratum, r in res.items():
        r.notes = f"kind={kind}; {r.notes}"
        out.results[content_eval_set(stratum, kind)] = r
    out.extras["content_probe"] = info
    if verbose:
        vals = ", ".join(f"{s} {r.value:.4f} [{r.ci_low:.4f}, {r.ci_high:.4f}] n_pos={r.n_pos}"
                         for s, r in res.items())
        print(f"[S2.3/{kind}] content probe auroc: {vals}; converged={info['converged']} "
              f"({time.time() - t0:.1f}s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def limit_threads(n: int) -> None:
    """Cap torch and every BLAS/OpenMP pool at ``n`` threads.

    The probes are small dense problems (768-d Gram matrices, lbfgs on a few
    thousand rows); on a many-core host the default pools (torch 40, OpenBLAS
    80) oversubscribe each other and a 60 s run took over ten minutes.

    The BLAS / OpenMP pools are only ever *lowered*: OpenBLAS 0.3.28/0.3.29
    segfaults in sklearn's lbfgs when its pool is raised above the size it was
    loaded with (e.g. ``OPENBLAS_NUM_THREADS=4`` then a limit of 8), so a
    process started with a smaller pool keeps it.
    """
    torch.set_num_threads(int(n))
    try:
        from threadpoolctl import threadpool_info, threadpool_limits
    except ImportError:  # pragma: no cover
        return
    info = threadpool_info()
    for api in ("blas", "openmp"):
        current = [int(i["num_threads"]) for i in info if i.get("user_api") == api and i.get("num_threads")]
        if current:
            threadpool_limits(limits=min(int(n), *current), user_api=api)


def settings_sha(settings: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of the CLI settings (the run's ``config_sha``)."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def run(
    encoder_id: str,
    outer_fold: int,
    seed: int,
    *,
    subsample: int = DEFAULT_SUBSAMPLE,
    lead_probe_records: int = DEFAULT_LEAD_PROBE_RECORDS,
    kinds: Sequence[str] = KINDS,
    objective: str = ANCHOR_OBJECTIVE,
    beta: Optional[float] = ANCHOR_BETA,
    label_policy: str = "any_positive",
    metadata: Path | str = "data/cache/metadata.parquet",
    splits: Path | str = "configs/splits/frozen_splits.json",
    features_root: Path | str = "data/cache/features",
    registry_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    n_bootstrap: int = M.N_BOOTSTRAP,
    device: str = "cpu",
    threads: int = 8,
    io_threads: int = DEFAULT_IO_THREADS,
    new_only: bool = False,
    provisional: bool = False,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Compute the S2.3 probes on fold ``outer_fold`` and register them.

    Writes ``<out_dir>/{representation.json, config.json, run.json}`` and one
    registry row per (probe, feature kind[, view]). Returns the ``run.json``
    payload. Refuses an existing ``run_id`` unless ``force`` (the registry is
    append-only; forced rows carry a supersede note like ``src.run``).

    ``new_only`` computes only :data:`NEW_PROBES` (D-034) and registers them
    under ``repr2_<encoder_id>_f<k>_s<s>``, for an encoder whose original
    ``repr_...`` run exists; the row plan (same ``seed``) is the original's.
    ``io_threads`` only changes how the rows are read, never which.
    """
    from src.data.features import open_features

    t_start = time.time()
    limit_threads(threads)
    kinds = tuple(kinds)
    for kd in kinds:
        if kd not in KINDS:
            raise ValueError(f"unknown feature kind {kd!r}; one of {KINDS}")
    if int(n_bootstrap) < 1:
        raise ValueError(f"n_bootstrap must be >= 1 (got {n_bootstrap}); every registered row carries a "
                         "bootstrap interval (project rule 5)")
    k = int(outer_fold)
    # scripts/jobs/make_jobs.py derives done markers from this name (tests/test_run_jobs.py pins it).
    run_id = f"repr_{encoder_id}_f{k}_s{seed}"
    original_run_id = run_id
    if new_only:
        run_id = f"{NEW_ONLY_RUN_PREFIX}_{encoder_id}_f{k}_s{seed}"
    out_dir = Path(out_dir) if out_dir else REPO_ROOT / "results" / "runs" / run_id
    registry_path = Path(registry_path) if registry_path else None
    # Paths are resolved before hashing so relative and absolute spellings of
    # the same inputs give the same config_sha.
    metadata, splits, features_root = (Path(x).resolve() for x in (metadata, splits, features_root))
    settings = dict(task=TASK, encoder_id=encoder_id, outer_fold=k, seed=int(seed), subsample=int(subsample),
                    lead_probe_records=int(lead_probe_records), kinds=list(kinds), objective=objective,
                    beta=beta, label_policy=label_policy, metadata=str(metadata), splits=str(splits),
                    features_root=str(features_root), n_bootstrap=int(n_bootstrap),
                    probes=list(NEW_PROBES if new_only else PROBES), new_only=bool(new_only),
                    centre="pooled record-x-lead mean of the training-pool subsample",
                    content_probe=dict(C=CONTENT_C, max_iter=CONTENT_MAX_ITER, class_weight="balanced",
                                       per_lead=True, logits="mean over leads", strata=list(CONTENT_STRATA),
                                       definition=CONTENT_DEFINITION,
                                       rows="subsample plus every positive of pool / fold"))
    config_sha = settings_sha(settings)

    prior = existing_run(out_dir, run_id, registry_path)
    supersede = None
    if prior is not None:
        if not force:
            raise RuntimeError(f"{run_id} already exists (first registered {prior}); pass --force to supersede")
        supersede = f"supersedes {run_id} registered {prior}"

    meta = load_world({"metadata": str(metadata), "splits": str(splits)})
    labelled = select_labels(meta, label_policy)
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    feats = open_features(encoder_id, Path(features_root))
    if int(feats["meta"]["n"]) != len(meta):
        raise ValueError(f"features have {feats['meta']['n']} rows, metadata {len(meta)}: row order contract broken")
    records_check = check_records_hash(meta, feats["meta"])
    plan = select_rows(meta, k, feats["valid"], subsample=subsample,
                       lead_probe_records=lead_probe_records, seed=seed)
    # The guard runs here on the actual rows, independently of select_rows.
    outer = meta["outer_fold"].to_numpy()
    check_disjoint(plan.pool, plan.test, outer, k)
    check_disjoint(plan.lead_probe_train, plan.test, outer, k)
    if not np.isin(plan.lead_probe_train, plan.pool).all():
        raise LeakageError("lead-probe training rows are not a subset of the pool")
    probe_train_pos = np.searchsorted(plan.pool, plan.lead_probe_train)
    content = select_content_rows(meta, k, feats["valid"], plan)
    check_disjoint(content.train, content.test, outer, k)
    if not (np.isin(plan.pool, content.train).all() and np.isin(plan.test, content.test).all()):
        raise ValueError("content-probe rows must contain the plan's pool and test subsamples")
    pool_in_train = np.searchsorted(content.train, plan.pool)
    test_in_test = np.searchsorted(content.test, plan.test)
    y_train = meta["label"].to_numpy(dtype=np.float64)[content.train]
    if np.isnan(y_train).any():
        raise ValueError("content-probe training rows must be labelled under the policy")
    y_train = y_train.astype(int)
    y_test, strata = content_strata(meta, content.test)
    counts = {**plan.counts(), **content.counts(meta),
              **{f"n_content_test_{s}_pos": int(m.sum()) for s, m in strata.items()}}
    if verbose:
        print(f"[S2.3] {run_id}: {counts}", flush=True)

    results: dict[str, ScalarResult] = {}
    extras: dict[str, Any] = {"counts": counts, "kinds": {}, "new_only": bool(new_only)}
    for kd in kinds:
        t0 = time.time()
        z_train = read_rows(feats[kd], content.train, threads=io_threads)
        z_test_all = read_rows(feats[kd], content.test, threads=io_threads)
        z_pool, z_test = z_train[pool_in_train], z_test_all[test_in_test]
        if verbose:
            print(f"[S2.3/{kd}] read {len(content.train) + len(content.test)} rows "
                  f"({time.time() - t0:.1f}s, io_threads={io_threads})", flush=True)
        extras["kinds"][kd] = {}
        if not new_only:
            outk = compute_kind(kd, z_pool, z_test, probe_train_pos, meta, plan, seed=seed,
                                n_bootstrap=n_bootstrap, device=device, verbose=verbose)
            results.update(outk.results)
            extras["kinds"][kd].update(outk.extras)
        outc = compute_centred(kd, z_pool, z_test, seed=seed, n_bootstrap=n_bootstrap, verbose=verbose)
        outp = compute_content(kd, z_train, y_train, z_test_all, y_test, strata, seed=seed,
                               n_bootstrap=n_bootstrap, verbose=verbose)
        for o in (outc, outp):
            results.update(o.results)
            extras["kinds"][kd].update(o.extras)
        del z_pool, z_test, z_train, z_test_all

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "representation.json").write_text(
        json.dumps({"run_id": run_id, "config_sha": config_sha, **extras}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    notes = " ".join(x for x in (supersede, f"task={TASK}", f"policy={label_policy}") if x)
    git = R.git_sha()
    written = []
    for eval_set, res in results.items():
        row = report.register_scalar(run_id, model=encoder_id, objective=objective, beta=beta,
                                     split=f"outer_fold_{k}", seed=int(seed), config_sha=config_sha,
                                     eval_set=eval_set, result=res, provisional=provisional, notes=notes,
                                     registry_path=registry_path, git_sha=git)
        if row is not None:
            written.append(row)

    summary = {"run_id": run_id, "task": TASK, "config_sha": config_sha, "git_sha": git, "seed": int(seed),
               "outer_fold": k, "encoder_id": encoder_id, "settings": settings, "counts": counts,
               "new_only": bool(new_only),
               "original_run": ({"run_id": original_run_id,
                                 "first_registered": existing_run(out_dir.parent / original_run_id, original_run_id,
                                                                  registry_path)} if new_only else None),
               "features_sha256": feats["meta"].get("sha256"),
               "signal_records_sha256": feats["meta"].get("signal_records_sha256"),
               "records_check": records_check,
               "n_registry_rows": len(written), "eval_sets": sorted(results),
               "values": {es: r.value for es, r in results.items()},
               "supersedes": prior if force else None, "timestamp": R.utc_now(),
               "seconds_total": time.time() - t_start}
    report.write_run_json(out_dir, summary)
    if verbose:
        print(f"[S2.3] {run_id}: {len(written)} registry rows, {summary['seconds_total']:.1f}s", flush=True)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder-id", required=True)
    ap.add_argument("--outer-fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--subsample", type=int, default=DEFAULT_SUBSAMPLE, help="records per pool/fold subsample")
    ap.add_argument("--lead-probe-records", type=int, default=DEFAULT_LEAD_PROBE_RECORDS,
                    help="pool records (x12 rows) the lead-identity probe trains on")
    ap.add_argument("--kinds", default=",".join(KINDS), help="feature kinds, comma-separated (mean,cls)")
    ap.add_argument("--objective", default=ANCHOR_OBJECTIVE)
    ap.add_argument("--beta", type=_beta_arg, default=ANCHOR_BETA,
                    help="registry beta; 'none' for runs without one (e.g. objective finetune)")
    ap.add_argument("--label-policy", default="any_positive")
    ap.add_argument("--metadata", default="data/cache/metadata.parquet")
    ap.add_argument("--splits", default="configs/splits/frozen_splits.json")
    ap.add_argument("--features-root", default="data/cache/features")
    ap.add_argument("--registry-path", default=None, help="default results/registry.jsonl")
    ap.add_argument("--out-dir", default=None, help="default results/runs/repr_<encoder_id>_f<k>_s<s>")
    ap.add_argument("--n-bootstrap", type=int, default=M.N_BOOTSTRAP)
    ap.add_argument("--device", default="cpu", help="where the rank-bootstrap matmuls run")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for torch/BLAS (avoid oversubscription)")
    ap.add_argument("--io-threads", type=int, default=DEFAULT_IO_THREADS,
                    help="parallel pread calls per cache read (NFS); 1 = plain memmap indexing")
    ap.add_argument("--new-only", action="store_true",
                    help="only the D-034 eval sets, under run_id repr2_<encoder_id>_f<k>_s<s>")
    ap.add_argument("--provisional", action="store_true")
    ap.add_argument("--force", action="store_true", help="supersede an existing run_id")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    run(a.encoder_id, a.outer_fold, a.seed, subsample=a.subsample, lead_probe_records=a.lead_probe_records,
        kinds=[s.strip() for s in a.kinds.split(",") if s.strip()], objective=a.objective, beta=a.beta,
        label_policy=a.label_policy, metadata=a.metadata, splits=a.splits, features_root=a.features_root,
        registry_path=a.registry_path, out_dir=a.out_dir, n_bootstrap=a.n_bootstrap, device=a.device,
        threads=a.threads, io_threads=a.io_threads, new_only=a.new_only, provisional=a.provisional,
        force=a.force, verbose=not a.quiet)
    return 0


def _beta_arg(s: str) -> Optional[float]:
    """``--beta``: a float, or ``none``/``null`` for a registry row without beta."""
    return None if str(s).strip().lower() in ("none", "null") else float(s)


__all__ = ["CENTRED_PROBES", "CHANCE_LEAD_PROBE", "CONTENT_PROBE", "CONTENT_STRATA", "ContentRows", "KINDS",
           "LEAD_NAMES", "MAX_ITER", "METRIC", "NEW_PROBES", "ORIGINAL_PROBES", "PROBES", "RowPlan", "TASK", "V1",
           "anisotropy", "bootstrap_mean", "bootstrap_ratio", "centred_interlead_cosine", "check_disjoint",
           "compute_centred", "compute_content", "compute_kind", "content_eval_set", "content_probe",
           "content_probe_scores", "content_strata", "effective_rank", "effective_rank_records", "eval_set_name",
           "interlead_cosine", "lead_identity_probe", "lead_specific_share", "lead_variance_terms", "limit_threads",
           "new_eval_sets", "pooled_mean", "rbbb_decodability", "rbbb_labels", "read_rows", "run",
           "select_content_rows", "select_rows", "settings_sha", "main"]


if __name__ == "__main__":
    sys.exit(main())
