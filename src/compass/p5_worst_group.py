"""P5 -- worst-group TPR@5% (PLAN.md S1.6).

Groups are ``abnormality | age band | sex``: the P2 abnormality flag plus the
two demographic stratification variables of the frozen splits. ``source`` is
deliberately **not** a grouping variable. In the training corpora source is
a label proxy (project constraint 3): every SaMi-Trop stratum is 100%
positive and every PTB-XL stratum 100% negative, and TPR@5% on an
all-positive group is ``0.05`` by construction (the top 5% of an all-positive
set is 5% of the positives), so with ``source`` in the key P5_worst_group is
a constant ``0.05`` for every model and worst-case selection (rule 6) would
select on it. Dropping ``source`` lets SaMi-Trop and CODE positives share a
stratum with CODE and PTB-XL negatives wherever the abnormality flag is
defined for both.

A group must contain **both classes** to be scored: at least ``min_positives``
positives (a group with one positive scores 0 or 1 and would own the worst
case for no reason) and at least ``min_negatives`` negatives (a group with
none is the degenerate case above). Under the six-label definition SaMi-Trop
has no abnormality flag (``unknown``), so its strata hold no negatives and
are excluded; the exclusion counts travel in every row's ``notes``.
:func:`eligible_mask` is the one place that rule lives, and
``src.train.head`` applies it to the selection fold too.

The reported quantities are the worst group's score, the mean over groups,
and the gap ``mean - worst``; the worst group's name travels in the row's
``notes`` so that the manuscript can say *which* stratum the model fails.

Interval: a stratified bootstrap that resamples within each ``(group,
label)`` cell, so the group composition of every replicate matches the
fold's -- and so eligibility is invariant across replicates. The worst group
is re-identified in every replicate (it is a statistic of the replicate, not
fixed at the point estimate), so the interval covers the selection step as
well as the sampling noise.
"""

from __future__ import annotations

from functools import partial
from typing import Sequence

import numpy as np
import pandas as pd

from src.eval import metrics as M
from src.eval.report import ScalarResult, parallel_replicates

GROUP_COLUMNS = ("near_normal_six", "age_band", "sex")


def abnormality_token(flag: float) -> str:
    """``near_normal_six`` -> ``near_normal`` / ``abnormal`` / ``unknown`` (NaN)."""
    if flag is None or (isinstance(flag, float) and np.isnan(flag)):
        return "unknown"
    return "near_normal" if float(flag) == 1.0 else "abnormal"


def groups(meta_df: pd.DataFrame) -> np.ndarray:
    """``'abnormality|age_band|sex'`` per row; missing values become ``unknown``.

    ``source`` is not part of the key -- see the module docstring.
    """
    for c in ("age_band", "sex"):
        if c not in meta_df.columns:
            raise ValueError(f"meta_df lacks {c!r}")
    if "near_normal_six" in meta_df.columns:
        abn = np.array([abnormality_token(v) for v in meta_df["near_normal_six"].to_numpy(dtype=float)])
    else:
        abn = np.full(len(meta_df), "unknown")
    age = meta_df["age_band"].fillna("unknown").astype(str).to_numpy()
    sex = meta_df["sex"].fillna("unknown").astype(str).to_numpy()
    return np.array([f"{b}|{c}|{d}" for b, c, d in zip(abn, age, sex)])


def eligible_mask(
    labels: Sequence[float],
    grp: Sequence[str],
    *,
    min_positives: int = 5,
    min_negatives: int = 5,
) -> tuple[np.ndarray, dict[str, int]]:
    """Rows whose group has both classes in sufficient numbers.

    Returns ``(mask, counts)`` with ``counts = {n_groups, n_eligible,
    n_too_few_positives, n_too_few_negatives}`` (a group failing both is
    counted under negatives, which is the degenerate case the paper cares
    about). ``M.worst_group`` enforces ``min_positives`` on its own; this adds
    the negative floor so an all-positive stratum can never be the worst
    group.
    """
    labels = np.asarray(labels, dtype=np.float64)
    grp = np.asarray(grp)
    mask = np.zeros(len(labels), dtype=bool)
    counts = {"n_groups": 0, "n_eligible": 0, "n_too_few_positives": 0, "n_too_few_negatives": 0}
    for g in np.unique(grp):
        m = grp == g
        n_pos = int((labels[m] == 1.0).sum())
        n_neg = int((labels[m] == 0.0).sum())
        counts["n_groups"] += 1
        if n_neg < min_negatives:
            counts["n_too_few_negatives"] += 1
        elif n_pos < min_positives:
            counts["n_too_few_positives"] += 1
        else:
            counts["n_eligible"] += 1
            mask |= m
    return mask, counts


def _summary(labels, scores, grp, fn, min_positives):
    worst, name, per_group = M.worst_group(labels, scores, grp, metric=fn, min_positives=min_positives)
    if not per_group:
        return float("nan"), None, float("nan"), {}
    mean = float(np.mean(list(per_group.values())))
    return float(worst), name, mean, per_group


def worst(
    labels: Sequence[float],
    scores: Sequence[float],
    grp: Sequence[str],
    *,
    min_positives: int = 5,
    min_negatives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    seed: int = 0,
    ci_permutations: int = 16,
    point_permutations: int = 10**4,
    n_jobs: int = 1,
) -> dict[str, ScalarResult]:
    """``P5_worst_group``, ``P5_mean_group`` (tpr_at_5) and ``P5_gap`` (delta_tpr_at_5).

    Only groups passing :func:`eligible_mask` are scored. Empty dict when no
    group is eligible.
    """
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    grp = np.asarray(grp)
    keep, counts = eligible_mask(labels, grp, min_positives=min_positives, min_negatives=min_negatives)
    if counts["n_eligible"] == 0:
        return {}
    labels, scores, grp = labels[keep], scores[keep], grp[keep]
    full = partial(M.challenge_score, num_permutations=point_permutations)
    cheap = partial(M.challenge_score, num_permutations=ci_permutations)

    w, name, mean, per_group = _summary(labels, scores, grp, full, min_positives)
    if not per_group:
        return {}

    # Stratified resampling within (group, label) cells; eligibility is a
    # function of cell sizes, which resampling preserves.
    cells = [np.flatnonzero((grp == g) & (labels == y)) for g in np.unique(grp) for y in (0.0, 1.0)]
    cells = [c for c in cells if len(c)]

    def replicate(_b: int, rng: np.random.Generator):
        idx = np.concatenate([rng.choice(c, size=len(c), replace=True) for c in cells])
        wb, _, mb, _ = _summary(labels[idx], scores[idx], grp[idx], cheap, min_positives)
        return (wb, mb, mb - wb)

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    reps = reps.reshape(-1, 3)
    reps = reps[np.isfinite(reps).all(axis=1)]
    if len(reps) == 0:
        lo = hi = np.full(3, np.nan)
    else:
        lo = np.percentile(reps, 2.5, axis=0)
        hi = np.percentile(reps, 97.5, axis=0)

    n_pos_used = int(labels.sum())
    n_total_used = int(len(labels))
    n_excluded = counts["n_groups"] - counts["n_eligible"]
    common = (f"{counts['n_eligible']} groups with >={min_positives} positives and "
              f">={min_negatives} negatives, {n_excluded} excluded "
              f"({counts['n_too_few_negatives']} lacking negatives, "
              f"{counts['n_too_few_positives']} lacking positives); "
              f"groups=abnormality|age_band|sex (no source); "
              f"point permutations={point_permutations}; ci permutations={ci_permutations}")
    return {
        "P5_worst_group": ScalarResult(
            "tpr_at_5", w, float(lo[0]), float(hi[0]), n_pos=int(labels[grp == name].sum()),
            n_total=int((grp == name).sum()), notes=f"worst_group={name}; " + common,
            extra={"worst_group": str(name), "per_group": {str(k): v for k, v in per_group.items()},
                   "eligibility": counts}),
        "P5_mean_group": ScalarResult(
            "tpr_at_5", mean, float(lo[1]), float(hi[1]), n_pos=n_pos_used,
            n_total=n_total_used, notes="unweighted mean over groups; " + common),
        "P5_gap": ScalarResult(
            "delta_tpr_at_5", mean - w, float(lo[2]), float(hi[2]), n_pos=n_pos_used,
            n_total=n_total_used, notes=f"gap=mean-worst; worst_group={name}; " + common),
    }


__all__ = ["GROUP_COLUMNS", "abnormality_token", "eligible_mask", "groups", "worst"]
