"""P2 -- the near-normal / asymptomatic-positive proxy (PLAN.md S1.3).

The paper's most load-bearing instrument. Chagas-positive records are split by
whether their ECG carries any overt abnormality:

* ``definition="six"``: near-normal = none of the six CODE auxiliary labels
  (``1dAVb, RBBB, LBBB, SB, ST, AF``), i.e. ``near_normal_six == 1``. The
  labels come from ``exams.csv`` via the S0.7 join, never from the Challenge
  headers. SaMi-Trop has no six-label annotation (NaN), so under this
  definition SaMi-Trop positives are **unpartitionable and excluded from both
  subgroups**; the frames record how many positives were dropped for that
  reason. Eval-set names: ``P2_near_normal``, ``P2_abnormal``, ``P2_gap``.
* ``definition="normal_ecg"``: near-normal = ``normal_ecg == 1``, which all
  three corpora carry. Names: ``P2n_near_normal``, ``P2n_abnormal``, ``P2n_gap``.

Reporting both is the cheap mitigation PLAN.md asks for: the six labels are
text-mined, not adjudicated, so a gap that survives both definitions is
harder to attribute to label noise.

**Eval-set composition.** TPR@5% depends on prevalence, so the two subgroup
frames are *not* the subgroup alone: each is **all negatives of the fold plus
the positive subgroup**. The two frames then share their negatives and differ
only in which positives they ask the ranker to find, which is what "does the
model find asymptomatic-like positives as readily as cardiomyopathy-like
ones" means. The composition differs from the fold's native one in n_pos, not
in the negative pool, and that is stated with the number (``n_pos``,
``n_total`` on every row). AUROC/AUPRC are computed on the same frames --
AUROC is prevalence-free and AUPRC is reported for completeness.

**The gap** is ``tpr(abnormal) - tpr(near_normal)``: positive means the model
finds overt disease more readily than near-normal disease. It is computed
with the **positive counts equalised**: TPR@5% has a fixed share of slots,
so a frame with more positives pushes the 95th-percentile threshold up and
scores lower for no reason of the model's -- with one shared score
distribution and 1000 vs 400 positives the raw gap came out at +0.05 with an
interval excluding zero. So the larger subgroup is subsampled without
replacement to the smaller's size ``n_eq``; the point estimate is the mean
over ``n_point_subsamples`` such draws, and every bootstrap replicate draws
``n_eq`` positives with replacement from each subgroup and one shared
resample of the negatives. Resampling negatives jointly removes the part of
the variance that is only "which negatives happened to be drawn", noise
common to both arms and not part of the gap. The subgroup frames themselves
(``P2_near_normal``, ``P2_abnormal``) are registered at their native
``n_pos``; only the gap is equalised, and its ``notes`` say so. The
prevalence-free AUROC gap on the same frames is carried in the gap row's
``notes`` and ``extra`` as a cross-check.

P2 is a relative instrument: absence of overt abnormality is not confirmation
of absent progression, and a within-cohort partition cannot recover an
absolute figure (carry into the methods text, PLAN.md S1.3).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Literal, Optional

import numpy as np
import pandas as pd

from src.eval import metrics as M
from src.eval.report import ScalarResult, parallel_replicates

Definition = Literal["six", "normal_ecg"]

PREFIX = {"six": "P2", "normal_ecg": "P2n"}
NEAR_NORMAL_COLUMN = {"six": "near_normal_six", "normal_ecg": "normal_ecg"}


@dataclass
class Partition:
    """Boolean masks over the rows of the frame handed to :func:`partition`."""

    definition: str
    negative: np.ndarray
    near_normal_pos: np.ndarray
    abnormal_pos: np.ndarray
    unpartitioned_pos: np.ndarray  # positives whose definition column is NaN

    @property
    def eval_near_normal(self) -> np.ndarray:
        return self.negative | self.near_normal_pos

    @property
    def eval_abnormal(self) -> np.ndarray:
        return self.negative | self.abnormal_pos

    def counts(self) -> dict[str, int]:
        return {
            "n_neg": int(self.negative.sum()),
            "n_near_normal_pos": int(self.near_normal_pos.sum()),
            "n_abnormal_pos": int(self.abnormal_pos.sum()),
            "n_unpartitioned_pos": int(self.unpartitioned_pos.sum()),
        }


def partition(meta_df: pd.DataFrame, definition: Definition = "six") -> Partition:
    """Split ``meta_df`` (needs ``label`` and the definition column) into P2 masks.

    Rows with NaN ``label`` (dropped under the label policy) belong to no mask.
    """
    if definition not in NEAR_NORMAL_COLUMN:
        raise ValueError(f"definition must be 'six' or 'normal_ecg', got {definition!r}")
    col = NEAR_NORMAL_COLUMN[definition]
    if "label" not in meta_df.columns:
        raise ValueError("meta_df needs a 'label' column (apply the label policy first)")
    if col not in meta_df.columns:
        raise ValueError(f"meta_df lacks {col!r}, required for definition={definition!r}")

    label = meta_df["label"].to_numpy(dtype=np.float64)
    flag = meta_df[col].to_numpy(dtype=np.float64)
    pos = label == 1.0
    neg = label == 0.0
    known = ~np.isnan(flag)
    near = pos & known & (flag == 1.0)
    abn = pos & known & (flag == 0.0)
    unp = pos & ~known
    return Partition(definition, neg, near, abn, unp)


def _bootstrap_gap(
    labels: np.ndarray,
    scores: np.ndarray,
    part: Partition,
    *,
    n_bootstrap: int,
    seed: int,
    ci_permutations: int,
    point_permutations: int = 10**4,
    n_point_subsamples: int = 10,
    n_jobs: int = 1,
) -> tuple[float, float, float, dict[str, float]]:
    """Paired, positive-equalised bootstrap of ``tpr(abnormal) - tpr(near_normal)``.

    Returns ``(gap, lo, hi, detail)`` with ``detail = {n_eq, n_point_subsamples,
    auroc_gap}``. See the module docstring for why the positives are
    equalised; ``auroc_gap`` is the prevalence-free cross-check on the
    unequalised frames.
    """
    neg_idx = np.flatnonzero(part.negative)
    near_idx = np.flatnonzero(part.near_normal_pos)
    abn_idx = np.flatnonzero(part.abnormal_pos)
    n_eq = min(len(near_idx), len(abn_idx))
    full = partial(M.challenge_score, num_permutations=point_permutations)
    cheap = partial(M.challenge_score, num_permutations=ci_permutations)

    def tpr(idx_pos, idx_neg, fn):
        idx = np.concatenate([idx_pos, idx_neg])
        return float(fn(labels[idx], scores[idx]))

    def sub(idx, rng):
        return idx if len(idx) == n_eq else rng.choice(idx, size=n_eq, replace=False)

    # Point: mean over subsamples of the larger arm (one draw if already equal).
    k = 1 if len(near_idx) == len(abn_idx) else max(1, int(n_point_subsamples))
    rng_pt = np.random.default_rng(seed + 10_007)
    pts = [tpr(sub(abn_idx, rng_pt), neg_idx, full) - tpr(sub(near_idx, rng_pt), neg_idx, full)
           for _ in range(k)]
    point = float(np.mean(pts))
    auroc_gap = tpr(abn_idx, neg_idx, M.auroc) - tpr(near_idx, neg_idx, M.auroc)

    def replicate(_b: int, rng: np.random.Generator) -> float:
        n_b = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        a_b = rng.choice(abn_idx, size=n_eq, replace=True)
        m_b = rng.choice(near_idx, size=n_eq, replace=True)
        return tpr(a_b, n_b, cheap) - tpr(m_b, n_b, cheap)

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    lo, hi = min(float(lo), point), max(float(hi), point)
    return point, lo, hi, {"n_eq": int(n_eq), "n_point_subsamples": int(k), "auroc_gap": float(auroc_gap)}


def frames(
    meta_df: pd.DataFrame,
    scores: np.ndarray,
    definition: Definition = "six",
    *,
    min_positives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    seed: int = 0,
    ci_permutations: int = 16,
    point_permutations: int = 10**4,
    n_point_subsamples: int = 10,
    n_jobs: int = 1,
) -> dict[str, object]:
    """Build the P2 eval frames and the gap scalar for :mod:`src.eval.report`.

    Returns ``{"<P>_near_normal": DataFrame, "<P>_abnormal": DataFrame,
    "<P>_gap": ScalarResult}`` (``P`` = ``P2`` or ``P2n``). A subgroup with
    fewer than ``min_positives`` positives is omitted, and so is the gap: a
    TPR over three positives is not a number the paper can use.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(meta_df):
        raise ValueError("scores must align with meta_df rows")
    part = partition(meta_df, definition)
    p = PREFIX[definition]
    counts = part.counts()
    note = (f"definition={definition}; negatives shared; "
            f"n_unpartitioned_pos={counts['n_unpartitioned_pos']}")

    df = meta_df.copy()
    df["score"] = scores
    out: dict[str, object] = {}
    have_near = counts["n_near_normal_pos"] >= min_positives
    have_abn = counts["n_abnormal_pos"] >= min_positives
    if have_near:
        out[f"{p}_near_normal"] = df[part.eval_near_normal].reset_index(drop=True)
    if have_abn:
        out[f"{p}_abnormal"] = df[part.eval_abnormal].reset_index(drop=True)
    if have_near and have_abn and counts["n_neg"] > 0:
        labels = df["label"].to_numpy(dtype=np.float64)
        gap, lo, hi, detail = _bootstrap_gap(
            labels, scores, part, n_bootstrap=n_bootstrap, seed=seed,
            ci_permutations=ci_permutations, point_permutations=point_permutations,
            n_point_subsamples=n_point_subsamples, n_jobs=n_jobs)
        out[f"{p}_gap"] = ScalarResult(
            metric="delta_tpr_at_5", value=gap, ci_low=lo, ci_high=hi,
            n_pos=2 * detail["n_eq"],
            n_total=int(2 * detail["n_eq"] + counts["n_neg"]),
            notes=("gap=tpr(abnormal)-tpr(near_normal), paired bootstrap, positives equalised "
                   f"to n_eq={detail['n_eq']} per arm (point = mean over "
                   f"{detail['n_point_subsamples']} subsamples of the larger arm); "
                   f"auroc_gap={detail['auroc_gap']:.4f} (unequalised, prevalence-free); "
                   f"point permutations={point_permutations}; ci permutations={ci_permutations}; "
                   + note),
            extra={**counts, **detail},
        )
    out["_counts"] = counts
    return out


__all__ = ["Partition", "partition", "frames", "PREFIX", "NEAR_NORMAL_COLUMN"]
