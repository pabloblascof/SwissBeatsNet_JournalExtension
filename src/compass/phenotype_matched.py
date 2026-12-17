"""S9.phenotype -- phenotype-matched discrimination, the stratum mixture identity and the ELSA-Brasil reconciliation.

Review 2026-11-16 (soundness C1, M2, M7). Three questions about the phenotype gradient of table 3, each answered from
one scored reporting fold of one head fit, on the duration-aware frame (records >= 8 s, CODE-15% only, as the
``L2_P2_*`` sets of :mod:`src.compass.duration`):

1. **Phenotype-matched discrimination.** P2 ranks abnormal positives and near-normal positives against the *same*
   pool of negatives, most of which have a normal ECG. A model that only detects conduction disease then looks good
   on the abnormal stratum for a reason unrelated to Chagas. The matched AUROC compares positives with negatives *of
   the same phenotype*: abnormal positives against abnormal negatives, near-normal against near-normal. Under the
   six-label definition (``near_normal_six``) and under the normal-ECG flag (``normal_ecg``).
2. **The mixture identity.** Against one shared negative pool, the AUROC of a positive set that is the union of
   disjoint strata equals the positive-count-weighted mean of the stratum AUROCs (each positive contributes its own
   share of negatives ranked below it). :func:`statistics` returns the residual of that identity on real data; it is
   zero to floating-point precision.
3. **ELSA-Brasil reconciliation.** By the identity, a cohort whose seropositives are a share ``w`` abnormal-like and
   ``1 - w`` near-normal-like, ranked against the same negatives, has AUROC ``w * AUROC_abn + (1 - w) * AUROC_nn``.
   ``w`` is a literature constant (:data:`ELSA_CARDIOMYOPATHY_SHARE`), never a fitted value. The prediction assumes
   the internal stratum AUROCs transfer and the negatives look like CODE-15% negatives; it is a consistency check of
   the spectrum account, not a forecast.

Also, per stratum of age (< 50, >= 50; negatives of the same band), the abnormal-minus-near-normal AUROC gap (M7: is
the gradient an age effect?).

Frames. Positives: ``label == 1`` CODE-15% records of >= 8 s; negatives: ``label == 0`` CODE-15% records of >= 8 s
(the label is the run's, post-policy). The shared negative pool is every such negative: the ``L2_*`` frames subsample
negatives to 2% prevalence, but AUROC does not depend on prevalence, and the full pool is the expectation of those
subsamples (the ``auroc_gap`` that :func:`src.compass.duration.gap` writes into the ``L2_P2_gap`` notes is computed the
same way, and the driver checks it is reproduced). A stratum with fewer than ``min_positives`` positives or no
negatives gives NaN.

Interval. A label-stratified patient-cluster bootstrap: each replicate draws positive patients with replacement from
the positive patients and negative patients from the negative patients (a CODE-15% patient's label is constant under
every label policy's patient-level rule; the driver asserts it), and every record carries its patient's draw count as
a weight. All statistics of one replicate share the draw, so differences and mixtures carry their covariance. AUROC
points are :func:`src.eval.metrics.auroc` (the organisers' implementation); replicates are
:func:`src.eval.metrics.weighted_auroc`, which equals it on unit weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.eval import metrics as M

#: Share of ELSA-Brasil seropositives with Chagas cardiomyopathy: 17.3% (Resende et al. 2021, refs.bib
#: ``Resende2021ELSAChagas``). LIT: a published constant, not a registry quantity.
ELSA_CARDIOMYOPATHY_SHARE = 0.173
LONG_SECONDS = 8.0
CODE = "CODE-15%"
SIX_LABELS = ("RBBB", "1dAVb", "LBBB", "SB", "ST", "AF")
AGE_CUT = 50.0
MIN_POSITIVES = 5

#: AUROC statistics: key -> (positive stratum, negative stratum). Strata names are resolved by :func:`strata`.
AUROC_SPECS: dict[str, tuple[str, str]] = {
    # shared negative pool (every >= 8 s CODE-15% negative)
    "pool_all_six": ("pos_six_known", "neg_all"),
    "pool_abn_six": ("pos_abn_six", "neg_all"),
    "pool_nn_six": ("pos_nn_six", "neg_all"),
    "pool_all_ecg": ("pos_ecg_known", "neg_all"),
    "pool_abn_ecg": ("pos_abn_ecg", "neg_all"),
    "pool_nn_ecg": ("pos_nn_ecg", "neg_all"),
    # phenotype-matched negatives
    "matched_abn_six": ("pos_abn_six", "neg_abn_six"),
    "matched_nn_six": ("pos_nn_six", "neg_nn_six"),
    "matched_abn_ecg": ("pos_abn_ecg", "neg_abn_ecg"),
    "matched_nn_ecg": ("pos_nn_ecg", "neg_nn_ecg"),
    # age bands, negatives of the same band
    "age_lt50_abn_six": ("pos_abn_six_lt50", "neg_lt50"),
    "age_lt50_nn_six": ("pos_nn_six_lt50", "neg_lt50"),
    "age_ge50_abn_six": ("pos_abn_six_ge50", "neg_ge50"),
    "age_ge50_nn_six": ("pos_nn_six_ge50", "neg_ge50"),
}
#: Differences of two AUROC statistics (metric ``delta_auroc``): key -> (a, b), value a - b.
GAP_SPECS: dict[str, tuple[str, str]] = {
    "gap_pool_six": ("pool_abn_six", "pool_nn_six"),
    "gap_pool_ecg": ("pool_abn_ecg", "pool_nn_ecg"),
    "gap_matched_six": ("matched_abn_six", "matched_nn_six"),
    "gap_matched_ecg": ("matched_abn_ecg", "matched_nn_ecg"),
    "gap_age_lt50_six": ("age_lt50_abn_six", "age_lt50_nn_six"),
    "gap_age_ge50_six": ("age_ge50_abn_six", "age_ge50_nn_six"),
}
#: Mixture predictions (metric ``auroc``): key -> (abnormal stratum, near-normal stratum).
MIXTURE_SPECS: dict[str, tuple[str, str]] = {
    "elsa_pred_six": ("pool_abn_six", "pool_nn_six"),
    "elsa_pred_ecg": ("pool_abn_ecg", "pool_nn_ecg"),
}


def long_code_frame(df: pd.DataFrame, long_seconds: float = LONG_SECONDS) -> pd.DataFrame:
    """CODE-15% records of ``duration_s >= long_seconds`` with a 0/1 label (the L2 negatives and CODE positives)."""
    d = df["duration_s"].to_numpy(dtype=np.float64)
    lab = df["label"].to_numpy(dtype=np.float64)
    keep = (df["source"] == CODE).to_numpy() & np.isfinite(d) & (d >= long_seconds) & np.isin(lab, (0.0, 1.0))
    return df.loc[keep].reset_index(drop=True)


def strata(df: pd.DataFrame, age_cut: float = AGE_CUT) -> dict[str, np.ndarray]:
    """Boolean masks over ``df`` (a :func:`long_code_frame`) for every stratum :data:`AUROC_SPECS` names.

    ``near_normal_six`` / ``normal_ecg`` NaN puts a record in no phenotype stratum; missing ``age`` in no age band.
    """
    lab = df["label"].to_numpy(dtype=np.float64)
    pos, neg = lab == 1.0, lab == 0.0
    six = df["near_normal_six"].to_numpy(dtype=np.float64)
    ecg = df["normal_ecg"].to_numpy(dtype=np.float64)
    age = df["age"].to_numpy(dtype=np.float64) if "age" in df.columns else np.full(len(df), np.nan)
    lt, ge = np.isfinite(age) & (age < age_cut), np.isfinite(age) & (age >= age_cut)
    abn6, nn6 = six == 0.0, six == 1.0
    abne, nne = ecg == 0.0, ecg == 1.0
    return {
        "neg_all": neg, "neg_abn_six": neg & abn6, "neg_nn_six": neg & nn6,
        "neg_abn_ecg": neg & abne, "neg_nn_ecg": neg & nne, "neg_lt50": neg & lt, "neg_ge50": neg & ge,
        "pos_six_known": pos & (abn6 | nn6), "pos_abn_six": pos & abn6, "pos_nn_six": pos & nn6,
        "pos_ecg_known": pos & (abne | nne), "pos_abn_ecg": pos & abne, "pos_nn_ecg": pos & nne,
        "pos_abn_six_lt50": pos & abn6 & lt, "pos_nn_six_lt50": pos & nn6 & lt,
        "pos_abn_six_ge50": pos & abn6 & ge, "pos_nn_six_ge50": pos & nn6 & ge,
    }


def mixture_auroc(aurocs: dict[str, float] | tuple[float, float], weight: float) -> float:
    """``weight * a + (1 - weight) * b`` for ``aurocs = (a, b)``: a two-stratum mixture's AUROC against a shared pool."""
    a, b = aurocs if isinstance(aurocs, tuple) else tuple(aurocs.values())
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    return float(weight * a + (1.0 - weight) * b)


def identity_residual(df: pd.DataFrame, masks: dict[str, np.ndarray], union: str, parts: tuple[str, ...],
                      neg: str = "neg_all", weights: Optional[np.ndarray] = None) -> float:
    """AUROC(union vs neg) minus the positive-weighted mean of AUROC(part vs neg); 0 when the parts partition the union.

    Positive weight is the count (or, with ``weights``, the total weight) of each part's positives.
    """
    s = df["score"].to_numpy(dtype=np.float64)
    w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=np.float64)

    def auc(pm):
        m = pm | masks[neg]
        return M.weighted_auroc(pm[m].astype(float), s[m], w[m])

    parts = tuple(p for p in parts if float(w[masks[p]].sum()) > 0)  # an empty stratum contributes nothing
    if not parts or float(w[masks[neg]].sum()) <= 0:
        return float("nan")
    whole = auc(masks[union])
    num = sum(float(w[masks[p]].sum()) * auc(masks[p]) for p in parts)
    den = sum(float(w[masks[p]].sum()) for p in parts)
    return float(whole - num / den)


@dataclass
class RunStatistics:
    """Points, bootstrap replicates (``n_bootstrap`` x statistics) and counts of one scored fold."""

    keys: list[str]
    point: dict[str, float]
    replicates: np.ndarray
    counts: dict[str, int]
    identity: dict[str, float]

    def interval(self, key: str, alpha: float = 0.05) -> tuple[float, float]:
        r = self.replicates[:, self.keys.index(key)]
        r = r[np.isfinite(r)]
        if r.size == 0:
            return float("nan"), float("nan")
        lo, hi = np.percentile(r, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return float(lo), float(hi)


def _values(scores: np.ndarray, masks: dict[str, np.ndarray], weights: Optional[np.ndarray], weight: float,
            min_positives: int, use_official: bool) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, (p, n) in AUROC_SPECS.items():
        pm, nm = masks[p], masks[n]
        if int(pm.sum()) < min_positives or not nm.any():
            out[key] = float("nan")
            continue
        m = pm | nm
        y = pm[m].astype(np.float64)
        if use_official:
            out[key] = M.auroc(y, scores[m])
        else:
            try:
                out[key] = M.weighted_auroc(y, scores[m], weights[m])
            except ValueError:  # a replicate with zero weight on one class
                out[key] = float("nan")
    for key, (a, b) in GAP_SPECS.items():
        out[key] = out[a] - out[b]
    for key, (a, b) in MIXTURE_SPECS.items():
        out[key] = mixture_auroc((out[a], out[b]), weight)
    return out


def statistics(df: pd.DataFrame, *, weight: float = ELSA_CARDIOMYOPATHY_SHARE, n_bootstrap: int = M.N_BOOTSTRAP,
               seed: int = 0, min_positives: int = MIN_POSITIVES, age_cut: float = AGE_CUT) -> RunStatistics:
    """Every statistic of :data:`AUROC_SPECS`, :data:`GAP_SPECS` and :data:`MIXTURE_SPECS` on one scored fold.

    ``df`` needs ``label``, ``score``, ``patient_key``, ``source``, ``duration_s``, ``near_normal_six``,
    ``normal_ecg`` and (for the age bands) ``age``; it is restricted with :func:`long_code_frame` here. The interval
    is the label-stratified patient-cluster bootstrap of the module docstring.
    """
    f = long_code_frame(df)
    masks = strata(f, age_cut)
    s = f["score"].to_numpy(dtype=np.float64)
    point = _values(s, masks, None, weight, min_positives, use_official=True)
    keys = list(point)
    lab = f["label"].to_numpy(dtype=np.float64)
    pk = f["patient_key"].astype(str).to_numpy()
    groups = {}
    for cls in (1.0, 0.0):
        idx = np.flatnonzero(lab == cls)
        codes, inv = np.unique(pk[idx], return_inverse=True)
        groups[cls] = (idx, inv, codes.size)
    rng = np.random.default_rng(seed)
    reps = np.full((int(n_bootstrap), len(keys)), np.nan)
    w = np.zeros(len(f))
    for b in range(int(n_bootstrap)):
        for cls, (idx, inv, ng) in groups.items():
            draws = np.bincount(rng.integers(0, ng, ng), minlength=ng).astype(np.float64)
            w[idx] = draws[inv]
        v = _values(s, masks, w, weight, min_positives, use_official=False)
        reps[b] = [v[k] for k in keys]
    counts = {k: int(m.sum()) for k, m in masks.items()}
    counts["patients_pos"] = int(groups[1.0][2])
    counts["patients_neg"] = int(groups[0.0][2])
    ident = {"six": identity_residual(f, masks, "pos_six_known", ("pos_abn_six", "pos_nn_six")),
             "ecg": identity_residual(f, masks, "pos_ecg_known", ("pos_abn_ecg", "pos_nn_ecg"))}
    return RunStatistics(keys, point, reps, counts, ident)


def composition(df: pd.DataFrame, stratum: str, labels: tuple[str, ...] = SIX_LABELS) -> dict[str, np.ndarray]:
    """Per-label indicators among the records of one stratum of :func:`strata` (on a :func:`long_code_frame`).

    Returns ``{label: 0/1 array}`` (NaN where the label is missing), aligned with ``df.loc[mask]``.
    """
    f = long_code_frame(df)
    m = strata(f)[stratum]
    sub = f.loc[m]
    return {lab: sub[lab].to_numpy(dtype=np.float64) for lab in labels}


__all__ = [
    "AUROC_SPECS", "ELSA_CARDIOMYOPATHY_SHARE", "GAP_SPECS", "MIXTURE_SPECS", "RunStatistics", "composition",
    "identity_residual", "long_code_frame", "mixture_auroc", "statistics", "strata",
]
