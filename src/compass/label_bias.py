"""S9.biases -- label provenance, the label policies, confounding and model-side bias.

Pure functions over ``data/cache/metadata.parquet`` and saved prediction
frames (``results/runs/<run_id>/preds_*.parquet``). The driver is
``scripts/experiments/label_bias.py``; every number it registers is computed
by :mod:`src.eval.metrics` (descriptive statistics, ``auroc``,
``challenge_score_fast``) and appended through
``scripts/experiments/register_analysis.py`` (task ``S9.biases``).

Three kinds of Chagas label (Challenge Data Access page, quoted in
``docs/paper_handoff/02_DATA.md`` section 2):

==========  =================================  ===========================
source      label                              how it was established
==========  =================================  ===========================
CODE-15%    per exam, mixed (~2-3% positive)   self-reported
SaMi-Trop   all positive                       serology
PTB-XL      all negative                       assumed from geography
==========  =================================  ===========================

Exam categories (CODE-15%, on the raw per-exam label ``chagas_raw``)::

    consistent_pos   every exam of the patient self-reported positive
    conflict_pos     a positive exam of a patient who also has a negative exam
    conflict_neg     a negative exam of a patient who also has a positive exam
    consistent_neg   every exam of the patient negative ("never positive")

plus ``samitrop_pos`` and ``ptbxl_neg``. Under ``any_positive`` (D-025) the
``conflict_neg`` exams are positives: they are the "hidden" positives of R8
section 2.3 (exam not self-reported, patient positive elsewhere).

Format-matched negative-referenced percentile. For a score vector and a
reference set R (by default the CODE-15% ``consistent_neg`` records of the
same outer fold and the same duration class, < 8 s or >= 8 s), each record
gets ``u = (#{r in R: r < s} + 0.5 #{r in R: r == s}) / |R|``
(:func:`reference_percentile`). The mean of ``u`` over a set of positives is
exactly the AUROC of those positives against R (ties counted one half;
``tests/test_label_bias.py`` asserts equality with
:func:`src.eval.metrics.auroc`), and pooling over folds and duration classes
gives the probability that a positive outranks a random negative of its own
fold and record format. Comparing within the duration class removes the
record-length shortcut (D-035) without discarding the short records, and
comparing against one fixed negative set makes positives of different strata
(age bands, phenotypes, sources) commensurable. ``u > 0.95`` flags a record
above 95% of its reference negatives: sensitivity at 95% format-matched
specificity, close to the Challenge operating point (at 2% prevalence the top
5% holds about 3.5-4.5% of the negatives for TPR@5% between 0.4 and 0.8).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from src.compass.duration import LONG_SECONDS
from src.data.labels import CODE_SOURCE, POLICY_COLUMNS, LabelPolicy

SAMI_SOURCE = "SaMi-Trop"
PTBXL_SOURCE = "PTB-XL"
SOURCES = (CODE_SOURCE, SAMI_SOURCE, PTBXL_SOURCE)
SOURCE_TOKENS = {CODE_SOURCE: "code15", SAMI_SOURCE: "samitrop", PTBXL_SOURCE: "ptbxl"}

#: How each corpus's Chagas label was established (Challenge Data Access page; 02_DATA section 2).
CHAGAS_LABEL_PROVENANCE = {
    CODE_SOURCE: "self-report",
    SAMI_SOURCE: "serology",
    PTBXL_SOURCE: "assumed negative (geography)",
}

#: Policies from the most to the least permissive positive class (config spellings).
POLICY_ORDER = (
    LabelPolicy.any_positive.value,
    LabelPolicy.majority_tie_positive.value,
    LabelPolicy.exam_level.value,
    LabelPolicy.majority_tie_negative.value,
    LabelPolicy.drop_conflicting.value,
)
POLICY_COLUMN = {p.value: c for p, c in POLICY_COLUMNS.items()}
POLICY_SHORT = {
    "any_positive": "any-positive",
    "majority_tie_positive": "majority (tie +)",
    "exam_level": "exam-level",
    "majority_tie_negative": "majority (tie -)",
    "drop_conflicting": "drop conflicting",
}

SIX_LABELS = ("1dAVb", "RBBB", "LBBB", "SB", "ST", "AF")

EXAM_CATEGORIES = ("consistent_pos", "conflict_pos", "conflict_neg", "consistent_neg", "samitrop_pos", "ptbxl_neg")
#: Conflicting patients by their share of positive exams.
MAJORITY_CLASSES = ("majority_pos", "tie", "majority_neg")

#: Patterns of label change over the patient's age at exam (:func:`conflict_order`).
ORDER_PATTERNS = ("neg_to_pos", "pos_to_neg", "both_directions", "same_age")

#: Age at which PTB-XL codes ages > 89 (PhysioNet page; 02_DATA section 14).
PTBXL_AGE_CODE = 300.0


# --------------------------------------------------------------------------
# Label provenance and the CODE-15% conflicts
# --------------------------------------------------------------------------


def _code(meta: pd.DataFrame) -> pd.DataFrame:
    return meta[meta["source"] == CODE_SOURCE]


def patient_table(meta: pd.DataFrame) -> pd.DataFrame:
    """Per CODE-15% patient: ``n_exams``, ``n_pos`` (self-reported positive exams), ``frac_pos``,
    ``conflicting`` (both labels present), ``tie`` (conflicting and exactly half positive),
    ``majority`` (one of :data:`MAJORITY_CLASSES` for conflicting patients, else ``""``).

    Index ``patient_key``. Only ``chagas_raw`` is read, so the table is policy-independent.
    """
    code = _code(meta)
    y = code["chagas_raw"].astype(int)
    g = y.groupby(code["patient_key"])
    out = pd.DataFrame({"n_exams": g.size(), "n_pos": g.sum()})
    out["frac_pos"] = out["n_pos"] / out["n_exams"]
    out["conflicting"] = (out["n_pos"] > 0) & (out["n_pos"] < out["n_exams"])
    out["tie"] = out["conflicting"] & (2 * out["n_pos"] == out["n_exams"])
    maj = np.where(~out["conflicting"], "", np.where(out["tie"], "tie",
                   np.where(out["frac_pos"] > 0.5, "majority_pos", "majority_neg")))
    out["majority"] = maj
    return out


def exam_category(meta: pd.DataFrame) -> pd.Series:
    """The exam category of every record (see the module docstring), aligned with ``meta``."""
    pt = patient_table(meta)
    cat = pd.Series("", index=meta.index, dtype=object)
    code = meta["source"] == CODE_SOURCE
    n_pos = meta.loc[code, "patient_key"].map(pt["n_pos"])
    n_ex = meta.loc[code, "patient_key"].map(pt["n_exams"])
    raw = meta.loc[code, "chagas_raw"].astype(int)
    conflicting = (n_pos > 0) & (n_pos < n_ex)
    cat.loc[code] = np.where(
        conflicting, np.where(raw == 1, "conflict_pos", "conflict_neg"),
        np.where(n_pos == n_ex, "consistent_pos", "consistent_neg"),
    )
    cat.loc[meta["source"] == SAMI_SOURCE] = "samitrop_pos"
    cat.loc[meta["source"] == PTBXL_SOURCE] = "ptbxl_neg"
    if (cat == "").any():
        raise ValueError(f"records with an unknown source: {sorted(meta.loc[cat == '', 'source'].unique())}")
    return cat


def majority_class(meta: pd.DataFrame) -> pd.Series:
    """For records of conflicting CODE-15% patients, the patient's :data:`MAJORITY_CLASSES` value; else ``""``."""
    pt = patient_table(meta)
    out = pd.Series("", index=meta.index, dtype=object)
    code = meta["source"] == CODE_SOURCE
    out.loc[code] = meta.loc[code, "patient_key"].map(pt["majority"]).fillna("").to_numpy()
    return out


def conflict_order(meta: pd.DataFrame) -> pd.DataFrame:
    """Direction of the label change of every conflicting CODE-15% patient, ordered by age at exam.

    CODE-15% carries no exam date. ``exams.csv`` ``timey`` is recorded on one
    exam per patient only (the youngest), so it cannot order exams, and
    ``exam_id`` agrees with age order on only ~71% of within-patient pairs
    (both checked by the driver). The integer age at exam is the only order
    available: a (positive, negative) exam pair whose ages differ is ordered;
    exams of the same age are not.

    Per patient: ``n_neg_then_pos`` (pairs with the negative exam at a
    younger age), ``n_pos_then_neg`` (the reverse), and ``pattern``:
    ``neg_to_pos`` / ``pos_to_neg`` (all ordered pairs in one direction),
    ``both_directions`` (ordered pairs both ways: a label that goes back,
    e.g. + - + over three ages, which neither seroconversion nor a one-off
    diagnosis can produce) or ``same_age`` (no ordered pair).
    """
    pt = patient_table(meta)
    keys = pt.index[pt["conflicting"]]
    code = _code(meta)
    sub = code[code["patient_key"].isin(keys)][["patient_key", "age", "chagas_raw"]]
    rows = []
    for key, df in sub.groupby("patient_key", sort=True):
        a = df["age"].to_numpy(dtype=float)
        y = df["chagas_raw"].to_numpy(dtype=int)
        ap, an = a[y == 1], a[y == 0]
        diff = ap[:, None] - an[None, :]  # positive age minus negative age
        n_np = int((diff > 0).sum())
        n_pn = int((diff < 0).sum())
        if n_np and n_pn:
            pattern = "both_directions"
        elif n_np:
            pattern = "neg_to_pos"
        elif n_pn:
            pattern = "pos_to_neg"
        else:
            pattern = "same_age"
        rows.append((key, len(df), int(y.sum()), n_np, n_pn, pattern))
    return pd.DataFrame(rows, columns=["patient_key", "n_exams", "n_pos", "n_neg_then_pos", "n_pos_then_neg",
                                       "pattern"]).set_index("patient_key")


def within_patient_contrast(meta: pd.DataFrame, column: str) -> pd.Series:
    """Per conflicting CODE-15% patient: mean of ``column`` over its positive exams minus over its negative exams.

    A within-patient comparison: positive minus negative exams of the same
    person. If the self-report on an exam were independent of that exam's
    ECG, the mean over patients would be ~0. Patients with ``column``
    missing on all of one side are dropped (NaN).
    """
    pt = patient_table(meta)
    code = _code(meta)
    sub = code[code["patient_key"].isin(pt.index[pt["conflicting"]])]
    v = sub[column].astype(float)
    g = v.groupby([sub["patient_key"], sub["chagas_raw"].astype(int)]).mean().unstack()
    return (g[1] - g[0]).rename(f"{column}_pos_minus_neg")


def within_patient_varies(meta: pd.DataFrame, column: str) -> pd.Series:
    """Per conflicting CODE-15% patient: does ``column`` take more than one non-missing value across its exams?

    A patient whose exams all share one value of ``column`` contributes
    exactly 0 to :func:`within_patient_contrast`, whatever its labels, so the
    contrast averaged over all conflicting patients is pulled towards 0 by
    them. The patients flagged True here are the informative ones: only they
    can show an association between an exam's self-report and that exam's
    value of ``column``. Indexed like :func:`within_patient_contrast`.
    """
    pt = patient_table(meta)
    code = _code(meta)
    sub = code[code["patient_key"].isin(pt.index[pt["conflicting"]])]
    n_values = sub[column].astype(float).groupby(sub["patient_key"]).nunique(dropna=True)
    return (n_values > 1).rename(f"{column}_varies")


def within_patient_contrast_informative(meta: pd.DataFrame, column: str) -> pd.Series:
    """:func:`within_patient_contrast` restricted to the patients of :func:`within_patient_varies` (NaN dropped)."""
    d = within_patient_contrast(meta, column)
    varies = within_patient_varies(meta, column).reindex(d.index, fill_value=False).astype(bool)
    return d[varies.to_numpy()].dropna()


# --------------------------------------------------------------------------
# Label policies
# --------------------------------------------------------------------------


def policy_counts(meta: pd.DataFrame) -> pd.DataFrame:
    """Per (source, policy): positive / negative / dropped records and patients.

    Patients are counted as ``patients_pos`` (>= 1 positive record kept),
    ``patients_neg`` (only negative records kept) and ``patients_dropped``
    (no record kept). Under ``exam_level`` a conflicting patient contributes
    both classes and is counted in ``patients_pos``. Rows for each source and
    for ``all``.
    """
    rows = []
    groups = [(SOURCE_TOKENS[s], meta[meta["source"] == s]) for s in SOURCES] + [("all", meta)]
    for token, df in groups:
        for policy in POLICY_ORDER:
            lab = df[POLICY_COLUMN[policy]]
            kept = lab.notna()
            pos = lab == 1
            p_any_pos = pos.groupby(df["patient_key"]).any()
            p_any_kept = kept.groupby(df["patient_key"]).any()
            rows.append(dict(
                source=token, policy=policy,
                records_pos=int(pos.sum()), records_neg=int((lab == 0).sum()), records_dropped=int((~kept).sum()),
                patients_pos=int(p_any_pos.sum()), patients_neg=int((p_any_kept & ~p_any_pos).sum()),
                patients_dropped=int((~p_any_kept).sum()),
            ))
    out = pd.DataFrame(rows)
    out["records_kept"] = out["records_pos"] + out["records_neg"]
    return out


def transition_table(meta: pd.DataFrame) -> pd.DataFrame:
    """CODE-15% records by exam category x majority class, with the label each policy gives them.

    One row per (category, majority) cell: ``n_records``, ``n_patients`` and
    one column per policy holding ``1``, ``0`` or ``dropped``. Each cell must
    receive a single label under each policy (asserted): the policies are
    deterministic functions of the cell.
    """
    code = meta[meta["source"] == CODE_SOURCE].copy()
    code["category"] = exam_category(meta).loc[code.index]
    code["majority"] = majority_class(meta).loc[code.index]
    rows = []
    for (cat, maj), df in code.groupby(["category", "majority"], sort=False):
        row = dict(category=cat, majority=maj or "-", n_records=len(df), n_patients=df["patient_key"].nunique())
        for policy in POLICY_ORDER:
            vals = df[POLICY_COLUMN[policy]]
            uniq = set(vals.dropna().astype(int).unique().tolist())
            n_nan = int(vals.isna().sum())
            if n_nan and uniq or len(uniq) > 1:
                raise AssertionError(f"cell ({cat}, {maj}) gets several labels under {policy}")
            row[policy] = "dropped" if n_nan else str(uniq.pop())
        rows.append(row)
    order = {c: i for i, c in enumerate(EXAM_CATEGORIES)}
    morder = {m: i for i, m in enumerate(("-",) + MAJORITY_CLASSES)}
    out = pd.DataFrame(rows)
    return out.sort_values(["category", "majority"], key=lambda s: s.map(order if s.name == "category" else morder)
                           ).reset_index(drop=True)


def policy_disagreement(meta: pd.DataFrame, source: str = CODE_SOURCE) -> pd.DataFrame:
    """Records of ``source`` whose label differs between two policies (dropped counts as its own value)."""
    df = meta[meta["source"] == source]
    lab = {p: df[POLICY_COLUMN[p]].fillna(-1).astype(int).to_numpy() for p in POLICY_ORDER}
    mat = pd.DataFrame(0, index=list(POLICY_ORDER), columns=list(POLICY_ORDER), dtype=int)
    for a in POLICY_ORDER:
        for b in POLICY_ORDER:
            mat.loc[a, b] = int((lab[a] != lab[b]).sum())
    return mat


# --------------------------------------------------------------------------
# Acquisition and demographic covariates
# --------------------------------------------------------------------------


def duration_class(duration_s) -> np.ndarray:
    """``"short"`` (< 8 s, the zero-padded 7.3 s format and trimmed records) or ``"long"`` (D-035)."""
    d = np.asarray(duration_s, dtype=float)
    return np.where(d < LONG_SECONDS, "short", "long")


def record_format(meta: pd.DataFrame) -> np.ndarray:
    """Nominal format: ``7.3s`` (2,934 samples at 400 Hz), ``10.2s`` (4,096 at 400 Hz), ``10s`` (5,000 at
    500 Hz) or ``other`` (zero-trimmed lengths; 02_DATA section 7.1)."""
    fs = meta["fs"].to_numpy()
    n = meta["n_samples"].to_numpy()
    return np.select([(fs == 400) & (n == 2934), (fs == 400) & (n == 4096), (fs == 500) & (n == 5000)],
                     ["7.3s", "10.2s", "10s"], default="other")


def age_decade(age) -> np.ndarray:
    """``<30``, ``30-39``, ..., ``70-79``, ``>=80``; ``""`` for a missing age or PTB-XL's age code."""
    a = np.asarray(age, dtype=float)
    edges = [30, 40, 50, 60, 70, 80]
    names = np.array(["<30", "30-39", "40-49", "50-59", "60-69", "70-79", ">=80"], dtype=object)
    idx = np.searchsorted(edges, a, side="right")
    out = names[np.clip(idx, 0, len(names) - 1)]
    out[~np.isfinite(a) | (a >= PTBXL_AGE_CODE)] = ""
    return out


def clean_age(meta: pd.DataFrame) -> pd.Series:
    """Age with PTB-XL's ``300`` code (ages > 89) set missing."""
    a = meta["age"].astype(float)
    return a.where(a < PTBXL_AGE_CODE)


def exams_per_patient_class(n_exams) -> np.ndarray:
    """``1``, ``2-3``, ``4-6``, ``>=7`` (R7 section 2.1's strata)."""
    n = np.asarray(n_exams, dtype=int)
    return np.select([n == 1, n <= 3, n <= 6], ["1", "2-3", "4-6"], default=">=7")


# --------------------------------------------------------------------------
# Negative-referenced percentiles
# --------------------------------------------------------------------------


def _strata_codes(strata: Optional[Sequence], n: int) -> np.ndarray:
    if strata is None:
        return np.zeros(n, dtype=np.int64)
    cols = [np.asarray(s, dtype=object).astype(str) for s in strata]
    for c in cols:
        if c.shape[0] != n:
            raise ValueError(f"stratum column of length {c.shape[0]} for {n} records")
    key = cols[0] if len(cols) == 1 else np.array(["\x1f".join(t) for t in zip(*cols)], dtype=object)
    return np.unique(key, return_inverse=True)[1]


def reference_percentile(scores, ref_mask, strata: Optional[Sequence] = None) -> np.ndarray:
    """Mid-rank percentile of every score among the reference scores of its stratum.

    ``u_i = (#{j in R_s: x_j < x_i} + 0.5 #{j in R_s: x_j == x_i}) / |R_s|``
    with ``R_s`` the records of ``ref_mask`` in record i's stratum (the
    tuple of ``strata`` columns). A reference record is its own reference
    member (the mean of ``u`` over ``R_s`` is exactly 0.5). NaN where the
    stratum has no reference record or the score is not finite. The mean of
    ``u`` over a set of positives P in one stratum is AUROC(P vs R_s).
    """
    x = np.asarray(scores, dtype=np.float64)
    ref = np.asarray(ref_mask, dtype=bool)
    if x.shape != ref.shape:
        raise ValueError(f"scores {x.shape} and ref_mask {ref.shape} differ")
    codes = _strata_codes(strata, x.size)
    u = np.full(x.size, np.nan)
    finite = np.isfinite(x)
    for c in np.unique(codes):
        sel = (codes == c) & finite
        r = np.sort(x[sel & ref])
        if r.size == 0:
            continue
        q = x[sel]
        lo = np.searchsorted(r, q, side="left")
        hi = np.searchsorted(r, q, side="right")
        u[sel] = (lo + 0.5 * (hi - lo)) / r.size
    return u


def above(u, level: float = 0.95) -> np.ndarray:
    """``u > level`` as float 0/1, NaN where ``u`` is NaN (so :func:`src.eval.metrics.share` drops it)."""
    u = np.asarray(u, dtype=float)
    out = (u > level).astype(float)
    out[~np.isfinite(u)] = np.nan
    return out


# --------------------------------------------------------------------------
# Age adjustment of a score (R8 section 1.4)
# --------------------------------------------------------------------------

AGE_CLIP = (17.0, 100.0)


def _design(age, male) -> np.ndarray:
    a = (np.clip(np.asarray(age, dtype=float), *AGE_CLIP) - 50.0) / 10.0
    m = np.asarray(male, dtype=float)
    return np.column_stack([np.ones_like(a), a, a * a, m])


def fit_age_model(score, age, male) -> np.ndarray:
    """Least-squares coefficients of ``score ~ 1 + age + age^2 + male`` (age centred at 50 y, per decade)."""
    X = _design(age, male)
    y = np.asarray(score, dtype=float)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if ok.sum() < X.shape[1] + 1:
        raise ValueError("too few complete rows to fit the age model")
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    return coef


def age_residual(score, age, male, coef) -> np.ndarray:
    """``score`` minus the age/sex prediction of :func:`fit_age_model` (NaN where age or sex is missing)."""
    return np.asarray(score, dtype=float) - _design(age, male) @ np.asarray(coef, dtype=float)


def age_r2(score, age, male, coef) -> float:
    """Share of the variance of ``score`` explained by the fitted age/sex model on these records
    (``1 - SS_res / SS_tot``; complete rows only). Exploratory: not a registry metric."""
    y = np.asarray(score, dtype=float)
    r = age_residual(y, age, male, coef)
    ok = np.isfinite(y) & np.isfinite(r)
    if ok.sum() < 2:
        return float("nan")
    tot = y[ok] - y[ok].mean()
    return float(1.0 - np.sum(r[ok] ** 2) / np.sum(tot ** 2))


# --------------------------------------------------------------------------
# Patient-cluster bootstrap for (label, score) metrics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ClusterIndex:
    """Records grouped by cluster (patient), split by the cluster's label."""

    order: np.ndarray  # record indices sorted by cluster
    starts: np.ndarray  # start of each cluster in ``order``
    sizes: np.ndarray  # records per cluster
    pos_clusters: np.ndarray  # cluster ids whose records are positive
    neg_clusters: np.ndarray

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        """Record indices of one label-stratified cluster resample (clusters with replacement)."""
        pick = np.concatenate([rng.choice(self.pos_clusters, self.pos_clusters.size, replace=True),
                               rng.choice(self.neg_clusters, self.neg_clusters.size, replace=True)])
        lens = self.sizes[pick]
        ends = np.cumsum(lens)
        offsets = np.repeat(self.starts[pick] - (ends - lens), lens) + np.arange(int(ends[-1]))
        return self.order[offsets]


def cluster_index(labels, groups) -> ClusterIndex:
    """Index for :func:`cluster_bootstrap`. Every cluster must be homogeneous in label (asserted)."""
    y = np.asarray(labels, dtype=float)
    codes = np.unique(np.asarray(groups, dtype=object).astype(str), return_inverse=True)[1]
    sizes = np.bincount(codes)
    order = np.argsort(codes, kind="stable")
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    pos_sum = np.bincount(codes, weights=y)
    if not np.all((pos_sum == 0) | (pos_sum == sizes)):
        raise ValueError("a cluster holds both labels; the stratified cluster bootstrap needs homogeneous clusters")
    ids = np.arange(sizes.size)
    return ClusterIndex(order, starts, sizes, ids[pos_sum == sizes], ids[pos_sum == 0])


def cluster_bootstrap(
    fns: dict[str, Callable[[np.ndarray, np.ndarray], float]],
    labels,
    scores: dict[str, np.ndarray],
    groups,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], np.ndarray]]:
    """Point values and label-stratified patient-cluster bootstrap replicates of several metrics and models.

    ``fns`` maps a metric name to a ``(labels, scores) -> float`` function
    (from :mod:`src.eval.metrics`); ``scores`` maps a model name to its score
    vector (all aligned with ``labels`` and ``groups``). Every model is
    evaluated on the same resampled records in each replicate, so
    differences between models are paired. Returns ``(point, reps)`` keyed
    by ``(model, metric)``; ``reps`` arrays have ``n_bootstrap`` entries
    (NaN where a replicate raised ``ValueError``).
    """
    y = np.asarray(labels, dtype=float)
    idx = cluster_index(y, groups)
    point = {(m, f): float(fn(y, np.asarray(s, dtype=float))) for m, s in scores.items() for f, fn in fns.items()}
    reps = {k: np.full(int(n_bootstrap), np.nan) for k in point}
    rng = np.random.default_rng(seed)
    S = {m: np.asarray(s, dtype=float) for m, s in scores.items()}
    for b in range(int(n_bootstrap)):
        sel = idx.draw(rng)
        yb = y[sel]
        for m, s in S.items():
            sb = s[sel]
            for f, fn in fns.items():
                try:
                    reps[(m, f)][b] = float(fn(yb, sb))
                except ValueError:
                    pass
    return point, reps


def percentile_interval(reps, point: float, alpha: float = 0.05) -> tuple[float, float, Optional[str]]:
    """Percentile interval of bootstrap replicates, minimally extended to contain ``point`` (as
    :func:`src.eval.report.metric_with_ci` does), with a note when extended."""
    r = np.asarray(reps, dtype=float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan"), float("nan"), None
    lo, hi = (float(v) for v in np.percentile(r, [100 * alpha / 2, 100 * (1 - alpha / 2)]))
    note = None
    if not (lo <= point <= hi):
        note = f"percentile interval [{lo:.5f}, {hi:.5f}] did not contain the point; extended"
        lo, hi = min(lo, point), max(hi, point)
    return lo, hi, note


# --------------------------------------------------------------------------
# Identical tracings
# --------------------------------------------------------------------------


def row_digests(rows: np.ndarray) -> np.ndarray:
    """A content digest per row of a 2-D or 3-D float array (bytes of the row; equal rows, equal digests)."""
    import hashlib

    a = np.ascontiguousarray(rows)
    flat = a.reshape(a.shape[0], -1)
    return np.array([hashlib.blake2b(r.tobytes(), digest_size=16).hexdigest() for r in flat], dtype=object)


def duplicate_groups(digests, keys: Optional[Iterable] = None) -> pd.DataFrame:
    """Groups of rows with equal digest (size >= 2): ``group``, ``row`` (position), optional ``key``."""
    d = pd.Series(np.asarray(digests, dtype=object))
    sizes = d.map(d.value_counts())
    dup = d[sizes >= 2]
    out = pd.DataFrame({"row": dup.index.to_numpy(), "digest": dup.to_numpy()})
    out["group"] = pd.factorize(out["digest"])[0]
    if keys is not None:
        out["key"] = np.asarray(list(keys), dtype=object)[out["row"].to_numpy()]
    return out


__all__ = [
    "AGE_CLIP",
    "CHAGAS_LABEL_PROVENANCE",
    "ClusterIndex",
    "EXAM_CATEGORIES",
    "MAJORITY_CLASSES",
    "ORDER_PATTERNS",
    "POLICY_COLUMN",
    "POLICY_ORDER",
    "POLICY_SHORT",
    "PTBXL_AGE_CODE",
    "SIX_LABELS",
    "SOURCES",
    "SOURCE_TOKENS",
    "above",
    "age_decade",
    "age_r2",
    "age_residual",
    "clean_age",
    "cluster_bootstrap",
    "cluster_index",
    "conflict_order",
    "duplicate_groups",
    "duration_class",
    "exam_category",
    "exams_per_patient_class",
    "fit_age_model",
    "majority_class",
    "patient_table",
    "percentile_interval",
    "policy_counts",
    "policy_disagreement",
    "record_format",
    "reference_percentile",
    "row_digests",
    "transition_table",
    "within_patient_contrast",
]
