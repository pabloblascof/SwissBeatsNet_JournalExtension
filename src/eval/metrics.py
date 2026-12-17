"""S0.3 -- the frozen metric module. Every metric in this project comes from here.

Why this module exists at all, in one paragraph. The repository root holds two
copies of the organisers' helper code. ``helper_code.py`` is the official
``evaluation-2025`` implementation. ``helper_code_patched.py`` is a local
variant that the whole anchor imports, and its ``compute_auc`` was gutted to::

    def compute_auc(labels, outputs):
        import sklearn
        import sklearn.metrics
        auroc = 0
        auprc = 0
        return auroc, auprc

Every AUROC and AUPRC produced anywhere on this branch through the old path is
a hardcoded zero. The paper's premise sentence is "on ELSA-Brasil our AUROC is
0.525 -- chance", so an unnoticed zero here would propagate straight into the
central claim. This module therefore imports the **official** file and never
the patched one, and :func:`assert_metric_provenance` fails loudly if that ever
changes.

The Challenge score itself is fine in both files. The only other difference is
``np.argsort(..., stable=True)`` versus ``kind='stable'``, a numpy<2 compat
change that is functionally identical -- ``tests/test_metrics.py`` asserts the
two agree numerically rather than taking that on trust (project rule 7).

Nothing here reimplements the Challenge metric from the formula.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_HELPER = REPO_ROOT / "helper_code.py"
PATCHED_HELPER = REPO_ROOT / "helper_code_patched.py"

#: The Challenge operating point: the top 5% of ranked records.
FRACTION_CAPACITY = 0.05

#: Default bootstrap resamples. project rule 5 requires 1000x on every
#: reported number.
N_BOOTSTRAP = 1000


def _load_isolated(path: Path, name: str):
    """Import a module from a path without polluting ``sys.modules`` globally.

    The two helper files define the same symbols. Importing either by plain
    name would let whichever landed first win for the rest of the process --
    exactly the failure this module exists to prevent.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_official = _load_isolated(OFFICIAL_HELPER, "_sbn_official_helper")


def assert_metric_provenance() -> None:
    """Fail if this module is not sitting on the official implementation.

    Called at import time. The check is cheap and the failure it prevents --
    silently reporting zeros as AUROC -- is not recoverable once it reaches a
    table.
    """
    auroc, auprc = _official.compute_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    if not (auroc == 1.0 and auprc == 1.0):
        raise RuntimeError(
            f"{OFFICIAL_HELPER} does not compute AUC correctly "
            f"(got auroc={auroc}, auprc={auprc} on a perfectly separable "
            "vector). src/eval/metrics.py must import the official "
            "evaluation-2025 helper, never helper_code_patched.py."
        )


assert_metric_provenance()


# --------------------------------------------------------------------------
# Point metrics. All thin wrappers -- the arithmetic lives in the official file.
# --------------------------------------------------------------------------


def challenge_score(
    labels: Sequence[float],
    outputs: Sequence[float],
    *,
    fraction_capacity: float = FRACTION_CAPACITY,
    num_permutations: int = 10**4,
    seed: int | None = 12345,
) -> float:
    """The Challenge metric: TPR among the top ``fraction_capacity`` of records.

    Delegates to the organisers' ``compute_challenge_score``, which averages
    over ``num_permutations`` shuffles so that tied scores get their expected
    contribution rather than an ordering artefact.
    """
    return float(
        _official.compute_challenge_score(
            labels,
            outputs,
            fraction_capacity=fraction_capacity,
            num_permutations=num_permutations,
            seed=seed,
        )
    )


#: PLAN.md calls this TPR@5%. It is the same quantity as `challenge_score`.
tpr_at_5 = challenge_score


def auroc(labels: Sequence[float], outputs: Sequence[float]) -> float:
    return float(_official.compute_auc(labels, outputs)[0])


def auprc(labels: Sequence[float], outputs: Sequence[float]) -> float:
    return float(_official.compute_auc(labels, outputs)[1])


def weighted_auroc(labels: Sequence[float], outputs: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """AUROC with non-negative record weights: the weighted Mann-Whitney statistic, ties counted one half.

    With unit weights it equals :func:`auroc` (the organisers' ``compute_auc``; ``tests/test_metrics_matched.py``
    asserts it, ties included). With integer weights it equals :func:`auroc` on the records repeated that many
    times, which is what a cluster-bootstrap replicate is: a patient drawn twice carries weight 2 on each of its
    records. It exists so that such a replicate needs no copy of the frame. Raises ``ValueError`` when either class
    has zero total weight, as :func:`auroc` does on a single-class frame.
    """
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(outputs, dtype=np.float64)
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64)
    if not (y.shape == s.shape == w.shape):
        raise ValueError(f"shape mismatch: {y.shape} / {s.shape} / {w.shape}")
    if (w < 0).any():
        raise ValueError("weights must be non-negative")
    levels, inv = np.unique(s, return_inverse=True)
    pos, neg = y == 1.0, y == 0.0
    wp = np.bincount(inv[pos], weights=w[pos], minlength=levels.size)
    wn = np.bincount(inv[neg], weights=w[neg], minlength=levels.size)
    tp, tn = float(wp.sum()), float(wn.sum())
    if tp <= 0 or tn <= 0:
        raise ValueError("weighted_auroc needs positive total weight in both classes")
    below = np.cumsum(wn) - wn  # negative weight strictly below each score level
    return float(np.sum(wp * (below + 0.5 * wn)) / (tp * tn))


def delta_auroc(
    labels_a: Sequence[float], outputs_a: Sequence[float], labels_b: Sequence[float], outputs_b: Sequence[float]
) -> float:
    """``auroc(a) - auroc(b)``: the AUROC counterpart of a P2 gap (abnormal frame minus near-normal frame)."""
    return auroc(labels_a, outputs_a) - auroc(labels_b, outputs_b)


def accuracy(labels: Sequence[float], outputs: Sequence[float]) -> float:
    """Accuracy on **binary** predictions.

    S0.5: at ~2% prevalence under a ranking metric this is close to
    uninformative, and the anchor's inference path writes a raw logit into the
    'probability' column, so a 0.5 cut-off on it means 'logit > 0'. Do not put
    this in a table without reading S0.5 first.
    """
    return float(_official.compute_accuracy(labels, outputs))


def f_measure(labels: Sequence[float], outputs: Sequence[float]) -> float:
    """F1 on binary predictions. Same caveat as :func:`accuracy`."""
    return float(_official.compute_f_measure(labels, outputs))


def delta_tpr_at_5(
    labels: Sequence[float],
    clean_outputs: Sequence[float],
    corrupted_outputs: Sequence[float],
    **kw,
) -> float:
    """P1's headline quantity: TPR(clean) - TPR(corrupted). Positive = degraded."""
    return challenge_score(labels, clean_outputs, **kw) - challenge_score(
        labels, corrupted_outputs, **kw
    )


def expected_calibration_error(
    labels: Sequence[float], probabilities: Sequence[float], n_bins: int = 10
) -> float:
    """ECE with equal-width bins.

    Takes *probabilities*. The anchor emits logits in its probability column
    (S0.5), so pass those through a sigmoid first or the result is meaningless.
    """
    labels = np.asarray(labels, dtype=np.float64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.min() < 0.0 or probs.max() > 1.0:
        raise ValueError(
            "expected_calibration_error needs probabilities in [0, 1]; got "
            f"[{probs.min():.3f}, {probs.max():.3f}]. If these are logits, "
            "apply a sigmoid first -- see S0.5."
        )

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (probs > lo) & (probs <= hi) if lo > 0 else (probs >= lo) & (probs <= hi)
        if not in_bin.any():
            continue
        ece += in_bin.mean() * abs(labels[in_bin].mean() - probs[in_bin].mean())
    return float(ece)


def brier_score(labels: Sequence[float], probabilities: Sequence[float]) -> float:
    """Mean squared difference between predicted probability and outcome (Brier 1950).

    Takes *probabilities*, like :func:`expected_calibration_error`; the heads
    emit logits (S0.5, D-010), so apply a sigmoid first.
    """
    labels = np.asarray(labels, dtype=np.float64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if labels.shape != probs.shape:
        raise ValueError(f"shape mismatch: {labels.shape} vs {probs.shape}")
    if probs.size == 0:
        return float("nan")
    if probs.min() < 0.0 or probs.max() > 1.0:
        raise ValueError(
            "brier_score needs probabilities in [0, 1]; got "
            f"[{probs.min():.3f}, {probs.max():.3f}]. If these are logits, "
            "apply a sigmoid first -- see S0.5."
        )
    return float(np.mean((probs - labels) ** 2))


def flagged_count(n: int, fraction: float = FRACTION_CAPACITY) -> int:
    """How many of ``n`` ranked records the operating point flags.

    The official ``compute_challenge_score`` sizes its flagged set as
    ``capacity = int(fraction_capacity * num_instances)``: a floor, never a
    round or a ceiling. Every metric defined "at the top 5%" uses this count,
    so that it describes the organisers' flagged set (S6.6).
    ``tests/test_metrics_utility.py`` reads the count back out of the official
    scorer.
    """
    return int(fraction * int(n))


def ties_matter(labels: Sequence[float], outputs: Sequence[float], fraction: float = FRACTION_CAPACITY) -> bool:
    """Whether the positives in the official flagged set depend on how ties are broken.

    ``compute_challenge_score`` flags the top :func:`flagged_count` records
    of each random permutation. That set's positive count is the same in
    every permutation unless a tie at the cut (the k-th largest output)
    straddles it *and* mixes the classes. A NaN output also counts, because
    its place in the order is the official scorer's business.
    """
    labels = np.asarray(labels, dtype=np.float64)
    outputs = np.asarray(outputs, dtype=np.float64)
    n = len(outputs)
    k = flagged_count(n, fraction)
    if k <= 0 or k >= n:
        return False
    if np.isnan(outputs).any():
        return True
    cut = np.partition(outputs, n - k)[n - k]  # the k-th largest output
    at_cut = outputs == cut
    if int(np.count_nonzero(outputs > cut)) + int(np.count_nonzero(at_cut)) <= k:
        return False  # every tied record is inside the flagged set
    tied = labels[at_cut]
    return bool(tied.min() != tied.max())


def challenge_score_fast(
    labels: Sequence[float],
    outputs: Sequence[float],
    *,
    fraction_capacity: float = FRACTION_CAPACITY,
    num_permutations: int = 10**4,
    seed: int | None = 12345,
) -> float:
    """The organisers' score, running its ``num_permutations`` only when ties can change it.

    When :func:`ties_matter` is false, every permutation of the official
    loop flags the same positives, so its mean over ``num_permutations`` is
    the value of one permutation, bit for bit. This calls
    :func:`challenge_score` with one permutation in that case and with
    ``num_permutations`` otherwise. The number is always the official
    scorer's, never a reimplementation (project rule 7);
    ``tests/test_metrics_utility.py`` asserts equality on untied, one-class
    tied and mixed tied vectors. A bootstrap at 16 permutations on continuous
    logits then costs one official permutation per replicate, not 16.
    """
    n_perm = num_permutations if ties_matter(labels, outputs, fraction_capacity) else 1
    return challenge_score(labels, outputs, fraction_capacity=fraction_capacity, num_permutations=n_perm, seed=seed)


def prevalence_in_top_k(
    labels: Sequence[float],
    outputs: Sequence[float],
    fraction: float = FRACTION_CAPACITY,
    *,
    num_permutations: int = 10**4,
    seed: int | None = 12345,
) -> float:
    """Fraction of the flagged set (the top ``fraction`` of ranked records) that is positive.

    The clinically legible half of TPR@5%: precision at the operating point.
    The flagged set is the official scorer's (:func:`flagged_count` records).
    When ties cannot matter (:func:`ties_matter`), its positive count is
    counted directly. When they can, the organisers' scorer breaks the tie
    at random and averages over permutations, so the expected positive count
    is taken from it: ``challenge_score(...) * n_pos`` with the same
    ``num_permutations`` and ``seed``. Either way
    ``prevalence_in_top_k * flagged_count == tpr_at_5 * n_pos`` (S6.6).
    ``num_permutations`` and ``seed`` matter only in the tied case.
    """
    labels = np.asarray(labels, dtype=np.float64)
    outputs = np.asarray(outputs, dtype=np.float64)
    if labels.shape != outputs.shape:
        raise ValueError(f"shape mismatch: {labels.shape} vs {outputs.shape}")
    k = flagged_count(len(labels), fraction)
    if k == 0:
        return float("nan")
    if ties_matter(labels, outputs, fraction):
        tpr = challenge_score(labels, outputs, fraction_capacity=fraction,
                              num_permutations=num_permutations, seed=seed)
        return float(tpr * float(labels.sum()) / k)
    top = np.argpartition(-outputs, k - 1)[:k]  # the k largest; a tie at the cut is one class
    return float(labels[top].mean())


def nnt_from_prevalence(prevalence: float) -> float:
    """``1 / prevalence``, and ``inf`` when the flagged set holds no positive."""
    return float("inf") if prevalence == 0 else float(1.0 / prevalence)


def number_needed_to_test(
    labels: Sequence[float],
    outputs: Sequence[float],
    fraction: float = FRACTION_CAPACITY,
    *,
    num_permutations: int = 10**4,
    seed: int | None = 12345,
) -> float:
    """Confirmatory tests spent per true case found at the operating point.

    S6.6 asks for TPR@5% translated into "tests spent per case found". This is
    that number: 1 / precision@k, with precision from
    :func:`prevalence_in_top_k` (the official flagged set).
    """
    return nnt_from_prevalence(
        prevalence_in_top_k(labels, outputs, fraction, num_permutations=num_permutations, seed=seed)
    )



def balanced_accuracy(labels: Sequence, predictions: Sequence) -> float:
    """Mean per-class recall over the classes present in ``labels``.

    P4's probe metric (S1.5). Classes are whatever ``labels`` contains --
    cohort names, sampling-rate buckets -- so this is deliberately not binary.
    Chance level for a probe is 1/n_classes regardless of class imbalance,
    which is why P4 uses this rather than plain accuracy.
    """
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.shape != predictions.shape:
        raise ValueError(f"shape mismatch: {labels.shape} vs {predictions.shape}")
    if labels.size == 0:
        return float("nan")
    recalls = []
    for c in np.unique(labels):
        mask = labels == c
        recalls.append(float((predictions[mask] == c).mean()))
    return float(np.mean(recalls))


# --------------------------------------------------------------------------
# Descriptive statistics (S9). One-sample summaries of a column -- age, record
# duration, a label indicator -- for the data, shift and bias analyses. They
# are here, and not in an analysis script, because every number that reaches
# the registry is computed by this module (project rules: "metric comes from
# src/eval/metrics.py and nowhere else").
#
# Missing-value policy, shared by all of them: NaN, None and pandas NA are
# *dropped*, never imputed. The caller reports how many were missing (``count``
# of the column against its length) when that matters; a mean age silently
# computed over 60% of the records is the failure this policy makes visible.
# --------------------------------------------------------------------------


def _is_boolean(values) -> bool:
    """True for a numpy ``bool`` array, a pandas ``bool``/``boolean`` column, or
    an object array whose non-missing entries are all booleans."""
    dtype = getattr(values, "dtype", None)
    if dtype is not None:
        if str(dtype) in ("bool", "boolean"):
            return True
        if str(dtype) != "object":
            return False
    arr = np.ravel(np.asarray(values, dtype=object))
    seen = False
    for v in arr:
        if _is_missing(v):
            continue
        if not isinstance(v, (bool, np.bool_)):
            return False
        seen = True
    return seen


def _is_missing(v) -> bool:
    """None, a float NaN, or a pandas missing scalar (``NA``, ``NaT``) -- by type, without importing pandas."""
    if v is None:
        return True
    if isinstance(v, (float, np.floating)):
        return bool(v != v)
    return type(v).__name__ in ("NAType", "NaTType")


def _as_float(values) -> np.ndarray:
    """1-D float64 view of ``values`` with every missing entry as NaN.

    Accepts lists, numpy arrays and pandas columns (including the nullable
    ``boolean`` / ``Int64`` / ``Float64`` dtypes). Booleans become 0/1.
    Non-numeric entries (strings) raise :class:`ValueError`: compare first,
    e.g. ``share(df.sex == "Female")``.
    """
    if hasattr(values, "to_numpy"):
        try:
            arr = values.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError):
            arr = np.asarray(values.to_numpy(), dtype=object)
    else:
        arr = np.asarray(values)
    arr = np.ravel(arr)
    if arr.dtype.kind in "biuf":
        return arr.astype(np.float64, copy=False)
    out = np.empty(arr.shape, dtype=np.float64)
    for i, v in enumerate(arr):
        if v is None:
            out[i] = np.nan
            continue
        try:
            out[i] = float(v)
        except TypeError:  # pandas NA / NaT
            out[i] = np.nan
        except ValueError as exc:
            raise ValueError(
                f"descriptive statistics need numeric or boolean values; got {v!r}. "
                "Compare first, e.g. share(df.sex == 'Female')."
            ) from exc
    return out


def _present(values) -> np.ndarray:
    """The non-missing entries of ``values`` as float64."""
    arr = _as_float(values)
    return arr[~np.isnan(arr)]


def count(values) -> int:
    """Number of non-missing entries (of any type: ids, strings, numbers); for a
    **boolean** input, the number of True entries.

    So ``count(df.age)`` is the number of records with a recorded age and
    ``count(df.label == 1)`` the number of positives; for a boolean mask with
    no missing entry, ``count(mask) == share(mask) * len(mask)``. An
    integer 0/1 column is *not* boolean: ``count(df.label)`` counts labelled
    records, ``count(df.label == 1)`` counts positives. That distinction is
    deliberate; ``tests/test_metrics_descriptive.py`` pins it.
    """
    if _is_boolean(values):
        return int(np.count_nonzero(_present(values)))
    if hasattr(values, "to_numpy"):
        arr = np.ravel(values.to_numpy())
    else:
        arr = np.ravel(np.asarray(values))
    if arr.dtype.kind in "biuf":
        return int(np.count_nonzero(~np.isnan(arr.astype(np.float64, copy=False))))
    return int(sum(1 for v in arr if not _is_missing(v)))


def share(values) -> float:
    """Fraction of True among the non-missing entries (NaN when there are none).

    Takes a boolean column or a numeric 0/1 column; anything else raises,
    because the share of a non-indicator is not a proportion.
    """
    present = _present(values)
    if present.size == 0:
        return float("nan")
    if not np.isin(present, (0.0, 1.0)).all():
        raise ValueError("share() needs a boolean or 0/1 indicator; compare first, e.g. share(df.age >= 60)")
    return float(present.mean())


def mean(values) -> float:
    """Arithmetic mean of the non-missing entries (NaN when there are none)."""
    present = _present(values)
    return float(present.mean()) if present.size else float("nan")


def sd(values, ddof: int = 1) -> float:
    """Standard deviation of the non-missing entries; sample SD (``ddof=1``) by default.

    NaN when fewer than ``ddof + 1`` entries are present.
    """
    present = _present(values)
    if present.size <= ddof:
        return float("nan")
    return float(present.std(ddof=ddof))


def median(values) -> float:
    """Median of the non-missing entries (NaN when there are none)."""
    present = _present(values)
    return float(np.median(present)) if present.size else float("nan")


def quantile(values, q: float) -> float:
    """The ``q``-quantile (0 <= q <= 1) of the non-missing entries, linear interpolation.

    numpy's default ("linear", Hyndman & Fan type 7), so ``quantile(x, 0.5)
    == median(x)``. NaN when no entry is present.
    """
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile needs 0 <= q <= 1, got {q}")
    present = _present(values)
    return float(np.quantile(present, q)) if present.size else float("nan")


_QUANTILE_NAME = re.compile(r"^q(\d+(?:\.\d+)?)$")


def quantile_metric_name(q: float) -> str:
    """Registry ``metric`` name of the ``q``-quantile: ``q25``, ``q2.5``, ``q97.5``.

    The percentage, written with ``%g`` (no padding, no trailing zeros).
    :func:`descriptive_metric` parses it back.
    """
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile needs 0 <= q <= 1, got {q}")
    return f"q{round(100.0 * q, 6):g}"


#: The one-sample descriptive statistics by registry ``metric`` name. Quantiles
#: are named ``q<percent>`` (:func:`quantile_metric_name`) and resolved by
#: :func:`descriptive_metric`.
DESCRIPTIVE: dict[str, Callable] = {
    "count": count,
    "share": share,
    "mean": mean,
    "sd": sd,
    "median": median,
}


def descriptive_metric(name: str) -> Callable:
    """The statistic behind a descriptive registry ``metric`` name.

    ``count``, ``share``, ``mean``, ``sd``, ``median``, or ``q<percent>``
    (``q25`` -> ``quantile(values, 0.25)``). Raises :class:`KeyError` for
    anything else.
    """
    if name in DESCRIPTIVE:
        return DESCRIPTIVE[name]
    m = _QUANTILE_NAME.match(name)
    if m:
        pct = float(m.group(1))
        if 0.0 <= pct <= 100.0:
            q = pct / 100.0

            def _q(values, _q=q):
                return quantile(values, _q)

            _q.__name__ = name
            return _q
    raise KeyError(f"{name!r} is not a descriptive metric; known: {sorted(DESCRIPTIVE)} and q<percent>")


def is_descriptive_metric(name: str) -> bool:
    try:
        descriptive_metric(name)
    except KeyError:
        return False
    return True


# --------------------------------------------------------------------------
# Rank agreement (S9.warrant, D-023). Two equal-length arrays -- one value per
# configuration under two conditions, e.g. clean and shifted TPR@5% -- and how
# far their orderings agree. Ties get average ranks (Spearman) and the tau-b
# correction (Kendall), both through scipy.stats. A side with a single distinct
# value has no ordering, so the coefficient is NaN, never 0. Values are ranked
# as given: equal quantities that differ only by floating-point summation noise
# are *not* ties, so a caller ranking means of rows rounds them first and says so.
# --------------------------------------------------------------------------


def _rank_pairs(x, y) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"unpaired inputs: {x.shape} vs {y.shape}")
    if np.isnan(x).any() or np.isnan(y).any():
        raise ValueError("rank correlation needs complete pairs; drop the missing ones first and say so")
    return x, y


def _no_ordering(x: np.ndarray, y: np.ndarray) -> bool:
    return x.size < 2 or bool(np.all(x == x[0])) or bool(np.all(y == y[0]))


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rank correlation rho of the pairs ``(x[i], y[i])``.

    The Pearson correlation of the ranks, tied values sharing the mean of their
    ranks (:func:`scipy.stats.spearmanr`). NaN with fewer than two pairs or when
    either side is constant.
    """
    x, y = _rank_pairs(x, y)
    if _no_ordering(x, y):
        return float("nan")
    from scipy import stats

    return float(stats.spearmanr(x, y).statistic)


def kendall(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b of the pairs ``(x[i], y[i])``.

    (concordant - discordant) / sqrt((n0 - ties_x) (n0 - ties_y)) over the
    n0 = n(n-1)/2 pairs of entries, ties counted within each side
    (:func:`scipy.stats.kendalltau`, variant ``"b"``). NaN with fewer than two
    pairs or when either side is constant.
    """
    x, y = _rank_pairs(x, y)
    if _no_ordering(x, y):
        return float("nan")
    from scipy import stats

    return float(stats.kendalltau(x, y, variant="b").statistic)


#: Rank-agreement statistics by registry ``metric`` name.
RANK_CORRELATIONS: dict[str, Callable] = {"spearman": spearman, "kendall": kendall}


# --------------------------------------------------------------------------
# Uncertainty and comparison
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    """A point estimate with a bootstrap interval."""

    value: float
    ci_low: float
    ci_high: float
    n_bootstrap: int

    def as_registry_fields(self) -> dict[str, float]:
        return {"value": self.value, "ci_low": self.ci_low, "ci_high": self.ci_high}


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    labels: Sequence[float],
    outputs: Sequence[float],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    alpha: float = 0.05,
    seed: int = 0,
    stratified: bool = True,
) -> Interval:
    """Percentile bootstrap CI for ``metric``.

    Resampling is **stratified by label** by default. At ~2% prevalence an
    unstratified resample regularly draws a replicate with a different positive
    count -- or none at all -- which widens the interval for a reason that has
    nothing to do with the model.
    """
    labels = np.asarray(labels, dtype=np.float64)
    outputs = np.asarray(outputs, dtype=np.float64)
    if labels.shape != outputs.shape:
        raise ValueError(f"shape mismatch: {labels.shape} vs {outputs.shape}")

    point = float(metric(labels, outputs))
    rng = np.random.default_rng(seed)

    if stratified:
        pos_idx = np.flatnonzero(labels == 1)
        neg_idx = np.flatnonzero(labels == 0)
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            stratified = False

    replicates = np.empty(n_bootstrap, dtype=np.float64)
    n = len(labels)
    for b in range(n_bootstrap):
        if stratified:
            idx = np.concatenate(
                [
                    rng.choice(pos_idx, size=len(pos_idx), replace=True),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True),
                ]
            )
        else:
            idx = rng.integers(0, n, size=n)
        try:
            replicates[b] = metric(labels[idx], outputs[idx])
        except ValueError:
            # e.g. AUROC on a replicate that ended up single-class
            replicates[b] = np.nan

    finite = replicates[np.isfinite(replicates)]
    if finite.size == 0:
        return Interval(point, float("nan"), float("nan"), n_bootstrap)

    lo, hi = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Interval(point, float(lo), float(hi), n_bootstrap)


def bootstrap_stat(
    stat: Callable[[np.ndarray], float],
    values,
    *,
    groups=None,
    n_bootstrap: int = N_BOOTSTRAP,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap CI for a one-sample statistic (:data:`DESCRIPTIVE`, a quantile, ...).

    ``stat`` takes a float array (booleans arrive as 0/1, so :func:`share`
    works; :func:`count` of a boolean column does not and is never
    bootstrapped -- a census count has no sampling interval). Missing
    entries are dropped first, together with their ``groups`` entries.

    ``groups`` (optional, aligned with ``values``) switches to a **cluster**
    bootstrap: whole groups are resampled with replacement, which is the
    right unit when one patient contributes several records (CODE-15%,
    D-052 item (c): record-level intervals are too narrow). Without it,
    records are resampled. The point estimate is ``stat`` on the full
    sample; replicates use ``np.random.default_rng(seed)``.
    """
    arr = _as_float(values)
    keep = ~np.isnan(arr)
    arr = arr[keep]
    point = float(stat(arr)) if arr.size else float("nan")
    if arr.size == 0 or n_bootstrap <= 0:
        return Interval(point, float("nan"), float("nan"), int(n_bootstrap))
    rng = np.random.default_rng(seed)
    reps = np.empty(int(n_bootstrap), dtype=np.float64)
    if groups is None:
        n = arr.size
        for b in range(int(n_bootstrap)):
            reps[b] = stat(arr[rng.integers(0, n, n)])
    else:
        g = np.ravel(np.asarray(groups, dtype=object))
        if g.shape[0] != keep.shape[0]:
            raise ValueError(f"groups has {g.shape[0]} entries for {keep.shape[0]} values")
        codes = np.unique(g[keep].astype(str), return_inverse=True)[1]
        sizes = np.bincount(codes)
        n_groups = sizes.size
        if stat is mean or stat is share:
            # Exact shortcut for a mean (a share is the mean of an indicator): the
            # replicate is sum_g w_g S_g / sum_g w_g n_g with w_g the number of times
            # group g was drawn -- the same draws as the general path, O(groups).
            if stat is share and not np.isin(arr, (0.0, 1.0)).all():
                raise ValueError("share() needs a boolean or 0/1 indicator")
            sums = np.bincount(codes, weights=arr)
            for b in range(int(n_bootstrap)):
                w = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
                # elementwise sums, not ``w @ sums``: a BLAS dot would fan out over every core
                reps[b] = float(np.sum(w * sums)) / float(np.sum(w * sizes))
        else:
            order = np.argsort(codes, kind="stable")
            starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
            for b in range(int(n_bootstrap)):
                pick = rng.integers(0, n_groups, n_groups)
                lens = sizes[pick]
                ends = np.cumsum(lens)
                offsets = np.repeat(starts[pick] - (ends - lens), lens) + np.arange(int(ends[-1]))
                reps[b] = stat(arr[order[offsets]])
    finite = reps[np.isfinite(reps)]
    if finite.size == 0:
        return Interval(point, float("nan"), float("nan"), int(n_bootstrap))
    lo, hi = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Interval(point, float(lo), float(hi), int(n_bootstrap))


def worst_group(
    labels: Sequence[float],
    outputs: Sequence[float],
    groups: Sequence,
    metric: Callable[[np.ndarray, np.ndarray], float] = challenge_score,
    *,
    min_positives: int = 5,
) -> tuple[float, object, dict]:
    """P5: the worst per-group score, the group it belongs to, and every group.

    Groups with fewer than ``min_positives`` positives are excluded rather than
    silently reported: at 2% prevalence a group with one positive produces a
    score of 0 or 1 and would dominate a worst-case selection for no reason.
    Selection is on worst case (rule 6), so this must not be noise-driven.
    """
    labels = np.asarray(labels, dtype=np.float64)
    outputs = np.asarray(outputs, dtype=np.float64)
    groups = np.asarray(groups)

    per_group: dict = {}
    for g in np.unique(groups):
        mask = groups == g
        if int(labels[mask].sum()) < min_positives:
            continue
        per_group[g.item() if hasattr(g, "item") else g] = float(
            metric(labels[mask], outputs[mask])
        )

    if not per_group:
        return float("nan"), None, {}

    worst_g = min(per_group, key=per_group.__getitem__)
    return per_group[worst_g], worst_g, per_group


def fold_clustered_interval(
    per_fold: dict | Sequence[float],
    *,
    alpha: float = 0.05,
    test_train_ratio: float | None = None,
) -> dict[str, float | int | None]:
    """Mean over cross-validation folds with a t interval on ``n_folds - 1`` degrees of freedom.

    ``per_fold`` holds one value per reporting fold (already averaged over head seeds), as a dict
    ``{fold: value}`` or a sequence. Returns ``mean``, ``se`` (sample sd / sqrt(n)), ``ci_low`` / ``ci_high`` (the
    plain fold-clustered interval, as ``scripts/experiments/s4c_readout.clustered`` computes it) and, when
    ``test_train_ratio`` (n_test / n_train; 1/4 for five folds) is given, ``nb_ci_low`` / ``nb_ci_high``: the
    Nadeau-Bengio (2003) corrected resampled-t interval, whose variance is ``(1/n + test_train_ratio) * s^2``
    instead of ``s^2 / n``, because overlapping training pools make fold values positively correlated and the plain
    interval anti-conservative. Interval fields are ``None`` with fewer than two folds.
    """
    from scipy import stats

    v = np.asarray(list(per_fold.values()) if isinstance(per_fold, dict) else list(per_fold), dtype=np.float64)
    v = v[np.isfinite(v)]
    n = int(v.size)
    out: dict[str, float | int | None] = dict(n_folds=n, mean=float(v.mean()) if n else float("nan"), se=None,
                                              ci_low=None, ci_high=None, nb_ci_low=None, nb_ci_high=None)
    if n < 2:
        return out
    sd_ = float(v.std(ddof=1))
    q = float(stats.t.ppf(1 - alpha / 2, n - 1))
    se = sd_ / np.sqrt(n)
    out.update(se=float(se), ci_low=float(v.mean() - q * se), ci_high=float(v.mean() + q * se))
    if test_train_ratio is not None:
        se_nb = sd_ * np.sqrt(1.0 / n + float(test_train_ratio))
        out.update(nb_ci_low=float(v.mean() - q * se_nb), nb_ci_high=float(v.mean() + q * se_nb))
    return out


def paired_difference(
    a: Sequence[float], b: Sequence[float], *, n_bootstrap: int = N_BOOTSTRAP, seed: int = 0
) -> Interval:
    """Bootstrap CI on the mean paired difference ``a - b``.

    Inputs are per-(fold, seed) scores for two configurations, paired in the
    same order. A CI excluding zero is the project's evidence standard for a
    difference; no p-value is produced, because S6.7 runs a whole ablation grid
    and a bare p-value there invites a multiple-comparison objection.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"unpaired inputs: {a.shape} vs {b.shape}")

    diff = a - b
    rng = np.random.default_rng(seed)
    means = np.array(
        [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_bootstrap)]
    )
    lo, hi = np.percentile(means, [2.5, 97.5])
    return Interval(float(diff.mean()), float(lo), float(hi), n_bootstrap)


__all__ = [
    "DESCRIPTIVE",
    "Interval",
    "RANK_CORRELATIONS",
    "accuracy",
    "assert_metric_provenance",
    "auprc",
    "auroc",
    "balanced_accuracy",
    "bootstrap_ci",
    "bootstrap_stat",
    "brier_score",
    "challenge_score",
    "challenge_score_fast",
    "count",
    "delta_auroc",
    "delta_tpr_at_5",
    "descriptive_metric",
    "expected_calibration_error",
    "f_measure",
    "flagged_count",
    "fold_clustered_interval",
    "is_descriptive_metric",
    "kendall",
    "mean",
    "median",
    "nnt_from_prevalence",
    "number_needed_to_test",
    "paired_difference",
    "prevalence_in_top_k",
    "quantile",
    "quantile_metric_name",
    "sd",
    "share",
    "spearman",
    "ties_matter",
    "tpr_at_5",
    "weighted_auroc",
    "worst_group",
]
