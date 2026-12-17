"""P4 -- shortcut / provenance probes on frozen features (PLAN.md S1.5).

**This metric goes down.** A linear probe is fitted on the frozen encoder
features to predict things a Chagas detector should not need: which corpus
a record came from, its sampling rate, its duration. Balanced accuracy far
above chance means the representation carries acquisition provenance, which
project constraint 3 shows is label-informative in the training corpora and
useless (or harmful) on a screening population.

Confounding, stated up front. In the held corpora *source*, *fs* and
*duration* are not independent targets: CODE-15% and SaMi-Trop are 400 Hz at
7.3/10.2 s, PTB-XL is 500 Hz at 10 s, and PTB-XL is the entire negative
class. The ``fs`` probe is therefore ``PTB-XL vs. the rest`` by construction,
and the ``duration`` probe partly so. The three probes are reported side by
side because they fail differently under intervention (harmonising the rate
removes the fs cue but not the source cue), not because they are independent
measurements.

Protocol
--------
* Input: the **mean over the 12 leads** of the per-lead CLS features,
  ``[N, 768]``. Per-lead concatenation (9216-d) is avoided: it multiplies the
  probe's capacity by twelve and would let the probe find provenance in lead
  placement conventions rather than in the representation.
* Fit on rows of the training pool (``train_mask``: every outer fold but the
  reporting one -- the "inner-fold rows"), subsampled to ``max_train`` rows
  for tractability; evaluate on the reporting fold (``test_mask``). Nothing
  that selects reads the reporting fold.
* ``LogisticRegression(max_iter=2000, class_weight="balanced")`` on
  standardised features.
* Two chance floors on the same test rows so that "goes down" has a
  reference: *majority* (predict the largest training class; balanced
  accuracy ``1/K`` for K test classes) and *label-shuffled* (the fitted
  probe scored against permuted test labels).
* Interval: 1000x bootstrap over test rows, stratified by class.

Balanced accuracy (mean per-class recall) is computed here in numpy because
``src/eval/metrics.py`` does not carry it and that module is frozen; it is a
confusion-matrix ratio, not a ranking metric, so nothing about tie handling
or the official scorer applies. The Chagas label never enters this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from src.eval import metrics as M
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.eval.report import ScalarResult

EVAL_NAME = {"source": "P4_probe_source", "fs": "P4_probe_fs", "duration": "P4_probe_duration"}


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def target_source(df: pd.DataFrame) -> np.ndarray:
    return df["source"].astype(str).to_numpy()


def target_fs(df: pd.DataFrame) -> np.ndarray:
    """Sampling-rate bucket: the header ``fs`` as a string (``"400"``, ``"500"``)."""
    return df["fs"].to_numpy().astype(int).astype(str)


def target_duration(df: pd.DataFrame) -> np.ndarray:
    """``<8s``, ``8-10s``, ``>=10s`` -- separates CODE/SaMi 7.3 s from the 10 s tail."""
    d = df["duration_s"].to_numpy(dtype=np.float64)
    out = np.where(d < 8.0, "<8s", np.where(d < 10.0, "8-10s", ">=10s"))
    return out.astype(str)


TARGETS: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    "source": target_source,
    "fs": target_fs,
    "duration": target_duration,
}


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def lead_mean_features(features, rows: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """``[N,12,768]`` memmap -> ``[len(rows), 768]`` mean over leads, read in chunks.

    ``rows`` are cache row indices; the output keeps their order.
    """
    rows = np.asarray(rows, dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    out = np.empty((len(rows), int(features.shape[2])), dtype=np.float32)
    for start in range(0, len(sorted_rows), chunk):
        idx = sorted_rows[start:start + chunk]
        block = np.asarray(features[idx], dtype=np.float32)
        out[order[start:start + chunk]] = block.mean(axis=1)
    return out


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean of per-class recall; delegates to the frozen metric module (rule 7)."""
    return M.balanced_accuracy(y_true, y_pred)


def _bootstrap_bacc(y_true, y_pred, *, n_bootstrap: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    classes = np.unique(y_true)
    per_class = [np.flatnonzero(y_true == c) for c in classes]
    reps = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in per_class])
        reps[b] = balanced_accuracy(y_true[idx], y_pred[idx])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------


@dataclass
class ProbeResult:
    target: str
    balanced_accuracy: float
    ci_low: float
    ci_high: float
    chance_majority: float
    chance_shuffled: float
    n_train: int
    n_test: int
    classes_train: list
    classes_test: list

    def as_scalar(self) -> ScalarResult:
        return ScalarResult(
            metric="balanced_accuracy", value=self.balanced_accuracy,
            ci_low=self.ci_low, ci_high=self.ci_high, n_total=self.n_test,
            notes=(f"target={self.target}; chance_majority={self.chance_majority:.4f}; "
                   f"chance_shuffled={self.chance_shuffled:.4f}; "
                   f"classes_test={self.classes_test}; n_train={self.n_train}; "
                   "lead-mean CLS features; goes DOWN"),
            extra=dict(chance_majority=self.chance_majority,
                       chance_shuffled=self.chance_shuffled),
        )


def fit_probe(x_train: np.ndarray, y_train: np.ndarray, seed: int):
    scaler = StandardScaler().fit(x_train)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(scaler.transform(x_train), y_train)
    return scaler, clf


def probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    target: str,
    seed: int = 0,
    n_bootstrap: int = 1000,
) -> Optional[ProbeResult]:
    """One probe; ``None`` when the target has a single class on either side."""
    classes_train = np.unique(y_train)
    classes_test = np.unique(y_test)
    if len(classes_train) < 2 or len(classes_test) < 2:
        return None
    scaler, clf = fit_probe(x_train, y_train, seed)
    pred = clf.predict(scaler.transform(x_test))
    bacc = balanced_accuracy(y_test, pred)
    lo, hi = _bootstrap_bacc(y_test, pred, n_bootstrap=n_bootstrap, seed=seed)

    majority = pd.Series(y_train).value_counts().idxmax()
    # dtype=object: a fixed-width unicode dtype taken from y_test would truncate a
    # longer training-majority string ('SaMi-Trop' -> 'SaMi-Tro') and score 0.
    chance_majority = balanced_accuracy(y_test.astype(object), np.array([majority] * len(y_test), dtype=object))
    rng = np.random.default_rng(seed + 1)
    chance_shuffled = balanced_accuracy(rng.permutation(y_test), pred)

    return ProbeResult(
        target=target, balanced_accuracy=bacc, ci_low=lo, ci_high=hi,
        chance_majority=chance_majority, chance_shuffled=chance_shuffled,
        n_train=len(y_train), n_test=len(y_test),
        classes_train=classes_train.tolist(), classes_test=classes_test.tolist(),
    )


def run(
    features,
    meta_df: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    *,
    seed: int = 0,
    targets: Sequence[str] = ("source", "fs", "duration"),
    max_train: int = 20000,
    n_bootstrap: int = 1000,
    rows: Optional[np.ndarray] = None,
) -> dict[str, ProbeResult]:
    """Fit every probe on ``train_mask`` rows, evaluate on ``test_mask`` rows.

    ``features`` is the ``[N,12,768]`` cache; ``rows`` maps ``meta_df``
    positions to cache rows (default: ``meta_df``'s positional index, which is
    the contract when ``meta_df`` is the full metadata frame).
    Returns ``{eval_set_name: ProbeResult}``; skipped targets are absent.
    """
    train_mask = np.asarray(train_mask, dtype=bool)
    test_mask = np.asarray(test_mask, dtype=bool)
    if (train_mask & test_mask).any():
        raise ValueError("P4: train and test masks overlap -- that is leakage")
    rows = np.arange(len(meta_df)) if rows is None else np.asarray(rows)

    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(train_mask)
    if len(tr) > max_train:
        tr = np.sort(rng.choice(tr, size=max_train, replace=False))
    te = np.flatnonzero(test_mask)
    if len(tr) == 0 or len(te) == 0:
        return {}

    x_tr = lead_mean_features(features, rows[tr])
    x_te = lead_mean_features(features, rows[te])
    df_tr, df_te = meta_df.iloc[tr], meta_df.iloc[te]

    out: dict[str, ProbeResult] = {}
    for t in targets:
        y_tr, y_te = TARGETS[t](df_tr), TARGETS[t](df_te)
        res = probe(x_tr, y_tr, x_te, y_te, target=t, seed=seed, n_bootstrap=n_bootstrap)
        if res is None:
            print(f"[P4] target {t!r}: single class in train or test; skipped")
            continue
        out[EVAL_NAME[t]] = res
    return out


__all__ = ["EVAL_NAME", "ProbeResult", "TARGETS", "balanced_accuracy",
           "lead_mean_features", "probe", "run"]
