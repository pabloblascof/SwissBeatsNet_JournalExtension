"""From predictions to registry rows -- the only road into ``results/registry.jsonl``.

A run produces per-record scores. The manuscript needs per-(eval_set, metric)
rows with bootstrap intervals (project rules 1 and 5). This module is the
bridge: it writes the predictions next to the run (so any row can be
recomputed from disk), computes every metric through ``src.eval.metrics`` (and
nowhere else), and appends through ``src.eval.registry.append`` (and nowhere
else).

Two design points worth knowing.

*Point estimate vs. interval permutations.* The Challenge score averages over
``10**4`` label permutations to give tied scores their expected credit. On a
fold of ~70k records that is seconds per call, and a 1000x bootstrap of it
would take hours per eval set. So the **point estimate uses the official
default** and the bootstrap replicates use ``ci_permutations`` (default 16).
Both call the organisers' function; with continuous logits ties are rare and
the two agree to Monte-Carlo noise. If the point estimate falls outside its
percentile interval (bootstrap bias -- see :func:`metric_with_ci`) the
interval is extended to include it and the row's ``notes`` records that.

*Global RNG side effect.* ``compute_challenge_score`` calls
``np.random.seed(12345)`` on every invocation. Nothing in this module relies
on ``np.random``'s global state; everything uses ``np.random.default_rng``.
Keep it that way.

*Wall time.* The official scorer is ``O(permutations * n log n)``: ~75 s per
call at ``10**4`` permutations on a 70k-row fold, ~0.1 s at 16. A run makes
~20 point-estimate calls and ~17k bootstrap calls, about a CPU-hour in
series. Two knobs keep that in check without touching what is reported:
``point_permutations`` (``src/run.py`` keeps the official ``10**4`` for
``outer_fold_all`` and the cohort sets and uses ``10**3`` for the interior
proxy frames; every ``tpr_at_5`` row records both counts in ``notes``), and
``n_jobs``, which spreads bootstrap replicates over processes through
:func:`parallel_replicates`. Replicate ``b`` always draws from
``SeedSequence(seed).spawn(n)[b]``, so the interval does not depend on
``n_jobs``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.eval import metrics as M
from src.eval import registry as R

#: Columns every predictions frame must carry (ARCHITECTURE.md).
PRED_COLUMNS = ("record", "patient_key", "source", "label", "score")

#: Metrics that take (labels, scores) and are safe to bootstrap here.
METRIC_FNS: dict[str, Callable] = {
    "tpr_at_5": M.tpr_at_5,
    "auroc": M.auroc,
    "auprc": M.auprc,
    "prevalence_top5": M.prevalence_in_top_k,
    "nnt": M.number_needed_to_test,
}

DEFAULT_METRICS = ("tpr_at_5", "auroc", "auprc")


@dataclass
class ScalarResult:
    """A metric that is not a plain function of (label, score) on one frame.

    Used for gaps, probe accuracies and worst-group summaries whose interval is
    produced by the module that knows how to bootstrap them (paired resamples,
    replicate means, ...). ``register_scalar`` writes it verbatim.
    """

    metric: str
    value: float
    ci_low: float
    ci_high: float
    n_pos: Optional[int] = None
    n_total: Optional[int] = None
    notes: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Predictions on disk
# ---------------------------------------------------------------------------


def predictions_path(run_dir: Path | str, eval_name: str) -> Path:
    return Path(run_dir) / f"preds_{eval_name}.parquet"


def write_predictions(run_dir: Path | str, eval_name: str, df: pd.DataFrame) -> Path:
    """Write ``preds_<eval_name>.parquet``; returns the path.

    Requires the contract columns so that a frame can always be re-scored
    later. Extra grouping columns are kept.
    """
    missing = [c for c in PRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"predictions frame for {eval_name!r} lacks columns {missing}")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = predictions_path(run_dir, eval_name)
    df.reset_index(drop=True).to_parquet(path, index=False)
    return path


def read_predictions(run_dir: Path | str, eval_name: str) -> pd.DataFrame:
    return pd.read_parquet(predictions_path(run_dir, eval_name))


# ---------------------------------------------------------------------------
# Metric + interval
# ---------------------------------------------------------------------------


def _check_frame(df: pd.DataFrame, eval_set: str) -> tuple[np.ndarray, np.ndarray]:
    if "label" not in df.columns or "score" not in df.columns:
        raise ValueError(f"eval frame {eval_set!r} needs 'label' and 'score' columns")
    labels = df["label"].to_numpy(dtype=np.float64)
    scores = df["score"].to_numpy(dtype=np.float64)
    if np.isnan(labels).any():
        raise ValueError(f"eval frame {eval_set!r} has NaN labels; apply the label policy first")
    if np.isnan(scores).any():
        raise ValueError(f"eval frame {eval_set!r} has NaN scores")
    if not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError(f"eval frame {eval_set!r} has non-binary labels")
    return labels, scores


def parallel_replicates(
    fn: Callable[[int, np.random.Generator], Any],
    n_bootstrap: int,
    seed: int,
    *,
    n_jobs: int = 1,
) -> list:
    """``[fn(b, rng_b) for b in range(n_bootstrap)]``, optionally over processes.

    ``rng_b`` is ``default_rng(SeedSequence(seed).spawn(n_bootstrap)[b])``, so
    every replicate has its own independent stream and the result is
    identical for any ``n_jobs``. ``n_jobs=1`` runs inline (no pool start-up,
    which matters for tests); otherwise replicates are split into
    ``4 * n_jobs`` chunks and run through ``joblib`` with the loky backend
    (closures are pickled with cloudpickle, so ``fn`` may capture arrays).
    ``n_jobs=-1`` means every core.
    """
    seeds = np.random.SeedSequence(int(seed)).spawn(int(n_bootstrap))

    def one(b: int):
        return fn(b, np.random.default_rng(seeds[b]))

    if n_jobs == 1 or n_bootstrap == 0:
        return [one(b) for b in range(n_bootstrap)]
    from joblib import Parallel, delayed

    n_workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)
    n_chunks = max(1, min(4 * n_workers, n_bootstrap))
    chunks = np.array_split(np.arange(n_bootstrap), n_chunks)

    def run_chunk(bs):
        return [one(int(b)) for b in bs]

    parts = Parallel(n_jobs=n_jobs)(delayed(run_chunk)(c) for c in chunks)
    return [v for part in parts for v in part]


def bootstrap_replicates(
    fn: Callable[[np.ndarray, np.ndarray], float],
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
    n_jobs: int = 1,
) -> np.ndarray:
    """Label-stratified bootstrap replicates of ``fn`` (same design as
    :func:`src.eval.metrics.bootstrap_ci`; NaN where a replicate raised).

    Lives here rather than calling ``M.bootstrap_ci`` only so the replicates
    can run in parallel; the metric itself is still the one from
    ``src.eval.metrics``.
    """
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    stratified = len(pos) > 0 and len(neg) > 0
    n = len(labels)

    def replicate(_b: int, rng: np.random.Generator) -> float:
        if stratified:
            idx = np.concatenate([rng.choice(pos, size=len(pos), replace=True),
                                  rng.choice(neg, size=len(neg), replace=True)])
        else:
            idx = rng.integers(0, n, size=n)
        try:
            return float(fn(labels[idx], scores[idx]))
        except ValueError:  # e.g. AUROC on a single-class replicate
            return float("nan")

    return np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)


def metric_with_ci(
    metric: str,
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    n_bootstrap: int = M.N_BOOTSTRAP,
    seed: int = 0,
    ci_permutations: int = 16,
    point_permutations: int = 10**4,
    n_jobs: int = 1,
) -> tuple[M.Interval, Optional[str]]:
    """Official point estimate + percentile bootstrap interval for one named metric.

    Returns ``(interval, note)``. A percentile interval can fail to contain
    the point estimate when the statistic is biased under resampling (AUPRC
    is, upward: duplicated positives raise precision), or when the interval
    is built from a cheaper permutation count than the point. The registry
    requires ``ci_low <= value <= ci_high``, so in that case the interval is
    extended *minimally* to include the point and ``note`` says so; the
    manuscript can then see the row was bias-affected rather than being
    handed a silently adjusted number.

    ``point_permutations`` applies to ``tpr_at_5`` only (the other metrics
    have no permutation step); the default is the organisers' ``10**4``. Every
    ``tpr_at_5`` row's ``note`` records the point and interval counts.
    """
    if metric not in METRIC_FNS:
        raise ValueError(f"unknown metric {metric!r}; known: {sorted(METRIC_FNS)}")
    fn = METRIC_FNS[metric]
    notes = []
    if metric == "tpr_at_5":
        point = float(M.challenge_score(labels, scores, num_permutations=point_permutations))
        cheap = partial(M.challenge_score, num_permutations=ci_permutations)
        notes.append(f"point permutations={point_permutations}; ci permutations={ci_permutations}")
    else:
        point = float(fn(labels, scores))
        cheap = fn
    reps = bootstrap_replicates(cheap, labels, scores, n_bootstrap=n_bootstrap, seed=seed, n_jobs=n_jobs)
    finite = reps[np.isfinite(reps)]
    if finite.size == 0:
        lo = hi = float("nan")
    else:
        lo, hi = (float(v) for v in np.percentile(finite, [2.5, 97.5]))
    if np.isfinite(lo) and np.isfinite(hi) and not (lo <= point <= hi):
        notes.append(f"percentile interval [{lo:.5f}, {hi:.5f}] did not contain the point "
                     f"estimate (bootstrap bias); extended to include it")
        lo, hi = min(lo, point), max(hi, point)
    return M.Interval(point, lo, hi, n_bootstrap), ("; ".join(notes) or None)


# ---------------------------------------------------------------------------
# Registry rows
# ---------------------------------------------------------------------------


def _base_row(
    run_id: str, model: str, objective: str, beta, split: str, seed: int,
    config_sha: str, provisional: bool, git_sha: Optional[str],
) -> dict[str, Any]:
    row: dict[str, Any] = dict(
        run_id=run_id, model=model, objective=objective, split=split, seed=int(seed),
        config_sha=config_sha, provisional=bool(provisional),
    )
    if beta is not None:
        row["beta"] = float(beta)
    if git_sha is not None:
        row["git_sha"] = git_sha
    return row


def _contain(value: float, lo: float, hi: float, note):
    """Extend a percentile interval minimally so it contains the point.

    The registry contract requires ``ci_low <= value <= ci_high``. A point
    estimate computed with the official permutation count can sit a hair
    outside the percentile envelope of its replicates (bootstrap bias, or a
    mean over draws against percentiles of the draws); the row is extended
    and says so rather than being rejected mid-registration.
    """
    if lo <= value <= hi:
        return lo, hi, note
    msg = f"point {value:.6g} outside percentile interval [{lo:.6g}, {hi:.6g}]; extended to include it"
    note = f"{note}; {msg}" if note else msg
    return min(lo, value), max(hi, value), note


def register(
    run_id: str,
    run_dir: Path | str | None,
    model: str,
    objective: str,
    beta: Optional[float],
    split: str,
    seed: int,
    config_sha: str,
    eval_frames: Mapping[str, pd.DataFrame],
    metrics: Sequence[str] = DEFAULT_METRICS,
    provisional: bool = False,
    notes: Optional[str] = None,
    *,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**4,
    n_jobs: int = 1,
    registry_path: Path | None = None,
    git_sha: Optional[str] = None,
    write_preds: bool = True,
) -> list[dict[str, Any]]:
    """Score every eval frame and append one registry row per (eval_set, metric).

    ``eval_frames`` maps ARCHITECTURE.md eval_set names to frames with at least
    ``label`` and ``score`` (plus the contract columns if ``write_preds``).
    Frames with a single label class are skipped with a printed note rather
    than producing NaN rows: a NaN in the registry is worse than a missing row
    because ``paper_ready`` would count it as a seed.

    Returns the rows as written (also useful for tests).
    """
    rows_out: list[dict[str, Any]] = []
    for eval_set, df in eval_frames.items():
        labels, scores = _check_frame(df, eval_set)
        n_pos, n_total = int(labels.sum()), int(len(labels))
        if write_preds and run_dir is not None:
            write_predictions(run_dir, eval_set, df)
        if n_pos == 0 or n_pos == n_total:
            print(f"[report] {run_id}/{eval_set}: single-class frame "
                  f"(n_pos={n_pos}, n={n_total}); no rows written")
            continue
        for metric in metrics:
            iv, ci_note = metric_with_ci(metric, labels, scores, n_bootstrap=n_bootstrap,
                                         seed=seed, ci_permutations=ci_permutations,
                                         point_permutations=point_permutations, n_jobs=n_jobs)
            if not np.isfinite(iv.value):
                print(f"[report] {run_id}/{eval_set}/{metric}: non-finite value; skipped")
                continue
            row = _base_row(run_id, model, objective, beta, split, seed, config_sha,
                            provisional, git_sha)
            row.update(eval_set=eval_set, metric=metric, value=float(iv.value),
                       n_pos=n_pos, n_total=n_total)
            if np.isfinite(iv.ci_low) and np.isfinite(iv.ci_high):
                lo, hi, ci_note = _contain(float(iv.value), float(iv.ci_low), float(iv.ci_high), ci_note)
                row.update(ci_low=lo, ci_high=hi)
            joined = "; ".join(s for s in (notes, ci_note) if s)
            if joined:
                row["notes"] = joined
            rows_out.append(R.append(row, path=registry_path))
    return rows_out


def register_scalar(
    run_id: str,
    model: str,
    objective: str,
    beta: Optional[float],
    split: str,
    seed: int,
    config_sha: str,
    eval_set: str,
    result: ScalarResult,
    provisional: bool = False,
    notes: Optional[str] = None,
    *,
    registry_path: Path | None = None,
    git_sha: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Append one row whose value and CI were computed by the caller.

    For quantities that are not ``metric(label, score)`` on a single frame:
    P2/P3/P5 gaps (paired bootstrap), P3 replicate means, P4 probe balanced
    accuracy, P5 worst/mean group. Non-finite values are not written.
    """
    if not np.isfinite(result.value):
        print(f"[report] {run_id}/{eval_set}/{result.metric}: non-finite value; skipped")
        return None
    row = _base_row(run_id, model, objective, beta, split, seed, config_sha, provisional, git_sha)
    row.update(eval_set=eval_set, metric=result.metric, value=float(result.value))
    extra_note = None
    if np.isfinite(result.ci_low) and np.isfinite(result.ci_high):
        lo, hi, extra_note = _contain(float(result.value), float(result.ci_low), float(result.ci_high), None)
        row.update(ci_low=lo, ci_high=hi)
    if result.n_pos is not None:
        row["n_pos"] = int(result.n_pos)
    if result.n_total is not None:
        row["n_total"] = int(result.n_total)
    joined = "; ".join(s for s in (notes, result.notes, extra_note) if s)
    if joined:
        row["notes"] = joined
    return R.append(row, path=registry_path)


def write_run_json(run_dir: Path | str, payload: dict[str, Any]) -> Path:
    """``run.json``: git sha, config sha, seed, timings, whatever the run knows."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "run.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return path


__all__ = [
    "DEFAULT_METRICS",
    "METRIC_FNS",
    "PRED_COLUMNS",
    "ScalarResult",
    "bootstrap_replicates",
    "metric_with_ci",
    "parallel_replicates",
    "predictions_path",
    "read_predictions",
    "register",
    "register_scalar",
    "write_predictions",
    "write_run_json",
]
