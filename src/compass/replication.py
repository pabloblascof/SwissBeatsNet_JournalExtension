"""S0.6 -- the replication-controlled cohort difficulty analysis.

The premise-level risk (PLAN.md S0.6). The Challenge built its hidden
evaluation cohorts by replicating negatives 19-58x to reach ~2% prevalence,
except ELSA-Brasil, which sits at its native 2.04% with every negative used
once. A reviewer will say ELSA is hard because of that construction, not
because its positives are asymptomatic. We do not hold the hidden cohorts
(project constraint 2), so this module reproduces the *construction* on our
own reporting fold and reports what it does to the two metrics, mechanically.

What replication does to the metrics
------------------------------------
*AUROC is exactly invariant.* It is the probability that a random positive
outranks a random negative. Copying every negative ``r`` times reweights every
negative by the same factor, which leaves that probability untouched: every
(tp, fp) count on the ROC curve is scaled by ``r`` in fp and the division is
exact. The official scorer builds the curve from the same points, so the
number is identical to the bit (asserted in ``tests/test_replication.py``).
The AUROC bootstrap therefore scores the *un-replicated* resample -- the same
official ``src.eval.metrics.auroc`` on the same source draw, without the
``r`` copies that would only cost time (rule 7 is about the TPR@5% scorer,
which is always run on the replicated rows).

*TPR@5% is not.* The Challenge metric counts positives among the top
``capacity = int(0.05 * N)`` records (``helper_code.compute_challenge_score``).
With ``n_pos`` positives and ``n_neg`` distinct negatives replicated ``r``
times, ``N = n_pos + r * n_neg``: the 5% budget scales with ``r`` while the
positives do not. At native composition replication therefore *lowers* the
prevalence and hands the ranker ``capacity / n_pos`` slots per positive, a
ratio that grows linearly in ``r``; as ``r`` grows the top-5% threshold
converges to the 95th percentile of the negative score distribution and
TPR@5% converges to the sensitivity at 5% false-positive rate. Holding the
prevalence fixed instead (the Challenge's actual recipe: few distinct
negatives, each copied ``r`` times, so that ``n_pos / N = 2%``) keeps the
slots-per-positive ratio at ``0.05 / p`` for every ``r``; replication then
changes nothing in expectation and only reduces the number of *distinct*
negatives the threshold is estimated from. Both constructions are reported:

* ``REP_r<r>``: every negative of the fold copied ``r`` times, positives
  untouched (prevalence falls with ``r``). ``REP_r1`` is the fold itself and
  is scored at the official ``10**4`` point permutations, as ``outer_fold_all``
  is; read the two against each other.
* ``REP_r<r>_prev2pct``: the Challenge recipe at 2% -- the number of distinct
  negatives is chosen so that ``n_pos / (n_pos + r * n_distinct) = 0.02``;
  when the fold has fewer distinct negatives than that, the positives are
  thinned instead (``action`` in the composition says which happened).

Intervals. Every bootstrap replicate resamples the **positives and the
original (distinct) negatives** and only then applies the construction, so
the interval reflects the source sample and not the copies: resampling the
copies would shrink the interval by roughly ``sqrt(r)`` for no reason of the
data's. Whenever a percentile interval has to be extended to contain its
point estimate, the row's ``notes`` say so.

The within-cohort argument. P2 (S1.3) partitions positives by overt ECG
abnormality inside one cohort with the negatives shared, so its gap cannot be
a replication artefact -- and :func:`within_cohort_gap` shows it directly by
computing the CODE-only six-label gap with the CODE negatives copied 1x and
48x. Its paired bootstrap likewise resamples original negatives before
copying. The predictions parquet a run writes carries only the contract
columns (``record, patient_key, source, label, score``); the six-label flag
is joined read-only from ``data/cache/metadata.parquet`` on ``record`` when
it is missing, and the stage is skipped with a message when that join is
impossible.

Nothing here computes a metric: every number comes from
``src.eval.metrics`` (the official scorer). TPR@5% frames with millions of
rows are scored as they are; a weighted shortcut would be a reimplementation
of the Challenge metric, which project rule 7 forbids.

CPU budget (per run dir, default settings; estimates from a ~73k-row fold
with ~2,350 positives and ~66k CODE negatives, ~0.25 s per permutation at
``r=19`` and ~1 s at ``r=58``). Wall time is the official scorer's
``O(permutations * N log N)`` argsort. The native constructions cost roughly
1, 4 and 4.5 CPU-hours at ``r`` = 19, 48, 58 (1000 replicates at 16
permutations each); the 2% constructions are cheap (``N`` stays ~120k at
every ``r``); the within-cohort gap at ``r=48`` is another ~10 CPU-hours
(three TPR@5% frames of ~3.2M rows per replicate, plus its 10-subsample point
estimate at 1000 permutations). Expect ~20 CPU-hours per run dir, ~2.5 h wall
at ``n_jobs=8``. project rule 5 wants the analysis on every reporting run
(5 folds x 3 seeds = 15 run dirs), so registry rows are written and the
summary refreshed *as each eval set finishes*: a killed job keeps what it
has done.

Published numbers never enter the code. The REDS-II -> ELSA comparison in the
summary JSON is made only when the published scores are passed on the command
line, and is skipped otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from src.compass import p2_near_normal
from src.eval import metrics as M
from src.eval import registry as R
from src.eval import report
from src.eval.report import ScalarResult, parallel_replicates

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = REPO_ROOT / "data" / "cache" / "metadata.parquet"

TASK = "S0.6"
EVAL_PREFIX = "REP_r"
DEFAULT_R_VALUES: tuple[int, ...] = (1, 19, 48, 58)
DEFAULT_PREVALENCES: tuple[Optional[float], ...] = (None, 0.02)
DEFAULT_WITHIN_R_VALUES: tuple[int, ...] = (1, 48)
DEFAULT_METRICS = ("tpr_at_5", "auroc")
CODE_SOURCE = "CODE-15%"
SUMMARY_FILE = "replication_summary.json"
#: Metrics that are exactly invariant to replicating negatives; their
#: bootstrap scores the un-replicated resample (same function, same draw).
REPLICATION_INVARIANT = frozenset({"auroc"})
#: ``REP_r1`` at native composition is the fold itself: score it at the
#: organisers' permutation count, as ``src/run.py`` does for ``outer_fold_all``.
NATIVE_POINT_PERMUTATIONS = 10**4

EvalSetCallback = Callable[[str, list[ScalarResult]], None]


# ---------------------------------------------------------------------------
# Budget arithmetic
# ---------------------------------------------------------------------------


def replicated_size(n_pos: int, n_neg: int, r: int) -> int:
    """``N`` of a frame with ``n_neg`` distinct negatives each copied ``r`` times."""
    return int(n_pos) + int(r) * int(n_neg)


def budget(n_total: int, fraction: float = M.FRACTION_CAPACITY) -> int:
    """The Challenge capacity: ``int(fraction * N)``, exactly as the official scorer truncates."""
    return int(fraction * int(n_total))


def tpr_ceiling(n_pos: int, n_neg: int, r: int, fraction: float = M.FRACTION_CAPACITY) -> float:
    """The best TPR@5% any ranker can reach: ``min(1, capacity / n_pos)``.

    With ``r`` copies of every negative the capacity grows and the ceiling
    with it; this is the whole of the replication effect on a perfect ranker.
    """
    if n_pos <= 0:
        return float("nan")
    return float(min(1.0, budget(replicated_size(n_pos, n_neg, r), fraction) / n_pos))


def prevalence_tag(prevalence: Optional[float]) -> str:
    """``native`` or ``prev<percent>pct`` -- dot-free, and unmistakable next to the ``P2`` proxy names."""
    if prevalence is None:
        return "native"
    pct = f"{100 * float(prevalence):g}".replace(".", "p").replace("-", "m")
    return f"prev{pct}pct"


def eval_set_name(r: int, prevalence: Optional[float] = None) -> str:
    """``REP_r<r>`` at native composition, ``REP_r<r>_prev<percent>pct`` otherwise (``_prev2pct`` for 2%)."""
    name = f"{EVAL_PREFIX}{int(r)}"
    if prevalence is not None:
        name += "_" + prevalence_tag(prevalence)
    return name


@dataclass(frozen=True)
class Composition:
    """What :func:`rescore_with_replication` will build, before it builds it."""

    r: int
    target_prevalence: Optional[float]
    n_pos_original: int
    n_neg_original: int
    n_pos: int             # positives kept (thinned only when the fold cannot supply enough negatives)
    n_distinct_neg: int    # distinct negatives kept, each copied r times
    n_neg_rows: int        # n_distinct_neg * r
    n_total: int
    prevalence: float
    capacity: int          # int(0.05 * n_total)
    slots_per_positive: float
    ceiling: float
    action: str            # 'none' | 'subsampled_negatives' | 'thinned_positives'

    def notes(self) -> str:
        prev = "native" if self.target_prevalence is None else f"target={self.target_prevalence:g}"
        return (f"r={self.r} prevalence={self.prevalence:.5f} ({prev}) n_pos={self.n_pos}/{self.n_pos_original} "
                f"n_distinct_neg={self.n_distinct_neg}/{self.n_neg_original} n_neg_rows={self.n_neg_rows} "
                f"n_total={self.n_total} capacity={self.capacity} slots_per_positive={self.slots_per_positive:.3f} "
                f"ceiling={self.ceiling:.4f} action={self.action}")


def plan_composition(n_pos: int, n_neg: int, r: int, prevalence: Optional[float] = None) -> Composition:
    """Decide how many positives and distinct negatives the construction keeps.

    ``prevalence=None`` keeps everything and copies every negative ``r``
    times. Otherwise the Challenge recipe: keep every positive and pick the
    number of distinct negatives ``D = round(n_pos * (1-p) / (p * r))`` so
    that ``n_pos / (n_pos + r * D) = p``; if the fold has fewer than ``D``
    distinct negatives, keep them all and thin the positives to
    ``round(r * n_neg * p / (1-p))`` instead. Positives are never invented and
    negatives are never drawn with replacement at the point estimate.
    """
    n_pos, n_neg, r = int(n_pos), int(n_neg), int(r)
    if r < 1:
        raise ValueError(f"r must be a positive integer, got {r}")
    if n_pos <= 0 or n_neg <= 0:
        raise ValueError("the frame needs at least one positive and one negative")
    keep_pos, keep_neg, action = n_pos, n_neg, "none"
    if prevalence is not None:
        p = float(prevalence)
        if not 0.0 < p < 1.0:
            raise ValueError("prevalence must be in (0, 1)")
        want_distinct = int(round(n_pos * (1.0 - p) / (p * r)))
        if 1 <= want_distinct <= n_neg:
            keep_neg, action = want_distinct, ("subsampled_negatives" if want_distinct < n_neg else "none")
        else:
            keep_pos = int(round(r * n_neg * p / (1.0 - p)))
            keep_pos = max(1, min(keep_pos, n_pos))
            action = "thinned_positives" if keep_pos < n_pos else "none"
    n_rows_neg = keep_neg * r
    n_total = keep_pos + n_rows_neg
    cap = budget(n_total)
    return Composition(
        r=r, target_prevalence=None if prevalence is None else float(prevalence),
        n_pos_original=n_pos, n_neg_original=n_neg, n_pos=keep_pos, n_distinct_neg=keep_neg,
        n_neg_rows=n_rows_neg, n_total=n_total, prevalence=keep_pos / n_total, capacity=cap,
        slots_per_positive=cap / keep_pos, ceiling=float(min(1.0, cap / keep_pos)), action=action,
    )


# ---------------------------------------------------------------------------
# Building the replicated frame
# ---------------------------------------------------------------------------


def _labels_scores(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "label" not in frame.columns or "score" not in frame.columns:
        raise ValueError("frame needs 'label' and 'score' columns")
    labels = frame["label"].to_numpy(dtype=np.float64)
    scores = frame["score"].to_numpy(dtype=np.float64)
    if np.isnan(labels).any():
        raise ValueError("frame has NaN labels; apply the label policy first")
    if np.isnan(scores).any():
        raise ValueError("frame has NaN scores")
    if not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError("frame has non-binary labels")
    return labels, scores


def _select(pos: np.ndarray, neg: np.ndarray, comp: Composition, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Seeded without-replacement draws of the kept positives and distinct negatives."""
    p = pos if comp.n_pos == len(pos) else np.sort(rng.choice(pos, size=comp.n_pos, replace=False))
    n = neg if comp.n_distinct_neg == len(neg) else np.sort(rng.choice(neg, size=comp.n_distinct_neg, replace=False))
    return p, n


def _assemble(pos_idx: np.ndarray, neg_idx: np.ndarray, r: int) -> np.ndarray:
    """Row index of the replicated frame: kept positives once, each kept negative ``r`` times."""
    return np.concatenate([pos_idx, np.repeat(neg_idx, r)])


def plan_index(
    frame: pd.DataFrame, r: int, prevalence: Optional[float] = None, seed: int = 0,
) -> tuple[Composition, np.ndarray, np.ndarray]:
    """The construction as ``(composition, kept positive rows, kept distinct negative rows)``.

    This is all the scorer needs: the replicated frame is ``labels[idx],
    scores[idx]`` with ``idx = _assemble(pos, neg, r)``, and the
    replication-invariant metrics need only ``concatenate([pos, neg])``.
    The DataFrame itself is materialised only by :func:`rescore_with_replication`.
    """
    labels, _ = _labels_scores(frame)
    pos = np.flatnonzero(labels == 1.0)
    neg = np.flatnonzero(labels == 0.0)
    comp = plan_composition(len(pos), len(neg), r, prevalence)
    rng = np.random.default_rng(seed)
    p_idx, n_idx = _select(pos, neg, comp, rng)
    return comp, p_idx, n_idx


def rescore_with_replication(
    frame: pd.DataFrame,
    r: int,
    prevalence: Optional[float] = None,
    seed: int = 0,
) -> pd.DataFrame:
    """The fold rebuilt the way the Challenge built its cohorts.

    ``frame`` needs ``label`` and ``score`` (``source`` and any other column
    travel along). Every kept negative row is duplicated ``r`` times with
    its score unchanged, so copies tie exactly and the official scorer's
    permutation average gives them their expected credit. With ``prevalence``
    the composition follows :func:`plan_composition` (subsample distinct
    negatives, or thin positives when the fold is short); ``seed`` fixes
    those draws. The result carries ``source_row`` (the input row each output
    row copies) and ``copy`` (0 for positives and first copies, ``1..r-1`` for
    the duplicates), and its ``attrs`` hold the :class:`Composition`.
    """
    comp, p_idx, n_idx = plan_index(frame, r, prevalence, seed)
    idx = _assemble(p_idx, n_idx, comp.r)
    out = frame.iloc[idx].reset_index(drop=True)
    out["source_row"] = idx.astype(np.int64)
    out["copy"] = np.concatenate([np.zeros(len(p_idx), dtype=np.int64),
                                  np.tile(np.arange(comp.r, dtype=np.int64), len(n_idx))])
    out.attrs.update(asdict(comp))
    return out


# ---------------------------------------------------------------------------
# Scoring with a source-sample bootstrap
# ---------------------------------------------------------------------------


def _metric_fns(metric: str, ci_permutations: int, point_permutations: int) -> tuple[Callable, Callable]:
    """``(full, cheap)`` callables from the frozen metric module."""
    if metric == "tpr_at_5":
        return (partial(M.challenge_score, num_permutations=point_permutations),
                partial(M.challenge_score, num_permutations=ci_permutations))
    if metric == "auroc":
        return M.auroc, M.auroc
    if metric == "auprc":
        return M.auprc, M.auprc
    raise ValueError(f"unsupported metric {metric!r}; one of tpr_at_5, auroc, auprc")


def _bootstrap_source_sample(
    labels: np.ndarray,
    scores: np.ndarray,
    comp: Composition,
    cheap: Callable,
    *,
    n_bootstrap: int,
    seed: int,
    n_jobs: int,
    replicate_rows: bool = True,
) -> np.ndarray:
    """Replicates that resample positives and *original* negatives, then replicate.

    Each replicate draws ``comp.n_pos`` positives with replacement from the
    fold's positives and ``comp.n_distinct_neg`` negatives with replacement
    from the fold's distinct negatives, copies the latter ``r`` times and
    scores the result. Copies never enter the resampling. With
    ``replicate_rows=False`` (for a metric in :data:`REPLICATION_INVARIANT`)
    the same draw is scored without the copies: the value is identical and
    the frame is ``r`` times smaller.
    """
    pos = np.flatnonzero(labels == 1.0)
    neg = np.flatnonzero(labels == 0.0)

    def replicate(_b: int, rng: np.random.Generator) -> float:
        p_b = rng.choice(pos, size=comp.n_pos, replace=True)
        n_b = rng.choice(neg, size=comp.n_distinct_neg, replace=True)
        idx = _assemble(p_b, n_b, comp.r) if replicate_rows else np.concatenate([p_b, n_b])
        try:
            return float(cheap(labels[idx], scores[idx]))
        except ValueError:
            return float("nan")

    return np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)


def _interval(reps: np.ndarray, point: float) -> tuple[float, float, Optional[str]]:
    """2.5/97.5 percentiles of the finite replicates, extended minimally to contain ``point``.

    The extension is reported in the returned note; every caller carries the
    note into the row's ``notes`` so no interval is silently one-sided.
    """
    finite = reps[np.isfinite(reps)]
    if finite.size == 0:
        return float("nan"), float("nan"), None
    lo, hi = (float(v) for v in np.percentile(finite, [2.5, 97.5]))
    note = None
    if not (lo <= point <= hi):
        note = (f"percentile interval [{lo:.5f}, {hi:.5f}] did not contain the point estimate "
                f"(bootstrap bias or differing permutation counts); extended to include it")
        lo, hi = min(lo, point), max(hi, point)
    return lo, hi, note


def _join_notes(*parts: Optional[str]) -> str:
    return "; ".join(p for p in parts if p)


def score_replicated(
    frame: pd.DataFrame,
    r: int,
    prevalence: Optional[float] = None,
    *,
    metrics: Sequence[str] = DEFAULT_METRICS,
    seed: int = 0,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
) -> dict[str, ScalarResult]:
    """``{metric: ScalarResult}`` for one ``(r, prevalence)`` construction.

    The point estimate is the metric on the seeded construction of
    :func:`plan_index` (the frame :func:`rescore_with_replication` would
    build, scored from its row index without materialising it); the interval
    is the source-sample bootstrap described in the module docstring. Every
    result's ``notes`` carries the composition and any interval extension.
    """
    labels, scores = _labels_scores(frame)
    comp, p_idx, n_idx = plan_index(frame, r, prevalence, seed)
    idx_rep = _assemble(p_idx, n_idx, comp.r)
    idx_flat = np.concatenate([p_idx, n_idx])
    out: dict[str, ScalarResult] = {}
    for metric in metrics:
        full, cheap = _metric_fns(metric, ci_permutations, point_permutations)
        invariant = metric in REPLICATION_INVARIANT
        idx = idx_flat if invariant else idx_rep
        point = float(full(labels[idx], scores[idx]))
        reps = _bootstrap_source_sample(labels, scores, comp, cheap, n_bootstrap=n_bootstrap,
                                        seed=seed, n_jobs=n_jobs, replicate_rows=not invariant)
        lo, hi, ci_note = _interval(reps, point)
        parts = [comp.notes(),
                 "bootstrap resamples positives and original negatives before replication"]
        if metric == "tpr_at_5":
            parts.append(f"point permutations={point_permutations}; ci permutations={ci_permutations}")
        if invariant:
            parts.append(f"{metric} is invariant to negative replication; scored on the un-replicated draw; "
                         "the interval reflects the source sample only")
        parts.append(ci_note)
        out[metric] = ScalarResult(metric=metric, value=point, ci_low=lo, ci_high=hi,
                                   n_pos=comp.n_pos, n_total=comp.n_total, notes=_join_notes(*parts),
                                   extra=asdict(comp))
    return out


# ---------------------------------------------------------------------------
# The within-cohort argument: P2 gap under replication, CODE rows only
# ---------------------------------------------------------------------------


def attach_partition_columns(
    frame: pd.DataFrame,
    definition: str = "six",
    metadata_path: Path | str | None = None,
) -> Optional[pd.DataFrame]:
    """``frame`` with P2's definition column, joined from the metadata cache when absent.

    A run's predictions parquet carries only ``report.PRED_COLUMNS``; the
    six-label flag lives in ``data/cache/metadata.parquet`` (S0.7 join). The
    join is a read-only left merge on ``record``. Returns ``None``, after
    printing why, when the join is impossible (no ``record`` column, no
    metadata file, or a file without the column) so callers can skip the
    stage instead of crashing after hours of bootstraps.
    """
    col = p2_near_normal.NEAR_NORMAL_COLUMN.get(definition)
    if col is None:
        raise ValueError(f"definition must be one of {sorted(p2_near_normal.NEAR_NORMAL_COLUMN)}, got {definition!r}")
    if col in frame.columns:
        return frame
    if "record" not in frame.columns:
        print(f"[replication] frame lacks {col!r} and has no 'record' column to join it on; within-cohort gap skipped")
        return None
    path = Path(metadata_path) if metadata_path is not None else DEFAULT_METADATA
    if not path.is_file():
        print(f"[replication] frame lacks {col!r} and {path} does not exist; within-cohort gap skipped")
        return None
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    if "record" not in names or col not in names:
        print(f"[replication] {path} lacks 'record'/{col!r}; within-cohort gap skipped")
        return None
    extra = [c for c in p2_near_normal.NEAR_NORMAL_COLUMN.values() if c in names and c not in frame.columns]
    meta = pq.read_table(path, columns=["record", *extra]).to_pandas().drop_duplicates("record")
    out = frame.merge(meta, on="record", how="left", validate="many_to_one")
    n_matched = int(out[col].notna().sum())
    print(f"[replication] joined {extra} from {path} on 'record': {n_matched}/{len(out)} rows carry {col!r}")
    return out


def _within_cohort_inputs(
    frame: pd.DataFrame,
    *,
    source: str,
    definition: str,
    min_positives: int,
    metadata_path: Path | str | None,
) -> Optional[tuple[pd.DataFrame, np.ndarray, np.ndarray, p2_near_normal.Partition]]:
    """The cheap part of :func:`within_cohort_gap`: columns, subset, partition and counts.

    ``None`` (with a printed reason) when the gap cannot be computed. Run
    before any bootstrap so an impossible stage is known up front.
    """
    if "source" not in frame.columns:
        raise ValueError("frame needs a 'source' column for the within-cohort gap")
    frame = attach_partition_columns(frame, definition, metadata_path)
    if frame is None:
        return None
    sub = frame[frame["source"].to_numpy() == source].reset_index(drop=True)
    if sub.empty:
        print(f"[replication] no {source!r} rows; within-cohort gap skipped")
        return None
    labels, scores = _labels_scores(sub)
    part = p2_near_normal.partition(sub, definition)
    c = part.counts()
    if c["n_near_normal_pos"] < min_positives or c["n_abnormal_pos"] < min_positives or c["n_neg"] == 0:
        print(f"[replication] {source}: near-normal={c['n_near_normal_pos']} abnormal={c['n_abnormal_pos']} "
              f"negatives={c['n_neg']}; fewer than min_positives={min_positives}; within-cohort gap skipped")
        return None
    return sub, labels, scores, part


def within_cohort_gap(
    frame: pd.DataFrame,
    r: int,
    *,
    source: str = CODE_SOURCE,
    definition: str = "six",
    min_positives: int = 5,
    seed: int = 0,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_point_subsamples: int = 10,
    n_jobs: int = 1,
    metadata_path: Path | str | None = None,
) -> dict[str, ScalarResult]:
    """P2's six-label gap on ``source`` rows with the negatives copied ``r`` times.

    Uses :func:`src.compass.p2_near_normal.partition` for the masks and P2's
    design for the gap (positives equalised to ``n_eq`` per arm, negatives
    shared, point = mean over ``n_point_subsamples`` draws of the larger
    arm). The paired bootstrap resamples the **original** negatives once per
    replicate, shared by every frame of that replicate, then copies them
    ``r`` times. Keys: ``REP_r<r>_P2_gap`` (``delta_tpr_at_5``, equalised
    arms), ``REP_r<r>_P2_near_normal`` and ``REP_r<r>_P2_abnormal``
    (``tpr_at_5`` and ``auroc`` of each arm at its **native** ``n_pos``, as
    P2 registers them; each arm's interval comes from replicates drawn at
    that same ``n_pos``, since TPR@5% depends on it). AUROC rows are scored
    on the un-replicated arm (invariant). The definition column is joined
    from ``metadata_path`` when the frame lacks it. Empty when either arm has
    fewer than ``min_positives`` positives or the join is impossible.
    """
    inputs = _within_cohort_inputs(frame, source=source, definition=definition,
                                   min_positives=min_positives, metadata_path=metadata_path)
    if inputs is None:
        return {}
    _sub, labels, scores, part = inputs
    counts = part.counts()
    neg = np.flatnonzero(part.negative)
    near = np.flatnonzero(part.near_normal_pos)
    abn = np.flatnonzero(part.abnormal_pos)
    r = int(r)
    n_eq = min(len(near), len(abn))
    full_tpr, cheap_tpr = _metric_fns("tpr_at_5", ci_permutations, point_permutations)

    def tpr(idx_pos, idx_neg, fn):
        idx = _assemble(idx_pos, idx_neg, r)
        return float(fn(labels[idx], scores[idx]))

    def auroc(idx_pos, idx_neg):
        idx = np.concatenate([idx_pos, idx_neg])           # replication-invariant: no copies needed
        return float(M.auroc(labels[idx], scores[idx]))

    def sub_draw(idx, rng):
        return idx if len(idx) == n_eq else rng.choice(idx, size=n_eq, replace=False)

    k = 1 if len(near) == len(abn) else max(1, int(n_point_subsamples))
    rng_pt = np.random.default_rng(seed + 10_007)
    pts = [tpr(sub_draw(abn, rng_pt), neg, full_tpr) - tpr(sub_draw(near, rng_pt), neg, full_tpr)
           for _ in range(k)]
    gap = float(np.mean(pts))

    # Replicate layout: gap, tpr(abn, native n), tpr(near, native n), auroc(abn), auroc(near).
    # The smaller arm's equalised draw *is* its native draw, so one extra TPR frame per replicate.
    def replicate(_b: int, rng: np.random.Generator):
        n_b = rng.choice(neg, size=len(neg), replace=True)
        a_eq = rng.choice(abn, size=n_eq, replace=True)
        m_eq = rng.choice(near, size=n_eq, replace=True)
        ta_eq, tm_eq = tpr(a_eq, n_b, cheap_tpr), tpr(m_eq, n_b, cheap_tpr)
        a_nat = a_eq if len(abn) == n_eq else rng.choice(abn, size=len(abn), replace=True)
        m_nat = m_eq if len(near) == n_eq else rng.choice(near, size=len(near), replace=True)
        ta = ta_eq if a_nat is a_eq else tpr(a_nat, n_b, cheap_tpr)
        tm = tm_eq if m_nat is m_eq else tpr(m_nat, n_b, cheap_tpr)
        return (ta_eq - tm_eq, ta, tm, auroc(a_nat, n_b), auroc(m_nat, n_b))

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float).reshape(-1, 5)
    lo, hi, gap_note = _interval(reps[:, 0], gap)
    n_neg_rows = len(neg) * r
    common = (f"r={r} source={source} definition={definition} n_distinct_neg={len(neg)} n_neg_rows={n_neg_rows} "
              f"n_eq={n_eq} n_near_normal_pos={len(near)} n_abnormal_pos={len(abn)} "
              f"n_unpartitioned_pos={counts['n_unpartitioned_pos']}; "
              "paired bootstrap resamples original negatives before replication; "
              f"point permutations={point_permutations}; ci permutations={ci_permutations}")
    out: dict[str, ScalarResult] = {}
    out[f"{eval_set_name(r)}_P2_gap"] = ScalarResult(
        metric="delta_tpr_at_5", value=gap, ci_low=lo, ci_high=hi, n_pos=2 * n_eq,
        n_total=2 * n_eq + n_neg_rows,
        notes=_join_notes("gap=tpr(abnormal)-tpr(near_normal), positives equalised per arm (point = mean over "
                          f"{k} subsamples of the larger arm)", common, gap_note),
        extra={**counts, "n_eq": n_eq, "r": r})
    for name, idx, col, acol in (("near_normal", near, 2, 4), ("abnormal", abn, 1, 3)):
        point = tpr(idx, neg, full_tpr)
        alo, ahi, a_note = _interval(reps[:, col], point)
        au = auroc(idx, neg)
        ulo, uhi, u_note = _interval(reps[:, acol], au)
        key = f"{eval_set_name(r)}_P2_{name}"
        out[key] = ScalarResult(metric="tpr_at_5", value=point, ci_low=alo, ci_high=ahi,
                                n_pos=len(idx), n_total=len(idx) + n_neg_rows,
                                notes=_join_notes(f"arm={name} at native n_pos={len(idx)}; interval from replicates "
                                                  "drawn at the same n_pos with the shared negative resample",
                                                  common, a_note))
        out[key + "__auroc"] = ScalarResult(metric="auroc", value=au, ci_low=ulo, ci_high=uhi,
                                            n_pos=len(idx), n_total=len(idx) + n_neg_rows,
                                            notes=_join_notes(f"arm={name} at native n_pos={len(idx)}; auroc is "
                                                              "replication-invariant and scored on the un-replicated arm",
                                                              common, u_note))
    return out


# ---------------------------------------------------------------------------
# The analysis: every construction, a summary, registry rows
# ---------------------------------------------------------------------------


def load_frame(run_dir_or_preds: Path | str, eval_name: str = "outer_fold_all") -> pd.DataFrame:
    """A predictions frame from a run directory (``preds_<eval_name>.parquet``) or a parquet path."""
    p = Path(run_dir_or_preds)
    if p.is_dir():
        return report.read_predictions(p, eval_name)
    return pd.read_parquet(p)


def run_context(run_dir: Path | str) -> dict[str, Any]:
    """Registry identity of the run whose predictions are rescored.

    Read from ``config.yaml`` (model, objective, beta, label_policy,
    provisional) and ``run.json`` (seed, outer_fold, config_sha). Missing
    files yield ``None`` values the caller must fill.
    """
    import yaml

    run_dir = Path(run_dir)
    ctx: dict[str, Any] = dict(model=None, objective=None, beta=None, policy=None,
                               provisional=False, seed=None, split=None, config_sha=None)
    cfg_path = run_dir / "config.yaml"
    if cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        ctx.update(model=cfg.get("model"), objective=cfg.get("objective"), beta=cfg.get("beta"),
                   policy=cfg.get("label_policy"), provisional=bool(cfg.get("provisional", False)))
    rj_path = run_dir / "run.json"
    if rj_path.is_file():
        rj = json.loads(rj_path.read_text(encoding="utf-8"))
        ctx.update(seed=rj.get("seed"), config_sha=rj.get("config_sha"))
        if rj.get("outer_fold") is not None:
            ctx["split"] = f"outer_fold_{int(rj['outer_fold'])}"
    return ctx


def analysis(
    run_dir_or_preds: Path | str,
    r_values: Sequence[int] = DEFAULT_R_VALUES,
    prevalences: Sequence[Optional[float]] = DEFAULT_PREVALENCES,
    *,
    within_r_values: Sequence[int] = DEFAULT_WITHIN_R_VALUES,
    metrics: Sequence[str] = DEFAULT_METRICS,
    eval_name: str = "outer_fold_all",
    seed: int = 0,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    native_point_permutations: int = NATIVE_POINT_PERMUTATIONS,
    n_jobs: int = 1,
    metadata_path: Path | str | None = None,
    published_redsii_tpr: Optional[float] = None,
    published_elsa_tpr: Optional[float] = None,
    compare_r: int = 48,
    on_eval_set: Optional[EvalSetCallback] = None,
    summary_dir: Path | str | None = None,
    summary_extra: Optional[dict[str, Any]] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Every ``(r, prevalence)`` construction plus the within-cohort gap.

    Returns ``{"results": {eval_set: [ScalarResult, ...]}, "summary": dict}``.
    ``results`` is registry-ready (:func:`register`); ``summary`` is the
    plain-language JSON (:func:`summarise`). Published scores are optional
    and only ever come from the caller.

    Work is committed as it completes: ``on_eval_set(name, scalars)`` is
    called the moment an eval set's results exist (the CLI registers them
    there), and when ``summary_dir`` is given the summary JSON is rewritten
    after every eval set with ``complete=False`` until the end. The cheap
    within-cohort checks (definition column, CODE rows, arm counts) run
    *before* the constructions loop, so an impossible stage is reported up
    front and never discards hours of finished bootstraps. ``REP_r1`` at
    native composition is scored at ``native_point_permutations`` (the
    official count, as ``outer_fold_all`` is).
    """
    frame = load_frame(run_dir_or_preds, eval_name)
    labels, _ = _labels_scores(frame)
    n_pos, n_neg = int(labels.sum()), int((labels == 0).sum())
    t0 = time.time()
    results: dict[str, list[ScalarResult]] = {}

    within_frame: Optional[pd.DataFrame] = None
    within_r_values = tuple(within_r_values)
    if within_r_values:
        within_frame = attach_partition_columns(frame, "six", metadata_path)
        if within_frame is None or _within_cohort_inputs(
                within_frame, source=CODE_SOURCE, definition="six", min_positives=5, metadata_path=None) is None:
            print("[replication] within-cohort gap will be skipped (checked before the constructions loop)")
            within_r_values, within_frame = (), None

    def build_summary(complete: bool) -> dict[str, Any]:
        s = summarise(results, n_pos=n_pos, n_neg=n_neg, r_values=r_values, prevalences=prevalences,
                      within_r_values=within_r_values, published_redsii_tpr=published_redsii_tpr,
                      published_elsa_tpr=published_elsa_tpr, compare_r=compare_r)
        s.update(source=str(run_dir_or_preds), eval_name=eval_name, seed=int(seed),
                 n_bootstrap=int(n_bootstrap), ci_permutations=int(ci_permutations),
                 point_permutations=int(point_permutations),
                 native_point_permutations=int(native_point_permutations),
                 complete=bool(complete), seconds=time.time() - t0)
        if summary_extra:
            s.update(summary_extra)
        return s

    def emit(name: str, scalars: list[ScalarResult]) -> None:
        results.setdefault(name, []).extend(scalars)
        if summary_dir is not None:                        # summary on disk first, then the registry rows
            write_summary(summary_dir, build_summary(complete=False))
        if on_eval_set is not None:
            on_eval_set(name, scalars)

    for prevalence in prevalences:
        for r in r_values:
            name = eval_set_name(r, prevalence)
            t = time.time()
            perm = native_point_permutations if (int(r) == 1 and prevalence is None) else point_permutations
            res = score_replicated(frame, r, prevalence, metrics=metrics, seed=seed,
                                   n_bootstrap=n_bootstrap, ci_permutations=ci_permutations,
                                   point_permutations=perm, n_jobs=n_jobs)
            if verbose:
                vals = ", ".join(f"{m}={s.value:.4f} [{s.ci_low:.4f}, {s.ci_high:.4f}]" for m, s in res.items())
                print(f"[replication] {name}: {vals}  ({time.time() - t:.1f}s)")
            emit(name, list(res.values()))
    for r in within_r_values:
        t = time.time()
        res = within_cohort_gap(within_frame, r, seed=seed, n_bootstrap=n_bootstrap,
                                ci_permutations=ci_permutations, point_permutations=point_permutations,
                                n_jobs=n_jobs, metadata_path=metadata_path)
        if verbose and res:
            g = res[f"{eval_set_name(r)}_P2_gap"]
            print(f"[replication] {eval_set_name(r)}_P2_gap: {g.value:.4f} [{g.ci_low:.4f}, {g.ci_high:.4f}]  "
                  f"({time.time() - t:.1f}s)")
        grouped: dict[str, list[ScalarResult]] = {}
        for key, sc in res.items():
            grouped.setdefault(key.split("__")[0], []).append(sc)
        for name, scalars in grouped.items():
            emit(name, scalars)
    summary = build_summary(complete=True)
    if summary_dir is not None:
        write_summary(summary_dir, summary)
    return {"results": results, "summary": summary}


def _find(results: dict[str, list[ScalarResult]], eval_set: str, metric: str) -> Optional[ScalarResult]:
    for sc in results.get(eval_set, []):
        if sc.metric == metric:
            return sc
    return None


def _entry(sc: Optional[ScalarResult]) -> Optional[dict[str, Any]]:
    if sc is None:
        return None
    return {"value": sc.value, "ci_low": sc.ci_low, "ci_high": sc.ci_high, "n_pos": sc.n_pos, "n_total": sc.n_total}


def summarise(
    results: dict[str, list[ScalarResult]],
    *,
    n_pos: int,
    n_neg: int,
    r_values: Sequence[int],
    prevalences: Sequence[Optional[float]],
    within_r_values: Sequence[int] = DEFAULT_WITHIN_R_VALUES,
    published_redsii_tpr: Optional[float] = None,
    published_elsa_tpr: Optional[float] = None,
    compare_r: int = 48,
) -> dict[str, Any]:
    """The plain-language JSON: what replication alone does on this fold.

    ``replication_effect`` holds, per prevalence setting (``native`` or
    ``prev<percent>pct``), TPR@5% at ``r=1`` and at ``r=compare_r`` and
    their difference. ``published_comparison`` is filled only when both
    published scores were supplied: the fraction of the published REDS-II ->
    ELSA drop that replication alone reproduces on our fold. Nothing
    published is stored unless it was passed in. Eval sets not yet in
    ``results`` are listed with their planned composition and ``None``
    values, so a partial summary reads as such.
    """
    table = []
    for prevalence in prevalences:
        for r in r_values:
            name = eval_set_name(r, prevalence)
            tpr = _find(results, name, "tpr_at_5")
            comp = tpr.extra if tpr is not None and tpr.extra else asdict(plan_composition(n_pos, n_neg, r, prevalence))
            table.append({"eval_set": name, "r": int(r), "target_prevalence": prevalence, **comp,
                          "tpr_at_5": _entry(tpr), "auroc": _entry(_find(results, name, "auroc"))})

    effects: dict[str, Any] = {}
    statements: list[str] = []
    for prevalence in prevalences:
        base = _find(results, eval_set_name(1, prevalence), "tpr_at_5")
        high = _find(results, eval_set_name(compare_r, prevalence), "tpr_at_5")
        key = prevalence_tag(prevalence)
        if base is None or high is None:
            continue
        delta = high.value - base.value
        effects[key] = {"r_low": 1, "r_high": int(compare_r), "tpr_r_low": base.value, "tpr_r_high": high.value,
                        "delta_tpr_at_5": delta,
                        "prevalence_r_low": base.extra.get("prevalence"), "prevalence_r_high": high.extra.get("prevalence"),
                        "capacity_r_low": base.extra.get("capacity"), "capacity_r_high": high.extra.get("capacity")}
        where = ("at native composition (every negative copied, prevalence falls with r)" if prevalence is None
                 else f"with prevalence held at {100 * float(prevalence):g}% (the Challenge recipe: fewer distinct negatives, each copied r times)")
        statements.append(
            f"On this fold, replicating negatives {compare_r}x {where} moves TPR@5% from "
            f"{base.value:.4f} [{base.ci_low:.4f}, {base.ci_high:.4f}] at r=1 to "
            f"{high.value:.4f} [{high.ci_low:.4f}, {high.ci_high:.4f}] at r={compare_r} "
            f"(delta {delta:+.4f}); the 5% budget goes from {base.extra.get('capacity')} to "
            f"{high.extra.get('capacity')} slots for {high.extra.get('n_pos')} positives.")
        au_b, au_h = _find(results, eval_set_name(1, prevalence), "auroc"), _find(results, eval_set_name(compare_r, prevalence), "auroc")
        if au_b is not None and au_h is not None:
            effects[key].update(auroc_r_low=au_b.value, auroc_r_high=au_h.value, delta_auroc=au_h.value - au_b.value)
            if prevalence is None:
                statements.append(f"AUROC is {au_b.value:.6f} at r=1 and {au_h.value:.6f} at r={compare_r}: "
                                  "replication cannot move it.")

    published: Optional[dict[str, Any]] = None
    if published_redsii_tpr is not None and published_elsa_tpr is not None:
        gap = float(published_redsii_tpr) - float(published_elsa_tpr)
        published = {"redsii_tpr_at_5": float(published_redsii_tpr), "elsa_tpr_at_5": float(published_elsa_tpr),
                     "redsii_minus_elsa": gap, "fraction_explained_by_replication": {}}
        for key, eff in effects.items():
            frac = float("nan") if gap == 0 else eff["delta_tpr_at_5"] / gap
            published["fraction_explained_by_replication"][key] = frac
            statements.append(
                f"The published REDS-II -> ELSA-Brasil drop is {gap:+.4f}; replication alone ({key}) "
                f"produces {eff['delta_tpr_at_5']:+.4f} on our fold, i.e. {100 * frac:.1f}% of it.")
    else:
        statements.append("No published REDS-II / ELSA-Brasil scores were supplied; the comparison "
                          "with the published gap is skipped.")

    within = {}
    for r in within_r_values:
        g = _find(results, f"{eval_set_name(r)}_P2_gap", "delta_tpr_at_5")
        if g is not None:
            within[f"r{int(r)}"] = {**_entry(g), "near_normal_tpr": _entry(_find(results, f"{eval_set_name(r)}_P2_near_normal", "tpr_at_5")),
                                    "abnormal_tpr": _entry(_find(results, f"{eval_set_name(r)}_P2_abnormal", "tpr_at_5"))}
    if len(within) >= 2:
        ks = list(within)
        a, b = within[ks[0]], within[ks[-1]]
        statements.append(
            f"Within CODE-15% (negatives shared, replication held constant inside the comparison), the six-label "
            f"P2 gap is {a['value']:+.4f} [{a['ci_low']:.4f}, {a['ci_high']:.4f}] at {ks[0]} and "
            f"{b['value']:+.4f} [{b['ci_low']:.4f}, {b['ci_high']:.4f}] at {ks[-1]} "
            f"(difference {b['value'] - a['value']:+.4f}); a near-normal gap inside one cohort cannot be a replication artefact.")

    return {"task": TASK, "n_pos": int(n_pos), "n_neg_distinct": int(n_neg), "r_values": [int(r) for r in r_values],
            "prevalences": list(prevalences), "constructions": table, "replication_effect": effects,
            "within_cohort_p2_gap": within, "published_comparison": published, "statements": statements,
            "mechanics": ("TPR@5% counts positives among the top int(0.05*N) records; N = n_pos + r*n_neg grows with "
                          "r while n_pos does not, so replication at native composition adds slots per positive. "
                          "At fixed prevalence the slots-per-positive ratio is 0.05/p for every r. AUROC is exactly "
                          "invariant to replicating negatives."),
            "reading_rep_r1": ("REP_r1 at native composition is the reporting fold itself and duplicates "
                               "outer_fold_all; it is scored at the official permutation count "
                               "(native_point_permutations) so the two rows can be read against each other; "
                               "the other constructions use point_permutations (recorded in every row's notes).")}


def write_summary(run_dir: Path | str, summary: dict[str, Any]) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / SUMMARY_FILE
    path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return path


def register(
    run_id: str,
    results: dict[str, list[ScalarResult]],
    *,
    model: str,
    objective: str,
    beta: Optional[float],
    split: str,
    seed: int,
    config_sha: str,
    policy: str,
    provisional: bool = False,
    registry_path: Optional[Path] = None,
    git_sha: Optional[str] = None,
    extra_notes: Optional[str] = None,
) -> list[dict[str, Any]]:
    """One registry row per ``(eval_set, ScalarResult)`` through ``report.register_scalar``.

    Every row's ``notes`` starts with ``task=S0.6 policy=<policy>`` (ARCHITECTURE.md
    notes convention). Called per eval set by the CLI as each finishes.
    """
    notes = f"task={TASK} policy={policy}"
    if extra_notes:
        notes += " " + extra_notes
    written = []
    for eval_set, scalars in results.items():
        for sc in scalars:
            row = report.register_scalar(run_id, model=model, objective=objective, beta=beta, split=split,
                                         seed=int(seed), config_sha=config_sha, eval_set=eval_set, result=sc,
                                         provisional=provisional, notes=notes, registry_path=registry_path,
                                         git_sha=git_sha)
            if row is not None:
                written.append(row)
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_prevalence(s: str) -> Optional[float]:
    return None if s.lower() in ("none", "native") else float(s)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Budget: ~20 CPU-hours per run dir at the defaults (~2.5 h wall at --n-jobs 8); rule 5 needs "
               "all 15 reporting run dirs. Rows are registered and the summary refreshed as each eval set finishes.")
    ap.add_argument("--run-id", required=True, help="run under --results-root whose preds_outer_fold_all.parquet is rescored")
    ap.add_argument("--results-root", default="results/runs")
    ap.add_argument("--registry-path", default=None, help="default results/registry.jsonl")
    ap.add_argument("--preds", default=None, help="a predictions parquet to use instead of the run's")
    ap.add_argument("--eval-name", default="outer_fold_all")
    ap.add_argument("--metadata", default=None,
                    help=f"metadata parquet to join near_normal_six from when the predictions lack it; default {DEFAULT_METADATA}")
    ap.add_argument("--r", type=int, action="append", default=None, help=f"repeatable; default {DEFAULT_R_VALUES}")
    ap.add_argument("--prevalence", action="append", default=None,
                    help="repeatable; 'none' = native composition; default none and 0.02")
    ap.add_argument("--within-r", type=int, action="append", default=None,
                    help=f"r values for the CODE-only P2 gap; default {DEFAULT_WITHIN_R_VALUES}; -1 to skip")
    ap.add_argument("--seed", type=int, default=None, help="default: the run's seed from run.json")
    ap.add_argument("--n-bootstrap", type=int, default=M.N_BOOTSTRAP)
    ap.add_argument("--ci-permutations", type=int, default=16)
    ap.add_argument("--point-permutations", type=int, default=10**3)
    ap.add_argument("--native-point-permutations", type=int, default=NATIVE_POINT_PERMUTATIONS,
                    help="point permutations for REP_r1 at native composition (the fold itself; official count)")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--published-redsii-tpr", type=float, default=None, help="published REDS-II TPR@5%% (never a default)")
    ap.add_argument("--published-elsa-tpr", type=float, default=None, help="published ELSA-Brasil TPR@5%% (never a default)")
    ap.add_argument("--compare-r", type=int, default=48, help="the r contrasted with r=1 in the summary")
    ap.add_argument("--no-register", action="store_true", help="write the summary only")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    results_root = Path(a.results_root)
    if not results_root.is_absolute():
        results_root = REPO_ROOT / results_root
    run_dir = results_root / a.run_id
    src = Path(a.preds) if a.preds else run_dir
    ctx = run_context(run_dir)
    seed = a.seed if a.seed is not None else ctx.get("seed")
    if seed is None:
        raise SystemExit("no seed: pass --seed or provide run.json")
    r_values = tuple(a.r) if a.r else DEFAULT_R_VALUES
    prevalences = tuple(_parse_prevalence(p) for p in a.prevalence) if a.prevalence else DEFAULT_PREVALENCES
    within = tuple(a.within_r) if a.within_r else DEFAULT_WITHIN_R_VALUES
    if within == (-1,):
        within = ()

    # Fail on a missing registry identity before any bootstrap, not after.
    on_eval_set: Optional[EvalSetCallback] = None
    n_rows = 0
    if not a.no_register:
        missing = [k for k in ("model", "objective", "split", "config_sha", "policy") if not ctx.get(k)]
        if missing:
            raise SystemExit(f"cannot register: run context lacks {missing} (config.yaml / run.json in {run_dir})")
        registry_path = Path(a.registry_path) if a.registry_path else None
        git_sha = R.git_sha()

        def on_eval_set(name: str, scalars: list[ScalarResult]) -> None:
            nonlocal n_rows
            rows = register(a.run_id, {name: scalars}, model=ctx["model"], objective=ctx["objective"],
                            beta=ctx["beta"], split=ctx["split"], seed=int(seed), config_sha=ctx["config_sha"],
                            policy=ctx["policy"], provisional=bool(ctx.get("provisional", False)),
                            registry_path=registry_path, git_sha=git_sha)
            n_rows += len(rows)
            if not a.quiet:
                print(f"[replication] {name}: {len(rows)} registry rows written")

    out = analysis(src, r_values, prevalences, within_r_values=within, eval_name=a.eval_name, seed=int(seed),
                   n_bootstrap=a.n_bootstrap, ci_permutations=a.ci_permutations,
                   point_permutations=a.point_permutations, native_point_permutations=a.native_point_permutations,
                   n_jobs=a.n_jobs, metadata_path=a.metadata,
                   published_redsii_tpr=a.published_redsii_tpr, published_elsa_tpr=a.published_elsa_tpr,
                   compare_r=a.compare_r, on_eval_set=on_eval_set, summary_dir=run_dir,
                   summary_extra=dict(run_id=a.run_id, policy=ctx.get("policy")), verbose=not a.quiet)
    if not a.quiet:
        for s in out["summary"]["statements"]:
            print("[replication] " + s)
        print(f"[replication] summary written to {run_dir / SUMMARY_FILE}")
        if not a.no_register:
            print(f"[replication] {n_rows} registry rows written for {a.run_id}")
    return 0


__all__ = [
    "TASK", "DEFAULT_R_VALUES", "DEFAULT_PREVALENCES", "DEFAULT_WITHIN_R_VALUES", "DEFAULT_METADATA",
    "NATIVE_POINT_PERMUTATIONS", "REPLICATION_INVARIANT", "SUMMARY_FILE",
    "Composition", "plan_composition", "plan_index", "replicated_size", "budget", "tpr_ceiling",
    "prevalence_tag", "eval_set_name", "rescore_with_replication", "score_replicated",
    "attach_partition_columns", "within_cohort_gap", "analysis", "summarise",
    "write_summary", "register", "run_context", "load_frame", "main",
]


if __name__ == "__main__":
    sys.exit(main())
