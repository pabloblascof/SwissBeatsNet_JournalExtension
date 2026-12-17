"""S1.8 -- duration-aware proxies: the internal numbers without the record-duration shortcut.

Why (``docs/journal/research/R5_sota_ecg.md``, F2). Inside CODE-15% the record
format carries the label. Records shorter than 8 s (the 7.3 s format, which
the anchor zero-pads to 9 s) are 4.50% positive; records of >= 8 s (almost
all 10.2 s, cropped) are 0.69% positive, a 6.5x ratio. The anchor scores
short negatives about +1.74 logits above long ones, close to log 6.5: it has
learned the prior. Every hidden test record is ~10 s, so no test record is
ever padded and the cue is constant within each test cohort. Every internal
proxy that mixes the two formats is inflated by it. This module offers two
ways out, both computed from one scored fold.

``L2_*`` -- long records only, at a fixed prevalence
    Only records with ``duration_s >= 8`` are used, rebuilt at exactly
    ``prevalence`` (2%). TPR@5% depends on prevalence (the >= 8 s stratum sits
    near 1% against ~3% for the whole fold), so a naive subset is not
    comparable to anything. Each set is therefore built the way P3 builds its
    arms, with P3's ``n_negatives_for``. When the stratum is richer than the
    target, a seeded subset of positives is kept; when it is poorer, a seeded
    subset of negatives. For p = 0.02 that means exactly 49 negatives per
    positive. This is done ``n_replicates`` times and reported as the mean
    over replicates. Two departures from P3. First, the positive count is the
    *floor* of what the negatives support, not the rounded value, so every
    frame sits at exactly the target. Second, the interval.
    P3's paired bootstrap resamples positives independently in each
    replicate. That is right for P3, whose replicates hold different positive
    subsets. Here the >= 8 s stratum is poorer than 2%, so every replicate
    holds *the same* positives, and independent resampling would average
    their noise away and understate the interval. The interval instead
    bootstraps the whole construction. Each bootstrap replicate resamples the
    positive and negative pools once (negatives within source for
    ``L2_all``, so the mix stays native), redraws the ``n_replicates``
    fixed-prevalence frames from them, and averages them (:func:`summarise`).

    * ``L2_all``: every >= 8 s positive against every >= 8 s negative, CODE-15%
      and PTB-XL pooled. When negatives are subsampled, each source's share is
      held at its native share (largest-remainder quotas).
    * ``L2_hard``: the same positives against CODE-15% negatives only. The
      test cohorts are Brazilian.
    * ``L2_P2_near_normal`` / ``L2_P2_abnormal`` (six-label definition) and
      ``L2_P2n_near_normal`` / ``L2_P2n_abnormal`` (``normal_ecg``): >= 8 s
      CODE-15% negatives plus the >= 8 s positives of that stratum, partitioned
      exactly as :func:`src.compass.p2_near_normal.partition` does. Under the
      six-label definition that leaves out SaMi-Trop, which has no six-label
      annotation.
    * ``L2_P2_gap`` / ``L2_P2n_gap`` (``delta_tpr_at_5``): ``tpr(abnormal) -
      tpr(near_normal)``, mirroring P2's paired, positive-equalised gap.
      Positives are equalised to ``n_eq`` per arm and share one negative
      subset of ``n_eq * (1-p)/p`` CODE-15% negatives per replicate, so both
      arms of the gap sit at 2%. The point is the mean over replicates of the
      mean over subsamples of the larger arm. The interval resamples the
      three pools once per bootstrap replicate and redraws every replicate
      from them. With one replicate this is P2's bootstrap.

``DA_*`` -- offset removal (R5's adjustment)
    The short-minus-long mean score difference among CODE-15% negatives is
    estimated on the **training-pool** predictions
    (``preds_train_pool_f<k>.parquet``), never on the reporting fold. PTB-XL
    negatives are all 10 s and would add a source contrast to the duration
    one, so only CODE-15% negatives count. That offset is subtracted from the
    score of every short record in the reporting fold, whatever its source:
    the shortcut is a response to the padded format, and SaMi-Trop records
    are padded too. ``outer_fold_all``, ``P2_near_normal``, ``P2_abnormal``
    and ``P2n_near_normal`` are then rescored, with P2's composition (all
    fold negatives plus the positive subgroup): ``DA_outer_fold_all``,
    ``DA_P2_near_normal``, ``DA_P2_abnormal``, ``DA_P2n_near_normal``. The
    interval is :func:`src.eval.report.metric_with_ci` on the adjusted frame,
    with the offset held fixed; its standard error on ~10^5 training-pool
    negatives is about 0.005 logits. Subtracting a constant cannot change a
    ranking *within* a stratum, so DA measures how much of a score's ranking
    across strata comes from the prior. It assumes the offset is additive and
    constant, which R5 checked for the anchor (training pool 1.738, reporting
    fold 1.739).

Every set is returned as :class:`~src.eval.report.ScalarResult` lists (tpr_at_5
and auroc; the gaps are delta_tpr_at_5). No frame is returned, so nothing
extra is written into a run directory. As with the S0.6 ``REP_*`` sets, every
frame is determined by ``preds_outer_fold_all.parquet`` (plus
``preds_train_pool_f<k>.parquet`` for DA), the run seed and the construction
here (:func:`fixed_prevalence_frames` rebuilds the L2 frames). Metrics go
through :mod:`src.eval.metrics` only. Intervals are 1000x by default
(project rule 5). A set whose positives fall below ``min_positives`` is
omitted, not reported.

The rows are filed under task S1.8 whichever run produced them
(``src/run.py::TASK_OF_PREFIX``), with the run's label policy in ``notes``.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from src.compass import p2_near_normal
from src.compass.p3_hard_negatives import n_negatives_for
from src.eval import metrics as M
from src.eval.report import ScalarResult, metric_with_ci, parallel_replicates

TASK = "S1.8"
#: Strata split, in seconds. Below it: CODE-15%'s 7.3 s format (and a handful of
#: shorter records), zero-padded by the anchor. At or above it: 10.2 s CODE-15%,
#: 10 s PTB-XL, and SaMi-Trop's long records.
LONG_SECONDS = 8.0
PREVALENCE = 0.02
N_REPLICATES = 5
#: Eval-set name prefixes this module produces.
PREFIXES = ("L2_", "DA_")
CODE, PTBXL = "CODE-15%", "PTB-XL"
METRICS = ("tpr_at_5", "auroc")
#: A training-pool stratum needs at least this many CODE-15% negatives for the
#: offset to be estimated.
MIN_OFFSET_NEGATIVES = 20


class LeakageError(AssertionError):
    """The offset would be estimated on records of the reporting fold (project rule 4)."""


# ---------------------------------------------------------------------------
# Strata and construction
# ---------------------------------------------------------------------------


def set_seed(seed: int, name: str) -> int:
    """A per-eval-set seed derived from the run seed.

    It is stable across processes: ``zlib.crc32`` is used rather than
    ``hash()``, which is salted per interpreter.
    """
    return int(np.random.SeedSequence([int(seed), zlib.crc32(name.encode("utf-8"))]).generate_state(1)[0])


def long_mask(df: pd.DataFrame, long_seconds: float = LONG_SECONDS) -> np.ndarray:
    """``duration_s >= long_seconds``. A missing duration is in neither stratum."""
    d = df["duration_s"].to_numpy(dtype=np.float64)
    return np.isfinite(d) & (d >= long_seconds)


def short_mask(df: pd.DataFrame, long_seconds: float = LONG_SECONDS) -> np.ndarray:
    """``duration_s < long_seconds``, the padded format. A missing duration is in neither stratum."""
    d = df["duration_s"].to_numpy(dtype=np.float64)
    return np.isfinite(d) & (d < long_seconds)


def n_positives_supported(n_neg: int, prevalence: float) -> int:
    """The largest positive count that ``n_neg`` negatives can hold at ``prevalence``.

    This is a floor, where P3's ``n_positives_for`` rounds, so that
    ``n_negatives_for(result) <= n_neg`` always holds and the frame can sit at
    the target exactly.
    """
    if not 0 < prevalence < 1:
        raise ValueError("prevalence must be in (0, 1)")
    k = int(math.floor(n_neg * prevalence / (1.0 - prevalence) + 1e-9))
    while k > 0 and n_negatives_for(k, prevalence) > n_neg:
        k -= 1
    return max(k, 0)


def _quota(counts: Sequence[int], n_take: int) -> list[int]:
    """Largest-remainder allocation of ``n_take`` across strata, proportional to ``counts``."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if n_take >= total:
        return counts.tolist()
    raw = counts * (n_take / total)
    q = np.floor(raw).astype(np.int64)
    for i in np.argsort(-(raw - q), kind="stable")[: n_take - int(q.sum())]:
        q[i] += 1
    return np.minimum(q, counts).tolist()


def _draw(idx: np.ndarray, n_take: int, rng: np.random.Generator,
          strata: Optional[np.ndarray] = None) -> np.ndarray:
    """Draw ``n_take`` entries of ``idx`` without replacement, sorted.

    Entries are drawn by position, so a bootstrap pool with repeated rows
    works. Returns all of ``idx`` when ``n_take`` covers it. With ``strata``
    (aligned with ``idx``), each stratum contributes its share of ``idx``.
    """
    idx = np.asarray(idx, dtype=np.int64)
    if n_take >= len(idx):
        return np.sort(idx)
    if strata is None:
        return np.sort(rng.choice(idx, size=n_take, replace=False))
    keys = np.unique(strata)
    groups = [idx[strata == key] for key in keys]
    parts = [g if q >= len(g) else rng.choice(g, size=q, replace=False)
             for g, q in zip(groups, _quota([len(g) for g in groups], n_take))]
    return np.sort(np.concatenate(parts))


def _resample(idx: np.ndarray, rng: np.random.Generator,
              strata: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """A bootstrap copy of the pool ``idx``, with replacement.

    With ``strata``, each stratum is resampled within itself, so the pool
    keeps its composition.
    """
    if strata is None:
        return rng.choice(idx, size=len(idx), replace=True), None
    keys = np.unique(strata)
    parts, labels = [], []
    for key in keys:
        g = idx[strata == key]
        parts.append(rng.choice(g, size=len(g), replace=True))
        labels.append(np.full(len(g), key, dtype=strata.dtype))
    return np.concatenate(parts), np.concatenate(labels)


def _by_source(df: pd.DataFrame, mask: np.ndarray) -> str:
    counts = df.loc[mask, "source"].value_counts().sort_index()
    return ", ".join(f"{s}={int(n)}" for s, n in counts.items()) or "none"


@dataclass
class Construction:
    """How one L2 set is built from a frame: the pools, how many of each, how many replicates.

    ``pos_pool`` / ``neg_pool`` are row positions of the available positives
    and negatives. ``neg_strata`` (aligned with ``neg_pool``) holds the
    negatives at their native mix. ``n_frames`` is the number of replicate
    frames; it is 1 when nothing is subsampled.
    """

    pos_pool: np.ndarray
    neg_pool: np.ndarray
    neg_strata: Optional[np.ndarray]
    n_pos: int
    n_neg: int
    n_frames: int
    attrs: dict[str, Any] = field(default_factory=dict)

    def draw(self, rng: np.random.Generator, pools: Optional[tuple] = None) -> np.ndarray:
        """Row positions of one frame, drawn from ``pools`` (a :meth:`resample`) or the original pools."""
        pos, neg, strata = pools if pools is not None else (self.pos_pool, self.neg_pool, self.neg_strata)
        return np.concatenate([_draw(pos, self.n_pos, rng), _draw(neg, self.n_neg, rng, strata)])

    def resample(self, rng: np.random.Generator) -> tuple:
        """Bootstrap copies of both pools; negatives within stratum."""
        pos, _ = _resample(self.pos_pool, rng)
        neg, strata = _resample(self.neg_pool, rng, self.neg_strata)
        return pos, neg, strata

    def point_frames(self, seed: int) -> list[np.ndarray]:
        """The replicate frames the point estimate averages over (row positions)."""
        rng = np.random.default_rng(seed)
        return [self.draw(rng) for _ in range(self.n_frames)]


def construct(
    df: pd.DataFrame,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    *,
    prevalence: float = PREVALENCE,
    n_replicates: int = N_REPLICATES,
    neg_strata: Optional[str] = None,
) -> Optional[Construction]:
    """The fixed-prevalence construction for ``df``'s ``pos_mask`` / ``neg_mask`` rows.

    If the rows are richer than the target, a subset of positives is kept
    (``n_positives_supported``), together with ``n_negatives_for`` of the
    negatives. If they are poorer, every positive is kept and the negatives
    are subsampled. ``neg_strata`` names a column whose native mix the
    negatives keep. Returns ``None`` when no frame can be built (no
    positives, no negatives, or too few negatives for even one positive).
    """
    pos_mask = np.asarray(pos_mask, dtype=bool)
    neg_mask = np.asarray(neg_mask, dtype=bool)
    if len(pos_mask) != len(df) or len(neg_mask) != len(df):
        raise ValueError("masks must align with df rows")
    if (pos_mask & neg_mask).any():
        raise ValueError("a row cannot be both a positive and a negative")
    pos_idx, neg_idx = np.flatnonzero(pos_mask), np.flatnonzero(neg_mask)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return None
    n_pos = min(len(pos_idx), n_positives_supported(len(neg_idx), prevalence))
    if n_pos == 0:
        return None
    n_neg = n_negatives_for(n_pos, prevalence)
    if n_neg > len(neg_idx):  # cannot happen by construction; the guard is for edited code
        raise AssertionError(f"need {n_neg} negatives, have {len(neg_idx)}")
    sub_pos, sub_neg = n_pos < len(pos_idx), n_neg < len(neg_idx)
    n_frames = n_replicates if (sub_pos or sub_neg) else 1
    strata = None if neg_strata is None else df[neg_strata].to_numpy()[neg_idx]
    attrs = dict(
        target_prevalence=float(prevalence), achieved_prevalence=n_pos / (n_pos + n_neg),
        n_pos=int(n_pos), n_neg=int(n_neg), n_pos_available=int(len(pos_idx)),
        negatives_available=int(len(neg_idx)),
        subsampled="positives" if sub_pos else ("negatives" if sub_neg else "none"),
        n_replicates=int(n_frames), neg_strata=neg_strata,
        collapsed_replicates=int(n_replicates) if (n_frames == 1 and n_replicates > 1) else None,
        pos_by_source=_by_source(df, pos_mask), neg_by_source=_by_source(df, neg_mask),
    )
    return Construction(pos_idx, neg_idx, strata, int(n_pos), int(n_neg), int(n_frames), attrs)


def fixed_prevalence_frames(
    df: pd.DataFrame,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    *,
    prevalence: float = PREVALENCE,
    n_replicates: int = N_REPLICATES,
    seed: int = 0,
    neg_strata: Optional[str] = None,
) -> list[pd.DataFrame]:
    """The replicate frames of :func:`construct`, as frames: the ones an L2 point estimate averages.

    Each frame carries a ``replicate`` column and the composition in
    ``attrs``. When nothing is subsampled, one frame stands for every
    replicate (``attrs['collapsed_replicates']``), as in P3. An empty list
    means the frame cannot be built.
    """
    cons = construct(df, pos_mask, neg_mask, prevalence=prevalence, n_replicates=n_replicates,
                     neg_strata=neg_strata)
    if cons is None:
        return []
    frames = []
    for r, idx in enumerate(cons.point_frames(seed)):
        f = df.iloc[np.sort(idx)].reset_index(drop=True)
        f["replicate"] = r
        f.attrs.update(cons.attrs)
        frames.append(f)
    return frames


def _frames_note(name: str, attrs: dict[str, Any], negatives: str, long_seconds: float) -> str:
    a = attrs
    s = (f"{name}: duration_s >= {long_seconds:g} s only; negatives={negatives}; mean over "
         f"{a['n_replicates']} replicate(s) at prevalence {a['achieved_prevalence']:.4f} "
         f"(target {a['target_prevalence']}); n_pos={a['n_pos']} of {a['n_pos_available']} positives "
         f"available ({a['pos_by_source']}); n_neg={a['n_neg']} of {a['negatives_available']} "
         f"negatives available ({a['neg_by_source']}); subsampled={a['subsampled']}")
    if a.get("neg_strata"):
        s += f" (negatives drawn at their native {a['neg_strata']} mix)"
    if a.get("collapsed_replicates"):
        s += f"; {a['collapsed_replicates']} replicates collapsed to 1 (identical frames)"
    return s + ("; interval: bootstrap of the whole construction (pools resampled, replicates redrawn "
                "and averaged)")


def _interval(reps: np.ndarray, point: float) -> tuple[float, float, Optional[str]]:
    """Return the 95% percentile interval of the finite replicates, widened minimally to contain the point.

    The note says when the interval was widened.
    """
    finite = reps[np.isfinite(reps)]
    if finite.size == 0:
        return float("nan"), float("nan"), None
    lo, hi = (float(v) for v in np.percentile(finite, [2.5, 97.5]))
    if lo <= point <= hi:
        return lo, hi, None
    return (min(lo, point), max(hi, point),
            f"percentile interval [{lo:.5f}, {hi:.5f}] did not contain the point estimate; extended to include it")


def _metric_fns(metric: str, point_permutations: int, ci_permutations: int) -> tuple[Callable, Callable]:
    if metric == "tpr_at_5":
        return (partial(M.challenge_score, num_permutations=point_permutations),
                partial(M.challenge_score, num_permutations=ci_permutations))
    if metric == "auroc":
        return M.auroc, M.auroc
    raise ValueError(f"unsupported metric {metric!r}")


def summarise(
    df: pd.DataFrame,
    cons: Construction,
    note: str,
    *,
    frame_seed: int,
    metrics: Sequence[str] = METRICS,
    n_bootstrap: int = M.N_BOOTSTRAP,
    seed: int = 0,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
) -> list[ScalarResult]:
    """Return the mean over replicate frames and its interval for each metric.

    Each bootstrap replicate resamples both pools once and redraws
    ``cons.n_frames`` frames from them; all metrics are scored on the same
    resamples. The point frames are ``cons.point_frames(frame_seed)``, the
    ones :func:`fixed_prevalence_frames` returns for that seed.
    """
    labels = df["label"].to_numpy(dtype=np.float64)
    scores = df["score"].to_numpy(dtype=np.float64)
    fns = [_metric_fns(m, point_permutations, ci_permutations) for m in metrics]
    frames = cons.point_frames(frame_seed)
    points = [float(np.mean([full(labels[i], scores[i]) for i in frames])) for full, _ in fns]

    def replicate(_b: int, rng: np.random.Generator) -> list[float]:
        pools = cons.resample(rng)
        idxs = [cons.draw(rng, pools) for _ in range(cons.n_frames)]
        out = []
        for _, cheap in fns:
            try:
                out.append(float(np.mean([cheap(labels[i], scores[i]) for i in idxs])))
            except ValueError:  # e.g. AUROC on a single-class replicate
                out.append(float("nan"))
        return out

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    reps = reps.reshape(-1, len(metrics))
    out = []
    a = cons.attrs
    for j, metric in enumerate(metrics):
        lo, hi, ext = _interval(reps[:, j], points[j])
        perm = (f"; point permutations={point_permutations}; ci permutations={ci_permutations}"
                if metric == "tpr_at_5" else "")
        out.append(ScalarResult(metric=metric, value=points[j], ci_low=lo, ci_high=hi,
                                n_pos=int(a["n_pos"]), n_total=int(a["n_pos"] + a["n_neg"]),
                                notes="; ".join(x for x in (note + perm, ext) if x),
                                extra={k: a[k] for k in ("achieved_prevalence", "n_pos", "n_neg", "subsampled",
                                                         "n_replicates")}))
    return out


# ---------------------------------------------------------------------------
# L2: long records at a fixed prevalence
# ---------------------------------------------------------------------------


def gap(
    df: pd.DataFrame,
    near_mask: np.ndarray,
    abn_mask: np.ndarray,
    neg_mask: np.ndarray,
    *,
    prevalence: float = PREVALENCE,
    n_replicates: int = N_REPLICATES,
    seed: int = 0,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_point_subsamples: int = 10,
    min_positives: int = 5,
    n_jobs: int = 1,
) -> Optional[tuple[float, float, float, dict[str, Any]]]:
    """Compute ``tpr(abnormal) - tpr(near_normal)`` at ``prevalence``, paired and positive-equalised.

    This is P2's gap (:func:`src.compass.p2_near_normal._bootstrap_gap`) with
    the negatives held at the target prevalence. ``n_eq`` is the smaller
    arm, capped by what the negatives support. Replicate ``r`` draws one
    subset of ``n_eq * (1-p)/p`` negatives shared by both arms. The point is
    the mean over replicates of the mean over subsamples of the positives,
    about ``n_point_subsamples`` draws in total. Each bootstrap replicate
    resamples the near-normal, abnormal and negative pools once, redraws
    every replicate from them, and averages the per-replicate differences.
    Returns ``(gap, lo, hi, detail)``, or ``None`` when ``n_eq <
    min_positives``.
    """
    labels = df["label"].to_numpy(dtype=np.float64)
    scores = df["score"].to_numpy(dtype=np.float64)
    near_idx, abn_idx = np.flatnonzero(near_mask), np.flatnonzero(abn_mask)
    neg_idx = np.flatnonzero(neg_mask)
    n_eq = min(len(near_idx), len(abn_idx), n_positives_supported(len(neg_idx), prevalence))
    if n_eq < max(1, min_positives):
        return None
    n_neg = n_negatives_for(n_eq, prevalence)
    n_rep = 1 if n_neg >= len(neg_idx) else n_replicates
    full = partial(M.challenge_score, num_permutations=point_permutations)
    cheap = partial(M.challenge_score, num_permutations=ci_permutations)

    def tpr(pos, neg, fn):
        idx = np.concatenate([pos, neg])
        return float(fn(labels[idx], scores[idx]))

    rng = np.random.default_rng(seed)
    neg_draws = [_draw(neg_idx, n_neg, rng) for _ in range(n_rep)]
    needs_sub = len(near_idx) > n_eq or len(abn_idx) > n_eq
    k = max(1, math.ceil(n_point_subsamples / n_rep)) if needs_sub else 1
    rng_pt = np.random.default_rng(seed + 10_007)
    per_rep = [float(np.mean([tpr(_draw(abn_idx, n_eq, rng_pt), nd, full) - tpr(_draw(near_idx, n_eq, rng_pt), nd, full)
                              for _ in range(k)])) for nd in neg_draws]
    point = float(np.mean(per_rep))
    auroc_gap = tpr(abn_idx, neg_idx, M.auroc) - tpr(near_idx, neg_idx, M.auroc)

    def replicate(_b: int, r: np.random.Generator) -> float:
        a_pool, _ = _resample(abn_idx, r)
        m_pool, _ = _resample(near_idx, r)
        n_pool, _ = _resample(neg_idx, r)
        vals = []
        for _ in range(n_rep):
            nd = _draw(n_pool, n_neg, r)
            vals.append(tpr(_draw(a_pool, n_eq, r), nd, cheap) - tpr(_draw(m_pool, n_eq, r), nd, cheap))
        return float(np.mean(vals))

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    lo, hi, ext = _interval(reps, point)
    detail = dict(n_eq=int(n_eq), n_neg=int(n_neg), n_near_normal=int(len(near_idx)),
                  n_abnormal=int(len(abn_idx)), negatives_available=int(len(neg_idx)),
                  n_replicates=int(n_rep), point_subsamples_per_replicate=int(k),
                  auroc_gap=float(auroc_gap), achieved_prevalence=n_eq / (n_eq + n_neg), interval_note=ext)
    return point, lo, hi, detail


def l2_sets(
    fold: pd.DataFrame,
    *,
    prevalence: float = PREVALENCE,
    n_replicates: int = N_REPLICATES,
    seed: int = 0,
    min_positives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_point_subsamples: int = 10,
    n_jobs: int = 1,
    long_seconds: float = LONG_SECONDS,
) -> dict[str, list[ScalarResult]]:
    """Build the ``L2_*`` scalars from one scored fold (see the module docstring).

    ``fold`` needs ``record``, ``source``, ``label`` (post-policy, 0/1),
    ``score`` and ``duration_s``. The P2 subgroup sets also need
    ``near_normal_six`` / ``normal_ecg``. Frames are seeded by
    ``set_seed(seed, name)``; intervals by ``seed``.
    """
    need = {"record", "source", "label", "score", "duration_s"}
    if not need <= set(fold.columns):
        print(f"[duration] L2_* needs columns {sorted(need - set(fold.columns))}; skipped")
        return {}
    long = fold[long_mask(fold, long_seconds)].reset_index(drop=True)
    if long.empty:
        print(f"[duration] no record with duration_s >= {long_seconds:g}; L2_* skipped")
        return {}
    lab = long["label"].to_numpy(dtype=np.float64)
    src = long["source"].to_numpy()
    pos, neg = lab == 1.0, lab == 0.0
    code_neg = neg & (src == CODE)
    pooled_neg = neg & np.isin(src, [CODE, PTBXL])
    specs = [("L2_all", pos, pooled_neg, "source", f"{CODE}+{PTBXL} pooled"),
             ("L2_hard", pos, code_neg, None, CODE)]
    gaps = []
    for definition in ("six", "normal_ecg"):
        col = p2_near_normal.NEAR_NORMAL_COLUMN[definition]
        if col not in long.columns:
            print(f"[duration] P2 definition {definition!r}: column {col!r} missing; L2 subgroup sets skipped")
            continue
        part = p2_near_normal.partition(long, definition)
        p = p2_near_normal.PREFIX[definition]
        neg_note = f"{CODE}; definition={definition}; n_unpartitioned_pos={int(part.unpartitioned_pos.sum())}"
        specs += [(f"L2_{p}_near_normal", part.near_normal_pos, code_neg, None, neg_note),
                  (f"L2_{p}_abnormal", part.abnormal_pos, code_neg, None, neg_note)]
        gaps.append((f"L2_{p}_gap", part, definition))

    kw = dict(n_bootstrap=n_bootstrap, seed=seed, ci_permutations=ci_permutations,
              point_permutations=point_permutations, n_jobs=n_jobs)
    out: dict[str, list[ScalarResult]] = {}
    for name, pm, nm, strata, negatives in specs:
        cons = construct(long, pm, nm, prevalence=prevalence, n_replicates=n_replicates, neg_strata=strata)
        if cons is None or cons.n_pos < min_positives:
            have = cons.n_pos if cons is not None else 0
            print(f"[duration] {name}: {have} positive(s) at prevalence {prevalence} "
                  f"(< min_positives={min_positives}); not reported")
            continue
        out[name] = summarise(long, cons, _frames_note(name, cons.attrs, negatives, long_seconds),
                              frame_seed=set_seed(seed, name), **kw)

    for name, part, definition in gaps:
        res = gap(long, part.near_normal_pos, part.abnormal_pos, code_neg, prevalence=prevalence,
                  n_replicates=n_replicates, seed=set_seed(seed, name), n_bootstrap=n_bootstrap,
                  ci_permutations=ci_permutations, point_permutations=point_permutations,
                  n_point_subsamples=n_point_subsamples, min_positives=min_positives, n_jobs=n_jobs)
        if res is None:
            print(f"[duration] {name}: fewer than {min_positives} positives per arm after equalising; "
                  "not reported")
            continue
        g, lo, hi, d = res
        note = (f"{name}: gap=tpr(abnormal)-tpr(near_normal) on duration_s >= {long_seconds:g} s records, "
                f"definition={definition}; {CODE} negatives shared by both arms (n_neg={d['n_neg']} of "
                f"{d['negatives_available']} per replicate), positives equalised to n_eq={d['n_eq']} per "
                f"arm (near_normal={d['n_near_normal']}, abnormal={d['n_abnormal']}), prevalence "
                f"{d['achieved_prevalence']:.4f} (target {prevalence}); mean over {d['n_replicates']} "
                f"replicate(s) x {d['point_subsamples_per_replicate']} positive subsample(s); paired "
                f"bootstrap of the whole construction; auroc_gap={d['auroc_gap']:.4f} (unequalised, all "
                f"long {CODE} negatives); point permutations={point_permutations}; "
                f"ci permutations={ci_permutations}")
        out[name] = [ScalarResult(
            metric="delta_tpr_at_5", value=g, ci_low=lo, ci_high=hi, n_pos=2 * d["n_eq"],
            n_total=2 * d["n_eq"] + d["n_neg"],
            notes="; ".join(x for x in (note, d["interval_note"]) if x), extra=d)]
    return out


# ---------------------------------------------------------------------------
# DA: training-pool duration offset removed
# ---------------------------------------------------------------------------


def training_offset(
    train: pd.DataFrame,
    *,
    long_seconds: float = LONG_SECONDS,
    fold_records: Optional[Iterable[str]] = None,
    reporting_fold: Optional[int] = None,
    min_negatives: int = MIN_OFFSET_NEGATIVES,
) -> Optional[dict[str, float]]:
    """Mean score of short minus long CODE-15% negatives in the training-pool frame ``train``.

    ``train`` needs ``source``, ``label``, ``score`` and ``duration_s``. The
    guards raise :class:`LeakageError` if any ``train`` record is one of
    ``fold_records`` (the reporting fold's records), or if its
    ``outer_fold`` column names ``reporting_fold``. Returns ``None`` when
    either stratum has fewer than ``min_negatives`` negatives.
    """
    need = {"source", "label", "score", "duration_s"}
    if not need <= set(train.columns):
        raise ValueError(f"training-pool frame lacks {sorted(need - set(train.columns))}")
    if fold_records is not None and "record" in train.columns:
        clash = train["record"].astype(str).isin(pd.Index(pd.Series(list(fold_records)).astype(str)))
        if clash.any():
            raise LeakageError(f"{int(clash.sum())} training-pool record(s) are in the reporting fold; "
                               "the duration offset must never be estimated on the reporting fold")
    if reporting_fold is not None and "outer_fold" in train.columns:
        n_bad = int((train["outer_fold"].to_numpy() == reporting_fold).sum())
        if n_bad:
            raise LeakageError(f"{n_bad} training-pool record(s) belong to reporting fold {reporting_fold}")
    neg = train[(train["source"].to_numpy() == CODE) & (train["label"].to_numpy(dtype=np.float64) == 0.0)]
    s, l_ = short_mask(neg, long_seconds), long_mask(neg, long_seconds)
    if s.sum() < min_negatives or l_.sum() < min_negatives:
        return None
    sc = neg["score"].to_numpy(dtype=np.float64)
    ms, ml = float(sc[s].mean()), float(sc[l_].mean())
    return {"offset": ms - ml, "mean_short": ms, "mean_long": ml,
            "n_short": int(s.sum()), "n_long": int(l_.sum())}


def adjusted(fold: pd.DataFrame, offset: float, long_seconds: float = LONG_SECONDS) -> pd.DataFrame:
    """Return ``fold`` with ``offset`` subtracted from every short record's score (``raw_score`` keeps the original)."""
    out = fold.copy()
    raw = out["score"].to_numpy(dtype=np.float64)
    out["raw_score"] = raw
    out["score"] = raw - float(offset) * short_mask(out, long_seconds)
    return out


def da_sets(
    fold: pd.DataFrame,
    train: pd.DataFrame,
    *,
    long_seconds: float = LONG_SECONDS,
    reporting_fold: Optional[int] = None,
    min_positives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    seed: int = 0,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
    train_source: str = "training-pool predictions",
) -> dict[str, list[ScalarResult]]:
    """Build the ``DA_*`` scalars: the fold rescored after the training-pool offset is removed.

    ``fold`` needs ``record``, ``source``, ``label``, ``score``,
    ``duration_s`` and the P2 definition columns. ``train`` is the training
    pool's scored frame (see :func:`training_offset`); the reporting fold is
    never used to estimate the offset.
    """
    need = {"record", "source", "label", "score", "duration_s"}
    if not need <= set(fold.columns):
        print(f"[duration] DA_* needs fold columns {sorted(need - set(fold.columns))}; skipped")
        return {}
    off = training_offset(train, long_seconds=long_seconds, fold_records=fold["record"],
                          reporting_fold=reporting_fold)
    if off is None:
        print(f"[duration] DA_*: fewer than {MIN_OFFSET_NEGATIVES} {CODE} training-pool negatives in a "
              "duration stratum; offset not estimable, skipped")
        return {}
    adj = adjusted(fold, off["offset"], long_seconds)
    n_short = int(short_mask(adj, long_seconds).sum())
    base = (f"offset removal (R5 F2): offset={off['offset']:.4f} logits = mean score of short "
            f"(duration_s < {long_seconds:g}) minus long {CODE} negatives of the training pool ({train_source}; "
            f"n_short={off['n_short']}, n_long={off['n_long']}), never the reporting fold; subtracted from "
            f"the {n_short} short records of the reporting fold (all sources); offset held fixed in the interval")
    frames: dict[str, tuple[pd.DataFrame, str]] = {"DA_outer_fold_all": (adj, "the whole reporting fold")}
    for definition, arms in (("six", ("near_normal", "abnormal")), ("normal_ecg", ("near_normal",))):
        col = p2_near_normal.NEAR_NORMAL_COLUMN[definition]
        if col not in adj.columns:
            print(f"[duration] DA P2 definition {definition!r}: column {col!r} missing; skipped")
            continue
        part = p2_near_normal.partition(adj, definition)
        p = p2_near_normal.PREFIX[definition]
        for arm in arms:
            pos = part.near_normal_pos if arm == "near_normal" else part.abnormal_pos
            if pos.sum() < min_positives:
                print(f"[duration] DA_{p}_{arm}: {int(pos.sum())} positives (< {min_positives}); not reported")
                continue
            mask = part.eval_near_normal if arm == "near_normal" else part.eval_abnormal
            frames[f"DA_{p}_{arm}"] = (adj[mask].reset_index(drop=True),
                                       f"{p}_{arm} composition: all fold negatives + {arm} positives "
                                       f"(definition={definition})")

    out: dict[str, list[ScalarResult]] = {}
    for name, (f, what) in frames.items():
        labels = f["label"].to_numpy(dtype=np.float64)
        scores = f["score"].to_numpy(dtype=np.float64)
        n_pos, n_total = int(labels.sum()), int(len(labels))
        if n_pos < max(1, min_positives) or n_pos == n_total:
            print(f"[duration] {name}: n_pos={n_pos} of {n_total}; not reported")
            continue
        rows = []
        for metric in METRICS:
            iv, ci_note = metric_with_ci(metric, labels, scores, n_bootstrap=n_bootstrap, seed=seed,
                                         ci_permutations=ci_permutations, point_permutations=point_permutations,
                                         n_jobs=n_jobs)
            if not np.isfinite(iv.value):
                continue
            rows.append(ScalarResult(metric=metric, value=float(iv.value), ci_low=float(iv.ci_low),
                                     ci_high=float(iv.ci_high), n_pos=n_pos, n_total=n_total,
                                     notes="; ".join(x for x in (f"{name}: {base}; frame={what}", ci_note) if x),
                                     extra=dict(off)))
        if rows:
            out[name] = rows
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def duration_sets(
    fold: pd.DataFrame,
    train: Optional[pd.DataFrame] = None,
    *,
    proxies: Sequence[str] = ("L2", "DA"),
    prevalence: float = PREVALENCE,
    n_replicates: int = N_REPLICATES,
    seed: int = 0,
    min_positives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
    reporting_fold: Optional[int] = None,
    long_seconds: float = LONG_SECONDS,
    train_source: str = "training-pool predictions",
) -> dict[str, list[ScalarResult]]:
    """Return ``L2_*`` (if ``"L2" in proxies``) and ``DA_*`` (if ``"DA"`` and ``train`` is given) for one fold.

    ``reporting_fold`` defaults to the fold's single ``outer_fold`` value when
    it has one. It feeds the training-pool leakage guard.
    """
    if reporting_fold is None and "outer_fold" in fold.columns:
        k = pd.unique(fold["outer_fold"])
        reporting_fold = int(k[0]) if len(k) == 1 else None
    kw = dict(seed=seed, min_positives=min_positives, n_bootstrap=n_bootstrap, ci_permutations=ci_permutations,
              point_permutations=point_permutations, n_jobs=n_jobs, long_seconds=long_seconds)
    out: dict[str, list[ScalarResult]] = {}
    if "L2" in proxies:
        out.update(l2_sets(fold, prevalence=prevalence, n_replicates=n_replicates, **kw))
    if "DA" in proxies:
        if train is None:
            print("[duration] DA_* needs the training-pool predictions; skipped")
        else:
            out.update(da_sets(fold, train, reporting_fold=reporting_fold, train_source=train_source, **kw))
    return out


def is_duration_set(eval_set: str) -> bool:
    return eval_set.startswith(PREFIXES)


__all__ = ["Construction", "LONG_SECONDS", "LeakageError", "METRICS", "N_REPLICATES", "PREFIXES", "PREVALENCE",
           "TASK", "adjusted", "construct", "da_sets", "duration_sets", "fixed_prevalence_frames", "gap",
           "is_duration_set", "l2_sets", "long_mask", "n_positives_supported", "set_seed", "short_mask",
           "summarise", "training_offset"]
