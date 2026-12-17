"""S1.9 -- provenance-clean duration-aware frames and patient-cluster intervals, from one scored fold.

Why (DECISIONS.md D-052 items 2 and 3; ``docs/journal/AUDIT_2026-10-06.md``,
sections *readout* and *metrics*). Two weaknesses of the S1.8 read-out:

1. The "ELSA-like" co-primary ``L2_P2n_near_normal`` scores >= 8 s
   ``normal_ecg`` positives against >= 8 s CODE-15% negatives. Its positives
   are 33-49% SaMi-Trop, a corpus that is 100% positive and never appears
   among the negatives, so part of what the frame rewards is telling SaMi-Trop
   from CODE-15% (project constraint 3). ELSA-Brasil has no such contrast.
2. Every interval resamples records. CODE-15% patients have repeat exams in
   one fold (about 69% of the positive records of a fold belong to a patient
   with more than one), so record-level intervals are too narrow.

This module adds, without touching :mod:`src.compass.duration`:

``L2_P2n_code_near_normal`` (``tpr_at_5``, ``auroc``)
    The ``L2_P2n_near_normal`` frame with its positives restricted to
    CODE-15%: >= 8 s CODE-15% ``normal_ecg`` positives against >= 8 s CODE-15%
    negatives at 2%, 5 replicates. Built by :func:`src.compass.duration.construct`
    and summarised by :func:`src.compass.duration.summarise`, frames seeded by
    ``duration.set_seed(seed, name)`` and the interval by ``seed``: the S1.8
    scheme exactly. This is the provenance-clean ELSA analogue.
``L2_P2_code_near_normal``
    The same restriction under the six-label definition. SaMi-Trop has no
    six-label annotation, so :func:`src.compass.p2_near_normal.partition`
    already leaves it out and ``L2_P2_near_normal`` is CODE-only: the
    restricted frame would duplicate it record for record. It is emitted only
    when the restriction removes at least one positive, and otherwise a log
    line says why it is absent.
``L2_P3_hard_negatives`` / ``L2_P3_easy_negatives`` (``tpr_at_5``, ``auroc``), ``L2_P3_gap`` (``delta_tpr_at_5``)
    P3 (:mod:`src.compass.p3_hard_negatives`) on >= 8 s records at 2%: every
    >= 8 s positive against >= 8 s CODE-15% negatives (hard) and >= 8 s PTB-XL
    negatives (easy). The PTB-XL supply (~4.3k per fold) caps the positives, so
    both arms of a replicate share one seeded positive subset of
    ``n_positives_supported(min(n_hard, n_easy))`` and each arm draws that
    many times 49 negatives. The gap is ``tpr(easy) - tpr(hard)``, as P3's. The
    hard arm differs from ``L2_hard`` only in that positive subsample; it is
    registered because the gap is defined on it. The point averages
    :data:`N_POINT_SUBSAMPLES` frames (one 88-positive frame has a Monte-Carlo
    SD of ~0.04 in TPR@5%). Interval: the whole construction is bootstrapped,
    as in :func:`src.compass.duration.gap` (the three pools resampled once per
    replicate, ``n_replicates`` frames redrawn); like ``gap``'s, the point
    averages more subsamples than a replicate does.
``L2_P5_worst_group`` / ``L2_P5_mean_group`` (``tpr_at_5``), ``L2_P5_gap`` (``delta_tpr_at_5``)
    P5 (:mod:`src.compass.p5_worst_group`) on >= 8 s records: groups
    ``abnormality|age_band|sex``, the same eligibility rule
    (:func:`~src.compass.p5_worst_group.eligible_mask`), and **CODE-15%
    negatives only**, as every S1.8 subgroup frame (``L2_hard``,
    ``L2_P2_*``): PTB-XL negatives would bring back the geography contrast that
    P3 measures. Each eligible group is rebuilt at 2% with
    :func:`src.compass.duration.construct` (raw P5 scores each group at its
    native prevalence, which varies across groups; at the >= 8 s stratum's
    ~0.6% it would not be comparable to any other L2 set). A group whose
    construction keeps fewer than ``min_positives`` positives is dropped and
    counted. SaMi-Trop positives carry no six-label flag (``unknown``) and
    meet no CODE-15% negative, so their groups are never eligible. A group's
    point averages :data:`N_POINT_SUBSAMPLES` frames. The worst group is
    re-identified in every bootstrap replicate; each replicate resamples every
    group's two pools and redraws ``n_replicates`` frames. Expect a floor: at
    >= 8 s and 2% the abnormal groups hold 5-20 positives, so the worst group
    is often scored on five.
``outer_fold_all_pcb``, ``L2_P2_near_normal_pcb`` (part ``pcb``); ``L2_P2n_near_normal_pcb``, ``L2_P2n_code_near_normal_pcb`` (part ``pcb_n``) (``tpr_at_5``, ``auroc``)
    The point estimate of the record-level set (``outer_fold_all``,
    ``L2_P2_near_normal``, ``L2_P2n_near_normal``, ``L2_P2n_code_near_normal``),
    recomputed with the same construction, frames and scorer (it equals the
    registered record-level value), with a **patient-cluster bootstrap**
    interval: patients are drawn with replacement and every record of a drawn
    patient enters the replicate. For ``outer_fold_all`` patients are
    stratified by whether any of their records is positive (no patient
    carries both labels under the default policy; a mixed patient is a
    positive-stratum cluster). For an L2 frame the positive and negative pools
    are each resampled by patient, the 2% construction is re-derived from the
    resampled pool sizes (all resampled positives kept when the negatives
    support them, 49 negatives per positive) and the replicate frames are
    redrawn and averaged. Part ``pcb_n`` was added after review (D-052 item 3
    asks for a patient-cluster interval on headline numbers, and item 2 makes
    ``L2_P2n_code_near_normal`` the co-primary); ``L2_P2n_code_near_normal_pcb``
    exists exactly when ``L2_P2n_code_near_normal`` does.

Scoring. ``tpr_at_5`` points and replicates of the new frames use
:func:`src.eval.metrics.challenge_score_fast`: the organisers' scorer, run with
its full permutation count only when ties can change the result and with one
permutation otherwise, bit for bit the same value (``tests/test_metrics_utility.py``).
That is what makes a ``10**4``-permutation point on a 73k-record fold
affordable for ~650 runs. ``L2_P2n_code_near_normal`` goes through
:func:`src.compass.duration.summarise` unchanged. Every row's ``notes`` gives
the permutation counts.

Every interval is 1000x by default (project rule 5). Metrics come from
:mod:`src.eval.metrics` only. Nothing is written to disk here.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from src.compass import duration as D
from src.compass import p2_near_normal, p5_worst_group
from src.compass.p3_hard_negatives import n_negatives_for
from src.eval import metrics as M
from src.eval.report import ScalarResult, parallel_replicates

TASK = "S1.9"
CODE, PTBXL = D.CODE, D.PTBXL
METRICS = ("tpr_at_5", "auroc")
PCB_SUFFIX = "_pcb"
#: The record-level eval sets that get a patient-cluster twin ``<name>_pcb``, by part. ``pcb_n`` (the
#: normal-ECG near-normal frames, including the provenance-clean co-primary) was added after review.
PCB_PARTS = {"pcb": ("outer_fold_all", "L2_P2_near_normal"),
             "pcb_n": ("L2_P2n_near_normal", "L2_P2n_code_near_normal")}
PCB_BASES = tuple(b for bases in PCB_PARTS.values() for b in bases)
#: The eval sets of each part (``L2_P2_code_near_normal`` only when it differs from ``L2_P2_near_normal``).
PART_SETS = {"code": ("L2_P2n_code_near_normal", "L2_P2_code_near_normal"),
             "P3": ("L2_P3_hard_negatives", "L2_P3_easy_negatives", "L2_P3_gap"),
             "P5": ("L2_P5_worst_group", "L2_P5_mean_group", "L2_P5_gap"),
             **{part: tuple(f"{b}{PCB_SUFFIX}" for b in bases) for part, bases in PCB_PARTS.items()}}
PARTS = tuple(PART_SETS)
#: Every eval set this module can produce.
EVAL_SETS = tuple(s for sets in PART_SETS.values() for s in sets)
#: Record-level L2 near-normal frames by name -> P2 definition (``src.compass.duration.l2_sets``'s), and
#: their CODE-15%-only restrictions (:func:`code_near_normal_sets`).
L2_NEAR_NORMAL = {f"L2_{p}_near_normal": d for d, p in p2_near_normal.PREFIX.items()}
L2_CODE_NEAR_NORMAL = {f"L2_{p}_code_near_normal": d for d, p in p2_near_normal.PREFIX.items()}
#: Point frames of the subsampled L2_P3 / L2_P5 constructions (their bootstrap replicates use ``n_replicates``).
N_POINT_SUBSAMPLES = 50
FAST_NOTE = "scorer=challenge_score_fast (official scorer; all permutations only when ties can change the result)"


def is_provenance_set(eval_set: str) -> bool:
    return eval_set in EVAL_SETS


def _fast(num_permutations: int) -> Callable:
    return partial(M.challenge_score_fast, num_permutations=int(num_permutations))


def _fns(metric: str, point_permutations: int, ci_permutations: int) -> tuple[Callable, Callable]:
    if metric == "tpr_at_5":
        return _fast(point_permutations), _fast(ci_permutations)
    if metric == "auroc":
        return M.auroc, M.auroc
    raise ValueError(f"unsupported metric {metric!r}")


def _safe(fn: Callable, labels: np.ndarray, scores: np.ndarray) -> float:
    try:
        return float(fn(labels, scores))
    except ValueError:  # e.g. AUROC on a single-class replicate
        return float("nan")


def _percentiles(reps: np.ndarray) -> np.ndarray:
    """Columnwise 95% percentile interval over finite replicates (NaN where none); a 1-D input is one column."""
    reps = np.asarray(reps, dtype=float)
    reps = reps.reshape(-1, 1) if reps.ndim == 1 else reps
    lo, hi = np.full(reps.shape[1], np.nan), np.full(reps.shape[1], np.nan)
    for j in range(reps.shape[1]):
        f = reps[:, j][np.isfinite(reps[:, j])]
        if f.size:
            lo[j], hi[j] = np.percentile(f, [2.5, 97.5])
    return np.stack([lo, hi])


def _contain(point: float, lo: float, hi: float) -> tuple[float, float, Optional[str]]:
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= point <= hi:
        return lo, hi, None
    return (min(lo, point), max(hi, point),
            f"percentile interval [{lo:.5f}, {hi:.5f}] did not contain the point estimate; extended to include it")


def _long(fold: pd.DataFrame, long_seconds: float) -> pd.DataFrame:
    return fold[D.long_mask(fold, long_seconds)].reset_index(drop=True)


def _perm_note(point_permutations: int, ci_permutations: int) -> str:
    return f"point permutations={point_permutations}; ci permutations={ci_permutations}"


# ---------------------------------------------------------------------------
# (a) CODE-only near-normal frames
# ---------------------------------------------------------------------------


def code_near_normal_sets(
    fold: pd.DataFrame,
    *,
    prevalence: float = D.PREVALENCE,
    n_replicates: int = D.N_REPLICATES,
    seed: int = 0,
    min_positives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
    long_seconds: float = D.LONG_SECONDS,
) -> dict[str, list[ScalarResult]]:
    """``L2_P2n_code_near_normal`` (and ``L2_P2_code_near_normal`` when it is not a duplicate)."""
    long = _long(fold, long_seconds)
    if long.empty:
        return {}
    out: dict[str, list[ScalarResult]] = {}
    for definition in ("normal_ecg", "six"):
        built = _near_normal_construction(long, definition, code_only=True, prevalence=prevalence,
                                          n_replicates=n_replicates, min_positives=min_positives,
                                          long_seconds=long_seconds)
        if built is None:
            continue
        name, cons, note = built
        out[name] = D.summarise(long, cons, note, frame_seed=D.set_seed(seed, name), n_bootstrap=n_bootstrap,
                                seed=seed, ci_permutations=ci_permutations, point_permutations=point_permutations,
                                n_jobs=n_jobs)
    return out


def _near_normal_construction(
    long: pd.DataFrame,
    definition: str,
    *,
    code_only: bool,
    prevalence: float,
    n_replicates: int,
    min_positives: int,
    long_seconds: float,
) -> Optional[tuple[str, D.Construction, str]]:
    """``(name, construction, frames note)`` of an L2 near-normal frame on the >= 8 s records ``long``.

    ``code_only=False``: ``L2_<p>_near_normal`` exactly as :func:`src.compass.duration.l2_sets` builds it.
    ``code_only=True``: ``L2_<p>_code_near_normal``, its positives restricted to CODE-15% (``None``, with a
    log line, when that removes no positive and the frame would duplicate ``L2_<p>_near_normal``). ``None``
    also when the column is missing or fewer than ``min_positives`` positives remain.
    """
    p = p2_near_normal.PREFIX[definition]
    base = f"L2_{p}_near_normal"
    name = f"L2_{p}_code_near_normal" if code_only else base
    col = p2_near_normal.NEAR_NORMAL_COLUMN[definition]
    if col not in long.columns:
        print(f"[provenance] {name}: column {col!r} missing; skipped")
        return None
    lab = long["label"].to_numpy(dtype=np.float64)
    src = long["source"].to_numpy()
    code_neg = (lab == 0.0) & (src == CODE)
    part = p2_near_normal.partition(long, definition)
    if code_only:
        pos = part.near_normal_pos & (src == CODE)
        n_dropped = int(part.near_normal_pos.sum() - pos.sum())
        if n_dropped == 0:
            print(f"[provenance] {name}: every {base} positive is already {CODE} "
                  f"({int(pos.sum())} positives); identical to {base}, not reported")
            return None
        negatives = (f"{CODE}; definition={definition}; positives restricted to {CODE} "
                     f"({n_dropped} non-{CODE} near-normal positive(s) of {base} left out)")
    else:
        pos = part.near_normal_pos
        negatives = f"{CODE}; definition={definition}; n_unpartitioned_pos={int(part.unpartitioned_pos.sum())}"
    cons = D.construct(long, pos, code_neg, prevalence=prevalence, n_replicates=n_replicates)
    if cons is None or cons.n_pos < min_positives:
        have = cons.n_pos if cons is not None else 0
        print(f"[provenance] {name}: {have} positive(s) (< min_positives={min_positives}); not reported")
        return None
    return name, cons, D._frames_note(name, cons.attrs, negatives, long_seconds)


# ---------------------------------------------------------------------------
# (b) L2 versions of P3 and P5
# ---------------------------------------------------------------------------


def l2_p3_sets(
    fold: pd.DataFrame,
    *,
    prevalence: float = D.PREVALENCE,
    n_replicates: int = D.N_REPLICATES,
    seed: int = 0,
    min_positives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
    long_seconds: float = D.LONG_SECONDS,
    metrics: Sequence[str] = METRICS,
    n_point_subsamples: int = N_POINT_SUBSAMPLES,
) -> dict[str, list[ScalarResult]]:
    """``L2_P3_hard_negatives``, ``L2_P3_easy_negatives`` and ``L2_P3_gap`` (module docstring).

    The point averages ``n_point_subsamples`` frames, each bootstrap replicate
    ``n_replicates`` (as :func:`src.compass.duration.gap`, whose point also
    averages more subsamples than its replicates): with 88 of ~330 positives
    per frame, one frame's TPR@5% has a Monte-Carlo SD of ~0.04, so a
    five-frame point would carry noise comparable to the gap's interval.
    """
    long = _long(fold, long_seconds)
    if long.empty:
        return {}
    lab = long["label"].to_numpy(dtype=np.float64)
    src = long["source"].to_numpy()
    scores = long["score"].to_numpy(dtype=np.float64)
    pos = np.flatnonzero(lab == 1.0)
    pools = {"hard": np.flatnonzero((lab == 0.0) & (src == CODE)),
             "easy": np.flatnonzero((lab == 0.0) & (src == PTBXL))}
    if len(pos) == 0 or any(len(v) == 0 for v in pools.values()):
        print("[provenance] L2_P3_*: a pool is empty (positives, CODE-15% or PTB-XL >= 8 s negatives); skipped")
        return {}
    n_pos = min(len(pos), *(D.n_positives_supported(len(v), prevalence) for v in pools.values()))
    if n_pos < max(1, min_positives):
        print(f"[provenance] L2_P3_*: {n_pos} positive(s) (< min_positives={min_positives}); not reported")
        return {}
    n_neg = n_negatives_for(n_pos, prevalence)
    varies = n_pos < len(pos) or any(n_neg < len(v) for v in pools.values())
    n_frames = n_replicates if varies else 1
    n_point = max(n_frames, int(n_point_subsamples)) if varies else 1
    arms = ("hard", "easy")
    fns = [_fns(m, point_permutations, ci_permutations) for m in metrics]

    def scored(rng, pos_pool, arm_pools, which: int, n: int) -> list[float]:
        """Per (arm, metric) mean over ``n`` frames; the two arms of a frame share one positive draw."""
        acc = np.zeros((len(arms), len(metrics)))
        for _ in range(n):
            p = D._draw(pos_pool, n_pos, rng)
            for a, arm in enumerate(arms):
                idx = np.concatenate([p, D._draw(arm_pools[arm], n_neg, rng)])
                for j, fpair in enumerate(fns):
                    acc[a, j] += _safe(fpair[which], lab[idx], scores[idx])
        return (acc / n).ravel().tolist()

    point = np.asarray(scored(np.random.default_rng(D.set_seed(seed, "L2_P3")), pos, pools, 0, n_point))

    def replicate(_b: int, rng: np.random.Generator) -> list[float]:
        p_pool, _ = D._resample(pos, rng)
        a_pools = {arm: D._resample(v, rng)[0] for arm, v in pools.items()}
        return scored(rng, p_pool, a_pools, 1, n_frames)

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    reps = reps.reshape(-1, len(arms) * len(metrics))
    ivals = _percentiles(reps)
    perm = _perm_note(point_permutations, ci_permutations)
    common = (f"duration_s >= {long_seconds:g} s only; n_pos={n_pos} of {len(pos)} positives available "
              f"({D._by_source(long, lab == 1.0)}), one positive subset per replicate shared by both arms; "
              f"n_neg={n_neg} per arm of {len(pools['hard'])} {CODE} (hard) / {len(pools['easy'])} {PTBXL} "
              f"(easy) available; prevalence {n_pos / (n_pos + n_neg):.4f} (target {prevalence}); point: mean "
              f"over {n_point} frame(s); interval: bootstrap of the whole construction (pools resampled, "
              f"{n_frames} frame(s) redrawn and averaged per replicate)")
    out: dict[str, list[ScalarResult]] = {}
    for a, arm in enumerate(arms):
        name = f"L2_P3_{arm}_negatives"
        rows = []
        for j, metric in enumerate(metrics):
            k = a * len(metrics) + j
            lo, hi, ext = _contain(float(point[k]), float(ivals[0, k]), float(ivals[1, k]))
            note = f"{name}: negatives={CODE if arm == 'hard' else PTBXL}; {common}"
            if metric == "tpr_at_5":
                note += f"; {perm}; {FAST_NOTE}"
            rows.append(ScalarResult(metric=metric, value=float(point[k]), ci_low=lo, ci_high=hi, n_pos=int(n_pos),
                                     n_total=int(n_pos + n_neg), notes="; ".join(x for x in (note, ext) if x),
                                     extra=dict(n_pos=int(n_pos), n_neg=int(n_neg), n_replicates=int(n_frames),
                                               n_point_frames=int(n_point))))
        out[name] = rows
    if "tpr_at_5" in metrics:
        j = list(metrics).index("tpr_at_5")
        h, e = j, len(metrics) + j
        g = float(point[e] - point[h])
        gl, gh = _percentiles(reps[:, e] - reps[:, h])[:, 0]
        lo, hi, ext = _contain(g, float(gl), float(gh))
        note = (f"L2_P3_gap: gap=tpr(easy: {PTBXL} negatives)-tpr(hard: {CODE} negatives), paired on positives "
                f"(hard={point[h]:.4f}, easy={point[e]:.4f}); {common}; {perm}; {FAST_NOTE}")
        out["L2_P3_gap"] = [ScalarResult(metric="delta_tpr_at_5", value=g, ci_low=lo, ci_high=hi, n_pos=int(n_pos),
                                         n_total=int(n_pos + 2 * n_neg),
                                         notes="; ".join(x for x in (note, ext) if x))]
    return out


def l2_p5_sets(
    fold: pd.DataFrame,
    *,
    prevalence: float = D.PREVALENCE,
    n_replicates: int = D.N_REPLICATES,
    seed: int = 0,
    min_positives: int = 5,
    min_negatives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
    long_seconds: float = D.LONG_SECONDS,
    n_point_subsamples: int = N_POINT_SUBSAMPLES,
) -> dict[str, list[ScalarResult]]:
    """``L2_P5_worst_group``, ``L2_P5_mean_group`` and ``L2_P5_gap`` (module docstring).

    A group's point averages ``n_point_subsamples`` frames (one when nothing
    is subsampled), each bootstrap replicate ``n_replicates``, as in
    :func:`l2_p3_sets`.
    """
    long = _long(fold, long_seconds)
    if long.empty:
        return {}
    lab = long["label"].to_numpy(dtype=np.float64)
    src = long["source"].to_numpy()
    sub = long[(lab == 1.0) | ((lab == 0.0) & (src == CODE))].reset_index(drop=True)
    labels = sub["label"].to_numpy(dtype=np.float64)
    scores = sub["score"].to_numpy(dtype=np.float64)
    grp = p5_worst_group.groups(sub)
    keep, counts = p5_worst_group.eligible_mask(labels, grp, min_positives=min_positives,
                                                 min_negatives=min_negatives)
    cons: dict[str, D.Construction] = {}
    too_few_at_prevalence = []
    for g in np.unique(grp[keep]):
        gm = grp == g
        c = D.construct(sub, gm & (labels == 1.0), gm & (labels == 0.0), prevalence=prevalence,
                        n_replicates=n_replicates)
        if c is None or c.n_pos < min_positives:
            too_few_at_prevalence.append(str(g))
            continue
        cons[str(g)] = c
    if not cons:
        print("[provenance] L2_P5_*: no eligible group; not reported")
        return {}
    names = sorted(cons)
    full, cheap = _fast(point_permutations), _fast(ci_permutations)

    def group_value(c: D.Construction, frames: list[np.ndarray], fn) -> float:
        return float(np.mean([_safe(fn, labels[i], scores[i]) for i in frames]))

    def point_frames(c: D.Construction, g: str) -> list[np.ndarray]:
        rng = np.random.default_rng(D.set_seed(seed, f"L2_P5_worst_group|{g}"))
        return [c.draw(rng) for _ in range(max(c.n_frames, int(n_point_subsamples)) if c.n_frames > 1 else 1)]

    per_group = {g: group_value(cons[g], point_frames(cons[g], g), full) for g in names}

    def summary(vals: dict[str, float]) -> tuple[float, str, float]:
        finite = {g: v for g, v in vals.items() if np.isfinite(v)}
        if not finite:
            return float("nan"), "", float("nan")
        w = min(finite, key=finite.__getitem__)
        return finite[w], w, float(np.mean(list(finite.values())))

    worst, wname, mean = summary(per_group)
    if not wname:
        print("[provenance] L2_P5_*: no group could be scored; not reported")
        return {}

    def replicate(_b: int, rng: np.random.Generator) -> tuple[float, float, float]:
        vals = {}
        for g in names:
            c = cons[g]
            pools = c.resample(rng)
            vals[g] = group_value(c, [c.draw(rng, pools) for _ in range(c.n_frames)], cheap)
        wb, _, mb = summary(vals)
        return wb, mb, mb - wb

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float).reshape(-1, 3)
    ivals = _percentiles(reps)
    n_excl = counts["n_groups"] - counts["n_eligible"]
    common = (f"duration_s >= {long_seconds:g} s only; negatives={CODE} only; groups=abnormality|age_band|sex "
              f"(no source); {len(names)} group(s) scored, each rebuilt at prevalence {prevalence} with the L2 "
              f"construction (point: mean over up to {n_point_subsamples} frames; replicates: {n_replicates}); {n_excl} group(s) ineligible "
              f"({counts['n_too_few_negatives']} lacking >={min_negatives} negatives, "
              f"{counts['n_too_few_positives']} lacking >={min_positives} positives)"
              + (f", {len(too_few_at_prevalence)} with < {min_positives} positives at the target prevalence "
                 f"({', '.join(too_few_at_prevalence)})" if too_few_at_prevalence else "")
              + "; interval: every group's pools resampled and frames redrawn, worst group re-identified per "
                f"replicate; {_perm_note(point_permutations, ci_permutations)}; {FAST_NOTE}")
    wc = cons[wname]
    n_pos_all = int(sum(cons[g].n_pos for g in names))
    n_total_all = int(sum(cons[g].n_pos + cons[g].n_neg for g in names))
    extra = {"worst_group": wname, "per_group": per_group, "eligibility": counts}
    out = {}
    for k, (name, metric, value, n_pos, n_total, lead) in enumerate((
            ("L2_P5_worst_group", "tpr_at_5", worst, wc.n_pos, wc.n_pos + wc.n_neg, f"worst_group={wname}"),
            ("L2_P5_mean_group", "tpr_at_5", mean, n_pos_all, n_total_all, "unweighted mean over groups"),
            ("L2_P5_gap", "delta_tpr_at_5", mean - worst, n_pos_all, n_total_all,
             f"gap=mean-worst; worst_group={wname}"))):
        lo, hi, ext = _contain(float(value), float(ivals[0, k]), float(ivals[1, k]))
        out[name] = [ScalarResult(metric=metric, value=float(value), ci_low=lo, ci_high=hi, n_pos=int(n_pos),
                                  n_total=int(n_total), notes="; ".join(x for x in (f"{name}: {lead}; {common}", ext)
                                                                       if x), extra=extra)]
    return out


# ---------------------------------------------------------------------------
# (c) patient-cluster bootstrap
# ---------------------------------------------------------------------------


@dataclass
class Clusters:
    """Row positions grouped by patient: ``members[starts[c]:starts[c] + sizes[c]]`` are patient ``c``'s rows."""

    members: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray

    @property
    def n(self) -> int:
        return len(self.sizes)


def clusters(idx: np.ndarray, keys: np.ndarray) -> Clusters:
    """Group the row positions ``idx`` by ``keys`` (aligned with ``idx``)."""
    idx = np.asarray(idx, dtype=np.int64)
    keys = np.asarray(keys)
    if len(idx) != len(keys):
        raise ValueError("keys must align with idx")
    if len(idx) == 0:
        return Clusters(idx, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    _, inv = np.unique(keys, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    sizes = np.bincount(inv).astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    return Clusters(idx[order], starts, sizes)


def cluster_resample(cl: Clusters, rng: np.random.Generator) -> np.ndarray:
    """A cluster bootstrap copy: ``cl.n`` patients drawn with replacement, every row of each drawn patient."""
    if cl.n == 0:
        return np.zeros(0, dtype=np.int64)
    pick = rng.integers(0, cl.n, size=cl.n)
    sz, st = cl.sizes[pick], cl.starts[pick]
    offsets = np.arange(int(sz.sum()), dtype=np.int64) - np.repeat(np.cumsum(sz) - sz, sz)
    return cl.members[np.repeat(st, sz) + offsets]


def _patients(df: pd.DataFrame) -> np.ndarray:
    if "patient_key" not in df.columns:
        raise ValueError("the patient-cluster bootstrap needs a 'patient_key' column")
    keys = df["patient_key"]
    if keys.isna().any():
        raise ValueError(f"{int(keys.isna().sum())} record(s) without a patient_key")
    return keys.astype(str).to_numpy()


def pcb_frame(
    df: pd.DataFrame,
    name: str,
    *,
    metrics: Sequence[str] = METRICS,
    n_bootstrap: int = M.N_BOOTSTRAP,
    seed: int = 0,
    ci_permutations: int = 16,
    point_permutations: int = 10**4,
    n_jobs: int = 1,
) -> list[ScalarResult]:
    """One frame at its native composition (``outer_fold_all``), patient-cluster interval.

    The point is the record-level row's (same scorer, same permutation count).
    Patients are stratified by whether any of their records is positive.
    """
    labels = df["label"].to_numpy(dtype=np.float64)
    scores = df["score"].to_numpy(dtype=np.float64)
    pk = _patients(df)
    ever = pd.Series(labels).groupby(pk).transform("max").to_numpy() == 1.0
    strata = [clusters(np.flatnonzero(ever), pk[ever]), clusters(np.flatnonzero(~ever), pk[~ever])]
    fns = [_fns(m, point_permutations, ci_permutations) for m in metrics]
    points = [_safe(f[0], labels, scores) for f in fns]

    def replicate(_b: int, rng: np.random.Generator) -> list[float]:
        idx = np.concatenate([cluster_resample(c, rng) for c in strata])
        return [_safe(f[1], labels[idx], scores[idx]) for f in fns]

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    ivals = _percentiles(reps.reshape(-1, len(metrics)))
    n_pos, n_total = int(labels.sum()), int(len(labels))
    mixed = int(pd.Series(labels).groupby(pk).nunique().gt(1).sum())
    base = name[: -len(PCB_SUFFIX)] if name.endswith(PCB_SUFFIX) else name
    note = (f"{name}: patient-cluster bootstrap of {base} (point identical to the record-level row): "
            f"{strata[0].n} ever-positive and {strata[1].n} never-positive patients resampled with replacement "
            f"within their stratum, every record of a drawn patient kept ({n_total} records; {mixed} patient(s) "
            f"with both labels, in the positive stratum)")
    out = []
    for j, metric in enumerate(metrics):
        lo, hi, ext = _contain(points[j], float(ivals[0, j]), float(ivals[1, j]))
        perm = f"; {_perm_note(point_permutations, ci_permutations)}; {FAST_NOTE}" if metric == "tpr_at_5" else ""
        out.append(ScalarResult(metric=metric, value=points[j], ci_low=lo, ci_high=hi, n_pos=n_pos, n_total=n_total,
                                notes="; ".join(x for x in (note + perm, ext) if x),
                                extra=dict(n_patients_pos=strata[0].n, n_patients_neg=strata[1].n)))
    return out


def pcb_construction(
    df: pd.DataFrame,
    cons: D.Construction,
    name: str,
    note: str,
    *,
    frame_seed: int,
    prevalence: float = D.PREVALENCE,
    metrics: Sequence[str] = METRICS,
    n_bootstrap: int = M.N_BOOTSTRAP,
    seed: int = 0,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
) -> list[ScalarResult]:
    """An L2 construction's point (as :func:`src.compass.duration.summarise` computes it) with a patient-cluster interval.

    Each replicate resamples the positive and the negative pool by patient,
    re-derives the fixed-prevalence counts from the resampled pool sizes and
    redraws ``cons.n_frames`` frames from them (module docstring).
    """
    if cons.neg_strata is not None:
        raise NotImplementedError("patient-cluster resampling of stratified negative pools is not implemented")
    labels = df["label"].to_numpy(dtype=np.float64)
    scores = df["score"].to_numpy(dtype=np.float64)
    pk = _patients(df)
    pos_cl, neg_cl = clusters(cons.pos_pool, pk[cons.pos_pool]), clusters(cons.neg_pool, pk[cons.neg_pool])
    # The point: exactly duration.summarise's (same scorer, same frames).
    point_fns = [D._metric_fns(m, point_permutations, ci_permutations)[0] for m in metrics]
    frames = cons.point_frames(frame_seed)
    points = [float(np.mean([fn(labels[i], scores[i]) for i in frames])) for fn in point_fns]
    cheap = [_fns(m, point_permutations, ci_permutations)[1] for m in metrics]

    def replicate(_b: int, rng: np.random.Generator) -> list[float]:
        pos_b, neg_b = cluster_resample(pos_cl, rng), cluster_resample(neg_cl, rng)
        n_pos = min(len(pos_b), D.n_positives_supported(len(neg_b), prevalence))
        if n_pos == 0:
            return [float("nan")] * len(metrics)
        n_neg = n_negatives_for(n_pos, prevalence)
        idxs = [np.concatenate([D._draw(pos_b, n_pos, rng), D._draw(neg_b, n_neg, rng)]) for _ in range(cons.n_frames)]
        return [float(np.mean([_safe(fn, labels[i], scores[i]) for i in idxs])) for fn in cheap]

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    ivals = _percentiles(reps.reshape(-1, len(metrics)))
    a = cons.attrs
    head = (f"{name}: patient-cluster bootstrap of the construction below (point identical to the record-level "
            f"row): {pos_cl.n} positive and {neg_cl.n} negative patients resampled with replacement within their "
            f"pool, every record of a drawn patient kept; the {prevalence} construction re-derived from the "
            f"resampled pool sizes and {cons.n_frames} frame(s) redrawn per replicate. Construction: {note}")
    out = []
    for j, metric in enumerate(metrics):
        lo, hi, ext = _contain(points[j], float(ivals[0, j]), float(ivals[1, j]))
        perm = (f"; {_perm_note(point_permutations, ci_permutations)}; point scorer=challenge_score, replicate "
                f"{FAST_NOTE}" if metric == "tpr_at_5" else "")
        out.append(ScalarResult(metric=metric, value=points[j], ci_low=lo, ci_high=hi, n_pos=int(a["n_pos"]),
                                n_total=int(a["n_pos"] + a["n_neg"]),
                                notes="; ".join(x for x in (head + perm, ext) if x),
                                extra=dict(n_patients_pos=pos_cl.n, n_patients_neg=neg_cl.n)))
    return out


def pcb_sets(
    fold: pd.DataFrame,
    *,
    bases: Sequence[str] = PCB_PARTS["pcb"],
    prevalence: float = D.PREVALENCE,
    n_replicates: int = D.N_REPLICATES,
    seed: int = 0,
    min_positives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    official_point_permutations: int = 10**4,
    n_jobs: int = 1,
    long_seconds: float = D.LONG_SECONDS,
) -> dict[str, list[ScalarResult]]:
    """``<base>_pcb`` for each of ``bases`` (default: part ``pcb``, ``outer_fold_all`` and ``L2_P2_near_normal``).

    ``official_point_permutations`` is ``outer_fold_all``'s count (``src/run.py``
    scores it at the organisers' ``10**4``); ``point_permutations`` the L2 frames'
    (``10**3``, the interior-proxy count). An L2 frame is rebuilt exactly as its
    record-level set: ``L2_<p>_near_normal`` as :func:`src.compass.duration.l2_sets`
    builds it, ``L2_<p>_code_near_normal`` as :func:`code_near_normal_sets` does
    (:func:`_near_normal_construction`), with the same frame seed.
    """
    unknown = [b for b in bases if b != "outer_fold_all" and b not in L2_NEAR_NORMAL and b not in L2_CODE_NEAR_NORMAL]
    if unknown:
        raise ValueError(f"no patient-cluster twin for {unknown}")
    out: dict[str, list[ScalarResult]] = {}
    kw = dict(n_bootstrap=n_bootstrap, seed=seed, ci_permutations=ci_permutations, n_jobs=n_jobs)
    if "outer_fold_all" in bases:
        lab = fold["label"].to_numpy(dtype=np.float64)
        if 0 < lab.sum() < len(lab):
            out["outer_fold_all_pcb"] = pcb_frame(fold, "outer_fold_all_pcb",
                                                  point_permutations=official_point_permutations, **kw)
    l2 = [b for b in bases if b != "outer_fold_all"]
    if not l2:
        return out
    long = _long(fold, long_seconds)
    if long.empty:
        return out
    for base in l2:
        code_only = base in L2_CODE_NEAR_NORMAL
        definition = (L2_CODE_NEAR_NORMAL if code_only else L2_NEAR_NORMAL)[base]
        built = _near_normal_construction(long, definition, code_only=code_only, prevalence=prevalence,
                                          n_replicates=n_replicates, min_positives=min_positives,
                                          long_seconds=long_seconds)
        if built is None:
            print(f"[provenance] {base}{PCB_SUFFIX}: no record-level frame; not reported")
            continue
        name, cons, note = built
        assert name == base
        out[f"{base}{PCB_SUFFIX}"] = pcb_construction(
            long, cons, f"{base}{PCB_SUFFIX}", note, frame_seed=D.set_seed(seed, base), prevalence=prevalence,
            point_permutations=point_permutations, **kw)
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def provenance_sets(
    fold: pd.DataFrame,
    *,
    parts: Sequence[str] = PARTS,
    prevalence: float = D.PREVALENCE,
    n_replicates: int = D.N_REPLICATES,
    seed: int = 0,
    min_positives: int = 5,
    min_negatives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    official_point_permutations: int = 10**4,
    n_jobs: int = 1,
    long_seconds: float = D.LONG_SECONDS,
) -> dict[str, list[ScalarResult]]:
    """Every S1.9 set for one scored fold.

    ``fold`` is a ``preds_outer_fold_all`` frame: ``record``, ``patient_key``,
    ``source``, ``label`` (post-policy), ``score``, ``duration_s``,
    ``normal_ecg``, ``near_normal_six``, ``age_band``, ``sex``.
    """
    unknown = set(parts) - set(PARTS)
    if unknown:
        raise ValueError(f"unknown parts {sorted(unknown)}; known: {PARTS}")
    need = {"record", "source", "label", "score", "duration_s"}
    if not need <= set(fold.columns):
        raise ValueError(f"fold lacks columns {sorted(need - set(fold.columns))}")
    kw = dict(prevalence=prevalence, n_replicates=n_replicates, seed=seed, min_positives=min_positives,
              n_bootstrap=n_bootstrap, ci_permutations=ci_permutations, point_permutations=point_permutations,
              n_jobs=n_jobs, long_seconds=long_seconds)
    out: dict[str, list[ScalarResult]] = {}
    if "code" in parts:
        out.update(code_near_normal_sets(fold, **kw))
    if "P3" in parts:
        out.update(l2_p3_sets(fold, **kw))
    if "P5" in parts:
        out.update(l2_p5_sets(fold, min_negatives=min_negatives, **kw))
    for part in ("pcb", "pcb_n"):
        if part in parts:
            out.update(pcb_sets(fold, bases=PCB_PARTS[part], official_point_permutations=official_point_permutations,
                                **kw))
    return out


__all__ = ["Clusters", "EVAL_SETS", "L2_CODE_NEAR_NORMAL", "L2_NEAR_NORMAL", "METRICS", "PARTS", "PART_SETS",
           "PCB_BASES", "PCB_PARTS", "PCB_SUFFIX", "TASK", "cluster_resample",
           "clusters", "code_near_normal_sets", "is_provenance_set", "l2_p3_sets", "l2_p5_sets", "pcb_construction",
           "pcb_frame", "pcb_sets", "provenance_sets"]
