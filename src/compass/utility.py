"""S6.6 -- clinical utility and calibration on the duration-aware construction.

Frames
    The S1.8 ``L2_*`` frames (:mod:`src.compass.duration`, D-035), rebuilt
    identically. Only records with ``duration_s >= 8`` are used, rebuilt at
    exactly 2% prevalence, 5 replicate frames, reported as the mean over them.
    The interval bootstraps the whole construction. ``S66_<frame>`` reuses
    the masks of ``L2_<frame>``, is seeded as :func:`duration.l2_sets` seeds
    it (``set_seed(run seed, "L2_<frame>")``) and is bootstrapped with the run
    seed, so an ``S66_<frame>`` row and the ``L2_<frame>`` row of the same run
    describe the same frames and resamples (``tests/test_utility.py`` checks
    this). The frames are ``all`` (every >= 8 s positive against CODE-15% and
    PTB-XL negatives), ``P2_near_normal`` / ``P2_abnormal`` (six-label
    definition) and ``P2n_near_normal`` / ``P2n_abnormal`` (``normal_ecg``).
    The last four hold >= 8 s CODE-15% negatives, and ``P2n_near_normal`` is
    the ELSA-like case.

Utility (``S66_<frame>``; metrics ``prevalence_top5``, ``nnt``)
    ``prevalence_top5`` is the positive fraction of the official flagged set
    (:func:`metrics.prevalence_in_top_k`: ``flagged_count`` = the organisers'
    ``int(0.05 n)``, ties broken as the organisers' scorer breaks them).
    ``nnt`` (:func:`metrics.nnt_from_prevalence`) is confirmatory tests spent
    per case found, ``1 / prevalence_top5``, per frame. Both are averaged over
    replicate frames like every L2 metric, so the registered ``nnt`` is the
    mean of ``1/p`` over frames, not exactly ``1 / mean(p)``. Frame by frame,
    ``prevalence_top5 * flagged = tpr_at_5 * n_pos``. At 2% prevalence
    ``n_pos / flagged`` is about 0.4, so ``prevalence_top5`` is about
    ``0.4 * TPR@5%`` and ``nnt`` about ``2.5 / TPR@5%``. A replicate whose
    flagged set holds no positive has ``nnt = inf``. Such replicates are kept
    in the interval, not dropped. When more than 2.5% of replicates are
    infinite the upper bound is unbounded, and the row carries no interval
    and says why.

Calibration (``S66_<frame>_raw`` and ``S66_<frame>_prior``; metrics ``ece``, ``brier``)
    The heads emit logits (D-010). ``_raw`` scores ``sigmoid(logit)``.
    ``_prior`` scores the prior-shift-corrected probability
    ``sigmoid(logit + log(pi/(1-pi)) - log(pi_train/(1-pi_train)))``, where
    ``pi`` is the frame's prevalence (the 2% target) and ``pi_train`` is the
    run's effective training prevalence (:func:`effective_training_prevalence`:
    0.5 under a balanced sampler or balanced class weights, the training
    positive rate under plain BCE). A run whose ``pi_train`` cannot be read
    from its config gets no ``_prior`` rows, and the caller records the
    reason. ECE uses :func:`metrics.expected_calibration_error` (10
    equal-width bins) and Brier uses :func:`metrics.brier_score`.

Frames are never written to disk. Every row is determined by
``preds_outer_fold_all.parquet``, the run seed and this module. A frame whose
positives fall below ``min_positives`` (5, the battery's threshold) is not
reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit

from src.compass import duration as D
from src.compass import p2_near_normal
from src.eval import metrics as M
from src.eval.report import ScalarResult, parallel_replicates

TASK = "S6.6"
PREFIX = "S66_"
MIN_POSITIVES = 5
#: S66 frame -> the L2 set whose construction (masks and frame seed) it reuses.
FRAMES: dict[str, str] = {
    "all": "L2_all",
    "P2_near_normal": "L2_P2_near_normal",
    "P2_abnormal": "L2_P2_abnormal",
    "P2n_near_normal": "L2_P2n_near_normal",
    "P2n_abnormal": "L2_P2n_abnormal",
}
UTILITY_METRICS = ("prevalence_top5", "nnt")
CALIBRATION_METRICS = ("ece", "brier")
#: Calibration variants, as eval-set suffixes.
RAW, PRIOR = "raw", "prior"
#: Metrics whose replicates may legitimately be +inf (kept in the interval, never dropped).
UNBOUNDED = frozenset({"nnt"})
#: The column the construction groups negatives by to keep their native source mix: integer codes of
#: ``source`` in sorted order. The groups, their order and so every draw are those of
#: ``neg_strata="source"`` (``tests/test_utility.py``), without sorting strings on every draw.
SOURCE_CODE = "_source_code"


def with_source_code(long: pd.DataFrame) -> pd.DataFrame:
    """``long`` plus :data:`SOURCE_CODE`."""
    out = long.copy()
    out[SOURCE_CODE] = pd.factorize(out["source"], sort=True)[0].astype(np.int64)
    return out


def strata_label(neg_strata: Optional[str]) -> Optional[str]:
    """The column a note names for ``neg_strata``."""
    return "source" if neg_strata == SOURCE_CODE else neg_strata


def eval_set_name(frame: str, variant: Optional[str] = None) -> str:
    """``S66_<frame>`` (utility) or ``S66_<frame>_<raw|prior>`` (calibration)."""
    return f"{PREFIX}{frame}" + (f"_{variant}" if variant else "")


def is_utility_set(eval_set: str) -> bool:
    return str(eval_set).startswith(PREFIX)


# ---------------------------------------------------------------------------
# Probabilities
# ---------------------------------------------------------------------------


def logit(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"a prevalence must lie in (0, 1); got {p}")
    return math.log(p / (1.0 - p))


def prior_shift(prevalence: float, pi_train: float) -> float:
    """``log(pi/(1-pi)) - log(pi_train/(1-pi_train))``: added to a logit fitted at ``pi_train``.

    Bayes' rule under label shift (Saerens et al. 2002): if the class-
    conditional score distributions are unchanged, moving the prior from
    ``pi_train`` to ``pi`` adds this constant to the log-odds.
    """
    return logit(prevalence) - logit(pi_train)


def probabilities(scores: Sequence[float], shift: float = 0.0) -> np.ndarray:
    """``sigmoid(score + shift)``, numerically stable."""
    return expit(np.asarray(scores, dtype=np.float64) + float(shift))


def effective_training_prevalence(config: Mapping[str, Any], run_info: Mapping[str, Any],
                                  run_dir: Optional[Path] = None) -> tuple[Optional[float], str]:
    """The class prior a run's scores were fitted under, read from its config (and run record).

    Returns ``(pi_train, how)``, or ``(None, why)`` when it is not clear.

    * ``head`` block (``src/run.py`` head fits, the anchor):
      ``balanced`` (default true) with loss ``bce`` (the default) is the
      ``1/count(class)`` sampler, so the classes are seen 50/50 and
      ``pi_train = 0.5``. ``bce_pos_weight`` without the sampler weights the
      classes ``n_neg/n_pos`` and also gives 0.5. Plain ``bce`` without the
      sampler gives ``n_train_pos / n_train`` from ``run.json``. Any other
      loss (focal, GroupDRO, nnPU) is not clear.
    * ``cnn`` block (S3.4 1D ResNet): with ``pos_weight`` and
      ``neg_per_epoch`` both null, every training row is seen every epoch
      under plain BCE, so ``pi_train = n_train_pos / n_train`` from
      ``run.json``. Anything else is not clear.
    * ``baseline`` block, ``demographics`` / ``demographics_plus_labels``:
      ``LogisticRegression(class_weight='balanced')`` weights the classes
      50/50, so ``pi_train = 0.5``. When ``run_dir/model.pkl`` is present its
      estimator's ``class_weight`` is checked.
    """
    head, cnn, base = config.get("head"), config.get("cnn"), config.get("baseline")
    n, npos = run_info.get("n_train"), run_info.get("n_train_pos")
    if head is not None:
        balanced = bool(head.get("balanced", True))
        loss = str(head.get("loss", "bce"))
        if loss == "bce" and balanced:
            return 0.5, "balanced sampler (per-sample weight 1/count(class)) with BCE: classes seen 50/50"
        if loss == "bce_pos_weight" and not balanced:
            return 0.5, "BCE with pos_weight n_neg/n_pos: classes weighted 50/50"
        if loss == "bce" and not balanced and n and npos:
            return npos / n, f"plain BCE, no sampler: n_train_pos/n_train = {npos}/{n}"
        return None, f"head loss {loss!r} with balanced={balanced}: effective training prevalence not defined"
    if cnn is not None:
        if cnn.get("pos_weight") is None and cnn.get("neg_per_epoch") is None:
            if n and npos:
                return npos / n, (f"plain BCE on every training row every epoch (pos_weight null, neg_per_epoch "
                                  f"null): n_train_pos/n_train = {npos}/{n}")
            return None, "cnn run without n_train / n_train_pos in run.json"
        return None, (f"cnn pos_weight={cnn.get('pos_weight')!r}, neg_per_epoch={cnn.get('neg_per_epoch')!r}: "
                      "not the plain-BCE recipe; effective training prevalence not derived")
    if base is not None:
        name = base.get("name")
        if name in ("demographics", "demographics_plus_labels"):
            how = "LogisticRegression(class_weight='balanced'): classes weighted 50/50"
            pkl = Path(run_dir) / "model.pkl" if run_dir is not None else None
            if pkl is not None and pkl.is_file():
                import joblib

                cw = getattr(joblib.load(pkl).get("clf"), "class_weight", None)
                if cw != "balanced":
                    return None, f"model.pkl estimator has class_weight={cw!r}, not 'balanced'"
                how += " (checked on model.pkl)"
            return 0.5, how
        return None, f"baseline {name!r}: effective training prevalence not derived"
    return None, "config has no head, cnn or baseline block"


# ---------------------------------------------------------------------------
# Construction: the L2 frames
# ---------------------------------------------------------------------------


def frame_specs(long: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, Optional[str], str]]:
    """``frame -> (pos_mask, neg_mask, neg_strata, negatives)`` for the >= 8 s frame ``long``.

    The masks are those :func:`duration.l2_sets` builds for the mirrored L2
    set; ``neg_strata`` is :data:`SOURCE_CODE` where L2 uses ``source``, so
    ``long`` must come from :func:`with_source_code`. A P2 frame is omitted
    when its definition column is missing.
    """
    lab = long["label"].to_numpy(dtype=np.float64)
    src = long["source"].to_numpy()
    pos, neg = lab == 1.0, lab == 0.0
    code_neg = neg & (src == D.CODE)
    pooled_neg = neg & np.isin(src, [D.CODE, D.PTBXL])
    out = {"all": (pos, pooled_neg, SOURCE_CODE, f"{D.CODE}+{D.PTBXL} pooled")}
    for definition in ("six", "normal_ecg"):
        if p2_near_normal.NEAR_NORMAL_COLUMN[definition] not in long.columns:
            continue
        part = p2_near_normal.partition(long, definition)
        p = p2_near_normal.PREFIX[definition]
        out[f"{p}_near_normal"] = (part.near_normal_pos, code_neg, None, f"{D.CODE}; definition={definition}")
        out[f"{p}_abnormal"] = (part.abnormal_pos, code_neg, None, f"{D.CODE}; definition={definition}")
    return {k: out[k] for k in FRAMES if k in out}


# ---------------------------------------------------------------------------
# Scoring over the construction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Group:
    """Several named metrics computed from one frame's ``(labels, scores)`` at once.

    Quantities that share work (precision and NNT; one sigmoid for ECE and
    Brier) are computed together. ``point`` scores the point frames and ``ci``
    the bootstrap frames (they differ only in permutation counts). Both return
    ``{name: value}`` for every name in ``names``.
    """

    names: tuple[str, ...]
    point: Callable[[np.ndarray, np.ndarray], dict[str, float]]
    ci: Callable[[np.ndarray, np.ndarray], dict[str, float]]

    def prefixed(self, prefix: str) -> "Group":
        """The same group with every metric name prefixed ``<prefix>:``."""
        def wrap(fn):
            return lambda y, s: {f"{prefix}:{k}": v for k, v in fn(y, s).items()}
        return Group(tuple(f"{prefix}:{k}" for k in self.names), wrap(self.point), wrap(self.ci))


def utility_group(point_permutations: int, ci_permutations: int) -> Group:
    """``prevalence_top5`` and ``nnt`` from one call of :func:`metrics.prevalence_in_top_k`."""
    def at(num_permutations: int):
        def fn(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
            p = M.prevalence_in_top_k(y, s, num_permutations=num_permutations)
            return {"prevalence_top5": p, "nnt": M.nnt_from_prevalence(p)}
        return fn
    return Group(UTILITY_METRICS, at(point_permutations), at(ci_permutations))


def calibration_group(shift: float) -> Group:
    """``ece`` and ``brier`` of ``sigmoid(score + shift)``."""
    def fn(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
        prob = probabilities(s, shift)
        return {"ece": M.expected_calibration_error(y, prob), "brier": M.brier_score(y, prob)}
    return Group(CALIBRATION_METRICS, fn, fn)


def metric_group(metric: str, point_permutations: int, ci_permutations: int) -> Group:
    """One ``tpr_at_5`` or ``auroc`` as a group: the metrics of :func:`duration.summarise`.

    ``tpr_at_5`` is :func:`metrics.challenge_score_fast`, the organisers' score
    at these permutation counts (one permutation where ties at the cut cannot
    change it; the value is identical).
    """
    if metric == "tpr_at_5":
        full = partial(M.challenge_score_fast, num_permutations=point_permutations)
        cheap = partial(M.challenge_score_fast, num_permutations=ci_permutations)
    elif metric == "auroc":
        full = cheap = M.auroc
    else:
        raise ValueError(f"unsupported metric {metric!r}")
    return Group((metric,), lambda y, s: {metric: float(full(y, s))}, lambda y, s: {metric: float(cheap(y, s))})


#: Anything at or above this is a stand-in for +inf in the percentile computation.
_HUGE = 1e300


def _interval(reps: np.ndarray, point: float, unbounded: bool) -> tuple[float, float, Optional[str]]:
    """95% percentile interval of the replicates, widened minimally to contain the point.

    NaN replicates (a metric that raised) are dropped, as in
    :func:`duration.summarise`. For a bounded metric, infinite replicates are
    dropped too. For an ``unbounded`` metric (``nnt``) a ``+inf`` replicate is
    a real outcome (no case flagged) and is kept. If the upper percentile
    reaches one, the interval is ``(nan, nan)`` and the note says so.
    """
    keep = reps[~np.isnan(reps)] if unbounded else reps[np.isfinite(reps)]
    if keep.size == 0:
        return float("nan"), float("nan"), None
    n_inf = int(np.isposinf(keep).sum())
    vals = np.where(np.isposinf(keep), np.finfo(np.float64).max, keep)
    lo, hi = (float(v) for v in np.percentile(vals, [2.5, 97.5]))
    note = f"{n_inf} of {keep.size} bootstrap replicates flagged no case (nnt infinite; kept)" if n_inf else None
    if hi >= _HUGE:
        return float("nan"), float("nan"), f"{note}: the upper bound is unbounded, no interval recorded"
    if lo <= point <= hi:
        return lo, hi, note
    ext = f"percentile interval [{lo:.5f}, {hi:.5f}] did not contain the point estimate; extended to include it"
    return min(lo, point), max(hi, point), "; ".join(x for x in (note, ext) if x)


def summarise_groups(
    df: pd.DataFrame,
    cons: D.Construction,
    note: str,
    *,
    frame_seed: int,
    groups: Sequence[Group],
    n_bootstrap: int = M.N_BOOTSTRAP,
    seed: int = 0,
    n_jobs: int = 1,
    metric_notes: Optional[Mapping[str, str]] = None,
) -> dict[str, ScalarResult]:
    """Mean over replicate frames and its interval for every metric of ``groups``.

    This is :func:`duration.summarise` with metric groups in place of named
    metrics. The replicate frames, the bootstrap draws and the interval rule
    are the same, so for ``tpr_at_5`` / ``auroc`` the result is identical to
    it (``tests/test_utility.py``). A group that raises ``ValueError`` on a
    bootstrap replicate makes its metrics NaN for that replicate. The keys of
    the result are the metric names.
    """
    labels = df["label"].to_numpy(dtype=np.float64)
    scores = df["score"].to_numpy(dtype=np.float64)
    names = [k for g in groups for k in g.names]

    def evaluate(idxs: list[np.ndarray], point: bool) -> list[float]:
        out: list[float] = []
        for g in groups:
            fn = g.point if point else g.ci
            try:
                vals = [fn(labels[i], scores[i]) for i in idxs]
                out += [float(np.mean([float(v[k]) for v in vals])) for k in g.names]
            except ValueError:  # e.g. AUROC on a single-class replicate
                if point:
                    raise
                out += [float("nan")] * len(g.names)
        return out

    points = evaluate(cons.point_frames(frame_seed), True)

    def replicate(_b: int, rng: np.random.Generator) -> list[float]:
        pools = cons.resample(rng)
        return evaluate([cons.draw(rng, pools) for _ in range(cons.n_frames)], False)

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    reps = reps.reshape(-1, len(names))
    a = cons.attrs
    out: dict[str, ScalarResult] = {}
    for j, metric in enumerate(names):
        lo, hi, ext = _interval(reps[:, j], points[j], metric.rpartition(":")[2] in UNBOUNDED)
        extra_note = (metric_notes or {}).get(metric)
        out[metric] = ScalarResult(metric=metric, value=points[j], ci_low=lo, ci_high=hi, n_pos=int(a["n_pos"]),
                                   n_total=int(a["n_pos"] + a["n_neg"]),
                                   notes="; ".join(x for x in (note, extra_note, ext) if x),
                                   extra={k: a[k] for k in ("achieved_prevalence", "n_pos", "n_neg", "subsampled",
                                                            "n_replicates")})
    return out


def _frame_note(name: str, l2: str, attrs: dict[str, Any], negatives: str, long_seconds: float) -> str:
    a = attrs
    s = (f"{name}: the {l2} frames (same masks, frame seed set_seed(run seed, {l2!r}), bootstrap seed = run "
         f"seed); duration_s >= {long_seconds:g} s only (S1.8 construction, D-035); negatives={negatives}; mean "
         f"over {a['n_replicates']} replicate(s) at prevalence {a['achieved_prevalence']:.4f} (target "
         f"{a['target_prevalence']}); n_pos={a['n_pos']} of {a['n_pos_available']} positives available "
         f"({a['pos_by_source']}); n_neg={a['n_neg']} of {a['negatives_available']} negatives available "
         f"({a['neg_by_source']}); subsampled={a['subsampled']}")
    if a.get("neg_strata"):
        s += f" (negatives drawn at their native {strata_label(a['neg_strata'])} mix)"
    if a.get("collapsed_replicates"):
        s += f"; {a['collapsed_replicates']} replicates collapsed to 1 (identical frames)"
    return s + "; interval: bootstrap of the whole construction (pools resampled, replicates redrawn and averaged)"


def utility_sets(
    fold: pd.DataFrame,
    *,
    pi_train: Optional[float],
    pi_train_how: str = "",
    prevalence: float = D.PREVALENCE,
    n_replicates: int = D.N_REPLICATES,
    seed: int = 0,
    min_positives: int = MIN_POSITIVES,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
    long_seconds: float = D.LONG_SECONDS,
    frames: Sequence[str] = tuple(FRAMES),
) -> tuple[dict[str, list[ScalarResult]], list[dict[str, Any]]]:
    """Return the ``S66_*`` scalars of one scored fold, and what was skipped.

    ``fold`` needs ``record``, ``source``, ``label``, ``score`` (the head's
    logit), ``duration_s`` and the P2 definition columns. With ``pi_train``
    None the ``_prior`` sets are skipped, and the skip says ``pi_train_how``.
    """
    need = {"record", "source", "label", "score", "duration_s"}
    if not need <= set(fold.columns):
        raise ValueError(f"S6.6 needs fold columns {sorted(need - set(fold.columns))}")
    long = fold[D.long_mask(fold, long_seconds)].reset_index(drop=True)
    skipped: list[dict[str, Any]] = []
    if long.empty:
        return {}, [{"eval_set": f"{PREFIX}*", "reason": f"no record with duration_s >= {long_seconds:g}"}]
    long = with_source_code(long)
    shift = prior_shift(prevalence, pi_train) if pi_train is not None else None
    if shift is None:
        skipped.append({"eval_set": f"{PREFIX}*_{PRIOR}", "reason": f"effective training prevalence unclear: "
                                                                     f"{pi_train_how}"})
    perm_note = f"point permutations={point_permutations}; ci permutations={ci_permutations} (used only when a tie " \
                "straddling the flagged-set cut mixes the classes)"
    raw_note = "probability = sigmoid(logit) (raw head output, D-010); ece: 10 equal-width bins"
    prior_note = None
    if shift is not None:
        prior_note = (f"probability = sigmoid(logit + log(pi/(1-pi)) - log(pi_train/(1-pi_train))) with "
                      f"pi={prevalence:g} (the frame's prevalence) and pi_train={pi_train:.6g} ({pi_train_how}), "
                      f"shift={shift:.4f} logits (label-shift correction, Saerens et al. 2002); ece: 10 equal-width bins")
    specs = frame_specs(long)
    out: dict[str, list[ScalarResult]] = {}
    for frame in frames:
        l2 = FRAMES[frame]
        if frame not in specs:
            skipped.append({"eval_set": eval_set_name(frame), "reason": "definition column missing"})
            continue
        pm, nm, strata, negatives = specs[frame]
        cons = D.construct(long, pm, nm, prevalence=prevalence, n_replicates=n_replicates, neg_strata=strata)
        if cons is None or cons.n_pos < min_positives:
            n_in = cons.n_pos if cons is not None else 0
            skipped.append({"eval_set": eval_set_name(frame), "n_pos_available": int(pm.sum()), "n_pos": int(n_in),
                            "reason": f"{n_in} positive(s) in the frame (< min_positives={min_positives})"})
            continue
        groups = [utility_group(point_permutations, ci_permutations), calibration_group(0.0).prefixed(RAW)]
        if shift is not None:
            groups.append(calibration_group(shift).prefixed(PRIOR))
        res = summarise_groups(long, cons, _frame_note(eval_set_name(frame), l2, cons.attrs, negatives, long_seconds),
                               frame_seed=D.set_seed(seed, l2), groups=groups, n_bootstrap=n_bootstrap, seed=seed,
                               n_jobs=n_jobs, metric_notes={"prevalence_top5": perm_note, "nnt": perm_note})
        for key, r in res.items():
            variant, _, metric = key.rpartition(":")
            name = eval_set_name(frame, variant or None)
            notes = r.notes
            if variant:
                notes = "; ".join(x for x in (notes, raw_note if variant == RAW else prior_note) if x)
            if not np.isfinite(r.value):
                skipped.append({"eval_set": name, "metric": metric, "reason": f"non-finite point estimate {r.value}"})
                continue
            out.setdefault(name, []).append(replace(r, metric=metric, notes=notes))
    return out, skipped


__all__ = ["CALIBRATION_METRICS", "FRAMES", "MIN_POSITIVES", "PREFIX", "PRIOR", "RAW", "TASK", "UTILITY_METRICS",
           "calibration_group", "effective_training_prevalence", "eval_set_name", "frame_specs", "is_utility_set",
           "logit", "metric_group", "prior_shift", "probabilities", "strata_label", "summarise_groups",
           "utility_group", "with_source_code",
           "utility_sets"]
