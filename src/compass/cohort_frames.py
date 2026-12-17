"""S4C -- one internal analogue per hidden test cohort, and the composite that mirrors the ranked score.

Why (``docs/journal/S4C_IMPROVE.md`` amendment A2; DECISIONS.md D-074). The
Challenge ranks entries by the unweighted mean of the Challenge score on three
Brazilian cohorts. For entry 2813: REDS-II 0.286, SaMi-Trop 3 0.320,
ELSA-Brasil 0.071, mean 0.226 (registry rows ``task=external_published``).
``L2_hard`` pools every >= 8 s positive, so its positives are roughly half
CODE-15% and half SaMi-Trop and it has no near-normal component. A recipe
chosen on it can trade ELSA-like detection for SaMi-Trop-like detection
without the trade showing. This module scores one analogue per cohort on the
S1.8 scheme and averages them as the ranked score averages the cohorts.

Every frame uses >= 8 s records at exactly 2%, against >= 8 s CODE-15%
negatives only, built by :func:`src.compass.duration.construct`:

``L2_code_hard`` (``tpr_at_5``, ``auroc``) -- REDS-II analogue
    every >= 8 s CODE-15% positive. Brazilian positives from a general
    (telehealth) population, not selected for cardiomyopathy.
``L2_sami_hard`` (``tpr_at_5``, ``auroc``) -- SaMi-Trop 3 analogue
    every >= 8 s SaMi-Trop positive. SaMi-Trop 3 is a later sample of the
    same cohort of patients with established Chagas.
``L2_P2n_code_near_normal`` -- ELSA-Brasil analogue
    the S1.9 frame (:mod:`src.compass.provenance_frames`): >= 8 s CODE-15%
    positives whose ECG is flagged normal. It is not re-registered here; its
    point estimate is recomputed with the S1.9 construction and frame seed, so
    it equals the registered value.
``T3_test_composite`` (``tpr_at_5``)
    the unweighted mean of the three ``tpr_at_5`` points. Interval: a joint
    bootstrap. Each replicate resamples the CODE-15% positives within two
    strata (normal-ECG or not, so the ELSA pool keeps its size and stays
    inside the REDS-II pool), the SaMi-Trop positives and the shared CODE-15%
    negative pool once each, redraws every component's replicate frames from
    those pools, and averages. The components' covariance is therefore
    carried into the interval.

What the analogues cannot carry: the test cohorts' prevalences (each frame
is at 2%; the ranked score uses each cohort's own), REDS-II's and ELSA's
acquisition systems, and anything about who is seropositive in a blood-donor
or civil-servant cohort. The composite is a ranking device for recipes, not a
forecast of the hidden score.

Scoring follows :mod:`src.compass.provenance_frames`:
:func:`src.eval.metrics.challenge_score_fast` (the organisers' scorer, with
all permutations only when ties can change the result; bit for bit
:func:`~src.eval.metrics.challenge_score`). Frame seeds are
``duration.set_seed(seed, name)`` and bootstrap seeds derive from ``seed``,
as in S1.8. Intervals are 1000x by default (project rule 5). Nothing is
written to disk here.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from src.compass import duration as D
from src.compass import provenance_frames as PF
from src.eval import metrics as M
from src.eval.report import ScalarResult, parallel_replicates

TASK = "S4C"
CODE, SAMI = D.CODE, "SaMi-Trop"
ELSA_FRAME = "L2_P2n_code_near_normal"
COMPOSITE = "T3_test_composite"
#: ``(hidden test cohort, internal analogue)`` in the organisers' column order.
COHORT_ANALOGUES = (("REDS-II", "L2_code_hard"), ("SaMi-Trop 3", "L2_sami_hard"), ("ELSA-Brasil", ELSA_FRAME))
COMPONENTS = tuple(name for _, name in COHORT_ANALOGUES)
#: Eval sets registered by this module (the ELSA analogue is S1.9's).
EVAL_SETS = ("L2_code_hard", "L2_sami_hard", COMPOSITE)
METRICS = ("tpr_at_5", "auroc")


def is_cohort_set(eval_set: str) -> bool:
    return eval_set in EVAL_SETS


def _fast(num_permutations: int) -> Callable:
    return lambda y, s: M.challenge_score_fast(y, s, num_permutations=int(num_permutations))


def _fns(metric: str, point_permutations: int, ci_permutations: int) -> tuple[Callable, Callable]:
    if metric == "tpr_at_5":
        return _fast(point_permutations), _fast(ci_permutations)
    if metric == "auroc":
        return M.auroc, M.auroc
    raise ValueError(f"unsupported metric {metric!r}")


def constructions(
    long: pd.DataFrame,
    *,
    prevalence: float = D.PREVALENCE,
    n_replicates: int = D.N_REPLICATES,
    min_positives: int = 5,
    long_seconds: float = D.LONG_SECONDS,
) -> dict[str, tuple[D.Construction, str]]:
    """``name -> (construction, frames note)`` for each analogue that can be built on the >= 8 s rows ``long``.

    A component with fewer than ``min_positives`` positives is left out, with a log line.
    """
    lab = long["label"].to_numpy(dtype=np.float64)
    src = long["source"].to_numpy()
    code_neg = (lab == 0.0) & (src == CODE)
    out: dict[str, tuple[D.Construction, str]] = {}
    for name, pos, what in (("L2_code_hard", (lab == 1.0) & (src == CODE), f"{CODE} positives (REDS-II analogue)"),
                            ("L2_sami_hard", (lab == 1.0) & (src == SAMI), f"{SAMI} positives (SaMi-Trop 3 analogue)")):
        cons = D.construct(long, pos, code_neg, prevalence=prevalence, n_replicates=n_replicates)
        if cons is None or cons.n_pos < min_positives:
            have = cons.n_pos if cons is not None else 0
            print(f"[cohort] {name}: {have} positive(s) (< min_positives={min_positives}); not reported")
            continue
        out[name] = cons, D._frames_note(name, cons.attrs, f"{CODE}; positives={what}", long_seconds)
    built = PF._near_normal_construction(long, "normal_ecg", code_only=True, prevalence=prevalence,
                                         n_replicates=n_replicates, min_positives=min_positives,
                                         long_seconds=long_seconds)
    if built is not None:
        name, cons, note = built
        assert name == ELSA_FRAME, name
        out[name] = cons, note
    return out


def _point(labels: np.ndarray, scores: np.ndarray, cons: D.Construction, frame_seed: int, fn: Callable) -> float:
    return float(np.mean([fn(labels[i], scores[i]) for i in cons.point_frames(frame_seed)]))


def summarise(
    long: pd.DataFrame,
    cons: D.Construction,
    note: str,
    *,
    frame_seed: int,
    seed: int,
    metrics: Sequence[str] = METRICS,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
) -> list[ScalarResult]:
    """:func:`src.compass.duration.summarise` with the fast official scorer (same values, same frames)."""
    labels = long["label"].to_numpy(dtype=np.float64)
    scores = long["score"].to_numpy(dtype=np.float64)
    fns = [_fns(m, point_permutations, ci_permutations) for m in metrics]
    points = [_point(labels, scores, cons, frame_seed, full) for full, _ in fns]

    def replicate(_b: int, rng: np.random.Generator) -> list[float]:
        pools = cons.resample(rng)
        idxs = [cons.draw(rng, pools) for _ in range(cons.n_frames)]
        return [float(np.mean([PF._safe(cheap, labels[i], scores[i]) for i in idxs])) for _, cheap in fns]

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    reps = reps.reshape(-1, len(metrics))
    a = cons.attrs
    out = []
    for j, metric in enumerate(metrics):
        lo, hi, ext = D._interval(reps[:, j], points[j])
        perm = f"; {PF._perm_note(point_permutations, ci_permutations)}" if metric == "tpr_at_5" else ""
        out.append(ScalarResult(metric=metric, value=points[j], ci_low=lo, ci_high=hi, n_pos=int(a["n_pos"]),
                                n_total=int(a["n_pos"] + a["n_neg"]),
                                notes="; ".join(x for x in (note + perm, PF.FAST_NOTE, ext) if x)))
    return out


def composite(
    long: pd.DataFrame,
    built: dict[str, tuple[D.Construction, str]],
    *,
    seed: int,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
) -> Optional[ScalarResult]:
    """``T3_test_composite``: the mean of the three analogues' ``tpr_at_5``, joint-bootstrap interval.

    ``None`` unless all three components were built.
    """
    if set(built) != set(COMPONENTS):
        missing = sorted(set(COMPONENTS) - set(built))
        print(f"[cohort] {COMPOSITE}: component(s) {missing} missing; not reported")
        return None
    labels = long["label"].to_numpy(dtype=np.float64)
    scores = long["score"].to_numpy(dtype=np.float64)
    cons = {name: built[name][0] for name in COMPONENTS}
    neg = cons["L2_code_hard"].neg_pool
    for name, c in cons.items():
        if not np.array_equal(c.neg_pool, neg) or c.neg_strata is not None:
            raise AssertionError(f"{name}: negatives differ from L2_code_hard's; the joint bootstrap needs one pool")
    code_pos, elsa_pos = cons["L2_code_hard"].pos_pool, cons[ELSA_FRAME].pos_pool
    if not np.isin(elsa_pos, code_pos).all():
        raise AssertionError(f"{ELSA_FRAME} positives are not all {CODE} positives")
    rest_pos = np.setdiff1d(code_pos, elsa_pos)
    sami_pos = cons["L2_sami_hard"].pos_pool

    full = _fast(point_permutations)
    points = {name: _point(labels, scores, c, D.set_seed(seed, name), full) for name, c in cons.items()}
    value = float(np.mean([points[name] for name in COMPONENTS]))
    cheap = _fast(ci_permutations)

    def replicate(_b: int, rng: np.random.Generator) -> float:
        r_elsa = rng.choice(elsa_pos, size=len(elsa_pos), replace=True)
        r_rest = rng.choice(rest_pos, size=len(rest_pos), replace=True) if len(rest_pos) else rest_pos
        pools = {"L2_code_hard": np.concatenate([r_elsa, r_rest]), ELSA_FRAME: r_elsa,
                 "L2_sami_hard": rng.choice(sami_pos, size=len(sami_pos), replace=True)}
        r_neg = rng.choice(neg, size=len(neg), replace=True)
        vals = []
        for name in COMPONENTS:
            c = cons[name]
            idxs = [c.draw(rng, (pools[name], r_neg, None)) for _ in range(c.n_frames)]
            vals.append(np.mean([PF._safe(cheap, labels[i], scores[i]) for i in idxs]))
        return float(np.mean(vals))

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float).reshape(-1)
    lo, hi, ext = D._interval(reps, value)
    comp = ", ".join(f"{cohort}~{name}={points[name]:.5f} (n_pos={cons[name].n_pos})"
                     for cohort, name in COHORT_ANALOGUES)
    note = (f"{COMPOSITE}: unweighted mean of the tpr_at_5 of the three test-cohort analogues, as the ranked "
            f"score averages REDS-II, SaMi-Trop 3 and ELSA-Brasil; components {comp}; >= 8 s records at 2%, "
            f"negatives >= 8 s {CODE} shared by all three; interval: joint bootstrap (CODE-15% positives "
            f"resampled within normal-ECG strata, SaMi-Trop positives and the shared negatives once per "
            f"replicate, every component's frames redrawn); {PF._perm_note(point_permutations, ci_permutations)}")
    n_pos = int(cons["L2_code_hard"].n_pos + cons["L2_sami_hard"].n_pos)
    n_total = int(n_pos + max(c.n_neg for c in cons.values()))
    return ScalarResult(metric="tpr_at_5", value=value, ci_low=lo, ci_high=hi, n_pos=n_pos, n_total=n_total,
                        notes="; ".join(x for x in (note, PF.FAST_NOTE, ext) if x),
                        extra={name: points[name] for name in COMPONENTS})


def cohort_sets(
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
    """``L2_code_hard``, ``L2_sami_hard`` and ``T3_test_composite`` for one scored fold (module docstring)."""
    long = PF._long(fold, long_seconds)
    if long.empty:
        return {}
    built = constructions(long, prevalence=prevalence, n_replicates=n_replicates, min_positives=min_positives,
                          long_seconds=long_seconds)
    kw = dict(n_bootstrap=n_bootstrap, ci_permutations=ci_permutations, point_permutations=point_permutations,
              n_jobs=n_jobs)
    out: dict[str, list[ScalarResult]] = {}
    for name in ("L2_code_hard", "L2_sami_hard"):
        if name in built:
            cons, note = built[name]
            out[name] = summarise(long, cons, note, frame_seed=D.set_seed(seed, name), seed=seed, **kw)
    comp = composite(long, built, seed=seed, **kw)
    if comp is not None:
        out[COMPOSITE] = [comp]
    return out


__all__ = ["COHORT_ANALOGUES", "COMPONENTS", "COMPOSITE", "ELSA_FRAME", "EVAL_SETS", "METRICS", "TASK",
           "cohort_sets", "composite", "constructions", "is_cohort_set", "summarise"]
