"""S6.4 -- subgroup and fairness breakdown on the duration-aware construction.

Every set here is built with the S1.8 construction (:mod:`src.compass.duration`,
D-035). Only records with ``duration_s >= 8`` are used, so no padded 7.3 s
record carries the record-length shortcut, as in every hidden test cohort. Each
set is rebuilt at exactly 2% prevalence with :func:`duration.construct`, drawn
as 5 replicate frames and reported as the mean over them. The interval
bootstraps the whole construction (pools resampled, replicates redrawn and
averaged). Scoring is :func:`src.compass.utility.summarise_groups`, which is
:func:`duration.summarise` with metric groups and gives identical numbers
(``tests/test_utility.py``). Metrics are ``tpr_at_5``
(:func:`metrics.challenge_score_fast`, the organisers' scorer) and ``auroc``,
as for ``L2_*``.

Two questions are asked.

(a) Which positives are found: ``S64_pos_<axis>_<stratum>``
    The positives of one stratum against *all* >= 8 s negatives (CODE-15% and
    PTB-XL at their native mix, the ``L2_all`` pool). The negative pool is the
    same for every stratum, so a difference between strata is a difference in
    how the model ranks those positives against one population. The axes are
    age band, sex and source (CODE-15% vs SaMi-Trop positives).

(b) Within-group screening: ``S64_within_<axis>_<stratum>``
    Positives and negatives of the same age band or sex only, with negatives
    at their native source mix within the group. This is the TPR@5% that
    screening restricted to that group would see. There is no within-group
    set for source, because SaMi-Trop holds no negatives (project rules
    constraint 3).

Age band and sex are coded exactly as P5 codes them: the ``age_band`` and
``sex`` fields of :func:`src.compass.p5_worst_group.groups`, missing values
``unknown``. In eval-set names the codes become ``<40`` -> ``lt40``,
``40-60`` -> ``40to60``, ``>60`` -> ``gt60``, ``Female`` -> ``F``, ``Male`` ->
``M``, ``CODE-15%`` -> ``code15``, ``SaMi-Trop`` -> ``samitrop``. A code not in
these maps (e.g. ``unknown``) is used with non-alphanumerics removed.

A stratum whose frame would hold fewer than ``min_positives`` positives (5,
the battery's threshold) is not reported. It is returned in the skip list with
its counts, so the caller can record the skip.

Frames are seeded by ``duration.set_seed(seed, eval_set)`` and intervals by
the run seed, like ``L2_*``. No frame is written to disk: every set is
determined by ``preds_outer_fold_all.parquet``, the run seed and this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.compass import duration as D
from src.compass import p5_worst_group
from src.compass import utility as U
from src.eval import metrics as M
from src.eval.report import ScalarResult

TASK = "S6.4"
PREFIX = "S64_"
METRICS = D.METRICS  # ("tpr_at_5", "auroc")
MIN_POSITIVES = 5

AGE_TOKENS = {"<40": "lt40", "40-60": "40to60", ">60": "gt60"}
SEX_TOKENS = {"Female": "F", "Male": "M"}
SOURCE_TOKENS = {D.CODE: "code15", "SaMi-Trop": "samitrop"}
#: Display order of the coded values on each axis; anything else follows, sorted.
AGE_ORDER = ("<40", "40-60", ">60")
SEX_ORDER = ("Female", "Male")
SOURCE_ORDER = (D.CODE, "SaMi-Trop")


def token(value: str, table: dict[str, str]) -> str:
    """The eval-set token of a coded value (see the module docstring)."""
    if value in table:
        return table[value]
    return re.sub(r"[^A-Za-z0-9]+", "", str(value)) or "other"


def p5_codes(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """``(age_band, sex)`` per row, exactly as :func:`p5_worst_group.groups` codes them."""
    parts = [g.split("|") for g in p5_worst_group.groups(df)]
    age = np.array([p[1] for p in parts], dtype=object)
    sex = np.array([p[2] for p in parts], dtype=object)
    return age, sex


def _ordered(values: np.ndarray, order: tuple[str, ...]) -> list[str]:
    present = set(pd.unique(values).tolist())
    return [v for v in order if v in present] + sorted(v for v in present if v not in order)


@dataclass
class Stratum:
    """One S6.4 set: which rows are its positives and negatives, and how to describe it."""

    eval_set: str
    question: str  # "pos" (a) or "within" (b)
    axis: str  # "age", "sex" or "source"
    value: str  # the coded value, e.g. "<40"
    pos_mask: np.ndarray
    neg_mask: np.ndarray
    neg_strata: Optional[str]
    positives: str
    negatives: str


def strata(long: pd.DataFrame) -> list[Stratum]:
    """Every S6.4 stratum of the >= 8 s frame ``long``, in table order.

    ``long`` needs ``label``, ``source``, ``age_band`` and ``sex``, plus
    :data:`utility.SOURCE_CODE` (:func:`utility.with_source_code`) for the
    construction. Negatives are the ``L2_all`` pool (CODE-15% and PTB-XL);
    SaMi-Trop has none.
    """
    lab = long["label"].to_numpy(dtype=np.float64)
    src = long["source"].to_numpy()
    pos = lab == 1.0
    neg = (lab == 0.0) & np.isin(src, [D.CODE, D.PTBXL])
    age, sex = p5_codes(long)
    all_negatives = f"all duration_s >= 8 s negatives ({D.CODE}+{D.PTBXL} pooled, native source mix)"
    out: list[Stratum] = []
    for axis, codes, order, table, column in (("age", age, AGE_ORDER, AGE_TOKENS, "age_band"),
                                              ("sex", sex, SEX_ORDER, SEX_TOKENS, "sex")):
        for v in _ordered(codes[pos | neg], order):
            t = token(v, table)
            out.append(Stratum(f"{PREFIX}pos_{axis}_{t}", "pos", axis, v, pos & (codes == v), neg, U.SOURCE_CODE,
                               f"positives with {column}={v!r} (P5 coding)", all_negatives))
    for v in _ordered(src[pos], SOURCE_ORDER):
        out.append(Stratum(f"{PREFIX}pos_source_{token(v, SOURCE_TOKENS)}", "pos", "source", v, pos & (src == v),
                           neg, U.SOURCE_CODE, f"positives with source={v!r}", all_negatives))
    for axis, codes, order, table, column in (("age", age, AGE_ORDER, AGE_TOKENS, "age_band"),
                                              ("sex", sex, SEX_ORDER, SEX_TOKENS, "sex")):
        for v in _ordered(codes[pos | neg], order):
            t = token(v, table)
            out.append(Stratum(f"{PREFIX}within_{axis}_{t}", "within", axis, v, pos & (codes == v), neg & (codes == v),
                               U.SOURCE_CODE, f"positives with {column}={v!r} (P5 coding)",
                               f"duration_s >= 8 s negatives with {column}={v!r} ({D.CODE}+{D.PTBXL}, native source "
                               "mix within the group)"))
    return out


def _note(st: Stratum, attrs: dict[str, Any], long_seconds: float) -> str:
    a = attrs
    what = ("which positives are found: one stratum's positives against every negative"
            if st.question == "pos" else "within-group screening: positives and negatives of the group only")
    s = (f"{st.eval_set}: {what}; positives={st.positives}; negatives={st.negatives}; duration_s >= "
         f"{long_seconds:g} s only (S1.8 construction, D-035); mean over {a['n_replicates']} replicate(s) at "
         f"prevalence {a['achieved_prevalence']:.4f} (target {a['target_prevalence']}); n_pos={a['n_pos']} of "
         f"{a['n_pos_available']} positives available ({a['pos_by_source']}); n_neg={a['n_neg']} of "
         f"{a['negatives_available']} negatives available ({a['neg_by_source']}); subsampled={a['subsampled']}")
    if a.get("neg_strata"):
        s += f" (negatives drawn at their native {U.strata_label(a['neg_strata'])} mix)"
    if a.get("collapsed_replicates"):
        s += f"; {a['collapsed_replicates']} replicates collapsed to 1 (identical frames)"
    return s + "; interval: bootstrap of the whole construction (pools resampled, replicates redrawn and averaged)"


def subgroup_sets(
    fold: pd.DataFrame,
    *,
    prevalence: float = D.PREVALENCE,
    n_replicates: int = D.N_REPLICATES,
    seed: int = 0,
    min_positives: int = MIN_POSITIVES,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
    long_seconds: float = D.LONG_SECONDS,
) -> tuple[dict[str, list[ScalarResult]], list[dict[str, Any]]]:
    """Return the ``S64_*`` scalars of one scored fold, and the strata skipped.

    ``fold`` needs ``record``, ``source``, ``label`` (post-policy, 0/1),
    ``score``, ``duration_s``, ``age_band`` and ``sex``. Each skip is a dict
    with the eval set, the positives available and in the frame, and the
    reason.
    """
    need = {"record", "source", "label", "score", "duration_s", "age_band", "sex"}
    if not need <= set(fold.columns):
        raise ValueError(f"S6.4 needs fold columns {sorted(need - set(fold.columns))}")
    long = fold[D.long_mask(fold, long_seconds)].reset_index(drop=True)
    if long.empty:
        return {}, [{"eval_set": f"{PREFIX}*", "reason": f"no record with duration_s >= {long_seconds:g}"}]
    long = U.with_source_code(long)
    out: dict[str, list[ScalarResult]] = {}
    skipped: list[dict[str, Any]] = []
    perm_note = (f"point permutations={point_permutations}; ci permutations={ci_permutations} (the organisers' "
                 "scorer; one permutation where no tie at the flagged-set cut mixes the classes, which gives the "
                 "identical value)")
    for st in strata(long):
        cons = D.construct(long, st.pos_mask, st.neg_mask, prevalence=prevalence, n_replicates=n_replicates,
                           neg_strata=st.neg_strata)
        n_in = cons.n_pos if cons is not None else 0
        if cons is None or cons.n_pos < min_positives:
            skipped.append(dict(eval_set=st.eval_set, n_pos_available=int(st.pos_mask.sum()), n_pos=int(n_in),
                                negatives_available=int(st.neg_mask.sum()),
                                reason=f"{n_in} positive(s) in the {prevalence:g}-prevalence frame "
                                       f"(< min_positives={min_positives})"))
            continue
        groups = [U.metric_group(m, point_permutations, ci_permutations) for m in METRICS]
        res = U.summarise_groups(long, cons, _note(st, cons.attrs, long_seconds),
                                 frame_seed=D.set_seed(seed, st.eval_set), groups=groups, n_bootstrap=n_bootstrap,
                                 seed=seed, n_jobs=n_jobs, metric_notes={"tpr_at_5": perm_note})
        out[st.eval_set] = [res[m] for m in METRICS]
    return out, skipped


def is_subgroup_set(eval_set: str) -> bool:
    return str(eval_set).startswith(PREFIX)


__all__ = ["AGE_TOKENS", "METRICS", "MIN_POSITIVES", "PREFIX", "SEX_TOKENS", "SOURCE_TOKENS", "Stratum", "TASK",
           "is_subgroup_set", "p5_codes", "strata", "subgroup_sets", "token"]
