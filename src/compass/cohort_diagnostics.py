"""S4C wave B diagnostics: reported, never decisive, except the H4 veto.

Sources: ``docs/journal/S4C_IMPROVE.md`` amendment B1 items 2 and 4;
research note R6 §7.2 item 1 and the B3 mechanism check.

The frames work on the >= 8 s records of one scored fold. As for the S4C
analogues (:mod:`src.compass.cohort_frames`), each frame is built at 2%
against >= 8 s CODE-15% negatives, scored with the fast official scorer and
seeded per eval set from the run seed.

``L2_sami_hard_normal_ecg``, ``L2_sami_hard_abnormal_ecg`` (``tpr_at_5``, ``auroc``)
    The SaMi-Trop analogue (``L2_sami_hard``), with its positives restricted to
    ``normal_ecg`` 1 or 0. R6 Table 2b describes these as positives dominated by
    membership and positives dominated by phenotype, respectively.
``L2_sami_pheno`` (``tpr_at_5``, ``auroc``)
    Every >= 8 s SaMi-Trop positive, against the >= 8 s CODE-15% negatives
    whose ECG is not flagged normal (``normal_ecg == 0``). This is the
    phenotype-matched frame. It is closer to a SaMi-Trop 3 whose negatives come
    from the same study context.
``L2_code_neg_top5`` (``share_RBBB``, ``share_LBBB``, ``share_1dAVb``, ``share_AF``)
    The top set is the ``ceil(0.05 n)`` highest-scored of the ``n`` >= 8 s
    CODE-15% negatives. Ties are broken by record id, so the set does not depend
    on row order. The metric is the share of the top set labelled with each
    conduction finding (``exams.csv`` through the metadata). In the registry,
    ``n_pos`` is the count and ``n_total`` the size of the top set, so shares
    pool over runs as ``sum(n_pos) / sum(n_total)``. The interval is a 1000x
    bootstrap of the negatives.

H4's mechanical veto (B1 item 2) pools ``share_RBBB`` this way over H4's and
the comparator's inner-fold-3 runs. Nothing is written to disk here.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from src.compass import cohort_frames as CF
from src.compass import duration as D
from src.compass import provenance_frames as PF
from src.eval import metrics as M
from src.eval.report import ScalarResult, parallel_replicates

TASK = "S4C.diag"
CODE, SAMI = CF.CODE, CF.SAMI
SAMI_SPLIT = ("L2_sami_hard_normal_ecg", "L2_sami_hard_abnormal_ecg")
PHENO = "L2_sami_pheno"
TOP = "L2_code_neg_top5"
TOP_FRACTION = 0.05
#: conduction findings whose share among the top-scored negatives is reported (``share_<column>``)
FINDINGS = ("RBBB", "LBBB", "1dAVb", "AF")
EVAL_SETS = (*SAMI_SPLIT, PHENO, TOP)


def is_diag_set(eval_set: str) -> bool:
    return eval_set in EVAL_SETS


def frame_masks(long: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """``name -> (positives, negatives, note)`` on the >= 8 s rows ``long``."""
    lab = long["label"].to_numpy(dtype=np.float64)
    src = long["source"].to_numpy()
    nor = long["normal_ecg"].to_numpy(dtype=np.float64)
    code_neg = (lab == 0.0) & (src == CODE)
    sami_pos = (lab == 1.0) & (src == SAMI)
    return {
        SAMI_SPLIT[0]: (sami_pos & (nor == 1.0), code_neg, f"{CODE}; positives={SAMI} with normal_ecg=1"),
        SAMI_SPLIT[1]: (sami_pos & (nor == 0.0), code_neg, f"{CODE}; positives={SAMI} with normal_ecg=0"),
        PHENO: (sami_pos, code_neg & (nor == 0.0), f"{CODE} with normal_ecg=0 (phenotype-matched); positives={SAMI}"),
    }


def top_set(scores: np.ndarray, record_rank: np.ndarray, fraction: float = TOP_FRACTION) -> np.ndarray:
    """Positions of the ``ceil(fraction * n)`` highest ``scores``, ties broken by ``record_rank`` (the rank of
    the record id), so the set does not depend on row order."""
    n = len(scores)
    k = int(math.ceil(fraction * n - 1e-9))
    return np.lexsort((record_rank, -np.asarray(scores, dtype=np.float64)))[:k]


def top_shares(neg: pd.DataFrame, findings=FINDINGS, fraction: float = TOP_FRACTION, *, seed: int = 0,
               n_bootstrap: int = M.N_BOOTSTRAP, n_jobs: int = 1) -> list[ScalarResult]:
    """``share_<finding>`` among the top-scored ``neg`` rows (a finding missing on a row counts as absent and is
    reported in the note)."""
    if len(neg) == 0:
        return []
    neg = neg.reset_index(drop=True)
    flags = {f: np.nan_to_num(neg[f].to_numpy(dtype=np.float64), nan=0.0) == 1.0 for f in findings}
    n_missing = {f: int(neg[f].isna().sum()) for f in findings}
    scores = neg["score"].to_numpy(dtype=np.float64)
    rank = np.unique(neg["record"].astype(str).to_numpy(), return_inverse=True)[1].reshape(-1)
    top = top_set(scores, rank, fraction)
    points = {f: float(flags[f][top].mean()) for f in findings}

    def replicate(_b: int, rng: np.random.Generator) -> list[float]:
        idx = rng.choice(len(neg), size=len(neg), replace=True)
        t = idx[top_set(scores[idx], rank[idx], fraction)]
        return [float(flags[f][t].mean()) for f in findings]

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    reps = reps.reshape(-1, len(findings))
    out = []
    for j, f in enumerate(findings):
        lo, hi, ext = D._interval(reps[:, j], points[f])
        note = (f"{TOP}: top {fraction:g} (ceil, ties by record) of {len(neg)} >= 8 s {CODE} negatives by score "
                f"= {len(top)} records; share labelled {f} (metadata from exams.csv; {n_missing[f]} negatives "
                f"lack the label and count as absent); interval: {n_bootstrap}x bootstrap of the negatives")
        out.append(ScalarResult(metric=f"share_{f}", value=points[f], ci_low=lo, ci_high=hi,
                                n_pos=int(flags[f][top].sum()), n_total=int(len(top)),
                                notes="; ".join(x for x in (note, ext) if x)))
    return out


def diagnostic_sets(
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
    """The module's eval sets for one scored fold. ``fold`` needs ``normal_ecg``, ``duration_s`` and, for
    ``L2_code_neg_top5``, the :data:`FINDINGS` columns."""
    long = PF._long(fold, long_seconds)
    out: dict[str, list[ScalarResult]] = {}
    if long.empty:
        return out
    kw = dict(n_bootstrap=n_bootstrap, ci_permutations=ci_permutations, point_permutations=point_permutations,
              n_jobs=n_jobs)
    for name, (pos, neg, what) in frame_masks(long).items():
        cons = D.construct(long, pos, neg, prevalence=prevalence, n_replicates=n_replicates)
        if cons is None or cons.n_pos < min_positives:
            have = cons.n_pos if cons is not None else int(pos.sum())
            print(f"[cohort-diag] {name}: {have} positive(s) (< min_positives={min_positives}); not reported")
            continue
        note = D._frames_note(name, cons.attrs, what, long_seconds)
        out[name] = CF.summarise(long, cons, note, frame_seed=D.set_seed(seed, name), seed=seed, **kw)
    if all(f in long.columns for f in FINDINGS):
        lab, src = long["label"].to_numpy(dtype=np.float64), long["source"].to_numpy()
        neg = long[(lab == 0.0) & (src == CODE)]
        res = top_shares(neg, seed=D.set_seed(seed, TOP), n_bootstrap=n_bootstrap, n_jobs=n_jobs)
        if res:
            out[TOP] = res
    else:
        print(f"[cohort-diag] {TOP}: finding columns missing; not reported")
    return out


def pooled_share(rows: list[dict]) -> Optional[dict]:
    """``sum(n_pos) / sum(n_total)`` over registry rows of one ``share_*`` metric; ``None`` without rows."""
    if not rows:
        return None
    k, n = sum(int(r["n_pos"]) for r in rows), sum(int(r["n_total"]) for r in rows)
    return {"share": k / n if n else float("nan"), "count": k, "n_top": n, "n_runs": len(rows)}


__all__ = ["EVAL_SETS", "FINDINGS", "PHENO", "SAMI_SPLIT", "TASK", "TOP", "diagnostic_sets", "frame_masks",
           "is_diag_set", "pooled_share", "top_set", "top_shares"]
