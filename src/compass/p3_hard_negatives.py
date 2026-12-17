"""P3 -- prevalence-matched hard-negative sets (PLAN.md S1.4).

At the Challenge's ~2% prevalence a near-perfect ranker scores TPR@5% ~ 1.0,
so all of the difficulty lives in the negatives. Two kinds are available in
the training corpora:

* **hard** -- CODE-15% negatives: same country, same hospital network, same
  acquisition chain as the positives. Telling these apart requires disease.
* **easy** -- PTB-XL negatives: Germany, 500 Hz, different devices. Telling
  these apart requires only geography (project constraint 3).

:func:`build_arms` makes ``n_replicates`` eval frames per arm at exactly
``prevalence``. Both arms of a replicate share **one positive subset**;
each arm draws its own negatives without replacement from its source.
:func:`summarise` reports the mean over replicates and the easy-minus-hard
gap, which is the sentence PLAN.md wants: how much apparent skill is telling
Brazil from Germany.

**Prevalence is held, positives are not.** TPR@5% is a function of
prevalence (the 5% capacity is a share of the whole frame), so the two arms
must sit at the same prevalence or the gap measures composition instead of
negatives. A fold has ~1.5k positives, which at 2% needs ~75k negatives;
CODE-15% supplies about that, PTB-XL about 4.4k. When a source cannot supply
``n_pos * (1-p)/p`` negatives, the *positives* are subsampled to
``round(n_neg_available * p/(1-p))`` and the negatives are used in full --
never the other way round, which would run the short arm at whatever
prevalence the supply happens to give (verified on synthetic data to yield a
gap of the wrong sign with identical negative distributions). The positive
subset is drawn afresh per replicate and shared across arms, so replicates
differ even when an arm's negatives are exhausted, and the gap stays paired.
Achieved prevalence, ``n_pos`` and the ``short`` flag travel in
``frame.attrs`` and in the registry ``notes``.

Intervals: the bootstrap is paired within each replicate -- one positive
resample per replicate shared by both arms, negatives resampled per arm --
and the statistic is the mean over replicates (difference of means for the
gap). Point estimates use ``point_permutations``; replicates use
``ci_permutations``. :func:`summarise` refuses to emit ``P3_gap`` when the
arms' achieved prevalences differ by more than ``prevalence_tolerance``
(relative), which with :func:`build_arms` cannot happen; the guard is for
frames built by hand.

If a source has no negatives in the fold (e.g. PTB-XL not yet converted),
that arm is skipped and the gap is not reported.
"""

from __future__ import annotations

from functools import partial
from typing import Literal, Optional, Sequence

import numpy as np
import pandas as pd

from src.eval import metrics as M
from src.eval.report import ScalarResult, parallel_replicates

Negatives = Literal["code", "ptbxl", "samitrop"]

SOURCE_NAME = {"code": "CODE-15%", "ptbxl": "PTB-XL", "samitrop": "SaMi-Trop"}
EVAL_NAME = {"code": "P3_hard_negatives", "ptbxl": "P3_easy_negatives"}
ARM_OF = {"code": "hard", "ptbxl": "easy"}


def n_negatives_for(n_pos: int, prevalence: float) -> int:
    """Negatives needed so that ``n_pos / (n_pos + n_neg) == prevalence``."""
    if not 0 < prevalence < 1:
        raise ValueError("prevalence must be in (0, 1)")
    return int(round(n_pos * (1.0 - prevalence) / prevalence))


def n_positives_for(n_neg: int, prevalence: float) -> int:
    """Positives that ``n_neg`` negatives support at ``prevalence``."""
    if not 0 < prevalence < 1:
        raise ValueError("prevalence must be in (0, 1)")
    return int(round(n_neg * prevalence / (1.0 - prevalence)))


def _pos_neg(meta_df: pd.DataFrame, negatives: str) -> tuple[np.ndarray, np.ndarray]:
    label = meta_df["label"].to_numpy(dtype=np.float64)
    pos_idx = np.flatnonzero(label == 1.0)
    neg_idx = np.flatnonzero((label == 0.0) & (meta_df["source"].to_numpy() == SOURCE_NAME[negatives]))
    return pos_idx, neg_idx


def _draw_positives(pos_idx: np.ndarray, n_take: int, n_replicates: int, rng) -> list[np.ndarray]:
    """One sorted positive subset per replicate (all of them when nothing is short)."""
    if n_take >= len(pos_idx):
        return [np.sort(pos_idx)] * n_replicates
    return [np.sort(rng.choice(pos_idx, size=n_take, replace=False)) for _ in range(n_replicates)]


def build(
    meta_df: pd.DataFrame,
    scores: np.ndarray,
    prevalence: float = 0.02,
    negatives: Negatives = "code",
    n_replicates: int = 5,
    seed: int = 0,
    *,
    positives: Optional[Sequence[np.ndarray]] = None,
) -> list[pd.DataFrame]:
    """Frames at exactly ``prevalence`` from one negative source.

    ``meta_df`` needs ``label`` (post-policy; NaN rows ignored) and ``source``.
    ``positives`` fixes the per-replicate positive subsets (row positions in
    ``meta_df``); :func:`build_arms` uses it to share positives across arms.
    Without it, positives are subsampled here when the source is short. Each
    frame carries a ``replicate`` column and its composition in ``attrs``.
    When neither positives nor negatives vary between replicates the list is
    collapsed to one frame (``attrs['collapsed_replicates']``) -- copies
    would only multiply the scoring cost.
    """
    if negatives not in SOURCE_NAME:
        raise ValueError(f"negatives must be one of {sorted(SOURCE_NAME)}")
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(meta_df):
        raise ValueError("scores must align with meta_df rows")

    df = meta_df.copy()
    df["score"] = scores
    pos_idx, neg_idx = _pos_neg(df, negatives)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return []

    rng = np.random.default_rng(seed)
    if positives is None:
        n_pos_take = min(len(pos_idx), n_positives_for(len(neg_idx), prevalence))
        pos_draws = _draw_positives(pos_idx, n_pos_take, n_replicates, rng)
    else:
        pos_draws = [np.sort(np.asarray(p, dtype=np.int64)) for p in positives]
        if len(pos_draws) != n_replicates:
            raise ValueError("positives must hold one array per replicate")
        n_pos_take = len(pos_draws[0])
        if any(len(p) != n_pos_take for p in pos_draws):
            raise ValueError("every positive subset must have the same size")
    if n_pos_take == 0:
        return []
    want = n_negatives_for(n_pos_take, prevalence)
    take = min(want, len(neg_idx))
    short = n_pos_take < len(pos_idx) or take < want
    fixed_pos = n_pos_take >= len(pos_idx)
    collapsed = fixed_pos and take == len(neg_idx) and n_replicates > 1
    n_frames = 1 if collapsed else n_replicates

    out = []
    for r in range(n_frames):
        chosen = neg_idx if take == len(neg_idx) else rng.choice(neg_idx, size=take, replace=False)
        idx = np.concatenate([pos_draws[r], chosen])
        frame = df.iloc[np.sort(idx)].reset_index(drop=True)
        frame["replicate"] = r
        frame.attrs.update(
            negatives=negatives, target_prevalence=prevalence,
            achieved_prevalence=n_pos_take / len(idx),
            n_pos=n_pos_take, n_pos_available=len(pos_idx), n_neg=take,
            negatives_available=len(neg_idx), short=short,
            collapsed_replicates=n_replicates if collapsed else None,
        )
        out.append(frame)
    return out


def build_arms(
    meta_df: pd.DataFrame,
    scores: np.ndarray,
    prevalence: float = 0.02,
    negatives: Sequence[Negatives] = ("code", "ptbxl"),
    n_replicates: int = 5,
    seed: int = 0,
) -> dict[str, list[pd.DataFrame]]:
    """``{arm: frames}`` with one positive subset per replicate shared by every arm.

    The subset size is the smallest any arm can support at ``prevalence``, so
    all arms sit at the target and the gap is paired on positives. Arms whose
    source has no negatives in the fold are absent from the result.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(meta_df):
        raise ValueError("scores must align with meta_df rows")
    pos_idx = None
    supported = {}
    for neg in negatives:
        p, n = _pos_neg(meta_df, neg)
        pos_idx = p
        if len(p) and len(n):
            supported[neg] = min(len(p), n_positives_for(len(n), prevalence))
    if not supported or pos_idx is None or len(pos_idx) == 0:
        return {}
    n_pos_take = min(supported.values())
    if n_pos_take == 0:
        return {}
    rng = np.random.default_rng(seed)
    pos_draws = _draw_positives(pos_idx, n_pos_take, n_replicates, rng)
    out = {}
    for i, neg in enumerate(supported):
        frames = build(meta_df, scores, prevalence, neg, n_replicates, seed + 1 + i, positives=pos_draws)
        if frames:
            out[ARM_OF.get(neg, neg)] = frames
    return out


def _paired_bootstrap(
    arms: dict[str, list[pd.DataFrame]],
    *,
    n_bootstrap: int,
    seed: int,
    ci_permutations: int,
    point_permutations: int,
    metric_name: str,
    n_jobs: int = 1,
) -> dict[str, tuple[float, float, float]]:
    """Mean-over-replicates per arm and every pairwise gap, paired on positives.

    Returns ``{arm: (point, lo, hi), "gap:<a>-<b>": (point, lo, hi), ...}``.
    Replicate ``r`` of every arm must hold the same positives (same
    ``record`` set); a single-frame arm is broadcast against a multi-frame one
    when its positives match every replicate (the collapsed case).
    """
    if metric_name == "tpr_at_5":
        full = partial(M.challenge_score, num_permutations=point_permutations)
        cheap = partial(M.challenge_score, num_permutations=ci_permutations)
    elif metric_name == "auroc":
        full = cheap = M.auroc
    else:
        raise ValueError(metric_name)

    names = list(arms)
    n_rep = max(len(f) for f in arms.values())
    prepared: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    pos_records: list[Optional[np.ndarray]] = [None] * n_rep
    for arm in names:
        frames = arms[arm]
        if len(frames) not in (1, n_rep):
            raise ValueError("P3 arms must have the same number of replicates (or one collapsed frame)")
        lst = []
        for r in range(n_rep):
            f = frames[r if len(frames) == n_rep else 0]
            lab = f["label"].to_numpy(dtype=np.float64)
            sc = f["score"].to_numpy(dtype=np.float64)
            p = np.flatnonzero(lab == 1.0)
            n = np.flatnonzero(lab == 0.0)
            rec = f["record"].to_numpy()[p] if "record" in f.columns else p
            if pos_records[r] is None:
                pos_records[r] = rec
            elif len(rec) != len(pos_records[r]) or not np.array_equal(rec, pos_records[r]):
                raise ValueError("P3 frames must share the same positives within a replicate")
            lst.append((lab, sc, p, n))
        prepared[arm] = lst

    def arm_mean(arm, fn, pos_draws, rng):
        vals = []
        for r, (lab, sc, p, n) in enumerate(prepared[arm]):
            if pos_draws is None:
                idx = np.concatenate([p, n])
            else:
                idx = np.concatenate([p[pos_draws[r]], rng.choice(n, size=len(n), replace=True)])
            vals.append(float(fn(lab[idx], sc[idx])))
        return float(np.mean(vals))

    point = {a: arm_mean(a, full, None, None) for a in names}
    n_pos = [len(prepared[names[0]][r][2]) for r in range(n_rep)]

    def replicate(_b: int, rng: np.random.Generator):
        pos_draws = [rng.integers(0, k, size=k) for k in n_pos]
        return [arm_mean(a, cheap, pos_draws, rng) for a in names]

    reps_list = parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs)
    reps_arr = np.asarray(reps_list, dtype=float).reshape(-1, len(names))
    reps = {a: reps_arr[:, i] for i, a in enumerate(names)}

    out: dict[str, tuple[float, float, float]] = {}
    for a in names:
        lo, hi = np.percentile(reps[a], [2.5, 97.5])
        out[a] = (point[a], float(lo), float(hi))
    for i, a in enumerate(names):
        for bname in names[i + 1:]:
            d = reps[a] - reps[bname]
            lo, hi = np.percentile(d, [2.5, 97.5])
            out[f"gap:{a}-{bname}"] = (point[a] - point[bname], float(lo), float(hi))
    return out


def summarise(
    hard: Sequence[pd.DataFrame],
    easy: Optional[Sequence[pd.DataFrame]] = None,
    *,
    n_bootstrap: int = M.N_BOOTSTRAP,
    seed: int = 0,
    ci_permutations: int = 16,
    point_permutations: int = 10**4,
    metrics: Sequence[str] = ("tpr_at_5", "auroc"),
    prevalence_tolerance: float = 0.1,
    n_jobs: int = 1,
) -> dict[str, list[ScalarResult]]:
    """Registry-ready scalars: ``P3_hard_negatives``, ``P3_easy_negatives``, ``P3_gap``.

    The gap is ``easy - hard`` on ``tpr_at_5`` (metric ``delta_tpr_at_5``):
    positive means the model looks better against foreign negatives than
    against same-cohort ones. It is emitted only when both arms' achieved
    prevalences are within ``prevalence_tolerance`` (relative) of each other.
    """
    arms: dict[str, list[pd.DataFrame]] = {}
    if hard:
        arms["hard"] = list(hard)
    if easy:
        arms["easy"] = list(easy)
    if not arms:
        return {}

    def note(frames):
        a = frames[0].attrs
        s = (f"mean over {len(frames)} replicates at prevalence "
             f"{a.get('achieved_prevalence', float('nan')):.4f} "
             f"(target {a.get('target_prevalence')}); negatives={a.get('negatives')}; "
             f"n_pos={a.get('n_pos')} of {a.get('n_pos_available')} positives")
        if a.get("short"):
            s += (f"; SHORT: {a.get('negatives_available')} negatives available, positives "
                  f"subsampled per replicate to hold prevalence")
        if a.get("collapsed_replicates"):
            s += f"; {a['collapsed_replicates']} replicates collapsed to 1 (identical frames)"
        s += f"; point permutations={point_permutations}; ci permutations={ci_permutations}"
        return s

    prev = {a: float(f[0].attrs.get("achieved_prevalence", np.nan)) for a, f in arms.items()}
    gap_ok = len(arms) == 2
    if gap_ok:
        ph, pe = prev["hard"], prev["easy"]
        gap_ok = np.isfinite(ph) and np.isfinite(pe) and abs(ph - pe) <= prevalence_tolerance * max(ph, pe)
        if not gap_ok:
            print(f"[P3] achieved prevalence hard={ph:.4f} easy={pe:.4f} differ by more than "
                  f"{prevalence_tolerance:.0%}; P3_gap not emitted")

    out: dict[str, list[ScalarResult]] = {}
    for metric in metrics:
        res = _paired_bootstrap(arms, n_bootstrap=n_bootstrap, seed=seed,
                                ci_permutations=ci_permutations,
                                point_permutations=point_permutations,
                                metric_name=metric, n_jobs=n_jobs)
        for arm, frames in arms.items():
            name = EVAL_NAME["code" if arm == "hard" else "ptbxl"]
            v, lo, hi = res[arm]
            out.setdefault(name, []).append(ScalarResult(
                metric=metric, value=v, ci_low=lo, ci_high=hi,
                n_pos=int(frames[0].attrs["n_pos"]), n_total=int(len(frames[0])),
                notes=note(frames)))
        if metric == "tpr_at_5" and gap_ok and "gap:hard-easy" in res:
            g, lo, hi = res["gap:hard-easy"]
            out["P3_gap"] = [ScalarResult(
                metric="delta_tpr_at_5", value=-g, ci_low=-hi, ci_high=-lo,
                n_pos=int(arms["hard"][0].attrs["n_pos"]),
                notes="gap=tpr(easy: PTB-XL negatives)-tpr(hard: CODE negatives), "
                      "paired on positives; prevalence "
                      f"hard={prev['hard']:.4f} easy={prev['easy']:.4f}; "
                      f"point permutations={point_permutations}; ci permutations={ci_permutations}")]
    return out


__all__ = ["build", "build_arms", "summarise", "n_negatives_for", "n_positives_for",
           "SOURCE_NAME", "EVAL_NAME", "ARM_OF"]
