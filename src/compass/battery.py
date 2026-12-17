"""The compass battery: turn one fold's scores into every proxy's eval frames.

One call, :func:`run_battery`, takes the reporting fold's scores and returns a
dict keyed by the ARCHITECTURE.md ``eval_set`` names whose values are either a
predictions frame (scored by :func:`src.eval.report.register`) or one or more
:class:`ScalarResult` (written by :func:`src.eval.report.register_scalar`).
``src/run.py`` is the only intended caller; the tests call it on a synthetic
world.

What is and is not here
-----------------------
* ``outer_fold_all`` and ``cohort_<name>``: the fold at native composition and
  its per-source subsets (``include_base=True``).
* P2 (both definitions), P3 (hard from CODE, easy from PTB-XL, one positive
  subset per replicate shared by both arms), P4 (needs ``features`` and
  ``inner_mask``), P5 (groups without ``source``; see that module for why).
* S1.8's duration-aware sets (:mod:`src.compass.duration`): ``L2_*``, the
  >= 8 s records rebuilt at a fixed 2% prevalence, from the fold alone; and
  ``DA_*``, the fold rescored after removing the duration offset. ``DA_*``
  needs ``train_scores_by_record``, the training pool's scores (the offset is
  never estimated on the reporting fold); without them it is skipped with a
  note. Both are scalars only, and their frames are not written: like the
  ``REP_*`` sets they are determined by the saved predictions and the seed.
* P1 is **not** computed here. Corrupting signals needs the encoder, which a
  separate module drives; :func:`run_p1` accepts its precomputed corrupted
  scores and reduces them to ``P1_<corruption>_s<tier>`` and ``P1_worst``.

Every interval is 1000x by default (project rule 5); ``n_bootstrap`` is
exposed so the tests can run in seconds, and ``ci_permutations`` for the
reason given in :mod:`src.eval.report`.
"""

from __future__ import annotations

import re
from functools import partial
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.compass import duration, p2_near_normal, p3_hard_negatives, p4_probes, p5_worst_group
from src.eval import metrics as M
from src.eval.report import PRED_COLUMNS, ScalarResult

#: Registry-safe cohort tokens for the ``cohort_<name>`` eval sets.
COHORT_TOKEN = {"CODE-15%": "code15", "SaMi-Trop": "samitrop", "PTB-XL": "ptbxl"}

#: Grouping columns carried into every predictions frame when present.
GROUP_COLUMNS = ("near_normal_six", "normal_ecg", "age_band", "sex", "fs", "duration_s",
                 "outer_fold", "inner_fold")


def cohort_token(source: str) -> str:
    return COHORT_TOKEN.get(source, re.sub(r"[^a-z0-9]+", "", source.lower()))


def eval_frame(meta_df: pd.DataFrame, scores_by_record: Mapping[str, float] | pd.Series) -> pd.DataFrame:
    """Rows of ``meta_df`` that were scored and are labelled, with a ``score`` column.

    Keeps the original positional index in ``row`` so P4 can map back to the
    feature cache.
    """
    s = pd.Series(scores_by_record, dtype=float) if not isinstance(scores_by_record, pd.Series) else scores_by_record.astype(float)
    if s.index.has_duplicates:
        raise ValueError("scores_by_record has duplicate records")
    has = meta_df["record"].isin(s.index).to_numpy()
    df = meta_df.loc[has].copy()
    df["row"] = np.flatnonzero(has)
    df["score"] = s.reindex(df["record"]).to_numpy()
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    keep = [c for c in (*PRED_COLUMNS, "row", *GROUP_COLUMNS) if c in df.columns]
    return df[keep].reset_index(drop=True)


def base_frames(fold: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """``outer_fold_all`` plus one ``cohort_<name>`` per source with both classes."""
    out = {"outer_fold_all": fold}
    for src, sub in fold.groupby("source", sort=True):
        if sub["label"].nunique() == 2:
            out[f"cohort_{cohort_token(str(src))}"] = sub.reset_index(drop=True)
    return out


def run_battery(
    run_dir,
    meta_df: pd.DataFrame,
    scores_by_record: Mapping[str, float] | pd.Series,
    features=None,
    inner_mask: Optional[np.ndarray] = None,
    *,
    seed: int = 0,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    p3_replicates: int = 5,
    p3_prevalence: float = 0.02,
    p4_max_train: int = 20000,
    min_positives: int = 5,
    min_negatives: int = 5,
    point_permutations: int = 10**4,
    n_jobs: int = 1,
    include_base: bool = True,
    proxies: Sequence[str] = ("P2", "P3", "P4", "P5", "L2", "DA"),
    train_scores_by_record: Optional[Mapping[str, float] | pd.Series] = None,
    l2_prevalence: float = duration.PREVALENCE,
    l2_replicates: int = duration.N_REPLICATES,
) -> dict[str, Any]:
    """Run P2-P5 and the S1.8 sets on the scored fold. See the module docstring for the shape.

    Parameters
    ----------
    run_dir
        Where the caller will write predictions; unused here except to keep
        the contract signature (frames are written by ``register``).
    meta_df
        The **full** metadata frame with a post-policy ``label`` column
        (NaN = dropped). Its positional index is the feature-cache row.
    scores_by_record
        ``record -> logit`` for the reporting fold.
    features, inner_mask
        ``[N,12,768]`` cache and a boolean mask over ``meta_df`` rows naming
        the training pool; both needed for P4, otherwise P4 is skipped.
    point_permutations, n_jobs
        Permutation count for the interior point estimates and worker count
        for the bootstraps (:func:`src.eval.report.parallel_replicates`);
        every scalar's ``notes`` records the counts used.
    train_scores_by_record
        ``record -> logit`` for the training pool (records outside the
        reporting fold; a clash raises). Only ``DA_*`` reads it.
    l2_prevalence, l2_replicates
        The ``L2_*`` target prevalence and replicate count (2%, 5).
    """
    fold = eval_frame(meta_df, scores_by_record)
    out: dict[str, Any] = {}
    if fold.empty or fold["label"].nunique() < 2:
        print("[battery] fold has fewer than two classes; nothing to compute")
        return out
    scores = fold["score"].to_numpy()

    if include_base:
        out.update(base_frames(fold))

    if "P2" in proxies:
        for definition in ("six", "normal_ecg"):
            col = p2_near_normal.NEAR_NORMAL_COLUMN[definition]
            if col not in fold.columns:
                print(f"[battery] P2 definition {definition!r}: column {col!r} missing; skipped")
                continue
            res = p2_near_normal.frames(fold, scores, definition, min_positives=min_positives,
                                        n_bootstrap=n_bootstrap, seed=seed,
                                        ci_permutations=ci_permutations,
                                        point_permutations=point_permutations, n_jobs=n_jobs)
            res.pop("_counts", None)
            out.update(res)

    if "P3" in proxies:
        arms = p3_hard_negatives.build_arms(fold, scores, p3_prevalence, ("code", "ptbxl"),
                                            p3_replicates, seed)
        hard, easy = arms.get("hard", []), arms.get("easy", [])
        for i, f in enumerate(hard):
            out[f"P3_hard_negatives_r{i}"] = f
        for i, f in enumerate(easy):
            out[f"P3_easy_negatives_r{i}"] = f
        out.update(p3_hard_negatives.summarise(hard, easy, n_bootstrap=n_bootstrap, seed=seed,
                                               ci_permutations=ci_permutations,
                                               point_permutations=point_permutations, n_jobs=n_jobs))

    if "P4" in proxies:
        if features is None or inner_mask is None:
            print("[battery] P4 needs features and inner_mask; skipped")
        else:
            test_mask = np.zeros(len(meta_df), dtype=bool)
            test_mask[fold["row"].to_numpy()] = True
            probes = p4_probes.run(features, meta_df, np.asarray(inner_mask, dtype=bool), test_mask,
                                   seed=seed, max_train=p4_max_train, n_bootstrap=n_bootstrap)
            out.update({k: v.as_scalar() for k, v in probes.items()})

    if "P5" in proxies:
        grp = p5_worst_group.groups(fold)
        out.update(p5_worst_group.worst(fold["label"].to_numpy(), scores, grp,
                                        min_positives=min_positives, min_negatives=min_negatives,
                                        n_bootstrap=n_bootstrap, seed=seed,
                                        ci_permutations=ci_permutations,
                                        point_permutations=point_permutations, n_jobs=n_jobs))

    wanted = tuple(p for p in ("L2", "DA") if p in proxies)
    if wanted:
        train = None
        if "DA" in wanted and train_scores_by_record is not None:
            train = eval_frame(meta_df, train_scores_by_record)
        out.update(duration.duration_sets(fold, train, proxies=wanted, prevalence=l2_prevalence,
                                          n_replicates=l2_replicates, seed=seed, min_positives=min_positives,
                                          n_bootstrap=n_bootstrap, ci_permutations=ci_permutations,
                                          point_permutations=point_permutations, n_jobs=n_jobs))
    return out


def run_p1(
    corrupted: Mapping[str, pd.DataFrame],
    *,
    n_bootstrap: int = M.N_BOOTSTRAP,
    seed: int = 0,
    ci_permutations: int = 16,
) -> dict[str, Any]:
    """Reduce precomputed corrupted-score frames to P1 eval sets.

    ``corrupted`` maps ``P1_<corruption>_s<tier>`` to a frame with ``label``,
    ``score`` (the corrupted-copy logit) and ``clean_score`` (the same record's
    clean logit) plus the contract columns. Returns each frame (for
    ``tpr_at_5``/``auroc`` via ``register``), a ``delta_tpr_at_5`` scalar per
    frame with a paired bootstrap (clean and corrupted resampled with the same
    indices), and ``P1_worst``: the lowest corrupted ``tpr_at_5`` over all
    frames, with that frame's interval.
    """
    out: dict[str, Any] = {}
    worst_name, worst_val, worst_ci = None, np.inf, (np.nan, np.nan)
    cheap = partial(M.challenge_score, num_permutations=ci_permutations)
    for name, df in corrupted.items():
        if not name.startswith("P1_"):
            raise ValueError(f"P1 frame names must start with 'P1_', got {name!r}")
        for c in ("label", "score", "clean_score"):
            if c not in df.columns:
                raise ValueError(f"P1 frame {name!r} lacks {c!r}")
        lab = df["label"].to_numpy(dtype=float)
        cor = df["score"].to_numpy(dtype=float)
        cln = df["clean_score"].to_numpy(dtype=float)
        out[name] = df

        point = float(M.delta_tpr_at_5(lab, cln, cor))
        tpr_point = float(M.challenge_score(lab, cor))
        pos, neg = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
        rng = np.random.default_rng(seed)
        d = np.empty(n_bootstrap)
        t = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            t[b] = cheap(lab[idx], cor[idx])
            d[b] = cheap(lab[idx], cln[idx]) - t[b]
        dlo, dhi = np.percentile(d, [2.5, 97.5])
        tlo, thi = np.percentile(t, [2.5, 97.5])
        out[f"{name}__delta"] = ScalarResult("delta_tpr_at_5", point, float(dlo), float(dhi),
                                            n_pos=int(lab.sum()), n_total=len(lab),
                                            notes=f"{name}: tpr(clean)-tpr(corrupted), paired")
        if tpr_point < worst_val:
            worst_name, worst_val, worst_ci = name, tpr_point, (float(tlo), float(thi))
    if worst_name is not None:
        out["P1_worst"] = ScalarResult("tpr_at_5", worst_val, worst_ci[0], worst_ci[1],
                                       notes=f"worst corruption/tier={worst_name}")
    return out


__all__ = ["COHORT_TOKEN", "GROUP_COLUMNS", "base_frames", "cohort_token", "eval_frame",
           "run_battery", "run_p1"]
