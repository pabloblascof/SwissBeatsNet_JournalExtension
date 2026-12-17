"""Stage 3 baselines on the runner's world: one config x one seed x one reporting fold.

::

    python -m src.baselines.run_baseline --config configs/baselines/random.yaml --seed 0 --outer-fold 2
    python -m src.baselines.run_baseline --config configs/baselines/demographics.yaml --seed 0 --dry-run
    python -m src.baselines.run_baseline --config configs/baselines/classical_gbm.yaml --seed 0 --force

Same CLI shape, the same ``results/runs/<run_id>/`` layout and the same
registry road as :mod:`src.run`; the head fit is replaced by a classical
model. Everything that decides *which records* a run may read is imported
from :mod:`src.run` rather than re-implemented: :func:`src.run.load_world`,
:func:`src.run.select_labels`, :func:`src.run.plan_rows` (which runs the
leakage guard on the actual rows), :func:`src.run.register_results`,
:func:`src.run._pred_frame` and :func:`src.run.existing_run`. A baseline
therefore sees exactly the fold, the label policy and the battery the anchor
sees (PLAN.md Stage 3 fairness principle), and the leakage guard trips for it
exactly as it would for a head run.

Baselines (``baseline.name`` in the YAML; ``model`` must be ``baseline_<name>``):

``random`` (S3.1, objective ``none``)
    Scores are seeded ``U(0, 1)`` noise. One draw is a single sample of the
    ranker's score distribution, so the registry row is the **Monte-Carlo
    expectation**: ``tpr_at_5`` and ``auroc`` on ``outer_fold_all`` and every
    ``cohort_*`` set are the mean over ``n_draws`` (default 200) independent
    draws and the interval is the 2.5-97.5 percentile over draws (written
    with :func:`src.eval.report.register_scalar`, notes ``monte_carlo
    n_draws=...``). The expected TPR@5% of a random ranker is ~0.05
    *regardless of prevalence*: the top-5% capacity set is a uniform sample
    of the fold, so it captures 5% of the positives in expectation whatever
    their share of the fold. (The Challenge metric's value under chance is
    the capacity fraction, not the prevalence.) The battery (P2, P3, P5) runs
    on draw 0 so the baseline has the same eval sets as every other model;
    P4 is skipped because a random ranker has no representation to probe.

``demographics`` (S3.2)
    ``LogisticRegression(class_weight="balanced", max_iter=2000)`` on
    standardised ``[age, age^2, sex_male]``. PLAN.md: "if a trivial
    risk-factor model rivals the network -- especially on the asymptomatic
    proxy -- that is a headline finding."

``demographics_plus_labels`` (S3.2)
    The same plus the six CODE conduction labels (``1dAVb, RBBB, LBBB, SB,
    ST, AF``), NaN -> 0, and one missingness indicator per source
    (``six_missing_<source>``). **Read this before citing it:** the six are
    NaN for every SaMi-Trop record and present for every CODE-15% and PTB-XL
    record (metadata, D-017), so ``six_missing_samitrop`` *is* SaMi-Trop
    membership, and SaMi-Trop is 100% positive. The indicator therefore
    hands the model cohort identity, which is project constraint 3 made
    explicit rather than hidden; it is the honest ceiling of what the
    metadata alone yields. ``baseline.six_missing_indicator: none`` drops
    the indicators for the version that only sees the labels. PTB-XL's six
    are cardiologist SCP statements (``code_present``), CODE's are
    text-mined -- different provenance, same column (D-017).

``classical_gbm`` (S3.3)
    ``HistGradientBoostingClassifier(class_weight="balanced", max_iter=300)``
    on the hand-crafted features of :mod:`src.baselines.features_classical`
    (NaN-native, no imputation). Early stopping is on the inner-fold
    validation split ``inner_fold == seed % n_inner`` of the training pool
    -- never the reporting fold: the model is fitted for the full
    ``max_iter`` with sklearn's own early stopping off, then the iteration
    count is chosen by ``baseline.select_metric`` on the held-out inner fold
    via ``staged_decision_function``, every ``baseline.eval_every``
    iterations. The default is ``worst_group`` -- the worst per-group
    Challenge score over the P5 strata of the validation rows
    (``src.compass.p5_worst_group.groups`` / ``eligible_mask`` and
    ``src.eval.metrics.worst_group``, the same rule :mod:`src.train.head`
    applies to the anchor's head), so the baseline is selected under
    project rule 6 exactly as the anchor and the objective sweep are;
    ``tpr_at_5`` and ``auroc`` on the whole validation fold are available
    for ablation. If the validation fold has no eligible P5 stratum (a
    label-only condition, independent of the model), selection falls back
    to ``tpr_at_5`` and ``fit_log.select_metric_effective`` says so. Test
    scores are the staged output at the chosen iteration.

    Rows whose classical features failed to build are dropped from the
    training pool (and its inner validation fold) only; the **reporting fold
    is never thinned** -- the model is NaN-native and scores an all-NaN row
    from its base rate, so ``n_total`` of ``outer_fold_all`` matches the
    anchor's for the same fold. ``run.json`` records ``n_test_invalid_rows``.

Scores are logits (``decision_function``), so ``preds_*`` frames are on the
same scale as the anchor's. Every registry row's ``notes`` carries
``task=S3.x policy=<label_policy>`` (ARCHITECTURE.md, Notes convention);
``beta`` is null. Artefacts: ``preds_<eval_set>.parquet``, ``config.yaml``
(verbatim), ``run.json``, and ``model.pkl`` (joblib; supervised baselines) or
``model.json`` (random). Supervised baselines also write
``preds_train_pool_f<k>.parquet`` like the head runs.

P4 for supervised baselines probes the baseline's own design matrix (the
``[N, d]`` features it scores with, NaN -> training-pool median), passed to
the battery as ``[N, 1, d]`` so :func:`src.compass.p4_probes.lead_mean_features`
reduces it unchanged. For ``demographics_plus_labels`` the source probe is
trivially perfect for the reason above.

A baseline YAML must not carry a non-empty ``head`` block:
:func:`src.run.plan_rows` would read ``head.select_metric`` and hold out an
inner fold that the logistic-regression path never uses, silently shrinking
the training pool, so :func:`load_config` rejects it.

Config fields beyond :mod:`src.run`'s::

    task: S3.1                      # notes tag; defaults from the baseline name
    baseline:
      name: random | demographics | demographics_plus_labels | classical_gbm
      n_draws: 200                  # random
      six_missing_indicator: per_source | none   # demographics_plus_labels
      features_dir: classical       # classical_gbm: <features_root>/<features_dir>
      early_stopping: true          # classical_gbm: hold out inner_fold == seed % n_inner
      select_metric: worst_group    # classical_gbm: worst_group | tpr_at_5 | auroc
      val_permutations: 100         # classical_gbm: permutations for the selection Challenge score
      min_positives_per_group: 5    # classical_gbm, worst_group: P5 eligibility floors
      min_negatives_per_group: 5
      eval_every: 10                # classical_gbm: evaluate every k boosting iterations
      max_iter: 300
      learning_rate: 0.1
      max_leaf_nodes: 31
      C: 1.0                        # demographics: inverse regularisation
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import run as runmod  # noqa: E402
from src.baselines import BASELINES, TASK_BY_BASELINE  # noqa: E402
from src.baselines.features_classical import open_classical_features  # noqa: E402
from src.compass.battery import base_frames, eval_frame, run_battery  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402
from src.eval import report  # noqa: E402
from src.eval.report import ScalarResult  # noqa: E402

SIX = ("1dAVb", "RBBB", "LBBB", "SB", "ST", "AF")
SOURCE_TOKEN = {"CODE-15%": "code15", "SaMi-Trop": "samitrop", "PTB-XL": "ptbxl"}
SELECT_METRICS = ("worst_group", "tpr_at_5", "auroc")
MC_METRICS = ("tpr_at_5", "auroc")

BASELINE_DEFAULTS: dict[str, Any] = dict(
    n_draws=200, six_missing_indicator="per_source", features_dir="classical",
    early_stopping=True, select_metric="worst_group", val_permutations=100, eval_every=10,
    min_positives_per_group=5, min_negatives_per_group=5,
    max_iter=300, learning_rate=0.1, max_leaf_nodes=31, C=1.0,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_config(path: Path | str) -> tuple[dict[str, Any], str, str]:
    """:func:`src.run.load_config` plus the ``baseline`` block, validated.

    ``model`` must be ``baseline_<name>`` and ``objective`` ``none`` for
    ``random`` / ``supervised`` otherwise, so the registry names cannot drift
    from the code that produced the rows. ``task`` defaults from the name. A
    non-empty ``head`` block is refused (module docstring).
    """
    cfg, text, sha = runmod.load_config(path)
    if cfg.get("head"):
        raise ValueError("a baseline config must not carry a 'head' block "
                         f"(got {sorted(cfg['head'])}); it would hold out an inner fold the baseline never uses")
    b = dict(cfg.get("baseline") or {})
    name = b.get("name")
    if name not in BASELINES:
        raise ValueError(f"baseline.name must be one of {BASELINES}, got {name!r}")
    for k, v in BASELINE_DEFAULTS.items():
        b.setdefault(k, v)
    if b["select_metric"] not in SELECT_METRICS:
        raise ValueError(f"baseline.select_metric must be one of {SELECT_METRICS}")
    if b["six_missing_indicator"] not in ("per_source", "none"):
        raise ValueError("baseline.six_missing_indicator must be 'per_source' or 'none'")
    cfg["baseline"] = b
    want_model = f"baseline_{name}"
    if cfg["model"] != want_model:
        raise ValueError(f"model must be {want_model!r} for baseline {name!r}, got {cfg['model']!r}")
    want_obj = "none" if name == "random" else "supervised"
    if cfg["objective"] != want_obj:
        raise ValueError(f"objective must be {want_obj!r} for baseline {name!r}, got {cfg['objective']!r}")
    cfg.setdefault("task", TASK_BY_BASELINE[name])
    cfg["beta"] = None
    return cfg, text, sha


# ---------------------------------------------------------------------------
# Design matrices
# ---------------------------------------------------------------------------


def demographics_matrix(meta: pd.DataFrame, with_labels: bool = False,
                        six_missing_indicator: str = "per_source") -> tuple[np.ndarray, list[str]]:
    """``[N, d]`` float32 with NaN where the metadata is missing, plus column names.

    ``[age, age_sq, sex_male]`` and, with ``with_labels``, the six conduction
    labels (NaN -> 0) and ``six_missing_<source>`` indicators (see the module
    docstring for why those are cohort identity).
    """
    age = meta["age"].to_numpy(dtype=np.float64)
    sex = meta["sex"].map({"Male": 1.0, "Female": 0.0}).to_numpy(dtype=np.float64)
    cols = [age, age ** 2, sex]
    names = ["age", "age_sq", "sex_male"]
    if with_labels:
        six = meta[list(SIX)].to_numpy(dtype=np.float64)
        missing = np.isnan(six).any(axis=1)
        cols += [np.nan_to_num(six[:, j], nan=0.0) for j in range(six.shape[1])]
        names += list(SIX)
        if six_missing_indicator == "per_source":
            src = meta["source"].to_numpy()
            for s in sorted(set(src)):
                cols.append((missing & (src == s)).astype(np.float64))
                names.append(f"six_missing_{SOURCE_TOKEN.get(s, s)}")
    return np.stack(cols, axis=1).astype(np.float32), names


def classical_matrix(cfg: dict[str, Any], meta: pd.DataFrame) -> tuple[np.ndarray, list[str], np.ndarray, dict]:
    """The classical feature cache as ``(X [N, d], names, valid [N], records_check)``.

    Refuses a cache whose row count or record-order hash differs from the
    metadata (the same contract :func:`src.run.check_records_hash` enforces
    for encoder features).
    """
    d = runmod._resolve(cfg["features_root"]) / cfg["baseline"]["features_dir"]
    fc = open_classical_features(d)
    if fc["feats"].shape[0] != len(meta):
        raise ValueError(f"classical features have {fc['feats'].shape[0]} rows, metadata {len(meta)}: "
                         "row order contract broken")
    check = runmod.check_records_hash(meta, fc["meta"])
    return np.asarray(fc["feats"], dtype=np.float32), list(fc["names"]), np.asarray(fc["valid"], dtype=bool), check


def impute_median(X: np.ndarray, fit_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Non-finite (NaN or +/-inf) -> column median of the finite values over ``fit_rows``.

    Returns ``(X_imputed, medians)``; a column with no finite value gets 0.
    ``inf`` is treated like NaN so nothing non-finite reaches the P4 probe's
    ``StandardScaler`` / ``LogisticRegression``, which reject it.
    """
    Xf = np.where(np.isfinite(X), X, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an all-NaN column is handled below
        med = np.nanmedian(Xf[fit_rows], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    out = np.where(np.isfinite(X), X, med[None, :])
    return out.astype(np.float32), med.astype(np.float32)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def fit_logreg(X: np.ndarray, y: np.ndarray, seed: int, C: float = 1.0) -> dict[str, Any]:
    """Standardise then ``LogisticRegression(class_weight='balanced', max_iter=2000)``."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=float(C), random_state=seed)
    clf.fit(scaler.transform(X), y)
    return {"scaler": scaler, "clf": clf, "kind": "logreg"}


def score_logreg(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    return model["clf"].decision_function(model["scaler"].transform(X)).astype(np.float32)


def _val_metric(select_metric: str, b: dict[str, Any], y: np.ndarray, s: np.ndarray,
                groups: Optional[np.ndarray]) -> tuple[float, dict[str, Any]]:
    """Selection score of one staged output on the validation fold, as ``src.train.head._val_metric``.

    ``worst_group``: :func:`src.compass.p5_worst_group.eligible_mask` with the
    config's floors, then :func:`src.eval.metrics.worst_group` with the
    Challenge score at ``val_permutations``; returns NaN and an empty detail
    when no stratum is eligible. ``tpr_at_5``/``auroc``: the whole fold.
    """
    perm = int(b["val_permutations"])
    if select_metric == "tpr_at_5":
        return float(M.challenge_score(y, s, num_permutations=perm)), {}
    if select_metric == "auroc":
        return float(M.auroc(y, s)), {}
    if select_metric == "worst_group":
        if groups is None:
            raise ValueError("select_metric='worst_group' needs val groups")
        from src.compass.p5_worst_group import eligible_mask
        groups = np.asarray(groups)
        min_pos, min_neg = int(b["min_positives_per_group"]), int(b["min_negatives_per_group"])
        keep, counts = eligible_mask(y, groups, min_positives=min_pos, min_negatives=min_neg)
        if not keep.any():
            return float("nan"), {"worst_group": None, "n_groups": 0, "eligibility": counts}
        worst, name, per_group = M.worst_group(
            y[keep], s[keep], groups[keep],
            metric=lambda yy, ss: M.challenge_score(yy, ss, num_permutations=perm), min_positives=min_pos)
        return float(worst), {"worst_group": None if name is None else str(name),
                              "n_groups": len(per_group), "eligibility": counts}
    raise ValueError(f"unknown select_metric {select_metric!r}")


def fit_gbm(X: np.ndarray, y: np.ndarray, b: dict[str, Any], seed: int,
            val: Optional[tuple[np.ndarray, np.ndarray]] = None,
            val_groups: Optional[np.ndarray] = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """``HistGradientBoostingClassifier`` with the iteration count chosen on ``val``.

    sklearn's own early stopping is off (it would carve its own validation
    fraction out of the training rows, which is neither the inner fold nor
    reproducible across configs). With ``val`` the staged decision function
    is scored every ``eval_every`` iterations by ``select_metric`` (module
    docstring; ``worst_group`` needs ``val_groups``, the P5 strata of the
    validation rows) and the best count is kept; without ``val`` all
    ``max_iter`` are used. Returns ``(model, log)`` with the per-evaluation
    curve, the effective selection metric and, for ``worst_group``, the
    stratum that was worst at the chosen iteration in the log.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(
        max_iter=int(b["max_iter"]), learning_rate=float(b["learning_rate"]),
        max_leaf_nodes=int(b["max_leaf_nodes"]), class_weight="balanced",
        early_stopping=False, random_state=seed)
    clf.fit(X, y)
    n_iter = int(clf.n_iter_)
    select = str(b["select_metric"])
    log: dict[str, Any] = {"n_iter_fitted": n_iter, "select_metric": select, "select_metric_effective": select,
                           "eval_every": int(b["eval_every"]), "curve": [], "best_iter": n_iter,
                           "best_val_metric": None, "best_val_detail": {}}
    if val is not None:
        Xv, yv = val
        yv = yv.astype(float)
        if select == "worst_group":
            if val_groups is None:
                raise ValueError("select_metric='worst_group' needs val_groups")
            from src.compass.p5_worst_group import eligible_mask
            keep, counts = eligible_mask(yv, np.asarray(val_groups),
                                         min_positives=int(b["min_positives_per_group"]),
                                         min_negatives=int(b["min_negatives_per_group"]))
            log["val_eligibility"] = counts
            if not keep.any():  # a label-only condition: no stratum can ever be scored
                select = "tpr_at_5"
                log["select_metric_effective"] = select
                log["fallback_reason"] = "no eligible P5 stratum in the validation fold"
        every = max(1, int(b["eval_every"]))
        best_val, best_iter, best_detail = -np.inf, n_iter, {}
        for i, s in enumerate(clf.staged_decision_function(Xv), start=1):
            if i % every == 0 or i == n_iter:
                v, detail = _val_metric(select, b, yv, np.asarray(s, dtype=float), val_groups)
                log["curve"].append([i, v])
                if v > best_val:
                    best_val, best_iter, best_detail = v, i, detail
        log["best_iter"], log["best_val_metric"] = int(best_iter), float(best_val)
        log["best_val_detail"] = best_detail
    return {"clf": clf, "best_iter": int(log["best_iter"]), "kind": "hgb"}, log


def score_gbm(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Logits at ``best_iter`` boosting iterations (the staged output at that stage).

    NaN-native: an all-NaN row (a record whose features failed to build)
    is scored, not dropped, so the reporting fold stays whole.
    """
    clf, best = model["clf"], int(model["best_iter"])
    if best >= int(clf.n_iter_):
        return clf.decision_function(X).astype(np.float32)
    for i, s in enumerate(clf.staged_decision_function(X), start=1):
        if i == best:
            return np.asarray(s, dtype=np.float32)
    raise RuntimeError("unreachable: best_iter beyond the staged iterator")


def random_draw(n: int, seed: int, n_draws: int, b: int) -> np.ndarray:
    """Draw ``b`` of ``n_draws`` seeded ``U(0,1)`` score vectors (``SeedSequence(seed).spawn``).

    float64, the same tie-free vector :func:`monte_carlo` scores; a float32
    cast would create ~2^-24 ties on a large fold.
    """
    ss = np.random.SeedSequence(int(seed)).spawn(int(n_draws))[int(b)]
    return np.random.default_rng(ss).uniform(size=n)


def monte_carlo(fold: pd.DataFrame, seed: int, n_draws: int, *, ci_permutations: int = 16,
                n_jobs: int = 1) -> dict[str, list[ScalarResult]]:
    """Expected ``tpr_at_5``/``auroc`` of a random ranker on ``outer_fold_all`` and the cohorts.

    One ``U(0,1)`` vector per draw over the whole fold, subset to each base
    frame; value = mean over draws, CI = 2.5/97.5 percentiles over draws
    (extended minimally to contain the mean if a skewed draw distribution
    ever misses it). Continuous uniform scores are tie-free, so the
    permutation count of the Challenge scorer is immaterial and the cheap
    ``ci_permutations`` is used for every draw.
    """
    fold = fold.reset_index(drop=True).copy()
    fold["_pos"] = np.arange(len(fold))
    frames = {k: v for k, v in base_frames(fold).items()}
    labels = {k: v["label"].to_numpy(dtype=float) for k, v in frames.items()}
    pos = {k: v["_pos"].to_numpy() for k, v in frames.items()}
    n = len(fold)

    def one(b: int, rng: np.random.Generator) -> dict[str, tuple[float, float]]:
        u = rng.uniform(size=n)
        return {k: (M.challenge_score(labels[k], u[pos[k]], num_permutations=ci_permutations),
                    M.auroc(labels[k], u[pos[k]])) for k in frames}

    draws = report.parallel_replicates(one, n_draws, seed, n_jobs=n_jobs)
    out: dict[str, list[ScalarResult]] = {}
    for k in frames:
        n_pos, n_total = int(labels[k].sum()), int(len(labels[k]))
        if n_pos == 0 or n_pos == n_total:
            continue
        out[k] = []
        for j, metric in enumerate(MC_METRICS):
            vals = np.asarray([d[k][j] for d in draws], dtype=float)
            mean = float(vals.mean())
            lo, hi = (float(v) for v in np.percentile(vals, [2.5, 97.5]))
            lo, hi = min(lo, mean), max(hi, mean)
            out[k].append(ScalarResult(metric, mean, lo, hi, n_pos=n_pos, n_total=n_total,
                                       notes=f"monte_carlo n_draws={n_draws}; value=mean over draws, "
                                             f"ci=2.5-97.5 percentile over draws; uniform scores are "
                                             f"tie-free so permutations={ci_permutations} suffice"))
    return out


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def plan_baseline_rows(meta: pd.DataFrame, cfg: dict[str, Any], k: int, seed: int,
                       valid: Optional[np.ndarray] = None) -> dict[str, np.ndarray]:
    """:func:`src.run.plan_rows` plus the optional inner-fold hold-out for early stopping.

    ``valid`` (bool ``[N]``) drops rows whose features failed to build from
    ``train``, ``val`` and ``pool`` only; ``test`` is left intact so the
    reporting fold is the anchor's (the model scores an all-NaN row). The
    guard runs on the final row sets (train, val).
    """
    rows = runmod.plan_rows(meta, cfg, k, seed)
    if valid is not None:
        rows = {name: (r if name == "test" else r[valid[r]]) for name, r in rows.items()}
    b = cfg["baseline"]
    if b["name"] == "classical_gbm" and b.get("early_stopping", True):
        inner = meta["inner_fold"].to_numpy()
        j = seed % int(meta.attrs.get("n_inner", 4))
        pool = rows["pool"]
        rows["val"] = pool[inner[pool] == j]
        rows["train"] = pool[inner[pool] != j]
    outer = meta["outer_fold"].to_numpy()
    runmod.assert_no_leakage(outer[rows["train"]], k, "training")
    runmod.assert_no_leakage(outer[rows["val"]], k, "selection")
    return rows


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def run(config_path: Path | str, seed: int, outer_fold: Optional[int] = None, device: str = "cpu",
        dry_run: bool = False, verbose: bool = True, force: bool = False) -> dict[str, Any]:
    """One baseline run; ``device`` is accepted for CLI parity and ignored (CPU models)."""
    t0 = time.time()
    cfg, text, config_sha = load_config(config_path)
    b = cfg["baseline"]
    name = b["name"]
    k = int(cfg.get("outer_fold", 0) if outer_fold is None else outer_fold)
    run_id = f"{cfg['run_name']}_f{k}_s{seed}"
    run_dir = runmod._resolve(cfg["results_root"]) / run_id
    registry_path = runmod._resolve(cfg["registry_path"]) if cfg.get("registry_path") else None

    meta = runmod.load_world(cfg)
    labelled = runmod.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)

    X: Optional[np.ndarray] = None
    names: list[str] = []
    valid: Optional[np.ndarray] = None
    records_check: dict[str, Any] = {"checked": False, "reason": "no signal-derived features"}
    if name in ("demographics", "demographics_plus_labels"):
        X, names = demographics_matrix(meta, with_labels=name == "demographics_plus_labels",
                                       six_missing_indicator=b["six_missing_indicator"])
    elif name == "classical_gbm":
        X, names, valid, records_check = classical_matrix(cfg, meta)

    rows = plan_baseline_rows(meta, cfg, k, seed, valid)

    prior = runmod.existing_run(run_dir, run_id, registry_path)
    supersede_note = None
    if prior is not None and not dry_run:
        if not force:
            raise runmod.ExistingRunError(
                f"{run_id} already exists (first registered {prior}); the registry is append-only. "
                "Re-run with --force to supersede it, or choose another run_name/seed/fold.")
        supersede_note = f"supersedes {run_id} registered {prior}"

    labels = meta["label"].to_numpy()
    summary: dict[str, Any] = {
        "run_id": run_id, "baseline": name, "config_sha": config_sha, "seed": seed, "outer_fold": k,
        "n_train": int(len(rows["train"])), "n_val": int(len(rows["val"])), "n_test": int(len(rows["test"])),
        "n_train_pos": int(np.nansum(labels[rows["train"]])), "n_test_pos": int(np.nansum(labels[rows["test"]])),
        "n_features": int(X.shape[1]) if X is not None else 0, "feature_names": names,
        "n_invalid_rows": int((~valid).sum()) if valid is not None else 0,
        "n_test_invalid_rows": int((~valid[rows["test"]]).sum()) if valid is not None else 0,
        "run_dir": str(run_dir), "dry_run": dry_run, "records_check": records_check,
        "supersedes": prior if force else None,
    }
    if verbose:
        print(json.dumps(summary, indent=2))
    if dry_run:
        return summary
    if summary["n_train_pos"] == 0 or summary["n_test_pos"] == 0:
        raise ValueError("no positives in train or test rows; check label policy and splits")

    ev = cfg["eval"]
    n_bootstrap = int(ev.get("n_bootstrap", 1000))
    ci_perm = int(ev.get("ci_permutations", 16))
    point_perm = int(ev.get("point_permutations", 10**4))
    interior_perm = int(ev.get("interior_point_permutations", 10**3))
    n_jobs = int(ev.get("n_jobs", 1))
    metrics = tuple(ev.get("metrics", report.DEFAULT_METRICS))
    battery_kw = dict(seed=seed, n_bootstrap=n_bootstrap, ci_permutations=ci_perm,
                      point_permutations=interior_perm, n_jobs=n_jobs,
                      p3_replicates=int(ev.get("p3_replicates", 5)),
                      p3_prevalence=float(ev.get("p3_prevalence", 0.02)),
                      p4_max_train=int(ev.get("p4_max_train", 20000)))
    inner_mask = np.zeros(len(meta), dtype=bool)
    inner_mask[rows["pool"]] = True
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(text, encoding="utf-8")

    fit_log: dict[str, Any] = {}
    t_fit = time.time()
    results: dict[str, Any] = {}
    if name == "random":
        n_draws = int(b["n_draws"])
        scores0 = random_draw(len(rows["test"]), seed, n_draws, 0)
        scores_by_record = pd.Series(scores0.astype(float), index=meta["record"].to_numpy()[rows["test"]])
        fold = eval_frame(meta, scores_by_record)
        for eval_set, frame in base_frames(fold).items():   # draw-0 predictions, for the record
            report.write_predictions(run_dir, eval_set, frame)
        results.update(monte_carlo(fold, seed, n_draws, ci_permutations=ci_perm, n_jobs=n_jobs))
        if ev.get("battery", True):  # no training-pool scores, so no S1.8 DA_*
            results.update(run_battery(run_dir, meta, scores_by_record, None, None,
                                       include_base=False, proxies=("P2", "P3", "P5", "L2"), **battery_kw))
        (run_dir / "model.json").write_text(json.dumps(
            {"kind": "random", "distribution": "uniform(0,1)", "seed": seed, "n_draws": n_draws,
             "draw_seeding": "SeedSequence(seed).spawn(n_draws)[b]", "battery_draw": 0}, indent=2))
        fit_log = {"n_draws": n_draws}
        model_file = "model.json"
    else:
        assert X is not None
        y_train = labels[rows["train"]].astype(int)
        if name == "classical_gbm":
            val = val_groups = None
            if len(rows["val"]):
                from src.compass.p5_worst_group import groups as p5_groups
                val = (X[rows["val"]], labels[rows["val"]].astype(int))
                val_groups = p5_groups(meta.iloc[rows["val"]])
            model, fit_log = fit_gbm(X[rows["train"]], y_train, b, seed, val, val_groups)
            score = score_gbm
        else:
            X_fit, med = impute_median(X, rows["train"])
            n_imputed = int(np.isnan(X[rows["train"]]).any(axis=1).sum())
            model = fit_logreg(X_fit[rows["train"]], y_train, seed, C=float(b["C"]))
            model["medians"] = med
            fit_log = {"n_train_rows_imputed": n_imputed, "C": float(b["C"]),
                       "n_iter": [int(v) for v in np.atleast_1d(model["clf"].n_iter_)],
                       "coef": dict(zip(names, model["clf"].coef_[0].astype(float).tolist()))}
            X = X_fit
            score = score_logreg
        model["names"] = names
        scores = score(model, X[rows["test"]])
        scores_by_record = pd.Series(scores.astype(float), index=meta["record"].to_numpy()[rows["test"]])
        # P4 probes the baseline's own representation: [N, 1, d] so lead_mean is identity.
        X_probe, _ = impute_median(X, rows["pool"])
        # Training-pool scores: the container's threshold and the S1.8 DA_* offset (never fold k).
        train_scores = score(model, X[rows["train"]])
        if ev.get("battery", True):
            results = run_battery(run_dir, meta, scores_by_record, X_probe[:, None, :], inner_mask, **battery_kw,
                                  train_scores_by_record=pd.Series(
                                      np.asarray(train_scores, dtype=float),
                                      index=meta["record"].to_numpy()[rows["train"]]))
        else:
            results = base_frames(eval_frame(meta, scores_by_record))
        report.write_predictions(run_dir, f"train_pool_f{k}", runmod._pred_frame(meta, rows["train"], train_scores))
        import joblib
        joblib.dump(model, run_dir / "model.pkl")
        model_file = "model.pkl"
    t_fit = time.time() - t_fit

    common = dict(model=str(cfg["model"]), objective=str(cfg["objective"]), beta=None,
                  split=f"outer_fold_{k}", seed=seed, config_sha=config_sha,
                  provisional=bool(cfg["provisional"]))
    git = R.git_sha()
    note_parts = [supersede_note, f"task={cfg['task']}", f"policy={cfg['label_policy']}"]
    run_notes = " ".join(x for x in note_parts if x)
    written = runmod.register_results(run_id, run_dir, results, common, metrics=metrics,
                                      n_bootstrap=n_bootstrap, ci_permutations=ci_perm,
                                      point_permutations=point_perm, interior_point_permutations=interior_perm,
                                      n_jobs=n_jobs, registry_path=registry_path, git_sha=git, notes=run_notes)

    summary.update(git_sha=git, timestamp=R.utc_now(), seconds_total=time.time() - t0, seconds_fit=t_fit,
                   fit_log=fit_log, n_registry_rows=len(written),
                   eval_sets=sorted({r["eval_set"] for r in written}), model_file=model_file,
                   train_preds=None if name == "random" else f"preds_train_pool_f{k}.parquet")
    report.write_run_json(run_dir, summary)
    if verbose:
        print(f"[baseline] {run_id}: {len(written)} registry rows, {summary['seconds_total']:.1f}s")
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outer-fold", type=int, default=None)
    ap.add_argument("--device", default="cpu", help="accepted for parity with src.run; baselines run on CPU")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="supersede an existing run_id (its old registry rows stay; new rows are noted)")
    a = ap.parse_args(argv)
    run(a.config, a.seed, a.outer_fold, a.device, a.dry_run, verbose=not a.quiet, force=a.force)
    return 0


__all__ = ["BASELINE_DEFAULTS", "SELECT_METRICS", "SIX", "classical_matrix", "demographics_matrix", "fit_gbm", "fit_logreg",
           "impute_median", "load_config", "main", "monte_carlo", "plan_baseline_rows", "random_draw",
           "run", "score_gbm", "score_logreg"]


if __name__ == "__main__":
    sys.exit(main())
