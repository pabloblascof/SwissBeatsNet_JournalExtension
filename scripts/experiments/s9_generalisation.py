"""S9.lodo / S9.overfit (DECISIONS.md D-097): post-processing of the generalisation head runs.

::

    PY=.venv/bin/python; export MPLCONFIGDIR=/tmp/sbn_mpl_$USER OPENBLAS_NUM_THREADS=1
    $PY -m scripts.experiments.s9_generalisation --stage backfill --workers 24   # S4C, S1.9 code, S4C.diag frames
    $PY -m scripts.experiments.s9_generalisation --stage flags --workers 24      # PTB-XL flag rates (S9.lodo)
    $PY -m scripts.experiments.s9_generalisation --stage insample --workers 24   # in-sample frames (S9.overfit O-1..O-4)
    $PY -m scripts.experiments.s9_generalisation --stage variance                # O-5 variance components
    $PY -m scripts.experiments.s9_generalisation --stage summary                 # paired read-outs -> JSON

Stages read only finished runs (``run.json`` present) and are idempotent: the backfills skip runs that already
have their rows, and :class:`register_analysis.Analysis` skips any statistic already registered.

* ``backfill`` hands the finished new runs to the existing backfills, so their frames are built exactly as the
  in-domain comparators' were: ``backfill_cohort`` (``L2_code_hard``, ``L2_sami_hard``, ``T3_test_composite``),
  ``backfill_provenance --parts code`` (the ELSA-Brasil analogue ``L2_P2n_code_near_normal``) and
  ``backfill_cohort_diag`` (the SaMi-Trop analogue's normal-ECG / abnormal-ECG split).
* ``flags`` (S9.lodo, h = PTB-XL): per run, the threshold is the 95th percentile of the run's CODE-15% scores on
  fold k; the statistic is the share of PTB-XL fold-k records above it (``metrics.share``), overall, near-normal
  (``near_normal_six == 1``), with any of the six labels (``== 0``) and with RBBB, with a 1000x bootstrap over
  PTB-XL patients and the threshold held fixed. Runs: the PTB-XL hold-outs and the in-domain M and E1 runs.
* ``insample`` (S9.overfit): the frames of the reporting fold recomputed on the run's training-pool predictions
  (``preds_train_pool_f<k>.parquet``, in-sample), restricted to a random subsample matching the reporting fold's
  record count per (source, label) (all of a stratum when the training pool holds fewer), so both sides have the
  same size and composition. Frames: within CODE-15% (TPR@5% and AUROC, as ``s9_paper_stats.all_records``), the
  REDS-II and SaMi-Trop 3 analogues and the composite (``cohort_frames.cohort_sets``) and the ELSA-Brasil analogue
  (``provenance_frames.code_near_normal_sets``). A permutation run is scored against the labels it was fitted to
  (``label_used``): in-sample performance on shuffled labels is memorisation. Runs: in-domain M, E1 and the CinC
  encoder (O-1), and every learning-curve, training-length and permutation run.
* ``variance`` (O-5): per run family, frame and metric, from registered rows: the SD of the five fold means, the
  within-fold SD over head seeds (root mean of the per-fold variances) and the mean per-run bootstrap SE
  ((ci_high - ci_low) / 3.92), each with a 1000x bootstrap over folds (runs for the SE).
* ``summary``: paired read-outs (new run minus its comparator, by fold and head seed; mean over seeds per fold,
  t interval over folds) of every family on its frames, written to ``results/experiments/s9_generalisation/``. The
  paper's numbers come from ``scripts/paper/macros.py``, which recomputes them from the registry.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Optional  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.experiments import s9_generalisation_queue as Q  # noqa: E402
from src.eval import metrics as M  # noqa: E402

RUNS = REPO / "results" / "runs"
METADATA = REPO / "data" / "cache" / "metadata.parquet"
OUT = REPO / "results" / "experiments" / "s9_generalisation"
FOLDS, SEEDS = Q.FOLDS, Q.HEAD_SEEDS
FLAG_QUANTILE = 0.95
FRAME_EVAL = dict(n_bootstrap=M.N_BOOTSTRAP, ci_permutations=16, point_permutations=10**3)
GROUP_META = ("near_normal_six", "normal_ecg", "age_band", "sex", "fs", "duration_s", "outer_fold", "inner_fold")

#: The in-domain comparators: family -> run-id template (fold k, head seed s).
IN_DOMAIN = {
    "in_M": "own_outer_own_m_mse_per_lead_b1_ext_s0_f{k}_s{s}",
    "in_E1": "own_outer_own_mc_mse_per_lead_b1_f{k}_s0_f{k}_s{s}",
    "in_CinC": "anchor_rebaseline_f{k}_s{s}",
    "in_armC": "own_outer_own_cpilot_mse_per_lead_b1_f{k}_s0_f{k}_s{s}",
}


def new_families() -> dict[str, str]:
    """family -> run-id template for every new run family (``<family>_<encoder>``)."""
    out = {}
    for fam in Q.families():
        enc_of = Q.ENCODERS[fam["encoder"]][0]
        name = f"{fam['family']}_{fam['encoder']}"
        tmpl = Q.run_name(fam["family"], enc_of(0)).replace("_f0_s0", "_f{k}_s0") + "_f{k}_s{s}"
        if fam["encoder"] == "M":
            tmpl = Q.run_name(fam["family"], enc_of(0)) + "_f{k}_s{s}"
        out[name] = tmpl
    return out


def all_families() -> dict[str, str]:
    return {**IN_DOMAIN, **new_families()}


#: The comparator of each new family (S9.lodo: same encoder in-domain; S9.overfit: E1 in-domain).
def comparator(family: str) -> str:
    return "in_M" if family.endswith("_M") else "in_E1"


def run_ids(template: str) -> dict[str, tuple[int, int]]:
    return {template.format(k=k, s=s): (k, s) for k in FOLDS for s in SEEDS}


def finished(template: str) -> dict[str, tuple[int, int]]:
    return {r: ks for r, ks in run_ids(template).items() if (RUNS / r / "run.json").is_file()}


def run_identity(run_id: str, k: int) -> tuple[str, str]:
    """``(model, split)`` of a run, from its ``config.yaml`` (split suffix included)."""
    cfg = yaml.safe_load((RUNS / run_id / "config.yaml").read_text())
    split = f"outer_fold_{k}" + (f"_{cfg['split_suffix']}" if cfg.get("split_suffix") else "")
    return str(cfg["model"]), split


# ---------------------------------------------------------------------------
# pure helpers (tested)
# ---------------------------------------------------------------------------


def flag_threshold(fold: pd.DataFrame, quantile: float = FLAG_QUANTILE) -> float:
    """The score above which ``1 - quantile`` of the fold's CODE-15% records lie."""
    code = fold.loc[fold["source"] == "CODE-15%", "score"].to_numpy(dtype=float)
    if code.size == 0:
        raise ValueError("no CODE-15% records in the fold")
    return M.quantile(code, quantile)


PTB_STRATA = {
    "all": lambda d: np.ones(len(d), dtype=bool),
    "near_normal": lambda d: (d["near_normal_six"].to_numpy(dtype=float) == 1.0),
    "abnormal": lambda d: (d["near_normal_six"].to_numpy(dtype=float) == 0.0),
    "rbbb": lambda d: (d["RBBB"].to_numpy(dtype=float) == 1.0),
}


def matched_subsample(train: pd.DataFrame, test: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Rows of ``train`` matching ``test``'s record count in every (source, label) stratum (all of a stratum when
    ``train`` holds fewer), drawn without replacement with ``seed``."""
    rng = np.random.default_rng([int(seed), 9099])
    want = test.groupby(["source", "label"]).size()
    parts = []
    for key, grp in train.groupby(["source", "label"], sort=True):
        n = int(want.get(key, 0))
        if n == 0:
            continue
        idx = grp.index.to_numpy()
        parts.append(idx if len(idx) <= n else rng.choice(idx, size=n, replace=False))
    keep = np.sort(np.concatenate(parts)) if parts else np.array([], dtype=int)
    return train.loc[keep].reset_index(drop=True)


def variance_components(values: dict[tuple[int, int], float]) -> dict[str, float]:
    """``between_fold_sd`` (SD of the fold means) and ``within_fold_seed_sd`` (root mean of the per-fold variances
    over head seeds) of a complete (fold, seed) table."""
    by_fold = {k: [values[(k, s)] for s in SEEDS if (k, s) in values] for k in FOLDS}
    if any(len(v) != len(SEEDS) for v in by_fold.values()):
        raise ValueError("incomplete (fold, seed) table")
    means = [float(np.mean(v)) for v in by_fold.values()]
    within = [float(np.var(v, ddof=1)) for v in by_fold.values()]
    return {"between_fold_sd": M.sd(means), "within_fold_seed_sd": float(np.sqrt(np.mean(within)))}


def clustered(diffs: dict[tuple[int, int], float]) -> Optional[dict[str, Any]]:
    """Paired differences by (fold, seed) -> mean over seeds per fold, t interval over folds
    (``s4c_readout.clustered``); ``None`` unless all 15 pairs exist."""
    from scripts.experiments.s4c_readout import clustered as _cl

    per_fold = {k: [diffs[(k, s)] for s in SEEDS if (k, s) in diffs] for k in FOLDS}
    if any(len(v) != len(SEEDS) for v in per_fold.values()):
        return None
    return _cl({k: float(np.mean(v)) for k, v in per_fold.items()})


# ---------------------------------------------------------------------------
# stage: backfill
# ---------------------------------------------------------------------------


def stage_backfill(workers: int) -> dict[str, int]:
    from scripts.experiments import backfill_cohort as BC
    from scripts.experiments import backfill_cohort_diag as BCD
    from scripts.experiments import backfill_provenance as BPV

    ids = sorted(r for tmpl in new_families().values() for r in finished(tmpl))
    if not ids:
        print("[backfill] no finished runs yet")
        return {"runs": 0}
    print(f"[backfill] {len(ids)} finished runs")
    BC.main(["--only", *ids, "--workers", str(workers)])
    BPV.main(["--only", *ids, "--parts", "code", "--workers", str(workers)])
    lodo = [r for r in ids if "_lodo_" in r]
    if lodo:
        BCD.main(["--only", *lodo, "--workers", str(workers)])
    return {"runs": len(ids)}


# ---------------------------------------------------------------------------
# stage: flags
# ---------------------------------------------------------------------------

_W: dict[str, Any] = {}


def _load_meta() -> pd.DataFrame:
    cols = ["record", "patient_key", "RBBB", *GROUP_META]
    return pd.read_parquet(METADATA, columns=list(dict.fromkeys(cols)))


def _with_meta(preds: pd.DataFrame, meta: pd.DataFrame, run_id: str) -> pd.DataFrame:
    """``preds`` with the metadata's grouping columns (and RBBB) added; patient keys must agree."""
    add = [c for c in ("RBBB", *GROUP_META) if c not in preds.columns]
    m = preds.merge(meta[["record", "patient_key", *add]].rename(columns={"patient_key": "_pk"}), on="record",
                    how="left", validate="one_to_one")
    if m["_pk"].isna().any():
        raise ValueError(f"{run_id}: {int(m['_pk'].isna().sum())} record(s) not in the metadata")
    if not (m["_pk"].astype(str) == m["patient_key"].astype(str)).all():
        raise ValueError(f"{run_id}: patient keys disagree with the metadata")
    return m.drop(columns="_pk")


def flag_runs() -> dict[str, dict[str, tuple[int, int]]]:
    fams = {f: t for f, t in new_families().items() if f.startswith("lodo_ptbxl_")}
    fams.update({f: IN_DOMAIN[f] for f in ("in_M", "in_E1")})
    return {f: finished(t) for f, t in fams.items()}


def stage_flags(dry_run: bool) -> dict[str, Any]:
    from scripts.experiments.register_analysis import Analysis

    meta = _load_meta()
    an = Analysis("lodo", "ptbxl_flags", script=__file__, dry_run=dry_run,
                  params={"quantile_of_code15_scores": FLAG_QUANTILE, "strata": list(PTB_STRATA),
                          "bootstrap": "1000x over PTB-XL patients, threshold fixed", "runs": "D-097 S9.lodo"})
    n = 0
    for fam, runs in flag_runs().items():
        for run_id, (k, s) in sorted(runs.items()):
            fold = _with_meta(pd.read_parquet(RUNS / run_id / "preds_outer_fold_all.parquet"), meta, run_id)
            thr = flag_threshold(fold)
            ptb = fold[fold["source"] == "PTB-XL"].reset_index(drop=True)
            flags = ptb["score"].to_numpy(dtype=float) > thr
            model, split = run_identity(run_id, k)
            for stratum, sel in PTB_STRATA.items():
                m = sel(ptb)
                an.describe(f"ptbxl_flag_rate.{stratum}", "share", flags[m], groups=ptb["patient_key"][m],
                            model=model, split=split, seed=s,
                            notes=f"run {run_id}; family {fam}; threshold {thr:.6f} = q{FLAG_QUANTILE:.2f} of the "
                                  f"run's CODE-15% fold-{k} scores; n_ptbxl={int(m.sum())}")
                n += 1
    an.write_json(OUT / "ptbxl_flags.json")
    an.report()
    return {"statistics": n}


# ---------------------------------------------------------------------------
# stage: insample
# ---------------------------------------------------------------------------


def insample_runs() -> dict[str, dict[str, tuple[int, int]]]:
    fams = {f: IN_DOMAIN[f] for f in ("in_M", "in_E1", "in_CinC")}
    fams.update({f: t for f, t in new_families().items() if not f.startswith("lodo_")})
    return {f: finished(t) for f, t in fams.items()}


def _init_worker() -> None:
    from threadpoolctl import threadpool_limits

    _W["limits"] = threadpool_limits(limits=1)
    _W["meta"] = _load_meta()


def _insample_job(job: tuple[str, str, int, int]) -> tuple[tuple[str, str, int, int], dict[str, Any]]:
    from scripts.experiments.s9_paper_stats import all_records
    from src.compass import cohort_frames as CF
    from src.compass import provenance_frames as PF

    fam, run_id, k, s = job
    meta = _W["meta"]
    d = RUNS / run_id
    test = pd.read_parquet(d / "preds_outer_fold_all.parquet", columns=["record", "source", "label"])
    train = _with_meta(pd.read_parquet(d / f"preds_train_pool_f{k}.parquet"), meta, run_id)
    if (train["outer_fold"] == k).any():
        raise ValueError(f"{run_id}: a training-pool record belongs to the reporting fold {k}")
    permuted = "label_used" in train.columns
    if permuted:  # in-sample against the labels the head was fitted to
        train = train.assign(label_true=train["label"], label=train["label_used"].astype(int))
    sub = matched_subsample(train, test, seed=1000 * k + s)
    out: dict[str, Any] = {"run_id": run_id, "n": int(len(sub)), "n_pos": int(sub["label"].sum()), "frames": {},
                           "permuted": permuted}
    with contextlib.redirect_stdout(io.StringIO()):
        code = sub[sub["source"] == "CODE-15%"].reset_index(drop=True)
        if code["label"].nunique() == 2:
            out["frames"]["cohort_code15"] = all_records(code, s)
        out["frames"].update(CF.cohort_sets(sub, seed=s, n_jobs=1, **FRAME_EVAL))
        out["frames"].update({es: v for es, v in PF.code_near_normal_sets(sub, seed=s, n_jobs=1,
                                                                            **FRAME_EVAL).items()
                              if es == "L2_P2n_code_near_normal"})
    return job, out


def stage_insample(workers: int, dry_run: bool, limit: Optional[int] = None) -> dict[str, Any]:
    from scripts.experiments.register_analysis import Analysis

    an = Analysis("overfit", "insample_frames", script=__file__, dry_run=dry_run,
                  params={"frames": ["cohort_code15", "L2_code_hard", "L2_sami_hard", "T3_test_composite",
                                     "L2_P2n_code_near_normal"], "eval": FRAME_EVAL,
                          "subsample": "matched to the reporting fold per (source, label), seed 1000k+s",
                          "permutation_runs": "scored against label_used"})
    # runs this analysis (same run_id and config) already registered: identity = (run_id, model, split, seed, ...)
    seen = {(t[2], t[3], t[1]) for t in an._seen() if t[0] == an.run_id and t[6] == an.config_sha}
    jobs = [(fam, r, k, s) for fam, runs in insample_runs().items() for r, (k, s) in sorted(runs.items())]
    todo = []
    for job in jobs:
        model, split = run_identity(job[1], job[2])
        if (split, job[3], model) not in seen:
            todo.append(job)
    if limit is not None:
        todo = todo[:limit]
    print(f"[insample] {len(todo)} of {len(jobs)} runs to score")
    results: dict[tuple, dict] = {}
    t0 = time.time()
    with mp.get_context("fork").Pool(max(1, min(workers, len(todo) or 1)), initializer=_init_worker) as pool:
        for n, (job, res) in enumerate(pool.imap_unordered(_insample_job, todo), start=1):
            results[job] = res
            print(f"[insample] {n}/{len(todo)} {job[1]} in {time.time() - t0:.0f}s", flush=True)
    for (fam, run_id, k, s), res in sorted(results.items()):
        model, split = run_identity(run_id, k)
        for es, scalars in res["frames"].items():
            for sc in scalars:
                an.scalar(f"insample.{es}", sc.metric, sc.value, ci=(sc.ci_low, sc.ci_high), n_pos=sc.n_pos,
                          n_total=sc.n_total, model=model, split=split, seed=s,
                          notes=f"run {run_id}; family {fam}; in-sample (training pool, matched subsample of "
                                f"{res['n']} records){'; fitted labels (permuted)' if res['permuted'] else ''}; "
                                f"{sc.notes}")
    an.write_json(OUT / "insample_frames.json")
    an.report()
    return {"runs": len(results)}


# ---------------------------------------------------------------------------
# stage: noline (post hoc, D-097 addendum)
# ---------------------------------------------------------------------------


def noline_runs() -> dict[str, dict[str, tuple[int, int]]]:
    fams = {f: t for f, t in new_families().items() if f.startswith(("lodo_code_", "lodo_sami_"))}
    # in_armC and in_CinC added for the supplement's 120 Hz table: S9.shift registered their no-line composite,
    # REDS-II and SaMi-Trop 3 analogues but not the ELSA-Brasil analogue on its own
    fams.update({f: IN_DOMAIN[f] for f in ("in_M", "in_E1", "in_armC", "in_CinC")})
    return {f: finished(t) for f, t in fams.items()}


def _noline_init(flags: pd.Series) -> None:
    _init_worker()
    _W["flags"] = flags


def _noline_job(job: tuple[str, str, int, int]) -> tuple[tuple[str, str, int, int], dict[str, Any]]:
    from src.compass import cohort_frames as CF
    from src.compass import dataset_shift as DS
    from src.compass import provenance_frames as PF

    fam, run_id, k, s = job
    fold = _with_meta(pd.read_parquet(RUNS / run_id / "preds_outer_fold_all.parquet"), _W["meta"], run_id)
    kept, dropped = DS.drop_subchain(fold, _W["flags"])
    out: dict[str, Any] = {"run_id": run_id, "dropped": dropped, "frames": {}}
    with contextlib.redirect_stdout(io.StringIO()):
        out["frames"].update(CF.cohort_sets(kept, seed=s, n_jobs=1, **FRAME_EVAL))
        out["frames"].update({es: v for es, v in PF.code_near_normal_sets(kept, seed=s, n_jobs=1,
                                                                            **FRAME_EVAL).items()
                              if es == "L2_P2n_code_near_normal"})
    return job, out


def stage_noline(workers: int, dry_run: bool) -> dict[str, Any]:
    from scripts.experiments import dataset_shift as DSX
    from scripts.experiments.register_analysis import Analysis

    meta = pd.read_parquet(METADATA)
    flags = DSX._long_line_flags(meta, workers)
    an = Analysis("lodo", "noline_frames", script=__file__, dry_run=dry_run,
                  params={"line120_db": DSX.LINE120_DB, "rule": "dataset_shift.drop_subchain, both classes",
                          "frames": ["L2_code_hard", "L2_sami_hard", "T3_test_composite", "L2_P2n_code_near_normal"],
                          "eval": FRAME_EVAL, "post_hoc": "D-097 addendum"})
    seen = {(t[2], t[3], t[1]) for t in an._seen() if t[0] == an.run_id and t[6] == an.config_sha}
    jobs = [(fam, r, k, s) for fam, runs in noline_runs().items() for r, (k, s) in sorted(runs.items())
            if (run_identity(r, k)[1], s, run_identity(r, k)[0]) not in seen]
    print(f"[noline] {len(jobs)} runs to score")
    results: dict[tuple, dict] = {}
    t0 = time.time()
    with mp.get_context("fork").Pool(max(1, min(workers, len(jobs) or 1)), initializer=_noline_init,
                                     initargs=(flags,)) as pool:
        for n, (job, res) in enumerate(pool.imap_unordered(_noline_job, jobs), start=1):
            results[job] = res
            print(f"[noline] {n}/{len(jobs)} {job[1]} in {time.time() - t0:.0f}s", flush=True)
    for (fam, run_id, k, s), res in sorted(results.items()):
        model, split = run_identity(run_id, k)
        for es, scalars in res["frames"].items():
            for sc in scalars:
                an.scalar(f"noline.{es}", sc.metric, sc.value, ci=(sc.ci_low, sc.ci_high), n_pos=sc.n_pos,
                          n_total=sc.n_total, model=model, split=split, seed=s,
                          notes=f"run {run_id}; family {fam}; post hoc (D-097 addendum): 120 Hz sub-chain removed "
                                f"from both classes ({res['dropped'].get('total')} records); {sc.notes}")
    an.write_json(OUT / "noline_frames.json")
    an.report()
    return {"runs": len(results)}


# ---------------------------------------------------------------------------
# stage: variance
# ---------------------------------------------------------------------------

VARIANCE_FRAMES = (("outer_fold_all", "tpr_at_5"), ("outer_fold_all", "auroc"), ("cohort_code15", "tpr_at_5"),
                   ("cohort_code15", "auroc"), ("L2_code_hard", "tpr_at_5"), ("L2_code_hard", "auroc"),
                   ("L2_sami_hard", "tpr_at_5"), ("L2_sami_hard", "auroc"), ("L2_P2n_code_near_normal", "tpr_at_5"),
                   ("L2_P2n_code_near_normal", "auroc"), ("T3_test_composite", "tpr_at_5"))


def newest_by_run(rows: list[dict], templates: dict[str, str]) -> dict[str, dict[tuple, dict[tuple[int, int], dict]]]:
    """family -> (eval_set, metric) -> (fold, seed) -> newest non-provisional row of that exact run id."""
    want = {}
    for fam, tmpl in templates.items():
        for r, ks in run_ids(tmpl).items():
            want[r] = (fam, ks)
    out: dict[str, dict] = {}
    for r in rows:
        hit = want.get(r["run_id"])
        if hit is None or r.get("provisional"):
            continue
        fam, ks = hit
        cell = out.setdefault(fam, {}).setdefault((r["eval_set"], r["metric"]), {})
        if ks not in cell or r["timestamp"] >= cell[ks]["timestamp"]:
            cell[ks] = r
    return out


def stage_variance(dry_run: bool) -> dict[str, Any]:
    from scripts.experiments.register_analysis import Analysis
    from src.eval import registry as R

    rows = list(R.read())
    tab = newest_by_run(rows, all_families())
    an = Analysis("overfit", "variance", script=__file__, dry_run=dry_run,
                  params={"frames": [list(f) for f in VARIANCE_FRAMES], "families": all_families(),
                          "bootstrap": "1000x over folds (between/within), over runs (bootstrap SE)"})
    rng_seed = 0
    n = 0
    for fam in sorted(tab):
        model = f"family_{fam}"
        split = "outer_folds" + ("" if fam.startswith("in_") else f"_{fam.rsplit('_', 1)[0]}")
        for es, metric in VARIANCE_FRAMES:
            cell = tab[fam].get((es, metric), {})
            if len(cell) != len(FOLDS) * len(SEEDS):
                continue
            vals = {ks: float(r["value"]) for ks, r in cell.items()}
            comp = variance_components(vals)
            per_fold_mean = np.array([np.mean([vals[(k, s)] for s in SEEDS]) for k in FOLDS])
            per_fold_var = np.array([np.var([vals[(k, s)] for s in SEEDS], ddof=1) for k in FOLDS])
            iv_b = M.bootstrap_stat(M.sd, per_fold_mean, seed=rng_seed)
            iv_w = M.bootstrap_stat(lambda v: float(np.sqrt(np.mean(v))), per_fold_var, seed=rng_seed)
            ses = np.array([(float(r["ci_high"]) - float(r["ci_low"])) / 3.92 for r in cell.values()
                            if r.get("ci_low") is not None and r.get("ci_high") is not None])
            iv_se = M.bootstrap_stat(M.mean, ses, seed=rng_seed)
            base = f"var.{es}.{metric}"
            an.scalar(f"{base}.between_fold_sd", "sd", comp["between_fold_sd"], ci=(iv_b.ci_low, iv_b.ci_high),
                      model=model, split=split, seed=0, n_total=len(FOLDS),
                      notes=f"family {fam}; SD over the 5 fold means (mean over 3 head seeds); 1000x bootstrap over folds")
            an.scalar(f"{base}.within_fold_seed_sd", "sd", comp["within_fold_seed_sd"],
                      ci=(iv_w.ci_low, iv_w.ci_high), model=model, split=split, seed=0, n_total=len(FOLDS),
                      notes=f"family {fam}; root mean over folds of the variance over 3 head seeds; 1000x bootstrap over folds")
            an.scalar(f"{base}.bootstrap_se", "sd", float(np.mean(ses)), ci=(iv_se.ci_low, iv_se.ci_high),
                      model=model, split=split, seed=0, n_total=int(len(ses)),
                      notes=f"family {fam}; mean over runs of (ci_high - ci_low)/3.92 of the per-run record bootstrap; "
                            "1000x bootstrap over runs")
            n += 3
    an.write_json(OUT / "variance.json")
    an.report()
    return {"statistics": n}


# ---------------------------------------------------------------------------
# stage: summary
# ---------------------------------------------------------------------------

SUMMARY_FRAMES = (("cohort_code15", "auroc"), ("cohort_code15", "tpr_at_5"), ("L2_code_hard", "tpr_at_5"),
                  ("L2_code_hard", "auroc"), ("L2_P2n_code_near_normal", "tpr_at_5"),
                  ("L2_P2n_code_near_normal", "auroc"), ("L2_sami_hard", "tpr_at_5"), ("L2_sami_hard", "auroc"),
                  ("L2_sami_hard_abnormal_ecg", "tpr_at_5"), ("L2_sami_hard_normal_ecg", "tpr_at_5"),
                  ("T3_test_composite", "tpr_at_5"), ("outer_fold_all", "auroc"))


def stage_summary() -> dict[str, Any]:
    from src.eval import registry as R

    rows = list(R.read())
    tab = newest_by_run(rows, all_families())
    out: dict[str, Any] = {}
    for fam in sorted(new_families()):
        comp = comparator(fam)
        out[fam] = {"comparator": comp, "frames": {}}
        for es, metric in SUMMARY_FRAMES:
            a = {ks: float(r["value"]) for ks, r in tab.get(fam, {}).get((es, metric), {}).items()}
            b = {ks: float(r["value"]) for ks, r in tab.get(comp, {}).get((es, metric), {}).items()}
            if len(a) != 15:
                continue
            diff = clustered({ks: a[ks] - b[ks] for ks in a if ks in b}) if len(b) == 15 else None
            out[fam]["frames"][f"{es}:{metric}"] = {"level": float(np.mean(list(a.values()))),
                                                    "comparator_level": float(np.mean(list(b.values()))) if b else None,
                                                    "paired": diff}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({f: {k: (round(v["level"], 3), None if v["paired"] is None else
                              round(v["paired"]["mean"], 3)) for k, v in d["frames"].items()}
                      for f, d in out.items()}, indent=1))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["backfill", "flags", "insample", "noline", "variance",
                                                        "summary"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "backfill":
        print(stage_backfill(a.workers))
    elif a.stage == "flags":
        print(stage_flags(a.dry_run))
    elif a.stage == "insample":
        print(stage_insample(a.workers, a.dry_run, a.limit))
    elif a.stage == "noline":
        print(stage_noline(a.workers, a.dry_run))
    elif a.stage == "variance":
        print(stage_variance(a.dry_run))
    else:
        stage_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
