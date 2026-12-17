"""S9.paper -- statistics the manuscript holds behind ``\\blocked`` markers.

Every value is registered through :mod:`scripts.experiments.register_analysis` (task ``S9.paper``,
run ids ``analysis_paper_<name>``). CPU only. Stages (``--stage``; ``all`` runs every stage)::

    frames    per reporting-fold run of E1, arm C and the CinC encoder (5 outer folds x 3 head seeds,
              the run families of scripts/experiments/dataset_shift.py SCORE_RUNS):
              * off-overlap confirmation (variant ``offsel``): the confirmation frames of
                s4c_final_confirmation.py (T3 composite and its analogues, L2_hard, all-records TPR@5% and
                AUROC) on the reporting-fold records that lie in NO selection set. The S4C selection set of
                outer fold j is inner fold 3 of fold j's training pool (S4C_IMPROVE.md section 3;
                src/data/features_aug.py: ``outer_fold != j, inner_fold == 3``). Inner folds are assigned
                per patient globally (configs/splits/frozen_splits.json ``inner``), so the union over j != k
                of those sets, intersected with reporting fold k, is fold k's ``inner_fold == 3`` records;
                ``offsel`` keeps ``inner_fold != 3``. ``offsel_noline`` additionally drops the strong-120 Hz
                sub-chain from both classes (dataset_shift.py ``drop_subchain``; cohort analogues only).
              * leak bound (variant ``noleak``): all-records TPR@5% and L2_hard without the records that
                have a byte-identical copy in another outer fold (s9_flaws_duplicates.leaked_mask on
                row_hashes.parquet). The bound is the paired difference registered row (with) minus
                ``noleak`` row (without), computed by scripts/paper/macros.py.
              * points on all records (no filter) reproduce the registered rows (checked, written to JSON).
                                                                       -> analysis_paper_offsel_frames,
                                                                          analysis_paper_leak_frames
    holm      count of S9.competitors feature tests and of those with Holm-adjusted p < 0.05 (the census of
              the committed test results; a p-value has no registry metric)  -> analysis_paper_competitor_holm
    elsavar   ELSA-Brasil share of between-entry variance over the ranked entries: var(ELSA TPR@5%) / sum of the
              three cohorts' variances (sample variances over entries), entry bootstrap 1000x
                                                                       -> analysis_paper_elsa_variance_share
    noise     single-shot noise of a model with 2813's published per-cohort TPR@5% at the published
              hidden-cohort positive counts (binomial on positives; threshold fixed), and the probability that
              a model with no true change leaves the P-2 tolerances by noise alone
                                                                       -> analysis_paper_single_shot_noise
    overlap   share of each reporting fold's records that lie in another outer fold's S4C selection set
              (``~off_selection``, i.e. ``inner_fold == 3``), per fold and pooled over the five reporting folds,
              patient-cluster bootstrap 1000x            -> analysis_paper_selection_overlap

    PY=.venv/bin/python; export MPLCONFIGDIR=/tmp/sbn_mpl_$USER OPENBLAS_NUM_THREADS=1
    $PY -m scripts.experiments.s9_paper_stats --stage all --workers 40 [--dry-run]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval import metrics as M  # noqa: E402

STREAM = "paper"
OUT_REPO = REPO_ROOT / "results" / "experiments" / "s9_paper"
METADATA = REPO_ROOT / "data" / "cache" / "metadata.parquet"
SHARED = Path("data/derived/swissbeatsnet_250hz/analysis")
ROW_HASHES = SHARED / "s9_flaws" / "row_hashes.parquet"
SELECTION_INNER_FOLD = 3
FOLDS = (0, 1, 2, 3, 4)
HEAD_SEEDS = (0, 1, 2)
#: the confirmation's settings (dataset_shift FRAME_EVAL; outer_fold_all at the organisers' 10^4 point count)
FRAME_EVAL = dict(n_bootstrap=M.N_BOOTSTRAP, ci_permutations=16, point_permutations=10**3)
ALL_POINT_PERMUTATIONS = 10**4
REPRO_TOL = 1e-6  # unfiltered points must equal the registered rows before anything is registered
#: P-2 tolerances (REGISTRATION_v2.md section 7): per cohort and on the three-cohort mean
TOL_COHORT, TOL_MEAN = 0.05, 0.03
N_SIM = 10**6
SEED = 20261021
SCRATCH = Path("data/scratch/s9_paper")


def _env() -> None:
    os.environ.setdefault("MPLCONFIGDIR", f"/tmp/sbn_mpl_{os.environ.get('USER', 'user')}")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


def _analysis(name: str, params: dict, *, dry_run: bool, **kw):
    from scripts.experiments.register_analysis import Analysis

    return Analysis(STREAM, name, script=__file__, params=params, dry_run=dry_run, **kw)


def _finish(an, path: Path) -> None:
    an.write_json(path)
    an.report()
    print(f"[s9_paper_stats] wrote {path.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------------------
# Record masks
# ---------------------------------------------------------------------------


def off_selection(outer_fold: np.ndarray, inner_fold: np.ndarray) -> np.ndarray:
    """True for reporting-fold records in no S4C selection set.

    The selection set of outer fold j is ``outer_fold != j & outer_fold >= 0 & inner_fold == 3``. A record of
    reporting fold k (k >= 0) lies in the selection set of every j != k iff its inner fold is 3, and in its own
    fold's set never; so it lies in no selection set iff ``inner_fold != 3``.
    """
    outer_fold, inner_fold = np.asarray(outer_fold), np.asarray(inner_fold)
    in_any = np.zeros(len(outer_fold), dtype=bool)
    for j in FOLDS:
        in_any |= (outer_fold != j) & (outer_fold >= 0) & (inner_fold == SELECTION_INNER_FOLD)
    return ~in_any


def leaked_records(meta: pd.DataFrame) -> set[str]:
    """Records with a byte-identical copy in another outer fold (s9_flaws_duplicates.leaked_mask)."""
    from scripts.experiments.s9_flaws_duplicates import leaked_mask

    h = pd.read_parquet(ROW_HASHES)
    m = meta[["record", "outer_fold"]].merge(h, on="record", how="left", validate="one_to_one")
    if m["hash"].isna().any():
        raise ValueError(f"{int(m['hash'].isna().sum())} record(s) without a row hash")
    return set(m.loc[leaked_mask(m), "record"])


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def l2_hard(fold: pd.DataFrame, seed: int, *, points_only: bool = False, **kw):
    """``L2_hard`` exactly as :func:`src.compass.duration.l2_sets` builds it (>= 8 s positives against >= 8 s
    CODE-15% negatives at 2%); ``points_only`` returns the point estimate of TPR@5% alone."""
    from src.compass import duration as D

    long = fold[D.long_mask(fold, D.LONG_SECONDS)].reset_index(drop=True)
    lab = long["label"].to_numpy(dtype=np.float64)
    src = long["source"].to_numpy()
    pos, code_neg = lab == 1.0, (lab == 0.0) & (src == D.CODE)
    cons = D.construct(long, pos, code_neg, prevalence=D.PREVALENCE, n_replicates=D.N_REPLICATES, neg_strata=None)
    if cons is None or cons.n_pos < 5:
        return None
    fs = D.set_seed(seed, "L2_hard")
    if points_only:
        full, _ = D._metric_fns("tpr_at_5", kw.get("point_permutations", 10**3), 16)
        sc = long["score"].to_numpy(dtype=np.float64)
        return float(np.mean([full(lab[i], sc[i]) for i in cons.point_frames(fs)]))
    return D.summarise(long, cons, D._frames_note("L2_hard", cons.attrs, D.CODE, D.LONG_SECONDS), frame_seed=fs,
                       seed=seed, **kw)


def all_records(fold: pd.DataFrame, seed: int) -> list:
    """``outer_fold_all`` TPR@5% and AUROC: the point of TPR@5% with the organisers' 10^4 permutation count
    through :func:`src.eval.metrics.challenge_score_fast` (bit for bit the organisers' scorer, all permutations
    only when ties can change the result), the label-stratified 1000x bootstrap of
    :func:`src.eval.report.bootstrap_replicates` with 16 permutations per replicate, as ``metric_with_ci``;
    a percentile interval that misses the point is extended minimally to contain it (and the note says so)."""
    from functools import partial

    from src.eval import report as REP

    y = fold["label"].to_numpy(dtype=np.float64)
    s = fold["score"].to_numpy(dtype=np.float64)
    out = []
    for metric in ("tpr_at_5", "auroc"):
        if metric == "tpr_at_5":
            point = float(M.challenge_score_fast(y, s, num_permutations=ALL_POINT_PERMUTATIONS))
            cheap = partial(M.challenge_score_fast, num_permutations=FRAME_EVAL["ci_permutations"])
            note = (f"point permutations={ALL_POINT_PERMUTATIONS}; ci permutations={FRAME_EVAL['ci_permutations']}; "
                    "challenge_score_fast")
        else:
            point, cheap, note = float(M.auroc(y, s)), M.auroc, ""
        reps = np.asarray(REP.bootstrap_replicates(cheap, y, s, n_bootstrap=FRAME_EVAL["n_bootstrap"], seed=seed),
                          dtype=float)
        reps = reps[np.isfinite(reps)]
        lo, hi = (float(v) for v in np.percentile(reps, [2.5, 97.5]))
        if not lo <= point <= hi:
            note += f"; percentile interval [{lo:.5f}, {hi:.5f}] extended to contain the point"
            lo, hi = min(lo, point), max(hi, point)
        out.append(REP.ScalarResult(metric=metric, value=point, ci_low=lo, ci_high=hi, n_pos=int(y.sum()),
                                    n_total=len(y), notes="; ".join(x for x in ("all records of the frame", note) if x)))
    return out


_W: dict[str, Any] = {}


def _init(meta_path: str, flags: pd.Series, leaked: set[str]) -> None:
    _env()
    from threadpoolctl import threadpool_limits

    from scripts.experiments import backfill_provenance as BP

    _W["limits"] = threadpool_limits(limits=1)
    _W["meta"] = pd.read_parquet(meta_path, columns=list(BP._META_READ))
    _W["inner"] = pd.read_parquet(meta_path, columns=["record", "inner_fold"]).set_index("record")["inner_fold"]
    _W["flags"], _W["leaked"] = flags, leaked


def _job(job: tuple[str, int, int]) -> tuple[tuple[str, int, int], dict]:
    from scripts.experiments import backfill_provenance as BP
    from scripts.experiments import dataset_shift as DSX
    from src.compass import cohort_frames as CF
    from src.compass import dataset_shift as DS

    arm, k, s = job
    run = DSX.SCORE_RUNS[arm][1].format(k=k, s=s)
    fold = BP.with_metadata(pd.read_parquet(REPO_ROOT / "results" / "runs" / run / "preds_outer_fold_all.parquet"),
                            _W["meta"], run)
    inner = fold["record"].map(_W["inner"]).to_numpy()
    if "inner_fold" in fold.columns and not np.array_equal(fold["inner_fold"].to_numpy(), inner):
        raise ValueError(f"{run}: inner_fold in the predictions disagrees with the metadata")
    offsel = off_selection(fold["outer_fold"].to_numpy(), inner)
    leak = fold["record"].isin(_W["leaked"]).to_numpy()
    y = fold["label"].to_numpy(dtype=np.float64)
    res: dict[str, Any] = {"run": run, "counts": {
        "records": len(fold), "positives": int(y.sum()),
        "offsel_records": int(offsel.sum()), "offsel_positives": int(y[offsel].sum()),
        "noleak_records": int((~leak).sum()), "noleak_positives": int(y[~leak].sum())}}
    # reproduction points on every record (compared with the registered rows)
    res["all_points"] = {
        "outer_fold_all:tpr_at_5": float(M.challenge_score_fast(y, fold["score"].to_numpy(dtype=np.float64),
                                                                num_permutations=ALL_POINT_PERMUTATIONS)),
        "L2_hard:tpr_at_5": l2_hard(fold, s, points_only=True, point_permutations=FRAME_EVAL["point_permutations"])}
    variants: dict[str, dict[str, list]] = {}
    with contextlib.redirect_stdout(io.StringIO()):
        f = fold[offsel].reset_index(drop=True)
        v = dict(CF.cohort_sets(f, seed=s, n_jobs=1, **FRAME_EVAL))
        v["L2_hard"] = l2_hard(f, s, **FRAME_EVAL) or []
        v["outer_fold_all"] = all_records(f, s)
        variants["offsel"] = v
        fn, dropped = DS.drop_subchain(f, _W["flags"])
        res["counts"]["offsel_noline_dropped"] = dropped
        variants["offsel_noline"] = dict(CF.cohort_sets(fn, seed=s, n_jobs=1, **FRAME_EVAL))
        f = fold[~leak].reset_index(drop=True)
        variants["noleak"] = {"L2_hard": l2_hard(f, s, **FRAME_EVAL) or [], "outer_fold_all": all_records(f, s)}
    res["variants"] = variants
    return job, res


def stage_frames(meta: pd.DataFrame, dry_run: bool, workers: int, runs: Optional[list] = None) -> dict:
    from scripts.experiments import dataset_shift as DSX
    from src.eval import registry as R

    flags = DSX._long_line_flags(meta, workers)
    leaked = leaked_records(meta)
    jobs = runs or [(arm, k, s) for arm in DSX.SCORE_RUNS for k in FOLDS for s in HEAD_SEEDS
                    if (REPO_ROOT / "results" / "runs" / DSX.SCORE_RUNS[arm][1].format(k=k, s=s)
                        / "preds_outer_fold_all.parquet").exists()]
    t0 = time.time()
    results: dict[tuple[str, int, int], dict] = {}
    with mp.get_context("fork").Pool(min(workers, len(jobs)), initializer=_init,
                                     initargs=(str(METADATA), flags, leaked)) as pool:
        for n, (job, out) in enumerate(pool.imap_unordered(_job, jobs), start=1):
            results[job] = out
            print(f"[frames] {n}/{len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(results, SCRATCH / "frames_results.pkl")
    return register_frames(meta, results, dry_run, flags_db=DSX.LINE120_DB, leaked=leaked)


def register_frames(meta: pd.DataFrame, results: dict, dry_run: bool, *, flags_db: float, leaked: set[str]) -> dict:
    from scripts.experiments import dataset_shift as DSX
    from src.eval import registry as R

    # reproduction of the registered rows from the unfiltered points
    reg: dict[tuple[str, str, str], float] = {}
    for r in sorted(R.read(), key=lambda r: r["timestamp"]):
        if (r["eval_set"], r["metric"]) in (("outer_fold_all", "tpr_at_5"), ("L2_hard", "tpr_at_5")):
            reg[(r["run_id"], r["eval_set"], r["metric"])] = float(r["value"])
    repro = {}
    for job, out in results.items():
        for key, v in out["all_points"].items():
            es, m = key.split(":")
            got = reg.get((out["run"], es, m))
            if got is not None and v is not None:
                repro.setdefault(key, []).append(abs(v - got))
    repro_max = {k: float(max(v)) for k, v in repro.items()}
    repro_n = {k: len(v) for k, v in repro.items()}
    print(f"[frames] reproduction max |diff| vs registered rows: {repro_max} over {repro_n}")
    bad = {k: v for k, v in repro_max.items() if v > REPRO_TOL}
    if not dry_run and (bad or set(repro_n) != {"outer_fold_all:tpr_at_5", "L2_hard:tpr_at_5"}):
        raise RuntimeError(f"[frames] unfiltered points do not reproduce the registered rows within {REPRO_TOL} "
                           f"({bad or repro_n}); nothing registered, results kept in {SCRATCH / 'frames_results.pkl'}")
    common = {"runs": DSX.SCORE_RUNS, "folds": FOLDS, "head_seeds": HEAD_SEEDS, "eval": FRAME_EVAL,
              "all_point_permutations": ALL_POINT_PERMUTATIONS}
    an_sel = _analysis("offsel_frames", dict(common, selection_inner_fold=SELECTION_INNER_FOLD,
                                             splits="configs/splits/frozen_splits.json",
                                             line120_db=flags_db,
                                             definition="reporting-fold records with inner_fold != 3 (in no S4C "
                                                        "selection set: inner fold 3 of any other outer fold)"),
                       dry_run=dry_run)
    an_leak = _analysis("leak_frames", dict(common, hashes="s9_flaws/row_hashes.parquet",
                                            definition="reporting-fold records without a byte-identical copy in "
                                                       "another outer fold (s9_flaws_duplicates.leaked_mask)"),
                        dry_run=dry_run)
    # corpus counts of the retained records per reporting fold (identical for every run of a fold)
    for k in FOLDS:
        mk = meta[meta["outer_fold"] == k]
        keep = off_selection(mk["outer_fold"].to_numpy(), mk["inner_fold"].to_numpy())
        lab = mk["label_any_positive"].to_numpy()
        an_sel.describe("offsel.records", "count", mk.loc[keep, "record"], split=f"outer_fold_{k}",
                        notes="reporting-fold records in no S4C selection set (inner_fold != 3)")
        an_sel.describe("offsel.positives", "count", mk.loc[keep & (lab == 1), "record"], split=f"outer_fold_{k}",
                        notes="positives (any-positive label) among them")
        an_sel.describe("offsel.records_removed", "count", mk.loc[~keep, "record"], split=f"outer_fold_{k}",
                        notes="reporting-fold records inside another fold's selection set (inner_fold == 3)")
    lk = meta["record"].isin(leaked).to_numpy()
    for k in FOLDS:
        t = (meta["outer_fold"] == k).to_numpy()
        an_leak.describe("noleak.records_removed", "count", meta.loc[t & lk, "record"], split=f"outer_fold_{k}",
                         notes="records with an identical copy in another outer fold")
        an_leak.describe("noleak.positives_removed", "count",
                         meta.loc[t & lk & (meta["label_any_positive"] == 1).to_numpy(), "record"],
                         split=f"outer_fold_{k}", notes="of which positive")
    for (arm, k, s), out in sorted(results.items()):
        model = DSX.SCORE_RUNS[arm][0].format(k=k)
        for variant, sets in out["variants"].items():
            an = an_leak if variant == "noleak" else an_sel
            for es, scalars in sets.items():
                for sc in scalars:
                    an.scalar(f"{variant}.{es}", sc.metric, sc.value, ci=(sc.ci_low, sc.ci_high), n_pos=sc.n_pos,
                              n_total=sc.n_total, model=model, split=f"outer_fold_{k}", seed=s,
                              notes=f"run {out['run']}; variant {variant}; {sc.notes}")
    _finish(an_sel, OUT_REPO / "offsel_frames.json")
    _finish(an_leak, OUT_REPO / "leak_frames.json")
    summary = {"reproduction_max_abs_diff": repro_max, "reproduction_n": repro_n,
               "counts": {f"{a}_f{k}_s{s}": out["counts"] for (a, k, s), out in sorted(results.items())},
               "all_points": {f"{a}_f{k}_s{s}": out["all_points"] for (a, k, s), out in sorted(results.items())}}
    (OUT_REPO / "frames_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary


# ---------------------------------------------------------------------------
# holm: the competitor feature tests
# ---------------------------------------------------------------------------

COMPETITORS_JSON = SHARED / "r9_competitors" / "competitors_analysis.json"
HOLM_ALPHA = 0.05


def holm_tests(summary: dict[str, Any], frame: str) -> list[dict[str, Any]]:
    """Every feature x outcome test of one S9.competitors frame (``features`` = ranked entries with a method
    record, ``features_deep`` = deep-network entries), with its permutation p and Holm-adjusted p."""
    out = []
    for feat, fv in summary[frame].items():
        for o, ov in fv.get("outcomes", {}).items():
            if "p_holm_within_outcome" in ov:
                out.append({"feature": feat, "outcome": o, "p_perm": float(ov["p_perm"]),
                            "p_holm": float(ov["p_holm_within_outcome"])})
    return out


def stage_holm(dry_run: bool, path: Path = COMPETITORS_JSON) -> dict:
    """The registry has no p-value metric, so the census of the committed tests is registered as counts:
    tests run and tests with Holm-adjusted p < 0.05, per frame and outcome. Every p is in the output JSON."""
    import hashlib

    summary = json.loads(path.read_text())["summary"]
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    an = _analysis("competitor_holm", {"source": "r9_competitors/competitors_analysis.json", "sha256": sha,
                                       "alpha": HOLM_ALPHA}, dry_run=dry_run, split="external_test")
    doc: dict[str, Any] = {}
    for frame in ("features", "features_deep"):
        tests = holm_tests(summary, frame)
        doc[frame] = tests
        for o in sorted({t["outcome"] for t in tests}):
            tt = [t for t in tests if t["outcome"] == o]
            ids = pd.Series([t["feature"] for t in tt])
            sig = pd.Series([t["feature"] for t in tt if t["p_holm"] < HOLM_ALPHA], dtype=object)
            note = (f"S9.competitors permutation tests (10^5 relabellings), Holm within outcome; frame {frame}; "
                    f"outcome {o}; min Holm p {min(t['p_holm'] for t in tt):.3f}")
            an.describe(f"holm.tests.{frame}.{o}", "count", ids, notes=note)
            an.describe(f"holm.significant.{frame}.{o}", "count", sig, notes=note + f"; Holm p < {HOLM_ALPHA}")
        an.describe(f"holm.tests.{frame}.all", "count", pd.Series([f"{t['feature']}|{t['outcome']}" for t in tests]),
                    notes=f"every feature x outcome test of frame {frame}")
        an.describe(f"holm.significant.{frame}.all", "count",
                    pd.Series([f"{t['feature']}|{t['outcome']}" for t in tests if t["p_holm"] < HOLM_ALPHA],
                              dtype=object), notes=f"of which Holm p < {HOLM_ALPHA}")
    (OUT_REPO / "competitor_holm_tests.json").write_text(json.dumps(doc, indent=1) + "\n")
    _finish(an, OUT_REPO / "competitor_holm.json")
    return doc


# ---------------------------------------------------------------------------
# elsavar: ELSA-Brasil share of between-entry variance
# ---------------------------------------------------------------------------

COHORTS = ("REDS-II", "SaMi-Trop_3", "ELSA-Brasil")


def elsa_share(x: np.ndarray) -> float:
    """``var(ELSA) / (var(REDS-II) + var(SaMi-Trop 3) + var(ELSA))``, sample variances over entries; ``x`` is
    entries x cohorts in :data:`COHORTS` order."""
    v = np.var(x, axis=0, ddof=1)
    return float(v[2] / v.sum())


def elsa_cov_share(x: np.ndarray) -> float:
    """``cov(ELSA / 3, mean) / var(mean)``: ELSA's share of the variance of the ranked mean (shares sum to 1)."""
    m = x.mean(axis=1)
    return float(np.cov(x[:, 2] / 3, m, ddof=1)[0, 1] / np.var(m, ddof=1))


def ranked_matrix(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Ranked entries x cohorts of published TPR@5% (external_published rows, split external_test)."""
    from scripts.paper import tables_s9 as T

    ents = T.ranked(T.published_entries(T.reg_of(rows)))
    keep = sorted(m for m, e in ents.items() if all((c, "tpr_at_5") in e["scores"] for c in COHORTS))
    return np.array([[ents[m]["scores"][(c, "tpr_at_5")] for c in COHORTS] for m in keep]), keep


def stage_elsavar(dry_run: bool, n_boot: int = M.N_BOOTSTRAP) -> dict:
    from src.eval import registry as R

    x, models = ranked_matrix(list(R.read()))
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    res = {}
    for key, fn, defin in (("elsa_var_share_sumvar_ranked", elsa_share,
                            "var(ELSA-Brasil TPR@5%) / sum over the three cohorts of var(TPR@5%), sample variances "
                            "over ranked entries"),
                           ("elsa_var_share_cov_ranked", elsa_cov_share,
                            "cov(ELSA-Brasil TPR@5% / 3, ranked mean) / var(ranked mean) over ranked entries "
                            "(ELSA's additive share of the ranked mean's variance)")):
        reps = np.array([fn(x[i]) for i in idx])
        lo, hi = (float(v) for v in np.percentile(reps, [2.5, 97.5]))
        res[key] = dict(value=fn(x), ci=(lo, hi), definition=defin)
    v = np.var(x, axis=0, ddof=1)
    an = _analysis("elsa_variance_share", {"entries": "external_published rows, ranked, split external_test",
                                           "n_entries": len(x), "bootstrap": f"{n_boot}x over entries",
                                           "seed": SEED}, dry_run=dry_run, split="external_test")
    for key, r in res.items():
        an.scalar(key, "share", r["value"], ci=r["ci"], n_total=len(x),
                  notes=f"{r['definition']}; {len(x)} ranked entries; percentile interval, {n_boot}x entry bootstrap")
    for c, vc in zip(COHORTS, v):
        reps = np.array([np.var(x[i][:, COHORTS.index(c)], ddof=1) for i in idx])
        an.scalar(f"var_tpr_at_5_{c}_ranked", "sd", float(np.sqrt(vc)),
                  ci=tuple(float(np.sqrt(q)) for q in np.percentile(reps, [2.5, 97.5])), n_total=len(x),
                  notes=f"between-entry SD of published {c} TPR@5% over ranked entries; {n_boot}x entry bootstrap")
    _finish(an, OUT_REPO / "elsa_variance_share.json")
    return res


# ---------------------------------------------------------------------------
# noise: single-shot noise of the hidden-test scores
# ---------------------------------------------------------------------------


def noise_model(tpr: np.ndarray, n_pos: np.ndarray, *, n_sim: int = N_SIM, seed: int = SEED,
                tol_cohort: float = TOL_COHORT, tol_mean: float = TOL_MEAN) -> dict[str, Any]:
    """Binomial noise of per-cohort TPR@5% for a model whose true per-cohort TPR is ``tpr``, scored once on
    ``n_pos`` positives each, the alert threshold taken as fixed (the negatives' contribution to the threshold
    is ignored, so this is a lower bound on the noise).

    Returns the analytic SDs (``sqrt(p (1 - p) / n)`` per cohort; the mean's SD from independent cohorts) and,
    by simulation of two independent runs of the same model (a "no true change" re-score), the probability
    that the difference leaves the P-2 tolerances: per cohort ``|d| > tol_cohort``, on the mean
    ``|d| > tol_mean``, and overall (any cohort or the mean).
    """
    tpr, n_pos = np.asarray(tpr, dtype=float), np.asarray(n_pos, dtype=int)
    sd = np.sqrt(tpr * (1 - tpr) / n_pos)
    sd_mean = float(np.sqrt(np.sum(sd ** 2)) / len(sd))
    rng = np.random.default_rng(seed)
    a = rng.binomial(n_pos, tpr, size=(n_sim, len(tpr))) / n_pos
    b = rng.binomial(n_pos, tpr, size=(n_sim, len(tpr))) / n_pos
    d = a - b
    dm = d.mean(axis=1)
    out_c = np.abs(d) > tol_cohort + 1e-12
    out_m = np.abs(dm) > tol_mean + 1e-12
    # the one-run reading: a single observed score against the model's true score
    e = a - tpr
    em = e.mean(axis=1)
    out_c1 = np.abs(e) > tol_cohort + 1e-12
    out_m1 = np.abs(em) > tol_mean + 1e-12
    return {"sd": sd.tolist(), "sd_mean": sd_mean,
            "p_outside_cohort_two_runs": out_c.mean(axis=0).tolist(), "p_outside_mean_two_runs": float(out_m.mean()),
            "p_outside_any_two_runs": float((out_c.any(axis=1) | out_m).mean()),
            "p_outside_cohort_one_run": out_c1.mean(axis=0).tolist(), "p_outside_mean_one_run": float(out_m1.mean()),
            "p_outside_any_one_run": float((out_c1.any(axis=1) | out_m1).mean()), "n_sim": n_sim}


#: hidden-cohort positives (Reyna et al.; s9_flaws_leaderboard.COHORTS, 02_DATA.md section 11)
def hidden_positives() -> dict[str, int]:
    from scripts.experiments import s9_flaws_leaderboard as LB

    return {"REDS-II": LB.COHORTS["REDS-II"]["n_pos"], "SaMi-Trop_3": LB.COHORTS["SaMi-Trop 3"]["n_pos"],
            "ELSA-Brasil": LB.COHORTS["ELSA-Brasil"]["n_pos"]}


def stage_noise(dry_run: bool) -> dict:
    from scripts.paper import tables_s9 as T
    from src.eval import registry as R

    ents = T.published_entries(T.reg_of(list(R.read())))
    ours = ents[T.OUR_MODEL]["scores"]
    tpr = np.array([ours[(c, "tpr_at_5")] for c in COHORTS])
    npos = hidden_positives()
    n = np.array([npos[c] for c in COHORTS])
    res = noise_model(tpr, n)
    # Monte Carlo interval of each simulated probability (binomial on N_SIM draws)
    def mc(p: float) -> tuple[float, float]:
        se = math.sqrt(max(p * (1 - p), 1e-300) / res["n_sim"])
        return max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)

    model_note = ("model: a ranker with 2813's published per-cohort TPR@5% as its true TPR, scored once on the "
                  "published hidden-cohort positives (REDS-II 280, SaMi-Trop 3 1101, ELSA-Brasil 280); detected "
                  "positives ~ Binomial(n_pos, TPR); the top-5% threshold treated as fixed (negatives' sampling "
                  "variance of the threshold ignored, so a lower bound); cohorts independent")
    an = _analysis("single_shot_noise", {"tpr": dict(zip(COHORTS, tpr.tolist())), "n_pos": npos, "n_sim": N_SIM,
                                         "seed": SEED, "tol_cohort": TOL_COHORT, "tol_mean": TOL_MEAN},
                   dry_run=dry_run, split="external_test")
    for c, sd in zip(COHORTS, res["sd"]):
        an.scalar(f"noise.sd.{c}", "sd", sd, ci=(sd, sd), notes=f"analytic sqrt(p(1-p)/n_pos); {model_note}; exact "
                  "under the model (degenerate interval)")
    an.scalar("noise.sd.mean3", "sd", res["sd_mean"], ci=(res["sd_mean"], res["sd_mean"]),
              notes=f"SD of the three-cohort mean, sqrt(sum sd_c^2)/3; {model_note}; exact under the model")
    for reading, sfx in (("two_runs", "difference of two independent runs of the same model (2813 vs a re-score "
                                      "with no true change)"),
                         ("one_run", "one run against the model's true scores")):
        for c, p in zip(COHORTS, res[f"p_outside_cohort_{reading}"]):
            an.scalar(f"noise.p_outside.{c}.{reading}", "share", p, ci=mc(p),
                      notes=f"P(|d| > {TOL_COHORT}) on {c}; {sfx}; {model_note}; {N_SIM} simulations, Monte Carlo "
                            "95% interval")
        p = res[f"p_outside_mean_{reading}"]
        an.scalar(f"noise.p_outside.mean3.{reading}", "share", p, ci=mc(p),
                  notes=f"P(|d mean| > {TOL_MEAN}); {sfx}; {model_note}; {N_SIM} simulations")
        p = res[f"p_outside_any_{reading}"]
        an.scalar(f"noise.p_outside.any.{reading}", "share", p, ci=mc(p),
                  notes=f"P(any cohort outside +-{TOL_COHORT} or mean outside +-{TOL_MEAN}); {sfx}; {model_note}; "
                        f"{N_SIM} simulations")
    _finish(an, OUT_REPO / "single_shot_noise.json")
    return res


def stage_overlap(meta: pd.DataFrame, dry_run: bool) -> dict:
    """Share of each reporting fold's records that sit in some other fold's selection set (by construction ~1/4)."""
    an = _analysis("selection_overlap", {"metadata": str(METADATA.relative_to(REPO_ROOT)),
                                         "selection_inner_fold": SELECTION_INNER_FOLD, "folds": list(FOLDS),
                                         "rule": "in_selection = ~off_selection(outer_fold, inner_fold)"},
                   dry_run=dry_run)
    rep = meta[meta["outer_fold"].isin(FOLDS)]
    in_sel = pd.Series(~off_selection(rep["outer_fold"].to_numpy(), rep["inner_fold"].to_numpy()), index=rep.index)
    note = ("share of reporting-fold records lying in another outer fold's selection set (inner_fold == "
            f"{SELECTION_INNER_FOLD} of that fold's pool); patient-cluster bootstrap")
    for k in FOLDS:
        m = (rep["outer_fold"] == k).to_numpy()
        an.describe(f"selection_overlap_share.fold_{k}", "share", in_sel[m], groups=rep["patient_key"][m],
                    notes=note + f"; reporting fold {k}")
    an.describe("selection_overlap_share.pooled", "share", in_sel, groups=rep["patient_key"],
                notes=note + "; pooled over the five reporting folds")
    _finish(an, OUT_REPO / "selection_overlap.json")
    return {}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["all", "frames", "holm", "elsavar", "noise", "overlap"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    _env()
    OUT_REPO.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(METADATA) if a.stage in ("all", "frames", "overlap") else None
    if a.stage in ("all", "frames"):
        stage_frames(meta, a.dry_run, a.workers)
    if a.stage in ("all", "holm"):
        stage_holm(a.dry_run)
    if a.stage in ("all", "elsavar"):
        stage_elsavar(a.dry_run)
    if a.stage in ("all", "noise"):
        stage_noise(a.dry_run)
    if a.stage in ("all", "overlap"):
        stage_overlap(meta, a.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
