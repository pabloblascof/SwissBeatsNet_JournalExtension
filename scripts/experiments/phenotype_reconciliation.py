"""S9.phenotype -- review 2026-11-16 (C1, M2, M4, M6, M7): fold-clustered gap intervals, phenotype-matched AUROC,
abnormal-stratum composition and the ELSA-Brasil reconciliation (CPU only, saved predictions and registry rows).

Every model of the main-text phenotype table (``scripts/paper/build.py`` :data:`PHENOTYPE_MAIN_ROWS`) is read: its
fifteen head fits (five reporting folds x three head seeds) are the runs behind the table's ``L2_P2_gap`` cells,
found through the build's own selection, so the runs here are the table's runs. Per run,
:func:`src.compass.phenotype_matched.statistics` scores ``results/runs/<run_id>/preds_outer_fold_all.parquet`` on the
duration-aware CODE-15% frame (records >= 8 s). Four analyses (``run_id = analysis_phenotype_<name>``):

``runs``        per head fit: stratum AUROCs against the shared negative pool (``pool_*``), phenotype-matched AUROCs
                (``matched_*``), the AUROC gaps, the age-band gaps and the ELSA-Brasil mixture predictions
                (``elsa_pred_*``, weight :data:`~src.compass.phenotype_matched.ELSA_CARDIOMYOPATHY_SHARE`, LIT).
                Split ``outer_fold_<k>_phenotype`` (a suffix, as D-095 asks, so no row pools with a reporting-fold
                row of the build tables), seed = head seed, model = the run's registry model. 1000x label-stratified
                patient-cluster bootstrap per run.
``clustered``   one derived row per model family and statistic: mean over the 15 runs, and the fold-clustered 95%
                interval (mean over head seeds per fold, t over the five folds; :func:`src.eval.metrics.
                fold_clustered_interval`). Notes carry the Nadeau-Bengio corrected interval (n_test/n_train = 1/4),
                the per-fold means and the input eval_set. Includes the TPR@5% gap from the registered
                ``L2_P2_gap`` rows (the table's gap column) with, in notes, the envelope of per-run intervals it
                replaces. Split ``outer_clustered``, seed 0, model = the family id.
``composition`` corpus rows (model ``dataset``): among >= 8 s CODE-15% positives with any of the six labels, and
                among such negatives, the share carrying each label; 1000x patient-cluster bootstrap.

Checks written to ``results/experiments/s9_phenotype/checks.json`` (and printed): the mixture identity residual on
every run (|AUROC(all positives) - positive-weighted mean of stratum AUROCs|, shared pool); the reproduction of the
``auroc_gap`` that :func:`src.compass.duration.gap` wrote into each ``L2_P2_gap`` row's notes; the mean difference
between ``pool_abn_six`` / ``pool_nn_six`` and the registered ``L2_P2_abnormal`` / ``L2_P2_near_normal`` AUROCs (those
subsample negatives to 2%, so they agree only in expectation).

::

    python -m scripts.experiments.phenotype_reconciliation --jobs 24            # compute, register, write JSON
    python -m scripts.experiments.phenotype_reconciliation --jobs 24 --dry-run
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/sbn_mpl_{getpass.getuser()}")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.register_analysis import Analysis  # noqa: E402
from src.compass import label_bias as LB  # noqa: E402
from src.compass import phenotype_matched as PM  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval.registry import read  # noqa: E402

STREAM = "phenotype"
META = REPO_ROOT / "data" / "cache" / "metadata.parquet"
RUNS = REPO_ROOT / "results" / "runs"
OUT_DIR = REPO_ROOT / "results" / "experiments" / "s9_phenotype"
FOLDS, SEEDS = (0, 1, 2, 3, 4), (0, 1, 2)
#: n_test / n_train for five-fold cross-validation (Nadeau-Bengio correction).
TEST_TRAIN_RATIO = 0.25
CLUSTERED_SPLIT = "outer_clustered"
_FOLD = re.compile(r"^outer_fold_(\d+)$")
_AUROC_GAP_NOTE = re.compile(r"auroc_gap=(-?\d+\.\d+)")

#: Family short name (used by the macros) -> (build label key resolver, family registry id for derived rows).
#: The registry id of a multi-encoder family follows ``scripts/experiments/label_bias.py`` (``..._f0to4_s0``).
FAMILIES: dict[str, str] = {
    "Eone": "own_mc_mse_per_lead_b1_f0to4_s0",
    "Cinc": "anchor_good_disco",
    "ArmC": "own_cpilot_mse_per_lead_b1_f0to4_s0",
    "Resnet": "baseline_resnet1d",
    "Jidling": "baseline_jidling_ref",
    "Stmem": "stmem_offshelf",
    "Gbm": "baseline_classical_gbm",
    "DemoLabels": "baseline_demographics_plus_labels",
    "Demo": "baseline_demographics",
}


def family_rows() -> dict[str, dict[str, Any]]:
    """Family -> its build label, display name and the registry rows behind the table's L2 cells.

    The rows are selected exactly as ``build_phenotype_main_table`` selects them (``build.prepare`` + ``build.cell``'s
    pooling), so the runs analysed are the table's runs.
    """
    from scripts.paper import build as B

    rows = list(read())
    ready, _, _ = B.prepare(rows)
    configs = {c.label: c for c in B.main_configurations(ready) + B.comparator_configurations(
        ready, documented_only=True, foundation=B.FOUNDATION_TABLE_MODELS)}
    keys = list(B.PHENOTYPE_MAIN_ROWS)
    out: dict[str, dict[str, Any]] = {}
    for fam, key in zip(FAMILIES, keys):
        cfg = configs[key]

        def pool(es: str, metric: str) -> list[dict]:
            return [r for k, g in ready.items() if k[4] == es and k[5] == metric and B._in_cfg(cfg, k) for r in g]

        out[fam] = dict(label=key, display=B.PHENOTYPE_MAIN_ROWS[key],
                        gap=pool("L2_P2_gap", "delta_tpr_at_5"),
                        abn=pool("L2_P2_abnormal", "auroc"), nn=pool("L2_P2_near_normal", "auroc"))
    # guard: the zip above relies on FAMILIES following PHENOTYPE_MAIN_ROWS' order
    for fam, d in out.items():
        models = {r["model"] for r in d["gap"]}
        fid = FAMILIES[fam]
        stem = fid.replace("_f0to4_s0", "")
        if not all(m == fid or m.startswith(stem) for m in models):
            raise AssertionError(f"family {fam} ({fid}) matched rows of {sorted(models)}")
    return out


def fold_seed(row: dict) -> tuple[int, int]:
    m = _FOLD.match(row["split"])
    if not m:
        raise ValueError(f"not a reporting split: {row['split']}")
    return int(m.group(1)), int(row["seed"])


def load_meta() -> pd.DataFrame:
    meta = pd.read_parquet(META)
    meta["age_clean"] = LB.clean_age(meta)
    return meta[["record", "age_clean", "label_any_positive", *PM.SIX_LABELS]]


_G: dict[str, Any] = {}


def score_run(args: tuple[str, str, int, int, int]) -> dict[str, Any]:
    fam, run_id, k, h, n_bootstrap = args
    p = pd.read_parquet(RUNS / run_id / "preds_outer_fold_all.parquet")
    df = p.merge(_G["meta"], on="record", how="left", validate="one_to_one").rename(columns={"age_clean": "age"})
    if (df["outer_fold"] != k).any():
        raise ValueError(f"{run_id}: records outside outer fold {k}")
    if not np.array_equal(df["label"].to_numpy(float), df["label_any_positive"].to_numpy(float)):
        raise ValueError(f"{run_id}: prediction labels differ from any_positive labels")
    f = PM.long_code_frame(df)
    if (f.groupby("patient_key")["label"].nunique() > 1).any():
        raise ValueError(f"{run_id}: a patient carries both labels; the label-stratified cluster bootstrap needs one")
    st = PM.statistics(df, n_bootstrap=n_bootstrap, seed=1000 * k + h)
    return dict(fam=fam, run_id=run_id, fold=k, seed=h, keys=st.keys, point=st.point,
                ci={key: st.interval(key) for key in st.keys}, counts=st.counts, identity=st.identity)


#: n_pos / n_total of a statistic's frame, from the run's stratum counts.
def frame_counts(key: str, counts: dict[str, int]) -> tuple[int | None, int | None]:
    if key in PM.AUROC_SPECS:
        p, n = PM.AUROC_SPECS[key]
        return counts[p], counts[p] + counts[n]
    return None, None


def stat_metric(key: str) -> str:
    return "delta_auroc" if key in PM.GAP_SPECS else "auroc"


def stat_note(key: str) -> str:
    base = ("frame: CODE-15% records >= 8 s of the reporting fold, the run's any-positive labels; negatives: every "
            "such negative (the shared pool; AUROC is prevalence-free, so the L2 2% subsampling is not repeated)")
    if key in PM.AUROC_SPECS:
        p, n = PM.AUROC_SPECS[key]
        return f"{base}; positives={p}, negatives={n}; point=src.eval.metrics.auroc"
    if key in PM.GAP_SPECS:
        a, b = PM.GAP_SPECS[key]
        return f"{base}; value = {a} - {b} (same run, same bootstrap draw)"
    a, b = PM.MIXTURE_SPECS[key]
    return (f"{base}; value = w*{a} + (1-w)*{b}, w={PM.ELSA_CARDIOMYOPATHY_SHARE} = share of ELSA-Brasil "
            "seropositives with cardiomyopathy (LIT: Resende et al. 2021, refs.bib Resende2021ELSAChagas, a published "
            "constant, not a registry quantity); by the mixture identity this is the AUROC of a cohort with that "
            "phenotype mix against this negative pool")


def per_fold_means(values: dict[tuple[int, int], float]) -> dict[int, float]:
    """Mean over the head seeds of each fold (finite values only); a fold with none is left out."""
    out = {}
    for k in FOLDS:
        v = [values[(k, s)] for s in SEEDS if (k, s) in values and np.isfinite(values[(k, s)])]
        if v:
            out[k] = float(np.mean(v))
    return out


def clustered_note(c: dict, per_fold: dict[int, float], n_runs: int, inputs: str) -> str:
    nb = (f"; Nadeau-Bengio corrected interval (variance (1/5 + 1/4) s^2 instead of s^2/5, t on 4 df) "
          f"[{c['nb_ci_low']:.4f}, {c['nb_ci_high']:.4f}]") if c.get("nb_ci_low") is not None else ""
    pf = ", ".join(f"f{k}={v:.4f}" for k, v in sorted(per_fold.items()))
    return (f"derived: mean over {n_runs} runs; interval = fold-clustered 95% t interval (mean over head seeds per "
            f"reporting fold, t over {c['n_folds']} folds, src.eval.metrics.fold_clustered_interval); it captures "
            "between-fold (training pool + reporting fold) and head-seed variation, not encoder-pretraining seed "
            f"variation, and is anti-conservative because the folds' training pools overlap{nb}; per-fold means "
            f"{pf}; inputs: {inputs}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--n-bootstrap", type=int, default=M.N_BOOTSTRAP)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--families", default=",".join(FAMILIES))
    args = ap.parse_args(argv)
    fams = [f for f in args.families.split(",") if f]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[phenotype] selecting the table's runs through scripts/paper/build.py")
    sel = family_rows()
    tasks = []
    for fam in fams:
        for r in sel[fam]["gap"]:
            k, h = fold_seed(r)
            tasks.append((fam, r["run_id"], k, h, args.n_bootstrap))
    print(f"[phenotype] {len(tasks)} runs over {len(fams)} families; {args.n_bootstrap}x bootstrap")
    _G["meta"] = load_meta()
    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(tasks)))) as ex:
        results = list(ex.map(score_run, tasks, chunksize=1))
    (OUT_DIR / "runs_raw.json").write_text(json.dumps(results, indent=1, default=float) + "\n")

    params = dict(n_bootstrap=args.n_bootstrap, weight=PM.ELSA_CARDIOMYOPATHY_SHARE, long_seconds=PM.LONG_SECONDS,
                  age_cut=PM.AGE_CUT, min_positives=PM.MIN_POSITIVES, families=fams, policy="any_positive")
    script = Path(__file__)

    # ---- runs: per head fit -------------------------------------------------------------------------------------
    an_runs = Analysis(STREAM, "runs", script=script, params=params, dry_run=args.dry_run)
    model_of = {r["run_id"]: r["model"] for fam in fams for r in sel[fam]["gap"]}
    for res in results:
        for key in res["keys"]:
            v = res["point"][key]
            if not np.isfinite(v):
                continue
            n_pos, n_total = frame_counts(key, res["counts"])
            an_runs.scalar(key, stat_metric(key), v, ci=tuple(res["ci"][key]), n_pos=n_pos, n_total=n_total,
                           model=model_of[res["run_id"]], split=f"outer_fold_{res['fold']}_phenotype", seed=res["seed"],
                           notes=f"source_run={res['run_id']}; {stat_note(key)}; ci={args.n_bootstrap}x label-"
                                 f"stratified patient-cluster bootstrap (patients_pos={res['counts']['patients_pos']}, "
                                 f"patients_neg={res['counts']['patients_neg']}); policy=any_positive")
    an_runs.write_json(OUT_DIR / "runs.json")
    an_runs.report()

    # ---- clustered: derived rows --------------------------------------------------------------------------------
    an_cl = Analysis(STREAM, "clustered", script=script, params=params, split=CLUSTERED_SPLIT,
                     dry_run=args.dry_run)
    summary: dict[str, Any] = {}
    for fam in fams:
        fid = FAMILIES[fam]
        mine = [r for r in results if r["fam"] == fam]
        summary[fam] = {}
        # the table's TPR@5% gap: registered L2_P2_gap rows
        gap_rows = sel[fam]["gap"]
        vals = {fold_seed(r): float(r["value"]) for r in gap_rows}
        pf = per_fold_means(vals)
        c = M.fold_clustered_interval(pf, test_train_ratio=TEST_TRAIN_RATIO)
        env = (min(r["ci_low"] for r in gap_rows), max(r["ci_high"] for r in gap_rows))
        summary[fam]["L2_P2_gap"] = dict(c, envelope=env)
        an_cl.scalar("clustered.L2_P2_gap", "delta_tpr_at_5", c["mean"], ci=(c["ci_low"], c["ci_high"]),
                     n_pos=None, n_total=None, model=fid, seed=0,
                     notes=clustered_note(c, pf, len(vals), "registry rows L2_P2_gap / delta_tpr_at_5 of the 15 runs "
                                          f"in tables/phenotype_main.tex ({sel[fam]['display']}); the table's former "
                                          f"cell interval was the envelope of per-run paired-bootstrap intervals "
                                          f"[{env[0]:.4f}, {env[1]:.4f}], which is not a confidence interval of the "
                                          "mean"))
        for key in mine[0]["keys"] if mine else []:
            vals = {(r["fold"], r["seed"]): float(r["point"][key]) for r in mine}
            pf = per_fold_means(vals)
            if len(pf) < 2:
                continue
            c = M.fold_clustered_interval(pf, test_train_ratio=TEST_TRAIN_RATIO)
            n_fin = sum(np.isfinite(v) for v in vals.values())
            summary[fam][key] = c
            an_cl.scalar(f"clustered.{key}", stat_metric(key), c["mean"], ci=(c["ci_low"], c["ci_high"]),
                         model=fid, seed=0,
                         notes=clustered_note(c, pf, n_fin, f"S9.phenotype:{key} / {stat_metric(key)} rows of run "
                                              f"analysis_phenotype_runs (split outer_fold_<k>_phenotype)") +
                         f"; {stat_note(key)}")
    an_cl.write_json(OUT_DIR / "clustered.json")
    an_cl.report()

    # ---- composition: corpus rows -------------------------------------------------------------------------------
    meta = pd.read_parquet(META)
    meta["label"] = meta["label_any_positive"]
    an_co = Analysis(STREAM, "composition", script=script, params=dict(long_seconds=PM.LONG_SECONDS,
                                                                       policy="any_positive"),
                     dry_run=args.dry_run)
    f = PM.long_code_frame(meta)
    masks = PM.strata(f.assign(age=np.nan))
    cnote = ("CODE-15% records >= 8 s (the duration-aware frame, all five reporting folds = the whole corpus), "
             "any-positive labels; {what}; a record may carry several labels, so shares do not sum to 1")
    for stratum, tag, what in (("pos_abn_six", "abn_pos",
                                "positives with any of the six labels (the abnormal stratum)"),
                               ("neg_abn_six", "abn_neg", "negatives with any of the six labels")):
        sub = f.loc[masks[stratum]]
        an_co.describe(f"{tag}_n_records", "count", sub["record"], notes=cnote.format(what=what))
        an_co.describe(f"{tag}_n_patients", "count", sub["patient_key"].drop_duplicates(),
                       notes=cnote.format(what=what) + "; distinct patients")
        for lab in PM.SIX_LABELS:
            an_co.describe(f"{tag}_share_{lab}", "share", sub[lab].astype(float), groups=sub["patient_key"],
                           notes=cnote.format(what=what))
    an_co.write_json(OUT_DIR / "composition.json")
    an_co.report()

    # ---- checks ---------------------------------------------------------------------------------------------------
    checks: dict[str, Any] = {"identity_max_abs_residual": {}, "auroc_gap_note_reproduction": {},
                              "pool_vs_L2_level_mean_diff": {}}
    for fam in fams:
        mine = {r["run_id"]: r for r in results if r["fam"] == fam}
        checks["identity_max_abs_residual"][fam] = {
            d: float(max(abs(r["identity"][d]) for r in mine.values())) for d in ("six", "ecg")}
        diffs = []
        for r in sel[fam]["gap"]:
            m = _AUROC_GAP_NOTE.search(r.get("notes") or "")
            if m and r["run_id"] in mine:
                diffs.append(abs(float(m.group(1)) - mine[r["run_id"]]["point"]["gap_pool_six"]))
        checks["auroc_gap_note_reproduction"][fam] = dict(n=len(diffs), max_abs_diff=float(max(diffs)) if diffs
                                                          else None, note="notes print 4 decimals")
        for es, key in (("abn", "pool_abn_six"), ("nn", "pool_nn_six")):
            d = [mine[r["run_id"]]["point"][key] - float(r["value"]) for r in sel[fam][es] if r["run_id"] in mine]
            checks["pool_vs_L2_level_mean_diff"][f"{fam}.{key}"] = dict(n=len(d), mean=float(np.mean(d)) if d else
                                                                         None, max_abs=float(np.max(np.abs(d)))
                                                                         if d else None)
    checks["clustered_summary"] = summary
    (OUT_DIR / "checks.json").write_text(json.dumps(checks, indent=1, default=float) + "\n")
    print(json.dumps({k: checks[k] for k in ("identity_max_abs_residual", "auroc_gap_note_reproduction")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
