"""S9.flaws -- how much of the S4C evidence survives test-sampling and estimand checks (exploratory).

R13 (flaws and outlook), part 3. Reads saved per-record predictions of
existing runs only (CPU; nothing is trained; reporting folds are read, so
nothing here may select anything, project rule 4). **Exploratory, not
registered**: the outputs are diagnostics of the evidence, not results.

Analogue in expectation (R7 section 2's method). For a positive pool P and the
>= 8 s CODE-15% negative pool N of an evaluated set, the S1.8 frame holds every
positive and 49 negatives per positive drawn from N; the top 5% holds 2.5
slots per positive. In expectation over the negative draw, the threshold tau
solves ``S_P(tau) + 49 * S_N(tau) = 2.5`` (``S`` = weighted share above tau)
and TPR@5% = ``S_P(tau)``, with fractional credit for the boundary record.
Weights make two things possible:

1. **Joint patient bootstrap of paired differences.** Poisson(1) weights per
   patient, drawn once per replicate and shared by every fold, seed and model.
   On inner fold 3 the per-fold selection sets of outer folds 1-4 share ~75%
   of their records (``s9_flaws_data``), so a fold-level t interval treats as
   independent what is largely one test set; this bootstrap measures the
   test-sampling variance of the fold-averaged difference that the fold t
   cannot see. Reported beside the fold t, and combined in quadrature as a
   rough total.
2. **Patient-weighted analogues.** Each patient weighted once within each
   analogue frame (1 / its records in that frame), as in a cohort with one
   record per patient, against the record-weighted value the registry carries.
   A patient's records outside the frame (other durations, other sources)
   do not enter its weight. Re-weighting one class at a time (the other
   keeping record weights) decomposes the change.

    python -m scripts.experiments.s9_flaws_selection [--n-boot 1000] [--workers 8]

Writes ``<out>/selection_evidence.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUNS = REPO_ROOT / "results/runs"
OUT = Path("data/derived/swissbeatsnet_250hz/analysis/s9_flaws")
CODE, SAMI = "CODE-15%", "SaMi-Trop"
LONG = 8.0
SLOTS, NEG_PER_POS = 2.5, 49.0
ANALOGUES = ("reds", "sami", "elsa")
SEEDS = (0, 1, 2)

RECIPES = {
    "inner3": {
        "E1": lambda k, h: f"own_inner3_own_mc_mse_per_lead_b1_f{k}_s0_f{k}_s{h}",
        "arm C": lambda k, h: f"own_inner3_own_cpilot_mse_per_lead_b1_f{k}_s0_f{k}_s{h}",
        "good_disco": lambda k, h: f"own_inner3_anchor_good_disco_f{k}_s{h}",
    },
    "outer": {
        "E1": lambda k, h: f"own_outer_own_mc_mse_per_lead_b1_f{k}_s0_f{k}_s{h}",
        "arm C": lambda k, h: f"own_outer_own_cpilot_mse_per_lead_b1_f{k}_s0_f{k}_s{h}",
        "good_disco": lambda k, h: f"anchor_rebaseline_f{k}_s{h}",
    },
}


def expected_tpr(scores: np.ndarray, is_pos: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Expected TPR@5% of the S1.8 frame, for one weight vector (n,) or a batch (B, n).

    ``scores``/``is_pos`` are the pooled positives and negatives of one
    analogue; ``w`` the record weights (rows = bootstrap replicates).
    """
    order = np.argsort(-scores, kind="stable")
    pos = is_pos[order].astype(float)
    w = np.atleast_2d(w)[:, order].astype(float)
    wp, wn = w * pos, w * (1.0 - pos)
    tp, tn = wp.sum(1, keepdims=True), wn.sum(1, keepdims=True)
    cp = np.cumsum(wp, 1) / tp
    f = cp + NEG_PER_POS * np.cumsum(wn, 1) / tn
    i = np.argmax(f >= SLOTS, axis=1)                         # first record that fills the budget
    rows = np.arange(len(w))
    f_prev = np.where(i > 0, f[rows, np.maximum(i - 1, 0)], 0.0)
    cp_prev = np.where(i > 0, cp[rows, np.maximum(i - 1, 0)], 0.0)
    step = f[rows, i] - f_prev
    frac = np.where(step > 0, (SLOTS - f_prev) / np.where(step > 0, step, 1.0), 0.0)
    return cp_prev + frac * (cp[rows, i] - cp_prev)


def frames(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean masks (over the evaluated set) of each analogue's records: positives + shared negatives."""
    long_code = (df["source"] == CODE) & (df["duration_s"] >= LONG)
    neg = long_code & (df["label"] == 0)
    reds = long_code & (df["label"] == 1)
    elsa = reds & (df["normal_ecg"] == 1)
    sami = (df["source"] == SAMI) & (df["duration_s"] >= LONG) & (df["label"] == 1)
    return {"reds": (reds | neg).to_numpy(), "sami": (sami | neg).to_numpy(), "elsa": (elsa | neg).to_numpy()}


def load_run(run_id: str) -> pd.DataFrame:
    p = pd.read_parquet(RUNS / run_id / "preds_outer_fold_all.parquet",
                        columns=["record", "patient_key", "source", "label", "score", "normal_ecg", "duration_s"])
    return p.sort_values("record").reset_index(drop=True)


def run_analogues(df: pd.DataFrame, w: np.ndarray) -> dict[str, np.ndarray]:
    """Each analogue's expected TPR for weights ``w`` ((n,) or (B, n)); plus the composite."""
    out = {}
    for a, mask in frames(df).items():
        out[a] = expected_tpr(df["score"].to_numpy()[mask], (df["label"].to_numpy()[mask] == 1),
                              np.atleast_2d(w)[:, mask])
    out["T3"] = (out["reds"] + out["sami"] + out["elsa"]) / 3.0
    return out


def patient_weights(df: pd.DataFrame) -> np.ndarray:
    """1 / (records of the patient in ``df``): each patient of ``df`` counts once.

    Call it on the records of one analogue frame, never on the whole evaluated
    set: a patient's records outside the frame must not dilute its weight in it
    (see :func:`run_analogues_patient_weighted`).
    """
    n = df.groupby("patient_key")["record"].transform("size").to_numpy()
    return 1.0 / n


def run_analogues_patient_weighted(df: pd.DataFrame, classes: str = "both") -> dict[str, np.ndarray]:
    """Each analogue's expected TPR with every patient weighted once *within that analogue's frame*.

    ``classes`` -- ``"both"`` (the patient-weighted analogue), or ``"pos"`` / ``"neg"`` to re-weight one
    class only (the other keeps record weights), which decomposes the change.
    """
    if classes not in ("both", "pos", "neg"):
        raise ValueError(f"classes must be 'both', 'pos' or 'neg', got {classes!r}")
    s, y = df["score"].to_numpy(), df["label"].to_numpy() == 1
    out = {}
    for a, mask in frames(df).items():
        w = patient_weights(df[mask])
        if classes == "pos":
            w = np.where(y[mask], w, 1.0)
        elif classes == "neg":
            w = np.where(y[mask], 1.0, w)
        out[a] = expected_tpr(s[mask], y[mask], w)
    out["T3"] = (out["reds"] + out["sami"] + out["elsa"]) / 3.0
    return out


def _point_job(args):
    protocol, model, k, h = args
    df = load_run(RECIPES[protocol][model](k, h))
    rec = {a: float(v[0]) for a, v in run_analogues(df, np.ones(len(df))).items()}
    pat = {c: {a: float(v[0]) for a, v in run_analogues_patient_weighted(df, c).items()}
           for c in ("both", "pos", "neg")}
    return protocol, model, k, h, rec, pat


def frame_records(df: pd.DataFrame) -> pd.DataFrame:
    """The records any analogue uses (>= 8 s CODE-15% of both classes, >= 8 s SaMi-Trop positives)."""
    union = np.logical_or.reduce(list(frames(df).values()))
    return df[union].reset_index(drop=True)


def _boot_job(args):
    """Bootstrap replicates of every analogue for one run, with patient Poisson weights."""
    protocol, model, k, h, patient_index, weights_path = args
    weights = np.load(weights_path, mmap_mode="r")
    df = frame_records(load_run(RECIPES[protocol][model](k, h)))
    pid = patient_index.loc[df["patient_key"]].to_numpy()
    w = np.asarray(weights[:, pid], dtype=np.float64)
    res = run_analogues(df, w)
    return protocol, model, k, h, {a: v for a, v in res.items()}


def fold_t(per_fold: dict[int, float]) -> dict[str, float]:
    d = np.array(list(per_fold.values()))
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    t = d.mean() / se
    return dict(mean=float(d.mean()), se=float(se), n_folds=n, t=float(t),
                p_one_sided=float(stats.t.sf(t, n - 1)),
                ci95=[float(d.mean() - stats.t.ppf(0.975, n - 1) * se), float(d.mean() + stats.t.ppf(0.975, n - 1) * se)],
                n_positive=int((d > 0).sum()),
                exact_signflip_min_p_one_sided=float(1 / 2 ** n))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    folds = {"inner3": (1, 2, 3, 4), "outer": (0, 1, 2, 3, 4)}
    jobs = [(p, m, k, h) for p in RECIPES for m in RECIPES[p] for k in folds[p] for h in SEEDS]
    point, patw, patw_pos, patw_neg = {}, {}, {}, {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for p, m, k, h, rec, pat in ex.map(_point_job, jobs):
            point[(p, m, k, h)] = rec
            patw[(p, m, k, h)] = pat["both"]
            patw_pos[(p, m, k, h)] = pat["pos"]
            patw_neg[(p, m, k, h)] = pat["neg"]

    def seed_mean(store, p, m, k, key):
        return float(np.mean([store[(p, m, k, h)][key] for h in SEEDS]))

    result: dict = {"levels": {}, "patient_weighted": {}, "patient_weighted_pos_only": {},
                    "patient_weighted_neg_only": {}, "contrasts": {}, "head_seed_sd": {}}
    for p in RECIPES:
        for m in RECIPES[p]:
            result["levels"][f"{p}|{m}"] = {key: float(np.mean([seed_mean(point, p, m, k, key) for k in folds[p]]))
                                           for key in (*ANALOGUES, "T3")}
            # within-fold SD over the three head seeds (the container ships one head seed)
            result["head_seed_sd"][f"{p}|{m}"] = {
                key: float(np.mean([np.std([point[(p, m, k, h)][key] for h in SEEDS], ddof=1) for k in folds[p]]))
                for key in (*ANALOGUES, "T3")}
            for name, store in (("patient_weighted", patw), ("patient_weighted_pos_only", patw_pos),
                                ("patient_weighted_neg_only", patw_neg)):
                result[name][f"{p}|{m}"] = {
                    key: float(np.mean([seed_mean(store, p, m, k, key) for k in folds[p]])) for key in (*ANALOGUES, "T3")}

    # joint patient bootstrap: one Poisson weight per patient per replicate, shared across folds/seeds/models
    rng = np.random.default_rng(20261020)
    boot_jobs = []
    pair_list = [("E1", "arm C"), ("E1", "good_disco")]
    for p in RECIPES:
        keys = pd.concat([frame_records(load_run(RECIPES[p]["E1"](k, 0)))["patient_key"] for k in folds[p]]).unique()
        patient_index = pd.Series(np.arange(len(keys)), index=keys)
        weights = rng.poisson(1.0, size=(a.n_boot, len(keys))).astype(np.float32)
        a.out.mkdir(parents=True, exist_ok=True)
        wpath = a.out / f"boot_weights_{p}.npy"
        np.save(wpath, weights)
        for m in ("E1", "arm C", "good_disco"):
            for k in folds[p]:
                for h in SEEDS:
                    boot_jobs.append((p, m, k, h, patient_index, str(wpath)))
    boot = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for p, m, k, h, res in ex.map(_boot_job, boot_jobs):
            boot[(p, m, k, h)] = res

    for p in RECIPES:
        for ma, mb in pair_list:
            for key in (*ANALOGUES, "T3"):
                per_fold = {k: seed_mean(point, p, ma, k, key) - seed_mean(point, p, mb, k, key) for k in folds[p]}
                ft = fold_t(per_fold)
                reps = np.mean([np.mean([boot[(p, ma, k, h)][key] - boot[(p, mb, k, h)][key] for h in SEEDS], axis=0)
                                for k in folds[p]], axis=0)
                se_boot = float(np.std(reps, ddof=1))
                se_tot = math.hypot(ft["se"], se_boot)
                z = ft["mean"] / se_tot
                result["contrasts"][f"{p}|{ma}-{mb}|{key}"] = dict(
                    fold_t=ft, per_fold=per_fold, boot_se_test_sampling=se_boot,
                    boot_ci95=[float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))],
                    combined_se=float(se_tot), combined_z=float(z), combined_p_one_sided_normal=float(stats.norm.sf(z)),
                    ratio_boot_to_fold_se=float(se_boot / ft["se"]) if ft["se"] > 0 else None,
                    patient_weighted_mean_diff=float(np.mean(
                        [seed_mean(patw, p, ma, k, key) - seed_mean(patw, p, mb, k, key) for k in folds[p]])),
                )
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(status="exploratory; NOT registered; reads reporting folds (never for selection)",
                method="expected S1.8 frame TPR@5% (R7 section 2); Poisson(1) patient weights shared across folds",
                patient_weighting="1 / (patient's records within each analogue frame), per frame",
                n_boot=a.n_boot, seed=20261020, recipes={p: {m: f(0, 0) for m, f in r.items()} for p, r in RECIPES.items()})
    (a.out / "selection_evidence.json").write_text(json.dumps(dict(meta=meta, **result), indent=1))
    print(json.dumps({k: result[k] for k in ("levels", "patient_weighted", "patient_weighted_pos_only",
                                             "patient_weighted_neg_only", "head_seed_sd")}, indent=1))
    for kk, v in result["contrasts"].items():
        ft = v["fold_t"]
        print(f"{kk:<35} mean {ft['mean']:+.4f} foldSE {ft['se']:.4f} p_t {ft['p_one_sided']:.4f} "
              f"bootSE {v['boot_se_test_sampling']:.4f} combSE {v['combined_se']:.4f} p_comb {v['combined_p_one_sided_normal']:.4f} "
              f"patw {v['patient_weighted_mean_diff']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
