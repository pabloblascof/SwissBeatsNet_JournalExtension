"""R8 Part 1 -- exploratory read of the demographically matched analogues (``T3m``) on saved predictions.

**Exploratory only.** Nothing is registered and nothing here may select a recipe: the reporting folds are
read (project rules 1 and 4). Every number this prints must be re-run through the registry before the
paper cites it. Source: ``docs/journal/research/R8_single_model_levers.md`` Part 1.

For every model x protocol (``outer`` = reporting folds, ``inner3`` = inner fold 3) x (fold, head seed):

* the S4C analogues and ``T3_test_composite`` (:mod:`src.compass.cohort_frames`, the registered
  construction: 5 frames, frame seed from the head seed);
* every matched frame and ``T3m_test_composite`` (:mod:`src.compass.matched_frames`; ``--n-frames``
  frames, ``--n-frames-copies`` for the copied frames; the same frame seed);
* the age dependence of the score:
  - ``slope_sd_per_decade``: OLS slope of the logit on age among the >= 8 s CODE-15% negatives of the
    evaluated fold, per 10 years, in units of those negatives' logit SD;
  - ``r2_age_sex``: R^2 of (age, age^2, male) for the logit among the same negatives;
  - ``auroc_*`` / ``auroc_resid_*``: AUROC of the raw logit and of the logit residualised on
    (age, age^2, male) -- the regression fitted on the run's **training-pool** >= 8 s CODE-15% negatives,
    never on the evaluated fold -- on three pools: ``reds`` (>= 8 s CODE-15% positives vs every >= 8 s
    CODE-15% negative), ``elsa`` (the ``normal_ecg`` positives vs the same negatives) and ``nn``
    (``normal_ecg`` positives vs ``normal_ecg`` negatives, R7 §2.4's subgroup); ``auroc_age_*`` is age alone;
  - ``T3_resid``: ``T3_test_composite`` of the residualised logit (the composite with age and sex
    regressed out of the score).

Writes one JSON row per run (``--out``) and prints per-model means, paired fold-clustered contrasts and
the ranking agreement between T3 and T3m.

    python -m scripts.experiments.matched_frames_explore --out results/experiments/r8_matched_explore.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from src.compass import cohort_frames as CF
from src.compass import duration as D
from src.compass import matched_frames as MF
from src.compass import provenance_frames as PF
from src.eval import metrics as M

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "results" / "runs"
META = REPO / "data" / "cache" / "metadata.parquet"
SEEDS = (0, 1, 2)
FOLDS = (0, 1, 2, 3, 4)


def _member(stem: str) -> Callable[[str, int, int], str]:
    return lambda p, k, h: f"own_{p}_{stem.format(k=k)}_f{k}_s{h}"


#: model name -> run id of (protocol, fold, head seed); ``m_member`` is built from m0 and m1.
MODELS: dict[str, Callable[[str, int, int], str]] = {
    "anchor": lambda p, k, h: f"anchor_rebaseline_f{k}_s{h}" if p == "outer" else f"own_inner3_anchor_good_disco_f{k}_s{h}",
    "arm_c": _member("own_cpilot_mse_per_lead_b1_f{k}_s0"),
    "m0": _member("own_m_mse_per_lead_b1_ext_s0"),
    "m1": _member("own_m_mse_per_lead_b1_ext_s1"),
    "e1": _member("own_mc_mse_per_lead_b1_f{k}_s0"),
    "e2": _member("own_cm_joint_per_lead_b1_f{k}_s0"),
    "e1r": _member("own_mc_replay25_per_lead_b1_f{k}_s0"),
    "x1_cmens": lambda p, k, h: f"own_{p}_cmens_f{k}_s{h}",
    "cmens_e1": lambda p, k, h: f"own_{p}_cmens_e1_f{k}_s{h}",
    "e3_cmens_e1": lambda p, k, h: f"own_{p}_e3_cmens_e1_f{k}_s{h}",
    "x2_ens_all": lambda p, k, h: f"own_{p}_ens_all_f{k}_s{h}",
    "h5_aug": lambda p, k, h: f"own_{p}_cmens_e1_aug_f{k}_s{h}",
    "h6_attnpool": lambda p, k, h: f"own_{p}_cmens_e1_attnpool_f{k}_s{h}",
    "h4_tailneg": lambda p, k, h: f"own_{p}_cmens_e1_tailneg_f{k}_s{h}",
    # head-recipe and fine-tuning runs on the anchor (good_disco) features: reporting folds only
    "anchor_demo": lambda p, k, h: f"anchor_demo_f{k}_s{h}" if p == "outer" else "",
    "anchor_ftk4": lambda p, k, h: f"ft_k4_lr1e-5_f{k}_s{h}" if p == "outer" else "",
    "ih_nnpu": lambda p, k, h: f"improve_head_contrast_both_nnpu_f{k}_s{h}" if p == "outer" else "",
    "ih_cb_demo_sam": lambda p, k, h: f"improve_head_cb_demo_sam0p05_f{k}_s{h}" if p == "outer" else "",
    "ih_nl_pw": lambda p, k, h: f"improve_head_nl_both_pw_f{k}_s{h}" if p == "outer" else "",
}
DERIVED = ("m_member",)
#: Contrasts read by R8 (a - b), with the folds they are judged on per protocol.
CONTRASTS = (("e3_cmens_e1", "e1"), ("e3_cmens_e1", "cmens_e1"), ("cmens_e1", "e1"), ("m_member", "e1"),
             ("e1", "arm_c"), ("m_member", "arm_c"), ("e3_cmens_e1", "arm_c"), ("e3_cmens_e1", "anchor"),
             ("e1", "anchor"), ("m_member", "anchor"), ("arm_c", "anchor"), ("x2_ens_all", "cmens_e1"),
             ("h5_aug", "cmens_e1"), ("h6_attnpool", "cmens_e1"), ("h4_tailneg", "cmens_e1"), ("e1r", "e1"),
             ("e2", "arm_c"), ("x1_cmens", "arm_c"), ("anchor_demo", "anchor"), ("anchor_ftk4", "anchor"),
             ("ih_nnpu", "anchor"), ("ih_cb_demo_sam", "ih_nnpu"), ("ih_nl_pw", "anchor"))
E1_MODELS = {"e1", "cmens_e1", "e3_cmens_e1", "x2_ens_all", "h5_aug", "h6_attnpool", "h4_tailneg", "e1r"}


def _zscore(train: pd.DataFrame) -> tuple[float, float]:
    neg = train[(train["source"] == D.CODE) & (train["label"] == 0)]["score"].to_numpy(dtype=np.float64)
    return float(neg.mean()), float(neg.std())


def load_run(protocol: str, model: str, k: int, h: int) -> Optional[tuple[pd.DataFrame, pd.DataFrame]]:
    """``(evaluated fold, training-pool predictions)`` of one run, or ``None`` if it does not exist."""
    if model == "m_member":
        parts = [load_run(protocol, m, k, h) for m in ("m0", "m1")]
        if any(p is None for p in parts):
            return None
        (t0, tr0), (t1, tr1) = parts
        if not np.array_equal(t0["record"].to_numpy(), t1["record"].to_numpy()):
            raise AssertionError("member records are not aligned")
        (mu0, sd0), (mu1, sd1) = _zscore(tr0), _zscore(tr1)
        z = lambda a, b: ((a["score"].to_numpy() - mu0) / sd0 + (b["score"].to_numpy() - mu1) / sd1) / 2
        test = t0.assign(score=mu0 + sd0 * z(t0, t1))
        tr1 = tr1.set_index("record").loc[tr0["record"]].reset_index()
        train = tr0.assign(score=mu0 + sd0 * z(tr0, tr1))
        return test, train
    name = MODELS[model](protocol, k, h)
    run = RUNS / name
    test_p = run / "preds_outer_fold_all.parquet"
    if not name or not test_p.exists():
        return None
    trains = sorted(run.glob("preds_train_pool_f*.parquet"))
    return pd.read_parquet(test_p), (pd.read_parquet(trains[0]) if trains else None)


def _ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(x, y, rcond=None)[0]


def _design(age: np.ndarray, male: np.ndarray) -> np.ndarray:
    a = (age - 55.0) / 15.0
    return np.column_stack([np.ones_like(a), a, a * a, male])


def one_run(protocol: str, model: str, k: int, h: int, meta: pd.DataFrame, n_frames: int,
            n_frames_copies: int) -> Optional[dict[str, Any]]:
    got = load_run(protocol, model, k, h)
    if got is None:
        return None
    test, train = got
    fold = MF.with_age(test, meta)
    long = PF._long(fold, D.LONG_SECONDS)
    labels, scores = long["label"].to_numpy(np.float64), long["score"].to_numpy(np.float64)
    row: dict[str, Any] = dict(protocol=protocol, model=model, fold=k, seed=h)
    # S4C analogues (registered construction) and T3
    built = CF.constructions(long)
    fast = CF._fast(10**3)
    for name, (cons, _) in built.items():
        row[name] = CF._point(labels, scores, cons, D.set_seed(h, name), fast)
    row[CF.COMPOSITE] = float(np.mean([row[n] for n in CF.COMPONENTS]))
    # matched frames
    plain = [n for n in MF.SPECS if MF.SPECS[n].copies == 1]
    copies = [n for n in MF.SPECS if MF.SPECS[n].copies > 1]
    row.update(MF.point_estimates(fold, names=plain, seed=h, n_frames=n_frames, metrics=("tpr_at_5", "auroc")))
    row.update(MF.point_estimates(fold, names=copies, seed=h, n_frames=n_frames_copies))
    for name, (cons, _) in MF.constructions(long, names=MF.COMPONENTS).items():
        row[f"{name}:neg_age_mean"] = cons.attrs["neg_age_mean"]
    # age dependence
    age = long["age"].to_numpy(np.float64)
    male = (long["sex"].to_numpy() == "Male").astype(np.float64)
    src, nor = long["source"].to_numpy(), long["normal_ecg"].to_numpy(np.float64)
    neg = (labels == 0) & (src == D.CODE)
    s_neg = scores[neg]
    slope = _ols(np.column_stack([np.ones(neg.sum()), age[neg]]), s_neg)[1]
    row["slope_sd_per_decade"] = float(10 * slope / s_neg.std())
    x = _design(age, male)
    beta_eval = _ols(x[neg], s_neg)
    row["r2_age_sex"] = float(1 - np.var(s_neg - x[neg] @ beta_eval) / np.var(s_neg))
    if train is not None:
        tr = train.merge(meta[["record", "age", "sex", "duration_s"]], on="record", how="left")
        trn = tr[(tr["source"] == D.CODE) & (tr["label"] == 0) & (tr["duration_s"] >= D.LONG_SECONDS)]
        beta = _ols(_design(trn["age"].to_numpy(np.float64), (trn["sex"].to_numpy() == "Male").astype(float)),
                    trn["score"].to_numpy(np.float64))
        resid = scores - x @ beta + beta[0]
        pools = {"reds": (labels == 1) & (src == D.CODE), "elsa": (labels == 1) & (src == D.CODE) & (nor == 1)}
        for pname, pos in pools.items():
            for nname, negm in (("", neg), ("_nn", neg & (nor == 1))):
                if pname == "reds" and nname:
                    continue
                key = pname + nname
                idx = np.flatnonzero(pos | negm)
                y = labels[idx]
                row[f"auroc_{key}"] = float(M.auroc(y, scores[idx]))
                row[f"auroc_resid_{key}"] = float(M.auroc(y, resid[idx]))
                row[f"auroc_age_{key}"] = float(M.auroc(y, age[idx]))
        rl = long.assign(score=resid)
        rlab, rsc = rl["label"].to_numpy(np.float64), rl["score"].to_numpy(np.float64)
        vals = [CF._point(rlab, rsc, cons, D.set_seed(h, name), fast) for name, (cons, _) in built.items()]
        row["T3_resid"] = float(np.mean(vals))
    return row


def clustered(d: dict[int, float]) -> dict[str, Any]:
    from scripts.experiments.s4c_readout import clustered as c

    return c(d)


def contrast(rows: pd.DataFrame, protocol: str, a: str, b: str, col: str, folds) -> Optional[dict[str, Any]]:
    sub = rows[(rows["protocol"] == protocol) & rows["fold"].isin(folds)]
    wa = sub[sub["model"] == a].set_index(["fold", "seed"])[col]
    wb = sub[sub["model"] == b].set_index(["fold", "seed"])[col]
    both = wa.index.intersection(wb.index)
    if len(both) == 0:
        return None
    diff = (wa.loc[both] - wb.loc[both]).groupby(level=0).mean()
    return clustered({int(k): float(v) for k, v in diff.items()})


def summary(rows: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cols = [CF.COMPOSITE, MF.COMPOSITE, *MF.ALT_COMPOSITES, "T3_resid", *CF.COMPONENTS, *MF.SPECS,
            "slope_sd_per_decade",
            "r2_age_sex", "auroc_reds", "auroc_resid_reds", "auroc_elsa", "auroc_resid_elsa", "auroc_elsa_nn",
            "auroc_resid_elsa_nn", "auroc_age_reds", "auroc_age_elsa", "auroc_age_elsa_nn"]
    for protocol in ("outer", "inner3"):
        sub = rows[rows["protocol"] == protocol]
        for folds_name, folds in (("f0-4", FOLDS), ("f1-4", (1, 2, 3, 4))):
            s = sub[sub["fold"].isin(folds)]
            means = s.groupby("model")[[c for c in cols if c in s.columns]].mean()
            counts = s.groupby("model").size()
            out[f"{protocol}/{folds_name}/means"] = {m: {**{c: (None if pd.isna(v) else float(v)) for c, v in r.items()},
                                                         "n_runs": int(counts[m])} for m, r in means.iterrows()}
            full = [m for m in means.index if counts[m] == 3 * len(folds)]
            if len(full) >= 3:
                from scipy.stats import kendalltau

                t3, t3m = means.loc[full, CF.COMPOSITE], means.loc[full, MF.COMPOSITE]
                out[f"{protocol}/{folds_name}/ranking"] = {
                    "models": full, "T3_order": list(t3.sort_values(ascending=False).index),
                    "T3m_order": list(t3m.sort_values(ascending=False).index),
                    "kendall_tau": float(kendalltau(t3, t3m).statistic)}
        for a, b in CONTRASTS:
            folds = (1, 2, 3, 4) if (a in E1_MODELS or b in E1_MODELS) else FOLDS
            for col in (CF.COMPOSITE, MF.COMPOSITE, *MF.ALT_COMPOSITES, "T3_resid", *CF.COMPONENTS, *MF.SPECS):
                c = contrast(rows, protocol, a, b, col, folds)
                if c is not None:
                    out.setdefault(f"{protocol}/contrasts", {}).setdefault(f"{a} - {b}", {})[col] = c
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(REPO / "results" / "experiments" / "r8_matched_explore.json"))
    ap.add_argument("--models", nargs="*", default=[*MODELS, *DERIVED])
    ap.add_argument("--protocols", nargs="*", default=["outer", "inner3"])
    ap.add_argument("--n-frames", type=int, default=25)
    ap.add_argument("--n-frames-copies", type=int, default=100)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args(argv)
    meta = pd.read_parquet(META, columns=["record", "age", "sex", "duration_s"])
    jobs = [(p, m, k, h) for p in args.protocols for m in args.models for k in FOLDS for h in SEEDS]
    from joblib import Parallel, delayed

    res = Parallel(n_jobs=args.workers, backend="loky", verbose=5)(
        delayed(one_run)(p, m, k, h, meta, args.n_frames, args.n_frames_copies) for p, m, k, h in jobs)
    rows = pd.DataFrame([r for r in res if r is not None])
    summ = summary(rows)
    payload = {"status": "exploratory; NOT registered; reads reporting folds; may not select a recipe "
                         "(project rules 1, 4); R8 Part 1",
               "n_frames": args.n_frames, "n_frames_copies": args.n_frames_copies,
               "profiles": {k: vars(v) for k, v in MF.PROFILES.items()},
               "rows": rows.to_dict(orient="records"), "summary": summ}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1, default=float))
    print(f"wrote {len(rows)} runs to {args.out}")
    for key, val in summ.items():
        if key.endswith("ranking"):
            print(key, json.dumps(val))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
