"""Score, register and time the S4X ``mgc`` arm (R3 design D2; library ``src/generative/mgc.py``).

::

    python -m scripts.experiments.mgc_score score    --config configs/s4x/mgc.yaml --head diff --seed 0 --device cuda:0
    python -m scripts.experiments.mgc_score register --config configs/s4x/mgc.yaml --head diff --seed 0
    python -m scripts.experiments.mgc_score timing   --config configs/s4x/mgc.yaml --head diff --seed 0 --device cuda:0
    python -m scripts.experiments.mgc_score summary  [--md out.md]

``score`` (GPU), for the head trained by ``mgc_train``:

1. the stability rule -- two independent scoring passes (``pass_seed`` 0 and 1)
   over a seeded 2,000-row subsample of the selection (inner) fold must agree
   at Spearman >= 0.98; otherwise the mask count doubles (up to ``max_masks``);
2. scores, with that mask count, the whole inner fold, the reporting fold and a
   seeded subsample of the training rows (``train_pool_rows``), writing
   ``scores_{val,test,train}.parquet`` (per-lead log-ratios, noise bands);
3. for heads with a fused variant, fits the anchor-recipe head
   (``configs/anchor_rebaseline.yaml``) on the same training rows and writes its
   inner-fold logits (``anchor_recipe_val.parquet``), which the fusion weight is
   chosen with;
4. writes ``score.json`` (the done marker).

``register`` (CPU): chooses the fusion weight on the inner fold, runs the
standard compass battery on the reporting fold and appends the registry rows
exactly as ``src/run.py`` does (``src.run.register_results``), one run per
variant (``s4x_mgc_<variant>_f<k>_s<seed>``), and writes diagnostics (noise-band
curves, the kill criterion, log-ratio vs anchor correlations among near-normal
positives, duration offsets) to ``register.json`` (the done marker).

``timing`` (GPU): single-record scoring latency, extrapolated to the 81,000
hidden-test records (container feasibility; the container code is not touched).

``summary``: the arm's registry rows (mean over seeds) next to
``anchor_rebaseline_f0_s{0,1,2}``, paired by seed index only. Registry values only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.mgc_train import (head_dir, head_train_config, load_config, load_encoder,  # noqa: E402
                                           load_world, resolve, score_config)
from src.generative import mgc as G  # noqa: E402

LLR_COLS = [f"llr_{i}" for i in range(G.N_LEADS)]
#: Heads whose variants include a fused score.
FUSED_VARIANTS = {"fused", "gaussfused", "codefused"}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def selection_rows(meta: pd.DataFrame, val_rows: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """The inner-fold rows the fusion weight is chosen on: all of them, or a seeded share taken at the
    same rate in both classes (the fold's prevalence is kept)."""
    val_rows = np.asarray(val_rows, dtype=np.int64)
    if fraction >= 1.0:
        return val_rows
    rng = np.random.default_rng([int(seed), 8080])
    lab = meta["label"].to_numpy()[val_rows]
    keep = [rng.choice(val_rows[lab == c], size=int(round(fraction * (lab == c).sum())), replace=False)
            for c in (0.0, 1.0)]
    return np.sort(np.concatenate(keep))


def _rel(p: Path) -> str:
    """``p`` relative to the repository when inside it (run.json portability), else absolute."""
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _k_seed(cfg: dict, a: argparse.Namespace) -> tuple[int, int]:
    return int(cfg.get("outer_fold", 0) if getattr(a, "outer_fold", None) is None else a.outer_fold), int(a.seed)


class _RowView:
    """Lazy row subset of a feature memmap (what ``fit_head``/``predict_head`` index)."""

    def __init__(self, feats, rows: np.ndarray) -> None:
        self._f, self._rows = feats, np.asarray(rows, dtype=np.int64)
        self.shape = (len(self._rows), *feats.shape[1:])

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx):
        return np.asarray(self._f[self._rows[idx]], dtype=np.float32)


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def cmd_score(a: argparse.Namespace) -> int:
    cfg, _text, sha = load_config(a.config)
    k, seed = _k_seed(cfg, a)
    hd = head_dir(cfg, a.head, k, seed)
    if (hd / "score.json").exists() and not a.force:
        print(f"[mgc] {hd}/score.json exists; pass --force", file=sys.stderr)
        return 1
    device = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    tc = head_train_config(cfg, a.head)
    sc = score_config(cfg)
    scfg = cfg.get("score", {})
    meta, sig, n_rows, order = load_world(cfg)
    rows = G.plan_rows(meta, k, seed, train_sources=tc.train_sources)
    head = G.load_head(hd / "head.pt", device)
    encoder = load_encoder(device)
    records = meta["record"].to_numpy()
    out: dict[str, Any] = {"head": a.head, "seed": seed, "outer_fold": k, "config_sha": sha, "records_check": order,
                           "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                           "score_config": {**vars(sc)}}

    def run(rr: np.ndarray, masks: int, pass_seed: int = 0) -> pd.DataFrame:
        return G.score_rows(encoder, head, sig, n_rows, rr, records[rr].tolist(), sc, device=device,
                            pass_seed=pass_seed, masks=masks, verbose=True)

    # A retry resumes: finished stability rounds and scored sets are kept in score_state.json.
    state_path = hd / "score_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() and not a.restart else {}
    if state and state.get("config_sha") != sha:
        raise RuntimeError(f"{state_path} was written under another config; pass --restart")
    state.setdefault("config_sha", sha)
    state.setdefault("stability", [])
    state.setdefault("sets", {})

    def save_state() -> None:
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, default=float))
        tmp.replace(state_path)

    # 1. stability: two independent passes on a 2k inner-fold subsample
    rng = np.random.default_rng([seed, 2025])
    n_stab = min(int(scfg.get("stability_rows", 2000)), len(rows["val"]))
    stab_rows = np.sort(rng.choice(rows["val"], size=n_stab, replace=False))
    K, K_max = int(sc.masks), int(scfg.get("max_masks", 64))
    thr = float(scfg.get("stability_min_spearman", 0.98))
    stab = state["stability"]
    done_k = {e["masks"]: e for e in stab}
    while K in done_k:  # rounds finished before an interruption
        if done_k[K]["spearman"] >= thr or K >= K_max:
            break
        K *= 2
    while not (K in done_k and (done_k[K]["spearman"] >= thr or K >= K_max)):
        p0, p1 = run(stab_rows, K, 0), run(stab_rows, K, 1)
        lab = meta["label"].to_numpy()[p0["row"].to_numpy()]
        rho = _spearman(p0["score"].to_numpy(), p1["score"].to_numpy())
        pos = lab == 1
        entry = {"masks": K, "n": int(n_stab), "spearman": rho,
                 "spearman_positives": _spearman(p0["score"].to_numpy()[pos], p1["score"].to_numpy()[pos])
                 if pos.sum() > 2 else None,
                 "pearson": float(np.corrcoef(p0["score"], p1["score"])[0, 1]),
                 "spearman_per_lead_median": float(np.median([_spearman(p0[c].to_numpy(), p1[c].to_numpy())
                                                              for c in LLR_COLS])),
                 "median_mc_se": float(np.nanmedian(p0["mc_se"])), "score_sd": float(np.std(p0["score"])),
                 "seconds_per_record": (p0.attrs["seconds"] + p1.attrs["seconds"]) / (2 * n_stab)}
        stab.append(entry)
        done_k[K] = entry
        print(f"[mgc] stability K={K}: spearman {rho:.4f}", flush=True)
        p0.to_parquet(hd / f"scores_stability_K{K}_p0.parquet", index=False)
        p1.to_parquet(hd / f"scores_stability_K{K}_p1.parquet", index=False)
        save_state()
        if rho >= thr or K >= K_max:
            break
        K *= 2
    out["stability"] = stab
    out["masks"] = K
    out["stability_passed"] = bool(stab[-1]["spearman"] >= thr)

    # 2. the scored sets: a class-stratified share of the inner fold (the fusion weight), the whole
    #    reporting fold, and a subsample of the training rows (DA offset, z-scores)
    val_sub = selection_rows(meta, rows["val"], float(scfg.get("val_fraction", 1.0)), seed)
    n_train = min(int(scfg.get("train_pool_rows", 20000)), len(rows["train"]))
    train_sub = np.sort(np.random.default_rng([seed, 4242]).choice(rows["train"], size=n_train, replace=False))
    for name, rr in (("val", val_sub), ("test", rows["test"]), ("train", train_sub)):
        prev = state["sets"].get(name)
        if prev and prev["masks"] == K and prev["n"] == len(rr) and (hd / f"scores_{name}.parquet").is_file():
            print(f"[mgc] {name}: already scored with K={K}; kept", flush=True)
            continue
        df = run(rr, K, 0)
        df.to_parquet(hd / f"scores_{name}.parquet", index=False)
        state["sets"][name] = {"masks": K, "n": int(len(rr)), "seconds": df.attrs["seconds"],
                               "records_per_s": len(rr) / max(df.attrs["seconds"], 1e-9)}
        save_state()
        print(f"[mgc] scored {name}: {len(rr)} records in {df.attrs['seconds'] / 60:.1f} min", flush=True)
    out["timings"] = state["sets"]

    # 3. the anchor-recipe head on the same training rows (only where a fused variant exists)
    variants = cfg["heads"][a.head].get("variants", {})
    if FUSED_VARIANTS & set(variants):
        import yaml

        from src.run import open_features
        from src.train.head import HeadConfig, fit_head, predict_head

        acfg = yaml.safe_load(resolve(cfg["anchor_head_config"]).read_text(encoding="utf-8"))
        hc = HeadConfig.from_dict(acfg["head"])
        feats = open_features(resolve(cfg["features_root"]), cfg["anchor_features"], "cls")
        tr = rows["train"]
        t0 = time.time()
        ahead, alog = fit_head(_RowView(feats, tr), meta["label"].to_numpy()[tr].astype(int), hc, seed, device)
        logits = predict_head(ahead, _RowView(feats, val_sub), device)
        pd.DataFrame({"row": val_sub, "record": records[val_sub], "score": logits.astype(float)}) \
            .to_parquet(hd / "anchor_recipe_val.parquet", index=False)
        out["anchor_recipe"] = {"head": acfg["head"], "n_train": int(len(tr)), "seconds": time.time() - t0,
                                "log": {k_: v for k_, v in alog.items() if k_ in ("lr_per_epoch", "train_loss")}}
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (hd / "score.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"[mgc] scored head {a.head} seed {seed} with K={K}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# register
# ---------------------------------------------------------------------------


def _aligned(df: pd.DataFrame, rows: np.ndarray, col: str = "score") -> np.ndarray:
    s = df.set_index("row")[col]
    missing = np.setdiff1d(rows, s.index.to_numpy())
    if len(missing):
        raise ValueError(f"{len(missing)} rows were not scored")
    return s.loc[rows].to_numpy(dtype=np.float64)


def _anchor_scores(cfg: dict, k: int, seed: int, records: np.ndarray, which: str) -> tuple[np.ndarray, str]:
    """The registered anchor re-baseline logits (``preds_<which>.parquet``) for ``records``."""
    run_dir = resolve(cfg["anchor_run"].format(k=k, seed=seed))
    p = pd.read_parquet(run_dir / f"preds_{which}.parquet", columns=["record", "score"]).set_index("record")["score"]
    miss = pd.Index(records).difference(p.index)
    if len(miss):
        raise ValueError(f"{run_dir.name}/preds_{which}.parquet lacks {len(miss)} records")
    return p.loc[records].to_numpy(dtype=np.float64), _rel(run_dir)


def _band_curve(frame: pd.DataFrame, scores: pd.DataFrame, bands: list[float], seed: int) -> list[dict]:
    """Selection statistics of the log-ratio restricted to each noise band (diagnostic)."""
    out = []
    for i in range(len(bands) - 1):
        col = f"band_{i}"
        if col not in scores.columns:
            break
        s = scores[col].to_numpy(dtype=np.float64)
        s = np.where(np.isfinite(s), s, 0.0)
        m = G.selection_metrics(frame.assign(score=s), seed=seed)
        out.append({"band": [bands[i], bands[i + 1]], **m})
    return out


def _corr_block(frame: pd.DataFrame, llr: np.ndarray, anchor: np.ndarray) -> dict[str, Any]:
    """Spearman(log-ratio, anchor logit) within strata: low among near-normal positives is the point (R3)."""
    lab = frame["label"].to_numpy(dtype=np.float64)
    six = frame["near_normal_six"].to_numpy(dtype=np.float64)
    ne = frame["normal_ecg"].to_numpy(dtype=np.float64)
    strata = {"near_normal_six_pos": (lab == 1) & (six == 1), "abnormal_six_pos": (lab == 1) & (six == 0),
              "normal_ecg_pos": (lab == 1) & (ne == 1), "negatives": lab == 0, "all": np.ones(len(lab), bool)}
    return {k_: {"n": int(m.sum()), "spearman": _spearman(llr[m], anchor[m]) if m.sum() > 2 else None}
            for k_, m in strata.items()}


def _duration_offsets(frame: pd.DataFrame, cols: dict[str, np.ndarray]) -> dict[str, Any]:
    """Short-minus-long mean score of CODE-15% negatives, in score SDs (training rows)."""
    from src.compass import duration as D

    out = {}
    for name, s in cols.items():
        off = D.training_offset(frame.assign(score=s))
        sd = float(np.std(s[(frame["label"].to_numpy() == 0)]))
        out[name] = None if off is None else {**off, "offset_in_sd": off["offset"] / sd if sd > 0 else None}
    return out


def cmd_register(a: argparse.Namespace) -> int:
    cfg, text, sha = load_config(a.config)
    k, seed = _k_seed(cfg, a)
    hd = head_dir(cfg, a.head, k, seed)
    if (hd / "register.json").exists() and not a.force:
        print(f"[mgc] {hd}/register.json exists; pass --force", file=sys.stderr)
        return 1
    sj = json.loads((hd / "score.json").read_text())
    tc = head_train_config(cfg, a.head)
    meta, _sig, _n, _order = load_world(cfg)
    rows = G.plan_rows(meta, k, seed, train_sources=tc.train_sources)
    records = meta["record"].to_numpy()
    sv, st, str_ = (pd.read_parquet(hd / f"scores_{n}.parquet") for n in ("val", "test", "train"))
    train_rows = str_["row"].to_numpy(dtype=np.int64)
    if not np.isin(train_rows, rows["train"]).all():
        raise ValueError("training-pool scores include rows outside the head's training rows")
    val_rows, test_rows = np.sort(sv["row"].to_numpy(dtype=np.int64)), rows["test"]
    if not np.isin(val_rows, rows["val"]).all():
        raise ValueError("selection scores include rows outside the inner fold")
    vframe = meta.iloc[val_rows].reset_index(drop=True)
    tframe = meta.iloc[test_rows].reset_index(drop=True)
    trframe = meta.iloc[train_rows].reset_index(drop=True)
    llr = {"val": st_llr(sv, val_rows), "test": st_llr(st, test_rows), "train": st_llr(str_, train_rows)}
    s_val, s_test, s_train = (_aligned(sv, val_rows), _aligned(st, test_rows), _aligned(str_, train_rows))
    std = G.Standardiser.fit(llr["train"])
    z = {n: std(v) for n, v in llr.items()}
    from src.run import open_features

    feats = open_features(resolve(cfg["features_root"]), cfg["anchor_features"], "cls")
    ev = dict(cfg.get("eval") or {})
    if a.n_jobs is not None:
        ev["n_jobs"] = a.n_jobs
    registry_path = resolve(cfg["registry_path"]) if cfg.get("registry_path") else None
    variants: dict[str, str] = dict(cfg["heads"][a.head]["variants"])
    fus = cfg.get("fusion") or {}
    diag: dict[str, Any] = {"head": a.head, "seed": seed, "outer_fold": k, "masks": sj["masks"],
                            "stability": sj["stability"], "standardiser": std.to_json(),
                            "note": "inner-fold statistics select; outer-fold diagnostics are descriptive only"}
    diag["inner_llr"] = G.selection_metrics(vframe.assign(score=s_val), seed=seed)
    bands = [float(b) for b in cfg["score"].get("tau_bands", [])]
    if "band_0" in sv.columns:
        diag["inner_band_curve"] = _band_curve(vframe, sv.set_index("row").loc[val_rows].reset_index(), bands, seed)
        diag["outer_band_curve_descriptive"] = _band_curve(tframe, st.set_index("row").loc[test_rows].reset_index(),
                                                           bands, seed)
    common = dict(meta=meta, k=k, seed=seed, test_rows=test_rows, train_rows=train_rows, pool_rows=rows["pool"],
                  features=feats, eval_cfg=ev, config_text=text, config_sha=sha, registry_path=registry_path,
                  task=cfg.get("task", "S4X"), label_policy=cfg["label_policy"],
                  provisional=bool(cfg.get("provisional", False)), force=a.force)
    results_root = resolve(cfg.get("results_root", "results/runs"))
    summaries = {}
    alpha_info = None
    anchor_recipe_val = None
    if FUSED_VARIANTS & set(variants):
        anchor_recipe_val = _aligned(pd.read_parquet(hd / "anchor_recipe_val.parquet"), val_rows)
        alpha_info = G.choose_alpha(vframe, anchor_recipe_val, z["val"], fus.get("alphas", [0.0, 0.5, 1.0]),
                                    tolerance=float(fus.get("tolerance", 0.01)), seed=seed)
        diag["alpha"] = alpha_info
        diag["inner_anchor_recipe"] = next(r for r in alpha_info["table"] if r["alpha"] == 0.0)
        diag["kill_criterion"] = {
            "alpha_star": alpha_info["alpha"], "llr_p2_near_normal": diag["inner_llr"]["p2_near_normal"],
            "anchor_p2_near_normal": diag["inner_anchor_recipe"]["p2_near_normal"],
            "killed": bool(alpha_info["alpha"] == 0.0 and diag["inner_llr"]["p2_near_normal"]
                           < diag["inner_anchor_recipe"]["p2_near_normal"] - 0.05),
            "rule": "R3 D2: kill if alpha* = 0 and the log-ratio alone has inner-fold P2 below anchor - 0.05"}
        diag["inner_corr_llr_vs_anchor"] = _corr_block(vframe, s_val, anchor_recipe_val)
    from src.run import existing_run

    for variant, objective in variants.items():
        rid = G.variant_run_id(variant, k, seed)
        prior = existing_run(results_root / rid, rid, registry_path)
        if prior is not None and not a.force and (results_root / rid / "run.json").is_file():
            # a retry after a partial failure: this variant is already registered (append-only)
            summaries[variant] = json.loads((results_root / rid / "run.json").read_text())
            print(f"[mgc] {rid} already registered ({prior}); skipped", flush=True)
            continue
        if variant in FUSED_VARIANTS:
            alpha = float(alpha_info["alpha"])
            a_test, src_run = _anchor_scores(cfg, k, seed, records[test_rows], "outer_fold_all")
            a_train, _ = _anchor_scores(cfg, k, seed, records[train_rows], f"train_pool_f{k}")
            test_scores, train_scores = a_test + alpha * z["test"], a_train + alpha * z["train"]
            extra = {"alpha": alpha, "anchor_run": src_run, "head_dir": _rel(hd),
                     "fusion": "anchor re-baseline logit + alpha * z(mean log-ratio); alpha chosen on inner fold "
                               f"{int(rows['inner_fold'][0])} with an anchor-recipe head fitted on the head's "
                               "training rows", "masks": sj["masks"]}
            diag.setdefault("outer_corr_llr_vs_anchor_descriptive", _corr_block(tframe, s_test, a_test))
            diag.setdefault("duration_offsets_train", _duration_offsets(
                trframe, {"llr": s_train, "anchor_rebaseline": a_train, variant: train_scores}))
        else:
            test_scores, train_scores = s_test, s_train
            extra = {"head_dir": _rel(hd), "masks": sj["masks"],
                     "score": "mean over leads of the per-lead mean log-ratio over scored patch terms"}
        extra.update(stability_spearman=sj["stability"][-1]["spearman"], head_kind=tc.head_kind,
                     train_sources=tc.train_sources, inner_fold=int(rows["inner_fold"][0]))
        summaries[variant] = G.register_variant(run_id=rid, run_dir=results_root / rid, objective=objective,
                                                test_scores=test_scores, train_scores=train_scores, extra=extra,
                                                **common)
    diag.setdefault("duration_offsets_train", _duration_offsets(trframe, {"llr": s_train}))
    diag["registered"] = {v: {"run_id": s["run_id"], "n_registry_rows": s["n_registry_rows"]}
                          for v, s in summaries.items()}
    diag["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (hd / "register.json").write_text(json.dumps(diag, indent=2, default=float))
    print(f"[mgc] registered {sorted(summaries)} for head {a.head} seed {seed}", flush=True)
    return 0


def st_llr(df: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    return df.set_index("row").loc[rows, LLR_COLS].to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# timing (container feasibility)
# ---------------------------------------------------------------------------


def cmd_timing(a: argparse.Namespace) -> int:
    cfg, _text, _sha = load_config(a.config)
    k, seed = _k_seed(cfg, a)
    hd = head_dir(cfg, a.head, k, seed)
    device = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    meta, sig, n_rows, _ = load_world(cfg)
    rows = G.plan_rows(meta, k, seed)
    K = int(a.masks or json.loads((hd / "score.json").read_text())["masks"])
    head = G.load_head(hd / "head.pt", device)
    encoder = load_encoder(device)
    sc = score_config(cfg)
    mm = np.memmap(sig, dtype=np.float32, mode="r", shape=(n_rows, G.SEQ_LEN, G.N_LEADS))
    rr = np.sort(np.random.default_rng([seed, 99]).choice(rows["val"], size=a.n, replace=False))
    recs = meta["record"].to_numpy()[rr]
    lat = []
    for i, r in enumerate(rr):
        x = torch.from_numpy(np.ascontiguousarray(np.asarray(mm[r]).T))[None].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.time()
        G.score_batch(encoder, head, x, [recs[i]], sc, masks=K)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lat.append(time.time() - t0)
    lat = np.asarray(lat[3:])
    n_test = 81_000
    med = float(np.median(lat))
    res = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else f"cpu ({torch.get_num_threads()} threads)",
           "head": a.head, "masks": K, "n_records": int(len(lat)), "single_record_s_median": med,
           "single_record_s_p90": float(np.percentile(lat, 90)),
           "hours_81k_model_only": n_test * med / 3600,
           "anchor_pipeline_note": "the shipped anchor runs ~19 records/s end to end through run_model.py on an "
                                   "A6000 (D-021: ~70 min for 81k), which the fused variant adds",
           "hours_81k_with_anchor_pipeline": n_test * med / 3600 + 70 / 60,
           "a30_factor_range": [2, 4], "limit_hours_per_set": 48,
           "hidden_test_sets": {"REDS-II": 13720, "SaMi-Trop 3": 53444, "ELSA-Brasil": 13739}}
    res["hours_largest_set_a30_worst"] = 53444 * med / 3600 * 4 + 70 / 60 * 53444 / n_test * 4
    out = hd / (a.out_name or f"timing_{device.type}.json")
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


# ---------------------------------------------------------------------------
# summary (registry values only)
# ---------------------------------------------------------------------------

SUMMARY_SETS = [("outer_fold_all", "tpr_at_5"), ("outer_fold_all", "auroc"), ("P2_near_normal", "tpr_at_5"),
                ("P2n_near_normal", "tpr_at_5"), ("L2_P2_near_normal", "tpr_at_5"),
                ("L2_P2n_near_normal", "tpr_at_5"), ("L2_hard", "tpr_at_5"), ("P5_worst_group", "tpr_at_5"),
                ("P3_hard_negatives", "tpr_at_5"), ("DA_P2_near_normal", "tpr_at_5"),
                ("DA_P2n_near_normal", "tpr_at_5"), ("P4_probe_source", "balanced_accuracy")]
ANCHOR_RUN = re.compile(r"^anchor_rebaseline_f(?P<k>\d+)_s(?P<s>\d+)$")


def summary_table(registry: Optional[Path] = None, k: int = 0,
                  objectives: tuple[str, ...] = ("mgc", "mgc_fused", "mgc_gauss", "mgc_gauss_fused",
                                                 "mgc_gauss_code", "mgc_code")) -> str:
    from src.eval import registry as R

    latest: dict[tuple, tuple[str, float]] = {}
    for r in R.read(registry):
        m = ANCHOR_RUN.match(r["run_id"])
        if m and int(m.group("k")) == k and r["split"] == f"outer_fold_{k}":
            key = ("anchor_rebaseline", int(m.group("s")), r["eval_set"], r["metric"])
        elif r["model"] == G.MODEL_LABEL and r["split"] == G.split_name(k) and r["objective"] in objectives:
            key = (r["objective"], int(r["seed"]), r["eval_set"], r["metric"])
        else:
            continue
        if key not in latest or r["timestamp"] >= latest[key][0]:
            latest[key] = (r["timestamp"], float(r["value"]))
    names = ["anchor_rebaseline", *[o for o in objectives if any(key[0] == o for key in latest)]]
    lines = [f"| eval_set / metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for es, met in SUMMARY_SETS:
        cells = []
        for n in names:
            vals = {s: v for (o, s, e, mm), (_, v) in latest.items() if o == n and e == es and mm == met}
            if not vals:
                cells.append("—")
                continue
            cell = f"{np.mean(list(vals.values())):.3f} (n={len(vals)})"
            if n != "anchor_rebaseline":
                anc = {s: v for (o, s, e, mm), (_, v) in latest.items()
                       if o == "anchor_rebaseline" and e == es and mm == met}
                paired = [vals[s] - anc[s] for s in vals if s in anc]
                if paired:
                    cell += f" Δ{np.mean(paired):+.3f} [{min(paired):+.3f},{max(paired):+.3f}]"
            cells.append(cell)
        lines.append(f"| {es} / {met} | " + " | ".join(cells) + " |")
    head = ("Mean over seeds (n = seeds with a row). Δ = mean paired difference against "
            "anchor_rebaseline_f0_s<seed> paired by seed index only [min, max over seeds]; the MGC heads and the "
            "anchor heads share no randomness except, for *_fused, the anchor logits themselves.")
    return head + "\n\n" + "\n".join(lines)


def verdict_table(registry: Optional[Path] = None, k: int = 0,
                  objectives: tuple[str, ...] = ("mgc", "mgc_fused", "mgc_gauss", "mgc_gauss_fused",
                                                 "mgc_gauss_code", "mgc_code")) -> str:
    """The S4X read-out's verdict (``scripts/experiments/s4x_report.verdict``, imported, unchanged) applied
    to each objective against ``anchor_rebaseline_f<k>_s<seed>``, paired by seed index: the per-seed
    differences d_s, their mean and a t-interval with len(d_s) - 1 df. Registry values only."""
    from scipy import stats

    from scripts.experiments.s4x_report import CONTEXT, GUARDS, PRIMARY, SCREEN, verdict
    from src.eval import registry as R

    latest: dict[tuple, tuple[str, float]] = {}
    for r in R.read(registry):
        m = ANCHOR_RUN.match(r["run_id"])
        if m and int(m.group("k")) == k and r["split"] == f"outer_fold_{k}":
            key = ("anchor_rebaseline", int(m.group("s")), r["eval_set"], r["metric"])
        elif r["model"] == G.MODEL_LABEL and r["split"] == G.split_name(k) and r["objective"] in objectives:
            key = (r["objective"], int(r["seed"]), r["eval_set"], r["metric"])
        else:
            continue
        if key not in latest or r["timestamp"] >= latest[key][0]:
            latest[key] = (r["timestamp"], float(r["value"]))
    sets = PRIMARY + SCREEN + GUARDS + [c for c in CONTEXT if c not in PRIMARY + SCREEN + GUARDS]
    lines = ["Paired against anchor_rebaseline_f0_s<seed> by seed index only (no shared randomness except "
             "the anchor logits inside *_fused); interval = t over the per-seed differences (2 df for 3 seeds).", ""]
    for obj in objectives:
        if not any(key[0] == obj for key in latest):
            continue
        res = {}
        for es, met in sets:
            a_v = {s_: v for (o, s_, e, mm), (_, v) in latest.items() if o == obj and e == es and mm == met}
            c_v = {s_: v for (o, s_, e, mm), (_, v) in latest.items()
                   if o == "anchor_rebaseline" and e == es and mm == met}
            seeds = sorted(set(a_v) & set(c_v))
            if not seeds:
                res[(es, met)] = {"n_pairs": 0}
                continue
            d = np.array([a_v[s_] - c_v[s_] for s_ in seeds])
            r_ = {"n_pairs": len(d), "arm": float(np.mean([a_v[s_] for s_ in seeds])),
                  "control": float(np.mean([c_v[s_] for s_ in seeds])), "diff": float(d.mean())}
            if len(d) >= 2:
                half = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
                r_.update(clustered_lo=float(d.mean() - half), clustered_hi=float(d.mean() + half))
            res[(es, met)] = r_
        lines += [f"## {obj} vs anchor_rebaseline -> **{verdict(res)}**", "",
                  "| eval_set / metric | arm | anchor | diff | 95% t-interval | seeds |", "|---|---|---|---|---|---|"]
        for key in sets:
            r_ = res[key]
            if not r_.get("n_pairs"):
                lines.append(f"| {key[0]} / {key[1]} | — | — | — | — | 0 |")
                continue
            ci = f"[{r_['clustered_lo']:+.3f}, {r_['clustered_hi']:+.3f}]" if "clustered_lo" in r_ else "—"
            lines.append(f"| {key[0]} / {key[1]} | {r_['arm']:.3f} | {r_['control']:.3f} | {r_['diff']:+.3f} | "
                         f"{ci} | {r_['n_pairs']} |")
        lines.append("")
    return "\n".join(lines)


def cmd_summary(a: argparse.Namespace) -> int:
    text = summary_table(Path(a.registry) if a.registry else None, a.outer_fold or 0)
    text += "\n\n" + verdict_table(Path(a.registry) if a.registry else None, a.outer_fold or 0)
    if a.md:
        Path(a.md).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, gpu in (("score", cmd_score, True), ("register", cmd_register, False), ("timing", cmd_timing, True)):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--head", required=True)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--outer-fold", type=int, default=None)
        if gpu:
            p.add_argument("--device", default="cuda:0")
        p.add_argument("--force", action="store_true")
        p.set_defaults(fn=fn)
    sub.choices["register"].add_argument("--n-jobs", type=int, default=None)
    sub.choices["score"].add_argument("--restart", action="store_true", help="ignore score_state.json")
    sub.choices["timing"].add_argument("--n", type=int, default=60)
    sub.choices["timing"].add_argument("--masks", type=int, default=None)
    sub.choices["timing"].add_argument("--out-name", default=None)
    s = sub.add_parser("summary")
    s.add_argument("--registry", default=None)
    s.add_argument("--outer-fold", type=int, default=0)
    s.add_argument("--md", default=None)
    s.set_defaults(fn=cmd_summary)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
