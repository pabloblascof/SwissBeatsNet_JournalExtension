"""S5.5: test-time augmentation by cropping, evaluated on already-fitted heads.

::

    # 1. per-crop logits of every source head over every cache row (GPU, one pass per crop)
    python -m scripts.experiments.tta logits --source anchor_rebaseline \\
        --source improve_head_contrast_both_nnpu --device cuda:0
    # 2. battery + registry rows for each source run (CPU; shard with --runs)
    python -m scripts.experiments.tta eval --source anchor_rebaseline [--runs anchor_rebaseline_f0_s0 ...]
    # 3. 15-run means next to the sources, paired differences clustered by fold
    python -m scripts.experiments.tta summary --source anchor_rebaseline --source improve_head_contrast_both_nnpu

What
----
The anchor keeps only the first 2250 samples at 250 Hz (9.0 s) of a record;
a 10.2 s CODE-15%/SaMi-Trop record loses its last 1.2 s and a 10 s PTB-XL
record its last second. TTA scores each record on three windows of the same
preprocessed signal -- ``head`` (the anchor's), ``tail`` (last 2250 samples)
and ``center`` -- and averages the head's **logits** over them. Records of at
most 2250 samples are padded, so all three windows coincide for them.

The windows come from three feature caches encoded by the same frozen
encoder: ``data/cache/features/anchor_good_disco`` (head, the existing cache),
``anchor_good_disco_tail`` and ``anchor_good_disco_center`` (built from
``signals_250hz_{tail,center}.f32`` by ``src.data.features``).

Pre-specified, no selection
---------------------------
Nothing is fitted or selected here. Every source run's ``head.pt`` is used as
is, the crop set is fixed in advance (``CROPS``) and the aggregation is the
plain mean of logits; the reporting fold is only ever scored. The TTA row set
of each run is exactly the source's (``src.run.plan_rows`` with the source's
config, fold and seed), so TTA and source are paired record for record.

Registry
--------
``run_id = tta_<source run_id>``; ``model``/``objective``/``beta``/``seed``
are the source's; ``split = <source split>_tta`` (``outer_fold_<k>_tta`` for
the anchor, ``outer_fold_<k>_head_contrast_both_nnpu_tta`` for that
candidate), so TTA rows never pool with the source's or with each other's
(D-020). ``notes``: ``task=S5.5 policy=<policy> tta=head,tail,center
source=<source run_id>``. Metrics go through the standard battery
(``src.compass.battery.run_battery`` -> ``src.run.register_results`` ->
``src.eval.metrics``). P4 is not run: its probes read the encoder's features,
which TTA does not change, so P4 rows would only duplicate the source's.

Run directory ``results/runs/tta_<source>/``: ``head.pt`` (copied),
``config.yaml`` (the source config plus a ``tta`` block; its sha256 is the
row's ``config_sha``), ``run.json`` (with ``tta`` and the source's
``encoder`` provenance, so ``scripts/container/export_model.py --tta`` can
export it), ``preds_*.parquet`` and ``preds_train_pool_f<k>.parquet`` (TTA
scores on the source's training rows, for the container's top-fraction
threshold).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import run as RUN  # noqa: E402
from src.data.signals import CROPS  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402
from src.eval import report  # noqa: E402

TASK = "S5.5"
ANCHOR_ENCODER_ID = "anchor_good_disco"
RUNS_ROOT = REPO_ROOT / "results" / "runs"
OUT_ROOT = REPO_ROOT / "results" / "experiments" / "tta"
RUN_RE = re.compile(r"^(?P<name>.+)_f(?P<k>\d+)_s(?P<s>\d+)$")

#: Rows reported in the summary.
SUMMARY_ROWS = (("outer_fold_all", "tpr_at_5"), ("outer_fold_all", "auroc"),
                ("P2_near_normal", "tpr_at_5"), ("P3_hard_negatives", "tpr_at_5"),
                ("P5_worst_group", "tpr_at_5"))


def crop_encoder_id(crop: str, base: str = ANCHOR_ENCODER_ID) -> str:
    return base if crop == "head" else f"{base}_{crop}"


def source_runs(names: list[str], folds=range(5), seeds=range(3)) -> list[str]:
    out = []
    for name in names:
        for k in folds:
            for s in seeds:
                rid = f"{name}_f{k}_s{s}"
                if not (RUNS_ROOT / rid / "head.pt").is_file():
                    raise SystemExit(f"{RUNS_ROOT / rid / 'head.pt'} missing")
                out.append(rid)
    return out


def load_source_config(run_id: str) -> tuple[dict[str, Any], str]:
    cfg, text, _sha = RUN.load_config(RUNS_ROOT / run_id / "config.yaml")
    return cfg, text


def load_head(run_id: str) -> tuple[torch.nn.Module, str]:
    """The fitted head of a source run, rebuilt strictly, and its feature kind."""
    from src.models.heads import build_head

    blob = torch.load(RUNS_ROOT / run_id / "head.pt", map_location="cpu", weights_only=True)
    spec = blob.get("spec") or {"kind": blob["kind"], "n_leads": blob["n_leads"], "emb_dim": blob["emb_dim"]}
    head = build_head(**spec)
    head.load_state_dict(blob["state_dict"], strict=True)
    return head.eval(), str(blob["feature"])


def logits_path(run_id: str) -> Path:
    return OUT_ROOT / "logits" / f"{run_id}.npy"


# ---------------------------------------------------------------------------
# Phase 1: per-crop logits over every cache row
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_logits(run_ids: list[str], device: str, chunk: int = 4096, force: bool = False) -> None:
    """``logits/<run_id>.npy`` = float32 ``[len(CROPS), N]`` in ``CROPS`` order.

    One streaming pass per (crop, feature kind) over the cache, every head of
    that kind applied to each chunk -- the caches are 13.5 GB per kind, so
    reading them once per head would be 30x the I/O.
    """
    todo = [r for r in run_ids if force or not logits_path(r).is_file()]
    if not todo:
        print("[tta] logits exist for every run")
        return
    heads = {r: load_head(r) for r in todo}
    cfg0, _ = load_source_config(todo[0])
    meta = RUN.load_world(cfg0)
    n = len(meta)
    for r in todo:
        cfg, _ = load_source_config(r)
        if cfg["model"] != ANCHOR_ENCODER_ID:
            raise SystemExit(f"{r}: encoder {cfg['model']!r}; TTA caches exist only for {ANCHOR_ENCODER_ID}")
    out = {r: np.full((len(CROPS), n), np.nan, dtype=np.float32) for r in todo}
    kinds = sorted({f for _, f in heads.values()})
    for ci, crop in enumerate(CROPS):
        enc_id = crop_encoder_id(crop)
        RUN.check_records_hash(meta, RUN.feature_meta(cfg0["features_root"], enc_id))
        for kind in kinds:
            group = [r for r in todo if heads[r][1] == kind]
            feats = RUN.open_features(cfg0["features_root"], enc_id, kind)
            if feats.shape[0] != n:
                raise ValueError(f"{enc_id}/{kind}: {feats.shape[0]} rows, metadata {n}")
            mods = {r: heads[r][0].to(device) for r in group}
            t0 = time.time()
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                x = torch.from_numpy(np.array(feats[s:e], dtype=np.float32)).to(device)
                for r, h in mods.items():
                    out[r][ci, s:e] = h(x).float().cpu().numpy()
                if (s // chunk) % 20 == 0:
                    print(f"[tta] {crop}/{kind}: {e}/{n} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    (OUT_ROOT / "logits").mkdir(parents=True, exist_ok=True)
    for r, a in out.items():
        if not np.isfinite(a).all():
            raise ValueError(f"{r}: non-finite logits")
        np.save(logits_path(r), a)
    # Sanity: the head crop reproduces the source's reporting-fold scores.
    for r in todo:
        p = pd.read_parquet(RUNS_ROOT / r / "preds_outer_fold_all.parquet", columns=["row", "score"])
        d = np.abs(out[r][0, p["row"].to_numpy()] - p["score"].to_numpy())
        print(f"[tta] {r}: head crop vs source preds max|diff| = {d.max():.2e}")


# ---------------------------------------------------------------------------
# Phase 2: battery + registry
# ---------------------------------------------------------------------------


def tta_config_text(src_text: str, crops=CROPS) -> str:
    return (src_text.rstrip("\n") + "\n\n# S5.5 (scripts/experiments/tta.py): the head above, unchanged, scored as the\n"
            f"# mean logit over crops of the preprocessed record; no refit, no selection.\n"
            f"tta: {{crops: [{', '.join(crops)}], aggregate: mean_logit, source_run: {{}}}}\n")


def evaluate(run_id: str, force: bool = False, registry_path: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    m = RUN_RE.match(run_id)
    k, seed = int(m["k"]), int(m["s"])
    cfg, src_text = load_source_config(run_id)
    tta_id = f"tta_{run_id}"
    run_dir = RUNS_ROOT / tta_id
    text = tta_config_text(src_text).replace("source_run: {}", f"source_run: {run_id}")
    config_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()

    prior = RUN.existing_run(run_dir, tta_id, registry_path)
    supersede = None
    if prior is not None:
        if not force:
            raise RUN.ExistingRunError(f"{tta_id} exists (registered {prior}); pass --force to supersede")
        supersede = f"supersedes {tta_id} registered {prior}"

    meta = RUN.load_world(cfg)
    labelled = RUN.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    rows = RUN.plan_rows(meta, cfg, k, seed)

    L = np.load(logits_path(run_id))  # [n_crops, N]
    if L.shape != (len(CROPS), len(meta)):
        raise ValueError(f"{logits_path(run_id)} has shape {L.shape}")
    tta = L.astype(np.float64).mean(axis=0)

    # The paired source rows must be the rows scored here.
    src_rows = pd.read_parquet(RUNS_ROOT / run_id / "preds_outer_fold_all.parquet", columns=["row"])["row"]
    if not np.array_equal(np.sort(src_rows.to_numpy()), np.sort(rows["test"])):
        raise ValueError(f"{run_id}: reporting rows differ from the source run's")

    scores_by_record = pd.Series(tta[rows["test"]], index=meta["record"].to_numpy()[rows["test"]])
    ev = cfg["eval"]
    n_bootstrap = int(ev.get("n_bootstrap", 1000))
    ci_perm = int(ev.get("ci_permutations", 16))
    point_perm = int(ev.get("point_permutations", 10**4))
    interior_perm = int(ev.get("interior_point_permutations", 10**3))
    n_jobs = int(ev.get("n_jobs", 1))
    metrics = tuple(ev.get("metrics", report.DEFAULT_METRICS))
    results = RUN.run_battery(run_dir, meta, scores_by_record, None, None, seed=seed,
                              n_bootstrap=n_bootstrap, ci_permutations=ci_perm,
                              point_permutations=interior_perm, n_jobs=n_jobs,
                              p3_replicates=int(ev.get("p3_replicates", 5)),
                              p3_prevalence=float(ev.get("p3_prevalence", 0.02)),
                              proxies=("P2", "P3", "P5"))

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(text, encoding="utf-8")
    shutil.copyfile(RUNS_ROOT / run_id / "head.pt", run_dir / "head.pt")
    report.write_predictions(run_dir, f"train_pool_f{k}",
                             RUN._pred_frame(meta, rows["train"], tta[rows["train"]]))
    src_json = json.loads((RUNS_ROOT / run_id / "run.json").read_text())
    split = f"outer_fold_{k}" + (f"_{cfg['split_suffix']}" if cfg.get("split_suffix") else "") + "_tta"
    common = dict(model=str(cfg["model"]), objective=str(cfg["objective"]), beta=cfg["beta"], split=split,
                  seed=seed, config_sha=config_sha, provisional=bool(cfg["provisional"]))
    git = R.git_sha()
    notes = " ".join(x for x in (supersede, f"task={TASK}", f"policy={cfg['label_policy']}",
                                 f"tta={','.join(CROPS)}", f"source={run_id}") if x)
    written = RUN.register_results(tta_id, run_dir, results, common, metrics=metrics, n_bootstrap=n_bootstrap,
                                   ci_permutations=ci_perm, point_permutations=point_perm,
                                   interior_point_permutations=interior_perm, n_jobs=n_jobs,
                                   registry_path=registry_path, git_sha=git, notes=notes)
    summary = {"run_id": tta_id, "source_run": run_id, "tta": list(CROPS), "aggregate": "mean_logit",
               "config_sha": config_sha, "seed": seed, "outer_fold": k, "split": split,
               "n_test": int(len(rows["test"])), "n_train": int(len(rows["train"])),
               "encoder": src_json.get("encoder"),
               "feature_caches": {c: crop_encoder_id(c) for c in CROPS},
               "logits_file": str(logits_path(run_id).relative_to(REPO_ROOT)),
               "git_sha": git, "timestamp": R.utc_now(), "seconds_total": time.time() - t0,
               "n_registry_rows": len(written), "eval_sets": sorted({r["eval_set"] for r in written}),
               "head_file": "head.pt", "train_preds": f"preds_train_pool_f{k}.parquet",
               "supersedes": prior if force else None}
    report.write_run_json(run_dir, summary)
    print(f"[tta] {tta_id}: {len(written)} rows, {summary['seconds_total']:.0f}s", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Phase 3: summary
# ---------------------------------------------------------------------------


def latest_values(registry_path: Path | None = None) -> dict[tuple[str, str, str], float]:
    """``(run_id, eval_set, metric) -> value`` from the latest row of each key."""
    best: dict[tuple[str, str, str], tuple[str, float]] = {}
    for r in R.read(registry_path):
        key = (r["run_id"], r["eval_set"], r["metric"])
        if key not in best or r["timestamp"] >= best[key][0]:
            best[key] = (r["timestamp"], float(r["value"]))
    return {k: v[1] for k, v in best.items()}


def _t975(df: int) -> float:
    from scipy.stats import t

    return float(t.ppf(0.975, df)) if df > 0 else float("nan")


def summarise(names: list[str], registry_path: Path | None = None) -> pd.DataFrame:
    vals = latest_values(registry_path)
    out = []
    for name in names:
        for ev, met in SUMMARY_ROWS:
            a, b, folds = [], [], []
            for k in range(5):
                for s in range(3):
                    rid = f"{name}_f{k}_s{s}"
                    ka, kb = (f"tta_{rid}", ev, met), (rid, ev, met)
                    if ka in vals and kb in vals:
                        a.append(vals[ka]); b.append(vals[kb]); folds.append(k)
            if not a:
                continue
            a, b, folds = np.array(a), np.array(b), np.array(folds)
            d = a - b
            fold_d = np.array([d[folds == k].mean() for k in np.unique(folds)])
            fa = np.array([a[folds == k].mean() for k in np.unique(folds)])
            fb = np.array([b[folds == k].mean() for k in np.unique(folds)])
            ci = M.paired_difference(fa, fb, n_bootstrap=1000, seed=0)  # clustered: fold-level pairs
            out.append({"source": name, "eval_set": ev, "metric": met, "n_runs": len(a),
                        "tta_mean": a.mean(), "source_mean": b.mean(), "diff_mean": d.mean(),
                        "diff_fold_sd": fold_d.std(ddof=1) if len(fold_d) > 1 else np.nan,
                        "diff_fold_se": fold_d.std(ddof=1) / np.sqrt(len(fold_d)) if len(fold_d) > 1 else np.nan,
                        "diff_ci_low_foldboot": ci.ci_low, "diff_ci_high_foldboot": ci.ci_high,
                        # t interval on the fold-level mean differences (df = n_folds - 1)
                        "diff_ci_low_fold_t": fold_d.mean() - _t975(len(fold_d) - 1) * fold_d.std(ddof=1) / np.sqrt(len(fold_d)),
                        "diff_ci_high_fold_t": fold_d.mean() + _t975(len(fold_d) - 1) * fold_d.std(ddof=1) / np.sqrt(len(fold_d)),
                        "folds_improved": int((fold_d > 0).sum()), "n_folds": len(fold_d),
                        "runs_improved": int((d > 0).sum())})
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["logits", "eval", "summary"])
    ap.add_argument("--source", action="append", required=True, help="source run_name (5 folds x 3 seeds)")
    ap.add_argument("--runs", nargs="*", default=None, help="eval: restrict to these source run_ids")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    runs = source_runs(a.source)
    if a.phase == "logits":
        compute_logits(runs, a.device, force=a.force)
    elif a.phase == "eval":
        for r in (a.runs or runs):
            if r not in runs:
                raise SystemExit(f"{r} is not a run of {a.source}")
            evaluate(r, force=a.force)
    else:
        df = summarise(a.source)
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT_ROOT / "summary.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(df.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
