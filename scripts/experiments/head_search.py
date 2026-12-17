"""D-026 A: head-recipe search on cached anchor features, INNER FOLDS ONLY.

::

    python -m scripts.experiments.head_search --outer-fold 0 --device cuda:0 --shard 0/2
    python -m scripts.experiments.head_search --outer-fold 0 --device cuda:1 --shard 1/2
    python -m scripts.experiments.head_search --outer-fold 0 --merge

For reporting fold ``k`` the training pool is every labelled record with
``outer_fold not in {k, -1}``; inner fold ``j`` (default ``0``, the one
``src/run.py`` holds out for seed 0) is the evaluation set and the rest of
the pool trains. Outer fold ``k`` is never read -- the row sets go through
``src.run.assert_no_leakage`` before anything is loaded (project rule 4).

Grid (scope of D-026 A as set by the author on 2026-09-27: our encoder and
per-lead features; demographics only by concatenation, never FiLM; no soft
labels, no layer aggregation, no augmentation recipe). Sixteen head options
(:data:`HEAD_OPTIONS`): the anchor ensemble (``non_linear``, mean of lead
logits), ``lead_attention`` (builds on our LAMAE), ``concat_mlp``, and
``pooled_ensemble`` with pool {max, lse_fixed, lse_learned, noisy_or,
softmax_weights, l1_weights} x lead_contrast {off, on} plus mean pool with
lead_contrast on. Each option gets ``--per-option`` (default 2) random cells
of feature {cls, mean, both} x epochs {5, 15, 30} x lr {3e-4, 1e-3}; losses
{bce, focal, group_dro, nnpu} with the balanced sampler and bce_pos_weight
with the natural sampler are assigned round-robin over a shuffled order so
each appears equally often. Batch 256, AdamW wd 0.05, per-step cosine
schedule with 500 warmup steps. ``--n-demo`` (default 10) of the cells are
re-run *with* demographics (age + sex concatenated into the final layer), so
every demographics config has a twin without and the P2 gap can be compared
pairwise (``p2_gap_*``: inner-fold, unequalised tpr(abnormal) -
tpr(near_normal)). Plus the anchor recipe itself (``anchor_ref``:
non_linear, cls, one epoch, anchor schedule).

``--emit NAME=CONFIG_ID ...`` writes the chosen candidates as
``configs/improve/head_<NAME>.yaml`` (derived from
``configs/anchor_rebaseline.yaml``; task S5.1, label policy and eval block
unchanged, rows on split ``outer_fold_<k>_head_<NAME>`` per D-020) and the
5 folds x 3 seeds queue ``scripts/jobs/queues/improve_heads.jsonl``.

Per config, every epoch's inner-fold metrics are logged (``fit_head(...,
log_all_val_metrics=True)``): TPR@5%, AUROC, P2 near-normal TPR@5% (six-label
definition) and P5 worst-group TPR@5%, all through ``src.eval.metrics``. The
table reports them at the epoch that maximises P2 near-normal (``*_at_p2``)
and at the epoch that maximises worst-group (``*_at_wg``). Caveat, stated in
the output: the same inner fold picks the epoch and scores it, so values are
optimistic by the epoch choice (similar across configs; longer runs get more
epochs to choose from). Nothing here is a reported number; the candidates
are re-run on all five outer folds by ``src/run.py``.

``--grid v2`` (S4.3 / S5.2 / S5.3, 2026-09-28): demographics ON in every
cell at the author's request (D-028), on two base heads -- the anchor
ensemble on CLS (``nl``: 10 epochs, lr 3e-4, cosine, balanced BCE; plus the
anchor recipe itself, ``anc``) and D-032's best candidate
``contrast_both_nnpu`` (``cb``) -- crossed with auxiliary physiology
supervision (``aux_lambda`` in {0.1, 0.3, 1.0}: six conduction labels + age +
sex, masked), SAM (``sam_rho`` in {0.02, 0.05, 0.1}) and weight averaging
(SWA start epoch / EMA decay chosen on the inner fold), singly and in a few
combinations; reference cells ``anchor_ref`` (no demographics) and
``anchor_ref_demo``. Output ``results/experiments/head_search2_f<k>*.csv``;
for weight-averaged cells the ``*_at_p2`` / ``*_at_wg`` columns are read at
the averaged candidate (SWA start or EMA decay x epoch) that maximises the
metric, and ``best_epoch_*`` names that candidate.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import run as R  # noqa: E402
from src.train.head import HeadConfig, _preload, fit_head  # noqa: E402

#: (name, kind, head_kwargs)
HEAD_OPTIONS = ([("non_linear", "non_linear", {}), ("lead_attention", "lead_attention", {}),
                 ("concat_mlp", "concat_mlp", {}),
                 ("pool_mean_contrast", "pooled_ensemble", {"pool": "mean", "lead_contrast": True})]
                + [(f"pool_{p}" + ("_contrast" if c else ""), "pooled_ensemble", {"pool": p, "lead_contrast": c})
                   for p in ("max", "lse_fixed", "lse_learned", "noisy_or", "softmax_weights", "l1_weights")
                   for c in (False, True)])
FEATURES = ("cls", "mean", "both")
EPOCHS = (5, 15, 30)
LRS = (3e-4, 1e-3)
LOSSES = ("bce", "focal", "bce_pos_weight", "group_dro", "nnpu")
METRICS = ("p2_near_normal", "worst_group", "tpr_at_5", "auroc", "p2_abnormal", "p2_gap",
           "p2n_near_normal", "p2n_abnormal", "p2n_gap")
OUT_DIR = REPO_ROOT / "results" / "experiments"


def grid(per_option: int, n_demo: int, grid_seed: int) -> list[dict]:
    """``anchor_ref`` + ``per_option`` cells per head option + ``n_demo`` demographics twins."""
    rng = random.Random(grid_seed)
    rest = list(itertools.product(FEATURES, EPOCHS, LRS))
    cells = [(opt, *c) for opt in HEAD_OPTIONS for c in rng.sample(rest, per_option)]
    rng.shuffle(cells)
    out = [{"config_id": "anchor_ref", "option": "anchor_ref", "kind": "non_linear", "head_kwargs": {},
            "feature": "cls", "epochs": 1, "lr": None, "loss": "bce", "schedule": "anchor", "demographics": False}]
    base = []
    for i, ((name, kind, kw), feat, e, lr) in enumerate(cells):
        loss = LOSSES[i % len(LOSSES)]
        base.append({"config_id": f"{name}_{feat}_e{e}_lr{lr:g}_{loss}", "option": name, "kind": kind,
                     "head_kwargs": kw, "feature": feat, "epochs": e, "lr": lr, "loss": loss,
                     "schedule": "cosine", "demographics": False})
    twins = [dict(c, config_id=c["config_id"] + "_demo", demographics=True) for c in rng.sample(base, n_demo)]
    return out + base + twins


#: v2 base heads (name -> cell fields); demographics on in all of them.
V2_BASES = {
    "anc": {"kind": "non_linear", "head_kwargs": {}, "feature": "cls", "epochs": 1, "lr": None, "loss": "bce",
            "schedule": "anchor"},
    "nl": {"kind": "non_linear", "head_kwargs": {}, "feature": "cls", "epochs": 10, "lr": 3e-4, "loss": "bce",
           "schedule": "cosine"},
    "cb": {"kind": "pooled_ensemble", "head_kwargs": {"pool": "mean", "lead_contrast": True}, "feature": "both",
           "epochs": 5, "lr": 3e-4, "loss": "nnpu", "schedule": "cosine"},
}
#: (aux_lambda, sam_rho, weight_avg) combinations per v2 base.
V2_FULL = ([(0.0, 0.0, "none")] + [(a, 0.0, "none") for a in (0.1, 0.3, 1.0)]
           + [(0.0, r, "none") for r in (0.02, 0.05, 0.1)] + [(0.0, 0.0, "swa"), (0.0, 0.0, "ema")]
           + [(0.3, 0.05, "none"), (1.0, 0.05, "none"), (0.3, 0.0, "swa"), (0.0, 0.05, "swa"), (0.3, 0.05, "ema")])
V2_ANCHOR = [(0.3, 0.0, "none"), (1.0, 0.0, "none"), (0.0, 0.05, "none"), (0.0, 0.0, "ema")]
#: Head-input normalisations (coordinator addition, 2026-09-28) and their id tokens.
V2_NORMS = {"standardise": "std", "standardise_per_lead": "stdlead", "pca_whiten": "pca"}
V2_PCA_DIM = 256


def _v2_id(base: str, aux: float, rho: float, avg: str, norm: str = "none", rhythm: bool = False,
           demo: bool = True) -> str:
    parts = [base, "demo" if demo else "nodemo"]
    if norm != "none":
        parts.append(V2_NORMS[norm])
    if rhythm:
        parts.append("rhythm")
    if aux:
        parts.append(f"aux{aux:g}")
    if rho:
        parts.append(f"sam{rho:g}")
    if avg != "none":
        parts.append(avg)
    return "_".join(parts)


def grid_v2(nodemo_twins: Sequence[str] = ()) -> list[dict]:
    """S4.3/S5.2/S5.3 cells, demographics on; ``anchor_ref`` (no demographics) as the reference.

    ``nodemo_twins``: config_ids to append again *without* demographics
    (``..._demo...`` -> ``..._nodemo...``), for the D-028 pairwise check of the
    P2 gap (run them with ``--only``).
    """
    ref = {"config_id": "anchor_ref", "option": "anchor_ref", **V2_BASES["anc"], "demographics": False,
           "aux_lambda": 0.0, "sam_rho": 0.0, "weight_avg": "none"}
    out = [ref, dict(ref, config_id="anchor_ref_demo", option="anc", demographics=True)]
    for base, combos in (("anc", V2_ANCHOR), ("nl", V2_FULL), ("cb", V2_FULL)):
        for aux, rho, avg in combos:
            out.append({"config_id": _v2_id(base, aux, rho, avg), "option": base, **V2_BASES[base],
                        "demographics": True, "aux_lambda": aux, "sam_rho": rho, "weight_avg": avg})

    def cell(base, aux=0.0, rho=0.0, avg="none", norm="none", rhythm=False, demo=True):
        return {"config_id": _v2_id(base, aux, rho, avg, norm, rhythm, demo), "option": base, **V2_BASES[base],
                "demographics": demo, "aux_lambda": aux, "sam_rho": rho, "weight_avg": avg,
                "input_norm": norm, "rhythm": rhythm}

    # Head-input normalisation: anchor recipe with and without demographics, the two
    # other bases, and crossed with aux / SAM / EMA on the cheap bases.
    for norm in V2_NORMS:
        out += [cell("anc", norm=norm, demo=False), cell("anc", norm=norm), cell("nl", norm=norm),
                cell("cb", norm=norm)]
        out += [cell("anc", 0.3, norm=norm), cell("anc", rho=0.05, norm=norm), cell("anc", avg="ema", norm=norm),
                cell("nl", 0.3, norm=norm), cell("nl", avg="ema", norm=norm)]
    # Hybrid rhythm view (exploratory): same pattern.
    out += [cell("anc", rhythm=True, demo=False), cell("anc", rhythm=True), cell("nl", rhythm=True),
            cell("cb", rhythm=True)]
    out += [cell("anc", norm=norm, rhythm=True) for norm in V2_NORMS]
    out += [cell("anc", 0.3, rhythm=True), cell("anc", rho=0.05, rhythm=True), cell("anc", avg="ema", rhythm=True),
            cell("nl", 0.3, rhythm=True), cell("nl", avg="ema", rhythm=True)]
    by_id = {c["config_id"]: c for c in out}
    for cid in nodemo_twins:
        if cid not in by_id or not by_id[cid]["demographics"]:
            raise ValueError(f"no demographics cell {cid!r} in the v2 grid")
        twin = cid.replace("_demo", "_nodemo", 1) if cid != "anchor_ref_demo" else "anchor_ref"
        if twin not in by_id:  # some twins are already grid cells (anc_nodemo_*, anchor_ref)
            out.append(dict(by_id[cid], config_id=twin, demographics=False))
            by_id[twin] = out[-1]
    return out


def task_for(c: dict) -> str:
    """PLAN.md task a cell belongs to: aux -> S4.3, SAM -> S5.2, averaging -> S5.3, else S5.1."""
    if c.get("aux_lambda", 0.0) > 0:
        return "S4.3"
    if c.get("sam_rho", 0.0) > 0:
        return "S5.2"
    if c.get("weight_avg", "none") != "none":
        return "S5.3"
    return "S5.1"


def head_config(c: dict) -> HeadConfig:
    norm = c.get("input_norm", "none")
    extra = dict(aux_lambda=float(c.get("aux_lambda", 0.0)), sam_rho=float(c.get("sam_rho", 0.0)),
                 weight_avg=c.get("weight_avg", "none"), input_norm=norm,
                 norm_dim=V2_PCA_DIM if norm == "pca_whiten" else None, rhythm=bool(c.get("rhythm", False)))
    if c["schedule"] == "anchor":  # configs/anchor_rebaseline.yaml's head, with selection logging
        return HeadConfig(select_metric="p2_near_normal", preload=True, demographics=bool(c["demographics"]),
                          **extra)
    dropout = 0.1 if c["kind"] == "lead_attention" else 0.3
    return HeadConfig(kind=c["kind"], head_kwargs=dict(c["head_kwargs"]), batch_size=256, learning_rate=c["lr"], weight_decay=0.05,
                      epochs=c["epochs"], schedule="cosine", warmup_steps=500, loss=c["loss"],
                      balanced=c["loss"] != "bce_pos_weight", dropout=dropout, select_metric="p2_near_normal",
                      preload=True, demographics=bool(c["demographics"]), **extra)


def load_pool(k: int, j: int, device: str):
    cfg, _, _ = R.load_config(REPO_ROOT / "configs" / "anchor_rebaseline.yaml")
    meta = R.load_world(cfg)
    lab = R.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[lab.index, "label"] = lab["label"].astype(float)
    outer, inner = meta["outer_fold"].to_numpy(), meta["inner_fold"].to_numpy()
    pool = meta["label"].notna().to_numpy() & (outer != k) & (outer >= 0)
    train, val = np.flatnonzero(pool & (inner != j)), np.flatnonzero(pool & (inner == j))
    R.assert_no_leakage(outer[train], k, "search training")
    R.assert_no_leakage(outer[val], k, "search evaluation")
    fm = R.feature_meta(cfg["features_root"], cfg["model"])
    R.check_records_hash(meta, fm)
    from src.compass.p5_worst_group import groups as p5_groups

    labels = meta["label"].to_numpy()
    world = {"y_train": labels[train].astype(int), "y_val": labels[val].astype(int),
             "val_groups": p5_groups(meta.iloc[val]),
             "val_nn": meta["near_normal_six"].to_numpy(dtype=float)[val],
             "n_train": len(train), "n_val": len(val),
             "demo_train": (meta["age"].to_numpy()[train], meta["sex"].to_numpy()[train]),
             "demo_val": (meta["age"].to_numpy()[val], meta["sex"].to_numpy()[val]),
             "loss_inputs": {loss: R.loss_inputs(meta, train, loss) for loss in ("group_dro", "nnpu")},
             "aux_train": R.aux_targets(meta, train)}
    if "normal_ecg" in meta.columns:
        world["val_ne"] = meta["normal_ecg"].to_numpy(dtype=float)[val]
    from src.data import rhythm_view
    from src.data.signals import records_sha256

    rc = rhythm_view.open_cache(None, records_sha256([str(r) for r in meta["record"].to_numpy()]))
    world["rhythm_train"], world["rhythm_val"] = rhythm_view.from_cache(rc, train), rhythm_view.from_cache(rc, val)
    dev = torch.device(device)
    # One float16 [n, 12, 1536] tensor per split (CLS then mean, = src.run.ConcatFeatures); "cls" and
    # "mean" are views into it, so the "both" cells cost no second copy on the GPU.
    both = []
    for rows in (train, val):
        t0 = time.time()
        out = None
        for i, kind in enumerate(("cls", "mean")):
            block = _preload(R._RowView(R.open_features(cfg["features_root"], cfg["model"], kind), rows), dev)
            if out is None:
                out = torch.empty((block.shape[0], block.shape[1], 2 * block.shape[2]), dtype=block.dtype,
                                  device=dev)
            out[..., i * block.shape[2]:(i + 1) * block.shape[2]] = block
            del block
        both.append(out)
        print(f"[search] preloaded cls+mean: {tuple(out.shape)} in {time.time() - t0:.0f}s", flush=True)
    d = both[0].shape[2] // 2
    feats = {"both": tuple(both), "cls": tuple(b[..., :d] for b in both), "mean": tuple(b[..., d:] for b in both)}
    return world, feats


def features_for(feats: dict, kind: str):
    return feats[kind]


def summarise(c: dict, log: dict, world: dict, k: int, j: int, seed: int) -> dict:
    averaged = c.get("weight_avg", "none") != "none" and log.get("avg_candidates")
    if averaged:  # the averaged candidates compete, not the raw epochs
        per_epoch = [x["val_all"] for x in log["avg_candidates"]]
        names = [x["name"] for x in log["avg_candidates"]]
    else:
        per_epoch = log["val_all"]
        names = list(range(len(per_epoch)))
    row = {"outer_fold": k, "inner_fold": j, "seed": seed, **{x: c[x] for x in
           ("config_id", "option", "kind", "feature", "epochs", "lr", "loss", "schedule", "demographics")}}
    if "aux_lambda" in c:  # v2 cells: a fixed column set, so every row of a part file has the same fields
        for x, default in (("aux_lambda", 0.0), ("sam_rho", 0.0), ("weight_avg", "none"), ("input_norm", "none"),
                           ("rhythm", False)):
            row[x] = c.get(x, default)
    for tag, key in (("p2", "p2_near_normal"), ("wg", "worst_group")):
        vals = np.array([e.get(key, np.nan) for e in per_epoch], dtype=float)
        best = int(np.nanargmax(vals)) if np.isfinite(vals).any() else len(per_epoch) - 1
        row[f"best_epoch_{tag}"] = names[best]
        for m in METRICS:
            row[f"{m}_at_{tag}"] = float(per_epoch[best].get(m, np.nan))
    for m in METRICS:
        row[f"{m}_last"] = float(per_epoch[-1].get(m, np.nan))
    row.update(n_train=world["n_train"], n_val=world["n_val"], n_val_pos=int(world["y_val"].sum()),
               n_val_nn_pos=int(((world["y_val"] == 1) & (world["val_nn"] == 1)).sum()),
               seconds=round(log["seconds"], 1))
    return row


def _prefix(grid_name: str) -> str:
    return "head_search2" if grid_name == "v2" else "head_search"


def run_shard(args) -> None:
    k, j = args.outer_fold, args.inner_fold
    configs = grid_v2(args.twins) if args.grid == "v2" else grid(args.per_option, args.n_demo, args.grid_seed)
    if args.only:
        missing = set(args.only) - {c["config_id"] for c in configs}
        if missing:
            raise SystemExit(f"--only names cells not in the grid: {sorted(missing)}")
        configs = [c for c in configs if c["config_id"] in set(args.only)]
    si, sn = (int(x) for x in args.shard.split("/"))
    mine = configs[si::sn]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part = OUT_DIR / f"{_prefix(args.grid)}_f{k}.part{si}.csv"
    logp = OUT_DIR / f"{_prefix(args.grid)}_f{k}.part{si}.epochs.jsonl"
    done = set()
    if part.is_file():
        with open(part) as f:
            done = {r["config_id"] for r in csv.DictReader(f)}
    todo = [c for c in mine if c["config_id"] not in done]
    print(f"[search] fold {k} inner {j} shard {si}/{sn}: {len(mine)} configs, {len(todo)} to run", flush=True)
    if not todo:
        return
    world, feats = load_pool(k, j, args.device)
    for c in todo:
        tr, va = features_for(feats, c["feature"])
        t0 = time.time()
        head, log = fit_head(tr, world["y_train"], head_config(c), args.seed, args.device, val=(va, world["y_val"]),
                             val_groups=world["val_groups"], val_near_normal=world["val_nn"],
                             log_all_val_metrics=True, demo=world["demo_train"], val_demo=world["demo_val"],
                             aux=world["aux_train"] if c.get("aux_lambda", 0.0) > 0 else None,
                             rhythm=world["rhythm_train"] if c.get("rhythm") else None,
                             val_rhythm=world["rhythm_val"] if c.get("rhythm") else None,
                             val_normal_ecg=world.get("val_ne"),
                             **world["loss_inputs"].get(c["loss"], {}))
        row = summarise(c, log, world, k, j, args.seed)
        new = not part.is_file()
        with open(part, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        with open(logp, "a") as f:
            f.write(json.dumps({"config_id": c["config_id"], "val_all": log["val_all"],
                                "train_loss": log["train_loss"], "dro_q": log.get("dro_q"),
                                "lead_weights": log.get("lead_weights"),
                                "avg_candidates": log.get("avg_candidates"),
                                "weight_avg_choice": log.get("weight_avg_choice"), "aux": log.get("aux"),
                                "input_norm": log.get("input_norm"), "rhythm": log.get("rhythm")},
                               default=float) + "\n")
        print(f"[search] {c['config_id']}: p2nn@p2={row['p2_near_normal_at_p2']:.3f} "
              f"p2n@p2={row['p2n_near_normal_at_p2']:.3f} "
              f"wg@p2={row['worst_group_at_p2']:.3f} tpr@p2={row['tpr_at_5_at_p2']:.3f} "
              f"auroc@p2={row['auroc_at_p2']:.3f} ep={row['best_epoch_p2']} ({time.time() - t0:.0f}s)", flush=True)
        del head, tr, va
        torch.cuda.empty_cache()


def _find_config(config_id: str, grid_name: str = "v1") -> dict:
    if grid_name == "v2":
        for c in grid_v2():
            if c["config_id"] == config_id:
                return c
        raise SystemExit(f"{config_id!r} is not in the v2 search grid")
    for per_option in (2,):
        for c in grid(per_option, 10, 20260927):
            if c["config_id"] == config_id:
                return c
    raise SystemExit(f"{config_id!r} is not in the default search grid")


def candidate_yaml(name: str, c: dict, select_metric: str = "p2_near_normal", patience: int | None = None,
                   task: str = "S5.1", grid_name: str = "v1") -> str:
    """The run config for one search cell, derived from configs/anchor_rebaseline.yaml."""
    import yaml

    base = (REPO_ROOT / "configs" / "anchor_rebaseline.yaml").read_text()
    anchor = yaml.safe_load(base)
    hc = head_config(c)
    head = {"kind": hc.kind}
    if hc.head_kwargs:
        head["head_kwargs"] = dict(hc.head_kwargs)
    head.update(batch_size=hc.batch_size, learning_rate=hc.learning_rate, weight_decay=hc.weight_decay,
                epochs=hc.epochs, schedule=hc.schedule, warmup_steps=hc.warmup_steps, loss=hc.loss,
                balanced=hc.balanced, drop_last=True, dropout=hc.dropout, demographics=hc.demographics,
                select_metric=select_metric, patience=patience, preload=True)
    if hc.aux_lambda > 0:
        head["aux_lambda"] = hc.aux_lambda
    if hc.sam_rho > 0:
        head["sam_rho"] = hc.sam_rho
    if hc.weight_avg != "none":
        head["weight_avg"] = hc.weight_avg
        head["swa_start"] = hc.swa_start
        if hc.weight_avg == "ema":
            head["ema_decays"] = list(hc.ema_decays)
    if hc.input_norm != "none":
        head["input_norm"] = hc.input_norm
        head["norm_eps"] = hc.norm_eps
        if hc.norm_dim is not None:
            head["norm_dim"] = hc.norm_dim
    if hc.rhythm:
        head["rhythm"] = True
    if hc.loss == "focal":
        head["focal_gamma"] = hc.focal_gamma
    if hc.loss == "group_dro":
        head["dro_step"] = hc.dro_step
    tags = []
    if c["kind"] == "lead_attention":
        tags.append("# builds on our LAMAE (arXiv:2603.26475): attention across per-lead embeddings")
    uses = [x for x, on in (("demographics concat", hc.demographics), ("weighted BCE", hc.loss == "bce_pos_weight"))
            if on]
    for u in uses:
        tags.append(f"# uses {u}, standard practice shared with the 2025 winning entries (DECISIONS.md D-028)")
    if hc.aux_lambda > 0:
        tags.append(f"# S4.3 auxiliary physiology supervision, lambda {hc.aux_lambda:g}: six conduction labels "
                    "(CODE-15% text-mined, PTB-XL cardiologist; SaMi-Trop masked) + age + sex; Chagas logit only is exported")
    if hc.sam_rho > 0:
        tags.append(f"# S5.2 sharpness-aware minimisation of the head, rho {hc.sam_rho:g}")
    if hc.weight_avg != "none":
        tags.append(f"# S5.3 weight averaging ({hc.weight_avg}); start epoch / decay chosen on the inner fold")
    if hc.input_norm != "none":
        tags.append(f"# head-input normalisation {hc.input_norm}" + (f" to {hc.norm_dim} dims" if hc.norm_dim else "")
                    + ", fitted on the training rows only and stored in head.pt")
    if hc.rhythm:
        tags.append("# hybrid rhythm view (S3.3 descriptors), exploratory")
    search = "head_search.py --grid v2" if grid_name == "v2" else "head_search.py"
    csvs = "head_search2_f*.csv" if grid_name == "v2" else "head_search_f*.csv"
    header = "\n".join([
        f"# D-026 A candidate '{name}': search cell {c['config_id']} of scripts/experiments/{search},",
        f"# chosen on inner folds only (results/experiments/{csvs}): P2 near-normal TPR@5% first,",
        "# P5 worst group as the guard (project rule 6). Derived from configs/anchor_rebaseline.yaml:",
        "# same encoder features, label policy and eval block; only the head recipe changes. Rows land on",
        f"# split outer_fold_<k>_head_{name} (D-020) so they never pool with the anchor's.",
        *tags, ""])
    cfg = {"run_name": f"improve_head_{name}", "task": task, "model": anchor["model"],
           "objective": anchor["objective"], "beta": anchor["beta"], "label_policy": anchor["label_policy"],
           "outer_fold": 0, "head": head, "eval": anchor["eval"], "splits": anchor["splits"],
           "metadata": anchor["metadata"], "features_root": anchor["features_root"],
           "feature_kind": c["feature"], "results_root": anchor["results_root"],
           "registry_path": anchor["registry_path"], "provisional": False, "split_suffix": f"head_{name}"}
    return header + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None)


def emit(pairs: list[str], select_metric: str, patience: int | None, grid_name: str = "v1",
         queue: str = "improve_heads") -> None:
    out_dir = REPO_ROOT / "configs" / "improve"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for pair in pairs:
        name, _, cid = pair.partition("=")
        c = _find_config(cid, grid_name)
        task = task_for(c) if grid_name == "v2" else "S5.1"
        path = out_dir / f"head_{name}.yaml"
        path.write_text(candidate_yaml(name, c, select_metric, patience, task=task, grid_name=grid_name))
        print(f"[emit] {path.relative_to(REPO_ROOT)} <- {cid}")
        mem = 14.0 if c["feature"] == "both" else 8.0
        for seed in (0, 1, 2):
            for k in range(5):
                rid = f"improve_head_{name}_f{k}_s{seed}"
                jobs.append({"job_id": rid, "cmd": [".venv/bin/python", "-m", "src.run", "--config",
                                                    str(path.relative_to(REPO_ROOT)), "--seed", str(seed),
                                                    "--outer-fold", str(k), "--device", "cuda:0"],
                             "cpus": 8, "depends_on": [], "done_marker": f"results/runs/{rid}/run.json",
                             "gpu_hours_est": 0.3, "gpu_mem_gb": mem, "kind": "improve_head",
                             "log": f"logs/jobs/{queue}/{rid}.log", "tags": [task, "D-026A", name]})
    q = REPO_ROOT / "scripts" / "jobs" / "queues" / f"{queue}.jsonl"
    q.write_text("".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs))
    print(f"[emit] {q.relative_to(REPO_ROOT)}: {len(jobs)} jobs")


def merge(k: int, grid_name: str = "v1") -> Path:
    import pandas as pd

    pre = _prefix(grid_name)
    parts = sorted(OUT_DIR.glob(f"{pre}_f{k}.part*.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df = df.sort_values(["p2_near_normal_at_p2", "worst_group_at_p2"], ascending=False)
    out = OUT_DIR / f"{pre}_f{k}.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    with open(OUT_DIR / f"{pre}_f{k}.epochs.jsonl", "w") as f:
        for p in sorted(OUT_DIR.glob(f"{pre}_f{k}.part*.epochs.jsonl")):
            f.write(p.read_text())
    print(f"[search] wrote {out} ({len(df)} configs)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outer-fold", type=int, default=0)
    ap.add_argument("--inner-fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-option", type=int, default=2)
    ap.add_argument("--n-demo", type=int, default=10)
    ap.add_argument("--grid-seed", type=int, default=20260927)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, metavar="CONFIG_ID",
                    help="run only these grid cells (the confirmation pass on another fold)")
    ap.add_argument("--emit", nargs="+", metavar="NAME=CONFIG_ID", default=None)
    ap.add_argument("--select-metric", default="p2_near_normal")
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--grid", choices=("v1", "v2"), default="v1",
                    help="v1: the D-032 head-recipe grid; v2: S4.3/S5.2/S5.3 with demographics on")
    ap.add_argument("--twins", nargs="+", default=[], metavar="CONFIG_ID",
                    help="v2: also define no-demographics twins of these cells (D-028 check; run with --only)")
    ap.add_argument("--queue", default=None, help="queue name for --emit (default improve_heads / improve_heads2)")
    a = ap.parse_args(argv)
    if a.emit:
        emit(a.emit, a.select_metric, a.patience, a.grid,
             a.queue or ("improve_heads2" if a.grid == "v2" else "improve_heads"))
    elif a.merge:
        merge(a.outer_fold, a.grid)
    else:
        run_shard(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
