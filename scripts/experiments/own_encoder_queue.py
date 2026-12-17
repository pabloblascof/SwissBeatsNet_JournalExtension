"""Evaluation queue for the S4 own-encoder programme (DECISIONS.md D-048).

Every own encoder is read out exactly like the anchor: frozen, per-lead CLS
features cached once (``src.data.features``), then the anchor's head recipe
(``configs/anchor_rebaseline.yaml``, unchanged except for the labels below)
with 3 head seeds through ``src.run`` -- which runs the full battery including
the S1.8 duration-aware sets -- and the S2.3 representation probes
(``src.compass.representation``).

Two head protocols:

* ``outer``: fit on the four training folds, score reporting fold ``k``
  (split ``outer_fold_<k>``; registry ``model`` = the encoder id, so the rows
  never pool with the anchor's).
* ``inner``: fit on inner folds != ``j`` of fold ``k``'s pool, score inner fold
  ``j`` (``inner_eval_fold``; split ``outer_fold_<k>_inner<j>``). This is the
  D-048 pilot comparison; fold ``k`` is never read.

Head configs are written to ``configs/own_encoder_heads/`` with ``task:
S4.OWN``. The pretraining runs themselves are launched with
``scripts/jobs/own_encoder_pretrain.sh`` (torchrun), not from this queue; a
queue written here assumes their ``encoder.pt`` exists (features jobs check).

Usage::

    python -m scripts.experiments.own_encoder_queue --encoders own_cpilot_mse_per_lead_b1_f0_s0 \\
        --objective mse_align --beta 1.0 --folds 0 --inner 3 --out scripts/jobs/queues/own_cpilot.jsonl
    # references on the inner protocol only (features already cached):
    python -m scripts.experiments.own_encoder_queue --encoders anchor_good_disco --objective mse_align \\
        --beta 1.0 --folds 0 --inner 3 --no-outer --no-features --no-repr --out ...
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.jobs.make_jobs import COMPLETE_JSON, FEATURES_MARKER, job  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PY = ".venv/bin/python"
BASE_HEAD = REPO / "configs" / "anchor_rebaseline.yaml"
HEAD_DIR = REPO / "configs" / "own_encoder_heads"
QUEUE = "own_encoder"
#: Author rules (2026-10-05/06): bulky, regenerable outputs -- feature caches,
#: run folders, final encoders -- live on scratch behind a symlink at the repo
#: path, created *before* the job writes, so the home volume (quota,
#: ZFS snapshots) does not grow; shared storage only when scratch has less than
#: MIN_SCRATCH_FREE_GB free.
SCRATCH_ROOT = Path("data/scratch")
SHARED_ROOT = Path("data/derived/swissbeatsnet_250hz")
MIN_SCRATCH_FREE_GB = 300.0
_SUBDIR = {"features": ("data/cache/features", "features"), "runs": ("results/runs", "results_runs"),
           "ckpt": ("own_encoder_ckpt", "own_encoder_ckpt"),
           "features_aug": ("data/cache/features_aug", "features_aug"),
           "features_tokens": ("data/cache/features_tokens", "features_tokens")}


def scratch_free_gb() -> float:
    try:
        return shutil.disk_usage(SCRATCH_ROOT).free / 1e9
    except OSError:
        return 0.0


#: ``SBN_BULK_STORE=shared`` sends every new bulky output to shared derived storage whatever scratch holds
#: (coordinator, 2026-10-16: "shared derived only; scratch is full").
BULK_STORE_ENV = "SBN_BULK_STORE"


def bulk_store(kind: str) -> Path:
    """Where a new bulky output of ``kind`` (features | runs | ckpt) goes."""
    on_scratch, on_shared = _SUBDIR[kind]
    if os.environ.get(BULK_STORE_ENV) == "shared":
        return SHARED_ROOT / on_shared
    return SCRATCH_ROOT / on_scratch if scratch_free_gb() >= MIN_SCRATCH_FREE_GB else SHARED_ROOT / on_shared


def link_bulk(link: Path, store: Path) -> Path:
    """Pre-create ``store/<link.name>`` and the symlink ``link`` -> it; returns the real directory.

    An existing symlink is kept wherever it points (its target is re-created if
    missing); an existing real directory is never shadowed and is returned as is.
    """
    if link.is_symlink():
        target = Path(os.path.realpath(link))
        target.mkdir(parents=True, exist_ok=True)
        return target
    if link.exists():
        return link
    target = store / link.name
    target.mkdir(parents=True, exist_ok=True)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    return target


def link_features(encoder_id: str, store: Path | None = None) -> Path:
    """``data/cache/features/<id>`` -> the bulk store (scratch unless nearly full)."""
    return link_bulk(REPO / "data" / "cache" / "features" / encoder_id, store or bulk_store("features"))


def link_features_tokens(encoder_id: str, store: Path | None = None) -> Path:
    """``data/cache/features_tokens/<id>`` -> shared derived storage (S4C H6; regenerable, deleted at the end)."""
    return link_bulk(REPO / "data" / "cache" / "features_tokens" / encoder_id,
                     store or SHARED_ROOT / _SUBDIR["features_tokens"][1])


def link_features_aug(encoder_id: str, store: Path | None = None) -> Path:
    """``data/cache/features_aug/<id>`` -> shared derived storage (S4C H5; coordinator 2026-10-12: shared,
    never the user volume, while scratch is full)."""
    return link_bulk(REPO / "data" / "cache" / "features_aug" / encoder_id,
                     store or SHARED_ROOT / _SUBDIR["features_aug"][1])



def link_run_dir(run_id: str, store: Path | None = None) -> Path:
    """``results/runs/<run_id>`` -> the bulk store, before the run writes anything."""
    return link_bulk(REPO / "results" / "runs" / run_id, store or bulk_store("runs"))


def prepare_pretrain_run(run_id: str) -> str:
    """Storage for a pretraining run (called by scripts/jobs/own_encoder_pretrain.sh).

    A new run folder goes to the bulk store behind ``results/runs/<run_id>``; a
    run folder that already exists on the user volume (started before the
    rule) gets a symlink ``encoder.pt`` -> the bulk store, so the final 456 MB
    encoder is written there. Prints the checkpoint store for the launcher.
    """
    link = REPO / "results" / "runs" / run_id
    if not link.exists() and not link.is_symlink():
        link_run_dir(run_id)
    elif not link.is_symlink():
        enc = link / "encoder.pt"
        if not enc.exists() and not enc.is_symlink():
            target = bulk_store("runs") / run_id / "encoder.pt"
            target.parent.mkdir(parents=True, exist_ok=True)
            enc.symlink_to(target)
    return str(bulk_store("ckpt"))


TASK = "S4.OWN"


def encoder_file(rid: str) -> str:
    return f"results/runs/{rid}/encoder.pt"


def head_config(rid: str, objective: str, beta: float | None, inner: int | None, task: str = TASK,
                variant: str | None = None) -> Path:
    cfg = yaml.safe_load(BASE_HEAD.read_text(encoding="utf-8"))
    tag = "outer" if inner is None else f"inner{inner}"
    cfg.update({"run_name": f"own_{tag}_{rid}", "model": rid, "objective": objective,
                "beta": None if beta is None else float(beta), "task": task})
    if variant is not None:  # S4C_IMPROVE head variants: additive HeadConfig options + split suffix
        opts = dict(HEAD_VARIANTS[variant])
        cfg.update(opts.pop("_config", {}))  # top-level config keys (H6: feature_kind tokens)
        cfg["head"].update(opts)
        cfg["run_name"] = f"own_{tag}_{variant}_{rid}"
        cfg["split_suffix"] = f"c_{variant}"
    if inner is not None:
        cfg["inner_eval_fold"] = int(inner)
    hdr = (f"# S4 own-encoder head fit ({tag}) on the frozen features of {rid} (DECISIONS.md D-048).\n"
           "# The anchor recipe, generated from configs/anchor_rebaseline.yaml by\n"
           "# scripts/experiments/own_encoder_queue.py; regenerate, do not edit.\n")
    HEAD_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{rid}_{tag}" if variant is None else f"{rid}_{tag}_{variant}"
    if task != TASK:  # another programme's copy; never rewrite a config an earlier run was made from
        stem += "_" + task.replace(".", "").lower()
    p = HEAD_DIR / f"{stem}.yaml"
    p.write_text(hdr + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


#: S4C_IMPROVE.md head variants: HeadConfig options, defaults unchanged elsewhere. Wave A (D-073) H1-H3;
#: wave B (amendment B1, D-076) H4, with R6 B3's fixed hyperparameters written out.
HEAD_VARIANTS: dict[str, dict] = {
    "negcode": {"train_sources": ["CODE-15%", "SaMi-Trop"]},   # H1: no PTB-XL (all-negative) records
    "codeonly": {"train_sources": ["CODE-15%"]},                # H2: CODE-15% only (DFR-style)
    "leace": {"erase": "leace_source"},                         # H3: LEACE source erasure per lead
    "tailneg": {"neg_weighting": "tail_kl", "tail_q": 0.95, "tail_mass": 0.5, "trim_q": 0.99,  # H4
                "pos_fraction": 0.10, "crossfit_parts": 4, "warm_start": "base"},
    "aug": {"aug_views": 2},  # H5 (amendment B2): clean or one of two SynthAcq views per training draw
    # H6 (amendment B3): attentive per-lead pooling over the encoder's tokens (src.data.features_tokens)
    "attnpool": {"kind": "attn_pool", "n_queries": 4, "_config": {"feature_kind": "tokens"}},
    # wave C (amendment C1, D-089; R8 §3.3) W1 `nlpw`: D-032's long weighted-BCE head on CLS + mean
    # (configs/improve/head_nl_both_pw.yaml's block, unchanged), the epoch selected on inner fold seed % 4 of the
    # training rows (never the scored inner fold 3; src.run.plan_rows)
    "nlpw": {"kind": "non_linear", "batch_size": 256, "learning_rate": 1.0e-3, "weight_decay": 0.05, "epochs": 15,
             "schedule": "cosine", "warmup_steps": 500, "loss": "bce_pos_weight", "balanced": False,
             "drop_last": True, "dropout": 0.3, "demographics": False, "select_metric": "p2_near_normal",
             "patience": None, "preload": True, "_config": {"feature_kind": "both"}},
    # wave C W4 `agematch`: the anchor recipe, the balanced sampler's negative half matched to the positives'
    # sex x age-band shares on the training rows (src.train.head._age_matched_weights)
    "agematch": {"sampler": "age_matched"},
}
# Compositions with a head-variant wave-A choice (amendments B1.1, B2.1, B3): run only after the read-out picks
# H1 / H2 (H3 for H4 and H5; H6 is not run on H3).
for _base in ("negcode", "codeonly", "leace"):
    for _var in ("tailneg", "aug", "attnpool"):
        if _base == "leace" and _var == "attnpool":
            continue
        _opts = {**HEAD_VARIANTS[_base], **HEAD_VARIANTS[_var]}
        HEAD_VARIANTS[f"{_base}_{_var}"] = _opts


def build(encoders: list[str], objective: str, beta: float | None, folds: list[int], inner: int | None,
          head_seeds: list[int], outer: bool = True, features: bool = True, repr_: bool = True,
          signals: str = "data/cache/signals_250hz.f32", shared: bool = True,
          inner_folds: list[int] | None = None, task: str = TASK, variant: str | None = None) -> list[dict]:
    """``shared`` (default): feature caches and every head / probe run folder are
    pre-linked to the bulk store (:func:`bulk_store`) before the queue runs.
    ``inner_folds``: the outer folds whose pool gets the inner protocol
    (default: every fold in ``folds``; the D-048 comparison needs fold 0 only)."""
    jobs: list[dict] = []
    for rid in encoders:
        feat_id = f"features_{rid}"
        deps: list[str] = []
        if features:
            out_dir = ["--out-dir", str(link_features(rid))] if shared else []
            jobs.append(job(feat_id, [PY, "-m", "src.data.features", "--encoder-id", rid, "--encoder-ckpt",
                                      encoder_file(rid), "--signals", signals, "--device", "cuda:0", *out_dir],
                            gpu_mem_gb=8, cpus=8, done_marker=FEATURES_MARKER.format(encoder_id=rid),
                            done_marker_json=COMPLETE_JSON, queue=QUEUE, kind="features", hours=0.4,
                            tags=[TASK]))
            deps = [feat_id]
        for k in folds:
            with_inner = inner is not None and (inner_folds is None or k in inner_folds)
            protocols = ([None] if outer else []) + ([inner] if with_inner else [])
            for j in protocols:
                hc = head_config(rid, objective, beta, j, task=task, variant=variant)
                hc_rel = str(hc.relative_to(REPO))
                run_name = yaml.safe_load(hc.read_text())["run_name"]
                for hs in head_seeds:
                    hid = f"{run_name}_f{k}_s{hs}"
                    if shared:
                        link_run_dir(hid)
                    jobs.append(job(hid, [PY, "-m", "src.run", "--config", hc_rel, "--seed", str(hs),
                                          "--outer-fold", str(k), "--device", "cuda:0"],
                                    gpu_mem_gb=4, cpus=8, done_marker=f"results/runs/{hid}/run.json",
                                    queue=QUEUE, kind="obj_head", hours=0.3, depends_on=deps,
                                    tags=[TASK, "inner" if j is not None else "outer"]))
            if repr_:
                rep = f"repr_{rid}_f{k}"
                if shared:
                    link_run_dir(f"repr_{rid}_f{k}_s0")
                b = "none" if beta is None else f"{beta:g}"
                jobs.append(job(rep, [PY, "-m", "src.compass.representation", "--encoder-id", rid,
                                      "--outer-fold", str(k), "--seed", "0", "--objective", objective,
                                      "--beta", b, "--device", "cuda:0"],
                                gpu_mem_gb=8, cpus=8, done_marker=f"results/runs/repr_{rid}_f{k}_s0/run.json",
                                queue=QUEUE, kind="representation", hours=0.1, depends_on=deps, tags=[TASK]))
    return jobs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoders", required=True, help="comma-separated encoder ids (pretraining run ids)")
    ap.add_argument("--objective", required=True)
    ap.add_argument("--beta", default="none")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--inner", type=int, default=None, help="inner fold j for the inner protocol")
    ap.add_argument("--inner-folds", default=None, help="outer folds that get the inner protocol (default: all)")
    ap.add_argument("--task", default=TASK, help="registry task tag (default S4.OWN; S4.C for the arm C programme)")
    ap.add_argument("--head-variant", default=None, choices=sorted(HEAD_VARIANTS),
                    help="S4C_IMPROVE head variant (H1 negcode, H2 codeonly, H3 leace)")
    ap.add_argument("--head-seeds", default="0,1,2")
    ap.add_argument("--no-outer", action="store_true")
    ap.add_argument("--no-features", action="store_true")
    ap.add_argument("--no-repr", action="store_true")
    ap.add_argument("--signals", default="data/cache/signals_250hz.f32")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--local-features", action="store_true", help="write features under data/cache (not shared)")
    a = ap.parse_args(argv)
    beta = None if a.beta in ("none", "null", "") else float(a.beta)
    jobs = build([e for e in a.encoders.split(",") if e], a.objective, beta,
                 [int(x) for x in a.folds.split(",")], a.inner, [int(x) for x in a.head_seeds.split(",")],
                 outer=not a.no_outer, features=not a.no_features, repr_=not a.no_repr, signals=a.signals,
                 shared=not a.local_features,
                 inner_folds=None if a.inner_folds is None else [int(x) for x in a.inner_folds.split(",")],
                 task=a.task, variant=a.head_variant)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a" if a.append else "w", encoding="utf-8") as fh:
        for j in jobs:
            fh.write(json.dumps(j, sort_keys=True) + "\n")
    print(f"[own_encoder_queue] {a.out}: {len(jobs)} jobs, ~{sum(j['gpu_hours_est'] for j in jobs):.1f} GPU-h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
