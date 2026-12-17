"""S3.4 -- a supervised 12-lead 1D ResNet trained from scratch, scored through the anchor's battery.

::

    python -m src.baselines.train_cnn --config configs/baselines/resnet1d.yaml --seed 0 --outer-fold 0 --device cuda:0
    python -m src.baselines.train_cnn --config configs/baselines/resnet1d.yaml --seed 0 --dry-run

What it is (PLAN.md S3.4, DECISIONS.md D-026 C, and the scope note of
2026-09-27): a **prior-art comparator**, not a submission candidate. The
Ribeiro et al. (2020) ResNet as used by Jidling et al. (2023) for Chagas
(``src/baselines/resnet1d.py``) is trained on the anchor-preprocessed signal
cache ``data/cache/signals_250hz.f32`` so that it sees the same bits the
anchor sees. It is kept faithful rather than tuned: Adam at 1e-3, BCE, batch
256, learning-rate decay on plateau, and no augmentation beyond an optional
random time shift (``cnn.shift_max_s``, default 0 = none, as the reference).
No demographics.

Fold discipline (identical to :mod:`src.run` and :mod:`src.baselines.run_baseline`)
-----------------------------------------------------------------------------------
* Label policy through :func:`src.run.select_labels` (default ``any_positive``).
* Training pool = labelled rows with ``outer_fold != k`` (``outer_fold >= 0``);
  of it, inner fold ``j = seed % n_inner`` is held out for early stopping and
  the rest is trained on. :func:`src.run.assert_no_leakage` runs on both row
  sets before any batch is drawn. The reporting fold ``k`` is read exactly
  once, after training, to score it.
* Rows whose signal failed to preprocess (the cache's ``.done`` bitmap) are
  dropped from train and validation; none exist in the current cache.
* The cache's ``records_sha256`` is compared with the metadata row order and a
  mismatch refuses the run (the same guard as :func:`src.run.check_records_hash`).

Epochs and early stopping
-------------------------
An epoch is every training positive plus ``neg_per_epoch`` negatives drawn
afresh (``null``: every negative), shuffled. After each epoch the held-out
inner fold is scored and the **selection metric** computed through
:mod:`src.eval.metrics`: by default ``p2_near_normal`` -- the Challenge score
(TPR@5%) on the inner fold's P2 near-normal frame (all negatives plus the
near-normal positives; :func:`src.compass.p2_near_normal.partition`, six-label
definition), the worst-case guard of project rule 6. ``worst_group`` (P5
over the inner fold, as :mod:`src.train.head`) and ``tpr_at_5`` are
available. The best epoch's weights are kept; training stops after
``patience`` epochs without improvement; the learning rate drops by
``plateau_factor`` after ``plateau_patience`` flat epochs (``lr_schedule:
plateau``, Ribeiro's schedule) or follows a cosine (``cosine``).

Scoring and registration
------------------------
Scores are logits. The reporting fold goes through
:func:`src.compass.battery.run_battery` and
:func:`src.run.register_results` with the same eval-block counts as the
anchor. P4 probes the model's penultimate representation (the flattened
last-block output, 2880-d) on a ``p4_max_train`` subsample of the training
pool and on the reporting fold, passed to the battery as ``[N, 1, d]`` (the
lead mean is then the identity), as :mod:`src.baselines.run_baseline` does for
its design matrices. Artefacts in ``results/runs/<run_id>/``: ``cnn.pt``
(``{"state_dict", "arch", "best_epoch", ...}``), ``config.yaml`` (verbatim),
``run.json`` (history per epoch, timings, GPU-seconds), ``preds_*.parquet``
and ``preds_train_pool_f<k>.parquet``.

Determinism: on CPU a seed reproduces the run bit for bit (tested). On CUDA
``cudnn.benchmark`` is on for speed, so repeated runs agree to floating-point
noise, not bitwise.

Config fields beyond :mod:`src.run`'s (``cnn:`` block; defaults in
:data:`CNN_DEFAULTS`)::

    signals: data/cache/signals_250hz.f32
    epochs: 25            # maximum
    patience: 5           # early stopping, epochs without improvement
    batch_size: 256
    lr: 1.0e-3
    weight_decay: 0.0
    lr_schedule: plateau  # plateau | cosine
    plateau_factor: 0.1
    plateau_patience: 2
    min_lr: 1.0e-7
    neg_per_epoch: null   # negatives drawn per epoch; null = all
    pos_weight: null      # BCE pos_weight; null = 1 (plain BCE)
    shift_max_s: 0.0      # random circular-free time shift, zero fill; 0 = off
    select_metric: p2_near_normal   # p2_near_normal | worst_group | tpr_at_5
    val_permutations: 100
    min_positives_per_group: 5
    min_negatives_per_group: 5
    bf16: true            # autocast on CUDA
    num_workers: 6
    eval_batch_size: 1024
    filters: [64, 128, 196, 256, 320]   # reference; tests shrink it
    kernel_size: 17
    dropout: 0.2
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import run as runmod  # noqa: E402
from src.baselines.resnet1d import ResNet1d, n_parameters  # noqa: E402
from src.compass.battery import base_frames, eval_frame, run_battery  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402
from src.eval import report  # noqa: E402

CNN_DEFAULTS: dict[str, Any] = {
    "signals": "data/cache/signals_250hz.f32",
    "epochs": 25,
    "patience": 5,
    "batch_size": 256,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "lr_schedule": "plateau",
    "plateau_factor": 0.1,
    "plateau_patience": 2,
    "min_lr": 1e-7,
    "neg_per_epoch": None,
    "pos_weight": None,
    "shift_max_s": 0.0,
    "select_metric": "p2_near_normal",
    "val_permutations": 100,
    "min_positives_per_group": 5,
    "min_negatives_per_group": 5,
    "bf16": True,
    "num_workers": 6,
    "eval_batch_size": 1024,
    "filters": [64, 128, 196, 256, 320],
    "kernel_size": 17,
    "dropout": 0.2,
    "max_steps_per_epoch": None,   # smoke/pilot only; null = the whole epoch
}
SELECT_METRICS = ("p2_near_normal", "worst_group", "tpr_at_5")
FS = 250


# ---------------------------------------------------------------------------
# Config and rows
# ---------------------------------------------------------------------------


def load_config(path: Path | str) -> tuple[dict[str, Any], str, str]:
    cfg, text, sha = runmod.load_config(path)
    if cfg.get("head"):
        raise ValueError("a CNN baseline config must not carry a 'head' block (src.run.plan_rows would read it)")
    if not str(cfg["model"]).startswith("baseline_"):
        raise ValueError(f"model must be baseline_<name>, got {cfg['model']!r}")
    cnn = dict(CNN_DEFAULTS)
    unknown = set(cfg.get("cnn") or {}) - set(CNN_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown cnn fields {sorted(unknown)}")
    cnn.update(cfg.get("cnn") or {})
    if cnn["select_metric"] not in SELECT_METRICS:
        raise ValueError(f"select_metric must be one of {SELECT_METRICS}")
    if cnn["lr_schedule"] not in ("plateau", "cosine"):
        raise ValueError("lr_schedule must be plateau or cosine")
    cfg["cnn"] = cnn
    cfg.setdefault("task", "S3.4")
    return cfg, text, sha


def plan_cnn_rows(meta: pd.DataFrame, k: int, seed: int, usable: Optional[np.ndarray] = None) -> dict[str, np.ndarray]:
    """``train`` / ``val`` (inner fold ``seed % n_inner``) / ``test`` / ``pool`` positional rows.

    ``usable`` (bool ``[N]``) drops failed cache rows from train/val/pool; the
    reporting fold is left whole (a failed row there would be a data error
    and is refused by :func:`run`). The leakage guard runs on train and val.
    """
    outer = meta["outer_fold"].to_numpy()
    inner = meta["inner_fold"].to_numpy()
    labelled = meta["label"].notna().to_numpy()
    ok = np.ones(len(meta), dtype=bool) if usable is None else np.asarray(usable, dtype=bool)
    j = seed % int(meta.attrs.get("n_inner", 4))
    pool = labelled & (outer != k) & (outer >= 0) & ok
    val = pool & (inner == j)
    train = pool & (inner != j)
    test = labelled & (outer == k)
    runmod.assert_no_leakage(outer[train], k, "training")
    runmod.assert_no_leakage(outer[val], k, "selection")
    return {"train": np.flatnonzero(train), "val": np.flatnonzero(val), "test": np.flatnonzero(test),
            "pool": np.flatnonzero(pool), "inner_fold": np.array([j])}


def cache_usable(signals_path: Path, meta: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """Usable-row mask from the cache sidecars, and the row-order check."""
    from src.data.signals import read_cache_meta, records_sha256
    from src.objectives.data import cache_status

    n, complete, usable = cache_status(signals_path)
    if n != len(meta):
        raise ValueError(f"signal cache has {n} rows, metadata {len(meta)}: row-order contract broken")
    if not complete:
        raise ValueError(f"{signals_path}: cache is incomplete")
    want = read_cache_meta(signals_path).get("records_sha256")
    have = records_sha256([str(r) for r in meta["record"].to_numpy()])
    if want is not None and want != have:
        raise ValueError(f"signal cache was built for record order {want[:12]}..., metadata is {have[:12]}...")
    if want is None:
        print("[cnn] signal cache sidecar carries no records_sha256; row-order check skipped")
    return usable, {"metadata_records_sha256": have, "signals_records_sha256": want, "checked": want is not None}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class _Batches(torch.utils.data.Dataset):
    """Item ``i`` = the whole batch ``i``: ``[b, 2250, 12]`` read with one sorted fancy index."""

    def __init__(self, signals_path: Path, n_rows: int, batches: list[np.ndarray]):
        self.path, self.n_rows, self.batches = Path(signals_path), int(n_rows), batches
        self._mm = None

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, i: int):
        if self._mm is None:
            from src.objectives.data import open_signal_cache
            self._mm = open_signal_cache(self.path, self.n_rows)
        idx = self.batches[i]
        order = np.argsort(idx, kind="stable")
        x = np.empty((len(idx), *self._mm.shape[1:]), dtype=np.float32)
        x[order] = self._mm[idx[order]]
        return torch.from_numpy(x), torch.from_numpy(idx.astype(np.int64))


def _loader(signals_path: Path, n_rows: int, rows: np.ndarray, batch_size: int, num_workers: int):
    batches = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
    ds = _Batches(signals_path, n_rows, batches)
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=int(num_workers),
                                       pin_memory=torch.cuda.is_available(), persistent_workers=False,
                                       prefetch_factor=4 if num_workers else None)


def epoch_rows(train_rows: np.ndarray, y_train: np.ndarray, neg_per_epoch: Optional[int],
               rng: np.random.Generator) -> np.ndarray:
    """Every positive plus ``neg_per_epoch`` negatives (all if ``None``), shuffled."""
    pos = train_rows[y_train == 1]
    neg = train_rows[y_train == 0]
    if neg_per_epoch is not None and int(neg_per_epoch) < len(neg):
        neg = rng.choice(neg, size=int(neg_per_epoch), replace=False)
    rows = np.concatenate([pos, neg])
    return rows[rng.permutation(len(rows))]


def random_shift(x: torch.Tensor, max_shift: int, gen: torch.Generator) -> torch.Tensor:
    """Shift each record ``[b, T, 12]`` by an integer in ``[-max_shift, max_shift]``, zero fill."""
    if max_shift <= 0:
        return x
    b, t, _ = x.shape
    s = torch.randint(-max_shift, max_shift + 1, (b,), generator=gen).to(x.device)
    idx = torch.arange(t, device=x.device)[None, :] - s[:, None]  # out[i, t] = x[i, t - s]
    valid = (idx >= 0) & (idx < t)
    out = torch.gather(x, 1, idx.clamp(0, t - 1)[:, :, None].expand(-1, -1, x.shape[2]))
    return out * valid[:, :, None].to(x.dtype)


# ---------------------------------------------------------------------------
# Model fit
# ---------------------------------------------------------------------------


def build_model(cnn: dict[str, Any]) -> ResNet1d:
    return ResNet1d(filters=cnn["filters"], kernel_size=int(cnn["kernel_size"]), dropout=float(cnn["dropout"]))


def _autocast(device: torch.device, bf16: bool):
    if device.type == "cuda" and bf16:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


@torch.no_grad()
def predict(model: ResNet1d, signals_path: Path, n_rows: int, rows: np.ndarray, device: torch.device,
            cnn: dict[str, Any], embed: bool = False) -> np.ndarray:
    """Logits ``[len(rows)]`` (or embeddings ``[len(rows), emb_dim]``) in ``rows`` order."""
    model.eval()
    out: list[np.ndarray] = []
    for x, _ in _loader(signals_path, n_rows, np.asarray(rows), int(cnn["eval_batch_size"]), int(cnn["num_workers"])):
        x = x.to(device, non_blocking=True)
        with _autocast(device, bool(cnn["bf16"])):
            o = model.embed(x) if embed else model(x)
        out.append(o.float().cpu().numpy())
    if not out:
        return np.zeros((0, model.emb_dim) if embed else (0,), dtype=np.float32)
    return np.concatenate(out)


def val_metric(select_metric: str, y: np.ndarray, s: np.ndarray, val_meta: pd.DataFrame,
               cnn: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Selection score on the inner fold, through :mod:`src.eval.metrics` only."""
    perm = int(cnn["val_permutations"])
    detail: dict[str, Any] = {}
    if select_metric == "p2_near_normal":
        from src.compass.p2_near_normal import partition
        part = partition(val_meta.assign(label=y), "six")
        m = part.eval_near_normal
        detail["n_pos"] = int(part.near_normal_pos.sum())
        if detail["n_pos"] < int(cnn["min_positives_per_group"]):
            return float("nan"), detail
        return float(M.challenge_score(y[m], s[m], num_permutations=perm)), detail
    if select_metric == "tpr_at_5":
        return float(M.challenge_score(y, s, num_permutations=perm)), detail
    if select_metric == "worst_group":
        from src.compass.p5_worst_group import eligible_mask, groups
        g = np.asarray(groups(val_meta))
        keep, counts = eligible_mask(y, g, min_positives=int(cnn["min_positives_per_group"]),
                                     min_negatives=int(cnn["min_negatives_per_group"]))
        if not keep.any():
            return float("nan"), {"n_groups": 0}
        worst, name, per = M.worst_group(y[keep], s[keep], g[keep],
                                         metric=lambda a, b: M.challenge_score(a, b, num_permutations=perm),
                                         min_positives=int(cnn["min_positives_per_group"]))
        return float(worst), {"worst_group": None if name is None else str(name), "n_groups": len(per)}
    raise ValueError(select_metric)


def fit_cnn(signals_path: Path, n_rows: int, meta: pd.DataFrame, rows: dict[str, np.ndarray], cnn: dict[str, Any],
            seed: int, device: torch.device, verbose: bool = True) -> tuple[ResNet1d, dict[str, Any]]:
    """Train on ``rows['train']``, select the epoch on ``rows['val']``; returns the best model and a log."""
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    shift_gen = torch.Generator().manual_seed(seed + 1)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = build_model(cnn).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cnn["lr"]), weight_decay=float(cnn["weight_decay"]))
    epochs = int(cnn["epochs"])
    if cnn["lr_schedule"] == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=float(cnn["plateau_factor"]),
                                                           patience=int(cnn["plateau_patience"]),
                                                           min_lr=float(cnn["min_lr"]))
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=float(cnn["min_lr"]))
    pw = cnn["pos_weight"]
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=None if pw is None else torch.tensor(float(pw), device=device))
    labels = meta["label"].to_numpy()
    y_train = labels[rows["train"]].astype(int)
    y_val = labels[rows["val"]].astype(int)
    val_meta = meta.iloc[rows["val"]].reset_index(drop=True)
    max_shift = int(round(float(cnn["shift_max_s"]) * FS))

    best = (-math.inf, -1)
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, Any]] = []
    stale = 0
    t_train = 0.0
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        er = epoch_rows(rows["train"], y_train, cnn["neg_per_epoch"], np_rng)
        loss_sum, n_seen, n_steps = 0.0, 0, 0
        for x, idx in _loader(signals_path, n_rows, er, int(cnn["batch_size"]), int(cnn["num_workers"])):
            if cnn["max_steps_per_epoch"] is not None and n_steps >= int(cnn["max_steps_per_epoch"]):
                break
            yb = torch.from_numpy(labels[idx.numpy()].astype(np.float32)).to(device, non_blocking=True)
            x = random_shift(x, max_shift, shift_gen).to(device, non_blocking=True)
            with _autocast(device, bool(cnn["bf16"])):
                logit = model(x)
            loss = loss_fn(logit.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(yb)
            n_seen += len(yb)
            n_steps += 1
        t_epoch = time.time() - t0
        t0 = time.time()
        s_val = predict(model, signals_path, n_rows, rows["val"], device, cnn)
        score, detail = val_metric(cnn["select_metric"], y_val, s_val, val_meta, cnn)
        val_auroc = float(M.auroc(y_val, s_val))
        val_tpr = float(M.challenge_score(y_val, s_val, num_permutations=int(cnn["val_permutations"])))
        t_val = time.time() - t0
        t_train += t_epoch + t_val
        lr = float(opt.param_groups[0]["lr"])
        improved = np.isfinite(score) and score > best[0]
        if improved:
            best = (score, epoch)
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            stale = 0
        else:
            stale += 1
        rec = {"epoch": epoch, "train_loss": loss_sum / max(1, n_seen), "n_train_epoch": n_seen, "lr": lr,
               f"val_{cnn['select_metric']}": score, "val_tpr_at_5": val_tpr, "val_auroc": val_auroc,
               "seconds_train": t_epoch, "seconds_val": t_val, "improved": bool(improved), **{f"val_{k}": v for k, v in detail.items()}}
        history.append(rec)
        if verbose:
            print(f"[cnn] epoch {epoch} loss {rec['train_loss']:.4f} lr {lr:.2e} val {cnn['select_metric']}={score:.4f} "
                  f"tpr@5={val_tpr:.4f} auroc={val_auroc:.4f} ({t_epoch:.0f}s + {t_val:.0f}s)", flush=True)
        if cnn["lr_schedule"] == "plateau":
            sched.step(score if np.isfinite(score) else -math.inf)
        else:
            sched.step()
        if stale >= int(cnn["patience"]):
            break
    model.load_state_dict(best_state)
    log = {"best_epoch": best[1], f"best_val_{cnn['select_metric']}": best[0], "select_metric": cnn["select_metric"],
           "n_epochs_run": len(history), "history": history, "seconds_train_loop": t_train,
           "n_parameters": n_parameters(model), "inner_fold": int(rows["inner_fold"][0])}
    return model, log


class _RowEmbeddings:
    """``[N, 1, d]`` view over embeddings computed for a subset of cache rows.

    Only the rows passed at construction exist; indexing any other row raises,
    so the P4 probe cannot silently read zeros.
    """

    def __init__(self, n: int, rows: np.ndarray, emb: np.ndarray):
        self._pos = np.full(n, -1, dtype=np.int64)
        self._pos[np.asarray(rows, dtype=np.int64)] = np.arange(len(rows))
        self._emb = np.asarray(emb, dtype=np.float32)
        self.shape = (int(n), 1, int(self._emb.shape[1]))

    def __getitem__(self, idx):
        p = self._pos[np.asarray(idx, dtype=np.int64)]
        if (p < 0).any():
            raise IndexError("P4 asked for a row whose embedding was not computed")
        return self._emb[p][:, None, :]


def save_cnn(run_dir: Path, model: ResNet1d, log: dict[str, Any], cnn: dict[str, Any]) -> Path:
    path = Path(run_dir) / "cnn.pt"
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arch": model.arch,
                "kind": "resnet1d", "preproc": "anchor_v1", "input": "[B, 2250, 12] float32 (signals_250hz layout)",
                "best_epoch": log["best_epoch"], "select_metric": log["select_metric"]}, path)
    return path


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def run(config_path: Path | str, seed: int, outer_fold: Optional[int] = None, device: str = "cpu",
        dry_run: bool = False, verbose: bool = True, force: bool = False) -> dict[str, Any]:
    t0 = time.time()
    cfg, text, config_sha = load_config(config_path)
    cnn = cfg["cnn"]
    k = int(cfg.get("outer_fold", 0) if outer_fold is None else outer_fold)
    run_id = f"{cfg['run_name']}_f{k}_s{seed}"
    run_dir = runmod._resolve(cfg["results_root"]) / run_id
    registry_path = runmod._resolve(cfg["registry_path"]) if cfg.get("registry_path") else None
    signals_path = runmod._resolve(cnn["signals"])

    meta = runmod.load_world(cfg)
    labelled = runmod.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    usable, records_check = cache_usable(signals_path, meta)
    rows = plan_cnn_rows(meta, k, seed, usable)
    if not usable[rows["test"]].all():
        raise ValueError(f"{int((~usable[rows['test']]).sum())} reporting-fold rows failed to preprocess")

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
        "run_id": run_id, "baseline": "resnet1d", "config_sha": config_sha, "seed": seed, "outer_fold": k,
        "inner_fold_val": int(rows["inner_fold"][0]),
        "n_train": int(len(rows["train"])), "n_val": int(len(rows["val"])), "n_test": int(len(rows["test"])),
        "n_train_pos": int(np.nansum(labels[rows["train"]])), "n_val_pos": int(np.nansum(labels[rows["val"]])),
        "n_test_pos": int(np.nansum(labels[rows["test"]])), "run_dir": str(run_dir), "dry_run": dry_run,
        "records_check": records_check, "supersedes": prior if force else None, "cnn": cnn,
    }
    if verbose:
        print(json.dumps({k_: v for k_, v in summary.items() if k_ != "cnn"}, indent=2))
    if dry_run:
        return summary
    if summary["n_train_pos"] == 0 or summary["n_val_pos"] == 0 or summary["n_test_pos"] == 0:
        raise ValueError("no positives in train, val or test rows; check label policy and splits")

    dev = torch.device(device)
    n_rows = len(meta)
    t_fit = time.time()
    model, log = fit_cnn(signals_path, n_rows, meta, rows, cnn, seed, dev, verbose=verbose)
    t_fit = time.time() - t_fit

    # The reporting fold is read here, once, after every selection decision.
    t_score = time.time()
    scores = predict(model, signals_path, n_rows, rows["test"], dev, cnn)
    scores_by_record = pd.Series(scores.astype(float), index=meta["record"].to_numpy()[rows["test"]])
    train_scores = predict(model, signals_path, n_rows, rows["train"], dev, cnn)

    ev = cfg["eval"]
    n_bootstrap = int(ev.get("n_bootstrap", 1000))
    ci_perm = int(ev.get("ci_permutations", 16))
    point_perm = int(ev.get("point_permutations", 10**4))
    interior_perm = int(ev.get("interior_point_permutations", 10**3))
    n_jobs = int(ev.get("n_jobs", 1))
    metrics = tuple(ev.get("metrics", report.DEFAULT_METRICS))
    p4_max = int(ev.get("p4_max_train", 20000))
    if ev.get("battery", True):
        # P4 on the penultimate representation: a p4_max_train subsample of the pool
        # (the probe would subsample to this size itself) plus the reporting fold.
        rng = np.random.default_rng(seed)
        pool = rows["pool"]
        p4_train = np.sort(rng.choice(pool, size=p4_max, replace=False)) if len(pool) > p4_max else pool
        emb_rows = np.concatenate([p4_train, rows["test"]])
        emb = predict(model, signals_path, n_rows, emb_rows, dev, cnn, embed=True)
        feats = _RowEmbeddings(n_rows, emb_rows, emb)
        p4_mask = np.zeros(n_rows, dtype=bool)
        p4_mask[p4_train] = True
        results = run_battery(run_dir, meta, scores_by_record, feats, p4_mask, seed=seed,
                              n_bootstrap=n_bootstrap, ci_permutations=ci_perm,
                              point_permutations=interior_perm, n_jobs=n_jobs,
                              p3_replicates=int(ev.get("p3_replicates", 5)),
                              p3_prevalence=float(ev.get("p3_prevalence", 0.02)),
                              p4_max_train=p4_max,
                              train_scores_by_record=pd.Series(   # S1.8 DA_* offset (never fold k)
                                  np.asarray(train_scores, dtype=float),
                                  index=meta["record"].to_numpy()[rows["train"]]))
    else:
        results = base_frames(eval_frame(meta, scores_by_record))
    t_score = time.time() - t_score

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(text, encoding="utf-8")
    save_cnn(run_dir, model, log, cnn)
    report.write_predictions(run_dir, f"train_pool_f{k}", runmod._pred_frame(meta, rows["train"], train_scores))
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
    gpu_seconds = (t_fit + t_score) if dev.type == "cuda" else 0.0
    summary.update(git_sha=git, timestamp=R.utc_now(), seconds_total=time.time() - t0, seconds_fit=t_fit,
                   seconds_score=t_score, gpu_seconds=gpu_seconds, device=str(dev), fit_log=log,
                   n_registry_rows=len(written), eval_sets=sorted({r["eval_set"] for r in written}),
                   model_file="cnn.pt", train_preds=f"preds_train_pool_f{k}.parquet")
    report.write_run_json(run_dir, summary)
    if verbose:
        print(f"[cnn] {run_id}: best epoch {log['best_epoch']} ({log['select_metric']}="
              f"{log['best_val_' + log['select_metric']]:.4f}); {len(written)} registry rows, "
              f"{summary['seconds_total']:.0f}s")
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outer-fold", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="supersede an existing run_id (its old registry rows stay; new rows are noted)")
    a = ap.parse_args(argv)
    run(a.config, a.seed, a.outer_fold, a.device, a.dry_run, verbose=not a.quiet, force=a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["CNN_DEFAULTS", "SELECT_METRICS", "cache_usable", "epoch_rows", "fit_cnn", "load_config", "main",
           "plan_cnn_rows", "predict", "random_shift", "run", "save_cnn", "val_metric"]
