"""S3.10 -- the Jidling et al. (2023) reference implementation under our splits and metric module.

::

    python -m src.baselines.train_jidling --config configs/baselines/jidling_ref.yaml --seed 0 --outer-fold 0 --device cuda:0
    python -m src.baselines.train_jidling --config configs/baselines/jidling_ref.yaml --seed 0 --dry-run

What it is (PLAN.md S3.10): ``carji475/ecg-chagas`` run as an *external*
supervised reference. Unlike S3.4 (:mod:`src.baselines.train_cnn`, our
re-implementation on the anchor's 250 Hz cache), the network here is the
reference's own ``resnet.py`` imported from the pinned clone
(``jidling.reference_repo`` at ``jidling.reference_commit``; a different HEAD
refuses the run), fed the reference's native input
(:mod:`src.data.signals_jidling`: 400 Hz, 4096 samples, mV, zero-padded) and
trained with the reference's own recipe as its ``run_code.py`` invokes
``train.py`` for the paper: ``BCEWithLogitsLoss`` (no ``pos_weight``), Adam
``lr=1e-3, weight_decay=1e-3``, batch 32 of which half is SaMi-Trop
(``batch_ratio=0.5``), dropout 0.5, kernel 17, filters
``[64, 128, 196, 256, 320]`` over lengths ``[4096, 1024, 256, 64, 16]``,
``ReduceLROnPlateau(patience=10, factor=0.1, min_lr=1e-8)`` stepped on the
validation loss, at most 200 epochs, stop as soon as the learning rate falls
below ``1e-7``. No pretrained weights are loaded (their Zenodo model was
trained on CODE and overlaps our folds).

Only data loading is adapted (every deviation is listed in
``docs/journal/S3_10_JIDLING_NOTES.md``):

* **Streams.** Reference stream 1 is SaMi-Trop, stream 2 is CODE. Here stream
  1 is the training rows with ``source == 'SaMi-Trop'`` and stream 2 every
  other training row (CODE-15% *and* PTB-XL, which the reference never had).
  An epoch is one pass over stream 1 in batches of ``round(32 * 0.5) = 16``;
  each is concatenated with the next 16 rows of stream 2, which cycles across
  epochs (``cont_from_start=True``). The reference reads both HDF5 files in
  file order without shuffling; here each stream's order is one seeded
  permutation fixed for the whole run (the stand-in for "file order").
* **Validation = the inner fold, never the reporting fold.** The reference
  holds out the first 30% of SaMi-Trop plus twice as many CODE records. Here
  the held-out rows are inner fold ``seed % n_inner`` of the training pool
  (:func:`src.baselines.train_cnn.plan_cnn_rows`, leakage-guarded). The
  **loss** that drives the scheduler and the stop rule is computed on a
  reference-shaped subset of it: every inner-fold SaMi-Trop row plus
  ``val_ratio`` (2) times as many other inner-fold rows (a seeded draw).
* **Checkpoint selection** follows project rule 6, not the reference's
  minimum validation loss: the epoch kept is the one with the best P2
  near-normal TPR@5% on the *whole* inner fold
  (:func:`src.baselines.train_cnn.val_metric`, the S3.4 rule). The epoch the
  reference rule would have kept is logged (``best_epoch_val_loss``).

Scoring, the battery (P2-P5, L2_*, DA_* via training-pool scores), the
bootstrap and the registry road are :mod:`src.baselines.train_cnn`'s: the
reporting fold is scored once after training, P4 probes the flattened last
block (``320 * 16 = 5120``-d). Scores are logits.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import subprocess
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
from src.baselines.train_cnn import _RowEmbeddings, plan_cnn_rows, val_metric  # noqa: E402
from src.compass.battery import base_frames, eval_frame, run_battery  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402
from src.eval import report  # noqa: E402

REFERENCE_URL = "https://github.com/carji475/ecg-chagas"
JIDLING_DEFAULTS: dict[str, Any] = {
    "signals": "data/cache/signals_400hz_4096.f32",
    "reference_repo": "data/external/ecg-chagas",
    "reference_commit": "26c468b8b86d4658adcf28399ba5d376490681ca",
    # run_code.py -> train.py, as used for the paper
    "epochs": 200,
    "batch_size": 32,
    "batch_ratio": 0.5,
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "lr_patience": 10,
    "lr_factor": 0.1,
    "min_lr": 1e-7,
    "dropout_rate": 0.5,
    "kernel_size": 17,
    "net_filter_size": [64, 128, 196, 256, 320],
    "net_seq_length": [4096, 1024, 256, 64, 16],
    # adaptation (docs/journal/S3_10_JIDLING_NOTES.md)
    "stream1_source": "SaMi-Trop",
    "val_ratio": 2.0,
    "select_metric": "p2_near_normal",
    "val_permutations": 100,
    "min_positives_per_group": 5,
    "min_negatives_per_group": 5,
    "num_workers": 4,
    "eval_batch_size": 512,
    "max_steps_per_epoch": None,   # smoke only
}


# ---------------------------------------------------------------------------
# Config and the reference model
# ---------------------------------------------------------------------------


def load_config(path: Path | str) -> tuple[dict[str, Any], str, str]:
    cfg, text, sha = runmod.load_config(path)
    if cfg.get("head"):
        raise ValueError("a baseline config must not carry a 'head' block (src.run.plan_rows would read it)")
    if not str(cfg["model"]).startswith("baseline_"):
        raise ValueError(f"model must be baseline_<name>, got {cfg['model']!r}")
    j = dict(JIDLING_DEFAULTS)
    unknown = set(cfg.get("jidling") or {}) - set(JIDLING_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown jidling fields {sorted(unknown)}")
    j.update(cfg.get("jidling") or {})
    if j["select_metric"] not in ("p2_near_normal", "worst_group", "tpr_at_5"):
        raise ValueError("select_metric must be p2_near_normal | worst_group | tpr_at_5")
    if len(j["net_filter_size"]) != len(j["net_seq_length"]):
        raise ValueError("net_filter_size and net_seq_length must have the same length")
    cfg["jidling"] = j
    cfg.setdefault("task", "S3.10")
    return cfg, text, sha


def reference_commit(repo: Path) -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_reference_resnet(repo: Path | str, commit: Optional[str] = None):
    """The reference's ``resnet.ResNet1d`` class, imported from the clone; refuses another commit."""
    repo = runmod._resolve(repo)
    f = repo / "resnet.py"
    if not f.is_file():
        raise FileNotFoundError(f"{f} missing: git clone {REFERENCE_URL} {repo}")
    if commit:
        have = reference_commit(repo)
        if have is not None and have != commit:
            raise RuntimeError(f"{repo} is at {have}, config pins {commit}")
    spec = importlib.util.spec_from_file_location("jidling_reference_resnet", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ResNet1d


class ReferenceNet(nn.Module):
    """The reference ``ResNet1d`` behind our cache layout: ``[B, T, 12]`` in, ``[B]`` logits out."""

    def __init__(self, j: dict[str, Any], n_leads: int = 12):
        super().__init__()
        cls = load_reference_resnet(j["reference_repo"], j.get("reference_commit"))
        self.arch = {k: j[k] for k in ("net_filter_size", "net_seq_length", "kernel_size", "dropout_rate")}
        self.net = cls(input_dim=(n_leads, int(j["net_seq_length"][0])),
                       blocks_dim=list(zip(j["net_filter_size"], j["net_seq_length"])), n_classes=1,
                       kernel_size=int(j["kernel_size"]), dropout_rate=float(j["dropout_rate"]))
        self.emb_dim = int(j["net_filter_size"][-1]) * int(j["net_seq_length"][-1])

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """The reference forward up to (not including) ``lin``: the flattened last block."""
        n = self.net
        x = n.bn1(n.conv1(x.transpose(1, 2)))
        y = x
        for blk in n.res_blocks:
            x, y = blk(x, y)
        return x.reshape(x.size(0), -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.transpose(1, 2)).squeeze(-1)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def open_cache(path: Path | str) -> np.memmap:
    from src.data.signals import read_cache_meta

    return np.memmap(path, dtype=np.float32, mode="r", shape=tuple(read_cache_meta(path)["shape"]))


def cache_usable(signals_path: Path, meta: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """Usable-row mask and the row-order check (as :func:`src.baselines.train_cnn.cache_usable`)."""
    from src.data.signals import read_cache_meta, records_sha256

    side = read_cache_meta(signals_path)
    n, complete, usable = _status(signals_path)
    if n != len(meta):
        raise ValueError(f"signal cache has {n} rows, metadata {len(meta)}: row-order contract broken")
    if not complete:
        raise ValueError(f"{signals_path}: cache is incomplete")
    want = side.get("records_sha256")
    have = records_sha256([str(r) for r in meta["record"].to_numpy()])
    if want != have:
        raise ValueError(f"signal cache was built for record order {str(want)[:12]}..., metadata is {have[:12]}...")
    return usable, {"metadata_records_sha256": have, "signals_records_sha256": want, "checked": True,
                    "preproc": side.get("preproc"), "shape": side["shape"]}


def _status(path: Path) -> tuple[int, bool, np.ndarray]:
    from src.data.signals import open_done_bitmap, read_cache_meta

    side = read_cache_meta(path)
    n = int(side["shape"][0])
    if Path(path).stat().st_size != n * int(np.prod(side["shape"][1:])) * 4:
        raise ValueError(f"{path}: byte length does not match sidecar shape {side['shape']}")
    try:
        usable = np.asarray(open_done_bitmap(path, n, mode="r")) == 1
    except FileNotFoundError:
        usable = np.ones(n, dtype=bool)
        usable[np.asarray(side.get("failed_rows", []), dtype=np.int64)] = False
    return n, bool(side.get("complete", False)), usable


class _Batches(torch.utils.data.Dataset):
    """Item ``i`` = batch ``i`` read with one sorted fancy index from the memmap."""

    def __init__(self, path: Path, batches: list[np.ndarray]):
        self.path, self.batches, self._mm = Path(path), batches, None

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, i: int):
        if self._mm is None:
            self._mm = open_cache(self.path)
        idx = self.batches[i]
        order = np.argsort(idx, kind="stable")
        x = np.empty((len(idx), *self._mm.shape[1:]), dtype=np.float32)
        x[order] = self._mm[idx[order]]
        return torch.from_numpy(x), torch.from_numpy(idx.astype(np.int64))


def _loader(path: Path, batches: list[np.ndarray], num_workers: int):
    return torch.utils.data.DataLoader(_Batches(path, batches), batch_size=None, shuffle=False,
                                       num_workers=int(num_workers), pin_memory=torch.cuda.is_available(),
                                       prefetch_factor=4 if num_workers else None)


def split_streams(train_rows: np.ndarray, source: np.ndarray, stream1_source: str,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``(stream1, stream2)``: training rows of ``stream1_source`` / all others, each one fixed seeded order."""
    s1 = train_rows[source[train_rows] == stream1_source]
    s2 = train_rows[source[train_rows] != stream1_source]
    return s1[rng.permutation(len(s1))], s2[rng.permutation(len(s2))]


class Stream2:
    """The reference's ``ECGDataloaderH5(..., cont_from_start=True)``: yields the next ``b`` rows, wrapping."""

    def __init__(self, rows: np.ndarray):
        if len(rows) == 0:
            raise ValueError("stream 2 is empty")
        self.rows, self.pos = np.asarray(rows), 0

    def take(self, b: int) -> np.ndarray:
        # The reference yields min(b, remaining) and restarts on the next call; mirror that exactly.
        if self.pos == len(self.rows):
            self.pos = 0
        end = min(self.pos + b, len(self.rows))
        out = self.rows[self.pos:end]
        self.pos = end
        return out


def epoch_batches(stream1: np.ndarray, s2: Stream2, batch_size: int, batch_ratio: float) -> list[np.ndarray]:
    """One epoch: a pass over ``stream1`` in chunks of ``round(bs * ratio)``, each + the next ``bs - that`` of stream 2."""
    b1 = int(round(batch_size * batch_ratio))
    b2 = int(batch_size) - b1
    out = []
    for i in range(0, len(stream1), b1):
        out.append(np.concatenate([stream1[i:i + b1], s2.take(b2)]))
    return out


def loss_subset(val_rows: np.ndarray, source: np.ndarray, stream1_source: str, ratio: float,
                rng: np.random.Generator) -> np.ndarray:
    """Positions (into ``val_rows``) of the reference-shaped loss set: all stream-1 rows + ``ratio`` x as many others."""
    is1 = source[val_rows] == stream1_source
    pos1 = np.flatnonzero(is1)
    pos2 = np.flatnonzero(~is1)
    k = min(len(pos2), int(round(ratio * len(pos1)))) if len(pos1) else len(pos2)
    pick2 = rng.choice(pos2, size=k, replace=False) if k < len(pos2) else pos2
    return np.sort(np.concatenate([pos1, pick2]))


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict(model: ReferenceNet, path: Path, rows: np.ndarray, device: torch.device, j: dict[str, Any],
            embed: bool = False) -> np.ndarray:
    model.eval()
    rows = np.asarray(rows)
    bs = int(j["eval_batch_size"])
    out = []
    for x, _ in _loader(path, [rows[i:i + bs] for i in range(0, len(rows), bs)], int(j["num_workers"])):
        x = x.to(device, non_blocking=True)
        out.append((model.embed(x) if embed else model(x)).float().cpu().numpy())
    if not out:
        return np.zeros((0, model.emb_dim) if embed else (0,), dtype=np.float32)
    return np.concatenate(out)


def bce(y: np.ndarray, logit: np.ndarray) -> float:
    t = torch.as_tensor(np.asarray(logit, dtype=np.float64))
    return float(nn.functional.binary_cross_entropy_with_logits(t, torch.as_tensor(np.asarray(y, dtype=np.float64))))


def fit(path: Path, meta: pd.DataFrame, rows: dict[str, np.ndarray], j: dict[str, Any], seed: int,
        device: torch.device, verbose: bool = True) -> tuple[ReferenceNet, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = ReferenceNet(j).to(device)
    # train.py: loss, optimiser and scheduler verbatim
    loss_function = nn.BCEWithLogitsLoss(pos_weight=None, reduction="mean")
    optimiser = torch.optim.Adam(model.parameters(), lr=float(j["lr"]), weight_decay=float(j["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, patience=int(j["lr_patience"]),
                                                           min_lr=float(j["lr_factor"]) * float(j["min_lr"]),
                                                           factor=float(j["lr_factor"]))
    labels = meta["label"].to_numpy()
    source = meta["source"].to_numpy()
    s1, s2rows = split_streams(rows["train"], source, j["stream1_source"], rng)
    if len(s1) == 0:
        raise ValueError(f"no {j['stream1_source']} rows in the training set")
    s2 = Stream2(s2rows)
    y_val = labels[rows["val"]].astype(int)
    val_meta = meta.iloc[rows["val"]].reset_index(drop=True)
    lsub = loss_subset(rows["val"], source, j["stream1_source"], float(j["val_ratio"]), rng)

    best, best_state = (-math.inf, -1), copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    best_loss = (math.inf, -1)
    history: list[dict[str, Any]] = []
    t_loop = 0.0
    stop_reason = "max_epochs"
    for ep in range(int(j["epochs"])):
        t0 = time.time()
        model.train()
        batches = epoch_batches(s1, s2, int(j["batch_size"]), float(j["batch_ratio"]))
        if j["max_steps_per_epoch"] is not None:
            batches = batches[:int(j["max_steps_per_epoch"])]
        total, nb = 0.0, 0
        for x, idx in _loader(path, batches, int(j["num_workers"])):
            yb = torch.from_numpy(labels[idx.numpy()].astype(np.float32)).unsqueeze(1).to(device, non_blocking=True)
            x = x.to(device, non_blocking=True)
            model.zero_grad()
            out = model.net(x.transpose(1, 2))
            loss = loss_function(out, yb)
            loss.backward()
            optimiser.step()
            total += float(loss.detach())
            nb += 1
        t_train = time.time() - t0
        t0 = time.time()
        s_val = predict(model, path, rows["val"], device, j)
        valid_loss = bce(y_val[lsub], s_val[lsub])
        score, detail = val_metric(j["select_metric"], y_val, s_val, val_meta, j)
        val_auroc = float(M.auroc(y_val, s_val))
        t_val = time.time() - t0
        t_loop += t_train + t_val
        lr = float(optimiser.param_groups[0]["lr"])
        improved = bool(np.isfinite(score) and score > best[0])
        if improved:
            best = (float(score), ep)
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if valid_loss < best_loss[0]:
            best_loss = (valid_loss, ep)
        history.append({"epoch": ep, "train_loss": total / max(nb, 1), "n_steps": nb, "valid_loss": valid_loss,
                        "lr": lr, f"val_{j['select_metric']}": score, "val_auroc": val_auroc,
                        "improved": improved, "seconds_train": t_train, "seconds_val": t_val,
                        **{f"val_{k}": v for k, v in detail.items()}})
        if verbose:
            print(f"[jidling] ep {ep} train {total / max(nb, 1):.4f} valid_loss {valid_loss:.4f} lr {lr:.1e} "
                  f"{j['select_metric']} {score:.4f} auroc {val_auroc:.4f} ({t_train:.0f}s+{t_val:.0f}s)", flush=True)
        # train.py: interrupt once the learning rate is below min_lr, before stepping the scheduler
        if lr < float(j["min_lr"]):
            stop_reason = "lr_below_min_lr"
            break
        scheduler.step(valid_loss)
    model.load_state_dict(best_state)
    log = {"best_epoch": best[1], f"best_val_{j['select_metric']}": best[0], "select_metric": j["select_metric"],
           "best_epoch_val_loss": best_loss[1], "best_val_loss": best_loss[0], "stop_reason": stop_reason,
           "n_epochs_run": len(history), "history": history, "seconds_train_loop": t_loop,
           "n_parameters": int(sum(p.numel() for p in model.parameters())),
           "n_stream1": int(len(s1)), "n_stream2": int(len(s2rows)), "n_val_loss_subset": int(len(lsub)),
           "inner_fold": int(rows["inner_fold"][0])}
    return model, log


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def run(config_path: Path | str, seed: int, outer_fold: Optional[int] = None, device: str = "cpu",
        dry_run: bool = False, verbose: bool = True, force: bool = False) -> dict[str, Any]:
    t00 = time.time()
    cfg, text, config_sha = load_config(config_path)
    j = cfg["jidling"]
    k = int(cfg.get("outer_fold", 0) if outer_fold is None else outer_fold)
    run_id = f"{cfg['run_name']}_f{k}_s{seed}"
    run_dir = runmod._resolve(cfg["results_root"]) / run_id
    registry_path = runmod._resolve(cfg["registry_path"]) if cfg.get("registry_path") else None
    path = runmod._resolve(j["signals"])

    meta = runmod.load_world(cfg)
    labelled = runmod.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    usable, records_check = cache_usable(path, meta)
    rows = plan_cnn_rows(meta, k, seed, usable)
    if not usable[rows["test"]].all():
        raise ValueError(f"{int((~usable[rows['test']]).sum())} reporting-fold rows failed to preprocess")

    prior = runmod.existing_run(run_dir, run_id, registry_path)
    supersede_note = None
    if prior is not None and not dry_run:
        if not force:
            raise runmod.ExistingRunError(f"{run_id} already exists (first registered {prior}); "
                                          "the registry is append-only. Re-run with --force to supersede it.")
        supersede_note = f"supersedes {run_id} registered {prior}"

    labels = meta["label"].to_numpy()
    repo = runmod._resolve(j["reference_repo"])
    summary: dict[str, Any] = {
        "run_id": run_id, "baseline": "jidling_ref", "config_sha": config_sha, "seed": seed, "outer_fold": k,
        "inner_fold_val": int(rows["inner_fold"][0]), "reference_url": REFERENCE_URL,
        "reference_commit": reference_commit(repo), "n_train": int(len(rows["train"])),
        "n_val": int(len(rows["val"])), "n_test": int(len(rows["test"])),
        "n_train_pos": int(np.nansum(labels[rows["train"]])), "n_val_pos": int(np.nansum(labels[rows["val"]])),
        "n_test_pos": int(np.nansum(labels[rows["test"]])), "run_dir": str(run_dir), "dry_run": dry_run,
        "records_check": records_check, "supersedes": prior if force else None, "jidling": j,
    }
    if verbose:
        print(json.dumps({a: b for a, b in summary.items() if a != "jidling"}, indent=2))
    if dry_run:
        return summary
    if summary["n_train_pos"] == 0 or summary["n_val_pos"] == 0 or summary["n_test_pos"] == 0:
        raise ValueError("no positives in train, val or test rows; check label policy and splits")

    dev = torch.device(device)
    t_fit = time.time()
    model, log = fit(path, meta, rows, j, seed, dev, verbose=verbose)
    t_fit = time.time() - t_fit

    # The reporting fold is read here, once, after every selection decision.
    t_score = time.time()
    scores = predict(model, path, rows["test"], dev, j)
    scores_by_record = pd.Series(scores.astype(float), index=meta["record"].to_numpy()[rows["test"]])
    train_scores = predict(model, path, rows["train"], dev, j)
    ev = cfg["eval"]
    n_bootstrap = int(ev.get("n_bootstrap", 1000))
    ci_perm = int(ev.get("ci_permutations", 16))
    point_perm = int(ev.get("point_permutations", 10**4))
    interior_perm = int(ev.get("interior_point_permutations", 10**3))
    n_jobs = int(ev.get("n_jobs", 1))
    metrics = tuple(ev.get("metrics", report.DEFAULT_METRICS))
    p4_max = int(ev.get("p4_max_train", 20000))
    if ev.get("battery", True):
        rng = np.random.default_rng(seed)
        pool = rows["pool"]
        p4_train = np.sort(rng.choice(pool, size=p4_max, replace=False)) if len(pool) > p4_max else pool
        emb_rows = np.concatenate([p4_train, rows["test"]])
        feats = _RowEmbeddings(len(meta), emb_rows, predict(model, path, emb_rows, dev, j, embed=True))
        p4_mask = np.zeros(len(meta), dtype=bool)
        p4_mask[p4_train] = True
        results = run_battery(run_dir, meta, scores_by_record, feats, p4_mask, seed=seed, n_bootstrap=n_bootstrap,
                              ci_permutations=ci_perm, point_permutations=interior_perm, n_jobs=n_jobs,
                              p3_replicates=int(ev.get("p3_replicates", 5)),
                              p3_prevalence=float(ev.get("p3_prevalence", 0.02)), p4_max_train=p4_max,
                              train_scores_by_record=pd.Series(np.asarray(train_scores, dtype=float),
                                                               index=meta["record"].to_numpy()[rows["train"]]))
    else:
        results = base_frames(eval_frame(meta, scores_by_record))
    t_score = time.time() - t_score

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(text, encoding="utf-8")
    torch.save({"state_dict": {a: b.detach().cpu() for a, b in model.net.state_dict().items()}, "arch": model.arch,
                "kind": "jidling_reference_resnet1d", "reference_url": REFERENCE_URL,
                "reference_commit": summary["reference_commit"], "preproc": records_check.get("preproc"),
                "input": "[B, 12, 4096] float32 mV at 400 Hz (state_dict is the reference ResNet1d's own)",
                "best_epoch": log["best_epoch"], "select_metric": log["select_metric"]}, run_dir / "model.pth")
    report.write_predictions(run_dir, f"train_pool_f{k}", runmod._pred_frame(meta, rows["train"], train_scores))
    common = dict(model=str(cfg["model"]), objective=str(cfg["objective"]), beta=None, split=f"outer_fold_{k}",
                  seed=seed, config_sha=config_sha, provisional=bool(cfg["provisional"]))
    git = R.git_sha()
    run_notes = " ".join(x for x in [supersede_note, f"task={cfg['task']}", f"policy={cfg['label_policy']}"] if x)
    written = runmod.register_results(run_id, run_dir, results, common, metrics=metrics, n_bootstrap=n_bootstrap,
                                      ci_permutations=ci_perm, point_permutations=point_perm,
                                      interior_point_permutations=interior_perm, n_jobs=n_jobs,
                                      registry_path=registry_path, git_sha=git, notes=run_notes)
    summary.update(git_sha=git, timestamp=R.utc_now(), seconds_total=time.time() - t00, seconds_fit=t_fit,
                   seconds_score=t_score, gpu_seconds=(t_fit + t_score) if dev.type == "cuda" else 0.0,
                   device=str(dev), fit_log=log, n_registry_rows=len(written),
                   eval_sets=sorted({r["eval_set"] for r in written}), model_file="model.pth",
                   train_preds=f"preds_train_pool_f{k}.parquet")
    report.write_run_json(run_dir, summary)
    if verbose:
        print(f"[jidling] {run_id}: best epoch {log['best_epoch']} (val-loss rule: {log['best_epoch_val_loss']}); "
              f"{len(written)} registry rows, {summary['seconds_total']:.0f}s")
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outer-fold", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    run(a.config, a.seed, a.outer_fold, a.device, a.dry_run, verbose=not a.quiet, force=a.force)
    return 0


__all__ = ["JIDLING_DEFAULTS", "ReferenceNet", "Stream2", "epoch_batches", "fit", "load_config",
           "load_reference_resnet", "loss_subset", "main", "predict", "run", "split_streams"]

if __name__ == "__main__":
    sys.exit(main())
