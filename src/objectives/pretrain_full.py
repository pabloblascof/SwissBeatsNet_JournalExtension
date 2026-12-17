"""Full-length pretraining for the S4 own-encoder programme (DECISIONS.md D-048).

A sibling of :mod:`src.objectives.pretrain` for the runs that train an encoder
from random initialisation rather than continuing ``good_disco`` for ten
epochs. It reuses that module's configuration, objective step, schedules,
row guards and diagnostics unchanged -- only the loop around them differs:

* **Multi-GPU.** ``torchrun --nproc_per_node G -m src.objectives.pretrain_full``
  runs DistributedDataParallel; a plain ``python -m`` call is one process.
  ``batch_size`` is the *global* number of records per optimiser step (the
  scientific quantity, hashed into ``config_sha``); ``micro_batch`` (runtime)
  is the per-GPU forward size, and gradient accumulation makes up the rest,
  so the same config trains the same recipe on 1, 2 or 8 GPUs. The learning
  rate is ``base_lr * batch_size / 256`` as in the anchor.
* **Data sources.** ``data_source: signal_cache`` -- our three corpora, every
  row with ``outer_fold != k`` (:func:`src.objectives.data.pretrain_row_indices`,
  the reporting fold is asserted absent), optionally minus inner fold
  ``val_inner_fold`` of that pool, which is then the validation set (never a
  pretraining record). ``data_source: external`` -- a cache built from a
  corpus with no overlap with ours (MIMIC-IV-ECG, D-048), every usable row,
  minus ``val_fraction`` of its groups (``val_group_column`` of the cache's
  metadata parquet, e.g. ``subject_id``) held out for validation.
* **Long schedules.** Warm-up + cosine from :func:`src.objectives.pretrain.lr_factor`
  and the beta schedule of :func:`make_beta_schedule` (the anchor's sigmoid,
  mapped onto ``[warmup_epochs, epochs]``), evaluated per optimiser step.
* **Checkpoints and resume.** Every ``checkpoint_every`` epochs (and at the
  end) rank 0 writes ``ckpt/last.pt`` (encoder + decoder + auxiliary modules +
  optimiser + epoch, atomically) and ``ckpt/encoder_e<EEEE>.pt`` in the
  :func:`src.objectives.model.save_encoder` format, which the feature cache
  (``src.data.features --encoder-ckpt``), the head runner and the container
  (``src.container.journal_model.load_encoder_file``) read. ``--resume``
  restarts from ``ckpt/last.pt`` at the next epoch boundary, with any number
  of GPUs (the epoch's record order is a seeded permutation; masks are not
  bit-reproduced across a resume).
* **Validation.** At every checkpoint the masked-patch reconstruction loss
  (mask ``mask_ratio``, fixed masks) and the anchor's MSE alignment term are
  computed on ``val_records`` held-out records and appended to
  ``val_log.jsonl``. These are in-run readings, not registry metrics.

Outputs under ``results/runs/<run_id>/``: ``encoder.pt`` (final), ``aux.pt``,
``config.yaml``, ``run.json``, ``train_log.jsonl``, ``val_log.jsonl``,
``diagnostics.json`` (representation probes at init and end, on validation
records), ``ckpt/``.

CLI::

    torchrun --standalone --nproc_per_node 2 -m src.objectives.pretrain_full \\
        --config configs/own_encoder/c_mse.yaml --seed 0 --outer-fold 0 [--resume]
    python -m src.objectives.pretrain_full --config ... --max-steps 20   # smoke, one GPU
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler

from src.objectives import data as D
from src.objectives import pretrain as P
from src.objectives.losses import alignment_loss
from src.objectives.masking import anchor_masked_forward
from src.objectives.model import build_encoder, mean_token_embeddings, save_encoder

#: Validation rows are drawn with this seed whatever the run seed, so every
#: arm and seed of one data source is validated on the same records.
VAL_SEED = 20261001

CKPT_DIR = "ckpt"


# --------------------------------------------------------------------------
# Distributed plumbing
# --------------------------------------------------------------------------


def dist_info() -> tuple[int, int, int]:
    """``(rank, world_size, local_rank)`` from the torchrun environment (1 process otherwise)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ.get("LOCAL_RANK", 0))
    return 0, 1, 0


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def barrier() -> None:
    if is_dist():
        dist.barrier()


def all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    if is_dist():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------


def load_inner_folds(metadata_path: Path | str) -> np.ndarray:
    import pandas as pd

    return pd.read_parquet(metadata_path, columns=["inner_fold"])["inner_fold"].to_numpy(dtype=np.int64)


def check_folds_against_splits(metadata_path: Path | str, splits_path: Path | str | None = None) -> None:
    """The parquet's ``outer_fold``/``inner_fold`` must be the frozen split's
    (patient-level, rule 3). Raises on any disagreement."""
    import pandas as pd

    splits_path = P.FROZEN_SPLITS if splits_path is None else splits_path

    df = pd.read_parquet(metadata_path, columns=["patient_key", "outer_fold", "inner_fold"])
    sp = json.loads(Path(splits_path).read_text())
    for col, key in (("outer_fold", "outer"), ("inner_fold", "inner")):
        ref = df["patient_key"].map(sp[key]).fillna(D.UNASSIGNED_FOLD).astype(np.int64).to_numpy()
        n_bad = int((ref != df[col].to_numpy(dtype=np.int64)).sum())
        if n_bad:
            raise ValueError(f"{metadata_path}: {n_bad} rows disagree with {splits_path} on {col}")


def plan_signal_cache_rows(cfg: P.PretrainConfig, outer: np.ndarray, inner: np.ndarray | None,
                           usable: np.ndarray) -> dict[str, np.ndarray]:
    """Our corpora. ``train``: every usable row with ``outer_fold != k`` minus
    inner fold ``val_inner_fold`` (when set); ``val``: a fixed subset of that
    inner fold (or, without one, ``diag_batch`` rows carved out of the pool
    exactly as :func:`src.objectives.pretrain.split_rows` does)."""
    if cfg.pretrain_pool == "all":
        # The final model (D-067): every assigned record trains, as fit_final's head does; there is no
        # reporting fold. Validation losses are then monitored on a fixed subset OF the training set.
        keep = np.asarray(usable, dtype=bool) & ((outer >= 0) | bool(cfg.include_unassigned))
        train = np.flatnonzero(keep)
        if cfg.max_records is not None:
            rng = np.random.default_rng(cfg.seed)
            train = np.sort(rng.choice(train, size=min(cfg.max_records, len(train)), replace=False))
        val = np.sort(np.random.default_rng(VAL_SEED).permutation(train)[: cfg.val_records])
        return {"train": train, "val": val, "val_pool": val, "val_in_train": np.array(True)}
    if cfg.val_inner_fold is None:
        train, diag = P.split_rows(cfg, outer, usable)
        return {"train": train, "val": diag, "val_pool": diag}
    if inner is None or inner.shape != outer.shape:
        raise ValueError("val_inner_fold needs the inner_fold column in row order")
    pool = D.pretrain_row_indices(outer, cfg.outer_fold, cfg.include_unassigned)
    pool = pool[np.asarray(usable, dtype=bool)[pool]]
    j = int(cfg.val_inner_fold)
    if j not in set(np.unique(inner[pool]).tolist()):
        raise ValueError(f"inner fold {j} has no rows in the pool of outer fold {cfg.outer_fold}")
    val_pool = pool[inner[pool] == j]
    train = pool[inner[pool] != j]
    if cfg.max_records is not None:
        rng = np.random.default_rng(cfg.seed)
        train = np.sort(rng.choice(train, size=min(cfg.max_records, len(train)), replace=False))
    val = np.sort(np.random.default_rng(VAL_SEED).permutation(val_pool)[: cfg.val_records])
    D.assert_fold_excluded(train, outer, cfg.outer_fold)
    D.assert_fold_excluded(val_pool, outer, cfg.outer_fold)
    if np.intersect1d(train, val_pool).size:
        raise AssertionError("validation rows leaked into the pretraining set")
    return {"train": np.sort(train), "val": val, "val_pool": np.sort(val_pool)}


def plan_external_rows(cfg: P.PretrainConfig, usable: np.ndarray, groups: np.ndarray | None) -> dict[str, np.ndarray]:
    """An external corpus (no fold structure, no overlap with ours). ``val``:
    every row of a seeded ``val_fraction`` of the groups (subjects), so no
    subject is in both sets."""
    rows = np.flatnonzero(np.asarray(usable, dtype=bool))
    if cfg.val_fraction <= 0.0:
        rng = np.random.default_rng(cfg.seed)
        perm = rows[rng.permutation(len(rows))]
        n_diag = min(cfg.diag_batch, max(len(perm) // 10, 1))
        val, train = np.sort(perm[:n_diag]), np.sort(perm[n_diag:])
        val_pool = val
    else:
        if groups is None:
            raise ValueError(f"val_fraction > 0 needs the {cfg.val_group_column!r} column")
        g = np.asarray(groups)[rows]
        uniq = np.unique(g)
        rng = np.random.default_rng(VAL_SEED)
        held = set(rng.permutation(uniq)[: max(1, int(round(cfg.val_fraction * len(uniq))))].tolist())
        is_val = np.fromiter((x in held for x in g), dtype=bool, count=len(g))
        val_pool, train = rows[is_val], rows[~is_val]
        val = np.sort(np.random.default_rng(VAL_SEED).permutation(val_pool)[: cfg.val_records])
    if cfg.max_records is not None:
        rng = np.random.default_rng(cfg.seed)
        train = np.sort(rng.choice(train, size=min(cfg.max_records, len(train)), replace=False))
    if np.intersect1d(train, val_pool).size:
        raise AssertionError("validation rows leaked into the pretraining set")
    return {"train": np.sort(train), "val": np.sort(val), "val_pool": np.sort(val_pool)}


class ShardedEpochSampler(Sampler[int]):
    """This rank's share of one seeded permutation per epoch.

    The epoch's permutation is :class:`src.objectives.data.SeededSubsetSampler`'s
    (same seed formula), truncated to ``n_per_rank * world`` records and dealt
    round-robin, so the global record order of an epoch does not depend on the
    rank and every rank does the same number of micro-steps.
    """

    def __init__(self, indices: Sequence[int], seed: int, rank: int, world: int, n_per_rank: int):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.seed, self.rank, self.world, self.n_per_rank = int(seed), int(rank), int(world), int(n_per_rank)
        if self.n_per_rank * self.world > len(self.indices):
            raise ValueError("n_per_rank * world exceeds the index set")
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed * 1_000_003 + self.epoch)
        perm = torch.randperm(len(self.indices), generator=g).numpy()
        take = self.indices[perm[: self.n_per_rank * self.world]]
        return iter(take[self.rank :: self.world].tolist())

    def __len__(self) -> int:
        return self.n_per_rank


class JointDataset(torch.utils.data.Dataset):
    """Index ``i < len(ours)`` -> ``ours[i]``; ``i >= len(ours)`` -> ``ext[i - len(ours)]`` (E2 cm_joint)."""

    def __init__(self, ours: D.SignalCacheDataset, ext: D.SignalCacheDataset):
        self.ours, self.ext, self.n_ours = ours, ext, len(ours)

    def __len__(self) -> int:
        return self.n_ours + len(self.ext)

    def __getitem__(self, i: int):
        i = int(i)
        if i < self.n_ours:
            return self.ours[i][0], i
        return self.ext[i - self.n_ours][0], i


class JointStreamSampler(Sampler[int]):
    """Every micro-batch holds ``k_ours`` pool records and ``k_ext`` external records (E2).

    Each corpus is an endless stream of seeded permutations (cycle ``c`` uses its
    own permutation), read in order: optimiser step ``s`` of epoch ``e`` takes the
    next ``world * accum * k`` positions of each stream, dealt to (accumulation
    step, rank) slots, so every global batch is exactly ``joint_fraction``
    external, the order does not depend on the GPU count, and a resume at an epoch
    boundary continues both streams where they were. External indices are offset
    by ``n_ours`` (the :class:`JointDataset` index space). An "epoch" is
    ``steps_per_epoch`` optimiser steps, as for the pool alone, so arm C's
    schedules and sample budget carry over (S4C_IMPROVE A1: same number of
    training samples as arm C).
    """

    def __init__(self, ours: Sequence[int], ext: Sequence[int], n_ours: int, seed: int, rank: int, world: int,
                 steps_per_epoch: int, accum: int, micro: int, fraction: float):
        self.ours = np.asarray(ours, dtype=np.int64)
        self.ext = np.asarray(ext, dtype=np.int64) + int(n_ours)
        self.seed, self.rank, self.world = int(seed), int(rank), int(world)
        self.steps, self.accum, self.micro = int(steps_per_epoch), int(accum), int(micro)
        self.k_ext = int(round(self.micro * float(fraction)))
        self.k_ours = self.micro - self.k_ext
        if not (0 < self.k_ext < self.micro):
            raise ValueError(f"micro-batch {micro} x fraction {fraction} leaves one corpus empty")
        self.epoch = 0
        self._perm_cache: dict[tuple[int, int], np.ndarray] = {}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _perm(self, salt: int, cycle: int, n: int) -> np.ndarray:
        key = (salt, cycle)
        if key not in self._perm_cache:
            if len(self._perm_cache) > 4:
                self._perm_cache.clear()
            g = torch.Generator()
            g.manual_seed(self.seed * 1_000_003 + cycle * 7919 + salt * 104_729)
            self._perm_cache[key] = torch.randperm(n, generator=g).numpy()
        return self._perm_cache[key]

    def _stream(self, pool: np.ndarray, salt: int, start: int, count: int) -> np.ndarray:
        n, out, pos = len(pool), [], start
        while count > 0:
            cyc, off = divmod(pos, n)
            take = min(n - off, count)
            out.append(pool[self._perm(salt, cyc, n)[off:off + take]])
            pos += take
            count -= take
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)

    def __iter__(self) -> Iterator[int]:
        slots = self.accum * self.world
        po, pe = slots * self.k_ours, slots * self.k_ext
        ours = self._stream(self.ours, 0, self.epoch * self.steps * po, self.steps * po)
        ext = self._stream(self.ext, 1, self.epoch * self.steps * pe, self.steps * pe)
        for s in range(self.steps):
            for a in range(self.accum):
                slot = a * self.world + self.rank
                yield from ours[s * po + slot * self.k_ours: s * po + (slot + 1) * self.k_ours].tolist()
                yield from ext[s * pe + slot * self.k_ext: s * pe + (slot + 1) * self.k_ext].tolist()

    def __len__(self) -> int:
        return self.steps * self.accum * self.micro


def schedule_shape(n_train: int, batch_size: int, world: int, micro: int) -> dict[str, int]:
    """Optimiser steps per epoch (drop-last over the global batch) and the
    per-rank accumulation that makes ``world * micro * accum == batch_size``."""
    if batch_size % (world * micro):
        raise ValueError(f"batch_size {batch_size} is not a multiple of world {world} x micro_batch {micro}")
    accum = batch_size // (world * micro)
    steps = n_train // batch_size
    if steps < 1:
        raise ValueError(f"only {n_train} training rows for a global batch of {batch_size}")
    return {"steps_per_epoch": steps, "accum": accum, "n_per_rank": steps * accum * micro}


# --------------------------------------------------------------------------
# Model step wrapper (DDP needs forward())
# --------------------------------------------------------------------------


class ObjectiveModule(nn.Module):
    """``forward(x, beta, progress, rows) -> (loss, components)`` around
    :func:`src.objectives.pretrain.objective_step`, so DDP sees one forward."""

    def __init__(self, cfg: P.PretrainConfig, encoder: nn.Module, aux: nn.ModuleDict, generator: torch.Generator):
        super().__init__()
        self.cfg = cfg
        self.encoder = encoder
        self.aux = aux
        self.generator = generator

    def forward(self, x: torch.Tensor, beta: float, progress: float, rows: torch.Tensor | None = None):
        return P.objective_step(self.cfg, self.encoder, self.aux, x, beta, self.generator,
                                progress=progress, rows=rows)


def compile_blocks(encoder: nn.Module) -> int:
    """``torch.compile`` every transformer block in place (state_dict keys unchanged)."""
    n = 0
    for name, mod in encoder.named_modules():
        if type(mod).__name__ == "TransformerBlock":
            mod.compile()
            n += 1
    return n


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


@torch.no_grad()
def validation_losses(encoder: nn.Module, x_all: torch.Tensor, cfg: P.PretrainConfig, rank: int, world: int,
                      chunk: int = 128) -> dict[str, float]:
    """Masked-patch MSE (mask ``cfg.mask_ratio``, masks fixed by :data:`VAL_SEED`)
    and the anchor's MSE alignment term on this rank's share of the validation
    records, reduced over ranks. Eval mode, bf16 autocast like training."""
    was = encoder.training
    encoder.eval()
    dev = x_all.device
    idx = torch.arange(rank, x_all.shape[0], world, device="cpu")
    tot = torch.zeros(3, dtype=torch.float64, device=dev)
    devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(VAL_SEED + rank)
        for i in range(0, len(idx), chunk):
            x = x_all[idx[i : i + chunk].to(dev)]
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bool(cfg.amp and dev.type == "cuda")):
                out = anchor_masked_forward(encoder, x, cfg.mask_ratio)
            z = mean_token_embeddings(out["tokens"]).float()
            align = alignment_loss("mse_align", z)
            n = x.shape[0]
            tot += torch.tensor([float(out["loss"]) * n, float(align) * n, n], dtype=torch.float64, device=dev)
    all_reduce_sum(tot)
    if was:
        encoder.train()
    n = max(float(tot[2]), 1.0)
    return {"val_recon": float(tot[0]) / n, "val_mse_align": float(tot[1]) / n, "val_n": int(tot[2])}


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(out: Path, encoder: nn.Module, aux: nn.ModuleDict, opt: torch.optim.Optimizer, *,
                    epoch: int, step: int, cfg: P.PretrainConfig, run_id: str, keep_encoder: bool) -> None:
    ck = out / CKPT_DIR
    ck.mkdir(parents=True, exist_ok=True)
    _atomic_save({"encoder": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
                  "aux": aux.state_dict(), "optimizer": opt.state_dict(), "epoch": int(epoch), "step": int(step),
                  "config": asdict(cfg), "config_sha": P.config_sha(cfg), "run_id": run_id}, ck / "last.pt")
    if keep_encoder:
        save_encoder(encoder, ck / f"encoder_e{epoch:04d}.pt", run_id=run_id, objective=cfg.objective,
                     beta=cfg.beta, seed=cfg.seed, outer_fold=cfg.outer_fold, config_sha=P.config_sha(cfg),
                     epoch=int(epoch), step=int(step), init=cfg.init, data_source=cfg.data_source)


def load_checkpoint(out: Path) -> dict[str, Any]:
    return torch.load(out / CKPT_DIR / "last.pt", map_location="cpu", weights_only=False)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def _strip_compiled(sd: dict) -> dict:
    """Drop ``_orig_mod.`` (left by whole-module compile; per-block compile keeps keys)."""
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def train(cfg: P.PretrainConfig, out_dir: Path | str | None = None, *, resume: bool = False) -> dict[str, Any]:
    cfg.validate()
    rank, world, local_rank = dist_info()
    # Bind this rank to its GPU *before* the process group exists, and tell NCCL
    # which device it is (no "devices used by this process are unknown" barrier).
    if cfg.device.startswith("cuda"):
        device = torch.device(f"cuda:{local_rank}") if world > 1 else torch.device(cfg.device)
        torch.cuda.set_device(device)
    else:
        device = torch.device(cfg.device)
    if world > 1 and not is_dist():
        if device.type == "cuda":
            dist.init_process_group(backend="nccl", device_id=device)
        else:
            dist.init_process_group(backend="gloo")
    run_id = cfg.run_id or cfg.default_run_id()
    out = Path(out_dir) if out_dir is not None else P.RUNS_DIR / run_id
    has_ckpt = (out / CKPT_DIR / "last.pt").exists()
    if rank == 0:
        if out.exists() and any(p.name not in ("STOP", CKPT_DIR) for p in out.iterdir()) and not (resume and has_ckpt):
            raise FileExistsError(f"{out} exists and is not empty; pass --resume (with a checkpoint) or a fresh --run-id")
        out.mkdir(parents=True, exist_ok=True)
        if not (resume and has_ckpt):
            (out / "config.yaml").write_text(P.config_yaml(cfg))
    barrier()

    use_amp = bool(cfg.amp and device.type == "cuda")
    P.set_seeds(cfg.seed)

    # data -----------------------------------------------------------------
    dataset = D.SignalCacheDataset(cfg.cache_path, allow_partial=cfg.allow_partial_cache)
    if cfg.data_source == "signal_cache":
        outer = P.resolve_outer_folds(cfg, len(dataset))
        inner = None
        if cfg.val_inner_fold is not None:
            check_folds_against_splits(cfg.metadata_path)
            inner = load_inner_folds(cfg.metadata_path)
        rows = plan_signal_cache_rows(cfg, outer, inner, dataset.usable)
    else:
        groups = None
        if cfg.val_fraction > 0:
            import pandas as pd

            meta = pd.read_parquet(cfg.metadata_path, columns=[cfg.val_group_column])
            if len(meta) != len(dataset):
                raise ValueError(f"{cfg.metadata_path} has {len(meta)} rows, the cache {len(dataset)}")
            groups = meta[cfg.val_group_column].to_numpy()
        rows = plan_external_rows(cfg, dataset.usable, groups)
    micro = int(cfg.micro_batch or cfg.batch_size // world)
    shape = schedule_shape(len(rows["train"]), cfg.batch_size, world, micro)
    steps_per_epoch, accum = shape["steps_per_epoch"], shape["accum"]
    total_steps = cfg.epochs * steps_per_epoch
    if cfg.max_steps is not None:
        total_steps = min(total_steps, cfg.max_steps)
    joint_info: dict[str, Any] | None = None
    if cfg.joint_source is not None:  # E2 cm_joint: every micro-batch mixes the pool with the external corpus
        if not cfg.joint_cache_path:
            raise ValueError("joint_source needs joint_cache_path (runtime)")
        ext = D.SignalCacheDataset(cfg.joint_cache_path)
        ext_rows = ext.usable_rows()
        if cfg.max_records is not None:
            ext_rows = np.sort(np.random.default_rng(cfg.seed).choice(ext_rows, size=min(cfg.max_records,
                                                                                       len(ext_rows)), replace=False))
        loader_ds = JointDataset(dataset, ext)
        sampler = JointStreamSampler(rows["train"], ext_rows, len(dataset), cfg.seed, rank, world,
                                     steps_per_epoch, accum, micro, cfg.joint_fraction)
        joint_info = {"joint_source": cfg.joint_source, "joint_fraction": cfg.joint_fraction,
                      "joint_cache_path": cfg.joint_cache_path, "n_joint_rows": int(len(ext_rows)),
                      "joint_cache_meta": _cache_meta(cfg.joint_cache_path),
                      "per_micro_batch": {"ours": sampler.k_ours, "external": sampler.k_ext}}
    else:
        loader_ds = dataset
        sampler = ShardedEpochSampler(rows["train"], cfg.seed, rank, world, shape["n_per_rank"])
    loader = DataLoader(loader_ds, batch_size=micro, sampler=sampler, drop_last=True,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=cfg.num_workers > 0,
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    val_x = torch.stack([dataset[int(i)][0] for i in rows["val"]]).to(device)
    diag_x = val_x[: cfg.diag_batch]

    # model ----------------------------------------------------------------
    arch = cfg.arch_dict()
    init_sha = None
    if cfg.init == "file":  # continue from another encoder (M -> C); decoder included in save_encoder files
        from src.models.anchor import sha256_of_file

        payload = torch.load(cfg.init_encoder, map_location="cpu", weights_only=False)
        if dict(payload["arch"]) != dict(arch) or int(payload["num_leads"]) != (1 if cfg.encoder_mode == "per_lead" else 12):
            raise ValueError(f"{cfg.init_encoder}: arch/num_leads differ from this config")
        encoder = build_encoder(cfg.encoder_mode, "random", arch=arch, seed=cfg.seed,
                                lead_embed_noise=cfg.lead_embed_noise)
        encoder.load_state_dict(payload["state_dict"], strict=True)
        encoder = encoder.to(device)
        init_sha = sha256_of_file(cfg.init_encoder)
    else:
        encoder = build_encoder(cfg.encoder_mode, cfg.init, arch=arch, seed=cfg.seed,
                                lead_embed_noise=cfg.lead_embed_noise).to(device)
    aux = P.build_aux(cfg, arch, encoder).to(device)
    params = [p for p in list(encoder.parameters()) + list(aux.parameters()) if p.requires_grad]
    lr = cfg.base_lr * cfg.batch_size / 256.0
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
    start_epoch, step = 0, 0
    if resume and has_ckpt:
        ck = load_checkpoint(out)
        if ck["config_sha"] != P.config_sha(cfg):
            raise ValueError(f"checkpoint config_sha {ck['config_sha']} != this config's {P.config_sha(cfg)}")
        encoder.load_state_dict(_strip_compiled(ck["encoder"]), strict=True)
        aux.load_state_dict(ck["aux"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        start_epoch, step = int(ck["epoch"]), int(ck["step"])
        diag_init = json.loads((out / "diagnostics_init.json").read_text()) if (out / "diagnostics_init.json").exists() else {}
    else:
        diag_init = P.representation_diagnostics(encoder, diag_x)
        if rank == 0:
            (out / "diagnostics_init.json").write_text(json.dumps(diag_init, indent=1))
    # each rank its own mask stream (ST_MEM draws masks from the global RNG)
    torch.manual_seed(cfg.seed * 1000 + rank + 7 * start_epoch)
    n_compiled = compile_blocks(encoder) if cfg.compile_blocks else 0
    gen = torch.Generator().manual_seed(cfg.seed * 1000 + rank)
    module = ObjectiveModule(cfg, encoder, aux, gen)
    ddp = nn.parallel.DistributedDataParallel(module, device_ids=[device.index] if device.type == "cuda" else None) \
        if world > 1 else module
    beta_at = P.make_beta_schedule(cfg)
    encoder.train()
    aux.train()

    # loop -----------------------------------------------------------------
    log_f = (out / "train_log.jsonl").open("a") if rank == 0 else None
    val_f = (out / "val_log.jsonl").open("a") if rank == 0 else None
    if rank == 0 and start_epoch == 0:
        v0 = validation_losses(encoder, val_x, cfg, rank, world)
        val_f.write(json.dumps({"epoch": 0, "step": 0, **v0}) + "\n")
        val_f.flush()
    elif start_epoch == 0:
        validation_losses(encoder, val_x, cfg, rank, world)
    t_start = time.time()
    timed_records, timed_seconds = 0, 0.0
    epoch = start_epoch
    done = step >= total_steps or epoch >= cfg.epochs
    stopped = False
    while not done:
        sampler.set_epoch(epoch)
        it = iter(loader)
        for _ in range(steps_per_epoch):
            t0 = time.time()
            epoch_f = step / steps_per_epoch
            factor = P.lr_factor(epoch_f, cfg.warmup_epochs, cfg.epochs)
            for g in opt.param_groups:
                g["lr"] = lr * factor
            beta = beta_at(epoch_f)
            progress = step / max(total_steps - 1, 1)
            comps_acc: dict[str, float] = {}
            loss_acc = 0.0
            n_rec = 0
            for a in range(accum):
                x, rws = next(it)[:2]
                x = x.to(device, non_blocking=True)
                sync = nullcontext() if (a == accum - 1 or world == 1) else ddp.no_sync()
                with sync:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                        loss, comps = ddp(x, beta, progress, rws)
                    (loss / accum).backward()
                loss_acc += float(loss.detach()) / accum
                for k_, v_ in comps.items():
                    comps_acc[k_] = comps_acc.get(k_, 0.0) + float(v_) / accum
                n_rec += x.shape[0]
            if cfg.grad_clip and cfg.grad_clip > 0:
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
            else:
                gnorm = float("nan")
            opt.step()
            opt.zero_grad(set_to_none=True)
            if not np.isfinite(loss_acc):
                raise FloatingPointError(f"non-finite loss at step {step}")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.time() - t0
            if step - start_epoch * steps_per_epoch >= 3:
                timed_records += n_rec * world
                timed_seconds += dt
            if rank == 0 and step % cfg.log_every == 0:
                rec = {"step": step, "epoch": round(epoch_f, 4), "lr": lr * factor, "beta": beta, "loss": loss_acc,
                       "grad_norm": gnorm, "records_per_s": n_rec * world / max(dt, 1e-9), **comps_acc}
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            step += 1
            if step >= total_steps:
                break
        epoch += 1
        done = step >= total_steps or epoch >= cfg.epochs
        if (cfg.checkpoint_every and epoch % cfg.checkpoint_every == 0) or done:
            v = validation_losses(encoder, val_x, cfg, rank, world)
            if rank == 0:
                save_checkpoint(out, encoder, aux, opt, epoch=epoch, step=step, cfg=cfg, run_id=run_id,
                                keep_encoder=True)
                val_f.write(json.dumps({"epoch": epoch, "step": step, "wall_s": time.time() - t_start, **v}) + "\n")
                val_f.flush()
                print(f"[{run_id}] epoch {epoch}/{cfg.epochs} step {step}/{total_steps} "
                      f"val_recon {v['val_recon']:.4f} val_mse_align {v['val_mse_align']:.4f}", flush=True)
            barrier()
        elif cfg.last_every and epoch % cfg.last_every == 0:
            # resumable state only (no encoder copy, no validation): bounds the
            # work an external kill can lose to ``last_every`` epochs
            if rank == 0:
                save_checkpoint(out, encoder, aux, opt, epoch=epoch, step=step, cfg=cfg, run_id=run_id,
                                keep_encoder=False)
            barrier()
        # A ``STOP`` file in the run directory ends this segment cleanly at the
        # epoch boundary (checkpoint written), e.g. to resume on more GPUs.
        flag = torch.tensor([1.0 if (out / "STOP").exists() else 0.0], device=device)
        all_reduce_sum(flag)
        if not done and float(flag) > 0:
            if rank == 0:
                if not ((cfg.checkpoint_every and epoch % cfg.checkpoint_every == 0)
                        or (cfg.last_every and epoch % cfg.last_every == 0)):
                    save_checkpoint(out, encoder, aux, opt, epoch=epoch, step=step, cfg=cfg, run_id=run_id,
                                    keep_encoder=False)
                (out / "STOP").unlink(missing_ok=True)
            barrier()
            stopped = True
            break
    else:
        stopped = False
    if done:
        stopped = False
    train_seconds = time.time() - t_start
    rps = timed_records / timed_seconds if timed_seconds > 0 else float("nan")
    segment = {"start_epoch": start_epoch, "end_epoch": epoch, "end_step": step, "world_size": world,
               "micro_batch": micro, "accum": accum, "train_seconds": train_seconds, "records_per_s": rps,
               "gpu_hours": train_seconds * world / 3600.0, "stopped": stopped,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if rank == 0:
        with (out / "segments.jsonl").open("a") as fh:
            fh.write(json.dumps(segment) + "\n")
    if stopped:
        if rank == 0:
            log_f.close()
            val_f.close()
            print(f"[{run_id}] stopped at epoch {epoch} (STOP file); resume with --resume", flush=True)
        barrier()
        return {"run_id": run_id, "stopped": True, "epoch": epoch, "step": step}

    # artefacts ------------------------------------------------------------
    summary: dict[str, Any] = {}
    if rank == 0:
        log_f.close()
        val_f.close()
        encoder.eval()
        diag_final = P.representation_diagnostics(encoder, diag_x)
        save_encoder(encoder, out / "encoder.pt", run_id=run_id, objective=cfg.objective, beta=cfg.beta,
                     seed=cfg.seed, outer_fold=cfg.outer_fold, config_sha=P.config_sha(cfg), epoch=int(epoch),
                     step=int(step), init=cfg.init, data_source=cfg.data_source)
        if len(aux) > 0:
            torch.save({k: v.state_dict() for k, v in aux.items()}, out / "aux.pt")
        (out / "diagnostics.json").write_text(json.dumps({"init": diag_init, "final": diag_final}, indent=1))
        segments = [json.loads(l) for l in (out / "segments.jsonl").read_text().splitlines() if l.strip()]
        summary = {
            "run_id": run_id, "out_dir": str(out), "git_sha": P.git_sha(), "config_sha": P.config_sha(cfg),
            "seed": cfg.seed,
            "outer_fold": cfg.outer_fold if (cfg.data_source == "signal_cache" and cfg.pretrain_pool == "fold") else None,
            "pretrain_pool": cfg.pretrain_pool, "val_in_training_set": bool(rows.get("val_in_train", False)),
            "objective": cfg.objective, "encoder_mode": cfg.encoder_mode, "beta": cfg.beta,
            "beta_schedule": cfg.beta_schedule, "init": cfg.init, "data_source": cfg.data_source,
            "init_encoder": cfg.init_encoder, "init_encoder_sha256": init_sha, "joint": joint_info,
            "cache_path": cfg.cache_path, "cache_meta": _cache_meta(cfg.cache_path),
            "val_inner_fold": cfg.val_inner_fold, "val_fraction": cfg.val_fraction,
            "n_train_rows": int(len(rows["train"])), "n_val_pool_rows": int(len(rows["val_pool"])),
            "n_val_rows": int(len(rows["val"])), "n_cache_rows": int(len(dataset)),
            "n_cache_usable": int(dataset.usable.sum()), "cache_complete": bool(dataset.complete),
            "batch_size_global": cfg.batch_size, "lr_peak": lr, "steps": step, "steps_per_epoch": steps_per_epoch,
            "epochs_completed": step / steps_per_epoch, "epochs_configured": cfg.epochs,
            "segments": segments, "gpu_hours_total": sum(s["gpu_hours"] for s in segments),
            "compiled_blocks": n_compiled,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "amp_bf16": use_amp, "torch": torch.__version__,
            "smoke": bool(cfg.smoke_folds or cfg.allow_partial_cache or not dataset.complete
                          or cfg.max_steps is not None or cfg.max_records is not None),
            "provisional": True, "runtime": cfg.runtime(),
            "diagnostics_final": {k: v for k, v in diag_final.items() if not k.startswith("lead_cos_matrix")},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (out / "run.json").write_text(json.dumps(summary, indent=1))
        print(f"[{run_id}] done: {step} steps, {rps:.1f} records/s over {world} process(es)", flush=True)
    barrier()
    return summary


def _cache_meta(path: str) -> dict[str, Any]:
    p = Path(str(path) + ".json")
    if not p.exists():
        return {}
    m = json.loads(p.read_text())
    return {k: m.get(k) for k in ("shape", "preproc", "records_sha256", "complete", "n_failed", "source")}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--outer-fold", type=int, dest="outer_fold")
    p.add_argument("--device", type=str)
    p.add_argument("--beta", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--max-steps", type=int, dest="max_steps")
    p.add_argument("--max-records", type=int, dest="max_records")
    p.add_argument("--micro-batch", type=int, dest="micro_batch")
    p.add_argument("--checkpoint-every", type=int, dest="checkpoint_every")
    p.add_argument("--last-every", type=int, dest="last_every")
    p.add_argument("--num-workers", type=int, dest="num_workers")
    p.add_argument("--cache", dest="cache_path")
    p.add_argument("--metadata", dest="metadata_path")
    p.add_argument("--run-id", dest="run_id")
    p.add_argument("--out-dir", dest="out_dir")
    p.add_argument("--compile-blocks", action="store_true", default=None, dest="compile_blocks")
    p.add_argument("--joint-cache", dest="joint_cache_path")
    p.add_argument("--resume", action="store_true")
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = vars(build_argparser().parse_args(argv))
    config_path, out_dir, resume = args.pop("config"), args.pop("out_dir"), args.pop("resume")
    cfg = P.load_config(config_path, **args)
    try:
        return train(cfg, out_dir, resume=resume)
    finally:
        if is_dist():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
