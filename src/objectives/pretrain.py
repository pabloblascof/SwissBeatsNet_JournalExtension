"""The S4.1 pretraining runner: one objective, one seed, one reporting fold.

Plain PyTorch. The loop reproduces the anchor's optimisation recipe
(``mm_mae/mm_maes/mm_mae.py::configure_optimizers`` and ``chagas.yaml``):
AdamW, ``lr = base_lr * batch / 256`` (``base_lr = 1e-4``), weight decay 0.05,
linear warm-up from half the learning rate over ``warmup_epochs`` then cosine
to zero, gradient clipping at 1.0, batch 100, ``mask_ratio`` 0.9, and beta on
the alignment term either constant or on the anchor's sigmoid annealing (0 ->
beta between the end of warm-up and the last epoch, steepness 0.02 *in the
anchor's 500-epoch units*: the run's ``[warmup_epochs, epochs]`` window is
mapped onto the anchor's ``[50, 500]`` so the curve keeps its shape at any
epoch count instead of sitting at ~0.5 beta for a ten-epoch run). The
schedules are evaluated per step at fractional epochs; Lightning stepped them
per epoch, which for 500-epoch runs is the same curve.

``config_sha`` hashes only the scientific fields (:data:`SCIENTIFIC_FIELDS`):
the same objective on a different GPU, worker count or cache path must group
under one sha in the registry. Runtime fields go to ``run.json["runtime"]``.

Total loss is ``recon + beta * align`` for the six alignment objectives and the
cross-lead reconstruction alone for ``cross_lead_predictive`` (beta unused).

S4.2 (``objective`` in ``adv_synth`` / ``adv_cohort`` / ``adv_acquisition``):
the same anchor forward with ``base_objective`` (default ``none``) as the
alignment term, plus ``adv_weight * CE(adversary(GRL(pooled)), target)`` where
``pooled`` is the mean over leads and visible tokens (``adversary.py``) and the
GRL's lambda follows ``adv_lambda_schedule`` (``dann`` or ``constant``, scaled
by ``adv_lambda``). ``adv_synth`` augments every batch with ``synth_acq`` on
the device (``aug_prob``) -- P1's perturbations passed through the anchor's
own cleaning operator, so each class is what the P1 cell delivers to the
encoder (``synth_acq`` docstring) -- and the target is the transformation id;
the two negative-control arms take their target from ``metadata.parquet``
through ``SignalCacheDataset(targets=...)``. The per-step log carries ``adv``,
``adv_acc`` and ``adv_lambda``. Their ``diagnostics.json`` additionally holds,
at init and at the end, the adversary's balanced accuracy on the held-out
batch (chance = 1 / classes present when the representation is invariant) and
a frozen-feature logistic probe of cohort id fitted on ``probe_batch`` further
held-out rows and scored on the diagnostic batch -- the two-sided reading of
S4.2: the provenance probe should go down while the synthetic adversary sits
at chance. Both extra diagnostics need ``metadata.parquet`` for the source
column and are skipped (with a reason) under ``--smoke-folds``. The
``probe_batch`` rows are carved out of the training pool for the S4.2 arms
only, so an S4.2 arm trains on ``n_probe_rows`` (``run.json``; 400 of ~270k,
0.15%) fewer records than the S4.1 arm it is compared with; the methods note
must say so. Nothing in ``diagnostics.json`` is a registry metric: the
balanced accuracies there are in-run readings through ``src.eval.metrics``,
the reported P3/P4 numbers come from the head-fit and probe runners.

An S4.2 run id carries the lambda schedule (and ``_rc`` for
``recon_target: clean``) so the documented sweep ``adv_weight x schedule``
does not collide on disk: ``adv_synth_per_lead_b0_w0.1_dann_f0_s0``.

Outputs, under ``results/runs/<run_id>/``::

    encoder.pt        plain ST_MEM state_dict + 'arch' (model.py::save_encoder)
    aux.pt            projector / lead-identity weights when the objective has them
    config.yaml       the resolved PretrainConfig
    run.json          git sha, config sha, seed, timings, throughput, cost estimate
    train_log.jsonl   one line per step: loss components, lr, beta, records/s
    diagnostics.json  representation probes before and after training

The diagnostics are the representation half of S4.1b (and the "after" that
S2.3 compares its "before" against): on a held-out batch encoded at
``mask_ratio = 0``, the mean pairwise cosine between leads' mean-token
embeddings, the same for the CLS token the head reads, and the effective rank
(exp of the entropy of the normalised singular values) of the ``[B*12, D]``
embedding matrix. **D-034:** ``inter_lead_cos_*``, ``effective_rank_mean_tokens``
and ``effective_rank_cls`` are UNCENTRED -- every embedding carries a large
shared offset, so they measure the offset (``cosine_align`` reached cosine 1
and rank 4 by inflating it, without touching the lead geometry). Read the
centred keys, all centred on the batch's pooled (record x lead) mean and
defined as in ``src.compass.representation``: ``inter_lead_cos_{mean_tokens,
cls}_centered``, ``effective_rank_{mean_tokens,cls}_centered``,
``lead_specific_share_{mean_tokens,cls}`` (share of the centred variance
between the leads of a record) and ``anisotropy_{mean_tokens,cls}``
(``||mu||^2 / E||z - mu||^2``). Alignment that collapses lead structure shows
up as centred cosine -> 1, lead-specific share -> 0 and centred rank ->
small. The held-out batch is drawn from the *training pool* (rows never
sampled by the loader), not from the reporting fold: nothing in this module
reads fold ``k`` (rule 4).

CLI::

    python -m src.objectives.pretrain --config configs/objectives/mse_align.yaml \\
        --seed 0 --outer-fold 0 --device cuda:0 [--beta 0.25] [--max-steps 20]
    python -m src.objectives.pretrain --config configs/objectives/adv_synth.yaml \\
        --seed 0 --outer-fold 0 --device cuda:0 [--adv-weight 0.1] [--aug-prob 0.875]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.objectives import data as D
from src.objectives import adversary as ADV
from src.objectives import synth_acq as SA
from src.objectives.losses import ALIGNMENT_OBJECTIVES, OBJECTIVES, Projector, alignment_loss
from src.objectives.plugins import ObjectivePlugin, load_plugin_class
from src.objectives.masking import (
    LeadIdentity,
    anchor_masked_forward,
    cross_lead_predictive_forward,
    sample_lead_mask,
)
from src.objectives.model import (
    ANCHOR_ARCH,
    TINY_ARCH,
    build_encoder,
    encode_per_lead_tokens,
    ensure_mm_mae_on_path,
    mean_token_embeddings,
    save_encoder,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "results" / "runs"
CONFIG_DIR = REPO_ROOT / "configs" / "objectives"

#: Records per epoch used for the cost extrapolation (CODE-15% + SaMi-Trop +
#: PTB-XL, four folds of five, order of magnitude).
RECORDS_PER_EPOCH_ESTIMATE = 300_000


@dataclass
class PretrainConfig:
    """Everything a run needs. One YAML per objective; ``--beta``/``--seed``/
    ``--outer-fold`` override from the CLI so a sweep is one file times a grid."""

    name: str = "none"
    objective: str = "none"  # one of losses.OBJECTIVES
    encoder_mode: str = "per_lead"  # per_lead | joint
    init: str = "good_disco"  # good_disco | random (alias scratch)
    arch: str = "anchor"  # anchor | tiny
    beta: float = 0.0
    beta_schedule: str = "constant"  # constant | sigmoid
    sigmoid_steepness: float = 0.02
    mask_ratio: float = 0.9
    lead_mask_min: int = 3
    lead_mask_max: int = 6
    mask_ratio_visible: float = 0.5
    temperature: float = 0.5
    lambda_offdiag: float = 5e-3
    projector_hidden: int = 768
    lead_embed_noise: float = 0.02
    epochs: int = 10
    warmup_epochs: int = 1
    batch_size: int = 100
    base_lr: float = 1e-4
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    amp: bool = True
    seed: int = 0
    outer_fold: int = 0
    include_unassigned: bool = False
    max_steps: int | None = None
    max_records: int | None = None  # cap the training pool (smoke runs)
    diag_batch: int = 100
    log_every: int = 1
    num_workers: int = 0
    device: str = "cuda:0"
    cache_path: str = str(D.SIGNAL_CACHE)
    metadata_path: str = str(D.METADATA_PARQUET)
    smoke_folds: bool = False  # no metadata.parquet: fold = row % 5, smoke only
    allow_partial_cache: bool = False  # incomplete signal cache: smoke only, flagged in run.json
    run_id: str | None = None
    # S4.2 adversarial arms (adversary.py, synth_acq.py); ignored otherwise.
    base_objective: str = "none"  # alignment term under the adversary: none | mse_align | ...
    adv_weight: float = 0.1  # weight of the adversary's cross-entropy in the total loss
    adv_lambda_schedule: str = "dann"  # dann | constant
    adv_lambda: float = 1.0  # lambda ceiling (dann) or value (constant)
    adv_hidden: int = 256  # adversary MLP width
    aug_prob: float = (SA.N_CLASSES - 1) / SA.N_CLASSES  # adv_synth: P(record transformed); default = uniform over K
    recon_target: str = "augmented"  # adv_synth: reconstruct the augmented (anchor) or the clean input
    probe_batch: int = 400  # rows held out to fit the in-run provenance probe (runtime)
    probe_bootstrap: int = 200  # bootstrap replicates of the in-run probe (runtime)
    # S4X plugin arms (plugins.py, D-033): objective: plugin + a class under src.objectives.
    plugin: str | None = None
    plugin_kwargs: dict = field(default_factory=dict)
    # S4 own encoder (D-048; src/objectives/pretrain_full.py). Every default
    # reproduces the earlier runs, and these fields enter config_sha only when
    # they differ from their default (OWN_FIELDS), so no existing hash moves.
    data_source: str = "signal_cache"  # signal_cache (our corpora, reporting fold excluded) | external (e.g. MIMIC-IV-ECG)
    val_inner_fold: int | None = None  # signal_cache: inner fold of the pool held out of pretraining (validation, probes)
    val_fraction: float = 0.0  # external: share of groups (val_group_column) held out of pretraining
    val_group_column: str = "subject_id"  # external: grouping column of the cache's metadata parquet
    init_encoder: str | None = None  # init "file": an encoder.pt (save_encoder format) to continue from (M -> C)
    pretrain_pool: str = "fold"  # signal_cache: "fold" = every fold but outer_fold; "all" = every assigned record
    joint_source: str | None = None  # E2 cm_joint (S4C_IMPROVE A1): an external corpus mixed into every batch
    joint_fraction: float = 0.0  # share of each micro-batch drawn from joint_source (0.5 for cm_joint)
    #                              (the final model, D-067: no reporting fold exists, like fit_final's head)
    # Runtime-only (pretrain_full.py): never hashed.
    micro_batch: int | None = None  # records per GPU per forward; batch_size is the global batch per optimiser step
    checkpoint_every: int = 0  # epochs between checkpoints (0 = end only)
    val_records: int = 2048  # validation records scored for reconstruction at each checkpoint
    compile_blocks: bool = False  # torch.compile each transformer block (speed only)
    joint_cache_path: str | None = None  # runtime: the joint_source signal cache (its identity is joint_source)
    last_every: int = 1  # epochs between resumable last.pt saves (0 = only at checkpoints)

    @property
    def is_plugin(self) -> bool:
        return self.objective == "plugin"

    @property
    def adversarial(self) -> bool:
        return self.objective in ADV.ADV_OBJECTIVES

    @property
    def align_objective(self) -> str:
        """The alignment term actually applied: ``base_objective`` under an
        adversary, else ``objective`` itself."""
        return self.base_objective if self.adversarial else self.objective

    def validate(self) -> None:
        n_outer = read_n_outer()
        if not 0 <= int(self.outer_fold) < n_outer:
            raise ValueError(f"outer_fold must be in [0, {n_outer}), got {self.outer_fold}")
        if self.adversarial:
            self._validate_adversarial()
            return
        if self.is_plugin:
            self._validate_plugin()
            return
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES + ADV.ADV_OBJECTIVES}, got {self.objective!r}")
        if self.encoder_mode not in ("per_lead", "joint"):
            raise ValueError(f"encoder_mode must be per_lead|joint, got {self.encoder_mode!r}")
        if self.objective == "cross_lead_predictive" and self.encoder_mode != "joint":
            raise ValueError("cross_lead_predictive requires encoder_mode: joint")
        if self.init not in INIT_MODES:
            raise ValueError(f"init must be one of {INIT_MODES}, got {self.init!r}")
        if self.arch not in ("anchor", "tiny"):
            raise ValueError("arch must be anchor|tiny")
        if self.beta_schedule not in ("constant", "sigmoid"):
            raise ValueError("beta_schedule must be constant|sigmoid")
        if self.warmup_epochs >= self.epochs:
            raise ValueError("warmup_epochs must be < epochs (the anchor asserts the same)")
        if self.objective == "none" and self.beta != 0.0:
            raise ValueError("objective none is the beta=0 control; set beta 0")
        self._validate_source()

    def _validate_source(self) -> None:
        """S4 own-encoder fields (D-048)."""
        if self.data_source not in DATA_SOURCES:
            raise ValueError(f"data_source must be one of {DATA_SOURCES}, got {self.data_source!r}")
        if self.data_source == "external" and self.val_inner_fold is not None:
            raise ValueError("val_inner_fold applies to data_source signal_cache only")
        if self.data_source == "signal_cache" and self.val_fraction != 0.0:
            raise ValueError("val_fraction applies to data_source external only (signal_cache uses val_inner_fold)")
        if not 0.0 <= float(self.val_fraction) < 1.0:
            raise ValueError("val_fraction must be in [0, 1)")
        if self.micro_batch is not None and (self.micro_batch < 1 or self.batch_size % self.micro_batch):
            raise ValueError("micro_batch must divide batch_size")
        if (self.init == "file") != (self.init_encoder is not None):
            raise ValueError("init 'file' and init_encoder go together")
        if (self.joint_source is None) != (self.joint_fraction == 0.0):
            raise ValueError("joint_source and a joint_fraction in (0, 1) go together")
        if self.joint_source is not None:
            if not 0.0 < float(self.joint_fraction) < 1.0:
                raise ValueError("joint_fraction must be in (0, 1)")
            if self.data_source != "signal_cache":
                raise ValueError("joint_source mixes an external corpus into a signal_cache pool")
        if self.pretrain_pool not in ("fold", "all"):
            raise ValueError("pretrain_pool must be fold|all")
        if self.pretrain_pool == "all" and (self.data_source != "signal_cache" or self.val_inner_fold is not None):
            raise ValueError("pretrain_pool 'all' is for data_source signal_cache without a held-out inner fold")

    def _validate_plugin(self) -> None:
        """S4X arms: the objective lives in a plugin class (D-033)."""
        load_plugin_class(self.plugin)
        if not isinstance(self.plugin_kwargs, dict):
            raise ValueError("plugin_kwargs must be a mapping")
        if self.encoder_mode not in ("per_lead", "joint"):
            raise ValueError(f"encoder_mode must be per_lead|joint, got {self.encoder_mode!r}")
        if self.init not in INIT_MODES:
            raise ValueError(f"init must be one of {INIT_MODES}, got {self.init!r}")
        if self.arch not in ("anchor", "tiny"):
            raise ValueError("arch must be anchor|tiny")
        if self.beta_schedule not in ("constant", "sigmoid"):
            raise ValueError("beta_schedule must be constant|sigmoid")
        if self.warmup_epochs >= self.epochs:
            raise ValueError("warmup_epochs must be < epochs (the anchor asserts the same)")

    def _validate_adversarial(self) -> None:
        """S4.2 arms: the anchor forward + ``base_objective`` + the adversary."""
        if self.base_objective not in ALIGNMENT_OBJECTIVES:
            raise ValueError(
                f"base_objective must be one of {ALIGNMENT_OBJECTIVES} (anchor patch masking), got "
                f"{self.base_objective!r}"
            )
        if self.encoder_mode not in ("per_lead", "joint"):
            raise ValueError(f"encoder_mode must be per_lead|joint, got {self.encoder_mode!r}")
        if self.init not in INIT_MODES:
            raise ValueError(f"init must be one of {INIT_MODES}, got {self.init!r}")
        if self.arch not in ("anchor", "tiny"):
            raise ValueError("arch must be anchor|tiny")
        if self.beta_schedule not in ("constant", "sigmoid"):
            raise ValueError("beta_schedule must be constant|sigmoid")
        if self.warmup_epochs >= self.epochs:
            raise ValueError("warmup_epochs must be < epochs (the anchor asserts the same)")
        if self.base_objective == "none" and self.beta != 0.0:
            raise ValueError("base_objective none has no alignment term; set beta 0")
        if self.adv_lambda_schedule not in ADV.LAMBDA_SCHEDULES:
            raise ValueError(f"adv_lambda_schedule must be one of {ADV.LAMBDA_SCHEDULES}")
        if self.adv_weight < 0 or self.adv_lambda < 0:
            raise ValueError("adv_weight and adv_lambda must be >= 0")
        if not 0.0 <= self.aug_prob <= 1.0:
            raise ValueError("aug_prob must be in [0, 1]")
        if self.recon_target not in ("augmented", "clean"):
            raise ValueError("recon_target must be augmented|clean")
        if self.adv_hidden < 1:
            raise ValueError("adv_hidden must be >= 1")

    def arch_dict(self) -> dict:
        return dict(ANCHOR_ARCH if self.arch == "anchor" else TINY_ARCH)

    def default_run_id(self) -> str:
        """S4.1: ``{name}_{mode}_b{beta}_f{fold}_s{seed}`` (``scripts/jobs/make_jobs.py``
        replicates it). S4.2 adds the sweep dimensions that ``config_sha`` hashes
        but the S4.1 id does not carry: ``_w{adv_weight}_{adv_lambda_schedule}``
        and ``_rc`` when ``recon_target`` is ``clean``."""
        if self.adversarial:
            rc = "_rc" if self.recon_target == "clean" else ""
            return (f"{self.name}_{self.encoder_mode}_b{self.beta:g}_w{self.adv_weight:g}"
                    f"_{self.adv_lambda_schedule}{rc}_f{self.outer_fold}_s{self.seed}")
        if self.data_source == "external":
            return f"{self.name}_{self.encoder_mode}_b{self.beta:g}_ext_s{self.seed}"
        if self.pretrain_pool == "all":
            return f"{self.name}_{self.encoder_mode}_b{self.beta:g}_all_s{self.seed}"
        return f"{self.name}_{self.encoder_mode}_b{self.beta:g}_f{self.outer_fold}_s{self.seed}"

    def own_fields(self) -> tuple[str, ...]:
        """The S4 own-encoder fields that differ from their defaults (hashed only then)."""
        d = asdict(self)
        return tuple(k for k in OWN_FIELDS if d[k] != OWN_DEFAULTS[k])

    def scientific(self) -> dict[str, Any]:
        """The fields that define *what* was trained (hashed into ``config_sha``).

        The adversarial fields enter only for the S4.2 arms, so every S4.1
        config keeps the ``config_sha`` it had before those fields existed."""
        d = asdict(self)
        keys = SCIENTIFIC_FIELDS + (ADVERSARIAL_FIELDS if self.adversarial else ()) + (
            PLUGIN_FIELDS if self.is_plugin else ()) + self.own_fields()
        return {k: d[k] for k in keys}

    def runtime(self) -> dict[str, Any]:
        """Everything else: where, how fast, and smoke caps (``run.json['runtime']``)."""
        d = asdict(self)
        keys = SCIENTIFIC_FIELDS + (ADVERSARIAL_FIELDS if self.adversarial else ()) + (
            PLUGIN_FIELDS if self.is_plugin else ()) + self.own_fields()
        return {k: v for k, v in d.items() if k not in keys}


#: Fields of :class:`PretrainConfig` that change the trained encoder. ``seed``
#: and ``outer_fold`` are registry columns of their own and are left out so
#: that seeds/folds of one config share a ``config_sha``.
SCIENTIFIC_FIELDS = (
    "objective", "encoder_mode", "init", "arch", "beta", "beta_schedule", "sigmoid_steepness",
    "mask_ratio", "lead_mask_min", "lead_mask_max", "mask_ratio_visible", "temperature",
    "lambda_offdiag", "projector_hidden", "lead_embed_noise", "epochs", "warmup_epochs",
    "batch_size", "base_lr", "weight_decay", "grad_clip", "amp", "include_unassigned",
)

#: ``init`` values: the shipped checkpoint, or ST-MEM's own random
#: initialisation (``random``; ``scratch`` is its older spelling, kept so the
#: unit tests and their hashes do not move).
INIT_MODES = ("good_disco", "scratch", "random", "file")

#: Where pretraining records come from (D-048).
DATA_SOURCES = ("signal_cache", "external")

#: S4 own-encoder fields, hashed only when they differ from these defaults.
OWN_FIELDS = ("data_source", "val_inner_fold", "val_fraction", "val_group_column", "init_encoder", "pretrain_pool",
              "joint_source", "joint_fraction")
OWN_DEFAULTS = {"data_source": "signal_cache", "val_inner_fold": None, "val_fraction": 0.0,
                "val_group_column": "subject_id", "init_encoder": None, "pretrain_pool": "fold",
                "joint_source": None, "joint_fraction": 0.0}

#: Added to the hash for the S4X plugin arms only (D-033).
PLUGIN_FIELDS = ("plugin", "plugin_kwargs")

#: Added to the hash for the S4.2 arms only.
ADVERSARIAL_FIELDS = (
    "base_objective", "adv_weight", "adv_lambda_schedule", "adv_lambda", "adv_hidden", "aug_prob", "recon_target",
)

FROZEN_SPLITS = REPO_ROOT / "configs" / "splits" / "frozen_splits.json"


def read_n_outer(path: Path | str = FROZEN_SPLITS) -> int:
    """``n_outer`` from the frozen split file, else ``src.data.splits.N_OUTER``."""
    p = Path(path)
    if p.exists():
        return int(json.loads(p.read_text())["n_outer"])
    from src.data.splits import N_OUTER

    return int(N_OUTER)


def load_config(path: Path | str, **overrides: Any) -> PretrainConfig:
    """YAML -> :class:`PretrainConfig`; ``overrides`` with value ``None`` are ignored."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name for f in fields(PretrainConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    raw.update({k: v for k, v in overrides.items() if v is not None})
    cfg = PretrainConfig(**raw)
    cfg.validate()
    return cfg


def config_yaml(cfg: PretrainConfig) -> str:
    return yaml.safe_dump(asdict(cfg), sort_keys=True)


def config_sha(cfg: PretrainConfig) -> str:
    """sha256 of the scientific fields only (see :data:`SCIENTIFIC_FIELDS`)."""
    return hashlib.sha256(yaml.safe_dump(cfg.scientific(), sort_keys=True).encode()).hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:  # noqa: BLE001 -- best effort outside a checkout
        return "unknown"


# --------------------------------------------------------------------------
# Schedules
# --------------------------------------------------------------------------


def lr_factor(epoch_f: float, warmup_epochs: float, epochs: float) -> float:
    """Anchor's LinearLR(start_factor 0.5) -> CosineAnnealingLR(eta_min 0), at a
    fractional epoch."""
    if warmup_epochs > 0 and epoch_f < warmup_epochs:
        return 0.5 + 0.5 * epoch_f / warmup_epochs
    t = (epoch_f - warmup_epochs) / max(epochs - warmup_epochs, 1e-9)
    return 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))


#: The window the anchor's ``SigmoidAnnealing`` was run over
#: (``chagas_config_training.py``: ``n_epochs_warmup`` 50, ``n_epochs`` 500;
#: ``AnnealingConfig`` binds start/end to exactly those). With steepness 0.02
#: the sigmoid needs ~450 epochs to go 0 -> 1, which is why it is the shape
#: that gets preserved rather than the epoch count.
ANCHOR_ANNEAL_START = 50
ANCHOR_ANNEAL_END = 500


def make_beta_schedule(cfg: PretrainConfig):
    """Returns ``beta(epoch_f)``. ``sigmoid`` is the anchor's own
    ``mm_maes.utils.SigmoidAnnealing`` (imported, not re-implemented) from 0 to
    ``cfg.beta``, with this run's ``[warmup_epochs, epochs]`` mapped linearly
    onto the anchor's ``[50, 500]`` window so ``good_disco``'s 0 -> beta curve
    is reproduced at any epoch count (at the anchor's own 500 epochs the map is
    the identity)."""
    if cfg.align_objective == "none":
        return lambda e: 0.0
    if cfg.beta_schedule == "constant":
        return lambda e: float(cfg.beta)
    ensure_mm_mae_on_path()
    from mm_maes.utils import SigmoidAnnealing

    ann = SigmoidAnnealing(
        init_beta=0.0,
        final_beta=float(cfg.beta),
        start_annealing=ANCHOR_ANNEAL_START,
        end_annealing=ANCHOR_ANNEAL_END,
        steepness=cfg.sigmoid_steepness,
    )
    span = float(cfg.epochs - cfg.warmup_epochs)
    anchor_span = float(ANCHOR_ANNEAL_END - ANCHOR_ANNEAL_START)

    def beta_at(e: float) -> float:
        t = (float(e) - cfg.warmup_epochs) / span  # 0 at end of warm-up, 1 at the last epoch
        return float(ann.get_beta_value(ANCHOR_ANNEAL_START + t * anchor_span))

    return beta_at


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------


def resolve_outer_folds(cfg: PretrainConfig, n_rows: int) -> np.ndarray:
    meta = Path(cfg.metadata_path)
    if meta.exists():
        folds = D.load_outer_folds(meta)
        if len(folds) != n_rows:
            raise ValueError(f"{meta} has {len(folds)} rows but the cache has {n_rows}")
        return folds
    if cfg.smoke_folds:
        n_outer = read_n_outer()
        warnings.warn(
            f"{meta} not found; using fold = row % {n_outer}. SMOKE ONLY -- the run is "
            "flagged smoke in run.json and must never be registered.",
            stacklevel=2,
        )
        return np.arange(n_rows) % n_outer
    raise FileNotFoundError(f"{meta}: metadata.parquet is required for fold-safe pretraining")


def split_rows(
    cfg: PretrainConfig, outer_folds: np.ndarray, usable: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(train rows, diagnostic rows), both fold-excluded, disjoint, seeded.

    ``usable`` (bool ``[N]``, from ``SignalCacheDataset.usable``) drops rows the
    cache build has not written or failed on; they hold zeros, not signals.
    """
    pool = D.pretrain_row_indices(outer_folds, cfg.outer_fold, cfg.include_unassigned)
    if usable is not None:
        usable = np.asarray(usable, dtype=bool)
        if usable.shape != outer_folds.shape:
            raise ValueError(f"usable mask has shape {usable.shape}, folds {outer_folds.shape}")
        pool = pool[usable[pool]]
        if pool.size == 0:
            raise ValueError("no usable cache rows outside the reporting fold")
    rng = np.random.default_rng(cfg.seed)
    pool = pool[rng.permutation(len(pool))]
    if cfg.max_records is not None:
        pool = pool[: cfg.max_records]
    n_diag = min(cfg.diag_batch, max(len(pool) // 10, 1))
    diag, train = pool[:n_diag], pool[n_diag:]
    if len(train) < cfg.batch_size:
        raise ValueError(f"only {len(train)} training rows for batch size {cfg.batch_size}")
    D.assert_fold_excluded(train, outer_folds, cfg.outer_fold)
    D.assert_fold_excluded(diag, outer_folds, cfg.outer_fold)
    return np.sort(train), np.sort(diag)


def carve_probe_rows(train_rows: np.ndarray, cfg: PretrainConfig) -> tuple[np.ndarray, np.ndarray]:
    """Take ``probe_batch`` rows (at most a fifth of the pool) out of the
    training rows for the in-run provenance probe's fit set. Seeded; the
    remaining training rows stay >= one batch. Returns ``(train, probe)``.

    Called for the S4.2 arms only: the S4.1 pool is left exactly as its runs
    used it, so an S4.2 arm trains on ``len(probe)`` fewer rows than the S4.1
    arm it is compared with (``run.json['n_probe_rows']``; module docstring)."""
    n_probe = min(int(cfg.probe_batch), max(len(train_rows) // 5, 0))
    if n_probe <= 0:
        return np.asarray(train_rows), np.asarray([], dtype=np.int64)
    rng = np.random.default_rng(cfg.seed + 7919)
    perm = rng.permutation(len(train_rows))
    probe, train = train_rows[perm[:n_probe]], train_rows[perm[n_probe:]]
    if len(train) < cfg.batch_size:
        raise ValueError(f"only {len(train)} training rows after carving {n_probe} probe rows")
    return np.sort(train), np.sort(probe)


# --------------------------------------------------------------------------
# Objective step
# --------------------------------------------------------------------------


def adversary_n_classes(cfg: PretrainConfig) -> int:
    return len(ADV.target_classes(cfg.objective, SA.N_CLASSES))


def build_aux(cfg: PretrainConfig, arch: dict, encoder: nn.Module | None = None) -> nn.ModuleDict:
    aux = nn.ModuleDict()
    if cfg.is_plugin:
        if encoder is None:
            raise ValueError("a plugin objective needs the encoder at construction (EMA teachers copy it)")
        aux["plugin"] = load_plugin_class(cfg.plugin)(cfg, arch, encoder, **dict(cfg.plugin_kwargs))
        return aux
    if cfg.align_objective == "projector_align":
        aux["projector"] = Projector(arch["embed_dim"], cfg.projector_hidden)
    if cfg.objective == "cross_lead_predictive":
        aux["lead_identity"] = LeadIdentity(12, arch["decoder_embed_dim"])
    if cfg.adversarial:
        aux["adversary"] = ADV.AdversaryHead(adversary_n_classes(cfg), arch["embed_dim"], cfg.adv_hidden)
    return aux


def build_synth(cfg: PretrainConfig, device, seed_offset: int = 0) -> SA.SynthAcq | None:
    """The on-device transformation family for ``adv_synth`` (None otherwise)."""
    if cfg.objective != "adv_synth":
        return None
    return SA.SynthAcq(seed=cfg.seed + seed_offset, device=device, aug_prob=cfg.aug_prob)


def objective_step(
    cfg: PretrainConfig,
    encoder: nn.Module,
    aux: nn.ModuleDict,
    x: torch.Tensor,
    beta: float,
    generator: torch.Generator,
    *,
    targets: torch.Tensor | None = None,
    progress: float = 0.0,
    synth: SA.SynthAcq | None = None,
    rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One forward for the configured objective. Returns (total loss, components).

    The S4.2 arms take ``targets`` (``adv_cohort`` / ``adv_acquisition``: the
    batch's metadata ids) or ``synth`` (``adv_synth``: draws the transformation
    and its id here), and ``progress`` in ``[0, 1]`` for the lambda schedule.
    """
    if cfg.is_plugin:
        return aux["plugin"].step(encoder, x, beta, generator, rows=rows, targets=targets, progress=progress)
    if cfg.adversarial:
        return adversarial_step(cfg, encoder, aux, x, beta, targets=targets, progress=progress, synth=synth)
    if cfg.objective == "cross_lead_predictive":
        lm = sample_lead_mask(x.shape[0], 12, cfg.lead_mask_min, cfg.lead_mask_max, generator=generator).to(x.device)
        out = cross_lead_predictive_forward(encoder, aux["lead_identity"], x, lm, cfg.mask_ratio_visible)
        loss = out["loss"]
        return loss, {
            "recon": float(loss.detach()),
            "align": 0.0,
            "recon_visible_patches": float(out["loss_visible_patches"]),
            "mean_leads_hidden": float(lm.float().sum(1).mean()),
        }
    out = anchor_masked_forward(encoder, x, cfg.mask_ratio)
    recon = out["loss"]
    if cfg.objective == "none" or beta == 0.0:
        return recon, {"recon": float(recon.detach()), "align": 0.0}
    z = mean_token_embeddings(out["tokens"]).float()
    kw: dict[str, Any] = {}
    if cfg.objective == "contrastive_align":
        kw["temperature"] = cfg.temperature
    if cfg.objective == "barlow_leads":
        kw["lambda_offdiag"] = cfg.lambda_offdiag
    with torch.autocast(device_type=x.device.type, enabled=False):
        align = alignment_loss(cfg.objective, z, projector=aux["projector"] if "projector" in aux else None, **kw)
    loss = recon + beta * align
    return loss, {"recon": float(recon.detach()), "align": float(align.detach())}


def adversarial_step(
    cfg: PretrainConfig,
    encoder: nn.Module,
    aux: nn.ModuleDict,
    x: torch.Tensor,
    beta: float,
    *,
    targets: torch.Tensor | None,
    progress: float,
    synth: SA.SynthAcq | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """``recon + beta * align(base_objective) + adv_weight * CE(adversary(GRL(pooled)), target)``."""
    x_in = x
    if cfg.objective == "adv_synth":
        if synth is None:
            raise ValueError("adv_synth needs a SynthAcq (build_synth)")
        x_in, targets = synth(x)
    if targets is None:
        raise ValueError(f"{cfg.objective} needs per-record targets")
    targets = targets.to(x.device).long()
    out = anchor_masked_forward(encoder, x_in, cfg.mask_ratio)
    recon = out["loss"]
    if cfg.objective == "adv_synth" and cfg.recon_target == "clean":
        recon = encoder.forward_loss(x, out["pred"], out["mask"])
    comps: dict[str, float] = {"recon": float(recon.detach())}
    loss = recon
    base = cfg.align_objective
    if base != "none" and beta != 0.0:
        z = mean_token_embeddings(out["tokens"]).float()
        kw: dict[str, Any] = {}
        if base == "contrastive_align":
            kw["temperature"] = cfg.temperature
        if base == "barlow_leads":
            kw["lambda_offdiag"] = cfg.lambda_offdiag
        with torch.autocast(device_type=x.device.type, enabled=False):
            align = alignment_loss(base, z, projector=aux["projector"] if "projector" in aux else None, **kw)
        loss = loss + beta * align
        comps["align"] = float(align.detach())
    else:
        comps["align"] = 0.0
    lam = ADV.lambda_at(cfg.adv_lambda_schedule, progress, cfg.adv_lambda)
    pooled = ADV.pooled_representation(out["tokens"])
    adv, acc, _ = ADV.adversary_loss(aux["adversary"], pooled, targets, lam)
    loss = loss + cfg.adv_weight * adv
    comps.update({"adv": float(adv.detach()), "adv_acc": float(acc), "adv_lambda": float(lam)})
    if cfg.objective == "adv_synth":
        comps["aug_frac"] = float((targets != 0).float().mean())
    return loss, comps


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


def effective_rank(m: torch.Tensor) -> float:
    """exp(entropy of normalised singular values) of ``m`` ``[rows, D]``
    (Roy & Vetterli 2007; RankMe uses the same quantity)."""
    s = torch.linalg.svdvals(m.float().cpu())
    p = s / s.sum().clamp_min(1e-12)
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def inter_lead_cosine(z: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Mean cosine over the 66 unordered lead pairs (batch-averaged) and the
    full ``[12, 12]`` batch-averaged cosine matrix. UNCENTRED: with the large
    offset every embedding shares, this measures the offset (D-034); see
    :func:`centred_geometry`."""
    zn = F.normalize(z.float(), dim=-1)  # [B, L, D]
    cos = torch.einsum("bid,bjd->bij", zn, zn).mean(0).cpu()  # [L, L]
    n = cos.shape[0]
    iu = torch.triu_indices(n, n, offset=1)
    return float(cos[iu[0], iu[1]].mean()), cos


def centred_geometry(z: torch.Tensor) -> dict[str, float]:
    """D-034 geometry of ``z [B, L, D]`` around its pooled (batch x lead) mean ``mu``.

    ``cos``: :func:`inter_lead_cosine` of ``z - mu``; ``share``: the share of
    the centred variance lying between the leads of one record,
    ``sum ||z_bl - mean_l z_b||^2 / sum ||z_bl - mu||^2``; ``anisotropy``:
    ``||mu||^2 / E||z - mu||^2``. The same definitions as
    ``src.compass.representation`` (``centred_interlead_cosine``,
    ``lead_specific_share``, ``anisotropy``), which centre on the training-pool
    mean; here the diagnostic batch -- itself drawn from the training pool --
    is its own centre. ``tests/test_representation.py`` checks the two agree.
    """
    z = z.detach().double().cpu()
    b, n, _ = z.shape
    mu = z.mean(dim=(0, 1))
    zc = z - mu
    total = float(zc.pow(2).sum())
    within = float((zc - zc.mean(dim=1, keepdim=True)).pow(2).sum())
    cos, _ = inter_lead_cosine(zc)
    nan = float("nan")
    return {"cos": cos, "share": within / total if total > 0 else nan,
            "anisotropy": float(mu.pow(2).sum()) / (total / (b * n)) if total > 0 else nan}


@torch.no_grad()
def representation_diagnostics(encoder: nn.Module, x: torch.Tensor) -> dict[str, Any]:
    """Probes on one batch ``x [B, 12, 2250]`` encoded at ``mask_ratio = 0``."""
    was_training = encoder.training
    encoder.eval()
    enc = encode_per_lead_tokens(encoder, x, 0.0)
    tokens = enc.tokens.float()  # [B, 12, 47, D]
    mean_emb = tokens.mean(2)
    cls_emb = tokens[:, :, 0, :]
    b, n, d = mean_emb.shape
    cos_mean, cos_mat_mean = inter_lead_cosine(mean_emb)
    cos_cls, cos_mat_cls = inter_lead_cosine(cls_emb)
    geo_mean, geo_cls = centred_geometry(mean_emb), centred_geometry(cls_emb)
    out = {
        "n_records": int(b),
        "n_tokens": int(tokens.shape[2]),
        # UNCENTRED (D-034): dominated by the shared offset; read the *_centered keys.
        "inter_lead_cos_mean_tokens": cos_mean,
        "inter_lead_cos_cls": cos_cls,
        "effective_rank_mean_tokens": effective_rank(mean_emb.reshape(b * n, d)),
        "effective_rank_cls": effective_rank(cls_emb.reshape(b * n, d)),
        "effective_rank_mean_tokens_centered": effective_rank(
            (mean_emb - mean_emb.mean(dim=(0, 1), keepdim=True)).reshape(b * n, d)
        ),
        # D-034: centred on the batch's pooled (record x lead) mean.
        "effective_rank_cls_centered": effective_rank(
            (cls_emb - cls_emb.mean(dim=(0, 1), keepdim=True)).reshape(b * n, d)
        ),
        "inter_lead_cos_mean_tokens_centered": geo_mean["cos"],
        "inter_lead_cos_cls_centered": geo_cls["cos"],
        "lead_specific_share_mean_tokens": geo_mean["share"],
        "lead_specific_share_cls": geo_cls["share"],
        "anisotropy_mean_tokens": geo_mean["anisotropy"],
        "anisotropy_cls": geo_cls["anisotropy"],
        "lead_cos_matrix_mean_tokens": cos_mat_mean.tolist(),
        "lead_cos_matrix_cls": cos_mat_cls.tolist(),
        "embedding_norm_mean_tokens": float(mean_emb.norm(dim=-1).mean()),
    }
    if was_training:
        encoder.train()
    return out


@torch.no_grad()
def _pooled_and_cls(encoder: nn.Module, x: torch.Tensor, mask_ratio: float, chunk: int = 50):
    """Frozen features of ``x [N, 12, 2250]`` (on the encoder's device) in
    chunks: ``(pooled [N, D], cls_lead_mean [N, D])`` as float32 CPU arrays."""
    pooled, cls = [], []
    for i in range(0, x.shape[0], chunk):
        enc = encode_per_lead_tokens(encoder, x[i : i + chunk], mask_ratio)
        tok = enc.tokens.float()
        pooled.append(ADV.pooled_representation(tok).cpu())
        cls.append(tok[:, :, 0, :].mean(1).cpu())
    return torch.cat(pooled).numpy(), torch.cat(cls).numpy()


@torch.no_grad()
def adversary_diagnostics(
    cfg: PretrainConfig,
    encoder: nn.Module,
    aux: nn.ModuleDict,
    x: torch.Tensor,
    targets: torch.Tensor | None,
    synth_eval: SA.SynthAcq | None,
) -> dict[str, Any]:
    """The adversary's held-out balanced accuracy (``src.eval.metrics``), at the
    training mask ratio and at full visibility. ``adv_synth`` transforms the
    batch with a *fixed-seed* family so init and final see the same targets.

    The patch mask is drawn from the global torch RNG (ST_MEM's
    ``torch.rand``); it is forked and restored around the encode so the
    diagnostic draw is the same at init and final *and* leaves the training
    mask stream untouched. Values are in-run readings, not registry metrics.
    """
    from src.eval import metrics as M

    was_training = encoder.training
    encoder.eval()
    head = aux["adversary"].eval()
    x_in = x
    if cfg.objective == "adv_synth":
        synth_eval.gen.manual_seed(synth_eval.seed)
        x_in, targets = synth_eval(x)
    if targets is None:
        raise ValueError("adversary diagnostics need targets")
    t = targets.to(x.device).long()
    t_np = t.cpu().numpy()
    out: dict[str, Any] = {"target": cfg.objective, "n": int(t.numel()),
                           "classes_present": np.unique(t_np).tolist(),
                           "chance": ADV.chance_level(t_np)}
    devices = [x.device] if x.device.type == "cuda" else []
    for tag, mr in (("train_mask_ratio", cfg.mask_ratio), ("mask_ratio_0", 0.0)):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(cfg.seed)  # the same patch-mask draw at init and final
            preds = []
            for i in range(0, x_in.shape[0], 50):
                enc = encode_per_lead_tokens(encoder, x_in[i : i + 50], mr)
                logits = head(ADV.pooled_representation(enc.tokens).float())
                preds.append(logits.argmax(1).cpu())
        p_np = torch.cat(preds).numpy()
        out[f"balanced_accuracy@{tag}"] = M.balanced_accuracy(t_np, p_np)
    if was_training:
        encoder.train()
        head.train()
    return out


def provenance_probe(
    encoder: nn.Module,
    x_fit: torch.Tensor,
    y_fit: np.ndarray,
    x_eval: torch.Tensor,
    y_eval: np.ndarray,
    *,
    seed: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    """Logistic probe of cohort id on frozen features at ``mask_ratio = 0``
    (P4's protocol, ``src.compass.p4_probes.probe``): fitted on the probe rows,
    scored on the diagnostic rows, on the pooled representation the adversary
    reads and on P4's lead-mean CLS. ``None`` entries mean a single class on
    one side (the probe is undefined)."""
    from src.compass.p4_probes import probe

    was_training = encoder.training
    encoder.eval()
    pf, cf = _pooled_and_cls(encoder, x_fit, 0.0)
    pe, ce = _pooled_and_cls(encoder, x_eval, 0.0)
    if was_training:
        encoder.train()
    out: dict[str, Any] = {"target": "source", "n_fit": int(len(y_fit)), "n_eval": int(len(y_eval))}
    for name, (a, b) in {"pooled": (pf, pe), "cls_lead_mean": (cf, ce)}.items():
        r = probe(a, y_fit, b, y_eval, target="source", seed=seed, n_bootstrap=n_bootstrap)
        out[name] = None if r is None else {
            "balanced_accuracy": r.balanced_accuracy, "ci_low": r.ci_low, "ci_high": r.ci_high,
            "chance_majority": r.chance_majority, "chance_shuffled": r.chance_shuffled,
            "classes_train": r.classes_train, "classes_test": r.classes_test,
        }
    return out


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def set_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(cfg: PretrainConfig, out_dir: Path | str | None = None) -> dict[str, Any]:
    """Run one pretraining and write the artefacts. Returns the run summary."""
    cfg.validate()
    if cfg.own_fields():
        raise ValueError(f"{cfg.own_fields()} are implemented by src.objectives.pretrain_full, not this runner")
    run_id = cfg.run_id or cfg.default_run_id()
    out = Path(out_dir) if out_dir is not None else RUNS_DIR / run_id
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; pass a fresh --run-id")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(config_yaml(cfg))

    device = torch.device(cfg.device)
    use_amp = bool(cfg.amp and device.type == "cuda")
    set_seeds(cfg.seed)

    # data -----------------------------------------------------------------
    dataset = D.SignalCacheDataset(cfg.cache_path, allow_partial=cfg.allow_partial_cache)
    outer_folds = resolve_outer_folds(cfg, len(dataset))
    train_rows, diag_rows = split_rows(cfg, outer_folds, dataset.usable)
    probe_rows = np.asarray([], dtype=np.int64)
    meta_df = None
    if cfg.adversarial:
        train_rows, probe_rows = carve_probe_rows(train_rows, cfg)
        if Path(cfg.metadata_path).exists():
            meta_df = D.load_metadata_columns(cfg.metadata_path)
            if len(meta_df) != len(dataset):
                raise ValueError(f"{cfg.metadata_path} has {len(meta_df)} rows but the cache has {len(dataset)}")
        if cfg.objective in ("adv_cohort", "adv_acquisition"):
            if meta_df is None:
                raise FileNotFoundError(f"{cfg.objective} needs {cfg.metadata_path} for its targets")
            dataset.set_targets(ADV.metadata_targets(meta_df, cfg.objective))
    loader = D.make_loader(dataset, train_rows, cfg.batch_size, cfg.seed, num_workers=cfg.num_workers,
                           pin_memory=device.type == "cuda")
    steps_per_epoch = len(loader)
    total_steps = cfg.epochs * steps_per_epoch
    if cfg.max_steps is not None:
        total_steps = min(total_steps, cfg.max_steps)
    diag_x = torch.stack([dataset[int(i)][0] for i in diag_rows]).to(device)
    diag_targets = None
    if dataset.targets is not None:
        diag_targets = torch.from_numpy(dataset.targets[diag_rows])
    probe_x = torch.stack([dataset[int(i)][0] for i in probe_rows]).to(device) if len(probe_rows) else None
    synth = build_synth(cfg, device)
    synth_eval = build_synth(cfg, device, seed_offset=1)
    source_ids = None if meta_df is None else ADV.source_targets(meta_df["source"].to_numpy())

    def extra_diagnostics() -> dict[str, Any]:
        if cfg.is_plugin:
            return {"plugin": aux["plugin"].diagnostics(encoder, diag_x)}
        if not cfg.adversarial:
            return {}
        d: dict[str, Any] = {"adversary": adversary_diagnostics(cfg, encoder, aux, diag_x, diag_targets, synth_eval)}
        if source_ids is None:
            d["provenance_probe"] = {"skipped": f"{cfg.metadata_path} not found (smoke_folds)"}
        elif probe_x is None:
            d["provenance_probe"] = {"skipped": "no probe rows (probe_batch 0 or pool too small)"}
        else:
            d["provenance_probe"] = provenance_probe(
                encoder, probe_x, source_ids[probe_rows], diag_x, source_ids[diag_rows],
                seed=cfg.seed, n_bootstrap=cfg.probe_bootstrap,
            )
        return d

    # model ----------------------------------------------------------------
    arch = cfg.arch_dict()
    encoder = build_encoder(cfg.encoder_mode, cfg.init, arch=arch, seed=cfg.seed,
                            lead_embed_noise=cfg.lead_embed_noise).to(device)
    aux = build_aux(cfg, arch, encoder).to(device)
    diag_init = {**representation_diagnostics(encoder, diag_x), **extra_diagnostics()}
    encoder.train()
    aux.train()

    params = list(encoder.parameters()) + list(aux.parameters())
    lr = cfg.base_lr * cfg.batch_size / 256.0
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
    beta_at = make_beta_schedule(cfg)
    gen = torch.Generator().manual_seed(cfg.seed)

    # loop -----------------------------------------------------------------
    log_f = (out / "train_log.jsonl").open("w")
    step = 0
    t_start = time.time()
    warm_steps = min(3, max(total_steps - 1, 0))  # so a <=3-step smoke run still times something
    timed_records, timed_seconds = 0, 0.0
    done = False
    epoch = 0
    while not done:
        loader.sampler.set_epoch(epoch)
        for batch in loader:
            t0 = time.time()
            x = batch[0].to(device, non_blocking=True)
            targets = batch[2].to(device, non_blocking=True) if len(batch) > 2 else None
            rows = batch[1]
            epoch_f = step / steps_per_epoch
            factor = lr_factor(epoch_f, cfg.warmup_epochs, cfg.epochs)
            for g in opt.param_groups:
                g["lr"] = lr * factor
            beta = beta_at(epoch_f)
            progress = step / max(total_steps - 1, 1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, comps = objective_step(cfg, encoder, aux, x, beta, gen, targets=targets,
                                             progress=progress, synth=synth, rows=rows)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            if cfg.is_plugin:
                aux["plugin"].after_optimizer_step(encoder, step=step, progress=progress)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.time() - t0
            if step >= warm_steps:
                timed_records += x.shape[0]
                timed_seconds += dt
            rec = {"step": step, "epoch": round(epoch_f, 4), "lr": lr * factor, "beta": beta,
                   "loss": float(loss.detach()), "records_per_s": x.shape[0] / max(dt, 1e-9), **comps}
            if step % cfg.log_every == 0:
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            step += 1
            if step >= total_steps:
                done = True
                break
        epoch += 1
        if epoch >= cfg.epochs:
            done = True
    log_f.close()
    train_seconds = time.time() - t_start

    # artefacts ------------------------------------------------------------
    encoder.eval()
    diag_final = {**representation_diagnostics(encoder, diag_x), **extra_diagnostics()}
    save_encoder(encoder, out / "encoder.pt", run_id=run_id, objective=cfg.objective, beta=cfg.beta,
                 seed=cfg.seed, outer_fold=cfg.outer_fold, config_sha=config_sha(cfg))
    if len(aux) > 0:
        torch.save({k: (v.state_dict_for_save() if isinstance(v, ObjectivePlugin) else v.state_dict())
                    for k, v in aux.items()}, out / "aux.pt")
    (out / "diagnostics.json").write_text(json.dumps({"init": diag_init, "final": diag_final}, indent=1))

    rps = timed_records / timed_seconds if timed_seconds > 0 else float("nan")
    est_epoch_s = RECORDS_PER_EPOCH_ESTIMATE / rps if rps == rps and rps > 0 else float("nan")
    summary = {
        "run_id": run_id,
        "out_dir": str(out),
        "git_sha": git_sha(),
        "config_sha": config_sha(cfg),
        "seed": cfg.seed,
        "outer_fold": cfg.outer_fold,
        "objective": cfg.objective,
        "plugin": cfg.plugin,
        "encoder_mode": cfg.encoder_mode,
        "beta": cfg.beta,
        "n_train_rows": int(len(train_rows)),
        "n_diag_rows": int(len(diag_rows)),
        "n_probe_rows": int(len(probe_rows)),
        "base_objective": cfg.align_objective,
        "adv_weight": cfg.adv_weight if cfg.adversarial else None,
        "adversary_classes": list(ADV.target_classes(cfg.objective, SA.N_CLASSES)) if cfg.adversarial else None,
        "cache_complete": bool(dataset.complete),
        "n_cache_rows": int(len(dataset)),
        "n_cache_usable": int(dataset.usable.sum()),
        "steps": step,
        "steps_per_epoch": steps_per_epoch,
        "epochs_completed": step / steps_per_epoch,
        "train_seconds": train_seconds,
        "records_per_s": rps,
        "records_per_epoch_estimate": RECORDS_PER_EPOCH_ESTIMATE,
        "est_seconds_per_epoch": est_epoch_s,
        "est_hours_per_epoch": est_epoch_s / 3600.0 if est_epoch_s == est_epoch_s else float("nan"),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp_bf16": use_amp,
        "torch": torch.__version__,
        "smoke": bool(
            cfg.smoke_folds or cfg.allow_partial_cache or not dataset.complete
            or cfg.max_steps is not None or cfg.max_records is not None
        ),
        "provisional": True,
        "runtime": cfg.runtime(),
        "diagnostics_final": {k: v for k, v in diag_final.items() if not k.startswith("lead_cos_matrix")},
        "diagnostics_init_adversarial": {k: diag_init[k] for k in ("adversary", "provenance_probe") if k in diag_init},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "run.json").write_text(json.dumps(summary, indent=1))
    print(
        f"[{run_id}] {step} steps, {rps:.1f} records/s on {summary['device_name']} -> "
        f"~{est_epoch_s / 60:.1f} min per epoch of {RECORDS_PER_EPOCH_ESTIMATE} records; "
        f"inter-lead cos {diag_init['inter_lead_cos_mean_tokens']:.3f} -> "
        f"{diag_final['inter_lead_cos_mean_tokens']:.3f}, effective rank "
        f"{diag_init['effective_rank_mean_tokens']:.1f} -> {diag_final['effective_rank_mean_tokens']:.1f} "
        f"(uncentred); centred CLS cos {diag_init['inter_lead_cos_cls_centered']:.3f} -> "
        f"{diag_final['inter_lead_cos_cls_centered']:.3f}, CLS lead-specific share "
        f"{diag_init['lead_specific_share_cls']:.3f} -> {diag_final['lead_specific_share_cls']:.3f}"
    )
    return summary


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="configs/objectives/<name>.yaml")
    p.add_argument("--seed", type=int)
    p.add_argument("--outer-fold", type=int, dest="outer_fold")
    p.add_argument("--device", type=str)
    p.add_argument("--beta", type=float)
    p.add_argument("--max-steps", type=int, dest="max_steps")
    p.add_argument("--max-records", type=int, dest="max_records")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, dest="batch_size")
    p.add_argument("--init", choices=list(INIT_MODES))
    p.add_argument("--arch", choices=["anchor", "tiny"])
    p.add_argument("--cache", dest="cache_path")
    p.add_argument("--metadata", dest="metadata_path")
    p.add_argument("--smoke-folds", action="store_true", default=None, dest="smoke_folds")
    p.add_argument("--allow-partial-cache", action="store_true", default=None, dest="allow_partial_cache",
                   help="train on a cache whose build has not finished (usable rows only); smoke only")
    p.add_argument("--run-id", dest="run_id")
    p.add_argument("--out-dir", dest="out_dir")
    p.add_argument("--adv-weight", type=float, dest="adv_weight", help="S4.2: weight of the adversary's CE")
    p.add_argument("--adv-lambda-schedule", choices=list(ADV.LAMBDA_SCHEDULES), dest="adv_lambda_schedule")
    p.add_argument("--adv-lambda", type=float, dest="adv_lambda")
    p.add_argument("--aug-prob", type=float, dest="aug_prob", help="adv_synth: P(record transformed)")
    p.add_argument("--base-objective", choices=list(ALIGNMENT_OBJECTIVES), dest="base_objective")
    p.add_argument("--probe-batch", type=int, dest="probe_batch")
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = vars(build_argparser().parse_args(argv))
    config_path = args.pop("config")
    out_dir = args.pop("out_dir")
    cfg = load_config(config_path, **args)
    return train(cfg, out_dir)


if __name__ == "__main__":
    main()
