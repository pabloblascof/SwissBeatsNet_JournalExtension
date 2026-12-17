"""Fine-tune the shipped ``good_disco`` encoder for Chagas detection (D-026 B).

::

    python -m src.train.finetune --config configs/finetune/<name>.yaml --seed 0 --outer-fold 0 --device cuda:0
    python -m src.train.finetune --config ... --pilot [--max-steps 200]   # inner-fold only, no registry

What is trained
---------------
Our model, unchanged in shape: one shared per-lead ``ST_MEM`` (``num_leads=1``;
the twelve leads are folded into the batch as ``[B*12, 1, 2250]`` through
``forward_encoder`` at ``mask_ratio=0``, exactly as ``src.models.anchor.encode``
does), the CLS token of each lead, and :class:`src.models.heads.EnsembleHead`
(twelve non-linear per-lead heads, logits averaged). BCE on the ensemble logit
with the anchor's balanced sampler (``1/count(class)`` weights, with
replacement) or, as an ordinary option selected by the same inner-fold rule,
natural sampling with a weighted BCE (``pos_weight``; standard practice shared
with the 2025 winning entries, D-028). No demographics, no soft labels, no
multi-layer feature aggregation, no FiLM (the author's scope, D-026 B: fine-tuning
stays inside our approach and does not replicate the published winning
recipe, PLAN.md S3.6).

What is new relative to the anchor
----------------------------------
* The last ``unfreeze_blocks`` transformer blocks (and the final LayerNorm)
  are trained; ``unfreeze_blocks = depth`` also trains the patch, positional,
  SEP and lead embeddings. ``0`` trains the head only. Frozen parameters have
  ``requires_grad=False``, so autograd builds no graph below the first
  trainable block.
* Layer-wise LR decay: block ``i`` gets ``lr_encoder * layer_decay**(depth-1-i)``,
  the embeddings ``lr_encoder * layer_decay**depth``, the final norm
  ``lr_encoder``; the head ``lr_head``. Linear warm-up from 0 over
  ``warmup_frac`` of the steps, then cosine to 0, stepped per step.
* The head is initialised from the anchor's own recipe fitted on the cached
  anchor features of the training rows (``head_init: anchor_fit`` -- linear
  probing then fine-tuning), from scratch, or from a given ``head.pt``.
* Augmentation is our own S4.2 synthesised-acquisition family
  (``src.objectives.synth_acq.SynthAcq``) applied on the GPU at training time,
  and nothing else.
* An *epoch* is ``records_per_epoch`` draws from the balanced sampler (the
  full pool is ~290k records x 12 leads; one pass through it is ~1 GPU-hour
  and 97% of it is negatives the balanced sampler would mostly skip anyway).
  Negatives and positives are redrawn every epoch.

Selection (project rules 4 and 6)
-----------------------------------
Training rows: the labelled pool ``outer_fold != k`` minus inner fold
``j = seed % n_inner``; selection rows: inner fold ``j`` of the pool. Both sets
go through :func:`src.run.assert_no_leakage` before any batch is drawn, and
the reporting fold ``k`` is read for the first time when the final feature
cache is scored. The candidates are the initial model (pretrained encoder +
initial head) and the model after every epoch; the selected one maximises the
inner-fold **P2 near-normal TPR@5%** (all inner negatives + near-normal
positives, six-label definition, as ``src.compass.p2_near_normal``) among the
candidates whose inner-fold **worst-group TPR@5%** (P5 groups and eligibility)
is at least the initial model's minus ``guard_tolerance``. All metrics go
through ``src.eval.metrics``. If no epoch passes the guard the initial model
is kept, and the log says so.

After training
--------------
``results/runs/<run_id>/encoder.pt`` (``src.objectives.model.save_encoder``)
and ``head.pt`` (``src.run.save_head``); then every row of the signal cache is
encoded with the fine-tuned encoder by ``src.data.features.build_features``
into ``data/cache/features/<run_id>/``; the reporting fold is scored from that
cache with the saved head and goes through the same battery and
``register_results`` as ``src/run.py``. Registry rows carry
``model=<run_name>`` (stable across folds and seeds so ``paper_ready`` pools
the three seeds), ``objective=finetune``, ``split=outer_fold_<k>`` and notes
``task=<task> policy=<policy>``; ``run.json`` records the encoder's run_id,
path and sha256. ``scripts/container/export_model.py`` exports such a run dir
(it holds ``encoder.pt`` itself).

A run is resumable: if ``train_done.json`` exists the training is skipped and
the saved encoder and head are reloaded; ``build_features`` resumes its own
bitmap.

S4C wave B, FTw ``ft_wise``
---------------------------
Source: ``docs/journal/S4C_IMPROVE.md`` amendments B2 and B2.1, and R6 §5 B5.
Four options; their defaults leave every earlier recipe untouched.

* ``holdout_inner_fold: 3`` -- the inner-fold-3 protocol of ``src.run``'s
  ``inner_eval_fold``. The run trains on the pool of fold k minus inner fold 3
  and scores inner fold 3 (``src.run.inner_eval_world``). The reporting fold k
  is never read. Registry split: ``outer_fold_<k>_inner3[_<suffix>]``.
* ``select: none`` -- no candidate selection and no validation rows. The
  weights after the last step are kept, and nothing outside the training rows
  is read until the scored fold is encoded.
* ``train_sources`` -- amendment B2.1, FTw on an H1 / H2 choice. The
  fine-tuning and its LP head use only training records of these sources, as
  the variant's head does.
* ``wise_alpha: a`` -- WiSE-FT (Wortsman et al. 2022). The saved encoder and
  head are ``(1 - a) * LP + a * FT``, where LP is the initial model (the
  frozen encoder with the linear-probed ``anchor_fit`` head). Tensors that did
  not train are kept bit for bit, and ``a = 0`` returns the LP model exactly.

The config key ``prelink_bulk: true`` (top level) places the run folder and the
feature cache behind symlinks in bulk storage before anything is written
(``scripts.experiments.own_encoder_queue``; author rules 2026-10-05/06).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval import metrics as M  # noqa: E402
from src.models.heads import EnsembleHead  # noqa: E402
from src.objectives import data as D  # noqa: E402
from src.objectives.model import save_encoder  # noqa: E402
from src import run as RUN  # noqa: E402

N_LEADS = 12
#: ``FinetuneConfig.select`` values.
SELECTS = ("inner", "none")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class FinetuneConfig:
    """The ``finetune:`` block of the YAML. Defaults are a moderate recipe."""

    #: ``good_disco`` (verified shipped checkpoint) or a path to a
    #: ``save_encoder`` payload / plain ST_MEM state_dict.
    init_encoder: str = "good_disco"
    #: Trainable transformer blocks from the top; 0 = head only; depth = all.
    unfreeze_blocks: int = 4
    lr_encoder: float = 1e-5
    lr_head: float = 1e-4
    layer_decay: float = 1.0
    weight_decay: float = 0.05
    epochs: int = 4
    records_per_epoch: int = 40000
    batch_size: int = 64
    warmup_frac: float = 0.1
    grad_clip: float = 1.0
    amp: bool = True
    #: ``anchor_fit`` | ``scratch`` | path to a head.pt
    head_init: str = "anchor_fit"
    #: encoder_id of the cached features ``anchor_fit`` fits on (must be the
    #: features of ``init_encoder``).
    head_init_features: str = "anchor_good_disco"
    #: HeadConfig overrides for ``anchor_fit`` (default: the anchor recipe).
    head_init_cfg: dict = field(default_factory=dict)
    dropout: float = 0.3
    #: ``balanced`` (the anchor's 1/count sampler, with replacement) or
    #: ``natural`` (uniform draws without replacement within an epoch).
    sampler: str = "balanced"
    #: BCE ``pos_weight``: ``None`` (plain BCE), a number, or ``"auto"``
    #: (n_neg / n_pos of the training rows). Weighted BCE with natural sampling
    #: is standard practice shared with the 2025 winning entries (DECISIONS.md
    #: D-028); it is an ordinary option selected by the inner-fold rule.
    pos_weight: Optional[Any] = None
    #: S4.2 synthesised-acquisition augmentation; 0 disables it.
    aug_prob: float = 0.5
    #: Selection on the inner fold.
    val_permutations: int = 100
    guard_tolerance: float = 0.02
    min_positives_per_group: int = 5
    min_negatives_per_group: int = 5
    #: Also evaluate every ``val_every_steps`` inside an epoch (0: per epoch only).
    val_every_steps: int = 0
    num_workers: int = 6
    #: Rows per forward at inference (validation, features).
    infer_batch: int = 128
    feature_batch: int = 256
    max_steps: Optional[int] = None
    # --- S4C wave B, FTw ``ft_wise`` (amendment B2, R6 B5; module docstring) ---
    #: Inner fold held out of training and scored in place of the reporting fold; ``None``: fold k is scored.
    holdout_inner_fold: Optional[int] = None
    #: ``inner``: the inner-fold candidate selection above; ``none``: no selection, the final weights.
    select: str = "inner"
    #: WiSE-FT interpolation weight of the fine-tuned model against the initial (LP) one; ``None``: off.
    wise_alpha: Optional[float] = None
    #: S4C amendment B2.1 (FTw on an H1 / H2 choice): train -- and fit the LP head -- on records of these
    #: sources only, as the variant's head does (``HeadConfig.train_sources``); ``None`` = every source.
    train_sources: Optional[list] = None

    def __post_init__(self) -> None:
        if self.select not in SELECTS:
            raise ValueError(f"unknown select {self.select!r}; one of {SELECTS}")
        if self.wise_alpha is not None and not 0.0 <= float(self.wise_alpha) <= 1.0:
            raise ValueError("wise_alpha must lie in [0, 1]")
        if self.holdout_inner_fold is not None and self.select != "none":
            raise ValueError("holdout_inner_fold needs select: none (the held-out fold is the scored one)")
        if self.train_sources is not None:
            if isinstance(self.train_sources, str) or not self.train_sources or not all(
                    isinstance(x, str) for x in self.train_sources):
                raise ValueError("train_sources must be a non-empty list of source names")
            self.train_sources = list(self.train_sources)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "FinetuneConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown finetune field(s): {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: Path | str) -> tuple[dict[str, Any], str, str, FinetuneConfig]:
    """``src.run.load_config`` (same required fields and defaults) plus the ``finetune`` block.

    ``model`` should be the run_name (stable across folds and seeds, so that
    ``paper_ready`` pools the seeds) and ``objective`` ``finetune``.
    """
    cfg, text, sha = RUN.load_config(path)
    cfg.setdefault("task", "S5.1")
    ft = FinetuneConfig.from_dict(cfg.get("finetune"))
    return cfg, text, sha, ft


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class FinetuneModel(nn.Module):
    """Shared per-lead ST_MEM -> CLS per lead -> EnsembleHead."""

    def __init__(self, encoder: nn.Module, head: EnsembleHead):
        super().__init__()
        if int(encoder.num_leads) != 1:
            raise ValueError("fine-tuning keeps the anchor's shared per-lead encoder (num_leads=1)")
        self.encoder = encoder
        self.head = head

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """``x [B, 12, 2250]`` (leads first) -> CLS ``[B, 12, D]``."""
        b, c, t = x.shape
        tok, _, _ = self.encoder.forward_encoder(x.reshape(b * c, 1, t), 0)
        return tok[:, 0, :].reshape(b, c, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def load_init_encoder(spec: str, device) -> nn.Module:
    from src.models import anchor as A

    if spec == "good_disco":
        enc = A.load_anchor_encoder(device="cpu", verify=True)
        enc.arch = {k: v for k, v in A.ANCHOR_ARCH.items() if k != "num_leads"}
    else:
        enc = A.load_encoder_from_file(RUN._resolve(spec), device="cpu")
    enc.mode = "per_lead"
    return enc.to(device)


def configure_trainable(encoder: nn.Module, k: int) -> list[dict[str, Any]]:
    """Freeze all but the top ``k`` blocks; return ``[{name, params, depth_from_top}]``.

    ``depth_from_top``: 0 for the final norm and the top block, ``depth`` for
    the embeddings. The decoder is never trained (it is unused at mask 0).
    """
    vit = encoder.encoder
    depth = int(vit.depth)
    if not 0 <= k <= depth:
        raise ValueError(f"unfreeze_blocks must be in [0, {depth}], got {k}")
    for p in encoder.parameters():
        p.requires_grad_(False)
    groups: list[dict[str, Any]] = []
    if k == 0:
        return groups
    for i in range(depth - k, depth):
        blk = getattr(vit, f"block{i}")
        ps = list(blk.parameters())
        for p in ps:
            p.requires_grad_(True)
        groups.append({"name": f"block{i}", "params": ps, "depth_from_top": depth - 1 - i})
    norm_ps = list(vit.norm.parameters())
    for p in norm_ps:
        p.requires_grad_(True)
    groups.append({"name": "norm", "params": norm_ps, "depth_from_top": 0})
    if k == depth:
        emb = [vit.pos_embedding, vit.sep_embedding, *vit.lead_embeddings, *vit.to_patch_embedding.parameters()]
        for p in emb:
            p.requires_grad_(True)
        groups.append({"name": "embeddings", "params": emb, "depth_from_top": depth})
    return groups


def param_groups(encoder_groups, head: nn.Module, ft: FinetuneConfig) -> list[dict[str, Any]]:
    out = []
    for g in encoder_groups:
        lr = ft.lr_encoder * ft.layer_decay ** g["depth_from_top"]
        out.append({"params": g["params"], "lr": lr, "base_lr": lr, "name": g["name"]})
    out.append({"params": list(head.parameters()), "lr": ft.lr_head, "base_lr": ft.lr_head, "name": "head"})
    return out


def lr_factor(step: int, total: int, warmup_frac: float) -> float:
    warm = int(round(warmup_frac * total))
    if warm > 0 and step < warm:
        return (step + 1) / warm
    t = (step - warm) / max(total - warm, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0)))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class _BatchSet(torch.utils.data.Dataset):
    """Item ``i`` = the ``i``-th index batch read from the signal memmap as ``[b, 12, 2250]``."""

    def __init__(self, cache_path: Path, n_rows: int, batches: list[np.ndarray]):
        self.cache_path, self.n_rows, self.batches = Path(cache_path), n_rows, batches
        self._mm = None

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, i: int):
        if self._mm is None:
            self._mm = D.open_signal_cache(self.cache_path, self.n_rows)
        idx = self.batches[i]
        order = np.argsort(idx, kind="stable")
        block = np.asarray(self._mm[idx[order]], dtype=np.float32)  # sorted read
        out = np.empty_like(block)
        out[order] = block
        return torch.from_numpy(np.ascontiguousarray(out.transpose(0, 2, 1))), torch.from_numpy(idx)


def _loader(cache_path, n_rows, batches, num_workers):
    return torch.utils.data.DataLoader(_BatchSet(cache_path, n_rows, batches), batch_size=None,
                                       shuffle=False, num_workers=num_workers,
                                       persistent_workers=False, pin_memory=torch.cuda.is_available())


def epoch_draws(labels: np.ndarray, n_draws: int, gen: torch.Generator, sampler: str) -> np.ndarray:
    if sampler == "balanced":
        return balanced_epoch(labels, n_draws, gen)
    if sampler == "natural":
        n = len(labels)
        reps = -(-int(n_draws) // n)
        perm = torch.cat([torch.randperm(n, generator=gen) for _ in range(reps)])
        return perm[: int(n_draws)].numpy()
    raise ValueError(f"unknown sampler {sampler!r}")


def resolve_pos_weight(pw, labels: np.ndarray) -> Optional[float]:
    if pw is None:
        return None
    if pw == "auto":
        pos = int(labels.sum())
        return float((len(labels) - pos) / max(pos, 1))
    return float(pw)


def balanced_epoch(labels: np.ndarray, n_draws: int, gen: torch.Generator) -> np.ndarray:
    """The anchor's balanced sampler: ``1/count(class)`` weights, with replacement."""
    counts = np.bincount(labels.astype(np.int64), minlength=2).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"balanced sampling needs both classes; counts {counts.tolist()}")
    w = torch.from_numpy((1.0 / counts)[labels.astype(np.int64)])
    return torch.multinomial(w, int(n_draws), replacement=True, generator=gen).numpy()


def plan_rows(meta: pd.DataFrame, k: int, seed: int, usable: np.ndarray, select: str = "inner",
              train_sources: Optional[list] = None) -> dict[str, np.ndarray]:
    """``train`` / ``val`` (inner fold ``seed % n_inner`` of the pool) / ``test`` / ``pool`` rows.
    ``select='none'`` (FTw): no validation rows, the whole pool trains. ``train_sources`` (B2.1) keeps only
    training rows of those sources; the LP head (``init_head``) is fitted on the same restricted rows."""
    outer = meta["outer_fold"].to_numpy()
    inner = meta["inner_fold"].to_numpy()
    labelled = meta["label"].notna().to_numpy() & np.asarray(usable, dtype=bool)
    n_inner = int(meta.attrs.get("n_inner", 4))
    j = seed % n_inner
    pool = labelled & (outer != k) & (outer >= 0)
    if select == "none":
        val = np.zeros(len(meta), dtype=bool)
        train = pool
    else:
        val = pool & (inner == j)
        train = pool & (inner != j)
    if train_sources is not None:
        train = train & meta["source"].isin(list(train_sources)).to_numpy()
    RUN.assert_no_leakage(outer[train], k, "training")
    RUN.assert_no_leakage(outer[val], k, "selection")
    return {"train": np.flatnonzero(train), "val": np.flatnonzero(val),
            "test": np.flatnonzero(meta["label"].notna().to_numpy() & (outer == k)),
            "pool": np.flatnonzero(pool), "inner_fold": np.array([j])}


class DirectAnchorCleaning:
    """Drop-in for ``synth_acq.AnchorCleaning`` that filters rare lengths directly.

    ``AnchorCleaning`` builds a dense ``[n, n]`` operator per support length by
    pushing the identity through scipy (~0.3 s each) and keeps 8 of them. The
    training corpora have two dominant support lengths (1834 and 2250 samples,
    97.7% of records) and ~1500 rare ones, so with batch 64 about one rare
    record per step rebuilds an operator and the step time triples (measured:
    ~310 -> ~105 rec/s). The operator is linear and defined as those very scipy
    calls, so for lengths outside ``operator_lengths`` this applies them to the
    perturbation itself (float64, CPU) -- the same numbers up to rounding
    (asserted in ``tests/test_finetune.py``) at a cost of ~1 ms per record.
    """

    def __init__(self, operator_lengths=(1834, 2250)):
        from src.objectives import synth_acq as SA

        self.SA = SA
        self.dense = SA.AnchorCleaning(max_cached=len(operator_lengths) + 2)
        self.operator_lengths = {int(n) for n in operator_lengths}
        import scipy.signal as sps

        self.sps = sps
        self.sos = sps.butter(SA.CLEAN_HP_ORDER, SA.CLEAN_HP_HZ, btype="highpass", fs=SA.FS, output="sos")
        self.ma = np.ones(int(SA.FS / SA.CLEAN_POWERLINE_HZ))

    def clean_np(self, seg: np.ndarray) -> np.ndarray:
        """``seg [..., n]`` float64 -> cleaned along the last axis (== operator @ seg)."""
        y = self.sps.sosfiltfilt(self.sos, seg, axis=-1)
        return self.sps.filtfilt(self.ma, [float(len(self.ma))], y, axis=-1, method="pad")

    def __call__(self, d: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        SA = self.SA
        first, length = SA.support_bounds(m)
        keys = torch.stack([first, length], 1).unique(dim=0).tolist()
        out = torch.zeros_like(d)
        with torch.autocast(device_type=d.device.type, enabled=False):
            for f, n in keys:
                rows = ((first == f) & (length == n)).nonzero(as_tuple=True)[0]
                seg = d[rows, :, f:f + n].float()
                if n < SA.MIN_CLEAN_LEN:
                    out[rows, :, f:f + n] = seg.to(out.dtype)
                elif n in self.operator_lengths:
                    out[rows, :, f:f + n] = (seg @ self.dense.operator(n, d.device).T).to(out.dtype)
                else:
                    c = self.clean_np(seg.detach().cpu().double().numpy())
                    out[rows, :, f:f + n] = torch.from_numpy(np.ascontiguousarray(c)).to(device=d.device, dtype=out.dtype)
        return out


# ---------------------------------------------------------------------------
# Inference and selection metrics
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_rows(model: FinetuneModel, cache_path, n_rows, rows: np.ndarray, device, batch: int,
                 amp: bool, num_workers: int = 4) -> np.ndarray:
    """Ensemble logits for ``rows`` of the signal cache (in ``rows`` order)."""
    model.eval()
    batches = [rows[i:i + batch] for i in range(0, len(rows), batch)]
    out = np.empty(len(rows), dtype=np.float32)
    pos = 0
    use_amp = bool(amp and torch.device(device).type == "cuda")
    for x, _ in _loader(cache_path, n_rows, batches, num_workers):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
        out[pos:pos + len(x)] = logits.float().cpu().numpy()
        pos += len(x)
    return out


def selection_metrics(val_meta: pd.DataFrame, logits: np.ndarray, ft: FinetuneConfig) -> dict[str, Any]:
    """Inner-fold P2 near-normal TPR@5% (selection), worst-group TPR@5% (guard), plus logging metrics."""
    from src.compass.p2_near_normal import partition
    from src.compass.p5_worst_group import eligible_mask, groups as p5_groups

    labels = val_meta["label"].to_numpy(dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    perm = int(ft.val_permutations)
    out: dict[str, Any] = {
        "tpr_at_5": M.challenge_score(labels, logits, num_permutations=perm),
        "auroc": M.auroc(labels, logits),
    }
    part = partition(val_meta, "six")
    m = part.eval_near_normal
    out["n_near_normal_pos"] = int(part.near_normal_pos.sum())
    out["p2_near_normal_tpr_at_5"] = (M.challenge_score(labels[m], logits[m], num_permutations=perm)
                                      if part.near_normal_pos.sum() >= ft.min_positives_per_group else float("nan"))
    ma = part.eval_abnormal
    out["p2_abnormal_tpr_at_5"] = (M.challenge_score(labels[ma], logits[ma], num_permutations=perm)
                                   if part.abnormal_pos.sum() >= ft.min_positives_per_group else float("nan"))
    grp = p5_groups(val_meta)
    keep, counts = eligible_mask(labels, grp, min_positives=ft.min_positives_per_group,
                                 min_negatives=ft.min_negatives_per_group)
    if keep.any():
        from functools import partial
        fn = partial(M.challenge_score, num_permutations=perm)
        worst, name, per_group = M.worst_group(labels[keep], logits[keep], grp[keep], metric=fn,
                                               min_positives=ft.min_positives_per_group)
        out["worst_group_tpr_at_5"] = float(worst)
        out["worst_group"] = None if name is None else str(name)
    else:
        out["worst_group_tpr_at_5"] = float("nan")
        out["worst_group"] = None
    out["n_eligible_groups"] = int(counts["n_eligible"])
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in out.items()}


def select_candidate(history: list[dict[str, Any]], tol: float) -> tuple[int, dict[str, Any]]:
    """Index into ``history`` (entry 0 = initial model) of the selected candidate.

    Max P2 near-normal among candidates with worst-group >= initial - ``tol``;
    ties go to the earlier candidate. The initial model always qualifies.
    """
    base_wg = history[0]["metrics"]["worst_group_tpr_at_5"]
    best, best_i = -math.inf, 0
    eligible = []
    for i, h in enumerate(history):
        wg = h["metrics"]["worst_group_tpr_at_5"]
        ok = i == 0 or not (np.isfinite(base_wg) and np.isfinite(wg)) or wg >= base_wg - tol
        if np.isfinite(base_wg) and not np.isfinite(wg) and i > 0:
            ok = False
        eligible.append(bool(ok))
        s = h["metrics"]["p2_near_normal_tpr_at_5"]
        s = -math.inf if not np.isfinite(s) else s
        if ok and s > best:
            best, best_i = s, i
    return best_i, {"eligible": eligible, "baseline_worst_group": base_wg, "tolerance": tol}


# ---------------------------------------------------------------------------
# Head initialisation
# ---------------------------------------------------------------------------


def init_head(ft: FinetuneConfig, cfg: dict[str, Any], meta: pd.DataFrame, rows: dict[str, np.ndarray],
              emb_dim: int, seed: int, device) -> tuple[EnsembleHead, dict[str, Any]]:
    torch.manual_seed(seed)
    if ft.head_init == "scratch":
        return EnsembleHead(n_leads=N_LEADS, emb_dim=emb_dim, kind="non_linear", dropout=ft.dropout), {"head_init": "scratch"}
    if ft.head_init == "anchor_fit":
        from src.train.head import HeadConfig, fit_head

        feats = RUN.open_features(cfg["features_root"], ft.head_init_features, "cls")
        if feats.shape[0] != len(meta):
            raise ValueError(f"{ft.head_init_features} has {feats.shape[0]} rows, metadata {len(meta)}")
        RUN.check_records_hash(meta, RUN.feature_meta(cfg["features_root"], ft.head_init_features))
        hcfg = HeadConfig.from_dict({"kind": "non_linear", "dropout": ft.dropout, **ft.head_init_cfg})
        y = meta["label"].to_numpy()[rows["train"]].astype(int)
        t0 = time.time()
        head, log = fit_head(RUN._RowView(feats, rows["train"]), y, hcfg, seed, device)
        return head.cpu(), {"head_init": "anchor_fit", "features": ft.head_init_features,
                            "head_cfg": hcfg.to_dict(), "seconds": time.time() - t0,
                            "train_loss": log.get("train_loss")}
    blob = torch.load(RUN._resolve(ft.head_init), map_location="cpu", weights_only=True)
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    head = EnsembleHead(n_leads=N_LEADS, emb_dim=emb_dim, kind="non_linear", dropout=ft.dropout)
    head.load_state_dict(state, strict=True)
    return head, {"head_init": str(ft.head_init)}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(model: FinetuneModel, ft: FinetuneConfig, meta: pd.DataFrame, rows: dict[str, np.ndarray],
          cache_path: Path, n_rows: int, seed: int, device, log_path: Optional[Path] = None,
          verbose: bool = True) -> dict[str, Any]:
    """Fine-tune ``model`` in place and leave it holding the selected candidate."""
    device = torch.device(device)
    use_amp = bool(ft.amp and device.type == "cuda")
    labels_all = meta["label"].to_numpy()
    y_train = labels_all[rows["train"]].astype(np.int64)
    val_meta = meta.iloc[rows["val"]].reset_index(drop=True)
    enc_groups = configure_trainable(model.encoder, ft.unfreeze_blocks)
    groups = param_groups(enc_groups, model.head, ft)
    opt = torch.optim.AdamW(groups, weight_decay=ft.weight_decay)
    steps_per_epoch = max(ft.records_per_epoch // ft.batch_size, 1)
    total = ft.epochs * steps_per_epoch
    if ft.max_steps is not None:
        total = min(total, int(ft.max_steps))
    pos_weight = resolve_pos_weight(ft.pos_weight, y_train)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=None if pos_weight is None else torch.tensor(pos_weight, device=device))
    gen = torch.Generator().manual_seed(seed)
    synth = None
    if ft.aug_prob > 0:
        from src.objectives.synth_acq import SynthAcq
        synth = SynthAcq(seed=seed, device=device, aug_prob=ft.aug_prob)
        synth.cleaning = DirectAnchorCleaning()
    n_trainable = sum(p.numel() for g in groups for p in g["params"])
    log_f = open(log_path, "w") if log_path is not None else None

    def evaluate(tag: str, step: int) -> dict[str, Any]:
        t = time.time()
        logits = predict_rows(model, cache_path, n_rows, rows["val"], device, ft.infer_batch, ft.amp,
                              num_workers=ft.num_workers)
        mets = selection_metrics(val_meta, logits, ft)
        rec = {"tag": tag, "step": step, "metrics": mets, "seconds": time.time() - t}
        if verbose:
            print(f"[finetune] {tag} step {step}: p2nn={mets['p2_near_normal_tpr_at_5']:.4f} "
                  f"wg={mets['worst_group_tpr_at_5']:.4f} tpr={mets['tpr_at_5']:.4f} "
                  f"auroc={mets['auroc']:.4f} ({rec['seconds']:.0f}s)", flush=True)
        if log_f:
            log_f.write(json.dumps({"eval": rec}) + "\n")
            log_f.flush()
        return rec

    selecting = ft.select != "none"
    history = [evaluate("init", 0)] if selecting else []
    states = [_snapshot(model)]  # the initial (LP) model: a candidate, and WiSE's anchor point
    epoch_losses: list[float] = []
    step, epoch = 0, 0
    t_train, timed_rec, timed_s = 0.0, 0, 0.0
    done = False
    while not done:
        order = epoch_draws(y_train, steps_per_epoch * ft.batch_size, gen, ft.sampler)
        batches = [rows["train"][order[i * ft.batch_size:(i + 1) * ft.batch_size]] for i in range(steps_per_epoch)]
        lab = {int(r): float(labels_all[r]) for r in np.unique(np.concatenate(batches))}
        model.train()
        running, seen = 0.0, 0
        for x, idx in _loader(cache_path, n_rows, batches, ft.num_workers):
            t0 = time.time()
            x = x.to(device, non_blocking=True)
            y = torch.tensor([lab[int(i)] for i in idx.tolist()], dtype=torch.float32, device=device)
            if synth is not None:
                x, _ = synth(x)
            fac = lr_factor(step, total, ft.warmup_frac)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * fac
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ft.grad_clip and ft.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], ft.grad_clip)
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.time() - t0
            t_train += dt
            if step >= 5:
                timed_rec += len(x)
                timed_s += dt
            running += float(loss.detach()) * len(x)
            seen += len(x)
            if log_f and step % 20 == 0:
                log_f.write(json.dumps({"step": step, "epoch": epoch, "loss": float(loss.detach()),
                                        "lr_factor": fac, "records_per_s": len(x) / max(dt, 1e-9)}) + "\n")
                log_f.flush()
            step += 1
            if selecting and ft.val_every_steps and step % ft.val_every_steps == 0 and step % steps_per_epoch != 0:
                history.append(evaluate(f"epoch{epoch}_step{step}", step))
                states.append(_snapshot(model))
                model.train()
            if step >= total:
                done = True
                break
        if verbose:
            rps = timed_rec / timed_s if timed_s else float("nan")
            print(f"[finetune] epoch {epoch} steps {step}/{total} loss {running / max(seen, 1):.4f} "
                  f"{rps:.1f} rec/s", flush=True)
        epoch_losses.append(running / max(seen, 1))
        if selecting:
            history.append(evaluate(f"epoch{epoch}", step))
            states.append(_snapshot(model))
            history[-1]["train_loss"] = running / max(seen, 1)
        elif log_f:
            log_f.write(json.dumps({"epoch_end": epoch, "step": step, "train_loss": epoch_losses[-1]}) + "\n")
            log_f.flush()
        epoch += 1
        if epoch >= ft.epochs:
            done = True
    if log_f:
        log_f.close()
    if selecting:
        sel, detail = select_candidate(history, ft.guard_tolerance)
        _restore(model, states[sel])
        sel_tag, sel_metrics = history[sel]["tag"], history[sel]["metrics"]
    else:
        sel, detail, sel_tag, sel_metrics = None, {"select": "none"}, "final", None
    wise = None
    if ft.wise_alpha is not None:  # WiSE-FT against the initial (LP) model
        ft_state = _snapshot(model)
        model.load_state_dict(wise_state(states[0], ft_state, float(ft.wise_alpha)), strict=True)
        wise = {"alpha": float(ft.wise_alpha), "n_tensors_interpolated": int(sum(
            1 for k_ in ft_state if not torch.equal(states[0][k_], ft_state[k_])))}
        sel_tag = f"wise{float(ft.wise_alpha):g}_{sel_tag}"
    model.eval()
    rps = timed_rec / timed_s if timed_s else float("nan")
    return {"history": history, "selected": sel, "selected_tag": sel_tag, "wise": wise,
            "epoch_train_loss": epoch_losses,
            "selected_metrics": sel_metrics, "selection": detail, "steps": step,
            "steps_per_epoch": steps_per_epoch, "total_steps": total, "train_seconds": t_train,
            "records_per_s": rps, "n_trainable_params": int(n_trainable),
            "n_train": int(len(rows["train"])), "n_train_pos": int(y_train.sum()),
            "n_val": int(len(rows["val"])), "n_val_pos": int(np.nansum(labels_all[rows["val"]])),
            "amp_bf16": use_amp, "sampler": ft.sampler, "pos_weight": pos_weight,
            "pos_weight_note": (None if pos_weight is None else
                                "weighted BCE: standard practice shared with the 2025 winning entries (D-028)"),
            "param_groups": [{"name": g["name"], "lr": g["base_lr"]} for g in groups]}


def wise_state(lp: dict[str, torch.Tensor], ft: dict[str, torch.Tensor], alpha: float) -> dict[str, torch.Tensor]:
    """``(1 - alpha) * lp + alpha * ft`` per tensor (WiSE-FT). A tensor equal in both is kept bit for bit,
    ``alpha = 0`` returns ``lp`` and ``alpha = 1`` returns ``ft`` exactly; non-float tensors must agree."""
    if set(lp) != set(ft):
        raise ValueError("LP and fine-tuned state dicts hold different tensors")
    out = {}
    for k, a in lp.items():
        b = ft[k].to(device=a.device)
        if torch.equal(a, b) or alpha == 0.0:
            out[k] = a.clone()
        elif alpha == 1.0:
            out[k] = b.clone()
        elif torch.is_floating_point(a):
            out[k] = ((1.0 - alpha) * a.double() + alpha * b.double()).to(a.dtype)
        else:
            raise ValueError(f"non-float tensor {k!r} differs between the LP and fine-tuned models")
    return out


def _snapshot(model: FinetuneModel) -> dict[str, torch.Tensor]:
    """CPU copy of the trainable state (encoder + head); frozen tensors are shared, not copied."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def _restore(model: FinetuneModel, state: dict[str, torch.Tensor]) -> None:
    model.load_state_dict(state, strict=True)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _world(cfg: dict[str, Any]) -> pd.DataFrame:
    meta = RUN.load_world(cfg)
    labelled = RUN.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    return meta


def run(config_path: Path | str, seed: int, outer_fold: Optional[int] = None, device: str = "cpu",
        pilot: bool = False, max_steps: Optional[int] = None, force: bool = False, verbose: bool = True,
        run_id: Optional[str] = None) -> dict[str, Any]:
    """Fine-tune, save, encode, score and register one (config, fold, seed).

    ``pilot=True`` stops after training and selection: nothing is written to
    the registry, no features are built and the reporting fold is never read.
    """
    t0 = time.time()
    cfg, text, config_sha, ft = load_config(config_path)
    if max_steps is not None:
        ft.max_steps = int(max_steps)
    k = int(cfg.get("outer_fold", 0) if outer_fold is None else outer_fold)
    run_id = run_id or (f"{cfg['run_name']}_f{k}_s{seed}" + ("_pilot" if pilot else ""))
    run_dir = RUN._resolve(cfg["results_root"]) / run_id
    registry_path = RUN._resolve(cfg["registry_path"]) if cfg.get("registry_path") else None
    cache_path = RUN._resolve(cfg.get("signals", "data/cache/signals_250hz.f32"))

    prior = None if pilot else RUN.existing_run(run_dir, run_id, registry_path)
    supersede_note = None
    if prior is not None:
        if not force:
            raise RUN.ExistingRunError(f"{run_id} already exists (first registered {prior}); pass --force")
        supersede_note = f"supersedes {run_id} registered {prior}"

    meta = _world(cfg)
    if ft.holdout_inner_fold is not None:  # FTw: inner fold j of fold k's pool is scored, fold k removed
        meta = RUN.inner_eval_world(meta, k, int(ft.holdout_inner_fold))
    n_rows, complete, usable = D.cache_status(cache_path)
    if n_rows != len(meta):
        raise ValueError(f"signal cache has {n_rows} rows, metadata {len(meta)}")
    if not complete:
        raise ValueError(f"{cache_path} is incomplete")
    rows = plan_rows(meta, k, seed, usable, select=ft.select, train_sources=ft.train_sources)
    if cfg.get("prelink_bulk") and not pilot:  # author rules: bulky outputs behind symlinks, never the user volume
        from scripts.experiments.own_encoder_queue import link_features, link_run_dir

        link_run_dir(run_id)
        link_features(run_id)
    torch.manual_seed(seed)
    np.random.seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    device_t = torch.device(device)

    done_path = run_dir / "train_done.json"
    if done_path.is_file() and (run_dir / "encoder.pt").is_file() and (run_dir / "head.pt").is_file():
        train_info = json.loads(done_path.read_text())
        encoder = load_init_encoder(str(run_dir / "encoder.pt"), device_t)
        head = EnsembleHead(n_leads=N_LEADS, emb_dim=int(encoder.encoder.width), kind="non_linear", dropout=ft.dropout)
        head.load_state_dict(torch.load(run_dir / "head.pt", map_location="cpu", weights_only=True)["state_dict"])
        model = FinetuneModel(encoder, head.to(device_t)).eval()
        if verbose:
            print(f"[finetune] {run_id}: training already done; resuming at features/scoring", flush=True)
    else:
        encoder = load_init_encoder(ft.init_encoder, device_t)
        head, head_info = init_head(ft, cfg, meta, rows, int(encoder.encoder.width), seed, device_t)
        model = FinetuneModel(encoder, head.to(device_t))
        train_info = train(model, ft, meta, rows, cache_path, n_rows, seed, device_t,
                           log_path=run_dir / "train_log.jsonl", verbose=verbose)
        train_info.update(head_init=head_info, finetune=ft.to_dict(),
                          inner_fold=None if ft.select == "none" else int(rows["inner_fold"][0]),
                          holdout_inner_fold=ft.holdout_inner_fold, outer_fold=k, seed=seed, pilot=pilot,
                          n_train_by_source={str(a): int(b) for a, b in
                                             meta.iloc[rows["train"]]["source"].value_counts().sort_index().items()},
                          device_name=torch.cuda.get_device_name(device_t) if device_t.type == "cuda" else "cpu")
        (run_dir / "config.yaml").write_text(text, encoding="utf-8")
        if not pilot:
            save_encoder(model.encoder, run_dir / "encoder.pt", run_id=run_id, objective="finetune",
                         seed=int(seed), outer_fold=int(k), config_sha=config_sha)
            RUN.save_head(run_dir, model.head, "non_linear", "cls")
        done_path.write_text(json.dumps(train_info, indent=1, default=float))
    if pilot:
        summary = {"run_id": run_id, "pilot": True, "seconds_total": time.time() - t0, **{
            k_: train_info[k_] for k_ in ("selected", "selected_tag", "selected_metrics", "records_per_s",
                                          "train_seconds", "steps", "n_train", "n_val")}}
        if verbose:
            print(json.dumps(summary, indent=1, default=float))
        return summary

    # --- features for every row with the fine-tuned encoder --------------
    from src.data import features as F
    from src.models import anchor as A

    fdir = RUN._resolve(cfg["features_root"]) / run_id
    enc_sha = A.sha256_of_file(run_dir / "encoder.pt")
    fm = RUN.feature_meta(cfg["features_root"], run_id)
    if not fm.get("complete") or fm.get("sha256") != enc_sha:
        if fm and fm.get("sha256") not in (None, enc_sha):
            raise RuntimeError(f"{fdir} was built from another encoder ({fm.get('sha256')}); delete it first")
        t_feat = time.time()
        model.encoder.eval()
        F.build_features(run_id, cache_path, fdir, device=device_t, batch_size=ft.feature_batch,
                         encoder=model.encoder, encoder_sha256=enc_sha)
        train_info["feature_seconds"] = time.time() - t_feat
    feats = RUN.open_features(cfg["features_root"], run_id, "cls")
    if feats.shape[0] != len(meta):
        raise ValueError("feature cache / metadata row mismatch")
    records_check = RUN.check_records_hash(meta, RUN.feature_meta(cfg["features_root"], run_id))

    # --- score the reporting fold (first read of fold k) ------------------
    from src.train.head import predict_head

    head = model.head.cpu().eval()
    scores = predict_head(head, RUN._RowView(feats, rows["test"]), "cpu")
    scores_by_record = pd.Series(scores.astype(float), index=meta["record"].to_numpy()[rows["test"]])
    ev = cfg["eval"]
    n_bootstrap = int(ev.get("n_bootstrap", 1000))
    ci_perm = int(ev.get("ci_permutations", 16))
    point_perm = int(ev.get("point_permutations", 10**4))
    interior_perm = int(ev.get("interior_point_permutations", 10**3))
    n_jobs = int(ev.get("n_jobs", 1))
    metrics = tuple(ev.get("metrics", ("tpr_at_5", "auroc", "auprc")))
    inner_mask = np.zeros(len(meta), dtype=bool)
    inner_mask[rows["pool"]] = True
    from src.compass.battery import run_battery

    # Training-pool scores: the container's threshold and the S1.8 DA_* offset (never fold k).
    train_scores = predict_head(head, RUN._RowView(feats, rows["train"]), "cpu")
    results = run_battery(run_dir, meta, scores_by_record, feats, inner_mask, seed=seed,
                          n_bootstrap=n_bootstrap, ci_permutations=ci_perm,
                          point_permutations=interior_perm, n_jobs=n_jobs,
                          p3_replicates=int(ev.get("p3_replicates", 5)),
                          p3_prevalence=float(ev.get("p3_prevalence", 0.02)),
                          p4_max_train=int(ev.get("p4_max_train", 20000)),
                          train_scores_by_record=pd.Series(train_scores.astype(float),
                                                           index=meta["record"].to_numpy()[rows["train"]]))
    from src.eval import report
    from src.eval import registry as R

    report.write_predictions(run_dir, f"train_pool_f{k}", RUN._pred_frame(meta, rows["train"], train_scores))
    common = dict(model=str(cfg["model"]), objective=str(cfg["objective"]), beta=cfg["beta"],
                  split=f"outer_fold_{k}"
                  + (f"_inner{int(ft.holdout_inner_fold)}" if ft.holdout_inner_fold is not None else "")
                  + (f"_{cfg['split_suffix']}" if cfg.get("split_suffix") else ""),
                  seed=seed, config_sha=config_sha, provisional=bool(cfg["provisional"]))
    git = R.git_sha()
    notes = " ".join(x for x in (supersede_note, f"task={cfg['task']}", f"policy={cfg['label_policy']}",
                                 f"encoder={run_id}") if x)
    written = RUN.register_results(run_id, run_dir, results, common, metrics=metrics, n_bootstrap=n_bootstrap,
                                   ci_permutations=ci_perm, point_permutations=point_perm,
                                   interior_point_permutations=interior_perm, n_jobs=n_jobs,
                                   registry_path=registry_path, git_sha=git, notes=notes)
    summary = {
        "run_id": run_id, "config_sha": config_sha, "seed": seed, "outer_fold": k,
        "inner_fold": None if ft.select == "none" else int(rows["inner_fold"][0]),
        "inner_eval_fold": ft.holdout_inner_fold, "n_train": int(len(rows["train"])),
        "n_val": int(len(rows["val"])), "n_test": int(len(rows["test"])),
        "n_test_pos": int(np.nansum(meta["label"].to_numpy()[rows["test"]])),
        "records_check": records_check, "git_sha": git, "timestamp": R.utc_now(),
        "seconds_total": time.time() - t0, "n_registry_rows": len(written),
        "eval_sets": sorted({r["eval_set"] for r in written}),
        "encoder": {"id": run_id, "feature_kind": "cls", "sha256": enc_sha,
                    "path": str((run_dir / "encoder.pt").relative_to(REPO_ROOT))
                    if (run_dir / "encoder.pt").resolve().is_relative_to(REPO_ROOT) else str(run_dir / "encoder.pt"),
                    "init": ft.init_encoder},
        "head_file": "head.pt", "train_preds": f"preds_train_pool_f{k}.parquet",
        "finetune": {k_: v for k_, v in train_info.items() if k_ != "history"},
        "supersedes": prior if force else None,
    }
    report.write_run_json(run_dir, summary)
    if verbose:
        print(f"[finetune] {run_id}: {len(written)} registry rows, {summary['seconds_total'] / 3600:.2f} h", flush=True)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outer-fold", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--pilot", action="store_true", help="train + inner-fold selection only; no registry")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    run(a.config, a.seed, a.outer_fold, a.device, pilot=a.pilot, max_steps=a.max_steps, force=a.force,
        verbose=not a.quiet, run_id=a.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
