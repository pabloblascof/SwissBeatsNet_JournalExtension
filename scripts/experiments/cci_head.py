"""S4X wave 0, CCI: class-conditional nuisance invariance at the last layer (R5 Arm 1).

::

    python -m scripts.experiments.cci_head --config configs/s4x/cci.yaml --config configs/s4x/cci_demo.yaml \\
        --outer-fold 0 --seeds 0,1,2 --device cuda:0 [--eval-workers 3] [--force]

What
----
The anchor's head (``EnsembleHead``: twelve per-lead MLPs on the frozen CLS
features, logits averaged; optionally + demographics, D-028), fitted on
cached features with the anchor's recipe (one epoch, AdamW, balanced
sampler, batch 100; ``configs/anchor_rebaseline.yaml``) and two changes that
target the record-duration shortcut (D-035, F2) and source provenance
without asking for the wrong invariance (Veitch et al., NeurIPS 2021,
Thm 3.2). Chagas -> ECG is anti-causal and the source-label link comes from
curation, so the right signature is ``f(X) ⊥ Z | Y``, not ``f(X) ⊥ Z``.

(a) **NuRD reweighting** (Puli et al., arXiv:2107.00520, reweighting step).
    Inside CODE-15% each record is weighted by ``p(y) p(d) / p(y, d)`` with
    ``d`` its duration format (``< 8 s`` padded, ``>= 8 s``). Probabilities
    are counted on the fitting rows only. In the weighted pool the label is
    independent of the format within CODE-15%, and each class keeps its
    total CODE-15% weight. The weights enter the anchor's balanced sampler:
    a row is drawn with probability ``w_i / W_{y_i}``, where ``W_y`` is class
    ``y``'s total weight, so the classes stay 50/50. PTB-XL and SaMi-Trop
    keep weight 1. With ``d = (source, format)`` over the whole pool, both
    are degenerate cells (``p(y | d) = 1``). There the formula would give
    SaMi-Trop positives the weight ``p(y=1) ~ 0.03``, all but deleting them,
    and still could not make the label independent of source, because the
    empty cells cannot be filled. That is NuRD's "degenerate p(y|z)" case,
    which R5 flags as valid for duration within CODE-15%, not for source.
    Source is handled by (b), which conditions on the class and is
    well-posed.
(b) **Conditional MMD** on the head logits. The penalty is
    ``lambda * sum MMD^2_u(logit | Y=y, Z=z1 ; logit | Y=y, Z=z2)`` over
    every pair of nuisance groups ``Z = (source, format)`` present within a
    class: negatives CODE<8 / CODE>=8 / PTB-XL; positives CODE<8 / CODE>=8 /
    SaMi<8 / SaMi>=8. The kernel is a Gaussian RBF whose bandwidth is the
    median heuristic over the class's pooled logits in the step (detached),
    shared by that class's pairs. Each optimiser step also draws a stratified
    batch of ``cell_batch`` rows from every (class, group) cell with
    ``>= min_cell`` fitting rows, so rare cells are always represented. The
    anchor's BCE batch is left unchanged.

``lambda`` is chosen per (outer fold ``k``, seed ``s``) from ``cci.lambdas``
(0 = NuRD only) on inner fold ``j = s % 4``. The head is fitted on the other
three inner folds and scored on inner fold ``j``. The selection proxy is the
duration-aware near-normal set of S1.8 (``L2_P2_near_normal``: >= 8 s
CODE-15% negatives plus >= 8 s six-label near-normal positives at 2%, mean
TPR@5% over its replicate frames), built from inner-fold rows only. Ties go to
the smaller lambda. The reported head is then refitted on the whole training
pool (all four inner folds, as the anchor) with the chosen lambda, scored on
fold ``k``, run through the compass battery and registered through
``src.run.register_results``. The registered objective is the config's
(``mse_align_cci`` / ``mse_align_cci_len7``), the split
``outer_fold_<k>_<split_suffix>``, and the notes
``task=S4X policy=<policy> cci_lambda=<chosen>``. The run directory has the
same layout as ``src.run``'s (``config.yaml``, ``head.pt``,
``preds_*.parquet``, ``run.json``, with the selection table in
``run.json['cci']``).

Leakage. Every fitting and selection row set goes through
``src.run.assert_no_leakage`` against fold ``k``. The inner-fold proxy
raises if a row outside the selection fold reaches it. NuRD weights and MMD
cells are computed from the fitting rows alone.

Exactness. With ``lambda = 0`` and the NuRD weights all 1 (no format
contrast), the fit reproduces ``src.train.head.fit_head`` exactly: same
sampler draws, same batches, same dropout stream (``tests/test_wave0.py``).
The pool's features are preloaded to host memory as float32 (each batch is
moved to the device), so no rounding enters.

Runs (seeds x configs) are fitted one after another on the GPU. Their
batteries, which are CPU-bound, then run in ``--eval-workers`` spawned
processes. Each process registers its own run, as concurrent ``src.run``
processes do.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import run as RUN  # noqa: E402
from src.compass import duration as D  # noqa: E402
from src.compass import p2_near_normal  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.models.heads import EnsembleHead, build_head, call_head  # noqa: E402
from src.train.head import HeadConfig, predict_head  # noqa: E402

CODE, PTBXL, SAMI = "CODE-15%", "PTB-XL", "SaMi-Trop"
SELECT_NAME = "L2_P2_near_normal"
DEFAULTS = dict(lambdas=[0.0, 0.01, 0.1, 1.0], cell_batch=32, min_cell=20, long_seconds=D.LONG_SECONDS,
                select=SELECT_NAME, select_permutations=200, nurd="code_duration", nuisance="source_format")


# --------------------------------------------------------------------------- #
# Nuisance groups and NuRD weights
# --------------------------------------------------------------------------- #


def duration_format(duration_s: Sequence[float], long_seconds: float = D.LONG_SECONDS) -> np.ndarray:
    """``'short'`` (< ``long_seconds``, the padded format) or ``'long'``; a missing duration is ``'long'``.

    Every record in the metadata has a duration; the fallback only keeps
    the function total.
    """
    d = np.asarray(duration_s, dtype=np.float64)
    return np.where(np.isfinite(d) & (d < long_seconds), "short", "long")


def nuisance_groups(source: Sequence[str], duration_s: Sequence[float],
                    long_seconds: float = D.LONG_SECONDS) -> np.ndarray:
    """``'<source>|<short|long>'`` per row: the (source, format) nuisance ``Z``."""
    fmt = duration_format(duration_s, long_seconds)
    return np.array([f"{s}|{f}" for s, f in zip(np.asarray(source).astype(str), fmt)])


def nurd_weights(labels: Sequence[int], d: Sequence[str], within: Optional[Sequence[bool]] = None) -> np.ndarray:
    """``p(y) p(d) / p(y, d)`` on the rows in ``within`` (default all), 1 elsewhere.

    Probabilities are the empirical frequencies of the ``within`` rows. A
    cell with ``p(y, d) = 0`` holds no row, so it needs no weight. In the
    weighted ``within`` rows the joint is the product of its marginals, and
    each label keeps its total weight (``sum_d p(y) p(d) n = n p(y)``).
    """
    y = np.asarray(labels).astype(np.int64)
    d = np.asarray(d).astype(str)
    w = np.ones(len(y), dtype=np.float64)
    m = np.ones(len(y), dtype=bool) if within is None else np.asarray(within, dtype=bool)
    if not m.any():
        return w
    ym, dm = y[m], d[m]
    n = float(m.sum())
    wm = np.empty(len(ym), dtype=np.float64)
    for yv in np.unique(ym):
        py = (ym == yv).sum() / n
        for dv in np.unique(dm):
            cell = (ym == yv) & (dm == dv)
            if cell.any():
                wm[cell] = py * ((dm == dv).sum() / n) / (cell.sum() / n)
    w[m] = wm
    return w


def sampling_weights(labels: Sequence[int], w: np.ndarray) -> np.ndarray:
    """Balanced-sampler weights ``w_i / W_{y_i}``: each class has total 1, as ``1 / count(class)`` gives."""
    y = np.asarray(labels).astype(np.int64)
    out = np.empty(len(y), dtype=np.float64)
    for yv in (0, 1):
        m = y == yv
        if not m.any():
            raise ValueError(f"balanced sampling needs both classes present; class {yv} is empty")
        out[m] = w[m] / w[m].sum()
    return out


def code_format_weights(labels: np.ndarray, source: np.ndarray, duration_s: np.ndarray,
                        long_seconds: float = D.LONG_SECONDS) -> np.ndarray:
    """The CCI reweighting: NuRD over duration format inside CODE-15%, 1 for every other source."""
    return nurd_weights(labels, duration_format(duration_s, long_seconds), np.asarray(source) == CODE)


# --------------------------------------------------------------------------- #
# Conditional MMD
# --------------------------------------------------------------------------- #


def median_sigma2(z: torch.Tensor) -> torch.Tensor:
    """Median heuristic: the median squared distance between distinct entries of ``z`` (detached, >= 1e-6)."""
    z = z.detach().reshape(-1)
    d2 = (z[:, None] - z[None, :]) ** 2
    iu = torch.triu_indices(len(z), len(z), offset=1, device=z.device)
    return torch.clamp(d2[iu[0], iu[1]].median(), min=1e-6)


def mmd2_rbf(a: torch.Tensor, b: torch.Tensor, sigma2: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Unbiased MMD^2 between 1-D samples ``a`` and ``b`` with a Gaussian kernel.

    ``sigma2`` defaults to :func:`median_sigma2` of the pooled sample.
    """
    a, b = a.reshape(-1), b.reshape(-1)
    m, n = a.numel(), b.numel()
    if m < 2 or n < 2:
        return a.sum() * 0.0
    if sigma2 is None:
        sigma2 = median_sigma2(torch.cat([a, b]))

    def k(x, y):
        return torch.exp(-((x[:, None] - y[None, :]) ** 2) / (2.0 * sigma2))

    kxx, kyy, kxy = k(a, a), k(b, b), k(a, b)
    xx = (kxx.sum() - kxx.diagonal().sum()) / (m * (m - 1))
    yy = (kyy.sum() - kyy.diagonal().sum()) / (n * (n - 1))
    return xx + yy - 2.0 * kxy.mean()


def class_mmd_penalty(z: torch.Tensor) -> torch.Tensor:
    """``sum_{i<j} MMD^2_u(z[i], z[j])`` for the ``K`` equal-size groups ``z [K, m]`` of one class.

    One Gaussian kernel for the class: ``sigma^2 = median_sigma2(z)`` over the
    pooled ``K * m`` logits. Equal to summing :func:`mmd2_rbf` over the pairs
    with that ``sigma2`` (``tests/test_wave0.py``), in a handful of kernel
    launches instead of a few dozen per pair.
    """
    K, m = int(z.shape[0]), int(z.shape[1])
    if K < 2 or m < 2:
        return z.sum() * 0.0
    sigma2 = median_sigma2(z)
    flat = z.reshape(-1)
    kern = torch.exp(-((flat[:, None] - flat[None, :]) ** 2) / (2.0 * sigma2))
    blocks = kern.reshape(K, m, K, m).sum(dim=(1, 3))  # [K, K] block sums
    within = (blocks.diagonal() - m) / (m * (m - 1))  # the kernel's diagonal is exactly 1
    iu = torch.triu_indices(K, K, offset=1, device=z.device)
    return (within[iu[0]] + within[iu[1]] - 2.0 * blocks[iu[0], iu[1]] / (m * m)).sum()


def mmd_cells(labels: np.ndarray, groups: np.ndarray, min_cell: int) -> tuple[list[tuple[int, str]],
                                                                             list[tuple[int, str, str]],
                                                                             dict[str, int]]:
    """``(cells, pairs, counts)``: (class, group) cells with >= ``min_cell`` rows and the within-class pairs."""
    y = np.asarray(labels).astype(np.int64)
    g = np.asarray(groups).astype(str)
    counts = {f"{yv}|{gv}": int(((y == yv) & (g == gv)).sum()) for yv in (0, 1) for gv in np.unique(g[y == yv])}
    cells = [(yv, gv) for yv in (0, 1) for gv in sorted(np.unique(g[y == yv]))
             if counts[f"{yv}|{gv}"] >= min_cell]
    pairs = [(yv, g1, g2) for yv in (0, 1)
             for i, (y1, g1) in enumerate(cells) if y1 == yv
             for (y2, g2) in cells[i + 1:] if y2 == yv]
    return cells, pairs, counts


# --------------------------------------------------------------------------- #
# The fit
# --------------------------------------------------------------------------- #


def _anchor_schedule(optimizer: torch.optim.Optimizer, cfg: HeadConfig):
    """``src.train.head``'s anchor schedule: SequentialLR(LinearLR(0.5), CosineAnnealing), stepped per epoch."""
    warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.5, total_iters=cfg.warmup_epochs)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.schedule_epochs - cfg.warmup_epochs, 1), eta_min=0)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warm, cos], milestones=[cfg.warmup_epochs])


def _check_recipe(cfg: HeadConfig) -> None:
    """CCI implements the anchor recipe only; anything else would be silently ignored here."""
    bad = []
    if cfg.kind not in ("non_linear", "linear"):
        bad.append(f"kind={cfg.kind}")
    for name, default in (("loss", "bce"), ("schedule", "anchor"), ("input_norm", "none"), ("weight_avg", "none")):
        if getattr(cfg, name) != default:
            bad.append(f"{name}={getattr(cfg, name)}")
    if cfg.head_kwargs or cfg.rhythm or cfg.aux_lambda or cfg.sam_rho or cfg.select_metric or cfg.preload:
        bad.append("head_kwargs/rhythm/aux/sam/select_metric/preload")
    if not cfg.balanced or not cfg.drop_last:
        bad.append("balanced and drop_last must be true")
    if bad:
        raise ValueError(f"cci_head fits the anchor recipe only; unsupported head settings: {bad}")


def build_cci_head(cfg: HeadConfig, n_leads: int, emb_dim: int) -> nn.Module:
    """The same module ``fit_head`` builds for the anchor recipe (with or without demographics)."""
    if cfg.demographics:
        return build_head(cfg.kind, n_leads=n_leads, emb_dim=emb_dim, dropout=cfg.dropout, demographics=True,
                          input_norm="none", norm_dim=None, rhythm=False)
    return EnsembleHead(n_leads=n_leads, emb_dim=emb_dim, kind=cfg.kind, dropout=cfg.dropout)


def fit_cci_head(
    feats: torch.Tensor,
    rows: np.ndarray,
    labels: np.ndarray,
    cfg: HeadConfig,
    seed: int,
    *,
    lam: float = 0.0,
    nurd_w: Optional[np.ndarray] = None,
    groups: Optional[np.ndarray] = None,
    cell_batch: int = 32,
    min_cell: int = 20,
    demo: Optional[tuple] = None,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Fit the anchor head on ``feats[rows]`` with NuRD sampling weights and ``lam`` x conditional MMD.

    ``feats`` is a float32 tensor ``[N_all, L, D]`` (on ``device``) indexed
    by ``rows``, the fitting rows. ``labels``, ``nurd_w``, ``groups`` and
    ``demo`` align with ``rows``. ``nurd_w=None`` means all ones, which with
    ``lam=0`` is exactly ``src.train.head.fit_head``'s anchor recipe.
    """
    _check_recipe(cfg)
    device = torch.device(device)
    rows = np.asarray(rows, dtype=np.int64)
    y_all = np.asarray(labels).astype(np.int64)
    n = len(rows)
    if len(y_all) != n:
        raise ValueError("labels must align with rows")
    w = np.ones(n) if nurd_w is None else np.asarray(nurd_w, dtype=np.float64)
    if len(w) != n:
        raise ValueError("nurd_w must align with rows")
    n_leads, emb_dim = int(feats.shape[1]), int(feats.shape[2])

    torch.manual_seed(seed)
    head = build_cci_head(cfg, n_leads, emb_dim)
    d_train = None
    if cfg.demographics:
        if demo is None:
            raise ValueError("demographics=True needs demo=(age, sex) aligned with rows")
        head.set_age_stats(demo[0])
        d_train = head.demo_matrix(*demo).to(device)
    head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.peak_lr, weight_decay=cfg.weight_decay)
    scheduler = _anchor_schedule(optimizer, cfg)
    bce = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    sw = torch.from_numpy(sampling_weights(y_all, w))

    cells, pairs, counts = ([], [], {})
    gen_mmd = torch.Generator().manual_seed(10_007 + int(seed))
    if lam > 0:
        if groups is None:
            raise ValueError("lam > 0 needs groups aligned with rows")
        cells, pairs, counts = mmd_cells(y_all, groups, min_cell)
        g = np.asarray(groups).astype(str)
        members = [np.flatnonzero((y_all == c[0]) & (g == c[1])) for c in cells]
        if cells:
            flat_rows = torch.from_numpy(np.concatenate(members))
            sizes = torch.tensor([len(mm) for mm in members], dtype=torch.long)
            starts = torch.cumsum(sizes, 0) - sizes
        by_class = {yv: [i for i, c in enumerate(cells) if c[0] == yv] for yv in (0, 1)}
        by_class = {yv: torch.tensor(ix, dtype=torch.long) for yv, ix in by_class.items() if len(ix) >= 2}
    n_batches = n // cfg.batch_size
    if n_batches == 0:
        raise ValueError(f"N={n} is smaller than one batch of {cfg.batch_size}")
    rows_t = torch.from_numpy(rows).to(feats.device)
    y_t = torch.from_numpy(y_all).float()
    log: dict[str, Any] = {"lam": float(lam), "seed": int(seed), "n_train": n, "n_pos": int(y_all.sum()),
                           "n_batches_per_epoch": n_batches, "peak_lr": cfg.peak_lr, "lr_per_epoch": [],
                           "train_loss": [], "train_bce": [], "train_penalty": [],
                           "mmd_cells": [f"{c[0]}|{c[1]}" for c in cells], "mmd_pairs": len(pairs),
                           "cell_counts": counts}
    t0 = time.time()
    for _epoch in range(cfg.epochs):
        head.train()
        log["lr_per_epoch"].append(float(optimizer.param_groups[0]["lr"]))
        order = torch.multinomial(sw, n, replacement=True, generator=gen).numpy()
        run_loss = torch.zeros((), dtype=torch.float64, device=device)
        run_bce = torch.zeros((), dtype=torch.float64, device=device)
        run_pen = torch.zeros((), dtype=torch.float64, device=device)
        for b in range(n_batches):
            idx = np.sort(order[b * cfg.batch_size: (b + 1) * cfg.batch_size])
            idx_t = torch.from_numpy(idx)
            x = feats[rows_t[idx_t.to(rows_t.device)]].to(device).float()
            yb = y_t[idx_t].to(device)
            optimizer.zero_grad(set_to_none=True)
            d_b = d_train[idx_t.to(d_train.device)] if d_train is not None else None
            logits = call_head(head, x, d_b)
            loss_bce = bce(logits, yb)
            loss = loss_bce
            pen = None
            if lam > 0 and pairs:
                u = torch.rand((len(cells), cell_batch), generator=gen_mmd)
                j = torch.minimum((u * sizes[:, None]).long(), sizes[:, None] - 1)
                pk = flat_rows[starts[:, None] + j].reshape(-1)  # [C * cell_batch] positions in rows
                xm = feats[rows_t[pk.to(rows_t.device)]].to(device).float()
                dm = d_train[pk.to(d_train.device)] if d_train is not None else None
                lm = call_head(head, xm, dm).reshape(len(cells), cell_batch)
                pen = sum(class_mmd_penalty(lm[ix.to(lm.device)]) for ix in by_class.values())
                loss = loss_bce + float(lam) * pen
            loss.backward()
            optimizer.step()
            run_loss += loss.detach().double()
            run_bce += loss_bce.detach().double()
            if pen is not None:
                run_pen += pen.detach().double()
        scheduler.step()
        log["train_loss"].append(float(run_loss) / n_batches)
        log["train_bce"].append(float(run_bce) / n_batches)
        log["train_penalty"].append(float(run_pen) / n_batches)
    log["seconds"] = time.time() - t0
    head.eval()
    return head, log


@torch.no_grad()
def predict_rows(head: nn.Module, feats: torch.Tensor, rows: np.ndarray, device, demo: Optional[torch.Tensor] = None,
                 block: int = 8192) -> np.ndarray:
    """Logits for ``feats[rows]`` in blocks; ``demo`` is the head's ``[len(rows), 4]`` matrix when it uses one."""
    head.eval()
    rows = np.asarray(rows, dtype=np.int64)
    out = np.empty(len(rows), dtype=np.float32)
    for s in range(0, len(rows), block):
        r = torch.from_numpy(rows[s:s + block]).to(feats.device)
        x = feats[r].to(device).float()
        d = demo[s:s + block].to(device) if demo is not None else None
        out[s:s + block] = call_head(head, x, d).float().cpu().numpy()
    return out


# --------------------------------------------------------------------------- #
# Rows and the selection proxy
# --------------------------------------------------------------------------- #


def plan_cci_rows(meta: pd.DataFrame, k: int, seed: int, n_inner: int = 4) -> dict[str, np.ndarray]:
    """Positional rows: ``pool`` (all labelled rows outside fold ``k``), ``test`` (fold ``k``),
    ``inner_train`` / ``inner_val`` (the pool split on inner fold ``seed % n_inner``), with the guards."""
    outer = meta["outer_fold"].to_numpy()
    inner = meta["inner_fold"].to_numpy()
    labelled = meta["label"].notna().to_numpy()
    pool = labelled & (outer != k) & (outer >= 0)
    test = labelled & (outer == k)
    j = int(seed) % int(n_inner)
    val = pool & (inner == j)
    tr = pool & (inner != j)
    for what, m in (("training", pool), ("inner training", tr), ("selection", val)):
        RUN.assert_no_leakage(outer[m], k, what)
    if (tr & val).any():
        raise RUN.LeakageError("inner training and selection rows overlap")
    if not val.any() or not tr.any():
        raise ValueError(f"inner fold {j} leaves an empty training or selection set")
    return {"pool": np.flatnonzero(pool), "test": np.flatnonzero(test), "inner_train": np.flatnonzero(tr),
            "inner_val": np.flatnonzero(val), "inner_fold": np.array([j])}


def selection_proxy(frame: pd.DataFrame, seed: int, *, reporting_fold: Optional[int] = None,
                    selection_fold: Optional[int] = None, permutations: int = 1000,
                    long_seconds: float = D.LONG_SECONDS) -> dict[str, Any]:
    """Duration-aware near-normal TPR@5% (the ``L2_P2_near_normal`` construction) on selection rows.

    ``frame`` needs ``label``, ``score``, ``source``, ``duration_s`` and
    ``near_normal_six``. It raises :class:`src.run.LeakageError` if its
    ``outer_fold`` column holds ``reporting_fold``, or its ``inner_fold``
    column holds anything but ``selection_fold``. Also returned: L2_hard,
    raw TPR@5% and AUROC of the selection rows, for the log (not used to
    select).
    """
    if reporting_fold is not None and "outer_fold" in frame.columns:
        RUN.assert_no_leakage(frame["outer_fold"].to_numpy(), reporting_fold, "selection")
    if selection_fold is not None and "inner_fold" in frame.columns:
        bad = int((frame["inner_fold"].to_numpy() != selection_fold).sum())
        if bad:
            raise RUN.LeakageError(f"{bad} selection row(s) outside inner fold {selection_fold}")
    long = frame[D.long_mask(frame, long_seconds)].reset_index(drop=True)
    lab = long["label"].to_numpy(dtype=np.float64)
    code_neg = (lab == 0.0) & (long["source"].to_numpy() == CODE)
    part = p2_near_normal.partition(long, "six")
    out: dict[str, Any] = {}
    fn = lambda l_, s_: M.challenge_score(l_, s_, num_permutations=permutations)  # noqa: E731
    for name, pos in ((SELECT_NAME, part.near_normal_pos), ("L2_hard", lab == 1.0)):
        cons = D.construct(long, pos, code_neg, prevalence=D.PREVALENCE, n_replicates=D.N_REPLICATES)
        if cons is None:
            out[name] = {"value": float("nan"), "n_pos": 0}
            continue
        frames = cons.point_frames(D.set_seed(seed, name))
        sc = long["score"].to_numpy(dtype=np.float64)
        out[name] = {"value": float(np.mean([fn(lab[i], sc[i]) for i in frames])), "n_pos": int(cons.n_pos),
                     "n_neg": int(cons.n_neg)}
    lab_all = frame["label"].to_numpy(dtype=np.float64)
    sc_all = frame["score"].to_numpy(dtype=np.float64)
    out["tpr_at_5"] = float(M.challenge_score(lab_all, sc_all, num_permutations=min(int(permutations), 100)))
    out["auroc"] = float(M.auroc(lab_all, sc_all))
    return out


def choose_lambda(table: list[dict[str, Any]]) -> float:
    """The lambda with the highest selection proxy; ties (and NaN-only tables) go to the smallest lambda."""
    best, best_v = None, -math.inf
    for r in sorted(table, key=lambda r: r["lam"]):
        v = r["proxy"][SELECT_NAME]["value"]
        if best is None or (np.isfinite(v) and (not np.isfinite(best_v) or v > best_v)):
            best, best_v = r["lam"], v
    return float(best)


# --------------------------------------------------------------------------- #
# One job: every (config, seed) of one outer fold on one feature cache
# --------------------------------------------------------------------------- #


def load_cci_config(path: Path | str) -> tuple[dict[str, Any], str, str]:
    cfg, text, sha = RUN.load_config(path)
    cci = dict(DEFAULTS)
    cci.update(cfg.get("cci") or {})
    if cci["nurd"] != "code_duration" or cci["nuisance"] != "source_format" or cci["select"] != SELECT_NAME:
        raise ValueError(f"{path}: unsupported cci settings {cci}")
    cfg["cci"] = cci
    return cfg, text, sha


def _demo_arrays(meta: pd.DataFrame, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return meta["age"].to_numpy()[rows], meta["sex"].to_numpy()[rows]


def preload(feats, rows: np.ndarray, device, chunk: int = 8192) -> torch.Tensor:
    """``feats[rows]`` (memmap, ``[N, L, D]``) as one float32 tensor on ``device``, read in sorted blocks."""
    rows = np.asarray(rows, dtype=np.int64)
    if np.any(np.diff(rows) <= 0):
        raise ValueError("rows must be strictly increasing")
    out = torch.empty((len(rows), int(feats.shape[1]), int(feats.shape[2])), dtype=torch.float32, device=device)
    for s in range(0, len(rows), chunk):
        out[s:s + chunk] = torch.from_numpy(np.asarray(feats[rows[s:s + chunk]], dtype=np.float32)).to(device)
    return out


def fit_one(cfg: dict[str, Any], meta: pd.DataFrame, feats, pool_t: torch.Tensor, pool_rows: np.ndarray,
            k: int, seed: int, device, verbose: bool = True) -> dict[str, Any]:
    """Select lambda on the inner fold, refit on the pool, score fold ``k`` and the pool.

    ``feats`` is the full feature memmap (fold ``k`` is read from it only
    after the final fit, for scoring); ``pool_t`` holds ``feats[pool_rows]``
    on the device.
    """
    cci = cfg["cci"]
    head_cfg = HeadConfig.from_dict(cfg.get("head"))
    plan = plan_cci_rows(meta, k, seed, int(meta.attrs.get("n_inner", 4)))
    if not np.array_equal(plan["pool"], pool_rows):
        raise AssertionError("pool rows differ from the preloaded ones")
    pos_in_pool = np.full(len(meta), -1, dtype=np.int64)
    pos_in_pool[pool_rows] = np.arange(len(pool_rows))
    lab = meta["label"].to_numpy()
    src = meta["source"].to_numpy().astype(str)
    dur = meta["duration_s"].to_numpy(dtype=np.float64)
    grp = nuisance_groups(src, dur, cci["long_seconds"])
    j = int(plan["inner_fold"][0])

    def fit(rows: np.ndarray, lam: float):
        y = lab[rows].astype(int)
        w = code_format_weights(y, src[rows], dur[rows], cci["long_seconds"])
        demo = _demo_arrays(meta, rows) if head_cfg.demographics else None
        head, log = fit_cci_head(pool_t, pos_in_pool[rows], y, head_cfg, seed, lam=lam, nurd_w=w,
                                 groups=grp[rows], cell_batch=int(cci["cell_batch"]),
                                 min_cell=int(cci["min_cell"]), demo=demo, device=device)
        log["nurd"] = nurd_table(y, src[rows], dur[rows], w, cci["long_seconds"])
        return head, log

    def demo_t(head, rows):
        if not head_cfg.demographics:
            return None
        return head.demo_matrix(*_demo_arrays(meta, rows))

    table = []
    val_rows = plan["inner_val"]
    val_frame = meta.iloc[val_rows][["record", "source", "label", "duration_s", "near_normal_six",
                                      "outer_fold", "inner_fold"]].reset_index(drop=True)
    for lam in cci["lambdas"]:
        head, log = fit(plan["inner_train"], float(lam))
        f = val_frame.copy()
        f["score"] = predict_rows(head, pool_t, pos_in_pool[val_rows], device, demo_t(head, val_rows))
        prox = selection_proxy(f, seed, reporting_fold=k, selection_fold=j,
                               permutations=int(cci["select_permutations"]), long_seconds=cci["long_seconds"])
        table.append({"lam": float(lam), "proxy": prox, "fit": {kk: log[kk] for kk in
                      ("train_loss", "train_bce", "train_penalty", "seconds", "mmd_pairs", "mmd_cells")}})
        if verbose:
            print(f"[cci] {cfg['run_name']} f{k} s{seed} inner{j} lam={lam:g}: "
                  f"{SELECT_NAME}={prox[SELECT_NAME]['value']:.4f} L2_hard={prox['L2_hard']['value']:.4f} "
                  f"tpr={prox['tpr_at_5']:.4f} auroc={prox['auroc']:.4f} pen={log['train_penalty'][-1]:.4f}",
                  flush=True)
        del head
    lam_star = choose_lambda(table)
    head, log = fit(plan["pool"], lam_star)
    test_rows = plan["test"]
    train_scores = predict_rows(head, pool_t, pos_in_pool[pool_rows], device, demo_t(head, pool_rows))
    test_scores = predict_head(head, RUN._RowView(feats, test_rows), device,
                               demo=_demo_arrays(meta, test_rows) if head_cfg.demographics else None)
    state = {kk: v.detach().cpu().numpy() for kk, v in head.state_dict().items()}
    return {"head_state": state, "log": log, "table": table, "lam": lam_star, "inner_fold": j,
            "test_rows": test_rows, "pool_rows": pool_rows, "train_scores": train_scores,
            "test_scores": np.asarray(test_scores, dtype=np.float64)}


def nurd_table(y: np.ndarray, src: np.ndarray, dur: np.ndarray, w: np.ndarray,
               long_seconds: float) -> dict[str, Any]:
    """Per (source, format, class): count and NuRD weight, for the log."""
    g = nuisance_groups(src, dur, long_seconds)
    out = {}
    for gv in np.unique(g):
        for yv in (0, 1):
            m = (g == gv) & (y == yv)
            if m.any():
                out[f"{gv}|y={yv}"] = {"n": int(m.sum()), "weight": float(w[m][0])}
    return out


def evaluate(payload: dict[str, Any]) -> dict[str, Any]:
    """Battery + registry for one fitted CCI head (runs in a spawned worker)."""
    import os

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    from src.compass.battery import run_battery
    from src.eval import registry as R
    from src.eval import report

    t0 = time.time()
    cfg_path, seed, k = payload["config_path"], int(payload["seed"]), int(payload["k"])
    cfg, text, config_sha = load_cci_config(cfg_path)
    run_id = f"{cfg['run_name']}_f{k}_s{seed}"
    run_dir = RUN._resolve(cfg["results_root"]) / run_id
    registry_path = RUN._resolve(cfg["registry_path"]) if cfg.get("registry_path") else None
    meta = RUN.load_world(cfg)
    labelled = RUN.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    feats = RUN.open_features(cfg["features_root"], cfg["model"], cfg["feature_kind"])
    records_check = RUN.check_records_hash(meta, RUN.feature_meta(cfg["features_root"], cfg["model"]))
    head_cfg = HeadConfig.from_dict(cfg.get("head"))
    head = build_cci_head(head_cfg, int(feats.shape[1]), int(feats.shape[2]))
    head.load_state_dict({kk: torch.from_numpy(np.asarray(v)) for kk, v in payload["head_state"].items()},
                         strict=True)
    test_rows, pool_rows = np.asarray(payload["test_rows"]), np.asarray(payload["pool_rows"])
    RUN.assert_no_leakage(meta["outer_fold"].to_numpy()[pool_rows], k, "training")
    if (meta["outer_fold"].to_numpy()[test_rows] != k).any():
        raise ValueError("test rows outside the reporting fold")
    scores = np.asarray(payload["test_scores"], dtype=np.float64)
    scores_by_record = pd.Series(scores, index=meta["record"].to_numpy()[test_rows])
    train_scores = np.asarray(payload["train_scores"], dtype=np.float64)
    ev = cfg["eval"]
    n_bootstrap = int(ev.get("n_bootstrap", 1000))
    ci_perm = int(ev.get("ci_permutations", 16))
    point_perm = int(ev.get("point_permutations", 10**4))
    interior_perm = int(ev.get("interior_point_permutations", 10**3))
    n_jobs = int(payload.get("n_jobs") or ev.get("n_jobs", 1))
    metrics = tuple(ev.get("metrics", report.DEFAULT_METRICS))
    inner_mask = np.zeros(len(meta), dtype=bool)
    inner_mask[pool_rows] = True
    results = run_battery(run_dir, meta, scores_by_record, feats, inner_mask, seed=seed, n_bootstrap=n_bootstrap,
                          ci_permutations=ci_perm, point_permutations=interior_perm, n_jobs=n_jobs,
                          p3_replicates=int(ev.get("p3_replicates", 5)),
                          p3_prevalence=float(ev.get("p3_prevalence", 0.02)),
                          p4_max_train=int(ev.get("p4_max_train", 20000)),
                          train_scores_by_record=pd.Series(train_scores,
                                                           index=meta["record"].to_numpy()[pool_rows]))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(text, encoding="utf-8")
    RUN.save_head(run_dir, head, head_cfg.kind, str(cfg["feature_kind"]))
    report.write_predictions(run_dir, f"train_pool_f{k}", RUN._pred_frame(meta, pool_rows, train_scores))
    common = dict(model=str(cfg["model"]), objective=str(cfg["objective"]), beta=cfg["beta"],
                  split=f"outer_fold_{k}" + (f"_{cfg['split_suffix']}" if cfg.get("split_suffix") else ""),
                  seed=seed, config_sha=config_sha, provisional=bool(cfg["provisional"]))
    git = R.git_sha()
    notes = " ".join(x for x in (payload.get("supersede_note"), f"task={cfg['task']}" if cfg.get("task") else None,
                                 f"policy={cfg['label_policy']}", f"cci_lambda={payload['lam']:g}") if x)
    written = RUN.register_results(run_id, run_dir, results, common, metrics=metrics, n_bootstrap=n_bootstrap,
                                   ci_permutations=ci_perm, point_permutations=point_perm,
                                   interior_point_permutations=interior_perm, n_jobs=n_jobs,
                                   registry_path=registry_path, git_sha=git, notes=notes)
    summary = {"run_id": run_id, "config_sha": config_sha, "seed": seed, "outer_fold": k,
               "n_train": int(len(pool_rows)), "n_val": 0, "n_test": int(len(test_rows)),
               "n_train_pos": int(np.nansum(meta["label"].to_numpy()[pool_rows])),
               "n_test_pos": int(np.nansum(meta["label"].to_numpy()[test_rows])),
               "run_dir": str(run_dir), "records_check": records_check, "git_sha": git, "timestamp": R.utc_now(),
               "seconds_eval": time.time() - t0, "seconds_fit": payload.get("seconds_fit"),
               "head_log": payload["log"], "n_registry_rows": len(written),
               "eval_sets": sorted({r["eval_set"] for r in written}),
               "encoder": RUN.encoder_provenance(cfg), "head_file": "head.pt",
               "train_preds": f"preds_train_pool_f{k}.parquet",
               "cci": {"lambda": payload["lam"], "inner_fold": payload["inner_fold"], "selection": payload["table"],
                       "settings": cfg["cci"], "fitter": "scripts/experiments/cci_head.py"}}
    report.write_run_json(run_dir, summary)
    print(f"[cci] {run_id}: {len(written)} registry rows, lambda={payload['lam']:g}, "
          f"{summary['seconds_eval']:.0f}s eval", flush=True)
    return {"run_id": run_id, "n_rows": len(written)}


def run_job(config_paths: Sequence[Path | str], k: int, seeds: Sequence[int], device: str = "cuda:0", *,
            eval_workers: int = 3, n_jobs: Optional[int] = None, force: bool = False,
            verbose: bool = True) -> list[dict[str, Any]]:
    """Fit every (config, seed) of fold ``k`` on the GPU, then evaluate them in spawned workers."""
    cfgs = [(Path(p), *load_cci_config(p)) for p in config_paths]
    models = {c[1]["model"] for c in cfgs}
    if len(models) != 1:
        raise ValueError(f"one job serves one feature cache; configs name {sorted(models)}")
    base_cfg = cfgs[0][1]
    for _p, c, _t, _s in cfgs:
        for key in ("label_policy", "features_root", "feature_kind", "metadata", "splits"):
            if c[key] != base_cfg[key]:
                raise ValueError(f"configs disagree on {key}")
    meta = RUN.load_world(base_cfg)
    labelled = RUN.select_labels(meta, base_cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    feats = RUN.open_features(base_cfg["features_root"], base_cfg["model"], base_cfg["feature_kind"])
    if feats.shape[0] != len(meta):
        raise ValueError("features and metadata disagree on N")
    RUN.check_records_hash(meta, RUN.feature_meta(base_cfg["features_root"], base_cfg["model"]))

    todo = []
    for path, cfg, _text, _sha in cfgs:
        for s in seeds:
            run_id = f"{cfg['run_name']}_f{k}_s{s}"
            run_dir = RUN._resolve(cfg["results_root"]) / run_id
            reg = RUN._resolve(cfg["registry_path"]) if cfg.get("registry_path") else None
            prior = RUN.existing_run(run_dir, run_id, reg)
            if prior is not None and not force:
                print(f"[cci] {run_id} exists (first registered {prior}); skipped", flush=True)
                continue
            todo.append((path, cfg, int(s), None if prior is None else f"supersedes {run_id} registered {prior}"))
    if not todo:
        return []

    pool_rows = plan_cci_rows(meta, k, todo[0][2], int(meta.attrs.get("n_inner", 4)))["pool"]
    t0 = time.time()
    # Host RAM, not the device: the shared GPUs have little memory to spare, and a batch of
    # 100 (+ the MMD cells) moves to the device per step at negligible cost.
    pool_t = preload(feats, pool_rows, "cpu")
    if verbose:
        print(f"[cci] preloaded {len(pool_rows)} pool rows of {base_cfg['model']} to host memory in "
              f"{time.time() - t0:.0f}s; fitting on {device}", flush=True)
    payloads = []
    for path, cfg, s, note in todo:
        t1 = time.time()
        fitted = fit_one(cfg, meta, feats, pool_t, pool_rows, k, s, device, verbose)
        payloads.append({"config_path": str(path), "seed": s, "k": k, "head_state": fitted["head_state"],
                         "test_rows": fitted["test_rows"], "pool_rows": fitted["pool_rows"],
                         "test_scores": fitted["test_scores"], "train_scores": fitted["train_scores"],
                         "lam": fitted["lam"], "inner_fold": fitted["inner_fold"], "table": fitted["table"],
                         "log": fitted["log"], "seconds_fit": time.time() - t1, "supersede_note": note,
                         "n_jobs": n_jobs})
        if verbose:
            print(f"[cci] {cfg['run_name']}_f{k}_s{s}: lambda={fitted['lam']:g} "
                  f"({time.time() - t1:.0f}s for {len(cfg['cci']['lambdas']) + 1} fits)", flush=True)
    del pool_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    import multiprocessing as mp
    import os

    # The fits are done; split this job's CPU allowance between the spawned evaluators (they inherit it).
    workers = max(1, min(int(eval_workers), len(payloads)))
    per = max(1, int(os.environ.get("OMP_NUM_THREADS", "8") or 8) // workers)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(per)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        out = pool.map(evaluate, payloads, chunksize=1)  # each worker registers its own run
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("What\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", action="append", required=True, help="CCI config (repeatable; one feature cache)")
    ap.add_argument("--outer-fold", type=int, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval-workers", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=None, help="bootstrap workers per evaluation (default: config)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--done-marker", default=None,
                    help="JSON written ({'complete': true, ...}) once every (config, seed) has its run.json")
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",") if s != ""]
    out = run_job(a.config, a.outer_fold, seeds, a.device, eval_workers=a.eval_workers, n_jobs=a.n_jobs,
                  force=a.force)
    runs = []
    for c in a.config:
        cfg, _t, _s = load_cci_config(c)
        runs += [RUN._resolve(cfg["results_root"]) / f"{cfg['run_name']}_f{a.outer_fold}_s{s}" for s in seeds]
    complete = all((r / "run.json").is_file() for r in runs)
    if a.done_marker and complete:
        mp_ = RUN._resolve(a.done_marker)
        mp_.parent.mkdir(parents=True, exist_ok=True)
        mp_.write_text(json.dumps({"complete": True, "configs": a.config, "outer_fold": a.outer_fold,
                                   "seeds": seeds, "evaluated_now": [o["run_id"] for o in out]}) + "\n",
                       encoding="utf-8")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
