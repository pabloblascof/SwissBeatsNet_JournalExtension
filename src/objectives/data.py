"""Signal cache access and fold-safe sampling for pretraining.

The cache contract (docs/journal/ARCHITECTURE.md) is a raw float32 memmap
``data/cache/signals_250hz.f32`` of shape ``[N, 2250, 12]`` whose row ``i`` is
row ``i`` of ``data/cache/metadata.parquet``. This module turns that into
leads-first ``[12, 2250]`` tensors (what ``ST_MEM`` consumes) and builds the
row-index set a pretraining run may touch.

The cache is only trusted through its sidecars. ``src.data.signals`` writes
``<cache>.json`` (row count, ``complete``, ``failed_rows``) *before* the pool
starts and a byte-per-row ``<cache>.done`` bitmap (0 not done, 1 done, 2
failed and zero-filled) as it goes; the ``.f32`` is pre-allocated to full size
on the first minute. Sizing the cache from its byte length would therefore
accept a half-built cache and train on zeros without any error. So the row
count comes from the sidecar, rows with ``done != 1`` are never sampled, and
an incomplete cache is refused unless ``allow_partial=True`` (smoke runs, and
recorded as such in ``run.json``). A bare ``.f32`` without a sidecar is
refused on the same grounds: its row order and completeness are unknown.

Why fold exclusion matters for an *unsupervised* stage: pretraining never reads
a label, but the encoder it produces is later probed and scored on the
reporting fold ``k``. An encoder that has seen fold ``k``'s waveforms has seen
the test signals, and the downstream number is no longer held out. So the
pretraining pool is every row with ``outer_fold != k``, and
:func:`assert_fold_excluded` is called on the index set before any batch is
drawn (project rule 4 applied one stage earlier than it is written).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache"
SIGNAL_CACHE = CACHE_DIR / "signals_250hz.f32"
METADATA_PARQUET = CACHE_DIR / "metadata.parquet"

#: Per-record layout of the cache: 2250 samples at 250 Hz (9 s), 12 leads.
SEQ_LEN = 2250
N_LEADS = 12
RECORD_SHAPE = (SEQ_LEN, N_LEADS)
RECORD_BYTES = SEQ_LEN * N_LEADS * 4

#: Rows whose ``outer_fold`` is this value were never assigned to a fold
#: (ARCHITECTURE.md). They are excluded from pretraining by default because an
#: unassigned record has no guarantee of patient-disjointness from fold ``k``.
UNASSIGNED_FOLD = -1


def infer_n_rows(path: Path | str) -> int:
    """Number of records in a raw cache file, from its byte size."""
    size = Path(path).stat().st_size
    if size % RECORD_BYTES != 0:
        raise ValueError(
            f"{path}: {size} bytes is not a multiple of one record "
            f"({RECORD_BYTES} bytes = {SEQ_LEN}x{N_LEADS} float32)"
        )
    return size // RECORD_BYTES


def open_signal_cache(path: Path | str, n_rows: int | None = None) -> np.memmap:
    """Open the cache read-only as a ``[N, 2250, 12]`` float32 memmap.

    ``n_rows`` defaults to the byte-length count; callers that need the trusted
    count go through :func:`cache_status` (the dataset does).
    """
    n = infer_n_rows(path) if n_rows is None else int(n_rows)
    return np.memmap(path, dtype=np.float32, mode="r", shape=(n, SEQ_LEN, N_LEADS))


def cache_status(path: Path | str) -> tuple[int, bool, np.ndarray]:
    """``(n_rows, complete, usable [n_rows] bool)`` from the cache sidecars.

    ``n_rows`` is the sidecar's ``shape[0]`` (checked against the byte length);
    ``usable`` is ``done == 1`` from the ``.done`` bitmap when it exists, else
    everything not in ``failed_rows``. Raises ``FileNotFoundError`` when the
    ``.json`` sidecar is missing -- a bare ``.f32`` has no known provenance.
    """
    from src.data.signals import open_done_bitmap, read_cache_meta

    path = Path(path)
    meta = read_cache_meta(path)
    n = int(meta["shape"][0])
    if infer_n_rows(path) != n:
        raise ValueError(f"{path}: sidecar says {n} rows, file holds {infer_n_rows(path)}")
    try:
        done = np.asarray(open_done_bitmap(path, n, mode="r"))
        usable = done == 1
    except FileNotFoundError:
        usable = np.ones(n, dtype=bool)
        usable[np.asarray(meta.get("failed_rows", []), dtype=np.int64)] = False
    return n, bool(meta.get("complete", False)), usable


def write_signal_cache(path: Path | str, signals: np.ndarray, done: np.ndarray | None = None) -> Path:
    """Write ``signals`` ``[N, 2250, 12]`` float32 in the documented cache format,
    with the ``.json`` and ``.done`` sidecars ``src.data.signals`` would write.

    Used by tests and the smoke run to synthesise a cache when the real one has
    not been built yet. ``done`` (uint8 ``[N]``, default all ones) lets a test
    build a partially-filled or failed-row cache; ``complete`` in the sidecar
    is ``all(done > 0)`` exactly as ``src.data.signals._write_meta`` defines it.
    The real cache is produced by the S0.7/S1 data pipeline.
    """
    signals = np.ascontiguousarray(signals, dtype=np.float32)
    if signals.ndim != 3 or signals.shape[1:] != RECORD_SHAPE:
        raise ValueError(f"expected [N, {SEQ_LEN}, {N_LEADS}], got {signals.shape}")
    n = int(signals.shape[0])
    done = np.ones(n, dtype=np.uint8) if done is None else np.asarray(done, dtype=np.uint8)
    if done.shape != (n,):
        raise ValueError(f"done must be [{n}], got {done.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=signals.shape)
    mm[:] = signals
    mm.flush()
    del mm
    done.tofile(str(path) + ".done")
    meta = {
        "n": n,
        "shape": [n, SEQ_LEN, N_LEADS],
        "dtype": "float32",
        "preproc": "synthetic",
        "n_done": int((done > 0).sum()),
        "n_failed": int((done == 2).sum()),
        "failed_rows": [int(i) for i in np.flatnonzero(done == 2)],
        "complete": bool((done > 0).all()),
    }
    Path(str(path) + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    return path


def synthetic_signals(n: int, seed: int = 0) -> np.ndarray:
    """Deterministic fake ECGs ``[n, 2250, 12]``: a shared quasi-periodic base
    per record plus lead-specific mixing and noise, so that leads of one record
    are correlated (as real leads are) but not identical."""
    rng = np.random.default_rng(seed)
    t = np.arange(SEQ_LEN, dtype=np.float32) / 250.0
    out = np.empty((n, SEQ_LEN, N_LEADS), dtype=np.float32)
    for i in range(n):
        hr = rng.uniform(0.8, 1.6)
        base = np.exp(-((np.mod(t * hr, 1.0) - 0.5) ** 2) / 0.002)  # R-peak-like
        base += 0.2 * np.sin(2 * np.pi * hr * t)
        mix = rng.normal(0.0, 1.0, size=(N_LEADS,)).astype(np.float32)
        noise = rng.normal(0.0, 0.1, size=(SEQ_LEN, N_LEADS)).astype(np.float32)
        out[i] = base[:, None] * mix[None, :] + noise
    return out


class SignalCacheDataset(Dataset):
    """``[N, 2250, 12]`` memmap -> ``(float32 [12, 2250], row_index)``.

    The transpose to leads-first happens per item; the memmap is opened lazily
    in each worker so that a forked DataLoader does not share one file handle.

    ``n_rows`` and ``usable`` come from the sidecars (:func:`cache_status`).
    An incomplete cache raises unless ``allow_partial`` is set; even then only
    rows with ``done == 1`` are in ``usable_rows()``, so a caller that builds
    its index set through it never samples a zero-filled row.

    ``targets`` (optional, int ``[N]`` in row order) makes every item a
    triple ``(x, row, target)`` -- how the metadata-derived adversary targets
    of S4.2's ``adv_cohort`` / ``adv_acquisition`` arms reach the collate.
    Without it the item is the ``(x, row)`` pair every other consumer expects.
    """

    def __init__(
        self,
        path: Path | str = SIGNAL_CACHE,
        allow_partial: bool = False,
        targets: np.ndarray | None = None,
    ):
        self.path = Path(path)
        self.n_rows, self.complete, self.usable = cache_status(self.path)
        self.allow_partial = bool(allow_partial)
        if not self.complete and not self.allow_partial:
            raise ValueError(
                f"{self.path}: cache is incomplete ({int(self.usable.sum())}/{self.n_rows} rows done); "
                "wait for the build to finish, or pass allow_partial=True for a smoke run"
            )
        self._mm: np.memmap | None = None
        self.targets: np.ndarray | None = None
        if targets is not None:
            self.set_targets(targets)

    def set_targets(self, targets: np.ndarray | None) -> None:
        """Attach one integer target per cache row (S4.2's negative-control
        arms: source id or acquisition-bucket id, from ``metadata.parquet`` in
        row order). Items then come back as ``(x, row, target)``. ``None``
        detaches them."""
        if targets is None:
            self.targets = None
            return
        t = np.asarray(targets)
        if t.shape != (self.n_rows,):
            raise ValueError(f"targets must be [{self.n_rows}], got {t.shape}")
        self.targets = t.astype(np.int64)

    def usable_rows(self) -> np.ndarray:
        """Row indices whose signal was written successfully (``done == 1``)."""
        return np.flatnonzero(self.usable)

    def _memmap(self) -> np.memmap:
        if self._mm is None:
            self._mm = open_signal_cache(self.path, self.n_rows)
        return self._mm

    def __len__(self) -> int:
        return self.n_rows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        idx = int(idx)
        if not 0 <= idx < self.n_rows:
            raise IndexError(idx)
        rec = np.asarray(self._memmap()[idx])  # [2250, 12], copies out of the memmap
        x = torch.from_numpy(np.ascontiguousarray(rec.T))  # [12, 2250]
        if self.targets is not None:
            return x, idx, int(self.targets[idx])
        return x, idx


# --------------------------------------------------------------------------
# Fold handling
# --------------------------------------------------------------------------


def load_outer_folds(metadata_path: Path | str = METADATA_PARQUET) -> np.ndarray:
    """The ``outer_fold`` column of ``metadata.parquet`` as an int array, in row order."""
    import pandas as pd

    df = pd.read_parquet(metadata_path, columns=["outer_fold"])
    return df["outer_fold"].to_numpy(dtype=np.int64)


def load_metadata_columns(metadata_path: Path | str = METADATA_PARQUET, columns: Sequence[str] = ("source", "fs", "duration_s")):
    """Selected columns of ``metadata.parquet`` as a DataFrame in cache row order
    (the adversary targets and the in-run provenance probe read ``source``,
    ``fs`` and ``duration_s``)."""
    import pandas as pd

    return pd.read_parquet(metadata_path, columns=list(columns))


def pretrain_row_indices(
    outer_folds: np.ndarray,
    outer_fold: int,
    include_unassigned: bool = False,
) -> np.ndarray:
    """Rows a run reporting on ``outer_fold`` may pretrain on.

    Every row whose fold is not ``outer_fold`` (and, unless asked, not
    unassigned). All sources are included: pretraining is unsupervised and the
    label is never read, so nothing about the S0.2 policy leaks in here.
    """
    outer_folds = np.asarray(outer_folds)
    present = set(np.unique(outer_folds).tolist()) - {UNASSIGNED_FOLD}
    if outer_fold not in present:
        raise ValueError(
            f"outer_fold {outer_fold} is not a fold of this metadata (folds present: "
            f"{sorted(present)}); excluding a non-existent fold would keep every row"
        )
    keep = outer_folds != outer_fold
    if not include_unassigned:
        keep &= outer_folds != UNASSIGNED_FOLD
    idx = np.flatnonzero(keep)
    assert_fold_excluded(idx, outer_folds, outer_fold)
    return idx


def assert_fold_excluded(indices: Sequence[int], outer_folds: np.ndarray, outer_fold: int) -> None:
    """Fail loudly if any row of the reporting fold is in the pretraining set."""
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        raise ValueError("pretraining index set is empty")
    hits = np.flatnonzero(np.asarray(outer_folds)[indices] == outer_fold)
    if hits.size:
        raise AssertionError(
            f"{hits.size} rows of reporting fold {outer_fold} are in the pretraining "
            f"set (first rows: {indices[hits[:5]].tolist()}). Rule 4: nothing that "
            "will be scored on fold k may have seen fold k."
        )


# --------------------------------------------------------------------------
# Seeded sampling
# --------------------------------------------------------------------------


class SeededSubsetSampler(Sampler[int]):
    """Iterate a fixed index set in a fresh, seeded, permutation every epoch.

    ``torch.utils.data.SubsetRandomSampler`` with an explicit ``seed`` and an
    epoch counter so that the order is reproducible per (seed, epoch) and
    differs between epochs -- what a resumable, seed-controlled sweep needs.
    """

    def __init__(self, indices: Sequence[int], seed: int, shuffle: bool = True):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.seed = int(seed)
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        if not self.shuffle:
            return iter(self.indices.tolist())
        g = torch.Generator()
        g.manual_seed(self.seed * 1_000_003 + self.epoch)
        perm = torch.randperm(len(self.indices), generator=g).numpy()
        return iter(self.indices[perm].tolist())

    def __len__(self) -> int:
        return len(self.indices)


def make_loader(
    dataset: SignalCacheDataset,
    indices: Sequence[int],
    batch_size: int,
    seed: int,
    *,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """A DataLoader over ``indices`` of ``dataset`` with a :class:`SeededSubsetSampler`.

    Batches are ``(x [B, 12, 2250], rows [B])``, plus ``targets [B]`` when the
    dataset carries them.
    """
    sampler = SeededSubsetSampler(indices, seed=seed, shuffle=shuffle)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
