"""P1 acquisition-corruption runner: corrupt once per encoder, score any head.

::

    python -m src.compass.p1_runner build --encoder-id anchor_good_disco --outer-fold 0 \\
        --device cuda:0 [--max-negatives 10000] [--encoder-ckpt results/runs/<id>/encoder.pt] [--retry-failed]
    python -m src.compass.p1_runner score --run-id anchor_rebaseline_f0_s0 --device cuda:0 [--allow-partial]

What
----
P1 (PLAN.md S1.2 / S2.4) asks how much a head's ``tpr_at_5`` drops when the
reporting fold's records are corrupted at native sampling rate by the seven
corruptions of :mod:`src.compass.p1_corruptions` at three tiers each. Every
head fitted on one encoder reads the same corrupted *features*, so the
expensive part -- load, corrupt, anchor-preprocess, encode -- is done once per
``(encoder_id, outer_fold)`` and cached::

    <out_root>/<encoder_id>/p1/f<k>/indices.npy            subsample rows (metadata row order)
    <out_root>/<encoder_id>/p1/f<k>/subsample.json         counts by source/label, seed, records hash
    <out_root>/<encoder_id>/p1/f<k>/clean.{cls,mean}.f32   float32 [n, 12, D]
    <out_root>/<encoder_id>/p1/f<k>/<corruption>_s<tier>.{cls,mean}.f32
    <out_root>/<encoder_id>/p1/f<k>/<variant>.done         uint8 [n]: 0 todo, 1 done, 2 failed (zeros)
    <out_root>/<encoder_id>/p1/f<k>/<variant>.meta.json    n, shape, corruption parameters, encoder sha, complete
    <out_root>/<encoder_id>/p1/f<k>/meta.json              the run summary (variants, rates, suite table)

:func:`build_p1_features` writes those; :func:`score_p1` loads a run's
``head.pt``, scores clean and every corrupted cache, reduces through
:func:`src.compass.battery.run_p1` and registers ``P1_<corruption>_s<tier>``
(``tpr_at_5``/``auroc``/... and the paired ``delta_tpr_at_5``) plus
``P1_worst`` through :func:`src.run.register_results`, with the same
``common`` dict a head run would have written.

Why a subsample
---------------
A reporting fold holds ~70k records; 22 variants of each is 1.5M encoder
passes per encoder per fold. ``tpr_at_5`` is driven by the positives and the
top-5% of the negatives, so :func:`select_subsample` keeps **every positive**
of the fold and a seeded, source-stratified sample of at most
``max_negatives`` negatives. The subsample is chosen once per fold and
frozen on disk so every head of every seed sees the same rows.

Why the corruption is a pure function of the record
---------------------------------------------------
``apply_suite`` draws one child seed per corruption from the record's
generator, in ``CORRUPTIONS`` order. :func:`corrupt_one` reproduces exactly
that draw so a cache built for a subset of corruptions, or resumed one
variant at a time, holds the same realisation ``apply_suite`` would have
produced in one call (asserted in the tests). Corruption happens at native
``fs`` -- where the suite's SNRs are defined -- and the corrupted array then
goes through :func:`src.data.signals.preprocess_array`, the anchor pipeline
minus the loading step.

Processes and the GPU
---------------------
CPU work (load, corrupt, preprocess) runs in a forked pool whose workers pin
BLAS/OpenMP to one thread, as in :mod:`src.data.signals` (on this host an
unpinned call is ~70x slower). The pool is created *before* the encoder is
loaded and before the parent imports ``team.data`` (torch), so no worker
inherits a CUDA context; the parent then encodes each slice on ``device`` and
writes the memmaps.

The producer is bounded: the work list is cut into slices of ``slice_rows``
records (default ``2 * batch_size``) and at most two slices are in flight --
the one the parent is encoding and the next one, submitted with
``map_async`` so the pool keeps working during the GPU pass. An unbounded
``imap`` would buffer every finished result in the parent (a full fold is
~12k records x 22 variants x 108 KB = ~28 GB). The preprocessing rate is the
sum of the pool's own wall time per slice (submit to result-ready), not the
consumer's.

Each variant resumes from its ``.done`` bitmap: rows marked ``0`` (todo) or
``2`` (failed, e.g. a transient NFS error) are rebuilt. A variant is skipped
entirely when its ``.meta.json`` says ``complete`` (every row ``> 0``) unless
``retry_failed`` reopens the ones with ``n_failed > 0``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compass import p1_corruptions as P  # noqa: E402
from src.data import signals as S  # noqa: E402

FEATURES_ROOT = REPO_ROOT / "data" / "cache" / "features"
RESULTS_ROOT = REPO_ROOT / "results" / "runs"
CLEAN = "clean"
TASK = "S2.4"
DTYPE = np.float32
FILES = ("cls", "mean")
DEFAULT_MAX_NEGATIVES = 10000
ANCHOR_ENCODER_ID = "anchor_good_disco"


# --------------------------------------------------------------------------- #
# Names and paths
# --------------------------------------------------------------------------- #


def variant_name(name: str, tier: int) -> str:
    """Cache file stem for one cell: ``<corruption>_s<tier>`` (``clean`` for none)."""
    return f"{name}_s{int(tier)}"


def parse_variant(variant: str) -> tuple[Optional[str], Optional[int]]:
    """Inverse of :func:`variant_name`; ``clean`` -> ``(None, None)``."""
    if variant == CLEAN:
        return None, None
    stem, _, tier = variant.rpartition("_s")
    if stem not in P.CORRUPTIONS or not tier.isdigit():
        raise ValueError(f"not a P1 variant name: {variant!r}")
    return stem, int(tier)


def variant_names(corruptions: Optional[Sequence[str]] = None,
                  tiers: Sequence[int] = P.TIERS) -> list[str]:
    """``['clean', '<c>_s<t>', ...]`` in ``CORRUPTIONS`` order, tiers ascending."""
    names = list(P.CORRUPTIONS) if corruptions is None else list(corruptions)
    unknown = [n for n in names if n not in P.CORRUPTIONS]
    if unknown:
        raise KeyError(f"unknown corruptions {unknown}; known: {list(P.CORRUPTIONS)}")
    bad = [t for t in tiers if int(t) not in P.TIERS]
    if bad:
        raise ValueError(f"unknown tiers {bad}; known: {P.TIERS}")
    return [CLEAN] + [variant_name(n, t) for n in names for t in sorted(int(t) for t in tiers)]


def p1_dir(out_root: Path | str, encoder_id: str, k: int) -> Path:
    return Path(out_root) / encoder_id / "p1" / f"f{int(k)}"


def _variant_paths(d: Path, variant: str) -> dict[str, Path]:
    return {"cls": d / f"{variant}.cls.f32", "mean": d / f"{variant}.mean.f32",
            "done": d / f"{variant}.done", "meta": d / f"{variant}.meta.json"}


def read_variant_meta(d: Path, variant: str) -> Optional[dict[str, Any]]:
    p = _variant_paths(d, variant)["meta"]
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def variant_complete(d: Path, variant: str) -> bool:
    m = read_variant_meta(d, variant)
    return bool(m and m.get("complete"))


# --------------------------------------------------------------------------- #
# Subsample
# --------------------------------------------------------------------------- #


def select_subsample(meta: pd.DataFrame, k: int, max_negatives: int = DEFAULT_MAX_NEGATIVES,
                     seed: int = 0) -> np.ndarray:
    """Positional rows of ``meta``: every positive of fold ``k`` plus stratified negatives.

    ``meta`` is the full metadata frame (positional index = cache row) with a
    post-policy ``label`` column (NaN = dropped) and ``outer_fold``. Negatives
    are allocated to sources proportionally to their share of the fold's
    negatives (largest-remainder rounding, so the total is exactly
    ``min(max_negatives, n_neg)``) and drawn without replacement from each
    source with ``np.random.default_rng(seed)``; candidate rows are visited in
    sorted row order so the draw depends only on ``(meta, k, max_negatives,
    seed)``. Returns sorted row indices.
    """
    if "label" not in meta.columns or "outer_fold" not in meta.columns:
        raise ValueError("meta needs 'label' (post-policy) and 'outer_fold' columns")
    if max_negatives < 0:
        raise ValueError("max_negatives must be >= 0")
    label = meta["label"].to_numpy(dtype=float)
    fold = (meta["outer_fold"].to_numpy() == int(k)) & ~np.isnan(label)
    pos = np.flatnonzero(fold & (label == 1))
    neg = np.flatnonzero(fold & (label == 0))
    if len(neg) <= max_negatives:
        chosen = neg
    else:
        sources = meta["source"].to_numpy().astype(str)[neg]
        names, counts = np.unique(sources, return_counts=True)
        exact = counts / counts.sum() * max_negatives
        alloc = np.floor(exact).astype(int)
        short = max_negatives - int(alloc.sum())
        order = np.argsort(-(exact - alloc), kind="stable")  # largest remainders first
        alloc[order[:short]] += 1
        rng = np.random.default_rng(seed)
        picked = []
        for name, n_take in zip(names, alloc):
            cand = neg[sources == name]  # neg is sorted, so cand is too
            picked.append(rng.choice(cand, size=int(n_take), replace=False))
        chosen = np.concatenate(picked) if picked else np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate([pos, chosen]).astype(np.int64))


def subsample_summary(meta: pd.DataFrame, rows: np.ndarray, k: int, max_negatives: int,
                      seed: int, policy: Optional[str] = None) -> dict[str, Any]:
    """The ``subsample.json`` payload: counts by source and label, the seed, the row-order hash."""
    sub = meta.iloc[rows]
    lab = sub["label"].to_numpy(dtype=float)
    by_source = {
        str(s): {"n": int(len(g)), "n_pos": int((g["label"] == 1).sum()), "n_neg": int((g["label"] == 0).sum())}
        for s, g in sub.groupby("source", sort=True)
    }
    return {
        "outer_fold": int(k), "seed": int(seed), "max_negatives": int(max_negatives),
        "label_policy": policy, "n": int(len(rows)), "n_pos": int((lab == 1).sum()),
        "n_neg": int((lab == 0).sum()), "by_source": by_source, "n_meta": int(len(meta)),
        "records_sha256": S.records_sha256([str(r) for r in meta["record"].to_numpy()]),
        "fold_n_pos": int(((meta["outer_fold"] == k) & (meta["label"] == 1)).sum()),
        "fold_n_neg": int(((meta["outer_fold"] == k) & (meta["label"] == 0)).sum()),
    }


def write_subsample(d: Path, meta: pd.DataFrame, rows: np.ndarray, k: int, max_negatives: int,
                    seed: int, policy: Optional[str] = None) -> dict[str, Any]:
    d.mkdir(parents=True, exist_ok=True)
    info = subsample_summary(meta, rows, k, max_negatives, seed, policy)
    np.save(d / "indices.npy", np.asarray(rows, dtype=np.int64))
    (d / "subsample.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def read_subsample(d: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """``(rows, info)`` from ``indices.npy`` / ``subsample.json``; raises if absent."""
    ip, jp = d / "indices.npy", d / "subsample.json"
    if not ip.is_file() or not jp.is_file():
        raise FileNotFoundError(f"{d}: no subsample (indices.npy + subsample.json); run `build` first")
    rows = np.load(ip).astype(np.int64)
    info = json.loads(jp.read_text(encoding="utf-8"))
    if int(info.get("n", -1)) != len(rows):
        raise ValueError(f"{jp} says n={info.get('n')} but indices.npy has {len(rows)} rows")
    return rows, info


def check_subsample_matches(meta: pd.DataFrame, info: Mapping[str, Any]) -> None:
    """The subsample's rows are positions in *this* metadata order, or nothing works."""
    have = S.records_sha256([str(r) for r in meta["record"].to_numpy()])
    want = info.get("records_sha256")
    if want != have:
        raise ValueError(
            f"P1 subsample was selected on record order {str(want)[:12]}..., metadata is "
            f"{have[:12]}...: row-order contract broken; rebuild the P1 cache for this metadata")


# --------------------------------------------------------------------------- #
# Corruption of one record (pure function of the record id)
# --------------------------------------------------------------------------- #


def child_seeds(record: str) -> dict[str, int]:
    """Per-corruption child seeds exactly as ``apply_suite`` draws them for ``record``."""
    rng = P.make_rng(P.record_seed_from_id(record))
    return {name: int(rng.integers(0, 2 ** 63 - 1)) for name in P.CORRUPTIONS}


def corrupt_one(x: np.ndarray, fs: int, record: str, name: str, tier: int) -> np.ndarray:
    """``apply_suite(x, fs, make_rng(record_seed_from_id(record)))[(name, tier)][0]`` without the other cells."""
    corr = P.CORRUPTIONS[name](int(tier), np.random.default_rng(child_seeds(record)[name]))
    y, _ = corr(x, fs)
    return y


def load_raw(wfdb_root: Path | str, record: str) -> tuple[np.ndarray, int]:
    """``(signal [T,12] float64 physical units, fs)`` via the official helper and the anchor's header parser."""
    from src.data.metadata import official_helper

    x, _fields = official_helper().load_signals(os.path.join(str(wfdb_root), record))
    fs = S.read_sampling_rate(wfdb_root, record)
    return np.asarray(x), int(fs)


def preprocess_variants(x: np.ndarray, fs: int, record: str, variants: Sequence[str]) -> dict[str, np.ndarray]:
    """``{variant: float32 [2250, 12]}`` for the requested cells of one loaded record."""
    out: dict[str, np.ndarray] = {}
    for v in variants:
        name, tier = parse_variant(v)
        y = x if name is None else corrupt_one(x, fs, record, name, tier)
        out[v] = S.preprocess_array(y, fs)
    return out


# --------------------------------------------------------------------------- #
# Pool workers (forked; pinned to one thread; no CUDA)
# --------------------------------------------------------------------------- #

_W: dict[str, Any] = {}


def _init_worker(wfdb_root: str, variants: list[str]) -> None:
    from threadpoolctl import threadpool_limits

    for v in S.THREAD_ENV:
        os.environ[v] = "1"
    _W["threads"] = threadpool_limits(limits=1)
    _W["wfdb_root"] = wfdb_root
    _W["variants"] = list(variants)
    S._team()  # imports torch (via team.data) inside the worker; inherited when the parent had it
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001 -- thread count is a speed matter only
        pass


def _process_chunk(chunk: list[tuple[int, str]]) -> list[tuple[int, Optional[dict[str, np.ndarray]], Optional[str]]]:
    """``[(row, {variant: array} | None, error | None)]`` for ``(row, record)`` pairs."""
    out = []
    for row, record in chunk:
        try:
            x, fs = load_raw(_W["wfdb_root"], record)
            out.append((row, preprocess_variants(x, fs, record, _W["variants"]), None))
        except Exception as e:  # noqa: BLE001 -- logged as a failed row, never swallowed
            out.append((row, None, f"{type(e).__name__}: {e}"))
    return out


def _chunks(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i: i + size]


# --------------------------------------------------------------------------- #
# Encoder
# --------------------------------------------------------------------------- #


def load_encoder(encoder_id: str, device: str, encoder_ckpt: Optional[Path | str] = None):
    """``(encoder on device, sha256)``: the verified anchor, or a ``save_encoder`` checkpoint."""
    from src.models import anchor as A

    if encoder_ckpt is not None:
        if encoder_id == ANCHOR_ENCODER_ID:
            raise ValueError(f"--encoder-ckpt must not be keyed as {ANCHOR_ENCODER_ID}")
        enc = A.load_encoder_from_file(encoder_ckpt, device=device)
        return enc, A.sha256_of_file(encoder_ckpt)
    if encoder_id != ANCHOR_ENCODER_ID:
        raise ValueError(f"encoder_id {encoder_id!r} needs an encoder checkpoint (encoder= or --encoder-ckpt)")
    enc = A.load_anchor_encoder(device=device, verify=True)
    return enc, getattr(enc, "anchor_sha256", None)


def _encode(encoder, x: np.ndarray, device) -> dict[str, np.ndarray]:
    import torch
    from src.models.anchor import encode

    with torch.no_grad():
        out = encode(encoder, torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device), batch_leads=True)
    return {name: out[name].float().cpu().numpy() for name in FILES}


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #


def _ensure_memmap(path: Path, n: int, width: int) -> None:
    want = n * S.N_LEADS * width * np.dtype(DTYPE).itemsize
    if path.exists() and path.stat().st_size == want:
        return
    if path.exists():
        raise RuntimeError(f"{path} has {path.stat().st_size} bytes, expected {want} for n={n}, D={width}; "
                           "refusing to overwrite -- delete the variant's files to rebuild")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.truncate(want)


def _write_variant_meta(d: Path, variant: str, done: np.ndarray, *, n: int, width: int, encoder_id: str,
                        encoder_sha256: Optional[str], subsample: Mapping[str, Any]) -> dict[str, Any]:
    name, tier = parse_variant(variant)
    done_arr = np.asarray(done)
    meta = {
        "variant": variant, "corruption": name, "tier": tier,
        "parameters": None if name is None else P.CORRUPTIONS[name].parameters(tier),
        "snr_defined_at": None if name is None else P.SNR_DEFINED_AT,
        "n": int(n), "shape": [int(n), S.N_LEADS, int(width)], "dtype": "float32",
        "files": {f: f"{variant}.{f}.f32" for f in FILES},
        "encoder_id": encoder_id, "sha256": encoder_sha256, "preproc": S.PREPROC_ID,
        "suite_seed": P.SUITE_SEED, "records_sha256": subsample.get("records_sha256"),
        "outer_fold": subsample.get("outer_fold"),
        "n_done": int((done_arr > 0).sum()), "n_failed": int((done_arr == 2).sum()),
        "failed_rows": [int(i) for i in np.flatnonzero(done_arr == 2)],
        "complete": bool((done_arr > 0).all()),
    }
    p = _variant_paths(d, variant)["meta"]
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return meta


def build_p1_features(
    encoder_id: str,
    meta: pd.DataFrame,
    k: int,
    wfdb_root: Path | str = S.DEFAULT_WFDB_ROOT,
    out_root: Path | str = FEATURES_ROOT,
    device: str = "cuda:0",
    encoder=None,
    corruptions: Optional[Sequence[str]] = None,
    tiers: Sequence[int] = P.TIERS,
    jobs: int = 32,
    batch_size: int = 256,
    *,
    encoder_ckpt: Optional[Path | str] = None,
    encoder_sha256: Optional[str] = None,
    max_negatives: int = DEFAULT_MAX_NEGATIVES,
    seed: int = 0,
    chunk_size: int = 4,
    log_every: int = 10,
    label_policy: Optional[str] = None,
    slice_rows: Optional[int] = None,
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Corrupt, preprocess and encode the fold-``k`` subsample into ``<out_root>/<encoder_id>/p1/f<k>``.

    ``meta`` is the full metadata frame with ``outer_fold`` and a post-policy
    ``label`` column (as :func:`src.run.plan_rows` sees it). The subsample is
    selected on the first call and reused afterwards (``indices.npy``);
    variants whose ``.meta.json`` says ``complete`` are skipped (unless
    ``retry_failed`` and they hold failed rows), the others resume from their
    ``.done`` bitmaps, rebuilding rows marked todo *or* failed. ``encoder``
    may be a loaded ``ST_MEM`` (any width ``D``; it is moved to ``device``
    after the pool has forked), otherwise the anchor is loaded, or
    ``encoder_ckpt`` when ``encoder_id`` is not the anchor. Records that fail
    to load are zero-filled and marked ``2``. ``slice_rows`` (default
    ``2 * batch_size``) bounds how many preprocessed records the parent holds;
    the GPU sees batches of ``batch_size``.

    Returns the summary written to ``meta.json``, including the measured
    preprocessing and encoding rates.
    """
    t0 = time.time()
    d = p1_dir(out_root, encoder_id, k)
    variants = variant_names(corruptions, tiers)
    wfdb_root = Path(wfdb_root)
    batch_size = max(1, int(batch_size))
    slice_rows = 2 * batch_size if slice_rows is None else max(1, int(slice_rows))

    if (d / "indices.npy").is_file():
        rows, info = read_subsample(d)
        check_subsample_matches(meta, info)
        if int(info.get("outer_fold", k)) != int(k):
            raise ValueError(f"{d} holds a subsample of fold {info.get('outer_fold')}, not {k}")
    else:
        rows = select_subsample(meta, k, max_negatives, seed)
        if len(rows) == 0:
            raise ValueError(f"fold {k} has no labelled rows")
        info = write_subsample(d, meta, rows, k, max_negatives, seed, label_policy)
    n = len(rows)
    records = [str(r) for r in meta["record"].to_numpy()[rows]]

    def needs_work(v: str) -> bool:
        m = read_variant_meta(d, v)
        if not (m and m.get("complete")):
            return True
        return bool(retry_failed and int(m.get("n_failed", 0)) > 0)

    todo = [v for v in variants if needs_work(v)]
    print(f"[p1] {encoder_id} f{k}: n={n} (pos={info['n_pos']}, neg={info['n_neg']}) "
          f"variants={len(variants)} todo={len(todo)} out={d}", flush=True)
    summary: dict[str, Any] = {
        "encoder_id": encoder_id, "outer_fold": int(k), "n": n, "variants": variants,
        "todo_variants": todo, "subsample": info, "suite": P.describe_suite(),
        "preproc": S.PREPROC_ID, "device": str(device), "jobs": int(jobs), "batch_size": int(batch_size),
        "slice_rows": int(slice_rows), "retry_failed": bool(retry_failed),
    }
    if not todo:
        summary.update(seconds_total=time.time() - t0, complete=True)
        _write_summary(d, summary)
        return summary

    # The pool first: workers fork before the parent imports team.data/torch or
    # touches the encoder, so (in the CLI path) no CUDA context exists yet.
    # _init_worker does the heavy import per worker, as src.data.signals does.
    _torch = sys.modules.get("torch")
    if _torch is not None and _torch.cuda.is_initialized():
        warnings.warn("build_p1_features: forking the preprocessing pool with a live CUDA context in the "
                      "parent (an `encoder=` already on a CUDA device?); workers never touch CUDA, but pass "
                      "the encoder on CPU to avoid this", RuntimeWarning, stacklevel=2)
    ctx = mp.get_context("fork")
    jobs = max(1, min(int(jobs), n))
    pool = ctx.Pool(jobs, initializer=_init_worker, initargs=(str(wfdb_root), todo))
    try:
        if encoder is None:
            encoder, sha = load_encoder(encoder_id, device, encoder_ckpt)
            encoder_sha256 = encoder_sha256 or sha
        else:
            encoder = encoder.to(device).eval()
            if encoder_sha256 is None:
                encoder_sha256 = getattr(encoder, "anchor_sha256", None)
        width = int(encoder.encoder.width)

        mms: dict[str, dict[str, np.memmap]] = {}
        dones: dict[str, np.memmap] = {}
        for v in todo:
            paths = _variant_paths(d, v)
            for f in FILES:
                _ensure_memmap(paths[f], n, width)
                mms.setdefault(v, {})[f] = np.memmap(paths[f], dtype=DTYPE, mode="r+", shape=(n, S.N_LEADS, width))
            dones[v] = S.open_done_bitmap(d / v, n, mode="r+")  # -> <v>.done
            _write_variant_meta(d, v, dones[v], n=n, width=width, encoder_id=encoder_id,
                                encoder_sha256=encoder_sha256, subsample=info)

        # Rows still to build: never done (0) or failed last time (2) in any todo variant.
        pending = np.zeros(n, dtype=bool)
        for v in todo:
            pending |= np.asarray(dones[v]) != 1
        work = [(int(i), records[i]) for i in np.flatnonzero(pending)]
        n_work = len(work)
        slices = list(_chunks(work, slice_rows))
        print(f"[p1] rows to (re)build: {n_work} in {len(slices)} slices of <= {slice_rows}; "
              f"encoder width {width}; sha {str(encoder_sha256)[:12]}", flush=True)

        # Parent-side accumulator for the slice being encoded; the GPU sees batch_size rows at a time.
        buf_rows: list[int] = []
        buf: dict[str, list[np.ndarray]] = {v: [] for v in todo}
        n_pre = n_enc = n_fail = 0
        sec_pre = sec_enc = 0.0
        t_pool = time.time()

        def flush() -> None:
            nonlocal n_enc, sec_enc
            if not buf_rows:
                return
            idx = np.asarray(buf_rows, dtype=np.int64)
            t = time.time()
            for start in range(0, len(idx), batch_size):
                sl = slice(start, start + batch_size)
                for v in todo:
                    x = np.stack(buf[v][sl], axis=0)
                    out = _encode(encoder, x, device)
                    for f in FILES:
                        mms[v][f][idx[sl]] = out[f]
                    dones[v][idx[sl]] = 1
            for v in todo:
                buf[v].clear()
            sec_enc += time.time() - t
            n_enc += len(idx) * len(todo)
            buf_rows.clear()

        def submit(s: list[tuple[int, str]]):
            """``map_async`` one slice; the callback stamps when the pool finished it."""
            box: dict[str, float] = {}
            t_sub = time.time()
            res = pool.map_async(_process_chunk, list(_chunks(s, chunk_size)),
                                 callback=lambda _r: box.__setitem__("t", time.time()))
            return res, t_sub, box

        # Double buffer: at most the slice being encoded and the next one exist in the parent.
        inflight = submit(slices[0]) if slices else None
        for si, _s in enumerate(slices, start=1):
            res, t_sub, box = inflight
            results = res.get()
            sec_pre += box.get("t", time.time()) - t_sub  # the pool's own wall time on this slice
            if si < len(slices):
                inflight = submit(slices[si])  # keeps the pool busy while this slice is encoded
            for chunk in results:
                for row, arrays, err in chunk:
                    if arrays is None:
                        n_fail += 1
                        for v in todo:
                            for f in FILES:
                                mms[v][f][row] = 0.0
                            dones[v][row] = 2
                        print(f"[p1] FAILED row {row} {records[row]}: {err}", flush=True)
                        continue
                    buf_rows.append(row)
                    for v in todo:
                        buf[v].append(arrays[v])
                    n_pre += len(todo)
            flush()
            if si % log_every == 0 or si == len(slices):
                dt = time.time() - t_pool
                done_rows = n_pre // max(len(todo), 1) + n_fail
                print(f"[p1] {done_rows}/{n_work} rows ({done_rows / max(dt, 1e-9):.1f} rec/s overall; "
                      f"preprocess {n_pre / max(sec_pre, 1e-9):.1f}, encode {n_enc / max(sec_enc, 1e-9):.1f} "
                      f"variant-rec/s; failed={n_fail}; {dt/60:.1f} min)", flush=True)
    finally:
        pool.close()
        pool.join()

    for v in todo:
        for f in FILES:
            mms[v][f].flush()
        dones[v].flush()
    vmeta = {v: _write_variant_meta(d, v, dones[v], n=n, width=width, encoder_id=encoder_id,
                                    encoder_sha256=encoder_sha256, subsample=info) for v in todo}
    wall = time.time() - t_pool
    summary.update(
        width=width, encoder_sha256=encoder_sha256, n_rows_built=n_work, n_failed=n_fail, n_slices=len(slices),
        n_variant_records_preprocessed=n_pre, n_variant_records_encoded=n_enc,
        seconds_pool_wall=wall, seconds_preprocess=sec_pre, seconds_encode=sec_enc, seconds_total=time.time() - t0,
        # The CPU rate is the pool's own time (submit -> result ready, summed over
        # slices); the pool and the GPU overlap, so wall time would understate it.
        rate_preprocess_variant_rec_per_s=n_pre / max(sec_pre, 1e-9),
        rate_preprocess_rec_per_s=(n_work - n_fail) / max(sec_pre, 1e-9),
        rate_encode_variant_rec_per_s=n_enc / max(sec_enc, 1e-9),
        complete=all(m["complete"] for m in vmeta.values()),
        variant_meta={v: {kk: m[kk] for kk in ("n_done", "n_failed", "complete")} for v, m in vmeta.items()},
    )
    _write_summary(d, summary)
    print(f"[p1] done: {n_work} rows x {len(todo)} variants in {wall/60:.1f} min "
          f"(preprocess {summary['rate_preprocess_variant_rec_per_s']:.1f} variant-rec/s = "
          f"{summary['rate_preprocess_rec_per_s']:.1f} rec/s; encode {summary['rate_encode_variant_rec_per_s']:.1f} "
          f"variant-rec/s); failed={n_fail}", flush=True)
    return summary


def _write_summary(d: Path, summary: dict[str, Any]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")


def open_variant(d: Path, variant: str, kind: str = "cls") -> tuple[np.memmap, dict[str, Any]]:
    """Read-only memmap ``[n, 12, D]`` and its meta for one complete variant."""
    m = read_variant_meta(d, variant)
    if m is None:
        raise FileNotFoundError(f"{d}: variant {variant!r} has no meta.json; run `build` first")
    if not m.get("complete"):
        raise RuntimeError(f"{d}: variant {variant!r} is incomplete ({m.get('n_done')}/{m.get('n')}); run `build` again")
    n, _, width = m["shape"]
    mm = np.memmap(_variant_paths(d, variant)[kind], dtype=DTYPE, mode="r", shape=(int(n), S.N_LEADS, int(width)))
    return mm, m


# --------------------------------------------------------------------------- #
# Score
# --------------------------------------------------------------------------- #


def load_head(run_dir: Path | str, device: str = "cpu"):
    """``(EnsembleHead, payload)`` from ``results/runs/<run_id>/head.pt`` (``src.run.save_head`` format)."""
    import torch
    from src.models.heads import EnsembleHead

    p = Path(run_dir) / "head.pt"
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing: the run has no fitted head to score")
    payload = torch.load(p, map_location="cpu", weights_only=True)
    head = EnsembleHead(n_leads=int(payload.get("n_leads", 12)), emb_dim=int(payload["emb_dim"]),
                        kind=str(payload.get("kind", "non_linear")))
    head.load_state_dict(payload["state_dict"], strict=True)
    return head.to(device).eval(), payload


def read_run(run_dir: Path | str) -> tuple[dict[str, Any], str, str, dict[str, Any]]:
    """``(cfg, config_text, config_sha, run.json)`` of a finished head run."""
    from src.run import load_config

    run_dir = Path(run_dir)
    cfg, text, sha = load_config(run_dir / "config.yaml")
    rj_path = run_dir / "run.json"
    if not rj_path.is_file():
        raise FileNotFoundError(f"{rj_path} missing: not a finished run")
    rj = json.loads(rj_path.read_text(encoding="utf-8"))
    return cfg, text, sha, rj


def existing_p1_rows(run_id: str, registry_path: Optional[Path]) -> list[dict[str, Any]]:
    from src.eval import registry as R

    return [r for r in R.read(registry_path) if r.get("run_id") == run_id and str(r.get("eval_set", "")).startswith("P1_")]


def score_p1(
    run_dir: Path | str,
    encoder_id: Optional[str] = None,
    k: Optional[int] = None,
    device: str = "cpu",
    *,
    out_root: Path | str = FEATURES_ROOT,
    registry_path: Optional[Path | str] = None,
    task: str = TASK,
    force: bool = False,
    register: bool = True,
    verbose: bool = True,
    allow_partial: bool = False,
) -> dict[str, pd.DataFrame]:
    """Score a run's head under the P1 cache of its encoder and fold; register the rows.

    ``run_dir`` is ``results/runs/<run_id>`` with ``config.yaml``, ``run.json``
    and ``head.pt``. Refuses if ``k`` is not the run's reporting fold, if
    ``encoder_id`` is not the run's ``model``, if the metadata row order is
    not the one the subsample was selected on, or if the run already has
    ``P1_*`` registry rows (unless ``force``, which notes the supersede).
    Frames are built from the run's own label policy; rows the policy drops
    or whose signal failed are excluded.

    ``P1_worst`` means "worst over corruptions and tiers" (ARCHITECTURE.md),
    so registering is refused unless all 21 corrupted cells of the cache are
    complete. ``allow_partial`` registers whatever is complete and appends
    ``n_variants=<m>/21`` to the notes so the digest can tell such rows apart.
    If the subsample was selected under another label policy than the run's,
    ``subsample_policy=<p>`` is appended too (the run's policy may re-label
    some of the subsample's positives as negatives, which then enter the
    frames as extra, un-stratified negatives).

    Returns ``{'P1_<corruption>_s<tier>': DataFrame(record, patient_key,
    source, label, score, clean_score, row, ...)}`` -- the frames
    :func:`src.compass.battery.run_p1` consumed. Registry rows, if written,
    are listed in ``<run_dir>/p1.json``.
    """
    from src import run as RUN
    from src.compass.battery import GROUP_COLUMNS, run_p1
    from src.eval import registry as R
    from src.eval import report
    from src.train.head import predict_head

    t0 = time.time()
    run_dir = Path(run_dir)
    cfg, _text, config_sha, rj = read_run(run_dir)
    run_id = str(rj.get("run_id") or run_dir.name)
    fold = int(rj.get("outer_fold", cfg.get("outer_fold", 0)))
    seed = int(rj.get("seed", 0))
    k = fold if k is None else int(k)
    if k != fold:
        raise ValueError(f"{run_id} reports on outer fold {fold}, not {k}; P1 must score the run's own fold")
    model = str(cfg["model"])
    encoder_id = model if encoder_id is None else str(encoder_id)
    if encoder_id != model:
        raise ValueError(f"{run_id} was fitted on features of {model!r}; refusing to score it on {encoder_id!r}")
    policy = str(cfg["label_policy"])
    if registry_path is None:
        registry_path = RUN._resolve(cfg["registry_path"]) if cfg.get("registry_path") else None
    else:
        registry_path = Path(registry_path)

    prior = existing_p1_rows(run_id, registry_path) if register else []
    supersede = None
    if prior:
        if not force:
            raise RUN.ExistingRunError(
                f"{run_id} already has {len(prior)} P1_* registry rows (first {min(r['timestamp'] for r in prior)}); "
                "the registry is append-only. Re-run with force to supersede.")
        supersede = f"supersedes P1 rows of {run_id} registered {min(r['timestamp'] for r in prior)}"

    d = p1_dir(out_root, encoder_id, k)
    rows, info = read_subsample(d)
    meta = RUN.load_world(cfg)
    labelled = RUN.select_labels(meta, policy)
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    check_subsample_matches(meta, info)
    subsample_policy = info.get("label_policy")
    if subsample_policy in (None, policy):
        subsample_policy = None
    elif verbose:
        print(f"[p1] note: subsample was selected under policy {subsample_policy!r}, run uses {policy!r}; "
              "rows dropped by the run's policy are excluded", flush=True)

    all_cells = [v for v in variant_names() if v != CLEAN]
    variants = [v for v in all_cells if variant_complete(d, v)]
    missing = [v for v in all_cells if v not in variants]
    if not variants:
        raise RuntimeError(f"{d}: no complete corrupted variant; run `build` first")
    if missing and register and not allow_partial:
        raise RuntimeError(
            f"{d}: P1_worst is 'worst over corruptions and tiers' but only {len(variants)}/{len(all_cells)} "
            f"cells are complete; missing {missing}. Finish `build`, or pass allow_partial=True / "
            "--allow-partial to register with n_variants noted.")

    head, payload = load_head(run_dir, device)
    kind = str(payload.get("feature", cfg.get("feature_kind", "cls")))
    clean_mm, clean_meta = open_variant(d, CLEAN, kind)
    if int(clean_meta["shape"][2]) != head.emb_dim:
        raise ValueError(f"head emb_dim {head.emb_dim} != P1 cache width {clean_meta['shape'][2]}")
    valid = np.ones(len(rows), dtype=bool)
    valid[np.asarray(clean_meta.get("failed_rows", []), dtype=np.int64)] = False
    clean_scores = predict_head(head, clean_mm, device).astype(float)

    sub = meta.iloc[rows]
    base = pd.DataFrame({"record": sub["record"].to_numpy(), "patient_key": sub["patient_key"].to_numpy(),
                         "source": sub["source"].to_numpy(), "label": sub["label"].to_numpy(dtype=float)})
    extra = pd.DataFrame({"row": rows})  # PRED_COLUMNS first, then the cache row and grouping columns
    for c in GROUP_COLUMNS:
        if c in sub.columns:
            extra[c] = sub[c].to_numpy()
    labelled_mask = ~np.isnan(base["label"].to_numpy())

    def frame(keep: np.ndarray, score: np.ndarray, clean: Optional[np.ndarray] = None) -> pd.DataFrame:
        f = base.loc[keep].copy()
        f["score"] = score[keep]
        if clean is not None:
            f["clean_score"] = clean[keep]
        f["label"] = f["label"].astype(int)
        return pd.concat([f.reset_index(drop=True), extra.loc[keep].reset_index(drop=True)], axis=1)

    frames: dict[str, pd.DataFrame] = {}
    for v in variants:
        mm, vm = open_variant(d, v, kind)
        keep = valid & labelled_mask
        keep[np.asarray(vm.get("failed_rows", []), dtype=np.int64)] = False
        scores = predict_head(head, mm, device).astype(float)
        name, tier = parse_variant(v)
        frames[P.eval_set_name(name, tier)] = frame(keep, scores, clean_scores)
    clean_frame = frame(valid & labelled_mask, clean_scores)
    report.write_predictions(run_dir, "P1_clean", clean_frame)

    ev = cfg.get("eval", {})
    n_bootstrap = int(ev.get("n_bootstrap", 1000))
    ci_perm = int(ev.get("ci_permutations", 16))
    results = run_p1(frames, n_bootstrap=n_bootstrap, seed=seed, ci_permutations=ci_perm)

    written: list[dict[str, Any]] = []
    if register:
        common = dict(model=model, objective=str(cfg["objective"]), beta=cfg.get("beta"),
                      split=f"outer_fold_{k}", seed=seed, config_sha=config_sha,
                      provisional=bool(cfg.get("provisional", False)))
        tokens = [supersede, f"task={task}", f"policy={policy}"]
        if missing:
            tokens.append(f"n_variants={len(variants)}/{len(all_cells)}")
        if subsample_policy is not None:
            tokens.append(f"subsample_policy={subsample_policy}")
        notes = " ".join(x for x in tokens if x)
        written = RUN.register_results(
            run_id, run_dir, results, common,
            metrics=tuple(ev.get("metrics", report.DEFAULT_METRICS)),
            n_bootstrap=n_bootstrap, ci_permutations=ci_perm,
            point_permutations=int(ev.get("point_permutations", 10**4)),
            interior_point_permutations=int(ev.get("interior_point_permutations", 10**3)),
            n_jobs=int(ev.get("n_jobs", 1)), registry_path=registry_path, git_sha=R.git_sha(), notes=notes)
    summary = {
        "run_id": run_id, "encoder_id": encoder_id, "outer_fold": k, "seed": seed, "feature": kind,
        "p1_dir": str(d), "encoder_sha256": clean_meta.get("sha256"), "n_subsample": int(len(rows)),
        "n_scored": int(len(clean_frame)), "variants": variants, "missing_variants": missing,
        "allow_partial": bool(allow_partial), "subsample_policy": subsample_policy, "policy": policy,
        "eval_sets": sorted({r["eval_set"] for r in written}), "n_registry_rows": len(written),
        "registered": bool(register), "notes": notes if register else None,
        "timestamp": R.utc_now(), "seconds_total": time.time() - t0,
    }
    (run_dir / "p1.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(f"[p1] {run_id}: {len(frames)} variants scored on {len(clean_frame)} rows, "
              f"{len(written)} registry rows, {summary['seconds_total']:.1f}s", flush=True)
    return frames


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _load_meta_for_build(metadata: Path | str, splits: Path | str, policy: str) -> pd.DataFrame:
    from src import run as RUN

    meta = RUN.load_world({"metadata": str(metadata), "splits": str(splits)})
    labelled = RUN.select_labels(meta, policy)
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    return meta


def main(argv: Optional[list[str]] = None) -> int:
    for v in S.THREAD_ENV:  # CLI only: the forked workers pin themselves too
        os.environ.setdefault(v, "1")
    ap = argparse.ArgumentParser(description=__doc__.split("What\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="corrupt + preprocess + encode the fold subsample for one encoder")
    b.add_argument("--encoder-id", required=True)
    b.add_argument("--outer-fold", type=int, required=True)
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--max-negatives", type=int, default=DEFAULT_MAX_NEGATIVES)
    b.add_argument("--encoder-ckpt", default=None, help="save_encoder payload for a non-anchor encoder id")
    b.add_argument("--metadata", default=str(S.DEFAULT_METADATA))
    b.add_argument("--splits", default=str(REPO_ROOT / "configs" / "splits" / "frozen_splits.json"))
    b.add_argument("--wfdb", default=str(S.DEFAULT_WFDB_ROOT))
    b.add_argument("--out-root", default=str(FEATURES_ROOT))
    b.add_argument("--label-policy", default="any_positive")
    b.add_argument("--corruptions", default=None, help="comma-separated subset (default: all)")
    b.add_argument("--tiers", default="1,2,3")
    b.add_argument("--jobs", type=int, default=32)
    b.add_argument("--batch-size", type=int, default=256)
    b.add_argument("--chunk-size", type=int, default=4)
    b.add_argument("--slice-rows", type=int, default=None,
                   help="records per producer slice held in the parent (default 2 x batch size)")
    b.add_argument("--retry-failed", action="store_true",
                   help="also reopen complete variants whose rows failed to load and rebuild those rows")
    b.add_argument("--seed", type=int, default=0, help="negative-subsample seed")

    s = sub.add_parser("score", help="score a run's head on its encoder's P1 cache and register")
    s.add_argument("--run-id", required=True)
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--results-root", default=str(RESULTS_ROOT))
    s.add_argument("--out-root", default=str(FEATURES_ROOT))
    s.add_argument("--registry", default=None, help="override the run config's registry_path")
    s.add_argument("--task", default=TASK)
    s.add_argument("--force", action="store_true", help="supersede existing P1 rows of this run")
    s.add_argument("--no-register", action="store_true", help="score and write predictions only")
    s.add_argument("--allow-partial", action="store_true",
                   help="register even if not all 21 corrupted cells are built (notes n_variants=<m>/21)")
    a = ap.parse_args(argv)

    if a.cmd == "build":
        meta = _load_meta_for_build(a.metadata, a.splits, a.label_policy)
        corr = None if not a.corruptions else [c.strip() for c in a.corruptions.split(",") if c.strip()]
        tiers = [int(t) for t in a.tiers.split(",") if t.strip()]
        summary = build_p1_features(
            a.encoder_id, meta, a.outer_fold, a.wfdb, a.out_root, a.device, None, corr, tiers,
            a.jobs, a.batch_size, encoder_ckpt=a.encoder_ckpt, max_negatives=a.max_negatives,
            seed=a.seed, chunk_size=a.chunk_size, label_policy=a.label_policy, slice_rows=a.slice_rows,
            retry_failed=a.retry_failed)
        return 0 if summary.get("complete") else 1
    run_dir = Path(a.results_root) / a.run_id
    score_p1(run_dir, None, None, a.device, out_root=a.out_root, registry_path=a.registry,
             task=a.task, force=a.force, register=not a.no_register, allow_partial=a.allow_partial)
    return 0


if __name__ == "__main__":
    sys.exit(main())
