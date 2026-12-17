"""S3.5: the original ST-MEM ViT-B encoder, off the shelf, as a frozen feature extractor.

What
----
The released ST-MEM encoder (Na *et al.*, ICLR 2024; ``st_mem/split_enc``,
code in ``st_mem/repo``) is run *as designed* -- one joint 12-lead sequence of
30 patches x 75 samples per lead, lead embeddings, left/right SEP tokens --
and each lead's tokens are pooled into the per-lead layout
``src.data.features`` writes, ``[N, 12, 768]``:

* ``cls``  -- the lead's left SEP token after the final LayerNorm (the slot the
  anchor's heads read as CLS; ST-MEM never trains SEP as a summary token).
* ``mean`` -- ``norm(mean over the lead's 30 patch tokens)``: ST-MEM's own
  pooling (``ST_MEM_ViT.forward_encoding`` = ``norm(mean over leads and
  patches, SEP removed)``) restricted to one lead. This is the primary
  feature (``feature_kind: mean`` in ``configs/baselines/stmem_offshelf.yaml``).

The same 12 per-lead MLP heads as the anchor then sit on top (the S0.1 recipe
via ``src.run``), so the comparison isolates the encoder's pretraining.

Preprocessing (``preprocess_stmem``) follows the released config
(``st_mem/repo/configs/pretrain/st_mem.yaml``, ``eval_transforms`` of the
downstream config): resample to 250 Hz (``scipy.signal.resample`` to
``int(T * 250 / fs)``), crop 2250 samples, 5th-order Butterworth high-pass
0.67 Hz and low-pass 40 Hz (``sosfiltfilt``), standardise over leads *and*
time jointly (``axis=(-1, -2)``). Two departures, both forced by our data:

1. crop: ST-MEM evaluates three equally spaced 9 s crops (``n_crop``) and
   averages logits; one cached feature row per record means one crop, and we
   take the head (first 2250 samples) -- the anchor's window.
2. records shorter than 9 s: ST-MEM's pipeline drops ECGs under 10 s; ours
   cannot (the 7.3 s CODE-15%/SaMi-Trop format). They are filtered and
   standardised over their valid span and zero-padded symmetrically to 2250,
   exactly the anchor's padding rule. This keeps the D-035 duration cue in the
   input; the L2_* duration-aware proxies and the P4 duration probe measure it.

NaN samples (rare, CODE-15%) are set to zero before filtering.

``--preproc anchor`` instead encodes the anchor's own signal cache
(``signals_250hz.f32``: neurokit cleaning, effective ~0.5-16 Hz band, per-lead
standardisation) -- a variant that separates the input band from the weights.

CLI::

    python -m src.baselines.stmem_offshelf signals --out data/cache/signals_250hz_stmem.f32 --jobs 40
    python -m src.baselines.stmem_offshelf features --encoder-id stmem_offshelf \
        --signals data/cache/signals_250hz_stmem.f32 --device cuda:0
"""

from __future__ import annotations

import hashlib
import importlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
STMEM_REPO = REPO_ROOT / "st_mem" / "repo"
CHUNK_DIR = REPO_ROOT / "st_mem" / "split_enc"
WEIGHTS_PATH = REPO_ROOT / "data" / "cache" / "stmem_weights" / "st_mem_vit_base_encoder.pth"
#: sha256 of the byte-concatenated chunks (the released checkpoint).
WEIGHTS_SHA256 = "6f63d370fd1a2ccf2fbddd681571adf985eeae3f652973f0071342a39b7793d6"

FS = 250
SEQ_LEN = 2250
PATCH_SIZE = 75
N_LEADS = 12
EMB_DIM = 768
N_PATCHES = SEQ_LEN // PATCH_SIZE  # 30
HP_CUTOFF = 0.67
LP_CUTOFF = 40.0
FILTER_ORDER = 5
PREPROC_ID = "stmem_v1"
PREPROC_CONFIG = dict(target_sr=FS, crop="head", crop_length=SEQ_LEN, highpass=HP_CUTOFF,
                      lowpass=LP_CUTOFF, order=FILTER_ORDER, standardize_axis=[-1, -2],
                      pad="symmetric_zero", nan="zero")
DEFAULT_OUT = REPO_ROOT / "data" / "cache" / "signals_250hz_stmem.f32"


# --------------------------------------------------------------------------- #
# Weights and model
# --------------------------------------------------------------------------- #


def assemble_weights(out: Path | str = WEIGHTS_PATH, chunk_dir: Path | str = CHUNK_DIR) -> Path:
    """Concatenate the ``.part*`` chunks into ``out`` (once) and verify the sha256."""
    out = Path(out)
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            for p in sorted(Path(chunk_dir).glob("st_mem_vit_base_encoder.pth.part*")):
                fh.write(p.read_bytes())
        os.replace(tmp, out)
    sha = sha256_of_file(out)
    if sha != WEIGHTS_SHA256:
        raise RuntimeError(f"{out}: sha256 {sha} != released {WEIGHTS_SHA256}")
    return out


def sha256_of_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _stmem_vit_module():
    """Import ``st_mem/repo/models/encoder/st_mem_vit.py`` without leaving a
    top-level ``models`` package on ``sys.path`` for anything else to collide with."""
    name = "models.encoder.st_mem_vit"
    if name in sys.modules and str(STMEM_REPO) in str(getattr(sys.modules[name], "__file__", "")):
        return sys.modules[name]
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "models" or k.startswith("models.")}
    sys.path.insert(0, str(STMEM_REPO))
    try:
        mod = importlib.import_module(name)
    finally:
        sys.path.remove(str(STMEM_REPO))
        ours = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "models" or k.startswith("models.")}
        sys.modules.update(saved)
        sys.modules.update({f"_stmem_repo.{k}": v for k, v in ours.items()})
    return mod


def build_model() -> torch.nn.Module:
    """``st_mem_vit_base(num_leads=12)``, headless, randomly initialised."""
    return _stmem_vit_module().st_mem_vit_base(num_leads=N_LEADS, num_classes=None,
                                               seq_len=SEQ_LEN, patch_size=PATCH_SIZE)


def load_stmem_encoder(device: str | torch.device = "cpu", path: Path | str | None = None) -> torch.nn.Module:
    """The released ViT-B encoder, loaded strictly and verified by hash."""
    path = assemble_weights() if path is None else Path(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = build_model()
    model.load_state_dict(state, strict=True)
    model.stmem_sha256 = sha256_of_file(path)
    return model.to(device).eval()


@torch.no_grad()
def tokens(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pre-norm output tokens ``[B, 12, 32, D]`` (SEP, 30 patches, SEP per lead).

    Replicates ``ST_MEM_ViT.forward_encoding`` up to the last block.
    """
    if x.ndim != 3 or x.shape[1] != SEQ_LEN or x.shape[2] != N_LEADS:
        raise ValueError(f"expected [B, {SEQ_LEN}, {N_LEADS}], got {tuple(x.shape)}")
    device = next(model.parameters()).device
    series = x.to(device=device, dtype=torch.float32).permute(0, 2, 1)  # [B, 12, 2250]
    tok = model.to_patch_embedding(series)  # [B, 12, 30, D]
    b, c, n, _ = tok.shape
    tok = tok + model.pos_embedding[:, 1:n + 1, :].unsqueeze(1)
    sep = model.sep_embedding[None, None, None, :]
    left = sep.expand(b, c, -1, -1) + model.pos_embedding[:, :1, :].unsqueeze(1)
    right = sep.expand(b, c, -1, -1) + model.pos_embedding[:, -1:, :].unsqueeze(1)
    tok = torch.cat([left, tok, right], dim=2)
    lead = torch.stack(list(model.lead_embeddings)).unsqueeze(0).unsqueeze(2)  # [1, 12, 1, D]
    tok = (tok + lead).reshape(b, c * (n + 2), -1)
    tok = model.dropout(tok)
    for i in range(model.depth):
        tok = getattr(model, f"block{i}")(tok)
    return tok.reshape(b, c, n + 2, -1)


@torch.no_grad()
def encode(model: torch.nn.Module, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-lead features of a batch ``[B, 2250, 12]`` (time first, header lead order).

    Returns ``{"cls": [B,12,768], "mean": [B,12,768]}`` (see module doc).
    """
    tok = tokens(model, x)
    cls = model.norm(tok[:, :, 0, :])
    mean = model.norm(tok[:, :, 1:-1, :].mean(dim=2))
    return {"cls": cls.float().contiguous(), "mean": mean.float().contiguous()}


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #

_SOS: dict[str, np.ndarray] = {}


def _sos() -> tuple[np.ndarray, np.ndarray]:
    from scipy.signal import butter

    if not _SOS:
        _SOS["hp"] = butter(FILTER_ORDER, HP_CUTOFF, btype="highpass", fs=FS, output="sos")
        _SOS["lp"] = butter(FILTER_ORDER, LP_CUTOFF, btype="lowpass", fs=FS, output="sos")
    return _SOS["hp"], _SOS["lp"]


def preprocess_stmem(x: np.ndarray, fs: int) -> np.ndarray:
    """ST-MEM preprocessing of a ``[T, 12]`` signal at ``fs`` Hz -> float32 ``[2250, 12]``."""
    from scipy.signal import resample, sosfiltfilt

    sig = np.asarray(x, dtype=np.float64)
    if sig.ndim != 2 or sig.shape[1] != N_LEADS:
        raise ValueError(f"expected [T, {N_LEADS}], got {sig.shape}")
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0).T  # [12, T]
    fs = int(fs)
    if fs != FS:
        sig = resample(sig, int(sig.shape[1] * FS / fs), axis=1)
    sig = sig[:, :SEQ_LEN]  # head crop
    hp, lp = _sos()
    sig = sosfiltfilt(hp, sig, axis=1)
    sig = sosfiltfilt(lp, sig, axis=1)
    loc = sig.mean(keepdims=True)
    scale = sig.std(keepdims=True)
    sig = np.divide(sig - loc, scale, out=np.zeros_like(sig), where=scale != 0)
    missing = SEQ_LEN - sig.shape[1]
    if missing > 0:
        left = missing // 2
        sig = np.pad(sig, ((0, 0), (left, missing - left)))
    return np.ascontiguousarray(sig.T, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Signal cache (same layout and sidecars as src.data.signals)
# --------------------------------------------------------------------------- #

_W: dict[str, Any] = {}


def _init_worker(out_path: str, n: int, wfdb_root: str) -> None:
    from threadpoolctl import threadpool_limits

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    _W["threads"] = threadpool_limits(limits=1)
    _W["mm"] = np.memmap(out_path, dtype=np.float32, mode="r+", shape=(n, SEQ_LEN, N_LEADS))
    _W["wfdb_root"] = wfdb_root


def _process_chunk(chunk):
    from src.data.signals import load_raw_signal, read_sampling_rate

    mm = _W["mm"]
    ok, failed = [], []
    for row, record in chunk:
        try:
            x = load_raw_signal(_W["wfdb_root"], record)
            fs = read_sampling_rate(_W["wfdb_root"], record)
            mm[row] = preprocess_stmem(x, fs)
            ok.append(row)
        except Exception as e:  # noqa: BLE001 -- logged
            mm[row] = 0.0
            failed.append((row, record, f"{type(e).__name__}: {e}"))
    mm.flush()
    return ok, failed


def _write_signal_meta(out_path: Path, done: np.ndarray, base: dict[str, Any]) -> dict[str, Any]:
    from src.data.signals import _sidecar

    d = np.asarray(done)
    meta = dict(base)
    meta.update({"n_done": int((d > 0).sum()), "n_failed": int((d == 2).sum()),
                 "failed_rows": [int(i) for i in np.flatnonzero(d == 2)], "complete": bool((d > 0).all())})
    tmp = _sidecar(out_path, ".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp, _sidecar(out_path, ".json"))
    return meta


def build_stmem_signal_cache(metadata_parquet: Path | str, wfdb_root: Path | str, out_path: Path | str,
                             jobs: int = 16, limit: int | None = None, chunk_size: int = 64) -> dict[str, Any]:
    """Every metadata row through :func:`preprocess_stmem` into a resumable memmap."""
    from src.data.signals import (_ensure_memmap, _sidecar, load_records, open_done_bitmap,
                                  records_sha256, sha256_of_file as _sha)

    out_path = Path(out_path)
    records = load_records(metadata_parquet, limit)
    n = len(records)
    rec_sha = records_sha256(records)
    meta_path = _sidecar(out_path, ".json")
    if meta_path.exists():
        prior = json.loads(meta_path.read_text())
        if prior.get("records_sha256") != rec_sha or prior.get("n") != n or prior.get("preproc") != PREPROC_ID:
            raise RuntimeError(f"{meta_path} was built for another row order or preprocessing")
    elif out_path.exists():
        raise RuntimeError(f"{out_path} exists without {meta_path.name}; delete it to rebuild")
    base = {"n": n, "shape": [n, SEQ_LEN, N_LEADS], "dtype": "float32", "preproc": PREPROC_ID,
            "preproc_config": PREPROC_CONFIG, "metadata_parquet": str(metadata_parquet),
            "metadata_sha256": _sha(metadata_parquet), "records_sha256": rec_sha,
            "wfdb_root": str(wfdb_root), "limit": limit}
    _ensure_memmap(out_path, n)
    done = open_done_bitmap(out_path, n, mode="r+")
    _write_signal_meta(out_path, done, base)
    todo = [(i, r) for i, r in enumerate(records) if done[i] == 0]
    print(f"[stmem-signals] n={n} todo={len(todo)} jobs={jobs} out={out_path}", flush=True)
    t0 = time.time()
    n_ok = n_fail = 0
    if todo:
        from src.data.signals import _team

        _team()  # import the anchor's loader once in the parent; forked workers inherit it
        chunks = [todo[i:i + chunk_size] for i in range(0, len(todo), chunk_size)]
        with mp.get_context("fork").Pool(max(1, min(jobs, len(todo))), initializer=_init_worker,
                                         initargs=(str(out_path), n, str(wfdb_root))) as pool, \
                open(_sidecar(out_path, ".failed.jsonl"), "a") as flog:
            for k, (ok, failed) in enumerate(pool.imap(_process_chunk, chunks), start=1):
                for row in ok:
                    done[row] = 1
                for row, record, err in failed:
                    done[row] = 2
                    flog.write(json.dumps({"row": row, "record": record, "error": err}) + "\n")
                n_ok += len(ok)
                n_fail += len(failed)
                done.flush()
                if k % 100 == 0 or k == len(chunks):
                    dt = time.time() - t0
                    print(f"[stmem-signals] {n_ok + n_fail}/{len(todo)} ({(n_ok + n_fail) / max(dt, 1e-9):.1f} rec/s,"
                          f" failed={n_fail}, {dt / 60:.1f} min)", flush=True)
    meta = _write_signal_meta(out_path, done, base)
    print(f"[stmem-signals] done={meta['n_done']}/{n} failed={meta['n_failed']}", flush=True)
    return meta


# --------------------------------------------------------------------------- #
# Feature cache (the src.data.features layout)
# --------------------------------------------------------------------------- #


def build_stmem_features(encoder_id: str, signal_cache: Path | str, out_dir: Path | str | None = None,
                         device: str = "cuda:0", batch_size: int = 128, limit: int | None = None,
                         model: torch.nn.Module | None = None) -> dict[str, Any]:
    """Write ``cls.f32``/``mean.f32``/``rows.done``/``meta.json`` exactly as ``src.data.features`` does."""
    from src.data import features as F
    from src.data.signals import open_done_bitmap, open_signal_cache, read_cache_meta

    signal_cache = Path(signal_cache)
    out_dir = F.features_dir(encoder_id) if out_dir is None else Path(out_dir)
    sig_meta = read_cache_meta(signal_cache)
    n = int(sig_meta["n"])
    signals = open_signal_cache(signal_cache)
    model = load_stmem_encoder(device) if model is None else model.to(device).eval()
    sha = getattr(model, "stmem_sha256", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    mms = {}
    for name in F.FILES:
        p = out_dir / f"{name}.f32"
        F._ensure_memmap(p, n)
        mms[name] = np.memmap(p, dtype=np.float32, mode="r+", shape=(n, N_LEADS, EMB_DIM))
    done = open_done_bitmap(out_dir / "rows", n, mode="r+")
    source = F._source_state(signal_cache, sig_meta, n)
    done[(source == 2) & (np.asarray(done) == 0)] = 2
    scope = np.asarray(done).copy()
    scope[source == 0] = 1
    if limit is not None:
        scope[int(limit):] = 1
    ranges = F._pending_ranges(scope, batch_size)
    n_todo = sum(e - s for s, e in ranges)
    print(f"[stmem-features] {encoder_id}: n={n} todo={n_todo} device={device}", flush=True)
    t0 = time.time()
    n_done = 0
    for k, (s, e) in enumerate(ranges, start=1):
        x = torch.from_numpy(np.array(signals[s:e], dtype=np.float32))
        out = encode(model, x)
        for name in F.FILES:
            mms[name][s:e] = out[name].cpu().numpy()
        done[s:e] = 1
        n_done += e - s
        if k % 50 == 0 or k == len(ranges):
            for name in F.FILES:
                mms[name].flush()
            done.flush()
            dt = time.time() - t0
            print(f"[stmem-features] {n_done}/{n_todo} ({n_done / max(dt, 1e-9):.1f} rec/s, {dt / 60:.1f} min)",
                  flush=True)
    for name in F.FILES:
        mms[name].flush()
    done.flush()
    d = np.asarray(done)
    meta = {"n": n, "encoder_id": encoder_id, "sha256": sha, "preproc": sig_meta.get("preproc"),
            "shape": [n, N_LEADS, EMB_DIM], "dtype": "float32", "files": {f: f"{f}.f32" for f in F.FILES},
            "signal_cache": str(signal_cache), "signal_records_sha256": sig_meta.get("records_sha256"),
            "n_done": int((d > 0).sum()), "n_failed": int((d == 2).sum()),
            "failed_rows": [int(i) for i in np.flatnonzero(d == 2)], "complete": bool((d > 0).all()),
            "batch_size": batch_size, "device": str(device),
            "encoder": "ST-MEM ViT-B released weights (st_mem/split_enc), joint 12-lead forward",
            "pooling": {"cls": "norm(left SEP token of the lead)",
                        "mean": "norm(mean of the lead's 30 patch tokens)"}}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[stmem-features] wrote {out_dir / 'meta.json'}: done={meta['n_done']}/{n}", flush=True)
    return meta


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("CLI::")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("signals")
    s.add_argument("--metadata", default=str(REPO_ROOT / "data" / "cache" / "metadata.parquet"))
    s.add_argument("--wfdb", default=str(REPO_ROOT / "data" / "wfdb"))
    s.add_argument("--out", default=str(DEFAULT_OUT))
    s.add_argument("--jobs", type=int, default=16)
    s.add_argument("--limit", type=int, default=None)
    f = sub.add_parser("features")
    f.add_argument("--encoder-id", required=True)
    f.add_argument("--signals", default=str(DEFAULT_OUT))
    f.add_argument("--out-dir", default=None)
    f.add_argument("--device", default="cuda:0")
    f.add_argument("--batch-size", type=int, default=128)
    f.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "signals":
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(v, "1")
        meta = build_stmem_signal_cache(args.metadata, args.wfdb, args.out, args.jobs, args.limit)
        return 0 if meta["complete"] else 1
    meta = build_stmem_features(args.encoder_id, args.signals, args.out_dir, args.device, args.batch_size,
                                args.limit)
    return 0 if meta["complete"] or args.limit is not None else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
