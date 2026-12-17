"""Hand-crafted ECG features for the S3.3 classical baseline, cached as a memmap.

What
----
For every row of the anchor's signal cache (``data/cache/signals_250hz.f32``,
float32 ``[N, 2250, 12]`` at 250 Hz after the anchor's preprocessing) this
module computes a fixed-length vector of the features a pre-deep-learning
Chagas classifier would use, and writes

::

    data/cache/features/classical/feats.f32   memmap float32 [N, d], row i = metadata row i
    data/cache/features/classical/names.json  the d feature names, in column order
    data/cache/features/classical/meta.json   n, d, signal_records_sha256, n_failed, complete, ...
    data/cache/features/classical/rows.done   uint8 [N]: 0 pending / 1 built / 2 failed (NaN row)
    data/cache/features/classical/failed.jsonl

The blocks, in column order (see :func:`feature_names`):

* **Rhythm, lead II** (neurokit2 ``ecg_clean`` + ``ecg_peaks``): beat count
  per second, heart-rate mean and std, RR mean / SDNN / RMSSD / pNN50 and the
  RR coefficient of variation.
* **Intervals, lead II** (neurokit2 ``ecg_delineate(method="dwt")``): median
  R-onset-to-R-offset, P-onset-to-R-onset, R-onset-to-T-offset and the
  Bazett-corrected version of the last, in ms. **These are width proxies,
  not clinical QRS/PR/QT durations**, and the columns are named
  ``qrs_width_dwt_ms``, ``pr_dwt_ms``, ``qt_dwt_ms``, ``qtc_dwt_ms`` to say
  so: on real CODE-15% rows the dwt delineator at 250 Hz on the anchor's
  cleaned, per-lead-standardised signal gives a median ``qrs_width_dwt_ms``
  of ~190 ms for near-normal and ~220 ms for bundle-branch-block records
  (about twice physiology, but monotone with true width) and a
  ``pr_dwt_ms`` of ~50-90 ms (about half). This is the "QRS duration proxy"
  of the plan and must be described as a proxy in the paper.
  ``--no-delineate`` drops the block (it is 95% of the extraction cost) and
  the layout shrinks accordingly.
* **Per lead x 12**: RMS, skewness, excess kurtosis, log total power in
  0.5-40 Hz, and the fraction of that power in 0.5-4, 4-15 and 15-40 Hz
  (Welch, ``nperseg=512``).

**Wavelet energies are not included**: ``pywt`` is not installed in the
project environment (checked 2026-09-23) and the plan says to fall back to
scipy-only band powers in that case. The three Welch bands are the
substitute; ``meta.json`` records ``"wavelet": "skipped: not implemented"``
unconditionally (no branch computes wavelet energies, whether or not ``pywt``
happens to import) so the paper cannot claim wavelet features.

Why these choices
-----------------
* The cache is the *anchor's* view of the signal: 250 Hz, per-lead
  standardised, symmetrically zero-padded to 2250 samples (a 7.3 s record
  has ~417 padded zeros). Features are computed on the **unpadded** support
  (:func:`trim_padding`) so that pad length -- which is exactly the
  CODE/SaMi-Trop-vs-PTB-XL duration shortcut of project constraint 3 --
  does not enter the feature vector as an explicit "duration" column. It is
  not fully removed (a longer record has more beats and a tighter spectral
  estimate), and the README of the baseline says so; the point is only that
  the classical baseline is not handed the shortcut as a feature.
* Per-lead standardisation means absolute amplitude is gone; RMS on the
  trimmed support is ~1 for every lead and is kept for cheapness and
  transparency, while skewness and kurtosis carry the morphology (a wide,
  notched QRS or a dominant T wave moves both).
* Every block is wrapped separately: a delineation failure leaves that block
  NaN and the row is still built; only an unreadable / non-finite signal
  marks the row failed (all-NaN, ``rows.done == 2``, logged). The consumer
  (``HistGradientBoostingClassifier``) is NaN-native, so NaN is the honest
  missing value rather than an imputed zero. **Every value written is finite
  or NaN, never +/-inf**: an all-zero lead (~0.3% of CODE-15% rows have one)
  has Welch power 0, and its ``log_power`` and band fractions are NaN rather
  than ``-inf`` / ``0/0``, which downstream probes would reject.

Resumable and parallel like ``src/data/signals.py``: a fork pool over row
chunks, a ``rows.done`` bitmap, and a ``meta.json`` written before the pool
starts so a crashed build still knows the row order it was built for. The
pool workers cap BLAS threads at one.

CLI::

    python -m src.baselines.features_classical [--signals data/cache/signals_250hz.f32]
        [--out-dir data/cache/features/classical] [--jobs 32] [--limit N]
        [--chunk-size 64] [--no-delineate]

Exit code 1 if the cache is incomplete and no ``--limit`` was given.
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
from typing import Any, Iterable, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.signals import (  # noqa: E402
    N_LEADS, SEQ_LEN, open_done_bitmap, open_signal_cache, read_cache_meta,
)

FS = 250
FEATURES_ID = "classical"
FEATURES_DIR = REPO_ROOT / "data" / "cache" / "features" / FEATURES_ID
VERSION = "classical_v2"  # v2: interval columns renamed *_dwt_ms; log_power NaN on zero power
DTYPE = np.float32

LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
LEAD_II = 1

#: Welch bands (Hz) whose power fractions are per-lead features.
BANDS = ((0.5, 4.0), (4.0, 15.0), (15.0, 40.0))
TOTAL_BAND = (0.5, 40.0)
WELCH_NPERSEG = 512

RHYTHM_NAMES = ("beats_per_s", "hr_mean", "hr_std", "rr_mean_ms", "rr_sdnn_ms",
                "rr_rmssd_ms", "rr_pnn50", "rr_cv")
#: Width proxies from dwt delineation -- not clinical durations (see module docstring).
INTERVAL_NAMES = ("qrs_width_dwt_ms", "pr_dwt_ms", "qt_dwt_ms", "qtc_dwt_ms")
PER_LEAD_NAMES = ("rms", "skew", "kurt", "log_power", "bp_0.5_4", "bp_4_15", "bp_15_40")

#: Minimum beats for RR statistics; fewer leaves the rhythm block NaN.
MIN_BEATS = 3
#: Minimum unpadded samples (1 s) below which the row is a failure.
MIN_SAMPLES = FS


#: What ``meta.json`` records for the wavelet block: nothing computes it in any branch.
WAVELET_NOTE = "skipped: not implemented (Welch band powers are the scipy-only fallback)"


def wavelet_available() -> bool:
    """``True`` iff ``pywt`` imports. Informational only: no branch computes wavelet features."""
    try:
        import pywt  # noqa: F401
        return True
    except ImportError:
        return False


def feature_names(delineate: bool = True) -> list[str]:
    """Column names of ``feats.f32`` in order; ``d = len(feature_names(delineate))``."""
    names = list(RHYTHM_NAMES)
    if delineate:
        names += list(INTERVAL_NAMES)
    for lead in LEAD_NAMES:
        names += [f"{lead}_{n}" for n in PER_LEAD_NAMES]
    return names


# ---------------------------------------------------------------------------
# Per-record extraction
# ---------------------------------------------------------------------------


def trim_padding(x: np.ndarray) -> np.ndarray:
    """Drop the anchor's symmetric zero padding: rows where every lead is exactly 0.

    Returns the ``[T', 12]`` support between the first and last non-zero
    sample (interior exact-zero samples are kept). Raises ``ValueError`` if
    fewer than :data:`MIN_SAMPLES` remain (an empty or failed cache row).
    """
    nz = np.flatnonzero(np.any(x != 0, axis=1))
    if nz.size < MIN_SAMPLES:
        raise ValueError(f"only {nz.size} non-zero samples; not a signal")
    return x[nz[0]:nz[-1] + 1]


def rhythm_features(lead_ii: np.ndarray, fs: int = FS) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Rhythm block from lead II; returns ``(features[8], rpeaks or None, cleaned)``.

    Uses ``neurokit2.ecg_clean`` (``neurokit`` method) then ``ecg_peaks``.
    Fewer than :data:`MIN_BEATS` beats leaves the RR statistics NaN but still
    reports the beat density. ``cleaned`` is the filtered lead II, returned so
    :func:`interval_features` does not have to clean it a second time.
    """
    import neurokit2 as nk

    out = np.full(len(RHYTHM_NAMES), np.nan, dtype=np.float64)
    sig = np.asarray(lead_ii, dtype=np.float64)
    duration = len(sig) / fs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cleaned = nk.ecg_clean(sig, sampling_rate=fs, method="neurokit")
        _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, method="neurokit")
    peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64)
    out[0] = len(peaks) / duration
    if len(peaks) < MIN_BEATS:
        return out, (peaks if len(peaks) else None), cleaned
    rr = np.diff(peaks) / fs * 1000.0  # ms
    hr = 60000.0 / rr
    drr = np.diff(rr)
    out[1] = hr.mean()
    out[2] = hr.std(ddof=1) if len(hr) > 1 else np.nan
    out[3] = rr.mean()
    out[4] = rr.std(ddof=1) if len(rr) > 1 else np.nan
    out[5] = np.sqrt(np.mean(drr ** 2)) if len(drr) else np.nan
    out[6] = float(np.mean(np.abs(drr) > 50.0)) if len(drr) else np.nan
    out[7] = out[4] / out[3] if out[3] > 0 else np.nan
    return out, peaks, cleaned


def interval_features(cleaned: np.ndarray, rpeaks: Optional[np.ndarray], fs: int = FS) -> np.ndarray:
    """Interval block: median dwt width proxies (``INTERVAL_NAMES``) in ms via ``ecg_delineate(dwt)``.

    ``cleaned`` is the already-filtered lead II from :func:`rhythm_features`
    (``ecg_clean`` is not re-run here). NaN throughout when delineation
    fails or fewer than :data:`MIN_BEATS` beats were found. Each interval is
    the median over beats where both of its bounds were found; Bazett uses
    the median RR. The values are biased proxies of QRS/PR/QT (module
    docstring), not clinical durations.
    """
    import neurokit2 as nk

    out = np.full(len(INTERVAL_NAMES), np.nan, dtype=np.float64)
    if rpeaks is None or len(rpeaks) < MIN_BEATS:
        return out
    cleaned = np.asarray(cleaned, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, w = nk.ecg_delineate(cleaned, rpeaks, sampling_rate=fs, method="dwt")

    def arr(key: str) -> np.ndarray:
        v = np.asarray(w.get(key, []), dtype=np.float64)
        return v if v.size == len(rpeaks) else np.full(len(rpeaks), np.nan)

    r_on, r_off = arr("ECG_R_Onsets"), arr("ECG_R_Offsets")
    p_on, t_off = arr("ECG_P_Onsets"), arr("ECG_T_Offsets")

    def med_ms(a: np.ndarray, b: np.ndarray) -> float:
        d = (b - a) / fs * 1000.0
        d = d[np.isfinite(d) & (d > 0)]
        return float(np.median(d)) if d.size else np.nan

    out[0] = med_ms(r_on, r_off)
    out[1] = med_ms(p_on, r_on)
    out[2] = med_ms(r_on, t_off)
    rr_s = float(np.median(np.diff(rpeaks))) / fs
    out[3] = out[2] / np.sqrt(rr_s) if np.isfinite(out[2]) and rr_s > 0 else np.nan
    return out


def per_lead_features(x: np.ndarray, fs: int = FS) -> np.ndarray:
    """``[12 * 7]`` block: RMS, skew, kurtosis, log power, three band fractions per lead.

    A lead with zero total power in 0.5-40 Hz (an all-zero lead, which
    ~0.3% of CODE-15% rows carry) gets NaN ``log_power`` and NaN band
    fractions -- never ``-inf`` -- consistent with the NaN-on-failure
    convention of the other blocks. Every returned value is finite or NaN.
    """
    from scipy.signal import welch
    from scipy.stats import kurtosis, skew

    x = np.asarray(x, dtype=np.float64)
    nperseg = min(WELCH_NPERSEG, len(x))
    f, p = welch(x, fs=fs, nperseg=nperseg, axis=0)
    df = f[1] - f[0] if len(f) > 1 else 1.0
    total_mask = (f >= TOTAL_BAND[0]) & (f <= TOTAL_BAND[1])
    total = p[total_mask].sum(axis=0) * df
    rms = np.sqrt(np.mean(x ** 2, axis=0))
    sk = skew(x, axis=0, bias=False)
    ku = kurtosis(x, axis=0, bias=False)
    ok = total > 0
    log_power = np.full_like(total, np.nan)
    log_power[ok] = np.log(total[ok])
    fracs = []
    for lo, hi in BANDS:
        band = p[(f >= lo) & (f < hi)].sum(axis=0) * df
        frac = np.full_like(total, np.nan)
        frac[ok] = band[ok] / total[ok]
        fracs.append(frac)
    cols = np.stack([rms, sk, ku, log_power, *fracs], axis=1)  # [12, 7]
    cols[~np.isfinite(cols)] = np.nan  # e.g. skew/kurtosis of a constant lead
    return cols.reshape(-1)


def extract(x: np.ndarray, fs: int = FS, delineate: bool = True) -> np.ndarray:
    """One cache row ``[2250, 12]`` -> feature vector ``[d]`` (float32, NaN where a block failed).

    Raises on an unusable signal (non-finite values or no unpadded support);
    the builder turns that into a failed row.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != N_LEADS:
        raise ValueError(f"expected [T, {N_LEADS}], got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("non-finite samples")
    x = trim_padding(x)
    lead_ii = x[:, LEAD_II]
    blocks = []
    try:
        rhythm, peaks, cleaned = rhythm_features(lead_ii, fs)
    except Exception:  # neurokit raises a variety of types on degenerate input
        rhythm, peaks, cleaned = np.full(len(RHYTHM_NAMES), np.nan), None, lead_ii
    blocks.append(rhythm)
    if delineate:
        try:
            blocks.append(interval_features(cleaned, peaks, fs))
        except Exception:
            blocks.append(np.full(len(INTERVAL_NAMES), np.nan))
    blocks.append(per_lead_features(x, fs))
    out = np.concatenate(blocks)
    out[~np.isfinite(out)] = np.nan  # the contract: finite or NaN, never inf
    return out.astype(DTYPE)


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------

_SIGNALS: Optional[np.memmap] = None
_DELINEATE = True


def _init_worker(signal_cache: str, delineate: bool) -> None:
    global _SIGNALS, _DELINEATE
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    _SIGNALS = open_signal_cache(signal_cache)
    _DELINEATE = bool(delineate)
    import neurokit2  # noqa: F401  (import once per worker, not per row)


def _process_chunk(rows: list[int]) -> tuple[list[int], np.ndarray, list[tuple[int, str]]]:
    """Features for ``rows``; returns ``(rows, feats[len(rows), d], failed[(row, error)])``."""
    assert _SIGNALS is not None
    d = len(feature_names(_DELINEATE))
    feats = np.full((len(rows), d), np.nan, dtype=DTYPE)
    failed: list[tuple[int, str]] = []
    for j, i in enumerate(rows):
        try:
            feats[j] = extract(np.asarray(_SIGNALS[i]), FS, _DELINEATE)
        except Exception as exc:  # the row is marked failed, the build continues
            failed.append((int(i), f"{type(exc).__name__}: {exc}"))
    return list(rows), feats, failed


def _chunks(items: list[int], size: int) -> Iterable[list[int]]:
    for s in range(0, len(items), size):
        yield items[s:s + size]


def _ensure_memmap(path: Path, n: int, d: int) -> None:
    want = n * d * np.dtype(DTYPE).itemsize
    if path.exists() and path.stat().st_size == want:
        return
    if path.exists():
        raise RuntimeError(f"{path} has {path.stat().st_size} bytes, expected {want} for n={n}, d={d}; "
                           "refusing to overwrite -- delete the directory to rebuild")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.truncate(want)


def _write_meta(out_dir: Path, done: np.ndarray, **fields: Any) -> dict[str, Any]:
    done_arr = np.asarray(done)
    meta = dict(fields)
    meta.update({
        "n_done": int((done_arr > 0).sum()),
        "n_failed": int((done_arr == 2).sum()),
        "failed_rows": [int(i) for i in np.flatnonzero(done_arr == 2)],
        "complete": bool((done_arr > 0).all()),
    })
    tmp = out_dir / "meta.json.tmp"
    with open(tmp, "w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, out_dir / "meta.json")
    return meta


def _signal_state(signal_cache: Path, sig_meta: dict[str, Any], n: int) -> np.ndarray:
    """0 not built, 1 usable, 2 failed -- per row of the signal cache."""
    done_path = Path(str(signal_cache) + ".done")
    if done_path.exists():
        state = np.fromfile(done_path, dtype=np.uint8, count=n)
        if state.shape[0] != n:
            raise RuntimeError(f"{done_path} has {state.shape[0]} rows, expected {n}")
        return state
    state = np.full(n, 1 if sig_meta.get("complete", True) else 0, dtype=np.uint8)
    state[np.asarray(sig_meta.get("failed_rows", []), dtype=np.int64)] = 2
    return state


def build_classical_features(
    signal_cache: Path | str,
    out_dir: Path | str = FEATURES_DIR,
    jobs: int = 8,
    limit: Optional[int] = None,
    chunk_size: int = 64,
    delineate: bool = True,
    log_every: int = 50,
) -> dict[str, Any]:
    """Extract features for every built row of ``signal_cache`` into ``out_dir`` (resumable).

    Rows the signal cache marks failed are marked failed here too and never
    read; rows it has not built yet stay pending. ``limit`` restricts the
    work to the first ``limit`` rows (the memmap is still allocated for all
    ``n``). Returns the meta dict written to ``out_dir/meta.json``.
    """
    signal_cache = Path(signal_cache)
    out_dir = Path(out_dir)
    sig_meta = read_cache_meta(signal_cache)
    n = int(sig_meta["n"])
    names = feature_names(delineate)
    d = len(names)

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        prior = json.loads(meta_path.read_text())
        if prior.get("n") != n or prior.get("signal_records_sha256") != sig_meta.get("records_sha256"):
            raise RuntimeError(f"{meta_path} was built for another signal cache (n={prior.get('n')}); "
                               "refusing to resume into it")
        if prior.get("names") != names:
            raise RuntimeError(f"{meta_path} has a different feature layout (d={prior.get('d')} vs {d}); "
                               "delete the directory to rebuild")
    elif (out_dir / "feats.f32").exists() or (out_dir / "rows.done").exists():
        raise RuntimeError(f"{out_dir} has feats.f32/rows.done without meta.json; delete it to rebuild")

    _ensure_memmap(out_dir / "feats.f32", n, d)
    feats = np.memmap(out_dir / "feats.f32", dtype=DTYPE, mode="r+", shape=(n, d))
    done = open_done_bitmap(out_dir / "rows", n, mode="r+")
    (out_dir / "names.json").write_text(json.dumps(names, indent=1) + "\n")

    state = _signal_state(signal_cache, sig_meta, n)
    newly_failed = (state == 2) & (np.asarray(done) == 0)
    if newly_failed.any():
        feats[newly_failed] = np.nan
        done[newly_failed] = 2
    scope = np.asarray(done).copy()
    scope[state == 0] = 1  # not buildable yet
    if limit is not None:
        scope[int(limit):] = 1
    todo = [int(i) for i in np.flatnonzero(scope == 0)]

    fields = dict(
        version=VERSION, n=n, d=d, names=names, fs=FS, delineate=bool(delineate),
        wavelet=WAVELET_NOTE,
        bands=[list(b) for b in BANDS], signal_cache=str(signal_cache),
        signal_records_sha256=sig_meta.get("records_sha256"), preproc=sig_meta.get("preproc"),
        limit=limit, chunk_size=chunk_size,
    )
    _write_meta(out_dir, done, **fields)  # pins the row order before any work

    t0 = time.time()
    n_ok = n_fail = 0
    print(f"[classical] n={n} d={d} todo={len(todo)} jobs={jobs} out={out_dir}", flush=True)
    if todo:
        ctx = mp.get_context("fork")
        jobs = max(1, min(int(jobs), len(todo)))
        with ctx.Pool(jobs, initializer=_init_worker, initargs=(str(signal_cache), delineate)) as pool, \
                open(out_dir / "failed.jsonl", "a") as flog:
            for k, (rows, block, failed) in enumerate(
                    pool.imap(_process_chunk, _chunks(todo, chunk_size)), start=1):
                idx = np.asarray(rows, dtype=np.int64)
                feats[idx] = block
                done[idx] = 1
                for row, err in failed:
                    done[row] = 2
                    flog.write(json.dumps({"row": row, "error": err}) + "\n")
                n_ok += len(rows) - len(failed)
                n_fail += len(failed)
                if k % log_every == 0 or k * chunk_size >= len(todo):
                    feats.flush()
                    done.flush()
                    flog.flush()
                    dt = time.time() - t0
                    print(f"[classical] {n_ok + n_fail}/{len(todo)} ({(n_ok + n_fail) / max(dt, 1e-9):.1f} rec/s, "
                          f"failed={n_fail}, {dt / 60:.1f} min)", flush=True)
    feats.flush()
    done.flush()
    meta = _write_meta(out_dir, done, **fields)
    print(f"[classical] wrote {meta_path}: done={meta['n_done']}/{n} failed={meta['n_failed']}", flush=True)
    return meta


def open_classical_features(out_dir: Path | str = FEATURES_DIR) -> dict[str, Any]:
    """``{"feats": memmap[N, d], "names": [d], "valid": bool[N], "meta": dict}`` read-only.

    ``valid`` is ``False`` for failed rows (all NaN) and for rows not yet
    built; consumers must drop both.
    """
    out_dir = Path(out_dir)
    mp_ = out_dir / "meta.json"
    if not mp_.exists():
        raise FileNotFoundError(f"{mp_} missing; run python -m src.baselines.features_classical")
    meta = json.loads(mp_.read_text())
    names = json.loads((out_dir / "names.json").read_text())
    n, d = int(meta["n"]), int(meta["d"])
    if len(names) != d:
        raise ValueError(f"{out_dir}: names.json has {len(names)} names, meta.json says d={d}")
    feats = np.memmap(out_dir / "feats.f32", dtype=DTYPE, mode="r", shape=(n, d))
    valid = np.ones(n, dtype=bool)
    valid[np.asarray(meta.get("failed_rows", []), dtype=np.int64)] = False
    done_path = out_dir / "rows.done"
    if done_path.exists():
        valid &= np.fromfile(done_path, dtype=np.uint8, count=n) == 1
    return {"feats": feats, "names": names, "valid": valid, "meta": meta}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signals", default=str(REPO_ROOT / "data" / "cache" / "signals_250hz.f32"))
    ap.add_argument("--out-dir", default=str(FEATURES_DIR))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--no-delineate", action="store_true", help="skip the QRS/PR/QT block (much faster)")
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    meta = build_classical_features(a.signals, a.out_dir, jobs=a.jobs, limit=a.limit,
                                    chunk_size=a.chunk_size, delineate=not a.no_delineate)
    if not meta["complete"] and a.limit is None:
        return 1
    return 0


__all__ = ["BANDS", "FEATURES_DIR", "FEATURES_ID", "FS", "INTERVAL_NAMES", "LEAD_NAMES", "VERSION", "WAVELET_NOTE",
           "build_classical_features", "extract", "feature_names", "interval_features",
           "open_classical_features", "per_lead_features", "rhythm_features", "trim_padding",
           "wavelet_available"]


if __name__ == "__main__":
    sys.exit(main())
