"""S9.flaws -- near-duplicate recordings between SaMi-Trop and CODE-15% (a tolerance check).

Question. ``s9_flaws_duplicates`` finds byte-identical preprocessed rows only.
The same tracing stored in the two releases at another gain or unit, another
length or other padding would escape it. Does any SaMi-Trop recording have a
near-identical CODE-15% recording once gain, per-lead offset and recording
length may differ?

Signature. From each row of the 250 Hz cache, take a window of the valid
(unpadded) region -- a 7.3-s record is zero-padded symmetrically to 2,250
samples, a longer one cropped at the head (``src/data/signals.py``) -- that
starts 1 s into it, so that the resampling and filter transients at the record
edges stay outside. Take the first difference (which removes baseline), average
over blocks of 10 samples (25 Hz), centre each lead and scale it to unit norm,
concatenate the 12 leads and divide by sqrt(12). The dot product of two
signatures is then the mean over leads of the zero-lag Pearson correlation of
the differenced 25 Hz signals. It is invariant to per-lead gain and offset (so
to units and to the per-record z-scoring) and to how much of the tail was
kept. It does not search over time shifts: a copy that starts at another
sample is missed. Two windows are computed in one pass: 1-6 s of the valid
region (records with < 6 s are excluded from it) and 1-3.6 s.

Calibration (run here, before the query).
- **Positive control.** ``--n-pos`` random 10.24-s CODE-15% records are
  re-preprocessed from raw WFDB (``src.data.signals.preprocess_array``) after
  (a) a gain of 0.5, (b) truncation to the 7.335-s format (2,934 samples at
  400 Hz), (c) both, (d) truncation to 5 s; each is compared with its own
  cached row. This is what a copy of one tracing in another format or unit
  looks like to the check.
- **Negative control.** ``--n-neg`` random PTB-XL records (another country;
  no true match exists) are compared with every CODE-15% record: the
  background maximum similarity of unrelated recordings.

Query: every SaMi-Trop record against every CODE-15% record. Reported: the
distribution of each query's maximum similarity, and the numbers of query
records and of pairs at or above 0.95 and 0.99.

History. A first version used the first 7 s / 4 s of the valid region without
differencing. Its positive control showed that edge transients pull some
truncated copies down to a similarity of 0.77-0.80, so the window was moved
1 s in and the signal differenced (chosen on the positive control only).
That first run's query result is kept in ``near_duplicates_v1.json``.

    python -m scripts.experiments.s9_flaws_near_duplicates --workers 12 [--register]

Writes ``<out>/near_duplicates.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CACHE = REPO_ROOT / "data/cache/signals_250hz.f32"
META = REPO_ROOT / "data/cache/metadata.parquet"
WFDB = REPO_ROOT / "data/wfdb"
SHAPE = (366185, 2250, 12)
OUT = Path("data/derived/swissbeatsnet_250hz/analysis/s9_flaws")
CODE, SAMI, PTBXL = "CODE-15%", "SaMi-Trop", "PTB-XL"
TARGET_SR, STANDARD_LEN, POOL = 250, 2250, 10
WINDOWS = {"1-6s": (250, 1250), "1-3.6s": (250, 650)}  # (offset, length) in valid samples
THRESHOLDS = (0.95, 0.99)
BLOCK = 2000
MAX_PAIRS = 10000  # pairs >= 0.9 kept per job (all are counted)


def valid_region(n_samples, fs) -> tuple[np.ndarray, np.ndarray]:
    """``(start, length)`` of the unpadded region of each cache row (the anchor's resample/pad rule)."""
    n = (np.asarray(n_samples, dtype=float) / np.asarray(fs, dtype=float) * TARGET_SR).astype(int)
    length = np.minimum(n, STANDARD_LEN)
    start = np.where(n < STANDARD_LEN, (STANDARD_LEN - n) // 2, 0)
    return start.astype(int), length.astype(int)


def signature(row: np.ndarray, start: int, length: int, window: tuple[int, int]) -> np.ndarray | None:
    """Unit-norm 12-lead signature of ``window`` = (offset, n) valid samples, or None if the row is shorter."""
    off, n = window
    if length < off + n:
        return None
    x = np.asarray(row[start + off - 1:start + off + n], dtype=np.float64)  # one extra sample for the difference
    x = np.diff(x, axis=0)
    x = x.reshape(n // POOL, POOL, x.shape[1]).mean(axis=1)               # 25 Hz
    x = x - x.mean(axis=0, keepdims=True)
    norm = np.linalg.norm(x, axis=0, keepdims=True)
    x = np.where(norm > 1e-8, x / np.where(norm > 1e-8, norm, 1.0), 0.0)   # flat lead -> contributes 0
    return (x.T.reshape(-1) / np.sqrt(x.shape[1])).astype(np.float32)


def signatures(rows: np.ndarray, starts, lengths, window: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Signatures of a block of rows -> ``(sig [m, d], ok [n])`` (rows too short for ``window`` dropped)."""
    out, ok = [], np.zeros(len(rows), dtype=bool)
    for i, (r, s, n) in enumerate(zip(rows, starts, lengths)):
        v = signature(r, int(s), int(n), window)
        if v is not None:
            out.append(v)
            ok[i] = True
    d = 12 * (window[1] // POOL)
    return (np.stack(out) if out else np.zeros((0, d), np.float32)), ok


_Q: dict = {}


def _init(queries: dict) -> None:
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    _Q.update(queries)


def _scan(args) -> dict:
    """Max similarity (and arg) of every query against CODE rows ``[lo, hi)``, per window; pairs >= 0.9."""
    lo, hi, starts, lengths = args
    mm = np.memmap(CACHE, dtype=np.float32, mode="r", shape=SHAPE)
    res = {}
    for w in WINDOWS:
        for qs in _Q[w]:
            nq = len(_Q[w][qs]["sig"])
            res[(w, qs)] = dict(best=np.full(nq, -np.inf, np.float32), arg=np.full(nq, -1, np.int64),
                                n_ge={t: np.zeros(nq, np.int64) for t in THRESHOLDS}, pairs=[])
    for s in range(lo, hi, BLOCK):
        e = min(hi, s + BLOCK)
        blk = np.asarray(mm[s:e])
        for w, win in WINDOWS.items():
            sig, ok = signatures(blk, starts[s - lo:e - lo], lengths[s - lo:e - lo], win)
            if not len(sig):
                continue
            rows = np.arange(s, e)[ok]
            for qs, q in _Q[w].items():
                sim = q["sig"] @ sig.T                                     # [nq, m]
                j = sim.argmax(axis=1)
                b = sim[np.arange(len(j)), j]
                r = res[(w, qs)]
                better = b > r["best"]
                r["best"][better], r["arg"][better] = b[better], rows[j[better]]
                for t in THRESHOLDS:
                    r["n_ge"][t] += (sim >= t).sum(axis=1)
                qi, ci = np.nonzero(sim >= 0.9)
                r["n_ge_0_9"] = r.get("n_ge_0_9", 0) + len(qi)
                room = MAX_PAIRS - len(r["pairs"])
                r["pairs"].extend((int(a), int(rows[c]), float(sim[a, c])) for a, c in list(zip(qi, ci))[:room])
    return res


def positive_control(meta: pd.DataFrame, n: int, seed: int) -> dict:
    """Re-preprocess random 10.24-s CODE-15% records after a gain change and/or truncation; compare."""
    from src.data import signals as S
    mm = np.memmap(CACHE, dtype=np.float32, mode="r", shape=SHAPE)
    starts, lengths = valid_region(meta["n_samples"], meta["fs"])
    cand = np.flatnonzero(((meta["source"] == CODE) & (meta["n_samples"] == 4096)).to_numpy())
    pick = np.random.default_rng(seed).choice(cand, n, replace=False)
    variants = ("identity", "gain", "trunc_7.3s", "gain_trunc_7.3s", "trunc_5s")
    out = {f"{v}|{w}": [] for v in variants for w in WINDOWS}
    for i in pick:
        x = S.load_raw_signal(WFDB, meta["record"].iloc[i])
        fs = int(meta["fs"].iloc[i])
        xs = {"identity": x, "gain": 0.5 * x, "trunc_7.3s": x[:2934], "gain_trunc_7.3s": 0.5 * x[:2934],
              "trunc_5s": x[:5 * fs]}
        for v in variants:
            y = S.preprocess_array(xs[v], fs)
            vs, vl = valid_region([len(xs[v])], [fs])
            for w, win in WINDOWS.items():
                a = signature(np.asarray(mm[i]), int(starts[i]), int(lengths[i]), win)
                b = signature(y, int(vs[0]), int(vl[0]), win)
                if a is not None and b is not None:
                    out[f"{v}|{w}"].append(float(a @ b))
    return {k: dict(n=len(v), min=float(np.min(v)), q10=float(np.quantile(v, 0.1)), median=float(np.median(v)),
                    **{f"share_ge_{t}": float(np.mean(np.asarray(v) >= t)) for t in THRESHOLDS})
            for k, v in out.items() if v}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=1631)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args(argv)
    meta = pd.read_parquet(META, columns=["record", "source", "fs", "n_samples", "patient_key", "label_any_positive"])
    assert len(meta) == SHAPE[0]
    starts, lengths = valid_region(meta["n_samples"], meta["fs"])
    src = meta["source"].to_numpy()

    pos = positive_control(meta, a.n_pos, a.seed)
    print("positive control", json.dumps(pos, indent=1))

    mm = np.memmap(CACHE, dtype=np.float32, mode="r", shape=SHAPE)
    q_rows = {"sami": np.flatnonzero(src == SAMI),
              "ptbxl_control": np.sort(np.random.default_rng(a.seed).choice(np.flatnonzero(src == PTBXL), a.n_neg,
                                                                           replace=False))}
    queries = {w: {} for w in WINDOWS}
    for qs, rows in q_rows.items():
        blk = np.asarray(mm[rows])
        for w, win in WINDOWS.items():
            sig, ok = signatures(blk, starts[rows], lengths[rows], win)
            queries[w][qs] = dict(sig=sig, rows=rows[ok])
    code_rows = np.flatnonzero(src == CODE)
    lo, hi = int(code_rows.min()), int(code_rows.max()) + 1
    assert hi - lo == len(code_rows), "CODE-15% rows are expected to be contiguous in the cache"
    step = -(-(hi - lo) // (a.workers * 4))
    jobs = [(s, min(hi, s + step), starts[s:min(hi, s + step)], lengths[s:min(hi, s + step)])
            for s in range(lo, hi, step)]
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(queries,)) as ex:
        parts = list(ex.map(_scan, jobs))

    rec = meta["record"].to_numpy()
    result: dict = dict(meta=dict(status="exploratory unless registered", windows=WINDOWS, pool=POOL,
                                  thresholds=THRESHOLDS, n_pos_control=a.n_pos, n_neg_control=a.n_neg,
                                  seed=a.seed, code_rows=int(len(code_rows))),
                        positive_control=pos, query={})
    for w in WINDOWS:
        for qs, q in queries[w].items():
            best = np.max(np.stack([p[(w, qs)]["best"] for p in parts]), axis=0)
            which = np.argmax(np.stack([p[(w, qs)]["best"] for p in parts]), axis=0)
            arg = np.array([parts[k][(w, qs)]["arg"][i] for i, k in enumerate(which)])
            n_ge = {t: np.sum([p[(w, qs)]["n_ge"][t] for p in parts], axis=0) for t in THRESHOLDS}
            order = np.argsort(-best)[:10]
            result["query"][f"{w}|{qs}"] = dict(
                n_query=int(len(q["rows"])), n_query_excluded=int(len(q_rows[qs]) - len(q["rows"])),
                n_code_eligible=int((lengths[code_rows] >= sum(WINDOWS[w])).sum()),
                max_similarity=dict(zip(("min", "q50", "q90", "q99", "max"),
                                        map(float, np.quantile(best, [0, 0.5, 0.9, 0.99, 1.0])))),
                **{f"n_query_with_match_ge_{t}": int((best >= t).sum()) for t in THRESHOLDS},
                **{f"n_pairs_ge_{t}": int(n_ge[t].sum()) for t in THRESHOLDS},
                n_pairs_ge_0_9=int(sum(p[(w, qs)].get("n_ge_0_9", 0) for p in parts)),
                top=[dict(query=rec[q["rows"][i]], code=rec[arg[i]], similarity=float(best[i])) for i in order],
            )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "near_duplicates.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "top"} for k, v in result["query"].items()},
                     indent=1))
    if a.register:
        from scripts.experiments.register_analysis import Analysis
        an = Analysis("flaws", "near_duplicates", script=__file__,
                      params={"cache": "data/cache/signals_250hz.f32", "windows": WINDOWS, "pool": POOL,
                              "signature": "first difference, 25 Hz block mean, per-lead unit norm",
                              "thresholds": list(THRESHOLDS), "n_pos": a.n_pos, "n_neg": a.n_neg, "seed": a.seed})
        for w in WINDOWS:
            r = result["query"][f"{w}|sami"]
            wk = w.replace(".", "p")
            an.describe(f"near_dup_sami_code_{wk}_queries", "count", np.ones(r["n_query"], dtype=bool),
                        notes="SaMi-Trop records long enough for the window")
            for t in THRESHOLDS:
                k = r[f"n_query_with_match_ge_{t}"]
                an.describe(f"near_dup_sami_code_{wk}_records_ge_{t}", "count",
                            np.ones(k, dtype=bool) if k else np.zeros(0, dtype=bool),
                            notes=(f"SaMi-Trop records whose nearest CODE-15% signature (window {w} of the valid "
                                   f"region, differenced, 25 Hz) has mean per-lead zero-lag correlation >= {t}; "
                                   f"output {a.out / 'near_duplicates.json'}"))
        an.write_json(a.out / "near_duplicates_registry.json")
        print(an.report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
