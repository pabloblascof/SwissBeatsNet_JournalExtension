"""S9.flaws -- exact duplicate recordings across patients, sources and folds.

Question (R13, threat to internal validity). The frozen split is patient-disjoint
*within* a source (``patient_key`` = ``code15:<patient_id>``,
``samitrop:<exam_id>``, ``ptbxl:<patient_id>``). SaMi-Trop participants were
recruited through the same telehealth network that produced CODE (Cardoso et al.
2016), and no identifier links the two releases. If one physical recording sits
in both releases, or under two CODE patient ids, the split is not disjoint for
that recording and a model can be scored on a record it was trained on.

Method. Every row of the 250 Hz signal cache (anchor_v1 preprocessing,
deterministic) is hashed (BLAKE2b-128 of the float32 bytes). Rows with equal
hashes are identical inputs to every model on the branch. All-zero rows (none
expected) are counted separately. The check finds byte-identical recordings
only; a re-recording of the same person, or a copy at another length or rate,
is not detectable without identifiers.

Output: ``<out>/duplicates.json`` (groups of duplicated rows with source,
patient, fold, label), ``<out>/duplicates_summary.json`` (counts, the largest
groups with their age range, the label-conflict groups, every positive record
with an identical copy in another outer fold) and registry rows
``S9.flaws:dup_*`` / ``leak_*`` (exact counts).

Scope of "identical". Two rows match only when their preprocessed float32
inputs are byte-identical (after resampling to 250 Hz, cropping or padding to
2,250 samples, filtering and per-lead z-scoring). The same tracing stored at
another gain or unit (equal after z-scoring only up to rounding), at another
length or with other padding would not match.

    python -m scripts.experiments.s9_flaws_duplicates --workers 8 [--register]
"""

from __future__ import annotations

import argparse
import hashlib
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
SHAPE = (366185, 2250, 12)
OUT = Path("data/derived/swissbeatsnet_250hz/analysis/s9_flaws")


def hash_rows(block: np.ndarray) -> list[str]:
    """BLAKE2b-128 hex digest of each row's float32 bytes."""
    return [hashlib.blake2b(np.ascontiguousarray(r).tobytes(), digest_size=16).hexdigest() for r in block]


def _hash_range(args: tuple[str, int, int]) -> tuple[int, list[str], list[bool]]:
    path, start, stop = args
    mm = np.memmap(path, dtype=np.float32, mode="r", shape=SHAPE)
    out, zero = [], []
    for s in range(start, stop, 2000):
        e = min(stop, s + 2000)
        blk = np.asarray(mm[s:e])
        out.extend(hash_rows(blk))
        zero.extend((np.abs(blk).reshape(len(blk), -1).max(axis=1) == 0).tolist())
    return start, out, zero


def duplicate_groups(meta: pd.DataFrame, hashes: list[str]) -> list[dict]:
    """Groups of >= 2 rows with identical hashes, described by source/patient/fold/label."""
    df = meta[["record", "source", "patient_key", "outer_fold", "label_any_positive"]].copy()
    df["hash"] = hashes
    groups = []
    for h, g in df.groupby("hash"):
        if len(g) < 2:
            continue
        groups.append({
            "hash": h,
            "n": int(len(g)),
            "records": g["record"].tolist(),
            "sources": sorted(set(g["source"])),
            "n_patients": int(g["patient_key"].nunique()),
            "n_folds": int(g["outer_fold"].nunique()),
            "labels": sorted({float(x) for x in g["label_any_positive"]}),
        })
    return groups


def summarise(groups: list[dict]) -> dict[str, int]:
    """Exact counts over duplicate groups (each group counted once)."""
    return {
        "dup_groups": len(groups),
        "dup_rows": sum(g["n"] for g in groups),
        "dup_groups_cross_source": sum(len(g["sources"]) > 1 for g in groups),
        "dup_groups_cross_patient": sum(g["n_patients"] > 1 for g in groups),
        "dup_groups_cross_fold": sum(g["n_folds"] > 1 for g in groups),
        "dup_groups_label_conflict": sum(len(g["labels"]) > 1 for g in groups),
    }


def characterise(meta: pd.DataFrame, hashes: pd.Series) -> dict[str, int]:
    """Record-level counts: excess copies, cross-patient/cross-fold records, and reporting-fold leakage."""
    m = meta.copy()
    m["hash"] = np.asarray(hashes)
    g = m.groupby("hash")
    m["gsize"] = g["record"].transform("size")
    m["gpat"] = g["patient_key"].transform("nunique")
    m["gfold"] = g["outer_fold"].transform("nunique")
    m["glab"] = g["label_any_positive"].transform("nunique")
    m["gage"] = g["age"].transform("nunique")
    d = m[m["gsize"] > 1]
    cp = d[d["gpat"] > 1]
    out = {
        "dup_rows_positive": int((d["label_any_positive"] == 1).sum()),
        "dup_excess_rows": int(len(d) - d["hash"].nunique()),
        "dup_rows_cross_patient": int(len(cp)),
        "dup_rows_cross_patient_positive": int((cp["label_any_positive"] == 1).sum()),
        "dup_groups_cross_patient_age_differs": int(cp.loc[cp["gage"] > 1, "hash"].nunique()),
        "dup_rows_cross_fold": int((d["gfold"] > 1).sum()),
        "dup_rows_label_conflict": int((d["glab"] > 1).sum()),
    }
    leak = leaked_mask(m)
    fold = m["outer_fold"].to_numpy()
    for k in sorted(m["outer_fold"].unique()):
        out[f"leak_rows_fold{k}"] = int(leak[fold == k].sum())
    out["leak_rows_all_folds"] = int(leak.sum())
    out["leak_rows_all_folds_positive"] = int((leak & (m["label_any_positive"] == 1).to_numpy()).sum())
    # leaked records inside each S4C analogue pool (s9_flaws_data.analogue_pools)
    for name, idx in analogue_pool_index(meta).items():
        out[f"leak_rows_{name}"] = int(leak[idx].sum())
    # within-patient groups and how many of them have consecutive exam ids (max - min = n - 1)
    wp = d[d["gpat"] == 1]
    out["dup_groups_within_patient"] = int(wp["hash"].nunique())
    out["dup_groups_within_patient_consecutive_exam_ids"] = int(sum(
        consecutive(g["exam_id"]) for _, g in wp.groupby("hash"))) if "exam_id" in wp else 0
    return out


def consecutive(exam_ids) -> bool:
    """True when the group's exam ids form one consecutive run (max - min = n - 1)."""
    e = np.sort(pd.to_numeric(pd.Series(exam_ids)).to_numpy())
    return bool(len(e) > 1 and e[-1] - e[0] == len(e) - 1)


def leaked_mask(m: pd.DataFrame) -> np.ndarray:
    """Records with an identical copy (same hash) in another outer fold."""
    out = np.zeros(len(m), dtype=bool)
    for k in sorted(m["outer_fold"].unique()):
        t = (m["outer_fold"] == k).to_numpy()
        out[t] = m.loc[t, "hash"].isin(set(m.loc[~t, "hash"])).to_numpy()
    return out


def analogue_pool_index(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean masks of the S4C analogue pools, as :func:`s9_flaws_data.analogue_pools` defines them."""
    from scripts.experiments import s9_flaws_data as FD
    cols = ["source", "duration_s", FD.LABEL, "normal_ecg", "patient_key", "chagas_raw", "sex"]
    if not set(cols) <= set(meta.columns):
        return {}
    m = FD.prepare(meta[cols].reset_index(drop=True))
    return {name: m.index.isin(d.index) for name, d in FD.analogue_pools(m).items()}


def summary(meta: pd.DataFrame, hashes, groups: list[dict], counts: dict[str, int], n_largest: int = 10) -> dict:
    """The small, committed summary: counts, largest groups, label-conflict groups, leaked positives."""
    m = meta.reset_index(drop=True).copy()
    m["hash"] = np.asarray(hashes)
    by_hash = {h: g for h, g in m[m["hash"].isin({g["hash"] for g in groups})].groupby("hash")}
    largest = []
    for g in sorted(groups, key=lambda g: -g["n"])[:n_largest]:
        r = by_hash[g["hash"]]
        largest.append(dict(n=g["n"], n_patients=g["n_patients"], n_folds=g["n_folds"], sources=g["sources"],
                            labels=g["labels"], age_min=float(r["age"].min()), age_max=float(r["age"].max()),
                            normal_ecg=int((r["normal_ecg"] == 1).sum())))
    leak = leaked_mask(m)
    pools = analogue_pool_index(meta)
    leaked_pos = []
    for i in np.flatnonzero(leak & (m["label_any_positive"] == 1).to_numpy()):
        r = m.iloc[i]
        tw = m[(m["hash"] == r["hash"]) & (m.index != i)]
        leaked_pos.append(dict(
            record=r["record"], outer_fold=int(r["outer_fold"]), duration_s=float(r["duration_s"]),
            normal_ecg=float(r["normal_ecg"]), chagas_raw=float(r["chagas_raw"]), age=float(r["age"]),
            pools=[k for k, v in pools.items() if v[i]],
            twins=dict(n=int(len(tw)), n_patients=int(tw["patient_key"].nunique()),
                       folds=sorted(int(x) for x in tw["outer_fold"].unique()),
                       labels=sorted({float(x) for x in tw["label_any_positive"]}),
                       age_min=float(tw["age"].min()), age_max=float(tw["age"].max()))))
    wp = counts.get("dup_groups_within_patient", 0)
    return dict(
        counts=counts,
        derived=dict(within_patient_consecutive_exam_ids_share=(
            counts.get("dup_groups_within_patient_consecutive_exam_ids", 0) / wp if wp else None)),
        largest_groups=largest,
        label_conflict_groups=[g for g in groups if len(g["labels"]) > 1],
        leaked_positives=leaked_pos,
        note=("byte-identical preprocessed rows only (see the module docstring); full group list in the shared "
              "analysis folder duplicates.json; hashes in row_hashes.parquet"),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--from-hashes", action="store_true", help="reuse <out>/row_hashes.parquet")
    a = ap.parse_args(argv)
    meta = pd.read_parquet(META)
    assert len(meta) == SHAPE[0]
    n = SHAPE[0]
    if a.from_hashes:
        hp = pd.read_parquet(a.out / "row_hashes.parquet")
        assert (hp["record"].to_numpy() == meta["record"].to_numpy()).all()
        prev = json.loads((a.out / "duplicates.json").read_text())
        return _finish(meta, hp["hash"].tolist(), prev["counts"]["all_zero_rows"], a)
    step = (n + a.workers * 4 - 1) // (a.workers * 4)
    jobs = [(str(CACHE), s, min(n, s + step)) for s in range(0, n, step)]
    hashes: list[str] = [""] * n
    zeros = np.zeros(n, dtype=bool)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for start, hs, zs in ex.map(_hash_range, jobs):
            hashes[start:start + len(hs)] = hs
            zeros[start:start + len(zs)] = zs
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"record": meta["record"], "hash": hashes}).to_parquet(a.out / "row_hashes.parquet")
    return _finish(meta, hashes, int(zeros.sum()), a)


def _finish(meta: pd.DataFrame, hashes: list[str], n_zero: int, a) -> int:
    groups = duplicate_groups(meta, hashes)
    counts = summarise(groups)
    counts["all_zero_rows"] = int(n_zero)
    counts.update(characterise(meta, pd.Series(hashes)))
    (a.out / "duplicates.json").write_text(json.dumps({"counts": counts, "groups": groups}, indent=1))
    (a.out / "duplicates_summary.json").write_text(json.dumps(summary(meta, hashes, groups, counts), indent=1))
    print(json.dumps(counts, indent=1))
    if a.register:
        from scripts.experiments.register_analysis import Analysis
        an = Analysis("flaws", "duplicates", script=__file__,
                      params={"cache": "data/cache/signals_250hz.f32", "hash": "blake2b-128 of float32 row bytes",
                              "metadata": "data/cache/metadata.parquet"})
        for k, v in counts.items():
            # a census count of a fixed corpus: exact, no interval (register_analysis `count`)
            an.describe(k, "count", np.ones(v, dtype=bool) if v else np.zeros(0, dtype=bool),
                        notes=f"exact census over all 366,185 cache rows; output {a.out / 'duplicates.json'}")
        an.write_json(a.out / "duplicates_registry.json")
        print(an.report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
