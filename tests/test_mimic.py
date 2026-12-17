"""MIMIC-IV-ECG -> anchor cache (src/data/mimic.py; D-048 arm M), on a fake zip."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

wfdb = pytest.importorskip("wfdb")

from src.data import mimic as MI  # noqa: E402
from src.data import signals as S  # noqa: E402
from src.objectives import data as D  # noqa: E402

MIMIC_ORDER = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]
ROOT = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/"


def _write_record(d: Path, name: str, sig: np.ndarray, leads=MIMIC_ORDER) -> None:
    wfdb.wrsamp(name, fs=500, units=["mV"] * 12, sig_name=list(leads), p_signal=sig, fmt=["16"] * 12,
                adc_gain=[200.0] * 12, baseline=[0] * 12, write_dir=str(d))


def _fake_zip(tmp_path: Path) -> tuple[Path, Path, dict]:
    rng = np.random.default_rng(0)
    raw = tmp_path / "raw"
    raw.mkdir()
    t = np.arange(5000) / 500.0
    recs = {}
    rows = []
    for i, (subj, study) in enumerate([(10000032, 40689238), (10000032, 44458630), (10000117, 45090959)]):
        base = np.sin(2 * np.pi * 1.2 * t)[:, None]
        sig = base * rng.normal(1, 0.3, 12)[None, :] + 0.05 * rng.normal(size=(5000, 12))
        sig[:, 4] += 0.5  # make aVF distinguishable from aVL
        name = str(study)
        if i == 2:
            sig[100:200, 3] = np.nan  # MIMIC-style missing samples
        _write_record(raw, name, sig)
        rel = f"files/p1000/p{subj}/s{study}/{study}"
        recs[rel] = name
        rows.append({"subject_id": subj, "study_id": study, "file_name": study, "ecg_time": "2180-07-23 08:44:00",
                     "path": rel})
    zp = tmp_path / "mimic.zip"
    import hashlib

    files = {}
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    files["record_list.csv"] = buf.getvalue().encode()
    for rel, name in recs.items():
        for ext in (".hea", ".dat"):
            files[rel + ext] = (raw / (name + ext)).read_bytes()
    files["files/p1000/p999/s1/1.hea"] = b"orphan header without .dat\n"
    sums = "".join(f"{hashlib.sha256(b).hexdigest()} {rel}\n" for rel, b in files.items())
    # the second record's .dat is corrupted after its checksum was taken
    rel_bad = list(recs)[1] + ".dat"
    files[rel_bad] = files[rel_bad][:-2] + b"\x00\x01"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr(ROOT + "SHA256SUMS.txt", sums)
        for rel, b in files.items():
            zf.writestr(ROOT + rel, b)
    return zp, raw, recs


def test_lead_permutation():
    perm = MI.lead_permutation(MIMIC_ORDER)
    assert [MIMIC_ORDER[i] for i in perm] == list(MI.CANONICAL_LEADS)
    with pytest.raises(ValueError):
        MI.lead_permutation(MIMIC_ORDER[:11])
    with pytest.raises(ValueError):
        MI.lead_permutation(MIMIC_ORDER[:11] + ["X"])


def test_index_build_and_dataset(tmp_path):
    zp, raw, recs = _fake_zip(tmp_path)
    meta_p = tmp_path / "cache" / "metadata.parquet"
    info = MI.build_index(zp, meta_p)
    assert info["n_indexed"] == 3 and info["n_subjects"] == 2 and info["record_list_sha256_verified"]
    assert info["n_listed_but_missing_from_zip"] == 0
    df = pd.read_parquet(meta_p)
    assert df["record"].is_monotonic_increasing and all(r.startswith(ROOT + "files/") for r in df["record"])
    out = tmp_path / "cache" / "signals_250hz.f32"
    meta = MI.build_cache(zp, meta_p, out, jobs=2, chunk_size=1, shm_root=tmp_path / "shm")
    assert meta["n_done"] == 3 and meta["n_failed"] == 2 and meta["complete"]
    fails = [json.loads(l) for l in (tmp_path / "cache" / "signals_250hz.f32.failed.jsonl").read_text().splitlines()]
    assert sorted("sha256 mismatch" in f["error"] for f in fails) == [False, True]
    assert meta["lead_order"] == list(MI.CANONICAL_LEADS) and meta["preproc"] == S.PREPROC_ID
    mm = S.open_signal_cache(out)
    for row, rec in enumerate(df["record"]):
        name = recs[rec[len(ROOT):]]
        if name in ("45090959", "44458630"):
            assert not mm[row].any()  # failed (NaN / checksum) -> zeros, flagged
            continue
        ref = S.preprocess_record(raw, name)  # the anchor path on the extracted files
        perm = MI.lead_permutation(MIMIC_ORDER)
        assert np.array_equal(mm[row], ref[:, perm])
        assert np.array_equal(mm[row][:, 4], ref[:, 5]) and np.array_equal(mm[row][:, 5], ref[:, 4])
    ds = D.SignalCacheDataset(out)
    assert ds.usable.sum() == 1
    # resumable: a second build has nothing to do and keeps the bitmap
    meta2 = MI.build_cache(zp, meta_p, out, jobs=1, shm_root=tmp_path / "shm2")
    assert meta2["n_failed"] == 2
    m = MI.write_manifest(zp, meta_p, out, tmp_path / "manifest.json")
    assert m["cache"]["n_failed"] == 2 and m["index"]["n_records"] == 3 and len(m["zip"]["sha256"]) == 64
    assert m["sha256sums_verification"]["records_failed_checksum"] == 1
    assert m["sha256sums_verification"]["waveform_files_verified_ok"] == 2
    assert m["dataset"]["doi"] == "10.13026/4nqg-sb35"
