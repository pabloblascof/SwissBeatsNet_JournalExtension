"""The split file is immutable once committed, so everything about how it is
built -- patient disjointness, stratification, determinism, the refusal to
overwrite -- is pinned here on a synthetic corpus before it is ever run on
the real one."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data import splits as S
from src.data.labels import apply_all_policies
from src.data.metadata import COLUMNS, age_band, attach_splits


def synthetic_metadata(seed=0, n_code=300, n_sami=60, n_ptb=80) -> pd.DataFrame:
    """A few hundred patients: CODE with repeat exams and conflicting labels,
    SaMi-Trop all positive, PTB-XL all negative with some repeat patients."""
    rng = np.random.default_rng(seed)
    rows = []
    exam_id = 1
    for p in range(n_code):
        n_exams = int(rng.choice([1, 1, 1, 2, 3, 5]))
        positive = rng.random() < 0.15
        conflicting = positive and n_exams > 1 and rng.random() < 0.4
        age = float(rng.integers(20, 85))
        sex = "Male" if rng.random() < 0.5 else "Female"
        for i in range(n_exams):
            y = int(positive) if not conflicting else int(i % 2 == 0)
            rows.append(dict(record=f"code_15/{exam_id}", source="CODE-15%", exam_id=exam_id,
                             patient_key=f"code15:{p}", age=age + i, sex=sex, chagas_raw=y,
                             fs=400, n_samples=2934))
            exam_id += 1
    for p in range(n_sami):
        rows.append(dict(record=f"samitrop/{exam_id}", source="SaMi-Trop", exam_id=exam_id,
                         patient_key=f"samitrop:{exam_id}", age=float(rng.integers(30, 85)),
                         sex="Male" if rng.random() < 0.4 else "Female", chagas_raw=1,
                         fs=400, n_samples=4096))
        exam_id += 1
    for p in range(n_ptb):
        n_exams = int(rng.choice([1, 1, 2]))
        age = float(rng.integers(18, 90))
        sex = "Male" if rng.random() < 0.5 else "Female"
        for i in range(n_exams):
            rows.append(dict(record=f"ptbxl/00000/{exam_id:05d}_hr", source="PTB-XL", exam_id=exam_id,
                             patient_key=f"ptbxl:{p}", age=age, sex=sex, chagas_raw=0,
                             fs=500, n_samples=5000))
            exam_id += 1
    df = pd.DataFrame(rows)
    df["ever_positive"] = df.groupby("patient_key")["chagas_raw"].transform("max").astype(int)
    df = apply_all_policies(df)
    for c in ("1dAVb", "RBBB", "LBBB", "SB", "ST", "AF", "normal_ecg", "n_abnormal",
              "near_normal_six", "label_provenance"):
        df[c] = np.nan
    df["duration_s"] = df["n_samples"] / df["fs"]
    df["age_band"] = age_band(df["age"])
    df["outer_fold"] = -1
    df["inner_fold"] = -1
    df = df.sort_values(["source", "record"]).reset_index(drop=True)
    return df[COLUMNS]


@pytest.fixture
def meta():
    return synthetic_metadata()


def test_patient_table_is_one_row_per_patient_sorted(meta):
    p = S.patient_table(meta)
    assert p["patient_key"].is_unique
    assert p["patient_key"].tolist() == sorted(p["patient_key"])
    assert set(p.columns) == set(S.PATIENT_COLUMNS)
    assert len(p) == meta["patient_key"].nunique()
    # ever_positive is the max over the patient's records
    conflicting = meta.groupby("patient_key")["chagas_raw"].nunique()
    conflicting = conflicting[conflicting > 1].index
    assert len(conflicting) > 0, "synthetic corpus should contain conflicting patients"
    assert (p.set_index("patient_key").loc[conflicting, "ever_positive"] == 1).all()


def test_patient_table_uses_first_record_age(meta):
    p = S.patient_table(meta).set_index("patient_key")
    multi = meta.groupby("patient_key").size()
    pk = multi[multi > 1].index[0]
    first = meta[meta.patient_key == pk].sort_values("exam_id").iloc[0]
    assert p.loc[pk, "age_band"] == first["age_band"]


def test_folds_are_patient_disjoint_and_complete(meta):
    splits = S.build_splits(S.patient_table(meta))
    with_folds = attach_splits(meta, splits)
    S.check_disjoint(with_folds)
    assert (with_folds["outer_fold"] >= 0).all() and (with_folds["inner_fold"] >= 0).all()
    assert set(splits["outer"].values()) == set(range(5))
    assert set(splits["inner"].values()) == set(range(4))
    assert splits["n_patients"] == meta["patient_key"].nunique()
    assert splits["seed"] == 20260923 and splits["n_outer"] == 5 and splits["n_inner"] == 4
    assert splits["stratify"] == ["source", "ever_positive", "age_band", "sex"]
    assert splits["version"] == 1
    assert len(splits["sha256_of_patient_table"]) == 64


def test_inner_partitions_every_outer_training_pool(meta):
    splits = S.build_splits(S.patient_table(meta))
    p = S.patient_table(meta)
    outer = p["patient_key"].map(splits["outer"])
    inner = p["patient_key"].map(splits["inner"])
    for k in range(5):
        pool_inner = inner[outer != k]
        assert set(pool_inner.unique()) == set(range(4))
        # no pool patient is in the reporting fold
        assert not (outer[outer != k] == k).any()


def test_stratification_balances_positives_across_folds(meta):
    p = S.patient_table(meta)
    splits = S.build_splits(p)
    p["outer"] = p["patient_key"].map(splits["outer"])
    for source, sub in p.groupby("source"):
        pos_per_fold = sub.groupby("outer")["ever_positive"].sum()
        n_per_fold = sub.groupby("outer").size()
        assert len(n_per_fold) == 5
        # sizes within +-1 of each other per source and positives within +-1
        # of the expected per-fold share (that is what StratifiedKFold buys us)
        assert n_per_fold.max() - n_per_fold.min() <= max(2, len(sub) * 0.05)
        expected = sub["ever_positive"].sum() / 5
        assert (abs(pos_per_fold - expected) <= max(1.5, 0.25 * expected)).all(), (source, pos_per_fold)


def test_determinism_same_input_same_json(meta):
    a = S.build_splits(S.patient_table(meta))
    b = S.build_splits(S.patient_table(meta.sample(frac=1, random_state=3)))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = S.build_splits(S.patient_table(meta), seed=1)
    assert c["outer"] != a["outer"]


def test_sha256_tracks_the_patient_table(meta):
    p = S.patient_table(meta)
    h = S.sha256_of_patient_table(p)
    assert h == S.sha256_of_patient_table(p.sample(frac=1, random_state=1))
    q = p.copy()
    q.loc[0, "ever_positive"] = 1 - q.loc[0, "ever_positive"]
    assert S.sha256_of_patient_table(q) != h


def test_small_strata_are_merged_and_logged():
    meta = synthetic_metadata(n_code=40, n_sami=3, n_ptb=6)
    p = S.patient_table(meta)
    labels, merged = S.strata(p, min_count=5)
    assert (labels.value_counts() >= 5).all()
    assert merged, "a 3-patient source must have been merged"
    assert all({"stratum", "n", "merged_into"} <= set(m) for m in merged)
    splits = S.build_splits(p)  # must not raise
    assert splits["merged_strata"] == merged


def test_write_refuses_to_overwrite_and_needs_the_flag(tmp_path, meta):
    splits = S.build_splits(S.patient_table(meta))
    out = tmp_path / "frozen_splits.json"
    with pytest.raises(PermissionError):
        S.write_splits(splits, out)
    assert not out.exists()
    S.write_splits(splits, out, force_new_file=True)
    assert out.exists()
    before = out.read_text()
    with pytest.raises(S.SplitFileExists):
        S.write_splits(splits, out, force_new_file=True)
    with pytest.raises(FileExistsError):
        S.write_splits(splits, out)
    assert out.read_text() == before
    assert S.load_splits(out)["outer"] == splits["outer"]


def test_check_disjoint_catches_a_leak(meta):
    splits = S.build_splits(S.patient_table(meta))
    with_folds = attach_splits(meta, splits)
    multi = with_folds.groupby("patient_key").size()
    pk = multi[multi > 1].index[0]
    idx = with_folds.index[with_folds.patient_key == pk][0]
    leaked = with_folds.copy()
    leaked.loc[idx, "outer_fold"] = (leaked.loc[idx, "outer_fold"] + 1) % 5
    with pytest.raises(AssertionError):
        S.check_disjoint(leaked)
    with pytest.raises(KeyError):
        S.check_disjoint(meta.drop(columns=["outer_fold"]))


def test_patient_table_rejects_cross_source_patient(meta):
    bad = meta.copy()
    bad.loc[bad.index[0], "patient_key"] = bad.loc[bad.source == "SaMi-Trop", "patient_key"].iloc[0]
    with pytest.raises(ValueError, match="more than one source"):
        S.patient_table(bad)


def test_cli_build_and_check(tmp_path, meta, capsys):
    mpath = tmp_path / "metadata.parquet"
    meta.to_parquet(mpath, index=False)
    out = tmp_path / "frozen_splits.json"
    assert S.main(["--metadata", str(mpath), "--out", str(out)]) == 1  # no flag
    assert not out.exists()
    assert S.main(["--metadata", str(mpath), "--out", str(out), "--force-new-file-i-understand"]) == 0
    assert S.main(["--metadata", str(mpath), "--out", str(out), "--force-new-file-i-understand"]) == 1
    assert S.main(["--check", "--metadata", str(mpath), "--splits", str(out)]) == 0
    text = capsys.readouterr().out
    assert "matches" in text and "pos_any_positive" in text
    written = S.load_splits(out)
    assert written["seed"] == S.SEED == 20260923
    assert "\n" not in out.read_text()  # indent=None: compact, sorted keys


def test_cli_has_no_seed_flag(tmp_path, meta):
    # The contract fixes the seed; a file drawn with another seed would be a
    # different split wearing the frozen name.
    mpath = tmp_path / "metadata.parquet"
    meta.to_parquet(mpath, index=False)
    out = tmp_path / "frozen_splits.json"
    with pytest.raises(SystemExit):
        S.main(["--metadata", str(mpath), "--out", str(out), "--seed", "1",
                "--force-new-file-i-understand"])
    assert not out.exists()
