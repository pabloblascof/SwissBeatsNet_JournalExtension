"""metadata.parquet is the row order of every cache and the only place the
patient/label join happens, so header parsing, the joins, the derived columns
and the split attachment are each pinned on small synthetic inputs."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import wfdb

from src.data import metadata as M

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def write_record(folder, name, *, fs=400, n=2934, age=50, sex="Male", label=True,
                 source="CODE-15%", seed=0):
    """A tiny 12-lead WFDB record the way prepare_*_data.py writes one."""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    d = rng.integers(-1000, 1000, size=(n, 12)).astype(np.int32)
    comments = [f"Age: {age}", f"Sex: {sex}", f"Chagas label: {label}", f"Source: {source}"]
    wfdb.wrsamp(name, fs=fs, units=["mV"] * 12, sig_name=LEADS, d_signal=d,
                fmt=["16"] * 12, adc_gain=[1000] * 12, baseline=[0] * 12,
                write_dir=str(folder), comments=comments)


# --------------------------------------------------------------------------
# header parsing
# --------------------------------------------------------------------------


def test_parse_header_reads_the_challenge_fields(tmp_path):
    write_record(tmp_path / "code_15", "1234567", fs=400, n=2934, age=50, sex="Male",
                 label=True, source="CODE-15%")
    row = M.parse_header(tmp_path / "code_15" / "1234567.hea", tmp_path)
    assert row == {
        "record": "code_15/1234567", "source": "CODE-15%", "age": 50.0, "sex": "Male",
        "chagas_raw": 1, "fs": 400.0, "n_samples": 2934,
    }


def test_parse_header_uses_the_official_helper_not_the_patched_one():
    h = M.official_helper()
    assert h.__file__.endswith("helper_code.py")
    assert not h.__file__.endswith("helper_code_patched.py")
    assert h.compute_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == (1.0, 1.0)


def _rewrite_label(hea, value):
    lines = hea.read_text().splitlines()
    lines = [f"# Chagas label: {value}" if l.startswith("# Chagas label:") else l for l in lines]
    hea.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("value", ["Unknown", "nan", "Ture", ""])
def test_parse_header_rejects_unrecognised_chagas_label(tmp_path, value):
    # sanitize_boolean_value returns NaN for these and bool(nan) is True: an
    # unchecked parse would record a silent positive.
    write_record(tmp_path / "code_15", "42", label=True)
    hea = tmp_path / "code_15" / "42.hea"
    _rewrite_label(hea, value)
    with pytest.raises(ValueError, match=r"42\.hea.*Chagas label"):
        M.parse_header(hea, tmp_path)
    with pytest.raises(ValueError, match=r"42\.hea"):
        M.scan_wfdb(tmp_path, jobs=1)


def test_parse_header_accepts_the_converters_spellings(tmp_path):
    write_record(tmp_path / "code_15", "43", label=False)
    hea = tmp_path / "code_15" / "43.hea"
    for value, expect in (("True", 1), ("False", 0), ("1", 1), ("0", 0), ("yes", 1), ("no", 0)):
        _rewrite_label(hea, value)
        assert M.parse_header(hea, tmp_path)["chagas_raw"] == expect


def test_parse_header_names_the_file_on_any_failure(tmp_path):
    write_record(tmp_path / "code_15", "44", label=True)
    hea = tmp_path / "code_15" / "44.hea"
    lines = [l for l in hea.read_text().splitlines() if not l.startswith("# Chagas label:")]
    hea.write_text("\n".join(lines) + "\n")  # label line absent: get_label raises Exception
    with pytest.raises(ValueError, match=r"44\.hea.*No label"):
        M.parse_header(hea, tmp_path)


def test_scan_skips_records_whose_dat_is_missing(tmp_path):
    write_record(tmp_path / "samitrop", "100", label=True, source="SaMi-Trop")
    write_record(tmp_path / "samitrop", "101", label=True, source="SaMi-Trop")
    os.remove(tmp_path / "samitrop" / "101.dat")  # a half-written record
    (tmp_path / "samitrop" / "102.hea").write_text("102 12 400 100\n" + "".join(
        f"102.dat 16 1000(0)/mV 16 0 0 0 0 {l}\n" for l in LEADS) + "# Age: 1\n# Sex: Male\n"
        "# Chagas label: True\n# Source: SaMi-Trop\n")
    df = M.scan_wfdb(tmp_path, jobs=1)
    assert df["record"].tolist() == ["samitrop/100"]


def test_scan_parallel_matches_serial(tmp_path):
    for i in range(6):
        write_record(tmp_path / "code_15", str(1000 + i), seed=i, label=bool(i % 2))
    serial = M.scan_wfdb(tmp_path, jobs=1).sort_values("record").reset_index(drop=True)
    parallel = M.scan_wfdb(tmp_path, jobs=2, chunksize=1).sort_values("record").reset_index(drop=True)
    pd.testing.assert_frame_equal(serial, parallel)
    assert len(serial) == 6


# --------------------------------------------------------------------------
# PTB-XL scp_codes
# --------------------------------------------------------------------------


def test_parse_scp_codes_default_is_code_present():
    # PTB-XL stores rhythm statements with likelihood 0 ("not given"), so a
    # listed AFIB at 0.0 is present under the default rule.
    s = "{'NORM': 100.0, 'SR': 0.0, 'AFIB': 0.0, '1AVB': 80.0}"
    assert M.PTBXL_PRESENCE_DEFAULT == "code_present"
    out = M.parse_scp_codes(s)
    assert out == {"1dAVb": 1.0, "RBBB": 0.0, "LBBB": 0.0, "SB": 0.0, "ST": 0.0,
                   "AF": 1.0, "normal_ecg": 1.0}
    assert M.parse_scp_codes(s, presence="code_present") == out


def test_parse_scp_codes_likelihood_rule_is_explicit_opt_in():
    s = "{'NORM': 100.0, 'SR': 0.0, 'AFIB': 0.0, '1AVB': 80.0}"
    alt = M.parse_scp_codes(s, presence="likelihood_gt_0")
    assert alt["AF"] == 0.0 and alt["1dAVb"] == 1.0 and alt["RBBB"] == 0.0


def test_parse_scp_codes_all_six_mapped():
    s = "{'1AVB': 50.0, 'CRBBB': 100.0, 'CLBBB': 100.0, 'SBRAD': 100.0, 'STACH': 100.0, 'AFIB': 100.0}"
    out = M.parse_scp_codes(s)
    assert all(out[c] == 1.0 for c in M.SIX)
    assert out["normal_ecg"] == 0.0


def test_parse_scp_codes_rejects_garbage():
    with pytest.raises(ValueError):
        M.parse_scp_codes("[1, 2]")
    with pytest.raises(ValueError):
        M.parse_scp_codes("{}", presence="whatever")


def test_load_ptbxl_source(tmp_path):
    csv = tmp_path / "ptbxl_database.csv"
    pd.DataFrame({
        "ecg_id": [1, 2], "patient_id": [15709.0, 13243.0], "age": [56.0, 19.0], "sex": [1, 0],
        "scp_codes": ["{'NORM': 100.0, 'SR': 0.0}", "{'CRBBB': 100.0, 'AFIB': 0.0}"],
        "filename_hr": ["records500/00000/00001_hr", "records500/00000/00002_hr"],
    }).to_csv(csv, index=False)
    out = M.load_ptbxl_source(csv)
    assert out["patient_id"].tolist() == [15709, 13243]
    assert out["patient_id"].dtype.kind == "i"
    assert out.loc[1, "RBBB"] == 1.0 and out.loc[1, "AF"] == 1.0 and out.loc[0, "normal_ecg"] == 1.0
    strict = M.load_ptbxl_source(csv, presence="likelihood_gt_0")
    assert strict.loc[1, "RBBB"] == 1.0 and strict.loc[1, "AF"] == 0.0


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------


def synthetic_headers():
    rows = [
        # CODE: patient 7 has two exams, one positive; patient 8 one exam
        dict(record="code_15/300", source="CODE-15%", age=45.0, sex="Male", chagas_raw=1, fs=400.0, n_samples=2934),
        dict(record="code_15/100", source="CODE-15%", age=44.0, sex="Male", chagas_raw=0, fs=400.0, n_samples=4096),
        dict(record="code_15/200", source="CODE-15%", age=70.0, sex="Female", chagas_raw=0, fs=400.0, n_samples=2934),
        dict(record="samitrop/500", source="SaMi-Trop", age=60.0, sex="Female", chagas_raw=1, fs=400.0, n_samples=2934),
        dict(record="ptbxl/00000/00001_hr", source="PTB-XL", age=39.0, sex="Female", chagas_raw=0, fs=500.0, n_samples=5000),
        dict(record="ptbxl/00000/00002_hr", source="PTB-XL", age=61.0, sex="Male", chagas_raw=0, fs=500.0, n_samples=5000),
    ]
    return pd.DataFrame(rows)


def synthetic_sources():
    code = pd.DataFrame({
        "exam_id": [100, 200, 300], "patient_id": [7, 8, 7],
        "1dAVb": [0.0, 0.0, 1.0], "RBBB": [0.0, 1.0, 0.0], "LBBB": [0.0] * 3,
        "SB": [0.0] * 3, "ST": [0.0] * 3, "AF": [0.0] * 3, "normal_ecg": [1.0, 0.0, 0.0],
    })
    sami = pd.DataFrame({"exam_id": [500], "normal_ecg": [0.0]})
    ptb = pd.DataFrame({
        "exam_id": [1, 2], "patient_id": [15709, 15709],
        "1dAVb": [0.0, 0.0], "RBBB": [0.0, 0.0], "LBBB": [0.0, 0.0], "SB": [0.0, 0.0],
        "ST": [0.0, 0.0], "AF": [0.0, 1.0], "normal_ecg": [1.0, 0.0],
    })
    return code, sami, ptb


def test_assemble_columns_order_and_keys():
    df = M.assemble(synthetic_headers(), *synthetic_sources())
    assert list(df.columns) == M.COLUMNS
    # sorted by (source, record); CODE-15% < PTB-XL < SaMi-Trop lexically
    assert df["record"].tolist() == [
        "code_15/100", "code_15/200", "code_15/300",
        "ptbxl/00000/00001_hr", "ptbxl/00000/00002_hr", "samitrop/500",
    ]
    assert df["patient_key"].tolist() == [
        "code15:7", "code15:8", "code15:7", "ptbxl:15709", "ptbxl:15709", "samitrop:500",
    ]
    assert df["exam_id"].tolist() == [100, 200, 300, 1, 2, 500]
    for c in ("exam_id", "chagas_raw", "ever_positive", "fs", "n_samples", "outer_fold", "inner_fold"):
        assert df[c].dtype.kind == "i", c


def test_assemble_derived_columns():
    df = M.assemble(synthetic_headers(), *synthetic_sources()).set_index("record")
    # ever_positive is patient-level
    assert df.loc["code_15/100", "ever_positive"] == 1
    assert df.loc["code_15/100", "chagas_raw"] == 0
    assert df.loc["code_15/100", "label_any_positive"] == 1.0
    assert np.isnan(df.loc["code_15/100", "label_drop_conflicting"])
    assert df.loc["code_15/200", "ever_positive"] == 0
    # six + near-normal
    assert df.loc["code_15/100", "n_abnormal"] == 0 and df.loc["code_15/100", "near_normal_six"] == 1.0
    assert df.loc["code_15/300", "n_abnormal"] == 1 and df.loc["code_15/300", "near_normal_six"] == 0.0
    assert np.isnan(df.loc["samitrop/500", "RBBB"]) and np.isnan(df.loc["samitrop/500", "n_abnormal"])
    assert np.isnan(df.loc["samitrop/500", "near_normal_six"])
    assert df.loc["samitrop/500", "normal_ecg"] == 0.0
    assert df.loc["ptbxl/00000/00002_hr", "AF"] == 1.0
    # acquisition
    assert df.loc["code_15/100", "duration_s"] == pytest.approx(10.24)
    assert df.loc["ptbxl/00000/00001_hr", "duration_s"] == pytest.approx(10.0)
    # age bands, inclusive 40-60
    assert df.loc["ptbxl/00000/00001_hr", "age_band"] == "<40"     # 39
    assert df.loc["code_15/100", "age_band"] == "40-60"            # 44
    assert df.loc["samitrop/500", "age_band"] == "40-60"           # 60
    assert df.loc["ptbxl/00000/00002_hr", "age_band"] == ">60"     # 61
    # provenance
    assert df.loc["code_15/100", "label_provenance"] == "code15_text_mined"
    assert df.loc["ptbxl/00000/00001_hr", "label_provenance"] == "ptbxl_cardiologist_scp:code_present"
    strict = M.assemble(synthetic_headers(), *synthetic_sources(), ptbxl_presence="likelihood_gt_0")
    assert strict.set_index("record").loc["ptbxl/00000/00001_hr", "label_provenance"].endswith("likelihood_gt_0")
    assert (df["outer_fold"] == -1).all()


def test_age_band_edges():
    b = M.age_band(pd.Series([39.9, 40.0, 60.0, 60.1, np.nan]))
    assert b.tolist()[:4] == ["<40", "40-60", "40-60", ">60"]
    assert pd.isna(b.iloc[4])


def test_assemble_refuses_orphan_records():
    code, sami, ptb = synthetic_sources()
    with pytest.raises(ValueError, match="no row in the source table"):
        M.assemble(synthetic_headers(), code[code.exam_id != 200], sami, ptb)
    with pytest.raises(ValueError, match="was not given"):
        M.assemble(synthetic_headers(), code, None, ptb)


def test_assemble_refuses_records_not_under_their_source_folder():
    # A scan rooted at data/wfdb/samitrop writes "100726", not "samitrop/100726".
    h = synthetic_headers()
    _, sami, _ = synthetic_sources()
    bad = h[h.source == "SaMi-Trop"].assign(record="500")
    with pytest.raises(ValueError, match="--wfdb must be the data/wfdb root"):
        M.assemble(bad, samitrop=sami)
    swapped = h[h.source == "SaMi-Trop"].assign(record="code_15/500")
    with pytest.raises(ValueError, match="source folder"):
        M.assemble(swapped, samitrop=sami)
    assert M.SOURCE_FOLDER == {"CODE-15%": "code_15", "SaMi-Trop": "samitrop", "PTB-XL": "ptbxl"}


def test_cli_refuses_a_per_source_wfdb_root(tmp_path):
    root = tmp_path / "wfdb"
    write_record(root / "samitrop", "500", label=True, source="SaMi-Trop")
    src = tmp_path / "src"
    src.mkdir()
    pd.DataFrame({"exam_id": [500], "normal_ecg": [False]}).to_csv(src / "exams_samitrop.csv", index=False)
    with pytest.raises(ValueError, match="data/wfdb root"):
        M.main(["--wfdb", str(root / "samitrop"), "--source", str(src),
                "--out", str(tmp_path / "m.parquet"), "--jobs", "1"])


def test_assemble_only_needs_tables_for_sources_present():
    h = synthetic_headers()
    h = h[h.source == "SaMi-Trop"]
    _, sami, _ = synthetic_sources()
    df = M.assemble(h, samitrop=sami)
    assert len(df) == 1 and df["patient_key"].iloc[0] == "samitrop:500"


def test_exam_id_from_record():
    assert M.exam_id_from_record("code_15/1234567", "CODE-15%") == 1234567
    assert M.exam_id_from_record("ptbxl/00000/00001_hr", "PTB-XL") == 1
    assert M.exam_id_from_record("samitrop/100726", "SaMi-Trop") == 100726


# --------------------------------------------------------------------------
# I/O and split attachment
# --------------------------------------------------------------------------


def test_roundtrip_and_attach_splits(tmp_path):
    df = M.assemble(synthetic_headers(), *synthetic_sources())
    path = tmp_path / "metadata.parquet"
    df.to_parquet(path, index=False)
    back = M.load_metadata(path)
    pd.testing.assert_frame_equal(back, df)

    splits = {"outer": {"code15:7": 2, "ptbxl:15709": 0}, "inner": {"code15:7": 1, "ptbxl:15709": 3}}
    with_folds = M.attach_splits(back, splits)
    by = with_folds.set_index("record")
    assert by.loc["code_15/100", "outer_fold"] == 2 and by.loc["code_15/300", "outer_fold"] == 2
    assert by.loc["code_15/100", "inner_fold"] == 1
    assert by.loc["code_15/200", "outer_fold"] == -1 and by.loc["samitrop/500", "inner_fold"] == -1
    assert with_folds["outer_fold"].dtype.kind == "i"
    # original untouched
    assert (back["outer_fold"] == -1).all()


def test_load_metadata_rejects_wrong_columns(tmp_path):
    path = tmp_path / "bad.parquet"
    pd.DataFrame({"record": ["x"]}).to_parquet(path)
    with pytest.raises(ValueError, match="contract"):
        M.load_metadata(path)


def test_cli_end_to_end_on_a_tiny_tree(tmp_path):
    root = tmp_path / "wfdb"
    write_record(root / "samitrop", "500", age=60, sex="Female", label=True, source="SaMi-Trop")
    write_record(root / "samitrop", "501", age=30, sex="Male", label=True, source="SaMi-Trop", seed=1)
    src = tmp_path / "src"
    src.mkdir()
    pd.DataFrame({"exam_id": [500, 501], "age": [60, 30], "is_male": [False, True],
                  "normal_ecg": [False, True]}).to_csv(src / "exams_samitrop.csv", index=False)
    out = tmp_path / "cache" / "metadata.parquet"
    rc = M.main(["--wfdb", str(root), "--source", str(src), "--out", str(out), "--jobs", "1"])
    assert rc == 0
    df = M.load_metadata(out)
    assert df["record"].tolist() == ["samitrop/500", "samitrop/501"]
    assert df["normal_ecg"].tolist() == [0.0, 1.0]
    assert df["age_band"].tolist() == ["40-60", "<40"]
