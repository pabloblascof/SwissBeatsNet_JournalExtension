"""The join is the instrument S0.2 and S1.3 are built on, so its edge cases are
tested on synthetic frames rather than trusted against the 45 GB corpus."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.inventory import SIX_ABNORMALITIES, build_join, hash_file


def write_corpus(tmp_path, exams_rows, label_rows):
    pd.DataFrame(exams_rows).to_csv(tmp_path / "exams.csv", index=False)
    pd.DataFrame(label_rows).to_csv(tmp_path / "code15_chagas_labels.csv", index=False)
    return tmp_path


def exam(exam_id, patient_id, *, chagas_irrelevant=None, abn=(), normal=None, age=50,
         male=True):
    row = {
        "exam_id": exam_id,
        "patient_id": patient_id,
        "age": age,
        "is_male": male,
        "normal_ecg": (len(abn) == 0) if normal is None else normal,
        "trace_file": "exams_part0.hdf5",
    }
    for c in SIX_ABNORMALITIES:
        row[c] = c in abn
    return row


def test_join_counts_unlabelled_exams(tmp_path):
    """An exam with no label row must be counted, never silently dropped."""
    root = write_corpus(
        tmp_path,
        [exam(1, 10), exam(2, 10), exam(3, 11)],
        [{"exam_id": 1, "patient_id": 10, "chagas": False},
         {"exam_id": 2, "patient_id": 10, "chagas": True}],
    )
    r = build_join(root)
    assert r["exams_rows"] == 3
    assert r["join_both"] == 2
    assert r["join_exams_only"] == 1          # exam 3 has no label
    assert r["join_coverage"] == pytest.approx(2 / 3)


def test_conflicting_patient_detected(tmp_path):
    root = write_corpus(
        tmp_path,
        [exam(1, 10), exam(2, 10), exam(3, 11), exam(4, 12)],
        [{"exam_id": 1, "patient_id": 10, "chagas": True},
         {"exam_id": 2, "patient_id": 10, "chagas": False},
         {"exam_id": 3, "patient_id": 11, "chagas": True},
         {"exam_id": 4, "patient_id": 12, "chagas": False}],
    )
    r = build_join(root)
    assert r["conflicting_label_patients"] == 1
    assert r["conflicting_label_exams"] == 2
    assert r["all_positive_patients"] == 1
    assert r["all_negative_patients"] == 1


def test_label_policies_differ_on_conflicts(tmp_path):
    """Patient 10 is 1-of-3 positive: majority says negative, any-positive says
    positive, drop says neither. The three options must not coincide."""
    root = write_corpus(
        tmp_path,
        [exam(1, 10), exam(2, 10), exam(3, 10), exam(4, 11)],
        [{"exam_id": 1, "patient_id": 10, "chagas": True},
         {"exam_id": 2, "patient_id": 10, "chagas": False},
         {"exam_id": 3, "patient_id": 10, "chagas": False},
         {"exam_id": 4, "patient_id": 11, "chagas": True}],
    )
    opts = build_join(root)["label_policy_options"]
    assert opts["majority"] == 1          # only patient 11
    assert opts["any_positive"] == 2      # patients 10 and 11
    assert opts["drop_conflicting"] == 1  # patient 11; patient 10 excluded


def test_p2_definitions_nested_when_consistent(tmp_path):
    root = write_corpus(
        tmp_path,
        [exam(1, 10, abn=("RBBB",)), exam(2, 11, abn=()), exam(3, 12, abn=(), normal=False)],
        [{"exam_id": i, "patient_id": 9 + i, "chagas": True} for i in (1, 2, 3)],
    )
    p2 = build_join(root)["p2"]
    # exams 2 and 3 have none of the six; only exam 2 is flagged normal_ecg
    assert p2["six_label"]["positives_near_normal"] == 2
    assert p2["normal_ecg"]["positives_near_normal"] == 1
    assert p2["normal_ecg_implies_no_six_abnormalities"] is True


def test_p2_flags_non_nested_definitions(tmp_path):
    """If a record is normal_ecg=True while carrying an abnormality, the two
    definitions are not nested and S1.3's robustness check changes meaning."""
    root = write_corpus(
        tmp_path,
        [exam(1, 10, abn=("RBBB",), normal=True)],
        [{"exam_id": 1, "patient_id": 10, "chagas": True}],
    )
    assert build_join(root)["p2"]["normal_ecg_implies_no_six_abnormalities"] is False


def test_reads_labels_from_zip(tmp_path):
    import zipfile
    pd.DataFrame([exam(1, 10)]).to_csv(tmp_path / "exams.csv", index=False)
    csv = tmp_path / "code15_chagas_labels.csv"
    pd.DataFrame([{"exam_id": 1, "patient_id": 10, "chagas": True}]).to_csv(csv, index=False)
    with zipfile.ZipFile(tmp_path / "code15_chagas_labels.zip", "w") as z:
        z.write(csv, csv.name)
    csv.unlink()
    assert build_join(tmp_path)["join_both"] == 1


def test_missing_labels_raises(tmp_path):
    pd.DataFrame([exam(1, 10)]).to_csv(tmp_path / "exams.csv", index=False)
    with pytest.raises(FileNotFoundError, match="required -l argument"):
        build_join(tmp_path)


def test_hash_scope_is_recorded(tmp_path):
    p = tmp_path / "small.bin"
    p.write_bytes(b"x" * 1024)
    rec = hash_file(p, full=False)
    assert rec.hash_scope == "full"       # under the small-file threshold
    assert len(rec.sha256) == 64
    assert rec.size_bytes == 1024
