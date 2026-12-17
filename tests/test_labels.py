"""The S0.2 policies move the positive class by a factor of three, so each one
is pinned on a toy frame with known answers and, when the corpus is present,
on the real join against the costs in docs/journal/S0.2_LABEL_POLICY.md."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.labels import (
    CODE_SOURCE,
    POLICY_COLUMNS,
    LabelPolicy,
    apply_all_policies,
    patient_summary,
    policy_costs,
    select,
)

CHAGAS_ROOT = Path("data/raw")


def toy() -> pd.DataFrame:
    """Six CODE patients spanning every case, plus one SaMi-Trop and one PTB-XL.

    A: 3 exams, all negative          B: 2 exams, all positive
    C: 3 exams, 1 pos 2 neg (minority) D: 2 exams, 1 pos 1 neg (tie)
    E: 3 exams, 2 pos 1 neg (majority) F: 1 exam, negative
    """
    rows = []

    def add(pk, labels, source=CODE_SOURCE):
        for i, y in enumerate(labels):
            rows.append({"patient_key": pk, "chagas_raw": y, "source": source,
                         "record": f"{pk}_{i}"})

    add("code15:A", [0, 0, 0])
    add("code15:B", [1, 1])
    add("code15:C", [1, 0, 0])
    add("code15:D", [1, 0])
    add("code15:E", [1, 1, 0])
    add("code15:F", [0])
    add("samitrop:1", [1], "SaMi-Trop")
    add("ptbxl:9", [0], "PTB-XL")
    return pd.DataFrame(rows)


def positives(df, policy):
    return sorted(df.loc[df[LabelPolicy(policy).column] == 1, "record"])


def test_columns_added_with_contract_names():
    out = apply_all_policies(toy())
    for col in POLICY_COLUMNS.values():
        assert col in out.columns
        assert out[col].dtype == float
    assert set(POLICY_COLUMNS.values()) == {
        "label_any_positive", "label_majority_pos", "label_majority_neg",
        "label_drop_conflicting", "label_exam_level",
    }


def test_any_positive_flips_every_exam_of_a_conflicting_patient():
    out = apply_all_policies(toy())
    pos = positives(out, "any_positive")
    assert pos == sorted(["code15:B_0", "code15:B_1",
                          "code15:C_0", "code15:C_1", "code15:C_2",
                          "code15:D_0", "code15:D_1",
                          "code15:E_0", "code15:E_1", "code15:E_2",
                          "samitrop:1_0"])


def test_majority_tie_break_is_the_only_difference():
    out = apply_all_policies(toy())
    tie_pos = set(positives(out, "majority_tie_positive"))
    tie_neg = set(positives(out, "majority_tie_negative"))
    # D is the 50/50 patient; it is the only thing the tie-break moves.
    assert tie_pos - tie_neg == {"code15:D_0", "code15:D_1"}
    # C is minority-positive: negative under both.
    assert "code15:C_0" not in tie_pos
    # E is majority-positive: positive under both, every exam.
    assert {"code15:E_0", "code15:E_1", "code15:E_2"} <= tie_neg


def test_drop_conflicting_nans_the_conflicting_patients_only():
    out = apply_all_policies(toy())
    col = LabelPolicy.drop_conflicting.column
    dropped = set(out.loc[out[col].isna(), "patient_key"])
    assert dropped == {"code15:C", "code15:D", "code15:E"}
    kept = select(out, "drop_conflicting")
    assert set(kept["patient_key"]) == {"code15:A", "code15:B", "code15:F", "samitrop:1", "ptbxl:9"}
    assert kept["label"].dtype.kind == "i"
    assert kept.loc[kept.patient_key == "code15:B", "label"].tolist() == [1, 1]


def test_exam_level_equals_raw():
    out = apply_all_policies(toy())
    assert (out[LabelPolicy.exam_level.column] == out["chagas_raw"]).all()


def test_non_code_sources_are_untouched_by_every_policy():
    out = apply_all_policies(toy())
    non_code = out[out["source"] != CODE_SOURCE]
    for col in POLICY_COLUMNS.values():
        assert (non_code[col] == non_code["chagas_raw"]).all()


def test_select_works_from_a_raw_frame_and_from_an_applied_one():
    raw = toy()
    a = select(raw, LabelPolicy.any_positive)
    b = select(apply_all_policies(raw), "any_positive")
    pd.testing.assert_series_equal(a["label"], b["label"])
    assert len(a) == len(raw)


def test_missing_raw_label_is_dropped_under_every_policy():
    df = toy()
    df.loc[df.record == "code15:A_1", "chagas_raw"] = np.nan
    out = apply_all_policies(df)
    row = out[out.record == "code15:A_1"]
    for col in POLICY_COLUMNS.values():
        assert row[col].isna().all()
    for p in LabelPolicy:
        assert "code15:A_1" not in set(select(out, p)["record"])


def test_policy_costs_on_toy():
    costs = policy_costs(toy())
    assert costs.loc["any_positive", "positive_exams"] == 10
    assert costs.loc["majority_tie_positive", "positive_exams"] == 7
    assert costs.loc["majority_tie_negative", "positive_exams"] == 5
    assert costs.loc["drop_conflicting", "positive_exams"] == 2
    assert costs.loc["drop_conflicting", "exams_kept"] == 6
    assert costs.loc["exam_level", "positive_exams"] == 6
    assert (costs.loc[costs.index != "drop_conflicting", "exams_kept"] == 14).all()


def test_patient_summary_flags_conflicts():
    s = patient_summary(toy())
    assert s.loc["code15:D", "n_labels"] == 2
    assert s.loc["code15:D", "mean"] == 0.5
    assert s.loc["code15:A", "n_labels"] == 1


def test_missing_columns_raise():
    with pytest.raises(KeyError):
        apply_all_policies(pd.DataFrame({"patient_key": ["a"], "chagas_raw": [1]}))


@pytest.mark.skipif(not (CHAGAS_ROOT / "exams.csv").exists(), reason="CODE-15% corpus not on disk")
def test_costs_match_s02_table_on_the_real_join():
    """The numbers in docs/journal/S0.2_LABEL_POLICY.md section 4."""
    from src.data.inventory import _read_labels

    exams = pd.read_csv(CHAGAS_ROOT / "exams.csv", usecols=["exam_id", "patient_id"])
    labels = _read_labels(CHAGAS_ROOT)
    df = exams.merge(labels[["exam_id", "chagas"]], on="exam_id", how="inner")
    df = pd.DataFrame({
        "patient_key": "code15:" + df["patient_id"].astype(str),
        "chagas_raw": df["chagas"].astype(int),
        "source": CODE_SOURCE,
    })
    costs = policy_costs(df)
    assert costs.loc["any_positive", "positive_exams"] == 10_231
    assert costs.loc["majority_tie_positive", "positive_exams"] == 7_183
    assert costs.loc["majority_tie_negative", "positive_exams"] == 5_347
    assert costs.loc["drop_conflicting", "positive_exams"] == 3_600
    assert costs.loc["drop_conflicting", "exams_kept"] == 336_793
    assert costs.loc["any_positive", "exams_kept"] == 343_424
    assert costs.loc["any_positive", "positive_patients"] == 4_444
    assert costs.loc["drop_conflicting", "positive_patients"] == 2_619
