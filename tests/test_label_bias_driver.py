"""scripts/experiments/label_bias.py: the dataset stages on a synthetic corpus (tmp registry, nothing real touched)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.experiments import label_bias as D  # noqa: E402
from scripts.experiments.register_analysis import Analysis  # noqa: E402
from src.data.labels import apply_all_policies  # noqa: E402


def synthetic_meta(n_pat: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pat):
        n = int(rng.integers(1, 4))
        ever = rng.random() < 0.15
        age0 = float(rng.integers(20, 85))
        for e in range(n):
            short = rng.random() < 0.6
            raw = int(ever and rng.random() < (0.7 if short else 0.2))
            rows.append(dict(record=f"code_15/{p}_{e}", patient_key=f"code15:{p}", source="CODE-15%", exam_id=p * 10 + e,
                             chagas_raw=raw, age=age0 + e, sex="Male" if p % 2 else "Female", fs=400,
                             n_samples=2934 if short else 4096, duration_s=7.335 if short else 10.24))
    for i in range(40):
        rows.append(dict(record=f"samitrop/{i}", patient_key=f"samitrop:{i}", source="SaMi-Trop", exam_id=10**6 + i,
                         chagas_raw=1, age=60.0, sex="Female", fs=400, n_samples=4096, duration_s=10.24))
        rows.append(dict(record=f"ptbxl/{i}", patient_key=f"ptbxl:{i}", source="PTB-XL", exam_id=2 * 10**6 + i,
                         chagas_raw=0, age=300.0 if i == 0 else 55.0, sex="Male", fs=500, n_samples=5000,
                         duration_s=10.0))
    m = pd.DataFrame(rows)
    m["ever_positive"] = m.groupby("patient_key")["chagas_raw"].transform("max")
    for lab in ("1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"):
        m[lab] = (rng.random(len(m)) < 0.05).astype(float)
    m.loc[m["source"] == "SaMi-Trop", ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]] = np.nan
    m["n_abnormal"] = m[["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]].sum(axis=1, min_count=6)
    m["near_normal_six"] = (m["n_abnormal"] == 0).astype(float).where(m["n_abnormal"].notna())
    m["normal_ecg"] = (rng.random(len(m)) < 0.4).astype(float)
    m["age_band"] = np.where(m["age"] < 40, "<40", np.where(m["age"] <= 60, "40-60", ">60"))
    m["label_provenance"] = np.where(m["source"] == "CODE-15%", "code15_text_mined", None)
    m = apply_all_policies(m)
    return D.prepare_meta(m)


def make(tmp_path, name) -> Analysis:
    return Analysis("biases", name, script=D.__file__, params={"test": True}, n_bootstrap=20,
                    registry_path=tmp_path / "registry.jsonl", git_sha="test")


def test_dataset_stages_register_consistent_counts(tmp_path, monkeypatch):
    meta = synthetic_meta()
    monkeypatch.setattr(D, "SOURCE_DIR", tmp_path)  # no exams.csv: the trace_file block is skipped
    for name, fn, extra in (("policies", D.stage_policies, ()), ("format_labels", D.stage_format_labels, ()),
                            ("confounding", D.stage_confounding, (2,))):
        an = make(tmp_path, name)
        exploratory: dict = {}
        fn(meta, an, D.Tables(name), exploratory, *extra)
        rec = {r["key"]: r for r in an.records}
        # strata absent from the synthetic corpus (no zero-trimmed records, <= 3 exams per patient) are the only
        # statistics allowed to be non-finite; nothing else may fail to register
        empty = {"prev_code15_format_other", "prev_patients_code15_exams_4-6", "selfreport_rate_code15_exams_4-6",
                 "prev_patients_code15_exams_ge7", "selfreport_rate_code15_exams_ge7"}
        bad = {r["key"] for r in an.records if r["status"] != "written"}
        assert bad <= empty, (name, bad - empty)
        if name == "policies":
            code = meta[meta["source"] == "CODE-15%"]
            assert rec["policy_any_positive_n_records_pos_code15"]["value"] == (code["label_any_positive"] == 1).sum()
            assert rec["policy_drop_conflicting_n_records_dropped_code15"]["value"] == \
                code["label_drop_conflicting"].isna().sum()
            assert rec["policy_exam_level_n_records_pos_code15"]["value"] == code["chagas_raw"].sum()
        if name == "format_labels":
            # the synthetic self-report is captured at 0.7 (short) vs 0.2 (long) within ever-positive patients
            assert rec["selfreport_rate_everpos_dur_short"]["value"] > rec["selfreport_rate_everpos_dur_long"]["value"]
            shares = [rec[f"long_pos_share_{c}"]["value"] for c in ("consistent_pos", "conflict_pos", "conflict_neg")]
            assert np.isclose(sum(shares), 1.0)
        if name == "confounding":
            assert 0.0 <= rec["scorer_age_code15_all"]["value"] <= 1.0
            assert rec["prev_source_samitrop"]["value"] == 1.0 and rec["prev_source_ptbxl"]["value"] == 0.0
            assert np.isnan(meta.loc[meta["age"] == 300, "age_clean"]).all()


def test_policy_run_names():
    assert D.policy_run("any_positive", 2, 1) == "anchor_rebaseline_f2_s1"
    assert D.policy_run("exam_level", 0, 2) == "anchor_rebaseline_policy_exam_level_f0_s2"
    assert D.MODELS["e1"]["run"].format(k=3, h=0) == "own_outer_own_mc_mse_per_lead_b1_f3_s0_f3_s0"
