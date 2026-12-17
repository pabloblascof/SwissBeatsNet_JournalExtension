"""src/eval/report.py: predictions on disk and registry rows with intervals.

Every row written here goes to a tmp registry (``registry_path=``); the real
``results/registry.jsonl`` is never touched by a test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eval import registry as R
from src.eval import report


def frame(n=400, seed=0, prevalence=0.1, signal=1.5):
    rng = np.random.default_rng(seed)
    label = (rng.random(n) < prevalence).astype(int)
    score = rng.standard_normal(n) + signal * label
    return pd.DataFrame({
        "record": [f"code_15/{i}" for i in range(n)],
        "patient_key": [f"code15:{i}" for i in range(n)],
        "source": "CODE-15%", "label": label, "score": score,
    })


COMMON = dict(model="anchor_good_disco", objective="mse_align", beta=1.0,
              split="outer_fold_0", seed=0, config_sha="c" * 64)


def test_predictions_roundtrip(tmp_path):
    df = frame()
    p = report.write_predictions(tmp_path, "outer_fold_all", df)
    assert p.name == "preds_outer_fold_all.parquet"
    back = report.read_predictions(tmp_path, "outer_fold_all")
    pd.testing.assert_frame_equal(back, df.reset_index(drop=True))
    with pytest.raises(ValueError, match="lacks columns"):
        report.write_predictions(tmp_path, "x", df.drop(columns=["patient_key"]))


def test_register_writes_valid_rows_with_ci(tmp_path):
    reg = tmp_path / "registry.jsonl"
    df = frame()
    rows = report.register("run_a", tmp_path / "run_a", eval_frames={"outer_fold_all": df},
                           n_bootstrap=50, registry_path=reg, git_sha="abc", **COMMON)
    assert {r["metric"] for r in rows} == {"tpr_at_5", "auroc", "auprc"}
    for r in rows:
        assert r["ci_low"] <= r["value"] <= r["ci_high"]
        assert r["n_pos"] == int(df.label.sum()) and r["n_total"] == len(df)
        assert r["eval_set"] == "outer_fold_all" and r["beta"] == 1.0
        assert r["provisional"] is False and r["git_sha"] == "abc"
    back = list(R.read(reg))
    assert len(back) == 3
    assert (tmp_path / "run_a" / "preds_outer_fold_all.parquet").exists()


def test_register_uses_official_point_estimate(tmp_path):
    """The value is the organisers' metric at the default permutation count."""
    from src.eval import metrics as M
    df = frame(seed=3)
    rows = report.register("run_b", None, eval_frames={"outer_fold_all": df},
                           metrics=("tpr_at_5", "auroc"), n_bootstrap=20,
                           registry_path=tmp_path / "r.jsonl", write_preds=False, **COMMON)
    by = {r["metric"]: r["value"] for r in rows}
    assert by["tpr_at_5"] == pytest.approx(M.challenge_score(df.label, df.score))
    assert by["auroc"] == pytest.approx(M.auroc(df.label, df.score))


def test_single_class_frame_is_skipped(tmp_path, capsys):
    df = frame()
    df["label"] = 0
    rows = report.register("run_c", None, eval_frames={"cohort_ptbxl": df}, n_bootstrap=5,
                           registry_path=tmp_path / "r.jsonl", write_preds=False, **COMMON)
    assert rows == []
    assert "single-class" in capsys.readouterr().out


def test_register_rejects_nan_labels(tmp_path):
    df = frame()
    df.loc[0, "label"] = np.nan
    with pytest.raises(ValueError, match="NaN labels"):
        report.register("run_d", None, eval_frames={"outer_fold_all": df}, n_bootstrap=5,
                        registry_path=tmp_path / "r.jsonl", write_preds=False, **COMMON)


def test_register_scalar(tmp_path):
    reg = tmp_path / "registry.jsonl"
    sc = report.ScalarResult("delta_tpr_at_5", 0.12, 0.05, 0.2, n_pos=40, n_total=400, notes="gap")
    row = report.register_scalar("run_e", eval_set="P2_gap", result=sc, notes="six",
                                 registry_path=reg, git_sha="abc", **COMMON)
    assert row["metric"] == "delta_tpr_at_5" and row["value"] == 0.12
    assert row["notes"] == "six; gap"
    assert list(R.read(reg)) == [row]
    nan = report.ScalarResult("tpr_at_5", float("nan"), 0, 1)
    assert report.register_scalar("run_e", eval_set="P5_worst_group", result=nan,
                                  registry_path=reg, **COMMON) is None
    assert len(list(R.read(reg))) == 1


def test_unknown_metric_rejected():
    df = frame()
    with pytest.raises(ValueError, match="unknown metric"):
        report.metric_with_ci("f1", df.label.to_numpy(float), df.score.to_numpy(float), n_bootstrap=5)


def test_biased_interval_is_extended_and_noted():
    """A percentile interval that misses the point is extended, never silently."""
    df = frame(n=60, seed=5)
    lab, sc = df.label.to_numpy(float), df.score.to_numpy(float)
    iv, note = report.metric_with_ci("auprc", lab, sc, n_bootstrap=3, seed=1)
    assert iv.ci_low <= iv.value <= iv.ci_high
    if note is not None:
        assert "bootstrap bias" in note
    iv2, note2 = report.metric_with_ci("auroc", lab, sc, n_bootstrap=200, seed=1)
    assert note2 is None and iv2.ci_low <= iv2.value <= iv2.ci_high


def test_tpr_rows_record_permutation_counts(tmp_path):
    df = frame(seed=4)
    rows = report.register("run_f", None, eval_frames={"P2_abnormal": df}, metrics=("tpr_at_5", "auroc"),
                           n_bootstrap=10, point_permutations=25, ci_permutations=4,
                           registry_path=tmp_path / "r.jsonl", write_preds=False, **COMMON)
    by = {r["metric"]: r for r in rows}
    assert by["tpr_at_5"]["notes"].startswith("point permutations=25; ci permutations=4")
    assert "notes" not in by["auroc"] or "permutations" not in by["auroc"]["notes"]
    from src.eval import metrics as M
    assert by["tpr_at_5"]["value"] == pytest.approx(M.challenge_score(df.label, df.score, num_permutations=25))


def test_parallel_replicates_independent_of_n_jobs():
    """Replicate b always draws from SeedSequence(seed).spawn(n)[b]."""
    def fn(b, rng):
        return float(rng.random()) + b
    serial = report.parallel_replicates(fn, 37, seed=9, n_jobs=1)
    parallel = report.parallel_replicates(fn, 37, seed=9, n_jobs=2)
    assert serial == parallel and len(serial) == 37
    assert serial != report.parallel_replicates(fn, 37, seed=10, n_jobs=1)
    df = frame(seed=8)
    lab, sc = df.label.to_numpy(float), df.score.to_numpy(float)
    a = report.bootstrap_replicates(report.M.auroc, lab, sc, n_bootstrap=30, seed=1, n_jobs=1)
    b = report.bootstrap_replicates(report.M.auroc, lab, sc, n_bootstrap=30, seed=1, n_jobs=2)
    assert np.array_equal(a, b)


def test_run_json(tmp_path):
    p = report.write_run_json(tmp_path / "r", {"seed": 0, "path": tmp_path})
    assert p.exists() and '"seed": 0' in p.read_text()
