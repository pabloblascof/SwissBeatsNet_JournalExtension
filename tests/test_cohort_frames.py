"""S4C test-cohort analogues and their composite (``src/compass/cohort_frames.py``) and their backfill."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.experiments import backfill_cohort as BC
from src.compass import cohort_frames as CF
from src.compass import duration as D
from src.compass import provenance_frames as PF
from src.eval import registry as R

KW = dict(n_bootstrap=20, ci_permutations=4, point_permutations=20)


def synthetic_fold(n=60000, seed=0):
    """One scored fold: CODE-15% (mixed labels, two formats), SaMi-Trop (all positive), PTB-XL (all negative)."""
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.9, 0.01, 0.09])
    label = np.where(source == "SaMi-Trop", 1, np.where(source == "PTB-XL", 0, rng.random(n) < 0.02)).astype(int)
    duration = np.where(source == "PTB-XL", 10.0, rng.choice([7.34, 10.24], size=n, p=[0.6, 0.4]))
    normal_ecg = np.where(rng.random(n) < 0.3, 1.0, 0.0)
    six = np.where(source == "SaMi-Trop", np.nan, np.where(rng.random(n) < 0.7, 1.0, 0.0))
    score = (rng.standard_normal(n) + 2.0 * label - 1.2 * label * normal_ecg + 1.0 * (source == "SaMi-Trop")
             - 1.0 * (source == "PTB-XL"))
    return pd.DataFrame({
        "record": [f"r{i}" for i in range(n)], "patient_key": [f"p{i}" for i in range(n)], "source": source,
        "label": label, "score": score, "near_normal_six": six, "normal_ecg": normal_ecg,
        "age_band": rng.choice(["<40", "40-60", ">60"], size=n), "sex": rng.choice(["Male", "Female"], size=n),
        "fs": np.where(source == "PTB-XL", 500, 400), "duration_s": duration, "outer_fold": 0, "inner_fold": -1,
    })


@pytest.fixture(scope="module")
def fold():
    return synthetic_fold()


@pytest.fixture(scope="module")
def res(fold):
    return CF.cohort_sets(fold, seed=5, **KW)


def _long(df):
    return df[D.long_mask(df)].reset_index(drop=True)


def test_frames_hold_the_right_records(fold):
    long = _long(fold)
    built = CF.constructions(long)
    assert set(built) == set(CF.COMPONENTS)
    src, lab = long["source"].to_numpy(), long["label"].to_numpy()
    code_neg = np.flatnonzero((lab == 0) & (src == "CODE-15%"))
    for name, want in (("L2_code_hard", (lab == 1) & (src == "CODE-15%")),
                       ("L2_sami_hard", (lab == 1) & (src == "SaMi-Trop")),
                       (CF.ELSA_FRAME, (lab == 1) & (src == "CODE-15%") & (long["normal_ecg"].to_numpy() == 1.0))):
        cons = built[name][0]
        assert np.array_equal(cons.pos_pool, np.flatnonzero(want)), name
        assert np.array_equal(cons.neg_pool, code_neg), name        # CODE-15% negatives only, never PTB-XL
        assert abs(cons.n_pos / (cons.n_pos + cons.n_neg) - D.PREVALENCE) < 1e-9
        assert (long["duration_s"].to_numpy()[np.concatenate([cons.pos_pool, cons.neg_pool])] >= 8).all()


def test_rows_and_composite_is_the_mean(res):
    assert set(res) == set(CF.EVAL_SETS)
    assert [r.metric for r in res["L2_code_hard"]] == ["tpr_at_5", "auroc"]
    assert [r.metric for r in res[CF.COMPOSITE]] == ["tpr_at_5"]
    comp = res[CF.COMPOSITE][0]
    assert comp.extra["L2_code_hard"] == res["L2_code_hard"][0].value
    assert comp.extra["L2_sami_hard"] == res["L2_sami_hard"][0].value
    assert comp.value == pytest.approx(np.mean([comp.extra[n] for n in CF.COMPONENTS]), abs=1e-12)
    for rows in res.values():
        for r in rows:
            assert r.ci_low <= r.value <= r.ci_high
    assert "REDS-II~L2_code_hard" in comp.notes and "ELSA-Brasil~L2_P2n_code_near_normal" in comp.notes


def test_elsa_component_equals_the_registered_s19_value(fold, res):
    s19 = PF.code_near_normal_sets(fold, seed=5, **KW)[CF.ELSA_FRAME][0]
    assert s19.metric == "tpr_at_5"
    assert res[CF.COMPOSITE][0].extra[CF.ELSA_FRAME] == s19.value


def test_sami_and_code_frames_follow_the_s18_scheme(fold, res):
    long = _long(fold)
    cons, note = CF.constructions(long)["L2_sami_hard"]
    ref = D.summarise(long, cons, note, frame_seed=D.set_seed(5, "L2_sami_hard"), seed=5, **KW)
    got = res["L2_sami_hard"]
    assert [(r.metric, r.value) for r in got] == [(r.metric, r.value) for r in ref]   # fast scorer, same values
    assert [(r.ci_low, r.ci_high) for r in got] == [(r.ci_low, r.ci_high) for r in ref]


def test_perfect_scores_give_one(fold):
    f = fold.copy()
    f["score"] = f["label"].astype(float) + 1e-6 * np.arange(len(f))
    out = CF.cohort_sets(f, seed=0, **KW)
    assert out[CF.COMPOSITE][0].value == 1.0


def test_missing_component_drops_the_composite(fold):
    out = CF.cohort_sets(fold[fold["source"] != "SaMi-Trop"], seed=0, **KW)
    assert "L2_sami_hard" not in out and CF.COMPOSITE not in out and "L2_code_hard" in out


def test_backfill_registers_once(tmp_path, fold):
    run = tmp_path / "runs" / "own_inner3_x_f0_s0"
    run.mkdir(parents=True)
    fold.to_parquet(run / "preds_outer_fold_all.parquet")
    (run / "config.yaml").write_text("label_policy: drop_conflicts\n")
    meta = tmp_path / "meta.parquet"
    fold[["record", "patient_key", "duration_s", "outer_fold"]].to_parquet(meta)
    reg = tmp_path / "reg.jsonl"
    R.append(dict(run_id=run.name, git_sha="a", config_sha="c", seed=0, model="m", objective="none",
                  split="outer_fold_0_inner3", eval_set="outer_fold_all", metric="tpr_at_5", value=0.3,
                  ci_low=0.2, ci_high=0.4, provisional=False, timestamp=R.utc_now(),
                  notes="policy=drop_conflicts"), path=reg)
    args = ["--runs-root", str(tmp_path / "runs"), "--registry", str(reg), "--metadata", str(meta),
            "--only", "own_inner3_*", "--workers", "1", "--n-bootstrap", "10", "--point-permutations", "10",
            "--ci-permutations", "2"]
    assert BC.main(args) == 0
    rows = [r for r in R.read(reg) if BC.is_s4c_row(r)]
    assert {(r["eval_set"], r["metric"]) for r in rows} == {
        ("L2_code_hard", "tpr_at_5"), ("L2_code_hard", "auroc"), ("L2_sami_hard", "tpr_at_5"),
        ("L2_sami_hard", "auroc"), (CF.COMPOSITE, "tpr_at_5")}
    assert all(r["split"] == "outer_fold_0_inner3" and "task=S4C" in r["notes"] for r in rows)
    assert BC.main(args) == 0
    assert len([r for r in R.read(reg) if BC.is_s4c_row(r)]) == len(rows)
