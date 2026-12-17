"""S4C wave B diagnostics (src/compass/cohort_diagnostics.py): the SaMi-Trop analogue split by normal_ecg, the
phenotype-matched frame, and the conduction-finding shares among the top-scored >= 8 s CODE-15% negatives that
H4's veto pools; plus the diagnostic backfill's skip rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.compass import cohort_diagnostics as CD
from src.compass import duration as D


def _fold(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    src = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.85, 0.05, 0.10])
    lab = np.where(src == "SaMi-Trop", 1.0, np.where(src == "PTB-XL", 0.0, (rng.random(n) < 0.02).astype(float)))
    nor = (rng.random(n) < 0.4).astype(float)
    rbbb = np.where(src == "CODE-15%", (rng.random(n) < 0.05).astype(float), np.nan)
    score = rng.normal(size=n) + 1.5 * lab + 1.0 * np.nan_to_num(rbbb)
    return pd.DataFrame({"record": [f"r{i:05d}" for i in range(n)], "source": src, "label": lab, "score": score,
                         "normal_ecg": nor, "duration_s": rng.choice([7.3, 10.2], size=n), "outer_fold": 2,
                         "RBBB": rbbb, "LBBB": np.where(src == "CODE-15%", 0.0, np.nan),
                         "1dAVb": np.where(src == "CODE-15%", (rng.random(n) < 0.03).astype(float), np.nan),
                         "AF": np.where(src == "CODE-15%", 0.0, np.nan)})


def test_frames_select_the_declared_positives_and_negatives():
    long = _fold()
    long = long[long.duration_s >= 8].reset_index(drop=True)
    m = CD.frame_masks(long)
    sami = (long.source == "SaMi-Trop") & (long.label == 1)
    code_neg = (long.source == "CODE-15%") & (long.label == 0)
    pos, neg, _ = m["L2_sami_hard_normal_ecg"]
    assert np.array_equal(pos, (sami & (long.normal_ecg == 1)).to_numpy()) and np.array_equal(neg, code_neg.to_numpy())
    pos, neg, _ = m["L2_sami_hard_abnormal_ecg"]
    assert np.array_equal(pos, (sami & (long.normal_ecg == 0)).to_numpy())
    pos, neg, _ = m["L2_sami_pheno"]
    assert np.array_equal(pos, sami.to_numpy()) and np.array_equal(neg, (code_neg & (long.normal_ecg == 0)).to_numpy())


def test_top_shares_count_the_top_five_percent_of_long_code_negatives():
    fold = _fold()
    out = CD.diagnostic_sets(fold, seed=3, n_bootstrap=50, point_permutations=50)
    assert set(out) == set(CD.EVAL_SETS)
    long = fold[fold.duration_s >= 8]
    neg = long[(long.source == "CODE-15%") & (long.label == 0)]
    k = int(np.ceil(0.05 * len(neg)))
    top = neg.sort_values(["score", "record"], ascending=[False, True]).head(k)
    shares = {r.metric: r for r in out["L2_code_neg_top5"]}
    assert shares["share_RBBB"].n_total == k and shares["share_RBBB"].n_pos == int(top.RBBB.sum())
    assert shares["share_RBBB"].value == pytest.approx(top.RBBB.mean())
    assert shares["share_RBBB"].value > neg.RBBB.mean()  # the planted finding is enriched at the top
    assert shares["share_LBBB"].value == 0.0 and shares["share_RBBB"].ci_low <= shares["share_RBBB"].value
    for name in ("L2_sami_hard_normal_ecg", "L2_sami_hard_abnormal_ecg", "L2_sami_pheno"):
        assert [r.metric for r in out[name]] == ["tpr_at_5", "auroc"]
    # the top set does not depend on row order, ties included
    shuffled = fold.sample(frac=1.0, random_state=1).assign(score=lambda d: d.score.round(1))
    a = CD.diagnostic_sets(shuffled, seed=3, n_bootstrap=10, point_permutations=20)["L2_code_neg_top5"]
    b = CD.diagnostic_sets(fold.assign(score=fold.score.round(1)), seed=3, n_bootstrap=10,
                           point_permutations=20)["L2_code_neg_top5"]
    assert [r.value for r in a] == [r.value for r in b]


def test_pooled_share_and_too_few_positives():
    rows = [{"n_pos": 3, "n_total": 50}, {"n_pos": 7, "n_total": 50}]
    assert CD.pooled_share(rows) == {"share": 0.1, "count": 10, "n_top": 100, "n_runs": 2}
    assert CD.pooled_share([]) is None
    fold = _fold(n=600, seed=4)
    fold.loc[fold.source == "SaMi-Trop", "normal_ecg"] = 0.0  # no normal-ECG SaMi-Trop positive at all
    out = CD.diagnostic_sets(fold, seed=0, n_bootstrap=5, point_permutations=10)
    assert "L2_sami_hard_normal_ecg" not in out


def test_diag_rows_are_their_own_task():
    from scripts.experiments import backfill_cohort as BC
    from scripts.experiments import backfill_cohort_diag as BCD

    row = {"eval_set": "L2_code_neg_top5", "notes": "task=S4C.diag policy=any_positive backfill=1"}
    assert BCD.is_diag_row(row) and not BC.is_s4c_row(row)
    assert not BCD.is_diag_row({"eval_set": "L2_sami_hard", "notes": "task=S4C policy=x backfill=1"})
    assert D.set_seed(1, "L2_sami_pheno") != D.set_seed(1, "L2_sami_hard")


def test_other_s4c_diag_rows_do_not_mark_a_run_as_backfilled(tmp_path):
    """H6 registers S4C_attnpool rows under task=S4C.diag; the cohort-diagnostic backfill must still run."""
    import json as _json

    from scripts.experiments import backfill_cohort_diag as BCD

    reg = tmp_path / "registry.jsonl"
    base = {"run_id": "r1", "model": "m", "objective": "o", "beta": 1.0, "split": "outer_fold_0_inner3", "seed": 0,
            "config_sha": "x", "provisional": False, "metric": "tpr_at_5", "value": 0.3, "timestamp": "2026-10-12T00:00:00",
            "git_sha": "g"}
    rows = [dict(base, eval_set="outer_fold_all", notes="task=S4.C policy=any_positive"),
            dict(base, eval_set="S4C_attnpool", metric="entropy_mean", notes="task=S4C.diag policy=any_positive")]
    reg.write_text("".join(_json.dumps(r) + "\n" for r in rows))
    idx = BCD.registry_index(reg)
    assert idx["r1"]["diag"] == 0 and idx["r1"]["combos"] and BCD.n_diag_rows(reg, "r1") == 0
