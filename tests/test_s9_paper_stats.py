"""Unit tests of scripts/experiments/s9_paper_stats.py and its macros (scripts/paper/macros.py paper_stats)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.experiments import s9_paper_stats as P
from scripts.paper import macros as MM


def test_off_selection_is_inner_fold_not_3_on_reporting_folds():
    outer = np.array([0, 0, 1, 1, 2, 3, 4, 4, -1, -1])
    inner = np.array([3, 1, 3, 0, 2, 3, 1, 3, 3, 0])
    got = P.off_selection(outer, inner)
    # a reporting-fold record (outer >= 0) is in some other fold's selection set iff inner == 3
    np.testing.assert_array_equal(got[outer >= 0], inner[outer >= 0] != 3)
    # an unassigned record (outer -1) sits in every fold's pool only if assigned; -1 is excluded from pools
    np.testing.assert_array_equal(got[outer < 0], [True, True])


def test_off_selection_matches_the_per_fold_selection_definition():
    rng = np.random.default_rng(0)
    outer, inner = rng.integers(0, 5, 2000), rng.integers(0, 4, 2000)
    in_any = np.zeros(2000, dtype=bool)
    for j in range(5):  # src/data/features_aug.py: selection set of fold j = outer != j & inner == 3
        in_any |= (outer != j) & (inner == 3)
    np.testing.assert_array_equal(P.off_selection(outer, inner), ~in_any)


def test_elsa_share_definitions():
    x = np.array([[0.1, 0.2, 0.05], [0.3, 0.4, 0.07], [0.5, 0.3, 0.06], [0.2, 0.6, 0.10]])
    v = np.var(x, axis=0, ddof=1)
    assert P.elsa_share(x) == pytest.approx(v[2] / v.sum())
    # the covariance shares of the three cohorts sum to 1
    m = x.mean(axis=1)
    shares = [np.cov(x[:, c] / 3, m, ddof=1)[0, 1] / np.var(m, ddof=1) for c in range(3)]
    assert sum(shares) == pytest.approx(1.0)
    assert P.elsa_cov_share(x) == pytest.approx(shares[2])


def test_noise_model_sd_and_tolerance_limits():
    tpr, n = np.array([0.3, 0.3, 0.1]), np.array([300, 1000, 300])
    r = P.noise_model(tpr, n, n_sim=20000, seed=1)
    np.testing.assert_allclose(r["sd"], np.sqrt(tpr * (1 - tpr) / n))
    assert r["sd_mean"] == pytest.approx(math.sqrt(sum(np.square(r["sd"]))) / 3)
    # two independent runs: the difference has sd * sqrt(2); P(|d| > 0.05) for REDS-like n near 2*Phi(-0.05/sd/sqrt2)
    from scipy import stats
    exp = 2 * stats.norm.sf(0.05 / (r["sd"][0] * math.sqrt(2)))
    assert r["p_outside_cohort_two_runs"][0] == pytest.approx(exp, abs=0.02)
    wide = P.noise_model(tpr, n, n_sim=2000, seed=1, tol_cohort=1.0, tol_mean=1.0)
    assert wide["p_outside_any_two_runs"] == 0.0 and wide["p_outside_any_one_run"] == 0.0
    assert r["p_outside_any_two_runs"] >= max(r["p_outside_cohort_two_runs"])


def test_holm_tests_reads_adjusted_values_only():
    summary = {"features": {
        "a": {"outcomes": {"mean_score": {"p_perm": 0.01, "p_holm_within_outcome": 0.04},
                           "elsa_tpr": {"skipped": "fewer than two entries in a group"}}},
        "b": {"outcomes": {"mean_score": {"p_perm": 0.2, "p_holm_within_outcome": 0.2}}}}}
    t = P.holm_tests(summary, "features")
    assert len(t) == 2
    assert {x["feature"] for x in t if x["p_holm"] < 0.05} == {"a"}


def _table(base: float, step: float = 0.0) -> dict[tuple[int, int], float]:
    return {(k, s): base + step * k for k in range(5) for s in range(3)}


def test_clustered_needs_every_pair_and_pairs_by_fold_and_seed():
    a, b = _table(0.5, 0.01), _table(0.4)
    c = MM._clustered(a, b)
    assert c["mean"] == pytest.approx(0.1 + 0.01 * 2)
    assert c["n_folds"] == 5 and c["ci95"][0] < c["mean"] < c["ci95"][1]
    del a[(3, 1)]
    assert MM._clustered(a, b) is None


def test_registered_by_run_takes_newest_row_of_exact_run_id():
    rows = [
        {"run_id": "anchor_rebaseline_f1_s0", "eval_set": "L2_hard", "metric": "tpr_at_5", "value": 0.1,
         "timestamp": "2026-01-01T00:00:00+00:00"},
        {"run_id": "anchor_rebaseline_f1_s0", "eval_set": "L2_hard", "metric": "tpr_at_5", "value": 0.2,
         "timestamp": "2026-02-01T00:00:00+00:00"},
        {"run_id": "anchor_rebaseline_f1_s0_extra", "eval_set": "L2_hard", "metric": "tpr_at_5", "value": 0.9,
         "timestamp": "2026-03-01T00:00:00+00:00"},
    ]
    assert MM.registered_by_run(rows, "good_disco", "L2_hard", "tpr_at_5") == {(1, 0): 0.2}


def test_stage_overlap_registers_per_fold_and_pooled_share(tmp_path, monkeypatch):
    import json

    import pandas as pd

    rng = np.random.default_rng(1)
    n = 4000
    meta = pd.DataFrame({"outer_fold": rng.integers(0, 5, n), "inner_fold": rng.integers(0, 4, n),
                         "patient_key": rng.integers(0, 1500, n).astype(str)})
    monkeypatch.setattr(P, "OUT_REPO", tmp_path)
    monkeypatch.setattr(P, "_finish", lambda an, path: an.write_json(path))   # no repo-relative print
    P.stage_overlap(meta, dry_run=True)
    out = json.loads((tmp_path / "selection_overlap.json").read_text())
    rows = {r["eval_set"]: r for r in out.get("stats", out.get("rows", []))}
    for k in range(5):
        r = rows[f"S9.paper:selection_overlap_share.fold_{k}"]
        m = meta["outer_fold"] == k
        assert math.isclose(r["value"], float((meta.loc[m, "inner_fold"] == 3).mean()))
        assert r["ci_low"] <= r["value"] <= r["ci_high"]
    assert math.isclose(rows["S9.paper:selection_overlap_share.pooled"]["value"], float((meta["inner_fold"] == 3).mean()))
