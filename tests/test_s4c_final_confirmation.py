"""S4C final-recipe confirmation report (scripts/experiments/s4c_final_confirmation.py), synthetic registry."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments import s4c_final_confirmation as FC  # noqa: E402

SETS = sorted({(es, m) for es, m, _ in FC.FRAMES} | set(FC.GUARDS) | {(p, m) for p, _ in FC.PCB_SETS
                                                                       for m in ("tpr_at_5", "auroc")}
              | {(r, m) for _, r in FC.PCB_SETS for m in ("tpr_at_5", "auroc")})


def _rows(levels: dict[str, float], fold_gain=None, ts="2026-10-15T00:00:00", decoy=False):
    """One row per (recipe, fold, seed, set); recipe level + a per-fold wiggle shared by every recipe."""
    out = []
    for name, base in levels.items():
        for k in FC.FOLDS:
            for h in FC.SEEDS:
                for es, m in SETS:
                    v = base + 0.01 * k + 0.001 * h
                    if fold_gain is not None and name == "final e3_cmens_e1":
                        v += fold_gain(k, es, m)
                    out.append({"run_id": FC.RECIPES[name](k, h), "eval_set": es, "metric": m, "value": v,
                                "ci_low": v - 0.02, "ci_high": v + 0.02, "timestamp": ts, "seed": h,
                                "model": "x", "split": f"outer_fold_{k}"})
    if decoy:  # an older row of the same identity must lose to the latest one
        out.append({**out[0], "value": -9.0, "timestamp": "2020-01-01T00:00:00"})
    return out


LEVELS = {"final e3_cmens_e1": 0.50, "base arm C": 0.45, "good_disco": 0.48, "cmens_e1 (wave-A choice)": 0.495}


def test_paired_fold_clustered_differences_and_completeness():
    res = FC.confirm(_rows(LEVELS, decoy=True))
    assert all(c["have"] == c["need"] for c in res["completeness"].values())
    d = res["diffs"]["folds 0-4"]["base arm C"]["L2_hard:tpr_at_5"]
    assert d["n_folds"] == 5 and d["mean"] == pytest.approx(0.05) and d["n_positive_folds"] == 5
    d14 = res["diffs"]["folds 1-4"]["good_disco"]["outer_fold_all:tpr_at_5"]
    assert d14["n_folds"] == 4 and d14["mean"] == pytest.approx(0.02)
    lv = res["levels"]["folds 0-4"]["final e3_cmens_e1"]["T3_test_composite:tpr_at_5"]
    assert lv["n"] == 15 and lv["mean"] == pytest.approx(0.50 + 0.02 + 0.001)
    p = res["pcb"]["outer_fold_all_pcb:tpr_at_5"]["good_disco"]["patient_cluster"]
    assert p["n"] == 15 and p["width"] == pytest.approx(0.04)


def test_a1_item3_needs_both_intervals_above_zero_and_no_guard_loss():
    # constant +0.03 gain on every fold: zero spread -> the interval collapses on +0.03 > 0
    noisy = lambda k, es, m: 0.0  # noqa: E731
    res = FC.confirm(_rows(LEVELS, fold_gain=noisy))
    assert res["a1_item3"]["folds 0-4"]["better_than_good_disco"] is True
    # an ELSA-analogue guard loss (-0.04 against good_disco) blocks the claim, whatever the intervals
    loss = lambda k, es, m: -0.06 if es == "L2_P2n_code_near_normal" else 0.0  # noqa: E731
    res = FC.confirm(_rows(LEVELS, fold_gain=loss))
    a = res["a1_item3"]["folds 0-4"]
    assert a["criterion"]["L2_hard:tpr_at_5"]["excludes_0_upwards"] is True
    assert a["guards"]["L2_P2n_code_near_normal:tpr_at_5"]["ok"] is False and a["better_than_good_disco"] is False
    # a fold below zero on L2_hard widens the interval across 0: not claimed
    mixed = lambda k, es, m: (-0.08 if k == 2 else 0.0) if es == "L2_hard" else 0.0  # noqa: E731
    res = FC.confirm(_rows(LEVELS, fold_gain=mixed))
    a = res["a1_item3"]["folds 0-4"]
    assert a["criterion"]["L2_hard:tpr_at_5"]["excludes_0_upwards"] is False and not a["better_than_good_disco"]
    assert "not claimed" in FC.markdown(res)


def test_incomplete_recipe_is_reported_not_imputed():
    rows = [r for r in _rows(LEVELS) if not (r["run_id"].startswith("own_outer_e3_cmens_e1_f3"))]
    res = FC.confirm(rows)
    assert res["completeness"]["final e3_cmens_e1"]["have"] < res["completeness"]["final e3_cmens_e1"]["need"]
    assert res["diffs"]["folds 0-4"]["base arm C"]["L2_hard:tpr_at_5"]["n_folds"] == 4
    lv = res["levels"]["folds 0-4"]["final e3_cmens_e1"]["L2_hard:tpr_at_5"]
    assert lv["n"] == 12 and lv["n_expected"] == 15
