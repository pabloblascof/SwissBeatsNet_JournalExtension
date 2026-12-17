"""The S6.4 / S6.6 driver (``scripts/experiments/s6_utility_subgroups.py``) on synthetic runs.

The driver copies each run's identity from its registry rows, tags notes
``task=<S6.4|S6.6> policy=<policy> from_saved_preds=1``, appends from the parent
only, is idempotent per (run, task), and records skips and the effective
training prevalence in a manifest. Bootstrap counts are tiny.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.experiments import s6_utility_subgroups as S6
from src.eval import registry as R

EVAL = ["--n-bootstrap", "4", "--ci-permutations", "2", "--point-permutations", "4"]


def _fold(k: int, seed: int, n: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.86, 0.02, 0.12])
    duration = np.where(source == "PTB-XL", 10.0, rng.choice([7.34, 10.24], size=n, p=[0.5, 0.5]))
    label = np.where(source == "SaMi-Trop", 1, np.where(source == "PTB-XL", 0, (rng.random(n) < 0.03))).astype(float)
    six = np.where(rng.random(n) < 0.7, 1.0, 0.0)
    six[source == "SaMi-Trop"] = np.nan
    return pd.DataFrame({
        "record": [f"f{k}/r{i}" for i in range(n)], "patient_key": [f"p{k}_{i}" for i in range(n)],
        "source": source, "label": label, "score": rng.standard_normal(n) + 2 * label,
        "near_normal_six": six, "normal_ecg": np.where(rng.random(n) < 0.4, 1.0, 0.0),
        "age_band": rng.choice(["<40", "40-60", ">60"], size=n), "sex": rng.choice(["Male", "Female"], size=n),
        "duration_s": duration, "outer_fold": k,
    })


@pytest.fixture()
def world(tmp_path):
    runs, reg = tmp_path / "runs", tmp_path / "registry.jsonl"
    specs = {"anchor_rebaseline_f0_s1": ({"head": {"balanced": True}}, ("anchor_good_disco", "mse_align", 1.0)),
             "baseline_resnet1d_f1_s0": ({"cnn": {"pos_weight": None, "neg_per_epoch": None}},
                                         ("baseline_resnet1d", "supervised", None)),
             "other_run_f0_s0": ({"head": {}}, ("x", "none", None))}
    for i, (rid, (block, (model, objective, beta))) in enumerate(specs.items()):
        d = runs / rid
        d.mkdir(parents=True)
        k, seed = int(rid.split("_f")[1][0]), int(rid[-1])
        _fold(k, i).to_parquet(d / "preds_outer_fold_all.parquet")
        (d / "config.yaml").write_text(yaml.safe_dump({"label_policy": "any_positive", **block}))
        (d / "run.json").write_text(json.dumps({"outer_fold": k, "n_train": 1000, "n_train_pos": 32}))
        row = dict(run_id=rid, model=model, objective=objective, split=f"outer_fold_{k}", seed=seed,
                   config_sha="c" * 8, provisional=False, eval_set="outer_fold_all", metric="auroc", value=0.8,
                   ci_low=0.7, ci_high=0.9, notes="task=S0.1 policy=any_positive", git_sha="g")
        if beta is not None:
            row["beta"] = beta
        R.append(row, path=reg)
        R.append({**row, "eval_set": "L2_all", "notes": "task=S1.8 policy=any_positive backfill=1",
                  "config_sha": "stale"}, path=reg)
    return runs, reg, tmp_path / "manifest.json"


def test_row_task_and_derived_rows():
    assert S6.row_task({"notes": "task=S6.4 policy=x", "eval_set": "S64_pos_sex_F"}) == "S6.4"
    assert S6.row_task({"notes": "", "eval_set": "S66_all_raw"}) == "S6.6"
    assert S6.row_task({"notes": "task=S6.41", "eval_set": "x"}) is None
    assert S6._is_derived({"notes": "task=S1.8", "eval_set": "L2_all"})
    assert not S6._is_derived({"notes": "task=S0.1", "eval_set": "outer_fold_all"})


def test_plan_copies_identity_and_skips_done_tasks(world):
    runs, reg, _ = world
    found = S6.discover(runs)
    assert [d.name for d in found] == ["anchor_rebaseline_f0_s1", "baseline_resnet1d_f1_s0"]
    assert [d.name for d in S6.discover(runs, ["other_*"])] == ["other_run_f0_s0"]
    idx = S6.registry_index(reg)
    jobs, skipped = S6.plan(found, idx)
    assert len(jobs) == 4 and not skipped
    j = next(j for j in jobs if j["run_id"] == "anchor_rebaseline_f0_s1")
    assert j["identity"]["config_sha"] == "c" * 8  # never the S1.8 row's
    assert (j["k"], j["seed"], j["policy"]) == (0, 1, "any_positive")
    idx["anchor_rebaseline_f0_s1"]["S6.6"] = 3
    jobs, skipped = S6.plan(found, idx)
    assert len(jobs) == 3 and skipped == [("anchor_rebaseline_f0_s1 S6.6", "already has 3 S6.6 rows")]


def test_main_registers_once_with_identity_notes_and_manifest(world):
    runs, reg, manifest = world
    argv = ["--runs-root", str(runs), "--registry", str(reg), "--manifest", str(manifest), "--workers", "1", *EVAL]
    before = len(list(R.read(reg)))
    assert S6.main(argv) == 0
    rows = list(R.read(reg))[before:]
    assert rows
    by_task = {t: [r for r in rows if S6.row_task(r) == t] for t in S6.TASKS}
    assert by_task["S6.4"] and by_task["S6.6"]
    for r in rows:
        assert r["notes"].startswith(f"task={S6.row_task(r)} policy=any_positive from_saved_preds=1")
        assert r["config_sha"] == "c" * 8 and r["ci_low"] <= r["value"] <= r["ci_high"]
    anchor = [r for r in rows if r["run_id"] == "anchor_rebaseline_f0_s1"]
    assert {r["model"] for r in anchor} == {"anchor_good_disco"} and {r["seed"] for r in anchor} == {1}
    assert {r["beta"] for r in anchor} == {1.0} and {r["split"] for r in anchor} == {"outer_fold_0"}
    sets = {r["eval_set"] for r in anchor}
    assert {"S64_pos_age_lt40", "S64_within_sex_F", "S64_pos_source_samitrop", "S66_all", "S66_all_raw",
            "S66_all_prior", "S66_P2n_near_normal"} <= sets
    prior = next(r for r in anchor if r["eval_set"] == "S66_all_prior")
    assert "pi_train=0.5" in prior["notes"]
    resnet_prior = next(r for r in rows if r["run_id"] == "baseline_resnet1d_f1_s0" and r["eval_set"] == "S66_all_prior")
    assert "pi_train=0.032" in resnet_prior["notes"]
    m = json.loads(manifest.read_text())
    assert m["anchor_rebaseline_f0_s1"]["S6.6"]["pi_train"] == 0.5
    assert m["baseline_resnet1d_f1_s0"]["S6.6"]["pi_train"] == pytest.approx(0.032)
    assert m["anchor_rebaseline_f0_s1"]["S6.4"]["n_rows"] == len([r for r in anchor if S6.row_task(r) == "S6.4"])
    # Idempotent: a second pass appends nothing.
    assert S6.main(argv) == 0
    assert len(list(R.read(reg))) == before + len(rows)


def test_wrong_fold_is_an_error_not_rows(world):
    runs, reg, manifest = world
    d = runs / "anchor_rebaseline_f0_s1"
    (d / "run.json").write_text(json.dumps({"outer_fold": 3}))
    argv = ["--runs-root", str(runs), "--registry", str(reg), "--manifest", str(manifest), "--workers", "1",
            "--only", "anchor_rebaseline_f0_s1", "--tasks", "S6.4", *EVAL]
    before = len(list(R.read(reg)))
    assert S6.main(argv) == 1
    assert len(list(R.read(reg))) == before


def test_missing_columns_come_from_the_metadata(tmp_path):
    fold = _fold(0, 0, n=50)
    meta = fold[["record", *S6.META_COLUMNS]].copy()
    meta.to_parquet(tmp_path / "metadata.parquet")
    S6._init(str(tmp_path / "metadata.parquet"), {})
    slim = fold.drop(columns=["duration_s", "age_band", "sex"])
    got = S6._with_metadata(slim, "test")
    assert got[["duration_s", "age_band", "sex"]].equals(fold[["duration_s", "age_band", "sex"]])
    assert S6._with_metadata(fold, "test") is fold  # nothing missing: untouched
    with pytest.raises(ValueError, match="missing from the metadata"):
        S6._with_metadata(slim.assign(record="nowhere/" + slim["record"]), "test")
