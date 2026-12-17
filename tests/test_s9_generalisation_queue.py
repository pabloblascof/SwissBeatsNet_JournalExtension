"""The S9 generalisation queue (D-097): every config is the registered head recipe plus its one family edit.

* Head and eval blocks equal the registered E1 recipe except for the declared edits (``train_sources``; epochs at the
  constant learning rate; ``battery: false``); the leave-one-corpus-out configs train on exactly the other two corpora.
* Learning-curve configs keep the optimisation steps of the registered run (epochs x fraction ~ 1).
* Run ids are unique, carry the ``own_outer_`` prefix the backfills match, and every config sets a split suffix.
* Every config passes ``src.run.load_config``'s validation.
"""

from __future__ import annotations

import yaml

from scripts.experiments import s9_generalisation_queue as Q
from src import run as runmod

REGISTERED = Q.REPO / "configs" / "own_encoder_heads" / "own_mc_mse_per_lead_b1_f2_s0_outer_s4c.yaml"


def _all():
    return [(fam, k, *Q.make_config(fam, k)) for fam in Q.families() for k in Q.FOLDS]


def test_job_count_and_unique_run_ids():
    jobs = Q.build(write=False, link=False)
    # 2 encoders x 3 holdouts + 4 fractions + 2 lengths + 2 permutations = 14 families, x 5 folds x 3 seeds
    assert len(jobs) == 14 * 5 * 3
    ids = [j["done_marker"] for j in jobs]
    assert len(set(ids)) == len(ids)
    assert all(j["done_marker"].startswith("results/runs/own_outer_") for j in jobs)
    assert sum(j["gpu_hours_est"] for j in jobs) < 8.0   # project rule 11


def test_configs_are_the_registered_recipe_plus_one_edit():
    reg = yaml.safe_load(REGISTERED.read_text())
    for fam, k, rel, cfg in _all():
        assert cfg["split_suffix"] == fam["family"] and cfg["eval"]["battery"] is False
        assert {key: v for key, v in cfg["eval"].items() if key != "battery"} == \
            {key: v for key, v in reg["eval"].items() if key != "battery"}
        edits = {key for key in cfg["head"] if cfg["head"][key] != reg["head"].get(key)}
        assert edits == set(fam["head"]) - {key for key in fam["head"] if fam["head"][key] == reg["head"].get(key)}
        assert cfg["label_policy"] == "any_positive" and cfg["feature_kind"] == "cls"


def test_holdouts_train_on_the_other_two_corpora():
    for fam, k, rel, cfg in _all():
        if fam["family"].startswith("lodo_"):
            held = Q.HOLDOUTS[fam["family"].split("_", 1)[1]]
            assert set(cfg["head"]["train_sources"]) == set(Q.SOURCES) - {held}
            assert cfg["task"] == "S9.lodo"


def test_learning_curves_keep_the_step_budget():
    for fam, k, rel, cfg in _all():
        if fam["family"].startswith("lc"):
            f = cfg["train_subsample"]["fraction"]
            assert abs(cfg["head"]["epochs"] * f - 1.0) < 0.12
            assert cfg["head"]["warmup_epochs"] == cfg["head"]["schedule_epochs"] == Q.CONSTANT_LR_EPOCHS


def test_configs_validate(tmp_path):
    for fam, k, rel, cfg in _all()[:: 5]:
        p = tmp_path / "c.yaml"
        p.write_text(yaml.safe_dump(cfg))
        loaded, _, _ = runmod.load_config(p)
        assert loaded["run_name"] == cfg["run_name"]
