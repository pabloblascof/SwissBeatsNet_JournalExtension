"""The S9.overfit runner options (D-097): ``train_subsample`` and ``label_permutation``.

* Both are opt-in: a config without them plans exactly the rows it planned before.
* ``train_subsample`` keeps whole patients, draws within every source x label stratum (at least one patient each),
  is seeded by (seed, fraction) and never reaches the reporting fold.
* ``label_permutation`` shuffles labels among patients (all of them, or within each source), keeps every patient's
  records on one label, and is seeded by the head seed. Within a source, SaMi-Trop stays positive and PTB-XL
  negative, so only CODE-15% labels move.
* End to end, the run records what it did in ``run.json`` and keeps the labels it fitted to beside the true ones.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import run as runmod

_spec = importlib.util.spec_from_file_location("_test_run_world", Path(__file__).with_name("test_run.py"))
_tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tr)
make_world, make_config = _tr.make_world, _tr.make_config


@pytest.fixture
def world(tmp_path):
    make_world(tmp_path)
    return tmp_path


def _meta(world, cfg_path):
    cfg, _, _ = runmod.load_config(cfg_path)
    meta = runmod.load_world(cfg)
    lab = runmod.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[lab.index, "label"] = lab["label"].astype(float)
    return cfg, meta


def test_options_are_opt_in(world):
    cfg, meta = _meta(world, make_config(world))
    assert "train_subsample" not in cfg and "label_permutation" not in cfg
    base = runmod.plan_rows(meta, cfg, 1, 0)
    again = runmod.plan_rows(meta, dict(cfg, train_subsample=None), 1, 0)
    assert np.array_equal(base["train"], again["train"])


def test_subsample_keeps_whole_patients_within_strata(world):
    cfg, meta = _meta(world, make_config(world))
    full = runmod.plan_rows(meta, cfg, 1, 0)["train"]
    rows = runmod.plan_rows(meta, dict(cfg, train_subsample={"fraction": 0.3}), 1, 0)["train"]
    assert set(rows) < set(full)
    keys = meta["patient_key"].astype(str).to_numpy()
    chosen = set(keys[rows])
    # every training record of a chosen patient is kept
    assert set(full[np.isin(keys[full], list(chosen))]) == set(rows)
    # every source x label stratum keeps at least one patient, in proportion
    pts_full = runmod.patient_table(meta, full)
    pts_sub = runmod.patient_table(meta, rows)
    for key, grp in pts_full.groupby(["source", "label"]):
        n_sub = int(((pts_sub["source"] == key[0]) & (pts_sub["label"] == key[1])).sum())
        assert n_sub == max(1, int(round(0.3 * len(grp))))
    # never the reporting fold
    assert not (meta["outer_fold"].to_numpy()[rows] == 1).any()


def test_subsample_is_seeded(world):
    cfg, meta = _meta(world, make_config(world))
    a = runmod.plan_rows(meta, dict(cfg, train_subsample={"fraction": 0.2}), 1, 0)["train"]
    b = runmod.plan_rows(meta, dict(cfg, train_subsample={"fraction": 0.2}), 1, 0)["train"]
    c = runmod.plan_rows(meta, dict(cfg, train_subsample={"fraction": 0.2}), 1, 1)["train"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    full = runmod.plan_rows(meta, cfg, 1, 0)["train"]
    one = runmod.subsample_train(meta, full, 1.0, 0)
    assert np.array_equal(one, full)
    with pytest.raises(ValueError):
        runmod.subsample_train(meta, full, 0.0, 0)


def test_permutation_within_source_moves_only_code(world):
    cfg, meta = _meta(world, make_config(world))
    rows = runmod.plan_rows(meta, cfg, 1, 0)["train"]
    y = meta["label"].to_numpy()[rows].astype(int)
    src = meta["source"].to_numpy()[rows]
    p = runmod.permute_labels(meta, rows, "within_source", 0)
    assert (p[src == "SaMi-Trop"] == 1).all() and (p[src == "PTB-XL"] == 0).all()
    code = src == "CODE-15%"
    assert (p[code] != y[code]).any()
    # the number of positive CODE-15% patients is unchanged, and each patient keeps one label
    keys = meta["patient_key"].astype(str).to_numpy()[rows]
    per_patient = pd.DataFrame({"k": keys, "y": p}).groupby("k")["y"].nunique()
    assert (per_patient == 1).all()
    before = pd.DataFrame({"k": keys[code], "y": y[code]}).groupby("k")["y"].max().sum()
    after = pd.DataFrame({"k": keys[code], "y": p[code]}).groupby("k")["y"].max().sum()
    assert before == after
    # seeded
    assert np.array_equal(p, runmod.permute_labels(meta, rows, "within_source", 0))
    assert not np.array_equal(p, runmod.permute_labels(meta, rows, "within_source", 1))


def test_permutation_all_crosses_sources(world):
    cfg, meta = _meta(world, make_config(world))
    rows = runmod.plan_rows(meta, cfg, 1, 0)["train"]
    src = meta["source"].to_numpy()[rows]
    p = runmod.permute_labels(meta, rows, "all", 0)
    assert (p[src == "SaMi-Trop"] == 0).any() and (p[src == "PTB-XL"] == 1).any()
    keys = meta["patient_key"].astype(str).to_numpy()[rows]
    y = meta["label"].to_numpy()[rows].astype(int)
    assert pd.DataFrame({"k": keys, "y": p}).groupby("k")["y"].max().sum() == \
        pd.DataFrame({"k": keys, "y": y}).groupby("k")["y"].max().sum()
    with pytest.raises(ValueError):
        runmod.permute_labels(meta, rows, "per_record", 0)


def test_config_validation(world):
    with pytest.raises(ValueError, match="train_subsample"):
        runmod.load_config(make_config(world, train_subsample={"fraction": 0.1, "by": "record"}))
    with pytest.raises(ValueError, match="label_permutation"):
        runmod.load_config(make_config(world, label_permutation="per_record"))


def test_end_to_end_records_what_it_did(world):
    cfg_path = make_config(world, run_name="perm", label_permutation="within_source", train_subsample={"fraction": 0.5},
                           eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
    s = runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    rj = json.loads((Path(s["run_dir"]) / "run.json").read_text())
    assert rj["label_permutation"]["kind"] == "within_source" and rj["label_permutation"]["n_changed"] > 0
    assert rj["train_subsample"] == {"fraction": 0.5}
    tp = pd.read_parquet(Path(s["run_dir"]) / "preds_train_pool_f1.parquet")
    assert {"label", "label_used"} <= set(tp.columns) and (tp["label"] != tp["label_used"]).any()
    assert len(tp) == rj["n_train"]
