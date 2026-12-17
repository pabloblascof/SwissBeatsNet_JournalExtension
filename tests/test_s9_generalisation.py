"""S9.lodo / S9.overfit post-processing (D-097): the pure pieces of ``scripts/experiments/s9_generalisation.py``.

* The run-id templates of every new family are exactly the queue's run ids.
* The flag threshold is the 95th percentile of the fold's CODE-15% scores, so 5% of them lie above it.
* The in-sample subsample matches the reporting fold's (source, label) counts, never exceeds a training stratum
  and is seeded.
* The variance components recover a planted fold effect and a planted seed effect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.experiments import s9_generalisation as G
from scripts.experiments import s9_generalisation_queue as Q


def test_templates_match_the_queue():
    queued = {j["done_marker"].split("/")[2] for j in Q.build(write=False, link=False)}
    templated = {r for t in G.new_families().values() for r in G.run_ids(t)}
    assert templated == queued
    assert set(G.new_families()) >= {"lodo_code_M", "lodo_sami_E1", "lodo_ptbxl_M", "lc0p01_E1", "ep10_E1",
                                     "permwithin_E1", "permall_E1"}
    assert G.comparator("lodo_code_M") == "in_M" and G.comparator("lc0p1_E1") == "in_E1"


def test_flag_threshold_flags_five_percent_of_code():
    rng = np.random.default_rng(0)
    fold = pd.DataFrame({"source": ["CODE-15%"] * 10000 + ["PTB-XL"] * 500,
                         "score": np.r_[rng.normal(size=10000), rng.normal(1.0, 1.0, 500)]})
    thr = G.flag_threshold(fold)
    code = fold.loc[fold.source == "CODE-15%", "score"]
    assert abs((code > thr).mean() - 0.05) < 1e-3
    with pytest.raises(ValueError):
        G.flag_threshold(fold[fold.source == "PTB-XL"])


def test_matched_subsample():
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"source": rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], 4000, p=[.8, .05, .15]),
                          "label": 0, "record": [f"r{i}" for i in range(4000)]})
    train.loc[train.source == "SaMi-Trop", "label"] = 1
    train.loc[(train.source == "CODE-15%") & (rng.random(4000) < 0.03), "label"] = 1
    test = train.sample(1000, random_state=2).reset_index(drop=True)
    test = pd.concat([test, pd.DataFrame({"source": ["SaMi-Trop"] * 500, "label": 1,
                                          "record": [f"t{i}" for i in range(500)]})], ignore_index=True)
    sub = G.matched_subsample(train, test, seed=3)
    want = test.groupby(["source", "label"]).size()
    have = sub.groupby(["source", "label"]).size()
    avail = train.groupby(["source", "label"]).size()
    for key in want.index:
        assert have.get(key, 0) == min(want[key], avail.get(key, 0))
    assert sub["record"].is_unique
    assert G.matched_subsample(train, test, seed=3).equals(sub)
    assert not G.matched_subsample(train, test, seed=4).equals(sub)


def test_variance_components_recover_planted_effects():
    rng = np.random.default_rng(5)
    fold_eff = {k: e for k, e in zip(G.FOLDS, [0.0, 0.1, -0.1, 0.05, -0.05])}
    vals = {(k, s): 0.5 + fold_eff[k] + rng.normal(0, 1e-6) for k in G.FOLDS for s in G.SEEDS}
    comp = G.variance_components(vals)
    assert comp["between_fold_sd"] == pytest.approx(np.std(list(fold_eff.values()), ddof=1), rel=1e-3)
    assert comp["within_fold_seed_sd"] < 1e-5
    seeds = {(k, s): 0.5 + [0.0, 0.02, -0.02][s] for k in G.FOLDS for s in G.SEEDS}
    comp = G.variance_components(seeds)
    assert comp["between_fold_sd"] == pytest.approx(0.0, abs=1e-12)
    assert comp["within_fold_seed_sd"] == pytest.approx(0.02, rel=1e-6)
    with pytest.raises(ValueError):
        G.variance_components({(0, 0): 1.0})


def test_clustered_needs_all_pairs():
    full = {(k, s): 0.01 for k in G.FOLDS for s in G.SEEDS}
    c = G.clustered(full)
    assert c is not None and abs(c["mean"] - 0.01) < 1e-12
    full.pop((0, 0))
    assert G.clustered(full) is None
