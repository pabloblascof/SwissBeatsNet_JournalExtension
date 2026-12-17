"""The R8 exploratory driver (``scripts/experiments/matched_frames_explore.py``) on synthetic run folders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.experiments import matched_frames_explore as X
from src.compass import cohort_frames as CF
from src.compass import duration as D
from src.compass import matched_frames as MF
from src.compass import provenance_frames as PF
from test_matched_frames import synthetic_fold  # noqa: E402  (tests/ is on sys.path under pytest)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    fold = synthetic_fold(n=40000, seed=11)
    meta = fold[["record", "age", "sex", "duration_s"]].copy()
    train = fold.sample(frac=0.5, random_state=0)[["record", "patient_key", "source", "label"]].reset_index(drop=True)
    rng = np.random.default_rng(3)
    for model, shift in (("m0", 0.0), ("m1", 0.3), ("e1", 0.6)):
        for k in (1, 2):
            run = root / X.MODELS[model]("inner3", k, 0)
            run.mkdir(parents=True)
            noise = rng.standard_normal(len(fold))
            test = fold.drop(columns=["age"]).assign(score=fold["score"] + shift * noise, outer_fold=k)
            test.to_parquet(run / "preds_outer_fold_all.parquet")
            train.assign(score=rng.standard_normal(len(train)) + 2 * train["label"]).to_parquet(
                run / f"preds_train_pool_f{k}.parquet")
    return root, fold, meta


def test_one_run_reproduces_the_frames(world, monkeypatch):
    root, fold, meta = world
    monkeypatch.setattr(X, "RUNS", root)
    row = X.one_run("inner3", "e1", 1, 0, meta, n_frames=3, n_frames_copies=3)
    assert row["model"] == "e1" and row["fold"] == 1
    test, _ = X.load_run("inner3", "e1", 1, 0)
    long = PF._long(MF.with_age(test, meta), D.LONG_SECONDS)
    lab, sc = long["label"].to_numpy(float), long["score"].to_numpy(float)
    for name, (cons, _) in CF.constructions(long).items():          # the registered construction, same seed
        assert row[name] == CF._point(lab, sc, cons, D.set_seed(0, name), CF._fast(10**3))
    assert row[CF.COMPOSITE] == pytest.approx(np.mean([row[n] for n in CF.COMPONENTS]))
    assert row[MF.COMPOSITE] == pytest.approx(np.mean([row[n] for n in MF.COMPONENTS]))
    for key in ("slope_sd_per_decade", "r2_age_sex", "auroc_reds", "auroc_resid_elsa_nn", "T3_resid"):
        assert np.isfinite(row[key]), key
    assert X.one_run("inner3", "e1", 3, 0, meta, 3, 3) is None                # missing runs are skipped


def test_m_member_is_the_zmean_on_seed0_scale(world, monkeypatch):
    root, _, _ = world
    monkeypatch.setattr(X, "RUNS", root)
    t0, tr0 = X.load_run("inner3", "m0", 2, 0)
    t1, tr1 = X.load_run("inner3", "m1", 2, 0)
    tm, _ = X.load_run("inner3", "m_member", 2, 0)
    (mu0, sd0), (mu1, sd1) = X._zscore(tr0), X._zscore(tr1)
    want = mu0 + sd0 * ((t0["score"] - mu0) / sd0 + (t1["score"] - mu1) / sd1) / 2
    assert np.allclose(tm["score"].to_numpy(), want.to_numpy())


def test_contrasts_pair_by_fold_and_seed():
    rows = pd.DataFrame([dict(protocol="outer", model=m, fold=k, seed=h, T3=v + 0.01 * k)
                         for m, v in (("a", 0.5), ("b", 0.4)) for k in (1, 2, 3) for h in (0, 1)])
    c = X.contrast(rows, "outer", "a", "b", "T3", (1, 2, 3))
    assert c["mean"] == pytest.approx(0.1) and c["n_folds"] == 3 and c["n_positive_folds"] == 3
    assert X.contrast(rows, "outer", "a", "c", "T3", (1, 2, 3)) is None
