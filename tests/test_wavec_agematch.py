"""S4C wave C, W4 ``agematch`` (D-089; R8 §3.3): the head sampler whose negative half is matched to the
positives' sex x age-band shares, computed on the training rows."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import run as runmod  # noqa: E402
from src.compass import matched_frames as MF  # noqa: E402
from src.train import head as H  # noqa: E402


def _rows(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    age = np.clip(np.where(y == 1, rng.normal(62, 12, n), rng.normal(50, 17, n)), 18, 95)
    male = (rng.random(n) < np.where(y == 1, 0.35, 0.45)).astype(int)
    return y, age, male


def test_negative_half_reproduces_the_positives_cell_shares():
    y, age, male = _rows()
    cells = MF.age_cells(age, male)
    w = H._age_matched_weights(y, cells).numpy()
    assert w.sum() == pytest.approx(1.0)
    assert w[y == 1].sum() == pytest.approx(0.5) and np.allclose(w[y == 1], w[y == 1][0])
    neg_mass = w[y == 0].sum()
    assert neg_mass == pytest.approx(0.5)
    for c in np.unique(cells[y == 1]):
        pos_share = ((cells == c) & (y == 1)).sum() / (y == 1).sum()
        assert w[(cells == c) & (y == 0)].sum() / neg_mass == pytest.approx(pos_share)
        within = w[(cells == c) & (y == 0)]
        assert np.allclose(within, within[0])  # uniform within a cell
    no_pos = ~np.isin(cells, np.unique(cells[y == 1]))
    assert (w[(y == 0) & no_pos] == 0).all()
    # the realised draw follows the weights: negative cell shares of a large sample match the positives'
    gen = torch.Generator().manual_seed(0)
    cfg = H.HeadConfig(sampler="age_matched")
    idx = H._epoch_order(y, cfg, gen, cells)
    for _ in range(3):
        idx = np.concatenate([idx, H._epoch_order(y, cfg, gen, cells)])
    drawn = idx[y[idx] == 0]
    top = pd.Series(cells[y == 1]).value_counts(normalize=True).head(4)
    for c, share in top.items():
        assert (cells[drawn] == c).mean() == pytest.approx(share, abs=0.02)
    assert (y[idx] == 1).mean() == pytest.approx(0.5, abs=0.02)


def test_a_positive_cell_without_negatives_borrows_the_nearest_band():
    y = np.array([1, 1, 0, 0, 0])
    cells = np.array([2 * 3 + 1, 2 * 5 + 1, 2 * 4 + 1, 2 * 4 + 1, 2 * 8 + 0])
    w = H._age_matched_weights(y, cells).numpy()
    assert w[2:4].sum() == pytest.approx(0.5) and w[4] == 0.0


def test_config_needs_balanced_and_unknown_sampler_is_refused():
    with pytest.raises(ValueError, match="balanced"):
        H.HeadConfig(sampler="age_matched", balanced=False, loss="bce")
    with pytest.raises(ValueError, match="sampler"):
        H.HeadConfig(sampler="nope")


def test_fit_head_logs_the_matched_cells_and_needs_them():
    y, age, male = _rows(n=800, seed=1)
    feats = np.random.default_rng(2).standard_normal((len(y), 12, 16)).astype(np.float32)
    cfg = H.HeadConfig(sampler="age_matched", epochs=1, batch_size=50, warmup_epochs=1, schedule_epochs=2)
    with pytest.raises(ValueError, match="strata"):
        H.fit_head(feats, y, cfg, seed=0, device="cpu", verbose=False)
    head, log = H.fit_head(feats, y, cfg, seed=0, device="cpu", verbose=False, strata=MF.age_cells(age, male))
    assert log["sampler"]["kind"] == "age_matched"
    shares = {c["cell"]: (c["pos_share"], c["neg_sampled_share"]) for c in log["sampler"]["cells"]}
    assert all(abs(p - q) < 1e-9 for p, q in shares.values() if p > 0 and q > 0)


def test_run_passes_the_training_rows_cells():
    meta = pd.DataFrame({"age": [30.0, 47.0, 88.0, 61.0], "sex": ["Male", "Female", "Male", "Female"],
                         "duration_s": [10.0, 7.3, 10.0, 10.0]})
    rows = np.array([0, 2, 3])
    got = runmod.sampler_inputs(meta, rows, "age_matched")["strata"]
    assert np.array_equal(got, MF.age_cells(meta["age"].to_numpy()[rows], np.array([1, 1, 0])))
    assert runmod.sampler_inputs(meta, rows, None) == {}
    bad = meta.assign(age=[30.0, np.nan, 88.0, 61.0])
    with pytest.raises(ValueError, match="age or sex"):
        runmod.sampler_inputs(bad, np.array([1]), "age_matched")
