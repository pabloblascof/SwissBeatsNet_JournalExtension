"""S4C wave B, H5 ``aug`` (docs/journal/S4C_IMPROVE.md amendment B2 item 2).

What these tests cover:

* SynthAcq views are a fixed function of (record, view): independent of the encoder and of which rows are
  encoded, never the identity, and confined to the support.
* The head recipe with views equal to the clean features is the anchor's, bit for bit.
* In ``src.run``, augmented features are only ever read for training rows, and evaluation always uses clean
  features.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import run as runmod  # noqa: E402
from src.data import features_aug as FA  # noqa: E402
from src.models import anchor as A  # noqa: E402
from src.objectives import data as OD  # noqa: E402
from src.objectives import synth_acq as SA  # noqa: E402
from src.train import head as TH  # noqa: E402


# --- the views ---------------------------------------------------------------------


def test_view_draws_are_per_record_view_and_never_identity():
    rows = np.arange(500)
    ids, sev = FA.view_draws(rows, 1, FA.TRAIN_SALT)
    assert ids.min() >= 1 and ids.max() <= SA.N_CLASSES - 1 and set(ids.tolist()) == set(range(1, SA.N_CLASSES))
    assert ((sev >= 0) & (sev < 1)).all()
    sub = np.array([7, 3, 499, 250])
    i2, s2 = FA.view_draws(sub, 1, FA.TRAIN_SALT)
    assert np.array_equal(i2, ids[sub]) and np.array_equal(s2, sev[sub])  # independent of the request
    i3, _ = FA.view_draws(rows, 2, FA.TRAIN_SALT)
    i4, _ = FA.view_draws(rows, 1, FA.DIAG_SALT)
    assert (i3 != ids).mean() > 0.5 and (i4 != ids).mean() > 0.5


def _padded_signals(n, seed=0):
    x = OD.synthetic_signals(n, seed=seed)
    x[1::2, :400, :] = 0.0  # the 7.3 s layout: exact zeros at both ends
    x[1::2, -400:, :] = 0.0
    return x


def test_augmented_block_is_confined_to_the_support_and_always_perturbed():
    x = torch.from_numpy(_padded_signals(8))
    synth = SA.SynthAcq(seed=0, device="cpu", aug_prob=1.0)
    rows = np.arange(8)
    y = FA.augment_block(x, 0, rows, 1, FA.TRAIN_SALT, synth)
    assert y.shape == x.shape
    assert torch.equal(y[1::2, :400], torch.zeros_like(y[1::2, :400]))
    assert torch.equal(y[1::2, -400:], torch.zeros_like(y[1::2, -400:]))
    assert all(not torch.equal(y[i], x[i]) for i in range(8))
    y2 = FA.augment_block(x, 0, rows, 1, FA.TRAIN_SALT, SA.SynthAcq(seed=123, device="cpu", aug_prob=1.0))
    assert torch.equal(y, y2)  # the block seed, not the SynthAcq instance, fixes the draw


def test_cache_views_do_not_depend_on_the_rows_requested(tmp_path, monkeypatch):
    monkeypatch.setattr(FA, "BLOCK", 4)
    n = 10
    sig = OD.write_signal_cache(tmp_path / "sig.f32", _padded_signals(n, seed=2))
    torch.manual_seed(0)
    enc = A.build_anchor_st_mem()
    ma = FA.build_aug_features("e", sig, np.arange(n), tmp_path / "a", views=2, diag_rows=np.array([2, 5]),
                               diag_views=1, device="cpu", encoder=enc, encoder_sha256="s")
    mb = FA.build_aug_features("e", sig, np.array([9, 3, 4]), tmp_path / "b", views=2, device="cpu",
                               encoder=enc, encoder_sha256="s")
    assert ma["complete"] and mb["complete"] and ma["diag_views"] == 1 and mb["diag_views"] == 0
    a, b = FA.open_aug("a", tmp_path), FA.open_aug("b", tmp_path)
    assert b["rows"].tolist() == [3, 4, 9]
    for v in range(2):
        np.testing.assert_array_equal(np.asarray(a["views"][v][[3, 4, 9]]), np.asarray(b["views"][v]))
    clean = A.encode(enc, torch.from_numpy(np.array(OD.open_signal_cache(sig)[:n])))["cls"].numpy()
    assert not np.allclose(np.asarray(a["views"][0]), clean) and not np.allclose(
        np.asarray(a["views"][0]), np.asarray(a["views"][1]))
    d = FA.open_aug("a", tmp_path, prefix="diag")
    assert d["rows"].tolist() == [2, 5] and len(d["views"]) == 1
    assert not np.allclose(np.asarray(d["views"][0]), np.asarray(a["views"][0][[2, 5]]))  # fresh draws


def test_inner_rows_are_the_inner_protocol_pools():
    outer = np.array([0, 0, 1, 1, 2, 2, -1, 3])
    inner = np.array([3, 1, 3, 2, 0, 3, 1, 1])
    tr, sc = FA.inner_rows(outer, inner, [0])
    assert tr.tolist() == [3, 4, 7] and sc.tolist() == [2, 5]
    tr, sc = FA.inner_rows(outer, inner, [0, 1])
    assert tr.tolist() == [1, 3, 4, 7] and sc.tolist() == [0, 2, 5]


# --- the head ------------------------------------------------------------------------


def test_views_equal_to_clean_reproduce_the_anchor_fit_bit_for_bit():
    rng = np.random.default_rng(0)
    y = (rng.random(600) < 0.2).astype(int)
    x = rng.normal(size=(600, 12, 16)).astype(np.float32)
    x[y == 1, :, :4] += 0.7
    base, _ = TH.fit_head(x, y, TH.HeadConfig(epochs=1, batch_size=50), seed=3)
    aug, log = TH.fit_head(x, y, TH.HeadConfig(epochs=1, batch_size=50, aug_views=2), seed=3, aug_feats=[x, x])
    sb, sa = base.state_dict(), aug.state_dict()
    assert all(torch.equal(sb[k], sa[k]) for k in sb)
    counts = log["aug_views"]["draws_per_view"]
    assert sum(counts) == 600 // 50 * 50 and min(counts) > 120  # roughly uniform over {clean, 1, 2}
    with pytest.raises(ValueError, match="aug_feats"):
        TH.fit_head(x, y, TH.HeadConfig(epochs=1, batch_size=50, aug_views=2), seed=3)
    for bad in (dict(aug_views=-1), dict(aug_views=1.5), dict(aug_views=2, preload=True),
                dict(aug_views=2, neg_weighting="tail_kl")):
        with pytest.raises(ValueError):
            TH.HeadConfig(**bad)
    assert TH.HeadConfig().aug_views == 0


class _Spy:
    def __init__(self, a, log):
        self._a, self.shape, self.log = a, a.shape, log

    def __getitem__(self, idx):
        self.log.append(np.unique(np.arange(self.shape[0])[idx]))
        return self._a[idx]

    def __len__(self):
        return self.shape[0]


def _fake_aug_cache(root: Path, rows: np.ndarray, n_feat_rows: int, sha: str, seed=0):
    d = root / "anchor_good_disco"
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    np.save(d / "rows.npy", rows.astype(np.int64))
    for v in (1, 2):
        mm = np.memmap(d / f"view{v}.f32", dtype=np.float32, mode="w+", shape=(len(rows), 12, 768))
        mm[:] = rng.normal(size=(len(rows), 12, 768)).astype(np.float32)
        mm.flush()
        np.ones(len(rows), dtype=np.uint8).tofile(d / f"view{v}.done")
    (d / "meta.json").write_text(json.dumps({"version": 1, "complete": True, "views": 2, "diag_views": 0,
                                             "encoder_sha256": sha, "block": 256}))


def test_run_reads_views_for_training_rows_only_and_scores_clean(tmp_path, monkeypatch):
    from test_run import N, make_config, make_world

    make_world(tmp_path)
    _fake_aug_cache(tmp_path / "cache" / "features_aug", np.arange(N), N, "0" * 64)
    reads: list = []
    in_fit = {"on": False}
    orig_open, orig_fit = FA.open_aug, runmod.fit_head

    def spy_open(*a, **kw):
        out = orig_open(*a, **kw)
        out["views"] = [_Spy(v, reads) for v in out["views"]]
        return out

    def spy_fit(*a, **kw):
        in_fit["on"] = True
        n0 = len(reads)
        try:
            return orig_fit(*a, **kw)
        finally:
            in_fit["on"] = False
            in_fit["n_fit_reads"] = len(reads) - n0

    monkeypatch.setattr(FA, "open_aug", spy_open)
    monkeypatch.setattr(runmod, "fit_head", spy_fit)
    cfg_path = make_config(tmp_path, run_name="h5", head=dict(epochs=2, batch_size=50, aug_views=2),
                           features_aug_root=str(tmp_path / "cache" / "features_aug"),
                           eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
    s = runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    assert s["aug"]["views"] == 2 and sum(s["head_log"]["aug_views"]["draws_per_view"]) > 0
    assert in_fit["n_fit_reads"] == len(reads) > 0  # every read of a view happened inside the fit
    cfg, _, _ = runmod.load_config(cfg_path)
    meta = runmod.load_world(cfg)
    lab = runmod.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[lab.index, "label"] = lab["label"].astype(float)
    rows = runmod.plan_rows(meta, cfg, 1, 0)
    read = np.unique(np.concatenate(reads))  # positions in the aug cache == cache rows here (rows.npy = 0..N-1)
    assert set(read.tolist()) <= set(rows["train"].tolist())
    assert not np.isin(read, rows["test"]).any()
    # evaluation is on clean features: the saved test scores are the head on the clean cache
    import pandas as pd

    preds = pd.read_parquet(tmp_path / "runs" / "h5_f1_s0" / "preds_outer_fold_all.parquet")
    blob = torch.load(tmp_path / "runs" / "h5_f1_s0" / "head.pt", weights_only=True)
    head = TH.EnsembleHead(n_leads=12, emb_dim=768, kind="non_linear", dropout=0.3)
    head.load_state_dict(blob["state_dict"])
    feats = runmod.open_features(cfg["features_root"], cfg["model"], "cls")
    rec_row = {r: i for i, r in enumerate(meta["record"].to_numpy())}
    test_rows = np.array([rec_row[r] for r in preds["record"]])
    clean = TH.predict_head(head, np.asarray(feats[test_rows]), "cpu")
    np.testing.assert_allclose(preds["score"].to_numpy(), clean, rtol=1e-5, atol=1e-5)


def test_run_refuses_uncovered_rows_and_another_encoders_views(tmp_path):
    from test_run import make_config, make_world

    make_world(tmp_path)
    root = tmp_path / "cache" / "features_aug"
    _fake_aug_cache(root, np.arange(5), 5, "0" * 64)
    cfg_path = make_config(tmp_path, run_name="h5", head=dict(epochs=1, batch_size=50, aug_views=2),
                           features_aug_root=str(root), eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
    with pytest.raises(ValueError, match="no augmented view"):
        runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    import shutil

    shutil.rmtree(root)
    from test_run import N

    _fake_aug_cache(root, np.arange(N), N, "1" * 64)
    with pytest.raises(ValueError, match="encoder"):
        runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    assert runmod.aug_inputs({}, None, np.arange(3), 0, 1) == {}


# --- the stability diagnostic -----------------------------------------------------------------------


def test_stability_diagnostic_is_zero_on_clean_views_and_maps_records(tmp_path):
    import pandas as pd

    from scripts.experiments import h5_stability as HS
    from test_run import N, make_config, make_world

    make_world(tmp_path)
    cfg_path = make_config(tmp_path, run_name="base", head=dict(epochs=1, batch_size=50),
                           eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
    runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    run_dir = tmp_path / "runs" / "base_f1_s0"
    cfg, _, _ = runmod.load_config(cfg_path)
    meta = runmod.load_world(cfg)
    clean = runmod.open_features(cfg["features_root"], cfg["model"], "cls")
    root = tmp_path / "aug"
    d = root / "anchor_good_disco"
    d.mkdir(parents=True)
    rows = np.arange(N)[::-1].copy()[::-1]  # every row, sorted
    np.save(d / "rows.npy", rows)
    np.save(d / "diag_rows.npy", rows)
    for name, arr in (("view1", clean), ("view2", clean), ("diag1", clean)):
        mm = np.memmap(d / f"{name}.f32", dtype=np.float32, mode="w+", shape=(N, 12, 768))
        mm[:] = np.asarray(arr)
        mm.flush()
        np.ones(N, dtype=np.uint8).tofile(d / f"{name}.done")
    (d / "meta.json").write_text(json.dumps({"complete": True, "views": 2, "diag_views": 1, "encoder_sha256": "0" * 64}))
    preds = pd.read_parquet(run_dir / "preds_outer_fold_all.parquet")
    v = HS.view_logits(run_dir, preds["record"].to_numpy(), meta, root)
    np.testing.assert_allclose(v, preds["score"].to_numpy(), rtol=1e-5, atol=1e-5)
    r0 = HS.stability(preds["score"].to_numpy(), v, seed=0, n_bootstrap=20)
    assert r0.value < 1e-4 and r0.n_total == len(preds)
    mm = np.memmap(d / "diag1.f32", dtype=np.float32, mode="r+", shape=(N, 12, 768))
    mm[:] = np.asarray(clean) + np.random.default_rng(0).normal(0, 0.5, size=mm.shape).astype(np.float32)
    mm.flush()
    v2 = HS.view_logits(run_dir, preds["record"].to_numpy(), meta, root)
    r1 = HS.stability(preds["score"].to_numpy(), v2, seed=0, n_bootstrap=20)
    assert r1.value > 0.01 and r1.ci_low <= r1.value <= r1.ci_high
