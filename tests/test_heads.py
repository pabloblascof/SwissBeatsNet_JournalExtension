"""Heads (src/models/heads.py) and the head fit (src/train/head.py).

The load-bearing checks: the head has exactly the anchor's parameterisation,
the ensemble logit is the unweighted mean of the lead logits, two fits with
the same seed are bit-identical, a memmap is trained from without being
loaded, and the one-epoch schedule runs at half the peak LR -- the
documented consequence of the anchor's ``max_epochs=1``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.eval import metrics as M
from src.models.heads import EnsembleHead, LinearProbe
from src.train.head import HeadConfig, fit_head, predict_head


def planted_world(n=600, n_leads=12, dim=768, seed=0, shift=2.0, n_signal=16):
    """Random features with a planted class-dependent shift in the first dims."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, n_leads, dim)).astype(np.float32)
    y = (rng.random(n) < 0.3).astype(int)
    x[y == 1, :, :n_signal] += shift
    return x, y


# --- src/models/heads.py ----------------------------------------------------


def test_shapes_and_mean_of_leads():
    torch.manual_seed(0)
    head = EnsembleHead().eval()
    x = torch.randn(5, 12, 768)
    per = head.per_lead_logits(x)
    assert per.shape == (5, 12)
    assert torch.allclose(head(x), per.mean(dim=1))


def test_anchor_parameterisation():
    """768->384->ReLU->Dropout->1 per lead, twelve leads, mean of logits."""
    head = EnsembleHead()
    per_lead = 768 * 384 + 384 + 384 * 1 + 1
    assert sum(p.numel() for p in head.parameters()) == 12 * per_lead
    assert isinstance(head.leads[0][2], torch.nn.Dropout) and head.leads[0][2].p == 0.3
    lin = EnsembleHead(kind="linear")
    assert sum(p.numel() for p in lin.parameters()) == 12 * (768 + 1)


def test_bad_kind_and_bad_shape():
    with pytest.raises(ValueError):
        EnsembleHead(kind="mlp")
    with pytest.raises(ValueError):
        EnsembleHead()(torch.zeros(2, 11, 768))


def test_deterministic_construction():
    torch.manual_seed(7)
    a = EnsembleHead()
    torch.manual_seed(7)
    b = EnsembleHead()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_linear_probe():
    torch.manual_seed(0)
    p = LinearProbe(16, 3)
    assert p(torch.randn(4, 16)).shape == (4, 3)
    assert LinearProbe(16, 1)(torch.randn(4, 16)).shape == (4,)
    with pytest.raises(ValueError):
        p(torch.randn(4, 15))


# --- src/train/head.py ------------------------------------------------------


def test_anchor_schedule_runs_at_half_peak_lr():
    """epochs=1 with warmup 50: the single epoch sees 0.5 * base_lr * 100/256."""
    x, y = planted_world(n=200)
    cfg = HeadConfig()  # anchor defaults
    assert cfg.peak_lr == pytest.approx(1e-3 * 100 / 256)
    _, log = fit_head(x, y, cfg, seed=0)
    assert log["lr_per_epoch"] == [pytest.approx(0.5 * cfg.peak_lr)]
    assert log["n_batches_per_epoch"] == 2  # 200 // 100, drop_last
    assert len(log["train_loss"]) == 1


def test_fit_reaches_auroc_on_held_out():
    x, y = planted_world(n=600)
    xt, yt = planted_world(n=300, seed=1)
    cfg = HeadConfig(epochs=8, base_lr=5e-3, batch_size=50)
    head, log = fit_head(x, y, cfg, seed=0)
    scores = predict_head(head, xt)
    assert scores.shape == (300,)
    assert M.auroc(yt, scores) > 0.9
    assert log["train_loss"][-1] < log["train_loss"][0]


def test_two_fits_same_seed_are_identical():
    x, y = planted_world(n=300)
    cfg = HeadConfig(epochs=2, batch_size=50)
    h1, _ = fit_head(x, y, cfg, seed=3)
    h2, _ = fit_head(x, y, cfg, seed=3)
    for a, b in zip(h1.parameters(), h2.parameters()):
        assert torch.equal(a, b)
    h3, _ = fit_head(x, y, cfg, seed=4)
    assert any(not torch.equal(a, b) for a, b in zip(h1.parameters(), h3.parameters()))


def test_trains_from_memmap_without_loading(tmp_path):
    x, y = planted_world(n=300)
    path = tmp_path / "cls.f32"
    np.memmap(path, dtype=np.float32, mode="w+", shape=x.shape)[:] = x
    mm = np.memmap(path, dtype=np.float32, mode="r", shape=x.shape)
    cfg = HeadConfig(epochs=2, batch_size=50)
    h_mm, _ = fit_head(mm, y, cfg, seed=0)
    h_np, _ = fit_head(x, y, cfg, seed=0)
    for a, b in zip(h_mm.parameters(), h_np.parameters()):
        assert torch.equal(a, b)
    assert np.allclose(predict_head(h_mm, mm, batch_size=64), predict_head(h_np, x), atol=1e-5)


def test_selection_keeps_best_epoch_by_val_metric():
    x, y = planted_world(n=400)
    xv, yv = planted_world(n=200, seed=2)
    cfg = HeadConfig(epochs=4, base_lr=5e-3, batch_size=50, select_metric="tpr_at_5",
                     val_permutations=10)
    head, log = fit_head(x, y, cfg, seed=0, val=(xv, yv))
    assert len(log["val_metric"]) == 4
    assert log["best_epoch"] == int(np.argmax(log["val_metric"]))
    assert log["best_val_metric"] == max(log["val_metric"])


def test_worst_group_selection_needs_groups():
    x, y = planted_world(n=200)
    cfg = HeadConfig(epochs=1, batch_size=50, select_metric="worst_group")
    with pytest.raises(ValueError, match="val_groups"):
        fit_head(x, y, cfg, seed=0, val=(x, y))
    groups = np.where(np.arange(200) % 2 == 0, "a", "b")
    _, log = fit_head(x, y, cfg, seed=0, val=(x, y), val_groups=groups)
    assert log["val_detail"][0]["n_groups"] == 2


def test_worst_group_selection_ignores_all_positive_groups():
    """An all-positive validation stratum scores 0.05 by construction and must not drive selection."""
    from src.train.head import _val_metric
    cfg = HeadConfig(select_metric="worst_group", val_permutations=8)
    labels = np.r_[np.tile([1] + [0] * 19, 5), np.ones(20)].astype(np.int64)   # 5% prevalence
    logits = labels + 0.01 * np.random.default_rng(0).standard_normal(len(labels))   # perfect ranker
    groups = np.r_[np.full(100, "abnormal|<40|Male"), np.full(20, "unknown|>60|Male")]
    score, detail = _val_metric(cfg, labels, logits, groups)
    assert score == pytest.approx(1.0) and detail["worst_group"] == "abnormal|<40|Male"
    assert detail["eligibility"]["n_too_few_negatives"] == 1 and detail["n_groups"] == 1
    score, detail = _val_metric(cfg, np.ones(20, dtype=np.int64), logits[-20:], groups[-20:])
    assert np.isnan(score) and detail["n_groups"] == 0


def test_rejects_bad_inputs():
    x, y = planted_world(n=120)
    with pytest.raises(ValueError, match="select_metric"):
        fit_head(x, y, HeadConfig(select_metric="tpr_at_5"), seed=0)
    with pytest.raises(ValueError, match="binary"):
        fit_head(x, y + 1, HeadConfig(), seed=0)
    with pytest.raises(ValueError, match="unknown HeadConfig"):
        HeadConfig.from_dict({"lr": 1.0})
