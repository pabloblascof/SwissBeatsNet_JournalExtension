"""S4C wave B, H4 ``tailneg`` (docs/journal/S4C_IMPROVE.md amendment B1; R6 B3): the tail-negative weights
(normalisation, the tail-mass target, the trim), the patient-grouped cross-fit, bit identity with the anchor
recipe when the weights are uniform and ``pos_fraction`` is 0.5, the warm start, and that ``src.run`` reads
only training rows while fitting."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import run as runmod  # noqa: E402
from src.models import heads as H  # noqa: E402
from src.train import head as TH  # noqa: E402


def _scores(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.normal(-2.0, 1.5, size=n)
    s[: n // 50] += rng.exponential(2.0, size=n // 50)  # a heavier upper tail
    return s


# --- the weights ----------------------------------------------------------------


def test_tail_weights_hit_the_tail_mass_and_cap_at_the_trim_quantile():
    s = _scores()
    w, info = TH.tail_weights(s, tail_q=0.95, tail_mass=0.5, trim_q=0.99)
    q95, q99 = np.quantile(s, 0.95), np.quantile(s, 0.99)
    tail = s > q95
    assert info["q_tail"] == pytest.approx(q95) and info["q_trim"] == pytest.approx(q99)
    assert w[tail].sum() / w.sum() == pytest.approx(0.5, abs=1e-9) and info["tail_mass"] == pytest.approx(0.5)
    assert info["n_tail"] == int(tail.sum()) and abs(info["n_tail"] / len(s) - 0.05) < 1e-3
    # the trim: every negative at or above q99 carries the cap, and nothing exceeds it
    assert np.all(w[s >= q99] == 1.0) and w.max() == 1.0 and info["n_capped"] == int((s >= q99).sum())
    # monotone in the stage-1 score below the cap, strictly positive
    order = np.argsort(s)
    assert np.all(np.diff(w[order]) >= 0) and w.min() > 0
    # w = exp((min(s, q99) - q99) / tau)
    assert np.allclose(w, np.exp((np.minimum(s, q99) - q99) / info["tau"]))
    assert 0 < info["ess_frac"] < 1


def test_tail_share_falls_with_temperature_and_tau_inf_is_uniform():
    s = _scores(seed=1)
    q95, q99 = np.quantile(s, 0.95), np.quantile(s, 0.99)
    shares = []
    for tau in (0.05, 0.2, 1.0, 5.0, 50.0):
        w = TH.tail_weights_at(s, tau, q99)
        shares.append(w[s > q95].sum() / w.sum())
    assert all(a > b for a, b in zip(shares, shares[1:]))
    assert np.array_equal(TH.tail_weights_at(s, math.inf, q99), np.ones(len(s)))
    for bad in (dict(tail_mass=0.04), dict(tail_mass=1.0)):
        with pytest.raises(ValueError, match="reachable"):
            TH.tail_weights(s, **bad)


def test_sampler_weights_are_normalised_per_class():
    rng = np.random.default_rng(2)
    y = (rng.random(3000) < 0.1).astype(int)
    w = rng.random(int((y == 0).sum())) + 0.01
    p = TH.tail_sampler_weights(y, w, 0.10).numpy()
    assert p.sum() == pytest.approx(1.0) and p[y == 1].sum() == pytest.approx(0.10)
    assert np.allclose(p[y == 1], p[y == 1][0])
    assert np.allclose(p[y == 0] / p[y == 0].sum(), w / w.sum())
    with pytest.raises(ValueError):
        TH.tail_sampler_weights(y, w[:-1], 0.1)


def test_uniform_weights_with_half_positives_are_the_anchor_draw_bit_for_bit():
    rng = np.random.default_rng(3)
    y = (rng.random(997) < 0.07).astype(int)
    p = TH.tail_sampler_weights(y, TH.tail_weights_at(rng.normal(size=int((y == 0).sum())), math.inf, 0.0), 0.5)
    base = TH._balanced_weights(y)
    assert torch.equal(p, 0.5 * base)
    cfg = TH.HeadConfig()
    a = TH._epoch_order(y, cfg, torch.Generator().manual_seed(7))
    b = TH._epoch_order(y, cfg, torch.Generator().manual_seed(7), sample_weights=p)
    assert np.array_equal(a, b)


def _planted(n=1200, L=12, D=16, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    x = rng.normal(size=(n, L, D)).astype(np.float32)
    x[y == 1, :, :4] += 0.8
    groups = np.array([f"p{i // 2}" for i in range(n)])  # two records per patient
    return x, y, groups


def test_fit_with_uniform_sample_weights_is_the_anchor_fit_bit_for_bit():
    x, y, _ = _planted()
    cfg = TH.HeadConfig(epochs=1, batch_size=50)
    h0, _ = TH.fit_head(x, y, cfg, seed=4)
    p = TH.tail_sampler_weights(y, np.ones(int((y == 0).sum())), 0.5)
    h1, log1 = TH.fit_head(x, y, cfg, seed=4, sample_weights=p)
    s0, s1 = h0.state_dict(), h1.state_dict()
    assert s0.keys() == s1.keys() and all(torch.equal(s0[k], s1[k]) for k in s0)
    assert log1["sample_weights"]["pos_mass"] == pytest.approx(0.5)


# --- the cross-fit and the two-stage fit ------------------------------------------


def test_crossfit_partition_keeps_patients_together_and_is_seeded():
    _, _, groups = _planted(n=1001)
    a = TH.crossfit_partition(groups, 4, seed=0)
    assert set(a.tolist()) == {0, 1, 2, 3}
    for g in np.unique(groups):
        assert len(set(a[groups == g].tolist())) == 1
    sizes = np.bincount(a)
    assert sizes.max() - sizes.min() <= 2  # at most one patient of two records apart
    assert np.array_equal(a, TH.crossfit_partition(groups, 4, seed=0))
    assert not np.array_equal(a, TH.crossfit_partition(groups, 4, seed=1))


def test_tailneg_fit_logs_its_weights_and_warm_starts_from_the_base_head(monkeypatch):
    x, y, groups = _planted()
    cfg = TH.HeadConfig(epochs=1, batch_size=50, neg_weighting="tail_kl")
    calls = []
    orig = TH.fit_head

    def spy(*a, **kw):
        calls.append(kw)
        return orig(*a, **kw)

    monkeypatch.setattr(TH, "fit_head", spy)
    head, log = TH.fit_head(x, y, cfg, seed=5, crossfit_groups=groups, row_sources=np.where(y == 1, "A", "B"))
    assert type(head) is H.EnsembleHead
    t = log["tailneg"]
    assert t["tail_mass"] == pytest.approx(0.5, abs=1e-9) and t["n_neg"] == int((y == 0).sum())
    assert sum(p["n_scored"] for p in t["parts"]) == len(y)
    assert all(p["n_fit"] + p["n_scored"] == len(y) for p in t["parts"])
    assert log["sample_weights"]["pos_mass"] == pytest.approx(0.10) and log["sample_weights"]["warm_start"]
    assert log["config"]["neg_weighting"] == "tail_kl" and t["neg_weight_share_by_source"] == {"B": 1.0}
    # 1 outer call, 4 stage-1 fits, the base fit, the refit; the refit starts from the plain recipe's head
    assert len(calls) == 7 and calls[-1]["init_state"] is not None and calls[-1]["sample_weights"] is not None
    monkeypatch.setattr(TH, "fit_head", orig)
    base, _ = TH.fit_head(x, y, TH.HeadConfig(epochs=1, batch_size=50), seed=5)
    warm, sb = calls[-1]["init_state"], base.state_dict()
    assert warm.keys() == sb.keys() and all(torch.equal(warm[k].cpu(), sb[k].cpu()) for k in sb)
    # warm_start: none refits from a fresh init
    calls.clear()
    monkeypatch.setattr(TH, "fit_head", spy)
    TH.fit_head(x, y, TH.HeadConfig(epochs=1, batch_size=50, neg_weighting="tail_kl", warm_start="none"), seed=5,
                crossfit_groups=groups)
    assert len(calls) == 6 and calls[-1]["init_state"] is None
    with pytest.raises(ValueError, match="crossfit_groups"):
        TH.fit_head(x, y, cfg, seed=5)


def test_tailneg_config_validation_and_defaults():
    d = TH.HeadConfig()
    assert d.neg_weighting is None and (d.tail_q, d.tail_mass, d.trim_q, d.pos_fraction, d.crossfit_parts,
                                        d.warm_start) == (0.95, 0.5, 0.99, 0.10, 4, "base")
    ok = TH.HeadConfig(neg_weighting="tail_kl")
    assert TH.HeadConfig.from_dict(json.loads(json.dumps(ok.to_dict()))) == ok
    for bad in (dict(neg_weighting="pauc"), dict(warm_start="ema"),
                dict(neg_weighting="tail_kl", tail_q=0.99, trim_q=0.95),
                dict(neg_weighting="tail_kl", tail_mass=0.04), dict(neg_weighting="tail_kl", pos_fraction=1.0),
                dict(neg_weighting="tail_kl", crossfit_parts=1), dict(neg_weighting="tail_kl", loss="focal"),
                dict(neg_weighting="tail_kl", sampler="duration_stratified"),
                dict(neg_weighting="tail_kl", select_metric="tpr_at_5"), dict(neg_weighting="tail_kl", preload=True)):
        with pytest.raises(ValueError):
            TH.HeadConfig(**bad)


# --- src.run: only training rows are read while fitting ----------------------------


class _Spy:
    """A feature array that records which rows are read while ``on``."""

    def __init__(self, a):
        self._a, self.shape, self.on, self.read = a, a.shape, False, []

    def __getitem__(self, idx):
        if self.on:
            self.read.append(np.unique(np.arange(self.shape[0])[idx]))
        return self._a[idx]

    def __len__(self):
        return self.shape[0]

    def __getattr__(self, name):
        return getattr(self._a, name)


def test_run_tailneg_fits_on_training_rows_only(tmp_path, monkeypatch):
    from test_run import make_config, make_world

    make_world(tmp_path)
    spies = []
    orig_open, orig_fit = runmod.open_features, runmod.fit_head

    def spy_open(*a, **kw):
        spies.append(_Spy(orig_open(*a, **kw)))
        return spies[-1]

    def spy_fit(*a, **kw):
        spies[-1].on = True
        try:
            return orig_fit(*a, **kw)
        finally:
            spies[-1].on = False

    monkeypatch.setattr(runmod, "open_features", spy_open)
    monkeypatch.setattr(runmod, "fit_head", spy_fit)
    cfg_path = make_config(tmp_path, run_name="h4", head=dict(epochs=1, batch_size=50, neg_weighting="tail_kl"),
                           eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
    s = runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    t = s["head_log"]["tailneg"]
    assert t["tail_mass"] == pytest.approx(0.5, abs=1e-9) and len(t["parts"]) == 4

    cfg, _, _ = runmod.load_config(cfg_path)
    meta = runmod.load_world(cfg)
    lab = runmod.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[lab.index, "label"] = lab["label"].astype(float)
    rows = runmod.plan_rows(meta, cfg, 1, 0)
    read = np.unique(np.concatenate(spies[-1].read))
    assert np.array_equal(read, np.sort(rows["train"]))  # every training row (stage 1 scores each), nothing else
    assert not np.isin(read, rows["test"]).any() and (meta["outer_fold"].to_numpy()[read] != 1).all()
    # the guard: a cross-fit over reporting-fold rows is refused
    with pytest.raises(runmod.LeakageError):
        runmod.tailneg_inputs(meta, rows["test"], "tail_kl", 1)
    assert runmod.tailneg_inputs(meta, rows["train"], None, 1) == {}
