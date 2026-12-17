"""S4X variational arms (src/objectives/s4x_variational.py; D-033, research note R2).

The median-beat target, the MMVM KL identities and bounds, the ELBO terms, one optimiser step on a
fixed batch, that ``vshare`` and ``vind`` differ in the prior alone, the end-to-end runner path on a
tiny encoder, and the two arm configs (D-019 fields, config_sha)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.objectives import data as D
from src.objectives import pretrain as P
from src.objectives import s4x_variational as V
from src.objectives.model import TINY_ARCH, build_encoder, load_encoder

REPO = Path(__file__).resolve().parents[1]
VSHARE = "src.objectives.s4x_variational:SharedPrivateMMVM"
VIND = "src.objectives.s4x_variational:IndependentLeadVAE"
SMALL = dict(head_hidden=64, dec_hidden=64, d_shared=8, d_private=8)


def _ecg(n: int = 6, seed: int = 0, rr_s: float = 0.8, t: int = 2250) -> torch.Tensor:
    """Synthetic 12-lead records with sharp, lead-scaled QRS spikes every ``rr_s`` seconds."""
    rng = np.random.default_rng(seed)
    tt = np.arange(t) / 250.0
    x = np.zeros((n, 12, t), dtype=np.float32)
    for i in range(n):
        phase = rng.uniform(0, rr_s)
        beat = np.zeros(t, dtype=np.float32)
        for r in np.arange(phase, tt[-1], rr_s):
            beat += np.exp(-((tt - r) ** 2) / (2 * 0.012 ** 2)) - 0.3 * np.exp(-((tt - r - 0.25) ** 2) / (2 * 0.04 ** 2))
        gains = rng.normal(0, 1, size=12).astype(np.float32)
        x[i] = gains[:, None] * beat[None] + rng.normal(0, 0.02, size=(12, t)).astype(np.float32)
    return torch.from_numpy(x)


def _plugin(cls, **kw):
    cfg = P.PretrainConfig(name="t", objective="plugin", plugin=VSHARE, arch="tiny", init="scratch", epochs=2,
                           warmup_epochs=1)
    enc = build_encoder("per_lead", "scratch", arch=TINY_ARCH, seed=0)
    return cls(cfg, TINY_ARCH, enc, **{**SMALL, **kw}), enc


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------


def test_median_beats_finds_every_beat_and_aligns_on_the_qrs():
    x = _ecg(4, rr_s=0.8)
    beats, valid, info = V.median_beats(x)
    assert beats.shape == (4, 12, 200) and valid.all()
    # 9 s at 0.8 s per beat, minus beats whose -248/+552 ms window leaves the record
    assert ((info["n_beats"] >= 8) & (info["n_beats"] <= 11)).all()
    assert torch.allclose(info["rr_s"], torch.full((4,), 0.8), atol=0.01)
    assert (info["quality"] > 0.9).all()
    peak = beats.abs().amax(1).argmax(-1)  # the QRS spike sits at the fiducial (sample 62)
    assert ((peak - 62).abs() <= 3).all()


def test_median_beats_padding_and_failures():
    x = _ecg(3, rr_s=0.8)
    x[0, :, :208] = 0.0  # a 7.3 s record, zero-padded symmetrically as the anchor does
    x[0, :, 2250 - 209:] = 0.0
    x[1] = 0.0  # no signal
    x[2] = torch.from_numpy(np.random.default_rng(1).normal(0, 1, (12, 2250)).astype(np.float32))  # noise
    beats, valid, info = V.median_beats(x)
    assert bool(valid[0]) and not bool(valid[1]) and not bool(valid[2])
    assert (beats[1] == 0).all() and (beats[2] == 0).all()
    f = info["fiducials"][0]
    f = f[f < 2250]
    assert len(f) >= 6  # no window reaches into the padding (the duration cue stays out of the target)
    assert (f - 62 >= 208).all() and (f + 138 - 1 <= 2250 - 209 - 1).all()


# ---------------------------------------------------------------------------
# KL identities and bounds
# ---------------------------------------------------------------------------


def test_mmvm_kl_is_zero_for_identical_posteriors_and_for_the_standard_normal():
    torch.manual_seed(0)
    mu = torch.randn(5, 1, 6).expand(5, 12, 6).contiguous()
    lv = torch.randn(5, 1, 6).expand(5, 12, 6).contiguous()
    kl = V.mmvm_kl_exact(mu, lv, 0.0, n_samples=8)  # h = q exactly, every draw is 0
    assert kl.abs().max() < 1e-4
    z = torch.zeros(5, 12, 6)
    for a in (0.0, 1.0 / 13, 0.5, 1.0):  # all posteriors N(0, I): h = N(0, I) = q
        assert V.mmvm_kl_exact(z, z, a, n_samples=8).abs().max() < 1e-4


def test_mmvm_kl_limits_and_bounds():
    torch.manual_seed(1)
    b, l_, d = 64, 12, 4
    mu = torch.randn(b, l_, d)
    lv = torch.randn(b, l_, d).clamp(-2, 1)
    # alpha = 1: the MC estimate of KL(q || N(0, I)) matches the closed form
    err = V.mmvm_kl_exact(mu, lv, 1.0, n_samples=4000) - V.kl_normal(mu, lv)  # SE ~0.05 per entry
    assert float(err.mean().abs()) < 0.02 and float(err.abs().max()) < 0.3
    # Jensen (the official MMVM regulariser) upper-bounds the exact KL
    for a in (0.0, 1.0 / 13, 0.5):
        exact = V.mmvm_kl_exact(mu, lv, a, n_samples=4000)
        assert (exact <= V.mmvm_kl_jensen_bound(mu, lv, a) + 0.25).all()
        # every single draw is <= log(L / (1 - alpha))
        draws = V.mmvm_kl_exact(mu, lv, a, eps=torch.randn(b, l_, 1, d))
        assert draws.max() <= math.log(l_ / (1 - a)) + 1e-4
    # separable narrow posteriors: the exact KL saturates at log L (alpha = 0), the bound does not
    far = torch.arange(l_, dtype=torch.float32)[None, :, None].expand(2, l_, d) * 50.0
    narrow = torch.full((2, l_, d), -6.0)
    assert torch.allclose(V.mmvm_kl_exact(far, narrow, 0.0, n_samples=16), torch.full((2, l_), math.log(l_)), atol=1e-3)
    assert V.mmvm_kl_jensen_bound(far, narrow, 0.0).min() > 100
    # identical, narrow and far from N(0, I): KL -> -log(1 - alpha) (MMVM "mixedpriorstdnorm")
    same = torch.full((2, l_, d), 20.0)
    a = 1.0 / 13
    assert torch.allclose(V.mmvm_kl_exact(same, narrow, a, n_samples=16), torch.full((2, l_), -math.log(1 - a)), atol=1e-4)


def test_responsibilities_and_active_units():
    far = torch.arange(12, dtype=torch.float32)[None, :, None].expand(3, 12, 4) * 50.0
    r = V.mixture_responsibilities(far, torch.full((3, 12, 4), -6.0))
    assert torch.allclose(r, torch.eye(12), atol=1e-4)
    r = V.mixture_responsibilities(torch.zeros(3, 12, 4), torch.zeros(3, 12, 4))
    assert torch.allclose(r, torch.full((12, 12), 1 / 12))
    mu = torch.zeros(50, 12, 4)
    mu[:, :, 0] = torch.randn(50, 12)
    assert torch.equal(V.active_units(mu), torch.ones(12))
    lv = torch.zeros(50, 12, 4)
    mi = V.information_proxy(mu, lv)  # one informative dim at SNR ~1: ~0.5 log 2 nats
    assert torch.allclose(mi, 0.5 * torch.log1p(mu[:, :, 0].var(0)))
    # rescaling a latent (mean and sd together) changes active units but not the proxy
    assert torch.allclose(V.information_proxy(10 * mu, lv + 2 * math.log(10)), mi, atol=1e-5)
    assert torch.equal(V.active_units(0.01 * mu), torch.zeros(12))


# ---------------------------------------------------------------------------
# Plugin: ELBO terms, optimisation, the two arms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [V.SharedPrivateMMVM, V.IndependentLeadVAE])
def test_step_terms_finite_and_backward(cls):
    torch.manual_seed(0)
    plugin, enc = _plugin(cls)
    x = _ecg(6)
    for progress in (0.0, 0.05, 0.3, 1.0):
        loss, comps = plugin.step(enc, x, 0.0, torch.Generator(), progress=progress)
        assert torch.isfinite(loss)
        for k in ("recon", "align", "mse_s", "mse_f", "kl_s", "kl_w", "au_s", "au_w", "mi_s", "mi_w", "valid_frac",
                  "alpha"):
            assert math.isfinite(comps[k]), (k, comps[k])
        assert comps["valid_frac"] == 1.0
    enc.zero_grad()
    plugin.zero_grad()
    loss.backward()
    grads = [p.grad for p in list(enc.parameters()) + list(plugin.parameters()) if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    # the auxiliary term reaches the encoder through the posterior pass
    assert plugin.posterior.fc1.weight.grad is not None
    plugin.after_optimizer_step(enc, step=0, progress=1.0)
    _, comps = plugin.step(enc, x, 0.0, torch.Generator(), progress=1.0)
    assert "gn_enc" in comps and "gn_aux" in comps


@pytest.mark.parametrize("cls", [V.SharedPrivateMMVM, V.IndependentLeadVAE])
def test_one_optimiser_step_lowers_the_loss_on_a_fixed_batch(cls):
    plugin, enc = _plugin(cls)
    x = _ecg(8, seed=3)
    params = list(enc.parameters()) + list(plugin.parameters())
    opt = torch.optim.SGD(params, lr=1e-3)

    def loss_at():
        torch.manual_seed(123)  # the same patch masks and reparameterisation noise every time
        return plugin.step(enc, x, 0.0, torch.Generator(), progress=0.6)[0]

    l0 = loss_at()
    opt.zero_grad()
    l0.backward()
    opt.step()
    with torch.no_grad():
        l1 = loss_at()
    assert float(l1) < float(l0)


def test_vshare_and_vind_differ_only_in_the_prior():
    torch.manual_seed(0)
    share, enc = _plugin(V.SharedPrivateMMVM)
    ind, _ = _plugin(V.IndependentLeadVAE)
    sd_s, sd_i = share.state_dict(), ind.state_dict()
    assert {k: v.shape for k, v in sd_s.items()} == {k: v.shape for k, v in sd_i.items()}  # same capacity
    ind.load_state_dict(sd_s)
    # give the posterior non-trivial outputs so the priors can differ
    with torch.no_grad():
        for p in (share, ind):
            torch.manual_seed(5)
            p.posterior.fc2.weight.normal_(0, 0.1)
            p.posterior.fc2.bias.normal_(0, 0.1)
    c = torch.randn(6, 12, TINY_ARCH["embed_dim"])
    beats, valid, _ = V.median_beats(_ecg(6))
    out = {}
    for name, p in (("share", share), ("ind", ind)):
        for progress in (0.0, 1.0):
            torch.manual_seed(7)
            out[name, progress] = p.aux_loss(c, beats, valid, progress)[1]
    for progress in (0.0, 1.0):  # same reconstructions, same private KL
        for k in ("mse_s", "mse_f", "kl_w", "au_s", "au_w", "mi_s", "mi_w"):
            assert torch.allclose(out["share", progress][k], out["ind", progress][k]), k
    # alpha = 1 at the start of the anneal: the mixture prior *is* N(0, I), identical KLs
    assert share.alpha(0.0) == 1.0 and ind.alpha(0.0) == 1.0
    assert torch.allclose(out["share", 0.0]["kl_s"], out["ind", 0.0]["kl_s"])
    # annealed: the priors now differ, and the exact mixture KL is bounded by log 12 per lead
    assert share.alpha(1.0) == 0.0
    assert not torch.allclose(out["share", 1.0]["kl_s"], out["ind", 1.0]["kl_s"])
    assert float(out["share", 1.0]["kl_s"]) <= math.log(12) + 1e-4
    with pytest.raises(TypeError):  # the control has no mixture settings
        _plugin(V.IndependentLeadVAE, alpha_final=0.0)


def test_alpha_schedule_and_warmup():
    share, _ = _plugin(V.SharedPrivateMMVM, alpha_final=1.0 / 13, alpha_anneal=0.5, kl_warmup=0.1)
    assert share.alpha(0.0) == 1.0 and share.alpha(0.25) == pytest.approx(1 - 0.5 * 12 / 13)
    assert share.alpha(0.5) == pytest.approx(1 / 13) and share.alpha(0.9) == pytest.approx(1 / 13)
    assert share.kl_warm(0.0) == 0.0 and share.kl_warm(0.05) == pytest.approx(0.5) and share.kl_warm(0.5) == 1.0
    with pytest.raises(ValueError):
        _plugin(V.SharedPrivateMMVM, alpha_final=1.0)


# ---------------------------------------------------------------------------
# Runner end to end, configs
# ---------------------------------------------------------------------------


def _cfg(tmp_path, plugin, **over):
    # sharp synthetic beats: data.synthetic_signals' wide, noisy bumps are (rightly) rejected by the detector
    signals = _ecg(60, seed=1).numpy().transpose(0, 2, 1)
    cache = D.write_signal_cache(tmp_path / "signals_250hz.f32", signals)
    base = dict(name="t_var", objective="plugin", plugin=plugin, plugin_kwargs=dict(SMALL), encoder_mode="per_lead",
                arch="tiny", init="scratch", beta=0.0, epochs=2, warmup_epochs=1, batch_size=8, max_steps=3,
                diag_batch=8, device="cpu", amp=False, cache_path=str(cache),
                metadata_path=str(tmp_path / "missing.parquet"), smoke_folds=True, outer_fold=0, seed=0)
    base.update(over)
    return P.PretrainConfig(**base)


@pytest.mark.parametrize("plugin", [VSHARE, VIND])
def test_end_to_end_tiny(tmp_path, plugin):
    cfg = _cfg(tmp_path, plugin)
    out = tmp_path / "run"
    summary = P.train(cfg, out)
    lines = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and all(math.isfinite(l["loss"]) and "kl_s" in l for l in lines)
    diag = json.loads((out / "diagnostics.json").read_text())
    for when in ("init", "final"):
        d = diag[when]["plugin"]
        assert d["valid_frac"] > 0.5 and "active_units_s_mean" in d["rho0"] and "mse_s_at_mean" in d["rho_post"]
    assert diag["final"]["plugin"]["optimizer_steps"] == 3
    aux = torch.load(out / "aux.pt", weights_only=False)
    assert "posterior.fc1.weight" in aux["plugin"]
    assert summary["plugin"] == plugin
    load_encoder(out / "encoder.pt")


def test_config_sha_differs_between_arms(tmp_path):
    a, b = _cfg(tmp_path, VSHARE), _cfg(tmp_path, VIND)
    assert P.config_sha(a) != P.config_sha(b)
    c = _cfg(tmp_path, VSHARE, plugin_kwargs={**SMALL, "lambda_lat": 0.5})
    assert P.config_sha(a) != P.config_sha(c)


def test_arm_configs_follow_d019_and_differ_only_in_the_prior():
    none = yaml.safe_load((REPO / "configs/objectives/none.yaml").read_text())
    arms = {n: yaml.safe_load((REPO / f"configs/s4x/{n}.yaml").read_text()) for n in ("vshare", "vind")}
    d019 = ("arch", "init", "mask_ratio", "epochs", "warmup_epochs", "batch_size", "base_lr", "weight_decay",
            "grad_clip", "amp", "diag_batch", "num_workers", "encoder_mode", "beta_schedule")
    for name, raw in arms.items():
        assert raw["name"] == name and raw["objective"] == "plugin" and raw["beta"] == 0.0
        assert {k: raw[k] for k in d019} == {k: none[k] for k in d019}
    assert arms["vshare"]["plugin"] == VSHARE and arms["vind"]["plugin"] == VIND
    kw_s, kw_i = arms["vshare"]["plugin_kwargs"], arms["vind"]["plugin_kwargs"]
    prior_only = {"alpha_final", "alpha_anneal", "kl_samples"}
    assert set(kw_s) - set(kw_i) == prior_only and set(kw_i) <= set(kw_s)
    assert {k: kw_s[k] for k in kw_i} == kw_i  # every shared setting is identical
    cfgs = {n: P.load_config(REPO / f"configs/s4x/{n}.yaml") for n in arms}
    assert P.config_sha(cfgs["vshare"]) != P.config_sha(cfgs["vind"])
    assert cfgs["vshare"].default_run_id() == "vshare_per_lead_b0_f0_s0"
    assert cfgs["vind"].default_run_id() == "vind_per_lead_b0_f0_s0"
