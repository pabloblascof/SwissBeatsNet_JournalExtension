"""S4X arms lejepa / sigreg (src/objectives/s4x_lejepa.py): LeJEPA with the 12 leads as views and its
SIGReg-only control (research note R1 design #2, DECISIONS.md D-033). CPU, tiny arch."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from src.objectives import data as D
from src.objectives import pretrain as P
from src.objectives import s4x_lejepa as L
from src.objectives.masking import anchor_masked_forward
from src.objectives.model import TINY_ARCH, build_encoder, load_encoder

REPO = Path(__file__).resolve().parents[1]
LJ = "src.objectives.s4x_lejepa:LeJEPALeads"
SR = "src.objectives.s4x_lejepa:SIGRegOnly"
ARMS = [(L.LeJEPALeads, LJ), (L.SIGRegOnly, SR)]
#: CPU-sized projector and sketch for the step tests (the arm configs use 2048 / 128 / 1024).
SMALL = dict(proj_hidden=64, proj_dim=16, n_slices=128)


def _cfg(**over):
    base = dict(name="t", objective="plugin", plugin=LJ, encoder_mode="per_lead", arch="tiny", init="scratch",
                beta=0.0, epochs=2, warmup_epochs=1, device="cpu", amp=False, seed=0)
    base.update(over)
    return P.PretrainConfig(**base)


def _batch(n=8, seed=3):
    return torch.from_numpy(D.synthetic_signals(n, seed=seed)).permute(0, 2, 1).contiguous()


def _encoder(seed=0):
    return build_encoder("per_lead", "scratch", arch=TINY_ARCH, seed=seed)


def _plugin(cls, encoder, **kw):
    return cls(_cfg(), TINY_ARCH, encoder, **{**SMALL, **kw})


def _step(plugin, encoder, x, mask_seed=7, gen_seed=0):
    torch.manual_seed(mask_seed)  # ST_MEM draws its patch masks from the global RNG
    return plugin.step(encoder, x, 0.0, torch.Generator().manual_seed(gen_seed))


# --------------------------------------------------------------------------- SIGReg itself


def test_epps_pulley_is_the_symmetric_trapezoid_of_the_empirical_cf():
    """The half-grid, doubled-weight form equals N * int_{-3}^{3} |phi_hat - phi|^2 phi dt computed
    independently from the complex empirical characteristic function."""
    sig = L.SlicedEppsPulley(n_slices=64, knots=17, t_max=3.0)
    x = torch.randn(3, 200, 10, generator=torch.Generator().manual_seed(0)) * 1.3 + 0.2
    a = sig.directions(10, torch.Generator().manual_seed(1))
    assert a.shape == (10, 64) and torch.allclose(a.norm(dim=0), torch.ones(64), atol=1e-6)
    got = sig.statistic(x, a)
    t = torch.linspace(-3.0, 3.0, 33, dtype=torch.float64)
    u = x.double() @ a.double()  # [3, N, S]
    ecf = torch.exp(1j * u.unsqueeze(-1) * t).mean(-3)  # [3, S, T]
    phi = torch.exp(-t.square() / 2)
    want = torch.trapezoid((ecf - phi).abs().square() * phi, t, dim=-1) * x.shape[-2]
    assert got.shape == (3, 64)
    assert torch.allclose(got.double(), want, rtol=1e-4, atol=1e-5)
    assert torch.isclose(sig(x, a), got.mean())


def test_matches_the_lejepa_reference_implementation():
    """Equality with github.com/rbalestr-lab/lejepa when importable (its first call seeds the
    directions with global_step 0, i.e. a generator seeded 0)."""
    lejepa = pytest.importorskip("lejepa")
    x = torch.randn(256, 32, generator=torch.Generator().manual_seed(5)) * 0.7 + 0.1
    ref = lejepa.multivariate.SlicingUnivariateTest(
        univariate_test=lejepa.univariate.EppsPulley(t_max=3, n_points=17), num_slices=1024)
    want = ref(x)
    sig = L.SlicedEppsPulley(1024, 17, 3.0)
    got = sig(x, sig.directions(32, torch.Generator().manual_seed(0)))
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-6)
    # per-lead placement = the reference applied to [L, N, K] (leads as leading batch dims)
    xs = torch.randn(4, 128, 32, generator=torch.Generator().manual_seed(6))
    ref2 = lejepa.multivariate.SlicingUnivariateTest(
        univariate_test=lejepa.univariate.EppsPulley(t_max=3, n_points=17), num_slices=1024)
    got2 = L.per_lead_sigreg(sig, xs.transpose(0, 1), sig.directions(32, torch.Generator().manual_seed(0)))
    assert torch.allclose(got2, ref2(xs), rtol=1e-5, atol=1e-6)


def test_sigreg_sits_at_its_bias_for_gaussians_and_penalises_every_pathology():
    """~0 means its finite-sample bias (~1.06, independent of N; the statistic is N-scaled). It must
    penalise the common-mode offset (the anchor's D-034 pathology: ||mu||^2 / E||z - mu||^2 = 7.1 for the
    CLS), wrong scale, anisotropy (the anchor CLS's ~1200x per-dimension spread), dimensional collapse
    and full collapse; it must not penalise a rotation (isotropy)."""
    sig = L.SlicedEppsPulley(n_slices=256, knots=17, t_max=3.0)
    bias = sig.expected_at_gaussian()
    assert 1.0 < bias < 1.1
    n, leads, k = 500, 4, 32
    g = torch.Generator().manual_seed(0)
    a = sig.directions(k, torch.Generator().manual_seed(1))
    z = torch.randn(n, leads, k, generator=g)
    gauss = float(L.per_lead_sigreg(sig, z, a))
    assert abs(gauss - bias) < 0.3
    q, _ = torch.linalg.qr(torch.randn(k, k, generator=g))
    assert abs(float(L.per_lead_sigreg(sig, z @ q, a)) - bias) < 0.3
    direction = torch.randn(k, generator=g)
    direction = direction / direction.norm()
    spread = torch.logspace(0, math.log10(1200.0), k)
    spread = spread * math.sqrt(k / float(spread.square().sum()))  # same total variance as z
    u = torch.randn(k, generator=g)
    u = u / u.norm()
    pathologies = {
        "offset_like_anchor_cls": z + direction * math.sqrt(7.1 * k),
        "offset_one_per_dim": z + 1.0,
        "scale_x0.1": 0.1 * z,
        "scale_x10": 10.0 * z,
        "anisotropic_1200x": z * spread,
        "rank_one": torch.randn(n, leads, 1, generator=g) * u * math.sqrt(k),
        "point": torch.zeros_like(z),
    }
    for name, zz in pathologies.items():
        val = float(L.per_lead_sigreg(sig, zz, a))
        # anisotropy at a fixed trace is the mildest (~12x at N = 1000, K = 128); the rest are O(N)
        assert val > (3 if name == "anisotropic_1200x" else 50) * bias, (name, val)
    # a small offset (anisotropy 0.25) still costs far more than the Gaussian's sampling noise
    assert float(L.per_lead_sigreg(sig, z + direction * math.sqrt(0.25 * k), a)) > 10 * bias


def test_per_lead_sigreg_does_not_see_lead_invariance_but_lead_centred_does():
    """R1 section 3.1: SIGReg constrains each lead's distribution across records, so 12 identical
    leads pass per-lead SIGReg; the lead-centred variant gives the residual its own budget."""
    sig = L.SlicedEppsPulley(n_slices=256)
    bias = sig.expected_at_gaussian()
    g = torch.Generator().manual_seed(2)
    n, k = 400, 16
    a = sig.directions(k, torch.Generator().manual_seed(3))
    same = torch.randn(n, 1, k, generator=g).expand(-1, 12, -1)
    assert abs(float(L.per_lead_sigreg(sig, same, a)) - bias) < 0.3
    total, common, resid = L.lead_centred_sigreg(sig, same, a, 1.0)
    assert abs(float(common) - bias) < 0.3 and float(resid) > 50 * bias
    # i.i.d. N(0, I) leads are NOT its optimum: the lead mean has variance 1/12, not 1
    total, common, resid = L.lead_centred_sigreg(sig, torch.randn(n, 12, k, generator=g), a, 1.0)
    assert float(common) > 50 * bias
    # its optimum: record part N(0, I), lead residual N(0, I) after the sqrt(12/11) rescale. The residual
    # sits below the i.i.d. bias because a record's 12 residuals sum to zero (negatively correlated rows).
    eps = torch.randn(n, 12, k, generator=g)
    lc_opt = torch.randn(n, 1, k, generator=g) + (eps - eps.mean(1, keepdim=True))
    total, common, resid = L.lead_centred_sigreg(sig, lc_opt, a, 0.5)
    assert abs(float(common) - bias) < 0.3 and 0.2 < float(resid) < bias + 0.3
    assert torch.isclose(total, common + 0.5 * resid)


def test_lead_centred_decomposition_is_exact_and_prediction_is_the_pairwise_mse():
    p = torch.randn(5, 12, 7, generator=torch.Generator().manual_seed(4))
    m, r = L.lead_centred_parts(p)
    assert torch.allclose(m.unsqueeze(1) + math.sqrt(11 / 12) * r, p, atol=1e-6)
    assert torch.allclose(r.sum(1), torch.zeros(5, 7), atol=1e-5)
    pred = L.lead_centre_prediction(p)
    pairwise = (p.unsqueeze(1) - p.unsqueeze(2)).square().sum(-1).mean(dim=(1, 2)).mean() / 2
    assert torch.isclose(pred * p.shape[-1], pairwise, rtol=1e-5)
    assert float(L.lead_centre_prediction(p[:, :1].expand(-1, 12, -1))) < 1e-12  # identical leads: no error


def test_projector_is_lejepas_three_layer_bn_mlp():
    tv = pytest.importorskip("torchvision")
    proj = L.LeJEPAProjector(32, 64, 16)
    kinds = [type(m) for m in proj.net]
    assert kinds == [nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear]
    ref = tv.ops.MLP(32, [64, 64, 16], norm_layer=nn.BatchNorm1d)  # LeJEPA MINIMAL.md's projector
    index = {0: 0, 1: 1, 3: 4, 4: 5, 6: 8}  # ours -> torchvision (which interleaves no-op dropouts)
    sd = {f"{index[int(k.split('.')[1])]}.{k.split('.', 2)[2]}": v for k, v in proj.state_dict().items()}
    ref.load_state_dict(sd, strict=True)
    z = torch.randn(6, 12, 32, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(proj(z), ref(z.reshape(72, 32)).reshape(6, 12, 16), atol=1e-6)


# --------------------------------------------------------------------------- the plugins


@pytest.mark.parametrize("cls,spec", ARMS)
def test_losses_finite_weighted_as_declared_and_reach_encoder_and_projector(cls, spec):
    enc = _encoder()
    plug = _plugin(cls, enc)
    x = _batch()
    loss, comps = _step(plug, enc, x)
    assert torch.isfinite(loss)
    assert all(math.isfinite(v) for v in comps.values())
    assert {"recon", "align", "pred", "sigreg", "proj_std", "proj_offset_rms"} <= set(comps)
    lam, beta = plug.lam, plug.beta
    want = beta * ((1 - lam) * comps["pred"] + lam * comps["sigreg"]) if cls.PREDICTION else beta * lam * comps["sigreg"]
    assert comps["align"] == pytest.approx(want, rel=1e-5)
    assert float(loss) == pytest.approx(comps["recon"] + comps["align"], rel=1e-5)
    # the plugin's own term (not only the MAE) sends gradient into the encoder and the projector
    torch.manual_seed(7)
    out = anchor_masked_forward(enc, x, plug.mask_ratio)
    _, pred, reg, _ = plug.terms(plug.features(out["tokens"]), torch.Generator().manual_seed(0))
    term = plug.weighted(pred, reg)
    grads = torch.autograd.grad(term, [enc.encoder.sep_embedding, plug.projector.net[0].weight])
    assert all(float(g.abs().sum()) > 0 for g in grads)
    assert pred.requires_grad is cls.PREDICTION  # sigreg logs the prediction term but does not train on it


def test_sigreg_only_is_lejepa_without_the_prediction_term():
    enc = _encoder()
    lj, sr = _plugin(L.LeJEPALeads, enc), _plugin(L.SIGRegOnly, enc)
    sr.load_state_dict(lj.state_dict())
    x = _batch()
    _, c_lj = _step(lj, enc, x)
    _, c_sr = _step(sr, enc, x)
    for key in ("recon", "pred", "sigreg"):
        assert c_lj[key] == pytest.approx(c_sr[key], rel=1e-6)
    assert c_lj["align"] - c_sr["align"] == pytest.approx(
        lj.beta * ((1 - lj.lam) * c_lj["pred"] + lj.lam * c_lj["sigreg"]) - sr.beta * sr.lam * c_sr["sigreg"], rel=1e-5)


@pytest.mark.parametrize("cls,spec", ARMS)
def test_one_optimiser_step_lowers_the_total_on_a_fixed_batch(cls, spec):
    enc = _encoder()
    plug = _plugin(cls, enc)
    x = _batch()
    opt = torch.optim.SGD(list(enc.parameters()) + list(plug.parameters()), lr=1e-3)
    loss0, _ = _step(plug, enc, x)
    opt.zero_grad()
    loss0.backward()
    opt.step()
    loss1, _ = _step(plug, enc, x)  # same patch masks, same SIGReg directions
    assert float(loss1) < float(loss0)


def test_lead_centred_placement_runs_and_logs_its_parts():
    enc = _encoder()
    plug = _plugin(L.LeJEPALeads, enc, placement="lead_centred", lambda_r=1.0)
    loss, comps = _step(plug, enc, _batch())
    assert torch.isfinite(loss)
    assert comps["sigreg"] == pytest.approx(comps["sigreg_common"] + comps["sigreg_resid"], rel=1e-5)


@pytest.mark.parametrize("cls,spec", ARMS)
def test_projector_and_sigreg_run_in_float32_under_bf16_autocast(cls, spec):
    enc = _encoder()
    plug = _plugin(cls, enc)
    seen: dict[str, torch.dtype] = {}
    h1 = plug.projector.net[0].register_forward_hook(lambda m, i, o: seen.__setitem__("projector", o.dtype))
    h2 = enc.to_decoder_embedding.register_forward_hook(lambda m, i, o: seen.__setitem__("mae", o.dtype))
    try:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss, comps = _step(plug, enc, _batch())
    finally:
        h1.remove()
        h2.remove()
    assert seen == {"mae": torch.bfloat16, "projector": torch.float32}  # autocast was on for the MAE only
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


def test_deterministic_given_the_seeds_and_directions_redrawn_by_the_generator():
    enc = _encoder()
    plug = _plugin(L.LeJEPALeads, enc)
    x = _batch()
    _, a = _step(plug, enc, x, gen_seed=0)
    _, b = _step(plug, enc, x, gen_seed=0)
    _, c = _step(plug, enc, x, gen_seed=1)
    assert a == b
    assert a["recon"] == c["recon"] and a["sigreg"] != c["sigreg"]


@pytest.mark.parametrize("cls,spec", ARMS)
def test_end_to_end_through_the_runner(tmp_path, cls, spec):
    cache = D.write_signal_cache(tmp_path / "signals_250hz.f32", D.synthetic_signals(60, seed=1))
    cfg = P.PretrainConfig(
        name="t_lejepa", objective="plugin", plugin=spec, plugin_kwargs=dict(SMALL), encoder_mode="per_lead",
        arch="tiny", init="scratch", beta=0.0, epochs=2, warmup_epochs=1, batch_size=8, max_steps=3,
        diag_batch=8, device="cpu", amp=False, cache_path=str(cache),
        metadata_path=str(tmp_path / "missing.parquet"), smoke_folds=True, outer_fold=0, seed=0)
    out = tmp_path / "run"
    summary = P.train(cfg, out)
    assert summary["plugin"] == spec
    lines = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert len(lines) == 3
    for rec in lines:
        assert all(math.isfinite(rec[k]) for k in ("loss", "recon", "align", "pred", "sigreg"))
        assert rec["loss"] == pytest.approx(rec["recon"] + rec["align"], rel=1e-5)
    diag = json.loads((out / "diagnostics.json").read_text())
    for stage in ("init", "final"):
        d = diag[stage]["plugin"]
        assert d["hparams"]["prediction_in_loss"] is cls.PREDICTION
        for view in ("full", "masked"):
            assert all(math.isfinite(v) for v in d[view].values())
        assert math.isfinite(d["cls_full_sigreg_per_lead_standardised"])
    aux = torch.load(out / "aux.pt", weights_only=False)
    assert any(k.startswith("projector.") for k in aux["plugin"])
    assert not any(k.startswith("sigreg.") for k in aux["plugin"])  # constants, not state
    load_encoder(out / "encoder.pt")


# --------------------------------------------------------------------------- configs and guards


def test_arm_configs_are_d019_with_identical_kwargs_and_distinct_shas():
    none = yaml.safe_load((REPO / "configs" / "objectives" / "none.yaml").read_text())
    cfgs = {name: P.load_config(REPO / "configs" / "s4x" / f"{name}.yaml") for name in ("lejepa", "sigreg")}
    for (name, cfg), spec in zip(cfgs.items(), (LJ, SR)):
        assert cfg.name == name and cfg.objective == "plugin" and cfg.plugin == spec
        for key, value in none.items():  # the D-019 recipe, field for field
            if key not in ("name", "objective"):
                assert getattr(cfg, key) == value, (name, key)
        assert cfg.default_run_id() == f"{name}_per_lead_b0_f0_s0"
        assert "plugin_kwargs" in cfg.scientific()
    lj, sr = cfgs["lejepa"], cfgs["sigreg"]
    assert lj.plugin_kwargs == sr.plugin_kwargs  # the control differs only in the class
    kw = lj.plugin_kwargs
    assert (kw["beta"], kw["lam"], kw["placement"], kw["token"], kw["n_slices"], kw["knots"], kw["t_max"],
            kw["proj_dim"], kw["proj_hidden"]) == (1.0, 0.05, "per_lead", "masked_sep", 1024, 17, 3.0, 128, 2048)
    # every weight the class reads is spelled out, so no default can drift outside config_sha
    params = set(inspect.signature(L.LeJEPALeads.__init__).parameters) - {"self", "cfg", "arch", "encoder"}
    assert set(kw) == params - {"lambda_r"}  # lambda_r is refused with per_lead
    assert P.config_sha(lj) != P.config_sha(sr)
    changed = copy.deepcopy(lj)
    changed.plugin_kwargs["lam"] = 0.1
    assert P.config_sha(changed) != P.config_sha(lj)
    for cfg in cfgs.values():  # the kwargs construct (tiny encoder, the arms' projector and sketch)
        tiny = dataclasses.replace(cfg, arch="tiny", init="scratch", device="cpu")
        aux = P.build_aux(tiny, TINY_ARCH, _encoder())
        assert isinstance(aux["plugin"], L.LeJEPALeads) and aux["plugin"].sigreg.n_slices == 1024


def test_bad_settings_are_refused():
    enc = _encoder()
    with pytest.raises(TypeError):
        L.LeJEPALeads(_cfg(), TINY_ARCH, enc, nonsense=1)
    with pytest.raises(ValueError):
        L.LeJEPALeads(_cfg(beta=0.25), TINY_ARCH, enc)  # weights belong in plugin_kwargs
    for bad in (dict(placement="pooled"), dict(lam=1.5), dict(beta=-1.0), dict(token="cls_full"),
                dict(knots=16), dict(n_slices=0), dict(t_max=0.0), dict(lambda_r=1.0),
                dict(placement="lead_centred")):
        with pytest.raises(ValueError):
            L.LeJEPALeads(_cfg(), TINY_ARCH, enc, **bad)
