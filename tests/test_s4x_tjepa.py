"""S4X arm ``tjepa`` (src/objectives/s4x_tjepa.py; R1 design #1, D-033). CPU, tiny ST_MEM.

The load-bearing tests:

* ``test_teacher_gets_no_gradient_and_moves_only_by_ema``: the teacher must
  be a target, never a trained network. The runner hands every aux parameter
  to AdamW, the teacher's included.
* ``test_predictor_is_st_mem_decoder``: with ST-MEM's decoder weights, the
  predictor reproduces ``ST_MEM.forward_decoder`` exactly (mask tokens,
  unshuffle, positions).
* ``test_predictor_has_no_cross_lead_attention``: the latent target is
  within-lead.
* ``test_sigreg_*``: about 1 (i.e. ~0 per sample) for N(0, I), O(N) for
  collapsed, offset or rescaled embeddings; the lead-centred split sees
  lead collapse and record collapse separately.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from src.objectives import data as D
from src.objectives import pretrain as P
from src.objectives import s4x_tjepa as T
from src.objectives.model import (
    TINY_ARCH,
    build_encoder,
    decode_per_lead_tokens,
    encode_per_lead_tokens,
    load_encoder,
)

torch.set_num_threads(2)
REPO = Path(__file__).resolve().parents[1]
SPEC = "src.objectives.s4x_tjepa:TJEPA"
YAML = REPO / "configs" / "s4x" / "tjepa.yaml"
NONE_YAML = REPO / "configs" / "objectives" / "none.yaml"
#: Small plugin sizes for CPU tests (the arm's own sizes are in the YAML).
KW = dict(beta_T=0.6, sigreg_lambda=1e-3, pred_dim=16, pred_depth=1, pred_heads=2, proj_hidden=32, proj_dim=8,
          sigreg_slices=64)


class _Cfg:
    mask_ratio = 0.9


def tiny(seed: int = 0):
    return build_encoder("per_lead", "scratch", arch=TINY_ARCH, seed=seed)


def plugin(enc, **over):
    return T.TJEPA(_Cfg(), TINY_ARCH, enc, **{**KW, **over})


@pytest.fixture
def x():
    return torch.randn(4, 12, 2250, generator=torch.Generator().manual_seed(0))


def loss_at(pl, enc, x, seed=0):
    """The plugin loss with the patch mask and the SIGReg slices pinned."""
    torch.manual_seed(seed)
    return pl.step(enc, x, 0.0, torch.Generator().manual_seed(seed))


# --------------------------------------------------------------------------
# SIGReg
# --------------------------------------------------------------------------


def _ep_dense(u: np.ndarray, t_max: float = 3.0, n: int = 20001) -> float:
    """Independent Epps-Pulley reference: dense trapezoid over [-t_max, t_max]."""
    t = np.linspace(-t_max, t_max, n)
    ecf = np.exp(1j * np.outer(t, u)).mean(1)
    integrand = np.abs(ecf - np.exp(-t**2 / 2)) ** 2 * np.exp(-t**2 / 2)
    return float(len(u) * np.trapezoid(integrand, t))


def test_epps_pulley_matches_dense_integral():
    rng = np.random.default_rng(0)
    cols = [rng.normal(size=300), rng.uniform(-2, 2, size=300), rng.normal(0.5, 1.5, size=300)]
    u = torch.tensor(np.stack(cols, 1), dtype=torch.float32)
    ref = np.array([_ep_dense(c) for c in cols])
    fine = T.epps_pulley(u, knots=2001).numpy()  # the formula, discretisation removed
    np.testing.assert_allclose(fine, ref, rtol=2e-3)
    coarse = T.epps_pulley(u).numpy()  # LeJEPA's 17 knots
    np.testing.assert_allclose(coarse, ref, rtol=0.05)


def test_sigreg_near_zero_for_gaussian_large_for_collapsed():
    g = torch.Generator().manual_seed(0)
    n, k = 1024, 32
    gauss = torch.randn(n, k, generator=g)
    s = float(T.sigreg(gauss, torch.Generator().manual_seed(1), n_slices=256))
    # E[SIGReg] under N(0, I) is the O(1) bias sqrt(2pi) - sqrt(2pi/3) = 1.06, i.e. ~0 per sample
    assert 0.5 < s < 1.8 and s / n < 2e-3
    bad = {
        "constant": torch.ones(n, k) * 0.3,
        "rank1": torch.randn(n, 1, generator=g) * torch.randn(1, k, generator=g) / math.sqrt(k),
        "offset": gauss + 3.0,
        "shrunk": 0.1 * gauss,
    }
    for name, z in bad.items():
        v = float(T.sigreg(z, torch.Generator().manual_seed(1), n_slices=256))
        assert v > 50 * s, (name, v, s)


def test_sigreg_is_float32_under_bf16_autocast_and_deterministic():
    z = torch.randn(64, 12, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        a = T.lc_sigreg(z.bfloat16(), torch.Generator().manual_seed(3), n_slices=32)[0]
    b = T.lc_sigreg(z.bfloat16().float(), torch.Generator().manual_seed(3), n_slices=32)[0]
    assert a.dtype == torch.float32 and torch.equal(a, b)


def test_lc_sigreg_separates_record_and_lead_collapse():
    g = torch.Generator().manual_seed(0)
    b, n_leads, k = 400, 12, 16
    m = torch.randn(b, 1, k, generator=g)
    e = torch.randn(b, n_leads, k, generator=g)
    resid = e - e.mean(1, keepdim=True)  # sqrt(12/11) * resid ~ N(0, I) marginally
    kw = dict(n_slices=128)

    def lc(p):
        return [float(v) for v in T.lc_sigreg(p, torch.Generator().manual_seed(5), 1.0, **kw)]

    tot, s_m, s_r = lc(m + resid)  # unit record-level and unit lead-specific parts
    assert s_m < 1.8 and s_r < 1.8 and abs(tot - (s_m + s_r)) < 1e-4
    _, s_m, s_r = lc(m.expand(b, n_leads, k).clone())  # every lead of a record identical
    assert s_m < 1.8 and s_r > 50
    _, s_m, s_r = lc(0.5 + resid)  # every record identical up to lead residuals
    assert s_m > 50 and s_r < 1.8
    # the r term is centred on each record's lead mean, not on a pooled mean
    tot_a, _, s_r_a = lc(m + resid)
    _, _, s_r_b = lc(m + resid + 5.0)
    assert abs(s_r_a - s_r_b) < 1e-3


# --------------------------------------------------------------------------
# Predictor
# --------------------------------------------------------------------------


def test_predictor_is_st_mem_decoder(x):
    enc = tiny()
    torch.manual_seed(1)
    e = encode_per_lead_tokens(enc, x, 0.9)
    ref = decode_per_lead_tokens(enc, e)  # [B, 12, 45, 50]
    a = TINY_ARCH
    pred = T.LatentPredictor(a["embed_dim"], 45, dim=a["decoder_embed_dim"], depth=a["decoder_depth"],
                             heads=a["decoder_num_heads"], mlp_ratio=a["mlp_ratio"], out_dim=a["patch_size"])
    assert torch.allclose(pred.pos_embed, enc.decoder_pos_embed)  # same fixed sin-cos table
    pred.embed.load_state_dict(enc.to_decoder_embedding.state_dict())
    pred.mask_token.data.copy_(enc.mask_embedding.data)
    for pb, eb in zip(pred.blocks, enc.decoder_blocks, strict=True):
        pb.load_state_dict(eb.state_dict())
    pred.norm.load_state_dict(enc.decoder_norm.state_dict())
    pred.head.load_state_dict(enc.decoder_head.state_dict())
    with torch.no_grad():
        out = pred(e.tokens, e.ids_restore)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-5)


def test_predictor_has_no_cross_lead_attention(x):
    enc = tiny()
    torch.manual_seed(2)
    e = encode_per_lead_tokens(enc, x, 0.9)
    pred = T.LatentPredictor(TINY_ARCH["embed_dim"], 45, dim=16, depth=2, heads=2, mlp_ratio=2)
    nn.init.normal_(pred.head.weight, std=0.1)  # the zero-initialised head would hide everything
    with torch.no_grad():
        a = pred(e.tokens, e.ids_restore)
        tok = e.tokens.clone()
        tok[:, 3] = tok[:, 3] + torch.randn_like(tok[:, 3])
        b = pred(tok, e.ids_restore)
    others = [i for i in range(12) if i != 3]
    assert a.shape == (4, 12, 45, TINY_ARCH["embed_dim"])
    assert torch.equal(a[:, others], b[:, others])
    assert not torch.allclose(a[:, 3], b[:, 3])


# --------------------------------------------------------------------------
# The plugin's loss
# --------------------------------------------------------------------------


def test_loss_finite_components_and_zero_init_heads(x):
    enc = tiny()
    pl = plugin(enc)
    loss, comps = loss_at(pl, enc, x)
    assert loss.dim() == 0 and torch.isfinite(loss)
    for key in ("recon", "latent_T", "latent_G", "sigreg", "sigreg_m", "sigreg_r", "latent_T_cos", "align", "tau"):
        assert key in comps and math.isfinite(comps[key]), key
    # zero-initialised output layers: the LN targets have unit mean square
    assert abs(comps["latent_T"] - 1.0) < 1e-3 and abs(comps["latent_G"] - 1.0) < 1e-3
    expect = KW["beta_T"] * comps["latent_T"] + 0.1 * comps["latent_G"] + KW["sigreg_lambda"] * comps["sigreg"]
    assert comps["align"] == pytest.approx(expect, rel=1e-5)
    assert float(loss) == pytest.approx(comps["recon"] + comps["align"], rel=1e-5)
    assert comps["sigreg"] == pytest.approx(comps["sigreg_m"] + comps["sigreg_r"], rel=1e-5)
    assert comps["tau"] == pytest.approx(0.999)


def test_step_under_bf16_autocast(x):
    enc = tiny()
    pl = plugin(enc)
    torch.manual_seed(0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, comps = pl.step(enc, x, 0.0, torch.Generator().manual_seed(0), progress=0.3)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in pl.teacher.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters())
    assert pl.projector[0].weight.grad is not None and pl.qhead.weight.grad is not None


def test_one_optimiser_step_lowers_the_loss_on_a_fixed_batch(x):
    enc = tiny()
    pl = plugin(enc).train()
    params = list(enc.parameters()) + list(pl.parameters())  # the runner's construction
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.05)
    l0, c0 = loss_at(pl, enc, x)
    opt.zero_grad(set_to_none=True)
    l0.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    with torch.no_grad():
        l1, c1 = loss_at(pl, enc, x)
    assert float(l1) < float(l0), (c0, c1)
    assert c1["latent_T"] < c0["latent_T"] and c1["latent_G"] < c0["latent_G"]


def test_teacher_gets_no_gradient_and_moves_only_by_ema(x):
    enc = tiny()
    pl = plugin(enc).train()
    assert not pl.teacher.training
    assert all(not p.requires_grad for p in pl.teacher.parameters())
    assert not hasattr(pl.teacher, "decoder_blocks")  # decoder dropped
    params = list(enc.parameters()) + list(pl.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    before = {k: v.clone() for k, v in pl.teacher.state_dict().items()}
    loss, _ = loss_at(pl, enc, x)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    assert all(p.grad is None for p in pl.teacher.parameters())
    opt.step()
    for k, v in pl.teacher.state_dict().items():
        assert torch.equal(v, before[k]), f"optimiser moved teacher {k}"
    student = dict(enc.named_parameters())
    assert any(not torch.equal(student[k], before[k]) for k in student if k in before)
    pl.after_optimizer_step(enc, step=0, progress=0.0)
    tau = 0.999
    for k, p in pl.teacher.named_parameters():
        assert torch.allclose(p, tau * before[k] + (1 - tau) * student[k].detach(), atol=1e-7), k
    assert int(pl.ema_updates) == 1 and float(pl.tau_last) == pytest.approx(tau)
    pl.after_optimizer_step(enc, step=1, progress=1.0)  # tau = 1: no move
    snap = {k: v.clone() for k, v in pl.teacher.state_dict().items()}
    enc.encoder.norm.weight.data.add_(1.0)
    pl.after_optimizer_step(enc, step=2, progress=1.0)
    assert all(torch.equal(v, snap[k]) for k, v in pl.teacher.state_dict().items())


def test_teacher_starts_as_the_encoder_and_sees_the_full_view(x):
    enc = tiny()
    pl = plugin(enc)
    for k, v in pl.teacher.state_dict().items():
        assert torch.equal(v, enc.state_dict()[k])
    with torch.no_grad():
        full = encode_per_lead_tokens(pl.teacher, x, 0.0).tokens
    assert full.shape == (4, 12, 47, TINY_ARCH["embed_dim"])


def test_tau_schedule():
    pl = plugin(tiny())
    assert pl.tau_at(0.0) == pytest.approx(0.999) and pl.tau_at(1.0) == 1.0
    assert pl.tau_at(0.5) == pytest.approx(0.9995)
    taus = [pl.tau_at(p) for p in np.linspace(0, 1, 101)]
    assert all(b >= a for a, b in zip(taus, taus[1:]))
    lin = plugin(tiny(), ema_schedule="linear")
    assert lin.tau_at(0.25) == pytest.approx(0.99925)


def test_state_dict_for_save_excludes_teacher():
    pl = plugin(tiny())
    sd = pl.state_dict_for_save()
    assert sd and not any(k.startswith("teacher.") for k in sd)
    assert any(k.startswith("predictor.") for k in sd) and "qhead.weight" in sd
    assert any(k.startswith("projector.") for k in sd) and "ema_updates" in sd
    assert any(k.startswith("teacher.") for k in pl.state_dict())


def test_constructor_validation():
    enc = tiny()
    with pytest.raises(TypeError):  # the calibrated weights must be stated
        T.TJEPA(_Cfg(), TINY_ARCH, enc, sigreg_lambda=1e-3)
    with pytest.raises(TypeError):
        T.TJEPA(_Cfg(), TINY_ARCH, enc, **KW, nonsense=1)
    for bad in (dict(beta_T=-1.0), dict(ema_start=1.1), dict(ema_start=0.9995, ema_end=0.999),
                dict(ema_schedule="step"), dict(sigreg_knots=1)):
        with pytest.raises(ValueError):
            plugin(enc, **bad)
    with pytest.raises(ValueError):
        plugin(build_encoder("joint", "scratch", arch=TINY_ARCH, seed=0))


def test_diagnostics_are_json_and_leave_training_untouched(x):
    enc = tiny()
    pl = plugin(enc).train()
    torch.manual_seed(7)
    expect = torch.rand(3)
    torch.manual_seed(7)
    d0 = pl.diagnostics(enc, x)
    assert torch.equal(torch.rand(3), expect)  # the global RNG stream is untouched
    bn = pl.projector[1]
    n_tracked = int(bn.num_batches_tracked)
    d1 = pl.diagnostics(enc, x)
    assert int(bn.num_batches_tracked) == n_tracked  # BN running stats untouched
    json.dumps(d0)
    json.dumps(d1)
    assert d0["diag_batch"] == d1["diag_batch"]  # fixed mask and slices: comparable init vs final
    assert d0["fullview_sep_cos_student_teacher"] == pytest.approx(1.0, abs=1e-5)
    assert d0["teacher_student_param_rel_dist"] == 0.0
    assert "drift_from_init" not in d0 and d1["drift_from_init"]["student_sep_cos_to_init"] == pytest.approx(1.0)
    assert enc.training


# --------------------------------------------------------------------------
# Through the runner, and the config
# --------------------------------------------------------------------------


def _cfg(tmp_path, **over):
    cache = D.write_signal_cache(tmp_path / "signals_250hz.f32", D.synthetic_signals(60, seed=1))
    base = dict(name="t_tjepa", objective="plugin", plugin=SPEC, plugin_kwargs=dict(KW), encoder_mode="per_lead",
                arch="tiny", init="scratch", beta=0.0, epochs=2, warmup_epochs=1, batch_size=8, max_steps=3,
                diag_batch=8, device="cpu", amp=False, cache_path=str(cache),
                metadata_path=str(tmp_path / "missing.parquet"), smoke_folds=True, outer_fold=0, seed=0)
    base.update(over)
    return P.PretrainConfig(**base)


def test_end_to_end_through_pretrain_train(tmp_path):
    cfg = _cfg(tmp_path)
    out = tmp_path / "run"
    summary = P.train(cfg, out)
    lines = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines()]
    assert len(lines) == 3
    for rec in lines:
        for key in ("loss", "recon", "latent_T", "latent_G", "sigreg", "sigreg_m", "sigreg_r", "align", "tau"):
            assert math.isfinite(rec[key]), (key, rec)
    diag = json.loads((out / "diagnostics.json").read_text())
    assert diag["init"]["plugin"]["ema_updates"] == 0
    assert diag["final"]["plugin"]["ema_updates"] == 3
    assert "drift_from_init" in diag["final"]["plugin"]
    aux = torch.load(out / "aux.pt", weights_only=False)
    keys = list(aux["plugin"])
    assert not any(k.startswith("teacher.") for k in keys)
    assert any(k.startswith("predictor.") for k in keys) and int(aux["plugin"]["ema_updates"]) == 3
    assert summary["plugin"] == SPEC and summary["smoke"]
    enc = load_encoder(out / "encoder.pt")  # the student, in the format features.py reads
    assert enc.num_leads == 1


def test_config_sha_changes_with_plugin_kwargs(tmp_path):
    a = _cfg(tmp_path)
    b = _cfg(tmp_path, plugin_kwargs={**KW, "beta_T": 0.7})
    c = _cfg(tmp_path, plugin_kwargs={**KW, "sigreg_lambda": 2e-3})
    same = _cfg(tmp_path, plugin_kwargs=dict(reversed(list(KW.items()))))  # key order does not matter
    shas = {P.config_sha(v) for v in (a, b, c)}
    assert len(shas) == 3
    assert P.config_sha(same) == P.config_sha(a)


def test_arm_yaml_is_the_d019_protocol():
    cfg = P.load_config(YAML)  # validates, and imports the plugin class
    raw = yaml.safe_load(YAML.read_text())
    ref = yaml.safe_load(NONE_YAML.read_text())
    for key in ("arch", "init", "mask_ratio", "epochs", "warmup_epochs", "batch_size", "base_lr", "weight_decay",
                "grad_clip", "amp", "diag_batch", "num_workers", "device", "encoder_mode", "beta",
                "beta_schedule"):
        assert raw[key] == ref[key], key
    assert cfg.name == "tjepa" and cfg.objective == "plugin" and cfg.plugin == SPEC and cfg.beta == 0.0
    kw = cfg.plugin_kwargs
    for key in ("beta_T", "beta_G", "sigreg_lambda", "lambda_r", "ema_start", "ema_end", "ema_schedule",
                "pred_dim", "pred_depth", "pred_heads", "proj_hidden", "proj_dim", "sigreg_slices",
                "sigreg_knots", "sigreg_tmax"):
        assert key in kw, key  # every setting explicit, so every setting is in config_sha
    assert kw["beta_G"] == 0.1 and kw["ema_start"] == 0.999 and kw["ema_end"] == 1.0
    assert kw["pred_dim"] == 384 and kw["sigreg_slices"] == 1024 and kw["lambda_r"] == 1.0
    assert cfg.default_run_id() == "tjepa_per_lead_b0_f0_s0"
    T.TJEPA(cfg, TINY_ARCH, tiny(), **kw)  # the arm's kwargs are accepted
    bumped = P.load_config(YAML)
    bumped.plugin_kwargs = {**kw, "beta_T": kw["beta_T"] * 2}
    assert P.config_sha(bumped) != P.config_sha(cfg)
