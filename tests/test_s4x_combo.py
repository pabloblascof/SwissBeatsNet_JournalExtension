"""S4X wave 3 (docs/journal/S4X_DESIGN.md section 6): the composite arm ``tcmae_sigreg``
(src/objectives/s4x_combo.py) and the two pretraining configs (W3-1 ``tcmae_e30``, W3-2
``tcmae_sigreg``). CPU, tiny arch."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import math
from pathlib import Path

import pytest
import torch
import yaml

from src.objectives import data as D
from src.objectives import pretrain as P
from src.objectives import s4x_combo as C
from src.objectives.masking import anchor_masked_forward
from src.objectives.model import TINY_ARCH, build_encoder, load_encoder
from src.objectives.s4x_lejepa import LeJEPALeads, SIGRegOnly
from src.objectives.s4x_recon import TerritoryConditionalMAE

REPO = Path(__file__).resolve().parents[1]
CO = "src.objectives.s4x_combo:TerritoryConditionalSIGReg"
SR = "src.objectives.s4x_lejepa:SIGRegOnly"
TC = "src.objectives.s4x_recon:TerritoryConditionalMAE"
#: CPU-sized projector and sketch (the arm configs use 2048 / 128 / 1024).
SMALL = dict(proj_hidden=64, proj_dim=16, n_slices=128)
TCK = dict(ctx_drop=0.5, ctx_warmup=0.0, avr_context="global")


def _cfg(**over):
    base = dict(name="t", objective="plugin", plugin=CO, encoder_mode="per_lead", arch="tiny", init="scratch",
                beta=0.0, epochs=2, warmup_epochs=1, device="cpu", amp=False, seed=0)
    base.update(over)
    return P.PretrainConfig(**base)


def _batch(n=8, seed=3):
    return torch.from_numpy(D.synthetic_signals(n, seed=seed)).permute(0, 2, 1).contiguous()


def _encoder(seed=0):
    return build_encoder("per_lead", "scratch", arch=TINY_ARCH, seed=seed)


def _combo(enc, init_seed=11, **kw):
    torch.manual_seed(init_seed)
    return C.TerritoryConditionalSIGReg(_cfg(), TINY_ARCH, enc, **{**SMALL, **TCK, **kw})


def _sigreg(enc, init_seed=11):
    torch.manual_seed(init_seed)
    return SIGRegOnly(_cfg(plugin=SR), TINY_ARCH, enc, **SMALL)


def _step(plugin, enc, x, mask_seed=7, gen_seed=0, progress=0.0):
    torch.manual_seed(mask_seed)  # ST_MEM draws its patch masks from the global RNG
    return plugin.step(enc, x, 0.0, torch.Generator().manual_seed(gen_seed), progress=progress)


# --------------------------------------------------------------------------- the composite


def test_kwargs_split_between_the_two_arms_and_unknown_ones_are_refused():
    enc = _encoder()
    plug = _combo(enc, lam=0.1, ctx_drop=0.25)
    assert isinstance(plug.tc, TerritoryConditionalMAE) and isinstance(plug.sr, SIGRegOnly)
    assert plug.tc.ctx_drop == 0.25 and plug.tc.avr_context == "global" and plug.tc.ctx_warmup == 0.0
    assert plug.sr.lam == 0.1 and plug.sr.beta == 1.0 and plug.sr.proj_dim == 16
    assert float(plug.tc.ctx_weight.abs().sum()) == 0.0 and float(plug.tc.ctx_bias.abs().sum()) == 0.0
    with pytest.raises(TypeError):
        C.TerritoryConditionalSIGReg(_cfg(), TINY_ARCH, enc, nonsense=1)
    with pytest.raises(ValueError):  # each half keeps its own guards
        C.TerritoryConditionalSIGReg(_cfg(), TINY_ARCH, enc, ctx_drop=1.0)
    with pytest.raises(ValueError):
        C.TerritoryConditionalSIGReg(_cfg(beta=0.25), TINY_ARCH, enc)  # SIGReg weights live in plugin_kwargs
    # every kwarg either half accepts is routed (none silently dropped)
    tc_params = set(inspect.signature(TerritoryConditionalMAE.__init__).parameters) - {"self", "cfg", "arch", "encoder"}
    sr_params = set(inspect.signature(LeJEPALeads.__init__).parameters) - {"self", "cfg", "arch", "encoder"}
    assert set(C.TC_KWARGS) == tc_params and set(C.SR_KWARGS) == sr_params and not tc_params & sr_params


def test_building_the_tcmae_half_draws_nothing_so_the_projector_is_sigregs():
    enc = _encoder()
    combo, sr = _combo(enc), _sigreg(enc)
    a, b = combo.sr.projector.state_dict(), sr.projector.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_step_zero_is_the_sigreg_arm_and_its_reconstruction_is_tcmae_and_the_anchor_mae():
    enc, x = _encoder(), _batch()
    combo, sr = _combo(enc), _sigreg(enc)
    loss_c, comps_c = _step(combo, enc, x)
    loss_s, comps_s = _step(sr, enc, x)
    assert torch.equal(loss_c, loss_s)
    for key in ("recon", "align", "pred", "sigreg", "proj_std", "proj_offset_rms"):
        assert comps_c[key] == comps_s[key], key
    assert comps_c["ctx_rms"] == 0.0 and 0.0 < comps_c["ctx_keep"] < 1.0
    tc = TerritoryConditionalMAE(_cfg(plugin=TC), TINY_ARCH, enc, **TCK)
    loss_t, _ = _step(tc, enc, x)
    torch.manual_seed(7)
    mae = anchor_masked_forward(enc, x, 0.9)["loss"]
    assert comps_c["recon"] == float(loss_t) == float(mae)


def test_step_zero_encoder_gradient_is_sigregs_and_the_zero_gate_still_learns():
    x = _batch()
    enc_c, enc_s = _encoder(), _encoder()
    combo, sr = _combo(enc_c), _sigreg(enc_s)
    _step(combo, enc_c, x)[0].backward()
    _step(sr, enc_s, x)[0].backward()
    for (name, p_c), (_, p_s) in zip(enc_c.named_parameters(), enc_s.named_parameters()):
        if p_s.grad is None:
            assert p_c.grad is None or float(p_c.grad.abs().sum()) == 0.0, name
        else:
            assert torch.allclose(p_c.grad, p_s.grad, rtol=1e-5, atol=1e-7), name
    assert float(combo.tc.ctx_weight.grad.norm()) > 0  # zero-init W_c still receives gradient
    assert float(combo.sr.projector.net[0].weight.grad.abs().sum()) > 0  # and so does the SIGReg projector


def test_loss_is_recon_plus_weighted_sigreg_and_one_step_lowers_it():
    enc, x = _encoder(), _batch()
    plug = _combo(enc)
    loss0, comps = _step(plug, enc, x)
    assert torch.isfinite(loss0) and all(math.isfinite(v) for v in comps.values())
    assert comps["align"] == pytest.approx(plug.sr.beta * plug.sr.lam * comps["sigreg"], rel=1e-5)
    assert float(loss0) == pytest.approx(comps["recon"] + comps["align"], rel=1e-5)
    opt = torch.optim.SGD(list(enc.parameters()) + list(plug.parameters()), lr=1e-3)
    opt.zero_grad()
    loss0.backward()
    opt.step()
    with torch.no_grad():
        loss1, comps1 = _step(plug, enc, x)  # same masks, directions and dropout draw
    assert float(loss1) < float(loss0)
    assert comps1["ctx_rms"] > 0.0  # W_c has left zero after one step


def test_context_now_changes_the_reconstruction():
    enc, x = _encoder(), _batch()
    plug = _combo(enc, ctx_drop=0.0)
    with torch.no_grad():
        plug.tc.ctx_weight.normal_()
    _, on = _step(plug, enc, x)
    torch.manual_seed(7)
    mae = float(anchor_masked_forward(enc, x, 0.9)["loss"])
    assert on["recon"] != mae and on["ctx_keep"] == 1.0


def test_end_to_end_through_the_runner_first_step_is_the_sigreg_runs(tmp_path):
    cache = D.write_signal_cache(tmp_path / "signals_250hz.f32", D.synthetic_signals(60, seed=1))

    def cfg(plugin, kwargs):
        return P.PretrainConfig(
            name="t_combo", objective="plugin", plugin=plugin, plugin_kwargs=dict(kwargs), encoder_mode="per_lead",
            arch="tiny", init="scratch", beta=0.0, epochs=2, warmup_epochs=1, batch_size=8, max_steps=3,
            diag_batch=8, device="cpu", amp=False, cache_path=str(cache),
            metadata_path=str(tmp_path / "missing.parquet"), smoke_folds=True, outer_fold=0, seed=0)

    combo = P.train(cfg(CO, {**SMALL, **TCK}), tmp_path / "combo")
    sr = P.train(cfg(SR, SMALL), tmp_path / "sr")
    log_c = [json.loads(l) for l in (tmp_path / "combo" / "train_log.jsonl").read_text().splitlines()]
    log_s = [json.loads(l) for l in (tmp_path / "sr" / "train_log.jsonl").read_text().splitlines()]
    assert len(log_c) == 3 and all(math.isfinite(r["loss"]) for r in log_c)
    assert log_c[0]["loss"] == log_s[0]["loss"] and log_c[0]["ctx_rms"] == 0.0
    assert log_c[-1]["ctx_rms"] > 0.0
    for r in log_c:
        assert r["loss"] == pytest.approx(r["recon"] + r["align"], rel=1e-5)
    diag = json.loads((tmp_path / "combo" / "diagnostics.json").read_text())
    assert diag["init"]["plugin"]["tcmae"]["ctx_gain"] == 0.0
    assert diag["final"]["plugin"]["tcmae"]["ctx_weight_fro"] > 0
    assert diag["final"]["plugin"]["sigreg"]["hparams"]["prediction_in_loss"] is False
    aux = torch.load(tmp_path / "combo" / "aux.pt", weights_only=False)["plugin"]
    assert "tc.ctx_weight" in aux and any(k.startswith("sr.projector.") for k in aux)
    assert not any(k.startswith("sr.sigreg.") for k in aux)  # constants, not state
    load_encoder(Path(combo["out_dir"]) / "encoder.pt")
    assert combo["config_sha"] != sr["config_sha"]


# --------------------------------------------------------------------------- configs


def _yaml(name: str) -> dict:
    return yaml.safe_load((REPO / "configs" / "s4x" / f"{name}.yaml").read_text())


def test_tcmae_sigreg_config_is_d019_with_the_union_of_the_two_arms_kwargs():
    none = yaml.safe_load((REPO / "configs" / "objectives" / "none.yaml").read_text())
    cfg = P.load_config(REPO / "configs" / "s4x" / "tcmae_sigreg.yaml")
    assert cfg.name == "tcmae_sigreg" and cfg.objective == "plugin" and cfg.plugin == CO and cfg.beta == 0.0
    for key, value in none.items():  # the D-019 recipe, field for field
        if key not in ("name", "objective"):
            assert getattr(cfg, key) == value, key
    tcmae, sigreg = _yaml("tcmae"), _yaml("sigreg")
    assert cfg.plugin_kwargs == {**tcmae["plugin_kwargs"], **sigreg["plugin_kwargs"]}
    assert set(tcmae["plugin_kwargs"]).isdisjoint(sigreg["plugin_kwargs"])
    assert cfg.default_run_id() == "tcmae_sigreg_per_lead_b0_f0_s0"
    shas = {P.config_sha(P.load_config(REPO / "configs" / "s4x" / f"{n}.yaml")) for n in ("tcmae", "sigreg")}
    assert P.config_sha(cfg) not in shas and "plugin_kwargs" in cfg.scientific()
    for key, new in (("lam", 0.1), ("ctx_drop", 0.25)):  # each half's kwargs enter config_sha
        changed = copy.deepcopy(cfg)
        changed.plugin_kwargs[key] = new
        assert P.config_sha(changed) != P.config_sha(cfg), key
    tiny = dataclasses.replace(cfg, arch="tiny", init="scratch", device="cpu")
    aux = P.build_aux(tiny, TINY_ARCH, _encoder())
    plug = aux["plugin"]
    assert isinstance(plug, C.TerritoryConditionalSIGReg) and plug.sr.sigreg.n_slices == 1024
    assert plug.sr.lam == 0.05 and plug.tc.ctx_drop == 0.5


def test_tcmae_e30_is_tcmae_with_thirty_epochs_and_the_e30_controls_warmup():
    base, e30 = _yaml("tcmae"), _yaml("tcmae_e30")
    assert {k for k in base if base[k] != e30.get(k)} == {"name", "epochs"} and set(base) == set(e30)
    assert e30["name"] == "tcmae_e30" and e30["epochs"] == 30 and e30["warmup_epochs"] == 1
    cfg = P.load_config(REPO / "configs" / "s4x" / "tcmae_e30.yaml")
    assert cfg.default_run_id() == "tcmae_e30_per_lead_b0_f0_s0"
    assert P.config_sha(cfg) != P.config_sha(P.load_config(REPO / "configs" / "s4x" / "tcmae.yaml"))
    ctl = REPO / "results" / "runs" / "none_per_lead_b0_e30_f0_s0" / "config.yaml"
    if ctl.exists():  # the 30-epoch control (D-025): same budget and warm-up
        c = yaml.safe_load(ctl.read_text())
        for key in ("epochs", "warmup_epochs", "batch_size", "base_lr", "weight_decay", "mask_ratio", "init",
                    "grad_clip", "amp", "encoder_mode"):
            assert c[key] == e30[key], key
