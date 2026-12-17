"""S4X reconstruction arms (src/objectives/s4x_recon.py): tcmae (R4 Arm E) and
normpix (R5 Arm 2 without the band change). CPU, tiny arch."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
import yaml

from src.objectives import data as D
from src.objectives import pretrain as P
from src.objectives import s4x_recon as S
from src.objectives.masking import anchor_masked_forward
from src.objectives.model import TINY_ARCH, build_encoder, decode_per_lead_tokens, encode_per_lead_tokens, load_encoder

REPO = Path(__file__).resolve().parents[1]
TC = "src.objectives.s4x_recon:TerritoryConditionalMAE"
NP = "src.objectives.s4x_recon:NormPixMAE"
REF = "src.objectives.plugin_reference:ReconstructionOnly"


def _cfg(**over):
    base = dict(name="t", objective="plugin", plugin=TC, encoder_mode="per_lead", arch="tiny", init="scratch",
                beta=0.0, epochs=2, warmup_epochs=1, device="cpu", amp=False, seed=0)
    base.update(over)
    return P.PretrainConfig(**base)


def _batch(n=4, seed=3):
    return torch.from_numpy(D.synthetic_signals(n, seed=seed)).permute(0, 2, 1).contiguous()


def _encoder(seed=0):
    return build_encoder("per_lead", "scratch", arch=TINY_ARCH, seed=seed)


def _step(plugin, encoder, x, mask_seed=7, gen_seed=0):
    torch.manual_seed(mask_seed)
    return plugin.step(encoder, x, 0.0, torch.Generator().manual_seed(gen_seed))


# --------------------------------------------------------------------------- territories


def test_lead_order_and_territories_are_r4s():
    from src.compass.representation import LEAD_NAMES

    assert S.LEAD_NAMES == tuple(LEAD_NAMES)
    idx = {k: tuple(sorted(S.LEAD_NAMES.index(n) for n in v)) for k, v in S.TERRITORIES.items()}
    # R4 section 5.1 sketch: inferior (1, 2, 5), lateral (0, 4, 10, 11), septal (6, 7), anterior (8, 9).
    assert idx == {"inferior": (1, 2, 5), "lateral": (0, 4, 10, 11), "septal": (6, 7), "anterior": (8, 9)}


@pytest.mark.parametrize("avr", ["global", "none"])
def test_territory_matrix_is_leave_one_out(avr):
    a = S.territory_matrix(avr)
    assert torch.all(a.diagonal() == 0)
    avr_i = S.LEAD_NAMES.index("aVR")
    rows = [i for i in range(12) if i != avr_i]
    assert torch.allclose(a[rows].sum(1), torch.ones(len(rows)))
    others = (torch.arange(12) != avr_i).float()
    assert torch.allclose(a[avr_i], (1.0 / 11 if avr == "global" else 0.0) * others)  # aVR's own context
    assert torch.all(a[:, avr_i] == 0)  # aVR belongs to no territory: its token is no one else's context
    with pytest.raises(ValueError):
        S.territory_matrix("territory")


def test_territory_context_uses_only_the_other_leads_of_the_territory():
    sep = torch.randn(3, 12, 5)
    ctx = S.territory_context(sep, S.territory_matrix("global"))
    ii, iii, avf, v1, v2 = (S.LEAD_NAMES.index(n) for n in ("II", "III", "aVF", "V1", "V2"))
    assert torch.allclose(ctx[:, iii], (sep[:, ii] + sep[:, avf]) / 2, atol=1e-6)
    assert torch.allclose(ctx[:, v1], sep[:, v2], atol=1e-6)
    avr = S.LEAD_NAMES.index("aVR")
    assert torch.allclose(ctx[:, avr], (sep.sum(1) - sep[:, avr]) / 11, atol=1e-6)
    for lead in range(12):  # a lead's own token never enters its context
        bumped = sep.clone()
        bumped[:, lead] += 10.0
        assert torch.allclose(S.territory_context(bumped, S.territory_matrix())[:, lead], ctx[:, lead], atol=1e-5)


# --------------------------------------------------------------------------- tcmae


def test_decode_with_zero_context_is_the_anchor_decoder():
    enc_model, x = _encoder(), _batch()
    torch.manual_seed(5)
    enc = encode_per_lead_tokens(enc_model, x, 0.9)
    ref = decode_per_lead_tokens(enc_model, enc)
    assert torch.equal(S.decode_with_context(enc_model, enc, torch.zeros(4, 12, TINY_ARCH["decoder_embed_dim"])), ref)
    ctx = torch.randn(4, 12, TINY_ARCH["decoder_embed_dim"])
    assert not torch.allclose(S.decode_with_context(enc_model, enc, ctx), ref)


def test_tcmae_zero_gate_first_step_equals_anchor_mae():
    enc_model, x = _encoder(), _batch()
    plugin = S.TerritoryConditionalMAE(_cfg(), TINY_ARCH, enc_model)
    assert float(plugin.ctx_weight.abs().sum()) == 0.0 and float(plugin.ctx_bias.abs().sum()) == 0.0
    loss, comps = _step(plugin, enc_model, x)
    torch.manual_seed(7)
    ref = anchor_masked_forward(enc_model, x, 0.9)["loss"]
    assert torch.equal(loss, ref)
    assert comps["recon"] == float(ref) and comps["ctx_rms"] == 0.0 and comps["align"] == 0.0
    assert 0.0 < comps["ctx_keep"] < 1.0  # dropout p = 0.5 over 48 (record, lead) pairs


def test_tcmae_warmup_scales_the_context_from_zero():
    enc_model, x = _encoder(), _batch()
    plugin = S.TerritoryConditionalMAE(_cfg(), TINY_ARCH, enc_model, ctx_drop=0.0, ctx_warmup=0.5)
    with torch.no_grad():
        plugin.ctx_weight.normal_()
    torch.manual_seed(7)
    ref = anchor_masked_forward(enc_model, x, 0.9)["loss"]
    torch.manual_seed(7)
    at0, _ = plugin.step(enc_model, x, 0.0, torch.Generator().manual_seed(0), progress=0.0)
    torch.manual_seed(7)
    at1, _ = plugin.step(enc_model, x, 0.0, torch.Generator().manual_seed(0), progress=0.5)
    assert torch.equal(at0, ref) and not torch.equal(at1, ref)
    assert plugin.ctx_scale(0.25) == pytest.approx(0.5) and plugin.ctx_scale(1.0) == 1.0


def test_tcmae_context_is_trainable_and_dropout_gates_it():
    enc_model, x = _encoder(), _batch()
    plugin = S.TerritoryConditionalMAE(_cfg(), TINY_ARCH, enc_model)
    loss, _ = _step(plugin, enc_model, x)
    loss.backward()
    assert float(plugin.ctx_weight.grad.norm()) > 0  # zero-init W_c still receives gradient
    # every context dropped (p -> 1 is refused; emulate with a keep mask of zeros) -> no gradient to W_c
    plugin2 = S.TerritoryConditionalMAE(_cfg(), TINY_ARCH, enc_model, ctx_drop=0.999999)
    enc_model.zero_grad(set_to_none=True)
    loss2, comps2 = _step(plugin2, enc_model, x)
    loss2.backward()
    assert comps2["ctx_keep"] == 0.0 and float(plugin2.ctx_weight.grad.abs().sum()) == 0.0
    with pytest.raises(ValueError):
        S.TerritoryConditionalMAE(_cfg(), TINY_ARCH, enc_model, ctx_drop=1.0)
    with pytest.raises(TypeError):
        S.TerritoryConditionalMAE(_cfg(), TINY_ARCH, enc_model, nonsense=1)


def test_tcmae_refuses_the_joint_encoder():
    joint = build_encoder("joint", "scratch", arch=TINY_ARCH, seed=0)
    with pytest.raises(ValueError):
        S.TerritoryConditionalMAE(_cfg(encoder_mode="joint"), TINY_ARCH, joint)


# --------------------------------------------------------------------------- normpix


def test_normpix_target_is_patch_normalised_up_to_the_floor():
    torch.manual_seed(0)
    scale = torch.logspace(-3, 1, 45).repeat_interleave(50)  # patch std from 1e-3 to 10
    x = torch.randn(2, 12, 2250) * scale + 3.0
    x[:, :, :100] = 0.0  # zero padding: two flat patches
    floor = 1e-2
    t = S.normalised_patch_target(x, 50, floor)
    raw = x.reshape(2, 12, 45, 50)
    v = raw.var(dim=-1)
    assert t.shape == (2, 12, 45, 50)
    assert torch.allclose(t.mean(-1), torch.zeros(2, 12, 45), atol=1e-4)
    assert torch.allclose(t.var(-1), v / (v + floor), rtol=1e-4, atol=1e-6)  # unit variance up to the floor
    hi = v > 100 * floor
    assert torch.allclose(t.var(-1)[hi], torch.ones(int(hi.sum())), atol=1.1e-2)
    assert torch.all(t[:, :, :2] == 0)  # flat patches are not amplified
    assert t.abs().max() < 10.0


def test_normpix_loss_is_st_mem_norm_pix_loss_without_the_floor():
    enc_model, x = _encoder(), _batch()
    torch.manual_seed(5)
    enc = encode_per_lead_tokens(enc_model, x, 0.75)
    pred = decode_per_lead_tokens(enc_model, enc)
    ours = S.masked_patch_mse(pred, S.normalised_patch_target(x, 50, 1e-6), enc.mask)
    ref_model = copy.deepcopy(enc_model)
    ref_model.norm_pix_loss = True
    assert torch.allclose(ours, ref_model.forward_loss(x, pred, enc.mask), rtol=1e-6)
    assert enc_model.norm_pix_loss is False  # the anchor encoder itself is untouched


def test_normpix_uses_the_configured_mask_ratio():
    enc_model = _encoder()
    plugin = S.NormPixMAE(_cfg(plugin=NP, mask_ratio=0.75), TINY_ARCH, enc_model)
    assert plugin.mask_ratio == 0.75 and plugin.var_floor == 1e-2
    with pytest.raises(ValueError):
        S.NormPixMAE(_cfg(plugin=NP), TINY_ARCH, enc_model, var_floor=0.0)


# --------------------------------------------------------------------------- both arms


@pytest.mark.parametrize("arm", ["tcmae", "normpix"])
def test_loss_finite_and_one_optimiser_step_lowers_it(arm):
    enc_model, x = _encoder(), _batch()
    if arm == "tcmae":
        plugin = S.TerritoryConditionalMAE(_cfg(), TINY_ARCH, enc_model)
    else:
        plugin = S.NormPixMAE(_cfg(plugin=NP, mask_ratio=0.75), TINY_ARCH, enc_model)
    params = list(enc_model.parameters()) + list(plugin.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05)
    before, comps = _step(plugin, enc_model, x)
    assert torch.isfinite(before) and all(v == v for v in comps.values() if isinstance(v, float))
    opt.zero_grad()
    before.backward()
    opt.step()
    with torch.no_grad():
        after, _ = _step(plugin, enc_model, x)  # same batch, same mask, same dropout draw
    assert torch.isfinite(after) and float(after) < float(before)


def _train_cfg(tmp_path, **over):
    cache = tmp_path / "signals_250hz.f32"
    if not cache.exists():
        D.write_signal_cache(cache, D.synthetic_signals(60, seed=1))
    base = dict(name="t_s4x", objective="plugin", plugin=TC, encoder_mode="per_lead", arch="tiny", init="scratch",
                beta=0.0, epochs=2, warmup_epochs=1, batch_size=8, max_steps=3, diag_batch=8, device="cpu",
                amp=False, cache_path=str(cache), metadata_path=str(tmp_path / "missing.parquet"),
                smoke_folds=True, outer_fold=0, seed=0)
    base.update(over)
    return P.PretrainConfig(**base)


def _log(out):
    return [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]


def test_both_arms_end_to_end_through_the_runner(tmp_path):
    ref = P.train(_train_cfg(tmp_path, plugin=REF), tmp_path / "ref")
    tc = P.train(_train_cfg(tmp_path), tmp_path / "tc")
    npx = P.train(_train_cfg(tmp_path, plugin=NP, mask_ratio=0.75, plugin_kwargs={"var_floor": 0.01}),
                  tmp_path / "np")
    ref_log, tc_log, np_log = _log(tmp_path / "ref"), _log(tmp_path / "tc"), _log(tmp_path / "np")
    assert len(tc_log) == len(np_log) == 3
    assert all(l["loss"] == l["loss"] and l["loss"] < float("inf") for l in tc_log + np_log)
    # zero-initialised gate: the runner's first step is the anchor MAE's (same data, same mask draw)
    assert tc_log[0]["loss"] == ref_log[0]["loss"] and tc_log[0]["ctx_rms"] == 0.0
    assert tc_log[-1]["ctx_rms"] > 0.0  # W_c has left zero
    d_tc = json.loads((tmp_path / "tc" / "diagnostics.json").read_text())
    assert d_tc["init"]["plugin"]["ctx_gain"] == 0.0 and d_tc["final"]["plugin"]["ctx_weight_fro"] > 0
    d_np = json.loads((tmp_path / "np" / "diagnostics.json").read_text())
    assert d_np["final"]["plugin"]["mask_ratio"] == 0.75
    assert "ctx_weight" in torch.load(tmp_path / "tc" / "aux.pt", weights_only=False)["plugin"]
    for s in (tc, npx):
        load_encoder(Path(s["out_dir"]) / "encoder.pt")
    assert len({ref["config_sha"], tc["config_sha"], npx["config_sha"]}) == 3


def test_arm_yamls_follow_d019_and_hash_apart():
    none = yaml.safe_load((REPO / "configs" / "objectives" / "none.yaml").read_text())
    cfgs = {}
    for arm, plugin, differs in (("tcmae", TC, set()), ("normpix", NP, {"mask_ratio"})):
        path = REPO / "configs" / "s4x" / f"{arm}.yaml"
        raw = yaml.safe_load(path.read_text())
        for k, v in none.items():
            if k in {"name", "objective"} | differs:
                continue
            assert raw[k] == v, (arm, k)
        assert raw["name"] == arm and raw["objective"] == "plugin" and raw["plugin"] == plugin
        assert raw["beta"] == 0.0
        cfgs[arm] = P.load_config(path)
    assert cfgs["normpix"].mask_ratio == 0.75 and cfgs["tcmae"].mask_ratio == 0.9
    assert cfgs["tcmae"].plugin_kwargs == {"ctx_drop": 0.5, "ctx_warmup": 0.0, "avr_context": "global"}
    assert cfgs["normpix"].plugin_kwargs == {"var_floor": 0.01}
    assert P.config_sha(cfgs["tcmae"]) != P.config_sha(cfgs["normpix"])
    assert cfgs["tcmae"].default_run_id() == "tcmae_per_lead_b0_f0_s0"
    assert cfgs["normpix"].default_run_id() == "normpix_per_lead_b0_f0_s0"
