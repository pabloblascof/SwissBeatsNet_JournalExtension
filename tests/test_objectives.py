"""S4.1 acceptance tests for src/objectives (CPU, tiny ST_MEM).

The load-bearing ones:

* ``test_mse_align_matches_anchor_feats_mse`` re-implements the anchor's
  ``MMVMMAE.feats_mse`` literally (dict of modalities, broadcasted pair
  difference, ``/ n_mods**2``) and asserts equality to 1e-6. If beta is to
  mean the same thing as in ``good_disco``'s training, this must hold.
* ``test_cross_lead_gradients_only_from_hidden_leads`` -- the whole point of
  the objective is that the hidden leads are predicted from the visible ones;
  a loss that leaked visible-lead reconstruction would be a plain MAE.
* ``test_pretrain_row_indices_excludes_reporting_fold`` -- rule 4 one stage
  early.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.objectives import data as D
from src.objectives import losses as L
from src.objectives import masking as M
from src.objectives import pretrain as P
from src.objectives.model import (
    TINY_ARCH,
    build_encoder,
    decode_per_lead_tokens,
    encode_per_lead_tokens,
    expand_lead_embeddings,
    load_encoder,
    mean_token_embeddings,
    save_encoder,
)

torch.set_num_threads(2)
B, LEADS, SEQ, DIM = 4, 12, 2250, TINY_ARCH["embed_dim"]


@pytest.fixture
def x():
    return torch.randn(B, LEADS, SEQ, generator=torch.Generator().manual_seed(0))


@pytest.fixture
def z():
    return torch.randn(8, LEADS, DIM, generator=torch.Generator().manual_seed(1))


def tiny(mode: str, seed: int = 0):
    return build_encoder(mode, "scratch", arch=TINY_ARCH, seed=seed)


# --------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------


def anchor_feats_mse(feats: dict[str, torch.Tensor]) -> torch.Tensor:
    """Verbatim port of MMVMMAE.feats_mse with all mod_masks = 1."""
    n_mods = len(feats)
    t_mod_masks = torch.cat([torch.ones(f.shape[0]).unsqueeze(0) for f in feats.values()])
    t_feats = torch.cat([f_val.unsqueeze(0) for f_val in feats.values()])
    t_feats = nn.functional.normalize(t_feats, dim=-1)
    t_feats1, t_feats2 = t_feats.unsqueeze(0), t_feats.unsqueeze(1)
    t_mod_masks1, t_mod_masks2 = t_mod_masks.unsqueeze(0), t_mod_masks.unsqueeze(1)
    t_mod_masks_all = torch.logical_and(t_mod_masks1, t_mod_masks2)
    t_feats_diff = ((t_feats1 - t_feats2) ** 2).mean(dim=-1)
    t_diff_all = t_mod_masks_all * t_feats_diff
    t_diff = t_diff_all.sum(dim=[0, 1]) / (n_mods**2)
    return t_diff.mean()


def anchor_feats_cos_sim(feats: dict[str, torch.Tensor]) -> torch.Tensor:
    n_mods = len(feats)
    t_feats = torch.cat([f_val.unsqueeze(0) for f_val in feats.values()])
    t_feats = nn.functional.normalize(t_feats, dim=-1)
    t_cos_sim = (t_feats.unsqueeze(0) * t_feats.unsqueeze(1)).sum(dim=-1)
    t_nondiags = torch.ones((n_mods, n_mods)) - torch.diag_embed(torch.ones(n_mods))
    t_cos = (t_nondiags.unsqueeze(-1) * t_cos_sim).sum(dim=[0, 1]) / (n_mods**2 - n_mods)
    return -t_cos.mean()


def test_mse_align_matches_anchor_feats_mse(z):
    feats = {f"m{i}": z[:, i, :] for i in range(LEADS)}
    assert abs(float(L.mse_align(z)) - float(anchor_feats_mse(feats))) < 1e-6


def test_cosine_align_matches_anchor_feats_cos_sim(z):
    feats = {f"m{i}": z[:, i, :] for i in range(LEADS)}
    assert abs(float(L.cosine_align(z)) - float(anchor_feats_cos_sim(feats))) < 1e-6


def test_contrastive_align_matches_anchor_contrastive_loss(z):
    """Batched pair computation equals the anchor's ContrastiveLoss looped over pairs."""
    import sys

    from src.objectives.model import MM_MAE_DIR

    sys.path.insert(0, str(MM_MAE_DIR))
    from mm_maes.utils import ContrastiveLoss

    cl = ContrastiveLoss(0.5)
    ones = torch.ones(z.shape[0], dtype=torch.bool)
    ref = []
    for i in range(LEADS):
        for j in range(LEADS):
            if i != j:
                ref.append(cl(z[:, i], z[:, j], ones, ones, "cpu"))
    ref = torch.stack(ref).mean()
    assert abs(float(L.contrastive_align(z, 0.5)) - float(ref)) < 1e-5


def test_alignment_terms_lower_when_leads_identical(z):
    same = z[:, :1, :].expand(-1, LEADS, -1).contiguous()
    for name in ("mse_align", "cosine_align", "contrastive_align", "barlow_leads"):
        assert float(L.alignment_loss(name, same)) < float(L.alignment_loss(name, z)), name
    # mse and cosine reach their minima exactly
    assert float(L.mse_align(same)) < 1e-6
    assert abs(float(L.cosine_align(same)) + 1.0) < 1e-6


def test_barlow_zero_when_leads_identical_and_decorrelated():
    """Identical, whitened leads give C = I and hence loss 0 (up to the eps)."""
    n, d = 64, 8
    g = torch.Generator().manual_seed(3)
    a = torch.randn(n, d, generator=g)
    q, _ = torch.linalg.qr(a)  # orthonormal columns -> whitened after scaling
    a = q * (n**0.5)
    a = a - a.mean(0)
    zz = a[:, None, :].expand(-1, LEADS, -1).contiguous()
    assert float(L.barlow_twins_leads(zz)) < 1e-2


def test_none_is_zero_and_projector_align_trains(z):
    assert float(L.none_align(z)) == 0.0
    proj = L.Projector(DIM, DIM)
    loss = L.alignment_loss("projector_align", z, projector=proj)
    loss.backward()
    assert proj.net[0].weight.grad is not None and proj.net[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        L.alignment_loss("projector_align", z)
    with pytest.raises(ValueError):
        L.alignment_loss("cross_lead_predictive", z)


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["per_lead", "joint"])
def test_encode_token_layout(mode, x):
    enc = tiny(mode)
    out = encode_per_lead_tokens(enc, x, 0.0)
    assert out.tokens.shape == (B, LEADS, 47, DIM)
    assert out.mask.shape == (B, LEADS, 45) and out.mask.sum() == 0
    out9 = encode_per_lead_tokens(enc, x, 0.9)
    assert out9.tokens.shape == (B, LEADS, 6, DIM)  # 4 visible + 2 SEP
    assert out9.mask.sum(-1).eq(41).all()
    pred = decode_per_lead_tokens(enc, out9)
    assert pred.shape == (B, LEADS, 45, 50)


def test_per_lead_mode_is_lead_independent(x):
    """The anchor property: a lead's tokens do not depend on the other leads."""
    enc = tiny("per_lead").eval()
    a = encode_per_lead_tokens(enc, x, 0.0).tokens
    x2 = x.clone()
    x2[:, 1:, :] = torch.randn_like(x2[:, 1:, :])
    b = encode_per_lead_tokens(enc, x2, 0.0).tokens
    assert torch.allclose(a[:, 0], b[:, 0], atol=1e-5)
    assert not torch.allclose(a[:, 1], b[:, 1], atol=1e-3)


def test_joint_mode_attends_across_leads(x):
    enc = tiny("joint").eval()
    a = encode_per_lead_tokens(enc, x, 0.0).tokens
    x2 = x.clone()
    x2[:, 1:, :] = torch.randn_like(x2[:, 1:, :])
    b = encode_per_lead_tokens(enc, x2, 0.0).tokens
    assert not torch.allclose(a[:, 0], b[:, 0], atol=1e-4)


def test_joint_init_from_per_lead_state_copies_everything_but_lead_embeddings():
    src = tiny("per_lead", seed=5)
    sd = {k: v.detach().clone() for k, v in src.state_dict().items()}
    joint = build_encoder("joint", "good_disco", arch=TINY_ARCH, seed=1, state_dict=sd)
    jsd = joint.state_dict()
    for k, v in sd.items():
        if "lead_embeddings" in k:
            continue
        assert torch.equal(jsd[k], v), k
    base = sd["encoder.lead_embeddings.0"]
    embs = torch.stack([jsd[f"encoder.lead_embeddings.{i}"] for i in range(LEADS)])
    assert (embs - base).abs().mean() < 0.05  # small noise
    assert not torch.equal(embs[0], embs[1])  # but distinct
    with pytest.raises(KeyError):
        expand_lead_embeddings({}, 12, 0.02, torch.Generator())


@pytest.mark.parametrize("mode", ["per_lead", "joint"])
def test_encoder_pt_round_trip(mode, x, tmp_path):
    enc = tiny(mode, seed=2).eval()
    path = save_encoder(enc, tmp_path / "encoder.pt", run_id="t")
    payload = torch.load(path, weights_only=False)
    assert "arch" in payload and "state_dict" in payload and payload["num_leads"] == (1 if mode == "per_lead" else 12)
    enc2 = load_encoder(path).eval()
    a = encode_per_lead_tokens(enc, x, 0.0).tokens
    b = encode_per_lead_tokens(enc2, x, 0.0).tokens
    assert torch.allclose(a, b, atol=1e-6)
    # and the rebuilt-from-arch path matches build_encoder + load_state_dict
    enc3 = build_encoder(mode, "scratch", arch=payload["arch"])
    enc3.load_state_dict(payload["state_dict"], strict=True)


# --------------------------------------------------------------------------
# masking
# --------------------------------------------------------------------------


def test_sample_lead_mask_counts():
    g = torch.Generator().manual_seed(0)
    lm = M.sample_lead_mask(500, 12, 3, 6, generator=g)
    counts = lm.sum(1)
    assert lm.dtype == torch.bool and lm.shape == (500, 12)
    assert counts.min() >= 3 and counts.max() <= 6
    assert set(counts.unique().tolist()) == {3, 4, 5, 6}
    with pytest.raises(ValueError):
        M.sample_lead_mask(2, 12, 0, 6)


def test_cross_lead_partition(x):
    enc = tiny("joint")
    li = M.LeadIdentity(12, TINY_ARCH["decoder_embed_dim"])
    lm = M.sample_lead_mask(B, generator=torch.Generator().manual_seed(1))
    out = M.cross_lead_predictive_forward(enc, li, x, lm, mask_ratio_visible=0.5)
    pm = out["patch_mask"]
    assert pm.shape == (B, LEADS, 45)
    # hidden leads: every patch masked; visible leads: exactly 23 of 45 masked
    assert pm[lm].eq(1).all()
    assert pm[~lm].sum(-1).eq(23).all()
    # no patch masking on visible leads when the ratio is 0
    out0 = M.cross_lead_predictive_forward(enc, li, x, lm, mask_ratio_visible=0.0)
    assert out0["patch_mask"][~lm].sum() == 0
    assert out0["pred"].shape == (B, LEADS, 45, 50)
    with pytest.raises(ValueError):
        M.cross_lead_predictive_forward(tiny("per_lead"), li, x, lm)
    with pytest.raises(ValueError):
        M.cross_lead_predictive_forward(enc, li, x, torch.zeros(B, LEADS, dtype=torch.bool))


def test_cross_lead_gradients_only_from_hidden_leads(x):
    enc = tiny("joint")
    li = M.LeadIdentity(12, TINY_ARCH["decoder_embed_dim"])
    lm = M.sample_lead_mask(B, generator=torch.Generator().manual_seed(2))
    out = M.cross_lead_predictive_forward(enc, li, x, lm, mask_ratio_visible=0.5)
    pred = out["pred"]
    pred.retain_grad()
    out["loss"].backward()
    g = pred.grad
    assert g[lm].abs().sum() > 0
    assert g[~lm].abs().sum() == 0
    # the direct loss equals the masked-lead MSE computed by hand
    target = enc.patchify(x)
    per = ((pred.detach() - target) ** 2).mean(-1)
    assert abs(float(out["loss"]) - float(per[lm].mean())) < 1e-5
    # lead identity and encoder both receive gradient
    assert li.embed.grad.abs().sum() > 0
    assert enc.encoder.block0.attn.fn.to_qkv.weight.grad.abs().sum() > 0


# --------------------------------------------------------------------------
# data / folds
# --------------------------------------------------------------------------


def test_signal_cache_dataset_layout(tmp_path):
    sig = D.synthetic_signals(6, seed=0)
    path = D.write_signal_cache(tmp_path / "signals_250hz.f32", sig)
    ds = D.SignalCacheDataset(path)
    assert len(ds) == 6
    xi, idx = ds[3]
    assert idx == 3 and xi.shape == (12, 2250) and xi.dtype == torch.float32
    assert torch.equal(xi, torch.from_numpy(sig[3].T.copy()))
    (tmp_path / "bad.f32").write_bytes(b"\0" * 100)
    with pytest.raises(ValueError):
        D.open_signal_cache(tmp_path / "bad.f32")


def test_signal_cache_refuses_partial_or_unsidecared_cache(tmp_path):
    """A pre-allocated .f32 with no sidecar, or one whose build is unfinished,
    must not be accepted as training data: undone rows are zeros."""
    n = 50
    # (a) bare pre-allocated file, no .json: provenance unknown
    bare = tmp_path / "bare.f32"
    bare.write_bytes(b"\0" * (n * D.RECORD_BYTES))
    with pytest.raises(FileNotFoundError):
        D.SignalCacheDataset(bare)
    with pytest.raises(FileNotFoundError):
        D.SignalCacheDataset(bare, allow_partial=True)
    # (b) sidecar present but 20 rows not done and 2 failed
    done = np.ones(n, dtype=np.uint8)
    done[10:30] = 0
    done[[3, 40]] = 2
    sig = D.synthetic_signals(n, seed=4)
    sig[done != 1] = 0.0  # what src.data.signals leaves in those rows
    partial = D.write_signal_cache(tmp_path / "partial.f32", sig, done=done)
    with pytest.raises(ValueError, match="incomplete"):
        D.SignalCacheDataset(partial)
    ds = D.SignalCacheDataset(partial, allow_partial=True)
    assert ds.complete is False and len(ds) == n
    usable = ds.usable_rows()
    assert set(usable.tolist()) == set(np.flatnonzero(done == 1).tolist())
    # and split_rows never hands out an undone/failed row
    folds = np.arange(n) % 5
    cfg = P.PretrainConfig(arch="tiny", init="scratch", batch_size=4, outer_fold=0, seed=0, diag_batch=2)
    train, diag = P.split_rows(cfg, folds, ds.usable)
    assert (done[train] == 1).all() and (done[diag] == 1).all()
    assert not (folds[train] == 0).any()
    # (c) the sidecar row count is trusted over the byte length
    meta_path = Path(str(partial) + ".json")
    meta = json.loads(meta_path.read_text())
    meta["shape"][0] = n - 1
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="sidecar"):
        D.SignalCacheDataset(partial, allow_partial=True)


def test_pretrain_row_indices_excludes_reporting_fold():
    folds = np.array([0, 1, 2, 3, 4, -1] * 4)
    idx = D.pretrain_row_indices(folds, outer_fold=2)
    assert not (folds[idx] == 2).any()
    assert not (folds[idx] == -1).any()
    idx_u = D.pretrain_row_indices(folds, outer_fold=2, include_unassigned=True)
    assert (folds[idx_u] == -1).sum() == 4
    with pytest.raises(AssertionError):
        D.assert_fold_excluded(np.arange(len(folds)), folds, 2)
    with pytest.raises(ValueError):
        D.assert_fold_excluded(np.array([], dtype=int), folds, 2)


@pytest.mark.parametrize("bad", [5, 7, -2, -1])
def test_pretrain_row_indices_rejects_absent_fold(bad):
    """A fold id that is not in the column would exclude nothing and silently
    pretrain on every reporting fold."""
    folds = np.array([0, 1, 2, 3, 4, -1] * 4)
    with pytest.raises(ValueError, match="not a fold"):
        D.pretrain_row_indices(folds, outer_fold=bad)
    with pytest.raises(ValueError, match="outer_fold"):
        P.PretrainConfig(objective="mse_align", beta=0.1, outer_fold=bad).validate()
    assert P.read_n_outer() == 5


def test_seeded_sampler_is_reproducible_and_epoch_varying():
    idx = np.arange(50, 100)
    s1 = D.SeededSubsetSampler(idx, seed=7)
    s2 = D.SeededSubsetSampler(idx, seed=7)
    assert list(s1) == list(s2)
    assert set(list(s1)) == set(idx.tolist())
    s2.set_epoch(1)
    assert list(s1) != list(s2)


# --------------------------------------------------------------------------
# one optimiser step lowers the loss, every objective, both modes
# --------------------------------------------------------------------------


@pytest.mark.parametrize("objective", L.ALIGNMENT_OBJECTIVES)
@pytest.mark.parametrize("mode", ["per_lead", "joint"])
def test_one_step_decreases_loss(objective, mode, x):
    cfg = P.PretrainConfig(objective=objective, encoder_mode=mode, arch="tiny", init="scratch",
                           beta=0.0 if objective == "none" else 1.0, mask_ratio=0.9, device="cpu")
    enc = tiny(mode)
    aux = P.build_aux(cfg, TINY_ARCH)
    params = list(enc.parameters()) + list(aux.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    torch.manual_seed(0)
    loss0, _ = P.objective_step(cfg, enc, aux, x, cfg.beta, torch.Generator().manual_seed(0))
    opt.zero_grad()
    loss0.backward()
    opt.step()
    torch.manual_seed(0)  # same patch mask draw
    loss1, comps = P.objective_step(cfg, enc, aux, x, cfg.beta, torch.Generator().manual_seed(0))
    assert float(loss1) < float(loss0), (objective, mode, float(loss0), float(loss1))
    assert set(comps) >= {"recon", "align"}


def test_one_step_decreases_loss_cross_lead(x):
    cfg = P.PretrainConfig(objective="cross_lead_predictive", encoder_mode="joint", arch="tiny",
                           init="scratch", device="cpu")
    enc = tiny("joint")
    aux = P.build_aux(cfg, TINY_ARCH)
    params = list(enc.parameters()) + list(aux.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    torch.manual_seed(0)
    loss0, _ = P.objective_step(cfg, enc, aux, x, 0.0, torch.Generator().manual_seed(0))
    opt.zero_grad()
    loss0.backward()
    opt.step()
    torch.manual_seed(0)
    loss1, comps = P.objective_step(cfg, enc, aux, x, 0.0, torch.Generator().manual_seed(0))
    assert float(loss1) < float(loss0)
    assert "recon_visible_patches" in comps
    with pytest.raises(ValueError):
        P.PretrainConfig(objective="cross_lead_predictive", encoder_mode="per_lead").validate()


# --------------------------------------------------------------------------
# schedules, config, end-to-end tiny run
# --------------------------------------------------------------------------


def test_lr_factor_shape():
    assert P.lr_factor(0.0, 1, 10) == 0.5
    assert abs(P.lr_factor(1.0, 1, 10) - 1.0) < 1e-9
    assert P.lr_factor(10.0, 1, 10) < 1e-9
    assert P.lr_factor(5.5, 1, 10) == pytest.approx(0.5, abs=1e-9)


def test_beta_schedules():
    c = P.PretrainConfig(objective="mse_align", beta=0.25, beta_schedule="constant", epochs=10, warmup_epochs=1)
    assert P.make_beta_schedule(c)(3.2) == 0.25
    s = P.PretrainConfig(objective="mse_align", beta=0.25, beta_schedule="sigmoid", epochs=10, warmup_epochs=1)
    f = P.make_beta_schedule(s)
    assert f(0) < f(5) <= f(10) == 0.25
    # the anchor's 0 -> beta shape is preserved at this epoch count: near 0
    # at the end of warm-up, near beta by the last epoch the loop evaluates
    assert f(s.warmup_epochs) < 0.1 * s.beta
    assert f(s.epochs - 1) > 0.9 * s.beta
    # the anchor's own 0.5 crossing: SigmoidAnnealing's midpoint is start+span/2
    # but is subtracted from (step - start), so it sits at 275/450 of the window
    t_half = (P.ANCHOR_ANNEAL_START + (P.ANCHOR_ANNEAL_END - P.ANCHOR_ANNEAL_START) / 2) / (
        P.ANCHOR_ANNEAL_END - P.ANCHOR_ANNEAL_START
    )
    assert f(s.warmup_epochs + t_half * (s.epochs - s.warmup_epochs)) == pytest.approx(0.5 * s.beta, abs=1e-6)
    # at the anchor's own 500/50 the mapping is the identity
    import sys

    from src.objectives.model import MM_MAE_DIR

    sys.path.insert(0, str(MM_MAE_DIR))
    from mm_maes.utils import SigmoidAnnealing

    a = P.PretrainConfig(objective="mse_align", beta=1.0, beta_schedule="sigmoid", epochs=500, warmup_epochs=50)
    ref = SigmoidAnnealing(0.0, 1.0, 50, 500, 0.02)
    fa = P.make_beta_schedule(a)
    for e in (0, 50, 137, 275, 499, 500):
        assert fa(e) == pytest.approx(ref.get_beta_value(e), abs=1e-12)
    n = P.PretrainConfig(objective="none", beta=0.0)
    assert P.make_beta_schedule(n)(9) == 0.0
    with pytest.raises(ValueError):
        P.PretrainConfig(objective="none", beta=0.5).validate()


def test_configs_on_disk_load_and_validate():
    names = {"none", "mse_align", "cosine_align", "contrastive_align", "barlow_leads", "projector_align",
             "cross_lead_predictive"}
    found = {p.stem for p in P.CONFIG_DIR.glob("*.yaml")}
    assert names <= found, found
    for n in names:
        cfg = P.load_config(P.CONFIG_DIR / f"{n}.yaml", beta=None, seed=3, outer_fold=1)
        assert cfg.objective == n and cfg.seed == 3 and cfg.outer_fold == 1 and cfg.arch == "anchor"
    with pytest.raises(ValueError):
        P.load_config(P.CONFIG_DIR / "mse_align.yaml", beta=0.5, objective="nope")


def test_config_sha_ignores_runtime_fields():
    base = dict(objective="mse_align", beta=0.25, arch="tiny", init="scratch")
    a = P.PretrainConfig(**base, device="cuda:3", num_workers=8, cache_path="/x.f32", run_id="r1", log_every=5,
                         diag_batch=7, max_steps=3, max_records=9, seed=1, outer_fold=2)
    b = P.PretrainConfig(**base, device="cpu", num_workers=0, seed=4, outer_fold=0)
    assert P.config_sha(a) == P.config_sha(b)
    c = P.PretrainConfig(**{**base, "beta": 0.5})
    assert P.config_sha(a) != P.config_sha(c)
    assert set(P.SCIENTIFIC_FIELDS) <= {f.name for f in P.fields(P.PretrainConfig)}
    assert "device" in a.runtime() and "device" not in a.scientific()


def test_effective_rank_and_cosine_probes():
    g = torch.Generator().manual_seed(0)
    full = torch.randn(96, 32, generator=g)
    rank1 = torch.randn(96, 1, generator=g) @ torch.randn(1, 32, generator=g)
    assert P.effective_rank(full) > 20
    assert abs(P.effective_rank(rank1) - 1.0) < 1e-4
    zz = torch.randn(5, 12, 32, generator=g)
    same = zz[:, :1].expand(-1, 12, -1).contiguous()
    c_same, mat = P.inter_lead_cosine(same)
    assert abs(c_same - 1.0) < 1e-5 and mat.shape == (12, 12)
    assert P.inter_lead_cosine(zz)[0] < 0.5


@pytest.mark.parametrize("objective,mode", [("mse_align", "per_lead"), ("cross_lead_predictive", "joint")])
def test_train_end_to_end_tiny(objective, mode, tmp_path):
    n = 60
    cache = D.write_signal_cache(tmp_path / "signals_250hz.f32", D.synthetic_signals(n, seed=1))
    cfg = P.PretrainConfig(
        name=f"t_{objective}", objective=objective, encoder_mode=mode, arch="tiny", init="scratch",
        beta=0.0 if objective == "cross_lead_predictive" else 0.5, epochs=2, warmup_epochs=1, batch_size=8,
        max_steps=3, diag_batch=8, device="cpu", amp=False, cache_path=str(cache),
        metadata_path=str(tmp_path / "missing.parquet"), smoke_folds=True, outer_fold=0, seed=0,
    )
    out_dir = tmp_path / "run"
    summary = P.train(cfg, out_dir)
    for f in ("encoder.pt", "config.yaml", "train_log.jsonl", "run.json", "diagnostics.json"):
        assert (out_dir / f).exists(), f
    if objective == "cross_lead_predictive":
        assert (out_dir / "aux.pt").exists()
    lines = [json.loads(l) for l in (out_dir / "train_log.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and {"loss", "recon", "align", "lr", "beta", "records_per_s"} <= set(lines[0])
    assert summary["steps"] == 3 and summary["smoke"] is True and summary["provisional"] is True
    diag = json.loads((out_dir / "diagnostics.json").read_text())
    assert {"init", "final"} == set(diag)
    assert -1.0 <= diag["final"]["inter_lead_cos_mean_tokens"] <= 1.0001
    assert np.isfinite(summary["records_per_s"]) and summary["records_per_s"] > 0
    assert np.isfinite(summary["est_hours_per_epoch"])
    assert summary["cache_complete"] is True and summary["runtime"]["device"] == "cpu"
    assert diag["final"]["effective_rank_mean_tokens"] >= 1.0
    # D-034: centred companions of the uncentred keys, additive
    for part in ("init", "final"):
        d = diag[part]
        for key in ("inter_lead_cos_cls_centered", "inter_lead_cos_mean_tokens_centered"):
            assert -1.0 <= d[key] <= 1.0001, key
        for key in ("lead_specific_share_cls", "lead_specific_share_mean_tokens"):
            assert 0.0 <= d[key] <= 1.0 + 1e-9, key
        assert d["anisotropy_cls"] >= 0.0 and d["anisotropy_mean_tokens"] >= 0.0
        assert d["effective_rank_cls_centered"] >= 1.0
    enc = load_encoder(out_dir / "encoder.pt")
    assert enc.num_leads == (1 if mode == "per_lead" else 12)
    # the training rows never include the reporting fold (fold = row % 5 here)
    with pytest.raises(FileExistsError):
        P.train(cfg, out_dir)


def test_train_refuses_without_metadata(tmp_path):
    cache = D.write_signal_cache(tmp_path / "s.f32", D.synthetic_signals(20, seed=2))
    cfg = P.PretrainConfig(arch="tiny", init="scratch", device="cpu", batch_size=4, epochs=2, warmup_epochs=1,
                           cache_path=str(cache), metadata_path=str(tmp_path / "none.parquet"), diag_batch=4)
    with pytest.raises(FileNotFoundError):
        P.train(cfg, tmp_path / "r")


def test_split_rows_are_fold_safe_and_disjoint():
    folds = np.arange(200) % 5
    cfg = P.PretrainConfig(arch="tiny", init="scratch", batch_size=8, outer_fold=3, seed=1, diag_batch=10)
    train, diag = P.split_rows(cfg, folds)
    assert not (folds[train] == 3).any() and not (folds[diag] == 3).any()
    assert not set(train.tolist()) & set(diag.tolist())
    assert len(diag) == 10 and len(train) == 160 - 10
