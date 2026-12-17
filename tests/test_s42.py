"""S4.2 acceptance tests: synth_acq, adversary, and the pretrain wiring (CPU, tiny ST_MEM).

Load-bearing:

* ``test_draw_is_independent_of_data`` -- the whole argument of S4.2 is that
  the synthetic factor carries no cohort or label information; the draw must
  not depend on the record.
* ``test_restandardise_matches_input_moments`` and ``test_padding_stays_zero``
  -- the augmentation must not leak duration through the padded region and
  must leave the encoder's input distribution as the anchor made it.
* ``test_grl_flips_and_scales`` -- gradient reversal is what makes it an
  adversary and not a multi-task head.
* ``test_anchor_cleaning_operator_matches_neurokit`` and
  ``test_family_matches_p1_after_anchor_cleaning`` -- the family is "P1's
  perturbation as the anchor's cleaning delivers it to the encoder", asserted
  against ``nk.ecg_clean`` itself and, on real SaMi-Trop records, against the
  P1 cells run through the real preprocessing.
* ``test_one_step_decreases_loss_each_arm`` -- the three arms train;
  ``test_adversary_ce_rises_for_encoder_at_constant_lambda`` -- the reversed
  gradient actually reaches the encoder.
* ``test_existing_config_sha_unchanged`` -- adding the adversarial fields
  must not re-hash the S4.1 configs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.objectives import adversary as ADV
from src.objectives import data as D
from src.objectives import pretrain as P
from src.objectives import synth_acq as SA
from src.objectives.model import TINY_ARCH, build_encoder, encode_per_lead_tokens, load_encoder

torch.set_num_threads(2)
B, LEADS, SEQ = 6, 12, 2250
WFDB_ROOT = Path(__file__).resolve().parents[1] / "data" / "wfdb"
SAMITROP = WFDB_ROOT / "samitrop"
needs_samitrop = pytest.mark.skipif(not SAMITROP.exists(), reason="data/wfdb/samitrop not present")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def tiny(mode: str = "per_lead", seed: int = 0):
    return build_encoder(mode, "scratch", arch=TINY_ARCH, seed=seed)


def anchor_like_batch(n: int = B, seed: int = 0, pad: bool = True) -> torch.Tensor:
    """Standardised per lead, then symmetrically zero-padded for the first half
    of the records (the 7.3 s CODE/SaMi layout: ~1833 samples of signal)."""
    sig = torch.from_numpy(D.synthetic_signals(n, seed=seed)).transpose(1, 2).clone()  # [n, 12, 2250]
    if pad:
        for i in range(n // 2):
            core = sig[i, :, :1833]
            core = (core - core.mean(1, keepdim=True)) / core.std(1, keepdim=True)
            sig[i] = 0.0
            sig[i, :, 208 : 208 + 1833] = core
        for i in range(n // 2, n):
            sig[i] = (sig[i] - sig[i].mean(1, keepdim=True)) / sig[i].std(1, keepdim=True)
    else:
        sig = (sig - sig.mean(2, keepdim=True)) / sig.std(2, keepdim=True)
    return sig.float()


@pytest.fixture
def x():
    return anchor_like_batch()


# --------------------------------------------------------------------------
# synth_acq
# --------------------------------------------------------------------------


def test_family_layout():
    assert SA.CLASSES[0] == "identity" and SA.N_CLASSES == 8
    assert set(SA.TRANSFORMS) == set(SA.CLASSES[1:])
    # every class names its P1 cell or says (None) that the cell has no post-preprocessing analogue
    assert set(SA.P1_CORRESPONDENCE) == set(SA.CLASSES)
    assert {n for n in SA.CLASSES[1:] if SA.P1_CORRESPONDENCE[n] is None} == {"bandwidth_reduction"}
    assert SA.CLEANED == {"baseline_wander", "emg_burst", "powerline_50", "powerline_60"}
    assert SA.CLEANED.isdisjoint(SA.KEEP_SCALE)
    fam = SA.describe_family()
    assert set(SA.CLASSES) <= set(fam)
    for name in SA.CLASSES:
        assert fam[name]["cleaned"] == (name in SA.CLEANED)
        assert fam[name]["p1"] == SA.P1_CORRESPONDENCE[name]
    assert "nk.ecg_clean" in fam["_common"]["cleaning"] and "after nk.ecg_clean" in fam["_common"]["defined_on"]
    assert SA.tier_of(torch.tensor([0.0, 0.34, 0.99, 1.0])).tolist() == [1, 2, 3, 3]


@pytest.mark.parametrize("name", SA.CLASSES)
def test_each_transform_preserves_shape_dtype_and_changes_signal(name, x):
    gen = torch.Generator().manual_seed(0)
    for sev in (0.0, 0.5, 1.0):
        y = SA.apply_transform(name, x, torch.full((B,), sev), gen)
        assert y.shape == x.shape and y.dtype == torch.float32
        assert torch.isfinite(y).all()
        if name == "identity":
            assert torch.equal(y, x)
        else:
            per_record = (y - x).abs().amax(dim=(1, 2))
            assert (per_record > 1e-4).all(), (name, sev, per_record)


def test_severity_orders_the_perturbation(x):
    """Higher severity = a bigger departure from the input for the noise classes."""
    for name in ("baseline_wander", "emg_burst", "powerline_50", "powerline_60"):
        lo = SA.apply_transform(name, x, torch.zeros(B), torch.Generator().manual_seed(1))
        hi = SA.apply_transform(name, x, torch.ones(B), torch.Generator().manual_seed(1))
        assert ((hi - x) ** 2).mean() > ((lo - x) ** 2).mean(), name


def test_powerline_snr_and_single_tone(x):
    """Before re-standardisation the added tone meets the SNR at the fundamental only."""
    m = SA.support_mask(x)
    y = SA.powerline_50(x, torch.zeros(B), m, torch.Generator().manual_seed(0))  # tier 1: 30 dB
    d = (y - x)[0, 0]
    p_x = SA.signal_power(x, m)[0]
    snr = 10 * math.log10(float(p_x) / float((d[m[0, 0]] ** 2).mean()))
    assert abs(snr - 30.0) < 0.5
    spec = torch.fft.rfft(d).abs()
    freqs = torch.fft.rfftfreq(SEQ, 1 / SA.FS)
    peak = freqs[spec.argmax()]
    assert abs(float(peak) - 50.0) < 0.2
    # no energy at the 2nd/3rd harmonic
    assert spec[(freqs > 95) & (freqs < 105)].max() < 1e-2 * spec.max()


def test_bandwidth_reduction_is_low_pass(x):
    m = SA.support_mask(x)
    assert SA.BANDWIDTH_CUTOFF_HZ == (30.0, 25.0, 20.0)
    y = SA.bandwidth_reduction(x, torch.ones(B), m, None)  # tier 3: 20 Hz cut-off
    spec = torch.fft.rfft(y[B - 1, 0]).abs()
    freqs = torch.fft.rfftfreq(SEQ, 1 / SA.FS)
    assert spec[freqs > 20.5].max() < 1e-3
    assert spec[freqs < 19.5].max() > 1e-1
    y1 = SA.bandwidth_reduction(x, torch.zeros(B), m, None)  # tier 1: 30 Hz
    spec1 = torch.fft.rfft(y1[B - 1, 0]).abs()
    assert spec1[freqs > 30.5].max() < 1e-3 and spec1[(freqs > 21) & (freqs < 29)].max() > 1e-1


def test_anchor_cleaning_operator_matches_neurokit():
    """The dense operator is ``nk.ecg_clean(., 250)`` itself, including the
    zero-phase edge handling; the batched cleaner applies it per support."""
    import neurokit2 as nk

    rng = np.random.default_rng(0)
    for n in (1833, 300):
        L = SA.anchor_clean_operator(n)
        v = rng.standard_normal(n) + np.sin(np.arange(n) * 0.01)
        assert np.abs(L @ v - nk.ecg_clean(v, sampling_rate=250)).max() < 1e-9
    with pytest.raises(ValueError):
        SA.anchor_clean_operator(8)
    # a 50 Hz tone is nulled by the moving average except for the high-pass edge transient
    t = np.arange(1833) / SA.FS
    tone = np.sin(2 * np.pi * 50 * t + 0.4)
    res = SA.anchor_clean_operator(1833) @ tone
    assert (res ** 2).sum() / (tone ** 2).sum() < 0.1  # measured 4.4%
    spec = np.abs(np.fft.rfft(res)) ** 2
    freqs = np.fft.rfftfreq(1833, 1 / SA.FS)
    assert spec[freqs < 2].sum() > 0.9 * spec.sum()  # what survives is the high-pass transient, not the tone
    assert spec[(freqs > 49) & (freqs < 51)].sum() < 1e-3 * spec.sum()
    # batched: two support layouts in one batch equal the per-row operator, padding stays zero
    cleaner = SA.AnchorCleaning(max_cached=2)
    xb = anchor_like_batch()
    m = SA.support_mask(xb)
    d = torch.randn_like(xb) * m
    out = cleaner(d, m)
    first, length = SA.support_bounds(m)
    assert first.tolist()[:3] == [208] * 3 and length.tolist()[:3] == [1833] * 3 and length[-1] == SEQ
    for i in (0, B - 1):
        f, n = int(first[i]), int(length[i])
        ref = torch.from_numpy(SA.anchor_clean_operator(n)).float() @ d[i, :, f : f + n].T
        assert torch.allclose(out[i, :, f : f + n], ref.T, atol=1e-4)
    assert (out[: B // 2, :, :208] == 0).all() and (out[: B // 2, :, 208 + 1833 :] == 0).all()
    assert len(cleaner._ops) == 2
    cleaner.operator(300, "cpu")
    assert len(cleaner._ops) == 2  # oldest evicted
    # apply_transform(clean=False) is the pre-cleaning family; cleaning shrinks a low-frequency wander
    lo = SA.apply_transform("baseline_wander", xb, torch.ones(B), torch.Generator().manual_seed(0), clean=False)
    hi = SA.apply_transform("baseline_wander", xb, torch.ones(B), torch.Generator().manual_seed(0), clean=cleaner)
    assert ((hi - xb) ** 2).mean() < 0.2 * ((lo - xb) ** 2).mean()


def _rel_delta_energy(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    m = SA.support_mask(x)
    d = (y - x) * m
    return (d ** 2).sum(dim=(1, 2)) / ((x * m) ** 2).sum(dim=(1, 2))


@needs_samitrop
def test_family_matches_p1_after_anchor_cleaning():
    """On real records: each P1 cell at tier 3, run through the *real* anchor
    preprocessing (``src.data.signals.preprocess_array``), delivers a relative
    perturbation energy that the family's class at severity 1 matches within a
    stated factor; and every class is a real change on preprocessed signals.

    Factors (mean over records; measured on 8 SaMi-Trop records, P1 / family):
    baseline_wander 1.3, emg_burst 2.1 -- allowed [1/4, 4]; powerline 4.8 (50 Hz)
    and 10 (60 Hz), allowed [1/4, 25]: P1's tone is set against the *raw*
    record power, its 2nd harmonic survives the Fourier resampling and adds its
    own high-pass edge transient, and the resampling of a non-integer number of
    cycles rings at the edges -- all edge transients of the same kind the family
    reproduces, larger. lead_dropout is exact (1/4 of the energy for 3 of 12
    leads). calibration's P1 cell is 0 after the z-score (documented exception)
    and resample's is ~0 (the reason bandwidth_reduction was redefined).
    """
    from src.compass import p1_runner as R
    from src.data import signals as S

    recs = sorted(p.stem for p in SAMITROP.glob("*.hea"))[:6]
    clean = [S.preprocess_record(WFDB_ROOT, f"samitrop/{r}") for r in recs]
    raw = [R.load_raw(WFDB_ROOT, f"samitrop/{r}") for r in recs]
    xc = torch.from_numpy(np.stack(clean)).transpose(1, 2).contiguous().float()
    n = len(recs)

    def p1_energy(cell: str) -> float:
        vals = []
        for (x, fs), r, c in zip(raw, recs, clean):
            y = R.corrupt_one(x, fs, f"samitrop/{r}", cell, 3)
            yp = torch.from_numpy(S.preprocess_array(y, fs)).T[None].float()
            vals.append(float(_rel_delta_energy(yp, torch.from_numpy(c).T[None].float())))
        return float(np.mean(vals))

    bounds = {"baseline_wander": (0.25, 4.0), "emg_burst": (0.25, 4.0),
              "powerline_50": (0.25, 25.0), "powerline_60": (0.25, 25.0), "lead_dropout": (0.99, 1.01)}
    for name in SA.CLASSES[1:]:
        fam = _rel_delta_energy(SA.apply_transform(name, xc, torch.ones(n), torch.Generator().manual_seed(0)), xc)
        assert float(fam.mean()) > 1e-4, (name, fam)  # a real change on real preprocessed signals
        if name == "bandwidth_reduction":
            assert float(fam.min()) > 5e-3
            continue
        p1 = p1_energy(SA.P1_CORRESPONDENCE[name])
        if name == "calibration_scale":
            assert p1 < 1e-12  # the z-score absorbs the gain: documented as the exception
            continue
        lo, hi = bounds[name]
        ratio = p1 / float(fam.mean())
        assert lo <= ratio <= hi, (name, p1, float(fam.mean()), ratio)
    assert p1_energy("resample") < 1e-4  # nothing survives the anchor's cleaning: no analogue


def test_lead_dropout_zeros_k_leads(x):
    for sev, k in ((0.0, 1), (0.5, 2), (1.0, 3)):
        y = SA.apply_transform("lead_dropout", x, torch.full((B,), sev), torch.Generator().manual_seed(0))
        zero_leads = (y.abs().amax(2) == 0).sum(1)
        assert (zero_leads == k).all(), (sev, zero_leads)
    # the surviving leads are untouched
    y = SA.apply_transform("lead_dropout", x, torch.zeros(B), torch.Generator().manual_seed(0))
    alive = y.abs().amax(2) > 0
    assert torch.allclose(y[alive], x[alive], atol=1e-5)


def test_calibration_keeps_gain(x):
    y = SA.apply_transform("calibration_scale", x, torch.zeros(B), torch.Generator().manual_seed(0))
    ratio = y[:, :, 500] / x[:, :, 500]
    # tier 1: one global gain in [0.9, 1.1] per record, identical on every lead
    assert (ratio.std(1) < 1e-4).all()
    assert ((ratio - 1).abs() <= 0.1 + 1e-5).all()
    y3 = SA.apply_transform("calibration_scale", x, torch.ones(B), torch.Generator().manual_seed(0))
    ratio3 = y3[:, :, 500] / x[:, :, 500]
    assert (ratio3.std(1) > 1e-3).all()  # per-lead above 2/3


def test_restandardise_matches_input_moments(x):
    m = SA.support_mask(x)
    mx, sx = SA.lead_moments(x, m)
    for name in ("baseline_wander", "emg_burst", "powerline_60", "bandwidth_reduction"):
        y = SA.apply_transform(name, x, torch.full((B,), 0.7), torch.Generator().manual_seed(0))
        my, sy = SA.lead_moments(y, m)
        assert torch.allclose(my, mx, atol=1e-4), name
        assert torch.allclose(sy, sx, atol=1e-3), name


def test_padding_stays_zero_and_support_detected(x):
    m = SA.support_mask(x)
    assert m.shape == (B, 1, SEQ)
    assert m[0, 0].sum() == 1833 and m[B - 1, 0].all()
    for name in SA.CLASSES[1:]:
        y = SA.apply_transform(name, x, torch.full((B,), 0.9), torch.Generator().manual_seed(2))
        assert (y[:, :, :208][: B // 2] == 0).all() and (y[:, :, 208 + 1833 :][: B // 2] == 0).all(), name
    # the all-zero record does not blow up
    z = torch.zeros(2, 12, SEQ)
    for name in SA.CLASSES[1:]:
        assert torch.isfinite(SA.apply_transform(name, z, torch.ones(2), torch.Generator().manual_seed(0))).all()


def test_draw_is_independent_of_data():
    s = SA.SynthAcq(seed=3, device="cpu")
    ids1, sev1 = s.draw(1000)
    assert ids1.dtype == torch.long and ids1.min() >= 0 and ids1.max() < SA.N_CLASSES
    assert 0 <= sev1.min() and sev1.max() <= 1
    counts = torch.bincount(ids1, minlength=SA.N_CLASSES).float() / 1000
    assert (counts > 0.07).all() and (counts < 0.19).all()  # uniform-ish over 8 classes
    # same seed -> same draw; the data never enters the draw
    s2 = SA.SynthAcq(seed=3, device="cpu")
    ids2, sev2 = s2.draw(1000)
    assert torch.equal(ids1, ids2) and torch.equal(sev1, sev2)
    s0 = SA.SynthAcq(seed=0, device="cpu", aug_prob=0.0)
    assert (s0.draw(50).ids == 0).all()
    with pytest.raises(ValueError):
        SA.SynthAcq(aug_prob=1.5)


def test_synth_call_returns_ids_and_identity_rows_bit_exact(x):
    s = SA.SynthAcq(seed=0, device="cpu", aug_prob=0.5)
    xs = x.repeat(4, 1, 1)
    y, ids = s(xs)
    assert y.shape == xs.shape and ids.shape == (xs.shape[0],)
    assert (ids == 0).any() and (ids != 0).any()
    assert torch.equal(y[ids == 0], xs[ids == 0])
    assert not torch.allclose(y[ids != 0], xs[ids != 0], atol=1e-4)


# --------------------------------------------------------------------------
# adversary
# --------------------------------------------------------------------------


def test_grl_flips_and_scales():
    w = torch.randn(5, requires_grad=True)
    for lam in (0.0, 0.3, 1.0):
        w.grad = None
        (ADV.grad_reverse(w, lam) * torch.arange(5.0)).sum().backward()
        assert torch.allclose(w.grad, -lam * torch.arange(5.0))
    # forward is the identity
    assert torch.equal(ADV.grad_reverse(w, 0.7).detach(), w.detach())


def test_lambda_schedules():
    assert ADV.lambda_at("dann", 0.0) == 0.0
    assert ADV.lambda_at("dann", 1.0) == pytest.approx(2 / (1 + math.exp(-10)) - 1)
    assert 0 < ADV.lambda_at("dann", 0.1) < ADV.lambda_at("dann", 0.5) < 1
    assert ADV.lambda_at("constant", 0.0, 0.4) == 0.4 and ADV.lambda_at("dann", 1.0, 2.0) > 1.9
    with pytest.raises(ValueError):
        ADV.lambda_at("linear", 0.5)


def test_targets_from_metadata():
    df = pd.DataFrame({
        "source": ["CODE-15%", "PTB-XL", "SaMi-Trop", "CODE-15%"],
        "fs": [400, 500, 400, 400],
        "duration_s": [7.3, 10.0, 10.2, 9.0],
    })
    assert ADV.metadata_targets(df, "adv_cohort").tolist() == [0, 1, 2, 0]
    assert ADV.metadata_targets(df, "adv_acquisition").tolist() == [0, 5, 2, 1]
    assert ADV.ACQ_CLASSES[5] == "500Hz_>=10s" and len(ADV.ACQ_CLASSES) == 6
    assert ADV.target_classes("adv_synth", SA.N_CLASSES) == SA.CLASSES
    with pytest.raises(ValueError):
        ADV.source_targets(["Nope"])
    with pytest.raises(ValueError):
        ADV.acquisition_targets([250], [10.0])
    with pytest.raises(ValueError):
        ADV.metadata_targets(df, "adv_synth")
    assert ADV.chance_level(np.array([0, 0, 1, 2])) == pytest.approx(1 / 3)


def test_adversary_loss_reverses_encoder_gradient():
    """The head's gradient descends the CE; the feature gradient is its negative
    (times lambda), so the encoder ascends it."""
    head = ADV.AdversaryHead(3, in_dim=16, hidden=8)
    feats = torch.randn(10, 16, requires_grad=True)
    t = torch.randint(0, 3, (10,))
    loss, acc, logits = ADV.adversary_loss(head, feats, t, 1.0)
    loss.backward()
    g_rev = feats.grad.clone()
    feats.grad = None
    loss2, _, _ = ADV.adversary_loss(head, feats, t, 0.0)
    assert float(loss2) == pytest.approx(float(loss))
    # plain (non-reversed) gradient through the same head
    torch.nn.functional.cross_entropy(head(feats), t).backward()
    assert torch.allclose(feats.grad, -g_rev, atol=1e-6)
    assert 0.0 <= float(acc) <= 1.0 and logits.shape == (10, 3)
    with pytest.raises(ValueError):
        ADV.AdversaryHead(1)


def test_pooled_representation_layout(x):
    enc = tiny("per_lead").eval()
    tok = encode_per_lead_tokens(enc, x, 0.9).tokens
    pooled = ADV.pooled_representation(tok)
    assert pooled.shape == (B, TINY_ARCH["embed_dim"])
    assert torch.allclose(pooled, tok.mean(dim=(1, 2)))


# --------------------------------------------------------------------------
# pretrain wiring
# --------------------------------------------------------------------------


def adv_cfg(objective: str, **kw) -> P.PretrainConfig:
    base = dict(objective=objective, encoder_mode="per_lead", arch="tiny", init="scratch", beta=0.0,
                base_objective="none", adv_weight=0.1, adv_lambda_schedule="dann", device="cpu", amp=False)
    base.update(kw)
    return P.PretrainConfig(**base)


def test_config_validation():
    for name in ADV.ADV_OBJECTIVES:
        c = adv_cfg(name)
        c.validate()
        assert c.adversarial and c.align_objective == "none"
        assert set(P.ADVERSARIAL_FIELDS) <= set(c.scientific())
        assert "probe_batch" in c.runtime()
    c = adv_cfg("adv_synth", base_objective="mse_align", beta=0.25)
    c.validate()
    assert c.align_objective == "mse_align" and P.make_beta_schedule(c)(3) == 0.25
    for bad in (dict(base_objective="cross_lead_predictive"), dict(beta=0.5), dict(adv_lambda_schedule="x"),
                dict(adv_weight=-1), dict(aug_prob=2), dict(recon_target="x")):
        with pytest.raises(ValueError):
            adv_cfg("adv_synth", **bad).validate()
    with pytest.raises(ValueError):
        P.PretrainConfig(objective="adversarial").validate()
    assert adv_cfg("adv_cohort", name="adv_cohort").default_run_id() == "adv_cohort_per_lead_b0_w0.1_dann_f0_s0"
    # the S4.2 sweep dimensions must not collide on disk
    ids = {adv_cfg("adv_synth", name="adv_synth", adv_weight=w, adv_lambda_schedule=sch).default_run_id()
           for w in (0.03, 0.1, 0.3) for sch in ("dann", "constant")}
    assert len(ids) == 6
    assert adv_cfg("adv_synth", name="adv_synth", recon_target="clean").default_run_id().endswith("_dann_rc_f0_s0")
    assert P.PretrainConfig(name="mse_align", objective="mse_align", beta=0.25).default_run_id() == "mse_align_per_lead_b0.25_f0_s0"


def test_existing_config_sha_unchanged():
    """The S4.1 hashes must not move: the adversarial fields are hashed only for S4.2 arms."""
    c = P.PretrainConfig(objective="mse_align", beta=0.25)
    assert not set(P.ADVERSARIAL_FIELDS) & set(c.scientific())
    a = adv_cfg("adv_synth", adv_weight=0.1)
    b = adv_cfg("adv_synth", adv_weight=0.3)
    assert P.config_sha(a) != P.config_sha(b)
    assert P.config_sha(a) == P.config_sha(adv_cfg("adv_synth", adv_weight=0.1, device="cuda:1", probe_batch=5))


def test_configs_on_disk():
    for n in ADV.ADV_OBJECTIVES:
        cfg = P.load_config(P.CONFIG_DIR / f"{n}.yaml", seed=2, outer_fold=1)
        assert cfg.objective == n and cfg.arch == "anchor" and cfg.adv_lambda_schedule == "dann"
        assert cfg.base_objective == "none" and cfg.beta == 0.0 and cfg.adv_weight == 0.1
    assert P.load_config(P.CONFIG_DIR / "adv_synth.yaml").aug_prob == pytest.approx(7 / 8)


def _targets_for(objective: str, n: int) -> torch.Tensor | None:
    if objective == "adv_synth":
        return None
    k = 3 if objective == "adv_cohort" else 6
    return torch.arange(n) % k


@pytest.mark.parametrize("objective", ADV.ADV_OBJECTIVES)
def test_one_step_decreases_loss_each_arm(objective, x):
    cfg = adv_cfg(objective)
    enc = tiny("per_lead")
    aux = P.build_aux(cfg, TINY_ARCH)
    assert "adversary" in aux and aux["adversary"].n_classes == P.adversary_n_classes(cfg)
    synth = P.build_synth(cfg, "cpu")
    assert (synth is not None) == (objective == "adv_synth")
    params = list(enc.parameters()) + list(aux.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    t = _targets_for(objective, B)

    def step(progress):
        torch.manual_seed(0)
        if synth is not None:
            synth.gen.manual_seed(0)
        return P.objective_step(cfg, enc, aux, x, 0.0, torch.Generator().manual_seed(0),
                                targets=t, progress=progress, synth=synth)

    loss0, comps0 = step(0.0)
    assert {"recon", "align", "adv", "adv_acc", "adv_lambda"} <= set(comps0)
    assert comps0["adv_lambda"] == 0.0 and 0 <= comps0["adv_acc"] <= 1
    opt.zero_grad()
    loss0.backward()
    assert aux["adversary"].net[0].weight.grad.abs().sum() > 0
    assert enc.encoder.block0.attn.fn.to_qkv.weight.grad.abs().sum() > 0
    opt.step()
    loss1, comps1 = step(0.0)
    assert float(loss1) < float(loss0), (objective, float(loss0), float(loss1))
    assert abs(float(loss1) - (comps1["recon"] + cfg.adv_weight * comps1["adv"])) < 1e-5
    # at full lambda the adversarial term reaches the encoder with the reversed sign
    loss_l, comps_l = step(1.0)
    assert comps_l["adv_lambda"] > 0.99
    if objective == "adv_synth":
        assert "aug_frac" in comps_l
    with pytest.raises(ValueError):
        P.objective_step(cfg, enc, aux, x, 0.0, torch.Generator(), targets=None, synth=None)


def test_adversary_ce_rises_for_encoder_at_constant_lambda(x):
    """With the head frozen and lambda constant at 1, descending the total
    loss makes the encoder *ascend* the adversary's cross-entropy."""
    cfg = adv_cfg("adv_cohort", adv_lambda_schedule="constant", adv_lambda=1.0)
    enc = tiny("per_lead")
    head = P.build_aux(cfg, TINY_ARCH)["adversary"]
    t = torch.arange(B) % 3
    # let the head read the (fixed) encoder first so there is something to erase
    opt_h = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(30):
        torch.manual_seed(0)
        tok = encode_per_lead_tokens(enc, x, cfg.mask_ratio).tokens.detach()
        loss, _, _ = ADV.adversary_loss(head, ADV.pooled_representation(tok), t, 0.0)
        opt_h.zero_grad(); loss.backward(); opt_h.step()
    for p in head.parameters():
        p.requires_grad_(False)
    opt_e = torch.optim.SGD(enc.parameters(), lr=0.05)

    def ce():
        torch.manual_seed(0)
        tok = encode_per_lead_tokens(enc, x, cfg.mask_ratio).tokens
        return ADV.adversary_loss(head, ADV.pooled_representation(tok), t, ADV.lambda_at("constant", 0.0, 1.0))

    ce0, _, _ = ce()
    for _ in range(5):
        loss, _, _ = ce()
        opt_e.zero_grad(); loss.backward(); opt_e.step()
    ce1, _, _ = ce()
    assert float(ce1) > float(ce0) + 1e-3, (float(ce0), float(ce1))


def test_adversary_gradient_sign_on_encoder(x):
    """With the reconstruction held out, the encoder's gradient from the
    adversarial term at lambda = 1 is the negative of the head-descending one."""
    cfg = adv_cfg("adv_cohort", adv_lambda_schedule="constant", adv_lambda=1.0)
    enc = tiny("per_lead")
    head = P.build_aux(cfg, TINY_ARCH)["adversary"]
    t = torch.arange(B) % 3
    w = enc.encoder.block0.attn.fn.to_qkv.weight

    def grad_with(lam):
        torch.manual_seed(0)
        w.grad = None
        tok = encode_per_lead_tokens(enc, x, cfg.mask_ratio).tokens
        loss, _, _ = ADV.adversary_loss(head, ADV.pooled_representation(tok), t, lam)
        loss.backward()
        return w.grad.clone()

    assert torch.allclose(grad_with(1.0), -grad_with(-1.0), atol=1e-6)


def write_meta(path: Path, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    source = rng.choice(ADV.SOURCE_CLASSES, size=n, p=[0.6, 0.3, 0.1])
    fs = np.where(source == "PTB-XL", 500, 400)
    dur = np.where(source == "PTB-XL", 10.0, rng.choice([7.3, 10.2], size=n))
    df = pd.DataFrame({"source": source, "fs": fs, "duration_s": dur, "outer_fold": np.arange(n) % 5})
    df.to_parquet(path)
    return df


@pytest.mark.parametrize("objective", ADV.ADV_OBJECTIVES)
def test_train_end_to_end_each_arm(objective, tmp_path):
    n = 80
    cache = D.write_signal_cache(tmp_path / "signals_250hz.f32", anchor_like_batch(n, seed=1).transpose(1, 2).numpy())
    meta = write_meta(tmp_path / "metadata.parquet", n)
    cfg = adv_cfg(objective, name=f"t_{objective}", epochs=2, warmup_epochs=1, batch_size=8, max_steps=3,
                  diag_batch=8, probe_batch=16, probe_bootstrap=20, cache_path=str(cache),
                  metadata_path=str(tmp_path / "metadata.parquet"), outer_fold=0, seed=0)
    out_dir = tmp_path / "run"
    summary = P.train(cfg, out_dir)
    for f in ("encoder.pt", "aux.pt", "config.yaml", "train_log.jsonl", "run.json", "diagnostics.json"):
        assert (out_dir / f).exists(), f
    lines = [json.loads(l) for l in (out_dir / "train_log.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and {"loss", "recon", "align", "adv", "adv_acc", "adv_lambda"} <= set(lines[0])
    assert lines[0]["adv_lambda"] == 0.0 and lines[-1]["adv_lambda"] > lines[0]["adv_lambda"]
    diag = json.loads((out_dir / "diagnostics.json").read_text())
    for phase in ("init", "final"):
        a = diag[phase]["adversary"]
        assert a["target"] == objective and 0 <= a["balanced_accuracy@train_mask_ratio"] <= 1
        assert 0 <= a["balanced_accuracy@mask_ratio_0"] <= 1 and a["chance"] > 0
        assert not [k for k in a if k.startswith("accuracy@")]  # only metrics.py's balanced accuracy
        pr = diag[phase]["provenance_probe"]
        assert "skipped" not in pr and pr["target"] == "source"
        assert pr["pooled"] is not None and 0 <= pr["pooled"]["balanced_accuracy"] <= 1
        assert pr["cls_lead_mean"]["chance_majority"] > 0
    # 64 pool rows outside fold 0, 6 diagnostic rows, probe = min(16, 58 // 5)
    n_pool = int((meta["outer_fold"] != 0).sum())
    n_diag = min(cfg.diag_batch, n_pool // 10)
    assert summary["n_diag_rows"] == n_diag
    assert summary["n_probe_rows"] == min(cfg.probe_batch, (n_pool - n_diag) // 5) == 11
    assert summary["n_train_rows"] == n_pool - n_diag - 11 and summary["adv_weight"] == 0.1
    assert summary["adversary_classes"] == list(ADV.target_classes(objective, SA.N_CLASSES))
    aux = torch.load(out_dir / "aux.pt", weights_only=False)
    assert "adversary" in aux
    enc = load_encoder(out_dir / "encoder.pt")
    assert enc.num_leads == 1
    payload = torch.load(out_dir / "encoder.pt", weights_only=False)
    assert payload["objective"] == objective


def test_adversary_diagnostics_leave_global_rng_untouched(x):
    cfg = adv_cfg("adv_synth")
    enc = tiny("per_lead")
    aux = P.build_aux(cfg, TINY_ARCH)
    synth_eval = P.build_synth(cfg, "cpu", seed_offset=1)
    torch.manual_seed(123)
    before = torch.get_rng_state().clone()
    d1 = P.adversary_diagnostics(cfg, enc, aux, x, None, synth_eval)
    assert torch.equal(torch.get_rng_state(), before)
    d2 = P.adversary_diagnostics(cfg, enc, aux, x, None, synth_eval)
    assert d1 == d2 and set(d1) >= {"balanced_accuracy@train_mask_ratio", "balanced_accuracy@mask_ratio_0", "chance"}


@needs_cuda
@pytest.mark.parametrize("objective", ADV.ADV_OBJECTIVES)
def test_train_bf16_smoke_each_arm(objective, tmp_path):
    """bf16 autocast on the GPU: the arms run, the cleaning matmul stays fp32, losses are finite."""
    n = 40
    cache = D.write_signal_cache(tmp_path / "signals_250hz.f32", anchor_like_batch(n, seed=3).transpose(1, 2).numpy())
    write_meta(tmp_path / "metadata.parquet", n)
    cfg = adv_cfg(objective, name=f"g_{objective}", epochs=2, warmup_epochs=1, batch_size=8, max_steps=3,
                  diag_batch=4, probe_batch=8, probe_bootstrap=10, cache_path=str(cache),
                  metadata_path=str(tmp_path / "metadata.parquet"), device="cuda:0", amp=True)
    summary = P.train(cfg, tmp_path / "run")
    assert summary["amp_bf16"] is True and summary["steps"] == 3
    lines = [json.loads(l) for l in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    assert all(math.isfinite(l["loss"]) and math.isfinite(l["adv"]) for l in lines)


def test_negative_arms_need_metadata(tmp_path):
    cache = D.write_signal_cache(tmp_path / "s.f32", D.synthetic_signals(40, seed=2))
    for objective in ("adv_cohort", "adv_acquisition"):
        cfg = adv_cfg(objective, epochs=2, warmup_epochs=1, batch_size=4, max_steps=1, diag_batch=4,
                      cache_path=str(cache), metadata_path=str(tmp_path / "none.parquet"), smoke_folds=True)
        with pytest.raises(FileNotFoundError, match="targets"):
            P.train(cfg, tmp_path / f"r_{objective}")
    # adv_synth runs without metadata (probe skipped, adversary diagnostics present)
    cfg = adv_cfg("adv_synth", epochs=2, warmup_epochs=1, batch_size=4, max_steps=1, diag_batch=4,
                  probe_batch=4, cache_path=str(cache), metadata_path=str(tmp_path / "none.parquet"), smoke_folds=True)
    P.train(cfg, tmp_path / "r_synth")
    diag = json.loads((tmp_path / "r_synth" / "diagnostics.json").read_text())
    assert "skipped" in diag["final"]["provenance_probe"]
    assert diag["final"]["adversary"]["n"] == min(4, 32 // 10)  # diag batch capped at a tenth of the pool


def test_dataset_targets_reach_the_collate(tmp_path):
    n = 12
    cache = D.write_signal_cache(tmp_path / "s.f32", D.synthetic_signals(n, seed=0))
    ds = D.SignalCacheDataset(cache)
    assert len(ds[0]) == 2
    ds.set_targets(np.arange(n) % 3)
    xi, idx, t = ds[4]
    assert idx == 4 and t == 1 and xi.shape == (12, 2250)
    loader = D.make_loader(ds, np.arange(n), 4, seed=0)
    batch = next(iter(loader))
    assert len(batch) == 3 and batch[2].dtype == torch.int64
    assert torch.equal(batch[2], batch[1] % 3)
    with pytest.raises(ValueError):
        ds.set_targets(np.arange(n + 1))
    ds.set_targets(None)
    assert len(ds[0]) == 2


def test_carve_probe_rows():
    cfg = P.PretrainConfig(arch="tiny", init="scratch", batch_size=8, probe_batch=10, seed=0)
    train = np.arange(100)
    tr, pr = P.carve_probe_rows(train, cfg)
    assert len(pr) == 10 and len(tr) == 90 and not set(tr) & set(pr)
    tr2, pr2 = P.carve_probe_rows(train, cfg)
    assert np.array_equal(pr, pr2)
    big = P.PretrainConfig(arch="tiny", init="scratch", batch_size=8, probe_batch=1000, seed=0)
    _, pr3 = P.carve_probe_rows(train, big)
    assert len(pr3) == 20  # at most a fifth
    with pytest.raises(ValueError):
        P.carve_probe_rows(np.arange(9), P.PretrainConfig(arch="tiny", init="scratch", batch_size=9, probe_batch=1))
