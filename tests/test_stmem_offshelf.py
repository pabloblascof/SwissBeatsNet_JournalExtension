"""S3.5: the off-the-shelf ST-MEM feature extractor (src/baselines/stmem_offshelf.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import yaml

from src.baselines import stmem_offshelf as S


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #


def _tone(freq, fs=250, n=2500, leads=12):
    t = np.arange(n) / fs
    return np.repeat(np.sin(2 * np.pi * freq * t)[:, None], leads, axis=1)


def test_preprocess_shape_and_joint_standardisation():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4096, 12)) * np.arange(1, 13)  # 10.24 s at 400 Hz, unequal lead scales
    y = S.preprocess_stmem(x, 400)
    assert y.shape == (2250, 12) and y.dtype == np.float32
    # standardised over leads and time jointly, not per lead
    assert abs(float(y.mean())) < 1e-5 and abs(float(y.std()) - 1.0) < 1e-4
    assert y[:, 11].std() > 3 * y[:, 0].std()


def test_short_record_is_zero_padded_symmetrically():
    rng = np.random.default_rng(1)
    y = S.preprocess_stmem(rng.standard_normal((2934, 12)), 400)  # 7.3 s -> 1833 samples
    left = (2250 - 1833) // 2
    assert np.all(y[:left] == 0) and np.all(y[left + 1833:] == 0)
    assert np.all(y[left:left + 1833].std(axis=0) > 0)
    valid = y[left:left + 1833]
    assert abs(float(valid.std()) - 1.0) < 1e-4


def test_band_is_067_to_40_hz():
    x = _tone(10.0) + _tone(80.0) + _tone(0.1)
    y = S.preprocess_stmem(x, 250)[250:-250, 0]
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), 1 / 250)
    at = lambda f: spec[np.argmin(np.abs(freqs - f))]
    assert at(80.0) < 0.01 * at(10.0)
    assert at(0.1) < 0.1 * at(10.0)


def test_nan_samples_do_not_propagate():
    x = np.random.default_rng(2).standard_normal((2500, 12))
    x[100:120, 3] = np.nan
    assert np.isfinite(S.preprocess_stmem(x, 250)).all()


# --------------------------------------------------------------------------- #
# Weights and pooling
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def model():
    if not any(S.CHUNK_DIR.glob("st_mem_vit_base_encoder.pth.part*")):
        pytest.skip("ST-MEM chunks not present")
    return S.load_stmem_encoder("cpu")


def test_released_weights_verified_and_strict(model):
    assert model.stmem_sha256 == S.WEIGHTS_SHA256
    assert model.pos_embedding.shape == (1, S.N_PATCHES + 2, S.EMB_DIM)
    assert len(model.lead_embeddings) == 12


def test_tokens_reproduce_stmem_forward_encoding(model):
    x = torch.randn(2, 2250, 12)
    tok = S.tokens(model, x)
    assert tok.shape == (2, 12, S.N_PATCHES + 2, S.EMB_DIM)
    ours = model.norm(tok[:, :, 1:-1, :].mean(dim=(1, 2)))
    ref = model.forward_encoding(x.permute(0, 2, 1))
    torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-4)


def test_encode_pools_per_lead(model):
    x = torch.randn(2, 2250, 12)
    out = S.encode(model, x)
    tok = S.tokens(model, x)
    assert out["cls"].shape == out["mean"].shape == (2, 12, 768)
    torch.testing.assert_close(out["cls"], model.norm(tok[:, :, 0, :]))
    torch.testing.assert_close(out["mean"][:, 5], model.norm(tok[:, 5, 1:-1, :].mean(dim=1)))
    # joint forward: changing one lead changes another lead's features
    x2 = x.clone()
    x2[:, :, 0] = torch.randn(2, 2250)
    assert not torch.allclose(S.encode(model, x2)["mean"][:, 1], out["mean"][:, 1])


def test_feature_cache_layout(tmp_path, model):
    """build_stmem_features writes what src.data.features.open_features reads."""
    from src.data.features import open_features

    n = 3
    sig = tmp_path / "sig.f32"
    arr = np.memmap(sig, dtype=np.float32, mode="w+", shape=(n, 2250, 12))
    arr[:] = np.random.default_rng(3).standard_normal((n, 2250, 12)).astype(np.float32)
    arr.flush()
    (tmp_path / "sig.f32.json").write_text(json.dumps(
        {"n": n, "shape": [n, 2250, 12], "records_sha256": "abc", "failed_rows": [2], "complete": True,
         "preproc": S.PREPROC_ID}))
    meta = S.build_stmem_features("enc", sig, out_dir=tmp_path / "feat" / "enc", device="cpu",
                                  batch_size=2, model=model)
    assert meta["complete"] and meta["failed_rows"] == [2] and meta["signal_records_sha256"] == "abc"
    f = open_features("enc", tmp_path / "feat")
    assert f["cls"].shape == (n, 12, 768)
    assert list(f["valid"]) == [True, True, False]
    assert np.all(f["mean"][2] == 0)
    ref = S.encode(model, torch.from_numpy(np.array(arr[:2])))
    np.testing.assert_allclose(f["mean"][:2], ref["mean"].numpy(), rtol=1e-4, atol=1e-4)


def test_configs_keep_the_anchor_head_recipe():
    anchor = yaml.safe_load(open(S.REPO_ROOT / "configs" / "anchor_rebaseline.yaml"))
    for name in ("stmem_offshelf", "stmem_offshelf_anchorband", "stmem_offshelf_sep"):
        cfg = yaml.safe_load(open(S.REPO_ROOT / "configs" / "baselines" / f"{name}.yaml"))
        assert cfg["task"] == "S3.5"
        assert cfg["head"] == anchor["head"] and cfg["eval"] == anchor["eval"]
        assert cfg["splits"] == anchor["splits"] and cfg["label_policy"] == anchor["label_policy"]
