"""Tests for ``src.models.anchor``.

Fast tests use a random-init encoder on CPU. The one slow test streams the
1.3 GB ``good_disco`` checkpoint from NFS, verifies its sha256 against the
manifest (writing the manifest on first run), and checks the weight-sharing
invariant. Set ``SBN_SKIP_SLOW=1`` to skip it. (No ``slow`` pytest marker:
none is registered in this repo, and an unregistered one only warns.)
"""

from __future__ import annotations

import json
import os
import sys

import pytest
import torch

from src.models import anchor as A

torch.manual_seed(0)

#: Anchor geometry (45 patches + 2 SEP = 47 tokens), tiny width: enough to
#: exercise the loading and layout code on CPU in well under a second.
TINY_ARCH = dict(
    seq_len=2250, patch_size=50, embed_dim=32, depth=1, num_heads=2,
    decoder_embed_dim=32, decoder_depth=1, decoder_num_heads=2, mlp_ratio=2,
)


@pytest.fixture(scope="module")
def encoder():
    enc = A.build_anchor_st_mem().eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


def test_architecture_matches_anchor(encoder):
    """``main_mm_mae_stripped.init_model`` with the vit_base configs."""
    assert encoder.num_leads == 1
    assert encoder.patch_size == 50
    assert encoder.num_patches == 45
    assert encoder.encoder.width == 768
    assert encoder.encoder.depth == 12
    assert len(encoder.decoder_blocks) == 4
    assert encoder.to_decoder_embedding.out_features == 768
    sd = encoder.state_dict()
    assert len(sd) == 217  # equals the per-prefix key count of good_disco


def test_encode_shapes_dtypes(encoder):
    x = torch.randn(3, A.SEQ_LEN, A.N_LEADS)
    out = A.encode(encoder, x)
    assert set(out) == {"cls", "mean"}
    for k in out:
        assert out[k].shape == (3, 12, 768), (k, out[k].shape)
        assert out[k].dtype == torch.float32
        assert torch.isfinite(out[k]).all()
    assert not torch.allclose(out["cls"], out["mean"])


def test_encode_rejects_wrong_shape(encoder):
    with pytest.raises(ValueError):
        A.encode(encoder, torch.randn(2, 12, 2250))


def test_batched_leads_equals_per_lead_loop(encoder):
    """The one-forward reshape must be the anchor's per-lead loop exactly."""
    x = torch.randn(2, A.SEQ_LEN, A.N_LEADS)
    fast = A.encode(encoder, x, batch_leads=True)
    slow = A.encode(encoder, x, batch_leads=False)
    for k in ("cls", "mean"):
        assert torch.allclose(fast[k], slow[k], atol=1e-5, rtol=1e-5), k


def test_cls_is_token0_and_mean_is_all_tokens(encoder):
    """Pin the contract to ``forward_encoder`` directly, per lead."""
    x = torch.randn(1, A.SEQ_LEN, A.N_LEADS)
    out = A.encode(encoder, x)
    lead = 5
    with torch.no_grad():
        tok, _, _ = encoder.forward_encoder(x[:, :, lead].unsqueeze(1), 0)
    assert tok.shape == (1, A.N_TOKENS, 768)
    assert torch.allclose(out["cls"][0, lead], tok[0, 0], atol=1e-5)
    assert torch.allclose(out["mean"][0, lead], tok[0].mean(0), atol=1e-5)


def test_shared_state_dict_strips_prefix_and_checks_copies(encoder):
    base = {k: v.clone() for k, v in encoder.state_dict().items()}
    lightning = {}
    for m in range(12):
        for k, v in base.items():
            lightning[f"encoders.m{m}.{k}"] = v.clone()
    got = A.shared_encoder_state_dict(lightning)
    assert set(got) == set(base)
    fresh = A.build_anchor_st_mem()
    fresh.load_state_dict(got, strict=True)

    # a non-shared checkpoint must be refused
    lightning["encoders.m7.encoder.sep_embedding"] += 1.0
    with pytest.raises(ValueError):
        A.shared_encoder_state_dict(lightning)

    # a plain state_dict passes through
    assert A.shared_encoder_state_dict(base).keys() == base.keys()


def test_load_encoder_from_file_roundtrip(encoder, tmp_path):
    p = tmp_path / "enc.pt"
    torch.save(encoder.state_dict(), p)
    m = A.load_encoder_from_file(p, device="cpu")
    x = torch.randn(1, A.SEQ_LEN, A.N_LEADS)
    assert torch.allclose(A.encode(m, x)["cls"], A.encode(encoder, x)["cls"])
    assert len(A.sha256_of_file(p)) == 64


def _objectives_payload(model, mode):
    """The exact dict ``src.objectives.model.save_encoder`` writes."""
    return {
        "arch": dict(TINY_ARCH),
        "num_leads": int(model.num_leads),
        "mode": mode,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }


@pytest.mark.parametrize("num_leads,mode", [(1, "per_lead"), (12, "joint")])
def test_load_encoder_from_file_objectives_payload(tmp_path, num_leads, mode):
    """A ``save_encoder`` payload is rebuilt with *its* arch and num_leads."""
    torch.manual_seed(1)
    src = A.ST_MEM(num_leads=num_leads, **TINY_ARCH).eval()
    p = tmp_path / f"encoder_{mode}.pt"
    torch.save(_objectives_payload(src, mode), p)
    m = A.load_encoder_from_file(p, device="cpu")
    assert m.num_leads == num_leads and m.mode == mode and m.arch == TINY_ARCH
    assert len(m.encoder.lead_embeddings) == num_leads
    for k, v in src.state_dict().items():
        assert torch.equal(m.state_dict()[k], v), k
    x = torch.randn(2, A.SEQ_LEN, A.N_LEADS)
    out = A.encode(m, x)
    assert out["cls"].shape == (2, 12, 32) and out["mean"].shape == (2, 12, 32)
    assert torch.isfinite(out["cls"]).all()


def test_objectives_payload_is_not_forced_into_anchor_arch(tmp_path):
    """Before the fix a joint payload was strict-loaded into num_leads=1 and failed."""
    torch.manual_seed(2)
    joint = A.ST_MEM(num_leads=12, **TINY_ARCH)
    p = tmp_path / "joint.pt"
    torch.save(_objectives_payload(joint, "joint"), p)
    m = A.load_encoder_from_file(p)
    assert m.num_leads == 12
    # and a bare state_dict of the wrong arch still fails loudly
    torch.save(joint.state_dict(), tmp_path / "bare.pt")
    with pytest.raises(RuntimeError):
        A.load_encoder_from_file(tmp_path / "bare.pt")


def test_encode_joint_unfolds_lead_major_tokens():
    """Joint mode: tokens come back ``b (c n) p``; cls/mean must index per lead."""
    torch.manual_seed(3)
    joint = A.ST_MEM(num_leads=12, **TINY_ARCH).eval()
    x = torch.randn(2, A.SEQ_LEN, A.N_LEADS)
    out = A.encode(joint, x)
    with torch.no_grad():
        lat, _, _ = joint.forward_encoder(x.permute(0, 2, 1), 0)
    assert lat.shape == (2, 12 * A.N_TOKENS, 32)
    tok = lat.reshape(2, 12, A.N_TOKENS, 32)
    assert torch.allclose(out["cls"], tok[:, :, 0], atol=1e-6)
    assert torch.allclose(out["mean"], tok.mean(2), atol=1e-6)
    # lead 7's cls is token 7*47 of the flat sequence, not token 7
    assert torch.allclose(out["cls"][0, 7], lat[0, 7 * A.N_TOKENS], atol=1e-6)
    assert not torch.allclose(out["cls"][0, 7], lat[0, 7], atol=1e-3)
    # batch_leads is ignored for a joint encoder
    same = A.encode(joint, x, batch_leads=False)
    assert torch.allclose(same["cls"], out["cls"])


def test_encode_rejects_other_lead_counts():
    m = A.ST_MEM(num_leads=3, **TINY_ARCH)
    with pytest.raises(ValueError):
        A.encode(m, torch.randn(1, A.SEQ_LEN, A.N_LEADS))


def test_jsonable_parses_repr_lists():
    """Lightning stores modality_names as a repr string; the manifest gets the list."""
    assert A._jsonable("['m0', 'm1']") == ["m0", "m1"]
    assert A._jsonable("(1, 2)") == [1, 2]
    assert A._jsonable("mse") == "mse"
    assert A._jsonable("[not a literal") == "[not a literal"
    assert A._jsonable(torch.tensor([1.0, 2.0])) == [1.0, 2.0]


def test_mm_mae_is_appended_not_prepended():
    """mm_mae's top-level ``config``/``utils`` packages must not shadow site-packages."""
    i = sys.path.index(str(A.MM_MAE_ROOT))
    assert i > 0


def test_verify_checks_n_chunks(tmp_path, monkeypatch):
    """A manifest with the right bytes but the wrong chunk count is refused."""
    ckpt = {"state_dict": {}, "epoch": 0, "global_step": 0}
    monkeypatch.setattr(A, "_read_checkpoint", lambda d: (ckpt, "a" * 64, 10))
    monkeypatch.setattr(A, "chunk_paths", lambda d=None: [tmp_path / "c0", tmp_path / "c1"])
    good = {"sha256": "a" * 64, "total_bytes": 10, "n_chunks": 2}
    bad = dict(good, n_chunks=3)
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="chunks"):
        A.load_anchor_encoder("cpu", verify=True, directory=tmp_path, manifest_path=mp)
    mp.write_text(json.dumps(good))
    with pytest.raises(RuntimeError, match="Missing key"):  # passes verify, fails at strict load
        A.load_anchor_encoder("cpu", verify=True, directory=tmp_path, manifest_path=mp)


@pytest.mark.skipif(os.environ.get("SBN_SKIP_SLOW") == "1", reason="SBN_SKIP_SLOW=1")
@pytest.mark.skipif(not A.GOOD_DISCO_DIR.is_dir(), reason="good_disco chunks not present")
def test_good_disco_loads_and_manifest_verifies(tmp_path):
    """Streams the real checkpoint once; writes the manifest if missing (slow: ~1 min)."""
    assert len(A.chunk_paths()) == 66
    enc = A.load_anchor_encoder("cpu", verify=True)
    assert not enc.training
    m = A.read_manifest()
    assert m is not None
    assert m["sha256"] == enc.anchor_sha256
    assert m["n_chunks"] == 66
    assert m["total_bytes"] == 1_370_230_690
    assert m["epoch"] == 339 and m["global_step"] == 25160
    assert m["hparams"]["patch_size"] in (50, "50")
    assert m["hparams"]["regularization_metric"] == "mse"
    # the streamed hash equals the one computed during the load
    assert A.sha256_of_chunks() == m["sha256"]

    # a tampered manifest must be refused
    bad = dict(m, sha256="0" * 64)
    bad_path = tmp_path / "good_disco_tampered.json"
    with open(bad_path, "w") as fh:
        json.dump(bad, fh)
    with pytest.raises(RuntimeError):
        A.load_anchor_encoder("cpu", verify=True, manifest_path=bad_path)

    # real weights produce finite, lead-varying features
    x = torch.randn(1, A.SEQ_LEN, A.N_LEADS)
    out = A.encode(enc, x)
    assert torch.isfinite(out["cls"]).all()
    assert float(out["cls"].std()) > 0
