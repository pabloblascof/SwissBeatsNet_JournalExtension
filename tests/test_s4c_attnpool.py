"""S4C wave B, H6 ``attnpool`` (docs/journal/S4C_IMPROVE.md amendment B3).

What these tests cover:

* Token caches: the token order of ST_MEM, the patch-to-sample mapping, and the validity mask on padded
  records.
* The attention head: masked tokens get weight exactly 0; with zero queries the pooling is the mean over
  valid tokens; masked tokens never change the output.
* ``src.run`` reads only training tokens while fitting (inner fold 3 never) and registers the diagnostics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import run as runmod  # noqa: E402
from src.data import features_tokens as FTK  # noqa: E402
from src.models import anchor as A  # noqa: E402
from src.models import heads as H  # noqa: E402
from src.objectives import data as OD  # noqa: E402
from src.train import head as TH  # noqa: E402


# --- token caches -------------------------------------------------------------------------------------


def test_validity_mask_on_a_padded_record():
    x = OD.synthetic_signals(3, seed=0)
    x[0, :230], x[0, 2010:] = 0.0, 0.0       # support [230, 2009]
    x[2] = 0.0                               # an all-zero record: full support, as synth_acq
    m = FTK.token_validity(x)
    assert m.shape == (3, 47) and m[:, 0].all() and m[:, -1].all()
    # patch p covers samples [50p, 50p+50) and sits at token p + 1: valid iff 50p >= 230 and 50p + 49 <= 2009
    want = np.zeros(45, dtype=bool)
    want[5:40] = True
    assert np.array_equal(m[0, 1:-1], want)
    assert m[1].all() and m[2].all()
    x[1, :, 3] = 0.0  # one zero lead does not shrink the support (any lead counts)
    assert FTK.token_validity(x)[1].all()


def test_token_order_is_sep_patches_sep_and_token_0_is_the_cls_feature():
    torch.manual_seed(0)
    enc = A.build_anchor_st_mem().eval()
    x = torch.from_numpy(OD.synthetic_signals(2, seed=1))
    tok = FTK.encode_tokens(enc, x)
    assert tok.shape == (2, 12, 47, 768)
    cls = A.encode(enc, x)["cls"]
    torch.testing.assert_close(tok[:, :, 0, :], cls)
    # the patch embedding cuts samples [50i, 50i+50) for token i + 1: a perturbation inside patch 7 changes
    # token 8's input; in a frozen transformer every token mixes, so check the embedding layer directly
    emb = enc.encoder.to_patch_embedding(x.permute(0, 2, 1)[:, :1])  # [B, 1, 45, D]
    y = x.clone()
    y[:, 350:400, 0] += 1.0
    emb2 = enc.encoder.to_patch_embedding(y.permute(0, 2, 1)[:, :1])
    changed = (emb2 - emb).abs().sum(dim=(0, 1, 3)) > 0
    assert changed.tolist() == [i == 7 for i in range(45)]


def test_token_cache_rows_mask_and_view(tmp_path):
    n = 6
    x = OD.synthetic_signals(n, seed=2)
    x[1, :400], x[1, -400:] = 0.0, 0.0
    sig = OD.write_signal_cache(tmp_path / "sig.f32", x)
    torch.manual_seed(0)
    enc = A.build_anchor_st_mem()
    meta = FTK.build_token_cache("e", sig, np.array([5, 1, 3]), tmp_path / "e", device="cpu", encoder=enc,
                                 encoder_sha256="s", batch_size=2)
    assert meta["complete"] and meta["n_rows"] == 3
    c = FTK.open_tokens("e", tmp_path)
    assert c["rows"].tolist() == [1, 3, 5]
    np.testing.assert_array_equal(np.asarray(c["mask"], dtype=bool), FTK.token_validity(x[[1, 3, 5]]))
    v = FTK.TokenView(c, n)
    got = v[np.array([5, 1])]
    assert got.shape == (2, 12, 47, 769) and got.dtype == np.float32
    cls = A.encode(enc, torch.from_numpy(x[[5, 1]]))["cls"].numpy()
    np.testing.assert_allclose(got[:, :, 0, :768], cls, rtol=2e-3, atol=2e-3)  # float16 storage
    assert np.array_equal(got[1, 3, :, 768] > 0.5, FTK.token_validity(x[[1]])[0])
    with pytest.raises(KeyError):
        v[np.array([0])]


# --- the head -------------------------------------------------------------------------------------------


def _tokens(b=5, leads=12, t=9, d=16, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(b, leads, t, d + 1)).astype(np.float32)
    valid = np.ones((b, t), dtype=bool)
    valid[0, 1:3] = valid[0, -3:-1] = False  # a padded record (SEPs at 0 and t-1 stay valid)
    valid[2, 1:2] = False
    x[..., d] = valid[:, None, :].astype(np.float32)
    return torch.from_numpy(x), valid


def test_masked_tokens_get_exactly_zero_weight_and_never_change_the_output():
    x, valid = _tokens()
    torch.manual_seed(0)
    head = H.build_head("attn_pool", n_leads=12, emb_dim=16, n_queries=4).eval()
    _, v, a = head.attention(x)
    assert torch.equal(v, torch.from_numpy(valid))
    assert torch.all(a[0][:, :, ~torch.from_numpy(valid[0])] == 0)
    torch.testing.assert_close(a.sum(-1), torch.ones_like(a.sum(-1)))
    y = x.clone()
    y[0, :, ~torch.from_numpy(valid[0]), :16] = 1e4 * torch.randn_like(y[0, :, ~torch.from_numpy(valid[0]), :16])
    with torch.no_grad():
        assert torch.equal(head(x), head(y))


def test_zero_queries_pool_the_mean_of_valid_tokens():
    x, valid = _tokens(seed=1)
    head = H.AttnPoolHead(n_leads=12, emb_dim=16, n_queries=3)
    with torch.no_grad():
        head.queries.zero_()
        pooled = head.pooled(x)
    vm = torch.from_numpy(valid).float()[:, None, :, None]
    want = (x[..., :16] * vm).sum(2) / vm.sum(2)
    torch.testing.assert_close(pooled, want)
    assert H.build_head(**head.spec()).spec() == head.spec()


def test_attn_pool_config_validation_and_defaults():
    assert TH.HeadConfig().n_queries == 4 and TH.HeadConfig().kind == "non_linear"
    for bad in (dict(kind="attn_pool", erase="leace_source"), dict(kind="attn_pool", aug_views=2),
                dict(kind="attn_pool", neg_weighting="tail_kl"), dict(kind="attn_pool", n_queries=0)):
        with pytest.raises(ValueError):
            TH.HeadConfig(**bad)
    ok = TH.HeadConfig(kind="attn_pool", train_sources=["CODE-15%", "SaMi-Trop"])  # composes with H1/H2
    assert ok.train_sources == ["CODE-15%", "SaMi-Trop"]
    x, _ = _tokens(b=200, seed=3)
    y = (np.arange(200) % 4 == 0).astype(int)
    head, log = TH.fit_head(x.numpy(), y, TH.HeadConfig(kind="attn_pool", n_queries=2, epochs=1, batch_size=50), 0)
    assert isinstance(head, H.AttnPoolHead) and np.isfinite(log["train_loss"][0])
    assert TH.predict_head(head, x.numpy()).shape == (200,)


# --- src.run --------------------------------------------------------------------------------------------


class _Spy:
    def __init__(self, a, log, flag):
        self._a, self.shape, self.log, self.flag = a, a.shape, log, flag

    def __getitem__(self, idx):
        if self.flag["on"]:
            self.log.append(np.unique(np.arange(self.shape[0])[idx]))
        return self._a[idx]


def test_run_reads_training_tokens_only_and_registers_the_diagnostics(tmp_path, monkeypatch):
    from test_run import N, make_config, make_world

    monkeypatch.setattr(FTK, "N_TOKENS", 5)
    monkeypatch.setattr(FTK, "EMB_DIM", 16)
    meta, _ = make_world(tmp_path)
    d = tmp_path / "cache" / "features_tokens" / "anchor_good_disco"
    d.mkdir(parents=True)
    rows = np.arange(N)
    np.save(d / "rows.npy", rows)
    rng = np.random.default_rng(0)
    tok = np.memmap(d / "tokens.f16", dtype=np.float16, mode="w+", shape=(N, 12, 5, 16))
    lab = meta["label_any_positive"].fillna(0).to_numpy()
    tok[:] = (rng.normal(size=(N, 12, 5, 16)) + 1.5 * lab[:, None, None, None]).astype(np.float16)
    tok.flush()
    mask = np.memmap(d / "mask.u8", dtype=np.uint8, mode="w+", shape=(N, 5))
    mask[:] = 1
    mask[::3, 1] = 0
    mask.flush()
    (d / "meta.json").write_text(json.dumps({"complete": True, "n_cache": N, "encoder_sha256": "0" * 64}))
    reads, flag = [], {"on": False}
    orig_open, orig_fit = FTK.open_tokens, runmod.fit_head

    def spy_open(*a, **kw):
        c = orig_open(*a, **kw)
        c["tokens"] = _Spy(c["tokens"], reads, flag)
        return c

    def spy_fit(*a, **kw):
        flag["on"] = True
        try:
            return orig_fit(*a, **kw)
        finally:
            flag["on"] = False

    monkeypatch.setattr(FTK, "open_tokens", spy_open)
    monkeypatch.setattr(runmod, "fit_head", spy_fit)
    cfg_path = make_config(tmp_path, run_name="h6", feature_kind="tokens", inner_eval_fold=3,
                           head=dict(kind="attn_pool", n_queries=2, epochs=1, batch_size=50),
                           eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
    s = runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    read = np.unique(np.concatenate(reads))
    outer, inner = meta["outer_fold"].to_numpy(), meta["inner_fold"].to_numpy()
    held = np.flatnonzero(((outer != 1) & (outer >= 0) & (inner == 3)) | (outer == 1))
    assert len(read) and not np.isin(read, held).any()  # inner fold 3 and fold 1 never train
    from src.eval import registry as R

    rows_ = [r for r in R.read(tmp_path / "registry.jsonl") if r["eval_set"] == "S4C_attnpool"]
    metrics = {r["metric"] for r in rows_}
    assert {"entropy_mean", "entropy_norm_mean", "edge_mass", "edge_mass_uniform"} <= metrics
    assert all("task=S4C.diag" in r["notes"] for r in rows_) and s["n_registry_rows"] >= len(rows_)
    blob = torch.load(tmp_path / "runs" / "h6_f1_s0" / "head.pt", weights_only=True)
    assert blob["spec"]["kind"] == "attn_pool" and blob["feature"] == "tokens"
