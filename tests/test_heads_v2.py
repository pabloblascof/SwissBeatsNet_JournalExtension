"""D-026 A head extensions: new head kinds, feature ``both``, demographics,
the per-step cosine schedule, focal / pos-weighted BCE, the P2 near-normal
selection metric, preloading, and the container path for all of them.

CPU only, synthetic data; the anchor-recipe tests stay in ``test_heads.py``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.eval import metrics as M
from src.models.heads import (AGE_CLIP, HEAD_KINDS, EnsembleHead, WithDemographics, build_head,
                              demographic_matrix, head_spec)
from src.train import head as H
from src.train.head import HeadConfig, fit_head, predict_head

REPO_ROOT = Path(__file__).resolve().parents[1]


def xor_world(n=1500, dim=8, seed=0):
    """Label = sign(lead0) XOR sign(lead1) on feature 0: needs an inter-lead interaction."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 12, dim)).astype(np.float32)
    y = ((x[:, 0, 0] > 0) ^ (x[:, 1, 0] > 0)).astype(int)
    return x, y


# --- heads -------------------------------------------------------------------


@pytest.mark.parametrize("kind", HEAD_KINDS)
@pytest.mark.parametrize("demographics", [False, True])
def test_build_head_shapes_and_spec_roundtrip(kind, demographics):
    torch.manual_seed(0)
    h = build_head(kind, emb_dim=48, demographics=demographics).eval()
    x = torch.randn(5, 12, 48)
    d = torch.randn(5, 4)
    out = h(x, d) if demographics else h(x)
    assert out.shape == (5,)
    spec = head_spec(h)
    assert spec["kind"] == kind and spec["emb_dim"] == 48 and bool(spec.get("demographics", False)) == demographics
    h2 = build_head(**spec).eval()
    h2.load_state_dict(h.state_dict(), strict=True)
    out2 = h2(x, d) if demographics else h2(x)
    assert torch.allclose(out, out2)


def test_anchor_kinds_through_build_head_are_the_anchor_module():
    h = build_head("non_linear")
    assert type(h) is EnsembleHead and set(h.state_dict()) == set(EnsembleHead().state_dict())
    with pytest.raises(ValueError, match="takes no"):
        build_head("non_linear", d_model=3)
    with pytest.raises(ValueError, match="unknown head kind"):
        build_head("nope")


def test_lead_attention_uses_lead_identity():
    """Swapping two leads changes the output (the lead embedding breaks symmetry)."""
    torch.manual_seed(0)
    h = build_head("lead_attention", emb_dim=16).eval()
    with torch.no_grad():
        h.lead_embed.normal_(0, 1.0)
    x = torch.randn(4, 12, 16)
    xs = x.clone()
    xs[:, [0, 1]] = x[:, [1, 0]]
    assert not torch.allclose(h(x), h(xs))


def test_concat_mlp_learns_an_inter_lead_xor_the_ensemble_cannot():
    x, y = xor_world()
    xt, yt = xor_world(seed=1)
    common = dict(batch_size=64, epochs=25, schedule="cosine", warmup_steps=20, learning_rate=3e-3,
                  weight_decay=0.0, balanced=False)
    head, _ = fit_head(x, y, HeadConfig(kind="concat_mlp", dropout=0.0, **common), seed=0)
    ens, _ = fit_head(x, y, HeadConfig(kind="non_linear", dropout=0.0, **common), seed=0)
    a_int = M.auroc(yt, predict_head(head, xt))
    a_ens = M.auroc(yt, predict_head(ens, xt))
    assert a_int > 0.85, a_int
    assert a_ens < 0.7, a_ens  # additive across leads: XOR is out of reach


@pytest.mark.parametrize("kind,kw", [("lead_attention", {}), ("pooled_ensemble", {"pool": "l1_weights"}),
                                     ("pooled_ensemble", {"pool": "noisy_or", "lead_contrast": True}),
                                     ("pooled_ensemble", {"pool": "lse_learned"})])
def test_new_heads_learn_a_single_lead_signal(kind, kw):
    """Signal planted in one lead only: every new head finds it on held-out data."""
    rng = np.random.default_rng(0)

    def world(n, seed):
        r = np.random.default_rng(seed)
        x = r.standard_normal((n, 12, 8)).astype(np.float32)
        y = (r.random(n) < 0.3).astype(int)
        x[y == 1, 3, :4] += 1.5
        return x, y

    x, y = world(1200, 0)
    xt, yt = world(600, 1)
    cfg = HeadConfig(kind=kind, head_kwargs=kw, batch_size=64, epochs=30, schedule="cosine", warmup_steps=20,
                     learning_rate=2e-3, dropout=0.1)
    head, log = fit_head(x, y, cfg, seed=0)
    assert M.auroc(yt, predict_head(head, xt)) > 0.85
    if kw.get("pool") == "l1_weights":
        w = np.array(log["lead_weights"])
        assert w.shape == (12,) and (w >= 0).all()


def test_pools_are_what_they_claim():
    torch.manual_seed(0)
    x = torch.randn(4, 12, 16)
    ref = build_head("pooled_ensemble", emb_dim=16, pool="mean").eval()
    l = ref.per_lead_logits(x)
    assert torch.allclose(ref(x), l.mean(1))
    for pool, want in (("max", l.max(1).values),
                       ("lse_fixed", torch.logsumexp(l, 1) - np.log(12)),
                       ("noisy_or", None),
                       ("softmax_weights", l.mean(1)), ("l1_weights", l.mean(1))):
        h = build_head("pooled_ensemble", emb_dim=16, pool=pool).eval()
        h.load_state_dict(ref.state_dict(), strict=False)
        if pool == "noisy_or":  # compare in probability space; logit(p ~ 1) is ill-conditioned in float32
            assert torch.allclose(torch.sigmoid(h(x)), 1 - torch.prod(1 - torch.sigmoid(l), 1), atol=1e-6)
            continue
        assert torch.allclose(h(x), want, atol=1e-5), pool
    h = build_head("pooled_ensemble", emb_dim=16, pool="l1_weights")
    assert float(h.penalty()) == pytest.approx(1e-3)
    c = build_head("pooled_ensemble", emb_dim=16, lead_contrast=True)
    assert c.leads[0][0].in_features == 32
    with pytest.raises(ValueError, match="unknown pool"):
        build_head("pooled_ensemble", pool="median")


# --- losses: GroupDRO and nnPU ------------------------------------------------------


def test_group_dro_upweights_the_worst_group():
    groups = np.array(["a"] * 50 + ["b"] * 50)
    dro = H._GroupDRO(groups, step=0.5, device="cpu")
    logits = torch.cat([torch.full((50,), 3.0), torch.full((50,), -3.0)])
    y = torch.ones(100)  # group b is badly wrong
    loss = dro(logits, y, torch.arange(100))
    q = dro.state()
    assert q["b"] > q["a"] and loss > 0
    with pytest.raises(ValueError, match="train_groups"):
        H._loss_fn(HeadConfig(loss="group_dro"), np.zeros(3))


def test_nnpu_risk_matches_formula_and_is_non_negative():
    unl = np.array([False, False, True, True, True, False])
    y = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    z = torch.tensor([2.0, -1.0, 0.5, -0.5, 3.0, -2.0])
    fn = H._NNPU(unl, prior=0.3, device="cpu")
    sp = torch.nn.functional.softplus
    r_pu = 0.3 * sp(-z[:2]).mean() + torch.clamp(sp(z[2:5]).mean() - 0.3 * sp(z[:2]).mean(), min=0)
    want = (5 * r_pu + 1 * sp(z[5:]).mean()) / 6
    assert float(fn(z, y, torch.arange(6))) == pytest.approx(float(want))
    # the non-negative correction: a U risk below pi * R_P^- is clamped, never negative
    fn2 = H._NNPU(np.array([False, True]), prior=0.9, device="cpu")
    assert float(fn2(torch.tensor([-5.0, -5.0]), torch.tensor([1.0, 0.0]), torch.arange(2))) >= 0
    with pytest.raises(ValueError, match="unlabelled"):
        H._loss_fn(HeadConfig(loss="nnpu"), np.zeros(3))


@pytest.mark.parametrize("loss", ["group_dro", "nnpu", "bce_pos_weight", "focal"])
def test_every_loss_trains(loss):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((600, 12, 8)).astype(np.float32)
    y = (rng.random(600) < 0.2).astype(int)
    x[y == 1, :, :2] += 1.0
    cfg = HeadConfig(kind="pooled_ensemble", head_kwargs={"pool": "max"}, batch_size=50, epochs=6,
                     schedule="cosine", warmup_steps=10, learning_rate=2e-3, loss=loss,
                     balanced=loss != "bce_pos_weight")
    kw = {"train_groups": np.where(np.arange(600) % 3 == 0, "g0", "g1")} if loss == "group_dro" else \
         {"unlabelled": (y == 0) & (np.arange(600) % 2 == 0)} if loss == "nnpu" else {}
    head, log = fit_head(x, y, cfg, seed=0, **kw)
    assert M.auroc(y, predict_head(head, x)) > 0.8
    if loss == "group_dro":
        assert set(log["dro_q"]) == {"g0", "g1"}


def test_run_loss_inputs_from_metadata():
    from src import run as runmod

    meta = pd.DataFrame({"source": ["CODE-15%", "CODE-15%", "PTB-XL", "SaMi-Trop"], "label": [0, 1, 0, 1],
                         "near_normal_six": [1.0, 0.0, 1.0, np.nan]})
    rows = np.arange(4)
    assert runmod.loss_inputs(meta, rows, "nnpu")["unlabelled"].tolist() == [True, False, False, False]
    assert runmod.loss_inputs(meta, rows, "group_dro")["train_groups"].tolist() == [
        "CODE-15%|near_normal", "CODE-15%|abnormal", "PTB-XL|near_normal", "SaMi-Trop|unknown"]
    assert runmod.loss_inputs(meta, rows, "bce") == {}


# --- demographics ---------------------------------------------------------------


def test_demographic_matrix_missing_and_clip():
    d = demographic_matrix([40.0, None, "Unknown", 300.0, float("nan")],
                           ["Male", "female", None, "F", "Other"], age_mean=50.0, age_std=10.0)
    assert d.shape == (5, 4) and d.dtype == np.float32
    assert d[0].tolist() == [-1.0, 0.0, 1.0, 0.0]
    assert d[1, 1] == 1.0 and d[1, 0] == 0.0 and d[1, 2] == -1.0
    assert d[2, 1] == 1.0 and d[2, 3] == 1.0 and d[2, 2] == 0.0
    assert d[3, 0] == pytest.approx((AGE_CLIP[1] - 50.0) / 10.0)  # PTB-XL's 300 -> 90
    assert d[4, 3] == 1.0 and d[4, 2] == 0.0


def test_demographics_head_starts_as_its_base_and_needs_demo():
    torch.manual_seed(0)
    h = build_head("concat_mlp", emb_dim=16, demographics=True).eval()
    assert isinstance(h, WithDemographics)
    x = torch.randn(3, 12, 16)
    assert torch.allclose(h(x, torch.randn(3, 4)), h.base(x))  # zero-initialised demographic weights
    with pytest.raises(ValueError, match="demo"):
        h(x)
    with pytest.raises(ValueError, match="demo"):
        predict_head(h, x.numpy())


def test_fit_with_demographics_learns_age_signal_and_stores_stats():
    rng = np.random.default_rng(0)
    n = 800
    x = rng.standard_normal((n, 12, 8)).astype(np.float32)
    age = rng.uniform(20, 80, n)
    sex = rng.choice(["Male", "Female"], n)
    y = (age + rng.normal(0, 5, n) > 60).astype(int)
    cfg = HeadConfig(kind="lead_attention", batch_size=64, epochs=25, schedule="cosine", warmup_steps=10,
                     learning_rate=3e-3, demographics=True, dropout=0.0)
    with pytest.raises(ValueError, match="demographics"):
        fit_head(x, y, cfg, seed=0)
    head, _ = fit_head(x, y, cfg, seed=0, demo=(age, sex))
    assert float(head.age_mean) == pytest.approx(np.clip(age, *AGE_CLIP).mean(), rel=1e-5)
    s = predict_head(head, x, demo=(age, sex))
    assert M.auroc(y, s) > 0.85


# --- training recipe -----------------------------------------------------------------


def test_cosine_schedule_warmup_peak_and_end():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    sch = H._cosine_schedule(opt, warmup_steps=10, total_steps=110)
    lrs = []
    for _ in range(110):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert lrs[10] == pytest.approx(1.0) and lrs[60] == pytest.approx(0.5, abs=1e-6)
    assert lrs[-1] < 0.01 and all(a >= b - 1e-12 for a, b in zip(lrs[10:], lrs[11:]))


def test_learning_rate_overrides_anchor_rule_and_anchor_default_unchanged():
    assert HeadConfig().peak_lr == pytest.approx(1e-3 * 100 / 256)
    assert HeadConfig(learning_rate=3e-4).peak_lr == 3e-4


def test_losses():
    logits = torch.tensor([-2.0, 0.5, 3.0])
    y = torch.tensor([0.0, 1.0, 1.0])
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    assert H._loss_fn(HeadConfig(loss="focal", focal_gamma=0.0))(logits, y) == pytest.approx(float(bce))
    assert H._loss_fn(HeadConfig(loss="focal"))(logits, y) < bce
    lab = np.array([0, 0, 0, 1])
    fn = H._plain_loss(HeadConfig(loss="bce_pos_weight", balanced=False), lab)
    assert float(fn.pos_weight) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="balanced"):
        HeadConfig(loss="bce_pos_weight")
    with pytest.raises(ValueError, match="unknown loss"):
        HeadConfig(loss="mse")
    with pytest.raises(ValueError, match="unknown select_metric"):
        HeadConfig(select_metric="accuracy")


def test_p2_near_normal_metric_is_the_p2_construction():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.3).astype(int)
    nn_flag = np.where(rng.random(n) < 0.5, 1.0, 0.0)
    nn_flag[rng.random(n) < 0.1] = np.nan
    s = rng.standard_normal(n) + y * (1 + np.nan_to_num(nn_flag))
    cfg = HeadConfig(select_metric="p2_near_normal", val_permutations=50)
    got, counts = H._val_metric(cfg, y, s, near_normal=nn_flag)
    keep = (y == 0) | ((y == 1) & (nn_flag == 1))
    assert got == pytest.approx(M.challenge_score(y[keep], s[keep], num_permutations=50))
    assert counts["n_near_normal_pos"] == int(((y == 1) & (nn_flag == 1)).sum())
    allm = H.val_metrics(cfg, y, s, near_normal=nn_flag)
    assert allm["p2_gap"] == pytest.approx(allm["p2_abnormal"] - allm["p2_near_normal"])
    with pytest.raises(ValueError, match="val_near_normal"):
        H._val_metric(cfg, y, s)


def test_selection_on_p2_near_normal_and_patience():
    x, y = xor_world(n=600)
    xv, yv = xor_world(n=400, seed=2)
    nn_v = np.where(np.arange(len(yv)) % 2 == 0, 1.0, 0.0)
    cfg = HeadConfig(kind="concat_mlp", batch_size=64, epochs=12, schedule="cosine", learning_rate=3e-3,
                     select_metric="p2_near_normal", patience=3, val_permutations=20)
    head, log = fit_head(x, y, cfg, seed=0, val=(xv, yv), val_near_normal=nn_v, log_all_val_metrics=True)
    vals = log["val_metric"]
    assert log["best_epoch"] == int(np.nanargmax(vals))
    assert set(log["val_all"][0]) >= {"tpr_at_5", "auroc", "p2_near_normal", "p2_abnormal", "p2_gap"}
    if log["stopped_early"]:
        assert len(vals) - 1 - log["best_epoch"] == 3


def test_preload_matches_memmap_path(tmp_path):
    x, y = xor_world(n=300)
    mm = np.memmap(tmp_path / "f.f32", dtype=np.float32, mode="w+", shape=x.shape)
    mm[:] = x
    mm.flush()
    kw = dict(kind="concat_mlp", batch_size=50, epochs=2, schedule="cosine", learning_rate=1e-3)
    h1, _ = fit_head(mm, y, HeadConfig(**kw), seed=0)
    h2, _ = fit_head(mm, y, HeadConfig(preload=True, **kw), seed=0)
    s1, s2 = predict_head(h1, x), predict_head(h2, x)
    assert np.corrcoef(s1, s2)[0, 1] > 0.999  # float16 rounding only


# --- src/run.py: feature 'both' + new head + demographics, and the container ----


def _test_run_module():
    spec = importlib.util.spec_from_file_location("_test_run_world_v2", REPO_ROOT / "tests" / "test_run.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    return tr


def test_concat_features_is_cls_then_mean(tmp_path):
    from src import run as runmod

    a = np.arange(2 * 12 * 3, dtype=np.float32).reshape(2, 12, 3)
    b = -a
    c = runmod.ConcatFeatures(a, b)
    assert c.shape == (2, 12, 6)
    assert np.array_equal(c[[1]], np.concatenate([a[[1]], b[[1]]], axis=-1))
    assert np.array_equal(c[0:2], np.concatenate([a, b], axis=-1))
    with pytest.raises(ValueError, match="feature_kind"):
        runmod.open_features(tmp_path, "x", "nope")


def test_run_end_to_end_both_lead_attention_demographics_and_export(tmp_path, capsys):
    from scripts.container import export_model as EM
    from src import run as runmod
    from src.container import journal_model as JM

    tr = _test_run_module()
    tr.make_world(tmp_path)
    cfg = tr.make_config(tmp_path, feature_kind="both",
                         eval=dict(battery=False, n_bootstrap=10, ci_permutations=4),
                         head=dict(kind="lead_attention", epochs=2, batch_size=50, learning_rate=1e-3,
                                   schedule="cosine", warmup_steps=5, dropout=0.1, demographics=True,
                                   select_metric="p2_near_normal", val_permutations=10, preload=True,
                                   head_kwargs=dict(d_model=32, n_layers=1, n_heads=2)))
    s = runmod.run(cfg, seed=0, outer_fold=1, verbose=False)
    run_dir = Path(s["run_dir"])
    assert s["n_val"] > 0 and s["head_log"]["best_epoch"] is not None
    blob = torch.load(run_dir / "head.pt", map_location="cpu", weights_only=True)
    assert blob["kind"] == "lead_attention" and blob["feature"] == "both" and blob["emb_dim"] == 1536
    assert blob["spec"]["demographics"] is True and blob["spec"]["d_model"] == 32
    preds = pd.read_parquet(run_dir / "preds_outer_fold_all.parquet")
    assert np.isfinite(preds["score"]).all()

    out = tmp_path / "model"
    assert EM.main(["--out", str(out), "--slot", f"final={run_dir}", "--binarization", "top_fraction:0.05"]) == 0
    man = json.loads((out / JM.MANIFEST_NAME).read_text())
    slot = man["slots"][0]
    assert slot["head_kind"] == "lead_attention" and slot["feature"] == "both" and slot["demographics"] is True
    parsed = JM.validate_manifest(man, out)
    head = JM.build_slot_head(parsed.slots[0], torch.load(out / slot["head"], weights_only=True), emb_dim=768)
    x = torch.randn(2, 12, 1536)
    d = head.demo_matrix([60.0, None], ["Male", None])
    assert torch.isfinite(head.eval()(x, d)).all()


def _tiny_folder(tmp_path, kind, feature, demographics, head_file_demo=None):
    from scripts.container import export_model as EM
    from src.container import journal_model as JM

    out = tmp_path / f"m_{kind}_{feature}_{demographics}"
    out.mkdir()
    arch = dict(EM.TINY_ENCODER_ARCH)
    torch.manual_seed(0)
    torch.save({"arch": arch, "state_dict": JM.build_st_mem(arch).state_dict()}, out / "encoder.pt")
    width = arch["embed_dim"] * JM.FEATURE_WIDTH_FACTOR[feature]
    hd = demographics if head_file_demo is None else head_file_demo
    head = build_head(kind, emb_dim=width, demographics=hd)
    torch.save({"state_dict": head.state_dict(), "kind": kind, "feature": feature, "spec": head_spec(head)},
               out / "head_final.pt")
    man = {"format": JM.MANIFEST_FORMAT, "smoke": True, "output_slot": "final",
           "binarization": {"kind": "logit_threshold", "value": 0.0},
           "slots": [{"name": "final", "encoder": "encoder.pt", "encoder_arch": arch, "head": "head_final.pt",
                      "head_kind": kind, "feature": feature, "preproc": "anchor_v1", "demographics": demographics}]}
    (out / JM.MANIFEST_NAME).write_text(json.dumps(man))
    return out


@pytest.mark.parametrize("kind,feature,demographics", [
    ("lead_attention", "both", True), ("concat_mlp", "mean", False), ("non_linear", "both", True),
    ("lead_attention", "cls", False), ("pooled_ensemble", "both", False), ("pooled_ensemble", "mean", True)])
def test_container_loads_and_self_tests_new_heads(tmp_path, kind, feature, demographics):
    from src.container import journal_model as JM

    m = JM.JournalModel.load(_tiny_folder(tmp_path, kind, feature, demographics), device="cpu")
    out = m.self_test()
    assert all(np.isfinite(v).all() for v in out.values())
    assert m.needs_demographics is demographics


def test_container_head_kinds_cover_every_trainable_kind():
    from src.container import journal_model as JM

    assert set(JM.HEAD_KINDS) == set(HEAD_KINDS)


def test_container_encode_both_is_cls_then_mean():
    from scripts.container import export_model as EM
    from src.container import journal_model as JM

    torch.manual_seed(0)
    enc = JM.build_st_mem(dict(EM.TINY_ENCODER_ARCH)).eval()
    x = torch.randn(2, 2250, 12)
    both = JM.encode(enc, x, "both")
    assert both.shape == (2, 12, 64)
    assert torch.allclose(both, torch.cat([JM.encode(enc, x, "cls"), JM.encode(enc, x, "mean")], dim=-1))


def test_container_rejects_demographics_mismatch(tmp_path):
    from src.container import journal_model as JM

    with pytest.raises(JM.ManifestError, match="demographics"):
        JM.JournalModel.load(_tiny_folder(tmp_path, "concat_mlp", "cls", False, head_file_demo=True), device="cpu")


SAMITROP = REPO_ROOT / "data" / "wfdb" / "samitrop"


@pytest.mark.skipif(not SAMITROP.is_dir(), reason="data/wfdb/samitrop not on disk")
def test_container_reads_demographics_from_header_and_scores(tmp_path):
    import shutil

    from src.container import journal_model as JM
    from src.eval.metrics import OFFICIAL_HELPER, _load_isolated

    helper = _load_isolated(OFFICIAL_HELPER, "_sbn_official_helper_for_heads_v2")
    rec_dir = tmp_path / "recs"
    rec_dir.mkdir()
    for h in sorted(SAMITROP.glob("*.hea"))[:2]:
        shutil.copy(h, rec_dir / h.name)
        shutil.copy(h.with_suffix(".dat"), rec_dir / h.with_suffix(".dat").name)
    recs = [str(rec_dir / h.stem) for h in sorted(rec_dir.glob("*.hea"))]
    age, sex = JM.read_demographics(recs[0])
    header = helper.load_header(recs[0])
    assert age == helper.get_age(header) and sex == helper.get_sex(header)
    m = JM.JournalModel.load(_tiny_folder(tmp_path, "lead_attention", "both", True), device="cpu")
    labels, probs = m.predict_challenge(recs)
    assert len(probs) == 2 and all(0.0 < p < 1.0 for p in probs) and m.n_failed == 0


# --- scripts/experiments/head_search.py -------------------------------------------


def test_search_grid_and_candidate_configs(tmp_path):
    import collections

    import yaml

    from scripts.experiments import head_search as HS
    from src import run as runmod

    g = HS.grid(2, 10, 20260927)
    assert g[0]["config_id"] == "anchor_ref" and len({c["config_id"] for c in g}) == len(g) == 43
    assert collections.Counter(c["option"] for c in g[1:33]) == {o[0]: 2 for o in HS.HEAD_OPTIONS}
    twins = [c for c in g if c["demographics"]]
    assert len(twins) == 10 and all(any(b["config_id"] + "_demo" == t["config_id"] for b in g) for t in twins)
    for c in g:
        hc = HS.head_config(c)  # every cell is a valid HeadConfig (bce_pos_weight <=> natural sampler)
        assert hc.balanced == (c["loss"] != "bce_pos_weight")
    la = next(c for c in g if c["kind"] == "lead_attention" and not c["demographics"])
    text = HS.candidate_yaml("x", la)
    assert "builds on our LAMAE (arXiv:2603.26475)" in text
    p = tmp_path / "x.yaml"
    p.write_text(text)
    cfg, _, _ = runmod.load_config(p)
    anchor = yaml.safe_load((REPO_ROOT / "configs" / "anchor_rebaseline.yaml").read_text())
    assert cfg["eval"] == anchor["eval"] and cfg["label_policy"] == "any_positive" and cfg["task"] == "S5.1"
    assert cfg["split_suffix"] == "head_x" and cfg["feature_kind"] == la["feature"]
    HeadConfig.from_dict(cfg["head"])
    demo_pw = next(c for c in g if c["demographics"] and c["loss"] == "bce_pos_weight")
    t2 = HS.candidate_yaml("y", demo_pw)
    assert "# uses demographics concat, standard practice" in t2 and "# uses weighted BCE, standard practice" in t2
