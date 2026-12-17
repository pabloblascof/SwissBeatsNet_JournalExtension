"""S4.3 auxiliary physiology supervision, S5.2 SAM and S5.3 weight averaging
(SWA / EMA) for the head fit, their search grid, and the container path
(the auxiliary read-out never leaves training).

CPU only, synthetic data.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.heads import (AUX_TARGETS, N_AUX, AuxTaskHead, PooledEnsembleHead, WithDemographics, build_head,
                              aux_target_matrix, head_spec)
from src.train import head as H
from src.train.head import HeadConfig, fit_head, predict_head

REPO_ROOT = Path(__file__).resolve().parents[1]


def world(n=1200, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 12, dim)).astype(np.float32)
    y = (x[:, 0, 0] + 0.5 * rng.standard_normal(n) > 0.8).astype(int)
    age = rng.uniform(20, 95, n)
    sex = rng.choice(["Male", "Female"], n)
    six = (rng.random((n, 6)) < 0.1).astype(float)
    six[:, 1] = (x[:, 3, 1] > 1.0).astype(float)  # RBBB readable from lead 3
    six[: n // 10] = np.nan  # a SaMi-Trop-like block without conduction labels
    return x, y, age, sex, aux_target_matrix(six, age, sex)


# --- auxiliary targets and head ---------------------------------------------


def test_aux_target_matrix_masks_clips_and_codes_sex():
    six = np.array([[1, 0, 0, 0, 0, 1], [np.nan] * 6, [0] * 6], dtype=float)
    t = aux_target_matrix(six, [300, None, 40], ["Male", "Female", "?"])
    assert t.shape == (3, N_AUX) and AUX_TARGETS[4:6] == ("ST", "AF")  # ST before AF (D-006)
    assert t[0, 6] == 90.0 and np.isnan(t[1, 6]) and t[2, 6] == 40.0
    assert t[0, 7] == 1.0 and t[1, 7] == 0.0 and np.isnan(t[2, 7])
    assert np.isnan(t[1, :6]).all()


@pytest.mark.parametrize("kind,kw,demo", [("non_linear", {}, False), ("non_linear", {}, True),
                                          ("pooled_ensemble", {"pool": "l1_weights", "lead_contrast": True}, True),
                                          ("pooled_ensemble", {"pool": "noisy_or"}, False)])
def test_aux_head_logit_is_the_main_heads_logit(kind, kw, demo):
    torch.manual_seed(0)
    main = build_head(kind, emb_dim=16, demographics=demo, **kw)
    h = AuxTaskHead(main).eval()
    x, d = torch.randn(7, 12, 16), torch.randn(7, 4)
    logit, a = h.forward_with_aux(x, d if demo else None)
    ref = main(x, d) if demo else main(x)
    assert a.shape == (7, N_AUX)
    assert torch.allclose(logit, ref, atol=1e-6) and torch.allclose(h(x, d) if demo else h(x), ref)
    assert h.chagas_head() is main and head_spec(h) == head_spec(main)


def test_aux_head_refuses_heads_without_per_lead_mlps():
    with pytest.raises(ValueError, match="per-lead MLP"):
        AuxTaskHead(build_head("lead_attention", emb_dim=16, d_model=8, n_heads=2, n_layers=1))
    with pytest.raises(ValueError, match="per-lead MLP"):
        AuxTaskHead(build_head("linear", emb_dim=16))


def test_aux_loss_is_masked():
    a = torch.zeros(4, N_AUX)
    t = torch.full((4, N_AUX), float("nan"))
    assert float(H._aux_loss(a, t)) == 0.0
    t[0, 1] = 1.0  # one conduction label: BCE(0, 1) = log 2
    assert float(H._aux_loss(a, t)) == pytest.approx(np.log(2), rel=1e-6)
    t[1, 6] = 2.0  # plus age MSE 4 -> mean of the two terms
    assert float(H._aux_loss(a, t)) == pytest.approx((np.log(2) + 4.0) / 2, rel=1e-6)


def test_fit_with_aux_returns_the_chagas_head_and_learns_the_aux_task():
    x, y, age, sex, aux = world()
    cfg = HeadConfig(epochs=4, batch_size=64, learning_rate=3e-3, schedule="cosine", aux_lambda=1.0,
                     demographics=True)
    head, log = fit_head(x, y, cfg, seed=0, demo=(age, sex), aux=aux)
    assert isinstance(head, WithDemographics) and not any(k.startswith("aux") for k in head.state_dict())
    assert log["aux"]["n_present"][0] == len(y) - len(y) // 10 and log["aux"]["n_present"][6] == len(y)
    assert np.isfinite(predict_head(head, x, demo=(age, sex))).all()
    with pytest.raises(ValueError, match="needs aux"):
        fit_head(x, y, cfg, seed=0, demo=(age, sex))


def test_aux_supervision_changes_the_shared_hidden_layer():
    x, y, age, sex, aux = world()
    base = dict(epochs=2, batch_size=64, learning_rate=3e-3, schedule="cosine")
    h0, _ = fit_head(x, y, HeadConfig(**base), seed=0)
    h1, _ = fit_head(x, y, HeadConfig(**base, aux_lambda=1.0), seed=0, aux=aux)
    w0, w1 = h0.leads[3][0].weight, h1.leads[3][0].weight
    assert not torch.allclose(w0, w1)


# --- SAM ------------------------------------------------------------------------


def test_sam_perturbation_has_norm_rho_and_is_undone():
    torch.manual_seed(0)
    lin = torch.nn.Linear(5, 1)
    lin(torch.randn(8, 5)).pow(2).mean().backward()
    before = [p.detach().clone() for p in lin.parameters()]
    eps = H._sam_perturb(list(lin.parameters()), 0.05)
    assert float(torch.sqrt(sum((e ** 2).sum() for e in eps))) == pytest.approx(0.05, rel=1e-5)
    with torch.no_grad():
        for p, e in zip(lin.parameters(), eps):
            p.sub_(e)
    assert all(torch.allclose(a, b) for a, b in zip(before, lin.parameters()))


def test_sam_trains_differs_from_plain_and_refuses_group_dro():
    from src.eval import metrics as M

    x, y, *_ = world(n=800)
    base = dict(epochs=6, batch_size=32, learning_rate=3e-3, schedule="cosine")
    h0, _ = fit_head(x, y, HeadConfig(**base), seed=0)
    h1, log = fit_head(x, y, HeadConfig(**base, sam_rho=0.05), seed=0)
    s0, s1 = predict_head(h0, x), predict_head(h1, x)
    assert np.isfinite(log["train_loss"]).all()
    assert not np.allclose(s0, s1)
    assert M.auroc(y, s1) > 0.75 and M.auroc(y, s0) > 0.75
    with pytest.raises(ValueError, match="group_dro"):
        HeadConfig(sam_rho=0.05, loss="group_dro")


# --- SWA / EMA -------------------------------------------------------------------


def test_average_states_and_ema_warm_start():
    a = {"w": torch.zeros(3), "n": torch.tensor(1)}
    b = {"w": torch.ones(3) * 2, "n": torch.tensor(1)}
    assert torch.allclose(H._average_states([a, b])["w"], torch.ones(3))
    lin = torch.nn.Linear(2, 1)
    with torch.no_grad():
        lin.weight.zero_()
    ema = H._EMA(lin, [0.9])
    with torch.no_grad():
        lin.weight.fill_(1.0)
    ema.update(lin)  # effective decay min(0.9, 2/11) -> 1 - 2/11 of the new weights
    assert float(ema.state_dict_for(lin, 0.9)["weight"][0, 0]) == pytest.approx(9 / 11, rel=1e-6)


@pytest.mark.parametrize("avg", ["swa", "ema"])
def test_weight_averaging_selects_on_the_validation_fold(avg):
    x, y, age, sex, _ = world()
    nn_ = np.ones(len(y))
    cfg = HeadConfig(epochs=3, batch_size=64, learning_rate=3e-3, schedule="cosine", weight_avg=avg,
                     ema_decays=(0.9, 0.99), select_metric="p2_near_normal", val_permutations=10,
                     demographics=True)
    head, log = fit_head(x[:900], y[:900], cfg, seed=0, val=(x[900:], y[900:]), val_near_normal=nn_[900:],
                         log_all_val_metrics=True, demo=(age[:900], sex[:900]),
                         val_demo=(age[900:], sex[900:]))
    cands = log["avg_candidates"]
    assert len(cands) == (3 if avg == "swa" else 6) and all("p2_near_normal" in c["val_all"] for c in cands)
    choice = log["weight_avg_choice"]
    best = max(c["score"] for c in cands)
    assert log["best_val_metric"] == pytest.approx(best)
    s = predict_head(head, x[900:], demo=(age[900:], sex[900:]))
    assert np.isfinite(s).all()
    if avg == "swa":
        assert 0 <= choice["start"] <= 2
    else:
        assert choice["decay"] in (0.9, 0.99)


def test_swa_without_validation_uses_fixed_start_and_single_snapshot_is_last_epoch():
    x, y, *_ = world(n=600)
    base = dict(epochs=3, batch_size=64, learning_rate=3e-3, schedule="cosine")
    head, log = fit_head(x, y, HeadConfig(**base, weight_avg="swa", swa_start=1), seed=0)
    assert log["weight_avg_choice"]["start"] == 1 and np.isfinite(predict_head(head, x)).all()
    last, _ = fit_head(x, y, HeadConfig(**base, weight_avg="swa", swa_start=2), seed=0)
    plain, _ = fit_head(x, y, HeadConfig(**base), seed=0)
    assert np.allclose(predict_head(last, x), predict_head(plain, x), atol=1e-6)
    assert not np.allclose(predict_head(head, x), predict_head(plain, x))
    with pytest.raises(ValueError, match="patience"):
        HeadConfig(weight_avg="swa", patience=2)
    with pytest.raises(ValueError, match="weight_avg"):
        HeadConfig(weight_avg="polyak")


# --- run.py and container: only the Chagas path is exported ------------------------


def _test_run_module():
    spec = importlib.util.spec_from_file_location("_test_run_world_v3", REPO_ROOT / "tests" / "test_run.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    return tr


def test_run_aux_sam_ema_end_to_end_exports_chagas_path_only(tmp_path):
    from scripts.container import export_model as EM
    from src import run as runmod
    from src.container import journal_model as JM

    tr = _test_run_module()
    tr.make_world(tmp_path)
    cfg = tr.make_config(tmp_path, feature_kind="both",
                         eval=dict(battery=False, n_bootstrap=10, ci_permutations=4),
                         head=dict(kind="pooled_ensemble", head_kwargs=dict(pool="mean", lead_contrast=True),
                                   epochs=2, batch_size=50, learning_rate=1e-3, schedule="cosine",
                                   warmup_steps=5, demographics=True, aux_lambda=0.3, sam_rho=0.05,
                                   weight_avg="ema", ema_decays=[0.9, 0.99], select_metric="p2_near_normal",
                                   val_permutations=10, preload=True))
    s = runmod.run(cfg, seed=0, outer_fold=1, verbose=False)
    run_dir = Path(s["run_dir"])
    assert s["head_log"]["aux"] is not None and s["head_log"]["weight_avg_choice"]["kind"] == "ema"
    blob = torch.load(run_dir / "head.pt", map_location="cpu", weights_only=True)
    assert not any(k.startswith("aux") or k.startswith("main.") for k in blob["state_dict"])
    assert blob["kind"] == "pooled_ensemble" and blob["spec"]["demographics"] is True

    out = tmp_path / "model"
    assert EM.main(["--out", str(out), "--slot", f"final={run_dir}", "--binarization", "top_fraction:0.05"]) == 0
    man = json.loads((out / JM.MANIFEST_NAME).read_text())
    parsed = JM.validate_manifest(man, out)
    head = JM.build_slot_head(parsed.slots[0], torch.load(out / man["slots"][0]["head"], weights_only=True),
                              emb_dim=768).eval()
    x = torch.randn(3, 12, 1536)
    d = head.demo_matrix([60.0, None, 300], ["Male", None, "Female"])
    assert torch.isfinite(head(x, d)).all()


def test_save_head_strips_the_aux_readout(tmp_path):
    from src import run as runmod
    from src.container import journal_model as JM

    torch.manual_seed(0)
    main = build_head("non_linear", emb_dim=32, demographics=True)
    aux_head = AuxTaskHead(main).eval()
    runmod.save_head(tmp_path, aux_head, "non_linear", "cls")
    blob = torch.load(tmp_path / "head.pt", weights_only=True)
    assert set(blob["state_dict"]) == set(main.state_dict())
    slot = JM.Slot("final", "encoder.pt", {"embed_dim": 32}, "head.pt", "non_linear", "cls", "anchor_v1", True)
    head = JM.build_slot_head(slot, blob, emb_dim=32).eval()
    x, d = torch.randn(4, 12, 32), torch.randn(4, 4)
    assert torch.allclose(head(x, d), aux_head.forward_with_aux(x, d)[0], atol=1e-6)


def test_run_aux_targets_from_metadata():
    from src import run as runmod

    meta = pd.DataFrame({"1dAVb": [1.0, np.nan], "RBBB": [0.0, np.nan], "LBBB": [0.0, np.nan],
                         "SB": [0.0, np.nan], "ST": [1.0, np.nan], "AF": [0.0, np.nan],
                         "age": [300.0, 50.0], "sex": ["Female", "Male"]})
    t = runmod.aux_targets(meta, np.array([1, 0]))
    assert np.isnan(t[0, :6]).all() and t[0, 6] == 50.0 and t[0, 7] == 1.0
    assert t[1, :6].tolist() == [1, 0, 0, 0, 1, 0] and t[1, 6] == 90.0 and t[1, 7] == 0.0


# --- the search grid -------------------------------------------------------------


def test_search_v2_grid_and_candidate_configs(tmp_path):
    from scripts.experiments import head_search as HS
    from src import run as runmod

    g = HS.grid_v2()
    ids = [c["config_id"] for c in g]
    assert len(ids) == len(set(ids)) and len(g) == 73
    assert ids[:2] == ["anchor_ref", "anchor_ref_demo"]
    assert [c["config_id"] for c in g if not c["demographics"]] == \
        ["anchor_ref", "anc_nodemo_std", "anc_nodemo_stdlead", "anc_nodemo_pca", "anc_nodemo_rhythm"]
    assert {c.get("input_norm", "none") for c in g} == {"none", "standardise", "standardise_per_lead", "pca_whiten"}
    assert sum(bool(c.get("rhythm")) for c in g) == 12
    for c in g:
        hc = HS.head_config(c)
        assert hc.aux_lambda in (0.0, 0.1, 0.3, 1.0) and hc.sam_rho in (0.0, 0.02, 0.05, 0.1)
    assert {HS.head_config(c).aux_lambda for c in g} == {0.0, 0.1, 0.3, 1.0}
    assert {HS.head_config(c).sam_rho for c in g} == {0.0, 0.02, 0.05, 0.1}
    assert {HS.head_config(c).weight_avg for c in g} == {"none", "swa", "ema"}
    twin = HS.grid_v2(["cb_demo_aux0.3"])[-1]
    assert twin["config_id"] == "cb_nodemo_aux0.3" and not twin["demographics"] and twin["aux_lambda"] == 0.3
    with pytest.raises(ValueError, match="no demographics cell"):
        HS.grid_v2(["anchor_ref"])
    assert [HS.task_for(next(c for c in g if c["config_id"] == i)) for i in
            ("cb_demo_aux0.3_sam0.05_ema", "nl_demo_sam0.05_swa", "cb_demo_ema", "cb_demo")] == \
        ["S4.3", "S5.2", "S5.3", "S5.1"]
    c = next(c for c in g if c["aux_lambda"] > 0 and c["sam_rho"] > 0)
    text = HS.candidate_yaml("zz", c, task="S4.3")
    assert "# uses demographics concat, standard practice shared with the 2025 winning entries" \
           " (DECISIONS.md D-028)" in text
    p = tmp_path / "zz.yaml"
    p.write_text(text)
    cfg, _, _ = runmod.load_config(p)
    assert cfg["task"] == "S4.3" and cfg["split_suffix"] == "head_zz"
    hc = HeadConfig.from_dict(cfg["head"])
    assert hc.aux_lambda == c["aux_lambda"] and hc.sam_rho == c["sam_rho"] and hc.demographics
    r = next(c for c in g if c["config_id"] == "anc_demo_pca_rhythm")
    t3 = HS.candidate_yaml("rr", r)
    assert "# hybrid rhythm view (S3.3 descriptors), exploratory" in t3 and "(DECISIONS.md D-028)" in t3
    p.write_text(t3)
    hc3 = HeadConfig.from_dict(runmod.load_config(p)[0]["head"])
    assert hc3.rhythm and hc3.input_norm == "pca_whiten" and hc3.norm_dim == 256


# --- head-input normalisation ------------------------------------------------------


def offset_world(n=900, dim=12, seed=0):
    rng = np.random.default_rng(seed)
    scales = np.geomspace(0.01, 12.0, dim)  # ~1200x spread, like the CLS features
    x = (rng.standard_normal((n, 12, dim)) * scales + 5.0 * scales[::-1]).astype(np.float32)
    x[:, 3] += 2.0  # a lead-specific offset
    y = (x[:, 0, -1] / scales[-1] + 0.3 * rng.standard_normal(n) > 0.9).astype(int)
    return x, y


@pytest.mark.parametrize("mode", ["standardise", "standardise_per_lead", "pca_whiten"])
def test_input_norm_statistics_come_from_training_rows_only(mode):
    from src.models.heads import find_input_norm

    x, y = offset_world()
    kw = dict(epochs=1, batch_size=64, learning_rate=1e-3, schedule="cosine", input_norm=mode,
              norm_dim=8 if mode == "pca_whiten" else None, norm_eps=1e-6)
    h1, log = fit_head(x[:600], y[:600], HeadConfig(**kw), seed=0)
    h2, _ = fit_head(x[:600], y[:600], HeadConfig(**kw, select_metric="tpr_at_5", val_permutations=5), seed=0,
                     val=(x[600:] + 100.0, y[600:]))  # a wildly shifted validation fold must not move the stats
    n1, n2 = find_input_norm(h1), find_input_norm(h2)
    for k, v in n1.state_dict().items():
        if k in ("mu", "scale", "W"):
            assert torch.allclose(v, n2.state_dict()[k])
    z = n1.transform(torch.from_numpy(x[:600])).double()
    if mode == "pca_whiten":
        flat = z.reshape(-1, 8)
        cov = torch.cov(flat.T)
        assert torch.allclose(torch.diag(cov), torch.ones(8, dtype=torch.float64), atol=1e-3)
        assert log["input_norm"]["explained_variance"] > 0.9
    elif mode == "standardise":
        flat = z.reshape(-1, 12)
        assert flat.mean(0).abs().max() < 1e-3 and (flat.std(0) - 1).abs().max() < 1e-3
    else:
        assert z.mean(0).abs().max() < 1e-3 and (z.std(0) - 1).abs().max() < 1e-2
    assert log["input_norm"]["mode"] == mode


def test_input_norm_refuses_to_score_unfitted_and_bad_configs():
    h = build_head("non_linear", emb_dim=12, input_norm="standardise")
    with pytest.raises(RuntimeError, match="never fitted"):
        h(torch.randn(2, 12, 12))
    with pytest.raises(ValueError, match="norm_dim"):
        HeadConfig(input_norm="standardise", norm_dim=8)
    with pytest.raises(ValueError, match="input_norm"):
        HeadConfig(input_norm="zca")
    assert head_spec(build_head("non_linear", emb_dim=12, input_norm="pca_whiten", norm_dim=4))["norm_dim"] == 4


# --- hybrid rhythm view --------------------------------------------------------------


def test_rhythm_imputation_standardisation_and_flags():
    from src.models.heads import N_RHYTHM, WithRhythm

    h = WithRhythm(build_head("non_linear", emb_dim=8))
    raw = np.tile(np.arange(N_RHYTHM, dtype=float), (5, 1)) + np.arange(5)[:, None]
    raw[0, 0] = np.nan
    raw[1, 1] = 1e6  # outlier
    info = h.fit_rhythm_stats(raw)
    assert info["missing_frac"][0] == pytest.approx(0.2)
    assert float(h.r_median[0]) == pytest.approx(np.median([1, 2, 3, 4]))
    m = h.rhythm_matrix(raw).numpy()
    assert m.shape == (5, 2 * N_RHYTHM) and m[0, N_RHYTHM] == 1.0 and m[1, N_RHYTHM] == 0.0
    assert np.abs(m[:, :N_RHYTHM]).max() <= 5.0 + 1e-6
    with pytest.raises(RuntimeError, match="never fitted"):
        WithRhythm(build_head("non_linear", emb_dim=8)).rhythm_matrix(raw)


def test_fit_with_rhythm_learns_a_descriptor_signal():
    from src.eval import metrics as M
    from src.models.heads import N_RHYTHM

    rng = np.random.default_rng(1)
    n = 800
    x = rng.standard_normal((n, 12, 8)).astype(np.float32)
    r = rng.standard_normal((n, N_RHYTHM)) * 10 + 60
    y = (r[:, 3] + 3 * rng.standard_normal(n) > 65).astype(int)
    r[rng.random(n) < 0.1] = np.nan
    head, log = fit_head(x, y, HeadConfig(epochs=4, batch_size=32, learning_rate=1e-2, schedule="cosine",
                                          rhythm=True), seed=0, rhythm=r)
    assert log["rhythm"]["n_rows"] == n and M.auroc(y, predict_head(head, x, rhythm=r)) > 0.7
    with pytest.raises(ValueError, match="rhythm"):
        predict_head(head, x)


def test_p2n_is_logged_next_to_p2():
    rng = np.random.default_rng(0)
    y = (rng.random(600) < 0.3).astype(int)
    s = y + rng.standard_normal(600)
    nn6 = np.where(y == 1, (rng.random(600) < 0.5).astype(float), np.nan)
    ne = np.where(y == 1, (rng.random(600) < 0.4).astype(float), np.nan)
    out = H.val_metrics(HeadConfig(val_permutations=5), y, s, None, nn6, ne)
    assert {"p2n_near_normal", "p2n_abnormal", "p2n_gap"} <= set(out)
    assert out["p2n_gap"] == pytest.approx(out["p2n_abnormal"] - out["p2n_near_normal"])


CLASSICAL = REPO_ROOT / "data" / "cache" / "features" / "classical" / "feats.f32"
SIGNALS = REPO_ROOT / "data" / "cache" / "signals_250hz.f32"


@pytest.mark.skipif(not (CLASSICAL.is_file() and SIGNALS.is_file()), reason="caches not on disk")
def test_rhythm_from_signals_reproduces_the_cache_rows():
    from src.data import rhythm_view
    from src.data.signals import open_signal_cache

    cache = rhythm_view.open_cache()
    sig = open_signal_cache(SIGNALS)
    rows = np.array([0, 1, 5, 17, 20000, 300000, 350001])
    got = rhythm_view.from_signals(np.asarray(sig[rows], dtype=np.float32))
    want = rhythm_view.from_cache(cache, rows)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.allclose(np.nan_to_num(got), np.nan_to_num(want), rtol=1e-6, atol=1e-4)


SAMITROP = REPO_ROOT / "data" / "wfdb" / "samitrop"


@pytest.mark.skipif(not (CLASSICAL.is_file() and SAMITROP.is_dir()), reason="data not on disk")
def test_container_rhythm_descriptors_from_raw_records_match_the_cache():
    from src.container import journal_model as JM
    from src.data import rhythm_view

    meta = pd.read_parquet(REPO_ROOT / "data" / "cache" / "metadata.parquet", columns=["record"])
    row_of = {r: i for i, r in enumerate(meta["record"].astype(str))}
    recs = sorted(SAMITROP.glob("*.hea"))[:4]
    batch = torch.stack([JM.preprocess_record(str(h.with_suffix(""))) for h in recs])
    rows = np.array([row_of[f"samitrop/{h.stem}"] for h in recs])
    got = rhythm_view.from_signals(batch)
    want = rhythm_view.from_cache(rhythm_view.open_cache(), rows)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.allclose(np.nan_to_num(got), np.nan_to_num(want), rtol=1e-5, atol=1e-3)


# --- container parity for every new option --------------------------------------------


def _fit_small(feature_dim, **cfg):
    rng = np.random.default_rng(0)
    n = 400
    x = (rng.standard_normal((n, 12, feature_dim)) * np.geomspace(0.05, 5, feature_dim) + 3).astype(np.float32)
    y = (x[:, 0, -1] > 3).astype(int)
    age, sex = rng.uniform(20, 90, n), rng.choice(["Male", "Female"], n)
    from src.models.heads import N_RHYTHM
    r = rng.standard_normal((n, N_RHYTHM)) * 5 + 50
    six = (rng.random((n, 6)) < 0.1).astype(float)
    head, _ = fit_head(x, y, HeadConfig(epochs=1, batch_size=50, learning_rate=1e-3, schedule="cosine", **cfg),
                       seed=0, demo=(age, sex) if cfg.get("demographics") else None,
                       rhythm=r if cfg.get("rhythm") else None,
                       aux=aux_target_matrix(six, age, sex) if cfg.get("aux_lambda") else None)
    return head


@pytest.mark.parametrize("cfg", [
    dict(input_norm="standardise"), dict(input_norm="standardise_per_lead", demographics=True),
    dict(input_norm="pca_whiten", norm_dim=16, demographics=True, rhythm=True, aux_lambda=0.3),
    dict(rhythm=True), dict(kind="pooled_ensemble", head_kwargs=dict(pool="mean", lead_contrast=True),
                            input_norm="pca_whiten", norm_dim=8, weight_avg="ema", ema_decays=(0.9,))])
def test_container_applies_stored_transforms_identically(tmp_path, cfg):
    """Offline logits (fit_head + predict_head) == container logits (head.pt -> build_slot_head -> _score_batch)."""
    from scripts.container import export_model as EM
    from src import run as runmod
    from src.container import journal_model as JM
    from src.data import rhythm_view

    arch = dict(EM.TINY_ENCODER_ARCH)
    width = arch["embed_dim"]
    head = _fit_small(width, **cfg)
    kind = head_spec(head)["kind"]
    runmod.save_head(tmp_path, head, kind, "cls")
    out = tmp_path / "model"
    out.mkdir()
    torch.manual_seed(0)
    enc = JM.build_st_mem(arch)
    torch.save({"arch": arch, "state_dict": enc.state_dict()}, out / "encoder.pt")
    (out / "head_final.pt").write_bytes((tmp_path / "head.pt").read_bytes())
    spec = torch.load(out / "head_final.pt", weights_only=True)["spec"]
    man = {"format": JM.MANIFEST_FORMAT, "smoke": True, "output_slot": "final",
           "binarization": {"kind": "logit_threshold", "value": 0.0},
           "slots": [{"name": "final", "encoder": "encoder.pt", "encoder_arch": arch, "head": "head_final.pt",
                      "head_kind": kind, "feature": "cls", "preproc": "anchor_v1",
                      "demographics": bool(spec.get("demographics", False)),
                      "rhythm": bool(spec.get("rhythm", False))}]}
    (out / JM.MANIFEST_NAME).write_text(json.dumps(man))
    m = JM.JournalModel.load(out, device="cpu")
    assert all(np.isfinite(v).all() for v in m.self_test().values())
    gen = torch.Generator().manual_seed(1)
    t = torch.arange(2250, dtype=torch.float32) / 250.0
    ecg = torch.sin(2 * np.pi * 1.2 * t)[:, None] ** 21 * 3.0  # spiky ~72 bpm pseudo-ECG
    batch = torch.stack([ecg.repeat(1, 12) + 0.05 * torch.randn(2250, 12, generator=gen) for _ in range(3)])
    demo = [(60.0, "Male"), (None, None), (300, "Female")]
    got = np.array([d["final"] for d in m._score_batch(batch, demo if spec.get("demographics") else None)])
    feats = JM.encode(m.encoders["encoder.pt"], batch, "cls")
    want = predict_head(head, feats, demo=([a for a, _ in demo], [s for _, s in demo]) if spec.get("demographics")
                        else None, rhythm=rhythm_view.from_signals(batch) if spec.get("rhythm") else None)
    assert np.allclose(got, want, atol=1e-5)
    assert not any(k.startswith("aux.") or k.startswith("main.") for k in
                   torch.load(out / "head_final.pt", weights_only=True)["state_dict"])
