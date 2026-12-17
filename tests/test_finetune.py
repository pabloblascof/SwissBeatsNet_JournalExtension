"""src/train/finetune.py on a synthetic mini-world with a tiny ST_MEM (CPU only).

The world is ``tests/test_run.py::make_world`` (metadata, frozen splits,
labels) plus a synthetic signal cache with a planted class signal. The real
``results/`` and ``data/`` are never touched.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src import run as RUN
from src.data import features as F
from src.eval import registry as R
from src.models.heads import EnsembleHead
from src.objectives import data as D
from src.objectives.model import TINY_ARCH, build_encoder, save_encoder
from src.train import finetune as FT
try:  # tests/ is not a package; pytest puts it on sys.path (prepend import mode)
    from test_run import N, make_world
except ImportError:  # pragma: no cover
    from tests.test_run import N, make_world

TINY_W = TINY_ARCH["embed_dim"]


@pytest.fixture
def tiny_features(monkeypatch):
    """The feature cache layout is [N, 12, 768]; the tiny encoder is 32 wide."""
    monkeypatch.setattr(F, "EMB_DIM", TINY_W)
    monkeypatch.setattr(F, "ROW_BYTES", 12 * TINY_W * 4)


def _world(tmp_path, **ft_over):
    meta, splits = make_world(tmp_path)
    x = D.synthetic_signals(N, seed=1)
    lab = meta["label_any_positive"].fillna(0).to_numpy()
    t = np.arange(x.shape[1]) / 250.0
    x[lab == 1] += (0.8 * np.sin(2 * np.pi * 7.0 * t))[None, :, None].astype(np.float32)
    D.write_signal_cache(tmp_path / "cache" / "signals.f32", x)
    enc = build_encoder("per_lead", "scratch", arch=TINY_ARCH, seed=0)
    save_encoder(enc, tmp_path / "tiny_encoder.pt")
    ft = dict(init_encoder=str(tmp_path / "tiny_encoder.pt"), unfreeze_blocks=1, lr_encoder=1e-3,
              lr_head=3e-3, epochs=2, records_per_epoch=192, batch_size=32, head_init="scratch",
              aug_prob=0.5, val_permutations=20, num_workers=0, infer_batch=64, feature_batch=64,
              amp=False, min_positives_per_group=2, min_negatives_per_group=2)
    ft.update(ft_over)
    cfg = dict(
        run_name="ftmini", task="S5.1", model="ftmini", objective="finetune", beta=None,
        label_policy="any_positive", outer_fold=1, finetune=ft,
        eval=dict(battery=True, n_bootstrap=10, ci_permutations=4, point_permutations=50,
                  interior_point_permutations=8, p3_replicates=2, p3_prevalence=0.4, p4_max_train=300),
        splits=str(tmp_path / "splits.json"), metadata=str(tmp_path / "cache" / "metadata.parquet"),
        features_root=str(tmp_path / "cache" / "features"), signals=str(tmp_path / "cache" / "signals.f32"),
        results_root=str(tmp_path / "runs"), registry_path=str(tmp_path / "registry.jsonl"), provisional=True,
    )
    p = tmp_path / "ftmini.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p, meta


def _meta_with_labels(cfg_path):
    cfg, _, _, _ = FT.load_config(cfg_path)
    return FT._world(cfg)


def test_plan_rows_excludes_reporting_fold_and_uses_seed_inner_fold(tmp_path):
    cfg_path, _ = _world(tmp_path)
    meta = _meta_with_labels(cfg_path)
    usable = np.ones(len(meta), dtype=bool)
    for seed in (0, 1, 2):
        rows = FT.plan_rows(meta, 1, seed, usable)
        outer, inner = meta["outer_fold"].to_numpy(), meta["inner_fold"].to_numpy()
        assert (outer[rows["train"]] != 1).all() and (outer[rows["val"]] != 1).all()
        assert (inner[rows["val"]] == seed % 4).all() and (inner[rows["train"]] != seed % 4).all()
        assert (outer[rows["test"]] == 1).all()
        assert not set(rows["train"]) & set(rows["val"])
    with pytest.raises(RUN.LeakageError):
        RUN.assert_no_leakage(meta["outer_fold"].to_numpy()[rows["test"]], 1)


def test_pilot_never_reads_reporting_fold_signals(tmp_path, monkeypatch):
    cfg_path, _ = _world(tmp_path, epochs=1)
    meta = _meta_with_labels(cfg_path)
    read: list[int] = []
    orig = FT._BatchSet.__getitem__

    def spy(self, i):
        read.extend(int(r) for r in self.batches[i])
        return orig(self, i)

    monkeypatch.setattr(FT._BatchSet, "__getitem__", spy)
    s = FT.run(cfg_path, seed=0, outer_fold=1, pilot=True, verbose=False)
    assert s["pilot"] and read
    assert (meta["outer_fold"].to_numpy()[np.unique(read)] != 1).all()
    assert not list(R.read(tmp_path / "registry.jsonl"))


def test_configure_trainable():
    enc = build_encoder("per_lead", "scratch", arch=dict(TINY_ARCH, depth=3), seed=0)
    assert FT.configure_trainable(enc, 0) == [] and not any(p.requires_grad for p in enc.parameters())
    groups = FT.configure_trainable(enc, 1)
    assert [g["name"] for g in groups] == ["block2", "norm"]
    assert all(p.requires_grad for p in enc.encoder.block2.parameters())
    assert not any(p.requires_grad for p in enc.encoder.block1.parameters())
    groups = FT.configure_trainable(enc, 3)
    assert groups[-1]["name"] == "embeddings" and enc.encoder.pos_embedding.requires_grad
    ft = FT.FinetuneConfig(lr_encoder=1.0, layer_decay=0.5, lr_head=7.0)
    pg = FT.param_groups(groups, torch.nn.Linear(2, 1), ft)
    lrs = {g["name"]: g["lr"] for g in pg}
    assert lrs == {"block0": 0.25, "block1": 0.5, "block2": 1.0, "norm": 1.0, "embeddings": 0.125, "head": 7.0}


def test_one_step_lowers_loss():
    torch.manual_seed(0)
    enc = build_encoder("per_lead", "scratch", arch=dict(TINY_ARCH, depth=2), seed=0)
    head = EnsembleHead(n_leads=12, emb_dim=TINY_W, dropout=0.0)
    model = FT.FinetuneModel(enc, head)
    ft = FT.FinetuneConfig(unfreeze_blocks=1, lr_encoder=1e-3, lr_head=1e-2, weight_decay=0.0)
    opt = torch.optim.AdamW(FT.param_groups(FT.configure_trainable(enc, 1), head, ft), weight_decay=0.0)
    x = torch.from_numpy(D.synthetic_signals(16, seed=3)).permute(0, 2, 1).contiguous()
    y = torch.tensor([0.0, 1.0] * 8)
    x[y == 1] += 0.5
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.eval()
    before = float(loss_fn(model(x), y))
    frozen_before = {n: p.detach().clone() for n, p in enc.named_parameters() if not p.requires_grad}
    model.train()
    loss = loss_fn(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    model.eval()
    after = float(loss_fn(model(x), y))
    assert after < before
    assert frozen_before  # patch embedding etc. are frozen at unfreeze_blocks=1 < depth
    for n, p in enc.named_parameters():
        if n in frozen_before:
            assert torch.equal(frozen_before[n], p), n


def test_select_candidate_guard():
    h = lambda p2, wg: {"metrics": {"p2_near_normal_tpr_at_5": p2, "worst_group_tpr_at_5": wg}}  # noqa: E731
    i, d = FT.select_candidate([h(0.3, 0.2), h(0.5, 0.1), h(0.4, 0.19)], tol=0.02)
    assert i == 2 and d["eligible"] == [True, False, True]
    assert FT.select_candidate([h(0.3, 0.2), h(0.2, 0.3)], tol=0.02)[0] == 0


def test_end_to_end_saves_reloads_registers_and_features_match(tmp_path, tiny_features):
    cfg_path, _ = _world(tmp_path)
    s = FT.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    run_dir = tmp_path / "runs" / "ftmini_f1_s0"
    assert s["run_id"] == "ftmini_f1_s0"
    for f in ("encoder.pt", "head.pt", "run.json", "config.yaml", "train_done.json",
              "preds_outer_fold_all.parquet", "preds_train_pool_f1.parquet"):
        assert (run_dir / f).is_file(), f

    rows = list(R.read(tmp_path / "registry.jsonl"))
    assert rows and all(r["run_id"] == "ftmini_f1_s0" for r in rows)
    assert all("task=S5.1" in r["notes"] and "policy=any_positive" in r["notes"] for r in rows)
    assert {r["model"] for r in rows} == {"ftmini"} and {r["objective"] for r in rows} == {"finetune"}
    assert {r["split"] for r in rows} == {"outer_fold_1"}
    assert {"outer_fold_all", "P2_near_normal", "P5_worst_group"} <= {r["eval_set"] for r in rows}

    # reload encoder + head and check the feature cache and the scores
    from src.models import anchor as A
    from src.train.head import predict_head

    enc = A.load_encoder_from_file(run_dir / "encoder.pt")
    blob = torch.load(run_dir / "head.pt", map_location="cpu", weights_only=True)
    assert blob["kind"] == "non_linear" and blob["feature"] == "cls" and blob["emb_dim"] == TINY_W
    head = EnsembleHead(n_leads=12, emb_dim=TINY_W)
    head.load_state_dict(blob["state_dict"])
    feats = F.open_features("ftmini_f1_s0", tmp_path / "cache" / "features")
    assert feats["meta"]["complete"] and feats["meta"]["sha256"] == A.sha256_of_file(run_dir / "encoder.pt")
    sig = D.open_signal_cache(tmp_path / "cache" / "signals.f32")
    idx = np.arange(0, N, 97)
    ref = A.encode(enc, torch.from_numpy(np.array(sig[idx])))["cls"].numpy()
    np.testing.assert_allclose(np.asarray(feats["cls"][idx]), ref, rtol=1e-4, atol=1e-5)

    preds = pd.read_parquet(run_dir / "preds_outer_fold_all.parquet")
    meta = _meta_with_labels(cfg_path)
    pos = pd.Series(np.arange(len(meta)), index=meta["record"])[preds["record"]].to_numpy()
    want = predict_head(head, np.asarray(feats["cls"][pos]))
    np.testing.assert_allclose(preds["score"].to_numpy(), want, rtol=1e-4, atol=1e-5)

    rj = json.loads((run_dir / "run.json").read_text())
    assert rj["encoder"]["id"] == "ftmini_f1_s0" and rj["finetune"]["selected_tag"] in (
        "init", "epoch0", "epoch1")
    # an existing run is refused without --force
    with pytest.raises(RUN.ExistingRunError):
        FT.run(cfg_path, seed=0, outer_fold=1, verbose=False)


def test_finetuned_run_exports_and_container_serves_it(tmp_path, tiny_features):
    from scripts.container import export_model as EM
    from src.container import journal_model as JM

    cfg_path, _ = _world(tmp_path, epochs=1)
    FT.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    run_dir = tmp_path / "runs" / "ftmini_f1_s0"
    out = tmp_path / "model"
    assert EM.main(["--out", str(out), "--slot", f"final={run_dir}"]) == 0
    man = json.loads((out / "journal_manifest.json").read_text())
    slot = man["slots"][0]
    assert slot["encoder"] == "encoder.pt" and slot["feature"] == "cls"
    assert man["binarization"]["threshold_source"]["files"] == ["preds_train_pool_f1.parquet"]
    m = JM.JournalModel.load(out, device="cpu")

    from src.models import anchor as A
    enc = A.load_encoder_from_file(run_dir / "encoder.pt")
    head = EnsembleHead(n_leads=12, emb_dim=TINY_W)
    head.load_state_dict(torch.load(run_dir / "head.pt", weights_only=True)["state_dict"])
    model = FT.FinetuneModel(enc, head).eval()
    x = torch.from_numpy(D.synthetic_signals(3, seed=9))  # [B, 2250, 12]
    got = [s["final"] for s in m._score_batch(x)]
    with torch.no_grad():
        want = model(x.permute(0, 2, 1).contiguous()).numpy()
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


def test_natural_sampler_and_pos_weight():
    y = np.array([0] * 90 + [1] * 10)
    g = torch.Generator().manual_seed(0)
    d = FT.epoch_draws(y, 100, g, "natural")
    assert sorted(d.tolist()) == list(range(100))  # a permutation: no replacement within an epoch
    b = FT.epoch_draws(y, 4000, g, "balanced")
    assert 0.45 < y[b].mean() < 0.55
    assert FT.resolve_pos_weight("auto", y) == 9.0 and FT.resolve_pos_weight(None, y) is None
    assert FT.resolve_pos_weight(3, y) == 3.0


def test_direct_cleaning_equals_operator():
    from src.objectives import synth_acq as SA

    rng = np.random.default_rng(0)
    c = FT.DirectAnchorCleaning(operator_lengths=())
    for n in (1901, 2250, 40):
        v = rng.standard_normal((2, 12, n))
        want = v @ SA.anchor_clean_operator(n).T
        np.testing.assert_allclose(c.clean_np(v), want, rtol=1e-8, atol=1e-8)
    # batch path: a rare-length record through the direct path equals the dense cleaner
    x = torch.zeros(3, 12, 2250)
    x[0, :, 100:2001] = torch.randn(12, 1901)
    x[1] = torch.randn(12, 2250)
    x[2, :, 208:2042] = torch.randn(12, 1834)
    m = SA.support_mask(x)
    d = torch.randn_like(x) * m
    got = FT.DirectAnchorCleaning(operator_lengths=(1834,))(d, m)
    ref = SA.AnchorCleaning()(d, m)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


# --- S4C wave B, FTw ft_wise (amendment B2, R6 B5) ----------------------------------------------------------


def _inner3_rows(meta, k=1, j=3):
    """Rows of inner fold j inside fold k's pool, and fold k's own rows (both must never train)."""
    outer, inner = meta["outer_fold"].to_numpy(), meta["inner_fold"].to_numpy()
    held = np.flatnonzero((outer != k) & (outer >= 0) & (inner == j))
    return held, np.flatnonzero(outer == k)


def test_ftw_holds_inner_fold_3_out_of_training_and_scores_it(tmp_path, tiny_features, monkeypatch):
    cfg_path, _ = _world(tmp_path, holdout_inner_fold=3, select="none", wise_alpha=0.5, epochs=1)
    meta = _meta_with_labels(cfg_path)
    held, fold_k = _inner3_rows(meta)
    read: list[int] = []
    orig = FT._BatchSet.__getitem__

    def spy(self, i):
        read.extend(int(r) for r in self.batches[i])
        return orig(self, i)

    monkeypatch.setattr(FT._BatchSet, "__getitem__", spy)
    s = FT.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    assert read and not np.isin(read, held).any() and not np.isin(read, fold_k).any()
    assert s["inner_eval_fold"] == 3 and s["inner_fold"] is None and s["n_val"] == 0
    rows = list(R.read(tmp_path / "registry.jsonl"))
    assert {r["split"] for r in rows} == {"outer_fold_1_inner3"}
    preds = pd.read_parquet(tmp_path / "runs" / "ftmini_f1_s0" / "preds_outer_fold_all.parquet")
    labelled_held = set(meta["record"].to_numpy()[held][meta["label"].notna().to_numpy()[held]])
    assert set(preds["record"]) == labelled_held  # the scored fold is inner fold 3 of fold 1's pool
    done = json.loads((tmp_path / "runs" / "ftmini_f1_s0" / "train_done.json").read_text())
    assert done["selected_tag"] == "wise0.5_final" and done["history"] == [] and done["wise"]["alpha"] == 0.5


def _train_once(tmp_path, alpha, seed=0):
    cfg_path, _ = _world(tmp_path, holdout_inner_fold=3, select="none", wise_alpha=alpha, epochs=1,
                         records_per_epoch=64)
    cfg, _, _, ft = FT.load_config(cfg_path)
    meta = RUN.inner_eval_world(FT._world(cfg), 1, 3)
    cache = tmp_path / "cache" / "signals.f32"
    n_rows, _, usable = D.cache_status(cache)
    rows = FT.plan_rows(meta, 1, seed, usable, select="none")
    torch.manual_seed(seed)
    enc = FT.load_init_encoder(ft.init_encoder, "cpu")
    head, _ = FT.init_head(ft, cfg, meta, rows, TINY_W, seed, "cpu")
    model = FT.FinetuneModel(enc, head)
    lp = FT._snapshot(model)
    info = FT.train(model, ft, meta, rows, cache, n_rows, seed, "cpu", verbose=False)
    return lp, FT._snapshot(model), info


def test_wise_alpha_zero_is_the_lp_model_and_one_the_fine_tuned_one(tmp_path):
    lp0, out0, info0 = _train_once(tmp_path / "a0", 0.0)
    assert all(torch.equal(lp0[k], out0[k]) for k in lp0)  # alpha = 0: the LP model, bit for bit
    assert info0["wise"]["n_tensors_interpolated"] > 0  # ... although training did move weights
    lp1, ft1, _ = _train_once(tmp_path / "a1", None)
    _, out1, _ = _train_once(tmp_path / "a2", 1.0)
    assert all(torch.equal(ft1[k], out1[k]) for k in ft1)  # alpha = 1: the fine-tuned model
    _, half, _ = _train_once(tmp_path / "a3", 0.5)
    for k in lp1:
        if torch.equal(lp1[k], ft1[k]):
            assert torch.equal(half[k], lp1[k]), k  # untrained tensors are untouched
        else:
            torch.testing.assert_close(half[k], 0.5 * lp1[k] + 0.5 * ft1[k])
    with pytest.raises(ValueError):
        FT.wise_state({"a": torch.zeros(2, dtype=torch.long)}, {"a": torch.ones(2, dtype=torch.long)}, 0.5)


def test_existing_finetune_configs_keep_their_defaults_and_hash():
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    for p in sorted((repo / "configs" / "finetune").glob("ft_k*.yaml")):
        _, _, _, ft = FT.load_config(p)
        assert (ft.holdout_inner_fold, ft.select, ft.wise_alpha) == (None, "inner", None), p.name
    rj = repo / "results" / "runs" / "ft_k4_lr1e-5_f0_s0" / "run.json"
    if rj.is_file():
        _, _, sha, _ = FT.load_config(repo / "configs" / "finetune" / "ft_k4_lr1e-5.yaml")
        assert sha == json.loads(rj.read_text())["config_sha"]
    for bad in (dict(select="best"), dict(wise_alpha=1.5), dict(holdout_inner_fold=3)):
        with pytest.raises(ValueError):
            FT.FinetuneConfig(**bad)


def test_ftw_configs_follow_r6_b5():
    from pathlib import Path

    from scripts.experiments import ftw_configs as FC

    repo = Path(__file__).resolve().parents[1]
    from scripts.experiments.own_encoder_queue import HEAD_VARIANTS

    for fam, items in FC.FAMILIES.items():
        for k, enc, variant in items:
            p = FC.path_for(enc, k, variant)
            assert p.is_file(), p
            cfg, _, _, ft = FT.load_config(p)
            assert (ft.unfreeze_blocks, ft.layer_decay, ft.lr_encoder, ft.lr_head, ft.records_per_epoch, ft.epochs,
                    ft.aug_prob, ft.holdout_inner_fold, ft.select, ft.wise_alpha, ft.head_init) == (
                4, 0.75, 1e-4, 1e-4, 40000, 10, 0.0, 3, "none", 0.5, "anchor_fit")
            assert ft.init_encoder == f"results/runs/{enc}/encoder.pt" and ft.head_init_features == enc
            assert cfg["outer_fold"] == k and cfg["prelink_bulk"] is True
            if variant is None:
                assert cfg["run_name"] == f"own_inner3_ftw_{enc}" and cfg["split_suffix"] == "c_ftw"
                assert ft.train_sources is None
            else:  # B2.1: the H1 / H2 variant's training rows, its own split and run names
                assert ft.train_sources == HEAD_VARIANTS[variant]["train_sources"]
                assert cfg["split_suffix"] == f"c_{variant}_ftw" and cfg["run_name"] == f"own_inner3_ftw_{variant}_{enc}"
    assert [k for k, _, _ in FC.FAMILIES["e1"]] == [1, 2, 3, 4]
    assert (repo / "configs" / "finetune").is_dir()


def test_ftw2_configs_follow_r8_w2():
    """S4C wave C W2 `ftw2_e1` (C1, R8 §3.3): FTw on E1, folds 1-4, with the top 2 blocks trained; every other
    setting is FTw's."""
    from scripts.experiments import ftw_configs as FC

    assert [k for k, _ in FC.FTW2_ITEMS] == [1, 2, 3, 4]
    for k, enc in FC.FTW2_ITEMS:
        p = FC.path_ftw2(enc, k)
        assert p.is_file(), p
        cfg, _, _, ft = FT.load_config(p)
        assert (ft.unfreeze_blocks, ft.layer_decay, ft.lr_encoder, ft.lr_head, ft.records_per_epoch, ft.epochs,
                ft.batch_size, ft.warmup_frac, ft.grad_clip, ft.sampler, ft.aug_prob, ft.holdout_inner_fold,
                ft.select, ft.wise_alpha, ft.head_init, ft.weight_decay) == (
            2, 0.75, 1e-4, 1e-4, 40000, 10, 64, 0.1, 1.0, "balanced", 0.0, 3, "none", 0.5, "anchor_fit", 0.05)
        assert ft.init_encoder == f"results/runs/{enc}/encoder.pt" and ft.head_init_features == enc
        assert enc == f"own_mc_mse_per_lead_b1_f{k}_s0" and cfg["outer_fold"] == k and cfg["prelink_bulk"] is True
        assert (cfg["run_name"], cfg["model"], cfg["split_suffix"]) == (
            f"own_inner3_ftw2_{enc}", f"own_ftw2_{enc}", "c_ftw2")
        assert ft.train_sources is None
        base = FC.config(enc, k)
        base["finetune"]["unfreeze_blocks"] = 2
        assert {x: y for x, y in FC.config_ftw2(enc, k).items() if x not in ("run_name", "model", "split_suffix")} \
            == {x: y for x, y in base.items() if x not in ("run_name", "model", "split_suffix")}



def test_train_sources_restrict_the_fine_tuning_and_the_lp_head(tmp_path, monkeypatch):
    """B2.1: on an H1 / H2 choice, FTw trains -- and fits its LP head -- on the variant's training rows only."""
    cfg_path, _ = _world(tmp_path, holdout_inner_fold=3, select="none", wise_alpha=0.5, epochs=1,
                         train_sources=["CODE-15%", "SaMi-Trop"])
    cfg, _, _, ft = FT.load_config(cfg_path)
    meta = RUN.inner_eval_world(FT._world(cfg), 1, 3)
    n_rows, _, usable = D.cache_status(tmp_path / "cache" / "signals.f32")
    rows = FT.plan_rows(meta, 1, 0, usable, select="none", train_sources=ft.train_sources)
    full = FT.plan_rows(meta, 1, 0, usable, select="none")
    src = meta["source"].to_numpy()
    assert set(src[rows["train"]]) == {"CODE-15%", "SaMi-Trop"} and "PTB-XL" in set(src[full["train"]])
    assert set(rows["train"]) == set(full["train"][np.isin(src[full["train"]], ["CODE-15%", "SaMi-Trop"])])
    # the LP head (anchor_fit) is fitted on exactly those rows
    from src.train import head as TH

    seen = {}
    orig = TH.fit_head

    def spy(feats, labels, *a, **kw):
        seen["n"] = len(labels)
        seen["rows"] = np.asarray(getattr(feats, "_rows", []))
        return orig(feats, labels, *a, **kw)

    monkeypatch.setattr(TH, "fit_head", spy)
    lp_ft = FT.FinetuneConfig(head_init="anchor_fit", head_init_features="anchor_good_disco", epochs=1,
                              train_sources=["CODE-15%", "SaMi-Trop"], holdout_inner_fold=3, select="none")
    FT.init_head(lp_ft, cfg, meta, rows, 768, 0, "cpu")
    assert seen["n"] == len(rows["train"]) and np.array_equal(seen["rows"], rows["train"])
    # and the run's training draws come only from those sources
    read: list[int] = []
    orig_get = FT._BatchSet.__getitem__

    def spy_get(self, i):
        read.extend(int(r) for r in self.batches[i])
        return orig_get(self, i)

    monkeypatch.setattr(FT._BatchSet, "__getitem__", spy_get)
    FT.run(cfg_path, seed=0, outer_fold=1, pilot=True, verbose=False)
    assert read and set(src[np.unique(read)]) <= {"CODE-15%", "SaMi-Trop"}
    with pytest.raises(ValueError):
        FT.FinetuneConfig(train_sources="CODE-15%")
    assert FT.FinetuneConfig().train_sources is None
