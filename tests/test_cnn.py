"""S3.4 supervised 1D ResNet (src/baselines/train_cnn.py) on a synthetic mini-world, CPU only.

The world is ``tests/test_run.py::make_world`` (800 records, 4 outer folds)
plus a synthetic ``[N, 2250, 12]`` signal cache written in ``tmp_path`` with
the documented sidecars and the metadata's ``records_sha256``; positives carry
a planted low-frequency component. The ResNet is shrunk (filters 4-8-8-8-8)
so a whole run takes seconds. Nothing under ``data/``, ``configs/splits`` or
``results/`` is touched.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src import run as runmod
from src.baselines import train_cnn as T
from src.baselines.resnet1d import PADDED_LEN, ResNet1d
from src.eval import registry as R

try:  # tests/ is not a package; pytest puts it on sys.path (prepend import mode)
    from test_run import N, make_world
except ImportError:  # pragma: no cover - other import modes
    import importlib.util
    _spec = importlib.util.spec_from_file_location("test_run", Path(__file__).with_name("test_run.py"))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    N, make_world = _mod.N, _mod.make_world

SMALL_EVAL = dict(battery=True, n_bootstrap=10, ci_permutations=4, point_permutations=50,
                  interior_point_permutations=8, p3_replicates=2, p3_prevalence=0.4, p4_max_train=300)
TINY_CNN = dict(epochs=2, patience=2, batch_size=64, eval_batch_size=128, num_workers=0, bf16=False,
                filters=[4, 8, 8, 8, 8], val_permutations=10, neg_per_epoch=200)


def _write_cache(tmp_path: Path, meta: pd.DataFrame) -> Path:
    from src.data.signals import records_sha256
    from src.objectives.data import write_signal_cache

    rng = np.random.default_rng(1)
    x = (0.3 * rng.standard_normal((len(meta), 2250, 12))).astype(np.float32)
    t = np.arange(2250, dtype=np.float32) / 250.0
    lab = meta["label_any_positive"].fillna(0).to_numpy()
    x[lab == 1] += np.sin(2 * np.pi * 1.0 * t)[None, :, None].astype(np.float32)
    path = tmp_path / "cache" / "signals_250hz.f32"
    write_signal_cache(path, x)
    side = Path(str(path) + ".json")
    d = json.loads(side.read_text())
    d["records_sha256"] = records_sha256(meta["record"].tolist())
    side.write_text(json.dumps(d))
    return path


@pytest.fixture
def world(tmp_path):
    meta, _ = make_world(tmp_path)
    _write_cache(tmp_path, meta)
    return tmp_path


def make_config(tmp_path: Path, **cnn_over) -> Path:
    cfg = dict(
        run_name="cnn_mini", model="baseline_resnet1d", objective="supervised", beta=None, task="S3.4",
        label_policy="any_positive", outer_fold=1,
        cnn=dict(TINY_CNN, signals=str(tmp_path / "cache" / "signals_250hz.f32"), **cnn_over),
        eval=dict(SMALL_EVAL),
        splits=str(tmp_path / "splits.json"), metadata=str(tmp_path / "cache" / "metadata.parquet"),
        features_root=str(tmp_path / "cache" / "features"),
        results_root=str(tmp_path / "runs"), registry_path=str(tmp_path / "registry.jsonl"), provisional=True,
    )
    p = tmp_path / "cnn.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def _world_meta(cfg_path: Path):
    cfg, _, _ = T.load_config(cfg_path)
    meta = runmod.load_world(cfg)
    lab = runmod.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[lab.index, "label"] = lab["label"].astype(float)
    return cfg, meta


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------


def test_resnet_shapes_and_layouts():
    m = ResNet1d(filters=[4, 8, 8, 8, 8]).eval()
    x = torch.randn(3, 2250, 12)
    assert m(x).shape == (3,)
    assert m.embed(x).shape == (3, 8 * PADDED_LEN // 4 ** 4)
    torch.testing.assert_close(m(x), m(x.transpose(1, 2)))  # leads-first accepted
    ref = ResNet1d()  # reference widths: 320 * 9 flattened
    assert ref.emb_dim == 320 * 9 and len(ref.res_blocks) == 4
    assert all(b.conv1.kernel_size == (17,) for b in ref.res_blocks)


# ---------------------------------------------------------------------------
# Leakage guard
# ---------------------------------------------------------------------------


def test_rows_never_touch_reporting_fold(world):
    cfg, meta = _world_meta(make_config(world))
    for k in range(4):
        for seed in range(3):
            rows = T.plan_cnn_rows(meta, k, seed)
            outer = meta["outer_fold"].to_numpy()
            inner = meta["inner_fold"].to_numpy()
            assert (outer[rows["train"]] != k).all() and (outer[rows["val"]] != k).all()
            assert (outer[rows["test"]] == k).all()
            assert (inner[rows["val"]] == seed % 4).all() and (inner[rows["train"]] != seed % 4).all()
            assert not set(rows["train"]) & set(rows["val"])


def test_leakage_guard_trips(world, monkeypatch):
    cfg, meta = _world_meta(make_config(world))
    # A pool that "forgets" to exclude fold k must raise, not warn.
    orig = runmod.assert_no_leakage
    calls = []
    monkeypatch.setattr(runmod, "assert_no_leakage", lambda o, k, w="training": (calls.append(w), orig(o, k, w)))
    T.plan_cnn_rows(meta, 1, 0)
    assert calls == ["training", "selection"]
    with pytest.raises(runmod.LeakageError):
        runmod.assert_no_leakage(meta["outer_fold"].to_numpy()[:50], int(meta["outer_fold"].iloc[0]))
    bad = meta.copy()
    bad.loc[bad.outer_fold == 1, "outer_fold"] = -2  # a reporting row mislabelled...
    bad.attrs = meta.attrs
    rows = T.plan_cnn_rows(bad, 1, 0)
    assert len(rows["test"]) == 0  # ...never lands in train (outer >= 0 is required)
    assert (bad["outer_fold"].to_numpy()[rows["train"]] >= 0).all()


def test_row_order_mismatch_refuses(world):
    side = world / "cache" / "signals_250hz.f32.json"
    d = json.loads(side.read_text())
    d["records_sha256"] = "0" * 64
    side.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="record order"):
        T.run(make_config(world), seed=0, outer_fold=1, verbose=False)


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------


def test_one_step_lowers_loss():
    torch.manual_seed(0)
    m = ResNet1d(filters=[4, 8, 8, 8, 8], dropout=0.0)
    x = torch.randn(32, 2250, 12)
    y = (torch.arange(32) % 2).float()
    x[y == 1] += 0.5
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    m.train()
    l0 = loss_fn(m(x), y)
    opt.zero_grad()
    l0.backward()
    opt.step()
    l1 = loss_fn(m(x), y)
    assert float(l1) < float(l0)


def test_epoch_rows_keep_every_positive():
    rng = np.random.default_rng(0)
    rows = np.arange(1000)
    y = (rows % 10 == 0).astype(int)
    er = T.epoch_rows(rows, y, 200, rng)
    assert set(rows[y == 1]) <= set(er) and len(er) == 100 + 200 and len(set(er)) == len(er)
    assert len(T.epoch_rows(rows, y, None, rng)) == 1000


def test_random_shift_zero_fills():
    x = torch.arange(10, dtype=torch.float32)[None, :, None].repeat(4, 1, 2)
    y = T.random_shift(x, 3, torch.Generator().manual_seed(0))
    assert y.shape == x.shape
    for i in range(4):
        nz = y[i, :, 0][y[i, :, 0] != 0]
        assert torch.all(nz[1:] - nz[:-1] == 1)  # contiguous, order kept
    assert torch.equal(T.random_shift(x, 0, torch.Generator()), x)


def test_deterministic_under_seed(world):
    cfg, meta = _world_meta(make_config(world))
    rows = T.plan_cnn_rows(meta, 1, 0)
    sig = Path(cfg["cnn"]["signals"])
    outs = []
    for _ in range(2):
        model, log = T.fit_cnn(sig, len(meta), meta, rows, cfg["cnn"], 0, torch.device("cpu"), verbose=False)
        outs.append((T.predict(model, sig, len(meta), rows["test"], torch.device("cpu"), cfg["cnn"]), log))
    np.testing.assert_array_equal(outs[0][0], outs[1][0])
    assert [h["train_loss"] for h in outs[0][1]["history"]] == [h["train_loss"] for h in outs[1][1]["history"]]
    model3, _ = T.fit_cnn(sig, len(meta), meta, rows, cfg["cnn"], 1, torch.device("cpu"), verbose=False)
    assert not np.array_equal(T.predict(model3, sig, len(meta), rows["test"], torch.device("cpu"), cfg["cnn"]),
                              outs[0][0])


# ---------------------------------------------------------------------------
# End to end: registry rows
# ---------------------------------------------------------------------------


def test_end_to_end_registry_rows(world):
    cfg_path = make_config(world)
    s = T.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    run_dir = world / "runs" / "cnn_mini_f1_s0"
    assert s["run_id"] == "cnn_mini_f1_s0"
    for f in ("cnn.pt", "config.yaml", "run.json", "preds_outer_fold_all.parquet", "preds_train_pool_f1.parquet"):
        assert (run_dir / f).is_file(), f
    blob = torch.load(run_dir / "cnn.pt", map_location="cpu", weights_only=True)
    m = ResNet1d(filters=blob["arch"]["filters"])
    m.load_state_dict(blob["state_dict"], strict=True)

    rows = list(R.read(world / "registry.jsonl"))
    assert rows and all(r["run_id"] == "cnn_mini_f1_s0" for r in rows)
    for r in rows:
        R.validate(r)
        assert r["model"] == "baseline_resnet1d" and r["objective"] == "supervised" and r.get("beta") is None
        assert r["split"] == "outer_fold_1" and r["seed"] == 0 and r["provisional"] is True
        assert "task=S3.4" in r["notes"] and "policy=any_positive" in r["notes"]
    sets = {r["eval_set"] for r in rows}
    assert {"outer_fold_all", "P2_near_normal", "P5_worst_group"} <= sets
    assert any(e.startswith("P4_probe_") for e in sets)
    assert any(e.startswith("P3_hard_negatives") for e in sets)

    # The reporting fold's predictions are exactly fold 1, and nothing from it was trained on.
    preds = pd.read_parquet(run_dir / "preds_outer_fold_all.parquet")
    tr = pd.read_parquet(run_dir / "preds_train_pool_f1.parquet")
    assert not set(preds["record"]) & set(tr["record"])
    run_json = json.loads((run_dir / "run.json").read_text())
    assert run_json["fit_log"]["select_metric"] == "p2_near_normal" and run_json["inner_fold_val"] == 0

    with pytest.raises(runmod.ExistingRunError):
        T.run(cfg_path, seed=0, outer_fold=1, verbose=False)


def test_config_validation(world, tmp_path):
    p = make_config(world, select_metric="auroc")
    with pytest.raises(ValueError, match="select_metric"):
        T.load_config(p)
    cfg = yaml.safe_load(make_config(world).read_text())
    cfg["head"] = {"epochs": 1}
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="head"):
        T.load_config(bad)


def test_shipped_config_parses():
    repo = Path(__file__).resolve().parents[1]
    cfg, _, _ = T.load_config(repo / "configs" / "baselines" / "resnet1d.yaml")
    assert cfg["model"] == "baseline_resnet1d" and cfg["task"] == "S3.4"
    assert cfg["cnn"]["shift_max_s"] == 0.0 and cfg["cnn"]["select_metric"] == "p2_near_normal"
    assert cfg["eval"]["n_bootstrap"] == 1000
