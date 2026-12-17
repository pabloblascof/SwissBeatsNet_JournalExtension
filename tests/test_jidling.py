"""S3.10 Jidling reference (src/baselines/train_jidling.py, src/data/signals_jidling.py), CPU only.

Preprocessing tests are pure. The model tests import the reference's own
``resnet.py`` from the pinned clone under ``data/external/ecg-chagas`` and
skip when it is absent. The end-to-end run uses ``tests/test_run.py``'s
synthetic world with a ``[N, 256, 12]`` cache (lengths 256-64-16-4-1) so it
takes seconds; nothing under ``data/cache``, ``configs/splits`` or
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
from src.baselines import train_jidling as J
from src.data import signals_jidling as SJ
from src.eval import registry as R

try:
    from test_run import make_world
except ImportError:  # pragma: no cover
    import importlib.util
    _spec = importlib.util.spec_from_file_location("test_run", Path(__file__).with_name("test_run.py"))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    make_world = _mod.make_world

REPO = Path(__file__).resolve().parents[1]
CLONE = REPO / "data" / "external" / "ecg-chagas"
needs_clone = pytest.mark.skipif(not (CLONE / "resnet.py").is_file(), reason="reference clone absent")
T_LEN = 256
SMALL_EVAL = dict(battery=True, n_bootstrap=10, ci_permutations=4, point_permutations=50,
                  interior_point_permutations=8, p3_replicates=2, p3_prevalence=0.4, p4_max_train=300)
TINY = dict(epochs=3, batch_size=16, eval_batch_size=128, num_workers=0, net_filter_size=[4, 8, 8, 8, 8],
            net_seq_length=[T_LEN, 64, 16, 4, 1], val_permutations=10, reference_repo=str(CLONE))


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def test_reference_input_pads_centred_in_mv():
    x = np.ones((2934, 12))
    y = SJ.to_reference_input(x, 400)
    assert y.shape == (4096, 12) and y.dtype == np.float32
    left = (4096 - 2934) // 2
    assert (y[:left] == 0).all() and (y[left + 2934:] == 0).all() and (y[left:left + 2934] == 1).all()
    assert SJ.to_reference_input(np.ones((4096, 12)), 400).min() == 1  # full length: untouched, no gain


def test_reference_input_resamples_500_to_400_and_zeroes_nan():
    t = np.arange(5000) / 500.0
    x = np.repeat(np.sin(2 * np.pi * 1.0 * t)[:, None], 12, axis=1)
    x[10, 3] = np.nan
    y = SJ.to_reference_input(x, 500)
    assert np.isfinite(y).all()
    left = (4096 - 4000) // 2
    assert (y[:left] == 0).all() and (y[left + 4000:] == 0).all()
    ref = np.sin(2 * np.pi * 1.0 * np.arange(4000) / 400.0)
    np.testing.assert_allclose(y[left + 200:left + 3800, 0], ref[200:3800], atol=1e-2)


def test_reference_input_centre_crops_long_records():
    x = np.arange(5000, dtype=float)[:, None].repeat(12, 1)
    y = SJ.to_reference_input(x, 400)
    assert y[0, 0] == (5000 - 4096) // 2 and y[-1, 0] == (5000 - 4096) // 2 + 4095


# ---------------------------------------------------------------------------
# Streams and the loss subset
# ---------------------------------------------------------------------------


def test_streams_and_epoch_batches_follow_reference_loaders():
    src = np.array(["SaMi-Trop"] * 10 + ["CODE-15%"] * 7 + ["PTB-XL"] * 3)
    rows = np.arange(20)
    s1, s2 = J.split_streams(rows, src, "SaMi-Trop", np.random.default_rng(0))
    assert set(s1) == set(range(10)) and set(s2) == set(range(10, 20))
    st = J.Stream2(s2)
    b = J.epoch_batches(s1, st, 8, 0.5)
    assert [len(x) for x in b] == [8, 8, 4]  # 4+4, 4+4, 2+2: stream 2 yields its short tail, as the reference
    assert set(np.concatenate([b[0][:4], b[1][:4], b[2][:2]])) == set(s1)
    assert list(np.concatenate([b[0][4:], b[1][4:], b[2][2:]])) == list(s2)
    # stream 2 wraps like ECGDataloaderH5(cont_from_start=True): short batch at the end, then restart
    st2 = J.Stream2(np.arange(10))
    assert [len(st2.take(4)) for _ in range(4)] == [4, 4, 2, 4]


def test_loss_subset_is_reference_shaped_and_inside_val():
    src = np.array(["SaMi-Trop"] * 5 + ["CODE-15%"] * 50)
    val = np.arange(55)
    pos = J.loss_subset(val, src, "SaMi-Trop", 2.0, np.random.default_rng(0))
    assert (src[val[pos]] == "SaMi-Trop").sum() == 5 and (src[val[pos]] != "SaMi-Trop").sum() == 10
    assert len(set(pos)) == len(pos) and pos.max() < len(val)


# ---------------------------------------------------------------------------
# The reference network
# ---------------------------------------------------------------------------


@needs_clone
def test_reference_net_is_the_clones_resnet():
    j = dict(J.JIDLING_DEFAULTS, reference_repo=str(CLONE))
    m = J.ReferenceNet(j).eval()
    assert type(m.net).__module__ == "jidling_reference_resnet"
    x = torch.randn(2, 4096, 12)
    assert m(x).shape == (2,) and m.embed(x).shape == (2, 320 * 16)
    with torch.no_grad():
        torch.testing.assert_close(m(x), m.net.lin(m.embed(x)).squeeze(-1))
        torch.testing.assert_close(m(x), m.net(x.transpose(1, 2)).squeeze(-1))
    with pytest.raises(RuntimeError, match="pins"):
        J.load_reference_resnet(CLONE, "0" * 40)


# ---------------------------------------------------------------------------
# End to end on the synthetic world
# ---------------------------------------------------------------------------


def _write_cache(tmp_path: Path, meta: pd.DataFrame) -> Path:
    from src.data.signals import records_sha256

    rng = np.random.default_rng(1)
    x = (0.3 * rng.standard_normal((len(meta), T_LEN, 12))).astype(np.float32)
    lab = meta["label_any_positive"].fillna(0).to_numpy()
    x[lab == 1] += np.sin(2 * np.pi * np.arange(T_LEN) / 64.0)[None, :, None].astype(np.float32)
    path = tmp_path / "cache" / "sig.f32"
    path.parent.mkdir(parents=True, exist_ok=True)
    x.tofile(path)
    Path(str(path) + ".json").write_text(json.dumps({
        "n": len(meta), "shape": [len(meta), T_LEN, 12], "complete": True, "failed_rows": [],
        "records_sha256": records_sha256(meta["record"].astype(str).tolist()), "preproc": "test"}))
    return path


def _config(tmp_path: Path, **over) -> Path:
    cfg = dict(run_name="jid_mini", model="baseline_jidling_ref", objective="supervised", beta=None, task="S3.10",
               label_policy="any_positive", outer_fold=1,
               jidling=dict(TINY, signals=str(tmp_path / "cache" / "sig.f32"), **over), eval=dict(SMALL_EVAL),
               splits=str(tmp_path / "splits.json"), metadata=str(tmp_path / "cache" / "metadata.parquet"),
               features_root=str(tmp_path / "cache" / "features"), results_root=str(tmp_path / "runs"),
               registry_path=str(tmp_path / "registry.jsonl"), provisional=True)
    p = tmp_path / "jid.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


@needs_clone
def test_end_to_end_registry_rows(tmp_path):
    meta, _ = make_world(tmp_path)
    _write_cache(tmp_path, meta)
    s = J.run(_config(tmp_path), seed=0, outer_fold=1, verbose=False)
    run_dir = tmp_path / "runs" / "jid_mini_f1_s0"
    for f in ("model.pth", "config.yaml", "run.json", "preds_outer_fold_all.parquet", "preds_train_pool_f1.parquet"):
        assert (run_dir / f).is_file(), f
    log = s["fit_log"]
    assert log["select_metric"] == "p2_near_normal" and 0 <= log["best_epoch"] < 3
    assert log["n_stream1"] > 0 and log["n_stream2"] > 0 and s["reference_commit"]
    rows = list(R.read(tmp_path / "registry.jsonl"))
    assert rows
    for r in rows:
        R.validate(r)
        assert r["model"] == "baseline_jidling_ref" and r["split"] == "outer_fold_1"
        assert "task=S3.10" in r["notes"] and "policy=any_positive" in r["notes"]
    sets = {r["eval_set"] for r in rows}
    assert {"outer_fold_all", "P2_near_normal", "P5_worst_group"} <= sets
    assert any(e.startswith("P4_probe_") for e in sets)
    preds = pd.read_parquet(run_dir / "preds_outer_fold_all.parquet")
    tr = pd.read_parquet(run_dir / "preds_train_pool_f1.parquet")
    assert not set(preds["record"]) & set(tr["record"])
    # the reporting fold never enters train or validation
    m2 = runmod.load_world(J.load_config(_config(tmp_path))[0])
    outer = dict(zip(m2["record"], m2["outer_fold"]))
    assert all(outer[r] != 1 for r in tr["record"])
    with pytest.raises(runmod.ExistingRunError):
        J.run(_config(tmp_path), seed=0, outer_fold=1, verbose=False)


def test_shipped_config_parses(tmp_path):
    cfg, _, _ = J.load_config(REPO / "configs" / "baselines" / "jidling_ref.yaml")
    j = cfg["jidling"]
    assert cfg["model"] == "baseline_jidling_ref" and cfg["task"] == "S3.10" and cfg["label_policy"] == "any_positive"
    assert (j["batch_size"], j["batch_ratio"], j["lr"], j["weight_decay"], j["dropout_rate"]) == (32, 0.5, 1e-3, 1e-3, 0.5)
    assert j["net_seq_length"][0] == SJ.SEQ_LEN and cfg["eval"]["n_bootstrap"] == 1000
    d = yaml.safe_load((REPO / "configs" / "baselines" / "jidling_ref.yaml").read_text())
    d["jidling"]["nope"] = 1
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError, match="unknown"):
        J.load_config(p)
