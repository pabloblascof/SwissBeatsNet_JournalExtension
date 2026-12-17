"""scripts/container/fit_final.py on the synthetic mini-world of tests/test_run.py.

The final model (D-021: one model, one run) is the fold-wise recipe fitted on
every labelled record of every outer fold. These tests pin that: the rows are
exactly ``label notna & outer_fold >= 0``, every fold contributes, the head is
the ``src/run.py`` format and loads strictly, nothing reaches the registry,
selection configs are refused, and ``export_model --slot final=<out>`` builds a
model folder from the output -- with the anchor encoder id (as the real fit) and
with a small file encoder so the exported folder can be loaded and self-tested
on CPU.

``results/`` and ``data/`` are never touched: the config points ``results_root``
and ``registry_path`` at ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.container import export_model as EM  # noqa: E402
from scripts.container import fit_final as FF  # noqa: E402
from src.container import journal_model as JM  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.models.heads import EnsembleHead  # noqa: E402
from src.train.head import HeadConfig, predict_head  # noqa: E402

_spec = importlib.util.spec_from_file_location("_test_run_world_for_fit_final", REPO_ROOT / "tests" / "test_run.py")
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)

REGISTRY_SENTINEL = '{"run_id": "sentinel", "note": "fit_final must leave this file byte-identical"}\n'


@pytest.fixture
def world(tmp_path):
    tr.make_world(tmp_path)
    (tmp_path / "registry.jsonl").write_text(REGISTRY_SENTINEL)
    return tmp_path


def _expected_train(world: Path) -> pd.DataFrame:
    """Labelled records with an assigned outer fold, computed without src/run.py."""
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    splits = json.loads((world / "splits.json").read_text())
    meta["outer"] = meta.patient_key.map(splits["outer"]).fillna(-1).astype(int)
    return meta[meta.label_any_positive.notna() & (meta.outer >= 0)]


def _assert_registry_untouched(world: Path) -> None:
    assert (world / "registry.jsonl").read_text() == REGISTRY_SENTINEL
    assert not (world / "runs").exists() or not any((world / "runs").glob("*/run.json"))


def test_allfolds_fit_end_to_end_and_export(world, capsys):
    cfg_path = tr.make_config(world)
    out = world / "final" / "mini_allfolds_s0"
    rc = FF.main(["--config", str(cfg_path), "--seed", "0", "--out", str(out), "--quiet"])
    assert rc == 0
    for name in ("head.pt", "config.yaml", "preds_train_all.parquet", "run.json"):
        assert (out / name).is_file(), name
    assert (out / "config.yaml").read_text() == cfg_path.read_text()

    rj = json.loads((out / "run.json").read_text())
    expect = _expected_train(world)
    assert rj["registered"] is False and "never be written to results/registry.jsonl" in rj["registry_note"]
    assert rj["config_sha"] == hashlib.sha256(cfg_path.read_text().encode()).hexdigest()
    assert rj["source_config"] == str(cfg_path) and rj["seed"] == 0 and rj["label_policy"] == "any_positive"
    assert rj["n_train"] == len(expect) and rj["n_train_pos"] == int(expect.label_any_positive.sum())
    assert rj["outer_folds"] == list(range(tr.N_OUTER))
    assert set(rj["n_train_by_fold"]) == {str(k) for k in range(tr.N_OUTER)}
    assert all(v > 0 for v in rj["n_train_by_fold"].values())
    assert rj["encoder"]["id"] == "anchor_good_disco" and rj["encoder"]["path"] is None
    assert rj["records_check"]["checked"] is True
    assert rj["git_sha"] and rj["timestamp"] and rj["train_preds"] == "preds_train_all.parquet"
    # The recipe is the config's, unselected: same HeadConfig, no validation set.
    cfg = FF.runmod.load_config(cfg_path)[0]
    assert rj["head_log"]["config"] == HeadConfig.from_dict(cfg["head"]).to_dict()
    assert rj["head_log"]["select_metric"] is None and rj["head_log"]["n_train"] == len(expect)

    # Training used exactly the labelled rows of every outer fold.
    preds = pd.read_parquet(out / "preds_train_all.parquet")
    assert list(preds.columns[:5]) == ["record", "patient_key", "source", "label", "score"]
    assert len(preds) == rj["n_train"] and set(preds.record) == set(expect.record)
    splits = json.loads((world / "splits.json").read_text())
    assert set(preds.patient_key.map(splits["outer"])) == set(range(tr.N_OUTER))
    assert M.auroc(preds.label.astype(int).to_numpy(), preds.score.to_numpy()) > 0.9  # in-sample; planted signal

    # head.pt is the src/run.py format and loads strictly; it reproduces the written scores.
    blob = torch.load(out / "head.pt", map_location="cpu", weights_only=True)
    assert blob["kind"] == "non_linear" and blob["feature"] == "cls" and blob["emb_dim"] == tr.DIM
    head = EnsembleHead(n_leads=blob["n_leads"], emb_dim=blob["emb_dim"], kind=blob["kind"])
    head.load_state_dict(blob["state_dict"], strict=True)
    feats = FF.runmod.open_features(world / "cache" / "features", "anchor_good_disco", "cls")
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    rows = np.flatnonzero(meta.record.isin(preds.record).to_numpy())
    rescored = pd.Series(predict_head(head, np.asarray(feats[rows]), "cpu"), index=meta.record.to_numpy()[rows])
    np.testing.assert_allclose(rescored.loc[preds.record].to_numpy(), preds.score.to_numpy(), rtol=0, atol=1e-5)

    _assert_registry_untouched(world)

    # export_model consumes it: good_disco slot, threshold from the all-folds training scores.
    capsys.readouterr()
    model = world / "model_final"
    assert EM.main(["--out", str(model), "--slot", f"final={out}", "--output-slot", "final",
                    "--binarization", "top_fraction:0.05"]) == 0
    assert "REPORTING-fold" not in capsys.readouterr().err
    man = json.loads((model / JM.MANIFEST_NAME).read_text())
    assert man["smoke"] is False and [s["name"] for s in man["slots"]] == ["final"]
    slot = man["slots"][0]
    assert slot["encoder"] == "good_disco" and slot["head_kind"] == "non_linear" and slot["feature"] == "cls"
    assert slot["source"]["run"]["registered"] is False
    b = man["binarization"]
    assert b["threshold_source"]["files"] == ["preds_train_all.parquet"]
    assert b["threshold_source"]["fallback_to_reporting_fold"] is False
    assert b["threshold_logit"] == pytest.approx(float(np.quantile(preds.score.to_numpy(), 0.95)))
    JM.load_manifest(model)  # files exist; good_disco itself is exercised by the real smoke, not here
    exported = torch.load(model / "head_final.pt", map_location="cpu", weights_only=True)
    JM.EnsembleHead(12, tr.DIM).load_state_dict(exported["state_dict"], strict=True)
    _assert_registry_untouched(world)


def test_exported_final_model_loads_with_a_file_encoder(world):
    """Non-anchor encoder: run.json names its encoder.pt, export ships it, JournalModel loads it."""
    enc_id = "tiny768_enc_s0"
    fdir = world / "cache" / "features"
    shutil.move(fdir / "anchor_good_disco", fdir / enc_id)
    fm = json.loads((fdir / enc_id / "meta.json").read_text())
    (fdir / enc_id / "meta.json").write_text(json.dumps(dict(fm, encoder_id=enc_id)))
    arch = dict(EM.TINY_ENCODER_ARCH, embed_dim=tr.DIM)  # the feature cache is 768-wide by contract
    torch.manual_seed(0)
    (world / "runs" / enc_id).mkdir(parents=True)
    enc_file = world / "runs" / enc_id / "encoder.pt"
    torch.save({"arch": arch, "state_dict": JM.build_st_mem(arch).state_dict()}, enc_file)

    cfg_path = tr.make_config(world, model=enc_id, head=dict(kind="non_linear", epochs=2, base_lr=5e-3,
                                                             batch_size=50))
    out = world / "final" / "tiny"
    s = FF.fit_final(cfg_path, seed=1, out=out, verbose=False)
    assert s["encoder"]["id"] == enc_id and s["encoder"]["path"] == str(enc_file)

    model = world / "model_tiny"
    assert EM.main(["--out", str(model), "--slot", f"final={out}", "--binarization", "top_fraction:0.05"]) == 0
    man = json.loads((model / JM.MANIFEST_NAME).read_text())
    assert man["slots"][0]["encoder"] == "encoder.pt" and man["slots"][0]["encoder_arch"]["embed_dim"] == tr.DIM
    m = JM.JournalModel.load(model, device="cpu")  # arch cross-check + strict head load + self-test
    saved = torch.load(out / "head.pt", map_location="cpu", weights_only=True)["state_dict"]
    for k, v in m.heads["final"].state_dict().items():
        torch.testing.assert_close(v.cpu(), saved[k], rtol=0, atol=0)
    assert (world / "registry.jsonl").read_text() == REGISTRY_SENTINEL


def test_select_metric_config_refused(world, capsys):
    cfg_path = tr.make_config(world, head=dict(epochs=2, batch_size=50, select_metric="tpr_at_5"))
    out = world / "final" / "sel"
    with pytest.raises(FF.FinalFitError, match="select_metric"):
        FF.fit_final(cfg_path, seed=0, out=out, verbose=False)
    assert FF.main(["--config", str(cfg_path), "--seed", "0", "--out", str(out)]) == 2
    assert "UNSELECTED" in capsys.readouterr().err
    assert not out.exists()
    _assert_registry_untouched(world)


def test_refuses_train_folds_nonempty_out_and_out_under_results_root(world):
    with pytest.raises(FF.FinalFitError, match="train_folds"):
        FF.fit_final(tr.make_config(world, train_folds=[0, 1]), seed=0, out=world / "final" / "a", verbose=False)

    cfg_path = tr.make_config(world)
    busy = world / "final" / "busy"
    busy.mkdir(parents=True)
    (busy / "head.pt").write_bytes(b"previous fit")
    with pytest.raises(FF.FinalFitError, match="not an empty directory"):
        FF.fit_final(cfg_path, seed=0, out=busy, verbose=False)
    assert (busy / "head.pt").read_bytes() == b"previous fit"

    with pytest.raises(FF.FinalFitError, match="results_root"):
        FF.fit_final(cfg_path, seed=0, out=world / "runs" / "final_s0", verbose=False)

    empty = world / "final" / "empty"  # an existing empty folder is fine
    empty.mkdir()
    s = FF.fit_final(cfg_path, seed=0, out=empty, verbose=False)
    assert s["n_train"] > 0 and (empty / "run.json").is_file()
    _assert_registry_untouched(world)
