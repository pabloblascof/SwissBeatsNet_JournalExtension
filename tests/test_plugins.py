"""S4X plugin hook (D-033): a plugin arm runs through the same runner, its
settings enter config_sha, after_optimizer_step fires, and bad specs are refused."""

from __future__ import annotations

import json

import pytest
import torch

from src.objectives import data as D
from src.objectives import pretrain as P
from src.objectives.model import load_encoder
from src.objectives.plugins import ObjectivePlugin, load_plugin_class

REF = "src.objectives.plugin_reference:ReconstructionOnly"


def _cfg(tmp_path, **over):
    cache = D.write_signal_cache(tmp_path / "signals_250hz.f32", D.synthetic_signals(60, seed=1))
    base = dict(name="t_plugin", objective="plugin", plugin=REF, encoder_mode="per_lead", arch="tiny",
                init="scratch", beta=0.0, epochs=2, warmup_epochs=1, batch_size=8, max_steps=3, diag_batch=8,
                device="cpu", amp=False, cache_path=str(cache), metadata_path=str(tmp_path / "missing.parquet"),
                smoke_folds=True, outer_fold=0, seed=0)
    base.update(over)
    return P.PretrainConfig(**base)


def test_load_plugin_class_validates_spec():
    assert issubclass(load_plugin_class(REF), ObjectivePlugin)
    for bad in (None, "", "no_colon", "os:path", "src.objectives.plugin_reference:NoSuchClass",
                "src.objectives.losses:Projector"):
        with pytest.raises((ValueError, TypeError, AttributeError)):
            load_plugin_class(bad)


def test_plugin_fields_enter_config_sha_only_for_plugins(tmp_path):
    a = _cfg(tmp_path)
    b = _cfg(tmp_path, plugin_kwargs={})
    assert P.config_sha(a) == P.config_sha(b)
    assert "plugin" in a.scientific() and "plugin_kwargs" in a.scientific()
    plain = P.PretrainConfig(name="n", objective="none", arch="tiny", init="scratch", epochs=2, warmup_epochs=1)
    assert "plugin" not in plain.scientific()
    with pytest.raises(TypeError):  # unknown kwargs are refused by the base class
        P.build_aux(_cfg(tmp_path, plugin_kwargs={"nonsense": 1}), P.TINY_ARCH if hasattr(P, "TINY_ARCH") else _cfg(tmp_path).arch_dict(),
                    torch.nn.Linear(1, 1))


def test_plugin_end_to_end_tiny(tmp_path):
    cfg = _cfg(tmp_path)
    out = tmp_path / "run"
    summary = P.train(cfg, out)
    lines = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and all(l["align"] == 0.0 for l in lines)
    diag = json.loads((out / "diagnostics.json").read_text())
    assert diag["final"]["plugin"]["optimizer_steps"] == 3
    aux = torch.load(out / "aux.pt", weights_only=False)
    assert "plugin" in aux and int(aux["plugin"]["optimizer_steps"]) == 3
    assert summary["plugin"] == REF
    load_encoder(out / "encoder.pt")
