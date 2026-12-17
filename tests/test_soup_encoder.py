"""S4C wave C W3 ``soup`` (D-089): the per-tensor average and the generated single-slot head config."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments import soup_encoder as SE  # noqa: E402


def test_average_is_float64_per_tensor_and_keeps_dtypes():
    a = {"w": torch.tensor([1.0, 2.0], dtype=torch.float32), "h": torch.tensor([1.0], dtype=torch.float16),
         "n": torch.tensor([3], dtype=torch.int64)}
    b = {"w": torch.tensor([3.0, 2.0 + 2 ** -20], dtype=torch.float32), "h": torch.tensor([2.0], dtype=torch.float16),
         "n": torch.tensor([3], dtype=torch.int64)}
    s = SE.average_state(a, b)
    assert s["w"].dtype == torch.float32 and s["h"].dtype == torch.float16 and s["n"].dtype == torch.int64
    assert torch.equal(s["w"], ((a["w"].double() + b["w"].double()) / 2).float())
    assert float(s["h"]) == 1.5 and int(s["n"]) == 3
    assert all(torch.equal(v, a[k]) for k, v in SE.average_state(a, a).items())  # a soup of one model is the model


def test_average_refuses_mismatched_states():
    a = {"w": torch.zeros(2), "n": torch.tensor([1])}
    with pytest.raises(ValueError, match="keys"):
        SE.average_state(a, {"w": torch.zeros(2)})
    with pytest.raises(ValueError, match="shapes"):
        SE.average_state(a, {"w": torch.zeros(3), "n": torch.tensor([1])})
    with pytest.raises(ValueError, match="integer"):
        SE.average_state(a, {"w": torch.zeros(2), "n": torch.tensor([2])})


def test_head_config_is_the_anchor_recipe_on_the_fold_soup(tmp_path, monkeypatch):
    from scripts.experiments import own_encoder_queue as Q

    monkeypatch.setattr(Q, "HEAD_DIR", tmp_path)
    p = SE.head_config(3)
    cfg = yaml.safe_load(p.read_text())
    base = yaml.safe_load(Q.BASE_HEAD.read_text())
    assert cfg["head"] == base["head"] and cfg["feature_kind"] == "cls"
    assert (cfg["run_name"], cfg["model"], cfg["inner_eval_fold"], cfg["outer_fold"]) == (
        "own_inner3_soup", "own_soup_e1m0_f3_s0", 3, 3)
