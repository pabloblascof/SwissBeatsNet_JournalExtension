"""The registered container model on a CPU-only host (audit 2026-10-06, container finding 3).

``team.utils.load_split_pth`` deserialises good_disco onto CUDA, so before the
fix ``JournalModel.load`` raised on a host without a usable GPU. The container
now reads the chunks with ``map_location="cpu"``
(``journal_model.read_good_disco_checkpoint``) and moves the modules to the
chosen device afterwards, which leaves GPU parameters bit-identical.

The real-model tests hide every GPU (``CUDA_VISIBLE_DEVICES=""``), load the
registered ``model/`` folder and score five public training records -- CODE-15%
at 2934 and 4096 samples, a CODE-15% positive, SaMi-Trop, PTB-XL at 500 Hz --
and compare the logits with the scores the registered fit recorded on GPU
(``results/final/anchor_rebaseline_allfolds_s0/preds_train_all.parquet``,
batch 256 over cached GPU features). Tolerance 1e-5 (observed ~1e-6).
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.container import journal_model as JM  # noqa: E402

MODEL_DIR = REPO_ROOT / "model"
PREDS = REPO_ROOT / "results" / "final" / "anchor_rebaseline_allfolds_s0" / "preds_train_all.parquet"
WFDB = REPO_ROOT / "data" / "wfdb"
RECORDS = ["code_15/100", "code_15/1000001", "code_15/1000190", "samitrop/100726", "ptbxl/00000/00001_hr"]
TOL = 1e-5

needs_real = pytest.mark.skipif(
    not ((MODEL_DIR / JM.MANIFEST_NAME).is_file() and PREDS.is_file() and WFDB.is_dir() and JM.GOOD_DISCO_DIR.is_dir()),
    reason="needs model/, results/final/anchor_rebaseline_allfolds_s0, data/wfdb and the good_disco chunks")


def _recorded_scores() -> dict[str, float]:
    import pandas as pd

    p = pd.read_parquet(PREDS, columns=["record", "score"]).set_index("record")["score"]
    return {r: float(p.loc[r]) for r in RECORDS}


def _cpu_env(tmp_path: Path, **extra) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(tmp_path / "mpl"),
               OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    env.pop("SBN_SUBMISSION_MODE", None)
    env.update(extra)
    return env


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# --- unit: the reader -------------------------------------------------------


def test_read_good_disco_checkpoint_maps_to_cpu_and_keeps_chunk_order(tmp_path, monkeypatch):
    blob = {"state_dict": {"encoders.m0.w": torch.arange(10, dtype=torch.float32)}, "hyper_parameters": {"a": 1}}
    buf = io.BytesIO()
    torch.save(blob, buf)
    raw = buf.getvalue()
    d = tmp_path / "chunks"
    d.mkdir()
    cut = [0, len(raw) // 3, 2 * len(raw) // 3, len(raw)]
    for i, name in enumerate(["chunk_aa", "chunk_ab", "chunk_ac"]):  # written out of order on purpose
        (d / name).write_bytes(raw[cut[i]:cut[i + 1]])
    seen = {}
    real_load = torch.load

    def spy(f, *a, **kw):
        seen.update(kw)
        return real_load(f, *a, **kw)

    monkeypatch.setattr(JM.torch, "load", spy)
    got = JM.read_good_disco_checkpoint(d)
    assert seen.get("map_location") == "cpu" and seen.get("weights_only") is False
    assert torch.equal(got["state_dict"]["encoders.m0.w"], blob["state_dict"]["encoders.m0.w"])
    assert got["state_dict"]["encoders.m0.w"].device.type == "cpu"


def test_read_good_disco_checkpoint_refuses_an_empty_directory(tmp_path):
    with pytest.raises(JM.ManifestError):
        JM.read_good_disco_checkpoint(tmp_path)


# --- the registered model, CPU only -------------------------------------------

_SCRIPT = r"""
import json, sys, torch
sys.path.insert(0, {repo!r})
from src.container import journal_model as JM
assert not torch.cuda.is_available()
m = JM.JournalModel.load({model!r})            # device=None -> the CPU fallback
paths = {paths!r}
logits = [s["final"] for s in m.predict(paths)]
labels, probs = m.predict_challenge(paths)
print("RESULT " + json.dumps({{"device": str(m.device), "logits": logits, "labels": labels, "probs": probs,
                               "threshold": m.manifest.binarization.threshold_logit}}))
"""


@needs_real
def test_registered_model_loads_on_a_cpu_only_host_and_matches_the_recorded_gpu_scores(tmp_path):
    paths = [str(WFDB / r) for r in RECORDS]
    code = _SCRIPT.format(repo=str(REPO_ROOT), model=str(MODEL_DIR), paths=paths)
    proc = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=_cpu_env(tmp_path),
                          capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, proc.stderr[-3000:]
    res = json.loads(next(l for l in proc.stdout.splitlines() if l.startswith("RESULT "))[7:])
    assert res["device"] == "cpu"
    want = _recorded_scores()
    for r, got in zip(RECORDS, res["logits"]):
        assert abs(got - want[r]) < TOL, (r, got, want[r])
    for logit, lab, p in zip(res["logits"], res["labels"], res["probs"]):
        assert lab == int(logit > res["threshold"]) and isinstance(lab, int)
        assert abs(p - _sigmoid(logit)) < 1e-12


@needs_real
def test_run_only_with_an_empty_mount_scores_the_registered_folder_on_cpu(tmp_path):
    """Option (c), the organisers' unmodified ``run_model.py``, nothing in ``-m``, CPU only."""
    data = tmp_path / "data"
    for r in RECORDS:
        (data / r).parent.mkdir(parents=True, exist_ok=True)
        for ext in (".hea", ".dat"):
            shutil.copy(WFDB / f"{r}{ext}", data / f"{r}{ext}")
    registered = tmp_path / "registered_model"
    registered.mkdir()
    for name in ("journal_manifest.json", "head_final.pt", "export.json"):
        shutil.copy(MODEL_DIR / name, registered / name)
    empty, out, extra = tmp_path / "model", tmp_path / "outputs", tmp_path / "extra"
    empty.mkdir()
    env = _cpu_env(tmp_path, SBN_SUBMISSION_MODE="registered_folder", SBN_REGISTERED_MODEL_DIR=str(registered),
                   SBN_EXTRA_OUTPUT_DIR=str(extra))
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "run_model.py"), "-d", str(data), "-m", str(empty),
                           "-o", str(out)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "loading the verified registered model" in proc.stderr
    assert not any(empty.iterdir())  # run-only never writes the mount
    rows = [json.loads(l) for l in (extra / JM.EXTRA_OUTPUT_FILE).read_text().splitlines()]
    want = _recorded_scores()
    got = {str(Path(row["record"]).relative_to(data)): row["logits"]["final"] for row in rows}
    assert set(got) == set(RECORDS)
    for r in RECORDS:
        assert abs(got[r] - want[r]) < TOL, (r, got[r], want[r])
        lines = dict(l.split(":", 1) for l in (out / f"{r}.txt").read_text().splitlines()[1:])
        assert abs(float(lines["# Chagas probability"]) - _sigmoid(got[r])) < 1e-9
