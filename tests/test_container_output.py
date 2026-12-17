"""k-slot output combination in the journal container (S4C amendment B4): manifest key ``output``.

What these tests cover:

* Without the key the single-slot path is unchanged.
* The combined score equals the offline ensemble score of ``scripts/experiments/ensemble_runs`` on the same
  records: the raw mean, the z-mapped mean and E3's ``x1_e3`` form.
* The export puts the top_fraction threshold on the combined training-pool scores.
* The self-test and the circuit breaker still guard, and input-guard records still score.

Everything runs on CPU with a tiny random encoder.
"""

from __future__ import annotations

import json
import math
import os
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
from scripts.experiments import ensemble_runs as ER  # noqa: E402
from src.container import journal_model as JM  # noqa: E402

SAMITROP = REPO_ROOT / "data" / "wfdb" / "samitrop"


def _folder(tmp_path: Path, slots: str, output: dict | None = None) -> Path:
    out = tmp_path / "m"
    assert EM.main(["--out", str(out), "--from-anchor", "--tiny-encoder", "--smoke-slots", slots,
                    "--binarization", "logit_threshold:0.0", "--seed", "3"]) == 0
    if output is not None:
        man = json.loads((out / JM.MANIFEST_NAME).read_text())
        man["output"] = output
        (out / JM.MANIFEST_NAME).write_text(json.dumps(man))
    return out


def _synthetic(monkeypatch, n=6, seed=0):
    t, l = JM.ANCHOR_PREPROC["standard_len"], JM.N_LEADS
    g = torch.Generator().manual_seed(seed)
    sigs = {f"r{i}": torch.randn(t, l, generator=g) for i in range(n)}
    monkeypatch.setattr(JM, "preprocess_record", lambda r: sigs[os.path.basename(r)])
    return list(sigs)


def _frames(scores: dict[str, list[float]], records: list[str]) -> dict[str, pd.DataFrame]:
    return {k: pd.DataFrame({"record": records, "patient_key": records, "source": "CODE-15%", "label": 0.0,
                             "score": v}) for k, v in scores.items()}


def test_default_path_is_the_output_slot(tmp_path, monkeypatch):
    m = JM.JournalModel.load(_folder(tmp_path, "final,other"), device="cpu")
    assert m.manifest.output is None
    recs = _synthetic(monkeypatch)
    scores = m.predict(recs)
    labels, probs = m.predict_challenge(recs)
    for s, p, lab in zip(scores, probs, labels):
        assert p == pytest.approx(1.0 / (1.0 + math.exp(-s["final"])), abs=1e-12) and lab == int(s["final"] > 0.0)
    assert set(m.self_test()) == {"final", "other"}


def test_mean_of_two_slots_is_the_offline_ensemble_score(tmp_path, monkeypatch):
    m = JM.JournalModel.load(_folder(tmp_path, "a,b", {"kind": "mean_logit", "slots": ["a", "b"]}), device="cpu")
    recs = _synthetic(monkeypatch, n=8)
    scores = m.predict(recs)
    _, probs = m.predict_challenge(recs)
    f = _frames({k: [s[k] for s in scores] for k in ("a", "b")}, recs)
    offline, _, _ = ER.combine([f["a"], f["b"]], [f["a"], f["b"]], zscore=False)
    want = offline.set_index("record").loc[recs, "score"].to_numpy()
    got = np.array([m.manifest.output.combine(s) for s in scores])
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(probs, 1.0 / (1.0 + np.exp(-want)), rtol=1e-9)
    assert len(m.self_test()["__output__"]) == 2


def _fake_run(root: Path, name: str, arch: dict, train: pd.DataFrame, seed: int) -> Path:
    run = root / name
    run.mkdir(parents=True)
    torch.manual_seed(seed)
    torch.save({"arch": arch, "state_dict": JM.build_st_mem(arch).state_dict()}, run / "encoder.pt")
    torch.save(JM.EnsembleHead(12, arch["embed_dim"]).state_dict(), run / "head.pt")
    train.to_parquet(run / "preds_train_all.parquet")
    return run


def _train_frame(seed: int, shift: float, scale: float, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    src = np.where(np.arange(n) % 5 == 0, "PTB-XL", "CODE-15%")
    lab = (np.arange(n) % 9 == 0).astype(float)
    return pd.DataFrame({"record": [f"t{i}" for i in range(n)], "patient_key": [f"p{i}" for i in range(n)],
                         "source": src, "label": lab, "score": shift + scale * rng.normal(size=n)})


def test_export_x1_e3_and_zmap_match_ensemble_runs_and_threshold(tmp_path, monkeypatch):
    arch = dict(EM.TINY_ENCODER_ARCH)
    tr = {"e1": _train_frame(1, 0.5, 1.0), "m0": _train_frame(2, -2.0, 3.0), "m1": _train_frame(3, 1.0, 0.5)}
    runs = {k: _fake_run(tmp_path / "runs", k, arch, v, seed=i) for i, (k, v) in enumerate(tr.items())}
    out = tmp_path / "model"
    slot_args = sum((["--slot", f"{k}={v}"] for k, v in runs.items()), [])
    assert EM.main(["--out", str(out), *slot_args, "--output-slot", "e1", "--binarization", "top_fraction:0.05",
                    "--output-spec", json.dumps({"kind": "x1_e3", "slots": ["e1", "m0", "m1"]})]) == 0
    man = json.loads((out / JM.MANIFEST_NAME).read_text())
    assert man["output"]["kind"] == "affine" and man["output"]["form"] == "x1_e3"
    _, train_off, consts = ER.combine([tr["e1"], tr["m0"], tr["m1"]], [tr["e1"], tr["m0"], tr["m1"]],
                                      zscore=False, special="x1_e3")
    assert man["binarization"]["threshold_logit"] == pytest.approx(float(np.quantile(train_off["score"], 0.95)))
    m = JM.JournalModel.load(out, device="cpu")
    recs = _synthetic(monkeypatch, n=5)
    scores = m.predict(recs)
    test = _frames({k: [s[k] for s in scores] for k in ("e1", "m0", "m1")}, recs)
    offline, _, _ = ER.combine([test["e1"], test["m0"], test["m1"]], [tr["e1"], tr["m0"], tr["m1"]], zscore=False,
                               special="x1_e3")
    np.testing.assert_allclose([m.manifest.output.combine(s) for s in scores],
                               offline.set_index("record").loc[recs, "score"].to_numpy(), rtol=1e-9, atol=1e-9)
    # the z-mapped mean (X2's form) with automatic constants
    out2 = tmp_path / "model2"
    assert EM.main(["--out", str(out2), *slot_args, "--output-slot", "e1", "--binarization", "logit_threshold:0.0",
                    "--output-spec", json.dumps({"kind": "mean_logit", "slots": ["e1", "m0", "m1"],
                                                 "zmap": "auto"})]) == 0
    m2 = JM.JournalModel.load(out2, device="cpu")
    s2 = m2.predict(recs)
    z_off, _, _ = ER.combine([test["e1"], test["m0"], test["m1"]], [tr["e1"], tr["m0"], tr["m1"]], zscore=True)
    np.testing.assert_allclose([m2.manifest.output.combine(s) for s in s2],
                               z_off.set_index("record").loc[recs, "score"].to_numpy(), rtol=1e-9, atol=1e-9)


def test_output_manifest_errors():
    good = {"format": JM.MANIFEST_FORMAT, "slots": [
        {"name": n, "encoder": "good_disco", "head": f"head_{n}.pt"} for n in ("a", "b")],
        "output_slot": "a", "binarization": {"kind": "logit_threshold", "value": 0.0}}
    assert JM.validate_manifest(dict(good)).output is None
    for bad in ({"kind": "mean_logit", "slots": ["a"]}, {"kind": "mean_logit", "slots": ["a", "zz"]},
                {"kind": "mean_logit", "slots": ["a", "b"], "zmap": {"a": {"mean": 0.0, "sd": 0.0}}},
                {"kind": "affine", "terms": [{"slot": "a", "weight": 1.0, "scale": 0.0}]},
                {"kind": "affine", "terms": []}, {"kind": "median", "slots": ["a", "b"]}):
        with pytest.raises(JM.ManifestError):
            JM.validate_manifest(dict(good, output=bad))
    o = JM.validate_manifest(dict(good, output={"kind": "affine", "offset": 1.0,
                                                "terms": [{"slot": "a", "weight": 2.0, "shift": 1.0, "scale": 4.0}]}))
    assert o.output.combine({"a": 3.0, "b": 0.0}) == pytest.approx(2.0)
    assert math.isnan(o.output.combine({"a": float("nan"), "b": 0.0}))


def test_self_test_and_breaker_still_guard(tmp_path, monkeypatch):
    out = _folder(tmp_path, "a,b", {"kind": "mean_logit", "slots": ["a", "b"]})
    m = JM.JournalModel.load(out, device="cpu")
    with torch.no_grad():
        m.heads["b"].leads[0][-1].bias.fill_(float("nan"))
    with pytest.raises(JM.SystematicFailure, match="non-finite"):
        m.self_test()
    m2 = JM.JournalModel.load(_folder(tmp_path / "x", "a,b", {"kind": "mean_logit", "slots": ["a", "b"]}),
                              device="cpu")
    missing = [str(tmp_path / f"nope_{i}") for i in range(m2.breaker_first_n)]
    with pytest.raises(JM.SystematicFailure, match="all of the first"):
        m2.predict_challenge(missing)


@pytest.mark.skipif(not SAMITROP.is_dir(), reason="data/wfdb/samitrop not on disk")
def test_input_guard_records_still_score(tmp_path):
    import wfdb

    m = JM.JournalModel.load(_folder(tmp_path, "a,b", {"kind": "mean_logit", "slots": ["a", "b"]}), device="cpu")
    m.breaker_first_n, m.breaker_max_fraction = 10**9, 1.0
    src = sorted(SAMITROP.glob("*.hea"))[0].with_suffix("")
    shutil.copy(f"{src}.hea", tmp_path / f"{src.name}.hea")
    shutil.copy(f"{src}.dat", tmp_path / f"{src.name}.dat")
    sig, fields = wfdb.rdsamp(str(src))
    names, fs = list(fields["sig_name"]), fields["fs"]
    nan = sig.copy()
    nan[:, 7] = np.nan
    perm = list(range(6, 12)) + list(range(6))
    for nm, s, chan in (("nanlead", nan, names), ("perm", sig[:, perm], [names[i] for i in perm])):
        wfdb.wrsamp(nm, fs=fs, units=["mV"] * s.shape[1], sig_name=chan, p_signal=s, fmt=["16"] * s.shape[1],
                    adc_gain=[1000.0] * s.shape[1], baseline=[0] * s.shape[1], write_dir=str(tmp_path))
    recs = [str(tmp_path / src.name), str(tmp_path / "nanlead"), str(tmp_path / "perm")]
    labels, probs = m.predict_challenge(recs)
    assert all(0.0 < p < 1.0 for p in probs) and m.n_failed == 0
    assert probs[2] == pytest.approx(probs[0], abs=1e-4)  # reordered channels: the same record
