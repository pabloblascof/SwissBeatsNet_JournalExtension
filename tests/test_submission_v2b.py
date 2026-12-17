"""model_v2b plumbing (S4C_IMPROVE.md §4, D-087): three slots, three distinct encoders shipped as byte
chunks, the x1_e3 ``output`` combination, pinned without good_disco and served by submission mode (c).

* The exported folder holds one chunk directory per encoder; JournalModel's harness output equals
  ``ensemble_runs``' x1_e3 combination of the three slot logits; the top_fraction threshold sits on the
  combined in-sample scores (``check_kslot_model combined`` reproduces it).
* Mode (c) serves the folder selected by its pins, run-only and train-then-run, and refuses a changed chunk
  of any of the three encoders.
* The robustness probe, the organiser-flow simulator and ``JournalModel.output_logit`` read the combined
  output, not the output slot's logit.
* The superseded v2b draft's pins table (``REGISTRATION_v2b_superseded.md``, D-092) equals ``configs/registered_model_pins_v2b.json``, and the local
  ``model_v2b/`` (when built) matches the pins byte for byte.

Everything runs on CPU with tiny random encoders.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/sbn_mpl")

from scripts.container import check_kslot_model as CK  # noqa: E402
from scripts.container import export_model as EM  # noqa: E402
from scripts.container import simulate_organiser_flows as SF  # noqa: E402
from scripts.experiments import ensemble_runs as ER  # noqa: E402
from src.container import journal_model as JM  # noqa: E402
from src.container import submission as S  # noqa: E402

pytest.importorskip("wfdb")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_submission_modes import data_folder, team_code, write_record, _records  # noqa: E402,F401

SLOTS = ("e1", "m0", "m1")
SPEC = {"kind": "x1_e3", "slots": list(SLOTS)}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _train_frame(records: list[str], seed: int, shift: float, scale: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(records)
    src = np.where(np.arange(n) % 5 == 0, "PTB-XL", "CODE-15%")
    lab = (np.arange(n) % 9 == 0).astype(float)
    return pd.DataFrame({"record": records, "patient_key": [f"p{i}" for i in range(n)], "source": src,
                         "label": lab, "score": shift + scale * rng.normal(size=n)})


@pytest.fixture
def fits(tmp_path) -> dict[str, Path]:
    """Three fit_final-like folders, each with its own tiny encoder (distinct bytes) and in-sample scores."""
    arch = dict(EM.TINY_ENCODER_ARCH)
    records = [f"t{i}" for i in range(400)]
    out = {}
    for i, (name, (shift, scale)) in enumerate(zip(SLOTS, ((0.5, 1.0), (-2.0, 3.0), (1.0, 0.5)))):
        run = tmp_path / "fits" / name
        run.mkdir(parents=True)
        torch.manual_seed(100 + i)
        torch.save({"arch": arch, "state_dict": JM.build_st_mem(arch).state_dict()}, run / "encoder.pt")
        torch.save(JM.EnsembleHead(12, arch["embed_dim"]).state_dict(), run / "head.pt")
        _train_frame(records, i, shift, scale).to_parquet(run / "preds_train_all.parquet", index=False)
        out[name] = run
    return out


def _export(fits: dict[str, Path], out: Path) -> Path:
    args = ["--out", str(out), "--output-slot", "e1", "--binarization", "top_fraction:0.05",
            "--encoder-chunk-mb", "0.01", "--output-spec", json.dumps(SPEC)]
    for name, run in fits.items():
        args += ["--slot", f"{name}={run}"]
    assert EM.main(args) == 0
    return out


def _pins(folder: Path, path: Path) -> Path:
    files = {p.relative_to(folder).as_posix(): _sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    path.write_text(json.dumps({"files": files, "good_disco_sha256": None, "folder": "model_v2b"}))
    return path


def test_three_chunked_encoders_and_the_x1_e3_output(fits, tmp_path, data_folder):
    folder = _export(fits, tmp_path / "model_v2b")
    man = json.loads((folder / JM.MANIFEST_NAME).read_text())
    assert [s["name"] for s in man["slots"]] == list(SLOTS)
    enc_dirs = [s["encoder"] for s in man["slots"]]
    assert enc_dirs == ["encoder_chunks", "encoder_m0_chunks", "encoder_m1_chunks"]
    for name, d in zip(SLOTS, enc_dirs):
        parts = JM.encoder_chunk_files(folder / d)
        assert len(parts) > 1
        assert b"".join(p.read_bytes() for p in parts) == (fits[name] / "encoder.pt").read_bytes()
    assert man["output"]["form"] == "x1_e3"
    # the threshold sits on the combined in-sample scores, as the offline reference computes them
    ref = CK.combined(dict(fits), "x1_e3", False, tmp_path / "combined")
    comb = pd.read_parquet(tmp_path / "combined" / "preds_train_all.parquet")
    frames = [pd.read_parquet(fits[n] / "preds_train_all.parquet") for n in SLOTS]
    _, train_off, consts = ER.combine(frames, frames, zscore=False, special="x1_e3")
    np.testing.assert_allclose(comb["score"], train_off["score"], rtol=0, atol=0)
    assert man["binarization"]["threshold_logit"] == pytest.approx(ref["q95"], abs=1e-12)
    assert ref["constants"][1]["mean"] == pytest.approx(consts[1]["mean"])
    # the harness output is the x1_e3 combination of the three slot logits
    m = JM.JournalModel.load(folder, device="cpu")
    paths = [str(data_folder / r) for r in _records(data_folder)[:6]]
    scores = m.predict(paths)
    labels, probs = m.predict_challenge(paths)
    k0, k1 = consts[1], consts[2]
    for s, lab, p in zip(scores, labels, probs):
        z0, z1 = (s["m0"] - k0["mean"]) / k0["sd"], (s["m1"] - k1["mean"]) / k1["sd"]
        want = (s["e1"] + k0["mean"] + k0["sd"] * (z0 + z1) / 2.0) / 2.0
        assert m.output_logit(s) == pytest.approx(want, abs=1e-9)
        assert p == pytest.approx(1.0 / (1.0 + math.exp(-want)), abs=1e-9)
        assert lab == int(want > man["binarization"]["threshold_logit"])
        assert m.output_logit(s) != pytest.approx(s["e1"])  # not the output slot's own logit


def test_mode_c_serves_v2b_and_refuses_any_changed_chunk(fits, team_code, tmp_path, data_folder, monkeypatch):
    folder = _export(fits, tmp_path / "model_v2b")
    pins = _pins(folder, tmp_path / "pins_v2b.json")
    monkeypatch.setenv(S.PINS_ENV, str(pins))
    monkeypatch.setenv(S.REGISTERED_DIR_ENV, str(folder))
    monkeypatch.setenv(S.MODE_ENV, S.MODE_FOLDER)
    info = S.verify_registered_folder(folder)
    assert info["good_disco_sha256"] is None and info["ignored"] == []
    empty = tmp_path / "mount"
    empty.mkdir()
    served = team_code.load_model(str(empty), False)  # run-only flow
    assert served.model_folder == folder
    trained = tmp_path / "mount2"
    trained.mkdir()
    team_code.train_model(str(data_folder), str(trained), False)  # train-then-run: install the pinned bytes
    for name in json.loads(pins.read_text())["files"]:
        assert _sha(trained / name) == _sha(folder / name)
    paths = [str(data_folder / r) for r in _records(data_folder)[:4]]
    assert team_code.load_model(str(trained), False).predict_challenge(paths) == served.predict_challenge(paths)
    for d in ("encoder_chunks", "encoder_m0_chunks", "encoder_m1_chunks"):
        part = JM.encoder_chunk_files(folder / d)[-1]
        raw = bytearray(part.read_bytes())
        raw[-1] ^= 0x01
        part.write_bytes(bytes(raw))
        with pytest.raises(S.RegisteredModelError):
            S.verify_registered_folder(folder)
        raw[-1] ^= 0x01
        part.write_bytes(bytes(raw))
    assert S.main(["verify", str(folder)]) == 0


def test_probe_and_flow_simulator_read_the_combined_output(fits, tmp_path, data_folder):
    from scripts.container import probe_robustness as PR

    folder = _export(fits, tmp_path / "model_v2b")
    m = JM.JournalModel.load(folder, device="cpu")
    man = json.loads((folder / JM.MANIFEST_NAME).read_text())
    rec = Path(data_folder / _records(data_folder)[0])
    s = m.predict([str(rec)])[0]
    row = {"record": str(rec), "logits": dict(s), "output_logit": m.output_logit(s)}
    assert SF.scored_logit(row, man) == pytest.approx(m.output_logit(s))
    single = {k: v for k, v in man.items() if k != "output"}
    assert SF.scored_logit(row, single) == pytest.approx(s["e1"])
    # the rate check scores through output_logit: the 'orig' copy's logit is the combined one
    work = tmp_path / "probe"
    seen = []
    orig = m.output_logit
    m.output_logit = lambda sc: seen.append(sc) or orig(sc)  # type: ignore[method-assign]
    rec2 = Path(data_folder / _records(data_folder)[1])
    out = PR.rate_check(m, [rec, rec2], work, rates=(500,))
    assert len(seen) == 4 and out["original_logit_sd"]["n"] == 2
    origs = [orig(m.predict([str(work / f"rates_{r.stem}" / f"{r.stem}_orig")])[0]) for r in (rec, rec2)]
    assert out["original_logit_sd"]["mean"] == pytest.approx(float(np.mean(origs)), abs=1e-6)


def test_single_slot_output_logit_is_the_output_slot():
    m = JM.JournalModel.__new__(JM.JournalModel)

    class _M:
        output = None
        output_slot = "final"

    m.manifest = _M()  # type: ignore[assignment]
    assert m.output_logit({"final": 1.5, "other": -3.0}) == 1.5
    assert math.isnan(m.output_logit({"other": -3.0}))


def test_registration_table_matches_the_v2b_pins_and_the_local_folder():
    pins_path = REPO_ROOT / "configs" / "registered_model_pins_v2b.json"
    draft = REPO_ROOT / "docs" / "registrations" / "REGISTRATION_v2b_superseded.md"
    if not pins_path.is_file() or not draft.is_file():
        pytest.skip("model_v2b pins or the registration draft not present")
    pins = S.load_pins(pins_path)
    assert pins["good_disco_sha256"] is None and pins["folder"] == "model_v2b"
    table = dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", draft.read_text(), flags=re.M))
    assert table == pins["files"]
    folder = REPO_ROOT / "model_v2b"
    if (folder / JM.MANIFEST_NAME).is_file():
        info = S.verify_registered_folder(folder, pins)
        assert info["ignored"] == []
        man = json.loads((folder / JM.MANIFEST_NAME).read_text())
        assert [s["name"] for s in man["slots"]] == list(SLOTS)
        assert man["output"]["form"] == "x1_e3" and man["binarization"]["kind"] == "top_fraction"
        assert man["binarization"]["threshold_logit"] == pins["binarization"]["threshold_logit"]


@pytest.mark.parametrize("rid,run_name", [("own_final_mc_mse_per_lead_b1_all_s0", "own_final_mc"),
                                          ("own_m_mse_per_lead_b1_ext_s0", "own_final_m_s0"),
                                          ("own_m_mse_per_lead_b1_ext_s1", "own_final_m_s1")])
def test_v2b_head_configs_are_the_anchor_head_recipe(rid, run_name):
    """Every model_v2b slot is the anchor head recipe on its encoder's features, fit_final-compatible."""
    import yaml

    a = yaml.safe_load((REPO_ROOT / "configs" / "anchor_rebaseline.yaml").read_text())
    b = yaml.safe_load((REPO_ROOT / "configs" / "own_encoder_heads" / f"{rid}_final.yaml").read_text())
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"task", "run_name", "model"}
    assert (b["model"], b["run_name"], b["task"]) == (rid, run_name, "S7")
    assert b["head"]["select_metric"] is None and "train_folds" not in b
