"""registration-v2 plumbing (D-067): a file encoder shipped as byte chunks, pinned
without good_disco, served by submission mode (c) and by a plain journal folder."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/sbn_mpl")

from scripts.container import export_model as EM  # noqa: E402
from src.container import journal_model as JM  # noqa: E402
from src.container import submission as S  # noqa: E402

pytest.importorskip("wfdb")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_submission_modes import data_folder, team_code, write_record, _records  # noqa: E402,F401


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def run_dir(tmp_path) -> Path:
    """A head run with its own (tiny, random) encoder file, as fit_final + a pretraining run give."""
    smoke = tmp_path / "smoke"
    assert EM.main(["--out", str(smoke), "--from-anchor", "--tiny-encoder", "--binarization",
                    "logit_threshold:0.0", "--seed", "5"]) == 0
    rd = tmp_path / "fit"
    rd.mkdir()
    shutil.copyfile(smoke / "head_final.pt", rd / "head.pt")
    shutil.copyfile(smoke / "encoder.pt", rd / "encoder.pt")
    return rd


def _export(run_dir: Path, out: Path, chunk_mb: float) -> Path:
    args = ["--out", str(out), "--slot", f"final={run_dir}", "--binarization", "logit_threshold:0.0"]
    if chunk_mb:
        args += ["--encoder-chunk-mb", str(chunk_mb)]
    assert EM.main(args) == 0
    return out


def _pins_v2(folder: Path, path: Path) -> Path:
    files = {p.relative_to(folder).as_posix(): _sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    path.write_text(json.dumps({"files": files, "good_disco_sha256": None}))
    return path


def test_chunked_encoder_exports_loads_and_predicts_like_the_single_file(run_dir, tmp_path, data_folder):
    one = _export(run_dir, tmp_path / "one", 0)
    chk = _export(run_dir, tmp_path / "chunked", 0.01)
    m = json.loads((chk / JM.MANIFEST_NAME).read_text())
    assert m["slots"][0]["encoder"] == "encoder_chunks"
    parts = JM.encoder_chunk_files(chk / "encoder_chunks")
    assert len(parts) > 1 and all(p.stat().st_size <= int(0.01 * (1 << 20)) for p in parts)
    assert b"".join(p.read_bytes() for p in parts) == (one / "encoder.pt").read_bytes()
    listed = json.loads((chk / "export.json").read_text())["files_sha256"]
    assert {p.relative_to(chk).as_posix() for p in parts} <= set(listed)
    paths = [str(data_folder / r) for r in _records(data_folder)[:5]]
    a = JM.JournalModel.load(one, device="cpu").predict(paths)
    b = JM.JournalModel.load(chk, device="cpu").predict(paths)
    assert a == b


def test_mode_c_serves_a_v2_folder_selected_by_its_pins(team_code, run_dir, tmp_path, data_folder, monkeypatch):
    folder = _export(run_dir, tmp_path / "model_v2", 0.01)
    pins = _pins_v2(folder, tmp_path / "pins_v2.json")
    monkeypatch.setenv(S.PINS_ENV, str(pins))
    monkeypatch.setenv(S.REGISTERED_DIR_ENV, str(folder))
    monkeypatch.setenv(S.MODE_ENV, S.MODE_FOLDER)
    assert S.load_pins()["good_disco_sha256"] is None
    info = S.verify_registered_folder(folder)  # no good_disco check for a v2 pin set
    assert info["good_disco_sha256"] is None and info["ignored"] == []
    empty = tmp_path / "mount"
    empty.mkdir()
    model = team_code.load_model(str(empty), False)  # run-only flow
    assert model.model_folder == folder
    trained = tmp_path / "mount2"
    trained.mkdir()
    team_code.train_model(str(data_folder), str(trained), False)  # train-then-run flow: install the bytes
    for name in json.loads(pins.read_text())["files"]:
        assert _sha(trained / name) == _sha(folder / name)
    paths = [str(data_folder / r) for r in _records(data_folder)[:4]]
    assert team_code.load_model(str(trained), False).predict(paths) == model.predict(paths)
    assert S.main(["verify", str(folder)]) == 0


def test_v2_pins_refuse_a_changed_chunk_and_an_unpinned_file(run_dir, tmp_path, monkeypatch):
    folder = _export(run_dir, tmp_path / "model_v2", 0.01)
    pins = _pins_v2(folder, tmp_path / "pins_v2.json")
    monkeypatch.setenv(S.PINS_ENV, str(pins))
    part = JM.encoder_chunk_files(folder / "encoder_chunks")[1]
    raw = bytearray(part.read_bytes())
    raw[0] ^= 0x01
    part.write_bytes(bytes(raw))
    with pytest.raises(S.RegisteredModelError):
        S.verify_registered_folder(folder)
    raw[0] ^= 0x01
    part.write_bytes(bytes(raw))
    S.verify_registered_folder(folder)
    d = json.loads(pins.read_text())
    d["files"].pop(part.relative_to(folder).as_posix())
    pins.write_text(json.dumps(d))
    with pytest.raises(S.RegisteredModelError, match="do not cover"):
        S.verify_registered_folder(folder)


def test_v2_pins_match_the_local_folder():
    """model_v2 (single-slot arm C, D-067) is superseded by model_v2b (D-087, D-088): the registration draft now
    tables model_v2b's pins (tests/test_submission_v2b.py). model_v2's pins stay for the record and must still
    describe the local folder byte for byte."""
    pins_path = REPO_ROOT / "configs" / "registered_model_pins_v2.json"
    if not pins_path.is_file():
        pytest.skip("registration-v2 (model_v2) pins not present")
    pins = S.load_pins(pins_path)
    assert pins["good_disco_sha256"] is None
    folder = REPO_ROOT / "model_v2"
    if (folder / JM.MANIFEST_NAME).is_file():
        info = S.verify_registered_folder(folder, pins)
        assert info["ignored"] == []
