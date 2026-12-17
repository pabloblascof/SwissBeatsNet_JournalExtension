"""D-053 submission modes (``src/container/submission.py``, ``team_code``), CPU, no real encoder.

* Flag unset (or ``anchor``): ``team_code.train_model`` calls the CinC recipe
  with exactly the anchor's arguments, and ``load_model`` on an empty folder
  takes the anchor path (no fallback) -- the default is unchanged.
* ``train_registered_recipe`` (option b): ``team_code.train_model`` on a data
  folder of synthetic WFDB records fits ``configs/anchor_rebaseline.yaml``'s
  head (seed 0, header labels), writes the journal folder through
  ``export_model`` with the top-5% in-sample threshold, and ``load_model`` /
  ``run_model`` then score that head.
* ``registered_folder`` (option c): ``train_model`` copies a hash-verified
  folder; ``load_model`` on an empty folder serves it in place; any byte that
  differs from the pins, in the folder or in the encoder chunks, is refused.

good_disco is replaced by a depth-1, 768-wide ST_MEM (same width, so the heads
are the real ones) and its chunk directory by two small files; the real encoder
runs in ``tests/test_container_cpu.py`` and ``scripts/container/simulate_organiser_flows.py``.
"""

from __future__ import annotations

import hashlib
import json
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

from src.container import journal_model as JM  # noqa: E402
from src.container import submission as S  # noqa: E402

wfdb = pytest.importorskip("wfdb")

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
N_POS, N_NEG = 30, 90


# --- fixtures ---------------------------------------------------------------


def write_record(folder: Path, name: str, label, seed: int, fs: int = 400, n: int = 2934,
                 source: str = "CODE-15%") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    base = (np.sin(2 * np.pi * 1.2 * t)[:, None] * rng.uniform(200, 800, size=12)).astype(np.int32)
    d = base + rng.integers(-60, 60, size=(n, 12)).astype(np.int32)
    comments = ["Age: 50", "Sex: Male"] + ([f"Chagas label: {label}"] if label is not None else []) + [f"Source: {source}"]
    wfdb.wrsamp(name, fs=fs, units=["mV"] * 12, sig_name=LEADS, d_signal=d, fmt=["16"] * 12,
                adc_gain=[1000] * 12, baseline=[0] * 12, write_dir=str(folder), comments=comments)


@pytest.fixture(scope="module")
def data_folder(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("data")
    for i in range(N_POS + N_NEG):
        pos = i < N_POS
        write_record(root / ("samitrop" if pos and i % 2 else "code_15"), f"{1000 + i}", pos, seed=i,
                     source="SaMi-Trop" if pos and i % 2 else "CODE-15%")
    write_record(root / "code_15", "unlabelled", None, seed=999)
    return root


def fake_good_disco() -> JM.ST_MEM:
    torch.manual_seed(1234)
    return JM.build_st_mem(dict(JM.ANCHOR_ENCODER_ARCH, depth=1, decoder_depth=1)).eval()


@pytest.fixture
def fake_encoder(tmp_path, monkeypatch) -> Path:
    """good_disco -> a small 768-wide encoder; its chunk directory -> two small files."""
    chunks = tmp_path / "good_disco_chunks"
    chunks.mkdir()
    (chunks / "chunk_aa").write_bytes(b"fake-good-disco-part-1")
    (chunks / "chunk_ab").write_bytes(b"fake-good-disco-part-2")
    monkeypatch.setattr(JM, "load_good_disco", lambda *a, **k: fake_good_disco())
    monkeypatch.setattr(JM, "GOOD_DISCO_DIR", chunks)
    return chunks


@pytest.fixture(scope="module")
def team_code():
    import team_code as tc

    return tc


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _records(folder: Path) -> list[str]:
    import helper_code

    return helper_code.find_records(str(folder))


# --- the flag ---------------------------------------------------------------


def test_active_mode_parses_the_flag():
    assert S.active_mode({}) is None
    assert S.active_mode({S.MODE_ENV: ""}) is None
    assert S.active_mode({S.MODE_ENV: "  anchor "}) is None
    assert S.active_mode({S.MODE_ENV: "train_registered_recipe"}) == S.MODE_TRAIN
    assert S.active_mode({S.MODE_ENV: "registered_folder"}) == S.MODE_FOLDER
    with pytest.raises(S.SubmissionModeError):
        S.active_mode({S.MODE_ENV: "registered"})


class _Sentinel(Exception):
    pass


@pytest.mark.parametrize("value", [None, "", "anchor"])
def test_default_train_model_is_the_cinc_recipe(team_code, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(S.MODE_ENV, raising=False)
    else:
        monkeypatch.setenv(S.MODE_ENV, value)
    calls = []

    def fake_main(**kw):
        calls.append(kw)
        raise _Sentinel

    monkeypatch.setattr(team_code, "main", fake_main)
    with pytest.raises(_Sentinel):
        team_code.train_model("DATA", "MODEL", False)
    assert calls == [dict(config_path="chagas", run_model_func=team_code.run_model, output_dir="MODEL",
                          train_data_path="DATA", encoder_path=team_code.encoder_path)]


@pytest.mark.parametrize("value", [None, "train_registered_recipe"])
def test_load_model_without_the_registered_mode_takes_the_anchor_path(team_code, monkeypatch, tmp_path, value):
    if value is None:
        monkeypatch.delenv(S.MODE_ENV, raising=False)
    else:
        monkeypatch.setenv(S.MODE_ENV, value)

    def anchor_entered(*a, **k):
        raise _Sentinel

    monkeypatch.setattr(team_code, "load_mmmae_config_structure", anchor_entered)
    monkeypatch.setattr(S, "load_registered_model", lambda *a, **k: pytest.fail("no fallback expected"))
    with pytest.raises(_Sentinel):
        team_code.load_model(str(tmp_path), False)


def test_an_unknown_mode_fails_loudly(team_code, monkeypatch, tmp_path):
    monkeypatch.setenv(S.MODE_ENV, "registred_folder")
    with pytest.raises(S.SubmissionModeError):
        team_code.train_model(str(tmp_path), str(tmp_path / "m"), False)
    with pytest.raises(S.SubmissionModeError):
        team_code.load_model(str(tmp_path), False)


# --- option (b): train the registered recipe -----------------------------------


def test_train_registered_recipe_end_to_end(team_code, data_folder, fake_encoder, tmp_path, monkeypatch):
    monkeypatch.setenv(S.MODE_ENV, S.MODE_TRAIN)
    monkeypatch.setenv(S.WORKERS_ENV, "0")
    monkeypatch.setenv(S.FEATURE_TMP_ENV, str(tmp_path))
    model_folder = tmp_path / "model"  # does not exist yet, as a fresh clone's folder may not
    model = team_code.train_model(str(data_folder), str(model_folder), False)
    assert isinstance(model, JM.JournalModel)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("sbn_feats_")]  # temp features removed

    fit = model_folder / S.FIT_DIR_NAME
    run = json.loads((fit / "run.json").read_text())
    recipe_text = S.RECIPE_CONFIG.read_text()
    assert (fit / "config.yaml").read_text() == recipe_text
    assert run["config_sha"] == hashlib.sha256(recipe_text.encode()).hexdigest()
    assert run["seed"] == 0 and run["registered"] is False and run["mode"] == S.MODE_TRAIN
    assert run["label_policy"] == "exam_level" and run["label_policy_registered"] == "any_positive"
    assert run["label_source"] == "wfdb_header" and "3,664" in run["label_note"]
    assert run["n_records_found"] == N_POS + N_NEG + 1 and run["n_unlabelled_skipped"] == 1
    assert run["n_train"] == N_POS + N_NEG and run["n_train_pos"] == N_POS and run["n_preprocessing_failed"] == 0
    assert run["n_train_pos_by_source"]["SaMi-Trop"] == N_POS // 2
    assert run["encoder"] == {"id": "anchor_good_disco", "feature_kind": "cls", "path": None,
                              "sha256": S.sha256_chunks(fake_encoder)}
    log = run["head_log"]
    assert log["n_batches_per_epoch"] == 1 and log["config"]["epochs"] == 1
    assert log["peak_lr"] == pytest.approx(1e-3 * 100 / 256)

    manifest = json.loads((model_folder / JM.MANIFEST_NAME).read_text())
    assert manifest["smoke"] is False and manifest["output_slot"] == "final"
    (slot,) = manifest["slots"]
    assert slot["encoder"] == "good_disco" and slot["head_kind"] == "non_linear" and slot["feature"] == "cls"
    preds = pd.read_parquet(fit / "preds_train_all.parquet")
    assert len(preds) == N_POS + N_NEG and preds["label"].sum() == N_POS
    b = manifest["binarization"]
    assert b["kind"] == "top_fraction" and b["fraction"] == 0.05
    assert b["threshold_logit"] == pytest.approx(float(np.quantile(preds["score"], 0.95)), abs=0)
    export = json.loads((model_folder / "export.json").read_text())
    assert export["files_sha256"]["head_final.pt"] == _sha(model_folder / "head_final.pt") == _sha(fit / "head.pt")

    # run_model.py's view: load_model on the folder train_model wrote, then run_model per record
    loaded = team_code.load_model(str(model_folder), False)
    assert isinstance(loaded, JM.JournalModel) and loaded.model_folder == model_folder
    want = preds.set_index("record")["score"]
    recs = _records(data_folder)[:6]
    for r in recs:
        if r.endswith("unlabelled"):
            continue
        label, prob = team_code.run_model(str(data_folder / r), loaded, False)
        logit = loaded.extra_scores[str(data_folder / r)]["final"]
        assert abs(logit - want[r]) < 1e-5, (r, logit, want[r])
        assert label == int(logit > b["threshold_logit"]) and 0.0 <= prob <= 1.0


def test_train_registered_recipe_refuses_a_selected_recipe(tmp_path, data_folder):
    cfg = tmp_path / "selected.yaml"
    cfg.write_text(S.RECIPE_CONFIG.read_text().replace("select_metric: null", "select_metric: tpr_at_5"))
    from scripts.container.fit_final import FinalFitError

    with pytest.raises(FinalFitError):
        S.train_registered_recipe(data_folder, tmp_path / "model", config=cfg)


# --- option (c): the registered folder -----------------------------------------


@pytest.fixture
def registered(tmp_path, fake_encoder, monkeypatch) -> Path:
    """A registered folder (random heads, good_disco slot) and pins for it and the fake chunks."""
    from scripts.container import export_model as EM

    folder = tmp_path / "registered_model"
    assert EM.main(["--out", str(folder), "--from-anchor", "--binarization", "logit_threshold:0.0", "--seed", "3"]) == 0
    assert (folder / "head_final.pt").is_file()
    pins = {"files": {n: _sha(folder / n) for n in ("journal_manifest.json", "head_final.pt", "export.json")},
            "good_disco_sha256": S.sha256_chunks(fake_encoder)}
    pins_path = tmp_path / "pins.json"
    pins_path.write_text(json.dumps(pins))
    monkeypatch.setattr(S, "PINS_PATH", pins_path)
    monkeypatch.setenv(S.REGISTERED_DIR_ENV, str(folder))
    monkeypatch.setenv(S.MODE_ENV, S.MODE_FOLDER)
    return folder


def test_run_only_with_an_empty_folder_serves_the_registered_model(team_code, registered, data_folder, tmp_path, capfd):
    empty = tmp_path / "mount"
    empty.mkdir()
    model = team_code.load_model(str(empty), False)
    assert isinstance(model, JM.JournalModel) and model.model_folder == registered
    assert "loading the verified registered model" in capfd.readouterr().err
    assert not any(empty.iterdir())
    direct = JM.JournalModel.load(registered, device=model.device)  # same device: GPU vs CPU differ by ~1e-7
    paths = [str(data_folder / r) for r in _records(data_folder)[:4]]
    assert model.predict(paths) == direct.predict(paths)


def test_train_then_run_installs_the_registered_bytes(team_code, registered, data_folder, tmp_path):
    model_folder = tmp_path / "mount"
    model_folder.mkdir()
    (model_folder / "stale.txt").write_text("left alone")
    model = team_code.train_model(str(data_folder), str(model_folder), False)
    for name in ("journal_manifest.json", "head_final.pt", "export.json"):
        assert _sha(model_folder / name) == _sha(registered / name)
    assert (model_folder / "stale.txt").read_text() == "left alone"
    assert not list(model_folder.glob(".*.partial"))
    assert isinstance(model, JM.JournalModel) and model.model_folder == model_folder
    again = team_code.load_model(str(model_folder), False)  # what run_model.py does next
    assert again.model_folder == model_folder


def test_model_pth_without_manifest_keeps_the_anchor_path_with_a_warning(registered, tmp_path, capfd):
    folder = tmp_path / "old_mount"
    folder.mkdir()
    (folder / "model.pth").write_bytes(b"")
    assert S.load_for_registered_mode(folder) is None
    assert "NOT the registered model" in capfd.readouterr().err


@pytest.mark.parametrize("target", ["head_final.pt", "journal_manifest.json", "encoder", "missing"])
def test_any_byte_off_the_pins_is_refused(team_code, registered, fake_encoder, data_folder, tmp_path, target):
    if target == "encoder":
        (fake_encoder / "chunk_ab").write_bytes(b"fake-good-disco-part-X")
    elif target == "missing":
        (registered / "export.json").unlink()
    else:
        p = registered / target
        raw = bytearray(p.read_bytes())
        raw[-2] ^= 0x01
        p.write_bytes(bytes(raw))
    with pytest.raises(S.RegisteredModelError):
        team_code.train_model(str(data_folder), str(tmp_path / "mount"), False)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(S.RegisteredModelError):
        team_code.load_model(str(empty), False)
    assert S.main(["verify", str(registered)]) == 1


def test_a_missing_registered_folder_is_refused(team_code, registered, tmp_path, monkeypatch):
    monkeypatch.setenv(S.REGISTERED_DIR_ENV, str(tmp_path / "nowhere"))
    with pytest.raises(S.RegisteredModelError):
        team_code.load_model(str(tmp_path), False)


def test_verify_cli_accepts_the_registered_folder(registered, capsys):
    assert S.main(["verify", str(registered)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


# --- the pins themselves ---------------------------------------------------------


def test_pins_match_the_registration_and_the_encoder_manifest():
    pins = S.load_pins()
    reg = REPO_ROOT / "docs" / "journal" / "REGISTRATION.md"
    if not reg.is_file():
        pytest.skip("docs/journal/REGISTRATION.md not present")
    table = dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", reg.read_text(), flags=re.M))
    assert table == pins["files"]
    enc_manifest = REPO_ROOT / "data" / "manifests" / "good_disco.json"
    if enc_manifest.is_file():
        assert json.loads(enc_manifest.read_text())["sha256"] == pins["good_disco_sha256"]


def test_the_local_model_folder_matches_the_pins():
    model = REPO_ROOT / "model"
    if not (model / JM.MANIFEST_NAME).is_file():
        pytest.skip("model/ not on this host")
    info = S.verify_registered_folder(model, check_encoder=False)
    assert info["ignored"] == [".gitkeep"]
    manifest = json.loads((model / JM.MANIFEST_NAME).read_text())
    assert manifest["slots"][0]["source"]["run"]["encoder"]["sha256"] == S.load_pins()["good_disco_sha256"]
