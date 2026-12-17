"""Input guard (``src/container/input_guard.py``): unit behaviour and the container path it protects."""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import wfdb

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.container import input_guard as G  # noqa: E402
from src.container import journal_model as JM  # noqa: E402
from scripts.container import export_model as EM  # noqa: E402

STD = list(G.STANDARD_LEADS)
SAMITROP = REPO_ROOT / "data" / "wfdb" / "samitrop"


def _x(t=4000, seed=0):
    return np.random.default_rng(seed).standard_normal((t, 12))


def test_standard_record_needs_nothing():
    assert G.guard(_x(), STD) is None
    assert G.guard(_x(), [s.replace("AV", "aV") for s in STD]) is None      # PTB-XL-style spelling
    assert G.guard(_x(), [f"ch{i}" for i in range(12)]) is None               # unrecognised names, 12 channels


def test_reordered_and_extra_channels_are_selected_by_name():
    x = _x()
    perm = list(range(6, 12)) + list(range(6))
    out, notes = G.guard(x[:, perm], [STD[i] for i in perm])
    assert np.array_equal(out, x) and notes
    out, _ = G.guard(np.concatenate([x, x[:, :3]], axis=1), STD + ["X", "Y", "Z"])
    assert np.array_equal(out, x)
    aliased = ["Lead DI", "D2", "DIII", "aVR", "aVL", "aVF"] + STD[6:]
    assert G.guard(x, aliased) is None                                          # standard order under aliases
    out, _ = G.guard(x[:, perm], [aliased[i] for i in perm])
    assert np.array_equal(out, x)


def test_eight_independent_leads_derive_the_limb_leads():
    x = _x()
    i, ii = x[:, 0], x[:, 1]
    names = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    out, notes = G.guard(x[:, [0, 1, 6, 7, 8, 9, 10, 11]], names)
    np.testing.assert_allclose(out[:, 2], ii - i)
    np.testing.assert_allclose(out[:, 3], -(i + ii) / 2)
    np.testing.assert_allclose(out[:, 4], i - ii / 2)
    np.testing.assert_allclose(out[:, 5], ii - i / 2)
    np.testing.assert_array_equal(out[:, 6:], x[:, 6:])
    assert "derived" in notes[0]


def test_non_finite_samples_are_interpolated_and_empty_leads_flat():
    x = _x()
    y = x.copy()
    y[100:140, 1] = np.nan
    y[:, 7] = np.nan
    y[0, 3] = np.inf
    out, notes = G.guard(y, STD)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[100:140, 1], np.interp(np.arange(100, 140), [99, 140], [x[99, 1], x[140, 1]]))
    assert (out[:, 7] == 0).all() and out[0, 3] == x[1, 3]
    assert np.array_equal(np.delete(out, [1, 3, 7], axis=1), np.delete(x, [1, 3, 7], axis=1))
    assert len(notes) == 3


def test_unrecognised_channel_counts():
    x = _x()
    out, _ = G.guard(np.concatenate([x, x[:, :2]], axis=1), [f"c{i}" for i in range(14)])
    assert np.array_equal(out, x)
    out, _ = G.guard(x[:, :3], ["a", "b", "c"])
    assert out.shape == (len(x), 12) and (out[:, 3:] == 0).all()


# --- the container path ---------------------------------------------------------


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke_model")
    assert EM.main(["--out", str(out), "--from-anchor", "--tiny-encoder", "--smoke-slots", "final",
                    "--binarization", "logit_threshold:0.0", "--seed", "1"]) == 0
    m = JM.JournalModel.load(out, device="cpu")
    m.breaker_first_n, m.breaker_max_fraction = 10**9, 1.0
    return m


@pytest.mark.skipif(not SAMITROP.is_dir(), reason="data/wfdb/samitrop not on disk")
def test_container_scores_guarded_variants(model, tmp_path):
    src = sorted(SAMITROP.glob("*.hea"))[0].with_suffix("")
    shutil.copy(f"{src}.hea", tmp_path / f"{src.name}.hea")
    shutil.copy(f"{src}.dat", tmp_path / f"{src.name}.dat")
    sig, fields = wfdb.rdsamp(str(src))
    names, fs = list(fields["sig_name"]), fields["fs"]

    def write(name, s, nm):
        wfdb.wrsamp(name, fs=fs, units=["mV"] * s.shape[1], sig_name=nm, p_signal=s, fmt=["16"] * s.shape[1],
                    adc_gain=[1000.0] * s.shape[1], baseline=[0] * s.shape[1], write_dir=str(tmp_path))
        return str(tmp_path / name)

    perm = list(range(6, 12)) + list(range(6))
    nan = sig.copy()
    nan[:, 7] = np.nan
    recs = [str(tmp_path / src.name), write("perm", sig[:, perm], [names[i] for i in perm]),
            write("extra", np.concatenate([sig, sig[:, :3]], axis=1), names + ["X", "Y", "Z"]),
            write("nanlead", nan, names)]
    scores = [s["final"] for s in model.predict(recs)]
    assert all(math.isfinite(s) for s in scores)
    assert scores[1] == pytest.approx(scores[0], abs=1e-4) and scores[2] == pytest.approx(scores[0], abs=1e-4)
    # a clean record never takes the guarded path: bit-identical to the anchor preprocessing
    import torch
    from team.data import load_and_process_signal, load_sampling_rate
    from team.utils_challenge import load_header
    p = JM.ANCHOR_PREPROC
    ref = load_and_process_signal("", recs[0], load_sampling_rate(load_header(recs[0])), p["target_sr"],
                                  p["preprocessing"], p["intensity_normalization"], p["standard_len"],
                                  p["pad_mode"], None, p["heartbeat_mode"]).to(torch.float32)
    assert torch.equal(JM.preprocess_record(recs[0]), ref)
