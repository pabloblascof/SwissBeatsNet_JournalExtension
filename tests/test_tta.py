"""S5.5 -- test-time augmentation by cropping (CPU, small).

* crop semantics of ``src.data.signals`` (``crop_window``, ``preprocess_array``
  with ``crop`` in {head, tail, center}) on synthetic signals;
* ``crop='head'`` is bit-identical to the anchor's preprocessing
  (``team.data.load_and_process_signal``) on real records of every corpus, and
  ``preprocess_array_crops`` equals the single-crop calls;
* ``build_signal_cache(crop=..., copy_short_from=...)`` on a handful of real
  records, and a sample of rows of the real tail/center caches;
* the container: absent ``tta`` is identical to the module before S5.5 (the
  committed version loaded from git), and with ``tta`` the logit is the mean
  over crops computed offline -- with a tiny random encoder, and with the
  anchor encoder against the offline logits ``scripts/experiments/tta.py``
  computed from the feature caches.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import signals as S  # noqa: E402

WFDB = S.DEFAULT_WFDB_ROOT
META = S.DEFAULT_METADATA


@pytest.fixture(scope="module")
def pinned():
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        torch.set_num_threads(4)
        yield


def _meta() -> pd.DataFrame:
    df = pd.read_parquet(META, columns=["record", "source", "fs", "n_samples"])
    df["n250"] = (df["n_samples"] / df["fs"] * 250).astype(int)
    return df


def _pick(n_long: int = 2, n_short: int = 1) -> list[tuple[int, str]]:
    """Rows of each corpus: ``n_long`` cropped (> 2250 samples) and ``n_short`` padded."""
    df = _meta()
    out = []
    for src in ("CODE-15%", "SaMi-Trop", "PTB-XL"):
        sub = df[df.source == src]
        out += [(int(i), sub.record[i]) for i in sub.index[sub.n250 > 2250][:n_long]]
        out += [(int(i), sub.record[i]) for i in sub.index[sub.n250 <= 2250][:n_short]]
    return out


needs_data = pytest.mark.skipif(not (WFDB / "samitrop").is_dir() or not META.is_file(),
                                reason="WFDB records / metadata not on disk")


# --- crop semantics ---------------------------------------------------------


def test_crop_window():
    assert S.crop_window(2560, "head") == (0, 2250)
    assert S.crop_window(2560, "tail") == (310, 2560)
    assert S.crop_window(2560, "center") == (155, 2405)
    assert S.crop_window(2501, "center") == (125, 2375)  # odd excess: floor on the left
    for c in S.CROPS:
        assert S.crop_window(1833, c) == (0, 1833)
        assert S.crop_window(2250, c) == (0, 2250)
    with pytest.raises(ValueError):
        S.crop_window(2560, "random")
    with pytest.raises(ValueError):
        S.preprocess_array(np.zeros((4000, 12)), 400, crop="left")


def test_preprocess_array_crops_on_synthetic_signals(pinned):
    rng = np.random.default_rng(0)
    # 10.24 s at 400 Hz -> 2560 samples at 250 Hz -> cropped.
    x = rng.standard_normal((4096, 12))
    out = S.preprocess_array_crops(x, 400)
    assert set(out) == set(S.CROPS)
    h, t, c = out["head"], out["tail"], out["center"]
    for a in (h, t, c):
        assert a.shape == (2250, 12) and a.dtype == np.float32 and np.abs(a[0]).sum() > 0 and np.abs(a[-1]).sum() > 0
    d = 2560 - 2250
    np.testing.assert_array_equal(t[: 2250 - d], h[d:])          # windows of one processed signal
    np.testing.assert_array_equal(c[: 2250 - d // 2], h[d // 2:])
    assert not np.array_equal(h, t)
    for crop in S.CROPS:                                         # multi-crop == single-crop calls
        np.testing.assert_array_equal(S.preprocess_array(x, 400, crop), out[crop])
    np.testing.assert_array_equal(S.preprocess_array(x, 400), h)  # default is head
    # 7.3 s at 400 Hz -> 1825 samples -> padded: every crop is the same array.
    y = S.preprocess_array_crops(rng.standard_normal((2920, 12)), 400)
    np.testing.assert_array_equal(y["head"], y["tail"])
    np.testing.assert_array_equal(y["head"], y["center"])
    left = (2250 - 1825) // 2
    assert np.all(y["tail"][:left] == 0)


# --- head crop bit-identical to the anchor -----------------------------------


@needs_data
def test_head_crop_is_bit_identical_to_the_anchor_preprocessing(pinned):
    import team.data as td
    from team.utils import HeartbeatMode, NormalizationMode, PaddingMode, PreprocessingMode

    P = S.ANCHOR_PREPROC
    for _row, rec in _pick():
        sr = S.read_sampling_rate(WFDB, rec)
        anchor = td.load_and_process_signal(
            str(WFDB), rec, sr, P["target_sr"], PreprocessingMode(P["preprocessing"]),
            NormalizationMode(P["intensity_normalization"]), P["standard_len"], PaddingMode(P["pad_mode"]),
            st_mem_transforms=None, heartbeat_mode=HeartbeatMode(P["heartbeat_mode"]), numpy=True)
        anchor = np.ascontiguousarray(anchor, dtype=np.float32)
        np.testing.assert_array_equal(S.preprocess_record(WFDB, rec), anchor)
        np.testing.assert_array_equal(S.preprocess_record(WFDB, rec, crop="head"), anchor)
        x = S.load_raw_signal(WFDB, rec)
        crops = S.preprocess_array_crops(x, sr)
        np.testing.assert_array_equal(crops["head"], anchor)
        np.testing.assert_array_equal(S.preprocess_array(x, sr), anchor)
        for c in ("tail", "center"):
            np.testing.assert_array_equal(S.preprocess_record(WFDB, rec, crop=c), crops[c])
        if S._resampled_len(len(x), sr) <= 2250:
            np.testing.assert_array_equal(crops["tail"], anchor)
            np.testing.assert_array_equal(crops["center"], anchor)
        else:
            assert not np.array_equal(crops["tail"], anchor)


# --- the cache builder -------------------------------------------------------


@needs_data
def test_build_crop_cache_copies_padded_rows_and_crops_the_rest(tmp_path, pinned):
    picked = _pick(n_long=2, n_short=2)
    records = [r for _, r in picked]
    meta_pq = tmp_path / "metadata.parquet"
    pd.DataFrame({"record": records}).to_parquet(meta_pq)
    head = tmp_path / "head.f32"
    S.build_signal_cache(meta_pq, WFDB, head, jobs=2, chunk_size=3)
    with pytest.raises(ValueError):
        S.build_signal_cache(meta_pq, WFDB, tmp_path / "x.f32", jobs=1, copy_short_from=head)  # head + copy
    # A copy source must be a complete head cache of the same order.
    pd.DataFrame({"record": records[::-1]}).to_parquet(tmp_path / "rev.parquet")
    with pytest.raises(RuntimeError, match="not a complete head cache"):
        S.build_signal_cache(tmp_path / "rev.parquet", WFDB, tmp_path / "r.f32", jobs=1, crop="tail",
                             copy_short_from=head)

    # Poison the head cache's padded rows: if they are copied, the poison shows.
    hm = np.memmap(head, dtype=np.float32, mode="r+", shape=(len(records), 2250, 12))
    lens = [S._resampled_len(len(S.load_raw_signal(WFDB, r)), S.read_sampling_rate(WFDB, r)) for r in records]
    short = [i for i, n in enumerate(lens) if n <= 2250]
    long_ = [i for i, n in enumerate(lens) if n > 2250]
    assert short and long_
    true_short = {i: np.array(hm[i]) for i in short}
    for i in short:
        hm[i] += 1000.0
    hm.flush()
    del hm
    for crop in ("tail", "center"):
        out = tmp_path / f"{crop}.f32"
        meta = S.build_signal_cache(meta_pq, WFDB, out, jobs=2, chunk_size=3, crop=crop, copy_short_from=head)
        assert meta["complete"] and meta["crop"] == crop and meta["preproc"] == "anchor_v1"
        mm = S.open_signal_cache(out)
        for i in long_:
            np.testing.assert_array_equal(mm[i], S.preprocess_record(WFDB, records[i], crop=crop))
        for i in short:
            np.testing.assert_array_equal(mm[i], true_short[i] + 1000.0)  # copied, not recomputed
        # A resume with another crop is refused.
        other = "center" if crop == "tail" else "tail"
        with pytest.raises(RuntimeError, match="crop"):
            S.build_signal_cache(meta_pq, WFDB, out, jobs=1, crop=other)
    # Without a copy source the padded rows are computed and equal the head's.
    meta = S.build_signal_cache(meta_pq, WFDB, tmp_path / "tail2.f32", jobs=2, crop="tail")
    mm = S.open_signal_cache(tmp_path / "tail2.f32")
    for i in short:
        np.testing.assert_array_equal(mm[i], true_short[i])
    assert "crop" not in json.load(open(str(head) + ".json"))  # the head sidecar keeps its key set


@needs_data
@pytest.mark.parametrize("crop", ["tail", "center"])
def test_real_crop_cache_rows_are_consistent(crop, pinned):
    path = REPO_ROOT / "data" / "cache" / f"signals_250hz_{crop}.f32"
    if not Path(str(path) + ".json").is_file() or not S.read_cache_meta(path).get("complete"):
        pytest.skip(f"{path} not built")
    meta = S.read_cache_meta(path)
    head_meta = S.read_cache_meta(S.DEFAULT_OUT)
    assert meta["crop"] == crop and meta["records_sha256"] == head_meta["records_sha256"]
    assert meta["n_failed"] == 0
    mm, hm = S.open_signal_cache(path), S.open_signal_cache(S.DEFAULT_OUT)
    for row, rec in _pick(n_long=2, n_short=1):
        np.testing.assert_array_equal(mm[row], S.preprocess_record(WFDB, rec, crop=crop))
    df = _meta()
    rng = np.random.default_rng(1)
    short = rng.choice(np.flatnonzero(df.n250.to_numpy() <= 2250), 200, replace=False)
    long_ = rng.choice(np.flatnonzero(df.n250.to_numpy() > 2250), 200, replace=False)
    for i in short:
        assert np.array_equal(mm[i], hm[i]), i
    for i in long_:
        a, b = np.asarray(mm[i]), np.asarray(hm[i])
        d = int(df.n250[i]) - 2250
        off = d if crop == "tail" else d // 2
        assert np.array_equal(a[: 2250 - off], b[off:]), i  # same processed signal, shifted window


# --- the container -----------------------------------------------------------


def _long_samitrop(n: int) -> list[tuple[int, str]]:
    df = _meta()
    sub = df[(df.source == "SaMi-Trop") & (df.n250 > 2250)]
    return [(int(i), sub.record[i]) for i in sub.index[:n]]


@pytest.fixture(scope="module")
def records_dir(tmp_path_factory):
    """Five SaMi-Trop records longer than 9 s (so the crops differ), plus one padded one."""
    if not (WFDB / "samitrop").is_dir():
        pytest.skip("samitrop not on disk")
    dst = tmp_path_factory.mktemp("tta_records")
    picked = _long_samitrop(5)
    df = _meta()
    short = df[(df.source == "SaMi-Trop") & (df.n250 <= 2250)]
    picked.append((int(short.index[0]), short.record[short.index[0]]))
    for _, rec in picked:
        for ext in (".hea", ".dat"):
            shutil.copy(WFDB / f"{rec}{ext}", dst / f"{Path(rec).name}{ext}")
    return dst, picked


def _paths(records_dir) -> list[str]:
    d, picked = records_dir
    return [str(d / Path(rec).name) for _, rec in picked]


#: The last commit before S5.5 touched the container (journal_submission, 2026-09-28).
PRE_TTA_COMMIT = "579b28f"


def _old_journal_model():
    """``src/container/journal_model.py`` as committed before S5.5, imported under another name."""
    try:
        src = subprocess.check_output(["git", "show", f"{PRE_TTA_COMMIT}:src/container/journal_model.py"],
                                      cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        pytest.skip("git history not available")
    assert "tta" not in src
    anchor = "REPO_ROOT = Path(__file__).resolve().parents[2]"
    assert anchor in src
    src = src.replace(anchor, f"REPO_ROOT = Path({str(REPO_ROOT)!r})")
    path = Path(os.environ.get("TMPDIR", "/tmp")) / f"_sbn_old_journal_model_{os.getpid()}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("_sbn_old_journal_model", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny_folders(tmp_path_factory):
    from scripts.container import export_model as EM

    base = tmp_path_factory.mktemp("tta_models")
    plain = base / "plain"
    assert EM.main(["--out", str(plain), "--from-anchor", "--tiny-encoder", "--smoke-slots", "final,other",
                    "--binarization", "logit_threshold:0.0", "--seed", "3"]) == 0
    tta = base / "tta"
    shutil.copytree(plain, tta)
    m = json.loads((tta / "journal_manifest.json").read_text())
    m["tta"] = ["head", "tail", "center"]
    (tta / "journal_manifest.json").write_text(json.dumps(m))
    return plain, tta


def test_manifest_tta_validation(tiny_folders):
    from src.container import journal_model as JM

    plain, tta = tiny_folders
    assert JM.load_manifest(plain).tta == ()
    assert JM.load_manifest(tta).tta == ("head", "tail", "center")
    raw = json.loads((tta / "journal_manifest.json").read_text())
    for bad in ([], ["head", "head"], ["left"], "head", [1]):
        with pytest.raises(JM.ManifestError):
            JM.validate_manifest(dict(raw, tta=bad))


def test_export_tta_flag(tmp_path):
    from scripts.container import export_model as EM

    assert EM.main(["--out", str(tmp_path / "a"), "--from-anchor", "--tiny-encoder",
                    "--binarization", "logit_threshold:0.0", "--tta"]) == 0
    assert json.loads((tmp_path / "a" / "journal_manifest.json").read_text())["tta"] == ["head", "tail", "center"]
    assert EM.main(["--out", str(tmp_path / "b"), "--from-anchor", "--tiny-encoder",
                    "--binarization", "logit_threshold:0.0"]) == 0
    assert "tta" not in json.loads((tmp_path / "b" / "journal_manifest.json").read_text())


def test_absent_tta_is_identical_to_the_pre_tta_container(tiny_folders, records_dir, pinned):
    from src.container import journal_model as JM

    old = _old_journal_model()
    plain, _ = tiny_folders
    paths = _paths(records_dir)
    torch.manual_seed(0)
    new_scores = JM.JournalModel.load(plain, device="cpu").predict(paths)
    old_scores = old.JournalModel.load(plain, device="cpu").predict(paths)
    assert new_scores == old_scores  # exact float equality, every slot
    for p in paths:
        assert torch.equal(JM.preprocess_record(p), old.preprocess_record(p))


def test_tta_logit_is_mean_over_crops_tiny_encoder(tiny_folders, records_dir, pinned):
    from src.container import journal_model as JM

    plain, tta = tiny_folders
    paths = _paths(records_dir)
    m_tta = JM.JournalModel.load(tta, device="cpu")
    m_plain = JM.JournalModel.load(plain, device="cpu")
    got = m_tta.predict(paths)
    _, picked = records_dir
    for p, (_, rec), g in zip(paths, picked, got):
        crops = [torch.from_numpy(S.preprocess_record(WFDB, rec, crop=c)) for c in S.CROPS]
        head = JM.preprocess_record(p)
        assert torch.equal(crops[0], head)
        per_crop = m_plain._score_batch(torch.stack(crops))
        for slot in m_tta.manifest.slot_names:
            want = float(np.mean([s[slot] for s in per_crop]))
            assert abs(g[slot] - want) < 1e-6, (rec, slot, g[slot], want)
        # batch composition does not matter
        assert m_tta.predict([p])[0] == pytest.approx(g, abs=1e-6)
    # records longer than 9 s actually change; the padded one does not
    base = m_plain.predict(paths)
    assert any(abs(got[i]["final"] - base[i]["final"]) > 1e-6 for i in range(5))
    assert got[5] == pytest.approx(base[5], abs=1e-6)


TTA_LOGITS = REPO_ROOT / "results" / "experiments" / "tta" / "logits"


def test_tta_logit_equals_offline_feature_cache_mean_anchor(records_dir, tmp_path, pinned):
    """The real thing: anchor encoder + an anchor_rebaseline head, container TTA vs the offline logits.

    Needs one GPU (the good_disco checkpoint); everything else in this file is CPU.
    """
    run_id = "anchor_rebaseline_f0_s0"
    offline = TTA_LOGITS / f"{run_id}.npy"
    if not offline.is_file():
        pytest.skip("scripts/experiments/tta.py logits not computed")
    if not torch.cuda.is_available():  # team.utils.load_split_pth deserialises good_disco onto CUDA
        pytest.skip("the good_disco checkpoint loads only with a CUDA device")
    from scripts.container import export_model as EM
    from src.container import journal_model as JM

    out = tmp_path / "model"
    assert EM.main(["--out", str(out), "--slot", f"final=results/runs/{run_id}",
                    "--binarization", "logit_threshold:0.0", "--tta"]) == 0
    model = JM.JournalModel.load(out, device="cuda")
    assert model.manifest.tta == S.CROPS
    L = np.load(offline)  # [3, N], CROPS order, from the feature caches
    _, picked = records_dir
    got = model.predict(_paths(records_dir)[:5])
    for (row, rec), g in zip(picked[:5], got):
        want = float(L[:, row].astype(np.float64).mean())
        assert abs(g["final"] - want) < 1e-5, (rec, g["final"], want)  # observed <= 2e-7
