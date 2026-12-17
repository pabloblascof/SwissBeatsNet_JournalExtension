"""Tests for ``src.data.signals`` and ``src.data.features``.

They need converted SaMi-Trop records under ``data/wfdb/samitrop`` (skipped
otherwise) and, for the feature build, a CUDA device (skipped otherwise; set
``CUDA_VISIBLE_DEVICES`` to pick one). The feature test uses a random-init
encoder so it never touches the 1.3 GB checkpoint.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import features as F
from src.data import signals as S
from src.models import anchor as A

WFDB = S.DEFAULT_WFDB_ROOT
SAMI = WFDB / "samitrop"
N_SMOKE = 20


def _sami_records(n: int) -> list[str]:
    if not SAMI.is_dir():
        return []
    heas = sorted(p.stem for p in SAMI.glob("*.hea"))
    return [f"samitrop/{r}" for r in heas[:n]]


needs_sami = pytest.mark.skipif(len(_sami_records(N_SMOKE)) < N_SMOKE, reason="samitrop WFDB not on disk")


def test_anchor_preproc_config_matches_chagas_config_data():
    """The values we pass must be the ones in mm_mae/config/chagas_config_data.py."""
    import importlib
    import sys

    sys.path.insert(0, str(S.MM_MAE_ROOT))
    cfg = importlib.import_module("config.chagas_config_data").ChagasConfigData()
    assert S.ANCHOR_PREPROC["target_sr"] == cfg.target_sr
    assert S.ANCHOR_PREPROC["preprocessing"] == cfg.preprocessing
    assert S.ANCHOR_PREPROC["intensity_normalization"] == cfg.intensity_normalization
    assert S.ANCHOR_PREPROC["standard_len"] == cfg.standard_len
    assert S.ANCHOR_PREPROC["pad_mode"] == cfg.pad_mode
    assert S.ANCHOR_PREPROC["heartbeat_mode"] == cfg.heartbeat_mode


@needs_sami
def test_preprocess_record_shape_and_leadwise_standardisation():
    rec = _sami_records(1)[0]
    x = S.preprocess_record(WFDB, rec)
    assert x.shape == (2250, 12) and x.dtype == np.float32
    assert np.isfinite(x).all()
    # Standardisation is lead-wise on the resampled signal, then symmetric
    # zero-padding to 2250. So: mean ~0 over the window, std ~1 over the
    # unpadded region, and exactly sqrt(n_valid/2250) over the full window.
    sr = S.read_sampling_rate(WFDB, rec)
    n_src = int(open(WFDB / f"{rec}.hea").readline().split()[3])
    n_valid = int(n_src / sr * 250)
    lo = (2250 - n_valid) // 2
    hi = lo + n_valid
    assert np.allclose(x.mean(0), 0, atol=1e-3)
    if n_valid < 2250:
        assert np.all(x[:lo] == 0) and np.all(x[hi:] == 0)
    core = x[lo:hi]
    assert np.allclose(core.std(0), 1.0, atol=2e-2), core.std(0)
    assert np.allclose(x.std(0), np.sqrt(n_valid / 2250), atol=2e-2)
    # leads are not identical (lead order and content preserved)
    assert not np.allclose(x[:, 0], x[:, 6])


@needs_sami
def test_build_signal_cache_and_features_roundtrip(tmp_path):
    records = _sami_records(N_SMOKE)
    meta_pq = tmp_path / "metadata.parquet"
    pd.DataFrame({"record": records, "source": "SaMi-Trop"}).to_parquet(meta_pq)
    out = tmp_path / "signals_250hz.f32"

    # --- build, with a deliberately bad record to exercise the failure path
    bad_pq = tmp_path / "metadata_bad.parquet"
    pd.DataFrame({"record": records[:-1] + ["samitrop/does_not_exist"]}).to_parquet(bad_pq)
    meta = S.build_signal_cache(bad_pq, WFDB, tmp_path / "bad.f32", jobs=2, chunk_size=7)
    assert meta["n"] == N_SMOKE and meta["n_failed"] == 1 and meta["complete"]
    failed = [json.loads(l) for l in open(tmp_path / "bad.f32.failed.jsonl")]
    assert failed[0]["record"] == "samitrop/does_not_exist"
    assert np.all(S.open_signal_cache(tmp_path / "bad.f32")[-1] == 0)

    meta = S.build_signal_cache(meta_pq, WFDB, out, jobs=2, chunk_size=7)
    assert meta["shape"] == [N_SMOKE, 2250, 12]
    assert meta["dtype"] == "float32" and meta["preproc"] == "anchor_v1"
    assert meta["n_failed"] == 0 and meta["complete"]
    assert len(meta["metadata_sha256"]) == 64
    assert out.stat().st_size == N_SMOKE * 2250 * 12 * 4
    assert json.load(open(str(out) + ".json"))["n"] == N_SMOKE

    # --- round trip: row order == metadata order, values == direct preprocessing
    mm = S.open_signal_cache(out)
    assert mm.shape == (N_SMOKE, 2250, 12) and mm.dtype == np.float32
    for i in (0, 7, N_SMOKE - 1):
        np.testing.assert_array_equal(mm[i], S.preprocess_record(WFDB, records[i]))
    assert np.isfinite(mm).all()
    done = np.fromfile(str(out) + ".done", dtype=np.uint8)
    assert done.shape == (N_SMOKE,) and (done == 1).all()

    # --- resume: clearing two bits and rebuilding recomputes exactly those rows
    d = S.open_done_bitmap(out, N_SMOKE, mode="r+")
    d[3] = 0
    d[11] = 0
    d.flush()
    w = np.memmap(out, dtype=np.float32, mode="r+", shape=(N_SMOKE, 2250, 12))
    w[3] = 0
    w.flush()
    del w
    meta2 = S.build_signal_cache(meta_pq, WFDB, out, jobs=1)
    assert meta2["complete"]
    np.testing.assert_array_equal(S.open_signal_cache(out)[3], S.preprocess_record(WFDB, records[3]))

    # --- different row order is refused
    pd.DataFrame({"record": records[::-1]}).to_parquet(tmp_path / "rev.parquet")
    with pytest.raises(RuntimeError):
        S.build_signal_cache(tmp_path / "rev.parquet", WFDB, out, jobs=1)

    # --- crash-then-reorder: the .json is gone (or was never finished) and the
    # metadata is regenerated in another order with the same n. Resuming would
    # keep row 0 = old record while claiming the new order; it must be refused.
    sidecar = open(str(out) + ".json").read()
    os.remove(str(out) + ".json")
    with pytest.raises(RuntimeError, match="without"):
        S.build_signal_cache(tmp_path / "rev.parquet", WFDB, out, jobs=1)
    with pytest.raises(RuntimeError, match="without"):  # even in the original order
        S.build_signal_cache(meta_pq, WFDB, out, jobs=1)
    assert not os.path.exists(str(out) + ".json")
    np.testing.assert_array_equal(  # and nothing was touched
        np.memmap(out, dtype=np.float32, mode="r", shape=(N_SMOKE, 2250, 12))[0],
        S.preprocess_record(WFDB, records[0]),
    )
    open(str(out) + ".json", "w").write(sidecar)  # restore for the feature build below

    # --- failed rows are exposed as a mask, not just a count
    assert S.valid_rows(tmp_path / "bad.f32").tolist() == [True] * (N_SMOKE - 1) + [False]
    assert json.load(open(str(tmp_path / "bad.f32") + ".json"))["failed_rows"] == [N_SMOKE - 1]

    # --- features on the GPU
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device for the feature build")
    torch.manual_seed(0)
    enc = A.build_anchor_st_mem()
    fdir = tmp_path / "features" / "test_random"
    fmeta = F.build_features(
        "test_random", out, fdir, device="cuda:0", batch_size=8, encoder=enc, encoder_sha256="x" * 64
    )
    assert fmeta["n"] == N_SMOKE and fmeta["complete"] and fmeta["encoder_id"] == "test_random"
    assert fmeta["preproc"] == "anchor_v1" and fmeta["sha256"] == "x" * 64
    for name in ("cls", "mean"):
        assert (fdir / f"{name}.f32").stat().st_size == N_SMOKE * 12 * 768 * 4
    feats = F.open_features("test_random", root=tmp_path / "features")
    assert feats["cls"].shape == (N_SMOKE, 12, 768) and feats["mean"].shape == (N_SMOKE, 12, 768)
    assert np.isfinite(feats["cls"]).all() and np.isfinite(feats["mean"]).all()
    assert feats["valid"].all() and fmeta["failed_rows"] == []

    # values equal a direct CPU encode of the same rows (the memmap really holds encode() output)
    ref = A.encode(enc.to("cpu"), torch.from_numpy(np.array(mm[:3], dtype=np.float32)))
    np.testing.assert_allclose(feats["cls"][:3], ref["cls"].numpy(), atol=2e-3, rtol=1e-3)
    np.testing.assert_allclose(feats["mean"][:3], ref["mean"].numpy(), atol=2e-3, rtol=1e-3)

    # --limit encodes only the first rows and leaves the rest pending
    fdir2 = tmp_path / "features" / "test_limit"
    m3 = F.build_features("test_limit", out, fdir2, device="cuda:0", batch_size=8, encoder=enc, limit=5)
    assert m3["n_done"] == 5 and not m3["complete"]
    m4 = F.build_features("test_limit", out, fdir2, device="cuda:0", batch_size=8, encoder=enc)
    assert m4["complete"] and m4["n_done"] == N_SMOKE


# --------------------------------------------------------------------------- #
# Tests that need neither SaMi-Trop nor a GPU
# --------------------------------------------------------------------------- #


def test_sidecar_is_written_before_the_pool_and_pins_row_order(tmp_path, monkeypatch):
    """The ``.json`` must exist (complete=False) before any worker starts."""
    meta_pq = tmp_path / "metadata.parquet"
    records = [f"fake/{i}" for i in range(5)]
    pd.DataFrame({"record": records}).to_parquet(meta_pq)
    out = tmp_path / "sig.f32"
    seen = {}

    class Boom(RuntimeError):
        pass

    def fake_pool(*a, **kw):  # crash exactly where the pool would start
        seen["meta"] = json.load(open(str(out) + ".json"))
        raise Boom("crash before any row")

    monkeypatch.setattr(S.mp, "get_context", lambda m: type("C", (), {"Pool": staticmethod(fake_pool)})())
    with pytest.raises(Boom):
        S.build_signal_cache(meta_pq, tmp_path, out, jobs=1)
    m = seen["meta"]
    assert m["complete"] is False and m["n_done"] == 0 and m["n"] == 5
    assert m["records_sha256"] == S.records_sha256(records) and m["failed_rows"] == []

    # a reordered metadata of the same n cannot resume into it
    pd.DataFrame({"record": records[::-1]}).to_parquet(tmp_path / "rev.parquet")
    with pytest.raises(RuntimeError, match="different row order"):
        S.build_signal_cache(tmp_path / "rev.parquet", tmp_path, out, jobs=1)
    # the same order can (and crashes again in our fake pool, after passing the guard)
    with pytest.raises(Boom):
        S.build_signal_cache(meta_pq, tmp_path, out, jobs=1)


def test_orphan_cache_files_are_refused(tmp_path):
    meta_pq = tmp_path / "metadata.parquet"
    pd.DataFrame({"record": ["a", "b", "c"]}).to_parquet(meta_pq)
    out = tmp_path / "sig.f32"
    with open(out, "wb") as fh:
        fh.truncate(3 * S.ROW_BYTES)
    with pytest.raises(RuntimeError, match="without"):
        S.build_signal_cache(meta_pq, tmp_path, out, jobs=1)
    out.unlink()
    with open(str(out) + ".done", "wb") as fh:
        fh.truncate(3)
    with pytest.raises(RuntimeError, match="without"):
        S.build_signal_cache(meta_pq, tmp_path, out, jobs=1)


def test_done_bitmap_never_resets_a_wrong_sized_file(tmp_path):
    out = tmp_path / "sig.f32"
    d = S.open_done_bitmap(out, 4, mode="r+")
    d[:] = 1
    d.flush()
    del d
    with pytest.raises(RuntimeError):
        S.open_done_bitmap(out, 5, mode="r+")
    with pytest.raises(RuntimeError):
        S.open_done_bitmap(out, 5, mode="r")
    assert np.fromfile(str(out) + ".done", dtype=np.uint8).tolist() == [1, 1, 1, 1]
    with pytest.raises(FileNotFoundError):
        S.open_done_bitmap(tmp_path / "other.f32", 4, mode="r")


def test_import_has_no_environment_side_effect():
    """Importing the module must not pin BLAS/OpenMP threads for the caller."""
    env = {k: v for k, v in os.environ.items() if k not in S.THREAD_ENV and k != "MPLCONFIGDIR"}
    code = (
        "import os, sys; import src.data.signals, src.data.features; "
        "print([os.environ.get(v) for v in src.data.signals.THREAD_ENV + ('MPLCONFIGDIR',)])"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=S.REPO_ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[None, None, None, None]", r.stdout


def test_pending_ranges():
    pr = F._pending_ranges
    assert pr(np.zeros(0, np.uint8), 4) == []
    assert pr(np.ones(5, np.uint8), 4) == []
    assert pr(np.zeros(5, np.uint8), 4) == [(0, 4), (4, 5)]
    assert pr(np.zeros(8, np.uint8), 4) == [(0, 4), (4, 8)]
    done = np.array([1, 0, 0, 1, 0, 2, 0, 0, 0, 0, 1], np.uint8)
    assert pr(done, 3) == [(1, 3), (4, 5), (6, 9), (9, 10)]
    assert pr(done, 100) == [(1, 3), (4, 5), (6, 10)]
    # every returned row is undone, and every undone row is returned once
    got = sorted(i for s, e in pr(done, 3) for i in range(s, e))
    assert got == np.flatnonzero(done == 0).tolist()


def _synthetic_signal_cache(path, n, failed=(), unbuilt=()):
    """A cache in the documented on-disk format, without touching WFDB."""
    rng = np.random.default_rng(0)
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=(n, S.SEQ_LEN, S.N_LEADS))
    mm[:] = rng.standard_normal((n, S.SEQ_LEN, S.N_LEADS), dtype=np.float32)
    for i in failed:
        mm[i] = 0.0
    mm.flush()
    done = np.ones(n, np.uint8)
    done[list(failed)] = 2
    done[list(unbuilt)] = 0
    done.tofile(str(path) + ".done")
    records = [f"fake/{i}" for i in range(n)]
    meta = {
        "n": n, "shape": [n, S.SEQ_LEN, S.N_LEADS], "dtype": "float32", "preproc": S.PREPROC_ID,
        "records_sha256": S.records_sha256(records), "failed_rows": sorted(int(i) for i in failed),
        "n_failed": len(failed), "complete": not unbuilt,
    }
    json.dump(meta, open(str(path) + ".json", "w"))
    return mm


def test_build_features_resumes_and_skips_failed_and_unbuilt_rows(tmp_path):
    """CPU, anchor arch, 6 rows: failed rows are never encoded, unbuilt rows wait."""
    n = 6
    sig = tmp_path / "sig.f32"
    mm = _synthetic_signal_cache(sig, n, failed=(2,), unbuilt=(5,))
    torch.manual_seed(0)
    enc = A.build_anchor_st_mem()
    root = tmp_path / "features"
    fdir = root / "t"

    # 1) limited run: rows 0,1,3 encoded; 2 marked failed; 4,5 pending
    m1 = F.build_features("t", sig, fdir, device="cpu", batch_size=2, encoder=enc, limit=4)
    assert m1["n_done"] == 4 and m1["n_failed"] == 1 and m1["failed_rows"] == [2] and not m1["complete"]
    done = np.fromfile(fdir / "rows.done", dtype=np.uint8)
    assert done.tolist() == [1, 1, 2, 1, 0, 0]
    feats = F.open_features("t", root)
    assert feats["valid"].tolist() == [True, True, False, True, True, True]
    assert np.all(feats["cls"][2] == 0) and np.all(feats["mean"][2] == 0)
    ref = A.encode(enc, torch.from_numpy(np.array(mm[[0, 3]])))
    np.testing.assert_allclose(feats["cls"][[0, 3]], ref["cls"].numpy(), atol=1e-5)
    del feats

    # 2) resume: row 4 is encoded, row 5 is still unbuilt in the source -> stays pending
    m2 = F.build_features("t", sig, fdir, device="cpu", batch_size=2, encoder=enc)
    assert m2["n_done"] == 5 and not m2["complete"]
    assert np.fromfile(fdir / "rows.done", dtype=np.uint8).tolist() == [1, 1, 2, 1, 1, 0]
    assert np.all(F.open_features("t", root)["cls"][5] == 0)

    # 3) source finishes row 5 -> the next run completes without re-encoding the rest
    d = S.open_done_bitmap(sig, n, mode="r+")
    d[5] = 1
    d.flush()
    del d
    before = np.array(F.open_features("t", root)["cls"][[0, 1, 3, 4]])
    m3 = F.build_features("t", sig, fdir, device="cpu", batch_size=2, encoder=enc)
    assert m3["complete"] and m3["n_done"] == n and m3["failed_rows"] == [2]
    feats = F.open_features("t", root)
    np.testing.assert_array_equal(feats["cls"][[0, 1, 3, 4]], before)
    assert np.isfinite(feats["cls"][5]).all() and float(np.abs(feats["cls"][5]).sum()) > 0
    assert feats["valid"].sum() == n - 1
    assert not enc.training  # left in eval mode, on the device we passed


def test_build_features_uses_json_when_source_bitmap_is_missing(tmp_path):
    n = 3
    sig = tmp_path / "sig.f32"
    _synthetic_signal_cache(sig, n, failed=(1,))
    os.remove(str(sig) + ".done")
    enc = A.build_anchor_st_mem()
    m = F.build_features("t", sig, tmp_path / "f" / "t", device="cpu", batch_size=4, encoder=enc)
    assert m["complete"] and m["failed_rows"] == [1]
    assert F.open_features("t", tmp_path / "f")["valid"].tolist() == [True, False, True]


def test_build_features_rejects_wrong_width(tmp_path):
    sig = tmp_path / "sig.f32"
    _synthetic_signal_cache(sig, 2)
    tiny = A.ST_MEM(num_leads=1, seq_len=2250, patch_size=50, embed_dim=32, depth=1, num_heads=2,
                    decoder_embed_dim=32, decoder_depth=1, decoder_num_heads=2, mlp_ratio=2)
    with pytest.raises(ValueError, match="width"):
        F.build_features("t", sig, tmp_path / "f" / "t", device="cpu", encoder=tiny)
