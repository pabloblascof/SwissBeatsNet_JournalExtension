"""S4 own-encoder runner (src/objectives/pretrain_full.py, DECISIONS.md D-048)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.objectives import data as D
from src.objectives import pretrain as P
from src.objectives import pretrain_full as F
from src.objectives.model import TINY_ARCH, build_encoder, encode_per_lead_tokens, load_encoder

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# config: new fields never move an existing hash
# --------------------------------------------------------------------------


def test_own_fields_hash_only_when_non_default():
    base = P.PretrainConfig(objective="mse_align", beta=1.0)
    assert base.own_fields() == ()
    assert set(base.scientific()) == set(P.SCIENTIFIC_FIELDS)
    # runtime-only fields never enter the hash
    rt = P.PretrainConfig(objective="mse_align", beta=1.0, micro_batch=50, checkpoint_every=5, compile_blocks=True)
    assert P.config_sha(rt) == P.config_sha(base)
    v = P.PretrainConfig(objective="mse_align", beta=1.0, val_inner_fold=3)
    assert v.own_fields() == ("val_inner_fold",) and P.config_sha(v) != P.config_sha(base)
    e = P.PretrainConfig(objective="none", data_source="external", val_fraction=0.01)
    assert set(e.own_fields()) == {"data_source", "val_fraction"}


def test_shipped_objective_configs_keep_their_hash_shape():
    for path in P.CONFIG_DIR.glob("*.yaml"):
        cfg = P.load_config(path, beta=None)
        assert cfg.own_fields() == (), path


def test_init_random_is_st_mem_own_init_and_validates():
    a = build_encoder("per_lead", "random", arch=TINY_ARCH, seed=3)
    b = build_encoder("per_lead", "scratch", arch=TINY_ARCH, seed=3)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb)
    P.PretrainConfig(init="random").validate()
    with pytest.raises(ValueError):
        P.PretrainConfig(init="st_mem").validate()


def test_source_validation():
    with pytest.raises(ValueError):
        P.PretrainConfig(data_source="mimic").validate()
    with pytest.raises(ValueError):
        P.PretrainConfig(data_source="external", val_inner_fold=1).validate()
    with pytest.raises(ValueError):
        P.PretrainConfig(val_fraction=0.1).validate()
    with pytest.raises(ValueError):
        P.PretrainConfig(batch_size=100, micro_batch=30).validate()
    assert P.PretrainConfig(name="m", data_source="external", seed=2).default_run_id() == "m_per_lead_b0_ext_s2"


def test_old_runner_refuses_own_fields(tmp_path):
    cfg = P.PretrainConfig(arch="tiny", init="random", val_inner_fold=1, device="cpu")
    with pytest.raises(ValueError, match="pretrain_full"):
        P.train(cfg, tmp_path / "r")


# --------------------------------------------------------------------------
# rows and sampling
# --------------------------------------------------------------------------


def test_schedule_shape():
    s = F.schedule_shape(10_000, 1024, 2, 256)
    assert s == {"steps_per_epoch": 9, "accum": 2, "n_per_rank": 9 * 2 * 256}
    with pytest.raises(ValueError):
        F.schedule_shape(10_000, 1000, 3, 100)
    with pytest.raises(ValueError):
        F.schedule_shape(100, 1024, 1, 1024)


def test_sharded_sampler_partitions_one_permutation():
    idx = np.arange(1000) * 3
    world, n = 4, 200
    shards = []
    for r in range(world):
        s = F.ShardedEpochSampler(idx, seed=5, rank=r, world=world, n_per_rank=n)
        s.set_epoch(2)
        shards.append(list(s))
        assert len(shards[-1]) == n
    flat = sum(shards, [])
    assert len(set(flat)) == world * n and set(flat) <= set(idx.tolist())
    s0 = F.ShardedEpochSampler(idx, seed=5, rank=0, world=world, n_per_rank=n)
    s0.set_epoch(3)
    assert list(s0) != shards[0]  # a fresh permutation each epoch


def _folds(n: int):
    outer = np.arange(n) % 5
    inner = (np.arange(n) // 5) % 4
    return outer, inner


def test_signal_cache_rows_hold_out_inner_fold_and_reporting_fold():
    outer, inner = _folds(400)
    cfg = P.PretrainConfig(arch="tiny", init="random", outer_fold=0, val_inner_fold=3, val_records=30, batch_size=8)
    rows = F.plan_signal_cache_rows(cfg, outer, inner, np.ones(400, bool))
    assert not (outer[rows["train"]] == 0).any() and not (outer[rows["val_pool"]] == 0).any()
    assert (inner[rows["val_pool"]] == 3).all() and not (inner[rows["train"]] == 3).any()
    assert set(rows["val"]) <= set(rows["val_pool"]) and len(rows["val"]) == 30
    assert len(rows["train"]) + len(rows["val_pool"]) == int((outer != 0).sum())
    # the validation set does not depend on the run seed
    cfg2 = P.PretrainConfig(arch="tiny", init="random", outer_fold=0, val_inner_fold=3, val_records=30, seed=9)
    assert np.array_equal(F.plan_signal_cache_rows(cfg2, outer, inner, np.ones(400, bool))["val"], rows["val"])


def test_external_rows_split_by_group():
    n = 500
    groups = np.repeat(np.arange(100), 5)
    usable = np.ones(n, bool)
    usable[7] = False
    cfg = P.PretrainConfig(arch="tiny", init="random", data_source="external", val_fraction=0.1, val_records=40)
    rows = F.plan_external_rows(cfg, usable, groups)
    assert not set(groups[rows["train"]]) & set(groups[rows["val_pool"]])
    assert 7 not in set(rows["train"]) | set(rows["val_pool"])
    assert len(set(groups[rows["val_pool"]])) == 10 and len(rows["val"]) == 40


# --------------------------------------------------------------------------
# end to end (CPU, tiny arch)
# --------------------------------------------------------------------------


def _world(tmp_path: Path, n: int = 120):
    cache = D.write_signal_cache(tmp_path / "signals_250hz.f32", D.synthetic_signals(n, seed=1))
    outer, inner = _folds(n)
    keys = [f"p:{i}" for i in range(n)]
    pd.DataFrame({"patient_key": keys, "outer_fold": outer, "inner_fold": inner}).to_parquet(tmp_path / "meta.parquet")
    splits = {"n_outer": 5, "n_inner": 4, "outer": dict(zip(keys, outer.tolist())),
              "inner": dict(zip(keys, inner.tolist()))}
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    return cache


def _cfg(tmp_path: Path, cache: Path, **kw) -> P.PretrainConfig:
    base = dict(name="t", objective="mse_align", beta=1.0, beta_schedule="sigmoid", arch="tiny", init="random",
                epochs=3, warmup_epochs=1, batch_size=8, micro_batch=4, diag_batch=8, val_records=12,
                val_inner_fold=3, device="cpu", amp=False, cache_path=str(cache),
                metadata_path=str(tmp_path / "meta.parquet"), outer_fold=0, seed=0, checkpoint_every=1)
    base.update(kw)
    return P.PretrainConfig(**base)


@pytest.fixture
def splits_patch(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "FROZEN_SPLITS", tmp_path / "splits.json")


def test_train_resume_and_loaders(tmp_path, splits_patch):
    cache = _world(tmp_path)
    out = tmp_path / "run"
    cfg = _cfg(tmp_path, cache)
    steps = F.schedule_shape(int(((np.arange(120) % 5 != 0) & ((np.arange(120) // 5) % 4 != 3)).sum()), 8, 1, 4)
    spe = steps["steps_per_epoch"]
    # interrupted after one epoch (max_steps is runtime-only, same config_sha) ...
    F.train(_cfg(tmp_path, cache, max_steps=spe), out)
    assert (out / "ckpt" / "last.pt").exists() and (out / "ckpt" / "encoder_e0001.pt").exists()
    with pytest.raises(FileExistsError):
        F.train(cfg, out)
    # ... and resumed to the end
    s = F.train(cfg, out, resume=True)
    assert s["steps"] == 3 * spe and s["epochs_completed"] == 3
    assert [seg["end_epoch"] for seg in s["segments"]] == [1, 3]
    vals = [json.loads(l) for l in (out / "val_log.jsonl").read_text().splitlines()]
    assert [v["epoch"] for v in vals] == [0, 1, 2, 3] and all(np.isfinite(v["val_recon"]) for v in vals)
    log = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == list(range(3 * spe))
    assert log[0]["beta"] < 0.01 and {"recon", "align", "grad_norm"} <= set(log[0])
    assert s["config_sha"] == P.config_sha(cfg) and s["n_val_rows"] == 12 and s["init"] == "random"

    # the final encoder loads through every consumer and computes the same tokens
    x = torch.from_numpy(np.ascontiguousarray(D.synthetic_signals(3, seed=4).transpose(0, 2, 1)))
    ref = load_encoder(out / "encoder.pt").eval()
    want = encode_per_lead_tokens(ref, x, 0.0).tokens
    from src.models import anchor as A
    from src.container import journal_model as J

    for enc in (A.load_encoder_from_file(out / "encoder.pt"), J.load_encoder_file(out / "encoder.pt")):
        enc.eval()
        got = encode_per_lead_tokens(enc, x, 0.0).tokens
        assert torch.allclose(got, want, atol=1e-6)
    blob = torch.load(out / "encoder.pt", map_location="cpu", weights_only=False)
    assert blob["init"] == "random" and blob["epoch"] == 3


def test_train_external_source(tmp_path):
    n = 80
    cache = D.write_signal_cache(tmp_path / "ext.f32", D.synthetic_signals(n, seed=2))
    pd.DataFrame({"subject_id": np.repeat(np.arange(20), 4)}).to_parquet(tmp_path / "ext.parquet")
    cfg = P.PretrainConfig(name="m", objective="none", beta=0.0, arch="tiny", init="random", epochs=2,
                           warmup_epochs=1, batch_size=8, diag_batch=4, val_records=8, data_source="external",
                           val_fraction=0.2, device="cpu", amp=False, cache_path=str(cache),
                           metadata_path=str(tmp_path / "ext.parquet"), seed=1)
    s = F.train(cfg, tmp_path / "r")
    assert s["data_source"] == "external" and s["outer_fold"] is None
    assert s["n_train_rows"] == 64 and s["n_val_pool_rows"] == 16


@pytest.mark.skipif(not (REPO / ".venv" / "bin" / "torchrun").exists(), reason="torchrun not installed")
def test_ddp_two_processes_cpu(tmp_path):
    """Two gloo processes: the run completes, both ranks see disjoint shards,
    and the global batch / steps match the single-process schedule."""
    cache = _world(tmp_path, n=160)
    cfg_path = tmp_path / "c.yaml"
    cfg = _cfg(tmp_path, cache, epochs=2, micro_batch=2, checkpoint_every=0)
    cfg_path.write_text(P.config_yaml(cfg))
    env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="1")
    code = (
        "import sys; from src.objectives import pretrain as P; from pathlib import Path; "
        f"P.FROZEN_SPLITS = Path({str(tmp_path / 'splits.json')!r}); "
        "from src.objectives import pretrain_full as F; "
        f"F.main(['--config', {str(cfg_path)!r}, '--out-dir', {str(tmp_path / 'ddp')!r}])"
    )
    script = tmp_path / "launch.py"
    script.write_text(code)
    r = subprocess.run([str(REPO / ".venv" / "bin" / "torchrun"), "--standalone", "--nproc_per_node", "2",
                        str(script)], cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads((tmp_path / "ddp" / "run.json").read_text())
    assert s["segments"][0]["world_size"] == 2 and s["segments"][0]["accum"] == 2
    assert s["steps"] == 2 * s["steps_per_epoch"]
    assert (tmp_path / "ddp" / "encoder.pt").exists()


def test_stop_file_ends_segment_cleanly(tmp_path, splits_patch):
    cache = _world(tmp_path)
    out = tmp_path / "run"
    cfg = _cfg(tmp_path, cache, checkpoint_every=2)
    out.mkdir()
    (out / "STOP").write_text("")
    r = F.train(cfg, out)
    assert r["stopped"] and r["epoch"] == 1 and not (out / "STOP").exists()
    assert (out / "ckpt" / "last.pt").exists() and not (out / "encoder.pt").exists()
    s = F.train(cfg, out, resume=True)
    assert s["epochs_completed"] == 3
    assert [(g["start_epoch"], g["end_epoch"], g["stopped"]) for g in s["segments"]] == [(0, 1, True), (1, 3, False)]


def test_init_from_file_continues_an_encoder(tmp_path, splits_patch):
    cache = _world(tmp_path)
    a = F.train(_cfg(tmp_path, cache, epochs=2, checkpoint_every=0), tmp_path / "a")
    enc_a = tmp_path / "a" / "encoder.pt"
    with pytest.raises(ValueError):
        P.PretrainConfig(init="file").validate()
    cfg_b = _cfg(tmp_path, cache, init="file", init_encoder=str(enc_a), epochs=2, checkpoint_every=0,
                 beta_schedule="constant", max_steps=1)
    assert "init_encoder" in cfg_b.own_fields()
    # step-0 validation reconstruction of the continued run equals the source encoder's final one
    b = F.train(cfg_b, tmp_path / "b")
    va = [json.loads(l) for l in (tmp_path / "a" / "val_log.jsonl").read_text().splitlines()][-1]
    vb = [json.loads(l) for l in (tmp_path / "b" / "val_log.jsonl").read_text().splitlines()][0]
    assert vb["val_recon"] == pytest.approx(va["val_recon"], rel=1e-5)
    from src.models.anchor import sha256_of_file

    assert b["init_encoder_sha256"] == sha256_of_file(enc_a)


def test_final_config_differs_from_arm_c_only_in_the_data_pool():
    """D-067: the final encoder is the arm C recipe with every training record."""
    c = P.load_config(REPO / "configs" / "own_encoder" / "cpilot_mse.yaml")
    f = P.load_config(REPO / "configs" / "own_encoder" / "final_c_mse.yaml")
    sc, sf = c.scientific(), f.scientific()
    differ = {k for k in set(sc) | set(sf) if sc.get(k) != sf.get(k)}
    assert differ == {"pretrain_pool", "val_inner_fold"}  # both describe the data pool
    assert f.pretrain_pool == "all" and f.val_inner_fold is None and c.val_inner_fold == 3
    assert P.config_sha(c) != P.config_sha(f)
    assert f.default_run_id() == "own_final_c_mse_per_lead_b1_all_s0"
    with pytest.raises(ValueError):
        P.PretrainConfig(pretrain_pool="all", val_inner_fold=3).validate()


def test_final_e1_config_differs_from_the_e1_pilot_only_in_the_data_pool():
    """D-087/D-088: E1-final is the E1 (M->C) pilot recipe with every training record, as D-067's arm C."""
    c = P.load_config(REPO / "configs" / "own_encoder" / "mc_mse.yaml")
    f = P.load_config(REPO / "configs" / "own_encoder" / "final_mc_mse.yaml")
    sc, sf = c.scientific(), f.scientific()
    differ = {k for k in set(sc) | set(sf) if sc.get(k) != sf.get(k)}
    assert differ == {"pretrain_pool", "val_inner_fold"}
    assert f.pretrain_pool == "all" and f.val_inner_fold is None and c.val_inner_fold == 3
    assert f.init == "file" and f.init_encoder == "results/runs/own_m_mse_per_lead_b1_ext_s0/encoder.pt"
    assert (f.epochs, f.warmup_epochs, f.batch_size, f.beta, f.beta_schedule) == (60, 6, 1024, 1.0, "constant")
    assert P.config_sha(c) != P.config_sha(f)
    assert f.default_run_id() == "own_final_mc_mse_per_lead_b1_all_s0"


def test_pool_all_trains_on_every_assigned_record():
    outer, inner = _folds(400)
    outer = outer.copy()
    outer[:7] = D.UNASSIGNED_FOLD
    usable = np.ones(400, bool)
    usable[10] = False
    cfg = P.PretrainConfig(arch="tiny", init="random", pretrain_pool="all", val_records=50)
    rows = F.plan_signal_cache_rows(cfg, outer, inner, usable)
    expect = np.flatnonzero((outer >= 0) & usable)
    assert np.array_equal(rows["train"], expect)
    assert set(rows["val"]) <= set(rows["train"]) and len(rows["val"]) == 50 and bool(rows["val_in_train"])


# --------------------------------------------------------------------------
# E2 cm_joint (S4C_IMPROVE amendment A1): pool + external corpus in every batch
# --------------------------------------------------------------------------


def _joint_batches(world: int, accum: int, micro: int, epoch: int = 0, steps: int = 3):
    ours, ext = np.arange(0, 400, 2), np.arange(50)
    per_rank = []
    for r in range(world):
        s = F.JointStreamSampler(ours, ext, 1000, seed=4, rank=r, world=world, steps_per_epoch=steps,
                                 accum=accum, micro=micro, fraction=0.5)
        s.set_epoch(epoch)
        per_rank.append(list(s))
    return per_rank


def test_joint_sampler_mixes_every_micro_batch_and_ignores_the_gpu_count():
    micro = 8
    for world, accum in ((1, 4), (2, 2), (4, 1)):
        per_rank = _joint_batches(world, accum, micro)
        for idx in per_rank:
            assert len(idx) == 3 * accum * micro
            for b in range(0, len(idx), micro):
                mb = np.array(idx[b:b + micro])
                assert (mb < 1000).sum() == micro // 2 and (mb >= 1000).sum() == micro // 2
                assert set(mb[mb < 1000]) <= set(range(0, 400, 2))
    # the global content of each optimiser step is the same whatever the GPU count
    def step_sets(world, accum):
        per_rank = _joint_batches(world, accum, micro)
        out = []
        for s in range(3):
            chunk = set()
            for idx in per_rank:
                chunk |= set(idx[s * accum * micro:(s + 1) * accum * micro])
            out.append(chunk)
        return out
    assert step_sets(1, 4) == step_sets(2, 2) == step_sets(4, 1)


def test_joint_sampler_streams_continue_across_epochs():
    e0 = _joint_batches(1, 1, 8, epoch=0, steps=40)[0]
    e1 = _joint_batches(1, 1, 8, epoch=1, steps=40)[0]
    ext0 = [i for i in e0 if i >= 1000]
    ext1 = [i for i in e1 if i >= 1000]
    # 50 external records, 160 draws per epoch: each cycle is a permutation, epochs continue the stream
    assert sorted(ext0[:50]) == list(range(1000, 1050)) and sorted(ext0[50:100]) == list(range(1000, 1050))
    assert ext1[:40] == ext0[160:200] if len(ext0) > 160 else True
    both = ext0 + ext1
    assert sorted(both[150:200]) == list(range(1000, 1050))  # cycle 3 straddles the epoch boundary


def test_cm_joint_config_differs_from_arm_c_only_in_the_joint_fields():
    c = P.load_config(REPO / "configs" / "own_encoder" / "cpilot_mse.yaml")
    j = P.load_config(REPO / "configs" / "own_encoder" / "cm_joint.yaml")
    sc, sj = c.scientific(), j.scientific()
    assert {k for k in set(sc) | set(sj) if sc.get(k) != sj.get(k)} == {"joint_source", "joint_fraction"}
    with pytest.raises(ValueError):
        P.PretrainConfig(joint_source="x").validate()


def test_train_joint_end_to_end(tmp_path, splits_patch):
    cache = _world(tmp_path)
    ext = D.write_signal_cache(tmp_path / "ext.f32", D.synthetic_signals(30, seed=9))
    cfg = _cfg(tmp_path, cache, joint_source="synthetic-ext", joint_fraction=0.5, joint_cache_path=str(ext),
               epochs=2, checkpoint_every=0)
    s = F.train(cfg, tmp_path / "j")
    assert s["joint"]["n_joint_rows"] == 30 and s["joint"]["per_micro_batch"] == {"ours": 2, "external": 2}
    assert s["epochs_completed"] == 2 and s["n_train_rows"] > 0


# --------------------------------------------------------------------------
# Wave B (S4C_IMPROVE amendment B2): E1r mc_replay25 and E3's seed-1 MIMIC encoder
# --------------------------------------------------------------------------


def test_init_file_and_joint_replay_compose(tmp_path, splits_patch):
    """E1r: a continued encoder (init: file) trained with a replay fraction -- the init is loaded and every
    micro-batch holds round(micro * fraction) external records."""
    cache = _world(tmp_path)
    ext = D.write_signal_cache(tmp_path / "ext.f32", D.synthetic_signals(30, seed=9))
    F.train(_cfg(tmp_path, cache, epochs=2, checkpoint_every=0), tmp_path / "a")
    enc_a = tmp_path / "a" / "encoder.pt"
    cfg = _cfg(tmp_path, cache, init="file", init_encoder=str(enc_a), beta_schedule="constant",
               joint_source="synthetic-ext", joint_fraction=0.25, joint_cache_path=str(ext),
               batch_size=16, micro_batch=8, epochs=2, checkpoint_every=0)
    assert {"init_encoder", "joint_source", "joint_fraction"} <= set(cfg.own_fields())
    s = F.train(cfg, tmp_path / "r")
    from src.models.anchor import sha256_of_file

    assert s["init_encoder_sha256"] == sha256_of_file(enc_a)
    va = [json.loads(l) for l in (tmp_path / "a" / "val_log.jsonl").read_text().splitlines()][-1]
    vr = [json.loads(l) for l in (tmp_path / "r" / "val_log.jsonl").read_text().splitlines()][0]
    assert vr["val_recon"] == pytest.approx(va["val_recon"], rel=1e-5)  # step 0 = the source encoder
    assert s["joint"]["per_micro_batch"] == {"ours": 6, "external": 2}
    # the sampler itself: every micro-batch of every step, whatever the GPU count
    ours, extr = np.arange(0, 400, 2), np.arange(50)
    for world, accum in ((1, 2), (2, 1)):
        for r in range(world):
            smp = F.JointStreamSampler(ours, extr, 1000, seed=4, rank=r, world=world, steps_per_epoch=3,
                                       accum=accum, micro=8, fraction=0.25)
            smp.set_epoch(0)
            idx = list(smp)
            for b in range(0, len(idx), 8):
                mb = np.array(idx[b:b + 8])
                assert (mb >= 1000).sum() == 2 and (mb < 1000).sum() == 6


def test_mc_replay25_is_e1_plus_replay_and_seed1_is_arm_m():
    e1 = P.load_config(REPO / "configs" / "own_encoder" / "mc_mse.yaml", outer_fold=3)
    r = P.load_config(REPO / "configs" / "own_encoder" / "mc_replay25.yaml", outer_fold=3)
    s1, sr = e1.scientific(), r.scientific()
    assert {k for k in set(s1) | set(sr) if s1.get(k) != sr.get(k)} == {"joint_source", "joint_fraction"}
    assert r.joint_fraction == 0.25 and r.init == "file" and r.init_encoder == e1.init_encoder
    assert (r.epochs, r.batch_size, r.micro_batch) == (e1.epochs, e1.batch_size, e1.micro_batch)
    assert r.default_run_id() == "own_mc_replay25_per_lead_b1_f3_s0"
    m = P.load_config(REPO / "configs" / "own_encoder" / "m_mse.yaml")
    m1 = P.load_config(REPO / "configs" / "own_encoder" / "m_mse_seed1.yaml")
    assert m1.seed == 1 and P.config_sha(m1) == P.config_sha(m) and m1.scientific() == m.scientific()
    assert m1.default_run_id() == "own_m_mse_per_lead_b1_ext_s1"
