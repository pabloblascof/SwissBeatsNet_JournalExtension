"""Storage rules of the own-encoder evaluation queue (D-048; author rules 2026-10-05/06)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts.experiments import own_encoder_queue as Q


@pytest.fixture
def stores(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "results" / "runs").mkdir(parents=True)
    (repo / "data" / "cache" / "features").mkdir(parents=True)
    monkeypatch.setattr(Q, "REPO", repo)
    monkeypatch.setattr(Q, "SCRATCH_ROOT", tmp_path / "scratch")
    monkeypatch.setattr(Q, "SHARED_ROOT", tmp_path / "shared")
    monkeypatch.setattr(Q, "HEAD_DIR", repo / "configs" / "own_encoder_heads")
    free = {"gb": 900.0}
    monkeypatch.setattr(Q, "scratch_free_gb", lambda: free["gb"])
    monkeypatch.delenv(Q.BULK_STORE_ENV, raising=False)
    return repo, tmp_path, free


def test_bulk_store_env_forces_shared(stores, monkeypatch):
    """Coordinator 2026-10-16 (wave C): shared derived only, whatever scratch holds."""
    repo, tmp, free = stores
    monkeypatch.setenv(Q.BULK_STORE_ENV, "shared")
    assert Q.bulk_store("features") == tmp / "shared" / "features"
    assert Q.bulk_store("runs") == tmp / "shared" / "results_runs"
    assert Q.link_run_dir("r_env") == (tmp / "shared" / "results_runs" / "r_env")


def test_bulk_store_falls_back_to_shared_below_threshold(stores):
    repo, tmp, free = stores
    assert Q.bulk_store("features") == tmp / "scratch" / "data" / "cache" / "features"
    assert Q.bulk_store("runs") == tmp / "scratch" / "results" / "runs"
    free["gb"] = Q.MIN_SCRATCH_FREE_GB - 1
    assert Q.bulk_store("features") == tmp / "shared" / "features"
    assert Q.bulk_store("runs") == tmp / "shared" / "results_runs"


def test_link_run_dir_and_existing_paths(stores):
    repo, tmp, _ = stores
    t = Q.link_run_dir("r1")
    link = repo / "results" / "runs" / "r1"
    assert link.is_symlink() and t.is_dir() and Path(os.path.realpath(link)) == t.resolve()
    # an existing symlink is kept even if the store would now be elsewhere
    assert Q.link_run_dir("r1", store=tmp / "elsewhere") == t.resolve()
    # an existing real directory is never shadowed
    (repo / "results" / "runs" / "real").mkdir()
    assert Q.link_run_dir("real") == repo / "results" / "runs" / "real"
    assert not (repo / "results" / "runs" / "real").is_symlink()


def test_prepare_pretrain_run(stores):
    repo, tmp, _ = stores
    ck = Q.prepare_pretrain_run("new_run")
    assert (repo / "results" / "runs" / "new_run").is_symlink()
    assert ck == str(tmp / "scratch" / "own_encoder_ckpt")
    old = repo / "results" / "runs" / "old_run"
    old.mkdir()
    Q.prepare_pretrain_run("old_run")
    enc = old / "encoder.pt"
    assert enc.is_symlink() and not enc.exists()
    enc.write_bytes(b"x")  # a writer follows the dangling link
    assert (tmp / "scratch" / "results" / "runs" / "old_run" / "encoder.pt").read_bytes() == b"x"


def test_build_prelinks_features_heads_and_probes(stores):
    repo, tmp, _ = stores
    jobs = Q.build(["encA"], "none", 0.0, [0, 1], 3, [0, 1, 2])
    feats = repo / "data" / "cache" / "features" / "encA"
    assert feats.is_symlink()
    fjob = next(j for j in jobs if j["kind"] == "features")
    assert fjob["cmd"][fjob["cmd"].index("--out-dir") + 1] == os.path.realpath(feats)
    heads = [j for j in jobs if j["kind"] == "obj_head"]
    assert len(heads) == 2 * 2 * 3  # folds x {outer, inner} x seeds
    for j in heads:
        assert (repo / "results" / "runs" / j["job_id"]).is_symlink()
    for k in (0, 1):
        assert (repo / "results" / "runs" / f"repr_encA_f{k}_s0").is_symlink()


def test_inner_protocol_only_on_requested_folds(stores):
    jobs = Q.build(["encB"], "none", 0.0, [0, 1, 2], 3, [0, 1, 2], inner_folds=[0])
    heads = [j["job_id"] for j in jobs if j["kind"] == "obj_head"]
    assert len(heads) == 3 * 3 + 3  # outer on 3 folds + inner on fold 0 only
    assert all("_f0_" in h for h in heads if h.startswith("own_inner3_"))


def test_tailneg_head_variant_config(stores):
    """S4C wave B H4: the generated inner-fold config carries R6 B3's fixed options and its own split/run names."""
    import yaml

    from src.train.head import HeadConfig

    repo, _, _ = stores
    jobs = Q.build(["encC"], "mse_align", 1.0, [2], 3, [0, 1, 2], outer=False, features=False, repr_=False,
                   task="S4.C", variant="tailneg")
    heads = [j for j in jobs if j["kind"] == "obj_head"]
    assert [j["job_id"] for j in heads] == [f"own_inner3_tailneg_encC_f2_s{h}" for h in (0, 1, 2)]
    cfg_path = repo / heads[0]["cmd"][heads[0]["cmd"].index("--config") + 1]
    assert cfg_path.name == "encC_inner3_tailneg_s4c.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    assert cfg["split_suffix"] == "c_tailneg" and cfg["inner_eval_fold"] == 3 and cfg["task"] == "S4.C"
    hc = HeadConfig.from_dict(cfg["head"])
    assert (hc.neg_weighting, hc.tail_q, hc.tail_mass, hc.trim_q, hc.pos_fraction, hc.crossfit_parts,
            hc.warm_start) == ("tail_kl", 0.95, 0.5, 0.99, 0.10, 4, "base")


def test_aug_head_variant_config(stores):
    """S4C wave B H5: aug_views 2, its own split suffix and run names."""
    import yaml

    from src.train.head import HeadConfig

    repo, _, _ = stores
    jobs = Q.build(["encD"], "mse_align", 1.0, [0, 1], 3, [0, 1, 2], outer=False, features=False, repr_=False,
                   task="S4.C", variant="aug")
    heads = [j["job_id"] for j in jobs if j["kind"] == "obj_head"]
    assert heads == [f"own_inner3_aug_encD_f{k}_s{h}" for k in (0, 1) for h in (0, 1, 2)]
    cfg = yaml.safe_load((repo / "configs" / "own_encoder_heads" / "encD_inner3_aug_s4c.yaml").read_text())
    assert cfg["split_suffix"] == "c_aug" and HeadConfig.from_dict(cfg["head"]).aug_views == 2
