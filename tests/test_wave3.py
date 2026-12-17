"""S4X wave 3 (docs/journal/S4X_DESIGN.md section 6), head side and orchestration: the W3-3
duration-stratified sampler (src/train/head.py, src/run.py), the anchor recipe it must leave untouched,
the head-only paired read-out (scripts/experiments/s4x_report.py --head-pairs) and the wave-3 script
(scripts/experiments/s4x_wave3.py: derived configs, queues, off-volume storage, pretraining wrapper)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from scripts.experiments import s4x_report as R
from scripts.experiments import s4x_wave3 as W
from src.train import head as H
from src.train.head import HeadConfig, fit_head

REPO = Path(__file__).resolve().parents[1]
ANCHOR = REPO / "configs" / "anchor_rebaseline.yaml"
#: sha256 of configs/anchor_rebaseline.yaml as registered for every anchor_rebaseline_f<k>_s<h> row.
ANCHOR_SHA = "4871a79b39aa9b9ca794f0250b13f2468be1ddabbcd73b65164415df56690f76"


def world(n=800, seed=0):
    """Features with a planted class signal, and a duration stratum that is a label shortcut
    (positives mostly short, as in CODE-15%: D-035)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    short = np.where(y == 1, rng.random(n) < 0.85, rng.random(n) < 0.5)
    x = rng.standard_normal((n, 12, 32)).astype(np.float32)
    x[y == 1, :, :4] += 1.5
    return x, y, (~short).astype(np.int64)  # stratum 1 = long (>= 8 s)


# --------------------------------------------------------------------------- the anchor is untouched


def test_anchor_config_hash_and_sampler_are_unchanged():
    text = ANCHOR.read_text(encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    from src.run import load_config

    assert load_config(ANCHOR)[2] == sha == ANCHOR_SHA
    registered = set()
    with open(REPO / "results" / "registry.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if '"anchor_rebaseline_f' in line:
                r = json.loads(line)
                if r["run_id"].startswith("anchor_rebaseline_f"):
                    registered.add(r["config_sha"])
    assert registered == {sha}, "the anchor's config text (and so its config_sha) must not change"
    cfg = HeadConfig.from_dict(yaml.safe_load(text)["head"])
    assert cfg.sampler is None and cfg.balanced and HeadConfig().sampler is None
    assert "sampler" not in yaml.safe_load(text)["head"]


def test_default_sampler_draws_are_the_anchors_and_ignore_strata():
    _, y, strata = world()
    cfg = HeadConfig()
    w = torch.from_numpy((1.0 / np.bincount(y, minlength=2).astype(np.float64))[y])
    want = torch.multinomial(w, len(y), replacement=True, generator=torch.Generator().manual_seed(5)).numpy()
    got = H._epoch_order(y, cfg, torch.Generator().manual_seed(5))
    got_s = H._epoch_order(y, cfg, torch.Generator().manual_seed(5), strata)
    assert np.array_equal(got, want) and np.array_equal(got_s, want)


def test_anchor_fit_is_bit_identical_with_or_without_strata():
    x, y, strata = world()
    cfg = HeadConfig()
    h1, l1 = fit_head(x, y, cfg, seed=3)
    h2, l2 = fit_head(x, y, cfg, seed=3, strata=strata)
    assert all(torch.equal(a, b) for a, b in zip(h1.state_dict().values(), h2.state_dict().values()))
    assert l1["train_loss"] == l2["train_loss"] and "sampler" not in l1 and "sampler" not in l2


# --------------------------------------------------------------------------- the W3-3 sampler


def test_stratified_weights_balance_classes_within_strata_and_keep_stratum_frequencies():
    _, y, s = world()
    w = H._stratified_balanced_weights(y, s).numpy()
    q = w / w.sum()
    for sv in (0, 1):
        in_s = s == sv
        assert q[in_s & (y == 1)].sum() == pytest.approx(q[in_s & (y == 0)].sum())  # q(y=1|s) = 1/2
        assert q[in_s].sum() == pytest.approx(in_s.mean())  # q(s) = p(s)
    for yv in (0, 1):
        assert q[y == yv].sum() == pytest.approx(0.5)  # each class keeps total mass 1/2, as the anchor's
    # equal to the CCI arm's NuRD reweighting composed with the balanced sampler, over the whole pool
    from scripts.experiments.cci_head import nurd_weights, sampling_weights

    ref = sampling_weights(y, nurd_weights(y, s.astype(str)))
    assert np.allclose(q, ref / ref.sum(), rtol=1e-12, atol=0)


def test_stratified_draws_remove_the_duration_label_association():
    _, y, s = world(n=4000, seed=1)
    cfg = HeadConfig(sampler="duration_stratified")
    order = H._epoch_order(y, cfg, torch.Generator().manual_seed(0), s)
    anchor = H._epoch_order(y, HeadConfig(), torch.Generator().manual_seed(0))
    pos_rate = lambda idx, sv: y[idx][s[idx] == sv].mean()  # noqa: E731
    assert abs(pos_rate(order, 0) - 0.5) < 0.03 and abs(pos_rate(order, 1) - 0.5) < 0.03
    assert pos_rate(anchor, 0) - pos_rate(anchor, 1) > 0.25  # the shortcut the anchor's sampler carries
    table = H.sampler_table(y, s)
    assert table["q_pos_given_stratum"] == {"0": pytest.approx(0.5), "1": pytest.approx(0.5)}
    assert table["anchor_q_pos_given_stratum"]["0"] > table["anchor_q_pos_given_stratum"]["1"]


def test_stratified_fit_trains_differs_from_the_anchor_and_is_deterministic():
    x, y, s = world()
    cfg = HeadConfig(sampler="duration_stratified")
    h1, log = fit_head(x, y, cfg, seed=3, strata=s)
    h2, _ = fit_head(x, y, cfg, seed=3, strata=s)
    ha, _ = fit_head(x, y, HeadConfig(), seed=3)
    assert all(torch.equal(a, b) for a, b in zip(h1.state_dict().values(), h2.state_dict().values()))
    assert not all(torch.equal(a, b) for a, b in zip(h1.state_dict().values(), ha.state_dict().values()))
    assert log["sampler"]["kind"] == "duration_stratified" and len(log["sampler"]["cells"]) == 4
    assert log["config"]["sampler"] == "duration_stratified" and np.isfinite(log["train_loss"][0])


def test_sampler_settings_are_validated():
    x, y, s = world()
    with pytest.raises(ValueError):
        HeadConfig(sampler="by_source")
    with pytest.raises(ValueError):
        HeadConfig(sampler="duration_stratified", balanced=False)
    cfg = HeadConfig(sampler="duration_stratified")
    with pytest.raises(ValueError):
        fit_head(x, y, cfg, seed=0)  # strata required
    with pytest.raises(ValueError):
        fit_head(x, y, cfg, seed=0, strata=s[:-1])
    s_bad = s.copy()
    s_bad[y == 1] = 0  # stratum 1 then has no positive: it cannot be balanced
    with pytest.raises(ValueError):
        fit_head(x, y, cfg, seed=0, strata=s_bad)


def test_run_passes_duration_strata_from_the_metadata():
    from src.run import sampler_inputs

    meta = pd.DataFrame({"duration_s": [7.335, 10.24, 10.0, 8.0, 7.999]})
    rows = np.array([0, 1, 3, 4])
    assert sampler_inputs(meta, rows, None) == {}
    got = sampler_inputs(meta, rows, "duration_stratified")["strata"]
    assert got.tolist() == [0, 1, 1, 0]  # duration_s >= 8 s is the long stratum (S1.8)
    with pytest.raises(ValueError):
        sampler_inputs(pd.DataFrame({"duration_s": [np.nan, 10.0]}), np.array([0, 1]), "duration_stratified")


# --------------------------------------------------------------------------- derived configs


def test_dsb_configs_are_the_anchor_recipe_plus_the_sampler():
    base = yaml.safe_load(ANCHOR.read_text())
    for name, (demo, suffix, ctl) in W.DSB.items():
        cfg = yaml.safe_load((REPO / "configs" / "s4x" / f"{name}.yaml").read_text())
        assert cfg == W.dsb_config(name)  # the committed file is what the generator writes
        assert cfg["run_name"] == name and cfg["split_suffix"] == suffix and cfg["task"] == "S5"
        assert (cfg["model"], cfg["objective"], cfg["beta"]) == (base["model"], base["objective"], base["beta"])
        head = dict(cfg["head"])
        assert head.pop("sampler") == "duration_stratified" and head.pop("demographics") is demo
        assert head == base["head"]
        rest = {k: v for k, v in cfg.items() if k not in ("head", "run_name", "task", "split_suffix")}
        assert rest == {k: v for k, v in base.items() if k not in ("head", "run_name", "task")}
        HeadConfig.from_dict(cfg["head"])  # valid
        if demo:
            assert "D-028" in (REPO / "configs" / "s4x" / f"{name}.yaml").read_text()
            ref = yaml.safe_load((REPO / "configs" / "s4x" / f"{ctl}.yaml").read_text())
            assert ref["head"]["demographics"] is True and ref["head"].get("sampler") is None


# --------------------------------------------------------------------------- head-only read-out


def _hrow(run_name, k, h, es, metric, v, ts="2026-10-06T00:00:00+00:00"):
    return {"run_id": f"{run_name}_f{k}_s{h}", "objective": "mse_align", "eval_set": es, "metric": metric,
            "value": v, "timestamp": ts}


def test_head_pairs_cluster_by_fold_and_reuse_the_verdict(monkeypatch):
    rows = []
    for k in range(5):
        for h in range(3):
            for es, met in R.PRIMARY + R.SCREEN + R.GUARDS:
                rows.append(_hrow("anchor_dsb", k, h, es, met, 0.30 + 0.01 + 0.001 * k))
                rows.append(_hrow("anchor_rebaseline", k, h, es, met, 0.30))
                rows.append(_hrow("anchor_dsb_demo", k, h, es, met, 0.30 + (0.002 if k % 2 else -0.002)))
                rows.append(_hrow("anchor_demo", k, h, es, met, 0.30))
    rows.append(_hrow("anchor_dsb", 0, 0, "L2_P2_near_normal", "tpr_at_5", 0.99, ts="2026-10-05T00:00:00+00:00"))
    got = R.collect_runs(rows, "anchor_dsb")[("L2_P2_near_normal", "tpr_at_5")]
    assert len(got) == 15 and got[("pair", 0, 0)] == pytest.approx(0.31)  # latest row wins
    assert not any(k[1:] == (0, 0) and v > 0.9 for k, v in got.items())
    res = R.paired(got, R.collect_runs(rows, "anchor_rebaseline")[("L2_P2_near_normal", "tpr_at_5")], "pair")
    assert res["n_pairs"] == 15 and res["n_clusters"] == 5 and res["clustered_lo"] > 0
    monkeypatch.setattr(R, "read", lambda path=None: iter(rows))
    text = R.head_pairs_report([("anchor_dsb", "anchor_rebaseline"), ("anchor_dsb_demo", "anchor_demo")])
    assert "anchor_dsb vs anchor_rebaseline  → **WORKS**" in text
    assert "anchor_dsb_demo vs anchor_demo  → **NULL**" in text and "15 / 5" in text
    only = R.head_pairs_report([("anchor_dsb", "anchor_rebaseline")], folds={0, 1})
    assert "6 / 2" in only
    # anchor_dsb_demo's runs never match the anchor_dsb pattern
    assert all(k[1] in range(5) for k in R.collect_runs(rows, "anchor_dsb")[("L2_hard", "tpr_at_5")])
    assert len(R.collect_runs(rows, "anchor_dsb")[("L2_hard", "tpr_at_5")]) == 15


# --------------------------------------------------------------------------- the wave-3 script


def test_stage1_queue_contents_and_order(monkeypatch):
    monkeypatch.setattr(W.Q, "head_config", lambda rid, arm, beta, demo: _fake_head_config(rid, arm, demo))
    monkeypatch.setattr(W, "encoder_exists", lambda rid: True)  # the fold-0 none_e30 encoders (D-025)
    jobs = W.stage1_jobs()
    ids = [j["job_id"] for j in jobs]
    assert len(ids) == len(set(ids))
    pre = [j for j in jobs if j["kind"] == "pretrain"]
    assert [j["job_id"] for j in pre] == [
        "pretrain_tcmae_e30_per_lead_b0_f0_s0", "pretrain_tcmae_sigreg_per_lead_b0_f0_s0",
        "pretrain_tcmae_sigreg_per_lead_b0_f0_s1", "pretrain_tcmae_sigreg_per_lead_b0_f0_s2",
        "pretrain_tcmae_e30_per_lead_b0_f0_s1", "pretrain_tcmae_e30_per_lead_b0_f0_s2"]
    assert ids[:len(pre)] == [j["job_id"] for j in pre]  # pretraining has the queue's first claim
    for j in pre:
        rid = j["job_id"][len("pretrain_"):]
        assert j["cmd"][:6] == [W.PY, "-m", "scripts.experiments.s4x_wave3", "pretrain", "--run-id", rid]
        assert j["cmd"][6] == "--" and "--config" in j["cmd"] and "clean_on_retry" not in j
        assert j["gpu_mem_gb"] == 18 and j["done_marker"] == f"results/runs/{rid}/encoder.pt"
        cfg = j["cmd"][j["cmd"].index("--config") + 1]
        assert cfg == W.ARMS[rid.split("_per_lead")[0]][0]
    heads = [j for j in jobs if j["kind"] == "obj_head"]
    assert len(heads) == 3 * 3 * 2 * 3  # (tcmae_e30, none_e30, tcmae_sigreg) x 3 encoders x 2 head types x 3
    ctl = [j for j in jobs if "none_per_lead_b0_e30" in j["job_id"]]
    assert {j["kind"] for j in ctl} == {"features", "obj_head", "representation"}  # encoders exist (D-025)
    assert all("none_e30" in j["tags"] for j in ctl)
    dsb = [j for j in jobs if j["kind"] == "head"]
    assert len(dsb) == 5 * 2 * 3 and {j["cmd"][4] for j in dsb} == {"configs/s4x/anchor_dsb.yaml",
                                                                  "configs/s4x/anchor_dsb_demo.yaml"}
    assert all("S5" in j["tags"] for j in dsb)
    assert all(j["log"].startswith("logs/jobs/s4x_wave3/") for j in jobs)
    feats = {j["job_id"] for j in jobs if j["kind"] == "features"}
    for j in jobs:  # every dependency is in the queue
        assert set(j["depends_on"]) <= set(ids)
        if j["kind"] in ("obj_head", "representation"):
            assert set(j["depends_on"]) <= feats


def _fake_head_config(rid, arm, demo):
    """Stands in for s4x_queue.head_config, which writes configs/s4x_heads/: a throwaway file inside the
    repository (the queue builder needs a repo-relative path) holding only the run_name."""
    return _TmpHead.make(rid, arm, demo)


class _TmpHead:
    dir: Path | None = None

    @classmethod
    def make(cls, rid, arm, demo):
        import tempfile

        if cls.dir is None:
            cls.dir = Path(tempfile.mkdtemp(prefix="_test_w3heads_", dir=str(REPO / "configs" / "s4x_heads")))
        suffix = "demo" if demo else "anchorhead"
        p = cls.dir / f"{rid}_{suffix}.yaml"
        p.write_text(yaml.safe_dump({"run_name": f"s4x_{suffix}_{rid}", "objective": arm}))
        return p


@pytest.fixture(autouse=True)
def _cleanup_tmp_heads():
    yield
    import shutil

    if _TmpHead.dir is not None:
        shutil.rmtree(_TmpHead.dir, ignore_errors=True)
        _TmpHead.dir = None


def test_stage2_adds_the_e30_control_pretraining_only_where_missing(monkeypatch):
    monkeypatch.setattr(W.Q, "head_config", lambda rid, arm, beta, demo: _fake_head_config(rid, arm, demo))
    monkeypatch.setattr(W, "encoder_exists", lambda rid: "_f0_" in rid)
    jobs = W.stage2_jobs(["tcmae_sigreg", "tcmae_e30"], folds=(1,))
    pre = {j["job_id"] for j in jobs if j["kind"] == "pretrain"}
    assert pre == {f"pretrain_{a}_per_lead_b0_f1_s{s}" for a in ("tcmae_sigreg", "tcmae_e30") for s in range(3)} | \
        {f"pretrain_none_per_lead_b0_e30_f1_s{s}" for s in range(3)}
    ctl = next(j for j in jobs if j["job_id"] == "pretrain_none_per_lead_b0_e30_f1_s0")
    assert ctl["cmd"][ctl["cmd"].index("--config") + 1] == "configs/objectives/none.yaml"
    assert ctl["cmd"][-4:] == ["--epochs", "30", "--beta", "0"] and ctl["cmd"][5] == "none_per_lead_b0_e30_f1_s0"
    feat = next(j for j in jobs if j["job_id"] == "features_none_per_lead_b0_e30_f1_s0")
    assert feat["depends_on"] == ["pretrain_none_per_lead_b0_e30_f1_s0"]
    assert not any(j["job_id"].startswith("pretrain_none_per_lead_b0_f") for j in jobs)  # W3-2's control exists
    pinned = W.pin_gpus(jobs, pretrain_gpus=[4, 0, 1], other_gpus=[3, 2])
    assert all(j["gpus"] == ([0, 1, 4] if j["kind"] == "pretrain" else [2, 3]) for j in pinned)
    assert "gpus" not in jobs[0] and all("gpus" not in j for j in W.pin_gpus(jobs))
    assert all(("gpus" in j) == (j["kind"] == "pretrain") for j in W.pin_gpus(jobs, pretrain_gpus=[0]))
    with pytest.raises(ValueError):
        W.stage2_jobs(["normpix"])
    monkeypatch.setattr(W, "encoder_exists", lambda rid: False)
    with pytest.raises(RuntimeError):
        W.stage1_jobs()  # stage 1 reuses the existing fold-0 30-epoch encoders; it never retrains them


def test_offvolume_links_new_paths_and_leaves_existing_ones(tmp_path):
    store = tmp_path / "store"
    new = tmp_path / "repo" / "runs" / "x"
    assert W.offvolume(new, store) == "linked"
    assert new.is_symlink() and (store / "x").is_dir() and new.resolve() == (store / "x").resolve()
    assert W.offvolume(new, store) == "symlink"
    local = tmp_path / "repo" / "runs" / "y"
    local.mkdir(parents=True)
    assert W.offvolume(local, store) == "local" and not local.is_symlink() and not (store / "y").exists()
    dangling = tmp_path / "repo" / "runs" / "z"
    dangling.symlink_to(store / "gone" / "z")
    assert W.offvolume(dangling, store) == "symlink" and (store / "gone" / "z").is_dir()


def test_bulky_outputs_cover_runs_and_features_not_representation():
    jobs = [{"kind": "pretrain", "done_marker": "results/runs/a/encoder.pt"},
            {"kind": "features", "done_marker": "data/cache/features/a/meta.json"},
            {"kind": "obj_head", "done_marker": "results/runs/s4x_demo_a_f0_s0/run.json"},
            {"kind": "head", "done_marker": "results/runs/anchor_dsb_f0_s0/run.json"},
            {"kind": "representation", "done_marker": "results/runs/repr_a_f0_s0/run.json"}]
    got = [(str(p.relative_to(REPO)), k) for p, k in W.bulky_outputs(jobs)]
    assert got == [("results/runs/a", "pretrain"), ("data/cache/features/a", "features"),
                   ("results/runs/s4x_demo_a_f0_s0", "head"), ("results/runs/anchor_dsb_f0_s0", "head")]


def test_scratch_first_placement_keeps_the_free_space_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "REPO", tmp_path)
    jobs = [{"kind": "features", "done_marker": f"data/cache/features/e{i}/meta.json"} for i in range(4)]
    jobs += [{"kind": "pretrain", "done_marker": "results/runs/e0/encoder.pt"},
             {"kind": "head", "done_marker": "results/runs/s4x_demo_e0_f1_s0/run.json"}]
    # 360 GB free: two 27 GB caches fit above the 300 GB floor, the third would not
    plan = W.plan_storage(jobs, 360.0)
    stores = [str(d) for _, d in plan]
    assert stores[:2] == [str(W.SCRATCH / "data" / "cache" / "features")] * 2
    assert stores[2:4] == [str(W.STORE / "features")] * 2
    assert stores[4] == str(W.SCRATCH / "results" / "runs") and stores[5] == str(W.SCRATCH / "results" / "runs")
    assert all(d == W.STORE / ("features" if "features" in str(p) else "runs") for p, d in W.plan_storage(jobs, 250.0))
    # an existing path keeps its target and reserves nothing
    (tmp_path / "data" / "cache" / "features" / "e0").mkdir(parents=True)
    plan = W.plan_storage(jobs, 360.0)
    assert [str(d) for _, d in plan][1:3] == [str(W.SCRATCH / "data" / "cache" / "features")] * 2


def test_clean_partial_run_empties_only_an_unfinished_results_runs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "REPO", tmp_path)
    runs = tmp_path / "results" / "runs"
    store = tmp_path / "store" / "r1"
    store.mkdir(parents=True)
    (store / "config.yaml").write_text("x")
    (store / "train_log.jsonl").write_text("x")
    runs.mkdir(parents=True)
    (runs / "r1").symlink_to(store)
    assert W.clean_partial_run(runs / "r1") == ["config.yaml", "train_log.jsonl"]
    assert (runs / "r1").is_symlink() and store.is_dir() and not any(store.iterdir())
    (store / "encoder.pt").write_text("done")
    assert W.clean_partial_run(runs / "r1") == [] and (store / "encoder.pt").exists()
    elsewhere = tmp_path / "other" / "r2"
    elsewhere.mkdir(parents=True)
    with pytest.raises(ValueError):
        W.clean_partial_run(elsewhere)


def test_pretrain_wrapper_cleans_then_runs_the_trainer_with_the_run_id(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "REPO", tmp_path)
    run_dir = tmp_path / "results" / "runs" / "rid"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text("partial")
    seen = {}
    import src.objectives.pretrain as P

    monkeypatch.setattr(P, "main", lambda argv: seen.setdefault("argv", argv))
    assert W.main(["pretrain", "--run-id", "rid", "--", "--config", "c.yaml", "--seed", "1"]) == 0
    assert seen["argv"] == ["--config", "c.yaml", "--seed", "1", "--run-id", "rid"]
    assert not (run_dir / "config.yaml").exists()
    (run_dir / "encoder.pt").write_text("done")
    seen.clear()
    assert W.main(["pretrain", "--run-id", "rid", "--", "--config", "c.yaml"]) == 0 and not seen
    with pytest.raises(SystemExit):
        W.main(["pretrain", "--run-id", "rid"])  # the trainer's arguments go after --


# --------------------------------------------------------------------------- single-slot check, compute


def _srow(rid, es, v, lo, ts="2026-10-06T00:00:00+00:00"):
    return {"run_id": rid, "eval_set": es, "metric": "tpr_at_5", "value": v, "ci_low": lo, "timestamp": ts}


def test_slot_check_is_the_d038_form_of_the_registered_rule():
    rows = []
    for s in range(3):  # anchor fold 0: primary 0.244, guard ci_low 0.45, p5 0.25
        rows += [_srow(f"anchor_rebaseline_f0_s{s}", "L2_P2_near_normal", 0.244, 0.18),
                 _srow(f"anchor_rebaseline_f0_s{s}", "L2_hard", 0.53, 0.45),
                 _srow(f"anchor_rebaseline_f0_s{s}", "P5_worst_group", 0.25, 0.20)]
        rows.append(_srow(f"anchor_rebaseline_f1_s{s}", "L2_P2_near_normal", 0.9, 0.9))  # other fold: ignored
    for s in range(9):
        rid = f"s4x_anchorhead_tcmae_sigreg_per_lead_b0_f0_s{s // 3}_f0_s{s % 3}"
        rows += [_srow(rid, "L2_P2_near_normal", 0.26, 0.20), _srow(rid, "L2_hard", 0.53, 0.46),
                 _srow(rid, "P5_worst_group", 0.25, 0.2)]
        big = f"s4x_demo_tcmae_sigreg_per_lead_b0_f0_s{s // 3}_f0_s{s % 3}"
        rows += [_srow(big, "L2_P2_near_normal", 0.33, 0.25), _srow(big, "L2_hard", 0.50, 0.44),
                 _srow(big, "P5_worst_group", 0.26, 0.2)]
    cands = {"small": r"s4x_anchorhead_tcmae_sigreg_per_lead_b0_f0_s\d+_f0_s\d+",
             "big": r"s4x_demo_tcmae_sigreg_per_lead_b0_f0_s\d+_f0_s\d+", "absent": r"nothing_f0_s\d+"}
    out = W.slot_check(cands, rows=rows)
    assert out["anchor"]["primary"] == {"mean": pytest.approx(0.244), "ci_low_mean": pytest.approx(0.18), "n": 3}
    assert out["candidates"]["small"]["qualifies"] is False  # +0.016 is far from clearing the rule
    assert out["candidates"]["big"]["qualifies"] is True and out["qualifiers"] == ["big"]
    assert out["candidates"]["absent"] == {"note": "no rows"}
    rows_guard = [dict(r, value=0.40) if r["run_id"].startswith("s4x_demo") and r["eval_set"] == "L2_hard" else r
                  for r in rows]
    assert W.slot_check(cands, rows=rows_guard)["qualifiers"] == []  # guard below the anchor's ci_low
    names = W.wave3_candidates()
    assert set(names) == {"tcmae_e30/anchorhead", "tcmae_e30/demo", "tcmae_sigreg/anchorhead",
                          "tcmae_sigreg/demo", "anchor_dsb", "anchor_dsb_demo"}
    # pooled over folds (D-043 convention): the other fold's anchor rows now count
    pooled = W.slot_check({"small": cands["small"]}, rows=rows, folds=(0, 1))
    assert pooled["anchor"]["primary"]["n"] == 6 and pooled["folds"] == [0, 1]
    import re

    five = W.wave3_candidates(range(5))
    assert re.fullmatch(five["anchor_dsb"], "anchor_dsb_f4_s2") and not re.fullmatch(five["anchor_dsb"],
                                                                                      "anchor_dsb_demo_f4_s2")
    assert re.fullmatch(five["tcmae_sigreg/demo"], "s4x_demo_tcmae_sigreg_per_lead_b0_f3_s1_f3_s0")


def test_compute_sums_slot_hours_by_kind(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "REPO", tmp_path)
    st = {"counts": {"done": 2}, "jobs": {
        "pretrain_x_per_lead_b0_f0_s0": {"kind": "pretrain", "state": "done", "wall_s": 7200.0},
        "x_f0_s0": {"kind": "head", "state": "done", "wall_s": 1800.0}}}
    (tmp_path / "status").mkdir()
    (tmp_path / "status" / "s4x_wave3.json").write_text(json.dumps(st))
    rd = tmp_path / "results" / "runs" / "x_per_lead_b0_f0_s0"
    rd.mkdir(parents=True)
    (rd / "run.json").write_text(json.dumps({"train_seconds": 3600.0}))
    out = W.compute(tmp_path / "status")
    assert out["s4x_wave3"]["slot_h_by_kind"] == {"head": 0.5, "pretrain": 2.0}
    assert out["s4x_wave3"]["slot_h"] == 2.5 and out["s4x_wave3"]["pretrain_train_h"] == 1.0


def test_s19_head_pairs_section_reads_the_provenance_clean_frames():
    rows = []
    for k in range(5):
        for h in range(3):
            for es, met in (("L2_P2n_code_near_normal", "tpr_at_5"), ("L2_P2n_code_near_normal", "auroc")):
                rows.append(_hrow("anchor_dsb", k, h, es, met, 0.10 + (0.02 if h == 0 else 0.0)))
                rows.append(_hrow("anchor_rebaseline", k, h, es, met, 0.10))
    text = "\n".join(W.s19_head_pairs_section([("anchor_dsb", "anchor_rebaseline")], rows))
    line = next(l for l in text.splitlines() if l.startswith("| L2_P2n_code_near_normal / tpr_at_5"))
    assert "15 / 5 / 5" in line and "10" in line  # 10 of 15 pairs tie exactly
    assert "| L2_P5_mean_group / tpr_at_5 |" in text  # the extra S1.9 row is listed (no rows: empty cells)


# --------------------------------------------------------------------------- GPU relay


def test_relay_step_passes_freed_gpus_to_stage2_and_keeps_stage1_on_2_3():
    assert W.gpu_list("2,3\n0, 1") == [0, 1, 2, 3] and W.gpu_list("") == [] and W.gpu_list(None) == []
    assert W.relay_step("2,3", "", True) == ("2,3", "")  # nothing freed yet: no stage-2 GPU
    assert W.relay_step("2,3\n,0,1", "", True) == ("2,3", "0,1")  # appended by the own-encoder side
    assert W.relay_step("2,3", "0,1", True) == ("2,3", "0,1")  # steady state
    assert W.relay_step("2,3,4,5,6,7", "0,1", True) == ("2,3", "0,1,4,5,6,7")
    assert W.relay_step("2,3", "0,1", False) == ("2,3", "0,1,2,3")  # stage 1 done: 2,3 join stage 2
    assert W.relay_step("0,1", "", True) == ("2,3", "0,1")  # a rewrite without 2,3 still leaves stage 1 on 2,3


def test_relay_launches_the_stage2_driver_once_and_returns_its_exit(tmp_path, monkeypatch):
    import subprocess

    dead = subprocess.Popen(["true"])
    dead.wait()
    s1, s2 = tmp_path / "s1.gpus", tmp_path / "s2.gpus"
    s1.write_text("2,3,0\n")
    root = tmp_path / "root"
    root.mkdir()
    marker = root / "m.done"
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"job_id": "j", "cmd": ["/bin/sh", "-c", f"touch {marker}"], "gpu_mem_gb": 1,
                             "cpus": 1, "done_marker": str(marker), "log": str(root / "j.log"), "gpus": [0]}) + "\n")
    rc = W.run_relay(dead.pid, s1, s2, q, ["--no-smi", "--poll-interval", "0.05", "--root", str(root),
                                           "--status-dir", str(tmp_path / "status")],
                     tmp_path / "driver.log", poll=0.05, max_polls=400)
    assert rc == 0 and marker.exists()
    assert s1.read_text().strip() == "2,3" and W.gpu_list(s2.read_text()) == [0, 2, 3]
    st = json.loads((tmp_path / "status" / "q.json").read_text())
    assert st["jobs"]["j"]["gpu"] == 0


def test_shared_store_override_and_stage2_queue_name(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "REPO", tmp_path)
    monkeypatch.setattr(W, "STORE", tmp_path / "shared")
    monkeypatch.setattr(W, "SCRATCH", tmp_path / "scratch")
    monkeypatch.setattr(W, "scratch_free_gb", lambda: 10_000.0)
    jobs = [{"kind": "features", "done_marker": "data/cache/features/e0/meta.json"},
            {"kind": "pretrain", "done_marker": "results/runs/e0/encoder.pt"}]
    assert W.prepare_storage(jobs, dry_run=True) == {"would-link-scratch": 2}
    assert W.prepare_storage(jobs, store="shared") == {"linked-shared": 2}
    assert (tmp_path / "data" / "cache" / "features" / "e0").resolve() == (tmp_path / "shared" / "features" / "e0").resolve()
    with pytest.raises(ValueError):
        W.prepare_storage(jobs, store="scratch")


def test_stage2_e30_queue_logs_under_its_own_name(monkeypatch):
    monkeypatch.setattr(W.Q, "head_config", lambda rid, arm, beta, demo: _fake_head_config(rid, arm, demo))
    monkeypatch.setattr(W, "encoder_exists", lambda rid: "_f0_" in rid)
    jobs = W.stage2_jobs(["tcmae_e30"], folds=(1, 2), qname="s4x_wave3_stage2_e30")
    assert all(j["log"].startswith("logs/jobs/s4x_wave3_stage2_e30/") for j in jobs)
    pre = [j["job_id"] for j in jobs if j["kind"] == "pretrain"]
    assert pre[:6] == [f"pretrain_tcmae_e30_per_lead_b0_f1_s{s}" for s in range(3)] + \
        [f"pretrain_none_per_lead_b0_e30_f1_s{s}" for s in range(3)]  # arm and control of a fold together
    assert len(pre) == 12 and sum(j["kind"] == "obj_head" for j in jobs) == 2 * 2 * 3 * 2 * 3
