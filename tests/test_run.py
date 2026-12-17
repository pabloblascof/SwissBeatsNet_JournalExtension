"""src/run.py end to end on a synthetic mini-world.

Builds, in ``tmp_path``: ``metadata.parquet`` with the ARCHITECTURE.md
columns, a frozen-splits JSON keyed by ``patient_key``, a feature cache with a
planted class signal, and a config. Then runs a fold and checks the artefacts
and registry rows -- and that the leakage guard trips when a config asks to
train on the reporting fold.

The real ``results/`` and ``data/`` are never touched: the config points
``results_root`` and ``registry_path`` at ``tmp_path``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from src import run as runmod
from src.eval import registry as R

N, N_OUTER, N_INNER, DIM = 800, 4, 4, 768


def make_world(tmp_path, planted=2.0, seed=0):
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=N, p=[0.6, 0.15, 0.25])
    label = np.where(source == "SaMi-Trop", 1, np.where(source == "PTB-XL", 0,
                     (rng.random(N) < 0.25).astype(int)))
    six = np.where(rng.random(N) < 0.5, 1.0, 0.0)
    six[source == "SaMi-Trop"] = np.nan
    record = [f"code_15/{i}" if s == "CODE-15%" else f"samitrop/{i}" if s == "SaMi-Trop"
              else f"ptbxl/00000/{i:05d}_hr" for i, s in enumerate(source)]
    # ~2 records per CODE patient so the split is genuinely patient-level.
    patient = [f"code15:{i // 2}" if s == "CODE-15%" else f"samitrop:{i}" if s == "SaMi-Trop"
               else f"ptbxl:{i}" for i, s in enumerate(source)]
    fs = np.where(source == "PTB-XL", 500, 400)
    duration = np.where(source == "PTB-XL", 10.0, rng.choice([7.3, 10.2], N))
    meta = pd.DataFrame({
        "record": record, "source": source, "exam_id": np.arange(N), "patient_key": patient,
        "age": rng.uniform(20, 80, N), "sex": rng.choice(["Male", "Female"], N),
        "chagas_raw": label, "ever_positive": label,
        "label_any_positive": label.astype(float),
        "label_majority_pos": label.astype(float), "label_majority_neg": label.astype(float),
        "label_drop_conflicting": label.astype(float), "label_exam_level": label.astype(float),
        "1dAVb": 1.0 - six, "RBBB": 0.0, "LBBB": 0.0, "SB": 0.0, "ST": 0.0, "AF": 0.0,
        "normal_ecg": np.where(rng.random(N) < 0.5, 1.0, 0.0), "n_abnormal": 1.0 - six,
        "near_normal_six": six, "label_provenance": "synthetic",
        "fs": fs, "n_samples": (fs * duration).astype(int), "duration_s": duration,
        "age_band": rng.choice(["<40", "40-60", ">60"], N), "outer_fold": -1, "inner_fold": -1,
    })
    try:  # conform to the shared contract when the module is present
        from src.data.metadata import COLUMNS
        assert list(meta.columns) == COLUMNS, (list(meta.columns), COLUMNS)
    except ImportError:
        pass
    # drop one record under the policy to exercise NaN handling
    meta.loc[5, "label_any_positive"] = np.nan

    patients = sorted(set(patient))
    outer = {p: i % N_OUTER for i, p in enumerate(patients)}
    inner = {p: (i // N_OUTER) % N_INNER for i, p in enumerate(patients)}
    splits = {"version": 1, "seed": 1, "n_outer": N_OUTER, "n_inner": N_INNER,
              "stratify": ["source"], "sha256_of_patient_table": "x", "outer": outer, "inner": inner}

    cache = tmp_path / "cache"
    fdir = cache / "features" / "anchor_good_disco"
    fdir.mkdir(parents=True)
    meta.to_parquet(cache / "metadata.parquet", index=False)
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    x = rng.standard_normal((N, 12, DIM)).astype(np.float32)
    x[label == 1, :, :16] += planted
    x[source == "PTB-XL", :, 16:24] += 2.0
    for kind in ("cls", "mean"):
        mm = np.memmap(fdir / f"{kind}.f32", dtype=np.float32, mode="w+", shape=x.shape)
        mm[:] = x
        mm.flush()
    from src.data.signals import records_sha256
    (fdir / "meta.json").write_text(json.dumps(
        {"n": N, "encoder_id": "anchor_good_disco", "sha256": "0" * 64, "preproc": "anchor_v1",
         "signal_records_sha256": records_sha256(meta["record"].tolist())}))
    return meta, splits


def make_config(tmp_path, **over):
    cfg = dict(
        run_name="mini", model="anchor_good_disco", objective="mse_align", beta=1.0,
        label_policy="any_positive", outer_fold=1,
        head=dict(kind="non_linear", epochs=6, base_lr=5e-3, batch_size=50),
        eval=dict(battery=True, n_bootstrap=10, ci_permutations=4, point_permutations=50,
                  interior_point_permutations=8, p3_replicates=2, p3_prevalence=0.4,
                  p4_max_train=300),
        splits=str(tmp_path / "splits.json"),
        metadata=str(tmp_path / "cache" / "metadata.parquet"),
        features_root=str(tmp_path / "cache" / "features"),
        results_root=str(tmp_path / "runs"), registry_path=str(tmp_path / "registry.jsonl"),
        provisional=True,
    )
    cfg.update(over)
    p = tmp_path / "mini.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


@pytest.fixture
def world(tmp_path):
    make_world(tmp_path)
    return tmp_path


def test_end_to_end(world):
    cfg_path = make_config(world)
    s = runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    run_dir = world / "runs" / "mini_f1_s0"
    assert s["run_id"] == "mini_f1_s0" and run_dir.is_dir()
    assert (run_dir / "config.yaml").read_text() == cfg_path.read_text()
    rj = json.loads((run_dir / "run.json").read_text())
    assert rj["config_sha"] == s["config_sha"] and len(rj["config_sha"]) == 64
    assert rj["records_check"]["checked"] is True
    assert rj["records_check"]["metadata_records_sha256"] == rj["records_check"]["features_records_sha256"]
    assert rj["n_val"] == 0 and rj["n_train"] + rj["n_test"] < N   # NaN row + unassigned dropped

    preds = pd.read_parquet(run_dir / "preds_outer_fold_all.parquet")
    assert list(preds.columns[:5]) == ["record", "patient_key", "source", "label", "score"]
    assert len(preds) == rj["n_test"]
    assert (run_dir / "preds_P3_hard_negatives_r0.parquet").exists()

    rows = list(R.read(world / "registry.jsonl"))
    assert rows and all(r["provisional"] for r in rows)
    eval_sets = {r["eval_set"] for r in rows}
    assert {"outer_fold_all", "cohort_code15", "P2_near_normal", "P2_gap", "P3_hard_negatives",
            "P3_easy_negatives", "P3_gap", "P4_probe_source", "P5_worst_group"} <= eval_sets
    assert not any(r["eval_set"].endswith("_r0") for r in rows)
    fold = [r for r in rows if r["eval_set"] == "outer_fold_all"]
    assert {r["metric"] for r in fold} == {"tpr_at_5", "auroc", "auprc"}
    tpr = {r["eval_set"]: r for r in rows if r["metric"] == "tpr_at_5"}
    assert "point permutations=50" in tpr["outer_fold_all"]["notes"]
    assert "point permutations=8" in tpr["P2_near_normal"]["notes"]
    assert "point permutations=8" in tpr["P5_worst_group"]["notes"]
    assert all(r["ci_low"] <= r["value"] <= r["ci_high"] for r in rows if "ci_low" in r)
    assert all(r["split"] == "outer_fold_1" and r["beta"] == 1.0 for r in rows)
    auroc = next(r for r in fold if r["metric"] == "auroc")["value"]
    assert auroc > 0.9   # the planted signal is learnt from cached features

    # The reporting fold is exactly outer_fold == 1 of the labelled records.
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    splits = json.loads((world / "splits.json").read_text())
    expect = meta[meta.patient_key.map(splits["outer"]).eq(1) & meta.label_any_positive.notna()]
    assert set(preds.record) == set(expect.record)


def test_rerun_refused_unless_forced(world):
    cfg_path = make_config(world, eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
    runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    n_rows = len(list(R.read(world / "registry.jsonl")))
    with pytest.raises(runmod.ExistingRunError, match="mini_f1_s0"):
        runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    assert len(list(R.read(world / "registry.jsonl"))) == n_rows          # nothing appended
    # a dry run of an existing id is still allowed
    assert runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False, dry_run=True)["dry_run"]
    # run.json alone (no registry rows) also counts as existing
    reg = world / "registry.jsonl"
    reg.rename(world / "registry.bak")
    with pytest.raises(runmod.ExistingRunError):
        runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    (world / "registry.bak").rename(reg)
    first = min(r["timestamp"] for r in R.read(reg))
    s = runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False, force=True)
    rows = list(R.read(reg))
    assert len(rows) == 2 * n_rows and s["supersedes"] == first
    new = rows[n_rows:]
    assert all(r["notes"].startswith(f"supersedes mini_f1_s0 registered {first}") for r in new)
    assert not any("supersedes" in r.get("notes", "") for r in rows[:n_rows])


def test_row_order_hash_mismatch_refuses_to_train(world):
    fmeta = world / "cache" / "features" / "anchor_good_disco" / "meta.json"
    m = json.loads(fmeta.read_text())
    m["signal_records_sha256"] = "f" * 64
    fmeta.write_text(json.dumps(m))
    cfg_path = make_config(world, eval=dict(battery=False, n_bootstrap=5))
    with pytest.raises(ValueError, match="row-order contract"):
        runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    assert not (world / "registry.jsonl").exists()
    del m["signal_records_sha256"]                      # cache predating the hash: skipped, recorded
    fmeta.write_text(json.dumps(m))
    s = runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False, dry_run=True)
    assert s["records_check"]["checked"] is False


def test_leakage_guard_trips(world):
    cfg_path = make_config(world, train_folds=[0, 1, 2])   # contains the reporting fold 1
    with pytest.raises(runmod.LeakageError, match="reporting fold 1"):
        runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    assert not (world / "registry.jsonl").exists()


def test_selection_holds_out_inner_fold(world):
    cfg_path = make_config(world, head=dict(epochs=2, batch_size=50, select_metric="tpr_at_5",
                                            val_permutations=4),
                           eval=dict(battery=False, n_bootstrap=5))
    s = runmod.run(cfg_path, seed=2, outer_fold=0, verbose=False)
    assert s["n_val"] > 0 and s["head_log"]["best_epoch"] is not None
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    splits = json.loads((world / "splits.json").read_text())
    inner = meta.patient_key.map(splits["inner"])
    outer = meta.patient_key.map(splits["outer"])
    assert s["n_val"] == int(((inner == 2 % 4) & (outer != 0) & meta.label_any_positive.notna()).sum())


def test_dry_run_and_cli(world, capsys):
    cfg_path = make_config(world)
    rc = runmod.main(["--config", str(cfg_path), "--seed", "0", "--outer-fold", "3", "--dry-run", "--force"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and out["run_id"] == "mini_f3_s0"
    assert not (world / "runs").exists() and not (world / "registry.jsonl").exists()


def test_config_validation(world):
    bad = make_config(world, label_policy="whatever")
    with pytest.raises(ValueError, match="label_policy"):
        runmod.load_config(bad)
    cfg, text, sha = runmod.load_config(make_config(world))
    assert sha == __import__("hashlib").sha256(text.encode()).hexdigest()
    assert cfg["feature_kind"] == "cls"


def test_shipped_anchor_config_parses():
    cfg, _, _ = runmod.load_config(runmod.REPO_ROOT / "configs" / "anchor_rebaseline.yaml")
    assert cfg["model"] == "anchor_good_disco" and cfg["beta"] == 1.0
    assert cfg["head"]["epochs"] == 1 and cfg["head"]["select_metric"] is None
    assert cfg["label_policy"] == "any_positive" and cfg["eval"]["battery"] is True
    from src.train.head import HeadConfig
    assert HeadConfig.from_dict(cfg["head"]).peak_lr == pytest.approx(1e-3 * 100 / 256)


def test_inner_eval_fold_scores_the_pool_inner_fold_and_never_reads_fold_k(world):
    """S4 own-encoder pilot (D-048): inner fold j of fold k's pool is the scored
    fold; fold k itself is neither trained on nor scored."""
    cfg_path = make_config(world, run_name="mini_inner2", inner_eval_fold=2,
                           eval=dict(battery=True, n_bootstrap=5, ci_permutations=4, point_permutations=20,
                                     interior_point_permutations=8, p3_replicates=2, p3_prevalence=0.4,
                                     p4_max_train=300))
    s = runmod.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    assert s["inner_eval_fold"] == 2
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    splits = json.loads((world / "splits.json").read_text())
    outer = meta.patient_key.map(splits["outer"])
    inner = meta.patient_key.map(splits["inner"])
    lab = meta.label_any_positive.notna()
    preds = pd.read_parquet(world / "runs" / "mini_inner2_f1_s0" / "preds_outer_fold_all.parquet")
    expect = meta[(outer != 1) & (inner == 2) & lab]
    assert set(preds.record) == set(expect.record)
    train = pd.read_parquet(world / "runs" / "mini_inner2_f1_s0" / "preds_train_pool_f1.parquet")
    assert set(train.record) == set(meta[(outer != 1) & (inner != 2) & lab].record)
    assert not set(train.record) & set(meta[outer == 1].record)
    rows = list(R.read(world / "registry.jsonl"))
    assert rows and {r["split"] for r in rows} == {"outer_fold_1_inner2"}
    with pytest.raises(ValueError, match="inner_eval_fold"):
        runmod.run(make_config(world, inner_eval_fold=2, train_folds=[0, 2, 3]), seed=0, outer_fold=1,
                   verbose=False)


def test_inner_eval_fold_with_selection_on_another_inner_fold(world):
    """S4C wave C, W1 (D-089): with inner_eval_fold j, head.select_metric selects on inner fold seed % 4 of the
    pool, which must differ from j; the selection rows are held out of training and the scored rows are never
    a selection fold. Seed 2 with j = 2 is refused."""
    head = dict(epochs=2, batch_size=50, select_metric="tpr_at_5", val_permutations=4)
    with pytest.raises(ValueError, match="selection fold"):
        runmod.run(make_config(world, run_name="mini_sel_bad", inner_eval_fold=2, head=head,
                               eval=dict(battery=False, n_bootstrap=5)), seed=2, outer_fold=1, verbose=False)
    cfg_path = make_config(world, run_name="mini_sel", inner_eval_fold=2, head=head,
                           eval=dict(battery=False, n_bootstrap=5))
    s = runmod.run(cfg_path, seed=1, outer_fold=1, verbose=False)
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    splits = json.loads((world / "splits.json").read_text())
    outer = meta.patient_key.map(splits["outer"])
    inner = meta.patient_key.map(splits["inner"])
    lab = meta.label_any_positive.notna()
    assert s["n_val"] == int(((outer != 1) & (inner == 1) & lab).sum()) > 0
    assert s["head_log"]["best_epoch"] is not None
    preds = pd.read_parquet(world / "runs" / "mini_sel_f1_s1" / "preds_outer_fold_all.parquet")
    assert set(preds.record) == set(meta[(outer != 1) & (inner == 2) & lab].record)
    train = pd.read_parquet(world / "runs" / "mini_sel_f1_s1" / "preds_train_pool_f1.parquet")
    assert set(train.record) == set(meta[(outer != 1) & ~inner.isin([1, 2]) & lab].record)
    # plan_rows' own guard, on the relabelled world
    w = runmod.inner_eval_world(runmod.load_world(runmod.load_config(cfg_path)[0]), 1, 2)
    w["label"] = 1.0
    cfg = runmod.load_config(cfg_path)[0]
    with pytest.raises(ValueError, match="inner eval fold"):
        runmod.plan_rows(w, cfg, 1, 2)
