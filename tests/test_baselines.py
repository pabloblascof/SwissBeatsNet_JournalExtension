"""Stage 3 baselines end to end on the synthetic mini-world of ``tests/test_run.py``.

Random and demographics run into a tmp registry; the classical GBM runs on a
synthetic feature cache; the classical feature extractor is exercised on 20
real SaMi-Trop records through a tiny signal cache built in ``tmp_path``.
Nothing under ``data/cache``, ``configs/splits`` or ``results/`` is written.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import run as runmod
from src.baselines import features_classical as F
from src.baselines import run_baseline as B
from src.eval import registry as R
try:  # tests/ is not a package; pytest puts it on sys.path (prepend import mode)
    from test_run import N, make_world
except ImportError:  # pragma: no cover - other import modes
    import importlib.util
    _spec = importlib.util.spec_from_file_location("test_run", Path(__file__).with_name("test_run.py"))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    N, make_world = _mod.N, _mod.make_world

REPO = Path(__file__).resolve().parents[1]
SMALL_EVAL = dict(battery=True, n_bootstrap=10, ci_permutations=4, point_permutations=50,
                  interior_point_permutations=8, p3_replicates=2, p3_prevalence=0.4, p4_max_train=300)


def make_config(tmp_path, name, **over):
    objective = "none" if name == "random" else "supervised"
    cfg = dict(
        run_name=f"bl_{name}", model=f"baseline_{name}", objective=objective, beta=None,
        task=None, label_policy="any_positive", outer_fold=1,
        baseline=dict(name=name),
        eval=dict(SMALL_EVAL),
        splits=str(tmp_path / "splits.json"),
        metadata=str(tmp_path / "cache" / "metadata.parquet"),
        features_root=str(tmp_path / "cache" / "features"),
        results_root=str(tmp_path / "runs"), registry_path=str(tmp_path / "registry.jsonl"),
        provisional=True,
    )
    cfg.pop("task")
    for k, v in over.items():
        if k == "baseline":
            cfg["baseline"].update(v)
        else:
            cfg[k] = v
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


@pytest.fixture
def world(tmp_path):
    make_world(tmp_path)
    return tmp_path


def _rows(world):
    return list(R.read(world / "registry.jsonl"))


# ---------------------------------------------------------------------------
# S3.1 random
# ---------------------------------------------------------------------------


def test_random_end_to_end(world):
    cfg_path = make_config(world, "random", baseline=dict(n_draws=40))
    s = B.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    run_dir = world / "runs" / "bl_random_f1_s0"
    assert s["run_id"] == "bl_random_f1_s0" and (run_dir / "model.json").is_file()
    assert (run_dir / "config.yaml").read_text() == cfg_path.read_text()
    assert json.loads((run_dir / "run.json").read_text())["fit_log"] == {"n_draws": 40}
    preds = pd.read_parquet(run_dir / "preds_outer_fold_all.parquet")
    assert list(preds.columns[:5]) == ["record", "patient_key", "source", "label", "score"]
    assert len(preds) == s["n_test"] and preds["score"].between(0, 1).all()
    # draw 0 is reproducible from the documented seeding
    np.testing.assert_allclose(preds["score"].to_numpy(), B.random_draw(len(preds), 0, 40, 0), atol=1e-6)

    rows = _rows(world)
    assert rows and all(r["model"] == "baseline_random" and r["objective"] == "none" for r in rows)
    assert all("beta" not in r for r in rows)
    assert all("task=S3.1 policy=any_positive" in r["notes"] for r in rows)
    assert all(r["ci_low"] <= r["value"] <= r["ci_high"] for r in rows)
    eval_sets = {r["eval_set"] for r in rows}
    assert {"outer_fold_all", "cohort_code15", "P2_near_normal", "P3_hard_negatives", "P5_worst_group"} <= eval_sets
    assert not any(e.startswith("P4_") for e in eval_sets)   # no representation to probe
    mc = {(r["eval_set"], r["metric"]): r for r in rows if "monte_carlo" in r["notes"]}
    assert {("outer_fold_all", "tpr_at_5"), ("outer_fold_all", "auroc"), ("cohort_code15", "auroc")} <= set(mc)
    assert "n_draws=40" in mc[("outer_fold_all", "tpr_at_5")]["notes"]
    # the Monte-Carlo expectation of a random ranker: TPR@5% ~ 0.05, AUROC ~ 0.5
    assert 0.0 <= mc[("outer_fold_all", "tpr_at_5")]["value"] <= 0.15
    assert abs(mc[("outer_fold_all", "auroc")]["value"] - 0.5) < 0.1
    assert mc[("outer_fold_all", "auroc")]["ci_high"] - mc[("outer_fold_all", "auroc")]["ci_low"] > 0
    # exactly one row per (eval_set, metric): the frames are not registered twice
    keys = [(r["eval_set"], r["metric"]) for r in rows]
    assert len(keys) == len(set(keys))


def test_random_expectation_is_capacity_not_prevalence():
    """TPR@5% of uniform scores is ~0.05 at 2% and at 40% prevalence alike."""
    rng = np.random.default_rng(0)
    for prevalence in (0.02, 0.4):
        y = (rng.random(20000) < prevalence).astype(float)
        vals = [B.monte_carlo(pd.DataFrame({"record": [str(i) for i in range(len(y))], "patient_key": "p",
                                            "source": "CODE-15%", "label": y, "score": 0.0}),
                              seed=s, n_draws=5, ci_permutations=4)["outer_fold_all"][0].value for s in range(2)]
        assert abs(np.mean(vals) - 0.05) < 0.03, (prevalence, vals)


# ---------------------------------------------------------------------------
# S3.2 demographics
# ---------------------------------------------------------------------------


def _plant_age(world, shift=25.0):
    p = world / "cache" / "metadata.parquet"
    meta = pd.read_parquet(p)
    meta.loc[meta.chagas_raw == 1, "age"] += shift
    meta.to_parquet(p, index=False)


def test_demographics_end_to_end(world):
    _plant_age(world)
    cfg_path = make_config(world, "demographics")
    s = B.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    run_dir = world / "runs" / "bl_demographics_f1_s0"
    assert s["n_features"] == 3 and s["feature_names"] == ["age", "age_sq", "sex_male"]
    assert s["n_val"] == 0 and (run_dir / "model.pkl").is_file()
    assert (run_dir / "preds_train_pool_f1.parquet").is_file()
    rj = json.loads((run_dir / "run.json").read_text())
    assert set(rj["fit_log"]["coef"]) == {"age", "age_sq", "sex_male"}
    import joblib
    model = joblib.load(run_dir / "model.pkl")
    assert model["kind"] == "logreg" and model["names"] == s["feature_names"]

    rows = _rows(world)
    assert all(r["model"] == "baseline_demographics" and r["objective"] == "supervised" for r in rows)
    assert all("task=S3.2 policy=any_positive" in r["notes"] for r in rows)
    eval_sets = {r["eval_set"] for r in rows}
    assert {"outer_fold_all", "P2_near_normal", "P3_hard_negatives", "P4_probe_source", "P5_worst_group"} <= eval_sets
    fold = {r["metric"]: r for r in rows if r["eval_set"] == "outer_fold_all"}
    assert set(fold) == {"tpr_at_5", "auroc", "auprc"}
    assert fold["auroc"]["value"] > 0.75          # the planted age signal is learnt
    assert "point permutations=50" in fold["tpr_at_5"]["notes"]
    # the reporting fold is exactly outer_fold == 1 of the labelled records
    preds = pd.read_parquet(run_dir / "preds_outer_fold_all.parquet")
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    splits = json.loads((world / "splits.json").read_text())
    expect = meta[meta.patient_key.map(splits["outer"]).eq(1) & meta.label_any_positive.notna()]
    assert set(preds.record) == set(expect.record)


def test_demographics_plus_labels_matrix_and_run(world):
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    X, names = B.demographics_matrix(meta, with_labels=True)
    assert names[:3] == ["age", "age_sq", "sex_male"] and names[3:9] == list(B.SIX)
    assert names[9:] == ["six_missing_code15", "six_missing_ptbxl", "six_missing_samitrop"]
    assert X.shape == (N, 12) and np.isfinite(X).all()          # NaN labels -> 0
    np.testing.assert_array_equal(X[:, names.index("six_missing_samitrop")], (meta.source == "SaMi-Trop").astype(float))
    assert X[:, names.index("six_missing_code15")].sum() == 0
    X2, names2 = B.demographics_matrix(meta, with_labels=True, six_missing_indicator="none")
    assert X2.shape == (N, 9) and names2 == names[:9]

    cfg_path = make_config(world, "demographics_plus_labels", eval=dict(battery=False, n_bootstrap=5,
                                                                        point_permutations=20))
    s = B.run(cfg_path, seed=1, outer_fold=2, verbose=False)
    assert s["n_features"] == 12
    rows = _rows(world)
    assert all(r["model"] == "baseline_demographics_plus_labels" for r in rows)
    assert all("task=S3.2 policy=any_positive" in r["notes"] for r in rows)
    assert {r["eval_set"] for r in rows} >= {"outer_fold_all", "cohort_code15"}


# ---------------------------------------------------------------------------
# S3.3 classical GBM on a synthetic feature cache
# ---------------------------------------------------------------------------


def make_classical_cache(world, d=8, planted=3.0, seed=0):
    from src.data.signals import records_sha256
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((len(meta), d)).astype(np.float32)
    X[meta.chagas_raw.to_numpy() == 1, :2] += planted
    X[rng.random(X.shape) < 0.05] = np.nan            # sprinkle NaN: the model is NaN-native
    failed = [7]
    X[failed] = np.nan
    out = world / "cache" / "features" / "classical"
    out.mkdir(parents=True)
    mm = np.memmap(out / "feats.f32", dtype=np.float32, mode="w+", shape=X.shape)
    mm[:] = X
    mm.flush()
    names = [f"f{i}" for i in range(d)]
    (out / "names.json").write_text(json.dumps(names))
    done = np.ones(len(meta), dtype=np.uint8)
    done[failed] = 2
    done.tofile(out / "rows.done")
    (out / "meta.json").write_text(json.dumps({
        "version": F.VERSION, "n": len(meta), "d": d, "names": names, "fs": 250,
        "signal_records_sha256": records_sha256(meta["record"].tolist()),
        "failed_rows": failed, "n_failed": 1, "complete": True}))
    return out


def test_classical_gbm_end_to_end(world):
    make_classical_cache(world)
    cfg_path = make_config(world, "classical_gbm", baseline=dict(max_iter=40, eval_every=5, val_permutations=4))
    s = B.run(cfg_path, seed=2, outer_fold=0, verbose=False)
    run_dir = world / "runs" / "bl_classical_gbm_f0_s2"
    assert s["n_features"] == 8 and s["n_invalid_rows"] == 1
    assert s["records_check"]["checked"] is True
    assert s["n_val"] > 0
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    splits = json.loads((world / "splits.json").read_text())
    inner = meta.patient_key.map(splits["inner"])
    outer = meta.patient_key.map(splits["outer"])
    expect_val = ((inner == 2 % 4) & (outer != 0) & (outer >= 0) & meta.label_any_positive.notna())
    expect_val.iloc[7] = False                              # the failed feature row is dropped
    assert s["n_val"] == int(expect_val.sum())
    log = s["fit_log"]
    assert log["n_iter_fitted"] == 40 and 1 <= log["best_iter"] <= 40 and len(log["curve"]) == 8
    assert log["select_metric"] == "worst_group"          # rule 6: the default is worst-case selection
    assert log["select_metric_effective"] in ("worst_group", "tpr_at_5") and "val_eligibility" in log
    if log["select_metric_effective"] == "worst_group":
        assert log["best_val_detail"]["worst_group"] is not None and log["best_val_detail"]["n_groups"] >= 1
    else:
        assert log["fallback_reason"].startswith("no eligible P5 stratum")
    assert all(np.isfinite(v) for _, v in log["curve"])
    import joblib
    model = joblib.load(run_dir / "model.pkl")
    assert model["kind"] == "hgb" and model["best_iter"] == log["best_iter"] and model["names"] == s["feature_names"]

    rows = _rows(world)
    assert all(r["model"] == "baseline_classical_gbm" and r["objective"] == "supervised" for r in rows)
    assert all("task=S3.3 policy=any_positive" in r["notes"] for r in rows)
    fold = {r["metric"]: r for r in rows if r["eval_set"] == "outer_fold_all"}
    assert fold["auroc"]["value"] > 0.9              # the planted signal is learnt
    # (P5 needs a group with >= 5 positives and negatives; fold 0 of the mini-world has none)
    assert {"P2_near_normal", "P3_hard_negatives", "P4_probe_source"} <= {r["eval_set"] for r in rows}
    # the reporting fold is never thinned: a failed feature row is scored (NaN-native), not dropped
    preds = pd.read_parquet(run_dir / "preds_outer_fold_all.parquet")
    outer = meta.patient_key.map(splits["outer"])
    expect_test = meta[(outer == 0) & meta.label_any_positive.notna()]
    assert set(preds.record) == set(expect_test.record) and len(preds) == s["n_test"]
    assert s["n_test_invalid_rows"] == int(expect_test.index.isin([7]).sum())
    assert np.isfinite(preds["score"]).all()
    # staged scoring at best_iter equals the full model when best_iter == n_iter
    Xs = np.zeros((3, 8), dtype=np.float32)
    model["best_iter"] = 40
    np.testing.assert_allclose(B.score_gbm(model, Xs), model["clf"].decision_function(Xs), rtol=1e-5)


def test_classical_gbm_without_early_stopping(world):
    make_classical_cache(world)
    cfg_path = make_config(world, "classical_gbm", baseline=dict(max_iter=10, early_stopping=False),
                           eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
    s = B.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    assert s["n_val"] == 0 and s["fit_log"]["best_iter"] == 10 and s["fit_log"]["curve"] == []


def test_classical_gbm_select_metrics(world):
    """Every select_metric runs; worst_group scores the P5 strata with the same rule as src/train/head.py."""
    make_classical_cache(world)
    for metric in ("tpr_at_5", "auroc"):
        cfg_path = make_config(world, "classical_gbm", run_name=f"gbm_{metric}",
                               baseline=dict(max_iter=10, eval_every=5, select_metric=metric, val_permutations=4),
                               eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
        s = B.run(cfg_path, seed=0, outer_fold=1, verbose=False)
        assert s["fit_log"]["select_metric_effective"] == metric and len(s["fit_log"]["curve"]) == 2
    with pytest.raises(ValueError, match="select_metric"):
        B.load_config(make_config(world, "classical_gbm", baseline=dict(select_metric="f1")))
    # worst_group end to end: lowered floors make strata of the mini-world eligible
    cfg_path = make_config(world, "classical_gbm", run_name="gbm_wg",
                           baseline=dict(max_iter=10, eval_every=5, val_permutations=4,
                                         min_positives_per_group=1, min_negatives_per_group=1),
                           eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
    s = B.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    log = s["fit_log"]
    assert log["select_metric_effective"] == "worst_group" and log["val_eligibility"]["n_eligible"] >= 1
    assert log["best_val_detail"]["worst_group"] is not None and "fallback_reason" not in log
    rj = json.loads((world / "runs" / "gbm_wg_f1_s0" / "run.json").read_text())
    assert rj["fit_log"]["best_val_detail"]["worst_group"] == log["best_val_detail"]["worst_group"]
    # the worst-group rule on a hand-built validation set, against the metric module directly
    from src.compass.p5_worst_group import eligible_mask
    from src.eval import metrics as M
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(float)
    s_ = y + rng.standard_normal(400)
    groups = np.where(np.arange(400) < 200, "a|1|F", "b|2|M")
    groups[:8] = "tiny|0|F"                      # too few positives/negatives -> excluded
    b = dict(B.BASELINE_DEFAULTS, val_permutations=4)
    v, detail = B._val_metric("worst_group", b, y, s_, groups)
    keep, _ = eligible_mask(y, groups, min_positives=5, min_negatives=5)
    want, name, per = M.worst_group(y[keep], s_[keep], groups[keep],
                                    metric=lambda yy, ss: M.challenge_score(yy, ss, num_permutations=4))
    assert v == want and detail["worst_group"] == str(name) and detail["n_groups"] == 2 == len(per)
    assert "tiny|0|F" not in per
    v_nan, d = B._val_metric("worst_group", b, y[:8], s_[:8], groups[:8])
    assert np.isnan(v_nan) and d["n_groups"] == 0
    with pytest.raises(ValueError, match="val_groups"):
        B.fit_gbm(np.zeros((20, 2)), np.r_[np.ones(10), np.zeros(10)].astype(int), b, 0,
                  val=(np.zeros((20, 2)), np.r_[np.ones(10), np.zeros(10)].astype(int)))


def test_impute_median_replaces_inf_and_nan():
    X = np.array([[1.0, np.inf], [3.0, 2.0], [np.nan, -np.inf], [5.0, 4.0]], dtype=np.float32)
    out, med = B.impute_median(X, np.arange(4))
    assert np.isfinite(out).all()
    np.testing.assert_allclose(med, [3.0, 3.0])
    np.testing.assert_allclose(out[:, 1], [3.0, 2.0, 3.0, 4.0])
    all_bad = np.full((3, 1), np.inf, dtype=np.float32)
    out2, med2 = B.impute_median(all_bad, np.arange(3))
    assert (out2 == 0).all() and med2[0] == 0


def test_random_draw_is_float64_and_tie_free():
    d = B.random_draw(100_000, 0, 3, 1)
    assert d.dtype == np.float64 and len(np.unique(d)) == len(d)


def test_classical_cache_row_order_mismatch_refuses(world):
    out = make_classical_cache(world)
    m = json.loads((out / "meta.json").read_text())
    m["signal_records_sha256"] = "f" * 64
    (out / "meta.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="row-order contract"):
        B.run(make_config(world, "classical_gbm"), seed=0, outer_fold=1, verbose=False)
    assert not (world / "registry.jsonl").exists()


# ---------------------------------------------------------------------------
# Guards, CLI, configs
# ---------------------------------------------------------------------------


def test_leakage_guard_trips(world):
    cfg_path = make_config(world, "demographics", train_folds=[0, 1, 2])   # contains reporting fold 1
    with pytest.raises(runmod.LeakageError, match="reporting fold 1"):
        B.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    assert not (world / "registry.jsonl").exists() and not (world / "runs").exists()
    make_classical_cache(world)
    with pytest.raises(runmod.LeakageError):
        B.run(make_config(world, "classical_gbm", train_folds=[0, 1]), seed=0, outer_fold=0, verbose=False)


def test_rerun_refused_unless_forced(world):
    cfg_path = make_config(world, "random", baseline=dict(n_draws=5), eval=dict(battery=False, n_bootstrap=5))
    B.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    n = len(_rows(world))
    with pytest.raises(runmod.ExistingRunError, match="bl_random_f1_s0"):
        B.run(cfg_path, seed=0, outer_fold=1, verbose=False)
    assert len(_rows(world)) == n
    s = B.run(cfg_path, seed=0, outer_fold=1, verbose=False, force=True)
    rows = _rows(world)
    assert len(rows) == 2 * n and s["supersedes"] is not None
    assert all(r["notes"].startswith("supersedes bl_random_f1_s0") for r in rows[n:])
    assert all("task=S3.1 policy=any_positive" in r["notes"] for r in rows)


def test_dry_run_and_cli(world, capsys):
    cfg_path = make_config(world, "demographics")
    rc = B.main(["--config", str(cfg_path), "--seed", "0", "--outer-fold", "3", "--dry-run", "--device", "cuda:0"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and out["run_id"] == "bl_demographics_f3_s0" and out["n_features"] == 3
    assert not (world / "runs").exists() and not (world / "registry.jsonl").exists()


def test_config_validation(world):
    with pytest.raises(ValueError, match="head"):
        B.load_config(make_config(world, "demographics", head=dict(select_metric="tpr_at_5")))
    with pytest.raises(ValueError, match="model must be"):
        B.load_config(make_config(world, "random", model="baseline_other"))
    with pytest.raises(ValueError, match="objective must be"):
        B.load_config(make_config(world, "random", objective="supervised"))
    with pytest.raises(ValueError, match="baseline.name"):
        B.load_config(make_config(world, "random", baseline=dict(name="nope")))
    cfg, _, _ = B.load_config(make_config(world, "classical_gbm"))
    assert cfg["task"] == "S3.3" and cfg["baseline"]["n_draws"] == 200 and cfg["beta"] is None
    assert cfg["baseline"]["select_metric"] == "worst_group" and cfg["head"] == {}


def test_shipped_configs_match_anchor_eval_block():
    anchor, _, _ = runmod.load_config(REPO / "configs" / "anchor_rebaseline.yaml")
    for name, task, objective in (("random", "S3.1", "none"), ("demographics", "S3.2", "supervised"),
                                  ("demographics_plus_labels", "S3.2", "supervised"),
                                  ("classical_gbm", "S3.3", "supervised")):
        cfg, _, _ = B.load_config(REPO / "configs" / "baselines" / f"{name}.yaml")
        assert cfg["model"] == f"baseline_{name}" and cfg["objective"] == objective and cfg["task"] == task
        assert cfg["label_policy"] == "any_positive" and cfg["beta"] is None
        assert cfg["eval"] == anchor["eval"]
        assert cfg["registry_path"] is None and cfg["results_root"] == "results/runs"
        assert not cfg.get("head")
    gbm, _, _ = B.load_config(REPO / "configs" / "baselines" / "classical_gbm.yaml")
    assert gbm["baseline"]["select_metric"] == "worst_group"     # rule 6


# ---------------------------------------------------------------------------
# Classical features
# ---------------------------------------------------------------------------


def _synthetic_row(fs=250, duration=7.3, hr=70, seed=0):
    import neurokit2 as nk
    ecg = nk.ecg_simulate(duration=duration, sampling_rate=fs, heart_rate=hr, random_state=seed,
                          length=int(round(duration * fs)))
    ecg = (ecg - ecg.mean()) / ecg.std()
    rng = np.random.default_rng(seed)
    x = np.stack([ecg * g + 0.05 * rng.standard_normal(len(ecg)) for g in rng.uniform(0.5, 1.5, 12)], axis=1)
    pad = F.SEQ_LEN - len(ecg)
    return np.pad(x, ((pad // 2, pad - pad // 2), (0, 0))).astype(np.float32)


def test_extract_synthetic():
    x = _synthetic_row()
    names = F.feature_names()
    v = F.extract(x)
    assert v.shape == (len(names),) == (96,) and v.dtype == np.float32
    f = dict(zip(names, v))
    assert np.isfinite(v).all()
    assert abs(f["hr_mean"] - 70) < 8 and f["beats_per_s"] > 0.8
    assert 40 < f["qrs_width_dwt_ms"] < 250 and f["qt_dwt_ms"] > f["qrs_width_dwt_ms"]
    for lead in F.LEAD_NAMES:
        assert abs(sum(f[f"{lead}_bp_{b}"] for b in ("0.5_4", "4_15", "15_40")) - 1.0) < 0.05
        assert 0.3 < f[f"{lead}_rms"] < 2.0
    assert len(F.feature_names(delineate=False)) == 92 and F.extract(x, delineate=False).shape == (92,)
    assert F.trim_padding(x).shape[0] == 1825
    with pytest.raises(ValueError):
        F.trim_padding(np.zeros((F.SEQ_LEN, 12), dtype=np.float32))
    with pytest.raises(ValueError):
        F.extract(np.full((F.SEQ_LEN, 12), np.nan, dtype=np.float32))


def test_extract_zeroed_lead_is_finite_or_nan():
    """An all-zero lead has zero Welch power: log_power/band fractions are NaN, never -inf."""
    x = _synthetic_row()
    x[:, 6] = 0.0                                     # V1 flat, as ~0.3% of CODE-15% rows
    v = F.extract(x)
    names = F.feature_names()
    assert not np.isinf(v).any() and (np.isfinite(v) | np.isnan(v)).all()
    f = dict(zip(names, v))
    assert np.isnan(f["V1_log_power"]) and np.isnan(f["V1_bp_0.5_4"]) and f["V1_rms"] == 0
    assert np.isfinite(f["II_log_power"]) and np.isfinite(f["hr_mean"])
    assert len([n for n in names if n.startswith("V1_") and np.isnan(f[n])]) <= 6
    # the rhythm block reuses the cleaned lead II: interval_features takes the cleaned signal
    rhythm, peaks, cleaned = F.rhythm_features(x[:, 1][x[:, 1] != 0])
    assert cleaned.shape == (int((x[:, 1] != 0).sum()),) and peaks is not None
    assert F.interval_features(cleaned, peaks).shape == (4,)
    assert F.interval_features(cleaned, None).shape == (4,) and np.isnan(F.interval_features(cleaned, None)).all()


def test_classical_gbm_with_zeroed_lead_row_reaches_p4(world):
    """A -inf-free feature row with NaN columns goes through the P4 probe (StandardScaler rejects inf)."""
    out = make_classical_cache(world)
    meta = pd.read_parquet(world / "cache" / "metadata.parquet")
    mm = np.memmap(out / "feats.f32", dtype=np.float32, mode="r+", shape=(len(meta), 8))
    mm[3, :] = np.nan                                  # a fully NaN column set on a valid row
    mm[5, 2] = np.nan
    mm.flush()
    cfg_path = make_config(world, "classical_gbm", baseline=dict(max_iter=10, eval_every=5, val_permutations=4))
    s = B.run(cfg_path, seed=1, outer_fold=1, verbose=False)
    rows = _rows(world)
    assert "P4_probe_source" in {r["eval_set"] for r in rows} and s["n_registry_rows"] > 0


@pytest.mark.skipif(not (REPO / "data" / "wfdb" / "samitrop").is_dir(), reason="SaMi-Trop WFDB not present")
def test_features_classical_on_samitrop(tmp_path, monkeypatch):
    """20 real records -> tiny signal cache -> classical cache; finite features, resumable."""
    from src.data.signals import build_signal_cache
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    heas = sorted((REPO / "data" / "wfdb" / "samitrop").glob("*.hea"))[:20]
    records = [f"samitrop/{p.stem}" for p in heas]
    meta_path = tmp_path / "meta.parquet"
    pd.DataFrame({"record": records}).to_parquet(meta_path, index=False)
    sig_path = tmp_path / "signals.f32"
    sm = build_signal_cache(meta_path, REPO / "data" / "wfdb", sig_path, jobs=2, chunk_size=5, log_every=1)
    assert sm["complete"] and sm["n"] == 20

    out = tmp_path / "classical"
    m = F.build_classical_features(sig_path, out, jobs=2, chunk_size=4, log_every=1)
    assert m["complete"] and m["n"] == 20 and m["d"] == 96 and m["wavelet"] == F.WAVELET_NOTE
    assert m["wavelet"].startswith("skipped: not implemented") and m["version"] == "classical_v2"
    assert m["signal_records_sha256"] == sm["records_sha256"]
    fc = F.open_classical_features(out)
    feats, names = fc["feats"], fc["names"]
    assert feats.shape == (20, 96) and len(names) == 96 and names == F.feature_names()
    assert fc["valid"].all() and m["n_failed"] == 0
    assert np.isfinite(feats[:, :8]).all()               # rhythm block on every record
    assert np.isfinite(feats).mean() > 0.95 and not np.isinf(feats).any()
    hr = feats[:, names.index("hr_mean")]
    assert (hr > 35).all() and (hr < 180).all()
    # resume: nothing left to do, same layout
    m2 = F.build_classical_features(sig_path, out, jobs=1)
    assert m2["n_done"] == 20
    with pytest.raises(RuntimeError, match="layout"):
        F.build_classical_features(sig_path, out, jobs=1, delineate=False)
    assert F.main(["--signals", str(sig_path), "--out-dir", str(out), "--jobs", "1", "--limit", "5"]) == 0
