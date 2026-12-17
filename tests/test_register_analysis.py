"""scripts/experiments/register_analysis.py: S9 analysis rows in the registry.

Every row goes to a tmp registry (``registry_path=``); ``results/registry.jsonl``
is never touched by a test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.experiments import register_analysis as RA  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "register_analysis.py"


def meta(n=600, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    patients = rng.integers(0, n // 3, n)
    age = rng.normal(55, 15, n)
    age[::17] = np.nan
    return pd.DataFrame({
        "record": [f"code_15/{i}" for i in range(n)],
        "patient_key": [f"code15:{p}" for p in patients],
        "source": np.where(rng.random(n) < 0.8, "CODE-15%", "PTB-XL"),
        "age": age,
        "sex": np.where(rng.random(n) < 0.6, "Female", "Male"),
        "label": (rng.random(n) < 0.1).astype(int),
    })


def make(tmp_path, **kw) -> RA.Analysis:
    kw.setdefault("params", {"metadata": "data/cache/metadata.parquet", "policy": "label_any_positive"})
    return RA.Analysis("data", "demographics", script=SCRIPT, registry_path=tmp_path / "registry.jsonl",
                       n_bootstrap=kw.pop("n_bootstrap", 200), git_sha="test", **kw)


def rows(tmp_path):
    return list(R.read(tmp_path / "registry.jsonl"))


def test_identity_fields_follow_the_s9_scheme(tmp_path):
    df = meta()
    an = make(tmp_path)
    an.describe("age_mean_CODE-15%", "mean", df.age, groups=df.patient_key)
    (row,) = rows(tmp_path)
    assert row["run_id"] == "analysis_data_demographics"
    assert row["eval_set"] == "S9.data:age_mean_CODE-15%"
    assert row["metric"] == "mean"
    assert row["model"] == "dataset" and row["objective"] == "none" and "beta" not in row
    assert row["split"] == "all" and row["seed"] == 0 and row["provisional"] is False
    assert row["config_sha"] == RA.config_sha(SCRIPT, an.params) and len(row["config_sha"]) == 64
    assert row["notes"].startswith("task=S9.data source=scripts/experiments/register_analysis.py")
    assert R.is_analysis(row)
    assert row["value"] == pytest.approx(M.mean(df.age))
    assert row["ci_low"] <= row["value"] <= row["ci_high"]
    assert row["n_total"] == int(df.age.notna().sum())
    assert "missing=" in row["notes"] and "bootstrap over patients" in row["notes"]


def test_stream_prefix_and_validation():
    assert RA.normalise_stream("S9.data") == RA.normalise_stream("data") == "data"
    for bad in ("Data", "S9.", "data stream", "9x"):
        with pytest.raises(ValueError):
            RA.normalise_stream(bad)
    with pytest.raises(ValueError, match="name"):
        RA.Analysis("data", "has space", script=SCRIPT, git_sha="t")


def test_bad_keys_metrics_and_methods_are_rejected(tmp_path):
    an = make(tmp_path)
    with pytest.raises(ValueError, match="whitespace"):
        an.describe("age mean", "mean", [1.0, 2.0])
    with pytest.raises(ValueError, match="whitespace"):
        an.describe("a:b", "mean", [1.0, 2.0])
    with pytest.raises(ValueError, match="unknown metric"):
        an.scalar("x", "kolmogorov", 0.3)
    with pytest.raises(ValueError, match="descriptive"):
        an.describe("x", "auroc", [1.0, 2.0])
    with pytest.raises(ValueError, match="takes one of"):
        an.metric("x", "mean", [0, 1], [0.1, 0.2])
    assert not (tmp_path / "registry.jsonl").exists()


def test_registry_validate_accepts_rows_with_and_without_ci(tmp_path):
    df = meta()
    an = make(tmp_path)
    an.describe("n_records_CODE-15%", "count", df.record[df.source == "CODE-15%"])
    an.describe("n_pos_CODE-15%", "count", df.label[df.source == "CODE-15%"] == 1)
    an.describe("female_share", "share", df.sex == "Female", groups=df.patient_key)
    an.describe("age_q25", M.quantile_metric_name(0.25), df.age)
    an.describe("age_sd", "sd", df.age, n_bootstrap=0)
    written = rows(tmp_path)  # R.read validates every row
    assert len(written) == 5
    by = {r["eval_set"].split(":")[1]: r for r in written}
    assert "ci_low" not in by["n_records_CODE-15%"] and "ci_low" not in by["age_sd"]
    assert by["n_records_CODE-15%"]["value"] == (df.source == "CODE-15%").sum()
    assert by["n_pos_CODE-15%"]["value"] == by["n_pos_CODE-15%"]["n_pos"] == ((df.source == "CODE-15%") & (df.label == 1)).sum()
    assert by["female_share"]["n_pos"] == (df.sex == "Female").sum()
    assert by["age_q25"]["metric"] == "q25"
    assert by["age_q25"]["value"] == pytest.approx(np.nanquantile(df.age, 0.25))
    for r in written:
        R.validate(r)


def test_idempotent_on_rerun_and_new_config_appends(tmp_path):
    df = meta()
    for _ in range(2):
        an = make(tmp_path)
        an.describe("age_mean", "mean", df.age)
        an.describe("n", "count", df.record)
    assert len(rows(tmp_path)) == 2
    assert an.counts() == {"skipped": 2}
    an.describe("age_mean", "mean", df.age)  # same session, same identity
    assert len(rows(tmp_path)) == 2

    an2 = make(tmp_path, params={"metadata": "data/cache/metadata.parquet", "policy": "label_majority_pos"})
    assert an2.config_sha != an.config_sha
    an2.describe("age_mean", "mean", df.age[df.age < 80])
    assert len(rows(tmp_path)) == 3
    # read_rows / lookup see only the newest config
    newest = RA.lookup("S9.data:age_mean", "mean", registry_path=tmp_path / "registry.jsonl")
    assert newest["config_sha"] == an2.config_sha
    assert len(RA.read_rows(stream="data", registry_path=tmp_path / "registry.jsonl")) == 1 + 0 + 1
    assert len(RA.read_rows(stream="data", registry_path=tmp_path / "registry.jsonl", latest=False)) == 3


def test_seeds_and_models_are_distinct_identities(tmp_path):
    an = make(tmp_path, model="own_mc_mse_per_lead_b1_f1_s0", split="outer_fold_1")
    for seed in (0, 1, 2):
        an.scalar("source_probe_bacc", "balanced_accuracy", 0.5 + 0.01 * seed, ci=(0.45, 0.6), n_total=100,
                  seed=seed, notes="logistic probe on frozen features")
    an.scalar("source_probe_bacc", "balanced_accuracy", 0.52, ci=(0.45, 0.6), n_total=100,
              model="own_cpilot_mse_per_lead_b1_f1_s0")
    written = rows(tmp_path)
    assert len(written) == 4
    assert {r["seed"] for r in written} == {0, 1, 2}
    assert {r["model"] for r in written} == {"own_mc_mse_per_lead_b1_f1_s0", "own_cpilot_mse_per_lead_b1_f1_s0"}


def test_metric_uses_the_report_path(tmp_path):
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.2).astype(int)
    s = rng.normal(size=500) + 1.2 * y
    an = make(tmp_path)
    rec = an.metric("age_only_auroc", "auroc", y, s, n_bootstrap=100)
    (row,) = rows(tmp_path)
    assert row["value"] == pytest.approx(M.auroc(y, s))
    assert row["n_pos"] == y.sum() and row["n_total"] == 500
    assert rec["status"] == "written"
    with pytest.raises(ValueError, match="single-class"):
        an.metric("x", "auroc", np.zeros(10), np.arange(10.0))


def test_dry_run_and_non_finite_write_nothing(tmp_path):
    an = make(tmp_path, dry_run=True)
    an.describe("age_mean", "mean", [50.0, 60.0])
    an2 = make(tmp_path)
    an2.describe("empty_mean", "mean", [np.nan])
    assert not (tmp_path / "registry.jsonl").exists() or rows(tmp_path) == []
    assert an.counts() == {"dry-run": 1} and an2.counts() == {"non-finite": 1}


def test_write_json_round_trips_through_from_json(tmp_path, capsys):
    df = meta()
    an = make(tmp_path, dry_run=True)
    an.describe("age_mean", "mean", df.age, groups=df.patient_key)
    an.describe("n_records", "count", df.record)
    an.scalar("probe_bacc", "balanced_accuracy", 0.61, ci=(0.55, 0.66), n_total=200, notes="probe")
    out = an.write_json(tmp_path / "out" / "demographics.json")
    payload = json.loads(out.read_text())
    assert payload["run_id"] == "analysis_data_demographics" and len(payload["stats"]) == 3

    reg = tmp_path / "registry.jsonl"
    rc = RA.main(["--registry", str(reg), "from-json", str(out)])
    assert rc == 0
    written = list(R.read(reg))
    assert len(written) == 3
    by = {r["eval_set"]: r for r in written}
    assert by["S9.data:age_mean"]["value"] == pytest.approx(an.records[0]["value"])
    assert by["S9.data:age_mean"]["ci_low"] == pytest.approx(an.records[0]["ci_low"])
    assert by["S9.data:age_mean"]["config_sha"] == an.config_sha
    assert "bootstrap over patients" in by["S9.data:age_mean"]["notes"]
    assert RA.main(["--registry", str(reg), "from-json", str(out)]) == 0  # idempotent
    assert len(list(R.read(reg))) == 3

    tampered = json.loads(out.read_text())
    tampered["params"]["policy"] = "edited"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="config_sha"):
        RA.register_json(bad, registry_path=reg)

    assert RA.main(["--registry", str(reg), "list", "--stream", "data"]) == 0
    assert "S9.data:age_mean" in capsys.readouterr().out
    assert RA.main(["--registry", str(reg), "lookup", "S9.data:n_records", "count"]) == 0
    assert RA.main(["--registry", str(reg), "lookup", "S9.data:missing", "count"]) == 1


def test_paper_ready_exemption_is_opt_in_and_named(tmp_path):
    df = meta()
    an = make(tmp_path)
    an.describe("age_mean", "mean", df.age)
    an.describe("n", "count", df.record)
    an.describe("age_sd_noci", "sd", df.age, n_bootstrap=0)
    model_an = make(tmp_path, model="own_mc_mse_per_lead_b1_f1_s0", split="outer_fold_1")
    model_an.scalar("probe", "balanced_accuracy", 0.6, ci=(0.5, 0.7), n_total=50)
    prov = RA.Analysis("data", "exploratory", script=SCRIPT, registry_path=tmp_path / "registry.jsonl",
                       provisional=True, git_sha="t", n_bootstrap=50)
    prov.describe("age_median", "median", df.age)
    all_rows = rows(tmp_path)

    assert R.paper_ready(all_rows) == {}  # unchanged default: one seed never qualifies
    ready = R.paper_ready(all_rows, include_analysis=True)
    sets = {k[4] for k in ready}
    assert sets == {"S9.data:age_mean", "S9.data:n"}  # no-CI sd, provisional and model rows stay out


def test_paper_ready_returns_only_the_newest_config(tmp_path):
    df = meta()
    make(tmp_path).describe("age_mean", "mean", df.age)
    make(tmp_path, params={"v": 2}).describe("age_mean", "mean", df.age + 1)
    all_rows = rows(tmp_path)
    assert len(all_rows) == 2
    (group,) = R.paper_ready(all_rows, include_analysis=True).values()
    assert len(group) == 1 and group[0]["value"] == pytest.approx(M.mean(df.age) + 1)


def test_non_analysis_rows_are_not_exempt():
    base = dict(run_id="x", git_sha="g", config_sha="c", seed=0, model="dataset", objective="none",
                split="all", eval_set="S9.data:n", metric="count", value=3.0, provisional=False,
                timestamp=R.utc_now())
    assert R.paper_ready([dict(base, notes="task=S1.8 source=x")], include_analysis=True) == {}
    assert R.paper_ready([dict(base, notes="task=S9.data source=x")], include_analysis=True) != {}
    assert not R.is_analysis(dict(base, notes="task=S9.Data source=x"))
    assert not R.is_analysis(dict(base, notes="xtask=S9.data"))


def test_concurrent_writers_keep_lines_whole(tmp_path):
    """Four processes register 50 statistics each into one registry; every line
    must parse and validate, and nothing may be lost or duplicated."""
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_writer, args=(tmp_path / "registry.jsonl", k)) for k in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    written = rows(tmp_path)
    assert len(written) == 200
    assert len({(r["run_id"], r["eval_set"]) for r in written}) == 200


def _writer(registry, k):
    an = RA.Analysis("data", f"writer{k}", script=SCRIPT, registry_path=registry, git_sha="t", n_bootstrap=0)
    for i in range(50):
        an.scalar(f"stat_{i}", "mean", float(i), notes="x" * 2000)
