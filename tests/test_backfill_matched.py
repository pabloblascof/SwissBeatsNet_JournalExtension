"""Wave C's T3m backfill (``scripts/experiments/backfill_matched.py``): registers once, with the run's identity."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.experiments import backfill_cohort as BC  # noqa: E402
from scripts.experiments import backfill_matched as BM  # noqa: E402
from src.compass import matched_frames as MF  # noqa: E402
from src.eval import registry as R  # noqa: E402
from test_matched_frames import synthetic_fold  # noqa: E402


def _world(tmp_path: Path, name: str = "own_inner3_e3_cmens_e1_f0_s1"):
    fold = synthetic_fold(n=40000, seed=3)
    run = tmp_path / "runs" / name
    run.mkdir(parents=True)
    fold.drop(columns=["age"]).to_parquet(run / "preds_outer_fold_all.parquet")  # age comes from the metadata
    (run / "config.yaml").write_text("label_policy: any_positive\n")
    meta = tmp_path / "meta.parquet"
    fold[["record", "patient_key", "duration_s", "outer_fold", "age", "sex"]].to_parquet(meta)
    reg = tmp_path / "reg.jsonl"
    R.append(dict(run_id=run.name, git_sha="a", config_sha="c", seed=1, model="own_e3_cmens_e1_f0",
                  objective="ensemble", split="outer_fold_0_inner3", eval_set="outer_fold_all", metric="tpr_at_5",
                  value=0.3, ci_low=0.2, ci_high=0.4, provisional=False, timestamp=R.utc_now(),
                  notes="task=S4.C policy=any_positive"), path=reg)
    args = ["--runs-root", str(tmp_path / "runs"), "--registry", str(reg), "--metadata", str(meta),
            "--only", "own_inner3_*", "--workers", "1", "--n-bootstrap", "8", "--point-permutations", "10",
            "--ci-permutations", "2", "--names", ",".join(MF.COMPONENTS + ("L2m_elsa_window",))]
    return run, reg, args


def test_backfill_registers_t3m_once_with_the_runs_identity(tmp_path):
    run, reg, args = _world(tmp_path)
    assert BM.main(args) == 0
    rows = [r for r in R.read(reg) if BM.is_matched_row(r)]
    sets = {(r["eval_set"], r["metric"]) for r in rows}
    assert {(n, m) for n in MF.COMPONENTS for m in ("tpr_at_5", "auroc")} <= sets
    assert (MF.COMPOSITE, "tpr_at_5") in sets and ("L2m_elsa_window", "tpr_at_5") in sets
    assert all(r["split"] == "outer_fold_0_inner3" and r["seed"] == 1 and r["model"] == "own_e3_cmens_e1_f0"
               and "task=S4C.m" in r["notes"] and "policy=any_positive" in r["notes"] for r in rows)
    assert all(r["ci_low"] <= r["value"] <= r["ci_high"] for r in rows)
    comp = {r["eval_set"]: r["value"] for r in rows if r["metric"] == "tpr_at_5"}
    assert comp[MF.COMPOSITE] == pytest.approx(sum(comp[n] for n in MF.COMPONENTS) / 3)
    # idempotent, and the S4C backfill's skip rule does not count S4C.m rows as its own
    assert BM.main(args) == 0
    assert len([r for r in R.read(reg) if BM.is_matched_row(r)]) == len(rows)
    assert not any(BC.is_s4c_row(r) for r in rows)


def test_matched_rows_never_provide_the_identity(tmp_path):
    run, reg, args = _world(tmp_path)
    assert BM.main(args) == 0
    idx = BM.registry_index(reg)
    assert idx[run.name]["s4c"] > 0 and len(idx[run.name]["combos"]) == 1


def test_unknown_frame_is_refused(tmp_path):
    _, _, args = _world(tmp_path)
    with pytest.raises(SystemExit):
        BM.main(args[:-1] + ["L2m_nope"])
