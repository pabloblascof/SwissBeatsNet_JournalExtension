"""Wave D read-out (``scripts/experiments/waved_readout.py``, D-093): comparator E1 alone, candidate e1_e30."""

from __future__ import annotations

import json

from scripts.experiments import waved_readout as D
from scripts.experiments import wavec_readout as W
from src.eval import registry as R


def _row(run_id, es, metric, value, **kw):
    r = dict(run_id=run_id, git_sha="a", config_sha="c", seed=0, model="m", objective="mse_align",
             split="outer_fold_1_inner3", eval_set=es, metric=metric, value=float(value), provisional=False,
             timestamp=R.utc_now())
    r.update(kw)
    return r


def test_mapping_points_at_e1_alone_and_the_e30_runs_and_is_restored():
    before = (W.COMPARATOR, dict(W.RUNS), W.STABILITY_GUARDED)
    with D.wave_d():
        assert W.COMPARATOR == "E1 alone" and D.CANDIDATE in W.RUNS
        assert W.RUNS[D.CANDIDATE](2, 1) == "own_inner3_own_mc_mse_e30_per_lead_b1_f2_s0_f2_s1"
        assert W.RUNS["E1 alone"](2, 1) == "own_inner3_own_mc_mse_per_lead_b1_f2_s0_f2_s1"
        assert W.STABILITY_GUARDED == (D.CANDIDATE,)
    assert (W.COMPARATOR, dict(W.RUNS), W.STABILITY_GUARDED) == before


def _registry(tmp_path, gain):
    rows = []
    for k in W.FOLDS:
        for h in W.SEEDS:
            for name, off in (("E1 alone", 0.0), (D.CANDIDATE, gain + 0.001 * k)):
                rid = (D.CANDIDATE_RUN if name == D.CANDIDATE else W.RUNS[name])(k, h)
                rows.append(_row(rid, *W.PRIMARY, 0.40 + off))
                for es, m in W.GUARDS:
                    rows.append(_row(rid, es, m, 0.5))
                rows.append(_row(rid, W.VETO_SET, W.VETO_METRIC, 0.3, n_pos=30, n_total=100))
                rows.append(_row(rid, *W.STABILITY, 0.10))
    p = tmp_path / "reg.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_a_large_consistent_gain_passes_and_a_small_one_does_not(tmp_path, capsys):
    assert D.main(["--registry", str(_registry(tmp_path, 0.020)), "--out", str(tmp_path / "a")]) == 0
    assert "**pass: True**" in (tmp_path / "a.md").read_text()
    assert D.main(["--registry", str(_registry(tmp_path, 0.002)), "--out", str(tmp_path / "b")]) == 0
    b = (tmp_path / "b.md").read_text()
    assert "**pass: False**" in b and "model_v2c (comparator, E1 alone)" in b


def test_status_counts_only(tmp_path, capsys):
    assert D.main(["--registry", str(_registry(tmp_path, 0.02)), "--status-only"]) == 0
    out = capsys.readouterr().out
    assert "decision rows 96/96" in out and "0.4" not in out
