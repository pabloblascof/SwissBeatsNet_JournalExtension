"""The S9.lodo / S9.overfit manuscript tables and macros (D-097) read the right rows and pair them correctly.

Synthetic registry rows with planted values: the in-domain family scores 0.40 on every fold and seed, the
held-out family 0.30 + 0.01 * fold, so the paired difference is -0.10 + 0.01 * mean(fold) = -0.08 exactly.
Flag-rate rows are S9 analysis rows whose family is named in the notes.
"""

from __future__ import annotations

import pytest

from scripts.experiments import s9_generalisation as G
from scripts.paper import generalisation as GEN
from scripts.paper import macros as MC


def _row(run_id, eval_set, metric, value, split, seed, model="m", notes="", ts="2026-10-21T00:00:00+00:00"):
    return {"run_id": run_id, "eval_set": eval_set, "metric": metric, "value": value, "ci_low": value - 0.02,
            "ci_high": value + 0.02, "split": split, "seed": seed, "model": model, "notes": notes,
            "provisional": False, "timestamp": ts, "objective": "mse_align", "beta": 1.0, "config_sha": "x" * 64,
            "git_sha": "x", "n_pos": 10}


def _rows():
    rows = []
    for k in G.FOLDS:
        for s in G.SEEDS:
            rin = G.IN_DOMAIN["in_M"].format(k=k, s=s)
            rout = G.new_families()["lodo_code_M"].format(k=k, s=s)
            rows.append(_row(rin, "L2_code_hard", "tpr_at_5", 0.40, f"outer_fold_{k}", s))
            rows.append(_row(rout, "L2_code_hard", "tpr_at_5", 0.30 + 0.01 * k, f"outer_fold_{k}_lodo_code", s))
            # an older, superseded row of the held-out run must be ignored
            rows.append(_row(rout, "L2_code_hard", "tpr_at_5", 0.99, f"outer_fold_{k}_lodo_code", s,
                             ts="2026-10-20T00:00:00+00:00"))
            for fam, v in (("in_M", 0.01), ("lodo_ptbxl_M", 0.20)):
                rows.append(_row("analysis_lodo_ptbxl_flags", "S9.lodo:ptbxl_flag_rate.rbbb", "share", v,
                                 f"outer_fold_{k}" + ("" if fam == "in_M" else "_lodo_ptbxl"), s,
                                 notes=f"task=S9.lodo source=x; run r; family {fam}; threshold 1.0"))
    return rows


def test_levels_and_paired_difference():
    d = GEN.Data(_rows())
    assert d.level("in_M", "L2_code_hard", "tpr_at_5") == pytest.approx(0.40)
    assert d.level("lodo_code_M", "L2_code_hard", "tpr_at_5") == pytest.approx(0.32)
    c = d.paired(("lodo_code_M", "L2_code_hard", "tpr_at_5"), ("in_M", "L2_code_hard", "tpr_at_5"))
    assert c["mean"] == pytest.approx(-0.08) and c["ci95"][0] < -0.08 < c["ci95"][1]
    assert d.level("lodo_ptbxl_M", "rbbb", "share", "flags") == pytest.approx(0.20)
    assert d.level("lodo_code_E1", "L2_code_hard", "tpr_at_5") is None   # absent family -> blocked


def test_tables_print_registry_values(tmp_path):
    rows = _rows()
    GEN._DATA.clear()
    n = GEN.build_lodo(rows, tmp_path / "t.tex")
    text = (tmp_path / "t.tex").read_text()
    reds = next(ln for ln in text.splitlines() if ln.startswith("REDS-II analogue (CODE"))
    assert reds.split(" & ")[1:4] == ["0.400", "0.320", reds.split(" & ")[3]] and "-0.080" in reds
    rbbb = next(ln for ln in text.splitlines() if "RBBB" in ln)
    assert rbbb.split(" & ")[1:3] == ["1.0", "20.0"]
    assert n > 0   # the E1 columns and the other frames have no rows here


def test_macros_follow_the_rows():
    GEN._DATA.clear()
    ms = {m.name: m for m in MC.compute(_rows())}
    assert ms["lodoCodeMimicRedsIn"].tex_value() == "0.400"
    assert ms["lodoCodeMimicRedsOut"].tex_value() == "0.320"
    assert ms["lodoCodeMimicRedsDiff"].tex_value() == "\\ensuremath{-}0.080"
    assert ms["lodoPtbMimicFlagRbbbOut"].tex_value() == "20.0\\%"
    assert ms["lodoCodeEoneRedsOut"].tex_value().startswith("\\blocked[")
