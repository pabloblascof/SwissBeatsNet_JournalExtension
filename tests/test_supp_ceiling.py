"""Supplement S6 tables (scripts/paper/supp_ceiling.py) and the head-search registration
(scripts/experiments/register_head_search.py): synthetic rows -> expected cells; empty registry -> blocked."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from scripts.experiments import register_head_search as RHS
from scripts.paper import supp_ceiling as S

TS = "2026-10-01T00:00:00+00:00"


def row(run_id, split, eval_set, metric, value, *, lo=None, hi=None, ts=TS, provisional=False, seed=0,
        config_sha="c0", model="m", objective="o"):
    r = {"run_id": run_id, "git_sha": "g", "config_sha": config_sha, "seed": seed, "model": model,
         "objective": objective, "split": split, "eval_set": eval_set, "metric": metric, "value": value,
         "provisional": provisional, "timestamp": ts}
    if lo is not None:
        r["ci_low"], r["ci_high"] = lo, hi
    return r


def adv_rows(prefix_fmt: str, base: float, step: float, eval_set="L2_P2_near_normal", metric="tpr_at_5"):
    """9 runs (3 encoder seeds x 3 head seeds) on fold 0, value base + step * (3p + h)."""
    out = []
    for p in range(3):
        for h in range(3):
            v = base + step * (3 * p + h)
            out.append(row(prefix_fmt.format(p=p, h=h), "outer_fold_0", eval_set, metric, v, lo=v - 0.05,
                           hi=v + 0.05, seed=h))
    return out


REF = "obj_none_b0_s{p}_f0_s{h}"
SYNTH = "s42_adv_synth_w0.03_s{p}_f0_s{h}"


def test_empty_registry_blocks_every_cell(tmp_path: Path):
    n_adv = S.build_adversary([], tmp_path / "a.tex")
    n_rows = 2 + len(S.ADV_ARMS)
    expected = (n_rows * len(S.ADV_PANEL_A) + n_rows * len(S.ADV_PANEL_B_LEVELS)
                + len(S.ADV_ARMS) * 2 * len(S.ADV_PANEL_B_PAIRS))
    assert n_adv == expected
    text = (tmp_path / "a.tex").read_text()
    body = text.split(r"\midrule", 1)[1]
    assert not re.search(r"\d\.\d{3}", body), "a number appeared without a registry row"

    panel_b = (2 + len(S.HS_CANDIDATES)) * len(S.HS_PANEL_B) + len(S.HS_CANDIDATES)
    # default: the single-seed inner-fold panel A is withheld (rule 5); only the five-fold panel B is built
    assert S.INCLUDE_INNER_FOLD is False
    n_hs = S.build_head_search([], tmp_path / "h.tex")
    assert n_hs == panel_b
    assert "Inner-fold search" not in (tmp_path / "h.tex").read_text()
    assert not re.search(r"\d\.\d{3}", (tmp_path / "h.tex").read_text().split(r"\midrule", 1)[1])


def test_head_search_with_panel_a_when_exempted(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(S, "INCLUDE_INNER_FOLD", True)
    n_hs = S.build_head_search([], tmp_path / "h.tex")
    fold0 = len(S.HS_FAMILIES) * (2 + len(S.HS_QUANTITIES)) - 1 + (2 + len(S.HS_QUANTITIES))
    fold1 = 2 * (2 + len(S.HS_QUANTITIES)) - 1 + (2 + len(S.HS_QUANTITIES))
    panel_b = (2 + len(S.HS_CANDIDATES)) * len(S.HS_PANEL_B) + len(S.HS_CANDIDATES)
    assert n_hs == fold0 + fold1 + panel_b
    assert not re.search(r"\d\.\d{3}", (tmp_path / "h.tex").read_text().split(r"\midrule", 1)[1])


def test_adversary_level_and_matched_pairs(tmp_path: Path):
    rows = adv_rows(REF, 0.200, 0.001) + adv_rows(SYNTH, 0.220, 0.001)
    R = S.Rows(rows)
    ref = S.adv_level(R, "ref", "L2_P2_near_normal", "tpr_at_5")
    assert ref == pytest.approx((0.204, 0.150, 0.258))
    p = S.adv_paired(R, 0, "L2_P2_near_normal", "tpr_at_5")
    assert p["mean"] == pytest.approx(0.020) and p["above"] == 9 and p["n"] == 9
    assert p["min"] == pytest.approx(0.020) and p["max"] == pytest.approx(0.020)
    S.build_adversary(rows, tmp_path / "a.tex")
    text = (tmp_path / "a.tex").read_text()
    assert "0.224 \\small{[0.170, 0.278]}" in text          # the arm's L2 near-normal level
    assert "+0.020 \\small{(+0.020 to +0.020)} & 9/9" in text  # matched pairs vs the control


def test_adversary_identity_rules():
    rows = adv_rows(REF, 0.200, 0.0)
    # an incomplete arm (8 of 9 runs) is blocked, never averaged
    arm = adv_rows(SYNTH, 0.300, 0.0)[:-1]
    R = S.Rows(rows + arm)
    assert S.adv_level(R, "0", "L2_P2_near_normal", "tpr_at_5") is None
    assert S.adv_paired(R, 0, "L2_P2_near_normal", "tpr_at_5") is None
    # a newer non-provisional row supersedes; a newer provisional row is ignored
    newer = row("obj_none_b0_s0_f0_s0", "outer_fold_0", "L2_P2_near_normal", "tpr_at_5", 0.290, lo=0.2, hi=0.4,
                ts="2026-10-02T00:00:00+00:00")
    prov = row("obj_none_b0_s0_f0_s1", "outer_fold_0", "L2_P2_near_normal", "tpr_at_5", 0.990, lo=0.9, hi=1.0,
               ts="2026-10-03T00:00:00+00:00", provisional=True)
    R = S.Rows(rows + [newer, prov])
    mean = S.adv_level(R, "ref", "L2_P2_near_normal", "tpr_at_5")[0]
    assert mean == pytest.approx(round((0.2 * 8 + 0.290) / 9, 3))
    # a run on another split (the S4X re-score of fold 0) never pools
    other = row("obj_none_b0_s0_f0_s0", "outer_fold_0_s4x_anchorhead", "L2_P2_near_normal", "tpr_at_5", 0.9,
                lo=0.8, hi=1.0)
    assert S.adv_level(S.Rows(rows + [other]), "ref", "L2_P2_near_normal", "tpr_at_5")[0] == pytest.approx(0.2)
    # a row without an interval blocks the level
    bare = [dict(r) for r in rows]
    del bare[0]["ci_low"], bare[0]["ci_high"]
    assert S.adv_level(S.Rows(bare), "ref", "L2_P2_near_normal", "tpr_at_5") is None


def hs(key, metric, value, lo=None, hi=None, split=S.HS_FOLD0, ts=TS, sha="s1"):
    return row(S.HS_RUN_ID, split, f"S9.headsearch:{key}", metric, value, lo=lo, hi=hi, ts=ts, config_sha=sha,
               model="anchor_good_disco", objective="none")


def test_head_search_panel_a_reads_newest_config(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(S, "INCLUDE_INNER_FOLD", True)
    rows = [hs("cells.all", "count", 32), hs("narrower.all", "count", 23),
            hs("delta.p2_gap.all", "median", -0.0330, -0.0452, -0.0172),
            # an older configuration of the same analysis is never cited
            hs("delta.p2_gap.all", "median", 0.5, 0.4, 0.6, ts="2026-09-01T00:00:00+00:00", sha="s0")]
    R = S.Rows(rows)
    assert S.hs_stat(R, S.HS_FOLD0, "delta.p2_gap.all") == pytest.approx((-0.033, -0.045, -0.017))
    S.build_head_search(rows, tmp_path / "h.tex")
    line = next(x for x in (tmp_path / "h.tex").read_text().splitlines() if x.startswith("All recipes"))
    assert line.startswith("All recipes without demographics & 32 & ")
    assert "-0.033 \\small{[-0.045, -0.017]}" in line and line.endswith("23/32 narrower \\\\")


def five_fold(run_fmt, split_fmt, es, metric, value, lo):
    return [row(run_fmt.format(k=k, h=h), split_fmt.format(k=k), es, metric, value, lo=lo, hi=value + 0.05,
                seed=h) for k in range(5) for h in range(3)]


def test_head_search_panel_b_and_rule(tmp_path: Path):
    rows = (five_fold("anchor_rebaseline_f{k}_s{h}", "outer_fold_{k}", "P2_near_normal", "tpr_at_5", 0.312, 0.27)
            + five_fold("improve_head_nl_both_pw_f{k}_s{h}", "outer_fold_{k}_head_nl_both_pw", "P2_near_normal",
                        "tpr_at_5", 0.317, 0.29)
            + five_fold("improve_head_l1w_cls_pw_f{k}_s{h}", "outer_fold_{k}_head_l1w_cls_pw", "P2_near_normal",
                        "tpr_at_5", 0.40, 0.33))
    R = S.Rows(rows)
    assert S.primary_rule(R, "nl_both_pw") == (pytest.approx(0.29), False)
    assert S.primary_rule(R, "l1w_cls_pw") == (pytest.approx(0.33), True)
    assert S.primary_rule(R, "contrast_both_nnpu") is None
    S.build_head_search(rows, tmp_path / "h.tex")
    text = (tmp_path / "h.tex").read_text()
    assert "0.290 (no)" in text and "0.330 (yes)" in text
    assert "0.312 \\small{[0.270, 0.362]}" in text


def _csv(path: Path, fold: int, cells: list[dict]) -> None:
    base = {"outer_fold": fold, "inner_fold": fold, "seed": 0, "kind": "x", "feature": "cls", "epochs": 5,
            "lr": 1e-3, "loss": "bce", "schedule": "cosine"}
    recs = []
    for c in cells:
        r = dict(base, **{k: v for k, v in c.items() if k != "vals"})
        nn, abn, tpr = c["vals"]
        r.update(p2_near_normal_at_p2=nn, p2_abnormal_at_p2=abn, p2_gap_at_p2=abn - nn, tpr_at_5_at_p2=tpr,
                 auroc_at_p2=0.85, worst_group_at_p2=0.2)
        recs.append(r)
    pd.DataFrame(recs).to_csv(path, index=False)


def test_register_head_search_on_synthetic_csv(tmp_path: Path):
    cells = [{"config_id": "anchor_ref", "option": "anchor_ref", "demographics": False, "vals": (0.30, 0.70, 0.43)},
             {"config_id": "pool_max_a", "option": "pool_max", "demographics": False, "vals": (0.31, 0.60, 0.42)},
             {"config_id": "pool_max_b", "option": "pool_max", "demographics": False, "vals": (0.29, 0.62, 0.41)},
             {"config_id": "pool_max_b_demo", "option": "pool_max", "demographics": True,
              "vals": (0.30, 0.64, 0.41)},
             {"config_id": "pool_max_a_demo", "option": "pool_max", "demographics": True,
              "vals": (0.31, 0.58, 0.42)},
             {"config_id": "lead_attention_a", "option": "lead_attention", "demographics": False,
              "vals": (0.28, 0.75, 0.40)}]
    _csv(tmp_path / "head_search_f0.csv", 0, cells)
    reg = tmp_path / "registry.jsonl"
    an = RHS.register(tmp_path, folds=(0,), registry_path=reg, git_sha="test")
    rows = [json.loads(x) for x in reg.read_text().splitlines()]
    assert rows and all(r["run_id"] == "analysis_headsearch_d032_v1" and not r["provisional"] for r in rows)
    assert all("task=S9.headsearch" in r["notes"] and "head_search_f0.csv" in r["notes"] for r in rows)
    got = {(r["eval_set"], r["metric"]): r for r in rows}
    assert got[("S9.headsearch:cells.pooled", "count")]["value"] == 2
    assert got[("S9.headsearch:narrower.pooled", "count")]["value"] == 2   # both gaps below 0.40
    gap = got[("S9.headsearch:delta.p2_gap.pooled", "median")]
    assert gap["value"] == pytest.approx(((0.29 - 0.40) + (0.33 - 0.40)) / 2)
    assert gap["ci_low"] is not None and "bootstrap over configurations" in gap["notes"]
    # one lead-attention recipe: counted, never given a bootstrapped statistic
    assert ("S9.headsearch:cells.lead_attention", "count") in got
    assert ("S9.headsearch:delta.p2_gap.lead_attention", "median") not in got
    # demographic pairs: (0.34 - 0.33) and (0.27 - 0.29) -> one widened
    assert got[("S9.headsearch:demo_pairs", "count")]["value"] == 2
    assert got[("S9.headsearch:demo_widened", "count")]["value"] == 1
    assert got[("S9.headsearch:demo.p2_gap", "mean")]["value"] == pytest.approx((0.01 - 0.02) / 2)
    # idempotent: a second run appends nothing
    RHS.register(tmp_path, folds=(0,), registry_path=reg, git_sha="test")
    assert len(reg.read_text().splitlines()) == len(rows)
    assert an.counts().get("written") == len(rows)


def test_macros_contract():
    out = []
    S.macros([], lambda *a: out.append(a))
    assert out and len({m[0] for m in out}) == len(out)
    for name, value, kind, *_ in out:
        assert re.fullmatch(r"[A-Za-z]+", name), name
        assert kind in ("f3", "s3", "pct", "int")
        assert value is None    # empty registry: every macro is blocked, never a fallback


def test_tables_registered():
    assert set(S.TABLES) == {"tab_adversary", "tab_head_search"}
