"""T12 (tab_s4x) and T13 (tab_warrant) read the right registry rows, compute through the committed read-out code,
and block rather than invent (scripts/paper/supp_battery_s4x.py, scripts/experiments/register_warrant.py).

S4X fixture: the ``none`` control scores 0.30 on every decisive endpoint; ``tcmae`` adds, on the primary and the
co-primary only, 0.010 + 0.002 (p - 1) on folds 0, 1, 2, 4 (pretraining seed p) and -0.005 on fold 3. So the
stage-1 screen (fold 0) passes, and on folds 0-4 the paired difference is 0.007 with four of five fold means
positive. The other wave-1 arms have no rows and must print \\blocked, never a number. Head-only fixture:
``anchor_dsb`` beats ``anchor_rebaseline`` by 0.020 + 0.001 k on fold k.

Warrant fixture: 13 configurations whose unshifted TPR@5% increases with the configuration index; P2 six-label
follows the same order (rho = 1), P1 worst reverses it (rho = -1).
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from scripts.experiments import register_warrant as W
from scripts.experiments import s4x_report as X
from scripts.paper import supp_battery_s4x as S
from src.eval import registry as R

TS = "2026-10-22T00:00:00+00:00"


@pytest.fixture(autouse=True)
def _fresh_caches(monkeypatch):
    # registry.append stamps every row with git_sha() (a `git status` of the whole tree); not under test here
    monkeypatch.setattr(R, "git_sha", lambda short=False: "test")
    S._S4X_CACHE.clear()
    S._W_CACHE.clear()
    yield
    S._S4X_CACHE.clear()
    S._W_CACHE.clear()


def _row(run_id, objective, eval_set, metric, value, ts=TS):
    return {"run_id": run_id, "objective": objective, "eval_set": eval_set, "metric": metric, "value": float(value),
            "ci_low": float(value) - 0.01, "ci_high": float(value) + 0.01, "timestamp": ts, "provisional": False,
            "seed": 0, "model": "m", "split": "outer_fold_0", "config_sha": "x" * 64, "git_sha": "x",
            "notes": "task=S4X", "beta": 0.0}


def _delta(k: int, p: int) -> float:
    return (0.010 + 0.002 * (p - 1)) if k != 3 else -0.005


def s4x_rows(arm: str = "tcmae") -> list[dict]:
    rows = []
    for k in range(5):
        for p in range(3):
            for h in range(3):
                for head in X.HEAD_TYPES:
                    for who in ("none", arm):
                        rid = f"s4x_{head}_{who}_per_lead_b0_f{k}_s{p}_f{k}_s{h}"
                        for es, metric in X.DECISIVE:
                            v = 0.30 + (_delta(k, p) if who == arm and (es, metric) in X.PRIMARY else 0.0)
                            rows.append(_row(rid, who, es, metric, v))
    # a superseded, older row of an arm run must be ignored (latest row wins in s4x_report.collect)
    rows.append(_row(f"s4x_anchorhead_{arm}_per_lead_b0_f0_s0_f0_s0", arm, "L2_P2_near_normal", "tpr_at_5", 0.99,
                     ts="2026-01-01T00:00:00+00:00"))
    for k in range(5):
        for h in range(3):
            for name, add in (("anchor_rebaseline", 0.0), ("anchor_dsb", 0.020 + 0.001 * k)):
                for es, metric in X.DECISIVE:
                    v = 0.30 + (add if (es, metric) in X.PRIMARY else 0.0)
                    rows.append(_row(f"{name}_f{k}_s{h}", "none", es, metric, v))
    return rows


def _block_lines(text: str, title: str) -> list[str]:
    """The body lines of one \\multicolumn-titled block of a generated table."""
    out, on = [], False
    for ln in text.splitlines():
        if ln.startswith(r"\multicolumn"):
            on = title in ln
            continue
        if ln.startswith(r"\midrule") or ln.startswith(r"\bottomrule"):
            on = False if out else on
            continue
        if on:
            out.append(ln)
    return out


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.rstrip("\\ ").split(" & ")]


def test_stage2_row_is_the_read_out_computation(tmp_path):
    rows = s4x_rows()
    n = S.build_s4x(rows, tmp_path / "t.tex")
    text = (tmp_path / "t.tex").read_text()
    lines = _block_lines(text, "Wave 1, stage 2")
    tc = _cells(next(ln for ln in lines if ln.startswith("Territory-conditional decoding & Anchor")))
    # the same numbers straight from s4x_report
    sel = [r for r in rows if r["run_id"].startswith("s4x_")]
    arm, ctl = X.collect(sel, "tcmae"), X.collect(sel, "none")
    m = X.PRIMARY[0]
    ref = X.paired(arm[m], ctl[m], "anchorhead")
    assert ref["diff"] == pytest.approx(0.007)
    assert tc[2] == "pass"
    assert tc[3] == f"+0.007 \\small{{[{ref['clustered_lo']:+.3f}, {ref['clustered_hi']:+.3f}]}}"
    assert ref["clustered_lo"] > 0 and ref["fold_lo"] < 0 < ref["fold_hi"]
    assert tc[5] == f"[{ref['fold_lo']:+.3f}, {ref['fold_hi']:+.3f}]"
    assert tc[6] == "4/5"
    # Holm over the 16-test stage-2 family; absent arms enter at p = 1
    family = [(a, h, mm) for a in S.WAVE1_STAGE2 for h in X.HEAD_TYPES for mm in X.FAMILY_ENDPOINTS]
    p_cl = {("tcmae", h, mm): X.paired(arm[mm], ctl[mm], h)["p_clustered"] for h in X.HEAD_TYPES
            for mm in X.FAMILY_ENDPOINTS}
    p_fd = {("tcmae", h, mm): X.paired(arm[mm], ctl[mm], h)["p_fold"] for h in X.HEAD_TYPES
            for mm in X.FAMILY_ENDPOINTS}
    h_cl, h_fd = X.holm(p_cl, family)[("tcmae", "anchorhead", m)], X.holm(p_fd, family)[("tcmae", "anchorhead", m)]
    assert tc[4] == f"{S._p_text(h_cl)} ({S._p_text(h_fd)})"
    # arms without rows are blocked, not filled
    np_line = _cells(next(ln for ln in lines if ln.startswith("Normalised-patch target")))
    assert np_line[2].startswith("\\blocked[") and all(c.startswith("\\blocked[") for c in np_line[3:])
    assert n > 0


def test_stage1_screen_and_head_only_blocks(tmp_path):
    rows = s4x_rows()
    S.build_s4x(rows, tmp_path / "t.tex")
    text = (tmp_path / "t.tex").read_text()
    s1 = _cells(next(ln for ln in _block_lines(text, "Wave 1, stage 1")
                     if ln.startswith("Territory-conditional decoding & Anchor")))
    assert s1[2] == "pass" and s1[3].startswith("+0.010 ") and s1[4:7] == ["--", "--", "--"]
    head = _block_lines(text, "head only")
    dsb = _cells(head[0])
    assert dsb[0] == "Duration-stratified head sampler" and dsb[1] == "Anchor" and dsb[2] == "pass"
    assert dsb[3].startswith("+0.022 ") and dsb[6] == "5/5"
    assert _cells(head[1])[2].startswith("\\blocked[")   # anchor_dsb_demo / anchor_demo have no rows


def test_missing_pair_refuses_the_verdict(tmp_path):
    rows = [r for r in s4x_rows() if not (r["run_id"] == "s4x_demo_tcmae_per_lead_b0_f2_s1_f2_s2"
                                          and r["eval_set"] == "L2_hard")]
    S.build_s4x(rows, tmp_path / "t.tex")
    lines = _block_lines((tmp_path / "t.tex").read_text(), "Wave 1, stage 2")
    demo = _cells(lines[1])
    assert demo[1] == "+ age, sex" and demo[2].startswith("\\blocked[") and demo[3].startswith("\\blocked[")


def test_verdict_labels():
    res = {X.PRIMARY[0]: {"clustered_lo": 0.001}, X.PRIMARY[1]: {"clustered_lo": 0.002}}
    b = {"verdict": "WORKS", "res": res}
    assert S.verdict_label(b, "confirm") == "pass"
    b["res"] = {X.PRIMARY[0]: {"clustered_lo": -0.001}, X.PRIMARY[1]: {"clustered_lo": 0.002}}
    assert S.verdict_label(b, "confirm") == "pass (co-primary)"
    b["verdict"] = "SCREEN PASS (DA frames; confirm on 5 folds)"
    assert S.verdict_label(b, "screen") == "screen pass (DA)"
    assert S.verdict_label(b, "confirm") == "not confirmed (DA only)"
    for v, want in (("NULL", "null"), ("PRIMARY UP BUT GUARD VIOLATED", "guard breached")):
        assert S.verdict_label({"verdict": v, "res": res}, "confirm") == want
    for v in ("INCOMPLETE (3/9 pairs)", "GUARD MISSING (primary up; no rows: L2_hard/tpr_at_5)"):
        assert S.verdict_label({"verdict": v, "res": res}, "confirm").startswith("\\blocked[")


# --------------------------------------------------------------------------
# warrant
# --------------------------------------------------------------------------

N = len(W.CONFIGS)
P1_SINGLE = (0, 1, 6, 11, 12)   # as in the S2.4 data: five configurations have P1 on one head run


def _targets() -> dict[str, list[float]]:
    rng = np.random.default_rng(3)
    t = {es: list(0.2 + 0.01 * rng.permutation(N)) for es, _, _ in W.SHIFTS}
    t["P2_near_normal"] = [0.20 + 0.01 * i for i in range(N)]
    t["P1_worst"] = [0.20 - 0.01 * i for i in range(N)]
    return t


def warrant_rows(targets=None, ts=TS) -> list[dict]:
    targets = targets or _targets()
    rows = []
    for i, (o, b) in enumerate(W.CONFIGS):
        for h in W.HEAD_SEEDS:
            rid = W.head_run(o, b, h)
            rows.append(_row(rid, o, W.CLEAN, "tpr_at_5", 0.30 + 0.01 * i, ts=ts))
            for es, full, _ in W.SHIFTS:
                if not full and i in P1_SINGLE and h > 0:
                    continue
                rows.append(_row(rid, o, es, "tpr_at_5", targets[es][i], ts=ts))
    return rows


def _registered(rows, tmp_path, n_bootstrap=50):
    reg = tmp_path / "registry.jsonl"
    an = W.register(W.compute(rows, n_bootstrap=n_bootstrap), registry_path=reg, git_sha="x" * 40)
    assert an.counts() == {"written": 2 * len(W.SHIFTS)}
    return list(R.read(reg))


def test_config_means_need_every_head_seed_except_p1():
    rows = warrant_rows()
    m = W.config_means(rows)
    assert m[W.CLEAN]["complete"] and m[W.CLEAN]["values"][4] == pytest.approx(0.34)
    assert m["P1_worst"]["n_runs"] == [1 if i in P1_SINGLE else 3 for i in range(N)]
    gone = [r for r in rows if not (r["run_id"] == W.head_run(*W.CONFIGS[2], 1) and r["eval_set"] == "P5_worst_group")]
    m2 = W.config_means(gone)
    assert m2["P5_worst_group"]["values"][2] is None and not m2["P5_worst_group"]["complete"]
    st = W.compute(gone, n_bootstrap=10)["stats"]
    assert st["P5_worst_group"] is None and st["P2_near_normal"]["spearman"] == pytest.approx(1.0)


def test_equal_means_tie_despite_summation_order():
    a, b = float(np.mean([0.1, 0.2, 0.3])), float(np.mean([0.3, 0.2, 0.1]))
    assert a != b   # one ulp apart
    st = W.rank_stats([a, b, 0.5], [1.0, 2.0, 3.0])
    assert st["kendall"] == pytest.approx(2 / np.sqrt(6))   # tau-b with the tie, not 1/3


def test_registered_rows_and_warrant_table(tmp_path):
    rows = warrant_rows()
    reg = _registered(rows, tmp_path)
    assert {r["eval_set"] for r in reg} == {f"S9.warrant:rank.{es}" for es, _, _ in W.SHIFTS}
    assert all(r["model"] == "family_s41_fold0" and r["split"] == "outer_fold_0" and r["n_total"] == N for r in reg)
    assert all(r["ci_low"] <= r["value"] <= r["ci_high"] for r in reg)
    rho = {r["eval_set"]: r["value"] for r in reg if r["metric"] == "spearman"}
    assert rho["S9.warrant:rank.P2_near_normal"] == pytest.approx(1.0)
    assert rho["S9.warrant:rank.P1_worst"] == pytest.approx(-1.0)
    allrows = rows + reg
    n = S.build_warrant(allrows, tmp_path / "w.tex")
    text = (tmp_path / "w.tex").read_text()
    p2 = _cells(next(ln for ln in text.splitlines() if "six-label" in ln))
    assert p2[1] == "3" and p2[2] == "0.200--0.320" and p2[3].startswith("+1.000 ") and p2[4].startswith("+1.000 ")
    p1 = _cells(next(ln for ln in text.splitlines() if "worst corruption" in ln))
    assert p1[1] == "1--3" and p1[3].startswith("-1.000 ")
    assert n == 0 and "\\blocked" not in text.split("\\begin{tabular}")[1]


def test_stale_registered_value_is_blocked(tmp_path):
    rows = warrant_rows()
    reg = _registered(rows, tmp_path)
    t = _targets()
    t["P2_near_normal"] = list(reversed(t["P2_near_normal"]))     # newer source rows now disagree
    newer = warrant_rows(t, ts="2026-10-23T00:00:00+00:00")
    S.build_warrant(rows + newer + reg, tmp_path / "w.tex")
    p2 = _cells(next(ln for ln in (tmp_path / "w.tex").read_text().splitlines() if "six-label" in ln))
    assert p2[3] == "\\blocked[stale S9.warrant row]"
    # no registered rows: blocked, never recomputed into the table
    S._W_CACHE.clear()
    S.build_warrant(rows, tmp_path / "w2.tex")
    p2 = _cells(next(ln for ln in (tmp_path / "w2.tex").read_text().splitlines() if "six-label" in ln))
    assert p2[3].startswith("\\blocked[")


def test_check_json_reports_matches_and_mismatches(tmp_path):
    rows = warrant_rows()
    res = W.compute(rows, n_bootstrap=10)
    targets = {key: res["means"][es]["values"] for es, _, key in W.SHIFTS}
    stats = {key: [N, res["stats"][es]["spearman"], 0.0, res["stats"][es]["kendall"]] for es, _, key in W.SHIFTS}
    data = json.loads(json.dumps({"arms": res["configs"], "clean": res["means"][W.CLEAN]["values"],
                                  "targets": targets, "stats": stats}))   # a copy: res must stay untouched
    path = tmp_path / "warrant.json"
    path.write_text(json.dumps(data))
    assert not [ln for ln in W.check_json(res, path) if ln.startswith("MISMATCH")]
    data["targets"]["P3_hard"][0] += 0.01
    data["stats"]["P5_worst_group"][1] += 0.05
    path.write_text(json.dumps(data))
    bad = [ln for ln in W.check_json(res, path) if ln.startswith("MISMATCH")]
    assert any("means P3_hard_negatives" in ln for ln in bad) and any("spearman P5_worst_group" in ln for ln in bad)


# --------------------------------------------------------------------------
# macros and wiring
# --------------------------------------------------------------------------


def test_macros_follow_the_rows(tmp_path):
    rows = s4x_rows() + warrant_rows()
    rows += _registered(warrant_rows(), tmp_path)
    got = {}

    def add(name, value, kind, definition, how, source, script="x"):
        assert name not in got, name
        got[name] = (value, kind)

    S.macros(rows, add)
    assert all(re.fullmatch(r"[A-Za-z]+", k) for k in got)
    assert got["sxTcmaePrimDiff"][0] == pytest.approx(0.007) and got["sxTcmaePrimDiff"][1] == "s3"
    assert got["sxTcmaePrimFoldsPos"] == (4, "int")
    assert got["sxTcmaePrimLow"][0] > 0 > got["sxTcmaePrimFoldLow"][0]
    assert got["sxSigregPrimDiff"][0] is None and got["sxSigregCoHolm"][0] is None   # no sigreg rows
    assert got["sxHolmTests"][0] == 16
    assert got["warrantRhoNearNormal"][0] == pytest.approx(1.0)
    assert got["warrantTauWorstCorruption"][0] == pytest.approx(-1.0)
    assert got["warrantNConfigs"][0] == N


def test_tables_are_wired_by_name():
    assert set(S.TABLES) == {"tab_s4x", "tab_warrant"}
    assert all(callable(fn) for fn in S.TABLES.values())
