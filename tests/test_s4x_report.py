"""The S4X read-out (scripts/experiments/s4x_report.py): pairing, clustering and verdicts."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.experiments import s4x_report as S


def _row(arm: str, head: str, pseed: int, hseed: int, eval_set: str, metric: str, value: float) -> dict:
    rid = f"{arm}_per_lead_b0_f0_s{pseed}"
    return {"run_id": f"s4x_{head}_{rid}_f0_s{hseed}", "objective": arm, "eval_set": eval_set,
            "metric": metric, "value": value, "timestamp": f"2026-09-28T00:00:0{hseed}+00:00"}


def _res(clustered_lo: float | None = None, diff: float = 0.0, n_pairs: int = 9) -> dict:
    out = {"n_pairs": n_pairs, "diff": diff}
    if clustered_lo is not None:
        out["clustered_lo"] = clustered_lo
    return out


def test_collect_keys_by_head_type_and_seeds():
    rows = [_row("tjepa", "demo", 1, 2, "L2_P2_near_normal", "tpr_at_5", 0.3),
            _row("none", "demo", 1, 2, "L2_P2_near_normal", "tpr_at_5", 0.2)]
    got = S.collect(rows, "tjepa")
    assert got[("L2_P2_near_normal", "tpr_at_5")] == {("demo", (0, 1), 2): 0.3}


def test_paired_clusters_by_pretraining_seed():
    arm = {("anchorhead", (0, p), h): 0.30 + 0.01 * p for p in range(3) for h in range(3)}
    ctl = {("anchorhead", (0, p), h): 0.30 for p in range(3) for h in range(3)}
    res = S.paired(arm, ctl, "anchorhead")
    assert res["n_pairs"] == 9 and res["n_clusters"] == 3
    assert res["diff"] == pytest.approx(0.01)
    assert res["clustered_lo"] < 0.01 < res["clustered_hi"]
    assert S.paired(arm, ctl, "demo") == {"n_pairs": 0}


def test_verdict_primary_screen_null_and_guards():
    base = {g: _res(diff=0.0) for g in S.GUARDS}
    assert S.verdict({**base, S.PRIMARY[0]: _res(0.01)}) == "WORKS"
    assert S.verdict({**base, S.PRIMARY[0]: _res(-0.02), S.SCREEN[0]: _res(0.004)}).startswith("SCREEN PASS")
    assert S.verdict({**base, S.PRIMARY[0]: _res(-0.02), S.SCREEN[1]: _res(-0.001)}) == "NULL"
    bad = {**base, S.GUARDS[0]: _res(diff=-0.02)}
    assert S.verdict({**bad, S.PRIMARY[0]: _res(0.01)}) == "PRIMARY UP BUT GUARD VIOLATED"
    assert S.verdict({**bad, S.PRIMARY[0]: _res(-0.02), S.SCREEN[0]: _res(0.01)}) == "SCREEN UP BUT GUARD VIOLATED"
    assert S.verdict({g: _res(diff=0.0) for g in S.GUARDS}).startswith("INCOMPLETE")


def test_report_runs_on_a_small_registry(tmp_path, monkeypatch):
    rows = []
    for arm, bump in (("tjepa", 0.02), ("none", 0.0)):
        for p in range(3):
            for h in range(3):
                for es, met in S.PRIMARY + S.SCREEN + S.GUARDS:
                    rows.append(_row(arm, "anchorhead", p, h, es, met, 0.3 + bump + 0.001 * p))
    monkeypatch.setattr(S, "read", lambda path=None: iter(rows))
    text = S.report(["tjepa"], registry=tmp_path / "unused.jsonl")
    assert "tjepa vs none — anchorhead" in text and "WORKS" in text
    assert "demo" in text and "INCOMPLETE" in text  # no demo rows at all
    json.dumps(text)  # plain text, serialisable


def test_clusters_are_fold_and_seed():
    rows = [_row("tcmae", "demo", p, h, "L2_P2_near_normal", "tpr_at_5", 0.3) for p in range(3) for h in range(3)]
    rows += [dict(r, run_id=r["run_id"].replace("_f0_s", "_f1_s")) for r in rows]
    got = S.collect(rows, "tcmae")[("L2_P2_near_normal", "tpr_at_5")]
    assert len({k[1] for k in got}) == 6


# --------------------------------------------------------------------------- D-052 sensitivity statistics


def _five_fold(arm: str, bump_by_fold: dict[int, float], head: str = "anchorhead", folds=range(5),
               seeds=range(3), hseeds=range(3), sets=None) -> list[dict]:
    """Rows of a stage-2 arm: per (fold, pretraining seed, head seed) a value 0.3 + bump(fold) + noise(seed)."""
    rows = []
    for k in folds:
        for p in seeds:
            for h in hseeds:
                for es, met in sets or (S.PRIMARY + S.SCREEN + S.GUARDS):
                    v = 0.3 + bump_by_fold.get(k, 0.0) + 0.001 * p * (k + 1)
                    rows.append({"run_id": f"s4x_{head}_{arm}_per_lead_b0_f{k}_s{p}_f{k}_s{h}", "objective": arm,
                                 "eval_set": es, "metric": met, "value": v,
                                 "timestamp": f"2026-10-0{1 + h}T00:00:00+00:00"})
    return rows


def test_paired_fold_interval_and_p_values_match_hand_computation():
    from scipy import stats

    bump = {0: 0.012, 1: -0.004, 2: 0.006, 3: 0.007, 4: 0.014}
    arm = S.collect(_five_fold("tcmae", bump), "tcmae")[S.PRIMARY[0]]
    ctl = S.collect(_five_fold("none", {}), "none")[S.PRIMARY[0]]
    res = S.paired(arm, ctl, "anchorhead")
    assert res["n_pairs"] == 45 and res["n_clusters"] == 15 and res["n_folds"] == 5
    fold_means = np.array([bump[k] for k in range(5)])
    t = stats.ttest_1samp(fold_means, 0.0)
    half = stats.t.ppf(0.975, 4) * fold_means.std(ddof=1) / np.sqrt(5)
    assert res["fold_diff"] == pytest.approx(fold_means.mean())
    assert res["fold_lo"] == pytest.approx(fold_means.mean() - half)
    assert res["fold_hi"] == pytest.approx(fold_means.mean() + half)
    assert res["p_fold"] == pytest.approx(t.pvalue)
    # p of the pre-declared clustering: the 15 (fold, seed) cluster means
    clusters = np.array([bump[k] for k in range(5) for _p in range(3)])
    assert res["p_clustered"] == pytest.approx(stats.ttest_1samp(clusters, 0.0).pvalue)
    # the fold interval is wider here: the between-fold component is not averaged over seeds
    assert res["fold_hi"] - res["fold_lo"] > res["clustered_hi"] - res["clustered_lo"]
    # p < 0.05 exactly when the 95% interval excludes 0, at both levels
    assert (res["p_clustered"] < 0.05) == (res["clustered_lo"] > 0 or res["clustered_hi"] < 0)
    assert (res["p_fold"] < 0.05) == (res["fold_lo"] > 0 or res["fold_hi"] < 0)


def test_paired_keeps_its_pre_declared_fields_and_degenerate_cases():
    arm = {("anchorhead", (0, p), h): 0.30 + 0.01 * p for p in range(3) for h in range(3)}
    ctl = {("anchorhead", (0, p), h): 0.30 for p in range(3) for h in range(3)}
    res = S.paired(arm, ctl, "anchorhead")
    assert {"n_pairs", "n_clusters", "arm", "control", "diff", "clustered_lo", "clustered_hi", "boot_lo",
            "boot_hi"} <= set(res)
    assert res["n_folds"] == 1 and "fold_lo" not in res and "p_fold" not in res  # one fold: no fold interval
    zero = S.paired(ctl, ctl, "anchorhead")
    assert zero["diff"] == 0 and zero["p_clustered"] == 1.0  # all-zero differences
    # head-only arms: the cluster is the fold, so both clusterings coincide
    a = {("pair", k, h): 0.3 + 0.002 * k + 0.001 * h for k in range(5) for h in range(3)}
    c = {("pair", k, h): 0.3 for k in range(5) for h in range(3)}
    r = S.paired(a, c, "pair")
    assert r["n_folds"] == r["n_clusters"] == 5
    assert (r["fold_lo"], r["fold_hi"], r["p_fold"]) == pytest.approx(
        (r["clustered_lo"], r["clustered_hi"], r["p_clustered"]))


def test_holm_matches_hand_computation_and_bounds_missing_members():
    adj = S.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    # sorted d .005*4=.02, a .01*3=.03, c .03*2=.06, b max(.06, .04*1)=.06
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})
    assert S.holm({"a": 0.5, "b": 0.6}) == pytest.approx({"a": 1.0, "b": 1.0})  # capped at 1
    # a declared member without a p-value enters at 1 and gets no adjusted value; never lowers the others
    with_gap = S.holm({"a": 0.01, "b": 0.02}, family=["a", "b", "c"])
    assert with_gap == pytest.approx({"a": 0.03, "b": 0.04})
    for pc in (0.0, 0.005, 0.015, 0.5, 1.0):
        full = S.holm({"a": 0.01, "b": 0.02, "c": pc})
        assert full["a"] <= with_gap["a"] + 1e-12 and full["b"] <= with_gap["b"] + 1e-12
    assert S.holm({"a": 0.01, "b": None}, family=["a", "b"]) == pytest.approx({"a": 0.02})
    with pytest.raises(ValueError):
        S.holm({"z": 0.01}, family=["a"])


def test_guards_fail_closed_when_rows_are_missing():
    base = {g: _res(diff=0.0) for g in S.GUARDS}
    no_guard = {g: v for g, v in base.items() if g != S.GUARDS[1]}
    assert S.verdict({**no_guard, S.PRIMARY[0]: _res(0.01)}).startswith("GUARD MISSING")
    assert "P5_worst_group" in S.verdict({**no_guard, S.PRIMARY[0]: _res(0.01)})
    empty_guard = {**base, S.GUARDS[2]: {"n_pairs": 0}}  # paired() of an endpoint with no pair
    assert S.verdict({**empty_guard, S.PRIMARY[1]: _res(0.01)}).startswith("GUARD MISSING")
    assert S.verdict({**no_guard, S.PRIMARY[0]: _res(-0.02), S.SCREEN[0]: _res(0.01)}).startswith("GUARD MISSING")
    assert S.verdict({S.PRIMARY[0]: _res(0.01)}).startswith("GUARD MISSING")  # no guard at all
    # a breached guard takes precedence over a missing one; a NULL stays NULL
    bad = {**no_guard, S.GUARDS[0]: _res(diff=-0.02)}
    assert S.verdict({**bad, S.PRIMARY[0]: _res(0.01)}) == "PRIMARY UP BUT GUARD VIOLATED"
    assert S.verdict({**no_guard, S.PRIMARY[0]: _res(-0.02)}) == "NULL"
    assert S.verdict({**base, S.PRIMARY[0]: _res(0.01)}) == "WORKS"  # unchanged when guards are present


def test_coverage_counts_expected_and_present_pairs_per_fold():
    ctl = S.collect(_five_fold("none", {}), "none")
    arm = S.collect(_five_fold("tcmae", {k: 0.01 for k in range(5)}), "tcmae")
    cov = S.coverage(arm, ctl, "anchorhead")
    assert cov["complete"] and cov["present"] == cov["expected"] == 45
    assert cov["per_fold"] == {k: (9, 9) for k in range(5)}
    # fold 4 in flight: three runs of the arm, one of which has written only some endpoints
    rows = [r for r in _five_fold("tcmae", {}) if not ("_f4_s" in r["run_id"] and not r["run_id"].endswith("f4_s0"))]
    rows = [r for r in rows if not (r["run_id"].endswith("_f4_s2_f4_s0") and r["eval_set"] == "L2_hard")]
    cov = S.coverage(S.collect(rows, "tcmae"), ctl, "anchorhead")
    assert not cov["complete"] and cov["per_fold"][4] == (2, 9) and cov["present"] == 38
    assert cov["missing_by_metric"][("L2_hard", "tpr_at_5")] == 7
    assert cov["missing_by_metric"][S.PRIMARY[0]] == 6
    # an arm run without its control run is unpaired too (the control is the one in flight)
    short_ctl = S.collect([r for r in _five_fold("none", {}) if "_f0_s0_f0_s0" not in r["run_id"]], "none")
    cov = S.coverage(arm, short_ctl, "anchorhead")
    assert not cov["complete"] and cov["per_fold"][0] == (8, 9)
    # an endpoint with no row on either side is reported, not counted (the verdict handles a missing guard)
    sets = [m for m in S.DECISIVE if m != S.GUARDS[1]]
    cov = S.coverage(S.collect(_five_fold("tcmae", {}, sets=sets), "tcmae"),
                     S.collect(_five_fold("none", {}, sets=sets), "none"), "anchorhead")
    assert cov["complete"] and cov["absent"] == [S.GUARDS[1]]
    assert not S.coverage({}, {}, "anchorhead")["complete"]


def test_report_refuses_verdicts_on_incomplete_reads_and_adjusts_over_the_family(tmp_path, monkeypatch):
    rows = _five_fold("none", {}) + _five_fold("none", {}, head="demo")
    rows += _five_fold("tcmae", {k: 0.01 + 0.002 * k for k in range(5)})
    rows += _five_fold("tcmae", {k: 0.01 + 0.002 * k for k in range(5)}, head="demo")
    late = _five_fold("lejepa", {k: 0.02 for k in range(5)}) + _five_fold("lejepa", {k: 0.02 for k in range(5)}, head="demo")
    rows += [r for r in late if "_f4_" not in r["run_id"]]  # lejepa fold 4 not yet run: would read WORKS
    monkeypatch.setattr(S, "read", lambda path=None: iter(rows))
    text = S.report(["tcmae", "lejepa"], registry=tmp_path / "unused.jsonl")
    assert "tcmae vs none — anchorhead  → **WORKS**" in text and "tcmae vs none — demo  → **WORKS**" in text
    assert "lejepa vs none — anchorhead  → **INCOMPLETE (36/45 pairs)**" in text
    assert "lejepa vs none — anchorhead  → **WORKS" not in text
    assert "f4 0/9" in text and "INCOMPLETE — verdict refused" in text
    assert "Holm family (8 tests" in text and "upper bounds: lejepa (anchorhead), lejepa (demo)" in text
    assert "fold-clustered 95% (folds)" in text and "| 45 / 15 | [" in text
    # restricted to the folds lejepa has, its read is complete and enters the family
    four = S.report(["tcmae", "lejepa"], registry=tmp_path / "unused.jsonl", folds={0, 1, 2, 3}, note="folds 0-3")
    assert "lejepa vs none — anchorhead  → **WORKS**" in four and "**folds 0-3**" in four
    assert "upper bounds" not in four
    # widening the family (an arm not printed) can only raise the adjusted p-values (fold column)
    def holm_of(t):
        line = next(x for x in t.splitlines() if x.startswith("| tcmae | anchorhead |") and "L2_P2_near" in x)
        return float(line.split("|")[9].split("[")[1].rstrip("] "))
    narrow = S.report(["tcmae"], registry=tmp_path / "unused.jsonl")
    wide = S.report(["tcmae"], registry=tmp_path / "unused.jsonl", family_arms=["lejepa", "normpix"])
    assert "Holm family (4 tests" in narrow and "Holm family (12 tests" in wide
    assert "lejepa vs none" not in wide and "normpix" in wide
    assert holm_of(narrow) < holm_of(wide)


def test_head_pairs_report_refuses_a_partial_arm(monkeypatch):
    rows = []
    for k in range(5):
        for h in range(3):
            for es, met in S.DECISIVE:
                rows.append({"run_id": f"anchor_rebaseline_f{k}_s{h}", "eval_set": es, "metric": met,
                             "value": 0.3, "timestamp": "2026-10-06T00:00:00+00:00"})
                if k == 0:  # the arm has fold 0 only
                    rows.append({"run_id": f"anchor_dsb_f{k}_s{h}", "eval_set": es, "metric": met,
                                 "value": 0.29, "timestamp": "2026-10-06T00:00:00+00:00"})
    monkeypatch.setattr(S, "read", lambda path=None: iter(rows))
    text = S.head_pairs_report([("anchor_dsb", "anchor_rebaseline")])
    assert "anchor_dsb vs anchor_rebaseline  → **INCOMPLETE (3/15 pairs)**" in text
    assert "anchor_dsb vs anchor_rebaseline  → **NULL**" not in text
    only = S.head_pairs_report([("anchor_dsb", "anchor_rebaseline")], folds={0})
    assert "anchor_dsb vs anchor_rebaseline  → **NULL**" in only and "3 / 1" in only


def test_cli_family_arms_and_note(tmp_path, monkeypatch):
    rows = _five_fold("none", {}) + _five_fold("tcmae", {k: 0.01 for k in range(5)})
    monkeypatch.setattr(S, "read", lambda path=None: iter(rows))
    out = tmp_path / "r.md"
    assert S.main(["--arms", "tcmae", "--family-arms", "sigreg", "--folds", "1,2,3,4", "--note", "sensitivity",
                   "--md", str(out)]) == 0
    text = out.read_text()
    assert "**sensitivity**" in text and "folds 1,2,3,4" in text and "Holm family (8 tests" in text
    assert "f0 " not in text.split("## tcmae vs none — anchorhead")[1].split("\n\n")[1]
    with pytest.raises(SystemExit):
        S.main(["--head-pairs", "a:b", "--family-arms", "x"])


def test_holm_family_is_never_labelled_pre_declared(monkeypatch):
    # No multiplicity family is in S4X_DESIGN.md or REGISTRATION.md; Holm came with D-052, after the
    # stage-1 and stage-2 read-outs. Every printed family says so, and nothing calls it pre-declared.
    arms = _five_fold("none", {}) + _five_fold("tcmae", {k: 0.01 for k in range(5)})
    heads = [{"run_id": f"{rid}_f{k}_s{h}", "eval_set": es, "metric": met, "value": v,
              "timestamp": "2026-10-06T00:00:00+00:00"}
             for k in range(5) for h in range(3) for es, met in S.DECISIVE
             for rid, v in (("anchor_rebaseline", 0.3), ("anchor_dsb", 0.29))]
    monkeypatch.setattr(S, "read", lambda path=None: iter(arms))
    by_arm = S.report(["tcmae"], family_arms=["sigreg"])
    monkeypatch.setattr(S, "read", lambda path=None: iter(heads))
    by_head = S.head_pairs_report([("anchor_dsb", "anchor_rebaseline")])
    for text in (by_arm, by_head):
        fam = next(line for line in text.splitlines() if line.startswith("Holm family ("))
        assert S.FAMILY_BASIS in fam and "post hoc" in fam and "D-052" in fam
        assert "pre-declared:" not in fam.replace("Not pre-declared:", "")
        assert "rule pre-declared in S4X_DESIGN.md" in text.splitlines()[0]
