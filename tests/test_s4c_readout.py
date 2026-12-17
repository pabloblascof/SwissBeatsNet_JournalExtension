"""S4C wave A read-out rule (scripts/experiments/s4c_readout.py) on a synthetic registry."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.experiments import s4c_readout as S  # noqa: E402

METRICS = [S.PRIMARY, *S.GUARDS, *S.REPORT]


def _rows(gains: dict[str, dict[int, float]], guard_shift: dict[str, float] | None = None):
    """base arm C at 0.40 on every frame; variant = base + gain(fold) (+ guard shift on the guards)."""
    rows, t = [], 0
    def add(model, split, es, m, seed, v, run_id):
        nonlocal t
        t += 1
        rows.append({"model": model, "split": split, "eval_set": es, "metric": m, "seed": seed, "value": v,
                     "run_id": run_id, "timestamp": f"2026-10-12T00:00:{t:06d}"})
    for k in S.FOLDS:
        for h in S.SEEDS:
            for es, m in METRICS:
                add(S.arm_c(k), f"outer_fold_{k}_inner3", es, m, h, 0.40 + 0.001 * h, f"own_inner3_base_f{k}_s{h}")
    for name, (kind, folds, model, suf) in S.VARIANTS.items():
        g = gains.get(name, {})
        for k in folds:
            for h in S.SEEDS:
                for es, m in METRICS:
                    v = 0.40 + g.get(k, 0.0) * (1 if (es, m) == S.PRIMARY else 0)
                    if (es, m) in S.GUARDS:
                        v += (guard_shift or {}).get(name, 0.0)
                    add(model(k), f"outer_fold_{k}_inner3{suf}", es, m, h, v + 0.001 * h, f"r_{name}_{k}_{h}")
    return rows


def test_tier1_holm_and_guards():
    gains = {"E2 cm_joint": {0: 0.03, 1: 0.035, 2: 0.04, 3: 0.03, 4: 0.045},
             "H1 negcode": {0: 0.05, 1: 0.06, 2: 0.04, 3: 0.05, 4: 0.055}}
    sel = S.selection(S.Index(_rows(gains, guard_shift={"H1 negcode": -0.02})))
    assert sel["holm_complete"]
    assert sel["variants"]["E2 cm_joint"]["tier1"] and not sel["variants"]["H1 negcode"]["tier1"]  # guard fails
    assert sel["decision"]["chosen"] == "E2 cm_joint" and sel["decision"]["tier"] == 1
    # E1 is judged on folds 1-4 only
    assert sel["variants"]["E1 mc"]["primary"]["n_folds"] == 4


def test_tier2_needs_direction_p_and_guards():
    gains = {"X1 cmens": {0: 0.02, 1: 0.003, 2: 0.015, 3: 0.001, 4: -0.002}}
    sel = S.selection(S.Index(_rows(gains)))
    assert not any(v["tier1"] for v in sel["variants"].values())
    d = sel["decision"]
    assert d["tier2_candidate"] == "X1 cmens"
    assert d["tier2_checks"]["positive_folds"] == 4 and d["chosen"] == "X1 cmens" and d["tier"] == 2
    gains = {"X1 cmens": {0: 0.05, 1: -0.01, 2: 0.02, 3: -0.005, 4: 0.01}}
    sel = S.selection(S.Index(_rows(gains)))
    assert sel["decision"]["chosen"] == "base arm C"


def test_incomplete_registry_decides_nothing():
    rows = [r for r in _rows({}) if not (r["run_id"].startswith("r_E2") and "_3_" in r["run_id"])]
    sel = S.selection(S.Index(rows))
    assert sel["decision"]["chosen"] is None and not sel["holm_complete"]


def test_holm():
    adj = S.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


# --- wave B (amendments B1, B2) ---------------------------------------------------------------------------

FTW_TEST = ("encoder", S.FOLDS, lambda k: f"ftw_test_f{k}", "")


def _wave_b_rows(gains: dict[str, dict[int, float]], rbbb_base=30, rbbb_h4=30, n_top=100, comp="base arm C"):
    """Wave A with no gain (so base arm C is the comparator) plus every wave-B member's rows and the veto rows.
    ``gains[name][fold]`` is added to the member's primary."""
    rows = _rows({})
    t = len(rows)

    def add(model, split, es, m, seed, v, run_id, **kw):
        nonlocal t
        t += 1
        rows.append({"model": model, "split": split, "eval_set": es, "metric": m, "seed": seed, "value": v,
                     "run_id": run_id, "timestamp": f"2026-10-13T00:00:{t:06d}", **kw})

    fam = S.wave_b_family(comp)
    for k in S.FOLDS:
        for h in S.SEEDS:
            add(S.arm_c(k), f"outer_fold_{k}_inner3", S.VETO_SET, S.VETO_METRIC, h, rbbb_base / n_top,
                f"own_inner3_base_f{k}_s{h}", n_pos=rbbb_base, n_total=n_top)
            for name, spec in fam.items():
                if spec is None or k not in spec[1]:
                    continue
                split = f"outer_fold_{k}_inner3{spec[3]}"
                if name == "H4 tailneg":
                    add(spec[2](k), split, S.VETO_SET, S.VETO_METRIC, h, rbbb_h4 / n_top, f"h4_{k}_{h}",
                        n_pos=rbbb_h4, n_total=n_top)
                for es, m in METRICS:
                    v = 0.40 + 0.001 * h + (gains.get(name, {}).get(k, 0.0) if (es, m) == S.PRIMARY else 0.0)
                    add(spec[2](k), split, es, m, h, v, f"{name.split()[0].lower()}_{k}_{h}")
    return rows


def test_wave_b_family_by_choice():
    base = S.wave_b_family("base arm C")
    assert set(base) == {"X2 ens_all", "H4 tailneg", "H5 aug", "H6 attnpool", "E3 seed2", "FTw ft_wise"}  # no E1r
    assert base["H6 attnpool"][3] == "_c_attnpool"
    assert base["H5 aug"][3] == "_c_aug" and base["E3 seed2"][2](2) == "own_e3_c_f2"
    assert base["FTw ft_wise"][2](2) == "own_ftw_own_cpilot_mse_per_lead_b1_f2_s0" and base["FTw ft_wise"][3] == "_c_ftw"
    assert S.wave_b_family("H1 negcode")["FTw ft_wise"][3] == "_c_negcode_ftw"  # B2.1
    assert S.wave_b_family("E1 mc")["FTw ft_wise"][1] == S.E1_FOLDS
    x1 = S.wave_b_family("X1 cmens")
    assert set(x1) == {"X2 ens_all", "H4 tailneg", "H5 aug", "H6 attnpool", "E3 seed2", "E1r mc_replay25"}  # no FTw
    assert x1["H6 attnpool"][2](1) == "own_cmens_attnpool_f1"
    assert x1["H5 aug"][2](0) == "own_cmens_aug_f0" and x1["E3 seed2"][2](3) == "own_e3_x1_f3"
    assert "E1r mc_replay25" in S.wave_b_family("E0 m")
    h1, h3 = S.wave_b_family("H1 negcode"), S.wave_b_family("H3 leace")
    assert h1["H4 tailneg"][3] == "_c_negcode_tailneg" and h1["H6 attnpool"][3] == "_c_negcode_attnpool"
    assert "H6 attnpool" not in h3 and "FTw ft_wise" not in h3 and h3["H5 aug"][3] == "_c_leace_aug"
    assert any("H6" in x for x in S.not_applicable("H3 leace"))
    assert S.wave_b_folds("E1 mc")("E3 seed2") == S.E1_FOLDS and S.wave_b_folds("E0 m")("E1r mc_replay25") == S.FOLDS
    assert S.not_applicable("base arm C") and S.not_applicable("E2 cm_joint") == []


def test_wave_b_waits_for_members_run_after_the_read_out():
    rows = [r for r in _wave_b_rows({"X2 ens_all": {1: 0.03, 2: 0.035, 3: 0.04, 4: 0.03}})
            if not str(r["model"]).startswith("own_ftw_")]  # FTw runs only after the read-out
    idx = S.Index(rows)
    wb = S.wave_b(idx, S.selection(idx))
    assert wb["comparator"] == "base arm C" and not wb["variants"]["FTw ft_wise"]["complete"]
    assert not wb["holm_complete"] and wb["decision"]["chosen"] is None
    wb = S.wave_b(idx, {"decision": {"chosen": "H2 codeonly", "combination_needed": False}})
    assert not wb["variants"]["FTw ft_wise"]["complete"] and wb["decision"]["chosen"] is None  # runs after release


def test_wave_b_comparator_folds_and_tiers(monkeypatch):
    monkeypatch.setattr(S, "FTW_ON", {"base arm C": FTW_TEST})
    idx = S.Index(_wave_b_rows({"X2 ens_all": {1: 0.03, 2: 0.035, 3: 0.04, 4: 0.03}}))
    wa = S.selection(idx)
    assert wa["decision"]["chosen"] == "base arm C"
    wb = S.wave_b(idx, wa)
    assert wb["comparator"] == "base arm C" and wb["holm_complete"]
    assert wb["variants"]["X2 ens_all"]["folds"] == [1, 2, 3, 4]       # X2 contains E1
    assert wb["variants"]["H4 tailneg"]["folds"] == [0, 1, 2, 3, 4]    # H4 on arm C does not
    assert wb["decision"]["chosen"] == "X2 ens_all" and wb["decision"]["tier"] == 1
    assert wb["h4_veto"]["veto"] is False
    # Holm over the wave-B members read: five here (E1r is not applicable on base arm C)
    assert {k for k, v in wb["variants"].items() if v["holm_p"] is not None} == {
        "X2 ens_all", "H4 tailneg", "H5 aug", "H6 attnpool", "E3 seed2", "FTw ft_wise"}


def test_wave_b_veto_removes_h4(monkeypatch):
    monkeypatch.setattr(S, "FTW_ON", {"base arm C": FTW_TEST})
    h4 = {"H4 tailneg": {0: 0.03, 1: 0.035, 2: 0.04, 3: 0.03, 4: 0.045}}
    idx = S.Index(_wave_b_rows(h4, rbbb_base=40, rbbb_h4=31))
    ok = S.wave_b(idx, S.selection(idx))
    assert ok["h4_veto"]["veto"] is False and ok["decision"]["chosen"] == "H4 tailneg"   # 31 >= 0.75 * 40
    idx = S.Index(_wave_b_rows(h4, rbbb_base=40, rbbb_h4=29))                           # 29 < 30: vetoed
    wb = S.wave_b(idx, S.selection(idx))
    assert wb["h4_veto"]["veto"] is True and wb["variants"]["H4 tailneg"]["vetoed"]
    assert not wb["variants"]["H4 tailneg"]["tier1"] and wb["decision"]["chosen"] == "base arm C"


def test_wave_b_combination_step_and_missing_veto_rows(monkeypatch):
    monkeypatch.setattr(S, "FTW_ON", {"base arm C": FTW_TEST})
    g = {0: 0.03, 1: 0.035, 2: 0.04, 3: 0.03, 4: 0.045}
    idx = S.Index(_wave_b_rows({"H5 aug": g, "E3 seed2": g}))
    wb = S.wave_b(idx, S.selection(idx))
    assert set(wb["decision"]["tier1"]) == {"H5 aug", "E3 seed2"} and wb["decision"]["combination_needed"]
    rows = [r for r in _wave_b_rows({}) if not (r["eval_set"] == S.VETO_SET and r["run_id"] == "h4_2_1")]
    idx = S.Index(rows)
    wb = S.wave_b(idx, S.selection(idx))
    assert wb["h4_veto"]["veto"] is None and wb["decision"]["chosen"] is None


def test_wave_b_waits_for_wave_a():
    rows = [r for r in _wave_b_rows({}) if not (r["run_id"].startswith("r_E2") and "_3_" in r["run_id"])]
    idx = S.Index(rows)
    wb = S.wave_b(idx, S.selection(idx))
    assert wb["comparator"] is None and "waiting" in wb["status"]


def test_status_lines_carry_no_values():
    idx = S.Index(_wave_b_rows({"X2 ens_all": {1: 0.5}, "H4 tailneg": {0: 0.5}}))
    lines = S.wave_b_status(idx)
    assert lines[0] == "X2 ens_all: primary_rows=12/12 veto_rows=0/12"
    assert all("0.4" not in ln and "0.5" not in ln for ln in lines)


# --- wave A's combination step (D-084) and the B4 family on C = cmens_e1 ------------------------------------


def _add(rows, model_fn, suffix, folds, gain, tag, es_gain=None):
    """Append rows for one recipe: base level 0.40 (+0.001 * seed), ``gain[fold]`` on the primary."""
    t = len(rows)
    for k in folds:
        for h in S.SEEDS:
            for es, m in METRICS:
                t += 1
                v = 0.40 + 0.001 * h + (gain.get(k, 0.0) if (es, m) == S.PRIMARY else 0.0)
                rows.append({"model": model_fn(k), "split": f"outer_fold_{k}_inner3{suffix}", "eval_set": es,
                             "metric": m, "seed": h, "value": v, "run_id": f"{tag}_{k}_{h}",
                             "timestamp": f"2026-10-14T00:00:{t:06d}"})
    return rows


def _wave_a_e1_x1(cmens_e1_gain):
    gains = {"E1 mc": {1: 0.050, 2: 0.060, 3: 0.055, 4: 0.065},
             "X1 cmens": {0: 0.040, 1: 0.042, 2: 0.041, 3: 0.043, 4: 0.044}}
    rows = _rows(gains)
    return _add(rows, lambda k: f"own_cmens_e1_f{k}", "", (1, 2, 3, 4), {k: cmens_e1_gain for k in (1, 2, 3, 4)},
                "c1")


def test_wave_a_combination_step_resolves_the_comparator():
    idx = S.Index(_wave_a_e1_x1(0.0600))
    sel = S.selection(idx)
    assert set(sel["decision"]["tier1"]) == {"E1 mc", "X1 cmens"} and sel["decision"]["combination_needed"]
    assert S.comparator_of(sel)[0] is None  # not resolvable before the step
    c = S.combination_step(idx, sel)
    assert c["recipe"] == "cmens_e1" and c["best_single"] == "E1 mc" and c["taken"]
    assert sel["decision"]["final_choice"] == "cmens_e1" and S.comparator_of(sel)[0] == "cmens_e1"
    # below the better single qualifier (E1, mean 0.0575 on folds 1-4): the rule's own pick stands
    idx = S.Index(_wave_a_e1_x1(0.0570))
    sel = S.selection(idx)
    S.combination_step(idx, sel)
    assert not sel["combination"]["taken"] and S.comparator_of(sel)[0] == "E1 mc"


def test_b4_family_on_cmens_e1():
    fam = S.wave_b_family("cmens_e1")
    assert set(fam) == {"X2 ens_all", "H4 tailneg", "H5 aug", "H6 attnpool", "E3 seed2", "E1r mc_replay25"}
    assert fam["H4 tailneg"][2](3) == "own_cmens_e1_tailneg_f3" and fam["H5 aug"][2](1) == "own_cmens_e1_aug_f1"
    assert fam["H6 attnpool"][2](2) == "own_cmens_e1_attnpool_f2" and fam["E3 seed2"][2](4) == "own_e3_cmens_e1_f4"
    assert fam["E1r mc_replay25"][2](1) == "own_cmens_e1r_f1"
    assert all(spec[1] == S.E1_FOLDS for spec in fam.values())
    folds_for = S.wave_b_folds("cmens_e1")
    assert all(folds_for(n) == S.E1_FOLDS for n in fam)
    assert any("FTw" in x for x in S.not_applicable("cmens_e1")) and S.spec_of("cmens_e1")[2](2) == "own_cmens_e1_f2"
    # decision and combination flag on synthetic rows: two tier-1 members call for the combination step
    rows = _wave_a_e1_x1(0.0600)
    up, same = {k: 0.09 for k in (1, 2, 3, 4)}, {k: 0.06 for k in (1, 2, 3, 4)}  # C itself sits at +0.06
    for name, spec in fam.items():
        _add(rows, spec[2], spec[3], spec[1], up if name in ("H5 aug", "H6 attnpool") else same,
             f"b_{name.split()[0]}")
    for k in (1, 2, 3, 4):  # the H4 veto rows on C and on H4's re-formed ensemble
        for h in S.SEEDS:
            for model, tag in ((f"own_cmens_e1_f{k}", "c1"), (f"own_cmens_e1_tailneg_f{k}", "b_H4")):
                rows.append({"model": model, "split": f"outer_fold_{k}_inner3", "eval_set": S.VETO_SET,
                             "metric": S.VETO_METRIC, "seed": h, "value": 0.3, "run_id": f"{tag}_{k}_{h}",
                             "timestamp": "2026-10-14T01:00:00", "n_pos": 30, "n_total": 100})
    idx = S.Index(rows)
    sel = S.selection(idx)
    S.combination_step(idx, sel)
    wb = S.wave_b(idx, sel)
    assert wb["comparator"] == "cmens_e1" and wb["holm_complete"]
    assert set(wb["decision"]["tier1"]) == {"H5 aug", "H6 attnpool"}
    assert wb["decision"]["combination_needed"] and set(wb["decision"]["combination_qualifiers"]) == {
        "H5 aug", "H6 attnpool"}
    assert wb["h4_veto"]["veto"] is False
