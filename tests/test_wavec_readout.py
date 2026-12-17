"""S4C wave C (C1, D-089): the read-out's rule on a synthetic registry, the declared pseudo-runs and the stability
diagnostic's x1_e3 combination."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments import ensemble_runs as ER  # noqa: E402
from scripts.experiments import wavec_readout as WR  # noqa: E402

SETS = [WR.PRIMARY, *WR.GUARDS, WR.STABILITY, *WR.REPORTED,
        *[(c, "tpr_at_5") for c in WR.T3M_ABS]]


def _rows(levels: dict[str, float], bump=None, rbbb=None, stab=None):
    """One row per (candidate, fold, seed, set): level + a fold wiggle shared by all; RBBB counts per candidate."""
    out = []
    for name, base in levels.items():
        for k in WR.FOLDS:
            for h in WR.SEEDS:
                rid = WR.RUNS[name](k, h)
                for es, m in dict.fromkeys(SETS):
                    v = base + 0.004 * k + 0.001 * h
                    if bump is not None:
                        v += bump(name, k, es, m)
                    if (es, m) == WR.STABILITY:
                        v = (stab or {}).get(name, 0.2)
                    out.append({"run_id": rid, "eval_set": es, "metric": m, "value": v, "timestamp": "t1"})
                n = (rbbb or {}).get(name, 30)
                out.append({"run_id": rid, "eval_set": WR.VETO_SET, "metric": WR.VETO_METRIC, "value": n / 100,
                            "n_pos": n, "n_total": 100, "timestamp": "t1"})
    return out


BASE = {WR.COMPARATOR: 0.40, "W1 nlpw": 0.40, "W2 ftw2_e1": 0.40, "W4 agematch": 0.40, "W3 soup": 0.40,
        "E1 alone": 0.40}


def _gain(name_gain: dict[str, float], noise: float = 0.0):
    def f(name, k, es, m):
        g = name_gain.get(name, 0.0)
        return g + (noise * (k - 2.5) if g else 0.0) if (es, m) == WR.PRIMARY else 0.0
    return f


def test_track_a_passes_a_clear_consistent_gain_with_every_guard():
    idx = WR.RunIndex(_rows(BASE, _gain({"W1 nlpw": 0.020}, noise=0.001)))
    a = WR.track_a(idx, WR.TRACK_A)
    assert a["holm_complete"]
    w1 = a["candidates"]["W1 nlpw"]
    assert w1["primary"]["mean"] == pytest.approx(0.020) and w1["pass"]
    assert not a["candidates"]["W4 agematch"]["pass"]  # no gain
    assert a["decision"]["chosen"] == "W1 nlpw" and not a["decision"]["several_pass"]


def test_minimum_effect_folds_and_guards_each_block_a_pass():
    small = WR.track_a(WR.RunIndex(_rows(BASE, _gain({"W1 nlpw": 0.008}, noise=0.0005))), WR.TRACK_A)
    assert not small["candidates"]["W1 nlpw"]["pass"] and not small["candidates"]["W1 nlpw"]["checks"]["mean_ge_0.010"]

    def one_fold_down(name, k, es, m):
        if (es, m) == WR.PRIMARY and name == "W1 nlpw":
            return 0.03 if k != 3 else -0.002
        return 0.0
    a = WR.track_a(WR.RunIndex(_rows(BASE, one_fold_down)), WR.TRACK_A)
    assert not a["candidates"]["W1 nlpw"]["checks"]["folds_positive_4_of_4"]

    def elsa_loss(name, k, es, m):
        if name == "W1 nlpw":
            return 0.02 if (es, m) == WR.PRIMARY else (-0.02 if es == "L2m_elsa" else 0.0)
        return 0.0
    a = WR.track_a(WR.RunIndex(_rows(BASE, elsa_loss)), WR.TRACK_A)
    v = a["candidates"]["W1 nlpw"]
    assert not v["guard_ok"]["L2m_elsa:tpr_at_5"] and not v["pass"]


def test_rbbb_veto_and_stability_guard():
    rows = _rows(BASE, _gain({"W4 agematch": 0.02, "W2 ftw2_e1": 0.02}, noise=0.001),
                 rbbb={WR.COMPARATOR: 40, "W4 agematch": 29}, stab={WR.COMPARATOR: 0.20, "W2 ftw2_e1": 0.26})
    a = WR.track_a(WR.RunIndex(rows), WR.TRACK_A)
    assert a["candidates"]["W4 agematch"]["rbbb_veto"]["vetoed"] and not a["candidates"]["W4 agematch"]["pass"]
    assert a["candidates"]["W2 ftw2_e1"]["stability"]["ok"] is False and not a["candidates"]["W2 ftw2_e1"]["pass"]
    assert a["candidates"]["W1 nlpw"]["stability"] is None  # the stability guard is W2's and W5's only


def test_incomplete_family_decides_nothing_and_status_shows_counts_only(capsys):
    rows = [r for r in _rows(BASE, _gain({"W1 nlpw": 0.02})) if not r["run_id"].startswith("own_inner3_e3_cmens_e1_ftw2")]
    idx = WR.RunIndex(rows)
    a = WR.track_a(idx, WR.TRACK_A)
    assert not a["holm_complete"] and a["decision"]["chosen"] is None
    lines = WR.status(idx, WR.TRACK_A)
    assert any(l.startswith("W2 ftw2_e1:") and "decision rows 0/" in l for l in lines)
    assert not any("0.4" in l for l in lines)


def test_track_b_non_inferiority():
    def tb(name, k, es, m):
        if (es, m) != WR.PRIMARY:
            return 0.0
        return {"W3 soup": -0.003 + 0.0005 * (k - 2.5), "E1 alone": -0.012}.get(name, 0.0)
    b = WR.track_b(WR.RunIndex(_rows(BASE, tb)))
    assert b["candidates"]["W3 soup"]["noninferior"] and not b["candidates"]["E1 alone"]["noninferior"]
    assert b["decision"]["chosen"] == "W3 soup"


def test_wave_c_pseudo_runs_and_the_registered_spec():
    for name, variant in (("e3_cmens_e1_nlpw", "nlpw"), ("e3_cmens_e1_agematch", "agematch")):
        ens = ER.ENSEMBLES[name]
        assert ens.special == "x1_e3" and ens.members("inner3", 2, 1) == [
            f"own_inner3_{variant}_own_mc_mse_per_lead_b1_f2_s0_f2_s1",
            f"own_inner3_{variant}_own_m_mse_per_lead_b1_ext_s0_f2_s1",
            f"own_inner3_{variant}_own_m_mse_per_lead_b1_ext_s1_f2_s1"]
    assert ER.ENSEMBLES["e3_cmens_e1_ftw2"].members("inner3", 3, 0) == [
        "own_inner3_ftw2_own_mc_mse_per_lead_b1_f3_s0_f3_s0", "own_inner3_own_m_mse_per_lead_b1_ext_s0_f3_s0",
        "own_inner3_own_m_mse_per_lead_b1_ext_s1_f3_s0"]
    comp = ER.ENSEMBLES["e3_cmens_e1"]  # the registered comparator: members unchanged by the new field
    assert comp.member_runs is None and comp.members("inner3", 1, 2)[0] == "own_inner3_own_mc_mse_per_lead_b1_f1_s0_f1_s2"


def test_stability_combines_member_views_as_the_pseudo_run_combines_scores():
    from scripts.experiments import h5_stability as HS

    rng = np.random.default_rng(0)
    n = 50
    frames = [pd.DataFrame({"record": [f"r{i}" for i in range(n)], "patient_key": [f"p{i}" for i in range(n)],
                            "source": "CODE-15%", "label": (np.arange(n) % 7 == 0).astype(float),
                            "score": rng.normal(m, s, n)}) for m, s in ((0.2, 1.0), (-1.0, 1.5), (-0.8, 1.3))]
    test, _, consts = ER.combine(frames, frames, False, "x1_e3")
    rj = {"run_id": "x", "ensemble": "e3_cmens_e1", "zscore_constants": consts}
    got = HS.combine_views(rj, [f["score"].to_numpy() for f in frames])
    np.testing.assert_allclose(got, test.set_index("record").loc[frames[0]["record"], "score"].to_numpy(),
                               rtol=1e-12, atol=1e-12)
    raw = HS.combine_views({"run_id": "y", "ensemble": "cmens_e1", "zscore_constants": None},
                           [f["score"].to_numpy() for f in frames[:2]])
    np.testing.assert_allclose(raw, (frames[0]["score"] + frames[1]["score"]).to_numpy() / 2)
