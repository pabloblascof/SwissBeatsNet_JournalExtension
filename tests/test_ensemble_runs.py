"""Score-level ensemble pseudo-runs (scripts/experiments/ensemble_runs.py; S4C_IMPROVE A2 X1, B1 X2):
alignment on records, z-score constants from the training-pool CODE-15% negatives only, one member reproduces
itself up to the affine z-map, and X1's declared spec (so its config_sha) is unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.experiments import ensemble_runs as ER  # noqa: E402


def _frames(n=400, seed=0, shift=0.0, scale=1.0):
    """A member's (scored fold, training pool) prediction frames with the run contract columns."""
    rng = np.random.default_rng(seed)
    ids = np.arange(n)

    def frame(prefix, k):
        src = np.where(ids % 5 == 0, "PTB-XL", np.where(ids % 7 == 0, "SaMi-Trop", "CODE-15%"))
        lab = np.where(src == "SaMi-Trop", 1.0, np.where(src == "PTB-XL", 0.0, (ids % 11 == 0).astype(float)))
        score = shift + scale * (rng.normal(size=n) + 1.5 * lab)
        return pd.DataFrame({"record": [f"{prefix}/{i}" for i in ids], "patient_key": [f"p{prefix}{i // 2}" for i in ids],
                             "source": src, "label": lab, "score": score, "outer_fold": k})

    return frame("test", 2), frame("train", -1)


def test_one_member_reproduces_itself_up_to_the_affine_z_map():
    t, r = _frames(shift=-3.0, scale=2.5)
    test, train, consts = ER.combine([t], [r], zscore=True)
    neg = r[(r.source == "CODE-15%") & (r.label == 0)].score.to_numpy()
    mu, sd = neg.mean(), neg.std()
    assert consts == [{"mean": pytest.approx(mu), "sd": pytest.approx(sd), "n_code_negatives": len(neg)}]
    got = test.set_index("record").score
    want = (t.set_index("record").score - mu) / sd
    assert np.allclose(got.loc[want.index].to_numpy(), want.to_numpy())
    assert np.allclose(train.set_index("record").score.loc[r.record].to_numpy(), (r.score.to_numpy() - mu) / sd)
    # the other columns are member 0's, the ranking is the member's
    assert (test.set_index("record").outer_fold == 2).all()
    raw, _, none = ER.combine([t], [r], zscore=False)
    assert none is None and np.array_equal(raw.set_index("record").score.loc[t.record].to_numpy(), t.score.to_numpy())


def test_z_constants_come_from_training_pool_code_negatives_only():
    t, r = _frames(seed=1)
    _, _, c0 = ER.combine([t], [r], zscore=True)
    # the scored fold, positives and other sources in the training pool are never read for the constants
    t2 = t.assign(score=t.score * 100 + 7)
    r2 = r.copy()
    r2.loc[(r2.source != "CODE-15%") | (r2.label == 1), "score"] += 50.0
    _, _, c1 = ER.combine([t2], [r2], zscore=True)
    assert c1 == c0
    r3 = r.copy()
    r3.loc[(r3.source == "CODE-15%") & (r3.label == 0), "score"] += 1.0
    _, _, c3 = ER.combine([t], [r3], zscore=True)
    assert c3[0]["mean"] == pytest.approx(c0[0]["mean"] + 1.0) and c3[0]["sd"] == pytest.approx(c0[0]["sd"])


def test_members_are_aligned_on_records_and_must_agree():
    (ta, ra), (tb, rb) = _frames(seed=2), _frames(seed=3, shift=1.0, scale=3.0)
    shuffled = tb.sample(frac=1.0, random_state=0)
    test, _, consts = ER.combine([ta, shuffled], [ra, rb], zscore=True)
    za = (ta.set_index("record").score - consts[0]["mean"]) / consts[0]["sd"]
    zb = (tb.set_index("record").score - consts[1]["mean"]) / consts[1]["sd"]
    assert np.allclose(test.set_index("record").score.loc[za.index], ((za + zb) / 2).to_numpy())
    with pytest.raises(ValueError, match="other records"):
        ER.combine([ta, tb.iloc[1:]], [ra, rb], zscore=False)
    with pytest.raises(ValueError, match="other labels"):
        ER.combine([ta, tb.assign(label=1.0 - tb.label)], [ra, rb], zscore=False)
    with pytest.raises(ValueError, match="other records"):
        ER.combine([ta, tb], [ra, rb.iloc[:-1]], zscore=True)
    with pytest.raises(ValueError, match="patient keys"):
        ER.combine([ta, tb.assign(patient_key="x")], [ra, rb], zscore=False)


def test_declared_members_and_run_ids():
    x1, x2 = ER.ENSEMBLES["cmens"], ER.ENSEMBLES["ens_all"]
    assert not x1.zscore and x2.zscore
    assert x2.members("inner3", 3, 1) == [
        "own_inner3_own_cpilot_mse_per_lead_b1_f3_s0_f3_s1", "own_inner3_own_m_mse_per_lead_b1_ext_s0_f3_s1",
        "own_inner3_own_mc_mse_per_lead_b1_f3_s0_f3_s1", "own_inner3_own_cm_joint_per_lead_b1_f3_s0_f3_s1"]
    assert x2.model(3) == "own_ens_all_f3"
    assert ER.ENSEMBLES["cmens_tailneg"].members("inner3", 0, 2) == [
        "own_inner3_tailneg_own_cpilot_mse_per_lead_b1_f0_s0_f0_s2", "own_inner3_tailneg_own_m_mse_per_lead_b1_ext_s0_f0_s2"]


def test_x1_spec_and_config_sha_are_the_declared_ones():
    """X1 stays the raw logit mean declared in A2: the generalised builder reproduces its recorded spec."""
    rj = REPO / "results" / "runs" / "own_outer_cmens_f0_s0" / "run.json"
    if not rj.is_file():
        pytest.skip("recorded X1 pseudo-run not on this host")
    rec = json.loads(rj.read_text())
    ens = ER.ENSEMBLES["cmens"]
    spec = ER.spec_for(ens, ens.members("outer", 0, 0), rec["spec"]["member_config_sha"])
    assert spec == rec["spec"] and ER.config_sha(spec) == rec["config_sha"]


def test_e3_on_x1_keeps_arm_m_weight_and_reduces_to_x1_with_one_seed():
    """B2: the arm M member becomes the z-scored mean of its two seeds, mapped back onto seed 0's logit scale."""
    (tc, rc), (t0, r0), (t1, r1) = _frames(seed=5), _frames(seed=6, shift=-2, scale=3), _frames(seed=7, shift=1)
    x1, _, _ = ER.combine([tc, t0], [rc, r0], zscore=False)
    same, _, k = ER.combine([tc, t0, t0], [rc, r0, r0], zscore=False, special="x1_e3")
    np.testing.assert_allclose(same.score.to_numpy(), x1.score.to_numpy(), rtol=1e-12, atol=1e-12)
    e3, _, k = ER.combine([tc, t0, t1], [rc, r0, r1], zscore=False, special="x1_e3")
    z0 = (t0.score.to_numpy() - k[1]["mean"]) / k[1]["sd"]
    z1 = (t1.score.to_numpy() - k[2]["mean"]) / k[2]["sd"]
    want = (tc.score.to_numpy() + k[1]["mean"] + k[1]["sd"] * (z0 + z1) / 2) / 2
    np.testing.assert_allclose(e3.set_index("record").score.loc[tc.record].to_numpy(), want)
    with pytest.raises(ValueError):
        ER.combine([tc, t0], [rc, r0], zscore=False, special="x1_e3")
    assert ER.ENSEMBLES["e3_m"].members("inner3", 2, 0) == [
        "own_inner3_own_m_mse_per_lead_b1_ext_s0_f2_s0", "own_inner3_own_m_mse_per_lead_b1_ext_s1_f2_s0"]
    assert ER.ENSEMBLES["cmens_aug"].members("inner3", 1, 1)[0] == "own_inner3_aug_own_cpilot_mse_per_lead_b1_f1_s0_f1_s1"


def test_e3_later_cases_pair_each_recipe_with_its_second_seed():
    assert ER.ENSEMBLES["e3_c"].members("inner3", 4, 1) == [
        "own_inner3_own_cpilot_mse_per_lead_b1_f4_s0_f4_s1", "own_inner3_own_cpilot_mse_per_lead_b1_f4_s1_f4_s1"]
    assert ER.ENSEMBLES["e3_e2"].members("inner3", 0, 0)[1] == "own_inner3_own_cm_joint_per_lead_b1_f0_s1_f0_s0"
    assert ER.ENSEMBLES["e3_e1"].members("inner3", 2, 2)[1] == "own_inner3_own_mc_mse_m1_per_lead_b1_f2_s0_f2_s2"
    assert all(ER.ENSEMBLES[n].zscore for n in ("e3_c", "e3_e2", "e3_e1", "e3_m"))


def test_b4_family_on_cmens_e1():
    """Amendment B4: C = cmens_e1 (E1 + arm M, raw) and its wave-B re-formations."""
    E = ER.ENSEMBLES
    c = E["cmens_e1"].members("inner3", 2, 1)
    assert c == ["own_inner3_own_mc_mse_per_lead_b1_f2_s0_f2_s1", "own_inner3_own_m_mse_per_lead_b1_ext_s0_f2_s1"]
    for name, var in (("cmens_e1_tailneg", "tailneg"), ("cmens_e1_aug", "aug"), ("cmens_e1_attnpool", "attnpool")):
        assert not E[name].zscore and E[name].members("inner3", 2, 1) == [
            ER.head_run("inner3", ER.e1(2), 2, 1, var), ER.head_run("inner3", ER.ARM_M, 2, 1, var)]
    assert E["cmens_e1r"].members("inner3", 3, 0) == [
        "own_inner3_own_mc_replay25_per_lead_b1_f3_s0_f3_s0", "own_inner3_own_m_mse_per_lead_b1_ext_s0_f3_s0"]
    e3 = E["e3_cmens_e1"]
    assert e3.special == "x1_e3" and e3.members("inner3", 4, 2)[0] == "own_inner3_own_mc_mse_per_lead_b1_f4_s0_f4_s2"
    # with arm M's seed 1 equal to seed 0, E3 on C reduces to C exactly
    (te, re), (tm, rm) = _frames(seed=11), _frames(seed=12, shift=-1.0, scale=2.0)
    cm, _, _ = ER.combine([te, tm], [re, rm], zscore=False)
    same, _, _ = ER.combine([te, tm, tm], [re, rm, rm], zscore=False, special="x1_e3")
    np.testing.assert_allclose(same.score.to_numpy(), cm.score.to_numpy(), rtol=1e-12, atol=1e-12)
