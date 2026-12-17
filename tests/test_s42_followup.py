"""The S4.2 follow-up queue (docs/journal/S42_FOLLOWUP.md, part B): run ids, pairing names, order."""

from __future__ import annotations

import pytest

from scripts.experiments import s42_followup as F
from scripts.experiments import s4x_report as S
from src.objectives import pretrain as P


@pytest.fixture(autouse=True)
def _fold0_encoders_exist(monkeypatch):
    monkeypatch.setattr(F.W, "encoder_exists", lambda rid: True)
    monkeypatch.setattr(F.Q, "head_config", _fake_head_config)


def _fake_head_config(rid, arm, beta, demographics):  # no YAML written by the tests
    class _P:
        def __init__(self, name):
            self.name = name

        def relative_to(self, _):
            return f"configs/s4x_heads/{self.name}"

        def read_text(self):
            return f"run_name: s4x_{'demo' if demographics else 'anchorhead'}_{rid}\n"

    return _P(f"{rid}_{'demo' if demographics else 'anchorhead'}.yaml")


@pytest.mark.parametrize("arm,weight", sorted(F.ARMS.items()))
def test_run_id_matches_the_trainer(arm, weight):
    cfg = P.load_config(F.REPO / F.CONFIG, seed=2, outer_fold=3, adv_weight=weight)
    assert cfg.default_run_id() == F.rid(weight, 3, 2)
    assert F.rid(0.1, 0, 0) == "adv_synth_per_lead_b0_w0.1_dann_f0_s0"  # the existing fold-0 encoders
    assert F.rid(0.0, 1, 0) == "adv_synth_per_lead_b0_w0_dann_f1_s0"


def test_queue_order_ids_and_pairing():
    jobs = F.build()
    ids = [j["job_id"] for j in jobs]
    assert len(ids) == len(set(ids))
    pre = [j for j in jobs if j["kind"] == "pretrain"]
    assert len(pre) == 24 and jobs[:24] == pre  # every pretraining first
    assert all(j["gpu_mem_gb"] >= 24 for j in pre)
    assert {(j["cmd"][j["cmd"].index("--adv-weight") + 1]) for j in pre} == {"0.1", "0"}
    assert not any("--outer-fold" in j["cmd"] and j["cmd"][j["cmd"].index("--outer-fold") + 1] == "0" for j in pre)
    heads = [j for j in jobs if j["kind"] == "obj_head"]
    assert len(heads) == 27 * 6
    for j in heads:  # s4x_report must pair every head run with the none control of the same cluster
        m = S.HEAD_RUN.match(j["job_id"])
        assert m and S.PRE_SEED.search(m.group("rid"))
    fold0 = [j for j in jobs if "_f0_" in j["job_id"]]
    assert fold0 and all("w0.1" in j["job_id"] for j in fold0) and not any(j["kind"] == "pretrain" for j in fold0)


def test_b2_fold0_queue_is_separate():
    jobs = F.build_b2_fold0()
    assert [j["kind"] for j in jobs].count("pretrain") == 3
    assert all("w0_dann_f0" in j["job_id"] for j in jobs)
    assert all("/s42_followup_b2f0/" in j["log"] for j in jobs)
    assert not set(j["job_id"] for j in jobs) & set(j["job_id"] for j in F.build())


# ---- part A / B analysis helpers -------------------------------------------------------------------------

def test_flagged_rate_reproduces_the_official_score():
    import numpy as np
    import pandas as pd

    from scripts.experiments import s42_followup_analysis as A
    from src.compass import duration as D
    from src.eval import metrics as M

    rng = np.random.default_rng(0)
    n_pos, n_neg = 40, 4000
    df = pd.DataFrame({"label": np.r_[np.ones(n_pos), np.zeros(n_neg)], "source": "CODE-15%",
                       "score": np.r_[rng.normal(1.0, 1.0, n_pos), rng.normal(0.0, 1.0, n_neg)]})
    cons = D.construct(df, df["label"].to_numpy() == 1, df["label"].to_numpy() == 0)
    rate, point = A.flagged_rate(df, cons, 7)
    official = np.mean([M.challenge_score(df["label"].to_numpy()[i], df["score"].to_numpy()[i], num_permutations=10)
                        for i in cons.point_frames(7)])
    assert abs(point - official) < 1e-12 and abs(rate.mean() - point) < 1e-12 and len(rate) == n_pos


def test_clustered_and_rule():
    from scripts.experiments import s42_followup_analysis as A

    r = A.clustered({(0, 0): 0.02, (0, 1): 0.01, (1, 0): 0.03, (1, 1): 0.02, (2, 0): 0.0, (2, 1): 0.01})
    assert r["n"] == 6 and r["n_pos"] == 5 and r["n_zero"] == 1 and abs(r["mean"] - 0.015) < 1e-12
    assert r["lo"] < r["mean"] < r["hi"]
    real = {"n_pairs": 36, "diff": 0.02, "clustered_lo": 0.005, "fold_means": {1: .01, 2: .02, 3: -.01, 4: .03}}
    assert A.e1_verdict(real) == "REAL"
    assert A.e1_verdict(dict(real, fold_means={1: .01, 2: -.02, 3: -.01, 4: .03})) == "INCONCLUSIVE"
    assert A.e1_verdict(dict(real, clustered_lo=-0.01, diff=0.005)) == "FOLD-0 NOISE"
    assert A.e1_verdict(dict(real, clustered_lo=-0.01, diff=0.012)) == "INCONCLUSIVE"
    assert A.e1_verdict({"n_pairs": 0}) == "NO DATA"
