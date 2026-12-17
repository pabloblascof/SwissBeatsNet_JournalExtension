"""Hand-off plan of the own-encoder waiter (A7, S4_OWN_ENCODER.md)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.jobs import own_encoder_waiter as W


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "ROOT", tmp_path)
    monkeypatch.setattr(W, "LOGDIR", tmp_path / "logs")
    monkeypatch.setattr(W, "EVENTS", tmp_path / "logs" / "events")
    (tmp_path / "logs").mkdir()
    return tmp_path


def _job(tmp: Path, name: str, epochs: int = 200) -> W.Job:
    cfg = tmp / f"{name}.yaml"
    cfg.write_text(f"epochs: {epochs}\nbatch_size: 1024\n")
    j = W.Job(name, str(cfg), 0, f"run_{name}", [], 2, 900.0, ref_rps=900.0)
    (tmp / "results" / "runs" / j.run_id).mkdir(parents=True)
    return j


def _log(tmp: Path, j: W.Job, epoch: float, step: int, rps: float, n: int = 12) -> None:
    lines = [json.dumps({"epoch": epoch, "step": step, "records_per_s": rps}) for _ in range(n)]
    (tmp / "results" / "runs" / j.run_id / "train_log.jsonl").write_text("\n".join(lines) + "\n")


def test_append_gpus_file_is_ordered_unique_and_atomic(tmp_path):
    f = tmp_path / "w3.gpus"
    f.write_text("2,3\n")
    assert W.append_gpus_file(f, [0, 1, 3]) == [2, 3, 0, 1]
    assert f.read_text() == "2,3,0,1\n" and not (tmp_path / "w3.gpus.tmp").exists()
    from scripts.jobs.run_jobs import parse_gpus

    assert parse_gpus(f.read_text().strip()) == [2, 3, 0, 1]
    g = tmp_path / "new.gpus"
    assert W.append_gpus_file(g, [5]) == [5]


def test_parse_plan(sandbox):
    p = W.parse_plan(["m_none:0,1:logs/x.gpus"], ["m_none:4,5"], ["m_none:m_mse:4,5,6,7"])
    assert p["release"]["m_none"] == ([0, 1], sandbox / "logs" / "x.gpus")
    assert p["eval_gpus"]["m_none"] == [4, 5]
    assert p["widen"] == [("m_none", "m_mse", [4, 5, 6, 7])]


def test_remaining_hours(sandbox):
    j = _job(sandbox, "m_mse")
    _log(sandbox, j, epoch=100.0, step=76300, rps=900.0)
    h = W.remaining_hours(j)
    assert h == pytest.approx(100 * 763 * 1024 / 900 / 3600, rel=1e-6)


def test_apply_handoff(sandbox, monkeypatch):
    done, target = _job(sandbox, "m_none"), _job(sandbox, "m_mse")
    done.gpus, target.gpus, target.state = [0, 1, 4, 5], [6, 7], "running"
    _log(sandbox, target, epoch=150.0, step=114450, rps=900.0)  # ~12 h left
    monkeypatch.setattr(W, "alive", lambda pat: True)
    (sandbox / "logs" / "w3.gpus").write_text("2,3")
    plan = W.parse_plan(["m_none:0,1:logs/w3.gpus"], ["m_none:4,5"], ["m_none:m_mse:4,5,6,7"])
    excluded: set[int] = set()
    W.apply_handoff(done, [done, target], plan, excluded, min_hours=1.0)
    assert (sandbox / "logs" / "w3.gpus").read_text().strip() == "2,3,0,1"
    assert excluded == {0, 1} and done.gpus == [4, 5]
    assert target.relaunch_gpus == [4, 5, 6, 7]
    assert (sandbox / "results" / "runs" / target.run_id / "STOP").exists()


def test_apply_handoff_skips_widening_near_the_end(sandbox, monkeypatch):
    done, target = _job(sandbox, "m_none"), _job(sandbox, "m_mse")
    target.state = "running"
    _log(sandbox, target, epoch=199.5, step=152216, rps=900.0)
    monkeypatch.setattr(W, "alive", lambda pat: True)
    plan = W.parse_plan([], [], ["m_none:m_mse:4,5,6,7"])
    W.apply_handoff(done, [done, target], plan, set(), min_hours=1.0)
    assert target.relaunch_gpus == []
    assert not (sandbox / "results" / "runs" / target.run_id / "STOP").exists()


# --- S4C wave B, amendment B2 (D-078) --------------------------------------------------------------------


def test_wave_b_jobs_follow_the_b2_priority_order():
    names = [j.name for j in W.default_jobs()]
    first_b = names.index("e1r_f0")
    assert names.index("e1_f4") < first_b and all(names.index(f"e2_f{k}") < first_b for k in range(5))
    assert names[first_b:first_b + 18] == [*(f"e1r_f{k}" for k in range(5)), *(f"h5f_c_f{k}" for k in range(5)),
                                           "h5f_m", *(f"h6t_c_f{k}" for k in range(5)), "h6t_m",
                                           "m_mse_s1"]  # then the gated after-read-out jobs
    jobs = {j.name: j for j in W.default_jobs()}
    assert jobs["e1r_f3"].run_id == "own_mc_replay25_per_lead_b1_f3_s0" and jobs["e1r_f3"].n_gpus == 1
    m = jobs["m_mse_s1"]
    assert (m.seed, m.run_id, m.n_gpus, m.widen_max) == (1, "own_m_mse_per_lead_b1_ext_s1", 2, 8)
    assert "--inner-folds" not in m.eval_args and "0,1,2,3,4" in m.eval_args
    h = jobs["h5f_c_f2"]
    assert h.kind == "command" and "--inner-folds" in h.cmd and h.cmd[h.cmd.index("--inner-folds") + 1] == "2"
    assert "aug" in h.eval_args and "--no-outer" in h.eval_args


def test_command_jobs_finish_on_their_marker(sandbox):
    j = W.Job("h5", "", 0, "enc", [], 1, 1e9, kind="command", cmd=["true"], done_marker="m/meta.json",
              match="features_aug --encoder-id enc ")
    assert W.pattern(j) == "features_aug --encoder-id enc " and not W.finished(j)
    (sandbox / "m").mkdir()
    (sandbox / "m" / "meta.json").write_text(json.dumps({"complete": False}))
    assert not W.finished(j)
    (sandbox / "m" / "meta.json").write_text(json.dumps({"complete": True}))
    assert W.finished(j)


def test_widen_targets_keep_the_global_batch_exact(sandbox):
    cfg = sandbox / "m.yaml"
    cfg.write_text("epochs: 200\nbatch_size: 1024\nmicro_batch: 128\n")
    j = W.Job("m", str(cfg), 1, "run_m", [], 2, 900.0, widen_max=8)
    assert W.allowed_worlds(j) == [1, 2, 4, 8]
    assert W.widen_target(2, 1, 8, [1, 2, 4, 8]) == 0          # 3 GPUs is not a valid world
    assert W.widen_target(2, 2, 8, [1, 2, 4, 8]) == 4
    assert W.widen_target(2, 6, 8, [1, 2, 4, 8]) == 8
    assert W.widen_target(4, 6, 4, [1, 2, 4, 8]) == 0          # already at widen_max
    held = W.held_gpus([W.Job("a", "", 0, "a", [], 1, 1.0, state="running", gpus=[1], relaunch_gpus=[1, 6]),
                        W.Job("b", "", 0, "b", [], 1, 1.0, state="pending", gpus=[3])])
    assert held == {1, 6}


def test_after_readout_jobs_are_gated_and_ordered():
    jobs = W.default_jobs()
    names = [j.name for j in jobs]
    later = [j for j in jobs if j.gate]
    assert names.index("m_mse_s1") < min(names.index(j.name) for j in later)
    fams = {j.gate[0].rsplit("RELEASE_", 1)[1] for j in later}
    assert fams == {"E3_c", "E3_e2", "E3_e1", "H5_e1", "H5_e2", "H6_e1", "H6_e2", "FTW_c", "FTW_m", "FTW_e1",
                    "FTW_e2", "FTW_h1", "FTW_h2"}
    order = [j.gate[0].rsplit("RELEASE_", 1)[1][:2] for j in later]
    last = {f: max(i for i, x in enumerate(order) if x == f) for f in set(order)}
    first = {f: order.index(f) for f in set(order)}
    assert last["E3"] < first["H5"] and last["H5"] < first["H6"] and last["H6"] < first["FT"]
    ftw = {j.name: j for j in later if j.name.startswith("ftw_")}
    assert len(ftw) == 15 + 15 + 12 + 15 + 15 + 15
    h1 = ftw["ftw_h1_f3_s0"]
    assert h1.run_id == "own_inner3_ftw_negcode_own_cpilot_mse_per_lead_b1_f3_s0_f3_s0"
    assert h1.cmd[h1.cmd.index("--config") + 1] == "configs/finetune/ftw_negcode_own_cpilot_mse_per_lead_b1_f3_s0_f3.yaml"
    j = ftw["ftw_c_f2_s1"]
    assert j.run_id == "own_inner3_ftw_own_cpilot_mse_per_lead_b1_f2_s0_f2_s1" and not j.evaluate
    assert j.cmd[j.cmd.index("--config") + 1] == "configs/finetune/ftw_own_cpilot_mse_per_lead_b1_f2_s0_f2.yaml"
    e1 = {j.name: j for j in later}["e3c_e1_f3"]
    assert "results/runs/own_m_mse_per_lead_b1_ext_s1/encoder.pt" in e1.gate  # needs the seed-1 MIMIC encoder


def test_gate_and_cancel_files(sandbox):
    j = W.Job("ftw_x", "", 0, "rid", [], 1, 1e9, kind="command", gate=["logs/RELEASE_X"])
    assert not W.gate_open(j) and not W.waiting(j)
    (sandbox / "logs" / "RELEASE_X").write_text("")
    assert W.gate_open(j) and W.waiting(j) and not W.cancel_requested(j)
    (sandbox / "logs" / "CANCEL_ftw_x").write_text("")
    assert W.cancel_requested(j) and not W.waiting(j)
    j2 = W.Job("done_marker", "", 0, "r", [], 1, 1e9, kind="command", done_marker="m.json")
    (sandbox / "m.json").write_text(json.dumps({"run_id": "r"}))  # run.json: no "complete" key -> existence
    assert W.finished(j2)


def test_release_plan_covers_every_wave_a_choice_and_matches_the_gates():
    from scripts.experiments import s4c_readout as S
    from scripts.experiments import s4c_release as REL

    assert set(REL.PLAN) == {"base arm C", *S.VARIANTS}
    gates = {j.gate[0].rsplit("RELEASE_", 1)[1] for j in W.default_jobs() if j.gate}
    for choice, (fams, cancel, _) in REL.PLAN.items():
        assert {f for f in fams if not f.startswith("HV_")} <= gates, choice  # HV_*: the wave-B driver's
        # the seed-1 MIMIC encoder is cancelled exactly when no E3 case uses it (fold-specific choices)
        assert cancel == (choice not in ("E0 m", "E1 mc", "X1 cmens")), choice
        assert ("FTW_" in " ".join(fams)) == (choice not in ("X1 cmens", "H3 leace")), choice  # B2 item 1, B2.1


def test_h6_token_jobs_sit_between_the_h5_features_and_the_seed1_encoder():
    names = [j.name for j in W.default_jobs()]
    h6 = [n for n in names if n.startswith("h6t_") and not n.startswith(("h6t_e1", "h6t_e2"))]
    assert h6 == [*(f"h6t_c_f{k}" for k in range(5)), "h6t_m"]
    assert names.index("h5f_m") < names.index("h6t_c_f0") and names.index("h6t_m") < names.index("m_mse_s1")
    jobs = {j.name: j for j in W.default_jobs()}
    assert "--all" in jobs["h6t_m"].cmd and jobs["h6t_c_f3"].cmd[jobs["h6t_c_f3"].cmd.index("--pool-folds") + 1] == "3"
    assert jobs["h6t_m"].prelink == "features_tokens" and not jobs["h6t_m"].evaluate
