"""S1.9 provenance-clean frames, L2 P3/P5, patient-cluster intervals (``src/compass/provenance_frames.py``),
their backfill and their read-out, on a synthetic world with repeat exams per patient."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from src.compass import duration as D
from src.compass import p2_near_normal
from src.compass import provenance_frames as P
from src.eval import metrics as M
from src.eval import registry as R
from src.eval.report import metric_with_ci

N_BOOT = 20
PERM = 20
KW = dict(n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM)


def synthetic_fold(n_patients=15000, seed=0, max_exams=4):
    """One reporting fold: patients with 1..max_exams records, a patient-level score effect."""
    rng = np.random.default_rng(seed)
    src_p = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n_patients, p=[0.85, 0.03, 0.12])
    lab_p = np.where(src_p == "SaMi-Trop", 1, np.where(src_p == "PTB-XL", 0, (rng.random(n_patients) < 0.015)))
    eff_p = rng.standard_normal(n_patients)
    age_p = rng.choice(["<40", "40-60", ">60"], size=n_patients)
    sex_p = rng.choice(["Male", "Female"], size=n_patients)
    n_ex = np.where(src_p == "CODE-15%", rng.integers(1, max_exams + 1, size=n_patients), 1)
    pid = np.repeat(np.arange(n_patients), n_ex)
    n = len(pid)
    source, label = src_p[pid], lab_p[pid].astype(float)
    duration = np.where(source == "PTB-XL", 10.0, rng.choice([7.34, 10.24], size=n, p=[0.6, 0.4]))
    six = np.where(rng.random(n) < 0.7, 1.0, 0.0)
    six[source == "SaMi-Trop"] = np.nan
    normal_ecg = np.where(rng.random(n) < 0.4, 1.0, 0.0)
    score = (0.6 * rng.standard_normal(n) + eff_p[pid] + 2.0 * label + 1.0 * ((label == 1) & (six == 0.0))
             + 1.5 * (source == "SaMi-Trop") - 1.0 * (source == "PTB-XL"))
    return pd.DataFrame({
        "record": [f"r{i}" for i in range(n)], "patient_key": [f"p{i}" for i in pid], "source": source,
        "label": label.astype(int), "score": score, "near_normal_six": six, "normal_ecg": normal_ecg,
        "age_band": age_p[pid], "sex": sex_p[pid], "fs": np.where(source == "PTB-XL", 500, 400),
        "duration_s": duration, "outer_fold": 0, "inner_fold": -1,
    })


@pytest.fixture(scope="module")
def fold():
    return synthetic_fold()


def _long(df):
    return df[D.long_mask(df)].reset_index(drop=True)


# --- (a) CODE-only near-normal frames -------------------------------------------------


def test_code_frame_is_code_only_and_is_duration_summarise(fold):
    res = P.code_near_normal_sets(fold, seed=3, **KW)
    assert set(res) == {"L2_P2n_code_near_normal"}        # six-label variant would duplicate L2_P2_near_normal
    long = _long(fold)
    part = p2_near_normal.partition(long, "normal_ecg")
    pos = part.near_normal_pos & (long["source"].to_numpy() == "CODE-15%")
    neg = (long["label"].to_numpy() == 0) & (long["source"].to_numpy() == "CODE-15%")
    cons = D.construct(long, pos, neg)
    assert cons.n_pos == int(pos.sum()) < int(part.near_normal_pos.sum())
    ref = D.summarise(long, cons, "x", frame_seed=D.set_seed(3, "L2_P2n_code_near_normal"), seed=3, **KW)
    got = res["L2_P2n_code_near_normal"]
    assert [(r.metric, r.value, r.ci_low, r.ci_high) for r in got] == [(r.metric, r.value, r.ci_low, r.ci_high)
                                                                       for r in ref]
    assert all(r.n_pos == cons.n_pos and r.n_total == cons.n_pos + cons.n_neg for r in got)
    assert abs(cons.n_pos / (cons.n_pos + cons.n_neg) - 0.02) < 1e-9
    assert "positives restricted to CODE-15%" in got[0].notes


def test_code_frame_drops_the_provenance_shortcut(fold):
    # SaMi-Trop positives score +1.5 above CODE positives: the mixed frame flatters the model
    mixed = D.l2_sets(fold, seed=0, **KW)["L2_P2n_near_normal"]
    code = P.code_near_normal_sets(fold, seed=0, **KW)["L2_P2n_code_near_normal"]
    assert code[0].value < mixed[0].value


def test_six_label_code_frame_appears_only_when_it_differs(fold):
    f = fold.copy()
    sami = np.flatnonzero((f["source"] == "SaMi-Trop").to_numpy() & D.long_mask(f))[:15]
    f.loc[sami, "near_normal_six"] = 1.0
    res = P.code_near_normal_sets(f, seed=0, **KW)
    assert "L2_P2_code_near_normal" in res
    full = D.l2_sets(f, seed=0, **KW)["L2_P2_near_normal"][0]
    assert res["L2_P2_code_near_normal"][0].n_pos == full.n_pos - 15


# --- (b) L2 P3 and P5 -------------------------------------------------------------------


def test_l2_p3_paired_arms_at_two_percent(fold):
    res = P.l2_p3_sets(fold, seed=1, n_point_subsamples=10, **KW)
    assert set(res) == {"L2_P3_hard_negatives", "L2_P3_easy_negatives", "L2_P3_gap"}
    hard = {r.metric: r for r in res["L2_P3_hard_negatives"]}
    easy = {r.metric: r for r in res["L2_P3_easy_negatives"]}
    long = _long(fold)
    n_easy = int(((long["label"] == 0) & (long["source"] == "PTB-XL")).sum())
    n_pos = min(int((long["label"] == 1).sum()), D.n_positives_supported(n_easy, 0.02))
    for arm in (hard, easy):
        assert arm["tpr_at_5"].n_pos == n_pos and arm["tpr_at_5"].n_total == n_pos + 49 * n_pos
    g = res["L2_P3_gap"][0]
    assert g.metric == "delta_tpr_at_5"
    assert g.value == pytest.approx(easy["tpr_at_5"].value - hard["tpr_at_5"].value)
    assert g.value > 0                                     # PTB-XL negatives score low: geography is easy
    assert g.ci_low < g.ci_high                            # a real interval, not one replicate
    for r in [*res["L2_P3_hard_negatives"], *res["L2_P3_easy_negatives"], g]:
        assert r.ci_low <= r.value <= r.ci_high


def test_l2_sets_ignore_short_records(fold):
    f = fold.copy()
    short = D.short_mask(f)
    f.loc[short, "score"] = f.loc[short, "score"] + 50.0
    for fn in (P.l2_p3_sets, P.l2_p5_sets, P.code_near_normal_sets):
        a, b = fn(fold, seed=2, **KW), fn(f, seed=2, **KW)
        assert {k: [r.value for r in v] for k, v in a.items()} == {k: [r.value for r in v] for k, v in b.items()}


def test_l2_p5_worst_mean_gap_and_code_negatives_only(fold):
    res = P.l2_p5_sets(fold, seed=4, n_point_subsamples=10, **KW)
    w, m, g = res["L2_P5_worst_group"][0], res["L2_P5_mean_group"][0], res["L2_P5_gap"][0]
    assert w.value <= m.value and g.value == pytest.approx(m.value - w.value)
    assert w.n_pos >= 5 and abs(w.n_pos / w.n_total - 0.02) < 0.002
    name = w.extra["worst_group"]
    assert f"worst_group={name}" in w.notes and not name.startswith("unknown")   # SaMi-Trop never eligible
    assert w.extra["per_group"][name] == pytest.approx(w.value)
    f = fold.copy()
    ptb = (f["source"] == "PTB-XL").to_numpy()
    f.loc[ptb, "score"] = f.loc[ptb, "score"] + 50.0            # PTB-XL negatives play no part
    res2 = P.l2_p5_sets(f, seed=4, n_point_subsamples=10, **KW)
    assert [r.value for v in res2.values() for r in v] == [r.value for v in res.values() for r in v]


# --- (c) patient-cluster bootstrap ------------------------------------------------------


def test_cluster_resample_keeps_whole_patients():
    keys = np.array(["a", "b", "b", "c", "c", "c", "d"])
    idx = np.arange(10, 17)
    cl = P.clusters(idx, keys)
    assert cl.n == 4 and sorted(cl.sizes.tolist()) == [1, 1, 2, 3]
    rng = np.random.default_rng(0)
    owner = dict(zip(idx.tolist(), keys.tolist()))
    for _ in range(50):
        out = P.cluster_resample(cl, rng)
        assert set(out.tolist()) <= set(idx.tolist())
        counts = pd.Series([owner[i] for i in out]).value_counts()
        size = pd.Series(keys).value_counts()
        for k, c in counts.items():
            assert c % size[k] == 0                        # a patient enters with all of its records
        assert sum(c // size[k] for k, c in counts.items()) == cl.n
    assert P.cluster_resample(P.clusters(np.array([], dtype=int), np.array([])), rng).size == 0


def test_pcb_points_equal_the_record_level_points(fold):
    res = P.pcb_sets(fold, seed=5, official_point_permutations=PERM, **KW)
    assert set(res) == {"outer_fold_all_pcb", "L2_P2_near_normal_pcb"}
    lab, sc = fold["label"].to_numpy(float), fold["score"].to_numpy(float)
    for r in res["outer_fold_all_pcb"]:
        iv, _ = metric_with_ci(r.metric, lab, sc, n_bootstrap=2, point_permutations=PERM)
        assert r.value == iv.value
        assert r.n_pos == int(lab.sum()) and r.n_total == len(lab)
    ref = {r.metric: r.value for r in D.l2_sets(fold, seed=5, **KW)["L2_P2_near_normal"]}
    assert {r.metric: r.value for r in res["L2_P2_near_normal_pcb"]} == ref
    for v in res.values():
        for r in v:
            assert r.ci_low <= r.value <= r.ci_high and "patient-cluster bootstrap" in r.notes


def test_pcb_n_twins_reproduce_the_co_primary_points(fold):
    res = P.pcb_sets(fold, bases=P.PCB_PARTS["pcb_n"], seed=6, **KW)
    assert set(res) == {"L2_P2n_near_normal_pcb", "L2_P2n_code_near_normal_pcb"}
    mixed = {r.metric: r for r in D.l2_sets(fold, seed=6, **KW)["L2_P2n_near_normal"]}
    code = {r.metric: r for r in P.code_near_normal_sets(fold, seed=6, **KW)["L2_P2n_code_near_normal"]}
    for name, ref in (("L2_P2n_near_normal_pcb", mixed), ("L2_P2n_code_near_normal_pcb", code)):
        got = {r.metric: r for r in res[name]}
        assert {m: r.value for m, r in got.items()} == {m: r.value for m, r in ref.items()}
        for m, r in got.items():
            assert (r.n_pos, r.n_total) == (ref[m].n_pos, ref[m].n_total)
            assert r.ci_low <= r.value <= r.ci_high and "patient-cluster bootstrap" in r.notes
    # the CODE-only twin clusters CODE patients only (SaMi-Trop has one record per patient here)
    assert res["L2_P2n_code_near_normal_pcb"][0].extra["n_patients_pos"] < code["tpr_at_5"].n_pos
    assert "positives restricted to CODE-15%" in res["L2_P2n_code_near_normal_pcb"][0].notes


def test_pcb_code_twin_exists_exactly_when_the_code_frame_does(fold):
    f = fold[fold["source"] != "SaMi-Trop"].reset_index(drop=True)   # no non-CODE positive left
    assert "L2_P2n_code_near_normal" not in P.code_near_normal_sets(f, seed=0, **KW)
    assert set(P.pcb_sets(f, bases=P.PCB_PARTS["pcb_n"], seed=0, **KW)) == {"L2_P2n_near_normal_pcb"}
    with pytest.raises(ValueError, match="no patient-cluster twin"):
        P.pcb_sets(fold, bases=("L2_hard",))


def test_parts_partition_the_eval_sets():
    assert P.PARTS == ("code", "P3", "P5", "pcb", "pcb_n")
    flat = [s for v in P.PART_SETS.values() for s in v]
    assert len(flat) == len(set(flat)) and set(flat) == set(P.EVAL_SETS)
    assert set(P.PCB_BASES) == {"outer_fold_all", "L2_P2_near_normal", "L2_P2n_near_normal",
                                "L2_P2n_code_near_normal"}


def _dup_frame(copies, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    lab = (rng.random(n) < 0.05).astype(int)
    sc = rng.standard_normal(n) + 1.5 * lab
    df = pd.DataFrame({"label": np.repeat(lab, copies), "score": np.repeat(sc, copies),
                       "patient_key": np.repeat([f"p{i}" for i in range(n)], copies)})
    return df


def test_pcb_widens_with_correlated_repeat_exams():
    def widths(copies):
        df = _dup_frame(copies)
        pcb = {r.metric: r.ci_high - r.ci_low for r in P.pcb_frame(df, "x_pcb", n_bootstrap=300, seed=1,
                                                                    point_permutations=1)}
        rec = {}
        for m in ("tpr_at_5", "auroc"):
            iv, _ = metric_with_ci(m, df["label"].to_numpy(float), df["score"].to_numpy(float), n_bootstrap=300,
                                   seed=1, point_permutations=1, ci_permutations=1)
            rec[m] = iv.ci_high - iv.ci_low
        return {m: pcb[m] / rec[m] for m in rec}

    single, quad = widths(1), widths(4)
    for m in ("tpr_at_5", "auroc"):
        assert 0.75 < single[m] < 1.35                     # singleton clusters: the record-level bootstrap
        assert quad[m] > 1.5                               # 4 identical exams per patient: ~2x wider


def test_pcb_requires_patient_keys(fold):
    with pytest.raises(ValueError, match="patient_key"):
        P.pcb_frame(fold.drop(columns=["patient_key"]), "outer_fold_all_pcb", n_bootstrap=2)


def test_provenance_sets_names_and_parts(fold):
    res = P.provenance_sets(fold, seed=0, official_point_permutations=PERM, **KW)
    assert set(res) <= set(P.EVAL_SETS)
    assert {"L2_P2n_code_near_normal", "L2_P3_gap", "L2_P5_worst_group", "outer_fold_all_pcb",
            "L2_P2_near_normal_pcb", "L2_P2n_near_normal_pcb", "L2_P2n_code_near_normal_pcb"} <= set(res)
    assert set(P.provenance_sets(fold, parts=("pcb_n",), seed=0, **KW)) == {
        "L2_P2n_near_normal_pcb", "L2_P2n_code_near_normal_pcb"}
    assert set(P.provenance_sets(fold, parts=("P3",), seed=0, **KW)) == {
        "L2_P3_hard_negatives", "L2_P3_easy_negatives", "L2_P3_gap"}
    with pytest.raises(ValueError):
        P.provenance_sets(fold, parts=("nope",))


# --- backfill -------------------------------------------------------------------------------


RUNS = {"anchor_rebaseline_f0_s1": dict(policy="any_positive", beta=1.0, split="outer_fold_0"),
        "own_inner3_anchor_good_disco_f0_s2": dict(policy="any_positive", beta=1.0, split="outer_fold_0_inner3"),
        "tta_anchor_rebaseline_f0_s0": dict(policy="any_positive", beta=1.0, split="outer_fold_0")}


def _make_runs(tmp_path, fold):
    runs = tmp_path / "runs"
    meta = fold[["record", "patient_key", "duration_s"]].copy()
    meta["outer_fold"] = 0
    meta.loc[meta.index % 2 == 1, "outer_fold"] = 3       # the inner run's records sit in other outer folds
    meta.to_parquet(tmp_path / "metadata.parquet", index=False)
    reg = tmp_path / "registry.jsonl"
    for run_id, s in RUNS.items():
        d = runs / run_id
        d.mkdir(parents=True)
        fold.to_parquet(d / "preds_outer_fold_all.parquet", index=False)   # carries its own outer_fold=0
        (d / "config.yaml").write_text(yaml.safe_dump({"label_policy": s["policy"]}))
        seed = int(run_id[-1])
        (d / "run.json").write_text(json.dumps({"run_id": run_id, "outer_fold": 0, "seed": seed}))
        for es in ("outer_fold_all", "L2_P2_near_normal"):
            row = dict(run_id=run_id, model=f"m_{run_id}", objective="obj", split=s["split"], seed=seed,
                       config_sha="a" * 64, provisional=False, eval_set=es, metric="tpr_at_5", beta=s["beta"],
                       value=0.4, ci_low=0.3, ci_high=0.5, git_sha="g",
                       notes=("task=S1.8 " if es.startswith("L2_") else "task=S0.1 ") + f"policy={s['policy']}")
            R.append(row, path=reg)
    return runs, reg


def test_backfill_rows_valid_tagged_and_idempotent(tmp_path, fold):
    from scripts.experiments import backfill_provenance as B

    runs, reg = _make_runs(tmp_path, fold)
    before = {d.name: sorted(p.name for p in d.iterdir()) for d in runs.iterdir()}
    argv = ["--runs-root", str(runs), "--registry", str(reg), "--metadata", str(tmp_path / "metadata.parquet"),
            "--workers", "1", "--n-bootstrap", str(N_BOOT), "--point-permutations", str(PERM),
            "--official-point-permutations", str(PERM), "--ci-permutations", "4"]
    assert B.main(argv) == 0
    rows = list(R.read(reg))
    src = {r["run_id"]: r for r in rows if r["eval_set"] == "outer_fold_all"}
    new = [r for r in rows if B.is_s19_row(r)]
    assert {r["run_id"] for r in new} == {"anchor_rebaseline_f0_s1", "own_inner3_anchor_good_disco_f0_s2"}
    assert {r["eval_set"] for r in new} == {"L2_P2n_code_near_normal", "L2_P3_hard_negatives",
                                            "L2_P3_easy_negatives", "L2_P3_gap", "L2_P5_worst_group",
                                            "L2_P5_mean_group", "L2_P5_gap", "outer_fold_all_pcb",
                                            "L2_P2_near_normal_pcb", "L2_P2n_near_normal_pcb",
                                            "L2_P2n_code_near_normal_pcb"}
    for r in new:
        s = src[r["run_id"]]
        for key in ("model", "objective", "split", "seed", "config_sha", "provisional", "beta"):
            assert r.get(key) == s.get(key), key
        assert r["notes"].startswith("task=S1.9 policy=any_positive backfill=1")
        tag = r["notes"].split(";")[0]
        assert tag.endswith(" part=pcb_n") == (r["eval_set"] in P.PART_SETS["pcb_n"])
        assert r["ci_low"] <= r["value"] <= r["ci_high"]
    n = len(rows)
    assert B.main(argv) == 0                                # second pass: nothing to do
    assert len(list(R.read(reg))) == n
    assert {d.name: sorted(p.name for p in d.iterdir()) for d in runs.iterdir()} == before
    # the S1.9 rows never become a run's identity source, and S1.8 rows are not S1.9 rows
    idx = B.registry_index(reg)
    assert idx["anchor_rebaseline_f0_s1"]["s19"] == len([r for r in new if r["run_id"] == "anchor_rebaseline_f0_s1"])
    assert len(idx["anchor_rebaseline_f0_s1"]["combos"]) == 1
    assert B.n_s19_rows(reg, "anchor_rebaseline_f0_s1") == idx["anchor_rebaseline_f0_s1"]["s19"]


def test_backfill_adds_a_missing_part_only(tmp_path, fold):
    """A run back-filled before ``pcb_n`` existed gets that part and nothing else; then nothing."""
    from scripts.experiments import backfill_provenance as B

    runs, reg = _make_runs(tmp_path, fold)
    common = ["--runs-root", str(runs), "--registry", str(reg), "--metadata", str(tmp_path / "metadata.parquet"),
              "--workers", "1", "--n-bootstrap", str(N_BOOT), "--point-permutations", str(PERM),
              "--official-point-permutations", str(PERM), "--ci-permutations", "4",
              "--only", "anchor_rebaseline_f0_s1"]
    assert B.main(common + ["--parts", "code,P3,P5,pcb"]) == 0
    first = [r for r in R.read(reg) if B.is_s19_row(r)]
    assert first and not any(r["eval_set"] in P.PART_SETS["pcb_n"] for r in first)
    jobs, skipped = B.plan(B.BD.discover(runs, ("anchor_rebaseline_f0_s1",)), B.registry_index(reg))
    assert [j["parts"] for j in jobs] == [["pcb_n"]] and not skipped
    assert B.main(common) == 0                              # default parts: only pcb_n is missing
    rows = list(R.read(reg))
    added = [r for r in rows if B.is_s19_row(r)][len(first):]
    assert {r["eval_set"] for r in added} == {"L2_P2n_near_normal_pcb", "L2_P2n_code_near_normal_pcb"}
    assert all(r["notes"].split(";")[0] == "task=S1.9 policy=any_positive backfill=1 part=pcb_n" for r in added)
    assert B.n_s19_rows(reg, "anchor_rebaseline_f0_s1", ["pcb_n"]) == len(added) == 4
    # the twins' points are the record-level frames' (computed by the same backfill, same seed)
    by = {(r["eval_set"], r["metric"]): r["value"] for r in rows if r["run_id"] == "anchor_rebaseline_f0_s1"}
    assert by[("L2_P2n_code_near_normal_pcb", "tpr_at_5")] == by[("L2_P2n_code_near_normal", "tpr_at_5")]
    n = len(rows)
    assert B.main(common) == 0
    assert len(list(R.read(reg))) == n
    with pytest.raises(ValueError, match="unknown parts"):
        B.plan([], {}, ("nope",))


def test_backfill_refuses_metadata_disagreement(tmp_path, fold):
    from scripts.experiments import backfill_provenance as B

    meta = fold[["record", "patient_key", "duration_s", "outer_fold"]].copy()
    meta.loc[3, "patient_key"] = "someone_else"
    with pytest.raises(ValueError, match="patient_key disagrees"):
        B.with_metadata(fold, meta, "x")
    out = B.with_metadata(fold.drop(columns=["patient_key"]), meta, "x")
    assert out.loc[3, "patient_key"] == "someone_else"


def test_default_families_cover_the_task_and_nothing_running(tmp_path):
    from scripts.experiments import backfill_provenance as B
    import fnmatch

    def hit(run_id):
        return any(fnmatch.fnmatch(run_id, p) for p in B.DEFAULT_ONLY)

    for rid in ("anchor_rebaseline_f3_s2", "baseline_resnet1d_f1_s0", "stmem_offshelf_anchorband_f0_s1",
                "s4x_anchorhead_tcmae_per_lead_b0_f2_s1_f2_s0", "s4x_demo_none_per_lead_b0_f4_s2_f4_s1",
                "own_outer_own_cpilot_mse_per_lead_b1_f0_s0_f0_s0", "cci_len7_demo_f2_s2", "anchor_demo_f0_s0"):
        assert hit(rid), rid
    for rid in ("s4x_anchorhead_lejepa_per_lead_b0_f0_s0_f0_s0", "s4x_anchorhead_tcmae_sigreg_per_lead_b0_f0_s0_f0_s0",
                "s4x_demo_none_per_lead_b0_e30_f0_s0_f0_s0", "anchor_dsb_f0_s0", "anchor_rebaseline_policy_exam_level_f0_s0",
                "tta_anchor_rebaseline_f0_s0"):
        assert not hit(rid), rid


# --- read-out -------------------------------------------------------------------------------


def _row(run_id, es, metric, value, lo, hi, ts="2026-10-06T00:00:00+00:00", objective="none"):
    return dict(run_id=run_id, eval_set=es, metric=metric, value=value, ci_low=lo, ci_high=hi, timestamp=ts,
                objective=objective)


def test_width_ratios_pair_runs_and_flag_point_mismatch():
    from scripts.experiments import s19_report as S19

    rows = [_row("a", "outer_fold_all", "tpr_at_5", 0.4, 0.38, 0.42),
            _row("a", "outer_fold_all_pcb", "tpr_at_5", 0.4, 0.37, 0.43),
            _row("b", "outer_fold_all", "tpr_at_5", 0.5, 0.45, 0.55),
            _row("b", "outer_fold_all_pcb", "tpr_at_5", 0.5, 0.40, 0.60),
            _row("b", "L2_P2_near_normal", "auroc", 0.7, 0.6, 0.8),
            _row("b", "L2_P2_near_normal_pcb", "auroc", 0.71, 0.55, 0.85),
            _row("c", "outer_fold_all_pcb", "tpr_at_5", 0.5, 0.40, 0.60)]       # no record-level partner
    out = S19.width_ratios(rows)
    e = out[("outer_fold_all", "tpr_at_5")]
    assert e["n"] == 2 and e["median"] == pytest.approx(np.median([1.5, 2.0])) and e["point_mismatch"] == 0
    assert out[("L2_P2_near_normal", "auroc")]["point_mismatch"] == 1
    mc = [_row("baseline_random_f0_s0", "outer_fold_all", "tpr_at_5", 0.05, 0.04, 0.06),
          _row("baseline_random_f0_s0", "outer_fold_all_pcb", "tpr_at_5", 0.052, 0.03, 0.07)]
    assert S19.width_ratios(rows + mc, exclude=S19.WIDTH_EXCLUDE)[("outer_fold_all", "tpr_at_5")]["n"] == 2
    assert S19.width_ratios(rows + mc)[("outer_fold_all", "tpr_at_5")]["point_mismatch"] == 1


def test_arm_section_reports_both_clusterings():
    from scripts.experiments import s19_report as S19

    rows = []
    for arm in ("tcmae", "none"):
        for f in range(5):
            for ps in range(3):
                for hs in range(3):
                    v = 0.2 + (0.01 * f + 0.002 * ps if arm == "tcmae" else 0.0)
                    rows.append(dict(run_id=f"s4x_anchorhead_{arm}_per_lead_b0_f{f}_s{ps}_f{f}_s{hs}",
                                     objective=arm, eval_set="L2_P2n_code_near_normal", metric="tpr_at_5",
                                     value=v, timestamp="2026-10-06T00:00:00+00:00"))
    lines = S19.arm_section(rows, ["tcmae"], metrics=[("L2_P2n_code_near_normal", "tpr_at_5")])
    row = next(ln for ln in lines if ln.startswith("| L2_P2n_code_near_normal / tpr_at_5"))
    assert "| 45 / 15 / 5 |" in row and row.count("[") == 2
    # (fold 0, pretrain seed 0) ties exactly; every fold mean is positive: the 5-fold sign-flip floor 2/32
    assert "| 3/45 | 1/15 / 0/5 |" in row and "/ 0.062 (min 0.0625) |" in row


def test_sign_flip_p_is_exact():
    from scripts.experiments import s19_report as S19

    assert S19.sign_flip_p([1.0, 1.0, 1.0]) == pytest.approx(2 / 8)
    assert S19.sign_flip_p([0.3, 0.1, 0.2, 0.4, 0.5]) == pytest.approx(2 / 32)    # 5 folds: the floor
    assert S19.sign_flip_p([0.0049, -0.0004, 0.0, 0.0102, 0.0]) == pytest.approx(0.5)
    assert S19.sign_flip_p([1.0, 0.0, 2.0]) == S19.sign_flip_p([1.0, 2.0])     # zeros change nothing
    assert S19.sign_flip_p([0.0, 0.0]) == 1.0 and S19.sign_flip_p([]) == 1.0
    # brute force on a mixed-sign vector
    x = np.array([0.3, -0.1, 0.25, 0.05, -0.2, 0.15])
    import itertools
    sums = [abs(sum(s * v for s, v in zip(sg, x))) for sg in itertools.product((1, -1), repeat=len(x))]
    assert S19.sign_flip_p(x) == pytest.approx(np.mean([t >= abs(x.sum()) - 1e-12 for t in sums]))
    with pytest.raises(ValueError):
        S19.sign_flip_p(np.ones(S19.EXACT_MAX + 1))


def test_exactness_counts_ties_at_every_level():
    from scripts.experiments import s19_report as S19

    arm, ctl = {}, {}
    for f in range(5):
        for ps in range(3):
            for hs in range(3):
                k = ("anchorhead", (f, ps), hs)
                ctl[k] = 0.2
                arm[k] = 0.2 + (0.03 if (f in (0, 3) and ps == 0 and hs == 0) else 0.0)
    ex = S19.exactness(arm, ctl, "anchorhead")
    assert (ex["n_pairs"], ex["zero_pairs"]) == (45, 43)
    assert (ex["n_clusters"], ex["zero_clusters"]) == (15, 13)
    assert (ex["n_folds"], ex["zero_folds"]) == (5, 3)
    assert ex["fold_means"] == pytest.approx([0.03 / 9, 0, 0, 0.03 / 9, 0])
    assert ex["sf_p_clustered"] == pytest.approx(0.5) and ex["sf_p_fold"] == pytest.approx(0.5)
    assert ex["sf_min_fold"] == pytest.approx(0.5)       # two non-zero folds: p can never go below 2/4
    assert S19.exactness(arm, ctl, "demo") == {"n_pairs": 0}
    lines = S19.arm_section([], ["tcmae"])                  # no rows: every cell renders
    assert all(ln.count("|") in (0, 12) for ln in lines if ln.startswith("| L2_"))


def test_headline_intervals_pair_record_and_pcb_rows():
    from scripts.experiments import s19_report as S19

    rows = [_row("anchor_rebaseline_f0_s0", "L2_P2n_code_near_normal", "tpr_at_5", 0.1, 0.05, 0.15),
            _row("anchor_rebaseline_f0_s0", "L2_P2n_code_near_normal_pcb", "tpr_at_5", 0.1, 0.0, 0.2),
            _row("anchor_rebaseline_f1_s0", "L2_P2n_code_near_normal", "tpr_at_5", 0.2, 0.15, 0.25),
            _row("anchor_rebaseline_f1_s0", "L2_P2n_code_near_normal_pcb", "tpr_at_5", 0.2, 0.12, 0.28),
            _row("other_f0_s0", "L2_P2n_code_near_normal_pcb", "tpr_at_5", 0.9, 0.0, 1.0)]
    lines = S19.headline_intervals(rows)
    row = next(ln for ln in lines if ln.startswith("| L2_P2n_code_near_normal / tpr_at_5"))
    assert row == "| L2_P2n_code_near_normal / tpr_at_5 | 2 | 0.150 | [0.100, 0.200] | [0.060, 0.240] | 1.80 |"
    assert any(ln.startswith("| outer_fold_all / auroc | 0 |") for ln in lines)
    f0 = next(ln for ln in S19.headline_intervals(rows, folds={0}) if ln.startswith("| L2_P2n_code_near_normal / tpr"))
    assert f0.startswith("| L2_P2n_code_near_normal / tpr_at_5 | 1 | 0.100 |")


def test_report_sections_run_on_registry_rows(tmp_path):
    from scripts.experiments import s19_report as S19

    reg = tmp_path / "registry.jsonl"
    rng = np.random.default_rng(0)
    for k in range(5):
        for h in range(3):
            for es in S19.ANCHOR_SETS:
                for m in S19.METRICS:
                    v = float(rng.uniform(0.1, 0.9))
                    R.append(dict(run_id=f"anchor_rebaseline_f{k}_s{h}", model="m", objective="mse_align",
                                  split=f"outer_fold_{k}", seed=h, config_sha="a" * 64, provisional=False,
                                  eval_set=es, metric=m, value=v, ci_low=v - 0.05, ci_high=v + 0.05, git_sha="g"),
                             path=reg)
    assert S19.main(["--registry", str(reg), "--arms", "tcmae"]) == 0
    lines = S19.anchor_section(list(R.read(reg)))
    assert any(re.search(r"L2_P2n_code_near_normal − L2_P2n_near_normal / tpr_at_5 .* 15 / 5", ln) for ln in lines)
