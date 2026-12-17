"""S0.6 replication control on synthetic frames.

Checks the mechanics the paper leans on: AUROC is exactly invariant to
replicating negatives; the TPR@5% budget is ``int(0.05 * N)`` with ``N``
growing in ``r`` (hand-computed case); the Challenge-recipe composition
holds prevalence exactly; bootstrap intervals are seed-deterministic and
resample originals, not copies; registry rows are valid, named per
ARCHITECTURE.md and tagged ``task=S0.6 policy=...``; and the summary JSON
only compares against published numbers when they are supplied.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.stats import norm

from src.compass import replication as REP
from src.eval import metrics as M
from src.eval import registry as R
from src.eval.report import PRED_COLUMNS, ScalarResult

N_BOOT = 12
PERM = 40


def synthetic_frame(n=600, seed=0, prevalence=0.1):
    """A fold-like predictions frame with CODE / SaMi-Trop / PTB-XL rows and a planted P2 gap."""
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.7, 0.05, 0.25])
    label = np.where(source == "SaMi-Trop", 1, np.where(source == "PTB-XL", 0,
                     (rng.random(n) < prevalence).astype(int)))
    six = np.where(rng.random(n) < 0.5, 1.0, 0.0)
    six[source == "SaMi-Trop"] = np.nan
    score = rng.standard_normal(n) + 1.5 * label + 1.0 * (label == 1) * (six == 0.0)
    return pd.DataFrame({
        "record": [f"r{i}" for i in range(n)], "patient_key": [f"p{i}" for i in range(n)],
        "source": source, "label": label.astype(int), "score": score, "near_normal_six": six,
    })


# --- budget arithmetic -------------------------------------------------------


def test_budget_hand_computed_case():
    # 10 positives, 90 negatives, r=10 -> N=910 -> int(0.05*910)=45 slots.
    assert REP.replicated_size(10, 90, 10) == 910
    assert REP.budget(910) == 45
    assert REP.budget(REP.replicated_size(10, 90, 1)) == 5
    assert REP.tpr_ceiling(10, 90, 1) == 0.5           # 5 slots for 10 positives
    assert REP.tpr_ceiling(10, 90, 10) == 1.0          # 45 slots for 10 positives
    comp = REP.plan_composition(10, 90, 10)
    assert (comp.n_total, comp.capacity, comp.slots_per_positive, comp.action) == (910, 45, 4.5, "none")


def test_tpr_changes_with_r_exactly_as_the_budget_says():
    # Negatives at j/90 (distinct), positives interleaved at 0.995 - 0.02 i.
    # r=1: N=100, capacity 5 -> top 5 = P N N P N -> 2/10.
    # r=10: N=910, capacity 45 -> P, 10xN, 10xN, P, 10xN, 10xN, P (42 rows), 3 copies of the
    # next negative fill the budget -> 3/10. Ties are only among copies of one negative.
    neg = np.arange(90) / 90.0
    pos = 0.995 - 0.02 * np.arange(10)
    frame = pd.DataFrame({"label": [1] * 10 + [0] * 90, "score": np.concatenate([pos, neg]),
                          "source": "CODE-15%"})
    r1 = REP.rescore_with_replication(frame, 1)
    r10 = REP.rescore_with_replication(frame, 10)
    assert len(r1) == 100 and len(r10) == 910
    assert M.tpr_at_5(r1.label, r1.score, num_permutations=50) == pytest.approx(0.2)
    assert M.tpr_at_5(r10.label, r10.score, num_permutations=50) == pytest.approx(0.3)
    assert r10.attrs["capacity"] == 45 and r1.attrs["capacity"] == 5


# --- rescore_with_replication ----------------------------------------------


def test_auroc_is_exactly_invariant_to_replication():
    frame = synthetic_frame()
    base = M.auroc(frame.label, frame.score)
    for r in (2, 19, 58):
        rep = REP.rescore_with_replication(frame, r)
        assert M.auroc(rep.label, rep.score) == base          # exactly, not approximately
        assert len(rep) == REP.replicated_size(int(frame.label.sum()), int((frame.label == 0).sum()), r)


def test_copies_are_identical_rows_with_provenance():
    frame = synthetic_frame(n=200)
    rep = REP.rescore_with_replication(frame, 3)
    n_pos = int(frame.label.sum())
    assert int(rep.label.sum()) == n_pos                       # positives never copied
    assert (rep.loc[rep.label == 1, "copy"] == 0).all()
    negs = rep[rep.label == 0]
    assert sorted(negs["copy"].unique()) == [0, 1, 2]
    # every negative source row appears exactly r times, with the same score each time
    counts = negs.groupby("source_row").size()
    assert (counts == 3).all()
    per_row_scores = negs.groupby("source_row")["score"].nunique()
    assert (per_row_scores == 1).all()
    assert (negs["score"].to_numpy() == frame["score"].to_numpy()[negs["source_row"].to_numpy()]).all()
    assert rep.attrs["r"] == 3 and rep.attrs["action"] == "none"
    assert rep.attrs["prevalence"] == pytest.approx(n_pos / len(rep))


def test_fixed_prevalence_follows_the_challenge_recipe():
    # 100 positives, 10000 distinct negatives, r=49, p=0.02 -> 100 distinct negatives x 49
    # = 4900 rows; prevalence 100/5000 exactly.
    comp = REP.plan_composition(100, 10000, 49, 0.02)
    assert (comp.n_pos, comp.n_distinct_neg, comp.n_neg_rows, comp.n_total) == (100, 100, 4900, 5000)
    assert comp.prevalence == pytest.approx(0.02) and comp.action == "subsampled_negatives"
    assert comp.slots_per_positive == pytest.approx(0.05 / 0.02)
    # Same slots-per-positive at every r once the prevalence is held.
    for r in (1, 19, 58):
        c = REP.plan_composition(100, 10000, r, 0.02)
        assert c.slots_per_positive == pytest.approx(2.5, abs=0.05)
    # Fold short of negatives: 100 positives, 200 negatives, r=1, p=0.02 -> positives thinned to 4.
    short = REP.plan_composition(100, 200, 1, 0.02)
    assert short.action == "thinned_positives" and short.n_pos == 4 and short.n_distinct_neg == 200
    frame = synthetic_frame(n=2000, prevalence=0.3)
    rep = REP.rescore_with_replication(frame, 19, 0.02, seed=3)
    assert rep.attrs["prevalence"] == pytest.approx(0.02, abs=2e-3)
    negs = rep[rep.label == 0]
    assert (negs.groupby("source_row").size() == 19).all()
    with pytest.raises(ValueError):
        REP.plan_composition(10, 10, 0)
    with pytest.raises(ValueError):
        REP.plan_composition(10, 10, 2, 1.5)


def test_seed_fixes_the_construction():
    frame = synthetic_frame(n=2000, prevalence=0.3)
    a = REP.rescore_with_replication(frame, 5, 0.02, seed=7)
    b = REP.rescore_with_replication(frame, 5, 0.02, seed=7)
    c = REP.rescore_with_replication(frame, 5, 0.02, seed=8)
    assert a["source_row"].tolist() == b["source_row"].tolist()
    assert a["source_row"].tolist() != c["source_row"].tolist()


def test_eval_set_names():
    assert REP.eval_set_name(1) == "REP_r1"
    assert REP.eval_set_name(48, 0.02) == "REP_r48_prev2pct"
    assert REP.eval_set_name(19, None) == "REP_r19"
    # the prevalence suffix is dot-free and cannot be confused with the P2 proxy names
    assert REP.eval_set_name(48, 0.025) == "REP_r48_prev2p5pct"
    assert "." not in REP.eval_set_name(48, 0.025)
    assert REP.eval_set_name(48, 0.02).lower() != "rep_r48_p2_gap".lower()
    assert REP.prevalence_tag(None) == "native" and REP.prevalence_tag(0.02) == "prev2pct"


# --- scoring and intervals ---------------------------------------------------


def test_score_replicated_intervals_are_deterministic_and_reflect_originals():
    frame = synthetic_frame()
    a = REP.score_replicated(frame, 4, seed=1, n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM)
    b = REP.score_replicated(frame, 4, seed=1, n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM)
    c = REP.score_replicated(frame, 4, seed=2, n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM)
    for m in ("tpr_at_5", "auroc"):
        assert (a[m].value, a[m].ci_low, a[m].ci_high) == (b[m].value, b[m].ci_low, b[m].ci_high)
        assert a[m].ci_low <= a[m].value <= a[m].ci_high
        assert a[m].n_total == REP.replicated_size(int(frame.label.sum()), int((frame.label == 0).sum()), 4)
        assert "r=4" in a[m].notes and "original negatives" in a[m].notes
    assert (a["auroc"].ci_low, a["auroc"].ci_high) != (c["auroc"].ci_low, c["auroc"].ci_high)
    assert "point permutations=%d" % PERM in a["tpr_at_5"].notes
    # The AUROC point is the fold's own AUROC (invariance), and its interval is not
    # narrowed by the copies: it matches the r=1 interval from the same seed.
    r1 = REP.score_replicated(frame, 1, seed=1, n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM)
    assert a["auroc"].value == M.auroc(frame.label, frame.score)
    assert a["auroc"].ci_low == pytest.approx(r1["auroc"].ci_low)
    assert a["auroc"].ci_high == pytest.approx(r1["auroc"].ci_high)


def test_bootstrap_resamples_originals_not_copies():
    frame = synthetic_frame(n=300)
    labels, scores = frame.label.to_numpy(float), frame.score.to_numpy(float)
    comp = REP.plan_composition(int(labels.sum()), int((labels == 0).sum()), 6)
    seen = {}

    def spy(lab, sc):
        seen["n"] = len(lab)
        seen["n_pos"] = int(lab.sum())
        # each distinct negative score appears a multiple of r times: copies are made after the draw
        _, cnt = np.unique(sc[lab == 0], return_counts=True)
        seen["multiples_of_r"] = bool((cnt % 6 == 0).all())
        return 0.5

    REP._bootstrap_source_sample(labels, scores, comp, spy, n_bootstrap=1, seed=0, n_jobs=1)
    assert seen["n"] == comp.n_total and seen["n_pos"] == comp.n_pos and seen["multiples_of_r"]
    # a replication-invariant metric is scored on the same draw without the copies
    REP._bootstrap_source_sample(labels, scores, comp, spy, n_bootstrap=1, seed=0, n_jobs=1, replicate_rows=False)
    assert seen["n"] == comp.n_pos + comp.n_distinct_neg and seen["n_pos"] == comp.n_pos


def test_auroc_bootstrap_is_unreplicated_and_equal_to_the_replicated_one():
    frame = synthetic_frame(n=400, seed=2)
    labels, scores = frame.label.to_numpy(float), frame.score.to_numpy(float)
    comp = REP.plan_composition(int(labels.sum()), int((labels == 0).sum()), 7)
    with_copies = REP._bootstrap_source_sample(labels, scores, comp, M.auroc, n_bootstrap=5, seed=3, n_jobs=1)
    without = REP._bootstrap_source_sample(labels, scores, comp, M.auroc, n_bootstrap=5, seed=3, n_jobs=1,
                                           replicate_rows=False)
    assert np.array_equal(with_copies, without)                      # exactly: same draw, r copies or not
    assert "auroc" in REP.REPLICATION_INVARIANT and "tpr_at_5" not in REP.REPLICATION_INVARIANT


def test_score_replicated_does_not_materialise_the_frame(monkeypatch):
    frame = synthetic_frame(n=300)
    called = []
    monkeypatch.setattr(REP, "rescore_with_replication", lambda *a, **k: called.append(1))
    res = REP.score_replicated(frame, 9, seed=0, n_bootstrap=3, ci_permutations=2, point_permutations=4)
    assert not called and res["auroc"].value == M.auroc(frame.label, frame.score)
    comp, p_idx, n_idx = REP.plan_index(frame, 9, None, 0)
    assert res["tpr_at_5"].n_total == comp.n_total and len(p_idx) == comp.n_pos


def test_interval_extension_note_reaches_every_row(monkeypatch):
    frame = synthetic_frame(n=1500, seed=6, prevalence=0.12)
    real = REP._interval

    def forced(reps, point):
        lo, hi, _ = real(reps, point)
        return lo, hi, "FORCED-NOTE"

    monkeypatch.setattr(REP, "_interval", forced)
    res = REP.score_replicated(frame, 3, seed=0, n_bootstrap=4, ci_permutations=2, point_permutations=4)
    assert all("FORCED-NOTE" in sc.notes for sc in res.values())
    gap = REP.within_cohort_gap(frame, 3, seed=0, n_bootstrap=4, ci_permutations=2, point_permutations=4)
    assert gap and all("FORCED-NOTE" in sc.notes for sc in gap.values())


# --- within-cohort P2 gap ------------------------------------------------------


def test_within_cohort_gap_uses_code_only_and_is_stable_across_r():
    frame = synthetic_frame(n=3000, seed=1, prevalence=0.12)
    g1 = REP.within_cohort_gap(frame, 1, seed=0, n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM)
    g48 = REP.within_cohort_gap(frame, 48, seed=0, n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM)
    a, b = g1["REP_r1_P2_gap"], g48["REP_r48_P2_gap"]
    assert a.metric == b.metric == "delta_tpr_at_5"
    assert a.value > 0 and b.value > 0                    # the planted gap survives replication
    assert a.ci_low > 0 and b.ci_low > 0                  # and its interval excludes zero at both r
    assert abs(a.value - b.value) < 0.05                  # same seed: r moves the gap by less than 0.05 here
    assert max(a.ci_low, b.ci_low) <= min(a.ci_high, b.ci_high)   # overlapping intervals
    # The planted effect: abnormal positives ~ N(2.5, 1), near-normal ~ N(1.5, 1), negatives ~ N(0, 1).
    # At r=48 the budget exceeds the positives, so each arm's TPR@5% converges to the sensitivity at
    # the negatives' 95th percentile, and the gap to their difference.
    thr = norm.ppf(0.95)
    sens_abn, sens_near = 1 - norm.cdf(thr - 2.5), 1 - norm.cdf(thr - 1.5)
    assert b.extra["r"] == 48 and REP.tpr_ceiling(b.extra["n_eq"], b.extra["n_neg"], 48) == 1.0
    assert abs(b.value - (sens_abn - sens_near)) < 0.12   # ~2.5 sd of a 126-positive proportion difference
    n_code_neg = int(((frame.source == "CODE-15%") & (frame.label == 0)).sum())
    assert b.n_total == 2 * b.extra["n_eq"] + 48 * n_code_neg
    assert "source=CODE-15%" in b.notes and "r=48" in b.notes
    # arms: TPR rows at native n_pos with an interval drawn at that n_pos (contains the point, no
    # extension note); AUROC rows invariant to r
    near1, near48 = g1["REP_r1_P2_near_normal"], g48["REP_r48_P2_near_normal"]
    abn48 = g48["REP_r48_P2_abnormal"]
    assert near1.metric == "tpr_at_5" and near1.n_pos == near48.n_pos
    assert near48.n_pos != abn48.n_pos                    # unequal arms: the case the old interval got wrong
    for arm in (near1, near48, abn48, g1["REP_r1_P2_abnormal"]):
        assert arm.ci_low <= arm.value <= arm.ci_high
        assert "did not contain" not in arm.notes and f"native n_pos={arm.n_pos}" in arm.notes
    assert abs(abn48.value - sens_abn) < 0.12 and abs(near48.value - sens_near) < 0.12
    assert g1["REP_r1_P2_near_normal__auroc"].value == g48["REP_r48_P2_near_normal__auroc"].value
    assert g1["REP_r1_P2_abnormal__auroc"].metric == "auroc"
    # SaMi-Trop / PTB-XL rows never enter
    only_ptb = frame[frame.source == "PTB-XL"]
    assert REP.within_cohort_gap(only_ptb, 1, n_bootstrap=2, point_permutations=4) == {}


# --- analysis, summary and registry ------------------------------------------


def make_run_dir(tmp_path, frame, seed=2, fold=3):
    run_dir = tmp_path / "runs" / f"mini_f{fold}_s{seed}"
    run_dir.mkdir(parents=True)
    frame.to_parquet(run_dir / "preds_outer_fold_all.parquet", index=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(dict(
        run_name="mini", model="anchor_good_disco", objective="mse_align", beta=1.0,
        label_policy="any_positive", provisional=False)))
    (run_dir / "run.json").write_text(json.dumps(dict(seed=seed, outer_fold=fold, config_sha="c" * 64)))
    return run_dir


def test_analysis_summary_and_registry_rows(tmp_path):
    frame = synthetic_frame(n=1500, seed=3, prevalence=0.12)
    run_dir = make_run_dir(tmp_path, frame)
    ctx = REP.run_context(run_dir)
    assert ctx["split"] == "outer_fold_3" and ctx["seed"] == 2 and ctx["policy"] == "any_positive"

    emitted = []
    out = REP.analysis(run_dir, r_values=(1, 5), prevalences=(None, 0.02), within_r_values=(1, 5),
                       seed=ctx["seed"], n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM,
                       native_point_permutations=2 * PERM, compare_r=5,
                       on_eval_set=lambda name, scalars: emitted.append((name, len(scalars))), verbose=False)
    res, summary = out["results"], out["summary"]
    assert set(res) >= {"REP_r1", "REP_r5", "REP_r1_prev2pct", "REP_r5_prev2pct", "REP_r1_P2_gap", "REP_r5_P2_gap",
                        "REP_r1_P2_near_normal", "REP_r5_P2_abnormal"}
    # every eval set was handed over as soon as it was done, constructions first
    assert [n for n, _ in emitted] == list(res) and emitted[0] == ("REP_r1", 2)
    assert sum(k for _, k in emitted) == sum(len(v) for v in res.values())
    assert summary["complete"] is True and summary["native_point_permutations"] == 2 * PERM
    # REP_r1 native at the official count, the others at point_permutations
    r1_tpr = [sc for sc in res["REP_r1"] if sc.metric == "tpr_at_5"][0]
    assert f"point permutations={2 * PERM}" in r1_tpr.notes
    assert f"point permutations={PERM}" in [sc for sc in res["REP_r5"] if sc.metric == "tpr_at_5"][0].notes
    assert f"point permutations={PERM}" in [sc for sc in res["REP_r1_prev2pct"] if sc.metric == "tpr_at_5"][0].notes
    assert {sc.metric for sc in res["REP_r5"]} == {"tpr_at_5", "auroc"}
    assert summary["published_comparison"] is None
    assert any("skipped" in s for s in summary["statements"])
    assert "outer_fold_all" in summary["reading_rep_r1"]
    eff = summary["replication_effect"]
    assert set(eff) == {"native", "prev2pct"}
    assert eff["native"]["capacity_r_high"] > eff["native"]["capacity_r_low"]
    assert eff["native"]["delta_auroc"] == 0.0
    assert summary["within_cohort_p2_gap"].keys() == {"r1", "r5"}
    assert len(summary["constructions"]) == 4

    reg = tmp_path / "registry.jsonl"
    rows = REP.register("mini_f3_s2", res, model=ctx["model"], objective=ctx["objective"], beta=ctx["beta"],
                        split=ctx["split"], seed=ctx["seed"], config_sha=ctx["config_sha"],
                        policy=ctx["policy"], registry_path=reg, git_sha="abc")
    read = list(R.read(reg))                              # validates every row
    assert len(read) == len(rows) > 0
    assert all(r["notes"].startswith("task=S0.6 policy=any_positive") for r in read)
    assert all(r["split"] == "outer_fold_3" and r["seed"] == 2 and "ci_low" in r for r in read)
    names = {r["eval_set"] for r in read}
    assert {"REP_r1", "REP_r5", "REP_r1_prev2pct", "REP_r5_prev2pct", "REP_r1_P2_gap", "REP_r5_P2_gap"} <= names
    assert all(r["metric"] in ("tpr_at_5", "auroc", "delta_tpr_at_5") for r in read)
    by = {(r["eval_set"], r["metric"]): r for r in read}
    assert by[("REP_r5", "auroc")]["value"] == by[("REP_r1", "auroc")]["value"]
    assert by[("REP_r5", "tpr_at_5")]["n_total"] == REP.replicated_size(int(frame.label.sum()),
                                                                          int((frame.label == 0).sum()), 5)
    # the summary file lands in the run dir
    path = REP.write_summary(run_dir, summary)
    assert path.name == REP.SUMMARY_FILE and json.loads(path.read_text())["task"] == "S0.6"


def test_summary_uses_published_numbers_only_when_given():
    frame = synthetic_frame(n=800, seed=4, prevalence=0.12)
    res = {}
    for r in (1, 5):
        res[REP.eval_set_name(r)] = list(REP.score_replicated(
            frame, r, seed=0, n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM).values())
    n_pos, n_neg = int(frame.label.sum()), int((frame.label == 0).sum())
    s0 = REP.summarise(res, n_pos=n_pos, n_neg=n_neg, r_values=(1, 5), prevalences=(None,), compare_r=5)
    assert s0["published_comparison"] is None and "native" in s0["replication_effect"]
    s1 = REP.summarise(res, n_pos=n_pos, n_neg=n_neg, r_values=(1, 5), prevalences=(None,), compare_r=5,
                       published_redsii_tpr=0.4, published_elsa_tpr=0.1)
    pc = s1["published_comparison"]
    assert pc["redsii_minus_elsa"] == pytest.approx(0.3)
    assert pc["fraction_explained_by_replication"]["native"] == pytest.approx(
        s1["replication_effect"]["native"]["delta_tpr_at_5"] / 0.3)
    assert any("% of it" in s for s in s1["statements"])
    # one published score alone is not enough
    s2 = REP.summarise(res, n_pos=n_pos, n_neg=n_neg, r_values=(1, 5), prevalences=(None,), compare_r=5,
                       published_redsii_tpr=0.4)
    assert s2["published_comparison"] is None


def test_cli_end_to_end(tmp_path, capsys):
    frame = synthetic_frame(n=1000, seed=5, prevalence=0.12)
    run_dir = make_run_dir(tmp_path, frame, seed=1, fold=0)
    reg = tmp_path / "registry.jsonl"
    rc = REP.main(["--run-id", "mini_f0_s1", "--results-root", str(tmp_path / "runs"),
                   "--registry-path", str(reg), "--r", "1", "--r", "3", "--prevalence", "none",
                   "--within-r", "-1", "--n-bootstrap", str(N_BOOT), "--ci-permutations", "4",
                   "--point-permutations", str(PERM), "--native-point-permutations", str(PERM),
                   "--compare-r", "3", "--quiet"])
    assert rc == 0
    rows = list(R.read(reg))
    assert {r["eval_set"] for r in rows} == {"REP_r1", "REP_r3"}
    assert all(r["seed"] == 1 and r["split"] == "outer_fold_0" for r in rows)
    summary = json.loads((run_dir / REP.SUMMARY_FILE).read_text())
    assert summary["run_id"] == "mini_f0_s1" and summary["policy"] == "any_positive"
    assert summary["within_cohort_p2_gap"] == {} and summary["complete"] is True
    # --no-register writes the summary but no rows
    reg2 = tmp_path / "registry2.jsonl"
    REP.main(["--run-id", "mini_f0_s1", "--results-root", str(tmp_path / "runs"), "--registry-path", str(reg2),
              "--r", "1", "--prevalence", "none", "--within-r", "-1", "--n-bootstrap", "2",
              "--ci-permutations", "2", "--point-permutations", "4", "--no-register", "--quiet"])
    assert not reg2.exists()


def test_defaults_match_the_task():
    assert REP.DEFAULT_R_VALUES == (1, 19, 48, 58)
    assert REP.DEFAULT_PREVALENCES == (None, 0.02)
    assert REP.DEFAULT_WITHIN_R_VALUES == (1, 48)
    assert REP.TASK == "S0.6"
    import inspect
    assert inspect.signature(REP.score_replicated).parameters["n_bootstrap"].default == 1000
    assert inspect.signature(REP.analysis).parameters["n_bootstrap"].default == 1000


def test_rejects_bad_frames():
    with pytest.raises(ValueError):
        REP.rescore_with_replication(pd.DataFrame({"label": [1, 0, np.nan], "score": [1.0, 0.0, 0.5]}), 2)
    with pytest.raises(ValueError):
        REP.rescore_with_replication(pd.DataFrame({"label": [1, 2], "score": [1.0, 0.0]}), 2)
    with pytest.raises(ValueError):
        REP.rescore_with_replication(pd.DataFrame({"label": [1, 1], "score": [1.0, 0.0]}), 2)


# --- the real artefact: report.PRED_COLUMNS only, six-label flag joined from metadata ---


def contract_frame_and_metadata(tmp_path, n=1500, seed=7):
    """A frame with exactly ``report.PRED_COLUMNS`` (what ``src/run.py::_pred_frame`` writes) and a
    metadata parquet carrying the definition columns for a superset of its records."""
    full = synthetic_frame(n=n, seed=seed, prevalence=0.12)
    frame = full[list(PRED_COLUMNS)].copy()
    assert list(frame.columns) == list(PRED_COLUMNS)
    extra = pd.DataFrame({"record": [f"x{i}" for i in range(50)], "near_normal_six": 1.0, "normal_ecg": 0.0})
    meta = pd.concat([full[["record", "near_normal_six"]].assign(normal_ecg=1.0 - full["near_normal_six"]), extra])
    meta_path = tmp_path / "metadata.parquet"
    meta.to_parquet(meta_path, index=False)
    return frame, full, meta_path


def test_attach_partition_columns_joins_read_only_on_record(tmp_path):
    frame, full, meta_path = contract_frame_and_metadata(tmp_path)
    before = meta_path.stat().st_mtime_ns
    out = REP.attach_partition_columns(frame, "six", meta_path)
    assert out is not None and len(out) == len(frame) and list(out["record"]) == list(frame["record"])
    assert np.array_equal(out["near_normal_six"].to_numpy(), full["near_normal_six"].to_numpy(), equal_nan=True)
    assert "normal_ecg" in out.columns and meta_path.stat().st_mtime_ns == before
    assert REP.attach_partition_columns(full, "six", meta_path) is full          # already present: untouched
    # impossible joins are a printed skip, never a raise
    assert REP.attach_partition_columns(frame, "six", tmp_path / "missing.parquet") is None
    assert REP.attach_partition_columns(frame.drop(columns=["record"]), "six", meta_path) is None
    pd.DataFrame({"record": ["a"], "other": [1.0]}).to_parquet(tmp_path / "bare.parquet", index=False)
    assert REP.attach_partition_columns(frame, "six", tmp_path / "bare.parquet") is None
    with pytest.raises(ValueError):
        REP.attach_partition_columns(frame, "seven", meta_path)


def test_within_cohort_gap_on_contract_columns(tmp_path, capsys):
    frame, full, meta_path = contract_frame_and_metadata(tmp_path, n=2000)
    joined = REP.within_cohort_gap(frame, 1, seed=0, n_bootstrap=N_BOOT, ci_permutations=4,
                                   point_permutations=PERM, metadata_path=meta_path)
    native = REP.within_cohort_gap(full, 1, seed=0, n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM)
    assert joined and joined["REP_r1_P2_gap"].value == native["REP_r1_P2_gap"].value
    # no metadata to join: skipped with a message, not a ValueError
    assert REP.within_cohort_gap(frame, 1, n_bootstrap=2, point_permutations=4,
                                 metadata_path=tmp_path / "nope.parquet") == {}
    assert "skipped" in capsys.readouterr().out


def test_analysis_and_cli_on_contract_columns_with_metadata(tmp_path, capsys):
    frame, _full, meta_path = contract_frame_and_metadata(tmp_path, n=1500)
    run_dir = make_run_dir(tmp_path, frame, seed=4, fold=1)
    out = REP.analysis(run_dir, r_values=(1, 3), prevalences=(None,), within_r_values=(1, 3), seed=4,
                       n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM,
                       native_point_permutations=PERM, compare_r=3, metadata_path=meta_path, verbose=False)
    assert {"REP_r1_P2_gap", "REP_r3_P2_gap", "REP_r3_P2_near_normal"} <= set(out["results"])
    assert out["summary"]["within_cohort_p2_gap"].keys() == {"r1", "r3"}
    reg = tmp_path / "registry.jsonl"
    rc = REP.main(["--run-id", "mini_f1_s4", "--results-root", str(tmp_path / "runs"), "--registry-path", str(reg),
                   "--metadata", str(meta_path), "--r", "1", "--r", "3", "--prevalence", "none", "--within-r", "1",
                   "--n-bootstrap", str(N_BOOT), "--ci-permutations", "4", "--point-permutations", str(PERM),
                   "--native-point-permutations", str(PERM), "--compare-r", "3", "--quiet"])
    assert rc == 0
    names = {r["eval_set"] for r in R.read(reg)}
    assert {"REP_r1", "REP_r3", "REP_r1_P2_gap", "REP_r1_P2_near_normal", "REP_r1_P2_abnormal"} <= names


def test_analysis_skips_within_cohort_up_front_when_join_is_impossible(tmp_path, capsys):
    frame, _full, _meta = contract_frame_and_metadata(tmp_path, n=800)
    run_dir = make_run_dir(tmp_path, frame, seed=1, fold=2)
    out = REP.analysis(run_dir, r_values=(1, 2), prevalences=(None,), within_r_values=(1, 2), seed=1,
                       n_bootstrap=4, ci_permutations=2, point_permutations=4, native_point_permutations=4,
                       compare_r=2, metadata_path=tmp_path / "absent.parquet", summary_dir=run_dir, verbose=False)
    printed = capsys.readouterr().out
    assert "checked before the constructions loop" in printed
    assert set(out["results"]) == {"REP_r1", "REP_r2"}
    assert out["summary"]["within_cohort_p2_gap"] == {} and out["summary"]["complete"] is True
    assert json.loads((run_dir / REP.SUMMARY_FILE).read_text())["complete"] is True


def test_summary_is_refreshed_after_every_eval_set(tmp_path):
    frame = synthetic_frame(n=800, seed=8, prevalence=0.12)
    run_dir = make_run_dir(tmp_path, frame, seed=1, fold=2)
    snapshots = []

    def on_eval_set(name, scalars):
        s = json.loads((run_dir / REP.SUMMARY_FILE).read_text())
        snapshots.append((name, s["complete"], [c["tpr_at_5"] is not None for c in s["constructions"]]))

    REP.analysis(run_dir, r_values=(1, 2), prevalences=(None,), within_r_values=(), seed=1, n_bootstrap=4,
                 ci_permutations=2, point_permutations=4, native_point_permutations=4, compare_r=2,
                 on_eval_set=on_eval_set, summary_dir=run_dir, verbose=False)
    # the summary on disk already holds the eval set just emitted, and is marked incomplete until the end
    assert snapshots == [("REP_r1", False, [True, False]), ("REP_r2", False, [True, True])]
    assert json.loads((run_dir / REP.SUMMARY_FILE).read_text())["complete"] is True
