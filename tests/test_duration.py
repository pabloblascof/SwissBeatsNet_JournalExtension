"""S1.8 duration-aware proxies (``src/compass/duration.py``) and their backfill, on synthetic data.

The synthetic world has F2's structure. Short CODE-15% records (the 7.3 s
format) are richer in positives than long ones, and every short record's
score carries a label-free shift. The training pool (outer folds 1-4) and the
reporting fold (outer fold 0) get *different* shifts, so an offset estimated
on the wrong records is visible. Everything runs on CPU in seconds;
bootstrap counts are small for speed, and the 1000x default is asserted
separately.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.compass import battery, p2_near_normal
from src.compass import duration as D
from src.compass.p3_hard_negatives import n_negatives_for
from src.eval import metrics as M
from src.eval import registry as R
from src.eval.report import ScalarResult

N_BOOT = 20
PERM = 20
KW = dict(n_bootstrap=N_BOOT, ci_permutations=4, point_permutations=PERM)
TRAIN_SHIFT, FOLD_SHIFT = 1.0, 3.0


def synthetic_world(n=20000, seed=0):
    """Five outer folds; fold 0 reports, folds 1-4 are the training pool."""
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.85, 0.03, 0.12])
    duration = np.where(source == "PTB-XL", 10.0, rng.choice([7.34, 10.24], size=n, p=[0.6, 0.4]))
    short = duration < 8
    p_pos = np.where(short, 0.20, 0.05)
    label = np.where(source == "SaMi-Trop", 1,
                     np.where(source == "PTB-XL", 0, (rng.random(n) < p_pos).astype(int)))
    six = np.where(rng.random(n) < 0.7, 1.0, 0.0)
    six[source == "SaMi-Trop"] = np.nan
    normal_ecg = np.where(rng.random(n) < 0.4, 1.0, 0.0)
    outer = rng.integers(0, 5, size=n)
    score = rng.standard_normal(n) + 2.0 * label + 1.0 * ((label == 1) & (six == 0.0))
    score += np.where(outer == 0, FOLD_SHIFT, TRAIN_SHIFT) * short
    return pd.DataFrame({
        "record": [f"code_15/{i}" for i in range(n)], "patient_key": [f"p{i}" for i in range(n)],
        "source": source, "label": label.astype(float), "score": score,
        "near_normal_six": six, "normal_ecg": normal_ecg, "age_band": rng.choice(["<40", ">60"], size=n),
        "sex": rng.choice(["Male", "Female"], size=n), "fs": np.where(source == "PTB-XL", 500, 400),
        "duration_s": duration, "outer_fold": outer, "inner_fold": -1,
    })


@pytest.fixture(scope="module")
def world():
    return synthetic_world()


@pytest.fixture(scope="module")
def fold(world):
    return world[world.outer_fold == 0].reset_index(drop=True)


@pytest.fixture(scope="module")
def train(world):
    return world[world.outer_fold != 0].reset_index(drop=True)


def values(res):
    return {(k, r.metric): r.value for k, rs in res.items() for r in rs}


# --- construction: exact prevalence --------------------------------------------


def test_positive_count_is_maximal_and_exact():
    for n_neg in range(0, 3000):
        k = D.n_positives_supported(n_neg, 0.02)
        assert n_negatives_for(k, 0.02) <= n_neg < n_negatives_for(k + 1, 0.02)
        if k:
            assert k / (k + n_negatives_for(k, 0.02)) == 0.02


def _toy(n_pos, n_neg, seed=0):
    rng = np.random.default_rng(seed)
    n = n_pos + n_neg
    df = pd.DataFrame({"record": [f"r{i}" for i in range(n)], "label": [1.0] * n_pos + [0.0] * n_neg,
                       "score": rng.standard_normal(n),
                       "source": ["SaMi-Trop"] * n_pos + list(rng.choice(["CODE-15%", "PTB-XL"], n_neg, p=[0.8, 0.2]))})
    return df, (df.label == 1).to_numpy(), (df.label == 0).to_numpy()


@pytest.mark.parametrize("n_pos,n_neg,which", [(30, 5000, "negatives"), (200, 1000, "positives"),
                                               (20, 980, "none")])
def test_frames_sit_at_exactly_two_percent(n_pos, n_neg, which):
    df, pos, neg = _toy(n_pos, n_neg)
    frames = D.fixed_prevalence_frames(df, pos, neg, prevalence=0.02, n_replicates=5, seed=3)
    for f in frames:
        assert f["label"].mean() == 0.02 and len(f) == 50 * int(f["label"].sum())
        assert f.attrs["achieved_prevalence"] == 0.02 and f.attrs["subsampled"] == which
    assert len(frames) == (1 if which == "none" else 5)
    if which == "negatives":        # every positive kept, negatives redrawn per replicate
        assert all(int(f.label.sum()) == n_pos for f in frames)
        assert len({tuple(f.record) for f in frames}) == 5
    if which == "positives":        # the positive count is what the negatives support
        assert all(int(f.label.sum()) == 20 for f in frames)
    if which == "none":
        assert frames[0].attrs["collapsed_replicates"] == 5


def test_negatives_drawn_at_native_mix():
    df, pos, neg = _toy(30, 5000)
    share = (df.loc[neg, "source"] == "PTB-XL").mean()
    for f in D.fixed_prevalence_frames(df, pos, neg, n_replicates=3, seed=1, neg_strata="source"):
        drawn = f[f.label == 0]
        assert abs((drawn.source == "PTB-XL").sum() - share * len(drawn)) <= 1


def test_default_intervals_are_1000x():
    import inspect
    for fn in (D.l2_sets, D.da_sets, D.duration_sets, D.gap, D.summarise):
        assert inspect.signature(fn).parameters["n_bootstrap"].default == M.N_BOOTSTRAP == 1000
    assert inspect.signature(battery.run_battery).parameters["l2_prevalence"].default == 0.02
    assert inspect.signature(battery.run_battery).parameters["l2_replicates"].default == 5


def test_point_frames_are_the_published_frames():
    df, pos, neg = _toy(30, 5000)
    cons = D.construct(df, pos, neg, n_replicates=4)
    frames = D.fixed_prevalence_frames(df, pos, neg, n_replicates=4, seed=11)
    idx = cons.point_frames(11)
    assert [sorted(f.record) for f in frames] == [sorted(df.record.to_numpy()[i]) for i in idx]


def test_interval_keeps_the_noise_of_shared_positives():
    """Every replicate holds the same positives when the stratum is poorer than 2%.

    Resampling them independently per replicate (P3's paired bootstrap, right
    for P3's differing positive subsets) would average their noise away. The
    construction bootstrap must keep it: its interval is about as wide as a
    single frame's, and clearly wider than P3's would be here.
    """
    from src.compass.p3_hard_negatives import _paired_bootstrap
    from src.eval.report import metric_with_ci

    df, pos, neg = _toy(60, 20000, seed=4)
    df["score"] = df["score"] + 1.5 * df["label"]
    cons = D.construct(df, pos, neg, n_replicates=5)
    assert cons.attrs["subsampled"] == "negatives" and cons.n_frames == 5
    kw = dict(n_bootstrap=300, ci_permutations=4)
    r = D.summarise(df, cons, "toy", frame_seed=0, metrics=("tpr_at_5",), point_permutations=4, **kw)[0]
    width = r.ci_high - r.ci_low
    frames = D.fixed_prevalence_frames(df, pos, neg, n_replicates=5, seed=0)
    one, _ = metric_with_ci("tpr_at_5", frames[0].label.to_numpy(), frames[0].score.to_numpy(),
                            point_permutations=4, **kw)
    assert width >= 0.7 * (one.ci_high - one.ci_low)
    _, lo, hi = _paired_bootstrap({"a": frames}, seed=0, point_permutations=4, metric_name="tpr_at_5", **kw)["a"]
    assert hi - lo < 0.8 * width


# --- L2: the >= 8 s filter -------------------------------------------------------


def test_l2_sets_names_counts_and_prevalence(fold):
    res = D.l2_sets(fold, seed=0, **KW)
    assert set(res) == {"L2_all", "L2_hard", "L2_P2_near_normal", "L2_P2_abnormal", "L2_P2_gap",
                        "L2_P2n_near_normal", "L2_P2n_abnormal", "L2_P2n_gap"}
    long = fold[fold.duration_s >= 8]
    for name, rows in res.items():
        for r in rows:
            assert r.ci_low <= r.value <= r.ci_high
            if name.endswith("_gap"):
                assert r.metric == "delta_tpr_at_5"
                n_eq = r.n_pos // 2
                assert r.n_total == 2 * n_eq + 49 * n_eq
            else:
                assert r.metric in ("tpr_at_5", "auroc") and r.n_total == 50 * r.n_pos
                assert r.extra["achieved_prevalence"] == 0.02
    # this world is richer than 2% in the long stratum: positives are subsampled to what
    # the long negatives support, never more
    n_neg_all = int(((long.label == 0) & long.source.isin(["CODE-15%", "PTB-XL"])).sum())
    n_neg_code = int(((long.label == 0) & (long.source == "CODE-15%")).sum())
    assert res["L2_all"][0].n_pos == D.n_positives_supported(n_neg_all, 0.02)
    assert res["L2_hard"][0].n_pos == D.n_positives_supported(n_neg_code, 0.02)


def test_l2_ignores_short_records_and_the_right_sources(fold):
    base = values(D.l2_sets(fold, seed=0, **KW))
    short = (fold.duration_s < 8).to_numpy()
    f = fold.copy()
    f.loc[short, "score"] = np.random.default_rng(9).standard_normal(int(short.sum())) * 50
    assert values(D.l2_sets(f, seed=0, **KW)) == base            # short records never enter L2

    f = fold.copy()
    ptb = (f.source == "PTB-XL").to_numpy()
    f.loc[ptb, "score"] += 100.0
    v = values(D.l2_sets(f, seed=0, **KW))
    assert v[("L2_all", "tpr_at_5")] < base[("L2_all", "tpr_at_5")]    # PTB-XL is in L2_all ...
    for k in base:                                                     # ... and nowhere else
        if not k[0].startswith("L2_all"):
            assert v[k] == base[k], k

    f = fold.copy()
    sami = (f.source == "SaMi-Trop").to_numpy()
    f.loc[sami, "score"] -= 100.0
    v = values(D.l2_sets(f, seed=0, **KW))
    for k in base:   # six-label subgroups hold no SaMi-Trop positive (no annotation)
        if k[0].startswith("L2_P2_"):
            assert v[k] == base[k], k


def test_l2_gap_sign(fold):
    g = D.l2_sets(fold, seed=0, **KW)["L2_P2_gap"][0]
    assert g.value > 0 and "definition=six" in g.notes   # abnormal positives score higher here


def test_l2_min_positives_guard(fold):
    res = D.l2_sets(fold, seed=0, min_positives=10**6, **KW)
    assert res == {}


def test_l2_reproducible_and_seeded(fold):
    a = values(D.l2_sets(fold, seed=1, **KW))
    assert a == values(D.l2_sets(fold, seed=1, **KW))
    assert a != values(D.l2_sets(fold, seed=2, **KW))


# --- DA: the offset comes from the training pool only ----------------------------


def test_offset_estimated_on_training_pool_only(fold, train):
    off = D.training_offset(train, fold_records=fold.record, reporting_fold=0)
    neg = train[(train.source == "CODE-15%") & (train.label == 0)]
    want = neg[neg.duration_s < 8].score.mean() - neg[neg.duration_s >= 8].score.mean()
    assert off["offset"] == pytest.approx(want, abs=1e-12)
    assert off["offset"] == pytest.approx(TRAIN_SHIFT, abs=0.15)    # not the fold's 3.0
    fneg = fold[(fold.source == "CODE-15%") & (fold.label == 0)]
    fold_own = fneg[fneg.duration_s < 8].score.mean() - fneg[fneg.duration_s >= 8].score.mean()
    assert abs(fold_own - off["offset"]) > 1.0


def test_offset_guard_refuses_reporting_fold_records(fold, train):
    leaky = pd.concat([train, fold.iloc[:5]], ignore_index=True)
    with pytest.raises(D.LeakageError):
        D.training_offset(leaky, fold_records=fold.record)
    with pytest.raises(D.LeakageError):   # by fold id, even under other record names
        D.training_offset(leaky.assign(record=[f"x{i}" for i in range(len(leaky))]),
                          fold_records=fold.record, reporting_fold=0)


def test_adjusted_scores_and_da_metrics(fold, train):
    off = D.training_offset(train)["offset"]
    adj = D.adjusted(fold, off)
    short = (fold.duration_s < 8).to_numpy()
    assert np.allclose(adj.score[short], fold.score[short] - off)
    assert np.array_equal(adj.score[~short], fold.score[~short])
    res = D.da_sets(fold, train, reporting_fold=0, seed=0, **KW)
    assert set(res) == {"DA_outer_fold_all", "DA_P2_near_normal", "DA_P2_abnormal", "DA_P2n_near_normal"}
    tpr = {k: r for k, rs in res.items() for r in rs if r.metric == "tpr_at_5"}
    assert tpr["DA_outer_fold_all"].value == M.challenge_score(adj.label, adj.score, num_permutations=PERM)
    part = p2_near_normal.partition(adj, "six")
    sub = adj[part.eval_near_normal]
    assert tpr["DA_P2_near_normal"].value == M.challenge_score(sub.label, sub.score, num_permutations=PERM)
    assert tpr["DA_P2_near_normal"].n_pos == int(part.near_normal_pos.sum())
    assert f"offset={off:.4f}" in tpr["DA_outer_fold_all"].notes and "never the reporting fold" in \
        tpr["DA_outer_fold_all"].notes


def test_battery_computes_l2_always_and_da_only_with_training_scores(world, fold, train):
    fold_scores = pd.Series(fold.score.to_numpy(), index=fold.record)
    meta = world.drop(columns=["score"])
    kw = dict(n_bootstrap=N_BOOT, point_permutations=PERM, p3_replicates=2, proxies=("L2", "DA"),
              include_base=False)
    without = battery.run_battery(None, meta, fold_scores, **kw)
    assert any(k.startswith("L2_") for k in without) and not any(k.startswith("DA_") for k in without)
    with_train = battery.run_battery(None, meta, fold_scores, **kw,
                                     train_scores_by_record=pd.Series(train.score.to_numpy(), index=train.record))
    assert {"DA_outer_fold_all", "DA_P2_near_normal"} <= set(with_train)
    for v in with_train.values():
        assert isinstance(v, list) and all(isinstance(r, ScalarResult) for r in v)   # never a frame
    with pytest.raises(D.LeakageError):   # the reporting fold offered as "training" scores
        battery.run_battery(None, meta, fold_scores, **kw, train_scores_by_record=fold_scores)


# --- registry rows and the S1.8 tag -------------------------------------------------


def test_retag_notes():
    from src.run import notes_for, retag_notes
    assert retag_notes("task=S4.1 policy=any_positive", "S1.8") == "task=S1.8 source_task=S4.1 policy=any_positive"
    assert retag_notes("task=S1.8 policy=exam_level backfill=1", "S1.8") == "task=S1.8 policy=exam_level backfill=1"
    assert retag_notes(None, "S1.8") == "task=S1.8"
    assert notes_for("P2_gap", "task=S4.1 policy=x") == "task=S4.1 policy=x"
    assert notes_for("DA_outer_fold_all", "task=S4.1 policy=x").startswith("task=S1.8 ")


def test_register_results_files_duration_rows_under_s18(fold, tmp_path):
    from src.run import register_results
    res = D.l2_sets(fold, seed=0, **KW)
    res["P2_gap"] = ScalarResult("delta_tpr_at_5", 0.1, 0.0, 0.2)
    reg = tmp_path / "registry.jsonl"
    common = dict(model="m", objective="o", beta=1.0, split="outer_fold_0", seed=0, config_sha="c" * 64,
                  provisional=False)
    rows = register_results("r_f0_s0", None, res, common, metrics=D.METRICS, n_bootstrap=N_BOOT,
                            ci_permutations=4, registry_path=reg, git_sha="g", notes="task=S4.1 policy=any_positive")
    assert rows == list(R.read(reg))                        # schema-valid, as written
    for r in rows:
        if r["eval_set"].startswith("L2_"):
            assert r["notes"].startswith("task=S1.8 source_task=S4.1 policy=any_positive")
        else:
            assert r["notes"].startswith("task=S4.1 policy=any_positive")
    assert not list(tmp_path.glob("*.parquet"))            # scalars only, nothing written to disk


# --- backfill ----------------------------------------------------------------------


POLICY_RUN, RANDOM_RUN = "anchor_rebaseline_policy_exam_level_f0_s1", "baseline_random_f0_s2"


def _make_runs(tmp_path, world):
    """Three run directories as the pipeline leaves them, plus their registry rows and the metadata."""
    runs = tmp_path / "runs"
    fold = world[world.outer_fold == 0].reset_index(drop=True)
    train = world[world.outer_fold != 0].reset_index(drop=True)
    meta_cols = ["record", "duration_s", "outer_fold"]
    world[meta_cols].to_parquet(tmp_path / "metadata.parquet", index=False)
    reg = tmp_path / "registry.jsonl"
    specs = {POLICY_RUN: dict(policy="exam_level", beta=0.25, split="outer_fold_0_policy_exam_level", train=True),
             RANDOM_RUN: dict(policy="any_positive", beta=None, split="outer_fold_0", train=False),
             # a family made after S1.8 computes its own sets: never back-filled without --only
             "s4x_new_family_f0_s0": dict(policy="any_positive", beta=None, split="outer_fold_0", train=True)}
    for run_id, s in specs.items():
        d = runs / run_id
        d.mkdir(parents=True)
        fold.to_parquet(d / "preds_outer_fold_all.parquet", index=False)
        if s["train"]:
            train[["record", "patient_key", "source", "label", "score"]].to_parquet(
                d / "preds_train_pool_f0.parquet", index=False)
        (d / "config.yaml").write_text(yaml.safe_dump({"run_name": run_id[:-6], "label_policy": s["policy"]}))
        seed = int(run_id[-1])
        (d / "run.json").write_text(json.dumps({"run_id": run_id, "outer_fold": 0, "seed": seed}))
        row = dict(run_id=run_id, model=f"model_{run_id}", objective="obj", split=s["split"], seed=seed,
                   config_sha="a" * 64, provisional=False, eval_set="outer_fold_all", metric="tpr_at_5",
                   value=0.4, ci_low=0.3, ci_high=0.5, git_sha="g",
                   notes=f"task=S9.9 policy={s['policy']}")
        if s["beta"] is not None:
            row["beta"] = s["beta"]
        R.append(row, path=reg)
    return runs, reg


def test_backfill_rows_valid_and_idempotent(tmp_path, world):
    from scripts.experiments import backfill_duration as B

    runs, reg = _make_runs(tmp_path, world)
    before = {d.name: sorted(p.name for p in d.iterdir()) for d in runs.iterdir()}
    argv = ["--runs-root", str(runs), "--registry", str(reg), "--metadata", str(tmp_path / "metadata.parquet"),
            "--workers", "1", "--n-bootstrap", str(N_BOOT), "--point-permutations", str(PERM),
            "--ci-permutations", "4"]
    assert B.main(argv) == 0
    rows = list(R.read(reg))                                  # every row schema-valid
    src = {r["run_id"]: r for r in rows if r["eval_set"] == "outer_fold_all"}
    new = [r for r in rows if r["eval_set"] != "outer_fold_all"]
    assert new and all(r["eval_set"].startswith(("L2_", "DA_")) for r in new)
    for r in new:
        s = src[r["run_id"]]
        for key in ("model", "objective", "split", "seed", "config_sha", "provisional"):
            assert r[key] == s[key], key
        assert r.get("beta") == s.get("beta")
        policy = "exam_level" if r["run_id"].startswith("anchor_rebaseline_policy_") else "any_positive"
        assert r["notes"].startswith(f"task=S1.8 policy={policy} backfill=1")
        assert r["ci_low"] <= r["value"] <= r["ci_high"]
        assert r["metric"] in ("tpr_at_5", "auroc", "delta_tpr_at_5")
    da = {r["run_id"] for r in new if r["eval_set"].startswith("DA_")}
    assert da == {POLICY_RUN}                                 # no training-pool preds, no DA
    assert {r["eval_set"] for r in new if r["run_id"] == RANDOM_RUN} >= {"L2_all", "L2_hard"}
    assert not any(r["run_id"].startswith("s4x_") for r in new)   # outside the back-filled families

    n = len(rows)
    assert B.main(argv) == 0                                  # second pass: nothing to do
    assert len(list(R.read(reg))) == n
    assert {d.name: sorted(p.name for p in d.iterdir()) for d in runs.iterdir()} == before   # run dirs untouched


def test_backfill_refuses_policy_disagreement(tmp_path, world):
    from scripts.experiments import backfill_duration as B

    runs, reg = _make_runs(tmp_path, world)
    (runs / POLICY_RUN / "config.yaml").write_text(yaml.safe_dump({"label_policy": "any_positive"}))
    jobs, skipped = B.plan(B.discover(runs), B.registry_index(reg))
    assert [j["run_id"] for j in jobs] == [RANDOM_RUN]
    assert skipped and skipped[0][0] == POLICY_RUN and "disagrees" in skipped[0][1]
    assert [d.name for d in B.discover(runs, only=["s4x_*"])] == ["s4x_new_family_f0_s0"]


def test_backfill_orders_families_and_can_start_from_the_other_end(tmp_path, world):
    from scripts.experiments import backfill_duration as B

    runs, _ = _make_runs(tmp_path, world)
    assert [d.name for d in B.discover(runs)] == [RANDOM_RUN, POLICY_RUN]          # PRIORITY order
    order = ("anchor_rebaseline_policy_", "baseline_")
    assert [d.name for d in B.discover(runs, prefixes=order)] == [POLICY_RUN, RANDOM_RUN]
