"""The paper build and the writer's digest are the last line between the
registry and the manuscript, so their guarantees are tested on a synthetic
registry rather than trusted: nothing provisional or single-seed may reach a
table or be labelled citable, nothing off a reporting fold may pool into a
cell, gap cells select the metric the producers actually write, missing
cells are counted, and the outputs never touch ``paper/`` during tests.

The synthetic rows use the names the producers really write (ARCHITECTURE.md,
"Notes convention"): ``task=<Sx.y> policy=<policy>`` in every ``notes``,
``model=baseline_<name>`` for Stage 3, ``model=<pretrain run_id>`` for the
S4.1 head fits, ``S23_<probe>_<variant>`` for S2.3, ``REP_r<r>...`` for S0.6
and ``P1_<corruption>_s<tier>`` / ``P1_worst`` for S2.4.

The synthetic registry is written once per session straight to JSONL (each
row validated by the registry's own ``validate``) rather than through
``append``, whose per-row fsync made the suite take a minute."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts.paper import build, digest
from src.eval.registry import paper_ready, read, utc_now, validate

CI = 0.03
SEEDS = (0, 1, 2)

#: (model, objective, beta) as configs/anchor_rebaseline.yaml registers it.
ANCHOR = ("anchor_good_disco", "mse_align", 1.0)
#: report.register joins the run's notes with its CI note by "; ".
ANCHOR_NOTES = "task=S0.1 policy=any_positive; point permutations=1000; ci permutations=16"


def anchor_rid(seed: int, fold: int = 0) -> str:
    return f"anchor_rebaseline_f{fold}_s{seed}"


#: S4.1 head fits: model = pretraining run_id ``<name>_<mode>_b<beta:g>_f0_s<p>``,
#: objective = arm name as make_jobs writes it, run_id ``obj_<arm>_b<beta:g>_s<p>_f0_s<hs>``.
def study_cfg(arm: str, mode: str, beta: float, p: int) -> tuple[str, str, float]:
    return (f"{arm}_{mode}_b{beta:g}_f0_s{p}", arm, float(beta))


STUDY_MSE = [study_cfg("mse_align", "per_lead", 0.25, p) for p in (0, 1)]  # two encoders, one arm
STUDY_NONE = [study_cfg("none", "per_lead", 0.0, 0)]
STUDY_NONE_JOINT = [("none_joint_joint_b0_f0_s0", "none_joint", 0.0)]
STUDY = STUDY_MSE + STUDY_NONE + STUDY_NONE_JOINT
STUDY_NOTES = "task=S4.1 policy=any_positive"


def study_rid(cfg: tuple, head_seed: int) -> str:
    model, arm, beta = cfg
    p = model.rsplit("_s", 1)[1]
    return f"obj_{arm}_b{beta:g}_s{p}_f0_s{head_seed}"


BASELINE_DEMO = ("baseline_demographics", "supervised", None)  # S3.2, citable
BASELINE_RANDOM = ("baseline_random", "none", None)  # S3.1, provisional


@pytest.fixture(scope="session", autouse=True)
def _mpl_config_dir(tmp_path_factory):
    """matplotlib writes its font cache to MPLCONFIGDIR; keep it per session
    and per user rather than in a shared system temp directory."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MPLCONFIGDIR", str(tmp_path_factory.mktemp("mpl")))
        yield


def _row(cfg, eval_set, metric, value, seed, *, provisional=False, ci=True, notes=None,
         split="outer_fold_0", run_id=None):
    model, objective, beta = cfg
    row = dict(
        run_id=run_id or f"{model}-{objective}-{beta}-{split}-s{seed}",
        git_sha="abc1234",
        config_sha="cfg",
        seed=seed,
        model=model,
        objective=objective,
        split=split,
        eval_set=eval_set,
        metric=metric,
        value=value,
        provisional=provisional,
        timestamp=utc_now(),
        n_pos=80,
    )
    if beta is not None:
        row["beta"] = beta
    if ci:
        row["ci_low"] = round(value - CI, 4)
        row["ci_high"] = round(value + CI, 4)
    if notes:
        row["notes"] = notes
    return row


def _write(path: Path, rows: list[dict]) -> Path:
    """Validate every row with the registry's own check, then write JSONL."""
    for r in rows:
        validate(r)
    path.write_text("".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def _battery(rows, cfg, base, seed, rid, notes):
    """The rows one src.run head fit registers (minus P1, which p1_runner adds)."""
    v = base + 0.01 * seed
    rows.append(_row(cfg, "outer_fold_all", "tpr_at_5", v, seed, run_id=rid, notes=notes))
    rows.append(_row(cfg, "outer_fold_all", "auroc", v + 0.3, seed, run_id=rid, notes=notes))
    # Raw and S1.8 duration-aware (L2_*) strata, as src.run + the S1.8 backfill register them.
    for frame, shift in (("", 0.0), ("L2_", -0.05)):
        for prefix in ("P2", "P2n"):
            rows.append(_row(cfg, f"{frame}{prefix}_near_normal", "tpr_at_5", v - 0.2 + shift, seed, run_id=rid,
                             notes=notes))
            rows.append(_row(cfg, f"{frame}{prefix}_abnormal", "tpr_at_5", v + 0.2 + shift, seed, run_id=rid,
                             notes=notes))
            rows.append(_row(cfg, f"{frame}{prefix}_gap", "delta_tpr_at_5", 0.4 + shift, seed, run_id=rid,
                             notes=notes))
            rows.append(_row(cfg, f"{frame}{prefix}_near_normal", "auroc", v + 0.1 + shift, seed, run_id=rid,
                             notes=notes))
    rows.append(_row(cfg, "L2_all", "tpr_at_5", v + 0.1, seed, run_id=rid, notes=notes))
    rows.append(_row(cfg, "L2_hard", "tpr_at_5", v + 0.05, seed, run_id=rid, notes=notes))
    rows.append(_row(cfg, "P3_hard_negatives", "tpr_at_5", v - 0.1, seed, run_id=rid, notes=notes))
    rows.append(_row(cfg, "P5_worst_group", "tpr_at_5", v - 0.3, seed, run_id=rid, notes=notes))


def _p1(rows, cfg, base, seed, rid, policy="any_positive"):
    """What p1_runner registers under the head run's run_id: per-cell tpr_at_5
    and delta_tpr_at_5, and P1_worst as the lowest corrupted tpr_at_5."""
    notes = f"task=S2.4 policy={policy}"
    v = base + 0.01 * seed
    for corruption in ("powerline_50", "resample"):
        for tier in (1, 2, 3):
            rows.append(_row(cfg, f"P1_{corruption}_s{tier}", "tpr_at_5", v - 0.02 * tier, seed, run_id=rid,
                             notes=notes))
            rows.append(_row(cfg, f"P1_{corruption}_s{tier}", "delta_tpr_at_5", 0.02 * tier, seed, run_id=rid,
                             notes=notes))
    rows.append(_row(cfg, "P1_worst", "tpr_at_5", v - 0.15, seed, run_id=rid,
                     notes=notes + "; worst corruption/tier=P1_resample_s3"))


def _synthetic_rows(*, with_p1=True) -> list[dict]:
    """Three seeds per group unless stated. Anchor fully citable on the
    battery and P2 (gap under delta_tpr_at_5, as the producer writes it);
    S4.1 arms citable per encoder; one baseline citable and one
    provisional; one P4 group has only two seeds and no tag; one P5 group
    has no CI; S2.3, S0.6 and S6.2 rows in their producers' names."""
    rows = []
    for seed in SEEDS:
        rid = anchor_rid(seed)
        _battery(rows, ANCHOR, 0.40, seed, rid, ANCHOR_NOTES)
        if with_p1:
            _p1(rows, ANCHOR, 0.40, seed, rid)
        # S2.3 scalars on the anchor encoder (representation.py run ids).
        rrid = f"repr_anchor_good_disco_f0_s{seed}"
        rnotes = "task=S2.3 policy=any_positive"
        rows.append(_row(ANCHOR, "S23_interlead_cosine_mean", "cosine", 0.6, seed, run_id=rrid, notes=rnotes))
        rows.append(_row(ANCHOR, "S23_lead_identity_probe_cls", "accuracy", 0.7, seed, run_id=rrid, notes=rnotes))
        rows.append(_row(ANCHOR, "S23_rbbb_decodability_v1_cls", "auroc", 0.8, seed, run_id=rrid, notes=rnotes))
        rows.append(_row(ANCHOR, "S23_effective_rank_mean", "rank", 9.0, seed, run_id=rrid, notes=rnotes))
        # D-034 rows as ``--new-only`` registers them (run_id repr2_...).
        r2id = f"repr2_anchor_good_disco_f0_s{seed}"
        rows.append(_row(ANCHOR, "S23_interlead_cosine_centred_cls", "cosine", 0.3, seed, run_id=r2id,
                         notes=rnotes))
        rows.append(_row(ANCHOR, "S23_lead_specific_share_cls", "share", 0.6, seed, run_id=r2id, notes=rnotes))
        rows.append(_row(ANCHOR, "S23_anisotropy_cls", "ratio", 7.0, seed, run_id=r2id, notes=rnotes))
        rows.append(_row(ANCHOR, "S23_content_probe_near_normal_cls", "auroc", 0.8, seed, run_id=r2id,
                         notes=rnotes))
        # S0.6 replication control on the anchor's own predictions.
        pnotes = "task=S0.6 policy=any_positive r=48 prevalence=native"
        rows.append(_row(ANCHOR, "REP_r1", "tpr_at_5", 0.40, seed, run_id=rid, notes=pnotes))
        rows.append(_row(ANCHOR, "REP_r1", "auroc", 0.85, seed, run_id=rid, notes=pnotes))
        rows.append(_row(ANCHOR, "REP_r48_prev2pct", "tpr_at_5", 0.30, seed, run_id=rid, notes=pnotes))
        rows.append(_row(ANCHOR, "REP_r48_P2_gap", "delta_tpr_at_5", 0.35, seed, run_id=rid, notes=pnotes))
        rows.append(_row(ANCHOR, "REP_r48_P2_near_normal", "tpr_at_5", 0.15, seed, run_id=rid, notes=pnotes))
    # S4.1: every encoder gets three head seeds.
    for cfg, base in zip(STUDY, (0.45, 0.47, 0.30, 0.31)):
        for hs in SEEDS:
            rid = study_rid(cfg, hs)
            _battery(rows, cfg, base, hs, rid, STUDY_NOTES)
            if with_p1:
                _p1(rows, cfg, base, hs, rid)
    # Baselines: one citable, one provisional (run_baseline.py run ids).
    for seed in SEEDS:
        rid = f"baseline_demographics_f0_s{seed}"
        _battery(rows, BASELINE_DEMO, 0.20, seed, rid, "task=S3.2 policy=any_positive")
        rows.append(_row(BASELINE_RANDOM, "outer_fold_all", "tpr_at_5", 0.05, seed, provisional=True,
                         run_id=f"baseline_random_f0_s{seed}", notes="task=S3.1 policy=any_positive"))
    # Two-seed, untagged probe group -> not citable; filed by the P4_ heuristic.
    for seed in SEEDS[:2]:
        rows.append(_row(ANCHOR, "P4_probe_source", "balanced_accuracy", 0.9, seed, run_id=anchor_rid(seed)))
    # Group without CIs -> not citable.
    for seed in SEEDS:
        rows.append(_row(ANCHOR, "P5_mean_group", "tpr_at_5", 0.5, seed, ci=False, run_id=anchor_rid(seed),
                         notes=ANCHOR_NOTES))
    # Untagged cohort rows -> policy unknown, no family (cohort_ has no heuristic).
    for seed in SEEDS:
        rows.append(_row(ANCHOR, "cohort_code15", "tpr_at_5", 0.42, seed, run_id=anchor_rid(seed)))
    # A tag no family lists -> unassigned, and the digest says which tag.
    for seed in SEEDS:
        rows.append(_row(ANCHOR, "cohort_ptbxl", "auroc", 0.9, seed, run_id=anchor_rid(seed),
                         notes="task=S9.9 policy=any_positive"))
    # S6.2 label-policy sweep as src/run.py registers it: the anchor's own
    # key on a reporting fold (here fold 1), only the notes differ.
    for seed in SEEDS:
        rows.append(_row(ANCHOR, "outer_fold_all", "tpr_at_5", 0.7 + 0.01 * seed, seed, split="outer_fold_1",
                         run_id=f"anchor_rebaseline_policy_drop_conflicting_f1_s{seed}",
                         notes="task=S6.2 policy=drop_conflicting"))
    return rows


@pytest.fixture(scope="session")
def registry(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("reg") / "registry.jsonl", _synthetic_rows())


@pytest.fixture(scope="session")
def registry_no_p1(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("reg") / "registry_no_p1.jsonl", _synthetic_rows(with_p1=False))


def _balanced(tex: str) -> bool:
    """One tabular, and every body row has exactly colspec-1 ampersands."""
    if tex.count(r"\begin{tabular}") != 1 or tex.count(r"\end{tabular}") != 1:
        return False
    m = re.search(r"\\begin\{tabular\}\{([a-z]+)\}", tex)
    ncol = len(m.group(1))
    rows = [ln for ln in tex.splitlines() if ln.endswith(r"\\")]
    return bool(rows) and all(ln.count("&") == ncol - 1 for ln in rows)


def _body_count(tex: str, marker: str) -> int:
    """Occurrences of ``marker`` as a whole cell of a body row."""
    return sum(c.strip(" \\") == marker for ln in tex.splitlines() if ln.endswith(r"\\") for c in ln.split(" & ")[1:])


def _row_labels(tex: str) -> list[str]:
    """First cell of every body row (header row excluded)."""
    body = tex.split(r"\midrule", 1)[1]
    return [ln.split(" & ")[0] for ln in body.splitlines() if ln.endswith(r"\\")]


def _line(tex: str, label: str) -> str:
    hits = [ln for ln in tex.splitlines() if ln.startswith(label + " & ")]
    assert len(hits) == 1, (label, hits)
    return hits[0]


def _fam(d: dict) -> dict:
    return {f["key"]: f for f in d["families"]}


# --------------------------------------------------------------------------
# digest: naming constants
# --------------------------------------------------------------------------


def test_constants_match_producers():
    """The digest's names are the producers' names."""
    from src.compass import replication, representation
    from src.compass.p1_corruptions import eval_set_name as p1_name
    from src.objectives.adversary import ADV_OBJECTIVES
    from src.objectives.losses import OBJECTIVES

    assert digest.STUDY_OBJECTIVES == frozenset(OBJECTIVES) and len(OBJECTIVES) == 7
    assert digest.SYNTH_OBJECTIVES == frozenset(ADV_OBJECTIVES)
    configured = {p.stem for p in (digest.REPO_ROOT / "configs" / "objectives").glob("*.yaml")}
    assert configured == digest.STUDY_OBJECTIVES | digest.SYNTH_OBJECTIVES | {digest.NONE_JOINT}
    assert set(digest.OBJECTIVE_ORDER) == digest.STUDY_OBJECTIVES | {digest.NONE_JOINT}
    baselines = {p.stem for p in (digest.REPO_ROOT / "configs" / "baselines").glob("*.yaml")}
    assert {m[len("baseline_"):] for m in digest.BASELINE_MODELS} | set(digest.FOUNDATION_MODELS) == baselines
    assert set(digest.BASELINE_TASKS) == set(digest.BASELINE_MODELS)
    assert digest.REPRESENTATION_METRICS == frozenset(representation.METRIC.values())
    assert representation.eval_set_name("effective_rank", "cls").startswith(digest.REPRESENTATION_PREFIX)
    assert representation.TASK == "S2.3" and replication.TASK == "S0.6"
    assert replication.eval_set_name(48, 0.02).startswith(digest.REPLICATION_PREFIX)
    assert p1_name("resample", 2) == "P1_resample_s2"
    assert digest.UNRECORDED_POLICY == "unknown"


def test_study_objective_handles_none_joint():
    assert digest.study_objective("none_joint_joint_b0_f0_s0", "none_joint") == "none_joint"
    assert digest.study_objective("none_joint_joint_b0_f0_s0", "none") == "none_joint"
    assert digest.study_objective("none_per_lead_b0_f0_s0", "none") == "none"
    assert digest.study_objective("cross_lead_predictive_joint_b0_f0_s0", "cross_lead_predictive") == "cross_lead_predictive"
    assert digest.study_objective("x", "adv_synth") is None
    assert digest.study_objective("x", "supervised") is None


def test_tag_matches():
    assert digest.tag_matches("S4.1", "S4.1") and digest.tag_matches("S4.1b", "S4.1")
    assert not digest.tag_matches("S4.10", "S4.1") and not digest.tag_matches("S4.2", "S4.1")


def test_parse_notes_tolerates_prose():
    kv = digest.parse_notes("sweep (mask_ratio=0.9) aug=strong, loss_w=[0.5] [S6.2]; policy=any_positive.")
    assert kv["mask_ratio"] == "0.9"
    assert kv["aug"] == "strong"
    assert kv["policy"] == "any_positive"
    assert kv["task"] == "S6.2"
    assert digest.parse_notes("task=S2.1")["task"] == "S2.1"
    assert digest.parse_notes(ANCHOR_NOTES) == {"task": "S0.1", "policy": "any_positive", "permutations": "1000"}
    assert digest.parse_notes(None) == {}


# --------------------------------------------------------------------------
# digest: filing
# --------------------------------------------------------------------------


def test_digest_lists_every_group_with_correct_citability(registry, tmp_path):
    rows = list(read(registry))
    out = tmp_path / "RESULTS_DIGEST.md"
    d = digest.write_digest(registry, out)
    md = out.read_text()
    js = json.loads(out.with_suffix(".json").read_text())
    assert js["n_rows"] == len(rows)

    all_groups = digest.group_rows(rows)
    assert js["n_groups"] == len(all_groups)
    assert js["n_registry_groups_paper_ready"] == len(paper_ready(rows))
    assert js["n_paper_ready"] == sum(bool(paper_ready(g)) for g in all_groups.values())

    listed = {tuple(g[k] for k in digest.DIGEST_KEY) for f in d["families"] for g in f["groups"]}
    listed |= {tuple(g[k] for k in digest.DIGEST_KEY) for g in d["unassigned"]}
    assert listed == set(all_groups), "every group appears somewhere in the digest"

    for f in d["families"]:
        for g in f["groups"]:
            key = tuple(g[k] for k in digest.DIGEST_KEY)
            assert g["paper_ready"] == bool(paper_ready(all_groups[key]))
            assert (g["citability"] == "CITABLE") == g["paper_ready"]
            for rid in g["run_ids"]:
                assert rid in md

    # The provisional baseline is listed, and only as not citable.
    base_line = [ln for ln in md.splitlines() if "baseline_random" in ln and ln.startswith("|")]
    assert base_line and all("NOT CITABLE (provisional" in ln for ln in base_line)
    # Two-seed and no-CI groups are also flagged with the reason.
    assert any("P4_probe_source" in ln and "2 seed(s) < 3" in ln for ln in md.splitlines())
    assert any("P5_mean_group" in ln and "no CI" in ln for ln in md.splitlines())


def test_digest_numbers_come_from_rows(registry, tmp_path):
    """Every 3-decimal number in a table line is a row value, a CI bound or
    a mean over rows -- nothing else."""
    rows = list(read(registry))
    d = digest.write_digest(registry, tmp_path / "d.md")
    md = (tmp_path / "d.md").read_text()
    allowed = set()
    for r in rows:
        allowed.add(f"{r['value']:.3f}")
        if r.get("ci_low") is not None:
            allowed.add(f"{r['ci_low']:.3f}")
            allowed.add(f"{r['ci_high']:.3f}")
    for f in d["families"]:
        for g in f["groups"]:
            allowed.add(f"{g['mean']:.3f}")
    for ln in md.splitlines():
        if not ln.startswith("| `"):
            continue
        for num in re.findall(r"\b\d\.\d{3}\b", ln):
            assert num in allowed, f"{num} in {ln!r} traces to no row"
    # Hints carry no numbers at all.
    for f in d["families"]:
        # Task IDs like S1.3 are allowed; anything with >=2 decimals is a metric.
        assert not re.search(r"\d\.\d{2,}", f["hints"]), f["hints"]


def test_digest_files_by_task_tag_first(registry, tmp_path):
    """A tagged group is listed under its task and nowhere else; name
    heuristics apply only to untagged groups."""
    d = digest.write_digest(registry, tmp_path / "d.md")
    fam = _fam(d)
    sets = {k: {(g["eval_set"], g["task"]) for g in f["groups"]} for k, f in fam.items()}

    # Anchor: the S0.1 run's battery rows (P2, P3, P5, outer_fold_all) live here...
    assert {"P2_gap", "P3_hard_negatives", "P5_worst_group", "outer_fold_all"} <= {e for e, _ in sets["anchor"]}
    # (untagged groups of the anchor's config join by the config heuristic)
    assert all(t in ("S0.1", digest.UNTAGGED) for _, t in sets["anchor"])
    assert ("cohort_code15", digest.UNTAGGED) in sets["anchor"]
    # ...and not under the proxy families, which say where they went.
    for key in ("phenotype", "hard_negatives", "worst_group"):
        assert fam[key]["n_groups"] == 0
        assert "Anchor re-baseline" in fam[key]["related_elsewhere"]
        assert "Objective study" in fam[key]["related_elsewhere"]
    # S2.4 rows (p1_runner) go to fragility, not to the anchor or the objective study.
    assert {e for e, _ in sets["fragility"]} >= {"P1_worst", "P1_resample_s3", "P1_powerline_50_s1"}
    assert all(t == "S2.4" for _, t in sets["fragility"])
    assert not any(e.startswith("P1_") for e, _ in sets["anchor"] | sets["objective"])
    # S2.3 rows: S23_ eval sets with the probe metrics (D-034's included), nowhere else.
    rep = fam["representation"]
    assert {g["eval_set"] for g in rep["groups"]} == {
        "S23_interlead_cosine_mean", "S23_lead_identity_probe_cls", "S23_rbbb_decodability_v1_cls",
        "S23_effective_rank_mean", "S23_interlead_cosine_centred_cls", "S23_lead_specific_share_cls",
        "S23_anisotropy_cls", "S23_content_probe_near_normal_cls"}
    assert {g["metric"] for g in rep["groups"]} == digest.REPRESENTATION_METRICS
    assert rep["n_paper_ready"] == 8
    assert "UNCENTRED" in rep["hints"] and "S23_interlead_cosine_centred_" in rep["hints"]
    assert not any(e.startswith("S23_") for e, _ in sets["anchor"])
    # S0.6 rows: REP_ eval sets in the replication family only.
    repl = fam["replication"]
    assert {g["eval_set"] for g in repl["groups"]} == {"REP_r1", "REP_r48_prev2pct", "REP_r48_P2_gap",
                                                       "REP_r48_P2_near_normal"}
    assert repl["n_paper_ready"] == 5
    for key in ("representation", "anchor", "phenotype"):
        assert not any(e.startswith("REP_") for e, _ in sets[key])
    # Baselines by model name: two models, one citable.
    base = fam["baselines"]
    assert {g["model"] for g in base["groups"]} == {"baseline_demographics", "baseline_random"}
    assert base["n_paper_ready"] == len([g for g in base["groups"] if g["model"] == "baseline_demographics"])
    assert not any(g["model"].startswith("baseline_") for g in fam["anchor"]["groups"] + fam["objective"]["groups"])
    # Objective study: the four S4.1 encoders, never the anchor.
    obj = fam["objective"]
    assert {g["model"] for g in obj["groups"]} == {c[0] for c in STUDY}
    assert {g["objective"] for g in obj["groups"]} == {"mse_align", "none", "none_joint"}
    assert obj["n_paper_ready"] == obj["n_groups"] > 0
    # Untagged P4 group filed by its eval_set prefix (and, being the anchor's config, under anchor too).
    assert fam["shortcut"]["n_groups"] == 1 and fam["shortcut"]["groups"][0]["task"] == digest.UNTAGGED
    assert ("P4_probe_source", digest.UNTAGGED) in sets["anchor"]
    # The unknown tag is unassigned -- no heuristic runs for a tagged group -- and the md says which tag.
    un = {(g["eval_set"], g["task"]) for g in d["unassigned"]}
    assert un == {("cohort_ptbxl", "S9.9")}
    md = (tmp_path / "d.md").read_text()
    assert "`S9.9`" in md.split("## Unassigned")[1]


def test_digest_blocked_families_and_sensitivity(registry, tmp_path):
    d = digest.write_digest(registry, tmp_path / "d.md")
    fam = _fam(d)
    # Sensitivity holds the S6.2-tagged group AND the anchor's own
    # outer_fold_all group (fold 0): the two record distinct policies for one
    # identity, so together they are the policy sweep. Nothing else lands there.
    sens = fam["sensitivity"]
    assert sens["n_groups"] == 2 and sens["n_paper_ready"] == 2
    assert {g["split"] for g in sens["groups"]} == {"outer_fold_0", "outer_fold_1"}
    assert {g["policy"] for g in sens["groups"]} == {"any_positive", "drop_conflicting"}
    assert {g["task"] for g in sens["groups"]} == {"S0.1", "S6.2"}
    # The S6.2 group is not filed under the anchor even though it has the anchor's key.
    assert not any(g["task"] == "S6.2" for g in fam["anchor"]["groups"])
    # A proxy family is blocked only when neither it nor its cross-filed rows
    # (groups its eval sets produced under another task) contain a citable group.
    for f in d["families"]:
        blocked = f["n_paper_ready"] == 0 and not f["related_paper_ready"]
        assert (f["key"] in d["blocked_families"]) == blocked, f["key"]
    assert "synth_alignment" in d["blocked_families"]
    assert fam["phenotype"]["related_paper_ready"] > 0  # the anchor's citable P2 rows
    assert "phenotype" not in d["blocked_families"]
    for key in ("anchor", "replication", "representation", "fragility", "baselines", "objective", "sensitivity"):
        assert key not in d["blocked_families"]
    md = (tmp_path / "d.md").read_text()
    blocked_section = md.split("## What is still blocked")[1]
    assert "Synthesised alignment" in blocked_section and "Shortcut probes" in blocked_section
    assert "Anchor re-baseline" not in blocked_section


def test_digest_policy_is_unknown_unless_noted(registry, tmp_path):
    """No default policy is ever asserted: rows without a policy token print
    'unknown'; rows with one print exactly what they recorded."""
    digest.write_digest(registry, tmp_path / "d.md")
    md = (tmp_path / "d.md").read_text()
    anchor_all = [ln for ln in md.splitlines() if ln.startswith("| `outer_fold_all`") and "anchor_good_disco" in ln]
    assert any("task=S0.1 / policy=any_positive" in ln for ln in anchor_all)
    assert any("task=S6.2 / policy=drop_conflicting" in ln for ln in anchor_all)
    cohort = [ln for ln in md.splitlines() if ln.startswith("| `cohort_code15`")]
    assert cohort and all(f"task={digest.UNTAGGED} / policy=unknown" in ln for ln in cohort)
    assert "any_positive" not in "".join(cohort)
    assert "policy=unknown" in md.split("## How to read this file")[1].split("## ")[0]


def test_shared_registry_key_is_flagged(tmp_path):
    """Two tasks under one registry key (src/run.py gives the S6.2 runs the
    anchor's key on the same fold) are two digest groups that name each
    other, while paper_ready sees one group."""
    rows = [_row(ANCHOR, "P2_gap", "delta_tpr_at_5", 0.3, s, notes="task=S0.1 policy=any_positive") for s in SEEDS]
    rows += [_row(ANCHOR, "P2_gap", "delta_tpr_at_5", 0.1, s, notes="task=S6.2 policy=drop_conflicting",
                  run_id=f"anchor_rebaseline_policy_drop_conflicting_f0_s{s}") for s in SEEDS]
    d = digest.build_digest(rows, generated="t", sha="s")
    fam = _fam(d)
    assert len(paper_ready(rows)) == 1 and d["n_paper_ready"] == 2
    assert fam["anchor"]["n_groups"] == 1 and fam["sensitivity"]["n_groups"] == 2
    anchor_group = fam["anchor"]["groups"][0]
    assert anchor_group["shares_key_with"] == ["task=S6.2 policy=drop_conflicting"]
    assert "registry key shared with task=S6.2 policy=drop_conflicting" in digest.render_markdown(d)


def test_sensitivity_is_a_sweep_not_a_policy_value():
    """A single group under a non-default policy is not a sensitivity result;
    the same configuration under two recorded policies is."""
    rows = [_row(ANCHOR, "P2_gap", "delta_tpr_at_5", 0.3, s, notes="task=S0.1 policy=majority_tie_positive")
            for s in SEEDS]
    d = digest.build_digest(rows, generated="t", sha="s")
    fam = _fam(d)
    assert fam["anchor"]["n_groups"] == 1
    assert fam["sensitivity"]["n_groups"] == 0
    assert "sensitivity" in d["blocked_families"]

    rows += [_row(ANCHOR, "P2_gap", "delta_tpr_at_5", 0.1, s, split="outer_fold_1", notes="policy=drop_conflicting")
             for s in SEEDS]
    d = digest.build_digest(rows, generated="t", sha="s")
    fam = _fam(d)
    assert fam["sensitivity"]["n_groups"] == 2
    assert {g["policy"] for g in fam["sensitivity"]["groups"]} == {"majority_tie_positive", "drop_conflicting"}

    # Unknown-policy rows never count as a second policy.
    rows = [_row(ANCHOR, "P2_gap", "delta_tpr_at_5", 0.3, s, notes="policy=any_positive") for s in SEEDS]
    rows += [_row(ANCHOR, "P2_gap", "delta_tpr_at_5", 0.3, s, split="outer_fold_1") for s in SEEDS]
    d = digest.build_digest(rows, generated="t", sha="s")
    assert _fam(d)["sensitivity"]["n_groups"] == 0
    # A sweep-axis token files a group under sensitivity on its own.
    rows = [_row(ANCHOR, "P2_gap", "delta_tpr_at_5", 0.3, s, notes="task=S6.2 mask_ratio=0.75 policy=any_positive")
            for s in SEEDS]
    assert _fam(digest.build_digest(rows, generated="t", sha="s"))["sensitivity"]["n_groups"] == 1


def test_fragility_hint_states_p1_worst_semantics():
    """battery.run_p1 registers P1_worst as the lowest corrupted tpr_at_5,
    not a delta; the hint must say so or the writer will call it a loss."""
    hint = digest.FAMILY_BY_KEY["fragility"].hints
    assert "lowest corrupted TPR@5%" in hint
    assert "`tpr_at_5`" in hint
    assert "NOT a delta" in hint
    assert "separate `delta_tpr_at_5` row" in hint
    from src.compass import battery

    assert "lowest corrupted ``tpr_at_5``" in battery.run_p1.__doc__


def test_digest_empty_registry(tmp_path):
    d = digest.write_digest(tmp_path / "missing.jsonl", tmp_path / "d.md")
    assert d["n_rows"] == 0
    assert set(d["blocked_families"]) == {f.key for f in digest.FAMILIES}
    assert "not even hedged" in (tmp_path / "d.md").read_text()


def test_digest_json_is_stable_without_timestamp(registry, tmp_path):
    digest.write_digest(registry, tmp_path / "a.md")
    digest.write_digest(registry, tmp_path / "b.md")
    a, b = (tmp_path / "a.json").read_bytes(), (tmp_path / "b.json").read_bytes()
    assert a == b
    assert "generated" not in json.loads(a)
    assert "- generated:" in (tmp_path / "a.md").read_text()


def test_digest_cli(registry, tmp_path, capsys):
    out = tmp_path / "x.md"
    assert digest.main(["--registry", str(registry), "--out", str(out)]) == 0
    assert out.exists() and out.with_suffix(".json").exists()
    assert "paper-ready" in capsys.readouterr().out


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------


def test_build_tables_and_figure(registry, tmp_path, capsys):
    rows = list(read(registry))
    tdir, fdir = tmp_path / "tables", tmp_path / "figures"
    report = build.build_all(rows, tdir, fdir)
    assert "3 S6.2 sensitivity row(s) set aside" in capsys.readouterr().out

    for name in build.TABLES:
        tex = (tdir / f"{name}.tex").read_text()
        assert _balanced(tex), name
        assert tex.startswith("%% GENERATED")
        assert report[name].kind == "table"
        assert tex.count(build.BLOCKED) == report[name].blocked
        if name not in ("subgroups", "utility"):  # s6_tables' '--' cells are by design and not logged
            assert _body_count(tex, build.NOT_MEASURED) == report[name].not_measured, name

    # Battery: one row per configuration -- the anchor, the citable baseline
    # and three S4.1 arms (mse_align pools two encoders into ONE row); the
    # provisional baseline is not a configuration. The baseline's P1 cell is
    # not measured by design: '--', not blocked.
    battery = (tdir / "battery.tex").read_text()
    labels = _row_labels(battery)
    assert labels == [build.ANCHOR_LABEL, "Age + sex logistic regression", "Objective: none ($\\beta=0$)",
                      "Objective: none\\_joint ($\\beta=0$)", "Objective: mse\\_align ($\\beta=0.25$)"]
    assert "baseline\\_random" not in battery and "Random ranking" not in battery
    assert report["battery"].blocked == 0 and report["battery"].not_measured == 1
    demo = _line(battery, "Age + sex logistic regression")
    assert demo.split(" & ")[1] == build.NOT_MEASURED
    # Phenotype: anchor + the citable baseline, raw and L2 frames of both
    # definitions (no DA rows exist, so no DA row is printed); only AUROC
    # abnormal is missing -> '--'.
    assert report["phenotype"].blocked == 0
    assert report["phenotype"].not_measured == 2 * 2 * 2
    # Baselines: the documented models by name and the five-fold S3.5
    # comparators; demographics has every cell, the others are blocked.
    baselines = (tdir / "baselines.tex").read_text()
    missing = len(digest.BASELINE_MODELS) - 1 + len(digest.FOUNDATION_TABLE_MODELS)
    assert report["baselines"].blocked == missing * len(build.BASELINE_COLUMNS)
    for label in ("Random ranking", "Age + sex logistic regression", "+ conduction labels",
                  "Classical features + GBM", "ST-MEM off-the-shelf, native preprocessing",
                  "ST-MEM off-the-shelf, our input band", build.ANCHOR_LABEL):
        assert label in baselines
    assert "SEP token" not in baselines  # fold 0 only: battery, not the five-fold comparison
    assert build.BLOCKED not in _line(baselines, "Age + sex logistic regression")
    anchor_line = _line(baselines, build.ANCHOR_LABEL)
    assert build.BLOCKED not in anchor_line and "anchor_good_disco" not in anchor_line
    # Objective: one row per (arm, beta); mse_align pools two encoders.
    assert report["objective"].blocked == 0
    objective = (tdir / "objective.tex").read_text()
    labels = [ln.split(" & ")[:2] for ln in objective.splitlines() if ln.endswith(r"\\") and "Objective" not in ln]
    assert labels == [["none", "0"], ["none\\_joint", "0"], ["mse\\_align", "0.25"]]
    # No anchor row (the notes name the fold-0 reference row in battery.tex).
    body = [ln for ln in objective.splitlines() if not ln.startswith("%%")]
    assert not any("anchor" in ln.lower() for ln in body)
    assert "Encoder" not in objective and "P1 worst" not in objective
    # Representation: no S4.x S2.3 rows in this registry -> one blocked arm
    # row; the anchor's fold-0 row has the probes it registered.
    assert report["representation"].blocked == len(build.REPRESENTATION_COLUMNS)

    assert report["p1_curves"].kind == "figure"
    # Lines: the anchor, the two S4.1 controls (none, none_joint) and the
    # mse_align arm (its two encoders pooled into one line, as in the tables).
    assert report["p1_curves"].drawn == 4 and not report["p1_curves"].skipped
    pdf = fdir / "p1_curves.pdf"
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"

def test_objective_table_pools_encoders(registry, tmp_path):
    rows = list(read(registry))
    ready, _ = build.reporting_groups(paper_ready(rows))
    arms = build.objective_arms(ready)
    assert list(arms) == [("none", 0.0), ("none_joint", 0.0), ("mse_align", 0.25)]
    assert arms[("mse_align", 0.25)] == STUDY_MSE
    pooled = build.select_many(ready, STUDY_MSE, "P2_near_normal", "tpr_at_5")
    assert len(pooled) == 6 and {r["model"] for r in pooled} == {c[0] for c in STUDY_MSE}
    build.build_objective_table(ready, tmp_path / "o.tex")
    line = next(ln for ln in (tmp_path / "o.tex").read_text().splitlines() if ln.startswith("mse"))
    assert build.OBJECTIVE_COLUMNS[0][0] == "P2_near_normal"
    assert line.split(" & ")[2] == build.fmt(pooled)
    # none_joint under the other spelling (objective 'none', joint model) is the same arm.
    alt = [_row(("none_joint_joint_b0_f0_s1", "none", 0.0), "P2_abnormal", "tpr_at_5", 0.5, s, notes=STUDY_NOTES)
           for s in SEEDS]
    ready2, _ = build.reporting_groups(paper_ready(rows + alt))
    assert build.objective_arms(ready2)[("none_joint", 0.0)] == [("none_joint_joint_b0_f0_s0", "none_joint", 0.0),
                                                                ("none_joint_joint_b0_f0_s1", "none", 0.0)]


def test_objective_table_model_filter(registry, tmp_path, monkeypatch):
    rows = list(read(registry))
    ready, _ = build.reporting_groups(paper_ready(rows))
    out = tmp_path / "objective.tex"
    one = STUDY_MSE[0][0]
    assert build.build_objective_table(ready, out, model=one) == 0
    tex = out.read_text()
    assert "mse\\_align & 0.25" in tex and "none" not in tex
    assert build.select_many(ready, [STUDY_MSE[0]], "P2_abnormal", "tpr_at_5") is not None
    # CLI flag reaches the table; an unknown encoder yields the all-blocked fallback.
    monkeypatch.setenv("SBN_REGISTRY", str(registry))
    monkeypatch.setenv("SBN_TABLE_DIR", str(tmp_path / "t"))
    monkeypatch.setenv("SBN_FIGURE_DIR", str(tmp_path / "f"))
    assert build.main(["--only", "objective", "--objective-model", one]) == 0
    assert build.OBJECTIVE_MODEL == one
    assert (tmp_path / "t" / "objective.tex").read_text().count(build.BLOCKED) == 0
    assert build.main(["--only", "objective", "--objective-model", "nonexistent"]) == 0
    assert (tmp_path / "t" / "objective.tex").read_text().count(build.BLOCKED) == (
        len(build.OBJECTIVE_ORDER) * len(build.OBJECTIVE_COLUMNS))
    build.main(["--only", "objective"])
    assert build.OBJECTIVE_MODEL is None


def test_phenotype_gap_cells_use_delta_metric(registry, tmp_path):
    """The gap is registered as delta_tpr_at_5 by p2_near_normal (and by the
    S1.8 backfill for L2_*); the table must select it under that metric, and
    there is no AUROC gap column. Raw rows come with their L2 rows (D-035)."""
    rows = list(read(registry))
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["phenotype"])
    tex = (tmp_path / "t" / "phenotype.tex").read_text()
    ready = paper_ready(rows)
    assert "AUROC gap" not in tex
    block = tex.split(f"\\textit{{{build.ANCHOR_LABEL}}}")[1].split(r"\midrule")[0]
    for prefix, deflabel in build.PHENOTYPE_DEFINITIONS:
        for frame, framelabel in build.PHENOTYPE_FRAMES[:2]:
            gap = build.fmt(build.select(ready, *ANCHOR, f"{frame}{prefix}_gap", "delta_tpr_at_5"))
            assert gap != build.BLOCKED
            line = next(ln for ln in block.splitlines() if ln.startswith(f"\\quad {deflabel}, {framelabel} &"))
            assert line.split(" & ")[3] == gap
            assert build.select(ready, *ANCHOR, f"{frame}{prefix}_gap", "tpr_at_5") is None
        assert f"\\quad {deflabel}, raw &" in block and f"\\quad {deflabel}, L2" in block

def test_phenotype_main_is_the_duration_aware_six_label_subset(registry, tmp_path):
    """Main-text Table 3: one row per model with phenotype.tex's six-label L2 cells under display names; no raw, DA
    or normal_ecg row (those stay in the supplement's phenotype.tex). The gap cell carries the fold-clustered interval,
    so it is '--' when the gap rows span one fold (the synthetic anchor: fold 0 only)."""
    rows = list(read(registry))
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["phenotype", "phenotype_main"])
    main = (tmp_path / "t" / "phenotype_main.tex").read_text()
    full = (tmp_path / "t" / "phenotype.tex").read_text()
    assert _balanced(main)
    body = main.split(r"\midrule", 1)[1]
    assert "raw" not in body and "offset" not in body and "DA" not in body and "normal\\_ecg" not in main
    assert build.ANCHOR_LABEL == "CinC encoder (entry 2813)"  # the display name the paper uses
    # the anchor's level cells are the full table's L2 cells (same pooling, same formatting)
    full_l2 = next(ln for ln in full.split(f"\\textit{{{build.ANCHOR_LABEL}}}")[1].splitlines()
                   if ln.startswith("\\quad six-label, L2"))
    main_l2 = _line(main, build.PHENOTYPE_MAIN_ROWS[build.ANCHOR_LABEL])
    f_cells, m_cells = full_l2.split(" & ")[1:], main_l2.split(" & ")[1:]
    gap = [c[0] for c in build.PHENOTYPE_COLUMNS].index("gap")
    assert [c for i, c in enumerate(f_cells) if i != gap] == [c for i, c in enumerate(m_cells) if i != gap]
    assert m_cells[gap] == build.NOT_MEASURED
    # documented comparators without a run keep blocked cells; nothing is invented
    assert report["phenotype_main"].blocked == main.count(build.BLOCKED)
    assert "ST-MEM" in main and "ResNet-1D" in main  # plain model names (author request 2026-12-17)
    # the non-ECG reference and every documented ECG-based family are rows of the main table (review V-01):
    # the text says "every ECG-based model family" shows the gap, so the reader must see the model that has none
    for key in ("baseline_demographics", "baseline_classical_gbm", "baseline_demographics_plus_labels"):
        assert build.BASELINE_MODELS[key] in build.PHENOTYPE_MAIN_ROWS
    assert "LR (age, sex)" in build.PHENOTYPE_MAIN_ROWS.values()


def test_phenotype_main_gap_cell_is_fold_clustered(tmp_path):
    """Five folds x three seeds: the gap cell is the mean over rows with the fold-clustered t interval
    (src.eval.metrics.fold_clustered_interval of the per-fold seed means), narrower than the per-run envelope."""
    from src.eval.metrics import fold_clustered_interval

    rows, per_fold = [], {}
    for k in range(5):
        vals = [0.30 + 0.02 * k + 0.01 * s for s in SEEDS]
        per_fold[k] = sum(vals) / len(vals)
        for s, v in zip(SEEDS, vals):
            rid = f"anchor_rebaseline_f{k}_s{s}"
            for es, m, x in (("L2_P2_gap", "delta_tpr_at_5", v), ("L2_P2_near_normal", "tpr_at_5", 0.3),
                             ("L2_P2_abnormal", "tpr_at_5", 0.6), ("L2_P2_near_normal", "auroc", 0.75),
                             ("L2_P2_abnormal", "auroc", 0.9)):
                rows.append(_row(ANCHOR, es, m, x, s, split=f"outer_fold_{k}", run_id=rid, notes=ANCHOR_NOTES))
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["phenotype_main"])
    main = (tmp_path / "t" / "phenotype_main.tex").read_text()
    line = _line(main, build.PHENOTYPE_MAIN_ROWS[build.ANCHOR_LABEL])
    gap_cell = line.split(" & ")[1 + [c[0] for c in build.PHENOTYPE_COLUMNS].index("gap")]
    c = fold_clustered_interval(per_fold)
    mean = sum(per_fold.values()) / 5
    assert gap_cell == f"{mean:.3f} \\small{{[{c['ci_low']:.3f}, {c['ci_high']:.3f}]}}"
    assert c["ci_low"] > 0.30 - CI  # inside the envelope (lowest per-run ci_low) the old cell printed


def test_build_cell_values_trace_to_rows(registry, tmp_path):
    """Every battery cell is recomputed here, independently of build.cell:
    the rows of every paper-ready reporting-fold group whose (model,
    objective, beta) belongs to the row's configuration."""
    rows = list(read(registry))
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["battery"])
    tex = (tmp_path / "t" / "battery.tex").read_text()
    ready, _, _ = build.prepare(rows)
    configs = {c.label: c for c in build.all_configurations(ready)}
    checked = 0
    for line in tex.split(r"\midrule", 1)[1].splitlines():
        if not line.endswith(r"\\"):
            continue
        label, *cells = line.rstrip(" \\").split(" & ")
        cfg = configs[label]
        for (es, metric, _), c in zip(build.BATTERY_COLUMNS, cells):
            pooled = [r for k, g in paper_ready(rows).items() if (k[0], k[1], k[2]) in cfg.keys
                      and build.is_reporting_split(k[3]) and k[4] == es and k[5] == metric and
                      not any(build.is_sweep_row(x) for x in g) for r in g]
            assert c.replace(build.PARTIAL_MARK, "") == (build.fmt(pooled) if pooled else build.NOT_MEASURED)
            checked += 1
    assert checked == len(configs) * len(build.BATTERY_COLUMNS)

def test_sweep_rows_never_pool_and_mixed_policies_block(tmp_path, capsys):
    """S6.2 rows share the anchor's key (src/run.py writes outer_fold_<k> for
    them too): they are set aside, and any other pool of two recorded
    policies is blocked rather than averaged."""
    rows = [_row(ANCHOR, "P2_near_normal", "tpr_at_5", 0.3, s, notes="task=S0.1 policy=any_positive") for s in SEEDS]
    rows += [_row(ANCHOR, "P2_near_normal", "tpr_at_5", 0.7, s, notes="task=S6.2 policy=drop_conflicting",
                  run_id=f"anchor_rebaseline_policy_drop_conflicting_f0_s{s}") for s in SEEDS]
    kept, aside = build.set_aside_sweeps(rows)
    assert aside == 3 and all(not build.is_sweep_row(r) for r in kept)
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["battery"])
    tex = (tmp_path / "t" / "battery.tex").read_text()
    assert "0.300" in tex and "0.500" not in tex and "0.700" not in tex

    # Same key, two policies, neither tagged S6.2: blocked, and the build says why.
    rows = [_row(ANCHOR, "P2_near_normal", "tpr_at_5", 0.3, s, notes="task=S0.1 policy=any_positive") for s in SEEDS]
    rows += [_row(ANCHOR, "P2_near_normal", "tpr_at_5", 0.7, s, split="outer_fold_1",
                  notes="task=S0.1 policy=exam_level") for s in SEEDS]
    ready = paper_ready(rows)
    assert len(ready) == 2
    capsys.readouterr()
    assert build.select(ready, *ANCHOR, "P2_near_normal", "tpr_at_5") is None
    assert "2 label policies (any_positive, exam_level)" in capsys.readouterr().out
    # Unknown-policy rows do not count as a second policy.
    rows = [_row(ANCHOR, "P2_near_normal", "tpr_at_5", 0.3, s, notes="policy=any_positive") for s in SEEDS]
    rows += [_row(ANCHOR, "P2_near_normal", "tpr_at_5", 0.5, s, split="outer_fold_1") for s in SEEDS]
    assert len(build.select(paper_ready(rows), *ANCHOR, "P2_near_normal", "tpr_at_5")) == 6


def test_only_reporting_folds_pool(tmp_path, capsys):
    """An inner (selection) fold and a suffixed outer split are each
    non-reporting: neither reaches a cell, however citable they look."""
    rows = []
    for split, base in (("outer_fold_0", 0.3), ("outer_fold_0_policy_drop_conflicting", 0.7), ("inner_fold_1", 0.9)):
        for seed in SEEDS:
            rows.append(_row(ANCHOR, "P2_near_normal", "tpr_at_5", base, seed, split=split))
    # A configuration that exists only on a selection fold gets no row at all.
    for seed in SEEDS:
        rows.append(_row(STUDY_MSE[0], "P2_near_normal", "tpr_at_5", 0.8, seed, split="inner_fold_0"))
    ready = paper_ready(rows)
    assert len(ready) == 4
    kept, dropped = build.reporting_groups(ready)
    assert len(kept) == 1 and dropped == 3
    g = build.select(ready, *ANCHOR, "P2_near_normal", "tpr_at_5")
    assert len(g) == 3 and all(r["split"] == "outer_fold_0" for r in g)
    assert build.fmt(g).startswith("0.300 ")
    assert build.configs_in(ready) == [ANCHOR]

    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["battery"])
    tex = (tmp_path / "t" / "battery.tex").read_text()
    assert "0.300" in tex and "0.633" not in tex and STUDY_MSE[0][0].replace("_", r"\_") not in tex
    assert "3 paper-ready group(s) on non-reporting splits excluded" in capsys.readouterr().out
    for split in ("outer_fold_0", "outer_fold_12"):
        assert build.is_reporting_split(split)
    for split in ("inner_fold_1", "outer_fold_0_policy_x", "outer_fold_", "outer_fold_all"):
        assert not build.is_reporting_split(split)


def test_pooling_across_folds(tmp_path):
    """Two reporting folds for one cell pool into one mean and one envelope."""
    rows = []
    for split, base in (("outer_fold_0", 0.3), ("outer_fold_1", 0.5)):
        for seed in SEEDS:
            rows.append(_row(ANCHOR, "P2_near_normal", "tpr_at_5", base, seed, split=split))
    ready = paper_ready(rows)
    assert len(ready) == 2
    g = build.select(ready, *ANCHOR, "P2_near_normal", "tpr_at_5")
    assert len(g) == 6
    assert build.fmt(g).startswith("0.400 ")
    assert f"[{0.3 - CI:.3f}, {0.5 + CI:.3f}]" in build.fmt(g)


def test_anchor_identified_by_config_tag_or_run_id(tmp_path):
    """The anchor is (anchor_good_disco, mse_align, 1.0), a task=S0.1 group,
    or an anchor_rebaseline_f<k>_s<s> run; a policy-sweep run_id is not."""
    tagged = ("some_encoder", "mse_align", 1.0)
    rows = [_row(tagged, "outer_fold_all", "tpr_at_5", 0.3, s, notes="task=S0.1 policy=any_positive") for s in SEEDS]
    rows += [_row(STUDY_MSE[0], "outer_fold_all", "tpr_at_5", 0.3, s) for s in SEEDS]
    ready = paper_ready(rows)
    key = next(k for k in ready if k[0] == "some_encoder")
    assert build.is_anchor(key, ready[key])
    study_key = next(k for k in ready if k[0] == STUDY_MSE[0][0])
    assert not build.is_anchor(study_key, ready[study_key])
    assert build.is_anchor((*build.ANCHOR_CONFIG, "outer_fold_0", "x", "tpr_at_5"), [])
    assert not build.is_anchor(("anchor_good_disco", "mse_align", 0.5, "outer_fold_0", "x", "tpr_at_5"), [])
    assert build.is_anchor(("m", "o", None, "s", "e", "t"), [{"run_id": "anchor_rebaseline_f3_s1"}])
    assert not build.is_anchor(("m", "o", None, "s", "e", "t"),
                               [{"run_id": "anchor_rebaseline_policy_exam_level_f3_s1"}])
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["baselines"])
    tex = (tmp_path / "t" / "baselines.tex").read_text()
    assert build.ANCHOR_LABEL + " &" in tex and "cross" not in tex


def test_baseline_duplicate_labels_carry_config(tmp_path):
    rows = []
    for objective in ("supervised", "supervised_v2"):
        cfg = ("baseline_classical_gbm", objective, None)
        rows += [_row(cfg, "outer_fold_all", "tpr_at_5", 0.3, s, notes="task=S3.3 policy=any_positive") for s in SEEDS]
    rows += [_row(("baseline_extra", "supervised", None), "outer_fold_all", "tpr_at_5", 0.3, s) for s in SEEDS]
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["baselines"])
    tex = (tmp_path / "t" / "baselines.tex").read_text()
    labels = [ln.split(" & ")[0] for ln in tex.splitlines() if ln.startswith("Classical features")]
    assert len(labels) == 2 and len(set(labels)) == 2
    assert all("supervised" in lab for lab in labels)
    assert r"baseline\_extra / supervised" in tex  # an undocumented baseline_* model is still listed


def test_tex_escapes_special_characters():
    assert build._tex("a_b&c#d$e%f{g}") == r"a\_b\&c\#d\$e\%f\{g\}"
    assert build._tex("plain") == "plain"


def test_figure_is_byte_reproducible(registry, tmp_path):
    rows = list(read(registry))
    ready, _ = build.reporting_groups(paper_ready(rows))
    # Same figure name in two directories: figstyle writes the name into the PDF Title.
    a, b = tmp_path / "a" / "p1_curves.pdf", tmp_path / "b" / "p1_curves.pdf"
    assert build.build_p1_curves(ready, a) == 4
    assert build.build_p1_curves(ready, b) == 4
    assert a.read_bytes() == b.read_bytes()
    assert b"CreationDate" not in a.read_bytes()
    assert (a.parent / "p1_curves.png").exists() and (a.parent / "p1_curves.caption.md").exists()


def test_figure_skipped_without_p1_rows(registry_no_p1, tmp_path, capsys):
    rows = list(read(registry_no_p1))
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["p1_curves"])
    assert report["p1_curves"].skipped and report["p1_curves"].drawn == 0
    assert not (tmp_path / "f" / "p1_curves.pdf").exists()
    assert "skip" in capsys.readouterr().out


def test_build_empty_registry_is_all_blocked(tmp_path):
    """With no rows every documented row is blocked -- never '--': a
    configuration with no run is pending, not 'not measured'."""
    report = build.build_all([], tmp_path / "t", tmp_path / "f")
    assert report["battery"].blocked == len(build.BATTERY_COLUMNS)
    assert report["phenotype"].blocked == (len(build.PHENOTYPE_DEFINITIONS) * len(build.PHENOTYPE_FRAMES)
                                           * len(build.PHENOTYPE_COLUMNS))
    assert report["baselines"].blocked == (len(build.BASELINE_MODELS) + len(digest.FOUNDATION_TABLE_MODELS) + 1
                                           ) * len(build.BASELINE_COLUMNS)
    assert report["objective"].blocked == len(build.OBJECTIVE_ORDER) * len(build.OBJECTIVE_COLUMNS)
    # The five-fold anchor row, the arms placeholder and the fold-0 anchor row (D-067 top block).
    assert report["representation"].blocked == 3 * len(build.REPRESENTATION_COLUMNS)
    assert all(b.not_measured == 0 for b in report.values() if b.kind == "table")
    assert report["p1_curves"].skipped
    for name in build.TABLES:
        tex = (tmp_path / "t" / f"{name}.tex").read_text()
        assert _balanced(tex), name
    baselines = (tmp_path / "t" / "baselines.tex").read_text()
    assert build.ANCHOR_LABEL in baselines and "+ conduction labels" in baselines

def test_build_cli_only_and_check(registry, registry_no_p1, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SBN_REGISTRY", str(registry))
    monkeypatch.setenv("SBN_TABLE_DIR", str(tmp_path / "t"))
    monkeypatch.setenv("SBN_FIGURE_DIR", str(tmp_path / "f"))
    assert build.main(["--only", "objective"]) == 0
    assert (tmp_path / "t" / "objective.tex").exists()
    assert not (tmp_path / "t" / "phenotype.tex").exists()
    # --check fails while any table cell is blocked (documented baselines
    # without a run), and passes for a table whose gaps are only '--'.
    assert build.main(["--only", "baselines", "--check"]) == 1
    assert build.main(["--only", "phenotype", "--check"]) == 0
    assert build.main(["--only", "objective", "--check"]) == 0
    # A skipped figure is a warning, not a --check failure.
    monkeypatch.setenv("SBN_REGISTRY", str(registry_no_p1))
    capsys.readouterr()
    assert build.main(["--only", "p1_curves", "--check"]) == 0
    assert "warning" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        build.main(["--only", "nonsense"])


def test_modules_import_without_side_effects(tmp_path):
    """Importing must not write to paper/ or docs/; only main() does."""
    import importlib

    before = {p: p.stat().st_mtime for p in build.TABLE_DIR.glob("*.tex")} if build.TABLE_DIR.exists() else {}
    importlib.reload(digest)
    importlib.reload(build)
    after = {p: p.stat().st_mtime for p in build.TABLE_DIR.glob("*.tex")} if build.TABLE_DIR.exists() else {}
    assert before == after


# --------------------------------------------------------------------------
# Configuration pooling, run-id disambiguation, D-035 / D-034 guards
# --------------------------------------------------------------------------

STMEM = ("stmem_offshelf", "st_mem_offshelf", None)
STMEM_NOTES = "task=S3.5 policy=any_positive"


def _stmem_rows() -> list[dict]:
    """configs/baselines/stmem_offshelf_sep.yaml registers model=stmem_offshelf:
    on fold 0 the SEP runs share the native runs' registry key exactly."""
    rows = []
    for s in SEEDS:
        for fold in (0, 1):
            rows.append(_row(STMEM, "outer_fold_all", "tpr_at_5", 0.41, s, split=f"outer_fold_{fold}",
                             run_id=f"stmem_offshelf_f{fold}_s{s}", notes=STMEM_NOTES))
        rows.append(_row(STMEM, "outer_fold_all", "tpr_at_5", 0.20, s, split="outer_fold_0",
                         run_id=f"stmem_offshelf_sep_f0_s{s}", notes=STMEM_NOTES))
    return rows


def test_sep_variant_never_pools_into_native(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "DROP_EMPTY_ROWS", False)  # inspects '--' rows
    rows = _stmem_rows()
    # The collision is real: the registry's own gate sees one fold-0 group of six rows.
    fold0 = [g for k, g in paper_ready(rows).items() if k[3] == "outer_fold_0"]
    assert len(fold0) == 1 and len(fold0[0]) == 6
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["baselines", "battery"])
    assert report["baselines"].blocked > 0  # the documented rows without runs
    baselines = (tmp_path / "t" / "baselines.tex").read_text()
    native = _line(baselines, "ST-MEM off-the-shelf, native preprocessing")
    assert native.split(" & ")[1].startswith("0.410 ") and "0.200" not in baselines
    battery = (tmp_path / "t" / "battery.tex").read_text()
    _line(battery, "ST-MEM off-the-shelf, native preprocessing")
    # Its own row (no battery eval sets in this registry, so '--'), never merged into native.
    sep = _line(battery, digest.FOUNDATION_MODELS["stmem_offshelf_sep"] + "")
    assert sep.rstrip(" \\").split(" & ")[1:] == [build.NOT_MEASURED] * len(build.BATTERY_COLUMNS)
    # The input rows (and so the registry) are untouched.
    assert all(r["model"] == "stmem_offshelf" for r in rows)
    moved = digest.disambiguate(rows)
    assert {r["model"] for r in moved if r["run_id"].startswith("stmem_offshelf_sep_")} == {"stmem_offshelf_sep"}
    assert all(r["registry_model"] == "stmem_offshelf" for r in moved if "registry_model" in r)
    assert {r["model"] for r in moved if not r["run_id"].startswith("stmem_offshelf_sep_")} == {"stmem_offshelf"}
    # The digest keeps them apart too and says how.
    d = digest.build_digest(rows, generated="t", sha="s")
    groups = [g for f in d["families"] for g in f["groups"]]
    sep_g = [g for g in groups if g["model"] == "stmem_offshelf_sep"]
    assert len(sep_g) == 1 and sep_g[0]["registry_models"] == ["stmem_offshelf"]
    assert sep_g[0]["mean"] == pytest.approx(0.20)
    assert "registered as model=stmem_offshelf" in digest.render_markdown(d)
    assert all(g["mean"] == pytest.approx(0.41) for g in groups if g["model"] == "stmem_offshelf")


def test_raw_p2_columns_always_have_l2_counterpart():
    for cols in (build.BATTERY_COLUMNS, build.OBJECTIVE_COLUMNS, build.BASELINE_COLUMNS):
        sets = [c[0] for c in cols]
        build.check_l2_paired(sets)
        for i, es in enumerate(sets):
            if es in build.L2_COUNTERPART:
                assert sets[i + 1] == build.L2_COUNTERPART[es], "L2 column sits next to its raw column"
    assert [f for f, _ in build.PHENOTYPE_FRAMES][:2] == ["", "L2_"]
    with pytest.raises(ValueError, match="D-035"):
        build.check_l2_paired(["P2_near_normal", "P3_hard_negatives"])
    with pytest.raises(ValueError, match="D-035"):
        build.check_l2_paired(["P2n_near_normal"])
    build.check_l2_paired(["L2_P2n_near_normal", "outer_fold_all"])  # L2 alone is fine


def test_uncentred_cosine_is_never_a_column():
    assert not {c[0] for c in build.REPRESENTATION_COLUMNS} & build.SUPERSEDED_EVAL_SETS
    with pytest.raises(ValueError, match="D-034"):
        build.check_centred(["S23_interlead_cosine_cls"])


def _repr_rows(arm: str, beta: float, encoders, value: float, fold: int = 0) -> list[dict]:
    """representation.py rows of S4.x encoders: one probe seed (0) per encoder."""
    rows = []
    for p in encoders:
        cfg = (f"{arm}_per_lead_b{beta:g}_f{fold}_s{p}", arm, float(beta))
        rid = f"repr2_{cfg[0]}_f{fold}_s0"
        for es, metric in (("S23_interlead_cosine_centred_cls", "cosine"), ("S23_interlead_cosine_cls", "cosine"),
                           ("S23_lead_specific_share_cls", "share")):
            rows.append(_row(cfg, es, metric, value + 0.01 * p, 0, split=f"outer_fold_{fold}", run_id=rid,
                             notes="task=S2.3 policy=any_positive"))
    return rows


def test_representation_gated_at_arm_level(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "DROP_EMPTY_ROWS", False)  # inspects '--' rows
    rows = (_repr_rows("contrastive_align", 0.25, (0, 1, 2), 0.80)     # 3 encoders: citable arm
            + _repr_rows("barlow_leads", 1.0, (0, 1), 0.70)             # 2 encoders: below the bar
            + _repr_rows("none", 0.0, (0, 1, 2), 0.30)
            + _repr_rows("none", 0.0, (0, 1, 2), 0.99, fold=1))         # S4X control encoders on fold 1
    # Per-encoder registry groups have one seed each: paper_ready admits none.
    assert paper_ready(rows) == {}
    ready, _, _ = build.prepare(rows)
    assert all(len({(r["model"], r["seed"]) for r in g}) == 3 for g in ready.arm_repr.values())
    assert not any(k[4] == "S23_interlead_cosine_cls" for k in ready.arm_repr)  # uncentred never gated in
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["representation"])
    tex = (tmp_path / "t" / "representation.tex").read_text()
    contrastive = _line(tex, "Objective: contrastive\\_align ($\\beta=0.25$)").rstrip(" \\").split(" & ")
    expect = [r for r in rows if r["objective"] == "contrastive_align"
              and r["eval_set"] == "S23_interlead_cosine_centred_cls"]
    assert contrastive[1] == build.fmt(expect)
    barlow = _line(tex, "Objective: barlow\\_leads ($\\beta=1$)").rstrip(" \\").split(" & ")
    assert barlow[1:3] == [build.NOT_MEASURED] * 2  # arm present, below the bar: '--', never a number
    none = _line(tex, "Objective: none ($\\beta=0$)").rstrip(" \\").split(" & ")
    assert none[1].startswith("0.310 ") and "0.99" not in tex  # fold-1 encoders never pool into the fold-0 arm
    assert "Centred inter-lead cosine" in tex and "S23_interlead_cosine_cls" not in tex
    # No anchor rows in this registry: its two reference rows (five-fold top block,
    # fold 0 below the arms) are blocked, the arms are not.
    assert report["representation"].blocked == 2 * len(build.REPRESENTATION_COLUMNS)


def test_partial_encoder_pool_is_marked_and_dashes_have_reasons(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(build, "DROP_EMPTY_ROWS", False)  # inspects '--' rows
    """P1 was run on one encoder of an arm: the pooled cell is marked. A
    column never measured for a configuration in the table is '--' with its
    reason; a documented configuration with no run is blocked."""
    rows = []
    for cfg in STUDY_MSE:
        for hs in SEEDS:
            rid = study_rid(cfg, hs)
            _battery(rows, cfg, 0.45, hs, rid, STUDY_NOTES)
    for hs in SEEDS:
        _p1(rows, STUDY_MSE[0], 0.45, hs, study_rid(STUDY_MSE[0], hs))
    rows.append(_row(STUDY_MSE[1], "P1_worst", "tpr_at_5", 0.1, 0, run_id=study_rid(STUDY_MSE[1], 0),
                     notes="task=S2.4 policy=any_positive"))  # one seed: below the bar
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["battery"])
    out = capsys.readouterr().out
    battery = (tmp_path / "t" / "battery.tex").read_text()
    mse = _line(battery, "Objective: mse\\_align ($\\beta=0.25$)").split(" & ")
    assert mse[1].endswith(build.PARTIAL_MARK)
    assert build.PARTIAL_MARK not in mse[2]  # P2 pools both encoders
    anchor = _line(battery, build.ANCHOR_LABEL)
    assert anchor.count(build.BLOCKED) == len(build.BATTERY_COLUMNS)  # no anchor run: blocked, not '--'
    assert report["battery"].not_measured == 0
    # A configuration present without one column: '--', logged with the reason.
    rows2 = [r for r in rows if r["eval_set"] != "L2_hard"]
    report = build.build_all(rows2, tmp_path / "t2", tmp_path / "f", only=["battery"])
    out = capsys.readouterr().out
    assert report["battery"].not_measured == 1
    assert "-- battery: Objective: mse\\_align ($\\beta=0.25$) | L2_hard/tpr_at_5: no row registered" in out


def test_labels_shared_with_handoff():
    from scripts.paper import handoff_tables as ht

    assert "cci_len7" in digest.FAMILY_LABELS
    assert ht.FAMILY_LABELS == digest.FAMILY_LABELS
    labels = {c.label for c in ht.BASELINES}
    for model, label in digest.FOUNDATION_MODELS.items():
        assert f"{digest.FOUNDATION_TASK} {label}" in labels
        assert build.baseline_label(model) == label
    assert set(digest.FOUNDATION_TABLE_MODELS) < set(digest.FOUNDATION_MODELS)


# --------------------------------------------------------------------------
# Encoder provenance (D-048 / D-050), D-047 caption note, P1 figure series
# --------------------------------------------------------------------------

#: Own encoders (random initialisation) under the S4.1 objective names they share.
OWN_NONE = ("own_cpilot_none_per_lead_b0_f0_s0", "none", 0.0)
OWN_MSE = ("own_cpilot_mse_per_lead_b1_f0_s0", "mse_align", 1.0)
STUDY_MSE1 = [study_cfg("mse_align", "per_lead", 1.0, p) for p in (0, 1, 2)]
STUDY_NONE3 = [study_cfg("none", "per_lead", 0.0, p) for p in (0, 1, 2)]


def _own_rows() -> list[dict]:
    """Objective: none / mse_align beta=1 arms (3 encoders each) and the D-050 own
    encoders under the same objectives, as the producers tag them: only the
    own encoders' head-fit rows say task=S4.OWN; their S1.8 back-fill (L2_*)
    and S2.3 rows carry those producers' tags, so a per-group task check
    cannot tell them apart -- the encoder's run_id must."""
    rows: list[dict] = []
    for cfg in STUDY_NONE3 + STUDY_MSE1:
        for hs in SEEDS:
            _battery(rows, cfg, 0.30, hs, study_rid(cfg, hs), STUDY_NOTES)
    for cfg in (OWN_NONE, OWN_MSE):
        for hs in SEEDS:
            _battery(rows, cfg, 0.90, hs, f"own_outer_{cfg[0]}_f0_s{hs}", "task=S4.OWN policy=any_positive")
    for r in rows:
        if r["eval_set"].startswith("L2_"):
            r["notes"] = "task=S1.8 policy=any_positive"
    for cfg in STUDY_NONE3 + [OWN_NONE]:
        value = 0.99 if cfg is OWN_NONE else 0.30
        rows.append(_row(cfg, "S23_interlead_cosine_centred_cls", "cosine", value, 0, run_id=f"repr2_{cfg[0]}_f0_s0",
                         notes="task=S2.3 policy=any_positive"))
    return rows


def test_encoder_arm_reads_provenance_before_objective():
    assert build.encoder_arm(*OWN_NONE) == (digest.OWN_ENCODER_TASK, "cpilot:none", 0.0, False)
    assert build.encoder_arm(*OWN_MSE)[:2] == (digest.OWN_ENCODER_TASK, "cpilot:mse_align")
    assert build.encoder_arm("own_m_mse_per_lead_b1_ext_s0", "mse_align", 1.0)[1] == "m:mse_align"
    assert "arm M (MIMIC-IV-ECG)" in build.arm_label(digest.OWN_ENCODER_TASK, "m:none", 0.0, False)
    assert "arm zz," in build.arm_label(digest.OWN_ENCODER_TASK, "zz:none", 0.0, False, tex=False)
    assert build.encoder_arm(*STUDY_NONE3[0]) == (build.STUDY_TASK, "none", 0.0, False)
    assert digest.own_encoder_arm("none_per_lead_b0_f0_s0") is None
    label = build.arm_label(*build.encoder_arm(*OWN_MSE))
    assert label.startswith("own encoder") and "random init" in label and "mse\\_align" in label
    assert not build.is_study(OWN_NONE, [{"run_id": "x", "notes": ""}])  # untagged: still not S4.1


def test_own_encoders_never_pool_into_s41_arms(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(build, "DROP_EMPTY_ROWS", False)  # inspects '--' rows
    rows = _own_rows()
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["battery", "representation", "objective"])
    battery = (tmp_path / "t" / "battery.tex").read_text()
    for label, cfgs in (("Objective: none ($\\beta=0$)", STUDY_NONE3), ("Objective: mse\\_align ($\\beta=1$)", STUDY_MSE1)):
        cells = _line(battery, label).rstrip(" \\").split(" & ")
        l2 = build.L2_COUNTERPART["P2_near_normal"]
        expect = [r for r in rows if (r["model"], r["objective"], r.get("beta")) in cfgs and r["eval_set"] == l2
                  and r["metric"] == "tpr_at_5"]
        col = 1 + [c[0] for c in build.BATTERY_COLUMNS].index(l2)
        assert cells[col] == build.fmt(expect) and "0.9" not in cells[col], label
    # OWN_MSE (arm C, MSE alignment) is the journal model (D-067): its own row, not an S4.OWN arm row.
    own = [ln for ln in battery.splitlines() if ln.startswith("own encoder")]
    assert len(own) == 1 and all("random init" in ln for ln in own) and "none" in own[0]
    assert _row_labels(battery).count(build.JOURNAL_LABEL) == 1
    assert all(_row_labels(battery).index(ln.split(" & ")[0]) > _row_labels(battery).index("Objective: none ($\\beta=0$)")
               for ln in own)
    # Representation: the S4.1 none arm pools its three encoders only; the own
    # encoder (one probe) is its own arm, below the arm-level bar: '--'.
    rep = (tmp_path / "t" / "representation.tex").read_text()
    none = _line(rep, "Objective: none ($\\beta=0$)").rstrip(" \\").split(" & ")
    assert none[1].startswith("0.300 ") and "0.99" not in rep
    own_rep = [ln for ln in rep.splitlines() if ln.startswith("own encoder")]
    assert len(own_rep) == 1 and own_rep[0].split(" & ")[1] == build.NOT_MEASURED
    objective = (tmp_path / "t" / "objective.tex").read_text()
    assert "own" not in objective and "0.9" not in objective
    assert report["battery"].blocked == len(build.BATTERY_COLUMNS)  # only the anchor (no run here)


def test_baselines_note_follows_d047(tmp_path):
    build.build_all([], tmp_path / "t", tmp_path / "f", only=["baselines"])
    notes = [ln for ln in (tmp_path / "t" / "baselines.tex").read_text().splitlines() if ln.startswith("%% ")]
    text = " ".join(notes)
    assert "D-047" in text and "UNRESOLVED" in text and "ST-MEM" in text
    assert "pretrained on MIMIC ECGs (none of our corpora)" not in text
    assert not any(n.startswith("%% D-046") for n in notes)
    # The provenance-clean pointer names the fold-matched reference row (D-052 item 6).
    assert f"'{build.ANCHOR_LABEL}, fold 0' row" in text and "never with the five-fold anchor" in text


def _on_fold(rows: list[dict], fold: int, add) -> None:
    """Run ``add(rows)`` and move the rows it appended to ``outer_fold_<fold>``."""
    before = len(rows)
    add(rows)
    for r in rows[before:]:
        r["split"] = f"outer_fold_{fold}"


def _fold_mismatch_rows() -> list[dict]:
    """The anchor and a baseline on five reporting folds, fold k shifted by
    0.05 k (so their five-fold and fold-0 means differ), and the fold-0-only
    rows the battery really has: an S4.1 arm and an own encoder."""
    rows: list[dict] = []
    for fold in range(5):
        for seed in SEEDS:
            _on_fold(rows, fold, lambda r: _battery(r, ANCHOR, 0.40 + 0.05 * fold, seed, anchor_rid(seed, fold),
                                                    ANCHOR_NOTES))
            _on_fold(rows, fold, lambda r: _battery(r, BASELINE_DEMO, 0.20 + 0.05 * fold, seed,
                                                    f"baseline_demographics_f{fold}_s{seed}",
                                                    "task=S3.2 policy=any_positive"))
    for hs in SEEDS:
        _battery(rows, STUDY_NONE[0], 0.30, hs, study_rid(STUDY_NONE[0], hs), STUDY_NOTES)
        _battery(rows, OWN_NONE, 0.35, hs, f"own_outer_{OWN_NONE[0]}_f0_s{hs}", "task=S4.OWN policy=any_positive")
    return rows


def test_battery_fold0_rows_sit_under_a_fold0_anchor(tmp_path):
    """D-052 item 6 in battery.tex: the S4.x / S4.OWN rows are fold 0, the
    anchor five folds. A fold-0 anchor row heads the fold-0 rows, after a
    midrule, and pools exactly the anchor's fold-0 rows; five-fold rows stay
    above it beside the five-fold anchor; the notes say which row to read."""
    rows = _fold_mismatch_rows()
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["battery"])
    tex = (tmp_path / "t" / "battery.tex").read_text()
    assert _balanced(tex) and report["battery"].blocked == 0
    matched_label = f"{build.ANCHOR_LABEL}, fold 0"
    labels = _row_labels(tex)
    own_label = build.arm_label(*build.encoder_arm(*OWN_NONE))
    assert labels == [build.ANCHOR_LABEL, "Age + sex logistic regression",
                      matched_label, "Objective: none ($\\beta=0$)", own_label]
    body = tex.split(r"\midrule", 1)[1].splitlines()
    i = next(n for n, ln in enumerate(body) if ln.startswith(matched_label + " & "))
    assert body[i - 1] == r"\midrule"
    l2 = build.L2_COUNTERPART["P2_near_normal"]
    col = 1 + [c[0] for c in build.BATTERY_COLUMNS].index(l2)

    def expect(fold_set):
        return build.fmt([r for r in rows if (r["model"], r["objective"], r.get("beta")) == ANCHOR
                          and r["eval_set"] == l2 and r["metric"] == "tpr_at_5"
                          and build.split_fold(r["split"]) in fold_set])

    matched = _line(tex, matched_label).rstrip(" \\").split(" & ")
    five = _line(tex, build.ANCHOR_LABEL).rstrip(" \\").split(" & ")
    assert matched[col] == expect({0}) and five[col] == expect(set(range(5)))
    assert matched[col] != five[col]
    assert all(build.PARTIAL_MARK not in c for c in matched)
    notes = " ".join(ln for ln in tex.splitlines() if ln.startswith("%% "))
    assert f"'{matched_label}'" in notes and "never with the five-fold" in notes


def test_fold_matched_layout_leaves_matching_folds_alone(registry):
    """Anchor and arms on the same folds (the fixture: fold 0 only): no
    extra anchor row, no midrule, order unchanged -- and with no anchor rows
    at all there is nothing to match."""
    ready, _, _ = build.prepare(list(read(registry)))
    configs = build.all_configurations(ready)
    assert build.fold_matched_layout(ready, configs, build.BATTERY_COLUMNS) == configs
    rows = _own_rows()  # S4.1 arms and own encoders, no anchor run
    ready, _, _ = build.prepare(rows)
    configs = build.all_configurations(ready)
    assert build.fold_matched_layout(ready, configs, build.BATTERY_COLUMNS) == configs
    assert build.config_folds(ready, configs[-1], build.BATTERY_COLUMNS) == (0,)


def test_objective_note_points_at_the_fold0_anchor(registry, tmp_path):
    ready, _, _ = build.prepare(list(read(registry)))
    build.build_objective_table(ready, tmp_path / "o.tex")
    notes = " ".join(ln for ln in (tmp_path / "o.tex").read_text().splitlines() if ln.startswith("%% "))
    assert f"'{build.ANCHOR_LABEL}, fold 0' row" in notes and "never a five-fold anchor" in notes


def _p1_fold(cfg, base, seed, rid, fold):
    rows: list[dict] = []
    _p1(rows, cfg, base, seed, rid)
    for r in rows:
        r["split"] = f"outer_fold_{fold}"
    return rows


def test_p1_plan_is_explicit_fold_matched_and_drops_nothing(tmp_path):
    """Series are chosen by role, not by name: the anchor (all folds), the
    anchor on the arms' fold, the S4.1 no-alignment controls, then every other
    arm as an unlabelled context line -- past eight configurations nothing is
    dropped, and the note points at a table that holds P1."""
    arms = (STUDY_MSE + STUDY_NONE + STUDY_NONE_JOINT + STUDY_MSE1[:1]
            + [study_cfg(a, "per_lead", b, 0) for a in ("cosine_align", "contrastive_align") for b in (0.25, 1.0)]
            + [("adv_synth_per_lead_b0_w0.1_dann_f0_s0", "adv_synth", 0.1),
               ("adv_cohort_per_lead_b0_w0.1_dann_f0_s0", "adv_cohort", 0.1)])
    rows: list[dict] = []
    for seed in SEEDS:
        for fold in (0, 1):
            rows += _p1_fold(ANCHOR, 0.40 + 0.1 * fold, seed, anchor_rid(seed, fold), fold)
        for cfg in arms:
            rows += _p1_fold(cfg, 0.45, seed, f"{cfg[0]}_h{seed}", 0)
    ready, _, _ = build.prepare(rows)
    plan = build.p1_plan(ready)
    roles = [(s.role, s.label) for s in plan]
    assert roles[:4] == [("reference", f"{digest.ANCHOR_NAME}, folds 0–1"),
                         ("matched", f"{digest.ANCHOR_NAME}, fold 0 (fold-matched)"),
                         ("control", "Objective: none (β=0)"), ("control", "Objective: none_joint (β=0)")]
    assert plan[1].folds == (0,) and plan[0].folds == (0, 1)
    assert all(s.role == "context" for s in plan[4:])
    # Every configuration is drawn: the two mse_align beta=0.25 encoders pool into one line.
    drawn = {k for s in plan for k in s.keys}
    assert drawn == set(arms) | {ANCHOR}
    assert len(plan) == 2 + len(arms) - 1 > build.MAX_SERIES
    # The fold-matched anchor really pools fold 0 only.
    series = build.p1_series(ready)
    tiers = build._p1_line(series, plan[1], "resample")
    assert {r["split"] for t in tiers.values() for r in t} == {"outer_fold_0"}
    note = build.p1_note(plan)
    assert "table S1" in note and "objective" not in note and f"{len(plan) - 4} further" in note
    out = tmp_path / "p1.pdf"
    assert build.build_p1_curves(ready, out) == len(plan) and out.read_bytes()[:4] == b"%PDF"


def test_p1_plan_without_fold_mismatch_has_no_matched_line(registry):
    ready, _, _ = build.prepare(list(read(registry)))
    plan = build.p1_plan(ready)
    assert [s.role for s in plan] == ["reference", "control", "control", "context"]
    assert plan[0].label == f"{digest.ANCHOR_NAME}, fold 0"


# --------------------------------------------------------------------------
# D-067: the journal model (arm C) beside the anchor
# --------------------------------------------------------------------------

#: Arm C's fold-specific encoders: each reports on its own fold only.
JOURNAL = [(f"own_cpilot_mse_per_lead_b1_f{k}_s0", "mse_align", 1.0) for k in range(5)]


def _journal_rows(*, with_p1: bool = True) -> list[dict]:
    """The anchor and arm C on five folds x 3 head seeds (battery + P1), plus
    an S4.1 arm on fold 0 and the arm C beta = 0 pilot on fold 0."""
    rows: list[dict] = []
    for k in range(5):
        for hs in SEEDS:
            part: list[dict] = []
            _battery(part, ANCHOR, 0.40, hs, anchor_rid(hs, k), ANCHOR_NOTES)
            _battery(part, JOURNAL[k], 0.30 + 0.02 * k, hs, f"own_outer_{JOURNAL[k][0]}_f{k}_s{hs}",
                     "task=S4.OWN policy=any_positive")
            if with_p1:
                _p1(part, ANCHOR, 0.40, hs, anchor_rid(hs, k))
                _p1(part, JOURNAL[k], 0.30, hs, f"own_outer_{JOURNAL[k][0]}_f{k}_s{hs}")
            for r in part:
                r["split"] = f"outer_fold_{k}"
            rows += part
    for hs in SEEDS:
        _battery(rows, STUDY_NONE[0], 0.50, hs, study_rid(STUDY_NONE[0], hs), STUDY_NOTES)
        _battery(rows, OWN_NONE, 0.55, hs, f"own_outer_{OWN_NONE[0]}_f0_s{hs}", "task=S4.OWN policy=any_positive")
    return rows


def test_is_journal_config_reads_the_arm_c_recipe():
    assert all(digest.is_journal_config(*c) for c in JOURNAL)
    assert not digest.is_journal_config(*OWN_NONE)                     # beta = 0 pilot
    assert not digest.is_journal_config("own_m_mse_per_lead_b1_ext_s0", "mse_align", 1.0)   # arm M
    assert not digest.is_journal_config("own_mc_mse_per_lead_b1_f0_s0", "mse_align", 1.0)   # M -> C pilot
    assert not digest.is_journal_config(*ANCHOR) and not digest.is_journal_config(*STUDY_MSE1[0])


def test_journal_row_sits_beside_the_anchor_and_pools_five_folds(tmp_path):
    rows = _journal_rows()
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f")
    battery = (tmp_path / "t" / "battery.tex").read_text()
    labels = _row_labels(battery)
    assert labels[:2] == [build.ANCHOR_LABEL, build.JOURNAL_LABEL]
    assert "CinC encoder" in build.ANCHOR_LABEL and "entry 2813" in build.ANCHOR_LABEL
    # The journal row pools all 15 runs (5 fold encoders x 3 head seeds); no S4.OWN mse_align arm row.
    cells = _line(battery, build.JOURNAL_LABEL).rstrip(" \\").split(" & ")
    col = 1 + [c[0] for c in build.BATTERY_COLUMNS].index("L2_P2_near_normal")
    expect = [r for r in rows if (r["model"], r["objective"], r.get("beta")) in JOURNAL
              and r["eval_set"] == "L2_P2_near_normal" and r["metric"] == "tpr_at_5"]
    assert len(expect) == 15 and cells[col] == build.fmt(expect)
    assert not any("mse\\_align" in lab and lab.startswith("S4.OWN") for lab in labels)
    # Fold-0 block: the S4.1 arm and the beta = 0 pilot sit under the fold-0 anchor AND the fold-0 journal row.
    i = labels.index(f"{build.ANCHOR_LABEL}, fold 0")
    assert labels[i + 1] == f"{build.JOURNAL_LABEL}, fold 0"
    f0 = _line(battery, f"{build.JOURNAL_LABEL}, fold 0").rstrip(" \\").split(" & ")
    expect0 = [r for r in expect if r["split"] == "outer_fold_0"]
    assert len(expect0) == 3 and f0[col] == build.fmt(expect0)
    assert any("D-067" in ln for ln in battery.splitlines() if ln.startswith("%% "))
    # Phenotype and baselines: the journal model follows the anchor.
    phen = (tmp_path / "t" / "phenotype.tex").read_text()
    assert phen.index(f"\\textit{{{build.ANCHOR_LABEL}}}") < phen.index(f"\\textit{{{build.JOURNAL_LABEL}}}")
    base = _row_labels((tmp_path / "t" / "baselines.tex").read_text())
    assert base[:2] == [build.ANCHOR_LABEL, build.JOURNAL_LABEL]  # reference rows open the table
    for name in build.TABLES:
        assert _balanced((tmp_path / "t" / f"{name}.tex").read_text()), name
    assert report["battery"].kind == "table"


def test_journal_p1_line_pools_its_fold_encoders(tmp_path):
    ready, _, _ = build.prepare(_journal_rows())
    plan = build.p1_plan(ready)
    refs = [s for s in plan if s.role == "reference"]
    assert [s.label for s in refs] == [f"{digest.ANCHOR_NAME}, folds 0–4", f"{build.ARM_C_NAME}, folds 0–4"]
    assert set(refs[1].keys) == set(JOURNAL) and refs[1].folds == (0, 1, 2, 3, 4)
    assert not any(set(s.keys) & set(JOURNAL) for s in plan if s is not refs[1])
    out = tmp_path / "p1.pdf"
    assert build.build_p1_curves(ready, out) == len(plan) and out.read_bytes()[:4] == b"%PDF"


def test_journal_absent_means_no_row(registry, tmp_path):
    """A registry without any arm C row builds exactly as before: no journal row."""
    build.build_all(list(read(registry)), tmp_path / "t", tmp_path / "f", only=["battery", "baselines"])
    for name in ("battery", "baselines"):
        labels = _row_labels((tmp_path / "t" / f"{name}.tex").read_text())
        assert not any(lab.startswith(build.JOURNAL_LABEL) for lab in labels)
    ready, _, _ = build.prepare(list(read(registry)))
    assert build.journal_configurations(ready) == []


def test_journal_row_with_uncitable_rows_is_not_absent(tmp_path):
    """Journal rows below the bar (two seeds) keep the row, with no number in it."""
    rows = [r for r in _journal_rows(with_p1=False) if r["seed"] != 2 or r["model"] not in {c[0] for c in JOURNAL}]
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["battery"])
    cells = _line((tmp_path / "t" / "battery.tex").read_text(), build.JOURNAL_LABEL).rstrip(" \\").split(" & ")
    assert set(cells[1:]) == {build.BLOCKED}


# --------------------------------------------------------------------------
# D-092: the registered model (E1 alone, model_v2c) as the second reference row
# --------------------------------------------------------------------------

E1 = [(f"own_mc_mse_per_lead_b1_f{k}_s0", "mse_align", 1.0) for k in range(5)]
E1_REPLAY = [(f"own_mc_replay25_per_lead_b1_f{k}_s0", "mse_align", 1.0) for k in range(5)]


def _registered_rows() -> list[dict]:
    rows = _journal_rows(with_p1=False)
    for k in range(5):
        for hs in SEEDS:
            part: list[dict] = []
            _battery(part, E1[k], 0.35, hs, f"own_outer_{E1[k][0]}_f{k}_s{hs}", "task=S4.C policy=any_positive")
            _battery(part, E1_REPLAY[k], 0.60, hs, f"own_outer_{E1_REPLAY[k][0]}_f{k}_s{hs}",
                     "task=S4.C policy=any_positive")
            for r in part:
                r["split"] = f"outer_fold_{k}"
            rows += part
    return rows


def test_is_registered_config_reads_e1_only():
    assert all(digest.is_registered_config(*c) for c in E1)
    assert not any(digest.is_registered_config(*c) for c in JOURNAL + E1_REPLAY)
    assert not digest.is_registered_config("own_mc_mse_e30_per_lead_b1_f1_s0", "mse_align", 1.0)


def test_reference_rows_open_every_table_in_order(tmp_path):
    rows = _registered_rows()
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["battery", "baselines", "phenotype"])
    battery = (tmp_path / "t" / "battery.tex").read_text()
    labels = _row_labels(battery)
    assert labels[:3] == [build.ANCHOR_LABEL, build.REGISTERED_LABEL, build.JOURNAL_LABEL]
    assert "E1" in build.REGISTERED_LABEL and "fold-wise" in build.REGISTERED_LABEL and "in-domain" in build.JOURNAL_LABEL
    col = 1 + [c[0] for c in build.BATTERY_COLUMNS].index("L2_P2_near_normal")
    expect = [r for r in rows if (r["model"], r["objective"], r.get("beta")) in E1
              and r["eval_set"] == "L2_P2_near_normal" and r["metric"] == "tpr_at_5"]
    cells = _line(battery, build.REGISTERED_LABEL).rstrip(" \\").split(" & ")
    assert len(expect) == 15 and cells[col] == build.fmt(expect)
    # The replay variant is its own S4C row, never pooled into E1 nor labelled as the M -> C pilot.
    replay = [lab for lab in labels if "E1r" in lab]
    assert len(replay) == 1 and not any("M to C pilot" in lab for lab in labels)
    i = labels.index(f"{build.ANCHOR_LABEL}, fold 0")
    assert labels[i + 1:i + 3] == [f"{build.REGISTERED_LABEL}, fold 0", f"{build.JOURNAL_LABEL}, fold 0"]
    base = _row_labels((tmp_path / "t" / "baselines.tex").read_text())
    assert base[:3] == [build.ANCHOR_LABEL, build.REGISTERED_LABEL, build.JOURNAL_LABEL]  # reference rows open the table
    phen = (tmp_path / "t" / "phenotype.tex").read_text()
    assert (phen.index(f"\\textit{{{build.ANCHOR_LABEL}}}") < phen.index(f"\\textit{{{build.REGISTERED_LABEL}}}")
            < phen.index(f"\\textit{{{build.JOURNAL_LABEL}}}"))
    assert any("D-092" in ln for ln in battery.splitlines() if ln.startswith("%% "))


def test_all_dash_rows_are_dropped_from_typeset_tables(tmp_path):
    out = tmp_path / "t.tex"
    build._write_table(out, "lrr", "Row & a & b", ["kept & 0.1 & -- \\\\", "empty & -- & -- \\\\", r"\midrule"])
    tex = out.read_text()
    assert "kept & 0.1" in tex and "empty &" not in tex and r"\midrule" in tex
    assert "Source:" not in tex
