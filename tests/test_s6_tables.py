"""S6.4 / S6.6 paper artifacts: subgroups.tex, utility.tex, reliability.pdf, and the digest families.

Synthetic registries only; nothing under ``paper/`` is touched.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from scripts.paper import build, digest
from scripts.paper import reliability as REL
from scripts.paper import s6_tables as T
from src.compass import utility as U
from src.eval import metrics as M
from src.eval.registry import paper_ready

ANCHOR = build.ANCHOR_CONFIG
RESNET = ("baseline_resnet1d", "supervised", None)
DEMO = ("baseline_demographics", "supervised", None)
SEEDS = (0, 1, 2)
FOLDS = (0, 1)


def _balanced(tex: str) -> bool:
    """One tabular, and every row has exactly colspec-1 ampersands (as tests/test_paper_build.py)."""
    if tex.count(r"\begin{tabular}") != 1 or tex.count(r"\end{tabular}") != 1:
        return False
    ncol = len(re.search(r"\\begin\{tabular\}\{([a-z]+)\}", tex).group(1))
    rows = [ln for ln in tex.splitlines() if ln.endswith(r"\\")]
    return bool(rows) and all(ln.count("&") == ncol - 1 for ln in rows)


def _row(cfg, eval_set, metric, value, seed, fold, task, run_id=None, n_pos=30, notes=""):
    model, objective, beta = cfg
    r = dict(run_id=run_id or f"{model}_f{fold}_s{seed}", git_sha="g", config_sha="c", seed=seed, model=model,
             objective=objective, split=f"outer_fold_{fold}", eval_set=eval_set, metric=metric, value=value,
             ci_low=value - 0.01, ci_high=value + 0.01, n_pos=n_pos + fold, provisional=False,
             timestamp="2026-09-28T00:00:00+00:00",
             notes=f"task={task} policy=any_positive from_saved_preds=1; {notes}".strip())
    if beta is not None:
        r["beta"] = beta
    return r


def _rows(configs=(ANCHOR, RESNET, DEMO)):
    rows = []
    for c, cfg in enumerate(configs):
        base = 0.1 * (c + 1)
        for fold in FOLDS:
            for seed in SEEDS:
                for _, pos_set, within_set in T.SUBGROUP_ROWS:
                    for es in (pos_set, within_set):
                        if es is None:
                            continue
                        task = "S1.8" if es.startswith("L2_") else "S6.4"
                        rows += [_row(cfg, es, "tpr_at_5", base, seed, fold, task),
                                 _row(cfg, es, "auroc", base + 0.5, seed, fold, task)]
                for frame in U.FRAMES:
                    rows.append(_row(cfg, f"L2_{frame}", "tpr_at_5", base, seed, fold, "S1.8"))
                    rows += [_row(cfg, f"S66_{frame}", "prevalence_top5", 0.4 * base, seed, fold, "S6.6"),
                             _row(cfg, f"S66_{frame}", "nnt", 2.5 / base, seed, fold, "S6.6")]
                    for variant in (U.RAW, U.PRIOR):
                        rows += [_row(cfg, f"S66_{frame}_{variant}", m, 0.02 + 0.01 * c, seed, fold, "S6.6",
                                      notes="shift=-3.8918 logits" if variant == U.PRIOR else "")
                                 for m in ("ece", "brier")]
    return rows


def _ready(rows):
    rows, _ = build.set_aside_sweeps(rows)
    return build.reporting_groups(paper_ready(rows))[0]


def test_tables_complete_registry(tmp_path):
    rows = _rows()
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["subgroups", "utility"])
    for name in ("subgroups", "utility"):
        tex = (tmp_path / "t" / f"{name}.tex").read_text()
        assert tex.startswith("%% GENERATED") and _balanced(tex), name
        assert report[name].kind == "table" and report[name].blocked == 0 == tex.count(build.BLOCKED)
    sub = (tmp_path / "t" / "subgroups.tex").read_text()
    for label in (build.ANCHOR_LABEL, build.baseline_label("baseline_resnet1d"),
                  build.baseline_label("baseline_demographics")):
        assert f"\\textit{{{label}}}" in sub
    samitrop = [ln for ln in sub.splitlines() if "SaMi-Trop positives" in ln]
    assert len(samitrop) == 3 and all(ln.rstrip(" \\").endswith("-- & --") for ln in samitrop)
    anchor_f = next(ln for ln in sub.splitlines() if ln.startswith("\\quad Female"))
    pooled = build.select(_ready(rows), *ANCHOR, "S64_pos_sex_F", "tpr_at_5")
    assert len(pooled) == len(FOLDS) * len(SEEDS) and T.fmt_digits(pooled) in anchor_f
    assert anchor_f.split(" & ")[1] == "30--31"  # n_pos over folds
    util = (tmp_path / "t" / "utility.tex").read_text()
    nnt = next(ln for ln in util.splitlines() if ln.startswith("\\quad NNT"))
    assert nnt.split(" & ")[1] == "25.0 \\small{[25.0, 25.0]}"  # 2.5 / 0.1, one decimal
    assert util.count("\\quad ECE, raw") == 1 and util.count("\\quad TPR@5\\%") == len(T.UTILITY_BLOCKS)


def test_missing_configuration_is_blocked(tmp_path):
    rows = _rows(configs=(ANCHOR, RESNET))
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["subgroups", "utility"])
    per_config_sub = sum(1 + 2 + (0 if w is None else 2) for _, _, w in T.SUBGROUP_ROWS)
    assert report["subgroups"].blocked == per_config_sub
    assert report["utility"].blocked == sum(len(T.utility_rows(f, c)) for _, f, c in T.UTILITY_BLOCKS)
    demo = (tmp_path / "t" / "utility.tex").read_text().splitlines()
    assert all(ln.rstrip(" \\").endswith(build.BLOCKED) for ln in demo if ln.startswith("\\quad"))


def test_empty_registry_is_all_blocked_and_balanced(tmp_path):
    report = build.build_all([], tmp_path / "t", tmp_path / "f", only=["subgroups", "utility", "reliability"])
    assert report["subgroups"].blocked == 3 * sum(1 + 2 + (0 if w is None else 2) for _, _, w in T.SUBGROUP_ROWS)
    assert report["utility"].blocked == 3 * sum(len(T.utility_rows(f, c)) for _, f, c in T.UTILITY_BLOCKS)
    for name in ("subgroups", "utility"):
        assert _balanced((tmp_path / "t" / f"{name}.tex").read_text())
    assert report["reliability"].skipped and not (tmp_path / "f" / "reliability.pdf").exists()


def test_provisional_or_two_seed_groups_never_reach_a_cell(tmp_path):
    rows = [r for r in _rows() if not (r["model"] == ANCHOR[0] and r["eval_set"] == "S64_pos_sex_M"
                                       and r["seed"] == 2)]
    rows += [dict(r, provisional=True, run_id="x") for r in _rows() if r["eval_set"] == "S64_pos_sex_F"
             and r["model"] == RESNET[0] and r["seed"] == 0]
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["subgroups"])
    # The anchor's Male (a) keeps two seeds per fold and the ResNet's Female (a) holds a provisional row:
    # n_pos, TPR and AUROC of each are blocked; the within-group cells are untouched.
    assert report["subgroups"].blocked == 3 + 3


def test_reliability_bins_reproduce_ece():
    rng = np.random.default_rng(0)
    p = rng.random(5000) ** 3
    y = (rng.random(5000) < p).astype(float)
    p[:3] = [0.0, 1.0, 0.1]  # the edges: the first bin is closed, the others (lo, hi]
    mean_p, frac, count = REL.reliability_bins(y, p)
    assert count.sum() == len(p)
    ok = count > 0
    ece = float(np.sum(count[ok] / len(p) * np.abs(frac[ok] - mean_p[ok])))
    assert ece == pytest.approx(M.expected_calibration_error(y, p), abs=1e-12)


def test_shift_from_notes():
    assert REL.shift_from_notes("a; pi_train=0.5 (x), shift=-3.8918 logits (label-shift)") == -3.8918
    assert REL.shift_from_notes("no shift here") is None


def _anchor_runs(tmp_path, n=3000):
    runs = tmp_path / "runs"
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.86, 0.02, 0.12])
        label = np.where(source == "SaMi-Trop", 1, np.where(source == "PTB-XL", 0, rng.random(n) < 0.02)).astype(float)
        fold = pd.DataFrame({"record": [f"r{i}" for i in range(n)], "source": source, "label": label,
                             "score": rng.standard_normal(n) + 2 * label, "duration_s": 10.24,
                             "near_normal_six": 1.0, "normal_ecg": 1.0, "outer_fold": 0})
        rid = f"anchor_rebaseline_f0_s{seed}"
        (runs / rid).mkdir(parents=True)
        fold.to_parquet(runs / rid / "preds_outer_fold_all.parquet")
        rows += [_row(ANCHOR, "S66_all_raw", "ece", 0.3, seed, 0, "S6.6", run_id=rid),
                 _row(ANCHOR, "S66_all_prior", "ece", 0.01, seed, 0, "S6.6", run_id=rid,
                      notes="pi_train=0.5 (balanced), shift=-3.8918 logits")]
    return runs, rows


def test_reliability_figure_from_saved_predictions(tmp_path):
    runs, rows = _anchor_runs(tmp_path)
    out = tmp_path / "f" / "reliability.pdf"
    assert REL.build_reliability(_ready(rows), out, runs) == 3
    assert out.read_bytes()[:4] == b"%PDF"
    frames = REL.run_frames(runs / "anchor_rebaseline_f0_s1", 1)
    assert frames is not None and frames[0].mean() == pytest.approx(0.02, abs=1e-12)


def test_reliability_skips_without_predictions(tmp_path, capsys):
    _, rows = _anchor_runs(tmp_path)
    out = tmp_path / "f" / "reliability.pdf"
    assert REL.build_reliability(_ready(rows), out, tmp_path / "nowhere") == 0
    assert not out.exists() and "skip" in capsys.readouterr().out


def test_digest_files_s6_families():
    d = digest.build_digest(_rows(), generated="t", sha="s")
    fam = {f["key"]: f for f in d["families"]}
    sub = {g["eval_set"] for g in fam["subgroups"]["groups"]}
    util = {g["eval_set"] for g in fam["utility"]["groups"]}
    assert "S64_pos_sex_F" in sub and not any(e.startswith("S66_") for e in sub)
    assert {"S66_all", "S66_all_raw", "S66_all_prior"} <= util
    assert fam["subgroups"]["n_paper_ready"] and fam["utility"]["n_paper_ready"]
    assert not d["unassigned"] or all(not r["eval_set"].startswith(("S64_", "S66_")) for r in d["unassigned"])
    for key in ("subgroups", "utility"):
        hint = digest.FAMILY_BY_KEY[key].hints
        assert hint.startswith("How to read") and not re.search(r"\d\.\d{2,}", hint)
    md = digest.render_markdown(d)
    assert "## Subgroups and fairness (S6.4) [S6.4]" in md and "## Clinical utility and calibration (S6.6) [S6.6]" in md


def test_optional_unknown_age_row_appears_only_with_rows(tmp_path):
    rows = _rows()
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["subgroups"])
    assert "Age unknown" not in (tmp_path / "t" / "subgroups.tex").read_text()
    rows += [_row(ANCHOR, "S64_pos_age_unknown", m, 0.3, s, f, "S6.4") for m in ("tpr_at_5", "auroc")
             for s in SEEDS for f in FOLDS]
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["subgroups"])
    tex = (tmp_path / "t" / "subgroups.tex").read_text()
    assert tex.count("\\quad Age unknown") == 3 and _balanced(tex)
    # the anchor has (a) only; its within cells and both baselines' cells are blocked
    assert report["subgroups"].blocked == 2 + 2 * 5


def test_reliability_cli(tmp_path, capsys):
    runs, rows = _anchor_runs(tmp_path)
    from src.eval import registry as R

    reg = tmp_path / "registry.jsonl"
    for r in rows:
        R.append({k: v for k, v in r.items()}, path=reg)
    out = tmp_path / "fig" / "reliability.pdf"
    assert REL.main(["--registry", str(reg), "--out", str(out), "--runs-root", str(runs)]) == 0
    assert out.read_bytes()[:4] == b"%PDF" and "3 run(s)" in capsys.readouterr().out


# --------------------------------------------------------------------------
# Fold coverage: a cell never averages only the folds that pass paper_ready
# --------------------------------------------------------------------------

UNBOUNDED = "229 of 1000 bootstrap replicates flagged no case (nnt infinite; kept): no interval recorded"


def _drop_ci(rows, cfg, eval_set, metric, folds):
    """The S6.6 producer's behaviour: no CI on an NNT row whose bootstrap had unbounded replicates."""
    out = []
    for r in rows:
        if (r["model"], r["eval_set"], r["metric"]) == (cfg[0], eval_set, metric) and int(r["split"][-1]) in folds:
            r = {k: v for k, v in r.items() if k not in ("ci_low", "ci_high")}
            r["notes"] += f"; {UNBOUNDED}"
        out.append(r)
    return out


def _block_lines(tex: str, title: str) -> list[str]:
    lines = tex.splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith(f"\\textit{{{title}}}"))
    out = []
    for ln in lines[i + 1:]:
        if not ln.startswith("\\quad"):
            break
        out.append(ln)
    return out


def test_nnt_cell_requires_every_reporting_fold(tmp_path, capsys):
    """Fold 1 of the ResNet's P2n near-normal NNT has no CI (unbounded bootstrap): the cell is '--' with the
    reason in the build output and the table notes -- never the fold-0-only mean."""
    rows = _drop_ci(_rows(), RESNET, "S66_P2n_near_normal", "nnt", {1})
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["utility"])
    out = capsys.readouterr().out
    tex = (tmp_path / "t" / "utility.tex").read_text()
    assert _balanced(tex) and report["utility"].blocked == 0 and report["utility"].not_measured == 1
    nnt = next(ln for ln in _block_lines(tex, "Near-normal positives, normal\\_ecg (P2n, ELSA-like)")
               if ln.startswith("\\quad NNT"))
    cells = nnt.rstrip(" \\").split(" & ")[1:]
    fold0_only = T.fmt_digits([r for r in rows if r["model"] == RESNET[0] and r["eval_set"] == "S66_P2n_near_normal"
                               and r["metric"] == "nnt" and r["split"] == "outer_fold_0"], 1)
    assert cells[1] == T.NA and cells[1] != fold0_only
    assert cells[0] != T.NA and cells[2] != T.NA  # the anchor and the demographics LR pool both folds
    # The same row of another frame is untouched.
    other = next(ln for ln in _block_lines(tex, "Abnormal positives, normal\\_ecg (P2n)") if ln.startswith("\\quad NNT"))
    assert T.NA not in other.split(" & ")[1:]
    assert "fold 1: no CI (unbounded upper bound" in out and "pools fold(s) [0] of" in out
    notes = [ln for ln in tex.splitlines() if ln.startswith("%% --")]
    assert notes[0].startswith("%% " + T.PARTIAL_FOLD_LEGEND[:30])
    assert len(notes) == 2 and "S66_P2n_near_normal/nnt" in notes[1] and "fold 1: no CI" in notes[1]


def test_no_qualifying_fold_stays_blocked_and_plain_dict_ready_is_guarded(tmp_path):
    rows = _drop_ci(_rows(), RESNET, "S66_P2n_near_normal", "nnt", {0, 1})
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["utility"])
    assert report["utility"].blocked == 1 and report["utility"].not_measured == 0
    # Without the build's index the configuration's folds come from its paper-ready groups.
    partial = _drop_ci(_rows(), RESNET, "S66_P2n_near_normal", "nnt", {1})
    ready = _ready(partial)
    assert T.config_folds(ready, RESNET) == {0, 1}
    pooled, marker = T.guarded_select(ready, RESNET, "S66_P2n_near_normal", "nnt")
    assert pooled is None and marker == T.NA
    pooled, marker = T.guarded_select(ready, ANCHOR, "S66_P2n_near_normal", "nnt")
    assert len(pooled) == len(FOLDS) * len(SEEDS) and marker == ""


def test_subgroup_cells_are_fold_guarded(tmp_path):
    rows = [r for r in _rows() if not (r["model"] == DEMO[0] and r["eval_set"] == "S64_pos_sex_F"
                                       and r["split"] == "outer_fold_1" and r["seed"] == 2)]
    report = build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["subgroups"])
    tex = (tmp_path / "t" / "subgroups.tex").read_text()
    female = [ln for ln in tex.splitlines() if ln.startswith("\\quad Female")]
    # n_pos, TPR and AUROC of the demographics LR's 'which positives' pair are '--' (fold 1 has 2 seeds).
    assert female[2].split(" & ")[1:4] == [T.NA] * 3 and T.NA not in female[0].rstrip(" \\").split(" & ")[1:]
    assert report["subgroups"].blocked == 0 and report["subgroups"].not_measured == 2
    assert any("fold 1: 2 seed(s)" in ln for ln in tex.splitlines() if ln.startswith("%% --"))


# --------------------------------------------------------------------------
# D-067: the journal model (arm C) pools its fold-specific encoders
# --------------------------------------------------------------------------

JOURNAL = [(f"own_cpilot_mse_per_lead_b1_f{k}_s0", "mse_align", 1.0) for k in FOLDS]


def _journal_rows(drop_fold_seed=None):
    """Anchor rows on both folds, and arm C's fold-k encoder on fold k only."""
    rows = [r for r in _rows((ANCHOR,))]
    for k, cfg in enumerate(JOURNAL):
        for r in _rows((cfg,)):
            if r["split"] == f"outer_fold_{k}" and (r["split"], r["seed"]) != drop_fold_seed:
                rows.append({**r, "value": r["value"] + 0.05 * (k + 1), "ci_low": r["ci_low"] + 0.05 * (k + 1),
                             "ci_high": r["ci_high"] + 0.05 * (k + 1)})
    return rows


def test_config_keys_accepts_one_key_or_a_pool():
    assert T.config_keys(ANCHOR) == (ANCHOR,)
    assert T.config_keys(tuple(JOURNAL)) == tuple(JOURNAL)


def test_journal_column_pools_every_fold_encoder(tmp_path):
    rows = _journal_rows()
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["subgroups", "utility"])
    util = (tmp_path / "t" / "utility.tex").read_text()
    assert _balanced(util)
    header = next(ln for ln in util.splitlines() if ln.startswith("Frame / quantity"))
    assert header.rstrip(" \\").split(" & ")[1:3] == [build.ANCHOR_LABEL, build.JOURNAL_LABEL]
    line = next(ln for ln in util.splitlines() if ln.startswith("\\quad NNT"))
    cell = line.rstrip(" \\").split(" & ")[2]
    expect = [r for r in rows if (r["model"], r["objective"], r.get("beta")) in JOURNAL
              and r["eval_set"] == "S66_all" and r["metric"] == "nnt"]
    assert len(expect) == 6 and cell == T.fmt_digits(expect, 1)
    sub = (tmp_path / "t" / "subgroups.tex").read_text()
    assert _balanced(sub) and f"\\textit{{{build.JOURNAL_LABEL}}}" in sub
    # The fold encoders never appear as columns or blocks of their own.
    assert "own\\_cpilot" not in util and "own\\_cpilot" not in sub
    assert any("D-067" in ln for ln in util.splitlines() if ln.startswith("%% "))


def test_journal_cell_missing_a_fold_is_guarded(tmp_path):
    """One fold encoder below the bar (two seeds) on that fold: the pooled cell is '--', never a mean
    over the surviving fold."""
    rows = _journal_rows(drop_fold_seed=("outer_fold_1", 2))
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["utility"])
    util = (tmp_path / "t" / "utility.tex").read_text()
    line = next(ln for ln in util.splitlines() if ln.startswith("\\quad NNT"))
    assert line.rstrip(" \\").split(" & ")[2] == T.NA
    assert any("fold 1" in ln and "2 seed(s)" in ln for ln in util.splitlines() if ln.startswith("%% --"))


# --------------------------------------------------------------------------
# D-092: the registered model (E1) between the anchor and arm C, once it has S6 rows
# --------------------------------------------------------------------------

E1 = [(f"own_mc_mse_per_lead_b1_f{k}_s0", "mse_align", 1.0) for k in FOLDS]


def _registered_rows(with_s6=True):
    """Anchor + arm C (as above) and E1's fold-k encoder on fold k only; without S6 rows E1 keeps its L2 rows."""
    rows = _journal_rows()
    for k, cfg in enumerate(E1):
        for r in _rows((cfg,)):
            if r["split"] != f"outer_fold_{k}":
                continue
            if not with_s6 and r["eval_set"].startswith(("S64_", "S66_")):
                continue
            rows.append({**r, "value": r["value"] + 0.02, "ci_low": r["ci_low"] + 0.02,
                         "ci_high": r["ci_high"] + 0.02})
    return rows


def test_registered_block_sits_between_anchor_and_arm_c(tmp_path):
    rows = _registered_rows()
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["subgroups", "utility"])
    util = (tmp_path / "t" / "utility.tex").read_text()
    sub = (tmp_path / "t" / "subgroups.tex").read_text()
    assert _balanced(util) and _balanced(sub)
    header = next(ln for ln in util.splitlines() if ln.startswith("Frame / quantity"))
    assert header.rstrip(" \\").split(" & ")[1:4] == [build.ANCHOR_LABEL, build.REGISTERED_LABEL,
                                                      build.JOURNAL_LABEL]
    line = next(ln for ln in util.splitlines() if ln.startswith("\\quad NNT"))
    expect = [r for r in rows if (r["model"], r["objective"], r.get("beta")) in E1
              and r["eval_set"] == "S66_all" and r["metric"] == "nnt"]
    assert len(expect) == 6 and line.rstrip(" \\").split(" & ")[2] == T.fmt_digits(expect, 1)
    i_a, i_e, i_c = (sub.index(f"\\textit{{{lab}}}") for lab in
                     (build.ANCHOR_LABEL, build.REGISTERED_LABEL, build.JOURNAL_LABEL))
    assert i_a < i_e < i_c
    assert "own\\_mc" not in util and "own\\_mc" not in sub
    assert not any("no block here" in ln for ln in (util + sub).splitlines())


def test_registered_without_s6_rows_has_no_block_and_a_note(tmp_path):
    rows = _registered_rows(with_s6=False)
    build.build_all(rows, tmp_path / "t", tmp_path / "f", only=["subgroups", "utility"])
    util = (tmp_path / "t" / "utility.tex").read_text()
    sub = (tmp_path / "t" / "subgroups.tex").read_text()
    header = next(ln for ln in util.splitlines() if ln.startswith("Frame / quantity"))
    assert f"& {build.REGISTERED_LABEL} &" not in header and not header.rstrip(" \\").endswith(f"& {build.REGISTERED_LABEL}")
    assert f"\\textit{{{build.REGISTERED_LABEL}}}" not in sub
    assert any("no block here" in ln for ln in util.splitlines() if ln.startswith("%% "))
