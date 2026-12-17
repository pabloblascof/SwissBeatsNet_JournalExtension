"""S9.paper generators: scripts/paper/tables_s9.py and scripts/paper/macros.py (registry -> paper/tables)."""

from __future__ import annotations

import re

import pytest

from scripts.paper import build, macros as M, tables_s9 as T

PUB_NOTES = "task=external_published source=test team={team} submission={sub} rank={rank} single value (D-044)"
COMP_NOTES = "task=S9.competitors source=scripts/experiments/s9_competitors.py; stat=median"
SHIFT_NOTES = "task=S9.shift source=scripts/experiments/dataset_shift.py"


def _row(model, es, metric, value, *, split="external_test", notes="", ci=None, objective="external_published",
         seed=0, beta=None, run_id=None, config="c1", ts="2026-10-20T00:00:00+00:00"):
    r = {"run_id": run_id or f"r_{model}", "git_sha": "x", "config_sha": config, "seed": seed, "model": model,
         "objective": objective, "beta": beta, "split": split, "eval_set": es, "metric": metric, "value": value,
         "provisional": False, "timestamp": ts, "notes": notes}
    if ci is not None:
        r["ci_low"], r["ci_high"] = ci
    return r


def _published() -> list[dict]:
    rows = []
    for model, team, sub, rank, s in (("published_SwissBeatsNet", "SwissBeatsNet", 2813, 12, (0.286, 0.320, 0.071)),
                                      ("published_W", "Win", 1, 1, (0.468, 0.376, 0.125)),
                                      ("published_E", "Elsa Best", 7, 7, (0.339, 0.247, 0.164))):
        notes = PUB_NOTES.format(team=team, sub=sub, rank=rank)
        for (es, _, _), v in zip(T.COHORTS, s):
            rows.append(_row(model, es, "tpr_at_5", v, notes=notes))
            rows.append(_row(model, es, "auroc", 0.5 + v, notes=notes))
        rows.append(_row(model, "ranked_test_score", "tpr_at_5", sum(s) / 3, notes=notes))
    rows.append(_row("published_SwissBeatsNet", "REDS-II", "tpr_at_5", 0.425, split="external_validation",
                     notes=PUB_NOTES.format(team="SwissBeatsNet", sub=2813, rank=12)))
    for _, _, key in T.COHORTS:
        # two configurations of the same statistic: only the newest may be cited
        rows.append(_row("dataset", f"S9.competitors:cmp_tpr_at_5_median_{key}_ranked", "median", 0.9,
                         objective="none", notes=COMP_NOTES, ci=(0.8, 1.0), config="old",
                         ts="2026-10-19T00:00:00+00:00"))
        rows.append(_row("dataset", f"S9.competitors:cmp_tpr_at_5_median_{key}_ranked", "median", 0.2,
                         objective="none", notes=COMP_NOTES, ci=(0.1, 0.3), config="new"))
    rows.append(_row("dataset", "S9.competitors:cmp_entries_ranked", "count", 39, objective="none", notes=COMP_NOTES))
    return rows


def test_published_table_rows_and_newest_config(tmp_path):
    rows = _published()
    out = tmp_path / "tab_published.tex"
    blocked = T.build_published(rows, out)
    text = out.read_text()
    assert "SwissBeatsNet (entry 2813" in text and "Winner (Win)" in text and "Elsa Best, rank 7" in text
    line = next(ln for ln in text.splitlines() if ln.startswith("Median of 39 ranked"))
    assert "0.200 \\small{[0.100, 0.300]}" in line and "0.900" not in line
    # the AUROC and ranked-score medians are not in this registry: blocked, never invented
    assert blocked == line.count("\\blocked[") == 4
    assert "\\textit{Source:}" not in text and "%% Source:" in text and "external_published" in text  # provenance in comments only


def test_cohorts_and_policies_block_without_rows(tmp_path):
    rows = [_row("dataset", "S9.shift:profile.records.CODE-15%.all", "count", 342755, split="all",
                 objective="none", notes=SHIFT_NOTES)]
    for name, builder in (("c.tex", T.build_cohorts), ("cf.tex", T.build_cohorts_full)):
        out = tmp_path / name
        blocked = builder(rows, out)
        text = out.read_text()
        assert "342{,}755" in text
        # SaMi-Trop carries no conduction labels: not applicable, not blocked
        rbbb = next(ln for ln in text.splitlines() if ln.startswith("RBBB"))
        assert rbbb.split(" & ")[2] == "--"
        assert blocked > 0 and blocked == text.count("\\blocked[")
    def typeset(name: str) -> str:  # provenance comment lines are not typeset
        return "\n".join(ln for ln in (tmp_path / name).read_text().splitlines() if not ln.startswith("%%"))

    full, main = typeset("cf.tex"), typeset("c.tex")
    # the main-text Table 1 moves two training rows to the supplement's full profile
    assert "Records per patient" in full and "Records per patient" not in main
    assert "exam-level" in full and "exam-level" not in main
    assert T.build_label_policies([], tmp_path / "p.tex") > 0


def test_cohorts_main_table_hidden_block(tmp_path):
    """Table 1: training rows from the registry, hidden cohorts from the published facts only; a missing fact is
    blocked, never typed, and the age row uses the median and quartiles."""
    # corpus statistics other than counts need a bootstrap interval to be paper-ready (D-095)
    rows = [_row("dataset", "S9.shift:profile.age.CODE-15%.all", m, v, split="all", objective="none",
                 notes=SHIFT_NOTES, ci=(v, v)) for m, v in (("median", 54.0), ("q25", 37.0), ("q75", 70.0))]
    rows.append(_row("dataset", "S9.diagrams:fs_median_ptb", "median", 500.0, split="all", objective="none",
                     notes="task=S9.diagrams source=test", ci=(500.0, 500.0)))
    facts = {"reds-test-scored": ("13{,}720", "Reyna2025"), "reds-test-src": ("560", "Reyna2025"),
             "reds-test-prev": ("2.04\\%", "Reyna2025"), "reds-fs": ("300", "Reyna2025"),
             "samithree-fs": ("\\textbf{300}, 500, 600 and 1000", "Reyna2025")}
    out = tmp_path / "c.tex"
    blocked = T.build_cohorts(rows, out, facts=facts)
    text = out.read_text()
    age = next(ln for ln in text.splitlines() if ln.startswith("Age, median"))
    assert age.split(" & ")[1] == "54 (37--70)"
    rate = next(ln for ln in text.splitlines() if ln.startswith("Sampling rate as released"))
    assert rate.split(" & ")[3] == "500" and rate.split(" & ")[4].startswith("--")
    assert "\\textit{Hidden test cohorts} & REDS-II test & SaMi-Trop 3 & ELSA-Brasil & \\\\" in text
    scored = next(ln for ln in text.splitlines() if ln.startswith("Records scored"))
    assert scored.split(" & ")[1] == "13{,}720" and scored.split(" & ")[2] == "\\blocked[published fact]"
    prev = next(ln for ln in text.splitlines() if ln.startswith("Chagas-positive, as scored"))
    assert prev.split(" & ")[1] == "2.04"
    hidden_rate = next(ln for ln in text.splitlines() if ln.startswith(T.HIDDEN_RATE_LABEL))
    assert hidden_rate.split(" & ")[2] == "300--1000"
    # the source rate, not the scored records' rate (the organisers resampled the validation and test records), and
    # no perturbation claim: the organisers' published and conference descriptions disagree on ELSA-Brasil
    assert "at source" in T.HIDDEN_RATE_LABEL
    typeset = "\n".join(ln for ln in text.splitlines() if not ln.startswith("%%"))
    assert "perturbed" not in typeset
    replicated = next(ln for ln in typeset.splitlines() if ln.startswith("Negatives replicated"))
    assert replicated.split(" & ")[1:4] == ["yes", "yes", "no"]
    assert blocked == text.count("\\blocked[")
    # every body row has the five columns
    body = text.split("\\midrule", 1)[1]
    assert all(ln.count(" & ") == 4 for ln in body.splitlines() if ln.endswith("\\\\"))


def test_heldout_table_rows_and_blocked_demographics(tmp_path):
    rows = _published()
    out = tmp_path / "tab_heldout.tex"
    # no registered run in the registry: both registered rows blocked, under their own tags
    blocked = T.build_heldout(rows, out)
    text = out.read_text()
    f32 = next(ln for ln in text.splitlines() if ln.startswith("SwissBeatsNet (ours) & 0.212") or (ln.startswith("SwissBeatsNet (ours)") and "blocked[S7.5]" in ln))
    demo = next(ln for ln in text.splitlines() if ln.startswith("Logistic regression (age, sex) &"))
    assert f32.count("\\blocked[S7.5]") == 7 and demo.count("\\blocked[S7.5b]") == 7
    assert blocked == text.count("\\blocked[")
    assert "SwissBeatsNet (ours) & 0.226 & 0.286" in text and "\nWin & " in text
    # F32's rows (as ingest_heldout writes them) fill its row; the mean is the three-cohort mean of TPR@5%
    ho = []
    for (es, _, _), t, a in zip(T.COHORTS, (0.279, 0.304, 0.054), (0.730, 0.741, 0.496)):
        ho.append(_row("registered_model_v2c", es, "tpr_at_5", t, objective="mse_align", run_id="heldout_F32",
                       notes="task=S7.5 single organiser-scored run"))
        ho.append(_row("registered_model_v2c", es, "auroc", a, objective="mse_align", run_id="heldout_F32",
                       notes="task=S7.5 single organiser-scored run"))
    T.build_heldout(rows + ho, out)
    text = out.read_text()
    f32 = next(ln for ln in text.splitlines() if ln.startswith("SwissBeatsNet (ours) & 0.212") or (ln.startswith("SwissBeatsNet (ours)") and "blocked[S7.5]" in ln))
    assert f32.split(" & ")[1:] == ["0.212", "0.279", "0.730", "0.304", "0.741", "0.054", "0.496 \\\\"]
    assert "\\blocked[S7.5]" not in text and text.count("\\blocked[S7.5b]") == 7
    assert "%% Source:" in text and "registered_demographics_v3" in text


def test_empty_registry_builds_every_target_blocked(tmp_path):
    report = build.build_all([], tmp_path / "t", tmp_path / "f", only=list(build.ROW_TARGETS))
    for name in build.ROW_TARGETS:
        assert (tmp_path / "t" / f"{name}.tex").exists(), name
        # tab_hyperparams is read from the configuration files, not the registry, so it has no blocked cell
        if name not in ("tab_entries", "tab_hyperparams"):
            assert report[name].blocked > 0, name
    assert (tmp_path / "t" / "MACROS.md").exists()


def test_macros_are_letter_named_and_computed_from_rows(tmp_path):
    rows = _published()
    out = tmp_path / "macros.tex"
    M.write(rows, out)
    text = out.read_text()
    names = re.findall(r"\\newcommand\{\\([^}]*)\}", text)
    assert names and all(re.fullmatch(r"[A-Za-z]+", n) for n in names)
    assert len(names) == len(set(names)) >= 40
    assert "\\newcommand{\\ourTprElsa}{0.071}" in text
    assert "\\newcommand{\\ourRedsTestMinusVal}{\\ensuremath{-}0.139}" in text
    assert "\\newcommand{\\medTprElsa}{0.200}" in text
    assert "\\newcommand{\\nEntriesRanked}{39}" in text
    # an input that is not in the registry is blocked, never a remembered value
    assert re.search(r"\\newcommand\{\\EoneComposite\}\{\\blocked\[", text)
    md = (tmp_path / "MACROS.md").read_text()
    assert md.count("\n| `\\") == len(names)


@pytest.mark.parametrize("kind,value,expect", [("f3", 0.4271, "0.427"), ("s3", -0.0081, "\\ensuremath{-}0.008"),
                                               ("pct", 0.702, "70.2\\%"), ("int", 1824.0, "1{,}824"),
                                               ("f3", None, "\\blocked[registry]")])
def test_macro_formats(kind, value, expect):
    assert M.Macro("x", value, kind, "", "", "", "").tex_value() == expect
