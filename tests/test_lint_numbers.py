"""Rule 1 lint for the manuscript prose (scripts/paper/lint_numbers.py)."""

from scripts.paper.lint_numbers import DEFAULT_FILES, lint_text, main


def classes(text: str) -> list[tuple[str, str]]:
    return [(h.token, h.cls) for h in lint_text(text)]


def test_metric_literal_fails():
    assert classes("ELSA-Brasil AUROC was 0.525 for our entry.") == [("0.525", "METRIC")]
    assert classes("a share of 91.2\\% of the gain") == [("91.2\\%", "METRIC")]


def test_macros_refs_identifiers_years_lengths_are_allowed():
    text = ("E1 reaches \\EoneComposite{} (section~\\ref{sec:res-1}, table~\\ref{tab:x2}); P-1, D-047, S7.5, "
            "T3 and L2 are identifiers; published in 2023.\n"
            "\\includegraphics[width=0.8\\textwidth]{figures/f1.pdf}\n"
            "\\begin{minipage}{600pt}\\resFitTable{547pt}{tables/t2}\\end{minipage} \\setlength{\\tabcolsep}{2pt}")
    assert classes(text) == []


def test_blocked_marker_and_texttt_contents_are_ignored_and_lines_kept():
    text = "first \\blocked[macro: 0.123 over\n5 folds x 3 seeds] and \\texttt{L2\\_P2\\_gap 0.413}\nthen 0.777"
    hits = lint_text(text)
    assert [(h.token, h.line) for h in hits] == [("0.777", 3)]


def test_literature_numbers_with_citation_or_lit_marker():
    assert classes("AUROC rose from 0.68 to 0.82 \\citep{Jidling2023}.") == [("0.68", "LIT"), ("0.82", "LIT")]
    para = "Their AUROC rose from 0.59 to 0.77\non ELSA-Brasil.\n% LIT: Jidling2023 table 4\n\nNext 0.111 here."
    assert classes(para) == [("0.59", "LIT"), ("0.77", "LIT"), ("0.111", "METRIC")]


def test_design_constants_and_marked_thresholds():
    assert classes("resampled to 250\\,Hz with a 9\\,s window") == [("250", "CONST"), ("9", "CONST")]
    assert classes("a floor of $-0.005$ % CONST: S4C_IMPROVE.md") == [("-0.005", "CONST")]


def test_cli_exit_codes(tmp_path):
    bad, good = tmp_path / "bad.tex", tmp_path / "good.tex"
    bad.write_text("TPR@5\\% was 0.286.\n", encoding="utf-8")
    good.write_text("TPR@5\\% was \\ourTprReds{}.\n", encoding="utf-8")
    assert main([str(bad), "--quiet"]) == 1
    assert main([str(good), "--quiet"]) == 0
    assert main([str(good), "--quiet", "--strict"]) == 1     # 5\% is an unmarked CONST


def test_manuscript_has_no_metric_literal():
    """The live manuscript passes the default (non-strict) lint."""
    assert DEFAULT_FILES and DEFAULT_FILES[0].name == "main.tex"
    assert main(["--quiet"]) == 0


def test_default_files_cover_the_supplement():
    """The bare command documented in main.tex scans the supplement too, not only `make lint`."""
    names = {f.relative_to(DEFAULT_FILES[0].parent).as_posix() for f in DEFAULT_FILES}
    assert "supplement.tex" in names
    assert any(n.startswith("sections/") for n in names)


def test_makefile_lint_scans_the_supplement():
    from pathlib import Path
    mk = (Path(__file__).resolve().parents[1] / "Makefile").read_text(encoding="utf-8")
    lint_block = mk.split("\nlint:", 1)[1].split("\n\n", 1)[0]
    assert "scripts.paper.lint_numbers" in lint_block
    assert "paper/supplement.tex" in lint_block
