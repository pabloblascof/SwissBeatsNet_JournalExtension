"""scripts/paper/figs/fig_diagrams.py and _diagram_numbers.py: the TikZ schematic diagrams.

Checks that every number a diagram prints resolves to a known source, that the
generated colours are figstyle's, that the S4C outcomes are read correctly from
the committed read-outs, that registration and look-up agree on a synthetic
corpus, and (when the tectonic engine is present) that a diagram compiles with a
caption naming unresolved numbers.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.paper import figstyle as fs  # noqa: E402
from scripts.paper.figs import _diagram_numbers as N  # noqa: E402
from scripts.paper.figs import fig_diagrams as F  # noqa: E402

TECTONIC = Path(os.environ.get("TECTONIC", "/tmp/sbn_tectonic/tectonic"))


@pytest.fixture()
def empty_registry(tmp_path):
    p = tmp_path / "registry.jsonl"
    p.write_text("")
    return p


# --------------------------------------------------------------------------
# formatting and TeX output
# --------------------------------------------------------------------------


def test_formatters():
    assert N.fmt_count(342755) == "342{,}755"
    assert N.fmt_count(631) == "631"
    assert N.fmt_share(0.029826) == "3.0\\%"
    assert N.fmt_share(1.0) == "100\\%" and N.fmt_share(0.0) == "0\\%"
    assert N.fmt_delta(0.0577) == "+0.058"
    assert N.fmt_delta(-0.0256) == "\\textminus{}0.026"
    assert N.fmt_plain(200) == "200" and N.fmt_plain(0.9) == "0.9"
    assert N.fmt_plain(1e-4 * 1024 / 256) == "$4{\\times}10^{-4}$"
    assert N.fmt_metric(0.7571) == "0.757"


def test_numbers_registry_of_keys():
    nums = N.Numbers()
    nums.add("nrec-code", "1", "registry", "src a")
    nums.add("npos-code", None, "registry", "src b")
    with pytest.raises(ValueError):
        nums.add("nrec-code", "2", "registry", "src a")
    with pytest.raises(ValueError):
        nums.add("Bad_Key", "2", "registry", "src a")
    tex = N.numbers_tex(nums)
    assert "\\expandafter\\def\\csname sbnn@nrec-code\\endcsname{1}" in tex
    assert "npos-code" in tex and "Not resolved" in tex
    assert nums.sources(["nrec-code", "npos-code"]) == ["src a"]


def test_colours_are_figstyle_colours():
    tex = N.colours_tex()
    for st in list(fs.MODEL_STYLES.values()) + list(fs.COHORT_STYLES.values()):
        assert st.colour.lstrip("#").upper() in tex, st.key
    for name in ("sbnInk", "sbnPos", "sbnNeg", "sbnEone", "sbnAnchor", "sbnELSA"):
        assert f"{{{name}}}" in tex


# --------------------------------------------------------------------------
# every printed number has a known source
# --------------------------------------------------------------------------


def test_every_key_in_the_sources_is_known(empty_registry):
    nums = N.collect(registry_path=empty_registry)
    known = set(nums.values) | set(nums.missing)
    for d in F.DIAGRAMS:
        src = F.SRC_DIR / f"{d.name}.tex"
        assert src.exists(), src
        unknown = [k for k in F.diagram_keys(d, nums) if k not in known]
        assert not unknown, f"{d.name}: keys with no source {unknown}"
        # numeric draw values use \sbnv; they must be known keys as well
        vkeys = re.findall(r"\\sbnv\{([a-z0-9\-]+)\}", src.read_text())
        assert all(k in known or "\\c" in k for k in vkeys), (d.name, vkeys)
    # with an empty registry the registry-sourced keys are unresolved, the rest are not
    assert "nrec-code" in nums.missing and "e2813-elsa-auc" in nums.missing
    assert nums.values["benefit-n"].kind == "published"
    assert nums.values["cfg-m-epochs"].text == "200" and nums.values["cfg-f-epochs"].text == "60"
    assert nums.values["arch-npatch"].text == "45" and nums.values["arch-keep"].text == "4"


def test_published_numbers_cite_a_known_paper():
    for key, (text, cite) in N.PUBLISHED.items():
        assert cite in N.CITATIONS, key
        assert text


# --------------------------------------------------------------------------
# the S4C read-outs
# --------------------------------------------------------------------------


def test_s4c_outcomes_match_the_recorded_decisions():
    oc = N.s4c_outcomes()
    assert {w: len(oc[w]) for w in "ABCD"} == {"A": 7, "B": 6, "C": 5, "D": 1}  # 19 candidates (12 section 5)
    assert oc["A"]["E1 mc"]["outcome"] == "tier 1" and oc["A"]["E1 mc"]["chosen"]
    assert oc["A"]["X1 cmens"]["outcome"] == "tier 1"
    assert oc["A"]["E0 m"]["kind"] == "fail"  # guard fail (near-normal), D-084
    assert oc["B"]["H4 tailneg"]["outcome"] == "RBBB veto"
    assert oc["B"]["E3 seed2"]["outcome"] == "tier 2"
    assert oc["C"]["W1 nlpw"]["outcome"] == "RBBB veto"
    assert oc["C"]["W2 ftw2_e1"]["outcome"] == "stability guard"
    assert oc["C"]["E1 alone"]["outcome"] == "not non-inferior"
    assert oc["D"]["D1 e1_e30"]["outcome"] == "no pass"
    assert round(oc["A"]["E1 mc"]["mean"], 3) == 0.058 and oc["A"]["E1 mc"]["pos"] == 4


def test_guard_text():
    assert N.guard_text(["AUROC"], 5) == "guard: AUROC"
    assert N.guard_text(["AUROC", "near-normal"], 5) == "2 of 5 guards"
    assert N.guard_text([], 5) == "guards"


# --------------------------------------------------------------------------
# pooled reporting rows
# --------------------------------------------------------------------------


def _row(run_id, value, split, ts="2026-10-01T00:00:00+00:00", eval_set="L2_P2_near_normal", provisional=False):
    return dict(run_id=run_id, eval_set=eval_set, metric="tpr_at_5", split=split, value=value, timestamp=ts,
                provisional=provisional)


def test_pooled_mean_needs_exactly_15_runs_and_takes_the_newest_row():
    rows = [_row(f"own_outer_own_mc_mse_per_lead_b1_f{k}_s0_f{k}_s{s}", 0.1 * k, f"outer_fold_{k}")
            for k in range(5) for s in range(3)]
    assert N.pooled_mean(rows, "L2_P2_near_normal", "tpr_at_5") == pytest.approx(0.2)
    # a superseding row for one run replaces, never adds
    rows.append(_row("own_outer_own_mc_mse_per_lead_b1_f0_s0_f0_s0", 1.5, "outer_fold_0", ts="2026-10-02T00:00:00+00:00"))
    assert N.pooled_mean(rows, "L2_P2_near_normal", "tpr_at_5") == pytest.approx(0.3)
    # suffixed splits, provisional rows and other models never pool; 14 runs -> None
    noise = [_row("own_outer_own_mc_mse_per_lead_b1_f1_s0_f1_s0", 9.0, "outer_fold_1_inner3"),
             _row("own_outer_own_cpilot_mse_per_lead_b1_f1_s0_f1_s0", 9.0, "outer_fold_1"),
             _row("own_outer_own_mc_mse_per_lead_b1_f1_s0_f1_s9", 9.0, "outer_fold_1", provisional=True)]
    assert N.pooled_mean(rows + noise, "L2_P2_near_normal", "tpr_at_5") == pytest.approx(0.3)
    assert N.pooled_mean(rows[1:15], "L2_P2_near_normal", "tpr_at_5") is None


# --------------------------------------------------------------------------
# registration on a synthetic corpus, read back by collect()
# --------------------------------------------------------------------------


def _synthetic_metadata(path: Path) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for src, n, fs_, pos_p in (("CODE-15%", 400, 400, 0.05), ("SaMi-Trop", 30, 400, 1.0), ("PTB-XL", 60, 500, 0.0)):
        for i in range(n):
            y = float(rng.random() < pos_p)
            rows.append(dict(record=f"{src}/{i}", source=src, patient_key=f"{src}:{i // 2}", fs=fs_,
                             label_any_positive=y, RBBB=float(rng.random() < (0.2 if y else 0.02)),
                             near_normal_six=float(rng.random() < 0.8), outer_fold=int(rng.integers(5)),
                             inner_fold=int(rng.integers(4))))
    pd.DataFrame(rows).to_parquet(path)
    return path


def test_register_then_collect_round_trip(tmp_path, monkeypatch, empty_registry):
    meta = _synthetic_metadata(tmp_path / "meta.parquet")
    monkeypatch.setattr(N, "METADATA", str(meta))
    out = tmp_path / "cohort_map.json"
    an = N.register(registry_path=empty_registry, out_json=out, with_mimic=False)
    assert an.counts().get("written", 0) >= 40
    payload = json.loads(out.read_text())
    assert payload["stream"] == "diagrams" and payload["run_id"] == "analysis_diagrams_cohort_map"
    nums = N.collect(registry_path=empty_registry)
    assert nums.values["nrec-code"].text == "400"
    assert nums.values["npos-sami"].text == "30" and nums.values["prev-sami"].text == "100\\%"
    assert nums.values["fs-ptb"].text == "500"
    assert "nrec-mimic" in nums.missing  # not registered in this run
    # idempotent: a second registration writes nothing
    again = N.register(registry_path=empty_registry, out_json=out, with_mimic=False)
    assert again.counts().get("written", 0) == 0


# --------------------------------------------------------------------------
# compilation (needs the tectonic engine)
# --------------------------------------------------------------------------


@pytest.mark.skipif(not TECTONIC.exists(), reason="tectonic engine not available")
def test_build_compiles_and_names_unresolved_numbers(tmp_path, empty_registry):
    out = tmp_path / "out"
    written = F.build(out, only=["evaluation_protocol"], registry_path=empty_registry)
    names = sorted(p.name for p in written)
    assert names[0] == "evaluation_protocol.caption.md" and "evaluation_protocol.pdf" in names
    pdf = out / "evaluation_protocol.pdf"
    assert pdf.read_bytes()[:4] == b"%PDF"
    caption = (out / "evaluation_protocol.caption.md").read_text()
    assert "Not resolved at build time" in caption and "`nrec-pre0`" in caption
    assert "S4C_IMPROVE.md" in caption
    # nothing is written into the source directory
    assert not (F.SRC_DIR / "sbn_numbers.tex").exists() and not (F.SRC_DIR / "sbn_colours.tex").exists()


def test_prefixed_keys_reach_the_caption_sources(empty_registry):
    nums = N.collect(registry_path=empty_registry)
    d = next(x for x in F.DIAGRAMS if x.name == "s4c_flow")
    keys = F.diagram_keys(d, nums)
    assert "wc-w2-o" in keys and "wd-d1-d" in keys and "conf-gd-t3-ci" in keys
    srcs = F.caption_sources(d, nums, keys)
    assert any("wavec_readout.json" in x for x in srcs) and any("waved_readout.json" in x for x in srcs)


def test_unknown_diagram_name_raises(tmp_path):
    with pytest.raises(ValueError):
        F.build(tmp_path, only=["no_such_diagram"])


# --------------------------------------------------------------------------
# where the sources live, and what the captions may say
# --------------------------------------------------------------------------


def test_sources_live_under_scripts_not_paper_figures():
    assert F.SRC_DIR == REPO / "scripts" / "paper" / "diagrams"
    for name in F.source_files():
        assert (F.SRC_DIR / name).exists(), name
    # paper/figures holds build outputs only: no hand-written TikZ sources there
    assert not (REPO / "paper" / "figures" / "diagrams").exists()
    assert not list((REPO / "paper" / "figures").glob("*.tex"))


def test_caption_texts_cite_substantive_sources_only():
    for d in F.DIAGRAMS:
        text = " ".join([d.caption, d.notes or "", *d.sources])


def test_diagnosis_argument_attributes_fold_rates_to_fold_specific_encoders():
    d = next(x for x in F.DIAGRAMS if x.name == "diagnosis_argument")
    assert "the registered model detects" not in d.caption
    assert "fold-specific" in d.caption and "hypothesis" in d.caption
    assert "mainly" not in d.caption
    tex = (F.SRC_DIR / "diagnosis_argument.tex").read_text()
    assert "the registered model, on the reporting folds" not in tex
    assert "fold-specific" in tex


# --------------------------------------------------------------------------
# IOP figure rules and display names (2026-11-13 restyle)
# --------------------------------------------------------------------------

ALL_SOURCES = [F.SRC_DIR / f"{d.name}.tex" for d in F.DIAGRAMS] + [F.SRC_DIR / "label_dag.tex"]


def _body(path: Path) -> str:
    """A TikZ source without its comment lines (comments may name internal labels for provenance)."""
    return "\n".join(line.split("%")[0] if not line.lstrip().startswith("%") else ""
                     for line in path.read_text(encoding="utf-8").splitlines())


def test_display_text_rewrites_maths_and_abbreviations():
    assert F.display_text("$4{\\times}10^{-4}$") == "0.0004"
    assert F.display_text("$10^{-3}$") == "0.001"
    assert F.display_text("\\sbnoutfail{guard: ELSA an.}") == "\\sbnoutfail{guard: ELSA-Brasil analogue}"
    assert F.display_text("SaMi-Trop\\,3 an.") == "SaMi-Trop\\,3 analogue"
    assert F.display_text("342{,}755") == "342{,}755"
    with pytest.raises(ValueError):
        F.display_text("$\\alpha$")


def test_display_numbers_keep_sources_and_leave_no_maths(empty_registry):
    nums = N.collect(registry_path=empty_registry)
    shown = F.display_numbers(nums)
    assert set(shown.values) == set(nums.values) and shown.missing == nums.missing
    assert all("$" not in n.text for n in shown.values.values())
    assert shown.values["cfg-f-lr"].source == nums.values["cfg-f-lr"].source


def test_style_sets_iop_sizes_and_one_helvetica_face():
    style = (F.SRC_DIR / F.STYLE).read_text(encoding="utf-8")
    assert "texgyreheros" in style and "unicode-math" not in style and "STIX" not in _body(F.SRC_DIR / F.STYLE)
    sizes = [float(x) for x in re.findall(r"\\fontsize\{([\d.]+)bp\}", style)]
    assert sizes and min(sizes) >= F.MIN_TEXT_BP and max(sizes) <= 12.0


@pytest.mark.parametrize("src", ALL_SOURCES, ids=lambda p: p.stem)
def test_sources_follow_the_figure_rules(src):
    body = _body(src)
    # final width 15 cm, drawn at size
    box = re.search(r"\\useasboundingbox\s*\(([-\d.]+),[-\d.]+\)\s*rectangle\s*\(([-\d.]+),", body)
    assert box and abs(float(box.group(2)) - float(box.group(1)) - F.WIDTHS_CM["double"]) < 1e-9, src.name
    assert "\\input{sbn_diagram_style}" in body
    # no size below the floor, no maths, no gradients or rounded app boxes, no hard-coded colours
    assert not re.search(r"\\(tiny|scriptsize|footnotesize|small)\b", body)
    assert not re.search(r"\\fontsize\{", body)
    assert "$" not in re.sub(r"\$\([^$]*\$", "", body), "maths in a diagram"  # TikZ calc ($...$) is not maths
    assert "\\shade" not in body and "rounded corners" not in body and "\\definecolor" not in body
    # display names, never internal labels
    for bad in ("E1-final", "E1 alone", "E1 recipe", "arm C", "arm M", " an.", "anchor encoder", "good_disco"):
        assert bad not in body, (src.name, bad)
    if src.stem != "s4c_flow":  # the S4C table keeps candidate codes (H1 ... E1 ... D1) as row identifiers
        assert not re.search(r"\bE1\b", body), src.name


def test_class_red_never_beside_the_cinc_orange():
    for src in ALL_SOURCES:
        body = _body(src)
        assert not ("sbnPos" in body and "sbnAnchor" in body), src.name
    assert "sbnPos" not in _body(F.SRC_DIR / "diagnosis_argument.tex")
    assert "sbnPos" not in _body(F.SRC_DIR / "cohort_map.tex")


@pytest.mark.skipif(not TECTONIC.exists(), reason="tectonic engine not available")
def test_pdf_check_flags_small_text_and_wrong_width(tmp_path):
    from scripts.paper.make_figures import compile_tex

    src = tmp_path / "small.tex"
    src.write_text("\\documentclass[border=0pt]{standalone}\n\\begin{document}\n{\\tiny tiny} text\n"
                   "\\end{document}\n")
    pdf = compile_tex(src, tmp_path / "out", png=False)[0]
    problems = " ".join(F.pdf_problems(pdf))
    assert "below 8 pt" in problems and "width" in problems and "Helvetica" in problems


@pytest.mark.skipif(not TECTONIC.exists(), reason="tectonic engine not available")
@pytest.mark.parametrize("name", F.diagram_names())
def test_every_diagram_compiles_within_the_rules(name, tmp_path, empty_registry):
    F.build(tmp_path, only=[name], registry_path=empty_registry)
    r = F.check_pdf(tmp_path / f"{name}.pdf")
    assert abs(r.width_cm - F.WIDTHS_CM["double"]) < 0.01 and r.height_cm <= F.MAX_HEIGHT_CM
    assert r.min_text_bp >= F.MIN_TEXT_BP - 0.01 and r.max_text_bp <= 12.0
    assert r.fonts and all(F.ALLOWED_FONT.match(f) for f in r.fonts), r.fonts
    assert F.pdf_problems(tmp_path / f"{name}.pdf") == []


@pytest.mark.skipif(not TECTONIC.exists(), reason="tectonic engine not available")
def test_label_dag_builds_on_the_shared_style(tmp_path):
    from scripts.paper.figs import fig_label_dag as L

    written = L.build(tmp_path)
    assert sorted(p.name for p in written) == ["label_dag.caption.md", "label_dag.pdf", "label_dag.png"]
    assert F.pdf_problems(tmp_path / "label_dag.pdf") == []
    assert "Red dashed" in (tmp_path / "label_dag.caption.md").read_text()
    assert not (F.SRC_DIR / "sbn_colours.tex").exists()
