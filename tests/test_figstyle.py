"""scripts/paper/figstyle.py: the paper's single matplotlib style.

The colour assignments are a contract across every figure of the paper, so
their colour-blind separation is computed here rather than asserted in prose.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.paper import figstyle as fs  # noqa: E402

MODELS4 = ("e1", "anchor", "arm_c", "arm_m")


def test_port_reproduces_the_reference_palette_figures():
    """The repository palette in its documented order: worst adjacent CVD dE 9.1 and
    normal-vision dE 19.6 (light mode). A faithful port reproduces both."""
    rep = fs.validate_palette(fs.CATEGORICAL, pairs="adjacent")
    assert round(rep.worst_cvd, 1) == 9.1
    assert round(rep.worst_normal, 1) == 19.6
    assert rep.ok


@pytest.mark.parametrize("keys,styles", [
    (MODELS4, fs.MODEL_STYLES),
    (fs.TRAINING_SOURCES + fs.PRETRAINING_SOURCES, fs.COHORT_STYLES),
    (fs.TEST_COHORTS, fs.COHORT_STYLES),
])
def test_entity_sets_that_share_a_panel_pass_all_pairs(keys, styles):
    rep = fs.validate_palette([styles[k].colour for k in keys], pairs="all")
    assert rep.ok, rep


def test_all_seven_cohorts_pass_adjacent_and_carry_secondary_encodings():
    cols = [fs.COHORT_STYLES[k].colour for k in fs.COHORT_ORDER]
    assert fs.validate_palette(cols, pairs="adjacent").ok
    assert fs.validate_palette(cols, pairs="all").worst_cvd >= fs.CVD_TARGET
    markers = [fs.COHORT_STYLES[k].marker for k in fs.COHORT_ORDER]
    hatches = [fs.COHORT_STYLES[k].hatch for k in fs.COHORT_ORDER]
    assert len(set(markers)) == 7 and len(set(hatches)) == 7


def test_colours_are_fixed_and_distinct_within_each_encoding():
    model_cols = [fs.MODEL_STYLES[k].colour for k in fs.MODEL_ORDER]
    cohort_cols = [fs.COHORT_STYLES[k].colour for k in fs.COHORT_ORDER]
    assert len(set(model_cols)) == len(model_cols)
    assert len(set(c.lower() for c in cohort_cols)) == len(cohort_cols)
    assert fs.MODEL_STYLES["e1"].colour == "#2a78d6"
    assert fs.MODEL_STYLES["anchor"].colour == "#eb6834"
    assert fs.COHORT_STYLES["ELSA-Brasil"].colour == "#882255"
    assert set(fs.COHORT_ORDER) == set(fs.COHORT_STYLES)


@pytest.mark.parametrize("name,key", [
    ("anchor_good_disco", "anchor"), ("good_disco", "anchor"), ("2813", "anchor"),
    ("anchor_rebaseline_f3_s1", "anchor"),
    ("own_mc_mse_per_lead_b1_f1_s0", "e1"), ("own_final_mc_mse_per_lead_b1_all_s0", "e1"),
    ("model_v2c", "e1"), ("E1", "e1"),
    ("own_cpilot_mse_per_lead_b1_f3_s0", "arm_c"), ("own_final_c_mse_per_lead_b1_all_s0", "arm_c"),
    ("Arm C", "arm_c"),
    ("own_m_mse_per_lead_b1_ext_s1", "arm_m"),
    ("baseline_resnet1d", "baseline"), ("stmem_offshelf_anchorband", "baseline"),
    ("own_mc_mse_e30_per_lead_b1_f1_s0", None), ("own_cpilot_none_per_lead_b0_f0_s0", None),
    ("own_cmens_e1_f2", None), ("lejepa_per_lead_b0_f0_s0", None),
])
def test_model_key(name, key):
    assert fs.model_key(name) == key


@pytest.mark.parametrize("name,key", [
    ("CODE-15%", "CODE-15%"), ("code_15", "CODE-15%"), ("CODE15", "CODE-15%"),
    ("samitrop", "SaMi-Trop"), ("SaMi-Trop_3", "SaMi-Trop 3"), ("ptbxl", "PTB-XL"),
    ("MIMIC-IV-ECG", "MIMIC-IV-ECG"), ("mimic", "MIMIC-IV-ECG"), ("REDS-II", "REDS-II"),
    ("ELSA", "ELSA-Brasil"), ("elsa_brasil", "ELSA-Brasil"), ("Georgia", None),
])
def test_cohort_key(name, key):
    assert fs.cohort_key(name) == key


def test_unknown_entities_raise():
    with pytest.raises(KeyError):
        fs.model_style("lejepa_per_lead_b0_f0_s0")
    with pytest.raises(KeyError):
        fs.cohort_style("Georgia")
    assert fs.colour("ELSA-Brasil") == fs.COHORT_STYLES["ELSA-Brasil"].colour
    assert fs.colour("model_v2c") == fs.MODEL_STYLES["e1"].colour


def test_new_figure_is_at_the_declared_size():
    """IOP final widths: 8.5 cm single column, 15 cm double column."""
    assert fs.WIDTHS_CM == {"single": 8.5, "double": 15.0}
    fig, ax = fs.new_figure("single", 5.0)
    w, h = fig.get_size_inches()
    assert w == pytest.approx(8.5 / 2.54) and h == pytest.approx(5.0 / 2.54)
    fig2, axes = fs.new_figure("double", nrows=2, ncols=3)
    assert axes.shape == (2, 3)
    assert fig2.get_size_inches()[0] == pytest.approx(15.0 / 2.54)
    assert fig2.get_size_inches()[1] == pytest.approx(12.0 / 2.54)
    fig3, _ = fs.new_figure(12.0, 4.0)
    assert fig3.get_size_inches()[0] == pytest.approx(12.0 / 2.54)
    for bad in ("triple", 30.0, 0.5, 17.2):
        with pytest.raises(ValueError):
            fs.new_figure(bad)
    with pytest.raises(ValueError):
        fs.new_figure("single", 40.0)
    import matplotlib.pyplot as plt
    plt.close("all")


def test_rc_is_helvetica_clone_thin_and_open():
    """IOP: standard families only (Helvetica clone), text 8-12 pt."""
    fs.use()
    import matplotlib.pyplot as plt
    rc = plt.rcParams
    assert rc["font.family"] == ["sans-serif"] and rc["font.sans-serif"][0] == fs.FONT_FAMILY
    assert rc["mathtext.fontset"] == "custom" and rc["mathtext.rm"] == fs.FONT_FAMILY
    assert min(fs.FONT_SIZES.values()) >= fs.MIN_TEXT_PT == 8.0
    assert 8 <= rc["font.size"] <= 12 and rc["xtick.labelsize"] >= 8 and rc["legend.fontsize"] >= 8
    assert rc["axes.spines.top"] is False and rc["axes.spines.right"] is False
    assert rc["axes.linewidth"] <= 0.8
    assert rc["pdf.fonttype"] == 42


def test_savefig_writes_pdf_and_png_without_cropping(tmp_path):
    from matplotlib import font_manager
    fig, ax = fs.new_figure("single", 4.0)
    ax.plot([0, 1], [0, 1], **fs.model_style("e1").line_kw())
    fs.panel_label(ax, "a")
    paths = fs.savefig(fig, "unit_test_fig", tmp_path)
    assert [p.name for p in paths] == ["unit_test_fig.pdf", "unit_test_fig.png"]
    pdf = paths[0].read_bytes()
    assert pdf.startswith(b"%PDF") and b"CreationDate" not in pdf
    if fs.ensure_fonts():
        assert b"NimbusSans-Regular" in pdf and b"FontFile2" in pdf  # embedded TrueType, not a fallback
        assert b"/Type3" not in pdf
    from PIL import Image
    with Image.open(paths[1]) as im:
        w, h = im.size
    assert w == pytest.approx(8.5 / 2.54 * 300, abs=2) and h == pytest.approx(4.0 / 2.54 * 300, abs=2)
    with pytest.raises(ValueError):
        fs.savefig(fig, "Bad Name.pdf", tmp_path)
    assert font_manager.findfont(fs.FONT_FAMILY).lower().endswith(".ttf")


def test_rebuild_is_byte_stable(tmp_path):
    def draw(out):
        fig, ax = fs.new_figure("single", 4.0)
        ax.bar([0, 1], [1, 2], **fs.cohort_style("PTB-XL").fill_kw())
        return fs.savefig(fig, "stable", out, formats=("pdf",))[0].read_bytes()
    assert draw(tmp_path / "a") == draw(tmp_path / "b")


def test_write_caption_requires_sources(tmp_path):
    p = fs.write_caption("unit_test_fig", "Age by source.", sources=["S9.data:age_mean_CODE-15% / mean"],
                         out_dir=tmp_path)
    assert p.name == "unit_test_fig.caption.md"
    text = p.read_text()
    assert "Age by source." in text and "S9.data:age_mean_CODE-15%" in text
    with pytest.raises(ValueError):
        fs.write_caption("unit_test_fig", "x", sources=[], out_dir=tmp_path)


def test_helpers_draw(tmp_path):
    fig, ax = fs.new_figure("single", 5.0)
    fs.pointrange(ax, [0, 1], [0.4, 0.5], [0.35, 0.45], [0.45, 0.55], entity="anchor")
    fs.pointrange(ax, [0.4], [2], [0.3], [0.5], orientation="h", entity="ELSA-Brasil")
    fs.reference_line(ax, 0.5)
    fs.grid(ax)
    txt = fs.panel_label(ax, "b")
    assert txt.get_text() == "(b)"
    assert fs.sequential_cmap()(0.0) != fs.sequential_cmap()(1.0)
    fs.savefig(fig, "helpers", tmp_path)


def test_text_below_8_pt_is_refused(tmp_path):
    fig, ax = fs.new_figure("single", 4.0)
    ax.text(0.5, 0.5, "too small", fontsize=7.0)
    with pytest.raises(ValueError, match="below 8"):
        fs.savefig(fig, "small_text", tmp_path)
    fig2, ax2 = fs.new_figure("single", 4.0)
    ax2.text(0.5, 0.5, "fine", fontsize=8.0)
    assert fs.savefig(fig2, "ok_text", tmp_path)


def test_mathtext_scripts_and_log_exponents_count_at_their_rendered_size(tmp_path):
    """Figure review X4: mathtext super/subscripts render at 0.7 x, so 8 pt ``$10^{3}$`` draws a 5.6 pt exponent."""
    assert fs.effective_text_size(r"$\mathdefault{10^{-3}}$", 8.0) == pytest.approx(5.6)
    assert fs.effective_text_size("log$_{10}$ PSD (mV$^2$/Hz)", 8.5) == pytest.approx(5.95)
    assert fs.effective_text_size(r"$\Delta$TPR@5% (clean $-$ corrupted)", 8.5) == 8.5
    assert fs.effective_text_size("plain 5% and 2^3 outside math", 8.0) == 8.0
    fig, ax = fs.new_figure("single", 4.0)
    ax.set_ylabel(r"PSD (mV$^2$/Hz)")
    with pytest.raises(ValueError, match="below 8"):
        fs.savefig(fig, "script_label", tmp_path)
    fig2, ax2 = fs.new_figure("single", 4.0)
    ax2.plot([1e-3, 1e3], [0, 1])
    ax2.set_xscale("log")  # default log formatter: 10^k with a 0.7 x exponent
    with pytest.raises(ValueError, match="below 8"):
        fs.savefig(fig2, "log_default", tmp_path)
    fig3, ax3 = fs.new_figure("single", 4.0)
    ax3.plot([1e-3, 1e6], [0, 1])
    ax3.set_xscale("log")
    ax3.xaxis.set_major_formatter(fs.plain_log_formatter())
    from matplotlib.ticker import NullFormatter
    ax3.xaxis.set_minor_formatter(NullFormatter())
    ax3.set_ylabel("PSD (mV\u00b2/Hz)")
    assert fs.savefig(fig3, "log_plain", tmp_path)
    f = fs.plain_log_formatter()
    assert [f(v) for v in (0.001, 0.1, 1, 100, 1e4, 1e6)] == ["0.001", "0.1", "1", "100", "10,000", "1,000,000"]


def test_internal_panels_name_the_refitted_anchor_the_cinc_encoder():
    """Figure review X1: 'CinC entry 2813' is the published entry; on internal panels it is the CinC encoder."""
    st, internal = fs.model_style("anchor"), fs.internal_style("anchor")
    assert internal.label == st.label == "SwissBeatsNet (original)"
    assert (internal.colour, internal.marker, internal.linestyle, internal.hatch) == (
        st.colour, st.marker, st.linestyle, st.hatch)
    assert fs.internal_style("e1") == fs.model_style("e1")


def test_registered_highlight_is_larger_and_ink_ringed():
    """Figure review X5: among ink entry circles the registered marker needs a cue that survives greyscale."""
    kw, entry = fs.highlight_kw(), fs.entry_kw(True)
    assert kw["marker"] == "o" and kw["markerfacecolor"] == fs.MODEL_STYLES["e1"].colour
    assert kw["markeredgecolor"] == fs.INK and kw["markersize"] >= 1.6 * entry["markersize"]


def test_model_colours_separate_in_greyscale():
    """The 2026-11-13 plan: the anchor orange and arm C's old green had equal lightness (67.1 vs 66.9 OKLab)."""
    L = {k: fs.lightness(fs.MODEL_STYLES[k].colour) for k in MODELS4}
    assert abs(L["anchor"] - L["arm_c"]) >= 8.0
    assert abs(L["e1"] - L["arm_c"]) >= 8.0
    assert abs(L["arm_m"] - L["arm_c"]) >= 8.0
    assert abs(L["e1"] - L["anchor"]) >= 8.0


def test_class_red_is_separable_from_the_anchor_orange_for_deuteranopes():
    red, orange = fs.CLASS_COLOURS["positive"], fs.MODEL_STYLES["anchor"].colour
    assert min(fs.delta_e(red, orange, k) for k in ("protan", "deutan")) >= fs.CVD_TARGET


def test_pale_colours_carry_an_ink_edge_and_dark_fills_a_white_hatch():
    for st in list(fs.MODEL_STYLES.values()) + list(fs.COHORT_STYLES.values()):
        if st.pale:
            assert st.edge == fs.INK_2 and st.marker_kw()["markeredgecolor"] == fs.INK_2, st.key
    assert fs.COHORT_STYLES["REDS-II"].pale and fs.MODEL_STYLES["context"].pale
    assert fs.MODEL_STYLES["arm_c"].fill_kw()["edgecolor"] == fs.SURFACE
    assert fs.MODEL_STYLES["anchor"].fill_kw()["edgecolor"] == fs.INK_2


def test_display_labels_carry_no_internal_names():
    """Author decision 2026-11-13: no E1, arm C/M, anchor or abbreviations in figure text."""
    import re
    labels = {k: st.label for k, st in fs.MODEL_STYLES.items()}
    assert labels["e1"] == "SwissBeatsNet" and labels["anchor"] == "SwissBeatsNet (original)"
    assert labels["arm_c"] == "SwissBeatsNet (in-domain only)" and labels["arm_m"] == "SwissBeatsNet (MIMIC-IV-ECG only)"
    for lab in labels.values():
        assert not re.search(r"\bE1\b|\b[Aa]rm\b|[Aa]nchor|good_disco", lab), lab
    assert fs.MODEL_STYLES["anchor"].marker == "s" and fs.MODEL_STYLES["arm_m"].marker == "D"


def test_entry_markers_are_ink_circles_filled_when_ranked():
    r, u = fs.entry_kw(True), fs.entry_kw(False)
    assert r["marker"] == u["marker"] == "o" and r["color"] == fs.INK_2
    assert r["markerfacecolor"] == fs.INK_2 and u["markerfacecolor"] == fs.SURFACE
