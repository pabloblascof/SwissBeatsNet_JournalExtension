"""Figure ``fig_design`` (main Fig. 1): what we hold, what we never see, and how one registered run links them.

A study-design schematic drawn in matplotlib (no TeX on the build host). It prints **design constants only** --
no metric value and no count:

* sampling rates, record durations and label types of the corpora: the Challenge data description quoted in
  ``docs/paper_handoff/02_DATA.md`` section 2 (CODE-15%, SaMi-Trop, PTB-XL) and ``src/data/mimic.py`` /
  ``data/manifests/mimic_iv_ecg.json`` (MIMIC-IV-ECG), as cited by ``_diagram_numbers.CITATIONS``;
* the number of outer folds (``_diagram_numbers.N_OUTER``) and the duration-aware frame's record length and
  prevalence (``src/compass/duration.py`` ``LONG_SECONDS``, ``PREVALENCE``), read from code;
* the hidden cohorts' construction (replicated negatives vs native prevalence): Reyna et al., arXiv:2510.02202.

Whether the second registered run (demographics only, registration-v3) has a result is read from the registry
(``_heldout.demographics``): without rows the schematic says "result pending".
"""

from __future__ import annotations

from pathlib import Path

from matplotlib.patches import FancyArrowPatch, Rectangle

from scripts.paper import figstyle as fs
from scripts.paper.figs import _diagram_numbers as DN
from scripts.paper.figs import _heldout as H
from src.compass import duration as DUR

NAME = "fig_design"
W, HGT = 15.0, 8.3  # cm; the axes are drawn in cm
LINE = 0.38  # cm between text lines at 8.5 pt
HEAD = 9.0  # pt: column headings (bold), above the 8.5 pt box text
BODY = 8.5  # pt: box text
#: Figure 1 is set in the paper's own face (Latin Modern Roman), upright and in ink, so that it reads as part of
#: the typeset page (author request 2026-12-17).
FONT = fs.SERIF_FAMILY if fs.ensure_serif_fonts() else "serif"

#: (cohort, line 2, line 3): design facts of the corpora we hold (Challenge data description, 02_DATA section 2).
TRAINING = (
    ("CODE-15%", "400 Hz, 7.3 or 10.2 s", "self-reported label, mixed"),
    ("SaMi-Trop", "400 Hz, 7.3 or 10.2 s", "serology, all positive"),
    ("PTB-XL", "500 Hz, 10 s", "assumed negative"),
)
PRETRAINING = (("MIMIC-IV-ECG", "500 Hz, 10 s", "no label used"),)
#: hidden cohorts (Reyna et al., arXiv:2510.02202): construction only
HIDDEN = (
    ("REDS-II", "serology, replicated negatives"),
    ("SaMi-Trop 3", "serology, replicated negatives"),
    ("ELSA-Brasil", "serology, native prevalence"),
)
ANALYSES = ("Phenotype\nstrata", "Acquisition\naudit", "Leave one\ncorpus out", "Model\nvariations")


def _box(ax, x, y_top, w, h, *, dashed: bool = False, lw: float = 0.6, fc: str = fs.SURFACE, ec: str = fs.INK_2):
    ax.add_patch(Rectangle((x, y_top - h), w, h, facecolor=fc, edgecolor=ec, linewidth=lw,
                           linestyle=(0, (4, 2)) if dashed else "-", zorder=1))


def _text(ax, x, y, s, *, weight="normal", color=fs.INK, ha="left", va="top", style="normal", size=None):
    # colour and style are accepted for the callers' sake but text is always upright and in ink (author request)
    ax.text(x, y, s, ha=ha, va=va, fontsize=size or BODY, fontweight=weight, color=fs.INK,
            fontstyle="normal", family=FONT, linespacing=1.15, zorder=3)


def _arrow(ax, p0, p1, *, label: str | None = None, label_xy=None):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, linewidth=0.7, color=fs.INK_2,
                                 shrinkA=0, shrinkB=0, zorder=2))
    if label:
        lx, ly = label_xy if label_xy else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.08)
        _text(ax, lx, ly, label, ha="center", va="bottom", color=fs.INK_2)


def _entry(ax, x, y, name: str, lines: tuple[str, ...]) -> float:
    """A cohort entry: its name in bold, then grey detail lines; returns the y below it.

    No cohort marker: in a schematic that also shows the registered model's circle, cohort glyphs would collide
    with model glyphs (CODE-15%'s circle and the registered circle print as one grey circle; figure review DES-5).
    """
    _text(ax, x + 0.06, y, name, weight="bold")
    for i, line in enumerate(lines):
        _text(ax, x + 0.06, y - LINE * (i + 1), line, color=fs.INK_2)
    return y - LINE * (len(lines) + 1)


def _elbow(ax, pts) -> None:
    """A right-angled connector through ``pts`` with an arrowhead on the last segment."""
    xs, ys = zip(*pts[:-1])
    ax.plot(list(xs), list(ys), color=fs.INK_2, linewidth=0.7, solid_capstyle="butt", zorder=2)
    _arrow(ax, pts[-2], pts[-1])


def build(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    demo = H.demographics()
    fig = fs.new_figure("double", HGT)[0]
    import matplotlib
    matplotlib.rcParams.update({"mathtext.fontset": "cm"})  # LaTeX math glyphs beside Latin Modern text
    fig.set_layout_engine("none")
    fig.clf()
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, HGT)
    ax.set_axis_off()
    head_y, first_top = HGT - 0.08, HGT - 0.52
    xl, wl = 0.08, 3.85
    xc, wc = 4.6, 4.75
    xr, wr = 10.02, 4.9

    # --- left: the corpora we hold -------------------------------------------------------------
    _text(ax, xl, head_y, "Training corpora (released)", weight="bold", size=HEAD)
    top = first_top
    h_train = len(TRAINING) * (3 * LINE + 0.22) + 0.12
    _box(ax, xl, top, wl, h_train)
    y = top - 0.12
    for name, l2, l3 in TRAINING:
        y = _entry(ax, xl + 0.1, y, name, (l2, l3)) - 0.22
    y_pre_head = top - h_train - 0.25
    _text(ax, xl, y_pre_head, "Pretraining only", weight="bold", size=HEAD)
    top_pre = y_pre_head - 0.45
    h_pre = 3 * LINE + 0.24
    _box(ax, xl, top_pre, wl, h_pre)
    _entry(ax, xl + 0.1, top_pre - 0.12, PRETRAINING[0][0], PRETRAINING[0][1:])

    # --- centre: internal evaluation ---------------------------------------------------------------
    _text(ax, xc, head_y, "Internal evaluation", weight="bold", size=HEAD)
    a_top, a_h = first_top, 3 * LINE + 0.2
    _box(ax, xc, a_top, wc, a_h)
    _text(ax, xc + 0.12, a_top - 0.1, "Cross-validation", weight="bold")
    _text(ax, xc + 0.12, a_top - 0.1 - LINE, f"{DN.N_OUTER} patient-disjoint reporting folds;", color=fs.INK_2)
    _text(ax, xc + 0.12, a_top - 0.1 - 2 * LINE, "selection on inner folds only", color=fs.INK_2)
    b_top, b_h = a_top - a_h - 0.4, 4 * LINE + 0.2
    _arrow(ax, (xc + wc / 2, a_top - a_h), (xc + wc / 2, b_top))
    _box(ax, xc, b_top, wc, b_h)
    _text(ax, xc + 0.12, b_top - 0.1, "Evaluation frames", weight="bold")
    for i, line in enumerate((f"records $\\geq$ {DUR.LONG_SECONDS:g} s at {100 * DUR.PREVALENCE:g}% prevalence;",
                              "format-matched negatives;", "hidden-cohort analogues")):
        _text(ax, xc + 0.12, b_top - 0.1 - (i + 1) * LINE, line, color=fs.INK_2)
    g_top = b_top - b_h - 0.4
    _arrow(ax, (xc + wc / 2, b_top - b_h), (xc + wc / 2, g_top))
    gw, gh, gap = (wc - 0.15) / 2, 2 * LINE + 0.18, 0.15
    for i, lab in enumerate(ANALYSES):
        r, c = divmod(i, 2)
        bx, by = xc + c * (gw + gap), g_top - r * (gh + gap)
        _box(ax, bx, by, gw, gh)
        _text(ax, bx + 0.12, by - 0.1, lab, weight="bold")
    r_top = g_top - 2 * gh - gap - 0.4
    _arrow(ax, (xc + wc / 2, g_top - 2 * gh - gap), (xc + wc / 2, r_top))
    r_h = 3 * LINE + 0.2
    _box(ax, xc, r_top, wc, r_h, lw=1.1, ec=fs.INK)
    ax.plot([xc + 0.24], [r_top - 0.27], zorder=3, **fs.highlight_kw(5.4))
    _text(ax, xc + 0.48, r_top - 0.1, "SwissBeatsNet", weight="bold")
    _text(ax, xc + 0.48, r_top - 0.1 - LINE, "fixed before the held-out", color=fs.INK_2)
    _text(ax, xc + 0.48, r_top - 0.1 - 2 * LINE, "evaluation", color=fs.INK_2)

    # corpora -> cross-validation (straight), MIMIC-IV-ECG -> cross-validation (elbow)
    a_mid = a_top - a_h / 2
    _arrow(ax, (xl + wl, a_mid), (xc, a_mid))
    pre_mid, x_turn = top_pre - h_pre / 2, xc - 0.28
    _elbow(ax, [(xl + wl, pre_mid), (x_turn, pre_mid), (x_turn, a_mid - 0.32), (xc, a_mid - 0.32)])

    # --- right: what we never see ----------------------------------------------------------------
    _text(ax, xr, head_y, "Hidden test cohorts", weight="bold", size=HEAD)
    d_top = first_top
    y = d_top - 0.1
    _text(ax, xr + 0.12, y, "records never released", color=fs.INK_2, style="italic")
    y -= LINE + 0.1
    for name, l2 in HIDDEN:
        y = _entry(ax, xr + 0.1, y, name, (l2,)) - 0.12
    _text(ax, xr + 0.12, y, "published per-cohort scores\nof every 2025 entry", color=fs.INK_2, style="italic")
    # the organiser-scored runs directly under the cohorts; the dashed box ends at its last line, so that it holds
    # no empty space (figure review DES-3); the run arrives from the registered-model box by an elbow
    y_sep = y - 2 * LINE - 0.3
    ax.plot([xr + 0.1, xr + wr - 0.1], [y_sep, y_sep], color=fs.GRID, linewidth=0.6, zorder=2)
    y_head = y_sep - 0.14
    _text(ax, xr + 0.12, y_head, "Single held-out evaluations", weight="bold")
    y_f32 = y_head - LINE - 0.1
    f32_mid = y_f32 - 0.16
    ax.plot([xr + 0.26], [f32_mid], zorder=3, **fs.highlight_kw(5.4))
    _text(ax, xr + 0.5, y_f32, "SwissBeatsNet (retrained)")
    second = "age-and-sex model" + ("" if demo else " (result pending)")
    y_second = y_f32 - LINE - 0.1
    _text(ax, xr + 0.5, y_second, second, color=fs.INK_2, style="normal" if demo else "italic")
    d_bottom = y_second - LINE - 0.22
    _box(ax, xr, d_top, wr, d_top - d_bottom, dashed=True)
    r_mid, x_turn_r = r_top - r_h / 2, (xc + wc + xr) / 2
    _elbow(ax, [(xc + wc, r_mid), (x_turn_r, r_mid), (x_turn_r, f32_mid), (xr + 0.1, f32_mid)])
    paths = fs.savefig(fig, NAME, out_dir)
    caption = (
        "Study design. Left: the three training corpora and the pretraining corpus, with sampling rate, record "
        "duration and label; every SaMi-Trop record is positive and every PTB-XL record is "
        "assumed negative, so the source predicts the label. Center: all internal analyses run on patient-disjoint "
        "folds of the training corpora and end in SwissBeatsNet. Right: the hidden test cohorts "
        "were never released; their published per-cohort scores and the two held-out evaluations "
        "are the only external evidence"
        + ("." if demo else " (the second run's result is pending).") + " No metric values are shown.")
    paths.append(fs.write_caption(NAME, caption, out_dir=out_dir, sources=[
        "design constants only: sampling rates, durations and label types from the Challenge data description "
        "(docs/paper_handoff/02_DATA.md section 2; " + DN.CITATIONS["ChallengePage"] + "); MIMIC-IV-ECG: "
        + DN.CITATIONS["Gow2023"],
        f"outer folds: scripts/paper/figs/_diagram_numbers.py N_OUTER = {DN.N_OUTER} "
        "(configs/splits/frozen_splits.json)",
        f"duration-aware frame: src/compass/duration.py LONG_SECONDS = {DUR.LONG_SECONDS:g}, "
        f"PREVALENCE = {DUR.PREVALENCE:g}",
        "hidden-cohort construction (replicated negatives; ELSA-Brasil at native prevalence): "
        + DN.CITATIONS["Reyna2026Challenge"],
        "second registered run status: registry model registered_demographics_v3 (task=S7.5) -- "
        + ("rows present" if demo else "no rows yet (result pending)"),
    ], notes="Generated by scripts/paper/figs/fig_design.py (matplotlib); supersedes the TikZ cohort header of "
             "diagrams/cohort_map.tex and panel (c) of diagrams/evaluation_protocol.tex for the main text."))
    return paths
