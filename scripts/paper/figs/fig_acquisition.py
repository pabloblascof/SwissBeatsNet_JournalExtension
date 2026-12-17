"""Figure ``fig_acquisition`` (main Fig. 4): source and format rank the label; models separate the corpora; a
120 Hz acquisition sub-chain lifts scores and notching the line removes most of it (S9.shift).

(a) Classifier two-sample tests for seven contrasts: summary features of the raw and preprocessed signal (ink) and
    frozen encoder features of the three models (``fig_shift.panel_c2st``).
(b) Label AUROC of acquisition-only scores (``fig_shift.panel_acquisition``).
(c) The strong-120 Hz sub-chain: the trained models' logit for line vs no-line records, before and after a 120 Hz
    notch of the raw records (``fig_shift.panel_notch``).

The logit panel and the two embeddings of the former ``shift`` figure are ``shift_supp``.
"""

from __future__ import annotations

from pathlib import Path

from scripts.paper import figstyle as fs
from scripts.paper.figs import _shift_common as C
from scripts.paper.figs import fig_shift as SH

NAME = "fig_acquisition"


def panel_notch_dumbbell(ax, R, used: set[str]) -> None:
    """Panel (c), simplified (author request 2026-12-17): per comparison, one horizontal line per model from its
    AUROC on the original records (filled marker) to its AUROC after the 120 Hz notch (open marker). No arrows,
    no whiskers; the per-run ranges stay in the registry and the caption's source list."""
    import numpy as np

    rows = SH.notch_rows(R, used)
    yf = SH._rows_axis(ax, [r[1] for r in rows], len(rows))
    ax.axhline(yf[2] - 0.5, color=fs.INK_2, linewidth=0.5, zorder=0)
    offs = np.linspace(0.24, -0.24, len(SH.ENCODERS))
    for y, (key, _) in zip(yf, rows):
        for j, (mkey, models) in enumerate(SH.ENCODERS):
            st = fs.internal_style(mkey)
            pts = {}
            for v in (SH.NOTCH_BEFORE, SH.NOTCH_AFTER):
                p = R.pooled(f"notch.{v}.{key}", "auroc", models=models, split_prefix="outer_fold_")
                if p is not None:
                    used.add(f"notch.{v}.{key} (auroc; 5 folds x 3 head seeds)")
                    pts[v] = p["mean"]
            yy = y + offs[j]
            if len(pts) == 2:
                ax.plot([pts[SH.NOTCH_BEFORE], pts[SH.NOTCH_AFTER]], [yy, yy], color=st.colour, linewidth=1.0,
                        solid_capstyle="butt", zorder=2)
            for v, x in pts.items():
                ax.plot([x], [yy], zorder=3, **st.marker_kw(4.2, filled=v == SH.NOTCH_BEFORE))
    ax.set_xlim(0.35, 1.02)
    ax.set_xlabel("AUROC of the Chagas score, 10.2 s records")
    fs.reference_line(ax, 0.5, orientation="v")
    SH.chance_label(ax)
    fs.grid(ax, "x")


def build(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    R = C.ShiftRows()
    used: set[str] = set()
    fig = fs.new_figure("double", 12.0)[0]
    fig.clf()
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.1, 0.95], hspace=0.02)
    ax_a = top.subplots(1, 1)
    ax_b, ax_c = bottom.subplots(1, 2, gridspec_kw=dict(width_ratios=[0.42, 1.0]))
    SH.panel_c2st(ax_a, R, used)
    fs.grid(ax_a, "x")
    top.legend(handles=SH.c2st_handles(), loc="outside upper center", ncol=3, columnspacing=1.4,
               handletextpad=0.3, title="Signal summaries (first row) and frozen encoder features (second row)",
               title_fontsize=fs.FONT_SIZES["small"])
    SH.panel_acquisition(ax_b, R, used)
    panel_notch_dumbbell(ax_c, R, used)
    ax_c.legend(handles=SH.notch_handles(), loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2,
                borderaxespad=0.2, handletextpad=0.3)
    fs.panel_label(ax_a, "a", x=0.0)
    fs.panel_label(ax_b, "b", x=0.0)
    fs.panel_label_left(ax_c, "c")
    paths = fs.savefig(fig, NAME, out_dir)
    caption = (
        "Acquisition carries the label. (a) Area under the receiver operating characteristic curve (AUROC) of a "
        "two-group probe, from signal summaries (whiskers: "
        f"{fs.INTERVALS['probe_bootstrap']}) or frozen encoder features (whiskers: "
        f"{fs.INTERVALS['range']}). (b) Label AUROC of acquisition-only scores; 95% bootstrap intervals narrower "
        "than the markers. (c) AUROC of the models' scores, records with against without a strong 120 Hz line, "
        "and SaMi-Trop against CODE-15% negatives: each line runs from the original records (filled) to the same "
        "records after notching the line (open), mean of 15 runs.")
    paths.append(fs.write_caption(
        NAME, caption, sources=["registry S9.shift rows: " + "; ".join(sorted(used))] + SH.SOURCES_COMMON,
        out_dir=out_dir,
        notes="Probe: src/compass/dataset_shift.py c2st_scores (patient-disjoint folds, one record per patient). "
              "Acquisition-only score: cell prevalence estimated on the other outer folds. The 120 Hz line: at least "
              "30 dB above its neighbourhood (driver LINE120_DB); every 10.2 s record scanned. The notch: "
              "src/compass/dataset_shift.py notch_lines (zero-phase IIR notch, Q = 30, at the native rate, before "
              "preprocessing); notched records are re-preprocessed, re-embedded by the same frozen encoder and "
              "re-scored by the same head. Records in (c): every 10.2 s record carrying the line, every 10.2 s "
              "SaMi-Trop and CODE-15% positive record without it, and 100 CODE-15% negatives without it per fold. "
              "The 120 Hz analyses are post hoc."))
    return paths
