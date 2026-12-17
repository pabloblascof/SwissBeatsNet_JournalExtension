"""Figure: cohort profile of the three training corpora (S9.shift).

Panels: (a) age by group (density histograms from metadata.parquet; registered
medians marked); (b) female share; (c) record-format composition; (d) label
prevalence by acquisition cell; (e) CODE-15% prevalence by age band and sex;
(f) conduction-label composition. Every value read off (b)-(f) and every
marker in (a) is an S9.shift registry row written by
``scripts/experiments/dataset_shift.py`` (stages ``profile``, ``acq``).

Layout (15 cm, three rows of two panels): each panel sits in its own subfigure
so that its letter can stand at the subfigure's left edge, left of the long
group labels. Groups are coloured by source (fixed cohort colours and
markers); filled = Chagas-positive group, open = negative. Record formats are
ink greys with a hatch for the residual class (not a model or cohort colour).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.paper import figstyle as fs
from scripts.paper.figs import _shift_common as C

NAME = "dataset_profile"
METADATA = C.REPO_ROOT / "data" / "cache" / "metadata.parquet"
HEIGHT_CM = 16.2

#: (label, cohort token, label token, source for styling, positive?)
GROUPS = (
    ("CODE-15% negatives", "CODE-15%", "neg", "CODE-15%", False),
    ("CODE-15% positives", "CODE-15%", "pos", "CODE-15%", True),
    ("SaMi-Trop", "SaMi-Trop", "all", "SaMi-Trop", True),
    ("PTB-XL", "PTB-XL", "all", "PTB-XL", False),
)
#: Age-histogram line style per group: every group its own dash pattern (greyscale-safe); SaMi-Trop and PTB-XL
#: keep their fixed cohort line styles, the two CODE-15% groups are solid (positive) and dotted (negative).
AGE_LINESTYLE = {"CODE-15% negatives": (0, (1.0, 1.2)), "CODE-15% positives": "-",
                 "SaMi-Trop": fs.cohort_style("SaMi-Trop").linestyle, "PTB-XL": fs.cohort_style("PTB-XL").linestyle}
FORMATS = (("7.3s", "7.3 s"), ("10.2s", "10.2 s"), ("10s", "10 s"), ("other", "other length"))
#: Format segments: ink greys light -> dark, the residual class (zero-trimmed records) white with a hatch.
FORMAT_FILL = {"7.3s": dict(facecolor=fs.GRID), "10.2s": dict(facecolor=fs.MUTED),
               "10s": dict(facecolor=fs.INK_2), "other": dict(facecolor=fs.SURFACE, hatch="////")}
CONDUCTION = (("RBBB", "Right bundle\nbranch block"), ("LBBB", "Left bundle\nbranch block"),
              ("1dAVb", "First-degree\nAV block"), ("SB", "Sinus bradycardia"),
              ("ST", "Sinus tachycardia"), ("AF", "Atrial fibrillation"), ("normal_ecg", "Normal ECG"))
HEAT_COLUMNS = ("CODE-15%\nnegatives", "CODE-15%\npositives", "SaMi-Trop", "PTB-XL")


def _marker_kw(source: str, positive: bool, size: float = 4.5) -> dict:
    st = fs.cohort_style(source)
    return dict(marker=st.marker, markersize=size, color=st.colour, markeredgecolor=st.colour,
                markerfacecolor=st.colour if positive else fs.SURFACE, markeredgewidth=0.9)


def _layout():
    """Six single-axes subfigures: rows (a, b), (c, d), (e, f); returns the figure and the six axes."""
    fig = fs.new_figure("double", HEIGHT_CM)[0]
    fig.clf()
    rows = fig.subfigures(3, 1, height_ratios=[5.2, 4.9, 6.1])
    axes = []
    for row, ratios in zip(rows, ([0.5, 0.5], [0.5, 0.5], [0.35, 0.65])):
        for sf in row.subfigures(1, 2, width_ratios=ratios):
            axes.append(sf.subplots())
    return fig, axes


def build(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    R = C.ShiftRows()
    used: set[str] = set()

    def get(key, metric, **kw):
        v = R.get(key, metric, **kw)
        if v is not None:
            used.add(f"{key} ({metric})")
        return v

    meta = pd.read_parquet(METADATA, columns=["source", "label_any_positive", "age"])
    fig, (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f) = _layout()
    ylab = [g[0] for g in GROUPS]
    yy = np.arange(len(GROUPS))[::-1]

    # (a) age ------------------------------------------------------------------
    bins = np.arange(0, 95, 5)  # 0-90; ages above 89 are drawn in the last bin
    # medians under the axis, staggered in two rows so that neighbouring markers never overlap (review DP-4)
    med_y = {"CODE-15% negatives": -0.22, "CODE-15% positives": -0.5, "SaMi-Trop": -0.5, "PTB-XL": -0.22}
    for label, cohort, lab, src, pos in GROUPS:
        m = meta["source"] == cohort
        if lab != "all":
            m &= meta["label_any_positive"] == (1.0 if lab == "pos" else 0.0)
        ages = meta.loc[m, "age"].clip(upper=90).to_numpy()
        h, e = np.histogram(ages, bins=bins, density=True)
        st = fs.cohort_style(src)
        ax_a.stairs(h * 100, e, color=st.colour, linewidth=1.1, baseline=None, linestyle=AGE_LINESTYLE[label],
                    label=label)
        med = get(f"profile.age.{cohort}.{lab}", "median")
        if med is not None:
            ax_a.plot([med.value], [med_y[label]], clip_on=False, zorder=4, **_marker_kw(src, pos, 4.0))
    ax_a.set_xlabel("Age (years; > 89 shown at 90)")
    ax_a.set_ylabel("Records (% per year of age)")
    ax_a.set_xlim(0, 95)
    ax_a.set_ylim(-0.7, 4.4)
    ax_a.set_yticks([0, 1, 2, 3, 4])
    ax_a.spines["left"].set_bounds(0, 4.4)
    ax_a.legend(loc="upper left", ncol=2, handlelength=2.2, columnspacing=0.8, handletextpad=0.4,
                borderaxespad=0.1)
    fs.grid(ax_a, "y")

    # (b) female share -----------------------------------------------------------
    for y, (label, cohort, lab, src, pos) in zip(yy, GROUPS):
        C.errorbar_h(ax_b, y, get(f"profile.female.{cohort}.{lab}", "share"), scale=100, **_marker_kw(src, pos))
    ax_b.set_yticks(yy, ylab)
    ax_b.set_xlabel("Female (% of records)")
    fs.reference_line(ax_b, 50, orientation="v")
    ax_b.set_ylim(-0.6, len(GROUPS) - 0.4)
    fs.grid(ax_b, "x")

    # (c) record formats: segments labelled in place (no legend); the residual class is the hatched segment
    for y, (label, cohort, lab, src, pos) in zip(yy, GROUPS):
        left = 0.0
        for fmt, flabel in FORMATS:
            v = get(f"profile.format_{fmt}.{cohort}.{lab}", "share")
            if v is None or v.value <= 0:
                continue
            w = 100 * v.value
            ax_c.barh(y, w, left=left, height=0.66, edgecolor=fs.INK_2, linewidth=0.4, **FORMAT_FILL[fmt])
            if fmt != "other" and w >= 15:
                ax_c.text(left + w / 2, y, flabel, ha="center", va="center", fontsize=fs.FONT_SIZES["small"],
                          color=fs.SURFACE if fmt == "10s" else fs.INK)
            left += w
    ax_c.set_yticks(yy, ylab)
    ax_c.set_ylim(-0.6, len(GROUPS) - 0.4)
    from matplotlib.patches import Patch
    ax_c.legend(handles=[Patch(edgecolor=fs.INK_2, linewidth=0.4, label="shortened (zero trim)",
                               **FORMAT_FILL["other"])],
                loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1, handlelength=1.4)
    ax_c.set_xlim(0, 100)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Record format (% of records)")

    # (d) prevalence by acquisition cell -----------------------------------------
    cells = (("CODE-15% 7.3 s", "acq.prevalence.CODE-15%.7.3s"),
             ("CODE-15% 10.2 s", "acq.prevalence.CODE-15%.10.2s"),
             ("CODE-15% other", "acq.prevalence.CODE-15%.other"),
             ("All 7.3 s records", "acq.prevalence.format.7.3s"),
             ("All 10.2 s records", "acq.prevalence.format.10.2s"),
             ("All 400 Hz records", "acq.prevalence.fs400"))
    yd = np.arange(len(cells))[::-1]
    for y, (lab, key) in zip(yd, cells):
        kw = _marker_kw("CODE-15%", True) if lab.startswith("CODE") else dict(
            marker="o", markersize=4.5, color=fs.INK_2, markerfacecolor=fs.INK_2, markeredgecolor=fs.INK_2)
        C.errorbar_h(ax_d, y, get(key, "share"), scale=100, **kw)
    ref = get("profile.prevalence.CODE-15%", "share")
    if ref is not None:
        fs.reference_line(ax_d, 100 * ref.value, orientation="v", color=fs.INK_2, linestyle=(0, (3, 2)))
        ax_d.text(100 * ref.value, 1.0, "CODE-15% overall", transform=ax_d.get_xaxis_transform(), ha="center",
                  va="bottom", fontsize=fs.FONT_SIZES["small"], color=fs.INK_2)
    ax_d.set_yticks(yd, [c[0] for c in cells])
    ax_d.set_ylim(-0.6, len(cells) - 0.4)
    ax_d.set_xlabel("Chagas-positive (% of records)")
    ax_d.set_xlim(left=0)
    sami = get("acq.prevalence.SaMi-Trop.10.2s", "share")
    ptb = get("acq.prevalence.fs500", "share")
    single_class = sami is not None and ptb is not None and sami.value == 1.0 and ptb.value == 0.0
    fs.grid(ax_d, "x")

    # (e) CODE-15% prevalence by age band and sex ----------------------------------
    bands = ("<40", "40-60", ">60")
    xb = np.arange(len(bands))
    for dx, sex, mk, fc, ls in ((-0.08, "Female", "o", fs.INK, "-"), (0.08, "Male", "s", fs.SURFACE, ":")):
        vals = [get(f"profile.prevalence_by_age_sex.CODE-15%.{b}.{sex}", "share") for b in bands]
        for x, v in zip(xb, vals):
            if v is None:
                continue
            ax_e.errorbar([x + dx], [100 * v.value], yerr=[[100 * (v.value - v.lo)], [100 * (v.hi - v.value)]],
                          marker=mk, markersize=4.5, color=fs.INK, markerfacecolor=fc, markeredgecolor=fs.INK,
                          linestyle="none", elinewidth=0.8, capsize=1.5, zorder=3,
                          label=sex if x == xb[0] else None)
        ys = [100 * v.value if v is not None else np.nan for v in vals]
        ax_e.plot(xb + dx, ys, color=fs.INK_2, linewidth=0.7, linestyle=ls, zorder=2)
    ax_e.set_xticks(xb, ["< 40", "40–60", "> 60"])
    ax_e.set_xlim(-0.4, len(bands) - 0.6)
    ax_e.set_xlabel("Age band (years), CODE-15%")
    ax_e.set_ylabel("Chagas-positive (% of records)")
    ax_e.set_ylim(bottom=0)
    ax_e.legend(loc="upper left", handlelength=1.6, borderaxespad=0.1)
    fs.grid(ax_e, "y")

    # (f) conduction-label composition -------------------------------------------
    mat = np.full((len(CONDUCTION), len(GROUPS)), np.nan)
    for j, (label, cohort, lab, src, pos) in enumerate(GROUPS):
        for i, (col, _) in enumerate(CONDUCTION):
            v = get(f"profile.{col}.{cohort}.{lab}", "share")
            if v is not None:
                mat[i, j] = 100 * v.value
    shown = np.where(np.isnan(mat), np.nan, np.log10(np.maximum(mat, 0.1)))
    cmap = fs.sequential_cmap()
    cmap.set_bad(fs.GRID)
    ax_f.imshow(np.ma.masked_invalid(shown), cmap=cmap, aspect="auto", vmin=np.log10(0.5), vmax=np.log10(60))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            txt = "n/a" if np.isnan(mat[i, j]) else f"{mat[i, j]:.1f}"
            dark = (not np.isnan(mat[i, j])) and shown[i, j] > np.log10(12)
            ax_f.text(j, i, txt, ha="center", va="center", fontsize=fs.FONT_SIZES["small"],
                      color=fs.SURFACE if dark else fs.INK)
    ax_f.set_xticks(range(len(GROUPS)), HEAT_COLUMNS)
    ax_f.set_yticks(range(len(CONDUCTION)), [c[1] for c in CONDUCTION])
    ax_f.tick_params(length=0)
    ax_f.set_xlabel("Records with the label (% of group)")
    for sp in ax_f.spines.values():
        sp.set_visible(False)

    for ax, lab in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f), "abcdef"):
        fs.panel_label(ax, lab, x=0.0)
    paths = fs.savefig(fig, NAME, out_dir)
    every_cell = ("; SaMi-Trop is positive and PTB-XL negative in every cell" if single_class else "")
    caption = (
        "Profile of the three training corpora. (a) Age distribution of records by group (PTB-XL ages above 89 "
        "drawn at 90); markers below the axis: medians. (b) Female "
        "share of records. (c) Record formats: 7.3 s and 10.2 s at 400 Hz, 10 s at 500 Hz; hatched: records "
        "shortened by the converters' zero trim. (d) Chagas-positive share by acquisition cell; dashed rule: "
        f"CODE-15% prevalence{every_cell}. (e) CODE-15% prevalence by age band and sex. (f) Conduction labels as "
        "recorded (CODE-15%: text-mined reports; PTB-XL: cardiologist statements; SaMi-Trop: normal-ECG flag "
        "only; AV, atrioventricular). Filled markers: "
        "Chagas-positive groups; open: negative groups. Whiskers: 95% patient-cluster bootstrap interval."
    )
    paths.append(fs.write_caption(
        NAME, caption,
        sources=[
            "registry S9.shift rows (model `dataset`, split `all`): " + "; ".join(sorted(used)),
            f"{C.DRIVER} stages `profile` and `acq` -> results/experiments/dataset_shift/cohort_profile.json, "
            "acquisition_label.json",
            "panel (a) histograms: data/cache/metadata.parquet (366,185 records; src/data/metadata.py)",
        ],
        out_dir=out_dir,
        notes="Prevalence uses the primary any-positive label (D-025). Format definitions: "
              "src/compass/dataset_shift.py FORMATS (7.3 s = 2,934 samples, 10.2 s = 4,096 samples). PTB-XL "
              "releases ages above 89 as 300; they are drawn at 90. CODE-15% conduction labels are text-mined and "
              "not adjudicated (02_DATA.md §13); PTB-XL labels are SCP statements with the code present. "
              "Intervals: 1000x bootstrap over patients (one registry row per statistic, no seeds).",
    ))
    return paths
