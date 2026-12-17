"""Figure ``confounding``: what the Chagas label travels with in the training corpora.

(a) Prevalence by source and record length (with sampling rate): single-class cohorts and the CODE-15%
    record-length shortcut (D-035).
(b) CODE-15% prevalence by age decade, separately for < 8 s and >= 8 s records: the length ratio holds at
    every age, and prevalence rises with age.
(c) How far one covariate ranks CODE-15% records on its own (AUROC with the covariate as the score).
(d) Follow-up intensity: patients with more exams are more often positive, per patient and per exam.
(e) Phenotype composition of CODE-15% positives and negatives, PTB-XL and SaMi-Trop.
(f) Prevalence among records with and without RBBB or a normal ECG, all records and >= 8 s.

Numbers: registry rows of task S9.biases (``scripts/experiments/label_bias.py`` stage ``confounding``).

Layout (15 cm): three rows of two panels, each panel in its own subfigure so that its letter stands at the
subfigure's left edge. Sources keep their fixed cohort colours; within CODE-15%, the >= 8 s records (and the
negatives in (e)) are the open, hatched variant. Series that are not cohorts ((c), (d)) are ink.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

from scripts.paper import figstyle as fs
from scripts.paper.figs import _s9_biases as S

NAME = "confounding"
HEIGHT_CM = 17.0
PCT = FuncFormatter(lambda v, _: f"{100 * v:g}%")
SMALL = fs.FONT_SIZES["small"]


def _src(key: str, metric: str) -> str:
    return f"S9.biases:{key} / {metric}"


def _share(v: float) -> str:
    return f"{100 * v:.1f}%"


def _bar(ax, x, st, *, style, hatch=None, face=None, width=0.7, label=None, horizontal=False):
    if st is None:
        return
    kw = dict(facecolor=face or style.colour, edgecolor=style.colour if face else fs.INK_2,
              linewidth=0.6 if face else 0.4, hatch=hatch, label=label)
    ok = np.isfinite(st.lo) and np.isfinite(st.hi)
    err = [[st.value - st.lo], [st.hi - st.value]] if ok else None
    if horizontal:
        ax.barh(x, st.value, height=width, **kw)
        if ok:
            ax.errorbar([st.value], [x], xerr=err, color=fs.INK, linewidth=0.7, capsize=1.5, linestyle="none")
    else:
        ax.bar(x, st.value, width=width, **kw)
        if ok:
            ax.errorbar([x], [st.value], yerr=err, color=fs.INK, linewidth=0.7, capsize=1.5, linestyle="none")


def _dot(ax, y, st, stat, *, filled: bool, size: float = 4.6, horizontal: bool = True) -> None:
    """A point with its interval whisker on a (log) value axis: a dot plot, never a bar whose length would depend on
    the axis floor (figure review CON-1). ``st``: the cohort style; open = the >= 8 s records."""
    ok = np.isfinite(stat.lo) and np.isfinite(stat.hi)
    kw = st.marker_kw(size, filled=filled)
    kw.pop("linestyle", None)
    if ok:
        err = [[stat.value - stat.lo], [stat.hi - stat.value]]
        ax.errorbar([stat.value], [y], xerr=err, ecolor=st.colour, elinewidth=0.8, capsize=1.5, linestyle="none",
                    zorder=3, **kw)
    else:
        ax.plot([stat.value], [y], linestyle="none", zorder=3, **kw)


def panel_a(ax) -> list[str]:
    code, sami, ptb = (fs.cohort_style(c) for c in ("CODE-15%", "SaMi-Trop", "PTB-XL"))
    items = [("prev_code15_dur_short", "CODE-15% < 8 s", code, True),
             ("prev_code15_dur_long", "CODE-15% ≥ 8 s", code, False),
             ("prev_source_samitrop", "SaMi-Trop", sami, True),
             ("prev_source_ptbxl", "PTB-XL", ptb, False)]
    floor = 5e-4
    ys = np.arange(len(items))[::-1]
    for y, (key, label, st, filled) in zip(ys, items):
        stat = S.dataset(key, "share")
        if stat is None:
            continue
        if stat.value <= 0:
            ax.plot([floor * 1.25], [y], clip_on=False, **st.marker_kw(4.6, filled=False))
            ax.text(floor * 1.9, y, "0% (assumed)", ha="left", va="center", fontsize=SMALL)
            continue
        _dot(ax, y, st, stat, filled=filled, size=5.0 if filled else 4.6)
        if stat.value >= 0.3:  # at the right edge: the value to the left of the point
            ax.text(stat.value / 1.5, y, _share(stat.value), ha="right", va="center", fontsize=SMALL)
        else:
            right = stat.hi if np.isfinite(stat.hi) else stat.value
            ax.text(right * 1.3, y, _share(stat.value), ha="left", va="center", fontsize=SMALL)
    ax.set_xscale("log")
    ax.set_xlim(floor, 1.6)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax.xaxis.set_major_formatter(PCT)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(ys, [it[1] for it in items])
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_xlabel("Chagas-positive records (log scale)")
    fs.grid(ax, "x")
    return [_src(k, "share") for k, *_ in items]


def panel_b(ax) -> list[str]:
    code = fs.cohort_style("CODE-15%")
    decs = ("lt30", "30-39", "40-49", "50-59", "60-69", "70-79", "ge80")
    labels = ("< 30", "30s", "40s", "50s", "60s", "70s", "≥ 80")
    srcs = []
    for d, kw, text, where in (
            ("short", dict(marker="o", linestyle="-"), "records < 8 s", "above"),
            ("long", dict(marker="s", linestyle="--", markerfacecolor=fs.SURFACE), "records ≥ 8 s", "below")):
        xs, v, lo, hi = [], [], [], []
        for i, dec in enumerate(decs):
            st = S.dataset(f"prev_code15_decade_{dec}_dur_{d}", "share")
            if st is None:
                continue
            xs.append(i), v.append(st.value), lo.append(st.lo), hi.append(st.hi)
        if not xs:
            continue
        ax.fill_between(xs, lo, hi, color=code.colour, alpha=0.15, linewidth=0)
        ax.plot(xs, v, color=code.colour, markersize=3.6, markeredgecolor=code.colour, markeredgewidth=0.8,
                linewidth=1.0, **kw)
        # direct label at the 50s point: above the upper band, below the lower one
        k = min(3, len(xs) - 1)
        y = hi[k] * 1.25 if where == "above" else lo[k] / 1.3
        ax.text(xs[k], y, text, ha="center", va="bottom" if where == "above" else "top", fontsize=SMALL,
                color=fs.INK)
        srcs.append(_src(f"prev_code15_decade_<decade>_dur_{d}", "share"))
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xticks(range(len(decs)), labels)
    ax.set_xlabel("Age at exam (years), CODE-15%")
    ax.set_ylabel("Chagas-positive records")
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_ / 1.6, hi_ * 1.6)  # room for the direct labels
    fs.grid(ax, "y")
    return srcs


def panel_c(ax) -> list[str]:
    items = [("scorer_short_format_code15_all", "Record < 8 s"),
             ("scorer_age_code15_all", "Age"),
             ("scorer_age_code15_long", "Age, records ≥ 8 s"),
             ("scorer_age_code15_long_normal_ecg", "Age, ≥ 8 s, normal ECG"),
             ("scorer_any_six_code15_all", "Any of the six labels"),
             ("scorer_rbbb_code15_all", "Right bundle branch block"),
             ("scorer_male_code15_all", "Male sex")]
    y = np.arange(len(items))[::-1]
    for yi, (key, _) in zip(y, items):
        st = S.dataset(key, "auroc")
        if st is None:
            continue
        fs.pointrange(ax, [st.value], [yi], [st.lo], [st.hi], orientation="h", color=fs.INK, marker="o",
                      markersize=4.0, markeredgecolor=fs.SURFACE)
    fs.reference_line(ax, 0.5, orientation="v")
    ax.text(0.5, 0.985, " chance", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=SMALL,
            color=fs.INK_2)
    ax.set_yticks(y, [lab for _, lab in items])
    ax.set_xlim(0.45, 0.72)
    ax.set_xticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_xlabel("AUROC of the covariate alone, CODE-15%")
    fs.grid(ax, "x")
    return [_src(k, "auroc") for k, _ in items]


def panel_d(ax) -> list[str]:
    cls = ("1", "2-3", "4-6", "ge7")
    lab = ("1", "2–3", "4–6", "≥ 7")
    srcs = []
    for key, kw in (("prev_patients_code15_exams", dict(color=fs.INK, marker="o", linestyle="-",
                                                         label="Patients with ≥ 1 positive exam")),
                    ("selfreport_rate_code15_exams", dict(color=fs.INK_2, marker="s", linestyle="--",
                                                          markerfacecolor=fs.SURFACE,
                                                          label="Exams self-reported positive"))):
        xs, v, lo, hi = [], [], [], []
        for i, c in enumerate(cls):
            st = S.dataset(f"{key}_{c}", "share")
            if st is None:
                continue
            xs.append(i), v.append(st.value), lo.append(st.lo), hi.append(st.hi)
        if xs:
            face = kw.get("markerfacecolor", kw["color"])
            fs.pointrange(ax, xs, v, lo, hi, color=kw["color"], marker=kw["marker"], markersize=4.0,
                          markerfacecolor=face, markeredgecolor=kw["color"], markeredgewidth=0.8)
            ax.plot(xs, v, color=kw["color"], linestyle=kw["linestyle"], linewidth=0.9, marker=kw["marker"],
                    markersize=4.0, markerfacecolor=face, markeredgecolor=kw["color"], markeredgewidth=0.8,
                    label=kw["label"])
        srcs.append(_src(f"{key}_<class>", "share"))
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xticks(range(len(cls)), lab)
    ax.set_xlabel("Exams per CODE-15% patient")
    ax.set_ylabel("Share positive")
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ * 2.2)  # room for the legend
    fs.grid(ax, "y")
    ax.legend(loc="upper left", handlelength=2.2, borderaxespad=0.1)
    return srcs


def panel_e(ax) -> list[str]:
    """Label composition by group: horizontal bars so that the labels are spelled out (figure review CON-2)."""
    feats = ("RBBB", "LBBB", "1dAVb", "AF", "any_six", "normal_ecg")
    flab = ("Right bundle\nbranch block", "Left bundle\nbranch block", "First-degree\nAV block",
            "Atrial\nfibrillation", "Any of the\nsix labels", "Normal ECG")
    code, sami, ptb = (fs.cohort_style(c) for c in ("CODE-15%", "SaMi-Trop", "PTB-XL"))
    groups = (("code15_pos", "CODE-15% positive", code, None, None),
              ("code15_neg", "CODE-15% negative", code, "////", fs.SURFACE),
              ("ptbxl", "PTB-XL (negative)", ptb, ptb.hatch, None),  # fixed hatch: PTB-XL vs SaMi-Trop in greyscale
              ("samitrop", "SaMi-Trop (positive)", sami, None, None))
    h = 0.19
    ys = np.arange(len(feats))[::-1].astype(float)
    srcs = []
    for gi, (g, glabel, st, hatch, face) in enumerate(groups):
        first = True
        for y, f in zip(ys, feats):
            stat = S.dataset(f"comp_{f}_{g}", "share")
            if stat is None:
                continue
            _bar(ax, y + (1.5 - gi) * h, stat, style=st, hatch=hatch, face=face, width=h * 0.92,
                 label=glabel if first else None, horizontal=True)
            first = False
        srcs.append(_src(f"comp_<label>_{g}", "share"))
    ax.set_yticks(ys, flab)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, len(feats) - 0.45)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("Share of records")
    fs.grid(ax, "x")
    ax.legend(loc="upper right", ncols=1, handlelength=1.4, borderaxespad=0.1)
    ax.set_xlim(0, 0.5)
    return srcs


def panel_f(ax) -> list[str]:
    code = fs.cohort_style("CODE-15%")
    pairs = (("rbbb", "Right bundle\nbranch block"), ("no_rbbb", "No right bundle\nbranch block"),
             ("abnormal_ecg", "Abnormal ECG"), ("normal_ecg", "Normal ECG"))
    srcs = []
    ys = np.arange(len(pairs))[::-1]
    for y, (k, lab) in zip(ys, pairs):
        for dj, (d, filled) in enumerate((("all", True), ("long", False))):
            st = S.dataset(f"prev_code15_{k}_{d}", "share")
            if st is not None:
                _dot(ax, y + (0.5 - dj) * 0.3, code, st, filled=filled, size=4.9 if filled else 4.4)
            srcs.append(_src(f"prev_code15_{k}_{d}", "share"))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], label="All records", **code.marker_kw(4.9)),
                       Line2D([], [], label="Records ≥ 8 s", **code.marker_kw(4.4, filled=False))],
              loc="upper left", handletextpad=0.3, borderaxespad=0.1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(PCT)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(ys, [p[1] for p in pairs])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(pairs) - 0.4)
    ax.set_xlabel("Chagas-positive records,\nCODE-15% (log scale)")
    fs.grid(ax, "x")
    return srcs


def build(out_dir: Path) -> list[Path]:
    fig = fs.new_figure("double", HEIGHT_CM)[0]
    fig.clf()
    rows = fig.subfigures(3, 1, height_ratios=[5.2, 5.6, 6.2])
    axes = []
    for row, ratios in zip(rows, ([0.47, 0.53], [0.55, 0.45], [0.58, 0.42])):
        axes += [sf.subplots() for sf in row.subfigures(1, 2, width_ratios=ratios)]
    sources = []
    for ax, fn, lab in zip(axes, (panel_a, panel_b, panel_c, panel_d, panel_e, panel_f), "abcdef"):
        sources += fn(ax)
        fs.panel_label(ax, lab, x=0.0)
    paths = fs.savefig(fig, NAME, out_dir)
    caption = (
        "What the Chagas label travels with in the training corpora (any-positive labels). (a) Prevalence by "
        "source and record length, log scale (SaMi-Trop all positive by serology, PTB-XL all negative by "
        "assumption). (b) CODE-15% prevalence by age decade, records shorter and longer than 8 s. (c) Area under "
        "the receiver operating characteristic curve of one covariate used as the score on CODE-15% records. "
        "(d) Share positive by exams per CODE-15% patient, per patient and per exam. (e) Conduction-label "
        "composition; hatched open bars: CODE-15% negatives. (f) CODE-15% prevalence with and without right bundle "
        "branch block and by electrocardiogram (ECG) category, log scale. Open markers: records of 8 s or longer. "
        f"Whiskers and bands: {fs.INTERVALS['patient_bootstrap'].split(' (')[0]}."
        )
    notes = (
        "CODE-15% and SaMi-Trop are recorded at 400 Hz, PTB-XL at 500 Hz for 10 s, so in (a) source, sampling rate "
        "and the 10 s format are perfect indicators of the label; inside CODE-15% the zero-padded short format "
        "is far more often positive than the 10.2 s format, at every age (b). In (c) record length alone ranks "
        "records better than age or any of the six text-mined conduction labels. (d): follow-up intensity is "
        "entangled with the label. Intervals: 1000x bootstrap over patients, one registry row per statistic.")
    paths.append(fs.write_caption(NAME, caption, sources=sources + [
        "scripts/experiments/label_bias.py stage confounding -> results/experiments/s9_biases/confounding.json",
        "D-035 (record-length shortcut); acquisition parameters are label-informative (02_DATA section 10.1)"],
        out_dir=out_dir, notes=notes))
    return paths
