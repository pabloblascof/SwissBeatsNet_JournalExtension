"""Figure ``generalisation_supp`` (supplement) and the panel functions of the main figure ``fig_lodo``:
generalisation across corpora (leave one corpus out) and within them (overfitting, variance).

Panel functions:

* :func:`panel_loco` -- each held-out corpus's target frames, in-domain (open) against held out (filled), for the
  MIMIC-IV-ECG-only encoder (the clean reading) and the registered model (main (a)).
* :func:`panel_flags` -- PTB-XL records flagged at the threshold that flags 5% of CODE-15%, by phenotype, PTB-XL in
  the training data (in-domain) or held out (main (b)).
* :func:`panel_variance` -- within-corpus variance of the registered model beside the shift from holding the frame's
  corpus out (supp (a)).
* :func:`panel_curve` -- learning curves at a fixed number of optimisation steps (supp (b), (c)).
* :func:`panel_controls` -- training length and label permutation, minus the registered model (supp (d)).

Numbers: registry rows of tasks S9.lodo and S9.overfit (D-097) through ``scripts/paper/generalisation.py``; levels
are means of 15 runs (5 reporting folds x 3 head seeds), intervals are t intervals over the five fold means
(levels) or fold-clustered paired intervals (differences).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from scripts.experiments import s9_generalisation as G
from scripts.paper import figstyle as fs
from scripts.paper import generalisation as GEN
from src.eval import registry as R

NAME = "generalisation_supp"
PCT = FuncFormatter(lambda v, _: f"{100 * v:g}%")
#: encoder tag -> figstyle model key
ENC = {"M": "arm_m", "E1": "e1"}
LOCO_FRAMES = (("code", "L2_code_hard", "tpr_at_5", "REDS-II\nanalogue"),
               ("code", "L2_P2n_code_near_normal", "tpr_at_5", "ELSA-Brasil\nanalogue"),
               ("code", "cohort_code15", "auroc", "CODE-15%"),
               ("sami", "L2_sami_hard", "tpr_at_5", "SaMi-Trop 3\nanalogue"))
FRACTIONS = ((0.01, "lc0p01_E1"), (0.03, "lc0p03_E1"), (0.1, "lc0p1_E1"), (0.3, "lc0p3_E1"), (1.0, "in_E1"))
SOURCES = [
    "results/registry.jsonl, tasks S9.lodo and S9.overfit (D-097): head runs own_outer_<family>_<encoder>_f<k>_"
    "s<h> and their S4C / S1.9 / S4C.diag backfill rows; S9.lodo:ptbxl_flag_rate.<stratum>; "
    "S9.overfit:insample.<frame>; S9.overfit:var.<frame>.<metric>.<component>",
    "scripts/experiments/s9_generalisation.py; scripts/paper/generalisation.py",
]


def level_ci(d: GEN.Data, fam: str, es: str, metric: str, kind: str = "head"
             ) -> Optional[tuple[float, float, float]]:
    t = d.table(fam, es, metric, kind)
    if len(t) != 15:
        return None
    c = G.clustered(t)  # t interval over the five fold means of the level itself
    return (c["mean"], c["ci95"][0], c["ci95"][1]) if c and c.get("ci95") else None


def _pt(ax, x, v, st: fs.Style, filled: bool, size: float = 4.4) -> None:
    ax.errorbar([x], [v[0]], yerr=[[v[0] - v[1]], [v[2] - v[0]]], ecolor=st.colour, elinewidth=0.8, capsize=1.4,
                zorder=3, **st.marker_kw(size, filled=filled))


#: The leave-one-corpus-out frames split by metric (figure review LODO-2: TPR@5% and AUROC never share an axis):
#: the three hidden-cohort analogues (TPR@5%) and CODE-15% itself (AUROC).
LOCO_TPR = tuple(f for f in LOCO_FRAMES if f[2] == "tpr_at_5")
LOCO_AUROC = tuple(f for f in LOCO_FRAMES if f[2] == "auroc")


def _bracket(ax, lo_: float, hi_: float, y: float, text: str) -> None:
    ax.plot([lo_, hi_], [y, y], color=fs.INK_2, linewidth=0.7, clip_on=False)
    ax.text((lo_ + hi_) / 2, y, text, ha="center", va="bottom", fontsize=fs.FONT_SIZES["small"], color=fs.INK_2,
            transform=ax.transData, linespacing=1.1)


def panel_loco(ax, d: GEN.Data, frames=LOCO_TPR) -> dict[tuple[str, str, str], tuple]:
    """In-domain (open) against held out (filled) for each frame of ``frames`` (all one metric); returns the drawn
    levels ``{(encoder, frame, setting): (mean, lo, hi)}``."""
    metrics = {f[2] for f in frames}
    if len(metrics) != 1:
        raise ValueError(f"one metric per axis (figure review LODO-2), got {sorted(metrics)}")
    x0 = np.arange(len(frames))
    drawn = {}
    for j, enc in enumerate(("M", "E1")):
        st = fs.model_style(ENC[enc])
        for i, (held, es, metric, _) in enumerate(frames):
            a = level_ci(d, f"in_{enc}", es, metric)
            b = level_ci(d, f"lodo_{held}_{enc}", es, metric)
            xa, xb = x0[i] - 0.32 + 0.36 * j, x0[i] - 0.16 + 0.36 * j
            if a and b:
                ax.plot([xa, xb], [a[0], b[0]], color=st.colour, linewidth=0.9, linestyle=st.linestyle, zorder=2)
            if a:
                _pt(ax, xa, a, st, filled=False)
                drawn[(enc, es, "in")] = a
            if b:
                _pt(ax, xb, b, st, filled=True)
                drawn[(enc, es, "out")] = b
    ax.set_xticks(x0, [f[3] for f in frames])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(frames) - 0.45)
    # brackets over the frames that share a held-out corpus
    groups: list[tuple[str, int, int]] = []
    for i, f in enumerate(frames):
        if groups and groups[-1][0] == f[0]:
            groups[-1] = (f[0], groups[-1][1], i)
        else:
            groups.append((f[0], i, i))
    names = {"code": "CODE-15%", "sami": "SaMi-Trop"}
    metric = metrics.pop()
    if metric == "tpr_at_5":
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("TPR@5%")
        y_br = 1.04
    else:
        ax.set_ylim(0.5, 1.03)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
        ax.set_ylabel("AUROC")
        y_br = 0.97
    for held, i0, i1 in groups:
        sep = " " if i1 > i0 else "\n"
        _bracket(ax, i0 - 0.42, i1 + 0.42, y_br, f"{names[held]}{sep}held out")
    fs.grid(ax, "y")
    return drawn


def panel_flags(ax, d: GEN.Data) -> dict[tuple[str, str, str], tuple]:
    """PTB-XL records flagged by phenotype; returns ``{(encoder, stratum, setting): (mean, lo, hi)}``."""
    flags: dict[tuple[str, str, str], tuple] = {}
    strata = (("near_normal", "near-normal"), ("abnormal", "any of the\nsix labels"),
              ("rbbb", "right bundle\nbranch block"))
    x0 = np.arange(len(strata))
    for j, (enc, setting) in enumerate((("M", "in"), ("M", "out"), ("E1", "in"), ("E1", "out"))):
        fam = f"in_{enc}" if setting == "in" else f"lodo_ptbxl_{enc}"
        st = fs.model_style(ENC[enc])
        for i, (stratum, _) in enumerate(strata):
            v = level_ci(d, fam, stratum, "share", "flags")
            if v is None:
                continue
            x = x0[i] - 0.3 + 0.2 * j
            if setting == "out":
                ax.bar([x], [v[0]], width=0.18, **st.fill_kw(label=None))
            else:
                ax.bar([x], [v[0]], width=0.18, facecolor=fs.SURFACE, edgecolor=st.colour, linewidth=0.9)
            ax.errorbar([x], [v[0]], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=fs.INK,
                        elinewidth=0.6, capsize=1.0)
            flags[(enc, stratum, setting)] = v
            if stratum == "rbbb" and setting == "out":
                ax.text(x, v[2] + 0.008, f"{100 * v[0]:.0f}%" if v[0] >= 0.1 else f"{100 * v[0]:.1f}%",
                        ha="center", va="bottom", fontsize=fs.FONT_SIZES["small"], color=fs.INK)
    fs.reference_line(ax, 0.05, color=fs.INK_2, linewidth=0.7)
    ax.text(-0.45, 0.055, "5%, as in\nCODE-15%", fontsize=fs.FONT_SIZES["small"], color=fs.INK_2, ha="left",
            va="bottom", linespacing=1.1)
    ax.set_xticks(x0, [s[1] for s in strata])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("PTB-XL records flagged")
    fs.grid(ax, "y")
    return flags


def lodo_handles() -> list:
    ink = fs.Style("ink", "", fs.INK_2, "o", "-", "")
    hs = [Line2D([], [], color=fs.model_style(ENC[e]).colour, linestyle=fs.model_style(ENC[e]).linestyle,
                 linewidth=0.9, label=fs.model_style(ENC[e]).label,
                 **{k: v for k, v in fs.model_style(ENC[e]).marker_kw(4.4).items() if k not in ("linestyle",
                                                                                                 "color")})
          for e in ("M", "E1")]
    hs += [Line2D([], [], label="trained on all three corpora", **ink.marker_kw(4.4, filled=False)),
           Line2D([], [], label="corpus held out", **ink.marker_kw(4.4))]
    return hs


#: Variance components (not models): ink greys with shapes no model or baseline owns (figure review X7).
VAR_MARKS = (("between_fold_sd", "between folds (SD)", dict(marker="s", color=fs.INK)),
             ("within_fold_seed_sd", "between head seeds (SD)", dict(marker="h", color=fs.INK_2,
                                                                     markerfacecolor=fs.SURFACE)),
             ("bootstrap_se", "record bootstrap (SE)", dict(marker="x", color=fs.MUTED)))


def panel_variance(ax, d: GEN.Data) -> None:
    frames = (("L2_code_hard", "tpr_at_5", "code", "REDS-II analogue"),
              ("L2_P2n_code_near_normal", "tpr_at_5", "code", "ELSA-Brasil analogue"),
              ("L2_sami_hard", "tpr_at_5", "sami", "SaMi-Trop 3 analogue"),
              ("cohort_code15", "auroc", "code", "CODE-15% (AUROC)"))
    y0 = np.arange(len(frames))[::-1].astype(float)
    for j, (comp, lab, kw) in enumerate(VAR_MARKS):
        xs = []
        for es, metric, _, _ in frames:
            r = d.component("in_E1", es, metric, comp)
            xs.append(np.nan if r is None else float(r["value"]))
        ax.plot(xs, y0 + 0.24 - 0.12 * j, linestyle="none", markersize=4.2, markeredgewidth=0.8, label=lab, **kw)
    for j, enc in enumerate(("M", "E1")):
        st = fs.model_style(ENC[enc])
        xs = []
        for es, metric, held, _ in frames:
            c = d.paired((f"lodo_{held}_{enc}", es, metric), (f"in_{enc}", es, metric))
            xs.append(np.nan if not c else abs(c["mean"]))
        name = st.label if any(c.isupper() for c in st.label.split(" ")[0][1:]) else st.label.lower()
        ax.plot(xs, y0 - 0.14 - 0.12 * j, label=f"|difference|, corpus held out ({name})",
                **st.marker_kw(4.4, filled=False))
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(fs.plain_log_formatter())  # no 10^k exponents below 8 pt (figure review X4)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y0, [f[3] for f in frames])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(frames) - 0.4)
    ax.set_xlabel("SD, SE or |difference| (log scale)")
    fs.grid(ax, axis="x")


def panel_curve(ax, d: GEN.Data, es: str, metric: str, ylabel: str) -> None:
    st = fs.model_style("e1")
    for kind, ls, lab, filled in (("head", "-", "reporting fold", True), ("insample", "--", "in-sample", False)):
        xs, ys, lo, hi = [], [], [], []
        for f, fam in FRACTIONS:
            v = level_ci(d, fam, es, metric, kind)
            if v is None:
                continue
            xs.append(f)
            ys.append(v[0])
            lo.append(v[1])
            hi.append(v[2])
        if xs:
            ax.plot(xs, ys, linestyle=ls, color=st.colour, linewidth=1.0, label=lab,
                    **{k: v for k, v in st.marker_kw(3.6, filled=filled).items() if k not in ("linestyle", "color")})
            ax.fill_between(xs, lo, hi, color=st.colour, alpha=0.15, linewidth=0)
    ax.set_xscale("log")
    ax.set_xticks([f for f, _ in FRACTIONS], ["1%", "3%", "10%", "30%", "100%"])
    ax.minorticks_off()
    ax.set_xlabel("Training patients (fixed steps)")
    ax.set_ylabel(ylabel)
    fs.grid(ax)


CONTROL_FRAMES = (("T3_test_composite", "tpr_at_5", "test-aligned composite, TPR@5%", dict(marker="h", color=fs.INK)),
                  ("cohort_code15", "auroc", "within CODE-15%, AUROC", dict(marker="s", color=fs.INK_2,
                                                                         markerfacecolor=fs.SURFACE)),
                  ("L2_sami_hard", "tpr_at_5", "SaMi-Trop 3 analogue, TPR@5%", dict(marker="x", color=fs.MUTED)))


def panel_controls(ax, d: GEN.Data) -> None:
    rows = (("ep3_E1", "3 epochs"), ("ep10_E1", "10 epochs"), ("permwithin_E1", "labels permuted\nwithin CODE-15%"),
            ("permall_E1", "labels permuted\nacross all"))
    y0 = np.arange(len(rows))[::-1]
    for j, (es, metric, lab, kw) in enumerate(CONTROL_FRAMES):
        for i, (fam, _) in enumerate(rows):
            c = d.paired((fam, es, metric), ("in_E1", es, metric))
            if not c or not c.get("ci95"):
                continue
            y = y0[i] + 0.22 - 0.22 * j
            ax.errorbar([c["mean"]], [y], xerr=[[c["mean"] - c["ci95"][0]], [c["ci95"][1] - c["mean"]]],
                        linestyle="none", markersize=4.0, markeredgewidth=0.8, elinewidth=0.8, capsize=1.2,
                        ecolor=kw["color"], label=lab if i == 0 else None, **kw)
    ax.axvline(0, color=fs.INK_2, linewidth=0.6)
    ax.set_yticks(y0, [r[1] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Difference from the registered model")
    fs.grid(ax, axis="x")


def build(out_dir: Path) -> list[Path]:
    d = GEN.data_of(list(R.read()))
    fig = fs.new_figure("double", 18.0)[0]
    fig.clf()
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[1.0, 1.05, 0.95], hspace=0.03)
    ax_a = top.subplots(1, 1)
    ax_b, ax_c = mid.subplots(1, 2)
    ax_d = bot.subplots(1, 1)
    panel_variance(ax_a, d)
    top.legend(*ax_a.get_legend_handles_labels(), loc="outside right center", ncol=1)
    panel_curve(ax_b, d, "T3_test_composite", "tpr_at_5", "Test-aligned composite TPR@5%")
    ax_b.legend(loc="upper left")
    panel_curve(ax_c, d, "cohort_code15", "auroc", "Within CODE-15% AUROC")
    ax_c.legend(loc="lower right")
    panel_controls(ax_d, d)
    bot.legend(*ax_d.get_legend_handles_labels(), loc="outside right center", ncol=1)
    for ax, lab in zip((ax_a, ax_b, ax_d), "abd"):
        fs.panel_label(ax, lab, x=0.0)
    fs.panel_label_left(ax_c, "c")  # at its tick labels' edge, level with (b) (figure review X8)
    paths = fs.savefig(fig, NAME, out_dir)
    caption = (
        "Within-corpus variance and overfitting of the registered model. (a) Standard deviation of the five "
        "reporting-fold means, standard deviation between head seeds within a fold, and the mean record-bootstrap "
        "standard error of one run, beside the absolute shift from holding the frame's corpus out. (b), (c) Learning "
        "curves at a fixed number of optimisation steps (epochs = 1/fraction): reporting fold (solid) and in-sample "
        "on a training subsample matched to the reporting fold (dashed; the in-sample composite is undefined for "
        "some runs below 10% of the training patients and is not drawn there); bands: "
        f"{fs.INTERVALS['fold_t']}. (d) Longer training and label permutation, reporting fold, minus the registered "
        f"model; whiskers: {fs.INTERVALS['fold_t']} of differences paired by fold and head seed. TPR@5%: true-"
        "positive rate among the 5% highest-scored records; AUROC: area under the receiver operating characteristic "
        "curve.")
    paths.append(fs.write_caption(NAME, caption, sources=SOURCES, out_dir=out_dir))
    return paths
