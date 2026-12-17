"""Figure ``subgroups_supp`` (supplement): which positives the registered model, the CinC encoder (CinC entry
2813's encoder, heads refitted on the reporting folds) and in-domain pretraining find, by subgroup, and how much of the score is age.

(a) Format-matched AUROC by subgroup of positives (CODE-15% and SaMi-Trop), each positive against the
    never-positive CODE-15% negatives of its own outer fold and record-length class.
(b) Sensitivity at 95% format-matched specificity, same subgroups.
(c) Age bands: against all negatives vs against negatives of the same age band (registered model).
(d) Age content of the score: raw, age/sex-residualised, and age alone.

The panel functions are shared with the main figure ``fig_phenotype`` (its panel (a) is the sensitivity forest on
:data:`KEY_STRATA`, its panel (c) is :func:`top_negatives`).

Numbers: registry rows of task S9.biases (``scripts/experiments/label_bias.py`` stage ``models``), model rows
pooled over the five outer folds, mean over three head seeds with the mean per-seed 95% patient-cluster
bootstrap interval.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from scripts.paper import figstyle as fs
from scripts.paper.figs import _s9_biases as S

NAME = "subgroups_supp"
FAMILIES = ("e1", "anchor", "arm_c")
PCT = FuncFormatter(lambda v, _: f"{100 * v:g}%")

STRATA = (
    ("CODE-15%", None),
    ("code15_all", "all positives"),
    ("code15_short", "< 8 s records"),
    ("code15_long", "\u2265 8 s records"),
    ("code15_age_lt40", "age < 40"),
    ("code15_age_40to60", "age 40\u201360"),
    ("code15_age_gt60", "age > 60"),
    ("code15_sex_F", "female"),
    ("code15_sex_M", "male"),
    ("code15_normal_ecg", "normal ECG"),
    ("code15_abnormal_ecg", "abnormal ECG"),
    ("code15_none_of_six", "none of the six labels"),
    ("code15_any_of_six", "any of the six labels"),
    ("code15_RBBB", "right bundle branch block"),
    ("code15_LBBB", "left bundle branch block"),
    ("code15_1dAVb", "first-degree AV block"),
    ("code15_AF", "atrial fibrillation"),
    ("code15_SB", "sinus bradycardia"),
    ("code15_ST", "sinus tachycardia"),
    ("code15_consistent_pos", "always self-reported positive"),
    ("code15_conflict_pos", "conflicting, positive exam"),
    ("code15_conflict_neg_hidden", "conflicting, negative exam"),
    ("SaMi-Trop", None),
    ("samitrop_all", "all positives"),
    ("samitrop_short", "< 8 s records"),
    ("samitrop_long", "\u2265 8 s records"),
    ("samitrop_normal_ecg", "normal ECG"),
    ("samitrop_abnormal_ecg", "abnormal ECG"),
)
#: The strata of the main figure's panel (a) (fig_phenotype), in display order.
KEY_STRATA = (
    ("CODE-15%", None),
    ("code15_all", "all positives"),
    ("code15_normal_ecg", "normal ECG"),
    ("code15_none_of_six", "none of the six labels"),
    ("code15_any_of_six", "any of the six labels"),
    ("code15_RBBB", "right bundle branch block"),
    ("code15_LBBB", "left bundle branch block"),
    ("code15_AF", "atrial fibrillation"),
    ("code15_age_lt40", "age < 40"),
    ("code15_age_gt60", "age > 60"),
    ("SaMi-Trop", None),
    ("samitrop_all", "all positives"),
    ("samitrop_normal_ecg", "normal ECG"),
)


def forest(ax, prefix: str, metric: str, strata=STRATA, *, show_labels: bool = True, xlabel: str = "",
           ref=None, markersize: float = 3.0, dodge: float = 0.3, counts: bool = True) -> list[str]:
    """Point-range forest of a per-stratum statistic for the three model families (rows = ``strata``)."""
    n = len(strata)
    ypos = np.arange(n)[::-1].astype(float)
    labels = []
    offsets = {"e1": dodge, "anchor": 0.0, "arm_c": -dodge}
    for yi, (key, label) in zip(ypos, strata):
        if label is None:
            labels.append(key)
            continue
        npos = ""
        for fam in FAMILIES:
            st = S.pooled(f"{prefix}_{key}", metric, fam)
            if st is None:
                continue
            style = fs.model_style(fam)
            ax.errorbar([st.value], [yi + offsets[fam]], xerr=[[st.value - st.lo], [st.hi - st.value]],
                        ecolor=style.colour, elinewidth=0.7, capsize=0, zorder=3,
                        **{k: v for k, v in style.marker_kw(markersize).items()})
            if not npos and counts:
                rs = S.rows(f"{prefix}_{key}", metric, S.MODEL_IDS[fam], S.POOLED)
                npos = f" ({int(rs[0]['n_total']):,})" if rs and rs[0].get("n_total") else ""
        labels.append(f"{label}{npos}")
    ax.set_yticks(ypos)
    if show_labels:
        ax.set_yticklabels(labels)
        for t, (key, label) in zip(ax.get_yticklabels(), strata):
            if label is None:
                t.set_fontweight("bold")
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.tick_params(axis="y", length=0)
    for yi, (key, label) in zip(ypos, strata):
        if label is None and yi < n - 1:
            ax.axhline(yi + 0.5, color=fs.GRID, linewidth=0.6, zorder=0)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(xlabel)
    if ref is not None:
        fs.reference_line(ax, ref, orientation="v")
    fs.grid(ax, "x")
    return [f"S9.biases:{prefix}_<stratum> / {metric} (models {', '.join(S.MODEL_IDS.values())}; split outer_pooled; "
            "seeds 0..2)"]


def model_handles(size: float = 4.0) -> list:
    """Legend of the three families; internal panels, so the anchor is "CinC encoder" (figstyle INTERNAL_LABELS)."""
    return [Line2D([], [], label=fs.internal_style(f).label, **fs.model_style(f).marker_kw(size)) for f in FAMILIES]


def age_bands(ax) -> list[str]:
    bands = (("lt40", "< 40"), ("40to60", "40\u201360"), ("gt60", "> 60"))
    st_e1 = fs.model_style("e1")
    for prefix, kw in (("auroc_fm_code15_age", dict(marker="o", linestyle="-", label="against all negatives")),
                       ("auroc_within_code15_age", dict(marker="s", linestyle="--", markerfacecolor=fs.SURFACE,
                                                        label="against same-age negatives"))):
        xs, v, lo, hi = [], [], [], []
        for i, (b, _) in enumerate(bands):
            st = S.pooled(f"{prefix}_{b}", "mean", "e1")
            if st is None:
                continue
            xs.append(i), v.append(st.value), lo.append(st.lo), hi.append(st.hi)
        ax.errorbar(xs, v, yerr=[np.subtract(v, lo), np.subtract(hi, v)], color=st_e1.colour, capsize=1.5,
                    elinewidth=0.7, markersize=4.0, markeredgecolor=st_e1.colour, **kw)
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels([b[1] for b in bands])
    ax.set_xlim(-0.3, len(bands) - 0.7)
    ax.set_xlabel("Age band of the CODE-15% positives (years)")
    ax.set_ylabel("Format-matched AUROC,\nregistered model")
    fs.grid(ax, "y")
    ax.legend(loc="lower right")
    return ["S9.biases:auroc_fm_code15_age_<band> / mean and auroc_within_code15_age_<band> / mean "
            "(model own_mc_mse_per_lead_b1_f0to4_s0)"]


def age_content(ax) -> list[str]:
    groups = (("code15_all", "all CODE-15%\npositives", "auroc_fm_code15_all", "auroc_resid_code15_all",
               "ageonly_auroc_fm_code15_all"),
              ("nn", "normal ECG,\nwithin stratum", "auroc_within_code15_normal_ecg",
               "auroc_resid_code15_normal_ecg_within", "ageonly_auroc_fm_code15_normal_ecg_within"))
    w = 0.2
    srcs = []
    for gi, (_, glabel, raw, res, age) in enumerate(groups):
        for fi, fam in enumerate(("e1", "anchor")):
            style = fs.internal_style(fam)
            for k, (key, kind) in enumerate(((raw, "raw"), (res, "residualised"))):
                st = S.pooled(key, "mean", fam)
                if st is None:
                    continue
                x = gi + (fi * 2 + k - 1.5) * w
                if kind == "raw":
                    kw = style.fill_kw(label=f"{style.label}, raw score" if gi == 0 else None)
                else:
                    kw = dict(facecolor=fs.SURFACE, edgecolor=style.colour, hatch="....", linewidth=0.8,
                              label=f"{style.label}, age and sex removed" if gi == 0 else None)
                ax.bar(x, st.value - 0.5, bottom=0.5, width=w * 0.9, **kw)
                ax.errorbar([x], [st.value], yerr=[[st.value - st.lo], [st.hi - st.value]], color=fs.INK,
                            linewidth=0.6, capsize=1.0)
        st = S.dataset(age, "mean")
        if st is not None:
            ax.plot([gi - 0.44, gi + 0.44], [st.value] * 2, color=fs.INK, linestyle=":", linewidth=1.0,
                    label="age alone" if gi == 0 else None)
        srcs += [f"S9.biases:{raw} / mean", f"S9.biases:{res} / mean", f"S9.biases:{age} / mean (dataset)"]
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0.5, 0.95)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax.set_ylabel("Format-matched AUROC")
    fs.grid(ax, "y")
    return srcs


TOP_FEATURES = (("RBBB", "right bundle\nbranch block"), ("any_six", "any of the\nsix labels"),
                ("normal_ecg", "normal ECG"), ("age_gt60", "age > 60"), ("male", "male"))


def _inline(label: str) -> str:
    """A display label inside a phrase: lower-case first letter unless it is an acronym ("CinC")."""
    first = label.split(" ")[0]
    return label if any(c.isupper() for c in first[1:]) else label[:1].lower() + label[1:]


#: Legend title of :func:`top_negatives` (the statistic: never-positive CODE-15% negatives scored above the 95th
#: percentile of the never-positive negatives of their own fold and record-length class; label_bias.py stage models).
TOP_NEGATIVES_TITLE = "Never-positive\nCODE-15% negatives"


def top_negatives(ax) -> list[str]:
    """Composition of the never-positive CODE-15% negatives scored above the 95th percentile of their fold and
    record-length class (< 8 s or >= 8 s), against all such negatives."""
    w = 0.19
    srcs = []
    for fi, (f, _) in enumerate(TOP_FEATURES):
        st = S.dataset(f"allneg_{f}", "share")
        if st is not None:
            ax.bar(fi - 1.5 * w, st.value, width=w * 0.92, facecolor=fs.GRID, edgecolor=fs.INK_2, linewidth=0.5,
                   label="All" if fi == 0 else None)
        for mi, fam in enumerate(FAMILIES):
            st = S.pooled(f"topneg_{f}", "share", fam)
            if st is None:
                continue
            style = fs.internal_style(fam)
            x = fi + (mi - 0.5) * w
            ax.bar(x, st.value, width=w * 0.92,
                   **style.fill_kw(label=f"Above 95th percentile,\n{_inline(style.label)}" if fi == 0 else None))
            ax.errorbar([x], [st.value], yerr=[[st.value - st.lo], [st.hi - st.value]], color=fs.INK,
                        linewidth=0.6, capsize=0.8)
    srcs += ["S9.biases:allneg_<feature> / share (dataset)", "S9.biases:topneg_<feature> / share (model rows)",
             "S9.biases:allneg_age / mean", "S9.biases:topneg_age / mean"]
    ax.set_xticks(range(len(TOP_FEATURES)))
    ax.set_xticklabels([f[1] for f in TOP_FEATURES])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Share of negatives")
    fs.grid(ax, "y")
    return srcs


def top_negative_ages() -> str:
    """'all negatives 52.9 y; top 5%: <model> 69.0 y, ...' from the registered rows (caption notes)."""
    parts = []
    a = S.dataset("allneg_age", "mean")
    if a is not None:
        parts.append(f"all negatives {a.value:.1f} y")
    for fam in FAMILIES:
        st = S.pooled("topneg_age", "mean", fam)
        if st is not None:
            parts.append(f"above the 95th percentile, {fs.internal_style(fam).label} {st.value:.1f} y")
    return "; ".join(parts)


def build(out_dir: Path) -> list[Path]:
    fig = fs.new_figure("double", 21.0)[0]
    fig.clf()
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.1, 1.2], hspace=0.02)
    ax_a, ax_b = top.subplots(1, 2, sharey=True, gridspec_kw=dict(width_ratios=[1.0, 0.8]))
    ax_c, ax_d = bottom.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.0, 1.1]))
    sources = forest(ax_a, "auroc_fm", "mean", xlabel="Format-matched AUROC", ref=0.5)
    ax_a.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    sources += forest(ax_b, "sens95_fm", "share", show_labels=False,
                      xlabel="Sensitivity at 95%\nformat-matched specificity")
    ax_b.set_xticks([0, 0.5, 1.0], ["0.00", "0.50", "1.00"])
    top.legend(handles=model_handles(), loc="outside upper center", ncol=3, columnspacing=1.6)
    sources += age_bands(ax_c) + age_content(ax_d)
    bottom.legend(*ax_d.get_legend_handles_labels(), loc="outside lower center", ncol=2, columnspacing=1.6,
                  handlelength=1.4)
    fs.panel_label(ax_a, "a", x=0.0)
    fs.panel_label(ax_b, "b")
    fs.panel_label(ax_c, "c", x=0.0)
    fs.panel_label_left(ax_d, "d")
    paths = fs.savefig(fig, NAME, out_dir)
    caption = (
        "Detection by subgroup of positives for the registered model, the CinC encoder and in-domain "
        "pretraining, on the five reporting folds. Every positive is compared with the never-positive CODE-15% "
        "negatives of its own outer fold and record-length class (< 8 s or \u2265 8 s), so all subgroups face one "
        "negative population. Points: mean over three head seeds of rows pooled over folds; whiskers: "
        f"{fs.INTERVALS['patient_bootstrap']}; brackets: positive records; conflicting: patients whose exams carry "
        "both self-reported labels. (a) Format-matched area under the "
        "receiver operating characteristic curve (AUROC). (b) Sensitivity at 95% format-matched specificity. "
        "(c) Registered model, CODE-15% positives by age band, against all negatives and against negatives of the "
        "same age band. (d) The score with age and sex regressed out (least squares on the training pool's long "
        "never-positive negatives), and age alone (dotted); bars start at chance (0.5).")
    paths.append(fs.write_caption(NAME, caption, sources=sources + [
        "scripts/experiments/label_bias.py stage models -> results/experiments/s9_biases/models.json; per-record "
        "percentiles data/derived/swissbeatsnet_250hz/analysis/label_bias/"
        "percentiles_<family>_s<seed>.parquet", "R7 section 2.1-2.2, R8 section 1.4 (exploratory antecedents)",
        "D-035, D-092 (registered model), D-064 (fold-0 registered-model pilot encoder)"], out_dir=out_dir))
    return paths
