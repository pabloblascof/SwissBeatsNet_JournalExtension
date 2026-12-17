"""Figure ``lit_phenotype_gradient``: published phenotype- and spectrum-stratified AUROCs of ECG models.

A forest-style dot plot of published AUROCs by stratum, one row per published evaluation (stream S9.lit,
``docs/journal/research/R10_sota_landscape.md`` sections 0, 4 and 6.4):

* Jidling et al. 2023 (PLoS NTD): the only pre-Challenge external validation on REDS-II and ELSA-Brasil,
  all seropositives vs "only consider CCC as positive" (Table 4: the positive class restricted to chronic
  Chagas cardiomyopathy), with the published 95% CIs.
* Ribeiro et al. 2026 (Circulation): prospective primary-care screening; the AI-ECG + three-question model
  over all participants and within ECG-category subgroups (major abnormalities, minor abnormalities, normal
  ECG; each subgroup holds cases and controls; no CIs printed in the text), and the AI-ECG model alone over
  all participants.
* Poterucha et al. 2026 (JACC, PREVUE-VALVE): a non-Chagas spectrum-effect precedent (structural heart
  disease): the hospital-based cohort, the community cohort, and the community abnormal-ECG subgroup, with
  published 95% CIs.

Two constructions are kept apart in the legend: restricting the **positive class** (Jidling: non-CCC
positives no longer count as positive) and selecting a **whole subgroup**, cases and controls, by ECG
category (Ribeiro; PREVUE abnormal-ECG). They are not the same estimand.

Every number is a **published value** (source class ``published``, as in ``_diagram_numbers.py``), read in
the primary source; none is a registry row and none is ours. Rows are not comparable with each other
(different models, reference standards and sampling designs); only the ordering within a row is the point.
Strata are encoded by marker shape and fill in ink (no colour), so the figure is print- and CVD-safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from scripts.paper import figstyle as fs

NAME = "lit_phenotype_gradient"


@dataclass(frozen=True)
class Point:
    stratum: str  # key of STRATA
    value: float
    lo: Optional[float] = None
    hi: Optional[float] = None


@dataclass(frozen=True)
class Row:
    label: str
    group: str  # "chagas" or "other"
    points: tuple[Point, ...]
    source: str  # citation key in paper/refs_candidates.bib


#: stratum -> (legend text, marker, filled?)
STRATA = {
    "all": ("Whole cohort", "o", False),
    "ccc": ("Positive class restricted to chronic\nChagas cardiomyopathy (Jidling)", "o", True),
    "ecg_only": ("ECG model alone, whole cohort (Ribeiro)", "D", False),
    "hospital": ("Hospital-based cohort (PREVUE-VALVE)", "s", True),
    "major": ("Major abnormalities (Ribeiro)\nor abnormal ECG (PREVUE-VALVE)", "^", True),
    "minor": ("Minor abnormalities (Ribeiro)", "v", False),
    "normal": ("Normal ECG (Ribeiro)", "^", False),
}

#: legend groups: (title, stratum keys)
LEGEND_GROUPS = (
    ("Whole cohort, or positive class restricted", ("all", "ccc", "ecg_only", "hospital")),
    ("ECG-category subgroup, cases and controls", ("major", "minor", "normal")),
)

#: vertical dodge (data units) per stratum, so overlapping markers and intervals of one row stay legible;
#: a negative dodge puts the value label below the marker
DODGE = {"all": 0.10, "normal": 0.10, "ccc": -0.10, "major": -0.10, "minor": -0.10, "ecg_only": 0.0,
         "hospital": 0.0}

#: Published values (R10 tags in brackets). Order = top to bottom.
ROWS = (
    Row("Jidling et al. 2023 — REDS-II donors\n(retrospective, serology)", "chagas",
        (Point("all", 0.68, 0.63, 0.71), Point("ccc", 0.82, 0.77, 0.86)), "Jidling2023"),
    Row("Jidling et al. 2023 — ELSA-Brasil\n(retrospective, serology)", "chagas",
        (Point("all", 0.59, 0.56, 0.63), Point("ccc", 0.77, 0.68, 0.85)), "Jidling2023"),
    Row("Ribeiro et al. 2026 — primary care\n(prospective; ECG + 3 questions)", "chagas",
        (Point("minor", 0.706), Point("normal", 0.727), Point("all", 0.776), Point("major", 0.813)),
        "Ribeiro2026Opportunistic"),
    Row("Ribeiro et al. 2026 — primary care\n(prospective; ECG model alone)", "chagas",
        (Point("ecg_only", 0.645),), "Ribeiro2026Opportunistic"),
    Row("Poterucha et al. 2026 — structural heart\ndisease, community (not Chagas)", "other",
        (Point("all", 0.71, 0.66, 0.76), Point("major", 0.79, 0.75, 0.83), Point("hospital", 0.83, 0.82, 0.83)),
        "Poterucha2026PREVUE"),
)

SOURCES = (
    "Jidling2023 — Jidling C et al., PLoS Negl Trop Dis 17(7):e0011118, 2023, doi:10.1371/journal.pntd.0011118; "
    "AUROC 0.68 (0.63–0.71) REDS-II, 0.59 (0.56–0.63) ELSA-Brasil; \"only consider CCC as positive\" 0.82 "
    "(0.77–0.86) and 0.77 (0.68–0.85) (Table 4); read in the full text (PMC10361500) [V]",
    "Ribeiro2026Opportunistic — Ribeiro ALP et al., Circulation 154(10):879–891, 2026, "
    "doi:10.1161/CIRCULATIONAHA.125.078949; AI-ECG-EPI AUROC over all participants 77.6%; by ECG category: "
    "major abnormalities 81.3%, minor abnormalities 70.6%, normal ECG 72.7%; AI-ECG alone 64.5%; weighted for "
    "index-test-dependent sampling; read in the NIH author manuscript PMC13671664 [V]",
    "Poterucha2026PREVUE — Poterucha TJ et al., JACC 88(7):752–764, 2026, doi:10.1016/j.jacc.2026.06.013; AUC 71% "
    "(66–76) in PREVUE-VALVE (community), 79% (75–83) in its abnormal-ECG subgroup, 83% (82–83) in \"the "
    "hospital-based cohort\"; read in the abstract [V-abs]",
    "docs/journal/research/R10_sota_landscape.md, sections 4.1, 4.2 and 6.4 (where each value is discussed)",
)

CAPTION = (
    "Published areas under the receiver operating characteristic curve (AUROC) of electrocardiogram (ECG) "
    "models, by stratum. Each row is one published evaluation; markers give the AUROC of the stratum named in the "
    "legend, whiskers the published 95% confidence interval where one is printed. Two constructions differ: "
    "Jidling et al. restrict the positive class to chronic Chagas cardiomyopathy, whereas Ribeiro et al. "
    "and the PREVUE-VALVE abnormal-ECG point select a whole subgroup, cases and controls, by ECG category. "
    "Ribeiro et al.'s stratified values are for a model that adds three epidemiological questions to the ECG "
    "score. The bottom row (not Chagas) shows a spectrum effect for structural heart disease. Rows are not "
    "comparable with each other; values as published, at the precision printed; dashed line: chance (0.5)."
)

NOTES = (
    "Values are drawn at the precision the sources print (two or three decimals), not padded to three. "
    "Jidling et al.: restricting the positive class to CCC raises discrimination from 0.68 to 0.82 (REDS-II) and "
    "from 0.59 to 0.77 (ELSA-Brasil). Ribeiro et al.: subgroup AUROC 0.813 (major abnormalities), 0.727 (normal "
    "ECG) and 0.706 (minor abnormalities) -- highest with major abnormalities but not monotone in ECG severity; "
    "the ECG model alone reached 0.645 over all participants and is not reported by ECG category in the main "
    "text. PREVUE-VALVE: 0.83 in the hospital-based cohort, 0.71 in the community cohort, 0.79 in its "
    "abnormal-ECG subgroup. "
    "Published values, not registry rows and not results of this paper; whether literature values may appear "
    "in a figure is an author decision (docs/paper_handoff/10_SECTION_PLAN.md section 0.3; the same source class "
    "`published` is used by scripts/paper/figs/_diagram_numbers.py). Ribeiro et al. print no confidence intervals "
    "for the ECG-category AUROCs in the text (their Supplementary Table S5 was not read). Jidling et al. state "
    "the CCC configuration as \"only consider CCC as positive\"; whether non-CCC seropositives were moved to "
    "the negative class or excluded is not stated in the passages read."
)


def _fmt(v: float) -> str:
    return f"{v:.2f}" if round(v * 100, 6) % 1 == 0 else f"{v:.3f}"


def _handle(key: str):
    import matplotlib.lines as mlines

    text, marker, filled = STRATA[key]
    return mlines.Line2D([], [], linestyle="none", marker=marker, markersize=5.0,
                         markerfacecolor=fs.INK if filled else fs.SURFACE, markeredgecolor=fs.INK,
                         markeredgewidth=0.9, label=text)


def build(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    small = fs.FONT_SIZES["small"]
    fig = fs.new_figure("double", 9.6)[0]
    fig.clf()
    top, bottom = fig.subfigures(2, 1, height_ratios=[7.45, 2.15])
    ax = top.subplots()
    n = len(ROWS)
    ys = list(range(n, 0, -1))
    for y, row in zip(ys, ROWS):
        for p in row.points:
            _, marker, filled = STRATA[p.stratum]
            face = fs.INK if filled else fs.SURFACE
            yy = y + DODGE[p.stratum]
            if p.lo is not None and p.hi is not None:
                ax.errorbar([p.value], [yy], xerr=[[p.value - p.lo], [p.hi - p.value]], fmt="none",
                            ecolor=fs.INK_2, elinewidth=0.8, capsize=1.8, zorder=2)
            ax.plot([p.value], [yy], linestyle="none", marker=marker, markersize=5.0, markerfacecolor=face,
                    markeredgecolor=fs.INK, markeredgewidth=0.9, zorder=3)
            below = DODGE[p.stratum] < 0
            ax.annotate(_fmt(p.value), (p.value, yy), xytext=(0, -5.0 if below else 5.0),
                        textcoords="offset points", ha="center", va="top" if below else "bottom",
                        fontsize=small, color=fs.INK_2)
    # separator between the Chagas rows and the non-Chagas precedent
    n_chagas = sum(r.group == "chagas" for r in ROWS)
    sep = ys[n_chagas - 1] - 0.5
    ax.axhline(sep, color=fs.INK_2, linewidth=0.5, linestyle=(0, (1, 1.5)), zorder=0.5)
    fs.reference_line(ax, 0.5, orientation="v")
    ax.set_yticks(ys, [r.label for r in ROWS])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.45, 0.90)
    ax.set_ylim(0.45, n + 0.55)
    ax.set_xlabel("AUROC (published)")
    fs.grid(ax, "x")
    # two legend blocks, top-aligned side by side in a full-width subfigure below the plot
    for (title, keys), x0 in zip(LEGEND_GROUPS, (0.0, 0.5)):
        leg = bottom.legend(handles=[_handle(k) for k in keys], loc="upper left", bbox_to_anchor=(x0, 0.98),
                            ncol=1, title=title, handletextpad=0.4, alignment="left", frameon=False,
                            borderaxespad=0.0)
        leg.get_title().set_color(fs.INK)
    paths = fs.savefig(fig, NAME, out_dir)
    paths.append(fs.write_caption(NAME, CAPTION, sources=SOURCES, out_dir=out_dir, notes=NOTES))
    return paths
