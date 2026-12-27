"""Figure ``fig_phenotype`` (main Fig. 3): detection follows the ECG phenotype, identically for every model family;
the top-ranked negatives look like the detected positives.

(a) Sensitivity at 95% format-matched specificity for key CODE-15% and SaMi-Trop strata (registered model, CinC entry
    2813's recipe, in-domain pretraining): S9.biases rows (``fig_subgroups.forest`` on ``KEY_STRATA``).
(b) Duration-aware TPR@5% (records >= 8 s at 2% prevalence, ``L2_P2_abnormal`` / ``L2_P2_near_normal``) of
    positives with any of the six conduction labels against near-normal positives, per model family: the cells of
    ``paper/tables/phenotype.tex`` and ``baselines.tex``, pooled exactly as ``scripts/paper/build.py`` pools them
    (mean over 5 reporting folds x 3 head seeds, interval = lowest ci_low to highest ci_high).
(c) Composition of the never-positive CODE-15% negatives scored above the 95th percentile of their fold and
    record-length class, against all such negatives (``fig_subgroups.top_negatives``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from matplotlib.lines import Line2D

from scripts.paper import build as B
from scripts.paper import figstyle as fs
from scripts.paper.figs import fig_subgroups as SG
from src.eval import registry as R

NAME = "fig_phenotype"
STRATA_ABNORMAL, STRATA_NEAR_NORMAL = "L2_P2_abnormal", "L2_P2_near_normal"
#: Panel (b) rows, top to bottom: (selector, display label, figstyle model key). A selector is "anchor",
#: "registered", "journal" (build.py's reference rows) or a baseline / foundation registry model id.
FAMILY_ROWS = (
    ("registered", "SwissBeatsNet", "e1"),
    ("anchor", "SwissBeatsNet\n(original)", "anchor"),
    ("journal", "SwissBeatsNet\n(in-domain only)", "arm_c"),
    ("stmem_offshelf", "ST-MEM", "baseline"),
    ("baseline_resnet1d", "ResNet-1D", "baseline"),
    ("baseline_jidling_ref", "Jidling et al.", "baseline"),
    ("baseline_demographics_plus_labels", "Logistic regression\n(age, sex,\nECG labels)", "baseline"),
)


@dataclass(frozen=True)
class Cell:
    value: float
    lo: float
    hi: float
    n_rows: int


def _configurations(ready) -> dict[str, B.Configuration]:
    out: dict[str, B.Configuration] = {}
    for cfg in B.anchor_configurations(ready):
        out.setdefault("anchor", cfg)
    for cfg in B.registered_configurations(ready):
        out["registered"] = cfg
    for cfg in B.journal_configurations(ready):
        out["journal"] = cfg
    for cfg in B.comparator_configurations(ready, documented_only=True, foundation=B.FOUNDATION_TABLE_MODELS):
        models = {k[0] for k in cfg.keys}
        if len(models) == 1 and cfg.keys:
            out.setdefault(next(iter(models)), cfg)
    return out


def table_cell(ready, cfg: B.Configuration, eval_set: str, metric: str = "tpr_at_5") -> Optional[Cell]:
    """The pooled cell of ``build.cell`` as numbers (``None`` when the table would print blocked or --)."""
    pooled = [r for k, g in ready.items() if k[4] == eval_set and k[5] == metric and B._in_cfg(cfg, k) for r in g]
    if not pooled or len(B.recorded_policies(pooled)) > 1:
        return None
    return Cell(float(np.mean([r["value"] for r in pooled])), float(min(r["ci_low"] for r in pooled)),
                float(max(r["ci_high"] for r in pooled)), len(pooled))


def phenotype_cells(rows: Optional[list[dict]] = None) -> dict[str, dict[str, Cell]]:
    """``{selector: {"abnormal": Cell, "near_normal": Cell}}`` for :data:`FAMILY_ROWS` (missing cells omitted)."""
    rows = list(R.read()) if rows is None else rows
    ready, _, _ = B.prepare(rows)
    cfgs = _configurations(ready)
    out: dict[str, dict[str, Cell]] = {}
    for sel, _, _ in FAMILY_ROWS:
        cfg = cfgs.get(sel)
        if cfg is None:
            continue
        cells = {}
        for name, es in (("abnormal", STRATA_ABNORMAL), ("near_normal", STRATA_NEAR_NORMAL)):
            c = table_cell(ready, cfg, es)
            if c is not None:
                cells[name] = c
        out[sel] = cells
    return out


def panel_dumbbell(ax, cells: dict[str, dict[str, Cell]]) -> None:
    n = len(FAMILY_ROWS)
    ys = np.arange(n)[::-1].astype(float)
    for y, (sel, _, key) in zip(ys, FAMILY_ROWS):
        st = fs.model_style(key)
        c = cells.get(sel, {})
        a, nn = c.get("abnormal"), c.get("near_normal")
        for cell, dy, filled in ((a, 0.17, True), (nn, -0.17, False)):
            if cell is None:
                continue
            ax.errorbar([cell.value], [y + dy], xerr=[[cell.value - cell.lo], [cell.hi - cell.value]],
                        ecolor=st.colour if not st.pale else fs.INK_2, elinewidth=0.7, capsize=1.4, zorder=3,
                        **st.marker_kw(4.6, filled=filled))
    ax.axhline(ys[2] - 0.5, color=fs.GRID, linewidth=0.6, zorder=0)
    fs.reference_line(ax, 0.05, orientation="v")
    ax.text(0.05, 1.0, "random", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=fs.FONT_SIZES["small"], color=fs.INK_2)
    # the six-label model scores the labels, so its near-normal TPR@5% is 0 by construction, not a result
    sel = "baseline_demographics_plus_labels"
    nn = cells.get(sel, {}).get("near_normal")
    if nn is not None and nn.value == 0.0:
        y = ys[[r[0] for r in FAMILY_ROWS].index(sel)] - 0.17
        ax.text(0.07, y, "0 by construction", ha="left", va="center", fontsize=fs.FONT_SIZES["small"],
                color=fs.INK_2)
    ax.set_yticks(ys, [r[1] for r in FAMILY_ROWS])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(-0.04, 0.9)
    ax.set_xlabel("TPR@5%, records ≥ 8 s")
    fs.grid(ax, "x")
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])


def stratum_handles() -> list:
    ink = fs.Style("ink", "", fs.INK_2, "o", "-", "")
    return [Line2D([], [], label="Positives with any of the six labels", **ink.marker_kw(4.6)),
            Line2D([], [], label="Near-normal positives", **ink.marker_kw(4.6, filled=False))]


def build(out_dir: Path) -> list[Path]:
    rows = list(R.read())
    cells = phenotype_cells(rows)
    fig = fs.new_figure("double", 12.0)[0]
    fig.clf()
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.85, 1.0], hspace=0.02)
    ax_a, ax_b = top.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.0, 1.15]))
    ax_c = bottom.subplots(1, 1)
    sources = SG.forest(ax_a, "sens95_fm", "share", SG.KEY_STRATA, xlabel="Sensitivity at 95% specificity",
                        markersize=3.2, dodge=0.32, counts=False)
    ax_a.set_xlim(0, 1.0)
    ax_a.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0.00", "0.25", "0.50", "0.75", "1.00"])
    panel_dumbbell(ax_b, cells)
    m, k = SG.model_handles(4.4), stratum_handles()
    # column-major fill: first row the three models, second row the two kinds of positives in (b)
    top.legend(handles=[m[0], k[0], m[1], k[1], m[2]], loc="outside upper center", ncol=3,
               handletextpad=0.3, columnspacing=1.4)
    sources += SG.top_negatives(ax_c)
    bottom.legend(*ax_c.get_legend_handles_labels(), loc="outside right center", ncol=1, handlelength=1.4,
                  handletextpad=0.4, title=SG.TOP_NEGATIVES_TITLE, title_fontsize=fs.FONT_SIZES["small"],
                  alignment="left")
    ax_c.set_ylim(0, 0.85)
    fs.panel_label(ax_a, "a", x=0.0)
    fs.panel_label(ax_c, "c", x=0.0)
    fs.panel_label_left(ax_b, "b")
    paths = fs.savefig(fig, NAME, out_dir)
    drawn = "; ".join(f"{sel} {k} {c.value:.3f} [{c.lo:.3f}, {c.hi:.3f}] (n={c.n_rows})"
                      for sel, cs in cells.items() for k, c in cs.items())
    caption = (
        "Detection follows the electrocardiographic phenotype. (a) Sensitivity at 95% format-matched specificity, "
        "by subgroup. (b) TPR@5% (true-positive rate among the 5% highest-scored records), records "
        "\u2265 8 s at 2% prevalence: positives with any of six conduction labels (filled) or near-normal "
        f"(open); whiskers: {fs.INTERVALS['envelope']}. (c) Never-positive CODE-15% negatives above the "
        "95th percentile of their fold and record-length class, against all. "
        f"Whiskers in (a) and (c): {fs.INTERVALS['patient_bootstrap']}.")
    paths.append(fs.write_caption(NAME, caption, sources=sources + [
        "(b) results/registry.jsonl eval_sets L2_P2_abnormal and L2_P2_near_normal / tpr_at_5 on reporting folds "
        "0-4 x seeds 0-2, pooled by scripts/paper/build.py prepare + _in_cfg (the cells of paper/tables/"
        "phenotype.tex, six-label L2 rows, and baselines.tex): CinC encoder (anchor_good_disco), registered model "
        "(own_mc_mse_per_lead_b1_f<k>_s0), in-domain pretraining (own_cpilot_mse_per_lead_b1_f<k>_s0), stmem_offshelf, "
        "baseline_resnet1d, baseline_jidling_ref, baseline_demographics_plus_labels",
        "(a), (c) scripts/experiments/label_bias.py stage models -> results/experiments/s9_biases/models.json",
    ], out_dir=out_dir, notes=(
        f"Panel (b) cells drawn: {drawn}. Mean age of the negatives in (c): {SG.top_negative_ages()}. The six-label "
        "model's near-normal TPR@5% is 0 by construction (it scores the labels). ST-MEM's published pretraining "
        "included CODE-15%, and the CinC encoder's pretraining corpus is unresolved (D-047): both may have seen "
        "reporting-fold records without labels.")))
    return paths
