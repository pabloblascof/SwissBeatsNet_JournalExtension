"""Figure ``fig_field`` (main Fig. 2): every 2025 entry, ours included, degrades on ELSA-Brasil; the registered
held-out run sits with the field.

(a) TPR@5% of every entry with test scores, per hidden test cohort (beeswarm; filled = ranked,
    open = scored but unranked), the median of the ranked entries with its bootstrap interval over entries, the
    random-ranking level; entry 2813 (orange square) and F32, the registered model's organiser-scored run
    (blue circle, unranked), in a lane beside each swarm.
(b) The same for AUROC.
(c) REDS-II against ELSA-Brasil TPR@5%, ranked medians, the random level and the one-sided 5% limit of a
    random ranking on ELSA-Brasil (hypergeometric, from the organisers' construction counts).

Numbers: registry rows ``task=external_published`` (D-044/D-045), ``S9.competitors`` medians, run ``heldout_F32``
(task S7.5). The feature-association panel of the former ``leaderboard`` figure is ``leaderboard_supp``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.paper import figstyle as fs  # noqa: E402
from scripts.paper.figs import _heldout as H  # noqa: E402
from scripts.paper.figs import fig_challenge_design as CD  # noqa: E402
from scripts.paper.figs import fig_leaderboard as LB  # noqa: E402

NAME = "fig_field"
#: Layout of one cohort row (y units, row spacing 1; REDS-II on top): swarm centre and half-height, and the
#: lanes of 2813 and F32 below the swarm.
SWARM_Y, SWARM_HALF, LANE_2813, LANE_F32 = 0.13, 0.27, -0.22, -0.40
SWARM_STEP = 0.062
MARKER = 2.7


def row_y(i: int) -> float:
    """y of cohort ``i`` (0 = REDS-II) so that the cohorts read top to bottom."""
    return float(len(LB.COHORTS) - 1 - i)


def strip_positions(pub: dict[str, dict], metric: str, dy: float) -> dict[str, dict[str, tuple[float, float]]]:
    """Per cohort eval_set: submission -> (value, y) of every entry except 2813 (drawn in its own lane)."""
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for i, (es, _) in enumerate(LB.COHORTS):
        subs = [s for s in pub if f"{es}|{metric}" in pub[s] and s != LB.OURS_SUBMISSION]
        vals = np.array([pub[s][f"{es}|{metric}"] for s in subs])
        offs = LB._swarm(vals, width=SWARM_HALF, dy=dy, step=SWARM_STEP)
        out[es] = {s: (float(v), row_y(i) + SWARM_Y + float(o)) for s, v, o in zip(subs, vals, offs)}
    return out


def _median(ax, y: float, es: str, metric: str) -> list[str]:
    med = LB._lookup(f"cmp_{metric}_median_{es}_ranked", "median")
    if med is None:
        return []
    y0, y1 = y + SWARM_Y - SWARM_HALF - 0.04, y + SWARM_Y + SWARM_HALF + 0.04
    ax.vlines(med["value"], y0, y1, colors=fs.INK, linewidth=1.1, zorder=3)
    if med.get("ci_low") is not None and med.get("ci_high") is not None:
        ax.hlines(y1, med["ci_low"], med["ci_high"], colors=fs.INK, linewidth=0.7, zorder=3)
        ax.vlines([med["ci_low"], med["ci_high"]], y1 - 0.05, y1 + 0.05, colors=fs.INK, linewidth=0.7, zorder=3)
    return [f"S9.competitors:cmp_{metric}_median_{es}_ranked median"]


def _ours(ax, y: float, v2813, vf32) -> None:
    if v2813 is not None:
        ax.plot(v2813, y + LANE_2813, zorder=5, **fs.model_style("anchor").marker_kw(4.6))
    if vf32 is not None:
        ax.plot(vf32, y + LANE_F32, zorder=5, **fs.highlight_kw(5.4))


def _strip(ax, pub, metric: str, chance: float, dy: float, xlabel: str, ours: dict, f32: dict) -> list[str]:
    used = []
    for i, (es, _) in enumerate(LB.COHORTS):
        y = row_y(i)
        for s, (v, py) in strip_positions(pub, metric, dy)[es].items():
            ax.plot(v, py, zorder=2, **fs.entry_kw(pub[s]["ranked"], MARKER))
        used += _median(ax, y, es, metric)
        _ours(ax, y, ours.get((es, metric)), f32.get((es, metric)))
    fs.reference_line(ax, chance, orientation="v")
    ax.set_yticks([row_y(i) for i in range(len(LB.COHORTS))], [c[1] for c in LB.COHORTS])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, len(LB.COHORTS) - 0.5)
    ax.set_xlabel(xlabel)
    fs.grid(ax, "x")
    return used


def _scatter(ax, pub, ours: dict, f32: dict, ch: dict) -> list[str]:
    used = []
    x0, y0 = ours.get(("REDS-II", "tpr_at_5")), ours.get(("ELSA-Brasil", "tpr_at_5"))
    for s, e in pub.items():
        x, y = e.get("REDS-II|tpr_at_5"), e.get("ELSA-Brasil|tpr_at_5")
        if x is None or y is None or s == LB.OURS_SUBMISSION:
            continue
        # an entry that 2813's square would hide is drawn on top of it (figure review FLD-4)
        under = x0 is not None and y0 is not None and abs(x - x0) < 0.012 and abs(y - y0) < 0.005
        ax.plot(x, y, zorder=6 if under else 2, **fs.entry_kw(e["ranked"], 3.2))
    for es, orient in (("REDS-II", "v"), ("ELSA-Brasil", "h")):
        med = LB._lookup(f"cmp_tpr_at_5_median_{es}_ranked", "median")
        if med is not None:
            fs.reference_line(ax, med["value"], orientation=orient, color=fs.INK, linewidth=0.6,
                              linestyle=(0, (1, 1.5)), zorder=1)
            used.append(f"S9.competitors:cmp_tpr_at_5_median_{es}_ranked median")
    fs.reference_line(ax, 0.05, orientation="h")
    fs.reference_line(ax, 0.05, orientation="v")
    ax.axhline(ch["tpr_crit"], color=fs.INK_2, linewidth=0.6, linestyle=(0, (4, 2)), zorder=1)
    # the one-sided 5% critical value of a random ranking on ELSA-Brasil (not the 5% of TPR@5%)
    ax.text(0.008, ch["tpr_crit"] + 0.0015, "random, p = 0.05", ha="left", va="bottom", fontsize=fs.FONT_SIZES["small"],
            color=fs.INK_2)
    ax.text(0.497, 0.05 - 0.0015, "random", ha="right", va="top", fontsize=fs.FONT_SIZES["small"],
            color=fs.INK_2)
    for kw, vals, txt, off in ((fs.model_style("anchor").marker_kw(5.0), ours, "2813", (-5, -5.5)),
                               (fs.highlight_kw(5.8), f32, "F32", (-5.5, 0))):
        x, y = vals.get(("REDS-II", "tpr_at_5")), vals.get(("ELSA-Brasil", "tpr_at_5"))
        if x is None or y is None:
            continue
        ax.plot(x, y, zorder=5, **kw)
        ax.annotate(txt, (x, y), xytext=off, textcoords="offset points", ha="right", va="center",
                    fontsize=fs.FONT_SIZES["small"], color=fs.INK)
    ax.set_xlabel("REDS-II TPR@5%")
    ax.set_ylabel("ELSA-Brasil TPR@5%")
    ax.set_xlim(0.0, 0.5)
    ax.set_ylim(0.0, 0.18)
    ax.set_yticks([0.0, 0.05, 0.10, 0.15])
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FormatStrFormatter("%.2f"))
    return used


def legend_handles() -> list:
    """Legend, filled column by column (three rows): entries | our two models and the median | the rules."""
    anchor, reg = fs.model_style("anchor"), fs.model_style("e1")
    return [
        Line2D([], [], label="Ranked entry", **fs.entry_kw(True, 3.2)),
        Line2D([], [], label="Unranked entry", **fs.entry_kw(False, 3.2)),
        # bar = median, thin line = its interval (the glyph drawn in (a) and (b))
        Line2D([], [], color=fs.INK, linewidth=0.7, marker="|", markersize=6, markeredgewidth=1.1,
               label="Ranked median, 95% interval"),
        Line2D([], [], label=f"{anchor.label} (ranked)", **anchor.marker_kw(4.6)),
        Line2D([], [], label=f"{reg.label} (F32, unranked)", **fs.highlight_kw(5.4)),
        Line2D([], [], color=fs.INK, linewidth=0.6, linestyle=(0, (1, 1.5)), label="Ranked medians in (c)"),
        Line2D([], [], color=fs.BASELINE_RULE, linewidth=0.6, linestyle=(0, (3, 2)), label="Random ranking"),
    ]


def build(out_dir: Path | None = None) -> list[Path]:
    out_dir = Path(out_dir) if out_dir is not None else fs.FIG_DIR
    pub = LB.published()
    if not pub:
        raise RuntimeError("no external_published rows in the registry (scripts.paper.ingest_published)")
    LB._load_stats()
    ours, f32 = H.published_2813(), H.f32()
    ch = CD.chance_lines()
    fig = fs.new_figure("double", 10.2)[0]
    fig.clf()
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1.0])
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    used = _strip(a, pub, "tpr_at_5", 0.05, LB.SWARM_DY["tpr_at_5"] * 0.9, "TPR@5%", ours, f32)
    a.set_xlim(0.0, 0.5)
    a.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    used += _strip(b, pub, "auroc", 0.5, LB.SWARM_DY["auroc"] * 0.9, "AUROC", ours, f32)
    b.set_xlim(0.45, 0.80)
    used += _scatter(c, pub, ours, f32, ch)
    fig.legend(handles=legend_handles(), loc="outside upper center", ncol=3, handletextpad=0.3,
               columnspacing=1.6, handlelength=1.6)
    for ax, lab in zip((a, b, c), "abc"):
        fs.panel_label(ax, lab)
    paths = fs.savefig(fig, NAME, out_dir)

    def n(key: str) -> str:
        r = LB._lookup(key, "count")
        return "?" if r is None else str(int(r["value"]))

    n_ranked, n_scored = n("cmp_entries_ranked"), n("cmp_entries_scored")
    caption = (
        "The 2025 Challenge field. (a) TPR@5% (true-positive rate among "
        "the 5% highest-scored records) and (b) area under the receiver operating characteristic curve of every "
        f"entry with test scores ({n_scored}; filled: the {n_ranked} ranked entries). Bar: median of the ranked "
        f"entries; whisker: its {fs.INTERVALS['entry_bootstrap']}. Square: CinC entry 2813; ringed circle: the "
        "registered model's single organizer-scored run (focus-issue entry F32, unranked). (c) TPR@5% on "
        "REDS-II and ELSA-Brasil; dotted: ranked medians; grey dashed: random ranking; dark dashed: its one-sided "
        "p = 0.05 limit on ELSA-Brasil.")
    sources = [
        "registry rows task=external_published (organisers' results file, D-044/D-045): eval_set REDS-II, "
        "SaMi-Trop_3, ELSA-Brasil; metrics tpr_at_5, auroc; split external_test",
        "registry run heldout_F32 (model registered_model_v2c, task=S7.5, organisers' email, D-103): "
        "REDS-II, SaMi-Trop_3, ELSA-Brasil / tpr_at_5, auroc (split external_test)",
        "; ".join(sorted(set(used))) + " (scripts/experiments/s9_competitors.py -> "
        "analysis/r9_competitors/competitors_registry.json; bootstrap over entries)",
        "S9.competitors:cmp_entries_ranked count; cmp_entries_scored count",
        "random-ranking limit: computed in scripts/paper/figs/fig_challenge_design.py chance_lines from the "
        "construction counts of Reyna et al., arXiv:2510.02202 (ELSA-Brasil 280 positives among 13,739 records); "
        "not a result",
    ]
    notes = (f"2813 (published): {ours}. F32 (organisers' email): {f32}. One-sided 5% limit TPR@5% "
             f"{ch['tpr_crit']:.3f} ({ch['tp_crit']} true positives). Lateral offsets in (a)-(b) are a "
             "deterministic beeswarm, not data; 2813 and F32 are drawn in a lane beside each swarm.")
    paths.append(fs.write_caption(NAME, caption, sources=sources, out_dir=out_dir, notes=notes))
    return paths


if __name__ == "__main__":
    for p in build():
        print(p)
