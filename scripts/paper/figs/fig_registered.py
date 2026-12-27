"""Figure ``fig_registered`` (main Fig. 6): internal parity of the registered model with CinC entry 2813 and an
acquisition-linked gain over in-domain pretraining, on the reporting folds. One panel.

Paired differences, registered model (E1) minus the CinC encoder (2813's encoder, heads refitted on the reporting
folds) and minus in-domain pretraining (arm C), TPR@5% on the reporting folds: test-aligned composite, the composite
with the 120 Hz acquisition sub-chain removed from both classes (post hoc), Brazilian hard negatives and near-normal
positives (both >= 8 s). Fold-clustered 95% t intervals (paired by fold and head seed, mean over seeds per fold, t
over the five folds): the rows behind ``paper/tables/tab_final.tex`` (``tables_s9.final_results``,
``tables_s9.line_clustered``).

The held-out panels (F32 and 2813 per hidden cohort, with the registered tolerance and bound) were dropped on
2026-11-16 (review REVIEW_2026-11-16.md, decision 3): they duplicated table ``tab:heldout`` and figure ``fig:field``.
The held-out values and the second registered run live in ``tab_heldout`` (``tables_s9.build_heldout``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.paper import figstyle as fs  # noqa: E402
from scripts.paper import tables_s9 as T  # noqa: E402
from src.eval import registry as R  # noqa: E402

NAME = "fig_registered"
#: (registry key "eval_set:metric", display label, line-free variant of tab_final or None)
FRAMES = (
    ("T3_test_composite:tpr_at_5", "Test-aligned composite", None),
    ("T3_test_composite:tpr_at_5", "Composite, 120 Hz sub-chain\nremoved (post hoc)", "T3_test_composite"),
    ("L2_hard:tpr_at_5", "Brazilian hard negatives (≥ 8 s)", None),
    ("L2_P2_near_normal:tpr_at_5", "Near-normal positives (≥ 8 s)", None),
)
#: comparator: (key in final_results diffs, key in tables_s9.LINE_MODELS, figstyle model key)
COMPARATORS = (("good_disco", "good_disco", "anchor"), ("base arm C", "arm C", "arm_c"))


def differences(rows: list[dict]) -> dict[tuple[int, str], dict]:
    """``{(frame index, figstyle model key): clustered difference}`` (mean, ci95, n_folds, n_positive_folds)."""
    res = T.final_results(rows)
    diffs = res["diffs"]["folds 0-4"]
    reg = T.reg_of(rows)
    out: dict[tuple[int, str], dict] = {}
    for i, (key, _, line_frame) in enumerate(FRAMES):
        for dkey, lkey, mkey in COMPARATORS:
            if line_frame is None:
                c = diffs.get(dkey, {}).get(key)
            else:
                c = T.line_clustered(reg, line_frame, "noline", "E1", lkey)
            if c and c.get("ci95") and c.get("n_folds") == 5:
                out[(i, mkey)] = c
    return out


def _panel_forest(ax, d: dict) -> None:
    n = len(FRAMES)
    ys = np.arange(n)[::-1].astype(float)
    dodge = {"anchor": 0.15, "arm_c": -0.15}
    for i, y in enumerate(ys):
        for _, _, mkey in COMPARATORS:
            c = d.get((i, mkey))
            if c is None:
                continue
            st = fs.model_style(mkey)
            lo, hi = c["ci95"]
            ax.errorbar([c["mean"]], [y + dodge[mkey]], xerr=[[c["mean"] - lo], [hi - c["mean"]]],
                        linestyle="none", ecolor=st.colour, elinewidth=0.9, capsize=1.8, zorder=3,
                        **{k: v for k, v in st.marker_kw(4.6).items() if k != "linestyle"})
    ax.axvline(0.0, color=fs.INK_2, linewidth=0.6, zorder=1)
    ax.axhline(ys[1] - 0.5, color=fs.GRID, linewidth=0.6, zorder=0)
    ax.set_yticks(ys, [f[1] for f in FRAMES])
    ax.tick_params(axis="y", length=0)
    for t, f in zip(ax.get_yticklabels(), FRAMES):
        if f[2] is not None:
            t.set_fontstyle("italic")
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("SwissBeatsNet minus comparator, TPR@5% (reporting folds)")
    fs.grid(ax, "x")
    names = {"anchor": "minus SwissBeatsNet (original)", "arm_c": "minus SwissBeatsNet (in-domain only)"}
    hs = [Line2D([], [], label=names[m], **fs.model_style(m).marker_kw(4.6)) for _, _, m in COMPARATORS]
    ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)


def build(out_dir: Path | None = None) -> list[Path]:
    out_dir = Path(out_dir) if out_dir is not None else fs.FIG_DIR
    rows = list(R.read())
    d = differences(rows)
    fig, ax = fs.new_figure("double", 5.6)
    _panel_forest(ax, d)
    paths = fs.savefig(fig, NAME, out_dir)

    def fmt(c):
        return f"{c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}], folds > 0 {c['n_positive_folds']}/5"

    drawn = "; ".join(f"{FRAMES[i][1].replace(chr(10), ' ')} minus {fs.internal_style(m).label}: {fmt(c)}"
                      for (i, m), c in sorted(d.items()))
    caption = (
        "Parity of SwissBeatsNet on the reporting folds. Paired differences in TPR@5% (true-positive rate "
        "among the 5% highest-scored records): SwissBeatsNet minus SwissBeatsNet (original) (squares) and minus in-domain "
        f"pretraining (triangles); whiskers: {fs.INTERVALS['fold_t']}; italic: 120 Hz sub-chain removed from both "
        "classes (post hoc). Held-out values are in table 2.")
    sources = [
        "results/registry.jsonl reporting folds 0-4 x head seeds 0-2: head runs own_outer_own_mc_mse_per_lead_b1_"
        "f<k>_s0_f<k>_s<h> (registered model), own_outer_own_cpilot_mse_per_lead_b1_f<k>_s0_f<k>_s<h> (in-domain "
        "pretraining), anchor_rebaseline_f<k>_s<h> (CinC entry 2813's encoder); eval_sets T3_test_composite, L2_hard, "
        "L2_P2_near_normal / tpr_at_5, via scripts/paper/tables_s9.py final_results (s4c_final_confirmation --final "
        "e1), the rows of paper/tables/tab_final.tex",
        "120 Hz-free composite: S9.shift:line.frame.T3_test_composite.noline / tpr_at_5 via "
        "scripts/paper/tables_s9.py line_clustered (scripts/experiments/dataset_shift.py)",
    ]
    notes = (f"Drawn differences: {drawn}. The no-line frame exists for the composite only (hard negatives and "
             "near-normal positives were not recomputed without the line). Held-out panels (F32, 2813, registered "
             "tolerance and bound) were dropped 2026-11-16 as duplicates of tab_heldout and fig_field.")
    paths.append(fs.write_caption(NAME, caption, sources=sources, out_dir=out_dir, notes=notes))
    return paths


if __name__ == "__main__":
    for p in build():
        print(p)
