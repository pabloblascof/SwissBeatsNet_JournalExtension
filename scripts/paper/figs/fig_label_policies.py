"""Figure ``label_policies``: what the five CODE-15% label policies do, and what they change.

(a) Which records each policy relabels: CODE-15% records grouped by exam category and, for conflicting
    patients, by the patient's majority; each cell shows the label the policy gives (1, 0, dropped).
(b) TPR@5% of the anchor recipe trained under each policy, scored on its own labels (S6.2 registry rows,
    06 section 3) and on one common label set (the non-conflicting records, identical under every policy).
(c) Format-matched AUROC of the conflicting patients' exams under each training policy, against the
    consistently positive exams.

Numbers: registry rows of task S9.biases (``scripts/experiments/label_bias.py``) and S6.2.

Layout (15 x 13.4 cm): (a) across the top, its record and patient counts in a column of their own on the
right and the positives under each policy in a row below the cells; (b) and (c) below it, side by side, with
the policies as shared rows. Class colours only in (a) (label 1 = positive red); (b) and (c) are ink series
told apart by marker shape and fill.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from scripts.paper import figstyle as fs
from scripts.paper.figs import _s9_biases as S

NAME = "label_policies"
HEIGHT_CM = 13.4
SMALL = fs.FONT_SIZES["small"]

#: (category, majority) cells of the transition table, top to bottom, with their row label.
CELLS = (
    ("consistent_pos", "", "always self-reported +"),
    ("conflict_pos", "majority_pos", "conflicting, + exam, majority +"),
    ("conflict_pos", "tie", "conflicting, + exam, tie"),
    ("conflict_pos", "majority_neg", "conflicting, + exam, majority −"),
    ("conflict_neg", "majority_pos", "conflicting, − exam, majority +"),
    ("conflict_neg", "tie", "conflicting, − exam, tie"),
    ("conflict_neg", "majority_neg", "conflicting, − exam, majority −"),
    ("consistent_neg", "", "never self-reported +"),
)


def policy_label(policy: str, category: str, majority: str) -> str:
    """The label a policy gives a cell: a definition (src/data/labels.py), not a measured number."""
    if category == "consistent_pos":
        return "1"
    if category == "consistent_neg":
        return "0"
    if policy == "drop_conflicting":
        return "dropped"
    if policy == "any_positive":
        return "1"
    if policy == "exam_level":
        return "1" if category == "conflict_pos" else "0"
    if policy == "majority_tie_positive":
        return "1" if majority in ("majority_pos", "tie") else "0"
    if policy == "majority_tie_negative":
        return "1" if majority == "majority_pos" else "0"
    raise ValueError(policy)


def _one_line(policy: str) -> str:
    return S.POLICY_LABELS[policy].replace("\n", " ")


def _panel_matrix(ax) -> list[str]:
    sources = []
    fill = {"1": fs.CLASS_COLOURS["positive"], "0": "#e6e5df", "dropped": fs.SURFACE}
    text = {"1": "1", "0": "0", "dropped": "–"}
    n_rows, n_cols = len(CELLS), len(S.POLICIES)
    gap = 0.06
    for i, (cat, maj, _) in enumerate(CELLS):
        y = n_rows - 1 - i
        for j, policy in enumerate(S.POLICIES):
            lab = policy_label(policy, cat, maj)
            ax.add_patch(Rectangle((j + gap / 2, y + gap / 2), 1 - gap, 1 - gap, facecolor=fill[lab],
                                   edgecolor=fs.INK_2 if lab == "dropped" else "none", linewidth=0.4,
                                   hatch="////" if lab == "dropped" else None))
            ax.text(j + 0.5, y + 0.5, text[lab], ha="center", va="center", fontsize=SMALL,
                    color=fs.SURFACE if lab == "1" else fs.INK,
                    bbox=dict(boxstyle="square,pad=0.15", facecolor=fs.SURFACE, edgecolor="none")
                    if lab == "dropped" else None)
    # record and patient counts: a text column right of the cells
    for i, (cat, maj, label) in enumerate(CELLS):
        key = f"transition_{cat}_{maj}".rstrip("_")
        rec = S.dataset(f"{key}_n_records", "count")
        pat = S.dataset(f"{key}_n_patients", "count")
        sources.append(f"S9.biases:{key}_n_records / count; {key}_n_patients / count")
        n = f"{int(rec.value):,} ({int(pat.value):,})" if rec and pat else "not registered"
        ax.text(n_cols + 0.12, n_rows - 1 - i + 0.5, n, ha="left", va="center", fontsize=SMALL, color=fs.INK)
    ax.text(n_cols + 0.12, n_rows + 0.12, "Records\n(patients)", ha="left", va="bottom", fontsize=SMALL,
            color=fs.INK)
    # positives and prevalence under each policy: a text row below the cells
    for j, p in enumerate(S.POLICIES):
        pos = S.dataset(f"policy_{p}_n_records_pos_code15", "count")
        prev = S.dataset(f"policy_{p}_prevalence_code15", "share")
        sources.append(f"S9.biases:policy_{p}_n_records_pos_code15 / count; policy_{p}_prevalence_code15 / share")
        if pos and prev:
            ax.text(j + 0.5, -0.12, f"{int(pos.value):,}\n({100 * prev.value:.1f}%)", ha="center", va="top",
                    fontsize=SMALL, color=fs.INK)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_yticks(list(np.arange(n_rows) + 0.5) + [-0.62],
                  [c[2] for c in CELLS][::-1] + ["positive records (CODE-15%\nprevalence) under the policy"])
    ax.set_xticks(np.arange(n_cols) + 0.5, [S.POLICY_LABELS[p] for p in S.POLICIES])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return sources


def _panel_tpr(ax) -> list[str]:
    ys = np.arange(len(S.POLICIES))[::-1]
    own_kw = dict(color=fs.INK_2, marker="s", markerfacecolor=fs.SURFACE, markeredgecolor=fs.INK_2,
                  markeredgewidth=0.9, linestyle="none")
    com_kw = dict(color=fs.INK, marker="o", markerfacecolor=fs.INK, markeredgecolor=fs.INK, linestyle="none")
    rng = np.random.default_rng(0)  # vertical jitter of the per-run dots only
    for y, p in zip(ys, S.POLICIES):
        own = S.s62(p, "tpr_at_5")
        com = S.per_run(f"xeval_unamb_train_{p}", "tpr_at_5")
        for st, dy, kw in ((own, 0.17, own_kw), (com, -0.17, com_kw)):
            if st is None:
                continue
            jit = rng.uniform(-0.06, 0.06, len(st.values))
            ax.plot(st.values, np.full(len(st.values), y + dy) + jit, markersize=1.8, alpha=0.5,
                    **{**kw, "markeredgewidth": 0.5})
            ax.plot([st.value], [y + dy], markersize=5.0, zorder=3, **kw)
    ax.plot([], [], label="Scored on its own labels", markersize=5.0, **own_kw)
    ax.plot([], [], label="Scored on common non-conflicting labels", markersize=5.0, **com_kw)
    ax.set_yticks(ys, [_one_line(p) for p in S.POLICIES])
    ax.set_ylim(-0.6, len(S.POLICIES) - 0.4)
    ax.set_xlabel("TPR@5%, outer folds (small dots: runs)")
    fs.grid(ax, "x")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.33), handlelength=1.2, borderaxespad=0.0)
    return ["06_RESULTS_TABLES section 3: eval_set outer_fold_all / tpr_at_5 on splits outer_fold_<k>_policy_<p> "
            "(S6.2, D-020, D-022 addendum) and the anchor's outer_fold_<k> rows",
            "S9.biases:xeval_unamb_train_<policy> / tpr_at_5 (15 rows per policy, model anchor_good_disco, "
            "splits outer_fold_0..4, seeds 0..2)"]


def _panel_conflicts(ax) -> list[str]:
    # ink series in shapes no model owns (figure review X7); no +/- shorthand (SUBG-4)
    cats = (("consistent_pos", "Always self-reported positive", dict(color=fs.INK, marker="o")),
            ("conflict_pos", "Conflicting patients, positive exams", dict(color=fs.INK_2, marker="h")),
            ("conflict_neg", "Conflicting patients, negative exams",
             dict(color=fs.INK, marker="p", markerfacecolor=fs.SURFACE, markeredgewidth=0.9)))
    ys = np.arange(len(S.POLICIES))[::-1]
    for i, (cat, label, kw) in enumerate(cats):
        pos, val, lo, hi = [], [], [], []
        for y, p in zip(ys, S.POLICIES):
            st = None
            rs = S.rows(f"policy_{p}_auroc_fm_{cat}", "mean", "anchor_good_disco", S.POOLED)
            if len({r["seed"] for r in rs}) >= 3:
                st = S.summary(rs)
            if st is None:
                continue
            pos.append(y + (1 - i) * 0.24)
            val.append(st.value)
            lo.append(st.lo)
            hi.append(st.hi)
        if pos:
            params = dict(markersize=4.2, markeredgecolor=kw["color"], label=label)
            params.update(kw)
            fs.pointrange(ax, val, pos, lo, hi, orientation="h", **params)
    ax.set_ylim(-0.6, len(S.POLICIES) - 0.4)
    ax.tick_params(axis="y", labelleft=False)
    ax.set_xlabel("Format-matched AUROC against\nnever-positive records")
    fs.grid(ax, "x")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.33), handlelength=1.2, borderaxespad=0.0)
    return ["S9.biases:policy_<policy>_auroc_fm_<category> / mean (model anchor_good_disco, split outer_pooled, "
            "seeds 0..2; drop_conflicting runs never score conflicting patients)"]


def build(out_dir: Path) -> list[Path]:
    fig = fs.new_figure("double", HEIGHT_CM)[0]
    fig.clf()
    top, bottom = fig.subfigures(2, 1, height_ratios=[7.0, 6.4])
    ax_a = top.subplots()
    ax_b, ax_c = bottom.subplots(1, 2, sharey=True)
    sources = _panel_matrix(ax_a) + _panel_tpr(ax_b) + _panel_conflicts(ax_c)
    fs.panel_label(ax_a, "a", x=0.0, dy_pt=21.0)
    fs.panel_label(ax_b, "b", x=0.0)
    fs.panel_label(ax_c, "c")
    paths = fs.savefig(fig, NAME, out_dir)
    caption = (
        "The CODE-15% label policies and what they change. (a) CODE-15% records grouped by exam category and, for "
        "patients whose exams carry both self-reported labels (conflicting), by the patient's majority label; "
        "each cell gives the label a policy assigns (1 positive, 0 negative, – dropped); right: records "
        "(patients); bottom: positives (prevalence). (b) True-positive rate "
        "among the 5% highest-scored records (TPR@5%) of the CinC recipe trained under each policy, "
        "scored on its own labels and on the non-conflicting records, labelled identically under every policy; "
        "large markers: mean of 15 runs (5 outer folds x 3 head seeds). (c) Format-matched "
        "area under the receiver operating characteristic curve (AUROC) of three exam groups under each training "
        "policy (rows as in (b)); mean of three "
        "head seeds, 95% patient-cluster bootstrap interval (mean of the per-seed limits).")
    notes = (
        "(b): the policies differ by up to 0.06 on their own labels and not at all on the common set, so the "
        "spread in the S6.2 sweep comes from which records are scored as positives, not from the training labels. "
        "(c): each positive is ranked against the never-positive CODE-15% negatives of its own outer fold and "
        "record-length class; the conflicting patients' negative exams rank like positives even under policies "
        "that train on them as negatives (exam-level, majority with ties negative). Drop-conflicting runs never "
        "score conflicting patients. Per-run dots in (b) are jittered vertically (seeded), not data.")
    paths.append(fs.write_caption(NAME, caption, sources=sources + [
        "scripts/experiments/label_bias.py stages policies, policy_models -> results/experiments/s9_biases/"
        "{policies,policy_models}.json", "D-012, D-020, D-022 addendum, D-025"], out_dir=out_dir, notes=notes))
    return paths
