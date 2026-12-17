"""Figure ``shift_supp`` (supplement): the panels of the acquisition analysis that are not in the main figure
``fig_acquisition``, and the shared panel functions of both (S9.shift).

Panel functions (each returns the registry keys it drew):

* :func:`panel_c2st` -- classifier two-sample tests (AUROC of a cross-validated logistic probe) for seven contrasts,
  on raw-signal summaries, preprocessed-signal summaries and frozen encoder features (main (a)).
* :func:`panel_logit` -- the same contrasts read off the trained models' own reporting-fold logit (supp (a)).
* :func:`panel_acquisition` -- acquisition-only scores for the label (main (b)).
* :func:`panel_notch` -- the strong-120 Hz acquisition sub-chain and the trained models' logit before and after
  the line is notched out of the raw records (driver stage ``notch``) (main (c)).
* :func:`panel_pca` -- 2-D PCA of the signal subset in two feature spaces (supp (b), (c)), drawn from
  ``results/experiments/dataset_shift/embedding.npz``.

Every value in the point panels is an S9.shift registry row (``_shift_common.ShiftRows``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from scripts.paper import figstyle as fs
from scripts.paper.figs import _shift_common as C

NAME = "shift_supp"
FOLDS = range(5)
TASKS = (
    ("geography_neg_long", "Negatives: PTB-XL vs CODE-15%"),
    ("sami_vs_ptbxl", "PTB-XL vs SaMi-Trop"),
    ("format_code_neg", "CODE-15% negatives: 10.2 vs 7.3 s"),
    ("membership_pos_long", "Positives: CODE-15% vs SaMi-Trop, 10.2 s"),
    ("membership_pos_short", "Positives: CODE-15% vs SaMi-Trop, 7.3 s"),
    ("label_code_long", "Label within CODE-15%, 10.2 s"),
    ("label_code_short", "Label within CODE-15%, 7.3 s"),
)
ENCODERS = (
    ("e1", [f"own_mc_mse_per_lead_b1_f{k}_s0" for k in FOLDS]),
    ("anchor", ["anchor_good_disco"]),
    ("arm_c", [f"own_cpilot_mse_per_lead_b1_f{k}_s0" for k in FOLDS]),
)
#: Summary-feature probes (not models): ink greys, shapes no model uses.
SUMMARY_VIEWS = (
    ("raw_physio", "Raw: heart rate, RR interval", dict(marker="+", color=fs.MUTED, markersize=4.2,
                                                        markeredgewidth=1.1)),
    ("raw_device", "Raw: amplitude, spectrum", dict(marker="x", color=fs.INK_2, markersize=3.4,
                                                              markeredgewidth=1.1)),
    ("pre", "Preprocessed: spectrum", dict(marker="h", color=fs.INK, markerfacecolor=fs.INK,
                                                  markeredgecolor=fs.SURFACE, markersize=3.8, markeredgewidth=0.5)),
)
#: (registry key or None for a group header, row label)
ACQ = (
    (None, "All three corpora"),
    ("acq.auroc.fs.pool", "Sampling rate"),
    ("acq.auroc.format.pool", "Format"),
    ("acq.auroc.source.pool", "Source"),
    ("acq.auroc.source_format.pool", "Source × format"),
    (None, "CODE-15%, SaMi-Trop"),
    ("acq.auroc.format.brazil", "Format"),
    ("acq.auroc.source_format.brazil", "Source × format"),
    (None, "CODE-15% only"),
    ("acq.auroc.format.code", "Format"),
)
#: The intervention (driver stage ``notch``): original logits and logits after the 120 Hz notch.
NOTCH_BEFORE, NOTCH_AFTER = "none", "n120"
GROUPS = (  # (cells, label, source, positive)
    (("CODE-15%|7.3s|neg", "CODE-15%|10.2s|neg"), "CODE-15% negatives", "CODE-15%", False),
    (("CODE-15%|7.3s|pos", "CODE-15%|10.2s|pos"), "CODE-15% positives", "CODE-15%", True),
    (("SaMi-Trop|7.3s", "SaMi-Trop|10.2s"), "SaMi-Trop", "SaMi-Trop", True),
    (("PTB-XL|10s",), "PTB-XL", "PTB-XL", False),
)


def _hrange(ax, y, mean, lo, hi, st: fs.Style, *, size: float = 4.0, filled: bool = True, **kw) -> None:
    """A model's point with its range whisker (horizontal)."""
    kw.setdefault("elinewidth", 0.7)
    ax.errorbar([mean], [y], xerr=[[mean - lo], [hi - mean]], capsize=1.3, ecolor=st.colour,
                **st.marker_kw(size, filled=filled), **kw)


def _value_h(ax, y: float, v, **kw) -> None:
    """One registered value at row ``y``: point plus its interval whisker when the row carries one."""
    if v is None:
        return
    if v.has_ci:
        ax.errorbar([v.value], [y], xerr=[[max(v.value - v.lo, 0.0)], [max(v.hi - v.value, 0.0)]],
                    linestyle="none", elinewidth=0.7, capsize=1.3, ecolor=kw.get("color", fs.INK), **kw)
    else:
        ax.plot([v.value], [y], linestyle="none", **kw)


def _rows_axis(ax, labels, n) -> np.ndarray:
    yt = np.arange(n)[::-1].astype(float)
    ax.set_yticks(yt, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, n - 0.4)
    for y in yt[:-1]:
        ax.axhline(y - 0.5, color=fs.GRID, linewidth=0.5, zorder=0)
    return yt


def panel_c2st(ax, R: C.ShiftRows, used: set[str], *, labels: bool = True) -> None:
    n_series = len(SUMMARY_VIEWS) + len(ENCODERS)
    # six series per row, spread over the row so that the markers piled at AUROC 1.0 stay separate (review ACQ-2)
    offsets = np.linspace(0.4, -0.4, n_series)
    yt = _rows_axis(ax, [t[1] for t in TASKS] if labels else [""] * len(TASKS), len(TASKS))
    for y, (task, _) in zip(yt, TASKS):
        j = 0
        for view, _, kw in SUMMARY_VIEWS:
            v = R.seed_mean(f"c2st.{task}.{view}", "auroc", model=C.SUMMARY_PROBE_MODEL)
            if v is not None:
                used.add(f"c2st.{task}.{view} (auroc, model {C.SUMMARY_PROBE_MODEL}, 3 probe seeds)")
                _value_h(ax, y + offsets[j], v, **kw)
            j += 1
        for key, models in ENCODERS:
            p = R.pooled(f"c2st.{task}.cls", "auroc", models=models, split_prefix="outer_fold_")
            if p is not None:
                used.add(f"c2st.{task}.cls (auroc; fold encoders, 5 folds x 3 probe seeds)")
                _hrange(ax, y + offsets[j], p["mean"], p["min"], p["max"], fs.model_style(key), size=3.0)
            j += 1
    ax.set_xlim(0.45, 1.03)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Two-sample test AUROC (0.5: indistinguishable)")
    fs.reference_line(ax, 0.5, orientation="v")


def c2st_handles() -> list:
    """Summary probes then encoders, interleaved so that a three-column legend (filled column by column) shows the
    signal summaries in its first row and the frozen encoder features in its second."""
    summ = [Line2D([], [], linestyle="none", label=lab, **kw) for _, lab, kw in SUMMARY_VIEWS]
    enc = [Line2D([], [], label=fs.internal_style(k).label, **fs.model_style(k).marker_kw(3.8)) for k, _ in ENCODERS]
    return [h for pair in zip(summ, enc) for h in pair]


def chance_label(ax, x: float = 0.5, text: str = "chance", *, top: bool = False) -> None:
    """Name a chance rule inside the axes, just right of the rule, at its foot or top (figure review X10)."""
    ax.text(x, 0.985 if top else 0.012, f" {text}", transform=ax.get_xaxis_transform(), ha="left",
            va="top" if top else "bottom", fontsize=fs.FONT_SIZES["small"], color=fs.INK_2)


def panel_logit(ax, R: C.ShiftRows, used: set[str], *, labels: bool = True) -> None:
    offs = np.linspace(0.22, -0.22, len(ENCODERS))
    yt = _rows_axis(ax, [t[1] for t in TASKS] if labels else [""] * len(TASKS), len(TASKS))
    for y, (task, _) in zip(yt, TASKS):
        for j, (key, models) in enumerate(ENCODERS):
            p = R.pooled(f"score.{task}", "auroc", models=models, split_prefix="outer_fold_")
            if p is None:
                continue
            used.add(f"score.{task} (auroc; 5 folds x 3 head seeds)")
            _hrange(ax, y + offs[j], p["mean"], p["min"], p["max"], fs.model_style(key), size=3.8)
    ax.set_xlim(0.0, 1.01)
    ax.set_xlabel("AUROC of the Chagas logit\n(second-named group scored higher above 0.5)")
    fs.reference_line(ax, 0.5, orientation="v")


def panel_acquisition(ax, R: C.ShiftRows, used: set[str]) -> None:
    ya = np.arange(len(ACQ))[::-1].astype(float)
    for y, (key, _) in zip(ya, ACQ):
        if key is None:
            continue
        v = R.get(key, "auroc")
        if v is not None:
            used.add(f"{key} (auroc)")
            _value_h(ax, y, v, marker="o", markersize=4.0, color=fs.INK, markerfacecolor=fs.INK,
                     markeredgecolor=fs.INK)
    ax.set_yticks(ya, [a[1] for a in ACQ])
    for t, (key, _) in zip(ax.get_yticklabels(), ACQ):
        if key is None:
            t.set_fontweight("bold")
    for y, (key, _) in zip(ya, ACQ):
        if key is None and y < len(ACQ) - 1:
            ax.axhline(y + 0.5, color=fs.GRID, linewidth=0.6, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(ACQ) - 0.4)
    ax.set_xlim(0.45, 0.8)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("Label AUROC,\nacquisition-only score")
    fs.reference_line(ax, 0.5, orientation="v")
    chance_label(ax, top=True)
    fs.grid(ax, "x")


def notch_rows(R: C.ShiftRows, used: set[str]) -> list[tuple[str, str]]:
    rows = []
    for key, base in (("CODE-15%.10.2s.neg", "CODE-15% negatives"), ("CODE-15%.10.2s.pos", "CODE-15% positives"),
                      ("SaMi-Trop.10.2s", "SaMi-Trop")):
        sh = R.get(f"line.share120.{key}", "share")
        if sh is not None:
            used.add(f"line.share120.{key} (share)")
        lab = base + (f"\n({100 * sh.value:.1f}% with the line)" if sh is not None else "")
        rows.append((f"score_auroc.{key}", lab))
    rows += [("sami_vs_codeneg_ctrl.with120", "SaMi-Trop with line\nvs CODE-15% negatives"),
             ("sami_vs_codeneg_ctrl.without120", "SaMi-Trop without line\nvs CODE-15% negatives")]
    return rows


def panel_notch(ax, R: C.ShiftRows, used: set[str]) -> None:
    rows = notch_rows(R, used)
    yf = _rows_axis(ax, [r[1] for r in rows], len(rows))
    ax.axhline(yf[2] - 0.5, color=fs.INK_2, linewidth=0.5, zorder=0)
    offs = np.linspace(0.28, -0.28, len(ENCODERS))
    dy_after = 0.09  # the notched marker sits just below the original one in each model's slot
    for y, (key, _) in zip(yf, rows):
        for j, (mkey, models) in enumerate(ENCODERS):
            st = fs.model_style(mkey)
            pts = {}
            for v in (NOTCH_BEFORE, NOTCH_AFTER):
                p = R.pooled(f"notch.{v}.{key}", "auroc", models=models, split_prefix="outer_fold_")
                if p is None:
                    continue
                used.add(f"notch.{v}.{key} (auroc; 5 folds x 3 head seeds)")
                after = v == NOTCH_AFTER
                yy = y + offs[j] - (dy_after if after else 0.0)
                pts[v] = (p["mean"], yy)
                _hrange(ax, yy, p["mean"], p["min"], p["max"], st, size=3.6, filled=not after, elinewidth=0.6)
            if len(pts) == 2:
                ax.annotate("", xy=pts[NOTCH_AFTER], xytext=pts[NOTCH_BEFORE],
                            arrowprops=dict(arrowstyle="-|>", color=st.colour, lw=0.7, shrinkA=3, shrinkB=3,
                                            mutation_scale=6))
    ax.set_xlim(0.35, 1.02)
    ax.set_xlabel("AUROC of the Chagas logit, 10.2 s records")
    fs.reference_line(ax, 0.5, orientation="v")
    chance_label(ax)
    fs.grid(ax, "x")


def notch_handles() -> list:
    ink = fs.Style("ink", "", fs.INK_2, "o", "-", "")
    return [Line2D([], [], label="original records", **ink.marker_kw(3.8)),
            Line2D([], [], label="120 Hz notched", **ink.marker_kw(3.8, filled=False))]


def panel_pca(ax, emb, key: str, xlabel: str) -> None:
    cells = emb["cells"].astype(str)
    rng = np.random.default_rng(0)
    show = np.zeros(cells.size, dtype=bool)
    for c in np.unique(cells):
        idx = np.flatnonzero(cells == c)
        show[rng.choice(idx, min(idx.size, 350), replace=False)] = True
    order = rng.permutation(np.flatnonzero(show))
    xy = emb[key]
    for cells_g, label, src, pos in GROUPS:
        st = fs.cohort_style(src)
        m = np.isin(cells[order], cells_g)
        ii = order[m]
        ax.scatter(xy[ii, 0], xy[ii, 1], s=4.0, marker=st.marker, linewidths=0.4,
                   facecolors=st.colour if pos else "none", edgecolors=st.colour, alpha=0.75, label=label,
                   rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Second principal component")
    short = np.char.find(cells, "|7.3s") >= 0
    for m, txt in ((short, "7.3 s records"), (~short, "10.2 s and 10 s records")):
        cx, cy = np.median(xy[m, 0]), np.median(xy[m, 1])
        ax.text(cx, cy, txt, ha="center", va="center", fontsize=fs.FONT_SIZES["small"], color=fs.INK,
                bbox=dict(boxstyle="square,pad=0.15", fc=fs.SURFACE, ec="none", alpha=0.85))


def pca_handles() -> list:
    return [Line2D([], [], marker=fs.cohort_style(src).marker, linestyle="none", color=fs.cohort_style(src).colour,
                   markerfacecolor=fs.cohort_style(src).colour if pos else fs.SURFACE, markersize=4.0, label=label)
            for _, label, src, pos in GROUPS]


SOURCES_COMMON = [
    f"{C.DRIVER} stages `acq`, `c2stsum`, `c2st`, `scores`, `linescan`, `notch`, `embed` -> "
    "results/experiments/dataset_shift/acquisition_label.json, c2st_summary.json, c2st_folds.json, "
    "score_shift.json, line120_scan.json, line120_notch.json, embedding.npz",
    "fold encoders: own_mc_mse_per_lead_b1_f{0-4}_s0 (registered model), own_cpilot_mse_per_lead_b1_f{0-4}_s0 "
    "(in-domain pretraining), anchor_good_disco (CinC encoder, entry 2813's; pretraining corpus unresolved, D-047); "
    "reporting-fold runs of 12_S4C section 6.2",
]


def build(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    R = C.ShiftRows()
    used: set[str] = set()
    fig = fs.new_figure("double", 15.0)[0]
    fig.clf()
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.05], hspace=0.03)
    ax_a = top.subplots(1, 1)
    ax_b, ax_c = bottom.subplots(1, 2)
    panel_logit(ax_a, R, used)
    ax_a.set_xlabel("AUROC of the trained models' Chagas logit\n(above 0.5: the second-named group is scored higher)")
    top.legend(handles=[Line2D([], [], label=fs.internal_style(k).label, **fs.model_style(k).marker_kw(3.8))
                        for k, _ in ENCODERS], loc="outside upper center", ncol=3)
    emb = np.load(C.OUT_REPO / "embedding.npz", allow_pickle=False)
    panel_pca(ax_b, emb, "e1_xy", "First principal component,\nfrozen features of the registered model")
    panel_pca(ax_c, emb, "raw_xy", "First principal component,\nraw-signal summaries")
    bottom.legend(handles=pca_handles(), loc="outside lower center", ncol=4)
    fs.panel_label(ax_a, "a", x=0.0)
    fs.panel_label(ax_b, "b", x=0.0)
    fs.panel_label(ax_c, "c")
    paths = fs.savefig(fig, NAME, out_dir, raster_dpi=600)  # rasterised PCA scatters (figure review SHF-3)
    caption = (
        "Acquisition analysis, supplementary panels. (a) The two-sample contrasts of the main acquisition figure "
        "read off the trained models' reporting-fold Chagas logit: area under the receiver operating "
        f"characteristic curve (AUROC), mean and {fs.INTERVALS['range']}; above 0.5 the second-named group is "
        "scored higher. (b), (c) Two-dimensional principal component projections (fitted on equal numbers per "
        "cell; up to 350 records per cell shown) of the frozen features of the registered model's all-data "
        "encoder and of the standardised raw-signal summaries; filled markers: positive groups; labels mark the "
        "median position of the 7.3 s and of the longer records.")
    paths.append(fs.write_caption(
        NAME, caption, sources=["registry S9.shift rows: " + "; ".join(sorted(used))] + SOURCES_COMMON,
        out_dir=out_dir,
        notes="The fold encoders never saw their reporting fold in pretraining; the all-data encoder of panel (b) "
              "saw every training record without labels."))
    return paths
