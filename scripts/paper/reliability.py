"""S6.6 reliability diagram for the anchor, raw vs prior-shift corrected: ``paper/figures/reliability.pdf``
(with ``reliability.png`` and ``reliability.caption.md`` beside it).

::

    python -m scripts.paper.reliability            # or: python -m scripts.paper.build --only reliability

Generated, never hand-edited. The runs, their seeds and the correction come
from the registry. The figure draws the anchor runs that have paper-ready
``S66_all_raw`` / ``S66_all_prior`` rows, and each run's shift is the
``shift=`` its ``S66_all_prior`` row recorded. The points come from each
run's saved predictions (``results/runs/<run_id>/preds_outer_fold_all.parquet``),
on exactly the frames those rows scored: the ``L2_all`` construction (>= 8 s
records, 2% prevalence, 5 replicate frames; :mod:`src.compass.utility`),
seeded as the rows were.

Each panel bins the predicted probability into the 10 equal-width bins of
:func:`src.eval.metrics.expected_calibration_error`
(``tests/test_s6_tables.py`` checks that the bins reproduce the ECE). It
plots the observed positive fraction against the mean predicted probability
per bin, for every run (thin) and pooled over runs and replicate frames
(bold). The diagonal is perfect calibration. The panel below counts the
records per bin (log scale). Each panel names its variant and the pooled
registry ECE (mean over the rows, CI envelope), the number every table
prints, inside the axes (no titles). Drawn with :mod:`scripts.paper.figstyle`
at 15 cm in the CinC entry's fixed style (orange square, dashed); the count
bars are ink. The figure is skipped, and nothing is written, when no such
row exists or no run's predictions are on disk.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.paper import build as B  # noqa: E402
from src.compass import duration as D  # noqa: E402
from src.compass import utility as U  # noqa: E402
from src.eval.registry import REGISTRY_PATH, paper_ready, read  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = REPO_ROOT / "results" / "runs"
N_BINS = 10
_SHIFT = re.compile(r"(?<![\w.])shift=(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def reliability_bins(labels: np.ndarray, probs: np.ndarray, n_bins: int = N_BINS
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(mean predicted, observed positive fraction, count)`` per bin; empty bins are NaN / 0.

    The bins are :func:`metrics.expected_calibration_error`'s: equal width
    on [0, 1], the first closed on both sides, the others ``(lo, hi]``.
    """
    labels = np.asarray(labels, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_p = np.full(n_bins, np.nan)
    frac = np.full(n_bins, np.nan)
    count = np.zeros(n_bins, dtype=np.int64)
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (probs > lo) & (probs <= hi) if lo > 0 else (probs >= lo) & (probs <= hi)
        count[b] = int(m.sum())
        if count[b]:
            mean_p[b], frac[b] = float(probs[m].mean()), float(labels[m].mean())
    return mean_p, frac, count


def shift_from_notes(notes: Optional[str]) -> Optional[float]:
    m = _SHIFT.search(notes or "")
    return float(m.group(1)) if m else None


def run_frames(run_dir: Path, seed: int) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Labels and logits of the run's ``S66_all`` point frames (the ``L2_all`` frames), concatenated."""
    path = run_dir / "preds_outer_fold_all.parquet"
    if not path.is_file():
        return None
    fold = pd.read_parquet(path)
    long = U.with_source_code(fold[D.long_mask(fold)].reset_index(drop=True))
    pm, nm, strata, _ = U.frame_specs(long)["all"]
    cons = D.construct(long, pm, nm, neg_strata=strata)
    if cons is None:
        return None
    idx = np.concatenate(cons.point_frames(D.set_seed(seed, U.FRAMES["all"])))
    return long["label"].to_numpy(dtype=np.float64)[idx], long["score"].to_numpy(dtype=np.float64)[idx]


def _title_ece(rows: list[dict]) -> str:
    """The pooled registry ECE as printed in the panel: spelled out, the interval in parentheses (the caption names
    its type; figure review REL-1)."""
    mean = sum(r["value"] for r in rows) / len(rows)
    lo, hi = min(r["ci_low"] for r in rows), max(r["ci_high"] for r in rows)
    return f"Expected calibration error {mean:.3f}\n({lo:.3f}\u2013{hi:.3f})"


def _envelope_phrase(rows: list[dict]) -> str:
    """The fixed caption phrase for the ECE interval (figstyle.INTERVALS), for the number of rows pooled."""
    from scripts.paper import figstyle as fs

    if len(rows) == 15:
        return fs.INTERVALS["envelope"]
    return f"lowest to highest per-run 95% bootstrap limit over the {len(rows)} runs"


def build_reliability(ready: dict, out: Path, runs_root: Path = RUNS_ROOT) -> int:
    """Draw the figure; returns the number of runs drawn (0 = skipped, nothing written)."""
    anchors = B.configs_in(ready, B.is_anchor) or [B.ANCHOR_CONFIG]
    cfg = anchors[0]
    raw_rows = B.select(ready, *cfg, U.eval_set_name("all", U.RAW), "ece") or []
    prior_rows = B.select(ready, *cfg, U.eval_set_name("all", U.PRIOR), "ece") or []
    if not raw_rows:
        print(f"skip {out}: no paper-ready S66_all_raw ece rows for the anchor")
        return 0
    shifts = {r["run_id"]: shift_from_notes(r.get("notes")) for r in prior_rows}
    per_run: list[tuple[str, np.ndarray, np.ndarray, Optional[float]]] = []
    for r in sorted(raw_rows, key=lambda r: r["run_id"]):
        got = run_frames(Path(runs_root) / r["run_id"], int(r["seed"]))
        if got is not None:
            per_run.append((r["run_id"], got[0], got[1], shifts.get(r["run_id"])))
    if not per_run:
        print(f"skip {out}: no saved predictions under {runs_root} for the anchor's S66 runs")
        return 0

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    from scripts.paper import figstyle as fs

    st = fs.internal_style("anchor")  # refitted on the reporting folds: the CinC encoder (figure review X1)
    variants = [(U.RAW, "Raw sigmoid output", raw_rows)]
    if prior_rows and all(s is not None for *_, s in per_run):
        variants.append((U.PRIOR, "Prior-shift corrected\nto 2% prevalence", prior_rows))
    centres = (np.arange(N_BINS) + 0.5) / N_BINS
    small = fs.FONT_SIZES["small"]
    with plt.rc_context():
        fig, axes = fs.new_figure("double" if len(variants) > 1 else "single", 8.6, nrows=2, ncols=len(variants),
                                  squeeze=False, sharex=True, sharey="row", gridspec_kw={"height_ratios": [3, 1.1]})
        for col, (variant, name, rows) in enumerate(variants):
            top, bottom = axes[0, col], axes[1, col]
            top.plot([0, 1], [0, 1], color=fs.MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
            ys, ps = [], []
            for _, y, s, shift in per_run:
                p = U.probabilities(s, shift if variant == U.PRIOR else 0.0)
                mp, fr, _ = reliability_bins(y, p)
                top.plot(mp, fr, color=st.colour, alpha=0.3, linewidth=0.6, zorder=2)
                ys.append(y)
                ps.append(p)
            mp, fr, ct = reliability_bins(np.concatenate(ys), np.concatenate(ps))
            top.plot(mp, fr, color=st.colour, linestyle=st.linestyle, linewidth=1.3, marker=st.marker,
                     markersize=4.2, markerfacecolor=st.colour, markeredgecolor=fs.SURFACE, markeredgewidth=0.6,
                     zorder=3)
            # variant and pooled registry ECE inside the axes, in the corner the curve leaves empty
            above = np.nanmean(fr - mp) > 0 if np.isfinite(fr - mp).any() else False
            x, ha, yy, va = (0.97, "right", 0.04, "bottom") if above else (0.03, "left", 0.97, "top")
            top.text(x, yy, f"{name}\n{_title_ece(rows)}", transform=top.transAxes, ha=ha, va=va,
                     fontsize=small, color=fs.INK)
            top.set_xlim(0, 1)
            top.set_ylim(0, 1.04)  # single-run curves that reach 1.0 stay visible (figure review REL-4)
            top.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            # counts as a step outline: on a log axis a bar's length depends on the axis floor (REL-3)
            edges = np.linspace(0.0, 1.0, N_BINS + 1)
            bottom.stairs(np.maximum(ct, 0).astype(float), edges, color=fs.INK_2, linewidth=0.9, baseline=None)
            bottom.set_yscale("log")
            bottom.yaxis.set_major_formatter(fs.plain_log_formatter())  # no 10^k exponents below 8 pt (X4)
            bottom.yaxis.set_minor_formatter(NullFormatter())
            bottom.set_xlabel("Predicted probability")
            fs.grid(top, "both")
            fs.panel_label(top, "abcdefgh"[col])
        axes[0, 0].set_ylabel("Observed positive fraction")
        axes[1, 0].set_ylabel("Records")
        handles = [Line2D([], [], color=st.colour, linestyle=st.linestyle, linewidth=1.3, marker=st.marker,
                          markersize=4.2, markerfacecolor=st.colour, markeredgecolor=fs.SURFACE,
                          markeredgewidth=0.6, label=f"{st.label}, pooled"),
                   Line2D([], [], color=st.colour, alpha=0.5, linewidth=0.6, label=f"Single run ({len(per_run)})"),
                   Line2D([], [], color=fs.MUTED, linewidth=0.7, linestyle=(0, (3, 2)),
                          label="Perfect calibration")]
        fig.legend(handles=handles, loc="outside upper center", ncol=3, handlelength=2.4, columnspacing=1.2)
        out.parent.mkdir(parents=True, exist_ok=True)
        fs.savefig(fig, out.stem, out.parent)
    raw_phrase = _envelope_phrase(raw_rows)
    caption = (
        "Calibration of the CinC encoder (heads refitted on the reporting folds) on the duration-aware frames "
        "(records of 8 s or longer, frames built at "
        "2% prevalence): observed positive fraction against mean predicted probability in ten equal-width bins, per "
        f"run (thin, {len(per_run)} runs) and pooled over runs and replicate frames (bold); dashed diagonal: perfect "
        "calibration. (a) Raw sigmoid output; (b) after the prior-shift correction from the training prevalence "
        "to 2%. Lower panels: records per bin (log scale). Expected calibration error: mean over the runs, in "
        f"parentheses the {raw_phrase}.")
    fs.write_caption(out.stem, caption, out_dir=out.parent, sources=[
        f"registry rows eval_set {U.eval_set_name('all', U.RAW)} and {U.eval_set_name('all', U.PRIOR)}, metric "
        f"ece, configuration {cfg} (paper_ready, reporting folds): runs "
        + ", ".join(r["run_id"] for r in sorted(raw_rows, key=lambda r: r["run_id"])),
        "prior shift per run: the shift= token of its S66_all_prior row's notes",
        "points: results/runs/<run_id>/preds_outer_fold_all.parquet on the L2_all frames (src/compass/utility.py "
        "frame_specs, src/compass/duration.py construct), bins of src/eval/metrics.expected_calibration_error; "
        "scripts/paper/reliability.py",
    ], notes="ECE values in the panels are registry rows (mean of the per-run values; the bracket is the lowest "
             "ci_low to the highest ci_high). The curves are recomputed from the saved predictions on exactly the "
             "frames those rows scored; they are not registry values.")
    return len(per_run)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=Path(os.environ.get("SBN_REGISTRY", REGISTRY_PATH)))
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("SBN_FIGURE_DIR", B.FIGURE_DIR)) / "reliability.pdf")
    ap.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    a = ap.parse_args(argv)
    rows = list(read(a.registry)) if a.registry.exists() else []
    rows, _ = B.set_aside_sweeps(rows)
    ready, _ = B.reporting_groups(paper_ready(rows))
    n = build_reliability(ready, a.out, a.runs_root)
    if n:
        print(f"wrote {a.out} ({n} run(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
