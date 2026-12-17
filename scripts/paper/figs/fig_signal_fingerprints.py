"""Figure: acquisition fingerprints of the training corpora, raw and after the anchor_v1 preprocessing (S9.shift).

Row 1: lead-averaged power spectra by cell (median over records of the Welch
PSD) -- raw at the native rate, a 40-130 Hz view of the powerline region, and
the preprocessed 250 Hz signal the encoders read. Rows 2-3: per-cell
quartiles of record-level fingerprints, raw (filled) and preprocessed
(open) where both exist. Spectra: ``results/experiments/dataset_shift/psd_by_cell.npz``;
every quartile and share: S9.shift registry rows (``analysis_shift_signal_fingerprints``).

Encodings: colour and marker = source (fixed cohort styles; filled = positive cell, open = negative, as in every
cohort figure); line style = record format (7.3 s dashed, 10.2 s solid) except PTB-XL, which keeps its fixed cohort
dash-dot. Spectra carry sparse cohort markers and the powerline panel direct labels, so that the cohorts read in
greyscale (figure review SIG-1). Raw against preprocessed is dark against light tint of the same marker (X6).
Spectra are in dB (10 log10 PSD) so that no axis label needs a mathtext subscript (X4).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: F401

from scripts.paper import figstyle as fs
from scripts.paper.figs import _shift_common as C

NAME = "signal_fingerprints"
HEIGHT_CM = 16.9
#: Cells drawn as spectra (CODE-15% positives follow their format's negatives closely; see the quartile rows).
SPECTRUM_CELLS = ("CODE-15%|7.3s|neg", "CODE-15%|10.2s|neg", "SaMi-Trop|7.3s", "SaMi-Trop|10.2s", "PTB-XL|10s")
#: Frequencies (Hz) of the cohort markers on the spectra (each cell's are shifted by 1.3^k, k = its index).
MARKER_HZ = (0.35, 1.5, 6.0)
#: Vertical offset (rows) of the raw and preprocessed quartile bars of one cell.
DODGE = 0.17


def _running_median(y: np.ndarray, half: int) -> np.ndarray:
    out = np.full_like(y, np.nan)
    for k in range(y.size):
        seg = y[max(0, k - half): k + half + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[k] = np.median(seg)
    return out


def _linestyle(cell: str):
    src = C.cell_source(cell)
    return fs.cohort_style(src).linestyle if src == "PTB-XL" else C.cell_linestyle(cell)


def _tint(colour: str, amount: float = 0.55) -> str:
    """``colour`` mixed with white (``amount`` of white): the preprocessed variant of a cell's colour."""
    from matplotlib.colors import to_hex, to_rgb

    r, g, b = to_rgb(colour)
    return to_hex((r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount))


def _spectra(ax, f, q, cells, lo, hi, *, detrend_hz=None, markers: bool = True):
    """Median PSD per cell in dB (10 log10); with ``detrend_hz`` the curve minus its running median over
    +/- ``detrend_hz`` Hz (lines stand out as peaks, notches as dips). ``markers``: sparse cohort markers along
    each line, staggered so that the cells' markers do not coincide."""
    for k, c in enumerate(SPECTRUM_CELLS):
        if c not in cells:
            continue
        i = cells.index(c)
        med = q[i, 1].astype(float)
        y = 10.0 * med
        if detrend_hz is not None:
            half = int(round(detrend_hz / float(f[1] - f[0])))
            y = 10.0 * (med - _running_median(med, half))
        m = (f >= lo) & (f <= hi) & np.isfinite(y)
        st = fs.cohort_style(C.cell_source(c))
        kw = {}
        if markers:
            # markers at fixed, log-spaced frequencies of the smooth band, staggered by cell (never in the
            # spiky high-frequency tail)
            fm = f[m]
            at = [float(np.argmin(np.abs(fm - fq * 1.3 ** k))) for fq in MARKER_HZ]
            mk = C.cell_marker_kw(c, 3.4)
            kw = dict(marker=mk["marker"], markersize=3.4, markerfacecolor=mk["markerfacecolor"],
                      markeredgecolor=st.colour, markeredgewidth=0.7, markevery=[int(i) for i in at])
        ax.plot(f[m], y[m], color=st.colour, linestyle=_linestyle(c), linewidth=1.0, label=C.CELL_LABEL[c], **kw)


def _quartile_panel(ax, R, used, feature, *, pre_feature=None, scale=1.0, log=False, xlabel=""):
    ys = np.arange(len(C.CELLS))[::-1]
    for y, cell in zip(ys, C.CELLS):
        ck = C.cell_registry_key(cell)
        for feat, dy, hollow in ((feature, DODGE if pre_feature else 0.0, False), (pre_feature, -DODGE, True)):
            if feat is None:
                continue
            q1, md, q3 = (R.get(f"fp.{feat}.{ck}", s) for s in ("q25", "median", "q75"))
            if md is None:
                continue
            used.add(f"fp.{feat}.* (q25, median, q75)")
            st = fs.cohort_style(C.cell_source(cell))
            col = _tint(st.colour) if hollow else st.colour
            if q1 is not None and q3 is not None:
                ax.plot([q1.value * scale, q3.value * scale], [y + dy, y + dy], color=col, linewidth=1.5,
                        solid_capstyle="butt")
            # raw: the cell's marker (filled = positive cell, open = negative); preprocessed: the same marker,
            # smaller, in a light tint of the cell's colour
            kw = C.cell_marker_kw(cell, 3.2 if hollow else 4.0)
            kw.update(color=col, markeredgecolor=col, markeredgewidth=0.9)
            if kw["markerfacecolor"] != fs.SURFACE:
                kw["markerfacecolor"] = col
            ax.plot([md.value * scale], [y + dy], linestyle="none", zorder=3, **kw)
    ax.set_yticks(ys, [C.CELL_LABEL[c] for c in C.CELLS])
    ax.set_ylim(-0.6, len(C.CELLS) - 0.4)
    if log:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    fs.grid(ax, "x")


def _rule(ax, x):
    ax.axvline(x, color=fs.BASELINE_RULE, linewidth=0.6, zorder=0)


def build(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    R = C.ShiftRows()
    used: set[str] = set()
    npz = np.load(C.OUT_REPO / "psd_by_cell.npz", allow_pickle=False)
    cells = [str(c) for c in npz["cells"]]
    f_raw, f_pre = npz["f_raw"], npz["f_pre"]
    q_raw, q_pre = npz["raw_log10_q"], npz["pre_log10_q"]

    fig = fs.new_figure("double", HEIGHT_CM)[0]
    fig.clf()
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[6.1, 5.6, 5.0])
    a, b, c = top.subplots(1, 3)
    d, e, f_ = mid.subplots(1, 3, sharey=True)
    g, h, i = bot.subplots(1, 3, sharey=True)

    # (a) raw spectra -------------------------------------------------------------
    _spectra(a, f_raw, q_raw, cells, 0.25, 200.0)
    a.set_xscale("log")
    a.set_xlim(0.25, 200)
    a.set_xlabel("Frequency (Hz)\nraw signal, native rate")
    a.set_ylabel("PSD (dB re 1 mV\u00b2/Hz)")
    for fl in (50, 60):
        _rule(a, fl)
    a.text(60, 1.0, "50, 60", transform=a.get_xaxis_transform(), ha="right", va="bottom",
           fontsize=fs.FONT_SIZES["small"], color=fs.INK_2)

    # (b) powerline region: median spectrum minus its +/- 6 Hz running median --------------
    _spectra(b, f_raw, q_raw, cells, 40.0, 130.0, detrend_hz=6.0, markers=False)
    b.set_xlim(40, 130)
    b.set_xticks([40, 60, 80, 100, 120])
    b.set_xlabel("Frequency (Hz)\nraw signal, native rate")
    b.set_ylabel("PSD relative to\nlocal median (dB)")
    for fl in (50, 60, 100, 120):
        _rule(b, fl)
        b.text(fl, 1.0, f"{fl}", transform=b.get_xaxis_transform(), ha="center", va="bottom",
               fontsize=fs.FONT_SIZES["small"], color=fs.INK_2)
    # direct labels: which cells carry the lines and the notch (cohort colour alone fails in greyscale)
    small = fs.FONT_SIZES["small"]
    b.text(117, 33.0, "SaMi-Trop\n10.2 s", ha="right", va="top", fontsize=small, color=fs.INK, linespacing=1.05)
    b.text(63, 15.5, "10.2 s\nrecords", ha="left", va="center", fontsize=small, color=fs.INK, linespacing=1.05)
    b.text(63, -7.5, "7.3 s notch", ha="left", va="center", fontsize=small, color=fs.INK)
    fs.grid(b, "y")

    # (c) preprocessed spectra -------------------------------------------------------
    _spectra(c, f_pre, q_pre, cells, 0.25, 125.0)
    c.set_xscale("log")
    c.set_xlim(0.25, 125)
    c.set_xlabel("Frequency (Hz)\nmodel input, 250 Hz")
    c.set_ylabel("PSD (dB re 1\nz-scored unit\u00b2/Hz)")
    c.axvspan(0.5, 16.0, color=fs.GRID, zorder=0, linewidth=0)
    c.text(np.sqrt(0.5 * 16.0), 0.03, "effective band\n0.5–16 Hz", transform=c.get_xaxis_transform(),
           ha="center", va="bottom", fontsize=fs.FONT_SIZES["small"], color=fs.INK_2)
    for fl in (50, 60):
        _rule(c, fl)
    c.text(60, 1.0, "50, 60", transform=c.get_xaxis_transform(), ha="right", va="bottom",
           fontsize=fs.FONT_SIZES["small"], color=fs.INK_2)
    for ax in (a, c):  # plain decimal frequencies: no 10^k exponents below 8 pt (figure review X4)
        ax.xaxis.set_major_formatter(fs.plain_log_formatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
    top.legend(handles=a.get_legend_handles_labels()[0], loc="outside upper center", ncol=3, handlelength=2.4,
               columnspacing=1.2)

    # (d)-(i) record-level quartiles (registry) --------------------------------------
    _quartile_panel(d, R, used, "rms_med", xlabel="Lead amplitude,\nmedian RMS (mV)")
    _quartile_panel(e, R, used, "bw_share", pre_feature="pre_bw_share", log=True,
                    xlabel="Baseline-wander share\n(< 0.5 Hz)")
    _quartile_panel(f_, R, used, "share_16_40", pre_feature="pre_share_16_40", log=True,
                    xlabel="16–40 Hz\npower share")
    _quartile_panel(g, R, used, "pl60_ratio_db", pre_feature="pre_pl60_ratio_db",
                    xlabel="60 Hz line vs.\nneighbourhood (dB)")
    fs.reference_line(g, 0.0, orientation="v")
    _quartile_panel(h, R, used, "pl120_ratio_db", pre_feature="pre_pl120_ratio_db",
                    xlabel="120 Hz line vs.\nneighbourhood (dB)")
    fs.reference_line(h, 0.0, orientation="v")
    _quartile_panel(i, R, used, "hr_bpm", xlabel="Heart rate, lead II\n(beats/min)")
    for ax in (e, f_, h, i):
        ax.tick_params(axis="y", labelleft=False)
    # log axes of shares: plain decimal tick labels (one decade apart in (e), 1-3 steps in (f))
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    for ax, ticks in ((e, (0.001, 0.01, 0.1)), (f_, (0.03, 0.1, 0.3))):
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(plain)
        ax.xaxis.set_minor_formatter(NullFormatter())
        lo, hi = ax.get_xlim()
        ax.set_xlim(min(lo, ticks[0] / 1.15), max(hi, ticks[-1] * 1.15))
    marker = dict(marker="o", linestyle="-", color=fs.INK_2, markersize=4.0, markeredgecolor=fs.INK_2,
                  markerfacecolor=fs.INK_2, markeredgewidth=0.9, linewidth=1.5)
    light = _tint(fs.INK_2)
    handles = [Line2D([], [], label="raw signal: median, interquartile range", **marker),
               Line2D([], [], label="model input (preprocessed): light tint",
                      **{**marker, "color": light, "markeredgecolor": light, "markerfacecolor": light,
                         "markersize": 3.2})]
    mid.legend(handles=handles, loc="outside upper center", ncol=2, handlelength=1.8, columnspacing=1.6)

    for ax, lab in zip((a, b, c), "abc"):
        fs.panel_label(ax, lab)
    for ax, lab in zip((d, e, f_), "def"):
        fs.panel_label(ax, lab, x=0.0 if lab == "d" else None)
    for ax, lab in zip((g, h, i), "ghi"):
        fs.panel_label(ax, lab, x=0.0 if lab == "g" else None)
    paths = fs.savefig(fig, NAME, out_dir)
    n = {cell: int(k) for cell, k in zip(cells, npz["n_per_cell"])}
    caption = (
        "Acquisition fingerprints of the training corpora (one record per patient per cell), from the raw signal "
        "(first 7.0 s, native rate) and from the model input (250 Hz, 0.5 Hz high-pass, per-lead z-score). "
        "(a) Median lead-averaged power spectral density (PSD) by cell, in decibels; dashed: 7.3 s format; markers "
        "name the source (filled: positive cells; open: negative). (b) 40–130 Hz relative to the running median "
        "over ±6 Hz, so that spectral lines appear as peaks and notch filters as dips. (c) Model-input spectrum; "
        "shaded: the effective 0.5–16 Hz band. Rules in (a)–(c): 50 and 60 Hz mains. (d)–(i) Medians and "
        "interquartile ranges of record-level fingerprints, raw (dark) and preprocessed (light tint): "
        "(d) root-mean-square amplitude; (e) variance share below 0.5 Hz; (f) 16–40 Hz power share; (g) 60 Hz and "
        "(h) 120 Hz line power relative to its neighbourhood; (i) heart rate."
    )
    notes = (
        "Records per cell: " + ", ".join(f"{C.CELL_LABEL[c]} n = {n[c]:,}" for c in C.CELLS if c in n) + ". "
        "Model input = anchor_v1 preprocessing (src/data/signals.py: 250 Hz, 0.5 Hz high-pass, forward-backward "
        "5-tap moving average, per-lead z-score). (a) also shows the 50 and 60 Hz positions as rules. (b): the "
        "7.3 s recordings carry a notch at 60 Hz, the 10.2 s recordings an unfiltered 60 Hz line with lines at "
        "100 and 120 Hz (strong 120 Hz line in about half of the 10.2 s SaMi-Trop records); PTB-XL shows neither "
        "the 60 Hz line nor the notch and no 50 Hz line in its median spectrum. (c): content above 40 Hz is "
        "strongly attenuated and 50 Hz nulled; the 60 and 120 Hz lines keep their shape at a far lower level. "
        "(d) is the RMS of the 0.5 Hz high-passed leads; line ratios are line power over the median of its "
        "+/- 1-6 Hz neighbourhood; shares in (e) and (f) are of the 0.5-100 Hz power; the 7.3 s cells are "
        "analysed on their valid (unpadded) span after preprocessing. Fingerprint definitions: "
        "src/compass/dataset_shift.py (raw_features, preprocessed_features). Spectra are medians of log10 PSD "
        "over the records of a cell, 0.25 Hz bins."
    )
    paths.append(fs.write_caption(
        NAME, caption,
        sources=[
            "registry S9.shift rows (model `dataset`, split `all`), analysis_shift_signal_fingerprints: "
            + "; ".join(sorted(used)),
            f"{C.DRIVER} stages `sample`, `signals`, `fingerprints` -> results/experiments/dataset_shift/"
            "psd_by_cell.npz (spectra), signal_fingerprints.json; per-record table "
            "data/derived/swissbeatsnet_250hz/analysis/dataset_shift/"
            "signal_features.parquet",
            "preprocessing: src/data/signals.py (anchor_v1); effective band from DECISIONS D-035 addendum",
        ],
        out_dir=out_dir,
        notes=notes,
    ))
    return paths
