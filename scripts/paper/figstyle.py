"""One figure style for the SwissBeatsNet journal paper (IOP *Physiological Measurement*).

Every matplotlib figure of the paper is drawn through this module, by a
generator ``scripts/paper/figs/fig_<name>.py`` exposing
``build(out_dir: Path) -> list[Path]`` (run by ``scripts/paper/make_figures.py``).
Figures are generated, never hand-edited; each has a caption file
``paper/figures/<name>.caption.md`` (:func:`write_caption`) that names the
registry rows, scripts and output files its numbers come from.

Quick use::

    from scripts.paper import figstyle as fs

    def build(out_dir):
        fig, (ax1, ax2) = fs.new_figure("double", 6.0, ncols=2)
        for key in ("e1", "anchor", "arm_c"):
            st = fs.model_style(key)
            ax1.plot(x, y[key], color=st.colour, marker=st.marker, linestyle=st.linestyle, label=st.label)
        c = fs.cohort_style("ELSA-Brasil")
        ax2.hist(ages, color=c.colour, hatch=c.hatch, edgecolor=fs.INK_2)
        fs.panel_label(ax1, "a"); fs.panel_label(ax2, "b")
        paths = fs.savefig(fig, "age_shift", out_dir)
        paths.append(fs.write_caption("age_shift", "Age by cohort ...", sources=["S9.data:age_mean_*"],
                                      out_dir=out_dir))
        return paths

Typography (IOP figure requirements, checked 2026-11-13 on publishingsupport.iopscience.iop.org: text 8-12 pt
at final size, standard families Times, Helvetica, Courier or Symbol). Text is set in **Nimbus Sans**, the URW
Helvetica clone (``urw-base35``), with mathtext in the same face. The system ships it as OpenType/CFF, which
matplotlib cannot embed as clean TrueType, so :func:`ensure_fonts` converts it once to TrueType outlines (fontTools
cu2qu; family renamed :data:`FONT_FAMILY`, PostScript name kept, so the PDF names ``NimbusSans-*``) into the
matplotlib cache and registers it; fonts are embedded as TrueType subsets (``pdf.fonttype`` 42). 8 pt ticks,
legends and annotations, 8.5 pt axis labels, 10 pt bold panel labels "(a)". No text below
:data:`MIN_TEXT_PT` is ever saved: :func:`savefig` raises (:func:`check_text_sizes`). Figures are drawn **at their
final size** -- never scale a figure in LaTeX. PDF metadata carry no creation date, so a rebuild of unchanged data
is byte-stable.

Geometry. :data:`WIDTHS_CM`: single column 8.5 cm, double column 15 cm (IOP final widths); main figures at most
12 cm tall. ``new_figure`` also takes a width in cm. Layout is
matplotlib's constrained layout; :func:`savefig` does **not** crop
(``bbox_inches`` is left alone) so the PDF is exactly the declared width.
Axes: 0.6 pt lines, no top or right spine, outward ticks, no grid unless
asked (:func:`grid`), frameless legends.

Colour. Two fixed encodings, each colour-blind safe as a set, validated by
:func:`validate_palette` (a port of the computable checks of the
data-visualisation method used across this repository: OKLab distance
under the Machado, Oliveira & Fernandes (2009) protanopia/deuteranopia
simulation, and under normal vision; ``tests/test_figstyle.py`` runs it):

* **Models** (:data:`MODEL_STYLES`). The registered model (E1, the
  registered ``model_v2c``; F32 is its all-data fit) -- blue, circle, solid;
  CinC entry 2813 (the anchor, ``good_disco``) -- orange, square, dashed,
  hatch ``////``; in-domain pretraining (arm C) -- deep green, triangle-up,
  dash-dot, hatch ``\\\\``; MIMIC-IV-ECG only (arm M) -- violet, diamond,
  dotted; baselines (incl. the demographics model) -- grey, triangle-down;
  context (other configurations) -- light grey with an ink edge. Display
  labels carry no internal names (no "E1", "arm C", "anchor"). The four
  model colours pass the all-pairs checks, so they may share a scatter, and
  they are separated in greyscale (CIE L* arm M 32 < in-domain 42 <
  registered 50 < CinC 60): arm C's green was darkened from ``#1baf7a``,
  whose lightness equalled the anchor orange's (2026-11-13 styling plan,
  ``docs/paper_handoff/11_PAPER_STRATEGY.md`` section 5). Other Challenge
  entries are :func:`entry_kw` ink circles (filled = ranked, open = unranked).
* **Cohorts and sources** (:data:`COHORT_STYLES`; Paul Tol's muted
  palette, designed for print). Training sources CODE-15% (indigo),
  SaMi-Trop (purple), PTB-XL (green), MIMIC-IV-ECG (olive); hidden test
  cohorts REDS-II (cyan), SaMi-Trop 3 (rose), ELSA-Brasil (wine). The four
  sources pass all-pairs; the three test cohorts pass all-pairs; all seven
  together pass the colour-blind check but not the normal-vision floor on
  every pair, so a panel showing all seven must also use their fixed
  markers or hatches (:class:`Style` carries them).
* **Class** (:data:`CLASS_COLOURS`): Chagas-positive dark red, negative
  grey. The red was darkened from ``#e34948`` (deutan distance 5.6 to the
  anchor orange, below the floor) to ``#b2182b`` (18.3); still, class colours
  belong to cohort and label figures, not to panels that show models.

Pale colours (REDS-II cyan, context grey; contrast below 2:1 on white) carry
an ``INK_2`` edge (:attr:`Style.edge`) on markers and bars, are drawn with
lines of at least 1 pt, and are never used for text or thin rules.

A panel encodes either models or cohorts by colour, never both; when a
panel shows models, cohorts go on an axis, and vice versa. Colours follow
the entity, never its rank, and are never cycled to a new hue: a fifth
model is ``context`` grey or a separate panel. Text stays in ink
(:data:`INK`, :data:`INK_2`), never in a series colour. Sequential data use
:func:`sequential_cmap` (one blue hue, light to dark); signed data use
:data:`DIVERGING_CMAP` (ColorBrewer ``RdBu_r``, grey-white midpoint).

Entities can be named loosely: :func:`model_key` maps registry model ids
and run ids (``anchor_good_disco``, ``own_mc_mse_per_lead_b1_f1_s0``,
``own_final_mc_mse_per_lead_b1_all_s0``, ``own_cpilot_mse_per_lead_b1_f3_s0``,
``baseline_resnet1d``, ``model_v2c``, ``2813`` ...) to a model key, and
:func:`cohort_key` maps ``code_15``, ``CODE15``, ``samitrop``,
``SaMi-Trop_3``, ``ELSA`` ... to the canonical cohort name.
"""

from __future__ import annotations

import itertools
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import sys

import matplotlib

if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")  # generators run headless; never switch an already-imported pyplot

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from cycler import cycler  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "paper" / "figures"

CM = 1.0 / 2.54  # inches per centimetre
#: Final figure widths (cm), IOP: single column 8.5 cm, double column 15 cm.
WIDTHS_CM = {"single": 8.5, "double": 15.0}
#: Tallest main-text figure (cm), so that the caption fits on the page.
MAX_MAIN_HEIGHT_CM = 12.0
#: Default panel-row height (cm) when ``new_figure`` gets none.
DEFAULT_ROW_HEIGHT_CM = {"single": 6.0, "double": 6.0}
#: Tallest figure that fits the text block with its caption (cm).
MAX_HEIGHT_CM = 23.0

FONT_SIZES = {"base": 8.5, "small": 8.0, "title": 8.5, "panel": 10.0}
#: Smallest text a saved figure may carry (IOP: 8-12 pt at final size).
MIN_TEXT_PT = 8.0

# --- ink and chrome (light print surface) -----------------------------------
INK = "#0b0b0b"  # primary text
INK_2 = "#52514e"  # secondary text, spines, ticks
MUTED = "#898781"  # muted annotations, baselines' grey
GRID = "#e1e0d9"  # hairline grid
BASELINE_RULE = "#c3c2b7"  # reference rules (chance, zero)
SURFACE = "#ffffff"  # printed page


@dataclass(frozen=True)
class Style:
    """Fixed visual identity of one entity: colour plus secondary encodings."""

    key: str
    label: str
    colour: str
    marker: str
    linestyle: str | tuple
    hatch: str
    #: Marker / bar edge: white (a halo that separates overlapping marks) or, for pale colours, ``INK_2``.
    edge: str = "#ffffff"

    @property
    def pale(self) -> bool:
        """Contrast below 2:1 on the white page: needs an ink edge and >= 1 pt lines."""
        return contrast_ratio(self.colour) < 2.0

    def marker_kw(self, size: float = 4.0, *, filled: bool = True, **kw) -> dict:
        """``plot()`` keywords for an isolated marker: colour, marker, edge (ink for pale colours), no line.

        ``filled=False`` draws the open variant (white face, edge in the series colour, or ink if pale).
        """
        if filled:
            out = dict(color=self.colour, marker=self.marker, markersize=size, markerfacecolor=self.colour,
                       markeredgecolor=self.edge, markeredgewidth=0.5, linestyle="none")
        else:
            out = dict(color=self.colour, marker=self.marker, markersize=size, markerfacecolor=SURFACE,
                       markeredgecolor=INK_2 if self.pale else self.colour, markeredgewidth=0.9, linestyle="none")
        out.update(kw)
        return out

    def line_kw(self, **kw) -> dict:
        """``plot()`` keywords: colour, marker, linestyle and legend label (overridable)."""
        out = dict(color=self.colour, marker=self.marker, linestyle=self.linestyle, label=self.label)
        out.update(kw)
        return out

    def fill_kw(self, **kw) -> dict:
        """``bar()`` / ``fill_between()`` / ``hist()`` keywords: face colour, hatch, ink edge, label."""
        # matplotlib draws the hatch in the edge colour: white on dark fills (L* < 45), so that the hatch,
        # the greyscale cue that separates in-domain pretraining from the registered model, stays visible
        edge = SURFACE if lightness(self.colour) < 45.0 else INK_2
        out = dict(facecolor=self.colour, hatch=self.hatch, edgecolor=edge, linewidth=0.4, label=self.label)
        out.update(kw)
        return out


# --- models ------------------------------------------------------------------
#: Display labels are the author's names (2026-11-13): no internal labels in any figure text.
MODEL_STYLES: dict[str, Style] = {
    "e1": Style("e1", "SwissBeatsNet", "#2a78d6", "o", "-", ""),
    "anchor": Style("anchor", "SwissBeatsNet (original)", "#eb6834", "s", "--", "////"),
    "arm_c": Style("arm_c", "SwissBeatsNet (in-domain only)", "#0d6f5c", "^", "-.", "\\\\\\\\"),
    "arm_m": Style("arm_m", "SwissBeatsNet (MIMIC-IV-ECG only)", "#4a3aa7", "D", ":", "xxxx"),
    "baseline": Style("baseline", "Baseline", MUTED, "v", (0, (5, 1.5)), "...."),
    "context": Style("context", "Other configurations", BASELINE_RULE, "o", "-", "", INK_2),
}
#: Model keys in legend order.
MODEL_ORDER = ("e1", "anchor", "arm_c", "arm_m", "baseline", "context")
#: Display labels on *internal* panels (reporting folds, training corpora), where a model is refitted rather than
#: the submitted object: there the anchor is 2813's encoder with heads refitted on the reporting folds, which the
#: paper calls "the CinC encoder". "CinC entry 2813" (the default label) is reserved for the published held-out
#: scores of the submitted entry (figure review X1, 2026-11-13).
INTERNAL_LABELS = {"anchor": "SwissBeatsNet (original)"}  # names of the 2026-12-26 revision


def internal_style(name: str) -> "Style":
    """:func:`model_style` with the internal-panel display label (:data:`INTERNAL_LABELS`); same encoding."""
    from dataclasses import replace

    st = model_style(name)
    return replace(st, label=INTERNAL_LABELS.get(st.key, st.label))


def highlight_kw(size: float = 5.4, **kw) -> dict:
    """``plot()`` keywords for the registered model's marker among other entries (held-out panels): its fixed blue
    circle, larger and ringed in :data:`INK`, so that it stays distinct from the ink entry circles in greyscale."""
    out = MODEL_STYLES["e1"].marker_kw(size, markeredgecolor=INK, markeredgewidth=0.9)
    out.update(kw)
    return out


def plain_log_formatter():
    """Tick formatter for log axes printing plain decimals (0.001, 0.1, 1, 100, 10,000), never a mathtext
    exponent: matplotlib draws the exponent of ``10^k`` at 0.7 x the tick size, below the 8 pt minimum."""
    from matplotlib.ticker import FuncFormatter

    def fmt(v, _pos=None):
        if v <= 0:
            return ""
        if v >= 1000:
            return f"{v:,.0f}"
        return f"{v:g}"

    return FuncFormatter(fmt)

# --- cohorts and sources (Paul Tol's muted palette) --------------------------
COHORT_STYLES: dict[str, Style] = {
    "CODE-15%": Style("CODE-15%", "CODE-15%", "#332288", "o", "-", ""),
    "SaMi-Trop": Style("SaMi-Trop", "SaMi-Trop", "#AA4499", "s", "--", "////"),
    "PTB-XL": Style("PTB-XL", "PTB-XL", "#117733", "^", "-.", "\\\\\\\\"),
    "MIMIC-IV-ECG": Style("MIMIC-IV-ECG", "MIMIC-IV-ECG", "#999933", "D", ":", "xxxx"),
    "REDS-II": Style("REDS-II", "REDS-II", "#88CCEE", "v", "-", "....", INK_2),
    "SaMi-Trop 3": Style("SaMi-Trop 3", "SaMi-Trop 3", "#CC6677", "P", "--", "++++"),
    "ELSA-Brasil": Style("ELSA-Brasil", "ELSA-Brasil", "#882255", "X", "-.", "oo"),
}
TRAINING_SOURCES = ("CODE-15%", "SaMi-Trop", "PTB-XL")
PRETRAINING_SOURCES = ("MIMIC-IV-ECG",)
TEST_COHORTS = ("REDS-II", "SaMi-Trop 3", "ELSA-Brasil")
#: Cohort keys in display order: our training sources, external pretraining, hidden test cohorts.
COHORT_ORDER = TRAINING_SOURCES + PRETRAINING_SOURCES + TEST_COHORTS

#: Label class colours (positive = Chagas seropositive). Dark red, not the repository's #e34948, which a
#: deuteranope cannot tell from the anchor orange (OKLab distance 5.6 < 6).
CLASS_COLOURS = {"positive": "#b2182b", "negative": MUTED}

#: Other Challenge entries (not ours): ink circles, filled = ranked, open = scored but unranked.
ENTRY_COLOUR = INK_2


def entry_kw(ranked: bool, size: float = 3.0, **kw) -> dict:
    """``plot()`` keywords for one other Challenge entry: an ``INK_2`` circle, filled if ranked, open if not."""
    out = dict(linestyle="none", marker="o", markersize=size, markeredgewidth=0.5, color=ENTRY_COLOUR,
               markerfacecolor=ENTRY_COLOUR if ranked else SURFACE, markeredgecolor=ENTRY_COLOUR,
               alpha=0.8 if ranked else 1.0)
    out.update(kw)
    return out


#: The one fixed caption phrase per interval type (Methods "Statistics" defines each once).
INTERVALS = {
    "envelope": "lowest to highest per-run 95% bootstrap limit over the 15 runs (5 reporting folds x 3 head seeds)",
    "fold_t": "95% t interval over the five reporting-fold means (fold-clustered)",
    "patient_bootstrap": "95% patient-cluster bootstrap interval (mean of the per-seed limits)",
    "entry_bootstrap": "95% bootstrap interval over entries",
    "range": "range over the 15 runs (5 reporting folds x 3 seeds)",
    "probe_bootstrap": "mean of the probe seeds' 95% bootstrap limits",
}

#: The eight-slot categorical order of the repository palette (``build.SERIES_COLOURS``), for
#: anonymous series only; named entities use their fixed :data:`MODEL_STYLES` / :data:`COHORT_STYLES`.
CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")

#: One-hue sequential ramp (blue, light -> dark) for magnitudes.
SEQUENTIAL_STEPS = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
                    "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")
#: Diverging colormap for signed quantities (ColorBrewer RdBu reversed: negative blue, positive red).
DIVERGING_CMAP = "RdBu_r"


def sequential_cmap(name: str = "sbn_blue") -> LinearSegmentedColormap:
    """The sequential colormap built from :data:`SEQUENTIAL_STEPS`."""
    return LinearSegmentedColormap.from_list(name, list(SEQUENTIAL_STEPS))


# --------------------------------------------------------------------------
# Entity lookup
# --------------------------------------------------------------------------


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


_MODEL_ALIASES = {
    "e1": "e1", "modelv2c": "e1", "registered": "e1", "registeredmodel": "e1", "registeredmodelv2c": "e1",
    "f32": "e1", "heldoutf32": "e1",
    "anchor": "anchor", "anchorgooddisco": "anchor", "gooddisco": "anchor", "2813": "anchor",
    "cinc2813": "anchor", "cinc": "anchor", "swissbeatsnet2813": "anchor", "cincentry2813": "anchor",
    "published2813": "anchor",
    "armc": "arm_c", "c": "arm_c", "modelv2": "arm_c", "indomainpretraining": "arm_c",
    "armm": "arm_m", "m": "arm_m", "mimicivecgonly": "arm_m",
    "baseline": "baseline", "baselines": "baseline", "registereddemographicsv3": "baseline",
    "demographics": "baseline",
    "context": "context", "other": "context",
}
#: (pattern on the raw registry model id / run id, model key); first match wins.
_MODEL_PATTERNS = (
    (re.compile(r"^own_(final_)?mc_mse_per_lead_b1_(f\d+|all)_s\d+$"), "e1"),
    (re.compile(r"^own_(final_)?c(pilot)?_mse_per_lead_b1_(f\d+|all)_s\d+$"), "arm_c"),
    (re.compile(r"^own_m_mse_per_lead_b1_ext_s\d+$"), "arm_m"),
    (re.compile(r"^anchor_good_disco$|^anchor_rebaseline_f\d+_s\d+$"), "anchor"),
    (re.compile(r"^(baseline_|stmem_offshelf)"), "baseline"),
)


def model_key(name: str) -> Optional[str]:
    """The model key (``e1``, ``anchor``, ``arm_c``, ``arm_m``, ``baseline``, ``context``) of a
    loose name or a registry model / run id; ``None`` when it names none of them.

    Variants that are *not* the entity stay unmapped on purpose: E1 at
    epoch 30 (``own_mc_mse_e30_*``), arm C's beta=0 control
    (``own_cpilot_none_*``), stacks (``own_cmens_*``) -- give those
    ``context`` explicitly if they appear.
    """
    for pattern, key in _MODEL_PATTERNS:
        if pattern.search(str(name)):
            return key
    return _MODEL_ALIASES.get(_norm(name))


def model_style(name: str) -> Style:
    """Fixed style of a model (any name :func:`model_key` understands); ``KeyError`` otherwise."""
    key = model_key(name)
    if key is None:
        raise KeyError(f"{name!r} is not a model with a fixed style; known: {MODEL_ORDER}")
    return MODEL_STYLES[key]


_COHORT_ALIASES = {
    "code15": "CODE-15%", "code": "CODE-15%", "code15pct": "CODE-15%",
    "samitrop": "SaMi-Trop",
    "ptbxl": "PTB-XL", "ptb": "PTB-XL",
    "mimicivecg": "MIMIC-IV-ECG", "mimiciv": "MIMIC-IV-ECG", "mimic": "MIMIC-IV-ECG", "mimicecg": "MIMIC-IV-ECG",
    "redsii": "REDS-II", "reds2": "REDS-II", "reds": "REDS-II",
    "samitrop3": "SaMi-Trop 3", "samitropiii": "SaMi-Trop 3",
    "elsabrasil": "ELSA-Brasil", "elsa": "ELSA-Brasil",
}


def cohort_key(name: str) -> Optional[str]:
    """Canonical cohort name (``CODE-15%``, ``SaMi-Trop``, ``PTB-XL``, ``MIMIC-IV-ECG``, ``REDS-II``,
    ``SaMi-Trop 3``, ``ELSA-Brasil``) of a loose spelling, or ``None``."""
    if name in COHORT_STYLES:
        return name
    return _COHORT_ALIASES.get(_norm(name))


def cohort_style(name: str) -> Style:
    """Fixed style of a cohort or source (any spelling :func:`cohort_key` understands)."""
    key = cohort_key(name)
    if key is None:
        raise KeyError(f"{name!r} is not a cohort with a fixed style; known: {COHORT_ORDER}")
    return COHORT_STYLES[key]


def style(name: str) -> Style:
    """Model or cohort style by name (models first)."""
    if model_key(name) is not None:
        return model_style(name)
    return cohort_style(name)


def colour(name: str) -> str:
    """Fixed colour of a model or cohort."""
    return style(name).colour


# --------------------------------------------------------------------------
# rcParams, figures, saving
# --------------------------------------------------------------------------


RC: dict = {
    "font.family": "sans-serif",
    "font.sans-serif": ["SBN Nimbus Sans", "Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "SBN Nimbus Sans",
    "mathtext.sf": "SBN Nimbus Sans",
    "mathtext.it": "SBN Nimbus Sans:italic",
    "mathtext.bf": "SBN Nimbus Sans:bold",
    "mathtext.cal": "SBN Nimbus Sans:italic",
    "mathtext.fallback": None,
    "font.size": FONT_SIZES["base"],
    "axes.titlesize": FONT_SIZES["title"],
    "axes.labelsize": FONT_SIZES["base"],
    "xtick.labelsize": FONT_SIZES["small"],
    "ytick.labelsize": FONT_SIZES["small"],
    "legend.fontsize": FONT_SIZES["small"],
    "legend.title_fontsize": FONT_SIZES["small"],
    "figure.titlesize": FONT_SIZES["panel"],
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.edgecolor": INK_2,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.axisbelow": True,
    "axes.labelpad": 2.5,
    "axes.titlepad": 4.0,
    "axes.prop_cycle": cycler(color=list(CATEGORICAL)),
    "axes.unicode_minus": True,
    "axes.formatter.use_mathtext": True,
    "grid.color": GRID,
    "grid.linewidth": 0.4,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "lines.markeredgewidth": 0.5,
    "patch.linewidth": 0.5,
    "hatch.linewidth": 0.4,
    "hatch.color": INK_2,
    "errorbar.capsize": 1.5,
    "legend.frameon": False,
    "legend.scatterpoints": 1,
    "legend.numpoints": 1,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.3,
    "legend.columnspacing": 1.0,
    "legend.labelspacing": 0.3,
    "figure.dpi": 150,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.dpi": 300,
    "savefig.facecolor": SURFACE,
    "savefig.pad_inches": 0.02,
    "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
    "figure.constrained_layout.hspace": 0.04,
    "figure.constrained_layout.wspace": 0.04,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "image.cmap": "cividis",
}


#: Family name of the TrueType conversion of Nimbus Sans registered by :func:`ensure_fonts`.
FONT_FAMILY = "SBN Nimbus Sans"
#: Where the system's URW base-35 OpenType faces live (Debian/Ubuntu ``fonts-urw-base35``).
URW_DIRS = (Path("/usr/share/fonts/opentype/urw-base35"), Path("/usr/share/fonts/urw-base35"))
_FACES = ("NimbusSans-Regular", "NimbusSans-Bold", "NimbusSans-Italic", "NimbusSans-BoldItalic")
_FONTS_READY: list[bool] = []


def _otf_to_ttf(src: Path, dst: Path, family: str = FONT_FAMILY) -> None:
    """Convert a CFF-flavoured OpenType face to TrueType outlines (fontTools' otf2ttf recipe), family renamed."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    font = TTFont(str(src))
    order = font.getGlyphOrder()
    gs = font.getGlyphSet()
    glyphs = {}
    for name in order:
        pen = TTGlyphPen(gs)
        gs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyphs[name] = pen.glyph()
    font["loca"] = newTable("loca")
    font["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = glyphs
    del font["CFF "]
    glyf.compile(font)
    hmtx = font["hmtx"]
    for name, g in glyf.glyphs.items():
        if hasattr(g, "xMin"):
            hmtx[name] = (hmtx[name][0], g.xMin)
    font["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for attr in ("maxZones",):
        setattr(maxp, attr, 1)
    for attr in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements",
                 "maxSizeOfInstructions"):
        setattr(maxp, attr, 0)
    maxp.maxComponentElements = max((len(getattr(g, "components", []) or []) for g in glyf.glyphs.values()),
                                    default=0)
    maxp.compile(font)
    post = font["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    font.sfntVersion = "\000\001\000\000"
    style = src.stem.split("-")[-1]
    full = f"{family} {style}" if style.lower() != "regular" else family
    for rec in font["name"].names:
        if rec.nameID in (1, 16):
            rec.string = family
        elif rec.nameID == 4:
            rec.string = full
    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
    font.save(str(tmp))
    os.replace(tmp, dst)


def ensure_fonts() -> bool:
    """Make :data:`FONT_FAMILY` (Nimbus Sans as TrueType) available to matplotlib; idempotent.

    Converts the system's URW OpenType faces once into ``<matplotlib cache>/sbn_fonts``. Returns ``False``
    (and warns) if Nimbus Sans is not installed: figures then fall back to the next ``font.sans-serif`` entry
    and are not fit for submission.
    """
    if _FONTS_READY:
        return _FONTS_READY[0]
    import warnings

    from matplotlib import font_manager

    src_dir = next((d for d in URW_DIRS if (d / f"{_FACES[0]}.otf").exists()), None)
    if src_dir is None:
        warnings.warn("Nimbus Sans (urw-base35) not found: figure text falls back to another face; "
                      "install fonts-urw-base35 before building submission figures")
        _FONTS_READY.append(False)
        return False
    out = Path(matplotlib.get_cachedir()) / "sbn_fonts"
    out.mkdir(parents=True, exist_ok=True)
    for face in _FACES:
        src, dst = src_dir / f"{face}.otf", out / f"{face}.ttf"
        if not src.exists():
            continue
        if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
            _otf_to_ttf(src, dst)
        if not any(Path(f.fname) == dst for f in font_manager.fontManager.ttflist):
            font_manager.fontManager.addfont(str(dst))
    _FONTS_READY.append(True)
    return True


#: Serif family for figures that sit in the text like a diagram (Figure 1): Latin Modern Roman, the face of the
#: compiled paper (LaTeX's default), converted to TrueType like Nimbus Sans.
SERIF_FAMILY = "SBN Latin Modern Roman"
LM_DIRS = (Path("/usr/share/texmf/fonts/opentype/public/lm"),
           Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/lm"))
_SERIF_FACES = ("lmroman10-regular", "lmroman10-bold", "lmroman10-italic")
_SERIF_READY: list[bool] = []


def ensure_serif_fonts() -> bool:
    """Make :data:`SERIF_FAMILY` available to matplotlib; idempotent. ``False`` (with a warning) if Latin Modern
    is not installed: the figure then falls back to matplotlib's generic serif and is not fit for submission."""
    if _SERIF_READY:
        return _SERIF_READY[0]
    import warnings

    from matplotlib import font_manager

    src_dir = next((d for d in LM_DIRS if (d / f"{_SERIF_FACES[0]}.otf").exists()), None)
    if src_dir is None:
        warnings.warn("Latin Modern (lm) not found: serif figure text falls back to another face")
        _SERIF_READY.append(False)
        return False
    out = Path(matplotlib.get_cachedir()) / "sbn_fonts"
    out.mkdir(parents=True, exist_ok=True)
    for face in _SERIF_FACES:
        src, dst = src_dir / f"{face}.otf", out / f"{face}.ttf"
        if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
            _otf_to_ttf(src, dst, SERIF_FAMILY)
        if not any(Path(f.fname) == dst for f in font_manager.fontManager.ttflist):
            font_manager.fontManager.addfont(str(dst))
    _SERIF_READY.append(True)
    return True


def use() -> None:
    """Apply :data:`RC` globally (idempotent). :func:`new_figure` calls it."""
    ensure_fonts()
    plt.rcParams.update(RC)


@contextmanager
def styled() -> Iterator[None]:
    """Context manager applying :data:`RC` only inside the block."""
    ensure_fonts()
    with plt.rc_context(RC):
        yield


def width_cm(width: str | float) -> float:
    """``"single"`` -> 8.4, ``"double"`` -> 17.2, or a width in cm (2-17.2)."""
    if isinstance(width, str):
        if width not in WIDTHS_CM:
            raise ValueError(f"width must be one of {sorted(WIDTHS_CM)} or a number of cm, got {width!r}")
        return WIDTHS_CM[width]
    w = float(width)
    if not 2.0 <= w <= WIDTHS_CM["double"]:
        raise ValueError(f"width {w} cm outside [2, {WIDTHS_CM['double']}]")
    return w


def new_figure(
    width: str | float = "single",
    height_cm: Optional[float] = None,
    *,
    nrows: int = 1,
    ncols: int = 1,
    sharex: bool | str = False,
    sharey: bool | str = False,
    squeeze: bool = True,
    gridspec_kw: Optional[dict] = None,
    subplot_kw: Optional[dict] = None,
):
    """``(fig, axes)`` at the final printed size, constrained layout, house style applied.

    ``width`` is ``"single"`` (8.4 cm), ``"double"`` (17.2 cm) or a number
    of cm; ``height_cm`` defaults to 6 cm per panel row. ``axes`` is as
    :func:`matplotlib.pyplot.subplots` returns it.
    """
    use()
    w = width_cm(width)
    if height_cm is None:
        key = width if isinstance(width, str) else "single"
        height_cm = DEFAULT_ROW_HEIGHT_CM[key] * nrows
    h = float(height_cm)
    if not 1.0 <= h <= MAX_HEIGHT_CM:
        raise ValueError(f"height {h} cm outside [1, {MAX_HEIGHT_CM}]")
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * CM, h * CM), layout="constrained", sharex=sharex,
                             sharey=sharey, squeeze=squeeze, gridspec_kw=gridspec_kw, subplot_kw=subplot_kw)
    return fig, axes


_FIG_NAME = re.compile(r"^[a-z0-9][a-z0-9_\-]*$")


def _check_name(name: str) -> str:
    if not _FIG_NAME.match(str(name)):
        raise ValueError(f"figure name must match {_FIG_NAME.pattern} (no extension), got {name!r}")
    return str(name)


def savefig(
    fig,
    name: str,
    out_dir: Optional[Path | str] = None,
    *,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
    raster_dpi: int = 300,
    close: bool = True,
) -> list[Path]:
    """Write ``<out_dir>/<name>.pdf`` (vector) and ``<name>.png`` (300-dpi preview); return the paths.

    ``out_dir`` defaults to ``paper/figures/``. The figure is saved at its
    declared size (no cropping) with deterministic metadata, then closed.
    ``raster_dpi``: resolution of rasterised artists inside the PDF (dense scatters; 600 meets IOP's line-art
    recommendation).
    """
    name = _check_name(name)
    check_text_sizes(fig)
    out = Path(out_dir) if out_dir is not None else FIG_DIR
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = out / f"{name}.{fmt}"
        if fmt == "pdf":
            meta = {"Creator": "SwissBeatsNet scripts/paper (matplotlib)", "Producer": None, "CreationDate": None,
                    "Title": name}
            fig.savefig(path, format="pdf", metadata=meta, dpi=raster_dpi)
        elif fmt == "png":
            fig.savefig(path, format="png", dpi=dpi, metadata={"Software": None})
        elif fmt == "svg":
            fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
        else:
            raise ValueError(f"unsupported format {fmt!r}; use pdf, png or svg")
        paths.append(path)
    if close:
        plt.close(fig)
    return paths


#: Scale mathtext applies to a superscript or subscript (matplotlib ``SHRINK_FACTOR``): ``$10^{3}$`` at 8 pt
#: draws its exponent at 5.6 pt.
MATHTEXT_SCRIPT_SCALE = 0.7
_MATH_SPAN = re.compile(r"(?<!\\)\$(.+?)(?<!\\)\$", re.S)


def effective_text_size(text: str, fontsize: float) -> float:
    """Smallest glyph size (pt) ``text`` renders at: ``fontsize``, or ``0.7 x fontsize`` per level of mathtext
    super/subscript (``^``/``_`` inside ``$...$``; nested scripts shrink again)."""
    smallest = float(fontsize)
    for span in _MATH_SPAN.findall(text or ""):
        depth = 0
        if "^" in span or "_" in span:
            depth = 1
            # a script inside a script's braces, e.g. 10^{x^{2}}
            if re.search(r"[\^_]\{[^{}]*[\^_]", span):
                depth = 2
        smallest = min(smallest, float(fontsize) * MATHTEXT_SCRIPT_SCALE ** depth)
    return smallest


def check_text_sizes(fig, minimum: float = MIN_TEXT_PT) -> None:
    """Raise ``ValueError`` naming every visible, non-empty text of ``fig`` whose smallest glyph is below
    ``minimum`` pt -- including mathtext super/subscripts (log-axis exponents ``10^{-3}``, ``mV$^2$``), which
    render at 0.7 x the text's font size (:func:`effective_text_size`)."""
    from matplotlib.text import Text

    fig.canvas.draw()  # tick labels exist only once drawn
    small = []
    for t in fig.findobj(Text):
        if not (t.get_visible() and t.get_text().strip()):
            continue
        if t.axes is not None and not t.axes.get_visible():
            continue
        size = effective_text_size(t.get_text(), t.get_fontsize())
        if size < minimum - 1e-6:
            small.append(f"{t.get_text()[:40]!r} ({size:g} pt)")
    if small:
        raise ValueError(f"text below {minimum:g} pt (IOP minimum): " + "; ".join(sorted(set(small))[:20]))


def caption_path(name: str, out_dir: Optional[Path | str] = None) -> Path:
    return (Path(out_dir) if out_dir is not None else FIG_DIR) / f"{_check_name(name)}.caption.md"


def write_caption(
    name: str,
    caption: str,
    *,
    sources: Iterable[str],
    out_dir: Optional[Path | str] = None,
    notes: Optional[str] = None,
) -> Path:
    """Write ``<name>.caption.md`` beside the figure: the caption text and its sources.

    ``sources`` lists where every number in the figure comes from: registry
    ``eval_set``/``metric`` pairs, DECISIONS ids, committed results files, the
    generating script and its output files, or cited papers. At least one
    source is required.
    """
    sources = [str(s) for s in sources]
    if not sources:
        raise ValueError("a caption needs at least one source for its numbers")
    lines = [f"# Figure `{_check_name(name)}`", "", caption.strip(), "", "**Sources.**", ""]
    lines += [f"- {s}" for s in sources]
    if notes:
        lines += ["", "**Notes.**", "", notes.strip()]
    path = caption_path(name, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Axes helpers
# --------------------------------------------------------------------------


def panel_label(ax, label: str, *, fmt: str = "({})", dx_pt: float = -2.0, dy_pt: float = 3.0,
                x: Optional[float] = None, **kw):
    """Put the panel label ``(a)`` above the top-left corner of ``ax`` (10 pt bold).

    Anchored to the axes corner in points, so it sits in the same place on
    every panel regardless of the axes size. With ``x`` (a fraction of the
    containing figure or subfigure, e.g. ``0.0``) the label is placed at that
    horizontal position instead, left-aligned, still level with the axes top:
    use it when long tick labels extend left of the axes.
    """
    from matplotlib.transforms import blended_transform_factory

    fig = ax.figure
    offset = ScaledTranslation(dx_pt / 72.0 if x is None else 0.0, dy_pt / 72.0, fig.dpi_scale_trans)
    params = dict(fontsize=FONT_SIZES["panel"], fontweight="bold", ha="right" if x is None else "left",
                  va="bottom", color=INK)
    params.update(kw)
    if x is None:
        return ax.text(0.0, 1.0, fmt.format(label), transform=ax.transAxes + offset, **params)
    container = ax.get_figure(root=False)
    trans = blended_transform_factory(container.transSubfigure, ax.transAxes) + offset
    return ax.text(x, 1.0, fmt.format(label), transform=trans, **params)


def panel_label_left(ax, label: str, **kw):
    """Panel label ``(a)`` at the left edge of ``ax``'s decorations (tick and axis labels), level with the axes
    top: the position :func:`panel_label` with ``x=0.0`` gives a leftmost panel, for a panel that is not
    leftmost (figure review X8). Call it once the panel is fully drawn (it lays the figure out to measure)."""
    fig = ax.get_figure(root=True)
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer())
    container = ax.get_figure(root=False)
    x = container.transSubfigure.inverted().transform((bb.x0, bb.y0))[0]
    return panel_label(ax, label, x=max(float(x), 0.0), **kw)


def grid(ax, axis: str = "y") -> None:
    """Hairline grid on ``axis`` ('x', 'y' or 'both'), drawn below the data."""
    ax.grid(True, axis=axis, color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


def reference_line(ax, value: float, *, orientation: str = "h", label: Optional[str] = None, **kw):
    """A recessive reference rule (chance AUROC 0.5, zero difference, ...)."""
    params = dict(color=BASELINE_RULE, linewidth=0.6, linestyle=(0, (3, 2)), zorder=0.5)
    params.update(kw)
    fn = ax.axhline if orientation == "h" else ax.axvline
    return fn(value, label=label, **params)


def registered_rule(ax, value: float, *, orientation: str = "h", xmin: float = 0.0, xmax: float = 1.0,
                    label: Optional[str] = None, **kw):
    """A registered threshold (pre-registration bound): a solid ``INK_2`` hairline, darker than a chance rule.

    ``xmin``/``xmax`` (axes fraction) limit it to one category slot. Label it in the panel ("registered ...").
    """
    params = dict(color=INK_2, linewidth=0.9, linestyle="-", zorder=1.0)
    params.update(kw)
    if orientation == "h":
        return ax.axhline(value, xmin=xmin, xmax=xmax, label=label, **params)
    return ax.axvline(value, ymin=xmin, ymax=xmax, label=label, **params)


def registered_band(ax, lo: float, hi: float, x0: float, x1: float, **kw):
    """A registered tolerance as a flat grey rectangle: data y ``lo``..``hi`` by data x ``x0``..``x1``."""
    from matplotlib.patches import Rectangle

    params = dict(facecolor=GRID, edgecolor=INK_2, linewidth=0.5, zorder=0.6)
    params.update(kw)
    return ax.add_patch(Rectangle((x0, lo), x1 - x0, hi - lo, **params))


def pointrange(ax, x, y, lo, hi, *, entity: Optional[str] = None, orientation: str = "v", **kw):
    """Point estimates with interval whiskers (registry ``value``, ``ci_low``, ``ci_high``).

    ``entity`` picks the fixed colour and marker of a model or cohort.
    ``orientation`` 'v' draws vertical whiskers at positions ``x``; 'h'
    draws horizontal whiskers (``x`` are then the values, ``y`` positions).
    """
    x, y, lo, hi = (np.asarray(v, dtype=float) for v in (x, y, lo, hi))
    params: dict = dict(linestyle="none", elinewidth=0.8, capsize=1.5, markersize=4.0, markeredgewidth=0.5)
    if entity is not None:
        st = style(entity)
        params.update(color=st.colour, marker=st.marker, label=st.label, markeredgecolor=st.edge)
    params.update(kw)
    if orientation == "v":
        return ax.errorbar(x, y, yerr=np.vstack([y - lo, hi - y]), **params)
    return ax.errorbar(x, y, xerr=np.vstack([x - lo, hi - x]), **params)


# --------------------------------------------------------------------------
# Palette validation (port of the repository's data-visualisation checks)
# --------------------------------------------------------------------------

#: Machado, Oliveira & Fernandes (2009) dichromacy transforms at severity 1.0, linear RGB.
_MACHADO = {
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]]),
}
#: OKLab distance x100: colour-blind target / floor, and the normal-vision floor.
CVD_TARGET, CVD_FLOOR, NORMAL_FLOOR = 8.0, 6.0, 15.0


def _linear_rgb(hex_colour: str) -> np.ndarray:
    h = to_hex(hex_colour).lstrip("#")
    c = np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _oklab(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb
    lms = np.cbrt(np.array([
        0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
        0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
        0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b,
    ]))
    l, m, s = lms
    return np.array([
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ])


def delta_e(a: str, b: str, kind: Optional[str] = None) -> float:
    """OKLab distance x100 between two colours, optionally under simulated ``protan``/``deutan``/``tritan``."""
    ra, rb = _linear_rgb(a), _linear_rgb(b)
    if kind is not None:
        m = _MACHADO[kind]
        ra, rb = np.clip(m @ ra, 0, 1), np.clip(m @ rb, 0, 1)
    return float(100.0 * np.linalg.norm(_oklab(ra) - _oklab(rb)))


def lightness(c: str) -> float:
    """CIE L* (0-100) of a colour: its grey level in a greyscale print."""
    r, g, b = _linear_rgb(c)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return float(116.0 * y ** (1.0 / 3.0) - 16.0 if y > 216.0 / 24389.0 else y * 24389.0 / 27.0)


def contrast_ratio(a: str, b: str = SURFACE) -> float:
    """WCAG contrast ratio of two colours (default: against the white page)."""
    def lum(c):
        r, g, b_ = _linear_rgb(c)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b_
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return float((hi + 0.05) / (lo + 0.05))


@dataclass(frozen=True)
class PaletteReport:
    ok: bool
    worst_cvd: float
    worst_cvd_pair: tuple[str, str]
    worst_normal: float
    worst_normal_pair: tuple[str, str]
    pairs: str


def validate_palette(colours: Sequence[str], *, pairs: str = "adjacent") -> PaletteReport:
    """Colour-blind and normal-vision separation of a categorical palette.

    ``pairs`` 'adjacent' (bars, lines in legend order) or 'all' (scatter,
    overlapping distributions). ``ok`` when the worst protan/deutan pair
    clears :data:`CVD_TARGET` and the worst unsimulated pair clears
    :data:`NORMAL_FLOOR`.
    """
    cols = [to_hex(c) for c in colours]
    if pairs == "all":
        pl = list(itertools.combinations(range(len(cols)), 2))
    elif pairs == "adjacent":
        pl = [(i, i + 1) for i in range(len(cols) - 1)]
    else:
        raise ValueError("pairs must be 'adjacent' or 'all'")
    if not pl:
        return PaletteReport(True, float("inf"), ("", ""), float("inf"), ("", ""), pairs)
    cvd = min((min(delta_e(cols[i], cols[j], k) for k in ("protan", "deutan")), (cols[i], cols[j]))
              for i, j in pl)
    nor = min((delta_e(cols[i], cols[j]), (cols[i], cols[j])) for i, j in pl)
    return PaletteReport(cvd[0] >= CVD_TARGET and nor[0] >= NORMAL_FLOOR, cvd[0], cvd[1], nor[0], nor[1], pairs)


__all__ = [
    "BASELINE_RULE", "CATEGORICAL", "CLASS_COLOURS", "CM", "COHORT_ORDER", "COHORT_STYLES", "DIVERGING_CMAP",
    "ENTRY_COLOUR", "FIG_DIR", "FONT_FAMILY", "FONT_SIZES", "MAX_MAIN_HEIGHT_CM", "MIN_TEXT_PT",
    "check_text_sizes", "effective_text_size", "ensure_fonts", "highlight_kw", "internal_style", "INTERNAL_LABELS",
    "lightness", "panel_label_left", "plain_log_formatter", "GRID", "INK", "INK_2", "INTERVALS", "MODEL_ORDER", "MODEL_STYLES",
    "MUTED", "entry_kw", "registered_band", "registered_rule",
    "PRETRAINING_SOURCES", "RC", "SEQUENTIAL_STEPS", "SURFACE", "Style", "TEST_COHORTS", "TRAINING_SOURCES",
    "WIDTHS_CM", "caption_path", "cohort_key", "cohort_style", "colour", "contrast_ratio", "delta_e", "grid",
    "model_key", "model_style", "new_figure", "panel_label", "pointrange", "reference_line", "savefig",
    "sequential_cmap", "style", "styled", "use", "validate_palette", "width_cm", "write_caption",
]
