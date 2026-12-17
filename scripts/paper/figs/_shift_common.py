"""Shared helpers of the S9.shift figures (fig_dataset_profile, fig_signal_fingerprints, fig_shift).

Registry access: every number a reader can read off these figures is an S9.shift
registry row (``scripts.experiments.register_analysis``), read once per figure
through :class:`ShiftRows`, which keeps only the rows that
:func:`src.eval.registry.paper_ready` admits (``include_analysis=True``: corpus
statistics of model ``dataset`` under the S9 exemption, every other row under
rule 5 -- three seeds, intervals, nothing provisional). A statistic that is not
registered, or not paper-ready, is not drawn (``None`` propagates to a skipped
mark). Distributional inputs (spectra, the
2-D embedding, age histograms) come from the analysis outputs of
``scripts/experiments/dataset_shift.py`` or from ``data/cache/metadata.parquet``;
each caption names them.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from scripts.paper import figstyle as fs

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_REPO = REPO_ROOT / "results" / "experiments" / "dataset_shift"
DRIVER = "scripts/experiments/dataset_shift.py"
STREAM = "shift"
#: Model id of the summary-view probes (driver SUMMARY_PROBE_MODEL): one row per probe seed.
SUMMARY_PROBE_MODEL = "probe_logistic_summary"

#: The signal-subset cells (driver PLAN) in display order, with labels and fixed cohort identity.
CELLS = (
    "CODE-15%|7.3s|neg",
    "CODE-15%|10.2s|neg",
    "CODE-15%|7.3s|pos",
    "CODE-15%|10.2s|pos",
    "SaMi-Trop|7.3s",
    "SaMi-Trop|10.2s",
    "PTB-XL|10s",
)
#: Cell names in figure text: no abbreviations (figure review DP-1).
CELL_LABEL = {
    "CODE-15%|7.3s|neg": "CODE-15% negatives, 7.3 s",
    "CODE-15%|10.2s|neg": "CODE-15% negatives, 10.2 s",
    "CODE-15%|7.3s|pos": "CODE-15% positives, 7.3 s",
    "CODE-15%|10.2s|pos": "CODE-15% positives, 10.2 s",
    "SaMi-Trop|7.3s": "SaMi-Trop 7.3 s",
    "SaMi-Trop|10.2s": "SaMi-Trop 10.2 s",
    "PTB-XL|10s": "PTB-XL 10 s",
}


def cell_registry_key(cell: str) -> str:
    """``CODE-15%|7.3s|neg`` -> ``CODE-15%.7.3s.neg`` (the driver's ``DS.cell_key``)."""
    return cell.replace("|", ".")


def cell_source(cell: str) -> str:
    return cell.split("|")[0]


def cell_is_positive(cell: str) -> bool:
    src = cell_source(cell)
    return cell.endswith("|pos") or src == "SaMi-Trop"


def cell_linestyle(cell: str):
    """7.3 s format dashed, 10.2 s / 10 s solid (format is a secondary encoding; colour = source)."""
    return (0, (3.0, 1.6)) if "|7.3s" in cell else "-"


def cell_marker_kw(cell: str, size: float = 4.0) -> dict:
    """Marker of a cell: the source's colour and marker; hollow for negatives, filled for positives."""
    st = fs.cohort_style(cell_source(cell))
    filled = cell_is_positive(cell)
    return dict(marker=st.marker, markersize=size, color=st.colour,
                markerfacecolor=st.colour if filled else fs.SURFACE, markeredgecolor=st.colour,
                markeredgewidth=0.8)


@dataclass(frozen=True)
class Value:
    value: float
    lo: Optional[float]
    hi: Optional[float]
    row: dict

    @property
    def has_ci(self) -> bool:
        return self.lo is not None and self.hi is not None


class ShiftRows:
    """The paper-ready, newest-config S9.shift rows, indexed by (eval_set, metric, model, split, seed).

    ``paper=True`` (default) filters the rows through ``paper_ready(rows, include_analysis=True)``; the S9
    corpus-statistic exemption it applies is subject to the DECISIONS.md entry named in its docstring.
    ``paper=False`` reads every newest-config row (diagnostics only, never for a figure).
    """

    def __init__(self, registry_path: Optional[Path] = None, *, paper: bool = True) -> None:
        from scripts.experiments.register_analysis import read_rows
        from src.eval import registry as REG

        rows = read_rows(stream=STREAM, registry_path=registry_path)
        if paper:
            ready = REG.paper_ready(rows, include_analysis=True)
            keep = {id(r) for group in ready.values() for r in group}
            rows = [r for r in rows if id(r) in keep]
        # one row per (eval_set, metric, model, split, seed): the newest
        newest: dict[tuple, dict] = {}
        for r in rows:
            k = (r["eval_set"], r["metric"], r["model"], r["split"], int(r["seed"]))
            if k not in newest or str(r["timestamp"]) >= str(newest[k]["timestamp"]):
                newest[k] = r
        self.rows = list(newest.values())
        self.index: dict[tuple, dict] = dict(newest)
        self.by_key: dict[tuple, list[dict]] = defaultdict(list)
        for r in self.rows:
            self.by_key[(r["eval_set"], r["metric"])].append(r)

    @staticmethod
    def eval_set(key: str) -> str:
        return f"S9.{STREAM}:{key}"

    def get(self, key: str, metric: str, *, model: str = "dataset", split: str = "all",
            seed: int = 0) -> Optional[Value]:
        r = self.index.get((self.eval_set(key), metric, model, split, int(seed)))
        if r is None or r.get("value") is None:
            return None
        return Value(float(r["value"]), _f(r.get("ci_low")), _f(r.get("ci_high")), r)

    def seed_mean(self, key: str, metric: str, *, model: str = SUMMARY_PROBE_MODEL,
                  split: str = "all") -> Optional[Value]:
        """Mean over the seed rows of one (model, split) statistic, with the mean of their 95% limits.

        For the probe statistics registered once per probe seed; ``None`` if no seed row is drawn.
        """
        rows = [r for r in self.by_key.get((self.eval_set(key), metric), [])
                if r["model"] == model and r["split"] == split and r.get("value") is not None]
        if not rows:
            return None
        lo = [_f(r.get("ci_low")) for r in rows]
        hi = [_f(r.get("ci_high")) for r in rows]
        ok = all(v is not None for v in lo + hi)
        return Value(float(np.mean([float(r["value"]) for r in rows])),
                     float(np.mean(lo)) if ok else None, float(np.mean(hi)) if ok else None, rows[0])

    def pooled(self, key: str, metric: str, *, models: Optional[Iterable[str]] = None,
               split_prefix: Optional[str] = None) -> Optional[dict]:
        """Mean, min and max over every (model, split, seed) row of a statistic (optionally only ``models``).

        For the fold-encoder statistics: one row per reporting fold x seed.
        Returns ``{"mean", "min", "max", "n"}`` or ``None``.
        """
        rows = self.by_key.get((self.eval_set(key), metric), [])
        if models is not None:
            ms = set(models)
            rows = [r for r in rows if r["model"] in ms]
        if split_prefix is not None:
            rows = [r for r in rows if str(r["split"]).startswith(split_prefix)]
        vals = np.array([float(r["value"]) for r in rows if r.get("value") is not None])
        if vals.size == 0:
            return None
        return {"mean": float(vals.mean()), "min": float(vals.min()), "max": float(vals.max()), "n": int(vals.size)}


def _f(x) -> Optional[float]:
    return None if x is None else float(x)


def errorbar_h(ax, y: float, v: Optional[Value], *, scale: float = 1.0, **kw) -> None:
    """One horizontal point-range at row ``y`` (nothing if the statistic is not registered)."""
    if v is None:
        return
    x = v.value * scale
    if v.has_ci:
        lo, hi = v.lo * scale, v.hi * scale
        ax.errorbar([x], [y], xerr=[[max(x - lo, 0.0)], [max(hi - x, 0.0)]], linestyle="none", elinewidth=0.8,
                    capsize=1.5, **kw)
    else:
        ax.plot([x], [y], linestyle="none", **kw)


def sources_line(keys: Iterable[str], metric_note: str = "") -> str:
    ks = sorted(set(keys))
    return "registry `S9.shift:` " + ", ".join(f"`{k}`" for k in ks) + (f" ({metric_note})" if metric_note else "")
