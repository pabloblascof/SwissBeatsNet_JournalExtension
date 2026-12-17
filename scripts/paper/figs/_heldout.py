"""Held-out runs and registered thresholds for the figures (``fig_field``, ``fig_registered``, ``fig_design``,
``fig_challenge_design``). Not a generator (leading underscore).

* Organiser-scored registered runs: registry rows of task ``S7.5`` (``scripts/paper/ingest_heldout.py``):
  F32, the registered model (``registered_model_v2c``, run ``heldout_F32``, registration-v2), and the second
  registered run, demographics only (``registered_demographics_v3``, registration-v3). A run with no row is
  ``{}``: nothing is drawn for it.
* Entry 2813's published scores: rows of task ``external_published`` whose notes name ``submission=2813``
  (D-044/D-045).
* Registered thresholds: parsed from ``docs/registrations/REGISTRATION_v2.md`` section 7 (P-1's AUROC bound, P-2's
  per-cohort and mean tolerances), never typed here.

Single runs carry no interval (the organisers return one value per cohort).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

from src.eval import registry as R

REPO_ROOT = Path(__file__).resolve().parents[3]
REGISTRATION_V2 = REPO_ROOT / "docs" / "registrations" / "REGISTRATION_v2.md"

F32_MODEL, F32_RUN = "registered_model_v2c", "heldout_F32"
DEMOGRAPHICS_MODEL = "registered_demographics_v3"
ANCHOR_SUBMISSION = "2813"
HELDOUT_TASK = "S7.5"
#: (registry eval_set, display name) of the three hidden test cohorts.
COHORTS = (("REDS-II", "REDS-II"), ("SaMi-Trop_3", "SaMi-Trop 3"), ("ELSA-Brasil", "ELSA-Brasil"))


@lru_cache(maxsize=1)
def _rows() -> tuple:
    """The registry rows the held-out figures read: task S7.5 runs and 2813's published rows."""
    keep = []
    for r in R.read():
        notes = r.get("notes") or ""
        if f"task={HELDOUT_TASK} " in notes + " " or _is_2813(notes):
            keep.append(r)
    return tuple(keep)


def _is_2813(notes: str) -> bool:
    return "task=external_published" in notes and f"submission={ANCHOR_SUBMISSION} " in notes + " "


def clear_cache() -> None:
    _rows.cache_clear()


def _newest(rows: list[dict]) -> dict[tuple[str, str], float]:
    best: dict[tuple[str, str], dict] = {}
    for r in rows:
        k = (r["eval_set"], r["metric"])
        if k not in best or str(r["timestamp"]) >= str(best[k]["timestamp"]):
            best[k] = r
    return {k: float(r["value"]) for k, r in best.items() if r.get("value") is not None}


def heldout(model: str, split: str = "external_test", rows: Optional[tuple] = None) -> dict[tuple[str, str], float]:
    """``{(eval_set, metric): value}`` of an organiser-scored registered run (task S7.5); ``{}`` if absent."""
    rows = _rows() if rows is None else rows
    sel = [r for r in rows if r.get("model") == model and r.get("split") == split
           and f"task={HELDOUT_TASK} " in (r.get("notes") or "") + " "]
    return _newest(sel)


def published_2813(split: str = "external_test", rows: Optional[tuple] = None) -> dict[tuple[str, str], float]:
    """``{(eval_set, metric): value}`` of entry 2813's published scores (organisers' results file)."""
    rows = _rows() if rows is None else rows
    return _newest([r for r in rows if _is_2813(r.get("notes") or "") and r.get("split") == split])


def f32(split: str = "external_test") -> dict[tuple[str, str], float]:
    return heldout(F32_MODEL, split)


def demographics(split: str = "external_test") -> dict[tuple[str, str], float]:
    return heldout(DEMOGRAPHICS_MODEL, split)


def registration_section(path: Path = REGISTRATION_V2, number: int = 7) -> str:
    text = Path(path).read_text(encoding="utf-8")
    m = re.search(rf"^## {number}\.(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    if not m:
        raise ValueError(f"{path}: no section {number}")
    return m.group(0)


def registered_thresholds(path: Path = REGISTRATION_V2) -> dict[str, float]:
    """P-2's per-cohort and mean TPR@5% tolerances and P-1's ELSA-Brasil AUROC bound, from section 7.

    Raises ``ValueError`` if the frozen text no longer states them (a figure never invents a threshold).
    """
    sec = registration_section(path, 7)
    pats = {
        "tol_cohort": r"per-cohort TPR@5% falls within ±\s*([0-9.]+) of 2813",
        "tol_mean": r"three-cohort mean falls within ±\s*([0-9.]+)",
        "auroc_bound": r"ELSA-Brasil AUROC < ([0-9.]+)\.",
    }
    out = {}
    for key, pat in pats.items():
        m = re.search(pat, sec)
        if not m:
            raise ValueError(f"registered threshold {key!r} not found in {path} section 7")
        out[key] = float(m.group(1))
    return out


__all__ = ["COHORTS", "DEMOGRAPHICS_MODEL", "F32_MODEL", "F32_RUN", "REGISTRATION_V2", "clear_cache",
           "demographics", "f32", "heldout", "published_2813", "registered_thresholds", "registration_section"]
