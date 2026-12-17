"""Registry access for the S9.biases figures (``fig_label_policies``, ``fig_confounding``, ``fig_subgroups``).

Not a generator (leading underscore). Every number a figure draws comes from
``results/registry.jsonl`` through :mod:`scripts.experiments.register_analysis`
(``read_rows``, newest ``config_sha`` only) or :func:`src.eval.registry.read`
for the S6.2 rows; nothing is recomputed here. A statistic that is not
registered returns ``None`` and is not drawn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np

from scripts.experiments.register_analysis import read_rows
from src.eval import registry as R

STREAM = "biases"
POOLED = "outer_pooled"
#: Registry model ids of the pooled S9.biases model rows, by figstyle model key.
MODEL_IDS = {
    "e1": "own_mc_mse_per_lead_b1_f0to4_s0",
    "anchor": "anchor_good_disco",
    "arm_c": "own_cpilot_mse_per_lead_b1_f0to4_s0",
}
POLICIES = ("any_positive", "majority_tie_positive", "exam_level", "majority_tie_negative", "drop_conflicting")
POLICY_LABELS = {
    "any_positive": "any-positive\n(primary)",
    "majority_tie_positive": "majority\n(tie +)",
    "exam_level": "exam-level",
    "majority_tie_negative": "majority\n(tie −)",
    "drop_conflicting": "drop\nconflicting",
}


@dataclass(frozen=True)
class Stat:
    value: float
    lo: float
    hi: float
    n: int  # rows averaged (seeds or runs)
    values: tuple  # the individual row values


@lru_cache(maxsize=1)
def _rows() -> tuple:
    return tuple(read_rows(stream=STREAM))


def _index() -> dict:
    out: dict = {}
    for r in _rows():
        out.setdefault((r["eval_set"], r["metric"], r["model"], r["split"]), []).append(r)
    return out


def eval_set(key: str) -> str:
    return f"S9.{STREAM}:{key}"


def rows(key: str, metric: str, model: str = "dataset", split: str = "all") -> list[dict]:
    return list(_index().get((eval_set(key), metric, model, split), []))


def summary(rs: list[dict]) -> Optional[Stat]:
    """Mean of the rows' values and of their interval bounds (the average per-row interval)."""
    if not rs:
        return None
    v = np.array([r["value"] for r in rs], dtype=float)
    lo = np.array([r["ci_low"] if r.get("ci_low") is not None else np.nan for r in rs], dtype=float)
    hi = np.array([r["ci_high"] if r.get("ci_high") is not None else np.nan for r in rs], dtype=float)
    return Stat(float(v.mean()), float(np.nanmean(lo)) if np.isfinite(lo).any() else float("nan"),
                float(np.nanmean(hi)) if np.isfinite(hi).any() else float("nan"), len(rs), tuple(v.tolist()))


def dataset(key: str, metric: str) -> Optional[Stat]:
    """A corpus statistic (model ``dataset``, split ``all``)."""
    return summary(rows(key, metric))


def pooled(key: str, metric: str, family: str) -> Optional[Stat]:
    """A model statistic pooled over outer folds: mean over the head seeds (>= 3 required)."""
    rs = rows(key, metric, MODEL_IDS[family], POOLED)
    if len({int(r["seed"]) for r in rs}) < 3:
        return None
    return summary(rs)


def per_run(key: str, metric: str, model: str = "anchor_good_disco") -> Optional[Stat]:
    """A statistic registered per (outer fold, head seed): mean over the runs (15 expected)."""
    rs = []
    for k in range(5):
        rs += rows(key, metric, model, f"outer_fold_{k}")
    return summary(rs)


_S62 = re.compile(r"^outer_fold_(\d)_policy_([a-z_]+)$")


@lru_cache(maxsize=1)
def s62_rows() -> tuple:
    """The S6.2 label-policy rows (06 section 3) and the anchor's any-positive rows, eval_set outer_fold_all."""
    out = []
    for r in R.read():
        if r["eval_set"] != "outer_fold_all" or r["metric"] not in ("tpr_at_5", "auroc"):
            continue
        rid = str(r["run_id"])
        m = _S62.match(str(r["split"]))
        if m and rid.startswith("anchor_rebaseline_policy_"):
            out.append(dict(policy=m.group(2), fold=int(m.group(1)), **r))
        elif re.fullmatch(r"anchor_rebaseline_f\d_s\d", rid) and re.fullmatch(r"outer_fold_\d", str(r["split"])):
            out.append(dict(policy="any_positive", fold=int(str(r["split"])[-1]), **r))
    return tuple(out)


def s62(policy: str, metric: str) -> Optional[Stat]:
    """Mean over the 15 registered runs of the policy's own-label ``outer_fold_all`` value (newest row per run)."""
    best: dict = {}
    for r in s62_rows():
        if r["policy"] != policy or r["metric"] != metric:
            continue
        key = r["run_id"]
        if key not in best or str(r["timestamp"]) > str(best[key]["timestamp"]):
            best[key] = r
    return summary(list(best.values()))
