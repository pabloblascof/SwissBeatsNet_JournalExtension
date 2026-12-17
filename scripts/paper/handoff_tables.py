"""S8 -- registry-generated results tables for the paper handoff package.

Writes ``docs/paper_handoff/06_RESULTS_TABLES.md`` and a machine-readable
``06_RESULTS_TABLES.json`` with the same cells. The writer session that drafts
the manuscript reads these instead of the registry. Every number is read from
``results/registry.jsonl`` at generation time (project rule 1); nothing is
typed, estimated or carried over. Re-run whenever the registry grows::

    python -m scripts.paper.handoff_tables
    python -m scripts.paper.handoff_tables --registry other.jsonl --out-dir /tmp/handoff

A *cell* is one configuration on one ``(eval_set, metric)``. A configuration is
identified by its **run_id pattern** (a regex over ``run_id``), not by the
registry key: two run families can share a key (``stmem_offshelf_sep`` registers
``model=stmem_offshelf``), and selecting by run_id keeps them apart. Each cell
reports

* ``mean``   -- arithmetic mean over every pooled row (one row per fold x seed
  [x pretraining encoder]); the same statistic ``scripts/paper/build.py`` prints;
* ``range``  -- ``[min ci_low, max ci_high]`` over those rows (the CI envelope);
* ``pooled`` -- folds x encoders x seeds actually present, and the row count;
* ``n_pos``  -- positives per row (per fold), and their sum over folds when each
  fold has a single value;
* ``status`` -- ``CITABLE`` iff every registry group behind the cell passes
  :func:`src.eval.registry.paper_ready` (>=3 seeds, bootstrap CI on every row,
  nothing provisional), else ``NOT CITABLE`` with the reason. A cell that would
  pool two recorded label policies is blocked (``build.recorded_policies``).

Only splits of the form ``outer_fold_<k>[_suffix]`` pool (reporting folds of the
configuration; suffixes are D-020 variant tags). A suffix naming an inner fold
(``outer_fold_<k>_inner<j>``: selection inside outer fold k's training pool,
e.g. the D-050 own-encoder pilot) is NOT reporting fold k. Anything else is a
selection fold and is dropped and counted.

A table that sets configurations beside a reference compares like with like:
:func:`matched_long_table` restricts each reference cell to exactly the folds
the compared cells pool (its label names them), and the paired tables match
fold and head seed.

The Challenge leaderboard numbers are external and never appear here (see
``docs/journal/PRIOR_ART_2025.md``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.paper.build import MIN_REPLICATES, recorded_policies  # noqa: E402
from scripts.paper.digest import (  # noqa: E402
    FAMILY_LABELS,
    FOUNDATION_MODELS,
    FOUNDATION_TASK,
    JOURNAL_NAME,
    RUN_ID_MODELS,
)
from src.eval.registry import REGISTRY_PATH, git_sha, paper_ready, read, utc_now  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "docs" / "paper_handoff"
MD_NAME = "06_RESULTS_TABLES.md"
JSON_NAME = "06_RESULTS_TABLES.json"

#: Reporting split: ``outer_fold_<k>`` optionally followed by a D-020 variant
#: suffix -- but never one containing ``_inner`` (``outer_fold_0_inner3`` is
#: the D-050 selection split inside fold 0's training pool, not fold 0).
REPORTING = re.compile(r"^outer_fold_(?P<fold>\d+)(?!.*_inner)(?:_.+)?$")
#: Trailing ``_f<fold>_s<seed>`` of every head-fit run_id.
FOLD_SEED = re.compile(r"_f(?P<fold>\d+)_s(?P<seed>\d+)$")
GROUP_KEY = ("model", "objective", "beta", "split", "eval_set", "metric")

NO_ROWS = "no rows yet"

# --------------------------------------------------------------------------
# Column sets
# --------------------------------------------------------------------------

RAW_COLS = [
    ("outer_fold_all", "tpr_at_5"), ("outer_fold_all", "auroc"), ("outer_fold_all", "auprc"),
    ("cohort_code15", "tpr_at_5"),
    ("P2_near_normal", "tpr_at_5"), ("P2_abnormal", "tpr_at_5"), ("P2_gap", "delta_tpr_at_5"),
    ("P2n_near_normal", "tpr_at_5"), ("P2n_abnormal", "tpr_at_5"), ("P2n_gap", "delta_tpr_at_5"),
    ("P3_hard_negatives", "tpr_at_5"), ("P3_easy_negatives", "tpr_at_5"), ("P3_gap", "delta_tpr_at_5"),
    ("P5_worst_group", "tpr_at_5"), ("P5_mean_group", "tpr_at_5"), ("P5_gap", "delta_tpr_at_5"),
    ("P1_worst", "tpr_at_5"),
    ("P4_probe_source", "balanced_accuracy"), ("P4_probe_fs", "balanced_accuracy"),
    ("P4_probe_duration", "balanced_accuracy"),
]
DUR_COLS = [
    ("L2_all", "tpr_at_5"), ("L2_all", "auroc"),
    ("L2_P2_near_normal", "tpr_at_5"), ("L2_P2_abnormal", "tpr_at_5"), ("L2_P2_gap", "delta_tpr_at_5"),
    ("L2_P2n_near_normal", "tpr_at_5"), ("L2_P2n_abnormal", "tpr_at_5"), ("L2_P2n_gap", "delta_tpr_at_5"),
    ("L2_hard", "tpr_at_5"),
    ("DA_outer_fold_all", "tpr_at_5"), ("DA_P2_near_normal", "tpr_at_5"), ("DA_P2_abnormal", "tpr_at_5"),
    ("DA_P2n_near_normal", "tpr_at_5"),
]
#: Compact column set for configuration comparisons that are not the anchor itself.
CORE_COLS = [
    ("outer_fold_all", "tpr_at_5"), ("outer_fold_all", "auroc"),
    ("P2_near_normal", "tpr_at_5"), ("P2_abnormal", "tpr_at_5"), ("P2_gap", "delta_tpr_at_5"),
    ("P2n_near_normal", "tpr_at_5"), ("P3_hard_negatives", "tpr_at_5"), ("P5_worst_group", "tpr_at_5"),
    ("P1_worst", "tpr_at_5"), ("P4_probe_source", "balanced_accuracy"), ("P4_probe_duration", "balanced_accuracy"),
    ("L2_all", "tpr_at_5"), ("L2_P2_near_normal", "tpr_at_5"), ("L2_P2_gap", "delta_tpr_at_5"),
    ("L2_P2n_near_normal", "tpr_at_5"), ("L2_hard", "tpr_at_5"),
    ("DA_outer_fold_all", "tpr_at_5"), ("DA_P2_near_normal", "tpr_at_5"), ("DA_P2n_near_normal", "tpr_at_5"),
]
CORE_KEYS = "CORE columns: " + ", ".join(f"{e}/{m}" for e, m in CORE_COLS)

#: Key metrics for the paired-vs-anchor summary.
PAIRED_COLS = [
    ("outer_fold_all", "tpr_at_5"), ("outer_fold_all", "auroc"), ("P2_near_normal", "tpr_at_5"),
    ("P3_hard_negatives", "tpr_at_5"), ("P5_worst_group", "tpr_at_5"), ("L2_all", "tpr_at_5"),
    ("L2_P2_near_normal", "tpr_at_5"), ("L2_P2n_near_normal", "tpr_at_5"), ("L2_hard", "tpr_at_5"),
]
#: S2.3 probes, in the order the paper discusses them. ``{v}`` is ``cls`` or ``mean``.
REPR_COLS = [
    ("S23_interlead_cosine_{v}", "cosine"),
    ("S23_interlead_cosine_centred_{v}", "cosine"),
    ("S23_lead_specific_share_{v}", "share"),
    ("S23_anisotropy_{v}", "ratio"),
    ("S23_effective_rank_{v}", "rank"),
    ("S23_content_probe_{v}", "auroc"),
    ("S23_content_probe_near_normal_{v}", "auroc"),
    ("S23_content_probe_abnormal_{v}", "auroc"),
    ("S23_lead_identity_probe_{v}", "accuracy"),
    ("S23_rbbb_decodability_v1_{v}", "auroc"),
    ("S23_rbbb_decodability_leadmean_{v}", "auroc"),
]
SUPERSEDED = {"S23_interlead_cosine_cls", "S23_interlead_cosine_mean"}

# --------------------------------------------------------------------------
# Configurations
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """One configuration: rows whose ``run_id`` fullmatches ``run_id`` (and,
    if set, whose ``model`` fullmatches ``model`` and whose fold is in ``folds``)."""

    label: str
    run_id: str
    model: str | None = None
    folds: tuple[int, ...] | None = None
    note: str = ""
    #: Citability at the arm level (``build.arm_level_ready``): the S2.3 rows
    #: of an S4.1 / S4.2 arm have one probe seed per pretrained encoder, so
    #: the >=3 rule counts distinct (encoder, seed) replicates of the pool.
    arm_level: bool = False


ANCHOR = Config("anchor (re-baselined)", r"anchor_rebaseline_f\d+_s\d+")
ANCHOR_F0 = Config("anchor (re-baselined), fold 0", r"anchor_rebaseline_f\d+_s\d+", folds=(0,))
#: Wave 0 reference for the demographic arms (05_EXPERIMENTS.md §11): the
#: anchor's features and head recipe plus age and sex.
ANCHOR_DEMO = Config(FAMILY_LABELS["anchor_demo"], r"anchor_demo_f\d+_s\d+")
#: Wave 0 run families (S4X_DESIGN.md wave 0): L7, N60, CCI and their
#: ``_demo`` variants. ``anchor_demo`` is the demographic arms' reference,
#: not an arm.
WAVE0_FAMILIES = r"(anchor_len\d+(?:_demo)?|anchor_n\d+(?:_demo)?|cci.*)_f\d+_s\d+"

#: D-067: the journal's main model -- the provenance-clean arm C recipe, one
#: encoder per reporting fold (``own_cpilot_mse_per_lead_b1_f<k>_s0``), its
#: head runs ``own_outer_<encoder>_f<k>_s<head seed>`` (fold 0 is the D-050
#: pilot encoder). The inner-protocol runs (``own_inner3_*``) never match.
JOURNAL_ENCODER = r"own_cpilot_mse_per_lead_b1_f\d+_s\d+"
ARM_C = Config(JOURNAL_NAME[0].lower() + JOURNAL_NAME[1:], rf"own_outer_{JOURNAL_ENCODER}_f\d+_s\d+")
#: D-092: the registered single model (`model_v2c`) -- E1 alone: the MIMIC-only MSE encoder continued on each
#: fold's training pool (fold 0: the D-064 pilot encoder), anchor head recipe. Its head runs
#: ``own_outer_own_mc_mse_per_lead_b1_f<k>_s0_f<k>_s<h>``; inner-protocol runs never match.
E1_FINAL = Config("E1 alone (registered model_v2c)", r"own_outer_own_mc_mse_per_lead_b1_f\d+_s0_f\d+_s\d+")
#: The other provenance-clean encoders (D-064, D-066): MIMIC-IV-ECG only, one encoder for every fold.
ARM_M = [Config("arm M (MIMIC-IV-ECG), MSE alignment", r"own_outer_own_m_mse_per_lead_b1_ext_s\d+_f\d+_s\d+"),
         Config("arm M (MIMIC-IV-ECG), β = 0", r"own_outer_own_m_none_per_lead_b0_ext_s\d+_f\d+_s\d+")]
#: S4C final recipe (D-085, D-087; S4C_IMPROVE.md §4): ``e3_cmens_e1`` score-level pseudo-runs -- the E1 (M->C)
#: head's logit averaged with arm M's member (the z-scored mean of its seed-0 and seed-1 heads on seed 0's
#: scale); nothing fitted. The recipe model_v2b carries. Fold 0's E1 member is the D-064 pilot encoder.
S4C_FINAL = Config("S4C final recipe e3_cmens_e1 (model_v2b)", r"own_outer_e3_cmens_e1_f\d+_s\d+")
#: S1.9 provenance-clean frames and patient-cluster intervals (D-058), the
#: L2 P3/P5 rebuilds, and P1 worst: the journal section's headline columns.
S19_COLS = [
    ("L2_P2n_code_near_normal", "tpr_at_5"), ("L2_P2n_code_near_normal", "auroc"),
    ("L2_P2n_code_near_normal_pcb", "tpr_at_5"), ("L2_P2_near_normal_pcb", "tpr_at_5"),
    ("L2_P2n_near_normal_pcb", "tpr_at_5"), ("outer_fold_all_pcb", "tpr_at_5"),
    ("L2_P3_hard_negatives", "tpr_at_5"), ("L2_P3_easy_negatives", "tpr_at_5"), ("L2_P3_gap", "delta_tpr_at_5"),
    ("L2_P5_worst_group", "tpr_at_5"), ("L2_P5_mean_group", "tpr_at_5"),
]

#: S4C (D-074): one analogue per hidden test cohort and their unweighted mean, as the ranked score averages
#: REDS-II, SaMi-Trop 3 and ELSA-Brasil (``src/compass/cohort_frames.py``; the ELSA analogue is S1.9's).
S4C_COLS = [
    ("T3_test_composite", "tpr_at_5"), ("L2_code_hard", "tpr_at_5"), ("L2_sami_hard", "tpr_at_5"),
    ("L2_code_hard", "auroc"), ("L2_sami_hard", "auroc"),
]

BASELINES = [
    Config("S3.1 random ranking", r"baseline_random_f\d+_s\d+"),
    Config("S3.2 age + sex LR", r"baseline_demographics_f\d+_s\d+"),
    Config("S3.2 age + sex + six conduction labels LR", r"baseline_demographics_plus_labels_f\d+_s\d+"),
    Config("S3.3 classical features + GBM", r"baseline_classical_gbm_f\d+_s\d+"),
    Config("S3.4 supervised 1D ResNet", r"baseline_resnet1d_f\d+_s\d+"),
    Config("S3.10 Jidling et al. reference code (as run, D-041)", r"baseline_jidling_ref_f\d+_s\d+"),
] + [Config(f"{FOUNDATION_TASK} {label}", re.escape(model) + r"_f\d+_s\d+")
     for model, label in FOUNDATION_MODELS.items()]  # labels shared with build.py via digest.FOUNDATION_MODELS



def family_of(run_id: str) -> str:
    """Run family: the run_id without its trailing ``_f<k>_s<s>``."""
    return FOLD_SEED.sub("", run_id)


# --------------------------------------------------------------------------
# Registry index and cell statistics
# --------------------------------------------------------------------------


def row_fold(row: dict) -> int | None:
    m = REPORTING.match(row["split"])
    return int(m["fold"]) if m else None


def key_of(row: dict) -> tuple:
    return tuple(row.get(k) for k in GROUP_KEY)


class Index:
    """The registry, indexed by run_id, with per-config caches."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.by_run: dict[str, list[dict]] = defaultdict(list)
        self.dropped_nonreporting = 0
        for r in rows:
            if row_fold(r) is None:
                self.dropped_nonreporting += 1
                continue
            self.by_run[r["run_id"]].append(r)
        self._cache: dict[Config, dict[tuple, list[dict]]] = {}
        # Registry keys shared by more than one run family (e.g. stmem_offshelf_sep).
        fams: dict[tuple, set[str]] = defaultdict(set)
        for r in rows:
            fams[key_of(r)].add(family_of(r["run_id"]))
        self.key_families = {k: v for k, v in fams.items() if len(v) > 1}

    def run_ids(self, pattern: str) -> list[str]:
        rx = re.compile(pattern)
        return sorted(rid for rid in self.by_run if rx.fullmatch(rid))

    def cells(self, cfg: Config) -> dict[tuple, list[dict]]:
        """{(eval_set, metric): rows} for one configuration."""
        if cfg not in self._cache:
            out: dict[tuple, list[dict]] = defaultdict(list)
            mrx = re.compile(cfg.model) if cfg.model else None
            for rid in self.run_ids(cfg.run_id):
                for r in self.by_run[rid]:
                    if mrx and not mrx.fullmatch(str(r["model"])):
                        continue
                    if cfg.folds is not None and row_fold(r) not in cfg.folds:
                        continue
                    out[(r["eval_set"], r["metric"])].append(r)
            self._cache[cfg] = dict(out)
        return self._cache[cfg]

    def get(self, cfg: Config, eval_set: str, metric: str) -> list[dict]:
        return self.cells(cfg).get((eval_set, metric), [])


def _num(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:.3f}" if abs(x) < 100 else f"{x:.1f}"


def summarise(rows: list[dict], index: Index | None = None, *, arm_level: bool = False) -> dict[str, Any]:
    """Statistics and citability of one cell (see module docstring)."""
    if not rows:
        return {"status": NO_ROWS, "citable": False, "n_rows": 0}
    policies = recorded_policies(rows)
    folds = sorted({row_fold(r) for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    encoders = sorted({str(r["model"]) for r in rows})
    vals = [float(r["value"]) for r in rows]
    mean = sum(vals) / len(vals)
    sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else None
    los = [r["ci_low"] for r in rows if r.get("ci_low") is not None]
    his = [r["ci_high"] for r in rows if r.get("ci_high") is not None]
    npos: dict[int, list[int]] = defaultdict(list)
    for r in rows:
        if r.get("n_pos") is not None:
            npos[row_fold(r)].append(int(r["n_pos"]))
    npos_by_fold = {f: sorted(set(v)) for f, v in sorted(npos.items())}

    keys = {key_of(r) for r in rows}
    ready = paper_ready(rows)
    reasons = []
    failing = [k for k in keys if k not in ready]
    if failing:
        grp = defaultdict(list)
        for r in rows:
            grp[key_of(r)].append(r)
        why = set()
        for k in failing:
            g = grp[k]
            if any(r["provisional"] for r in g):
                why.add("provisional")
            if any(r.get("ci_low") is None for r in g):
                why.add("no CI")
            if len({r["seed"] for r in g}) < 3:
                why.add("<3 seeds")
        reasons.append(f"{len(failing)}/{len(keys)} registry groups: " + ", ".join(sorted(why)))
    blocked = len(policies) > 1
    if blocked:
        reasons.append(f"BLOCKED: pools {len(policies)} label policies ({', '.join(sorted(policies))})")
    shared = sorted({f for k in keys for f in (index.key_families.get(k, set()) if index else set())}
                    - {family_of(r["run_id"]) for r in rows})
    if arm_level:
        # The paper build's gate for pooled-arm S2.3 cells (build.arm_level_ready):
        # replicates are (encoder, seed) pairs; CI and provisional rules unchanged.
        reps = {(str(r["model"]), r["seed"]) for r in rows}
        why = set()
        if any(r["provisional"] for r in rows):
            why.add("provisional")
        if any(r.get("ci_low") is None for r in rows):
            why.add("no CI")
        if len(reps) < MIN_REPLICATES:
            why.add(f"{len(reps)} (encoder, seed) replicate(s) < {MIN_REPLICATES}")
        failing = sorted(why)
        reasons = [f"arm level: {', '.join(failing)}"] if failing else []
        if blocked:
            reasons.append(f"BLOCKED: pools {len(policies)} label policies ({', '.join(sorted(policies))})")
    citable = not failing and not blocked
    status = "CITABLE" if citable else "NOT CITABLE (" + "; ".join(reasons) + ")"
    if arm_level and citable:
        n_reps = len({(str(r["model"]), r["seed"]) for r in rows})
        status = f"CITABLE (arm level: {n_reps} encoder x probe-seed replicates)"
    out = {
        "mean": None if blocked else mean,
        "sd": None if blocked else sd,
        "ci_low_min": min(los) if los else None,
        "ci_high_max": max(his) if his else None,
        "n_rows": len(rows),
        "folds": folds,
        "seeds": seeds,
        "n_encoders": len(encoders),
        "n_pos_by_fold": {str(f): v for f, v in npos_by_fold.items()},
        "policies": sorted(policies),
        "citable": citable,
        "status": status,
        "run_ids": sorted({r["run_id"] for r in rows}),
    }
    if shared:
        out["registry_key_shared_with"] = shared
    return out


def pooled_text(s: dict) -> str:
    if not s.get("n_rows"):
        return "—"
    parts = [f"{len(s['folds'])}f"]
    if s["n_encoders"] > 1:
        parts.append(f"{s['n_encoders']}enc")
    parts.append(f"{len(s['seeds'])}s")
    return "×".join(parts) + f" ({s['n_rows']} rows)"


def npos_text(s: dict) -> str:
    by = s.get("n_pos_by_fold") or {}
    if not by:
        return "—"
    flat = sorted({v for vs in by.values() for v in vs})
    txt = str(flat[0]) if len(flat) == 1 else f"{flat[0]}–{flat[-1]}"
    if len(by) > 1 and all(len(v) == 1 for v in by.values()):
        txt += f" (Σ{sum(v[0] for v in by.values())})"
    return txt


def status_text(s: dict) -> str:
    txt = s["status"]
    if s.get("registry_key_shared_with"):
        txt += f"; key shared with {', '.join(s['registry_key_shared_with'])}"
    return txt


# --------------------------------------------------------------------------
# Document model
# --------------------------------------------------------------------------


@dataclass
class Table:
    title: str
    kind: str  # "long" | "perfold" | "paired" | "text" | "custom"
    rows: list[dict] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    text: str = ""
    columns: list[str] = field(default_factory=list)


@dataclass
class Section:
    sid: str
    title: str
    task: str
    keys: str
    pattern: str
    notes: list[str] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)


def long_table(index: Index, title: str, configs: list[Config], cols: list[tuple[str, str]],
               *, skip_empty_configs: bool = False) -> Table:
    """One line per (eval_set, metric, configuration), ordered by column then config,
    so the configurations being compared sit next to each other."""
    t = Table(title, "long")
    present = [c for c in configs if index.cells(c)]
    for c in configs:
        if c not in present and not skip_empty_configs:
            t.missing.append(f"{c.label} (`{c.run_id}`): {NO_ROWS}")
    for es, m in cols:
        for c in present:
            rows = index.get(c, es, m)
            if not rows:
                t.missing.append(f"{c.label}: {es}/{m}")
                continue
            s = summarise(rows, index, arm_level=c.arm_level)
            t.rows.append({"config": c.label, "run_id_pattern": c.run_id, "eval_set": es, "metric": m, **s})
    return t


def all_cols(index: Index, cfg: Config, keep: Callable[[str], bool]) -> list[tuple[str, str]]:
    order = ["outer_fold_all", "cohort_", "P2_", "P2n_", "P3_", "P4_", "P5_", "P1_worst", "P1_", "L2_", "DA_",
             "REP_", "S64_", "S66_", "S23_"]

    def rank(es: str) -> int:
        for i, p in enumerate(order):
            if es.startswith(p):
                return i
        return len(order)

    return sorted((k for k in index.cells(cfg) if keep(k[0])), key=lambda k: (rank(k[0]), k[0], k[1]))


def perfold_table(index: Index, title: str, cfg: Config, cols: list[tuple[str, str]]) -> Table:
    t = Table(title, "perfold")
    for es, m in cols:
        rows = index.get(cfg, es, m)
        entry = {"config": cfg.label, "run_id_pattern": cfg.run_id, "eval_set": es, "metric": m,
                 "pooled": summarise(rows, index), "by_fold": {}}
        for f in sorted({row_fold(r) for r in rows}):
            sub = summarise([r for r in rows if row_fold(r) == f], index)
            sub.pop("run_ids", None)
            entry["by_fold"][str(f)] = sub
        t.rows.append(entry)
    return t


def fold_text(folds: Iterable[int]) -> str:
    fs = sorted(set(folds))
    if len(fs) == 1:
        return f"fold {fs[0]}"
    if fs == list(range(fs[0], fs[-1] + 1)):
        return f"folds {fs[0]}–{fs[-1]}"
    return "folds " + ", ".join(map(str, fs))


def matched_long_table(index: Index, title: str, configs: list[Config], refs: list[Config],
                       cols: list[tuple[str, str]], *, skip_empty_configs: bool = False) -> Table:
    """:func:`long_table` with fold-matched references (like with like).

    For each column, every compared configuration's cell is listed as is;
    then each reference in ``refs`` gets one cell per distinct fold set those
    cells pool, restricted to exactly those folds and labelled with them
    (``anchor (re-baselined), folds 0–4``). A reference that lacks one of the
    folds says so in its status instead of silently pooling fewer.
    """
    t = Table(title, "long")
    present = [c for c in configs if index.cells(c)]
    for c in configs:
        if c not in present and not skip_empty_configs:
            t.missing.append(f"{c.label} (`{c.run_id}`): {NO_ROWS}")
    for es, m in cols:
        foldsets: list[tuple[int, ...]] = []
        for c in present:
            rows = index.get(c, es, m)
            if not rows:
                t.missing.append(f"{c.label}: {es}/{m}")
                continue
            s = summarise(rows, index, arm_level=c.arm_level)
            t.rows.append({"config": c.label, "run_id_pattern": c.run_id, "eval_set": es, "metric": m, **s})
            fs = tuple(sorted({row_fold(r) for r in rows}))
            if fs not in foldsets:
                foldsets.append(fs)
        for ref in refs:
            for fs in foldsets:
                rc = Config(f"{ref.label}, {fold_text(fs)}", ref.run_id, model=ref.model, folds=fs,
                            note=ref.note, arm_level=ref.arm_level)
                rows = index.get(rc, es, m)
                if not rows:
                    t.missing.append(f"{rc.label}: {es}/{m}")
                    continue
                s = summarise(rows, index, arm_level=rc.arm_level)
                lacking = sorted(set(fs) - {row_fold(r) for r in rows})
                if lacking:
                    s["citable"] = False
                    s["status"] = (f"NOT FOLD-MATCHED (reference has no rows on {fold_text(lacking)}); "
                                   + s["status"])
                t.rows.append({"config": rc.label, "run_id_pattern": rc.run_id, "eval_set": es, "metric": m,
                               "fold_matched_reference": True, **s})
    return t


def paired_table(index: Index, title: str, ref: Config, configs: list[Config],
                 cols: list[tuple[str, str]]) -> Table:
    """Paired against ``ref`` on the same (fold, seed): mean difference and wins.
    Derived from registry values only; no interval (the rows carry their own CIs)."""
    t = Table(title, "paired")
    for c in configs:
        if not index.cells(c):
            continue
        for es, m in cols:
            a = {_fs(r["run_id"]): float(r["value"]) for r in index.get(c, es, m)}
            b = {_fs(r["run_id"]): float(r["value"]) for r in index.get(ref, es, m)}
            ks = sorted(k for k in a if k in b and k is not None)
            if not ks:
                continue
            d = [a[k] - b[k] for k in ks]
            t.rows.append({"config": c.label, "reference": ref.label, "eval_set": es, "metric": m,
                           "n_pairs": len(ks), "mean_diff": sum(d) / len(d),
                           "wins": sum(x > 0 for x in d), "ties": sum(x == 0 for x in d),
                           "losses": sum(x < 0 for x in d)})
    return t


def _fs(run_id: str) -> tuple[int, int] | None:
    m = FOLD_SEED.search(run_id)
    return (int(m["fold"]), int(m["seed"])) if m else None


def discover(index: Index, pattern: str, strip: str = r"_f\d+_s\d+$") -> list[str]:
    """Distinct run families whose run_id fullmatches ``pattern``."""
    rx = re.compile(pattern)
    return sorted({re.sub(strip, "", rid) for rid in index.by_run if rx.fullmatch(rid)})


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def sec_anchor(index: Index) -> Section:
    s = Section("1", "Anchor re-baseline", "S0.1 (+ S1.3–S1.6 battery, S2.4 P1, S1.8 L2/DA)",
                "eval_set: outer_fold_all, cohort_code15, P1_*, P2_*, P2n_*, P3_*, P4_probe_*, P5_*, L2_*, DA_*",
                ANCHOR.run_id,
                ["5 outer folds × 3 head seeds, frozen `good_disco` encoder, label policy any_positive (D-025).",
                 "`*_gap` rows are paired-bootstrap TPR@5% differences registered under `delta_tpr_at_5` "
                 "(abnormal − near-normal for P2/P2n; easy − hard for P3; mean − worst for P5).",
                 "`L2_*` = records ≥ 8 s at fixed 2% prevalence; `DA_*` = offset-removed (duration-aware) "
                 "frames (S1.8, D-035). `P1_<corruption>_s<tier>`: `delta_tpr_at_5` is clean − corrupted "
                 "(up is worse); `P1_worst` is the lowest corrupted TPR@5% on the P1 subsample."])
    keep = lambda es: not es.startswith(("P1_", "REP_", "S64_", "S66_", "S23_")) or es == "P1_worst"
    s.tables.append(long_table(index, "Pooled over folds and seeds (raw battery, L2, DA)", [ANCHOR],
                               all_cols(index, ANCHOR, keep)))
    p1 = all_cols(index, ANCHOR, lambda es: es.startswith("P1_") and es != "P1_worst")
    s.tables.append(long_table(index, "P1 acquisition corruptions per corruption and tier", [ANCHOR], p1))
    s.tables.append(perfold_table(index, "Per fold (mean over 3 seeds per fold; pooled column = all 15 runs)",
                                  ANCHOR, all_cols(index, ANCHOR, keep)))
    return s


def journal_repr_models(index: Index) -> list[str]:
    """Arm C encoders with S2.3 rows (one per reporting fold)."""
    rx = re.compile(JOURNAL_ENCODER)
    return sorted({str(r["model"]) for rid in index.run_ids(r"repr\d*_.+") for r in index.by_run[rid]
                   if rx.fullmatch(str(r["model"]))})


def sec_journal(index: Index) -> Section:
    """D-067: the journal model (arm C) beside the anchor, on every frame the anchor has (plus S1.9)."""
    s = Section("1b", "Journal model: arm C (provenance-clean) beside the anchor",
                "D-067 (D-048, D-050, D-064, D-066); S0.1 battery, S1.8, S1.9, S2.4 P1, S0.6, S6.4, S6.6, S2.3",
                "every eval_set the anchor has, plus the S1.9 frames (L2_P2n_code_near_normal, *_pcb, L2_P3_*, "
                "L2_P5_*)", ARM_C.run_id,
                ["D-067 (author decision): the journal's main model and the single-shot container use the "
                 "provenance-clean arm C recipe -- ST-MEM ViT-B per-lead MM-MAE, random initialisation, MSE "
                 "alignment, 300 epochs, pretrained on each reporting fold's training pool only (fold 0: the D-050 "
                 "pilot encoder; folds 1-4: D-064). It replaces `good_disco` because `good_disco`'s pretraining "
                 "corpus cannot be established (D-047), not because it scores higher: the comparison below is "
                 "one of parity. `anchor (re-baselined)` is the CinC entry 2813's frozen `good_disco` with the "
                 "re-baselined head recipe and stays as the reference.",
                 "Pooling: arm C has one encoder per fold, so a cell pools 5 fold encoders × 3 head seeds "
                 "(`5f×5enc×3s` = 15 rows); every registry group behind it is one (encoder, fold) with 3 head "
                 "seeds, exactly like the anchor's (fold, head seed) runs. One pretraining seed per fold: "
                 "pretraining-seed variance is not in these intervals.",
                 "Arm C carries no label-free-exposure caveat: no reporting-fold record was in its pretraining "
                 "data. The anchor's rows keep the D-047 caveat (rule 11 of 00_README).",
                 "P1 frames sit at ≈19% prevalence: qualitative only (D-052 item 5). The replication control "
                 "is fold 0 × 3 head seeds for both models, as for the anchor (S0.6).",
                 "S1.9 frames (D-058): `L2_P2n_code_near_normal` is the provenance-clean ELSA analogue (CODE-15% "
                 "positives only); `_pcb` sets keep the record-level point and carry a patient-cluster bootstrap "
                 "interval -- cite those intervals for the headline frames.",
                 "S4C frames (D-074): `L2_code_hard` (>= 8 s CODE-15% positives; REDS-II analogue), `L2_sami_hard` "
                 "(>= 8 s SaMi-Trop positives; SaMi-Trop 3 analogue) and `L2_P2n_code_near_normal` (ELSA-Brasil "
                 "analogue), each at 2% against >= 8 s CODE-15% negatives; `T3_test_composite` is their unweighted "
                 "mean, as the ranked test score averages the three cohorts, with a joint-bootstrap interval. It is "
                 "the arm C programme's selection quantity (S4C_IMPROVE.md A2), a ranking device for recipes and not "
                 "a forecast of the hidden score."])
    keep = lambda es: not es.startswith(("P1_", "REP_", "S64_", "S66_", "S23_")) or es == "P1_worst"
    cols = all_cols(index, ARM_C, keep)
    cols += [c for c in all_cols(index, ANCHOR, keep) if c not in cols]
    s.tables.append(long_table(index, "Pooled over folds and seeds: arm C beside the anchor (raw battery, L2, DA, "
                               "S1.9)", [ARM_C, ANCHOR], cols))
    s.tables.append(paired_table(index, "Arm C paired against the anchor (same fold and head seed; derived, no CI)",
                                 ANCHOR, [ARM_C], PAIRED_COLS + S4C_COLS
                                 + [c for c in S19_COLS if c not in PAIRED_COLS]
                                 + [("P1_worst", "tpr_at_5")]))
    p1 = all_cols(index, ANCHOR, lambda es: es.startswith("P1_") and es != "P1_worst")
    s.tables.append(long_table(index, "P1 acquisition corruptions per corruption and tier (≈19% prevalence; "
                               "qualitative only)", [ARM_C, ANCHOR], p1))
    s.tables.append(perfold_table(index, "Arm C per fold (one encoder per fold; mean over 3 head seeds; pooled "
                                  "column = all 15 runs)", ARM_C, all_cols(index, ARM_C, keep)))
    rep = [c for c in all_cols(index, ANCHOR, lambda es: es.startswith("REP_"))]
    s.tables.append(long_table(index, "Replication control (S0.6; fold 0 × 3 head seeds)", [ARM_C, ANCHOR], rep))
    s6 = all_cols(index, ANCHOR, lambda es: es.startswith(("S64_", "S66_")))
    s6 += [c for c in all_cols(index, ARM_C, lambda es: es.startswith(("S64_", "S66_"))) if c not in s6]
    s.tables.append(long_table(index, "Subgroups (S6.4) and utility / calibration (S6.6)", [ARM_C, ANCHOR], s6))
    reprs = [repr_config(index, f"{ARM_C.label}, 5 folds", journal_repr_models(index), folds=None),
             repr_config(index, "anchor good_disco, 5 folds", ["anchor_good_disco"], folds=None)]
    for v in ("cls", "mean"):
        cols_v = [(es.format(v=v), m) for es, m in REPR_COLS]
        t = long_table(index, f"S2.3 representation probes, `{v}` token, five folds (3 probe seeds per fold)",
                       reprs, cols_v, skip_empty_configs=True)
        for row in t.rows:
            if row["eval_set"] in SUPERSEDED:
                row["status"] = "SUPERSEDED (D-034 uncentred) — never cite; registry status: " + row["status"]
                row["citable"] = False
        s.tables.append(t)
    s.tables.append(long_table(index, "Other provenance-clean encoders (arm M, MIMIC-IV-ECG; one encoder for all "
                               "folds) on the headline frames", ARM_M + [ARM_C, ANCHOR],
                               [c for c in CORE_COLS if c[0] != "P1_worst"] + S4C_COLS + S19_COLS,
                               skip_empty_configs=True))
    s.tables.append(long_table(index, "S4C final recipe e3_cmens_e1 (model_v2b; D-087) on the headline frames "
                               "(outer folds 0-4 x 3 head seeds; fold 0's E1 member is the D-064 pilot encoder)",
                               [S4C_FINAL, ARM_C, ANCHOR],
                               [c for c in CORE_COLS if c[0] not in ("P1_worst", "P4_probe_source",
                                                                       "P4_probe_duration")] + S4C_COLS + S19_COLS,
                               skip_empty_configs=True))
    for ref in (ARM_C, ANCHOR):
        s.tables.append(paired_table(index, f"S4C final recipe paired against {ref.label} (same fold and head seed; "
                                     "derived, no CI; fold-clustered intervals in "
                                     "results/experiments/s4c_final_confirmation.md)", ref, [S4C_FINAL],
                                     PAIRED_COLS + S4C_COLS + [c for c in S19_COLS if c not in PAIRED_COLS]))
    return s


def sec_final(index: Index) -> Section:
    """D-092: the registered single model (E1 alone) beside arm C and the anchor, on the headline frames."""
    s = Section("1c", "Registered model: E1 alone (model_v2c) beside arm C and the anchor",
                "D-084, D-092 (S4C wave A; author drops stacking)", "headline frames incl. S4C and S1.9",
                E1_FINAL.run_id,
                ["D-092: the single-shot model is E1 alone -- one frozen ST-MEM ViT-B per-lead MAE encoder (MSE "
                 "alignment) pretrained on MIMIC-IV-ECG v1.0 only and then continued 60 epochs on the fold's "
                 "training pool, read by the anchor's 12 per-lead heads. E1 was the S4C wave-A tier-1 winner on "
                 "inner fold 3 (D-084); the container's E1-final saw every fold and has no internal held-out number.",
                 "Fold 0's E1 encoder is the D-064 pilot (flagged in results/experiments/s4c_final_confirmation_e1.md; "
                 "folds 1-4 alone agree in direction). Pooling: 5 fold encoders x 3 head seeds = 15 rows per cell.",
                 "Against the anchor this is parity, not superiority (A1 item 3 not met: the L2_hard interval "
                 "includes 0); against arm C it is a gain on the composite and L2_hard (fold-clustered intervals in "
                 "results/experiments/s4c_final_confirmation_e1.md)."])
    cols = [c for c in CORE_COLS if c[0] != "P1_worst"] + S4C_COLS + S19_COLS
    s.tables.append(long_table(index, "Pooled over folds and seeds: E1 alone, arm C and the anchor",
                               [E1_FINAL, ARM_C, ANCHOR], cols, skip_empty_configs=True))
    for ref in (ANCHOR, ARM_C):
        s.tables.append(paired_table(index, f"E1 alone paired against {ref.label} (same fold and head seed; "
                                     "derived, no CI)", ref, [E1_FINAL], PAIRED_COLS + S4C_COLS
                                     + [c for c in S19_COLS if c not in PAIRED_COLS]))
    s.tables.append(perfold_table(index, "E1 alone per fold (mean over 3 head seeds; pooled column = all 15 runs)",
                                  E1_FINAL, cols))
    return s


def sec_replication(index: Index) -> Section:
    s = Section("2", "Replication control", "S0.6", "eval_set: REP_r<r>[_prev2pct], REP_r<r>_P2_*",
                ANCHOR.run_id + " (rows with eval_set REP_*)",
                ["Anchor fold 0 rescored under the Challenge's negative-replication recipe: r = replication "
                 "factor of the negatives; `_prev2pct` = at 2% prevalence. Fold 0 only, 3 seeds."])
    s.tables.append(long_table(index, "Replication control", [ANCHOR],
                               all_cols(index, ANCHOR, lambda es: es.startswith("REP_"))))
    return s


def policy_configs(index: Index) -> list[Config]:
    out = [Config("any_positive (primary; = anchor)", ANCHOR.run_id)]
    for fam in discover(index, r"anchor_rebaseline_policy_.+_f\d+_s\d+"):
        pol = fam.removeprefix("anchor_rebaseline_policy_")
        out.append(Config(pol, re.escape(fam) + r"_f\d+_s\d+"))
    return out


def sec_policy(index: Index) -> Section:
    s = Section("3", "Label-policy sensitivity", "S6.2 (D-012, D-022 addendum, D-025)",
                "split outer_fold_<k>_policy_<policy> (D-020)", r"anchor_rebaseline_policy_<policy>_f\d+_s\d+",
                ["Same encoder and head as the anchor; only the CODE-15% conflicting-label policy changes."])
    cols = [c for c in CORE_COLS if c[0] not in ("P1_worst",)] + [("P2n_gap", "delta_tpr_at_5")]
    s.tables.append(long_table(index, "Policies", policy_configs(index), cols))
    return s


def sec_baselines(index: Index) -> Section:
    s = Section("4", "Baselines vs the anchor", "S3.1–S3.4, S3.10, S3.5 (D-031, D-040, D-041)",
                "eval_set/metric as columns below", "baseline_<name>_f<k>_s<s>, stmem_offshelf*_f<k>_s<s>",
                ["Every configuration on the same frozen folds × 3 seeds (ST-MEM SEP: fold 0 only).",
                 "The random baseline registers no P4 probes and no DA rows by design."])
    cfgs = BASELINES + [ANCHOR]
    s.tables.append(long_table(index, "Raw battery", cfgs, RAW_COLS))
    s.tables.append(long_table(index, "Duration-aware (L2) and offset-removed (DA) frames", cfgs, DUR_COLS))
    s.tables.append(paired_table(index, "Paired against the anchor (same fold and head seed; derived, no CI)",
                                 ANCHOR, BASELINES, PAIRED_COLS))
    return s


# ---- S4.1 / S4.2 ----------------------------------------------------------

_OBJ = re.compile(r"^obj_(?P<arm>.+)_b(?P<beta>[\d.]+)_s(?P<ps>\d+)_f(?P<fold>\d+)_s(?P<hs>\d+)$")
_S42 = re.compile(r"^s42_(?P<arm>adv_\w+?)_w(?P<w>[\d.]+)_s(?P<ps>\d+)_f(?P<fold>\d+)_s(?P<hs>\d+)$")
_LONG = re.compile(r"^long_(?P<name>.+)_s(?P<ps>\d+)_f(?P<fold>\d+)_s(?P<hs>\d+)$")
_ENC_SEED = r"_s\d+_f\d+_s\d+"


def study_configs(index: Index) -> tuple[list[Config], list[Config], list[Config]]:
    """(S4.1 arms, S4.2 arms, long-budget e30 runs), each pooled over pretraining encoders."""
    obj, s42, long = set(), set(), set()
    for rid in index.by_run:
        if m := _OBJ.match(rid):
            obj.add((m["arm"], m["beta"]))
        elif m := _S42.match(rid):
            s42.add((m["arm"], m["w"]))
        elif m := _LONG.match(rid):
            long.add(m["name"])
    order = ["none", "none_joint", "mse_align", "cosine_align", "contrastive_align", "barlow_leads",
             "projector_align", "cross_lead_predictive"]
    rank = lambda a: order.index(a) if a in order else len(order)
    c41 = [Config(f"S4.1 {a} β={b}", rf"obj_{re.escape(a)}_b{re.escape(b)}{_ENC_SEED}")
           for a, b in sorted(obj, key=lambda x: (rank(x[0]), x[0], float(x[1])))]
    c42 = [Config(f"S4.2 {a} w={w}", rf"s42_{re.escape(a)}_w{re.escape(w)}{_ENC_SEED}")
           for a, w in sorted(s42, key=lambda x: (x[0], float(x[1])))]
    cl = [Config(f"e30 long budget: {n} (EXPLORATORY, post-registration)", rf"long_{re.escape(n)}{_ENC_SEED}")
          for n in sorted(long)]
    return c41, c42, cl


def encoder_models(index: Index, cfg: Config) -> list[str]:
    return sorted({str(r["model"]) for rows in index.cells(cfg).values() for r in rows})


def repr_config(index: Index, label: str, models: Iterable[str], folds: tuple[int, ...] | None = (0,),
                arm_level: bool = False) -> Config:
    models = sorted(set(models))
    alt = "|".join(re.escape(m) for m in models) or "(?!)"
    return Config(label, r"repr\d*_.+", model=f"(?:{alt})", folds=folds, arm_level=arm_level)


def sec_study(index: Index) -> Section:
    c41, c42, cl = study_configs(index)
    s = Section("5", "Objective study (S4.1), synthesised-shift adversaries (S4.2), representation (S2.3)",
                "S4.1, S4.2, S2.3 (D-019, D-023, D-024, D-025 addendum, D-034)",
                "head fits: " + CORE_KEYS + "; representation: S23_<probe>_<cls|mean>",
                "obj_<arm>_b<beta>_s<pretrain seed>_f0_s<head seed>; s42_adv_<kind>_w<w>_s<ps>_f0_s<hs>; "
                "long_<name>_s<ps>_f0_s<hs>; repr[2]_<encoder>_f0_s0",
                ["Fold 0 only. Each arm pools 3 pretraining encoders × 3 head seeds (9 runs); `enc` in the pooled "
                 "column counts encoders. Per-encoder registry groups have 3 head seeds, so arm cells are "
                 "CITABLE when every encoder's group is. The 9 runs are not independent (3 pretraining seeds); "
                 "any interval quoted for an arm contrast must be clustered by pretraining seed (DIAGNOSIS.md "
                 "S4.1 caveat).",
                 "The anchor row here is the anchor's fold 0 (3 head seeds) — the like-for-like reference.",
                 "e30 long-budget runs were registered after `registration-v1` and are EXPLORATORY (D-025 §3).",
                 "S2.3: `S23_interlead_cosine_{cls,mean}` is the UNCENTRED cosine and is SUPERSEDED by D-034 "
                 "(dominated by the shared offset); cite `S23_interlead_cosine_centred_*`, "
                 "`S23_lead_specific_share_*` and `S23_anisotropy_*` for lead geometry. Representation rows are "
                 "registered with one probe seed per pretrained encoder, so each per-encoder registry group fails "
                 "paper_ready; for an S4.1 / S4.2 arm the unit of replication is the pretraining run, so these "
                 "cells are gated at the ARM level exactly as `paper/tables/representation.tex` is "
                 "(`scripts/paper/build.py::arm_level_ready`: >= 3 distinct (encoder, seed) replicates, a CI on "
                 "every row, nothing provisional) and say `CITABLE (arm level: ...)` when they pass. S4X and "
                 "fine-tuned encoders keep the per-group gate. The anchor's own representation rows have 3 seeds "
                 "per fold."])
    cfgs = [ANCHOR_F0] + c41 + c42 + cl
    s.tables.append(long_table(index, "Head fits on the battery (fold 0)", cfgs, CORE_COLS))

    reprs = [repr_config(index, "anchor good_disco, fold 0", ["anchor_good_disco"]),
             repr_config(index, "anchor good_disco, 5 folds", ["anchor_good_disco"], folds=None)]
    for c in c41 + c42 + cl:
        reprs.append(repr_config(index, c.label, encoder_models(index, c), arm_level=True))
    for arm, cfg in s4x_head_configs(index, "anchorhead"):
        reprs.append(repr_config(index, f"S4X {arm}", [m for m in encoder_models(index, cfg) if "_f0_" in m]))
    reprs.append(repr_config(index, "S5.1 fine-tuned encoder ft_k4_lr1e-5 (fold 0)",
                             [m for rid in index.run_ids(r"repr\d*_ft_.+") for m in {str(r["model"]) for r in index.by_run[rid]}]))
    for v in ("cls", "mean"):
        cols = [(es.format(v=v), m) for es, m in REPR_COLS]
        t = long_table(index, f"S2.3 representation probes, `{v}` token (head input is CLS)", reprs, cols,
                       skip_empty_configs=True)
        for row in t.rows:
            if row["eval_set"] in SUPERSEDED:
                row["status"] = "SUPERSEDED (D-034 uncentred) — never cite; registry status: " + row["status"]
                row["citable"] = False
        s.tables.append(t)
    return s


# ---- downstream -------------------------------------------------------------


def downstream_configs(index: Index) -> list[Config]:
    fams = discover(index, r"(improve_.+|ft_.+|tta_.+)_f\d+_s\d+")
    return [Config(FAMILY_LABELS.get(f, f), re.escape(f) + r"_f\d+_s\d+") for f in fams]


def sec_downstream(index: Index) -> Section:
    cfgs = downstream_configs(index)
    ens = discover(index, r".*ens(emble)?.*_f\d+_s\d+")
    s = Section("6", "Downstream programme: head recipes, fine-tuning, TTA, ensembles",
                "S5.1, S5.2, S5.5, S5.3 (D-026, D-028, D-031, D-032)",
                CORE_KEYS, "improve_head_<name>_f<k>_s<s>; ft_<name>_f<k>_s<s>; tta_<source>_f<k>_s<s>",
                ["Head-search candidates were chosen on inner folds; the 43-cell inner-fold search itself is in "
                 "`results/experiments/head_search*.csv`, NOT in the registry, so no search-grid number appears "
                 "here or may be cited.",
                 "Demographics and weighted BCE are shared practice with the 2025 winners and must be credited "
                 "as such if cited (D-028).",
                 "Seed ensembles (S5.3): " + (f"registered families {ens}" if ens else
                                              "no rows yet (D-032 addendum computed them outside the registry; "
                                              "not citable until registered)."),
                 "Families discovered at generation time: " + (", ".join(f"`{c.run_id}`" for c in cfgs) or "none")])
    s.tables.append(long_table(index, "Configurations vs the anchor (5 folds × 3 seeds)", cfgs + [ANCHOR], CORE_COLS))
    s.tables.append(paired_table(index, "Paired against the anchor (same fold and head seed; derived, no CI)",
                                 ANCHOR, cfgs, PAIRED_COLS))
    return s


# ---- wave 0 and S4X -----------------------------------------------------------

S4X_STAGE1_ARMS = ["tjepa", "lejepa", "sigreg", "vshare", "vind", "tcmae", "normpix"]
S4X_CONFIRM_ARMS = ["tcmae", "normpix", "sigreg", "lejepa"]
_S4X = re.compile(r"^s4x_(?P<head>anchorhead|demo)_(?P<arm>[a-z0-9]+)_per_lead_b\d+_f(?P<pf>\d+)_s(?P<ps>\d+)"
                  r"_f(?P<fold>\d+)_s(?P<hs>\d+)$")


def s4x_head_configs(index: Index, head: str) -> list[tuple[str, Config]]:
    arms = sorted({m["arm"] for rid in index.by_run if (m := _S4X.match(rid)) and m["head"] == head})
    return [(a, Config(f"S4X {a} ({head}), fold 0", rf"s4x_{head}_{a}_per_lead_b\d+_f0_s\d+_f0_s\d+")) for a in arms]


def s4x_markdown(registry: Path, arms: list[str], folds: set[int] | None) -> str:
    from scripts.experiments.s4x_report import report

    text = report(arms, "none", registry=registry, folds=folds)
    out = []
    for line in text.splitlines():
        if line.startswith("# "):
            continue
        out.append("#### " + line[3:] if line.startswith("## ") else line)
    return "\n".join(out).strip()


def s4x_coverage(index: Index, arms: list[str]) -> tuple[list[dict], bool]:
    """Runs with an L2_P2_near_normal row per (arm, head type, fold)."""
    have: dict[tuple, set] = defaultdict(set)
    for rid, rows in index.by_run.items():
        m = _S4X.match(rid)
        if not m or not any(r["eval_set"] == "L2_P2_near_normal" for r in rows):
            continue
        have[(m["arm"], m["head"], int(m["fold"]))].add((int(m["ps"]), int(m["hs"])))
    table, complete = [], True
    for arm in ["none"] + arms:
        for head in ("anchorhead", "demo"):
            per = {f: len(have.get((arm, head, f), ())) for f in range(5)}
            complete &= all(v >= 9 for v in per.values())
            table.append({"arm": arm, "head": head, "runs_per_fold": per})
    return table, complete


def sec_wave0_s4x(index: Index, registry: Path) -> Section:
    s = Section("7", "Wave 0 and S4X (stage 1 fold-0 screen; stage 2 five-fold confirmation)",
                "S4X, S1.8 (D-033, D-035, D-037, D-038)",
                CORE_KEYS + "; S4X read-out: L2_P2_near_normal / L2_P2n_near_normal primary, DA_* screen, guards",
                "anchor_{len7,n60}[_demo]_f<k>_s<s>, cci[_len7][_demo]_f<k>_s<s>, anchor_demo_f<k>_s<s> "
                "(reference), s4x_mgc_<variant>_f0_s<s>, "
                "s4x_<anchorhead|demo>_<arm>_per_lead_b0_f<k>_s<ps>_f<k>_s<hs>",
                ["Like with like: every reference row (the anchor; `anchor_demo` for the demographic arms, "
                 "05_EXPERIMENTS.md §11) pools exactly the folds of the cells it is compared with, and its label "
                 "names them. Wave 0 has 5 folds × 3 seeds; MGC fold 0 × 3 seeds; the N60 P1 check fold 0. The "
                 "paired tables match fold and head seed: they, not differences of the pooled means across "
                 "tables, are the wave-0 effect.",
                 "The S4X read-out below is the verbatim output of `scripts/experiments/s4x_report.py` "
                 "(pre-declared rule, S4X_DESIGN.md §3/§3b): paired differences against the `none` control, "
                 "clustered by (fold, pretraining seed). Its means are registry values; its intervals are "
                 "computed by that script from the registry values."])
    w0 = [Config(FAMILY_LABELS.get(f, f), re.escape(f) + r"_f\d+_s\d+") for f in discover(index, WAVE0_FAMILIES)]
    demo = [c for c in w0 if "_demo_f" in c.run_id]
    plain = [c for c in w0 if c not in demo]
    s.tables.append(matched_long_table(index, "Wave 0 vs the anchor (fold-matched)", plain, [ANCHOR], CORE_COLS))
    s.tables.append(matched_long_table(index, "Wave 0 demographic arms vs anchor_demo (fold-matched)", demo,
                                       [ANCHOR_DEMO], CORE_COLS))
    pt = paired_table(index, "Wave 0 paired against its reference (same fold and head seed; derived, no CI)",
                      ANCHOR, plain, PAIRED_COLS)
    pt.rows += paired_table(index, "", ANCHOR_DEMO, demo, PAIRED_COLS).rows
    s.tables.append(pt)
    p1 = [(f"P1_powerline_60_s{t}", m) for t in (1, 2, 3) for m in ("tpr_at_5", "delta_tpr_at_5")]
    s.tables.append(matched_long_table(index, "N60 check: 60 Hz mains corruption (fold-matched)",
                                       [c for c in plain if "n60" in c.run_id], [ANCHOR], p1))
    mgc = [Config(FAMILY_LABELS.get(f, f), re.escape(f) + r"_f\d+_s\d+")
           for f in discover(index, r"s4x_mgc_.+_f\d+_s\d+")]
    s.tables.append(matched_long_table(index, "MGC variants vs the anchor (fold-matched)", mgc, [ANCHOR], CORE_COLS))

    stage1_heads = [c for _, c in s4x_head_configs(index, "anchorhead")] + [c for _, c in s4x_head_configs(index, "demo")]
    s.tables.append(long_table(index, "S4X arms, plain means (fold 0; 3 encoders × 3 head seeds)",
                               stage1_heads, CORE_COLS))
    s.tables.append(Table("S4X stage 1 read-out (fold 0) — `s4x_report --arms "
                          + ",".join(S4X_STAGE1_ARMS) + " --folds 0`", "text",
                          text=s4x_markdown(registry, S4X_STAGE1_ARMS, {0})))
    cov, complete = s4x_coverage(index, S4X_CONFIRM_ARMS)
    flag = ("COMPLETE: every arm and the control have ≥ 9 runs on each of folds 0–4 for both head types."
            if complete else
            "**INCOMPLETE — the five-fold confirmation is still running. The stage-2 verdicts below are NOT "
            "the D-037 stage-2 decision; they are the pre-declared rule applied to whatever folds exist today. "
            "Do not cite them. Regenerate this file when the queue finishes.**")
    cov_t = Table("S4X stage 2 coverage: runs with L2 rows per fold (target 9 = 3 pretraining × 3 head seeds)",
                  "custom", rows=cov, text=flag)
    s.tables.append(cov_t)
    s.tables.append(Table("S4X stage 2 read-out (all folds present) — `s4x_report --arms "
                          + ",".join(S4X_CONFIRM_ARMS) + "`" + ("" if complete else " — INCOMPLETE"), "text",
                          text=(flag + "\n\n" + s4x_markdown(registry, S4X_CONFIRM_ARMS, None))))
    return s


# ---- S6.4 / S6.6 -------------------------------------------------------------


def sec_s6(index: Index) -> Section:
    fams = sorted({family_of(rid) for rid, rows in index.by_run.items()
                   if any(r["eval_set"].startswith(("S64_", "S66_")) for r in rows)})
    labels = {"anchor_rebaseline": "anchor (re-baselined)", "baseline_resnet1d": "S3.4 supervised 1D ResNet",
              "baseline_demographics": "S3.2 age + sex LR"}
    journal = re.compile(rf"own_outer_{JOURNAL_ENCODER}")
    cfgs = [Config(labels.get(f, f), re.escape(f) + r"_f\d+_s\d+") for f in fams if not journal.fullmatch(f)]
    if any(journal.fullmatch(f) for f in fams):
        cfgs.append(ARM_C)  # its five fold encoders are one configuration (D-067)
    order = {"anchor (re-baselined)": 0, ARM_C.label: 1}
    cfgs.sort(key=lambda c: (order.get(c.label, 2), c.label))
    absent = [w for w in ("baseline_jidling_ref", "stmem_offshelf", "stmem_offshelf_anchorband") if w not in fams]
    s = Section("8", "Subgroups (S6.4) and clinical utility / calibration (S6.6)", "S6.4, S6.6",
                "eval_set S64_pos_<stratum> / S64_within_<stratum> (tpr_at_5, auroc); S66_<frame> (nnt, "
                "prevalence_top5), S66_<frame>_raw / _prior (brier, ece)",
                "<family>_f<k>_s<s> rows with eval_set S64_* / S66_*",
                ["`S64_pos_*`: positives of the stratum against all negatives; `S64_within_*`: positives and "
                 "negatives both restricted to the stratum.",
                 "`S66_*_raw`: raw sigmoid probabilities; `_prior`: prior-corrected to 2% prevalence. `nnt` = "
                 "tests per case found in the top 5%. A few `nnt` rows were registered without a CI; those "
                 "cells are NOT CITABLE (listed under the caveats at the end).",
                 "Families with S6 rows at generation time: " + ", ".join(fams),
                 "No S6.4/S6.6 rows yet for: " + (", ".join(absent) or "none")])
    cols: list[tuple[str, str]] = []
    for c in cfgs:
        cols += [k for k in all_cols(index, c, lambda es: es.startswith(("S64_", "S66_"))) if k not in cols]
    s64 = [k for k in cols if k[0].startswith("S64_")]
    s66 = [k for k in cols if k[0].startswith("S66_")]
    s.tables.append(long_table(index, "S6.4 subgroups", cfgs, s64))
    s.tables.append(long_table(index, "S6.6 utility and calibration", cfgs, s66))
    return s


# ---- D-038 selection check -------------------------------------------------


def _arm_stats(index: Index, cfg: Config, es: str) -> dict | None:
    rows = index.get(cfg, es, "tpr_at_5")
    if not rows:
        return None
    s = summarise(rows, index)
    s["ci_low_mean"] = sum(r["ci_low"] for r in rows if r.get("ci_low") is not None) / max(
        1, sum(r.get("ci_low") is not None for r in rows))
    return s


def selection(index: Index, primary: str, guard: str) -> dict[str, Any]:
    """REGISTRATION.md §3 applied with the given primary and P3-type guard.

    A candidate qualifies when its primary CI lower bound exceeds the anchor's
    primary point estimate, its guard mean is not below the anchor's guard CI
    lower bound, and its P5 worst-group mean is not below the anchor's. The CI
    lower bound of a pooled arm is taken two ways: the mean of the per-run
    ``ci_low`` (the convention that reproduces D-038) and the envelope minimum.
    """
    c41, c42, _ = study_configs(index)
    anchor = {k: _arm_stats(index, ANCHOR_F0, es) for k, es in
              (("primary", primary), ("guard", guard), ("p5", "P5_worst_group"))}
    out = {"primary": primary, "guard": guard, "anchor": None, "candidates": [], "qualifiers": {}}
    if not all(anchor.values()):
        out["note"] = NO_ROWS
        return out
    out["anchor"] = {k: {"mean": v["mean"], "ci_low_mean": v["ci_low_mean"], "ci_low_min": v["ci_low_min"],
                         "n_rows": v["n_rows"], "status": v["status"]} for k, v in anchor.items()}
    for conv in ("ci_low_mean", "ci_low_min"):
        out["qualifiers"][conv] = []
    for cfg in c41 + c42:
        st = {k: _arm_stats(index, cfg, es) for k, es in
              (("primary", primary), ("guard", guard), ("p5", "P5_worst_group"))}
        if not all(st.values()):
            out["candidates"].append({"config": cfg.label, "note": NO_ROWS})
            continue
        row = {"config": cfg.label, "run_id_pattern": cfg.run_id, "n_rows": st["primary"]["n_rows"],
               "primary_mean": st["primary"]["mean"], "primary_ci_low_mean": st["primary"]["ci_low_mean"],
               "primary_ci_low_min": st["primary"]["ci_low_min"], "guard_mean": st["guard"]["mean"],
               "p5_mean": st["p5"]["mean"], "status": st["primary"]["status"]}
        for conv in ("ci_low_mean", "ci_low_min"):
            ok = (row[f"primary_{conv}"] > anchor["primary"]["mean"]
                  and row["guard_mean"] >= anchor["guard"][conv]
                  and row["p5_mean"] >= anchor["p5"]["mean"])
            row[f"qualifies_{conv}"] = ok
            if ok:
                out["qualifiers"][conv].append(cfg.label)
        out["candidates"].append(row)
    out["candidates"].sort(key=lambda r: -r.get("primary_ci_low_mean", -1))
    return out


def spearman_d038(index: Index) -> dict[str, Any]:
    """Raw vs L2 near-normal ranking.

    Encoder level (the D-038 population): the anchor plus every S4.1, S4.2 and
    long-budget pretraining encoder, fold 0, split ``outer_fold_0`` exactly, one
    point per (model, objective, beta) = mean over its head seeds. Arm level: the
    19 registered selection candidates pooled over their runs.
    """
    from scipy.stats import spearmanr

    pat = re.compile(r"^(anchor_rebaseline_f0_s\d+|obj_.+|s42_.+|long_.+)$")
    pts: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rid, rows in index.by_run.items():
        if not pat.match(rid):
            continue
        for r in rows:
            if r["split"] == "outer_fold_0" and r["metric"] == "tpr_at_5" and \
                    r["eval_set"] in ("P2_near_normal", "L2_P2_near_normal"):
                pts[(r["model"], r["objective"], r.get("beta"))][r["eval_set"]].append(float(r["value"]))
    both = {k: {e: sum(v) / len(v) for e, v in d.items()} for k, d in pts.items() if len(d) == 2}
    out: dict[str, Any] = {"encoder_level": {"n": len(both)}, "arm_level": {}}
    if len(both) >= 3:
        ks = sorted(both, key=str)
        rho = spearmanr([both[k]["P2_near_normal"] for k in ks], [both[k]["L2_P2_near_normal"] for k in ks]).statistic
        out["encoder_level"]["rho"] = float(rho)
        top = lambda e: [f"{k[0]} / {k[1]} / β={k[2]}" for k in sorted(ks, key=lambda k: -both[k][e])[:5]]
        out["encoder_level"]["top5_raw"] = top("P2_near_normal")
        out["encoder_level"]["top5_L2"] = top("L2_P2_near_normal")
    c41, c42, _ = study_configs(index)
    arms = []
    for cfg in [ANCHOR_F0] + c41 + c42:
        a, b = index.get(cfg, "P2_near_normal", "tpr_at_5"), index.get(cfg, "L2_P2_near_normal", "tpr_at_5")
        if a and b:
            arms.append((cfg.label, sum(r["value"] for r in a) / len(a), sum(r["value"] for r in b) / len(b)))
    out["arm_level"]["n"] = len(arms)
    if len(arms) >= 3:
        out["arm_level"]["rho"] = float(spearmanr([x[1] for x in arms], [x[2] for x in arms]).statistic)
    return out


def sec_selection(index: Index) -> Section:
    s = Section("9", "D-038 selection check (registered rule, raw vs duration-aware primary)",
                "S7.3, S1.8 (REGISTRATION.md §3, D-035, D-038)",
                "primary P2_near_normal or L2_P2_near_normal (tpr_at_5); guard P3_hard_negatives or L2_hard; "
                "P5_worst_group",
                "anchor_rebaseline_f0_s<s>; obj_*_f0_*; s42_*_f0_*",
                ["Candidates as REGISTRATION.md §3: the anchor, the 13 S4.1 arms and the 5 S4.2 arms, fold 0, each "
                 "arm pooled over its 9 runs; the anchor over its 3 fold-0 runs. Long-budget e30 runs are "
                 "excluded (registered after the freeze).",
                 "Rule: candidate primary CI lower bound > anchor primary point estimate; guard mean ≥ anchor "
                 "guard CI lower bound; P5 worst-group mean ≥ anchor P5 mean. The pooled CI lower bound is shown "
                 "two ways: mean of per-run `ci_low` (the convention that reproduces D-038's figures) and the "
                 "envelope minimum (stricter).",
                 "The values in this section are recomputed by this script from registry rows (means, mean of "
                 "ci_low, min of ci_low, Spearman); they are a reproduction of a decision, not new results."])
    sel = {"raw": selection(index, "P2_near_normal", "P3_hard_negatives"),
           "L2": selection(index, "L2_P2_near_normal", "L2_hard")}
    s.tables.append(Table("Selection outcome", "custom", rows=[sel["raw"], sel["L2"]]))
    s.tables.append(Table("Raw vs L2 ranking agreement", "custom", rows=[spearman_d038(index)]))
    return s


def sec_leaderboard(rows: list[dict]) -> Section:
    """Section 10: the organisers' published leaderboard, from the registry's external rows
    (``scripts/paper/ingest_published.py``, D-044): one published value per cell, no CI."""
    import statistics
    from src.eval.registry import is_external

    ext = [r for r in rows if r.get("objective") == "external_published" and is_external(r)]
    s = Section("10", "Published Challenge leaderboard (external, D-044)", "external_published",
                "split external_test / external_validation; eval_set REDS-II, SaMi-Trop_3, ELSA-Brasil, "
                "ranked_test_score; metrics tpr_at_5 (Challenge score), auroc, auprc", "published_<submission id>",
                ["Organisers' official results file (source URL and sha256 in every row's notes). Single "
                 "published values with no CI: a named rule-5 exemption, reachable in the build only via "
                 "`paper_ready(..., include_external=True)`. Quote as published; never place beside an internal "
                 "proxy as if comparable. Accuracy/F-measure are not ingested (D-036)."])
    if not ext:
        s.tables.append(Table("Leaderboard", "text", text="no rows yet -- run `python -m scripts.paper.ingest_published`"))
        return s
    cols = [("external_test", "ranked_test_score", "tpr_at_5", "ranked test"),
            ("external_validation", "REDS-II", "tpr_at_5", "REDS-II val CS"),
            ("external_test", "REDS-II", "tpr_at_5", "REDS-II CS"), ("external_test", "REDS-II", "auroc", "REDS-II AUROC"),
            ("external_test", "SaMi-Trop_3", "tpr_at_5", "SaMi-Trop 3 CS"),
            ("external_test", "SaMi-Trop_3", "auroc", "SaMi-Trop 3 AUROC"),
            ("external_test", "ELSA-Brasil", "tpr_at_5", "ELSA CS"), ("external_test", "ELSA-Brasil", "auroc", "ELSA AUROC")]
    by_run: dict[str, dict] = {}
    for r in ext:
        d = by_run.setdefault(r["run_id"], {"notes": r.get("notes", "")})
        d[(r["split"], r["eval_set"], r["metric"])] = r["value"]

    def note(d: dict, key: str) -> str:
        m = re.search(rf"{key}=(\S+)", d["notes"])
        return m.group(1) if m else ""

    def team(d: dict) -> str:
        m = re.search(r"team=(.*?) submission=", d["notes"])
        return m.group(1) if m else ""

    ranked = sorted((d for d in by_run.values() if note(d, "rank").isdigit()), key=lambda d: int(note(d, "rank")))
    lines = ["| rank | team | submission | " + " | ".join(c[3] for c in cols) + " |", "|---" * (3 + len(cols)) + "|"]
    for d in ranked:
        cells = [f"{d[c[:3]]:.3f}" if c[:3] in d else "—" for c in cols]
        lines.append(f"| {note(d, 'rank')} | {team(d)} | {note(d, 'submission')} | " + " | ".join(cells) + " |")
    med = []
    for c in cols:
        vals = [d[c[:3]] for d in ranked if c[:3] in d]
        med.append(f"{statistics.median(vals):.3f} (n={len(vals)})" if vals else "—")
    lines.append("| median | all ranked entries | — | " + " | ".join(med) + " |")
    s.tables.append(Table(f"Leaderboard ({len(ranked)} ranked of {len(by_run)} submissions)", "text",
                          text="\n".join(lines)))
    return s


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def render_long(t: Table) -> list[str]:
    out = ["| eval_set | metric | configuration | mean | [min CI, max CI] | pooled | n_pos | status |",
           "|---|---|---|---|---|---|---|---|"]
    for r in t.rows:
        out.append(f"| `{r['eval_set']}` | {r['metric']} | {r['config']} | {_num(r.get('mean'))} | "
                   f"[{_num(r.get('ci_low_min'))}, {_num(r.get('ci_high_max'))}] | {pooled_text(r)} | "
                   f"{npos_text(r)} | {status_text(r)} |")
    if not t.rows:
        out = [f"_{NO_ROWS}._"]
    if t.missing:
        out.append("")
        out.append("Cells with no rows: " + "; ".join(t.missing) + ".")
    return out


def render_perfold(t: Table) -> list[str]:
    folds = sorted({f for r in t.rows for f in r["by_fold"]}, key=int)
    out = ["| eval_set | metric | " + " | ".join(f"fold {f}" for f in folds) + " | pooled (all runs) | status |",
           "|---|---|" + "---|" * len(folds) + "---|---|"]
    for r in t.rows:
        cells = []
        for f in folds:
            c = r["by_fold"].get(f)
            cells.append(f"{_num(c['mean'])} [{_num(c['ci_low_min'])}, {_num(c['ci_high_max'])}] "
                         f"n+={npos_text(c)} ({len(c['seeds'])}s)" if c and c.get("n_rows") else "—")
        p = r["pooled"]
        out.append(f"| `{r['eval_set']}` | {r['metric']} | " + " | ".join(cells) +
                   f" | {_num(p.get('mean'))} [{_num(p.get('ci_low_min'))}, {_num(p.get('ci_high_max'))}] "
                   f"{pooled_text(p)} | {status_text(p) if p.get('n_rows') else NO_ROWS} |")
    return out


def render_paired(t: Table) -> list[str]:
    if not t.rows:
        return [f"_{NO_ROWS}._"]
    refs = list(dict.fromkeys(r["reference"] for r in t.rows))
    if len(refs) == 1:
        out = [f"| configuration | eval_set | metric | pairs | mean diff (config − {refs[0]}) | wins / ties / losses |",
               "|---|---|---|---|---|---|"]
        for r in t.rows:
            out.append(f"| {r['config']} | `{r['eval_set']}` | {r['metric']} | {r['n_pairs']} | "
                       f"{r['mean_diff']:+.3f} | {r['wins']} / {r['ties']} / {r['losses']} |")
        return out
    out = ["| configuration | reference | eval_set | metric | pairs | mean diff (config − reference) | "
           "wins / ties / losses |", "|---|---|---|---|---|---|---|"]
    for r in t.rows:
        out.append(f"| {r['config']} | {r['reference']} | `{r['eval_set']}` | {r['metric']} | {r['n_pairs']} | "
                   f"{r['mean_diff']:+.3f} | {r['wins']} / {r['ties']} / {r['losses']} |")
    return out


def render_selection(rows: list[dict]) -> list[str]:
    out: list[str] = []
    for sel in rows:
        out.append(f"**Primary `{sel['primary']}`, guard `{sel['guard']}`.**")
        out.append("")
        if not sel.get("anchor"):
            out.append(f"_{NO_ROWS}._")
            out.append("")
            continue
        a = sel["anchor"]
        out.append(f"Anchor fold 0: primary mean {_num(a['primary']['mean'])} (CI lower: mean of ci_low "
                   f"{_num(a['primary']['ci_low_mean'])}, envelope {_num(a['primary']['ci_low_min'])}); guard mean "
                   f"{_num(a['guard']['mean'])} (CI lower: mean {_num(a['guard']['ci_low_mean'])}, envelope "
                   f"{_num(a['guard']['ci_low_min'])}); P5 worst mean {_num(a['p5']['mean'])}; "
                   f"{a['primary']['n_rows']} runs; {a['primary']['status']}.")
        out.append("")
        out.append("| candidate | runs | primary mean | primary CI low (mean ci_low) | primary CI low (envelope) | "
                   "guard mean | P5 worst mean | qualifies (mean / envelope) | status |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for c in sel["candidates"]:
            if "primary_mean" not in c:
                out.append(f"| {c['config']} | — | {NO_ROWS} | | | | | | |")
                continue
            q = f"{'YES' if c['qualifies_ci_low_mean'] else 'no'} / {'YES' if c['qualifies_ci_low_min'] else 'no'}"
            out.append(f"| {c['config']} | {c['n_rows']} | {_num(c['primary_mean'])} | "
                       f"{_num(c['primary_ci_low_mean'])} | {_num(c['primary_ci_low_min'])} | {_num(c['guard_mean'])} | "
                       f"{_num(c['p5_mean'])} | {q} | {c['status']} |")
        out.append("")
        for conv, name in (("ci_low_mean", "mean-of-ci_low"), ("ci_low_min", "envelope")):
            qs = sel["qualifiers"][conv]
            out.append(f"- Outcome ({name} convention): " + (f"qualifying: {', '.join(qs)}" if qs else
                                                               "**no candidate qualifies; the slot stays with the "
                                                               "anchor.**"))
        out.append("")
    return out


def render_spearman(rows: list[dict]) -> list[str]:
    sp = rows[0]
    e, a = sp["encoder_level"], sp["arm_level"]
    out = [f"- Encoder level (D-038 population: anchor + every S4.1/S4.2/e30 encoder on `outer_fold_0`, "
           f"n = {e['n']}): Spearman ρ(raw P2_near_normal, L2_P2_near_normal) = "
           f"{_num(e.get('rho'))}."]
    if e.get("top5_raw"):
        out.append("  - raw top 5: " + "; ".join(e["top5_raw"]))
        out.append("  - L2 top 5: " + "; ".join(e["top5_L2"]))
    out.append(f"- Arm level (the {a['n']} registered selection candidates, pooled): ρ = {_num(a.get('rho'))}.")
    return out


def render_custom(t: Table) -> list[str]:
    if t.title.startswith("Selection"):
        return render_selection(t.rows)
    if t.title.startswith("Raw vs L2"):
        return render_spearman(t.rows)
    # S4X coverage
    out = [t.text, "", "| arm | head | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |", "|---|---|---|---|---|---|---|"]
    for r in t.rows:
        out.append(f"| {r['arm']} | {r['head']} | " + " | ".join(str(r["runs_per_fold"][f]) for f in range(5)) + " |")
    return out


def render_markdown(doc: dict[str, Any], sections: list[Section]) -> str:
    L = ["# 06 — Results tables (registry-generated)", "",
         "GENERATED by `scripts/paper/handoff_tables.py` from `results/registry.jsonl`. Do not edit; regenerate "
         "with `.venv/bin/python -m scripts.paper.handoff_tables`.", "",
         f"- generated: {doc['generated']}",
         f"- git sha: `{doc['git_sha']}`",
         f"- registry rows: {doc['registry_rows']} ({doc['dropped_nonreporting']} on non-reporting splits dropped)",
         f"- machine-readable twin: `docs/paper_handoff/{JSON_NAME}` (same cells, plus run_ids, sd and per-fold n_pos)",
         "", "## How to read", "",
         "- One line = one cell = one configuration on one `(eval_set, metric)`. `mean` is the arithmetic mean "
         "over every pooled registry row (one row per fold × head seed [× pretraining encoder]). "
         "`[min CI, max CI]` is the envelope of the per-row 1000× bootstrap intervals (lowest `ci_low`, highest "
         "`ci_high`); report a number as `mean [min CI, max CI]`, as the paper tables do.",
         "- `pooled`: `5f×3s` = 5 outer folds × 3 head seeds; `enc` = pretraining encoders pooled into one arm. "
         "`n_pos`: positives per row (per fold); `Σ` = summed over disjoint folds. `NOT CITABLE (k/n registry groups: <3 seeds)` = k of the n registry groups behind the cell fail paper_ready, and why.",
         "- **Only `CITABLE` cells may enter the manuscript** (paper_ready: ≥ 3 seeds per registry group, a "
         "bootstrap CI on every row, nothing provisional — project rules 2 and 5). `NOT CITABLE` cells are "
         "listed so the writer knows a run exists; their numbers must not appear in prose, not even hedged.",
         "- Configurations are selected by run_id pattern, so run families that share a registry key stay apart; "
         "where a key is shared the status says `key shared with <family>`. `scripts/paper/build.py` and `digest.py` "
         "pool by key, but first give each family listed in `digest.RUN_ID_MODELS` (today `stmem_offshelf_sep`, "
         "registered as `model=stmem_offshelf`) its own model name by run_id, so the paper tables keep them apart "
         "too; only a raw whole-registry `paper_ready` would merge them.",
         "- Every value here is a registry row or a mean/min/max over registry rows. Two derived views are labelled "
         "as such: paired differences against the anchor (mean difference and win counts over matched fold × seed "
         "runs, no interval) and the S4X read-out (its clustered intervals are computed by "
         "`scripts/experiments/s4x_report.py`). Section 9 recomputes a decision rule from rows.",
         "- Metrics: `tpr_at_5` = Challenge score (TPR in the top 5%); `delta_tpr_at_5` = paired TPR@5% "
         "difference (sign per section); `balanced_accuracy` = P4 provenance probe (lower is better; chance 0.33 "
         "source/duration, 0.50 fs); `nnt`, `prevalence_top5`, `brier`, `ece` = S6.6; `cosine`, `share`, `ratio`, "
         "`rank`, `accuracy` (and `auroc` under `S23_*`) = S2.3 probes.",
         "- No accuracy or F-measure appears anywhere (D-036). No external (leaderboard) number appears (section 10).",
         "", "## Contents", ""]
    for s in sections:
        L.append(f"{s.sid}. [{s.title}](#{_anchor(s)})")
    for s in sections:
        L += ["", f"## {s.sid}. {s.title}", "",
              f"- task: {s.task}", f"- keys: {s.keys}", f"- run_id pattern: `{s.pattern}`"]
        L += [f"- {n}" for n in s.notes]
        for t in s.tables:
            L += ["", f"### {t.title}", ""]
            if t.kind == "long":
                L += render_long(t)
            elif t.kind == "perfold":
                L += render_perfold(t)
            elif t.kind == "paired":
                L += render_paired(t)
            elif t.kind == "text":
                L.append(t.text or f"_{NO_ROWS}._")
            else:
                L += render_custom(t)
    caveats = doc["caveats"]
    L += ["", "## Registry caveats detected at generation time", ""]
    L += [f"- {c}" for c in caveats] or ["- none"]
    return "\n".join(L) + "\n"


def _anchor(s: Section) -> str:
    slug = re.sub(r"[^\w\- ]", "", f"{s.sid}. {s.title}".lower()).strip().replace(" ", "-")
    return slug


def caveats(index: Index) -> list[str]:
    out = []
    for k, fams in sorted(index.key_families.items(), key=str):
        if k[4] == "outer_fold_all" and k[5] == "tpr_at_5":
            handled = sorted(f for f in fams if any(rx.match(f + "_f0_s0") for rx, _ in RUN_ID_MODELS))
            if handled:
                out.append(f"registry key (model={k[0]}, objective={k[1]}, beta={k[2]}, split={k[3]}) is shared by run "
                           f"families {sorted(fams)}; build.py and digest.py give {handled} its own model by "
                           f"run_id (digest.RUN_ID_MODELS) before grouping, and this file selects by run_id, so "
                           f"they stay apart. Only a raw paper_ready over the whole registry would merge them.")
            else:
                out.append(f"registry key (model={k[0]}, objective={k[1]}, beta={k[2]}, split={k[3]}) is shared by run "
                           f"families {sorted(fams)}; key-based pooling (build.py, digest.py, paper_ready over the "
                           f"whole registry) merges them -- add the family to digest.RUN_ID_MODELS. This file "
                           f"selects by run_id and keeps them apart.")
    no_ci = [r for r in index.rows if r.get("ci_low") is None]
    if no_ci:
        fams = sorted({f"{family_of(r['run_id'])}:{r['eval_set']}/{r['metric']}" for r in no_ci})
        out.append(f"{len(no_ci)} row(s) carry no bootstrap CI ({', '.join(fams)}); their cells are NOT CITABLE.")
    prov = sum(r["provisional"] for r in index.rows)
    if prov:
        out.append(f"{prov} provisional row(s) in the registry.")
    return out


def to_jsonable(sections: list[Section]) -> list[dict]:
    out = []
    for s in sections:
        out.append({"id": s.sid, "title": s.title, "task": s.task, "keys": s.keys, "run_id_pattern": s.pattern,
                    "notes": s.notes,
                    "tables": [{"title": t.title, "kind": t.kind, "rows": t.rows, "missing": t.missing,
                                "text": t.text} for t in s.tables]})
    return out


def build(registry: Path = REGISTRY_PATH, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    rows = list(read(registry)) if registry.exists() else []
    index = Index(rows)
    sections = [sec_anchor(index), sec_journal(index), sec_final(index), sec_replication(index), sec_policy(index), sec_baselines(index),
                sec_study(index), sec_downstream(index), sec_wave0_s4x(index, registry), sec_s6(index),
                sec_selection(index), sec_leaderboard(rows)]
    doc = {"generated": utc_now(), "git_sha": git_sha(), "registry": str(registry), "registry_rows": len(rows),
           "dropped_nonreporting": index.dropped_nonreporting, "caveats": caveats(index)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / MD_NAME).write_text(render_markdown(doc, sections), encoding="utf-8")
    payload = {**doc, "generator": "scripts/paper/handoff_tables.py", "sections": to_jsonable(sections)}
    (out_dir / JSON_NAME).write_text(json.dumps(payload, indent=1, sort_keys=False, default=str) + "\n",
                                     encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)
    payload = build(a.registry, a.out_dir)
    n = sum(len(t["rows"]) for s in payload["sections"] for t in s["tables"] if t["kind"] == "long")
    print(f"wrote {a.out_dir / MD_NAME} and {JSON_NAME}: {payload['registry_rows']} registry rows, {n} long-table cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
