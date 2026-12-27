"""S8.3 -- regenerate every table and figure in the paper from the registry.

After this exists, no number is ever typed into `main.tex` by hand (project rules
rule 1). A cell whose group has no qualifying registry rows emits `\\blocked{}`
rather than a number, and the build reports how many blocked cells remain.

Emitting `\\blocked{}` is the correct outcome for an unfinished run. It is
never a reason to fill the cell from memory, a log file, or a previous paper
(rule 2).

What gets built, and which task each artifact serves::

    paper/tables/battery.tex        every configuration, one row each, the battery with raw P2 beside L2
                                    (supplementary)
    paper/tables/phenotype.tex      P2 six-label and normal_ecg strata + gap, raw / L2 / DA frames, for the
                                    anchor, the Stage 3 baselines and the S3.5 ST-MEM comparators (S2.1, D-035)
                                    (supplementary)
    paper/tables/phenotype_main.tex main-text Table 3: phenotype.tex's six-label L2 cells (gap with the
                                    fold-clustered interval, review 2026-11-16) for the three reference
                                    encoders, the ResNet, the Jidling et al. code, ST-MEM, gradient
                                    boosting, the conduction-label model and the age-and-sex model, under the
                                    paper's display names
    paper/tables/baselines.tex      Stage 3 baselines + S3.5 ST-MEM vs the anchor, raw beside L2 (S3.9, D-040)
    paper/tables/objective.tex      objective x beta over the battery, raw beside L2 (S4.1)
    paper/tables/representation.tex centred S2.3 geometry and content per S4.1 / S4.2 arm (D-034)
    paper/tables/subgroups.tex      duration-aware subgroup breakdown (S6.4; scripts/paper/s6_tables.py)
    paper/tables/utility.tex        duration-aware clinical utility and calibration (S6.6; s6_tables.py)
    paper/tables/tab_*.tex          S9.paper manuscript tables from the raw rows (scripts/paper/tables_s9.py):
                                    tab_published, tab_heldout, tab_cohorts, tab_cohorts_full, tab_label_policies,
                                    tab_selection, tab_final, tab_entries
    paper/tables/macros.tex         number macros for the prose, documented in paper/tables/MACROS.md
                                    (scripts/paper/macros.py)
    paper/figures/p1_curves.pdf     delta TPR@5% vs severity per corruption (S2.4): the anchor, the anchor on
                                    the arms' folds, the S4.1 no-alignment controls; other arms grey (p1_plan)
    paper/figures/reliability.pdf   anchor reliability, raw vs prior-corrected (S6.6; scripts/paper/reliability.py,
                                    points from the saved predictions of the runs the registry rows name)

Every results table opens with the reference rows (D-067, D-092): "Anchor (CinC entry 2813, good\\_disco)",
"E1 (registered model, model\\_v2c)" and "Arm C (in-domain pretraining)" (:func:`main_configurations`).

One row is one *configuration* (:class:`Configuration`): the anchor, a
baseline, an S3.5 comparator, or an S4.1 / S4.2 / S4.OWN arm with its
pretrained encoders pooled (:func:`encoder_arm`) -- never one row per run or
per encoder. Encoder provenance decides the family before the objective
does: an own encoder (``own_*`` run_id, pretrained from random
initialisation, D-048 / D-050) never pools into the S4.1 arm whose
objective it shares. Every cell pools the paper-ready groups of its configuration over
reporting folds: the mean is over every (fold, seed [, encoder]) row and the
CI is the envelope (lowest ``ci_low``, highest ``ci_high``) of the per-row
bootstrap intervals. A group only counts if :func:`src.eval.registry.paper_ready`
admits it, so a table cell can never show a provisional or single-seed
number. The one exception is gated explicitly: S2.3 rows of the S4.x arms
have one probe seed per encoder, and :func:`arm_level_ready` applies the
>=3 rule at the arm level over (encoder, seed) replicates.

Cell markers: a number; ``\\blocked{}`` when the configuration has no
paper-ready row at all (the run is missing or pending) or two label policies
would pool; ``--`` (:data:`NOT_MEASURED`) when the configuration is in the
table but this quantity was not measured for it at the paper bar, which the
build prints cell by cell with its reason; a trailing dagger when a cell
pools only some of the configuration's encoders.

D-035: a raw ``P2_*`` / ``P2n_*`` column never appears without its ``L2_*``
counterpart (:func:`check_l2_paired`, run at import on every column list).
D-034: the uncentred ``S23_interlead_cosine_{cls,mean}`` rows are never a
column (:func:`check_centred`).

Only splits named exactly ``outer_fold_<k>`` are reporting folds and pool.
Any other split string (``inner_fold_1`` from model selection) is excluded
from every table and counted in the build report, so a selection fold can
never reach a reported cell (project rule 4).

Three guards keep one run family from merging into another's row.
:func:`digest.disambiguate` runs first: ``stmem_offshelf_sep`` registered
``model=stmem_offshelf`` (the native variant's key), so its rows are given
their own model by run_id (``digest.RUN_ID_MODELS``) before any grouping; the
registry itself is append-only and untouched. ``src/run.py`` registers the
S6.2 label-policy runs under the anchor's own key; rows tagged ``task=S6.2``
are set aside before grouping and never pool into any table (their count is
printed). Beyond that, a cell whose pooled rows record two or more distinct
``policy=`` tokens is blocked and named in the build output rather than
averaged: the build has no default policy and never chooses one.

Names follow the producers (ARCHITECTURE.md, "Notes convention"): the anchor
is ``(anchor_good_disco, mse_align, 1.0)``; baselines are ``model=baseline_<name>``;
the S3.5 comparators ``model=stmem_offshelf[_anchorband|_sep]``; the S4.1 /
S4.2 head fits carry ``model=<pretrain run_id>`` per pretraining seed, so the
tables pool every encoder of one arm.

Usage::

    python -m scripts.paper.build
    python -m scripts.paper.build --check            # exit 1 if any table cell is blocked ('--' is not)
    python -m scripts.paper.build --only phenotype   # one artifact (repeatable)
    python -m scripts.paper.build --registry other.jsonl --table-dir /tmp/t
    python -m scripts.paper.build --objective-model <encoder_id>   # S4.1 table, one encoder

``--check`` is about tables only: a figure skipped for lack of rows is
printed as a warning and does not fail the check.

The registry and output locations can also come from the environment
(``SBN_REGISTRY``, ``SBN_TABLE_DIR``, ``SBN_FIGURE_DIR``) so tests never touch
``paper/``.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.paper.digest import (  # noqa: E402
    ANCHOR_CONFIG,
    ANCHOR_NAME,
    ANCHOR_RUN_ID,
    ANCHOR_TASK,
    ARM_C_NAME,
    BASELINE_MODELS,
    BASELINE_TASKS,
    FAMILY_LABELS,
    FOUNDATION_MODELS,
    FOUNDATION_TABLE_MODELS,
    FOUNDATION_TASK,
    JOURNAL_NAME,
    NONE_JOINT,
    OBJECTIVE_ORDER,
    OWN_ENCODER_ARMS,
    OWN_ENCODER_TASK,
    OWN_VARIANT_LABELS,
    REGISTERED_NAME,
    SENSITIVITY_TASK,
    STUDY_TASK,
    SYNTH_OBJECTIVES,
    SYNTH_TASK,
    disambiguate,
    is_anchor_config,
    is_baseline_model,
    is_journal_config,
    is_registered_config,
    own_encoder_arm,
    own_variant,
    row_policy,
    row_task,
    study_objective,
    tag_matches,
)
from src.eval.registry import REGISTRY_PATH, paper_ready, read  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = REPO_ROOT / "paper" / "tables"
FIGURE_DIR = REPO_ROOT / "paper" / "figures"

BLOCKED = r"\blocked{}"
#: A cell of a configuration that IS in the table (it has paper-ready rows in
#: other columns) but has no paper-ready pool for this column: the quantity
#: was not measured for it by design (no P1 run on a baseline, no DA gap
#: producer), or only below the >=3-seed bar and no run is pending. It is
#: never a number and never a stand-in for a pending run: a configuration
#: with no paper-ready row at all keeps ``\blocked{}`` in every cell, and so
#: does a cell that would pool two label policies. The build prints every
#: ``--`` cell with its reason.
NOT_MEASURED = "--"
#: Appended to a pooled cell that covers only some of the configuration's
#: pretrained encoders (P1 was run on the first encoder of an arm only).
PARTIAL_MARK = r"$^{\dagger}$"

#: Label of the anchor's reference row (TeX; :data:`digest.ANCHOR_NAME` is the
#: plain-text form used in figure legends). D-067: the anchor is the CinC
#: entry (2813, frozen ``good_disco``, re-baselined head recipe), kept as the
#: reference beside the journal model.
ANCHOR_LABEL = "SwissBeatsNet (original)"
#: Label of arm C's row (D-067, relabelled after D-092): the provenance-clean in-domain recipe, its five
#: fold-specific encoders pooled (:func:`journal_configurations`); a comparison row since D-092.
JOURNAL_LABEL = ARM_C_NAME
#: Label of the registered model's row (D-092): E1 alone (``model_v2c``), its five fold encoders pooled
#: (:func:`registered_configurations`).
REGISTERED_LABEL = REGISTERED_NAME.replace("_", "\\_")

#: Model (pretraining run_id) the S4.1 objective table is restricted to.
#: ``None`` pools every encoder of an arm. ``--objective-model`` overrides.
OBJECTIVE_MODEL: str | None = None

#: Splits that report. Anything else is a selection fold and never pools.
REPORTING_SPLIT = re.compile(r"outer_fold_(?P<fold>\d+)")

#: Metric under which every ``*_gap`` eval set is registered: the producers
#: (p2_near_normal, p3_hard_negatives, p5_worst_group) write a paired
#: bootstrap of a TPR@5% difference and nothing else, so the gap column of a
#: table is selected under this metric regardless of the column's base metric.
GAP_METRIC = "delta_tpr_at_5"

#: D-035 / D-038: every raw P2 / P2n eval set is inflated by the record-length
#: shortcut, so a table that shows one must also show its duration-aware
#: (``L2_*``: records >= 8 s at 2% prevalence) counterpart. Enforced by
#: :func:`check_l2_paired` on every column list below and tested.
L2_COUNTERPART = {
    f"{p}_{s}": f"L2_{p}_{s}" for p in ("P2", "P2n") for s in ("near_normal", "abnormal", "gap")
}

#: Battery columns: (eval_set, metric, header). ``P1_worst`` is the lowest
#: corrupted TPR@5% (``battery.run_p1``), not a delta.
BATTERY_COLUMNS = [
    ("P1_worst", "tpr_at_5", "P1 worst"),
    ("P2_near_normal", "tpr_at_5", "P2 near-normal"),
    ("L2_P2_near_normal", "tpr_at_5", "L2 P2 near-normal"),
    ("P2_abnormal", "tpr_at_5", "P2 abnormal"),
    ("L2_P2_abnormal", "tpr_at_5", "L2 P2 abnormal"),
    ("P3_hard_negatives", "tpr_at_5", "P3 hard neg."),
    ("L2_hard", "tpr_at_5", "L2 hard neg."),
    ("P5_worst_group", "tpr_at_5", "P5 worst group"),
]
#: Objective table: the battery without P1. P1 was run on the first
#: pretraining encoder of each S4.1 arm only (and on one head seed for
#: barlow_leads, projector_align and cross_lead_predictive), so an arm-level
#: P1 cell would not pool what the other cells pool; the per-arm P1 cells are
#: in battery.tex (marked) and the curves in p1_curves.pdf.
OBJECTIVE_COLUMNS = [c for c in BATTERY_COLUMNS if c[0] != "P1_worst"]

#: Phenotype table: one block per configuration, one row per (definition,
#: frame); columns (stratum suffix, metric, header). The gap is its own
#: registry row (the paired bootstrap ``p2_near_normal`` registers under
#: :data:`GAP_METRIC`), never the difference of two cells; there is no AUROC
#: gap producer, so no AUROC gap column.
PHENOTYPE_COLUMNS = [
    ("near_normal", "tpr_at_5", "TPR@5\\% near-normal"),
    ("abnormal", "tpr_at_5", "TPR@5\\% abnormal"),
    ("gap", GAP_METRIC, "TPR@5\\% gap"),
    ("near_normal", "auroc", "AUROC near-normal"),
    ("abnormal", "auroc", "AUROC abnormal"),
]
PHENOTYPE_DEFINITIONS = [("P2", "six-label"), ("P2n", "normal\\_ecg")]
#: (eval_set prefix, label): raw, S1.8 duration-aware, S1.8 offset-removed.
#: Raw rows are always followed by their L2 rows (D-035).
PHENOTYPE_FRAMES = [("", "raw"), ("L2_", "L2 ($\\geq$8\\,s)"), ("DA_", "DA (offset removed)")]

#: Baselines table columns: (eval_set, metric, header); raw beside L2 (D-035).
BASELINE_COLUMNS = [
    ("outer_fold_all", "tpr_at_5", "TPR@5\\%"),
    ("L2_all", "tpr_at_5", "L2 TPR@5\\%"),
    ("outer_fold_all", "auroc", "AUROC"),
    ("P2_near_normal", "tpr_at_5", "P2 near-normal"),
    ("L2_P2_near_normal", "tpr_at_5", "L2 P2 near-normal"),
    ("L2_P2n_near_normal", "tpr_at_5", "L2 P2n near-normal"),
    ("P5_worst_group", "tpr_at_5", "P5 worst group"),
]

#: Representation table (S2.3, D-034): centred geometry and linear content
#: only, on the CLS token (the heads' input). The uncentred
#: ``S23_interlead_cosine_{cls,mean}`` rows are superseded and may never be a
#: column (:data:`SUPERSEDED_EVAL_SETS`, tested).
REPRESENTATION_COLUMNS = [
    ("S23_interlead_cosine_centred_cls", "cosine", "Centred inter-lead cosine"),
    ("S23_lead_specific_share_cls", "share", "Lead-specific share"),
    ("S23_effective_rank_cls", "rank", "Effective rank", 1),
    ("S23_content_probe_cls", "auroc", "Content probe AUROC"),
    ("S23_content_probe_near_normal_cls", "auroc", "Content probe AUROC, near-normal"),
]
SUPERSEDED_EVAL_SETS = frozenset({"S23_interlead_cosine_cls", "S23_interlead_cosine_mean"})

HEADER = (
    "%% GENERATED by scripts/paper/build.py from results/registry.jsonl.\n"
    "%% Do not edit by hand -- edits are overwritten on the next build, and a\n"
    "%% hand-typed number violates project rule 1 (no hand-typed numbers).\n"
)
#: Legend written under :data:`HEADER` of every table that can hold the markers.
LEGEND = (
    "%% Cell: mean over reporting folds x seeds [x encoders] \\small{[lowest ci_low, highest ci_high]}.\n"
    "%% blocked marker: no paper-ready run yet (or two label policies would pool).\n"
    "%% --: not measured for this configuration at the paper bar (by design, or below\n"
    "%%     3 seeds with no run pending); see the build output for each such cell.\n"
    "%% $^{\\dagger}$: pools only some of the configuration's pretrained encoders.\n"
)

_P1_SET = re.compile(r"^P1_(?P<corruption>.+)_s(?P<tier>\d+)$")


def check_l2_paired(eval_sets) -> None:
    """Raise if a raw P2/P2n eval set appears without its L2 counterpart (D-035)."""
    present = set(eval_sets)
    missing = sorted(es for es in present if es in L2_COUNTERPART and L2_COUNTERPART[es] not in present)
    if missing:
        raise ValueError(f"raw P2 column(s) {missing} without their duration-aware counterpart "
                         f"{[L2_COUNTERPART[m] for m in missing]} (D-035)")


def check_centred(eval_sets) -> None:
    """Raise if an uncentred inter-lead cosine eval set would be tabled (D-034)."""
    bad = sorted(set(eval_sets) & SUPERSEDED_EVAL_SETS)
    if bad:
        raise ValueError(f"superseded uncentred representation row(s) {bad} (D-034)")


for _cols in (BATTERY_COLUMNS, OBJECTIVE_COLUMNS, BASELINE_COLUMNS, REPRESENTATION_COLUMNS):
    check_l2_paired(c[0] for c in _cols)
    check_centred(c[0] for c in _cols)
check_l2_paired(f"{fp}{dp}_{s}" for fp, _ in PHENOTYPE_FRAMES if fp != "DA_" for dp, _ in PHENOTYPE_DEFINITIONS
                for s, _, _ in PHENOTYPE_COLUMNS)


# --------------------------------------------------------------------------
# Selection and formatting
# --------------------------------------------------------------------------


def fmt(group: list[dict] | None, digits: int = 3) -> str:
    """One table cell: mean over rows with the CI envelope, or the blocked marker."""
    if not group:
        return BLOCKED
    mean = sum(r["value"] for r in group) / len(group)
    lo = min(r["ci_low"] for r in group)
    hi = max(r["ci_high"] for r in group)
    return f"{mean:.{digits}f} \\small{{[{lo:.{digits}f}, {hi:.{digits}f}]}}"


def is_reporting_split(split: str) -> bool:
    """True for ``outer_fold_<k>`` exactly; false for inner folds and suffixed names."""
    return REPORTING_SPLIT.fullmatch(split) is not None


def split_fold(split: str) -> int | None:
    m = REPORTING_SPLIT.fullmatch(split)
    return int(m["fold"]) if m else None


class Ready(dict):
    """The reporting-fold paper-ready groups (``paper_ready`` keys -> rows),
    plus what an arm-level gate needs: ``arm_repr`` holds the S2.3 rows that
    pass :func:`arm_level_ready` and ``long_models`` the encoders whose head
    fits are longer-budget (``long_*`` run ids, D-025) runs. A plain dict is
    accepted everywhere a :class:`Ready` is, with both empty."""

    arm_repr: dict = {}
    #: every arm with S2.3 rows, citable or not (so an arm below the gate is
    #: a row of ``--`` in representation.tex, not silently absent).
    repr_arms_seen: frozenset = frozenset()
    long_models: frozenset = frozenset()
    #: (model, objective, beta, eval_set, metric) -> every reporting-fold row,
    #: citable or not; only used to say why a cell is ``--``.
    index: dict | None = None


def reporting_groups(ready: dict) -> tuple[dict, int]:
    """Keep the groups on reporting folds; return them and the count dropped."""
    kept = {k: g for k, g in ready.items() if is_reporting_split(k[3])}
    return kept, len(ready) - len(kept)


def is_sweep_row(row: dict) -> bool:
    """A row the S6.2 sensitivity sweep registered (``task=S6.2`` in notes)."""
    task = row_task(row)
    return task is not None and tag_matches(task, SENSITIVITY_TASK)


def set_aside_sweeps(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop S6.2 rows before grouping; return the rest and the count dropped."""
    kept = [r for r in rows if not is_sweep_row(r)]
    return kept, len(rows) - len(kept)


def recorded_policies(rows: list[dict]) -> set[str]:
    return {p for r in rows if (p := row_policy(r)) is not None}


def select(
    ready: dict,
    model: str,
    objective: str,
    beta: float | None,
    eval_set: str,
    metric: str,
) -> list[dict] | None:
    """Pool every paper-ready group for one cell across reporting folds.

    Groups are keyed per split, so a five-fold protocol yields five groups
    for the same cell; the paper reports the mean over folds and seeds. Only
    splits that :func:`is_reporting_split` accepts pool. Returns ``None``
    when no group qualifies, which :func:`fmt` renders as blocked -- and also
    when the pool records more than one label policy, which is printed: the
    build never averages two policies and never picks one.
    """
    pooled = [
        r
        for k, g in ready.items()
        if k[0] == model
        and k[1] == objective
        and k[2] == beta
        and is_reporting_split(k[3])
        and k[4] == eval_set
        and k[5] == metric
        for r in g
    ]
    policies = recorded_policies(pooled)
    if len(policies) > 1:
        print(f"blocked: {model}/{objective}/beta={beta} {eval_set} {metric} pools "
              f"{len(policies)} label policies ({', '.join(sorted(policies))}); not averaged")
        return None
    return pooled or None


def select_many(ready: dict, configs: list[tuple], eval_set: str, metric: str) -> list[dict] | None:
    """Pool one cell over several (model, objective, beta) configurations --
    the encoders of one S4.1 arm. The policy guard applies to the whole pool."""
    pooled: list[dict] = []
    for cfg in configs:
        pooled += select(ready, *cfg, eval_set, metric) or []
    if len(recorded_policies(pooled)) > 1:
        print(f"blocked: arm {[c[0] for c in configs]} {eval_set} {metric} pools several label policies")
        return None
    return pooled or None


def configs_in(ready: dict, keep: Callable[[tuple, list[dict]], bool] = lambda k, g: True) -> list[tuple]:
    """Distinct (model, objective, beta) among the ready groups on reporting folds, sorted."""
    found = {(k[0], k[1], k[2]) for k, g in ready.items() if is_reporting_split(k[3]) and keep(k, g)}
    return sorted(found, key=lambda c: (c[0], c[1], -1.0 if c[2] is None else float(c[2])))


def group_tasks(rows: list[dict]) -> set[str]:
    return {t for r in rows if (t := row_task(r)) is not None}


def is_anchor(key: tuple, rows: list[dict]) -> bool:
    """The anchor by its registered (model, objective, beta), by a ``task=S0.1``
    tag, or by the S0.1 run_id pattern ``anchor_rebaseline_f<k>_s<s>``."""
    if is_anchor_config(key[0], key[1], key[2]):
        return True
    if any(tag_matches(t, ANCHOR_TASK) for t in group_tasks(rows)):
        return True
    return any(ANCHOR_RUN_ID.match(r["run_id"]) for r in rows)


def is_journal(key: tuple, rows: list[dict] | None = None) -> bool:
    """One fold's encoder of the journal model (arm C, D-067), by registry key."""
    return is_journal_config(key[0], key[1], key[2])


def is_registered(key: tuple, rows: list[dict] | None = None) -> bool:
    """One fold's encoder of the registered model (E1 alone, ``model_v2c``, D-092), by registry key."""
    return is_registered_config(key[0], key[1], key[2])


def is_baseline(key: tuple, rows: list[dict]) -> bool:
    return is_baseline_model(key[0])


def is_study(key: tuple, rows: list[dict]) -> bool:
    """An S4.1 head-fit group: tagged ``task=S4.1``, or -- untagged -- an
    S4.1 arm by name that is neither a baseline, an S4.2 arm, an own
    (random-initialisation) encoder nor the anchor."""
    if own_encoder_arm(key[0]) is not None:
        return False
    tasks = group_tasks(rows)
    if tasks:
        return any(tag_matches(t, STUDY_TASK) for t in tasks)
    if is_baseline(key, rows) or key[1] in SYNTH_OBJECTIVES or is_anchor_config(key[0], key[1], key[2]):
        return False
    return study_objective(key[0], key[1]) is not None and key[2] is not None


#: Row order of the pooled-encoder families: the S4.1 continued-pretraining
#: arms, the S4.2 adversaries, then the own (random-initialisation) encoders.
ARM_TASK_ORDER = (STUDY_TASK, SYNTH_TASK, OWN_ENCODER_TASK)
#: Row-label prefixes of the pooled arms (the task tags stay in the registry and the build log).
ARM_TASK_LABELS = {STUDY_TASK: "Objective", SYNTH_TASK: "Synthesised adversary", OWN_ENCODER_TASK: ""}


def encoder_arm(model: str, objective: str, beta: float | None,
                long_models: frozenset = frozenset()) -> tuple[str, str, float | None, bool] | None:
    """``(task, arm, beta, exploratory)`` of a pretrained encoder, or ``None``.

    The S4.1 / S4.2 head fits and S2.3 probes register ``model=<pretrain
    run_id>``, one per pretraining seed; the arm is what pools them.
    ``<objective>_e30`` (``none_e30``, ``cross_lead_predictive_e30``, ...)
    and encoders in ``long_models`` are the longer-budget runs registered
    after ``registration-v1`` (D-025): same arm name, marked exploratory.
    The caller excludes the anchor first (its own key names an S4.1 arm).

    Provenance comes first: an own encoder (``own_<arm>_...``, D-048 /
    D-050) was pretrained from random initialisation, not continued from
    ``good_disco``, so it is its own family (:data:`OWN_ENCODER_TASK`, arm
    ``<own arm>:<objective>``) even though its objective (``none``,
    ``mse_align``) names an S4.1 arm. It never pools into an S4.1 arm.
    """
    own = own_encoder_arm(model)
    if own is not None:
        # an S4C variant is its own row, never pooled into the arm whose run_id token it shares
        own = own_variant(model) or own
        return (OWN_ENCODER_TASK, f"{own}:{objective}", beta, model in long_models)
    if objective in SYNTH_OBJECTIVES:
        return ("S4.2", objective, beta, model in long_models)
    base, e30 = (objective[: -len("_e30")], True) if objective.endswith("_e30") else (objective, False)
    arm = study_objective(model, base)
    if arm is None:
        return None
    return (STUDY_TASK, arm, beta, e30 or model in long_models)


def config_label(model: str, objective: str, beta: float | None, *, tex: bool = False) -> str:
    """``model / objective (beta)``; with ``tex`` the names are escaped and
    the beta stays as math, so the label can go straight into a cell."""
    esc = _tex if tex else (lambda s: s)
    name = f"{esc(model)} / {esc(objective)}"
    return name + (f" ($\\beta={beta}$)" if beta is not None else "")


def arm_label(task: str, arm: str, beta: float | None, exploratory: bool, *, tex: bool = True) -> str:
    """Row label of a pooled encoder arm: TeX for a table cell, or plain
    text (``tex=False``, for a figure legend)."""
    if task == OWN_ENCODER_TASK:
        own, _, objective = arm.partition(":")
        if own in OWN_VARIANT_LABELS:
            name = f"{OWN_VARIANT_LABELS[own]}: {objective}"
        else:
            name = f"own encoder, {OWN_ENCODER_ARMS.get(own, f'arm {own}')}, random init: {objective}"
    else:
        name = arm
    # Reader-facing prefix instead of the internal task tag (S4.1 / S4.2 / S4.OWN).
    prefix = ARM_TASK_LABELS.get(task, task)
    if tex:
        weight = "w" if task == "S4.2" else "\\beta"
        label = (f"{prefix}: " if prefix else "") + _tex(name) + ("" if beta is None else f" (${weight}={beta:g}$)")
    else:
        weight = "w" if task == "S4.2" else "\u03b2"
        label = (f"{prefix}: " if prefix else "") + name + ("" if beta is None else f" ({weight}={beta:g})")
    return label + (", longer budget (exploratory)" if exploratory else "")


def arm_order(arm: tuple) -> tuple:
    """Sort key of an ``(task, arm, beta, exploratory)`` family: task
    (:data:`ARM_TASK_ORDER`), exploratory after registered, objective
    (:data:`OBJECTIVE_ORDER`), name, beta."""
    task, name, beta, exploratory = arm
    objective = name.partition(":")[2] if task == OWN_ENCODER_TASK else name
    return (ARM_TASK_ORDER.index(task) if task in ARM_TASK_ORDER else len(ARM_TASK_ORDER), exploratory,
            OBJECTIVE_ORDER.index(objective) if objective in OBJECTIVE_ORDER else len(OBJECTIVE_ORDER), name,
            -1.0 if beta is None else float(beta))


_TEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _tex(s: str) -> str:
    """Escape the standard LaTeX special characters in a free-text name."""
    return "".join(_TEX_SPECIALS.get(ch, ch) for ch in s)


#: Drop body rows whose every cell is '--' from the typeset tables (reader-facing); tests of the pooling and
#: labelling logic switch it off to inspect such rows.
DROP_EMPTY_ROWS = True


def _all_dashes(line: str) -> bool:
    """True for a body row (``label & c1 & ... \\\\``) whose every cell is :data:`NOT_MEASURED`."""
    if not line.rstrip().endswith("\\\\") or " & " not in line:
        return False
    cells = [c.strip() for c in line.rstrip()[:-2].split(" & ")[1:]]
    return bool(cells) and all(c == NOT_MEASURED for c in cells)


def _write_table(out: Path, colspec: str, header: str, body: list[str], notes: str | tuple[str, ...] = (),
                 *, legend: bool = False) -> None:
    """Write one generated tabular. ``notes`` (one string or several) and,
    with ``legend``, :data:`LEGEND` become ``%%`` comment lines under the header."""
    if isinstance(notes, str):
        notes = (notes,)
    # A row whose every cell is '--' (not measured at the paper bar) carries no information for the
    # reader: it is dropped here (the build log still lists each '--' cell with its reason).
    if DROP_EMPTY_ROWS:
        body = [line for line in body if not _all_dashes(line)]
    lines = [
        HEADER + (LEGEND if legend else "") + "".join(f"%% {n}\n" for n in notes),
        r"\begin{tabular}{" + colspec + "}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------
# Configurations: one table row = one configuration pooled over reporting
# folds, head seeds and (for an arm) pretrained encoders
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Configuration:
    """One table row: the registry keys ``(model, objective, beta)`` it pools
    and, optionally, the reporting folds it is restricted to."""

    label: str
    keys: tuple[tuple, ...]
    folds: tuple[int, ...] | None = None


#: ``(table, configuration label, eval_set, metric, reason)`` of every ``--``
#: cell of the current build; :func:`build_all` resets it and prints each.
NOT_MEASURED_CELLS: list[tuple[str, str, str, str, str]] = []
_CURRENT_TABLE = [""]


def _in_cfg(cfg: Configuration, key: tuple) -> bool:
    if (key[0], key[1], key[2]) not in cfg.keys or not is_reporting_split(key[3]):
        return False
    return cfg.folds is None or split_fold(key[3]) in cfg.folds


def present(ready: dict, cfg: Configuration) -> set[str]:
    """Models of ``cfg`` with at least one paper-ready group (any column)."""
    return {k[0] for k in ready if _in_cfg(cfg, k)}


def cell(ready: dict, cfg: Configuration, eval_set: str, metric: str, *,
         models: set[str] | None = None, digits: int = 3) -> str:
    """One table cell for a configuration (see :data:`NOT_MEASURED`).

    ``models`` are the configuration's models present in the table
    (:func:`present`); pass it when rendering many cells of one row.
    """
    pooled = [r for k, g in ready.items() if k[4] == eval_set and k[5] == metric and _in_cfg(cfg, k) for r in g]
    policies = recorded_policies(pooled)
    if len(policies) > 1:
        print(f"blocked: {cfg.label} {eval_set} {metric} pools {len(policies)} label policies "
              f"({', '.join(sorted(policies))}); not averaged")
        return BLOCKED
    models = present(ready, cfg) if models is None else models
    if pooled:
        partial = len({r["model"] for r in pooled}) < len(models)
        return fmt(pooled, digits) + (PARTIAL_MARK if partial else "")
    if models:
        NOT_MEASURED_CELLS.append((_CURRENT_TABLE[0], cfg.label, eval_set, metric,
                                   dash_reason(ready, cfg, eval_set, metric)))
        return NOT_MEASURED
    return BLOCKED


def dash_reason(ready: dict, cfg: Configuration, eval_set: str, metric: str) -> str:
    """Why a ``--`` cell has no paper-ready pool, from ``ready.index`` (every
    reporting-fold row, citable or not); plain dicts carry no index."""
    index = getattr(ready, "index", None)
    if index is None:
        return "no paper-ready rows"
    rows = [r for k in cfg.keys for r in index.get(k + (eval_set, metric), [])
            if cfg.folds is None or split_fold(r["split"]) in cfg.folds]
    if not rows:
        return "no row registered for this configuration"
    why = set()
    if any(r["provisional"] for r in rows):
        why.add("provisional")
    if any(r.get("ci_low") is None for r in rows):
        why.add("no CI")
    per_group: dict[tuple, set] = {}
    for r in rows:
        per_group.setdefault((r["model"], r["split"]), set()).add(r["seed"])
    few = sorted(len(v) for v in per_group.values() if len(v) < 3)
    if few:
        why.add(f"{len(few)}/{len(per_group)} group(s) below 3 seeds")
    return f"{len(rows)} row(s) registered, not citable: " + ", ".join(sorted(why))


def _digits(column: tuple) -> int:
    """Decimals of a column: an optional fourth element, else 3."""
    return column[3] if len(column) > 3 else 3


def row_cells(ready: dict, cfg: Configuration, columns) -> list[str]:
    models = present(ready, cfg)
    return [cell(ready, cfg, col[0], col[1], models=models, digits=_digits(col)) for col in columns]


def baseline_label(model: str) -> str:
    """The reader-facing label of a documented baseline or foundation comparator (no task tag; the
    producing task, :data:`BASELINE_TASKS` / :data:`FOUNDATION_TASK`, stays in the registry notes)."""
    if model in FOUNDATION_MODELS:
        return FOUNDATION_MODELS[model]
    return BASELINE_MODELS[model]


def _grouped(ready: dict) -> dict[tuple, list[dict]]:
    """(model, objective, beta) -> every paper-ready row on a reporting fold."""
    out: dict[tuple, list[dict]] = {}
    for k, g in ready.items():
        if is_reporting_split(k[3]):
            out.setdefault((k[0], k[1], k[2]), []).extend(g)
    return out


def anchor_configurations(ready: dict, folds: tuple[int, ...] | None = None) -> list[Configuration]:
    """The anchor's reference row(s); one blocked row when it has no rows."""
    anchors = configs_in(ready, is_anchor) or [ANCHOR_CONFIG]
    return [Configuration(ANCHOR_LABEL if len(anchors) == 1 else f"{ANCHOR_LABEL}: {config_label(*c, tex=True)}",
                          (c,), folds) for c in anchors]


def registered_keys(ready: dict) -> tuple[tuple, ...]:
    """Registry keys of the registered model's fold encoders (E1 alone, D-092) with anything on a reporting
    fold (paper-ready groups, plus every indexed reporting-fold row); empty without E1 rows."""
    keys = set(configs_in(ready, is_registered))
    index = getattr(ready, "index", None) or {}
    keys |= {k[:3] for k in index if is_registered(k)}
    return tuple(sorted(keys, key=str))


def registered_configurations(ready: dict, folds: tuple[int, ...] | None = None) -> list[Configuration]:
    """The registered model's row (D-092): E1's five fold encoders pooled over reporting folds x head seeds,
    read like the anchor's; absent when the registry holds no E1 row."""
    keys = registered_keys(ready)
    return [Configuration(REGISTERED_LABEL, keys, folds)] if keys else []


def journal_keys(ready: dict) -> tuple[tuple, ...]:
    """Registry keys of the journal model's fold encoders (arm C, D-067) that
    registered anything on a reporting fold: the paper-ready groups, plus --
    when ``ready`` carries the build's index -- every reporting-fold row,
    citable or not. Empty when the registry holds no journal row at all."""
    keys = set(configs_in(ready, is_journal))
    index = getattr(ready, "index", None) or {}
    keys |= {k[:3] for k in index if is_journal(k)}
    return tuple(sorted(keys, key=str))


def journal_configurations(ready: dict, folds: tuple[int, ...] | None = None) -> list[Configuration]:
    """The journal model's row (D-067): arm C's fold-specific encoders pooled
    over reporting folds, so the row reads like the anchor's (five folds x
    three head seeds). Present as soon as the registry holds any reporting-fold
    row of it (a cell with nothing citable is then blocked or ``--``, never
    absent); a registry without the arm C programme has no such row."""
    keys = journal_keys(ready)
    return [Configuration(JOURNAL_LABEL, keys, folds)] if keys else []


def main_configurations(ready: dict, folds: tuple[int, ...] | None = None) -> list[Configuration]:
    """The reference rows every results table opens with, in this order: the anchor (CinC entry 2813,
    ``good_disco``), the registered model (E1 alone, ``model_v2c``, D-092) and arm C (in-domain pretraining,
    the comparison row). A model with no registry row has no row."""
    return (anchor_configurations(ready, folds) + registered_configurations(ready, folds)
            + journal_configurations(ready, folds))


def comparator_configurations(ready: dict, *, documented_only: bool = False,
                              foundation: tuple[str, ...] | None = None) -> list[Configuration]:
    """Stage 3 rows: every documented baseline (blocked if it has no run),
    then any other ``baseline_*`` model observed, then the S3.5 foundation
    comparators (``foundation``; default every one observed). A model
    registered under several (objective, beta) gets one row per
    registration, labelled with it, so two rows never read as duplicates."""
    observed = configs_in(ready, is_baseline)
    out: list[Configuration] = []

    def add(model: str, matches: list[tuple], required: bool) -> None:
        documented = model in BASELINE_MODELS or model in FOUNDATION_MODELS
        if not matches:
            if required:
                out.append(Configuration(baseline_label(model), ()))
            return
        for c in matches:
            if not documented:
                label = config_label(*c, tex=True)
            elif len(matches) == 1:
                label = baseline_label(model)
            else:
                label = f"{baseline_label(model)} ({config_label(*c, tex=True)})"
            out.append(Configuration(label, (c,)))

    for model in BASELINE_MODELS:
        add(model, [c for c in observed if c[0] == model], True)
    if not documented_only:
        for c in observed:
            if c[0] not in BASELINE_MODELS:
                add(c[0], [c], False)
    found = configs_in(ready, lambda k, g: k[0] in FOUNDATION_MODELS)
    for model in (FOUNDATION_MODELS if foundation is None else foundation):
        add(model, [c for c in found if c[0] == model], foundation is not None)
    return out


def all_configurations(ready: dict) -> list[Configuration]:
    """Every configuration on a reporting fold, one row each: the anchor, the
    journal model (arm C, D-067), the Stage 3 comparators, the S4.1 arms, the
    S4.2 arms and the remaining own-encoder arms (encoders pooled per arm by
    :func:`encoder_arm`), then anything else under its registry key. The
    journal model's encoders are taken by its own row and never reappear in
    the S4.OWN arm of the same objective."""
    grouped = _grouped(ready)
    long_models = getattr(ready, "long_models", frozenset())
    anchors = main_configurations(ready)
    comparators = [c for c in comparator_configurations(ready) if c.keys]
    taken = {k for c in anchors + comparators for k in c.keys}
    arms: dict[tuple, list[tuple]] = {}
    other: list[tuple] = []
    for key in sorted(grouped, key=str):
        if key in taken:
            continue
        arm = encoder_arm(*key, long_models)
        if arm is None:
            other.append(key)
        else:
            arms.setdefault(arm, []).append(key)
    return anchors + comparators + arm_configurations(arms) + [
        Configuration(_tex(FAMILY_LABELS[k[0]]) if k[0] in FAMILY_LABELS else config_label(*k, tex=True), (k,))
        for k in other]


def arm_configurations(arms: dict[tuple, list[tuple]]) -> list[Configuration]:
    """Pooled arms in paper order (:func:`arm_order`): S4.1 by
    :data:`OBJECTIVE_ORDER` then beta, exploratory (longer-budget) arms after
    their registered ones, then S4.2, then the own encoders (S4.OWN)."""
    return [Configuration(arm_label(*arm), tuple(sorted(keys, key=str)))
            for arm, keys in sorted(arms.items(), key=lambda item: arm_order(item[0]))]


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def config_folds(ready: dict, cfg: Configuration, columns) -> tuple[int, ...]:
    """The reporting folds a row pools in any of ``columns`` (paper-ready groups)."""
    wanted = {(col[0], col[1]) for col in columns}
    return tuple(sorted({split_fold(k[3]) for k in ready if (k[4], k[5]) in wanted and _in_cfg(cfg, k)}))


def _folds_tex(folds: tuple[int, ...]) -> str:
    """:func:`_folds_text` for a table cell (an ASCII en dash)."""
    return _folds_text(folds).replace("–", "--")


def fold_matched_layout(ready: dict, configs: list[Configuration], columns) -> list[Configuration | None]:
    """Body order of a table whose rows may cover different reporting folds.

    The anchor rows (:func:`anchor_configurations`) and every row on the
    anchor's own folds (the journal model first) come first, in ``configs``
    order. Each row on fewer folds (the S4.1 / S4.2 / S4.OWN arms and the
    SEP-token ST-MEM variant are fold 0; the anchor is folds 0--4) goes into a
    block per distinct fold set, opened by ``None`` (a midrule), the anchor
    restricted to exactly those folds (``"<anchor label>, fold 0"``, as in
    representation.tex and p1_curves.pdf) and, when it has rows there, the
    journal model restricted the same way, so the only references next to a
    fold-0 row are fold-0 references (D-052 item 6). A row with no paper-ready group (blocked or all
    ``--``) stays where it is; with no anchor rows there is nothing to match
    and the order is unchanged.
    """
    anchors = anchor_configurations(ready)
    journal = [j for j in registered_configurations(ready) + journal_configurations(ready) if j.keys]
    own = config_folds(ready, Configuration("", tuple(k for a in anchors for k in a.keys)), columns)
    main: list[Configuration] = []
    blocks: dict[tuple[int, ...], list[Configuration]] = {}
    for cfg in configs:
        if cfg in anchors:
            continue
        matched = tuple(f for f in config_folds(ready, cfg, columns) if f in own)
        if matched and matched != own:
            blocks.setdefault(matched, []).append(cfg)
        else:
            main.append(cfg)
    layout: list[Configuration | None] = [*anchors, *main]
    for folds, rows in blocks.items():
        layout.append(None)
        layout += [Configuration(f"{a.label}, {_folds_tex(folds)}", a.keys, folds) for a in anchors]
        # The journal model restricted to the same folds (D-067): only when it
        # has rows there, so a fold-0 block reads anchor / arm C / arms.
        layout += [m for j in journal
                   if config_folds(ready, (m := Configuration(f"{j.label}, {_folds_tex(folds)}", j.keys, folds)),
                                   columns)]
        layout += rows
    return layout


#: Under battery.tex's header: what the fold-matched anchor rows are for.
BATTERY_FOLD_NOTE = (
    f"Fold matching (D-052 item 6): a row on fewer reporting folds than the anchor (the S4.1 / S4.2 / S4.OWN "
    f"arms and the SEP-token ST-MEM variant: fold 0) sits below a midrule under the anchor restricted to the "
    f"same folds ('{ANCHOR_LABEL}, fold 0') and the journal model restricted the same way; compare it with "
    f"those rows only, never with the five-fold '{ANCHOR_LABEL}' row at the top."
)
#: Under every table that carries the reference rows (D-067, D-092, D-095).
JOURNAL_NOTE = (
    f"Reference rows (D-067, D-092): '{ANCHOR_LABEL}' is the CinC entry; '{REGISTERED_LABEL}' is the registered "
    "single model -- the same ST-MEM ViT-B per-lead MM-MAE with 12 per-lead heads, pretrained on MIMIC-IV-ECG "
    "v1.0 only and then continued 60 epochs on each reporting fold's training pool (fold 0: the D-064 pilot "
    f"encoder), pooled over five folds x 3 head seeds; '{JOURNAL_LABEL}' is the provenance-clean in-domain "
    "recipe (random initialisation, that fold's training pool only; D-066), kept as the comparison. E1 is at "
    "parity with the CinC entry's encoder, never better (A1 item 3 not met); its gain over arm C is largely "
    "acquisition-linked: it sits on the SaMi-Trop analogue and on a 120 Hz acquisition sub-chain (D-095). "
    "Neither own model carries the label-free-exposure caveat (D-047)."
)


def build_battery_table(ready: dict, out: Path) -> int:
    """Supplementary table: every configuration, one row each, pooled over
    reporting folds x head seeds (x pretrained encoders for an S4.1 / S4.2
    arm, so an arm is one row, not one row per encoder or run). Columns:
    :data:`BATTERY_COLUMNS`. The S4.x arms are fold 0 only; the anchor and
    Stage 3 rows pool five folds, so the fold-0 rows get their own
    fold-0 anchor reference row (:func:`fold_matched_layout`).

    Returns the number of blocked cells written.
    """
    blocked = 0
    body = []
    for cfg in fold_matched_layout(ready, all_configurations(ready), BATTERY_COLUMNS):
        if cfg is None:
            body.append(r"\midrule")
            continue
        cells = row_cells(ready, cfg, BATTERY_COLUMNS)
        blocked += sum(c == BLOCKED for c in cells)
        body.append(cfg.label + " & " + " & ".join(cells) + r" \\")
    _write_table(out, "l" + "r" * len(BATTERY_COLUMNS),
                 "Configuration & " + " & ".join(h for _, _, h in BATTERY_COLUMNS), body,
                 notes=(JOURNAL_NOTE,
                        "S4.1 / S4.2 arms: fold 0, pooled over their pretrained encoders and head seeds; "
                        "P1 was run on the first encoder of an arm only.",
                        "S4.OWN rows: own encoders pretrained from random initialisation (D-048, D-050), one "
                        "row per own-encoder arm and objective other than the reference rows (the arm C beta = 0 "
                        "pilot: fold 0; arm M: MIMIC-IV-ECG, five folds; S4C variants by recipe), never pooled into the S4.1 arms of the "
                        "same objective (those continue good_disco).",
                        BATTERY_FOLD_NOTE),
                 legend=True)
    return blocked


def build_phenotype_table(ready: dict, out: Path) -> int:
    """Table for S2.1: near-normal vs abnormal positives, both definitions,
    raw and duration-aware.

    One block per configuration -- the anchor, the journal model (arm C,
    D-067), then the Stage 3 baselines and the five-fold S3.5 comparators --
    each pooled over reporting folds and seeds. Rows: definition (six conduction labels -> ``P2_*``; ``normal_ecg``
    -> ``P2n_*``) x frame (:data:`PHENOTYPE_FRAMES`: raw, ``L2_*``, ``DA_*``).
    Columns: :data:`PHENOTYPE_COLUMNS`. DA has no gap producer and no
    ``normal_ecg`` abnormal stratum, so those cells are ``--``.
    """
    configs = main_configurations(ready) + [
        c for c in comparator_configurations(ready, documented_only=True, foundation=FOUNDATION_TABLE_MODELS)
        if c.keys]
    blocked = 0
    body: list[str] = []
    for i, cfg in enumerate(configs):
        if i:
            body.append(r"\midrule")
        body.append(f"\\textit{{{cfg.label}}}" + " &" * len(PHENOTYPE_COLUMNS) + r" \\")
        models = present(ready, cfg)
        for prefix, deflabel in PHENOTYPE_DEFINITIONS:
            for frame, framelabel in PHENOTYPE_FRAMES:
                cells = [cell(ready, cfg, f"{frame}{prefix}_{stratum}", metric, models=models)
                         for stratum, metric, _ in PHENOTYPE_COLUMNS]
                if all(c == NOT_MEASURED for c in cells):
                    # A frame the configuration never registers (the random
                    # ranking has no DA rows by design): drop the row and its
                    # '--' log entries rather than print a row of dashes.
                    del NOT_MEASURED_CELLS[-len(cells):]
                    continue
                blocked += sum(c == BLOCKED for c in cells)
                body.append(f"\\quad {deflabel}, {framelabel} & " + " & ".join(cells) + r" \\")
    header = "Definition, frame & " + " & ".join(label for _, _, label in PHENOTYPE_COLUMNS)
    _write_table(out, "l" + "r" * len(PHENOTYPE_COLUMNS), header, body,
                 legend=True, notes=("Frames: raw; L2 = records >= 8 s at 2% prevalence; "
                                     "DA = duration offset removed (S1.8, D-035).", JOURNAL_NOTE))
    return blocked


#: Main-text phenotype table (11_PAPER_STRATEGY section 4, Table 3): the six-label definition on the
#: duration-aware frame only (``L2_*``; review 2026-11-16: the offset-removed ``DA_*`` rows stay in phenotype.tex,
#: the supplement) for the three reference encoders, every documented ECG-based comparator family (gradient
#: boosting added 2026-11-13) and the two logistic models (labels; age and sex only). Raw and normal_ecg rows stay in
#: phenotype.tex, so this table shows no raw P2 row and D-035 holds trivially. Labels are the paper's display names
#: (internal labels such as E1 and arm C are not defined in the main text); keys are the build labels of
#: :func:`main_configurations` and :func:`comparator_configurations`, in table order.
PHENOTYPE_MAIN_FRAME = "L2_"
PHENOTYPE_MAIN_DEFINITION = ("P2", "six-label")
PHENOTYPE_MAIN_ROWS: dict[str, str] = {
    # plain model names (author request 2026-12-17): the paper's three defined names, then conventional names
    REGISTERED_LABEL: "SwissBeatsNet",
    ANCHOR_LABEL: "SwissBeatsNet (original)",
    JOURNAL_LABEL: "SwissBeatsNet (in-domain only)",
    BASELINE_MODELS["baseline_resnet1d"]: "ResNet-1D",
    BASELINE_MODELS["baseline_jidling_ref"]: "Jidling et al.",
    FOUNDATION_MODELS["stmem_offshelf"]: "ST-MEM",
    BASELINE_MODELS["baseline_classical_gbm"]: "Gradient boosting",
    BASELINE_MODELS["baseline_demographics_plus_labels"]: "LR (age, sex, labels)",
    # The non-ECG reference (review 2026-11-13, V-01): the text says "every ECG-based model family" shows the gap;
    # this row shows the model that reads no ECG and has none.
    BASELINE_MODELS["baseline_demographics"]: "LR (age, sex)",
}
#: Folds a fold-clustered interval needs (t on n_folds - 1 degrees of freedom).
MIN_CLUSTER_FOLDS = 2


def cell_rows(ready: dict, cfg: Configuration, eval_set: str, metric: str) -> list[dict]:
    """The rows :func:`cell` pools for one configuration and column."""
    return [r for k, g in ready.items() if k[4] == eval_set and k[5] == metric and _in_cfg(cfg, k) for r in g]


def fold_clustered(group: list[dict]) -> dict | None:
    """Mean over reporting folds of the per-fold mean over rows (head seeds), with the fold-clustered 95% t interval
    (:func:`src.eval.metrics.fold_clustered_interval`); ``None`` with fewer than :data:`MIN_CLUSTER_FOLDS` folds."""
    from src.eval.metrics import fold_clustered_interval

    per_fold: dict[int, list[float]] = {}
    for r in group:
        k = split_fold(r["split"])
        if k is not None:
            per_fold.setdefault(k, []).append(float(r["value"]))
    if len(per_fold) < MIN_CLUSTER_FOLDS:
        return None
    return fold_clustered_interval({k: sum(v) / len(v) for k, v in per_fold.items()})


def fmt_clustered(group: list[dict] | None, digits: int = 3) -> str | None:
    """A cell: mean over rows with the fold-clustered interval (not the envelope :func:`fmt` prints); ``None`` when
    the interval cannot be formed. With every fold holding the same number of seeds the mean equals :func:`fmt`'s."""
    c = fold_clustered(group or [])
    if c is None:
        return None
    mean = sum(r["value"] for r in group) / len(group)
    return f"{mean:.{digits}f} \\small{{[{c['ci_low']:.{digits}f}, {c['ci_high']:.{digits}f}]}}"


def build_phenotype_main_table(ready: dict, out: Path) -> int:
    """Main-text Table 3: near-normal vs abnormal positives, six-label definition, duration-aware frame.

    One row per configuration of :data:`PHENOTYPE_MAIN_ROWS`, in that order. Level cells are
    :func:`build_phenotype_table`'s L2 cells (mean over 15 runs with the envelope of per-run intervals). The gap cell
    shows the same mean with the fold-clustered 95% interval instead of the envelope (review 2026-11-16, M4):
    per-fold mean over head seeds, t over the reporting folds. A configuration with no registry row keeps blocked
    cells; a gap whose rows span fewer than two folds is ``--``.
    """
    configs = {c.label: c for c in main_configurations(ready) + comparator_configurations(
        ready, documented_only=True, foundation=FOUNDATION_TABLE_MODELS)}
    prefix = PHENOTYPE_MAIN_DEFINITION[0]
    blocked = 0
    body: list[str] = []
    for key, label in PHENOTYPE_MAIN_ROWS.items():
        cfg = configs.get(key)
        if cfg is None:  # a reference model the registry does not hold at all (no E1 / arm C rows)
            continue
        models = present(ready, cfg)
        cells = []
        for stratum, metric, _ in PHENOTYPE_COLUMNS:
            es = f"{PHENOTYPE_MAIN_FRAME}{prefix}_{stratum}"
            c = cell(ready, cfg, es, metric, models=models)
            if stratum == "gap" and c not in (BLOCKED, NOT_MEASURED):
                clustered = fmt_clustered(cell_rows(ready, cfg, es, metric))
                if clustered is None:
                    NOT_MEASURED_CELLS.append((_CURRENT_TABLE[0], cfg.label, es, metric,
                                               f"fewer than {MIN_CLUSTER_FOLDS} reporting folds: no fold-clustered "
                                               "interval"))
                    c = NOT_MEASURED
                else:
                    c = clustered + (PARTIAL_MARK if c.endswith(PARTIAL_MARK) else "")
            cells.append(c)
        blocked += sum(c == BLOCKED for c in cells)
        body.append(f"{label} & " + " & ".join(cells) + r" \\")
    header = "Model & " + " & ".join(label for _, _, label in PHENOTYPE_COLUMNS)
    _write_table(out, "l" + "r" * len(PHENOTYPE_COLUMNS), header, body,
                 legend=True, notes=("Main-text subset of phenotype.tex: six-label definition, L2 frame only "
                                     "(records >= 8 s at 2% prevalence, duration-aware). Raw, DA (offset-removed) "
                                     "and normal_ecg rows are in phenotype.tex (supplement).",
                                     "Gap column (review 2026-11-16, M4): mean over 15 runs [fold-clustered 95% t "
                                     "interval: mean over head seeds per reporting fold, t over the five folds], "
                                     "not the envelope of per-run intervals the level columns show. It omits "
                                     "encoder-pretraining variance and is anti-conservative (overlapping training "
                                     "pools; Nadeau-Bengio corrected intervals: S9.phenotype:clustered.L2_P2_gap "
                                     "notes). The gap is paired on an equal-positive frame (n_eq per arm, shared "
                                     "negatives), so it is not the difference of the level columns (M6).",
                                     JOURNAL_NOTE))
    return blocked


#: Caption instructions written under the baselines table header. D-047
#: suspended D-046: the pretraining corpus of the anchor's encoder is
#: unresolved, so the transductive-exposure caveat applies to the anchor as
#: well as to ST-MEM until the authors settle it.
BASELINES_NOTES = (
    "D-047: the pretraining corpus of the anchor's encoder (good_disco) is UNRESOLVED -- the author stated "
    "MIMIC-IV-ECG (D-046, suspended), the CinC paper states pooled CODE-15%, SaMi-Trop and PTB-XL with a "
    "record-level split. Until the authors resolve it, the anchor may have seen every reporting-fold record "
    "without labels, and every anchor-vs-baseline margin carries that caveat; the caption must say so.",
    "ST-MEM's published pretraining included CODE-15%, so it too may have seen reporting-fold records without "
    "labels -- the caption must say so for the ST-MEM rows.",
    f"D-067/D-092: the provenance-clean comparisons are '{REGISTERED_LABEL}' and '{JOURNAL_LABEL}' (below "
    "the anchor): one encoder per reporting fold whose pretraining corpus is documented (MIMIC-IV-ECG v1.0 "
    "and/or that fold's training pool only; D-048, D-066, D-092), five folds x 3 head seeds like every row "
    "here, so they carry no label-free-exposure caveat. Fold-0-only own-encoder rows (the beta = 0 pilot) are in battery.tex: compare them with its "
    f"'{ANCHOR_LABEL}, fold 0' row, never with the five-fold anchor row of this table (D-052 item 6).",
    "D-041: the Jidling et al. row is their reference implementation as run.",
)


def build_baselines_table(ready: dict, out: Path) -> int:
    """Table for S3.9: every Stage 3 baseline and the five-fold S3.5 ST-MEM
    comparators against the anchor.

    One row per documented baseline (:data:`BASELINE_MODELS`, then
    :data:`FOUNDATION_TABLE_MODELS`) whatever its objective, in the documented
    order; one without a run keeps its row blocked so the count states how
    many are still missing. Any other ``baseline_*`` model observed is
    appended under its raw name. The anchor follows a midrule as the
    reference, then the journal model (arm C, D-067). The SEP-token ST-MEM
    variant (fold 0, exploratory) is in the battery, not here; its rows never
    pool into the native row (:func:`digest.disambiguate`).
    """
    rows = comparator_configurations(ready, foundation=FOUNDATION_TABLE_MODELS)
    blocked = 0
    body = []

    def emit(cfg: Configuration) -> None:
        nonlocal blocked
        cells = row_cells(ready, cfg, BASELINE_COLUMNS)
        blocked += sum(c == BLOCKED for c in cells)
        body.append(f"{cfg.label} & " + " & ".join(cells) + r" \\")

    # The reference rows open the table, as in every other results table.
    for cfg in main_configurations(ready):
        emit(cfg)
    body.append(r"\midrule")
    for cfg in rows:
        emit(cfg)
    _write_table(out, "l" + "r" * len(BASELINE_COLUMNS),
                 "Method & " + " & ".join(h for _, _, h in BASELINE_COLUMNS), body,
                 legend=True, notes=BASELINES_NOTES)
    return blocked


def objective_arms(ready: dict, model: str | None = None) -> dict[tuple[str, float | None], list[tuple]]:
    """(arm, beta) -> the (model, objective, beta) configurations pooled into it.

    Configurations are the S4.1 head-fit groups (:func:`is_study`), one per
    pretraining run_id; ``none_joint`` is its own arm under either spelling
    (:func:`digest.study_objective`). ``model`` restricts to one encoder.
    """
    arms: dict[tuple[str, float | None], list[tuple]] = {}
    for cfg in configs_in(ready, lambda k, g: (model is None or k[0] == model) and is_study(k, g)):
        arm = study_objective(cfg[0], cfg[1]) or cfg[1]
        arms.setdefault((arm, cfg[2]), []).append(cfg)

    def order(item: tuple) -> tuple:
        (arm, beta), _ = item
        rank = OBJECTIVE_ORDER.index(arm) if arm in OBJECTIVE_ORDER else len(OBJECTIVE_ORDER)
        return (rank, arm, -1.0 if beta is None else float(beta))

    return dict(sorted(arms.items(), key=order))


def build_objective_table(ready: dict, out: Path, model: str | None = None) -> int:
    """Table for S4.1: objective x beta over the battery, backbone fixed.

    One row per (objective arm, beta). A cell pools every encoder of the arm
    -- the head fits carry ``model=<pretrain run_id>``, one per pretraining
    seed -- and all their head seeds, across reporting folds. Columns:
    :data:`OBJECTIVE_COLUMNS` (raw P2 beside L2, D-035; no P1, see there).
    ``model`` (``OBJECTIVE_MODEL`` / ``--objective-model``) restricts the
    table to one encoder. With no S4.1 group in the registry the table has
    one blocked row per arm the sweep documents at beta unknown, so the
    blocked count is honest. ``*_e30`` arms are the longer-budget runs
    registered after ``registration-v1`` (D-025) and are labelled exploratory.
    The per-encoder numbers are in the digest.
    """
    model = OBJECTIVE_MODEL if model is None else model
    arms = objective_arms(ready, model) or {(arm, None): [] for arm in OBJECTIVE_ORDER}
    blocked = 0
    body = []
    for (arm, beta), configs in arms.items():
        cfg = Configuration(_tex(arm), tuple(configs))
        cells = row_cells(ready, cfg, OBJECTIVE_COLUMNS)
        blocked += sum(c == BLOCKED for c in cells)
        beta_cell = "--" if beta is None else f"{beta:g}"
        name = _tex(arm) + (" (exploratory)" if arm.endswith("_e30") else "")
        body.append(f"{name} & {beta_cell} & " + " & ".join(cells) + r" \\")
    _write_table(
        out,
        "lr" + "r" * len(OBJECTIVE_COLUMNS),
        "Objective & $\\beta$ & " + " & ".join(h for _, _, h in OBJECTIVE_COLUMNS),
        body,
        legend=True, notes=("Fold 0; each arm pools its pretrained encoders x head seeds. Clustered intervals for arm "
               "contrasts are not these envelopes (DIAGNOSIS.md S4.1 caveat).",
               f"Reference: battery.tex's '{ANCHOR_LABEL}, fold 0' row, never a five-fold anchor row "
               "(baselines.tex, the top of battery.tex): D-052 item 6."),
    )
    return blocked


# ---- S2.3 representation, gated at the arm level -----------------------------

#: Minimum distinct replicates of an arm-level representation cell (rule 5).
MIN_REPLICATES = 3
#: The S4.1 / S4.2 arms were pretrained and probed on fold 0. Encoders of the
#: S4X stage-2 ``none`` control on other folds (``none_per_lead_b0_f1_s*``)
#: carry the S4.1 ``none`` arm's name and S2.3 rows too; restricting the
#: representation table to fold 0 keeps them out of the S4.1 arm.
REPRESENTATION_FOLDS = (0,)


def arm_level_ready(rows: list[dict], long_models: frozenset = frozenset(),
                    *, min_replicates: int = MIN_REPLICATES,
                    folds: tuple[int, ...] | None = REPRESENTATION_FOLDS) -> dict[tuple, list[dict]]:
    """S2.3 rows of the S4.1 / S4.2 encoders that may be cited, pooled per arm.

    Why a separate gate: ``src/compass/representation.py`` probed each
    pretrained encoder once (probe seed 0) and registered the rows under
    ``model=<pretrain run_id>``, so every per-model registry group has one
    seed and :func:`paper_ready` rejects it. For a property of an arm's
    representation the unit of replication is the pretraining run: the arm's
    three encoders are three independent replicates. The >= 3 requirement of
    project rule 5 is therefore applied here at the arm level, counting
    distinct (encoder, seed) pairs, with the other two conditions unchanged
    (a bootstrap CI on every row, nothing provisional). Only centred rows
    enter (D-034): the uncentred ``S23_interlead_cosine_{cls,mean}`` rows are
    excluded here, before any table can ask for them.

    Returns ``(task, arm, beta, exploratory, split, eval_set, metric) -> rows``
    for reporting splits only (and only ``folds``, default
    :data:`REPRESENTATION_FOLDS`; ``None`` keeps every reporting fold).
    """
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        es = r["eval_set"]
        if not es.startswith("S23_") or es in SUPERSEDED_EVAL_SETS or not is_reporting_split(r["split"]):
            continue
        if folds is not None and split_fold(r["split"]) not in folds:
            continue
        if is_anchor_config(r["model"], r["objective"], r.get("beta")):
            continue
        if is_journal_config(r["model"], r["objective"], r.get("beta")) or is_registered_config(
                r["model"], r["objective"], r.get("beta")):
            continue  # arm C and E1 have their own five-fold rows (3 probe seeds per fold), not arm rows
        arm = encoder_arm(r["model"], r["objective"], r.get("beta"), long_models)
        if arm is None:
            continue
        groups.setdefault(arm + (r["split"], es, r["metric"]), []).append(r)
    ready = {}
    for key, g in groups.items():
        if any(r["provisional"] for r in g) or any(r.get("ci_low") is None for r in g):
            continue
        if len({(r["model"], r["seed"]) for r in g}) < min_replicates:
            continue
        ready[key] = g
    return ready


def build_representation_table(ready: dict, out: Path) -> int:
    """Table for S2.3 / S4.1 / S4.2 (D-034): centred representation geometry
    and linear content, CLS token.

    First the two references over their five reporting folds (D-067): the
    anchor and the journal model (arm C; one encoder per fold, 3 probe seeds
    each, so its per-fold groups are paper-ready like the anchor's). Then,
    after a midrule, one row per S4.1 / S4.2 / remaining own-encoder arm on
    fold 0, each cell pooling the arm's encoders under the arm-level gate of
    :func:`arm_level_ready` (``ready.arm_repr``), and the anchor's fold 0 as
    their reference. Columns: :data:`REPRESENTATION_COLUMNS` -- never the
    uncentred cosine.
    """
    arm_repr: dict = getattr(ready, "arm_repr", {})
    arms = sorted({k[:4] for k in arm_repr} | set(getattr(ready, "repr_arms_seen", ())), key=arm_order)
    blocked = 0
    body = []
    for cfg in main_configurations(ready):
        folds = config_folds(ready, cfg, REPRESENTATION_COLUMNS)
        if folds:
            cfg = Configuration(f"{cfg.label}, {_folds_tex(folds)}", cfg.keys, folds)
        cells = row_cells(ready, cfg, REPRESENTATION_COLUMNS)
        blocked += sum(c == BLOCKED for c in cells)
        body.append(cfg.label + " & " + " & ".join(cells) + r" \\")
    body.append(r"\midrule")
    for arm in arms:
        cells = []
        for col in REPRESENTATION_COLUMNS:
            es, metric = col[0], col[1]
            pooled = [r for k, g in arm_repr.items() if k[:4] == arm and k[5] == es and k[6] == metric for r in g]
            if len(recorded_policies(pooled)) > 1:
                cells.append(BLOCKED)
            elif pooled:
                cells.append(fmt(pooled, _digits(col)))
            else:
                NOT_MEASURED_CELLS.append((_CURRENT_TABLE[0], arm_label(*arm), es, metric,
                                           f"no row passes the arm-level gate (>= {MIN_REPLICATES} "
                                           "(encoder, seed) replicates, CI on every row, none provisional)"))
                cells.append(NOT_MEASURED)
        blocked += sum(c == BLOCKED for c in cells)
        body.append(arm_label(*arm) + " & " + " & ".join(cells) + r" \\")
    if not arms:
        body.append(f"S4.1 / S4.2 arms & " + " & ".join([BLOCKED] * len(REPRESENTATION_COLUMNS)) + r" \\")
        blocked += len(REPRESENTATION_COLUMNS)
    body.append(r"\midrule")
    for cfg in anchor_configurations(ready, folds=(0,)):
        cfg = Configuration(cfg.label + ", fold 0", cfg.keys, cfg.folds)
        cells = row_cells(ready, cfg, REPRESENTATION_COLUMNS)
        blocked += sum(c == BLOCKED for c in cells)
        body.append(cfg.label + " & " + " & ".join(cells) + r" \\")
    _write_table(out, "l" + "r" * len(REPRESENTATION_COLUMNS),
                 "Configuration & " + " & ".join(col[2] for col in REPRESENTATION_COLUMNS), body,
                 legend=True, notes=("Arms: one probe seed per pretrained encoder; the >=3 rule is applied per arm "
                                     "over "
                        "distinct (encoder, seed) replicates (build.arm_level_ready). Centred rows only (D-034).",
                                     "Top block: the anchor and the journal model over their reporting folds "
                                     "(3 probe seeds per fold, per-group paper_ready); the arms below are fold 0 "
                                     "and compare with the fold-0 anchor row only (D-052 item 6).",
                                     JOURNAL_NOTE))
    return blocked


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

#: Fixed categorical order (dataviz palette, light surface); a highlighted
#: series keeps its colour across corruption panels. Hues are never invented:
#: past eight highlighted series the rest are drawn as unlabelled context
#: lines (:data:`CONTEXT_COLOUR`), never dropped.
SERIES_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MAX_SERIES = len(SERIES_COLOURS)
#: Muted ink (dataviz palette) for the context lines of p1_curves.pdf.
CONTEXT_COLOUR = "#898781"
#: The S4.1 arms highlighted in p1_curves.pdf as the controls of every
#: alignment arm: no alignment, per-lead and joint encoder (D-019, D-025).
P1_CONTROL_ARMS = ("none", NONE_JOINT)
#: Where the configurations drawn as unlabelled context lines can be read.
#: Paper-facing pointer (no repository paths in a printed figure): the worst-corruption cell of every configuration is
#: in the supplement's battery table (table S1, tables/battery.tex); per-tier rows are in the registry.
P1_POINTER = "Worst corruption per configuration: supplementary table S1"


def p1_series(ready: dict) -> dict[tuple, dict[str, dict[int, list[dict]]]]:
    """config -> corruption -> tier -> pooled rows, for metric delta_tpr_at_5."""
    series: dict[tuple, dict[str, dict[int, list[dict]]]] = {}
    for k, g in ready.items():
        m = _P1_SET.match(k[4])
        if not m or k[5] != GAP_METRIC:
            continue
        cfg = (k[0], k[1], k[2])
        series.setdefault(cfg, {}).setdefault(m["corruption"], {}).setdefault(int(m["tier"]), []).extend(g)
    return series


@dataclass(frozen=True)
class P1Series:
    """One line of p1_curves.pdf: the registry keys it pools (an arm pools
    its encoders, as in the tables), the reporting folds it is restricted
    to, and its role -- ``reference`` (the anchor, all its folds),
    ``matched`` (the anchor on exactly the folds the arms cover, so the arms
    are compared like with like), ``control`` (:data:`P1_CONTROL_ARMS`) or
    ``context`` (every other configuration, unlabelled)."""

    label: str
    keys: tuple[tuple, ...]
    folds: tuple[int, ...]
    role: str


def _folds_text(folds: tuple[int, ...]) -> str:
    if len(folds) == 1:
        return f"fold {folds[0]}"
    if list(folds) == list(range(folds[0], folds[-1] + 1)):
        return f"folds {folds[0]}–{folds[-1]}"
    return "folds " + ", ".join(map(str, folds))


def p1_plan(ready: dict) -> list[P1Series]:
    """Every configuration with P1 rows, as explicitly chosen lines.

    Order and roles: the anchor on all its reporting folds; the anchor again
    on each distinct fold set the other lines cover when that differs from
    its own (the S4.x arms are fold 0 -- comparing them with a five-fold
    anchor would not be like with like); the journal model (arm C, D-067; its
    fold encoders pooled into one ``reference`` line); the
    :data:`P1_CONTROL_ARMS`; then
    every other configuration in table order (S4.1, S4.2, own encoders,
    anything else), as context. Encoders of one arm pool into one line
    (:func:`encoder_arm`). Nothing is dropped: at most :data:`MAX_SERIES`
    lines get a colour, the rest are context lines.
    """
    series = p1_series(ready)
    rows_of = {cfg: [r for per in series[cfg].values() for t in per.values() for r in t] for cfg in series}

    def folds_of(keys) -> tuple[int, ...]:
        return tuple(sorted({split_fold(r["split"]) for k in keys for r in rows_of[k]}))

    long_models = getattr(ready, "long_models", frozenset())
    anchors = [cfg for cfg in sorted(series, key=str) if is_anchor(cfg, rows_of[cfg])]
    journal = [cfg for cfg in sorted(series, key=str) if cfg not in anchors and is_journal(cfg)]
    registered = [cfg for cfg in sorted(series, key=str) if cfg not in anchors and is_registered(cfg)]
    families: dict[tuple, list[tuple]] = {}
    for cfg in sorted(series, key=str):
        if cfg in anchors or cfg in journal or cfg in registered:
            continue
        arm = encoder_arm(*cfg, long_models)
        families.setdefault(("arm", arm) if arm is not None else ("config", cfg), []).append(cfg)

    def order(item):
        (kind, ident), _ = item
        return (0, arm_order(ident)) if kind == "arm" else (1, (str(ident),))

    others: list[P1Series] = []
    for (kind, ident), keys in sorted(families.items(), key=order):
        if kind == "arm":
            control = ident[0] == STUDY_TASK and ident[1] in P1_CONTROL_ARMS and not ident[3]
            label = arm_label(*ident, tex=False)
        else:
            control, label = False, config_label(*ident)
        others.append(P1Series(label, tuple(keys), folds_of(keys), "control" if control else "context"))

    plan: list[P1Series] = []
    for cfg in anchors:
        own = folds_of([cfg])
        name = ANCHOR_NAME if len(anchors) == 1 else config_label(*cfg)
        plan.append(P1Series(f"{name}, {_folds_text(own)}", (cfg,), own, "reference"))
        for fs in dict.fromkeys(s.folds for s in others):
            matched = tuple(f for f in fs if f in own)
            if matched and matched != own:
                plan.append(P1Series(f"{name}, {_folds_text(matched)} (fold-matched)", (cfg,), matched, "matched"))
    if registered:
        # D-092: the registered model (E1 alone) beside the anchor, its fold encoders pooled into one line.
        fs = folds_of(registered)
        plan.append(P1Series(f"{REGISTERED_NAME}, {_folds_text(fs)}", tuple(registered), fs, "reference"))
    if journal:
        # D-067: arm C beside the anchor, its fold encoders pooled into one line.
        fs = folds_of(journal)
        plan.append(P1Series(f"{ARM_C_NAME}, {_folds_text(fs)}", tuple(journal), fs, "reference"))
    plan += [s for s in others if s.role == "control"] + [s for s in others if s.role == "context"]
    # Colour budget: the matched anchor shares its anchor's colour; past
    # MAX_SERIES coloured lines a control becomes context, never dropped.
    coloured = 0
    for i, s in enumerate(plan):
        if s.role in ("reference", "control"):
            coloured += 1
            if coloured > MAX_SERIES:
                plan[i] = P1Series(s.label, s.keys, s.folds, "context")
    return plan


def p1_note(plan: list[P1Series]) -> str:
    """The text under p1_curves.pdf: what the grey lines are and where their
    numbers are (battery.tex holds P1 worst; objective.tex has no P1)."""
    context = [s for s in plan if s.role == "context"]
    if not context:
        return P1_POINTER + "."
    folds = sorted({f for s in context for f in s.folds})
    n = len(context)
    return (f"Light grey lines without markers: {n} further configuration{'s' if n != 1 else ''} "
            f"({_folds_text(tuple(folds))}), unlabelled. {P1_POINTER}.")


def _p1_line(series: dict, line: P1Series, corruption: str) -> dict[int, list[dict]]:
    """tier -> the rows of ``line`` for one corruption, restricted to its folds."""
    tiers: dict[int, list[dict]] = {}
    for cfg in line.keys:
        for t, rows in series[cfg].get(corruption, {}).items():
            keep = [r for r in rows if split_fold(r["split"]) in line.folds]
            if keep:
                tiers.setdefault(t, []).extend(keep)
    return tiers


def build_p1_curves(ready: dict, out: Path) -> int:
    """Figure for S2.4 / S1.2: delta TPR@5% against severity, per corruption.

    One panel per corruption, x = severity tier, y = TPR(clean) -
    TPR(corrupted) so up is worse. The lines are chosen by :func:`p1_plan`,
    not by name: the anchor (all folds), the anchor on the arms' folds
    (open markers, same colour), the registered model and arm C when they
    have P1 rows, the S4.1 no-alignment controls, each with its CI envelope
    as a band; every other configuration is a thin grey context line, and
    :func:`p1_note` (in the caption) says where its numbers are. Drawn with
    :mod:`scripts.paper.figstyle` at 15 cm: models keep their fixed styles
    (display labels, never internal names), the controls are ink series, and
    the figure is written as ``<out>`` (PDF), ``<out stem>.png`` and
    ``<out stem>.caption.md``. Layout (figure review P1-2): the corruption with the largest drop is panel (a); the
    others share its scale in a strip (b), so that flat curves read as flat. Returns the number of lines drawn; 0 means
    the figure was skipped because no paper-ready ``P1_<corruption>_s<tier>``
    row exists yet, and nothing is written.
    """
    series = p1_series(ready)
    if not series:
        print(f"skip {out}: no paper-ready P1_<corruption>_s<tier> rows with delta_tpr_at_5")
        return 0
    plan = p1_plan(ready)
    for line in plan:
        print(f"  p1_curves: {line.role:<9} {line.label} [{_folds_text(line.folds)}]")

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from scripts.paper import figstyle as fs

    #: display names of the P1 corruptions (src/compass/p1_corruptions.py)
    names = {"baseline_wander": "Baseline wander", "calibration": "Gain (calibration) error",
             "emg_burst": "Muscle-noise bursts", "lead_dropout": "Lead dropout", "powerline_50": "50 Hz mains",
             "powerline_60": "60 Hz mains", "resample": "Resampling"}
    control_styles = [dict(color=fs.INK, marker="x", linestyle=(0, (1.0, 1.0)), markerfacecolor=fs.INK),
                      dict(color=fs.INK_2, marker="+", linestyle=(0, (4.0, 1.2, 1.0, 1.2, 1.0, 1.2)),
                           markerfacecolor=fs.INK_2)]

    def model_of(line: P1Series) -> str:
        for cfg in line.keys:
            key = fs.model_key(cfg[0])
            if key in ("e1", "anchor", "arm_c", "arm_m"):
                return key
        if line.role == "reference" and any(is_registered(cfg) for cfg in line.keys):
            return "e1"
        if line.role == "reference" and any(is_journal(cfg) for cfg in line.keys):
            return "arm_c"
        return "anchor"

    def control_label(line: P1Series) -> str:
        objective = str(line.keys[0][1])
        if objective == NONE_JOINT or "joint" in str(line.keys[0][0]):
            return f"No alignment, joint encoder, {_folds_text(line.folds)}"
        if objective == "none":
            return f"No alignment, per-lead encoder, {_folds_text(line.folds)}"
        return line.label

    context = [s for s in plan if s.role == "context"]
    highlighted = [s for s in plan if s.role != "context"]
    styles: dict[int, dict] = {}
    n_control = 0
    for line in highlighted:
        if line.role in ("reference", "matched"):
            st = fs.internal_style(model_of(line))
            label = f"{st.label}, {_folds_text(line.folds)}" + (" (fold-matched)" if line.role == "matched" else "")
            kw = dict(color=st.colour, marker=st.marker, linestyle=st.linestyle, markeredgecolor=st.colour,
                      markerfacecolor=fs.SURFACE if line.role == "matched" else st.colour,
                      linewidth=0.9 if line.role == "matched" else 1.2)
            # bands only for the two named model lines: overlapping bands mix to an unreadable tint (review P1-3)
            band = None if line.role == "matched" else dict(color=st.colour, alpha=0.13)
        else:
            kw = dict(control_styles[n_control % len(control_styles)], markeredgecolor=None, linewidth=1.0)
            kw["markeredgecolor"] = kw["color"]
            band = None
            label = control_label(line)
            n_control += 1
        styles[id(line)] = dict(kw=kw, band=band, label=label)
    ctx = fs.model_style("context")

    corruptions = sorted({c for per in series.values() for c in per})

    def mean_curve(line: P1Series, corruption: str):
        tiers = _p1_line(series, line, corruption)
        xs = sorted(tiers)
        return xs, [sum(r["value"] for r in tiers[t]) / len(tiers[t]) for t in xs], tiers

    # The informative corruption leads as a full panel; the others share its scale in a compact strip, where their
    # flat curves read as flat (figure review P1-2). Chosen by the data: the largest mean drop of the named lines.
    def peak(c: str) -> float:
        vals = [v for line in highlighted for v in mean_curve(line, c)[1]]
        return max(vals) if vals else float("-inf")

    focus = max(corruptions, key=peak)
    others = [c for c in corruptions if c != focus]
    strip_names = {"baseline_wander": "Baseline\nwander", "calibration": "Gain\nerror",
                   "emg_burst": "Muscle-noise\nbursts", "lead_dropout": "Lead\ndropout",
                   "powerline_50": "50 Hz\nmains", "powerline_60": "60 Hz\nmains", "resample": "Resampling"}

    def draw(ax, corruption: str, *, small: bool) -> set[int]:
        ticks: set[int] = set()
        for line in context:
            xs, means, _ = mean_curve(line, corruption)
            if xs:
                ticks |= set(xs)
                ax.plot(xs, means, color=ctx.colour, linewidth=0.8 if small else 1.0, zorder=1)
        for line in highlighted:
            xs, means, tiers = mean_curve(line, corruption)
            if not xs:
                continue
            ticks |= set(xs)
            sty = styles[id(line)]
            if sty["band"] is not None:
                lo = [min(r["ci_low"] for r in tiers[t]) for t in xs]
                hi = [max(r["ci_high"] for r in tiers[t]) for t in xs]
                ax.fill_between(xs, lo, hi, linewidth=0, zorder=2, **sty["band"])
            ax.plot(xs, means, markersize=3.0 if small else 4.0, markeredgewidth=0.8, zorder=3, **sty["kw"])
        fs.reference_line(ax, 0.0, color=fs.INK_2, linewidth=0.6)
        ax.set_xticks(sorted(ticks))
        if ticks:
            ax.set_xlim(min(ticks) - 0.3, max(ticks) + 0.3)
        return ticks

    ylabel = "Drop in TPR@5%\n(clean \u2212 corrupted)"
    handles = [Line2D([], [], markersize=4.0, markeredgewidth=0.9, label=styles[id(s)]["label"],
                      **styles[id(s)]["kw"]) for s in highlighted]
    if context:
        handles.append(Line2D([], [], color=ctx.colour, linewidth=1.0, label=f"{ctx.label} ({len(context)})"))
    with plt.rc_context():
        fig = fs.new_figure("double", 10.2 if others else 6.4)[0]
        fig.clf()
        if others:
            top, bottom = fig.subfigures(2, 1, height_ratios=[1.9, 1.0], hspace=0.03)
        else:
            top, bottom = fig, None
        ax_main, ax_leg = top.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.0, 0.95]))
        draw(ax_main, focus, small=False)
        ax_main.text(0.03, 0.97, names.get(focus, focus.replace("_", " ").capitalize()), transform=ax_main.transAxes,
                     ha="left", va="top", fontsize=fs.FONT_SIZES["small"], color=fs.INK)
        ax_main.set_xlabel("Severity tier")
        ax_main.set_ylabel(ylabel)
        lo_, hi_ = ax_main.get_ylim()
        ax_main.set_ylim(lo_, hi_ + 0.12 * (hi_ - lo_))
        ax_leg.set_axis_off()
        ax_leg.legend(handles=handles, loc="center left", handlelength=2.6, borderaxespad=0.0)
        fs.panel_label(ax_main, "a", x=0.0)
        if others:
            strip = bottom.subplots(1, len(others), sharey=True)
            strip = list(strip) if len(others) > 1 else [strip]
            for ax, corruption in zip(strip, others):
                draw(ax, corruption, small=True)
                ax.set_title(strip_names.get(corruption, corruption.replace("_", " ").capitalize()),
                             fontsize=fs.FONT_SIZES["small"], pad=2.0)
                ax.set_ylim(*ax_main.get_ylim())
            from matplotlib.ticker import FormatStrFormatter

            for ax in strip[1:]:
                ax.tick_params(axis="y", labelleft=False)
            strip[0].set_yticks([t for t in ax_main.get_yticks() if ax_main.get_ylim()[0] <= t <= ax_main.get_ylim()[1]][::2])
            strip[0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            strip[0].set_ylabel(ylabel)
            bottom.supxlabel("Severity tier", fontsize=fs.FONT_SIZES["base"])
            fs.panel_label(strip[0], "b", x=0.0, dy_pt=16.0)
        out.parent.mkdir(parents=True, exist_ok=True)
        fs.savefig(fig, out.stem, out.parent)
    lines_text = "; ".join(styles[id(s)]["label"] for s in highlighted)
    def inline(label: str) -> str:
        first = label.split(" ")[0]
        return label if any(c.isupper() for c in first[1:]) else label[:1].lower() + label[1:]

    banded = [inline(styles[id(s)]["label"]) for s in highlighted if styles[id(s)]["band"] is not None]
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    focus_text = names.get(focus, focus.replace("_", " ")).lower().replace("hz", "Hz")
    caption = (
        "Acquisition-corruption curves: the drop in the true-positive rate among the 5% highest-scored records "
        "(TPR@5%), clean minus corrupted (up is worse), against the severity tier of each synthesised corruption. "
        f"(a) {focus_text[:1].upper() + focus_text[1:]}"
        + (f"; (b) the other {words.get(len(others), len(others))} corruptions on the same scale" if others else "")
        + f". Lines: {lines_text}; each line is the mean over its runs (reporting folds x seeds, encoders pooled)"
        + (f"; bands ({'; '.join(banded)}): lowest to highest per-run 95% bootstrap limit" if banded else "")
        + f". {p1_note(plan)} The corruptions are scored above the hidden cohorts' prevalence, so their "
        "differences are read qualitatively.")
    fs.write_caption(out.stem, caption, out_dir=out.parent, sources=[
        f"registry rows eval_set P1_<corruption>_s<tier>, metric {GAP_METRIC}, reporting splits outer_fold_<k> "
        "(paper_ready; scripts/paper/build.py p1_series, p1_plan): "
        + "; ".join(f"{s.role}: {s.label} {list(s.keys)} [{_folds_text(s.folds)}]" for s in plan),
        "corruptions: src/compass/p1_corruptions.py (S1.2); severity tiers per corruption class",
    ], notes="Internal labels of the lines (p1_plan): " + "; ".join(f"{styles[id(s)]['label']} = {s.label}"
                                                                    for s in highlighted) + ".")
    return len(plan)


#: Matplotlib PDF metadata overrides that remove every time- or
#: version-stamped field, making the output byte-reproducible.
PDF_METADATA = {"CreationDate": None, "ModDate": None, "Producer": None}


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def build_subgroups_table(ready: dict, out: Path) -> int:
    """S6.4 subgroup table (``scripts/paper/s6_tables.py``)."""
    from scripts.paper.s6_tables import build_subgroups_table as build_table

    return build_table(ready, out)


def build_utility_table(ready: dict, out: Path) -> int:
    """S6.6 utility and calibration table (``scripts/paper/s6_tables.py``)."""
    from scripts.paper.s6_tables import build_utility_table as build_table

    return build_table(ready, out)


def build_reliability_figure(ready: dict, out: Path) -> int:
    """S6.6 reliability diagram (``scripts/paper/reliability.py``)."""
    from scripts.paper.reliability import build_reliability

    return build_reliability(ready, out)


TABLES: dict[str, Callable[[dict, Path], int]] = {
    "battery": build_battery_table,
    "phenotype": build_phenotype_table,
    "phenotype_main": build_phenotype_main_table,
    "baselines": build_baselines_table,
    "objective": build_objective_table,
    "representation": build_representation_table,
    "subgroups": build_subgroups_table,
    "utility": build_utility_table,
}
FIGURES: dict[str, Callable[[dict, Path], int]] = {
    "p1_curves": build_p1_curves,
    "reliability": build_reliability_figure,
}


def _row_targets() -> dict[str, Callable[[list[dict], Path], int]]:
    """S9.paper targets that read the raw registry rows (both named exemptions, the read-out scripts):
    the six manuscript tables of ``scripts/paper/tables_s9.py`` and ``macros.tex`` (``scripts/paper/macros.py``).
    They write ``<table_dir>/<name>.tex``; ``macros`` also writes ``MACROS.md`` beside it."""
    from scripts.paper.generalisation import TABLES as GENERALISATION_TABLES
    from scripts.paper.macros import build_macros
    from scripts.paper.supp_battery_s4x import TABLES as SUPP_S4X_TABLES
    from scripts.paper.supp_ceiling import TABLES as SUPP_CEILING_TABLES
    from scripts.paper.supp_data import TABLES as SUPP_DATA_TABLES
    from scripts.paper.tables_s9 import ROW_TABLES

    return {**ROW_TABLES, **GENERALISATION_TABLES, **SUPP_DATA_TABLES, **SUPP_CEILING_TABLES, **SUPP_S4X_TABLES,
            "macros": build_macros}


#: Names of the raw-row targets (kept static so ``--only`` choices need no import of the read-out scripts).
ROW_TARGETS = ("tab_published", "tab_heldout", "tab_cohorts", "tab_cohorts_full", "tab_label_policies",
               "tab_selection", "tab_final", "tab_entries",
               "tab_lodo", "tab_overfit", "tab_variance",
               # supplement S9 supporting tables (S8.3 build targets)
               "tab_line120", "tab_duplicates", "tab_hyperparams", "tab_warrant", "tab_perfold", "tab_adversary",
               "tab_head_search", "tab_s4x", "tab_entries_full",
               "macros")
ARTIFACTS = list(TABLES) + list(ROW_TARGETS) + list(FIGURES)


@dataclass(frozen=True)
class Built:
    """Outcome of one artifact. Tables report ``blocked`` cells; figures
    report ``drawn`` lines and ``skipped`` (nothing written for lack of
    rows). The two never share a field, so a consumer cannot mistake one
    for the other."""

    kind: str  # "table" | "figure"
    blocked: int = 0
    not_measured: int = 0
    drawn: int = 0
    skipped: bool = False


def prepare(rows: list[dict]) -> tuple[Ready, int, int]:
    """Rows -> the :class:`Ready` groups every table reads.

    Order matters: :func:`digest.disambiguate` first (a family registered
    under another family's model gets its own, so it can never pool into
    it), then the S6.2 set-aside, then :func:`paper_ready` and the
    reporting-fold filter; the arm-level S2.3 gate and the ``--`` index are
    computed from the same rows. Returns the groups and the counts of S6.2
    rows set aside and of paper-ready groups on non-reporting splits.
    """
    rows, aside = set_aside_sweeps(disambiguate(rows))
    kept, dropped = reporting_groups(paper_ready(rows))
    ready = Ready(kept)
    ready.long_models = frozenset(str(r["model"]) for r in rows if str(r["run_id"]).startswith("long_"))
    ready.arm_repr = arm_level_ready(rows, ready.long_models)
    ready.repr_arms_seen = frozenset(k[:4] for k in arm_level_ready(rows, ready.long_models, min_replicates=0))
    index: dict[tuple, list[dict]] = {}
    for r in rows:
        if is_reporting_split(r["split"]):
            index.setdefault((r["model"], r["objective"], r.get("beta"), r["eval_set"], r["metric"]), []).append(r)
    ready.index = index
    return ready, aside, dropped


from scripts.paper.relabel import relabel_file  # noqa: E402  (display names, 2026-12-26 revision)


def build_all(
    rows: list[dict],
    table_dir: Path,
    figure_dir: Path,
    only: list[str] | None = None,
) -> dict[str, Built]:
    """Build the selected artifacts from the reporting-fold paper-ready groups.

    Returns a :class:`Built` per artifact name. Rows go through
    :func:`prepare` (run-id disambiguation, S6.2 set-aside, paper_ready,
    reporting folds); both counts are printed, and so is every ``--`` cell
    with its reason.
    """
    ready, aside, dropped = prepare(rows)
    wanted = set(only or ARTIFACTS)
    unknown = wanted - set(ARTIFACTS)
    if unknown:
        raise ValueError(f"unknown artifact(s) {sorted(unknown)}; choose from {ARTIFACTS}")

    print(
        f"registry: {len(rows)} rows ({aside} S6.2 sensitivity row(s) set aside), {len(ready)} group(s) on "
        f"reporting folds meeting the >=3 seeds + bootstrap CI bar; {dropped} paper-ready group(s) on "
        f"non-reporting splits excluded"
    )
    report: dict[str, Built] = {}
    NOT_MEASURED_CELLS.clear()
    for name, fn in TABLES.items():
        if name not in wanted:
            continue
        table_dir.mkdir(parents=True, exist_ok=True)
        out = table_dir / f"{name}.tex"
        _CURRENT_TABLE[0] = name
        before = len(NOT_MEASURED_CELLS)
        blocked = fn(ready, out)
        relabel_file(out)
        report[name] = Built("table", blocked=blocked, not_measured=len(NOT_MEASURED_CELLS) - before)
        print(f"wrote {out} ({report[name].blocked} blocked cell(s), {report[name].not_measured} '--' cell(s))")
    _CURRENT_TABLE[0] = ""
    if wanted & set(ROW_TARGETS):
        targets = _row_targets()
        assert set(targets) == set(ROW_TARGETS), "ROW_TARGETS out of sync with tables_s9.ROW_TABLES"
        for name in ROW_TARGETS:
            if name not in wanted:
                continue
            table_dir.mkdir(parents=True, exist_ok=True)
            out = table_dir / f"{name}.tex"
            blocked = targets[name](rows, out)
            relabel_file(out)
            report[name] = Built("table", blocked=blocked)
            what = "macro(s)" if name == "macros" else "cell(s)"
            print(f"wrote {out} ({blocked} blocked {what})")
    for table, label, eval_set, metric, reason in NOT_MEASURED_CELLS:
        print(f"  -- {table}: {label} | {eval_set}/{metric}: {reason}")
    for name, fn in FIGURES.items():
        if name not in wanted:
            continue
        figure_dir.mkdir(parents=True, exist_ok=True)
        out = figure_dir / f"{name}.pdf"
        drawn = fn(ready, out)
        report[name] = Built("figure", drawn=drawn, skipped=drawn == 0)
        if drawn:
            print(f"wrote {out} ({drawn} configuration line(s))")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit non-zero if any table cell is still blocked")
    ap.add_argument("--only", action="append", choices=ARTIFACTS, help="build one artifact (repeatable)")
    ap.add_argument("--registry", type=Path, default=Path(os.environ.get("SBN_REGISTRY", REGISTRY_PATH)))
    ap.add_argument("--table-dir", type=Path, default=Path(os.environ.get("SBN_TABLE_DIR", TABLE_DIR)))
    ap.add_argument("--figure-dir", type=Path, default=Path(os.environ.get("SBN_FIGURE_DIR", FIGURE_DIR)))
    ap.add_argument("--objective-model", default=os.environ.get("SBN_OBJECTIVE_MODEL"),
                    help="restrict objective.tex to this pretraining run_id (default: pool every encoder of an arm)")
    args = ap.parse_args(argv)

    global OBJECTIVE_MODEL
    OBJECTIVE_MODEL = args.objective_model or None

    rows = list(read(args.registry)) if args.registry.exists() else []
    report = build_all(rows, args.table_dir, args.figure_dir, args.only)

    blocked = sum(b.blocked for b in report.values() if b.kind == "table")
    skipped = [k for k, b in report.items() if b.kind == "figure" and b.skipped]
    if blocked:
        print(f"\n{blocked} cell(s) have no qualifying run. That is the correct "
              "state until the runs exist -- do not fill them in by hand.")
    if skipped:
        print(f"warning: {len(skipped)} figure(s) skipped for lack of rows: {', '.join(skipped)}")
    if args.check and blocked:
        return 1
    return 0


if __name__ == "__main__":
    # Run the canonical module, not this ``__main__`` copy: s6_tables imports
    # ``scripts.paper.build`` and logs its ``--`` cells into that module's
    # NOT_MEASURED_CELLS, which build_all prints.
    from scripts.paper import build as _canonical

    raise SystemExit(_canonical.main())
