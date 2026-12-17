"""S6.4 / S6.6 tables: ``paper/tables/subgroups.tex`` and ``paper/tables/utility.tex``.

Both are built by ``scripts/paper/build.py`` (``--only subgroups`` /
``--only utility``) from the reporting-fold, paper-ready groups, like every
other table. A cell pools one configuration's rows over reporting folds and
seeds (mean, CI envelope). It is ``\\blocked{}`` when no qualifying group
exists, and ``--`` when the cell does not exist by design.

Rows, in order: the anchor (CinC entry 2813, re-baselined head recipe), the
registered model (E1 alone, D-092: its five fold encoders pooled into one
configuration; present once it has ``S64_`` / ``S66_`` rows), arm C (D-067,
its five fold-specific encoders pooled the same way), the S3.4 1D ResNet and
the S3.2 age + sex logistic regression. Any other configuration with
``S64_`` / ``S66_`` rows follows. A configuration is one registry key
``(model, objective, beta)`` or, for an own model, a tuple of such keys
(:func:`config_keys`).

``subgroups.tex`` (S6.4, ``src/compass/subgroups.py``)
    One block per configuration and one row per stratum. The columns are
    TPR@5% and AUROC for "which positives are found" (``S64_pos_*``: the
    stratum's positives against every >= 8 s negative) and for within-group
    screening (``S64_within_*``: the group's positives and negatives only),
    all at 2% prevalence on >= 8 s records. ``n_pos`` is the per-fold
    positive count of the first pair (min--max over folds). The first row is
    the ``L2_all`` reference (every positive; S1.8). Source has no
    within-group set because SaMi-Trop has no negatives.

Fold coverage (both tables). A cell pools its configuration's paper-ready
groups over reporting folds, and :func:`build.select` keeps only the folds
whose group passes ``paper_ready``. For S6.6 that drop is outcome-dependent:
``utility.py`` records no CI on an NNT row exactly when some bootstrap
replicates flag no case (unbounded NNT), i.e. on the worst folds. So a cell
must pool every reporting fold of its configuration (:func:`config_folds`);
when only some folds qualify the cell is ``--`` -- never a mean over the
surviving folds -- and the build prints, and the table notes, which folds
are missing and why (:func:`guarded_select`). No fold qualifying at all
stays ``\\blocked{}``.

``utility.tex`` (S6.6, ``src/compass/utility.py``)
    One column per configuration, one block per duration-aware frame. The
    rows are TPR@5% (the ``L2_<frame>`` row: the same frames and resamples
    as the ``S66_<frame>`` rows), the positive fraction of the flagged 5%,
    and NNT (tests per case found). The overall frame adds ECE and Brier of
    the raw ``sigmoid(logit)`` and of the prior-shift-corrected probability.
    The calibration rows of the other frames are in the registry and the
    digest.
"""

from __future__ import annotations

from pathlib import Path

from scripts.paper import build as B

#: The baselines S6.4 / S6.6 cover, in table order (after the anchor).
S6_BASELINES = ("baseline_resnet1d", "baseline_demographics")
NA = "--"

#: subgroups.tex rows: (label, eval set "which positives are found", eval set "within group").
SUBGROUP_ROWS = [
    ("All positives [L2\\_all]", "L2_all", None),
    ("Age $<$40", "S64_pos_age_lt40", "S64_within_age_lt40"),
    ("Age 40--60", "S64_pos_age_40to60", "S64_within_age_40to60"),
    ("Age $>$60", "S64_pos_age_gt60", "S64_within_age_gt60"),
    ("Female", "S64_pos_sex_F", "S64_within_sex_F"),
    ("Male", "S64_pos_sex_M", "S64_within_sex_M"),
    ("CODE-15\\% positives", "S64_pos_source_code15", None),
    ("SaMi-Trop positives", "S64_pos_source_samitrop", None),
]
#: A stratum that exists only when the data has it (P5 codes a missing age as ``unknown``).
OPTIONAL_SUBGROUP_ROWS = [("Age unknown", "S64_pos_age_unknown", "S64_within_age_unknown")]

SUBGROUP_HEADER = ("Stratum & $n_\\mathrm{pos}$ & TPR@5\\% vs all neg. & AUROC vs all neg. & "
                   "TPR@5\\% within group & AUROC within group")

#: utility.tex blocks: (label, frame, with the calibration rows).
UTILITY_BLOCKS = [
    ("All $\\geq$8\\,s positives vs CODE-15\\% + PTB-XL negatives", "all", True),
    ("Near-normal positives, six-label (P2)", "P2_near_normal", False),
    ("Abnormal positives, six-label (P2)", "P2_abnormal", False),
    ("Near-normal positives, normal\\_ecg (P2n, ELSA-like)", "P2n_near_normal", False),
    ("Abnormal positives, normal\\_ecg (P2n)", "P2n_abnormal", False),
]


def utility_rows(frame: str, calibration: bool) -> list[tuple[str, str, str, int]]:
    """(label, eval_set, metric, decimals) for one utility.tex block."""
    rows = [("TPR@5\\%", f"L2_{frame}", "tpr_at_5", 3),
            ("Positives in the flagged 5\\%", f"S66_{frame}", "prevalence_top5", 3),
            ("NNT (tests per case found)", f"S66_{frame}", "nnt", 1)]
    if calibration:
        rows += [("ECE, raw sigmoid(logit)", f"S66_{frame}_raw", "ece", 3),
                 ("ECE, prior-shift corrected", f"S66_{frame}_prior", "ece", 3),
                 ("Brier, raw sigmoid(logit)", f"S66_{frame}_raw", "brier", 3),
                 ("Brier, prior-shift corrected", f"S66_{frame}_prior", "brier", 3)]
    return rows


def fmt_digits(group: list[dict] | None, digits: int = 3) -> str:
    """:func:`build.fmt` with a chosen number of decimals."""
    if not group:
        return B.BLOCKED
    mean = sum(r["value"] for r in group) / len(group)
    lo = min(r["ci_low"] for r in group)
    hi = max(r["ci_high"] for r in group)
    return f"{mean:.{digits}f} \\small{{[{lo:.{digits}f}, {hi:.{digits}f}]}}"


#: ``(table, configuration label, row label, eval_set, metric, reason)`` of
#: every partial-fold ``--`` cell of the current build; each table's notes
#: list its own. Reset by the table builders.
PARTIAL_FOLD_CELLS: list[tuple[str, str, str, str, str, str]] = []
PARTIAL_FOLD_LEGEND = ("--: the configuration's paper-ready rows for this cell cover only some of its reporting "
                       "folds; a mean over the surviving folds is never shown (s6_tables.guarded_select).")


def config_keys(cfg: tuple) -> tuple[tuple, ...]:
    """The registry keys of a configuration: ``cfg`` itself when it is one
    ``(model, objective, beta)`` key, else the tuple of keys it pools (the
    journal model's fold-specific encoders, D-067)."""
    if cfg and isinstance(cfg[0], tuple):
        return tuple(tuple(k) for k in cfg)
    return (tuple(cfg),)


def config_folds(ready: dict, cfg: tuple) -> set[int]:
    """Every reporting fold on which ``cfg`` registered anything: its
    paper-ready groups (any eval set) and, when ``ready`` carries the build's
    index (:class:`build.Ready`), every reporting-fold row, citable or not."""
    keys = set(config_keys(cfg))
    folds = {B.split_fold(k[3]) for k in ready if tuple(k[:3]) in keys and B.is_reporting_split(k[3])}
    index = getattr(ready, "index", None)
    if index:
        folds |= {B.split_fold(r["split"]) for k, g in index.items() if tuple(k[:3]) in keys for r in g}
    return folds


def _missing_reason(ready: dict, cfg: tuple, eval_set: str, metric: str, folds: list[int]) -> str:
    """Why ``folds`` contribute no paper-ready group to one cell."""
    index = getattr(ready, "index", None) or {}
    rows = [r for key in config_keys(cfg) for r in index.get(key + (eval_set, metric), [])]
    out = []
    for f in folds:
        fr = [r for r in rows if B.split_fold(r["split"]) == f]
        if not fr:
            out.append(f"fold {f}: no row registered" if index else f"fold {f}: no paper-ready group")
            continue
        why = []
        if any(r.get("ci_low") is None for r in fr):
            unbounded = any("flagged no case" in str(r.get("notes", "")) for r in fr if r.get("ci_low") is None)
            why.append("no CI (unbounded upper bound: replicates flagged no case)" if unbounded else "no CI")
        if any(r["provisional"] for r in fr):
            why.append("provisional")
        if len({r["seed"] for r in fr}) < 3:
            why.append(f"{len({r['seed'] for r in fr})} seed(s)")
        out.append(f"fold {f}: " + (", ".join(why) or "fails paper_ready"))
    return "; ".join(out)


def guarded_select(ready: dict, cfg: tuple, eval_set: str, metric: str, *, label: str = "",
                   row: str = "", table: str = "") -> tuple[list[dict] | None, str]:
    """:func:`build.select` with a fold-coverage check.

    Returns ``(rows, "")`` when the paper-ready pool covers every fold of
    :func:`config_folds`; ``(None, BLOCKED)`` when nothing qualifies (or two
    label policies would pool); ``(None, NA)`` when only some folds qualify,
    after logging the cell and its reason to :data:`PARTIAL_FOLD_CELLS` and
    the build's ``--`` list (:data:`build.NOT_MEASURED_CELLS`).
    """
    keys = config_keys(cfg)
    pooled = B.select(ready, *keys[0], eval_set, metric) if len(keys) == 1 else \
        B.select_many(ready, list(keys), eval_set, metric)
    if not pooled:
        return None, B.BLOCKED
    have = {B.split_fold(r["split"]) for r in pooled}
    need = config_folds(ready, cfg) | have
    missing = sorted(need - have)
    if not missing:
        return pooled, ""
    reason = (f"pools fold(s) {sorted(have)} of the configuration's reporting folds {sorted(need)}; "
              + _missing_reason(ready, cfg, eval_set, metric, missing))
    table = table or B._CURRENT_TABLE[0]
    PARTIAL_FOLD_CELLS.append((table, label, row, eval_set, metric, reason))
    B.NOT_MEASURED_CELLS.append((table, label, eval_set, metric, reason))
    return None, NA


def _partial_notes(table: str) -> list[str]:
    cells = [c for c in PARTIAL_FOLD_CELLS if c[0] == table]
    if not cells:
        return []
    return [PARTIAL_FOLD_LEGEND] + [f"--: {_plain(lab)} | {_plain(row)} [{es}/{m}]: {why}"
                                    for _, lab, row, es, m, why in cells]


def _journal_note(ready: dict, prefixes: tuple[str, ...] = ()) -> list[str]:
    """The reference-row note when an own model is in the registry, plus a line naming the registered model
    when it has no row for this table (it is then not a block of the table)."""
    notes = [B.JOURNAL_NOTE] if (B.journal_keys(ready) or B.registered_keys(ready)) else []
    registered = B.registered_keys(ready)
    if registered and prefixes and not any(k[:3] in registered and k[4].startswith(prefixes) for k in ready):
        notes.append(f"{B.REGISTERED_NAME}: no {'/'.join(prefixes)} row registered (not run); no block here.")
    return notes


def _plain(tex: str) -> str:
    """A TeX label as plain text for a ``%%`` note line."""
    return tex.replace("\\", "").replace("$", "").replace("{", "").replace("}", "")


def n_pos_range(group: list[dict] | None) -> str:
    """Per-fold positive count of a pooled cell: ``n`` or ``min--max``."""
    if not group:
        return B.BLOCKED
    n = sorted({int(r["n_pos"]) for r in group if r.get("n_pos") is not None})
    if not n:
        return B.BLOCKED
    return str(n[0]) if len(n) == 1 else f"{n[0]}--{n[-1]}"


def s6_configs(ready: dict, prefixes: tuple[str, ...]) -> list[tuple[str, tuple]]:
    """``(label, cfg)``: the anchor, the registered model (E1, D-092) when it has rows with one of
    ``prefixes``, arm C (D-067); an own model's ``cfg`` is the tuple of its fold encoders' keys
    (:func:`config_keys`), then the two baselines, then any other config with rows."""
    out: list[tuple[str, tuple]] = []
    anchors = B.configs_in(ready, B.is_anchor) or [B.ANCHOR_CONFIG]
    for cfg in anchors:
        out.append((B.ANCHOR_LABEL if len(anchors) == 1 else f"{B.ANCHOR_LABEL}: {B.config_label(*cfg, tex=True)}",
                    cfg))
    # D-092: the registered model (E1 alone), between the anchor and arm C, when it has rows in this table
    registered = B.registered_keys(ready)
    if registered and any(k[:3] in registered and k[4].startswith(prefixes) for k in ready):
        out.append((B.REGISTERED_LABEL, registered))
    journal = B.journal_keys(ready)
    if journal:
        out.append((B.JOURNAL_LABEL, journal))
    observed = B.configs_in(ready, B.is_baseline)
    for model in S6_BASELINES:
        found = [c for c in observed if c[0] == model] or [(model, "supervised", None)]
        for c in found:
            label = B.baseline_label(model)
            out.append((label if len(found) == 1 else f"{label} ({B.config_label(*c, tex=True)})", c))
    seen = {k for _, c in out for k in config_keys(c)}
    for c in B.configs_in(ready, lambda k, g: k[4].startswith(prefixes)):
        if c not in seen:
            out.append((B.config_label(*c, tex=True), c))
    return out


def _has(ready: dict, eval_set: str) -> bool:
    return any(k[4] == eval_set for k in ready)


def _cell(ready: dict, cfg: tuple, eval_set: str, metric: str, digits: int = 3, *, label: str = "",
          row: str = "", table: str = "") -> str:
    """One fold-guarded cell (:func:`guarded_select`), formatted."""
    pooled, marker = guarded_select(ready, cfg, eval_set, metric, label=label, row=row, table=table)
    return fmt_digits(pooled, digits) if pooled else marker


def build_subgroups_table(ready: dict, out: Path) -> int:
    """``subgroups.tex`` (S6.4). Returns the number of blocked cells."""
    table = "subgroups"
    PARTIAL_FOLD_CELLS[:] = [c for c in PARTIAL_FOLD_CELLS if c[0] != table]
    rows = SUBGROUP_ROWS + [r for r in OPTIONAL_SUBGROUP_ROWS if _has(ready, r[1]) or _has(ready, r[2])]
    blocked = 0
    body: list[str] = []
    for i, (label, cfg) in enumerate(s6_configs(ready, ("S64_",))):
        if i:
            body.append(r"\midrule")
        body.append(f"\\textit{{{label}}}" + " &" * 5 + r" \\")
        for stratum, pos_set, within_set in rows:
            tpr_a, marker = guarded_select(ready, cfg, pos_set, "tpr_at_5", label=label, row=stratum, table=table)
            cells = [n_pos_range(tpr_a) if tpr_a else marker, fmt_digits(tpr_a) if tpr_a else marker,
                     _cell(ready, cfg, pos_set, "auroc", label=label, row=stratum, table=table)]
            if within_set is None:
                cells += [NA, NA]
            else:
                cells += [_cell(ready, cfg, within_set, m, label=label, row=stratum, table=table)
                          for m in ("tpr_at_5", "auroc")]
            blocked += sum(c == B.BLOCKED for c in cells)
            body.append(f"\\quad {stratum} & " + " & ".join(cells) + r" \\")
    B._write_table(out, "lrrrrr", SUBGROUP_HEADER, body, notes=(*_journal_note(ready, ("S64_",)), *_partial_notes(table)))
    return blocked


def build_utility_table(ready: dict, out: Path) -> int:
    """``utility.tex`` (S6.6). Returns the number of blocked cells.

    Every cell is fold-guarded (:func:`guarded_select`): an NNT cell whose
    worst folds carry no CI is ``--`` with the reason in the table notes,
    never the mean of the remaining folds."""
    table = "utility"
    PARTIAL_FOLD_CELLS[:] = [c for c in PARTIAL_FOLD_CELLS if c[0] != table]
    configs = s6_configs(ready, ("S66_",))
    blocked = 0
    body: list[str] = []
    for i, (label, frame, calibration) in enumerate(UTILITY_BLOCKS):
        if i:
            body.append(r"\midrule")
        body.append(f"\\textit{{{label}}}" + " &" * len(configs) + r" \\")
        for row_label, eval_set, metric, digits in utility_rows(frame, calibration):
            cells = [_cell(ready, cfg, eval_set, metric, digits, label=cfg_label, row=f"{label}: {row_label}",
                           table=table) for cfg_label, cfg in configs]
            blocked += sum(c == B.BLOCKED for c in cells)
            body.append(f"\\quad {row_label} & " + " & ".join(cells) + r" \\")
    header = "Frame / quantity & " + " & ".join(label for label, _ in configs)
    B._write_table(out, "l" + "r" * len(configs), header, body,
                   notes=(*_journal_note(ready, ("S66_",)), *_partial_notes(table)))
    return blocked


__all__ = ["OPTIONAL_SUBGROUP_ROWS", "PARTIAL_FOLD_CELLS", "S6_BASELINES", "SUBGROUP_ROWS", "UTILITY_BLOCKS",
           "build_subgroups_table", "build_utility_table", "config_folds", "config_keys", "fmt_digits",
           "guarded_select",
           "n_pos_range", "s6_configs", "utility_rows"]
