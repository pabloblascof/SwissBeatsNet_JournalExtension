"""S8.3 -- supplementary data tables, from the registry and (one table) the committed configs.

Five tables for ``paper/tables/``, built like :mod:`scripts.paper.tables_s9`, whose helpers they use. Every
number in the first four is a registry row, a mean of rows, or a difference computed by the committed read-out
code (imported, never re-implemented). ``tab_hyperparams`` holds design constants only, read from the configs,
the anchor manifest and the training code's own LR rule; it holds no result. A cell with no qualifying input
is ``\\blocked[...]``, never a remembered number (project rules 1-2). Provenance goes into ``%%`` comment lines
only.

    tab_line120.tex       the label-associated 120 Hz acquisition sub-chain (S9.shift; R11 section 5.2):
                          (a) prevalence, (b) covariates of line vs no-line records, (c) the trained recipes'
                          within-cell line-vs-no-line AUROC before and after a 120 Hz notch, and the logit
                          change the notch causes, (d) the selection analogues with and without the sub-chain
    tab_duplicates.tex    byte-identical and near-identical recordings (S9.flaws) and the cross-fold leak bound
                          (S9.paper:noleak.*, computed by the helpers of scripts/paper/macros.py leakBound*)
    tab_perfold.tex       per-fold values of tab_final (s4c_final_confirmation --final e1): the mean over the
                          three head seeds of each reporting fold, and the per-fold paired differences
    tab_entries_full.tex  tab_entries without its top-10 cap: every ranked entry (D-045)
    tab_hyperparams.tex   encoders, the registered head and the baselines (configs/*.yaml,
                          data/manifests/good_disco.json)

``TABLES`` maps each name to ``fn(rows, out) -> blocked cells``; ``macros(rows, add)`` adds the few numbers the
prose may cite from these tables. The module is not wired into scripts/paper/build.py; run it directly:

    python -m scripts.paper.supp_data                      # all five, into paper/tables/
    python -m scripts.paper.supp_data --only tab_line120   # one table
    python -m scripts.paper.supp_data --macros             # print the macro values
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.paper import tables_s9 as T  # noqa: E402
from scripts.paper.tables_s9 import Reg, blocked, count, f3, reg_of, tex, write_table  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = REPO_ROOT / "paper" / "tables"
GENERATOR = "Table generator: scripts/paper/supp_data.py (S8.3)."
SHIFT_SCRIPT = "scripts/experiments/dataset_shift.py"

#: The three recipes of the reporting-fold analyses (registry model patterns of tables_s9.LINE_MODELS).
RECIPES = (("E1", "E1"), ("arm C", "Arm C"), ("good_disco", "CinC encoder"))
#: Reporting folds x head seeds behind every recipe level.
N_RUNS = 15


def _recipe_rows(reg: Reg, eval_set: str, metric: str, who: str) -> list[dict]:
    rx = T.LINE_MODELS[who]
    return reg.pooled(eval_set, metric, model=lambda m: rx.match(m) is not None)


def recipe_level(reg: Reg, eval_set: str, metric: str, who: str) -> Optional[float]:
    """Mean over the 15 reporting-fold runs (5 folds x 3 head seeds) of one recipe; ``None`` unless all 15
    distinct (fold, seed) rows exist."""
    rows = _recipe_rows(reg, eval_set, metric, who)
    if len(rows) != N_RUNS or len({(r["split"], r["seed"]) for r in rows}) != N_RUNS:
        return None
    return float(np.mean([r["value"] for r in rows]))


def _num(x: float, kind: str) -> str:
    return {"pct": lambda: f"{100 * x:.1f}", "pct2": lambda: f"{100 * x:.2f}", "f1": lambda: f"{x:.1f}",
            "f3": lambda: f"{x:.3f}", "s2": lambda: f"{x:+.2f}"}[kind]()


def ci_cell(r: Optional[dict], kind: str, what: str = "S9.shift") -> str:
    """A corpus row as ``value [ci_low, ci_high]`` (counts exact, without an interval)."""
    if r is None:
        return blocked(what)
    if kind == "count":
        return count(float(r["value"]), what)
    v, lo, hi = float(r["value"]), r.get("ci_low"), r.get("ci_high")
    if lo is None or hi is None:
        return _num(v, kind)
    return f"{_num(v, kind)} \\small{{[{_num(float(lo), kind)}, {_num(float(hi), kind)}]}}"


def _span(n: int, cell: str) -> str:
    return f"\\multicolumn{{{n}}}{{c}}{{{cell}}}"


def _block(n_cols: int, title: str) -> str:
    return f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{{title}}}}} \\\\"


# --------------------------------------------------------------------------
# 1. The 120 Hz acquisition sub-chain (S9.shift, R11 section 5.2)
# --------------------------------------------------------------------------

#: The three 10.2 s acquisition cells: (registry token, label).
LINE_CELLS = (("CODE-15%.10.2s.neg", r"CODE-15\% negatives"), ("CODE-15%.10.2s.pos", r"CODE-15\% positives"),
              ("SaMi-Trop.10.2s", "SaMi-Trop"))
LINE_SIDES = ("with120", "without120")
#: (row label, quantity token of S9.shift:line.pheno.<quantity>.<cell>.<side>, metric, format)
PHENO_ROWS = (("Records", "records", "count", "count"),
              ("Age, mean (years)", "age", "mean", "f1"),
              (r"Female (\%)", "female", "share", "pct"),
              (r"RBBB (\%)", "RBBB", "share", "pct"),
              (r"None of the six conduction labels (\%)", "near_normal_six", "share", "pct"),
              (r"Normal ECG (\%)", "normal_ecg", "share", "pct"))
#: SaMi-Trop carries no conduction labels (as tab_cohorts): not applicable, not blocked.
PHENO_NOT_APPLICABLE = frozenset({("RBBB", "SaMi-Trop.10.2s"), ("near_normal_six", "SaMi-Trop.10.2s")})
#: The selection analogues of block (d), in tab_final's order and with its labels.
LINE_FRAMES = ("T3_test_composite", "L2_code_hard", "L2_sami_hard", "L2_P2n_code_near_normal")
#: Analogues whose with/without-sub-chain rows the S9.shift lineframes stage registers.
SHIFT_FRAMES = ("T3_test_composite", "L2_code_hard", "L2_sami_hard")
ELSA_FRAME = "L2_P2n_code_near_normal"


def _frame_label(es: str) -> str:
    return T.FINAL_FRAME_LABELS.get(f"{es}:tpr_at_5", tex(es))


#: the D-097 family whose post hoc no-line rows (S9.lodo:noline.*) are the same head runs as each recipe
NOLINE_FAMILY = {"E1": "in_E1", "arm C": "in_armC", "good_disco": "in_CinC"}


def elsa_noline(rows: list[dict], reg: Reg, who: str) -> Optional[float]:
    """A recipe's ELSA-Brasil analogue without the sub-chain. S9.shift did not register this frame; the S9.lodo
    post hoc rows of the same in-domain head runs did. Used only if those rows reproduce the recipe's S9.shift
    no-line levels on the three frames S9.shift registered (same construction)."""
    from scripts.paper.generalisation import data_of

    d = data_of(rows)
    fam = NOLINE_FAMILY[who]
    for es in SHIFT_FRAMES:
        a = d.level(fam, es, "tpr_at_5", "noline")
        b = recipe_level(reg, f"S9.shift:line.frame.{es}.noline", "tpr_at_5", who)
        if a is None or b is None or abs(a - b) > 1e-12:
            return None
    return d.level(fam, ELSA_FRAME, "tpr_at_5", "noline")


def elsa_noline_e1(rows: list[dict], reg: Reg) -> Optional[float]:
    """Kept for callers: E1's cell."""
    return elsa_noline(rows, reg, "E1")


def build_line120(rows: list[dict], out: Path) -> int:
    reg = reg_of(rows)
    nc = 1 + 2 * len(LINE_CELLS)
    one = lambda es, metric: reg.one(es, metric, model="dataset")  # noqa: E731
    body: list[str] = []

    # (a) prevalence -----------------------------------------------------------------------------------
    body.append(_block(nc, "(a) Prevalence"))
    body.append(r"Records with the line (\%) & " + " & ".join(
        _span(2, ci_cell(one(f"S9.shift:line.share120.{c}", "share"), "pct")) for c, _ in LINE_CELLS) + r" \\")
    prev = [ci_cell(one(f"S9.shift:line.prevalence.CODE-15%.10.2s.{s}", "share"), "pct") for s in LINE_SIDES]
    body.append(r"Chagas-positive among CODE-15\% records, line / no line (\%) & "
                + _span(4, f"{prev[0]} / {prev[1]}") + " & " + _span(2, "--") + r" \\")

    # (b) covariates of line vs no-line records ---------------------------------------------------------
    body.append(r"\midrule")
    body.append(_block(nc, "(b) Who carries the line"))
    for label, q, metric, kind in PHENO_ROWS:
        cells = []
        for c, _ in LINE_CELLS:
            for s in LINE_SIDES:
                cells.append("--" if (q, c) in PHENO_NOT_APPLICABLE
                             else ci_cell(one(f"S9.shift:line.pheno.{q}.{c}.{s}", metric), kind))
        body.append(f"{label} & " + " & ".join(cells) + r" \\")

    # (c) the trained recipes' logit, before and after the 120 Hz notch ---------------------------------
    body.append(r"\midrule")
    body.append(_block(nc, "(c) Line vs no-line AUROC of each recipe's logit within the cell"))
    body.append(r"\quad & " + " & ".join(r"\textit{original} & \textit{notched}" for _ in LINE_CELLS) + r" \\")
    for who, label in RECIPES:
        cells = []
        for c, _ in LINE_CELLS:
            for cond in ("none", "n120"):
                cells.append(f3(recipe_level(reg, f"S9.shift:notch.{cond}.score_auroc.{c}", "auroc", who),
                                "S9.shift"))
        body.append(f"\\quad {label} & " + " & ".join(cells) + r" \\")
    body.append(_block(nc, "Mean change of the logit under the 120\\,Hz notch"))
    body.append(r"\quad & " + " & ".join(r"\textit{line} & \textit{no line}" for _ in LINE_CELLS) + r" \\")
    for who, label in RECIPES:
        cells = []
        for c, _ in LINE_CELLS:
            for side in ("line", "noline"):
                v = recipe_level(reg, f"S9.shift:notch.n120.logit_shift.{c}.{side}", "mean", who)
                cells.append(blocked("S9.shift") if v is None else _num(v, "s2"))
        body.append(f"\\quad {label} & " + " & ".join(cells) + r" \\")

    # (d) the selection analogues with and without the sub-chain ---------------------------------------
    body.append(r"\midrule")
    body.append(_block(nc, r"(d) Selection analogues, TPR@5\%: every $\geq$8\,s record / sub-chain removed"))
    body.append(r"\quad & " + " & ".join(_span(2, f"\\textit{{{lab}}}") for _, lab in RECIPES) + r" \\")
    body.append(r"\quad & " + " & ".join(r"\textit{all} & \textit{no line}" for _ in RECIPES) + r" \\")
    conf = T.final_results(rows)
    lv = conf["levels"]["folds 0-4"]
    conf_name = {"E1": conf["_final_name"], "arm C": "base arm C", "good_disco": "good_disco"}
    elsa_nl = {who: elsa_noline(rows, reg, who) for who, _ in RECIPES}
    for es in LINE_FRAMES:
        cells = []
        for who, _ in RECIPES:
            if es in SHIFT_FRAMES:
                cells.append(f3(recipe_level(reg, f"S9.shift:line.frame.{es}.all", "tpr_at_5", who), "S9.shift"))
                cells.append(f3(recipe_level(reg, f"S9.shift:line.frame.{es}.noline", "tpr_at_5", who),
                                "S9.shift"))
            else:  # the registered frame; without the sub-chain from the S9.lodo post hoc rows of the same runs
                c = lv.get(conf_name[who], {}).get(f"{es}:tpr_at_5") or {}
                cells.append(f3(c.get("mean") if c.get("n") == c.get("n_expected") == N_RUNS else None,
                                "S4C confirmation"))
                cells.append(f3(elsa_nl[who], "S9.lodo noline rows (reproduction check failed or missing)"))
        body.append(f"\\quad {_frame_label(es)} & " + " & ".join(cells) + r" \\")

    header = [" & " + " & ".join(_span(2, lab) for _, lab in LINE_CELLS),
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}10.2\,s records & "
              + " & ".join("Line & No line" for _ in LINE_CELLS)]
    source = ("results/registry.jsonl S9.shift rows (" + SHIFT_SCRIPT + "): (a) line.share120.<cell> and "
              "line.prevalence.CODE-15%.10.2s.{with,without}120 / share (run analysis_shift_line120_scan; 1000x "
              "bootstrap intervals); (b) line.pheno.<quantity>.<cell>.{with,without}120 (run "
              "analysis_shift_line120_phenotype; patient-cluster intervals; counts exact); (c) "
              "notch.{none,n120}.score_auroc.<cell> / auroc and notch.n120.logit_shift.<cell>.{line,noline} / mean "
              "(run analysis_shift_line120_notch; intervention sample: every line record, every 10.2 s CODE-15% "
              "positive and SaMi-Trop record without it, 100 CODE-15% negatives without it per fold); (d) "
              "line.frame.<frame>.{all,noline} / tpr_at_5 (run analysis_shift_line120_frames). Model rows: mean over "
              "5 reporting folds x 3 head seeds of E1 (own_mc_mse_per_lead_b1_f<k>_s0), arm C "
              "(own_cpilot_mse_per_lead_b1_f<k>_s0) and the CinC encoder (anchor_good_disco). ELSA-Brasil analogue: "
              "'all' = the registered L2_P2n_code_near_normal rows (s4c_final_confirmation --final e1, as tab_final); "
              "'no line' for E1 = S9.lodo:noline.L2_P2n_code_near_normal of family in_E1 (scripts/experiments/"
              "s9_generalisation.py; the same 15 head runs, used only because its other frames equal the S9.shift "
              "no-line rows exactly); arm C and the CinC encoder have no such row.")
    return write_table(out, "l" + "r" * (nc - 1), header, body, source,
                       notes=(GENERATOR, "Post hoc (D-095): found after the S4C confirmation. Line = strong 120 Hz "
                              "component (pl120 ratio >= 30 dB). Notch: zero-phase IIR at 120 Hz on the raw record "
                              "of both groups, then re-preprocessing, re-embedding and re-scoring with the same "
                              "frozen models.",))


# --------------------------------------------------------------------------
# 2. Duplicate recordings and the leak bound (S9.flaws, S9.paper)
# --------------------------------------------------------------------------

#: (row label, eval_set) of the exact census (count rows, run analysis_flaws_duplicates).
DUP_ROWS = (("Groups of byte-identical recordings", "S9.flaws:dup_groups"),
            ("Records in those groups", "S9.flaws:dup_rows"),
            ("Records with an identical copy in another outer fold", "S9.flaws:leak_rows_all_folds"),
            (r"\quad of which Chagas-positive", "S9.flaws:leak_rows_all_folds_positive"),
            ("Groups spanning two corpora", "S9.flaws:dup_groups_cross_source"))
_NEAR = re.compile(r"^S9\.flaws:near_dup_sami_code_(?P<win>[0-9p]+-[0-9p]+)s_"
                   r"(?:(?P<q>queries)|records_ge_(?P<thr>[0-9.]+))$")
LEAK_FRAMES = (("outer_fold_all", "all records"), ("L2_hard", T.FINAL_FRAME_LABELS["L2_hard:tpr_at_5"]))
LEAK_RECIPES = (("E1", "E1"), ("good_disco", "CinC encoder"))


def _window(tok: str) -> str:
    a, b = (x.replace("p", ".") for x in tok.split("-"))
    return f"{a}--{b}\\,s"


def near_duplicate_rows(reg: Reg) -> dict[str, dict[str, dict]]:
    """``window -> {"queries" | threshold: row}`` from the S9.flaws:near_dup_sami_code_* count rows."""
    out: dict[str, dict[str, dict]] = {}
    for (es, metric) in reg.by_es:
        m = _NEAR.match(es)
        if m is None or metric != "count":
            continue
        r = reg.one(es, metric, model="dataset")
        if r is not None:
            out.setdefault(m.group("win"), {})["queries" if m.group("q") else m.group("thr")] = r
    return out


def leak_bound(rows: list[dict], reg: Reg, es: str, who: str) -> Optional[dict]:
    """Registered row minus the row without the leaking records, paired by fold and head seed, fold-clustered
    (exactly scripts/paper/macros.py's leakBound* macros)."""
    from scripts.paper import macros as MAC

    return MAC._clustered(MAC.registered_by_run(rows, who, es, "tpr_at_5"),
                          MAC.paper_rows(reg, f"S9.paper:noleak.{es}", "tpr_at_5", who))


def build_duplicates(rows: list[dict], out: Path) -> int:
    reg = reg_of(rows)
    body = [_block(2, "Byte-identical preprocessed recordings, all training records (exact census)")]
    for label, es in DUP_ROWS:
        body.append(f"{label} & {count(reg.value(es, 'count', model='dataset'), 'S9.flaws')} \\\\")
    body.append(r"\midrule")
    body.append(_block(2, r"Near-identical recordings, SaMi-Trop vs CODE-15\% (tolerant to gain, units and length)"))
    near = near_duplicate_rows(reg)
    if not near:
        body.append(r"SaMi-Trop records compared & " + blocked("S9.flaws") + r" \\")
    for win in sorted(near, key=lambda w: [float(x.replace("p", ".")) for x in w.split("-")], reverse=True):
        got = near[win]
        q = got.get("queries")
        body.append(f"SaMi-Trop records compared, {_window(win)} window & "
                    f"{count(None if q is None else float(q['value']), 'S9.flaws')} \\\\")
        for thr in sorted((k for k in got if k != "queries"), key=float):
            body.append(f"\\quad with a CODE-15\\% match, correlation $\\geq${thr} & "
                        f"{count(float(got[thr]['value']), 'S9.flaws')} \\\\")
    body.append(r"\midrule")
    body.append(_block(2, r"Leak bound: TPR@5\% with minus without the records copied in another fold, "
                          r"$\Delta$ [95\% CI]"))
    for who, label in LEAK_RECIPES:
        for es, flabel in LEAK_FRAMES:
            c = leak_bound(rows, reg, es, who)
            body.append(f"{label}, {flabel} & "
                        f"{T._diff_cell(c) if c and c.get('n_folds') else blocked('S9.paper')} \\\\")
    header = "Quantity & Value"
    source = ("results/registry.jsonl: census counts S9.flaws:dup_groups, dup_rows, leak_rows_all_folds, "
              "leak_rows_all_folds_positive, dup_groups_cross_source (run analysis_flaws_duplicates, "
              "scripts/experiments/s9_flaws_duplicates.py; hash of every preprocessed recording); "
              "S9.flaws:near_dup_sami_code_<window>s_{queries,records_ge_<r>} (run analysis_flaws_near_duplicates, "
              "scripts/experiments/s9_flaws_near_duplicates.py: SaMi-Trop records whose nearest CODE-15% signature, "
              "differenced at 25 Hz, has mean per-lead zero-lag correlation >= r); leak bound = the registered "
              "reporting-fold row (head runs own_outer_own_mc_mse_per_lead_b1_f<k>_s0_f<k>_s<h>, anchor_rebaseline_"
              "f<k>_s<h>) minus S9.paper:noleak.<frame> (run analysis_paper_leak_frames, scripts/experiments/"
              "s9_paper_stats.py), paired by fold and head seed, mean over seeds per fold, t interval over folds "
              "(scripts/paper/macros.py _clustered / registered_by_run / paper_rows, as leakBound*).")
    return write_table(out, "lr", header, body, source,
                       notes=(GENERATOR, "Census counts are exact (no interval). The data-section sentence cites "
                              "\\dupGroups, \\leakRows and \\leakBound* from the same rows.",))


# --------------------------------------------------------------------------
# 3. Per-fold values of tab_final (s4c_final_confirmation --final e1)
# --------------------------------------------------------------------------

#: (confirmation recipe key, label); the E1 key is the confirmation's FINAL_NAME (resolved at build time).
PERFOLD_RECIPES = (("E1", "E1"), ("base arm C", "Arm C"), ("good_disco", "CinC encoder"))
PERFOLD_DIFFS = (("base arm C", r"E1 $-$ arm C"), ("good_disco", r"E1 $-$ CinC encoder"))
_PERFOLD_CACHE: dict[int, dict[str, Any]] = {}


def perfold_results(rows: list[dict]) -> dict[str, Any]:
    """Per (frame, recipe): the confirmation's level on each reporting fold alone (mean over its three head
    seeds) and on folds 0-4; per (frame, comparator): its per-fold paired differences. Computed by
    ``s4c_final_confirmation.level`` / ``fold_diffs`` under ``configure("e1")``."""
    key = id(rows)
    if key in _PERFOLD_CACHE:
        return _PERFOLD_CACHE[key]
    from scripts.experiments import s4c_final_confirmation as F

    saved = F.FINAL_KEY
    F.configure("e1")
    try:
        idx = F.RunIndex(rows)
        name = F.FINAL_NAME
        res: dict[str, Any] = {"final_name": name, "folds": tuple(F.FOLDS), "pilot_fold": F.PILOT_FOLD,
                               "frames": []}
        for es, metric, _ in F.FRAMES:
            fr: dict[str, Any] = {"key": f"{es}:{metric}", "levels": {}, "diffs": {}}
            for who, _lab in PERFOLD_RECIPES:
                rk = name if who == "E1" else who
                fr["levels"][who] = {"per_fold": {k: F.level(idx, rk, es, metric, (k,)) for k in F.FOLDS},
                                     "all": F.level(idx, rk, es, metric, F.FOLDS)}
            for comp, _lab in PERFOLD_DIFFS:
                fr["diffs"][comp] = F.fold_diffs(idx, name, comp, es, metric)
            res["frames"].append(fr)
    finally:
        F.configure(saved)
    _PERFOLD_CACHE.clear()
    _PERFOLD_CACHE[key] = res
    return res


def _complete(lv: dict[str, Any]) -> Optional[float]:
    return lv.get("mean") if lv and lv.get("n") and lv.get("n") == lv.get("n_expected") else None


def build_perfold(rows: list[dict], out: Path) -> int:
    res = perfold_results(rows)
    folds = res["folds"]
    nc = 2 + len(folds)
    body: list[str] = []
    for i, fr in enumerate(res["frames"]):
        if i:
            body.append(r"\midrule")
        label = T.FINAL_FRAME_LABELS.get(fr["key"], tex(fr["key"]))
        body.append(_block(nc, label))
        for who, lab in PERFOLD_RECIPES:
            lv = fr["levels"][who]
            cells = [f3(_complete(lv["per_fold"][k]), "S4C confirmation") for k in folds]
            cells.append(f3(_complete(lv["all"]), "S4C confirmation"))
            body.append(f"\\quad {lab} & " + " & ".join(cells) + r" \\")
        for comp, lab in PERFOLD_DIFFS:
            d = fr["diffs"][comp]
            cells = [f3(d.get(k), "S4C confirmation", signed=True) for k in folds]
            cells.append(f3(float(np.mean([d[k] for k in folds])) if all(k in d for k in folds) else None,
                            "S4C confirmation", signed=True))
            body.append(f"\\quad {lab} & " + " & ".join(cells) + r" \\")
    header = "Frame / recipe & " + " & ".join(f"Fold {k}" for k in folds) + " & Mean"
    source = ("results/registry.jsonl, reporting folds 0-4 x head seeds 0-2: rows of the head runs "
              "own_outer_own_mc_mse_per_lead_b1_f<k>_s0_f<k>_s<h> (E1), own_outer_own_cpilot_mse_per_lead_b1_f<k>_"
              "s0_f<k>_s<h> (arm C) and anchor_rebaseline_f<k>_s<h> (CinC encoder, good_disco), newest row per run "
              "id, computed by importing scripts/experiments/s4c_final_confirmation.py --final e1 (level() on one "
              "fold = mean over its three head seeds; fold_diffs() = per-fold mean over seeds of the paired "
              "difference). The Mean column equals tab_final's level (mean of 15 runs) and Delta (mean of the five "
              "per-fold differences).")
    return write_table(out, "l" + "r" * (nc - 1), header, body, source,
                       notes=(GENERATOR, f"Fold {res['pilot_fold']}'s E1 encoder is the D-064 pilot (the pilot "
                              "recipe, run before the S4C programme); folds 1-4 are the programme's own encoders.",
                              "No interval here: the fold-clustered intervals of the differences are in tab_final; "
                              "record-level intervals per run are in the registry."))


# --------------------------------------------------------------------------
# 4. The full-length competing-entries table
# --------------------------------------------------------------------------


def _entries_uncapped(rows: list[dict], entries_path: Path) -> tuple[list[str], list[str]]:
    """Header and body lines of ``tables_s9.build_entries`` with its rank cap lifted (its own row logic)."""
    saved = T.TOP_ENTRIES
    T.TOP_ENTRIES = math.inf
    try:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tab_entries.tex"
            T.build_entries(rows, p, entries_path)
            lines = p.read_text(encoding="utf-8").splitlines()
    finally:
        T.TOP_ENTRIES = saved
    top, mid, bot = lines.index(r"\toprule"), lines.index(r"\midrule"), lines.index(r"\bottomrule")
    header = [ln[: -len(r" \\")] if ln.endswith(r" \\") else ln for ln in lines[top + 1: mid]]
    return header, lines[mid + 1: bot]


def build_entries_full(rows: list[dict], out: Path, entries_path: Path = T.ENTRIES_JSON) -> int:
    reg = reg_of(rows)
    header, body = _entries_uncapped(rows, entries_path)
    entries = T.load_entries(entries_path)
    n_json = sum(1 for e in entries if e.get("ranked") and e.get("rank") is not None)
    n_rows = sum(1 for ln in body if not ln.startswith(r"\multicolumn"))
    n_reg = reg.value("S9.competitors:cmp_entries_ranked", "count", model="dataset")
    n_pub = len(T.ranked(T.published_entries(reg)))
    checks = (f"ranked entries: {n_rows} table rows; {n_json} in cinc2025_entries.json; "
              f"{'none' if n_reg is None else int(n_reg)} in S9.competitors:cmp_entries_ranked; "
              f"{n_pub} ranked published entries in the external rows")
    if n_rows and (n_rows != n_json or n_reg is None or int(n_reg) != n_rows or n_pub != n_rows):
        body.append(r"\multicolumn{12}{l}{" + blocked(f"entry count: {n_rows} rows vs registry "
                                                      f"{'none' if n_reg is None else int(n_reg)}") + r"} \\")
    source = ("method columns from data/external/cinc2025_entries.json (transcribed from each team's CinC 2025 "
              "paper, D-095 item 2; R9); scores from results/registry.jsonl rows task=external_published (split "
              "external_test, D-045). Rows: every ranked entry (ties in JSON order), built by "
              "scripts/paper/tables_s9.py build_entries with its TOP_ENTRIES cap lifted, so every cell is computed "
              "as in tab_entries. Label handling = any reliability treatment of the CODE-15% labels; Ensemble = "
              "number of members.")
    return write_table(out, "rllllcccrrrr", header, body, source,
                       notes=(GENERATOR, "Count check (D-045): " + checks + ".",
                              "Published values are single numbers without intervals."))


# --------------------------------------------------------------------------
# 5. Hyperparameters from the configs
# --------------------------------------------------------------------------

#: (row label, own-encoder config): arm C, the two stages of E1, and the registered model's encoder.
ENCODER_CONFIGS = (("Arm C (our corpora)", "configs/own_encoder/cpilot_mse.yaml"),
                   ("M = E1 stage 1 (MIMIC-IV-ECG only)", "configs/own_encoder/m_mse.yaml"),
                   ("E1 stage 2 (M continued on our corpora)", "configs/own_encoder/mc_mse.yaml"),
                   ("E1, registered model (every training record)", "configs/own_encoder/final_mc_mse.yaml"))
M_CONFIG = "configs/own_encoder/m_mse.yaml"
CINC_MANIFEST = "data/manifests/good_disco.json"
HEAD_CONFIG = "configs/own_encoder_heads/own_mc_mse_per_lead_b1_f1_s0_outer_s4c.yaml"
BASELINE_CONFIGS = "configs/baselines/*.yaml"
#: training code read for the optimiser class and the LR rule (no value is typed here)
PRETRAIN_CODE = "src/objectives/pretrain_full.py"  # trains the own encoders (D-048)
CINC_CODE = "mm_mae/mm_maes/mm_mae.py"
HEAD_CODE = "src/train/head.py"
CODE_OF_BLOCK = {"cnn": "src/baselines/train_cnn.py", "jidling": "src/baselines/train_jidling.py", "head": HEAD_CODE}
_OPTIM = re.compile(r"torch\.optim\.(?!lr_scheduler)([A-Za-z]+)\(")
_LR_RULE = {PRETRAIN_CODE: re.compile(r"lr\s*=\s*cfg\.base_lr\s*\*\s*cfg\.batch_size\s*/\s*([0-9.]+)"),
            CINC_CODE: re.compile(r"base_learning_rate\s*\*\s*effective_bs\s*/\s*([0-9.]+)")}
_CINC_BS = re.compile(r"effective_bs\s*=\s*self\.batch_size\s*\*\s*self\.num_gpus\s*\*\s*self\.num_nodes")
OBJECTIVE_LABELS = {"mse_align": "MSE inter-lead alignment", "none": "no alignment"}


def _read(rel: str, root: Path) -> Optional[str]:
    p = root / rel
    return p.read_text(encoding="utf-8") if p.exists() else None


def _yaml(rel: str, root: Path) -> Optional[dict]:
    import yaml

    t = _read(rel, root)
    return None if t is None else yaml.safe_load(t)


def optimiser_in(rel: str, root: Path) -> str:
    """The single ``torch.optim`` class the training module constructs (blocked if none or several)."""
    t = _read(rel, root)
    names = sorted(set(_OPTIM.findall(t or "")))
    return names[0] if len(names) == 1 else blocked(f"optimiser in {rel}")


def lr_reference_batch(rel: str, root: Path) -> Optional[float]:
    """The reference batch of the code's linear LR rule (``lr = base x batch / <ref>``)."""
    m = _LR_RULE[rel].search(_read(rel, root) or "")
    return float(m.group(1)) if m else None


def sci(x: Optional[float]) -> str:
    """A rate in scientific notation, three significant digits, trailing zeros dropped."""
    if x is None:
        return blocked("config")
    if x == 0:
        return "0"
    mant, exp = f"{x:.2e}".split("e")
    mant = mant.rstrip("0").rstrip(".")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def fv(x: Any) -> str:
    """A config value as text: booleans yes/no, integers with a thin-space separator, small or large floats in
    scientific notation, lists comma-separated, strings escaped."""
    if x is None:
        return "--"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return count(float(x)) if abs(x) >= 1000 else str(x)
    if isinstance(x, float):
        return sci(x) if (x != 0 and (abs(x) < 1e-2 or abs(x) >= 1e4)) else f"{x:g}"
    if isinstance(x, (list, tuple)):
        return ", ".join(fv(v) for v in x)
    return tex(x)


def _ep(epochs: Any, warm: Any = None) -> str:
    return fv(epochs) if warm is None else f"{fv(epochs)} ({fv(warm)})"


def _row(cells: list[str]) -> str:
    return " & ".join(cells) + r" \\"


def anchor_patch() -> Any:
    from src.models.anchor import ANCHOR_ARCH

    return ANCHOR_ARCH.get("patch_size")


def encoder_row(label: str, rel: str, root: Path, m_name: Optional[str]) -> str:
    c = _yaml(rel, root)
    if c is None:
        return _row([tex(label)] + [blocked(f"config {rel}")] * 6)
    ref = lr_reference_batch(PRETRAIN_CODE, root)
    lr = None if ref is None else float(c["base_lr"]) * float(c["batch_size"]) / ref
    patch = anchor_patch() if c.get("arch") == "anchor" else None
    if c.get("beta_schedule") == "sigmoid":
        beta = f"$\\beta$ sigmoid-annealed to {fv(c.get('beta'))} (steepness {fv(c.get('sigmoid_steepness'))})"
    else:
        beta = f"$\\beta$ = {fv(c.get('beta'))} ({fv(c.get('beta_schedule'))})"
    init = c.get("init")
    if init == "file":
        src = Path(str(c.get("init_encoder", ""))).parent.name
        init_txt = "init.\\ from M" if (m_name and src.startswith(m_name)) else f"init.\\ from {tex(src)}"
    else:
        init_txt = f"{fv(init)} init."
    if c.get("data_source") == "external":
        data = f"MIMIC-IV-ECG, {fv(c.get('val_fraction'))} of subjects held out"
    elif c.get("pretrain_pool") == "all":
        data = "every assigned training record, no hold-out"
    else:
        data = f"outer-fold pool minus inner fold {fv(c.get('val_inner_fold'))}"
    other = "; ".join([OBJECTIVE_LABELS.get(str(c.get("objective")), tex(c.get("objective"))), beta, init_txt,
                       data, f"weight decay {fv(c.get('weight_decay'))}", f"grad.\\ clip {fv(c.get('grad_clip'))}",
                       "bf16" if c.get("amp") else "fp32"])
    return _row([tex(label), optimiser_in(PRETRAIN_CODE, root), sci(lr), fv(c.get("batch_size")),
                 _ep(c.get("epochs"), c.get("warmup_epochs")),
                 f"{fv(c.get('mask_ratio'))} / {fv(patch)}", other])


def cinc_row(root: Path) -> str:
    t = _read(CINC_MANIFEST, root)
    label = "CinC encoder (entry 2813; fixed input)"
    if t is None:
        return _row([label] + [blocked(f"manifest {CINC_MANIFEST}")] * 6)
    man = json.loads(t)
    hp = man.get("hparams", {})
    ref = lr_reference_batch(CINC_CODE, root)
    bs_rule = _CINC_BS.search(_read(CINC_CODE, root) or "") is not None
    gbs = hp["batch_size"] * hp["num_gpus"] * hp["num_nodes"] if bs_rule else None
    lr = None if (ref is None or gbs is None) else float(hp["learning_rate"]) * gbs / ref
    other = "; ".join([f"alignment {fv(hp.get('regularization_metric'))} on {fv(hp.get('regularization_tokens'))} "
                       "tokens", f"checkpoint at epoch {fv(man.get('epoch'))}",
                       f"{fv(hp.get('batch_size'))} per GPU on {fv(hp.get('num_gpus'))}$\\times$"
                       f"{fv(hp.get('num_nodes'))} GPUs", f"weight decay {fv(hp.get('learning_rate_weight_decay'))}"])
    return _row([label, optimiser_in(CINC_CODE, root), sci(lr),
                 fv(gbs) if gbs is not None else blocked(f"batch rule in {CINC_CODE}"),
                 _ep(hp.get("n_epochs"), hp.get("n_epochs_warmup")),
                 f"{fv(hp.get('mask_ratio'))} / {fv(man.get('arch', {}).get('patch_size'))}", other])


def head_lrs(head: dict) -> tuple[Optional[float], list[float]]:
    """Peak LR of a head config (``HeadConfig.peak_lr``) and the LR of each epoch it runs, from the head code's
    own schedule (``_build_schedule``, stepped per epoch as ``fit_head`` steps it)."""
    import torch

    from src.train.head import HeadConfig, _build_schedule

    cfg = HeadConfig.from_dict(head)
    if cfg.schedule != "anchor":
        return cfg.peak_lr, []
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=cfg.peak_lr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sch = _build_schedule(opt, cfg)
        used = []
        for _ in range(cfg.epochs):
            used.append(float(opt.param_groups[0]["lr"]))
            opt.step()
            sch.step()
    return cfg.peak_lr, used


def head_cells(head: dict, root: Path, extra: list[str]) -> list[str]:
    peak, used = head_lrs(head)
    lr = sci(peak)
    if used and any(abs(u - peak) > 1e-15 for u in used):
        lo_, hi_ = min(used), max(used)
        lr += f" (run at {sci(lo_)}" + (f"--{sci(hi_)})" if hi_ != lo_ else ")")
    other = "; ".join([*extra, f"{fv(head.get('kind'))} heads", f"dropout {fv(head.get('dropout'))}",
                       "class-balanced draws" if head.get("balanced") else "natural draws",
                       f"weight decay {fv(head.get('weight_decay'))}",
                       f"selection on {fv(head.get('select_metric'))}" if head.get("select_metric")
                       else "no selection"])
    return [optimiser_in(HEAD_CODE, root), lr, fv(head.get("batch_size")),
            _ep(head.get("epochs"), head.get("warmup_epochs")), "--", other]


def baseline_row(label: str, c: dict, root: Path) -> str:
    if "head" in c:  # S3.5: the anchor head recipe on frozen off-the-shelf ST-MEM features
        return _row([label, *head_cells(c["head"], root, [f"frozen ST-MEM features ({fv(c.get('feature_kind'))})"])])
    if "cnn" in c:
        k = c["cnn"]
        other = "; ".join([f"early stopping (patience {fv(k.get('patience'))}) on {fv(k.get('select_metric'))}",
                           f"plateau LR (factor {fv(k.get('plateau_factor'))}, patience {fv(k.get('plateau_patience'))})",
                           f"weight decay {fv(k.get('weight_decay'))}", f"dropout {fv(k.get('dropout'))}",
                           f"kernel {fv(k.get('kernel_size'))}", f"filters {fv(k.get('filters'))}",
                           "bf16" if k.get("bf16") else "fp32"])
        return _row([label, optimiser_in(CODE_OF_BLOCK["cnn"], root), sci(k.get("lr")), fv(k.get("batch_size")),
                     _ep(k.get("epochs")), "--", other])
    if "jidling" in c:
        j = c["jidling"]
        seq = j.get("net_seq_length") or [None]
        other = "; ".join([f"input {fv(seq[0])} samples", f"plateau LR (factor {fv(j.get('lr_factor'))}, patience "
                           f"{fv(j.get('lr_patience'))}, floor {fv(j.get('min_lr'))})",
                           f"weight decay {fv(j.get('weight_decay'))}", f"dropout {fv(j.get('dropout_rate'))}",
                           f"kernel {fv(j.get('kernel_size'))}", f"filters {fv(j.get('net_filter_size'))}",
                           f"selection {fv(j.get('select_metric'))}"])
        return _row([label, optimiser_in(CODE_OF_BLOCK["jidling"], root), sci(j.get("lr")), fv(j.get("batch_size")),
                     _ep(j.get("epochs")), "--", other])
    b = c.get("baseline") or {}
    name = b.get("name")
    if name == "random":
        return _row([label, "--", "--", "--", "--", "--", f"{fv(b.get('n_draws'))} random score draws"])
    if name == "classical_gbm":
        other = "; ".join([f"max.\\ {fv(b.get('max_iter'))} iterations", f"max.\\ leaf nodes "
                           f"{fv(b.get('max_leaf_nodes'))}", f"early stopping on {fv(b.get('select_metric'))}"
                           if b.get("early_stopping") else "no early stopping"])
        return _row([label, "--", fv(b.get("learning_rate")), "--", "--", "--", other])
    if "C" in b:  # S3.2: logistic regression on demographics (and the six labels)
        extra = [f"missing-label indicator {fv(b['six_missing_indicator'])}"] if "six_missing_indicator" in b else []
        return _row([label, "--", "--", "--", "--", "--", "; ".join([f"logistic regression, $C$ = {fv(b['C'])}",
                                                                      *extra])])
    params = "; ".join(f"{tex(k)} {fv(v)}" for k, v in b.items() if k != "name")
    return _row([label, "--", "--", "--", "--", "--", params or "--"])


def build_hyperparams(rows: list[dict], out: Path, root: Path = REPO_ROOT) -> int:
    from scripts.paper.digest import BASELINE_MODELS, FOUNDATION_MODELS

    del rows  # design constants only: nothing here comes from, or goes into, the registry
    nc = 7
    m_cfg = _yaml(M_CONFIG, root)
    m_name = None if m_cfg is None else m_cfg.get("name")
    body = [_block(nc, "Encoders (self-supervised pretraining)"), cinc_row(root)]
    body += [encoder_row(label, rel, root, m_name) for label, rel in ENCODER_CONFIGS]
    body.append(r"\midrule")
    body.append(_block(nc, "Classification head (registered recipe; every encoder above)"))
    hc = _yaml(HEAD_CONFIG, root)
    if hc is None:
        body.append(_row(["Per-lead heads"] + [blocked(f"config {HEAD_CONFIG}")] * 6))
    else:
        extra = [f"{fv(hc.get('feature_kind'))} features of the frozen encoder", f"labels {fv(hc.get('label_policy'))}"]
        body.append(_row(["Per-lead heads", *head_cells(hc["head"], root, extra)]))
    body.append(r"\midrule")
    body.append(_block(nc, "Baselines"))
    labels = {**BASELINE_MODELS, **FOUNDATION_MODELS}
    order = list(labels)
    cfgs = []
    for p in sorted(glob.glob(str(root / BASELINE_CONFIGS))):
        c = _yaml(str(Path(p).relative_to(root)), root) or {}
        run = str(c.get("run_name") or Path(p).stem)
        cfgs.append((order.index(run) if run in order else len(order), run, c))
    for _, run, c in sorted(cfgs, key=lambda t: (t[0], t[1])):
        body.append(baseline_row(tex(labels.get(run, run)), c, root))
    header = ("Component & Optimiser & Learning rate & Batch & Epochs (warm-up) & Mask ratio / patch & "
              "Other key settings")
    source = ("design constants, not results: own encoders from configs/own_encoder/{cpilot_mse,m_mse,mc_mse,"
              "final_mc_mse}.yaml (peak LR = base_lr x global batch / the reference batch of the LR rule in "
              f"{PRETRAIN_CODE}; patch from src/models/anchor.py ANCHOR_ARCH for arch 'anchor'); the CinC encoder "
              f"from the checkpoint hyperparameters in {CINC_MANIFEST} (its batch and LR rule from {CINC_CODE} "
              f"configure_optimizers; the checkpoint was not produced by this repository's chagas.yaml, 03 section "
              f"3.1); the head from {HEAD_CONFIG} 'head' block (peak = HeadConfig.peak_lr; the LR it runs at = "
              f"{HEAD_CODE} _build_schedule stepped per epoch); baselines from {BASELINE_CONFIGS} (labels from "
              "scripts/paper/digest.py). Optimiser = the torch.optim class each training module constructs; "
              "-- = not applicable or not a setting of that model.")
    return write_table(out, "llllllp{6.5cm}", header, body, source,
                       notes=(GENERATOR, "No computing budget: no registry row or committed file records the "
                              "training GPU-hours of each programme (run logs live under results/runs/, which is "
                              "not committed). Encoder warm-up starts at 0.5x the peak LR (src/objectives/"
                              "pretrain.py lr_factor).",))


# --------------------------------------------------------------------------
# Macros the prose may cite from these tables
# --------------------------------------------------------------------------

#: (macro stem, quantity, cell token, definition)
LINE_MACROS = (("lineRbbbCodeNeg", "RBBB", "CODE-15%.10.2s.neg", "RBBB share of 10.2 s CODE-15% negatives"),
               ("lineNormalEcgCodeNeg", "normal_ecg", "CODE-15%.10.2s.neg",
                "Normal-ECG share of 10.2 s CODE-15% negatives"),
               ("lineFemaleCodeNeg", "female", "CODE-15%.10.2s.neg", "Female share of 10.2 s CODE-15% negatives"),
               ("lineRbbbCodePos", "RBBB", "CODE-15%.10.2s.pos", "RBBB share of 10.2 s CODE-15% positives"),
               ("lineNearNormalCodePos", "near_normal_six", "CODE-15%.10.2s.pos",
                "Share of 10.2 s CODE-15% positives with none of the six conduction labels"),
               ("lineFemaleSami", "female", "SaMi-Trop.10.2s", "Female share of 10.2 s SaMi-Trop records"),
               ("lineNormalEcgSami", "normal_ecg", "SaMi-Trop.10.2s", "Normal-ECG share of 10.2 s SaMi-Trop records"))


def macros(rows: list[dict], add: Callable[..., None]) -> None:
    """``add(name, value, kind, definition, how, source, script)`` for every number the prose may cite from
    these tables that paper/tables/macros.tex does not already define."""
    reg = reg_of(rows)
    shift = SHIFT_SCRIPT
    for stem, q, cell, defin in LINE_MACROS:
        for side, suf in (("with120", "With"), ("without120", "Without")):
            es = f"S9.shift:line.pheno.{q}.{cell}.{side}"
            add(f"{stem}{suf}", reg.value(es, "share", model="dataset"), "pct",
                f"{defin} {'with' if side == 'with120' else 'without'} the strong 120 Hz line", "row",
                f"{es} / share", shift)
    for stem, cell, defin in (("lineAgeCodeNeg", "CODE-15%.10.2s.neg", "Mean age of 10.2 s CODE-15% negatives"),
                              ("lineAgeCodePos", "CODE-15%.10.2s.pos", "Mean age of 10.2 s CODE-15% positives"),
                              ("lineAgeSami", "SaMi-Trop.10.2s", "Mean age of 10.2 s SaMi-Trop records")):
        for side, suf in (("with120", "With"), ("without120", "Without")):
            es = f"S9.shift:line.pheno.age.{cell}.{side}"
            r = reg.one(es, "mean", model="dataset")
            word = "with" if side == "with120" else "without"
            add(f"{stem}{suf}", None if r is None else float(r["value"]), "f1",
                f"{defin} {word} the strong 120 Hz line (years)", "row", f"{es} / mean", shift)
            for b, i in (("Low", "ci_low"), ("High", "ci_high")):
                add(f"{stem}{suf}{b}", None if r is None or r.get(i) is None else float(r[i]), "f1",
                    f"{b.lower()}er 95% patient-cluster bound of {stem}{suf}", "row", f"{es} / mean", shift)
    flaws = "scripts/experiments/s9_flaws_duplicates.py"
    for name, es, defin in (("dupRows", "S9.flaws:dup_rows", "Records in groups of byte-identical recordings"),
                            ("leakRowsPositive", "S9.flaws:leak_rows_all_folds_positive",
                             "Chagas-positive records with an identical copy in another outer fold"),
                            ("dupGroupsCrossSource", "S9.flaws:dup_groups_cross_source",
                             "Groups of byte-identical recordings spanning two training corpora")):
        add(name, reg.value(es, "count", model="dataset"), "int", defin, "row", f"{es} / count", flaws)
    near = near_duplicate_rows(reg)
    hits = [float(r["value"]) for got in near.values() for k, r in got.items() if k != "queries"]
    add("nearDupSamiCode", max(hits) if hits else None, "int",
        "SaMi-Trop records with a near-identical CODE-15% recording, the largest count over windows and thresholds",
        "max over rows", "S9.flaws:near_dup_sami_code_<window>s_records_ge_<r> / count",
        "scripts/experiments/s9_flaws_near_duplicates.py")


def macro_values(rows: list[dict]) -> list[tuple[str, Optional[float], str, str]]:
    out: list[tuple[str, Optional[float], str, str]] = []
    macros(rows, lambda name, value, kind, definition, how, source, script: out.append((name, value, kind, source)))
    return out


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

TABLES: dict[str, Callable[[list[dict], Path], int]] = {
    "tab_line120": build_line120,
    "tab_duplicates": build_duplicates,
    "tab_perfold": build_perfold,
    "tab_entries_full": build_entries_full,
    "tab_hyperparams": build_hyperparams,
}


def main(argv: list[str] | None = None) -> int:
    from src.eval.registry import REGISTRY_PATH, read

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", choices=list(TABLES), help="build one table (repeatable)")
    ap.add_argument("--registry", type=Path, default=Path(os.environ.get("SBN_REGISTRY", REGISTRY_PATH)))
    ap.add_argument("--table-dir", type=Path, default=Path(os.environ.get("SBN_TABLE_DIR", TABLE_DIR)))
    ap.add_argument("--macros", action="store_true", help="print the macro values instead of writing tables")
    args = ap.parse_args(argv)
    rows = list(read(args.registry)) if args.registry.exists() else []
    if args.macros:
        for name, value, kind, source in macro_values(rows):
            print(f"\\{name} = {value} ({kind}; {source})")
        return 0
    args.table_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in args.only or list(TABLES):
        out = args.table_dir / f"{name}.tex"
        n = TABLES[name](rows, out)
        total += n
        print(f"wrote {out} ({n} blocked cell(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
