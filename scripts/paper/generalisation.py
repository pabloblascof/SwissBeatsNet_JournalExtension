"""Manuscript tables for S9.lodo / S9.overfit (DECISIONS.md D-097), from the raw registry rows.

``tab_lodo`` (main text): leave-one-corpus-out against in-domain, for the MIMIC-only encoder (M, the clean
reading) and the registered recipe (E1), on each held-out corpus's target frames, plus the PTB-XL flag rates.
``tab_overfit`` (supplement): train-test gaps, learning curves, training length and label permutation.
``tab_variance`` (supplement): within-corpus variance components beside the leave-one-corpus-out shifts.

Every level is the mean of the 15 runs (5 reporting folds x 3 head seeds); every difference is paired by fold
and head seed, averaged over seeds per fold, with a t interval over folds (``s4c_readout.clustered``). Rows are
the newest non-provisional row of each exact run id (head runs) or of each (model, split, seed) identity of the
S9 analyses (flags, in-sample frames, variance), whose producing family is named in the row's notes.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from scripts.experiments import s9_generalisation as G
from scripts.paper.tables_s9 import blocked, write_table

_FAMILY = re.compile(r"(?:^|;\s*)family (\S+?);")
SOURCE_SCRIPT = "scripts/experiments/s9_generalisation.py"
GENERATOR = "Table generator: scripts/paper/generalisation.py (D-097)."


# ---------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------


def _analysis_tables(rows: list[dict], prefix: str) -> dict[str, dict[tuple[str, str], dict[tuple[int, int], dict]]]:
    """family -> (key, metric) -> (fold, seed) -> newest row, for analysis rows whose eval_set starts with
    ``prefix`` (``S9.lodo:ptbxl_flag_rate.``, ``S9.overfit:insample.``)."""
    out: dict[str, dict] = defaultdict(dict)
    for r in rows:
        if not str(r.get("eval_set", "")).startswith(prefix) or r.get("provisional"):
            continue
        m = _FAMILY.search(str(r.get("notes", "")))
        fold = re.match(r"outer_fold_(\d+)", str(r.get("split", "")))
        if m is None or fold is None:
            continue
        key = (r["eval_set"][len(prefix):], r["metric"])
        ks = (int(fold.group(1)), int(r["seed"]))
        cell = out[m.group(1)].setdefault(key, {})
        if ks not in cell or r["timestamp"] >= cell[ks]["timestamp"]:
            cell[ks] = r
    return dict(out)


def _variance_rows(rows: list[dict]) -> dict[str, dict[tuple[str, str, str], dict]]:
    """family -> (frame, metric, component) -> newest ``S9.overfit:var.*`` row."""
    out: dict[str, dict] = defaultdict(dict)
    rx = re.compile(r"^S9\.overfit:var\.(.+)\.(tpr_at_5|auroc)\.(between_fold_sd|within_fold_seed_sd|bootstrap_se)$")
    for r in rows:
        m = rx.match(str(r.get("eval_set", "")))
        if m is None or r.get("provisional") or not str(r.get("model", "")).startswith("family_"):
            continue
        fam = r["model"][len("family_"):]
        key = (m.group(1), m.group(2), m.group(3))
        if key not in out[fam] or r["timestamp"] >= out[fam][key]["timestamp"]:
            out[fam][key] = r
    return dict(out)


class Data:
    """Everything the generalisation tables, figure and macros read."""

    def __init__(self, rows: list[dict]):
        self.head = G.newest_by_run(rows, G.all_families())
        self.flags = _analysis_tables(rows, "S9.lodo:ptbxl_flag_rate.")
        self.insample = _analysis_tables(rows, "S9.overfit:insample.")
        self.noline = _analysis_tables(rows, "S9.lodo:noline.")  # post hoc (D-097 addendum)
        #: families with any in-sample row (their missing frames were attempted and could not be built)
        self.insample_families = set(self.insample)
        self.variance = _variance_rows(rows)

    # values ---------------------------------------------------------------

    def table(self, family: str, eval_set: str, metric: str, kind: str = "head") -> dict[tuple[int, int], float]:
        src = {"head": self.head, "flags": self.flags, "insample": self.insample, "noline": self.noline}[kind]
        return {ks: float(r["value"]) for ks, r in src.get(family, {}).get((eval_set, metric), {}).items()}

    def level(self, family: str, eval_set: str, metric: str, kind: str = "head") -> Optional[float]:
        t = self.table(family, eval_set, metric, kind)
        return float(np.mean(list(t.values()))) if len(t) == len(G.FOLDS) * len(G.SEEDS) else None

    def paired(self, a: tuple, b: tuple) -> Optional[dict[str, Any]]:
        """``a - b``; each side is ``(family, eval_set, metric[, kind])``."""
        ta, tb = self.table(*a), self.table(*b)
        if len(ta) != 15 or len(tb) != 15:
            return None
        return G.clustered({ks: ta[ks] - tb[ks] for ks in ta})

    def component(self, family: str, frame: str, metric: str, comp: str) -> Optional[dict]:
        return self.variance.get(family, {}).get((frame, metric, comp))


_DATA: dict[int, Data] = {}


def data_of(rows: list[dict]) -> Data:
    key = id(rows)
    if key not in _DATA:
        _DATA.clear()
        _DATA[key] = Data(rows)
    return _DATA[key]


# ---------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------


def _lv(x: Optional[float], pct: bool = False) -> str:
    if x is None:
        return blocked("S9 generalisation run")
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def _df(c: Optional[dict], pct: bool = False) -> str:
    if not c or c.get("mean") is None:
        return blocked("S9 generalisation run")
    k = 100.0 if pct else 1.0
    fmt = (lambda v: f"{k * v:+.1f}") if pct else (lambda v: f"{v:+.3f}")
    ci = c.get("ci95")
    return f"{fmt(c['mean'])} \\small{{[{fmt(ci[0])}, {fmt(ci[1])}]}}" if ci else fmt(c["mean"])


#: (held-out tag, row label, frame, metric, kind, percent?)
LODO_ROWS = (
    ("code", r"REDS-II analogue (CODE-15\%, $\geq$8\,s), TPR@5\%", "L2_code_hard", "tpr_at_5", "head", False),
    ("code", r"ELSA-Brasil analogue (near-normal), TPR@5\%", "L2_P2n_code_near_normal", "tpr_at_5", "head", False),
    ("code", r"Within CODE-15\% (all records), AUROC", "cohort_code15", "auroc", "head", False),
    ("code", r"Within CODE-15\% (all records), TPR@5\%", "cohort_code15", "tpr_at_5", "head", False),
    ("sami", r"SaMi-Trop 3 analogue, TPR@5\%", "L2_sami_hard", "tpr_at_5", "head", False),
    ("sami", r"\quad abnormal-ECG positives, TPR@5\%", "L2_sami_hard_abnormal_ecg", "tpr_at_5", "head", False),
    ("sami", r"\quad normal-ECG positives, TPR@5\%", "L2_sami_hard_normal_ecg", "tpr_at_5", "head", False),
    ("ptbxl", r"PTB-XL records flagged, all (\%)", "all", "share", "flags", True),
    ("ptbxl", r"\quad near-normal (none of six labels) (\%)", "near_normal", "share", "flags", True),
    ("ptbxl", r"\quad any of the six labels (\%)", "abnormal", "share", "flags", True),
    ("ptbxl", r"\quad RBBB (\%)", "rbbb", "share", "flags", True),
    ("ptbxl", r"REDS-II analogue, TPR@5\%", "L2_code_hard", "tpr_at_5", "head", False),
    ("ptbxl", r"SaMi-Trop 3 analogue, TPR@5\%", "L2_sami_hard", "tpr_at_5", "head", False),
    ("noline", r"CODE-15\% out: REDS-II analogue, TPR@5\%", "L2_code_hard", "tpr_at_5", "noline", False),
    ("noline", r"CODE-15\% out: ELSA-Brasil analogue, TPR@5\%", "L2_P2n_code_near_normal", "tpr_at_5", "noline", False),
    ("noline", r"CODE-15\% out: ELSA-Brasil analogue, AUROC", "L2_P2n_code_near_normal", "auroc", "noline", False),
    ("noline", r"SaMi-Trop out: SaMi-Trop 3 analogue, TPR@5\%", "L2_sami_hard", "tpr_at_5", "noline", False),
)
#: which leave-one-corpus-out family a post hoc no-line row reads
NOLINE_HELD = {"L2_code_hard": "code", "L2_P2n_code_near_normal": "code", "L2_sami_hard": "sami"}
HELD_LABEL = {"code": r"CODE-15\% held out (head: SaMi-Trop positives v.\ PTB-XL negatives)",
              "sami": r"SaMi-Trop held out (head: CODE-15\% and PTB-XL)",
              "ptbxl": r"PTB-XL held out (head: CODE-15\% and SaMi-Trop)",
              "noline": r"Post hoc: 120\,Hz sub-chain removed from both classes"}


def build_lodo(rows: list[dict], out: Path) -> int:
    d = data_of(rows)
    body, last = [], None
    for held, label, es, metric, kind, pct in LODO_ROWS:
        if held != last:
            if last is not None:
                body.append(r"\midrule")
            body.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{HELD_LABEL[held]}}}}} \\")
            last = held
        cells = []
        for enc in ("M", "E1"):
            tag = NOLINE_HELD[es] if held == "noline" else held
            fam, comp = f"lodo_{tag}_{enc}", f"in_{enc}"
            cells += [_lv(d.level(comp, es, metric, kind), pct), _lv(d.level(fam, es, metric, kind), pct),
                      _df(d.paired((fam, es, metric, kind), (comp, es, metric, kind)), pct)]
        body.append(f"{label} & " + " & ".join(cells) + r" \\")
    header = [r" & \multicolumn{3}{c}{MIMIC-only encoder (M)} & \multicolumn{3}{c}{Registered recipe (E1)}",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}"
              r"Frame & In-domain & Held out & $\Delta$ [95\% CI] & In-domain & Held out & $\Delta$ [95\% CI]"]
    source = ("results/registry.jsonl: head runs own_outer_lodo_<code|sami|ptbxl>_<encoder>_f<k>_s<h> (task S9.lodo, "
              "split outer_fold_<k>_lodo_<h>) against the in-domain runs own_outer_own_m_mse_per_lead_b1_ext_s0_f<k>_"
              "s<h> and own_outer_own_mc_mse_per_lead_b1_f<k>_s0_f<k>_s<h>; frames from the S4C, S1.9 (code) and "
              "S4C.diag backfills; PTB-XL flag rates S9.lodo:ptbxl_flag_rate.<stratum> / share (" + SOURCE_SCRIPT +
              " stage flags). Levels: mean of 15 runs; Delta: held out minus in-domain, paired by fold and head "
              "seed, mean over seeds per fold, t interval over folds. D-097.")
    return write_table(out, "lrrrrrr", header, body, source,
                       notes=(GENERATOR, "M never saw any Challenge corpus (MIMIC-IV-ECG only): the clean reading. "
                              "E1's encoders saw the pool records of all three corpora without labels.",))


#: (row label, family, comparator family or None)
OVERFIT_ROWS = (
    (r"Registered recipe (E1), 1 epoch, full pool", "in_E1", None),
    (r"MIMIC-only encoder (M), same head", "in_M", None),
    (r"CinC encoder, same head", "in_CinC", None),
    (r"E1, 30\% of training patients", "lc0p3_E1", "in_E1"),
    (r"E1, 10\% of training patients", "lc0p1_E1", "in_E1"),
    (r"E1, 3\% of training patients", "lc0p03_E1", "in_E1"),
    (r"E1, 1\% of training patients", "lc0p01_E1", "in_E1"),
    (r"E1, 3 epochs", "ep3_E1", "in_E1"),
    (r"E1, 10 epochs", "ep10_E1", "in_E1"),
    (r"E1, labels permuted within CODE-15\%", "permwithin_E1", "in_E1"),
    (r"E1, labels permuted across all records", "permall_E1", "in_E1"),
)
OVERFIT_COLS = (("T3_test_composite", "tpr_at_5"), ("cohort_code15", "auroc"), ("L2_sami_hard", "tpr_at_5"),
                ("L2_P2n_code_near_normal", "tpr_at_5"))


def build_overfit(rows: list[dict], out: Path) -> int:
    d = data_of(rows)
    body = []
    for label, fam, comp in OVERFIT_ROWS:
        cells = []
        for es, metric in OVERFIT_COLS:
            test = d.level(fam, es, metric)
            ins = d.level(fam, es, metric, "insample")
            # a run family whose reporting-fold frame exists but whose in-sample frame cannot be built in every run
            # (too few training positives at a small fraction for the 2%-prevalence constructions) is "--"
            cells += ["--" if (ins is None and test is not None and fam in d.insample_families) else _lv(ins),
                      _lv(test)]
        c = d.paired((fam, "T3_test_composite", "tpr_at_5"), (comp, "T3_test_composite", "tpr_at_5")) if comp else None
        cells.append(_df(c) if comp else "--")
        body.append(f"{label} & " + " & ".join(cells) + r" \\")
        if fam == "in_CinC":
            body.append(r"\midrule")
    header = [r" & \multicolumn{2}{c}{Composite TPR@5\%} & \multicolumn{2}{c}{Within CODE-15\% AUROC} & "
              r"\multicolumn{2}{c}{SaMi-Trop 3 an. TPR@5\%} & \multicolumn{2}{c}{ELSA-Brasil an. TPR@5\%} & ",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}"
              r"Condition & Train & Test & Train & Test & Train & Test & Train & Test & $\Delta$ test composite"]
    source = ("results/registry.jsonl: test = the reporting-fold rows of each run (base frames, S4C and S1.9 "
              "backfills); train = S9.overfit:insample.<frame> (" + SOURCE_SCRIPT + " stage insample: the "
              "training-pool predictions on a subsample matching the reporting fold per source and label; "
              "permutation runs scored against the labels they were fitted to). Delta: minus the registered recipe, "
              "paired by fold and head seed. Learning curves keep the optimisation steps (epochs = 1/fraction at "
              "the anchor's constant learning rate). D-097.")
    return write_table(out, "lrrrrrrrrr", header, body, source, notes=(GENERATOR,))


VARIANCE_ROWS = (("T3_test_composite", "tpr_at_5", "Composite, TPR@5\\%"),
                 ("L2_code_hard", "tpr_at_5", "REDS-II analogue, TPR@5\\%"),
                 ("L2_sami_hard", "tpr_at_5", "SaMi-Trop 3 analogue, TPR@5\\%"),
                 ("L2_P2n_code_near_normal", "tpr_at_5", "ELSA-Brasil analogue, TPR@5\\%"),
                 ("cohort_code15", "auroc", "Within CODE-15\\%, AUROC"),
                 ("outer_fold_all", "auroc", "All records, AUROC"))
#: frame -> the held-out family whose shift is set beside the within-corpus SDs
SHIFT_OF = {"L2_code_hard": "code", "L2_P2n_code_near_normal": "code", "cohort_code15": "code",
            "L2_sami_hard": "sami"}


def build_variance(rows: list[dict], out: Path) -> int:
    d = data_of(rows)
    body = []
    for fam_label, fam in (("Registered recipe (E1)", "in_E1"), ("MIMIC-only encoder (M)", "in_M"),
                           ("CinC encoder", "in_CinC"), ("Arm C", "in_armC")):
        body.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{fam_label}}}}} \\")
        for es, metric, label in VARIANCE_ROWS:
            cells = []
            for comp in ("between_fold_sd", "within_fold_seed_sd", "bootstrap_se"):
                r = d.component(fam, es, metric, comp)
                cells.append(_lv(None if r is None else float(r["value"])))
            held = SHIFT_OF.get(es)
            enc = {"in_E1": "E1", "in_M": "M"}.get(fam)
            if held and enc:
                c = d.paired((f"lodo_{held}_{enc}", es, metric), (fam, es, metric))
                cells.append(_df(c))
            else:
                cells.append("--")
            body.append(f"\\quad {label} & " + " & ".join(cells) + r" \\")
    header = [r"Frame & Between folds (SD) & Between head seeds (SD) & Record bootstrap (SE) & "
              r"Corpus held out ($\Delta$)"]
    source = ("results/registry.jsonl: S9.overfit:var.<frame>.<metric>.<component> / sd (" + SOURCE_SCRIPT +
              " stage variance: SD of the five fold means; root mean over folds of the variance over three head "
              "seeds; mean per-run (ci_high - ci_low)/3.92), model family_<family>; the last column is the "
              "leave-one-corpus-out difference of tab_lodo for the corpus each frame belongs to. D-097.")
    return write_table(out, "lrrrr", header, body, source, notes=(GENERATOR,))


TABLES = {"tab_lodo": build_lodo, "tab_overfit": build_overfit, "tab_variance": build_variance}
