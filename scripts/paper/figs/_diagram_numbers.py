"""Numbers, colours and sources for the TikZ schematic diagrams (``fig_diagrams.py``).

Every number a diagram prints is a ``\\sbnn{<key>}`` macro, written by
:func:`write_numbers_tex` into the build directory beside the TikZ sources.
Each value comes from exactly one of five places, recorded in its
:class:`Number` and listed in the figure's caption file:

``registry``   a row of ``results/registry.jsonl``: the corpus counts this
               module registers (task ``S9.diagrams``, :func:`register`), the
               organisers' published leaderboard rows (task
               ``external_published``, D-044/D-045), or the mean of a
               model's 5 folds x 3 head seeds (the paper's cell convention,
               ``docs/paper_handoff/04_EVALUATION_PROTOCOL.md`` section 2.5).
``published``  a cited paper, read in the primary source ([V]) or a
               secondary one ([S]); see :data:`PUBLISHED`.
``config``     a hyperparameter read from a config file at build time.
``readout``    a committed S4C read-out file (``results/experiments/*.json``),
               itself a fold-clustered paired difference of registry rows.

A key that cannot be resolved (statistic not registered, file absent) is
left undefined, and the TeX side prints a visible ``n.r.`` marker in its
place (the registry rule: a statistic that is not registered is not drawn).

Registration (run once; idempotent; CPU only, about three minutes)::

    python -m scripts.paper.figs._diagram_numbers register [--dry-run]

writes ``results/analysis/diagrams/cohort_map.json`` (the output file the
captions cite) and appends the ``S9.diagrams:*`` rows through
``scripts.experiments.register_analysis`` (no other road into the registry).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STREAM = "diagrams"
ANALYSIS = "cohort_map"
METADATA = "data/cache/metadata.parquet"
MIMIC_CONFIG = "configs/own_encoder/m_mse.yaml"
OUT_JSON = REPO_ROOT / "results" / "analysis" / "diagrams" / "cohort_map.json"

#: Training sources and their short tags (keys and TeX macro suffixes).
SOURCES = (("CODE-15%", "code"), ("SaMi-Trop", "sami"), ("PTB-XL", "ptb"))
N_OUTER = 5
SELECTION_INNER_FOLD = 3

#: Registered E1 reporting runs (5 fold encoders x 3 head seeds), as 06 section 1c pools them.
E1_OUTER_RUNS = re.compile(r"^own_outer_own_mc_mse_per_lead_b1_f\d+_s0_f\d+_s\d+$")
REPORTING_SPLIT = re.compile(r"^outer_fold_\d+$")

#: Published leaderboard rows (registry, task external_published): our entry and the winner.
ENTRY_2813 = "published_2813"
ENTRY_WINNER = "published_2372"  # rank 1, Biomed-Cardio (06 section 10)
TEST_COHORT_ROWS = (("REDS-II", "reds"), ("SaMi-Trop_3", "samithree"), ("ELSA-Brasil", "elsa"))

READOUTS = {
    "A": REPO_ROOT / "results/experiments/s4c_wave_a_readout.json",
    "B": REPO_ROOT / "results/experiments/s4c_wave_b_readout.json",
    "C": REPO_ROOT / "results/experiments/wavec_readout.json",
    "D": REPO_ROOT / "results/experiments/waved_readout.json",
}

CITATIONS = {
    "Reyna2026Challenge": "Reyna et al. 2026, Physiol. Meas. 47(10):105010, doi:10.1088/1361-6579/aead44 "
                          "(organisers' Challenge paper, published version, refs.bib Reyna2026Challenge; full text "
                          "read 2026-11-13: section 2.1 data sources, section 2.2.2 augmentation, tables 1-2) [V]",
    # the arXiv preprint of the same paper: cited only for values the published version does not give
    "Reyna2025": "Reyna et al. 2025, arXiv:2510.02202 (preprint of Reyna et al. 2026, Physiol. Meas. "
                 "47(10):105010; HTML read 2026-10-20; table 1 split of REDS-II by validation and test) [V]",
    "ChallengePage": "PhysioNet Challenge 2025 web page, https://moody-challenge.physionet.org/2025/ "
                     "(quoted in docs/paper_handoff/02_DATA.md section 2) [S]",
    "Morillo2015": "Morillo et al. 2015, N Engl J Med 373:1295-1306, doi:10.1056/NEJMoa1507574 (BENEFIT; abstract "
                   "read via Europe PMC 2026-10-20) [V]",
    "Sabino2013": "Sabino et al. 2013, Circulation, doi:10.1161/CIRCULATIONAHA.112.123612 (REDS-II donor cohort; "
                  "abstract read via Europe PMC 2026-10-20) [V]",
    "Schmidt2015": "Schmidt et al. 2015, Int J Epidemiol, doi:10.1093/ije/dyu027 (ELSA-Brasil cohort profile: "
                   "'15 105 civil servants'; abstract read via Europe PMC 2026-10-20) [V]",
    "Cardoso2016": "Cardoso et al. 2016, BMJ Open 6:e011181 (SaMi-Trop: 'patients with chronic Chagas "
                   "cardiomyopathy', title) [S]",
    "Gow2023": "Gow et al., MIMIC-IV-ECG v1.0, PhysioNet, doi:10.13026/4nqg-sb35; 500 Hz, 10 s per "
               "src/data/mimic.py and data/manifests/mimic_iv_ecg.json [S]",
    "Villar2014": "Villar et al. 2014, Cochrane CD003463, doi:10.1002/14651858.CD003463.pub2 (refs.bib, VERIFIED) [S]",
    "Nunes2018": "Nunes et al. 2018, Circulation 138:e169-e209 (AHA scientific statement) [S]",
}

#: Numbers quoted from papers: key -> (TeX text, citation key). Counts only from the organisers' paper.
PUBLISHED: dict[str, tuple[str, str]] = {
    # hidden cohorts: the organisers' published paper (Reyna2026Challenge): section 2.1 (data sources), table 1
    # (before augmentation), table 2 (after augmentation, i.e. as scored), section 2.2.2 (augmentation)
    "reds-src-all": ("1{,}979", "Reyna2026Challenge"),    # REDS-II records, validation + test (2.1; table 1)
    "reds-pat-all": ("631", "Reyna2026Challenge"),        # REDS-II patients, validation + test (2.1)
    # PREPRINT ONLY: the published version gives REDS-II as one block (1,979 records, table 1); the split into
    # validation (1,419) and test (560) source records is in the preprint's table 1 alone
    "reds-val-src": ("1{,}419", "Reyna2025"),
    "reds-val-scored": ("37{,}779", "Reyna2026Challenge"),  # table 2
    "reds-val-prev": ("2.05\\%", "Reyna2026Challenge"),    # table 2
    "reds-test-src": ("560", "Reyna2025"),                 # PREPRINT ONLY (see reds-val-src)
    "reds-test-scored": ("13{,}720", "Reyna2026Challenge"),  # table 2
    "reds-test-prev": ("2.04\\%", "Reyna2026Challenge"),   # table 2
    # the REDS-II database's rate as section 2.1 states it ("the sampling frequency is 300 Hz"); the scored
    # validation and test records were then resampled at random to 300-1000 Hz (section 2.2.2, item 5): see
    # test-resampled-fs. Print it as the rate at source, never as the rate of the scored records.
    "reds-fs": ("300", "Reyna2026Challenge"),
    # DISCREPANCY WITHIN THE CITED SOURCE: section 2.1 says 3855 records, table 1 says 3,854 (the preprint has the
    # same pair). Kept at the section 2.1 text value; not resolved here (flagged to the author, 2026-11-13).
    "samithree-src": ("3{,}855", "Reyna2026Challenge"),
    "samithree-scored": ("53{,}444", "Reyna2026Challenge"),  # table 2
    "samithree-prev": ("2.06\\%", "Reyna2026Challenge"),    # table 2
    # section 2.1: "the sampling frequency varies, including 300 Hz, 500 Hz, 600 Hz, and 1000 Hz" (at source; the
    # scored records were resampled as for REDS-II, section 2.2.2)
    "samithree-fs": ("\\textbf{300}, 500, 600 and 1000", "Reyna2026Challenge"),
    # section 2.2.2 item 5: "a new sampling frequency, chosen uniformly at random from 300 Hz, ..., 1000 Hz", for the
    # records of "the validation and test sets" (the CinC paper and the preprint restrict the transformations to
    # REDS-II and SaMi-Trop 3; whether ELSA-Brasil was resampled is an open author check, LIT_WATCH 2026-11-13)
    "test-resampled-fs": ("300--1000", "Reyna2026Challenge"),
    "test-prev-target": ("2\\%", "Reyna2026Challenge"),    # 2.1: "oversampled ... to create a positivity rate of 2%"
    "elsa-src": ("13{,}739", "Reyna2026Challenge"),        # 2.1; table 1
    "elsa-pat": ("13{,}739", "Reyna2026Challenge"),        # 2.1: "13 739 ECG records from 13 739 ... patients"
    "elsa-scored": ("13{,}739", "Reyna2026Challenge"),     # table 2
    "elsa-prev": ("2.04\\%", "Reyna2026Challenge"),        # table 2
    "elsa-fs": ("300", "Reyna2026Challenge"),              # 2.1, at source (see test-resampled-fs)
    "reds-test-prevx": ("0.0204", "Reyna2026Challenge"),   # bar lengths (0-1) of the scored prevalences above
    "samithree-prevx": ("0.0206", "Reyna2026Challenge"),
    "elsa-prevx": ("0.0204", "Reyna2026Challenge"),
    "test-duration": ("10", "Reyna2026Challenge"),         # 2.1: "approximately 10 s" for every hidden cohort
    # training corpora formats, as the organisers describe them
    "code-dur": ("7.3 or 10.2", "ChallengePage"),
    "sami-dur": ("7.3 or 10.2", "ChallengePage"),
    "ptb-dur": ("10", "ChallengePage"),
    "code-years": ("2010--2016", "ChallengePage"),
    "ptb-years": ("1989--1996", "ChallengePage"),
    "mimic-fs": ("500", "Gow2023"),
    "mimic-dur": ("10", "Gow2023"),
    # BENEFIT
    "benefit-n": ("2{,}854", "Morillo2015"),
    "benefit-bzn": ("27.5\\%", "Morillo2015"),
    "benefit-placebo": ("29.1\\%", "Morillo2015"),
    "benefit-years": ("5.4", "Morillo2015"),
}


@dataclass(frozen=True)
class Number:
    """One printed value: its TeX text and where it comes from."""

    key: str
    text: str
    kind: str  # registry | published | config | readout
    source: str


@dataclass
class Numbers:
    """All resolved numbers plus the keys that could not be resolved."""

    values: dict[str, Number] = field(default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)

    def add(self, key: str, text: Optional[str], kind: str, source: str) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9\-]*", key):
            raise ValueError(f"bad number key {key!r}")
        if key in self.values or key in self.missing:
            raise ValueError(f"duplicate number key {key!r}")
        if text is None:
            self.missing[key] = source
        else:
            self.values[key] = Number(key, text, kind, source)

    def sources(self, keys: Optional[Iterable[str]] = None) -> list[str]:
        """Distinct source strings of the given keys (all when None), in first-use order."""
        chosen = self.values.values() if keys is None else [self.values[k] for k in keys if k in self.values]
        return list(dict.fromkeys(n.source for n in chosen))


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------


def fmt_count(x: float) -> str:
    """342755 -> '342{,}755' (comma thousands separator, TeX-safe in text and maths)."""
    return f"{int(round(float(x))):,}".replace(",", "{,}")


def fmt_share(x: float, digits: int = 1) -> str:
    """0.02983 -> '3.0\\%'; exactly 0 or 1 -> '0\\%' / '100\\%' (single-class corpora)."""
    if float(x) in (0.0, 1.0):
        return f"{int(100 * float(x))}\\%"
    return f"{100.0 * float(x):.{digits}f}\\%"


def fmt_metric(x: float, digits: int = 3) -> str:
    return f"{float(x):.{digits}f}"


def fmt_delta(x: float, digits: int = 3) -> str:
    """Signed difference with a true minus sign: '+0.058', '$-$0.026'."""
    s = f"{float(x):+.{digits}f}"
    return s.replace("-", "\\textminus{}") if s.startswith("-") else s


def fmt_plain(x: float) -> str:
    """A config value without spurious decimals: 200 -> '200', 0.9 -> '0.9', 4e-4 -> '4\\times10^{-4}'."""
    x = float(x)
    if x == int(x) and abs(x) < 1e6:
        return fmt_count(x) if abs(x) >= 10000 else str(int(x))
    if abs(x) < 1e-2:
        exp = int(math.floor(math.log10(abs(x))))
        mant = x / 10 ** exp
        mant_s = f"{mant:.3g}"
        return f"${mant_s}{{\\times}}10^{{{exp}}}$" if mant_s != "1" else f"$10^{{{exp}}}$"
    return f"{x:g}"


# --------------------------------------------------------------------------
# Registration (S9.diagrams corpus counts)
# --------------------------------------------------------------------------


def _mimic_pretraining_rows():
    """The MIMIC-IV-ECG rows the stage-1 encoder trained on, planned by the runner's own function."""
    import numpy as np
    import pandas as pd

    from src.objectives import pretrain as P
    from src.objectives import pretrain_full as F
    from src.objectives.data import cache_status

    cfg = P.load_config(REPO_ROOT / MIMIC_CONFIG)
    _, _, usable = cache_status(REPO_ROOT / cfg.cache_path)
    meta = pd.read_parquet(REPO_ROOT / cfg.metadata_path, columns=[cfg.val_group_column])
    groups = meta[cfg.val_group_column].to_numpy()
    rows = F.plan_external_rows(cfg, usable, groups)
    train = np.asarray(rows["train"])
    return train, groups[train]


def register(*, dry_run: bool = False, registry_path: Optional[Path] = None, out_json: Path = OUT_JSON,
             with_mimic: bool = True):
    """Compute and register the corpus counts and shares the diagrams print (task S9.diagrams)."""
    import numpy as np
    import pandas as pd

    from scripts.experiments.register_analysis import Analysis

    cols = ["record", "source", "patient_key", "fs", "label_any_positive", "RBBB", "near_normal_six",
            "outer_fold", "inner_fold"]
    meta = pd.read_parquet(REPO_ROOT / METADATA, columns=cols)
    if meta["label_any_positive"].isna().any():
        raise ValueError("label_any_positive has missing values; the counts below assume none")
    params = {"metadata": METADATA, "label_policy": "any_positive", "mimic_config": MIMIC_CONFIG if with_mimic
              else None, "selection_inner_fold": SELECTION_INNER_FOLD, "version": 1}
    an = Analysis(STREAM, ANALYSIS, script=__file__, params=params, registry_path=registry_path, dry_run=dry_run)

    pos = meta["label_any_positive"] == 1
    for source, tag in SOURCES:
        d = meta[meta["source"] == source]
        p = pos[d.index]
        an.describe(f"n_records_{tag}", "count", d["record"])
        an.describe(f"n_patients_{tag}", "count", pd.unique(d["patient_key"]),
                    notes="distinct patient_key")
        an.describe(f"n_pos_{tag}", "count", p, notes="any-positive label (D-025)")
        an.describe(f"share_pos_{tag}", "share", p, groups=d["patient_key"], notes="any-positive label (D-025)")
        an.describe(f"fs_median_{tag}", "median", d["fs"].astype(float), notes="sampling rate (Hz) in the header")
    an.describe("n_records_all", "count", meta["record"])
    an.describe("n_patients_all", "count", pd.unique(meta["patient_key"]), notes="distinct patient_key")
    an.describe("n_pos_all", "count", pos, notes="any-positive label (D-025)")

    # Conduction phenotype of CODE-15% records by label (the six text-mined labels; SaMi-Trop has none).
    code = meta[meta["source"] == "CODE-15%"]
    for lab, name in ((1, "pos"), (0, "neg")):
        d = code[code["label_any_positive"] == lab]
        an.describe(f"share_rbbb_code_{name}", "share", d["RBBB"] == 1, groups=d["patient_key"],
                    notes="RBBB among CODE-15% records of this any-positive label")
        an.describe(f"share_nearnormal_code_{name}", "share", d["near_normal_six"] == 1, groups=d["patient_key"],
                    notes="none of the six conduction labels (near_normal_six) among CODE-15% records of this label")

    # Frozen split (configs/splits/frozen_splits.json, joined into metadata.parquet).
    outer, inner = meta["outer_fold"].to_numpy(), meta["inner_fold"].to_numpy()
    for k in range(N_OUTER):
        rep = outer == k
        an.describe(f"n_records_outer_fold_{k}", "count", meta.loc[rep, "record"])
        an.describe(f"n_patients_outer_fold_{k}", "count", pd.unique(meta.loc[rep, "patient_key"]),
                    notes="distinct patient_key")
        sel = (outer != k) & (outer >= 0) & (inner == SELECTION_INNER_FOLD)
        pre = (outer != k) & (outer >= 0) & (inner != SELECTION_INNER_FOLD)
        an.describe(f"n_records_selection_f{k}", "count", meta.loc[sel, "record"],
                    notes=f"inner fold {SELECTION_INNER_FOLD} of outer fold {k}'s pool (S4C selection set)")
        an.describe(f"n_records_pretrain_f{k}", "count", meta.loc[pre, "record"],
                    notes=f"outer fold {k}'s pool minus inner fold {SELECTION_INNER_FOLD} (fold-k encoder pretraining)")

    if with_mimic:
        train, subjects = _mimic_pretraining_rows()
        an.describe("n_records_mimic_pretrain", "count", train,
                    notes=f"MIMIC-IV-ECG rows of the stage-1 encoder: usable cache rows minus the held-out 1% of "
                          f"subjects ({MIMIC_CONFIG}, src.objectives.pretrain_full.plan_external_rows)")
        an.describe("n_subjects_mimic_pretrain", "count", np.unique(subjects), notes="distinct subject_id")
    an.write_json(out_json)
    an.report()
    return an


# --------------------------------------------------------------------------
# Collection (build time; read-only)
# --------------------------------------------------------------------------

#: S9.diagrams statistic -> (macro key, formatter).
_REGISTERED: list[tuple[str, str, str, Callable[[float], str]]] = []
for _src, _tag in SOURCES:
    _REGISTERED += [
        (f"n_records_{_tag}", "count", f"nrec-{_tag}", fmt_count),
        (f"n_patients_{_tag}", "count", f"npat-{_tag}", fmt_count),
        (f"n_pos_{_tag}", "count", f"npos-{_tag}", fmt_count),
        (f"share_pos_{_tag}", "share", f"prev-{_tag}", lambda v: fmt_share(v, 1)),
        (f"share_pos_{_tag}", "share", f"prevx-{_tag}", lambda v: f"{float(v):.4f}"),  # bar length (0-1)
        (f"fs_median_{_tag}", "median", f"fs-{_tag}", lambda v: str(int(round(v)))),
    ]
_REGISTERED += [
    ("n_records_all", "count", "nrec-all", fmt_count),
    ("n_patients_all", "count", "npat-all", fmt_count),
    ("n_pos_all", "count", "npos-all", fmt_count),
    ("share_rbbb_code_pos", "share", "rbbbx-code-pos", lambda v: f"{float(v):.4f}"),  # bar lengths (0-1)
    ("share_rbbb_code_neg", "share", "rbbbx-code-neg", lambda v: f"{float(v):.4f}"),
    ("share_nearnormal_code_pos", "share", "nnx-code-pos", lambda v: f"{float(v):.4f}"),
    ("share_nearnormal_code_neg", "share", "nnx-code-neg", lambda v: f"{float(v):.4f}"),
    ("share_rbbb_code_pos", "share", "rbbb-code-pos", lambda v: fmt_share(v, 1)),
    ("share_rbbb_code_neg", "share", "rbbb-code-neg", lambda v: fmt_share(v, 1)),
    ("share_nearnormal_code_pos", "share", "nn-code-pos", lambda v: fmt_share(v, 1)),
    ("share_nearnormal_code_neg", "share", "nn-code-neg", lambda v: fmt_share(v, 1)),
    ("n_records_mimic_pretrain", "count", "nrec-mimic", fmt_count),
    ("n_subjects_mimic_pretrain", "count", "nsub-mimic", fmt_count),
]
for _k in range(N_OUTER):
    _REGISTERED += [
        (f"n_records_outer_fold_{_k}", "count", f"nrec-outer{_k}", fmt_count),
        (f"n_patients_outer_fold_{_k}", "count", f"npat-outer{_k}", fmt_count),
        (f"n_records_selection_f{_k}", "count", f"nrec-sel{_k}", fmt_count),
        (f"n_records_pretrain_f{_k}", "count", f"nrec-pre{_k}", fmt_count),
    ]


def _registry_rows(registry_path: Optional[Path]) -> list[dict[str, Any]]:
    """Every registry row, read once per build (the file is ~190k rows; each read validates them all)."""
    from src.eval import registry as R

    return list(R.read(registry_path))


def _analysis_lookup(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """``(eval_set, metric) -> row`` for this stream's corpus rows, with the semantics of
    ``register_analysis.lookup`` (model ``dataset``, split ``all``, newest config_sha, newest row)."""
    from scripts.experiments.register_analysis import RUN_ID_PREFIX, _newest, _newest_config
    from src.eval import registry as R

    prefix = f"S9.{STREAM}:"
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        if (str(r["run_id"]).startswith(RUN_ID_PREFIX) and R.is_analysis(r) and str(r["eval_set"]).startswith(prefix)
                and r["model"] == "dataset" and r["split"] == "all"):
            groups.setdefault((r["run_id"], r["eval_set"], r["metric"]), []).append(r)
    by_stat: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for (_, es, metric), g in groups.items():
        by_stat.setdefault((es, metric), []).extend(_newest_config(g))
    return {k: _newest(v) for k, v in by_stat.items()}


def _collect_registered(nums: Numbers, rows: list[dict[str, Any]]) -> None:
    from scripts.experiments.register_analysis import eval_set_for

    table = _analysis_lookup(rows)
    for stat, metric, key, f in _REGISTERED:
        es = eval_set_for(STREAM, stat)
        row = table.get((es, metric))
        src = f"registry {es} / {metric} (results/analysis/diagrams/cohort_map.json)"
        nums.add(key, None if row is None or row.get("value") is None else f(row["value"]), "registry", src)


def _collect_leaderboard(nums: Numbers, all_rows: list[dict[str, Any]]) -> None:
    rows = [r for r in all_rows if str(r["run_id"]) in (ENTRY_2813, ENTRY_WINNER) and r["split"] == "external_test"]
    for run_id, who in ((ENTRY_2813, "e2813"), (ENTRY_WINNER, "win")):
        for es, tag in TEST_COHORT_ROWS + (("ranked_test_score", "ranked"),):
            for metric, mtag in (("auroc", "auc"), ("tpr_at_5", "cs")):
                if es == "ranked_test_score" and metric == "auroc":
                    continue
                hit = [r for r in rows if r["run_id"] == run_id and r["eval_set"] == es and r["metric"] == metric]
                hit.sort(key=lambda r: str(r["timestamp"]))
                src = f"registry {run_id} / split external_test / {es} / {metric} (published, D-044/D-045)"
                nums.add(f"{who}-{tag}-{mtag}", fmt_metric(hit[-1]["value"]) if hit else None, "registry", src)


def pooled_mean(rows: Iterable[dict[str, Any]], eval_set: str, metric: str,
                run_pattern: re.Pattern = E1_OUTER_RUNS, *, expect: int = 15) -> Optional[float]:
    """Mean over a model's reporting rows (newest row per run), or None unless exactly ``expect`` runs.

    The paper's cell convention: one row per (fold, head seed), non-provisional,
    split exactly ``outer_fold_<k>`` (04 section 2.5).
    """
    newest: dict[str, dict[str, Any]] = {}
    for r in rows:
        if (r["eval_set"] != eval_set or r["metric"] != metric or not run_pattern.match(str(r["run_id"]))
                or not REPORTING_SPLIT.fullmatch(str(r["split"])) or r.get("provisional")):
            continue
        prev = newest.get(r["run_id"])
        if prev is None or str(r["timestamp"]) >= str(prev["timestamp"]):
            newest[r["run_id"]] = r
    if len(newest) != expect:
        return None
    return statistics.fmean(float(r["value"]) for r in newest.values())


def _collect_pooled(nums: Numbers, rows: list[dict[str, Any]]) -> None:
    for es, key in (("L2_P2_near_normal", "e1-l2-nn"), ("L2_P2_abnormal", "e1-l2-abn")):
        v = pooled_mean(rows, es, "tpr_at_5")
        src = (f"registry {es} / tpr_at_5, fold-specific E1 encoders with frozen anchor heads "
               f"(own_outer_own_mc_mse_per_lead_b1_f<k>_s0_f<k>_s<seed>), mean of 5 reporting folds x 3 head "
               f"seeds; not the registered model's encoder (E1-final), which saw every fold")
        nums.add(key, None if v is None else fmt_metric(v), "registry", src)


def _collect_published(nums: Numbers) -> None:
    for key, (text, cite) in PUBLISHED.items():
        nums.add(key, text, "published", CITATIONS[cite])


def _yaml(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _literal_assignments(path: Path, names: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Module-level ``NAME = {...}`` dicts of ``path``, literal values only (no import, no torch)."""
    wanted, out = set(names), {}
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in wanted and isinstance(node.value, ast.Dict):
            d = {}
            for k, v in zip(node.value.keys, node.value.values):
                try:
                    d[ast.literal_eval(k)] = ast.literal_eval(v)
                except ValueError:
                    continue
            out[node.targets[0].id] = d
    return out


def _collect_config(nums: Numbers) -> None:
    m = _yaml(REPO_ROOT / "configs/own_encoder/m_mse.yaml")
    fin = _yaml(REPO_ROOT / "configs/own_encoder/final_mc_mse.yaml")
    head = _yaml(REPO_ROOT / "configs/anchor_rebaseline.yaml")["head"]
    jm = _literal_assignments(REPO_ROOT / "src/container/journal_model.py", ("ANCHOR_ENCODER_ARCH", "ANCHOR_PREPROC"))
    arch, pre = jm["ANCHOR_ENCODER_ARCH"], jm["ANCHOR_PREPROC"]
    src_m, src_f = "config configs/own_encoder/m_mse.yaml", "config configs/own_encoder/final_mc_mse.yaml"
    src_h, src_a = "config configs/anchor_rebaseline.yaml (head)", "src/container/journal_model.py ANCHOR_ENCODER_ARCH"
    src_p = "src/container/journal_model.py ANCHOR_PREPROC"
    add = nums.add
    add("cfg-m-epochs", fmt_plain(m["epochs"]), "config", src_m)
    add("cfg-m-warmup", fmt_plain(m["warmup_epochs"]), "config", src_m)
    add("cfg-m-val", fmt_share(m["val_fraction"], 0), "config", src_m)
    add("cfg-f-epochs", fmt_plain(fin["epochs"]), "config", src_f)
    add("cfg-f-warmup", fmt_plain(fin["warmup_epochs"]), "config", src_f)
    add("cfg-f-beta", fmt_plain(fin["beta"]), "config", src_f)
    for cfg, tag, src in ((m, "m", src_m), (fin, "f", src_f)):
        add(f"cfg-{tag}-mask", fmt_plain(cfg["mask_ratio"]), "config", src)
        add(f"cfg-{tag}-batch", fmt_count(cfg["batch_size"]), "config", src)
        add(f"cfg-{tag}-lr", fmt_plain(cfg["base_lr"] * cfg["batch_size"] / 256.0), "config",
            src + " (peak lr = base_lr x global batch / 256)")
        add(f"cfg-{tag}-wd", fmt_plain(cfg["weight_decay"]), "config", src)
    add("cfg-mask-pct", f"{int(round(100 * fin['mask_ratio']))}\\%", "config", src_f)
    n_patch = arch["seq_len"] // arch["patch_size"]
    keep = int(n_patch * (1 - fin["mask_ratio"]))
    add("arch-seq", fmt_count(arch["seq_len"]), "config", src_a)
    add("arch-patch", fmt_plain(arch["patch_size"]), "config", src_a)
    add("arch-npatch", fmt_plain(n_patch), "config", src_a + " (seq_len / patch_size)")
    add("arch-ntok", fmt_plain(n_patch + 2), "config", src_a + " (patches + 2 SEP tokens)")
    add("arch-keep", fmt_plain(keep), "config", src_a + " and mask_ratio (int(patches x (1 - mask)), st_mem.py)")
    add("arch-dim", fmt_plain(arch["embed_dim"]), "config", src_a)
    add("arch-depth", fmt_plain(arch["depth"]), "config", src_a)
    add("arch-heads", fmt_plain(arch["num_heads"]), "config", src_a)
    add("arch-dec-depth", fmt_plain(arch["decoder_depth"]), "config", src_a)
    add("arch-hidden", fmt_plain(arch["embed_dim"] // 2), "config",
        "src/models/heads.py EnsembleHead: Linear(768, 384) per lead (03 section 5.1)")
    add("pre-sr", fmt_plain(pre["target_sr"]), "config", src_p)
    add("pre-len", fmt_count(pre["standard_len"]), "config", src_p)
    add("pre-sec", fmt_plain(pre["standard_len"] / pre["target_sr"]), "config", src_p + " (standard_len / target_sr)")
    pins = json.loads((REPO_ROOT / "configs/registered_model_pins_v2c.json").read_text(encoding="utf-8"))
    add("pins-n", str(len(pins["files"])), "config", "configs/registered_model_pins_v2c.json (pinned files)")
    add("head-epochs", fmt_plain(head["epochs"]), "config", src_h)
    add("head-dropout", fmt_plain(head["dropout"]), "config", src_h)


# ---- S4C read-outs ----------------------------------------------------------

#: Guard names in the read-outs -> short labels printed in the diagram.
GUARD_LABELS = {
    "L2_code_hard:tpr_at_5": "REDS-II an.", "L2_sami_hard:tpr_at_5": "SaMi-Trop\\,3 an.",
    "L2_P2n_code_near_normal:tpr_at_5": "ELSA an.", "L2_P2_near_normal:tpr_at_5": "near-normal",
    "outer_fold_all:auroc": "AUROC", "T3_test_composite:tpr_at_5": "T3",
    "L2m_reds:tpr_at_5": "REDS-II an.", "L2m_sami:tpr_at_5": "SaMi-Trop\\,3 an.", "L2m_elsa:tpr_at_5": "ELSA an.",
}
#: Wave A/B guard floors (S4C_IMPROVE.md A2 item 3): AUROC -0.005, every other guard -0.01.
GUARD_FLOOR = {"outer_fold_all:auroc": -0.005}
GUARD_FLOOR_DEFAULT = -0.01


def _failing_guards_ab(guards: dict[str, Any]) -> list[str]:
    out = []
    for name, g in guards.items():
        if float(g["mean"]) < GUARD_FLOOR.get(name, GUARD_FLOOR_DEFAULT) - 1e-12:
            out.append(GUARD_LABELS.get(name, name))
    return out


def _failing_guards_cd(cand: dict[str, Any]) -> list[str]:
    return [GUARD_LABELS.get(n, n) for n, ok in (cand.get("guard_ok") or {}).items() if not ok]


def _uniq(xs: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(xs))


def guard_text(failing: list[str], n_guards: int) -> str:
    """Short outcome label for failed guards: one or two named, otherwise a count."""
    failing = _uniq(failing)
    if not failing:
        return "guards"
    if len(failing) == 1:
        return "guard: " + failing[0]
    return f"{len(failing)} of {n_guards} guards"


#: Candidate id in a read-out -> macro tag.
WAVE_IDS = {
    "A": ("H1 negcode", "H2 codeonly", "H3 leace", "E0 m", "E1 mc", "E2 cm_joint", "X1 cmens"),
    "B": ("X2 ens_all", "H4 tailneg", "H5 aug", "H6 attnpool", "E3 seed2", "E1r mc_replay25"),
    "C": ("W1 nlpw", "W2 ftw2_e1", "W4 agematch", "W3 soup", "E1 alone"),
    "D": ("D1 e1_e30",),
}


def candidate_tag(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.split()[0].lower())


def s4c_outcomes() -> dict[str, dict[str, Any]]:
    """Per wave and candidate: mean gain, folds positive/total and an outcome label, from the read-outs."""
    out: dict[str, dict[str, Any]] = {}
    a = json.loads(READOUTS["A"].read_text())
    b_all = json.loads(READOUTS["B"].read_text())
    c = json.loads(READOUTS["C"].read_text())
    d = json.loads(READOUTS["D"].read_text())

    def base(v):
        p = v["primary"]
        return dict(mean=float(p["mean"]), pos=int(p["n_positive_folds"]), n=int(p["n_folds"]))

    dec_a = a["selection"]["decision"]
    for name in WAVE_IDS["A"]:
        v = a["selection"]["variants"][name]
        r = base(v)
        if v.get("tier1"):
            r["outcome"], r["kind"] = "tier 1", "pass"
        elif v.get("vetoed"):
            r["outcome"], r["kind"] = "veto", "veto"
        elif not v["guards_ok"]:
            r["outcome"], r["kind"] = guard_text(_failing_guards_ab(v["guards"]), len(v["guards"])), "fail"
        else:
            r["outcome"], r["kind"] = "n.s. (Holm)", "fail"
        r["chosen"] = name == dec_a["chosen"]
        out.setdefault("A", {})[name] = r
    wb = b_all["wave_b"]
    for name in WAVE_IDS["B"]:
        v = wb["variants"][name]
        r = base(v)
        if v.get("tier1"):
            r["outcome"], r["kind"] = "tier 1", "pass"
        elif v.get("vetoed"):
            r["outcome"], r["kind"] = "RBBB veto", "veto"
        elif wb["decision"].get("chosen") == name and wb["decision"].get("tier") == 2:
            r["outcome"], r["kind"] = "tier 2", "tiertwo"
        elif not v["guards_ok"]:
            r["outcome"], r["kind"] = guard_text(_failing_guards_ab(v["guards"]), len(v["guards"])), "fail"
        else:
            r["outcome"], r["kind"] = "n.s. (Holm)", "fail"
        out.setdefault("B", {})[name] = r
    comb = b_all["selection"].get("combination") or {}
    out["A*"] = {"combination": dict(recipe=comb.get("recipe"), taken=bool(comb.get("taken")),
                                     mean=float(comb["primary"]["mean"]) if comb.get("primary") else None)}
    for track in ("track_a", "track_b"):
        for name, v in c[track]["candidates"].items():
            r = base(v)
            if track == "track_b":
                r["outcome"], r["kind"] = ("non-inferior", "pass") if v.get("noninferior") else ("not non-inferior", "fail")
            elif v.get("pass"):
                r["outcome"], r["kind"] = "pass", "pass"
            elif (v.get("rbbb_veto") or {}).get("vetoed"):
                r["outcome"], r["kind"] = "RBBB veto", "veto"
            elif v.get("stability") is not None and not v["stability"].get("ok", True):
                r["outcome"], r["kind"] = "stability guard", "fail"
            elif not v.get("guards_ok", True):
                r["outcome"], r["kind"] = guard_text(_failing_guards_cd(v), len(v.get("guard_ok") or {})), "fail"
            else:
                r["outcome"], r["kind"] = "below +0.010", "fail"
            r["track"] = "B" if track == "track_b" else "A"
            out.setdefault("C", {})[name] = r
    for name, v in d["candidates"].items():
        r = base(v)
        r["outcome"], r["kind"] = ("pass", "pass") if v.get("pass") else ("no pass", "fail")
        out.setdefault("D", {})[name] = r
    return out


def _collect_readouts(nums: Numbers) -> None:
    try:
        oc = s4c_outcomes()
    except (OSError, KeyError, ValueError) as exc:  # a missing read-out leaves its keys blocked
        for wave, ids in WAVE_IDS.items():
            for name in ids:
                for part in ("d", "f"):
                    nums.add(f"w{wave.lower()}-{candidate_tag(name)}-{part}", None, "readout", f"read-out ({exc})")
        return
    for wave, ids in WAVE_IDS.items():
        src = (f"read-out {READOUTS[wave].relative_to(REPO_ROOT)} (wave {wave}: fold-clustered mean paired gains on "
               f"inner fold 3, folds with a positive gain, outcomes under the pre-declared rule, candidates read)")
        for name in ids:
            r = oc[wave][name]
            tag = f"w{wave.lower()}-{candidate_tag(name)}"
            nums.add(f"{tag}-d", fmt_delta(r["mean"]), "readout", src)
            nums.add(f"{tag}-f", f"{r['pos']}/{r['n']}", "readout", src)
            nums.add(f"{tag}-o", f"\\sbnout{r['kind']}{{{r['outcome']}}}", "readout", src)
    total = 0
    for wave, ids in WAVE_IDS.items():
        n = len(oc[wave])
        if set(oc[wave]) != set(ids):
            raise ValueError(f"wave {wave}: read-out candidates {sorted(oc[wave])} differ from {sorted(ids)}")
        total += n
        nums.add(f"w{wave.lower()}-n", str(n), "readout",
                 f"read-out {READOUTS[wave].relative_to(REPO_ROOT)} (wave {wave}: fold-clustered mean paired gains on "
                 f"inner fold 3, folds with a positive gain, outcomes under the pre-declared rule, candidates read)")
    nums.add("s4c-total", str(total), "readout", "read-outs of waves A-D (candidates read, summed)")
    comb = oc["A*"]["combination"]
    src_b = f"read-out {READOUTS['B'].relative_to(REPO_ROOT)} (wave-A combination step)"
    nums.add("wa-comb-d", None if comb["mean"] is None else fmt_delta(comb["mean"]), "readout", src_b)


CONFIRMATION = REPO_ROOT / "results/experiments/s4c_final_confirmation_e1.json"


def _collect_confirmation(nums: Numbers) -> None:
    """Reporting-fold confirmation of E1 alone (5 folds x 3 head seeds, fold-clustered t interval)."""
    src = f"read-out {CONFIRMATION.relative_to(REPO_ROOT)} (folds 0-4, paired by fold and head seed, t interval over folds)"
    try:
        d = json.loads(CONFIRMATION.read_text())["diffs"]["folds 0-4"]
    except (OSError, KeyError, ValueError):
        d = {}
    for comp, ctag in (("base arm C", "c"), ("good_disco", "gd")):
        for frame, ftag in (("T3_test_composite:tpr_at_5", "t3"), ("L2_hard:tpr_at_5", "hard")):
            r = (d.get(comp) or {}).get(frame)
            key = f"conf-{ctag}-{ftag}"
            nums.add(f"{key}-d", None if r is None else fmt_delta(r["mean"]), "readout", src)
            ci = None if r is None else f"[{fmt_delta(r['ci95'][0])}, {fmt_delta(r['ci95'][1])}]"
            nums.add(f"{key}-ci", ci, "readout", src)


def collect(registry_path: Optional[Path] = None) -> Numbers:
    """Every number the diagrams may print, with its source; unresolved keys in ``.missing``."""
    nums = Numbers()
    rows = _registry_rows(registry_path)
    _collect_registered(nums, rows)
    _collect_leaderboard(nums, rows)
    _collect_pooled(nums, rows)
    _collect_published(nums)
    _collect_config(nums)
    _collect_readouts(nums)
    _collect_confirmation(nums)
    _collect_noline(nums, rows)
    return nums


def _collect_noline(nums: Numbers, rows: list[dict[str, Any]]) -> None:
    """E1 minus arm C on the test-aligned composite with the 120 Hz sub-chain removed from both classes
    (post hoc; ``S9.shift:line.frame.T3_test_composite.noline``, paired and fold-clustered exactly as
    ``tables_s9.build_final`` does)."""
    src = "results/registry.jsonl S9.shift:line.frame.T3_test_composite.noline (fold-clustered, as tab_final)"
    try:
        from scripts.paper import tables_s9 as T9
        r = T9.line_clustered(T9.reg_of(rows), "T3_test_composite", "noline", "E1", "arm C")
    except Exception:  # noqa: BLE001 -- a missing input prints n.r., never a number from memory
        r = {}
    ok = bool(r.get("n_folds"))
    nums.add("noline-c-t3-d", fmt_delta(r["mean"]) if ok else None, "registry", src)
    nums.add("noline-c-t3-ci", f"[{fmt_delta(r['ci95'][0])}, {fmt_delta(r['ci95'][1])}]" if ok else None,
             "registry", src)


# --------------------------------------------------------------------------
# TeX output
# --------------------------------------------------------------------------


def numbers_tex(nums: Numbers) -> str:
    lines = ["% Generated by scripts/paper/figs/_diagram_numbers.py -- do not edit.",
             "% Each value's source is listed in the figure's caption file.", ""]
    for key in sorted(nums.values):
        n = nums.values[key]
        lines.append(f"\\expandafter\\def\\csname sbnn@{key}\\endcsname{{{n.text}}}% {n.kind}")
    if nums.missing:
        lines += ["", "% Not resolved (printed as n.r.):"] + [f"%   {k}: {v}" for k, v in sorted(nums.missing.items())]
    return "\n".join(lines) + "\n"


def write_numbers_tex(nums: Numbers, path: Path) -> Path:
    path = Path(path)
    path.write_text(numbers_tex(nums), encoding="utf-8")
    return path


#: TeX colour name -> figstyle entity (model key, cohort name) or ink constant.
def colour_table() -> dict[str, str]:
    from scripts.paper import figstyle as fs

    table = {
        "sbnInk": fs.INK, "sbnInkTwo": fs.INK_2, "sbnMuted": fs.MUTED, "sbnGrid": fs.GRID,
        "sbnRule": fs.BASELINE_RULE,
        "sbnEone": fs.MODEL_STYLES["e1"].colour, "sbnAnchor": fs.MODEL_STYLES["anchor"].colour,
        "sbnArmC": fs.MODEL_STYLES["arm_c"].colour, "sbnArmM": fs.MODEL_STYLES["arm_m"].colour,
        "sbnBaseline": fs.MODEL_STYLES["baseline"].colour, "sbnContext": fs.MODEL_STYLES["context"].colour,
        "sbnCODE": fs.COHORT_STYLES["CODE-15%"].colour, "sbnSaMi": fs.COHORT_STYLES["SaMi-Trop"].colour,
        "sbnPTB": fs.COHORT_STYLES["PTB-XL"].colour, "sbnMIMIC": fs.COHORT_STYLES["MIMIC-IV-ECG"].colour,
        "sbnREDS": fs.COHORT_STYLES["REDS-II"].colour, "sbnSaMiThree": fs.COHORT_STYLES["SaMi-Trop 3"].colour,
        "sbnELSA": fs.COHORT_STYLES["ELSA-Brasil"].colour,
        "sbnPos": fs.CLASS_COLOURS["positive"], "sbnNeg": fs.CLASS_COLOURS["negative"],
    }
    return table


def colours_tex() -> str:
    lines = ["% Generated from scripts/paper/figstyle.py by scripts/paper/figs/_diagram_numbers.py -- do not edit."]
    for name, hexcol in colour_table().items():
        lines.append(f"\\definecolor{{{name}}}{{HTML}}{{{hexcol.lstrip('#').upper()}}}")
    return "\n".join(lines) + "\n"


def write_colours_tex(path: Path) -> Path:
    path = Path(path)
    path.write_text(colours_tex(), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="compute and register the S9.diagrams corpus counts")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--no-mimic", action="store_true", help="skip the MIMIC-IV-ECG counts (slow cache scan)")
    sub.add_parser("show", help="print every resolved number with its source")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "register":
        register(dry_run=args.dry_run, with_mimic=not args.no_mimic)
        return 0
    nums = collect()
    for key in sorted(nums.values):
        n = nums.values[key]
        print(f"{key:28s} {n.text:24s} [{n.kind}] {n.source}")
    for key, why in sorted(nums.missing.items()):
        print(f"{key:28s} {'n.r.':24s} [missing] {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
