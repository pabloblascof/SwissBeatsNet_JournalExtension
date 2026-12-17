"""S9.biases -- label sources, label policies, confounding and model-side bias (CPU only).

Stages (each one S9 analysis, ``run_id = analysis_biases_<stage>``)::

    labels         label provenance, the CODE-15% conflicts, their time order, the phenotype of each
                   exam category, within-patient contrasts, identical tracings          (model "dataset")
    policies       the five label policies: counts, transitions, disagreement, positive-class phenotype
                                                                                          (model "dataset")
    confounding    prevalence by source / rate / format / age / sex / follow-up intensity / HDF5 part;
                   demographics and phenotype by class; single-variable scorers (age, sex, format)
                                                                                          (model "dataset")
    models         the registered recipe (E1), the anchor and arm C on CODE-15% / SaMi-Trop subgroups,
                   format-matched; age-residualised scores; composition of the top-ranked negatives
                                                   (model rows, pooled over outer folds, 3 head seeds)
    policy_models  the anchor recipe trained under each policy, evaluated on one common label set
                   (non-conflicting patients) and on the conflicting patients' exams
                                                   (model rows per outer fold and head seed)
    format_labels  whether the CODE-15% self-report depends on the record format within the same patient
                   (the record-length shortcut as a labelling artefact)              (model "dataset")

::

    python -m scripts.experiments.label_bias                         # every stage, registers rows
    python -m scripts.experiments.label_bias --stages labels,policies --dry-run
    python -m scripts.experiments.label_bias --stages policy_models --jobs 12

Every value is computed by :mod:`src.eval.metrics` (``count``, ``share``,
``mean``, ``sd``, ``auroc``, ``challenge_score_fast``) and registered through
:mod:`scripts.experiments.register_analysis` (task ``S9.biases``). Intervals:
1000x percentile bootstrap over patients (``groups=patient_key``) unless a
row's notes say otherwise; counts are exact. Statistics files:
``results/experiments/s9_biases/<stage>.json`` (``Analysis.write_json``),
readable tables ``results/experiments/s9_biases/<stage>_tables.md``; per-record
percentile frames (large) under
``data/derived/swissbeatsnet_250hz/analysis/label_bias/``.

Definitions (``src/compass/label_bias.py``): exam categories, the
format-matched negative-referenced percentile ``u`` (mean over positives =
AUROC against the fold's CODE-15% never-positive negatives of the same
duration class), ``u > 0.95`` = sensitivity at 95% format-matched
specificity.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/sbn_mpl_{getpass.getuser()}")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.register_analysis import Analysis  # noqa: E402
from src.compass import label_bias as LB  # noqa: E402
from src.eval import metrics as M  # noqa: E402

STREAM = "biases"
META = REPO_ROOT / "data" / "cache" / "metadata.parquet"
SOURCE_DIR = Path("data/raw")
RUNS = REPO_ROOT / "results" / "runs"
OUT_DIR = REPO_ROOT / "results" / "experiments" / "s9_biases"
BIG_DIR = Path("data/derived/swissbeatsnet_250hz/analysis/label_bias")
STAGES = ("labels", "policies", "confounding", "models", "policy_models", "format_labels")
#: Inherited by forked worker processes (set before a pool starts; never pickled per task).
_G: dict[str, Any] = {}
FOLDS = (0, 1, 2, 3, 4)
SEEDS = (0, 1, 2)
SPEC = 0.95
POOLED_SPLIT = "outer_pooled"

#: The three model families scored in the ``models`` stage. ``model`` is the registry id of the
#: pooled rows; fold k of family ``e1`` is scored by its fold encoder ``own_mc_mse_per_lead_b1_f<k>_s0``
#: (fold 0's is the D-064 pilot), the anchor by ``good_disco`` with fold-k heads.
MODELS: dict[str, dict[str, Any]] = {
    "e1": dict(model="own_mc_mse_per_lead_b1_f0to4_s0", label="E1 (registered recipe, model_v2c)",
               run="own_outer_own_mc_mse_per_lead_b1_f{k}_s0_f{k}_s{h}"),
    "anchor": dict(model="anchor_good_disco", label="anchor (good_disco, CinC 2813)",
                   run="anchor_rebaseline_f{k}_s{h}"),
    "arm_c": dict(model="own_cpilot_mse_per_lead_b1_f0to4_s0", label="arm C (in-domain pretraining only)",
                  run="own_outer_own_cpilot_mse_per_lead_b1_f{k}_s0_f{k}_s{h}"),
}


def policy_run(policy: str, k: int, h: int) -> str:
    """The S6.2 run of the anchor recipe trained under ``policy`` (any_positive = the re-baselined anchor)."""
    if policy == "any_positive":
        return f"anchor_rebaseline_f{k}_s{h}"
    return f"anchor_rebaseline_policy_{policy}_f{k}_s{h}"


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def load_meta() -> pd.DataFrame:
    return prepare_meta(pd.read_parquet(META))


def prepare_meta(meta: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns every stage uses (category, majority, duration class, format, clean age, ...)."""
    if not isinstance(meta.index, pd.RangeIndex) or meta.index.start != 0:
        meta = meta.reset_index(drop=True)
    meta["category"] = LB.exam_category(meta).to_numpy()
    meta["majority"] = LB.majority_class(meta).to_numpy()
    meta["dur_class"] = LB.duration_class(meta["duration_s"])
    meta["format"] = LB.record_format(meta)
    meta["age_clean"] = LB.clean_age(meta)
    meta["male"] = (meta["sex"] == "Male").astype(float).where(meta["sex"].isin(["Male", "Female"]))
    meta["any_six"] = (meta["n_abnormal"] >= 1).astype(float).where(meta["n_abnormal"].notna())
    meta["label"] = meta["label_any_positive"]
    return meta


def read_preds(run: str, name: str = "outer_fold_all") -> pd.DataFrame:
    path = RUNS / run / f"preds_{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path, columns=["record", "label", "score"])


def _tok(v: str) -> str:
    return str(v).replace(":", "-").replace(" ", "_").replace("%", "").replace(">=", "ge").replace("<", "lt") \
        .replace(">", "gt")


def _bool(x) -> pd.Series:
    return pd.Series(np.asarray(x, dtype=bool))


class Tables:
    """Readable markdown tables written next to the statistics file (for the note and the reviewer)."""

    def __init__(self, title: str) -> None:
        self.parts = [f"# {title}", "",
                      f"Generated by `scripts/experiments/label_bias.py` on {time.strftime('%Y-%m-%d')}. "
                      "Every number here is also a registry row (see the stage JSON) unless a table says "
                      "*exploratory, not registered*.", ""]

    def add(self, heading: str, df: pd.DataFrame, note: Optional[str] = None) -> None:
        self.parts += [f"## {heading}", ""]
        if note:
            self.parts += [note, ""]
        self.parts += [_markdown(df), ""]

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts) + "\n", encoding="utf-8")
        return path


def _markdown(df: pd.DataFrame) -> str:
    """A GitHub markdown table (no tabulate dependency)."""
    def cell(v) -> str:
        if isinstance(v, float):
            return "" if not np.isfinite(v) else f"{v:.4g}"
        return str(v).replace("|", "\\|")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _fmt_rec(r: dict) -> str:
    v = r.get("value")
    lo, hi = r.get("ci_low"), r.get("ci_high")
    if v is None:
        return "n/a"
    if isinstance(v, float) and not float(v).is_integer() or lo is not None:
        s = f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}"
        if lo is not None and hi is not None:
            s += f" [{lo:.4f}, {hi:.4f}]" if abs(v) < 10 else f" [{lo:.2f}, {hi:.2f}]"
        return s
    return f"{int(v):,}"


def records_table(an: Analysis, prefix: str = "") -> pd.DataFrame:
    rows = [dict(key=r["key"], metric=r["metric"], model=r["model"], split=r["split"], seed=r["seed"],
                 value=_fmt_rec(r), n_pos=r.get("n_pos"), n_total=r.get("n_total"), status=r.get("status"))
            for r in an.records if r["key"].startswith(prefix)]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Stage: labels
# --------------------------------------------------------------------------


def describe_informative_contrast(an: Analysis, meta: pd.DataFrame, name: str, col: str) -> None:
    """Register the within-patient contrast of ``col`` on the conflicting patients whose exams differ in ``col``.

    Two rows: ``within_patient_<name>_pos_minus_neg_informative`` (mean, 1000x bootstrap over patients; one
    value per patient) and ``within_patient_<name>_n_patients_informative`` (count).
    """
    di = LB.within_patient_contrast_informative(meta, col)
    an.describe(f"within_patient_{name}_n_patients_informative", "count", pd.Series(di.index),
                notes=f"conflicting CODE-15% patients whose exams take more than one value of {col}")
    an.describe(f"within_patient_{name}_pos_minus_neg_informative", "mean", di,
                notes=f"per conflicting patient whose exams differ in {col}: mean {col} over its positive exams "
                      "minus over its negative exams; mean over these patients (the others contribute exactly 0 "
                      "to within_patient_" + name + "_pos_minus_neg); one value per patient, so the bootstrap "
                      "over entries is a bootstrap over patients")


def stage_labels(meta: pd.DataFrame, an: Analysis, tables: Tables, exploratory: dict) -> None:
    code = meta[meta["source"] == LB.CODE_SOURCE]
    pt = LB.patient_table(meta)

    # Records, patients and label provenance per source
    for src in LB.SOURCES:
        df = meta[meta["source"] == src]
        t = LB.SOURCE_TOKENS[src]
        an.describe(f"n_records_{t}", "count", df["record"],
                    notes=f"Chagas label by {LB.CHAGAS_LABEL_PROVENANCE[src]} (Challenge Data Access page)")
        an.describe(f"n_patients_{t}", "count", pd.Series(df["patient_key"].unique()))
        an.describe(f"n_records_label_pos_{t}", "count", df["chagas_raw"] == 1,
                    notes="self-reported/serology/assumed label as distributed (chagas_raw), per record")
    prov = meta["label_provenance"].fillna("none")
    for value in sorted(prov.unique()):
        an.describe(f"n_records_phenotype_label_provenance_{_tok(value)}", "count", prov == value,
                    notes="label_provenance of the six conduction labels / normal_ecg (metadata.py)")

    # The CODE-15% conflicts
    an.describe("code15_n_patients_ever_positive", "count", pt["n_pos"] > 0)
    an.describe("code15_n_patients_conflicting", "count", pt["conflicting"])
    an.describe("code15_n_patients_conflicting_tie", "count", pt["tie"],
                notes="conflicting patients with exactly half of their exams self-reported positive")
    for maj in ("majority_pos", "majority_neg"):
        an.describe(f"code15_n_patients_conflicting_{maj}", "count", pt["majority"] == maj)
    an.describe("code15_n_records_conflicting_patients", "count", code["category"].str.startswith("conflict"))
    for cat in ("consistent_pos", "conflict_pos", "conflict_neg", "consistent_neg"):
        an.describe(f"code15_n_records_{cat}", "count", code["category"] == cat)
    an.describe("code15_share_patients_conflicting", "share", pt["conflicting"],
                notes="one row per CODE-15% patient; bootstrap over patients")
    ever = pt[pt["n_pos"] > 0]
    an.describe("code15_share_everpos_patients_conflicting", "share", ever["conflicting"],
                notes="among patients with >= 1 self-reported positive exam")
    an.describe("code15_share_conflicting_patients_tie", "share", pt.loc[pt["conflicting"], "tie"])
    selfpos = code[code["chagas_raw"] == 1]
    an.describe("code15_share_selfreported_pos_exams_from_conflicting", "share",
                selfpos["category"] == "conflict_pos", groups=selfpos["patient_key"],
                notes="share of self-reported positive exams that belong to a conflicting patient")
    everrec = code[code["patient_key"].isin(ever.index)]
    an.describe("code15_share_everpos_exams_selfreported", "share", everrec["chagas_raw"] == 1,
                groups=everrec["patient_key"],
                notes="exams of ever-positive patients carrying a self-reported positive label "
                      "(1 - share = the 'hidden' positives under any_positive)")
    for name, mask in (("consistent_pos", (pt["n_pos"] == pt["n_exams"])), ("conflicting", pt["conflicting"]),
                       ("consistent_neg", pt["n_pos"] == 0)):
        an.describe(f"code15_exams_per_patient_mean_{name}", "mean", pt.loc[mask, "n_exams"],
                    notes="one row per patient; bootstrap over patients")
        an.describe(f"code15_share_patients_multi_exam_{name}", "share", pt.loc[mask, "n_exams"] >= 2)

    # Time order of the conflicts (age at exam is the only order available)
    order = LB.conflict_order(meta)
    for pat in LB.ORDER_PATTERNS:
        an.describe(f"conflict_order_n_{pat}", "count", order["pattern"] == pat,
                    notes="conflicting CODE-15% patients ordered by integer age at exam (label_bias.conflict_order)")
    ordered = order[order["pattern"] != "same_age"]
    an.describe("conflict_order_share_both_directions", "share", ordered["pattern"] == "both_directions",
                notes="among conflicting patients with >= 1 age-ordered (positive, negative) pair; a label that "
                      "changes in both directions over age")
    mono = order[order["pattern"].isin(["neg_to_pos", "pos_to_neg"])]
    an.describe("conflict_order_share_pos_to_neg_among_monotone", "share", mono["pattern"] == "pos_to_neg",
                notes="among patients whose ordered pairs all point one way; 0.5 = symmetric")
    tables.add("Time order of the conflicts (conflicting CODE-15% patients, by age at exam)",
               order["pattern"].value_counts().rename_axis("pattern").reset_index())

    # Why age is the only order: timey on one exam per patient; exam_id weakly chronological
    try:
        ex = pd.read_csv(SOURCE_DIR / "exams.csv", usecols=["exam_id", "timey", "trace_file"])
        c2 = code[["exam_id", "patient_key", "age"]].merge(ex, on="exam_id", how="left")
        n_ex = c2.groupby("patient_key").size()
        multi = c2[c2["patient_key"].map(n_ex) > 1]
        k = multi.groupby("patient_key")["timey"].apply(lambda s: int(s.notna().sum()))
        an.describe("code15_n_patients_multi_exam", "count", pd.Series(k.index))
        an.describe("code15_n_patients_multi_exam_timey_on_one_exam", "count", k == 1,
                    notes="exams.csv timey (follow-up time) is present on exactly one exam of the patient")
        conc = disc = 0
        for _, df in multi.sort_values("patient_key").groupby("patient_key"):
            a = df["age"].to_numpy(float)
            e = df["exam_id"].to_numpy(float)
            i, j = np.triu_indices(len(a), 1)
            keep = a[i] != a[j]
            s = np.sign(a[j] - a[i])[keep] * np.sign(e[j] - e[i])[keep]
            conc += int((s > 0).sum())
            disc += int((s < 0).sum())
        exploratory["exam_id_age_concordance"] = dict(
            concordant_pairs=conc, discordant_pairs=disc, share=conc / max(conc + disc, 1),
            note="within-patient pairs of CODE-15% exams with different ages; exam_id increases with age in "
                 "this share of pairs (exploratory, not registered): exam_id is not a reliable time order")
    except FileNotFoundError:
        exploratory["exam_id_age_concordance"] = "exams.csv not found"

    # Phenotype of each exam category (S0.2 section 3, now split by the exam's own label)
    pheno = [("RBBB", "share", "RBBB"), ("any_six", "share", "any_six"), ("normal_ecg", "share", "normal_ecg"),
             ("age", "mean", "age_clean"), ("male", "share", "male")]
    for cat in LB.EXAM_CATEGORIES:
        df = meta[meta["category"] == cat]
        for name, stat, col in pheno:
            v = df[col]
            if v.notna().sum() == 0:
                continue
            an.describe(f"pheno_{name}_{cat}", stat, v, groups=df["patient_key"],
                        notes=f"{col} among {cat} records; PTB-XL age code 300 set missing")
    pheno_tab = []
    for cat in LB.EXAM_CATEGORIES:
        row = {"category": cat}
        for r in an.records:
            if r["key"].startswith("pheno_") and r["key"].endswith(f"_{cat}"):
                row[r["key"][len("pheno_"):-len(cat) - 1]] = _fmt_rec(r)
        pheno_tab.append(row)
    tables.add("Phenotype by exam category (record-level shares, patient-cluster 95% CI)", pd.DataFrame(pheno_tab))

    # Within-patient contrasts: is the self-report on an exam tied to that exam's ECG?
    for name, col in (("RBBB", "RBBB"), ("any_six", "any_six"), ("normal_ecg", "normal_ecg"), ("age", "age")):
        d = LB.within_patient_contrast(meta, col)
        an.describe(f"within_patient_{name}_pos_minus_neg", "mean", d,
                    notes=f"per conflicting patient: mean {col} over its positive exams minus over its negative "
                          "exams; mean over patients; bootstrap over patients")
    # The same contrasts on the informative patients only: a patient whose exams all share one value contributes
    # exactly 0 to the mean above, which dilutes it towards 0 and narrows its interval.
    for name, col in (("RBBB", "RBBB"), ("any_six", "any_six"), ("normal_ecg", "normal_ecg")):
        describe_informative_contrast(an, meta, name, col)

    # Identical tracings among the exams of ever-positive CODE-15% patients
    from src.data.signals import open_signal_cache

    mm = open_signal_cache()
    if mm.shape[0] != len(meta):
        raise ValueError(f"signal cache has {mm.shape[0]} rows for {len(meta)} metadata rows")
    rows = code.index[code["patient_key"].isin(ever.index)].to_numpy()
    digests = np.empty(rows.size, dtype=object)
    step = 512
    for i in range(0, rows.size, step):
        digests[i:i + step] = LB.row_digests(np.asarray(mm[rows[i:i + step]]))
    sub = meta.loc[rows, ["patient_key", "chagas_raw", "category", "age"]].reset_index()
    sub["digest"] = digests
    grp = sub.groupby(["patient_key", "digest"])
    sizes = grp.size()
    dup = sizes[sizes >= 2]
    nlab = grp["chagas_raw"].nunique()[dup.index]
    nage = grp["age"].nunique()[dup.index]
    in_conf = pd.Series(dup.index.get_level_values(0)).isin(pt.index[pt["conflicting"]]).to_numpy()
    an.describe("dup_everpos_n_records", "count", pd.Series(rows),
                notes="records of ever-positive CODE-15% patients hashed (250 Hz cache rows, blake2b)")
    an.describe("dup_everpos_n_groups_within_patient", "count", pd.Series(dup.index.get_level_values(1)),
                notes="groups of >= 2 bit-identical preprocessed tracings of one patient")
    an.describe("dup_everpos_n_records_in_groups", "count", pd.Series(np.repeat(1, int(dup.sum()))))
    an.describe("dup_everpos_n_groups_discordant_label", "count", _bool(nlab.to_numpy() > 1),
                notes="identical tracings of one patient carrying both self-reported labels")
    an.describe("dup_everpos_n_groups_conflicting_patients", "count", _bool(in_conf))
    an.describe("dup_everpos_share_discordant_among_conflicting", "share",
                _bool(nlab.to_numpy()[in_conf] > 1),
                notes="among identical-tracing groups of conflicting patients; one row per group")
    an.describe("dup_everpos_n_groups_discordant_age", "count", _bool(nage.to_numpy() > 1),
                notes="identical tracings filed with different ages")
    big = BIG_DIR / "dup_everpos_groups.parquet"
    big.parent.mkdir(parents=True, exist_ok=True)
    sub[sub.set_index(["patient_key", "digest"]).index.isin(dup.index)].to_parquet(big)
    exploratory["dup_groups_file"] = str(big)

    tables.add("Registered statistics (stage labels)", records_table(an))


# --------------------------------------------------------------------------
# Stage: policies
# --------------------------------------------------------------------------


def stage_policies(meta: pd.DataFrame, an: Analysis, tables: Tables, exploratory: dict) -> None:
    counts = LB.policy_counts(meta)
    for _, r in counts[counts["source"].isin(["code15", "all"])].iterrows():
        sub = meta if r["source"] == "all" else meta[meta["source"] == LB.CODE_SOURCE]
        lab = sub[LB.POLICY_COLUMN[r["policy"]]]
        base = f"policy_{r['policy']}"
        an.describe(f"{base}_n_records_pos_{r['source']}", "count", lab == 1)
        an.describe(f"{base}_n_records_neg_{r['source']}", "count", lab == 0)
        an.describe(f"{base}_n_records_dropped_{r['source']}", "count", lab.isna())
        pos_p = (lab == 1).groupby(sub["patient_key"]).any()
        kept_p = lab.notna().groupby(sub["patient_key"]).any()
        an.describe(f"{base}_n_patients_pos_{r['source']}", "count", pos_p,
                    notes="patients with >= 1 positive record kept")
        an.describe(f"{base}_n_patients_dropped_{r['source']}", "count", ~kept_p)
        kept = sub[lab.notna()]
        an.describe(f"{base}_prevalence_{r['source']}", "share", kept[LB.POLICY_COLUMN[r["policy"]]] == 1,
                    groups=kept["patient_key"], notes="positive share of kept records")
    tables.add("Counts under each policy", counts)

    trans = LB.transition_table(meta)
    for _, r in trans.iterrows():
        cell = f"{r['category']}_{r['majority']}".replace("_-", "")
        an.describe(f"transition_{cell}_n_records", "count",
                    _bool(np.ones(int(r["n_records"]), dtype=bool)),
                    notes="CODE-15% records in this (exam category, majority) cell; label per policy in "
                          "label_bias.transition_table")
        an.describe(f"transition_{cell}_n_patients", "count", _bool(np.ones(int(r["n_patients"]), dtype=bool)))
    tables.add("Which records change label (CODE-15% cells and the label each policy gives them)", trans)

    dis = LB.policy_disagreement(meta)
    code = meta[meta["source"] == LB.CODE_SOURCE]
    for i, a in enumerate(LB.POLICY_ORDER):
        for b in LB.POLICY_ORDER[i + 1:]:
            la = code[LB.POLICY_COLUMN[a]].fillna(-1).to_numpy()
            lb_ = code[LB.POLICY_COLUMN[b]].fillna(-1).to_numpy()
            an.describe(f"disagree_{a}_vs_{b}", "count", _bool(la != lb_),
                        notes="CODE-15% records labelled differently (dropped counts as a value)")
    tables.add("Pairwise disagreement (CODE-15% records)", dis.reset_index().rename(columns={"index": "policy"}))

    # Phenotype of the positive class under each policy (the circularity question, S0.2 section 5)
    for policy in LB.POLICY_ORDER:
        col = LB.POLICY_COLUMN[policy]
        pos = code[code[col] == 1]
        for name, stat, c in (("RBBB", "share", "RBBB"), ("any_six", "share", "any_six"),
                              ("near_normal_six", "share", "near_normal_six"), ("normal_ecg", "share", "normal_ecg"),
                              ("age", "mean", "age_clean"), ("male", "share", "male")):
            an.describe(f"posclass_{name}_{policy}", stat, pos[c], groups=pos["patient_key"],
                        notes=f"{c} among CODE-15% positives under {policy}")
        an.describe(f"posclass_short_format_{policy}", "share", pos["dur_class"] == "short",
                    groups=pos["patient_key"], notes="share of CODE-15% positives shorter than 8 s (D-035)")
    tab = []
    for policy in LB.POLICY_ORDER:
        row = {"policy": policy}
        for r in an.records:
            if r["key"].startswith("posclass_") and r["key"].endswith(f"_{policy}"):
                row[r["key"][len("posclass_"):-len(policy) - 1]] = _fmt_rec(r)
        tab.append(row)
    tables.add("CODE-15% positive class under each policy (patient-cluster 95% CI)", pd.DataFrame(tab))
    tables.add("Registered statistics (stage policies)", records_table(an))


# --------------------------------------------------------------------------
# Stage: confounding
# --------------------------------------------------------------------------


def _auroc_job(args) -> tuple[str, float, float, float, Optional[str], int, int]:
    key, y, s, g, n_boot, seed = args
    point, reps = LB.cluster_bootstrap({"auroc": M.auroc}, y, {"x": s}, g, n_bootstrap=n_boot, seed=seed)
    v = point[("x", "auroc")]
    lo, hi, note = LB.percentile_interval(reps[("x", "auroc")], v)
    return key, v, lo, hi, note, int(np.sum(y)), int(len(y))


def stage_confounding(meta: pd.DataFrame, an: Analysis, tables: Tables, exploratory: dict, jobs: int) -> None:
    code = meta[meta["source"] == LB.CODE_SOURCE].copy()
    lab = "label"

    def prev(key, df, notes=None):
        an.describe(key, "share", df[lab] == 1, groups=df["patient_key"],
                    notes=("any_positive label; " + notes) if notes else "any_positive label")

    for src in LB.SOURCES:
        df = meta[meta["source"] == src]
        prev(f"prev_source_{LB.SOURCE_TOKENS[src]}", df)
    prev("prev_all", meta)
    for fs_ in sorted(meta["fs"].unique()):
        prev(f"prev_fs_{int(fs_)}hz", meta[meta["fs"] == fs_], "all sources")
        an.describe(f"n_records_fs_{int(fs_)}hz", "count", meta["fs"] == fs_)
    for d in ("short", "long"):
        prev(f"prev_code15_dur_{d}", code[code["dur_class"] == d], "CODE-15%; short = < 8 s")
        sami = meta[meta["source"] == LB.SAMI_SOURCE]
        an.describe(f"share_dur_{d}_samitrop", "share", sami["dur_class"] == d, groups=sami["patient_key"])
        an.describe(f"share_dur_{d}_code15_pos", "share", code.loc[code[lab] == 1, "dur_class"] == d,
                    groups=code.loc[code[lab] == 1, "patient_key"])
        an.describe(f"share_dur_{d}_code15_neg", "share", code.loc[code[lab] == 0, "dur_class"] == d,
                    groups=code.loc[code[lab] == 0, "patient_key"])
    for f in ("7.3s", "10.2s", "other"):
        prev(f"prev_code15_format_{_tok(f)}", code[code["format"] == f], f"CODE-15% format {f}")
    for band, t in (("<40", "lt40"), ("40-60", "40to60"), (">60", "gt60")):
        prev(f"prev_code15_age_{t}", code[code["age_band"] == band])
        for d in ("short", "long"):
            prev(f"prev_code15_age_{t}_dur_{d}", code[(code["age_band"] == band) & (code["dur_class"] == d)])
    code["decade"] = LB.age_decade(code["age"])
    for dec in ("<30", "30-39", "40-49", "50-59", "60-69", "70-79", ">=80"):
        prev(f"prev_code15_decade_{_tok(dec)}", code[code["decade"] == dec])
        for d in ("short", "long"):
            sub = code[(code["decade"] == dec) & (code["dur_class"] == d)]
            if (sub[lab] == 1).sum() >= 5:
                prev(f"prev_code15_decade_{_tok(dec)}_dur_{d}", sub)
    for sx in ("Female", "Male"):
        prev(f"prev_code15_sex_{sx[0]}", code[code["sex"] == sx])
    # Follow-up intensity: patients with more exams are more often positive
    pt = LB.patient_table(meta)
    pt["cls"] = LB.exams_per_patient_class(pt["n_exams"])
    for c in ("1", "2-3", "4-6", ">=7"):
        sub = pt[pt["cls"] == c]
        an.describe(f"prev_patients_code15_exams_{_tok(c)}", "share", sub["n_pos"] > 0,
                    notes="share of CODE-15% patients with >= 1 positive exam, by exams per patient")
        an.describe(f"n_patients_code15_exams_{_tok(c)}", "count", pd.Series(sub.index))
        recs = code[code["patient_key"].map(pt["cls"]) == c]
        an.describe(f"selfreport_rate_code15_exams_{_tok(c)}", "share", recs["chagas_raw"] == 1,
                    groups=recs["patient_key"],
                    notes="per-exam self-reported positive rate among exams of patients in this class "
                          "(separates more chances to report from a higher per-exam rate)")
    # HDF5 part (acquisition batch)
    try:
        ex = pd.read_csv(SOURCE_DIR / "exams.csv", usecols=["exam_id", "trace_file"])
        c2 = code.merge(ex, on="exam_id", how="left")
        for part, sub in c2.groupby("trace_file"):
            prev(f"prev_code15_part_{_tok(Path(str(part)).stem)}", sub, f"exams.csv trace_file {part}")
    except FileNotFoundError:
        exploratory["trace_file"] = "exams.csv not found"

    # Demographics by class and source
    groups = [("code15_pos", code[code[lab] == 1]), ("code15_neg", code[code[lab] == 0]),
              ("samitrop", meta[meta["source"] == LB.SAMI_SOURCE]), ("ptbxl", meta[meta["source"] == LB.PTBXL_SOURCE])]
    for name, df in groups:
        an.describe(f"age_mean_{name}", "mean", df["age_clean"], groups=df["patient_key"],
                    notes="PTB-XL age code 300 (> 89 y) set missing")
        an.describe(f"age_sd_{name}", "sd", df["age_clean"], groups=df["patient_key"])
        an.describe(f"male_share_{name}", "share", df["male"], groups=df["patient_key"])
        for c in LB.SIX_LABELS + ("any_six", "near_normal_six", "normal_ecg"):
            if df[c].notna().sum():
                an.describe(f"comp_{c}_{name}", "share", df[c], groups=df["patient_key"])
    # P(label | RBBB) in CODE-15%
    for d, sub in (("all", code), ("long", code[code["dur_class"] == "long"])):
        prev(f"prev_code15_rbbb_{d}", sub[sub["RBBB"] == 1])
        prev(f"prev_code15_no_rbbb_{d}", sub[sub["RBBB"] == 0])
        prev(f"prev_code15_normal_ecg_{d}", sub[sub["normal_ecg"] == 1])
        prev(f"prev_code15_abnormal_ecg_{d}", sub[sub["normal_ecg"] == 0])

    # Single-variable scorers: how far does each covariate alone rank CODE-15% records?
    long_ = code[code["dur_class"] == "long"]
    nn = long_[long_["normal_ecg"] == 1]
    jobs_ = [
        ("scorer_age_code15_all", code, code["age_clean"]),
        ("scorer_age_code15_long", long_, long_["age_clean"]),
        ("scorer_age_code15_long_normal_ecg", nn, nn["age_clean"]),
        ("scorer_male_code15_all", code, code["male"]),
        ("scorer_short_format_code15_all", code, (code["dur_class"] == "short").astype(float)),
        ("scorer_any_six_code15_all", code, code["any_six"]),
        ("scorer_rbbb_code15_all", code, code["RBBB"]),
    ]
    args = []
    for key, df, s in jobs_:
        ok = s.notna().to_numpy() & df[lab].notna().to_numpy()
        args.append((key, df[lab].to_numpy(float)[ok], s.to_numpy(float)[ok], df["patient_key"].to_numpy()[ok],
                     an.n_bootstrap, an.bootstrap_seed))
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(args)))) as ex:
        for key, v, lo, hi, note, n_pos, n_tot in ex.map(_auroc_job, args):
            an.scalar(key, "auroc", v, ci=(lo, hi), n_pos=n_pos, n_total=n_tot,
                      notes="stat=auroc (src.eval.metrics.auroc) of the covariate as the score, any_positive "
                            f"label; ci={an.n_bootstrap}x label-stratified patient-cluster bootstrap"
                            + (f"; {note}" if note else ""))
    tables.add("Registered statistics (stage confounding)", records_table(an))


# --------------------------------------------------------------------------
# Stage: models
# --------------------------------------------------------------------------

#: (key, description, selector over the pooled frame). Positives are CODE-15% (or SaMi-Trop) records with
#: any_positive label 1; ``u`` is compared against never-positive CODE-15% negatives of the same fold and
#: duration class.
def positive_strata(df: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    c = (df["source"] == LB.CODE_SOURCE).to_numpy() & (df["label"] == 1).to_numpy()
    s = (df["source"] == LB.SAMI_SOURCE).to_numpy()
    g = lambda col, v: (df[col] == v).to_numpy()  # noqa: E731
    out = [
        ("code15_all", c), ("code15_short", c & g("dur_class", "short")), ("code15_long", c & g("dur_class", "long")),
        ("code15_age_lt40", c & g("age_band", "<40")), ("code15_age_40to60", c & g("age_band", "40-60")),
        ("code15_age_gt60", c & g("age_band", ">60")),
        ("code15_sex_F", c & g("sex", "Female")), ("code15_sex_M", c & g("sex", "Male")),
        ("code15_normal_ecg", c & g("normal_ecg", 1)), ("code15_abnormal_ecg", c & g("normal_ecg", 0)),
        ("code15_none_of_six", c & g("near_normal_six", 1)), ("code15_any_of_six", c & g("near_normal_six", 0)),
    ]
    out += [(f"code15_{lab_}", c & g(lab_, 1)) for lab_ in LB.SIX_LABELS]
    out += [
        ("code15_consistent_pos", c & g("category", "consistent_pos")),
        ("code15_conflict_pos", c & g("category", "conflict_pos")),
        ("code15_conflict_neg_hidden", c & g("category", "conflict_neg")),
        ("samitrop_all", s), ("samitrop_normal_ecg", s & g("normal_ecg", 1)),
        ("samitrop_abnormal_ecg", s & g("normal_ecg", 0)),
        ("samitrop_short", s & g("dur_class", "short")), ("samitrop_long", s & g("dur_class", "long")),
    ]
    return out


def score_run(run: str, k: int, residualise: bool = True) -> tuple[pd.DataFrame, dict]:
    """One run's fold, joined to metadata, with the format-matched percentiles (and the age-fit summary)."""
    meta = _G["meta"]
    info: dict[str, Any] = {}
    p = read_preds(run)
    df = meta.loc[meta["outer_fold"] == k].merge(p[["record", "score", "label"]].rename(columns={"label": "plabel"}),
                                                 on="record", how="inner", validate="one_to_one")
    df = df.reset_index(drop=True)
    if len(df) != int((meta["outer_fold"] == k).sum()):
        raise ValueError(f"{run}: {len(df)} scored records for fold {k}")
    if not np.array_equal(df["plabel"].to_numpy(), df["label"].to_numpy(int)):
        raise ValueError(f"{run}: prediction labels differ from any_positive labels")
    ref = (df["category"] == "consistent_neg").to_numpy()
    s = df["score"].to_numpy(float)
    df["u"] = LB.reference_percentile(s, ref, [df["dur_class"]])
    df["u_age"] = LB.reference_percentile(s, ref, [df["dur_class"], df["age_band"]])
    df["u_sex"] = LB.reference_percentile(s, ref, [df["dur_class"], df["sex"]])
    nn = df["normal_ecg"].fillna(-1).astype(int).astype(str)
    df["u_nn"] = LB.reference_percentile(s, ref, [df["dur_class"], nn])
    df["u_ageonly"] = LB.reference_percentile(df["age_clean"].fillna(-1).to_numpy(float), ref, [df["dur_class"]])
    df["u_ageonly_nn"] = LB.reference_percentile(df["age_clean"].fillna(-1).to_numpy(float), ref,
                                                 [df["dur_class"], nn])
    if residualise:
        tp = read_preds(run, f"train_pool_f{k}").merge(
            meta[["record", "age_clean", "male", "dur_class", "category"]], on="record", how="inner")
        fit = tp[(tp["category"] == "consistent_neg") & (tp["dur_class"] == "long")]
        coef = LB.fit_age_model(fit["score"], fit["age_clean"], fit["male"])
        r = LB.age_residual(s, df["age_clean"].fillna(50).to_numpy(float), df["male"].fillna(0.5).to_numpy(float),
                            coef)
        df["u_resid"] = LB.reference_percentile(r, ref, [df["dur_class"]])
        df["u_resid_nn"] = LB.reference_percentile(r, ref, [df["dur_class"], nn])
        neg = df[ref & (df["dur_class"] == "long").to_numpy()]
        info = dict(run=run, fold=k, coef=coef.tolist(),
                    r2_long_neg=LB.age_r2(neg["score"], neg["age_clean"], neg["male"], coef),
                    logit_sd_long_neg=float(neg["score"].std()))
        info["slope_sd_per_decade_at_50y"] = coef[1] / info["logit_sd_long_neg"]
    df["fold"] = k
    return df, info


def stage_models(meta: pd.DataFrame, an: Analysis, tables: Tables, exploratory: dict, jobs: int) -> None:
    keep = ["record", "patient_key", "source", "label", "category", "dur_class", "age_band", "sex", "normal_ecg",
            "near_normal_six", "RBBB", "LBBB", "1dAVb", "SB", "ST", "AF", "any_six", "age_clean", "male", "fold",
            "score", "u", "u_age", "u_sex", "u_nn", "u_ageonly", "u_ageonly_nn", "u_resid", "u_resid_nn"]
    pooled: dict[tuple[str, int], pd.DataFrame] = {}
    age_fit: dict[str, list] = {}
    tasks = [(fam, k, h) for fam in MODELS for h in SEEDS for k in FOLDS]
    _G["meta"] = meta
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(tasks)))) as ex:
        futs = {t: ex.submit(score_run, MODELS[t[0]]["run"].format(k=t[1], h=t[2]), t[1]) for t in tasks}
        parts: dict[tuple[str, int], list] = {}
        for (fam, k, h), f in futs.items():
            df, info = f.result()
            age_fit.setdefault(fam, []).append(dict(seed=h, **info))
            parts.setdefault((fam, h), []).append(df[keep])
    for key, lst in parts.items():
        pooled[key] = pd.concat(lst, ignore_index=True)
    BIG_DIR.mkdir(parents=True, exist_ok=True)
    for (fam, h), df in pooled.items():
        df.to_parquet(BIG_DIR / f"percentiles_{fam}_s{h}.parquet")
    exploratory["age_model_fits"] = age_fit
    exploratory["percentile_frames"] = str(BIG_DIR / "percentiles_<family>_s<seed>.parquet")

    pos_notes = ("pooled over outer folds 0-4 (fold k scored by its own fold model and head seed); u = mid-rank "
                 "percentile among the fold's never-positive CODE-15% negatives of the same duration class "
                 "(< 8 s / >= 8 s); mean(u) over positives = format-matched AUROC; bootstrap over positive "
                 "patients with the negative reference fixed")
    for (fam, h), df in sorted(pooled.items()):
        model = MODELS[fam]["model"]
        kw = dict(model=model, split=POOLED_SPLIT, seed=h)
        for key, mask in positive_strata(df):
            sub = df[mask]
            if len(sub) < 5:
                continue
            an.describe(f"auroc_fm_{key}", "mean", sub["u"], groups=sub["patient_key"], notes=pos_notes, **kw)
            an.describe(f"sens95_fm_{key}", "share", LB.above(sub["u"], SPEC), groups=sub["patient_key"],
                        notes="share of positives with u > 0.95 (sensitivity at 95% format-matched specificity); "
                              + pos_notes, **kw)
        # within-stratum references (negatives of the same age band / sex / normal_ecg class)
        c = (df["source"] == LB.CODE_SOURCE) & (df["label"] == 1)
        for key, mask, col in (
            ("code15_age_lt40", c & (df["age_band"] == "<40"), "u_age"),
            ("code15_age_40to60", c & (df["age_band"] == "40-60"), "u_age"),
            ("code15_age_gt60", c & (df["age_band"] == ">60"), "u_age"),
            ("code15_sex_F", c & (df["sex"] == "Female"), "u_sex"),
            ("code15_sex_M", c & (df["sex"] == "Male"), "u_sex"),
            ("code15_normal_ecg", c & (df["normal_ecg"] == 1), "u_nn"),
            ("code15_abnormal_ecg", c & (df["normal_ecg"] == 0), "u_nn"),
        ):
            sub = df[mask]
            an.describe(f"auroc_within_{key}", "mean", sub[col], groups=sub["patient_key"],
                        notes="reference = negatives of the same stratum, fold and duration class; " + pos_notes,
                        **kw)
        # age-residualised scores (R8 section 1.4): fit on the training pool's long never-positive negatives
        for key, mask, raw, res in (("code15_all", c, "u", "u_resid"),
                                    ("code15_normal_ecg_within", c & (df["normal_ecg"] == 1), "u_nn", "u_resid_nn")):
            sub = df[mask]
            an.describe(f"auroc_resid_{key}", "mean", sub[res], groups=sub["patient_key"],
                        notes="score residualised on age + age^2 + sex (OLS on the run's training-pool >= 8 s "
                              "never-positive CODE-15% negatives); " + pos_notes, **kw)
            an.describe(f"auroc_drop_resid_{key}", "mean", sub[raw] - sub[res], groups=sub["patient_key"],
                        notes="per positive: u(raw) - u(residualised); its mean is the AUROC lost by removing "
                              "age and sex from the score; " + pos_notes, **kw)
        # composition of the top-ranked negatives (u > 0.95 among never-positive CODE-15% negatives)
        neg = df[(df["category"] == "consistent_neg")]
        top = neg[neg["u"] > SPEC]
        tn = ("never-positive CODE-15% negatives above the 95th percentile of their fold and duration class "
              "(the false positives at 95% format-matched specificity); bootstrap over patients")
        for name, stat, col in (("RBBB", "share", "RBBB"), ("LBBB", "share", "LBBB"), ("AF", "share", "AF"),
                                ("1dAVb", "share", "1dAVb"), ("any_six", "share", "any_six"),
                                ("normal_ecg", "share", "normal_ecg"), ("male", "share", "male"),
                                ("age", "mean", "age_clean")):
            an.describe(f"topneg_{name}", stat, top[col], groups=top["patient_key"], notes=tn, **kw)
        an.describe("topneg_age_gt60", "share", top["age_band"] == ">60", groups=top["patient_key"], notes=tn, **kw)
        an.describe("topneg_n_records", "count", top["record"], notes=tn, **kw)

    # dataset references: all never-positive CODE-15% negatives; age as the only score
    ref_df = pooled[("anchor", 0)]
    neg = ref_df[ref_df["category"] == "consistent_neg"]
    for name, stat, col in (("RBBB", "share", "RBBB"), ("LBBB", "share", "LBBB"), ("AF", "share", "AF"),
                            ("1dAVb", "share", "1dAVb"), ("any_six", "share", "any_six"),
                            ("normal_ecg", "share", "normal_ecg"), ("male", "share", "male"),
                            ("age", "mean", "age_clean")):
        an.describe(f"allneg_{name}", stat, neg[col], groups=neg["patient_key"],
                    notes="all never-positive CODE-15% negatives (reference for topneg_*)")
    an.describe("allneg_age_gt60", "share", neg["age_band"] == ">60", groups=neg["patient_key"])
    c = (ref_df["source"] == LB.CODE_SOURCE) & (ref_df["label"] == 1)
    for key, mask, col in (("code15_all", c, "u_ageonly"),
                           ("code15_normal_ecg_within", c & (ref_df["normal_ecg"] == 1), "u_ageonly_nn")):
        sub = ref_df[mask]
        an.describe(f"ageonly_auroc_fm_{key}", "mean", sub[col], groups=sub["patient_key"],
                    notes="age as the only score (no model); " + pos_notes)

    # exploratory: overlap of the top-ranked negatives between families (Jaccard, seed 0)
    tops = {fam: set(pooled[(fam, 0)].loc[(pooled[(fam, 0)]["category"] == "consistent_neg")
                                           & (pooled[(fam, 0)]["u"] > SPEC), "record"]) for fam in MODELS}
    exploratory["topneg_jaccard_seed0"] = {
        f"{a}_vs_{b}": len(tops[a] & tops[b]) / max(len(tops[a] | tops[b]), 1)
        for i, a in enumerate(MODELS) for b in list(MODELS)[i + 1:]}

    # readable summary: mean over the three seeds of each registered model statistic
    recs = pd.DataFrame([r for r in an.records if r["model"] != "dataset"])
    if len(recs):
        fam_of = {v["model"]: k for k, v in MODELS.items()}
        recs["family"] = recs["model"].map(fam_of)
        piv = recs.groupby(["key", "family"])["value"].mean().unstack("family")
        lo = recs.groupby(["key", "family"])["ci_low"].mean().unstack("family")
        hi = recs.groupby(["key", "family"])["ci_high"].mean().unstack("family")
        tab = pd.DataFrame({fam: [f"{piv.loc[k, fam]:.3f} [{lo.loc[k, fam]:.3f}, {hi.loc[k, fam]:.3f}]"
                                  if k in piv.index and pd.notna(piv.loc[k, fam]) else "" for k in piv.index]
                            for fam in MODELS if fam in piv.columns}, index=piv.index).reset_index()
        tables.add("Model-side statistics: mean over 3 head seeds of value [mean ci_low, mean ci_high]", tab,
                   note="Each cell averages three registered rows (one per head seed, pooled over folds).")
    tables.add("Dataset references (stage models)", records_table(an, prefix="allneg_"))
    tables.add("Age as the only score (stage models)", records_table(an, prefix="ageonly_"))


# --------------------------------------------------------------------------
# Stage: policy_models
# --------------------------------------------------------------------------


def _xeval_job(args) -> dict:
    k, h, n_boot, seed = args
    meta_small = _G["meta"][["record", "patient_key", "category"]]
    scores, labels, groups, recs = {}, None, None, None
    frames = {}
    for policy in LB.POLICY_ORDER:
        p = read_preds(policy_run(policy, k, h))
        frames[policy] = p.set_index("record")
    common = frames["drop_conflicting"].index
    for policy in LB.POLICY_ORDER:
        missing = common.difference(frames[policy].index)
        if len(missing):
            raise ValueError(f"{policy_run(policy, k, h)} lacks {len(missing)} unambiguous records")
    sub = meta_small.set_index("record").loc[common]
    if (sub["category"].str.startswith("conflict")).any():
        raise ValueError("the drop_conflicting record set holds conflicting patients")
    labels = frames["drop_conflicting"].loc[common, "label"].to_numpy(float)
    for policy in LB.POLICY_ORDER:
        lab_p = frames[policy].loc[common, "label"].to_numpy(float)
        if not np.array_equal(lab_p, labels):
            raise ValueError(f"labels of {policy} differ on non-conflicting records (fold {k}, seed {h})")
        scores[policy] = frames[policy].loc[common, "score"].to_numpy(float)
    groups = sub["patient_key"].to_numpy()
    fns = {"tpr_at_5": M.challenge_score_fast, "auroc": M.auroc}
    point, reps = LB.cluster_bootstrap(fns, labels, scores, groups, n_bootstrap=n_boot, seed=seed)
    out = dict(k=k, h=h, n_pos=int(labels.sum()), n_total=int(labels.size), stats=[])
    for policy in LB.POLICY_ORDER:
        for metric in fns:
            v = point[(policy, metric)]
            lo, hi, note = LB.percentile_interval(reps[(policy, metric)], v)
            out["stats"].append(dict(key=f"xeval_unamb_train_{policy}", metric=metric, value=v, lo=lo, hi=hi,
                                     note=note))
        if policy != "any_positive":
            d = point[(policy, "tpr_at_5")] - point[("any_positive", "tpr_at_5")]
            dr = reps[(policy, "tpr_at_5")] - reps[("any_positive", "tpr_at_5")]
            lo, hi, note = LB.percentile_interval(dr, d)
            out["stats"].append(dict(key=f"xeval_unamb_delta_{policy}", metric="delta_tpr_at_5", value=d, lo=lo,
                                     hi=hi, note=note))
    return out


def stage_policy_models(meta: pd.DataFrame, an: Analysis, tables: Tables, exploratory: dict, jobs: int) -> None:
    _G["meta"] = meta
    args = [(k, h, an.n_bootstrap, an.bootstrap_seed) for k in FOLDS for h in SEEDS]
    results = []
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(args)))) as ex:
        for res in ex.map(_xeval_job, args):
            results.append(res)
    for res in sorted(results, key=lambda r: (r["k"], r["h"])):
        for s in res["stats"]:
            an.scalar(s["key"], s["metric"], s["value"], ci=(s["lo"], s["hi"]), n_pos=res["n_pos"],
                      n_total=res["n_total"], model="anchor_good_disco", split=f"outer_fold_{res['k']}",
                      seed=res["h"],
                      notes=(f"stat={s['metric']} via src.eval.metrics "
                             f"({'challenge_score_fast' if 'tpr' in s['metric'] else 'auroc'}); the anchor recipe "
                             f"trained under the policy in the key, scored on the outer fold's non-conflicting "
                             f"records (labels identical under every policy); "
                             f"{'delta = policy minus any_positive, paired; ' if 'delta' in s['metric'] else ''}"
                             f"ci={an.n_bootstrap}x label-stratified patient-cluster bootstrap, same resamples for "
                             f"all five models" + (f"; {s['note']}" if s["note"] else "")))

    # conflicting patients' exams and the hidden positives, format-matched, pooled over folds per seed
    pos_notes = ("pooled over outer folds 0-4; u = mid-rank percentile among the fold's never-positive CODE-15% "
                 "negatives of the same duration class; mean(u) = format-matched AUROC; bootstrap over patients")
    pooled_u: dict[tuple[str, int], pd.DataFrame] = {}
    for policy in LB.POLICY_ORDER:
        for h in SEEDS:
            parts = []
            for k in FOLDS:
                p = read_preds(policy_run(policy, k, h))
                df = meta.loc[meta["outer_fold"] == k, ["record", "patient_key", "source", "category",
                                                         "dur_class"]].merge(p[["record", "score"]], on="record")
                ref = (df["category"] == "consistent_neg").to_numpy()
                df["u"] = LB.reference_percentile(df["score"].to_numpy(float), ref, [df["dur_class"]])
                parts.append(df)
            df = pd.concat(parts, ignore_index=True)
            pooled_u[(policy, h)] = df[["record", "patient_key", "category", "u"]]
            kw = dict(model="anchor_good_disco", split=POOLED_SPLIT, seed=h)
            for cat in ("consistent_pos", "conflict_pos", "conflict_neg", "samitrop_pos"):
                sub = df[df["category"] == cat]
                if len(sub) == 0:
                    continue
                an.describe(f"policy_{policy}_auroc_fm_{cat}", "mean", sub["u"], groups=sub["patient_key"],
                            notes=f"anchor recipe trained under {policy}; {cat} records; " + pos_notes, **kw)
                an.describe(f"policy_{policy}_sens95_fm_{cat}", "share", LB.above(sub["u"], SPEC),
                            groups=sub["patient_key"],
                            notes=f"anchor recipe trained under {policy}; {cat}; share u > 0.95; " + pos_notes, **kw)

    # The natural experiment (R8 section 2.3), registered: the same records scored by the anchor recipe trained
    # with the hidden positives as positives (any_positive) or as negatives (exam_level), paired by record.
    for h in SEEDS:
        a = pooled_u[("any_positive", h)].set_index("record")
        b = pooled_u[("exam_level", h)].set_index("record")
        for cat in ("conflict_neg", "conflict_pos", "consistent_pos"):
            recs_ = a.index[a["category"] == cat]
            ua, ub = a.loc[recs_, "u"].to_numpy(float), b.loc[recs_, "u"].to_numpy(float)
            g = a.loc[recs_, "patient_key"]
            kw = dict(model="anchor_good_disco", split=POOLED_SPLIT, seed=h)
            an.describe(f"natexp_{cat}_auroc_fm_any_minus_exam_level", "mean", pd.Series(ua - ub), groups=g.to_numpy(),
                        notes="per record u(any_positive-trained) - u(exam_level-trained), same fold heads and seed; "
                              "mean = difference of format-matched AUROCs; " + pos_notes, **kw)
            an.describe(f"natexp_{cat}_sens95_any_minus_exam_level", "mean",
                        pd.Series(LB.above(ua, SPEC) - LB.above(ub, SPEC)), groups=g.to_numpy(),
                        notes="per record flag(u > 0.95) difference, any_positive-trained minus exam_level-trained; "
                              "mean = difference in sensitivity at 95% format-matched specificity; " + pos_notes, **kw)

    recs = pd.DataFrame(an.records)
    x = recs[recs["key"].str.startswith("xeval_")]
    if len(x):
        summ = x.groupby(["key", "metric"]).agg(mean=("value", "mean"), runs=("value", "size"),
                                                ci_low_mean=("ci_low", "mean"), ci_high_mean=("ci_high", "mean"),
                                                folds_positive=("value", lambda v: int((v > 0).sum())))
        tables.add("Cross-evaluation on the common non-conflicting label set (mean over 5 folds x 3 head seeds)",
                   summ.reset_index())
    p = recs[recs["key"].str.startswith(("policy_", "natexp_"))]
    if len(p):
        summ = p.groupby(["key", "metric"]).agg(mean=("value", "mean"), seeds=("value", "size"),
                                                ci_low_mean=("ci_low", "mean"), ci_high_mean=("ci_high", "mean"))
        tables.add("Conflicting patients' exams under each training policy (mean over 3 head seeds)",
                   summ.reset_index())


# --------------------------------------------------------------------------
# Stage: format_labels
# --------------------------------------------------------------------------


def stage_format_labels(meta: pd.DataFrame, an: Analysis, tables: Tables, exploratory: dict) -> None:
    """Is the self-reported label captured differently by the two CODE-15% record formats?"""
    code = meta[meta["source"] == LB.CODE_SOURCE].copy()
    code["short"] = code["dur_class"] == "short"
    raw = code["chagas_raw"] == 1
    for d in ("short", "long"):
        sub = code[code["dur_class"] == d]
        an.describe(f"prev_raw_code15_dur_{d}", "share", sub["chagas_raw"] == 1, groups=sub["patient_key"],
                    notes="per-exam self-reported label (chagas_raw), before any policy")
    ever = code[code["ever_positive"] == 1]
    for d in ("short", "long"):
        sub = ever[ever["dur_class"] == d]
        an.describe(f"selfreport_rate_everpos_dur_{d}", "share", sub["chagas_raw"] == 1, groups=sub["patient_key"],
                    notes="exams of ever-positive patients in this format that carry a positive self-report")
    fmt = ever.groupby("patient_key")["short"].agg(["min", "max"])
    both = fmt.index[(fmt["min"] == False) & (fmt["max"] == True)]  # noqa: E712
    an.describe("n_patients_everpos_both_formats", "count", pd.Series(both),
                notes="ever-positive CODE-15% patients with >= 1 exam in each duration class")
    sub = ever[ever["patient_key"].isin(both)]
    for d in ("short", "long"):
        s2 = sub[sub["dur_class"] == d]
        an.describe(f"selfreport_rate_everpos_both_formats_dur_{d}", "share", s2["chagas_raw"] == 1,
                    groups=s2["patient_key"],
                    notes="within the same ever-positive patients recorded in both formats: exams of this format "
                          "carrying a positive self-report")
    mm = meta.assign(_short=(meta["dur_class"] == "short").astype(float))
    d = LB.within_patient_contrast(mm, "_short")
    an.describe("within_patient_short_pos_minus_neg", "mean", d,
                notes="per conflicting patient: share of short-format exams among its positive exams minus among "
                      "its negative exams; mean over patients; bootstrap over patients")
    describe_informative_contrast(an, mm, "short", "_short")
    # patients by the formats they were recorded in, and single-exam patients (no relabelling possible)
    pt = code.groupby("patient_key").agg(mn=("short", "min"), mx=("short", "max"), ever=("ever_positive", "max"),
                                         n=("short", "size"))
    pt["mix"] = np.where(pt["mn"] == pt["mx"], np.where(pt["mx"], "short_only", "long_only"), "both")
    for mix in ("short_only", "long_only", "both"):
        g = pt[pt["mix"] == mix]
        an.describe(f"n_patients_formats_{mix}", "count", pd.Series(g.index))
        an.describe(f"prev_patients_formats_{mix}", "share", g["ever"] == 1,
                    notes="share of CODE-15% patients with >= 1 positive self-report, by the formats they were "
                          "recorded in; one row per patient")
        g1 = g[g["n"] == 1]
        if len(g1) and mix != "both":
            an.describe(f"prev_patients_single_exam_{mix}", "share", g1["ever"] == 1,
                        notes="single-exam patients (no other exam can relabel them); one row per patient")
    # what the >= 8 s positives (the duration-aware analogues' positives) are made of
    lp = code[(code["label"] == 1) & (code["dur_class"] == "long")]
    for cat in ("consistent_pos", "conflict_pos", "conflict_neg"):
        an.describe(f"long_pos_share_{cat}", "share", lp["category"] == cat, groups=lp["patient_key"],
                    notes=">= 8 s CODE-15% any-positive records (the positives of the L2/T3 analogue frames) by "
                          "exam category; conflict_neg = exam not self-reported, positive through another exam")
    tables.add("Registered statistics (stage format_labels)", records_table(an))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def run_stage(stage: str, meta: pd.DataFrame, args) -> dict:
    params = dict(stage=stage, metadata="data/cache/metadata.parquet", label_policy="any_positive",
                  n_bootstrap=args.n_bootstrap, bootstrap_seed=0, specificity=SPEC,
                  long_seconds=float(LB.LONG_SECONDS), folds=list(FOLDS), seeds=list(SEEDS),
                  models={k: v["run"] for k, v in MODELS.items()} if stage == "models" else None,
                  version=1)
    an = Analysis(STREAM, stage, script=__file__, params=params, n_bootstrap=args.n_bootstrap,
                  dry_run=args.dry_run, registry_path=args.registry)
    tables = Tables(f"S9.biases -- stage `{stage}`")
    exploratory: dict = {}
    t0 = time.time()
    if stage == "labels":
        stage_labels(meta, an, tables, exploratory)
    elif stage == "policies":
        stage_policies(meta, an, tables, exploratory)
    elif stage == "confounding":
        stage_confounding(meta, an, tables, exploratory, args.jobs)
    elif stage == "models":
        stage_models(meta, an, tables, exploratory, args.jobs)
    elif stage == "policy_models":
        stage_policy_models(meta, an, tables, exploratory, args.jobs)
    elif stage == "format_labels":
        stage_format_labels(meta, an, tables, exploratory)
    else:
        raise ValueError(stage)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    js = an.write_json(OUT_DIR / f"{stage}.json")
    if exploratory:
        (OUT_DIR / f"{stage}_exploratory.json").write_text(
            json.dumps(exploratory, indent=1, default=str) + "\n", encoding="utf-8")
        tables.add("Exploratory, not registered", pd.DataFrame(
            [dict(item=k, value=json.dumps(v, default=str)[:400]) for k, v in exploratory.items()]))
    md = tables.write(OUT_DIR / f"{stage}_tables.md")
    counts = an.report()
    print(f"[label_bias] {stage}: {len(an.records)} statistics in {time.time() - t0:.0f}s -> {js}, {md}")
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--n-bootstrap", type=int, default=M.N_BOOTSTRAP)
    ap.add_argument("--jobs", type=int, default=12, help="worker processes (<= 16 on the shared host)")
    ap.add_argument("--dry-run", action="store_true", help="compute and write files, register nothing")
    ap.add_argument("--registry", type=Path, default=None, help="registry path (tests)")
    args = ap.parse_args(argv)
    args.jobs = max(1, min(args.jobs, 16))
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        ap.error(f"unknown stages {bad}; choose from {STAGES}")
    meta = load_meta()
    for stage in stages:
        run_stage(stage, meta, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
