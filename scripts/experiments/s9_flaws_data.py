"""S9.flaws -- corpus facts behind R13's threats to the internal analogues and the selection evidence.

R13 (flaws and outlook), part 1 and 3. Corpus statistics only (``model='dataset'``),
computed on ``data/cache/metadata.parquet`` through :mod:`src.eval.metrics`
(via :class:`scripts.experiments.register_analysis.Analysis`), with
patient-cluster bootstrap intervals where a statistic is a share or a mean.

1. **Exam multiplicity and inherited labels in the analogue pools.** The S4C
   analogues (``src/compass/cohort_frames.py``) score >= 8 s CODE-15% records.
   Under the any-positive policy (D-025) a record is positive when any exam of
   its patient was self-reported positive, so a record's own exam label
   (``chagas_raw``) can be negative ("inherited" positive), and patients with
   many exams contribute many positive records. The hidden cohorts score one
   record per patient (ELSA-Brasil; Reyna et al.) or an unknown number
   (REDS-II: 1,979 records from 631 patients).
2. **What the >= 8 s condition selects.** The duration-aware frames keep the
   10.24 s CODE-15% format, whose label prevalence is 6.5x lower (D-035). The
   positives and negatives it keeps are compared with the 7.3 s ones.
3. **Overlap of the S4C selection sets.** "Inner fold 3 of outer fold k" is
   the global inner fold 3 minus outer fold k (02_DATA.md section 12.1), so
   the per-fold selection sets of folds 1-4 share most of their records;
   their training pools overlap too. Exact counts.

    python -m scripts.experiments.s9_flaws_data [--register]

Writes ``<out>/data_flaws.json`` (all statistics, registered or not).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

META = REPO_ROOT / "data/cache/metadata.parquet"
OUT = Path("data/derived/swissbeatsnet_250hz/analysis/s9_flaws")
CODE, SAMI = "CODE-15%", "SaMi-Trop"
LONG = 8.0  # src/compass/duration.py LONG_SECONDS
SELECTION_INNER = 3
LABEL = "label_any_positive"


def prepare(meta: pd.DataFrame) -> pd.DataFrame:
    """Add records-per-patient, the >= 8 s flag and the inherited-label flag."""
    m = meta.copy()
    m["records_per_patient"] = m["patient_key"].map(m.groupby("patient_key").size())
    m["long"] = m["duration_s"] >= LONG
    m["inherited"] = (m[LABEL] == 1) & (m["chagas_raw"] == 0)
    m["male"] = m["sex"] == "Male"
    return m


def analogue_pools(m: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Positive pools of the three S4C analogues (all folds pooled) and their shared negatives."""
    code_long = m[(m["source"] == CODE) & m["long"]]
    sami_long = m[(m["source"] == SAMI) & m["long"]]
    return {
        "reds_an_pos": code_long[code_long[LABEL] == 1],
        "elsa_an_pos": code_long[(code_long[LABEL] == 1) & (code_long["normal_ecg"] == 1)],
        "sami_an_pos": sami_long[sami_long[LABEL] == 1],
        "an_neg": code_long[code_long[LABEL] == 0],
    }


def selection_overlap(m: pd.DataFrame, folds=(1, 2, 3, 4), inner: int = SELECTION_INNER) -> dict[str, dict]:
    """Exact sizes of the per-fold selection sets and pools, and their pairwise intersections."""
    sel = {k: set(m.index[(m["outer_fold"] != k) & (m["inner_fold"] == inner)]) for k in folds}
    pool = {k: set(m.index[(m["outer_fold"] != k) & (m["inner_fold"] != inner)]) for k in folds}
    out = {"selection_size": {k: len(v) for k, v in sel.items()},
           "pool_size": {k: len(v) for k, v in pool.items()}, "pairs": {}}
    for a, b in itertools.combinations(folds, 2):
        out["pairs"][f"{a}{b}"] = dict(selection_shared=len(sel[a] & sel[b]), pool_shared=len(pool[a] & pool[b]))
    out["union_selection"] = len(set().union(*sel.values()))
    return out


def run(meta: pd.DataFrame, out_dir: Path, dry_run: bool) -> dict:
    from scripts.experiments.register_analysis import Analysis
    m = prepare(meta)
    an = Analysis("flaws", "analogue_pools", script=__file__, dry_run=dry_run,
                  params={"metadata": "data/cache/metadata.parquet", "label": LABEL, "long_seconds": LONG,
                          "selection_inner_fold": SELECTION_INNER})
    pools = analogue_pools(m)
    facts: dict = {}

    # 1. multiplicity and inherited labels, per analogue pool (all folds pooled)
    for name, d in pools.items():
        g = d["patient_key"]
        an.describe(f"{name}_records", "count", np.ones(len(d), dtype=bool))
        an.describe(f"{name}_patients", "count", np.ones(d["patient_key"].nunique(), dtype=bool))
        an.describe(f"{name}_records_per_patient", "mean", d["records_per_patient"].to_numpy(), groups=g,
                    notes="records of the record's own patient in the corpus, averaged over records")
        an.describe(f"{name}_from_patients_with_4plus_records", "share",
                    (d["records_per_patient"] >= 4).to_numpy(), groups=g,
                    notes="records whose patient has >= 4 records in the corpus (all formats and sources)")
        # within the pool: how the analogue itself weights patients (a patient sits in one outer fold, so
        # its records in the pooled pool are its records in that fold's analogue frame)
        pool_n = g.map(g.value_counts()).to_numpy()
        an.describe(f"{name}_pool_records_per_patient", "mean", pool_n, groups=g,
                    notes="records of the record's own patient within this pool, averaged over records")
        per_patient = g.value_counts()
        an.describe(f"{name}_pool_records_per_patient_over_patients", "mean", per_patient.to_numpy(),
                    groups=per_patient.index.to_numpy(),
                    notes="records per patient within this pool, averaged over patients (= records / patients)")
        an.describe(f"{name}_from_patients_with_4plus_pool_records", "share", pool_n >= 4, groups=g,
                    notes="records whose patient has >= 4 records within this pool")
        if name != "an_neg" and name != "sami_an_pos":
            an.describe(f"{name}_inherited_label", "share", d["inherited"].to_numpy(), groups=g,
                        notes="any-positive record whose own exam is not self-reported positive (chagas_raw=0)")
        an.describe(f"{name}_age", "mean", d["age"].to_numpy(), groups=g)
        an.describe(f"{name}_male", "share", d["male"].to_numpy(), groups=g)
    # per-fold size of the ELSA analogue (the smallest component of T3)
    e = pools["elsa_an_pos"]
    facts["elsa_an_pos_per_fold"] = {int(k): dict(records=int(len(v)), patients=int(v["patient_key"].nunique()))
                                     for k, v in e.groupby("outer_fold")}
    for k, v in e.groupby("outer_fold"):
        an.describe(f"elsa_an_pos_records_fold{k}", "count", np.ones(len(v), dtype=bool))
        an.describe(f"elsa_an_pos_patients_fold{k}", "count", np.ones(v["patient_key"].nunique(), dtype=bool))
    # per-fold size of the REDS-II analogue's positives (bounds the effect of one record on a fold's value)
    for k, v in pools["reds_an_pos"].groupby("outer_fold"):
        an.describe(f"reds_an_pos_records_fold{k}", "count", np.ones(len(v), dtype=bool))

    # 2. what the >= 8 s condition selects, CODE-15% only, by class
    code = m[m["source"] == CODE]
    for cls, lab in (("pos", 1), ("neg", 0)):
        for dur, mask in (("long", code["long"]), ("short", ~code["long"])):
            d = code[(code[LABEL] == lab) & mask]
            g = d["patient_key"]
            an.describe(f"code_{cls}_{dur}_age", "mean", d["age"].to_numpy(), groups=g)
            an.describe(f"code_{cls}_{dur}_male", "share", d["male"].to_numpy(), groups=g)
            an.describe(f"code_{cls}_{dur}_normal_ecg", "share", (d["normal_ecg"] == 1).to_numpy(), groups=g)
            an.describe(f"code_{cls}_{dur}_rbbb", "share", (d["RBBB"] == 1).to_numpy(), groups=g)
            an.describe(f"code_{cls}_{dur}_records_per_patient", "mean", d["records_per_patient"].to_numpy(),
                        groups=g)
            if cls == "pos":
                an.describe(f"code_{cls}_{dur}_inherited_label", "share", d["inherited"].to_numpy(), groups=g)
    # patients with records in both formats
    fmt = code.groupby("patient_key")["long"].agg(["min", "max"])
    both = (fmt["min"] == False) & (fmt["max"] == True)  # noqa: E712
    an.describe("code_patients_with_both_formats", "share", both.to_numpy(),
                notes="patients with at least one < 8 s and one >= 8 s record; interval over patients")
    pos_pat = code[code[LABEL] == 1].groupby("patient_key")["long"].agg(["min", "max"])
    an.describe("code_pos_patients_with_both_formats", "share",
                ((pos_pat["min"] == False) & (pos_pat["max"] == True)).to_numpy())  # noqa: E712
    # the >= 8 s positive pools seen from the short format: patients who also have < 8 s records, and
    # inherited labels whose self-reported positive exam exists only in the < 8 s format
    short_pat = set(code.loc[~code["long"], "patient_key"])
    raw_pos_long = set(code.loc[code["long"] & (code["chagas_raw"] == 1), "patient_key"])
    raw_pos_short = set(code.loc[~code["long"] & (code["chagas_raw"] == 1), "patient_key"])
    for name in ("reds_an_pos", "elsa_an_pos"):
        pats = pools[name]["patient_key"].drop_duplicates()
        has_short = pats.isin(short_pat).to_numpy()
        an.describe(f"{name}_patients_with_short_records", "count", has_short,
                    notes="pool patients who also have < 8 s CODE-15% records")
        an.describe(f"{name}_patients_with_short_records", "share", has_short,
                    notes="pool patients who also have < 8 s CODE-15% records; interval over patients")
        inh = pools[name][pools[name]["inherited"]]
        only_short = (inh["patient_key"].isin(raw_pos_short) & ~inh["patient_key"].isin(raw_pos_long)).to_numpy()
        an.describe(f"{name}_inherited_from_short_format_only", "share", only_short, groups=inh["patient_key"],
                    notes="inherited-label pool records whose patient's self-reported positive exams are all < 8 s")

    # 3. overlap of the S4C selection sets (inner fold 3 of outer folds 1-4) -- exact
    ov = selection_overlap(m)
    facts["selection_overlap"] = ov
    for k, n in ov["selection_size"].items():
        an.describe(f"selection_inner3_fold{k}_records", "count", np.ones(n, dtype=bool))
    for pair, d in ov["pairs"].items():
        an.describe(f"selection_inner3_shared_folds{pair}_records", "count", np.ones(d["selection_shared"], dtype=bool),
                    notes="records in both folds' selection sets (global inner fold 3, outer fold not in the pair)")
        an.describe(f"pool_shared_folds{pair}_records", "count", np.ones(d["pool_shared"], dtype=bool),
                    notes="records in both folds' training pools minus inner fold 3")
    an.describe("selection_inner3_union_folds1to4_records", "count", np.ones(ov["union_selection"], dtype=bool))

    out_dir.mkdir(parents=True, exist_ok=True)
    an.write_json(out_dir / "data_flaws_registry.json")
    payload = dict(facts=facts, stats=[{k: r[k] for k in ("key", "metric", "value", "ci_low", "ci_high", "n_total")}
                                       for r in an.records], counts=an.counts())
    (out_dir / "data_flaws.json").write_text(json.dumps(payload, indent=1, default=float))
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--register", action="store_true", help="append the statistics (default: dry run)")
    a = ap.parse_args(argv)
    payload = run(pd.read_parquet(META), a.out, dry_run=not a.register)
    for s in payload["stats"]:
        lo, hi = s["ci_low"], s["ci_high"]
        ci = "" if lo is None or (isinstance(lo, float) and np.isnan(lo)) else f" [{lo:.4f}, {hi:.4f}]"
        print(f"{s['key']:<55} {s['metric']:<6} {s['value']:.4f}{ci}")
    print(json.dumps(payload["facts"], indent=1, default=int))
    print(payload["counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
