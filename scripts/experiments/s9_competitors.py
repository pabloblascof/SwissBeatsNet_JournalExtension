"""S9.competitors -- what the published 2025 leaderboard says about the competing entries' methods.

R9 (competing entries). Inputs, both published and fixed:

* the organisers' per-cohort scores of every scored entry, read from the
  registry rows ``task=external_published`` (``scripts/paper/ingest_published.py``,
  D-044/D-045; source file ``data/external/challenge_2025_results.tsv``);
* the per-team method records ``data/external/cinc2025_entries.json``,
  transcribed from each team's Computing in Cardiology 2025 paper (R9 note,
  ``docs/journal/research/R9_competing_entries.md``).

Nothing here reads our data or our models. Quantities:

1. Field summaries per hidden cohort: the median Challenge score (TPR in the
   top 5%) and the median AUROC over the ranked entries and over every scored
   entry, with a 1000x bootstrap interval over entries.
2. Where 2813 stood: per cohort and metric, the number of scored (and ranked)
   entries strictly above it (exact counts; its rank is that count + 1).
3. Method features versus outcome, over the ranked entries whose paper
   describes the ranked model and whose score is not a declared submission
   failure (ECGenius' paper describes a different model; CHA-CruzControl's
   score is an all-negative submission bug, both stated in their papers). For
   each binary feature and outcome: the probability that an entry with the
   feature outscores one without it (the Mann-Whitney common-language effect
   size, computed as AUROC with the feature as the label and the score as the
   ranking; ties count one half), with a label-stratified 1000x bootstrap
   interval over entries, and the median outcome in each group. Exact
   two-sided permutation p-values (10^5 relabellings) with Holm adjustment are
   written to the output file only: they are exploratory, with groups of
   4-20 entries, and are not registered.
4. Exploratory (not registered): Spearman correlations between cohorts and
   the top-10 composition by feature.

::

    python -m scripts.experiments.s9_competitors            # dry run: compute and write the output files
    python -m scripts.experiments.s9_competitors --register # append the statistics to the registry
    python -m scripts.experiments.s9_competitors --table    # per-entry Markdown table (OUT/table.md)
    python -m scripts.experiments.s9_competitors --pvals    # every association with p < 0.05 (OUT/exploratory_pvalues.md)

Outputs in ``OUT`` (default
``data/derived/swissbeatsnet_250hz/analysis/r9_competitors``):
``competitors_analysis.json`` (every number, per entry and per feature) and
``competitors_registry.json`` (the registered statistics; input of
``register_analysis from-json``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402

ENTRIES_JSON = REPO_ROOT / "data" / "external" / "cinc2025_entries.json"
OUT = Path("data/derived/swissbeatsnet_250hz/analysis/r9_competitors")
OURS_MODEL = "published_SwissBeatsNet"
COHORTS = ("REDS-II", "SaMi-Trop_3", "ELSA-Brasil")
METRICS = ("tpr_at_5", "auroc")
#: Ranked entries left out of the method-feature analysis, with the reason stated in their own paper.
EXCLUDED_FROM_METHODS = {
    "ECGenius": "paper describes CardioRAG; the ranked entry ('D-Net') is not described",
    "CHA-CruzControl": "official score is an all-negative submission bug (paper)",
}
N_PERM = 100_000

#: Binary method features: name -> (function of the JSON method dict -> True/False/None, description).
FEATURES: dict[str, tuple[Any, str]] = {
    "pretrained_encoder": (lambda m: None if m["pretraining"] is None else m["pretraining"] in ("ssl", "supervised"),
                           "encoder pretrained before Chagas training (self-supervised or supervised)"),
    "ssl_pretraining": (lambda m: None if m["pretraining"] is None else m["pretraining"] == "ssl",
                        "self-supervised pretraining"),
    "external_data": (lambda m: m["external_data"], "any data beyond the three Challenge corpora at any stage"),
    "demographics": (lambda m: m["demographics_input"], "age and/or sex as model input"),
    "ensemble": (lambda m: None if m["ensemble_size"] is None and m["ensemble_type"] is None
                 else (m["ensemble_type"] not in (None, "none")) or (m["ensemble_size"] or 1) > 1,
                 "more than one model averaged or stacked at inference"),
    "label_noise_handling": (lambda m: None if not m["label_handling"]
                             else any(t not in ("none",) for t in m["label_handling"]),
                             "any label-reliability treatment (soft or smoothed labels, source weighting, relabelling, ...)"),
    "soft_labels": (lambda m: None if not m["label_handling"] else any(
        t in ("soft_or_smoothed_code15", "patient_vote_soft", "clinical_soft_negatives") for t in m["label_handling"]),
        "soft or smoothed labels"),
    "metric_aligned_loss": (lambda m: m["metric_aligned_loss"], "a loss term aimed at the top of the ranking"),
    "ptbxl_excluded": (lambda m: None if m["uses_ptbxl"] is None else not m["uses_ptbxl"], "PTB-XL not used in training"),
    "domain_adversarial": (lambda m: m["domain_adversarial"], "domain-adversarial training"),
    "frozen_encoder": (lambda m: None if m["encoder_regime"] is None else m["encoder_regime"] == "frozen",
                       "pretrained encoder kept frozen"),
    "handcrafted_features": (lambda m: None if m["family"] == "unknown" else m["family"] == "features_ml",
                             "hand-crafted features with a classical learner"),
}
#: Outcomes: name -> (eval_set, metric, split).
OUTCOMES = {
    "mean_score": ("ranked_test_score", "tpr_at_5"),
    "reds_tpr": ("REDS-II", "tpr_at_5"),
    "sami3_tpr": ("SaMi-Trop_3", "tpr_at_5"),
    "elsa_tpr": ("ELSA-Brasil", "tpr_at_5"),
    "elsa_auroc": ("ELSA-Brasil", "auroc"),
}
#: Feature x outcome pairs registered (the rest stay in the output file).
REGISTERED_OUTCOMES = ("mean_score", "elsa_tpr", "elsa_auroc")


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def _rank_from_notes(notes: str) -> Optional[int]:
    m = re.search(r"rank=(\S+)", notes or "")
    if not m or m.group(1) in ("unranked", "#N/A", "nan"):
        return None
    try:
        return int(float(m.group(1)))
    except ValueError:
        return None


def _team_from_notes(notes: str) -> str:
    m = re.search(r"team=(.*?) submission=", notes or "")
    return m.group(1) if m else ""


def load_published(registry_path: Optional[Path] = None) -> pd.DataFrame:
    """One row per scored entry: test-set Challenge score and AUROC per cohort, the ranked mean, rank, team."""
    recs: dict[str, dict[str, Any]] = {}
    for row in R.read(registry_path):
        if row.get("objective") != "external_published" or row.get("split") != "external_test":
            continue
        r = recs.setdefault(row["model"], dict(model=row["model"], run_id=row["run_id"],
                                               team=_team_from_notes(row.get("notes", "")),
                                               rank=_rank_from_notes(row.get("notes", ""))))
        if row["eval_set"] == "ranked_test_score":
            r["mean_score"] = float(row["value"])
        elif row["eval_set"] in COHORTS and row["metric"] in METRICS:
            r[f"{row['metric']}_{row['eval_set']}"] = float(row["value"])
    df = pd.DataFrame(list(recs.values()))
    if df.empty:
        raise RuntimeError("no external_published rows in the registry; run scripts.paper.ingest_published first")
    df["ranked"] = df["rank"].notna()
    return df.sort_values(["ranked", "mean_score"], ascending=[False, False]).reset_index(drop=True)


def load_entries(path: Path = ENTRIES_JSON) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def join(pub: pd.DataFrame, doc: dict[str, Any]) -> pd.DataFrame:
    """Attach the JSON method features to the published rows (left join on ``registry_model``)."""
    by_model = {e["registry_model"]: e for e in doc["entries"]}
    rows = []
    for _, r in pub.iterrows():
        e = by_model.get(r["model"])
        rec = r.to_dict()
        rec["has_record"] = e is not None
        rec["described"] = bool(e and e.get("ranked_entry_described", True))
        for f, (fn, _) in FEATURES.items():
            rec[f] = None if e is None else fn(e["method"])
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def prob_superiority(labels: np.ndarray, scores: np.ndarray) -> float:
    """P(score of a feature entry > score of a non-feature entry) + 0.5 P(tie), via src.eval.metrics.auroc."""
    return float(M.auroc(labels.astype(float), scores.astype(float)))


def permutation_p(labels: np.ndarray, scores: np.ndarray, n_perm: int = N_PERM, seed: int = 0) -> float:
    """Two-sided permutation p-value of |P(sup) - 0.5| under random relabelling (group sizes fixed)."""
    rng = np.random.default_rng(seed)
    obs = abs(prob_superiority(labels, scores) - 0.5)
    n1 = int(labels.sum())
    n = labels.size
    # rank-based AUROC: vectorised over permutations
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    n0 = n - n1
    idx = np.argsort(rng.random((n_perm, n)), axis=1)[:, :n1]
    r1 = ranks[idx].sum(axis=1)
    au = (r1 - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float((np.sum(np.abs(au - 0.5) >= obs - 1e-12) + 1) / (n_perm + 1))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    keys = sorted(pvals, key=pvals.get)
    m = len(keys)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def ours_position(df: pd.DataFrame) -> dict[str, Any]:
    ours = df[df["model"] == OURS_MODEL]
    if ours.empty:
        raise RuntimeError(f"{OURS_MODEL} missing from the published rows")
    o = ours.iloc[0]
    res = {}
    for frame, d in (("scored", df), ("ranked", df[df["ranked"]])):
        for c in COHORTS:
            for m in METRICS:
                col = f"{m}_{c}"
                above = int((d[col] > o[col]).sum())
                ties = int((d[col] == o[col]).sum()) - 1
                res[f"{frame}|{col}"] = dict(value=float(o[col]), entries_above=above, ties=ties, rank=above + 1,
                                             n=int(len(d)))
        res[f"{frame}|mean_score"] = dict(value=float(o["mean_score"]), entries_above=int((d["mean_score"] > o["mean_score"]).sum()),
                                          ties=int((d["mean_score"] == o["mean_score"]).sum()) - 1, n=int(len(d)))
    return res


def feature_analysis(df: pd.DataFrame, frame: str = "all") -> dict[str, Any]:
    """Probability of superiority of each feature on each outcome over the analysable ranked entries.

    ``frame`` 'all' = :func:`method_frame`; 'deep' = the same without hand-crafted-feature entries, so that
    "pretrained encoder" is compared with other deep networks only.
    """
    d = method_frame(df) if frame == "all" else deep_frame(df)
    out: dict[str, Any] = {}
    pvals: dict[str, dict[str, float]] = {o: {} for o in OUTCOMES}
    for f in FEATURES:
        sub = d[d[f].notna()]
        lab = sub[f].astype(bool).to_numpy()
        n1, n0 = int(lab.sum()), int((~lab).sum())
        entry = dict(n_with=n1, n_without=n0, teams_with=sub.loc[lab, "team"].tolist(), outcomes={})
        for o, (es, mt) in OUTCOMES.items():
            col = "mean_score" if es == "ranked_test_score" else f"{mt}_{es}"
            s = sub[col].to_numpy(dtype=float)
            if n1 < 2 or n0 < 2:
                entry["outcomes"][o] = dict(skipped="fewer than two entries in a group")
                continue
            ps = prob_superiority(lab, s)
            p = permutation_p(lab, s)
            pvals[o][f] = p
            entry["outcomes"][o] = dict(prob_superiority=ps, median_with=float(np.median(s[lab])),
                                        median_without=float(np.median(s[~lab])), p_perm=p)
        out[f] = entry
    for o in OUTCOMES:
        adj = holm(pvals[o]) if pvals[o] else {}
        for f, p in adj.items():
            out[f]["outcomes"][o]["p_holm_within_outcome"] = p
    return out


def method_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ranked entries with a JSON record, a described ranked model, and no declared submission failure."""
    d = df[df["ranked"] & df["has_record"]].copy()
    d = d[~d["team"].isin(EXCLUDED_FROM_METHODS)]
    return d.reset_index(drop=True)


def deep_frame(df: pd.DataFrame) -> pd.DataFrame:
    """:func:`method_frame` restricted to deep networks (hand-crafted-feature entries removed)."""
    d = method_frame(df)
    return d[d["handcrafted_features"] == False].reset_index(drop=True)  # noqa: E712


def exploratory(df: pd.DataFrame) -> dict[str, Any]:
    from scipy import stats
    ranked = df[df["ranked"]]
    sp = {}
    for frame, d in (("ranked", ranked), ("scored", df)):
        for i, a in enumerate(COHORTS):
            for b in COHORTS[i + 1:]:
                for m in METRICS:
                    rho = stats.spearmanr(d[f"{m}_{a}"], d[f"{m}_{b}"])[0]
                    sp[f"{frame}|{m}|{a}~{b}"] = float(rho)
    dm = method_frame(df)
    top10 = dm[dm["rank"] <= 10]
    comp = {}
    for f in FEATURES:
        t = top10[f].dropna().astype(bool)
        r = dm.drop(top10.index)[f].dropna().astype(bool)
        comp[f] = dict(top10_with=int(t.sum()), top10_known=int(t.size), rest_with=int(r.sum()), rest_known=int(r.size),
                       top10_teams_with=top10.loc[top10[f] == True, "team"].tolist())  # noqa: E712
    # post hoc (added after the first analysis; never registered): duration-invariant inputs, deep networks only
    by_model = {e["registry_model"]: e for e in load_entries()["entries"]}
    deep = deep_frame(df).copy()
    deep["duration_invariant"] = [by_model[m]["method"].get("duration_invariant_input") for m in deep["model"]]
    sub = deep[deep["duration_invariant"].notna()]
    lab = sub["duration_invariant"].astype(bool).to_numpy()
    post_hoc = dict(n_with=int(lab.sum()), n_without=int((~lab).sum()), teams_with=sub.loc[lab, "team"].tolist(),
                    note="post hoc feature, hypothesis-generating only; not registered")
    for o, (es, mt) in OUTCOMES.items():
        col = "mean_score" if es == "ranked_test_score" else f"{mt}_{es}"
        v = sub[col].to_numpy(dtype=float)
        post_hoc[o] = dict(prob_superiority=prob_superiority(lab, v), p_perm=permutation_p(lab, v),
                           median_with=float(np.median(v[lab])), median_without=float(np.median(v[~lab])))
    return dict(spearman=sp, top10_composition=comp, top10_teams=top10["team"].tolist(),
                post_hoc_duration_invariant_input=post_hoc)


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------


def register(df: pd.DataFrame, out_dir: Path, *, dry_run: bool, registry_path: Optional[Path] = None,
             n_bootstrap: int = M.N_BOOTSTRAP) -> dict:
    """Register the statistics (``n_bootstrap`` below 1000 is for tests only: use it with ``dry_run``)."""
    from scripts.experiments.register_analysis import Analysis
    if n_bootstrap != M.N_BOOTSTRAP and not dry_run:
        raise ValueError("registered statistics use the default 1000x bootstrap (rule 5)")
    an = Analysis("competitors", "leaderboard_methods", script=__file__, split="external_test",
                  dry_run=dry_run, registry_path=registry_path, n_bootstrap=n_bootstrap,
                  params={"inputs": ["registry rows task=external_published (D-044/D-045)",
                                     "data/external/cinc2025_entries.json"],
                          "entries_json_sha256": _sha256(ENTRIES_JSON),
                          "excluded_from_methods": EXCLUDED_FROM_METHODS,
                          "features": {k: v[1] for k, v in FEATURES.items()},
                          "outcomes": {k: list(v) for k, v in OUTCOMES.items()},
                          "registered_outcomes": list(REGISTERED_OUTCOMES)})
    src = ("source=registry rows task=external_published (organisers' results file, D-045) joined with "
           "data/external/cinc2025_entries.json; derived by scripts/experiments/s9_competitors.py; "
           f"every value in {out_dir / 'competitors_analysis.json'}")
    ranked = df[df["ranked"]]
    # 1. field medians per cohort, bootstrap over entries
    for frame, d in (("ranked", ranked), ("scored", df)):
        an.describe(f"cmp_entries_{frame}", "count", np.ones(len(d), dtype=bool), notes=src)
        an.describe(f"cmp_mean_score_median_{frame}", "median", d["mean_score"].to_numpy(),
                    notes=src + "; ranked test score = mean of the three cohort scores; interval = bootstrap over entries")
        for c in COHORTS:
            for m in METRICS:
                an.describe(f"cmp_{m}_median_{c}_{frame}", "median", d[f"{m}_{c}"].to_numpy(),
                            notes=src + "; interval = bootstrap over entries")
                an.describe(f"cmp_{m}_max_{c}_{frame}", "q100", d[f"{m}_{c}"].to_numpy(),
                            notes=src + "; field best (q100 = maximum); interval = bootstrap over entries")
    # 2. where 2813 stood (exact counts)
    ours = df[df["model"] == OURS_MODEL].iloc[0]
    for frame, d in (("ranked", ranked), ("scored", df)):
        for c in COHORTS:
            for m in METRICS:
                col = f"{m}_{c}"
                an.describe(f"cmp_entries_above_2813_{col}_{frame}", "count", (d[col] > ours[col]).to_numpy(),
                            notes=src + f"; entries strictly above 2813 ({ours[col]:.3f}); 2813 rank = count + 1")
    # 3. method features (ranked, described, no declared bug); 'deep' drops hand-crafted-feature entries
    for prefix, dm, what in (("cmp", method_frame(df), "ranked entries analysed for method features"),
                             ("cmp_deep", deep_frame(df), "deep-network ranked entries (hand-crafted-feature entries removed)")):
        an.describe(f"{prefix}_method_entries", "count", np.ones(len(dm), dtype=bool),
                    notes=src + f"; {what}; excluded: "
                    + "; ".join(f"{k} ({v})" for k, v in EXCLUDED_FROM_METHODS.items()))
        for f, (_, desc) in FEATURES.items():
            if prefix == "cmp_deep" and f == "handcrafted_features":
                continue
            sub = dm[dm[f].notna()]
            lab = sub[f].astype(bool).to_numpy()
            if lab.sum() < 2 or (~lab).sum() < 2:
                continue
            an.describe(f"{prefix}_feat_{f}_n_with", "count", lab, notes=src + f"; {what}; feature: {desc}")
            for o in REGISTERED_OUTCOMES:
                es, mt = OUTCOMES[o]
                col = "mean_score" if es == "ranked_test_score" else f"{mt}_{es}"
                s = sub[col].to_numpy(dtype=float)
                an.metric(f"{prefix}_feat_{f}_psup_{o}", "auroc", lab.astype(int), s,
                          notes=(src + f"; {what}; feature: {desc}; outcome: {o} ({es} {mt}); value = probability that "
                                 "an entry with the feature outscores one without it (Mann-Whitney common-language "
                                 "effect size, computed as AUROC with feature as label, ties 1/2); exploratory, small groups"))
                an.describe(f"{prefix}_feat_{f}_median_with_{o}", "median", s[lab],
                            notes=src + f"; {what}; feature: {desc}; outcome: {o}")
                an.describe(f"{prefix}_feat_{f}_median_without_{o}", "median", s[~lab],
                            notes=src + f"; {what}; feature: {desc}; outcome: {o}")
    an.write_json(out_dir / "competitors_registry.json")
    an.report()
    return an.counts()


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyse(registry_path: Optional[Path] = None, entries_path: Path = ENTRIES_JSON) -> tuple[pd.DataFrame, dict]:
    pub = load_published(registry_path)
    doc = load_entries(entries_path)
    df = join(pub, doc)
    ranked = df[df["ranked"]]
    summary = dict(
        n_scored=int(len(df)), n_ranked=int(len(ranked)),
        ranked_without_record=df.loc[df["ranked"] & ~df["has_record"], "team"].tolist(),
        medians={f"{frame}|{col}": float(d[col].median())
                 for frame, d in (("ranked", ranked), ("scored", df))
                 for col in ["mean_score"] + [f"{m}_{c}" for c in COHORTS for m in METRICS]},
        maxima={f"{frame}|{col}": float(d[col].max())
                for frame, d in (("ranked", ranked), ("scored", df))
                for col in [f"{m}_{c}" for c in COHORTS for m in METRICS]},
        ours=ours_position(df),
        features=feature_analysis(df),
        features_deep=feature_analysis(df, "deep"),
        n_deep_entries=int(len(deep_frame(df))),
        exploratory=exploratory(df),
        excluded_from_methods=EXCLUDED_FROM_METHODS,
        n_method_entries=int(len(method_frame(df))),
    )
    return df, summary


def markdown_table(df: pd.DataFrame, doc: dict[str, Any]) -> str:
    """Per-entry Markdown table (scores from the registry rows, methods from the JSON) for the R9 note."""
    by = {e["registry_model"]: e for e in doc["entries"]}

    def pre(m):
        if m["pretraining"] is None:
            return "?"
        if m["pretraining"] == "none":
            return "none"
        return {"ssl": "SSL", "supervised": "sup."}[m["pretraining"]] + ": " + (m["foundation_model"] or "").split(" (")[0]

    def yn(v):
        return "?" if v is None else ("yes" if v else "no")

    lines = ["| Rank | Team (CinC id) | Mean | REDS-II TPR / AUROC | SaMi-Trop 3 TPR / AUROC | ELSA-Brasil TPR / AUROC "
             "| Family | Pretraining | Encoder | Age/sex | Ensemble | Label handling |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        e = by.get(r["model"])
        if e is None:
            continue
        m = e["method"]
        if m["ensemble_type"] is None:
            ens = "?"
        elif m["ensemble_type"] == "none":
            ens = "1"
        else:
            ens = f"{m['ensemble_size'] if m['ensemble_size'] is not None else 'n'} ({m['ensemble_type']})"
        lh = "?" if not m["label_handling"] else (", ".join(t for t in m["label_handling"] if t != "none") or "none")
        rk = int(r["rank"]) if r["ranked"] else "unr."
        cells = [str(rk), f"{e['team']} ({e['cinc_id']:03d})", f"{r['mean_score']:.3f}"]
        cells += [f"{r[f'tpr_at_5_{c}']:.3f} / {r[f'auroc_{c}']:.3f}" for c in COHORTS]
        cells += [m["family"], pre(m), m["encoder_regime"] or "?", yn(m["demographics_input"]), ens, lh]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def pvalue_table(summary: dict[str, Any], alpha: float = 0.05) -> str:
    """Markdown table of every feature x outcome pair, in both frames, with an unadjusted permutation p < ``alpha``.

    Complete by construction (every outcome, registered or not, both frames), so that the exploratory
    associations a note reports are not a selection. Values come from ``analyse()`` (the analysis file).
    """
    lines = ["| Frame | Feature | Outcome | Registered outcome | n with / without | P(sup) | Median with / without "
             "| p (perm.) | p (Holm within outcome) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for frame, key in (("all", "features"), ("deep", "features_deep")):
        for f, e in summary[key].items():
            for o, v in e["outcomes"].items():
                if "p_perm" not in v or v["p_perm"] >= alpha:
                    continue
                lines.append(f"| {frame} | {f} | {o} | {'yes' if o in REGISTERED_OUTCOMES else 'no'} "
                             f"| {e['n_with']} / {e['n_without']} | {v['prob_superiority']:.3f} "
                             f"| {v['median_with']:.3f} / {v['median_without']:.3f} | {v['p_perm']:.4f} "
                             f"| {v['p_holm_within_outcome']:.3f} |")
    n_tests = sum(1 for key in ("features", "features_deep") for e in summary[key].values()
                  for v in e["outcomes"].values() if "p_perm" in v)
    return "\n".join(lines) + f"\n\n{len(lines) - 2} of {n_tests} feature x outcome tests (both frames) have p < {alpha}.\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--register", action="store_true", help="append the statistics (default: dry run)")
    ap.add_argument("--registry", type=Path, default=None)
    ap.add_argument("--table", action="store_true", help="only write the per-entry Markdown table (OUT/table.md)")
    ap.add_argument("--pvals", action="store_true",
                    help="only write the table of every exploratory association with p < 0.05 "
                         "(OUT/exploratory_pvalues.md), from OUT/competitors_analysis.json")
    a = ap.parse_args(argv)
    if a.pvals:
        summary = json.loads((a.out / "competitors_analysis.json").read_text())["summary"]
        (a.out / "exploratory_pvalues.md").write_text(pvalue_table(summary))
        print(a.out / "exploratory_pvalues.md")
        return 0
    if a.table:
        df = join(load_published(a.registry), load_entries())
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "table.md").write_text(markdown_table(df, load_entries()))
        print(a.out / "table.md")
        return 0
    df, s = analyse(a.registry)
    a.out.mkdir(parents=True, exist_ok=True)
    payload = dict(summary=s, per_entry=json.loads(df.to_json(orient="records")))
    (a.out / "competitors_analysis.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k not in ("features", "features_deep", "ours", "exploratory")}, indent=1)[:3000])
    for frame in ("features", "features_deep"):
        print("==", frame)
        for f, e in s[frame].items():
            o = e["outcomes"].get("mean_score", {})
            el = e["outcomes"].get("elsa_tpr", {})
            ea = e["outcomes"].get("elsa_auroc", {})
            print(f"{f:22s} n={e['n_with']:2d}/{e['n_without']:2d} "
                  f"mean: Psup={o.get('prob_superiority', float('nan')):.2f} p={o.get('p_perm', float('nan')):.3f} "
                  f"med {o.get('median_with', float('nan')):.3f}/{o.get('median_without', float('nan')):.3f} "
                  f"| elsa: Psup={el.get('prob_superiority', float('nan')):.2f} p={el.get('p_perm', float('nan')):.3f} "
                  f"| elsaAUC Psup={ea.get('prob_superiority', float('nan')):.2f}")
    print(register(df, a.out, dry_run=not a.register, registry_path=a.registry))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
