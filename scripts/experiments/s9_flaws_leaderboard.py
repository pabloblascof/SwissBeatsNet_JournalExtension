"""S9.flaws -- what the published 2025 leaderboard says about the Challenge's evaluation design.

R13 (flaws and outlook), part 2. Every input is a published number: the
organisers' results file (``data/external/challenge_2025_results.tsv``, the
file D-045 ingested) and the cohort construction counts of Reyna et al.
(arXiv:2510.02202; 02_DATA.md section 11; R8 section 1.1). Nothing here reads
our data or our models. The arithmetic is exact or a standard large-sample
approximation, each stated where it is used.

Quantities (per scored entry, then summarised over entries):

* ``top5_budget`` -- ``int(0.05 * N)``, as the organisers' ``compute_challenge_score``.
* REDS-II test / SaMi-Trop 3: negative *records* inside the top-5% budget,
  ``budget - TPR * n_pos``, and the number of *original* negatives they amount
  to if the copies of one negative score alike, ``(budget - TP) / copies``
  (REDS-II test 48 copies, SaMi-Trop 3 19; R8 section 1.1).
* ELSA-Brasil (no replication, one record per patient): the one-sided
  hypergeometric p of the observed true positives under a random ranking
  (N = 13,739, K = 280, n = 686), and the one-sided z of AUROC against 0.5 with
  the Mann-Whitney null variance ``(n1 + n0 + 1) / (12 n1 n0)``.
* REDS-II validation -> test change (the only cohort scored twice).
* The share of the between-entry variance of the ranked mean carried by each
  cohort, ``cov(score_c / 3, mean) / var(mean)`` (the shares sum to 1).
* Reliability of the ELSA-Brasil score across ranked entries,
  ``1 - mean(p(1-p)/280) / var(score)``: the binomial sampling variance of the
  positives' detection over the observed between-entry variance (the threshold,
  set by 13,459 negatives, is treated as fixed).
* Base rates of the registered predictions (REGISTRATION_v2 section 7) among
  other entries: P-1 (ELSA lowest TPR@5% and ELSA AUROC < 0.60) and the P-2
  window (every cohort within 0.05 of 2813 and the mean within 0.03).
* An age-only ranking of ELSA-Brasil from its published class means and SDs
  (Jidling et al. 2023, Table 2, via R8 section 1.1): normal approximation,
  continuous and on integer ages with random tie-breaking, optionally
  truncated to the cohort's 35-74 y window. Exploratory, not registered
  (12_S4C file section 8: a calculation from summary statistics).

    python -m scripts.experiments.s9_flaws_leaderboard [--register]

Writes ``<out>/leaderboard_design.json`` (every number, per entry) and
``<out>/leaderboard_registry.json`` (the registered statistics). Registered
statistics use ``model='dataset'`` with split ``external_test`` (or
``external_validation``): the "corpus" is the published results table, and
intervals bootstrap over entries.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TSV = REPO_ROOT / "data/external/challenge_2025_results.tsv"
OUT = Path("data/derived/swissbeatsnet_250hz/analysis/s9_flaws")
OURS = "SwissBeatsNet"

#: Construction of the hidden cohorts (Reyna et al.; 02_DATA.md section 11; R8 section 1.1).
COHORTS = {
    "REDS-II val": dict(N=37779, n_pos=778, copies=58, col="REDS-II validation set"),
    "REDS-II": dict(N=13720, n_pos=280, copies=48, col="REDS-II test set"),
    "SaMi-Trop 3": dict(N=53444, n_pos=1101, copies=19, col="SaMi-Trop 3 test set"),
    "ELSA-Brasil": dict(N=13739, n_pos=280, copies=1, col="ELSA-Brasil test set"),
}
TEST = ("REDS-II", "SaMi-Trop 3", "ELSA-Brasil")
#: ELSA-Brasil age by serostatus (Jidling et al. 2023 Table 2, via R8 section 1.1 [V]).
ELSA_AGE = dict(neg_mean=52.1, neg_sd=9.2, pos_mean=57.4, pos_sd=9.1, lo=35, hi=74)


def budget(n: int, fraction: float = 0.05) -> int:
    """Top-5% capacity exactly as the organisers' scorer: ``int(fraction * N)``."""
    return int(fraction * n)


def load(tsv: Path = TSV) -> pd.DataFrame:
    """One row per entry with a test score on every cohort; ``ranked`` marks the official ranking."""
    d = pd.read_csv(tsv, sep="\t")
    out = pd.DataFrame({"team": d["Team Name"], "rank": d["Rank"], "ranked_score": d["Challenge score (test set)"]})
    for name, c in COHORTS.items():
        out[f"tpr_{name}"] = pd.to_numeric(d[f"Challenge score ({c['col']})"], errors="coerce")
        out[f"auroc_{name}"] = pd.to_numeric(d[f"AUROC ({c['col']})"], errors="coerce")
    out["ranked"] = out["rank"].notna()
    out = out[out[[f"tpr_{c}" for c in TEST]].notna().all(axis=1)].reset_index(drop=True)
    out["mean3"] = out[[f"tpr_{c}" for c in TEST]].mean(axis=1)
    return out


def negatives_in_budget(tpr: float, cohort: str) -> tuple[float, float]:
    """(negative records in the top-5% budget, the originals they amount to if copies score alike)."""
    c = COHORTS[cohort]
    tp = tpr * c["n_pos"]
    neg = budget(c["N"]) - tp
    return neg, neg / c["copies"]


def elsa_hypergeom_p(tpr: float) -> float:
    """One-sided P(TP >= observed) under a random ranking of ELSA-Brasil."""
    c = COHORTS["ELSA-Brasil"]
    tp = int(round(tpr * c["n_pos"]))
    return float(stats.hypergeom.sf(tp - 1, c["N"], c["n_pos"], budget(c["N"])))


def auroc_null_z(auroc: float, n1: int, n0: int) -> float:
    """z of AUROC against 0.5 with the Mann-Whitney null variance (no ties)."""
    se0 = math.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0))
    return (auroc - 0.5) / se0


def variance_shares(df: pd.DataFrame) -> dict[str, float]:
    """Share of var(mean) carried by each cohort: cov(score_c / 3, mean) / var(mean); sums to 1."""
    m = df["mean3"].to_numpy()
    v = np.var(m, ddof=1)
    return {c: float(np.cov(df[f"tpr_{c}"].to_numpy() / len(TEST), m, ddof=1)[0, 1] / v) for c in TEST}


def elsa_reliability(df: pd.DataFrame) -> dict[str, float]:
    """Binomial sampling variance of the ELSA score vs its between-entry variance."""
    p = df["tpr_ELSA-Brasil"].to_numpy()
    samp = p * (1 - p) / COHORTS["ELSA-Brasil"]["n_pos"]
    obs = np.var(p, ddof=1)
    return dict(sampling_var_mean=float(samp.mean()), between_entry_var=float(obs),
                sampling_sd_mean=float(np.sqrt(samp.mean())), between_entry_sd=float(np.sqrt(obs)),
                reliability=float(1 - samp.mean() / obs))


def p1_holds(row: pd.Series) -> bool:
    """REGISTRATION_v2 P-1 as drafted before the tag: ELSA TPR@5% below both other cohorts and
    ELSA AUROC < 0.60. Superseded by ``p1_frozen_holds`` (D-099)."""
    e = row["tpr_ELSA-Brasil"]
    return bool(e < min(row["tpr_REDS-II"], row["tpr_SaMi-Trop 3"]) and row["auroc_ELSA-Brasil"] < 0.60)


def p1_frozen_holds(row: pd.Series) -> bool:
    """REGISTRATION_v2 P-1 as frozen at the registration-v2 tag (D-099): the drafted P-1 plus
    ELSA AUROC below both other cohorts, i.e. ``p1_holds`` and ``c1_holds`` together."""
    return p1_holds(row) and c1_holds(row)


def c1_holds(row: pd.Series) -> bool:
    """REGISTRATION_v2 C1: ELSA lowest of three on TPR@5% and on AUROC."""
    return bool(row["tpr_ELSA-Brasil"] < min(row["tpr_REDS-II"], row["tpr_SaMi-Trop 3"])
                and row["auroc_ELSA-Brasil"] < min(row["auroc_REDS-II"], row["auroc_SaMi-Trop 3"]))


def p2_window(row: pd.Series, ref: pd.Series, tol: float = 0.05, tol_mean: float = 0.03) -> bool:
    """REGISTRATION_v2 P-2 window around ``ref`` (2813's published scores)."""
    ok = all(abs(row[f"tpr_{c}"] - ref[f"tpr_{c}"]) <= tol + 1e-9 for c in TEST)
    return bool(ok and abs(row["mean3"] - ref["mean3"]) <= tol_mean + 1e-9)


# --------------------------------------------------------------------------
# Age-only ranking of ELSA-Brasil from published summary statistics
# --------------------------------------------------------------------------

def _solve_threshold(s_pos, s_neg, prev: float, frac: float = 0.05) -> float:
    lo, hi = 0.0, 150.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if prev * s_pos(mid) + (1 - prev) * s_neg(mid) > frac:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def age_only_continuous(a: dict = ELSA_AGE, prev: float = 280 / 13739) -> dict[str, float]:
    """AUROC and expected TPR@5% of ranking by age, both classes normal."""
    d = a["pos_mean"] - a["neg_mean"]
    auroc = stats.norm.cdf(d / math.hypot(a["pos_sd"], a["neg_sd"]))
    sp = lambda t: stats.norm.sf(t, a["pos_mean"], a["pos_sd"])
    sn = lambda t: stats.norm.sf(t, a["neg_mean"], a["neg_sd"])
    t = _solve_threshold(sp, sn, prev)
    return dict(auroc=float(auroc), tpr_at_5=float(sp(t)), threshold_age=float(t))


def _integer_pmf(mean: float, sd: float, lo: int, hi: int, truncate: bool) -> tuple[np.ndarray, np.ndarray]:
    ages = np.arange(0, 121)
    p = stats.norm.cdf(ages + 0.5, mean, sd) - stats.norm.cdf(ages - 0.5, mean, sd)
    if truncate:
        p = np.where((ages >= lo) & (ages <= hi), p, 0.0)
    return ages, p / p.sum()


def age_only_integer(a: dict = ELSA_AGE, prev: float = 280 / 13739, truncate: bool = True) -> dict[str, float]:
    """Integer ages, ties broken at random (expected credit, as the organisers' scorer), optional 35-74 window."""
    ages, pp = _integer_pmf(a["pos_mean"], a["pos_sd"], a["lo"], a["hi"], truncate)
    _, pn = _integer_pmf(a["neg_mean"], a["neg_sd"], a["lo"], a["hi"], truncate)
    mass = prev * pp + (1 - prev) * pn                     # share of the cohort at each age
    order = ages[::-1]                                       # oldest first
    cum, tpr = 0.0, 0.0
    for age in order:
        m = mass[age]
        if m <= 0:
            continue
        take = min(1.0, max(0.0, (0.05 - cum) / m))       # fraction of this tie block inside the budget
        tpr += take * pp[age]
        cum += m
        if cum >= 0.05:
            break
    # AUROC with ties counted 1/2
    cdf_n = np.cumsum(pn) - pn
    auroc = float(np.sum(pp * (cdf_n + 0.5 * pn)))
    return dict(auroc=auroc, tpr_at_5=float(tpr), truncated=bool(truncate))


# --------------------------------------------------------------------------

def per_entry(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ("REDS-II", "SaMi-Trop 3"):
        nb = out[f"tpr_{c}"].map(lambda t, c=c: negatives_in_budget(t, c))
        out[f"neg_records_in_budget_{c}"] = [x[0] for x in nb]
        out[f"neg_originals_in_budget_{c}"] = [x[1] for x in nb]
    e = COHORTS["ELSA-Brasil"]
    out["elsa_tp"] = (out["tpr_ELSA-Brasil"] * e["n_pos"]).round().astype(int)
    out["elsa_hypergeom_p"] = out["tpr_ELSA-Brasil"].map(elsa_hypergeom_p)
    out["elsa_tpr_above_chance"] = out["elsa_hypergeom_p"] < 0.05
    out["elsa_auroc_z"] = out["auroc_ELSA-Brasil"].map(lambda a: auroc_null_z(a, e["n_pos"], e["N"] - e["n_pos"]))
    out["elsa_auroc_above_chance"] = out["elsa_auroc_z"] > stats.norm.ppf(0.95)
    out["reds_test_minus_val"] = out["tpr_REDS-II"] - out["tpr_REDS-II val"]
    out["p1_holds"] = out.apply(p1_holds, axis=1)
    out["c1_holds"] = out.apply(c1_holds, axis=1)
    out["p1_frozen_holds"] = out.apply(p1_frozen_holds, axis=1)
    ref = out.loc[out["team"] == OURS].iloc[0]
    out["p2_window_2813"] = out.apply(lambda r: p2_window(r, ref), axis=1)
    return out


def summary(pe: pd.DataFrame) -> dict:
    ranked = pe[pe["ranked"]]
    ours = pe.loc[pe["team"] == OURS].iloc[0]
    vt = pe.dropna(subset=["reds_test_minus_val"])
    vt_r = vt[vt["ranked"]]

    def val_test(d: pd.DataFrame) -> dict:
        x, y = d["tpr_REDS-II val"].to_numpy(), d["tpr_REDS-II"].to_numpy()
        diff = y - x
        slope, intercept = np.polyfit(x, y, 1)
        z_ours = (ours["reds_test_minus_val"] - diff.mean()) / diff.std(ddof=1)
        return dict(n=int(len(d)), mean_diff=float(diff.mean()), sd_diff=float(diff.std(ddof=1)),
                    r_val_test=float(np.corrcoef(x, y)[0, 1]),
                    r_val_vs_change=float(np.corrcoef(x, diff)[0, 1]),
                    slope_test_on_val=float(slope), intercept=float(intercept),
                    ours_change=float(ours["reds_test_minus_val"]), ours_z=float(z_ours))

    others = pe[(pe["team"] != OURS)]
    others_r = others[others["ranked"]]
    out = dict(
        n_scored=int(len(pe)), n_ranked=int(pe["ranked"].sum()),
        budgets={c: budget(v["N"]) for c, v in COHORTS.items()},
        ours=dict(
            neg_records_in_budget_reds=float(ours["neg_records_in_budget_REDS-II"]),
            neg_originals_in_budget_reds=float(ours["neg_originals_in_budget_REDS-II"]),
            neg_originals_in_budget_sami=float(ours["neg_originals_in_budget_SaMi-Trop 3"]),
            elsa_tp=int(ours["elsa_tp"]), elsa_hypergeom_p=float(ours["elsa_hypergeom_p"]),
            elsa_auroc_z=float(ours["elsa_auroc_z"]),
            elsa_auroc_p_one_sided=float(stats.norm.sf(ours["elsa_auroc_z"])),
        ),
        granularity=dict(
            reds_tpr_per_positive=1 / 280, reds_tpr_per_original_negative_max=48 / 280,
            sami_tpr_per_original_negative_max=19 / 1101, elsa_tpr_per_positive=1 / 280,
            elsa_random_expected_tp=280 * budget(13739) / 13739,
        ),
        ranked=dict(
            elsa_tpr_above_chance=int(ranked["elsa_tpr_above_chance"].sum()),
            elsa_auroc_above_chance=int(ranked["elsa_auroc_above_chance"].sum()),
            p1_holds=int(ranked["p1_holds"].sum()), c1_holds=int(ranked["c1_holds"].sum()),
            p1_frozen_holds=int(ranked["p1_frozen_holds"].sum()),
            neg_originals_reds_median=float(ranked["neg_originals_in_budget_REDS-II"].median()),
            neg_originals_reds_range=[float(ranked["neg_originals_in_budget_REDS-II"].min()),
                                      float(ranked["neg_originals_in_budget_REDS-II"].max())],
            neg_originals_sami_median=float(ranked["neg_originals_in_budget_SaMi-Trop 3"].median()),
            variance_shares=variance_shares(ranked),
            elsa_reliability=elsa_reliability(ranked),
            spearman={f"{a}|{b}": float(stats.spearmanr(ranked[f"tpr_{a}"], ranked[f"tpr_{b}"])[0])
                      for i, a in enumerate(TEST) for b in TEST[i + 1:]},
        ),
        scored=dict(
            elsa_tpr_above_chance=int(pe["elsa_tpr_above_chance"].sum()),
            elsa_auroc_above_chance=int(pe["elsa_auroc_above_chance"].sum()),
            p1_holds=int(pe["p1_holds"].sum()), c1_holds=int(pe["c1_holds"].sum()),
            p1_frozen_holds=int(pe["p1_frozen_holds"].sum()),
            variance_shares=variance_shares(pe), elsa_reliability=elsa_reliability(pe),
        ),
        p2_window_others=dict(ranked=int(others_r["p2_window_2813"].sum()), n_ranked=int(len(others_r)),
                              scored=int(others["p2_window_2813"].sum()), n_scored=int(len(others))),
        val_test_all=val_test(vt), val_test_ranked=val_test(vt_r),
        age_only=dict(continuous=age_only_continuous(),
                      integer_untruncated=age_only_integer(truncate=False),
                      integer_truncated_35_74=age_only_integer(truncate=True),
                      ranked_entries_below_age_only_tpr=None),
    )
    a = out["age_only"]["integer_truncated_35_74"]["tpr_at_5"]
    out["age_only"]["ranked_entries_below_age_only_tpr"] = int((ranked["tpr_ELSA-Brasil"] < a).sum())
    out["age_only"]["ranked_entries_below_age_only_auroc"] = int(
        (ranked["auroc_ELSA-Brasil"] < out["age_only"]["integer_truncated_35_74"]["auroc"]).sum())
    return out


def register(pe: pd.DataFrame, out_dir: Path, dry_run: bool) -> dict:
    from scripts.experiments.register_analysis import Analysis
    an = Analysis("flaws", "leaderboard_design", script=__file__, split="external_test", dry_run=dry_run,
                  params={"tsv": "data/external/challenge_2025_results.tsv",
                          "cohorts": {k: {kk: vv for kk, vv in v.items() if kk != "col"} for k, v in COHORTS.items()},
                          "chance_test": "one-sided hypergeometric p<0.05 (TPR); AUROC z>1.645 (Mann-Whitney null)"})
    src = ("source=organisers' results file data/external/challenge_2025_results.tsv (D-045); "
           f"derived by scripts/experiments/s9_flaws_leaderboard.py; per-entry values in {out_dir / 'leaderboard_design.json'}; "
           "interval = bootstrap over entries")
    ranked = pe[pe["ranked"]]
    for frame, d in (("ranked", ranked), ("scored", pe)):
        an.describe(f"lb_entries_{frame}", "count", np.ones(len(d), dtype=bool), notes=src)
        an.describe(f"lb_elsa_tpr_above_chance_{frame}", "share", d["elsa_tpr_above_chance"].to_numpy(), notes=src)
        an.describe(f"lb_elsa_auroc_above_chance_{frame}", "share", d["elsa_auroc_above_chance"].to_numpy(), notes=src)
        an.describe(f"lb_p1_holds_{frame}", "share", d["p1_holds"].to_numpy(), notes=src)
        an.describe(f"lb_c1_holds_{frame}", "share", d["c1_holds"].to_numpy(), notes=src)
        an.describe(f"lb_p1_frozen_holds_{frame}", "share", d["p1_frozen_holds"].to_numpy(), notes=src)
        an.describe(f"lb_reds_neg_originals_in_budget_{frame}", "median",
                    d["neg_originals_in_budget_REDS-II"].to_numpy(), notes=src + "; copies of one negative assumed to score alike")
        an.describe(f"lb_sami_neg_originals_in_budget_{frame}", "median",
                    d["neg_originals_in_budget_SaMi-Trop 3"].to_numpy(), notes=src + "; copies of one negative assumed to score alike")
        oth = d[d["team"] != OURS]
        an.describe(f"lb_p2_window_2813_others_{frame}", "share", oth["p2_window_2813"].to_numpy(), notes=src)
        vt = d.dropna(subset=["reds_test_minus_val"])
        an.describe(f"lb_reds_test_minus_val_{frame}", "mean", vt["reds_test_minus_val"].to_numpy(), notes=src)
        an.describe(f"lb_reds_test_minus_val_{frame}", "sd", vt["reds_test_minus_val"].to_numpy(), notes=src)
    an.write_json(out_dir / "leaderboard_registry.json")
    return an.counts()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--register", action="store_true", help="append the statistics (default: dry run)")
    a = ap.parse_args(argv)
    df = load()
    pe = per_entry(df)
    s = summary(pe)
    a.out.mkdir(parents=True, exist_ok=True)
    payload = dict(summary=s, per_entry=json.loads(pe.to_json(orient="records")))
    (a.out / "leaderboard_design.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(s, indent=1))
    print(register(pe, a.out, dry_run=not a.register))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
