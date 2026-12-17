"""S9.headsearch -- register the D-026 A / D-032 head-recipe search read-out (inner folds only).

The search (``scripts/experiments/head_search.py``, grid v1) fitted 43 head recipes on the CinC encoder's cached
features: outer fold 0, inner fold 0 (the whole grid), and 13 of them again on outer fold 1, inner fold 1 (a
confirmation subset chosen on fold 0). Its outputs ``results/experiments/head_search_f{0,1}.csv`` are the current
files for D-032. ``head_search2_f*.csv`` is the later v2 grid (S4.3 / S5.2 / S5.3, demographics on in every cell),
and ``superseded_head_search2_no_p2n/`` is a superseded v2 run; neither is read here.

What the CSV can and cannot support. Every cell is ONE fit (seed 0) on ONE inner fold, read at the epoch that
maximises inner-fold P2 near-normal TPR@5% on that same fold, and the CSV holds point values with no interval
(the search saved no predictions, so no per-cell bootstrap can be made after the fact). A per-cell point value
without an interval cannot be registered (rule 5; ``register_analysis`` omits intervals only for counts). What is
registered instead are statistics OVER CONFIGURATIONS, each computed by ``src.eval.metrics`` through
:meth:`Analysis.describe` with a 1000x percentile bootstrap over configurations (at least
:data:`MIN_CELLS`; with two the interval is their range; fold 1 only ``all`` / ``narrower``, see
:data:`FOLD_FAMILIES`):

    S9.headsearch:cells.<family>                 count   recipes in the family (exact)
    S9.headsearch:delta.<quantity>.<family>      median  recipe minus the anchor recipe (``anchor_ref``, one fit)
                                                         on the same inner fold
    S9.headsearch:narrower.<family>              count   recipes whose P2 gap is narrower than the anchor recipe's
    S9.headsearch:demo.<quantity>                median  with-demographics minus the same recipe without (paired)
    S9.headsearch:demo.p2_gap                    mean    (also; the D-032 figure)
    S9.headsearch:demo.p2_near_normal            q100    largest near-normal change from demographics
    S9.headsearch:demo_pairs / demo_widened      count   pairs / pairs whose gap widened

``<family>``: ``non_linear``, ``lead_attention``, ``concat_mlp``, ``pooled`` (pooled ensemble, no lead contrast),
``pooled_contrast`` (with lead contrast), ``all`` (every recipe without demographics) and ``narrower`` (the recipes
of ``all`` with a narrower gap). ``<quantity>``: ``tpr_at_5``, ``auroc``, ``p2_near_normal``, ``p2_abnormal``,
``p2_gap`` (abnormal minus near-normal TPR@5%, unequalised) and ``worst_group`` (P5), all at the P2-selected epoch.

Row identity: run_id ``analysis_headsearch_d032_v1``, model ``anchor_good_disco`` (the CinC encoder), objective
``none``, split ``outer_fold_<k>_inner<j>``, seed 0 (the search seed). These are selection quantities: the
interval is the spread over recipes, not a sampling interval of any model, and with one seed they do not pass
``paper_ready``'s >=3-seed gate (a statistic of a model's features gets no exemption).

    .venv/bin/python -m scripts.experiments.register_head_search --dry-run
    .venv/bin/python -m scripts.experiments.register_head_search
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.register_analysis import Analysis  # noqa: E402

STREAM = "headsearch"
NAME = "d032_v1"
MODEL = "anchor_good_disco"
CSV_DIR = REPO_ROOT / "results" / "experiments"
CSV_TEMPLATE = "head_search_f{k}.csv"
FOLDS = (0, 1)
REFERENCE = "anchor_ref"
#: (registry key, CSV column at the P2-selected epoch)
QUANTITIES = (("tpr_at_5", "tpr_at_5_at_p2"), ("auroc", "auroc_at_p2"),
              ("p2_near_normal", "p2_near_normal_at_p2"), ("p2_abnormal", "p2_abnormal_at_p2"),
              ("p2_gap", "p2_gap_at_p2"), ("worst_group", "worst_group_at_p2"))
FAMILIES = ("non_linear", "lead_attention", "concat_mlp", "pooled", "pooled_contrast", "all", "narrower")
#: Families registered per outer fold. Fold 1 re-ran a subset of recipes CHOSEN on fold 0, so a per-family
#: breakdown there would describe the selection, not the family: only ``all`` and ``narrower`` are kept.
FOLD_FAMILIES = {0: FAMILIES, 1: ("all", "narrower")}
#: Fewest recipes (or demographic pairs) behind a bootstrapped statistic: one value has no spread, so its
#: bootstrap interval would be a point dressed as an interval. With two, the interval is their range.
MIN_CELLS = 2


def family_of(option: str) -> str | None:
    """Head family of a v1 grid option (``None`` for the reference)."""
    if option == REFERENCE:
        return None
    if option in ("non_linear", "lead_attention", "concat_mlp"):
        return option
    if option.startswith("pool_"):
        return "pooled_contrast" if option.endswith("_contrast") else "pooled"
    raise ValueError(f"unknown head option {option!r}")


def split_of(df: pd.DataFrame) -> str:
    k, j = df["outer_fold"].unique(), df["inner_fold"].unique()
    if len(k) != 1 or len(j) != 1:
        raise ValueError("one CSV must hold one (outer fold, inner fold)")
    return f"outer_fold_{int(k[0])}_inner{int(j[0])}"


def deltas(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(recipes without demographics, with their family and delta vs the reference),
    (demographic pairs: with minus without, per quantity)."""
    if (df["config_id"] == REFERENCE).sum() != 1:
        raise ValueError(f"exactly one {REFERENCE} row expected")
    if df["seed"].nunique() != 1:
        raise ValueError("one search seed expected per CSV")
    ref = df.loc[df["config_id"] == REFERENCE].iloc[0]
    base = df.loc[(df["config_id"] != REFERENCE) & ~df["demographics"].astype(bool)].copy()
    base["family"] = base["option"].map(family_of)
    for key, col in QUANTITIES:
        base[f"d_{key}"] = base[col].astype(float) - float(ref[col])
    by_id = df.set_index("config_id")
    pairs = []
    for cid in df.loc[df["demographics"].astype(bool), "config_id"]:
        twin = cid[: -len("_demo")] if cid.endswith("_demo") else None
        if twin is None or twin not in by_id.index:
            raise ValueError(f"demographics cell {cid!r} has no twin without demographics")
        row = {"config_id": cid}
        for key, col in QUANTITIES:
            row[f"d_{key}"] = float(by_id.loc[cid, col]) - float(by_id.loc[twin, col])
        pairs.append(row)
    return base, pd.DataFrame(pairs)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(csv_dir: Path = CSV_DIR, *, folds=FOLDS, registry_path: Optional[Path] = None,
             dry_run: bool = False, git_sha: Optional[str] = None) -> Analysis:
    paths = {k: csv_dir / CSV_TEMPLATE.format(k=k) for k in folds}
    params = {"csv": {str(k): f"results/experiments/{p.name}" for k, p in paths.items()},
              "csv_sha256": {str(k): _sha256(p) for k, p in paths.items()},
              "reference": REFERENCE, "epoch": "at_p2", "families": list(FAMILIES),
              "quantities": [q for q, _ in QUANTITIES], "unit": "configuration"}
    an = Analysis(STREAM, NAME, script=__file__, params=params, model=MODEL, registry_path=registry_path,
                  dry_run=dry_run, git_sha=git_sha)
    for k, path in paths.items():
        df = pd.read_csv(path)
        split, seed = split_of(df), int(df["seed"].iloc[0])
        base, pairs = deltas(df)
        common = (f"inner-fold selection quantity, not a result: D-026 A / D-032 head-recipe search v1 on the "
                  f"CinC encoder, {split} (outer fold {k} never read), source results/experiments/{path.name}; "
                  f"one fit per recipe (seed {seed}), read at the epoch maximising inner-fold P2 near-normal TPR@5% "
                  "on the same fold (optimistic for longer schedules)")
        fams = {f: base.loc[base["family"] == f] for f in FAMILIES[:5]}
        fams["all"] = base
        fams["narrower"] = base.loc[base["d_p2_gap"] < 0]
        for fam, sub in fams.items():
            if fam not in FOLD_FAMILIES.get(k, FAMILIES) or sub.empty:
                continue
            ids = sub["config_id"].to_numpy()
            an.describe(f"cells.{fam}", "count", ids, split=split, seed=seed,
                        notes=f"{common}; family={fam}; recipes without demographics")
            if fam != "narrower":
                an.describe(f"narrower.{fam}", "count", (sub["d_p2_gap"] < 0).to_numpy(), split=split, seed=seed,
                            notes=f"{common}; family={fam}; recipes whose P2 gap is below the anchor recipe's")
            for key, _ in QUANTITIES if len(sub) >= MIN_CELLS else ():
                an.describe(f"delta.{key}.{fam}", "median", sub[f"d_{key}"].to_numpy(), groups=ids,
                            groups_name="configurations", split=split, seed=seed,
                            notes=f"{common}; family={fam}; recipe minus the anchor recipe ({REFERENCE}, one fit) "
                                  "on the same inner fold")
        if not pairs.empty:
            ids = pairs["config_id"].to_numpy()
            pnote = (f"{common}; demographics (age + sex concatenated, D-028) minus the same recipe without, "
                     "paired within the inner fold")
            an.describe("demo_pairs", "count", ids, split=split, seed=seed, notes=pnote)
            an.describe("demo_widened", "count", (pairs["d_p2_gap"] > 0).to_numpy(), split=split, seed=seed,
                        notes=pnote + "; pairs whose P2 gap widened")
            if len(pairs) < MIN_CELLS:
                continue
            for key, _ in QUANTITIES:
                an.describe(f"demo.{key}", "median", pairs[f"d_{key}"].to_numpy(), groups=ids,
                            groups_name="configurations", split=split, seed=seed, notes=pnote)
            an.describe("demo.p2_gap", "mean", pairs["d_p2_gap"].to_numpy(), groups=ids,
                        groups_name="configurations", split=split, seed=seed, notes=pnote)
            an.describe("demo.p2_near_normal", "q100", pairs["d_p2_near_normal"].to_numpy(), groups=ids,
                        groups_name="configurations", split=split, seed=seed, notes=pnote + "; largest change")
    return an


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--registry", type=Path, default=None)
    a = ap.parse_args(argv)
    an = register(registry_path=a.registry, dry_run=a.dry_run)
    for r in an.records:
        ci = "" if r["ci_low"] is None else f" [{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
        print(f"{r['split']}\t{r['eval_set']}\t{r['metric']}\t{r['value']:.4f}{ci}\t{r['status']}")
    an.report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
