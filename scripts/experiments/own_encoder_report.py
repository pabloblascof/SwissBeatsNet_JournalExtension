"""Read-out of the S4 own-encoder programme from the registry (DECISIONS.md D-048).

Every number printed here is a registry row or a mean of registry rows; the
script registers nothing. It applies the rules fixed in
``docs/journal/S4_OWN_ENCODER.md`` before any result:

* ``pilot``: the inner protocol (split ``outer_fold_0_inner3``) -- primary
  ``L2_P2_near_normal``, co-primary ``L2_P2n_near_normal``, guard ``L2_hard``
  (TPR@5%, mean over head seeds) -- for the own encoders and the references
  (anchor, ``none`` continued-pretraining encoders), plus the reporting-fold
  read-out (split ``outer_fold_<k>``) with the anchor's rows.
* ``rule``: REGISTRATION.md §3 in the D-038 form
  (``scripts/paper/handoff_tables.py::selection`` convention): a candidate
  qualifies when the mean of its per-run CI lower bounds on the primary
  exceeds the anchor's mean, its guard mean is not below the anchor's mean
  per-run CI lower bound, and its ``P5_worst_group`` mean is not below the
  anchor's mean -- pooled over the folds and head seeds both have.

CLI::

    python -m scripts.experiments.own_encoder_report pilot --encoders own_cpilot_mse_per_lead_b1_f0_s0,...
    python -m scripts.experiments.own_encoder_report rule --encoders own_m_none_per_lead_b0_ext_s0 --folds 0,1,2,3,4
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.eval import registry as R  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ANCHOR_MODEL = "anchor_good_disco"
PRIMARY, COPRIMARY, GUARD, P5 = "L2_P2_near_normal", "L2_P2n_near_normal", "L2_hard", "P5_worst_group"
TPR_SETS = (PRIMARY, COPRIMARY, GUARD, "L2_all", "L2_P2_abnormal", "DA_P2_near_normal", "DA_P2n_near_normal",
            "P2_near_normal", "P3_hard_negatives", P5, "outer_fold_all")
OTHER = (("outer_fold_all", "auroc"), ("P4_probe_source", "balanced_accuracy"),
         ("P4_probe_duration", "balanced_accuracy"), ("S23_lead_specific_share_cls", "share"),
         ("S23_interlead_cosine_centred_cls", "cosine"), ("S23_content_probe_cls", "auroc"),
         ("S23_content_probe_near_normal_cls", "auroc"))


def load(registry: Path) -> list[dict]:
    return list(R.read(registry))


class Index:
    def __init__(self, rows: Iterable[dict]):
        self.by = defaultdict(list)
        for r in rows:
            self.by[(r["model"], r["split"], r["eval_set"], r["metric"])].append(r)

    def get(self, model: str, split: str, eval_set: str, metric: str, run_prefix: str | None = None) -> list[dict]:
        rows = self.by.get((model, split, eval_set, metric), [])
        if run_prefix is not None:
            rows = [r for r in rows if r["run_id"].startswith(run_prefix)]
        # one row per run_id (a forced re-run supersedes: keep the latest)
        latest: dict[str, dict] = {}
        for r in sorted(rows, key=lambda r: r["timestamp"]):
            latest[r["run_id"]] = r
        return list(latest.values())


def stats(rows: list[dict]) -> dict[str, Any] | None:
    if not rows:
        return None
    v = [r["value"] for r in rows]
    lo = [r["ci_low"] for r in rows if r.get("ci_low") is not None]
    hi = [r["ci_high"] for r in rows if r.get("ci_high") is not None]
    return {"n": len(v), "mean": sum(v) / len(v), "ci_low_mean": sum(lo) / len(lo) if lo else None,
            "ci_low_min": min(lo) if lo else None, "ci_high_max": max(hi) if hi else None,
            "seeds": sorted({r["seed"] for r in rows}), "runs": sorted(r["run_id"] for r in rows)}


def fmt(s: dict | None) -> str:
    if not s:
        return "—"
    env = "" if s["ci_low_min"] is None else f" [{s['ci_low_min']:.3f}, {s['ci_high_max']:.3f}]"
    return f"{s['mean']:.3f}{env} (n={s['n']})"


def table(idx: Index, configs: list[tuple[str, str, str, str | None]], sets) -> str:
    """configs: (label, model, split, run_prefix)."""
    head = "| config | " + " | ".join(f"{e} {m}" for e, m in sets) + " |"
    lines = [head, "|" + "---|" * (len(sets) + 1)]
    for label, model, split, pref in configs:
        cells = [fmt(stats(idx.get(model, split, e, m, pref))) for e, m in sets]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def repr_model_rows(idx: Index, model: str, k: int, eval_set: str, metric: str) -> list[dict]:
    return idx.get(model, f"outer_fold_{k}", eval_set, metric)


def pilot(idx: Index, encoders: list[str], refs: list[str], k: int = 0, j: int = 3) -> dict[str, Any]:
    split_in = f"outer_fold_{k}_inner{j}"
    out: dict[str, Any] = {"inner": {}, "outer": {}}
    for m in [ANCHOR_MODEL, *refs, *encoders]:
        out["inner"][m] = {e: stats(idx.get(m, split_in, e, "tpr_at_5", "own_inner")) for e in (PRIMARY, COPRIMARY, GUARD)}
        pref = "anchor_rebaseline" if m == ANCHOR_MODEL else None
        out["outer"][m] = {e: stats(idx.get(m, f"outer_fold_{k}", e, "tpr_at_5", pref)) for e in TPR_SETS}
        for e, met in OTHER:
            out["outer"][m][f"{e}:{met}"] = stats(idx.get(m, f"outer_fold_{k}", e, met, pref if not e.startswith("S23") else None))
    # rule 1 (beta): among the own encoders given (expects one mse and one none variant)
    prim = {m: (out["inner"][m][PRIMARY] or {}).get("mean") for m in encoders}
    out["rule1"] = prim
    return out


def registered_rule(idx: Index, candidates: list[str], folds: list[int], split_suffix: str = "") -> dict[str, Any]:
    def pooled(model: str, es: str, pref: str | None) -> dict | None:
        rows = []
        for k in folds:
            rows += idx.get(model, f"outer_fold_{k}{split_suffix if model != ANCHOR_MODEL else ''}", es,
                            "tpr_at_5", pref)
        return stats(rows)

    anchor = {n: pooled(ANCHOR_MODEL, es, "anchor_rebaseline") for n, es in
              (("primary", PRIMARY), ("guard", GUARD), ("p5", P5))}
    res: dict[str, Any] = {"folds": folds, "anchor": anchor, "candidates": {}}
    for c in candidates:
        st = {n: pooled(c, es, None) for n, es in (("primary", PRIMARY), ("guard", GUARD), ("p5", P5))}
        if not all(st.values()) or not all(anchor.values()):
            res["candidates"][c] = {"stats": st, "qualifies": None, "note": "rows missing"}
            continue
        q = (st["primary"]["ci_low_mean"] > anchor["primary"]["mean"]
             and st["guard"]["mean"] >= anchor["guard"]["ci_low_mean"]
             and st["p5"]["mean"] >= anchor["p5"]["mean"])
        res["candidates"][c] = {"stats": st, "qualifies": bool(q)}
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["pilot", "rule", "table"])
    ap.add_argument("--encoders", required=True)
    ap.add_argument("--refs", default="none_per_lead_b0_f0_s0,none_per_lead_b0_f0_s1,none_per_lead_b0_f0_s2")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--registry", type=Path, default=REPO / "results" / "registry.jsonl")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    idx = Index(load(a.registry))
    enc = [e for e in a.encoders.split(",") if e]
    refs = [e for e in a.refs.split(",") if e]
    folds = [int(f) for f in a.folds.split(",")]
    if a.mode == "pilot":
        res = pilot(idx, enc, refs, folds[0], a.inner)
        k, j = folds[0], a.inner
        cfgs_in = [(m, m, f"outer_fold_{k}_inner{j}", "own_inner") for m in [ANCHOR_MODEL, *refs, *enc]]
        print(f"## inner protocol (outer_fold_{k}_inner{j}), TPR@5%\n")
        print(table(idx, cfgs_in, [(PRIMARY, "tpr_at_5"), (COPRIMARY, "tpr_at_5"), (GUARD, "tpr_at_5"),
                                   ("outer_fold_all", "auroc")]))
        cfgs_out = [(ANCHOR_MODEL, ANCHOR_MODEL, f"outer_fold_{k}", "anchor_rebaseline")] + \
                   [(m, m, f"outer_fold_{k}", None) for m in [*refs, *enc]]
        print(f"\n## reporting fold {k} (outer protocol)\n")
        print(table(idx, cfgs_out, [(e, "tpr_at_5") for e in (PRIMARY, COPRIMARY, GUARD, P5, "outer_fold_all")]
                    + [("outer_fold_all", "auroc"), ("P4_probe_source", "balanced_accuracy"),
                       ("P4_probe_duration", "balanced_accuracy")]))
        cfgs_rep = [(m, m, f"outer_fold_{k}", None) for m in [ANCHOR_MODEL, *refs, *enc]]
        print("\n## S2.3 representation (reporting fold, seed-0 probe runs)\n")
        print(table(idx, cfgs_rep, [("S23_lead_specific_share_cls", "share"), ("S23_interlead_cosine_centred_cls", "cosine"),
                                    ("S23_content_probe_cls", "auroc"), ("S23_content_probe_near_normal_cls", "auroc")]))
    elif a.mode == "rule":
        res = registered_rule(idx, enc, folds)
        print(json.dumps({c: {"qualifies": v["qualifies"],
                              **{n: (s or {}).get("mean") for n, s in v["stats"].items()},
                              "primary_ci_low_mean": (v["stats"]["primary"] or {}).get("ci_low_mean")}
                          for c, v in res["candidates"].items()}, indent=1))
        print("anchor:", json.dumps({n: {"mean": (s or {}).get("mean"), "ci_low_mean": (s or {}).get("ci_low_mean"),
                                         "n": (s or {}).get("n")} for n, s in res["anchor"].items()}))
    else:
        res = {}
        cfgs = [(m, m, f"outer_fold_{k}", "anchor_rebaseline" if m == ANCHOR_MODEL else None)
                for k in folds for m in [ANCHOR_MODEL, *enc]]
        print(table(idx, cfgs, [(e, "tpr_at_5") for e in (PRIMARY, COPRIMARY, GUARD, P5, "outer_fold_all")]
                    + [("outer_fold_all", "auroc")]))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
