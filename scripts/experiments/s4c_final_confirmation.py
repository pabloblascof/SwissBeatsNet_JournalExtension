"""Outer-fold confirmation of the S4C final recipe (S4C_IMPROVE.md §3 "Reporting", §4, A1 item 3; D-087).

Reporting only: nothing here selects, tunes or changes the recipe, which wave A and wave B fixed on inner
fold 3 (D-085, D-087). From the registry alone it writes ``<out>.md`` and ``<out>.json``:

* fold-clustered paired differences of the final recipe ``e3_cmens_e1`` (pseudo-runs
  ``own_outer_e3_cmens_e1_f<k>_s<h>``: 5 outer folds x 3 head seeds) against
  - base arm C (``own_outer_own_cpilot_mse_per_lead_b1_f<k>_s0_f<k>_s<h>``),
  - good_disco (the anchor's re-baseline runs ``anchor_rebaseline_f<k>_s<h>``),
  - and, for context, the wave-A choice ``cmens_e1`` (``own_outer_cmens_e1_f<k>_s<h>``),
  each paired by (outer fold, head seed), averaged over seeds per fold, then a t interval over folds
  (``s4c_readout.clustered``), on ``T3_test_composite``, its three cohort analogues, ``L2_hard``,
  ``L2_P2_near_normal`` and all-records TPR@5% and AUROC. Fold 0's E1 member is the D-064 pilot encoder (the
  pilot recipe, run before the programme), so every table is given on folds 0-4 (the outer protocol) and on
  folds 1-4 alone;
* the patient-cluster (``_pcb``) intervals, where they exist: mean point and mean interval over the 15 runs
  of each recipe, next to the record-level interval of the same set;
* A1 item 3 applied exactly: "better than good_disco" iff the outer-fold fold-clustered 95% intervals on
  ``L2_hard`` and on all-records TPR@5% both exclude 0 upwards and no A2 guard is lost (guard means against
  good_disco: the three analogues and ``L2_P2_near_normal`` >= -0.01, AUROC >= -0.005).

Rows are looked up by exact run id (latest row per run id, eval set and metric), so no other run family
sharing a model name or split can enter.

    python -m scripts.experiments.s4c_final_confirmation [--out results/experiments/s4c_final_confirmation]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.experiments.s4c_readout import GUARDS, SEEDS, clustered  # noqa: E402
from src.eval import registry as R  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FOLDS = (0, 1, 2, 3, 4)
PILOT_FOLD = 0
FINAL = "e3_cmens_e1"

#: --final choices: (recipe label, run id of (outer fold, head seed), context comparator label, run ids, text).
#: ``e1`` is the registered single model after the author dropped stacking (D-092, ``model_v2c``).
FINALS: dict[str, tuple[str, Callable[[int, int], str], str, Callable[[int, int], str], str]] = {
    "e3_cmens_e1": (
        "final e3_cmens_e1", lambda k, h: f"own_outer_e3_cmens_e1_f{k}_s{h}",
        "cmens_e1 (wave-A choice)", lambda k, h: f"own_outer_cmens_e1_f{k}_s{h}",
        "The recipe (`e3_cmens_e1`: the E1 head's logit averaged with the arm M member, the z-scored mean of the "
        "seed-0 and seed-1 MIMIC-only heads mapped back onto seed 0's scale) was fixed on inner fold 3 (D-085, "
        "D-087); nothing below can change it."),
    "e1": (
        "final E1 alone", lambda k, h: f"own_outer_own_mc_mse_per_lead_b1_f{k}_s0_f{k}_s{h}",
        "e3_cmens_e1 (model_v2b)", lambda k, h: f"own_outer_e3_cmens_e1_f{k}_s{h}",
        "The model (E1 alone: one frozen ViT-B per-lead MAE encoder pretrained on MIMIC-IV-ECG and continued on "
        "the pool, with the anchor per-lead heads) is the registered single model after the author dropped "
        "stacking (D-092); E1 itself was wave A's tier-1 winner on inner fold 3 (D-084). Nothing below can "
        "change it."),
}
FINAL_KEY = FINAL
FINAL_NAME = FINALS[FINAL_KEY][0]
FINAL_TEXT = FINALS[FINAL_KEY][4]
#: recipe -> run id of (outer fold, head seed)
RECIPES: dict[str, Callable[[int, int], str]] = {}
COMPARATORS: tuple[str, ...] = ()


def configure(final: str = FINAL) -> None:
    """Point the module at one ``--final`` recipe (default: the S4C final recipe, D-087)."""
    global FINAL_KEY, FINAL_NAME, FINAL_TEXT, RECIPES, COMPARATORS
    name, run, ctx_name, ctx_run, text = FINALS[final]
    FINAL_KEY, FINAL_NAME, FINAL_TEXT = final, name, text
    RECIPES = {name: run,
               "base arm C": lambda k, h: f"own_outer_own_cpilot_mse_per_lead_b1_f{k}_s0_f{k}_s{h}",
               "good_disco": lambda k, h: f"anchor_rebaseline_f{k}_s{h}",
               ctx_name: ctx_run}
    COMPARATORS = ("base arm C", "good_disco", ctx_name)


configure(FINAL)

#: (eval_set, metric, label)
FRAMES: tuple[tuple[str, str, str], ...] = (
    ("T3_test_composite", "tpr_at_5", "T3 composite"),
    ("L2_code_hard", "tpr_at_5", "REDS-II analogue `L2_code_hard`"),
    ("L2_sami_hard", "tpr_at_5", "SaMi-Trop 3 analogue `L2_sami_hard`"),
    ("L2_P2n_code_near_normal", "tpr_at_5", "ELSA-Brasil analogue `L2_P2n_code_near_normal`"),
    ("L2_hard", "tpr_at_5", "`L2_hard`"),
    ("L2_P2_near_normal", "tpr_at_5", "`L2_P2_near_normal`"),
    ("outer_fold_all", "tpr_at_5", "all-records TPR@5%"),
    ("outer_fold_all", "auroc", "all-records AUROC"),
)
#: A1 item 3: both intervals must exclude 0 upwards
A1_CRITERION = (("L2_hard", "tpr_at_5"), ("outer_fold_all", "tpr_at_5"))
#: the patient-cluster twins S1.9 registers, with their record-level set
PCB_SETS = (("outer_fold_all_pcb", "outer_fold_all"), ("L2_P2_near_normal_pcb", "L2_P2_near_normal"),
            ("L2_P2n_near_normal_pcb", "L2_P2n_near_normal"),
            ("L2_P2n_code_near_normal_pcb", "L2_P2n_code_near_normal"))


class RunIndex:
    """Latest registry row per (run_id, eval_set, metric)."""

    def __init__(self, rows):
        self.by: dict[tuple[str, str, str], dict] = {}
        for r in sorted(rows, key=lambda r: r["timestamp"]):
            self.by[(r["run_id"], r["eval_set"], r["metric"])] = r

    def row(self, run_id: str, es: str, metric: str) -> dict | None:
        return self.by.get((run_id, es, metric))

    def value(self, run_id: str, es: str, metric: str) -> float | None:
        r = self.row(run_id, es, metric)
        return None if r is None else float(r["value"])


def fold_diffs(idx: RunIndex, a: str, b: str, es: str, metric: str, folds=FOLDS) -> dict[int, float]:
    """``{fold: mean over head seeds of a - b}``, for folds where every seed has both rows."""
    out = {}
    for k in folds:
        ds = []
        for h in SEEDS:
            va, vb = idx.value(RECIPES[a](k, h), es, metric), idx.value(RECIPES[b](k, h), es, metric)
            if va is None or vb is None:
                ds = None
                break
            ds.append(va - vb)
        if ds is not None:
            out[k] = float(np.mean(ds))
    return out


def level(idx: RunIndex, recipe: str, es: str, metric: str, folds=FOLDS) -> dict[str, Any]:
    vals = [idx.value(RECIPES[recipe](k, h), es, metric) for k in folds for h in SEEDS]
    got = [v for v in vals if v is not None]
    return {"n": len(got), "n_expected": len(vals), "mean": float(np.mean(got)) if got else None}


def interval_means(idx: RunIndex, recipe: str, es: str, metric: str, folds=FOLDS) -> dict[str, Any]:
    rows = [idx.row(RECIPES[recipe](k, h), es, metric) for k in folds for h in SEEDS]
    rows = [r for r in rows if r is not None and r.get("ci_low") is not None and r.get("ci_high") is not None]
    if not rows:
        return {"n": 0}
    lo, hi = np.array([r["ci_low"] for r in rows]), np.array([r["ci_high"] for r in rows])
    return {"n": len(rows), "mean": float(np.mean([r["value"] for r in rows])), "ci_low": float(lo.mean()),
            "ci_high": float(hi.mean()), "width": float((hi - lo).mean())}


def a1_item3(diffs: dict[str, Any]) -> dict[str, Any]:
    """A1 item 3 on one fold set's diffs against good_disco."""
    crit = {}
    for es, m in A1_CRITERION:
        c = diffs[f"{es}:{m}"]
        crit[f"{es}:{m}"] = {"ci95": c.get("ci95"), "excludes_0_upwards": bool(c.get("ci95") and c["ci95"][0] > 0)}
    guards = {}
    for (es, m), thr in GUARDS.items():
        c = diffs.get(f"{es}:{m}", {})
        guards[f"{es}:{m}"] = {"mean": c.get("mean"), "threshold": thr,
                               "ok": c.get("mean") is not None and c["mean"] >= thr}
    better = all(v["excludes_0_upwards"] for v in crit.values()) and all(g["ok"] for g in guards.values())
    return {"criterion": crit, "guards": guards, "better_than_good_disco": better}


def confirm(rows) -> dict[str, Any]:
    idx = RunIndex(rows)
    out: dict[str, Any] = {"final": FINAL_KEY, "pilot_fold": PILOT_FOLD, "levels": {}, "diffs": {}, "pcb": {},
                           "completeness": {}}
    for name in RECIPES:
        need = [(RECIPES[name](k, h), es, m) for k in FOLDS for h in SEEDS for es, m, _ in FRAMES]
        out["completeness"][name] = {"have": sum(idx.row(*t) is not None for t in need), "need": len(need)}
    for fold_set, folds in (("folds 0-4", FOLDS), ("folds 1-4", tuple(k for k in FOLDS if k != PILOT_FOLD))):
        out["levels"][fold_set] = {name: {f"{es}:{m}": level(idx, name, es, m, folds) for es, m, _ in FRAMES}
                                   for name in RECIPES}
        out["diffs"][fold_set] = {}
        for comp in COMPARATORS:
            sets = list(FRAMES) + [(es, m, es) for (es, m) in GUARDS if (es, m) not in {(f[0], f[1]) for f in FRAMES}]
            out["diffs"][fold_set][comp] = {f"{es}:{m}": clustered(fold_diffs(idx, FINAL_NAME, comp, es, m,
                                                                              folds)) for es, m, _ in sets}
        out.setdefault("a1_item3", {})[fold_set] = a1_item3(out["diffs"][fold_set]["good_disco"])
    for pcb, rec in PCB_SETS:
        for m in ("tpr_at_5", "auroc"):
            out["pcb"][f"{pcb}:{m}"] = {name: {"patient_cluster": interval_means(idx, name, pcb, m),
                                               "record_level": interval_means(idx, name, rec, m)}
                                        for name in (FINAL_NAME, "base arm C", "good_disco")}
    return out


def _fmt_diff(c: dict[str, Any]) -> str:
    if "mean" not in c:
        return "—"
    s = f"{c['mean']:+.4f}"
    if "ci95" in c:
        s += f" [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
    return s


def markdown(res: dict[str, Any]) -> str:
    L = [f"# S4C {FINAL_NAME}: outer-fold confirmation (S4C_IMPROVE.md §3–§4, A1 item 3; D-087, D-092)", "",
         "Reporting only. " + FINAL_TEXT, "",
         "Paired by (outer fold, head seed); per fold the mean over the three head seeds; then a t interval over "
         "folds (n_folds − 1 df). One-sided p tests a gain. **Fold 0 is flagged**: its E1 member is the D-064 "
         "pilot encoder, run before the programme with the pilot recipe; folds 1–4 hold the programme's E1 "
         "encoders. Registry rows only, looked up by exact run id.", ""]
    comp = res["completeness"]
    L.append("Completeness (rows present / expected over the frames below): " + "; ".join(
        f"{n} {c['have']}/{c['need']}" for n, c in comp.items()) + ".")
    L.append("")
    for fold_set in ("folds 0-4", "folds 1-4"):
        lv = res["levels"][fold_set]
        L += [f"## Levels, {fold_set} (mean over folds × head seeds)", "",
              "| frame | " + " | ".join(RECIPES) + " |", "|---|" + "---|" * len(RECIPES)]
        for es, m, label in FRAMES:
            cells = []
            for name in RECIPES:
                x = lv[name][f"{es}:{m}"]
                cells.append("—" if x["mean"] is None else f"{x['mean']:.4f}" + (
                    "" if x["n"] == x["n_expected"] else f" ({x['n']}/{x['n_expected']})"))
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        L.append("")
        for c in COMPARATORS:
            d = res["diffs"][fold_set][c]
            L += [f"### {FINAL_NAME} − {c}, {fold_set}", "",
                  "| frame | diff [95% CI, fold-clustered] | one-sided p | folds > 0 | per fold |", "|---|---|---|---|---|"]
            for es, m, label in FRAMES:
                x = d[f"{es}:{m}"]
                pf = ", ".join(f"f{k} {v:+.3f}" for k, v in x.get("per_fold", {}).items())
                p = x.get("p_one_sided")
                L.append(f"| {label} | {_fmt_diff(x)} | {'—' if p is None else f'{p:.4f}'} | "
                         f"{x.get('n_positive_folds', '—')}/{x.get('n_folds', 0)} | {pf} |")
            L.append("")
    L += ["## A1 item 3: \"better than good_disco\"", "",
          "Claimed only if the outer-fold fold-clustered 95% intervals on `L2_hard` **and** on all-records "
          "TPR@5% exclude 0 upwards, with no guard loss (guard means against good_disco: analogues and "
          "`L2_P2_near_normal` ≥ −0.01, AUROC ≥ −0.005).", ""]
    for fold_set in ("folds 0-4", "folds 1-4"):
        a = res["a1_item3"][fold_set]
        crit = "; ".join(f"`{k.split(':')[0]}` {k.split(':')[1]} CI "
                         f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] → "
                         f"{'excludes 0 upwards' if v['excludes_0_upwards'] else 'does not exclude 0 upwards'}"
                         if v["ci95"] else f"`{k}` incomplete" for k, v in a["criterion"].items())
        g = "; ".join(f"`{k}` {v['mean']:+.4f} ({'ok' if v['ok'] else 'LOST'})" if v["mean"] is not None
                      else f"`{k}` incomplete" for k, v in a["guards"].items())
        L += [f"- **{fold_set}{' (the outer protocol)' if fold_set == 'folds 0-4' else ' (pilot fold dropped)'}:** "
              f"{crit}. Guards: {g}. **Verdict: "
              f"{'better than good_disco' if a['better_than_good_disco'] else 'not claimed: the paper reports parity or deficit as measured'}.**"]
    L += ["", "## Patient-cluster intervals (S1.9 `_pcb` twins)", "",
          "Per recipe: mean point and mean 95% interval over its 15 runs; the patient-cluster interval resamples "
          "patients (all of a drawn patient's records), the record-level one records. Per-run intervals, not "
          "paired differences: no patient-cluster interval exists for a paired difference.", "",
          "| set | metric | recipe | point | patient-cluster [lo, hi] (width) | record-level [lo, hi] (width) |",
          "|---|---|---|---|---|---|"]
    for key, per in res["pcb"].items():
        es, m = key.split(":")
        for name, v in per.items():
            p, r = v["patient_cluster"], v["record_level"]
            if p.get("n", 0) == 0:
                L.append(f"| `{es}` | {m} | {name} | — | — | — |")
                continue
            rl = (f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}] ({r['width']:.4f})" if r.get("n", 0) else "—")
            L.append(f"| `{es}` | {m} | {name} | {p['mean']:.4f} | [{p['ci_low']:.4f}, {p['ci_high']:.4f}] "
                     f"({p['width']:.4f}) | {rl} |" + ("" if p["n"] == 15 else f" n={p['n']}"))
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REPO / "results" / "registry.jsonl")
    ap.add_argument("--out", type=Path, default=None,
                    help="default results/experiments/s4c_final_confirmation (e3_cmens_e1) or ..._e1 (e1)")
    ap.add_argument("--final", choices=sorted(FINALS), default=FINAL,
                    help="the recipe confirmed: e3_cmens_e1 (D-087, model_v2b) or e1 (D-092, model_v2c)")
    a = ap.parse_args(argv)
    configure(a.final)
    if a.out is None:
        a.out = REPO / "results" / "experiments" / ("s4c_final_confirmation" + ("" if a.final == FINAL else f"_{a.final}"))
    res = confirm(list(R.read(a.registry)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
    a.out.with_suffix(".md").write_text(markdown(res))
    print(markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
