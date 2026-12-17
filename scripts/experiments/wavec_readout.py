"""S4C wave C read-out (``docs/journal/S4C_IMPROVE.md`` amendment C1, D-089; R8 §3.1 and §3.4), from the registry.

Comparator: the registered recipe ``e3_cmens_e1`` (``own_inner3_e3_cmens_e1_f<k>_s<h>``). Folds 1-4, head seeds
0-2, inner fold 3, paired by (fold, head seed): per fold the mean over seeds of candidate - comparator, then a t
over folds (``s4c_readout.clustered``). Rows are looked up by exact run id.

**Track A** (C1 items 4-6). Candidates run: W1 ``nlpw``, W2 ``ftw2_e1``, W4 ``agematch`` (and W5 ``layer9`` only
if the author admits it; ``--with-w5``). A candidate passes iff all of:

* Holm-adjusted one-sided fold-clustered p < 0.05 on the paired ``T3m_test_composite`` difference, Holm over the
  Track-A candidates run;
* mean gain >= +0.010;
* 4/4 folds positive;
* every guard (fold-clustered mean point estimates): ``T3_test_composite`` >= -0.005; each T3m component
  (``L2m_reds``, ``L2m_sami``, ``L2m_elsa``) >= -0.010; ``L2_P2_near_normal`` >= -0.010; all-records AUROC >=
  -0.005; the RBBB veto (the pooled share of RBBB among the top 5% of scored >= 8 s CODE-15% negatives,
  ``L2_code_neg_top5``, at least 75% of the comparator's: H4's rule); and for W2 (and W5)
  ``S4C_stability_synthacq`` at most the comparator's + 0.05 logit.

No tier 2. When several pass, the largest mean gain is named and ``several_pass`` is set (a combination is not
declared in C1: the coordinator decides). If none passes, ``model_v2b`` stays registered (C1 item 8).

**Track B** (C1 item 7; decisive only if the author asks to drop stacking): W3 ``soup``
(``own_inner3_soup_f<k>_s<h>``) and E1 alone (``own_inner3_own_mc_mse_per_lead_b1_f<k>_s0_f<k>_s<h>``),
non-inferiority: the fold-clustered one-sided 95% lower bound of the T3m difference > -0.010, mean >= -0.005,
and the guards above (the stability guard is W2's and W5's only). If both pass, the larger T3m.

**Reported, never decisive:** T3, T3m_abs (the mean of ``L2m_reds_absolute``, ``L2m_sami`` and ``L2m_elsa``,
derived per run from registered points), the T3m components and every sensitivity frame. Inner fold 2 (C1
item 2's second look for W1/W4) is not run: it would need the three member heads refit with inner fold 2 held
out for the comparator and both candidates, far over the coordinator's 2 h CPU cap.

``--status-only`` prints completeness counts only, never a value (C1's blind rule: no wave-C inner-fold-3 value
before every Track-A candidate is complete).

    python -m scripts.experiments.wavec_readout --status-only
    python -m scripts.experiments.wavec_readout [--out results/experiments/wavec_readout]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.experiments.s4c_readout import SEEDS, clustered, holm  # noqa: E402
from src.eval import registry as R  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FOLDS = (1, 2, 3, 4)
E1 = "own_mc_mse_per_lead_b1_f{k}_s0"
COMPARATOR = "e3_cmens_e1 (model_v2b)"
#: name -> run id of (fold, head seed)
RUNS: dict[str, Callable[[int, int], str]] = {
    COMPARATOR: lambda k, h: f"own_inner3_e3_cmens_e1_f{k}_s{h}",
    "W1 nlpw": lambda k, h: f"own_inner3_e3_cmens_e1_nlpw_f{k}_s{h}",
    "W2 ftw2_e1": lambda k, h: f"own_inner3_e3_cmens_e1_ftw2_f{k}_s{h}",
    "W4 agematch": lambda k, h: f"own_inner3_e3_cmens_e1_agematch_f{k}_s{h}",
    "W5 layer9": lambda k, h: f"own_inner3_e3_cmens_e1_layer9_f{k}_s{h}",
    "W3 soup": lambda k, h: f"own_inner3_soup_f{k}_s{h}",
    "E1 alone": lambda k, h: f"own_inner3_{E1.format(k=k)}_f{k}_s{h}",
}
TRACK_A = ("W1 nlpw", "W2 ftw2_e1", "W4 agematch")
TRACK_B = ("W3 soup", "E1 alone")
STABILITY_GUARDED = ("W2 ftw2_e1", "W5 layer9")
PRIMARY = ("T3m_test_composite", "tpr_at_5")
COMPONENTS = ("L2m_reds", "L2m_sami", "L2m_elsa")
#: (eval_set, metric) -> minimum fold-clustered mean difference
GUARDS: dict[tuple[str, str], float] = {
    ("T3_test_composite", "tpr_at_5"): -0.005,
    **{(c, "tpr_at_5"): -0.010 for c in COMPONENTS},
    ("L2_P2_near_normal", "tpr_at_5"): -0.010,
    ("outer_fold_all", "auroc"): -0.005,
}
STABILITY = ("S4C_stability_synthacq", "mean_abs_dlogit")
STABILITY_MARGIN = 0.05
VETO_SET, VETO_METRIC, VETO_KEEP = "L2_code_neg_top5", "share_RBBB", 0.75
HOLM_ALPHA, MIN_GAIN = 0.05, 0.010
NI_MARGIN, NI_MEAN = -0.010, -0.005
#: reported, never decisive
REPORTED = (("T3_test_composite", "tpr_at_5"), *[(c, "tpr_at_5") for c in COMPONENTS],
            ("L2m_reds_individual", "tpr_at_5"), ("L2m_reds_copies", "tpr_at_5"), ("L2m_reds_absolute", "tpr_at_5"),
            ("L2m_reds_test", "tpr_at_5"), ("L2m_sami_zero", "tpr_at_5"), ("L2m_sami_seroneg", "tpr_at_5"),
            ("L2m_sami_screen", "tpr_at_5"), ("L2m_sami_pheno", "tpr_at_5"), ("L2m_sami_copies", "tpr_at_5"),
            ("L2m_elsa_absolute", "tpr_at_5"), ("L2m_elsa_window", "tpr_at_5"), ("L2_code_hard", "tpr_at_5"),
            ("L2_sami_hard", "tpr_at_5"), ("L2_P2n_code_near_normal", "tpr_at_5"), ("L2_hard", "tpr_at_5"),
            ("outer_fold_all", "tpr_at_5"))
T3M_ABS = ("L2m_reds_absolute", "L2m_sami", "L2m_elsa")


class RunIndex:
    """Latest registry row per (run_id, eval_set, metric)."""

    def __init__(self, rows):
        self.by: dict[tuple[str, str, str], dict] = {}
        for r in sorted(rows, key=lambda r: r["timestamp"]):
            self.by[(r["run_id"], r["eval_set"], r["metric"])] = r

    def row(self, run_id: str, es: str, metric: str) -> dict | None:
        return self.by.get((run_id, es, metric))

    def value(self, run_id: str, es: str, metric: str) -> float | None:
        if (es, metric) == ("T3m_abs_test_composite", "tpr_at_5"):  # derived from registered points
            parts = [self.value(run_id, c, "tpr_at_5") for c in T3M_ABS]
            return None if any(p is None for p in parts) else float(np.mean(parts))
        r = self.row(run_id, es, metric)
        return None if r is None else float(r["value"])


def fold_diffs(idx: RunIndex, a: str, b: str, es: str, metric: str, folds=FOLDS) -> dict[int, float]:
    out = {}
    for k in folds:
        ds = []
        for h in SEEDS:
            va, vb = idx.value(RUNS[a](k, h), es, metric), idx.value(RUNS[b](k, h), es, metric)
            if va is None or vb is None:
                ds = None
                break
            ds.append(va - vb)
        if ds is not None:
            out[k] = float(np.mean(ds))
    return out


def lower_bound_95(c: dict[str, Any]) -> float | None:
    """One-sided 95% lower bound of a fold-clustered mean (t, n_folds - 1 df)."""
    from scipy import stats

    if "se" not in c:
        return None
    return float(c["mean"] - stats.t.ppf(0.95, c["n_folds"] - 1) * c["se"])


def pooled_share(idx: RunIndex, name: str, folds=FOLDS) -> dict[str, Any] | None:
    num = den = 0
    for k in folds:
        for h in SEEDS:
            r = idx.row(RUNS[name](k, h), VETO_SET, VETO_METRIC)
            if r is None or r.get("n_pos") is None or r.get("n_total") is None:
                return None
            num += int(r["n_pos"])
            den += int(r["n_total"])
    return {"share": num / den if den else float("nan"), "count": num, "n_top": den}


def judge(idx: RunIndex, name: str) -> dict[str, Any]:
    prim = clustered(fold_diffs(idx, name, COMPARATOR, *PRIMARY))
    guards = {f"{es}:{m}": clustered(fold_diffs(idx, name, COMPARATOR, es, m)) for (es, m) in GUARDS}
    complete = prim.get("n_folds", 0) == len(FOLDS) and all(g.get("n_folds", 0) == len(FOLDS) for g in guards.values())
    guard_ok = {key: (g.get("mean") is not None and g["mean"] >= GUARDS[tuple(key.split(":"))]) for key, g in guards.items()}
    veto_c, veto_a = pooled_share(idx, COMPARATOR), pooled_share(idx, name)
    veto = None if (veto_c is None or veto_a is None) else {
        "candidate": veto_a, "comparator": veto_c, "threshold": VETO_KEEP * veto_c["share"],
        "vetoed": bool(veto_a["share"] < VETO_KEEP * veto_c["share"])}
    complete = complete and veto is not None
    stab = None
    if name in STABILITY_GUARDED:
        s = clustered(fold_diffs(idx, name, COMPARATOR, *STABILITY))
        stab = {"diff": s, "ok": bool(s.get("mean") is not None and s["mean"] <= STABILITY_MARGIN
                                      and s.get("n_folds", 0) == len(FOLDS))}
        complete = complete and s.get("n_folds", 0) == len(FOLDS)
    guards_ok = bool(complete and all(guard_ok.values()) and not veto["vetoed"] and (stab is None or stab["ok"]))
    reported = {f"{es}:{m}": clustered(fold_diffs(idx, name, COMPARATOR, es, m))
                for es, m in (*REPORTED, ("T3m_abs_test_composite", "tpr_at_5"))}
    return {"complete": complete, "primary": prim, "guards": guards, "guard_ok": guard_ok, "rbbb_veto": veto,
            "stability": stab, "guards_ok": guards_ok, "reported": reported}


def track_a(idx: RunIndex, names) -> dict[str, Any]:
    out: dict[str, Any] = {"candidates": {n: judge(idx, n) for n in names}}
    pv = {n: v["primary"]["p_one_sided"] for n, v in out["candidates"].items()
          if v["complete"] and "p_one_sided" in v["primary"]}
    out["holm_complete"] = len(pv) == len(names)
    adj = holm(pv) if out["holm_complete"] else {}
    for n, v in out["candidates"].items():
        p = v["primary"]
        v["holm_p"] = adj.get(n)
        v["checks"] = {"holm_p_lt_0.05": adj.get(n, 1.0) < HOLM_ALPHA,
                       "mean_ge_0.010": p.get("mean", -math.inf) >= MIN_GAIN,
                       "folds_positive_4_of_4": p.get("n_positive_folds", 0) == len(FOLDS),
                       "guards": v["guards_ok"]}
        v["pass"] = bool(out["holm_complete"] and all(v["checks"].values()))
    passing = [n for n, v in out["candidates"].items() if v["pass"]]
    if not out["holm_complete"]:
        out["decision"] = {"chosen": None, "reason": "read-out incomplete: not every Track-A candidate has every row"}
    elif not passing:
        out["decision"] = {"chosen": "model_v2b (comparator)", "reason": "no Track-A candidate passes (C1 item 8)"}
    else:
        best = max(passing, key=lambda n: out["candidates"][n]["primary"]["mean"])
        out["decision"] = {"chosen": best, "passing": passing, "several_pass": len(passing) > 1,
                           "reason": "largest mean T3m gain among the passing candidates"
                                     + ("; several pass: a combination is not declared in C1" if len(passing) > 1 else "")}
    return out


def track_b(idx: RunIndex) -> dict[str, Any]:
    out: dict[str, Any] = {"candidates": {}}
    for n in TRACK_B:
        v = judge(idx, n)
        lb = lower_bound_95(v["primary"])
        v["lower_bound_95"] = lb
        v["checks"] = {"lower_bound_gt_-0.010": lb is not None and lb > NI_MARGIN,
                       "mean_ge_-0.005": v["primary"].get("mean", -math.inf) >= NI_MEAN, "guards": v["guards_ok"]}
        v["noninferior"] = bool(v["complete"] and all(v["checks"].values()))
        out["candidates"][n] = v
    ok = [n for n, v in out["candidates"].items() if v["noninferior"]]
    out["decision"] = ({"chosen": max(ok, key=lambda n: out["candidates"][n]["primary"]["mean"]), "noninferior": ok}
                       if ok else {"chosen": None, "noninferior": []})
    return out


def status(idx: RunIndex, names) -> list[str]:
    """Counts only: rows present per candidate for the primary, the guards and the veto."""
    lines = []
    sets = [PRIMARY, *GUARDS, (VETO_SET, VETO_METRIC)]
    for n in (COMPARATOR, *names, *TRACK_B):
        have = sum(idx.row(RUNS[n](k, h), es, m) is not None for k in FOLDS for h in SEEDS for es, m in sets)
        need = len(FOLDS) * len(SEEDS) * len(sets)
        extra = ""
        if n in STABILITY_GUARDED or n == COMPARATOR:
            st = sum(idx.row(RUNS[n](k, h), *STABILITY) is not None for k in FOLDS for h in SEEDS)
            extra = f"; stability rows {st}/{len(FOLDS) * len(SEEDS)}"
        runs = sum((REPO / "results" / "runs" / RUNS[n](k, h) / "run.json").is_file() for k in FOLDS for h in SEEDS)
        lines.append(f"{n}: runs {runs}/{len(FOLDS) * len(SEEDS)}; decision rows {have}/{need}{extra}")
    return lines


def _f(c: dict[str, Any]) -> str:
    if "mean" not in c:
        return "—"
    s = f"{c['mean']:+.4f}"
    if "ci95" in c:
        s += f" [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
    return s + f" ({c.get('n_positive_folds', 0)}/{c.get('n_folds', 0)})"


def markdown(res: dict[str, Any]) -> str:
    a, b = res["track_a"], res["track_b"]
    L = ["# S4C wave C read-out (S4C_IMPROVE.md C1; R8 §3)", "",
         f"Comparator `e3_cmens_e1` (model_v2b). Inner fold 3, folds 1–4 × head seeds 0–2, paired by (fold, head "
         f"seed), fold-clustered (t, 3 df). Primary `T3m_test_composite`. Registry rows only.", "",
         "## Track A (tier 1 only)", "",
         "| candidate | ΔT3m [95% CI] (folds > 0) | one-sided p | Holm p | ΔT3 | ΔL2m_reds | ΔL2m_sami | ΔL2m_elsa | "
         "ΔL2_P2_nn | ΔAUROC | RBBB veto | stability | pass |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in a["candidates"].items():
        g = v["guards"]
        veto = v["rbbb_veto"]
        vs = "—" if veto is None else (f"{'VETO' if veto['vetoed'] else 'ok'} ({veto['candidate']['share']:.3f} vs "
                                       f"thr {veto['threshold']:.3f})")
        st = "n/a" if v["stability"] is None else (f"{'ok' if v['stability']['ok'] else 'FAIL'} "
                                                   f"({_f(v['stability']['diff'])})")
        hp = v["holm_p"]
        L.append(f"| {n} | {_f(v['primary'])} | {v['primary'].get('p_one_sided', float('nan')):.4f} | "
                 f"{'—' if hp is None else f'{hp:.4f}'} | " + " | ".join(
                     f"{g[key].get('mean', float('nan')):+.4f}" for key in (
                         "T3_test_composite:tpr_at_5", "L2m_reds:tpr_at_5", "L2m_sami:tpr_at_5", "L2m_elsa:tpr_at_5",
                         "L2_P2_near_normal:tpr_at_5", "outer_fold_all:auroc"))
                 + f" | {vs} | {st} | {'**yes**' if v['pass'] else 'no'} |")
    d = a["decision"]
    L += ["", f"**Decision (Track A):** {d.get('chosen')} — {d.get('reason')}.", "",
          "## Track B (non-inferiority; decisive only if the author drops stacking)", "",
          "| candidate | ΔT3m [95% CI] | one-sided 95% lower bound | guards | non-inferior |", "|---|---|---|---|---|"]
    for n, v in b["candidates"].items():
        lb = v["lower_bound_95"]
        L.append(f"| {n} | {_f(v['primary'])} | {'—' if lb is None else f'{lb:+.4f}'} | "
                 f"{'ok' if v['guards_ok'] else 'FAIL' if v['complete'] else 'incomplete'} | "
                 f"{'yes' if v['noninferior'] else 'no'} |")
    L += ["", f"**Track B:** {b['decision'].get('chosen')}.", "",
          "## Reported, never decisive", "",
          "| candidate | frame | Δ [95% CI] (folds > 0) |", "|---|---|---|"]
    for track in (a, b):
        for n, v in track["candidates"].items():
            for key, c in v["reported"].items():
                L.append(f"| {n} | `{key}` | {_f(c)} |")
    L += ["", "Inner fold 2 (C1 item 2's second look for W1/W4): not run — the comparator's and both candidates' "
              "member heads would have to be refit with inner fold 2 held out, far over the 2 h CPU cap."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REPO / "results" / "registry.jsonl")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "experiments" / "wavec_readout")
    ap.add_argument("--status-only", action="store_true", help="completeness counts only, never values")
    ap.add_argument("--with-w5", action="store_true", help="W5 layer9, only if the author admits it (C1 item 6)")
    a = ap.parse_args(argv)
    names = TRACK_A + (("W5 layer9",) if a.with_w5 else ())
    idx = RunIndex(R.read(a.registry))
    if a.status_only:
        print("\n".join(status(idx, names)))
        return 0
    res = {"track_a": track_a(idx, names), "track_b": track_b(idx)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    a.out.with_suffix(".md").write_text(markdown(res))
    print(markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
