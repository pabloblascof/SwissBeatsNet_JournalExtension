"""S4C wave A and wave B read-out: the pre-declared rules of docs/journal/S4C_IMPROVE.md (§3, A1-A3, B1).

Every number is a registry row or a mean / difference of rows; nothing is
registered here.

**Selection (inner fold 3 of each outer fold's pool).** For each variant
``v`` and outer fold ``k``: ``d_k`` = mean over head seeds of
``metric(v, k, h) - metric(base arm C, k, h)`` (paired by outer fold and head
seed). Primary ``T3_test_composite`` (``tpr_at_5``; A2). Fold-clustered
one-sided test: ``t = mean(d) / (sd(d) / sqrt(n_folds))`` with
``n_folds - 1`` degrees of freedom, ``p = P(T > t)``. Holm over the seven
variants (H1, H2, H3, E0, E1, E2, X1; A3). Folds 0-4, E1 1-4 (fold 0 was its
pilot). Guards (A2 item 3), fold-clustered mean paired differences (points):
``L2_code_hard``, ``L2_sami_hard``, ``L2_P2n_code_near_normal`` and
``L2_P2_near_normal`` (``tpr_at_5``) each >= -0.01; ``outer_fold_all``
``auroc`` >= -0.005. ``L2_hard`` is reported, not a guard.

**Decision (A2 item 4).** Tier 1: Holm p < 0.05 and every guard; the largest
mean composite gain among them. Tier 2 (only without a tier-1 variant): the
variant with the largest mean composite gain, if its unadjusted p < 0.10, its
per-fold mean gain > 0 in >= 4 of 5 folds (E1: >= 3 of 4) and every guard
holds. Otherwise base arm C. The combination step (§3, A1 item 2) is listed
when two qualifiers of different kinds exist; it has to be run and judged on
the composite before the recipe is final.

**Comparison with good_disco (A1 item 3)**, reported for every variant, inner
fold 3 and the outer folds, paired with the anchor's head runs of the same
fold and seed. It does not enter the decision.

**Wave B (amendments B1, B2; D-076, D-078).** The comparator is the recipe
wave A selects (base arm C if none passes). It is undetermined while wave A is
incomplete, or while a combination step it requires has not been judged. The
family is {X2 ``ens_all``, H4 ``tailneg``, H5 ``aug``, H6 ``attnpool`` (B3),
E3 ``seed2``}, plus E1r
``mc_replay25`` on a MIMIC-containing choice (E0, E1, E2, X1) and FTw
``ft_wise`` on a single-encoder choice. Holm runs over the variants read, and
A2's guards, tiers and combination step apply.

* H5 is the ``aug`` head on the comparator's encoder; on X1 it is
  ``own_cmens_aug``. E3 is the z-scored seed pair of the choice
  (``own_e3_<choice>``).
* Members that run only after the read-out (E3's cases 2-3, FTw, H4/H5 on a
  head-variant choice, H5 on E1/E2) keep the family incomplete until they
  exist.

* H4 is the ``tailneg`` head on the comparator's encoder. On X1 it is the
  ensemble re-formed with tailneg heads (``own_cmens_tailneg``). A head-variant
  comparator (H1-H3) has no declared H4 run, so the family stays incomplete.
* Folds are 1-4 whenever the variant or the comparator contains E1 (X2
  always), otherwise 0-4. Pairing, guards and tiers are wave A's; tier 2 needs
  a positive mean gain on all but one fold.
* **H4's mechanical veto:** the share of RBBB among the top 5% of scored >= 8 s
  CODE-15% negatives, pooled over the (fold, seed) runs read
  (``L2_code_neg_top5`` ``share_RBBB`` rows: ``sum(n_pos) / sum(n_total)``).
  H4 is not adopted if its share is below 0.75 x the comparator's. A vetoed
  variant leaves both tiers, and the remaining variants are judged as usual.
* Reported, never decisive:
  - X2 − X1, and each member's composite;
  - the R6 §7.2 diagnostics, for every wave-A variant against base arm C and
    every wave-B variant against the comparator: the SaMi-Trop analogue split
    by ``normal_ecg``, the phenotype-matched frame, ``L2_P3_gap``,
    ``P4_probe_source``, and the ELSA analogue's tie counts with the exact
    fold-level sign-flip p (as D-058).

``--status-only`` prints completeness counts only, never values. This keeps
the coordinator's blinding until every variant is complete.

    python -m scripts.experiments.s4c_readout [--out results/experiments/s4c_wave_a_readout]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.eval import registry as R  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FOLDS = (0, 1, 2, 3, 4)
SEEDS = (0, 1, 2)
PRIMARY = ("T3_test_composite", "tpr_at_5")
GUARDS = {("L2_code_hard", "tpr_at_5"): -0.01, ("L2_sami_hard", "tpr_at_5"): -0.01,
          ("L2_P2n_code_near_normal", "tpr_at_5"): -0.01, ("L2_P2_near_normal", "tpr_at_5"): -0.01,
          ("outer_fold_all", "auroc"): -0.005}
REPORT = (("L2_hard", "tpr_at_5"), ("outer_fold_all", "tpr_at_5"))
ANCHOR_SETS = (("T3_test_composite", "tpr_at_5"), ("L2_hard", "tpr_at_5"), ("L2_P2_near_normal", "tpr_at_5"),
               ("L2_P2n_code_near_normal", "tpr_at_5"), ("outer_fold_all", "tpr_at_5"), ("outer_fold_all", "auroc"))
HOLM_ALPHA, TIER2_P = 0.05, 0.10


def arm_c(k: int) -> str:
    return f"own_cpilot_mse_per_lead_b1_f{k}_s0"


#: name -> (kind, folds, model(k), split suffix after outer_fold_<k>[_inner3])
VARIANTS: dict[str, tuple[str, tuple[int, ...], Any, str]] = {
    "H1 negcode": ("head", FOLDS, arm_c, "_c_negcode"),
    "H2 codeonly": ("head", FOLDS, arm_c, "_c_codeonly"),
    "H3 leace": ("head", FOLDS, arm_c, "_c_leace"),
    "E0 m": ("encoder", FOLDS, lambda k: "own_m_mse_per_lead_b1_ext_s0", ""),
    "E1 mc": ("encoder", (1, 2, 3, 4), lambda k: f"own_mc_mse_per_lead_b1_f{k}_s0", ""),
    "E2 cm_joint": ("encoder", FOLDS, lambda k: f"own_cm_joint_per_lead_b1_f{k}_s0", ""),
    "X1 cmens": ("ensemble", FOLDS, lambda k: f"own_cmens_f{k}", ""),
}
BASE = ("base", FOLDS, arm_c, "")


class Index:
    def __init__(self, rows):
        self.by: dict[tuple, dict[int, dict]] = defaultdict(dict)
        for r in sorted(rows, key=lambda r: r["timestamp"]):
            self.by[(r["model"], r["split"], r["eval_set"], r["metric"])][int(r["seed"])] = r  # latest per seed

    def value(self, model: str, split: str, es: str, metric: str, seed: int, run_prefix: str | None = None):
        r = self.by.get((model, split, es, metric), {}).get(seed)
        if r is None or (run_prefix is not None and not r["run_id"].startswith(run_prefix)):
            return None
        return float(r["value"])


def split_name(k: int, inner: bool, suffix: str) -> str:
    return f"outer_fold_{k}" + ("_inner3" if inner else "") + suffix


def per_fold_diffs(idx: Index, spec_a, spec_b, es_m, inner: bool, prefix_b: str | None = None,
                   prefix_a: str | None = None) -> dict[int, float]:
    """``{fold: mean over seeds of a - b}`` for folds where every seed has both rows."""
    _, folds_a, model_a, suf_a = spec_a
    _, folds_b, model_b, suf_b = spec_b
    out = {}
    for k in folds_a:
        if k not in folds_b:
            continue
        ds = []
        for h in SEEDS:
            a = idx.value(model_a(k), split_name(k, inner, suf_a), *es_m, h, prefix_a)
            b = idx.value(model_b(k), split_name(k, inner, suf_b), *es_m, h, prefix_b)
            if a is None or b is None:
                ds = None
                break
            ds.append(a - b)
        if ds is not None:
            out[k] = float(np.mean(ds))
    return out


def clustered(d: dict[int, float]) -> dict[str, Any]:
    from scipy import stats

    v = np.array(list(d.values()), dtype=float)
    n = len(v)
    res: dict[str, Any] = {"n_folds": n, "per_fold": {int(k): round(x, 4) for k, x in d.items()}}
    if n == 0:
        return res
    res["mean"] = float(v.mean())
    res["n_positive_folds"] = int((v > 0).sum())
    if n >= 2:
        se = float(v.std(ddof=1) / math.sqrt(n))
        t = res["mean"] / se if se > 0 else (math.inf if res["mean"] > 0 else -math.inf if res["mean"] < 0 else 0.0)
        res.update(se=se, t=t, p_one_sided=float(stats.t.sf(t, n - 1)) if math.isfinite(t) else (0.0 if t > 0 else 1.0),
                   ci95=[float(res["mean"] - stats.t.ppf(0.975, n - 1) * se),
                         float(res["mean"] + stats.t.ppf(0.975, n - 1) * se)])
    return res


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[name] = running
    return adj


def _restrict(spec, folds) -> tuple:
    kind, f, model, suf = spec
    return (kind, tuple(k for k in f if k in folds), model, suf)


def judge_family(idx: Index, family: dict[str, Any], comparator, folds_for, vetoed: dict[str, bool] | None = None
                 ) -> dict[str, Any]:
    """A2 items 3-4 for one Holm family against one comparator (wave A: base arm C; wave B: B1 item 1).

    ``folds_for(name)`` gives the folds a variant is judged on; tier 2 needs a positive mean gain on all but
    one of them (4 of 5, or 3 of 4 on folds 1-4). A family member whose spec is ``None`` cannot be run
    against this comparator and keeps the family incomplete. ``vetoed`` names members a pre-declared veto
    removes from both tiers (wave B: H4's RBBB check)."""
    vetoed = vetoed or {}
    out: dict[str, Any] = {"variants": {}}
    pvals = {}
    for name, spec in family.items():
        if spec is None:
            out["variants"][name] = {"kind": None, "folds": [], "complete": False, "unavailable": True,
                                     "primary": {}, "guards": {}, "guards_ok": False, "report": {}}
            continue
        folds = tuple(folds_for(name))
        a, b = _restrict(spec, folds), _restrict(comparator, folds)
        prim = clustered(per_fold_diffs(idx, a, b, PRIMARY, inner=True))
        guards = {f"{es}:{m}": clustered(per_fold_diffs(idx, a, b, (es, m), inner=True)) for (es, m) in GUARDS}
        rep = {f"{es}:{m}": clustered(per_fold_diffs(idx, a, b, (es, m), inner=True)) for (es, m) in REPORT}
        complete = prim.get("n_folds", 0) == len(folds) and all(
            g.get("n_folds", 0) == len(folds) for g in guards.values())
        guards_ok = complete and all(guards[f"{es}:{m}"]["mean"] >= thr for (es, m), thr in GUARDS.items())
        out["variants"][name] = {"kind": spec[0], "folds": list(folds), "complete": complete, "primary": prim,
                                 "guards": guards, "guards_ok": guards_ok, "report": rep}
        if complete and "p_one_sided" in prim:
            pvals[name] = prim["p_one_sided"]
    adj = holm(pvals) if len(pvals) == len(family) else {}
    out["holm_complete"] = len(pvals) == len(family)
    for name, v in out["variants"].items():
        v["holm_p"] = adj.get(name)
        v["vetoed"] = bool(vetoed.get(name, False))
        v["tier1"] = bool(out["holm_complete"] and v["guards_ok"] and adj.get(name, 1.0) < HOLM_ALPHA
                          and not v["vetoed"])
    tier1 = [n for n, v in out["variants"].items() if v["tier1"]]
    decision: dict[str, Any] = {"tier1": tier1}
    eligible = [n for n, v in out["variants"].items() if not v["vetoed"]]
    if not out["holm_complete"]:
        decision["chosen"] = None
        decision["reason"] = "read-out incomplete: not every variant has every fold and seed"
    elif tier1:
        best = max(tier1, key=lambda n: out["variants"][n]["primary"]["mean"])
        decision.update(chosen=best, tier=1, reason="largest mean composite gain among tier-1 variants")
    elif not eligible:
        decision.update(chosen="comparator", tier=None, reason="every variant vetoed")
    else:
        best = max(eligible, key=lambda n: out["variants"][n]["primary"].get("mean", -math.inf))
        v = out["variants"][best]
        need = len(v["folds"]) - 1
        ok = (v["primary"].get("p_one_sided", 1.0) < TIER2_P and v["primary"].get("n_positive_folds", 0) >= need
              and v["guards_ok"])
        decision.update(tier2_candidate=best, tier2_checks={
            "p_one_sided": v["primary"].get("p_one_sided"), "positive_folds": v["primary"].get("n_positive_folds"),
            "positive_folds_needed": need, "guards_ok": v["guards_ok"]})
        if ok:
            decision.update(chosen=best, tier=2, reason="tier 2: adopted on expected value, no claim")
        else:
            decision.update(chosen="comparator", tier=None, reason="no tier-1 variant and the tier-2 candidate fails")
    qual = tier1 if tier1 else ([decision["chosen"]] if decision.get("tier") == 2 else [])
    kinds = {out["variants"][n]["kind"] for n in qual}
    decision["combination_needed"] = len(kinds) > 1
    out["decision"] = decision
    return out


def selection(idx: Index) -> dict[str, Any]:
    """Wave A: the seven variants against base arm C (E1 on folds 1-4)."""
    out = judge_family(idx, VARIANTS, BASE, lambda name: VARIANTS[name][1])
    if out["decision"].get("chosen") == "comparator":
        out["decision"]["chosen"] = "base arm C"
    return out


def versus_anchor(idx: Index) -> dict[str, Any]:
    anchor_inner = ("anchor", FOLDS, lambda k: "anchor_good_disco", "")
    out: dict[str, Any] = {}
    for name, spec in {"base arm C": BASE, **VARIANTS}.items():
        out[name] = {}
        for inner in (True, False):
            for es_m in ANCHOR_SETS:
                d = per_fold_diffs(idx, spec, anchor_inner, es_m, inner=inner,
                                   prefix_b=None if inner else "anchor_rebaseline")
                out[name][f"{'inner3' if inner else 'outer'}:{es_m[0]}:{es_m[1]}"] = clustered(d)
    return out


# ---------------------------------------------------------------------------
# Wave B (S4C_IMPROVE.md amendment B1, D-076)
# ---------------------------------------------------------------------------

E1_FOLDS = (1, 2, 3, 4)
ARM_M = "own_m_mse_per_lead_b1_ext_s0"
#: X2 contains E1, so it is judged on folds 1-4 whatever the comparator.
X2_SPEC = ("ensemble", E1_FOLDS, lambda k: f"own_ens_all_f{k}", "")
#: H4 on each possible wave-A choice (B1 item 2): the comparator's encoder(s) with the tailneg head; on X1 the
#: ensemble re-formed with tailneg heads. On a head-variant choice (H1-H3) H4 would need combined head options,
#: which are not declared runs: such a comparator leaves the wave-B family incomplete until they exist.
H4_ON: dict[str, Any] = {
    "base arm C": ("head", FOLDS, arm_c, "_c_tailneg"),
    "E0 m": ("head", FOLDS, lambda k: ARM_M, "_c_tailneg"),
    "E1 mc": ("head", E1_FOLDS, lambda k: f"own_mc_mse_per_lead_b1_f{k}_s0", "_c_tailneg"),
    "E2 cm_joint": ("head", FOLDS, lambda k: f"own_cm_joint_per_lead_b1_f{k}_s0", "_c_tailneg"),
    "X1 cmens": ("ensemble", FOLDS, lambda k: f"own_cmens_tailneg_f{k}", ""),
    # amendment B1.1: on a head-variant choice, that variant's options plus tail_kl
    "H1 negcode": ("head", FOLDS, arm_c, "_c_negcode_tailneg"),
    "H2 codeonly": ("head", FOLDS, arm_c, "_c_codeonly_tailneg"),
    "H3 leace": ("head", FOLDS, arm_c, "_c_leace_tailneg"),
}
#: H5 aug (B2 item 2) on each possible wave-A choice, as H4; X1 is re-formed with aug heads. H5 on E1 / E2 runs
#: after the read-out (B2 item 4), so a choice of either waits for those runs.
H5_ON: dict[str, Any] = {
    "base arm C": ("head", FOLDS, arm_c, "_c_aug"),
    "E0 m": ("head", FOLDS, lambda k: ARM_M, "_c_aug"),
    "E1 mc": ("head", E1_FOLDS, lambda k: f"own_mc_mse_per_lead_b1_f{k}_s0", "_c_aug"),
    "E2 cm_joint": ("head", FOLDS, lambda k: f"own_cm_joint_per_lead_b1_f{k}_s0", "_c_aug"),
    "X1 cmens": ("ensemble", FOLDS, lambda k: f"own_cmens_aug_f{k}", ""),
    # amendment B2.1: on a head-variant choice, that variant's options plus aug_views
    "H1 negcode": ("head", FOLDS, arm_c, "_c_negcode_aug"),
    "H2 codeonly": ("head", FOLDS, arm_c, "_c_codeonly_aug"),
    "H3 leace": ("head", FOLDS, arm_c, "_c_leace_aug"),
}
#: H6 attnpool (amendment B3) on each choice: the comparator's encoder with the attention head on its token cache;
#: X1 re-formed with attnpool heads; on H1/H2 composed with their train_sources; not run on H3 (LEACE is defined
#: on the CLS feature) -- reported as not applicable.
H6_ON: dict[str, Any] = {
    "base arm C": ("head", FOLDS, arm_c, "_c_attnpool"),
    "E0 m": ("head", FOLDS, lambda k: ARM_M, "_c_attnpool"),
    "E1 mc": ("head", E1_FOLDS, lambda k: f"own_mc_mse_per_lead_b1_f{k}_s0", "_c_attnpool"),
    "E2 cm_joint": ("head", FOLDS, lambda k: f"own_cm_joint_per_lead_b1_f{k}_s0", "_c_attnpool"),
    "X1 cmens": ("ensemble", FOLDS, lambda k: f"own_cmens_attnpool_f{k}", ""),
    "H1 negcode": ("head", FOLDS, arm_c, "_c_negcode_attnpool"),
    "H2 codeonly": ("head", FOLDS, arm_c, "_c_codeonly_attnpool"),
}
#: E3 seed2 (B2 item 1) per choice, as z-scored seed pairs built by ensemble_runs. Case 1 (E0, X1) uses the
#: seed-1 MIMIC encoder started now. Cases 2 (E1: M->C from that encoder, folds 1-4) and 3 (base arm C, E2:
#: a second seed of the fold-specific recipe) start after the read-out. A head-variant choice (H1-H3) has no
#: declared E3 run yet.
E3_ON: dict[str, Any] = {
    "E0 m": ("ensemble", FOLDS, lambda k: f"own_e3_m_f{k}", ""),
    "X1 cmens": ("ensemble", FOLDS, lambda k: f"own_e3_x1_f{k}", ""),
    "E1 mc": ("ensemble", E1_FOLDS, lambda k: f"own_e3_e1_f{k}", ""),
    "base arm C": ("ensemble", FOLDS, lambda k: f"own_e3_c_f{k}", ""),
    "E2 cm_joint": ("ensemble", FOLDS, lambda k: f"own_e3_e2_f{k}", ""),
    "H1 negcode": ("ensemble", FOLDS, lambda k: f"own_e3_c_negcode_f{k}", ""),
    "H2 codeonly": ("ensemble", FOLDS, lambda k: f"own_e3_c_codeonly_f{k}", ""),
    "H3 leace": ("ensemble", FOLDS, lambda k: f"own_e3_c_leace_f{k}", ""),
}
#: E1r (B2 item 1) is read, and in the family, only on a MIMIC-containing choice; otherwise never read.
MIMIC_CHOICES = {"E0 m", "E1 mc", "E2 cm_joint", "X1 cmens"}
E1R_SPEC = ("encoder", FOLDS, lambda k: f"own_mc_replay25_per_lead_b1_f{k}_s0", "")
#: FTw (B2 item 1; R6 B5) on a single chosen encoder after the read-out (never on X1): inner-fold-3 runs of
#: src.train.finetune with configs/finetune/ftw_<encoder>_f<k>.yaml (scripts/experiments/ftw_configs.py). A
#: head-variant choice (H1-H3) has no declared FTw run yet.
FTW_ON: dict[str, Any] = {
    "base arm C": ("finetune", FOLDS, lambda k: f"own_ftw_{arm_c(k)}", "_c_ftw"),
    "E0 m": ("finetune", FOLDS, lambda k: f"own_ftw_{ARM_M}", "_c_ftw"),
    "E1 mc": ("finetune", E1_FOLDS, lambda k: f"own_ftw_own_mc_mse_per_lead_b1_f{k}_s0", "_c_ftw"),
    "E2 cm_joint": ("finetune", FOLDS, lambda k: f"own_ftw_own_cm_joint_per_lead_b1_f{k}_s0", "_c_ftw"),
    # amendment B2.1: on H1 / H2 the fine-tuning and its LP head use the variant's training rows
    "H1 negcode": ("finetune", FOLDS, lambda k: f"own_ftw_negcode_{arm_c(k)}", "_c_negcode_ftw"),
    "H2 codeonly": ("finetune", FOLDS, lambda k: f"own_ftw_codeonly_{arm_c(k)}", "_c_codeonly_ftw"),
}
#: Wave A's combination step (A2 item 4) under D-084's reading: both qualifiers' changes applied to base arm C.
#: Declared per pair of tier-1 qualifiers. The combination is taken only if its mean composite gain over its folds
#: is not below the better single qualifier's on the same folds and A2's guards hold; otherwise the rule's own pick
#: stands.
COMBINATIONS: dict[frozenset, tuple[str, Any]] = {
    frozenset({"E1 mc", "X1 cmens"}): ("cmens_e1", ("ensemble", E1_FOLDS, lambda k: f"own_cmens_e1_f{k}", "")),
}
#: choices a combination step can produce, by name (``spec_of``)
COMBINED_CHOICES: dict[str, Any] = {name: spec for name, spec in COMBINATIONS.values()}
#: amendment B4: the wave-B family on C = cmens_e1, every member C re-formed (raw logit mean), folds 1-4
for _on, _ens in ((H4_ON, "cmens_e1_tailneg"), (H5_ON, "cmens_e1_aug"), (H6_ON, "cmens_e1_attnpool"),
                  (E3_ON, "e3_cmens_e1")):
    _on["cmens_e1"] = ("ensemble", E1_FOLDS, (lambda name: lambda k: f"own_{name}_f{k}")(_ens), "")
E1R_ON: dict[str, Any] = {"cmens_e1": ("ensemble", E1_FOLDS, lambda k: f"own_cmens_e1r_f{k}", "")}
MIMIC_CHOICES = MIMIC_CHOICES | {"cmens_e1"}
#: ensemble choices: FTw is not run on them (B2 item 1)
ENSEMBLE_CHOICES = {"X1 cmens", "cmens_e1"}
WITH_E1 = {"E1 mc", "X2 ens_all", "cmens_e1"}
#: The veto (B1 item 2): H4 is not adopted if its pooled top-5% RBBB share falls by more than this fraction of
#: the comparator's.
VETO_SET, VETO_METRIC, VETO_FRACTION = "L2_code_neg_top5", "share_RBBB", 0.25
TOP_FINDINGS = ("share_RBBB", "share_LBBB", "share_1dAVb", "share_AF")
#: Reported diagnostics (B1 item 4): (eval set, metric).
DIAGNOSTICS = (("L2_sami_hard_normal_ecg", "tpr_at_5"), ("L2_sami_hard_abnormal_ecg", "tpr_at_5"),
               ("L2_sami_pheno", "tpr_at_5"), ("L2_P3_gap", "delta_tpr_at_5"),
               ("P4_probe_source", "balanced_accuracy"),
               ("S4C_stability_synthacq", "mean_abs_dlogit"))  # B2 item 2: H5's stability diagnostic
ELSA = ("L2_P2n_code_near_normal", "tpr_at_5")


def comparator_of(wave_a: dict[str, Any]) -> tuple[str | None, str]:
    """``(comparator name, status)`` from wave A's decision (B1 item 1), after its combination step if any."""
    d = wave_a["decision"]
    if d.get("chosen") is None:
        return None, "waiting for the wave-A read-out"
    if d.get("combination_needed"):
        if d.get("final_choice"):
            return d["final_choice"], "ok (after wave A's combination step)"
        return None, "comparator pending: wave A's combination step has to be run and judged first"
    return d["chosen"], "ok"


def spec_of(name: str):
    if name == "base arm C":
        return BASE
    return VARIANTS[name] if name in VARIANTS else COMBINED_CHOICES[name]


def combination_step(idx: Index, sel: dict[str, Any]) -> dict[str, Any] | None:
    """Wave A's combination step (A2 item 4, D-084), when its decision requires one. Adds ``combination`` to
    ``sel`` and ``final_choice`` to its decision, so the wave-B comparator resolves from the registry alone."""
    d = sel["decision"]
    if not d.get("combination_needed"):
        return None
    qual = frozenset(d["tier1"]) if d.get("tier1") else frozenset([d.get("chosen")])
    if qual not in COMBINATIONS:
        out = {"qualifiers": sorted(qual), "status": "no declared combination recipe for these qualifiers"}
        sel["combination"] = out
        return out
    name, spec = COMBINATIONS[qual]
    folds = spec[1]
    a, b = _restrict(spec, folds), _restrict(BASE, folds)
    prim = clustered(per_fold_diffs(idx, a, b, PRIMARY, inner=True))
    guards = {f"{es}:{m}": clustered(per_fold_diffs(idx, a, b, (es, m), inner=True)) for (es, m) in GUARDS}
    complete = prim.get("n_folds", 0) == len(folds) and all(g.get("n_folds", 0) == len(folds) for g in guards.values())
    guards_ok = complete and all(guards[f"{es}:{m}"]["mean"] >= thr for (es, m), thr in GUARDS.items())
    singles = {q: clustered(per_fold_diffs(idx, _restrict(VARIANTS[q], folds), b, PRIMARY, inner=True))
               for q in sorted(qual)}
    best = max(singles, key=lambda q: singles[q].get("mean", -math.inf))
    out = {"qualifiers": sorted(qual), "recipe": name, "folds": list(folds), "complete": complete, "primary": prim,
           "guards": guards, "guards_ok": guards_ok, "singles_same_folds": singles, "best_single": best}
    if not complete or not all(singles[q].get("n_folds", 0) == len(folds) for q in qual):
        out["status"] = "incomplete: the combination's runs or the singles' rows are missing"
    else:
        taken = guards_ok and prim["mean"] >= singles[best]["mean"]
        out["taken"] = bool(taken)
        out["status"] = ("taken: gain not below the better single qualifier's, guards hold" if taken else
                         "not taken: below the better single qualifier or a guard fails")
        d["final_choice"] = name if taken else d["chosen"]
    sel["combination"] = out
    return out


def wave_b_family(comp: str) -> dict[str, Any]:
    """B2 item 3: X2, H4, H5, E3, plus E1r on a MIMIC-containing choice and FTw on a single-encoder choice.
    A member whose spec is ``None`` has no run yet for this choice and keeps the family incomplete."""
    fam = {"X2 ens_all": X2_SPEC, "H4 tailneg": H4_ON.get(comp), "H5 aug": H5_ON.get(comp)}
    if comp != "H3 leace":
        fam["H6 attnpool"] = H6_ON.get(comp)
    fam["E3 seed2"] = E3_ON.get(comp)
    if comp in MIMIC_CHOICES:
        fam["E1r mc_replay25"] = E1R_ON.get(comp, E1R_SPEC)
    if comp not in ENSEMBLE_CHOICES and comp != "H3 leace":
        fam["FTw ft_wise"] = FTW_ON.get(comp)
    return fam


def not_applicable(comp: str) -> list[str]:
    out = [] if comp in MIMIC_CHOICES else ["E1r mc_replay25 (choice contains no MIMIC; never read)"]
    if comp in ENSEMBLE_CHOICES:
        out.append("FTw ft_wise (ensemble choice: not run)")
    if comp == "H3 leace":
        out.append("H6 attnpool (LEACE is defined on the CLS feature; B3)")
        out.append("FTw ft_wise (LEACE is fitted on the frozen features that fine-tuning changes; B2.1)")
    return out


def wave_b_folds(comp: str):
    def folds_for(name: str) -> tuple[int, ...]:
        return E1_FOLDS if (name in WITH_E1 or comp in WITH_E1) else FOLDS
    return folds_for


def pooled_top_shares(idx: Index, spec, folds, metric: str) -> dict[str, Any] | None:
    """``sum(n_pos) / sum(n_total)`` of ``L2_code_neg_top5`` ``metric`` over (fold, seed); ``None`` if a row is
    missing."""
    _, f_ok, model, suf = spec
    k_n = [0, 0]
    for k in folds:
        if k not in f_ok:
            return None
        for h in SEEDS:
            r = idx.by.get((model(k), split_name(k, True, suf), VETO_SET, metric), {}).get(h)
            if r is None or r.get("n_pos") is None or r.get("n_total") is None:
                return None
            k_n[0] += int(r["n_pos"])
            k_n[1] += int(r["n_total"])
    return {"share": k_n[0] / k_n[1] if k_n[1] else float("nan"), "count": k_n[0], "n_top": k_n[1]}


def h4_veto(idx: Index, h4_spec, comparator, folds) -> dict[str, Any]:
    """B1 item 2's mechanical veto plus R6 B3's reported shares (LBBB, 1dAVb, AF), pooled over the pairs read."""
    if h4_spec is None:
        return {"veto": None, "status": "H4 not available for this comparator"}
    shares = {m: {"h4": pooled_top_shares(idx, h4_spec, folds, m), "comparator": pooled_top_shares(idx, comparator, folds, m)}
              for m in TOP_FINDINGS}
    v = shares[VETO_METRIC]
    if v["h4"] is None or v["comparator"] is None:
        return {"veto": None, "status": "incomplete: L2_code_neg_top5 rows missing", "shares": shares}
    threshold = (1.0 - VETO_FRACTION) * v["comparator"]["share"]
    return {"veto": bool(v["h4"]["share"] < threshold), "status": "ok", "threshold": threshold, "shares": shares}


def exact_elsa(idx: Index, spec, comparator, folds) -> dict[str, Any]:
    """R6 §7.2 item 3: ties and the exact fold-level sign-flip p on the ELSA analogue (as D-058)."""
    from scripts.experiments.s19_report import sign_flip_p

    a, b = _restrict(spec, folds), _restrict(comparator, folds)
    pairs, fold_means = [], []
    for k in folds:
        ds = []
        for h in SEEDS:
            x = idx.value(a[2](k), split_name(k, True, a[3]), *ELSA, h)
            y = idx.value(b[2](k), split_name(k, True, b[3]), *ELSA, h)
            if x is None or y is None:
                return {"complete": False}
            ds.append(x - y)
        pairs += ds
        fold_means.append(float(np.mean(ds)))
    nz = sum(1 for t in fold_means if t != 0.0)
    return {"complete": True, "n_pairs": len(pairs), "zero_pairs": sum(1 for t in pairs if t == 0.0),
            "zero_folds": len(fold_means) - nz, "sf_p_fold_two_sided": sign_flip_p(fold_means),
            "sf_min_fold": 2.0 / 2 ** nz if nz else 1.0}


def diagnostics(idx: Index, family: dict[str, Any], comparator, folds_for) -> dict[str, Any]:
    out = {}
    for name, spec in family.items():
        if spec is None:
            continue
        folds = tuple(folds_for(name))
        a, b = _restrict(spec, folds), _restrict(comparator, folds)
        out[name] = {f"{es}:{m}": clustered(per_fold_diffs(idx, a, b, (es, m), inner=True)) for es, m in DIAGNOSTICS}
        out[name]["elsa_exact"] = exact_elsa(idx, spec, comparator, folds)
    return out


def levels(idx: Index, spec, folds, es_m=PRIMARY) -> dict[str, Any]:
    """Mean of ``es_m`` over (fold, seed) on inner fold 3, folds ``folds`` (reported secondaries)."""
    vals = [idx.value(spec[2](k), split_name(k, True, spec[3]), *es_m, h) for k in folds for h in SEEDS]
    if any(v is None for v in vals):
        return {"complete": False}
    return {"complete": True, "mean": float(np.mean(vals)), "n": len(vals)}


def wave_b(idx: Index, wave_a: dict[str, Any]) -> dict[str, Any]:
    comp, status = comparator_of(wave_a)
    out: dict[str, Any] = {"comparator": comp, "status": status}
    if comp is None:
        return out
    out["not_applicable"] = not_applicable(comp)
    comparator = spec_of(comp)
    family = wave_b_family(comp)
    folds_for = wave_b_folds(comp)
    veto = h4_veto(idx, family["H4 tailneg"], comparator, folds_for("H4 tailneg"))
    out["h4_veto"] = veto
    judged = judge_family(idx, family, comparator, folds_for, vetoed={"H4 tailneg": bool(veto.get("veto"))})
    if veto.get("veto") is None and family["H4 tailneg"] is not None:
        judged["holm_complete"] = False  # the veto is part of H4's read-out
        judged["decision"].update(chosen=None, reason="read-out incomplete: H4's veto rows are missing")
    if judged["decision"].get("chosen") == "comparator":
        judged["decision"]["chosen"] = comp
    # B3 item 2 / B4: in wave B every variant is a different change to C, so any two tier-1 qualifiers call for the
    # combination step (D-084's reading: both changes applied to C), whatever their spec kinds
    t1 = judged["decision"].get("tier1", [])
    judged["decision"]["combination_needed"] = len(t1) > 1
    if len(t1) > 1:
        judged["decision"]["combination_qualifiers"] = list(t1)
    out.update(judged)
    x1 = VARIANTS["X1 cmens"]
    out["secondaries"] = {
        "X2 - X1": clustered(per_fold_diffs(idx, X2_SPEC, x1, PRIMARY, inner=True)),
        "member composites (folds 1-4)": {
            n: levels(idx, s, E1_FOLDS) for n, s in (("arm C", BASE), ("arm M (E0)", VARIANTS["E0 m"]),
                                                     ("E1", VARIANTS["E1 mc"]), ("E2", VARIANTS["E2 cm_joint"]),
                                                     ("X1", x1), ("X2", X2_SPEC))}}
    out["diagnostics"] = diagnostics(idx, family, comparator, folds_for)
    return out


def _count(idx: Index, spec, es_m) -> int:
    return sum(1 for k in spec[1] for h in SEEDS
               if idx.by.get((spec[2](k), split_name(k, True, spec[3]), *es_m), {}).get(h) is not None)


def wave_b_status(idx: Index) -> list[str]:
    """Completeness of every wave-B input, with no values (``--status-only``): runs with a primary row and
    runs with the veto's ``L2_code_neg_top5`` row, for X2, H4 on each possible comparator, and the
    comparators themselves."""
    lines = []
    specs = (("X2 ens_all", X2_SPEC), *((f"H4 on {c}", s) for c, s in H4_ON.items()),
             *((f"H5 on {c}", s) for c, s in H5_ON.items()), *((f"H6 on {c}", s) for c, s in H6_ON.items()),
             *((f"E3 on {c}", s) for c, s in E3_ON.items()),
             ("E1r mc_replay25", E1R_SPEC), *((f"E1r on {c}", s) for c, s in E1R_ON.items()),
             *((f"C = {c}", s) for c, s in COMBINED_CHOICES.items()), ("base arm C", BASE), *VARIANTS.items())
    for name, spec in specs:
        n = len(spec[1]) * len(SEEDS)
        lines.append(f"{name}: primary_rows={_count(idx, spec, PRIMARY)}/{n} "
                     f"veto_rows={_count(idx, spec, (VETO_SET, VETO_METRIC))}/{n}")
    return lines


def fmt(c: dict[str, Any]) -> str:
    if "mean" not in c:
        return "—"
    s = f"{c['mean']:+.4f}"
    if "ci95" in c:
        s += f" [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"
    return s + f" ({c['n_positive_folds']}/{c['n_folds']} folds > 0)"


def markdown(sel: dict[str, Any], anc: dict[str, Any], diag_a: dict[str, Any] | None = None,
             wb: dict[str, Any] | None = None) -> str:
    L = ["# S4C wave A read-out (S4C_IMPROVE.md §3, A1–A3)", "",
         "Paired differences variant − base arm C on inner fold 3, mean over head seeds per outer fold, "
         "then fold-clustered (t, n_folds − 1 df). Registry rows only.", "",
         "| variant | T3 composite diff [95% CI] | one-sided p | Holm p | L2_code_hard | L2_sami_hard | "
         "L2_P2n_code | L2_P2_nn | AUROC | guards | tier 1 | L2_hard (report) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in sel["variants"].items():
        g = v["guards"]
        hp = v["holm_p"]
        L.append(f"| {name} | {fmt(v['primary'])} | {v['primary'].get('p_one_sided', float('nan')):.4f} | "
                 f"{'—' if hp is None else f'{hp:.4f}'} | "
                 + " | ".join(f"{g[f'{es}:{m}'].get('mean', float('nan')):+.4f}" for (es, m) in GUARDS)
                 + f" | {'ok' if v['guards_ok'] else 'FAIL' if v['complete'] else 'incomplete'} | "
                 f"{'yes' if v['tier1'] else 'no'} | {v['report']['L2_hard:tpr_at_5'].get('mean', float('nan')):+.4f} |")
    d = sel["decision"]
    L += ["", f"**Decision:** {d.get('chosen')} (tier {d.get('tier')}) — {d.get('reason')}.", ""]
    if "tier2_checks" in d:
        L.append(f"Tier-2 candidate {d['tier2_candidate']}: {json.dumps(d['tier2_checks'])}")
        L.append("")
    if d.get("combination_needed"):
        c = sel.get("combination") or {}
        if c.get("recipe"):
            L.append(f"**Combination step** (D-084): `{c['recipe']}` on folds {c['folds']}: "
                     f"{fmt(c['primary'])}; guards {'ok' if c['guards_ok'] else 'FAIL'}; better single qualifier "
                     f"{c['best_single']} {fmt(c['singles_same_folds'][c['best_single']])} -- {c['status']}. "
                     f"**Final wave-A choice: {d.get('final_choice')}.**")
        else:
            L.append(f"**Combination step required** ({c.get('status', 'two qualifiers of different kinds')}).")
        L.append("")
    L += ["## Against good_disco (A1 item 3; reported, not used for the decision)", "",
          "| recipe | protocol | T3 | L2_hard | L2_P2_nn | L2_P2n_code | all-records TPR@5% | AUROC |",
          "|---|---|---|---|---|---|---|---|"]
    for name, cells in anc.items():
        for proto in ("inner3", "outer"):
            L.append(f"| {name} | {proto} | " + " | ".join(
                fmt(cells[f"{proto}:{es}:{m}"]) for (es, m) in ANCHOR_SETS) + " |")
    if diag_a is not None:
        L += ["", "## Wave A diagnostics (B1 item 4; reported, never decisive)", ""] + diag_table(diag_a)
    if wb is not None:
        L += [""] + markdown_wave_b(wb)
    return "\n".join(L) + "\n"


def diag_table(diag: dict[str, Any]) -> list[str]:
    L = ["Paired differences against the family's comparator (inner fold 3, fold-clustered). ELSA analogue: "
         "zero (fold, seed) pairs, zero fold means, exact two-sided sign-flip p over fold means (minimum "
         "attainable in brackets).", "",
         "| recipe | " + " | ".join(f"{es}:{m}" for es, m in DIAGNOSTICS) + " | ELSA ties / exact p |",
         "|---|" + "---|" * (len(DIAGNOSTICS) + 1)]
    for name, cells in diag.items():
        e = cells["elsa_exact"]
        ex = (f"{e['zero_pairs']}/{e['n_pairs']} pairs, {e['zero_folds']} folds; p={e['sf_p_fold_two_sided']:.4f} "
              f"(min {e['sf_min_fold']:.4f})") if e.get("complete") else "—"
        L.append(f"| {name} | " + " | ".join(fmt(cells[f"{es}:{m}"]) for es, m in DIAGNOSTICS) + f" | {ex} |")
    return L


def markdown_wave_b(wb: dict[str, Any]) -> list[str]:
    L = ["# S4C wave B read-out (S4C_IMPROVE.md amendment B1)", "",
         f"Comparator: **{wb.get('comparator')}** ({wb['status']}). Holm over the wave-B family only; folds 1-4 "
         "whenever the variant or the comparator contains E1.", ""]
    if wb.get("comparator") is None:
        return L
    L += ["| variant | folds | T3 composite diff [95% CI] | one-sided p | Holm p | L2_code_hard | L2_sami_hard | "
          "L2_P2n_code | L2_P2_nn | AUROC | guards | vetoed | tier 1 | L2_hard (report) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in wb["variants"].items():
        if v.get("unavailable"):
            L.append(f"| {name} | — | no run yet for this comparator (declared after the read-out) "
                     "| | | | | | | | | | | |")
            continue
        g, hp = v["guards"], v["holm_p"]
        L.append(f"| {name} | {','.join(map(str, v['folds']))} | {fmt(v['primary'])} | "
                 f"{v['primary'].get('p_one_sided', float('nan')):.4f} | {'—' if hp is None else f'{hp:.4f}'} | "
                 + " | ".join(f"{g[f'{es}:{m}'].get('mean', float('nan')):+.4f}" for (es, m) in GUARDS)
                 + f" | {'ok' if v['guards_ok'] else 'FAIL' if v['complete'] else 'incomplete'} | "
                 f"{'yes' if v['vetoed'] else 'no'} | {'yes' if v['tier1'] else 'no'} | "
                 f"{v['report']['L2_hard:tpr_at_5'].get('mean', float('nan')):+.4f} |")
    d = wb["decision"]
    L += ["", f"**Decision:** {d.get('chosen')} (tier {d.get('tier')}) — {d.get('reason')}.", ""]
    if "tier2_checks" in d:
        L += [f"Tier-2 candidate {d['tier2_candidate']}: {json.dumps(d['tier2_checks'])}", ""]
    if d.get("combination_needed"):
        L += ["**Combination step required** (two qualifiers of different kinds): run it and judge on T3.", ""]
    if wb.get("not_applicable"):
        L += ["Not applicable (B2 item 1): " + "; ".join(wb["not_applicable"]) + ".", ""]
    v = wb.get("h4_veto", {})
    L += ["## H4 mechanism check and veto (B1 item 2; R6 B3)", "",
          f"Status: {v.get('status')}. Veto: {v.get('veto')} (H4's pooled top-5% RBBB share below "
          f"{1 - VETO_FRACTION:.2f} x the comparator's"
          + (f" = {v['threshold']:.4f}" if "threshold" in v else "") + ").", "",
          "| finding | H4 share (count / top set) | comparator share (count / top set) |", "|---|---|---|"]
    for m, sh in (v.get("shares") or {}).items():
        cell = lambda x: "—" if x is None else f"{x['share']:.4f} ({x['count']}/{x['n_top']})"  # noqa: E731
        L.append(f"| {m} | {cell(sh['h4'])} | {cell(sh['comparator'])} |")
    sec = wb.get("secondaries", {})
    L += ["", "## Secondaries (B1 item 2; reported)", "", f"X2 − X1 (T3 composite, folds 1-4): {fmt(sec.get('X2 - X1', {}))}", "",
          "| member | T3 composite, mean over folds 1-4 x 3 seeds |", "|---|---|"]
    for n, lv in sec.get("member composites (folds 1-4)", {}).items():
        L.append(f"| {n} | {lv['mean']:.4f} |" if lv.get("complete") else f"| {n} | incomplete |")
    L += ["", "## Wave B diagnostics (B1 item 4; reported, never decisive)", ""] + diag_table(wb.get("diagnostics", {}))
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REPO / "results" / "registry.jsonl")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "experiments" / "s4c_wave_a_readout")
    ap.add_argument("--status-only", action="store_true",
                    help="print only which variants are complete (no values; the coordinator's blinding request)")
    a = ap.parse_args(argv)
    idx = Index(R.read(a.registry))
    sel = selection(idx)
    if a.status_only:
        for name, v in sel["variants"].items():
            print(f"{name}: complete={v['complete']} folds_with_primary={v['primary'].get('n_folds', 0)}/"
                  f"{len(v['folds'])}")
        print("-- wave B inputs (B1) --")
        for line in wave_b_status(idx):
            print(line)
        return 0
    anc = versus_anchor(idx)
    diag_a = diagnostics(idx, VARIANTS, BASE, lambda name: VARIANTS[name][1])
    combination_step(idx, sel)  # recorded in sel (the wave-A JSON): the wave-B comparator resolves from it
    wb = wave_b(idx, sel)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps({"selection": sel, "versus_anchor": anc, "diagnostics": diag_a,
                                                      "wave_b": wb}, indent=1))
    md = markdown(sel, anc, diag_a, wb)
    a.out.with_suffix(".md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
