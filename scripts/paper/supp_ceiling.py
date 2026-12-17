"""Supplement S6 tables ("Interventions that did not move the ceiling"), from the raw registry rows.

``tab_adversary`` (T7, S4.2 / S4.2b): the adversarial continued-pretraining arms on fold 0, each pooled over its
three pretrained encoders x three head seeds, beside the matched no-adversary control (the S4.1 ``none`` arm,
reconstruction only, the same 10-epoch continued pretraining from the CinC encoder, ``obj_none_b0_s<p>_f0_s<h>``;
05_EXPERIMENTS S4.2, D-024) and the fold-0 CinC encoder for context. Panel A: the battery as in ``objective.tex``
plus the P4 source probe. Panel B: the near-normal cells behind the fold-0 pattern (DA, normal_ecg definition)
and the matched-pair differences from the control, paired by (pretraining seed, head seed).

``tab_head_search`` (D-026 A / D-032): panel A, the inner-fold head-recipe search read-out registered by
``scripts/experiments/register_head_search.py`` (``task=S9.headsearch``; statistics over recipes, differences
from the anchor recipe on the same inner fold); panel B, the five-fold confirmation of the three emitted
candidates beside the CinC head and the CinC head with demographics (S4X wave 0), 5 reporting folds x 3 head
seeds each.

Rows: the newest non-provisional row of each identity -- (run_id, split, eval_set, metric) for head fits, plus
seed and the newest ``config_sha`` for the S9 analysis rows -- of the exact run ids named below. A level pools its
runs (mean, CI envelope = lowest ci_low, highest ci_high, as ``build.fmt``); a cell with fewer runs than its
design, or a row without an interval, is ``\\blocked[...]``. Matched-pair differences are means of per-pair
differences with the range of the pairs (not an interval) and the count of pairs above zero.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from scripts.paper.tables_s9 import blocked, f3, f3ci, write_table

SCRIPT = "scripts/paper/supp_ceiling.py"
FOLD0 = "outer_fold_0"

# --------------------------------------------------------------------------
# Row collection
# --------------------------------------------------------------------------

#: S4.2 heads (task S4.2), the matched control (S4.1 ``none``) and the fold-0 CinC encoder; all on ``outer_fold_0``.
ADV_REF = re.compile(r"^obj_none_b0_s(?P<p>\d+)_f0_s(?P<h>\d+)$")
ADV_ANCHOR = re.compile(r"^anchor_rebaseline_f0_s(?P<h>\d+)$")
#: (target label, weight, run-id pattern, stronger-weight post-freeze runs (S4.2b, exploratory))
ADV_ARMS: tuple[tuple[str, float, re.Pattern, bool], ...] = (
    ("Synthesised acquisition", 0.03, re.compile(r"^s42_adv_synth_w0\.03_s(?P<p>\d+)_f0_s(?P<h>\d+)$"), False),
    ("Synthesised acquisition", 0.1, re.compile(r"^s42_adv_synth_w0\.1_s(?P<p>\d+)_f0_s(?P<h>\d+)$"), False),
    ("Synthesised acquisition", 0.3, re.compile(r"^s42_adv_synth_w0\.3_s(?P<p>\d+)_f0_s(?P<h>\d+)$"), False),
    ("Synthesised acquisition", 1.0,
     re.compile(r"^long_adv_synth_per_lead_b0_w1_dann_s(?P<p>\d+)_f0_s(?P<h>\d+)$"), True),
    ("Synthesised acquisition", 3.0,
     re.compile(r"^long_adv_synth_per_lead_b0_w3_dann_s(?P<p>\d+)_f0_s(?P<h>\d+)$"), True),
    ("Observed cohort", 0.1, re.compile(r"^s42_adv_cohort_w0\.1_s(?P<p>\d+)_f0_s(?P<h>\d+)$"), False),
    ("Observed acquisition", 0.1, re.compile(r"^s42_adv_acquisition_w0\.1_s(?P<p>\d+)_f0_s(?P<h>\d+)$"), False),
)
#: Runs per S4.2 arm and in the control: 3 pretrained encoders x 3 head seeds; the CinC encoder: 3 head seeds.
ARM_RUNS, ANCHOR_F0_RUNS = 9, 3

#: Five-fold head runs (reporting folds, 5 x 3): CinC head, the D-032 candidates, the CinC head + demographics.
FIVE_FOLD_RUNS = 15
HS_ANCHOR = re.compile(r"^anchor_rebaseline_f(?P<k>\d+)_s(?P<h>\d+)$")
HS_CANDIDATES = (("nl_both_pw", "Both features, weighted BCE, 15 epochs"),
                 ("l1w_cls_pw", "Learned L1 lead weights, CLS, weighted BCE"),
                 ("contrast_both_nnpu", "Lead contrast, both features, nnPU, 5 epochs"))
HS_DEMO = re.compile(r"^anchor_demo_f(?P<k>\d+)_s(?P<h>\d+)$")
HS_RUN_ID = "analysis_headsearch_d032_v1"

_ANY = re.compile(r"^(?:obj_none_b0_s\d+_f0_s\d+|anchor_rebaseline_f\d+_s\d+|s42_adv_|long_adv_synth_|"
                  r"improve_head_(?:nl_both_pw|l1w_cls_pw|contrast_both_nnpu)_f\d+_s\d+$|anchor_demo_f\d+_s\d+$)")


class Rows:
    """Newest non-provisional row per identity of the run ids this module reads."""

    def __init__(self, rows: list[dict]):
        runs: dict[tuple, tuple] = {}
        analysis: list[tuple[int, dict]] = []
        for i, r in enumerate(rows):
            rid = str(r.get("run_id", ""))
            if r.get("provisional"):
                continue
            if rid == HS_RUN_ID:
                analysis.append((i, r))
            elif _ANY.match(rid):
                ident = (rid, r["split"], r["eval_set"], r["metric"])
                key = (str(r["timestamp"]), i)
                if ident not in runs or key >= runs[ident][0]:
                    runs[ident] = (key, r)
        self.runs = {k: v[1] for k, v in runs.items()}
        self.by_cell: dict[tuple[str, str], list[dict]] = {}
        for (rid, split, es, metric), r in self.runs.items():
            self.by_cell.setdefault((es, metric), []).append(r)
        # analysis rows: newest config_sha, then newest row per (split, seed, eval_set, metric)
        self.hs: dict[tuple[str, str, str], dict] = {}
        if analysis:
            sha = max(analysis, key=lambda t: (str(t[1]["timestamp"]), t[0]))[1]["config_sha"]
            best: dict[tuple, tuple] = {}
            for i, r in analysis:
                if r["config_sha"] != sha:
                    continue
                ident = (r["split"], r["eval_set"], r["metric"], int(r["seed"]))
                if ident not in best or (str(r["timestamp"]), i) >= best[ident][0]:
                    best[ident] = ((str(r["timestamp"]), i), r)
            self.hs = {(k[0], k[1], k[2]): v[1] for k, v in best.items()}

    def matching(self, eval_set: str, metric: str, rx: re.Pattern,
                 split: Callable[[re.Match], str]) -> dict[tuple, dict]:
        """``{match groups: row}`` for the runs whose id matches ``rx`` on the split ``split(match)`` names."""
        out: dict[tuple, dict] = {}
        for r in self.by_cell.get((eval_set, metric), []):
            m = rx.match(r["run_id"])
            if m and r["split"] == split(m):
                out[tuple(int(v) for v in m.groups())] = r
        return out


_CACHE: dict[int, Rows] = {}


def rows_of(rows: list[dict]) -> Rows:
    if id(rows) not in _CACHE:
        _CACHE.clear()
        _CACHE[id(rows)] = Rows(rows)
    return _CACHE[id(rows)]


def _fold0(m: re.Match) -> str:
    return FOLD0


def _z(x: float) -> float:
    """Round to the printed precision so a tiny negative never prints as ``-0.000``."""
    return round(float(x), 3) + 0.0


def _level(runs: dict[tuple, dict], n: int) -> Optional[tuple[float, float, float]]:
    """Mean with the CI envelope over exactly the ``n`` runs of the design, every row with an interval."""
    if len(runs) != n or any(r.get("ci_low") is None or r.get("ci_high") is None for r in runs.values()):
        return None
    v = [float(r["value"]) for r in runs.values()]
    return (_z(np.mean(v)), _z(min(r["ci_low"] for r in runs.values())),
            _z(max(r["ci_high"] for r in runs.values())))


def paired(arm: dict[tuple, dict], ref: dict[tuple, dict], n: int = ARM_RUNS) -> Optional[dict]:
    """Arm minus control over matched (pretraining seed, head seed) pairs: mean, range, pairs above zero."""
    keys = sorted(set(arm) & set(ref))
    if len(keys) != n:
        return None
    d = np.array([float(arm[k]["value"]) - float(ref[k]["value"]) for k in keys])
    return {"mean": float(d.mean()), "min": float(d.min()), "max": float(d.max()), "above": int((d > 0).sum()),
            "n": len(keys)}


def _signed(x: float) -> str:
    return f"{_z(x):+.3f}"


def paired_cell(p: Optional[dict], what: str = "matched pairs") -> str:
    if p is None:
        return blocked(what)
    return f"{_signed(p['mean'])} \\small{{({_signed(p['min'])} to {_signed(p['max'])})}}"


def above_cell(p: Optional[dict], what: str = "matched pairs") -> str:
    return blocked(what) if p is None else f"{p['above']}/{p['n']}"


# --------------------------------------------------------------------------
# T7: S4.2 adversarial arms
# --------------------------------------------------------------------------

ADV_PANEL_A = (("P2_near_normal", "tpr_at_5", "P2 near-normal"),
               ("L2_P2_near_normal", "tpr_at_5", "L2 P2 near-normal"),
               ("P2_abnormal", "tpr_at_5", "P2 abnormal"),
               ("L2_P2_abnormal", "tpr_at_5", "L2 P2 abnormal"),
               ("P3_hard_negatives", "tpr_at_5", "P3 hard neg."),
               ("L2_hard", "tpr_at_5", "L2 hard neg."),
               ("P5_worst_group", "tpr_at_5", "P5 worst group"),
               ("P4_probe_source", "balanced_accuracy", "Source probe (bal.\\ acc.)"))
ADV_PANEL_B_LEVELS = (("DA_P2_near_normal", "tpr_at_5", "DA P2 near-normal"),
                      ("L2_P2n_near_normal", "tpr_at_5", "L2 P2n near-normal"),
                      ("DA_P2n_near_normal", "tpr_at_5", "DA P2n near-normal"),
                      ("L2_P2_gap", "delta_tpr_at_5", "L2 P2 gap"))
#: (eval_set, metric) of the two matched-pair columns: the fold-0 pattern and the co-primary.
ADV_PANEL_B_PAIRS = (("L2_P2_near_normal", "tpr_at_5"), ("L2_P2n_near_normal", "tpr_at_5"))


def adv_runs(R: Rows, eval_set: str, metric: str) -> dict[str, dict[tuple, dict]]:
    """``{"ref": control runs, "anchor": CinC fold-0 runs, "<i>": runs of ADV_ARMS[i]}`` for one cell."""
    out = {"ref": R.matching(eval_set, metric, ADV_REF, _fold0),
           "anchor": R.matching(eval_set, metric, ADV_ANCHOR, _fold0)}
    for i, (_, _, rx, _) in enumerate(ADV_ARMS):
        out[str(i)] = R.matching(eval_set, metric, rx, _fold0)
    return out


def _n_of(name: str) -> int:
    return ANCHOR_F0_RUNS if name == "anchor" else ARM_RUNS


def adv_level(R: Rows, name: str, eval_set: str, metric: str) -> Optional[tuple]:
    return _level(adv_runs(R, eval_set, metric)[name], _n_of(name))


def adv_paired(R: Rows, i: int, eval_set: str, metric: str) -> Optional[dict]:
    runs = adv_runs(R, eval_set, metric)
    return paired(runs[str(i)], runs["ref"])


def _w(w: float) -> str:
    return f"{w:g}"


def build_adversary(rows: list[dict], out: Path) -> int:
    R = rows_of(rows)
    labels = [("anchor", "CinC encoder, fold 0 (3 head seeds)", "--"),
              ("ref", "No adversary (reconstruction only; matched control)", "0")]
    labels += [(str(i), t + (" (stronger weight, exploratory)" if expl else ""), _w(w))
               for i, (t, w, _, expl) in enumerate(ADV_ARMS)]
    body: list[str] = []
    for name, label, w in labels:
        cells = [f3ci(adv_level(R, name, es, m), f"T7 {name} {es}") for es, m, _ in ADV_PANEL_A]
        body.append(f"{label} & {w} & " + " & ".join(cells) + r" \\")
        if name == "ref":
            body.append(r"\addlinespace")
    ncol = 2 + len(ADV_PANEL_A)
    body += [r"\midrule",
             f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{B.\\ Near-normal detection and matched pairs "
             f"(adversary minus control, same pretraining and head seed)}}}} \\\\",
             "Adversary target & $w$ & " + " & ".join(h for _, _, h in ADV_PANEL_B_LEVELS)
             + r" & $\Delta$ L2 P2 near-normal & Pairs $>0$ & $\Delta$ L2 P2n near-normal & Pairs $>0$ \\",
             r"\midrule"]
    for name, label, w in labels:
        cells = [f3ci(adv_level(R, name, es, m), f"T7 {name} {es}", signed=(m == "delta_tpr_at_5"))
                 for es, m, _ in ADV_PANEL_B_LEVELS]
        if name in ("anchor", "ref"):
            cells += ["--"] * (2 * len(ADV_PANEL_B_PAIRS))
        else:
            for es, m in ADV_PANEL_B_PAIRS:
                p = adv_paired(R, int(name), es, m)
                cells += [paired_cell(p, f"T7 pairs {es}"), above_cell(p, f"T7 pairs {es}")]
        body.append(f"{label} & {w} & " + " & ".join(cells) + r" \\")
        if name == "ref":
            body.append(r"\addlinespace")
    header = [f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{A.\\ Battery and source probe}}}}",
              "Adversary target & $w$ & " + " & ".join(h for _, _, h in ADV_PANEL_A)]
    source = ("results/registry.jsonl, split outer_fold_0, newest non-provisional row per (run_id, split, eval_set, "
              "metric): S4.2 heads s42_adv_{synth_w0.03,synth_w0.1,synth_w0.3,cohort_w0.1,acquisition_w0.1}_s<p>_f0_s<h> "
              "and S4.2b long_adv_synth_per_lead_b0_w{1,3}_dann_s<p>_f0_s<h> (task S4.2; L2/DA rows task S1.8); "
              "control obj_none_b0_s<p>_f0_s<h> (S4.1 none arm, beta 0); CinC encoder anchor_rebaseline_f0_s<h>. "
              "Level: mean over the 9 runs (3 encoders x 3 head seeds; CinC 3 head seeds) with the envelope of the "
              "per-run 1000x bootstrap intervals. Pairs: per (pretraining seed, head seed) difference from the "
              "control; mean, (min to max) over the 9 pairs, and pairs above zero; not an interval.")
    return write_table(out, "l" + "r" * (ncol - 1), header, body, source,
                       notes=("Fold 0 only. Panel A mirrors objective.tex (no P1: run on the first encoder of each "
                              "arm only). The S4.2b rows are 10-epoch runs at stronger weights (05_EXPERIMENTS "
                              "S4.2b), post-freeze and exploratory. The fold-0 L2 near-normal pattern was tested on "
                              "folds 1-4 in S4.2c and read as fold-0 noise (D-072).",
                              "Generator: scripts/paper/supp_ceiling.py."))


# --------------------------------------------------------------------------
# Head-recipe search (D-026 A / D-032)
# --------------------------------------------------------------------------

HS_FOLD0, HS_FOLD1 = "outer_fold_0_inner0", "outer_fold_1_inner1"
HS_QUANTITIES = (("tpr_at_5", "$\\Delta$TPR@5\\%"), ("auroc", "$\\Delta$AUROC"),
                 ("p2_near_normal", "$\\Delta$P2 near-normal"), ("p2_abnormal", "$\\Delta$P2 abnormal"),
                 ("p2_gap", "$\\Delta$P2 gap"), ("worst_group", "$\\Delta$P5 worst group"))
HS_FAMILIES = (("non_linear", "Per-lead MLP ensemble (CinC head type), new schedules"),
               ("lead_attention", "Lead attention (LAMAE)"),
               ("concat_mlp", "MLP on concatenated leads"),
               ("pooled", "Pooled lead logits (max, LSE, noisy-OR, learned weights)"),
               ("pooled_contrast", "Pooled lead logits with lead-contrast inputs"),
               ("all", "All recipes without demographics"),
               ("narrower", "Recipes with a narrower gap than the CinC head"))
HS_PANEL_B = (("outer_fold_all", "tpr_at_5", "TPR@5\\%"),
              ("P2_near_normal", "tpr_at_5", "P2 near-normal"),
              ("L2_P2_near_normal", "tpr_at_5", "L2 P2 near-normal"),
              ("P2_abnormal", "tpr_at_5", "P2 abnormal"),
              ("L2_P2_abnormal", "tpr_at_5", "L2 P2 abnormal"),
              ("P2_gap", "delta_tpr_at_5", "P2 gap"),
              ("L2_P2_gap", "delta_tpr_at_5", "L2 P2 gap"))
PRIMARY = ("P2_near_normal", "tpr_at_5")


def hs_row(R: Rows, split: str, key: str, metric: str) -> Optional[dict]:
    return R.hs.get((split, f"S9.headsearch:{key}", metric))


def hs_stat(R: Rows, split: str, key: str, metric: str = "median") -> Optional[tuple]:
    r = hs_row(R, split, key, metric)
    if r is None or r.get("ci_low") is None or r.get("ci_high") is None:
        return None
    return _z(r["value"]), _z(r["ci_low"]), _z(r["ci_high"])


def hs_count(R: Rows, split: str, key: str) -> Optional[int]:
    r = hs_row(R, split, key, "count")
    return None if r is None else int(round(float(r["value"])))


def _ratio(k: Optional[int], n: Optional[int], word: str) -> str:
    return blocked("S9.headsearch count") if k is None or n is None else f"{k}/{n} {word}"


def five_fold_runs(R: Rows, which: str, eval_set: str, metric: str) -> dict[tuple, dict]:
    if which == "anchor":
        return R.matching(eval_set, metric, HS_ANCHOR, lambda m: f"outer_fold_{m['k']}")
    if which == "demo":
        return R.matching(eval_set, metric, HS_DEMO, lambda m: f"outer_fold_{m['k']}_demo")
    rx = re.compile(rf"^improve_head_{re.escape(which)}_f(?P<k>\d+)_s(?P<h>\d+)$")
    return R.matching(eval_set, metric, rx, lambda m, w=which: f"outer_fold_{m['k']}_head_{w}")


def five_fold_level(R: Rows, which: str, eval_set: str, metric: str) -> Optional[tuple]:
    return _level(five_fold_runs(R, which, eval_set, metric), FIVE_FOLD_RUNS)


def primary_rule(R: Rows, which: str) -> Optional[tuple[float, bool]]:
    """registration-v1 primary condition: the candidate's mean per-run CI lower bound on P2 near-normal above the
    CinC head's point estimate (mean over its runs). Returns (mean CI low, met)."""
    cand = five_fold_runs(R, which, *PRIMARY)
    ref = five_fold_runs(R, "anchor", *PRIMARY)
    if (len(cand) != FIVE_FOLD_RUNS or len(ref) != FIVE_FOLD_RUNS
            or any(r.get("ci_low") is None for r in cand.values())):
        return None
    lo = float(np.mean([r["ci_low"] for r in cand.values()]))
    return lo, lo > float(np.mean([r["value"] for r in ref.values()]))


#: Panel A (the inner-fold search read-out) rests on single-fit, single-seed rows (analysis_headsearch_d032_v1).
#: project rule 5 keeps single-seed numbers out of the paper unless the authors grant a named exemption, so the
#: panel is withheld by default; the rows stay in the registry.
INCLUDE_INNER_FOLD = False


def build_head_search(rows: list[dict], out: Path) -> int:
    R = rows_of(rows)
    body: list[str] = []
    for split, title, fams in () if not INCLUDE_INNER_FOLD else ((HS_FOLD0, "Outer fold 0, inner fold 0: the full grid", HS_FAMILIES),
                               (HS_FOLD1, "Outer fold 1, inner fold 1: recipes re-run after fold 0 (a selected "
                                          "subset)", tuple(f for f in HS_FAMILIES if f[0] in ("all", "narrower")))):
        body.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for fam, label in fams:
            n = hs_count(R, split, f"cells.{fam}")
            cells = [blocked("S9.headsearch cells") if n is None else str(n)]
            cells += [f3ci(hs_stat(R, split, f"delta.{q}.{fam}"), "S9.headsearch", signed=True)
                      for q, _ in HS_QUANTITIES]
            cells.append("--" if fam == "narrower" else _ratio(hs_count(R, split, f"narrower.{fam}"), n, "narrower"))
            body.append(f"{label} & " + " & ".join(cells) + r" \\")
        n = hs_count(R, split, "demo_pairs")
        cells = [blocked("S9.headsearch pairs") if n is None else str(n)]
        cells += [f3ci(hs_stat(R, split, f"demo.{q}"), "S9.headsearch", signed=True) for q, _ in HS_QUANTITIES]
        cells.append(_ratio(hs_count(R, split, "demo_widened"), n, "wider"))
        body.append("With minus without demographics (paired recipes) & " + " & ".join(cells) + r" \\")
        body.append(r"\addlinespace")
    panel_b_head = "Configuration & " + " & ".join(h for _, _, h in HS_PANEL_B) + r" & Mean CI low, P2 near-normal (rule met?)"
    if INCLUDE_INNER_FOLD:
        body += [r"\midrule",
                 r"\multicolumn{9}{l}{\emph{B.\ Five-fold confirmation (5 reporting folds $\times$ 3 head seeds)}} \\",
                 panel_b_head + r" \\", r"\midrule"]
    configs = [("anchor", "CinC head (anchor recipe; reference)")] + list(HS_CANDIDATES) + [
        ("demo", "CinC head with demographics (S4X wave 0)")]
    for which, label in configs:
        cells = [f3ci(five_fold_level(R, which, es, m), f"five-fold {which} {es}", signed=(m == "delta_tpr_at_5"))
                 for es, m, _ in HS_PANEL_B]
        if which in ("anchor", "demo"):
            cells.append("--")
        else:
            rule = primary_rule(R, which)
            cells.append(blocked(f"five-fold {which} rule") if rule is None
                         else f"{rule[0]:.3f} ({'yes' if rule[1] else 'no'})")
        body.append(f"{label} & " + " & ".join(cells) + r" \\")
    header = ([r"\multicolumn{9}{l}{\emph{A.\ Inner-fold search: recipe minus the CinC head recipe on the same inner "
               r"fold (median over recipes)}}",
               "Head family & Recipes & " + " & ".join(h for _, h in HS_QUANTITIES) + " & Gap vs CinC head"]
              if INCLUDE_INNER_FOLD else [panel_b_head])
    source = ("Panel A: results/registry.jsonl rows run_id analysis_headsearch_d032_v1 (task S9.headsearch, model "
              "anchor_good_disco, splits outer_fold_0_inner0 / outer_fold_1_inner1, seed 0, newest config_sha), "
              "registered by scripts/experiments/register_head_search.py from results/experiments/head_search_f{0,1}.csv "
              "(scripts/experiments/head_search.py grid v1; D-026 A, D-032). One fit per recipe, read at the epoch "
              "maximising inner-fold P2 near-normal; brackets = 1000x percentile bootstrap over recipes (with two "
              "recipes, their range); selection quantities, not results; these rows do not pass paper_ready's "
              ">=3-seed gate. Panel B: newest non-provisional rows of anchor_rebaseline_f<k>_s<h> (outer_fold_<k>), "
              "improve_head_<name>_f<k>_s<h> (outer_fold_<k>_head_<name>, task S5.1) and anchor_demo_f<k>_s<h> "
              "(outer_fold_<k>_demo, task S4X), 15 runs each; mean with the per-run interval envelope. Rule: "
              "registration-v1 section 3 primary condition (mean per-run CI low above the CinC head's point "
              "estimate).")
    return write_table(out, "lrrrrrrrr" if INCLUDE_INNER_FOLD else "l" + "r" * (len(HS_PANEL_B) + 1), header, body,
                       source,
                       notes=("The inner-fold search logged raw frames only; no duration-aware (L2) counterpart "
                              "exists for panel A. Inner folds of one outer fold overlap other outer folds' "
                              "reporting folds, so candidate gains in panel B are, if anything, inflated (D-052 "
                              "item 4).",
                              "Generator: scripts/paper/supp_ceiling.py."))


TABLES = {"tab_adversary": build_adversary, "tab_head_search": build_head_search}


# --------------------------------------------------------------------------
# Macros for the supplement prose
# --------------------------------------------------------------------------


def macros(rows: list[dict], add) -> None:
    """Register the prose numbers of supplement S6 through ``add(name, value, kind, definition, how, source,
    script)``; a value that cannot be computed is ``None`` (rendered blocked)."""
    R = rows_of(rows)
    probe = ("P4_probe_source", "balanced_accuracy")
    ref = adv_level(R, "ref", *probe)
    add("advRefSourceProbe", None if ref is None else ref[0], "f3",
        "P4 source-probe balanced accuracy of the no-adversary control (fold 0, 3 encoders x 3 head seeds)",
        "mean of rows", "obj_none_b0_s<p>_f0_s<h> / P4_probe_source / balanced_accuracy", SCRIPT)
    arms = [adv_level(R, str(i), *probe) for i in range(len(ADV_ARMS))]
    ok = None if any(a is None for a in arms) else [a[0] for a in arms]
    add("advSourceProbeLo", None if ok is None else min(ok), "f3",
        "lowest arm-mean P4 source-probe balanced accuracy over the seven S4.2 / S4.2b adversarial arms (fold 0)",
        "min over arms of the mean of rows", "s42_* and long_adv_synth_* / P4_probe_source", SCRIPT)
    add("advSourceProbeHi", None if ok is None else max(ok), "f3",
        "highest arm-mean P4 source-probe balanced accuracy over the seven S4.2 / S4.2b adversarial arms (fold 0)",
        "max over arms of the mean of rows", "s42_* and long_adv_synth_* / P4_probe_source", SCRIPT)
    synth = [i for i, a in enumerate(ADV_ARMS) if a[0].startswith("Synthesised")]
    for es, tag, what in (("L2_P2_near_normal", "LtwoNn", "L2 P2 near-normal"),
                          ("L2_P2n_near_normal", "LtwoPnNn", "L2 P2n near-normal (co-primary)")):
        ps = [adv_paired(R, i, es, "tpr_at_5") for i in synth]
        good = None if any(p is None for p in ps) else ps
        src = f"s42_adv_synth_* and long_adv_synth_* minus obj_none_b0_* / {es} / tpr_at_5"
        add(f"advSynthDelta{tag}Lo", None if good is None else min(p["mean"] for p in good), "s3",
            f"smallest mean matched-pair difference in {what}, synthesised adversary minus control, over the five "
            "weights (fold 0, 9 pairs each)", "min over arms of the mean paired difference", src, SCRIPT)
        add(f"advSynthDelta{tag}Hi", None if good is None else max(p["mean"] for p in good), "s3",
            f"largest mean matched-pair difference in {what}, synthesised adversary minus control, over the five "
            "weights (fold 0, 9 pairs each)", "max over arms of the mean paired difference", src, SCRIPT)
        add(f"advSynthPairsAbove{tag}", None if good is None else sum(p["above"] for p in good), "int",
            f"matched pairs with the synthesised adversary above the control in {what}, all five weights",
            "count over pairs", src, SCRIPT)
    ps = [adv_paired(R, i, "L2_P2_near_normal", "tpr_at_5") for i in synth]
    add("advSynthPairs", None if any(p is None for p in ps) else sum(p["n"] for p in ps), "int",
        "matched (pretraining seed, head seed) pairs over the five synthesised-adversary weights",
        "count over pairs", "s42_adv_synth_* and long_adv_synth_* / obj_none_b0_*", SCRIPT)

    hs = "S9.headsearch (analysis_headsearch_d032_v1)"
    for name, key, metric, kind, defin in () if not INCLUDE_INNER_FOLD else (
            ("hsRecipes", "cells.all", "count", "int",
             "head recipes without demographics in the inner-fold search (outer fold 0, inner fold 0)"),
            ("hsNarrower", "narrower.all", "count", "int",
             "of those, recipes with a narrower inner-fold P2 gap than the CinC head recipe"),
            ("hsNarrowDeltaAbn", "delta.p2_abnormal.narrower", "median", "s3",
             "median change in inner-fold P2 abnormal TPR@5% among the narrower-gap recipes, vs the CinC head recipe"),
            ("hsNarrowDeltaNn", "delta.p2_near_normal.narrower", "median", "s3",
             "median change in inner-fold P2 near-normal TPR@5% among the narrower-gap recipes, vs the CinC head recipe"),
            ("hsDemoPairs", "demo_pairs", "count", "int",
             "recipe pairs with and without demographics (outer fold 0, inner fold 0)"),
            ("hsDemoWider", "demo_widened", "count", "int", "of those, pairs whose inner-fold P2 gap widened"),
            ("hsDemoGapMean", "demo.p2_gap", "mean", "s3",
             "mean change in the inner-fold P2 gap from adding demographics (paired recipes)"),
            ("hsDemoNnMax", "demo.p2_near_normal", "q100", "s3",
             "largest change in inner-fold P2 near-normal TPR@5% from adding demographics (paired recipes)")):
        r = hs_row(R, HS_FOLD0, key, metric)
        add(name, None if r is None else float(r["value"]), kind, defin + "; inner-fold selection quantity",
            "row", f"S9.headsearch:{key} / {metric} ({HS_FOLD0})", "scripts/experiments/register_head_search.py")
    del hs
