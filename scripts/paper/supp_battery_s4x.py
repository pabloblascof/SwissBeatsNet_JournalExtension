"""S8.3 supplementary tables T12 and T13 (docs/paper_handoff/10_SECTION_PLAN.md section 2), from the registry.

``tab_s4x``      The S4X research-led arms (D-033, D-037, D-051, D-052, D-057, D-060..D-071): the stage-1 screen on
                 fold 0 and the stage-2 five-fold confirmation. One row per (arm, head type): the pre-declared
                 verdict and its interval (paired difference against the arm's own control, clustered by
                 (fold, pretraining seed)), beside the D-052 sensitivity statistics -- the fold-clustered
                 interval, the Holm-adjusted p and the number of folds whose mean paired difference is positive
                 -- for the primary (``L2_P2_near_normal``) and the co-primary (``L2_P2n_near_normal``). Computed
                 by importing ``scripts/experiments/s4x_report.py`` (``collect``/``collect_runs``, ``paired``,
                 ``coverage``, ``readout_verdict`` and its Holm ``_family``), as ``tables_s9.tab_selection``
                 imports the S4C read-outs; the p-values are computed from the registry rows at build time, not
                 stored as rows. The Holm families are those of the committed read-outs (D-057, D-061, D-065,
                 D-071); they were adopted after the read-outs (post hoc, D-052).
``tab_warrant``  The battery warrant (D-023): Spearman's rho and Kendall's tau-b between unshifted and shifted
                 TPR@5% across the 13 S4.1 configurations, with their 1000x bootstrap intervals over
                 configurations: registered rows ``S9.warrant:rank.<eval_set>`` (model ``family_s41_fold0``;
                 ``scripts/experiments/register_warrant.py``), cross-checked at build time against a
                 recomputation from the head-run rows (a registered value that no longer matches is blocked).
                 Like the D-097 variance rows (model ``family_*``) they are statistics over model configurations,
                 one seed by construction, so they are read directly rather than through ``paper_ready``.

Provenance goes into ``%%`` comment lines only. ``TABLES`` maps target -> builder(rows, out) -> blocked cells;
``macros(rows, add)`` adds the prose numbers (names letters only) through ``scripts/paper/macros.py``'s ``add``.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

from scripts.experiments import register_warrant as W
from scripts.experiments import s4x_report as X
from scripts.paper.tables_s9 import blocked, f3ci, tex, write_table
from src.eval import registry as R

GENERATOR = "Table generator: scripts/paper/supp_battery_s4x.py (T12, T13; S8.3)."
S4X_SCRIPT = "scripts/experiments/s4x_report.py"

# --------------------------------------------------------------------------
# T12: the S4X read-out
# --------------------------------------------------------------------------

STAGE1_FOLDS = frozenset({0})
STAGE2_FOLDS = frozenset({0, 1, 2, 3, 4})
#: Wave 1 (S4X_DESIGN.md sections 1-3), in D-037's order; control: the ``none`` encoders.
WAVE1 = ("tcmae", "normpix", "sigreg", "lejepa", "tjepa", "vshare", "vind")
WAVE1_CONTROL = "none"
#: The wave-1 arms that passed the screen and entered stage 2 (D-037). They are also the stage-2 Holm family:
#: 4 arms x 2 head types x {primary, co-primary} = 16 tests (D-057).
WAVE1_STAGE2 = ("tcmae", "normpix", "sigreg", "lejepa")
#: Wave 3 (S4X_DESIGN.md section 6): pretraining arm -> its control; each arm read out alone (Holm over its 4
#: tests), as in D-062/D-063 (stage 1) and D-065/D-071 (stage 2).
WAVE3 = (("tcmae_e30", "none_e30"), ("tcmae_sigreg", "none"))
#: Wave 3 head-only arm (W3-3, D-061): (arm run name, control run name), five folds from the start, clustered by
#: fold; one Holm family over both pairs (4 tests).
HEAD_ONLY = (("anchor_dsb", "anchor_rebaseline"), ("anchor_dsb_demo", "anchor_demo"))

ARM_LABELS = {
    "tcmae": "Territory-conditional decoding",
    "normpix": "Normalised-patch target",
    "sigreg": "Isotropic-embedding regulariser (SIGReg)",
    "lejepa": "LeJEPA, leads as views",
    "tjepa": "Within-lead latent prediction (T-JEPA)",
    "vshare": "Shared and private variational latents",
    "vind": "Independent variational latents",
    "tcmae_e30": "Territory-conditional decoding, 30 epochs",
    "tcmae_sigreg": "Territory-conditional decoding + SIGReg",
    "anchor_dsb": "Duration-stratified head sampler",
}
HEAD_LABELS = {"anchorhead": "Anchor", "demo": "+ age, sex", "anchor_dsb": "Anchor", "anchor_dsb_demo": "+ age, sex"}
ENDPOINTS = (X.PRIMARY[0], X.PRIMARY[1])  # primary, co-primary
N_COLS = 11


def _folds_positive(arm_v: dict, ctl_v: dict, head: str) -> tuple[int, int]:
    """(folds whose mean paired difference arm - control is > 0, folds with pairs): the fold means whose t
    interval :func:`s4x_report.paired` reports as ``fold_lo``/``fold_hi``."""
    by_fold: dict[int, list[float]] = defaultdict(list)
    for k, v in arm_v.items():
        if k in ctl_v and k[0] == head:
            by_fold[X._fold(k[1])].append(v - ctl_v[k])
    means = [float(np.mean(d)) for d in by_fold.values()]
    return sum(m > 0 for m in means), len(means)


def _read(arm_d: dict, ctl_d: dict, head: str) -> dict[str, Any]:
    res = {m: X.paired(arm_d.get(m, {}), ctl_d.get(m, {}), head) for m in X.DECISIVE}
    cov = X.coverage(arm_d, ctl_d, head)
    pos = {m: _folds_positive(arm_d.get(m, {}), ctl_d.get(m, {}), head) for m in ENDPOINTS}
    return {"res": res, "cov": cov, "pos": pos, "verdict": X.readout_verdict(res, cov)}


def _attach_holm(blocks: list[dict], family: list[tuple]) -> None:
    h_cl, h_fd = X._family(blocks, family)
    for b in blocks:
        b["holm"] = {m: h_cl.get((b["arm"], b["head"], m)) for m in ENDPOINTS}
        b["holm_fold"] = {m: h_fd.get((b["arm"], b["head"], m)) for m in ENDPOINTS}


def pretraining_readout(rows: list[dict], arms: Iterable[str], control: str, folds: Iterable[int]) -> dict[str, Any]:
    """:func:`s4x_report.report`'s computation for ``arms`` against ``control`` on ``folds``, returned as data.
    Holm family: ``arms`` x head types x {primary, co-primary} (the read-out's own family)."""
    folds = frozenset(folds)
    sel = [r for r in rows if (m := X.HEAD_RUN.match(str(r.get("run_id", "")))) and int(m.group("fold")) in folds]
    ctl = X.collect(sel, control)
    arms = list(dict.fromkeys(arms))
    family = [(a, h, m) for a in arms for h in X.HEAD_TYPES for m in X.FAMILY_ENDPOINTS]
    blocks = []
    for arm in arms:
        a = X.collect(sel, arm)
        for head in X.HEAD_TYPES:
            blocks.append({"arm": arm, "control": control, "head": head, **_read(a, ctl, head)})
    _attach_holm(blocks, family)
    return {"blocks": blocks, "family": family, "folds": sorted(folds), "control": control}


def head_only_readout(rows: list[dict], pairs: Iterable[tuple[str, str]] = HEAD_ONLY,
                      folds: Iterable[int] = STAGE2_FOLDS) -> dict[str, Any]:
    """:func:`s4x_report.head_pairs_report`'s computation (clustered by fold), returned as data."""
    folds = frozenset(folds)
    pairs = list(pairs)
    family = [(arm, "pair", m) for arm, _ in pairs for m in X.FAMILY_ENDPOINTS]
    blocks = []
    for arm, control in pairs:
        a, c = X.collect_runs(rows, arm), X.collect_runs(rows, control)
        a = {m: {k: v for k, v in d.items() if k[1] in folds} for m, d in a.items()}
        c = {m: {k: v for k, v in d.items() if k[1] in folds} for m, d in c.items()}
        blocks.append({"arm": arm, "control": control, "head": "pair", **_read(a, c, "pair")})
    _attach_holm(blocks, family)
    return {"blocks": blocks, "family": family, "folds": sorted(folds), "control": None}


_S4X_CACHE: dict[int, dict[str, Any]] = {}


def s4x_data(rows: list[dict]) -> dict[str, Any]:
    """Every read-out of T12, from the registry rows (cached per rows list: the table and the macros share it)."""
    key = id(rows)
    if key in _S4X_CACHE:
        return _S4X_CACHE[key]
    s4x = [r for r in rows if str(r.get("run_id", "")).startswith("s4x_")]
    heads = [r for r in rows if str(r.get("run_id", "")).startswith("anchor_")]
    out = {
        "w1s1": pretraining_readout(s4x, WAVE1, WAVE1_CONTROL, STAGE1_FOLDS),
        "w1s2": pretraining_readout(s4x, WAVE1_STAGE2, WAVE1_CONTROL, STAGE2_FOLDS),
        "w3s1": [pretraining_readout(s4x, [arm], ctl, STAGE1_FOLDS) for arm, ctl in WAVE3],
        "w3s2": [pretraining_readout(s4x, [arm], ctl, STAGE2_FOLDS) for arm, ctl in WAVE3],
        "head": head_only_readout(heads),
    }
    _S4X_CACHE.clear()
    _S4X_CACHE[key] = out
    return out


def verdict_label(b: dict[str, Any], stage: str) -> str:
    """Reader-facing verdict of the pre-declared rule. ``stage``: ``screen`` (stage 1: a DA-frame screen pass sends
    the arm on), ``confirm`` (stage 2 and the head-only arm: only a pass on the L2 endpoints counts)."""
    v = b["verdict"]
    if v.startswith("INCOMPLETE"):
        return blocked("S4X read-out: incomplete pairs")
    if v.startswith("GUARD MISSING"):
        return blocked("S4X read-out: guard rows")
    if v == "WORKS":
        return "pass" if b["res"][ENDPOINTS[0]].get("clustered_lo", -1.0) > 0 else "pass (co-primary)"
    if v.startswith("SCREEN PASS"):
        return "screen pass (DA)" if stage == "screen" else "not confirmed (DA only)"
    if "GUARD VIOLATED" in v:
        return "guard breached"
    if v == "NULL":
        return "null"
    return tex(v)


def _ok(b: dict[str, Any]) -> bool:
    return bool(b["cov"]["complete"])


def _diff_cell(b: dict[str, Any], m: tuple) -> str:
    r = b["res"][m]
    if not _ok(b) or not r.get("n_pairs") or "clustered_lo" not in r:
        return blocked("S4X read-out")
    return f"{r['diff']:+.3f} \\small{{[{r['clustered_lo']:+.3f}, {r['clustered_hi']:+.3f}]}}"


def _p_text(p: Optional[float]) -> str:
    if p is None:
        return blocked("S4X read-out")
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _endpoint_cells(b: dict[str, Any], m: tuple, stage: str) -> list[str]:
    """Delta [clustered CI], Holm p (pre-declared clusters; in parentheses, the fold-clustered test), fold-clustered
    CI, folds > 0. Stage 1 has one fold and no multiplicity adjustment (a screen): the last three are --."""
    cells = [_diff_cell(b, m)]
    if stage == "screen":
        return cells + ["--", "--", "--"]
    r = b["res"][m]
    if not _ok(b) or "fold_lo" not in r:
        return cells + [blocked("S4X read-out")] * 3
    pos, n = b["pos"][m]
    holm = f"{_p_text(b['holm'][m])} ({_p_text(b['holm_fold'][m])})"
    return cells + [holm, f"[{r['fold_lo']:+.3f}, {r['fold_hi']:+.3f}]", f"{pos}/{n}"]


def _rows_of(blocks: list[dict], stage: str) -> list[str]:
    body, last = [], None
    for b in blocks:
        arm = "anchor_dsb" if b["head"] == "pair" else b["arm"]
        head = b["arm"] if b["head"] == "pair" else b["head"]
        first = tex(ARM_LABELS.get(arm, arm)) if arm != last else ""
        last = arm
        cells = [first, tex(HEAD_LABELS.get(head, head)), verdict_label(b, stage)]
        for m in ENDPOINTS:
            cells += _endpoint_cells(b, m, stage)
        body.append(" & ".join(cells) + r" \\")
    return body


def _section(title: str) -> str:
    return rf"\multicolumn{{{N_COLS}}}{{l}}{{\textit{{{title}}}}} \\"


def _family_note(name: str, readout: dict[str, Any]) -> str:
    arms = list(dict.fromkeys(a for a, _h, _m in readout["family"]))
    return (f"{name}: control {readout['control'] or 'per pair'}; folds {','.join(map(str, readout['folds']))}; "
            f"Holm family {len(readout['family'])} tests = {{{', '.join(arms)}}} x head types x "
            "{L2_P2_near_normal, L2_P2n_near_normal}.")


def build_s4x(rows: list[dict], out: Path) -> int:
    d = s4x_data(rows)
    body = [_section("Wave 1, stage 1: screen on fold 0")]
    body += _rows_of(d["w1s1"]["blocks"], "screen")
    body += [r"\midrule", _section("Wave 1, stage 2: confirmation on folds 0--4")]
    body += _rows_of(d["w1s2"]["blocks"], "confirm")
    body += [r"\midrule", _section("Wave 3, stage 1: screen on fold 0")]
    body += _rows_of([b for r in d["w3s1"] for b in r["blocks"]], "screen")
    body += [r"\midrule", _section("Wave 3, stage 2: confirmation on folds 0--4")]
    body += _rows_of([b for r in d["w3s2"] for b in r["blocks"]], "confirm")
    body += [r"\midrule", _section("Wave 3, head only: folds 0--4 from the start")]
    body += _rows_of(d["head"]["blocks"], "confirm")
    header = [r" & & & \multicolumn{4}{c}{L2 near-normal, six-label (primary)} & "
              r"\multicolumn{4}{c}{L2 near-normal, normal ECG (co-primary)}",
              r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}"
              r"Arm & Head & Verdict & $\Delta$ [95\% CI] & Holm $p$ (fold) & Fold-clustered 95\% CI & Folds $>0$ & "
              r"$\Delta$ [95\% CI] & Holm $p$ (fold) & Fold-clustered 95\% CI & Folds $>0$"]
    source = ("results/registry.jsonl head-run rows s4x_{anchorhead,demo}_<arm>_per_lead_b0_f<k>_s<p>_f<k>_s<h> (task "
              "S4X; arms and controls none / none_e30) and, for the head-only arm, anchor_dsb{,_demo}_f<k>_s<h> "
              "against anchor_rebaseline / anchor_demo_f<k>_s<h>; computed by importing " + S4X_SCRIPT + " "
              "(collect, paired, coverage, readout_verdict, Holm _family): Delta = arm minus control paired by fold, "
              "pretraining seed and head seed (head-only: fold and head seed), mean over pairs; 95% CI = t interval "
              "over the pre-declared clusters (pretraining seeds on fold 0, 2 df; (fold, pretraining seed) on "
              "folds 0-4, 14 df; folds for the head-only arm, 4 df); Holm p = two-sided one-sample t p on those "
              "clusters, Holm-adjusted within the read-out's family (in parentheses: the same for the one-sample "
              "t on the five fold means); fold-clustered CI = t interval over the five fold means (4 df); "
              "Folds > 0 = fold means above zero. p-values are computed from the registry rows at build time (as "
              "tab_selection), not stored as rows. Rule: S4X_DESIGN.md sections 3, 3b and 6.")
    notes = (GENERATOR,
             "Verdict = pre-declared rule (S4X_DESIGN.md section 3/3b): pass = primary or co-primary clustered "
             "interval above 0 with no guard (L2_hard, P5_worst_group, outer_fold_all AUROC) below -0.01; "
             "screen pass (DA) = the same rule on the offset-removed DA_* frames (stage 1 only); at stage 2 and for "
             "the head-only arm a DA-only pass is not a pass (not confirmed).",
             _family_note("Wave 1 stage 1", d["w1s1"]) + " Holm not printed (screen).",
             _family_note("Wave 1 stage 2", d["w1s2"]) + " D-057; post hoc (D-052).",
             *[_family_note(f"Wave 3 stage 2 {r['blocks'][0]['arm']}", r) + " D-065/D-071."
               for r in d["w3s2"]],
             _family_note("Wave 3 head only", d["head"]) + " D-061.",
             "Not in the table: mgc (masked generative classifier; no pretraining, scored against the anchor, not "
             "paired with none; null at screening, D-037); the S4.2c adv_synth runs (T7).",
             "Co-primary L2_P2n_near_normal is provenance-confounded (D-052 item 2); see the S1.9 CODE-only frame.")
    return write_table(out, "lll" + "rrrr" * 2, header, body, source, notes=notes)


# --------------------------------------------------------------------------
# T13: the battery warrant
# --------------------------------------------------------------------------

WARRANT_PREFIX = "S9.warrant:rank."
#: (block title or None, eval_set, label) in D-023's order; the first row is the unshifted reference.
WARRANT_ROWS: tuple[tuple[Optional[str], str, str], ...] = (
    (None, W.CLEAN, "Unshifted: reporting fold, all records"),
    ("Within-corpus phenotype and hard negatives", "P2_near_normal", "P2 near-normal positives, six-label"),
    ("Within-corpus phenotype and hard negatives", "P2n_near_normal", r"P2 near-normal positives, normal ECG"),
    ("Within-corpus phenotype and hard negatives", "P3_hard_negatives", "P3 hard negatives"),
    ("Subgroups", "P5_worst_group", "P5 worst group"),
    ("Acquisition (P1), enriched frame", "P1_lead_dropout_s3", "P1 lead dropout, tier 3"),
    ("Acquisition (P1), enriched frame", "P1_powerline_60_s2", r"P1 60\,Hz mains interference, tier 2"),
    ("Acquisition (P1), enriched frame", "P1_worst", "P1 worst corruption"),
)
STALE_TOL = 1e-9


def warrant_registered(rows: Iterable[dict]) -> dict[tuple[str, str], dict]:
    """``{(eval_set, metric): newest row}`` of the registered warrant statistics (model ``family_s41_fold0``, split
    ``outer_fold_0``, analysis rows, not provisional). One row per configuration, so the newest row is the newest
    configuration's."""
    best: dict[tuple[str, str], tuple[tuple, dict]] = {}
    for i, r in enumerate(rows):
        es = str(r.get("eval_set", ""))
        if (not es.startswith(WARRANT_PREFIX) or r.get("model") != W.MODEL or r.get("split") != W.SPLIT
                or r.get("metric") not in W.STATISTICS or r.get("provisional") or not R.is_analysis(r)):
            continue
        k, order = (es, r["metric"]), (str(r["timestamp"]), i)
        if k not in best or order >= best[k][0]:
            best[k] = (order, r)
    return {k: v[1] for k, v in best.items()}


_W_CACHE: dict[int, dict[str, Any]] = {}


def warrant_data(rows: list[dict]) -> dict[str, Any]:
    """The registered statistics, each checked against a recomputation from the head-run rows, plus the
    per-configuration means (cached per rows list)."""
    key = id(rows)
    if key in _W_CACHE:
        return _W_CACHE[key]
    means = W.config_means(rows)
    reg = warrant_registered(rows)
    stats: dict[tuple[str, str], dict[str, Any]] = {}
    for _blk, es, _lab in WARRANT_ROWS[1:]:
        recomputed = (W.rank_stats(means[W.CLEAN]["values"], means[es]["values"])
                      if means[W.CLEAN]["complete"] and means[es]["complete"] else None)
        for metric in W.STATISTICS:
            row = reg.get((WARRANT_PREFIX + es, metric))
            status = "absent" if row is None else "unverified" if recomputed is None else (
                "ok" if abs(recomputed[metric] - float(row["value"])) <= STALE_TOL else "stale")
            stats[(es, metric)] = {"row": row, "status": status,
                                   "recomputed": None if recomputed is None else recomputed[metric]}
    out = {"means": means, "stats": stats}
    _W_CACHE.clear()
    _W_CACHE[key] = out
    return out


def warrant_value(d: dict[str, Any], es: str, metric: str) -> Optional[tuple[float, Optional[float], Optional[float]]]:
    """(value, ci_low, ci_high) of a registered statistic that is present and not stale, else ``None``."""
    s = d["stats"].get((es, metric))
    if s is None or s["row"] is None or s["status"] == "stale":
        return None
    r = s["row"]
    return float(r["value"]), r.get("ci_low"), r.get("ci_high")


def _range_cell(m: dict[str, Any]) -> str:
    v = [x for x in m["values"] if x is not None]
    if not m["complete"]:
        return blocked("S4.1 head-run rows")
    return f"{min(v):.3f}--{max(v):.3f}"


def _runs_cell(m: dict[str, Any]) -> str:
    n = m["n_runs"]
    if not m["complete"]:
        return blocked("S4.1 head-run rows")
    return str(min(n)) if min(n) == max(n) else f"{min(n)}--{max(n)}"


def _stat_cell(d: dict[str, Any], es: str, metric: str) -> str:
    s = d["stats"][(es, metric)]
    if s["status"] == "stale":
        return blocked("stale S9.warrant row")
    return f3ci(warrant_value(d, es, metric), "S9.warrant", signed=True)


def build_warrant(rows: list[dict], out: Path) -> int:
    d = warrant_data(rows)
    body, last = [], None
    for blk, es, label in WARRANT_ROWS:
        m = d["means"][es]
        if blk is None:
            body.append(f"{label} & {_runs_cell(m)} & {_range_cell(m)} & -- & -- \\\\")
            continue
        if blk != last:
            body.append(r"\midrule")
            body.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{blk}}}}} \\")
            last = blk
        body.append(f"\\quad {label} & {_runs_cell(m)} & {_range_cell(m)} & "
                    f"{_stat_cell(d, es, 'spearman')} & {_stat_cell(d, es, 'kendall')} \\\\")
    header = (r"Frame & Head runs & TPR@5\% across configurations & Spearman $\rho$ [95\% CI] & "
              r"Kendall $\tau_b$ [95\% CI]")
    checks = ", ".join(f"{es}/{mt} {s['status']}" for (es, mt), s in d["stats"].items())
    source = ("results/registry.jsonl rows S9.warrant:rank.<eval_set> / spearman, kendall (model family_s41_fold0, "
              "split outer_fold_0; scripts/experiments/register_warrant.py): rank agreement between the unshifted "
              "outer_fold_all TPR@5% and the shifted frame's TPR@5% across the 13 S4.1 configurations of D-023 "
              "(fold 0, seed-0 encoders, mean over head runs; means rounded to 12 decimals so equal means tie), "
              "1000x percentile bootstrap over configurations. Head runs and the min-max of the per-configuration "
              "means: head-run rows obj_<objective>_b<beta>_s0_f0_s<h> (S4.1; P1 from S2.4).")
    notes = (GENERATOR,
             "Build-time check of each registered statistic against the head-run rows: " + checks + ".",
             "P1 frames are enriched (about 19% prevalence): their TPR@5% levels are not comparable with the other "
             "frames and P1 is read qualitatively (D-052 item 5). Five of the 13 configurations have P1 on one "
             "head run.",
             "P2 and P3 frames are subsets of the reporting fold, so part of their agreement with the whole-fold "
             "score is overlap by construction (D-023 item 1). Rows are statistics over model configurations "
             "(one seed by construction), read directly as the D-097 variance rows are.")
    return write_table(out, "lcrrr", header, body, source, notes=notes)


# --------------------------------------------------------------------------
# Macros for the prose
# --------------------------------------------------------------------------

#: (arm, macro stem) of the stage-2 arms the supplement names; anchor head.
SX_MACRO_ARMS = (("tcmae", "Tcmae"), ("sigreg", "Sigreg"))
SX_MACRO_ENDPOINTS = ((ENDPOINTS[0], "Prim"), (ENDPOINTS[1], "Co"))
WARRANT_MACRO_KEYS = {"P2_near_normal": "NearNormal", "P2n_near_normal": "NearNormalEcg",
                      "P3_hard_negatives": "HardNeg", "P5_worst_group": "WorstGroup",
                      "P1_lead_dropout_s3": "LeadDropout", "P1_powerline_60_s2": "Mains", "P1_worst": "WorstCorruption"}


def macros(rows: list[dict], add: Callable[..., Any]) -> None:
    """Prose numbers of T12 (wave-1 stage 2, anchor head, tcmae and sigreg) and T13 (every shift)."""
    script = "scripts/paper/supp_battery_s4x.py"
    d = s4x_data(rows)
    w1 = {(b["arm"], b["head"]): b for b in d["w1s2"]["blocks"]}
    for arm, stem in SX_MACRO_ARMS:
        b = w1.get((arm, "anchorhead"))
        ok = b is not None and _ok(b)
        for m, en in SX_MACRO_ENDPOINTS:
            r = b["res"][m] if ok else {}
            src = f"{m[0]} / {m[1]}; head runs s4x_anchorhead_{arm}_* vs s4x_anchorhead_none_*, folds 0-4"
            base = f"sx{stem}{en}"
            what = f"{arm} minus none, anchor head, {m[0]} TPR@5% (stage 2, folds 0-4)"
            add(base + "Diff", r.get("diff"), "s3", f"{what}: mean paired difference (45 pairs)",
                "paired difference (s4x_report.paired)", src, script)
            add(base + "Low", r.get("clustered_lo"), "s3", f"Lower bound of the pre-declared 95% t interval of "
                f"{base}Diff over 15 (fold, pretraining seed) clusters", "clustered t interval", src, script)
            add(base + "High", r.get("clustered_hi"), "s3", f"Upper bound of the pre-declared 95% t interval of "
                f"{base}Diff", "clustered t interval", src, script)
            add(base + "Holm", b["holm"][m] if ok else None, "f3", f"Holm-adjusted two-sided p of {base}Diff "
                "(15 clusters) over the 16-test stage-2 family (post hoc, D-052/D-057)", "Holm (s4x_report)",
                src, script)
            add(base + "FoldLow", r.get("fold_lo"), "s3", f"Lower bound of the fold-clustered 95% t interval of "
                f"{base}Diff (five fold means)", "fold-clustered t interval", src, script)
            add(base + "FoldHigh", r.get("fold_hi"), "s3", f"Upper bound of the fold-clustered 95% t interval of "
                f"{base}Diff", "fold-clustered t interval", src, script)
            add(base + "FoldsPos", b["pos"][m][0] if ok else None, "int", f"Folds (of five) whose mean paired "
                f"difference {base}Diff is positive", "count of fold means > 0", src, script)
    add("sxHolmTests", float(len(d["w1s2"]["family"])), "int", "Tests in the stage-2 Holm family: 4 arms x 2 head "
        "types x 2 endpoints (D-057)", "count", "s4x_report family", script)
    wd = warrant_data(rows)
    for es, stem in WARRANT_MACRO_KEYS.items():
        for metric, sym in (("spearman", "Rho"), ("kendall", "Tau")):
            t = warrant_value(wd, es, metric)
            src = f"{WARRANT_PREFIX}{es} / {metric} (model {W.MODEL})"
            name = f"warrant{sym}{stem}"
            label = "Spearman rho" if metric == "spearman" else "Kendall tau-b"
            add(name, None if t is None else t[0], "s3", f"{label} between unshifted outer_fold_all TPR@5% and {es} "
                "TPR@5% across the 13 S4.1 configurations (D-023)", "row", src,
                "scripts/experiments/register_warrant.py")
            add(name + "Low", None if t is None else t[1], "s3", f"Lower 95% bootstrap bound of {name} (1000x over "
                "configurations)", "row (ci_low)", src, "scripts/experiments/register_warrant.py")
            add(name + "High", None if t is None else t[2], "s3", f"Upper 95% bootstrap bound of {name}",
                "row (ci_high)", src, "scripts/experiments/register_warrant.py")
    n = [s["row"].get("n_total") for s in wd["stats"].values() if s["row"] is not None]
    add("warrantNConfigs", float(n[0]) if n and len(set(n)) == 1 else None, "int",
        "Configurations ranked by the warrant statistics (S4.1, fold 0)", "row (n_total)",
        f"{WARRANT_PREFIX}* / spearman, kendall", "scripts/experiments/register_warrant.py")


#: name -> builder(rows, out) -> blocked cells (wired into scripts/paper/build.py by its owner).
TABLES: dict[str, Callable[[list[dict], Path], int]] = {"tab_s4x": build_s4x, "tab_warrant": build_warrant}
