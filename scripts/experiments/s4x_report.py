"""S4X read-out, identical for every arm (S4X_DESIGN.md section 3, fixed in advance).

Reads results/registry.jsonl and, for each arm, pairs every head run with the
``none`` control's head run of the same pretraining seed, head seed and head
type (anchor head / + demographics), then reports:

* the arm's mean and the control's mean per metric;
* the paired difference **clustered by pretraining seed**: per-seed mean
  differences d_s, their mean, and a t-interval with len(d_s) - 1 degrees of
  freedom (the decision interval);
* the unclustered paired bootstrap over all pairs, labelled optimistic.

Only values already in the registry are used (rule 1); nothing is recomputed.

Verdicts (S4X_DESIGN.md sections 3 and 3b): ``WORKS`` when the pre-declared
rule holds on the duration-aware ``L2_*`` primary or co-primary;
``SCREEN PASS`` when it fails there but the same clustered rule holds on the
offset-removed full-size ``DA_*`` near-normal frames (a stage-1 screen only:
the arm goes to five-fold confirmation, which is judged on the ``L2_*``
endpoints); ``NULL``; ``GUARD VIOLATED``; ``GUARD MISSING``; ``INCOMPLETE``.

Usage::

    python -m scripts.experiments.s4x_report --arms tjepa,lejepa [--control none] [--md out.md]
    python -m scripts.experiments.s4x_report --arms tcmae,normpix,sigreg --family-arms lejepa --folds 0,1,2,3,4
    python -m scripts.experiments.s4x_report --head-pairs anchor_dsb:anchor_rebaseline,anchor_dsb_demo:anchor_demo

Head-only arms (``--head-pairs ARM:CONTROL,...``; S4X wave 3, W3-3). An arm that
changes only the head on the anchor's features has no pretraining seed: its
runs ``<ARM>_f<k>_s<h>`` are paired with ``<CONTROL>_f<k>_s<h>`` (same fold,
same head seed) and the paired difference is **clustered by fold** (five
clusters, t-interval with 4 df) through the same :func:`paired` and
:func:`verdict`. Such an arm runs five folds from the start, so it is judged
like a stage-2 arm: only ``WORKS`` passes; a ``SCREEN PASS`` is not a pass
(S4X_DESIGN.md section 6; as normpix in D-051).

Sensitivity statistics (D-052; added 2026-10-06, after the stage-2 read-out).
They sit beside the pre-declared rule and never change its verdict:

* **fold-clustered interval** (:func:`paired`, ``fold_lo``/``fold_hi``): the mean
  paired difference of each outer fold (all its pairs), their mean, and a
  t-interval with n_folds - 1 df. The (fold, pretraining seed) clusters of one
  fold share its test records and L2 frames, so the pre-declared interval is
  conditional on the fixed test folds; the fold-level one is not. For a
  head-only arm both clusterings are the fold.
* **two-sided p-values** of both one-sample t statistics (``p_clustered``,
  ``p_fold``), and **Holm-adjusted** p-values (:func:`holm`) over the family
  *arms x head types x {primary, co-primary}*. The family is **not
  pre-declared**: S4X_DESIGN.md and REGISTRATION.md declare no multiplicity
  family. Holm was adopted in D-052 (2026-10-06), after the S4X stage-1 and
  stage-2 read-outs, so for those stages it is post hoc. Its arms are those
  printed plus any named in ``--family-arms``, i.e. chosen at the call
  (:data:`FAMILY_BASIS` is printed with every family). A family member without a
  complete read enters at p = 1, which can only raise the others' adjusted p.
  Head-only arms: family = the ``--head-pairs`` entries x {primary, co-primary}.

Completeness (:func:`coverage`). For each head type, the expected pairs are
every (cluster, head seed) that the control or the arm has on any decisive
endpoint (primary, co-primary, screen, guards). Every decisive endpoint with a
row must pair all of them. Otherwise the verdict is refused: the heading prints
``INCOMPLETE (present/expected pairs)`` and the present/expected pairs per fold.
A guard with no row on either side gives ``GUARD MISSING`` wherever the rule
would otherwise pass (fail closed; :func:`verdict`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.eval.registry import REGISTRY_PATH, read  # noqa: E402

PRIMARY = [("L2_P2_near_normal", "tpr_at_5"), ("L2_P2n_near_normal", "tpr_at_5")]
#: Stage-1 screen only (S4X_DESIGN.md section 3b): the L2 frames hold ~120-150
#: six-label and ~60-80 normal-ECG near-normal positives per fold, so a
#: fold-0 screen on them misses modest gains. The offset-removed DA frames
#: keep every record (~1,400 and ~380 positives on fold 0).
SCREEN = [("DA_P2_near_normal", "tpr_at_5"), ("DA_P2n_near_normal", "tpr_at_5")]
GUARDS = [("L2_hard", "tpr_at_5"), ("P5_worst_group", "tpr_at_5"), ("outer_fold_all", "auroc")]
CONTEXT = [("outer_fold_all", "tpr_at_5"), ("P2_near_normal", "tpr_at_5"), ("P2_abnormal", "tpr_at_5"),
           ("P2n_near_normal", "tpr_at_5"), ("P3_hard_negatives", "tpr_at_5"),
           ("P4_probe_source", "balanced_accuracy"), ("P4_probe_duration", "balanced_accuracy"),
           ("DA_outer_fold_all", "tpr_at_5")]
#: Endpoints a verdict reads; the completeness check covers exactly these.
DECISIVE = PRIMARY + SCREEN + GUARDS
#: The endpoints of the Holm family (arms x head types x these).
FAMILY_ENDPOINTS = PRIMARY
#: Where the Holm family comes from, printed with it (module docstring). It is not pre-declared.
FAMILY_BASIS = ("Not pre-declared: S4X_DESIGN.md and REGISTRATION.md declare no multiplicity family. Holm was "
                "adopted in D-052 (2026-10-06), after the S4X stage-1 and stage-2 read-outs, and the family's arms "
                "are those given to this call, so for those stages it is post hoc.")
HEAD_TYPES = ("anchorhead", "demo")
HEAD_RUN = re.compile(r"^s4x_(anchorhead|demo)_(?P<rid>.+)_f(?P<fold>\d+)_s(?P<hs>\d+)$")
PRE_SEED = re.compile(r"_f\d+_s(?P<ps>\d+)$")


def collect(rows: list[dict], arm: str) -> dict[tuple, dict[tuple, float]]:
    """{(eval_set, metric): {(head_type, (fold, pretrain_seed), head_seed): value}} for one arm.

    The cluster is (fold, pretraining seed): one pretrained encoder. Stage 1 has one
    fold, so clusters are the three pretraining seeds; stage 2 has fifteen.

    The latest row wins when a run_id was superseded."""
    out: dict[tuple, dict[tuple, float]] = defaultdict(dict)
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        if r["objective"] != arm:
            continue
        m = HEAD_RUN.match(r["run_id"])
        if not m:
            continue
        ps = PRE_SEED.search(m.group("rid"))
        if not ps:
            continue
        key = (m.group(1), (int(m.group("fold")), int(ps.group("ps"))), int(m.group("hs")))
        out[(r["eval_set"], r["metric"])][key] = float(r["value"])
    return out


def _fold(cluster) -> int:
    """The outer fold of a cluster: ``(fold, pretraining seed)`` for pretraining arms, ``fold`` for head-only arms."""
    return int(cluster[0]) if isinstance(cluster, tuple) else int(cluster)


def _t_stats(x: np.ndarray) -> tuple[float, float, float]:
    """(lo, hi, two-sided p) of the one-sample t on cluster means ``x`` (len >= 2), df = len(x) - 1.
    Zero spread: p = 1 when the mean is 0, else 0 (the interval collapses to the mean)."""
    n = len(x)
    se = float(x.std(ddof=1) / np.sqrt(n))
    half = float(stats.t.ppf(0.975, n - 1) * se)
    mean = float(x.mean())
    if se > 0:
        p = float(2.0 * stats.t.sf(abs(mean) / se, n - 1))
    else:
        p = 1.0 if mean == 0 else 0.0
    return mean - half, mean + half, p


def paired(arm_v: dict[tuple, float], ctl_v: dict[tuple, float], head_type: str) -> dict:
    """Paired arm - control differences for one head type: means, the pre-declared clustered interval
    (``clustered_lo``/``clustered_hi``, clusters = key[1]), the optimistic pair bootstrap, and the
    sensitivity statistics (module docstring): ``p_clustered``, the fold-clustered ``fold_lo``/``fold_hi``,
    ``fold_diff`` (mean of fold means), ``p_fold`` and ``n_folds``."""
    keys = sorted(k for k in arm_v if k in ctl_v and k[0] == head_type)
    if not keys:
        return {"n_pairs": 0}
    d = np.array([arm_v[k] - ctl_v[k] for k in keys])
    by_seed: dict[int, list[float]] = defaultdict(list)
    for k, v in zip(keys, d):
        by_seed[k[1]].append(v)
    ds = np.array([np.mean(v) for v in by_seed.values()])
    res = {"n_pairs": len(keys), "n_clusters": len(ds), "arm": float(np.mean([arm_v[k] for k in keys])),
           "control": float(np.mean([ctl_v[k] for k in keys])), "diff": float(d.mean())}
    if len(ds) >= 2:
        half = float(stats.t.ppf(0.975, len(ds) - 1) * ds.std(ddof=1) / np.sqrt(len(ds)))
        res.update(clustered_lo=float(ds.mean() - half), clustered_hi=float(ds.mean() + half))
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    res.update(boot_lo=float(np.percentile(boots, 2.5)), boot_hi=float(np.percentile(boots, 97.5)))
    # Sensitivity statistics (D-052), beside the pre-declared interval above.
    by_fold: dict[int, list[float]] = defaultdict(list)
    for k, v in zip(keys, d):
        by_fold[_fold(k[1])].append(v)
    df_ = np.array([np.mean(by_fold[f]) for f in sorted(by_fold)])
    res.update(n_folds=len(df_), fold_diff=float(df_.mean()))
    if len(ds) >= 2:
        res["p_clustered"] = _t_stats(ds)[2]
    if len(df_) >= 2:
        lo, hi, p = _t_stats(df_)
        res.update(fold_lo=lo, fold_hi=hi, p_fold=p)
    return res


def verdict(res_by_metric: dict) -> str:
    """The pre-declared rule (section 3): primary or co-primary clustered interval > 0, no guard
    below -0.01; failing that, the section-3b screen on the DA frames under the same guards.

    Guards fail closed: a guard without a paired value (no ``diff``) is never read as a pass; where
    the rule would otherwise pass, the verdict is ``GUARD MISSING``. A breached guard takes precedence."""
    def up(sets):
        return any(res_by_metric.get(p, {}).get("clustered_lo", -1) > 0 for p in sets)

    missing = [g for g in GUARDS if "diff" not in res_by_metric.get(g, {})]
    violated = any(res_by_metric[g]["diff"] < -0.01 for g in GUARDS if g not in missing)
    gone = ", ".join(f"{g[0]}/{g[1]}" for g in missing)
    if not any(res_by_metric.get(p, {}).get("n_pairs", 0) for p in PRIMARY):
        return "INCOMPLETE (no duration-aware rows yet)"
    if up(PRIMARY):
        if violated:
            return "PRIMARY UP BUT GUARD VIOLATED"
        return f"GUARD MISSING (primary up; no rows: {gone})" if missing else "WORKS"
    if up(SCREEN):
        if violated:
            return "SCREEN UP BUT GUARD VIOLATED"
        return (f"GUARD MISSING (screen up; no rows: {gone})" if missing
                else "SCREEN PASS (DA frames; confirm on 5 folds)")
    return "NULL"


def coverage(arm: dict[tuple, dict], ctl: dict[tuple, dict], head_type: str,
             metrics: list[tuple[str, str]] = DECISIVE) -> dict:
    """Expected vs present pairs for one head type (module docstring, completeness).

    ``arm``/``ctl`` are :func:`collect` (or :func:`collect_runs`) outputs. Expected: every key of this head
    type that the control or the arm has on any of ``metrics``. Each metric with a row on either side must
    pair every expected key; a metric with no row on either side is listed in ``absent`` (an absent guard
    is then handled by :func:`verdict`, which fails closed). ``per_fold`` maps fold -> (present, expected)."""
    def sel(m):
        return ({k for k in arm.get(m, {}) if k[0] == head_type},
                {k for k in ctl.get(m, {}) if k[0] == head_type})

    expected: set = set()
    absent, checked = [], []
    for m in metrics:
        a, c = sel(m)
        expected |= a | c
        (checked if a or c else absent).append(m)
    paired_on = {m: set.intersection(*sel(m)) for m in checked}
    present = {k for k in expected if all(k in paired_on[m] for m in checked)}
    folds = sorted({_fold(k[1]) for k in expected})
    per_fold = {f: (sum(_fold(k[1]) == f for k in present), sum(_fold(k[1]) == f for k in expected))
                for f in folds}
    missing = {m: len(expected - paired_on[m]) for m in checked if expected - paired_on[m]}
    return {"expected": len(expected), "present": len(present), "per_fold": per_fold, "absent": absent,
            "missing_by_metric": missing, "complete": bool(expected) and present == expected}


def readout_verdict(res_by_metric: dict, cov: dict) -> str:
    """:func:`verdict`, refused as ``INCOMPLETE (present/expected pairs)`` when :func:`coverage` fails."""
    if not cov["complete"]:
        return f"INCOMPLETE ({cov['present']}/{cov['expected']} pairs)"
    return verdict(res_by_metric)


def holm(pvals: dict, family: list | None = None) -> dict:
    """Holm step-down adjusted p-values over ``family`` (default: the keys of ``pvals``).

    A family member with no finite p-value enters at p = 1: whatever its p would be, the others'
    adjusted p can only be lower, so theirs are upper bounds. Only members with a p-value are returned."""
    fam = list(dict.fromkeys(pvals if family is None else family))
    stray = [k for k in pvals if k not in fam]
    if stray:
        raise ValueError(f"p-values outside the declared family: {stray}")
    have = {k for k in fam if pvals.get(k) is not None and np.isfinite(pvals[k])}
    p = np.array([float(pvals[k]) if k in have else 1.0 for k in fam])
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return {k: float(adj[i]) for i, k in enumerate(fam) if k in have}


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def _p_cell(p: float | None, adj: float | None) -> str:
    if p is None:
        return "—"
    return f"{_fmt_p(p)} [{_fmt_p(adj)}]" if adj is not None else f"{_fmt_p(p)} [—]"


def _table(res: dict, clusters: str = "seeds", holm_p: dict | None = None) -> list[str]:
    """The pre-declared columns, then the sensitivity columns (fold-clustered interval; p [Holm] for the
    family endpoints, ``holm_p = {metric: (adjusted p clustered, adjusted p fold)}``)."""
    holm_p = holm_p or {}
    lines = [f"| eval_set / metric | arm | control | diff | clustered 95% | bootstrap 95% (optimistic) | pairs / {clusters} "
             "| fold-clustered 95% (folds) | p clustered [Holm] | p fold [Holm] |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m in PRIMARY + SCREEN + GUARDS + CONTEXT:
        r = res[m]
        if not r.get("n_pairs"):
            lines.append(f"| {m[0]} / {m[1]} | — | — | — | — | — | 0 | — | — | — |")
            continue
        cl = (f"[{r['clustered_lo']:+.3f}, {r['clustered_hi']:+.3f}]" if "clustered_lo" in r else "—")
        fo = (f"[{r['fold_lo']:+.3f}, {r['fold_hi']:+.3f}] ({r['n_folds']})" if "fold_lo" in r
              else f"— ({r['n_folds']})")
        if m in FAMILY_ENDPOINTS:
            h_cl, h_fd = holm_p.get(m, (None, None))
            pc, pf = _p_cell(r.get("p_clustered"), h_cl), _p_cell(r.get("p_fold"), h_fd)
        else:
            pc = pf = "—"
        lines.append(f"| {m[0]} / {m[1]} | {r['arm']:.3f} | {r['control']:.3f} | {r['diff']:+.3f} | {cl} | "
                     f"[{r['boot_lo']:+.3f}, {r['boot_hi']:+.3f}] | {r['n_pairs']} / {r['n_clusters']} | "
                     f"{fo} | {pc} | {pf} |")
    return lines


def _coverage_line(cov: dict) -> str:
    folds = " · ".join(f"f{f} {p}/{e}" for f, (p, e) in cov["per_fold"].items()) or "no rows"
    state = "complete" if cov["complete"] else "**INCOMPLETE — verdict refused**"
    extra = ""
    if cov["missing_by_metric"]:
        extra += "; unpaired keys by endpoint: " + ", ".join(
            f"{m[0]}/{m[1]} {n}" for m, n in cov["missing_by_metric"].items())
    if cov["absent"]:
        extra += "; no rows on either side: " + ", ".join(f"{m[0]}/{m[1]}" for m in cov["absent"])
    return (f"Coverage (pairs present / expected per fold, decisive endpoints): {folds} — "
            f"{cov['present']}/{cov['expected']} {state}{extra}.")


def _family(blocks: list[dict], family: list[tuple]) -> tuple[dict, dict]:
    """Holm over ``family`` for both clusterings; incomplete reads contribute no p-value (enter at 1)."""
    p_cl, p_fd = {}, {}
    for b in blocks:
        if not b["cov"]["complete"]:
            continue
        for m in FAMILY_ENDPOINTS:
            key = (b["arm"], b["head"], m)
            if key not in family:
                continue
            r = b["res"][m]
            if "p_clustered" in r:
                p_cl[key] = r["p_clustered"]
            if "p_fold" in r:
                p_fd[key] = r["p_fold"]
    return holm(p_cl, family), holm(p_fd, family)


def _summary(blocks: list[dict], h_cl: dict, h_fd: dict, clusters: str) -> list[str]:
    lines = [f"| arm | head | pre-declared verdict | endpoint | diff | clustered 95% ({clusters}) | p [Holm] "
             "| fold-clustered 95% | p fold [Holm] | pairs / clusters / folds |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for b in blocks:
        if not b["shown"]:
            continue
        for m in FAMILY_ENDPOINTS:
            r, key = b["res"][m], (b["arm"], b["head"], m)
            if not r.get("n_pairs"):
                lines.append(f"| {b['arm']} | {b['head']} | {b['verdict']} | {m[0]} | — | — | — | — | — | 0 |")
                continue
            cl = (f"[{r['clustered_lo']:+.4f}, {r['clustered_hi']:+.4f}]" if "clustered_lo" in r else "—")
            fo = f"[{r['fold_lo']:+.4f}, {r['fold_hi']:+.4f}]" if "fold_lo" in r else "—"
            lines.append(f"| {b['arm']} | {b['head']} | {b['verdict']} | {m[0]} | {r['diff']:+.4f} | {cl} | "
                         f"{_p_cell(r.get('p_clustered'), h_cl.get(key))} | {fo} | "
                         f"{_p_cell(r.get('p_fold'), h_fd.get(key))} | "
                         f"{r['n_pairs']} / {r['n_clusters']} / {r['n_folds']} |")
    return lines


def _family_note(family_arms: list[str], heads: list[str], blocks: list[dict], family: list[tuple]) -> str:
    out = [b["arm"] + ("" if b["head"] == "pair" else f" ({b['head']})")
           for b in blocks if not b["cov"]["complete"] and any(k[:2] == (b["arm"], b["head"]) for k in family)]
    eps = ", ".join(m[0] for m in FAMILY_ENDPOINTS)
    note = (f"Holm family ({len(family)} tests: arms × head types × {{primary, co-primary}}): "
            f"{{{', '.join(family_arms)}}} × {{{', '.join(heads)}}} × {{{eps}}}. {FAMILY_BASIS}")
    if out:
        note += (" Members without a complete read enter at p = 1, so the adjusted p-values below are upper "
                 "bounds: " + ", ".join(out) + ".")
    return note


_SENSITIVITY_NOTE = (
    "Sensitivity columns (D-052; beside the pre-declared rule, never part of it): *fold-clustered 95%* = "
    "per-fold mean paired difference, t-interval with n_folds − 1 df (folds in parentheses); *p clustered* "
    "= two-sided one-sample t on the pre-declared cluster means, *p fold* = the same on the fold means; "
    "[Holm] = Holm-adjusted over the family below (primary and co-primary rows only). Verdicts are refused "
    "(INCOMPLETE) unless every decisive endpoint pairs every (cluster, head seed) the control or the arm has.")


def report(arms: list[str], control: str = "none", registry: Path = REGISTRY_PATH,
           folds: set[int] | None = None, family_arms: list[str] | None = None, note: str | None = None) -> str:
    """The read-out for ``arms`` against ``control``. ``family_arms`` adds arms to the Holm family
    without printing them (e.g. an arm still in flight); the family is always arms x head types x
    {primary, co-primary}, and it is not pre-declared (:data:`FAMILY_BASIS`, printed with it).
    ``note`` is printed under the title (e.g. what a fold subset means)."""
    rows = list(read(registry))
    if folds is not None:
        rows = [r for r in rows if (m := HEAD_RUN.match(r.get("run_id", ""))) and int(m.group("fold")) in folds]
    ctl = collect(rows, control)
    fam_arms = list(dict.fromkeys(list(arms) + list(family_arms or [])))
    family = [(arm, h, m) for arm in fam_arms for h in HEAD_TYPES for m in FAMILY_ENDPOINTS]
    blocks = []
    for arm in fam_arms:
        a = collect(rows, arm)
        for head_type in HEAD_TYPES:
            res = {m: paired(a.get(m, {}), ctl.get(m, {}), head_type) for m in PRIMARY + SCREEN + GUARDS + CONTEXT}
            cov = coverage(a, ctl, head_type)
            blocks.append({"arm": arm, "head": head_type, "res": res, "cov": cov, "shown": arm in arms,
                           "verdict": readout_verdict(res, cov)})
    h_cl, h_fd = _family(blocks, family)
    scope = "all folds found" if folds is None else "folds " + ",".join(str(f) for f in sorted(folds))
    lines = ["# S4X read-out (generated by scripts/experiments/s4x_report.py; rule pre-declared in S4X_DESIGN.md)", ""]
    if note:
        lines += [f"**{note}**", ""]
    lines += [f"Control: `{control}`; {scope}. {_SENSITIVITY_NOTE}", "",
              _family_note(fam_arms, list(HEAD_TYPES), blocks, family), "",
              "## Summary: primary and co-primary", ""]
    lines += _summary(blocks, h_cl, h_fd, "fold, seed")
    lines.append("")
    for b in blocks:
        if not b["shown"]:
            continue
        hp = {m: (h_cl.get((b["arm"], b["head"], m)), h_fd.get((b["arm"], b["head"], m))) for m in FAMILY_ENDPOINTS}
        lines.append(f"## {b['arm']} vs {control} — {b['head']}  → **{b['verdict']}**")
        lines.append("")
        lines.append(_coverage_line(b["cov"]))
        lines.append("")
        lines += _table(b["res"], holm_p=hp)
        lines.append("")
    return "\n".join(lines)


def collect_runs(rows: list[dict], run_name: str) -> dict[tuple, dict[tuple, float]]:
    """``{(eval_set, metric): {("pair", fold, head_seed): value}}`` for the runs ``<run_name>_f<k>_s<h>``
    of a head-only arm (or its control). The cluster element is the fold. The latest row wins when a
    run_id was superseded."""
    pat = re.compile(rf"^{re.escape(run_name)}_f(?P<fold>\d+)_s(?P<hs>\d+)$")
    out: dict[tuple, dict[tuple, float]] = defaultdict(dict)
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        m = pat.match(r.get("run_id", ""))
        if m:
            out[(r["eval_set"], r["metric"])][("pair", int(m.group("fold")), int(m.group("hs")))] = float(r["value"])
    return out


def head_pairs_report(pairs: list[tuple[str, str]], registry: Path = REGISTRY_PATH,
                      folds: set[int] | None = None) -> str:
    """Head-only arms: ``<arm>_f<k>_s<h>`` minus ``<control>_f<k>_s<h>``, clustered by fold (module docstring).
    Holm family: the given pairs x {primary, co-primary}; not pre-declared (:data:`FAMILY_BASIS`)."""
    rows = list(read(registry))
    family = [(arm, "pair", m) for arm, _c in pairs for m in FAMILY_ENDPOINTS]
    blocks = []
    for arm, control in pairs:
        a, c = collect_runs(rows, arm), collect_runs(rows, control)
        if folds is not None:
            a = {m: {k: v for k, v in d.items() if k[1] in folds} for m, d in a.items()}
            c = {m: {k: v for k, v in d.items() if k[1] in folds} for m, d in c.items()}
        res = {m: paired(a.get(m, {}), c.get(m, {}), "pair") for m in PRIMARY + SCREEN + GUARDS + CONTEXT}
        cov = coverage(a, c, "pair")
        blocks.append({"arm": arm, "control": control, "head": "pair", "res": res, "cov": cov, "shown": True,
                       "verdict": readout_verdict(res, cov)})
    h_cl, h_fd = _family(blocks, family)
    scope = "all folds found" if folds is None else "folds " + ",".join(str(f) for f in sorted(folds))
    lines = ["# S4X head-only read-out (generated by scripts/experiments/s4x_report.py --head-pairs; "
             "rule pre-declared in S4X_DESIGN.md section 6)", "",
             "Pairs: same outer fold and head seed. Clustered 95%: per-fold mean differences, t-interval with "
             "n_folds - 1 df. Five folds from the start, so only WORKS passes (a SCREEN PASS is not a pass).", "",
             f"{scope.capitalize()}. {_SENSITIVITY_NOTE} Here the pre-declared clusters are the folds, so both "
             "clusterings coincide.", "",
             _family_note([a for a, _c in pairs], ["head-only"], blocks, family), "",
             "## Summary: primary and co-primary", ""]
    lines += _summary(blocks, h_cl, h_fd, "folds")
    lines.append("")
    for b in blocks:
        hp = {m: (h_cl.get((b["arm"], "pair", m)), h_fd.get((b["arm"], "pair", m))) for m in FAMILY_ENDPOINTS}
        lines.append(f"## {b['arm']} vs {b['control']}  → **{b['verdict']}**")
        lines.append("")
        lines.append(_coverage_line(b["cov"]))
        lines.append("")
        lines += _table(b["res"], clusters="folds", holm_p=hp)
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--control", default="none")
    ap.add_argument("--family-arms", default=None,
                    help="comma-separated arms added to the Holm family of --arms without being printed")
    ap.add_argument("--head-pairs", default=None, help="ARM:CONTROL,... head-only arms, clustered by fold")
    ap.add_argument("--md", type=Path, default=None)
    ap.add_argument("--folds", default=None, help="comma-separated outer folds (default: all found)")
    ap.add_argument("--note", default=None, help="a line printed under the --arms read-out's title")
    a = ap.parse_args(argv)
    if not a.arms and not a.head_pairs:
        ap.error("give --arms or --head-pairs")
    if a.family_arms and not a.arms:
        ap.error("--family-arms widens the family of --arms")
    folds = {int(f) for f in a.folds.split(",")} if a.folds else None
    parts = []
    if a.arms:
        fam = [x for x in (a.family_arms or "").split(",") if x]
        parts.append(report([x for x in a.arms.split(",") if x], a.control, folds=folds, family_arms=fam,
                            note=a.note))
    if a.head_pairs:
        pairs = [tuple(p.split(":", 1)) for p in a.head_pairs.split(",") if p]
        if any(len(p) != 2 or not all(p) for p in pairs):
            ap.error("--head-pairs entries look like ARM:CONTROL")
        parts.append(head_pairs_report(pairs, folds=folds))
    text = "\n\n".join(parts)
    if a.md:
        a.md.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
