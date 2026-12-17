"""S1.9 read-out: provenance-clean co-primary and patient-cluster interval widths, from the registry only.

::

    python -m scripts.experiments.s19_report [--arms tcmae,sigreg,normpix] [--folds 0,1,2,3,4] [--md out.md]

Three sections, every number a registry value (rule 1; nothing is recomputed):

1. **Anchor, CODE-only vs mixed co-primary.** ``anchor_rebaseline_f<k>_s<h>``
   on ``L2_P2n_code_near_normal`` against ``L2_P2n_near_normal`` (and the six-label
   ``L2_P2_near_normal`` for reference): means over runs, per-fold means and the
   paired difference clustered by fold (t-interval, ``n_folds - 1`` df), through
   :func:`scripts.experiments.s4x_report.paired`, with the exact sign-flip p and
   tie counts (below). Then the anchor's headline intervals: mean record-level
   and mean patient-cluster (``_pcb``) interval per frame.
2. **S4X arms vs ``none`` on the provenance-clean frame.**
   :func:`scripts.experiments.s4x_report.collect` / :func:`~scripts.experiments.s4x_report.paired`
   with a custom metric list (the S1.9 sets next to the S1.8 co-primary and
   primary), under both clusterings that ``paired`` reports: (fold, pretraining
   seed), the pre-declared one, and fold alone (D-052 item 1), with their t p.
   Beside them (:func:`exactness`): the **tie counts** (pairs whose difference is
   exactly 0, and clusters / folds whose mean difference is exactly 0) and the
   **exact sign-flip p** at both clusterings (:func:`sign_flip_p`), as the audit's
   read-out finding asks whenever most differences are 0: the TPR@5% frames
   hold 32-81 positives per fold, so many pairs tie and a t-interval on a few
   non-zero cluster means overstates the evidence. With 5 folds the smallest
   attainable two-sided sign-flip p is 2/2^5 = 0.0625 (larger when a fold mean
   is 0), so the fold-level test cannot reach 0.05: a null there is a
   resolution limit of the design, not evidence of no effect.
3. **Patient-cluster vs record-level interval width**: for each run with an
   ``<eval_set>_pcb`` row, ``width(pcb) / width(record)`` against the same run's
   latest ``<eval_set>`` row of the same metric; median, quartiles and count
   per (eval_set, metric), and the number of runs whose two points differ.
   ``baseline_random`` is left out (:data:`WIDTH_EXCLUDE`): its record-level
   ``outer_fold_all`` row is a 200-draw Monte Carlo (value = mean over draws,
   interval = spread over draws), not a bootstrap of the saved draw, so neither
   its point nor its width is comparable.
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.experiments import s4x_report as S  # noqa: E402
from src.compass.provenance_frames import PCB_BASES, PCB_SUFFIX  # noqa: E402
from src.eval.registry import REGISTRY_PATH, read  # noqa: E402

ANCHOR = "anchor_rebaseline"
ANCHOR_SETS = ("L2_P2n_code_near_normal", "L2_P2n_near_normal", "L2_P2_near_normal")
METRICS = ("tpr_at_5", "auroc")
#: The arm-vs-control metric list: the provenance-clean frame first, then the S1.8 endpoints it re-reads.
ARM_METRICS = [("L2_P2n_code_near_normal", "tpr_at_5"), ("L2_P2n_code_near_normal", "auroc"),
               ("L2_P2n_near_normal", "tpr_at_5"), ("L2_P2_near_normal", "tpr_at_5"),
               ("L2_P5_worst_group", "tpr_at_5"), ("L2_P3_gap", "delta_tpr_at_5"),
               ("L2_P2_near_normal_pcb", "tpr_at_5")]
#: Runs left out of the width comparison (module docstring, section 3).
WIDTH_EXCLUDE = re.compile(r"^baseline_random_")
#: Largest number of non-zero values for which :func:`sign_flip_p` enumerates every sign vector.
EXACT_MAX = 20


def sign_flip_p(x: Sequence[float]) -> float:
    """Exact two-sided sign-flip (randomisation) p of mean 0 for the values ``x`` (cluster means).

    Under the null each value's sign is +/- with probability 1/2 independently; p is the share of
    the 2^n sign vectors whose |sum| is at least the observed |sum|. Exact zeros are dropped: their
    sign changes nothing, so p is the same with or without them. No non-zero value gives p = 1.
    The smallest attainable p is 2 / 2^n_nonzero.
    """
    v = np.asarray([float(t) for t in x], dtype=float)
    v = v[v != 0.0]
    if v.size == 0:
        return 1.0
    if v.size > EXACT_MAX:
        raise ValueError(f"{v.size} non-zero values; exact enumeration is limited to {EXACT_MAX}")
    obs = abs(float(v.sum()))
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=v.size)))
    sums = np.abs(signs @ v)
    tol = 1e-12 * max(1.0, float(np.abs(v).sum()))
    return float(np.mean(sums >= obs - tol))


def exactness(arm_v: dict[tuple, float], ctl_v: dict[tuple, float], head_type: str) -> dict:
    """Tie counts and exact sign-flip p of the pairs :func:`scripts.experiments.s4x_report.paired` uses.

    Pairs are keyed as in ``paired`` (``key[0]`` the head type, ``key[1]`` the cluster); clusters are
    ``key[1]`` and folds :func:`scripts.experiments.s4x_report._fold` of it. Returns ``n_pairs``,
    ``zero_pairs`` (difference exactly 0), ``n_clusters``, ``zero_clusters``, ``n_folds``, ``zero_folds``
    (mean difference exactly 0), ``fold_means``, ``sf_p_clustered``, ``sf_p_fold`` and ``sf_min_fold``
    (the smallest p the fold-level test can reach with these folds).
    """
    keys = sorted(k for k in arm_v if k in ctl_v and k[0] == head_type)
    if not keys:
        return {"n_pairs": 0}
    by_cl: dict[tuple, list[float]] = defaultdict(list)
    by_fold: dict[int, list[float]] = defaultdict(list)
    zero = 0
    for k in keys:
        d = arm_v[k] - ctl_v[k]
        zero += d == 0.0
        by_cl[k[1]].append(d)
        by_fold[S._fold(k[1])].append(d)
    cm = [float(np.mean(by_cl[c])) for c in sorted(by_cl)]
    fm = [float(np.mean(by_fold[f])) for f in sorted(by_fold)]
    nz_f = sum(1 for t in fm if t != 0.0)
    return {"n_pairs": len(keys), "zero_pairs": int(zero), "n_clusters": len(cm),
            "zero_clusters": sum(1 for t in cm if t == 0.0), "n_folds": len(fm), "zero_folds": len(fm) - nz_f,
            "fold_means": fm, "sf_p_clustered": sign_flip_p(cm), "sf_p_fold": sign_flip_p(fm),
            "sf_min_fold": 2.0 / 2 ** nz_f if nz_f else 1.0}


def _exact_cells(ex: dict) -> str:
    """exact sign-flip p (fold, seed) / fold | zero pairs | zero clusters / folds | fold means."""
    if not ex.get("n_pairs"):
        return "— | — | — | —"
    fm = ", ".join(f"{t:+.4f}" for t in ex["fold_means"])
    return (f"{_p(ex['sf_p_clustered'])} / {_p(ex['sf_p_fold'])} (min {ex['sf_min_fold']:.3g}) | "
            f"{ex['zero_pairs']}/{ex['n_pairs']} | {ex['zero_clusters']}/{ex['n_clusters']} / "
            f"{ex['zero_folds']}/{ex['n_folds']} | {fm}")


def _p(p) -> str:
    return "—" if p is None else (f"{p:.2g}" if p >= 0.001 else "<0.001")


def _arm_cells(res: dict) -> str:
    """arm | control | diff | (fold, seed) 95% (p) | fold 95% (p) | pairs / clusters / folds."""
    if not res.get("n_pairs"):
        return "— | — | — | — | — | 0"
    cl = (f"[{res['clustered_lo']:+.3f}, {res['clustered_hi']:+.3f}] ({_p(res.get('p_clustered'))})"
          if "clustered_lo" in res else "—")
    fd = (f"[{res['fold_lo']:+.3f}, {res['fold_hi']:+.3f}] ({_p(res.get('p_fold'))})" if "fold_lo" in res else "—")
    return (f"{res['arm']:.3f} | {res['control']:.3f} | {res['diff']:+.3f} | {cl} | {fd} | "
            f"{res['n_pairs']} / {res['n_clusters']} / {res.get('n_folds', '—')}")


def _cell(res: dict) -> str:
    if not res.get("n_pairs"):
        return "— | — | — | — | 0"
    cl = f"[{res['clustered_lo']:+.3f}, {res['clustered_hi']:+.3f}]" if "clustered_lo" in res else "—"
    return f"{res['arm']:.3f} | {res['control']:.3f} | {res['diff']:+.3f} | {cl} | {res['n_pairs']} / {res['n_clusters']}"


def anchor_section(rows: list[dict], run_name: str = ANCHOR, folds: Optional[set[int]] = None) -> list[str]:
    vals = S.collect_runs(rows, run_name)
    if folds is not None:
        vals = {m: {k: v for k, v in d.items() if k[1] in folds} for m, d in vals.items()}
    lines = [f"## {run_name}: CODE-only vs mixed normal-ECG co-primary", "",
             "| eval_set / metric | mean | per-fold means (f0..f4) | runs |", "|---|---|---|---|"]
    for es in ANCHOR_SETS:
        for m in METRICS:
            d = vals.get((es, m), {})
            if not d:
                lines.append(f"| {es} / {m} | — | — | 0 |")
                continue
            per = defaultdict(list)
            for (_, f, _h), v in d.items():
                per[f].append(v)
            pf = ", ".join(f"{np.mean(per[f]):.3f}" for f in sorted(per))
            lines.append(f"| {es} / {m} | {np.mean(list(d.values())):.3f} | {pf} | {len(d)} |")
    lines += ["", "Paired within run (same fold and head seed), clustered by fold (t, n_folds - 1 df), with the "
              "exact sign-flip p over folds (module docstring):", "",
              "| contrast / metric | first | second | diff | clustered 95% | pairs / folds | exact sign-flip p fold "
              "(min) | zero pairs | zero folds | fold means |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a, b in ((ANCHOR_SETS[0], ANCHOR_SETS[1]), (ANCHOR_SETS[0], ANCHOR_SETS[2])):
        for m in METRICS:
            av, bv = vals.get((a, m), {}), vals.get((b, m), {})
            res, ex = S.paired(av, bv, "pair"), exactness(av, bv, "pair")
            ec = (f"{_p(ex['sf_p_fold'])} ({ex['sf_min_fold']:.3g}) | {ex['zero_pairs']}/{ex['n_pairs']} | "
                  f"{ex['zero_folds']}/{ex['n_folds']} | " + ", ".join(f"{t:+.4f}" for t in ex["fold_means"])
                  if ex.get("n_pairs") else "— | — | — | —")
            lines.append(f"| {a} − {b} / {m} | {_cell(res)} | {ec} |")
    return lines


def headline_intervals(rows: Iterable[dict], run_name: str = ANCHOR, bases: Sequence[str] = PCB_BASES,
                       folds: Optional[set[int]] = None) -> list[str]:
    """Per frame with a ``_pcb`` twin: the runs' mean point, mean record-level and mean patient-cluster
    interval and their median width ratio, over the runs ``<run_name>_f<k>_s<h>`` that have both rows."""
    pat = re.compile(rf"^{re.escape(run_name)}_f(?P<fold>\d+)_s(?P<hs>\d+)$")
    latest: dict[tuple, dict] = {}
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        m = pat.match(r.get("run_id", ""))
        if not m or (folds is not None and int(m.group("fold")) not in folds) or r.get("ci_low") is None:
            continue
        latest[(r["run_id"], r["eval_set"], r["metric"])] = r
    lines = [f"## {run_name}: record-level vs patient-cluster (`_pcb`) intervals", "",
             "Means over runs having both rows (point, interval ends); width ratio = median over runs of "
             "pcb width / record width.", "",
             "| eval_set / metric | runs | point | record-level 95% | patient-cluster 95% | width ratio |",
             "|---|---|---|---|---|---|"]
    for base in bases:
        for metric in METRICS:
            pairs = [(rec, latest.get((rid, base + PCB_SUFFIX, metric)))
                     for (rid, es, mt), rec in latest.items() if es == base and mt == metric]
            pairs = [(a, b) for a, b in pairs if b is not None]
            if not pairs:
                lines.append(f"| {base} / {metric} | 0 | — | — | — | — |")
                continue
            pt = np.mean([a["value"] for a, _ in pairs])
            rl, rh = np.mean([a["ci_low"] for a, _ in pairs]), np.mean([a["ci_high"] for a, _ in pairs])
            pl, ph = np.mean([b["ci_low"] for _, b in pairs]), np.mean([b["ci_high"] for _, b in pairs])
            ratios = [(b["ci_high"] - b["ci_low"]) / (a["ci_high"] - a["ci_low"]) for a, b in pairs
                      if a["ci_high"] > a["ci_low"]]
            ratio = f"{np.median(ratios):.2f}" if ratios else "—"
            lines.append(f"| {base} / {metric} | {len(pairs)} | {pt:.3f} | [{rl:.3f}, {rh:.3f}] | "
                         f"[{pl:.3f}, {ph:.3f}] | {ratio} |")
    return lines


def arm_section(rows: list[dict], arms: Sequence[str], control: str = "none",
                metrics: Sequence[tuple[str, str]] = tuple(ARM_METRICS), folds: Optional[set[int]] = None) -> list[str]:
    if folds is not None:
        rows = [r for r in rows if (m := S.HEAD_RUN.match(r.get("run_id", ""))) and int(m.group("fold")) in folds]
    ctl = S.collect(rows, control)
    lines = []
    for arm in arms:
        a = S.collect(rows, arm)
        for head_type in ("anchorhead", "demo"):
            lines += [f"## {arm} − {control} — {head_type}", "",
                      "| eval_set / metric | arm | control | diff | (fold, pretrain seed) 95% (p) | fold 95% (p) "
                      "| pairs / clusters / folds | exact sign-flip p (fold, seed) / fold (min fold) | zero pairs "
                      "| zero clusters / folds | fold means |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for m in metrics:
                av, cv = a.get(m, {}), ctl.get(m, {})
                lines.append(f"| {m[0]} / {m[1]} | {_arm_cells(S.paired(av, cv, head_type))} | "
                             f"{_exact_cells(exactness(av, cv, head_type))} |")
            lines.append("")
    return lines


def width_ratios(rows: Iterable[dict], bases: Sequence[str] = PCB_BASES,
                 run_filter: Optional[re.Pattern] = None,
                 exclude: Optional[re.Pattern] = None) -> dict[tuple[str, str], dict]:
    """``{(base eval_set, metric): {ratios, n, point_mismatch}}``; the latest row of each (run, eval_set, metric) wins.

    A record-level row of zero width (a degenerate interval, e.g. TPR@5% = 0 in every replicate) gives no ratio.
    """
    latest: dict[tuple, dict] = {}
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        if run_filter is not None and not run_filter.search(r["run_id"]):
            continue
        if exclude is not None and exclude.search(r["run_id"]):
            continue
        es = r["eval_set"]
        base = es[: -len(PCB_SUFFIX)] if es.endswith(PCB_SUFFIX) else es
        if base in bases and r.get("ci_low") is not None:
            latest[(r["run_id"], es, r["metric"])] = r
    out: dict[tuple[str, str], dict] = {}
    for (run_id, es, metric), pcb in latest.items():
        if not es.endswith(PCB_SUFFIX):
            continue
        base = es[: -len(PCB_SUFFIX)]
        rec = latest.get((run_id, base, metric))
        if rec is None:
            continue
        e = out.setdefault((base, metric), {"ratios": [], "point_mismatch": 0})
        w_rec = rec["ci_high"] - rec["ci_low"]
        if w_rec > 0:
            e["ratios"].append((pcb["ci_high"] - pcb["ci_low"]) / w_rec)
        if abs(pcb["value"] - rec["value"]) > 1e-12:
            e["point_mismatch"] += 1
    for e in out.values():
        r = np.asarray(e["ratios"], dtype=float)
        e.update(n=int(r.size), median=float(np.median(r)) if r.size else float("nan"),
                 q1=float(np.percentile(r, 25)) if r.size else float("nan"),
                 q3=float(np.percentile(r, 75)) if r.size else float("nan"))
    return out


def width_section(rows: list[dict]) -> list[str]:
    lines = ["## Patient-cluster vs record-level interval width", "",
             f"Runs matching `{WIDTH_EXCLUDE.pattern}` left out (Monte Carlo record-level rows). Runs whose "
             "record-level interval has zero width give no ratio.", "",
             "| eval_set / metric | runs | median width ratio | IQR | points differing |", "|---|---|---|---|---|"]
    for (base, metric), e in sorted(width_ratios(rows, exclude=WIDTH_EXCLUDE).items()):
        lines.append(f"| {base} / {metric} | {e['n']} | {e['median']:.2f} | [{e['q1']:.2f}, {e['q3']:.2f}] | "
                     f"{e['point_mismatch']} |")
    return lines


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    ap.add_argument("--arms", default="tcmae,sigreg,normpix")
    ap.add_argument("--control", default="none")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--md", type=Path, default=None)
    a = ap.parse_args(argv)
    rows = list(read(a.registry))
    folds = {int(f) for f in a.folds.split(",")} if a.folds else None
    lines = ["# S1.9 read-out (scripts/experiments/s19_report.py; registry values only)", ""]
    lines += anchor_section(rows, folds=folds) + [""]
    lines += headline_intervals(rows, folds=folds) + [""]
    lines += arm_section(rows, [x for x in a.arms.split(",") if x], a.control, folds=folds)
    lines += width_section(rows)
    text = "\n".join(lines)
    if a.md:
        a.md.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
