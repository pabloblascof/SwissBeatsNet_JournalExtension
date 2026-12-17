"""S9.warrant -- the battery warrant (D-023) as registry rows: rank agreement of clean and shifted TPR@5%.

Across the 13 S4.1 configurations (fold 0; the seed-0 encoder of each (objective, beta) arm; mean over its head
runs), Spearman's rho and Kendall's tau-b between the unshifted reporting-fold TPR@5% (``outer_fold_all``) and
the TPR@5% of the same configuration under each synthesised shift: P2 near-normal positives (six-label and
``normal_ecg``), P3 hard negatives, P5 worst group, and P1 lead dropout (tier 3), 60 Hz mains (tier 2) and the
worst corruption. D-023 computed them from ``docs/journal/S1.7_warrant_data.json``, which is not the registry;
here every per-configuration mean is rebuilt from the registry rows of the head runs
``obj_<objective>_b<beta>_s0_f0_s<h>`` (tasks S4.1 and, for P1, S2.4), and ``--check-json`` compares them with
that file.

Per-configuration means. The newest row of each (run, eval_set, metric). Every frame needs all three head
seeds except P1: five of the 13 configurations were scored under corruption on one head run only (S2.4, queue
``p1_objectives``), so a P1 mean is over the head runs that exist (1-3, recorded in the notes), as in D-023.
P1 is scored on an enriched frame (~19% prevalence) and is read qualitatively (D-052 item 5).

Ties. Each mean is a ratio of integer counts, so equal means are ties; summation order can separate two equal
means by one ulp and turn a tie into an order. Means are rounded to :data:`TIE_DECIMALS` decimals before
ranking, far below the 1/(3 n_pos) resolution of a TPR@5% mean.

Interval. 1000x percentile bootstrap over the 13 configurations: pairs resampled with replacement, one draw of
indices shared by every shift and both statistics; a replicate with a constant side has no ordering and is
dropped (the count of finite replicates is in the notes). It describes how much the coefficient depends on which
configurations were studied; it is not a sampling interval over a population of models.

Rows (through :mod:`scripts.experiments.register_analysis`)::

    run_id   analysis_warrant_battery_s41_fold0
    eval_set S9.warrant:rank.<shift eval_set>        metric spearman | kendall
    model    family_s41_fold0    split outer_fold_0    seed 0    n_total 13

    python -m scripts.experiments.register_warrant [--dry-run] [--check-json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.register_analysis import Analysis  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402

WARRANT_JSON = REPO_ROOT / "docs" / "journal" / "S1.7_warrant_data.json"

STREAM = "warrant"
ANALYSIS_NAME = "battery_s41_fold0"
MODEL = "family_s41_fold0"
SPLIT = "outer_fold_0"
FOLD = 0
ENCODER_SEED = 0
HEAD_SEEDS = (0, 1, 2)
METRIC = "tpr_at_5"
N_BOOTSTRAP = M.N_BOOTSTRAP
BOOTSTRAP_SEED = 0
TIE_DECIMALS = 12
STATISTICS = tuple(M.RANK_CORRELATIONS)  # ("spearman", "kendall")

#: The 13 S4.1 configurations of D-023, as (objective, beta as written in the run id), in its order. The
#: 30-epoch arms (D-025 section 3) post-date the warrant and are not among them.
CONFIGS: tuple[tuple[str, str], ...] = (
    ("barlow_leads", "0.25"), ("barlow_leads", "1"), ("contrastive_align", "0.25"), ("contrastive_align", "1"),
    ("cosine_align", "0.25"), ("cosine_align", "1"), ("cross_lead_predictive", "0"), ("mse_align", "0.25"),
    ("mse_align", "1"), ("none", "0"), ("none_joint", "0"), ("projector_align", "0.25"), ("projector_align", "1"),
)
#: The unshifted reference: the whole reporting fold.
CLEAN = "outer_fold_all"
#: (eval_set, every head seed required?, key of the same target in S1.7_warrant_data.json), in D-023's order.
SHIFTS: tuple[tuple[str, bool, str], ...] = (
    ("P2_near_normal", True, "P2_near_normal"),
    ("P2n_near_normal", True, "P2n_near_normal"),
    ("P3_hard_negatives", True, "P3_hard"),
    ("P5_worst_group", True, "P5_worst_group"),
    ("P1_lead_dropout_s3", False, "P1_lead_dropout_s3"),
    ("P1_powerline_60_s2", False, "P1_powerline_60_s2"),
    ("P1_worst", False, "P1_worst"),
)


def config_name(objective: str, beta: str) -> str:
    """``mse_align_b0.25``: the configuration's name (as in S1.7_warrant_data.json)."""
    return f"{objective}_b{beta}"


def head_run(objective: str, beta: str, head_seed: int) -> str:
    return f"obj_{objective}_b{beta}_s{ENCODER_SEED}_f{FOLD}_s{head_seed}"


def eval_key(eval_set: str) -> str:
    """The statistic key of one shift: eval_set ``S9.warrant:rank.<eval_set>``."""
    return f"rank.{eval_set}"


def _newest(rows: Iterable[dict], runs: dict[str, tuple[int, int]], eval_sets: set[str]) -> dict[tuple, dict]:
    """``{(config index, head seed, eval_set): newest row}`` for ``metric = tpr_at_5``; provisional rows never count."""
    out: dict[tuple, tuple[tuple, dict]] = {}
    for i, r in enumerate(rows):
        key = runs.get(r.get("run_id"))
        if key is None or r.get("metric") != METRIC or r.get("eval_set") not in eval_sets or r.get("provisional"):
            continue
        k = (*key, r["eval_set"])
        order = (str(r["timestamp"]), i)
        if k not in out or order >= out[k][0]:
            out[k] = (order, r)
    return {k: v[1] for k, v in out.items()}


def config_means(rows: Iterable[dict]) -> dict[str, dict[str, Any]]:
    """Per-configuration means of every frame, from the registry rows.

    ``{eval_set: {"values": [13 means or None], "n_runs": [13 counts], "complete": bool}}`` for the clean frame
    and every shift. A mean is ``None`` when a frame that needs every head seed lacks one, or when no head run
    has the frame; ``complete`` is True only when all 13 means exist."""
    runs = {head_run(o, b, h): (i, h) for i, (o, b) in enumerate(CONFIGS) for h in HEAD_SEEDS}
    frames = [(CLEAN, True)] + [(es, full) for es, full, _ in SHIFTS]
    newest = _newest(rows, runs, {es for es, _ in frames})
    out: dict[str, dict[str, Any]] = {}
    for es, full in frames:
        values, n_runs = [], []
        for i in range(len(CONFIGS)):
            got = [float(newest[(i, h, es)]["value"]) for h in HEAD_SEEDS if (i, h, es) in newest]
            n_runs.append(len(got))
            ok = len(got) == len(HEAD_SEEDS) if full else len(got) > 0
            values.append(float(np.mean(got)) if ok else None)
        out[es] = {"values": values, "n_runs": n_runs, "complete": all(v is not None for v in values)}
    return out


def tie_rounded(values: Iterable[float]) -> np.ndarray:
    return np.round(np.asarray(list(values), dtype=np.float64), TIE_DECIMALS)


def rank_stats(x: Iterable[float], y: Iterable[float]) -> dict[str, float]:
    """``{"spearman": rho, "kendall": tau_b}`` of the tie-rounded values (:mod:`src.eval.metrics`)."""
    xr, yr = tie_rounded(x), tie_rounded(y)
    return {name: M.RANK_CORRELATIONS[name](xr, yr) for name in STATISTICS}


def bootstrap(x: np.ndarray, ys: dict[str, np.ndarray], n_bootstrap: int = N_BOOTSTRAP,
              seed: int = BOOTSTRAP_SEED) -> dict[str, dict[str, tuple[float, float, int]]]:
    """``{shift: {statistic: (ci_low, ci_high, n_finite)}}``: percentile bootstrap over configurations, one draw
    of indices shared by every shift and statistic; replicates without an ordering (NaN) are dropped."""
    x = tie_rounded(x)
    n = x.size
    idx = np.random.default_rng(seed).integers(0, n, size=(int(n_bootstrap), n))
    out: dict[str, dict[str, tuple[float, float, int]]] = {}
    for es, y in ys.items():
        y = tie_rounded(y)
        reps = {name: np.array([M.RANK_CORRELATIONS[name](x[b], y[b]) for b in idx]) for name in STATISTICS}
        out[es] = {}
        for name, v in reps.items():
            v = v[np.isfinite(v)]
            lo, hi = (np.percentile(v, [2.5, 97.5]) if v.size else (np.nan, np.nan))
            out[es][name] = (float(lo), float(hi), int(v.size))
    return out


def compute(rows: Iterable[dict], n_bootstrap: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """Means, the two statistics per shift and their bootstrap intervals. A shift whose clean or shifted means are
    incomplete gets no statistics (``stats[es] = None``)."""
    means = config_means(rows)
    res: dict[str, Any] = {"configs": [config_name(o, b) for o, b in CONFIGS], "means": means, "stats": {},
                           "intervals": {}}
    if not means[CLEAN]["complete"]:
        res["stats"] = {es: None for es, _, _ in SHIFTS}
        return res
    x = np.array(means[CLEAN]["values"])
    ys = {}
    for es, _, _ in SHIFTS:
        if means[es]["complete"]:
            ys[es] = np.array(means[es]["values"])
            res["stats"][es] = rank_stats(x, ys[es])
        else:
            res["stats"][es] = None
    res["intervals"] = bootstrap(x, ys, n_bootstrap, seed)
    return res


def params() -> dict[str, Any]:
    """The parameters hashed into ``config_sha``."""
    return {"configs": [config_name(o, b) for o, b in CONFIGS], "fold": FOLD, "encoder_seed": ENCODER_SEED,
            "head_seeds": list(HEAD_SEEDS), "metric": METRIC, "clean": CLEAN,
            "shifts": [es for es, _, _ in SHIFTS], "p1_partial_head_runs": True, "tie_decimals": TIE_DECIMALS,
            "n_bootstrap": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED, "statistics": list(STATISTICS)}


def _note(es: str, full: bool, means: dict, n_finite: int) -> str:
    n_runs = means[es]["n_runs"]
    runs = ("3 head runs per configuration" if full
            else f"head runs per configuration {min(n_runs)}-{max(n_runs)} ({sum(n == 1 for n in n_runs)} of "
                 f"{len(n_runs)} from one run; S2.4); P1 enriched frame, qualitative (D-052 item 5)")
    return (f"family s41_fold0: the {len(CONFIGS)} S4.1 configurations of D-023 (fold 0, seed-0 encoders, runs "
            f"obj_<objective>_b<beta>_s0_f0_s<h>); x = {CLEAN} {METRIC}, y = {es} {METRIC}, per-configuration "
            f"means of the newest rows ({runs}); means rounded to {TIE_DECIMALS} decimals before ranking (ties); "
            f"ci = {N_BOOTSTRAP}x percentile bootstrap over configurations (pairs, seed {BOOTSTRAP_SEED}, "
            f"{n_finite} finite replicates); D-023")


def register(res: dict[str, Any], *, dry_run: bool = False, registry_path: Optional[Path] = None,
             git_sha: Optional[str] = None) -> Analysis:
    an = Analysis(STREAM, ANALYSIS_NAME, script=Path(__file__), params=params(), model=MODEL, split=SPLIT, seed=0,
                  registry_path=registry_path, dry_run=dry_run, git_sha=git_sha)
    for es, full, _ in SHIFTS:
        st = res["stats"].get(es)
        if st is None:
            continue
        for name in STATISTICS:
            lo, hi, n_finite = res["intervals"][es][name]
            an.scalar(eval_key(es), name, st[name], ci=(lo, hi), n_total=len(CONFIGS),
                      notes=_note(es, full, res["means"], n_finite))
    return an


def check_json(res: dict[str, Any], path: Path = WARRANT_JSON) -> list[str]:
    """Compare the registry-built means and statistics with ``S1.7_warrant_data.json``; one line per finding
    (``MISMATCH`` for a mean that differs by more than 1e-12 or a statistic that differs by more than 1e-9)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    lines: list[str] = []
    if data["arms"] != res["configs"]:
        lines.append(f"MISMATCH configurations: json {data['arms']} vs registry {res['configs']}")
        return lines
    pairs = [(CLEAN, data["clean"])] + [(es, data["targets"][key]) for es, _, key in SHIFTS]
    for es, ref in pairs:
        mine = res["means"][es]["values"]
        diffs = [abs(a - b) for a, b in zip(mine, ref) if a is not None]
        worst = max(diffs) if len(diffs) == len(ref) else float("inf")
        tag = "ok" if worst <= 1e-12 else "MISMATCH"
        lines.append(f"{tag} means {es}: max |registry - json| = {worst:.3g} over {len(diffs)} configurations; "
                     f"head runs per configuration {res['means'][es]['n_runs']}")
    for es, _, key in SHIFTS:
        st = res["stats"].get(es)
        ref = data["stats"].get(key)  # [n, rho, p(rho), tau]
        if st is None or ref is None:
            lines.append(f"MISMATCH stats {es}: missing on one side")
            continue
        raw = {name: M.RANK_CORRELATIONS[name](data["clean"], data["targets"][key]) for name in STATISTICS}
        for name, j in (("spearman", ref[1]), ("kendall", ref[3])):
            tag = "ok" if abs(st[name] - j) <= 1e-9 else "MISMATCH"
            lines.append(f"{tag} {name} {es}: registry {st[name]:+.6f} vs json {j:+.6f} (json values ranked as "
                         f"stored, no tie rounding: {raw[name]:+.6f})")
    return lines


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="compute and print; append nothing")
    ap.add_argument("--check-json", action="store_true", help="compare with docs/journal/S1.7_warrant_data.json")
    ap.add_argument("--json", type=Path, default=None, help="also write the statistics file (Analysis.write_json)")
    ap.add_argument("--registry", type=Path, default=None)
    a = ap.parse_args(argv)
    res = compute(R.read(a.registry))
    for es, _, _ in SHIFTS:
        st, iv = res["stats"].get(es), res["intervals"].get(es, {})
        if st is None:
            print(f"{es:22s} incomplete: no statistic")
            continue
        print(f"{es:22s} " + "  ".join(f"{n} {st[n]:+.3f} [{iv[n][0]:+.3f}, {iv[n][1]:+.3f}] ({iv[n][2]} finite)"
                                        for n in STATISTICS))
    if a.check_json:
        for line in check_json(res):
            print(line)
    an = register(res, dry_run=a.dry_run, registry_path=a.registry)
    if a.json:
        an.write_json(a.json)
    an.report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
