"""S4.2 follow-up, part A: free analyses of the fold-0 synthesised-adversary pattern (exploratory).

Design: ``docs/journal/S42_FOLLOWUP.md`` section 3, written before this module ran. Fold 0 is the discovery
fold: nothing here can confirm the pattern; it describes it and screens mechanisms H0-H5.

Inputs, nothing else:

* registry rows (``results/registry.jsonl``; latest row per run, eval set and metric);
* the saved fold predictions of each head run (``preds_outer_fold_all.parquet``, ``preds_P2_near_normal.parquet``,
  ``preds_train_pool_f0.parquet``) and ``data/cache/metadata.parquet``.

Pairing: every arm's head run ``(pretraining seed p, head seed h)`` against the 10-epoch ``none`` reference
``obj_none_b0_s{p}_f0_s{h}`` (the S4.2 read-out's reference, D-055); the difference is clustered by pretraining
seed (3 cluster means, t with 2 df), as in S4X_DESIGN section 3.

Sections:

* **A1** where ``none`` sits among every 10-epoch fold-0 encoder on ``L2_P2_near_normal`` (anchor head);
  reproducibility of the reference (S4.1 heads vs S4X-contract heads on the same encoders); none_e30 and the
  anchor (H5);
* **A2** which positives: the ``L2_P2_near_normal`` / ``L2_P2n_near_normal`` points rebuilt from the saved
  predictions with the registered frames (``src.compass.duration.construct`` with the run's seed; flagged set =
  the official scorer's top :func:`src.eval.metrics.flagged_count` records, checked equal to the registry point),
  decomposed exactly by positive stratum; the raw ``P2_near_normal`` frame split by short (< 8 s) vs long
  positives and the composition of the flagged negatives; the head's short - long logit offset among CODE-15%
  negatives (fold and training pool) (H3, H4);
* **A3** arm - reference on registry frames, including the S1.9 ones (``L2_P2n_code_near_normal``, ``L2_P3_*``,
  ``L2_P5_*``) once back-filled;
* **A4** P4 probes and centred geometry / content probes (``repr_*`` rows).

::

    python -m scripts.experiments.s42_followup_analysis [--md results/experiments/s42_followup_partA.md]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.compass import duration as D  # noqa: E402
from src.compass import p2_near_normal  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval.registry import REGISTRY_PATH, read  # noqa: E402

RUNS = REPO / "results" / "runs"
METADATA = REPO / "data" / "cache" / "metadata.parquet"
SEEDS = (0, 1, 2)
REF = "obj_none_b0_s{p}_f0_s{h}"
#: Arms analysed against the reference, as run-id templates over (pretraining seed p, head seed h).
ARMS: dict[str, str] = {
    "synth w0.03": "s42_adv_synth_w0.03_s{p}_f0_s{h}",
    "synth w0.1": "s42_adv_synth_w0.1_s{p}_f0_s{h}",
    "synth w0.3": "s42_adv_synth_w0.3_s{p}_f0_s{h}",
    "synth w1": "long_adv_synth_per_lead_b0_w1_dann_s{p}_f0_s{h}",
    "synth w3": "long_adv_synth_per_lead_b0_w3_dann_s{p}_f0_s{h}",
    "cohort w0.1": "s42_adv_cohort_w0.1_s{p}_f0_s{h}",
    "acquisition w0.1": "s42_adv_acquisition_w0.1_s{p}_f0_s{h}",
    "none_e30": "long_none_per_lead_b0_e30_s{p}_f0_s{h}",
}
SYNTH = [a for a in ARMS if a.startswith("synth")]
#: A2b: other fold-0 families whose per-positive flags are compared with the synth arms' (are the gained
#: positives specific to the synthesised-acquisition arms?). Templates over (p, h); the anchor has no p.
OTHERS: dict[str, str] = {
    "anchor (no cont. pretraining)": "anchor_rebaseline_f0_s{h}",
    "contrastive_align b0.25": "obj_contrastive_align_b0.25_s{p}_f0_s{h}",
    "tcmae": "s4x_anchorhead_tcmae_per_lead_b0_f0_s{p}_f0_s{h}",
    "tcmae_e30": "s4x_anchorhead_tcmae_e30_per_lead_b0_f0_s{p}_f0_s{h}",
    "tcmae_sigreg": "s4x_anchorhead_tcmae_sigreg_per_lead_b0_f0_s{p}_f0_s{h}",
    "lejepa": "s4x_anchorhead_lejepa_per_lead_b0_f0_s{p}_f0_s{h}",
    "sigreg": "s4x_anchorhead_sigreg_per_lead_b0_f0_s{p}_f0_s{h}",
    "normpix": "s4x_anchorhead_normpix_per_lead_b0_f0_s{p}_f0_s{h}",
}
#: The same encoders as REF, scored through the S4X contract (A1 reproducibility check).
REF_S4X = "s4x_anchorhead_none_per_lead_b0_f0_s{p}_f0_s{h}"
ANCHOR = "anchor_rebaseline_f0_s{h}"
#: Encoder repr runs: arm -> run-id template over p; the reference's centred metrics come from repr2 (D-034 v2).
REPR = {
    **{f"synth w{w}": f"repr_adv_synth_per_lead_b0_w{w}_dann_f0_s{{p}}_f0_s0" for w in ("0.03", "0.1", "0.3", "1", "3")},
    "cohort w0.1": "repr_adv_cohort_per_lead_b0_w0.1_dann_f0_s{p}_f0_s0",
    "acquisition w0.1": "repr_adv_acquisition_per_lead_b0_w0.1_dann_f0_s{p}_f0_s0",
    "none_e30": "repr_none_per_lead_b0_e30_f0_s{p}_f0_s0",
}
REPR_REF = ("repr2_none_per_lead_b0_f0_s{p}_f0_s0", "repr_none_per_lead_b0_f0_s{p}_f0_s0")

#: A3: registry frames read arm - reference (eval_set, metric).
A3_SETS = [
    ("L2_P2_near_normal", "tpr_at_5"), ("L2_P2_near_normal", "auroc"),
    ("L2_P2n_near_normal", "tpr_at_5"), ("L2_P2n_near_normal", "auroc"),
    ("L2_P2n_code_near_normal", "tpr_at_5"), ("L2_P2n_code_near_normal", "auroc"),
    ("L2_P2_abnormal", "tpr_at_5"), ("L2_P2_gap", "delta_tpr_at_5"), ("L2_P2n_abnormal", "tpr_at_5"),
    ("L2_all", "tpr_at_5"), ("L2_hard", "tpr_at_5"),
    ("L2_P3_hard_negatives", "tpr_at_5"), ("L2_P3_easy_negatives", "tpr_at_5"), ("L2_P3_gap", "delta_tpr_at_5"),
    ("L2_P5_mean_group", "tpr_at_5"), ("L2_P5_worst_group", "tpr_at_5"),
    ("DA_P2_near_normal", "tpr_at_5"), ("DA_P2n_near_normal", "tpr_at_5"), ("DA_outer_fold_all", "tpr_at_5"),
    ("P2_near_normal", "tpr_at_5"), ("P2_abnormal", "tpr_at_5"), ("P2n_near_normal", "tpr_at_5"),
    ("P3_hard_negatives", "tpr_at_5"), ("P3_gap", "delta_tpr_at_5"), ("P5_worst_group", "tpr_at_5"),
    ("outer_fold_all", "tpr_at_5"), ("outer_fold_all", "auroc"),
    ("P4_probe_source", "balanced_accuracy"), ("P4_probe_duration", "balanced_accuracy"),
    ("P4_probe_fs", "balanced_accuracy"),
]
A4_METRICS = ["S23_lead_specific_share_cls", "S23_lead_specific_share_mean", "S23_interlead_cosine_centred_cls",
              "S23_interlead_cosine_centred_mean", "S23_anisotropy_cls", "S23_anisotropy_mean",
              "S23_content_probe_cls", "S23_content_probe_near_normal_cls", "S23_content_probe_abnormal_cls",
              "S23_content_probe_mean", "S23_content_probe_near_normal_mean", "S23_content_probe_abnormal_mean"]


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


def clustered(diffs: dict[tuple[int, int], float]) -> dict[str, Any]:
    """Paired differences keyed ``(p, h)`` -> mean, t-interval over pretraining-seed cluster means (df = n-1),
    and the count of positive / zero pairs. NaN when fewer than two clusters."""
    by_p: dict[int, list[float]] = defaultdict(list)
    for (p, _h), d in diffs.items():
        if np.isfinite(d):
            by_p[p].append(d)
    cm = np.array([np.mean(v) for _, v in sorted(by_p.items())])
    vals = np.array([d for d in diffs.values() if np.isfinite(d)])
    out = {"n": len(vals), "n_pos": int((vals > 0).sum()), "n_zero": int((vals == 0).sum()),
           "mean": float(vals.mean()) if len(vals) else float("nan"), "lo": float("nan"), "hi": float("nan"),
           "clusters": cm.tolist()}
    if len(cm) >= 2:
        se = cm.std(ddof=1) / np.sqrt(len(cm))
        q = stats.t.ppf(0.975, len(cm) - 1)
        out.update(lo=float(cm.mean() - q * se), hi=float(cm.mean() + q * se))
    return out


def fmt(r: dict[str, Any], digits: int = 3) -> str:
    if not r or not np.isfinite(r.get("mean", float("nan"))):
        return "–"
    s = f"{r['mean']:+.{digits}f}"
    if np.isfinite(r["lo"]):
        s += f" [{r['lo']:+.{digits}f}, {r['hi']:+.{digits}f}]"
    return s + f" ({r['n_pos']}/{r['n']}" + (f", {r['n_zero']} tie" if r["n_zero"] else "") + ")"


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


def latest_rows(path: Path = REGISTRY_PATH) -> dict[tuple[str, str, str], dict]:
    out: dict[tuple[str, str, str], dict] = {}
    for r in read(path):
        k = (r["run_id"], r["eval_set"], r["metric"])
        if k not in out or r["timestamp"] >= out[k]["timestamp"]:
            out[k] = r
    return out


def value(rows: dict, run_id: str, eval_set: str, metric: str) -> float:
    r = rows.get((run_id, eval_set, metric))
    return float(r["value"]) if r else float("nan")


def arm_diffs(rows: dict, arm_t: str, ref_t: str, eval_set: str, metric: str) -> dict[tuple[int, int], float]:
    out = {}
    for p in SEEDS:
        for h in SEEDS:
            a = value(rows, arm_t.format(p=p, h=h), eval_set, metric)
            b = value(rows, ref_t.format(p=p, h=h), eval_set, metric)
            if np.isfinite(a) and np.isfinite(b):
                out[(p, h)] = a - b
    return out


FAMILIES = [
    ("S4.1", re.compile(r"^obj_(?P<arm>.+)_s(?P<p>\d)_f0_s(?P<h>\d)$")),
    ("S4.2", re.compile(r"^s42_(?P<arm>.+)_s(?P<p>\d)_f0_s(?P<h>\d)$")),
    ("S4.1b/S4.2b", re.compile(r"^long_(?P<arm>.+)_s(?P<p>\d)_f0_s(?P<h>\d)$")),
    ("S4X", re.compile(r"^s4x_anchorhead_(?P<arm>.+)_f0_s(?P<p>\d)_f0_s(?P<h>\d)$")),
    ("anchor", re.compile(r"^(?P<arm>anchor_rebaseline)_f0_s(?P<h>\d)$")),
]


def a1_distribution(rows: dict, eval_set: str = "L2_P2_near_normal", metric: str = "tpr_at_5") -> pd.DataFrame:
    """Mean per fold-0 anchor-head family on ``eval_set`` (all runs present)."""
    acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (rid, es, me), r in rows.items():
        if es != eval_set or me != metric:
            continue
        for fam, rx in FAMILIES:
            m = rx.match(rid)
            if m:
                acc[(fam, m.group("arm"))].append(float(r["value"]))
                break
    recs = [{"family": f, "arm": a, "n": len(v), "mean": float(np.mean(v)), "min": float(np.min(v)),
             "max": float(np.max(v))} for (f, a), v in acc.items()]
    return pd.DataFrame(recs).sort_values("mean", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# A2: predictions
# --------------------------------------------------------------------------- #


def flagged_rate(df: pd.DataFrame, cons: "D.Construction", frame_seed: int) -> tuple[pd.Series, float]:
    """Per-positive share of the replicate frames in which it is flagged (the official top-k), and the point."""
    labels = df["label"].to_numpy(dtype=np.float64)
    scores = df["score"].to_numpy(dtype=np.float64)
    hits: dict[int, list[float]] = defaultdict(list)
    tprs = []
    for idx in cons.point_frames(frame_seed):
        lab, sc = labels[idx], scores[idx]
        if M.ties_matter(lab, sc):
            raise ValueError("ties at the cut: the flagged set is not unique")
        k = M.flagged_count(len(idx))
        top = np.zeros(len(idx), dtype=bool)
        top[np.argpartition(-sc, k - 1)[:k]] = True
        pos = lab == 1.0
        tprs.append(top[pos].sum() / pos.sum())
        for i, t in zip(idx[pos], top[pos]):
            hits[int(i)].append(float(t))
    rate = pd.Series({i: float(np.mean(v)) for i, v in hits.items()})
    return rate, float(np.mean(tprs))


def run_a2(run_id: str, h: int, n_exams: dict[str, int], fold_k: int = 0) -> dict[str, Any]:
    """Everything A2 needs from one head run's saved predictions."""
    d = RUNS / run_id
    fold = pd.read_parquet(d / "preds_outer_fold_all.parquet")
    out: dict[str, Any] = {"run_id": run_id}
    long = fold[D.long_mask(fold)].reset_index(drop=True)
    code_neg = (long["label"] == 0).to_numpy() & (long["source"] == D.CODE).to_numpy()
    for definition, name in (("six", "L2_P2_near_normal"), ("normal_ecg", "L2_P2n_near_normal")):
        part = p2_near_normal.partition(long, definition)
        cons = D.construct(long, part.near_normal_pos, code_neg, prevalence=D.PREVALENCE,
                           n_replicates=D.N_REPLICATES)
        rate, point = flagged_rate(long, cons, D.set_seed(h, name))
        pos = long.loc[rate.index, ["record", "source", "normal_ecg", "age_band", "sex", "patient_key"]].copy()
        pos["flag"] = rate.to_numpy()
        pos["n_exams"] = pos["patient_key"].map(n_exams).fillna(1).astype(int)
        out[name] = {"point": point, "pos": pos.drop(columns="patient_key").to_dict("list")}
    # raw P2_near_normal (all durations, as evaluated): flagged composition
    p2 = pd.read_parquet(d / "preds_P2_near_normal.parquet")
    lab, sc = p2["label"].to_numpy(float), p2["score"].to_numpy(float)
    k = M.flagged_count(len(p2))
    top = np.zeros(len(p2), dtype=bool)
    top[np.argpartition(-sc, k - 1)[:k]] = True
    short = (p2["duration_s"] < D.LONG_SECONDS).to_numpy()
    pos = lab == 1.0
    out["P2_raw"] = {
        "tpr": float(top[pos].mean()),
        "tpr_short_pos": float(top[pos & short].mean()), "tpr_long_pos": float(top[pos & ~short].mean()),
        "n_short_pos": int((pos & short).sum()), "n_long_pos": int((pos & ~short).sum()),
        "flag_neg_short_code": int((top & ~pos & short & (p2["source"] == D.CODE).to_numpy()).sum()),
        "flag_neg_long_code": int((top & ~pos & ~short & (p2["source"] == D.CODE).to_numpy()).sum()),
        "flag_neg_ptbxl": int((top & ~pos & (p2["source"] == D.PTBXL).to_numpy()).sum()), "k": int(k),
    }
    # duration reliance of the head: short - long mean logit and AUROC(short vs long) among CODE-15% negatives
    def offset(f: pd.DataFrame) -> tuple[float, float]:
        neg = f[(f["label"] == 0) & (f["source"] == D.CODE)]
        s = (neg["duration_s"] < D.LONG_SECONDS).to_numpy()
        return (float(neg["score"][s].mean() - neg["score"][~s].mean()),
                M.auroc(s.astype(float), neg["score"].to_numpy(float)))

    out["offset_fold"], out["dur_auroc_fold"] = offset(fold)
    tp = d / f"preds_train_pool_f{fold_k}.parquet"
    if tp.is_file():
        t = pd.read_parquet(tp)
        meta = pd.read_parquet(METADATA, columns=["record", "duration_s"])
        t = t.merge(meta, on="record", how="left", validate="one_to_one")
        out["offset_train"], out["dur_auroc_train"] = offset(t)
    return out


def _a2_job(args: tuple) -> dict[str, Any]:
    run_id, h, n_exams, *k = args
    try:
        return run_a2(run_id, h, n_exams, *k)
    except Exception as exc:  # noqa: BLE001 -- reported in the read-out
        return {"run_id": run_id, "error": repr(exc)}


# --------------------------------------------------------------------------- #
# Read-out
# --------------------------------------------------------------------------- #


def stratum_tpr(pos: dict[str, list], key: str, level: Any) -> float:
    df = pd.DataFrame(pos)
    sel = df[key] == level
    return float(df.loc[sel, "flag"].mean()) if sel.any() else float("nan")


def build_report(workers: int = 8) -> str:
    rows = latest_rows()
    L: list[str] = []
    w = L.append
    w("# S4.2 follow-up, part A — fold-0 analyses of the synthesised-adversary pattern (exploratory)\n")
    w("Design: `docs/journal/S42_FOLLOWUP.md` §3 (committed before this ran). Generated by "
      "`scripts/experiments/s42_followup_analysis.py` from registry rows and saved predictions only. Fold 0 is "
      "the discovery fold: nothing here confirms the pattern. Differences are arm − `none` "
      "(`obj_none_b0_s{p}_f0_s{h}`, 10 epochs), paired by (pretraining seed, head seed), mean [95% t-interval "
      "over the 3 pretraining-seed cluster means, 2 df] (pairs > 0 / pairs).\n")

    # ---- A1
    w("## A1 Reference\n")
    dist = a1_distribution(rows)
    ref_mean = float(np.nanmean([value(rows, REF.format(p=p, h=h), "L2_P2_near_normal", "tpr_at_5")
                                 for p in SEEDS for h in SEEDS]))
    w(f"`L2_P2_near_normal` TPR@5%, fold 0, anchor head, every family with rows (n runs). `none` "
      f"(`obj_none_b0`) mean {ref_mean:.3f}.\n")
    w("| rank | family | arm | n | mean | min | max |\n|---|---|---|---|---|---|---|")
    for i, r in dist.iterrows():
        w(f"| {i + 1} | {r['family']} | `{r['arm']}` | {r['n']} | {r['mean']:.3f} | {r['min']:.3f} | {r['max']:.3f} |")
    per_lead_10 = dist[(dist["family"].isin(["S4.1", "S4.2", "S4X"])) & ~dist["arm"].str.contains("joint|e30")]
    rank = int((per_lead_10["mean"] > ref_mean + 1e-12).sum()) + 1
    w(f"\nAmong the {len(per_lead_10)} 10-epoch per-lead fold-0 families (S4.1, S4.2, S4X; joint and e30 "
      f"excluded), `none` (`obj_none_b0`) ranks {rank}.\n")
    rep = arm_diffs(rows, REF_S4X, REF, "L2_P2_near_normal", "tpr_at_5")
    w(f"Reproducibility: the same `none` encoders through the S4X contract (`{REF_S4X}`) minus `obj_none_b0`: "
      f"{fmt(clustered(rep), 4)}; max |diff| {max(abs(v) for v in rep.values()) if rep else float('nan'):.4f}.\n")
    anc = [value(rows, ANCHOR.format(h=h), "L2_P2_near_normal", "tpr_at_5") for h in SEEDS]
    w(f"Fold-0 anchor (good_disco, no continued pretraining; head seeds 0–2): {np.nanmean(anc):.3f} "
      f"({', '.join(f'{v:.3f}' for v in anc)}).\n")

    # A1b: is fold 0 a fold where arms beat none? (five-fold arms, anchor head, per-fold mean differences)
    from scripts.experiments import s4x_report as S

    rl = list(read())
    w("A1b. Per-fold mean `L2_P2_near_normal` difference against `none` for every arm with five folds "
      "(S4X contract, anchor head; 9 pairs per fold), and the anchor (`anchor_rebaseline_f{k}_s{h}`, no continued "
      "pretraining) minus the fold's `none` mean:\n")
    w("| arm | f0 | f1 | f2 | f3 | f4 |\n|---|---|---|---|---|---|")
    ctl = S.collect(rl, "none").get(("L2_P2_near_normal", "tpr_at_5"), {})
    for arm in ("tcmae", "sigreg", "normpix", "lejepa", "tcmae_sigreg"):
        av = S.collect(rl, arm).get(("L2_P2_near_normal", "tpr_at_5"), {})
        by = defaultdict(list)
        for key, v in av.items():
            if key in ctl and key[0] == "anchorhead":
                by[S._fold(key[1])].append(v - ctl[key])
        if len(by) == 5:
            w(f"| {arm} | " + " | ".join(f"{np.mean(by[k]):+.4f}" for k in range(5)) + " |")
    anc_cells = []
    for k in range(5):
        nm = [v for key, v in ctl.items() if key[0] == "anchorhead" and S._fold(key[1]) == k]
        an = [value(rows, f"anchor_rebaseline_f{k}_s{h}", "L2_P2_near_normal", "tpr_at_5") for h in SEEDS]
        anc_cells.append(f"{np.nanmean(an) - np.mean(nm):+.4f}" if nm else "–")
    w("| anchor − none | " + " | ".join(anc_cells) + " |\n")

    # ---- A3 (registry)
    w("## A3 Registry frames, arm − `none` (fold 0)\n")
    arms = list(ARMS)
    w("| eval set | metric | none mean | " + " | ".join(arms) + " |")
    w("|---|---|---|" + "---|" * len(arms))
    for es, me in A3_SETS:
        refv = [value(rows, REF.format(p=p, h=h), es, me) for p in SEEDS for h in SEEDS]
        cells = [fmt(clustered(arm_diffs(rows, ARMS[a], REF, es, me))) for a in arms]
        w(f"| `{es}` | {me} | {np.nanmean(refv) if np.isfinite(refv).any() else float('nan'):.3f} | "
          + " | ".join(cells) + " |")
    w("")
    # pooled synth on the primary
    pooled = {}
    for p in SEEDS:
        for h in SEEDS:
            ds = [v for a in SYNTH for k, v in arm_diffs(rows, ARMS[a], REF, "L2_P2_near_normal", "tpr_at_5").items()
                  if k == (p, h)]
            if ds:
                pooled[(p, h)] = float(np.mean(ds))
    w(f"Five synth weights averaged per pair, `L2_P2_near_normal`: {fmt(clustered(pooled))}.\n")

    # ---- A4 (representation)
    w("## A4 Representation (encoder level, 3 pretraining seeds; reference = `none` repr2 for centred/content, "
      "v1 otherwise)\n")
    w("| metric | none | " + " | ".join(REPR) + " |")
    w("|---|---|" + "---|" * len(REPR))
    by_run: dict[str, dict[str, float]] = defaultdict(dict)
    for (rid, es, _m), r in rows.items():
        if rid.startswith("repr"):
            by_run[rid][es] = float(r["value"])
    for met in A4_METRICS:
        refs = {}
        for p in SEEDS:
            for t in REPR_REF:
                if met in by_run.get(t.format(p=p), {}):
                    refs[p] = by_run[t.format(p=p)][met]
                    break
        cells = []
        for a, t in REPR.items():
            diffs = {(p, 0): by_run[t.format(p=p)][met] - refs[p] for p in SEEDS
                     if p in refs and met in by_run.get(t.format(p=p), {})}
            cells.append(fmt(clustered(diffs)))
        w(f"| `{met}` | {np.mean(list(refs.values())) if refs else float('nan'):.3f} | " + " | ".join(cells) + " |")
    w("")

    # ---- A2 (predictions)
    meta = pd.read_parquet(METADATA, columns=["patient_key"])
    n_exams = meta["patient_key"].value_counts().to_dict()
    tasks = [(t.format(p=p, h=h), h, n_exams) for t in [REF, *ARMS.values(), *OTHERS.values()]
             for p in SEEDS for h in SEEDS]
    tasks = list({t[0]: t for t in tasks}.values())  # the anchor template has no p
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = {r["run_id"]: r for r in ex.map(_a2_job, tasks)}
    errs = {k: v["error"] for k, v in res.items() if "error" in v}
    w("## A2 Which positives (saved predictions, registered frames rebuilt)\n")
    chk = []
    for rid, r in res.items():
        if "error" in r:
            continue
        for name in ("L2_P2_near_normal", "L2_P2n_near_normal"):
            reg = value(rows, rid, name, "tpr_at_5")
            if np.isfinite(reg):
                chk.append(abs(r[name]["point"] - reg))
    w(f"Check: rebuilt points vs registry, max |diff| {max(chk) if chk else float('nan'):.2e} over {len(chk)} "
      f"(run, frame) values{'; errors: ' + json.dumps(errs) if errs else ''}.\n")

    def pair(fn: Callable[[dict], float], arm: str) -> dict[tuple[int, int], float]:
        out = {}
        for p in SEEDS:
            for h in SEEDS:
                a, b = res.get(ARMS[arm].format(p=p, h=h)), res.get(REF.format(p=p, h=h))
                if a and b and "error" not in a and "error" not in b:
                    out[(p, h)] = fn(a) - fn(b)
        return out

    def ref_mean_of(fn: Callable[[dict], float]) -> float:
        v = [fn(res[REF.format(p=p, h=h)]) for p in SEEDS for h in SEEDS
             if "error" not in res.get(REF.format(p=p, h=h), {"error": 1})]
        return float(np.nanmean(v)) if v else float("nan")

    strata: list[tuple[str, Callable[[dict], float]]] = [
        ("L2_P2 near-normal: all positives", lambda r: r["L2_P2_near_normal"]["point"]),
    ]
    first = next(v for v in res.values() if "error" not in v)
    pos0 = pd.DataFrame(first["L2_P2_near_normal"]["pos"])
    for key, levels in (("normal_ecg", [1.0, 0.0]), ("sex", sorted(pos0["sex"].dropna().unique())),
                        ("age_band", sorted(pos0["age_band"].dropna().unique()))):
        for lev in levels:
            n = int((pos0[key] == lev).sum())
            strata.append((f"L2_P2 positives, {key} = {lev} (n={n})",
                           lambda r, key=key, lev=lev: stratum_tpr(r["L2_P2_near_normal"]["pos"], key, lev)))
    n1 = int((pos0["n_exams"] == 1).sum())
    strata.append((f"L2_P2 positives, patient with 1 exam (n={n1})",
                   lambda r: float(pd.DataFrame(r["L2_P2_near_normal"]["pos"]).query("n_exams == 1")["flag"].mean())))
    strata.append((f"L2_P2 positives, patient with ≥ 2 exams (n={len(pos0) - n1})",
                   lambda r: float(pd.DataFrame(r["L2_P2_near_normal"]["pos"]).query("n_exams > 1")["flag"].mean())))
    posn = pd.DataFrame(first["L2_P2n_near_normal"]["pos"])
    strata.append(("L2_P2n near-normal (co-primary): all positives", lambda r: r["L2_P2n_near_normal"]["point"]))
    for src in sorted(posn["source"].unique()):
        n = int((posn["source"] == src).sum())
        strata.append((f"L2_P2n positives from {src} (n={n})",
                       lambda r, src=src: stratum_tpr(r["L2_P2n_near_normal"]["pos"], "source", src)))
    p2r = first["P2_raw"]
    strata += [
        ("raw P2_near_normal TPR (all durations)", lambda r: r["P2_raw"]["tpr"]),
        (f"raw P2_near_normal, short (< 8 s) positives (n={p2r['n_short_pos']})", lambda r: r["P2_raw"]["tpr_short_pos"]),
        (f"raw P2_near_normal, long positives (n={p2r['n_long_pos']})", lambda r: r["P2_raw"]["tpr_long_pos"]),
        (f"raw P2_near_normal flagged negatives: short CODE-15% (of k={p2r['k']})",
         lambda r: float(r["P2_raw"]["flag_neg_short_code"])),
        ("raw P2_near_normal flagged negatives: long CODE-15%", lambda r: float(r["P2_raw"]["flag_neg_long_code"])),
        ("raw P2_near_normal flagged negatives: PTB-XL", lambda r: float(r["P2_raw"]["flag_neg_ptbxl"])),
        ("short − long mean logit, CODE-15% negatives, fold", lambda r: r["offset_fold"]),
        ("AUROC(short vs long) of the score, CODE-15% negatives, fold", lambda r: r["dur_auroc_fold"]),
        ("short − long mean logit, CODE-15% negatives, training pool", lambda r: r.get("offset_train", float("nan"))),
        ("AUROC(short vs long), CODE-15% negatives, training pool", lambda r: r.get("dur_auroc_train", float("nan"))),
    ]
    w("TPR@5% contributions are exact: the frame's TPR is the mean over its positives of each positive's flagged "
      "share across the 5 replicate frames, so a stratum's TPR is the mean over its positives. Flagged-negative "
      "rows are counts of the frame's k flagged records.\n")
    w("| quantity | none | " + " | ".join(arms) + " |")
    w("|---|---|" + "---|" * len(arms))
    for label, fn in strata:
        digits = 2 if "flagged negatives" in label or "logit" in label else 3
        w(f"| {label} | {ref_mean_of(fn):.{digits}f} | " + " | ".join(fmt(clustered(pair(fn, a)), digits)
                                                               for a in arms) + " |")
    w("")
    # flips on the primary, pooled over synth arms
    w("### Positive-level flips on `L2_P2_near_normal` (synth arms pooled)\n")
    gains = defaultdict(list)
    for a in SYNTH:
        for p in SEEDS:
            for h in SEEDS:
                ra, rb = res.get(ARMS[a].format(p=p, h=h)), res.get(REF.format(p=p, h=h))
                if not ra or not rb or "error" in ra or "error" in rb:
                    continue
                fa = pd.DataFrame(ra["L2_P2_near_normal"]["pos"]).set_index("record")["flag"]
                fb = pd.DataFrame(rb["L2_P2_near_normal"]["pos"]).set_index("record")["flag"]
                for rec, dv in (fa - fb).items():
                    gains[rec].append(dv)
    g = pd.Series({k: float(np.mean(v)) for k, v in gains.items()}).sort_values(ascending=False)
    tot = float(g.sum())
    top10 = float(g.head(10).sum())
    w(f"Mean per-positive change in flagged share, averaged over the 5 synth arms × 9 pairs: total "
      f"{tot:+.2f} positives ({tot / len(g):+.4f} TPR over {len(g)} positives). Positives with a net gain: "
      f"{int((g > 0).sum())}; net loss: {int((g < 0).sum())}; unchanged: {int((g == 0).sum())}. The 10 largest "
      f"gains sum to {top10:+.2f} ({top10 / tot * 100 if tot else float('nan'):.0f}% of the net).\n")
    # patients behind the net change
    meta_pk = pd.DataFrame(first["L2_P2_near_normal"]["pos"]).set_index("record")
    fold_pk = pd.read_parquet(RUNS / REF.format(p=0, h=0) / "preds_outer_fold_all.parquet",
                              columns=["record", "patient_key"]).set_index("record")["patient_key"]
    gpk = pd.DataFrame({"gain": g, "patient": fold_pk.reindex(g.index).to_numpy()})
    by_pat = gpk.groupby("patient")["gain"].sum().sort_values(ascending=False)
    gained = gpk[gpk["gain"] > 0]
    w(f"The {len(gained)} positives with a net gain belong to {gained['patient'].nunique()} patients; summed per "
      f"patient, the largest three patients carry {by_pat.head(3).sum():+.2f} of the {tot:+.2f} net "
      f"({by_pat.head(3).sum() / tot * 100 if tot else float('nan'):.0f}%). Of the 121 positives, "
      f"{gpk['patient'].nunique()} distinct patients.\n")

    # patient-cluster bootstrap of the per-positive change (positives' patients resampled; negatives fixed)
    rng = np.random.default_rng(20261009)
    pats = gpk["patient"].to_numpy()
    upat = np.unique(pats)
    members = {u: np.flatnonzero(pats == u) for u in upat}
    gv = gpk["gain"].to_numpy()
    boots = []
    for _ in range(M.N_BOOTSTRAP):
        draw = rng.choice(upat, size=len(upat), replace=True)
        idx = np.concatenate([members[u] for u in draw])
        boots.append(gv[idx].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    w(f"Patient-cluster bootstrap of the pooled synth change ({M.N_BOOTSTRAP}x, the {len(upat)} positive patients "
      f"resampled with all their records, each positive's flagged shares held fixed, so negative-side sampling is "
      f"not included): {gv.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]; share of replicates <= 0: "
      f"{float(np.mean(np.asarray(boots) <= 0)):.3f}.\n")

    # A2b: the same positives under other fold-0 families
    w("### A2b Are the gained positives specific to the synth arms?\n")

    def mean_flags(templates: list[str]) -> pd.Series:
        acc = []
        for t in templates:
            for p in SEEDS:
                for h in SEEDS:
                    r = res.get(t.format(p=p, h=h))
                    if r and "error" not in r:
                        acc.append(pd.DataFrame(r["L2_P2_near_normal"]["pos"]).set_index("record")["flag"])
        return pd.concat(acc, axis=1).mean(axis=1) if acc else pd.Series(dtype=float)

    ref_f = mean_flags([REF])
    fams = {"none (reference)": ref_f, "synth (5 weights pooled)": mean_flags([ARMS[a] for a in SYNTH]),
            "cohort w0.1": mean_flags([ARMS["cohort w0.1"]]),
            "acquisition w0.1": mean_flags([ARMS["acquisition w0.1"]]),
            "none_e30": mean_flags([ARMS["none_e30"]]), **{k: mean_flags([t]) for k, t in OTHERS.items()}}
    top = list(g[g > 0].index)
    pid = {p: f"P{i + 1}" for i, p in enumerate(dict.fromkeys(gpk.loc[top, "patient"]))}
    w("Mean flagged share over each family's runs (9 per family; anchor 3) for the positives the synth arms gain "
      "on, and each family's mean change against `none` summed over all 121 positives (in positives; ÷121 = "
      "TPR change). Patients anonymised.\n")
    head = ["family", "Σ change vs none (positives)", "corr. of per-positive change with synth"] + \
        [f"{pid[gpk.loc[r, 'patient']]}·{'N' if meta_pk.loc[r, 'normal_ecg'] == 1 else 'n'}" for r in top]
    w("| " + " | ".join(head) + " |")
    w("|" + "---|" * len(head))
    syn_d = fams["synth (5 weights pooled)"] - ref_f
    for name, f in fams.items():
        if f.empty:
            continue
        d = (f - ref_f).reindex(ref_f.index)
        corr = float(np.corrcoef(d.fillna(0), syn_d.reindex(ref_f.index).fillna(0))[0, 1]) if d.abs().sum() > 0 else float("nan")
        w(f"| {name} | {d.sum():+.2f} | {corr:+.2f} | " + " | ".join(f"{f.get(r, float('nan')):.2f}" for r in top) + " |")
    w("\nColumn key: P = patient, N = normal_ecg 1 (ELSA-like), n = normal_ecg 0.\n")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- #
# Part B read-out (design note section 4): verdicts E1-E3 and the part-A quantities on folds 1-4
# --------------------------------------------------------------------------- #

B_ARMS = {"B1 adv_synth w0.1": "adv_synth_w0.1", "B2 aug-only w0": "adv_synth_w0"}
B_HEAD = "s4x_{head}_{rid}_f{k}_s{h}"
B_RID = {"adv_synth_w0.1": "adv_synth_per_lead_b0_w0.1_dann_f{k}_s{p}", "adv_synth_w0": "adv_synth_per_lead_b0_w0_dann_f{k}_s{p}",
         "none": "none_per_lead_b0_f{k}_s{p}"}
PRIMARY = ("L2_P2_near_normal", "tpr_at_5")
COPRIMARY = ("L2_P2n_near_normal", "tpr_at_5")


def e_test(rows: list[dict], arm: str, control: str, folds: set[int], head: str = "anchorhead",
           metric: tuple[str, str] = PRIMARY) -> dict[str, Any]:
    """``s4x_report.paired`` on ``metric`` restricted to ``folds`` plus the per-fold mean differences."""
    from scripts.experiments import s4x_report as S

    def sub(arm_name: str) -> dict:
        return {k: v for k, v in S.collect(rows, arm_name).get(metric, {}).items() if S._fold(k[1]) in folds}

    a, c = sub(arm), sub(control)
    res = S.paired(a, c, head)
    by_fold: dict[int, list[float]] = defaultdict(list)
    for key in a:
        if key in c and key[0] == head:
            by_fold[S._fold(key[1])].append(a[key] - c[key])
    res["fold_means"] = {f: float(np.mean(v)) for f, v in sorted(by_fold.items())}
    return res


def e1_verdict(r: dict[str, Any]) -> str:
    """The design note's rule on E1 (and the REAL condition reused for E2)."""
    if not r.get("n_pairs"):
        return "NO DATA"
    lo = r.get("clustered_lo", float("nan"))
    pos_folds = sum(v > 0 for v in r["fold_means"].values())
    if lo > 0 and pos_folds >= 3:
        return "REAL"
    if not lo > 0 and r["diff"] < 0.008:
        return "FOLD-0 NOISE"
    return "INCONCLUSIVE"


def fmt_e(r: dict[str, Any]) -> str:
    if not r.get("n_pairs"):
        return "–"
    s = f"{r['diff']:+.4f} [{r.get('clustered_lo', float('nan')):+.4f}, {r.get('clustered_hi', float('nan')):+.4f}]"
    s += f"; fold [{r.get('fold_lo', float('nan')):+.4f}, {r.get('fold_hi', float('nan')):+.4f}]"
    s += f"; p {r.get('p_clustered', float('nan')):.3g} / {r.get('p_fold', float('nan')):.3g}"
    s += "; fold means " + ", ".join(f"f{k} {v:+.4f}" for k, v in r["fold_means"].items())
    return s + f" ({r['n_pairs']} pairs)"


def build_report_b(workers: int = 8, folds: tuple[int, ...] = (1, 2, 3, 4)) -> str:
    from scripts.experiments import s4x_report as S

    rows = list(read())
    fs = set(folds)
    L: list[str] = []
    w = L.append
    w("# S4.2 follow-up, part B — replication on folds 1–4 (pre-declared read-out)\n")
    w("Design and rule: `docs/journal/S42_FOLLOWUP.md` §4 (committed before any part-B run). Arms are paired "
      "with the existing `none` S4X heads of the same fold, pretraining seed and head seed. Intervals: the "
      "pre-declared (fold, pretraining seed)-clustered t; beside it the fold-clustered t and both p-values "
      "(`s4x_report.paired`). Generated by `scripts/experiments/s42_followup_analysis.py --part B`.\n")
    w("## Verdicts\n")
    e1 = e_test(rows, "adv_synth_w0.1", "none", fs)
    e2 = e_test(rows, "adv_synth_w0", "none", fs)
    e3 = e_test(rows, "adv_synth_w0.1", "adv_synth_w0", {0, 1, 2, 3, 4})
    e3_14 = e_test(rows, "adv_synth_w0.1", "adv_synth_w0", fs)
    w("| test | difference [clustered 95%]; fold-clustered; p (clustered / fold); fold means | verdict |")
    w("|---|---|---|")
    w(f"| E1 B1 − none, L2_P2_near_normal, anchor head, folds {sorted(fs)} | {fmt_e(e1)} | **{e1_verdict(e1)}** |")
    w(f"| E2 B2 − none, same | {fmt_e(e2)} | {e1_verdict(e2)} (REAL condition) |")
    e3v = ("excludes 0 upwards" if e3.get("clustered_lo", -1) > 0 else
           "excludes 0 downwards" if e3.get("clustered_hi", 1) < 0 else "includes 0") if e3.get("n_pairs") else "–"
    w(f"| E3 B1 − B2, folds 0–4 | {fmt_e(e3)} | interval {e3v} |")
    w(f"| E3 on folds 1–4 only | {fmt_e(e3_14)} | |")
    mech = "not interpreted (E1 is FOLD-0 NOISE)"
    if e1_verdict(e1) in ("REAL", "INCONCLUSIVE") and e3.get("n_pairs"):
        if e1_verdict(e2) == "REAL" and e3v == "includes 0":
            mech = "AUGMENTATION (H1)"
        elif e3v == "excludes 0 upwards" and e1_verdict(e2) != "REAL":
            mech = "ADVERSARY (H2)"
        else:
            mech = "UNRESOLVED"
    w(f"\nMechanism reading (pre-declared): **{mech}**.\n")
    # Holm-8 and robustness
    pv: dict[tuple, float] = {}
    for arm in B_ARMS.values():
        for head in ("anchorhead", "demo"):
            for m in (PRIMARY, COPRIMARY):
                r = e_test(rows, arm, "none", fs, head, m)
                if r.get("p_clustered") is not None:
                    pv[(arm, head, m[0])] = r["p_clustered"]
    fam = [(a, h, m[0]) for a in B_ARMS.values() for h in ("anchorhead", "demo") for m in (PRIMARY, COPRIMARY)]
    hp = S.holm(pv, fam)
    robust = (e1_verdict(e1) == "REAL" and e1.get("fold_lo", -1) > 0
              and hp.get(("adv_synth_w0.1", "anchorhead", PRIMARY[0]), 1) < 0.05)
    w(f"Robust (fold-clustered interval excludes 0 and Holm-8 p < 0.05): **{'yes' if robust else 'no'}**. "
      f"Holm-8 (family B1, B2 × anchor head, demo × primary, co-primary; clustered p): "
      + "; ".join(f"{a} {h} {m}: {hp.get((a, h, m), float('nan')):.3g}" for a, h, m in fam) + ".\n")

    # secondary endpoints, both heads
    w("## Secondary endpoints (folds 1–4; not decisive)\n")
    sec = [PRIMARY, COPRIMARY, ("L2_P2n_code_near_normal", "tpr_at_5"), ("L2_P2_near_normal", "auroc"),
           ("L2_all", "tpr_at_5"), ("L2_P2_abnormal", "tpr_at_5"), ("L2_P2_gap", "delta_tpr_at_5"),
           ("DA_P2_near_normal", "tpr_at_5"), ("P2_near_normal", "tpr_at_5"), ("L2_hard", "tpr_at_5"),
           ("P5_worst_group", "tpr_at_5"), ("outer_fold_all", "auroc"), ("L2_P3_gap", "delta_tpr_at_5"),
           ("L2_P5_mean_group", "tpr_at_5"), ("P4_probe_source", "balanced_accuracy"),
           ("P4_probe_duration", "balanced_accuracy")]
    cols = [(n, a, h) for n, a in B_ARMS.items() for h in ("anchorhead", "demo")]
    w("| eval set | metric | " + " | ".join(f"{n} ({h})" for n, _a, h in cols) + " |")
    w("|---|---|" + "---|" * len(cols))
    for m in sec:
        cells = []
        for _n, a, h in cols:
            r = e_test(rows, a, "none", fs, h, m)
            cells.append("–" if not r.get("n_pairs") else
                         f"{r['diff']:+.4f} [{r.get('clustered_lo', float('nan')):+.4f}, "
                         f"{r.get('clustered_hi', float('nan')):+.4f}] ({sum(v > 0 for v in r['fold_means'].values())}/"
                         f"{len(r['fold_means'])} folds > 0)")
        w(f"| `{m[0]}` | {m[1]} | " + " | ".join(cells) + " |")
    w("")

    # part-A quantities on folds 1-4 (anchor head)
    meta = pd.read_parquet(METADATA, columns=["patient_key"])
    n_exams = meta["patient_key"].value_counts().to_dict()
    tasks = []
    for k in folds:
        for arm in ("none", *B_ARMS.values()):
            for p in SEEDS:
                for h in SEEDS:
                    rid = B_HEAD.format(head="anchorhead", rid=B_RID[arm].format(k=k, p=p), k=k, h=h)
                    if (RUNS / rid / "preds_outer_fold_all.parquet").is_file():
                        tasks.append((rid, h, n_exams, k))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = {r["run_id"]: r for r in ex.map(_a2_job, tasks)}
    w("## Part-A quantities on folds 1–4 (anchor head; clusters = (fold, pretraining seed), t with n−1 df)\n")
    errs = {k: v["error"] for k, v in res.items() if "error" in v}
    if errs:
        w(f"Errors: {json.dumps(errs)}\n")
    first = next((v for v in res.values() if "error" not in v), None)
    if first is None:
        return "\n".join(L) + "\n"
    quantities: list[tuple[str, Callable[[dict], float]]] = [
        ("L2_P2 near-normal: all positives", lambda r: r["L2_P2_near_normal"]["point"]),
        ("L2_P2 positives, normal_ecg = 1", lambda r: stratum_tpr(r["L2_P2_near_normal"]["pos"], "normal_ecg", 1.0)),
        ("L2_P2 positives, normal_ecg = 0", lambda r: stratum_tpr(r["L2_P2_near_normal"]["pos"], "normal_ecg", 0.0)),
        ("L2_P2n co-primary: all", lambda r: r["L2_P2n_near_normal"]["point"]),
        ("L2_P2n positives from CODE-15%", lambda r: stratum_tpr(r["L2_P2n_near_normal"]["pos"], "source", "CODE-15%")),
        ("L2_P2n positives from SaMi-Trop", lambda r: stratum_tpr(r["L2_P2n_near_normal"]["pos"], "source", "SaMi-Trop")),
        ("raw P2_near_normal, short positives", lambda r: r["P2_raw"]["tpr_short_pos"]),
        ("raw P2_near_normal, long positives", lambda r: r["P2_raw"]["tpr_long_pos"]),
        ("short − long mean logit, CODE-15% negatives, fold", lambda r: r["offset_fold"]),
        ("short − long mean logit, training pool", lambda r: r.get("offset_train", float("nan"))),
        ("AUROC(short vs long), CODE-15% negatives, fold", lambda r: r["dur_auroc_fold"]),
    ]

    def pair(fn: Callable[[dict], float], arm: str) -> dict:
        out = {}
        for k in folds:
            for p in SEEDS:
                for h in SEEDS:
                    a = res.get(B_HEAD.format(head="anchorhead", rid=B_RID[arm].format(k=k, p=p), k=k, h=h))
                    b = res.get(B_HEAD.format(head="anchorhead", rid=B_RID["none"].format(k=k, p=p), k=k, h=h))
                    if a and b and "error" not in a and "error" not in b:
                        out[((k, p), h)] = fn(a) - fn(b)
        return out

    w("| quantity | " + " | ".join(B_ARMS) + " |")
    w("|---|" + "---|" * len(B_ARMS))
    for label, fn in quantities:
        w(f"| {label} | " + " | ".join(fmt(clustered(pair(fn, a)), 3) for a in B_ARMS.values()) + " |")
    w("")
    # concentration of the change in positives / patients, per fold
    w("### Concentration of the `L2_P2_near_normal` change (per fold; mean over the 9 pairs)\n")
    w("| fold | arm | net change (positives) | positives gained / lost | patients carrying the net gain | "
      "top-3 patients' share |")
    w("|---|---|---|---|---|---|")
    for k in folds:
        for name, arm in B_ARMS.items():
            gains = defaultdict(list)
            pk: dict[str, str] = {}
            for p in SEEDS:
                for h in SEEDS:
                    a = res.get(B_HEAD.format(head="anchorhead", rid=B_RID[arm].format(k=k, p=p), k=k, h=h))
                    b = res.get(B_HEAD.format(head="anchorhead", rid=B_RID["none"].format(k=k, p=p), k=k, h=h))
                    if not a or not b or "error" in a or "error" in b:
                        continue
                    fa = pd.DataFrame(a["L2_P2_near_normal"]["pos"]).set_index("record")["flag"]
                    fb = pd.DataFrame(b["L2_P2_near_normal"]["pos"]).set_index("record")["flag"]
                    for rec, dv in (fa - fb).items():
                        gains[rec].append(dv)
            if not gains:
                continue
            g = pd.Series({r: float(np.mean(v)) for r, v in gains.items()})
            fold_pk = pd.read_parquet(RUNS / B_HEAD.format(head="anchorhead", rid=B_RID["none"].format(k=k, p=0),
                                                           k=k, h=0) / "preds_outer_fold_all.parquet",
                                      columns=["record", "patient_key"]).set_index("record")["patient_key"]
            pat = fold_pk.reindex(g.index)
            by_pat = g.groupby(pat).sum().sort_values(ascending=False)
            tot = float(g.sum())
            w(f"| {k} | {name} | {tot:+.2f} of {len(g)} | {int((g > 0).sum())} / {int((g < 0).sum())} | "
              f"{int(pat[g > 0].nunique())} | "
              f"{(by_pat.head(3).sum() / tot * 100) if tot > 0 else float('nan'):.0f}% |")
    w("")
    return "\n".join(L) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", type=Path, default=REPO / "results" / "experiments" / "s42_followup_partA.md")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--part", choices=["A", "B"], default="A")
    a = ap.parse_args(argv)
    if a.part == "B" and a.md.name == "s42_followup_partA.md":
        a.md = a.md.with_name("s42_followup_partB.md")
    text = build_report(a.workers) if a.part == "A" else build_report_b(a.workers)
    a.md.parent.mkdir(parents=True, exist_ok=True)
    a.md.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
